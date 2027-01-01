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

#include <system/op_boilerplate.h>
#include <system/env_functions.h>
#include <helpers/logger.h>
#include <ops/declarable/helpers/autoregressive_decode.h>
#include <ops/declarable/helpers/decode_loop.h>
#include <ops/declarable/helpers/speculative_decoding.h>
#include <ops/declarable/helpers/token_sample.h>
#include <ops/declarable/helpers/token_sample_semantics.h>
#include <ops/declarable/helpers/cuda/argmax_row_scan.cuh>
#include <ops/declarable/helpers/reproducible_math.h>
#include <ops/declarable/helpers/kv_scatter.h>
#include <ops/declarable/helpers/kv_cache_quantize.h>
#include <execution/LaunchContext.h>
#include <graph/Context.h>
#include <graph/DspDiagnostics.h>
#include <graph/DspVerifyUtils.h>
#include <graph/DspPhaseUtils.h>
#include <graph/DspDeviceDispatch.h>
#include <graph/NativeDynamicShapePlan.h>
#include <array/NDArray.h>
#include <array/NDArrayFactory.h>
#include <helpers/DebugHelper.h>
#include <memory/cuda/CudaMemoryPool.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <vector>
#include <string>
#include <unordered_map>
#include <vector>

#include "execution/cuda/LaunchDims.h"
#include <ops/declarable/helpers/cuda/elementwise_grad.cuh>  // validatedLaunchDims: device-limit-checked x=grid/y=block/z=shared

namespace sd {
namespace ops {
namespace helpers {

static std::string nestedPlanFailureDetail() {
    auto* launchContext = LaunchContext::defaultContext();
    auto* errorReference = launchContext != nullptr ? launchContext->errorReference() : nullptr;
    const char* detail = errorReference != nullptr ? errorReference->errorMessage() : nullptr;
    return detail != nullptr && detail[0] != '\0'
               ? std::string(detail)
               : std::string("nested plan returned without native failure detail");
}

// --- Diagnostic device reads -------------------------------------------------
// Diagnostics must observe placement, never change it: NDArray::specialBuffer() syncs a buffer
// whose owner device is not the current device, which moves multi-device placed state (KV caches,
// GDN/conv state on the second GPU) off its owner. These helpers read the owning device's
// allocation as-is and copy with cudaMemcpyDefault so the owner is inferred from the address.

// The view's first element on its owning device, or nullptr when there is no live device allocation.
static const char* diagDeviceAddress(NDArray* array) {
    auto* db = array != nullptr ? array->dataBuffer() : nullptr;
    if (db == nullptr || !db->isValid() || db->isClosed() || db->special() == nullptr) {
        return nullptr;
    }
    return static_cast<const char*>(db->special()) + array->offset() * array->sizeOfT();
}

static int diagDeviceId(NDArray* array) {
    auto* db = array != nullptr ? array->dataBuffer() : nullptr;
    return db != nullptr && db->isValid() ? db->deviceId() : -1;
}

// Bit-exact widening of one stored FLOAT32/HALF/BFLOAT16 element.
static float diagDecodeFloat(DataType dtype, const uint8_t* elem) {
    if (dtype == DataType::FLOAT32) {
        float out;
        std::memcpy(&out, elem, sizeof(out));
        return out;
    }
    uint16_t bits = 0;
    std::memcpy(&bits, elem, sizeof(bits));
    if (dtype == DataType::BFLOAT16) {
        const uint32_t widened = static_cast<uint32_t>(bits) << 16;
        float out;
        std::memcpy(&out, &widened, sizeof(out));
        return out;
    }
    // HALF: 1 sign, 5 exponent (bias 15), 10 mantissa bits; subnormals keep their value.
    const uint32_t exponent = (bits >> 10) & 0x1Fu;
    const uint32_t mantissa = bits & 0x3FFu;
    const float magnitude =
        exponent == 0 ? std::ldexp(static_cast<float>(mantissa), -24)
        : exponent == 0x1F ? (mantissa == 0 ? std::numeric_limits<float>::infinity()
                                            : std::numeric_limits<float>::quiet_NaN())
        : std::ldexp(static_cast<float>(mantissa | 0x400u), static_cast<int>(exponent) - 25);
    return (bits & 0x8000u) != 0 ? -magnitude : magnitude;
}

static constexpr int DIAG_MAX_ELEMENTS = 32;

// Logical elements [first, first + count) in C order, each addressed through the array's own
// strides. FLOAT32/HALF/BFLOAT16 only; false (out untouched) for any other dtype, an out-of-range
// read or a failed copy.
static bool readDiagElements(NDArray* array, LongType first, int count, float* out, cudaStream_t stream) {
    const char* base = diagDeviceAddress(array);
    if (base == nullptr || count <= 0 || count > DIAG_MAX_ELEMENTS || first < 0
            || first + count > array->lengthOf()) {
        return false;
    }
    const DataType dtype = array->dataType();
    if (dtype != DataType::FLOAT32 && dtype != DataType::HALF && dtype != DataType::BFLOAT16) {
        return false;
    }
    const size_t elemSize = array->sizeOfT();
    const LongType* shapeInfo = array->shapeInfo();
    const LongType rank = shape::rank(shapeInfo);
    uint8_t raw[DIAG_MAX_ELEMENTS * sizeof(float)] = {};
    for (int i = 0; i < count; i++) {
        LongType coords[SD_MAX_RANK];
        const LongType linearIndex = first + i;
        INDEX2COORDS(linearIndex, rank, shape::shapeOf(shapeInfo), coords);
        LongType offset;
        COORDS2INDEX(rank, shape::stride(shapeInfo), coords, offset);
        if (sd::memory::CudaMemoryPool::memcpyAsync(raw + i * elemSize, base + offset * elemSize, elemSize,
                            cudaMemcpyDefault, stream) != cudaSuccess) {
            return false;
        }
    }
    // Host readback: `raw` is decoded on the host next (capture is rejected at decode entry).
    sd::DebugHelper::syncForHostRead(&stream, "autoregressive_decode: diagnostic element readback");
    for (int i = 0; i < count; i++) out[i] = diagDecodeFloat(dtype, raw + i * elemSize);
    return true;
}

// The name of the code format a KV cache's rows are decoded with, for the diagnostic lines: only an INT8-typed
// cache holds quantised codes, and which codes (the dtype cannot say) is kvQuantFormat, the native
// helpers::KVQuantFormat the autoregressive_decode op carries. A float cache has no such format.
static const char* diagKvFormatName(NDArray* cache, int kvQuantFormat) {
    if (cache == nullptr || cache->dataType() != DataType::INT8) return "n/a";
    switch (static_cast<KVQuantFormat>(kvQuantFormat)) {
        case KVQuantFormat::INT8:
            return "INT8";
        case KVQuantFormat::FP8_E4M3:
            return "FP8_E4M3";
        case KVQuantFormat::FP8_E5M2:
            return "FP8_E5M2";
        case KVQuantFormat::INT4:
            return "INT4";
        default:
            return "UNKNOWN";
    }
}

// The first `count` values of row `row` (element [0, row, 0, 0..count)) of a rank-4
// [batch, seq, kvHeads, dim] KV cache. Float caches widen bit-exactly. INT8-typed decode-loop caches are
// row-inline [.., rowCodeBytes + 4] (GenerationPipeline ROW-INLINE; helpers::kvQuantizedRowWidth) with the FLOAT32
// scale in the row's last 4 bytes in every format, right after the row's code bytes; the bytes before it are codes the
// dtype cannot name, so `kvQuantFormat` (the native helpers::KVQuantFormat the op carries) says how to read them:
// INT8 and FP8 (E4M3 / E5M2) rows hold one code per byte (rowCodeBytes == headDim), INT4 rows hold packed nibbles in
// the compact rowCodeBytes == ceil(headDim / 2) bytes (an odd headDim pads the last byte's high nibble). Each value is
// decode(code) * scale, decoded by the shared definitions of the attention readers (per_token_quant.h dequantizeFp8,
// kv_cache_quantize.h kvInt4Code / kvDequantizeInt4), so a diagnostic never reads a code of one format as another. A
// format outside KVQuantFormat is unreadable (false): a diagnostic reports it, it never throws.
static bool readKvRowForDiag(NDArray* cache, LongType row, int count, float* out, cudaStream_t stream,
                             int kvQuantFormat) {
    if (cache == nullptr || cache->rankOf() != 4 || row < 0 || row >= cache->sizeAt(1)) return false;
    if (cache->dataType() != DataType::INT8) {
        return count <= cache->sizeAt(3)
               && readDiagElements(cache, row * cache->sizeAt(2) * cache->sizeAt(3), count, out, stream);
    }
    if (kvQuantFormat < static_cast<int>(KVQuantFormat::INT8)
            || kvQuantFormat > static_cast<int>(KVQuantFormat::INT4)) {
        return false;
    }
    // kvQuantFormat is a KVQuantFormat value here, so kvResolveFp8Format (which throws for any other) cannot throw.
    const int resolvedFormat = kvResolveFp8Format(kvQuantFormat, "autoregressive_decode: diagnostic KV row readback");
    const char* base = diagDeviceAddress(cache);
    // The row's code bytes; its FLOAT32 scale starts right after them. A row holds one value per code byte, or two per
    // byte for INT4's packed nibbles.
    const LongType rowCodeBytes = cache->sizeAt(3) - 4;
    const LongType values = resolvedFormat == KV_RESOLVED_INT4 ? 2 * rowCodeBytes : rowCodeBytes;
    if (base == nullptr || cache->strideAt(3) != 1 || count <= 0 || count > DIAG_MAX_ELEMENTS
            || count > values) {
        return false;
    }
    const char* rowStart = base + row * cache->strideAt(1);
    // The code bytes that hold `count` values: one each, or two per byte for INT4's packed nibbles.
    const size_t codeBytes = resolvedFormat == KV_RESOLVED_INT4 ? static_cast<size_t>((count + 1) / 2)
                                                                 : static_cast<size_t>(count);
    int8_t codes[DIAG_MAX_ELEMENTS] = {};
    float scale = 0.0f;
    if (sd::memory::CudaMemoryPool::memcpyAsync(codes, rowStart, codeBytes, cudaMemcpyDefault, stream) != cudaSuccess
            || sd::memory::CudaMemoryPool::memcpyAsync(&scale, rowStart + rowCodeBytes, sizeof(scale), cudaMemcpyDefault, stream) != cudaSuccess) {
        return false;
    }
    // Host readback: the quantized row and its scale are decoded on the host next.
    sd::DebugHelper::syncForHostRead(&stream, "autoregressive_decode: diagnostic quantised KV row readback");
    for (int i = 0; i < count; i++) {
        if (resolvedFormat == KV_RESOLVED_INT4) {
            out[i] = kvDequantizeInt4<float>(kvInt4Code(codes, 1, i), scale);
        } else if (resolvedFormat >= 0) {
            out[i] = dequantizeFp8<float>(codes[i], scale, resolvedFormat);
        } else {
            out[i] = static_cast<float>(codes[i]) * scale;
        }
    }
    return true;
}

// --- CUDA Kernels ------------------------------------------------------------

/**
 * CUDA kernel: look up a single row from the embedding table.
 *
 * Given embeddingTable [vocabSize, hidden] and a token ID, copies
 * embeddingTable[tokenId, :] into outputEmbed [1, 1, hidden].
 *
 * One block, blockDim.x threads - each thread copies hidden/blockDim.x elements.
 */
template <typename T>
static SD_DEVICE SD_INLINE void copyEmbedRowBlock(const T* __restrict__ src,
                                                  T* __restrict__ dst,
                                                  LongType hidden) {
    const size_t totalBytes = static_cast<size_t>(hidden) * sizeof(T);
    if (totalBytes >= 16u &&
        ((reinterpret_cast<uintptr_t>(src) | reinterpret_cast<uintptr_t>(dst)) & 15u) == 0u) {
        const size_t n16 = totalBytes >> 4;
        const uint4* __restrict__ src16 = reinterpret_cast<const uint4*>(src);
        uint4* __restrict__ dst16 = reinterpret_cast<uint4*>(dst);
        for (size_t i = threadIdx.x; i < n16; i += blockDim.x) {
            dst16[i] = src16[i];
        }
        const LongType copiedElems = static_cast<LongType>((n16 << 4) / sizeof(T));
        for (LongType i = copiedElems + static_cast<LongType>(threadIdx.x); i < hidden; i += blockDim.x) {
            dst[i] = src[i];
        }
    } else {
        for (LongType i = threadIdx.x; i < hidden; i += blockDim.x) {
            dst[i] = src[i];
        }
    }
}

template <typename T>
static SD_KERNEL void embedLookupKernel(const void* vEmbTable,
                                         void* vOutput,
                                         LongType tokenId,
                                         LongType hidden,
                                         LongType tableRowStride) {
    auto embTable = reinterpret_cast<const T*>(vEmbTable);
    auto output = reinterpret_cast<T*>(vOutput);
    copyEmbedRowBlock<T>(embTable + tokenId * tableRowStride, output, hidden);
}

template <typename T>
static SD_KERNEL void embedLookupFromDeviceTokenKernel(const void* vEmbTable,
                                                       void* vOutput,
                                                       const LongType* dSampledToken,
                                                       LongType vocabSize,
                                                       LongType hidden,
                                                       LongType tableRowStride) {
    const LongType tokenId = *dSampledToken;
    if (tokenId < 0 || tokenId >= vocabSize) return;
    auto embTable = reinterpret_cast<const T*>(vEmbTable);
    auto output = reinterpret_cast<T*>(vOutput);
    copyEmbedRowBlock<T>(embTable + tokenId * tableRowStride, output, hidden);
}

/**
 * Launcher for embedLookupKernel - called via BUILD_SINGLE_SELECTOR.
 */
template <typename T>
static void embedLookupLauncher(const cudaStream_t* stream, const void* embTable,
                                 void* output, LongType tokenId,
                                 LongType hidden, LongType tableRowStride) {
    // Grid is structural (x == 1, enforced at autoregressiveDecode entry); the kernel strides hidden by blockDim.x.
    const dim3 dims = getLaunchDims("decode_embed_lookup");
    embedLookupKernel<T><<<dims.x, dims.y, dims.z, *stream>>>(embTable, output, tokenId, hidden, tableRowStride);
}

template <typename T>
static void embedLookupFromDeviceTokenLauncher(const cudaStream_t* stream, const void* embTable,
                                                void* output, const void* dSampledToken,
                                                LongType vocabSize, LongType hidden,
                                                LongType tableRowStride) {
    const dim3 dims = getLaunchDims("decode_embed_lookup");
    embedLookupFromDeviceTokenKernel<T><<<dims.x, dims.y, dims.z, *stream>>>(
        embTable, output, reinterpret_cast<const LongType*>(dSampledToken),
        vocabSize, hidden, tableRowStride);
}

/**
 * CUDA kernel: update attention mask for the next decode step.
 *
 * Sets mask[position] = 1.0 (unmask the new position).
 * The mask is [1, 1, 1, maxKvLen] for single-token decode.
 */
template <typename T>
static SD_KERNEL void updateAttentionMaskKernel(void* vMask,
                                                  LongType position,
                                                  LongType maxKvLen) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        auto mask = reinterpret_cast<T*>(vMask);
        if (position < maxKvLen) {
            mask[position] = static_cast<T>(1);
        }
    }
}

template <typename T>
static SD_KERNEL void unmaskAttentionRangeKernel(void* vMask,
                                                 LongType begin,
                                                 LongType end,
                                                 LongType maxKvLen) {
    auto mask = reinterpret_cast<T*>(vMask);
    begin = begin < 0 ? 0 : begin;
    end = end > maxKvLen ? maxKvLen : end;
    for (LongType position = begin + static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
         position < end;
         position += static_cast<LongType>(gridDim.x) * blockDim.x) {
        mask[position] = static_cast<T>(1);
    }
}

template <typename T>
static void unmaskAttentionRangeLauncher(const cudaStream_t* stream,
                                         void* vMask,
                                         LongType begin,
                                         LongType end,
                                         LongType maxKvLen) {
    begin = std::max<LongType>(0, begin);
    end = std::min<LongType>(end, maxKvLen);
    if (begin >= end) return;
    const dim3 dims = getGridStrideLaunchDims("decode_mask_fill", end - begin);
    unmaskAttentionRangeKernel<T><<<dims.x, dims.y, dims.z, *stream>>>(vMask, begin, end, maxKvLen);
}

/**
 * Launcher for updateAttentionMaskKernel - called via BUILD_SINGLE_SELECTOR.
 */
template <typename T>
static void updateAttentionMaskLauncher(const cudaStream_t* stream,
                                         void* vMask,
                                         LongType position,
                                         LongType maxKvLen) {
    const dim3 dims = getLaunchDims("decode_scalar_update");  // kernel is thread-0/block-0 guarded: any validated geometry is safe
    updateAttentionMaskKernel<T><<<dims.x, dims.y, dims.z, *stream>>>(vMask, position, maxKvLen);
}

/**
 * HOST-SIDE sample of one element from an already-downloaded raw buffer into
 * a float, converted through the buffer's own dtype: the GDN-state NaN probe reads host bytes after the single batched D2H
 * and must interpret them in the state's dtype - a raw memcpy into float[]
 * misreads BF16/FP16 (packing) and FP64 (halves), and for narrow dtypes read
 * PAST the tensor's storage. Mirrors the CPU helper's sampleFirstRowValueCpu.
 */
template <typename T>
static void sampleRawHostValue(const void* valuePtr, void* out) {
    *static_cast<float*>(out) = static_cast<float>(*reinterpret_cast<const T*>(valuePtr));
}

// ─── EMIT_LOGITS (VERIFY diagnostics) ────────────────────────────────────────
// Order-independent 64-bit fingerprint of one logits row: the wrapping sum of a
// mix of every element's bits with its index. Two rows hash equal only if (up to
// collisions) they are bit-identical, so comparing the per-token fingerprints of
// two decode modes finds the first position whose numerics differ - not merely
// the first whose argmax does.
template <typename T>
static SD_KERNEL void logitsRowHashKernel(const void* vRow, LongType length, unsigned long long* out) {
    const T* row = static_cast<const T*>(vRow);
    unsigned long long local = 0;
    for (LongType i = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x; i < length;
         i += static_cast<LongType>(gridDim.x) * blockDim.x) {
        unsigned long long bits = 0;
        memcpy(&bits, &row[i], sizeof(T));
        unsigned long long h = (bits + 1) * 0x9E3779B97F4A7C15ull
                               ^ static_cast<unsigned long long>(i) * 0xC2B2AE3D27D4EB4Full;
        h ^= h >> 29;
        h *= 0xBF58476D1CE4E5B9ull;
        h ^= h >> 32;
        local += h;
    }
    atomicAdd(out, local);
}

template <typename T>
static void logitsRowHashLauncher(cudaStream_t* stream, const void* row, LongType length,
                                  unsigned long long* deviceScratch) {
    const dim3 dims = getLaunchDims("logits_row_hash");  // grid-stride + commutative atomicAdd: any validated geometry gives the same hash
    logitsRowHashKernel<T><<<dims.x, dims.y, dims.z, *stream>>>(row, length, deviceScratch);
}

/**
 * Fingerprint of a dense logits row on the device (VERIFY diagnostics only). It is read on the host
 * through syncForHostRead, the stream-scoped diagnostic readback this file's other probes use, which
 * rejects a capturing stream; the scratch word is stream-ordered pool memory, freed on the stream.
 */
static unsigned long long logitsRowHash(cudaStream_t* stream, DataType dtype, const void* row, LongType length) {
    int deviceId = 0;
    if (cudaGetDevice(&deviceId) != cudaSuccess) return 0;
    auto& pool = sd::memory::CudaMemoryPool::getInstance();
    auto* scratch = static_cast<unsigned long long*>(pool.allocate(sizeof(unsigned long long), deviceId, *stream));
    if (scratch == nullptr) return 0;
    // Freed on the stream, after every use already enqueued, also when a check below throws.
    struct ScratchRelease {
        sd::memory::CudaMemoryPool& pool;
        void* ptr;
        int deviceId;
        cudaStream_t stream;
        ~ScratchRelease() {
            if (ptr != nullptr) pool.free(ptr, deviceId, stream);
        }
    } release{pool, scratch, deviceId, *stream};
    unsigned long long hash = 0;
    if (sd::memory::CudaMemoryPool::memsetAsync(scratch, 0, sizeof(unsigned long long), *stream) != cudaSuccess) return 0;
    BUILD_SINGLE_SELECTOR(dtype, logitsRowHashLauncher, (stream, row, length, scratch), SD_FLOAT_TYPES);
    sd::DebugHelper::checkErrorCode(stream, "autoregressive_decode: logitsRowHashKernel failed");
    if (sd::memory::CudaMemoryPool::memcpyAsync(&hash, scratch, sizeof(hash), cudaMemcpyDeviceToHost, *stream)
            != cudaSuccess) {
        return 0;
    }
    // Stream order keeps the free behind the copy.
    pool.free(scratch, deviceId, *stream);
    release.ptr = nullptr;
    // Host readback: the hash is logged on the host next.
    sd::DebugHelper::syncForHostRead(stream, "autoregressive_decode: VERIFY logits row hash readback");
    return hash;
}

// A step's recurrent-state commit as one launch: every (src, dst, bytes) pair of
// the batch is a byte-exact device copy. gridDim.y selects the pair, gridDim.x
// blocks stride over its 16-byte words (the unaligned tail, if any, byte-wise).
// Replaces one cudaMemcpyAsync per state pair (96 per MTP step on Qwen3.6-27B),
// whose host issue cost left the GPU idle between the copies.
static constexpr int kStateCommitCopyMax = 128;
struct StateCommitCopyBatch {
    int count;
    const void* src[kStateCommitCopyMax];
    void* dst[kStateCommitCopyMax];
    unsigned long long bytes[kStateCommitCopyMax];
};

static SD_KERNEL void stateCommitCopyKernel(const StateCommitCopyBatch batch) {
    const int pair = static_cast<int>(blockIdx.y);
    if (pair >= batch.count) return;
    const auto* src = static_cast<const unsigned char*>(batch.src[pair]);
    auto* dst = static_cast<unsigned char*>(batch.dst[pair]);
    const unsigned long long bytes = batch.bytes[pair];
    const unsigned long long stride = static_cast<unsigned long long>(gridDim.x) * blockDim.x;
    const unsigned long long first = static_cast<unsigned long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    const bool aligned = ((reinterpret_cast<uintptr_t>(src) | reinterpret_cast<uintptr_t>(dst)) & 15) == 0;
    unsigned long long vectorBytes = 0;
    if (aligned) {
        const unsigned long long words = bytes / 16;
        const auto* srcWords = reinterpret_cast<const uint4*>(src);
        auto* dstWords = reinterpret_cast<uint4*>(dst);
        for (unsigned long long w = first; w < words; w += stride) dstWords[w] = srcWords[w];
        vectorBytes = words * 16;
    }
    for (unsigned long long b = vectorBytes + first; b < bytes; b += stride) dst[b] = src[b];
}

// Compact rank-1 GDN speculative state commit (pairs with gatedDeltaRuleSplitRegKernel
// *commitFlag == 2): replays consumedCount rank-1 updates in-place onto stateIn using
// the exact reproducible::add/multiply sequence, replacing 4x151 MB prefixOut writes +
// 151 MB stateOut write + 302 MB stateCommitCopy with one coalesced 302 MB in-place pass.
static constexpr int kGdnRank1MaxSteps = 8;
struct GdnRank1CommitBatch {
    int count;
    const float* rank1Log[kStateCommitCopyMax];
    float* stateIn[kStateCommitCopyMax];
    int H;
    int Dk;
    int Dv;
    int recordFloats;
    int numSteps;
};

static SD_KERNEL __launch_bounds__(256, 4) void gdnApplyRank1CommitBatchKernel(
        const GdnRank1CommitBatch batch) {
    const int layer = static_cast<int>(blockIdx.y);
    const int h = static_cast<int>(blockIdx.x);
    if (layer >= batch.count || h >= batch.H) return;
    const int Dk = batch.Dk;
    const int Dv = batch.Dv;
    const int numSteps = batch.numSteps;
    const int recordFloats = batch.recordFloats;
    const float* __restrict__ logPtr = batch.rank1Log[layer];
    float* __restrict__ headState = batch.stateIn[layer] + static_cast<LongType>(h) * Dk * Dv;

    extern __shared__ float r1Smem[];
    float* sExpG = r1Smem;
    float* sK = r1Smem + kGdnRank1MaxSteps;
    const int sKAligned = (numSteps * Dk + 3) & ~3;
    float* sBd = sK + sKAligned;

    for (int t = 0; t < numSteps; ++t) {
        const float* rec = logPtr + (static_cast<LongType>(t) * batch.H + h) * recordFloats;
        if (threadIdx.x == 0) {
            sExpG[t] = rec[0];
        }
        for (int dk = static_cast<int>(threadIdx.x); dk < Dk; dk += static_cast<int>(blockDim.x)) {
            sK[t * Dk + dk] = rec[1 + dk];
        }
        for (int dv = static_cast<int>(threadIdx.x); dv < Dv; dv += static_cast<int>(blockDim.x)) {
            sBd[t * Dv + dv] = rec[1 + Dk + dv];
        }
    }
    __syncthreads();

    const int dvVecs = Dv >> 2;
    if (((Dv & 3) == 0) && (dvVecs <= 32) && ((blockDim.x & 31u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(headState) & 15u) == 0u)) {
        const int warpId = static_cast<int>(threadIdx.x) >> 5;
        const int numWarps = static_cast<int>(blockDim.x) >> 5;
        const int lane = static_cast<int>(threadIdx.x) & 31;
        if (lane < dvVecs) {
            const int dv = lane << 2;
            auto applySteps4 = [&](float4& v, int r) {
                for (int t = 0; t < numSteps; ++t) {
                    const float eg = sExpG[t];
                    const float kt = sK[t * Dk + r];
                    const float4 bd = *reinterpret_cast<const float4*>(sBd + t * Dv + dv);
                    v.x = reproducible::add<float>(reproducible::multiply<float>(eg, v.x),
                                                   reproducible::multiply<float>(bd.x, kt));
                    v.y = reproducible::add<float>(reproducible::multiply<float>(eg, v.y),
                                                   reproducible::multiply<float>(bd.y, kt));
                    v.z = reproducible::add<float>(reproducible::multiply<float>(eg, v.z),
                                                   reproducible::multiply<float>(bd.z, kt));
                    v.w = reproducible::add<float>(reproducible::multiply<float>(eg, v.w),
                                                   reproducible::multiply<float>(bd.w, kt));
                }
            };
            int row = warpId;
            for (; row + numWarps < Dk; row += 2 * numWarps) {
                const int row1 = row + numWarps;
                float4* p0 = reinterpret_cast<float4*>(headState + static_cast<LongType>(row) * Dv + dv);
                float4* p1 = reinterpret_cast<float4*>(headState + static_cast<LongType>(row1) * Dv + dv);
                float4 s0 = __ldcs(p0);
                float4 s1 = __ldcs(p1);
                for (int t = 0; t < numSteps; ++t) {
                    const float eg = sExpG[t];
                    const float kt0 = sK[t * Dk + row];
                    const float kt1 = sK[t * Dk + row1];
                    const float4 bd = *reinterpret_cast<const float4*>(sBd + t * Dv + dv);
                    s0.x = reproducible::add<float>(reproducible::multiply<float>(eg, s0.x),
                                                    reproducible::multiply<float>(bd.x, kt0));
                    s0.y = reproducible::add<float>(reproducible::multiply<float>(eg, s0.y),
                                                    reproducible::multiply<float>(bd.y, kt0));
                    s0.z = reproducible::add<float>(reproducible::multiply<float>(eg, s0.z),
                                                    reproducible::multiply<float>(bd.z, kt0));
                    s0.w = reproducible::add<float>(reproducible::multiply<float>(eg, s0.w),
                                                    reproducible::multiply<float>(bd.w, kt0));
                    s1.x = reproducible::add<float>(reproducible::multiply<float>(eg, s1.x),
                                                    reproducible::multiply<float>(bd.x, kt1));
                    s1.y = reproducible::add<float>(reproducible::multiply<float>(eg, s1.y),
                                                    reproducible::multiply<float>(bd.y, kt1));
                    s1.z = reproducible::add<float>(reproducible::multiply<float>(eg, s1.z),
                                                    reproducible::multiply<float>(bd.z, kt1));
                    s1.w = reproducible::add<float>(reproducible::multiply<float>(eg, s1.w),
                                                    reproducible::multiply<float>(bd.w, kt1));
                }
                __stcs(p0, s0);
                __stcs(p1, s1);
            }
            for (; row < Dk; row += numWarps) {
                float4* p0 = reinterpret_cast<float4*>(headState + static_cast<LongType>(row) * Dv + dv);
                float4 s0 = __ldcs(p0);
                applySteps4(s0, row);
                __stcs(p0, s0);
            }
        }
        return;
    }

    for (int dv = static_cast<int>(threadIdx.x); dv < Dv; dv += static_cast<int>(blockDim.x)) {
        int row = 0;
        for (; row + 3 < Dk; row += 4) {
            float s0 = headState[(row + 0) * Dv + dv];
            float s1 = headState[(row + 1) * Dv + dv];
            float s2 = headState[(row + 2) * Dv + dv];
            float s3 = headState[(row + 3) * Dv + dv];
            for (int t = 0; t < numSteps; ++t) {
                const float eg = sExpG[t];
                const float bd = sBd[t * Dv + dv];
                const float* kt = sK + t * Dk + row;
                s0 = reproducible::add<float>(reproducible::multiply<float>(eg, s0),
                                              reproducible::multiply<float>(bd, kt[0]));
                s1 = reproducible::add<float>(reproducible::multiply<float>(eg, s1),
                                              reproducible::multiply<float>(bd, kt[1]));
                s2 = reproducible::add<float>(reproducible::multiply<float>(eg, s2),
                                              reproducible::multiply<float>(bd, kt[2]));
                s3 = reproducible::add<float>(reproducible::multiply<float>(eg, s3),
                                              reproducible::multiply<float>(bd, kt[3]));
            }
            headState[(row + 0) * Dv + dv] = s0;
            headState[(row + 1) * Dv + dv] = s1;
            headState[(row + 2) * Dv + dv] = s2;
            headState[(row + 3) * Dv + dv] = s3;
        }
        for (; row < Dk; ++row) {
            float s0 = headState[row * Dv + dv];
            for (int t = 0; t < numSteps; ++t) {
                s0 = reproducible::add<float>(reproducible::multiply<float>(sExpG[t], s0),
                                              reproducible::multiply<float>(sBd[t * Dv + dv], sK[t * Dk + row]));
            }
            headState[row * Dv + dv] = s0;
        }
    }
}

/**
 * CUDA kernel: update position_ids for the next decode step.
 *
 * Sets positionIds[0] = newPosition.
 */
// Sets DecodeConfig::recurrentCommitFlag in stream order around one target replay.
static SD_KERNEL void setRecurrentCommitFlagKernel(int32_t* flag, int32_t value) {
    *flag = value;
}

static SD_KERNEL void updatePositionIdsKernel(void* vPositionIds,
                                                LongType newPosition) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        auto posIds = reinterpret_cast<LongType*>(vPositionIds);
        posIds[0] = newPosition;
    }
}

// Round 152: Native Per-Layer Embedding (PLE / Engram) n-gram hash update on GPU.
// Uses shared memory for ctx[16] so STACK:0 LOCAL:0 is guaranteed on sm_89 and sm_121.
// Matches PleNgramHasher.java bit-for-bit in stream order with zero host sync.
static SD_DEVICE SD_INLINE void updatePleNgramIdsDeviceImpl(
    LongType curTok,
    LongType* __restrict__ pleParams,
    LongType* __restrict__ pleOut,
    int ngramSize,
    int headsPerNgram,
    LongType eosTokenId,
    LongType* __restrict__ sCtx) {
    const int nPrev = ngramSize - 1;
    const int totalHeads = nPrev * headsPerNgram;
    LongType* history = pleParams;
    const LongType* multipliers = pleParams + nPrev;
    const LongType* headVocabSizes = multipliers + ngramSize;
    const LongType* headOffsets = headVocabSizes + totalHeads;
    sCtx[0] = curTok;
    bool cut = false;
    for (int s = 1; s < ngramSize; ++s) {
        const LongType prevTok = cut ? static_cast<LongType>(-1) : history[nPrev - s];
        cut = cut || prevTok < 0 || prevTok == eosTokenId;
        sCtx[s] = cut ? eosTokenId : prevTok;
    }
    for (int n = 2; n <= ngramSize; ++n) {
        uint64_t mixed = static_cast<uint64_t>(sCtx[0]) * static_cast<uint64_t>(multipliers[0]);
        for (int j = 1; j < n; ++j) {
            mixed ^= static_cast<uint64_t>(sCtx[j]) * static_cast<uint64_t>(multipliers[j]);
        }
        const int headBase = (n - 2) * headsPerNgram;
        for (int g = 0; g < headsPerNgram; ++g) {
            const int h = headBase + g;
            const uint64_t vocab = static_cast<uint64_t>(headVocabSizes[h]);
            pleOut[h] = static_cast<LongType>(mixed % vocab) + headOffsets[h];
        }
    }
    for (int i = 0; i + 1 < nPrev; ++i) {
        history[i] = history[i + 1];
    }
    if (nPrev > 0) {
        history[nPrev - 1] = curTok;
    }
}

static SD_KERNEL void updatePleNgramIdsFromDeviceTokenKernel(
    const void* __restrict__ vSampledToken,
    LongType logitsVocab,
    LongType* __restrict__ pleParams,
    void* __restrict__ vPleOut,
    int ngramSize,
    int headsPerNgram,
    LongType eosTokenId) {
    __shared__ LongType sCtx[16];
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        LongType tok = *reinterpret_cast<const LongType*>(vSampledToken);
        if (logitsVocab > 0) {
            if (tok < 0) tok = 0;
            else if (tok >= logitsVocab) tok = logitsVocab - 1;
        }
        updatePleNgramIdsDeviceImpl(
            tok, pleParams, reinterpret_cast<LongType*>(vPleOut),
            ngramSize, headsPerNgram, eosTokenId, sCtx);
    }
}

static SD_KERNEL void updatePleNgramIdsFromHostTokenKernel(
    LongType nextTokenId,
    LongType* __restrict__ pleParams,
    void* __restrict__ vPleOut,
    int ngramSize,
    int headsPerNgram,
    LongType eosTokenId) {
    __shared__ LongType sCtx[16];
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        updatePleNgramIdsDeviceImpl(
            nextTokenId, pleParams, reinterpret_cast<LongType*>(vPleOut),
            ngramSize, headsPerNgram, eosTokenId, sCtx);
    }
}

// Round 153: Multi-token [1, W, totalHeads] PLE n-gram hash fill for speculative verification.
// Reads rolling history from pleParams READ-ONLY and hashes inputIds[0 .. activeWindow - 1]
// (padding [activeWindow .. totalWindow - 1] with token 0, matching PleNgramHasher.computeHashIdsInto).
// Uses __shared__ sHist[16] + sCtx[16] for zero local/stack spill on sm_89 and sm_121.
static SD_KERNEL void updatePleNgramIdsWindowKernel(
    const void* __restrict__ vInputIds,
    int activeWindow,
    int totalWindow,
    const LongType* __restrict__ pleParams,
    void* __restrict__ vPleOut,
    int ngramSize,
    int headsPerNgram,
    LongType eosTokenId) {
    __shared__ LongType sHist[16];
    __shared__ LongType sCtx[16];
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        const int nPrev = ngramSize - 1;
        const int totalHeads = nPrev * headsPerNgram;
        const LongType* multipliers = pleParams + nPrev;
        const LongType* headVocabSizes = multipliers + ngramSize;
        const LongType* headOffsets = headVocabSizes + totalHeads;
        const LongType* inIds = reinterpret_cast<const LongType*>(vInputIds);
        LongType* pleOut = reinterpret_cast<LongType*>(vPleOut);
        for (int i = 0; i < nPrev; ++i) {
            sHist[i] = pleParams[i];
        }
        for (int w = 0; w < totalWindow; ++w) {
            const LongType curTok = (w < activeWindow) ? inIds[w] : static_cast<LongType>(0);
            sCtx[0] = curTok;
            bool cut = false;
            for (int s = 1; s < ngramSize; ++s) {
                const LongType prevTok = cut ? static_cast<LongType>(-1) : sHist[nPrev - s];
                cut = cut || prevTok < 0 || prevTok == eosTokenId;
                sCtx[s] = cut ? eosTokenId : prevTok;
            }
            LongType* rowOut = pleOut + static_cast<LongType>(w) * static_cast<LongType>(totalHeads);
            for (int n = 2; n <= ngramSize; ++n) {
                uint64_t mixed = static_cast<uint64_t>(sCtx[0]) * static_cast<uint64_t>(multipliers[0]);
                for (int j = 1; j < n; ++j) {
                    mixed ^= static_cast<uint64_t>(sCtx[j]) * static_cast<uint64_t>(multipliers[j]);
                }
                const int headBase = (n - 2) * headsPerNgram;
                for (int g = 0; g < headsPerNgram; ++g) {
                    const int h = headBase + g;
                    const uint64_t vocab = static_cast<uint64_t>(headVocabSizes[h]);
                    rowOut[h] = static_cast<LongType>(mixed % vocab) + headOffsets[h];
                }
            }
            for (int i = 0; i + 1 < nPrev; ++i) {
                sHist[i] = sHist[i + 1];
            }
            if (nPrev > 0) {
                sHist[nPrev - 1] = curTok;
            }
        }
    }
}

// Round 153: Advance persistent PLE history in pleParams by the consumedCount tokens from inputIds[0..consumedCount-1].
static SD_KERNEL void advancePleHistoryFromDeviceTokensKernel(
    const void* __restrict__ vInputIds,
    int consumedCount,
    LongType* __restrict__ pleParams,
    int ngramSize) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        const int nPrev = ngramSize - 1;
        if (nPrev <= 0 || consumedCount <= 0) return;
        const LongType* inIds = reinterpret_cast<const LongType*>(vInputIds);
        for (int t = 0; t < consumedCount; ++t) {
            for (int i = 0; i + 1 < nPrev; ++i) {
                pleParams[i] = pleParams[i + 1];
            }
            pleParams[nPrev - 1] = inIds[t];
        }
    }
}

static SD_KERNEL void updateTwoPositionIdsKernel(void* vPos0, void* vPos1,
                                                   LongType newPosition) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        if (vPos0 != nullptr) reinterpret_cast<LongType*>(vPos0)[0] = newPosition;
        if (vPos1 != nullptr) reinterpret_cast<LongType*>(vPos1)[0] = newPosition;
    }
}

/**
 * CUDA kernel: update input_ids for the next decode step.
 *
 * Sets inputIds[0] = newTokenId.
 */
static SD_KERNEL void updateInputIdsKernel(void* vInputIds,
                                             LongType newTokenId) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        auto inputIds = reinterpret_cast<LongType*>(vInputIds);
        inputIds[0] = newTokenId;
    }
}

/**
 * CUDA kernel: update causal mask for the next decode step.
 *
 * Sets causalMask[position] = 0.0f (unmask the new position).
 * The causal mask is [1, 1, 1, maskLen] FLOAT for single-token decode,
 * filled with MASK_FILL (-3.4028235e+38f) for masked positions and 0.0f
 * for unmasked positions. Each decode step unmasks one more position.
 */
template <typename T>
static SD_KERNEL void updateCausalMaskKernel(void* vMask,
                                               LongType position,
                                               LongType maskLen) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        auto mask = reinterpret_cast<T*>(vMask);
        if (position < maskLen) {
            mask[position] = static_cast<T>(0);
        }
    }
}

/**
 * Launcher for updateCausalMaskKernel - called via BUILD_SINGLE_SELECTOR.
 */
template <typename T>
static void updateCausalMaskLauncher(const cudaStream_t* stream,
                                      void* vMask,
                                      LongType position,
                                      LongType maskLen) {
    const dim3 dims = getLaunchDims("decode_scalar_update");  // kernel is thread-0/block-0 guarded
    updateCausalMaskKernel<T><<<dims.x, dims.y, dims.z, *stream>>>(vMask, position, maskLen);
}

/**
 * Fused 1-thread MTP step input update: writes positionOffset[0], cachePosition[0],
 * and unmasks causalMask[position] in a single kernel launch (eliminates 2 extra
 * launches per MTP proposal and repair step).
 */
template <typename T>
static SD_KERNEL void updateMtpStepInputsKernel(void* vPosOffset,
                                                void* vCachePos,
                                                void* vMask,
                                                LongType position,
                                                LongType maskLen) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        if (vPosOffset != nullptr) *reinterpret_cast<LongType*>(vPosOffset) = position;
        if (vCachePos != nullptr) *reinterpret_cast<LongType*>(vCachePos) = position;
        if (vMask != nullptr && position >= 0 && position < maskLen) {
            reinterpret_cast<T*>(vMask)[position] = static_cast<T>(0);
        }
    }
}

template <typename T>
static void updateMtpStepInputsLauncher(const cudaStream_t* stream,
                                        void* vPosOffset,
                                        void* vCachePos,
                                        void* vMask,
                                        LongType position,
                                        LongType maskLen) {
    const dim3 dims = getLaunchDims("decode_scalar_update");
    updateMtpStepInputsKernel<T><<<dims.x, dims.y, dims.z, *stream>>>(
        vPosOffset, vCachePos, vMask, position, maskLen);
}

/**
 * Fused 1-thread scalar post-sample state update: combines generated-token store,
 * causal/reformat mask unmasking, position_ids update, and (when non-terminal)
 * next-step input_ids + GGUF position_offset/cache_position updates into a single
 * launch before cudaStreamSynchronize.
 */
static SD_HOST_DEVICE SD_INLINE bool supportsFusedAttnMaskDtype(DataType dtype) {
    switch (dtype) {
        case DataType::INT64:
        case DataType::INT32:
        case DataType::INT16:
        case DataType::INT8:
        case DataType::UINT8:
        case DataType::BOOL:
        case DataType::FLOAT32:
        case DataType::DOUBLE:
#ifdef HAS_FLOAT16
        case DataType::HALF:
#endif
#ifdef HAS_BFLOAT16
        case DataType::BFLOAT16:
#endif
            return true;
        default:
            return false;
    }
}

static SD_DEVICE SD_INLINE void writeAttnMaskOne(void* vMask, LongType pos, LongType maxLen, DataType dtype) {
    if (vMask == nullptr || pos < 0 || pos >= maxLen) return;
    switch (dtype) {
        case DataType::INT64: reinterpret_cast<LongType*>(vMask)[pos] = static_cast<LongType>(1); break;
        case DataType::INT32: reinterpret_cast<int32_t*>(vMask)[pos] = static_cast<int32_t>(1); break;
        case DataType::INT16: reinterpret_cast<int16_t*>(vMask)[pos] = static_cast<int16_t>(1); break;
        case DataType::INT8: reinterpret_cast<int8_t*>(vMask)[pos] = static_cast<int8_t>(1); break;
        case DataType::UINT8: reinterpret_cast<uint8_t*>(vMask)[pos] = static_cast<uint8_t>(1); break;
        case DataType::BOOL: reinterpret_cast<bool*>(vMask)[pos] = true; break;
        case DataType::FLOAT32: reinterpret_cast<float*>(vMask)[pos] = 1.0f; break;
        case DataType::DOUBLE: reinterpret_cast<double*>(vMask)[pos] = 1.0; break;
#ifdef HAS_FLOAT16
        case DataType::HALF: reinterpret_cast<float16*>(vMask)[pos] = static_cast<float16>(1.0f); break;
#endif
#ifdef HAS_BFLOAT16
        case DataType::BFLOAT16: reinterpret_cast<bfloat16*>(vMask)[pos] = static_cast<bfloat16>(1.0f); break;
#endif
        default: break;
    }
}

template <typename T>
static SD_KERNEL void fusedScalarPostSampleUpdateKernel(const LongType* dSampledToken,
                                                        LongType* generatedTokenDst,
                                                        void* vAttnMask,
                                                        LongType attnMaskPos,
                                                        LongType attnMaskLen,
                                                        DataType attnMaskDtype,
                                                        void* vCausalMask,
                                                        LongType causalPos,
                                                        LongType causalLen,
                                                        void* vAttnMaskReformat,
                                                        LongType attnReformatPos,
                                                        LongType attnReformatLen,
                                                        LongType* positionIdsDst,
                                                        LongType currentPosition,
                                                        LongType* inputIdsDst,
                                                        LongType logitsVocab,
                                                        LongType* posScalar0,
                                                        LongType* posScalar1) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        const LongType tok = *dSampledToken;
        if (generatedTokenDst != nullptr) *generatedTokenDst = tok;
        if (vAttnMask != nullptr) {
            writeAttnMaskOne(vAttnMask, attnMaskPos, attnMaskLen, attnMaskDtype);
        }
        if (vCausalMask != nullptr && causalPos >= 0 && causalPos < causalLen) {
            reinterpret_cast<T*>(vCausalMask)[causalPos] = static_cast<T>(0);
        }
        if (vAttnMaskReformat != nullptr && attnReformatPos >= 0 && attnReformatPos < attnReformatLen) {
            reinterpret_cast<T*>(vAttnMaskReformat)[attnReformatPos] = static_cast<T>(0);
        }
        if (positionIdsDst != nullptr) positionIdsDst[0] = currentPosition;
        if (inputIdsDst != nullptr && tok >= 0 && tok < logitsVocab) {
            inputIdsDst[0] = tok;
        }
        if (posScalar0 != nullptr) posScalar0[0] = currentPosition;
        if (posScalar1 != nullptr) posScalar1[0] = currentPosition;
    }
}

template <typename T>
static void fusedScalarPostSampleUpdateLauncher(const cudaStream_t* stream,
                                                const void* dSampledToken,
                                                void* generatedTokenDst,
                                                void* vAttnMask,
                                                LongType attnMaskPos,
                                                LongType attnMaskLen,
                                                DataType attnMaskDtype,
                                                void* vCausalMask,
                                                LongType causalPos,
                                                LongType causalLen,
                                                void* vAttnMaskReformat,
                                                LongType attnReformatPos,
                                                LongType attnReformatLen,
                                                void* positionIdsDst,
                                                LongType currentPosition,
                                                void* inputIdsDst,
                                                LongType logitsVocab,
                                                void* posScalar0,
                                                void* posScalar1) {
    const dim3 dims = getLaunchDims("decode_scalar_update");
    fusedScalarPostSampleUpdateKernel<T><<<dims.x, dims.y, dims.z, *stream>>>(
        reinterpret_cast<const LongType*>(dSampledToken),
        reinterpret_cast<LongType*>(generatedTokenDst),
        vAttnMask, attnMaskPos, attnMaskLen, attnMaskDtype,
        vCausalMask, causalPos, causalLen,
        vAttnMaskReformat, attnReformatPos, attnReformatLen,
        reinterpret_cast<LongType*>(positionIdsDst), currentPosition,
        reinterpret_cast<LongType*>(inputIdsDst), logitsVocab,
        reinterpret_cast<LongType*>(posScalar0),
        reinterpret_cast<LongType*>(posScalar1));
}

template <typename EmbedT>
static SD_KERNEL void fusedScalarPostSampleEmbedKernel(const LongType* dSampledToken,
                                                       LongType* generatedTokenDst,
                                                       void* vAttnMask,
                                                       LongType attnMaskPos,
                                                       LongType attnMaskLen,
                                                       DataType attnMaskDtype,
                                                       LongType* positionIdsDst,
                                                       LongType currentPosition,
                                                       LongType* inputIdsDst,
                                                       LongType logitsVocab,
                                                       LongType* posScalar0,
                                                       LongType* posScalar1,
                                                       const void* vEmbTable,
                                                       void* vOutputEmbed,
                                                       LongType vocabSize,
                                                       LongType hidden,
                                                       LongType tableRowStride) {
    const LongType tok = *dSampledToken;
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        if (generatedTokenDst != nullptr) *generatedTokenDst = tok;
        if (vAttnMask != nullptr) {
            writeAttnMaskOne(vAttnMask, attnMaskPos, attnMaskLen, attnMaskDtype);
        }
        if (positionIdsDst != nullptr) positionIdsDst[0] = currentPosition;
        if (inputIdsDst != nullptr && tok >= 0 && tok < logitsVocab) {
            inputIdsDst[0] = tok;
        }
        if (posScalar0 != nullptr) posScalar0[0] = currentPosition;
        if (posScalar1 != nullptr) posScalar1[0] = currentPosition;
    }
    if (tok >= 0 && tok < vocabSize) {
        auto embTable = reinterpret_cast<const EmbedT*>(vEmbTable);
        auto output = reinterpret_cast<EmbedT*>(vOutputEmbed);
        copyEmbedRowBlock<EmbedT>(embTable + tok * tableRowStride, output, hidden);
    }
}

template <typename EmbedT>
static void fusedScalarPostSampleEmbedLauncher(const cudaStream_t* stream,
                                               const void* dSampledToken,
                                               void* generatedTokenDst,
                                               void* vAttnMask,
                                               LongType attnMaskPos,
                                               LongType attnMaskLen,
                                               DataType attnMaskDtype,
                                               void* positionIdsDst,
                                               LongType currentPosition,
                                               void* inputIdsDst,
                                               LongType logitsVocab,
                                               void* posScalar0,
                                               void* posScalar1,
                                               const void* vEmbTable,
                                               void* vOutputEmbed,
                                               LongType vocabSize,
                                               LongType hidden,
                                               LongType tableRowStride) {
    const dim3 dims = getLaunchDims("decode_embed_lookup");
    fusedScalarPostSampleEmbedKernel<EmbedT><<<dims.x, dims.y, dims.z, *stream>>>(
        reinterpret_cast<const LongType*>(dSampledToken),
        reinterpret_cast<LongType*>(generatedTokenDst),
        vAttnMask, attnMaskPos, attnMaskLen, attnMaskDtype,
        reinterpret_cast<LongType*>(positionIdsDst), currentPosition,
        reinterpret_cast<LongType*>(inputIdsDst), logitsVocab,
        reinterpret_cast<LongType*>(posScalar0),
        reinterpret_cast<LongType*>(posScalar1),
        vEmbTable, vOutputEmbed, vocabSize, hidden, tableRowStride);
}

/**
 * CUDA kernel: remask a rejected speculative suffix in a scalar predictor cache.
 *
 * Predictor KV writes are harmless past the accepted prefix only while the
 * corresponding additive-mask entries remain inaccessible. Later predictor
 * steps overwrite those slots before making them visible again.
 */
template <typename T>
static SD_KERNEL void maskCausalRangeKernel(void* vMask,
                                            LongType begin,
                                            LongType end,
                                            LongType maskLen,
                                            float maskFill) {
    auto mask = reinterpret_cast<T*>(vMask);
    begin = begin < 0 ? 0 : begin;
    end = end > maskLen ? maskLen : end;
    for (LongType position = begin + static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
         position < end;
         position += static_cast<LongType>(gridDim.x) * blockDim.x) {
        mask[position] = static_cast<T>(maskFill);
    }
}

template <typename T>
static void maskCausalRangeLauncher(const cudaStream_t* stream,
                                    void* vMask,
                                    LongType begin,
                                    LongType end,
                                    LongType maskLen) {
    begin = std::max<LongType>(0, begin);
    end = std::min<LongType>(end, maskLen);
    if (begin >= end) return;
    // begin < end holds here (returned above otherwise); the kernel is grid-stride over [begin, end).
    const dim3 dims = getGridStrideLaunchDims("decode_mask_fill", end - begin);
    float maskFill = (sizeof(T) == 2) ? -65504.0f : -1e9f;
    maskCausalRangeKernel<T><<<dims.x, dims.y, dims.z, *stream>>>(
        vMask, begin, end, maskLen, maskFill);
}

template <typename T>
static void unmaskCausalRangeLauncher(const cudaStream_t* stream,
                                      void* vMask,
                                      LongType begin,
                                      LongType end,
                                      LongType maskLen) {
    begin = std::max<LongType>(0, begin);
    end = std::min<LongType>(end, maskLen);
    if (begin >= end) return;
    const dim3 dims = getGridStrideLaunchDims("decode_mask_fill", end - begin);
    maskCausalRangeKernel<T><<<dims.x, dims.y, dims.z, *stream>>>(
        vMask, begin, end, maskLen, 0.0f);
}

/**
 * CUDA kernel: rewrite a single-row 0/1 attention mask to exactly the prefix [0, visibleCount). The draft model
 * rewrites its whole mask before every forward, so no row an earlier (possibly rejected) window wrote can stay
 * visible.
 */
template <typename T>
static SD_KERNEL void setAttentionPrefixKernel(void* vMask,
                                               LongType visibleCount,
                                               LongType maskLen) {
    auto mask = reinterpret_cast<T*>(vMask);
    for (LongType position = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
         position < maskLen;
         position += static_cast<LongType>(gridDim.x) * blockDim.x) {
        mask[position] = position < visibleCount ? static_cast<T>(1) : static_cast<T>(0);
    }
}

template <typename T>
static void setAttentionPrefixLauncher(const cudaStream_t* stream,
                                       void* vMask,
                                       LongType visibleCount,
                                       LongType maskLen) {
    // maskLen >= 1: the draft-model setup requires a non-empty mask.
    const dim3 dims = getGridStrideLaunchDims("decode_mask_fill", maskLen);
    setAttentionPrefixKernel<T><<<dims.x, dims.y, dims.z, *stream>>>(vMask, visibleCount, maskLen);
}

/**
 * CUDA kernel: ids[from, count) = -1, the "no draft" padding sampled verification stops at.
 */
static SD_KERNEL void padDraftIdsKernel(void* vIds, LongType from, LongType count) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        auto ids = reinterpret_cast<LongType*>(vIds);
        for (LongType i = from; i < count; i++) {
            ids[i] = -1;
        }
    }
}

/**
 * Terminal window-mask publication: at a terminal boundary the W-row window
 * mask stops being a verification scratch mask. Row 0 is narrowed to the
 * committed KV prefix [0, committedEnd) and copied to every other row on the
 * decode stream (stream-ordered, no host synchronization), so no row leaves an
 * unconsumed KV slot visible. Every terminal exit that has advanced the
 * position to committedEnd uses this - the proposing path and the scalar
 * (zero-proposal / W=1) path alike.
 */
static void publishCommittedWindowPrefix(const cudaStream_t* stream, NDArray* mask, LongType committedEnd) {
    const LongType rowLen = mask->sizeAt(-1);
    // Row 0 is narrowed in place and then copied to every other row: its remainder is read, so read AND write.
    NDArray::prepareSpecialUse({mask}, {mask});
    BUILD_SINGLE_SELECTOR(mask->dataType(), maskCausalRangeLauncher,
                          (stream, mask->specialBuffer(), committedEnd, rowLen, rowLen),
                          SD_FLOAT_TYPES);
    const size_t rowBytes = static_cast<size_t>(rowLen) * mask->sizeOfT();
    for (LongType row = 1; row < mask->lengthOf() / rowLen; row++) {
        auto maskRowErr = sd::memory::CudaMemoryPool::memcpyAsync(
                        static_cast<char*>(mask->specialBuffer()) + row * rowBytes,
                        mask->specialBuffer(), rowBytes, cudaMemcpyDeviceToDevice, *stream);
        REQUIRE_TRUE(maskRowErr == cudaSuccess, 0,
                     "autoregressive_decode: terminal window-mask row %lld copy failed: %s",
                     (long long)row, cudaGetErrorString(maskRowErr));
    }
    NDArray::registerSpecialUse({mask}, {mask});
}

/**
 * CUDA kernel: refill the GGUF W-wide causal mask for one decode step.
 *
 * The [1,1,W,maxKvLen] additive bias frozen into the plan encodes a linear
 * speculative chain: query slot w sits at absolute position currentPos + w and
 * may attend every column c <= currentPos + w (committed past, lower window
 * slots, self). The freeze-time mask from DecoderInputBuilder encodes that band
 * at the freeze position only, and updateCausalMaskKernel's single flat-index
 * write only ever advances row 0 - draft rows would stay stuck at the freeze
 * geometry. Refill all W rows in-place each step. Inactive rows get the same
 * causal band so their softmax rows stay finite (outputs ignored).
 */
template <typename T>
static SD_KERNEL void refillWindowCausalMaskKernel(void* vMask,
                                                    LongType wMax,
                                                    LongType maxKvLen,
                                                    LongType currentPos,
                                                    float maskFill,
                                                    void* vActualSeqLen = nullptr,
                                                    LongType activeWindow = 0) {
    if (vActualSeqLen != nullptr && blockIdx.x == 0 && threadIdx.x == 0) {
        *reinterpret_cast<LongType*>(vActualSeqLen) = activeWindow;
    }
    LongType totalElems = wMax * maxKvLen;
    auto mask = reinterpret_cast<T*>(vMask);
    for (LongType idx = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < totalElems;
         idx += static_cast<LongType>(gridDim.x) * blockDim.x) {
        LongType w = idx / maxKvLen;
        LongType c = idx % maxKvLen;
        mask[idx] = (c <= currentPos + w) ? static_cast<T>(0.0f) : static_cast<T>(maskFill);
    }
}

template <typename T>
static SD_KERNEL void refillRepairMaskKernel(void* vMask,
                                             LongType wMax,
                                             LongType rowLen,
                                             LongType predictorBase,
                                             float maskFill) {
    const LongType totalElems = wMax * rowLen;
    auto mask = reinterpret_cast<T*>(vMask);
    for (LongType idx = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < totalElems;
         idx += static_cast<LongType>(gridDim.x) * blockDim.x) {
        const LongType row = idx / rowLen;
        const LongType col = idx % rowLen;
        // Rows at/beyond the active prefix see the committed prefix and their
        // own slot so their softmax stays finite (outputs never scattered).
        // Rows inside the active prefix behave identically: the intended
        // K/V-only repair graph prunes attention entirely, so mask content
        // must not feed the returned K/V. If a future repair graph retains
        // attention, this refill is NOT a valid causal chain and the graph
        // must qualify its own mask semantics before use.
        mask[idx] = (col < predictorBase || col == predictorBase + row)
            ? static_cast<T>(0.0f) : static_cast<T>(maskFill);
    }
}

template <typename T>
static void refillRepairMaskLauncher(const cudaStream_t* stream,
                                     void* vMask,
                                     LongType wMax,
                                     LongType rowLen,
                                     LongType predictorBase) {
    const float maskFill = (sizeof(T) == 2) ? -65504.0f : -1e9f;
    const LongType totalElems = wMax * rowLen;  // >= 1: executeMtpRepairBatchCuda requires activeRows >= 1 and a non-empty mask
    const dim3 dims = getGridStrideLaunchDims("decode_mask_fill", totalElems);
    refillRepairMaskKernel<T><<<dims.x, dims.y, dims.z, *stream>>>(
        vMask, wMax, rowLen, predictorBase, maskFill);
}

/**
 * Fused pre-execution setup for executeMtpRepairBatchCuda:
 * copies activeRows token IDs and activeRows hidden rows from the verified
 * step outputs, updates both position and cachePosition scalars to
 * predictorBase, and optionally refills the [wMax, rowLen] repair mask in a
 * single kernel launch instead of 2 D2D memcpys + 2 tiny kernels.
 */
template <typename MaskT>
static SD_KERNEL void prepareMtpRepairBatchInputsKernel(
    void* vIdsDst,
    const void* vIdsSrc,
    LongType activeRows,
    void* vHiddenDst,
    const void* vHiddenSrc,
    size_t hiddenBytes,
    void* vPos0,
    void* vPos1,
    LongType predictorBase,
    void* vMask,
    LongType wMax,
    LongType rowLen,
    float maskFill) {
    const LongType tid = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
    const LongType stride = static_cast<LongType>(gridDim.x) * blockDim.x;
    if (tid == 0) {
        auto* idsDst = reinterpret_cast<LongType*>(vIdsDst);
        const auto* idsSrc = reinterpret_cast<const LongType*>(vIdsSrc);
        for (LongType i = 0; i < activeRows; ++i) {
            idsDst[i] = idsSrc[i];
        }
        *reinterpret_cast<LongType*>(vPos0) = predictorBase;
        *reinterpret_cast<LongType*>(vPos1) = predictorBase;
    }
    if (hiddenBytes > 0) {
        if (((reinterpret_cast<uintptr_t>(vHiddenDst) & 15u) == 0u) &&
            ((reinterpret_cast<uintptr_t>(vHiddenSrc) & 15u) == 0u) &&
            ((hiddenBytes & 15u) == 0u)) {
            auto* dstVec = reinterpret_cast<uint4*>(vHiddenDst);
            const auto* srcVec = reinterpret_cast<const uint4*>(vHiddenSrc);
            const LongType vecCount = static_cast<LongType>(hiddenBytes >> 4);
            for (LongType idx = tid; idx < vecCount; idx += stride) {
                dstVec[idx] = srcVec[idx];
            }
        } else {
            auto* dstBytes = reinterpret_cast<unsigned char*>(vHiddenDst);
            const auto* srcBytes = reinterpret_cast<const unsigned char*>(vHiddenSrc);
            const LongType byteCount = static_cast<LongType>(hiddenBytes);
            for (LongType idx = tid; idx < byteCount; idx += stride) {
                dstBytes[idx] = srcBytes[idx];
            }
        }
    }
    if (vMask != nullptr && wMax > 0 && rowLen > 0) {
        auto* mask = reinterpret_cast<MaskT*>(vMask);
        const LongType totalElems = wMax * rowLen;
        for (LongType idx = tid; idx < totalElems; idx += stride) {
            const LongType row = idx / rowLen;
            const LongType col = idx % rowLen;
            mask[idx] = (col < predictorBase || col == predictorBase + row)
                ? static_cast<MaskT>(0.0f) : static_cast<MaskT>(maskFill);
        }
    }
}

template <typename MaskT>
static void prepareMtpRepairBatchInputsLauncher(const cudaStream_t* stream,
                                                void* vIdsDst,
                                                const void* vIdsSrc,
                                                LongType activeRows,
                                                void* vHiddenDst,
                                                const void* vHiddenSrc,
                                                size_t hiddenBytes,
                                                void* vPos0,
                                                void* vPos1,
                                                LongType predictorBase,
                                                void* vMask,
                                                LongType wMax,
                                                LongType rowLen) {
    const float maskFill = (sizeof(MaskT) == 2) ? -65504.0f : -1e9f;
    const LongType maskElems = (vMask != nullptr && wMax > 0 && rowLen > 0) ? (wMax * rowLen) : 0;
    const LongType hiddenWork = static_cast<LongType>((hiddenBytes + 15u) >> 4);
    const LongType workElems = std::max<LongType>(1, std::max<LongType>(maskElems, hiddenWork));
    const dim3 dims = getGridStrideLaunchDims("decode_mask_fill", workElems);
    prepareMtpRepairBatchInputsKernel<MaskT><<<dims.x, dims.y, dims.z, *stream>>>(
        vIdsDst, vIdsSrc, activeRows, vHiddenDst, vHiddenSrc, hiddenBytes,
        vPos0, vPos1, predictorBase, vMask, wMax, rowLen, maskFill);
}

/**
 * Fused post-repair MTP emit epilogue:
 * remasks future predictor causal mask entries [maskBegin, maskEnd), copies the
 * carried target hidden row to mtpTargetHidden, publishes the next predictor
 * input token + position/cachePosition scalars, and stores the emitted token
 * prefix into generatedTokenIds in one kernel launch.
 */
template <typename MaskT>
static SD_KERNEL void mtpPostRepairEmitKernel(
    void* vMask,
    LongType maskBegin,
    LongType maskEnd,
    LongType maskLen,
    float maskFill,
    void* vMtpHiddenDst,
    const void* vTargetHiddenRowSrc,
    size_t hiddenBytes,
    void* vMtpInputIdsDst,
    const void* vSpecArgmaxSrc,
    LongType carryRow,
    void* vMtpPosOffsetDst,
    void* vMtpCachePosDst,
    LongType nextPredictorRow,
    void* vGenTokensDst,
    LongType prefixToStore) {
    const LongType tid = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
    const LongType stride = static_cast<LongType>(gridDim.x) * blockDim.x;
    if (tid == 0) {
        const auto* specArgmax = reinterpret_cast<const LongType*>(vSpecArgmaxSrc);
        *reinterpret_cast<LongType*>(vMtpInputIdsDst) = specArgmax[carryRow];
        *reinterpret_cast<LongType*>(vMtpPosOffsetDst) = nextPredictorRow;
        *reinterpret_cast<LongType*>(vMtpCachePosDst) = nextPredictorRow;
        if (vGenTokensDst != nullptr && prefixToStore > 0) {
            auto* genTokens = reinterpret_cast<LongType*>(vGenTokensDst);
            for (LongType i = 0; i < prefixToStore; ++i) {
                genTokens[i] = specArgmax[i];
            }
        }
    }
    if (hiddenBytes > 0) {
        if (((reinterpret_cast<uintptr_t>(vMtpHiddenDst) & 15u) == 0u) &&
            ((reinterpret_cast<uintptr_t>(vTargetHiddenRowSrc) & 15u) == 0u) &&
            ((hiddenBytes & 15u) == 0u)) {
            auto* dstVec = reinterpret_cast<uint4*>(vMtpHiddenDst);
            const auto* srcVec = reinterpret_cast<const uint4*>(vTargetHiddenRowSrc);
            const LongType vecCount = static_cast<LongType>(hiddenBytes >> 4);
            for (LongType idx = tid; idx < vecCount; idx += stride) {
                dstVec[idx] = srcVec[idx];
            }
        } else {
            auto* dstBytes = reinterpret_cast<unsigned char*>(vMtpHiddenDst);
            const auto* srcBytes = reinterpret_cast<const unsigned char*>(vTargetHiddenRowSrc);
            const LongType byteCount = static_cast<LongType>(hiddenBytes);
            for (LongType idx = tid; idx < byteCount; idx += stride) {
                dstBytes[idx] = srcBytes[idx];
            }
        }
    }
    if (vMask != nullptr) {
        const LongType begin = maskBegin < 0 ? 0 : maskBegin;
        const LongType end = maskEnd > maskLen ? maskLen : maskEnd;
        if (begin < end) {
            auto* mask = reinterpret_cast<MaskT*>(vMask);
            for (LongType pos = begin + tid; pos < end; pos += stride) {
                mask[pos] = static_cast<MaskT>(maskFill);
            }
        }
    }
}

template <typename MaskT>
static void mtpPostRepairEmitLauncher(const cudaStream_t* stream,
                                      void* vMask,
                                      LongType maskBegin,
                                      LongType maskEnd,
                                      LongType maskLen,
                                      void* vMtpHiddenDst,
                                      const void* vTargetHiddenRowSrc,
                                      size_t hiddenBytes,
                                      void* vMtpInputIdsDst,
                                      const void* vSpecArgmaxSrc,
                                      LongType carryRow,
                                      void* vMtpPosOffsetDst,
                                      void* vMtpCachePosDst,
                                      LongType nextPredictorRow,
                                      void* vGenTokensDst,
                                      LongType prefixToStore) {
    const float maskFill = (sizeof(MaskT) == 2) ? -65504.0f : -1e9f;
    const LongType clampedBegin = std::max<LongType>(0, maskBegin);
    const LongType clampedEnd = std::min<LongType>(maskEnd, maskLen);
    const LongType maskElems = (vMask != nullptr && clampedBegin < clampedEnd) ? (clampedEnd - clampedBegin) : 0;
    const LongType hiddenWork = static_cast<LongType>((hiddenBytes + 15u) >> 4);
    const LongType workElems = std::max<LongType>(1, std::max<LongType>(maskElems, hiddenWork));
    const dim3 dims = getGridStrideLaunchDims("decode_mask_fill", workElems);
    mtpPostRepairEmitKernel<MaskT><<<dims.x, dims.y, dims.z, *stream>>>(
        vMask, clampedBegin, clampedEnd, maskLen, maskFill,
        vMtpHiddenDst, vTargetHiddenRowSrc, hiddenBytes,
        vMtpInputIdsDst, vSpecArgmaxSrc, carryRow,
        vMtpPosOffsetDst, vMtpCachePosDst, nextPredictorRow,
        vGenTokensDst, prefixToStore);
}

/**
 * Fused post-exec MTP draft carry + target input-row wiring:
 * copies mtpHidden -> mtpTargetHidden, writes draftToken -> mtpInputIds[0],
 * and optionally writes draftToken -> inputIds[draftSlot + 1] in one launch.
 */
static SD_KERNEL void mtpDraftCarryAndWireKernel(
    void* vMtpHiddenDst,
    const void* vMtpHiddenSrc,
    size_t hiddenBytes,
    void* vMtpInputIdsDst,
    const void* vDraftPtr,
    void* vTargetInputSlotDst) {
    const LongType tid = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
    const LongType stride = static_cast<LongType>(gridDim.x) * blockDim.x;
    if (tid == 0) {
        const LongType draftToken = *reinterpret_cast<const LongType*>(vDraftPtr);
        *reinterpret_cast<LongType*>(vMtpInputIdsDst) = draftToken;
        if (vTargetInputSlotDst != nullptr) {
            *reinterpret_cast<LongType*>(vTargetInputSlotDst) = draftToken;
        }
    }
    if (hiddenBytes > 0) {
        if (((reinterpret_cast<uintptr_t>(vMtpHiddenDst) & 15u) == 0u) &&
            ((reinterpret_cast<uintptr_t>(vMtpHiddenSrc) & 15u) == 0u) &&
            ((hiddenBytes & 15u) == 0u)) {
            auto* dstVec = reinterpret_cast<uint4*>(vMtpHiddenDst);
            const auto* srcVec = reinterpret_cast<const uint4*>(vMtpHiddenSrc);
            const LongType vecCount = static_cast<LongType>(hiddenBytes >> 4);
            for (LongType idx = tid; idx < vecCount; idx += stride) {
                dstVec[idx] = srcVec[idx];
            }
        } else {
            auto* dstBytes = reinterpret_cast<unsigned char*>(vMtpHiddenDst);
            const auto* srcBytes = reinterpret_cast<const unsigned char*>(vMtpHiddenSrc);
            const LongType byteCount = static_cast<LongType>(hiddenBytes);
            for (LongType idx = tid; idx < byteCount; idx += stride) {
                dstBytes[idx] = srcBytes[idx];
            }
        }
    }
}

static void mtpDraftCarryAndWireLauncher(const cudaStream_t* stream,
                                         void* vMtpHiddenDst,
                                         const void* vMtpHiddenSrc,
                                         size_t hiddenBytes,
                                         void* vMtpInputIdsDst,
                                         const void* vDraftPtr,
                                         void* vTargetInputSlotDst) {
    const LongType workElems = std::max<LongType>(1, static_cast<LongType>((hiddenBytes + 15u) >> 4));
    const dim3 dims = getGridStrideLaunchDims("decode_mask_fill", workElems);
    mtpDraftCarryAndWireKernel<<<dims.x, dims.y, dims.z, *stream>>>(
        vMtpHiddenDst, vMtpHiddenSrc, hiddenBytes,
        vMtpInputIdsDst, vDraftPtr, vTargetInputSlotDst);
}

// ─── Round 181: DFlash2 block-diffusion drafter CUDA kernels ────────────────
static SD_KERNEL void prepareDflashBlockInputsKernel(
    const LongType* __restrict__ targetInputIds,
    LongType* __restrict__ dflashInputIds,
    LongType* __restrict__ dflashAnchorId,
    LongType* __restrict__ dflashPosOffset,
    LongType* __restrict__ dflashCachePos,
    float* __restrict__ dflashCausalMask,
    LongType currentPos,
    int blockSize,
    LongType maskTokenId,
    int slidingWindow,
    LongType maskLen) {
    const LongType tid = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (tid == 0) {
        const LongType anchor = targetInputIds[0];
        dflashInputIds[0] = anchor;
        dflashAnchorId[0] = anchor;
        for (int w = 1; w < blockSize; ++w) {
            dflashInputIds[w] = maskTokenId;
        }
        dflashPosOffset[0] = currentPos;
        dflashCachePos[0] = currentPos;
    }
    const LongType totalMask = static_cast<LongType>(blockSize) * maskLen;
    const LongType stride = static_cast<LongType>(gridDim.x) * blockDim.x;
    for (LongType idx = tid; idx < totalMask; idx += stride) {
        const LongType w = idx / maskLen;
        const LongType col = idx - w * maskLen;
        const LongType qPos = currentPos + w;
        const LongType winStart = (slidingWindow > 0 && qPos >= static_cast<LongType>(slidingWindow))
                                      ? (qPos - static_cast<LongType>(slidingWindow - 1))
                                      : 0;
        dflashCausalMask[idx] = (col >= winStart && col <= qPos) ? 0.0f : -1e9f;
    }
}

static SD_KERNEL void copyDflashDraftsKernel(
    const LongType* __restrict__ dflashDraftIds,
    LongType* __restrict__ targetInputIds,
    LongType* __restrict__ mtpDraftDevice,
    int propose) {
    const int tid = static_cast<int>(threadIdx.x);
    if (tid < propose) {
        const LongType tok = dflashDraftIds[tid];
        targetInputIds[tid + 1] = tok;
        mtpDraftDevice[tid] = tok;
    }
}

static SD_KERNEL void setDflashKvPosKernel(LongType* __restrict__ dflashKvPosOffset, LongType basePosition) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        dflashKvPosOffset[0] = basePosition;
    }
}

/**
 * Fused speculative-step tail scalar update: writes positionIds, inputIds[0],
 * and up to two GGUF in-graph position scalars (position_offset, cache_position)
 * in a single 1-thread launch instead of 4 separate launches.
 */
static SD_KERNEL void updateSpeculativeTailScalarsKernel(
    void* vPosIds,
    LongType posIdsVal,
    void* vInputIds,
    LongType nextTokenId,
    void* vScalar0,
    LongType scalar0Val,
    void* vScalar1,
    LongType scalar1Val) {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        if (vPosIds != nullptr) {
            *reinterpret_cast<LongType*>(vPosIds) = posIdsVal;
        }
        if (vInputIds != nullptr) {
            *reinterpret_cast<LongType*>(vInputIds) = nextTokenId;
        }
        if (vScalar0 != nullptr) {
            *reinterpret_cast<LongType*>(vScalar0) = scalar0Val;
        }
        if (vScalar1 != nullptr) {
            *reinterpret_cast<LongType*>(vScalar1) = scalar1Val;
        }
    }
}

template <typename T>
static void refillWindowCausalMaskLauncher(const cudaStream_t* stream,
                                           void* vMask,
                                           LongType wMax,
                                           LongType maxKvLen,
                                           LongType currentPos,
                                           void* vActualSeqLen = nullptr,
                                           LongType activeWindow = 0) {
    // Match DecoderInputBuilder.buildInGraphWindowMask fill values: -65504 for
    // 2-byte float types (half/bfloat16 - exp() underflows to 0 either way),
    // -1e9 for float/double.
    float maskFill = (sizeof(T) == 2) ? -65504.0f : -1e9f;
    LongType totalElems = wMax * maxKvLen;  // >= 2: the caller requires sizeAt(2) > 1 and currentPosition < causalMaskLen
    const dim3 dims = getGridStrideLaunchDims("decode_mask_fill", totalElems);
    refillWindowCausalMaskKernel<T><<<dims.x, dims.y, dims.z, *stream>>>(
        vMask, wMax, maxKvLen, currentPos, maskFill, vActualSeqLen, activeWindow);
}

/**
 * CUDA kernel: build initial attention mask from prefill length.
 *
 * Sets mask[0..prefillSeqLen-1] = 1, rest stays 0.
 * Mask is pre-zeroed by the caller.
 */
template <typename T>
static SD_KERNEL void buildInitialMaskKernel(void* vMask, LongType prefillSeqLen, LongType maxKvLen) {
    const LongType limit = prefillSeqLen < maxKvLen ? prefillSeqLen : maxKvLen;
    for (LongType idx = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x; idx < limit;
         idx += static_cast<LongType>(gridDim.x) * blockDim.x) {
        reinterpret_cast<T*>(vMask)[idx] = static_cast<T>(1);
    }
}

/**
 * Launcher for buildInitialMaskKernel.
 */
template <typename T>
static void buildInitialMaskLauncher(const cudaStream_t* stream, void* vMask,
                                      LongType prefillSeqLen, LongType maxKvLen) {
    const dim3 dims = getGridStrideLaunchDims("decode_mask_fill", prefillSeqLen);
    buildInitialMaskKernel<T><<<dims.x, dims.y, dims.z, *stream>>>(vMask, prefillSeqLen, maxKvLen);
}

// --- ADR 0106 Phase 1: Window substrate CUDA kernels -------------------------

/**
 * CUDA kernel: fill the fixed [1,1,W_max,past+W_max] window attention mask for one step.
 *
 * Each thread handles one element of the mask. The mask layout (flattened [W_max*(past+W_max)]):
 *   row w, col k: maskData[w*(past+W_max) + k]
 *     = 0.0f  if k < currentPos           (attend to past KV)
 *     = 0.0f  if k == currentPos + w      (attend to self, causal)
 *     = MASK_FILL otherwise               (masked)
 *   rows w >= activeWindow: entirely MASK_FILL
 *
 * Grid: 1D over all elements. One block sufficient for W_max <= 32, rowLen <= 4096.
 */
static SD_KERNEL void fillWindowMaskKernel(void* vMask,
                                            LongType wMax,
                                            LongType rowLen,
                                            LongType currentPos,
                                            LongType activeWindow,
                                            float maskFill) {
        LongType totalElems = wMax * rowLen;
        for (LongType idx = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
             idx < totalElems;
             idx += static_cast<LongType>(gridDim.x) * blockDim.x) {
            LongType w = idx / rowLen;
            LongType k = idx % rowLen;
            float val;
            if (w >= activeWindow) {
                // The asl=1 rerun consumes row 0 only. Rows past the active
                // window must present the width-1 scalar geometry to the frozen
                // plan (fully-masked readout is what the greedy scalar pass
                // sees), not the verification causal band: fused attention /
                // GEMM reduction order over the verification band is what
                // produced the W-vs-greedy row-0 flip at step 99 (1536 vs 5218).
                val = maskFill;
            } else if (k <= currentPos + w) {
                // Keep inactive fixed-width rows causal too: all-masked softmax rows can
                // contaminate fused W-wide kernels. activeWindow gates recurrent commits.
                val = 0.0f;
            } else {
                val = maskFill;   // mask future positions
            }
            reinterpret_cast<float*>(vMask)[idx] = val;
        }
}

/**
 * CUDA kernel: fill the fixed [1, W_max] window position grid for one step.
 *
 * grid[w] = currentPos + w  for w < activeWindow
 * grid[w] = currentPos      for w >= activeWindow (irrelevant; masked)
 */
static SD_KERNEL void fillWindowPositionGridKernel(void* vPos,
                                                    LongType wMax,
                                                    LongType currentPos,
                                                    LongType activeWindow) {
    for (LongType w = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x; w < wMax; w += static_cast<LongType>(gridDim.x) * blockDim.x) {
        LongType pos = (w < activeWindow) ? (currentPos + w) : currentPos;
        reinterpret_cast<LongType*>(vPos)[w] = pos;
    }
}

// --- Argmax helper (greedy decode) -------------------------------------------

/**
 * SHARED REDUCTION CONTRACT (one comparison
 * helper for BOTH the single-row and multi-row argmax kernels so the two
 * selectors can never diverge again):
 *
 *   1. A candidate whose index is inside [0, vocabSize) is VALID; a thread
 *      that saw no element carries the INVALID candidate (idx = vocabSize)
 *      and can never win — its synthetic value must not beat real logits
 *      (the old -1e30 init let an absent thread return vocabSize for
 *      very-negative finite rows).
 *   2. Among valid candidates: larger value wins.
 *   3. On EXACT ties: the SMALLER vocabulary index wins (CPU lowest-index
 *      contract; NaN compares false under both > and <, so an all-NaN chunk
 *      keeps its entry without propagating NaN — the per-row validity flag
 *      reports NaN content separately).
 *
 * CUDA max-reduction identity: the absent candidate uses -inf as its value
 * (NVIDIA reduction convention) plus the explicit invalid-index exclusion,
 * making the empty-thread and all--inf cases well-defined.
 */
template <typename T>
static SD_DEVICE inline bool argmaxTakeOther(T currentVal, LongType currentIdx,
                                             T otherVal, LongType otherIdx,
                                             LongType vocabSize) {
    const bool currentValid = currentIdx < vocabSize;
    const bool otherValid = otherIdx < vocabSize;
    if (!otherValid) return false;             // absent candidate never wins
    if (!currentValid) return true;            // a real candidate beats absent
    if (otherVal > currentVal) return true;    // larger value wins
    // Exact tie: smaller vocabulary index wins (CPU lowest-index contract).
    // NaN compares false under both > and ==, so an all-NaN chunk keeps its
    // entry without propagating NaN; the validity flag reports NaN content.
    return otherVal == currentVal && otherIdx < currentIdx;
}

/**
 * Per-row validity code written by the validity argmax variants:
 *   kArgmaxRowValid (0)       - the row has an unmasked, non-NaN maximum.
 *   kArgmaxRowNaN (1)         - some value in the FULL row is NaN.
 *   kArgmaxRowNoCandidate (2) - no NaN, and every column is masked
 *                               (tokenSampleIsMasked): the row's maximum is at
 *                               or below the dtype sentinel -maskSentinelOrMax<T>.
 * The argmax slot of a NoCandidate row still holds an in-range index (the
 * lowest masked column), so device consumers stay in bounds; the HOST gates
 * treat the code as the token_sample no-candidate terminal (token == V) and
 * fail before the row's token is accepted, committed, called back or
 * uploaded. Derived by thread 0 from the already-reduced row maximum - no
 * extra collective, no extra traversal, no extra sync.
 */
static constexpr LongType kArgmaxRowValid = 0;
static constexpr LongType kArgmaxRowNaN = 1;
static constexpr LongType kArgmaxRowNoCandidate = 2;

template <typename T, typename AccT>
static SD_DEVICE inline LongType argmaxRowValidityAcc(bool rowHasNaN, AccT rowMax) {
    if (rowHasNaN) return kArgmaxRowNaN;
    return tokenSampleIsMasked<T, AccT>(rowMax)
        ? kArgmaxRowNoCandidate : kArgmaxRowValid;
}

template <typename T>
static SD_DEVICE inline LongType argmaxRowValidity(bool rowHasNaN, T rowMax) {
    using MaskAccT = typename std::conditional<std::is_same<T, double>::value, double, float>::type;
    return argmaxRowValidityAcc<T, MaskAccT>(rowHasNaN, static_cast<MaskAccT>(rowMax));
}

// Block-wide argmax reduction under argmaxTakeOther (larger value wins; exact ties
// resolve to the smaller index; absent index >= vocabSize never wins). Uses warp
// shuffles (1 __syncthreads instead of log2(blockDim.x)) when blockDim.x >= 32.
// AccT is float or double (natively supported by __shfl_down_sync).
template <typename AccT>
static SD_DEVICE inline void argmaxBlockReduce(AccT* sMaxVal, LongType* sMaxIdx,
                                               AccT localMax, LongType localIdx,
                                               LongType vocabSize) {
    if (blockDim.x >= 32) {
        const int lane = static_cast<int>(threadIdx.x) & 31;
        const int warpId = static_cast<int>(threadIdx.x) >> 5;
        const int numWarps = static_cast<int>(blockDim.x) >> 5;
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            const AccT otherVal = __shfl_down_sync(0xffffffffu, localMax, offset);
            const LongType otherIdx = __shfl_down_sync(0xffffffffu, localIdx, offset);
            if (argmaxTakeOther(localMax, localIdx, otherVal, otherIdx, vocabSize)) {
                localMax = otherVal;
                localIdx = otherIdx;
            }
        }
        if (lane == 0) {
            sMaxVal[warpId] = localMax;
            sMaxIdx[warpId] = localIdx;
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            AccT bestVal = sMaxVal[0];
            LongType bestIdx = sMaxIdx[0];
            for (int w = 1; w < numWarps; ++w) {
                if (argmaxTakeOther(bestVal, bestIdx, sMaxVal[w], sMaxIdx[w], vocabSize)) {
                    bestVal = sMaxVal[w];
                    bestIdx = sMaxIdx[w];
                }
            }
            sMaxVal[0] = bestVal;
            sMaxIdx[0] = bestIdx;
        }
        return;
    }

    sMaxVal[threadIdx.x] = localMax;
    sMaxIdx[threadIdx.x] = localIdx;
    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (static_cast<int>(threadIdx.x) < stride) {
            if (argmaxTakeOther(sMaxVal[threadIdx.x], sMaxIdx[threadIdx.x],
                                sMaxVal[threadIdx.x + stride], sMaxIdx[threadIdx.x + stride],
                                vocabSize)) {
                sMaxVal[threadIdx.x] = sMaxVal[threadIdx.x + stride];
                sMaxIdx[threadIdx.x] = sMaxIdx[threadIdx.x + stride];
            }
        }
        __syncthreads();
    }
}

/**
 * CUDA kernel: find argmax over a float/half row [vocabSize].
 * Writes the index to output[0] as INT64.
 *
 * Single-block fallback for small vocabularies or when cross-block reduction
 * staging is unavailable. With kWriteValidity the kernel additionally writes
 * output[1] = validity code (NaN / NoCandidate / Valid).
 */
template <typename T, bool kWriteValidity = false>
static SD_KERNEL void argmaxKernel(const void* vLogits, void* vOutput, LongType vocabSize) {
    using AccT = typename std::conditional<std::is_same<T, double>::value, double, float>::type;
    extern __shared__ char smem[];
    auto sMaxVal = reinterpret_cast<AccT*>(smem);
    auto sMaxIdx = reinterpret_cast<LongType*>(sMaxVal + blockDim.x);

    auto logits = reinterpret_cast<const T*>(vLogits);
    auto output = reinterpret_cast<LongType*>(vOutput);

    AccT localMax;
    LongType localIdx;
    bool localNan = false;
    argmaxScanRow<T, AccT>(logits, vocabSize, 1, localMax, localIdx, kWriteValidity, localNan);

    argmaxBlockReduce<AccT>(sMaxVal, sMaxIdx, localMax, localIdx, vocabSize);

    // Full-row validity reduction: uniform cooperative call, no shared memory.
    unsigned blockNan = kWriteValidity
        ? static_cast<unsigned>(__syncthreads_or(localNan ? 1 : 0)) : 0u;

    if (threadIdx.x == 0) {
        output[0] = sMaxIdx[0];
        if (kWriteValidity) output[1] = argmaxRowValidityAcc<T, AccT>(blockNan != 0, sMaxVal[0]);
    }
}

/**
 * Two-stage split-row argmax (stage 1): block (chunk, row) reduces contiguous
 * columns [chunk * chunkLen, min(vocabSize, (chunk + 1) * chunkLen)) of row
 * `row` to one (AccT, LongType[, unsigned nanFlag]) partial in staging memory.
 *
 * Lets large vocabularies (50k-260k) with small row counts (1 for MTP draft,
 * 5 for speculative verify) saturate all SMs instead of streaming 1-5 MB
 * through 1-5 blocks. Exact bit-for-bit parity with single-block argmaxKernel /
 * argmaxMultiRowKernel because argmaxTakeOther is a strict total order
 * (value DESC, index ASC, ABSENT last) and NaN detection is a pure boolean OR.
 */
template <typename T, bool kTrackValidity>
static SD_KERNEL void argmaxSplitKernel(const void* vLogits,
                                        typename std::conditional<std::is_same<T, double>::value, double, float>::type* partialVal,
                                        LongType* partialIdx,
                                        unsigned int* partialNan,
                                        LongType numRows,
                                        LongType vocabSize,
                                        LongType chunkLen) {
    using AccT = typename std::conditional<std::is_same<T, double>::value, double, float>::type;
    extern __shared__ char smem[];
    auto sMaxVal = reinterpret_cast<AccT*>(smem);
    auto sMaxIdx = reinterpret_cast<LongType*>(sMaxVal + blockDim.x);

    const LongType chunk = static_cast<LongType>(blockIdx.x);
    const LongType row = static_cast<LongType>(blockIdx.y);
    if (row >= numRows) return;

    const auto* logits = reinterpret_cast<const T*>(vLogits) + row * vocabSize;
    const LongType begin = chunk * chunkLen;
    const LongType end = sd::math::sd_min<LongType>(vocabSize, begin + chunkLen);

    AccT localMax;
    LongType localIdx;
    bool localNan = false;
    argmaxScanRange<T, AccT>(logits, begin, end, vocabSize, 1, localMax, localIdx, kTrackValidity, localNan);

    argmaxBlockReduce<AccT>(sMaxVal, sMaxIdx, localMax, localIdx, vocabSize);

    const unsigned int chunkNan = kTrackValidity
        ? static_cast<unsigned int>(__syncthreads_or(localNan ? 1 : 0)) : 0u;

    if (threadIdx.x == 0) {
        const LongType slot = row * static_cast<LongType>(gridDim.x) + chunk;
        partialVal[slot] = sMaxVal[0];
        partialIdx[slot] = sMaxIdx[0];
        if (kTrackValidity && partialNan != nullptr) {
            partialNan[slot] = chunkNan;
        }
    }
}

/**
 * Two-stage split-row argmax (stage 2): block `row` merges the `splits`
 * partials for row `row` under argmaxTakeOther and writes output[row]
 * (plus output[1] or validityPtr[row] when kWriteValidity is true).
 */
template <typename T, bool kWriteValidity, bool kClampAbsentToZero, bool kValidityAdjacent>
static SD_KERNEL void argmaxMergeKernel(const typename std::conditional<std::is_same<T, double>::value, double, float>::type* partialVal,
                                        const LongType* partialIdx,
                                        const unsigned int* partialNan,
                                        void* vOutput,
                                        void* validityPtr,
                                        LongType numRows,
                                        LongType splits,
                                        LongType vocabSize) {
    using AccT = typename std::conditional<std::is_same<T, double>::value, double, float>::type;
    extern __shared__ char smem[];
    auto sMaxVal = reinterpret_cast<AccT*>(smem);
    auto sMaxIdx = reinterpret_cast<LongType*>(sMaxVal + blockDim.x);

    const LongType row = static_cast<LongType>(blockIdx.x);
    if (row >= numRows) return;

    AccT localMax = -static_cast<AccT>(DataTypeUtils::maskSentinelOrMax<T>());
    LongType localIdx = vocabSize;  // ABSENT
    bool localNan = false;
    const LongType base = row * splits;
    for (LongType c = threadIdx.x; c < splits; c += blockDim.x) {
        const LongType slot = base + c;
        const AccT val = partialVal[slot];
        const LongType idx = partialIdx[slot];
        if (argmaxTakeOther(localMax, localIdx, val, idx, vocabSize)) {
            localMax = val;
            localIdx = idx;
        }
        if (kWriteValidity && partialNan != nullptr && partialNan[slot] != 0u) {
            localNan = true;
        }
    }

    argmaxBlockReduce<AccT>(sMaxVal, sMaxIdx, localMax, localIdx, vocabSize);

    const unsigned int rowNan = kWriteValidity
        ? static_cast<unsigned int>(__syncthreads_or(localNan ? 1 : 0)) : 0u;

    if (threadIdx.x == 0) {
        auto* output = reinterpret_cast<LongType*>(vOutput);
        const LongType winner = sMaxIdx[0];
        output[row] = (kClampAbsentToZero && winner >= vocabSize) ? 0 : winner;
        if (kWriteValidity) {
            const LongType code = argmaxRowValidityAcc<T, AccT>(rowNan != 0u, sMaxVal[0]);
            if (kValidityAdjacent) {
                output[1] = code;
            } else if (validityPtr != nullptr) {
                reinterpret_cast<LongType*>(validityPtr)[row] = code;
            }
        }
    }
}

// Cross-block staging budget inside context->getReductionPointer() (matches
// token_sample.cu's [0, 65536) region below legacy reduce_same ticket slots).
static constexpr LongType kDecodeArgmaxStagingBytes = 65536;
static constexpr LongType kDecodeArgmaxMinColsPerThread = 2;

template <typename AccT>
static inline bool computeDecodeArgmaxSplit(LaunchContext* context, LongType numRows, LongType vocabSize,
                                            bool trackValidity, dim3& outSplitDims, LongType& outSplits,
                                            LongType& outChunkLen, AccT*& outPartialVal, LongType*& outPartialIdx,
                                            unsigned int*& outPartialNan) {
    void* staging = context != nullptr ? context->getReductionPointer() : nullptr;
    if (staging == nullptr || numRows <= 0 || numRows > 65535 || vocabSize <= 0) return false;
    const dim3 splitDims = getLaunchDims("token_sample");
    const LongType threads = static_cast<LongType>(splitDims.y);
    const LongType gridCap = static_cast<LongType>(splitDims.x);
    if (gridCap <= 1 || threads == 0 || (threads & (threads - 1)) != 0) return false;

    const LongType minColsPerBlock = threads * kDecodeArgmaxMinColsPerThread;
    const LongType byWork = vocabSize / minColsPerBlock;
    const LongType byGrid = gridCap / numRows;
    const LongType partialBytes = static_cast<LongType>(sizeof(AccT) + sizeof(LongType) + (trackValidity ? sizeof(unsigned int) : 0)) + 8;
    const LongType byStaging = kDecodeArgmaxStagingBytes / (partialBytes * numRows);
    LongType splits = sd::math::sd_min<LongType>(byWork, sd::math::sd_min<LongType>(byGrid, byStaging));
    if (splits <= 1) return false;

    // Round chunkLen up to a multiple of 8 elements so every split chunk starts on a
    // 16-byte boundary for both 4-byte (float4) and 2-byte (uint4) vectorized loads.
    const LongType rawChunkLen = (vocabSize + splits - 1) / splits;
    const LongType chunkLen = (rawChunkLen + 7) & ~static_cast<LongType>(7);
    splits = (vocabSize + chunkLen - 1) / chunkLen;
    if (splits <= 1) return false;

    const LongType numPartials = numRows * splits;
    const LongType valBytes = ((numPartials * static_cast<LongType>(sizeof(AccT)) + 7) / 8) * 8;
    const LongType idxBytes = numPartials * static_cast<LongType>(sizeof(LongType));
    const LongType nanBytes = trackValidity ? numPartials * static_cast<LongType>(sizeof(unsigned int)) : 0;
    if (valBytes + idxBytes + nanBytes > kDecodeArgmaxStagingBytes) return false;

    auto* base = reinterpret_cast<int8_t*>(staging);
    outSplitDims = splitDims;
    outSplits = splits;
    outChunkLen = chunkLen;
    outPartialVal = reinterpret_cast<AccT*>(base);
    outPartialIdx = reinterpret_cast<LongType*>(base + valBytes);
    outPartialNan = trackValidity ? reinterpret_cast<unsigned int*>(base + valBytes + idxBytes) : nullptr;
    return true;
}

/**
 * Launcher for argmaxKernel - called via BUILD_SINGLE_SELECTOR.
 */
template <typename T>
static void argmaxLauncher(const cudaStream_t* stream, const void* logitsPtr,
                            void* outputPtr, LongType vocabSize, LaunchContext* context) {
    using AccT = typename std::conditional<std::is_same<T, double>::value, double, float>::type;
    dim3 splitDims;
    LongType splits = 1;
    LongType chunkLen = vocabSize;
    AccT* partialVal = nullptr;
    LongType* partialIdx = nullptr;
    unsigned int* partialNan = nullptr;
    if (computeDecodeArgmaxSplit<AccT>(context, 1, vocabSize, false, splitDims, splits, chunkLen,
                                       partialVal, partialIdx, partialNan)) {
        const size_t smemSize = std::max<size_t>(
            static_cast<size_t>(splitDims.y) * (sizeof(AccT) + sizeof(LongType)),
            static_cast<size_t>(splitDims.z));
        dim3 splitGrid(static_cast<unsigned int>(splits), 1u, 1u);
        argmaxSplitKernel<T, false><<<splitGrid, splitDims.y, smemSize, *stream>>>(
            logitsPtr, partialVal, partialIdx, nullptr, 1, vocabSize, chunkLen);
        argmaxMergeKernel<T, false, false, false><<<1u, splitDims.y, smemSize, *stream>>>(
            partialVal, partialIdx, nullptr, outputPtr, nullptr, 1, splits, vocabSize);
        return;
    }
    const dim3 dims = getLaunchDims("decode_argmax");
    const size_t smemSize =
        std::max<size_t>(static_cast<size_t>(dims.y) * (sizeof(AccT) + sizeof(LongType)), static_cast<size_t>(dims.z));
    argmaxKernel<T><<<dims.x, dims.y, smemSize, *stream>>>(logitsPtr, outputPtr, vocabSize);
}

// ── Confidence-gated adaptive MTP early-exit helpers ─────────────────────────
// Optional opt-in knob (ND4J_MTP_CONFIDENCE_THRESHOLD in (0, 1], default 0 = off).
// Reads the exact probability of the drawn draft token for slot `slot` so the
// MTP proposal loop can stop drafting early when cumulative draft probability
// drops below threshold (100% lossless for greedy and sampled verify). Kept
// opt-in because under sampled decode (T > 0), acceptance min(1, p_target/p_draft)
// can be 1.0 even when p_draft is low, so gating on cumDraftProb < 0.20 at K=4
// cut accepted tokens/step more than step latency (-3.6% to -7.4% tok/s on
// Qwen3.8-27B-NVFP4 Spark GB10), whereas K=6..7 bursts benefit from opt-in gating.

static float parseMtpConfidenceThreshold() {
    const char* env = std::getenv("ND4J_MTP_CONFIDENCE_THRESHOLD");
    if (env == nullptr || env[0] == '\0') return 0.0f;
    if (std::strcmp(env, "0") == 0 || std::strcmp(env, "off") == 0 ||
        std::strcmp(env, "OFF") == 0 || std::strcmp(env, "false") == 0 ||
        std::strcmp(env, "FALSE") == 0) {
        return 0.0f;
    }
    char* endPtr = nullptr;
    float val = std::strtof(env, &endPtr);
    if (endPtr == env || !std::isfinite(val) || val <= 0.0f) return 0.0f;
    return val > 1.0f ? 1.0f : val;
}

static SD_KERNEL void readMtpSampledDraftProbKernel(const float* __restrict__ draftProbs,
                                                    LongType slot,
                                                    LongType vocab,
                                                    const LongType* __restrict__ draftIds,
                                                    float* __restrict__ outProb) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        const LongType tok = draftIds[slot];
        float p = 0.0f;
        if (tok >= 0 && tok < vocab) {
            p = draftProbs[slot * vocab + tok];
            if (!isfinite(p) || p < 0.0f) p = 0.0f;
            if (p > 1.0f) p = 1.0f;
        }
        outProb[0] = p;
    }
}

static constexpr unsigned int kMtpConfSplits = 32u;
static constexpr unsigned int kMtpConfThreads = 256u;

template <typename T>
static SD_KERNEL void mtpGreedyDraftProbSplitKernel(const void* __restrict__ vLogits,
                                                    const LongType* __restrict__ draftIds,
                                                    LongType slot,
                                                    LongType vocabSize,
                                                    float* __restrict__ partials) {
    __shared__ float sSum[kMtpConfThreads];
    const LongType tok = draftIds[slot];
    if (tok < 0 || tok >= vocabSize) {
        if (threadIdx.x == 0) partials[blockIdx.x] = 0.0f;
        return;
    }
    const auto* logits = reinterpret_cast<const T*>(vLogits);
    const float maxVal = static_cast<float>(logits[tok]);
    if (!isfinite(maxVal)) {
        if (threadIdx.x == 0) partials[blockIdx.x] = 0.0f;
        return;
    }
    float localSum = 0.0f;
    const LongType tid = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
    const LongType stride = static_cast<LongType>(gridDim.x) * blockDim.x;
    for (LongType i = tid; i < vocabSize; i += stride) {
        const float v = static_cast<float>(logits[i]);
        if (isfinite(v)) {
            localSum += expf(fminf(v - maxVal, 0.0f));
        }
    }
    sSum[threadIdx.x] = localSum;
    __syncthreads();
    for (unsigned int s = kMtpConfThreads / 2u; s > 0u; s >>= 1u) {
        if (threadIdx.x < s) sSum[threadIdx.x] += sSum[threadIdx.x + s];
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        partials[blockIdx.x] = sSum[0];
    }
}

static SD_KERNEL void mtpGreedyDraftProbMergeKernel(const float* __restrict__ partials,
                                                    unsigned int splits,
                                                    float* __restrict__ outProb) {
    __shared__ float sMerge[kMtpConfSplits];
    const unsigned int tid = threadIdx.x;
    sMerge[tid] = (tid < splits) ? partials[tid] : 0.0f;
    __syncthreads();
    for (unsigned int s = kMtpConfSplits / 2u; s > 0u; s >>= 1u) {
        if (tid < s) sMerge[tid] += sMerge[tid + s];
        __syncthreads();
    }
    if (tid == 0) {
        const float total = sMerge[0];
        float p = (isfinite(total) && total >= 1.0f) ? (1.0f / total) : 0.0f;
        if (p > 1.0f) p = 1.0f;
        outProb[0] = p;
    }
}

template <typename T>
static void mtpGreedyDraftProbLauncher(const cudaStream_t* stream,
                                       const void* logitsPtr,
                                       const LongType* draftIds,
                                       LongType slot,
                                       LongType vocabSize,
                                       float* partials,
                                       float* outProb) {
    mtpGreedyDraftProbSplitKernel<T><<<kMtpConfSplits, kMtpConfThreads, 0, *stream>>>(
        logitsPtr, draftIds, slot, vocabSize, partials);
    mtpGreedyDraftProbMergeKernel<<<1u, kMtpConfSplits, 0, *stream>>>(
        partials, kMtpConfSplits, outProb);
}

/**
 * Launcher for the two-slot validity variant: output[0] = argmax,
 * output[1] = full-row NaN/NoCandidate validity code.
 */
template <typename T>
static void argmaxValidityLauncher(const cudaStream_t* stream, const void* logitsPtr,
                                   void* outputPtr, LongType vocabSize, LaunchContext* context) {
    using AccT = typename std::conditional<std::is_same<T, double>::value, double, float>::type;
    dim3 splitDims;
    LongType splits = 1;
    LongType chunkLen = vocabSize;
    AccT* partialVal = nullptr;
    LongType* partialIdx = nullptr;
    unsigned int* partialNan = nullptr;
    if (computeDecodeArgmaxSplit<AccT>(context, 1, vocabSize, true, splitDims, splits, chunkLen,
                                       partialVal, partialIdx, partialNan)) {
        const size_t smemSize = std::max<size_t>(
            static_cast<size_t>(splitDims.y) * (sizeof(AccT) + sizeof(LongType)),
            static_cast<size_t>(splitDims.z));
        dim3 splitGrid(static_cast<unsigned int>(splits), 1u, 1u);
        argmaxSplitKernel<T, true><<<splitGrid, splitDims.y, smemSize, *stream>>>(
            logitsPtr, partialVal, partialIdx, partialNan, 1, vocabSize, chunkLen);
        argmaxMergeKernel<T, true, false, true><<<1u, splitDims.y, smemSize, *stream>>>(
            partialVal, partialIdx, partialNan, outputPtr, nullptr, 1, splits, vocabSize);
        return;
    }
    const dim3 dims = getLaunchDims("decode_argmax");
    const size_t smemSize =
        std::max<size_t>(static_cast<size_t>(dims.y) * (sizeof(AccT) + sizeof(LongType)), static_cast<size_t>(dims.z));
    argmaxKernel<T, true><<<dims.x, dims.y, smemSize, *stream>>>(logitsPtr, outputPtr, vocabSize);
}

// --- ADR 0106 Phase 2: n-gram speculative decoding kernels -------------------

/**
 * CUDA kernel: find argmax independently for each of numRows rows of a
 * contiguous [numRows, vocabSize] logits buffer.
 * Single-block-per-row fallback when row splitting is not selected.
 */
template <typename T>
static SD_KERNEL void argmaxMultiRowKernel(const void* vLogits, void* vOutput,
                                            LongType numRows, LongType vocabSize,
                                            void* validityPtr) {
    using AccT = typename std::conditional<std::is_same<T, double>::value, double, float>::type;
    extern __shared__ char smem[];
    auto sMaxVal = reinterpret_cast<AccT*>(smem);
    auto sMaxIdx = reinterpret_cast<LongType*>(sMaxVal + blockDim.x);

    LongType row = blockIdx.x;
    if (row >= numRows) return;

    auto logits = reinterpret_cast<const T*>(vLogits) + row * vocabSize;
    auto output = reinterpret_cast<LongType*>(vOutput);
    auto validity = validityPtr != nullptr
        ? reinterpret_cast<LongType*>(validityPtr) + row : nullptr;

    AccT localMax;
    LongType localIdx;
    bool localNan = false;
    argmaxScanRow<T, AccT>(logits, vocabSize, 1, localMax, localIdx, validity != nullptr, localNan);

    argmaxBlockReduce<AccT>(sMaxVal, sMaxIdx, localMax, localIdx, vocabSize);

    unsigned rowNan = validity != nullptr
        ? static_cast<unsigned>(__syncthreads_or(localNan ? 1 : 0)) : 0u;
    if (threadIdx.x == 0) {
        // No value above -inf: index 0, as the CPU argmax.
        output[row] = sMaxIdx[0] < vocabSize ? sMaxIdx[0] : 0;
        if (validity != nullptr) {
            validity[0] = argmaxRowValidityAcc<T, AccT>(rowNan != 0u, sMaxVal[0]);
        }
    }
}

/**
 * Launcher for argmaxMultiRowKernel.
 * Splits each row across SMs via two-stage split+merge when vocabSize is large
 * enough and staging is available; falls back to one block per row otherwise.
 */
template <typename T>
static void argmaxMultiRowLauncher(const cudaStream_t* stream, const void* logitsPtr,
                                   void* outputPtr, LongType numRows, LongType vocabSize,
                                   void* validityPtr, LaunchContext* context) {
    if (numRows <= 0) return;
    using AccT = typename std::conditional<std::is_same<T, double>::value, double, float>::type;
    const bool trackValidity = validityPtr != nullptr;
    dim3 splitDims;
    LongType splits = 1;
    LongType chunkLen = vocabSize;
    AccT* partialVal = nullptr;
    LongType* partialIdx = nullptr;
    unsigned int* partialNan = nullptr;
    if (computeDecodeArgmaxSplit<AccT>(context, numRows, vocabSize, trackValidity, splitDims, splits, chunkLen,
                                       partialVal, partialIdx, partialNan)) {
        const size_t smemSize = std::max<size_t>(
            static_cast<size_t>(splitDims.y) * (sizeof(AccT) + sizeof(LongType)),
            static_cast<size_t>(splitDims.z));
        dim3 splitGrid(static_cast<unsigned int>(splits), static_cast<unsigned int>(numRows), 1u);
        if (trackValidity) {
            argmaxSplitKernel<T, true><<<splitGrid, splitDims.y, smemSize, *stream>>>(
                logitsPtr, partialVal, partialIdx, partialNan, numRows, vocabSize, chunkLen);
            argmaxMergeKernel<T, true, true, false><<<static_cast<unsigned int>(numRows), splitDims.y, smemSize, *stream>>>(
                partialVal, partialIdx, partialNan, outputPtr, validityPtr, numRows, splits, vocabSize);
        } else {
            argmaxSplitKernel<T, false><<<splitGrid, splitDims.y, smemSize, *stream>>>(
                logitsPtr, partialVal, partialIdx, nullptr, numRows, vocabSize, chunkLen);
            argmaxMergeKernel<T, false, true, false><<<static_cast<unsigned int>(numRows), splitDims.y, smemSize, *stream>>>(
                partialVal, partialIdx, nullptr, outputPtr, nullptr, numRows, splits, vocabSize);
        }
        return;
    }
    const dim3 dims = getLaunchDims("decode_argmax");
    const size_t smemSize =
        std::max<size_t>(static_cast<size_t>(dims.y) * (sizeof(AccT) + sizeof(LongType)), static_cast<size_t>(dims.z));
    argmaxMultiRowKernel<T><<<static_cast<int>(numRows), dims.y, smemSize, *stream>>>(
        logitsPtr, outputPtr, numRows, vocabSize, validityPtr);
}

// --- Main Implementation -----------------------------------------------------

void autoregressiveDecode(
    NDArray* prefillEmbeddings,
    NDArray* embeddingTable,
    NDArray* inputIds,
    NDArray* attentionMask,
    NDArray* positionIds,
    NDArray** staticKvBuffers,
    int numKvPairs,
    NDArray* generatedTokenIds,
    NDArray* tokenCount,
    NDArray* timingInfo,
    int maxNewTokens,
    int prefillSeqLen,
    const std::vector<int>& stopTokenIds,
    const std::vector<std::vector<int>>& stopTokenSequences,
    const std::vector<int>& stopTokenHistory,
    double temperature,
    int topK,
    double topP,
    double repPenalty,
    LaunchContext* context,
    AutoregressiveDecodeConfig* config) {
    StopSequenceMatcher stopMatcher(stopTokenIds, stopTokenSequences);
    bool historyMatchedStop = stopMatcher.prime(stopTokenHistory);
    RepetitionLoopMatcher repetitionMatcher(
        config != nullptr ? config->nativeRepetitionLoopMaxPeriod : 0,
        config != nullptr ? config->nativeRepetitionLoopMaxRepeats : 0);
    bool historyMatchedRepetition = repetitionMatcher.prime(stopTokenHistory);

    auto stream = context->getCudaStream();

    // The decode loop is host-driven: every step reads the sampled token (and the
    // speculative acceptance rows) back to the host to decide stop / accept / the next
    // input, and it executes nested plans that own their own capture. None of that can be
    // recorded into an outer CUDA graph (syncForHostRead is a no-op under capture, so the
    // host would read stale tokens), so an outer capture is rejected explicitly here.
    if (sd::DebugHelper::streamIsBeingCaptured(stream)) {
        THROW_EXCEPTION("autoregressive_decode: cannot run inside CUDA graph capture - the decode loop "
                        "reads sampled tokens back to the host every step; execute it outside capture");
    }

    // Initialize outputs
    LongType zero = 0;
    float zeroF = 0.0f;
    generatedTokenIds->assign(zero);
    tokenCount->assign(zero);
    timingInfo->assign(zeroF);
    if (config != nullptr) config->nativeFinishReason = 0;

    // Validate that we have a plan to execute - hard error, not silent return.
    REQUIRE_TRUE(config != nullptr && config->planHandle != nullptr, 0,
                 "autoregressive_decode: no plan handle provided. "
                 "The Java side MUST pass a compiled NativeDynamicShapePlan via config->planHandle. "
                 "config=%p planHandle=%p",
                 config, config ? config->planHandle : nullptr);

    if (historyMatchedStop && stopTerminationAllowed(config, 0)) return;
    if (historyMatchedRepetition) {
        config->nativeFinishReason = 1;
        if (timingInfo->lengthOf() > 6) timingInfo->p(6, -1.0f);
        return;
    }

    auto plan = config->planHandle;
    // The plan's artifact policy, threaded into every step's tokenSamplePolicy.
    const graph::GraphCompilationPolicy samplerCompilationPolicy{
        plan->isRuntimeCompilationAllowed(), plan->getRuntimeArtifactDirectory(), {}};
    AutoregressiveP0Counters p0;
    bool p0RepairActive = false;

    // Launch geometry of this file's utility kernels (LaunchDims keys decode_*, logits_row_hash). The environment can
    // override every axis without a range check, and the launchers below run inside prepareSpecialUse/registerSpecialUse
    // brackets, so each key is validated against this device ONCE, here, before any array is marked in use; an
    // unlaunchable override THROWs with nothing in flight. The launchers re-read keys that have already passed.
    const dim3 scalarUpdateDims = validatedLaunchDims(context, "decode_scalar_update", "autoregressive_decode");
    const dim3 embedLookupDims = validatedLaunchDims(context, "decode_embed_lookup", "autoregressive_decode");
    const dim3 argmaxDims = validatedLaunchDims(context, "decode_argmax", "autoregressive_decode");
    const dim3 windowPositionGridDims =
        validatedLaunchDims(context, "decode_window_position_grid", "autoregressive_decode");
    (void)validatedLaunchDims(context, "logits_row_hash", "autoregressive_decode");
    (void)validatedLaunchDims(context, "token_sample", "autoregressive_decode");
    (void)getGridStrideLaunchDims("decode_mask_fill", 1);  // range-checks the decode_mask_fill key (grid cap, block, shared)
    REQUIRE_TRUE(embedLookupDims.x == 1, 0,
                 "autoregressive_decode: decode_embed_lookup grid must be 1 (embedLookupKernel has no block index "
                 "term), got %u", embedLookupDims.x);
    // argmaxKernel / argmaxMultiRowKernel halve the block (stride = blockDim.x / 2): only a power-of-two block reduces
    // every slot. argmaxKernel writes output[0] from every block, so the single-row launches need exactly one block.
    REQUIRE_TRUE(argmaxDims.x == 1 && (argmaxDims.y & (argmaxDims.y - 1)) == 0, 0,
                 "autoregressive_decode: decode_argmax needs grid 1 and a power-of-two block, got %u x %u",
                 argmaxDims.x, argmaxDims.y);

    DSP_DIAG(KV_CACHE,
             "AUTOREGRESSIVE_DECODE_CUDA entered plan=%p maxNewTokens=%d prefillSeqLen=%d "
             "embExtIdx=%d maskExtIdx=%d posExtIdx=%d idsExtIdx=%d causalExtIdx=%d "
             "attnReformatExtIdx=%d numKvPairs=%d logitsOutIdx=%d",
             plan, maxNewTokens, prefillSeqLen,
             config->embeddingsExtIdx, config->maskExtIdx, config->posIdsExtIdx,
             config->inputIdsExtIdx, config->causalMaskExtIdx,
             config->attnMaskReformatExtIdx, numKvPairs, config->logitsOutputIdx);

    // -- Timing --
    std::vector<double> stepTimesMs;
    std::vector<int> stepTokenCounts;
    stepTimesMs.reserve(maxNewTokens);
    stepTokenCounts.reserve(maxNewTokens);
    // Every plan forward below reports into this; steady-state throughput is
    // measured only over the steps after the last one that compiled, captured,
    // warmed up or failed a segment.
    decode::SettledSteps settledSteps;
    auto loopStart = std::chrono::high_resolution_clock::now();

    // -- Internal state --
    LongType currentPosition = static_cast<LongType>(prefillSeqLen);
    auto hidden = embeddingTable->sizeAt(1);
    auto vocabSize = embeddingTable->sizeAt(0);
    auto embTableRowStride = embeddingTable->strideAt(0);

    LongType inferredMaxKvLen = (attentionMask != nullptr && !attentionMask->isEmpty() && attentionMask->rankOf() >= 1)
        ? attentionMask->sizeAt(-1)
        : 0;
    if (inferredMaxKvLen <= 0 && staticKvBuffers != nullptr && numKvPairs > 0) {
        const bool writesInPlace = config != nullptr && config->planOwnsKvScatter;
        const int seqAxis = writesInPlace ? 1 : 2;
        for (int kv = 0; kv < 2 * numKvPairs; ++kv) {
            NDArray* buf = staticKvBuffers[kv];
            if (buf != nullptr && buf->rankOf() == 4) {
                const LongType cap = buf->sizeAt(seqAxis);
                inferredMaxKvLen = (inferredMaxKvLen <= 0) ? cap : std::min(inferredMaxKvLen, cap);
            }
        }
    }
    if (inferredMaxKvLen <= 0) {
        const LongType winExtra = (config != nullptr && config->planOwnsKvScatter && config->windowMax > 1)
            ? static_cast<LongType>(config->windowMax - 1) : 0;
        inferredMaxKvLen = static_cast<LongType>(prefillSeqLen) + static_cast<LongType>(maxNewTokens) + winExtra;
    }

    // Whole-run KV admission (decode_loop.h): every step's physical write window must
    // fit the cache. Refused here, before the internal mask or any device work.
    decode::requireDecodeKvCapacity(
        config, staticKvBuffers, numKvPairs, currentPosition, maxNewTokens, inferredMaxKvLen);

    // -- Build internal attention mask if not provided --
    // Shape: [1, 1, 1, maxKvLen] - single-token decode mask
    NDArray* internalMask = nullptr;
    LongType maxKvLen = inferredMaxKvLen;
    if (attentionMask != nullptr && !attentionMask->isEmpty() && attentionMask->rankOf() >= 1) {
        maxKvLen = attentionMask->sizeAt(-1);
    } else {
        // Allocate internal mask sized to inferred KV capacity (when causalMask was elided).
        std::vector<LongType> maskShape = {1, 1, 1, maxKvLen};
        internalMask = NDArrayFactory::create('c', maskShape, DataType::FLOAT32, context);
        internalMask->assign(zeroF);
        // Fill prefill positions
        // Prefix write into the zeroed mask: read AND write, so the zeroed remainder is uploaded and stays device-newer.
        NDArray::prepareSpecialUse({internalMask}, {internalMask});
        BUILD_SINGLE_SELECTOR(internalMask->dataType(), buildInitialMaskLauncher,
                              (stream, internalMask->specialBuffer(), prefillSeqLen, maxKvLen),
                              SD_COMMON_TYPES);
        NDArray::registerSpecialUse({internalMask}, {internalMask});
        attentionMask = internalMask;
    }

    // -- Build internal position_ids if not provided --
    // Shape: [1, 1] - single-token decode
    NDArray* internalPosIds = nullptr;
    if (positionIds == nullptr) {
        std::vector<LongType> posShape = {1, 1};
        internalPosIds = NDArrayFactory::create('c', posShape, DataType::INT64, context);
        internalPosIds->p(0, static_cast<LongType>(prefillSeqLen));
        positionIds = internalPosIds;
    }

    // -- Working buffers --
    // Reuse prefillEmbeddings (Java's decodeEmbeddings [1,1,hidden]) for embed lookup.
    // CRITICAL: Do NOT allocate a new NDArray - the CUDA graph was captured with
    // prefillEmbeddings' device address as the embeddings ext input. Using a new
    // allocation would change the address, causing externalAddrsMatch() to fail,
    // which forces fallback to phaseReplay (broken ext input sync -> degenerate output).
    NDArray* decodeEmbedding = prefillEmbeddings;

    // Token sample output: single INT64 scalar
    std::vector<LongType> sampleShape = {1};
    NDArray* sampledToken = NDArrayFactory::create('c', sampleShape, DataType::INT64, context);

    // Logits slice: [vocabSize] - last-position logits from plan output
    // We'll point into the plan's output buffer directly when possible

    int tokensGenerated = 0;

    // -- Get plan's external inputs from the persistent OpaqueContext --
    // The Java DynamicShapePlanExecutor caches an OpaqueContext with all ext inputs
    // registered via setGraphContextInputArray(). That context persists across calls.
    // We read NDArray* pointers from it via ctx->array(i).
    auto* extCtx = reinterpret_cast<graph::Context*>(config->extInputContext);
    int numExtInputs = config->numPlanExternalInputs;
    // Every nested plan execution below binds this generator first (execute() disarms the
    // binding on every exit), so random slots advance the decode op's stream in step order.
    graph::RandomGenerator* const planRandomGenerator = config->randomGenerator != nullptr
        ? config->randomGenerator
        : (extCtx != nullptr ? &extCtx->randomGenerator() : nullptr);

    // Build ext inputs array from the context's registered inputs
    std::vector<NDArray*> extInputsVec(numExtInputs);
    if (extCtx != nullptr) {
        for (int i = 0; i < numExtInputs; i++) {
            extInputsVec[i] = extCtx->array(i);
        }
    } else if (config->planExternalInputs != nullptr) {
        // Fallback: use directly passed array (legacy path)
        for (int i = 0; i < numExtInputs; i++) {
            extInputsVec[i] = config->planExternalInputs[i];
        }
    }
    NDArray** extInputs = extInputsVec.data();

    // -- Extract causal mask from ext inputs (if present) --
    // The causal mask is a plan external input at config->causalMaskExtIdx.
    // It's [1, 1, 1, maskLen] FLOAT, filled with MASK_FILL for masked positions.
    // We need to update it per step: unmask position currentPosition with 0.0f.
    NDArray* causalMask = nullptr;
    LongType causalMaskLen = 0;
    if (config->causalMaskExtIdx >= 0 && config->causalMaskExtIdx < numExtInputs) {
        causalMask = extInputsVec[config->causalMaskExtIdx];
        if (causalMask != nullptr) {
            causalMaskLen = causalMask->sizeAt(-1);
        }
    }

    // GGUF in-graph models have no separate 0/1 attention mask: the pipeline passes
    // the additive causal mask as this op's attentionMask input. Writing 0/1-mask
    // semantics (mask[pos]=1) into that additive bias plants a +1 self-attention
    // bonus at row 0 every step - greedy (always row 0) and speculative rows >= 1
    // then compute different hidden states for the SAME token, breaking lossless
    // speculative equivalence (divergence compounds through the attention stack).
    // When the two masks share a buffer, the causal-mask maintenance owns every
    // update and the 0/1 update must not run.
    const bool attnMaskAliasesCausal = attentionMask != nullptr && causalMask != nullptr
        && attentionMask->dataBuffer() == causalMask->dataBuffer();

    // -- Extract attn_mask_reformat from ext inputs (if present) --
    // The attn_mask_reformat override bypasses the model's internal subgraph
    // which produces incorrect masks for padded static-KV decode. We delta-update
    // it each step just like the causal mask.
    NDArray* attnMaskReformat = nullptr;
    LongType attnMaskReformatLen = 0;
    if (config->attnMaskReformatExtIdx >= 0 && config->attnMaskReformatExtIdx < numExtInputs) {
        attnMaskReformat = extInputsVec[config->attnMaskReformatExtIdx];
        if (attnMaskReformat != nullptr) {
            attnMaskReformatLen = attnMaskReformat->sizeAt(-1);
        }
    }

    // Plan outputs: allocate array for plan to fill
    int numPlanOutputs = plan->getNumRequestedOutputs();
    std::vector<NDArray*> planOutputsVec(numPlanOutputs, nullptr);
    NDArray** planOutputs = planOutputsVec.data();
    // Snapshot BEFORE the window forward. Private recurrent inputs protect the prefix even
    // when a verifier op mutates its input. KV rows are shared and overwritten at the same slot.
    // Every forward this loop issues - the verification pass, an accepted-prefix state
    // rerun, and a SELECT commit - runs through the single window plan (`plan`) at the
    // requested config->activeWindow. There is no separate width-1 plan.

    REQUIRE_TRUE(extCtx != nullptr || config->planExternalInputs != nullptr, 0,
                 "autoregressive_decode: no external input source. "
                 "Either extInputContext (OpaqueContext*) or planExternalInputs (NDArray**) "
                 "must be non-null. Both are null - cannot wire plan inputs.");

    bool stepTimingEnabled = plan->isExecutionTimingEnabled();

    // ADR 0106 Phase 1: window substrate flag.
    // When activeWindow > 1 and the pre-allocated window tensors are present,
    // we use the fixed [1,1,W_max,past+W_max] mask + [1,W_max] position grid
    // instead of the 1-wide tensors. Addresses are stable - kernels update in-place.
    // When activeWindow == 1, this is false and the existing path runs unchanged.
    //
    // ADR 0106 Phase 2 extension: when speculativeK > 0 AND the two-model path is
    // active (embeddingsExtIdx >= 0) AND window tensors aren't externally provided,
    // we allocate them here internally. The GGUF path (embeddingsExtIdx == -1) cannot
    // use the window substrate without re-freezing with [1,W] input_ids shapes, so it
    // falls back to scalar decode (n-gram table still builds for future use).
    // This mask tensor is always allocated FLOAT32, but dot_product_attention_v2
    // casts the additive bias down to the QUERY's compute dtype (HALF for
    // Qwen3.5's FP16 attention path) before the fused GQA kernel reads it, so
    // -3.4028235e+38f overflows HALF's finite range (max magnitude 65504) via
    // __float2half_rn and becomes an actual IEEE -Infinity for a fully masked
    // row (every rows[w >= activeWindow] entry below, e.g. a K=1 MTP rerun's
    // inactive/rejected-draft row). That -Infinity is a real, separate defect
    // (this file already avoids it for HALF/BFLOAT16 in maskCausalRangeLauncher/
    // refillWindowCausalMaskLauncher via a dtype-safe -65504 fill), but it is
    // NOT the NaN's root cause: the root cause is that the fused GQA softmax
    // in FlashAttentionHelper.cu computed (-Infinity) - (-Infinity) = NaN for
    // such a row instead of treating "no attendable position" as the
    // well-defined empty-reduction identity (zero output). That kernel is
    // fixed directly (see fusedGQAAttentionWithScores4DKernel's
    // `rowHasFiniteMax` guard) so the NaN cannot be produced regardless of
    // this fill magnitude; the constant is deliberately left unchanged here
    // to avoid altering shared numerics the Triton attention path also reads
    // from this same mask tensor.
    constexpr float WINDOW_MASK_FILL = -3.4028235e+38f;
    NDArray* internalWindowGridMask = nullptr;
    NDArray* internalWindowPositionGrid = nullptr;
    const int specK_pre = config->speculativeK;
    const int wMaxForAlloc = config->windowMax;

    if (specK_pre > 0 && config->speculatorType == 1
            && config->embeddingsExtIdx >= 0   // two-model (ONNX) path only
            && wMaxForAlloc >= specK_pre + 1
            && config->windowGridMask == nullptr) {
        // Allocate internal window tensors for the ONNX speculative path.
        // [1, 1, W_max, past+W_max]: causal window mask per proposal slot.
        // [1, W_max]: position grid for W-wide position_ids.
        // These are updated in-place each step by fillWindowMaskKernel / fillWindowPositionGridKernel.
        LongType kLen = static_cast<LongType>(maxKvLen);  // past+W_max ? maxKvLen
        std::vector<LongType> wMaskShape = {1, 1, (LongType)wMaxForAlloc, kLen};
        std::vector<LongType> wPosShape  = {1, (LongType)wMaxForAlloc};
        internalWindowGridMask = NDArrayFactory::create('c', wMaskShape, DataType::FLOAT32, context);
        internalWindowPositionGrid = NDArrayFactory::create('c', wPosShape, DataType::INT64, context);
        float initialWindowMask = WINDOW_MASK_FILL;
        LongType initialWindowPosition = 0;
        internalWindowGridMask->assign(initialWindowMask);
        internalWindowPositionGrid->assign(initialWindowPosition);
        NDArray::prepareSpecialUse({internalWindowGridMask, internalWindowPositionGrid}, {});
        NDArray::registerSpecialUse({internalWindowGridMask, internalWindowPositionGrid}, {});
        config->windowGridMask = internalWindowGridMask;
        config->windowPositionGrid = internalWindowPositionGrid;
    }

    const bool useWindowSubstrate = (config->windowMax > 1
                                     && (config->windowGridMask != nullptr
                                         || (config->planOwnsKvScatter && config->causalMaskExtIdx < 0))
                                     && (config->windowPositionGrid != nullptr
                                         || config->planOwnsKvScatter));

    if (useWindowSubstrate) {
        // Window fill launches (fillWindowMaskKernel / fillWindowPositionGridKernel, three refill sites below): reject
        // unlaunchable geometry here, before any prepareSpecialUse. windowMax >= 2 already holds (above); the position grid
        // runs ONE block of windowMax threads.
        REQUIRE_TRUE(config->windowPositionGrid == nullptr
                         || static_cast<unsigned int>(config->windowMax) <= windowPositionGridDims.y, 0,
                     "autoregressive_decode: windowMax %d exceeds the decode_window_position_grid block %u",
                     config->windowMax, windowPositionGridDims.y);
        // Mark window tensors as VARIABLE (device-written in-place each step).
        // Same reasoning as embeddings/mask/posIds above.
        if (config->maskExtIdx >= 0) plan->markExternalInputVariable(config->maskExtIdx);
        if (config->posIdsExtIdx >= 0) plan->markExternalInputVariable(config->posIdsExtIdx);
    }

    // In-place GDN state commit (DecodeConfig::recurrentCommitFlag). The flag must be
    // the target plan's own external input: its GDN ops read that device buffer. It is
    // device-written by this loop (VARIABLE) and stays 0 except around a single-replay
    // scalar step, so every other execution of the graph (warmup, preparation,
    // verification, reruns, Java paths) writes stateOut as before.
    NDArray* recurrentCommitFlag = config->recurrentCommitFlag;
    auto setRecurrentCommitFlag = [&](int32_t value) {
        // setRecurrentCommitFlagKernel is a bare `*flag = value` with no thread guard: only one block of one thread is valid.
        REQUIRE_TRUE(scalarUpdateDims.x == 1 && scalarUpdateDims.y == 1, 0,
                     "autoregressive_decode: decode_scalar_update must be 1 x 1 for the unguarded recurrent commit "
                     "flag write, got %u x %u", scalarUpdateDims.x, scalarUpdateDims.y);
        NDArray::prepareSpecialUse({recurrentCommitFlag}, {});
        setRecurrentCommitFlagKernel<<<scalarUpdateDims.x, scalarUpdateDims.y, scalarUpdateDims.z, *stream>>>(
            reinterpret_cast<int32_t*>(recurrentCommitFlag->specialBuffer()), value);
        NDArray::registerSpecialUse({recurrentCommitFlag}, {});
    };
    if (recurrentCommitFlag != nullptr) {
        int flagExtIdx = -1;
        for (int i = 0; i < numExtInputs && flagExtIdx < 0; ++i) {
            if (extInputs[i] != nullptr && extInputs[i]->specialBuffer() == recurrentCommitFlag->specialBuffer()) {
                flagExtIdx = i;
            }
        }
        REQUIRE_TRUE(flagExtIdx >= 0, 0,
                     "autoregressive_decode: the recurrent commit flag is not an external input "
                     "of the target plan");
        plan->markExternalInputVariable(flagExtIdx);
        setRecurrentCommitFlag(0);
    }

    // Tier 1c: Pinned memory for D2H token readback - enables true async DMA
    // instead of driver-managed staging through a bounce buffer.
    // Allocate 2 slots so steady-state scalar decode can pipeline step t+1 behind step t.
    LongType* pinnedTokenId = nullptr;
    cudaError_t pinErr = cudaMallocHost(&pinnedTokenId, 2 * sizeof(LongType));
    if (pinErr != cudaSuccess) {
        // Fallback: use stack variable (unpinned, staging copy)
        pinnedTokenId = nullptr;
    }
    LongType stackTokenId = 0;  // fallback if pinned alloc fails
    // Marks the scalar step's token readback so the host can resume while the
    // recurrent state commit queued behind it (device-to-device only) still runs.
    // Two alternating events pair with the two pinnedTokenId slots for 1-step pipelining.
    struct TokenReadyEvent {
        cudaEvent_t event = nullptr;
        cudaEvent_t event2 = nullptr;
        TokenReadyEvent() {
            cudaEventCreateWithFlags(&event, cudaEventDisableTiming);
            cudaEventCreateWithFlags(&event2, cudaEventDisableTiming);
        }
        ~TokenReadyEvent() {
            if (event != nullptr) cudaEventDestroy(event);
            if (event2 != nullptr) cudaEventDestroy(event2);
        }
        cudaEvent_t slotEvent(int slot) const { return (slot == 0) ? event : event2; }
    } tokenReady;
    // Reusable cross-stream barrier event for MTP carry writes: lazily created
    // ONLY when dspGetExecutionStream() actually differs from *stream, avoiding
    // 15 CUDA event create/record/destroy driver calls per MTP round on the
    // common single-stream path.
    struct MtpCarryEventGuard {
        void* evt = nullptr;
        ~MtpCarryEventGuard() {
            if (evt != nullptr) sd::graph::dspDestroyEvent(evt);
        }
        void syncIfCrossStream(cudaStream_t srcStream) {
            void* dspExecStream = sd::graph::dspGetExecutionStream();
            if (dspExecStream == nullptr || dspExecStream == static_cast<void*>(srcStream)) {
                return;
            }
            if (evt == nullptr) {
                evt = sd::graph::dspCreateEvent();
                REQUIRE_TRUE(evt != nullptr, 0,
                             "autoregressive_decode: failed to create CUDA MTP carry event");
            }
            sd::graph::dspEventRecord(evt, srcStream);
            sd::graph::dspStreamWaitEvent(dspExecStream, evt);
        }
    } mtpCarryEvent;
    // Cached [1, 1, logitsVocab] shapeInfo for zero-alloc row-0 borrowing in
    // scalar window-substrate decode (avoids per-step new/delete + ShapeDescriptor).
    LongType* cachedLogitsRow0ShapeInfo = nullptr;
    DataType cachedLogitsRow0Dtype = DataType::INHERIT;
    LongType cachedLogitsRow0Vocab = -1;

    // Cached [1, activeRows, H, D] shapeInfo for zero-alloc prefix borrowing in
    // executeMtpRepairBatchCuda (eliminates 2 heap NDArray views + ShapeDescriptors/step).
    struct RepairPrefixShapeCache {
        enum { kMaxCachedRows = 16 };
        LongType* keyShapes[kMaxCachedRows] = {};
        LongType* valShapes[kMaxCachedRows] = {};
        DataType keyDtype = DataType::INHERIT;
        DataType valDtype = DataType::INHERIT;
        LongType heads = -1;
        LongType dim = -1;
        LongType* getKey(LongType activeRows, DataType dt, LongType h, LongType d) {
            if (activeRows <= 0 || activeRows >= kMaxCachedRows) return nullptr;
            if (keyDtype != dt || heads != h || dim != d) {
                std::fill(std::begin(keyShapes), std::end(keyShapes), nullptr);
                std::fill(std::begin(valShapes), std::end(valShapes), nullptr);
                keyDtype = dt;
                valDtype = DataType::INHERIT;
                heads = h;
                dim = d;
            }
            if (keyShapes[activeRows] == nullptr) {
                keyShapes[activeRows] = ConstantShapeHelper::getInstance().createShapeInfo(
                    dt, 'c', {1, activeRows, h, d});
            }
            return keyShapes[activeRows];
        }
        LongType* getVal(LongType activeRows, DataType dt, LongType h, LongType d) {
            if (activeRows <= 0 || activeRows >= kMaxCachedRows) return nullptr;
            if (valDtype != dt || heads != h || dim != d) {
                std::fill(std::begin(valShapes), std::end(valShapes), nullptr);
                valDtype = dt;
                if (heads != h || dim != d) {
                    std::fill(std::begin(keyShapes), std::end(keyShapes), nullptr);
                    keyDtype = DataType::INHERIT;
                    heads = h;
                    dim = d;
                }
            }
            if (valShapes[activeRows] == nullptr) {
                valShapes[activeRows] = ConstantShapeHelper::getInstance().createShapeInfo(
                    dt, 'c', {1, activeRows, h, d});
            }
            return valShapes[activeRows];
        }
    } repairPrefixShapeCache;

    // Capture-safe requested-output discriminator. Four raw 64-bit samples per
    // output are copied asynchronously immediately after plan execution and read
    // only after the token path's existing synchronization. No extra sync, tick,
    // host value read, or execution-mode change is introduced.
    constexpr int PLAN_OUTPUT_FP_SAMPLES = 4;
    uint64_t* pinnedPlanOutputSamples = nullptr;
    std::vector<size_t> planOutputBytes(numPlanOutputs, 0);
    std::vector<void*> planOutputDevicePtrs(numPlanOutputs, nullptr);
    LongType planOutputFingerprintInvocation = -1;
    if (DSP_DIAG_ENABLED(KV_CACHE) && numPlanOutputs > 0) {
        static thread_local LongType tlPlanOutputFingerprintInvocation = 0;
        planOutputFingerprintInvocation = ++tlPlanOutputFingerprintInvocation;
        cudaError_t fpPinErr = cudaMallocHost(
            &pinnedPlanOutputSamples,
            static_cast<size_t>(numPlanOutputs) * PLAN_OUTPUT_FP_SAMPLES * sizeof(uint64_t));
        if (fpPinErr != cudaSuccess) pinnedPlanOutputSamples = nullptr;
    }

    // Plan outputs this loop reads back. The plan computes every requested output
    // each step; only these are published into planOutputs and the rest (present-KV
    // views when the graph writes its own cache, for example) stay resident in their
    // plan slots. Publishing a view gathers it into a detached buffer behind host
    // stream synchronizations, which would block the host on every replay for data
    // nothing here reads. The fingerprint diagnostic samples every output of the
    // first two steps, so those steps publish everything.
    std::vector<bool> planOutputsRead(numPlanOutputs, false);
    auto markPlanOutputRead = [&](int idx) {
        if (idx >= 0 && idx < numPlanOutputs) planOutputsRead[idx] = true;
    };
    markPlanOutputRead(config->logitsOutputIdx);
    markPlanOutputRead(config->targetHiddenOutputIdx);
    markPlanOutputRead(config->dflashTargetHiddenOutputIdx);
    for (int s = 0; config->gdnStateOutputIndices != nullptr && s < config->numGdnStatePairs; s++)
        markPlanOutputRead(config->gdnStateOutputIndices[s]);
    for (int s = 0; config->convStateOutputIndices != nullptr && s < config->numConvStatePairs; s++)
        markPlanOutputRead(config->convStateOutputIndices[s]);
    if (!config->planOwnsKvScatter && config->kvOutputIndices != nullptr &&
        staticKvBuffers != nullptr && numKvPairs > 0) {
        for (int kv = 0; kv < 2 * numKvPairs; kv++) markPlanOutputRead(config->kvOutputIndices[kv]);
    }
    if (config->mtpPrefixSelectMode != 0) {
        const int maxLayers = AutoregressiveDecodeConfig::MTP_PREFIX_MAX_LAYERS;
        for (int s = 0; s < config->mtpPrefixGdnLayerCount && s < maxLayers; s++) {
            markPlanOutputRead(config->mtpPrefixGdnStateOutputIndices[s]);
            markPlanOutputRead(config->mtpPrefixGdnOutputIndices[s]);
        }
        for (int s = 0; s < config->mtpPrefixConvLayerCount && s < maxLayers; s++) {
            markPlanOutputRead(config->mtpPrefixConvStateOutputIndices[s]);
            markPlanOutputRead(config->mtpPrefixConvOutputIndices[s]);
        }
    }
    auto planDeliveryAt = [&](int s) -> const std::vector<bool>* {
        return pinnedPlanOutputSamples != nullptr && s < 2 ? nullptr : &planOutputsRead;
    };

    // Accepted-prefix state discriminator. Samples are queued after the authoritative
    // state commit and consumed only at an existing token synchronization (or the final
    // synchronization). A per-step pinned ring prevents a later replay from overwriting
    // an earlier asynchronous D2H sample before it is reported.
    constexpr int COMMITTED_STATE_FP_SAMPLES = 4;
    std::vector<int> committedStateExtIndices;
    std::vector<int> committedStateKinds;
    std::vector<int> committedStatePairIndices;
    if (config->gdnStateExtIndices != nullptr) {
        for (int pair = 0; pair < config->numGdnStatePairs; pair++) {
            int extIdx = config->gdnStateExtIndices[pair];
            if (extIdx >= 0 && extIdx < numExtInputs) {
                committedStateExtIndices.push_back(extIdx);
                committedStateKinds.push_back(0);
                committedStatePairIndices.push_back(pair);
            }
        }
    }
    if (config->convStateExtIndices != nullptr) {
        for (int pair = 0; pair < config->numConvStatePairs; pair++) {
            int extIdx = config->convStateExtIndices[pair];
            if (extIdx >= 0 && extIdx < numExtInputs) {
                committedStateExtIndices.push_back(extIdx);
                committedStateKinds.push_back(1);
                committedStatePairIndices.push_back(pair);
            }
        }
    }
    const int committedStateCount = static_cast<int>(committedStateExtIndices.size());
    const size_t committedStateRecordStride =
        static_cast<size_t>(committedStateCount) * COMMITTED_STATE_FP_SAMPLES;
    uint64_t* pinnedCommittedStateSamples = nullptr;
    std::vector<size_t> committedStateBytes(committedStateCount, 0);
    std::vector<const void*> committedStateDevicePtrs(committedStateCount, nullptr);
    std::vector<char> committedStateQueued(std::max(0, maxNewTokens), 0);
    std::vector<char> committedStateEmitted(std::max(0, maxNewTokens), 0);
    std::vector<char> committedStateSpeculative(std::max(0, maxNewTokens), 0);
    std::vector<LongType> committedStateNextPosition(std::max(0, maxNewTokens), -1);
    if (DSP_DIAG_ENABLED(KV_CACHE) && committedStateCount > 0 && maxNewTokens > 0) {
        cudaError_t statePinErr = cudaMallocHost(
            &pinnedCommittedStateSamples,
            static_cast<size_t>(maxNewTokens) * committedStateRecordStride * sizeof(uint64_t));
        if (statePinErr != cudaSuccess) pinnedCommittedStateSamples = nullptr;
    }

    // Pre-execution mirror of the committed-state discriminator: samples the same
    // ext state arrays at the same offsets immediately BEFORE each step's main
    // verification pass. Comparing PRE_EXEC_STATE_FP at step N+1 against
    // COMMITTED_STATE_FP at step N detects any mutation of the committed arrays
    // between the commit and the next target execution (e.g. by predictor-plan
    // executions scheduled in between).
    uint64_t* pinnedPreExecStateSamples = nullptr;
    std::vector<char> preExecStateQueued(std::max(0, maxNewTokens), 0);
    std::vector<char> preExecStateEmitted(std::max(0, maxNewTokens), 0);
    std::vector<LongType> preExecStatePosition(std::max(0, maxNewTokens), -1);
    if (pinnedCommittedStateSamples != nullptr) {
        cudaError_t preStatePinErr = cudaMallocHost(
            &pinnedPreExecStateSamples,
            static_cast<size_t>(maxNewTokens) * committedStateRecordStride * sizeof(uint64_t));
        if (preStatePinErr != cudaSuccess) pinnedPreExecStateSamples = nullptr;
    }

    auto queueCommittedStateSamples = [&](int recordStep, LongType nextPosition, bool speculative) {
        if (pinnedCommittedStateSamples == nullptr
                || recordStep < 0 || recordStep >= maxNewTokens) {
            return;
        }
        uint64_t* record = pinnedCommittedStateSamples
            + static_cast<size_t>(recordStep) * committedStateRecordStride;
        std::fill(record, record + committedStateRecordStride, 0ULL);
        for (int stateIdx = 0; stateIdx < committedStateCount; stateIdx++) {
            NDArray* state = extInputs[committedStateExtIndices[stateIdx]];
            const char* device = diagDeviceAddress(state);
            if (device == nullptr) continue;
            const size_t bytes =
                static_cast<size_t>(state->lengthOf()) * state->sizeOfT();
            if (bytes == 0) continue;
            committedStateBytes[stateIdx] = bytes;
            committedStateDevicePtrs[stateIdx] = device;
            const size_t sampleWidth = std::min(sizeof(uint64_t), bytes);
            const size_t maxOffset = bytes - sampleWidth;
            for (int sample = 0; sample < COMMITTED_STATE_FP_SAMPLES; sample++) {
                const size_t offset =
                    maxOffset * static_cast<size_t>(sample)
                    / static_cast<size_t>(COMMITTED_STATE_FP_SAMPLES - 1);
                sd::memory::CudaMemoryPool::memcpyAsync(
                    record + static_cast<size_t>(stateIdx) * COMMITTED_STATE_FP_SAMPLES + sample,
                    device + offset, sampleWidth, cudaMemcpyDefault, *stream);
            }
        }
        committedStateQueued[recordStep] = 1;
        committedStateSpeculative[recordStep] = speculative ? 1 : 0;
        committedStateNextPosition[recordStep] = nextPosition;
    };

    auto emitCommittedStateSamples = [&](int maxReadyStep) {
        if (pinnedCommittedStateSamples == nullptr) return;
        maxReadyStep = std::min(maxReadyStep, maxNewTokens - 1);
        for (int recordStep = 0; recordStep <= maxReadyStep; recordStep++) {
            if (!committedStateQueued[recordStep] || committedStateEmitted[recordStep]) continue;
            const uint64_t* record = pinnedCommittedStateSamples
                + static_cast<size_t>(recordStep) * committedStateRecordStride;
            uint64_t aggregate = 1469598103934665603ULL;
            for (int stateIdx = 0; stateIdx < committedStateCount; stateIdx++) {
                const uint64_t* samples =
                    record + static_cast<size_t>(stateIdx) * COMMITTED_STATE_FP_SAMPLES;
                uint64_t hash = 1469598103934665603ULL;
                for (int sample = 0; sample < COMMITTED_STATE_FP_SAMPLES; sample++) {
                    hash ^= samples[sample];
                    hash *= 1099511628211ULL;
                }
                hash ^= static_cast<uint64_t>(committedStateBytes[stateIdx]);
                hash *= 1099511628211ULL;
                aggregate ^= hash;
                aggregate *= 1099511628211ULL;
                DSP_DIAG(
                    KV_CACHE,
                    "COMMITTED_STATE_FP step=%d nextPos=%lld path=%s kind=%s pair=%d "
                    "ext=%d bytes=%zu device=%p hash=%016llx "
                    "samples=[%016llx,%016llx,%016llx,%016llx]",
                    recordStep,
                    static_cast<long long>(committedStateNextPosition[recordStep]),
                    committedStateSpeculative[recordStep] ? "spec" : "scalar",
                    committedStateKinds[stateIdx] == 0 ? "gdn" : "conv",
                    committedStatePairIndices[stateIdx],
                    committedStateExtIndices[stateIdx],
                    committedStateBytes[stateIdx],
                    committedStateDevicePtrs[stateIdx],
                    static_cast<unsigned long long>(hash),
                    static_cast<unsigned long long>(samples[0]),
                    static_cast<unsigned long long>(samples[1]),
                    static_cast<unsigned long long>(samples[2]),
                    static_cast<unsigned long long>(samples[3]));
            }
            DSP_DIAG(
                KV_CACHE,
                "COMMITTED_STATE_FP_AGG step=%d nextPos=%lld path=%s states=%d hash=%016llx",
                recordStep,
                static_cast<long long>(committedStateNextPosition[recordStep]),
                committedStateSpeculative[recordStep] ? "spec" : "scalar",
                committedStateCount,
                static_cast<unsigned long long>(aggregate));
            committedStateEmitted[recordStep] = 1;
        }
    };

    auto queuePreExecStateSamples = [&](int recordStep, LongType position) {
        if (pinnedPreExecStateSamples == nullptr
                || recordStep < 0 || recordStep >= maxNewTokens) {
            return;
        }
        uint64_t* record = pinnedPreExecStateSamples
            + static_cast<size_t>(recordStep) * committedStateRecordStride;
        std::fill(record, record + committedStateRecordStride, 0ULL);
        for (int stateIdx = 0; stateIdx < committedStateCount; stateIdx++) {
            NDArray* state = extInputs[committedStateExtIndices[stateIdx]];
            const char* device = diagDeviceAddress(state);
            if (device == nullptr) continue;
            const size_t bytes =
                static_cast<size_t>(state->lengthOf()) * state->sizeOfT();
            if (bytes == 0) continue;
            const size_t sampleWidth = std::min(sizeof(uint64_t), bytes);
            const size_t maxOffset = bytes - sampleWidth;
            for (int sample = 0; sample < COMMITTED_STATE_FP_SAMPLES; sample++) {
                const size_t offset =
                    maxOffset * static_cast<size_t>(sample)
                    / static_cast<size_t>(COMMITTED_STATE_FP_SAMPLES - 1);
                sd::memory::CudaMemoryPool::memcpyAsync(
                    record + static_cast<size_t>(stateIdx) * COMMITTED_STATE_FP_SAMPLES + sample,
                    device + offset, sampleWidth, cudaMemcpyDefault, *stream);
            }
        }
        preExecStateQueued[recordStep] = 1;
        preExecStatePosition[recordStep] = position;
    };

    auto emitPreExecStateSamples = [&](int maxReadyStep) {
        if (pinnedPreExecStateSamples == nullptr) return;
        maxReadyStep = std::min(maxReadyStep, maxNewTokens - 1);
        for (int recordStep = 0; recordStep <= maxReadyStep; recordStep++) {
            if (!preExecStateQueued[recordStep] || preExecStateEmitted[recordStep]) continue;
            const uint64_t* record = pinnedPreExecStateSamples
                + static_cast<size_t>(recordStep) * committedStateRecordStride;
            for (int stateIdx = 0; stateIdx < committedStateCount; stateIdx++) {
                const uint64_t* samples =
                    record + static_cast<size_t>(stateIdx) * COMMITTED_STATE_FP_SAMPLES;
                DSP_DIAG(
                    KV_CACHE,
                    "PRE_EXEC_STATE_FP step=%d pos=%lld kind=%s pair=%d ext=%d "
                    "samples=[%016llx,%016llx,%016llx,%016llx]",
                    recordStep,
                    static_cast<long long>(preExecStatePosition[recordStep]),
                    committedStateKinds[stateIdx] == 0 ? "gdn" : "conv",
                    committedStatePairIndices[stateIdx],
                    committedStateExtIndices[stateIdx],
                    static_cast<unsigned long long>(samples[0]),
                    static_cast<unsigned long long>(samples[1]),
                    static_cast<unsigned long long>(samples[2]),
                    static_cast<unsigned long long>(samples[3]));
            }
            preExecStateEmitted[recordStep] = 1;
        }
    };

    // Step-input discriminator: dump mask columns and fixed KV-cache rows as the
    // step's main pass saw them. Called from a stream-synchronized point on both
    // the speculative and scalar paths so the two are directly comparable -
    // distinguishes mask asymmetry from KV-row content divergence between W-wide
    // and W=1 writes of the same logical positions.
    auto dumpStepInputSlices = [&](const char* path, int stepIdx, LongType basePos) {
        if (!DSP_DIAG_ENABLED(KV_CACHE)) return;
        auto dumpMaskSlice = [&](NDArray* mask, const char* name, LongType rowOffset) {
            constexpr LongType DUMP_FROM = 14, DUMP_N = 21;
            if (mask == nullptr || rowOffset + DUMP_FROM + DUMP_N > mask->lengthOf()) {
                return;
            }
            const std::string dtype = DataTypeUtils::asString(mask->dataType());
            float vals[DUMP_N] = {};
            if (!readDiagElements(mask, rowOffset + DUMP_FROM, DUMP_N, vals, *stream)) {
                DSP_DIAG(KV_CACHE, "MASK_SLICE path=%s step=%d base=%lld %s dtype=%s dev=%d unreadable",
                         path, stepIdx, basePos, name, dtype.c_str(), diagDeviceId(mask));
                return;
            }
            char buf[512];
            int off = 0;
            for (LongType i = 0; i < DUMP_N && off < (int)sizeof(buf) - 16; i++) {
                off += snprintf(buf + off, sizeof(buf) - off, "%s%.3g",
                                i ? "," : "", vals[i]);
            }
            DSP_DIAG(KV_CACHE, "MASK_SLICE path=%s step=%d base=%lld %s dtype=%s[%lld..%lld]=[%s]",
                     path, stepIdx, basePos, name, dtype.c_str(), DUMP_FROM, DUMP_FROM + DUMP_N - 1, buf);
        };
        dumpMaskSlice(attentionMask, "attn01", 0);
        if (causalMask != nullptr && causalMask->rankOf() == 4) {
            LongType wRows = causalMask->sizeAt(2);
            LongType mCols = causalMask->sizeAt(3);
            dumpMaskSlice(causalMask, "causal_r0", 0);
            dumpMaskSlice(causalMask, "causal_rLast", (wRows - 1) * mCols);
        } else if (causalMask != nullptr) {
            dumpMaskSlice(causalMask, "causal_flat", 0);
        }
        // Fixed KV rows 18..21 of layer-0 key and value caches (first 2 values each):
        // same logical positions every call, so W-wide vs W=1 writes are comparable.
        auto dumpKvRows = [&](int extIdx, const char* name) {
            if (extIdx < 0 || extIdx >= numExtInputs || extInputs[extIdx] == nullptr) return;
            NDArray* cache = extInputs[extIdx];
            constexpr LongType ROW_FROM = 18, ROW_TO = 21;
            constexpr int VALS = 2;
            if (cache->rankOf() != 4 || ROW_TO >= cache->sizeAt(1)) return;
            const std::string dtype = DataTypeUtils::asString(cache->dataType());
            // The native KVQuantFormat of the INT8-stored caches; the dtype alone cannot tell INT8, FP8 and INT4 apart.
            const char* kvFormat = diagKvFormatName(cache, config->kvQuantFormat);
            float vals[(ROW_TO - ROW_FROM + 1) * VALS] = {};
            for (LongType r = ROW_FROM; r <= ROW_TO; r++) {
                if (!readKvRowForDiag(cache, r, VALS, vals + (r - ROW_FROM) * VALS, *stream, config->kvQuantFormat)) {
                    DSP_DIAG(KV_CACHE, "KV_ROW_SLICE path=%s step=%d base=%lld %s dtype=%s kvfmt=%s dev=%d unreadable",
                             path, stepIdx, basePos, name, dtype.c_str(), kvFormat, diagDeviceId(cache));
                    return;
                }
            }
            DSP_DIAG(KV_CACHE,
                     "KV_ROW_SLICE path=%s step=%d base=%lld %s dtype=%s kvfmt=%s dev=%d "
                     "rows18..21=[%.6g,%.6g|%.6g,%.6g|%.6g,%.6g|%.6g,%.6g]",
                     path, stepIdx, basePos, name, dtype.c_str(), kvFormat, diagDeviceId(cache),
                     vals[0], vals[1], vals[2], vals[3],
                     vals[4], vals[5], vals[6], vals[7]);
        };
        if (config->kvInputExtIndices != nullptr && numKvPairs > 0) {
            dumpKvRows(config->kvInputExtIndices[0], "key0");
            dumpKvRows(config->kvInputExtIndices[numKvPairs], "val0");
            // Per-layer depth bisection: first 2 values of row 19 of every layer's
            // key cache. The first layer whose row-19 write diverges between the
            // speculative and scalar paths is where corruption enters the stack.
            // Each entry is L<layer>@<device>; unreadable layers print n/a, not zeros.
            char depthBuf[1536];
            int depthOff = 0;
            const char* depthKvFormat = "n/a";
            for (int ki = 0; ki < numKvPairs && depthOff < (int)sizeof(depthBuf) - 48; ki++) {
                int extIdx = config->kvInputExtIndices[ki];
                NDArray* cache = extIdx >= 0 && extIdx < numExtInputs ? extInputs[extIdx] : nullptr;
                float v[2] = {};
                if (cache != nullptr && cache->dataType() == DataType::INT8) {
                    depthKvFormat = diagKvFormatName(cache, config->kvQuantFormat);
                }
                const bool ok = readKvRowForDiag(cache, 19, 2, v, *stream, config->kvQuantFormat);
                depthOff += ok
                    ? snprintf(depthBuf + depthOff, sizeof(depthBuf) - depthOff,
                               "%sL%d@%d:%.5g,%.5g", ki ? " " : "", ki, diagDeviceId(cache), v[0], v[1])
                    : snprintf(depthBuf + depthOff, sizeof(depthBuf) - depthOff,
                               "%sL%d@%d:n/a", ki ? " " : "", ki, diagDeviceId(cache));
            }
            DSP_DIAG(KV_CACHE, "KV_DEPTH_ROW19 path=%s step=%d base=%lld kvfmt=%s [%s]",
                     path, stepIdx, basePos, depthKvFormat, depthBuf);
        }
    };

    // -- ADR 0106 Phase 2: speculative decode state -------------------------
    // N-gram and bundled Qwen3.5 MTP share the W-wide target verifier. MTP has
    // its own scalar plan, context, KV cache, and device-written mutable inputs.
    const int specK = config->speculativeK;
    const bool targetWindowReady = (specK > 0
                                    && useWindowSubstrate
                                    && config->windowMax >= specK + 1);
    const bool useNgram = targetWindowReady && config->speculatorType == 1;
    const bool useMtp = (targetWindowReady
                         && config->speculatorType == 2
                         && config->mtpPlanHandle != nullptr
                         && config->mtpExtInputContext != nullptr);
    // Draft-model drafter (speculatorType 3): a second full decoder with its own plan, context and KV caches.
    const bool useDraft = (targetWindowReady
                           && config->speculatorType == 3
                           && config->draftPlanHandle != nullptr
                           && config->draftExtInputContext != nullptr);
    // Round 181: DFlash2 block-diffusion drafter (speculatorType 4 standalone, 5 MoHP with bundled MTP).
    const bool useDflash = (targetWindowReady
                            && (config->speculatorType == 4 || config->speculatorType == 5)
                            && config->dflashDraftPlanHandle != nullptr
                            && config->dflashDraftExtInputContext != nullptr
                            && config->dflashKvPlanHandle != nullptr
                            && config->dflashKvExtInputContext != nullptr);
    const bool useMohp = (useDflash
                          && config->speculatorType == 5
                          && config->mtpPlanHandle != nullptr
                          && config->mtpExtInputContext != nullptr
                          && config->dflashMtpLogitsExtIdx >= 0);
    const bool useSpeculative = useNgram || useMtp || useDraft || useDflash;

    // Host-side n-gram tables learned only from verified output tokens.
    // Order-3 preserves one token of context; order-2 remains the backoff when
    // that context has not been observed yet. Both live only for this call.
    std::unordered_map<LongType, LongType> ngramTable;
    std::unordered_map<LongType, std::unordered_map<LongType, LongType>> trigramTable;
    if (useNgram) {
        ngramTable.reserve(256);
        trigramTable.reserve(256);
    }

    // Last two verified tokens; -1 means the context is not available yet.
    LongType specPreviousToken = -1;
    LongType specCurrentToken = -1;

    // Pinned buffer for target multi-row argmax results (up to specK+1 rows).
    LongType* pinnedArgmax = nullptr;
    LongType stackArgmax[33] = {};  // specK <= 32 is enforced below
    if (useSpeculative) {
        if (specK > 32) {
            DSP_DIAG(KV_CACHE, "SPEC_K_CAP requested=%d effective=32", specK);
        }
        cudaError_t argmaxPinErr = cudaMallocHost(&pinnedArgmax, (specK + 1) * sizeof(LongType));
        if (argmaxPinErr != cudaSuccess) pinnedArgmax = nullptr;
    }
    // Per-row NaN validity flags from the verifier
    // reduction. Device buffer sized [specK+1]; host readback rides the
    // acceptance path's existing sync (no new synchronization boundary).
    // validity[r] = 1 means logits row r contains NaN somewhere.
    NDArray* specValidityDevice = nullptr;
    LongType* pinnedValidity = nullptr;
    LongType stackValidity[33] = {};
    if (useSpeculative) {
        std::vector<LongType> validityShape = {static_cast<LongType>(specK + 1)};
        specValidityDevice = NDArrayFactory::create('c', validityShape, DataType::INT64, context);
        cudaError_t validityPinErr = cudaMallocHost(&pinnedValidity, (specK + 1) * sizeof(LongType));
        if (validityPinErr != cudaSuccess) pinnedValidity = nullptr;
    }
    // Sampled verification: the accepted-draft count rides the acceptance readback (the verified tokens already do,
    // through specArgmaxDevice).
    LongType* pinnedSampledAccepted = nullptr;
    LongType stackSampledAccepted = 0;
    if (useSpeculative) {
        cudaError_t sampledAcceptedPinErr = cudaMallocHost(&pinnedSampledAccepted, sizeof(LongType));
        if (sampledAcceptedPinErr != cudaSuccess) pinnedSampledAccepted = nullptr;
    }
    // Confidence-gated adaptive MTP early-exit: stops recursive drafting early
    // once cumulative draft probability falls below mtpConfidenceThreshold,
    // saving ~4.5 ms per skipped draft on uncertain steps while allowing full K
    // bursts on confident tokens. 100% lossless for greedy and sampled verify.
    const float mtpConfidenceThreshold = (useMtp && specK > 1) ? parseMtpConfidenceThreshold() : 0.0f;
    float* pinnedDraftProb = nullptr;
    float stackDraftProb = 1.0f;
    if (useMtp && specK > 1 && mtpConfidenceThreshold > 0.0f) {
        cudaError_t draftProbPinErr = cudaMallocHost(&pinnedDraftProb, sizeof(float));
        if (draftProbPinErr != cudaSuccess) pinnedDraftProb = nullptr;
    }
    int mtpConfidenceEarlyExits = 0;
    int mtpConfidenceDraftsSaved = 0;

    // Stable device buffers for target argmax rows and scalar MTP drafts.
    NDArray* specArgmaxDevice = nullptr;
    NDArray* mtpDraftDevice = nullptr;
    // Stage 2: dedicated rerun-refresh scratch (one INT64 slot). NEVER aliases
    // specArgmaxDevice, whose committed token sequence the predictor repair
    // loop and pending-input publication consume.
    NDArray* mtpRerunScratch = nullptr;
    // DEEP PRE-VERIFICATION RECURRENT SNAPSHOTS: without this, a window-geometry
    // rerun executes from whatever post-verification state the live ext inputs
    // hold, double-advancing recurrent state through the rejected draft rows
    // into NaN. These dedicated owned scratch arrays are captured D2D on the
    // decode stream immediately BEFORE each verification execution and are the
    // restore source for the accepted-prefix
    // rerun below (single-row or multi-row - both read the restored live window
    // ext inputs directly). Slot layout: [0, numGdnStatePairs) are GDN pairs,
    // [numGdnStatePairs, +numConvStatePairs) are conv pairs, each paired with its
    // TARGET-domain ext input index. Allocated lazily once per decode call and
    // freed in the cleanup section with the other speculative resources.
    std::vector<NDArray*> stateSnapshotArrays;
    std::vector<int> stateSnapshotExtIdx;
    // SHARED-KV ROW SNAPSHOTS (gate-5 evidence): the static KV buffers are
    // written in-graph, so the W-wide verification pass writes rows
    // [base, base+K) with draft-conditioned K/V before the rerun. Snapshot rows
    // [base, base+K) of every static KV buffer immediately before the
    // verification pass and restore them before the rerun; the rerun then reads
    // exactly the rows the committed W=1 pass wrote. One snapshot buffer per KV
    // pair per step, allocated lazily, freed in the cleanup section with the
    // other speculative resources.
    std::vector<NDArray*> kvRowSnapshots;
    std::vector<LongType> kvRowSnapshotRows;  // snapshot rows per KV buffer
    std::vector<NDArray*> kvRowSnapshotSources;  // source static KV buffer
    LongType kvRowSnapshotBase = -1;              // base row captured
    // Capture the complete verification write range of every static KV buffer.
    // Called immediately before the verification execution.
    auto capturePreVerificationKvRows = [&](LongType base, int rows) {
        if (!config->planOwnsKvScatter || rows <= 0
                || config->kvInputExtIndices == nullptr || numKvPairs <= 0) return;
        kvRowSnapshotBase = base;
        // Indices contain all keys followed by all values. Both halves must
        // roll back before re-executing an accepted prefix.
        const int numKvBuffers = 2 * numKvPairs;
        kvRowSnapshotRows.assign(numKvBuffers, rows);
        for (int kv = 0; kv < numKvBuffers; kv++) {
            int extIdx = config->kvInputExtIndices[kv];
            NDArray* src = (extIdx >= 0 && extIdx < numExtInputs)
                ? extInputs[extIdx] : nullptr;
            if (src == nullptr || src->rankOf() != 4) continue;
            const LongType kvSeq = src->sizeAt(1);
            const LongType heads = src->sizeAt(2);
            const LongType dim = src->sizeAt(3);
            if (base < 0 || base + rows > kvSeq) continue;
            if (static_cast<int>(kvRowSnapshots.size()) <= kv) {
                kvRowSnapshots.resize(kv + 1, nullptr);
                kvRowSnapshotSources.resize(kv + 1, nullptr);
            }
            if (kvRowSnapshots[kv] == nullptr
                    || kvRowSnapshots[kv]->dataType() != src->dataType()
                    || kvRowSnapshots[kv]->lengthOf() != rows * heads * dim) {
                delete kvRowSnapshots[kv];
                std::vector<LongType> snapShape{1, rows, heads, dim};
                kvRowSnapshots[kv] = NDArrayFactory::create(
                    'c', snapShape, src->dataType(), context);
            }
            kvRowSnapshotSources[kv] = src;
            NDArray* snap = kvRowSnapshots[kv];
            const size_t rowBytes = static_cast<size_t>(heads) * dim * src->sizeOfT();
            const char* srcBase = static_cast<const char*>(src->specialBuffer())
                                  + static_cast<size_t>(base) * rowBytes;
            NDArray::prepareSpecialUse({snap}, {src});
            auto snapErr = sd::memory::CudaMemoryPool::memcpyAsync(snap->specialBuffer(), srcBase,
                            rowBytes * rows, cudaMemcpyDeviceToDevice, *stream);
            REQUIRE_TRUE(snapErr == cudaSuccess, 0,
                "autoregressive_decode: shared-KV row snapshot failed: %s",
                cudaGetErrorString(snapErr));
            p0.snapshotBytes += static_cast<std::uint64_t>(rowBytes * rows);
            NDArray::registerSpecialUse({snap}, {src});
        }
    };
    // Restore the captured KV rows back into the shared static buffers.
    auto restorePreVerificationKvRows = [&]() {
        if (kvRowSnapshotBase < 0) return;
        for (size_t kv = 0; kv < kvRowSnapshots.size(); ++kv) {
            NDArray* snap = kvRowSnapshots[kv];
            NDArray* dst = (kv < kvRowSnapshotSources.size())
                ? kvRowSnapshotSources[kv] : nullptr;
            if (snap == nullptr || dst == nullptr) continue;
            const int rows = static_cast<int>(kvRowSnapshotRows[kv]);
            const LongType heads = snap->sizeAt(2);
            const LongType dim = snap->sizeAt(3);
            const size_t rowBytes = static_cast<size_t>(heads) * dim * dst->sizeOfT();
            char* dstBase = static_cast<char*>(dst->specialBuffer())
                            + static_cast<size_t>(kvRowSnapshotBase) * rowBytes;
            NDArray::prepareSpecialUse({dst}, {snap});
            auto restoreErr = sd::memory::CudaMemoryPool::memcpyAsync(dstBase, snap->specialBuffer(),
                rowBytes * rows, cudaMemcpyDeviceToDevice, *stream);
            p0.restoreBytes += static_cast<std::uint64_t>(rowBytes * rows);
            REQUIRE_TRUE(restoreErr == cudaSuccess, 0,
                "autoregressive_decode: shared-KV row restore failed: %s",
                cudaGetErrorString(restoreErr));
            NDArray::registerSpecialUse({dst}, {snap});
        }
        // Keep the pre-verification snapshot valid for another rollback in
        // this transaction (e.g. a disagreeing rerun shortened to one row).
        // The next committed step retires it before capturing a new snapshot.
    };
    // Capture every recurrent state ext input (GDN + conv pairs) into the dedicated
    // owned snapshot arrays. Called immediately before the plan execution that may
    // mutate the live ext inputs (the verification pass), so the snapshot is genuinely
    // PRE-verification regardless of how many rows the rerun later restores.
    auto capturePreVerificationState = [&]() {
        for (int s = 0; s < config->numGdnStatePairs; s++) {
            int extIdx = config->gdnStateExtIndices != nullptr
                ? config->gdnStateExtIndices[s] : -1;
            NDArray* src = (extIdx >= 0 && extIdx < numExtInputs) ? extInputs[extIdx] : nullptr;
            if (src == nullptr) continue;
            if (static_cast<int>(stateSnapshotArrays.size()) <= s) {
                stateSnapshotArrays.resize(s + 1, nullptr);
                stateSnapshotExtIdx.resize(s + 1, -1);
            }
            if (stateSnapshotArrays[s] == nullptr
                    || stateSnapshotArrays[s]->dataType() != src->dataType()
                    || stateSnapshotArrays[s]->lengthOf() != src->lengthOf()) {
                // Own allocation - never aliases the live ext input, so the snapshot
                // survives any in-place mutation the plan applies to ext inputs.
                delete stateSnapshotArrays[s];
                std::vector<LongType> snapShape;
                snapShape.reserve(src->rankOf());
                for (int d = 0; d < src->rankOf(); d++) snapShape.push_back(src->sizeAt(d));
                stateSnapshotArrays[s] = NDArrayFactory::create(
                    'c', snapShape, src->dataType(), context);
                stateSnapshotExtIdx[s] = extIdx;
            }
            NDArray* snap = stateSnapshotArrays[s];
            NDArray::prepareSpecialUse({snap}, {src});
            auto snapErr = sd::memory::CudaMemoryPool::memcpyAsync(snap->specialBuffer(), src->specialBuffer(),
                            src->lengthOf() * src->sizeOfT(),
                            cudaMemcpyDeviceToDevice, *stream);
            REQUIRE_TRUE(snapErr == cudaSuccess, 0,
                "autoregressive_decode: recurrent state snapshot failed: %s",
                cudaGetErrorString(snapErr));
            p0.snapshotBytes += static_cast<std::uint64_t>(src->lengthOf() * src->sizeOfT());
            NDArray::registerSpecialUse({snap}, {src});
        }
        for (int s = 0; s < config->numConvStatePairs; s++) {
            int extIdx = config->convStateExtIndices != nullptr
                ? config->convStateExtIndices[s] : -1;
            int slot = config->numGdnStatePairs + s;
            NDArray* src = (extIdx >= 0 && extIdx < numExtInputs) ? extInputs[extIdx] : nullptr;
            if (src == nullptr) continue;
            if (static_cast<int>(stateSnapshotArrays.size()) <= slot) {
                stateSnapshotArrays.resize(slot + 1, nullptr);
                stateSnapshotExtIdx.resize(slot + 1, -1);
            }
            if (stateSnapshotArrays[slot] == nullptr
                    || stateSnapshotArrays[slot]->dataType() != src->dataType()
                    || stateSnapshotArrays[slot]->lengthOf() != src->lengthOf()) {
                delete stateSnapshotArrays[slot];
                std::vector<LongType> snapShape;
                snapShape.reserve(src->rankOf());
                for (int d = 0; d < src->rankOf(); d++) snapShape.push_back(src->sizeAt(d));
                stateSnapshotArrays[slot] = NDArrayFactory::create(
                    'c', snapShape, src->dataType(), context);
                stateSnapshotExtIdx[slot] = extIdx;
            }
            NDArray* snap = stateSnapshotArrays[slot];
            NDArray::prepareSpecialUse({snap}, {src});
            auto snapErr = sd::memory::CudaMemoryPool::memcpyAsync(snap->specialBuffer(), src->specialBuffer(),
                            src->lengthOf() * src->sizeOfT(),
                            cudaMemcpyDeviceToDevice, *stream);
            REQUIRE_TRUE(snapErr == cudaSuccess, 0,
                "autoregressive_decode: recurrent state snapshot failed: %s",
                cudaGetErrorString(snapErr));
            p0.snapshotBytes += static_cast<std::uint64_t>(src->lengthOf() * src->sizeOfT());
            NDArray::registerSpecialUse({snap}, {src});
        }
    };
    // Restore the deep pre-verification snapshots into the LIVE window ext inputs the
    // window plan reads directly on the rerun that follows (single-row or multi-row -
    // both execute the same plan at a narrower config->activeWindow). Cost: 23 GDN
    // pairs * state size + conv pairs, a per-step D2D copy that mirrors the existing
    // window-restore machinery.
    auto restorePreVerificationState = [&]() {
        for (size_t s = 0; s < stateSnapshotArrays.size(); ++s) {
            NDArray* snap = stateSnapshotArrays[s];
            int ti = stateSnapshotExtIdx[s];
            NDArray* windowArr = (ti >= 0 && ti < numExtInputs) ? extInputs[ti] : nullptr;
            if (snap == nullptr || windowArr == nullptr
                    || snap->dataType() != windowArr->dataType()
                    || snap->lengthOf() != windowArr->lengthOf()) continue;
            NDArray::prepareSpecialUse({windowArr}, {snap});
            auto restoreErr = sd::memory::CudaMemoryPool::memcpyAsync(windowArr->specialBuffer(),
                snap->specialBuffer(), snap->lengthOf() * snap->sizeOfT(),
                cudaMemcpyDeviceToDevice, *stream);
            p0.restoreBytes += static_cast<std::uint64_t>(snap->lengthOf() * snap->sizeOfT());
            REQUIRE_TRUE(restoreErr == cudaSuccess, 0,
                "autoregressive_decode: recurrent state restore failed: %s",
                cudaGetErrorString(restoreErr));
            NDArray::registerSpecialUse({windowArr}, {snap});
        }
    };
    // Allocate speculative scratch whenever speculation OR the K=0
    // maintenance path can run. Gate-8 evidence: with effK=0 (adaptive drop)
    // the epilogue's predictor maintenance forward (draftSlot=0,
    // writeTargetRow=false) still needs mtpDraftDevice/specArgmaxDevice, but
    // the old useSpeculative-only gate skipped allocation -> REQUIRE_TRUE
    // crash on the first scalar-only step. MTP metadata presence (plan +
    // context) is the correct allocation condition; specK=0 yields a 1-slot
    // shape, exactly what the maintenance forward writes.
    const bool mtpMetadataReady0 = config->mtpPlanHandle != nullptr
                                   && config->mtpExtInputContext != nullptr;
    if (useSpeculative || mtpMetadataReady0) {
        std::vector<LongType> argmaxShape = {static_cast<LongType>(specK + 1)};
        specArgmaxDevice = NDArrayFactory::create('c', argmaxShape, DataType::INT64, context);
        // Also the draft-model / DFlash2 drafter's device-resident draft ids (slot p = draft p of the step).
        if (useMtp || useDraft || useDflash || (mtpMetadataReady0 && config->speculatorType == 2)) {
            mtpDraftDevice = NDArrayFactory::create('c', argmaxShape, DataType::INT64, context);
        }
    }

    // MTP / draft / DFlash2 drafts are copied to host only alongside the target acceptance readback.
    LongType* pinnedDraftIds = nullptr;
    LongType stackDraftIds[33] = {};
    if (useMtp || useDraft || useDflash) {
        cudaError_t draftPinErr = cudaMallocHost(&pinnedDraftIds, (specK + 1) * sizeof(LongType));
        if (draftPinErr != cudaSuccess) pinnedDraftIds = nullptr;
    }

    // -- Qwen3.5 bundled MTP predictor plan --------------------------------
    // MTP METADATA vs MTP DRAFTING: the maintenance
    // forward in the epilogue (executeMtpCuda with draftSlot=0/writeTargetRow=
    // false) must run under effK=0 too - it keeps the predictor KV hole-free
    // across scalar-only stretches so K re-raise resumes with a complete
    // attention context. Therefore the predictor RESOURCES (plan, context,
    // ext-input wiring) are gated on metadata presence, NOT on useMtp (which
    // additionally requires specK>0). With the wiring gated
    // on useMtp, effK=0 left mtpPlan==null and the maintenance forward
    // dereferenced null -> dumpPlanPhaseState SIGSEGV (si_addr=0x2b0).
    const bool mtpMetadataReady = config->mtpPlanHandle != nullptr
                                  && config->mtpExtInputContext != nullptr;
    graph::NativeDynamicShapePlan* mtpPlan = (useMtp || mtpMetadataReady)
                                                 ? config->mtpPlanHandle : nullptr;
    auto* mtpContext = (useMtp || mtpMetadataReady)
        ? reinterpret_cast<graph::Context*>(config->mtpExtInputContext) : nullptr;
    std::vector<NDArray*> mtpExtInputsVec;
    std::vector<NDArray*> mtpPlanOutputsVec;
    std::vector<NDArray*> mtpRepairExtInputsVec;
    std::vector<NDArray*> mtpRepairPlanOutputsVec;
    std::vector<NDArray*> mtpRepairBatchExtInputsVec;
    std::vector<NDArray*> mtpRepairBatchPlanOutputsVec;
    NDArray** mtpExtInputs = nullptr;
    NDArray** mtpPlanOutputs = nullptr;
    NDArray** mtpRepairExtInputs = nullptr;
    NDArray** mtpRepairPlanOutputs = nullptr;
    NDArray** mtpRepairBatchExtInputs = nullptr;
    NDArray** mtpRepairBatchPlanOutputs = nullptr;
    int mtpNumExtInputs = 0;
    int mtpNumOutputs = 0;
    LongType mtpMaskLen = 0;

    if (mtpPlan != nullptr && mtpContext != nullptr) {
        mtpNumExtInputs = config->mtpNumPlanExternalInputs;
        mtpNumOutputs = mtpPlan->getNumRequestedOutputs();
        auto validMtpExtIdx = [&](int idx) {
            return idx >= 0 && idx < mtpNumExtInputs;
        };
        REQUIRE_TRUE(mtpContext != nullptr && mtpNumExtInputs > 0 && mtpNumOutputs > 0, 0,
                     "autoregressive_decode: invalid CUDA MTP plan/context inputs=%d outputs=%d",
                     mtpNumExtInputs, mtpNumOutputs);
        REQUIRE_TRUE(validMtpExtIdx(config->mtpInputIdsExtIdx)
                         && validMtpExtIdx(config->mtpTargetHiddenExtIdx)
                         && (config->mtpCausalMaskExtIdx == -1 || validMtpExtIdx(config->mtpCausalMaskExtIdx))
                         && (config->mtpPositionOffsetExtIdx == -1 || validMtpExtIdx(config->mtpPositionOffsetExtIdx))
                         && validMtpExtIdx(config->mtpCachePositionExtIdx)
                         && validMtpExtIdx(config->mtpKvInputExtIndices[0])
                         && validMtpExtIdx(config->mtpKvInputExtIndices[1]),
                     0, "autoregressive_decode: CUDA MTP external-input index is out of range");
        REQUIRE_TRUE(config->mtpInputIds != nullptr
                         && config->mtpTargetHidden != nullptr
                         && config->mtpCausalMask != nullptr
                         && config->mtpPositionOffset != nullptr
                         && config->mtpCachePosition != nullptr
                         && config->mtpKvBuffers[0] != nullptr
                         && config->mtpKvBuffers[1] != nullptr,
                     0, "autoregressive_decode: CUDA MTP retained input is null");

        mtpExtInputsVec.resize(mtpNumExtInputs);
        for (int i = 0; i < mtpNumExtInputs; i++) {
            mtpExtInputsVec[i] = mtpContext->array(i);
        }
        mtpExtInputsVec[config->mtpInputIdsExtIdx] = config->mtpInputIds;
        mtpExtInputsVec[config->mtpTargetHiddenExtIdx] = config->mtpTargetHidden;
        if (config->mtpCausalMaskExtIdx >= 0) {
            mtpExtInputsVec[config->mtpCausalMaskExtIdx] = config->mtpCausalMask;
        }
        if (config->mtpPositionOffsetExtIdx >= 0) {
            mtpExtInputsVec[config->mtpPositionOffsetExtIdx] = config->mtpPositionOffset;
        }
        mtpExtInputsVec[config->mtpCachePositionExtIdx] = config->mtpCachePosition;
        mtpExtInputsVec[config->mtpKvInputExtIndices[0]] = config->mtpKvBuffers[0];
        mtpExtInputsVec[config->mtpKvInputExtIndices[1]] = config->mtpKvBuffers[1];
        mtpExtInputs = mtpExtInputsVec.data();

        mtpPlanOutputsVec.resize(mtpNumOutputs, nullptr);
        mtpPlanOutputs = mtpPlanOutputsVec.data();
        mtpMaskLen = (config->mtpCausalMaskExtIdx >= 0 && config->mtpCausalMask != nullptr)
            ? config->mtpCausalMask->sizeAt(-1)
            : config->mtpKvBuffers[0]->sizeAt(1);

        // Every scalar/carry/mask input is written on this CUDA stream. VARIABLE
        // gives the predictor plan stable staging and D2D refresh semantics without
        // forcing stale host data back over those device-authoritative values.
        mtpPlan->markExternalInputVariable(config->mtpInputIdsExtIdx);
        mtpPlan->markExternalInputVariable(config->mtpTargetHiddenExtIdx);
        if (config->mtpCausalMaskExtIdx >= 0) {
            mtpPlan->markExternalInputVariable(config->mtpCausalMaskExtIdx);
        }
        if (config->mtpPositionOffsetExtIdx >= 0) {
            mtpPlan->markExternalInputVariable(config->mtpPositionOffsetExtIdx);
        }
        mtpPlan->markExternalInputVariable(config->mtpCachePositionExtIdx);
        for (int kv = 0; kv < 2; kv++) {
            int kvIdx = config->mtpKvInputExtIndices[kv];
            mtpPlan->markExternalInputVariable(kvIdx);
            mtpPlan->registerDeviceManagedExternalInput(config->mtpKvBuffers[kv]);
        }
        // MTP carry arrays are mutated in-place between chained predictor calls
        // (writeMtpCarry / setMtpTargetCarryCuda / setMtpNextInputCuda). They
        // deliberately stay on the GENERIC VARIABLE path (staging + per-call D2D
        // refresh): the captured predictor graph reads the plan's STAGING buffers,
        // and ensureAndSyncStagingBuffers copies live -> staging before every
        // replay. Registering them as device-managed made the passthrough skip
        // that refresh (baked-addr identity recorded the live address at capture,
        // so no drift was ever detected) while the graph kept reading staging -
        // staging held warmup-era garbage forever (proven by dspt staging-vs-live
        // diff: staging carry byte-identical across all calls while live carry
        // advanced every step), which was the true acceptance-collapse mechanism.
        // KV buffers DO use device-managed passthrough: the graph bakes their
        // addresses and attention writes rows in place (no per-call copy needed).
    }

    // Round 153: Optional QSA indexer key cache on the bundled MTP predictor (e.g. Qwen4 blk.40).
    // Device-managed passthrough (like mtpKvBuffers): newly projected qsa_k_raw rows [1, S, idxDim]
    // are scattered directly into mtpQsaKeyCache at predictorPos after each draft or repair forward.
    NDArray* mtpQsaKeyCache = nullptr;
    if (mtpPlan != nullptr && config->mtpQsaKeyCacheExtIdx >= 0
        && config->mtpQsaKeyCacheExtIdx < mtpNumExtInputs) {
        mtpQsaKeyCache = mtpExtInputsVec[config->mtpQsaKeyCacheExtIdx];
        REQUIRE_TRUE(mtpQsaKeyCache != nullptr && mtpQsaKeyCache->rankOf() == 3
                         && mtpQsaKeyCache->sizeAt(0) == 1
                         && mtpQsaKeyCache->ordering() == 'c'
                         && shape::strideDescendingCAscendingF(mtpQsaKeyCache->shapeInfo()),
                     0, "autoregressive_decode: mtp_past_qsa_k_cache must be contiguous [1, maxKvLen, idxDim]");
        mtpPlan->markExternalInputVariable(config->mtpQsaKeyCacheExtIdx);
        mtpPlan->registerDeviceManagedExternalInput(mtpQsaKeyCache);
    }
    auto scatterMtpQsaKRaw = [&](NDArray* kRaw, LongType predictorBase, int activeRows) {
        if (mtpQsaKeyCache == nullptr || kRaw == nullptr || activeRows <= 0) return;
        REQUIRE_TRUE(kRaw->rankOf() == 3 && kRaw->sizeAt(0) == 1
                         && kRaw->sizeAt(1) >= activeRows
                         && kRaw->sizeAt(2) == mtpQsaKeyCache->sizeAt(2)
                         && kRaw->dataType() == mtpQsaKeyCache->dataType()
                         && kRaw->ordering() == 'c'
                         && shape::strideDescendingCAscendingF(kRaw->shapeInfo())
                         && predictorBase >= 0
                         && predictorBase + activeRows <= mtpQsaKeyCache->sizeAt(1),
                     0, "autoregressive_decode: MTP QSA k_raw scatter shape/bounds mismatch "
                        "(base=%lld active=%d cacheLen=%lld)",
                     static_cast<long long>(predictorBase), activeRows,
                     static_cast<long long>(mtpQsaKeyCache->sizeAt(1)));
        const size_t rowBytes = static_cast<size_t>(mtpQsaKeyCache->sizeAt(2)) * mtpQsaKeyCache->sizeOfT();
        const size_t copyBytes = static_cast<size_t>(activeRows) * rowBytes;
        NDArray::prepareSpecialUse({mtpQsaKeyCache}, {kRaw});
        char* dstPtr = static_cast<char*>(mtpQsaKeyCache->specialBuffer())
            + static_cast<size_t>(predictorBase) * rowBytes;
        const cudaError_t qsaErr = sd::memory::CudaMemoryPool::memcpyAsync(
            dstPtr, kRaw->specialBuffer(), copyBytes, cudaMemcpyDeviceToDevice, *stream);
        REQUIRE_TRUE(qsaErr == cudaSuccess, 0,
                     "autoregressive_decode: MTP QSA k_raw scatter failed: %s",
                     cudaGetErrorString(qsaErr));
        NDArray::registerSpecialUse({mtpQsaKeyCache}, {kRaw});
    };

    // -- Draft-model drafter (speculatorType 3) -----------------------------------
    // A second full decoder with its own plan, ext-input context and KV caches. Every array it reads is registered in
    // its own context (nothing is an op input) and is rewritten on the decode stream before each forward, like the
    // predictor's scalar inputs: the per-step inputs are VARIABLE (staged, refreshed D2D per call); the KV buffers are
    // device-managed (the graph bakes their addresses and the attention op writes rows in place).
    graph::NativeDynamicShapePlan* draftPlan = useDraft ? config->draftPlanHandle : nullptr;
    std::vector<NDArray*> draftExtInputsVec;
    std::vector<NDArray*> draftPlanOutputsVec;
    NDArray* draftInputIds = nullptr;
    NDArray* draftPosIds = nullptr;
    NDArray* draftCausalMask = nullptr;
    NDArray* draftPositionOffset = nullptr;
    NDArray* draftCachePosition = nullptr;
    NDArray* draftAttentionMask = nullptr;
    NDArray* draftAttnMaskReformat = nullptr;
    LongType draftCapacity = 0;
    LongType draftVocab = 0;
    if (useDraft) {
        auto* draftContext = reinterpret_cast<graph::Context*>(config->draftExtInputContext);
        REQUIRE_TRUE(config->draftNumPlanExternalInputs > 0 && config->draftNumPlanOutputs > 0
                         && draftPlan->getNumRequestedOutputs() == config->draftNumPlanOutputs,
                     0, "autoregressive_decode: invalid CUDA draft-model plan dimensions inputs=%d outputs=%d "
                        "(the plan reports %d outputs)",
                     config->draftNumPlanExternalInputs, config->draftNumPlanOutputs,
                     static_cast<int>(draftPlan->getNumRequestedOutputs()));
        draftExtInputsVec.resize(config->draftNumPlanExternalInputs);
        for (int i = 0; i < config->draftNumPlanExternalInputs; i++) draftExtInputsVec[i] = draftContext->array(i);
        draftPlanOutputsVec.resize(config->draftNumPlanOutputs, nullptr);
        REQUIRE_TRUE(config->draftLogitsOutputIdx >= 0 && config->draftLogitsOutputIdx < config->draftNumPlanOutputs,
                     0, "autoregressive_decode: draft-model logits output index %d is outside [0,%d)",
                     config->draftLogitsOutputIdx, config->draftNumPlanOutputs);
        auto draftArray = [&](int idx, const char* what) -> NDArray* {
            if (idx < 0) return nullptr;
            REQUIRE_TRUE(idx < config->draftNumPlanExternalInputs && draftExtInputsVec[idx] != nullptr, 0,
                         "autoregressive_decode: draft-model %s external input %d is not registered in its context",
                         what, idx);
            return draftExtInputsVec[idx];
        };
        draftInputIds = draftArray(config->draftInputIdsExtIdx, "token-id");
        draftPosIds = draftArray(config->draftPosIdsExtIdx, "position-id");
        draftCausalMask = draftArray(config->draftCausalMaskExtIdx, "causal-mask");
        draftPositionOffset = draftArray(config->draftPositionOffsetExtIdx, "position-offset");
        draftCachePosition = draftArray(config->draftCachePositionExtIdx, "cache-position");
        draftAttentionMask = draftArray(config->draftAttentionMaskExtIdx, "attention-mask");
        draftAttnMaskReformat = draftArray(config->draftAttnMaskReformatExtIdx, "attention-mask-reformat");
        REQUIRE_TRUE(draftInputIds != nullptr && draftInputIds->dataType() == DataType::INT64
                         && draftInputIds->lengthOf() == 1,
                     0, "autoregressive_decode: the draft-model token-id input must be one INT64 token");
        // The position scalars are written by updatePositionIdsKernel: INT64 only.
        for (NDArray* scalar : {draftPosIds, draftPositionOffset, draftCachePosition}) {
            REQUIRE_TRUE(scalar == nullptr || (scalar->dataType() == DataType::INT64 && scalar->lengthOf() == 1), 0,
                         "autoregressive_decode: the draft-model position inputs must be INT64 scalars");
        }
        // Every mask is ONE row [.., maskLen]; the whole row is rewritten before each forward.
        draftCapacity = std::numeric_limits<LongType>::max();
        for (NDArray* mask : {draftCausalMask, draftAttentionMask, draftAttnMaskReformat}) {
            if (mask == nullptr) continue;
            REQUIRE_TRUE(mask->lengthOf() == mask->sizeAt(-1) && mask->lengthOf() > 0, 0,
                         "autoregressive_decode: a draft-model mask must be a single non-empty row");
            draftCapacity = std::min(draftCapacity, mask->sizeAt(-1));
        }
        for (int kv = 0; kv < config->draftNumKvInputs; kv++) {
            NDArray* kvBuffer = draftArray(config->draftKvInputExtIndices[kv], "KV");
            REQUIRE_TRUE(kvBuffer != nullptr && kvBuffer->rankOf() == 4, 0,
                         "autoregressive_decode: draft-model KV buffer %d must be rank 4 [batch, maxSeqLen, heads, dim]",
                         kv);
            draftCapacity = std::min(draftCapacity, kvBuffer->sizeAt(1));
        }
        REQUIRE_TRUE(draftCapacity != std::numeric_limits<LongType>::max() && draftCapacity >= maxKvLen, 0,
                     "autoregressive_decode: the draft model's cache / mask capacity (%lld) is smaller than the "
                     "target's decode envelope (%lld)",
                     (long long)(draftCapacity == std::numeric_limits<LongType>::max() ? 0 : draftCapacity),
                     (long long)maxKvLen);
        draftPlan->markExternalInputVariable(config->draftInputIdsExtIdx);
        if (config->draftPosIdsExtIdx >= 0) draftPlan->markExternalInputVariable(config->draftPosIdsExtIdx);
        if (config->draftCausalMaskExtIdx >= 0) draftPlan->markExternalInputVariable(config->draftCausalMaskExtIdx);
        if (config->draftPositionOffsetExtIdx >= 0) draftPlan->markExternalInputVariable(config->draftPositionOffsetExtIdx);
        if (config->draftCachePositionExtIdx >= 0) draftPlan->markExternalInputVariable(config->draftCachePositionExtIdx);
        if (config->draftAttentionMaskExtIdx >= 0) draftPlan->markExternalInputVariable(config->draftAttentionMaskExtIdx);
        if (config->draftAttnMaskReformatExtIdx >= 0) draftPlan->markExternalInputVariable(config->draftAttnMaskReformatExtIdx);
        for (int kv = 0; kv < config->draftNumKvInputs; kv++) {
            draftPlan->markExternalInputVariable(config->draftKvInputExtIndices[kv]);
            draftPlan->registerDeviceManagedExternalInput(draftExtInputsVec[config->draftKvInputExtIndices[kv]]);
        }
    }
    // Rows [0, draftKvEnd) of the draft KV caches hold the K/V of the committed tokens at the same positions; the
    // draft's prefill left [0, prefillSeqLen) valid and every call leaves [0, currentPosition) valid. The token the
    // decode starts from is kept on the device: inputIds[0] is rewritten every step.
    NDArray* draftY0Device = nullptr;
    const LongType draftFirstPosition = static_cast<LongType>(prefillSeqLen);
    LongType draftKvEnd = draftFirstPosition;
    if (useDraft) {
        std::vector<LongType> draftY0Shape = {1};
        draftY0Device = NDArrayFactory::create('c', draftY0Shape, DataType::INT64, context);
        REQUIRE_TRUE(inputIds->dataType() == DataType::INT64 && inputIds->lengthOf() >= 1, 0,
                     "autoregressive_decode: the target token-id input must be INT64 for the draft-model drafter");
        NDArray::prepareSpecialUse({draftY0Device}, {inputIds});
        auto draftY0Err = sd::memory::CudaMemoryPool::memcpyAsync(
                        draftY0Device->specialBuffer(), inputIds->specialBuffer(), sizeof(LongType),
                        cudaMemcpyDeviceToDevice, *stream);
        REQUIRE_TRUE(draftY0Err == cudaSuccess, 0,
                     "autoregressive_decode: draft-model start-token capture failed: %s", cudaGetErrorString(draftY0Err));
        NDArray::registerSpecialUse({draftY0Device}, {inputIds});
    }

    // -- Round 181: DFlash2 block-diffusion drafter (speculatorType 4) --------
    graph::NativeDynamicShapePlan* dflashDraftPlan = useDflash ? config->dflashDraftPlanHandle : nullptr;
    graph::NativeDynamicShapePlan* dflashKvPlan = useDflash ? config->dflashKvPlanHandle : nullptr;
    std::vector<NDArray*> dflashDraftExtInputsVec;
    std::vector<NDArray*> dflashDraftOutputsVec;
    std::vector<NDArray*> dflashKvExtInputsVec;
    std::vector<NDArray*> dflashKvOutputsVec;
    NDArray* dflashInputIds = nullptr;
    NDArray* dflashAnchorId = nullptr;
    NDArray* dflashCausalMask = nullptr;
    NDArray* dflashPosOffset = nullptr;
    NDArray* dflashCachePos = nullptr;
    NDArray* dflashKvCtxHidden = nullptr;
    NDArray* dflashKvPosOffset = nullptr;
    NDArray* dflashMtpLogits = nullptr;
    std::vector<NDArray*> dflashKvBuffersVec;
    LongType dflashMaskLen = 0;
    LongType dflashKvCap = 0;
    if (useDflash) {
        auto* dDraftCtx = reinterpret_cast<graph::Context*>(config->dflashDraftExtInputContext);
        auto* dKvCtx = reinterpret_cast<graph::Context*>(config->dflashKvExtInputContext);
        REQUIRE_TRUE(config->dflashDraftNumPlanExternalInputs > 0 && config->dflashDraftNumPlanOutputs > 0
                         && dflashDraftPlan->getNumRequestedOutputs() == config->dflashDraftNumPlanOutputs,
                     0, "autoregressive_decode: invalid DFlash2 draft plan dimensions");
        REQUIRE_TRUE(config->dflashKvNumPlanExternalInputs > 0 && config->dflashKvNumPlanOutputs > 0
                         && dflashKvPlan->getNumRequestedOutputs() == config->dflashKvNumPlanOutputs,
                     0, "autoregressive_decode: invalid DFlash2 KV plan dimensions");
        dflashDraftExtInputsVec.resize(config->dflashDraftNumPlanExternalInputs);
        for (int i = 0; i < config->dflashDraftNumPlanExternalInputs; ++i) {
            dflashDraftExtInputsVec[i] = dDraftCtx->array(i);
        }
        dflashDraftOutputsVec.resize(config->dflashDraftNumPlanOutputs, nullptr);
        dflashKvExtInputsVec.resize(config->dflashKvNumPlanExternalInputs);
        for (int i = 0; i < config->dflashKvNumPlanExternalInputs; ++i) {
            dflashKvExtInputsVec[i] = dKvCtx->array(i);
        }
        dflashKvOutputsVec.resize(config->dflashKvNumPlanOutputs, nullptr);

        dflashInputIds = dflashDraftExtInputsVec[config->dflashDraftInputIdsExtIdx];
        dflashAnchorId = dflashDraftExtInputsVec[config->dflashDraftAnchorIdExtIdx];
        dflashCausalMask = dflashDraftExtInputsVec[config->dflashDraftCausalMaskExtIdx];
        dflashPosOffset = dflashDraftExtInputsVec[config->dflashDraftPositionOffsetExtIdx];
        dflashCachePos = dflashDraftExtInputsVec[config->dflashDraftCachePositionExtIdx];
        dflashKvCtxHidden = dflashKvExtInputsVec[config->dflashKvCtxHiddenExtIdx];
        dflashKvPosOffset = dflashKvExtInputsVec[config->dflashKvPositionOffsetExtIdx];
        REQUIRE_TRUE(dflashInputIds != nullptr && dflashAnchorId != nullptr && dflashCausalMask != nullptr
                         && dflashPosOffset != nullptr && dflashCachePos != nullptr
                         && dflashKvCtxHidden != nullptr && dflashKvPosOffset != nullptr,
                     0, "autoregressive_decode: DFlash2 required external inputs missing in context");
        REQUIRE_TRUE(dflashCausalMask->dataType() == DataType::FLOAT32 && dflashCausalMask->rankOf() == 4
                         && dflashCausalMask->sizeAt(2) == config->dflashBlockSize,
                     0, "autoregressive_decode: DFlash2 causal mask must be FLOAT32 [1,1,B,cap]");
        dflashMaskLen = dflashCausalMask->sizeAt(3);
        dflashKvCap = dflashMaskLen;
        const int kvCount = 2 * config->dflashNumLayers;
        dflashKvBuffersVec.resize(kvCount, nullptr);
        for (int i = 0; i < kvCount; ++i) {
            NDArray* kvBuf = dflashDraftExtInputsVec[config->dflashDraftKvInputExtIndices[i]];
            REQUIRE_TRUE(kvBuf != nullptr && kvBuf->rankOf() == 4, 0,
                         "autoregressive_decode: DFlash2 KV cache %d must be rank 4 [1,cap,kvH,headDim]", i);
            dflashKvBuffersVec[i] = kvBuf;
            dflashKvCap = std::min(dflashKvCap, kvBuf->sizeAt(1));
            dflashDraftPlan->markExternalInputVariable(config->dflashDraftKvInputExtIndices[i]);
            dflashDraftPlan->registerDeviceManagedExternalInput(kvBuf);
        }
        dflashDraftPlan->markExternalInputVariable(config->dflashDraftInputIdsExtIdx);
        dflashDraftPlan->markExternalInputVariable(config->dflashDraftAnchorIdExtIdx);
        dflashDraftPlan->markExternalInputVariable(config->dflashDraftCausalMaskExtIdx);
        dflashDraftPlan->markExternalInputVariable(config->dflashDraftPositionOffsetExtIdx);
        dflashDraftPlan->markExternalInputVariable(config->dflashDraftCachePositionExtIdx);
        if (useMohp) {
            REQUIRE_TRUE(config->dflashMtpLogitsExtIdx >= 0
                             && config->dflashMtpLogitsExtIdx < config->dflashDraftNumPlanExternalInputs,
                         0, "autoregressive_decode: dflashMtpLogitsExtIdx out of range");
            dflashMtpLogits = dflashDraftExtInputsVec[config->dflashMtpLogitsExtIdx];
            REQUIRE_TRUE(dflashMtpLogits != nullptr, 0,
                         "autoregressive_decode: MoHP dflash_mtp_logits external input is null");
            dflashDraftPlan->markExternalInputVariable(config->dflashMtpLogitsExtIdx);
            dflashDraftPlan->registerDeviceManagedExternalInput(dflashMtpLogits);
        }
        dflashKvPlan->markExternalInputVariable(config->dflashKvCtxHiddenExtIdx);
        dflashKvPlan->markExternalInputVariable(config->dflashKvPositionOffsetExtIdx);
    }

    const bool mtpRepairReady = config->mtpRepairPlanHandle != nullptr
        && config->mtpRepairExtInputContext != nullptr;
    if (mtpRepairReady) {
        auto* repairContext = reinterpret_cast<graph::Context*>(config->mtpRepairExtInputContext);
        REQUIRE_TRUE(config->mtpRepairNumPlanExternalInputs > 0
                         && config->mtpRepairNumPlanOutputs > 0,
                     0, "autoregressive_decode: invalid MTP repair plan dimensions");
        mtpRepairExtInputsVec.resize(config->mtpRepairNumPlanExternalInputs);
        for (int i = 0; i < config->mtpRepairNumPlanExternalInputs; i++) {
            mtpRepairExtInputsVec[i] = repairContext->array(i);
        }
        auto setRepairInput = [&](int idx, NDArray* array) {
            if (idx >= 0 && idx < static_cast<int>(mtpRepairExtInputsVec.size()))
                mtpRepairExtInputsVec[idx] = array;
        };
        setRepairInput(config->mtpRepairInputIdsExtIdx, config->mtpInputIds);
        setRepairInput(config->mtpRepairTargetHiddenExtIdx, config->mtpTargetHidden);
        setRepairInput(config->mtpRepairCausalMaskExtIdx, config->mtpCausalMask);
        setRepairInput(config->mtpRepairPositionOffsetExtIdx, config->mtpPositionOffset);
        setRepairInput(config->mtpRepairCachePositionExtIdx, config->mtpCachePosition);
        setRepairInput(config->mtpRepairKvInputExtIndices[0], config->mtpKvBuffers[0]);
        setRepairInput(config->mtpRepairKvInputExtIndices[1], config->mtpKvBuffers[1]);
        mtpRepairExtInputs = mtpRepairExtInputsVec.data();
        mtpRepairPlanOutputsVec.resize(config->mtpRepairNumPlanOutputs, nullptr);
        mtpRepairPlanOutputs = mtpRepairPlanOutputsVec.data();
        auto markRepairVariable = [&](int idx) {
            if (idx >= 0) config->mtpRepairPlanHandle->markExternalInputVariable(idx);
        };
        markRepairVariable(config->mtpRepairInputIdsExtIdx);
        markRepairVariable(config->mtpRepairTargetHiddenExtIdx);
        markRepairVariable(config->mtpRepairCausalMaskExtIdx);
        markRepairVariable(config->mtpRepairPositionOffsetExtIdx);
        markRepairVariable(config->mtpRepairCachePositionExtIdx);
        markRepairVariable(config->mtpRepairKvInputExtIndices[0]);
        markRepairVariable(config->mtpRepairKvInputExtIndices[1]);
    }

    const bool mtpRepairBatchReady = config->mtpRepairBatchPlanHandle != nullptr
        && config->mtpRepairBatchExtInputContext != nullptr
        && config->mtpRepairBatchWidth > 0;
    if (mtpRepairBatchReady) {
        auto* batchRepairContext = reinterpret_cast<graph::Context*>(config->mtpRepairBatchExtInputContext);
        REQUIRE_TRUE(config->mtpRepairBatchNumPlanExternalInputs > 0
                         && config->mtpRepairBatchNumPlanOutputs > 0,
                     0, "autoregressive_decode: invalid batched MTP repair plan dimensions");
        REQUIRE_TRUE(config->mtpRepairBatchInputIds != nullptr
                         && config->mtpRepairBatchTargetHidden != nullptr
                         && config->mtpRepairBatchCausalMask != nullptr
                         && config->mtpRepairBatchPositionOffset != nullptr
                         && config->mtpRepairBatchCachePosition != nullptr,
                     0, "autoregressive_decode: batched MTP repair arrays are null");
        REQUIRE_TRUE(config->mtpRepairBatchInputIds->rankOf() == 2
                         && config->mtpRepairBatchInputIds->sizeAt(0) == 1
                         && config->mtpRepairBatchInputIds->sizeAt(1) == config->mtpRepairBatchWidth
                         && config->mtpRepairBatchInputIds->dataType() == DataType::INT64
                         && config->mtpRepairBatchTargetHidden->rankOf() == 3
                         && config->mtpRepairBatchTargetHidden->sizeAt(0) == 1
                         && config->mtpRepairBatchTargetHidden->sizeAt(1) == config->mtpRepairBatchWidth
                         && config->mtpRepairBatchCausalMask->rankOf() == 4
                         && config->mtpRepairBatchCausalMask->sizeAt(0) == 1
                         && config->mtpRepairBatchCausalMask->sizeAt(1) == 1
                         && config->mtpRepairBatchCausalMask->sizeAt(2) == config->mtpRepairBatchWidth
                         && config->mtpRepairBatchCausalMask->sizeAt(3) > 0
                         && config->mtpRepairBatchPositionOffset->lengthOf() == 1
                         && config->mtpRepairBatchCachePosition->lengthOf() == 1,
                     0, "autoregressive_decode: invalid batched MTP repair array geometry");
        mtpRepairBatchExtInputsVec.resize(config->mtpRepairBatchNumPlanExternalInputs);
        for (int i = 0; i < config->mtpRepairBatchNumPlanExternalInputs; i++) {
            mtpRepairBatchExtInputsVec[i] = batchRepairContext->array(i);
        }
        auto setBatchRepairInput = [&](int idx, NDArray* array) {
            if (idx >= 0 && idx < static_cast<int>(mtpRepairBatchExtInputsVec.size()))
                mtpRepairBatchExtInputsVec[idx] = array;
        };
        setBatchRepairInput(config->mtpRepairBatchInputIdsExtIdx, config->mtpRepairBatchInputIds);
        setBatchRepairInput(config->mtpRepairBatchTargetHiddenExtIdx, config->mtpRepairBatchTargetHidden);
        setBatchRepairInput(config->mtpRepairBatchCausalMaskExtIdx, config->mtpRepairBatchCausalMask);
        setBatchRepairInput(config->mtpRepairBatchPositionOffsetExtIdx, config->mtpRepairBatchPositionOffset);
        setBatchRepairInput(config->mtpRepairBatchCachePositionExtIdx, config->mtpRepairBatchCachePosition);
        setBatchRepairInput(config->mtpRepairBatchKvInputExtIndices[0], config->mtpKvBuffers[0]);
        setBatchRepairInput(config->mtpRepairBatchKvInputExtIndices[1], config->mtpKvBuffers[1]);
        mtpRepairBatchExtInputs = mtpRepairBatchExtInputsVec.data();
        mtpRepairBatchPlanOutputsVec.resize(config->mtpRepairBatchNumPlanOutputs, nullptr);
        mtpRepairBatchPlanOutputs = mtpRepairBatchPlanOutputsVec.data();
        auto markBatchRepairVariable = [&](int idx) {
            if (idx >= 0) config->mtpRepairBatchPlanHandle->markExternalInputVariable(idx);
        };
        markBatchRepairVariable(config->mtpRepairBatchInputIdsExtIdx);
        markBatchRepairVariable(config->mtpRepairBatchTargetHiddenExtIdx);
        markBatchRepairVariable(config->mtpRepairBatchCausalMaskExtIdx);
        markBatchRepairVariable(config->mtpRepairBatchPositionOffsetExtIdx);
        markBatchRepairVariable(config->mtpRepairBatchCachePositionExtIdx);
        markBatchRepairVariable(config->mtpRepairBatchKvInputExtIndices[0]);
        markBatchRepairVariable(config->mtpRepairBatchKvInputExtIndices[1]);
        config->mtpRepairBatchPlanHandle->registerDeviceManagedExternalInput(config->mtpKvBuffers[0]);
        config->mtpRepairBatchPlanHandle->registerDeviceManagedExternalInput(config->mtpKvBuffers[1]);
    }

    // KV_CACHE-gated chain probe: per chain exec, sample the carry-in hidden,
    // input token, and hidden-out (async D2H on the exec stream, drained by the
    // acceptance path's existing sync - no new sync points). Diagnoses whether
    // the draft chain's hidden/token carry is visible to the predictor plan.
    // Raw samples preserve HALF/BFLOAT16/FLOAT/DOUBLE storage bits equally.
    uint64_t mtpChainCarryIn[33][2] = {};
    uint64_t mtpChainHidOut[33][2] = {};
    size_t mtpChainSampleBytes[33] = {};
    LongType mtpChainTok[33] = {};
    int mtpChainSampled = 0;

    // ── Split-boundary discriminator (SEAM_WATCH): bounded global-token-window
    // observation. Gated on the EXISTING DspDiagnostics KV_CACHE mask (the same
    // -Dnd4j.dsp.diagnostics=KV_CACHE channel every other probe in this file
    // uses) - no new configuration surface. The watched window is a named
    // constant pair for THIS investigation: the first divergence is at global
    // output index 20, and the window 18..21 includes the transaction that
    // produces or crosses it. globalBegin = config->sampleConfig.generatedTokenOffset
    // (the Java handoff's completed count) + this call's tokensGenerated.
    constexpr int SEAM_WATCH_LO = 18;
    constexpr int SEAM_WATCH_HI = 21;
    bool seamWatchEnabled = DSP_DIAG_ENABLED(KV_CACHE);
    const int seamGlobalOffset = config != nullptr ? config->sampleConfig.generatedTokenOffset : 0;
    auto seamWatchActive = [&](int globalBegin, int emitCount) {
        if (!seamWatchEnabled) return false;
        const int globalEnd = globalBegin + emitCount;
        return globalEnd > SEAM_WATCH_LO && globalBegin <= SEAM_WATCH_HI;
    };
    // Pinned observation slots: predictor-pre-exec (A), target-ext-ready (B),
    // decision (C), finalized (D) - one slot per watched step invocation, small
    // fixed counts. Owners retained through the loop; drained at the existing
    // acceptance/final sync boundaries only.
    struct SeamWatchSlot {
        bool armed = false;
        int globalBegin = -1;
        LongType basePosition = -1;
        LongType currentPositionBase = -1;
        int step = -1;
        // Observation A: predictor boundary.
        LongType predTok = -1;
        LongType predRow = -1;
        LongType predRope = -1;
        LongType predCache = -1;
        // Predictor mask columns around the pending row (dtype-decoded floats).
        float predMaskCols[6] = {};
        LongType predMaskCol0 = -1;
        int predMaskCount = 0;
        // Observation B: target ext after preparation.
        LongType targetInputIds[8] = {};
        int targetInputCount = 0;
        LongType deviceAsl = -1;
        int activeWindow = -1;
        int windowMax = -1;
        float targetMaskCols[8] = {};
        LongType targetMaskCol0 = -1;
        int targetMaskCount = 0;
        int proposedCount = 0;
        int maxPropose = 0;
        int remainingOutput = 0;
        int outputDraftCapacity = 0;
        int effectiveK = 0;
        // Observation C: decision.
        LongType draftIds[8] = {};
        LongType argmaxRows[8] = {};
        float logitsRow0Top[4] = {};
        int acceptedDrafts = -1;
        int provisionalConsumed = -1;
        int finalizedConsumed = -1;
        int storedCount = -1;
        const char* recoveryPath = "none";
        // Observation D: finalized.
        LongType emittedTokens[8] = {};
        int emittedCount = 0;
        LongType nextPosition = -1;
        LongType pendingTok = -1;
        float postMaskCols[8] = {};
        LongType postMaskCol0 = -1;
        bool terminalNormalizeRan = false;
        const char* exitPath = "spec";
    };
    // Watched steps cannot exceed the window span + a small margin (a step
    // crossing the window arms once). 8 slots is ample for a 4-token window.
    constexpr int SEAM_WATCH_SLOTS = 8;
    SeamWatchSlot seamSlots[SEAM_WATCH_SLOTS];
    int seamSlotCount = 0;
    // Pinned host buffers for the async device reads queued by armed slots:
    // mask neighborhood (both rows x 4 cols), input ids (8), ASL (1), logits
    // row 0 top-4. All reads ride the existing acceptance sync; no new syncs.
    static_assert(SEAM_WATCH_SLOTS > 0, "seam watch slots must be positive");
    float* seamPinnedTargetMask = nullptr;
    LongType* seamPinnedInputIds = nullptr;
    LongType* seamPinnedAsl = nullptr;
    float* seamPinnedLogits = nullptr;
    float* seamPinnedPredMask = nullptr;
    LongType* seamPinnedPredTok = nullptr;
    LongType* seamPinnedPredRope = nullptr;
    LongType* seamPinnedPredCache = nullptr;
    // Loop-scope arming + drain state for Observation A (set in the step loop,
    // consumed by executeMtpCuda, drained at the acceptance sync).
    bool seamPredArmed = false;
    LongType seamPredMaskCol0 = -1;
    int seamPredMaskCount = 0;
    if (seamWatchEnabled) {
        cudaError_t pinErr = cudaSuccess;
        pinErr = cudaHostAlloc(&seamPinnedTargetMask,
            SEAM_WATCH_SLOTS * 8 * sizeof(float), cudaHostAllocDefault);
        if (pinErr == cudaSuccess)
            pinErr = cudaHostAlloc(&seamPinnedInputIds,
                SEAM_WATCH_SLOTS * 8 * sizeof(LongType), cudaHostAllocDefault);
        if (pinErr == cudaSuccess)
            pinErr = cudaHostAlloc(&seamPinnedAsl,
                SEAM_WATCH_SLOTS * sizeof(LongType), cudaHostAllocDefault);
        if (pinErr == cudaSuccess)
            pinErr = cudaHostAlloc(&seamPinnedLogits,
                SEAM_WATCH_SLOTS * 4 * sizeof(float), cudaHostAllocDefault);
        if (pinErr == cudaSuccess)
            pinErr = cudaHostAlloc(&seamPinnedPredMask,
                SEAM_WATCH_SLOTS * 6 * sizeof(float), cudaHostAllocDefault);
        if (pinErr == cudaSuccess)
            pinErr = cudaHostAlloc(&seamPinnedPredTok,
                SEAM_WATCH_SLOTS * sizeof(LongType), cudaHostAllocDefault);
        if (pinErr == cudaSuccess)
            pinErr = cudaHostAlloc(&seamPinnedPredRope,
                SEAM_WATCH_SLOTS * sizeof(LongType), cudaHostAllocDefault);
        if (pinErr == cudaSuccess)
            pinErr = cudaHostAlloc(&seamPinnedPredCache,
                SEAM_WATCH_SLOTS * sizeof(LongType), cudaHostAllocDefault);
        if (pinErr != cudaSuccess) {
            // Allocation failure: disable (observability failure, loudly noted).
            DSP_DIAG(KV_CACHE,
                     "SEAM_WATCH disabled: pinned alloc failed %s", cudaGetErrorString(pinErr));
            seamWatchEnabled = false;
        }
    }

    // KV self-row write-visibility probe (loop scope so the speculative accept
    // block drains it): slot-0 arm records the position; the accept block re-reads
    // the same K row after executeSteadyState and compares.
    LongType kvSelfRowAfterPos = -1;
    NDArray* kvSelfRowAfterBuf = nullptr;

    // Adaptive MTP chain-depth cap. Recursive drafting feeds the predictor its
    // OWN output hidden - out-of-distribution for heads trained only on trunk
    // hidden (measured: Qwen3.5-0.8B bundled head hits 41% at position 0 and
    // 0/51 at position 1 even when position 0's token was correct). Positions
    // that never accept still cost one full predictor execution per step and
    // widen the verification window, so once a position has enough evaluations
    // with zero accepts, stop proposing past it. Counters persist across the
    // whole generation (this function IS the decode loop).
    int mtpChainCap = specK;
    int mtpPosEvaluated[33] = {};
    int mtpPosAccepted[33] = {};
    constexpr int MTP_CHAIN_CAP_MIN_EVALS = 12;

    // Explicit artifact request only: no ALL/KV_CACHE/debug activation. One
    // process-wide bounded owner, independent of plan epochs and chain slots.
    auto& tensorDiagnostics = graph::DspDiagnostics::getInstance();
    const bool captureMtpInputs = useMtp && tensorDiagnostics.tensorSnapshotRequested()
        && tensorDiagnostics.beginTensorSnapshot("executeMtpCuda/pre-executeSteadyState",
                                                  reinterpret_cast<void*>(*stream));
    int mtpSnapshotCall = 0;

    // -- Write carry to the live array -------------------------------------
    // The MTP carry arrays are registered as device-managed, so the predictor
    // plan's CUDA graph reads them directly (no staging indirection). Writing
    // to the live array on the decode stream is sufficient: the graph replay
    // is stream-ordered after the write.
    auto writeMtpCarry = [&](NDArray* liveArray, int extIdx,
                              const void* src, size_t bytes) {
        NDArray::prepareSpecialUse({liveArray}, {});
        auto carryErr = sd::memory::CudaMemoryPool::memcpyAsync(liveArray->specialBuffer(), src, bytes,
                        cudaMemcpyDeviceToDevice, *stream);
        REQUIRE_TRUE(carryErr == cudaSuccess, 0,
                     "autoregressive_decode: MTP carry write (ext %d) failed: %s",
                     extIdx, cudaGetErrorString(carryErr));
        NDArray::registerSpecialUse({liveArray}, {});
    };

    // Execute the optional KV-only repair plan and scatter its BSHD outputs into
    // the predictor cache. This path intentionally has no logits/hidden output
    // publication, so it cannot execute the predictor LM head or recursive carry.
    auto executeMtpRepairCuda = [&](LongType targetTokenPosition) {
        REQUIRE_TRUE(mtpRepairReady, 0,
                     "autoregressive_decode: MTP KV-only repair plan is unavailable");
        const LongType predictorRow = targetTokenPosition - 1;
        REQUIRE_TRUE(targetTokenPosition >= 1 && predictorRow >= 0, 0,
                     "autoregressive_decode: invalid KV-only repair target position");
        NDArray::prepareSpecialUse({config->mtpPositionOffset, config->mtpCachePosition}, {});
        updateTwoPositionIdsKernel<<<scalarUpdateDims.x, scalarUpdateDims.y, scalarUpdateDims.z, *stream>>>(
            config->mtpPositionOffset->specialBuffer(), config->mtpCachePosition->specialBuffer(), predictorRow);
        if (config->mtpRepairCausalMaskExtIdx >= 0) {
            NDArray::prepareSpecialUse({config->mtpCausalMask}, {config->mtpCausalMask});
            BUILD_SINGLE_SELECTOR(config->mtpCausalMask->dataType(), updateCausalMaskLauncher,
                                  (stream, config->mtpCausalMask->specialBuffer(),
                                   predictorRow, mtpMaskLen), SD_FLOAT_TYPES);
            NDArray::registerSpecialUse({config->mtpCausalMask}, {config->mtpCausalMask});
        }
        NDArray::registerSpecialUse({config->mtpPositionOffset, config->mtpCachePosition}, {});
        // The retained carry/token writes above run on the decode caller stream,
        // while the independent repair plan may replay on the DSP execution
        // stream. Preserve the device-side happens-before contract only when the
        // streams actually differ (reusing one event across the decode loop).
        mtpCarryEvent.syncIfCrossStream(*stream);
        const auto repairPhaseBefore = config->mtpRepairPlanHandle->getPlanPhase();
        const auto repairSettledBefore = decode::SettledSteps::before(config->mtpRepairPlanHandle);
        config->mtpRepairPlanHandle->bindRandomGenerator(planRandomGenerator);
        Status repairStatus = config->mtpRepairPlanHandle->executeSteadyState(
            mtpRepairExtInputs, config->mtpRepairNumPlanExternalInputs,
            mtpRepairPlanOutputs, config->mtpRepairNumPlanOutputs,
            reinterpret_cast<void*>(const_cast<cudaStream_t*>(stream)));
        settledSteps.after(config->mtpRepairPlanHandle, repairSettledBefore);
        const auto repairPhaseAfter = config->mtpRepairPlanHandle->getPlanPhase();
        if (repairPhaseBefore != repairPhaseAfter) p0.planPhaseTransitions++;
        if (repairPhaseAfter == graph::PlanPhase::REPLAYING) p0.planReplayForwards++;
        else p0.planWarmupForwards++;
        REQUIRE_TRUE(repairStatus == Status::OK, 0,
                     "autoregressive_decode: KV-only repair plan failed at row %lld",
                     (long long)predictorRow);
        REQUIRE_TRUE(config->mtpRepairKeyOutputIdx >= 0
                         && config->mtpRepairKeyOutputIdx < config->mtpRepairNumPlanOutputs
                         && config->mtpRepairValueOutputIdx >= 0
                         && config->mtpRepairValueOutputIdx < config->mtpRepairNumPlanOutputs,
                     0, "autoregressive_decode: KV-only repair output indices are invalid");
        NDArray* key = mtpRepairPlanOutputs[config->mtpRepairKeyOutputIdx];
        NDArray* value = mtpRepairPlanOutputs[config->mtpRepairValueOutputIdx];
        REQUIRE_TRUE(key != nullptr && value != nullptr && key->rankOf() == 4 && value->rankOf() == 4,
                     0, "autoregressive_decode: KV-only repair outputs are invalid");
        NDArray::prepareSpecialUse({config->mtpKvBuffers[0], config->mtpKvBuffers[1]}, {key, value});
        ops::helpers::kvInPlaceWriteBSHDPair(config->mtpKvBuffers[0], key,
                                             config->mtpKvBuffers[1], value,
                                             config->mtpCachePosition->specialBuffer(), context);
        NDArray::registerSpecialUse({config->mtpKvBuffers[0], config->mtpKvBuffers[1]}, {key, value});
        if (mtpQsaKeyCache != nullptr && config->mtpRepairQsaKRawOutputIdx >= 0
            && config->mtpRepairQsaKRawOutputIdx < config->mtpRepairNumPlanOutputs) {
            scatterMtpQsaKRaw(mtpRepairPlanOutputs[config->mtpRepairQsaKRawOutputIdx], predictorRow, 1);
        }
        // The scatter is queued on the caller stream, while the next predictor
        // replay may use the DSP execution stream. Publish the repaired cache
        // row across that boundary before returning to the decode loop.
        mtpCarryEvent.syncIfCrossStream(*stream);
        p0.predictorRepairForwards++;
    };

    // Execute the fixed-width B=1 repair plan once for the contiguous accepted
    // prefix. The five stable arrays are overwritten in place; inactive rows
    // remain masked and are never scattered into the predictor cache.
    auto executeMtpRepairBatchCuda = [&](int activeRows, LongType predictorBase) {
        REQUIRE_TRUE(mtpRepairBatchReady, 0,
                     "autoregressive_decode: batched MTP KV-only repair plan is unavailable");
        REQUIRE_TRUE(activeRows >= 1 && activeRows <= config->mtpRepairBatchWidth,
                     0, "autoregressive_decode: invalid active batched repair rows %d/%d",
                     activeRows, config->mtpRepairBatchWidth);
        REQUIRE_TRUE(predictorBase >= 0, 0,
                     "autoregressive_decode: invalid batched repair predictor base %lld",
                     (long long)predictorBase);
        NDArray* ids = config->mtpRepairBatchInputIds;
        NDArray* hidden = config->mtpRepairBatchTargetHidden;
        NDArray* mask = config->mtpRepairBatchCausalMask;
        NDArray* position = config->mtpRepairBatchPositionOffset;
        NDArray* cachePosition = config->mtpRepairBatchCachePosition;
        REQUIRE_TRUE(config->targetHiddenOutputIdx >= 0
                         && config->targetHiddenOutputIdx < numPlanOutputs,
                     0, "autoregressive_decode: batched repair target hidden output index is invalid");
        NDArray* targetHiddenRows = planOutputs[config->targetHiddenOutputIdx];
        REQUIRE_TRUE(targetHiddenRows != nullptr && targetHiddenRows->rankOf() == 3
                         && targetHiddenRows->sizeAt(0) == 1
                         && targetHiddenRows->sizeAt(1) >= activeRows
                         && targetHiddenRows->sizeAt(2) == hidden->sizeAt(2)
                         && targetHiddenRows->dataType() == hidden->dataType()
                         && targetHiddenRows->ordering() == 'c'
                         && shape::strideDescendingCAscendingF(targetHiddenRows->shapeInfo()),
                     0, "autoregressive_decode: batched repair target hidden rows are not contiguous [1,W,H]");
        REQUIRE_TRUE(ids->ordering() == 'c' && shape::strideDescendingCAscendingF(ids->shapeInfo())
                         && hidden->ordering() == 'c' && shape::strideDescendingCAscendingF(hidden->shapeInfo()),
                     0, "autoregressive_decode: batched repair inputs must use contiguous C layout");
        const LongType maskLen = mask->sizeAt(3);
        // Only the active prefix is written and scattered; inactive rows are
        // masked finite and their outputs are ignored, so requiring the whole
        // physical width inside the mask would reject valid near-capacity
        // repairs. The scatter capacity check below covers the active rows.
        REQUIRE_TRUE(predictorBase + activeRows <= maskLen,
                     0, "autoregressive_decode: batched repair active prefix exceeds mask capacity");
        REQUIRE_TRUE(config->mtpKvBuffers[0] != nullptr && config->mtpKvBuffers[1] != nullptr
                         && config->mtpKvBuffers[0]->rankOf() == 4
                         && config->mtpKvBuffers[1]->rankOf() == 4
                         && config->mtpKvBuffers[0]->sizeAt(0) == 1
                         && config->mtpKvBuffers[1]->sizeAt(0) == 1
                         && config->mtpKvBuffers[0]->sizeAt(2) == config->mtpKvBuffers[1]->sizeAt(2)
                         && config->mtpKvBuffers[0]->sizeAt(3) == config->mtpKvBuffers[1]->sizeAt(3)
                         && config->mtpKvBuffers[0]->dataType() == config->mtpKvBuffers[1]->dataType(),
                     0, "autoregressive_decode: batched repair KV caches must be matching BSHD arrays");

        const LongType hiddenRowBytes = hidden->sizeAt(2) * hidden->sizeOfT();
        const size_t repairHiddenBytes = static_cast<size_t>(activeRows) * static_cast<size_t>(hiddenRowBytes);
        const bool refillRepairMask = config->mtpRepairBatchCausalMaskExtIdx >= 0;
        // The graph may prune its mask input. Do not refill or publish a
        // fabricated mask write when no repair-plan consumer exists.
        NDArray::prepareSpecialUse({ids, hidden, position, cachePosition, refillRepairMask ? mask : nullptr},
                                   {specArgmaxDevice, targetHiddenRows});
        if (refillRepairMask) {
            BUILD_SINGLE_SELECTOR(
                mask->dataType(), prepareMtpRepairBatchInputsLauncher,
                (stream, ids->specialBuffer(), specArgmaxDevice->specialBuffer(),
                 static_cast<LongType>(activeRows),
                 hidden->specialBuffer(), targetHiddenRows->specialBuffer(), repairHiddenBytes,
                 position->specialBuffer(), cachePosition->specialBuffer(), predictorBase,
                 mask->specialBuffer(), static_cast<LongType>(config->mtpRepairBatchWidth), maskLen),
                SD_FLOAT_TYPES);
        } else {
            prepareMtpRepairBatchInputsLauncher<float>(
                stream, ids->specialBuffer(), specArgmaxDevice->specialBuffer(),
                static_cast<LongType>(activeRows),
                hidden->specialBuffer(), targetHiddenRows->specialBuffer(), repairHiddenBytes,
                position->specialBuffer(), cachePosition->specialBuffer(), predictorBase,
                nullptr, 0, 0);
        }
        NDArray::registerSpecialUse({ids, hidden, position, cachePosition, refillRepairMask ? mask : nullptr},
                                    {specArgmaxDevice, targetHiddenRows});

        mtpCarryEvent.syncIfCrossStream(*stream);
        const auto repairPhaseBefore = config->mtpRepairBatchPlanHandle->getPlanPhase();
        const auto repairSettledBefore = decode::SettledSteps::before(config->mtpRepairBatchPlanHandle);
        config->mtpRepairBatchPlanHandle->bindRandomGenerator(planRandomGenerator);
        Status repairStatus = config->mtpRepairBatchPlanHandle->executeSteadyState(
            mtpRepairBatchExtInputs, config->mtpRepairBatchNumPlanExternalInputs,
            mtpRepairBatchPlanOutputs, config->mtpRepairBatchNumPlanOutputs,
            reinterpret_cast<void*>(const_cast<cudaStream_t*>(stream)));
        settledSteps.after(config->mtpRepairBatchPlanHandle, repairSettledBefore);
        const auto repairPhaseAfter = config->mtpRepairBatchPlanHandle->getPlanPhase();
        if (repairPhaseBefore != repairPhaseAfter) p0.planPhaseTransitions++;
        if (repairPhaseAfter == graph::PlanPhase::REPLAYING) p0.planReplayForwards++;
        else p0.planWarmupForwards++;
        REQUIRE_TRUE(repairStatus == Status::OK, 0,
                     "autoregressive_decode: batched MTP K/V-only repair plan failed at base row %lld",
                     (long long)predictorBase);
        REQUIRE_TRUE(config->mtpRepairBatchKeyOutputIdx >= 0
                         && config->mtpRepairBatchKeyOutputIdx < config->mtpRepairBatchNumPlanOutputs
                         && config->mtpRepairBatchValueOutputIdx >= 0
                         && config->mtpRepairBatchValueOutputIdx < config->mtpRepairBatchNumPlanOutputs,
                     0, "autoregressive_decode: batched repair output indices are invalid");
        NDArray* key = mtpRepairBatchPlanOutputs[config->mtpRepairBatchKeyOutputIdx];
        NDArray* value = mtpRepairBatchPlanOutputs[config->mtpRepairBatchValueOutputIdx];
        // Match the floating source/destination families supported by the
        // stride-aware BSHD scatter. It converts values while writing; requiring
        // identical source/cache dtypes rejects valid FLOAT -> HALF repair.
        const auto repairScatterTypeSupported = [](DataType dtype) {
            return dtype == DataType::HALF || dtype == DataType::BFLOAT16
                || dtype == DataType::FLOAT32 || dtype == DataType::DOUBLE;
        };
        REQUIRE_TRUE(key != nullptr && value != nullptr && key->rankOf() == 4 && value->rankOf() == 4
                         && key->sizeAt(0) == 1 && value->sizeAt(0) == 1
                         && key->sizeAt(1) >= activeRows && value->sizeAt(1) >= activeRows
                         && key->sizeAt(2) == config->mtpKvBuffers[0]->sizeAt(2)
                         && value->sizeAt(2) == config->mtpKvBuffers[1]->sizeAt(2)
                         && key->sizeAt(3) == config->mtpKvBuffers[0]->sizeAt(3)
                         && value->sizeAt(3) == config->mtpKvBuffers[1]->sizeAt(3)
                         && repairScatterTypeSupported(key->dataType())
                         && repairScatterTypeSupported(value->dataType())
                         && repairScatterTypeSupported(config->mtpKvBuffers[0]->dataType())
                         && repairScatterTypeSupported(config->mtpKvBuffers[1]->dataType())
                         && predictorBase + activeRows <= config->mtpKvBuffers[0]->sizeAt(1)
                         && predictorBase + activeRows <= config->mtpKvBuffers[1]->sizeAt(1),
                     0, "autoregressive_decode: batched repair outputs/caches violate BSHD capacity contract");
        auto scatterRepairKv = [&](NDArray* kArr, NDArray* vArr) {
            NDArray::prepareSpecialUse({config->mtpKvBuffers[0], config->mtpKvBuffers[1]},
                                       {kArr, vArr});
            ops::helpers::kvInPlaceWriteBSHDPair(config->mtpKvBuffers[0], kArr,
                                                 config->mtpKvBuffers[1], vArr,
                                                 cachePosition->specialBuffer(), context);
            NDArray::registerSpecialUse({config->mtpKvBuffers[0], config->mtpKvBuffers[1]},
                                        {kArr, vArr});
        };
        if (activeRows == key->sizeAt(1)) {
            scatterRepairKv(key, value);
        } else {
            const LongType kHeads = key->sizeAt(2);
            const LongType kDim = key->sizeAt(3);
            const LongType vHeads = value->sizeAt(2);
            const LongType vDim = value->sizeAt(3);
            const bool denseC =
                key->ordering() == 'c'
                && shape::strideDescendingCAscendingF(key->shapeInfo())
                && key->strideAt(3) == 1
                && key->strideAt(2) == kDim
                && key->strideAt(1) == kHeads * kDim
                && value->ordering() == 'c'
                && shape::strideDescendingCAscendingF(value->shapeInfo())
                && value->strideAt(3) == 1
                && value->strideAt(2) == vDim
                && value->strideAt(1) == vHeads * vDim
                && kHeads == vHeads && kDim == vDim;
            LongType* kShape = denseC
                ? repairPrefixShapeCache.getKey(activeRows, key->dataType(), kHeads, kDim)
                : nullptr;
            LongType* vShape = (kShape != nullptr)
                ? repairPrefixShapeCache.getVal(activeRows, value->dataType(), vHeads, vDim)
                : nullptr;
            if (kShape != nullptr && vShape != nullptr) {
                NDArray keyBorrow(key->dataBuffer(), kShape, key->getContext(), key->offset());
                NDArray valBorrow(value->dataBuffer(), vShape, value->getContext(), value->offset());
                scatterRepairKv(&keyBorrow, &valBorrow);
            } else {
                std::vector<LongType> prefix{0, 1, 0, activeRows, 0, kHeads, 0, kDim};
                NDArray* keyPrefix = (*key)(prefix, true);
                NDArray* valuePrefix = (*value)(prefix, true);
                scatterRepairKv(keyPrefix, valuePrefix);
                delete keyPrefix;
                delete valuePrefix;
            }
        }
        if (mtpQsaKeyCache != nullptr && config->mtpRepairBatchQsaKRawOutputIdx >= 0
            && config->mtpRepairBatchQsaKRawOutputIdx < config->mtpRepairBatchNumPlanOutputs) {
            scatterMtpQsaKRaw(mtpRepairBatchPlanOutputs[config->mtpRepairBatchQsaKRawOutputIdx],
                              predictorBase, activeRows);
        }
        mtpCarryEvent.syncIfCrossStream(*stream);
        p0.predictorRepairForwards++;
    };

    // -- Sampled speculative verification (ADR 0106 amendment) --------------------------
    // A SAMPLE-strategy decode (temperature / top-k / top-p under AUTO or SAMPLE) verifies a window with the
    // speculative-sampling rule of helpers::treeSpeculativeSampling instead of argmax equality: draft d_r is accepted
    // with probability min(1, p_target(d_r) / p_draft(d_r)), the first rejection draws the emitted token from the
    // normalized residual max(0, p_target - p_draft), and a fully accepted window draws its bonus token from the last
    // row. p_target is the distribution tokenSamplePolicy samples from at that position (same penalties, filters,
    // temperature, top-k, top-p and Philox stream), so the emitted tokens are distributed exactly as non-speculative
    // sampling, whatever the drafter. N-gram drafts are point masses (p_draft = 1); the bundled MTP predictor and the
    // draft model draw each draft from their own temperature / top-k / top-p distribution. A SPECULATIVE-strategy
    // config (SamplingConfig.speculative(), greedy) or temperature <= 0 resolves to GREEDY and keeps argmax
    // verification, bit-identical to greedy decode. Everything here is stream-ordered; the verified tokens ride the
    // acceptance readback through specArgmaxDevice, the accepted count through pinnedSampledAccepted.
    //
    // Resolved ONCE per decode call (never per step): seed<=0 asks for a nondeterministic stream via
    // RandomGenerator's own time-based root; every step's RNG root derives from this single resolved seed via
    // tokenSampleStepSeed, the same rule CPU and Vulkan use (token_sample_semantics.h).
    const LongType resolvedTokenSampleRootSeed =
        resolveTokenSampleSeed(config != nullptr ? config->sampleConfig.seed : 0);
    const TokenSampleConfig sampledProbe = decode::scalarSampleConfig(
        config, resolvedTokenSampleRootSeed, 0, temperature, topK, topP, repPenalty, stopTokenIds);
    const bool sampledSpec = useSpeculative
        && tokenSampleScalarStrategy(sampledProbe) == TOKEN_SAMPLE_SAMPLE;
    REQUIRE_TRUE(!sampledSpec || sampledProbe.xtcProbability <= 0.0, 0,
                 "autoregressive_decode: sampled speculative decoding cannot apply XTC (xtcProbability=%f): XTC is a "
                 "randomized exclusion, not a distribution a window can be verified against. Disable XTC or "
                 "speculation.", sampledProbe.xtcProbability);
    SampledSpeculation sampledSpeculation;
    const bool stochasticDrafts = useMtp || useDraft;
    // Penalty history: every output id plus one window of drafts.
    const LongType sampledHistoryCapacity = generatedTokenIds->lengthOf() + specK + 1;
    // The loop step whose Philox root the drafts of the current proposal stage draw from.
    int sampledDraftStep = 0;
    // One stochastic draft: draws the token from the drafter's processed distribution (temperature / top-k / top-p of
    // the sampler), records that distribution for the verifier and stores the token in mtpDraftDevice[slot].
    auto sampledDraw = [&](NDArray* draftLogits, int slot) {
        const TokenSampleConfig stepConfig = decode::scalarSampleConfig(
            config, resolvedTokenSampleRootSeed, sampledDraftStep, temperature, topK, topP, repPenalty, stopTokenIds);
        const LongType drafterVocab = draftLogits->sizeAt(draftLogits->rankOf() - 1);
        sampledSpeculationEnsure(sampledSpeculation, drafterVocab, specK, stochasticDrafts,
                                 sampledHistoryCapacity, context);
        NDArray* slotView = (*mtpDraftDevice)(
            {static_cast<LongType>(slot), static_cast<LongType>(slot + 1)}, true);
        enqueueSampledDraft(sampledSpeculation, draftLogits, slot, stepConfig, stepConfig.seed, slotView, context);
        delete slotView;
    };
    // The sampled verification of one window, enqueued with no host wait: afterwards specArgmaxDevice[0, proposed]
    // holds the accepted drafts followed by the residual / bonus token (the committed sequence every downstream
    // consumer reads) and the accepted count is on its way to the host with the acceptance readback.
    auto sampledVerifyEnqueue = [&](NDArray* windowLogits, int proposed, int step, const LongType* hostDrafts) {
        const LongType targetVocab = windowLogits->sizeAt(2);
        sampledSpeculationEnsure(sampledSpeculation, targetVocab, specK, stochasticDrafts,
                                 sampledHistoryCapacity, context);
        NDArray* ids = sampledSpeculation.draftIds;
        if (stochasticDrafts) {
            // The drafter wrote its drafts on this stream: copy them next to the distributions they were drawn from.
            NDArray::prepareSpecialUse({ids}, {mtpDraftDevice});
            auto draftIdsErr = sd::memory::CudaMemoryPool::memcpyAsync(
                            ids->specialBuffer(), mtpDraftDevice->specialBuffer(), proposed * sizeof(LongType),
                            cudaMemcpyDeviceToDevice, *stream);
            REQUIRE_TRUE(draftIdsErr == cudaSuccess, 0,
                         "autoregressive_decode: sampled-verification draft copy failed at step %d: %s",
                         step, cudaGetErrorString(draftIdsErr));
            NDArray::registerSpecialUse({ids}, {mtpDraftDevice});
        } else {
            // hostDrafts is pageable stack memory: a pageable H2D copy stages the source before returning.
            NDArray::prepareSpecialUse({ids}, {});
            auto draftIdsErr = sd::memory::CudaMemoryPool::memcpyAsync(
                            ids->specialBuffer(), hostDrafts, proposed * sizeof(LongType),
                            cudaMemcpyHostToDevice, *stream);
            REQUIRE_TRUE(draftIdsErr == cudaSuccess, 0,
                         "autoregressive_decode: sampled-verification n-gram draft upload failed at step %d: %s",
                         step, cudaGetErrorString(draftIdsErr));
            NDArray::registerSpecialUse({ids}, {});
        }
        // The ids past the proposed drafts read -1: the verifier stops at the first one.
        NDArray::prepareSpecialUse({ids}, {ids});
        padDraftIdsKernel<<<scalarUpdateDims.x, scalarUpdateDims.y, scalarUpdateDims.z, *stream>>>(
            ids->specialBuffer(), static_cast<LongType>(proposed), static_cast<LongType>(specK));
        NDArray::registerSpecialUse({ids}, {ids});

        TokenSampleConfig windowConfig = decode::scalarSampleConfig(
            config, resolvedTokenSampleRootSeed, step, temperature, topK, topP, repPenalty, stopTokenIds);
        // The rows of this window sit after every token generated so far (a window step commits several).
        windowConfig.generatedTokenOffset = config->sampleConfig.generatedTokenOffset + tokensGenerated;
        // Nothing generated yet: the penalty history is the token the decode starts from, not the whole window row.
        NDArray* headToken = tokensGenerated == 0 ? (*inputIds)({0, 1, 0, 1}, true) : nullptr;
        enqueueSampledVerification(sampledSpeculation, windowLogits, proposed, generatedTokenIds, tokensGenerated,
                                   headToken != nullptr ? headToken : inputIds, windowConfig, windowConfig.seed,
                                   context);
        delete headToken;

        NDArray* verified = sampledSpeculation.outTokens;
        NDArray::prepareSpecialUse({specArgmaxDevice}, {verified, specArgmaxDevice});
        auto verifiedErr = sd::memory::CudaMemoryPool::memcpyAsync(
                        specArgmaxDevice->specialBuffer(), verified->specialBuffer(),
                        (proposed + 1) * sizeof(LongType), cudaMemcpyDeviceToDevice, *stream);
        REQUIRE_TRUE(verifiedErr == cudaSuccess, 0,
                     "autoregressive_decode: sampled-verification token publication failed at step %d: %s",
                     step, cudaGetErrorString(verifiedErr));
        NDArray::registerSpecialUse({specArgmaxDevice}, {verified, specArgmaxDevice});

        NDArray* acceptedSrc = sampledSpeculation.numAccepted;
        NDArray::prepareSpecialUse({}, {acceptedSrc});
        auto acceptedErr = sd::memory::CudaMemoryPool::memcpyAsync(
                        pinnedSampledAccepted != nullptr ? pinnedSampledAccepted : &stackSampledAccepted,
                        acceptedSrc->specialBuffer(), sizeof(LongType), cudaMemcpyDeviceToHost, *stream);
        REQUIRE_TRUE(acceptedErr == cudaSuccess, 0,
                     "autoregressive_decode: sampled-verification accepted-count readback failed at step %d: %s",
                     step, cudaGetErrorString(acceptedErr));
        NDArray::registerSpecialUse({}, {acceptedSrc});
    };

    auto executeMtpCuda = [&](LongType targetTokenPosition, int draftSlot, bool writeTargetRow) {
        // PREDICTOR ROW MAPPING (review-ruled convention, packet 2): the argument
        // is a TARGET input-token position P; the predictor consumes the pair
        // (x_(P+1), h_P) at predictor row r = P - 1, with predictor RoPE = r and
        // predictor KV slot = r. Callers keep target coordinates; this boundary
        // converts exactly once. Bounds: P >= 1 so r >= 0 (a negative row is a
        // caller bug, not a clamp candidate).
        REQUIRE_TRUE(targetTokenPosition >= 1, 0,
                     "autoregressive_decode: CUDA MTP target position %lld maps to "
                     "negative predictor row",
                     (long long)targetTokenPosition);
        const LongType predictorRow = targetTokenPosition - 1;

        // P02 adaptive-K: MTP RESOURCES vs MTP DRAFTING.
        // Maintenance forwards (K=0 scalar-only steps, draftSlot==0,
        // writeTargetRow==false) consume the freshly published carry/token to
        // keep the predictor KV hole-free; only DRAFT production is gated on
        // active speculation (targetWindowReady).
        REQUIRE_TRUE(config->mtpPlanHandle != nullptr && config->mtpExtInputContext != nullptr
                         && mtpDraftDevice != nullptr,
                     0, "autoregressive_decode: attempted CUDA MTP execution while disabled");
        REQUIRE_TRUE((useMtp || (draftSlot == 0 && !writeTargetRow))
                         && draftSlot >= 0 && draftSlot <= specK, 0,
                     "autoregressive_decode: CUDA MTP draft slot %d outside [0,%d]",
                     draftSlot, specK);

        const bool chainProbe = DSP_DIAG_ENABLED(KV_CACHE) && draftSlot < 33
            && config->mtpTargetHidden->lengthOf() > 0;
        if (chainProbe) {
            mtpChainSampleBytes[draftSlot] = std::min(sizeof(mtpChainCarryIn[draftSlot]),
                static_cast<size_t>(config->mtpTargetHidden->lengthOf()) * config->mtpTargetHidden->sizeOfT());
            sd::memory::CudaMemoryPool::memcpyAsync(mtpChainCarryIn[draftSlot],
                            config->mtpTargetHidden->specialBuffer(),
                            mtpChainSampleBytes[draftSlot], cudaMemcpyDeviceToHost, *stream);
            sd::memory::CudaMemoryPool::memcpyAsync(&mtpChainTok[draftSlot],
                            config->mtpInputIds->specialBuffer(),
                            sizeof(LongType), cudaMemcpyDeviceToHost, *stream);
            if (draftSlot + 1 > mtpChainSampled) mtpChainSampled = draftSlot + 1;
        }

        // SEAM_WATCH Observation A: queue predictor-boundary reads when armed.
        // draftSlot 0 arms; later slots overwrite the same pinned buffers (the
        // loop drains after the last proposal of the step, before reuse).
        // NOTE: these buffers belong to the decode-loop scope; the loop knows
        // seamWatchEnabled and drains at the acceptance sync. Queue only when
        // the loop armed us for this step.
        if (seamWatchEnabled && draftSlot == 0 && seamPinnedPredTok != nullptr
                && seamPredArmed) {
            sd::memory::CudaMemoryPool::memcpyAsync(seamPinnedPredTok, config->mtpInputIds->specialBuffer(),
                            sizeof(LongType), cudaMemcpyDeviceToHost, *stream);
            if (config->mtpPositionOffset != nullptr)
                sd::memory::CudaMemoryPool::memcpyAsync(seamPinnedPredRope, config->mtpPositionOffset->specialBuffer(),
                                sizeof(LongType), cudaMemcpyDeviceToHost, *stream);
            if (config->mtpCachePosition != nullptr)
                sd::memory::CudaMemoryPool::memcpyAsync(seamPinnedPredCache, config->mtpCachePosition->specialBuffer(),
                                sizeof(LongType), cudaMemcpyDeviceToHost, *stream);
            if (config->mtpCausalMask != nullptr && config->mtpCausalMask->rankOf() == 4) {
                // Sample 6 columns around predictorRow: [r-3, r-2, r-1, r, r+1, r+2]
                // (clamped), row 0 of the predictor mask.
                const LongType cols = config->mtpCausalMask->sizeAt(3);
                const LongType c0 = std::max<LongType>(0, predictorRow - 3);
                const int n = static_cast<int>(std::min<LongType>(6, cols - c0));
                seamPredMaskCol0 = c0;
                seamPredMaskCount = n;
                for (int c = 0; c < n; c++) {
                    sd::memory::CudaMemoryPool::memcpyAsync(seamPinnedPredMask + c,
                                    static_cast<const char*>(config->mtpCausalMask->specialBuffer())
                                        + static_cast<size_t>(c0 + c) * config->mtpCausalMask->sizeOfT(),
                                    config->mtpCausalMask->sizeOfT(), cudaMemcpyDeviceToHost, *stream);
                }
            }
        }

        // Capacity gate: the converted
        // row must fit the predictor mask and both KV buffers BEFORE any
        // predictor-cache indexing. CACHE LAYOUT CONTRACT: the MTP predictor
        // KV cache is BSHD [batch, maxSeqLen, heads, dim] (kv_scatter.h:148,
        // kvInPlaceWriteBSHD reads cacheMaxSeqLen = sizeAt(1)) - the SEQUENCE
        // dimension is dim 1, unambiguously. A rank-4 cache with the wrong
        // dimension order is a fixture/contract bug and fails loudly here.
        REQUIRE_TRUE(config->mtpKvBuffers[0] != nullptr && config->mtpKvBuffers[1] != nullptr,
                     0, "autoregressive_decode: CUDA MTP predictor KV buffers are unavailable");
        REQUIRE_TRUE(config->mtpKvBuffers[0]->rankOf() == 4 && config->mtpKvBuffers[1]->rankOf() == 4,
                     0, "autoregressive_decode: CUDA MTP predictor KV buffers must be rank 4 "
                        "[batch, maxSeqLen, heads, dim]");
        const LongType kvRows0 = config->mtpKvBuffers[0]->sizeAt(1);
        const LongType kvRows1 = config->mtpKvBuffers[1]->sizeAt(1);
        REQUIRE_TRUE(
            predictorRow < mtpMaskLen
                && predictorRow < kvRows0
                && predictorRow < kvRows1,
            0,
            "autoregressive_decode: CUDA MTP predictor row %lld (target position %lld) "
            "is outside cache/mask capacity (seq capacity %lld/%lld, mask %lld)",
            (long long)predictorRow, (long long)targetTokenPosition,
            (long long)kvRows0, (long long)kvRows1, (long long)mtpMaskLen);

        if (config->mtpCausalMaskExtIdx >= 0) {
            NDArray::prepareSpecialUse(
                {config->mtpPositionOffset, config->mtpCachePosition, config->mtpCausalMask}, {config->mtpCausalMask});
            // Predictor RoPE position AND KV write slot are BOTH predictorRow:
            // row r consumes x_(r+1) at rope=r, slot=r (packet 2). Fuse all three
            // 1-thread writes (positionOffset, cachePosition, causalMask[row]=0) into
            // a single launch per proposal/repair step.
            BUILD_SINGLE_SELECTOR(config->mtpCausalMask->dataType(), updateMtpStepInputsLauncher,
                                  (stream, config->mtpPositionOffset->specialBuffer(),
                                   config->mtpCachePosition->specialBuffer(),
                                   config->mtpCausalMask->specialBuffer(),
                                   predictorRow, mtpMaskLen),
                                  SD_FLOAT_TYPES);
            NDArray::registerSpecialUse(
                {config->mtpPositionOffset, config->mtpCachePosition, config->mtpCausalMask}, {config->mtpCausalMask});
        } else {
            NDArray::prepareSpecialUse({config->mtpPositionOffset, config->mtpCachePosition}, {});
            updateTwoPositionIdsKernel<<<scalarUpdateDims.x, scalarUpdateDims.y, scalarUpdateDims.z, *stream>>>(
                config->mtpPositionOffset->specialBuffer(), config->mtpCachePosition->specialBuffer(), predictorRow);
            NDArray::registerSpecialUse({config->mtpPositionOffset, config->mtpCachePosition}, {});
        }

        // KV self-row visibility probe: sample the predictor K row at THIS call's
        // predictor row BEFORE execution (must be zero/masked or stale prior draft) and
        // gate whether the plan's in-graph write actually lands where attention
        // will read it. Byte-identical between calls would mean the predictor plan
        // never writes its own KV row (degenerate self-attention -> uniform logits
        // -> 1-accept-per-run collapse signature).
        if (DSP_DIAG_ENABLED(KV_CACHE) && draftSlot == 0
                && config->mtpKvInputExtIndices != nullptr) {
            NDArray* kBuf = config->mtpKvBuffers[0];
            const LongType heads = kBuf->sizeAt(2);
            const LongType dim = kBuf->sizeAt(3);
            const LongType rowElems = heads * dim;
            if (predictorRow >= 0 && predictorRow < kBuf->sizeAt(1)) {
                std::vector<float> kSample(std::min<LongType>(8, rowElems));
                const void* rowPtr = static_cast<const char*>(kBuf->specialBuffer())
                                     + predictorRow * rowElems * kBuf->sizeOfT();
                // HALF/BF16 need conversion; sample raw bytes then expand via Nd4j-free path.
                std::vector<uint8_t> raw(kSample.size() * kBuf->sizeOfT());
                sd::memory::CudaMemoryPool::memcpyAsync(raw.data(), rowPtr, raw.size(),
                                cudaMemcpyDeviceToHost, *stream);
                // Host readback: raw[] is decoded and logged on the host next.
                plan->noteHostWait();
                sd::DebugHelper::syncForHostRead(stream, "autoregressive_decode: MTP KV self-row probe");
                float vals[8] = {};
                const int n = static_cast<int>(kSample.size());
                if (kBuf->dataType() == DataType::FLOAT32) {
                    std::memcpy(vals, raw.data(), n * 4);
                } else {
                    for (int i = 0; i < n; i++) {
                        unsigned h = raw[i * 2] | (raw[i * 2 + 1] << 8);
                        unsigned sign = (h >> 15) & 1u, exp = (h >> 10) & 0x1Fu, man = h & 0x3FFu;
                        float v = exp == 0 ? (man == 0 ? 0.0f : std::ldexp((float)man, -24))
                                  : exp == 0x1F ? std::numeric_limits<float>::quiet_NaN()
                                  : std::ldexp(1.0f + man / 1024.0f, (int)exp - 15);
                        vals[i] = sign ? -v : v;
                    }
                }
                DSP_DIAG(KV_CACHE,
                         "MTP_KV_SELFROW row=%lld targetPos=%lld dtype=%d before=[%.4f,%.4f,%.4f,%.4f]",
                         (long long)predictorRow, (long long)targetTokenPosition, (int)kBuf->dataType(),
                         vals[0], vals[1], vals[2], vals[3]);
            }
        }
        // Post-write visibility sample handle: re-reads the same row AFTER the plan
        // executes (drained right before the accept rule), closing the
        // write-visibility question: if before != after, the in-graph KV write
        // landed; if identical, the write never reaches the row attention reads.
        // NOTE: declared at decode-loop scope (see kvSelfRowAfterBuf below) so the
        // speculative accept block can drain it - executeMtpCuda may run several
        // times per step and only slot 0 arms the probe.
        if (DSP_DIAG_ENABLED(KV_CACHE) && draftSlot == 0
                && config->mtpKvInputExtIndices != nullptr) {
            NDArray* kBuf = config->mtpKvBuffers[0];
            if (predictorRow >= 0 && predictorRow < kBuf->sizeAt(1)) {
                kvSelfRowAfterPos = predictorRow;
                kvSelfRowAfterBuf = kBuf;
            }
        }

        // Save admission for this invocation: the counter remains 3 on later calls.
        const bool captureThisCall = captureMtpInputs && mtpSnapshotCall < 3;
        if (captureThisCall) {
            tensorDiagnostics.enqueueTensorSnapshot(++mtpSnapshotCall, predictorRow,
                reinterpret_cast<void*>(*stream),
                {"mtp_input_ids", "mtp_target_hidden_states", "mtp_position_offset",
                 "mtp_cache_position", "mtp_causal_mask", "mtp_past_key_values.0.key",
                 "mtp_past_key_values.0.value"},
                {config->mtpInputIds, config->mtpTargetHidden, config->mtpPositionOffset,
                 config->mtpCachePosition, config->mtpCausalMask, config->mtpKvBuffers[0],
                 config->mtpKvBuffers[1]});
        }

        if (writeTargetRow) {
            p0.predictorProposalForwards++;
        } else if (p0RepairActive) {
            p0.predictorRepairForwards++;
        } else {
            p0.predictorMaintenanceForwards++;
        }
        const auto mtpPhaseBefore = mtpPlan->getPlanPhase();
        const auto mtpSettledBefore = decode::SettledSteps::before(mtpPlan);
        mtpPlan->bindRandomGenerator(planRandomGenerator);
        Status mtpStatus = mtpPlan->executeSteadyState(
            mtpExtInputs, mtpNumExtInputs,
            mtpPlanOutputs, mtpNumOutputs,
            reinterpret_cast<void*>(const_cast<cudaStream_t*>(stream)));
        settledSteps.after(mtpPlan, mtpSettledBefore);
        const auto mtpPhaseAfter = mtpPlan->getPlanPhase();
        if (mtpPhaseBefore != mtpPhaseAfter) p0.planPhaseTransitions++;
        if (mtpPhaseAfter == graph::PlanPhase::REPLAYING) p0.planReplayForwards++;
        else p0.planWarmupForwards++;
        if (!writeTargetRow && p0RepairActive && config->mtpLogitsOutputIdx >= 0)
            p0.predictorRepairLmHeadForwards++;
        // Post-execution staging audit: the VARIABLE slots must have been D2D
        // refreshed from the live arrays above (performPreReplaySync step 3).
        // Snapshotting the plan's own staging buffers on the same callIndex as
        // phase 1 (live inputs) makes staging-vs-live divergence directly
        // visible in the .dspt artifact: staging != live at this point proves
        // the captured graph consumed stale bytes; staging == live while drafts
        // stay frozen localizes the defect to the captured graph itself.
        if (captureThisCall) {
            std::vector<std::string> stagingNames;
            std::vector<NDArray*> stagingArrays;
            const int stagingSlots[] = {
                config->mtpInputIdsExtIdx, config->mtpTargetHiddenExtIdx,
                config->mtpCausalMaskExtIdx, config->mtpPositionOffsetExtIdx,
                config->mtpCachePositionExtIdx,
                config->mtpKvInputExtIndices != nullptr ? config->mtpKvInputExtIndices[0] : -1,
                config->mtpKvInputExtIndices != nullptr ? config->mtpKvInputExtIndices[1] : -1};
            const char* const stagingLabels[] = {
                "staging/mtp_input_ids", "staging/mtp_target_hidden_states",
                "staging/mtp_causal_mask", "staging/mtp_position_offset",
                "staging/mtp_cache_position",
                "staging/mtp_past_key_values.0.key", "staging/mtp_past_key_values.0.value"};
            for (int s = 0; s < 7; s++) {
                NDArray* staging = (stagingSlots[s] >= 0 && stagingSlots[s] < mtpNumExtInputs)
                    ? mtpPlan->getStagingBufferArray(stagingSlots[s]) : nullptr;
                if (staging == nullptr) continue;
                stagingNames.emplace_back(stagingLabels[s]);
                stagingArrays.push_back(staging);
            }
            if (!stagingArrays.empty()) {
                tensorDiagnostics.enqueueTensorSnapshot(mtpSnapshotCall, predictorRow,
                    reinterpret_cast<void*>(*stream), stagingNames, stagingArrays);
            }
        }
        std::string mtpFailureDetail;
        if (mtpStatus != Status::OK) mtpFailureDetail = nestedPlanFailureDetail();
        REQUIRE_TRUE(mtpStatus == Status::OK, 0,
                     "%s [autoregressive_decode nested CUDA MTP plan targetPos=%lld predictorRow=%lld, status=%s (%d)]",
                     mtpFailureDetail.c_str(), (long long)targetTokenPosition, (long long)predictorRow,
                     graph::dsp::dspStatusName(mtpStatus), static_cast<int>(mtpStatus));
        REQUIRE_TRUE(config->mtpLogitsOutputIdx >= 0
                         && config->mtpLogitsOutputIdx < mtpNumOutputs
                         && mtpPlanOutputs[config->mtpLogitsOutputIdx] != nullptr,
                     0, "autoregressive_decode: CUDA MTP logits output is unavailable");
        REQUIRE_TRUE(config->mtpHiddenOutputIdx >= 0
                         && config->mtpHiddenOutputIdx < mtpNumOutputs
                         && mtpPlanOutputs[config->mtpHiddenOutputIdx] != nullptr,
                     0, "autoregressive_decode: CUDA MTP hidden output is unavailable");

        NDArray* mtpLogits = mtpPlanOutputs[config->mtpLogitsOutputIdx];
        NDArray* mtpHidden = mtpPlanOutputs[config->mtpHiddenOutputIdx];
        if (mtpQsaKeyCache != nullptr && config->mtpQsaKRawOutputIdx >= 0
            && config->mtpQsaKRawOutputIdx < mtpNumOutputs) {
            scatterMtpQsaKRaw(mtpPlanOutputs[config->mtpQsaKRawOutputIdx], predictorRow, 1);
            mtpCarryEvent.syncIfCrossStream(*stream);
        }
        if (captureThisCall) {
            tensorDiagnostics.enqueueTensorSnapshot(mtpSnapshotCall, predictorRow,
                reinterpret_cast<void*>(*stream),
                {"output/pre-argmax/mtp_logits", "output/pre-argmax/mtp_hidden"},
                {mtpLogits, mtpHidden});
            // Post-exec live-KV audit: after executeSteadyState returns, the current
            // row must be present in the live buffer (the in-plan in-place write) and
            // every prior row must be unchanged vs the pre-exec snapshot. A missing
            // current row or a moved prior row directly exposes the in-call
            // write-vs-refresh ordering defect.
            tensorDiagnostics.enqueueTensorSnapshot(mtpSnapshotCall, predictorRow,
                reinterpret_cast<void*>(*stream),
                {"postexec/mtp_past_key_values.0.key", "postexec/mtp_past_key_values.0.value",
                 "postexec/mtp_causal_mask", "postexec/mtp_cache_position",
                 "postexec/mtp_input_ids"},
                {config->mtpKvBuffers[0], config->mtpKvBuffers[1],
                 config->mtpCausalMask, config->mtpCachePosition, config->mtpInputIds});
        }
        REQUIRE_TRUE(mtpLogits->rankOf() >= 2 && mtpLogits->rankOf() <= 3, 0,
                     "autoregressive_decode: CUDA MTP logits rank %lld is invalid",
                     (long long)mtpLogits->rankOf());
        LongType mtpVocab = mtpLogits->sizeAt(mtpLogits->rankOf() - 1);
        void* draftPtr = static_cast<char*>(mtpDraftDevice->specialBuffer())
                         + static_cast<size_t>(draftSlot) * sizeof(LongType);
        // Writes ONE slot (draftSlot) of [specK + 1]: the other slots are read, so read AND write.
        if (sampledSpec && writeTargetRow) {
            // Sampled decode: the draft is DRAWN from the predictor's processed distribution (which the verifier
            // divides by), not its argmax. Repair / maintenance forwards (no target row) keep the argmax.
            sampledDraw(mtpLogits, draftSlot);
        } else {
            NDArray::prepareSpecialUse({mtpDraftDevice}, {mtpLogits, mtpDraftDevice});
            BUILD_SINGLE_SELECTOR(mtpLogits->dataType(), argmaxLauncher,
                                  (stream, mtpLogits->specialBuffer(), draftPtr, mtpVocab, context),
                                  SD_FLOAT_TYPES);
            NDArray::registerSpecialUse({mtpDraftDevice}, {mtpLogits, mtpDraftDevice});
        }
        if (DSP_DIAG_ENABLED(KV_CACHE)) {
            // MTP_ARGMAX_IMMEDIATE: D2H the argmax + first logits value RIGHT AFTER the
            // argmax kernel, before the target verification pass (or any other plan) has
            // a chance to touch mtpDraftDevice or the logits output staging. Compare with
            // the draft later consumed by MTP_POS_STATS: equal => logits were fresh and
            // the draft is genuinely the predictor's answer (input/weight issue);
            // different => the draft was CLOBBERED between argmax and consumption
            // (aliasing/clobbering defect on the output path).
            {
                LongType immDraft[1] = {};
                uint32_t immLogit[1] = {};
                sd::memory::CudaMemoryPool::memcpyAsync(immDraft, draftPtr, sizeof(LongType),
                                cudaMemcpyDeviceToHost, *stream);
                sd::memory::CudaMemoryPool::memcpyAsync(immLogit, mtpLogits->specialBuffer(),
                                std::min<size_t>(sizeof(uint32_t),
                                                 static_cast<size_t>(mtpLogits->sizeOfT())),
                                cudaMemcpyDeviceToHost, *stream);
                // DRAFT-QUALITY DISCRIMINATOR (endgame goal: >=50% acceptance):
                // true global top-5 draft tokens + their raw logits, and the
                // argmax rank. Interpretation: target top-1 absent from draft
                // top-100 => conditioning broken (carry row / KV position /
                // input token wiring on the native 27B path);
                // present-but-lower-ranked => calibration/quantization
                // interaction. The ranking must span the ENTIRE vocabulary:
                // a winner above ID 128 never shows up in a bounded first-128
                // probe, so the whole logits row is copied D2H once and the
                // host pass ranks every element with dtype-correct indexing.
                // The argmax over the FULL vocab is still the kernel's job.
                // D2H BUDGET: the row is copied element-granularly in D2H
                // transactions of at most 4MB. Real vocab rows (~150k => 300KB
                // BF16/FP16, 600KB FP32) fit a single transaction; a row above
                // the 4MB single-copy budget is chunked instead of skipped, so
                // the top-5 stays diagnostic-only with bounded transfers.
                LongType immVocab = mtpVocab;
                LongType immTop5[5] = {};
                const DataType immDtype = mtpLogits->dataType();
                const size_t immElemSize = mtpLogits->sizeOfT();
                const char* immDtypeName =
                    immDtype == DataType::BFLOAT16 ? "BF16"
                    : immDtype == DataType::HALF   ? "FP16"
                    : immDtype == DataType::FLOAT32 ? "FP32"
                    : immDtype == DataType::DOUBLE  ? "FP64"
                                                    : "OTHER";
                const size_t immRowBytes =
                    static_cast<size_t>(immVocab) * immElemSize;
                constexpr size_t immMaxRowBytes = 4u * 1024u * 1024u; // 4MB cap
                // Full-row copy budget: issue the element-granular D2H in
                // transactions bounded by 4MB, then keep the probe's single
                // stream sync - every host read below (top-5 path and
                // fallback) observes completed data.
                std::vector<uint8_t> immRaw;
                const bool fullRowReady =
                    immVocab > 0 && immElemSize > 0;
                const size_t immChunkElems =
                    fullRowReady ? std::max<size_t>(1, immMaxRowBytes / immElemSize)
                                 : 1;
                if (fullRowReady) {
                    // One element-granular D2H of the full logits row.
                    // Byte layout: element i lives at offset i*elemSize, exactly
                    // the linear layout argmaxKernel scores (logits[i]).
                    immRaw.resize(immRowBytes);
                    for (LongType chunkStart = 0; chunkStart < immVocab;
                         chunkStart += static_cast<LongType>(immChunkElems)) {
                        const LongType chunkLen =
                            std::min<LongType>(static_cast<LongType>(immChunkElems),
                                               immVocab - chunkStart);
                        sd::memory::CudaMemoryPool::memcpyAsync(
                            immRaw.data()
                                + static_cast<size_t>(chunkStart) * immElemSize,
                            static_cast<const char*>(mtpLogits->specialBuffer())
                                + static_cast<size_t>(chunkStart) * immElemSize,
                            static_cast<size_t>(chunkLen) * immElemSize,
                            cudaMemcpyDeviceToHost, *stream);
                    }
                }
                // Host readback: immDraft/immLogit/immRaw are decoded and ranked on the host
                // next. syncForHostRead throws with the CUDA cause on a stream error, so a
                // reported err is always cudaSuccess here.
                plan->noteHostWait();
                sd::DebugHelper::syncForHostRead(stream, "autoregressive_decode: MTP draft top-5 probe");
                const cudaError_t immErr = cudaSuccess;
                if (fullRowReady) {
                    // Decode one raw element by dtype into float. Bit-level
                    // decode keeps the reported scores the raw device bits
                    // (BF16/FP16/FP32 exact); DOUBLE is narrowed to the
                    // shared float score field, tagged dtype=FP64.
                    auto decodeRaw = [&](const uint8_t* elem) -> float {
                        if (immDtype == DataType::BFLOAT16) {
                            // 2B element: widen to FP32 by shifting into the
                            // high 16 bits (exact, subnormals included).
                            uint16_t v = 0;
                            std::memcpy(&v, elem, sizeof(v));
                            uint32_t f = static_cast<uint32_t>(v) << 16;
                            float out;
                            std::memcpy(&out, &f, sizeof(out));
                            return out;
                        }
                        if (immDtype == DataType::HALF) {
                            // 2B element: FP16 -> FP32 by bit fields, matching
                            // the decode used by the other probes in this file
                            // (MTP_TARGET_CARRY_CONTENT). Subnormals (exp==0,
                            // man!=0) decode to their true value man*2^-24 via
                            // ldexp instead of collapsing to zero; Inf/NaN are
                            // preserved explicitly.
                            uint16_t v = 0;
                            std::memcpy(&v, elem, sizeof(v));
                            uint32_t sign = (v & 0x8000u) >> 15;
                            uint32_t exp = (v & 0x7C00u) >> 10;
                            uint32_t man = v & 0x03FFu;
                            float mag;
                            if (exp == 0) {
                                mag = man == 0
                                          ? 0.0f
                                          : std::ldexp(static_cast<float>(man), -24);
                            } else if (exp == 0x1F) {
                                mag = man == 0
                                          ? std::numeric_limits<float>::infinity()
                                          : std::numeric_limits<float>::quiet_NaN();
                            } else {
                                mag = std::ldexp(
                                    1.0f + static_cast<float>(man) / 1024.0f,
                                    static_cast<int>(exp) - 15);
                            }
                            return sign != 0u ? -mag : mag;
                        }
                        if (immDtype == DataType::FLOAT32) {
                            float out;
                            std::memcpy(&out, elem, sizeof(out));
                            return out;
                        }
                        if (immDtype == DataType::DOUBLE) {
                            // DOUBLE scores are reported narrowed to the
                            // shared float score field; the dtype=FP64 tag on
                            // the event identifies the source precision.
                            double wide;
                            std::memcpy(&wide, elem, sizeof(wide));
                            return static_cast<float>(wide);
                        }
                        // Non-float row: report the integer value directly.
                        // Selector list is SD_FLOAT_TYPES, so this is only a
                        // defensive branch for unexpected metadata.
                        LongType iv = 0;
                        std::memcpy(&iv, elem,
                                    std::min<size_t>(sizeof(iv), immElemSize));
                        return static_cast<float>(iv);
                    };
                    // scoredCount = min(5, vocab): never index more scored
                    // entries than the vocabulary contains.
                    const size_t scoredCount =
                        static_cast<size_t>(std::min<LongType>(5, immVocab));
                    std::vector<std::pair<float, LongType>> scored;
                    scored.reserve(static_cast<size_t>(immVocab));
                    for (LongType t = 0; t < immVocab; t++) {
                        scored.emplace_back(
                            decodeRaw(immRaw.data() +
                                      static_cast<size_t>(t) * immElemSize),
                            t);
                    }
                    std::partial_sort(scored.begin(), scored.begin() + scoredCount,
                                      scored.end(),
                                      [](const auto& a, const auto& b) {
                                          return a.first > b.first;
                                      });
                    for (size_t r = 0; r < scoredCount; r++) {
                        immTop5[r] = scored[r].second;
                    }
                    // Report all five format slots; when vocab < 5 the slots
                    // beyond scoredCount stay at their zero-initialized
                    // sentinel "0:0.0000" and are not backed by scored data.
                    DSP_DIAG(KV_CACHE,
                             "MTP_DRAFT_TOP5 pos=%lld slot=%d draft=%lld "
                             "dtype=%s vocab=%lld "
                             "top5=[%lld:%.4f %lld:%.4f %lld:%.4f %lld:%.4f %lld:%.4f] "
                             "err=%d",
                             (long long)targetTokenPosition, draftSlot, (long long)immDraft[0],
                             immDtypeName, (long long)immVocab,
                             (long long)immTop5[0],
                             scoredCount > 0 ? scored[0].first : 0.0f,
                             (long long)immTop5[1],
                             scoredCount > 1 ? scored[1].first : 0.0f,
                             (long long)immTop5[2],
                             scoredCount > 2 ? scored[2].first : 0.0f,
                             (long long)immTop5[3],
                             scoredCount > 3 ? scored[3].first : 0.0f,
                             (long long)immTop5[4],
                             scoredCount > 4 ? scored[4].first : 0.0f,
                             static_cast<int>(immErr));
                } else {
                    DSP_DIAG(KV_CACHE,
                             "MTP_ARGMAX_IMMEDIATE targetPos=%lld slot=%d draft=%lld "
                             "logit0_raw=0x%08x err=%d",
                             (long long)targetTokenPosition, draftSlot, (long long)immDraft[0],
                             static_cast<unsigned>(immLogit[0]),
                             static_cast<int>(immErr));
                }
            }
        }
        if (captureThisCall) {
            // Borrow just the selected INT64 element, not the unwritten draft slots.
            // Metadata dies here; the arena owns the asynchronous host destination.
            REQUIRE_TRUE(config->mtpCachePosition->rankOf() == 0
                             && config->mtpCachePosition->dataType() == mtpDraftDevice->dataType(),
                         0, "DSP tensor snapshot requires the existing INT64 scalar shape");
            // Reuse already-resident scalar shape metadata: no shape upload/allocation
            // between argmax and its snapshot. This constructor borrows the buffer.
            NDArray selected(mtpDraftDevice->dataBuffer(), config->mtpCachePosition->shapeInfo(),
                             mtpDraftDevice->getContext(), mtpDraftDevice->offset() + draftSlot);
            tensorDiagnostics.enqueueTensorSnapshot(mtpSnapshotCall, predictorRow,
                reinterpret_cast<void*>(*stream), {"output/post-argmax/draft_id"}, {&selected});
        }

        // -- Hidden carry: unconditional self-carry + stream ordering --------
        // Upstream Qwen3.5 MTP: EVERY predictor call's output hidden feeds the
        // NEXT chained call as the hnorm input. The epilogue's
        // setMtpTargetCarryCuda overrides this for the NEXT step's slot 0,
        // installing the target trunk hidden at the newly committed position.
        // The write must be UNCONDITIONAL: both pre- and post-368a274c60 27B
        // captures prove slot 1 must chain slot 0's self-hidden. With this
        // gated to draftSlot > 0, call2's carry input was byte-identical to
        // call1's INPUT (0/5120 elements differ, norm 148.4919) instead of
        // call1's OUTPUT — the slot0->slot1 chain was broken and every
        // slot>=1 draft consumed a mismatched (token, hidden) pair. Capture
        // replay (TestQwenMtpPredictorLifecycle, 27B artifacts) agrees: fresh
        // and compiled graphs are bit-exact with each other at every call but
        // diverge from production's captured native outputs at exactly the
        // chained calls 2..K.
        //
        // STREAM ORDERING: the carry write is issued on the caller's
        // stream, but the predictor plan's graph launch may execute on a
        // different thread-local DSP stream (tl_dspExecutionStream). Instead
        // of a host-blocking cudaStreamSynchronize, record an event on the
        // caller's stream AFTER both carry writes and make the DSP execution
        // stream wait on it - device-side cross-stream ordering with no host
        // wait. The event is created per call (small, pool-backed) and
        // destroyed after the wait is enqueued; enqueue order still
        // guarantees the copy precedes any later graph launch.
        {
            REQUIRE_TRUE(mtpHidden->lengthOf() == config->mtpTargetHidden->lengthOf()
                             && mtpHidden->dataType() == config->mtpTargetHidden->dataType(),
                         0, "autoregressive_decode: CUDA MTP hidden carry shape/type mismatch");
            if (writeTargetRow) {
                REQUIRE_TRUE(config->planOwnsKvScatter
                                 && inputIds->dataType() == DataType::INT64
                                 && inputIds->lengthOf() > draftSlot + 1,
                             0, "autoregressive_decode: target input cannot receive CUDA MTP draft %d",
                             draftSlot);
            }
            static thread_local std::vector<NDArray*> draftCarryWrites;
            static thread_local std::vector<NDArray*> draftCarryReads;
            draftCarryWrites.clear();
            draftCarryReads.clear();
            draftCarryWrites.push_back(config->mtpTargetHidden);
            draftCarryWrites.push_back(config->mtpInputIds);
            draftCarryReads.push_back(mtpHidden);
            draftCarryReads.push_back(mtpDraftDevice);
            if (writeTargetRow) {
                draftCarryWrites.push_back(inputIds);
                draftCarryReads.push_back(inputIds);
            }
            NDArray::prepareSpecialUse(draftCarryWrites, draftCarryReads);
            void* targetTokenPtr = writeTargetRow
                ? static_cast<void*>(static_cast<LongType*>(inputIds->specialBuffer()) + draftSlot + 1)
                : nullptr;
            mtpDraftCarryAndWireLauncher(
                stream,
                config->mtpTargetHidden->specialBuffer(),
                mtpHidden->specialBuffer(),
                static_cast<size_t>(mtpHidden->lengthOf()) * mtpHidden->sizeOfT(),
                config->mtpInputIds->specialBuffer(),
                draftPtr,
                targetTokenPtr);
            NDArray::registerSpecialUse(draftCarryWrites, draftCarryReads);
        }

        if (chainProbe) {
            sd::memory::CudaMemoryPool::memcpyAsync(mtpChainHidOut[draftSlot], mtpHidden->specialBuffer(),
                            mtpChainSampleBytes[draftSlot], cudaMemcpyDeviceToHost, *stream);
        }

        // P01: single device-side barrier for carry + target-row writes, only when the
        // DSP execution stream actually differs from *stream (reusing one event).
        mtpCarryEvent.syncIfCrossStream(*stream);
        DSP_DIAG(KV_CACHE,
                 "MTP_CALL row=%lld targetPos=%lld slot=%d - predictor invoked (chained input token; "
                 "carry = previous call self-hidden, epilogue overrides for next step's slot 0)",
                 (long long)predictorRow, (long long)targetTokenPosition, draftSlot);
    };

    // Draft model: one scalar forward of the draft decoder at TARGET position `position`, consuming the INT64 token at
    // tokenArray[tokenIndex] (a committed token, the head token or the previous draft), enqueued on the decode stream
    // with no host wait. draftSlot >= 0 additionally turns the logits into draft token `draftSlot` of this step (the
    // argmax, or a draw from the processed distribution under sampled decode) in mtpDraftDevice[draftSlot] and, when
    // writeTargetRow, into row draftSlot + 1 of the target's input ids. The plan writes the KV row of `position`
    // in-graph (cache_position). Every position / mask input is rewritten from scratch, so rows an earlier rejected
    // window left behind can never be attended.
    auto executeDraftCuda = [&](NDArray* tokenArray, LongType tokenIndex, LongType position, int draftSlot,
                                bool writeTargetRow) {
        REQUIRE_TRUE(draftPlan != nullptr && draftSlot >= -1 && draftSlot < specK && mtpDraftDevice != nullptr, 0,
                     "autoregressive_decode: attempted CUDA draft-model execution while it is disabled or with draft "
                     "slot %d outside [-1,%d)", draftSlot, specK);
        REQUIRE_TRUE(position >= 0 && position < draftCapacity, 0,
                     "autoregressive_decode: draft-model position %lld is outside its cache/mask capacity %lld",
                     (long long)position, (long long)draftCapacity);
        REQUIRE_TRUE(tokenArray != nullptr && tokenArray->dataType() == DataType::INT64 && tokenIndex >= 0
                         && tokenIndex < tokenArray->lengthOf(), 0,
                     "autoregressive_decode: the draft-model input token source is not an INT64 array holding "
                     "element %lld", (long long)tokenIndex);
        std::vector<NDArray*> draftWritten{draftInputIds};
        for (NDArray* written : {draftPosIds, draftPositionOffset, draftCachePosition, draftCausalMask,
                                 draftAttentionMask, draftAttnMaskReformat}) {
            if (written != nullptr) draftWritten.push_back(written);
        }
        NDArray::prepareSpecialUse(draftWritten, {tokenArray});
        auto draftTokenErr = sd::memory::CudaMemoryPool::memcpyAsync(
                        draftInputIds->specialBuffer(),
                        static_cast<const char*>(tokenArray->specialBuffer()) + tokenIndex * sizeof(LongType),
                        sizeof(LongType), cudaMemcpyDeviceToDevice, *stream);
        REQUIRE_TRUE(draftTokenErr == cudaSuccess, 0,
                     "autoregressive_decode: draft-model input token copy failed at position %lld: %s",
                     (long long)position, cudaGetErrorString(draftTokenErr));
        for (NDArray* scalar : {draftPosIds, draftPositionOffset, draftCachePosition}) {
            if (scalar == nullptr) continue;
            updatePositionIdsKernel<<<scalarUpdateDims.x, scalarUpdateDims.y, scalarUpdateDims.z, *stream>>>(
                scalar->specialBuffer(), position);
        }
        for (NDArray* additive : {draftCausalMask, draftAttnMaskReformat}) {
            if (additive == nullptr) continue;
            BUILD_SINGLE_SELECTOR(additive->dataType(), refillWindowCausalMaskLauncher,
                                  (stream, additive->specialBuffer(), 1, additive->sizeAt(-1), position),
                                  SD_FLOAT_TYPES);
        }
        if (draftAttentionMask != nullptr) {
            BUILD_SINGLE_SELECTOR(draftAttentionMask->dataType(), setAttentionPrefixLauncher,
                                  (stream, draftAttentionMask->specialBuffer(), position + 1,
                                   draftAttentionMask->sizeAt(-1)),
                                  SD_COMMON_TYPES);
        }
        NDArray::registerSpecialUse(draftWritten, {tokenArray});
        // The plan's graph launch may execute on a different thread-local DSP stream: make it wait on every input
        // write above with a device-side event (no host wait), as the predictor does for its carry writes.
        mtpCarryEvent.syncIfCrossStream(*stream);

        const auto draftSettledBefore = decode::SettledSteps::before(draftPlan);
        draftPlan->bindRandomGenerator(planRandomGenerator);
        Status draftStatus = draftPlan->executeSteadyState(
            draftExtInputsVec.data(), config->draftNumPlanExternalInputs,
            draftPlanOutputsVec.data(), config->draftNumPlanOutputs,
            reinterpret_cast<void*>(const_cast<cudaStream_t*>(stream)));
        settledSteps.after(draftPlan, draftSettledBefore);
        std::string draftFailureDetail;
        if (draftStatus != Status::OK) draftFailureDetail = nestedPlanFailureDetail();
        REQUIRE_TRUE(draftStatus == Status::OK, 0,
                     "%s [autoregressive_decode nested CUDA draft-model plan position=%lld, status=%s (%d)]",
                     draftFailureDetail.c_str(), (long long)position,
                     graph::dsp::dspStatusName(draftStatus), static_cast<int>(draftStatus));
        NDArray* draftLogits = draftPlanOutputsVec[config->draftLogitsOutputIdx];
        REQUIRE_TRUE(draftLogits != nullptr && draftLogits->rankOf() >= 2 && draftLogits->rankOf() <= 3
                         && draftLogits->lengthOf() == draftLogits->sizeAt(draftLogits->rankOf() - 1), 0,
                     "autoregressive_decode: the draft-model logits output is unavailable or not one row of rank 2-3");
        draftVocab = draftLogits->sizeAt(draftLogits->rankOf() - 1);
        if (draftSlot < 0) return;

        void* draftSlotPtr = static_cast<char*>(mtpDraftDevice->specialBuffer())
                             + static_cast<size_t>(draftSlot) * sizeof(LongType);
        if (sampledSpec) {
            sampledDraw(draftLogits, draftSlot);
        } else {
            // Writes ONE slot of [specK + 1]: the other slots are read, so read AND write.
            NDArray::prepareSpecialUse({mtpDraftDevice}, {draftLogits, mtpDraftDevice});
            BUILD_SINGLE_SELECTOR(draftLogits->dataType(), argmaxLauncher,
                                  (stream, draftLogits->specialBuffer(), draftSlotPtr, draftVocab, context),
                                  SD_FLOAT_TYPES);
            NDArray::registerSpecialUse({mtpDraftDevice}, {draftLogits, mtpDraftDevice});
        }
        if (writeTargetRow) {
            REQUIRE_TRUE(config->planOwnsKvScatter
                             && inputIds->dataType() == DataType::INT64
                             && inputIds->lengthOf() > draftSlot + 1,
                         0, "autoregressive_decode: target input cannot receive CUDA draft-model draft %d",
                         draftSlot);
            void* targetTokenPtr = static_cast<LongType*>(inputIds->specialBuffer()) + draftSlot + 1;
            NDArray::prepareSpecialUse({inputIds}, {mtpDraftDevice});
            auto draftRowErr = sd::memory::CudaMemoryPool::memcpyAsync(targetTokenPtr, draftSlotPtr,
                            sizeof(LongType), cudaMemcpyDeviceToDevice, *stream);
            REQUIRE_TRUE(draftRowErr == cudaSuccess, 0,
                         "autoregressive_decode: CUDA draft-model draft %d target-row copy failed: %s",
                         draftSlot, cudaGetErrorString(draftRowErr));
            NDArray::registerSpecialUse({inputIds}, {mtpDraftDevice});
        }
    };

    auto setMtpTargetCarryCuda = [&](NDArray* targetHiddenRows, int row) {
        // P02 adaptive-K: MTP RESOURCES vs MTP DRAFTING.
        // useMtp (targetWindowReady && mtp configured) describes drafting only;
        // carry maintenance must stay valid for scalar-only steps while the
        // MTP metadata exists, so re-enabling speculation cannot resume from
        // a stale carry.
        REQUIRE_TRUE(config->mtpPlanHandle != nullptr && config->mtpExtInputContext != nullptr
                         && targetHiddenRows != nullptr
                         && targetHiddenRows->rankOf() == 3,
                     0, "autoregressive_decode: target hidden output must be rank 3 for CUDA MTP");
        REQUIRE_TRUE(row >= 0 && row < targetHiddenRows->sizeAt(1)
                         && targetHiddenRows->strideAt(2) == 1
                         && config->mtpTargetHidden->lengthOf() == targetHiddenRows->sizeAt(2)
                         && config->mtpTargetHidden->dataType() == targetHiddenRows->dataType(),
                     0, "autoregressive_decode: CUDA MTP target carry row/shape/type mismatch");
        DSP_DIAG(KV_CACHE,
                 "MTP_TARGET_CARRY shape=[%lld,%lld,%lld] row=%d pos=%p - installing "
                 "target trunk hidden into predictor carry",
                 (long long)targetHiddenRows->sizeAt(0),
                 (long long)targetHiddenRows->sizeAt(1),
                 (long long)targetHiddenRows->sizeAt(2),
                 row, DSP_BUF(targetHiddenRows));
        // Dump the first 8 floats of the carry source row for diagnostics:
        // compares step-to-step carry content stability. If the same context
        // position produces different carry bytes across steps, the target's
        // verification output hidden is corrupted or misindexed.
        // GATED: the copies + sync + formatting below must not execute
        // when KV_CACHE diagnostics are off - disabled diagnostics must not
        // enqueue work.
        if (DSP_DIAG_ENABLED(KV_CACHE)) {
            // Read as uint16 to handle both BF16 (2 bytes) and FP32 (4 bytes)
            // correctly: dump raw bytes and interpret by the array's actual dtype.
            const size_t elemSize = targetHiddenRows->sizeOfT();
            const size_t dumpElems = std::min<size_t>(8, targetHiddenRows->sizeAt(2));
            std::vector<uint8_t> carryDump(dumpElems * elemSize);
            const void* dumpSrc = static_cast<const char*>(targetHiddenRows->specialBuffer())
                                  + static_cast<size_t>(row)
                                        * targetHiddenRows->strideAt(1)
                                        * targetHiddenRows->sizeOfT();
            sd::memory::CudaMemoryPool::memcpyAsync(carryDump.data(), dumpSrc, carryDump.size(),
                            cudaMemcpyDeviceToHost, *stream);
            // Host readback: carryDump is formatted on the host next.
            plan->noteHostWait();
            sd::DebugHelper::syncForHostRead(stream, "autoregressive_decode: MTP target carry content probe");
            if (targetHiddenRows->dataType() == DataType::BFLOAT16) {
                auto* vals = reinterpret_cast<uint16_t*>(carryDump.data());
                DSP_DIAG(KV_CACHE,
                         "MTP_TARGET_CARRY_CONTENT row=%d dtype=BF16 first8_hex=[%04x %04x %04x %04x %04x %04x %04x %04x] "
                         "first8_as_u16=[%u %u %u %u %u %u %u %u]",
                         row,
                         vals[0], vals[1], vals[2], vals[3],
                         vals[4], vals[5], vals[6], vals[7],
                         vals[0], vals[1], vals[2], vals[3],
                         vals[4], vals[5], vals[6], vals[7]);
            } else {
                auto* vals = reinterpret_cast<float*>(carryDump.data());
                DSP_DIAG(KV_CACHE,
                         "MTP_TARGET_CARRY_CONTENT row=%d dtype=FP32 first8=[%.6f, %.6f, %.6f, %.6f, "
                         "%.6f, %.6f, %.6f, %.6f]",
                         row, vals[0], vals[1], vals[2], vals[3],
                         vals[4], vals[5], vals[6], vals[7]);
            }
        }
        // Dump a per-row magnitude scan across ALL window rows: if the W-wide
        // verification forward wrote every row, every row's RMS must be ~O(1e-2..1)
        // and CONSISTENT between rows. Rows near zero while logits stay correct
        // means the logits path and the carry source disagree about the buffer.
        // GATED: W per-row D2H copies + W syncs + host RMS loops must not
        // execute when diagnostics are off.
        if (DSP_DIAG_ENABLED(KV_CACHE)) {
            const int W = static_cast<int>(targetHiddenRows->sizeAt(1));
            const int H = static_cast<int>(targetHiddenRows->sizeAt(2));
            std::vector<float> rowRms(W);
            std::vector<uint8_t> scratch(static_cast<size_t>(H) * targetHiddenRows->sizeOfT());
            std::vector<double> sq(H);
            for (int r = 0; r < W; r++) {
                const void* rowSrc = static_cast<const char*>(targetHiddenRows->specialBuffer())
                                     + static_cast<size_t>(r) * targetHiddenRows->strideAt(1)
                                       * targetHiddenRows->sizeOfT();
                sd::memory::CudaMemoryPool::memcpyAsync(scratch.data(), rowSrc, scratch.size(),
                                cudaMemcpyDeviceToHost, *stream);
                // Host readback: scratch row is reduced to RMS on the host next.
                plan->noteHostWait();
                sd::DebugHelper::syncForHostRead(stream, "autoregressive_decode: MTP target row RMS probe");
                if (targetHiddenRows->dataType() == DataType::BFLOAT16) {
                    auto* h = reinterpret_cast<uint16_t*>(scratch.data());
                    for (int i = 0; i < H; i++) {
                        unsigned sign = (h[i] >> 15) & 1u;
                        unsigned exp  = (h[i] >> 7) & 0xFFu;
                        unsigned man  = h[i] & 0x7Fu;
                        float v;
                        if (exp == 0) v = (man == 0) ? 0.0f
                                : std::ldexp(static_cast<float>(man), -7-126);
                        else if (exp == 0xFF) v = std::numeric_limits<float>::quiet_NaN();
                        else v = std::ldexp(1.0f + static_cast<float>(man) / 128.0f,
                                            static_cast<int>(exp) - 127);
                        sq[i] = static_cast<double>(sign ? -v : v) * (sign ? -v : v);
                    }
                } else if (targetHiddenRows->dataType() == DataType::HALF) {
                    auto* h = reinterpret_cast<uint16_t*>(scratch.data());
                    for (int i = 0; i < H; i++) {
                        // IEEE 754 binary16 -> float: 1 sign, 5 exp (bias 15), 10 mantissa.
                        unsigned sign = (h[i] >> 15) & 1u;
                        unsigned exp  = (h[i] >> 10) & 0x1Fu;
                        unsigned man  = h[i] & 0x3FFu;
                        float v;
                        if (exp == 0) v = (man == 0) ? 0.0f
                                : std::ldexp(static_cast<float>(man), -10-14);
                        else if (exp == 0x1F) v = (man == 0)
                                ? std::numeric_limits<float>::infinity()
                                : std::numeric_limits<float>::quiet_NaN();
                        else v = std::ldexp(1.0f + static_cast<float>(man) / 1024.0f,
                                            static_cast<int>(exp) - 15);
                        sq[i] = static_cast<double>(sign ? -v : v) * (sign ? -v : v);
                    }
                } else {
                    auto* f = reinterpret_cast<float*>(scratch.data());
                    for (int i = 0; i < H; i++) {
                        sq[i] = static_cast<double>(f[i]) * f[i];
                    }
                }
                double acc = 0.0;
                for (int i = 0; i < H; i++) acc += sq[i];
                rowRms[r] = static_cast<float>(std::sqrt(acc / std::max(1, H)));
            }
            char rmsBuf[128];
            {
                int off = 0;
                for (int r = 0; r < W; r++) {
                    off += snprintf(rmsBuf + off, sizeof(rmsBuf) - off, "%s%.4g",
                                    r ? "," : "", static_cast<double>(rowRms[r]));
                }
            }
            DSP_DIAG(KV_CACHE,
                     "MTP_TARGET_CARRY_RMS rows=%d rms=[%s] installRow=%d",
                     W, rmsBuf, row);
        }
        size_t rowBytes = static_cast<size_t>(targetHiddenRows->sizeAt(2))
                          * targetHiddenRows->sizeOfT();
        const void* source = static_cast<const char*>(targetHiddenRows->specialBuffer())
                             + static_cast<size_t>(row)
                                   * targetHiddenRows->strideAt(1)
                                   * targetHiddenRows->sizeOfT();
        writeMtpCarry(config->mtpTargetHidden, config->mtpTargetHiddenExtIdx,
                      source, rowBytes);
    };

    auto setMtpNextInputCuda = [&](NDArray* tokenSource,
                                   LongType tokenIndex,
                                   LongType nextTargetPosition) {
        // PREDICTOR ROW MAPPING (packet 2, same convention as executeMtpCuda):
        // nextTargetPosition P denotes the TARGET position of the NEXT predictor
        // call's input token; that call consumes it at predictor row r = P - 1
        // (rope = r, slot = r). The token stored here is x_(P+1) - the input the
        // row r = P - 1 consumes - so the retained pending pair describes rope
        // P-1, next write slot P-1. Bounds: P >= 1 (negative row = caller bug).
        REQUIRE_TRUE(nextTargetPosition >= 1, 0,
                     "autoregressive_decode: CUDA MTP pending target position %lld maps "
                     "to negative predictor row",
                     (long long)nextTargetPosition);
        const LongType nextPredictorRow = nextTargetPosition - 1;
        // P02 adaptive-K: same resources-vs-drafting split
        // as setMtpTargetCarryCuda - pending-input maintenance stays valid for
        // scalar-only steps while MTP metadata exists.
        REQUIRE_TRUE(config->mtpPlanHandle != nullptr && config->mtpExtInputContext != nullptr
                         && tokenSource != nullptr
                         && tokenSource->dataType() == DataType::INT64
                         && tokenIndex >= 0 && tokenIndex < tokenSource->lengthOf(),
                     0, "autoregressive_decode: invalid CUDA MTP next-token source");
        const void* tokenPtr = static_cast<const LongType*>(tokenSource->specialBuffer())
                               + tokenIndex;
        writeMtpCarry(config->mtpInputIds, config->mtpInputIdsExtIdx,
                      tokenPtr, sizeof(LongType));
        NDArray::prepareSpecialUse(
            {config->mtpPositionOffset, config->mtpCachePosition},
            {tokenSource});
        updateTwoPositionIdsKernel<<<scalarUpdateDims.x, scalarUpdateDims.y, scalarUpdateDims.z, *stream>>>(
            config->mtpPositionOffset->specialBuffer(), config->mtpCachePosition->specialBuffer(), nextPredictorRow);
        NDArray::registerSpecialUse(
            {config->mtpPositionOffset, config->mtpCachePosition},
            {tokenSource});
    };

    // -- Mark decode-loop-modified ext inputs as VARIABLE --------------------
    DSP_DIAG(KV_CACHE,
             "AUTOREGRESSIVE_DECODE_CUDA markExternalInputVariable plan=%p numExternalInputs=%d",
             plan, numExtInputs);
    // The native decode loop writes fresh data to these ext inputs every step
    // (embed lookup, mask update, position update, input_ids update). The plan's
    // default classification marks them as non-variable (SOURCE_VARIABLE = model
    // weight), which means:
    //   1. No staging buffers allocated for them
    //   2. ensureAndSyncStagingBuffers skips D2D refresh
    //   3. Merged CUDA graphs that captured gap ops reading from the Java-side
    //      warmup addresses will read stale data if the OpaqueContext provides
    //      different NDArray pointers.
    //
    // markExternalInputVariable fixes this by:
    //   - Allocating plan-owned staging buffers for these inputs
    //   - D2D-refreshing them each step in ensureAndSyncStagingBuffers
    //   - Invalidating arg tables so they point to the stable staging addresses
    //
    // This MUST happen before the decode loop so the first execution allocates
    // staging buffers and subsequent executions refresh them.
    // These ext inputs are DEVICE-written IN-PLACE by THIS op's own kernels every
    // step (embedLookupKernel, updateAttentionMaskKernel, updatePositionIdsKernel,
    // updateInputIdsKernel, updateCausalMaskLauncher) and committed device-authoritative
    // via registerSpecialUse({...}). They are NOT host-fed - Java never writes them
    // per step in the native decode loop. They must therefore be VARIABLE (protected +
    // address-stable + staging D2D-refreshed each step), exactly like the GDN/conv/KV
    // inputs below - NOT PLACEHOLDER.
    //
    // PLACEHOLDER means "host-written -> force H2D" (externalInputIsPlaceholder_ ==
    // force-H2D, NDArray.h). On replay, performPreReplaySync would H2D-copy the STALE
    // host buffer over the fresh device value the kernel just wrote, the captured graph
    // would then recompute the PREVIOUS step's forward pass, and the decode sticks on a
    // single token (java/native match steps 0-4 then native repeats the step-4 token).
    // Placeholder also leaves them unprotected (isProtectedExternalInput == !placeholder)
    // so the captured graph can bake a stale Java-warmup address.
    auto registerPersistentDecodeExt = [&](int extIdx, NDArray* arr) {
        if (extIdx < 0) return;
        plan->markExternalInputVariable(extIdx);
        if (arr != nullptr) {
            plan->registerDeviceManagedExternalInput(arr);
        }
    };
    registerPersistentDecodeExt(config->embeddingsExtIdx, decodeEmbedding);
    registerPersistentDecodeExt(
        config->maskExtIdx,
        useWindowSubstrate ? config->windowGridMask
                           : (internalMask == nullptr ? attentionMask : nullptr));
    registerPersistentDecodeExt(
        config->posIdsExtIdx,
        useWindowSubstrate ? config->windowPositionGrid
                           : (internalPosIds == nullptr ? positionIds : nullptr));
    registerPersistentDecodeExt(config->inputIdsExtIdx, inputIds);
    registerPersistentDecodeExt(config->causalMaskExtIdx, causalMask);
    registerPersistentDecodeExt(
        config->attnMaskReformatExtIdx,
        (config->attnMaskReformatExtIdx >= 0 && config->attnMaskReformatExtIdx < numExtInputs)
            ? extInputs[config->attnMaskReformatExtIdx] : nullptr);
    registerPersistentDecodeExt(
        config->positionOffsetExtIdx,
        (config->positionOffsetExtIdx >= 0 && config->positionOffsetExtIdx < numExtInputs)
            ? extInputs[config->positionOffsetExtIdx] : nullptr);
    registerPersistentDecodeExt(
        config->cachePositionExtIdx,
        (config->cachePositionExtIdx >= 0 && config->cachePositionExtIdx < numExtInputs)
            ? extInputs[config->cachePositionExtIdx] : nullptr);
    registerPersistentDecodeExt(
        config->actualSequenceLengthExtIdx,
        (config->actualSequenceLengthExtIdx >= 0 && config->actualSequenceLengthExtIdx < numExtInputs)
            ? extInputs[config->actualSequenceLengthExtIdx] : nullptr);
    // Native PLE (Per-Layer Embedding) n-gram input: device-written on DSP stream each step.
    NDArray* pleNgramArr = nullptr;
    std::unique_ptr<NDArray> pleDeviceParams;
    if (config->pleNgramExtIdx >= 0 && config->pleNgramExtIdx < numExtInputs &&
        config->pleNgramSize >= 2 && config->pleHeadsPerNgram >= 1 &&
        config->pleMultipliers != nullptr && config->pleHeadVocabSizes != nullptr &&
        config->pleHeadOffsets != nullptr) {
        pleNgramArr = extInputs[config->pleNgramExtIdx];
        if (pleNgramArr != nullptr) {
            REQUIRE_TRUE(pleNgramArr->dataType() == DataType::INT64, 0,
                         "autoregressive_decode: ple_ngram_ids must be INT64, got %s",
                         DataTypeUtils::asString(pleNgramArr->dataType()).c_str());
            const int nPrev = config->pleNgramSize - 1;
            const int totalHeads = nPrev * config->pleHeadsPerNgram;
            REQUIRE_TRUE(pleNgramArr->lengthOf() >= static_cast<LongType>(totalHeads), 0,
                         "autoregressive_decode: ple_ngram_ids length %lld < totalHeads %d",
                         static_cast<long long>(pleNgramArr->lengthOf()), totalHeads);
            registerPersistentDecodeExt(config->pleNgramExtIdx, pleNgramArr);
            const LongType totalWords = static_cast<LongType>(nPrev + config->pleNgramSize + 2 * totalHeads);
            pleDeviceParams = std::make_unique<NDArray>(NDArrayFactory::create<LongType>('c', {totalWords}, context));
            auto* hostWords = pleDeviceParams->bufferAsT<LongType>();
            int w = 0;
            for (int i = 0; i < nPrev; ++i) {
                hostWords[w++] = (config->pleInitialHistory != nullptr) ? config->pleInitialHistory[i] : static_cast<LongType>(-1);
            }
            for (int i = 0; i < config->pleNgramSize; ++i) hostWords[w++] = config->pleMultipliers[i];
            for (int i = 0; i < totalHeads; ++i) hostWords[w++] = config->pleHeadVocabSizes[i];
            for (int i = 0; i < totalHeads; ++i) hostWords[w++] = config->pleHeadOffsets[i];
            pleDeviceParams->tickWriteHost();
            pleDeviceParams->syncToDevice();
        }
    }
    const bool pleWindowMode = pleNgramArr != nullptr && pleDeviceParams != nullptr
                               && pleNgramArr->rankOf() >= 2 && pleNgramArr->sizeAt(1) > 1;
    // Track convState pairs not covered by mtpPrefixConvInputIndices (e.g. causal-masked
    // QSA indexer key caches past_qsa_k_cache.*): these never need prefix rollback and must
    // still be committed even when SPEC_STATE_SELECT handles GDN/conv pairs.
    std::vector<int> nonPrefixConvPairs;
    if (config->numConvStatePairs > 0 && config->convStateExtIndices != nullptr
        && config->mtpPrefixSelectMode != 0) {
        for (int s = 0; s < config->numConvStatePairs; ++s) {
            if (config->convStateOutputIndices != nullptr && config->convStateOutputIndices[s] == -2) {
                continue;  // In-place caller-owned state (e.g. dsa_lightning_indexer iArg(1)=1): already updated on GPU
            }
            const int extIdx = config->convStateExtIndices[s];
            bool covered = false;
            for (int p = 0; p < config->mtpPrefixConvLayerCount && !covered; ++p) {
                covered = (config->mtpPrefixConvInputIndices[p] == extIdx);
            }
            if (!covered) nonPrefixConvPairs.push_back(s);
        }
    }
    // GDN/conv state: device-written via D2D copy on DSP stream each step.
    // Mark as variable (participates in dependency tracking) but NOT placeholder
    // (must NOT H2D - device buffer is authoritative, host buffer is stale).
    if (config->numGdnStatePairs > 0 && config->gdnStateExtIndices != nullptr) {
        for (int s = 0; s < config->numGdnStatePairs; s++) {
            int extIdx = config->gdnStateExtIndices[s];
            if (extIdx >= 0) {
                plan->markExternalInputVariable(extIdx);
                if (extIdx < numExtInputs) plan->registerDeviceManagedExternalInput(extInputs[extIdx]);
            }
        }
    }
    if (config->numConvStatePairs > 0 && config->convStateExtIndices != nullptr) {
        for (int s = 0; s < config->numConvStatePairs; s++) {
            int extIdx = config->convStateExtIndices[s];
            if (extIdx >= 0) {
                plan->markExternalInputVariable(extIdx);
                if (extIdx < numExtInputs) plan->registerDeviceManagedExternalInput(extInputs[extIdx]);
            }
        }
    }
    // KV cache: device-written by attention kernels in-place each step.
    // Keep the caller-owned device buffer authoritative. Generic staging is
    // input-only: redirecting an in-place cache through it would strand the
    // mutation in the plan-owned copy and reuse would observe a stale cache.
    if (config->kvInputExtIndices != nullptr) {
        for (int kv = 0; kv < 2 * numKvPairs; kv++) {
            int kvIdx = config->kvInputExtIndices[kv];
            if (kvIdx >= 0) {
                plan->markExternalInputVariable(kvIdx);
                if (kvIdx < numExtInputs) {
                    plan->registerDeviceManagedExternalInput(extInputs[kvIdx]);
                }
            }
        }
    }

    LongType totalSpeculativeProposed = 0;
    LongType totalSpeculativeAccepted = 0;
    LongType speculativeStepCount = 0;

    // Set when the current step committed state by selecting the
    // accepted-prefix checkpoint instead of re-executing the target. Read by
    // commitRecurrentState: after that selection the live ext inputs already
    // hold the state for exactly the consumed prefix, and copying the plan's
    // post-verify outputs over them would restore the rejected-suffix state
    // this mode exists to avoid. Reset at every committed step boundary.
    bool selectStateCommittedThisStep = false;
    // Set when SELECT was admitted for the whole verification window before the
    // verify pass: the commit will select a checkpoint, so the rerun-only
    // pre-verification snapshots were not taken this step.
    bool selectAdmittedPreVerify = false;
    bool gdnRank1CommitActive = false;
    int gdnRank1PendingSteps = 0;
    const bool gdnRank1CommitEnvEnabled = []() {
        const char* env = std::getenv("ND4J_GDN_RANK1_COMMIT");
        return env == nullptr || env[0] != '0';
    }();

    // Per-invocation SELECT scratch. Reserved before the step loop so
    // the per-step eligibility probe never allocates, and cleared per step so the
    // borrowed plan-output pointers cannot leak across invocations. Not owned:
    // the checkpoint arrays belong to the plan's output storage.
    std::vector<NDArray*> selectScratchSrc;
    std::vector<NDArray*> selectScratchDst;

    // Resolved ONCE per decode call (never per step): seed<=0 asks for a
    // nondeterministic stream via RandomGenerator's own time-based root.
    // Every step's RNG root derives from this single resolved seed via
    // tokenSampleStepSeed below — the same rule CPU and Vulkan use
    // (token_sample_semantics.h). This replaces the old per-step
    // "baseSeed + step" computed fresh from the raw (unresolved) config
    // seed on every iteration.
    // resolvedTokenSampleRootSeed is resolved once, ahead of the drafters (sampled speculation draws from it too).

    // Accepted-prefix SELECT admission: ALL-OR-NOTHING validation of
    // every GDN/conv layer's checkpoint output (shape, dtype, storage, coverage of
    // requiredRows rows) and of cross-layer storage overlap. Fills the source and
    // destination lists on success. Evaluated before verification for the full
    // window (so the rerun-only snapshots can be skipped) and again at commit
    // for the consumed prefix.
    // report: emit SELECT_INELIGIBLE records (commit-time fallbacks only; the
    // pre-verification probe is silent).
    // Host-side admission check for the ADR 0106 SPEC_STATE_SELECT commit, shared
    // verbatim with CPU via decode::admitPrefixSelect: CUDA resolves each admitted
    // array's special (device) buffer, for the overlap check and for the copy that
    // follows admission, instead of CPU's primary (host) buffer.
    // Cache the validated binding across steady-state steps when every NDArray*,
    // specialBuffer(), and shapeInfo() pointer is unchanged and requiredRows fits
    // inside the validated checkpoint capacity, eliminating ~45 us/step of redundant
    // layout/overlap sorting on the critical commit path.
    struct PrefixSelectCache {
        bool valid = false;
        LongType maxRows = 0;
        std::vector<NDArray*> src;
        std::vector<NDArray*> dst;
        std::vector<void*> srcBuf;
        std::vector<void*> dstBuf;
        std::vector<const LongType*> srcShape;
        std::vector<const LongType*> dstShape;
        std::vector<size_t> rowBytes;
        std::uint64_t expectedBytes = 0;
        bool gdnRank1Eligible = false;
        int gdnCount = 0;
        int gdnH = 0;
        int gdnDk = 0;
        int gdnDv = 0;
        int gdnRank1RecordFloats = 0;
        int gdnRank1MaxSteps = 0;
        std::vector<NDArray*> gdnSrc;
        std::vector<NDArray*> gdnDst;
        std::vector<NDArray*> convSrc;
        std::vector<NDArray*> convDst;
        std::uint64_t gdnExpectedBytes = 0;
    } prefixSelectCache;
    auto admitPrefixSelect = [&](int requiredRows, bool report) -> bool {
        if (prefixSelectCache.valid
                && config->mtpPrefixSelectMode == 2
                && requiredRows >= 1
                && static_cast<LongType>(requiredRows) <= prefixSelectCache.maxRows
                && config->actualSequenceLengthExtIdx >= 0
                && config->actualSequenceLengthExtIdx < numExtInputs
                && extInputs[config->actualSequenceLengthExtIdx] != nullptr) {
            const int gdnCount = config->mtpPrefixGdnLayerCount;
            const int convCount = config->mtpPrefixConvLayerCount;
            const size_t totalLayers = static_cast<size_t>(gdnCount) + static_cast<size_t>(convCount);
            if (totalLayers == prefixSelectCache.src.size()) {
                bool unchanged = true;
                size_t li = 0;
                for (int s = 0; s < gdnCount && unchanged; s++, li++) {
                    const int dIdx = config->mtpPrefixGdnInputIndices[s];
                    const int sIdx = config->mtpPrefixGdnOutputIndices[s];
                    NDArray* dst = (dIdx >= 0 && dIdx < numExtInputs) ? extInputs[dIdx] : nullptr;
                    NDArray* src = (sIdx >= 0 && sIdx < numPlanOutputs) ? planOutputs[sIdx] : nullptr;
                    if (dst != prefixSelectCache.dst[li] || src != prefixSelectCache.src[li]
                            || dst->specialBuffer() != prefixSelectCache.dstBuf[li]
                            || src->specialBuffer() != prefixSelectCache.srcBuf[li]
                            || dst->shapeInfo() != prefixSelectCache.dstShape[li]
                            || src->shapeInfo() != prefixSelectCache.srcShape[li]) {
                        unchanged = false;
                    }
                }
                for (int s = 0; s < convCount && unchanged; s++, li++) {
                    const int dIdx = config->mtpPrefixConvInputIndices[s];
                    const int sIdx = config->mtpPrefixConvOutputIndices[s];
                    NDArray* dst = (dIdx >= 0 && dIdx < numExtInputs) ? extInputs[dIdx] : nullptr;
                    NDArray* src = (sIdx >= 0 && sIdx < numPlanOutputs) ? planOutputs[sIdx] : nullptr;
                    if (dst != prefixSelectCache.dst[li] || src != prefixSelectCache.src[li]
                            || dst->specialBuffer() != prefixSelectCache.dstBuf[li]
                            || src->specialBuffer() != prefixSelectCache.srcBuf[li]
                            || dst->shapeInfo() != prefixSelectCache.dstShape[li]
                            || src->shapeInfo() != prefixSelectCache.srcShape[li]) {
                        unchanged = false;
                    }
                }
                if (unchanged) {
                    return true;
                }
            }
        }
        const bool ok = decode::admitPrefixSelect(config, extInputs, numExtInputs, planOutputs,
            numPlanOutputs, requiredRows, selectScratchSrc, selectScratchDst, report,
            [](NDArray* a) { return a->specialBuffer(); });
        if (ok) {
            const size_t nLayers = selectScratchSrc.size();
            prefixSelectCache.src = selectScratchSrc;
            prefixSelectCache.dst = selectScratchDst;
            prefixSelectCache.srcBuf.resize(nLayers);
            prefixSelectCache.dstBuf.resize(nLayers);
            prefixSelectCache.srcShape.resize(nLayers);
            prefixSelectCache.dstShape.resize(nLayers);
            prefixSelectCache.rowBytes.resize(nLayers);
            LongType minCap = std::numeric_limits<LongType>::max();
            std::uint64_t totalBytes = 0;
            for (size_t li = 0; li < nLayers; li++) {
                NDArray* src = prefixSelectCache.src[li];
                NDArray* dst = prefixSelectCache.dst[li];
                prefixSelectCache.srcBuf[li] = src->specialBuffer();
                prefixSelectCache.dstBuf[li] = dst->specialBuffer();
                prefixSelectCache.srcShape[li] = src->shapeInfo();
                prefixSelectCache.dstShape[li] = dst->shapeInfo();
                minCap = std::min(minCap, src->sizeAt(0));
                const std::uint64_t bytes =
                    static_cast<std::uint64_t>(dst->lengthOf())
                    * static_cast<std::uint64_t>(dst->sizeOfT());
                if (bytes != 0 && totalBytes > (std::uint64_t)-1 - bytes) {
                    REQUIRE_TRUE(false, 0,
                        "autoregressive_decode: SELECT state byte total overflows");
                }
                prefixSelectCache.rowBytes[li] = static_cast<size_t>(bytes);
                totalBytes += bytes;
            }
            prefixSelectCache.expectedBytes = totalBytes;
            prefixSelectCache.maxRows = (nLayers > 0) ? minCap : 0;
            prefixSelectCache.valid = (nLayers > 0);

            // Check whether every GDN layer qualifies for compact rank-1 commit (*commitFlag == 2):
            // requires uniform FLOAT [1, H, 128, Dv] contiguous layout (guaranteed to dispatch
            // gatedDeltaRuleSplitRegKernel<float, 16, 8>) and every GDN state pair covered.
            prefixSelectCache.gdnRank1Eligible = false;
            prefixSelectCache.gdnSrc.clear();
            prefixSelectCache.gdnDst.clear();
            prefixSelectCache.convSrc.clear();
            prefixSelectCache.convDst.clear();
            prefixSelectCache.gdnExpectedBytes = 0;
            const int gdnCount = config->mtpPrefixGdnLayerCount;
            if (gdnRank1CommitEnvEnabled && gdnCount > 0 && gdnCount <= kStateCommitCopyMax
                    && gdnCount == config->numGdnStatePairs
                    && static_cast<size_t>(gdnCount) <= nLayers) {
                bool eligible = true;
                int refH = 0, refDk = 0, refDv = 0, refRecFloats = 0, minSteps = kGdnRank1MaxSteps;
                std::uint64_t gdnBytesSum = 0;
                for (int gi = 0; gi < gdnCount && eligible; ++gi) {
                    NDArray* src = prefixSelectCache.src[gi];
                    NDArray* dst = prefixSelectCache.dst[gi];
                    if (src == nullptr || dst == nullptr
                            || src->dataType() != DataType::FLOAT32 || dst->dataType() != DataType::FLOAT32
                            || src->ews() != 1 || src->ordering() != 'c'
                            || dst->ews() != 1 || dst->ordering() != 'c'
                            || dst->rankOf() != 4 || dst->sizeAt(0) != 1) {
                        eligible = false;
                        break;
                    }
                    const LongType H = dst->sizeAt(1);
                    const LongType Dk = dst->sizeAt(2);
                    const LongType Dv = dst->sizeAt(3);
                    if (H <= 0 || Dk != 128 || Dv < 16 || Dv > 256 || (Dv % 16) != 0) {
                        eligible = false;
                        break;
                    }
                    const int recFloats = static_cast<int>((1 + Dk + Dv + 3) & ~static_cast<LongType>(3));
                    const LongType maxStepsHere = src->lengthOf() / (H * static_cast<LongType>(recFloats));
                    if (maxStepsHere < 2) {
                        eligible = false;
                        break;
                    }
                    if (gi == 0) {
                        refH = static_cast<int>(H);
                        refDk = static_cast<int>(Dk);
                        refDv = static_cast<int>(Dv);
                        refRecFloats = recFloats;
                    } else if (H != refH || Dk != refDk || Dv != refDv) {
                        eligible = false;
                        break;
                    }
                    minSteps = std::min<int>(minSteps, static_cast<int>(std::min<LongType>(maxStepsHere, kGdnRank1MaxSteps)));
                    gdnBytesSum += prefixSelectCache.rowBytes[gi];
                }
                if (eligible && minSteps >= 2) {
                    prefixSelectCache.gdnRank1Eligible = true;
                    prefixSelectCache.gdnCount = gdnCount;
                    prefixSelectCache.gdnH = refH;
                    prefixSelectCache.gdnDk = refDk;
                    prefixSelectCache.gdnDv = refDv;
                    prefixSelectCache.gdnRank1RecordFloats = refRecFloats;
                    prefixSelectCache.gdnRank1MaxSteps = minSteps;
                    prefixSelectCache.gdnExpectedBytes = gdnBytesSum;
                    prefixSelectCache.gdnSrc.assign(prefixSelectCache.src.begin(), prefixSelectCache.src.begin() + gdnCount);
                    prefixSelectCache.gdnDst.assign(prefixSelectCache.dst.begin(), prefixSelectCache.dst.begin() + gdnCount);
                    if (static_cast<size_t>(gdnCount) < nLayers) {
                        prefixSelectCache.convSrc.assign(prefixSelectCache.src.begin() + gdnCount, prefixSelectCache.src.end());
                        prefixSelectCache.convDst.assign(prefixSelectCache.dst.begin() + gdnCount, prefixSelectCache.dst.end());
                    }
                }
            }
        } else {
            prefixSelectCache.valid = false;
            prefixSelectCache.gdnRank1Eligible = false;
        }
        return ok;
    };

    // End of the previous speculative step, for the inter-step host gap in SPEC_STEP_PHASES.
    auto prevSpecStepEnd = std::chrono::high_resolution_clock::time_point{};

    // 1-step async scalar decode pipelining: when steady-state scalar decode updates
    // all next-step inputs (input_ids, position_ids, cache_position, attentionMask,
    // and optional embedding lookup) on-device before host readback, launch step t+1
    // asynchronously behind step t before synchronizing step t's tokenReady event.
    // Eliminates the ~50-65 us host-GPU bubble between consecutive graph replays.
    const bool scalarNoEarlyStop =
        stopTokenIds.empty() &&
        stopTokenSequences.empty() &&
        (config->nativeRepetitionLoopMaxPeriod <= 0 || config->nativeRepetitionLoopMaxRepeats <= 0);
    const bool scalarNoRecurrentState =
        (config->numGdnStatePairs == 0) && (config->numConvStatePairs == 0);
    const bool allowScalarPipelineStatic =
        (pinnedTokenId != nullptr) &&
        (tokenReady.event != nullptr) &&
        (tokenReady.event2 != nullptr) &&
        !useSpeculative &&
        !useDraft &&
        !useDflash &&
        !useNgram &&
        !useMtp &&
        (config->cancelCallback == nullptr) &&
        (config->tokenCallback == nullptr) &&
        (scalarNoEarlyStop || (scalarNoRecurrentState && config->mtpPlanHandle == nullptr && !useWindowSubstrate)) &&
        !DSP_DIAG_ENABLED(KV_CACHE) &&
        !DSP_DIAG_ENABLED(VERIFY) &&
        !seamWatchEnabled &&
        (pinnedPlanOutputSamples == nullptr) &&
        (pinnedCommittedStateSamples == nullptr);
    struct PendingAsyncScalarStep {
        bool active = false;
        int slot = 0;
        decode::Step loopStep{};
        int tokensGeneratedAfter = 0;
        LongType positionAfter = 0;
        LongType logitsVocab = 0;
    } pendingScalar;

    // Cancellation and the maxNewTokens capacity boundary are observed only at
    // a committed step boundary (keeps KV/recurrent state coherent for a later
    // continuation) — decode::runDecodeLoop already polls both before every
    // step and stops the loop when either trips, so neither check is repeated
    // here. tokensBeforeStep/stepStart come from the loop's own Step snapshot,
    // taken before this step mutates tokensGenerated.
    const int callStopTokens = decode::effectiveStopTokens(config, maxNewTokens);
    decode::runDecodeLoop(config, maxNewTokens, tokensGenerated, [&](const decode::Step& loopStep) {
        const int step = loopStep.index;
        const int tokensBeforeStep = loopStep.tokensBefore;
        const auto stepStart = loopStep.started;
        // A rollback snapshot belongs to one commit transaction, not one restore.
        kvRowSnapshotBase = -1;
        selectStateCommittedThisStep = false;
        selectAdmittedPreVerify = false;
        gdnRank1CommitActive = false;
        gdnRank1PendingSteps = 0;

        // SEAM_WATCH: arm Observation A for this step when its global output
        // window intersects the watched range. globalBegin for this step is
        // the invocation-entry offset + this call's tokensGenerated.
        const int seamGlobalBegin = seamGlobalOffset + tokensGenerated;
        const int seamEmitEstimate = std::min(maxNewTokens - tokensGenerated, 8);
        const bool seamStepWatched = seamWatchActive(seamGlobalBegin, seamEmitEstimate);
        seamPredArmed = seamStepWatched;
        SeamWatchSlot* seamSlot = nullptr;
        if (seamStepWatched && seamSlotCount < SEAM_WATCH_SLOTS) {
            seamSlot = &seamSlots[seamSlotCount];
            seamSlot->globalBegin = seamGlobalBegin;
            seamSlot->step = step;
            seamSlotCount++;
        }

        // -- Step 1: Update plan external inputs for this decode step --
        // decodeEmbedding IS prefillEmbeddings (same NDArray, same device address).
        // The embed lookup kernel writes into it in-place each step, keeping the
        // device address stable for CUDA graph replay (externalAddrsMatch).
        if (config->embeddingsExtIdx >= 0 && config->embeddingsExtIdx < numExtInputs) {
            extInputs[config->embeddingsExtIdx] = decodeEmbedding;
        }

        // -- ADR 0106 Phase 2: build proposals for this step -----------------
        int proposedCount = 0;
        int order3Hits = 0;
        int order2Hits = 0;
        LongType draftIds[33] = {};

        int maxPropose = decode::proposalLimit(
            specK, maxNewTokens, tokensGenerated, maxKvLen, currentPosition);
        if (useMtp && maxPropose > mtpChainCap) maxPropose = mtpChainCap;
        sampledDraftStep = step;

        if (useNgram && specCurrentToken >= 0) {
            proposedCount = decode::proposeNgramTokens(
                maxPropose, specPreviousToken, specCurrentToken,
                ngramTable, trigramTable, draftIds, order3Hits, order2Hits);
            DSP_DIAG(KV_CACHE,
                     "NGRAM_PROPOSE step=%d previous=%lld current=%lld proposed=%d order3=%d order2=%d",
                     step, (long long)specPreviousToken, (long long)specCurrentToken,
                     proposedCount, order3Hits, order2Hits);
        } else if (useMtp) {
            if (maxPropose == 0) {
                // Consume the base token so predictor KV stays aligned even when
                // the output/KV envelope has room only for the target token.
                executeMtpCuda(currentPosition, 0, false);
            } else {
                float cumDraftProb = 1.0f;
                const bool confGateEnabled = mtpConfidenceThreshold > 0.0f && maxPropose > 1;
                void* confStaging = confGateEnabled && context != nullptr ? context->getReductionPointer() : nullptr;
                for (int p = 0; p < maxPropose; p++) {
                    // Each call consumes the current predictor input, emits one
                    // device-resident draft, chains predictor hidden/token state,
                    // and writes that draft directly into target input row p+1.
                    executeMtpCuda(currentPosition + p, p, true);
                    proposedCount++;
                    if (confGateEnabled && confStaging != nullptr && (p + 1) < maxPropose) {
                        auto* confPartials = reinterpret_cast<float*>(confStaging);
                        float* confOutDev = confPartials + kMtpConfSplits;
                        bool launched = false;
                        if (sampledSpec && sampledSpeculation.draftProbs != nullptr && sampledSpeculation.vocab > 0) {
                            NDArray::prepareSpecialUse({}, {sampledSpeculation.draftProbs, mtpDraftDevice});
                            readMtpSampledDraftProbKernel<<<1u, 1u, 0, *stream>>>(
                                static_cast<const float*>(sampledSpeculation.draftProbs->specialBuffer()),
                                static_cast<LongType>(p),
                                sampledSpeculation.vocab,
                                static_cast<const LongType*>(mtpDraftDevice->specialBuffer()),
                                confOutDev);
                            NDArray::registerSpecialUse({}, {sampledSpeculation.draftProbs, mtpDraftDevice});
                            launched = true;
                        } else if (!sampledSpec && mtpPlanOutputs != nullptr
                                   && config->mtpLogitsOutputIdx >= 0
                                   && config->mtpLogitsOutputIdx < mtpNumOutputs
                                   && mtpPlanOutputs[config->mtpLogitsOutputIdx] != nullptr) {
                            NDArray* mtpLogitsCur = mtpPlanOutputs[config->mtpLogitsOutputIdx];
                            const LongType vocabCur = mtpLogitsCur->sizeAt(mtpLogitsCur->rankOf() - 1);
                            if (vocabCur > 0 && DataTypeUtils::isR(mtpLogitsCur->dataType())) {
                                NDArray::prepareSpecialUse({}, {mtpLogitsCur, mtpDraftDevice});
                                BUILD_SINGLE_SELECTOR(mtpLogitsCur->dataType(), mtpGreedyDraftProbLauncher,
                                                      (stream, mtpLogitsCur->specialBuffer(),
                                                       static_cast<const LongType*>(mtpDraftDevice->specialBuffer()),
                                                       static_cast<LongType>(p), vocabCur,
                                                       confPartials, confOutDev),
                                                      SD_FLOAT_TYPES);
                                NDArray::registerSpecialUse({}, {mtpLogitsCur, mtpDraftDevice});
                                launched = true;
                            }
                        }
                        if (launched) {
                            float* dstProb = pinnedDraftProb != nullptr ? pinnedDraftProb : &stackDraftProb;
                            auto probErr = sd::memory::CudaMemoryPool::memcpyAsync(
                                dstProb, confOutDev, sizeof(float), cudaMemcpyDeviceToHost, *stream);
                            if (probErr == cudaSuccess) {
                                plan->noteHostWait();
                                p0.hostWaitBoundaries++;
                                p0.hostReadbackBytes += sizeof(float);
                                sd::DebugHelper::syncForHostRead(stream, "autoregressive_decode: MTP draft confidence gate");
                                const float pDraft = *dstProb;
                                if (std::isfinite(pDraft) && pDraft >= 0.0f && pDraft <= 1.0f) {
                                    cumDraftProb *= pDraft;
                                    if (cumDraftProb < mtpConfidenceThreshold) {
                                        mtpConfidenceEarlyExits++;
                                        mtpConfidenceDraftsSaved += (maxPropose - proposedCount);
                                        DSP_DIAG(KV_CACHE,
                                                 "MTP_CONF_EARLY_EXIT step=%d slot=%d pDraft=%.4f cumProb=%.4f "
                                                 "threshold=%.4f proposed=%d maxPropose=%d",
                                                 step, p, pDraft, cumDraftProb, mtpConfidenceThreshold,
                                                 proposedCount, maxPropose);
                                        break;
                                    }
                                }
                            }
                        }
                    }
                }
            }
            DSP_DIAG(KV_CACHE,
                     "MTP_PROPOSE_QUEUED step=%d basePos=%lld proposed=%d",
                     step, (long long)currentPosition, proposedCount);
        } else if (useDraft) {
            // Draft model. Rows of committed tokens the draft has not consumed yet (the last accepted draft of a
            // fully accepted window, the tokens of proposal-free steps) are forwarded here from the committed
            // sequence; rows a rejected window wrote past the committed prefix are simply overwritten by the
            // forwards below, and every forward rewrites its whole mask, so a stale row is never attended.
            // Everything is enqueued on the decode stream: the tokens come from device memory (the start token,
            // generatedTokenIds, the target input row, the previous draft) and no draft is read back to the host.
            draftKvEnd = std::min(draftKvEnd, currentPosition);
            if (maxPropose > 0) {
                while (draftKvEnd < currentPosition) {
                    if (draftKvEnd == draftFirstPosition) {
                        executeDraftCuda(draftY0Device, 0, draftKvEnd, -1, false);
                    } else {
                        executeDraftCuda(generatedTokenIds, draftKvEnd - draftFirstPosition - 1, draftKvEnd, -1, false);
                    }
                    draftKvEnd++;
                }
                NDArray* draftTokenArray = inputIds;
                LongType draftTokenIndex = 0;
                for (int p = 0; p < maxPropose; p++) {
                    executeDraftCuda(draftTokenArray, draftTokenIndex, currentPosition + p, p, true);
                    draftTokenArray = mtpDraftDevice;
                    draftTokenIndex = p;
                    proposedCount++;
                }
                // The chain wrote rows [currentPosition, currentPosition + proposed): the head token and drafts
                // 0 .. proposed-2. Which of them stay valid is decided by the commit (min with currentPosition).
                draftKvEnd = currentPosition + proposedCount;
            }
            DSP_DIAG(KV_CACHE,
                     "DRAFT_PROPOSE_QUEUED step=%d basePos=%lld proposed=%d draftKvEnd=%lld",
                     step, (long long)currentPosition, proposedCount, (long long)draftKvEnd);
        } else if (useDflash) {
            const int propose = std::min(maxPropose, config->dflashBlockSize - 1);
            if (propose > 0 && currentPosition + static_cast<LongType>(config->dflashBlockSize) <= dflashKvCap) {
                NDArray::prepareSpecialUse(
                    {dflashInputIds, dflashAnchorId, dflashPosOffset, dflashCachePos, dflashCausalMask},
                    {inputIds});
                const LongType totalMask = static_cast<LongType>(config->dflashBlockSize) * dflashMaskLen;
                const unsigned int prepBlocks = static_cast<unsigned int>(std::min<LongType>((totalMask + 255) / 256, 512));
                prepareDflashBlockInputsKernel<<<prepBlocks, 256, 0, *stream>>>(
                    static_cast<const LongType*>(inputIds->specialBuffer()),
                    static_cast<LongType*>(dflashInputIds->specialBuffer()),
                    static_cast<LongType*>(dflashAnchorId->specialBuffer()),
                    static_cast<LongType*>(dflashPosOffset->specialBuffer()),
                    static_cast<LongType*>(dflashCachePos->specialBuffer()),
                    static_cast<float*>(dflashCausalMask->specialBuffer()),
                    currentPosition, config->dflashBlockSize, config->dflashMaskTokenId,
                    config->dflashSlidingWindow, dflashMaskLen);
                NDArray::registerSpecialUse(
                    {dflashInputIds, dflashAnchorId, dflashPosOffset, dflashCachePos, dflashCausalMask},
                    {inputIds});

                if (useMohp && dflashMtpLogits != nullptr) {
                    // MoHP: run 1 bundled MTP step on the current anchor and stage its logits
                    // into DFlash2's stable dflash_mtp_logits input before token-1 fusion.
                    executeMtpCuda(currentPosition, 0, false);
                    NDArray* mohpMtpOut = mtpPlanOutputs[config->mtpLogitsOutputIdx];
                    REQUIRE_TRUE(mohpMtpOut != nullptr
                                     && mohpMtpOut->lengthOf() == dflashMtpLogits->lengthOf()
                                     && mohpMtpOut->dataType() == dflashMtpLogits->dataType(),
                                 0, "autoregressive_decode: MoHP mtp_logits output mismatch with dflash_mtp_logits");
                    NDArray::prepareSpecialUse({dflashMtpLogits}, {mohpMtpOut});
                    const size_t logitBytes = static_cast<size_t>(dflashMtpLogits->lengthOf()) * dflashMtpLogits->sizeOfT();
                    auto mErr = sd::memory::CudaMemoryPool::memcpyAsync(
                        dflashMtpLogits->specialBuffer(), mohpMtpOut->specialBuffer(),
                        logitBytes, cudaMemcpyDeviceToDevice, *stream);
                    REQUIRE_TRUE(mErr == cudaSuccess, 0,
                                 "autoregressive_decode: MoHP mtp_logits D2D copy failed: %s",
                                 cudaGetErrorString(mErr));
                    NDArray::registerSpecialUse({dflashMtpLogits}, {mohpMtpOut});
                }

                mtpCarryEvent.syncIfCrossStream(*stream);
                dflashDraftPlan->bindRandomGenerator(planRandomGenerator);
                Status dfStatus = dflashDraftPlan->executeSteadyState(
                    dflashDraftExtInputsVec.data(), config->dflashDraftNumPlanExternalInputs,
                    dflashDraftOutputsVec.data(), config->dflashDraftNumPlanOutputs,
                    reinterpret_cast<void*>(const_cast<cudaStream_t*>(stream)));
                REQUIRE_TRUE(dfStatus == Status::OK, 0,
                             "autoregressive_decode: DFlash2 draft plan failed at pos=%lld status=%d",
                             (long long)currentPosition, static_cast<int>(dfStatus));
                NDArray* dfDraftOut = dflashDraftOutputsVec[config->dflashDraftIdsOutputIdx];
                REQUIRE_TRUE(dfDraftOut != nullptr && dfDraftOut->dataType() == DataType::INT64
                                 && dfDraftOut->lengthOf() >= propose,
                             0, "autoregressive_decode: DFlash2 draft output invalid");
                NDArray::prepareSpecialUse({inputIds, mtpDraftDevice}, {dfDraftOut});
                copyDflashDraftsKernel<<<1, 32, 0, *stream>>>(
                    static_cast<const LongType*>(dfDraftOut->specialBuffer()),
                    static_cast<LongType*>(inputIds->specialBuffer()),
                    static_cast<LongType*>(mtpDraftDevice->specialBuffer()),
                    propose);
                NDArray::registerSpecialUse({inputIds, mtpDraftDevice}, {dfDraftOut});
                proposedCount = propose;
                p0.predictorProposalForwards++;
            }
            DSP_DIAG(KV_CACHE,
                     "DFLASH2_PROPOSE_QUEUED step=%d basePos=%lld proposed=%d",
                     step, (long long)currentPosition, proposedCount);
        }

        if (proposedCount > 0) {
            config->activeWindow = 1 + proposedCount;
        }

        // N-gram drafts originate on the host. MTP drafts already occupy the
        // target's W-wide input rows through stream-ordered D2D copies above.
        if (useNgram && proposedCount > 0 && config->planOwnsKvScatter
                && inputIds->lengthOf() >= proposedCount + 1) {
            NDArray::prepareSpecialUse({inputIds}, {});
            // draftIds is pageable stack memory: a pageable H2D copy stages the
            // source before returning, so the stack array may go out of scope.
            auto ngramDraftErr = sd::memory::CudaMemoryPool::memcpyAsync(
                            static_cast<LongType*>(inputIds->specialBuffer()) + 1,
                            draftIds, proposedCount * sizeof(LongType),
                            cudaMemcpyHostToDevice, *stream);
            REQUIRE_TRUE(ngramDraftErr == cudaSuccess, 0,
                         "autoregressive_decode: CUDA n-gram draft input copy failed: %s",
                         cudaGetErrorString(ngramDraftErr));
            NDArray::registerSpecialUse({inputIds}, {});
        }

        // ADR 0106 Phase 1: window substrate mask + position grid.
        // When W>1, fill the fixed window tensors in-place via GPU kernels and wire
        // them into the ext inputs in place of the 1-wide attention mask and position IDs.
        // Device addresses stay stable (pointer-stability, ADR 0105).
        if (useWindowSubstrate) {
            NDArray* wMask = config->windowGridMask;
            NDArray* wPos  = config->windowPositionGrid;
            LongType wMax  = static_cast<LongType>(config->windowMax);
            LongType aW    = static_cast<LongType>(config->activeWindow);
            if (wMask != nullptr) {
                LongType rowLen = wMask->sizeAt(3);  // past_len + wMax
                if (wPos != nullptr) NDArray::prepareSpecialUse({wMask, wPos}, {});
                else NDArray::prepareSpecialUse({wMask}, {});
                LongType totalElems = wMax * rowLen;
                const dim3 maskFillDims = getGridStrideLaunchDims("decode_mask_fill", totalElems);
                fillWindowMaskKernel<<<maskFillDims.x, maskFillDims.y, maskFillDims.z, *stream>>>(
                    wMask->specialBuffer(), wMax, rowLen, currentPosition, aW, WINDOW_MASK_FILL);
                if (wPos != nullptr) {
                    fillWindowPositionGridKernel<<<windowPositionGridDims.x, static_cast<int>(wMax),
                                                   windowPositionGridDims.z, *stream>>>(
                        wPos->specialBuffer(), wMax, currentPosition, aW);
                    NDArray::registerSpecialUse({wMask, wPos}, {});
                } else {
                    NDArray::registerSpecialUse({wMask}, {});
                }
            } else if (wPos != nullptr) {
                NDArray::prepareSpecialUse({wPos}, {});
                fillWindowPositionGridKernel<<<windowPositionGridDims.x, static_cast<int>(wMax),
                                               windowPositionGridDims.z, *stream>>>(
                    wPos->specialBuffer(), wMax, currentPosition, aW);
                NDArray::registerSpecialUse({wPos}, {});
            }

            if (wMask != nullptr && config->maskExtIdx >= 0 && config->maskExtIdx < numExtInputs) {
                extInputs[config->maskExtIdx] = wMask;
            }
            if (wPos != nullptr && config->posIdsExtIdx >= 0 && config->posIdsExtIdx < numExtInputs) {
                extInputs[config->posIdsExtIdx] = wPos;
            }
        } else {
            // W=1 path: existing 1-wide tensors (bit-identical to pre-ADR behaviour)
            if (config->maskExtIdx >= 0 && config->maskExtIdx < numExtInputs) {
                extInputs[config->maskExtIdx] = attentionMask;
            }
            if (config->posIdsExtIdx >= 0 && config->posIdsExtIdx < numExtInputs) {
                extInputs[config->posIdsExtIdx] = positionIds;
            }
        }

        // Input IDs
        if (config->inputIdsExtIdx >= 0 && config->inputIdsExtIdx < numExtInputs) {
            extInputs[config->inputIdsExtIdx] = inputIds;
        }

        // Causal mask: wire into ext inputs (same pointer every step, updated in-place)
        if (causalMask != nullptr && config->causalMaskExtIdx >= 0 && config->causalMaskExtIdx < numExtInputs) {
            extInputs[config->causalMaskExtIdx] = causalMask;
        }

        // KV cache inputs: point to static buffers
        if (config->kvInputExtIndices != nullptr && staticKvBuffers != nullptr) {
            for (int kv = 0; kv < 2 * numKvPairs; kv++) {
                int kvIdx = config->kvInputExtIndices[kv];
                if (kvIdx >= 0 && kvIdx < numExtInputs) {
                    extInputs[kvIdx] = staticKvBuffers[kv];
                }
            }
        }


        // Recurrent GDN/causal-conv kernels must process exactly the live target
        // verification width. The Java warmup initializes this scalar to 1; speculative
        // proposal construction above may expand activeWindow for this replay.
        NDArray* pendingActualSeqLen = nullptr;
        if (config->actualSequenceLengthExtIdx >= 0
                && config->actualSequenceLengthExtIdx < numExtInputs) {
            pendingActualSeqLen = extInputs[config->actualSequenceLengthExtIdx];
        }
        const bool fuseActualSeqLenIntoWindowMask =
            pendingActualSeqLen != nullptr && config->planOwnsKvScatter
            && causalMask != nullptr && currentPosition >= 0 && currentPosition < causalMaskLen
            && causalMask->rankOf() == 4 && causalMask->sizeAt(2) > 1;
        if (pendingActualSeqLen != nullptr && !fuseActualSeqLenIntoWindowMask) {
            NDArray::prepareSpecialUse({pendingActualSeqLen}, {});
            updatePositionIdsKernel<<<scalarUpdateDims.x, scalarUpdateDims.y, scalarUpdateDims.z, *stream>>>(
                pendingActualSeqLen->specialBuffer(), static_cast<LongType>(config->activeWindow));
            NDArray::registerSpecialUse({pendingActualSeqLen}, {});
        }

        // -- Step 1b: Pre-unmask the CURRENT position in causal mask --
        // GGUF only (planOwnsKvScatter == true): the dotProductAttentionV2 op writes
        // KV at cache_position = currentPosition in-place, then attends to the full
        // buffer including that position. Pre-unmasking currentPosition is required so
        // the token can attend to its own newly-written KV entry.
        //
        // ONNX/external-scatter path (planOwnsKvScatter == false): KV scatter happens
        // AFTER execution via kvScatterBatched. Position currentPosition in the static
        // KV buffer is EMPTY during plan execution - attending to it reads zeros, giving
        // wrong logits. The post-execution mask update unmasks kvJustWritten (the PREVIOUS
        // position that was just written) for the NEXT step; the current query position
        // is always exposed via mask[totalSeqLen-1] (padded layout set by Java warmup).
        // Step 1b pre-unmask of currentPosition - GATED on planOwnsKvScatter (verified correct
        // by experiment: removing the gate gives step-7 native=87 vs java=2008). For the
        // external-scatter path (planOwnsKvScatter==false, ONNX/SmolDocling) the current token's
        // K/V is NOT in the cache at currentPosition during plan execution (scatter is post-exec)
        // - it is provided at the PADDED query slot (mask[totalSeqLen-1]). Pre-unmasking
        // currentPosition would attend an EMPTY cache slot -> wrong logits. GGUF in-graph scatter
        // DOES have the current K/V at currentPosition, so it pre-unmasks.
        if (config->planOwnsKvScatter) {
            if (causalMask != nullptr && currentPosition >= 0 && currentPosition < causalMaskLen) {
                if (causalMask->rankOf() == 4 && causalMask->sizeAt(2) > 1) {
                    // W-wide window mask: the per-row causal band moves with
                    // currentPosition every step - a single-column unmask only
                    // ever advances row 0 (flat index < maxKvLen). Refill all rows.
                    if (fuseActualSeqLenIntoWindowMask) {
                        NDArray::prepareSpecialUse({causalMask, pendingActualSeqLen}, {});
                        BUILD_SINGLE_SELECTOR(causalMask->dataType(), refillWindowCausalMaskLauncher,
                                              (stream, causalMask->specialBuffer(),
                                               causalMask->sizeAt(2), causalMask->sizeAt(3), currentPosition,
                                               pendingActualSeqLen->specialBuffer(),
                                               static_cast<LongType>(config->activeWindow)),
                                              SD_FLOAT_TYPES);
                        NDArray::registerSpecialUse({causalMask, pendingActualSeqLen}, {});
                    } else {
                        NDArray::prepareSpecialUse({causalMask}, {});
                        BUILD_SINGLE_SELECTOR(causalMask->dataType(), refillWindowCausalMaskLauncher,
                                              (stream, causalMask->specialBuffer(),
                                               causalMask->sizeAt(2), causalMask->sizeAt(3), currentPosition),
                                              SD_FLOAT_TYPES);
                        NDArray::registerSpecialUse({causalMask}, {});
                    }
                } else {
                    NDArray::prepareSpecialUse({causalMask}, {causalMask});
                    BUILD_SINGLE_SELECTOR(causalMask->dataType(), updateCausalMaskLauncher,
                                          (stream, causalMask->specialBuffer(), currentPosition, causalMaskLen),
                                          SD_FLOAT_TYPES);
                    NDArray::registerSpecialUse({causalMask}, {causalMask});
                }
            }
            if (attnMaskReformat != nullptr && currentPosition >= 0 && currentPosition < attnMaskReformatLen) {
                NDArray::prepareSpecialUse({attnMaskReformat}, {attnMaskReformat});
                BUILD_SINGLE_SELECTOR(attnMaskReformat->dataType(), updateCausalMaskLauncher,
                                      (stream, attnMaskReformat->specialBuffer(), currentPosition, attnMaskReformatLen),
                                      SD_FLOAT_TYPES);
                NDArray::registerSpecialUse({attnMaskReformat}, {attnMaskReformat});
            }
            // Also unmask the attention mask (0/1 mask) for GGUF in-graph KV.
            // Skipped when it aliases the additive causal mask (see attnMaskAliasesCausal).
            if (!attnMaskAliasesCausal && currentPosition >= 0 && currentPosition < maxKvLen) {
                NDArray::prepareSpecialUse({attentionMask}, {attentionMask});
                BUILD_SINGLE_SELECTOR(attentionMask->dataType(), updateAttentionMaskLauncher,
                                      (stream, attentionMask->specialBuffer(), currentPosition, maxKvLen),
                                      SD_COMMON_TYPES);
                NDArray::registerSpecialUse({attentionMask}, {attentionMask});
            }
        }

        auto tWireEnd = stepTimingEnabled ? std::chrono::high_resolution_clock::now() : stepStart;

        // -- Step 2: Execute plan --
        // Use executeSteadyState() for the hot decode path. For step >= 4 in
        // REPLAYING phase, this eliminates ~200ms/step of CPU overhead (slot
        // scans, lifecycle checks, shape validation). For earlier steps or
        // pre-REPLAYING phase, it automatically falls back to full execute().
        //
        // ALL decode-loop-written ext inputs (embeddings, attn/causal/reformat masks,
        // position_ids, input_ids, position_offset, GDN/conv state, KV cache) are marked
        // VARIABLE - device-authoritative, never placeholder. This op's kernels write
        // them in-place and registerSpecialUse leaves the device buffer authoritative,
        // so performPreReplaySync respects actuality (isPrimaryActual) and skips H2D - a
        // forced H2D (placeholder behavior) would clobber the fresh device value with
        // stale host data. Staging D2D refreshes each into the captured graph every step.

        queuePreExecStateSamples(step, currentPosition);
        if (useSpeculative && proposedCount > 0) {
            // DEEP pre-verification snapshot: copy the recurrent state ext inputs
            // into DEDICATED owned arrays so a rerun can advance consumedCount rows
            // from the pre-step state instead of the post-verification state this
            // step's verify pass leaves in place. Gated on proposedCount > 0: with
            // no proposals the state commit happens inline (no rerun fires), so no
            // snapshot is consumed and the ext inputs already hold the authoritative
            // committed state. Called BEFORE the verification plan execution - the
            // snapshot is genuinely pre-verify.
            // With SELECT admitted for every row of this window, the commit selects
            // a checkpoint and never reruns, so the rerun-only snapshots are skipped.
            // On a frozen REPLAYING plan (continuation chunks / warm turns), the prefix
            // output slots already hold their fixed GPU buffers before Step 0 runs;
            // seed any null planOutputs entries so Step 0 admits SELECT without allocating
            // and copying ~154 MB of unused recurrent snapshots.
            if (config->mtpPrefixSelectMode == 2 && plan->getPlanPhase() == graph::PlanPhase::REPLAYING) {
                for (int s = 0; s < config->mtpPrefixGdnLayerCount; ++s) {
                    const int sIdx = config->mtpPrefixGdnOutputIndices[s];
                    if (sIdx >= 0 && sIdx < numPlanOutputs && planOutputs[sIdx] == nullptr) {
                        planOutputs[sIdx] = plan->getRequestedOutputArray(sIdx);
                    }
                }
                for (int s = 0; s < config->mtpPrefixConvLayerCount; ++s) {
                    const int sIdx = config->mtpPrefixConvOutputIndices[s];
                    if (sIdx >= 0 && sIdx < numPlanOutputs && planOutputs[sIdx] == nullptr) {
                        planOutputs[sIdx] = plan->getRequestedOutputArray(sIdx);
                    }
                }
            }
            selectAdmittedPreVerify = config->mtpPrefixSelectMode == 2
                && admitPrefixSelect(1 + proposedCount, false);
            if (!selectAdmittedPreVerify) {
                capturePreVerificationState();
                // Snapshot the complete verification write range. The W-wide verify
                // executes with activeWindow = 1 + proposedCount and therefore writes
                // the current row plus every draft row; omitting the final correction
                // row leaves stale K/V visible to a later prefix rerun.
                capturePreVerificationKvRows(currentPosition, 1 + proposedCount);
            }
        }
        // SEAM_WATCH Observation B (TARGET_EXT_READY): queue the post-preparation
        // ext-input reads immediately before the REAL target execution, after all
        // preparation (mask refill, ASL update) is complete.
        if (seamSlot != nullptr && seamPinnedTargetMask != nullptr) {
            NDArray* tMask = causalMask;
            NDArray* tIds = inputIds;
            NDArray* tAsl = (config->actualSequenceLengthExtIdx >= 0
                             && config->actualSequenceLengthExtIdx < numExtInputs)
                            ? extInputs[config->actualSequenceLengthExtIdx] : nullptr;
            seamSlot->activeWindow = config->activeWindow;
            seamSlot->windowMax = static_cast<int>(config->windowMax);
            seamSlot->currentPositionBase = currentPosition;
            seamSlot->proposedCount = proposedCount;
            seamSlot->maxPropose = maxPropose;
            seamSlot->remainingOutput = maxNewTokens - tokensGenerated;
            seamSlot->outputDraftCapacity = seamSlot->remainingOutput - 1;
            seamSlot->effectiveK = specK;
            if (tIds != nullptr && tIds->dataType() == DataType::INT64) {
                const int n = static_cast<int>(std::min<LongType>(8, tIds->lengthOf()));
                seamSlot->targetInputCount = n;
                sd::memory::CudaMemoryPool::memcpyAsync(seamPinnedInputIds, tIds->specialBuffer(),
                                static_cast<size_t>(n) * sizeof(LongType),
                                cudaMemcpyDeviceToHost, *stream);
            }
            if (tAsl != nullptr) {
                sd::memory::CudaMemoryPool::memcpyAsync(seamPinnedAsl, tAsl->specialBuffer(),
                                sizeof(LongType), cudaMemcpyDeviceToHost, *stream);
            }
            if (tMask != nullptr && tMask->rankOf() == 4) {
                const LongType cols = tMask->sizeAt(3);
                // Columns currentPosition-1 .. currentPosition+6 clamped, both rows.
                const LongType c0 = std::max<LongType>(0, currentPosition - 1);
                const int n = static_cast<int>(std::min<LongType>(4, cols - c0));
                seamSlot->targetMaskCol0 = c0;
                seamSlot->targetMaskCount = n;
                const size_t tsize = tMask->sizeOfT();
                for (int r = 0; r < 2 && r < tMask->sizeAt(2); r++) {
                    for (int c = 0; c < n; c++) {
                        sd::memory::CudaMemoryPool::memcpyAsync(
                            seamPinnedTargetMask + r * 4 + c,
                            static_cast<const char*>(tMask->specialBuffer())
                                + (static_cast<size_t>(r) * cols + c0 + c) * tsize,
                            tsize, cudaMemcpyDeviceToHost, *stream);
                    }
                }
            }
        }
        if (proposedCount > 0) p0.targetVerificationForwards++;
        if (pleWindowMode) {
            const int totalW = static_cast<int>(pleNgramArr->sizeAt(1));
            const int activeW = std::max(1, std::min<int>(config->activeWindow, totalW));
            NDArray::prepareSpecialUse({pleNgramArr}, {inputIds, pleDeviceParams.get()});
            updatePleNgramIdsWindowKernel<<<scalarUpdateDims.x, scalarUpdateDims.y, scalarUpdateDims.z, *stream>>>(
                inputIds->specialBuffer(),
                activeW,
                totalW,
                reinterpret_cast<const LongType*>(pleDeviceParams->specialBuffer()),
                pleNgramArr->specialBuffer(),
                config->pleNgramSize,
                config->pleHeadsPerNgram,
                config->pleEosTokenId);
            NDArray::registerSpecialUse({pleNgramArr}, {inputIds, pleDeviceParams.get()});
        }
        // A scalar step (or a speculative SELECT step whose partial accepts overwrite
        // stateIn from prefixOut[consumed-1]) whose replay applies each op exactly once
        // commits the GDN states in place (the ops write their state inputs); full-accept
        // speculative steps then skip the 151 MB GDN stateOut->stateIn copy completely.
        // Non-SELECT speculative steps and committed-state diagnostics keep the copy.
        const bool selectCanCommitInPlace = selectAdmittedPreVerify
            && config->actualSequenceLengthExtIdx >= 0
            && config->actualSequenceLengthExtIdx < numExtInputs
            && extInputs[config->actualSequenceLengthExtIdx] != nullptr;
        const bool inPlaceRecurrentCommit = recurrentCommitFlag != nullptr
            && (!(useSpeculative && proposedCount > 0) || selectCanCommitInPlace)
            && pinnedCommittedStateSamples == nullptr
            && plan->steadyStateFastPathReady();
        gdnRank1CommitActive = inPlaceRecurrentCommit
            && useSpeculative && proposedCount > 0
            && selectCanCommitInPlace
            && prefixSelectCache.gdnRank1Eligible
            && (1 + proposedCount) <= prefixSelectCache.gdnRank1MaxSteps;
        if (gdnRank1CommitActive) setRecurrentCommitFlag(2);
        else if (inPlaceRecurrentCommit) setRecurrentCommitFlag(1);
        const auto targetPhaseBefore = plan->getPlanPhase();
        const auto targetSettledBefore = decode::SettledSteps::before(plan);
        plan->bindRandomGenerator(planRandomGenerator);
        Status planStatus = plan->executeSteadyState(
            extInputs, numExtInputs,
            planOutputs, numPlanOutputs,
            reinterpret_cast<void*>(const_cast<cudaStream_t*>(stream)),
            planDeliveryAt(step));
        settledSteps.after(plan, targetSettledBefore);
        if (gdnRank1CommitActive || inPlaceRecurrentCommit) setRecurrentCommitFlag(0);
        const auto targetPhaseAfter = plan->getPlanPhase();
        if (targetPhaseBefore != targetPhaseAfter) p0.planPhaseTransitions++;
        if (targetPhaseAfter == graph::PlanPhase::REPLAYING) p0.planReplayForwards++;
        else p0.planWarmupForwards++;

        // Validate plan output every step - these are O(1) pointer/flag checks,
        // negligible cost compared to the plan execution itself.
        std::string planFailureDetail;
        if (planStatus != Status::OK) planFailureDetail = nestedPlanFailureDetail();
        REQUIRE_TRUE(planStatus == Status::OK, 0,
                     "%s [autoregressive_decode nested plan step=%d, status=%s (%d), "
                     "frozen=%d, numExt=%d, numOutputs=%d]",
                     planFailureDetail.c_str(), step,
                     graph::dsp::dspStatusName(planStatus), static_cast<int>(planStatus),
                     plan->isShapesFrozen() ? 1 : 0,
                     numExtInputs, numPlanOutputs);

        REQUIRE_TRUE(config->logitsOutputIdx >= 0 && config->logitsOutputIdx < numPlanOutputs, 0,
                     "autoregressive_decode: logitsOutputIdx=%d out of range [0,%d) at step %d. "
                     "The plan has fewer outputs than expected or logitsOutputIdx was not set.",
                     config->logitsOutputIdx, numPlanOutputs, step);
        REQUIRE_TRUE(planOutputs[config->logitsOutputIdx] != nullptr, 0,
                     "autoregressive_decode: logits output NDArray* is null at step %d (idx=%d). "
                     "Plan returned OK but did not populate the logits output slot.",
                     step, config->logitsOutputIdx);

        {
            NDArray* logitsArr = planOutputs[config->logitsOutputIdx];
            auto* logitsDb = logitsArr->dataBuffer();
            REQUIRE_TRUE(logitsDb != nullptr, 0,
                         "autoregressive_decode: logits DataBuffer is null at step %d. "
                         "Output array exists but has no backing buffer - likely a stale slot.",
                         step);
            REQUIRE_TRUE(!logitsDb->isClosed(), 0,
                         "autoregressive_decode: logits DataBuffer is CLOSED at step %d. "
                         "The plan reused a freed buffer - stale slot reuse bug.",
                         step);
            REQUIRE_TRUE(logitsArr->specialBuffer() != nullptr, 0,
                         "autoregressive_decode: logits specialBuffer (device ptr) is null at step %d. "
                         "Buffer exists but has no device allocation - missing syncToDevice or stale buffer.",
                         step);
        }

        if (pinnedPlanOutputSamples != nullptr && step < 2) {
            const size_t sampleCount =
                static_cast<size_t>(numPlanOutputs) * PLAN_OUTPUT_FP_SAMPLES;
            std::fill(pinnedPlanOutputSamples, pinnedPlanOutputSamples + sampleCount, 0ULL);
            std::fill(planOutputBytes.begin(), planOutputBytes.end(), 0);
            std::fill(planOutputDevicePtrs.begin(), planOutputDevicePtrs.end(), nullptr);

            for (int outputIdx = 0; outputIdx < numPlanOutputs; outputIdx++) {
                NDArray* output = planOutputs[outputIdx];
                auto* db = output != nullptr ? output->dataBuffer() : nullptr;
                if (db == nullptr || !db->isValid() || db->isClosed() || db->special() == nullptr) {
                    continue;
                }

                const size_t bytes = db->getLenInBytes();
                if (bytes == 0) continue;
                planOutputBytes[outputIdx] = bytes;
                planOutputDevicePtrs[outputIdx] = db->special();

                const size_t sampleWidth = std::min(sizeof(uint64_t), bytes);
                const size_t maxOffset = bytes - sampleWidth;
                for (int sample = 0; sample < PLAN_OUTPUT_FP_SAMPLES; sample++) {
                    const size_t offset =
                        maxOffset * static_cast<size_t>(sample) /
                        static_cast<size_t>(PLAN_OUTPUT_FP_SAMPLES - 1);
                    sd::memory::CudaMemoryPool::memcpyAsync(
                        &pinnedPlanOutputSamples[
                            static_cast<size_t>(outputIdx) * PLAN_OUTPUT_FP_SAMPLES + sample],
                        static_cast<const char*>(db->special()) + offset,
                        sampleWidth, cudaMemcpyDeviceToHost, *stream);
                }
            }
        }

        auto emitPlanOutputFingerprints = [&]() {
            if (pinnedPlanOutputSamples == nullptr || step >= 2) return;
            for (int outputIdx = 0; outputIdx < numPlanOutputs; outputIdx++) {
                const uint64_t* samples =
                    pinnedPlanOutputSamples +
                    static_cast<size_t>(outputIdx) * PLAN_OUTPUT_FP_SAMPLES;
                uint64_t hash = 1469598103934665603ULL;
                for (int sample = 0; sample < PLAN_OUTPUT_FP_SAMPLES; sample++) {
                    hash ^= samples[sample];
                    hash *= 1099511628211ULL;
                }
                hash ^= static_cast<uint64_t>(planOutputBytes[outputIdx]);
                hash *= 1099511628211ULL;
                NDArray* output = planOutputs[outputIdx];
                DSP_DIAG(
                    KV_CACHE,
                    "PLAN_OUTPUT_FP invocation=%lld step=%d idx=%d role=%s dtype=%d "
                    "length=%lld bytes=%zu device=%p hash=%016llx "
                    "samples=[%016llx,%016llx,%016llx,%016llx]",
                    static_cast<long long>(planOutputFingerprintInvocation), step, outputIdx,
                    outputIdx == config->logitsOutputIdx ? "logits" : "state",
                    output != nullptr ? static_cast<int>(output->dataType()) : -1,
                    output != nullptr ? static_cast<long long>(output->lengthOf()) : 0LL,
                    planOutputBytes[outputIdx], planOutputDevicePtrs[outputIdx],
                    static_cast<unsigned long long>(hash),
                    static_cast<unsigned long long>(samples[0]),
                    static_cast<unsigned long long>(samples[1]),
                    static_cast<unsigned long long>(samples[2]),
                    static_cast<unsigned long long>(samples[3]));
            }
        };

        // NOTE: Do NOT call plan->setShapesFrozen(true) here.
        // The plan auto-seals during its first executeSteadyState() call
        // (which falls back to execute() for the warmup steps), setting
        // shapesFrozen=true and triggering Triton compilation. Calling
        // setShapesFrozen manually after execution violates the plan lifecycle
        // (executeCount > 0) and would skip the warmup/capture phase.
        // Auto-seal handles the transition correctly.

        auto tPlanEnd = stepTimingEnabled ? std::chrono::high_resolution_clock::now() : stepStart;

        // -- Step 2b: GDN/conv recurrent state feedback --
        // Copy state outputs back to ext inputs for the next decode step.
        // Critical for hybrid architectures (e.g. Qwen with GDN layers).
        // Without this, GDN layers see frozen state from warmup and degenerate.
        //
        // CRITICAL: Use explicit cudaMemcpyAsync on the DECODE LOOP's stream,
        // NOT assign(). assign() uses the array's LaunchContext stream which may
        // differ from the plan execution stream (ctx->dspStream vs LC default).
        // This caused a stream ordering race: assign's memcpy ran on the LC
        // default stream while the next plan->execute() read ext inputs on the
        // DSP stream, with no event synchronization between them.
        //
        // Both plan outputs and ext inputs are always C-contiguous [B,H,D_k,D_v]
        // with same type/length (guaranteed by gated_delta_rule op shape function),
        // so raw memcpy is safe and avoids the stream mismatch entirely.
        // One launch for the step's state copies (stream-ordered like the copies it
        // replaces; byte-exact).
        auto launchStateCommitCopies = [&](const std::vector<NDArray*>& dsts,
                                           const std::vector<NDArray*>& srcs) {
            if (dsts.empty()) return;
            NDArray::prepareSpecialUse(dsts, srcs);
            const dim3 dims = getLaunchDims("state_commit_copy");
            for (size_t begin = 0; begin < dsts.size(); begin += kStateCommitCopyMax) {
                StateCommitCopyBatch batch{};
                batch.count = static_cast<int>(std::min<size_t>(kStateCommitCopyMax, dsts.size() - begin));
                for (int i = 0; i < batch.count; i++) {
                    NDArray* src = srcs[begin + i];
                    NDArray* dst = dsts[begin + i];
                    batch.src[i] = src->specialBuffer();
                    batch.dst[i] = dst->specialBuffer();
                    batch.bytes[i] = static_cast<unsigned long long>(src->lengthOf()) * src->sizeOfT();
                    p0.stateCommitBytes += static_cast<std::uint64_t>(batch.bytes[i]);
                }
                stateCommitCopyKernel<<<dim3(dims.x, batch.count), dims.y, 0, *stream>>>(batch);
                // Launch errors only: the commit stays asynchronous (the host waits for the
                // token, not for these copies; stream order completes them before the next replay).
                const cudaError_t launchErr = cudaGetLastError();
                if (launchErr != cudaSuccess) {
                    THROW_EXCEPTION((std::string("stateCommitCopyKernel launch failed: ")
                                     + cudaGetErrorString(launchErr)).c_str());
                }
            }
            NDArray::registerSpecialUse(dsts, srcs);
        };
        auto launchGdnRank1Commit = [&](int numSteps) {
            if (!prefixSelectCache.gdnRank1Eligible || prefixSelectCache.gdnCount <= 0 || numSteps <= 0) return;
            REQUIRE_TRUE(numSteps <= prefixSelectCache.gdnRank1MaxSteps, 0,
                "autoregressive_decode: GDN rank-1 commit numSteps=%d exceeds maxSteps=%d",
                numSteps, prefixSelectCache.gdnRank1MaxSteps);
            NDArray::prepareSpecialUse(prefixSelectCache.gdnDst, prefixSelectCache.gdnSrc);
            GdnRank1CommitBatch batch{};
            batch.count = prefixSelectCache.gdnCount;
            batch.H = prefixSelectCache.gdnH;
            batch.Dk = prefixSelectCache.gdnDk;
            batch.Dv = prefixSelectCache.gdnDv;
            batch.recordFloats = prefixSelectCache.gdnRank1RecordFloats;
            batch.numSteps = numSteps;
            for (int i = 0; i < batch.count; ++i) {
                batch.rank1Log[i] = static_cast<const float*>(prefixSelectCache.gdnSrc[i]->specialBuffer());
                batch.stateIn[i] = static_cast<float*>(prefixSelectCache.gdnDst[i]->specialBuffer());
            }
            const bool useVec4WarpPath = ((batch.Dv & 3) == 0) && ((batch.Dv >> 2) <= 32);
            const unsigned int blockThreads = useVec4WarpPath
                ? 256u
                : std::min<unsigned int>(256u, static_cast<unsigned int>(((batch.Dv + 31) / 32) * 32));
            const int sKAligned = (numSteps * batch.Dk + 3) & ~3;
            const size_t smemBytes = static_cast<size_t>(
                kGdnRank1MaxSteps + sKAligned + numSteps * batch.Dv) * sizeof(float);
            gdnApplyRank1CommitBatchKernel<<<dim3(static_cast<unsigned int>(batch.H),
                                                  static_cast<unsigned int>(batch.count)),
                                             blockThreads, smemBytes, *stream>>>(batch);
            const cudaError_t r1Err = cudaGetLastError();
            REQUIRE_TRUE(r1Err == cudaSuccess, 0,
                "autoregressive_decode: gdnApplyRank1CommitBatchKernel failed (layers=%d, steps=%d): %s",
                batch.count, numSteps, cudaGetErrorString(r1Err));
            NDArray::registerSpecialUse(prefixSelectCache.gdnDst, prefixSelectCache.gdnSrc);
        };
        auto commitRecurrentState = [&]() {
            if (selectStateCommittedThisStep) {
                // The selected-state commit already wrote the live
                // recurrent ext inputs for exactly the consumed prefix. The plan
                // outputs still hold the post-verification full-window state
                // (including the rejected suffix), so copying GDN/conv here would
                // overwrite the selection. Still commit any causal-masked non-prefix
                // states (e.g. QSA indexer caches past_qsa_k_cache.*) that do not
                // participate in prefix rollback.
                if (!nonPrefixConvPairs.empty() && config->convStateExtIndices != nullptr
                    && config->convStateOutputIndices != nullptr) {
                    std::vector<NDArray*> qsaSrc;
                    std::vector<NDArray*> qsaDst;
                    qsaSrc.reserve(nonPrefixConvPairs.size());
                    qsaDst.reserve(nonPrefixConvPairs.size());
                    for (int s : nonPrefixConvPairs) {
                        int outIdx = config->convStateOutputIndices[s];
                        int extIdx = config->convStateExtIndices[s];
                        REQUIRE_TRUE(outIdx >= 0 && outIdx < numPlanOutputs && planOutputs[outIdx] != nullptr,
                                     0, "autoregressive_decode: non-prefix state commit (pair %d) has invalid output %d",
                                     s, outIdx);
                        REQUIRE_TRUE(extIdx >= 0 && extIdx < numExtInputs && extInputs[extIdx] != nullptr,
                                     0, "autoregressive_decode: non-prefix state commit (pair %d) has invalid ext %d",
                                     s, extIdx);
                        qsaSrc.push_back(planOutputs[outIdx]);
                        qsaDst.push_back(extInputs[extIdx]);
                    }
                    launchStateCommitCopies(qsaDst, qsaSrc);
                }
                return;
            }
            if (gdnRank1CommitActive) {
                // Full-accept rank-1 commit: verify ran read-only on stateIn and recorded
                // compact rank-1 updates in prefixOut; apply all consumedCount steps in-place.
                launchGdnRank1Commit(gdnRank1PendingSteps);
                p0.stateCommitBytes += prefixSelectCache.gdnExpectedBytes;
            }
            std::vector<NDArray*> commitSrc;
            std::vector<NDArray*> commitDst;
            // In place: the GDN ops already wrote their state inputs this step.
            if (!inPlaceRecurrentCommit && config->numGdnStatePairs > 0 && config->gdnStateExtIndices != nullptr
                && config->gdnStateOutputIndices != nullptr) {
                for (int s = 0; s < config->numGdnStatePairs; s++) {
                    int outIdx = config->gdnStateOutputIndices[s];
                    int extIdx = config->gdnStateExtIndices[s];
                    // Fail closed: a malformed plan/config must not silently skip the
                    // recurrent-state commit. A silent skip here leaves stale GDN state
                    // live into the next decode step with no diagnostic trail at all.
                    REQUIRE_TRUE(outIdx >= 0 && outIdx < numPlanOutputs && planOutputs[outIdx] != nullptr,
                                 0, "autoregressive_decode: GDN state commit (pair %d) has invalid/null plan output index %d (numPlanOutputs=%d)",
                                 s, outIdx, numPlanOutputs);
                    REQUIRE_TRUE(extIdx >= 0 && extIdx < numExtInputs && extInputs[extIdx] != nullptr,
                                 0, "autoregressive_decode: GDN state commit (pair %d) has invalid/null ext input index %d (numExtInputs=%d)",
                                 s, extIdx, numExtInputs);
                    NDArray* src = planOutputs[outIdx];
                    NDArray* dst = extInputs[extIdx];
                    REQUIRE_TRUE(src->lengthOf() == dst->lengthOf(), 0,
                                 "autoregressive_decode: GDN state commit (pair %d) length mismatch: planOutput[%d].length=%lld vs extInput[%d].length=%lld",
                                 s, outIdx, static_cast<long long>(src->lengthOf()), extIdx, static_cast<long long>(dst->lengthOf()));
                    REQUIRE_TRUE(src->dataType() == dst->dataType(), 0,
                                 "autoregressive_decode: GDN state commit (pair %d) dtype mismatch: planOutput[%d].dtype=%s vs extInput[%d].dtype=%s",
                                 s, outIdx, DataTypeUtils::asString(src->dataType()).c_str(),
                                 extIdx, DataTypeUtils::asString(dst->dataType()).c_str());
                    // Batched below via launchStateCommitCopies (one kernel launch for every
                    // GDN+conv pair this step) rather than copied inline here.
                    commitSrc.push_back(src);
                    commitDst.push_back(dst);
                }
            }
            if (config->numConvStatePairs > 0 && config->convStateExtIndices != nullptr
                && config->convStateOutputIndices != nullptr) {
                for (int s = 0; s < config->numConvStatePairs; s++) {
                    int outIdx = config->convStateOutputIndices[s];
                    if (outIdx == -2) {
                        // Round 155B: In-place caller-owned QSA indexer K-cache updated directly
                        // inside dsa_lightning_indexer (iArg(1) == 1); skip redundant D2D copy-back.
                        continue;
                    }
                    int extIdx = config->convStateExtIndices[s];
                    // Fail closed: same reasoning as the GDN loop above -- a silent skip
                    // would leave stale short-conv state live into the next decode step.
                    REQUIRE_TRUE(outIdx >= 0 && outIdx < numPlanOutputs && planOutputs[outIdx] != nullptr,
                                 0, "autoregressive_decode: conv state commit (pair %d) has invalid/null plan output index %d (numPlanOutputs=%d)",
                                 s, outIdx, numPlanOutputs);
                    REQUIRE_TRUE(extIdx >= 0 && extIdx < numExtInputs && extInputs[extIdx] != nullptr,
                                 0, "autoregressive_decode: conv state commit (pair %d) has invalid/null ext input index %d (numExtInputs=%d)",
                                 s, extIdx, numExtInputs);
                    NDArray* src = planOutputs[outIdx];
                    NDArray* dst = extInputs[extIdx];
                    REQUIRE_TRUE(src->lengthOf() == dst->lengthOf(), 0,
                                 "autoregressive_decode: conv state commit (pair %d) length mismatch: planOutput[%d].length=%lld vs extInput[%d].length=%lld",
                                 s, outIdx, static_cast<long long>(src->lengthOf()), extIdx, static_cast<long long>(dst->lengthOf()));
                    REQUIRE_TRUE(src->dataType() == dst->dataType(), 0,
                                 "autoregressive_decode: conv state commit (pair %d) dtype mismatch: planOutput[%d].dtype=%s vs extInput[%d].dtype=%s",
                                 s, outIdx, DataTypeUtils::asString(src->dataType()).c_str(),
                                 extIdx, DataTypeUtils::asString(dst->dataType()).c_str());
                    // Batched below via launchStateCommitCopies, same as the GDN loop above.
                    commitSrc.push_back(src);
                    commitDst.push_back(dst);
                }
            }
            launchStateCommitCopies(commitDst, commitSrc);
        };
        // ADR 0106 Phase 2 (accepted-prefix state commit): on proposing steps the
        // verification forward advanced recurrent state through ALL proposed rows
        // (actual_sequence_length = 1 + proposedCount). Committing that state before
        // acceptance is known would poison the next step whenever a draft is
        // rejected. Defer the commit to the speculative accept block, which re-runs
        // the plan with the accepted prefix on partial acceptance before committing.
        const bool deferStateCommit = (useSpeculative && proposedCount > 0);
        // A non-deferred step always takes the scalar path, where nothing before
        // the next plan execution reads the recurrent inputs. Its commit (~150 MB
        // of D2D copies on Qwen3.6-27B) is therefore queued after the token
        // readback, and the host waits only for the token: its stop check and
        // next-step setup overlap the copies, which stream order still completes
        // before the next replay. With committed-state sampling (diagnostics) the
        // commit stays here and the step syncs the whole stream as before.
        const bool commitAfterTokenReadback = !deferStateCommit && pinnedCommittedStateSamples == nullptr
                                              && tokenReady.event != nullptr;
        if (!deferStateCommit && !commitAfterTokenReadback) {
            commitRecurrentState();
            queueCommittedStateSamples(step, currentPosition + 1, false);
        }

        // -- Step 3: Token sampling --
        // Get logits from plan output at config->logitsOutputIdx
        NDArray* logitsOutput = planOutputs[config->logitsOutputIdx];

        // Validate logits rank before accessing shape dimensions.
        // Expected: rank 2 [batch, vocabSize] or rank 3 [batch, seqLen, vocabSize].
        // A rank-0 (scalar) output means the plan returned a wrong/stale output slot.
        auto logitsRank = logitsOutput->rankOf();
        REQUIRE_TRUE(logitsRank >= 2 && logitsRank <= 3, 0,
                     "autoregressive_decode: logitsOutput rank is %lld (expected 2 or 3) at step %d. "
                     "lengthOf=%lld, logitsOutputIdx=%d, numPlanOutputs=%d. "
                     "The plan output at this index is not logits - check logitsOutputIdx mapping.",
                     (long long)logitsRank, step,
                     (long long)logitsOutput->lengthOf(),
                     config->logitsOutputIdx, numPlanOutputs);

        // logitsOutput shape: [batch, seqLen, vocabSize] (rank 3) or [batch, vocabSize] (rank 2)
        // For rank 3: decode steps have seqLen=1 -> [1, 1, vocabSize], prefill -> [1, N, vocabSize]
        // For rank 2: always [batch, vocabSize] - treat as seqLen=1
        LongType logitsSeqLen;
        LongType logitsVocab;
        if (logitsRank == 3) {
            logitsSeqLen = logitsOutput->sizeAt(1);
            logitsVocab = logitsOutput->sizeAt(2);
        } else {
            // rank 2: [batch, vocabSize]
            logitsSeqLen = 1;
            logitsVocab = logitsOutput->sizeAt(1);
        }

        // Get pointer to last-position logits (already on device)
        NDArray::prepareSpecialUse({sampledToken}, {logitsOutput});

        REQUIRE_TRUE(logitsVocab > 0, 0,
                     "autoregressive_decode: logits vocab dimension is 0 at step %d. "
                     "Cannot perform token selection on empty vocabulary.",
                     step);

        // -- ADR 0106 Phase 2 speculative path OR Phase 1 scalar path ------------
        //
        // SPECULATIVE (useSpeculative && proposedCount > 0):
        //   Run argmaxMultiRowLauncher over all (1+proposedCount) rows of logits,
        //   then D2H-sync to get all argmax values on the host. Apply the lossless
        //   accept rule: accept argmax[0] always; accept argmax[i] for i=1..p iff
        //   argmax[i-1] == draftIds[i-1] (i.e. the target agreed with our proposal
        //   at position i-1). Emit all accepted tokens as a batch.
        //
        // SCALAR (everything else): same W=1 path as Phase 1, completely unchanged.

        if (useSpeculative && proposedCount > 0 && logitsRank == 3) {
            // -- Speculative multi-row argmax --------------------------------------
            // logitsOutput shape: [1, W_max, vocab]. Rows 0..proposedCount are the
            // active positions filled by this step's forward (activeWindow=1+proposedCount).
            int numRows = 1 + proposedCount;
            // The contiguous device ptr for rows 0..numRows-1 is logitsOutput->specialBuffer()
            // (batch=1, so offset 0 IS row 0). Rows are stride-vocabVocab apart (contiguous).
            // The same kernel writes per-row NaN flags so
            // EVERY active verification row is validity-checked at the
            // acceptance boundary — including a fully accepted batch, where
            // the rerun/recovery guard never executes.
            // Writes rows [0, numRows) of [specK + 1]; the remaining slots hold the committed sequence: read AND write.
            NDArray::prepareSpecialUse({specArgmaxDevice, specValidityDevice},
                                       {logitsOutput, specArgmaxDevice, specValidityDevice});
            BUILD_SINGLE_SELECTOR(logitsOutput->dataType(), argmaxMultiRowLauncher,
                                  (stream, logitsOutput->specialBuffer(),
                                   specArgmaxDevice->specialBuffer(),
                                   static_cast<LongType>(numRows),
                                   logitsVocab,
                                   specValidityDevice->specialBuffer(),
                                   context),
                                  SD_FLOAT_TYPES);
            NDArray::registerSpecialUse({specArgmaxDevice, specValidityDevice},
                                        {logitsOutput, specArgmaxDevice, specValidityDevice});
            // A drafter must share the target's vocabulary: its ids are fed back into the target window and compared
            // / divided against the target's distribution.
            REQUIRE_TRUE(!useDraft || draftVocab == logitsVocab, 0,
                         "autoregressive_decode: the draft-model vocabulary (%lld) differs from the target vocabulary "
                         "(%lld) at step %d; a draft model must share the target tokenizer",
                         (long long)draftVocab, (long long)logitsVocab, step);
            // Sampled decode: the speculative-sampling verdict replaces the argmax rows with the verified tokens
            // BEFORE they are read back (the validity flags above still come from the raw logits).
            if (sampledSpec) {
                sampledVerifyEnqueue(logitsOutput, proposedCount, step, draftIds);
            }
            // EMIT_LOGITS: fingerprints of the verification rows, taken before any
            // rerun re-executes the plan over the same output buffers.
            const bool emitLogitsDiag = DSP_DIAG_ENABLED(VERIFY);
            std::vector<unsigned long long> verifyRowHashes;
            unsigned long long rerunLogitsHash = 0;
            bool rerunRow0Hashed = false;
            if (emitLogitsDiag) {
                for (int r = 0; r < numRows; r++) {
                    verifyRowHashes.push_back(logitsRowHash(stream, logitsOutput->dataType(),
                        static_cast<const char*>(logitsOutput->specialBuffer())
                            + static_cast<size_t>(r) * logitsVocab * logitsOutput->sizeOfT(),
                        logitsVocab));
                }
            }

            // D2H: target rows and MTP drafts share the acceptance path's
            // existing synchronization. No predictor-side host boundary is added.
            LongType* argmaxDst = pinnedArgmax ? pinnedArgmax : stackArgmax;
            sd::memory::CudaMemoryPool::memcpyAsync(argmaxDst, specArgmaxDevice->specialBuffer(),
                            numRows * sizeof(LongType), cudaMemcpyDeviceToHost, *stream);
            LongType* validityDst = pinnedValidity ? pinnedValidity : stackValidity;
            sd::memory::CudaMemoryPool::memcpyAsync(validityDst, specValidityDevice->specialBuffer(),
                            numRows * sizeof(LongType), cudaMemcpyDeviceToHost, *stream);
            LongType* mtpDraftDst = pinnedDraftIds ? pinnedDraftIds : stackDraftIds;
            if (useMtp || useDraft || useDflash) {
                sd::memory::CudaMemoryPool::memcpyAsync(mtpDraftDst, mtpDraftDevice->specialBuffer(),
                                proposedCount * sizeof(LongType),
                                cudaMemcpyDeviceToHost, *stream);
            }

            // Gated diagnostic D2H (rides the existing sync below - no new sync
            // points): sample the first 4 logits of rows 0 and 1 so kernel-path
            // numeric drift between the W-wide verification forward and the W=1
            // sequential forward is observable at value level, not just argmax.
            float specLogitsSample[8] = {};
            if (DSP_DIAG_ENABLED(KV_CACHE) && logitsVocab >= 4 && numRows >= 2
                    && logitsOutput->dataType() == DataType::FLOAT32) {
                const char* lgBase = static_cast<const char*>(logitsOutput->specialBuffer());
                size_t lgRow = static_cast<size_t>(logitsVocab) * logitsOutput->sizeOfT();
                sd::memory::CudaMemoryPool::memcpyAsync(specLogitsSample, lgBase, 4 * logitsOutput->sizeOfT(),
                                cudaMemcpyDeviceToHost, *stream);
                sd::memory::CudaMemoryPool::memcpyAsync(specLogitsSample + 4, lgBase + lgRow,
                                4 * logitsOutput->sizeOfT(),
                                cudaMemcpyDeviceToHost, *stream);
            }

            // Keep every target input at this verification step until acceptance is
            // known. A partial acceptance re-executes the target with a shorter
            // actual_sequence_length; advancing masks/positions before that re-run
            // makes it observe next-step inputs and corrupts the committed state.
            // The CPU helper already follows this ordering.
            LongType basePosition = currentPosition;

            // -- D2H sync: wait for the existing async argmax/draft copies --
            p0.hostWaitBoundaries++;
            p0.hostReadbackBytes += static_cast<std::uint64_t>(numRows * sizeof(LongType) * 2
                                                               + proposedCount * sizeof(LongType));
            // The acceptance decision consumes the
            // argmax, validity, and draft readbacks - they are only trustworthy
            // after a SUCCESSFUL synchronization, regardless of whether tensor
            // capture is enabled. syncForHostRead is stream-scoped and throws
            // with the CUDA cause on failure; capture is rejected at entry.
            //
            // (R's alternative here checked a pre-existing `acceptanceSync` status
            // code instead of calling a new sync, to avoid syncing from inside a
            // capture-only branch. That variable is never set anywhere in this
            // merged file — its producer lived in a part of R's capture-only
            // restructuring that this merge did not carry over — so taking it
            // verbatim would not compile. syncForHostRead already rejects capture
            // at entry and throws with the CUDA cause on failure, which is the
            // same fail-closed guarantee R's comment was after.)
            plan->noteHostWait();
            sd::DebugHelper::syncForHostRead(stream, "autoregressive_decode: speculative acceptance readback");
            auto tAcceptanceSynced = stepTimingEnabled ? std::chrono::high_resolution_clock::now() : stepStart;
            // SEAM_WATCH Observation C: fill the decision fields now - the
            // acceptance sync completed all queued pinned reads (A + B) too.
            if (seamSlot != nullptr) {
                seamSlot->armed = true;
                const int nd = std::min(proposedCount, 8);
                for (int i = 0; i < nd; i++) seamSlot->draftIds[i] = draftIds[i];
                const int na = std::min(numRows, 8);
                for (int i = 0; i < na && i < 8; i++) seamSlot->argmaxRows[i] = argmaxDst[i];
                for (int i = 0; i < 4; i++) seamSlot->logitsRow0Top[i] = specLogitsSample[i];
                seamSlot->targetInputCount = seamSlot->targetInputCount > 0
                    ? seamSlot->targetInputCount : 0;
                if (seamPinnedInputIds != nullptr) {
                    for (int i = 0; i < seamSlot->targetInputCount && i < 8; i++) {
                        seamSlot->targetInputIds[i] = seamPinnedInputIds[i];
                    }
                }
                if (seamPinnedAsl != nullptr) seamSlot->deviceAsl = seamPinnedAsl[0];
                if (seamPinnedTargetMask != nullptr) {
                    for (int i = 0; i < 8; i++) seamSlot->targetMaskCols[i] = seamPinnedTargetMask[i];
                }
                if (seamPinnedPredTok != nullptr) seamSlot->predTok = seamPinnedPredTok[0];
                if (seamPinnedPredRope != nullptr) seamSlot->predRope = seamPinnedPredRope[0];
                if (seamPinnedPredCache != nullptr) seamSlot->predCache = seamPinnedPredCache[0];
                if (seamPinnedPredMask != nullptr) {
                    seamSlot->predMaskCol0 = seamPredMaskCol0;
                    seamSlot->predMaskCount = seamPredMaskCount;
                    for (int i = 0; i < seamPredMaskCount && i < 6; i++) {
                        seamSlot->predMaskCols[i] = seamPinnedPredMask[i];
                    }
                }
                // acceptedDrafts filled by the accept rule just below; provisional
                // consumedCount likewise. The final fill happens at Observation D.
            }
            if (captureMtpInputs) {
                tensorDiagnostics.drainTensorSnapshots(reinterpret_cast<void*>(*stream));
            }
            emitCommittedStateSamples(step - 1);
            emitPreExecStateSamples(step);
            dumpStepInputSlices("spec", step, basePosition);
            emitPlanOutputFingerprints();
            if (kvSelfRowAfterBuf != nullptr && kvSelfRowAfterPos >= 0) {
                const LongType heads = kvSelfRowAfterBuf->sizeAt(2);
                const LongType dim = kvSelfRowAfterBuf->sizeAt(3);
                const LongType rowElems = heads * dim;
                const void* rowPtr = static_cast<const char*>(kvSelfRowAfterBuf->specialBuffer())
                                     + kvSelfRowAfterPos * rowElems * kvSelfRowAfterBuf->sizeOfT();
                std::vector<uint8_t> raw(4 * kvSelfRowAfterBuf->sizeOfT());
                sd::memory::CudaMemoryPool::memcpyAsync(raw.data(), rowPtr, raw.size(),
                                cudaMemcpyDeviceToHost, *stream);
                plan->noteHostWait();
                sd::DebugHelper::syncForHostRead(stream, "autoregressive_decode: MTP KV self-row after probe");
                float kAfter[4] = {};
                if (kvSelfRowAfterBuf->dataType() == DataType::FLOAT32) {
                    std::memcpy(kAfter, raw.data(), 16);
                } else {
                    for (int i = 0; i < 4; i++) {
                        unsigned h = raw[i * 2] | (raw[i * 2 + 1] << 8);
                        unsigned sign = (h >> 15) & 1u, exp = (h >> 10) & 0x1Fu, man = h & 0x3FFu;
                        float v = exp == 0 ? (man == 0 ? 0.0f : std::ldexp((float)man, -24))
                                  : exp == 0x1F ? std::numeric_limits<float>::quiet_NaN()
                                  : std::ldexp(1.0f + man / 1024.0f, (int)exp - 15);
                        kAfter[i] = sign ? -v : v;
                    }
                }
                DSP_DIAG(KV_CACHE,
                         "MTP_KV_SELFROW_AFTER pos=%lld after=[%.4f,%.4f,%.4f,%.4f]",
                         (long long)kvSelfRowAfterPos, kAfter[0], kAfter[1], kAfter[2], kAfter[3]);
                kvSelfRowAfterBuf = nullptr;
                kvSelfRowAfterPos = -1;
            }
            if (useMtp || useDraft || useDflash) {
                std::copy(mtpDraftDst, mtpDraftDst + proposedCount, draftIds);
            }
            if (useMtp && DSP_DIAG_ENABLED(KV_CACHE)) {
                // Chain-probe drain: samples were queued on the exec stream during
                // each executeMtpCuda; the synchronize above completed them.
                for (int cp = 0; cp < mtpChainSampled; cp++) {
                    DSP_DIAG(KV_CACHE,
                             "MTP_CHAIN_PROBE step=%d slot=%d tok=%lld dtype=%d bytes=%zu "
                             "carryInBits=[%016llx,%016llx] hidOutBits=[%016llx,%016llx]",
                             step, cp, (long long)mtpChainTok[cp],
                             static_cast<int>(config->mtpTargetHidden->dataType()), mtpChainSampleBytes[cp],
                             (unsigned long long)mtpChainCarryIn[cp][0], (unsigned long long)mtpChainCarryIn[cp][1],
                             (unsigned long long)mtpChainHidOut[cp][0], (unsigned long long)mtpChainHidOut[cp][1]);
                }
                mtpChainSampled = 0;
            }

            // -- Apply lossless accept rule -----------------------------------------
            // Input row i contains draftIds[i - 1] for i > 0, so target logits row i
            // predicts the token after that input. Therefore row 0 validates draft 0,
            // row 1 validates draft 1, etc. On the first mismatch at j, emit accepted
            // drafts [0,j) followed by target argmax[j] as the correction token. If
            // every draft matches, argmax[proposedCount] is the bonus token.
            // Snapshot raw target argmaxes before the emission rewrite below -
            // consumed by the gated KV_CACHE diagnostic event (host data already
            // synced by the D2H above; no additional synchronization).
            LongType argmaxRaw[8] = {};
            if (DSP_DIAG_ENABLED(KV_CACHE)) {
                for (int i = 0; i < 8 && i <= proposedCount; i++) argmaxRaw[i] = argmaxDst[i];
            }

            // VERIFIER VALIDITY GATE: every ACTIVE row
            // whose result feeds an acceptance decision or an emitted token
            // must be NaN-free. The old multi-row kernel returned token 0 for
            // an all-NaN row (never-replaced init), so an invalid bonus row
            // could reach emission through a fully accepted batch, where the
            // rerun/recovery guard never runs. This gate closes that path;
            // it runs BEFORE any acceptance decision, state commit, callback,
            // or metric. Rows beyond the active prefix (physical padding) are
            // NOT validated — padding never feeds acceptance.
            {
                bool anyInvalid = false;
                int firstInvalidRow = -1;
                for (int r = 0; r < numRows; r++) {
                    // NaN only: a NO-CANDIDATE row (kArgmaxRowNoCandidate) is a
                    // terminal only when it is EMITTED - rows past the committed
                    // prefix are conditioned on rejected drafts. The emitted-row
                    // gate runs on the FINALIZED emission below.
                    if (validityDst[r] == kArgmaxRowNaN) { anyInvalid = true; firstInvalidRow = r; break; }
                }
                REQUIRE_TRUE(!anyInvalid, 0,
                             "autoregressive_decode: SPEC VERIFY VALIDITY GUARD step=%d "
                             "rows=%d proposed=%d - verification logits row %d contains "
                             "NaN; refusing to accept or emit from invalid results "
                             "(cause requires a dedicated trace)",
                             step, numRows, proposedCount, firstInvalidRow);
            }

            // Cross-check payloads: dump the verification input row tokens plus the
            // per-row native logits argmaxes so the window4 Java-parity harness can
            // be fed IDENTICAL ids rows and its row argmaxes compared apples-to-apples.
            LongType inputRows[8] = {};
            if (DSP_DIAG_ENABLED(KV_CACHE) && config->planOwnsKvScatter
                    && inputIds != nullptr && inputIds->dataType() == DataType::INT64
                    && inputIds->lengthOf() >= 1) {
                NDArray::prepareSpecialUse({inputIds}, {});
                std::vector<uint8_t> rowBytes(
                    std::min<LongType>(8, inputIds->lengthOf()) * sizeof(LongType));
                sd::memory::CudaMemoryPool::memcpyAsync(rowBytes.data(), inputIds->specialBuffer(), rowBytes.size(),
                                cudaMemcpyDeviceToHost, *stream);
                plan->noteHostWait();
                sd::DebugHelper::syncForHostRead(stream, "autoregressive_decode: MTP verify input-row probe");
                for (int i = 0; i < (int)(rowBytes.size() / sizeof(LongType)); i++) {
                    std::memcpy(&inputRows[i], rowBytes.data() + i * sizeof(LongType),
                                sizeof(LongType));
                }
                NDArray::registerSpecialUse({inputIds}, {});
                DSP_DIAG(KV_CACHE,
                         "MTP_VERIFY_INPUTS step=%d basePos=%lld rows=[%lld,%lld,%lld,%lld,%lld] "
                         "nativeRowArgmax=[%lld,%lld,%lld,%lld,%lld]",
                         step, (long long)basePosition,
                         inputRows[0], inputRows[1], inputRows[2], inputRows[3], inputRows[4],
                         argmaxRaw[0], argmaxRaw[1], argmaxRaw[2], argmaxRaw[3], argmaxRaw[4]);
            }

            // A NO-CANDIDATE row (every logit masked) validates nothing: its
            // argmax slot is an in-range placeholder, never the target's token,
            // so acceptance stops there and the row becomes the correction slot
            // the emitted-row gate rejects if it is committed.
            int acceptedDrafts = 0;
            if (sampledSpec) {
                // The speculative-sampling verdict, read back with the acceptance readback above; argmaxDst holds
                // the accepted drafts followed by the residual / bonus token (sampledVerifyEnqueue). A no-candidate
                // row has no probability mass: it accepts nothing and, if committed, is rejected by the
                // emitted-row gate below.
                acceptedDrafts = static_cast<int>(
                    pinnedSampledAccepted != nullptr ? pinnedSampledAccepted[0] : stackSampledAccepted);
                REQUIRE_TRUE(acceptedDrafts >= 0 && acceptedDrafts <= proposedCount, 0,
                             "autoregressive_decode: sampled verification accepted %d of %d drafts at step %d",
                             acceptedDrafts, proposedCount, step);
                for (int row = 0; row <= acceptedDrafts; row++) {
                    REQUIRE_TRUE(argmaxDst[row] >= 0 && argmaxDst[row] < logitsVocab, 0,
                                 "autoregressive_decode: sampled verification produced token %lld at window row %d, "
                                 "outside [0,%lld), at step %d",
                                 (long long)argmaxDst[row], row, (long long)logitsVocab, step);
                }
            } else {
                while (acceptedDrafts < proposedCount &&
                       validityDst[acceptedDrafts] == kArgmaxRowValid &&
                       argmaxDst[acceptedDrafts] == draftIds[acceptedDrafts]) {
                    acceptedDrafts++;
                }
            }

            // Adaptive chain-cap accounting. Count UNCONDITIONALLY: row p's argmax
            // is the target's continuation of the draft prefix, so draft[p] ==
            // argmax[p] measures the head's chain quality at position p even when
            // an earlier draft already missed (the lossless accept rule stays
            // sequential - this only feeds the cap statistic). Unconditional
            // counting reaches MIN_EVALS in MIN_EVALS steps instead of waiting
            // for earlier positions to hit.
            if (useMtp) {
                for (int p = 0; p < proposedCount && p < 33; p++) {
                    // Sampled verification stops at the first rejection: later rows were never tested.
                    if (sampledSpec && p > acceptedDrafts) break;
                    mtpPosEvaluated[p]++;
                    if (sampledSpec ? p < acceptedDrafts : argmaxDst[p] == draftIds[p]) mtpPosAccepted[p]++;
                }
                DSP_DIAG(KV_CACHE,
                         "MTP_POS_STATS step=%d proposed=%d draft0=%lld argmax0=%lld "
                         "accept=[%d/%d,%d/%d,%d/%d,%d/%d] argmaxRaw0=%lld argmaxRaw1=%lld",
                         step, proposedCount,
                         (long long)draftIds[0], (long long)argmaxDst[0],
                         mtpPosAccepted[0], mtpPosEvaluated[0],
                         mtpPosAccepted[1], mtpPosEvaluated[1],
                         mtpPosAccepted[2], mtpPosEvaluated[2],
                         mtpPosAccepted[3], mtpPosEvaluated[3],
                         (long long)argmaxRaw[0], (long long)argmaxRaw[1]);
                for (int p = 1; p < mtpChainCap && p < 33; p++) {
                    if (mtpPosEvaluated[p] >= MTP_CHAIN_CAP_MIN_EVALS && mtpPosAccepted[p] == 0) {
                        DSP_DIAG(KV_CACHE,
                                 "MTP_CHAIN_CAP: capping chain depth %d -> %d "
                                 "(pos%d evaluated=%d accepted=0; recursive drafts unproductive)",
                                 mtpChainCap, p, p, mtpPosEvaluated[p]);
                        mtpChainCap = p;
                        break;
                    }
                }
            }

            // -- ADR 0106 Phase 2b exit: multi-token commit restored ----------------
            // Token-exact parity was proven for the single-token commit
            // (milestone bc3f5c2a, emissionDeltas 0/251). The multi-token
            // contract now returns: a step commits acceptedDrafts + 1 tokens
            // (the accepted drafts plus the correction/bonus), all from the
            // accepted prefix. The state rerun advances the trunk through
            // exactly those tokens. Emission for the committed prefix
            // reconstructs the lossless verify sequence; rows beyond the
            // committed prefix are never trusted (the W-row graph divergence is
            // documented and measured). The carry comes from the last
            // committed row. Every rerun routes through the single WINDOW plan:
            // a single-row commit narrows activeWindow to 1, a multi-row commit
            // narrows it to consumedCount.
            // Multi-token commit (Phase 2b exit): consume the accepted prefix
            // [0, acceptedDrafts] row by row, feeding the stop matcher
            // PROVISIONALLY against a pre-step snapshot. No persistent matcher
            // mutation survives past the finalize step below - if the rerun
            // invalidates any part of the provisional sequence, restore(snapshot)
            // re-establishes the exact pre-step state (including evicted
            // history), which rollback(n) cannot do for a bounded suffix. The
            // window path's equivalence is asserted by the teacher-forced
            // contract suites and the real-model gate's n>1 EMITTED_STEP
            // evidence.
            int consumedCount = 0;
            // Step-scoped: the number of tokens actually written to generatedTokenIds this
            // step (decode::commitTokenPrefix below). Read by advancePositions/learnNgramTokens,
            // the SEAM_WATCH/SPEC_STEP diagnostics and the per-step timing breakdown.
            int storedCount = -1;
            bool shouldStop = false;
            auto matcherSnapshot = stopMatcher.snapshot();
            // COMMIT POLICY (allowMultiRowCommit): true (shipped default;
            // SD_MTP_MULTI_ROW_COMMIT=0 / -Dnd4j.mtp.multiRowCommit=0 turn it
            // off) consumes the full accepted prefix and narrows the rerun to
            // activeWindow=consumedCount; false caps the consume at one row -
            // the state rerun then narrows the window plan to activeWindow=1.
            const int commitCap = config->allowMultiRowCommit ? 1 + acceptedDrafts : 1;
            while (consumedCount < commitCap
                    && tokensGenerated + consumedCount < maxNewTokens) {
                LongType token = argmaxDst[consumedCount];
                consumedCount++;
                bool matchedStop = stopMatcher.accept(token);
                shouldStop = matchedStop
                    && stopTerminationAllowed(config, tokensGenerated + consumedCount);
                if (shouldStop) break;
            }
            if (consumedCount == 0) {
                // Budget exhausted BEFORE the first row: consume nothing, emit
                // nothing, leave matcher untouched, and TERMINATE - no token was
                // committed, so acceptance statistics must not count this step's
                // proposal as emitted output, and no further speculative work
                // follows (the outer loop condition can only re-reach this same
                // state). Do not force consumedCount to 1 to hide a control-flow
                // error.
                config->activeWindow = 1;
                NDArray::registerSpecialUse({sampledToken}, {logitsOutput});
                return false;  // terminal: runDecodeLoop stops after this step
            }
            gdnRank1PendingSteps = consumedCount;
            // Finalized emission truncation note: carryRow is re-derived below
            // (inside the rerun-transaction block) from the FINALIZED
            // consumedCount - a truncated commit must not leave the predictor
            // carry or the state commit position sample describing tokens that
            // were never emitted.

            // -- ADR 0106 Phase 2 / Phase 2b: authoritative state commit ------------
            // The W-wide verification forward advanced GDN/conv state through ALL
            // proposed rows. The commit must advance state through exactly the
            // committed token(s): re-execute with actual_sequence_length =
            // consumedCount (always 1 under the single-token commit) so the trunk
            // recurrent state, KV rows, and positions equal what greedy decoding
            // would hold after the same token. The re-run sees the same step
            // inputs (input_ids/mask/positions unchanged; in-graph KV writes are
            // idempotent for the same step). Next step's pre-exec update rewrites
            // actual_sequence_length, so no restore needed.
            // NOTE: with the old multi-row emission this rerun fired
            // every step; under the single-token commit it fires whenever the
            // window is wider than the commit (proposedCount > 0), which is every
            // speculative step. Semantics unchanged, label updated for honesty.
            // RERUN-REFRESHED EMISSION: rerunRefreshedToken carries the rerun's
            // scalar-logits argmax back to the emission rewrite below; -1 means
            // no rerun fired and the verification argmax stays authoritative.
            // SCRATCH DOMAIN (Stage 2): the refresh argmax is written to the
            // dedicated rerunScratch buffer, NEVER to specArgmaxDevice - the
            // predictor repair loop and pending-input publication read the
            // COMMITTED token sequence from specArgmaxDevice, which must not be
            // clobbered by a diagnostic rerun.
            LongType rerunRefreshedToken = -1;
            // Validity of the row rerunRefreshedToken was read from (rerun or
            // shortened re-execution): true when every logit was masked.
            bool rerunRefreshedNoCandidate = false;
            NDArray* rerunScratch = nullptr;
            // SCRATCH DOMAIN: dedicated rerun-refresh scratch, shared by BOTH
            // speculators (useSpeculative = useNgram || useMtp both enter the
            // rerun block below). The committed specArgmaxDevice sequence must
            // never be overwritten by a diagnostic rerun.
            if (useSpeculative) {
                // Two INT64 slots, allocated once per decode call, stable address:
                // slot 0 = rerun argmax, slot 1 = full-row NaN validity flag
                // written by the argmax kernel's validity variant.
                if (mtpRerunScratch == nullptr) {
                    std::vector<LongType> scratchShape{2};
                    mtpRerunScratch = NDArrayFactory::create_('c', scratchShape, DataType::INT64);
                }
                rerunScratch = mtpRerunScratch;
            }
            if (consumedCount < 1 + proposedCount
                    && config->actualSequenceLengthExtIdx >= 0
                    && config->actualSequenceLengthExtIdx < numExtInputs
                    && extInputs[config->actualSequenceLengthExtIdx] != nullptr) {
                // SELECT fast path (mode=2): the verification pass ran the
                // companion recurrent ops, so prefix[consumedCount-1] holds exactly
                // the state greedy decoding would hold after the consumed prefix -
                // the same property the legacy rerun re-derives by re-executing the
                // whole target. Admission is ALL-OR-NOTHING: every layer is fully
                // validated (shape, dtype, storage, coverage, row capacity) BEFORE
                // any mutation, so a malformed binding can never partly commit.
                // An explicitly requested but unqualified layout takes the legacy
                // restore/rerun fallback BEFORE any selected-state copy and is
                // counted in checkpointSelectFallbacks.
                const auto tSelectStart = std::chrono::high_resolution_clock::now();
                bool selectEligible = admitPrefixSelect(consumedCount, true);
                if (selectEligible) {
                    const std::vector<NDArray*>& selectPrefixSrc = prefixSelectCache.src;
                    const std::vector<NDArray*>& selectStateDst = prefixSelectCache.dst;
                    const std::vector<size_t>& selectRowBytes = prefixSelectCache.rowBytes;
                    const std::uint64_t expectedSelectBytes = prefixSelectCache.expectedBytes;
                    REQUIRE_TRUE(expectedSelectBytes > 0, 0,
                        "autoregressive_decode: SELECT state byte total is zero");
                    const LongType selectedRow = static_cast<LongType>(consumedCount) - 1;
                    const auto tSelectValidated = std::chrono::high_resolution_clock::now();
                    std::uint64_t copiedBytes = 0;
                    if (gdnRank1CommitActive) {
                        // Rank-1 fast path: replay consumedCount rank-1 updates in-place onto
                        // GDN stateIn (zero 151 MB D2D memcpy), then copy only tiny conv layers.
                        launchGdnRank1Commit(consumedCount);
                        copiedBytes += prefixSelectCache.gdnExpectedBytes;
                        const size_t gdnOff = static_cast<size_t>(prefixSelectCache.gdnCount);
                        if (gdnOff < selectStateDst.size()) {
                            NDArray::prepareSpecialUse(prefixSelectCache.convDst, prefixSelectCache.convSrc);
                            const dim3 selectCopyDims = getLaunchDims("state_commit_copy");
                            for (size_t begin = gdnOff; begin < selectStateDst.size(); begin += kStateCommitCopyMax) {
                                StateCommitCopyBatch batch{};
                                batch.count = static_cast<int>(
                                    std::min<size_t>(kStateCommitCopyMax, selectStateDst.size() - begin));
                                for (int i = 0; i < batch.count; i++) {
                                    const size_t li = begin + static_cast<size_t>(i);
                                    NDArray* src = selectPrefixSrc[li];
                                    NDArray* dst = selectStateDst[li];
                                    const size_t rowBytes = selectRowBytes[li];
                                    const void* srcBase = static_cast<const char*>(src->specialBuffer())
                                        + static_cast<size_t>(selectedRow) * rowBytes;
                                    void* dstAddr = dst->specialBuffer();
                                    batch.src[i] = srcBase;
                                    batch.dst[i] = dstAddr;
                                    batch.bytes[i] = static_cast<unsigned long long>(rowBytes);
                                    copiedBytes += static_cast<std::uint64_t>(rowBytes);
                                }
                                stateCommitCopyKernel<<<dim3(selectCopyDims.x, batch.count), selectCopyDims.y, 0, *stream>>>(batch);
                                const cudaError_t selErr = cudaGetLastError();
                                REQUIRE_TRUE(selErr == cudaSuccess, 0,
                                    "autoregressive_decode: prefix conv checkpoint select batch copy failed "
                                    "(batch begin=%zu of %zu, %llu bytes): %s",
                                    begin, selectStateDst.size(), static_cast<unsigned long long>(copiedBytes),
                                    cudaGetErrorString(selErr));
                            }
                            NDArray::registerSpecialUse(prefixSelectCache.convDst, prefixSelectCache.convSrc);
                        }
                    } else {
                    // Batched device-to-device copy (same vectorized stateCommitCopyKernel
                    // used by launchStateCommitCopies): replaces 36+ individual
                    // prepareSpecialUse/cudaMemcpyAsync/registerSpecialUse calls whose host
                    // issue latency left the GPU idle after acceptance sync.
                    NDArray::prepareSpecialUse(selectStateDst, selectPrefixSrc);
                    const dim3 selectCopyDims = getLaunchDims("state_commit_copy");
                    for (size_t begin = 0; begin < selectStateDst.size(); begin += kStateCommitCopyMax) {
                        StateCommitCopyBatch batch{};
                        batch.count = static_cast<int>(
                            std::min<size_t>(kStateCommitCopyMax, selectStateDst.size() - begin));
                        for (int i = 0; i < batch.count; i++) {
                            const size_t li = begin + static_cast<size_t>(i);
                            NDArray* src = selectPrefixSrc[li];
                            NDArray* dst = selectStateDst[li];
                            const size_t rowBytes = selectRowBytes[li];
                            // The copy addresses are acquired AFTER preparation: the
                            // pre-computed source base is not assumed to remain valid.
                            const void* srcBase = static_cast<const char*>(src->specialBuffer())
                                + static_cast<size_t>(selectedRow) * rowBytes;
                            void* dstAddr = dst->specialBuffer();
                            batch.src[i] = srcBase;
                            batch.dst[i] = dstAddr;
                            batch.bytes[i] = static_cast<unsigned long long>(rowBytes);
                            copiedBytes += static_cast<std::uint64_t>(rowBytes);
                            DSP_DIAG(KV_CACHE,
                                     "SELECT_COPY layer=%zu src=%p dst=%p rowBytes=%zu row=%lld",
                                     li, const_cast<void*>(srcBase), dstAddr, rowBytes,
                                     static_cast<long long>(selectedRow));
                        }
                        stateCommitCopyKernel<<<dim3(selectCopyDims.x, batch.count), selectCopyDims.y, 0, *stream>>>(batch);
                        const cudaError_t selErr = cudaGetLastError();
                        REQUIRE_TRUE(selErr == cudaSuccess, 0,
                            "autoregressive_decode: prefix checkpoint select batch copy failed "
                            "(batch begin=%zu of %zu, %llu bytes): %s",
                            begin, selectStateDst.size(), static_cast<unsigned long long>(copiedBytes),
                            cudaGetErrorString(selErr));
                    }
                    NDArray::registerSpecialUse(selectStateDst, selectPrefixSrc);
                    }
                    // The transaction is selected only after EVERY admitted layer's
                    // copy has been submitted.
                    REQUIRE_TRUE(copiedBytes == expectedSelectBytes, 0,
                        "autoregressive_decode: SELECT copied %llu of %llu expected bytes",
                        static_cast<unsigned long long>(copiedBytes),
                        static_cast<unsigned long long>(expectedSelectBytes));
                    p0.checkpointSelectBytes += copiedBytes;
                    if (stepTimingEnabled) {
                        const auto tSelectCopied = std::chrono::high_resolution_clock::now();
                        DSP_DIAG(TIMING, "SPEC_SELECT_TIMING step=%d validate=%lldus copy=%lldus layers=%zu bytes=%llu",
                                 step,
                                 (long long)std::chrono::duration_cast<std::chrono::microseconds>(tSelectValidated - tSelectStart).count(),
                                 (long long)std::chrono::duration_cast<std::chrono::microseconds>(tSelectCopied - tSelectValidated).count(),
                                 selectStateDst.size(), (unsigned long long)copiedBytes);
                    }
                    // Advance actual_sequence_length to the consumed prefix: the
                    // state now reflects exactly those inputs.
                    NDArray* aslArr = extInputs[config->actualSequenceLengthExtIdx];
                    NDArray::prepareSpecialUse({aslArr}, {});
                    updatePositionIdsKernel<<<scalarUpdateDims.x, scalarUpdateDims.y, scalarUpdateDims.z, *stream>>>(
                        aslArr->specialBuffer(), static_cast<LongType>(consumedCount));
                    NDArray::registerSpecialUse({aslArr}, {});
                    config->activeWindow = static_cast<int>(consumedCount);
                    p0.checkpointSelectCommits++;
                    selectStateCommittedThisStep = true;
                    DSP_DIAG(KV_CACHE,
                             "SPEC_STATE_SELECT step=%d proposed=%d accepted=%d "
                             "consumed=%d layers=%d - checkpoint[m-1] committed, no rerun",
                             step, proposedCount, acceptedDrafts, consumedCount,
                             static_cast<int>(selectStateDst.size()));
                }
                if (config->mtpPrefixSelectMode == 2 && !selectStateCommittedThisStep) {
                    // The rerun fallback needs the pre-verification snapshots, which
                    // are skipped when SELECT was admitted before the verify pass.
                    REQUIRE_TRUE(!selectAdmittedPreVerify, 0,
                                 "autoregressive_decode: SELECT admitted before verification "
                                 "but rejected at commit (step %d, consumed %d); no rerun "
                                 "snapshot exists", step, consumedCount);
                    // Select was requested but this step could not honour it (incomplete
                    // binding, shape mismatch, or index unresolvable). The legacy
                    // restore/rerun below runs unchanged; the count makes the fallback
                    // visible instead of silently accepting the rerun cost.
                    p0.checkpointSelectFallbacks++;
                }
                if (!selectStateCommittedThisStep) {
                // Parity fix (the 1536-vs-5218 flip): the rerun must be
                // width-1 in GEOMETRY, not just in recurrent row count. asl only
                // gates GDN/conv; attention/GEMM/softmax otherwise run the frozen
                // W-substrate geometry, whose row-0 numerics equal the verify
                // pass's row 0 (both produced 1536 where greedy produced 5218).
                // Refill the window tensors to activeWindow=1 - exactly what the
                // greedy scalar path presents - before re-executing, then restore
                // the verification window below. Costs nothing: a second pass
                // already runs every step.
                // PLAN SELECTION FIRST (Stage 3): choose the executing geometry,
                // then refill the window tensors ONCE for that geometry. Every
                // rerun executes the single window plan with its logical active
                // prefix set to consumedCount: a single-row commit narrows
                // activeWindow to 1 (greedy-identical geometry - the row-0 numerics
                // match the verify pass's row 0 because both ran the same frozen
                // W-substrate reduction order); a multi-row commit (the default)
                // narrows it to consumedCount.
                const bool multiRowRerun = consumedCount > 1;
                const bool singleRowRerun = !multiRowRerun;
                const int rerunActiveWindow = multiRowRerun ? consumedCount : 1;
                config->activeWindow = rerunActiveWindow;
                if (useWindowSubstrate && config->windowMax > 1) {
                    NDArray* wMask = config->windowGridMask;
                    NDArray* wPos  = config->windowPositionGrid;
                    LongType wMax  = static_cast<LongType>(config->windowMax);
                    LongType aW    = static_cast<LongType>(rerunActiveWindow);
                    if (wMask != nullptr) {
                        LongType rowLen = wMask->sizeAt(3);
                        if (wPos != nullptr) NDArray::prepareSpecialUse({wMask, wPos}, {});
                        else NDArray::prepareSpecialUse({wMask}, {});
                        LongType totalElems = wMax * rowLen;
                        const dim3 maskFillDims = getGridStrideLaunchDims("decode_mask_fill", totalElems);
                        fillWindowMaskKernel<<<maskFillDims.x, maskFillDims.y, maskFillDims.z, *stream>>>(
                            wMask->specialBuffer(), wMax, rowLen, currentPosition, aW, WINDOW_MASK_FILL);
                        if (wPos != nullptr) {
                            fillWindowPositionGridKernel<<<windowPositionGridDims.x, static_cast<int>(wMax),
                                                           windowPositionGridDims.z, *stream>>>(
                                wPos->specialBuffer(), wMax, currentPosition, aW);
                            NDArray::registerSpecialUse({wMask, wPos}, {});
                        } else {
                            NDArray::registerSpecialUse({wMask}, {});
                        }
                    } else if (wPos != nullptr) {
                        NDArray::prepareSpecialUse({wPos}, {});
                        fillWindowPositionGridKernel<<<windowPositionGridDims.x, static_cast<int>(wMax),
                                                       windowPositionGridDims.z, *stream>>>(
                            wPos->specialBuffer(), wMax, currentPosition, aW);
                        NDArray::registerSpecialUse({wPos}, {});
                    }
                }
                NDArray* aslArr = extInputs[config->actualSequenceLengthExtIdx];
                NDArray::prepareSpecialUse({aslArr}, {});
                updatePositionIdsKernel<<<scalarUpdateDims.x, scalarUpdateDims.y, scalarUpdateDims.z, *stream>>>(
                    aslArr->specialBuffer(), static_cast<LongType>(consumedCount));
                NDArray::registerSpecialUse({aslArr}, {});
                if (pleWindowMode) {
                    const int totalW = static_cast<int>(pleNgramArr->sizeAt(1));
                    const int activeW = std::max(1, std::min<int>(rerunActiveWindow, totalW));
                    NDArray::prepareSpecialUse({pleNgramArr}, {inputIds, pleDeviceParams.get()});
                    updatePleNgramIdsWindowKernel<<<scalarUpdateDims.x, scalarUpdateDims.y, scalarUpdateDims.z, *stream>>>(
                        inputIds->specialBuffer(),
                        activeW,
                        totalW,
                        reinterpret_cast<const LongType*>(pleDeviceParams->specialBuffer()),
                        pleNgramArr->specialBuffer(),
                        config->pleNgramSize,
                        config->pleHeadsPerNgram,
                        config->pleEosTokenId);
                    NDArray::registerSpecialUse({pleNgramArr}, {inputIds, pleDeviceParams.get()});
                }
                DSP_DIAG(KV_CACHE,
                         "SPEC_STATE_RERUN step=%d proposed=%d accepted=%d "
                         "consumed=%d geometry=%s - re-executing for authoritative state advance",
                         step, proposedCount, acceptedDrafts, consumedCount,
                         singleRowRerun ? "window-single-row" : "window-multi-row");
                // Both geometries route through the WINDOW plan; activeWindow was
                // set to consumedCount above (1 for a single-row commit). Its
                // W-wide arrays are already wired.
                // STATE RESTORE (window4 + K=1 evidence): the verify pass MUTATES
                // its recurrent ext inputs in place (conv/gdn state advanced
                // through the full W rows, including the rejected suffix). The
                // window4 teacher-forced gate proves the chained-scalar
                // equivalence holds ONLY from the pre-step state
                // (acceptedZero/partialRerunState discriminators exact), so the
                // DEEP pre-verification recurrent snapshots (capturePreVerificationState,
                // taken before this step's verify pass) must be restored into the
                // LIVE window ext inputs before the rerun executes - the only
                // inputs the window plan reads, for both a single-row and a
                // multi-row rerun. The restore source is the DEEP pre-verification
                // snapshots taken before this step's verification pass - owned
                // allocations that cannot alias the live ext inputs.
                restorePreVerificationState();
                // Verdict-c fix: restore the shared KV rows the W-wide verify
                // overwrote (draft-conditioned K/V in [base, base+K)) so the
                // rerun reads the W=1 rows it expects - the deterministic-NaN
                // source identified by SCALAR_RETRY (gate 5).
                restorePreVerificationKvRows();
                // RERUN-INPUT FINITENESS AUDIT (gate-3 discriminator): after the
                // deep-snapshot restore, immediately BEFORE executing the rerun,
                // sample the first bytes of every recurrent EXT input the rerun
                // will consume (GDN + conv pairs + one KV head row at the base
                // position) and fail/loudly log NaN presence. This splits the
                // remaining hypotheses:
                //  - NaN here => the restore path itself delivered poisoned
                //    bytes (snapshot capture or restore order bug).
                //  - all finite here but the rerun output is NaN => the window
                //    plan's internal staging (executeSteadyState replay
                //    buffers) is the poison vector - an in-plan defect, not an
                //    ext-input one.
                // Gated on KV_CACHE diagnostics: diagnostics-off hot path pays
                // nothing (the guard below already runs unconditionally).
                if (DSP_DIAG_ENABLED(KV_CACHE)) {
                    bool extInputNan = false;
                    const char* poisonName = "none";
                    auto probeInput = [&](NDArray* arr, const char* what) {
                        if (extInputNan || arr == nullptr
                                || arr->dataType() != DataType::FLOAT32
                                || arr->lengthOf() < 4) return;
                        NDArray::prepareSpecialUse({}, {arr});
                        float probe[4] = {};
                        sd::memory::CudaMemoryPool::memcpyAsync(probe, arr->specialBuffer(),
                                        sizeof(probe), cudaMemcpyDeviceToHost, *stream);
                        plan->noteHostWait();
                        sd::DebugHelper::syncForHostRead(stream, "autoregressive_decode: rerun-input NaN probe");
                        NDArray::registerSpecialUse({}, {arr});
                        for (int i = 0; i < 4; i++) {
                            if (std::isnan(probe[i])) {
                                extInputNan = true;
                                poisonName = what;
                            }
                        }
                    };
                    for (int s = 0; s < config->numGdnStatePairs && !extInputNan; s++) {
                        int idx = config->gdnStateExtIndices != nullptr
                            ? config->gdnStateExtIndices[s] : -1;
                        probeInput((idx >= 0 && idx < numExtInputs) ? extInputs[idx] : nullptr,
                                   "gdn");
                    }
                    for (int s = 0; s < config->numConvStatePairs && !extInputNan; s++) {
                        int idx = config->convStateExtIndices != nullptr
                            ? config->convStateExtIndices[s] : -1;
                        probeInput((idx >= 0 && idx < numExtInputs) ? extInputs[idx] : nullptr,
                                   "conv");
                    }
                    DSP_DIAG(KV_CACHE,
                             "RERUN_INPUT_AUDIT step=%d geometry=%s extNaN=%d poison=%s",
                             step, singleRowRerun ? "window-single-row" : "window-multi-row",
                             extInputNan ? 1 : 0, poisonName);
                }
                p0.acceptedPrefixReruns++;
                Status rerunStatus = Status::OK;
                {
                    // Re-execute the fixed-width window plan from the restored
                    // pre-verification state. The mask, positions and actual
                    // sequence length above select the consumed prefix;
                    // physical tensor width remains config->windowMax.
                    DSP_DIAG(KV_CACHE,
                             "PREFIX_RERUN_EXECUTE step=%d activeWindow=%d physicalWidth=%d",
                             step, rerunActiveWindow, config->windowMax);
                    const auto rerunSettledBefore = decode::SettledSteps::before(plan);
                    plan->bindRandomGenerator(planRandomGenerator);
                    rerunStatus = plan->executeSteadyState(
                        extInputs, numExtInputs, planOutputs, numPlanOutputs,
                        reinterpret_cast<void*>(const_cast<cudaStream_t*>(stream)),
                        planDeliveryAt(step));
                    settledSteps.after(plan, rerunSettledBefore);
                }
                std::string rerunFailureDetail;
                if (rerunStatus != Status::OK) rerunFailureDetail = nestedPlanFailureDetail();
                REQUIRE_TRUE(rerunStatus == Status::OK, 0,
                             "%s [autoregressive_decode accepted-prefix re-execution step=%d, "
                             "status=%s (%d), accepted=%d of %d]",
                             rerunFailureDetail.c_str(), step,
                             graph::dsp::dspStatusName(rerunStatus),
                             static_cast<int>(rerunStatus), acceptedDrafts, proposedCount);

                // The rerun ran at actual_sequence_length=1: its logits are the
                // W=1 (greedy-geometry) continuation of the committed base token.
                // Argmax it and use it as the emitted token so emission, state,
                // carry, and KV all come from the same scalar pass.
                if (rerunStatus == Status::OK) {
                    NDArray* rerunLogits = planOutputs[config->logitsOutputIdx];
                    REQUIRE_TRUE(rerunLogits != nullptr && rerunLogits->rankOf() >= 2,
                                 0, "autoregressive_decode: rerun logits output is invalid "
                                    "at step %d (rank=%lld)",
                                 step,
                                 rerunLogits != nullptr
                                     ? static_cast<long long>(rerunLogits->rankOf()) : -1LL);
                    LongType rerunVocab = rerunLogits->sizeAt(rerunLogits->rankOf() - 1);
                    if (emitLogitsDiag && singleRowRerun) {
                        rerunLogitsHash = logitsRowHash(stream, rerunLogits->dataType(),
                                                        rerunLogits->specialBuffer(), rerunVocab);
                        rerunRow0Hashed = true;
                    }
                    // SCRATCH DOMAIN (Stage 2): the rerun argmax writes to the
                    // dedicated rerunScratch buffer. specArgmaxDevice holds the
                    // committed token sequence; overwriting its row 0 here made
                    // predictor repair read a token absent from the authoritative
                    // emitted prefix on multi-row reruns.
                    // Single-wait batch: the validity argmax writes
                    // BOTH the argmax and the FULL-ROW NaN flag on device; the
                    // argmax D2H, the diagnostics top-8 sample, and the GDN head
                    // sample below all ride this ONE stream sync instead of three
                    // separate host/device round trips.
                    NDArray::prepareSpecialUse({rerunScratch}, {rerunLogits});
                    BUILD_SINGLE_SELECTOR(rerunLogits->dataType(), argmaxValidityLauncher,
                                          (stream, rerunLogits->specialBuffer(),
                                           rerunScratch->specialBuffer(),
                                           rerunVocab, context),
                                          SD_FLOAT_TYPES);
                    struct { LongType argmax; LongType nanFlag; } rerunReadback = {};
                    sd::memory::CudaMemoryPool::memcpyAsync(&rerunReadback, rerunScratch->specialBuffer(),
                                    sizeof(rerunReadback), cudaMemcpyDeviceToHost, *stream);
                    // Diagnostics-only top-8 sample, gated to FP32 and
                    // DSP_DIAG_ENABLED: the NaN guard below reads
                    // rerunReadback.nanFlag, not this sample.
                    const bool rerunSample = DSP_DIAG_ENABLED(KV_CACHE)
                        && rerunVocab >= 8 && rerunLogits->dataType() == DataType::FLOAT32;
                    float rerunTop8[8] = {};
                    if (rerunSample) {
                        sd::memory::CudaMemoryPool::memcpyAsync(rerunTop8, rerunLogits->specialBuffer(),
                                        8 * sizeof(float), cudaMemcpyDeviceToHost, *stream);
                    }
                    // GDN head-of-pair-0 sample rides the same wait (same class:
                    // a NaN here means the rerun executed from mutated state).
                    // Bytes are converted per the state's own dtype after the
                    // single sync (dtype-safe: no raw float[] reinterpretation).
                    bool rerunStateNan = false;
                    NDArray* gdnOut = nullptr;
                    if (config->numGdnStatePairs > 0 && config->gdnStateOutputIndices != nullptr) {
                        // Probe the head of GDN state pair 0's OUTPUT from the
                        // rerun pass itself (planOutputs is always the window
                        // plan's target-domain output, single-row or multi-row).
                        // Probing the ext input here would read the
                        // still-uncommitted pre-verify state instead of what the
                        // rerun just produced.
                        int gdnOut0 = config->gdnStateOutputIndices[0];
                        gdnOut = (gdnOut0 >= 0 && gdnOut0 < numPlanOutputs)
                            ? planOutputs[gdnOut0] : nullptr;
                    }
                    const bool gdnProbe = gdnOut != nullptr && gdnOut->lengthOf() >= 4;
                    // DTYPE-SAFE STATE SAMPLE: the probe copies exactly ONE
                    // element's bytes per slot and converts on the host through
                    // the state's OWN dtype. sampleFirstRowValueCpu reads HOST
                    // memory, so the raw bytes must arrive via the async D2H
                    // copy below before it converts them: copy 4 * sizeOfT raw
                    // bytes, then convert through the dtype selector. A raw
                    // float[] reinterpretation would read past a BF16/FP16
                    // tensor's storage and misread an FP64 tensor's halves.
                    std::vector<uint8_t> gdnRaw;
                    if (gdnProbe) {
                        NDArray::prepareSpecialUse({}, {gdnOut});
                        gdnRaw.resize(static_cast<size_t>(4) * gdnOut->sizeOfT());
                        sd::memory::CudaMemoryPool::memcpyAsync(gdnRaw.data(), gdnOut->specialBuffer(),
                                        gdnRaw.size(), cudaMemcpyDeviceToHost, *stream);
                    }
                    NDArray::registerSpecialUse({rerunScratch}, {rerunLogits});
                    // The emission/storage path below re-reads argmaxDst from host
                    // memory only, so a stream-ordered completion of this D2H before
                    // the rewrite is required. ONE sync drains argmax + validity +
                    // diagnostics + state samples.
                    p0.hostWaitBoundaries++;
                    p0.hostReadbackBytes += sizeof(LongType) * 2;
                    plan->noteHostWait();
                    sd::DebugHelper::syncForHostRead(stream, "autoregressive_decode: rerun emission refresh readback");
                    const LongType rerunRefreshedTokenReadback = rerunReadback.argmax;
                    const bool rerunNanFlag = rerunReadback.nanFlag == kArgmaxRowNaN;
                    rerunRefreshedNoCandidate = rerunReadback.nanFlag == kArgmaxRowNoCandidate;
                    if (gdnProbe) {
                        NDArray::registerSpecialUse({}, {gdnOut});
                        const char* gdnBase = reinterpret_cast<const char*>(gdnRaw.data());
                        for (int i = 0; i < 4; i++) {
                            float sampled = 0.0f;
                            BUILD_SINGLE_SELECTOR(gdnOut->dataType(), sampleRawHostValue,
                                                  (gdnBase + i * gdnOut->sizeOfT(), &sampled),
                                                  SD_FLOAT_TYPES);
                            if (std::isnan(sampled)) { rerunStateNan = true; break; }
                        }
                    }
                    // A sampled emission is not an argmax: nothing to refresh (the non-finite guard below still
                    // runs on the rerun's logits and state).
                    rerunRefreshedToken = sampledSpec ? -1 : rerunRefreshedTokenReadback;
                    DSP_DIAG(KV_CACHE,
                             "RERUN_EMISSION_REFRESH step=%d verifyRow0=%lld "
                             "rerunArgmax=%lld%s nanFlag=%d - emission taken from the asl=1 pass",
                             step, (long long)argmaxDst[0], (long long)rerunRefreshedToken,
                             rerunRefreshedToken != argmaxDst[0] ? " FLIPPED" : "",
                             rerunNanFlag ? 1 : 0);
                    if (rerunSample) {
                    DSP_DIAG(KV_CACHE,
                             "RERUN_TOP8 step=%d pos=%lld logits8=[%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f]",
                             step, (long long)currentPosition,
                             rerunTop8[0], rerunTop8[1], rerunTop8[2], rerunTop8[3],
                             rerunTop8[4], rerunTop8[5], rerunTop8[6], rerunTop8[7]);
                    }

                    // FAIL-LOUD NON-FINITE GUARD (K=1 state-poisoning regression):
                    // the refresh D2H above already completed a stream sync, so
                    // the flag reflects the rerun's committed results. The DEVICE
                    // full-row flag covers EVERY float dtype and EVERY vocab
                    // entry - non-finite logits or a non-finite GDN
                    // state sample mean the rerun's committed results are not
                    // trustworthy; committing them would poison every later step
                    // (silent token-0 collapse). Fail here
                    // with the observed values and execution context; the guard
                    // does NOT assert a specific cause - causal attribution needs a dedicated trace.
                    const bool rerunLogitsNan = rerunNanFlag;
                    REQUIRE_TRUE(!(rerunLogitsNan || rerunStateNan), 0,
                                 "autoregressive_decode: SPEC RERUN NON-FINITE GUARD step=%d "
                                 "geometry=%s rerunArgmax=%lld verifyRow0=%lld "
                                 "rerunLogitsNaN=%d rerunGdnStateNaN=%d - the rerun "
                                 "produced non-finite committed results; refusing to "
                                 "commit them (cause requires a dedicated trace)",
                                 step, singleRowRerun ? "window-single-row" : "window-multi-row",
                                 (long long)rerunRefreshedToken, (long long)argmaxDst[0],
                                 rerunLogitsNan ? 1 : 0, rerunStateNan ? 1 : 0);
                }
                }   // end if (!selectStateCommittedThisStep)
            }
            auto tStateCommitted = stepTimingEnabled ? std::chrono::high_resolution_clock::now() : stepStart;
            // -- FINALIZED EMISSION SEQUENCE ---------------------
            // Reconstruct the lossless verify emission, apply the authoritative
            // scalar-refresh winner, count acceptance from the FINALIZED tokens,
            // and upload the sequence BEFORE predictor repair and pending-input
            // publication read it. setMtpNextInputCuda takes a DEVICE COPY into
            // the predictor's input array; publishing it before the refresh
            // rewrite left the OLD verification token there whenever the scalar
            // rerun disagreed - the predictor would continue a token the target
            // never emitted.
            // Reconstruction: accepted drafts restore their proposal values and
            // the correction/bonus takes the verify argmax at the first
            // unaccepted row.
            LongType correctionOrBonus = argmaxDst[acceptedDrafts];
            for (int i = 0; i < acceptedDrafts; i++) {
                argmaxDst[i] = draftIds[i];
            }
            argmaxDst[acceptedDrafts] = correctionOrBonus;
            int n = consumedCount;
            // Emission rewrite. The rerun's row-0 argmax is authoritative
            // whenever the rerun executed: it recomputed the row-0 readout from
            // the committed pre-step state at the shortened recurrence length.
            // FINALIZE-BEFORE-COMMIT TRANSACTION (K=1 state-poisoning review):
            // the emission must be FINALIZED - truncated where the authoritative
            // rerun readout invalidates the stale verification suffix - BEFORE
            // any state commit, KV scatter, or callback runs. On a rerun
            // DISAGREEMENT the old suffix (rows >= 1) was conditioned on the
            // superseded token and is INVALID: the commit is truncated to the
            // rerun-consistent row-0 prefix and the suffix is re-derived by a
            // fresh step - the new row 0 is never spliced onto the old suffix.
            // With a single-row commit (allowMultiRowCommit off, commitCap == 1)
            // the rerun refresh IS the authoritative emission. The matcher snapshot is
            // re-established and each finalized token is fed exactly once.
            int carryRow = consumedCount - 1;
                if (rerunRefreshedToken >= 0 && rerunRefreshedToken != argmaxDst[0]) {
                    LongType supersededRow0 = argmaxDst[0];
                    argmaxDst[0] = rerunRefreshedToken;
                    if (consumedCount > 1) {
                        const int rerunWidthM = consumedCount;
                        DSP_DIAG(KV_CACHE,
                                 "RERUN_TRUNCATE_COMMIT step=%d basePos=%lld "
                                 "supersededRow0=%lld rerunRow0=%lld committed=%d -> n=1 - "
                                 "stale suffix re-derived by the next step",
                                 step, (long long)basePosition, (long long)supersededRow0,
                                 (long long)rerunRefreshedToken, consumedCount);
                        consumedCount = 1;
                        n = 1;
                        shouldStop = false;

                        // SHORTENED-PREFIX STATE RECOVERY: the multi-row rerun's planOutputs hold
                        // recurrent state AFTER m consumed inputs, but the
                        // finalized emission is now ONE token - committing that
                        // state would pair a 1-token history with m-token
                        // recurrence (returned tokens and committed state
                        // describing different histories). Re-derive BOTH from
                        // one width-1 execution: restore the pre-verify
                        // snapshots (owned arrays, never aliased by the plan,
                        // so they still hold the pre-step state), refill the
                        // window geometry to activeWindow=1 + asl=1, re-execute
                        // the window plan, and take the emission readout AND
                        // the committed state from THIS pass.
                        restorePreVerificationState();
                        restorePreVerificationKvRows();
                        config->activeWindow = 1;
                        if (useWindowSubstrate && config->windowMax > 1) {
                            NDArray* wMask = config->windowGridMask;
                            NDArray* wPos  = config->windowPositionGrid;
                            LongType wMax  = static_cast<LongType>(config->windowMax);
                            if (wMask != nullptr) {
                                LongType rowLen = wMask->sizeAt(3);
                                if (wPos != nullptr) NDArray::prepareSpecialUse({wMask, wPos}, {});
                                else NDArray::prepareSpecialUse({wMask}, {});
                                LongType totalElems = wMax * rowLen;
                                const dim3 maskFillDims = getGridStrideLaunchDims("decode_mask_fill", totalElems);
                                fillWindowMaskKernel<<<maskFillDims.x, maskFillDims.y, maskFillDims.z, *stream>>>(
                                    wMask->specialBuffer(), wMax, rowLen, currentPosition, 1,
                                    WINDOW_MASK_FILL);
                                if (wPos != nullptr) {
                                    fillWindowPositionGridKernel<<<windowPositionGridDims.x, static_cast<int>(wMax),
                                                                   windowPositionGridDims.z, *stream>>>(
                                        wPos->specialBuffer(), wMax, currentPosition, 1);
                                    NDArray::registerSpecialUse({wMask, wPos}, {});
                                } else {
                                    NDArray::registerSpecialUse({wMask}, {});
                                }
                            } else if (wPos != nullptr) {
                                NDArray::prepareSpecialUse({wPos}, {});
                                fillWindowPositionGridKernel<<<windowPositionGridDims.x, static_cast<int>(wMax),
                                                               windowPositionGridDims.z, *stream>>>(
                                    wPos->specialBuffer(), wMax, currentPosition, 1);
                                NDArray::registerSpecialUse({wPos}, {});
                            }
                        }
                        {
                            NDArray* aslArr = extInputs[config->actualSequenceLengthExtIdx];
                            NDArray::prepareSpecialUse({aslArr}, {});
                            updatePositionIdsKernel<<<scalarUpdateDims.x, scalarUpdateDims.y, scalarUpdateDims.z, *stream>>>(
                                aslArr->specialBuffer(), static_cast<LongType>(1));
                            NDArray::registerSpecialUse({aslArr}, {});
                        }
                        DSP_DIAG(KV_CACHE,
                                 "RERUN_SHORTEN_REEXEC step=%d oldM=%d - width-1 "
                                 "re-execution so committed state matches the 1-token "
                                 "history",
                                 step, rerunWidthM);
                        p0.shortenedRecoveryForwards++;
                        const auto shortenSettledBefore = decode::SettledSteps::before(plan);
                        plan->bindRandomGenerator(planRandomGenerator);
                        Status shortenStatus = plan->executeSteadyState(
                            extInputs, numExtInputs, planOutputs, numPlanOutputs,
                            reinterpret_cast<void*>(const_cast<cudaStream_t*>(stream)),
                            planDeliveryAt(step));
                        settledSteps.after(plan, shortenSettledBefore);
                        std::string shortenFailureDetail;
                        if (shortenStatus != Status::OK)
                            shortenFailureDetail = nestedPlanFailureDetail();
                        REQUIRE_TRUE(shortenStatus == Status::OK, 0,
                                     "%s [autoregressive_decode shortened-prefix re-execution "
                                     "step=%d, status=%s (%d)]",
                                     shortenFailureDetail.c_str(), step,
                                     graph::dsp::dspStatusName(shortenStatus),
                                     static_cast<int>(shortenStatus));
                        // Authoritative row-0 readout from the width-1 pass -
                        // the SAME computation the committed state derives
                        // from, so emission and state are self-consistent.
                        // The validity argmax carries the FULL-ROW
                        // NaN flag on device (every dtype, every entry); the
                        // old FP32-only 8-entry host probe and its extra sync
                        // are gone - one sync drains argmax + flag.
                        NDArray* shortenLogits = planOutputs[config->logitsOutputIdx];
                        REQUIRE_TRUE(shortenLogits != nullptr && shortenLogits->rankOf() >= 2, 0,
                                     "autoregressive_decode: shortened rerun logits output is "
                                     "invalid at step %d", step);
                        LongType shortenVocab = shortenLogits->sizeAt(shortenLogits->rankOf() - 1);
                        NDArray::prepareSpecialUse({rerunScratch}, {shortenLogits});
                        BUILD_SINGLE_SELECTOR(shortenLogits->dataType(), argmaxValidityLauncher,
                                              (stream, shortenLogits->specialBuffer(),
                                               rerunScratch->specialBuffer(),
                                               shortenVocab, context),
                                              SD_FLOAT_TYPES);
                        struct { LongType argmax; LongType nanFlag; } shortenReadback = {};
                        sd::memory::CudaMemoryPool::memcpyAsync(&shortenReadback, rerunScratch->specialBuffer(),
                                        sizeof(shortenReadback), cudaMemcpyDeviceToHost, *stream);
                        NDArray::registerSpecialUse({rerunScratch}, {shortenLogits});
                        p0.hostWaitBoundaries++;
                        p0.hostReadbackBytes += sizeof(LongType) * 2;
                        plan->noteHostWait();
                        sd::DebugHelper::syncForHostRead(stream, "autoregressive_decode: shortened rerun readback");
                        LongType shortenedToken = shortenReadback.argmax;
                        const bool shortenNan = shortenReadback.nanFlag == kArgmaxRowNaN;
                        rerunRefreshedNoCandidate =
                            shortenReadback.nanFlag == kArgmaxRowNoCandidate;
                        REQUIRE_TRUE(!shortenNan, 0,
                                     "autoregressive_decode: SHORTEN REEXEC NaN step=%d - "
                                     "width-1 re-execution produced NaN logits; refusing to "
                                     "commit", step);
                        // Emission AND state now come from this pass.
                        rerunRefreshedToken = shortenedToken;
                        argmaxDst[0] = shortenedToken;
                    }
                    stopMatcher.restore(matcherSnapshot);
                bool matchedStop = false;
                carryRow = consumedCount - 1;
                for (int i = 0; i < n; i++) {
                    matchedStop = stopMatcher.accept(argmaxDst[i])
                        && stopTerminationAllowed(config, tokensGenerated + i + 1);
                    if (matchedStop) {
                        // Truncate the committed prefix at the stop boundary.
                        n = i + 1;
                        consumedCount = n;
                        break;
                    }
                }
                shouldStop = matchedStop;
            }

            // NO-CANDIDATE TERMINAL (sampled-token contract): every FINALIZED
            // emitted row must have an unmasked candidate. The greedy verifier
            // is token_sample's greedy contract applied per row - a row whose
            // logits are all masked has no token (token_sample returns V), so
            // committing its in-range argmax placeholder would silently remap
            // the terminal to token 0. Row 0's authority is the rerun/shortened
            // pass whenever one produced the emitted token; later rows are the
            // verification rows. Runs BEFORE state commit, the device upload of
            // the emitted sequence, predictor repair, and callbacks.
            for (int i = 0; i < n; i++) {
                const bool rowNoCandidate = (i == 0 && rerunRefreshedToken >= 0)
                    ? rerunRefreshedNoCandidate
                    : validityDst[i] == kArgmaxRowNoCandidate;
                REQUIRE_TRUE(!rowNoCandidate, 0,
                             "autoregressive_decode: token_sample returned token %lld at step %d, "
                             "outside [0,%lld). Every logit in the row is masked (stop "
                             "suppression or filters left no valid candidate); generation "
                             "cannot continue. [speculative verify row %d of %d emitted]",
                             (long long)logitsVocab, step, (long long)logitsVocab, i, n);
            }

            // Commit recurrent state from the (possibly re-run) accepted-prefix
            // pass - only AFTER the emission sequence is finalized (the commit
            // transaction: no state commit before finalize, no token mutation
            // after state commit).
            commitRecurrentState();
            if (pleWindowMode) {
                NDArray::prepareSpecialUse({pleDeviceParams.get()}, {inputIds, pleDeviceParams.get()});
                advancePleHistoryFromDeviceTokensKernel<<<scalarUpdateDims.x, scalarUpdateDims.y, scalarUpdateDims.z, *stream>>>(
                    inputIds->specialBuffer(),
                    consumedCount,
                    reinterpret_cast<LongType*>(pleDeviceParams->specialBuffer()),
                    config->pleNgramSize);
                NDArray::registerSpecialUse({pleDeviceParams.get()}, {inputIds, pleDeviceParams.get()});
            }
            queueCommittedStateSamples(
                step, basePosition + consumedCount, true);

            totalSpeculativeProposed += proposedCount;
            // Accepted drafts ACTUALLY EMITTED: count each emitted token that
            // still equals its draft. A scalar refresh that flipped the emitted
            // token away from its draft means that draft was not emitted; the
            // verification agreement alone is not an emission fact.
            int acceptedEmitted = 0;
            for (int i = 0; i < acceptedDrafts && i < n; i++) {
                if (argmaxDst[i] == draftIds[i]) acceptedEmitted++;
            }
            totalSpeculativeAccepted += acceptedEmitted;
            speculativeStepCount++;

            // Upload the FINALIZED sequence so the D2D storage path remains
            // stream-ordered and every device consumer below - predictor repair,
            // pending-input publication, token storage - reads the authoritative
            // tokens. Nothing mutates a token after this point: the state commit
            // above was finalized against exactly this sequence, so the KV
            // scatter and callbacks below run on the same authoritative prefix.
            NDArray::prepareSpecialUse({specArgmaxDevice}, {});
            // argmaxDst is either pinned staging (next host write is the next
            // step's stream-ordered D2H) or pageable stack memory (staged before
            // return), so no barrier is needed after this upload.
            auto finalizedUploadErr = sd::memory::CudaMemoryPool::memcpyAsync(
                            specArgmaxDevice->specialBuffer(), argmaxDst,
                            n * sizeof(LongType), cudaMemcpyHostToDevice, *stream);
            REQUIRE_TRUE(finalizedUploadErr == cudaSuccess, 0,
                         "autoregressive_decode: finalized token upload failed at step %d: %s",
                         step, cudaGetErrorString(finalizedUploadErr));
            NDArray::registerSpecialUse({specArgmaxDevice}, {});

            const int tokenOutBase = tokensGenerated;
            const int prefixToStore = std::min(n, std::max(0, maxNewTokens - tokensGenerated));
            bool tokensStoredOnDevice = false;

            if (useMtp || useMohp) {
                REQUIRE_TRUE(config->targetHiddenOutputIdx >= 0
                                 && config->targetHiddenOutputIdx < numPlanOutputs
                                 && planOutputs[config->targetHiddenOutputIdx] != nullptr,
                             0, "autoregressive_decode: target hidden output is unavailable for CUDA MTP");

                // The proposal loop above wrote predictor KV rows
                // [base, base + proposedCount - 1] exactly: one row per
                // executeMtpCuda call, positions base..base+K-1. Chained slots
                // (p >= 1) write rows with self-propagated predictor hidden;
                // a fully accepted step additionally commits rows beyond that
                // range (the correction/bonus row), which nothing else writes.
                // There is NO case where a committed row beyond
                // base + proposedCount - 1 was already correctly written, so
                // the previous `carryRow == proposedCount` bump (which claimed
                // base + proposedCount was already processed) was wrong: it
                // suppressed the only repair iteration covering the first
                // fully-accepted committed row and left a permanent hole in the
                // predictor KV cache (observed as acceptance collapse after the
                // first full accept in K=1).
                // PREDICTOR ROW GEOMETRY (packet 2): the proposal loop passed
                // TARGET positions base..base+K-1 to executeMtpCuda, so the
                // PREDICTOR rows written are [base-1, base+K-2] (r = P - 1).
                // In predictor-row coordinates (m = consumedCount):
                //   proposal write horizon (half-open): [base-1, base+K-1)
                //   retained consumed rows:             [base-1, base+m-1)
                //   rejected rows to mask:              [base+m-1, base+K-1)
                //   pending row after publication:      base+m-1
                //
                // Predictor-side accepted-prefix repair. Chained proposal calls
                // (slot>=1) wrote predictor KV rows [base+1, base+K-1] with each
                // draft's own recursively propagated hidden as the carry input,
                // but the reference contract pairs every retained position q with
                // the target's output hidden at q-1. A fully accepted K=1 step
                // leaves the bonus row unwritten by the prefix altogether. The
                // rerun above repairs only the target plan's KV/GDN state; the
                // predictor keeps its own position-keyed cache, so rewrite each
                // committed row here as fused(committed token, target hidden at
                // q-1), mirroring the target's accepted-prefix re-execution.
                // planOutputs holds the post-rerun hidden rows keyed by position
                // - base, so row j pairs position q-1 with token q.
                // TOKEN SOURCE (Stage 2): this loop reads the COMMITTED token
                // sequence from specArgmaxDevice[j+1]. The rerun-refresh argmax
                // goes to a dedicated mtpRerunScratch buffer and never aliases
                // this sequence, so repair can only ever consume tokens from the
                // authoritative emitted prefix.
                // NOTE (vLLM contract, unconditional repair): EVERY retained row
                // must pair (x_q, target h_{q-1}) - trusting a chained slot's
                // self-carried row poisons the predictor context from the first
                // accepted step on (observed: step 0 accepts via the
                // warmup-primed carry, every later slot-0 draft then diverges ->
                // 1-accept-per-run collapse). The rewrite runs for all committed
                // rows [base+1, base+consumedCount-1]; its executeMtpCuda call
                // both READS the carry installed above and then self-carries its
                // own output hidden, but that clobber is transient: the
                // epilogue's setMtpTargetCarryCuda below runs AFTER this loop and
                // is the last carry write of the step. The next carry reader is
                // the NEXT step's slot 0, whose plan executes (consuming the
                // epilogue value) before that step's first unconditional
                // self-carry fires - executeMtpCuda reads its carry input
                // during plan execution and only writes the self-carry
                // afterwards - so the epilogue carry is never consumed stale.
                // ADR 0106 Phase 2b: with the single-token commit, consumedCount is
                // 1 and no row is retained beyond the base: this loop is a no-op and
                // EVERY proposal row is hidden below. The repair machinery stays
                // for the multi-token contract's return.
                if (mtpRepairBatchReady && consumedCount > 1) {
                    // The batched plan consumes exactly the contiguous accepted
                    // prefix. Its row j is positioned at predictorBase+j and
                    // receives token[j] plus target hidden row[j].
                    p0RepairActive = false;
                    executeMtpRepairBatchCuda(consumedCount - 1, basePosition);
                    DSP_DIAG(KV_CACHE,
                             "MTP_PREFIX_REPAIR_BATCH step=%d predictorBase=%lld activeRows=%d "
                             "carryRow=%d - one fixed-width K/V-only forward",
                             step, (long long)basePosition, consumedCount - 1, carryRow);
                } else {
                    p0RepairActive = true;
                    for (int j = 0; j < consumedCount - 1; j++) {
                        // Scalar compatibility fallback: repair one row at a
                        // time using the retained [1,1] arrays.
                        LongType repairPosition = basePosition + 1 + j;
                        setMtpTargetCarryCuda(
                            planOutputs[config->targetHiddenOutputIdx], j);
                        setMtpNextInputCuda(specArgmaxDevice, j, repairPosition);
                        if (mtpRepairReady) executeMtpRepairCuda(repairPosition);
                        else executeMtpCuda(repairPosition, 0, false);
                        DSP_DIAG(KV_CACHE,
                                 "MTP_PREFIX_REPAIR step=%d targetPos=%lld predictorRow=%lld committedRow=%d "
                                 "carryRow=%d - rewriting predictor KV row with target hidden",
                                 step, (long long)repairPosition, (long long)(repairPosition - 1), j, carryRow);
                    }
                    p0RepairActive = false;
                }

                // All predictor rows at and beyond the pending row are future
                // state after this commit. Remask the entire tail, not merely
                // the suffix proposed by this step: adaptive K can shrink, and
                // rows left unmasked by a wider prior proposal would otherwise
                // become visible in a later predictor call.
                // nextMtpPosition = base+m is the next pending TARGET token
                // position; its predictor row is nextMtpPosition - 1 = retainedEnd.
                const LongType retainedPredictorEnd =
                    basePosition + static_cast<LongType>(consumedCount) - 1;  // exclusive
                LongType nextMtpPosition = basePosition + consumedCount;
                const bool mtpUsesCausalMask =
                    (config->mtpCausalMaskExtIdx >= 0 || config->mtpRepairCausalMaskExtIdx >= 0);
                const bool remaskTail = mtpUsesCausalMask && (retainedPredictorEnd < mtpMaskLen);
                if (remaskTail) {
                    REQUIRE_TRUE(retainedPredictorEnd >= 0, 0,
                                 "autoregressive_decode: CUDA MTP future-row mask start "
                                 "%lld invalid at step %d",
                                 (long long)retainedPredictorEnd, step);
                }

                if (!DSP_DIAG_ENABLED(KV_CACHE)) {
                    NDArray* targetHiddenRows = planOutputs[config->targetHiddenOutputIdx];
                    REQUIRE_TRUE(config->mtpPlanHandle != nullptr && config->mtpExtInputContext != nullptr
                                     && targetHiddenRows != nullptr
                                     && targetHiddenRows->rankOf() == 3,
                                 0, "autoregressive_decode: target hidden output must be rank 3 for CUDA MTP");
                    REQUIRE_TRUE(carryRow >= 0 && carryRow < targetHiddenRows->sizeAt(1)
                                     && targetHiddenRows->strideAt(2) == 1
                                     && config->mtpTargetHidden->lengthOf() == targetHiddenRows->sizeAt(2)
                                     && config->mtpTargetHidden->dataType() == targetHiddenRows->dataType(),
                                 0, "autoregressive_decode: CUDA MTP target carry row/shape/type mismatch");
                    REQUIRE_TRUE(nextMtpPosition >= 1, 0,
                                 "autoregressive_decode: CUDA MTP pending target position %lld maps "
                                 "to negative predictor row",
                                 (long long)nextMtpPosition);
                    REQUIRE_TRUE(specArgmaxDevice != nullptr
                                     && specArgmaxDevice->dataType() == DataType::INT64
                                     && carryRow >= 0 && carryRow < specArgmaxDevice->lengthOf(),
                                 0, "autoregressive_decode: invalid CUDA MTP next-token source");
                    const LongType nextPredictorRow = nextMtpPosition - 1;
                    const size_t rowBytes = static_cast<size_t>(targetHiddenRows->sizeAt(2))
                                            * targetHiddenRows->sizeOfT();
                    NDArray::prepareSpecialUse(
                        {config->mtpTargetHidden, config->mtpInputIds,
                         config->mtpPositionOffset, config->mtpCachePosition,
                         remaskTail ? config->mtpCausalMask : nullptr,
                         prefixToStore > 0 ? generatedTokenIds : nullptr},
                        {targetHiddenRows, specArgmaxDevice,
                         remaskTail ? config->mtpCausalMask : nullptr});
                    const void* hiddenSrc = static_cast<const char*>(targetHiddenRows->specialBuffer())
                                            + static_cast<size_t>(carryRow)
                                                  * targetHiddenRows->strideAt(1)
                                                  * targetHiddenRows->sizeOfT();
                    void* genTokensDst = (prefixToStore > 0)
                        ? static_cast<void*>(static_cast<char*>(generatedTokenIds->specialBuffer())
                                             + static_cast<size_t>(tokenOutBase) * sizeof(LongType))
                        : nullptr;
                    if (remaskTail) {
                        BUILD_SINGLE_SELECTOR(
                            config->mtpCausalMask->dataType(), mtpPostRepairEmitLauncher,
                            (stream, config->mtpCausalMask->specialBuffer(),
                             retainedPredictorEnd, mtpMaskLen, mtpMaskLen,
                             config->mtpTargetHidden->specialBuffer(), hiddenSrc, rowBytes,
                             config->mtpInputIds->specialBuffer(), specArgmaxDevice->specialBuffer(),
                             static_cast<LongType>(carryRow),
                             config->mtpPositionOffset->specialBuffer(),
                             config->mtpCachePosition->specialBuffer(),
                             nextPredictorRow, genTokensDst, static_cast<LongType>(prefixToStore)),
                            SD_FLOAT_TYPES);
                    } else {
                        mtpPostRepairEmitLauncher<float>(
                            stream, nullptr, 0, 0, 0,
                            config->mtpTargetHidden->specialBuffer(), hiddenSrc, rowBytes,
                            config->mtpInputIds->specialBuffer(), specArgmaxDevice->specialBuffer(),
                            static_cast<LongType>(carryRow),
                            config->mtpPositionOffset->specialBuffer(),
                            config->mtpCachePosition->specialBuffer(),
                            nextPredictorRow, genTokensDst, static_cast<LongType>(prefixToStore));
                    }
                    NDArray::registerSpecialUse(
                        {config->mtpTargetHidden, config->mtpInputIds,
                         config->mtpPositionOffset, config->mtpCachePosition,
                         remaskTail ? config->mtpCausalMask : nullptr,
                         prefixToStore > 0 ? generatedTokenIds : nullptr},
                        {targetHiddenRows, specArgmaxDevice,
                         remaskTail ? config->mtpCausalMask : nullptr});
                    tokensStoredOnDevice = true;
                } else {
                    if (remaskTail) {
                        NDArray::prepareSpecialUse({config->mtpCausalMask}, {config->mtpCausalMask});
                        BUILD_SINGLE_SELECTOR(config->mtpCausalMask->dataType(),
                                              maskCausalRangeLauncher,
                                              (stream, config->mtpCausalMask->specialBuffer(),
                                               retainedPredictorEnd, mtpMaskLen,
                                               mtpMaskLen),
                                              SD_FLOAT_TYPES);
                        NDArray::registerSpecialUse({config->mtpCausalMask}, {config->mtpCausalMask});
                    }

                    setMtpTargetCarryCuda(
                        planOutputs[config->targetHiddenOutputIdx], carryRow);
                    // Pending-input publication reads the FINALIZED upload: when the
                    // scalar rerun flipped the winner (verify A -> rerun B), the
                    // predictor must continue with B - the token the target actually
                    // emitted - not the superseded verification token.
                    setMtpNextInputCuda(
                        specArgmaxDevice, carryRow, nextMtpPosition);
                }
            }
            if (useDflash) {
                REQUIRE_TRUE(config->dflashTargetHiddenOutputIdx >= 0
                                 && config->dflashTargetHiddenOutputIdx < numPlanOutputs
                                 && planOutputs[config->dflashTargetHiddenOutputIdx] != nullptr,
                             0, "autoregressive_decode: DFlash2 target_hidden_states output unavailable");
                NDArray* targetHiddenRows = planOutputs[config->dflashTargetHiddenOutputIdx];
                const int rowsAvail = static_cast<int>(targetHiddenRows->sizeAt(1));
                const int rowsToCommit = std::min(consumedCount, std::min(rowsAvail, config->dflashBlockSize));
                if (rowsToCommit > 0 && basePosition + static_cast<LongType>(rowsToCommit) <= dflashKvCap) {
                    const size_t copyBytes = static_cast<size_t>(std::min(rowsAvail, config->dflashBlockSize))
                                             * static_cast<size_t>(targetHiddenRows->sizeAt(2))
                                             * targetHiddenRows->sizeOfT();
                    NDArray::prepareSpecialUse({dflashKvCtxHidden, dflashKvPosOffset}, {targetHiddenRows});
                    auto hErr = sd::memory::CudaMemoryPool::memcpyAsync(
                        dflashKvCtxHidden->specialBuffer(), targetHiddenRows->specialBuffer(),
                        copyBytes, cudaMemcpyDeviceToDevice, *stream);
                    REQUIRE_TRUE(hErr == cudaSuccess, 0,
                                 "autoregressive_decode: DFlash2 target hidden D2D copy failed: %s",
                                 cudaGetErrorString(hErr));
                    setDflashKvPosKernel<<<1, 1, 0, *stream>>>(
                        static_cast<LongType*>(dflashKvPosOffset->specialBuffer()), basePosition);
                    NDArray::registerSpecialUse({dflashKvCtxHidden, dflashKvPosOffset}, {targetHiddenRows});

                    mtpCarryEvent.syncIfCrossStream(*stream);
                    dflashKvPlan->bindRandomGenerator(planRandomGenerator);
                    Status kvStatus = dflashKvPlan->executeSteadyState(
                        dflashKvExtInputsVec.data(), config->dflashKvNumPlanExternalInputs,
                        dflashKvOutputsVec.data(), config->dflashKvNumPlanOutputs,
                        reinterpret_cast<void*>(const_cast<cudaStream_t*>(stream)));
                    REQUIRE_TRUE(kvStatus == Status::OK, 0,
                                 "autoregressive_decode: DFlash2 KV materialize plan failed at basePos=%lld status=%d",
                                 (long long)basePosition, static_cast<int>(kvStatus));

                    const int kvCount = 2 * config->dflashNumLayers;
                    for (int i = 0; i < kvCount; ++i) {
                        NDArray* srcKv = dflashKvOutputsVec[config->dflashKvOutputIndices[i]];
                        NDArray* dstKv = dflashKvBuffersVec[i];
                        REQUIRE_TRUE(srcKv != nullptr && dstKv != nullptr && srcKv->rankOf() == 4
                                         && srcKv->sizeOfT() == dstKv->sizeOfT(),
                                     0, "autoregressive_decode: DFlash2 KV output %d invalid", i);
                        const size_t rowBytes = static_cast<size_t>(dstKv->sizeAt(2))
                                                * static_cast<size_t>(dstKv->sizeAt(3))
                                                * dstKv->sizeOfT();
                        const size_t commitBytes = static_cast<size_t>(rowsToCommit) * rowBytes;
                        NDArray::prepareSpecialUse({dstKv}, {srcKv});
                        auto kvErr = sd::memory::CudaMemoryPool::memcpyAsync(
                            static_cast<char*>(dstKv->specialBuffer()) + static_cast<size_t>(basePosition) * rowBytes,
                            srcKv->specialBuffer(),
                            commitBytes, cudaMemcpyDeviceToDevice, *stream);
                        REQUIRE_TRUE(kvErr == cudaSuccess, 0,
                                     "autoregressive_decode: DFlash2 KV scatter %d failed: %s",
                                     i, cudaGetErrorString(kvErr));
                        NDArray::registerSpecialUse({dstKv}, {srcKv});
                    }
                    p0.predictorRepairForwards++;
                }
            }

            // (Finalized-emission reconstruction, acceptance counting, and the
            // finalized sequence upload were moved ABOVE the predictor repair
            // and publication block - see the FINALIZED EMISSION SEQUENCE
            // comment there.)

            // -- Store accepted tokens to generatedTokenIds ------------------------
            // Coalesce the contiguous [0..storedCount) prefix into one D2D copy
            // instead of issuing one 8-byte memcpyAsync per emitted token.
            if (prefixToStore > 0 && !tokensStoredOnDevice) {
                NDArray::prepareSpecialUse({generatedTokenIds}, {specArgmaxDevice});
                void* dstPtr = static_cast<char*>(generatedTokenIds->specialBuffer())
                               + static_cast<size_t>(tokenOutBase) * sizeof(LongType);
                auto storeErr = sd::memory::CudaMemoryPool::memcpyAsync(
                    dstPtr, specArgmaxDevice->specialBuffer(),
                    static_cast<size_t>(prefixToStore) * sizeof(LongType),
                    cudaMemcpyDeviceToDevice, *stream);
                REQUIRE_TRUE(storeErr == cudaSuccess, 0,
                             "autoregressive_decode: speculative token store failed at step %d: %s",
                             step, cudaGetErrorString(storeErr));
                NDArray::registerSpecialUse({generatedTokenIds}, {specArgmaxDevice});
            }
            // storedCount is the outer int declared above (not re-declared here):
            // decode::advancePositions/learnNgramTokens and the SEAM_WATCH/timing
            // diagnostics below all read this same step-scoped variable.
            storedCount = decode::commitTokenPrefix(
                config, argmaxDst, n, maxNewTokens, tokensGenerated,
                [&](int outputIndex, int row, LongType tok) {
                    // EMIT_LOGITS: per-token provenance (verify row vs the
                    // accepted-prefix rerun) for divergence localization against
                    // the CPU mirror.
                    if (emitLogitsDiag) {
                        const bool fromRerun = row == 0 && rerunRow0Hashed;
                        DSP_DIAG(VERIFY, "EMIT_LOGITS t=%d token=%lld source=%s row=%d hash=%016llx",
                                 outputIndex, (long long)tok, fromRerun ? "rerun" : "verifyRow", row,
                                 fromRerun ? rerunLogitsHash
                                           : (row < static_cast<int>(verifyRowHashes.size()) ? verifyRowHashes[row] : 0ull));
                    }
                });

            // SEAM_WATCH Observation D: finalized commit. All decision fields are
            // already in the slot (Observation C); fill the finalized fields and
            // emit the complete record. Host-only data - no new sync needed.
            if (seamSlot != nullptr) {
                seamSlot->acceptedDrafts = acceptedDrafts;
                seamSlot->provisionalConsumed = 1 + acceptedDrafts;
                seamSlot->finalizedConsumed = consumedCount;
                seamSlot->storedCount = storedCount;
                seamSlot->basePosition = basePosition;
                const int ne = std::min(n, 8);
                seamSlot->emittedCount = ne;
                for (int i = 0; i < ne; i++) seamSlot->emittedTokens[i] = argmaxDst[i];
                seamSlot->nextPosition = basePosition + consumedCount;
                seamSlot->pendingTok = argmaxDst[consumedCount - 1];
                DSP_DIAG(KV_CACHE,
                         "SEAM_WATCH_A step=%d globalBegin=%d basePos=%lld "
                         "predTok=%lld predRope=%lld predCache=%lld "
                         "predMask[col0=%lld n=%d]=[%g,%g,%g,%g,%g,%g]",
                         step, seamSlot->globalBegin, (long long)basePosition,
                         (long long)seamSlot->predTok, (long long)seamSlot->predRope,
                         (long long)seamSlot->predCache,
                         (long long)seamSlot->predMaskCol0, seamSlot->predMaskCount,
                         seamSlot->predMaskCols[0], seamSlot->predMaskCols[1],
                         seamSlot->predMaskCols[2], seamSlot->predMaskCols[3],
                         seamSlot->predMaskCols[4], seamSlot->predMaskCols[5]);
                DSP_DIAG(KV_CACHE,
                         "SEAM_WATCH_B step=%d globalBegin=%d curPos=%lld W=%d activeWin=%d "
                         "remainingOutput=%d draftCap=%d maxPropose=%d proposed=%d specK=%d "
                         "deviceAsl=%lld inputIds=[%lld,%lld,%lld] "
                         "mask[col0=%lld n=%d] r0=[%g,%g,%g,%g] r1=[%g,%g,%g,%g]",
                         step, seamSlot->globalBegin,
                         (long long)seamSlot->currentPositionBase,
                         seamSlot->windowMax, seamSlot->activeWindow,
                         seamSlot->remainingOutput, seamSlot->outputDraftCapacity,
                         seamSlot->maxPropose, seamSlot->proposedCount, seamSlot->effectiveK,
                         (long long)seamSlot->deviceAsl,
                         (long long)seamSlot->targetInputIds[0],
                         (long long)seamSlot->targetInputIds[1],
                         (long long)seamSlot->targetInputIds[2],
                         (long long)seamSlot->targetMaskCol0, seamSlot->targetMaskCount,
                         seamSlot->targetMaskCols[0], seamSlot->targetMaskCols[1],
                         seamSlot->targetMaskCols[2], seamSlot->targetMaskCols[3],
                         seamSlot->targetMaskCols[4], seamSlot->targetMaskCols[5],
                         seamSlot->targetMaskCols[6], seamSlot->targetMaskCols[7]);
                DSP_DIAG(KV_CACHE,
                         "SEAM_WATCH_C step=%d globalBegin=%d drafts=[%lld,%lld] "
                         "argmax=[%lld,%lld,%lld] logitsRow0=[%g,%g,%g,%g] "
                         "accepted=%d provisional=%d",
                         step, seamSlot->globalBegin,
                         (long long)seamSlot->draftIds[0], (long long)seamSlot->draftIds[1],
                         (long long)seamSlot->argmaxRows[0], (long long)seamSlot->argmaxRows[1],
                         (long long)seamSlot->argmaxRows[2],
                         seamSlot->logitsRow0Top[0], seamSlot->logitsRow0Top[1],
                         seamSlot->logitsRow0Top[2], seamSlot->logitsRow0Top[3],
                         seamSlot->acceptedDrafts, seamSlot->provisionalConsumed);
                DSP_DIAG(KV_CACHE,
                         "SEAM_WATCH_D step=%d globalBegin=%d globalEnd=%d "
                         "emitted=[%lld,%lld,%lld,%lld] stored=%d finalizedConsumed=%d "
                         "nextPos=%lld pendingTok=%lld path=%s",
                         step, seamSlot->globalBegin,
                         seamSlot->globalBegin + seamSlot->emittedCount,
                         (long long)seamSlot->emittedTokens[0],
                         (long long)seamSlot->emittedTokens[1],
                         (long long)seamSlot->emittedTokens[2],
                         (long long)seamSlot->emittedTokens[3],
                         seamSlot->storedCount, seamSlot->finalizedConsumed,
                         (long long)seamSlot->nextPosition,
                         (long long)seamSlot->pendingTok,
                         consumedCount > 1 ? "multirow-rerun"
                             : acceptedDrafts > 0 ? "rerun"
                             : proposedCount > 0 ? "scalar-rerun"
                             : "scalar-no-proposal");
            }

            // Gated diagnostic event: the first speculative steps carry the whole
            // correctness story (which drafts were proposed, what the target's
            // per-row argmaxes were, where acceptance stopped). All values are
            // host-side data already produced by the existing D2H sync.
            DSP_DIAG(KV_CACHE,
                     "SPEC_STEP step=%d basePos=%lld proposed=%d accepted=%d stored=%d "
                     "draft=[%lld,%lld,%lld,%lld] argmaxRaw=[%lld,%lld,%lld,%lld,%lld] "
                     "r0=[%.6f,%.6f,%.6f,%.6f] r1=[%.6f,%.6f,%.6f,%.6f]",
                     step, (long long)basePosition, proposedCount, acceptedDrafts,
                     storedCount,
                     (long long)draftIds[0], (long long)draftIds[1],
                     (long long)draftIds[2], (long long)draftIds[3],
                     (long long)argmaxRaw[0], (long long)argmaxRaw[1],
                     (long long)argmaxRaw[2], (long long)argmaxRaw[3],
                     (long long)argmaxRaw[4],
                     specLogitsSample[0], specLogitsSample[1],
                     specLogitsSample[2], specLogitsSample[3],
                     specLogitsSample[4], specLogitsSample[5],
                     specLogitsSample[6], specLogitsSample[7]);
            DSP_DIAG(KV_CACHE,
                     "EMITTED_STEP step=%d basePos=%lld emitted=[%lld,%lld,%lld,%lld,%lld] "
                     "(n=%d) - authoritative committed sequence for this step",
                     step, (long long)basePosition,
                     (long long)argmaxDst[0], n > 1 ? (long long)argmaxDst[1] : -1LL,
                     n > 2 ? (long long)argmaxDst[2] : -1LL,
                     n > 3 ? (long long)argmaxDst[3] : -1LL,
                     n > 4 ? (long long)argmaxDst[4] : -1LL,
                     n);

            // Commit the base KV output only after the accepted-prefix re-run has
            // selected the authoritative plan outputs (ONNX path; GGUF scatters in graph).
            if (!config->planOwnsKvScatter &&
                config->kvOutputIndices != nullptr && staticKvBuffers != nullptr && numKvPairs > 0) {
                std::vector<KvScatterEntry> entries(2 * numKvPairs);
                std::vector<NDArray*> scatterWrites;
                std::vector<NDArray*> scatterReads;
                scatterWrites.reserve(2 * numKvPairs);
                scatterReads.reserve(2 * numKvPairs);
                for (int kv = 0; kv < 2 * numKvPairs; kv++) {
                    int kvOutIdx = config->kvOutputIndices[kv];
                    NDArray* presentKv = planOutputs[kvOutIdx];
                    NDArray* staticBuf = staticKvBuffers[kv];
                    REQUIRE_TRUE(presentKv != nullptr && staticBuf != nullptr, 0,
                                 "autoregressive_decode speculative: null KV at step %d kv=%d", step, kv);
                    entries[kv].srcPtr  = presentKv->specialBuffer();
                    entries[kv].dstPtr  = staticBuf->specialBuffer();
                    entries[kv].heads   = presentKv->sizeAt(1);
                    entries[kv].srcSeqLen = presentKv->sizeAt(2);
                    entries[kv].dstSeqLen = staticBuf->sizeAt(2);
                    entries[kv].dim     = presentKv->sizeAt(3);
                    entries[kv].lastPos = presentKv->sizeAt(2) - 1;
                    entries[kv].cachePos = basePosition;
                    scatterWrites.push_back(staticBuf);
                    scatterReads.push_back(presentKv);
                }
                NDArray::prepareSpecialUse(scatterWrites, scatterReads);
                kvScatterBatched(entries.data(), 2 * numKvPairs,
                                 staticKvBuffers[0]->dataType(), context);
                NDArray::registerSpecialUse(scatterWrites, scatterReads);
            }

            // Advance and expose exactly the tokens that were actually stored. This
            // happens after rerun/state commit so rejected draft rows never become
            // next-step inputs, even transiently. Batch the contiguous range of
            // storedCount positions into one launch per mask instead of up to
            // 3*storedCount single-element launches.
            if (storedCount > 0) {
                const LongType writtenBegin = currentPosition;
                const LongType writtenEnd = currentPosition + static_cast<LongType>(storedCount);
                const LongType causalBegin = config->planOwnsKvScatter ? writtenBegin : (writtenBegin + 1);
                const LongType causalEnd = config->planOwnsKvScatter ? writtenEnd : (writtenEnd + 1);
                currentPosition = writtenEnd;

                if (causalMask != nullptr && causalBegin < causalMaskLen && causalEnd > 0) {
                    NDArray::prepareSpecialUse({causalMask}, {causalMask});
                    BUILD_SINGLE_SELECTOR(causalMask->dataType(), unmaskCausalRangeLauncher,
                                          (stream, causalMask->specialBuffer(),
                                           causalBegin, causalEnd, causalMaskLen),
                                          SD_FLOAT_TYPES);
                    NDArray::registerSpecialUse({causalMask}, {causalMask});
                }
                if (!attnMaskAliasesCausal && writtenBegin < maxKvLen && writtenEnd > 0) {
                    NDArray::prepareSpecialUse({attentionMask}, {attentionMask});
                    BUILD_SINGLE_SELECTOR(attentionMask->dataType(), unmaskAttentionRangeLauncher,
                                          (stream, attentionMask->specialBuffer(),
                                           writtenBegin, writtenEnd, maxKvLen),
                                          SD_COMMON_TYPES);
                    NDArray::registerSpecialUse({attentionMask}, {attentionMask});
                }
                if (attnMaskReformat != nullptr && writtenBegin < attnMaskReformatLen && writtenEnd > 0) {
                    NDArray::prepareSpecialUse({attnMaskReformat}, {attnMaskReformat});
                    BUILD_SINGLE_SELECTOR(attnMaskReformat->dataType(), unmaskCausalRangeLauncher,
                                          (stream, attnMaskReformat->specialBuffer(),
                                           writtenBegin, writtenEnd, attnMaskReformatLen),
                                          SD_FLOAT_TYPES);
                    NDArray::registerSpecialUse({attnMaskReformat}, {attnMaskReformat});
                }
            }
            // At a terminal boundary the window is no longer a verification
            // scratch mask: hide every unconsumed KV row, including accepted EOS.
            // Row zero now exposes exactly the committed prefix; publish it to
            // every window row without changing the nonterminal verifier mask.
            if ((shouldStop || tokensGenerated >= callStopTokens) && useWindowSubstrate) {
                if (seamSlot != nullptr) {
                    seamSlot->terminalNormalizeRan = true;
                    seamSlot->exitPath = (shouldStop ? "terminal-stop" : "terminal-budget");
                }
                if (config->windowGridMask != nullptr) {
                    publishCommittedWindowPrefix(stream, config->windowGridMask, currentPosition);
                }
            }

            // Defer positionIds update into the fused speculative tail scalar kernel below.
            const bool updateSpecPosIds = (storedCount > 0 && positionIds != nullptr);

            // -- Update n-gram tables from the verified emission sequence ---------
            // Rejected drafts are never learned. MTP has its own persistent state.
            if (useNgram) {
                decode::learnNgramTokens(argmaxDst, storedCount, specPreviousToken,
                    specCurrentToken, ngramTable, trigramTable,
                    [&](int row, LongType previous, LongType current, LongType token) {
                        DSP_DIAG(KV_CACHE,
                                 "NGRAM_PUT spec step=%d previous=%lld current=%lld next=%lld "
                                 "order3=%d i=%d stored=%d",
                                 step, (long long)previous, (long long)current, (long long)token,
                                 previous >= 0 ? 1 : 0, row, storedCount);
                    });
            }

            LongType nextTokenId = argmaxDst[storedCount - 1];

            // Restore activeWindow to base value (proposals will be set fresh next step)
            config->activeWindow = (specK > 0) ? 1 : config->activeWindow;

            // Timing
            decode::recordStep(loopStep, tokensGenerated, stepTimesMs, stepTokenCounts);

            // Phase boundary: emission, stop-check and the terminal window-mask normalize
            // above are all finished; what remains this step is next-step input publication
            // (the "tail" phase below).
            auto tStopCheck = stepTimingEnabled ? std::chrono::high_resolution_clock::now() : stepStart;

            // Publish the terminal input/position too; the last output is pending,
            // not consumed. This is part of the same prefix commit as a live step.
            // -- Embedding lookup and input updates for next step -----------------
            if (config->embeddingsExtIdx >= 0) {
                REQUIRE_TRUE(nextTokenId >= 0 && nextTokenId < vocabSize, 0,
                             "autoregressive_decode speculative: nextTokenId=%lld out of range at step %d.",
                             (long long)nextTokenId, step);
                NDArray::prepareSpecialUse({decodeEmbedding}, {embeddingTable});
                BUILD_SINGLE_SELECTOR(embeddingTable->dataType(), embedLookupLauncher,
                                      (stream, embeddingTable->specialBuffer(),
                                       decodeEmbedding->specialBuffer(),
                                       nextTokenId, hidden, embTableRowStride),
                                      SD_COMMON_TYPES);
                NDArray::registerSpecialUse({decodeEmbedding}, {embeddingTable});
            }
            // Fuse positionIds + inputIds[0] + up to two GGUF in-graph position scalars
            // into one 1-thread launch and one prepareSpecialUse/registerSpecialUse bracket.
            // inputIds is W-wide in window mode and the kernel writes element 0 only: read AND write.
            {
                NDArray* scalar0Arr = nullptr;
                LongType scalar0Val = 0;
                NDArray* scalar1Arr = nullptr;
                LongType scalar1Val = 0;
                static thread_local std::vector<std::pair<NDArray*, LongType>> extraScalars;
                extraScalars.clear();
                decode::publishPositionScalars(config, extInputs, numExtInputs, currentPosition,
                    [&](NDArray* scalar, LongType value) {
                        if (scalar0Arr == nullptr) {
                            scalar0Arr = scalar;
                            scalar0Val = value;
                        } else if (scalar1Arr == nullptr) {
                            scalar1Arr = scalar;
                            scalar1Val = value;
                        } else {
                            extraScalars.emplace_back(scalar, value);
                        }
                    });
                static thread_local std::vector<NDArray*> specTailWrites;
                static thread_local std::vector<NDArray*> specTailReads;
                specTailWrites.clear();
                specTailReads.clear();
                if (updateSpecPosIds) specTailWrites.push_back(positionIds);
                specTailWrites.push_back(inputIds);
                specTailReads.push_back(inputIds);
                if (scalar0Arr != nullptr) specTailWrites.push_back(scalar0Arr);
                if (scalar1Arr != nullptr) specTailWrites.push_back(scalar1Arr);
                NDArray::prepareSpecialUse(specTailWrites, specTailReads);
                updateSpeculativeTailScalarsKernel<<<scalarUpdateDims.x, scalarUpdateDims.y, scalarUpdateDims.z, *stream>>>(
                    updateSpecPosIds ? positionIds->specialBuffer() : nullptr, currentPosition,
                    inputIds->specialBuffer(), nextTokenId,
                    scalar0Arr != nullptr ? scalar0Arr->specialBuffer() : nullptr, scalar0Val,
                    scalar1Arr != nullptr ? scalar1Arr->specialBuffer() : nullptr, scalar1Val);
                NDArray::registerSpecialUse(specTailWrites, specTailReads);
                for (const auto& extra : extraScalars) {
                    NDArray::prepareSpecialUse({extra.first}, {});
                    updatePositionIdsKernel<<<scalarUpdateDims.x, scalarUpdateDims.y, scalarUpdateDims.z, *stream>>>(
                        extra.first->specialBuffer(), extra.second);
                    NDArray::registerSpecialUse({extra.first}, {});
                }
            }

            // Step timing breakdown (speculative path)
            if (stepTimingEnabled) {
                auto tLoopEnd = std::chrono::high_resolution_clock::now();
                auto planUs = std::chrono::duration_cast<std::chrono::microseconds>(tPlanEnd - stepStart).count();
                auto totalStepUs = std::chrono::duration_cast<std::chrono::microseconds>(tLoopEnd - stepStart).count();
                DSP_DIAG(KV_CACHE,
                         "DECODE_STEP_TIMING step=%d path=SPECULATIVE total=%lldus plan=%lldus "
                         "proposed=%d accepted=%d",
                         step, totalStepUs, planUs, proposedCount, storedCount);
                // Host phase ledger: proposals+wire -> plan launch -> acceptance sync ->
                // state commit -> emission -> next-step input updates, plus the gap
                // since the previous speculative step ended.
                auto us = [](auto a, auto b) {
                    return static_cast<long long>(
                        std::chrono::duration_cast<std::chrono::microseconds>(b - a).count());
                };
                const long long interStepUs = prevSpecStepEnd.time_since_epoch().count() == 0
                    ? -1LL : us(prevSpecStepEnd, stepStart);
                DSP_DIAG(TIMING,
                         "SPEC_STEP_PHASES step=%d total=%lldus interStep=%lldus wire=%lldus "
                         "plan=%lldus acceptSync=%lldus commit=%lldus emit=%lldus tail=%lldus "
                         "proposed=%d consumed=%d",
                         step, us(stepStart, tLoopEnd), interStepUs, us(stepStart, tWireEnd),
                         us(tWireEnd, tPlanEnd), us(tPlanEnd, tAcceptanceSynced),
                         us(tAcceptanceSynced, tStateCommitted), us(tStateCommitted, tStopCheck),
                         us(tStopCheck, tLoopEnd), proposedCount, consumedCount);
                prevSpecStepEnd = tLoopEnd;
            }

            // Balance the prepareSpecialUse({sampledToken}, {logitsOutput}) called above.
            // In the speculative path we don't use sampledToken - registerSpecialUse to
            // keep the CUDA-graph-capture bookkeeping symmetric.
            NDArray::registerSpecialUse({sampledToken}, {logitsOutput});

            return !shouldStop;  // finalized prefix; skip the scalar path
        }

        // -- Phase 1 scalar path (W=1 or no proposals this step) -----------------
        // Restore activeWindow to 1 in case the speculative path set it but proposedCount==0.
        if (useSpeculative && proposedCount == 0) {
            config->activeWindow = 1;
        }

        const TokenSampleConfig stepSampleConfig = decode::scalarSampleConfig(
            config, resolvedTokenSampleRootSeed, step, temperature, topK, topP, repPenalty, stopTokenIds);

        // Only sampling penalties read the token history. A view of the tokens so far has a new
        // length every step, and each new shape costs a device shape buffer (alloc, H2D, sync),
        // so the view is built only when the policy reads it.
        TokenSampleResult sampleResult;
        // Gated by tokenSamplePolicyReadsHistory, not unconditionally on step>0:
        // only the repetition/frequency/presence penalties of a SAMPLE read
        // history (token_sample.h), and building the view costs a device shape
        // buffer (alloc, H2D, sync) per step regardless. The bound is
        // tokensGenerated, not step: a speculative step can commit several
        // tokens, and generatedTokenIds is populated by output slot
        // (commitTokenPrefix's outputIndex), i.e. exactly [0, tokensGenerated).
        NDArray* history = nullptr;
        if (tokenSamplePolicyReadsHistory(stepSampleConfig)) {
            std::vector<LongType> range = {0, static_cast<LongType>(tokensGenerated)};
            history = tokensGenerated > 0 ? (*generatedTokenIds)(range, true) : inputIds;
        }
        if (useWindowSubstrate && logitsRank == 3 && logitsSeqLen > 1) {
            if (logitsOutput->ordering() == 'c'
                    && shape::strideDescendingCAscendingF(logitsOutput->shapeInfo())
                    && logitsOutput->strideAt(2) == 1
                    && logitsOutput->strideAt(1) == logitsVocab) {
                if (cachedLogitsRow0ShapeInfo == nullptr
                        || cachedLogitsRow0Dtype != logitsOutput->dataType()
                        || cachedLogitsRow0Vocab != logitsVocab) {
                    cachedLogitsRow0ShapeInfo = ConstantShapeHelper::getInstance().createShapeInfo(
                        logitsOutput->dataType(), 'c', {1, 1, logitsVocab});
                    cachedLogitsRow0Dtype = logitsOutput->dataType();
                    cachedLogitsRow0Vocab = logitsVocab;
                }
                NDArray logitsRow0Borrow(logitsOutput->dataBuffer(), cachedLogitsRow0ShapeInfo,
                                         logitsOutput->getContext(), logitsOutput->offset());
                tokenSamplePolicy(&logitsRow0Borrow, sampledToken, history,
                                  stepSampleConfig, &sampleResult, context,
                                  samplerCompilationPolicy);
            } else {
                // operator()(idx) flat format: {dim0Start,dim0End, dim1Start,dim1End, dim2Start,dim2End}
                std::vector<LongType> sliceIdx{0, 1, 0, 1, 0, logitsVocab};
                NDArray* logitsSliceCuda = (*logitsOutput)(sliceIdx, true);
                tokenSamplePolicy(logitsSliceCuda, sampledToken, history,
                                  stepSampleConfig, &sampleResult, context,
                                  samplerCompilationPolicy);
                delete logitsSliceCuda;
            }
        } else {
            tokenSamplePolicy(logitsOutput, sampledToken, history,
                              stepSampleConfig, &sampleResult, context,
                              samplerCompilationPolicy);
        }
        if (history != inputIds) delete history;

        NDArray::registerSpecialUse({sampledToken}, {logitsOutput});

        // Early D2H + event overlap on clean scalar steps: enqueue the 8-byte
        // sampledToken D2H copy and record tokenReady.event RIGHT AFTER argmax
        // so updateAttentionMask / fusedScalarPostSampleUpdate overlap on the GPU
        // while the host wakes up immediately on tokenReady.event instead of
        // stalling behind cudaStreamSynchronize.
        const int curPipeSlot = pendingScalar.active ? (pendingScalar.slot ^ 1) : 0;
        LongType* tokenDst = pinnedTokenId ? (pinnedTokenId + curPipeSlot) : &stackTokenId;
        cudaEvent_t curTokenReadyEvent = tokenReady.slotEvent(curPipeSlot);
        *tokenDst = 0;
        const bool useTokenReadyEventOverlap =
            (curTokenReadyEvent != nullptr) &&
            !DSP_DIAG_ENABLED(KV_CACHE) &&
            !DSP_DIAG_ENABLED(VERIFY) &&
            !seamWatchEnabled &&
            (pinnedPlanOutputSamples == nullptr) &&
            (pinnedCommittedStateSamples == nullptr) &&
            (!useWindowSubstrate || !useSpeculative);
        if (useTokenReadyEventOverlap) {
            auto earlyReadErr = sd::memory::CudaMemoryPool::memcpyAsync(
                tokenDst, sampledToken->specialBuffer(), sizeof(LongType),
                cudaMemcpyDeviceToHost, *stream);
            REQUIRE_TRUE(earlyReadErr == cudaSuccess, 0,
                         "autoregressive_decode: early sampled token readback copy failed at step %d: %s",
                         step, cudaGetErrorString(earlyReadErr));
            auto evRecErr = cudaEventRecord(curTokenReadyEvent, *stream);
            REQUIRE_TRUE(evRecErr == cudaSuccess, 0,
                         "autoregressive_decode: tokenReady event record failed at step %d: %s",
                         step, cudaGetErrorString(evRecErr));
        }

        if (DSP_DIAG_ENABLED(VERIFY)) {
            LongType emitted = -1;
            cudaMemcpyAsync(&emitted, sampledToken->specialBuffer(), sizeof(LongType), cudaMemcpyDeviceToHost,
                            *stream);
            const unsigned long long hash = logitsRowHash(stream, logitsOutput->dataType(),
                                                          logitsOutput->specialBuffer(), logitsVocab);
            DSP_DIAG(VERIFY, "EMIT_LOGITS t=%d token=%lld source=scalar row=0 hash=%016llx",
                     tokensGenerated, (long long)emitted, hash);
        }

        // -- Tier 1a: Record output slot for fused pre-sync token store --
        // Stored directly on the decode stream by fusedScalarPostSampleUpdateKernel
        // below (alongside mask/position/input_ids updates) so we eliminate a separate
        // 8-byte D2D cudaMemcpyAsync driver call per decode step.
        const int generatedTokenSlot = tokensGenerated;
        tokensGenerated++;

        // -- Tier 1b: Pre-sync GPU work --
        // Everything below until the cudaStreamSynchronize only depends on
        // currentPosition (CPU counter) and plan output pointers (already on
        // device). None of it needs the token ID from D2H. Launching these
        // kernels BEFORE the sync overlaps their GPU execution with the
        // async D2H copy and hides their latency behind the sync wait.
        //
        // Advance position BEFORE updates for the NEXT decode step.
        const auto position = decode::advancePosition(currentPosition, config->planOwnsKvScatter);
        const LongType kvJustWritten = position.written;

        // P02 K-RE-ENABLE STATE MAINTENANCE (corrected semantics): when drafting is OFF but MTP resources exist,
        // run the maintenance forward BEFORE the epilogue publishes the new
        // (carry, pending-input) pair. The maintenance forward must consume
        // the pair for the token the target JUST consumed at kvJustWritten:
        // (target hidden for kvJustWritten-1, token at kvJustWritten). The
        // previous implementation ran AFTER installing (h(currentPosition),
        // token@currentPosition), which (a) skipped the predictor KV row for
        // the just-consumed token and (b) left the recursive-draft side
        // effects of executeMtpCuda in place (retained carry = predictor's
        // own output, retained input = its draft) - so re-enabling K resumed
        // from (draft, predictor_hidden) instead of the authoritative
        // (token, target_hidden) pair. By running the forward on the
        // just-consumed pair FIRST, its chain mutations are then overwritten
        // by the epilogue's authoritative publication below; the predictor KV
        // gains exactly the row the next draft step would have needed, and
        // the retained pending pair is the target-conditioned one.
        if (!useMtp
                && config->mtpPlanHandle != nullptr && config->mtpExtInputContext != nullptr
                && config->targetHiddenOutputIdx >= 0
                && config->targetHiddenOutputIdx < numPlanOutputs
                && planOutputs[config->targetHiddenOutputIdx] != nullptr) {
            // CONSUME THE SAVED PRE-STEP PAIR:
            // the previous step's epilogue published the pending pair
            // (inputToken@currentPosition, h(currentPosition-1)) - the exact
            // pair the target JUST consumed at currentPosition. The input
            // token is ALREADY in config->mtpInputIds; sampledToken is the
            // NEWLY EMITTED token, NOT the consumed input, so re-publishing
            // it here wrote the next token into the previous token's KV row
            // (encoded-oracle signature: key 702 where 701 is required).
            // Only the SCALARS need re-publishing (target row = kvJustWritten
            // - 1); the pair content is untouched, then the maintenance
            // forward consumes it. The epilogue below afterwards overwrites
            // the recursive-carry side effects with the authoritative
            // (h(currentPosition-1 output), token@currentPosition) pair.
            setMtpNextInputCuda(config->mtpInputIds, 0, kvJustWritten);
            executeMtpCuda(kvJustWritten, 0, false);
        }

        // P02 K-RE-ENABLE STATE PUBLICATION: publish the carry/pending input
        // whenever MTP metadata exists - NOT only while useMtp. When the
        // adaptive policy drops K to 0 (useMtp=false), this epilogue is the
        // only thing keeping the predictor's state aligned with the live
        // sequence; without it, re-raising K mid-session resumes speculation
        // from a stale (carry, pending-input, cache_position) triple: the
        // predictor KV/carry must never resume from a stale state.
        // Cost: two small D2D
        // copies per step, gated on metadata presence, not on speculating.
        if (useMtp
                || (config->mtpPlanHandle != nullptr && config->mtpExtInputContext != nullptr
                    && config->targetHiddenOutputIdx >= 0
                    && config->targetHiddenOutputIdx < numPlanOutputs
                    && planOutputs[config->targetHiddenOutputIdx] != nullptr)) {
            setMtpTargetCarryCuda(planOutputs[config->targetHiddenOutputIdx], 0);
            setMtpNextInputCuda(sampledToken, 0, currentPosition);
        }

        // -- KV scatter - copy present KV into static buffers --
        // Moved BEFORE sync: scatter only needs currentPosition (CPU counter)
        // and plan output device pointers. Both are available without the token
        // ID. Since scatter and the next plan execution are on the same stream,
        // CUDA ordering guarantees scatter completes before the next read.
        // Skip manual scatter when the plan's native KV scatter is active
        // (planOwnsKvScatter) - executeKvScatterPostExec handles it with its
        // own device-side position counter via executeSteadyState.
        if (!config->planOwnsKvScatter &&
            config->kvOutputIndices != nullptr && staticKvBuffers != nullptr && numKvPairs > 0) {
            // Build batched KV scatter entries and ownership lists.
            std::vector<KvScatterEntry> entries(2 * numKvPairs);
            std::vector<NDArray*> scatterWrites;
            std::vector<NDArray*> scatterReads;
            scatterWrites.reserve(2 * numKvPairs);
            scatterReads.reserve(2 * numKvPairs);
            for (int kv = 0; kv < 2 * numKvPairs; kv++) {
                int kvOutIdx = config->kvOutputIndices[kv];
                NDArray* presentKv = planOutputs[kvOutIdx];
                NDArray* staticBuf = staticKvBuffers[kv];

                REQUIRE_TRUE(kvOutIdx >= 0 && kvOutIdx < numPlanOutputs, 0,
                             "autoregressive_decode: KV output index %d out of range [0,%d) "
                             "at step %d kv=%d",
                             kvOutIdx, numPlanOutputs, step, kv);
                REQUIRE_TRUE(presentKv != nullptr, 0,
                             "autoregressive_decode: KV output[%d] (planOutput[%d]) is null "
                             "at step %d - plan did not produce this output.",
                             kv, kvOutIdx, step);
                REQUIRE_TRUE(staticBuf != nullptr, 0,
                             "autoregressive_decode: static KV buffer[%d] is null at step %d.",
                             kv, step);
                REQUIRE_TRUE(presentKv->specialBuffer() != nullptr, 0,
                             "autoregressive_decode: KV output[%d] has null device buffer "
                             "at step %d - stale or uninitialized output.",
                             kv, step);
                REQUIRE_TRUE(staticBuf->specialBuffer() != nullptr, 0,
                             "autoregressive_decode: static KV[%d] has null device buffer "
                             "at step %d - buffer was freed or never allocated.",
                             kv, step);

                entries[kv].srcPtr = presentKv->specialBuffer();
                entries[kv].dstPtr = staticBuf->specialBuffer();
                entries[kv].heads = presentKv->sizeAt(1);
                entries[kv].srcSeqLen = presentKv->sizeAt(2);
                entries[kv].dstSeqLen = staticBuf->sizeAt(2);
                entries[kv].dim = presentKv->sizeAt(3);
                entries[kv].lastPos = presentKv->sizeAt(2) - 1;
                entries[kv].cachePos = kvJustWritten;  // currentPosition - 1
                scatterWrites.push_back(staticBuf);
                scatterReads.push_back(presentKv);
            }

            REQUIRE_TRUE(staticKvBuffers[0] != nullptr, 0,
                         "autoregressive_decode: staticKvBuffers[0] is null at step %d - "
                         "cannot determine KV data type for scatter.",
                         step);
            NDArray::prepareSpecialUse(scatterWrites, scatterReads);
            kvScatterBatched(entries.data(), 2 * numKvPairs,
                             staticKvBuffers[0]->dataType(), context);
            NDArray::registerSpecialUse(scatterWrites, scatterReads);
        }

        // Fused scalar post-sample state update: combines attentionMask unmask,
        // generatedTokenIds store, causalMask unmask, attnMaskReformat unmask,
        // positionIds update, next-step inputIds + GGUF position scalars, and
        // (when tokenReady.event overlap is active and causal/reformat masks are
        // absent) next-step embedding lookup into a single launch right after
        // tokenReady.event so GPU work runs immediately without waiting for host sync.
        const bool doAttnMask = (!attnMaskAliasesCausal && kvJustWritten >= 0 && kvJustWritten < maxKvLen);
        const bool fuseAttnMask = doAttnMask && supportsFusedAttnMaskDtype(attentionMask->dataType());
        if (doAttnMask && !fuseAttnMask) {
            NDArray::prepareSpecialUse({attentionMask}, {attentionMask});
            BUILD_SINGLE_SELECTOR(attentionMask->dataType(), updateAttentionMaskLauncher,
                                  (stream, attentionMask->specialBuffer(), kvJustWritten, maxKvLen),
                                  SD_COMMON_TYPES);
            NDArray::registerSpecialUse({attentionMask}, {attentionMask});
        }

        if (pleWindowMode) {
            // Non-proposing step on a W-wide substrate: advance PLE history past inputIds[0]
            // BEFORE fusedScalarPostSampleUpdateKernel overwrites inputIds[0] with sampledToken.
            NDArray::prepareSpecialUse({pleDeviceParams.get()}, {inputIds, pleDeviceParams.get()});
            advancePleHistoryFromDeviceTokensKernel<<<scalarUpdateDims.x, scalarUpdateDims.y, scalarUpdateDims.z, *stream>>>(
                inputIds->specialBuffer(),
                1,
                reinterpret_cast<LongType*>(pleDeviceParams->specialBuffer()),
                config->pleNgramSize);
            NDArray::registerSpecialUse({pleDeviceParams.get()}, {inputIds, pleDeviceParams.get()});
        }

        const bool preSyncNextStepUpdated = (tokensGenerated < callStopTokens);
        bool preSyncEmbedUpdated = false;
        bool didCausalOrReformat = false;
        {
            const LongType causalMaskUnmaskPos = position.causal;
            const bool doCausal = (causalMask != nullptr && causalMaskUnmaskPos >= 0 && causalMaskUnmaskPos < causalMaskLen);
            const LongType attnReformatUnmaskPos = kvJustWritten;
            const bool doAttnReformat = (attnMaskReformat != nullptr && attnReformatUnmaskPos >= 0 && attnReformatUnmaskPos < attnMaskReformatLen);
            didCausalOrReformat = doCausal || doAttnReformat;
            const bool fuseAttnReformat = doAttnReformat && (!doCausal || attnMaskReformat->dataType() == causalMask->dataType());
            const bool canPreSyncEmbed = useTokenReadyEventOverlap && preSyncNextStepUpdated &&
                                         (config->embeddingsExtIdx >= 0) &&
                                         (embeddingTable != nullptr) && (decodeEmbedding != nullptr);
            const bool fuseEmbedIntoScalar = canPreSyncEmbed && !doCausal && !doAttnReformat;

            NDArray* posScalar0Arr = nullptr;
            NDArray* posScalar1Arr = nullptr;
            if (preSyncNextStepUpdated) {
                decode::publishPositionScalars(config, extInputs, numExtInputs, currentPosition,
                    [&](NDArray* scalar, LongType) {
                        if (posScalar0Arr == nullptr) posScalar0Arr = scalar;
                        else if (posScalar1Arr == nullptr) posScalar1Arr = scalar;
                    });
            }

            static thread_local std::vector<NDArray*> fuseReads;
            static thread_local std::vector<NDArray*> fuseWrites;
            fuseReads.clear();
            fuseWrites.clear();
            fuseReads.push_back(sampledToken);
            fuseWrites.push_back(generatedTokenIds);
            if (fuseAttnMask) {
                fuseReads.push_back(attentionMask);
                fuseWrites.push_back(attentionMask);
            }
            if (doCausal) {
                fuseReads.push_back(causalMask);
                fuseWrites.push_back(causalMask);
            }
            if (fuseAttnReformat) {
                fuseReads.push_back(attnMaskReformat);
                fuseWrites.push_back(attnMaskReformat);
            }
            fuseWrites.push_back(positionIds);
            if (preSyncNextStepUpdated) {
                fuseReads.push_back(inputIds);
                fuseWrites.push_back(inputIds);
                if (posScalar0Arr != nullptr) fuseWrites.push_back(posScalar0Arr);
                if (posScalar1Arr != nullptr) fuseWrites.push_back(posScalar1Arr);
            }
            if (fuseEmbedIntoScalar) {
                fuseReads.push_back(embeddingTable);
                fuseWrites.push_back(decodeEmbedding);
            }

            NDArray::prepareSpecialUse(fuseWrites, fuseReads);
            void* genDst = static_cast<char*>(generatedTokenIds->specialBuffer()) +
                           static_cast<size_t>(generatedTokenSlot) * sizeof(LongType);
            void* attnMaskBuf = fuseAttnMask ? attentionMask->specialBuffer() : nullptr;
            const DataType attnMaskDtype = fuseAttnMask ? attentionMask->dataType() : DataType::INT64;
            void* causalBuf = doCausal ? causalMask->specialBuffer() : nullptr;
            void* reformatBuf = fuseAttnReformat ? attnMaskReformat->specialBuffer() : nullptr;
            void* inputIdsBuf = preSyncNextStepUpdated ? inputIds->specialBuffer() : nullptr;
            void* posScalar0Buf = posScalar0Arr != nullptr ? posScalar0Arr->specialBuffer() : nullptr;
            void* posScalar1Buf = posScalar1Arr != nullptr ? posScalar1Arr->specialBuffer() : nullptr;

            if (fuseEmbedIntoScalar) {
                BUILD_SINGLE_SELECTOR(embeddingTable->dataType(), fusedScalarPostSampleEmbedLauncher,
                                      (stream, sampledToken->specialBuffer(), genDst,
                                       attnMaskBuf, kvJustWritten, maxKvLen, attnMaskDtype,
                                       positionIds->specialBuffer(), currentPosition,
                                       inputIdsBuf, logitsVocab, posScalar0Buf, posScalar1Buf,
                                       embeddingTable->specialBuffer(), decodeEmbedding->specialBuffer(),
                                       vocabSize, hidden, embTableRowStride),
                                      SD_COMMON_TYPES);
                preSyncEmbedUpdated = true;
            } else if (doCausal || fuseAttnReformat) {
                const DataType maskDtype = doCausal ? causalMask->dataType() : attnMaskReformat->dataType();
                BUILD_SINGLE_SELECTOR(maskDtype, fusedScalarPostSampleUpdateLauncher,
                                      (stream, sampledToken->specialBuffer(), genDst,
                                       attnMaskBuf, kvJustWritten, maxKvLen, attnMaskDtype,
                                       causalBuf, causalMaskUnmaskPos, causalMaskLen,
                                       reformatBuf, attnReformatUnmaskPos, attnMaskReformatLen,
                                       positionIds->specialBuffer(), currentPosition,
                                       inputIdsBuf, logitsVocab, posScalar0Buf, posScalar1Buf),
                                      SD_FLOAT_TYPES);
            } else {
                fusedScalarPostSampleUpdateLauncher<float>(
                    stream, sampledToken->specialBuffer(), genDst,
                    attnMaskBuf, kvJustWritten, maxKvLen, attnMaskDtype,
                    nullptr, 0, 0, nullptr, 0, 0,
                    positionIds->specialBuffer(), currentPosition,
                    inputIdsBuf, logitsVocab, posScalar0Buf, posScalar1Buf);
            }
            NDArray::registerSpecialUse(fuseWrites, fuseReads);

            if (preSyncNextStepUpdated && !pleWindowMode && pleNgramArr != nullptr && pleDeviceParams != nullptr) {
                NDArray::prepareSpecialUse({pleNgramArr, pleDeviceParams.get()}, {sampledToken, pleDeviceParams.get()});
                updatePleNgramIdsFromDeviceTokenKernel<<<scalarUpdateDims.x, scalarUpdateDims.y, scalarUpdateDims.z, *stream>>>(
                    sampledToken->specialBuffer(),
                    logitsVocab,
                    reinterpret_cast<LongType*>(pleDeviceParams->specialBuffer()),
                    pleNgramArr->specialBuffer(),
                    config->pleNgramSize,
                    config->pleHeadsPerNgram,
                    config->pleEosTokenId);
                NDArray::registerSpecialUse({pleNgramArr, pleDeviceParams.get()}, {sampledToken, pleDeviceParams.get()});
            }

            if (doAttnReformat && !fuseAttnReformat) {
                NDArray::prepareSpecialUse({attnMaskReformat}, {attnMaskReformat});
                BUILD_SINGLE_SELECTOR(attnMaskReformat->dataType(), updateCausalMaskLauncher,
                                      (stream, attnMaskReformat->specialBuffer(), attnReformatUnmaskPos, attnMaskReformatLen),
                                      SD_FLOAT_TYPES);
                NDArray::registerSpecialUse({attnMaskReformat}, {attnMaskReformat});
            }

            if (canPreSyncEmbed && !preSyncEmbedUpdated) {
                NDArray::prepareSpecialUse({decodeEmbedding}, {embeddingTable, sampledToken});
                BUILD_SINGLE_SELECTOR(embeddingTable->dataType(), embedLookupFromDeviceTokenLauncher,
                                      (stream, embeddingTable->specialBuffer(),
                                       decodeEmbedding->specialBuffer(),
                                       sampledToken->specialBuffer(),
                                       vocabSize, hidden, embTableRowStride),
                                      SD_COMMON_TYPES);
                NDArray::registerSpecialUse({decodeEmbedding}, {embeddingTable, sampledToken});
                preSyncEmbedUpdated = true;
            }
        }

        // Keep embedLookupKernel post-sync so cudaStreamSynchronize does NOT wait for
        // embedding gather GPU execution; embedLookup overlaps with step N+1's CPU
        // preReplaySync while fusedScalarPostSampleUpdateKernel handles all 1-thread
        // scalar updates pre-sync.

        // The token budget is exhausted (tokensGenerated was advanced above):
        // this step is the terminal publication, so the window mask must expose
        // only the committed prefix - the proposing path's terminal rule. A
        // budget of one never proposes, so it always terminates here.
        if (useWindowSubstrate && tokensGenerated >= callStopTokens && config->windowGridMask != nullptr) {
            publishCommittedWindowPrefix(stream, config->windowGridMask, currentPosition);
        }

        // -- D2H token readback via pinned memory --
        // Read sampled token ID back to host (single int64).
        // Issue D2H copy on the SAME stream as the argmax kernel - FIFO ordering
        // guarantees the copy starts after argmax completes.
        // Using pinned memory enables true async DMA (no driver bounce buffer).
        //
        // All GPU work that doesn't need the token ID (KV scatter, mask updates,
        // position updates) is launched ABOVE this point. The sync below waits for
        // everything on the stream, including those overlapped kernels.
        auto tSyncStart = stepTimingEnabled ? std::chrono::high_resolution_clock::now() : stepStart;
        if (!useTokenReadyEventOverlap) {
            auto tokenReadErr = sd::memory::CudaMemoryPool::memcpyAsync(tokenDst, sampledToken->specialBuffer(),
                            sizeof(LongType), cudaMemcpyDeviceToHost, *stream);
            REQUIRE_TRUE(tokenReadErr == cudaSuccess, 0,
                         "autoregressive_decode: sampled token readback copy failed at step %d: %s",
                         step, cudaGetErrorString(tokenReadErr));
        }
        // Gated diagnostic D2H (rides the sync below - no new sync points):
        // sample the first 8 logits of the live row for cross-pipeline value
        // comparison against the MTP rerun's top-8 probe (the 1536-vs-5218 flip).
        float scalarLogitsSample[8] = {};
        if (DSP_DIAG_ENABLED(KV_CACHE) && logitsOutput->lengthOf() >= 8
                && logitsOutput->dataType() == DataType::FLOAT32) {
            sd::memory::CudaMemoryPool::memcpyAsync(scalarLogitsSample, logitsOutput->specialBuffer(),
                            8 * sizeof(float), cudaMemcpyDeviceToHost, *stream);
        }
        const bool curStepSettled =
            (targetPhaseBefore == graph::PlanPhase::REPLAYING) &&
            (targetPhaseAfter == graph::PlanPhase::REPLAYING) &&
            (plan->getMidExecutionCompileCount() == targetSettledBefore.compiles) &&
            (plan->getLastExecSegmentsWarmup() == 0) &&
            (plan->getLastExecSegmentsCaptured() == 0) &&
            (plan->getLastExecSegmentsFailed() == 0);
        const bool canPipelineCurrentStep =
            allowScalarPipelineStatic &&
            useTokenReadyEventOverlap &&
            curStepSettled &&
            preSyncNextStepUpdated &&
            (config->embeddingsExtIdx < 0 || preSyncEmbedUpdated) &&
            !tokenSamplePolicyReadsHistory(stepSampleConfig) &&
            (scalarNoEarlyStop || !didCausalOrReformat) &&
            (tokensGenerated < callStopTokens) &&
            (step + 1 < maxNewTokens);

        // When recurrent state commit is deferred past tokenReady.event on a pipelined
        // scalar step (allowed only when scalarNoEarlyStop holds, so step t will never
        // be rolled back), enqueue commitRecurrentState() on *stream right after
        // tokenReady.event and before waiting on step t-1 so GPU D2D copies overlap
        // host wakeup and finish before step t+1 replays in stream FIFO order.
        bool recurrentCommittedForPipeline = false;
        if (canPipelineCurrentStep && commitAfterTokenReadback && !scalarNoRecurrentState) {
            commitRecurrentState();
            recurrentCommittedForPipeline = true;
        }

        decode::Step curCommitStep = loopStep;
        if (pendingScalar.active) {
            // Drain step t-1 AFTER step t has been enqueued on the GPU stream so step t
            // launches with ~0 host-GPU bubble while the host wakes up on step t-1.
            plan->noteHostWait();
            const cudaError_t prevSyncErr = cudaEventSynchronize(tokenReady.slotEvent(pendingScalar.slot));
            REQUIRE_TRUE(prevSyncErr == cudaSuccess, 0,
                         "autoregressive_decode: pipelined tokenReady event sync failed at step %d: %s",
                         pendingScalar.loopStep.index, cudaGetErrorString(prevSyncErr));
            if (plan->checkKvScatterStatus() != Status::OK) {
                const std::string detail = nestedPlanFailureDetail();
                REQUIRE_TRUE(false, 0, "%s [autoregressive_decode KV scatter step=%d]",
                             detail.c_str(), pendingScalar.loopStep.index);
            }
            const LongType prevTokenId = pinnedTokenId[pendingScalar.slot];
            int prevTokensGen = pendingScalar.tokensGeneratedAfter;
            decode::Clock::time_point prevCommitEnded = decode::Clock::now();
            const bool prevMore = decode::commitScalarStep(
                config, pendingScalar.loopStep, prevTokenId, pendingScalar.logitsVocab,
                prevTokensGen, stopMatcher, repetitionMatcher, stepTimesMs, stepTokenCounts,
                [] {}, [] {}, [&](decode::Clock::time_point ended) { prevCommitEnded = ended; });
            if (!prevMore) {
                // Early stop/repetition fired at step t-1 while step t was already queued on GPU:
                // drain step t and roll back counters/scalars/mask to step t-1's exact boundary.
                sd::DebugHelper::syncForHostRead(stream, "autoregressive_decode: pipeline stop rollback drain");
                tokensGenerated = pendingScalar.tokensGeneratedAfter;
                currentPosition = pendingScalar.positionAfter;
                if (doAttnMask && attentionMask != nullptr &&
                    attentionMask->ordering() == 'c' && attentionMask->strideAt(-1) == 1 &&
                    kvJustWritten >= 0 && kvJustWritten < maxKvLen) {
                    NDArray::prepareSpecialUse({attentionMask}, {attentionMask});
                    cudaMemsetAsync(
                        static_cast<char*>(attentionMask->specialBuffer()) +
                            static_cast<size_t>(kvJustWritten) * attentionMask->sizeOfT(),
                        0, attentionMask->sizeOfT(), *stream);
                    NDArray::registerSpecialUse({attentionMask}, {attentionMask});
                }
                if (inputIds != nullptr) {
                    NDArray::prepareSpecialUse({inputIds}, {inputIds});
                    updateInputIdsKernel<<<scalarUpdateDims.x, scalarUpdateDims.y, scalarUpdateDims.z, *stream>>>(
                        inputIds->specialBuffer(), prevTokenId);
                    NDArray::registerSpecialUse({inputIds}, {inputIds});
                }
                if (positionIds != nullptr) {
                    NDArray::prepareSpecialUse({positionIds}, {});
                    updatePositionIdsKernel<<<scalarUpdateDims.x, scalarUpdateDims.y, scalarUpdateDims.z, *stream>>>(
                        positionIds->specialBuffer(), currentPosition);
                    NDArray::registerSpecialUse({positionIds}, {});
                }
                decode::publishPositionScalars(config, extInputs, numExtInputs, currentPosition,
                    [&](NDArray* scalar, LongType value) {
                        NDArray::prepareSpecialUse({scalar}, {});
                        updatePositionIdsKernel<<<scalarUpdateDims.x, scalarUpdateDims.y, scalarUpdateDims.z, *stream>>>(
                            scalar->specialBuffer(), value);
                        NDArray::registerSpecialUse({scalar}, {});
                    });
                pendingScalar.active = false;
                return false;
            }
            curCommitStep.started = prevCommitEnded;
            if (canPipelineCurrentStep) {
                pendingScalar.active = true;
                pendingScalar.slot = curPipeSlot;
                pendingScalar.loopStep = curCommitStep;
                pendingScalar.tokensGeneratedAfter = tokensGenerated;
                pendingScalar.positionAfter = currentPosition;
                pendingScalar.logitsVocab = logitsVocab;
                return true;
            }
            pendingScalar.active = false;
        } else if (canPipelineCurrentStep) {
            pendingScalar.active = true;
            pendingScalar.slot = curPipeSlot;
            pendingScalar.loopStep = loopStep;
            pendingScalar.tokensGeneratedAfter = tokensGenerated;
            pendingScalar.positionAfter = currentPosition;
            pendingScalar.logitsVocab = logitsVocab;
            return true;
        }

        // Host readback: the sampled token drives the host decode loop (callback,
        // stop matcher, n-gram tables, next input). Stream-scoped; capture is
        // rejected at entry. Throws with the CUDA cause on a stream error.
        plan->noteHostWait();  // THE one host wait of a steady-state decode step
        if (useTokenReadyEventOverlap) {
            const cudaError_t evSyncErr = cudaEventSynchronize(curTokenReadyEvent);
            REQUIRE_TRUE(evSyncErr == cudaSuccess, 0,
                         "autoregressive_decode: tokenReady event sync failed at step %d: %s",
                         step, cudaGetErrorString(evSyncErr));
        } else {
            sd::DebugHelper::syncForHostRead(stream, "autoregressive_decode: sampled token readback");
        }
        // Async scatter status precedes the already-required readback on this
        // stream. Reject even a final-token failure without another host wait.
        if (plan->checkKvScatterStatus() != Status::OK) {
            const std::string detail = nestedPlanFailureDetail();
            REQUIRE_TRUE(false, 0, "%s [autoregressive_decode KV scatter step=%d]", detail.c_str(), step);
        }
        // commitAfterTokenReadback (declared above, Step 2b) enqueues the
        // recurrent-state commit AFTER syncForHostRead returns so the host does
        // not stall waiting for D2D state copies. Stream FIFO ordering guarantees
        // the copies complete before the next step's graph replay (and the final
        // syncForHostRead at exit drains them on the terminal token), while their
        // GPU execution overlaps with host post-sync + next-step frozen_fast_path.
        if (commitAfterTokenReadback && !recurrentCommittedForPipeline) {
            commitRecurrentState();
        }
        emitCommittedStateSamples(step);
        // NOTE: mask slices here reflect the already-advanced next-step state (the
        // advance kernels launch before this sync); the KV rows are the payload -
        // they hold exactly what this step committed.
        dumpStepInputSlices("scalar", step, currentPosition - 1);
        emitPlanOutputFingerprints();
        auto tSyncEnd = stepTimingEnabled ? std::chrono::high_resolution_clock::now() : stepStart;
        LongType nextTokenId = *tokenDst;
        // NO-CANDIDATE TERMINAL (token_sample_semantics.h): token_sample yields
        // V = logitsVocab when every logit of the row is masked. Reject it HERE,
        // at the one host readback, before ANY consumer (callback, n-gram tables,
        // stop/repetition matchers, MTP chain, input_ids, embedding gather). The
        // check is against the LOGITS vocabulary - embeddingTable is a [1,1]
        // dummy whenever embeddingsExtIdx < 0 (SDX, in-graph-KV pipelines), and
        // the plan's in-graph gather does not range-check under DSP. The device
        // writes already issued for this step (generatedTokenIds slot, MTP
        // pending input) are never consumed: the op fails here.
        return decode::commitScalarStep(
            config, curCommitStep, nextTokenId, logitsVocab, tokensGenerated,
            stopMatcher, repetitionMatcher, stepTimesMs, stepTokenCounts,
            [] {},  // CUDA output/count already committed on-stream before readback.
            [&] {

        // Gated diagnostic event: per-step scalar-path record (host-side counters
        // and the already-synced token only - no additional device reads or syncs).
        // Mirrors the CPU helper's SCALAR_STEP event for step-level divergence
        // localization.
        DSP_DIAG(KV_CACHE, "SCALAR_STEP step=%d pos=%lld tok=%lld proposed=%d "
                 "r0=[%.6f,%.6f,%.6f,%.6f] logits8=[%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f]",
                 step, (long long)(currentPosition - 1), (long long)nextTokenId,
                 proposedCount,
                 scalarLogitsSample[0], scalarLogitsSample[1],
                 scalarLogitsSample[2], scalarLogitsSample[3],
                 scalarLogitsSample[0], scalarLogitsSample[1], scalarLogitsSample[2],
                 scalarLogitsSample[3], scalarLogitsSample[4], scalarLogitsSample[5],
                 scalarLogitsSample[6], scalarLogitsSample[7]);

        // ADR 0106 Phase 2: learn the verified scalar transition.
        if (useNgram) {
            decode::learnNgramTokens(&nextTokenId, 1, specPreviousToken,
                specCurrentToken, ngramTable, trigramTable,
                [&](int, LongType previous, LongType current, LongType token) {
                    DSP_DIAG(KV_CACHE,
                             "NGRAM_PUT scalar step=%d previous=%lld current=%lld next=%lld order3=%d",
                             step, (long long)previous, (long long)current,
                             (long long)token, previous >= 0 ? 1 : 0);
                });
        }

            }, [&](decode::Clock::time_point) {  // Non-terminal backend continuation.
        // -- Step 6: Embedding lookup + next-step scalars --
        // Embedding lookup stays post-sync so cudaStreamSynchronize returns as soon as
        // sampledToken D2H completes and embedLookup overlaps with next-step preReplaySync.
        // When preSyncNextStepUpdated is true, fusedScalarPostSampleUpdateKernel already
        // wrote input_ids and GGUF position scalars before sync.
        if (config->embeddingsExtIdx >= 0) {
            REQUIRE_TRUE(nextTokenId >= 0 && nextTokenId < vocabSize, 0,
                         "autoregressive_decode: nextTokenId=%lld out of range [0,%lld) at step %d. "
                         "Argmax/sampling returned an invalid token ID.",
                         (long long)nextTokenId, (long long)vocabSize, step);
            if (!preSyncEmbedUpdated) {
                NDArray::prepareSpecialUse({decodeEmbedding}, {embeddingTable});
                BUILD_SINGLE_SELECTOR(embeddingTable->dataType(), embedLookupLauncher,
                                      (stream, embeddingTable->specialBuffer(),
                                       decodeEmbedding->specialBuffer(),
                                       nextTokenId, hidden, embTableRowStride),
                                      SD_COMMON_TYPES);
                NDArray::registerSpecialUse({decodeEmbedding}, {embeddingTable});
            }
        }
        if (!preSyncNextStepUpdated) {
            // Update input_ids: set to next token (needs nextTokenId from D2H)
            // inputIds is W-wide in window mode and the kernel writes element 0 only: read AND write.
            NDArray::prepareSpecialUse({inputIds}, {inputIds});
            updateInputIdsKernel<<<scalarUpdateDims.x, scalarUpdateDims.y, scalarUpdateDims.z, *stream>>>(
                inputIds->specialBuffer(),
                nextTokenId);
            NDArray::registerSpecialUse({inputIds}, {inputIds});

            if (!pleWindowMode && pleNgramArr != nullptr && pleDeviceParams != nullptr) {
                NDArray::prepareSpecialUse({pleNgramArr, pleDeviceParams.get()}, {pleDeviceParams.get()});
                updatePleNgramIdsFromHostTokenKernel<<<scalarUpdateDims.x, scalarUpdateDims.y, scalarUpdateDims.z, *stream>>>(
                    nextTokenId,
                    reinterpret_cast<LongType*>(pleDeviceParams->specialBuffer()),
                    pleNgramArr->specialBuffer(),
                    config->pleNgramSize,
                    config->pleHeadsPerNgram,
                    config->pleEosTokenId);
                NDArray::registerSpecialUse({pleNgramArr, pleDeviceParams.get()}, {pleDeviceParams.get()});
            }

            // -- Update in-graph KV cache scalars (GGUF pattern) --
            // position_offset and cache_position are scalar ext inputs that the
            // attention op reads for RoPE position and KV write position.
            decode::publishPositionScalars(config, extInputs, numExtInputs, currentPosition,
                [&](NDArray* scalar, LongType value) {
                    NDArray::prepareSpecialUse({scalar}, {});
                    updatePositionIdsKernel<<<scalarUpdateDims.x, scalarUpdateDims.y, scalarUpdateDims.z, *stream>>>(scalar->specialBuffer(), value);
                    NDArray::registerSpecialUse({scalar}, {});
                });
        }

        // Per-step timing breakdown (gated behind executionTimingEnabled only - print every step)
        // Note: "preSyncGpu" = argmax + KV scatter + mask/posId updates (all before sync).
        //       "syncOnly" = just the cudaStreamSynchronize wait.
        //       "postSync" = embed lookup + input_ids update + GGUF scalars.
        if (stepTimingEnabled) {
            auto tLoopEnd = std::chrono::high_resolution_clock::now();
            auto wireUs = std::chrono::duration_cast<std::chrono::microseconds>(tWireEnd - stepStart).count();
            auto planUs = std::chrono::duration_cast<std::chrono::microseconds>(tPlanEnd - tWireEnd).count();
            auto preSyncGpuUs = std::chrono::duration_cast<std::chrono::microseconds>(tSyncStart - tPlanEnd).count();
            auto syncOnlyUs = std::chrono::duration_cast<std::chrono::microseconds>(tSyncEnd - tSyncStart).count();
            auto postSyncUs = std::chrono::duration_cast<std::chrono::microseconds>(tLoopEnd - tSyncEnd).count();
            auto totalStepUs = std::chrono::duration_cast<std::chrono::microseconds>(tLoopEnd - stepStart).count();
            DSP_DIAG(KV_CACHE,
                     "DECODE_STEP_TIMING step=%d path=SCALAR total=%lldus wire=%lldus plan=%lldus "
                     "preSyncGpu=%lldus syncOnly=%lldus postSync=%lldus",
                     step, totalStepUs, wireUs, planUs,
                     preSyncGpuUs, syncOnlyUs, postSyncUs);
        }
            });
    }, [&] { settledSteps.close(stepTimesMs.size()); });

    if (pendingScalar.active) {
        plan->noteHostWait();
        const cudaError_t evSyncErr = cudaEventSynchronize(tokenReady.slotEvent(pendingScalar.slot));
        REQUIRE_TRUE(evSyncErr == cudaSuccess, 0,
                     "autoregressive_decode: pending scalar pipeline drain failed at step %d: %s",
                     pendingScalar.loopStep.index, cudaGetErrorString(evSyncErr));
        if (plan->checkKvScatterStatus() != Status::OK) {
            const std::string detail = nestedPlanFailureDetail();
            REQUIRE_TRUE(false, 0, "%s [autoregressive_decode KV scatter step=%d]",
                         detail.c_str(), pendingScalar.loopStep.index);
        }
        int pendingTokensGen = pendingScalar.tokensGeneratedAfter;
        decode::commitScalarStep(
            config, pendingScalar.loopStep, pinnedTokenId[pendingScalar.slot],
            pendingScalar.logitsVocab, pendingTokensGen,
            stopMatcher, repetitionMatcher, stepTimesMs, stepTokenCounts,
            [] {}, [] {}, [&](decode::Clock::time_point) {});
        settledSteps.close(stepTimesMs.size());
        pendingScalar.active = false;
    }

    // Draft model: rows of committed tokens the last window never forwarded. A continuation call prefills nothing for
    // the draft, so [0, currentPosition) must be valid when this call returns (enqueued; the final sync below drains it).
    if (useDraft) {
        draftKvEnd = std::min(draftKvEnd, currentPosition);
        while (draftKvEnd < currentPosition) {
            if (draftKvEnd == draftFirstPosition) {
                executeDraftCuda(draftY0Device, 0, draftKvEnd, -1, false);
            } else {
                executeDraftCuda(generatedTokenIds, draftKvEnd - draftFirstPosition - 1, draftKvEnd, -1, false);
            }
            draftKvEnd++;
        }
    }

    // -- Final sync --
    p0.hostWaitBoundaries++;
    // Host readback: drains the queued async D2H samples into the pinned host
    // rings (read just below) and must complete before cudaFreeHost releases
    // those pinned buffers - an in-flight DMA into freed pinned memory is a
    // use-after-free. Stream-scoped; capture is rejected at entry; throws on error.
    plan->noteHostWait();  // once per decode call, not per step
    sd::DebugHelper::syncForHostRead(stream, "autoregressive_decode: final snapshot drain before pinned free");
    if (captureMtpInputs) {
        tensorDiagnostics.drainTensorSnapshots(reinterpret_cast<void*>(*stream), true);
    }
    emitCommittedStateSamples(maxNewTokens - 1);
    emitPreExecStateSamples(maxNewTokens - 1);

    // Free pinned memory (Tier 1c)
    if (pinnedTokenId != nullptr) {
        cudaFreeHost(pinnedTokenId);
        pinnedTokenId = nullptr;
    }
    if (pinnedPlanOutputSamples != nullptr) {
        cudaFreeHost(pinnedPlanOutputSamples);
        pinnedPlanOutputSamples = nullptr;
    }
    if (pinnedCommittedStateSamples != nullptr) {
        cudaFreeHost(pinnedCommittedStateSamples);
        pinnedCommittedStateSamples = nullptr;
    }
    if (pinnedPreExecStateSamples != nullptr) {
        cudaFreeHost(pinnedPreExecStateSamples);
        pinnedPreExecStateSamples = nullptr;
    }

    // -- ADR 0106 Phase 2: free speculative decode resources --
    if (pinnedArgmax != nullptr) {
        cudaFreeHost(pinnedArgmax);
        pinnedArgmax = nullptr;
    }
    if (pinnedValidity != nullptr) {
        cudaFreeHost(pinnedValidity);
        pinnedValidity = nullptr;
    }
    if (specValidityDevice != nullptr) {
        delete specValidityDevice;
        specValidityDevice = nullptr;
    }
    if (pinnedDraftIds != nullptr) {
        cudaFreeHost(pinnedDraftIds);
        pinnedDraftIds = nullptr;
    }
    if (specArgmaxDevice != nullptr) {
        delete specArgmaxDevice;
        specArgmaxDevice = nullptr;
    }
    if (mtpDraftDevice != nullptr) {
        delete mtpDraftDevice;
        mtpDraftDevice = nullptr;
    }
    if (pinnedSampledAccepted != nullptr) {
        cudaFreeHost(pinnedSampledAccepted);
        pinnedSampledAccepted = nullptr;
    }
    if (pinnedDraftProb != nullptr) {
        cudaFreeHost(pinnedDraftProb);
        pinnedDraftProb = nullptr;
    }
    if (draftY0Device != nullptr) {
        delete draftY0Device;
        draftY0Device = nullptr;
    }
    if (mtpRerunScratch != nullptr) {
        delete mtpRerunScratch;
        mtpRerunScratch = nullptr;
    }
    // Free the deep pre-verification recurrent snapshots (owned scratch NDArrays
    // captured D2D before each verification execution; never alias the live ext
    // inputs, see the stateSnapshotArrays declaration above).
    for (size_t s = 0; s < stateSnapshotArrays.size(); ++s) {
        if (stateSnapshotArrays[s] != nullptr) {
            delete stateSnapshotArrays[s];
            stateSnapshotArrays[s] = nullptr;
        }
    }
    stateSnapshotArrays.clear();
    stateSnapshotExtIdx.clear();
    // Free the shared-KV row snapshots (verdict-c fix): one owned buffer per
    // KV pair, rows [base, base+K) per step.
    for (size_t kv = 0; kv < kvRowSnapshots.size(); ++kv) {
        if (kvRowSnapshots[kv] != nullptr) {
            delete kvRowSnapshots[kv];
            kvRowSnapshots[kv] = nullptr;
        }
    }
    kvRowSnapshots.clear();
    kvRowSnapshotRows.clear();
    kvRowSnapshotSources.clear();
    kvRowSnapshotBase = -1;

    // -- Write token count --
    tokenCount->p(0, static_cast<LongType>(tokensGenerated));

    // -- Compute timing stats --
    auto loopEnd = std::chrono::high_resolution_clock::now();
    double totalMs = std::chrono::duration<double, std::milli>(loopEnd - loopStart).count();

    timingInfo->p(7, static_cast<float>(totalSpeculativeProposed));
    timingInfo->p(8, static_cast<float>(totalSpeculativeAccepted));
    timingInfo->p(9, static_cast<float>(speculativeStepCount));
    if (!stepTimesMs.empty()) {
        double avgMs = totalMs / stepTimesMs.size();
        // Throughput counts finalized emitted tokens; latency remains per step.
        double tokPerSec = totalMs > 0.0 ? (tokensGenerated * 1000.0 / totalMs) : 0.0;

        std::vector<double> sorted = stepTimesMs;
        std::sort(sorted.begin(), sorted.end());
        double p50 = sorted[sorted.size() / 2];
        double p99 = sorted[std::min<size_t>(sorted.size() - 1,
                                              sd::sd_cast<double, size_t>(sorted.size() * 0.99))];

        timingInfo->p(0, static_cast<float>(totalMs));
        timingInfo->p(1, static_cast<float>(avgMs));
        timingInfo->p(2, static_cast<float>(tokPerSec));
        timingInfo->p(3, static_cast<float>(p50));
        timingInfo->p(4, static_cast<float>(p99));
    }
    // Steady-state throughput: only the steps after the last one that compiled,
    // captured, warmed up or failed a segment (an empty window when none settled).
    settledSteps.publish(stepTimesMs, stepTokenCounts, timingInfo);
    p0.finalizedTokens = tokensGenerated;
    p0.proposals = totalSpeculativeProposed;
    p0.acceptedDrafts = totalSpeculativeAccepted;
    p0.speculativeSteps = static_cast<int>(speculativeStepCount);
    if (config->nativeFinishReason == 1 && timingInfo->lengthOf() > 6) {
        timingInfo->p(6, -1.0f);
    }

    // -- Cleanup internal allocations --
    // decodeEmbedding is NOT deleted - it's prefillEmbeddings, owned by the caller.
    delete sampledToken;
    if (internalMask != nullptr) {
        delete internalMask;
    }
    if (internalPosIds != nullptr) {
        delete internalPosIds;
    }
    // ADR 0106 Phase 2: free internally-allocated window tensors (ONNX speculative path).
    // Only free if we allocated them above; externally-provided tensors are caller-owned.
    if (internalWindowGridMask != nullptr) {
        config->windowGridMask = nullptr;   // clear pointer so caller doesn't double-free
        delete internalWindowGridMask;
    }
    if (internalWindowPositionGrid != nullptr) {
        config->windowPositionGrid = nullptr;
        delete internalWindowPositionGrid;
    }
    // Emit after native scratch teardown so the summary is the final diagnostic
    // event and cannot be displaced by cleanup events in the ring buffer.
    DSP_DIAG(KV_CACHE,
             "MTP_P0_CUDA finalized=%lld proposals=%lld accepted=%lld steps=%d "
             "targetVerify=%d reruns=%d shortened=%d predictorProposal=%d "
             "predictorRepair=%d predictorMaintenance=%d repairLmHead=%d "
             "snapshotBytes=%llu restoreBytes=%llu stateCommitBytes=%llu "
             "checkpointSelectCommits=%d checkpointSelectFallbacks=%d "
             "checkpointSelectBytes=%llu "
             "hostReadbackBytes=%llu hostWaits=%llu phaseTransitions=%d "
             "planReplay=%d planWarmup=%d targetExec=%d targetPhase=%d "
             "multiRow=%d specK=%d windowMax=%d "
             "confThreshold=%.3f confEarlyExits=%d confDraftsSaved=%d",
             (long long)p0.finalizedTokens, (long long)p0.proposals,
             (long long)p0.acceptedDrafts, p0.speculativeSteps,
             p0.targetVerificationForwards, p0.acceptedPrefixReruns,
             p0.shortenedRecoveryForwards, p0.predictorProposalForwards,
             p0.predictorRepairForwards, p0.predictorMaintenanceForwards,
             p0.predictorRepairLmHeadForwards,
             (unsigned long long)p0.snapshotBytes,
             (unsigned long long)p0.restoreBytes,
             (unsigned long long)p0.stateCommitBytes,
             p0.checkpointSelectCommits, p0.checkpointSelectFallbacks,
             (unsigned long long)p0.checkpointSelectBytes,
             (unsigned long long)p0.hostReadbackBytes,
             (unsigned long long)p0.hostWaitBoundaries,
             p0.planPhaseTransitions, p0.planReplayForwards,
             p0.planWarmupForwards, plan->getExecuteCount(),
             static_cast<int>(plan->getPlanPhase()),
             config->allowMultiRowCommit ? 1 : 0, specK,
             config->windowMax,
             mtpConfidenceThreshold, mtpConfidenceEarlyExits, mtpConfidenceDraftsSaved);
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd
