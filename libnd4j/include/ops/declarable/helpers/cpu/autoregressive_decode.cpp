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

#include <ops/declarable/helpers/autoregressive_decode.h>
#include <ops/declarable/helpers/decode_loop.h>
#include <ops/declarable/helpers/decode_token_step.h>
#include <ops/declarable/helpers/decode_verification_scan.h>
#include <ops/declarable/helpers/speculative_decoding.h>
#include <ops/declarable/helpers/token_sample.h>
#include <ops/declarable/helpers/token_sample_semantics.h>
#include <ops/declarable/helpers/kv_scatter.h>
#if defined(SD_VULKAN)
#include <graph/DspDeviceDispatch.h>
#if defined(HAVE_VULKAN) && HAVE_VULKAN
#include <graph/vulkan/VulkanDeviceContext.h>
#include <graph/vulkan/VulkanDeviceManager.h>
#endif
#endif
#include <execution/LaunchContext.h>
#include <execution/Threads.h>
#include <graph/Context.h>
#include <graph/NativeDynamicShapePlan.h>
#include <graph/DspDiagnostics.h>
#include <graph/DspPhaseUtils.h>
#include <array/NDArray.h>
#include <array/NDArrayFactory.h>
#include <helpers/logger.h>
#include <helpers/cpu/x86_cpu_features.h>
#include <system/env_functions.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <limits>
#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#endif
#include <string>
#include <unordered_map>
#include <vector>

namespace sd {
namespace detail {
bool tryRunCpuDecodeSpinTasks(int numTasks, void (*fn)(int, void*), void* ctx);
}  // namespace detail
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

// ─── CPU helpers (equivalent to CUDA kernels) ────────────────────────────────
//
// The embedding-row lookup lives in cpu/decode_token_step.cpp as
// helpers::gatherEmbeddingForToken, alongside its Vulkan counterpart in
// vulkan/decode_token_step.cpp -- the backend split for this step happens via
// which .cpp gets compiled, not an #if defined(SD_VULKAN) branch in this
// shared file. See decode_token_step.h for the full contract.

/**
 * CPU: update attention mask for the next decode step.
 */
template <typename T>
static void updateAttentionMaskCpu(void* vMask, LongType position, LongType maxKvLen) {
    auto mask = reinterpret_cast<T*>(vMask);
    if (position < maxKvLen) {
        mask[position] = static_cast<T>(1);
    }
}

/**
 * CPU: update causal mask for the next decode step.
 */
template <typename T>
static void updateCausalMaskCpu(void* vMask, LongType position, LongType maskLen) {
    auto mask = reinterpret_cast<T*>(vMask);
    if (position >= 0 && position < maskLen) {
        mask[position] = static_cast<T>(0);
    }
}

/**
 * Re-mask a speculative suffix after MTP rejection. The predictor may have
 * written farther than the accepted prefix; those KV slots stay allocated but
 * must be invisible until they are overwritten by a later accepted path.
 */
template <typename T>
static void maskCausalRangeCpu(void* vMask, LongType begin, LongType end, LongType maskLen) {
    auto mask = reinterpret_cast<T*>(vMask);
    const float maskFill = (sizeof(T) == 2) ? -65504.0f : -1e9f;
    begin = std::max<LongType>(0, begin);
    end = std::min<LongType>(end, maskLen);
    for (LongType position = begin; position < end; position++) {
        mask[position] = static_cast<T>(maskFill);
    }
}

/**
 * Terminal window-mask publication: at a terminal boundary the W-row window
 * mask stops being a verification scratch mask. Row 0 is narrowed to the
 * committed KV prefix [0, committedEnd) and copied to every other row, so no
 * row leaves an unconsumed KV slot visible. Every terminal exit that has
 * advanced the position to committedEnd uses this - the proposing path and
 * the scalar (zero-proposal / W=1) path alike.
 */
static void publishCommittedWindowPrefixCpu(NDArray* mask, LongType committedEnd) {
    const LongType rowLen = mask->sizeAt(-1);
    BUILD_SINGLE_SELECTOR(mask->dataType(), maskCausalRangeCpu,
                          (mask->buffer(), committedEnd, rowLen, rowLen), SD_FLOAT_TYPES);
    const size_t rowBytes = static_cast<size_t>(rowLen) * mask->sizeOfT();
    for (LongType row = 1; row < mask->lengthOf() / rowLen; row++) {
        std::memcpy(static_cast<char*>(mask->buffer()) + row * rowBytes, mask->buffer(), rowBytes);
    }
}

/**
 * CPU: refill the GGUF W-wide causal mask for one decode step.
 *
 * The [1,1,W,maxKvLen] additive bias frozen into the plan encodes a linear
 * speculative chain: query slot w sits at absolute position currentPos + w and
 * may attend every column c <= currentPos + w (committed past, lower window
 * slots, self). The freeze-time mask from DecoderInputBuilder encodes that band
 * at the freeze position only, and updateCausalMaskCpu's single flat-index
 * write only ever advances row 0 — draft rows would stay stuck at the freeze
 * geometry. Refill all W rows in-place each step. Inactive rows get the same
 * causal band so their softmax rows stay finite (outputs ignored).
 */
template <typename T>
static void refillWindowCausalMaskCpu(void* vMask, LongType wMax, LongType maxKvLen,
                                      LongType currentPos) {
    // Match DecoderInputBuilder.buildInGraphWindowMask fill values: -65504 for
    // 2-byte float types (half/bfloat16), -1e9 for float/double.
    const float maskFill = (sizeof(T) == 2) ? -65504.0f : -1e9f;
    auto mask = reinterpret_cast<T*>(vMask);
    for (LongType w = 0; w < wMax; w++) {
        T* row = mask + w * maxKvLen;
        const LongType boundary = currentPos + w;
        for (LongType c = 0; c < maxKvLen; c++) {
            row[c] = (c <= boundary) ? static_cast<T>(0.0f) : static_cast<T>(maskFill);
        }
    }
}

#if !defined(SD_VULKAN)
template <typename T>
static void refillRepairMaskCpu(void* vMask, LongType wMax, LongType rowLen,
                                LongType predictorBase) {
    const float maskFill = (sizeof(T) == 2) ? -65504.0f : -1e9f;
    auto* mask = reinterpret_cast<T*>(vMask);
    const T zeroT = static_cast<T>(0.0f);
    const T fillT = static_cast<T>(maskFill);
    for (LongType row = 0; row < wMax; ++row) {
        T* dst = mask + row * rowLen;
        const LongType prefixEnd = std::min(rowLen, std::max<LongType>(0, predictorBase));
        for (LongType col = 0; col < prefixEnd; ++col) dst[col] = zeroT;
        for (LongType col = prefixEnd; col < rowLen; ++col) dst[col] = fillT;
        const LongType selfCol = predictorBase + row;
        if (selfCol >= 0 && selfCol < rowLen) dst[selfCol] = zeroT;
    }
}
#endif

template <typename T>
static void fillWindowGridMaskHost(void* vMask, LongType wMax, LongType rowLen,
                                   LongType currentPos, float maskFillVal) {
    auto* mask = reinterpret_cast<T*>(vMask);
    const T fillT = static_cast<T>(maskFillVal);
    const T zeroT = static_cast<T>(0.0f);
    for (LongType w = 0; w < wMax; w++) {
        const LongType causalEnd = std::min(rowLen, currentPos + w + 1);
        T* row = mask + w * rowLen;
        for (LongType k = 0; k < causalEnd; k++) row[k] = zeroT;
        for (LongType k = causalEnd; k < rowLen; k++) row[k] = fillT;
    }
}

template <typename T>
static void fillWindowPosGridHost(void* vPos, LongType wMax, LongType activeWindow,
                                  LongType currentPos) {
    auto* posData = reinterpret_cast<T*>(vPos);
    for (LongType w = 0; w < wMax; w++) {
        posData[w] = static_cast<T>((w < activeWindow) ? (currentPos + w) : currentPos);
    }
}

/**
 * CPU: set a single-row additive causal mask to exactly the prefix [0, visibleCount): 0 where visible, the
 * mask fill value (same one maskCausalRangeCpu uses) everywhere else. The draft model rewrites its whole mask
 * every forward, so no row an earlier (possibly rejected) window wrote can stay visible.
 */
template <typename T>
static void setCausalPrefixCpu(void* vMask, LongType visibleCount, LongType maskLen) {
    auto mask = reinterpret_cast<T*>(vMask);
    const float maskFill = (sizeof(T) == 2) ? -65504.0f : -1e9f;
    for (LongType position = 0; position < maskLen; position++) {
        mask[position] = position < visibleCount ? static_cast<T>(0.0f) : static_cast<T>(maskFill);
    }
}

/**
 * CPU: set a single-row 0/1 attention mask to exactly the prefix [0, visibleCount).
 */
template <typename T>
static void setAttentionPrefixCpu(void* vMask, LongType visibleCount, LongType maskLen) {
    auto mask = reinterpret_cast<T*>(vMask);
    for (LongType position = 0; position < maskLen; position++) {
        mask[position] = position < visibleCount ? static_cast<T>(1) : static_cast<T>(0);
    }
}

/**
 * CPU: build initial attention mask from prefill length.
 */
template <typename T>
static void buildInitialMaskCpu(void* vMask, LongType prefillSeqLen, LongType maxKvLen) {
    auto mask = reinterpret_cast<T*>(vMask);
    for (LongType i = 0; i < prefillSeqLen && i < maxKvLen; i++) {
        mask[i] = static_cast<T>(1);
    }
}

/**
 * CPU: argmax over a float/half row [vocabSize].
 * Writes the index to output[0] as INT64.
 */
template <typename T>
static void argmaxCpu(const void* vLogits, void* vOutput, LongType vocabSize) {
    auto logits = reinterpret_cast<const T*>(vLogits);
    auto output = reinterpret_cast<LongType*>(vOutput);
    if (vocabSize <= 0) {
        output[0] = 0;
        return;
    }
    T maxVal = logits[0];
    LongType maxIdx = 0;
    for (LongType i = 1; i < vocabSize; i++) {
        if (logits[i] > maxVal) {
            maxVal = logits[i];
            maxIdx = i;
        }
    }
    output[0] = maxIdx;
}

// Recurrent state is fed back through external inputs. On CPU/host plans,
// NDArray::assign is not sufficient because accelerator plans may retain
// device-authoritative storage and leave the host pointer null on the next
// tensor-view submission. On Vulkan, recurrent states are device-managed
// external inputs consumed directly by the recorded Vulkan replay graph, so an
// async stream-ordered device-to-device copy avoids a full GPU wait, a D2H+H2D
// PCIe roundtrip of all GDN/conv state tensors, and host staging mirrors every
// decode step.
#if defined(SD_VULKAN) && defined(HAVE_VULKAN) && HAVE_VULKAN
struct ScopedVulkanDeferredFeedbackBatch {
    sd::graph::VulkanDeviceContext* ctx = nullptr;
    bool active = false;
    explicit ScopedVulkanDeferredFeedbackBatch(bool enable = true) {
        if (!enable) return;
        auto* candidate = sd::graph::VulkanDeviceContext::getContext(
            sd::graph::VulkanDeviceManager::currentDeviceId());
        if (candidate != nullptr && candidate->beginDeferredSubmission()) {
            ctx = candidate;
            active = true;
        }
    }
    void finish() {
        if (active && ctx != nullptr) {
            active = false;
            (void)ctx->endDeferredSubmission();
        }
    }
    ~ScopedVulkanDeferredFeedbackBatch() {
        finish();
    }
};
#else
struct ScopedVulkanDeferredFeedbackBatch {
    explicit ScopedVulkanDeferredFeedbackBatch(bool /*enable*/ = true) {}
    void finish() {}
};
#endif

#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))
static __attribute__((target("avx2"))) void streamCopyNonTemporalAvx2_(
    void* dstVoid, const void* srcVoid, size_t bytes) {
    auto* dst = reinterpret_cast<uint8_t*>(dstVoid);
    const auto* src = reinterpret_cast<const uint8_t*>(srcVoid);
    size_t i = 0;
    // Align dst to 32 bytes for _mm256_stream_si256.
    const uintptr_t misalign = reinterpret_cast<uintptr_t>(dst) & 31u;
    if (misalign != 0) {
        const size_t head = std::min<size_t>(bytes, 32u - misalign);
        std::memcpy(dst, src, head);
        i = head;
    }
    for (; i + 128 <= bytes; i += 128) {
        if (i + 512 < bytes) {
            _mm_prefetch(reinterpret_cast<const char*>(src + i + 512), _MM_HINT_NTA);
            _mm_prefetch(reinterpret_cast<const char*>(src + i + 576), _MM_HINT_NTA);
        }
        const __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i + 0));
        const __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i + 32));
        const __m256i v2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i + 64));
        const __m256i v3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i + 96));
        _mm256_stream_si256(reinterpret_cast<__m256i*>(dst + i + 0), v0);
        _mm256_stream_si256(reinterpret_cast<__m256i*>(dst + i + 32), v1);
        _mm256_stream_si256(reinterpret_cast<__m256i*>(dst + i + 64), v2);
        _mm256_stream_si256(reinterpret_cast<__m256i*>(dst + i + 96), v3);
    }
    for (; i + 32 <= bytes; i += 32) {
        const __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i));
        _mm256_stream_si256(reinterpret_cast<__m256i*>(dst + i), v0);
    }
    if (i < bytes) {
        std::memcpy(dst + i, src + i, bytes - i);
    }
    _mm_sfence();
}
#endif

static bool copyRecurrentFeedback(NDArray* source, NDArray* destination) {
    if (source == nullptr || destination == nullptr ||
        source->lengthOf() != destination->lengthOf() ||
        source->dataType() != destination->dataType()) {
        return false;
    }

    const size_t elementSize = DataTypeUtils::sizeOfElement(source->dataType());
    const LongType length = source->lengthOf();
    if (length < 0 || (elementSize != 0 &&
                       static_cast<uint64_t>(length) >
                           std::numeric_limits<size_t>::max() / elementSize)) {
        return false;
    }
    const size_t bytes = static_cast<size_t>(length) * elementSize;
    if (bytes == 0) {
        return true;
    }
    auto* sourceData = source->dataBuffer();
    auto* destinationData = destination->dataBuffer();
    if (sourceData == nullptr || destinationData == nullptr) {
        return false;
    }
    if (sourceData == destinationData && source->offset() == destination->offset()) {
        return true;
    }
#if defined(SD_VULKAN) && defined(HAVE_VULKAN) && HAVE_VULKAN
    if (source->ordering() == destination->ordering() &&
        shape::strideDescendingCAscendingF(const_cast<LongType*>(source->shapeInfo())) &&
        shape::strideDescendingCAscendingF(const_cast<LongType*>(destination->shapeInfo())) &&
        source->offset() >= 0 && destination->offset() >= 0 &&
        static_cast<uint64_t>(source->offset() + length) * elementSize <=
            static_cast<uint64_t>(sourceData->getLenInBytes()) &&
        static_cast<uint64_t>(destination->offset() + length) * elementSize <=
            static_cast<uint64_t>(destinationData->getLenInBytes())) {
        destinationData->copyBufferFrom(*sourceData, bytes, destination->offset(), source->offset());
        return true;
    }
#endif

    source->forceSyncToHost();
    destination->forceSyncToHost();
    if (destination->buffer() == nullptr) {
        destinationData->allocatePrimary();
    }
    void* sourceBuffer = source->buffer();
    void* destinationBuffer = destination->buffer();
    if (sourceBuffer == nullptr || destinationBuffer == nullptr) {
        return false;
    }
    if (sourceData->getLenInBytes() < bytes ||
        destinationData->getLenInBytes() < bytes) {
        return false;
    }
    std::memcpy(destinationBuffer, sourceBuffer, bytes);
    destination->tickWriteHost();
    return true;
}

// Shared typed implementation for predictor and verification rows. Keep ties at
// the first vocabulary index, matching the existing greedy comparison contract.
template <typename T>
static LongType speculativeArgmaxCpu(const void* buffer, LongType vocabSize) {
    const auto* logits = reinterpret_cast<const T*>(buffer);
    LongType bestIdx = 0;
    T best = logits[0];
    for (LongType v = 1; v < vocabSize; v++) {
        if (logits[v] > best) {
            best = logits[v];
            bestIdx = v;
        }
    }
    return bestIdx;
}

// CPU mirror of the CUDA validity code kArgmaxRowNoCandidate: true when EVERY
// column of the row is masked (tokenSampleIsMasked - at or below the dtype
// sentinel -maskSentinelOrMax<T>), i.e. the row has no candidate and token_sample would
// return V for it. speculativeArgmaxCpu still yields an in-range index (0) for
// such a row, so the speculative gates consult this before committing it.
// Early exit at the first unmasked column: an ordinary row costs one compare.
// NaN is not masked (NaN rows are rejected by the validity guards first).
template <typename T>
static bool rowNoCandidateCpu(const void* buffer, LongType vocabSize) {
    using MaskAccT = typename std::conditional<std::is_same<T, double>::value, double, float>::type;
    const auto* logits = reinterpret_cast<const T*>(buffer);
    for (LongType v = 0; v < vocabSize; v++) {
        if (!tokenSampleIsMasked<T, MaskAccT>(static_cast<MaskAccT>(logits[v]))) return false;
    }
    return vocabSize > 0;
}

// Sample one value from the head of a logits row into `out` for the rerun NaN
// guard. Template-typed by BUILD_SINGLE_SELECTOR so the probe covers every
// FLOAT dtype rather than assuming FLOAT32.
template <typename T>
static void sampleFirstRowValueCpu(const void* valuePtr, void* out) {
    *static_cast<float*>(out) = static_cast<float>(*reinterpret_cast<const T*>(valuePtr));
}

// ═══════════════════════════════════════════════════════════════════════════════
// The decode verification row scan (decode_verification_scan.h): the per-row
// greedy scan under the tokenSample argmax contract, dispatched per placement.
//
// Host half (host-resident logits, the CPU artifact's own memory): the scans
// this controller has always run -- per-row argmax (speculativeArgmaxCpu), the
// full-row NaN probe (sampleFirstRowValueCpu), the no-candidate test
// (rowNoCandidateCpu). Host compute over host memory is native here, not a
// device-to-host copy.
//
// Device half (Vulkan artifact, device-resident logits):
// vulkanVerificationRowScan computes the same contract ON the device through
// the declarable argmax / reduce_max rows and reads back only the compact
// per-row results; the validity triple is classified HERE from those maxima
// with the tokenSample mask rule. The logits block is never made
// host-readable -- MainBuildFlow.cmake admits this TU into the Vulkan build
// under exactly that rule for the decode loop.
//
// Parity (no-NaN rows -- every row the validity gate lets through):
//   - argmax: the declarable argmax's fold (first NaN wins, then a strictly
//     larger value, then the lowest index; identity -maskSentinel) and the host
//     scan's fold (candidate at -maskSentinel, strict >, absent -> 0) pick the
//     same index: with no NaN present both are the first-index strict->
//     maximum, a masked column never a candidate, an all-masked row -> 0.
//   - NaN: the ADR-0182 NaN-first Max is NaN exactly when the row holds NaN;
//     the no-candidate test on the row maximum equals the per-element test
//     (max of masked values is masked; any unmasked column lifts the max).
//   - CUDA parity: the compact {index, validity} readback is the CUDA multi-row
//     argmax kernel's own output contract (kArgmaxRow* codes).
// A NaN row's INDEX (the ungated argmax-only callers) is the declarable
// NaN-first pick on the device half and the host scan's poisoned-seed pick on
// the host half -- a broken-model forward's garbage token either way, the same
// divergence class the CUDA kernel's own NaN rule (never-a-candidate) already
// carries against the host scan. The gated verification scan consumes no NaN
// row's index: the caller's validity gate fails the step first.
// ═══════════════════════════════════════════════════════════════════════════════

namespace {

// Validity triple of one row's device-computed maximum: NaN first (the
// ADR-0182 NaN-first Max is NaN exactly when the row holds NaN), then the
// tokenSample mask rule on the maximum (max of masked values is masked; any
// unmasked column lifts it -- the same verdict rowNoCandidateCpu's per-element
// test gives).
template <typename T>
static LongType verifyRowClassifyMaxDevice(double maxValue) {
    using MaskAccT = typename std::conditional<std::is_same<T, double>::value, double, float>::type;
    if (maxValue != maxValue) return kVerifyRowNaN;
    return tokenSampleIsMasked<T, MaskAccT>(static_cast<MaskAccT>(maxValue))
               ? kVerifyRowNoCandidate
               : kVerifyRowValid;
}

static LongType verifyRowValidityOfMax(DataType dtype, double rowMax) {
    BUILD_SINGLE_SELECTOR(dtype, return verifyRowClassifyMaxDevice, (rowMax),
                          SD_FLOAT_TYPES);
    return kVerifyRowNaN;  // unreachable: the selector throws on an unlisted dtype
}

// Single-pass scalar scan for any float dtype: computes strict-> argmax (lowest index on ties,
// index 0 on leading NaN) plus NaN / no-candidate validity without per-element dtype dispatch.
template <typename T>
static void verificationScanRowScalar_(const void* rowPtr, LongType vocab,
                                       LongType* argmaxOut, LongType* validityOut) {
    using MaskAccT = typename std::conditional<std::is_same<T, double>::value, double, float>::type;
    const auto* logits = reinterpret_cast<const T*>(rowPtr);
    if (vocab <= 0) {
        if (argmaxOut != nullptr) *argmaxOut = 0;
        if (validityOut != nullptr) *validityOut = kVerifyRowValid;
        return;
    }
    const MaskAccT negSentinel = -static_cast<MaskAccT>(sd::DataTypeUtils::maskSentinelOrMax<T>());
    LongType bestIdx = 0;
    T best = logits[0];
    const MaskAccT firstVal = static_cast<MaskAccT>(best);
    bool rowHasNaN = std::isnan(firstVal) != 0;
    bool anyUnmasked = !rowHasNaN && firstVal > negSentinel;
    if (validityOut != nullptr) {
        for (LongType v = 1; v < vocab; ++v) {
            const T raw = logits[v];
            if (raw > best) {
                best = raw;
                bestIdx = v;
            }
            const MaskAccT val = static_cast<MaskAccT>(raw);
            if (std::isnan(val)) {
                rowHasNaN = true;
            } else if (!anyUnmasked && val > negSentinel) {
                anyUnmasked = true;
            }
        }
        *validityOut = rowHasNaN ? kVerifyRowNaN
                                 : (anyUnmasked ? kVerifyRowValid : kVerifyRowNoCandidate);
    } else {
        for (LongType v = 1; v < vocab; ++v) {
            if (logits[v] > best) {
                best = logits[v];
                bestIdx = v;
            }
        }
    }
    if (argmaxOut != nullptr) *argmaxOut = bestIdx;
}

#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))
static bool decodeCpuHasAvx2F16c_() {
    static const bool supported = []() {
        __builtin_cpu_init();
        return __builtin_cpu_supports("avx2") && cpuSupportsF16c();
    }();
    return supported;
}

template <int StorageKind>
static inline __attribute__((always_inline, target("avx2,f16c"))) float verificationLoadOneAvx2_(
    const void* rowPtr, LongType idx) {
    if constexpr (StorageKind == 0) {
        return reinterpret_cast<const float*>(rowPtr)[idx];
    } else if constexpr (StorageKind == 1) {
        const uint16_t bits = reinterpret_cast<const uint16_t*>(rowPtr)[idx];
        return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(static_cast<int>(bits))));
    } else {
        const uint32_t bits = static_cast<uint32_t>(reinterpret_cast<const uint16_t*>(rowPtr)[idx]) << 16;
        float f;
        std::memcpy(&f, &bits, sizeof(f));
        return f;
    }
}

// Single-pass fused AVX2+F16C row scan (0-ULP bit-identical to verificationScanRowScalar_).
// StorageKind: 0 = FLOAT32, 1 = FLOAT16, 2 = BFLOAT16.
template <int StorageKind>
static __attribute__((target("avx2,f16c"))) void verificationScanRowAvx2_(
    const void* rowPtr, LongType vocab, float negSentinel,
    LongType* argmaxOut, LongType* validityOut) {
    if (vocab <= 0) {
        if (argmaxOut != nullptr) *argmaxOut = 0;
        if (validityOut != nullptr) *validityOut = kVerifyRowValid;
        return;
    }

    const float firstVal = verificationLoadOneAvx2_<StorageKind>(rowPtr, 0);
    if (firstVal != firstVal) {
        // Leading NaN: speculativeArgmaxCpu keeps index 0 (every val > NaN is false) and rowHasNaN is true.
        if (argmaxOut != nullptr) *argmaxOut = 0;
        if (validityOut != nullptr) *validityOut = kVerifyRowNaN;
        return;
    }

    const __m256 vNegSentinel = _mm256_set1_ps(negSentinel);
    __m256 vBestVal = _mm256_set1_ps(firstVal);
    __m256i vBestIdx = _mm256_setzero_si256();
    __m256i vCurIdx = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
    const __m256i vStep8 = _mm256_set1_epi32(8);
    __m256 vAnyNaN = _mm256_setzero_ps();
    __m256 vAnyUnmasked = _mm256_setzero_ps();

    const LongType full = vocab - (vocab % 8);
    const bool needValidity = (validityOut != nullptr);
    for (LongType v = 0; v < full; v += 8) {
        __m256 val;
        if constexpr (StorageKind == 0) {
            val = _mm256_loadu_ps(reinterpret_cast<const float*>(rowPtr) + v);
        } else if constexpr (StorageKind == 1) {
            const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(
                reinterpret_cast<const uint16_t*>(rowPtr) + v));
            val = _mm256_cvtph_ps(raw);
        } else {
            const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(
                reinterpret_cast<const uint16_t*>(rowPtr) + v));
            val = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(raw), 16));
        }
        if (needValidity) {
            vAnyNaN = _mm256_or_ps(vAnyNaN, _mm256_cmp_ps(val, val, _CMP_UNORD_Q));
            vAnyUnmasked = _mm256_or_ps(vAnyUnmasked, _mm256_cmp_ps(val, vNegSentinel, _CMP_GT_OQ));
        }
        const __m256 gt = _mm256_cmp_ps(val, vBestVal, _CMP_GT_OQ);
        vBestVal = _mm256_blendv_ps(vBestVal, val, gt);
        vBestIdx = _mm256_blendv_epi8(vBestIdx, vCurIdx, _mm256_castps_si256(gt));
        vCurIdx = _mm256_add_epi32(vCurIdx, vStep8);
    }

    alignas(32) float bestVals[8];
    alignas(32) int32_t bestIdxs[8];
    _mm256_store_ps(bestVals, vBestVal);
    _mm256_store_si256(reinterpret_cast<__m256i*>(bestIdxs), vBestIdx);

    float bestVal = firstVal;
    LongType bestIdx = 0;
    for (int lane = 0; lane < 8; ++lane) {
        const float lv = bestVals[lane];
        const LongType li = static_cast<LongType>(bestIdxs[lane]);
        if (lv > bestVal || (lv == bestVal && li < bestIdx)) {
            bestVal = lv;
            bestIdx = li;
        }
    }

    bool rowHasNaN = needValidity && (_mm256_movemask_ps(vAnyNaN) != 0);
    bool anyUnmasked = needValidity && (_mm256_movemask_ps(vAnyUnmasked) != 0);
    for (LongType v = full; v < vocab; ++v) {
        const float val = verificationLoadOneAvx2_<StorageKind>(rowPtr, v);
        if (val > bestVal) {
            bestVal = val;
            bestIdx = v;
        }
        if (needValidity) {
            if (val != val) {
                rowHasNaN = true;
            } else if (!anyUnmasked && val > negSentinel) {
                anyUnmasked = true;
            }
        }
    }

    if (argmaxOut != nullptr) *argmaxOut = bestIdx;
    if (validityOut != nullptr) {
        *validityOut = rowHasNaN ? kVerifyRowNaN
                                 : (anyUnmasked ? kVerifyRowValid : kVerifyRowNoCandidate);
    }
}
#endif

}  // namespace

void verificationRowScan(NDArray* logits, LongType rows, LongType* argmaxOut,
                         LongType* validityOut, LaunchContext* context) {
    REQUIRE_TRUE(logits != nullptr && rows > 0, 0,
                 "autoregressive_decode: verification row scan needs a logits "
                 "array and at least one row");
    const LongType vocab = logits->sizeAt(logits->rankOf() - 1);
    REQUIRE_TRUE(vocab > 0 && rows * vocab <= logits->lengthOf(), 0,
                 "autoregressive_decode: verification row scan row count %lld "
                 "exceeds the logits array (last-axis vocab %lld, length %lld)",
                 (long long)rows, (long long)vocab, (long long)logits->lengthOf());
    const DataType dtype = logits->dataType();

#if defined(SD_VULKAN)
    if (sd::graph::vulkan::dspBuffer(logits) != nullptr) {
        // Device-resident logits: the scan runs on the device and only the
        // compact per-row results cross to the host. The maxima ride as
        // double so the sentinel/NaN classification never loses precision
        // (a finite double logit casts to an inf float).
        std::vector<double> rowMax(static_cast<size_t>(rows), 0.0);
        vulkanVerificationRowScan(logits, rows, argmaxOut,
                                  validityOut != nullptr ? rowMax.data() : nullptr,
                                  context);
        if (validityOut != nullptr) {
            for (LongType r = 0; r < rows; r++) {
                BUILD_SINGLE_SELECTOR(dtype, validityOut[r] = verifyRowClassifyMaxDevice,
                                      (rowMax[r]), SD_FLOAT_TYPES);
            }
        }
        return;
    }
#endif

#if defined(SD_LEVEL_ZERO)
    // LEVEL ZERO (WIP unit, LEFTOVER-TODO 2026-11-22): this build compiles the
    // CPU controller, but it has NO device scan -- the device branch above
    // exists only under SD_VULKAN, there is no Level Zero dspBuffer to prove
    // host residency, and no Level Zero lane row admits argmax/reduce_max for
    // a device dispatch. zeMemAllocDevice memory is device-local USM, so a
    // host read here would be a stale primary mirror, not the logits. Fail
    // loud instead of silently misreading device-resident rows.
    REQUIRE_TRUE(false, 0,
                 "autoregressive_decode: verification row scan on a Level Zero "
                 "build has no device-side implementation yet: the device scan "
                 "branch exists only under SD_VULKAN, there is no Level Zero "
                 "dspBuffer to prove host residency, and no Level Zero lane row "
                 "admits argmax/reduce_max for a device dispatch. Refusing to "
                 "host-read possibly device-local USM logits (the Level Zero "
                 "dspBuffer + device-side argmax/reduce_max dispatch is the "
                 "real fix, tracked in LEFTOVER-TODO WIP 2026-11-22).");
#endif

    // Host-resident logits: the host scan (the CPU artifact's native path).
    NDArray::preparePrimaryUse({}, {logits});
    const char* base = reinterpret_cast<const char*>(logits->buffer());
    const LongType rowBytes = vocab * DataTypeUtils::sizeOfElement(dtype);
    const bool useAvx2 =
#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))
        decodeCpuHasAvx2F16c_() && vocab <= static_cast<LongType>(std::numeric_limits<int32_t>::max());
#else
        false;
#endif
    for (LongType r = 0; r < rows; r++) {
        const char* row = base + r * rowBytes;
        LongType* argPtr = argmaxOut != nullptr ? (argmaxOut + r) : nullptr;
        LongType* valPtr = validityOut != nullptr ? (validityOut + r) : nullptr;
#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))
        if (useAvx2 && dtype == DataType::FLOAT32) {
            verificationScanRowAvx2_<0>(row, vocab, -static_cast<float>(DataTypeUtils::maskSentinelOrMax<float>()),
                                        argPtr, valPtr);
            continue;
        }
        if (useAvx2 && dtype == DataType::HALF) {
            verificationScanRowAvx2_<1>(row, vocab, -static_cast<float>(DataTypeUtils::maskSentinelOrMax<float16>()),
                                        argPtr, valPtr);
            continue;
        }
        if (useAvx2 && dtype == DataType::BFLOAT16) {
            verificationScanRowAvx2_<2>(row, vocab, -static_cast<float>(DataTypeUtils::maskSentinelOrMax<bfloat16>()),
                                        argPtr, valPtr);
            continue;
        }
#endif
        BUILD_SINGLE_SELECTOR(dtype, verificationScanRowScalar_, (row, vocab, argPtr, valPtr), SD_FLOAT_TYPES);
    }
    NDArray::registerPrimaryUse({}, {logits});
}

// Host-direct scalar write without forcing an immediate syncToDevice()
// round-trip on Vulkan; steady-state replay uploads host-dirty inputs
// directly from primary() into staging replicas inside the step's single
// deferred vkQueueSubmit.
static inline void writeHostInt64ElementNoSync(NDArray* array, LongType index, LongType value) {
    if (array == nullptr || array->isEmpty()) return;
    auto* db = array->getDataBuffer();
    const LongType len = array->lengthOf();
    if (!array->isView() && db != nullptr && array->offset() == 0 && array->ews() == 1 &&
        index >= 0 && index < len) {
        const DataType dt = array->dataType();
        if (dt == DataType::INT64 || dt == DataType::INT32) {
            if (len > 1 && !db->isPrimaryActual() && db->isSpecialActual()) {
                array->syncToHost();
            }
            if (db->primary() == nullptr) db->allocatePrimary();
            void* hostPtr = db->primary();
            if (hostPtr != nullptr) {
                if (dt == DataType::INT64) {
                    static_cast<LongType*>(hostPtr)[index] = value;
                } else {
                    static_cast<int32_t*>(hostPtr)[index] = static_cast<int32_t>(value);
                }
                array->tickWriteHost();
                return;
            }
        }
    }
    array->p(index, value);
}

// ═══════════════════════════════════════════════════════════════════════════════
// Main CPU Implementation — equivalent logic to autoregressiveDecode (CUDA impl)
// ═══════════════════════════════════════════════════════════════════════════════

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

    // Initialize outputs
    LongType zero = 0;
    float zeroF = 0.0f;
    generatedTokenIds->assign(zero);
    tokenCount->assign(zero);
    timingInfo->assign(zeroF);
    if (config != nullptr) config->nativeFinishReason = 0;

    // Validate that we have a plan to execute — hard error, not silent return.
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
    AutoregressiveP0Counters p0;
    bool p0RepairActive = false;
    bool p0MaintenanceActive = false;

    // ── Timing ──
    std::vector<double> stepTimesMs;
    std::vector<int> stepTokenCounts;
    stepTimesMs.reserve(maxNewTokens);
    stepTokenCounts.reserve(maxNewTokens);
    // Every plan forward below reports into this; steady-state throughput is
    // measured only over the steps after the last one that compiled, captured,
    // warmed up or failed a segment.
    decode::SettledSteps settledSteps;
    auto loopStart = std::chrono::high_resolution_clock::now();

    // ── Internal state ──
    LongType currentPosition = static_cast<LongType>(prefillSeqLen);
    auto hidden = embeddingTable->sizeAt(1);
    auto vocabSize = embeddingTable->sizeAt(0);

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
    // fit the cache. Refused here, before the internal mask or any plan execution.
    decode::requireDecodeKvCapacity(
        config, staticKvBuffers, numKvPairs, currentPosition, maxNewTokens, inferredMaxKvLen);

    // ── Build internal attention mask if not provided ──
    NDArray* internalMask = nullptr;
    LongType maxKvLen = inferredMaxKvLen;
    if (attentionMask != nullptr && !attentionMask->isEmpty() && attentionMask->rankOf() >= 1) {
        maxKvLen = attentionMask->sizeAt(-1);
    } else {
        std::vector<LongType> maskShape = {1, 1, 1, maxKvLen};
        internalMask = NDArrayFactory::create('c', maskShape, DataType::FLOAT32, context);
        internalMask->assign(zeroF);
        NDArray::preparePrimaryUse({internalMask}, {}, true);
        BUILD_SINGLE_SELECTOR(internalMask->dataType(), buildInitialMaskCpu,
                              (internalMask->buffer(), prefillSeqLen, maxKvLen),
                              SD_COMMON_TYPES);
        NDArray::registerPrimaryUse({internalMask}, {});
        attentionMask = internalMask;
    }

    // ── Build internal position_ids if not provided ──
    NDArray* internalPosIds = nullptr;
    if (positionIds == nullptr) {
        std::vector<LongType> posShape = {1, 1};
        internalPosIds = NDArrayFactory::create('c', posShape, DataType::INT64, context);
        internalPosIds->p(0, static_cast<LongType>(prefillSeqLen));
        positionIds = internalPosIds;
    }

    // ── Working buffers ──
    // Reuse prefillEmbeddings for embed lookup (same as CUDA path).
    NDArray* decodeEmbedding = prefillEmbeddings;

    // Token sample output: single INT64 scalar
    std::vector<LongType> sampleShape = {1};
    NDArray* sampledToken = NDArrayFactory::create('c', sampleShape, DataType::INT64, context);

    int tokensGenerated = 0;

    // ── Get plan's external inputs from the persistent OpaqueContext ──
    auto* extCtx = reinterpret_cast<graph::Context*>(config->extInputContext);
    int numExtInputs = config->numPlanExternalInputs;
    // Every nested plan execution below binds this generator immediately before it runs
    // (execute() disarms the binding on every exit), so random slots advance the decode op's
    // stream in step order. Never bound ahead of a branch that may not execute the plan.
    graph::RandomGenerator* const planRandomGenerator = config->randomGenerator != nullptr
        ? config->randomGenerator
        : (extCtx != nullptr ? &extCtx->randomGenerator() : nullptr);

    std::vector<NDArray*> extInputsVec(numExtInputs);
    if (extCtx != nullptr) {
        for (int i = 0; i < numExtInputs; i++) {
            extInputsVec[i] = extCtx->array(i);
        }
    } else if (config->planExternalInputs != nullptr) {
        for (int i = 0; i < numExtInputs; i++) {
            extInputsVec[i] = config->planExternalInputs[i];
        }
    }
    NDArray** extInputs = extInputsVec.data();

    // ── Extract causal mask from ext inputs (if present) ──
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
    // bonus at row 0 every step — greedy (always row 0) and speculative rows >= 1
    // then compute different hidden states for the SAME token, breaking lossless
    // speculative equivalence. When the two masks share a buffer, the causal-mask
    // maintenance owns every update and the 0/1 update must not run.
    const bool attnMaskAliasesCausal = attentionMask != nullptr && causalMask != nullptr
        && attentionMask->dataBuffer() == causalMask->dataBuffer();

    // ── Extract attn_mask_reformat from ext inputs (if present) ──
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
    // DEEP PRE-VERIFICATION RECURRENT SNAPSHOTS (CPU mirror of the CUDA fix):
    // without a private snapshot, the verify pass mutates the live window state
    // in place and an accepted-prefix rerun double-advances through the
    // rejected draft rows. These dedicated owned scratch arrays are captured
    // immediately BEFORE each verification execution and are the restore
    // source for the rerun that follows (single-row or multi-row - both read
    // the restored live window ext inputs directly). Slot layout:
    // [0, numGdnStatePairs) are GDN pairs, [numGdnStatePairs, +numConvStatePairs)
    // are conv pairs, each paired with its TARGET-domain ext input index.
    // Allocated lazily once per decode call; freed with the other internal
    // allocations in the cleanup section.
    std::vector<NDArray*> stateSnapshotArrays_cpu;
    std::vector<int> stateSnapshotExtIdx_cpu;
    // Capture every recurrent state ext input (GDN + conv pairs) into the
    // dedicated owned snapshot arrays. Called immediately before the plan
    // execution that may mutate the live ext inputs (the verification pass), so
    // the snapshot is genuinely PRE-verification regardless of how many rows
    // the rerun later restores.
    auto capturePreVerificationState_cpu = [&]() {
        ScopedVulkanDeferredFeedbackBatch feedbackBatch;
        for (int s = 0; s < config->numGdnStatePairs; s++) {
            int extIdx = config->gdnStateExtIndices != nullptr
                ? config->gdnStateExtIndices[s] : -1;
            NDArray* src = (extIdx >= 0 && extIdx < numExtInputs) ? extInputs[extIdx] : nullptr;
            if (src == nullptr) continue;
            if (static_cast<int>(stateSnapshotArrays_cpu.size()) <= s) {
                stateSnapshotArrays_cpu.resize(s + 1, nullptr);
                stateSnapshotExtIdx_cpu.resize(s + 1, -1);
            }
            if (stateSnapshotArrays_cpu[s] == nullptr
                    || stateSnapshotArrays_cpu[s]->dataType() != src->dataType()
                    || stateSnapshotArrays_cpu[s]->lengthOf() != src->lengthOf()) {
                // Own allocation - never aliases the live ext input, so the
                // snapshot survives any in-place mutation the plan applies to
                // ext inputs.
                delete stateSnapshotArrays_cpu[s];
                std::vector<LongType> snapShape;
                snapShape.reserve(src->rankOf());
                for (int d = 0; d < src->rankOf(); d++) snapShape.push_back(src->sizeAt(d));
                stateSnapshotArrays_cpu[s] = NDArrayFactory::create(
                    'c', snapShape, src->dataType(), context);
                stateSnapshotExtIdx_cpu[s] = extIdx;
            }
            NDArray* snap = stateSnapshotArrays_cpu[s];
            const size_t copyBytes = static_cast<size_t>(src->lengthOf()) * static_cast<size_t>(src->sizeOfT());
#if defined(SD_VULKAN) && defined(HAVE_VULKAN) && HAVE_VULKAN
            REQUIRE_TRUE(copyRecurrentFeedback(src, snap), 0,
                         "autoregressive_decode: GDN pre-verification snapshot copy failed at pair %d", s);
#else
            NDArray::preparePrimaryUse({snap}, {src});
            std::memcpy(snap->buffer(), src->buffer(), copyBytes);
            snap->tickWriteHost();
            NDArray::registerPrimaryUse({snap}, {src});
#endif
            p0.snapshotBytes += static_cast<std::uint64_t>(copyBytes);
        }
        for (int s = 0; s < config->numConvStatePairs; s++) {
            int extIdx = config->convStateExtIndices != nullptr
                ? config->convStateExtIndices[s] : -1;
            int slot = config->numGdnStatePairs + s;
            NDArray* src = (extIdx >= 0 && extIdx < numExtInputs) ? extInputs[extIdx] : nullptr;
            if (src == nullptr) continue;
            if (static_cast<int>(stateSnapshotArrays_cpu.size()) <= slot) {
                stateSnapshotArrays_cpu.resize(slot + 1, nullptr);
                stateSnapshotExtIdx_cpu.resize(slot + 1, -1);
            }
            if (stateSnapshotArrays_cpu[slot] == nullptr
                    || stateSnapshotArrays_cpu[slot]->dataType() != src->dataType()
                    || stateSnapshotArrays_cpu[slot]->lengthOf() != src->lengthOf()) {
                delete stateSnapshotArrays_cpu[slot];
                std::vector<LongType> snapShape;
                snapShape.reserve(src->rankOf());
                for (int d = 0; d < src->rankOf(); d++) snapShape.push_back(src->sizeAt(d));
                stateSnapshotArrays_cpu[slot] = NDArrayFactory::create(
                    'c', snapShape, src->dataType(), context);
                stateSnapshotExtIdx_cpu[slot] = extIdx;
            }
            NDArray* snap = stateSnapshotArrays_cpu[slot];
            const size_t copyBytes = static_cast<size_t>(src->lengthOf()) * static_cast<size_t>(src->sizeOfT());
#if defined(SD_VULKAN) && defined(HAVE_VULKAN) && HAVE_VULKAN
            REQUIRE_TRUE(copyRecurrentFeedback(src, snap), 0,
                         "autoregressive_decode: conv pre-verification snapshot copy failed at pair %d", s);
#else
            NDArray::preparePrimaryUse({snap}, {src});
            std::memcpy(snap->buffer(), src->buffer(), copyBytes);
            snap->tickWriteHost();
            NDArray::registerPrimaryUse({snap}, {src});
#endif
            p0.snapshotBytes += static_cast<std::uint64_t>(copyBytes);
        }
    };
    // Restore the deep pre-verification snapshots into the LIVE window ext
    // inputs the window plan reads directly on the rerun that follows
    // (single-row or multi-row - both execute the same plan at a narrower
    // config->activeWindow).
    auto restorePreVerificationState_cpu = [&]() {
        ScopedVulkanDeferredFeedbackBatch feedbackBatch;
        for (size_t s = 0; s < stateSnapshotArrays_cpu.size(); ++s) {
            NDArray* snap = stateSnapshotArrays_cpu[s];
            int ti = stateSnapshotExtIdx_cpu[s];
            NDArray* windowArr = (ti >= 0 && ti < numExtInputs) ? extInputs[ti] : nullptr;
            if (snap == nullptr || windowArr == nullptr
                    || snap->dataType() != windowArr->dataType()
                    || snap->lengthOf() != windowArr->lengthOf()) continue;
            const size_t copyBytes = static_cast<size_t>(snap->lengthOf()) * static_cast<size_t>(snap->sizeOfT());
#if defined(SD_VULKAN) && defined(HAVE_VULKAN) && HAVE_VULKAN
            REQUIRE_TRUE(copyRecurrentFeedback(snap, windowArr), 0,
                         "autoregressive_decode: pre-verification snapshot restore copy failed at slot %zu", s);
#else
            NDArray::preparePrimaryUse({windowArr}, {snap});
            std::memcpy(windowArr->buffer(), snap->buffer(), copyBytes);
            windowArr->tickWriteHost();
            NDArray::registerPrimaryUse({windowArr}, {snap});
#endif
            p0.restoreBytes += static_cast<std::uint64_t>(copyBytes);
        }
    };
    REQUIRE_TRUE(extCtx != nullptr || config->planExternalInputs != nullptr, 0,
                 "autoregressive_decode: no external input source. "
                 "Either extInputContext (OpaqueContext*) or planExternalInputs (NDArray**) "
                 "must be non-null. Both are null — cannot wire plan inputs.");

    // Placeholder inputs: host-written by Java each step → force H2D on DSP stream
    if (config->embeddingsExtIdx >= 0) plan->markExternalInputPlaceholder(config->embeddingsExtIdx);
    if (config->maskExtIdx >= 0) plan->markExternalInputPlaceholder(config->maskExtIdx);
    if (config->posIdsExtIdx >= 0) plan->markExternalInputPlaceholder(config->posIdsExtIdx);
    if (config->inputIdsExtIdx >= 0) plan->markExternalInputPlaceholder(config->inputIdsExtIdx);
    if (config->causalMaskExtIdx >= 0) plan->markExternalInputPlaceholder(config->causalMaskExtIdx);
    if (config->attnMaskReformatExtIdx >= 0) plan->markExternalInputPlaceholder(config->attnMaskReformatExtIdx);
    if (config->positionOffsetExtIdx >= 0) plan->markExternalInputPlaceholder(config->positionOffsetExtIdx);
    if (config->cachePositionExtIdx >= 0) plan->markExternalInputPlaceholder(config->cachePositionExtIdx);
    if (config->actualSequenceLengthExtIdx >= 0) {
        plan->markExternalInputPlaceholder(config->actualSequenceLengthExtIdx);
    }
    NDArray* pleNgramArr = nullptr;
    std::vector<LongType> cpuPleHistory;
    if (config->pleNgramExtIdx >= 0 && config->pleNgramExtIdx < numExtInputs &&
        config->pleNgramSize >= 2 && config->pleHeadsPerNgram >= 1 &&
        config->pleMultipliers != nullptr && config->pleHeadVocabSizes != nullptr &&
        config->pleHeadOffsets != nullptr) {
        pleNgramArr = extInputs[config->pleNgramExtIdx];
        if (pleNgramArr != nullptr) {
            plan->markExternalInputPlaceholder(config->pleNgramExtIdx);
            const int nPrev = config->pleNgramSize - 1;
            cpuPleHistory.assign(static_cast<size_t>(nPrev), static_cast<LongType>(-1));
            if (config->pleInitialHistory != nullptr) {
                for (int i = 0; i < nPrev; ++i) cpuPleHistory[i] = config->pleInitialHistory[i];
            }
        }
    }
    const bool pleWindowMode_cpu = pleNgramArr != nullptr && pleNgramArr->rankOf() >= 2 && pleNgramArr->sizeAt(1) > 1;
    auto fillCpuPleWindow = [&](int activeW) {
        if (!pleWindowMode_cpu || inputIds == nullptr) return;
        const int ngramSize = config->pleNgramSize;
        const int headsPerNgram = config->pleHeadsPerNgram;
        const int nPrev = ngramSize - 1;
        const int totalHeads = nPrev * headsPerNgram;
        const int totalW = static_cast<int>(pleNgramArr->sizeAt(1));
        const LongType eosTok = config->pleEosTokenId;
        inputIds->syncToHost();
        const auto* inIds = inputIds->bufferAsT<LongType>();
        auto* pleOut = pleNgramArr->bufferAsT<LongType>();
        std::vector<LongType> hist = cpuPleHistory;
        LongType ctx[AutoregressiveDecodeConfig::PLE_MAX_NGRAM_SIZE];
        for (int w = 0; w < totalW; ++w) {
            const LongType curTok = (w < activeW) ? inIds[w] : static_cast<LongType>(0);
            ctx[0] = curTok;
            bool cut = false;
            for (int s = 1; s < ngramSize; ++s) {
                const LongType prevTok = cut ? static_cast<LongType>(-1) : hist[static_cast<size_t>(nPrev - s)];
                cut = cut || prevTok < 0 || prevTok == eosTok;
                ctx[s] = cut ? eosTok : prevTok;
            }
            LongType* rowOut = pleOut + static_cast<LongType>(w) * static_cast<LongType>(totalHeads);
            for (int n = 2; n <= ngramSize; ++n) {
                uint64_t mixed = static_cast<uint64_t>(ctx[0]) * static_cast<uint64_t>(config->pleMultipliers[0]);
                for (int j = 1; j < n; ++j) {
                    mixed ^= static_cast<uint64_t>(ctx[j]) * static_cast<uint64_t>(config->pleMultipliers[j]);
                }
                const int headBase = (n - 2) * headsPerNgram;
                for (int g = 0; g < headsPerNgram; ++g) {
                    const int h = headBase + g;
                    const uint64_t vocab = static_cast<uint64_t>(config->pleHeadVocabSizes[h]);
                    rowOut[h] = static_cast<LongType>(mixed % vocab) + config->pleHeadOffsets[h];
                }
            }
            for (int i = 0; i + 1 < nPrev; ++i) hist[static_cast<size_t>(i)] = hist[static_cast<size_t>(i + 1)];
            if (nPrev > 0) hist[static_cast<size_t>(nPrev - 1)] = curTok;
        }
        pleNgramArr->tickWriteHost();
        pleNgramArr->syncToDevice();
    };
    auto advanceCpuPleHistory = [&](int consumedCount) {
        if (!pleWindowMode_cpu || inputIds == nullptr || consumedCount <= 0) return;
        const int nPrev = config->pleNgramSize - 1;
        if (nPrev <= 0) return;
        inputIds->syncToHost();
        const auto* inIds = inputIds->bufferAsT<LongType>();
        for (int t = 0; t < consumedCount; ++t) {
            for (int i = 0; i + 1 < nPrev; ++i) cpuPleHistory[static_cast<size_t>(i)] = cpuPleHistory[static_cast<size_t>(i + 1)];
            cpuPleHistory[static_cast<size_t>(nPrev - 1)] = inIds[t];
        }
    };
    std::vector<int> nonPrefixConvPairs_cpu;
    if (config->numConvStatePairs > 0 && config->convStateExtIndices != nullptr
        && config->mtpPrefixSelectMode != 0) {
        for (int s = 0; s < config->numConvStatePairs; ++s) {
            const int extIdx = config->convStateExtIndices[s];
            bool covered = false;
            for (int p = 0; p < config->mtpPrefixConvLayerCount && !covered; ++p) {
                covered = (config->mtpPrefixConvInputIndices[p] == extIdx);
            }
            if (!covered) nonPrefixConvPairs_cpu.push_back(s);
        }
    }
    // GDN/conv state: device-written via D2D copy on DSP stream — NOT placeholder
    if (config->numGdnStatePairs > 0 && config->gdnStateExtIndices != nullptr) {
        for (int s = 0; s < config->numGdnStatePairs; s++) {
            int extIdx = config->gdnStateExtIndices[s];
            if (extIdx >= 0) {
                plan->markExternalInputVariable(extIdx);
                if (extIdx < numExtInputs && extInputs[extIdx] != nullptr &&
                    !plan->isDeviceManagedExternalInput(extIdx, extInputs[extIdx])) {
                    plan->registerDeviceManagedExternalInput(extInputs[extIdx]);
                }
            }
        }
    }
    if (config->numConvStatePairs > 0 && config->convStateExtIndices != nullptr) {
        for (int s = 0; s < config->numConvStatePairs; s++) {
            int extIdx = config->convStateExtIndices[s];
            if (extIdx >= 0) {
                plan->markExternalInputVariable(extIdx);
                if (extIdx < numExtInputs && extInputs[extIdx] != nullptr &&
                    !plan->isDeviceManagedExternalInput(extIdx, extInputs[extIdx])) {
                    plan->registerDeviceManagedExternalInput(extInputs[extIdx]);
                }
            }
        }
    }
    // KV cache: device-written by attention kernels — NOT placeholder
    if (config->kvInputExtIndices != nullptr) {
        for (int kv = 0; kv < 2 * numKvPairs; kv++) {
            int kvIdx = config->kvInputExtIndices[kv];
            if (kvIdx >= 0) {
                plan->markExternalInputVariable(kvIdx);
                if (kvIdx < numExtInputs && extInputs[kvIdx] != nullptr &&
                    !plan->isDeviceManagedExternalInput(kvIdx, extInputs[kvIdx])) {
                    plan->registerDeviceManagedExternalInput(extInputs[kvIdx]);
                }
            }
        }
    }

    // In-place GDN state commit flag (DecodeConfig::recurrentCommitFlag): same wiring
    // contract as the CUDA loop - the flag must be the target plan's own external input,
    // marked VARIABLE, and held at 0 except during steady-state scalar steps where
    // executeSteadyState() applies each GDN op once so it commits directly into stateIn.
    struct RecurrentCommitFlagGuard {
        NDArray* flag = nullptr;
        int32_t value = 0;
        void set(int32_t next) {
            if (flag == nullptr || value == next) return;
            flag->p(0, next);
            flag->syncToDevice();
            value = next;
        }
        ~RecurrentCommitFlagGuard() {
            if (flag != nullptr && value != 0) {
                flag->p(0, static_cast<int32_t>(0));
                flag->syncToDevice();
                value = 0;
            }
        }
    } recurrentCommitGuard;
    if (config->recurrentCommitFlag != nullptr) {
        NDArray* recurrentCommitFlag = config->recurrentCommitFlag;
        int flagExtIdx = -1;
        for (int i = 0; i < numExtInputs && flagExtIdx < 0; ++i) {
            if (extInputs[i] != nullptr &&
                (extInputs[i] == recurrentCommitFlag ||
                 (extInputs[i]->dataBuffer() != nullptr &&
                  extInputs[i]->dataBuffer() == recurrentCommitFlag->dataBuffer()))) {
                flagExtIdx = i;
            }
        }
        REQUIRE_TRUE(flagExtIdx >= 0, 0,
                     "autoregressive_decode: the recurrent commit flag is not an external input "
                     "of the target plan");
        plan->markExternalInputVariable(flagExtIdx);
        recurrentCommitFlag->p(0, static_cast<int32_t>(0));
        recurrentCommitFlag->syncToDevice();
        recurrentCommitGuard.flag = recurrentCommitFlag;
        recurrentCommitGuard.value = 0;
    }

    // ── ADR 0106 Phase 1: window substrate ──────────────────────────────────
    // When activeWindow > 1, we replace the single-token mask/posIds with
    // the pre-allocated window tensors. These are updated in-place each step
    // so device addresses remain stable (pointer-stability contract, ADR 0105).
    // The MASK_FILL value for float masks that mark positions as inaccessible.
    constexpr float WINDOW_MASK_FILL = -3.4028235e+38f;

    const bool useWindowSubstrate = (config->windowMax > 1
                                     && (config->windowGridMask != nullptr
                                         || (config->planOwnsKvScatter && config->causalMaskExtIdx < 0))
                                     && (config->windowPositionGrid != nullptr || config->planOwnsKvScatter));

    // ── ADR 0106 Phase 2 speculative decode state (CPU) ───────────────────
    const int specK_cpu = config->speculativeK;
    const bool useNgram_cpu = (specK_cpu > 0
                               && config->speculatorType == 1
                               && useWindowSubstrate
                               && config->windowMax >= specK_cpu + 1);
    const bool useMtp_cpu = (specK_cpu > 0
                             && config->speculatorType == 2
                             && useWindowSubstrate
                             && config->windowMax >= specK_cpu + 1
                             && config->mtpPlanHandle != nullptr
                             && config->mtpExtInputContext != nullptr);
    // Draft-model drafter (speculatorType 3): a second full decoder with its own plan, context and KV caches.
    const bool useDraft_cpu = (specK_cpu > 0
                               && config->speculatorType == 3
                               && useWindowSubstrate
                               && config->windowMax >= specK_cpu + 1
                               && config->draftPlanHandle != nullptr
                               && config->draftExtInputContext != nullptr);
    const bool useSpeculative_cpu = useNgram_cpu || useMtp_cpu || useDraft_cpu;

    // Host-side n-gram tables learned only from verified output tokens.
    std::unordered_map<LongType, LongType> ngramTable_cpu;
    std::unordered_map<LongType, std::unordered_map<LongType, LongType>> trigramTable_cpu;
    if (useNgram_cpu) {
        ngramTable_cpu.reserve(256);
        trigramTable_cpu.reserve(256);
    }
    LongType specPreviousToken_cpu = -1;
    LongType specCurrentToken_cpu = -1;

    // Qwen3.5's bundled predictor is an independent scalar DSP plan. Its
    // external-input addresses are stable for the whole decode call.
    // MTP METADATA vs MTP DRAFTING (CUDA mirror): the predictor RESOURCES (plan, context, ext-input wiring) are
    // gated on metadata presence, NOT on useMtp_cpu (which additionally
    // requires specK>0). With the Java-side K=0 wiring fixed, the session
    // now attaches MTP resources at effective K=0, and the CPU epilogue's
    // maintenance/publication paths must keep the predictor state advancing
    // across scalar-only stretches ("MTP resources present, drafting
    // disabled, predictor maintained").
    const bool mtpMetadataReady_cpu = config->mtpPlanHandle != nullptr
                                      && config->mtpExtInputContext != nullptr;
    graph::NativeDynamicShapePlan* mtpPlan_cpu = (useMtp_cpu || mtpMetadataReady_cpu)
        ? config->mtpPlanHandle : nullptr;
    graph::Context* mtpContext_cpu = (useMtp_cpu || mtpMetadataReady_cpu)
        ? reinterpret_cast<graph::Context*>(config->mtpExtInputContext) : nullptr;
    std::vector<NDArray*> mtpExtInputsVec_cpu;
    std::vector<NDArray*> mtpPlanOutputsVec_cpu;
    NDArray** mtpExtInputs_cpu = nullptr;
    NDArray** mtpPlanOutputs_cpu = nullptr;
    int mtpNumExtInputs_cpu = 0;
    int mtpNumOutputs_cpu = 0;
    LongType mtpMaskLen_cpu = 0;

    if (mtpPlan_cpu != nullptr && mtpContext_cpu != nullptr) {
        REQUIRE_TRUE(mtpContext_cpu != nullptr, 0,
                     "autoregressive_decode: MTP CPU context is null");
        mtpNumExtInputs_cpu = config->mtpNumPlanExternalInputs;
        mtpNumOutputs_cpu = mtpPlan_cpu->getNumRequestedOutputs();
        REQUIRE_TRUE(mtpNumExtInputs_cpu > 0 && mtpNumOutputs_cpu > 0, 0,
                     "autoregressive_decode: invalid MTP CPU plan dimensions inputs=%d outputs=%d",
                     mtpNumExtInputs_cpu, mtpNumOutputs_cpu);
        auto validMtpExtIdx_cpu = [&](int idx) {
            return idx >= 0 && idx < mtpNumExtInputs_cpu;
        };
        REQUIRE_TRUE(validMtpExtIdx_cpu(config->mtpInputIdsExtIdx)
                         && validMtpExtIdx_cpu(config->mtpTargetHiddenExtIdx)
                         && (config->mtpCausalMaskExtIdx == -1 || validMtpExtIdx_cpu(config->mtpCausalMaskExtIdx))
                         && (config->mtpPositionOffsetExtIdx == -1 || validMtpExtIdx_cpu(config->mtpPositionOffsetExtIdx))
                         && validMtpExtIdx_cpu(config->mtpCachePositionExtIdx)
                         && validMtpExtIdx_cpu(config->mtpKvInputExtIndices[0])
                         && validMtpExtIdx_cpu(config->mtpKvInputExtIndices[1]),
                     0, "autoregressive_decode: MTP CPU external-input index is out of range");

        mtpExtInputsVec_cpu.resize(mtpNumExtInputs_cpu);
        for (int i = 0; i < mtpNumExtInputs_cpu; i++) {
            mtpExtInputsVec_cpu[i] = mtpContext_cpu->array(i);
        }
        mtpExtInputsVec_cpu[config->mtpInputIdsExtIdx] = config->mtpInputIds;
        mtpExtInputsVec_cpu[config->mtpTargetHiddenExtIdx] = config->mtpTargetHidden;
        if (config->mtpCausalMaskExtIdx >= 0) {
            mtpExtInputsVec_cpu[config->mtpCausalMaskExtIdx] = config->mtpCausalMask;
        }
        if (config->mtpPositionOffsetExtIdx >= 0) {
            mtpExtInputsVec_cpu[config->mtpPositionOffsetExtIdx] = config->mtpPositionOffset;
        }
        mtpExtInputsVec_cpu[config->mtpCachePositionExtIdx] = config->mtpCachePosition;
        mtpExtInputsVec_cpu[config->mtpKvInputExtIndices[0]] = config->mtpKvBuffers[0];
        mtpExtInputsVec_cpu[config->mtpKvInputExtIndices[1]] = config->mtpKvBuffers[1];
        mtpExtInputs_cpu = mtpExtInputsVec_cpu.data();

        mtpPlanOutputsVec_cpu.resize(mtpNumOutputs_cpu, nullptr);
        mtpPlanOutputs_cpu = mtpPlanOutputsVec_cpu.data();
        mtpMaskLen_cpu = (config->mtpCausalMaskExtIdx >= 0 && config->mtpCausalMask != nullptr)
            ? config->mtpCausalMask->sizeAt(-1)
            : config->mtpKvBuffers[0]->sizeAt(1);

        mtpPlan_cpu->markExternalInputPlaceholder(config->mtpInputIdsExtIdx);
        mtpPlan_cpu->markExternalInputPlaceholder(config->mtpTargetHiddenExtIdx);
        if (config->mtpCausalMaskExtIdx >= 0) {
            mtpPlan_cpu->markExternalInputPlaceholder(config->mtpCausalMaskExtIdx);
        }
        if (config->mtpPositionOffsetExtIdx >= 0) {
            mtpPlan_cpu->markExternalInputPlaceholder(config->mtpPositionOffsetExtIdx);
        }
        mtpPlan_cpu->markExternalInputPlaceholder(config->mtpCachePositionExtIdx);
        mtpPlan_cpu->markExternalInputVariable(config->mtpKvInputExtIndices[0]);
        mtpPlan_cpu->markExternalInputVariable(config->mtpKvInputExtIndices[1]);
        if (config->mtpQsaKeyCacheExtIdx >= 0 && config->mtpQsaKeyCacheExtIdx < mtpNumExtInputs_cpu) {
            mtpPlan_cpu->markExternalInputVariable(config->mtpQsaKeyCacheExtIdx);
        }
    }

    NDArray* mtpQsaKeyCache_cpu = nullptr;
    if (mtpPlan_cpu != nullptr && config->mtpQsaKeyCacheExtIdx >= 0
            && config->mtpQsaKeyCacheExtIdx < mtpNumExtInputs_cpu) {
        mtpQsaKeyCache_cpu = mtpExtInputsVec_cpu[config->mtpQsaKeyCacheExtIdx];
    }
    auto scatterMtpQsaKRawCpu = [&](NDArray* kRaw, LongType predictorBase, int activeRows) {
        if (mtpQsaKeyCache_cpu == nullptr || kRaw == nullptr || activeRows <= 0) return;
        REQUIRE_TRUE(mtpQsaKeyCache_cpu->rankOf() == 3 && kRaw->rankOf() == 3
                         && mtpQsaKeyCache_cpu->sizeAt(0) == 1 && kRaw->sizeAt(0) == 1
                         && kRaw->sizeAt(1) >= activeRows
                         && mtpQsaKeyCache_cpu->sizeAt(2) == kRaw->sizeAt(2)
                         && mtpQsaKeyCache_cpu->dataType() == kRaw->dataType()
                         && predictorBase >= 0
                         && predictorBase + activeRows <= mtpQsaKeyCache_cpu->sizeAt(1),
                     0, "autoregressive_decode: CPU MTP QSA key cache scatter contract violation");
        kRaw->syncToHost();
        mtpQsaKeyCache_cpu->syncToHost();
        const size_t rowBytes = static_cast<size_t>(kRaw->sizeAt(2)) * static_cast<size_t>(kRaw->sizeOfT());
        const size_t totalBytes = static_cast<size_t>(activeRows) * rowBytes;
        auto* dstBytes = reinterpret_cast<char*>(mtpQsaKeyCache_cpu->buffer())
            + static_cast<size_t>(predictorBase) * rowBytes;
        const auto* srcBytes = reinterpret_cast<const char*>(kRaw->buffer());
        std::memcpy(dstBytes, srcBytes, totalBytes);
        mtpQsaKeyCache_cpu->tickWriteHost();
        mtpQsaKeyCache_cpu->syncToDevice();
    };

#if !defined(SD_VULKAN)
    std::vector<NDArray*> mtpRepairExtInputsVec_cpu;
    std::vector<NDArray*> mtpRepairPlanOutputsVec_cpu;
    NDArray** mtpRepairExtInputs_cpu = nullptr;
    NDArray** mtpRepairPlanOutputs_cpu = nullptr;
    const bool mtpRepairReady_cpu = config->mtpRepairPlanHandle != nullptr
        && config->mtpRepairExtInputContext != nullptr;
    if (mtpRepairReady_cpu) {
        auto* repairContext = reinterpret_cast<graph::Context*>(config->mtpRepairExtInputContext);
        REQUIRE_TRUE(config->mtpRepairNumPlanExternalInputs > 0
                         && config->mtpRepairNumPlanOutputs > 0,
                     0, "autoregressive_decode: invalid MTP CPU repair plan dimensions");
        mtpRepairExtInputsVec_cpu.resize(config->mtpRepairNumPlanExternalInputs);
        for (int i = 0; i < config->mtpRepairNumPlanExternalInputs; i++) {
            mtpRepairExtInputsVec_cpu[i] = repairContext->array(i);
        }
        auto setRepairInput_cpu = [&](int idx, NDArray* array) {
            if (idx >= 0 && idx < static_cast<int>(mtpRepairExtInputsVec_cpu.size()))
                mtpRepairExtInputsVec_cpu[idx] = array;
        };
        setRepairInput_cpu(config->mtpRepairInputIdsExtIdx, config->mtpInputIds);
        setRepairInput_cpu(config->mtpRepairTargetHiddenExtIdx, config->mtpTargetHidden);
        setRepairInput_cpu(config->mtpRepairCausalMaskExtIdx, config->mtpCausalMask);
        setRepairInput_cpu(config->mtpRepairPositionOffsetExtIdx, config->mtpPositionOffset);
        setRepairInput_cpu(config->mtpRepairCachePositionExtIdx, config->mtpCachePosition);
        setRepairInput_cpu(config->mtpRepairKvInputExtIndices[0], config->mtpKvBuffers[0]);
        setRepairInput_cpu(config->mtpRepairKvInputExtIndices[1], config->mtpKvBuffers[1]);
        mtpRepairExtInputs_cpu = mtpRepairExtInputsVec_cpu.data();
        mtpRepairPlanOutputsVec_cpu.resize(config->mtpRepairNumPlanOutputs, nullptr);
        mtpRepairPlanOutputs_cpu = mtpRepairPlanOutputsVec_cpu.data();
        auto markRepairPlaceholder_cpu = [&](int idx) {
            if (idx >= 0) config->mtpRepairPlanHandle->markExternalInputPlaceholder(idx);
        };
        markRepairPlaceholder_cpu(config->mtpRepairInputIdsExtIdx);
        markRepairPlaceholder_cpu(config->mtpRepairTargetHiddenExtIdx);
        markRepairPlaceholder_cpu(config->mtpRepairCausalMaskExtIdx);
        markRepairPlaceholder_cpu(config->mtpRepairPositionOffsetExtIdx);
        markRepairPlaceholder_cpu(config->mtpRepairCachePositionExtIdx);
        if (config->mtpRepairKvInputExtIndices[0] >= 0)
            config->mtpRepairPlanHandle->markExternalInputVariable(config->mtpRepairKvInputExtIndices[0]);
        if (config->mtpRepairKvInputExtIndices[1] >= 0)
            config->mtpRepairPlanHandle->markExternalInputVariable(config->mtpRepairKvInputExtIndices[1]);
    }

    std::vector<NDArray*> mtpRepairBatchExtInputsVec_cpu;
    std::vector<NDArray*> mtpRepairBatchPlanOutputsVec_cpu;
    NDArray** mtpRepairBatchExtInputs_cpu = nullptr;
    NDArray** mtpRepairBatchPlanOutputs_cpu = nullptr;
    const bool mtpRepairBatchReady_cpu = config->mtpRepairBatchPlanHandle != nullptr
        && config->mtpRepairBatchExtInputContext != nullptr
        && config->mtpRepairBatchWidth > 0;
    if (mtpRepairBatchReady_cpu) {
        auto* batchRepairContext = reinterpret_cast<graph::Context*>(config->mtpRepairBatchExtInputContext);
        REQUIRE_TRUE(config->mtpRepairBatchNumPlanExternalInputs > 0
                         && config->mtpRepairBatchNumPlanOutputs > 0,
                     0, "autoregressive_decode: invalid batched MTP CPU repair plan dimensions");
        REQUIRE_TRUE(config->mtpRepairBatchInputIds != nullptr
                         && config->mtpRepairBatchTargetHidden != nullptr
                         && config->mtpRepairBatchCausalMask != nullptr
                         && config->mtpRepairBatchPositionOffset != nullptr
                         && config->mtpRepairBatchCachePosition != nullptr
                         && config->mtpRepairBatchInputIds->rankOf() == 2
                         && config->mtpRepairBatchInputIds->sizeAt(0) == 1
                         && config->mtpRepairBatchInputIds->sizeAt(1) == config->mtpRepairBatchWidth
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
                     0, "autoregressive_decode: batched MTP CPU repair inputs violate fixed-width B=1 contract");
        mtpRepairBatchExtInputsVec_cpu.resize(config->mtpRepairBatchNumPlanExternalInputs);
        for (int i = 0; i < config->mtpRepairBatchNumPlanExternalInputs; i++) {
            mtpRepairBatchExtInputsVec_cpu[i] = batchRepairContext->array(i);
        }
        auto setBatchRepairInput_cpu = [&](int idx, NDArray* array) {
            if (idx >= 0 && idx < static_cast<int>(mtpRepairBatchExtInputsVec_cpu.size()))
                mtpRepairBatchExtInputsVec_cpu[idx] = array;
        };
        setBatchRepairInput_cpu(config->mtpRepairBatchInputIdsExtIdx, config->mtpRepairBatchInputIds);
        setBatchRepairInput_cpu(config->mtpRepairBatchTargetHiddenExtIdx, config->mtpRepairBatchTargetHidden);
        setBatchRepairInput_cpu(config->mtpRepairBatchCausalMaskExtIdx, config->mtpRepairBatchCausalMask);
        setBatchRepairInput_cpu(config->mtpRepairBatchPositionOffsetExtIdx, config->mtpRepairBatchPositionOffset);
        setBatchRepairInput_cpu(config->mtpRepairBatchCachePositionExtIdx, config->mtpRepairBatchCachePosition);
        setBatchRepairInput_cpu(config->mtpRepairBatchKvInputExtIndices[0], config->mtpKvBuffers[0]);
        setBatchRepairInput_cpu(config->mtpRepairBatchKvInputExtIndices[1], config->mtpKvBuffers[1]);
        mtpRepairBatchExtInputs_cpu = mtpRepairBatchExtInputsVec_cpu.data();
        mtpRepairBatchPlanOutputsVec_cpu.resize(config->mtpRepairBatchNumPlanOutputs, nullptr);
        mtpRepairBatchPlanOutputs_cpu = mtpRepairBatchPlanOutputsVec_cpu.data();
        auto markBatchRepairPlaceholder_cpu = [&](int idx) {
            if (idx >= 0) config->mtpRepairBatchPlanHandle->markExternalInputPlaceholder(idx);
        };
        markBatchRepairPlaceholder_cpu(config->mtpRepairBatchInputIdsExtIdx);
        markBatchRepairPlaceholder_cpu(config->mtpRepairBatchTargetHiddenExtIdx);
        markBatchRepairPlaceholder_cpu(config->mtpRepairBatchCausalMaskExtIdx);
        markBatchRepairPlaceholder_cpu(config->mtpRepairBatchPositionOffsetExtIdx);
        markBatchRepairPlaceholder_cpu(config->mtpRepairBatchCachePositionExtIdx);
        if (config->mtpRepairBatchKvInputExtIndices[0] >= 0)
            config->mtpRepairBatchPlanHandle->markExternalInputVariable(config->mtpRepairBatchKvInputExtIndices[0]);
        if (config->mtpRepairBatchKvInputExtIndices[1] >= 0)
            config->mtpRepairBatchPlanHandle->markExternalInputVariable(config->mtpRepairBatchKvInputExtIndices[1]);
    }
#endif

    // The predictor's logits of its latest forward: the distribution a sampled MTP draft is drawn from.
    NDArray* lastMtpLogits_cpu = nullptr;

    // Draft-model drafter (speculatorType 3). Every array of the draft plan is registered in its own
    // ext-input context; nothing is passed as an op input.
    graph::NativeDynamicShapePlan* draftPlan_cpu = useDraft_cpu ? config->draftPlanHandle : nullptr;
    std::vector<NDArray*> draftExtInputsVec_cpu;
    std::vector<NDArray*> draftPlanOutputsVec_cpu;
    NDArray* draftInputIds_cpu = nullptr;
    NDArray* draftPosIds_cpu = nullptr;
    NDArray* draftCausalMask_cpu = nullptr;
    NDArray* draftPositionOffset_cpu = nullptr;
    NDArray* draftCachePosition_cpu = nullptr;
    NDArray* draftAttentionMask_cpu = nullptr;
    NDArray* draftAttnMaskReformat_cpu = nullptr;
    LongType draftCapacity_cpu = 0;
    if (useDraft_cpu) {
        graph::Context* draftContext = reinterpret_cast<graph::Context*>(config->draftExtInputContext);
        draftExtInputsVec_cpu.resize(config->draftNumPlanExternalInputs);
        for (int i = 0; i < config->draftNumPlanExternalInputs; i++) draftExtInputsVec_cpu[i] = draftContext->array(i);
        draftPlanOutputsVec_cpu.resize(config->draftNumPlanOutputs, nullptr);
        auto draftArray = [&](int idx) -> NDArray* {
            if (idx < 0) return nullptr;
            REQUIRE_TRUE(draftExtInputsVec_cpu[idx] != nullptr, 0,
                         "autoregressive_decode: draft-model external input %d is not registered in its context", idx);
            return draftExtInputsVec_cpu[idx];
        };
        draftInputIds_cpu = draftArray(config->draftInputIdsExtIdx);
        draftPosIds_cpu = draftArray(config->draftPosIdsExtIdx);
        draftCausalMask_cpu = draftArray(config->draftCausalMaskExtIdx);
        draftPositionOffset_cpu = draftArray(config->draftPositionOffsetExtIdx);
        draftCachePosition_cpu = draftArray(config->draftCachePositionExtIdx);
        draftAttentionMask_cpu = draftArray(config->draftAttentionMaskExtIdx);
        draftAttnMaskReformat_cpu = draftArray(config->draftAttnMaskReformatExtIdx);
        REQUIRE_TRUE(draftInputIds_cpu->lengthOf() == 1, 0,
                     "autoregressive_decode: the draft-model token-id input must hold one token, got %lld",
                     (long long)draftInputIds_cpu->lengthOf());
        // The draft KV capacity bounds every position the draft may be asked to consume.
        draftCapacity_cpu = std::numeric_limits<LongType>::max();
        if (draftCausalMask_cpu != nullptr) draftCapacity_cpu = std::min(draftCapacity_cpu, draftCausalMask_cpu->sizeAt(-1));
        if (draftAttentionMask_cpu != nullptr) draftCapacity_cpu = std::min(draftCapacity_cpu, draftAttentionMask_cpu->sizeAt(-1));
        if (draftAttnMaskReformat_cpu != nullptr) draftCapacity_cpu = std::min(draftCapacity_cpu, draftAttnMaskReformat_cpu->sizeAt(-1));
        for (int kv = 0; kv < config->draftNumKvInputs; kv++) {
            NDArray* kvBuffer = draftArray(config->draftKvInputExtIndices[kv]);
            REQUIRE_TRUE(kvBuffer != nullptr && kvBuffer->rankOf() == 4, 0,
                         "autoregressive_decode: draft-model KV buffer %d must be rank 4 [batch, maxSeqLen, heads, dim]", kv);
            draftCapacity_cpu = std::min(draftCapacity_cpu, kvBuffer->sizeAt(1));
        }
        REQUIRE_TRUE(draftCapacity_cpu != std::numeric_limits<LongType>::max() && draftCapacity_cpu > 0, 0,
                     "autoregressive_decode: the draft model declares no mask or KV capacity");
        draftPlan_cpu->markExternalInputPlaceholder(config->draftInputIdsExtIdx);
        if (config->draftPosIdsExtIdx >= 0) draftPlan_cpu->markExternalInputPlaceholder(config->draftPosIdsExtIdx);
        if (config->draftCausalMaskExtIdx >= 0) draftPlan_cpu->markExternalInputPlaceholder(config->draftCausalMaskExtIdx);
        if (config->draftPositionOffsetExtIdx >= 0) draftPlan_cpu->markExternalInputPlaceholder(config->draftPositionOffsetExtIdx);
        if (config->draftCachePositionExtIdx >= 0) draftPlan_cpu->markExternalInputPlaceholder(config->draftCachePositionExtIdx);
        if (config->draftAttentionMaskExtIdx >= 0) draftPlan_cpu->markExternalInputPlaceholder(config->draftAttentionMaskExtIdx);
        if (config->draftAttnMaskReformatExtIdx >= 0) draftPlan_cpu->markExternalInputPlaceholder(config->draftAttnMaskReformatExtIdx);
        for (int kv = 0; kv < config->draftNumKvInputs; kv++) {
            draftPlan_cpu->markExternalInputVariable(config->draftKvInputExtIndices[kv]);
        }
    }

    // (The CPU-side argmax / no-candidate / row-stride helpers moved to
    // verificationRowScan above, the one place that still scans rows.)

    auto executeMtpCpu = [&](LongType tokenId, LongType position, bool computeDraft = true) -> LongType {
        // PREDICTOR ROW MAPPING (packet 2, CPU mirror of executeMtpCuda): the
        // argument is a TARGET input-token position P; the predictor consumes
        // the pair (x_(P+1), h_P) at predictor row r = P - 1 (rope = r,
        // slot = r). Callers keep target coordinates; this boundary converts
        // exactly once. Bounds: P >= 1 and the converted row must fit the
        // predictor mask and both KV buffers BEFORE any predictor-cache
        // indexing - a caller bug surfaces here as a loud failure, not a clamp.
        REQUIRE_TRUE(position >= 1, 0,
                     "autoregressive_decode: MTP CPU target token position "
                     "must be >= 1, got %lld",
                     (long long)position);
        const LongType predictorRow = position - 1;
        // CACHE LAYOUT CONTRACT: the MTP predictor
        // KV cache is BSHD [batch, maxSeqLen, heads, dim] (kv_scatter.h:148,
        // kvInPlaceWriteBSHD reads cacheMaxSeqLen = sizeAt(1)) - the SEQUENCE
        // dimension is dim 1, unambiguously. No max() heuristic: a transposed
        // cache where heads > seq would otherwise pass the old check.
        REQUIRE_TRUE(config->mtpKvBuffers[0] != nullptr && config->mtpKvBuffers[1] != nullptr,
                     0, "autoregressive_decode: MTP CPU predictor KV buffers are unavailable");
        REQUIRE_TRUE(config->mtpKvBuffers[0]->rankOf() == 4 && config->mtpKvBuffers[1]->rankOf() == 4,
                     0, "autoregressive_decode: MTP CPU predictor KV buffers must be rank 4 "
                        "[batch, maxSeqLen, heads, dim]");
        const LongType kvRows0_cpu = config->mtpKvBuffers[0]->sizeAt(1);
        const LongType kvRows1_cpu = config->mtpKvBuffers[1]->sizeAt(1);
        REQUIRE_TRUE(predictorRow < mtpMaskLen_cpu
                && predictorRow < kvRows0_cpu
                && predictorRow < kvRows1_cpu,
            0,
            "autoregressive_decode: MTP CPU predictor row %lld (target position %lld) "
            "is outside cache/mask capacity (seq capacity %lld/%lld, mask %lld)",
            (long long)predictorRow, (long long)position,
            (long long)kvRows0_cpu, (long long)kvRows1_cpu, (long long)mtpMaskLen_cpu);
        // DRAFTING gate: the maintenance callers below may run executeMtpCpu
        // with useMtp_cpu false (resource-present K=0); a null plan is still
        // a hard error.
        REQUIRE_TRUE(mtpPlan_cpu != nullptr && mtpContext_cpu != nullptr, 0,
                     "autoregressive_decode: attempted MTP CPU execution while MTP is disabled");
        config->mtpInputIds->p(0, tokenId);
        config->mtpPositionOffset->p(0, predictorRow);
        config->mtpCachePosition->p(0, predictorRow);
        if (config->mtpCausalMaskExtIdx >= 0) {
            NDArray::preparePrimaryUse({config->mtpCausalMask}, {}, true);
            BUILD_SINGLE_SELECTOR(config->mtpCausalMask->dataType(), updateCausalMaskCpu,
                                  (config->mtpCausalMask->buffer(), predictorRow, mtpMaskLen_cpu),
                                  SD_FLOAT_TYPES);
            NDArray::registerPrimaryUse({config->mtpCausalMask}, {});
        }

        if (p0RepairActive) {
            p0.predictorRepairForwards++;
            p0.predictorRepairLmHeadForwards++;
        } else if (p0MaintenanceActive) {
            p0.predictorMaintenanceForwards++;
        } else {
            p0.predictorProposalForwards++;
        }
        const auto mtpSettledBefore = decode::SettledSteps::before(mtpPlan_cpu);
        mtpPlan_cpu->bindRandomGenerator(planRandomGenerator);
#if defined(SD_VULKAN)
        Status mtpStatus = mtpPlan_cpu->executeSteadyState(
            mtpExtInputs_cpu, mtpNumExtInputs_cpu,
            mtpPlanOutputs_cpu, mtpNumOutputs_cpu,
            nullptr);
#else
        Status mtpStatus = mtpPlan_cpu->execute(
            mtpExtInputs_cpu, mtpNumExtInputs_cpu,
            mtpPlanOutputs_cpu, mtpNumOutputs_cpu,
            nullptr);
#endif
        settledSteps.after(mtpPlan_cpu, mtpSettledBefore);
        std::string mtpFailureDetail;
        if (mtpStatus != Status::OK) mtpFailureDetail = nestedPlanFailureDetail();
        REQUIRE_TRUE(mtpStatus == Status::OK, 0,
                     "%s [autoregressive_decode nested MTP CPU plan position=%lld, status=%s (%d)]",
                     mtpFailureDetail.c_str(), (long long)position,
                     graph::dsp::dspStatusName(mtpStatus), static_cast<int>(mtpStatus));
        REQUIRE_TRUE(config->mtpLogitsOutputIdx >= 0
                         && config->mtpLogitsOutputIdx < mtpNumOutputs_cpu
                         && mtpPlanOutputs_cpu[config->mtpLogitsOutputIdx] != nullptr,
                     0, "autoregressive_decode: MTP CPU logits output is unavailable");
        REQUIRE_TRUE(config->mtpHiddenOutputIdx >= 0
                         && config->mtpHiddenOutputIdx < mtpNumOutputs_cpu
                         && mtpPlanOutputs_cpu[config->mtpHiddenOutputIdx] != nullptr,
                     0, "autoregressive_decode: MTP CPU hidden output is unavailable");
        if (mtpQsaKeyCache_cpu != nullptr && config->mtpQsaKRawOutputIdx >= 0
                && config->mtpQsaKRawOutputIdx < mtpNumOutputs_cpu) {
            scatterMtpQsaKRawCpu(mtpPlanOutputs_cpu[config->mtpQsaKRawOutputIdx], position, 1);
        }

        NDArray* mtpLogits = mtpPlanOutputs_cpu[config->mtpLogitsOutputIdx];
        // The predictor's greedy pick under the verification scan's own
        // contract (decode_verification_scan.h): device-resident predictor
        // logits are argmaxed ON the device (compact index readback), never
        // made host-readable row by row. Skip when caller discards draft
        // (prefix repair / maintenance forwards).
        LongType draft = 0;
        if (computeDraft) {
            verificationRowScan(mtpLogits, 1, &draft, nullptr, context);
        }
        NDArray* mtpHiddenOut = mtpPlanOutputs_cpu[config->mtpHiddenOutputIdx];
#if defined(SD_VULKAN) && defined(HAVE_VULKAN) && HAVE_VULKAN
        if (config->mtpTargetHidden->dataType() == mtpHiddenOut->dataType() &&
            config->mtpTargetHidden->lengthOf() == mtpHiddenOut->lengthOf() &&
            config->mtpTargetHidden->ordering() == 'c' &&
            mtpHiddenOut->ordering() == 'c' &&
            shape::strideDescendingCAscendingF(config->mtpTargetHidden->shapeInfo()) &&
            shape::strideDescendingCAscendingF(mtpHiddenOut->shapeInfo())) {
            const size_t hiddenBytes = static_cast<size_t>(mtpHiddenOut->lengthOf()) *
                                       static_cast<size_t>(mtpHiddenOut->sizeOfT());
            config->mtpTargetHidden->dataBuffer()->copyBufferFrom(
                *mtpHiddenOut->dataBuffer(), hiddenBytes,
                config->mtpTargetHidden->offset(), mtpHiddenOut->offset());
        } else {
            config->mtpTargetHidden->assign(mtpHiddenOut);
        }
#else
        if (config->mtpTargetHidden->dataType() == mtpHiddenOut->dataType() &&
            config->mtpTargetHidden->lengthOf() == mtpHiddenOut->lengthOf() &&
            config->mtpTargetHidden->ordering() == 'c' &&
            mtpHiddenOut->ordering() == 'c' &&
            shape::strideDescendingCAscendingF(config->mtpTargetHidden->shapeInfo()) &&
            shape::strideDescendingCAscendingF(mtpHiddenOut->shapeInfo())) {
            const size_t hiddenBytes = static_cast<size_t>(mtpHiddenOut->lengthOf()) *
                                       static_cast<size_t>(mtpHiddenOut->sizeOfT());
            std::memcpy(config->mtpTargetHidden->buffer(), mtpHiddenOut->buffer(), hiddenBytes);
        } else {
            config->mtpTargetHidden->assign(mtpHiddenOut);
        }
#endif
        lastMtpLogits_cpu = mtpLogits;
        return draft;
    };

#if !defined(SD_VULKAN)
    auto executeMtpRepairCpu = [&](LongType tokenId, LongType targetTokenPosition, bool isMaintenance = false) {
        REQUIRE_TRUE(mtpRepairReady_cpu, 0,
                     "autoregressive_decode: MTP CPU KV-only repair plan is unavailable");
        const LongType predictorRow = targetTokenPosition - 1;
        REQUIRE_TRUE(targetTokenPosition >= 1 && predictorRow >= 0, 0,
                     "autoregressive_decode: invalid CPU KV-only repair target position %lld",
                     (long long)targetTokenPosition);
        REQUIRE_TRUE(config->mtpKvBuffers[0] != nullptr && config->mtpKvBuffers[1] != nullptr
                         && config->mtpKvBuffers[0]->rankOf() == 4
                         && config->mtpKvBuffers[1]->rankOf() == 4
                         && predictorRow < config->mtpKvBuffers[0]->sizeAt(1)
                         && predictorRow < config->mtpKvBuffers[1]->sizeAt(1),
                     0, "autoregressive_decode: MTP CPU KV-only repair row %lld outside cache capacity",
                     (long long)predictorRow);
        config->mtpInputIds->p(0, tokenId);
        config->mtpPositionOffset->p(0, predictorRow);
        config->mtpCachePosition->p(0, predictorRow);
        if (config->mtpRepairCausalMaskExtIdx >= 0) {
            REQUIRE_TRUE(predictorRow < mtpMaskLen_cpu, 0,
                         "autoregressive_decode: MTP CPU KV-only repair row %lld outside mask capacity %lld",
                         (long long)predictorRow, (long long)mtpMaskLen_cpu);
            NDArray::preparePrimaryUse({config->mtpCausalMask}, {}, true);
            BUILD_SINGLE_SELECTOR(config->mtpCausalMask->dataType(), updateCausalMaskCpu,
                                  (config->mtpCausalMask->buffer(), predictorRow, mtpMaskLen_cpu),
                                  SD_FLOAT_TYPES);
            NDArray::registerPrimaryUse({config->mtpCausalMask}, {});
        }
        const auto repairSettledBefore = decode::SettledSteps::before(config->mtpRepairPlanHandle);
        config->mtpRepairPlanHandle->bindRandomGenerator(planRandomGenerator);
        Status repairStatus = config->mtpRepairPlanHandle->execute(
            mtpRepairExtInputs_cpu, config->mtpRepairNumPlanExternalInputs,
            mtpRepairPlanOutputs_cpu, config->mtpRepairNumPlanOutputs,
            nullptr);
        settledSteps.after(config->mtpRepairPlanHandle, repairSettledBefore);
        std::string repairFailureDetail;
        if (repairStatus != Status::OK) repairFailureDetail = nestedPlanFailureDetail();
        REQUIRE_TRUE(repairStatus == Status::OK, 0,
                     "%s [autoregressive_decode CPU KV-only repair plan row=%lld, status=%s (%d)]",
                     repairFailureDetail.c_str(), (long long)predictorRow,
                     graph::dsp::dspStatusName(repairStatus), static_cast<int>(repairStatus));
        REQUIRE_TRUE(config->mtpRepairKeyOutputIdx >= 0
                         && config->mtpRepairKeyOutputIdx < config->mtpRepairNumPlanOutputs
                         && config->mtpRepairValueOutputIdx >= 0
                         && config->mtpRepairValueOutputIdx < config->mtpRepairNumPlanOutputs,
                     0, "autoregressive_decode: CPU KV-only repair output indices are invalid");
        NDArray* key = mtpRepairPlanOutputs_cpu[config->mtpRepairKeyOutputIdx];
        NDArray* value = mtpRepairPlanOutputs_cpu[config->mtpRepairValueOutputIdx];
        REQUIRE_TRUE(key != nullptr && value != nullptr && key->rankOf() == 4 && value->rankOf() == 4,
                     0, "autoregressive_decode: CPU KV-only repair outputs are invalid");
        ops::helpers::kvInPlaceWriteBSHD(config->mtpKvBuffers[0], key, &predictorRow, context);
        ops::helpers::kvInPlaceWriteBSHD(config->mtpKvBuffers[1], value, &predictorRow, context);
        if (mtpQsaKeyCache_cpu != nullptr && config->mtpRepairQsaKRawOutputIdx >= 0
                && config->mtpRepairQsaKRawOutputIdx < config->mtpRepairNumPlanOutputs) {
            scatterMtpQsaKRawCpu(mtpRepairPlanOutputs_cpu[config->mtpRepairQsaKRawOutputIdx], predictorRow, 1);
        }
        if (isMaintenance) {
            p0.predictorMaintenanceForwards++;
        } else {
            p0.predictorRepairForwards++;
        }
    };

    auto executeMtpRepairBatchCpu = [&](const LongType* tokens, int activeRows, LongType predictorBase) {
        REQUIRE_TRUE(mtpRepairBatchReady_cpu, 0,
                     "autoregressive_decode: batched MTP CPU KV-only repair plan is unavailable");
        REQUIRE_TRUE(activeRows >= 1 && activeRows <= config->mtpRepairBatchWidth, 0,
                     "autoregressive_decode: invalid CPU active batched repair rows %d/%d",
                     activeRows, config->mtpRepairBatchWidth);
        REQUIRE_TRUE(predictorBase >= 0, 0,
                     "autoregressive_decode: invalid CPU batched repair predictor base %lld",
                     (long long)predictorBase);
        NDArray* ids = config->mtpRepairBatchInputIds;
        NDArray* hidden = config->mtpRepairBatchTargetHidden;
        NDArray* mask = config->mtpRepairBatchCausalMask;
        NDArray* position = config->mtpRepairBatchPositionOffset;
        NDArray* cachePosition = config->mtpRepairBatchCachePosition;
        REQUIRE_TRUE(config->targetHiddenOutputIdx >= 0
                         && config->targetHiddenOutputIdx < numPlanOutputs,
                     0, "autoregressive_decode: batched CPU repair target hidden output index is invalid");
        NDArray* targetHiddenRows = planOutputs[config->targetHiddenOutputIdx];
        REQUIRE_TRUE(targetHiddenRows != nullptr && targetHiddenRows->rankOf() == 3
                         && targetHiddenRows->sizeAt(0) == 1
                         && targetHiddenRows->sizeAt(1) >= activeRows
                         && targetHiddenRows->sizeAt(2) == hidden->sizeAt(2)
                         && targetHiddenRows->dataType() == hidden->dataType()
                         && targetHiddenRows->ordering() == 'c'
                         && shape::strideDescendingCAscendingF(targetHiddenRows->shapeInfo()),
                     0, "autoregressive_decode: batched CPU repair target hidden rows are not contiguous [1,W,H]");
        REQUIRE_TRUE(ids->ordering() == 'c' && shape::strideDescendingCAscendingF(ids->shapeInfo())
                         && hidden->ordering() == 'c' && shape::strideDescendingCAscendingF(hidden->shapeInfo()),
                     0, "autoregressive_decode: batched CPU repair inputs must use contiguous C layout");
        const LongType maskLen = mask->sizeAt(3);
        REQUIRE_TRUE(predictorBase + activeRows <= maskLen, 0,
                     "autoregressive_decode: batched CPU repair active prefix exceeds mask capacity");
        REQUIRE_TRUE(config->mtpKvBuffers[0] != nullptr && config->mtpKvBuffers[1] != nullptr
                         && config->mtpKvBuffers[0]->rankOf() == 4
                         && config->mtpKvBuffers[1]->rankOf() == 4
                         && config->mtpKvBuffers[0]->sizeAt(0) == 1
                         && config->mtpKvBuffers[1]->sizeAt(0) == 1
                         && config->mtpKvBuffers[0]->sizeAt(2) == config->mtpKvBuffers[1]->sizeAt(2)
                         && config->mtpKvBuffers[0]->sizeAt(3) == config->mtpKvBuffers[1]->sizeAt(3)
                         && config->mtpKvBuffers[0]->dataType() == config->mtpKvBuffers[1]->dataType(),
                     0, "autoregressive_decode: batched CPU repair KV caches must be matching BSHD arrays");

        if (ids->dataType() == DataType::INT64) {
            auto* idsBuf = ids->bufferAsT<LongType>();
            for (int r = 0; r < activeRows; ++r) idsBuf[r] = tokens[r];
        } else {
            for (int r = 0; r < activeRows; ++r) ids->p(r, tokens[r]);
        }
        const size_t hiddenRowBytes = static_cast<size_t>(hidden->sizeAt(2)) * static_cast<size_t>(hidden->sizeOfT());
        std::memcpy(hidden->buffer(), targetHiddenRows->buffer(), static_cast<size_t>(activeRows) * hiddenRowBytes);
        position->p(0, predictorBase);
        cachePosition->p(0, predictorBase);
        if (config->mtpRepairBatchCausalMaskExtIdx >= 0) {
            NDArray::preparePrimaryUse({mask}, {}, true);
            BUILD_SINGLE_SELECTOR(mask->dataType(), refillRepairMaskCpu,
                                  (mask->buffer(), static_cast<LongType>(config->mtpRepairBatchWidth),
                                   maskLen, predictorBase),
                                  SD_FLOAT_TYPES);
            NDArray::registerPrimaryUse({mask}, {});
        }

        const auto repairSettledBefore = decode::SettledSteps::before(config->mtpRepairBatchPlanHandle);
        config->mtpRepairBatchPlanHandle->bindRandomGenerator(planRandomGenerator);
        Status repairStatus = config->mtpRepairBatchPlanHandle->execute(
            mtpRepairBatchExtInputs_cpu, config->mtpRepairBatchNumPlanExternalInputs,
            mtpRepairBatchPlanOutputs_cpu, config->mtpRepairBatchNumPlanOutputs,
            nullptr);
        settledSteps.after(config->mtpRepairBatchPlanHandle, repairSettledBefore);
        std::string repairFailureDetail;
        if (repairStatus != Status::OK) repairFailureDetail = nestedPlanFailureDetail();
        REQUIRE_TRUE(repairStatus == Status::OK, 0,
                     "%s [autoregressive_decode batched CPU KV-only repair plan base=%lld, status=%s (%d)]",
                     repairFailureDetail.c_str(), (long long)predictorBase,
                     graph::dsp::dspStatusName(repairStatus), static_cast<int>(repairStatus));
        REQUIRE_TRUE(config->mtpRepairBatchKeyOutputIdx >= 0
                         && config->mtpRepairBatchKeyOutputIdx < config->mtpRepairBatchNumPlanOutputs
                         && config->mtpRepairBatchValueOutputIdx >= 0
                         && config->mtpRepairBatchValueOutputIdx < config->mtpRepairBatchNumPlanOutputs,
                     0, "autoregressive_decode: batched CPU repair output indices are invalid");
        NDArray* key = mtpRepairBatchPlanOutputs_cpu[config->mtpRepairBatchKeyOutputIdx];
        NDArray* value = mtpRepairBatchPlanOutputs_cpu[config->mtpRepairBatchValueOutputIdx];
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
                     0, "autoregressive_decode: batched CPU repair outputs/caches violate BSHD capacity contract");
        std::vector<LongType> prefix{0, 1, 0, activeRows, 0, key->sizeAt(2), 0, key->sizeAt(3)};
        NDArray* keyPrefix = (*key)(prefix, true);
        NDArray* valuePrefix = (*value)(prefix, true);
        ops::helpers::kvInPlaceWriteBSHD(config->mtpKvBuffers[0], keyPrefix, &predictorBase, context);
        ops::helpers::kvInPlaceWriteBSHD(config->mtpKvBuffers[1], valuePrefix, &predictorBase, context);
        delete keyPrefix;
        delete valuePrefix;
        if (mtpQsaKeyCache_cpu != nullptr && config->mtpRepairBatchQsaKRawOutputIdx >= 0
                && config->mtpRepairBatchQsaKRawOutputIdx < config->mtpRepairBatchNumPlanOutputs) {
            scatterMtpQsaKRawCpu(
                mtpRepairBatchPlanOutputs_cpu[config->mtpRepairBatchQsaKRawOutputIdx],
                predictorBase, activeRows);
        }
        p0.predictorRepairForwards++;
    };
#endif

    // Draft model: one scalar forward of the draft decoder consuming the committed or drafted token `tokenId` at
    // TARGET position `position`; returns the draft's logits for the token that follows. The plan writes the KV row
    // of `position` in-graph (cache_position). Every position / mask input is set from scratch, so rows that an
    // earlier rejected window left behind can never stay visible to a later forward.
    auto executeDraftCpu = [&](LongType tokenId, LongType position) -> NDArray* {
        REQUIRE_TRUE(draftPlan_cpu != nullptr, 0,
                     "autoregressive_decode: attempted draft-model execution while the draft model is disabled");
        REQUIRE_TRUE(position >= 0 && position < draftCapacity_cpu, 0,
                     "autoregressive_decode: draft-model position %lld is outside its cache/mask capacity %lld",
                     (long long)position, (long long)draftCapacity_cpu);
        std::vector<NDArray*> hostWrites;
        if (draftCausalMask_cpu != nullptr) hostWrites.push_back(draftCausalMask_cpu);
        if (draftAttentionMask_cpu != nullptr) hostWrites.push_back(draftAttentionMask_cpu);
        if (draftAttnMaskReformat_cpu != nullptr) hostWrites.push_back(draftAttnMaskReformat_cpu);
        NDArray::preparePrimaryUse(hostWrites, {}, true);
        draftInputIds_cpu->p(0, tokenId);
        if (draftPosIds_cpu != nullptr) draftPosIds_cpu->p(0, position);
        if (draftPositionOffset_cpu != nullptr) draftPositionOffset_cpu->p(0, position);
        if (draftCachePosition_cpu != nullptr) draftCachePosition_cpu->p(0, position);
        if (draftCausalMask_cpu != nullptr) {
            BUILD_SINGLE_SELECTOR(draftCausalMask_cpu->dataType(), setCausalPrefixCpu,
                                  (draftCausalMask_cpu->buffer(), position + 1, draftCausalMask_cpu->sizeAt(-1)),
                                  SD_FLOAT_TYPES);
        }
        if (draftAttnMaskReformat_cpu != nullptr) {
            BUILD_SINGLE_SELECTOR(draftAttnMaskReformat_cpu->dataType(), setCausalPrefixCpu,
                                  (draftAttnMaskReformat_cpu->buffer(), position + 1,
                                   draftAttnMaskReformat_cpu->sizeAt(-1)),
                                  SD_FLOAT_TYPES);
        }
        if (draftAttentionMask_cpu != nullptr) {
            BUILD_SINGLE_SELECTOR(draftAttentionMask_cpu->dataType(), setAttentionPrefixCpu,
                                  (draftAttentionMask_cpu->buffer(), position + 1, draftAttentionMask_cpu->sizeAt(-1)),
                                  SD_COMMON_TYPES);
        }
        NDArray::registerPrimaryUse(hostWrites, {});

        const auto draftSettledBefore = decode::SettledSteps::before(draftPlan_cpu);
        draftPlan_cpu->bindRandomGenerator(planRandomGenerator);
#if defined(SD_VULKAN)
        Status draftStatus = draftPlan_cpu->executeSteadyState(draftExtInputsVec_cpu.data(), config->draftNumPlanExternalInputs,
                                                               draftPlanOutputsVec_cpu.data(), config->draftNumPlanOutputs,
                                                               nullptr);
#else
        Status draftStatus = draftPlan_cpu->execute(draftExtInputsVec_cpu.data(), config->draftNumPlanExternalInputs,
                                                    draftPlanOutputsVec_cpu.data(), config->draftNumPlanOutputs,
                                                    nullptr);
#endif
        settledSteps.after(draftPlan_cpu, draftSettledBefore);
        std::string draftFailureDetail;
        if (draftStatus != Status::OK) draftFailureDetail = nestedPlanFailureDetail();
        REQUIRE_TRUE(draftStatus == Status::OK, 0,
                     "%s [autoregressive_decode nested draft-model CPU plan position=%lld, status=%s (%d)]",
                     draftFailureDetail.c_str(), (long long)position,
                     graph::dsp::dspStatusName(draftStatus), static_cast<int>(draftStatus));
        NDArray* draftLogits = draftPlanOutputsVec_cpu[config->draftLogitsOutputIdx];
        REQUIRE_TRUE(draftLogits != nullptr && draftLogits->rankOf() >= 2 && draftLogits->rankOf() <= 3, 0,
                     "autoregressive_decode: the draft-model logits output is unavailable or not rank 2-3");
        return draftLogits;
    };

    auto setMtpTargetCarryCpu = [&](NDArray* targetHiddenRows, int row) {
        REQUIRE_TRUE(targetHiddenRows != nullptr && targetHiddenRows->rankOf() == 3, 0,
                     "autoregressive_decode: target hidden output must be rank 3 for MTP carry");
        REQUIRE_TRUE(row >= 0 && row < targetHiddenRows->sizeAt(1), 0,
                     "autoregressive_decode: MTP carry row %d outside target hidden sequence %lld",
                     row, (long long)targetHiddenRows->sizeAt(1));
        const LongType rowElems = targetHiddenRows->sizeAt(2);
#if defined(SD_VULKAN) && defined(HAVE_VULKAN) && HAVE_VULKAN
        if (config->mtpTargetHidden->dataType() == targetHiddenRows->dataType() &&
            config->mtpTargetHidden->lengthOf() == rowElems &&
            config->mtpTargetHidden->ordering() == 'c' &&
            targetHiddenRows->ordering() == 'c' &&
            shape::strideDescendingCAscendingF(config->mtpTargetHidden->shapeInfo()) &&
            shape::strideDescendingCAscendingF(targetHiddenRows->shapeInfo())) {
            const size_t rowBytes = static_cast<size_t>(rowElems) *
                                    static_cast<size_t>(targetHiddenRows->sizeOfT());
            config->mtpTargetHidden->dataBuffer()->copyBufferFrom(
                *targetHiddenRows->dataBuffer(), rowBytes,
                config->mtpTargetHidden->offset(),
                targetHiddenRows->offset() + static_cast<LongType>(row) * rowElems);
            return;
        }
#else
        if (config->mtpTargetHidden->dataType() == targetHiddenRows->dataType() &&
            config->mtpTargetHidden->lengthOf() == rowElems &&
            config->mtpTargetHidden->ordering() == 'c' &&
            targetHiddenRows->ordering() == 'c' &&
            shape::strideDescendingCAscendingF(config->mtpTargetHidden->shapeInfo()) &&
            shape::strideDescendingCAscendingF(targetHiddenRows->shapeInfo())) {
            const size_t rowBytes = static_cast<size_t>(rowElems) *
                                    static_cast<size_t>(targetHiddenRows->sizeOfT());
            std::memcpy(config->mtpTargetHidden->buffer(),
                        static_cast<const uint8_t*>(targetHiddenRows->buffer()) + static_cast<size_t>(row) * rowBytes,
                        rowBytes);
            return;
        }
#endif
        std::vector<LongType> hiddenSlice{
            0, 1, static_cast<LongType>(row), static_cast<LongType>(row + 1),
            0, targetHiddenRows->sizeAt(2)};
        NDArray* hiddenRow = (*targetHiddenRows)(hiddenSlice, true);
        config->mtpTargetHidden->assign(hiddenRow);
        delete hiddenRow;
    };

    LongType totalSpeculativeProposed = 0;
    LongType totalSpeculativeAccepted = 0;
    LongType speculativeStepCount = 0;

    // Adaptive MTP chain-depth cap (mirrors the CUDA helper): recursive drafts
    // feed the predictor its own output hidden — out-of-distribution for heads
    // trained only on trunk hidden. Positions whose evaluations never accept
    // cost a full predictor execution per step for nothing; cap past them.
    int mtpChainCap_cpu = specK_cpu;
    int mtpPosEvaluated_cpu[33] = {};
    int mtpPosAccepted_cpu[33] = {};
    constexpr int MTP_CHAIN_CAP_MIN_EVALS_CPU = 12;

    // Resolved ONCE for the whole decode call, not per step: a seed <= 0 asks
    // for a nondeterministic stream (resolveTokenSampleSeed falls back to
    // RandomGenerator's wall-clock root state). Resolving it fresh every step
    // would anchor every step's draws at a different random root instead of
    // one reproducible root advanced by tokenSampleStepSeed per step. A
    // positive seed passes through resolveTokenSampleSeed unchanged, so this
    // is safe even though tokenSamplePolicy (and everything it calls) also
    // unconditionally re-resolves its own seed argument -- resolution is
    // idempotent by contract (token_sample_semantics.h).
    const LongType resolvedDecodeBaseSeed =
        resolveTokenSampleSeed(config != nullptr ? config->sampleConfig.seed : 0);

    // Device-resident per-decode sampler (decode_token_step.h): staged once,
    // then each scalar step is a param-word update + replay + 16-byte result
    // readback. nullptr on backends whose logits are host memory (CPU), which
    // keep tokenSamplePolicy + readSampledTokenId below.
    // The plan's artifact policy governs every sampler path of this decode:
    // the device-resident session sampler and the per-step tokenSamplePolicy.
    const graph::GraphCompilationPolicy samplerCompilationPolicy{
        plan->isRuntimeCompilationAllowed(), plan->getRuntimeArtifactDirectory(), {}};
    std::unique_ptr<DecodeTokenSampler> decodeSampler =
        createDecodeTokenSampler(context, samplerCompilationPolicy);

    // One device submission per step (decode_token_step.h): the plan replays,
    // sampler stages, token write and next-embedding gather are enqueued
    // without host waits; the token readback is the step's single wait. Work
    // enqueued after a readback joins the next step's submission. Declared
    // after decodeSampler so it closes (flushing the tail) before the sampler
    // is destroyed.
    DecodeSubmissionScope decodeSubmissionScope(context);

    // ADR 0106 SPEC_STATE_SELECT scratch, reserved once and reused every step: the
    // checkpoint-row admission decision (decode::admitPrefixSelect) is identical on
    // every backend, so CPU shares it with CUDA and differs only in cpuBufferOf, which
    // resolves each admitted array's HOST buffer instead of a device buffer.
    std::vector<NDArray*> selectPrefixSrc_cpu;
    std::vector<NDArray*> selectStateDst_cpu;
    bool selectStateCommittedThisStep_cpu = false;
    bool selectAdmittedPreVerify_cpu = false;
#if defined(SD_VULKAN) && defined(HAVE_VULKAN) && HAVE_VULKAN
    auto cpuBufferOf = [](NDArray* a) { return a->specialBuffer(); };
#else
    auto cpuBufferOf = [](NDArray* a) { return a->buffer(); };
#endif

    // Plan outputs this loop reads back (mirrors CUDA's planOutputsRead mask).
    // Skipping delivery of unread outputs (e.g. present-KV views when the graph
    // scatters its own KV cache) avoids unnecessary view-detachment copies on
    // every Vulkan steady-state replay.
    std::vector<bool> planOutputsRead(numPlanOutputs, false);
    auto markPlanOutputRead = [&](int idx) {
        if (idx >= 0 && idx < numPlanOutputs) planOutputsRead[idx] = true;
    };
    markPlanOutputRead(config->logitsOutputIdx);
    markPlanOutputRead(config->targetHiddenOutputIdx);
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

    // ── Sampled speculative verification (ADR 0106 amendment) ─────────────────
    // A SAMPLE-strategy decode (temperature / top-k / top-p under AUTO or SAMPLE) verifies a window with the
    // speculative-sampling rule of helpers::treeSpeculativeSampling instead of argmax equality: draft d_r is
    // accepted with probability min(1, p_target(d_r) / p_draft(d_r)), the first rejection draws the emitted
    // token from the normalized residual max(0, p_target - p_draft), and a fully accepted window draws its bonus
    // token from the last row. p_target is the distribution tokenSamplePolicy samples from at that position
    // (same penalties, filters, temperature, top-k, top-p and Philox stream), so the emitted tokens are
    // distributed exactly as non-speculative sampling, whatever the drafter. N-gram drafts are point masses
    // (p_draft = 1); the bundled MTP predictor and the draft model draw each draft from their own
    // temperature / top-k / top-p distribution. A SPECULATIVE-strategy config (SamplingConfig.speculative(),
    // greedy) or temperature <= 0 resolves to GREEDY and keeps argmax verification, bit-identical to greedy decode.
    const TokenSampleConfig sampledProbe_cpu = decode::scalarSampleConfig(
        config, resolvedDecodeBaseSeed, 0, temperature, topK, topP, repPenalty, stopTokenIds);
    const bool sampledSpec_cpu = useSpeculative_cpu
        && tokenSampleScalarStrategy(sampledProbe_cpu) == TOKEN_SAMPLE_SAMPLE;
    REQUIRE_TRUE(!sampledSpec_cpu || sampledProbe_cpu.xtcProbability <= 0.0, 0,
                 "autoregressive_decode: sampled speculative decoding cannot apply XTC (xtcProbability=%f): XTC "
                 "is a randomized exclusion, not a distribution a window can be verified against. Disable XTC "
                 "or speculation.", sampledProbe_cpu.xtcProbability);
    SampledSpeculation sampledSpeculation_cpu;
    const bool stochasticDrafts_cpu = useMtp_cpu || useDraft_cpu;
    // Penalty history: every output id plus one window of drafts.
    const LongType sampledHistoryCapacity_cpu = generatedTokenIds->lengthOf() + specK_cpu + 1;
    // One stochastic draft: draws the token from the drafter's processed distribution (temperature / top-k /
    // top-p of the sampler), records that distribution for the verifier and stores the token in draftIds[slot].
    // Every backend implements the sampled path (helpers/{cpu,cuda}/speculative_decoding.cpp,
    // helpers/vulkan/speculative_decoding.cpp), so no backend stub is needed here.
    auto sampledDraw_cpu = [&](NDArray* draftLogits, int slot, int step) -> LongType {
        const TokenSampleConfig stepConfig = decode::scalarSampleConfig(
            config, resolvedDecodeBaseSeed, step, temperature, topK, topP, repPenalty, stopTokenIds);
        const LongType draftVocab = draftLogits->sizeAt(draftLogits->rankOf() - 1);
        sampledSpeculationEnsure(sampledSpeculation_cpu, draftVocab, specK_cpu, stochasticDrafts_cpu,
                                 sampledHistoryCapacity_cpu, context);
        NDArray* slotView = (*sampledSpeculation_cpu.draftIds)(
            {static_cast<LongType>(slot), static_cast<LongType>(slot + 1)}, true);
        enqueueSampledDraft(sampledSpeculation_cpu, draftLogits, slot, stepConfig, stepConfig.seed, slotView, context);
        delete slotView;
        const LongType token = sampledSpeculation_cpu.draftIds->e<LongType>(static_cast<LongType>(slot));
        REQUIRE_TRUE(token >= 0 && token < draftVocab, 0,
                     "autoregressive_decode: the sampled draft token %lld is outside [0,%lld) at step %d",
                     (long long)token, (long long)draftVocab, step);
        return token;
    };
    // The sampled verification of one window: after it, outTokens holds the accepted drafts followed by the
    // residual / bonus token at index numAccepted (treeSpeculativeSampling).
    auto sampledVerify_cpu = [&](NDArray* windowLogits, int proposed, int step, const LongType* drafts) {
        const LongType targetVocab = windowLogits->sizeAt(windowLogits->rankOf() - 1);
        sampledSpeculationEnsure(sampledSpeculation_cpu, targetVocab, specK_cpu, stochasticDrafts_cpu,
                                 sampledHistoryCapacity_cpu, context);
        TokenSampleConfig windowConfig = decode::scalarSampleConfig(
            config, resolvedDecodeBaseSeed, step, temperature, topK, topP, repPenalty, stopTokenIds);
        // The rows of this window sit after every token generated so far (a window step commits several).
        windowConfig.generatedTokenOffset = config->sampleConfig.generatedTokenOffset + tokensGenerated;
        for (int i = 0; i < specK_cpu; i++) {
            sampledSpeculation_cpu.draftIds->p(static_cast<LongType>(i),
                                               i < proposed ? drafts[i] : static_cast<LongType>(-1));
        }
        // Nothing generated yet: the penalty history is the token the decode starts from, not the whole window row.
        NDArray* headToken = tokensGenerated == 0 ? (*inputIds)({0, 1, 0, 1}, true) : nullptr;
        enqueueSampledVerification(sampledSpeculation_cpu, windowLogits, proposed, generatedTokenIds,
                                   tokensGenerated, headToken != nullptr ? headToken : inputIds, windowConfig,
                                   windowConfig.seed, context);
        delete headToken;
    };

    // ── Draft-model drafter state ─────────────────────────────────────────────
    // Rows [0, draftKvEnd) of the draft KV caches hold the K/V of the committed tokens at the same positions;
    // the draft's prefill left [0, prefillSeqLen) valid, and every call leaves [0, currentPosition) valid.
    const LongType draftFirstPosition_cpu = currentPosition;
    const LongType draftFirstToken_cpu = inputIds->e<LongType>(0);
    LongType draftKvEnd_cpu = currentPosition;
    LongType draftVocab_cpu = 0;
    // The committed token at `position` in [draftFirstPosition, currentPosition]: the token the decode started
    // from, then the generated ids (generated[i] sits at position draftFirstPosition + 1 + i).
    auto committedTokenAt_cpu = [&](LongType position) -> LongType {
        REQUIRE_TRUE(position >= draftFirstPosition_cpu && position - draftFirstPosition_cpu <= tokensGenerated, 0,
                     "autoregressive_decode: draft-model catch-up asked for position %lld outside the committed "
                     "range [%lld, %lld]",
                     (long long)position, (long long)draftFirstPosition_cpu,
                     (long long)(draftFirstPosition_cpu + tokensGenerated));
        return position == draftFirstPosition_cpu
                   ? draftFirstToken_cpu
                   : generatedTokenIds->e<LongType>(position - draftFirstPosition_cpu - 1);
    };

    const int callStopTokens = decode::effectiveStopTokens(config, maxNewTokens);
    std::vector<NDArray*> hostMaskWrites;
    hostMaskWrites.reserve(3);
    LongType lastActualSeqLenWritten = -1;
    decode::runDecodeLoop(config, maxNewTokens, tokensGenerated, [&](const decode::Step& loopStep) {
        const int step = loopStep.index;
        // A commit belongs to one step; the next step's admission decides fresh.
        selectStateCommittedThisStep_cpu = false;
        selectAdmittedPreVerify_cpu = false;

        // ── Step 1: Update plan external inputs for this decode step ──
        if (config->embeddingsExtIdx >= 0 && config->embeddingsExtIdx < numExtInputs) {
            extInputs[config->embeddingsExtIdx] = decodeEmbedding;
        }

        // ── ADR 0106 Phase 2: build proposals for this step (CPU) ───────────
        int proposedCount_cpu = 0;
        int order3Hits_cpu = 0;
        int order2Hits_cpu = 0;
        LongType draftIds_cpu[33] = {};

        int maxPropose_cpu = decode::proposalLimit(
            specK_cpu, maxNewTokens, tokensGenerated, maxKvLen, currentPosition);
        if (useMtp_cpu && maxPropose_cpu > mtpChainCap_cpu) maxPropose_cpu = mtpChainCap_cpu;

        if (useNgram_cpu && specCurrentToken_cpu >= 0) {
            proposedCount_cpu = decode::proposeNgramTokens(
                maxPropose_cpu, specPreviousToken_cpu, specCurrentToken_cpu,
                ngramTable_cpu, trigramTable_cpu, draftIds_cpu, order3Hits_cpu, order2Hits_cpu);
            DSP_DIAG(KV_CACHE,
                     "NGRAM_PROPOSE step=%d previous=%lld current=%lld proposed=%d order3=%d order2=%d",
                     step, (long long)specPreviousToken_cpu, (long long)specCurrentToken_cpu,
                     proposedCount_cpu, order3Hits_cpu, order2Hits_cpu);
        } else if (useMtp_cpu) {
            LongType mtpToken = inputIds->e<LongType>(0);
            if (maxPropose_cpu == 0) {
                // Keep the predictor cache aligned even when only one target token
                // fits in the remaining output/KV envelope.
#if !defined(SD_VULKAN)
                if (mtpRepairReady_cpu) {
                    executeMtpRepairCpu(mtpToken, currentPosition, /*isMaintenance=*/true);
                } else {
                    p0MaintenanceActive = true;
                    (void)executeMtpCpu(mtpToken, currentPosition, /*computeDraft=*/false);
                    p0MaintenanceActive = false;
                }
#else
                p0MaintenanceActive = true;
                (void)executeMtpCpu(mtpToken, currentPosition, /*computeDraft=*/false);
                p0MaintenanceActive = false;
#endif
            } else {
                for (int p = 0; p < maxPropose_cpu; p++) {
                    LongType draft = executeMtpCpu(mtpToken, currentPosition + p,
                                                   /*computeDraft=*/!sampledSpec_cpu);
                    // Sampled decode: the draft is DRAWN from the predictor's processed distribution (which the
                    // verifier divides by), not its argmax.
                    if (sampledSpec_cpu) draft = sampledDraw_cpu(lastMtpLogits_cpu, p, step);
                    draftIds_cpu[p] = draft;
                    proposedCount_cpu++;
                    mtpToken = draft;
                }
            }
            DSP_DIAG(KV_CACHE,
                     "MTP_PROPOSE step=%d basePos=%lld proposed=%d draft=[%lld,%lld,%lld,%lld]",
                     step, (long long)currentPosition, proposedCount_cpu,
                     (long long)draftIds_cpu[0], (long long)draftIds_cpu[1],
                     (long long)draftIds_cpu[2], (long long)draftIds_cpu[3]);
        } else if (useDraft_cpu) {
            // Draft model. Rows of committed tokens the draft has not consumed yet (the last accepted draft of a
            // fully accepted window, the tokens of proposal-free steps) are forwarded here from the committed
            // sequence; rows a rejected window wrote past the committed prefix are simply overwritten by the
            // forwards below, and every forward rewrites its whole mask, so a stale row is never attended.
            draftKvEnd_cpu = std::min(draftKvEnd_cpu, currentPosition);
            if (maxPropose_cpu > 0) {
                while (draftKvEnd_cpu < currentPosition) {
                    (void)executeDraftCpu(committedTokenAt_cpu(draftKvEnd_cpu), draftKvEnd_cpu);
                    draftKvEnd_cpu++;
                }
                LongType draftToken = inputIds->e<LongType>(0);
                for (int p = 0; p < maxPropose_cpu; p++) {
                    NDArray* draftLogits = executeDraftCpu(draftToken, currentPosition + p);
                    draftVocab_cpu = draftLogits->sizeAt(draftLogits->rankOf() - 1);
                    LongType draft;
                    if (sampledSpec_cpu) {
                        draft = sampledDraw_cpu(draftLogits, p, step);
                    } else {
                        // The draft's greedy pick under the verification scan's
                        // own contract: device-resident draft logits are
                        // argmaxed ON the device, never made host-readable row
                        // by row (decode_verification_scan.h).
                        verificationRowScan(draftLogits, 1, &draft, nullptr, context);
                    }
                    draftIds_cpu[p] = draft;
                    proposedCount_cpu++;
                    draftToken = draft;
                }
                // The chain wrote rows [currentPosition, currentPosition + proposed): the head token and drafts
                // 0 .. proposed-2. Which of them stay valid is decided by the commit (min with currentPosition).
                draftKvEnd_cpu = currentPosition + proposedCount_cpu;
            }
            DSP_DIAG(KV_CACHE,
                     "DRAFT_PROPOSE step=%d basePos=%lld proposed=%d draftKvEnd=%lld draft=[%lld,%lld,%lld,%lld]",
                     step, (long long)currentPosition, proposedCount_cpu, (long long)draftKvEnd_cpu,
                     (long long)draftIds_cpu[0], (long long)draftIds_cpu[1],
                     (long long)draftIds_cpu[2], (long long)draftIds_cpu[3]);
        }

        if (proposedCount_cpu > 0) {
            config->activeWindow = 1 + proposedCount_cpu;
        }

        if (useSpeculative_cpu && proposedCount_cpu > 0 && config->planOwnsKvScatter
                && inputIds->lengthOf() >= proposedCount_cpu + 1) {
            for (int p = 0; p < proposedCount_cpu; p++) {
                inputIds->p(0LL, static_cast<LongType>(p + 1), draftIds_cpu[p]);
            }
        }

        // ── ADR 0106 Phase 1: window mask and position grid update ──────────
        // When W>1, fill the fixed [1,1,W_max,past+W_max] mask and [1,W_max] posGrid
        // in-place, then wire them into the plan's ext inputs in place of the 1-wide
        // tensors. When W=1 the existing path runs unmodified.
        if (useWindowSubstrate) {
            NDArray* wMask = config->windowGridMask;
            NDArray* wPos  = config->windowPositionGrid;
            LongType wMax  = config->windowMax;
            LongType aW    = config->activeWindow;
            if (wMask != nullptr) {
                // wMask shape: [1,1,wMax,past+wMax] — treat as flat rows of length (past+wMax)
                LongType rowLen = wMask->sizeAt(3);  // past_len + wMax

                const float maskFillVal = WINDOW_MASK_FILL;
                const bool fastMaskFill =
                    wMask->ordering() == 'c' &&
                    shape::strideDescendingCAscendingF(wMask->shapeInfo()) &&
                    wMask->offset() == 0 && wMask->buffer() != nullptr &&
                    wMask->lengthOf() >= wMax * rowLen &&
                    DataTypeUtils::isR(wMask->dataType());
                if (fastMaskFill) {
                    NDArray::preparePrimaryUse({wMask}, {}, true);
                    BUILD_SINGLE_SELECTOR(wMask->dataType(), fillWindowGridMaskHost,
                                          (wMask->buffer(), wMax, rowLen, currentPosition, maskFillVal),
                                          SD_FLOAT_TYPES);
                    NDArray::registerPrimaryUse({wMask}, {});
                } else {
                    float fillCopy = maskFillVal;
                    wMask->assign(fillCopy);
                    float zeroVal = 0.0f;
                    for (LongType w = 0; w < wMax; w++) {
                        LongType causalEnd = std::min(rowLen, currentPosition + w + 1);
                        for (LongType k = 0; k < causalEnd; k++) {
                            wMask->p(0LL, 0LL, w, k, zeroVal);
                        }
                    }
                }
            }

            // Fill window position grid when the target graph has an explicit position_ids input.
            if (wPos != nullptr) {
                const bool fastPosFill =
                    wPos->ordering() == 'c' &&
                    shape::strideDescendingCAscendingF(wPos->shapeInfo()) &&
                    wPos->offset() == 0 && wPos->buffer() != nullptr &&
                    wPos->lengthOf() >= wMax &&
                    DataTypeUtils::isZ(wPos->dataType());
                if (fastPosFill) {
                    NDArray::preparePrimaryUse({wPos}, {}, true);
                    BUILD_SINGLE_SELECTOR(wPos->dataType(), fillWindowPosGridHost,
                                          (wPos->buffer(), wMax, aW, currentPosition),
                                          SD_INDEXING_TYPES);
                    NDArray::registerPrimaryUse({wPos}, {});
                } else {
                    for (LongType w = 0; w < wMax; w++) {
                        LongType pos = (w < aW) ? (currentPosition + w) : currentPosition;
                        wPos->p(0LL, w, pos);
                    }
                }
            }

            // Wire window tensors into ext inputs (replacing 1-wide mask/posIds)
            if (wMask != nullptr && config->maskExtIdx >= 0 && config->maskExtIdx < numExtInputs) {
                extInputs[config->maskExtIdx] = wMask;
            }
            if (wPos != nullptr && config->posIdsExtIdx >= 0 && config->posIdsExtIdx < numExtInputs) {
                extInputs[config->posIdsExtIdx] = wPos;
            }
        } else {
            if (config->maskExtIdx >= 0 && config->maskExtIdx < numExtInputs) {
                extInputs[config->maskExtIdx] = attentionMask;
            }
            if (config->posIdsExtIdx >= 0 && config->posIdsExtIdx < numExtInputs) {
                extInputs[config->posIdsExtIdx] = positionIds;
            }
        }

        if (config->inputIdsExtIdx >= 0 && config->inputIdsExtIdx < numExtInputs) {
            extInputs[config->inputIdsExtIdx] = inputIds;
        }

        if (causalMask != nullptr && config->causalMaskExtIdx >= 0 && config->causalMaskExtIdx < numExtInputs) {
            extInputs[config->causalMaskExtIdx] = causalMask;
        }

        if (config->kvInputExtIndices != nullptr && staticKvBuffers != nullptr) {
            for (int kv = 0; kv < 2 * numKvPairs; kv++) {
                int kvIdx = config->kvInputExtIndices[kv];
                if (kvIdx >= 0 && kvIdx < numExtInputs) {
                    extInputs[kvIdx] = staticKvBuffers[kv];
                }
            }
        }


        if (config->actualSequenceLengthExtIdx >= 0
                && config->actualSequenceLengthExtIdx < numExtInputs) {
            NDArray* actualSeqLen = extInputs[config->actualSequenceLengthExtIdx];
            if (actualSeqLen != nullptr) {
                const LongType desiredWindow = static_cast<LongType>(config->activeWindow);
                if (useSpeculative_cpu || desiredWindow != lastActualSeqLenWritten) {
                    actualSeqLen->p(0, desiredWindow);
                    lastActualSeqLenWritten = desiredWindow;
                }
            }
        }

        // ── Step 1b: Pre-unmask the CURRENT position in causal mask ──
        // GGUF only (planOwnsKvScatter == true): the attention op writes KV at
        // cache_position = currentPosition in-place, then attends to the full buffer
        // including that position. Pre-unmasking is required for correct self-attention.
        //
        // ONNX/external-scatter path (planOwnsKvScatter == false): KV scatter happens
        // AFTER execution. Position currentPosition is empty during plan execution —
        // pre-unmasking it here exposes an empty-KV slot that the Java reference does
        // not expose, causing logit divergence at the step where currentPosition first
        // exceeds all positions already unmasked by the Java warmup.
        if (config->planOwnsKvScatter) {
            // Host writes through buffer(): bracket them with the primary-use
            // contract so device backends see the host copy as authoritative
            // and upload it (stream-ordered, no wait) at the plan's input prepare.
            hostMaskWrites.clear();
            if (causalMask != nullptr && currentPosition >= 0 && currentPosition < causalMaskLen)
                hostMaskWrites.push_back(causalMask);
            if (attnMaskReformat != nullptr && currentPosition >= 0 && currentPosition < attnMaskReformatLen)
                hostMaskWrites.push_back(attnMaskReformat);
            if (!attnMaskAliasesCausal && currentPosition >= 0 && currentPosition < maxKvLen)
                hostMaskWrites.push_back(attentionMask);
            NDArray::preparePrimaryUse(hostMaskWrites, {}, true);
            if (causalMask != nullptr && currentPosition >= 0 && currentPosition < causalMaskLen) {
                if (causalMask->rankOf() == 4 && causalMask->sizeAt(2) > 1) {
                    // W-wide window mask: the per-row causal band moves with
                    // currentPosition every step — a single-column unmask only
                    // ever advances row 0 (flat index < maxKvLen). Refill all rows.
                    BUILD_SINGLE_SELECTOR(causalMask->dataType(), refillWindowCausalMaskCpu,
                                          (causalMask->buffer(), causalMask->sizeAt(2),
                                           causalMask->sizeAt(3), currentPosition),
                                          SD_FLOAT_TYPES);
                } else {
                    BUILD_SINGLE_SELECTOR(causalMask->dataType(), updateCausalMaskCpu,
                                          (causalMask->buffer(), currentPosition, causalMaskLen),
                                          SD_FLOAT_TYPES);
                }
            }
            if (attnMaskReformat != nullptr && currentPosition >= 0 && currentPosition < attnMaskReformatLen) {
                BUILD_SINGLE_SELECTOR(attnMaskReformat->dataType(), updateCausalMaskCpu,
                                      (attnMaskReformat->buffer(), currentPosition, attnMaskReformatLen),
                                      SD_FLOAT_TYPES);
            }
            if (!attnMaskAliasesCausal && currentPosition >= 0 && currentPosition < maxKvLen) {
                BUILD_SINGLE_SELECTOR(attentionMask->dataType(), updateAttentionMaskCpu,
                                      (attentionMask->buffer(), currentPosition, maxKvLen),
                                      SD_COMMON_TYPES);
            }
            NDArray::registerPrimaryUse(hostMaskWrites, {});
        }

        // ── Step 2: Execute plan ──
        // On CPU, use execute() instead of executeSteadyState() (which is CUDA-only).

        if (useSpeculative_cpu && proposedCount_cpu > 0) {
            // Probe SELECT admission before the verify pass runs (report=false: this
            // is a silent pre-check, not a commit attempt). When admitted, the commit
            // below will select a checkpoint and never rerun, so the rerun-only deep
            // snapshot this block otherwise takes is skipped - it would never be
            // consumed. Gated on proposedCount_cpu > 0: with no proposals neither a
            // rerun nor a SELECT commit fires (the state commit happens inline), so no
            // snapshot is consumed either way and the ext inputs already hold the
            // authoritative committed state.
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
            selectAdmittedPreVerify_cpu = config->mtpPrefixSelectMode == 2
                && decode::admitPrefixSelect(config, extInputs, numExtInputs, planOutputs,
                       numPlanOutputs, 1 + proposedCount_cpu, selectPrefixSrc_cpu,
                       selectStateDst_cpu, false, cpuBufferOf);
            if (!selectAdmittedPreVerify_cpu) {
                // DEEP pre-verification snapshot: copy the recurrent state ext inputs
                // into dedicated owned arrays so a rerun can advance consumed rows from
                // the pre-step state instead of the post-verification state this step's
                // verify pass leaves in place. Called BEFORE the verification plan
                // execution - the snapshot is genuinely pre-verify.
                capturePreVerificationState_cpu();
            }
        }
        if (proposedCount_cpu > 0) p0.targetVerificationForwards++;
        const bool diagTiming = DSP_DIAG_ENABLED(TIMING);
        const auto tStepBegin = diagTiming ? decode::Clock::now() : decode::Clock::time_point{};
        const auto targetSettledBefore = decode::SettledSteps::before(plan);
        plan->bindRandomGenerator(planRandomGenerator);
        // Scalar steady-state step (CPU & Vulkan): executeSteadyState() applies each GDN op once,
        // so commit directly into stateIn (skipping both stateOut writes and the 18 MB copy).
        // On Vulkan, recurrentCommitGuard only syncs on 0<->1 transitions (once per loop, 0 per step).
        const bool inPlaceRecurrentCommit = config->recurrentCommitFlag != nullptr
            && !(useSpeculative_cpu && proposedCount_cpu > 0)
            && plan->steadyStateFastPathReady();
        recurrentCommitGuard.set(inPlaceRecurrentCommit ? 1 : 0);
        // Coalesce scalar non-speculative step staging, recorded forward pass,
        // recurrent feedback D2D copies, and GPU sampler into a single Vulkan
        // queue submission (flushed automatically by the sampler's 16-byte D2H
        // token readback or at scalarStepBatch.finish() right after sampling).
        ScopedVulkanDeferredFeedbackBatch scalarStepBatch(
            !(useSpeculative_cpu && proposedCount_cpu > 0));
        if (pleWindowMode_cpu) {
            fillCpuPleWindow(useSpeculative_cpu && proposedCount_cpu > 0 ? (1 + proposedCount_cpu) : 1);
        }
        Status planStatus = plan->executeSteadyState(
            extInputs, numExtInputs,
            planOutputs, numPlanOutputs,
            nullptr, &planOutputsRead);
#if !defined(SD_VULKAN)
        if (inPlaceRecurrentCommit) {
            recurrentCommitGuard.set(0);
        }
#endif
        const auto tAfterPlan = diagTiming ? decode::Clock::now() : decode::Clock::time_point{};
        settledSteps.after(plan, targetSettledBefore);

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

        // tokenSamplePolicy / tokenSample / tokenSampleWithPenalties dispatch to
        // Vulkan's own device-side sampler catalog ops (sampling_penalties,
        // typical_p_filter, xtc_filter, token_sample --
        // helpers/vulkan/token_sample.cpp) when logitsForSample is a
        // Vulkan-backed array, so only readSampledTokenId's one 8-byte
        // device-to-host copy below reads the result host-side -- no full
        // [batch, vocabSize] logits row sync runs on this path.

        // Validate logits output buffer is not stale/closed.
        {
            NDArray* logitsArr = planOutputs[config->logitsOutputIdx];
            auto* logitsDb = logitsArr->dataBuffer();
            REQUIRE_TRUE(logitsDb != nullptr, 0,
                         "autoregressive_decode: logits DataBuffer is null at step %d. "
                         "Output array exists but has no backing buffer — likely a stale slot.",
                         step);
            REQUIRE_TRUE(!logitsDb->isClosed(), 0,
                         "autoregressive_decode: logits DataBuffer is CLOSED at step %d. "
                         "The plan reused a freed buffer — stale slot reuse bug.",
                         step);
#if !defined(SD_VULKAN)
            // On Vulkan, logits are consumed device-side by the sampler
            // catalog ops above and never need a host mirror allocated; the
            // host-buffer-exists check below does not apply there.
            REQUIRE_TRUE(logitsArr->buffer() != nullptr, 0,
                         "autoregressive_decode: logits host buffer is null at step %d. "
                         "Buffer exists but has no host allocation.",
                         step);
#endif
        }

        // ── ADR 0106 Phase 2: accepted-prefix recurrent-state commit ────────────
        // The verification forward ran with actual_sequence_length = 1 + proposedCount,
        // which advances GDN/conv recurrent state through ALL proposed rows. When any
        // draft is rejected, that state includes rejected tokens — the next step would
        // decode from polluted state (first token divergence lands at the step after
        // the first partial/zero acceptance). Compute acceptance HERE, from the FIRST
        // pass's logits, and on partial acceptance or terminal truncation re-execute
        // with actual_sequence_length = emitted count. The feedback copies below
        // advance through the consumed input prefix only. Emission
        // uses the FIRST pass's argmaxes (captured into specRowArgmax_cpu); the
        // downstream speculative block consumes these instead of recomputing from the
        // re-run's logits (whose rows beyond the accepted prefix are not meaningful).
        int specAccepted_cpu = -1;   // -1 = not a proposing step
        int specConsumed_cpu = 0;
        bool specShouldStop_cpu = false;
        LongType specRowArgmax_cpu[33] = {};
        // IMMUTABLE VERIFICATION WINNERS: captured
        // once per proposing step from the FIRST verification pass, never
        // overwritten by any rerun readout. The rerun disagreement comparison
        // and any recovery path must compare against THIS array, not against
        // specRowArgmax_cpu[0] (which the rerun-refresh block replaces with the
        // rerun winner - comparing against it made the disagreement gate
        // self-compare and skip shortening/matcher repair on real A->B flips).
        // Declared at step scope: the finalize block below reads it outside the
        // capture scope.
        LongType verifyRowArgmax_cpu[33] = {};
        // CPU mirror of the CUDA per-row validity code kArgmaxRowNoCandidate for
        // the FIRST verification pass: true when every logit of the row is
        // masked. Read by the accept loop and the emitted-row gate.
        bool verifyRowNoCandidate_cpu[33] = {};
        // Row-0 authority after the accepted-prefix rerun / shortened
        // re-execution (CUDA rerunRefreshedNoCandidate): set when that pass's
        // row-0 readout was taken, with its own no-candidate flag.
        bool rerunRow0Read_cpu = false;
        bool rerunRow0NoCandidate_cpu = false;
        // Exact pre-provisional-accept matcher checkpoint: the truncated multi-row
        // commit path (RERUN_SHORTEN_REEXEC) restores it
        // before re-accepting the single authoritative token, so the suffix never
        // retains rows from the invalidated verification sequence.
        StopSequenceMatcher::Snapshot matcherPreLoopSnapshot_cpu;
        if (useSpeculative_cpu && proposedCount_cpu > 0
                && planOutputs[config->logitsOutputIdx] != nullptr
                && planOutputs[config->logitsOutputIdx]->rankOf() == 3) {
            NDArray* firstPassLogits = planOutputs[config->logitsOutputIdx];
            LongType fpVocab = firstPassLogits->sizeAt(2);
            int fpRows = 1 + proposedCount_cpu;
            // A drafter must share the target's vocabulary: its ids are fed back into the target window and
            // compared / divided against the target's distribution.
            REQUIRE_TRUE(!useDraft_cpu || draftVocab_cpu == fpVocab, 0,
                         "autoregressive_decode: the draft-model vocabulary (%lld) differs from the target "
                         "vocabulary (%lld) at step %d; a draft model must share the target tokenizer",
                         (long long)draftVocab_cpu, (long long)fpVocab, step);
            REQUIRE_TRUE(fpRows <= 33, 0,
                         "autoregressive_decode: verification window rows %d at step %d exceed the "
                         "row readout arrays (33)",
                         fpRows, step);
            // The verification row scan (decode_verification_scan.h): per-row
            // argmax + validity computed on the logits' own memory --
            // device-resident logits are scanned ON the device through the
            // declarable argmax / reduce_max rows (compact [rows] readbacks
            // only, never a host-readable logits block), host-resident logits
            // are scanned on the host. The sampled path's acceptance reads
            // probabilities, not argmaxes, so its scan carries no argmax half
            // -- the rows loop below skipped it for the same reason.
            LongType verifyRowValidity_cpu[33] = {};
            verificationRowScan(firstPassLogits, fpRows,
                                sampledSpec_cpu ? nullptr : specRowArgmax_cpu,
                                verifyRowValidity_cpu, context);
            // VERIFIER VALIDITY GATE:
            // every ACTIVE verification row whose result feeds an acceptance
            // decision or an emitted token must be NaN-free (kVerifyRowNaN).
            // The CUDA gate runs in the multi-row argmax kernel; the device
            // half reports the same validity codes from the ADR-0182 NaN-first
            // row maxima. Without this gate a fully accepted batch (rerun/
            // recovery guard never runs) could emit a correction/bonus token
            // decided from an all-NaN row (the argmax keeps index 0). Rows
            // beyond the active prefix are not validated.
            {
                bool anyInvalid = false;
                int firstInvalidRow = -1;
                for (int row = 0; row < fpRows && !anyInvalid; row++) {
                    if (verifyRowValidity_cpu[row] == kVerifyRowNaN) {
                        anyInvalid = true;
                        firstInvalidRow = row;
                    }
                }
                REQUIRE_TRUE(!anyInvalid, 0,
                             "autoregressive_decode: SPEC VERIFY VALIDITY GUARD step=%d "
                             "rows=%d proposed=%d - verification logits row %d contains "
                             "NaN; refusing to accept or emit from invalid results "
                             "(cause requires a dedicated trace)",
                             step, fpRows, proposedCount_cpu, firstInvalidRow);
            }
            // NaN-free from here on: classify each active row's candidate set
            // (the kVerifyRowNoCandidate code, CUDA argmaxRowValidity's
            // NoCandidate mirror).
            for (int row = 0; row < fpRows && row < 33; row++) {
                verifyRowNoCandidate_cpu[row] =
                    verifyRowValidity_cpu[row] == kVerifyRowNoCandidate;
            }
            // A NO-CANDIDATE row validates nothing (CUDA mirror): acceptance
            // stops there and the row becomes the correction slot the
            // emitted-row gate rejects if it is committed.
            if (sampledSpec_cpu) {
                // Speculative-sampling verification of the FIRST pass's rows (a later accepted-prefix rerun
                // overwrites the logits). The committed sequence is the accepted drafts followed by the residual /
                // bonus token; specRowArgmax_cpu carries it to the same commit / publication machinery the
                // greedy verification feeds, so a no-candidate row can still never be committed.
                sampledVerify_cpu(firstPassLogits, proposedCount_cpu, step, draftIds_cpu);
                NDArray* verifiedTokens = sampledSpeculation_cpu.outTokens;
                specAccepted_cpu = static_cast<int>(sampledSpeculation_cpu.numAccepted->e<LongType>(0));
                REQUIRE_TRUE(specAccepted_cpu >= 0 && specAccepted_cpu <= proposedCount_cpu, 0,
                             "autoregressive_decode: sampled verification accepted %d of %d drafts at step %d",
                             specAccepted_cpu, proposedCount_cpu, step);
                for (int row = 0; row <= specAccepted_cpu; row++) {
                    specRowArgmax_cpu[row] = verifiedTokens->e<LongType>(static_cast<LongType>(row));
                    REQUIRE_TRUE(specRowArgmax_cpu[row] >= 0 && specRowArgmax_cpu[row] < fpVocab, 0,
                                 "autoregressive_decode: sampled verification produced token %lld at window row %d, "
                                 "outside [0,%lld), at step %d",
                                 (long long)specRowArgmax_cpu[row], row, (long long)fpVocab, step);
                }
            } else {
                specAccepted_cpu = 0;
                while (specAccepted_cpu < proposedCount_cpu &&
                       !verifyRowNoCandidate_cpu[specAccepted_cpu] &&
                       specRowArgmax_cpu[specAccepted_cpu] == draftIds_cpu[specAccepted_cpu]) {
                    specAccepted_cpu++;
                }
            }
            // Pre-rerun row-0 verification argmax, for the NaN-guard diagnostic
            // (the rerun refresh below overwrites specRowArgmax_cpu[0]).
            const LongType specRowArgmaxOriginal_cpu = specRowArgmax_cpu[0];
            // Snapshot the immutable verification winners for this step (see
            // the declaration above for the rationale).
            for (int i = 0; i < 33; i++) verifyRowArgmax_cpu[i] = specRowArgmax_cpu[i];

            // Adaptive chain-cap accounting (see declaration above the step loop).
            // Count UNCONDITIONALLY: row p's argmax is the target's continuation
            // of the draft prefix, so draft[p] == argmax[p] measures chain quality
            // at position p even when an earlier draft missed (the lossless accept
            // rule stays sequential — this only feeds the cap statistic).
            if (useMtp_cpu) {
                for (int p = 0; p < proposedCount_cpu && p < 33; p++) {
                    // Sampled verification stops at the first rejection: later rows were never tested.
                    if (sampledSpec_cpu && p > specAccepted_cpu) break;
                    mtpPosEvaluated_cpu[p]++;
                    if (sampledSpec_cpu ? p < specAccepted_cpu
                                        : specRowArgmax_cpu[p] == draftIds_cpu[p]) {
                        mtpPosAccepted_cpu[p]++;
                    }
                }
                for (int p = 1; p < mtpChainCap_cpu && p < 33; p++) {
                    if (mtpPosEvaluated_cpu[p] >= MTP_CHAIN_CAP_MIN_EVALS_CPU
                            && mtpPosAccepted_cpu[p] == 0) {
                        DSP_DIAG(KV_CACHE,
                                 "MTP_CHAIN_CAP: capping chain depth %d -> %d "
                                 "(pos%d evaluated=%d accepted=0; recursive drafts unproductive)",
                                 mtpChainCap_cpu, p, p, mtpPosEvaluated_cpu[p]);
                        mtpChainCap_cpu = p;
                        break;
                    }
                }
            }

            // One emitted output consumes one input row: base + prior accepted
            // drafts. An accepted terminal token has NOT itself been consumed.
            // Determine this boundary before recurrent feedback or predictor
            // carry. The rerun below may REPLACE the final emission
            // (rerunRefreshedToken), so the matcher suffix is fed the consumed
            // rows PROVISIONALLY here (to preserve mid-batch stop semantics and
            // suffix state) and ROLLED BACK before the authoritative accept
            // below when the rerun rewrote row 0 -- skipping this provisional
            // accept would break terminal truncation and mid-batch stops.
            // COMMIT POLICY (allowMultiRowCommit): true (shipped default;
            // SD_MTP_MULTI_ROW_COMMIT=0 / -Dnd4j.mtp.multiRowCommit=0 turn it
            // off) consumes the full accepted prefix; false caps the consume at
            // one row - bit-exact greedy parity through the activeWindow=1 case
            // of the same window plan. CUDA mirror: identical cap expression.
            const int commitCap_cpu = config->allowMultiRowCommit ? specAccepted_cpu + 1 : 1;
            matcherPreLoopSnapshot_cpu = stopMatcher.snapshot();
            while (specConsumed_cpu < commitCap_cpu
                    && tokensGenerated + specConsumed_cpu < maxNewTokens) {
                LongType token = specRowArgmax_cpu[specConsumed_cpu];
                specConsumed_cpu++;
                bool matchedStop = stopMatcher.accept(token);
                specShouldStop_cpu = matchedStop
                    && stopTerminationAllowed(config, tokensGenerated + specConsumed_cpu);
                if (specShouldStop_cpu) break;
            }

            if (specConsumed_cpu < 1 + proposedCount_cpu
                    && config->actualSequenceLengthExtIdx >= 0
                    && config->actualSequenceLengthExtIdx < numExtInputs
                    && extInputs[config->actualSequenceLengthExtIdx] != nullptr) {
                NDArray* aslArr = extInputs[config->actualSequenceLengthExtIdx];
                aslArr->p(0, static_cast<LongType>(specConsumed_cpu));

                // SELECT fast path (mode=2): the verify pass ran the companion GDN/conv
                // ops with per-row checkpointing, so checkpoint[specConsumed_cpu-1]
                // already holds the state greedy decoding would hold after the consumed
                // prefix - the same property the rerun below re-derives by re-executing
                // the whole target. Admission is all-or-nothing across every configured
                // layer. An explicitly requested but unqualified layout falls back to
                // the rerun and is counted in checkpointSelectFallbacks.
                bool selectEligible_cpu = decode::admitPrefixSelect(config, extInputs,
                    numExtInputs, planOutputs, numPlanOutputs, specConsumed_cpu,
                    selectPrefixSrc_cpu, selectStateDst_cpu, true, cpuBufferOf);
                if (selectEligible_cpu) {
                    const LongType selectedRow_cpu = static_cast<LongType>(specConsumed_cpu) - 1;
                    std::uint64_t copiedBytes_cpu = 0;
#if defined(SD_VULKAN) && defined(HAVE_VULKAN) && HAVE_VULKAN
                    for (size_t li = 0; li < selectStateDst_cpu.size(); li++) {
                        NDArray* src = selectPrefixSrc_cpu[li];
                        NDArray* dst = selectStateDst_cpu[li];
                        const LongType rowElems = dst->lengthOf();
                        const size_t rowBytes = static_cast<size_t>(rowElems)
                            * static_cast<size_t>(dst->sizeOfT());
                        dst->dataBuffer()->copyBufferFrom(
                            *src->dataBuffer(), rowBytes,
                            dst->offset(), src->offset() + selectedRow_cpu * rowElems);
                        copiedBytes_cpu += static_cast<std::uint64_t>(rowBytes);
                    }
#else
                    const size_t numSelectLayers = selectStateDst_cpu.size();
                    std::vector<const uint8_t*> largeSrcs;
                    std::vector<uint8_t*> largeDsts;
                    std::vector<size_t> largeBytes;
                    largeSrcs.reserve(numSelectLayers);
                    largeDsts.reserve(numSelectLayers);
                    largeBytes.reserve(numSelectLayers);
                    for (size_t li = 0; li < numSelectLayers; li++) {
                        NDArray* src = selectPrefixSrc_cpu[li];
                        NDArray* dst = selectStateDst_cpu[li];
                        const LongType rowElems = dst->lengthOf();
                        const size_t rowBytes = static_cast<size_t>(rowElems)
                            * static_cast<size_t>(dst->sizeOfT());
                        NDArray::preparePrimaryUse({dst}, {src});
                        const auto* srcBase = static_cast<const uint8_t*>(src->buffer())
                            + static_cast<size_t>(selectedRow_cpu) * rowBytes;
                        auto* dstBase = static_cast<uint8_t*>(dst->buffer());
                        copiedBytes_cpu += static_cast<std::uint64_t>(rowBytes);
#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))
                        if (rowBytes >= 65536 && decodeCpuHasAvx2F16c_()) {
                            largeSrcs.push_back(srcBase);
                            largeDsts.push_back(dstBase);
                            largeBytes.push_back(rowBytes);
                            continue;
                        }
#endif
                        std::memcpy(dstBase, srcBase, rowBytes);
                        dst->tickWriteHost();
                        NDArray::registerPrimaryUse({dst}, {src});
                    }
#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))
                    if (!largeSrcs.empty()) {
                        const sd::LongType nT = std::min<sd::LongType>(
                            8, std::max<sd::LongType>(1, static_cast<sd::LongType>(sd::env_maxMasterThreads())));
                        const size_t nLarge = largeSrcs.size();
                        struct NtCopyCtx_ {
                            const uint8_t* const* srcs;
                            uint8_t* const* dsts;
                            const size_t* bytes;
                            size_t count;
                            size_t nT;
                        };
                        NtCopyCtx_ copyCtx{largeSrcs.data(), largeDsts.data(), largeBytes.data(), nLarge,
                                           static_cast<size_t>(nT)};
                        auto copyWorker = +[](int taskId, void* raw) {
                            const auto* c = static_cast<const NtCopyCtx_*>(raw);
                            const size_t tid = static_cast<size_t>(taskId);
                            for (size_t k = 0; k < c->count; ++k) {
                                const size_t total = c->bytes[k];
                                const size_t chunk = ((total + c->nT - 1) / c->nT + 63u) & ~static_cast<size_t>(63u);
                                const size_t off0 = std::min<size_t>(tid * chunk, total);
                                const size_t off1 = std::min<size_t>(off0 + chunk, total);
                                if (off0 < off1) {
                                    streamCopyNonTemporalAvx2_(c->dsts[k] + off0, c->srcs[k] + off0, off1 - off0);
                                }
                            }
                        };
                        if (nT <= 1) {
                            copyWorker(0, &copyCtx);
                        } else if (!sd::detail::tryRunCpuDecodeSpinTasks(static_cast<int>(nT), copyWorker, &copyCtx)) {
                            samediff::Threads::parallel_tad(
                                [&](sd::LongType /*threadId*/, sd::LongType start, sd::LongType stop, sd::LongType inc) {
                                    for (sd::LongType tid = start; tid < stop; tid += inc) {
                                        copyWorker(static_cast<int>(tid), &copyCtx);
                                    }
                                },
                                0, nT, 1, nT);
                        }
                        for (size_t li = 0; li < numSelectLayers; li++) {
                            NDArray* src = selectPrefixSrc_cpu[li];
                            NDArray* dst = selectStateDst_cpu[li];
                            const size_t rowBytes = static_cast<size_t>(dst->lengthOf()) * static_cast<size_t>(dst->sizeOfT());
                            if (rowBytes >= 65536) {
                                dst->tickWriteHost();
                                NDArray::registerPrimaryUse({dst}, {src});
                            }
                        }
                    }
#endif
#endif
                    p0.checkpointSelectBytes += copiedBytes_cpu;
                    config->activeWindow = specConsumed_cpu;
                    p0.checkpointSelectCommits++;
                    for (int s : nonPrefixConvPairs_cpu) {
                        int outIdx = config->convStateOutputIndices[s];
                        int extIdx = config->convStateExtIndices[s];
                        if (outIdx >= 0 && outIdx < numPlanOutputs && extIdx >= 0 && extIdx < numExtInputs) {
                            NDArray* src = planOutputs[outIdx];
                            NDArray* dst = extInputs[extIdx];
                            if (src != nullptr && dst != nullptr) {
                                REQUIRE_TRUE(copyRecurrentFeedback(src, dst), 0,
                                             "autoregressive_decode: non-prefix conv/QSA state feedback copy failed at step %d pair %d",
                                             step, s);
                                p0.stateCommitBytes += static_cast<std::uint64_t>(src->lengthOf() * src->sizeOfT());
                            }
                        }
                    }
                    selectStateCommittedThisStep_cpu = true;
                    DSP_DIAG(KV_CACHE,
                             "SPEC_STATE_SELECT step=%d proposed=%d accepted=%d consumed=%d "
                             "layers=%d - checkpoint[m-1] committed, no rerun",
                             step, proposedCount_cpu, specAccepted_cpu, specConsumed_cpu,
                             static_cast<int>(selectStateDst_cpu.size()));
                }
                if (config->mtpPrefixSelectMode == 2 && !selectStateCommittedThisStep_cpu) {
                    // The rerun fallback below needs the pre-verification snapshot, which
                    // is skipped when SELECT was admitted before the verify pass.
                    REQUIRE_TRUE(!selectAdmittedPreVerify_cpu, 0,
                                 "autoregressive_decode: SELECT admitted before verification "
                                 "but rejected at commit (step %d, consumed %d); no rerun "
                                 "snapshot exists", step, specConsumed_cpu);
                    p0.checkpointSelectFallbacks++;
                }
                if (!selectStateCommittedThisStep_cpu) {
                DSP_DIAG(KV_CACHE,
                         "SPEC_STATE_RERUN step=%d proposed=%d accepted=%d — re-executing "
                         "with actual_sequence_length=%d for accepted-prefix state commit",
                         step, proposedCount_cpu, specAccepted_cpu, specConsumed_cpu);
                // PLAN SELECTION: every accepted-prefix commit routes through the
                // single window plan, narrowed to the consumed prefix width -
                // consumedCount for a multi-row commit, 1 for a single-row commit
                // (specConsumed_cpu already carries that value in both cases).
                const bool multiRowRerun_cpu = specConsumed_cpu > 1;
                const bool singleRowRerun_cpu = !multiRowRerun_cpu;
                config->activeWindow = specConsumed_cpu;
                // PRE-VERIFICATION SNAPSHOT RESTORE (CUDA mirror): before executing
                // the rerun, restore the DEEP pre-verification recurrent snapshots
                // (owned arrays captured before this step's verify pass) into the
                // live window ext inputs the verify pass mutated in place through
                // ALL proposed rows, including the rejected suffix. The window plan
                // reads those live ext inputs directly for both a single-row and a
                // multi-row rerun.
                restorePreVerificationState_cpu();
                if (pleWindowMode_cpu) {
                    fillCpuPleWindow(specConsumed_cpu);
                }
                p0.acceptedPrefixReruns++;
                const auto rerunSettledBefore = decode::SettledSteps::before(plan);
                plan->bindRandomGenerator(planRandomGenerator);
                Status rerunStatus = plan->execute(
                    extInputs, numExtInputs,
                    planOutputs, numPlanOutputs,
                    nullptr);
                settledSteps.after(plan, rerunSettledBefore);
                std::string rerunFailureDetail;
                if (rerunStatus != Status::OK) rerunFailureDetail = nestedPlanFailureDetail();
                REQUIRE_TRUE(rerunStatus == Status::OK, 0,
                             "%s [autoregressive_decode accepted-prefix re-execution step=%d, "
                             "status=%s (%d), accepted=%d of %d]",
                             rerunFailureDetail.c_str(), step,
                             graph::dsp::dspStatusName(rerunStatus),
                             static_cast<int>(rerunStatus), specAccepted_cpu,
                             proposedCount_cpu);

                // FAIL-LOUD NaN GUARD (K=1 state-poisoning regression, CUDA
                // mirror): FULL-ROW probe over the rerun's logits, plus a probe
                // of the FIRST GDN state pair's output row from the rerun pass
                // itself (probing
                // the ext input here would read the still-uncommitted pre-verify
                // state instead of what the rerun just produced). NaN here means
                // the rerun executed from mutated (post-verification) recurrent
                // state; committing it would poison every later step. Fail
                // loudly naming geometry and step - never continue with
                // poisoned state.
                bool rerunLogitsNan_cpu = false;
                {
                    NDArray* rerunLogitsArr = planOutputs[config->logitsOutputIdx];
                    const LongType rerunVocabLocal =
                        rerunLogitsArr->sizeAt(rerunLogitsArr->rankOf() - 1);
                    const LongType probeVocab = rerunVocabLocal;
                    if (probeVocab > 0) {
                        // FULL-ROW NaN probe on the rerun's own memory: the
                        // device-resident rerun logits are reduced ON the
                        // device (the NaN-first row maximum is NaN exactly
                        // when the row holds NaN) and only the one validity
                        // code is read back (decode_verification_scan.h).
                        LongType rerunProbeValidity = kVerifyRowValid;
                        verificationRowScan(rerunLogitsArr, 1, nullptr,
                                            &rerunProbeValidity, context);
                        rerunLogitsNan_cpu = rerunProbeValidity == kVerifyRowNaN;
                    }
                }
                bool rerunStateNan_cpu = false;
                if (config->numGdnStatePairs > 0
                        && config->gdnStateOutputIndices != nullptr) {
                    int gdnOut0 = config->gdnStateOutputIndices[0];
                    NDArray* gdnOut = (gdnOut0 >= 0 && gdnOut0 < numPlanOutputs)
                        ? planOutputs[gdnOut0] : nullptr;
                    // DTYPE-SAFE STATE SAMPLE (CPU mirror): convert through the state's OWN dtype selector -
                    // no FP32-only gating, no raw reinterpretation.
                    if (gdnOut != nullptr && gdnOut->lengthOf() >= 4) {
                        NDArray::preparePrimaryUse({}, {gdnOut});
                        const char* stateBase = reinterpret_cast<const char*>(gdnOut->buffer());
                        for (LongType i = 0; i < 4; i++) {
                            float sampled = 0.0f;
                            BUILD_SINGLE_SELECTOR(gdnOut->dataType(), sampleFirstRowValueCpu,
                                                  (stateBase + i * gdnOut->sizeOfT(), &sampled),
                                                  SD_FLOAT_TYPES);
                            if (std::isnan(sampled)) {
                                rerunStateNan_cpu = true;
                                break;
                            }
                        }
                        NDArray::registerPrimaryUse({}, {gdnOut});
                    }
                }
                REQUIRE_TRUE(!(rerunLogitsNan_cpu || rerunStateNan_cpu), 0,
                             "autoregressive_decode: SPEC RERUN NaN GUARD step=%d "
                             "geometry=%s rerunArgmax=%lld verifyRow0=%lld "
                             "rerunLogitsNaN=%d rerunGdnStateNaN=%d - the "
                             "accepted-prefix rerun executed from mutated recurrent "
                             "state; refusing to commit poisoned state",
                             step, singleRowRerun_cpu ? "window-single-row" : "window-multi-row",
                             (long long)specRowArgmax_cpu[0],
                             (long long)specRowArgmaxOriginal_cpu,
                             rerunLogitsNan_cpu ? 1 : 0, rerunStateNan_cpu ? 1 : 0);
                }  // end if (!selectStateCommittedThisStep_cpu)
            }
        }

        // Commit the target model's accepted hidden state into the reusable MTP
        // carry. Predictor KV writes beyond a rejected prefix remain allocated,
        // but their mask entries are restored before the next draft chain.
        // The predictor prefix repair and retained-pair publication run AFTER
        // the emission finalize (see MTP PUBLICATION below), so they publish
        // carryRow/pending token from the FINALIZED sequence rather than a
        // provisional one the finalize might still truncate and re-execute;
        // only the hoisted geometry variables are declared here.
        int carryRow_cpu = proposedCount_cpu > 0 ? specConsumed_cpu - 1 : 0;
        LongType nextMtpPosition_cpu = currentPosition + carryRow_cpu + 1;
        // Packet P2: the proposal-write horizon is derived directly from the
        // ORIGINAL proposedCount_cpu inside the publication block (never from
        // this mutable variable - the shortened-prefix branch resets it while
        // the proposal rows still exist). Kept only for the SHORTEN_REEXEC
        // branch's own geometry reset below.
        LongType mtpWrittenThrough_cpu = proposedCount_cpu > 0
            ? currentPosition + proposedCount_cpu - 1 : currentPosition;

        // When SELECT already committed this step, it wrote the live recurrent ext
        // inputs for exactly the consumed prefix; the plan outputs still hold the
        // post-verification full-window state (including the rejected suffix), so
        // copying them here would overwrite the selection. That copy's cost was
        // already counted as checkpointSelectBytes, not stateCommitBytes.
        if (!selectStateCommittedThisStep_cpu) {
        // ── Step 2b: GDN/conv recurrent state feedback ──
        // Copy state outputs back to ext inputs for the next decode step.
        // This is critical for hybrid architectures (e.g. Qwen with GDN layers).
        // Without this, GDN layers see frozen state from warmup and degenerate.
        //
        // State mappings are strict. A missing or incompatible recurrent pair is
        // a graph/runtime error; silently skipping it changes model semantics.
        if (config->numGdnStatePairs > 0 || config->numConvStatePairs > 0) {
        ScopedVulkanDeferredFeedbackBatch feedbackBatch;
        if (!inPlaceRecurrentCommit && config->numGdnStatePairs > 0) {
            REQUIRE_TRUE(config->gdnStateExtIndices != nullptr &&
                         config->gdnStateOutputIndices != nullptr, 0,
                         "autoregressive_decode: GDN state mappings are missing for %d pairs at step %d",
                         config->numGdnStatePairs, step);
#if !defined(SD_VULKAN)
            if (config->numGdnStatePairs > 1) {
                const int numPairs = config->numGdnStatePairs;
                bool allHostFastStream = true;
                size_t totalCopyBytes = 0;
                std::vector<const uint8_t*> srcPtrs(numPairs, nullptr);
                std::vector<uint8_t*> dstPtrs(numPairs, nullptr);
                std::vector<size_t> pairBytes(numPairs, 0);
                for (int s = 0; s < numPairs; s++) {
                    int outIdx = config->gdnStateOutputIndices[s];
                    int extIdx = config->gdnStateExtIndices[s];
                    REQUIRE_TRUE(outIdx >= 0 && outIdx < numPlanOutputs &&
                                 extIdx >= 0 && extIdx < numExtInputs,
                                 0, "autoregressive_decode: invalid GDN state mapping at step %d pair %d",
                                 step, s);
                    NDArray* src = planOutputs[outIdx];
                    NDArray* dst = extInputs[extIdx];
                    REQUIRE_TRUE(src != nullptr && dst != nullptr, 0,
                                 "autoregressive_decode: null GDN state mapping at step %d pair %d",
                                 step, s);
                    const size_t bytes = static_cast<size_t>(src->lengthOf() * src->sizeOfT());
                    p0.stateCommitBytes += static_cast<std::uint64_t>(bytes);
                    pairBytes[s] = bytes;
                    totalCopyBytes += bytes;
                    if (allHostFastStream) {
                        if (src->lengthOf() != dst->lengthOf() || src->dataType() != dst->dataType() ||
                            src->dataBuffer() == nullptr || dst->dataBuffer() == nullptr) {
                            allHostFastStream = false;
                        } else if (src->dataBuffer() == dst->dataBuffer() && src->offset() == dst->offset()) {
                            srcPtrs[s] = nullptr;
                            dstPtrs[s] = nullptr;
                        } else {
                            src->forceSyncToHost();
                            dst->forceSyncToHost();
                            if (dst->buffer() == nullptr) dst->dataBuffer()->allocatePrimary();
                            void* sb = src->buffer();
                            void* db = dst->buffer();
                            if (sb == nullptr || db == nullptr ||
                                src->dataBuffer()->getLenInBytes() < bytes ||
                                dst->dataBuffer()->getLenInBytes() < bytes) {
                                allHostFastStream = false;
                            } else {
                                srcPtrs[s] = reinterpret_cast<const uint8_t*>(sb);
                                dstPtrs[s] = reinterpret_cast<uint8_t*>(db);
                            }
                        }
                    }
                }
                // Keep GDN recurrent state feedback copies inside one L3 domain (<=8 threads) so
                // hot state buffers stay on CCD 0 and CCD 1 does not wake between decode tokens.
                const sd::LongType gdnCopyThreads = std::min<sd::LongType>(
                    8, std::max<sd::LongType>(1, static_cast<sd::LongType>(sd::env_maxMasterThreads())));
#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))
                if (allHostFastStream && totalCopyBytes >= 131072 && decodeCpuHasAvx2F16c_()) {
                    // Balanced byte-level partitioning across all pairs with non-temporal stores on
                    // the shared cross-CCD decode spin pool (zero ThreadPool wake between decode tokens).
                    const sd::LongType nT = gdnCopyThreads;
                    struct GdnCopyCtx_ {
                        const uint8_t* const* srcs;
                        uint8_t* const* dsts;
                        const size_t* bytes;
                        int count;
                        size_t nT;
                    };
                    GdnCopyCtx_ copyCtx{srcPtrs.data(), dstPtrs.data(), pairBytes.data(), numPairs,
                                        static_cast<size_t>(nT)};
                    auto copyWorker = +[](int taskId, void* raw) {
                        const auto* c = static_cast<const GdnCopyCtx_*>(raw);
                        const size_t tid = static_cast<size_t>(taskId);
                        for (int s = 0; s < c->count; ++s) {
                            if (c->srcs[s] == nullptr || c->bytes[s] == 0) continue;
                            const size_t total = c->bytes[s];
                            const size_t chunk = ((total + c->nT - 1) / c->nT + 63u) & ~static_cast<size_t>(63u);
                            const size_t off0 = std::min<size_t>(tid * chunk, total);
                            const size_t off1 = std::min<size_t>(off0 + chunk, total);
                            if (off0 < off1) {
                                streamCopyNonTemporalAvx2_(c->dsts[s] + off0, c->srcs[s] + off0, off1 - off0);
                            }
                        }
                    };
                    if (nT <= 1) {
                        copyWorker(0, &copyCtx);
                    } else if (!sd::detail::tryRunCpuDecodeSpinTasks(static_cast<int>(nT), copyWorker, &copyCtx)) {
                        samediff::Threads::parallel_tad(
                            [&](sd::LongType /*threadId*/, sd::LongType start, sd::LongType stop, sd::LongType inc) {
                                for (sd::LongType tid = start; tid < stop; tid += inc) {
                                    copyWorker(static_cast<int>(tid), &copyCtx);
                                }
                            },
                            0, nT, 1, nT);
                    }
                    for (int s = 0; s < numPairs; ++s) {
                        if (srcPtrs[s] != nullptr) extInputs[config->gdnStateExtIndices[s]]->tickWriteHost();
                    }
                } else
#endif
                {
                    std::atomic<int> firstFailedPair{-1};
                    samediff::Threads::parallel_tad(
                        [&](sd::LongType /*threadId*/, sd::LongType start, sd::LongType stop, sd::LongType inc) {
                            for (sd::LongType s = start; s < stop; s += inc) {
                                NDArray* src = planOutputs[config->gdnStateOutputIndices[s]];
                                NDArray* dst = extInputs[config->gdnStateExtIndices[s]];
                                if (!copyRecurrentFeedback(src, dst)) {
                                    int expected = -1;
                                    firstFailedPair.compare_exchange_strong(expected, static_cast<int>(s));
                                }
                            }
                        },
                        0, static_cast<sd::LongType>(numPairs), 1, gdnCopyThreads);
                    const int failedPair = firstFailedPair.load();
                    REQUIRE_TRUE(failedPair < 0, 0,
                                 "autoregressive_decode: GDN state feedback copy failed at step %d pair %d",
                                 step, failedPair);
                }
            } else
#endif
            for (int s = 0; s < config->numGdnStatePairs; s++) {
                int outIdx = config->gdnStateOutputIndices[s];
                int extIdx = config->gdnStateExtIndices[s];
                REQUIRE_TRUE(outIdx >= 0 && outIdx < numPlanOutputs &&
                             extIdx >= 0 && extIdx < numExtInputs,
                             0, "autoregressive_decode: invalid GDN state mapping at step %d pair %d",
                             step, s);
                NDArray* src = planOutputs[outIdx];
                NDArray* dst = extInputs[extIdx];
                REQUIRE_TRUE(src != nullptr && dst != nullptr, 0,
                             "autoregressive_decode: null GDN state mapping at step %d pair %d",
                             step, s);
                REQUIRE_TRUE(copyRecurrentFeedback(src, dst), 0,
                             "autoregressive_decode: GDN state feedback copy failed at step %d pair %d",
                             step, s);
                p0.stateCommitBytes += static_cast<std::uint64_t>(src->lengthOf() * src->sizeOfT());
            }
        }
        if (config->numConvStatePairs > 0) {
            REQUIRE_TRUE(config->convStateExtIndices != nullptr &&
                         config->convStateOutputIndices != nullptr, 0,
                         "autoregressive_decode: conv state mappings are missing for %d pairs at step %d",
                         config->numConvStatePairs, step);
            for (int s = 0; s < config->numConvStatePairs; s++) {
                int outIdx = config->convStateOutputIndices[s];
                if (outIdx == -2) continue;  // Round 155B: in-place QSA cache updated directly inside op
                int extIdx = config->convStateExtIndices[s];
                if (s == 0 && step < 4) {
                    bool valid = outIdx >= 0 && outIdx < numPlanOutputs && planOutputs[outIdx] != nullptr
                        && extIdx >= 0 && extIdx < numExtInputs && extInputs[extIdx] != nullptr;
                    DSP_DIAG(KV_CACHE,
                        "CONV_FB_PROBE step=%d pair=0 outIdx=%d extIdx=%d valid=%d src[0..2]=%.6f,%.6f,%.6f dstPre[0..2]=%.6f,%.6f,%.6f",
                        step, outIdx, extIdx, (int)valid,
                        valid && planOutputs[outIdx]->lengthOf() > 0 ? planOutputs[outIdx]->e<float>(0) : -999.0f,
                        valid && planOutputs[outIdx]->lengthOf() > 1 ? planOutputs[outIdx]->e<float>(1) : -999.0f,
                        valid && planOutputs[outIdx]->lengthOf() > 2 ? planOutputs[outIdx]->e<float>(2) : -999.0f,
                        valid && extInputs[extIdx]->lengthOf() > 0 ? extInputs[extIdx]->e<float>(0) : -999.0f,
                        valid && extInputs[extIdx]->lengthOf() > 1 ? extInputs[extIdx]->e<float>(1) : -999.0f,
                        valid && extInputs[extIdx]->lengthOf() > 2 ? extInputs[extIdx]->e<float>(2) : -999.0f);
                }
                REQUIRE_TRUE(outIdx >= 0 && outIdx < numPlanOutputs &&
                             extIdx >= 0 && extIdx < numExtInputs,
                             0, "autoregressive_decode: invalid conv state mapping at step %d pair %d",
                             step, s);
                NDArray* src = planOutputs[outIdx];
                NDArray* dst = extInputs[extIdx];
                REQUIRE_TRUE(src != nullptr && dst != nullptr, 0,
                             "autoregressive_decode: null conv state mapping at step %d pair %d",
                             step, s);
                REQUIRE_TRUE(copyRecurrentFeedback(src, dst), 0,
                             "autoregressive_decode: conv state feedback copy failed at step %d pair %d",
                             step, s);
                p0.stateCommitBytes += static_cast<std::uint64_t>(src->lengthOf() * src->sizeOfT());
            }
        }
        }  // end feedbackBatch scope
        }  // end if (!selectStateCommittedThisStep_cpu)

        // ── Step 3: Token sampling ──
        NDArray* logitsOutput = planOutputs[config->logitsOutputIdx];

        // Validate logits rank before accessing shape dimensions.
        auto logitsRank = logitsOutput->rankOf();
        REQUIRE_TRUE(logitsRank >= 2 && logitsRank <= 3, 0,
                     "autoregressive_decode: logitsOutput rank is %lld (expected 2 or 3) at step %d. "
                     "lengthOf=%lld, logitsOutputIdx=%d, numPlanOutputs=%d. "
                     "The plan output at this index is not logits — check logitsOutputIdx mapping.",
                     (long long)logitsRank, step,
                     (long long)logitsOutput->lengthOf(),
                     config->logitsOutputIdx, numPlanOutputs);

        LongType logitsSeqLen;
        LongType logitsVocab;
        if (logitsRank == 3) {
            logitsSeqLen = logitsOutput->sizeAt(1);
            logitsVocab = logitsOutput->sizeAt(2);
        } else {
            logitsSeqLen = 1;
            logitsVocab = logitsOutput->sizeAt(1);
        }

        REQUIRE_TRUE(logitsVocab > 0, 0,
                     "autoregressive_decode: logits vocab dimension is 0 at step %d. "
                     "Cannot perform token selection on empty vocabulary.",
                     step);

        // ── ADR 0106 speculative verification, else the non-speculative step below (CPU) ──
        if (useSpeculative_cpu && proposedCount_cpu > 0 && logitsRank == 3) {
            // ── Speculative: consume the FIRST-pass argmaxes + acceptance ────────
            // Both were computed in the accepted-prefix state-commit block right
            // after plan execution. The logits buffer may now hold the accepted-
            // prefix re-run (whose rows beyond the accepted prefix are not
            // meaningful for emission), so recomputing here would be wrong.
            // Accept rule recap: input row i contains draftIds[i-1] for i > 0, so
            // target logits row i predicts the token after that input — row 0
            // validates draft 0, row 1 validates draft 1, etc. On first mismatch at
            // j, emit accepted drafts [0,j) then argmax[j] as the correction token;
            // if all match, argmax[proposedCount] is the bonus token. For the
            // accepted prefix rowArgmax[i] == draftIds_cpu[i], so the store loop
            // below emits rowArgmax[0..n-1] directly.
            LongType rowArgmax[33];
            for (int i = 0; i < 33; i++) rowArgmax[i] = verifyRowArgmax_cpu[i];
            int acceptedDrafts = specAccepted_cpu >= 0 ? specAccepted_cpu : 0;
            int n = specConsumed_cpu;
            // Rerun-refreshed emission (CUDA mirror): when the accepted-prefix
            // rerun produced the authoritative state, its row-0 logits are the
            // greedy readout; emission must match that state or the next step's
            // inputs diverge from what was emitted. The consumed row fed to the
            // matcher above was the PROVISIONAL verify row-0 argmax; roll the
            // suffix back to its pre-step state and re-accept the authoritative
            // token so the suffix/shouldStop describe what was actually emitted.
            LongType rerunRefreshedToken_cpu = -1;
            // Rerun fired whenever the consumed prefix is shorter than the
            // window (specConsumed < 1 + proposedCount): the rerun pass owns
            // the committed state. Its row 0 is the authoritative readout even
            // when the graph still exports W logits rows. The old n==1 width
            // guard left multi-row flips unrefreshed.
            if (logitsOutput != nullptr
                    && planOutputs[config->logitsOutputIdx] != nullptr
                    && specConsumed_cpu < 1 + proposedCount_cpu
                    && useMtp_cpu
                    && !sampledSpec_cpu) {  // a sampled emission is not an argmax: nothing to refresh
                NDArray* rerunLogits = planOutputs[config->logitsOutputIdx];
                LongType rerunVocab = rerunLogits->sizeAt(rerunLogits->rankOf() - 1);
                if (rerunVocab > 0) {
                    // Row-0 readout on the rerun's own memory: device-resident
                    // rerun logits are argmaxed ON the device and only the
                    // compact index + validity code are read back
                    // (decode_verification_scan.h).
                    LongType refreshed = 0;
                    LongType rerunRow0Validity = kVerifyRowValid;
                    verificationRowScan(rerunLogits, 1, &refreshed,
                                        &rerunRow0Validity, context);
                    rerunRow0Read_cpu = true;
                    rerunRow0NoCandidate_cpu =
                        rerunRow0Validity == kVerifyRowNoCandidate;
                    // DISAGREEMENT GATE (CUDA mirror of rerunRefreshedToken !=
                    // argmaxDst[0]): the authoritative refresh rewrites the
                    // emission only when the rerun's row-0 readout DISAGREES
                    // with the VERIFY row 0 - compared against the IMMUTABLE
                    // verification winner, never against specRowArgmax_cpu[0]:
                    // that slot is about to be overwritten with this same
                    // `refreshed` value a few lines below, so comparing against
                    // it here would self-compare and always report agreement.
                    const LongType supersededRow0_cpu = verifyRowArgmax_cpu[0];
                    const bool rerunDisagrees = refreshed != supersededRow0_cpu;
                    if (rerunDisagrees) {
                        DSP_DIAG(KV_CACHE,
                                 "RERUN_EMISSION_REFRESH step=%d verify=%lld rerun=%lld "
                                 "- emitting the asl=1 authoritative argmax",
                                 step, (long long)supersededRow0_cpu, (long long)refreshed);
                        rowArgmax[0] = refreshed;
                        // ONE COMMITTED SEQUENCE:
                        // specRowArgmax_cpu[0] is the predictor-publication token
                        // source; leaving it at the superseded verify winner while
                        // rowArgmax[0] carries the rerun winner made a one-row
                        // flip emit B and publish A to the predictor. The
                        // multi-row SHORTEN_REEXEC branch below also writes this
                        // slot (with its own width-1 readout).
                        specRowArgmax_cpu[0] = refreshed;
                        rerunRefreshedToken_cpu = refreshed;
                    }
                    if (rerunDisagrees && specConsumed_cpu > 1) {
                        // SHORTENED-PREFIX STATE RECOVERY (CPU mirror of CUDA RERUN_SHORTEN_REEXEC): the multi-row
                        // rerun's planOutputs hold recurrent state AFTER
                        // specConsumed_cpu consumed inputs, but the finalized
                        // emission is now ONE token. Committing that state would
                        // pair a 1-token history with m-token recurrence. Re-derive
                        // BOTH from one width-1 execution of the window plan:
                        // restore the pre-verify snapshots (owned arrays, safe to
                        // restore again), set asl=1 and activeWindow=1, re-execute,
                        // and take the emission readout AND the committed state
                        // from THIS pass. The state feedback + predictor
                        // publication below then read width-1-consistent outputs.
                        DSP_DIAG(KV_CACHE,
                                 "RERUN_TRUNCATE_COMMIT step=%d supersededRow0=%lld "
                                 "rerunRow0=%lld committed=%d -> n=1 (RERUN_SHORTEN_REEXEC "
                                 "follows)",
                                 step, (long long)supersededRow0_cpu, (long long)refreshed,
                                 (long long)specConsumed_cpu);
                        specConsumed_cpu = 1;
                        n = 1;
                        // Width-1 geometry + pre-verify state restore (mirrors the
                        // rerun site's ordering: restore FIRST, then asl).
                        restorePreVerificationState_cpu();
                        if (config->actualSequenceLengthExtIdx >= 0
                                && config->actualSequenceLengthExtIdx < numExtInputs
                                && extInputs[config->actualSequenceLengthExtIdx] != nullptr) {
                            extInputs[config->actualSequenceLengthExtIdx]->p(
                                0, static_cast<LongType>(1));
                        }
                        config->activeWindow = 1;
                        p0.shortenedRecoveryForwards++;
                        const auto shortenSettledBefore = decode::SettledSteps::before(plan);
                        plan->bindRandomGenerator(planRandomGenerator);
                        Status shortenStatus = plan->execute(extInputs, numExtInputs,
                                                             planOutputs, numPlanOutputs, nullptr);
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
                        // Authoritative row-0 readout from the width-1 pass.
                        NDArray* shortenLogits = planOutputs[config->logitsOutputIdx];
                        REQUIRE_TRUE(shortenLogits != nullptr, 0,
                                     "autoregressive_decode: shortened rerun logits output is "
                                     "null at step %d", step);
                        LongType shortenVocab = shortenLogits->sizeAt(shortenLogits->rankOf() - 1);
                        REQUIRE_TRUE(shortenVocab > 0, 0,
                                     "autoregressive_decode: shortened rerun logits vocab is "
                                     "0 at step %d", step);
                        // Row-0 readout on the width-1 pass's own memory: the
                        // device-resident logits are argmaxed ON the device
                        // and only the compact index + validity code are read
                        // back (decode_verification_scan.h); the NaN half of
                        // the scan replaces the full-row host probe with the
                        // same loud failure.
                        LongType shortenedToken = 0;
                        LongType shortenRowValidity = kVerifyRowValid;
                        verificationRowScan(shortenLogits, 1, &shortenedToken,
                                            &shortenRowValidity, context);
                        REQUIRE_TRUE(shortenRowValidity != kVerifyRowNaN, 0,
                                     "autoregressive_decode: SHORTEN REEXEC NaN step=%d - "
                                     "width-1 re-execution produced NaN logits; refusing to "
                                     "commit", step);
                        rerunRow0Read_cpu = true;
                        rerunRow0NoCandidate_cpu =
                            shortenRowValidity == kVerifyRowNoCandidate;
                        // Emission AND state now come from this pass. The
                        // FINALIZED EMISSION SEQUENCE: both arrays that downstream consumers read are
                        // rewritten here so emission, matcher, predictor
                        // publication, and metrics all share ONE committed
                        // sequence (a one-row flip that only rewrote rowArgmax[0]
                        // would publish the OLD pending token from
                        // specRowArgmax_cpu while emitting the new one).
                        rerunRefreshedToken_cpu = shortenedToken;
                        rowArgmax[0] = shortenedToken;
                        specRowArgmax_cpu[0] = shortenedToken;
                        // SHORTENED EMISSION REPAIR: the truncation invalidates the
                        // stale verification suffix rows [1..); zero them so the
                        // store loop below emits exactly the width-1 readout.
                        for (int i = 1; i < 33; i++) rowArgmax[i] = 0;
                        // Restore the exact pre-provisional-accept matcher state,
                        // then re-accept ONLY the authoritative token - the suffix
                        // never retains rows from the invalidated sequence.
                        stopMatcher.restore(matcherPreLoopSnapshot_cpu);
                        bool matchedStopShort = stopMatcher.accept(rowArgmax[0]);
                        specShouldStop_cpu = matchedStopShort
                            && stopTerminationAllowed(config, tokensGenerated + specConsumed_cpu);
                        // carryRow for the target-hidden publication below: the
                        // width-1 pass's hidden output row 0 is the hidden AFTER
                        // consuming the single committed row.
                        carryRow_cpu = 0;
                        nextMtpPosition_cpu = currentPosition + 1;
                        mtpWrittenThrough_cpu = currentPosition;
                        specRowArgmax_cpu[0] = shortenedToken;

                        // RECURRENT FEEDBACK AFTER RECOVERY: the ordinary GDN/conv feedback above ran
                        // from the MULTI-ROW rerun outputs, but the shortened
                        // width-1 re-execution just produced REPLACEMENT outputs
                        // in the same planOutputs slots. Re-commit the feedback
                        // from those finalized outputs so the retained state
                        // advances through the FINALIZED consumed-input prefix
                        // (width 1), not the superseded multi-row prefix. This
                        // matters whenever a graph's recurrent outputs do not
                        // alias their input storage; an in-place graph conceals
                        // it. The publication is deliberately the LAST write: no
                        // token storage or predictor work below re-runs the
                        // target.
                        ScopedVulkanDeferredFeedbackBatch rerunFeedbackBatch;
                        if (config->numGdnStatePairs > 0
                                && config->gdnStateExtIndices != nullptr
                                && config->gdnStateOutputIndices != nullptr) {
                            for (int s = 0; s < config->numGdnStatePairs; s++) {
                                int outIdx = config->gdnStateOutputIndices[s];
                                int extIdx = config->gdnStateExtIndices[s];
                                REQUIRE_TRUE(outIdx >= 0 && outIdx < numPlanOutputs
                                                 && extIdx >= 0 && extIdx < numExtInputs,
                                             0, "autoregressive_decode: invalid GDN state mapping "
                                                "after shortened rerun at step %d pair %d", step, s);
                                NDArray* src = planOutputs[outIdx];
                                NDArray* dst = extInputs[extIdx];
                                REQUIRE_TRUE(src != nullptr && dst != nullptr, 0,
                                             "autoregressive_decode: null GDN state mapping "
                                             "after shortened rerun at step %d pair %d", step, s);
                                REQUIRE_TRUE(copyRecurrentFeedback(src, dst), 0,
                                             "autoregressive_decode: GDN state feedback copy failed "
                                             "after shortened rerun at step %d pair %d", step, s);
                                p0.stateCommitBytes += static_cast<std::uint64_t>(src->lengthOf() * src->sizeOfT());
                            }
                        }
                        if (config->numConvStatePairs > 0
                                && config->convStateExtIndices != nullptr
                                && config->convStateOutputIndices != nullptr) {
                            for (int s = 0; s < config->numConvStatePairs; s++) {
                                int outIdx = config->convStateOutputIndices[s];
                                if (outIdx == -2) continue;  // Round 155B: in-place QSA cache updated directly inside op
                                int extIdx = config->convStateExtIndices[s];
                                REQUIRE_TRUE(outIdx >= 0 && outIdx < numPlanOutputs
                                                 && extIdx >= 0 && extIdx < numExtInputs,
                                             0, "autoregressive_decode: invalid conv state mapping "
                                                "after shortened rerun at step %d pair %d", step, s);
                                NDArray* src = planOutputs[outIdx];
                                NDArray* dst = extInputs[extIdx];
                                REQUIRE_TRUE(src != nullptr && dst != nullptr, 0,
                                             "autoregressive_decode: null conv state mapping "
                                             "after shortened rerun at step %d pair %d", step, s);
                                REQUIRE_TRUE(copyRecurrentFeedback(src, dst), 0,
                                             "autoregressive_decode: conv state feedback copy failed "
                                             "after shortened rerun at step %d pair %d", step, s);
                                p0.stateCommitBytes += static_cast<std::uint64_t>(src->lengthOf() * src->sizeOfT());
                            }
                        }
                    }
                }
            }
            // Authoritative stop state: roll back the provisional
            // accept for the rewritten row, then feed the matcher the FINAL
            // emitted token exactly once. Mid-batch accepts from rows below the
            // rewritten one are real emissions and stay in the suffix.
            // (The truncated multi-row path above already restored the exact
            // pre-loop matcher state and re-accepted row 0.)
            if (rerunRefreshedToken_cpu >= 0) {
                stopMatcher.rollback(1);
                bool matchedStop = stopMatcher.accept(rowArgmax[0]);
                specShouldStop_cpu = matchedStop
                    && stopTerminationAllowed(config, tokensGenerated + n);
            }

            // NO-CANDIDATE TERMINAL (sampled-token contract, CUDA mirror): every
            // FINALIZED emitted row must have an unmasked candidate. A row whose
            // logits are all masked has no token (token_sample returns V); its
            // in-range argmax placeholder must never be committed as token 0.
            // Row 0's authority is the rerun/shortened pass whenever its readout
            // was taken. Runs BEFORE predictor publication, token storage,
            // callbacks and the next step's input_ids.
            for (int i = 0; i < n && i < 33; i++) {
                const bool rowNoCandidate = (i == 0 && rerunRow0Read_cpu)
                    ? rerunRow0NoCandidate_cpu : verifyRowNoCandidate_cpu[i];
                REQUIRE_TRUE(!rowNoCandidate, 0,
                             "autoregressive_decode: token_sample returned token %lld at step %d, "
                             "outside [0,%lld). Every logit in the row is masked (stop "
                             "suppression or filters left no valid candidate); generation "
                             "cannot continue. [speculative verify row %d of %d emitted]",
                             (long long)logitsVocab, step, (long long)logitsVocab, i, n);
            }

            // MTP PUBLICATION (moved after the finalize): the
            // predictor prefix repair and retained-pair publication now read the
            // FINALIZED emission sequence and the POST-truncation geometry, so a
            // truncated multi-row commit publishes the width-1-conditioned pair
            // instead of the provisional verification sequence.
            if (useMtp_cpu) {
                REQUIRE_TRUE(config->targetHiddenOutputIdx >= 0
                                 && config->targetHiddenOutputIdx < numPlanOutputs
                                 && planOutputs[config->targetHiddenOutputIdx] != nullptr,
                             0, "autoregressive_decode: target hidden output is unavailable for MTP");

                // Predictor-side accepted-prefix repair (CUDA mirror): rewrite every
                // committed position's predictor KV row as fused(committed token,
                // target hidden at q-1). Chained proposal rows carry self-propagated
                // hidden; a fully accepted K=1 step leaves the bonus row unwritten by
                // the prefix. The target's rerun above repairs only the target plan.
                // specRowArgmax_cpu row j is the accepted draft for j < specAccepted
                // and the correction/bonus for the final committed row. On a
                // truncated commit (specConsumed_cpu forced to 1) this loop runs
                // zero times - the stale draft-conditioned rows are masked below.
#if !defined(SD_VULKAN)
                const int repairRows_cpu = specConsumed_cpu - 1;
                if (repairRows_cpu > 0) {
                    if (repairRows_cpu == 1 && mtpRepairReady_cpu) {
                        const LongType repairPosition = currentPosition + 1;
                        setMtpTargetCarryCpu(planOutputs[config->targetHiddenOutputIdx], 0);
                        executeMtpRepairCpu(specRowArgmax_cpu[0], repairPosition);
                        DSP_DIAG(KV_CACHE,
                                 "MTP_PREFIX_REPAIR step=%d targetPos=%lld predictorRow=%lld committedRow=0 "
                                 "carryRow=%d - KV-only scalar forward",
                                 step, (long long)repairPosition, (long long)(repairPosition - 1), carryRow_cpu);
                    } else if (mtpRepairBatchReady_cpu && repairRows_cpu <= config->mtpRepairBatchWidth) {
                        executeMtpRepairBatchCpu(specRowArgmax_cpu, repairRows_cpu, currentPosition);
                        DSP_DIAG(KV_CACHE,
                                 "MTP_PREFIX_REPAIR_BATCH step=%d predictorBase=%lld activeRows=%d "
                                 "carryRow=%d - one fixed-width K/V-only forward",
                                 step, (long long)currentPosition, repairRows_cpu, carryRow_cpu);
                    } else {
                        p0RepairActive = true;
                        for (int j = 0; j < repairRows_cpu; j++) {
                            LongType repairPosition = currentPosition + 1 + j;
                            setMtpTargetCarryCpu(
                                planOutputs[config->targetHiddenOutputIdx], j);
                            if (mtpRepairReady_cpu) {
                                executeMtpRepairCpu(specRowArgmax_cpu[j], repairPosition);
                            } else {
                                (void)executeMtpCpu(specRowArgmax_cpu[j], repairPosition, /*computeDraft=*/false);
                            }
                            DSP_DIAG(KV_CACHE,
                                     "MTP_PREFIX_REPAIR step=%d position=%lld committedRow=%d "
                                     "carryRow=%d — rewriting predictor KV row with target hidden",
                                     step, (long long)repairPosition, j, carryRow_cpu);
                        }
                        p0RepairActive = false;
                    }
                }
#else
                p0RepairActive = true;
                for (int j = 0; j + 1 < specConsumed_cpu; j++) {
                    LongType repairPosition = currentPosition + 1 + j;
                    setMtpTargetCarryCpu(
                        planOutputs[config->targetHiddenOutputIdx], j);
                    (void)executeMtpCpu(specRowArgmax_cpu[j], repairPosition, /*computeDraft=*/false);
                    DSP_DIAG(KV_CACHE,
                             "MTP_PREFIX_REPAIR step=%d position=%lld committedRow=%d "
                             "carryRow=%d — rewriting predictor KV row with target hidden",
                             step, (long long)repairPosition, j, carryRow_cpu);
                }
                p0RepairActive = false;
#endif

                // Remask the entire future predictor tail. Adaptive K may shrink,
                // so rows left unmasked by a wider prior proposal must not remain
                // visible in a later predictor call.
                const LongType retainedPredictorEnd_cpu =
                    currentPosition + static_cast<LongType>(specConsumed_cpu) - 1;
                if ((config->mtpCausalMaskExtIdx >= 0 || config->mtpRepairCausalMaskExtIdx >= 0)
                        && retainedPredictorEnd_cpu < mtpMaskLen_cpu) {
                    NDArray::preparePrimaryUse({config->mtpCausalMask}, {}, true);
                    BUILD_SINGLE_SELECTOR(config->mtpCausalMask->dataType(), maskCausalRangeCpu,
                                          (config->mtpCausalMask->buffer(), retainedPredictorEnd_cpu,
                                           mtpMaskLen_cpu, mtpMaskLen_cpu),
                                          SD_FLOAT_TYPES);
                    NDArray::registerPrimaryUse({config->mtpCausalMask}, {});
                }

                setMtpTargetCarryCpu(planOutputs[config->targetHiddenOutputIdx], carryRow_cpu);
                // Pending-input publication (packet P2): nextMtpPosition_cpu is
                // the next pending TARGET token position; its predictor row is
                // nextMtpPosition_cpu - 1 (rope = slot = row). The token itself
                // stays specRowArgmax_cpu[carryRow_cpu] (the finalized emission).
                const LongType nextPredictorRow_cpu = nextMtpPosition_cpu - 1;
                config->mtpPositionOffset->p(0, nextPredictorRow_cpu);
                config->mtpCachePosition->p(0, nextPredictorRow_cpu);
                if (proposedCount_cpu > 0) {
                    config->mtpInputIds->p(0, specRowArgmax_cpu[carryRow_cpu]);
                }
            }
            totalSpeculativeProposed += proposedCount_cpu;
            // Accepted drafts ACTUALLY EMITTED: count each
            // emitted token that still equals its draft. A scalar refresh that
            // flipped row 0 away from its draft means that draft was not emitted.
            int acceptedEmitted_cpu = 0;
            for (int i = 0; i < acceptedDrafts && i < n; i++) {
                if (rowArgmax[i] == draftIds_cpu[i]) acceptedEmitted_cpu++;
            }
            totalSpeculativeAccepted += acceptedEmitted_cpu;
            speculativeStepCount++;
            REQUIRE_TRUE(specConsumed_cpu > 0, 0,
                         "autoregressive_decode: speculative consume committed zero rows "
                         "with proposedCount=%d at step %d", proposedCount_cpu, step);

            // Gated diagnostic event: mirrors the CUDA helper's SPEC_STEP event.
            DSP_DIAG(KV_CACHE,
                     "SPEC_STEP step=%d basePos=%lld proposed=%d accepted=%d "
                     "draft=[%lld,%lld,%lld,%lld] argmaxRaw=[%lld,%lld,%lld,%lld,%lld]",
                     step, (long long)currentPosition, proposedCount_cpu, acceptedDrafts,
                     (long long)draftIds_cpu[0], (long long)draftIds_cpu[1],
                     (long long)draftIds_cpu[2], (long long)draftIds_cpu[3],
                     (long long)rowArgmax[0], (long long)rowArgmax[1],
                     (long long)rowArgmax[2], (long long)rowArgmax[3],
                     (long long)rowArgmax[4]);

            // ── Store accepted tokens ──────────────────────────────────────────
            bool shouldStop = specShouldStop_cpu;
            const int storedCount = decode::commitTokenPrefix(
                config, rowArgmax, n, maxNewTokens, tokensGenerated,
                [&](int outputIndex, int, LongType token) { generatedTokenIds->p(outputIndex, token); });
            if (pleWindowMode_cpu) {
                advanceCpuPleHistory(storedCount);
            }

            // ── Advance currentPosition by storedCount ──────────────────────────
            {
                std::vector<NDArray*> specHostMaskWrites;
                if (!attnMaskAliasesCausal && attentionMask != nullptr)
                    specHostMaskWrites.push_back(attentionMask);
                if (causalMask != nullptr)
                    specHostMaskWrites.push_back(causalMask);
                const bool terminalWindowMask =
                    (shouldStop || tokensGenerated >= callStopTokens) && useWindowSubstrate;
                if (terminalWindowMask && config->windowGridMask != nullptr)
                    specHostMaskWrites.push_back(config->windowGridMask);
                NDArray::preparePrimaryUse(specHostMaskWrites, {}, true);
                decode::advancePositions(storedCount, currentPosition, config->planOwnsKvScatter,
                    [&](const decode::PositionUpdate& position) {
                    const LongType kvJust = position.written;

                    // Unmask attention mask for kvJust (skipped when it aliases the
                    // additive causal mask — see attnMaskAliasesCausal).
                    if (!attnMaskAliasesCausal && kvJust >= 0 && kvJust < maxKvLen) {
                        BUILD_SINGLE_SELECTOR(attentionMask->dataType(), updateAttentionMaskCpu,
                                              (attentionMask->buffer(), kvJust, maxKvLen),
                                              SD_COMMON_TYPES);
                    }
                    // Unmask causal mask
                    {
                        const LongType cmPos = position.causal;
                        if (causalMask != nullptr && cmPos >= 0 && cmPos < causalMaskLen) {
                            BUILD_SINGLE_SELECTOR(causalMask->dataType(), updateCausalMaskCpu,
                                                  (causalMask->buffer(), cmPos, causalMaskLen),
                                                  SD_FLOAT_TYPES);
                        }
                    }
                    });
                // Publish the committed KV prefix on terminal window rows, rather
                // than leaving the speculative verification suffix visible.
                if (terminalWindowMask && config->windowGridMask != nullptr) {
                    publishCommittedWindowPrefixCpu(config->windowGridMask, currentPosition);
                }
                NDArray::registerPrimaryUse(specHostMaskWrites, {});
            }

            // ── Update n-gram tables from the verified emission sequence ─────────
            if (useNgram_cpu) {
                decode::learnNgramTokens(rowArgmax, storedCount, specPreviousToken_cpu,
                    specCurrentToken_cpu, ngramTable_cpu, trigramTable_cpu,
                    [](int, LongType, LongType, LongType) {});
            }

            LongType nextTokenId = rowArgmax[storedCount - 1];

            // Restore activeWindow to 1 for next step (will be set fresh by proposal)
            config->activeWindow = 1;

            decode::recordStep(loopStep, tokensGenerated, stepTimesMs, stepTokenCounts);

            // Publish the pending final token and positions even on termination.
            // ── Step 6: Embedding lookup for next step ─────────────────────────
            if (config->embeddingsExtIdx >= 0) {
                REQUIRE_TRUE(nextTokenId >= 0 && nextTokenId < vocabSize, 0,
                             "autoregressive_decode speculative CPU: nextTokenId=%lld out of range at step %d.",
                             (long long)nextTokenId, step);
                gatherEmbeddingForToken(embeddingTable, nextTokenId, decodeEmbedding, context);
            }
            positionIds->p(0, currentPosition);
            inputIds->p(0, nextTokenId);

            decode::publishPositionScalars(config, extInputs, numExtInputs, currentPosition,
                [](NDArray* scalar, LongType value) { scalar->p(0, value); });

            // Tokens committed here bypassed the session sampler: its
            // device-resident penalty counts must be reseeded from the
            // generated history on the next scalar step.
            if (decodeSampler) decodeSampler->invalidateHistory();

            return !shouldStop;  // finalized by the speculative path above; the non-speculative step below does not run
        }

        // ── Non-speculative decode step (W=1, or no proposals this step) ────
        // Restore activeWindow to 1 if the proposal stage above set it wider but produced no proposals.
        if (useSpeculative_cpu && proposedCount_cpu == 0) {
            config->activeWindow = 1;
        }

        // When W>1 the logits output has shape [1, W_max, vocab]; the greedy/sample
        // policy below samples from position 0 (first window slot) only -- the
        // speculative verification path above already handled the W>1 case directly
        // from its own logits view. When W=1 the slice is identical to the full
        // output (no overhead, no copy).
        NDArray* logitsForSample = logitsOutput;
        NDArray* logitsSlice = nullptr;  // owned by this scope if allocated
        if (useWindowSubstrate && logitsRank == 3 && logitsSeqLen > 1) {
            // Slice position 0: logitsOutput[0, 0, :] → keeps batch+vocab dims.
            // operator()(idx) flat format: {dim0Start,dim0End, dim1Start,dim1End, dim2Start,dim2End}
            std::vector<LongType> sliceIdx{0, 1, 0, 1, 0, logitsVocab};
            logitsSlice = (*logitsOutput)(sliceIdx, true);
            logitsForSample = logitsSlice;
        }

        const TokenSampleConfig stepSampleConfig = decode::scalarSampleConfig(
            config, resolvedDecodeBaseSeed, step, temperature, topK, topP, repPenalty, stopTokenIds);

        // Only sampling penalties read the token history, so the view of the tokens so far
        // (a new shape every step) is built only when the policy reads it.
        TokenSampleResult sampleResult;
        LongType nextTokenId = -1;
        // The bound is tokensGenerated, not step: a speculative step can commit
        // several tokens (ADR 0106 Phase 2), and generatedTokenIds is populated
        // by output slot (commitTokenPrefix's outputIndex), i.e. exactly
        // [0, tokensGenerated) — step and tokensGenerated only coincide when
        // every prior step in this call emitted exactly one token.
        const auto tBeforeSample = diagTiming ? decode::Clock::now() : decode::Clock::time_point{};
        if (decodeSampler) {
            // decodeSampler keeps its own penalty counts device-resident and
            // reads history only when it has to (re)seed them (decode_token_step.h),
            // so it always receives whatever history is available here.
            NDArray* tokensSoFar = tokensGenerated > 0
                ? (*generatedTokenIds)({0, tokensGenerated}, true) : inputIds;
            nextTokenId = decodeSampler->sample(logitsForSample, tokensSoFar,
                                                stepSampleConfig, step, &sampleResult);
            if (tokensSoFar != inputIds) delete tokensSoFar;
        } else {
            // Only sampling penalties read the token history, so the view of the
            // tokens so far (a new shape every step) is built only when the
            // policy reads it.
            NDArray* history = nullptr;
            if (tokenSamplePolicyReadsHistory(stepSampleConfig)) {
                history = tokensGenerated > 0
                    ? (*generatedTokenIds)({0, tokensGenerated}, true) : inputIds;
            }
            tokenSamplePolicy(logitsForSample, sampledToken, history,
                              stepSampleConfig, &sampleResult, context,
                              samplerCompilationPolicy);
            if (history != inputIds) delete history;
        }
        if (logitsSlice != nullptr) {
            delete logitsSlice;
            logitsSlice = nullptr;
        }

        if (!decodeSampler) nextTokenId = readSampledTokenId(sampledToken, context);
        scalarStepBatch.finish();
        const auto tAfterSample = diagTiming ? decode::Clock::now() : decode::Clock::time_point{};
        if (diagTiming && step < 12) {
            const auto ms = [](decode::Clock::time_point a, decode::Clock::time_point b) {
                return std::chrono::duration<double, std::milli>(b - a).count();
            };
            DSP_DIAG(TIMING,
                     "DECODE_STEP_TIMING step=%d prep_ms=%.3f plan_exec_ms=%.3f between_ms=%.3f sample_ms=%.3f total_so_far_ms=%.3f",
                     step, ms(loopStep.started, tStepBegin), ms(tStepBegin, tAfterPlan),
                     ms(tAfterPlan, tBeforeSample), ms(tBeforeSample, tAfterSample),
                     ms(loopStep.started, tAfterSample));
        }
        // Vulkan shares this host-controlled loop; token readback already
        // retired the preceding scatter/status publication. Poll only.
        if (plan->checkKvScatterStatus() != Status::OK) {
            const std::string detail = nestedPlanFailureDetail();
            REQUIRE_TRUE(false, 0, "%s [autoregressive_decode KV scatter step=%d]", detail.c_str(), step);
        }

        // NO-CANDIDATE TERMINAL (token_sample_semantics.h; same check and
        // placement as the CUDA scalar readback): token_sample yields
        // V = logitsVocab when every logit of the row is masked. Reject it before
        // ANY consumer - n-gram tables, MTP pending input, generated output,
        // callback, stop/repetition matchers, input_ids, embedding gather. The
        // bound is the LOGITS vocabulary: embeddingTable is a [1,1] dummy when
        // embeddingsExtIdx < 0, and the plan's in-graph gather does not
        // range-check under DSP.
        return decode::commitScalarStep(
            config, loopStep, nextTokenId, logitsVocab, tokensGenerated,
            stopMatcher, repetitionMatcher, stepTimesMs, stepTokenCounts,
            [&] {  // CPU/Vulkan: commit after sampling, before notification.

        // Gated diagnostic event: per-step record for the non-speculative path
        // (host reads only — this is the CPU helper). Mirrors the intent of the
        // CUDA SPEC_STEP event for the non-proposing path: shows position
        // bookkeeping and the selected token so W>1-vs-W=1 divergences can be
        // localized to a step.
        if (DSP_DIAG_ENABLED(KV_CACHE)) {
            LongType posOffV = -1, cachePosV = -1;
            if (config->positionOffsetExtIdx >= 0 && config->positionOffsetExtIdx < numExtInputs
                    && extInputs[config->positionOffsetExtIdx] != nullptr) {
                posOffV = extInputs[config->positionOffsetExtIdx]->e<LongType>(0);
            }
            if (config->cachePositionExtIdx >= 0 && config->cachePositionExtIdx < numExtInputs
                    && extInputs[config->cachePositionExtIdx] != nullptr) {
                cachePosV = extInputs[config->cachePositionExtIdx]->e<LongType>(0);
            }
            float l0 = 0, l1 = 0;
            if (logitsOutput != nullptr && logitsOutput->lengthOf() >= 2) {
                l0 = logitsOutput->e<float>(0);
                l1 = logitsOutput->e<float>(1);
            }
            DSP_DIAG(KV_CACHE,
                     "SCALAR_STEP step=%d pos=%lld posOff=%lld cachePos=%lld tok=%lld "
                     "repPen=%.3f l0=%.4f l1=%.4f",
                     step, (long long)currentPosition, (long long)posOffV, (long long)cachePosV,
                     (long long)nextTokenId, (double)repPenalty, l0, l1);
        }

        // ADR 0106 Phase 2: learn the verified scalar transition.
        if (useNgram_cpu) {
            decode::learnNgramTokens(&nextTokenId, 1, specPreviousToken_cpu,
                specCurrentToken_cpu, ngramTable_cpu, trigramTable_cpu,
                [](int, LongType, LongType, LongType) {});
        }
        // ── MTP MAINTENANCE + AUTHORITATIVE PUBLICATION (CPU mirror of the
        // CUDA epilogue) ──────────────────────────────────────────────────
        // This block runs whenever the non-speculative step above executed and
        // MTP metadata exists - i.e. whenever the proposing-path publication
        // block did NOT run. Two distinct cases:
        //   K=0 (useMtp_cpu false): no predictor forward ran for the just-
        //      consumed token, so MAINTENANCE must consume the SAVED pre-step
        //      pair - the pending token already in mtpInputIds at predictor
        //      row currentPosition - 1. Do NOT overwrite the token with
        //      nextTokenId: that is the NEWLY EMITTED token and would write
        //      the next token into the previous token's KV row (encoded-oracle
        //      signature: key 702 where 701 is required).
        //   K>0 with ZERO proposals (useMtp_cpu true, proposedCount_cpu == 0):
        //      the proposal stage already ran a predictor forward for the
        //      current row (executeMtpCpu with maxPropose_cpu == 0), which
        //      installed its RECURSIVE self-hidden as the carry - no second
        //      maintenance forward is needed, only the authoritative replace.
        //   In BOTH cases the PUBLICATION step is mandatory: refresh the
        //   carry from the target's hidden row 0 and publish the newly
        //   emitted token as the next pending input at row currentPosition
        //   (the split-call boundary defect: the old code updated only the
        //   token/scalars on this path, leaving the recursive self-hidden
        //   installed as the carry).
        // When drafting is ON and proposals WERE produced, the proposing
        // path's publication block already handled carry + pending input for
        // the committed prefix; nothing to do here.
        if (mtpMetadataReady_cpu && (!useMtp_cpu || proposedCount_cpu == 0)) {
            REQUIRE_TRUE(config->targetHiddenOutputIdx >= 0
                             && config->targetHiddenOutputIdx < numPlanOutputs
                             && planOutputs[config->targetHiddenOutputIdx] != nullptr,
                         0, "autoregressive_decode: target hidden output is unavailable for MTP");
            // 1. Maintenance consumes the saved pair (token untouched) - K=0
            //    only. With K>0 zero-proposal the predictor already executed
            //    the current row; only its carry needs replacing.
            if (!useMtp_cpu && currentPosition >= 1) {
#if !defined(SD_VULKAN)
                if (mtpRepairReady_cpu) {
                    executeMtpRepairCpu(config->mtpInputIds->e<LongType>(0), currentPosition,
                                        /*isMaintenance=*/true);
                } else {
                    config->mtpPositionOffset->p(0, currentPosition - 1);
                    config->mtpCachePosition->p(0, currentPosition - 1);
                    if (config->mtpCausalMaskExtIdx >= 0) {
                        NDArray::preparePrimaryUse({config->mtpCausalMask}, {}, true);
                        BUILD_SINGLE_SELECTOR(config->mtpCausalMask->dataType(), updateCausalMaskCpu,
                                              (config->mtpCausalMask->buffer(), currentPosition - 1,
                                               mtpMaskLen_cpu),
                                              SD_FLOAT_TYPES);
                        NDArray::registerPrimaryUse({config->mtpCausalMask}, {});
                    }
                    p0MaintenanceActive = true;
                    (void)executeMtpCpu(config->mtpInputIds->e<LongType>(0), currentPosition,
                                        /*computeDraft=*/false);
                    p0MaintenanceActive = false;
                }
#else
                config->mtpPositionOffset->p(0, currentPosition - 1);
                config->mtpCachePosition->p(0, currentPosition - 1);
                if (config->mtpCausalMaskExtIdx >= 0) {
                    NDArray::preparePrimaryUse({config->mtpCausalMask}, {}, true);
                    BUILD_SINGLE_SELECTOR(config->mtpCausalMask->dataType(), updateCausalMaskCpu,
                                          (config->mtpCausalMask->buffer(), currentPosition - 1,
                                           mtpMaskLen_cpu),
                                          SD_FLOAT_TYPES);
                    NDArray::registerPrimaryUse({config->mtpCausalMask}, {});
                }
                p0MaintenanceActive = true;
                (void)executeMtpCpu(config->mtpInputIds->e<LongType>(0), currentPosition,
                                    /*computeDraft=*/false);
                p0MaintenanceActive = false;
#endif
            }
            // 2. Authoritative publication: target-conditioned carry + newly
            //    emitted pending token at row currentPosition.
            setMtpTargetCarryCpu(planOutputs[config->targetHiddenOutputIdx], 0);
            config->mtpInputIds->p(0, nextTokenId);
            config->mtpPositionOffset->p(0, currentPosition);
            config->mtpCachePosition->p(0, currentPosition);
        }

        // Store in output and notify the reusable session layer. The callback
        // never owns decoder buffers and cannot interrupt a partially committed
        // step; cancellation is observed at the next loop boundary.
        writeGeneratedToken(generatedTokenIds, tokensGenerated, nextTokenId, context);
        tokensGenerated++;
            }, [&] {
        if (step < 10 && env_isVerbose()) {
          sd_debug("CPU_DECODE_STEP[%d/%d]: nextTokenId=%lld currentPosition=%lld stopTokenCount=%d\n",
                    step, maxNewTokens, (long long)nextTokenId, (long long)currentPosition,
                    (int)stopTokenIds.size());
        }

            }, [&](decode::Clock::time_point) {  // Non-terminal backend continuation.
        // ── Step 5: KV scatter — copy present KV into static buffers ──
        if (!config->planOwnsKvScatter &&
            config->kvOutputIndices != nullptr && staticKvBuffers != nullptr && numKvPairs > 0) {
            std::vector<KvScatterEntry> entries(2 * numKvPairs);
            for (int kv = 0; kv < 2 * numKvPairs; kv++) {
                int kvOutIdx = config->kvOutputIndices[kv];
                REQUIRE_TRUE(kvOutIdx >= 0 && kvOutIdx < numPlanOutputs, 0,
                             "autoregressive_decode: KV output index %d out of range [0,%d) "
                             "at step %d kv=%d",
                             kvOutIdx, numPlanOutputs, step, kv);
                NDArray* presentKv = planOutputs[kvOutIdx];
                NDArray* staticBuf = staticKvBuffers[kv];
                REQUIRE_TRUE(presentKv != nullptr, 0,
                             "autoregressive_decode: KV output[%d] (planOutput[%d]) is null "
                             "at step %d — plan did not produce this output.",
                             kv, kvOutIdx, step);
                REQUIRE_TRUE(staticBuf != nullptr, 0,
                             "autoregressive_decode: static KV buffer[%d] is null at step %d.",
                             kv, step);
                REQUIRE_TRUE(presentKv->buffer() != nullptr, 0,
                             "autoregressive_decode: KV output[%d] has null host buffer "
                             "at step %d — stale or uninitialized output.",
                             kv, step);
                REQUIRE_TRUE(staticBuf->buffer() != nullptr, 0,
                             "autoregressive_decode: static KV[%d] has null host buffer "
                             "at step %d — buffer was freed or never allocated.",
                             kv, step);

                entries[kv].srcPtr = presentKv->buffer();
                entries[kv].dstPtr = staticBuf->buffer();
                entries[kv].heads = presentKv->sizeAt(1);
                entries[kv].srcSeqLen = presentKv->sizeAt(2);
                entries[kv].dstSeqLen = staticBuf->sizeAt(2);
                entries[kv].dim = presentKv->sizeAt(3);
                entries[kv].lastPos = presentKv->sizeAt(2) - 1;
                entries[kv].cachePos = currentPosition;
            }

            REQUIRE_TRUE(staticKvBuffers[0] != nullptr, 0,
                         "autoregressive_decode: staticKvBuffers[0] is null at step %d — "
                         "cannot determine KV data type for scatter.",
                         step);
            kvScatterBatched(entries.data(), 2 * numKvPairs,
                             staticKvBuffers[0]->dataType(), context);

        }

        // ── Step 6: Embedding lookup for next token ──
        // Only perform embedding lookup if we have an embeddings ext input to update.
        // In single-model mode (embeddingsExtIdx == -1), the model handles its own
        // embedding lookup internally, so we skip this step.
        if (config->embeddingsExtIdx >= 0) {
            REQUIRE_TRUE(nextTokenId >= 0 && nextTokenId < vocabSize, 0,
                         "autoregressive_decode: nextTokenId=%lld out of range [0,%lld) at step %d. "
                         "Argmax/sampling returned an invalid token ID.",
                         (long long)nextTokenId, (long long)vocabSize, step);
#if !defined(SD_VULKAN)
            REQUIRE_TRUE(embeddingTable->buffer() != nullptr, 0,
                         "autoregressive_decode: embeddingTable host buffer is null at step %d.",
                         step);
            REQUIRE_TRUE(decodeEmbedding->buffer() != nullptr, 0,
                         "autoregressive_decode: decodeEmbedding host buffer is null at step %d.",
                         step);
#endif
            gatherEmbeddingForToken(embeddingTable, nextTokenId, decodeEmbedding, context);
        }

        // ── Advance position BEFORE updating mask/posIds for the next step ──
        const auto position = decode::advancePosition(currentPosition, config->planOwnsKvScatter);

        // ── Step 7: Update input buffers for next step ──
        const LongType kvJustWritten = position.written;
        // Host writes through buffer() below: bracket them with the primary-use
        // contract (no-op on CPU) so the syncToDevice calls at the end of this
        // step actually upload them; without the host-write tick the device
        // copy stayed "actual" and never received the unmasked positions.
        const LongType causalMaskUnmaskPos = position.causal;
        const LongType attnReformatUnmaskPos = kvJustWritten;
        std::vector<NDArray*> hostMaskWrites;
        if (!attnMaskAliasesCausal && kvJustWritten >= 0 && kvJustWritten < maxKvLen)
            hostMaskWrites.push_back(attentionMask);
        if (causalMask != nullptr && causalMaskUnmaskPos >= 0 && causalMaskUnmaskPos < causalMaskLen)
            hostMaskWrites.push_back(causalMask);
        if (attnMaskReformat != nullptr && attnReformatUnmaskPos >= 0 && attnReformatUnmaskPos < attnMaskReformatLen)
            hostMaskWrites.push_back(attnMaskReformat);
        // The token budget is exhausted: this continuation is the terminal
        // publication, so the window mask must expose only the committed prefix
        // (the proposing path's terminal rule; a budget of one never proposes).
        const bool budgetTerminal = useWindowSubstrate && tokensGenerated >= callStopTokens && config->windowGridMask != nullptr;
        if (budgetTerminal) hostMaskWrites.push_back(config->windowGridMask);
        NDArray::preparePrimaryUse(hostMaskWrites, {}, true);
        // 0/1 unmask skipped when the attention mask aliases the additive causal
        // mask (see attnMaskAliasesCausal).
        if (!attnMaskAliasesCausal && kvJustWritten >= 0 && kvJustWritten < maxKvLen) {
            BUILD_SINGLE_SELECTOR(attentionMask->dataType(), updateAttentionMaskCpu,
                                  (attentionMask->buffer(), kvJustWritten, maxKvLen),
                                  SD_COMMON_TYPES);
        }

        // Causal mask: for ONNX/external-scatter (planOwnsKvScatter == false), unmask
        // currentPosition (the NEXT write slot), matching Java's advance-one-ahead pattern.
        // For GGUF (planOwnsKvScatter == true), unmask kvJustWritten.
        {
            if (causalMask != nullptr && causalMaskUnmaskPos >= 0 && causalMaskUnmaskPos < causalMaskLen) {
                BUILD_SINGLE_SELECTOR(causalMask->dataType(), updateCausalMaskCpu,
                                      (causalMask->buffer(), causalMaskUnmaskPos, causalMaskLen),
                                      SD_FLOAT_TYPES);
            }

            if (attnMaskReformat != nullptr && attnReformatUnmaskPos >= 0 && attnReformatUnmaskPos < attnMaskReformatLen) {
                BUILD_SINGLE_SELECTOR(attnMaskReformat->dataType(), updateCausalMaskCpu,
                                      (attnMaskReformat->buffer(), attnReformatUnmaskPos, attnMaskReformatLen),
                                      SD_FLOAT_TYPES);
            }
        }
        if (budgetTerminal) publishCommittedWindowPrefixCpu(config->windowGridMask, currentPosition);
        NDArray::registerPrimaryUse(hostMaskWrites, {});

        // On Vulkan steady-state replay, performPreReplaySync / ensureAndSyncStagingBuffers
        // uploads host-dirty scalars and causalMask deltas directly from primary() into the
        // plan's staging buffers inside the next step's single ScopedVulkanDeferredStepBatch.
        // Avoiding eager per-scalar syncToDevice() here eliminates 4-5 redundant vkQueueSubmits
        // and full 8KB causalMask H2D copies between decode steps.
        const bool deferVulkanSyncToStaging =
#if defined(SD_VULKAN)
            (!useWindowSubstrate && plan != nullptr && plan->getPlanPhase() == graph::PlanPhase::REPLAYING);
#else
            false;
#endif

        if (pleWindowMode_cpu) {
            advanceCpuPleHistory(1);
        }

        // Update position_ids
        writeHostInt64ElementNoSync(positionIds, 0, currentPosition);

        // Update input_ids
        writeHostInt64ElementNoSync(inputIds, 0, nextTokenId);

        // Update PLE n-gram hash indices in lockstep with input_ids (matches PleNgramHasher.java)
        if (pleNgramArr != nullptr && !pleWindowMode_cpu) {
            const int ngramSize = config->pleNgramSize;
            const int headsPerNgram = config->pleHeadsPerNgram;
            const int nPrev = ngramSize - 1;
            const LongType eosTok = config->pleEosTokenId;
            LongType ctx[AutoregressiveDecodeConfig::PLE_MAX_NGRAM_SIZE];
            ctx[0] = nextTokenId;
            bool cut = false;
            for (int s = 1; s < ngramSize; ++s) {
                const LongType prevTok = cut ? static_cast<LongType>(-1) : cpuPleHistory[static_cast<size_t>(nPrev - s)];
                cut = cut || prevTok < 0 || prevTok == eosTok;
                ctx[s] = cut ? eosTok : prevTok;
            }
            auto* pleOut = pleNgramArr->bufferAsT<LongType>();
            for (int n = 2; n <= ngramSize; ++n) {
                uint64_t mixed = static_cast<uint64_t>(ctx[0]) * static_cast<uint64_t>(config->pleMultipliers[0]);
                for (int j = 1; j < n; ++j) {
                    mixed ^= static_cast<uint64_t>(ctx[j]) * static_cast<uint64_t>(config->pleMultipliers[j]);
                }
                const int headBase = (n - 2) * headsPerNgram;
                for (int g = 0; g < headsPerNgram; ++g) {
                    const int h = headBase + g;
                    const uint64_t vocab = static_cast<uint64_t>(config->pleHeadVocabSizes[h]);
                    pleOut[h] = static_cast<LongType>(mixed % vocab) + config->pleHeadOffsets[h];
                }
            }
            for (int i = 0; i + 1 < nPrev; ++i) {
                cpuPleHistory[static_cast<size_t>(i)] = cpuPleHistory[static_cast<size_t>(i + 1)];
            }
            if (nPrev > 0) {
                cpuPleHistory[static_cast<size_t>(nPrev - 1)] = nextTokenId;
            }
            pleNgramArr->tickWriteHost();
            if (!deferVulkanSyncToStaging) {
                pleNgramArr->syncToDevice();
            }
        }

        // ── Update in-graph KV cache scalars (GGUF pattern) ──
        // position_offset and cache_position are scalar ext inputs that the
        // attention op reads for RoPE position and KV write position.
        decode::publishPositionScalars(config, extInputs, numExtInputs, currentPosition,
            [deferVulkanSyncToStaging](NDArray* scalar, LongType value) {
                writeHostInt64ElementNoSync(scalar, 0, value);
                if (!deferVulkanSyncToStaging) {
                    scalar->syncToDevice();
                }
            });

        // ── Sync mutable inputs to device ──────────────────────────────────
        // Steps 6-7 wrote to the CPU host buffers. On CUDA, the plan reads from
        // GPU device buffers. Without graph capture (e.g. TRITON_NO_GC), there is
        // no captured H2D memcpy node, so we must sync explicitly. On CPU this is
        // a no-op.
        if (config->embeddingsExtIdx >= 0) {
            decodeEmbedding->syncToDevice();
        }
        if (useWindowSubstrate) {
            if (config->windowGridMask != nullptr) {
                config->windowGridMask->syncToDevice();
            }
            if (config->windowPositionGrid != nullptr) {
                config->windowPositionGrid->syncToDevice();
            }
        } else if (!deferVulkanSyncToStaging) {
            attentionMask->syncToDevice();
            positionIds->syncToDevice();
        }
        if (!deferVulkanSyncToStaging) {
            inputIds->syncToDevice();
            if (causalMask != nullptr) {
                causalMask->syncToDevice();
            }
            if (attnMaskReformat != nullptr) {
                attnMaskReformat->syncToDevice();
            }
        }
        for (int kv = 0; kv < 2 * numKvPairs; kv++) {
            if (staticKvBuffers != nullptr && staticKvBuffers[kv] != nullptr) {
                staticKvBuffers[kv]->syncToDevice();
            }
        }
            });
    }, [&] { settledSteps.close(stepTimesMs.size()); });

    // Draft model: rows of committed tokens the last window never forwarded. A continuation call prefills nothing
    // for the draft, so [0, currentPosition) must be valid when this call returns.
    if (useDraft_cpu) {
        draftKvEnd_cpu = std::min(draftKvEnd_cpu, currentPosition);
        while (draftKvEnd_cpu < currentPosition) {
            (void)executeDraftCpu(committedTokenAt_cpu(draftKvEnd_cpu), draftKvEnd_cpu);
            draftKvEnd_cpu++;
        }
    }

    // ── Write token count ──
    tokenCount->p(0, static_cast<LongType>(tokensGenerated));

    // ── Compute timing stats ──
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

    // ── Cleanup internal allocations ──
    // Free the deep pre-verification recurrent snapshots (owned scratch NDArrays
    // captured before each verification execution; never alias the live ext
    // inputs, see the stateSnapshotArrays_cpu declaration above).
    for (size_t s = 0; s < stateSnapshotArrays_cpu.size(); ++s) {
        if (stateSnapshotArrays_cpu[s] != nullptr) {
            delete stateSnapshotArrays_cpu[s];
            stateSnapshotArrays_cpu[s] = nullptr;
        }
    }
    stateSnapshotArrays_cpu.clear();
    stateSnapshotExtIdx_cpu.clear();
    delete sampledToken;
    if (internalMask != nullptr) {
        delete internalMask;
    }
    if (internalPosIds != nullptr) {
        delete internalPosIds;
    }
    DSP_DIAG(KV_CACHE,
             "MTP_P0_CPU finalized=%lld proposals=%lld accepted=%lld steps=%d "
             "targetVerify=%d reruns=%d shortened=%d predictorProposal=%d "
             "predictorRepair=%d predictorMaintenance=%d repairLmHead=%d "
             "snapshotBytes=%llu restoreBytes=%llu stateCommitBytes=%llu "
             "checkpointSelectCommits=%d checkpointSelectFallbacks=%d "
             "checkpointSelectBytes=%llu",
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
             (unsigned long long)p0.checkpointSelectBytes);
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd
