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

#ifndef LIBND4J_KV_CACHE_QUANTIZE_H
#define LIBND4J_KV_CACHE_QUANTIZE_H

#include <array/NDArray.h>
#include <execution/LaunchContext.h>
#include <math/templatemath.h>
#include <ops/declarable/helpers/per_token_quant.h>
#include <system/common.h>

namespace sd {
namespace ops {
namespace helpers {

// Quantization format enum
enum class KVQuantFormat : int {
    INT8 = 0,
    FP8_E4M3 = 1,
    FP8_E5M2 = 2,
    INT4 = 3
};

// What kvResolveFp8Format returns for the two formats that are not FP8: the symmetric INT8 codes and INT4's packed
// nibbles. An FP8 format resolves to its non-negative per_token_quant.h FP8_QUANT_FORMAT_* id, so a resolved value is
// exactly one of KV_RESOLVED_INT8, KV_RESOLVED_INT4 or an FP8 id (>= 0), and a reader branches on all three.
static constexpr int KV_RESOLVED_INT8 = -1;
static constexpr int KV_RESOLVED_INT4 = -2;

// The resolved code format (KV_RESOLVED_INT8, KV_RESOLVED_INT4 or the per_token_quant.h FP8_QUANT_FORMAT_* id) that a KV
// quantFormat stores. The quantised-KV readers and writers behind dot_product_attention_v2 (the in-place quantised write,
// the fused quantised GQA decode on CPU and CUDA, the masked/dropout route) take this resolved value, so INT8 and both
// FP8 formats are encoded and decoded by the one definition of per_token_quant.h and INT4 by the packed-nibble helpers
// below. An unknown quantFormat is a layout those readers do not decode: it throws here instead of being read as INT8.
inline int kvResolveFp8Format(int quantFormat, const char* caller) {
    switch (static_cast<KVQuantFormat>(quantFormat)) {
        case KVQuantFormat::INT8:
            return KV_RESOLVED_INT8;
        case KVQuantFormat::FP8_E4M3:
            return FP8_QUANT_FORMAT_E4M3;
        case KVQuantFormat::FP8_E5M2:
            return FP8_QUANT_FORMAT_E5M2;
        case KVQuantFormat::INT4:
            return KV_RESOLVED_INT4;
        default:
            break;
    }
    THROW_EXCEPTION_FORMATTED(
        "%s: the quantised KV readers decode KV quantization format INT8 (0), FP8_E4M3 (1), FP8_E5M2 (2) or INT4 (3), "
        "got %i",
        caller, quantFormat);
    return KV_RESOLVED_INT8;
}

// INT8 folds a row's FLOAT32 scale into the dot product (K) and the softmax weight (V). FP8 and INT4 decode every element
// as decode(code) * rowScale (one product, as kvCacheDequantize computes it) and run the float attention math on those
// values, so a reader that has to stage the V row scale next to the codes does so for them.
SD_HOST_DEVICE SD_INLINE bool kvFoldsRowScale(const int resolvedFormat) {
    return resolvedFormat == KV_RESOLVED_INT8;
}

// The code bytes of one quantised row of rowLen elements: one byte per element for INT8 and both FP8 formats,
// ceil(rowLen / 2) packed bytes for INT4. resolvedFormat is kvResolveFp8Format's result.
SD_HOST_DEVICE SD_INLINE LongType kvRowCodeBytes(const int resolvedFormat, const LongType rowLen) {
    return resolvedFormat == KV_RESOLVED_INT4 ? (rowLen + 1) / 2 : rowLen;
}

// The width of one quantised row: its code bytes, plus the 4 bytes of its FLOAT32 scale when the scale is row-inline.
// This is the ONE definition of the last dimension of a quantised KV tensor (kv_cache_quantize's output, the
// dot_product_attention_v2 caches, every reader and writer); a row of an INT4 cache is half as wide as one of an INT8
// cache.
SD_HOST_DEVICE SD_INLINE LongType kvQuantizedRowWidth(const int resolvedFormat, const LongType rowLen,
                                                      const bool inlineScale) {
    return kvRowCodeBytes(resolvedFormat, rowLen) + (inlineScale ? 4 : 0);
}

// kvCacheQuantize/kvCacheDequantize quantize rows that run along the LAST dimension. Every operand
// is addressed through its own shape and strides (any order, any view): row r is TAD r along the
// last dimension, TADs being enumerated in C order over the leading dimensions, and its FLOAT32
// scale is the C-order element r of the scales array. A row of rowLen elements is stored in
// codeBytes = kvRowCodeBytes(...) bytes:
//   INT8/FP8: codeBytes = rowLen, one code byte per element.
//   INT4:     codeBytes = ceil(rowLen / 2), the ONE compact layout of every INT4 cache: element pair (2j, 2j + 1) of a
//             row packs into byte j of the same row (low nibble = even element, high nibble = odd element, each
//             holding its code + 8); an odd rowLen leaves the last byte's high nibble holding code 0 (stored as 8).
//             There is no padding or zero tail, so an INT4 row takes half the bytes of an INT8 row, and every row
//             starts at its own logical row: any slice of the tensor along the leading dimensions is itself a valid
//             INT4 tensor.
//   SEPARATE SCALES (scales != nullptr): quantized is [leading..., codeBytes].
//   ROW-INLINE (scales == nullptr): quantized is [leading..., codeBytes + 4] with a unit last-dimension stride;
//             the 4 bytes [codeBytes, codeBytes + 4) of each row hold its scale, right after the code bytes (an
//             INT4 row's scale is at byte ceil(rowLen / 2)). One code definition serves both scale layouts.
// An INT4 quantised row does not determine its rowLen (ceil(rowLen / 2) is shared by 2k - 1 and 2k), so
// kvCacheDequantize reads rowLen off its output [..., rowLen] and the caller states it.
SD_LIB_HIDDEN void kvCacheQuantize(
    NDArray* input,       // float KV data [..., rowLen]
    NDArray* quantized,   // output quantized data [..., codeBytes] or [..., codeBytes + 4] row-inline
    NDArray* scales,      // output FLOAT32 per-row scales, numRows elements; nullptr = row-inline
    int quantFormat,      // KVQuantFormat
    LaunchContext* context = nullptr);

SD_LIB_HIDDEN void kvCacheDequantize(
    NDArray* quantized,   // quantized data [..., codeBytes] or [..., codeBytes + 4] row-inline
    NDArray* scales,      // FLOAT32 per-row scales, numRows elements; nullptr = row-inline
    NDArray* output,      // float output [..., rowLen]
    int quantFormat,
    LaunchContext* context = nullptr);

// kvCacheDequantize's operand contract, checked identically by the CPU and CUDA helpers for every format: quantized has
// the output's rank and leading dimensions and a last dimension of kvQuantizedRowWidth(format, output rowLen,
// row-inline) - the output's own rowLen for INT8/FP8 and ceil(rowLen / 2) for INT4, plus 4 row-inline - with, row-inline,
// a unit last-dimension stride, so each row's scale bytes follow its code bytes exactly as kvCacheQuantize writes them.
inline void kvValidateDequantizeShapes(NDArray* quantized, NDArray* scales, NDArray* output, const int resolvedFormat) {
    if (quantized->rankOf() != output->rankOf() || output->rankOf() < 1) {
        THROW_EXCEPTION("kvCacheDequantize: the quantized data must have the output's rank (>= 1)");
    }
    for (int dim = 0; dim < output->rankOf() - 1; ++dim) {
        if (quantized->sizeAt(dim) != output->sizeAt(dim)) {
            THROW_EXCEPTION("kvCacheDequantize: the quantized data must share the output's leading dimensions");
        }
    }
    const bool inlineScale = scales == nullptr;
    const LongType expectedWidth = kvQuantizedRowWidth(resolvedFormat, output->sizeAt(-1), inlineScale);
    if (quantized->sizeAt(-1) != expectedWidth) {
        THROW_EXCEPTION_FORMATTED(
            "kvCacheDequantize: %s quantized rows must be %lld bytes wide for an output row of %lld elements, got %lld",
            inlineScale ? "row-inline" : "separate-scale", static_cast<long long>(expectedWidth),
            static_cast<long long>(output->sizeAt(-1)), static_cast<long long>(quantized->sizeAt(-1)));
    }
    if (inlineScale && quantized->lengthOf() > 0 && quantized->strideAt(-1) != 1) {
        THROW_EXCEPTION("kvCacheDequantize: row-inline quantized data must have a unit last-dimension stride");
    }
}

// Offset of row `row`'s scale: the C-order element `row` of the scales array, through its strides.
SD_HOST_DEVICE SD_INLINE LongType kvRowScaleOffset(const LongType* scalesShapeInfo, const LongType row) {
    LongType coords[SD_MAX_RANK];
    const LongType scalesRank = shape::rank(scalesShapeInfo);
    INDEX2COORDS(row, scalesRank, shape::shapeOf(scalesShapeInfo), coords);
    LongType offset;
    COORDS2INDEX(scalesRank, shape::stride(scalesShapeInfo), coords, offset);
    return offset;
}

// INT4 value of an already-scaled element: clamp to the symmetric range [-7, 7] and round half to
// even, as INT8 quantization does. Shared by the CPU and CUDA kernels so both backends pack the
// same nibbles.
template <typename AccT>
SD_HOST_DEVICE SD_INLINE int kvQuantizeInt4Value(AccT val) {
    val = sd::math::sd_max<AccT>(static_cast<AccT>(-7), sd::math::sd_min<AccT>(static_cast<AccT>(7), val));
    return sd::sd_cast<AccT, int>(sd::math::sd_rint<AccT, AccT>(val));
}

// The INT4 scale of a row whose absolute maximum is absMax: absMax / 7, or 1 for an all-zero row. It is stored as
// FLOAT32, so every element is quantized against the stored value. One definition for kvCacheQuantize and the in-place
// quantised write on both backends.
template <typename AccT>
SD_HOST_DEVICE SD_INLINE float kvInt4ScaleFromAbsMax(const AccT absMax) {
    const float scale = static_cast<float>(absMax / static_cast<AccT>(7));
    return scale == 0.0f ? 1.0f : scale;
}

// The packed-nibble INT4 codes (layout above) in ONE place, shared by kvCacheQuantize, kvCacheDequantize, the in-place
// quantised write and the quantised attention readers on CPU and CUDA: element 2j of a row is the low nibble of byte j
// and element 2j + 1 its high nibble, each holding its code + 8 (codes are -7..7 as kvQuantizeInt4Value clamps them).

// The byte of an element pair: the code of the even element in the low nibble, that of the odd element in the high one.
SD_HOST_DEVICE SD_INLINE uint8_t kvPackInt4(const int evenCode, const int oddCode) {
    return static_cast<uint8_t>(((evenCode + 8) & 0x0F) | (((oddCode + 8) & 0x0F) << 4));
}

// The code (-8..7) held by the low (even element) or high (odd element) nibble of a packed byte.
SD_HOST_DEVICE SD_INLINE int kvUnpackInt4(const uint8_t packed, const bool odd) {
    return static_cast<int>((odd ? (packed >> 4) : packed) & 0x0F) - 8;
}

// The code of element `element` of a packed row whose byte j is row[j * byteStride].
template <typename ByteT>
SD_HOST_DEVICE SD_INLINE int kvInt4Code(const ByteT* row, const LongType byteStride, const LongType element) {
    return kvUnpackInt4(static_cast<uint8_t>(row[(element >> 1) * byteStride]), (element & 1) != 0);
}

// decode(code) * scale in AccT: the one product kvCacheDequantize writes for an INT4 element, so the attention readers
// see exactly the values that helper produces (reproducible:: pins the rounding of the product on every backend, as
// dequantizeFp8 does for the FP8 codes).
template <typename AccT>
SD_HOST_DEVICE SD_INLINE AccT kvDequantizeInt4(const int code, const float scale) {
    return reproducible::multiply<AccT>(static_cast<AccT>(code), static_cast<AccT>(scale));
}

/**
 * V2 quantised-on-write helper: append the window of W >= 1 decode-step K or V vectors (W = 1 for a plain decode step,
 * K + 1 for a speculative verify window) into a fixed-allocation INT8 cache buffer and write the per-token-per-head
 * scales.
 *
 * Called once per attention layer per decode step (inside dot_product_attention_v2 on the
 * QUANTIZED path). CUDA-graph safe: all pointer addresses are stable; the scatter position is
 * read from device-side cachePosPtr at kernel runtime (same pattern as kvInPlaceWriteBSHD).
 *
 * Layout contract (codeBytes = headDim for INT8/FP8, ceil(headDim / 2) for INT4):
 *   newKv      : T       [batch, W,        kvHeads, headDim]  — current-window K or V, any float type
 *   quantCache : INT8    [batch, maxKvLen, kvHeads, codeBytes + 4] — row-inline, scale in the last 4 bytes
 *              | INT8    [batch, maxKvLen, kvHeads, codeBytes]     — with a separate scaleCache
 *   scaleCache : FLOAT32 [batch, maxKvLen, kvHeads] or nullptr for row-inline
 *   cachePosPtr: int64 position of the FIRST window row (device-resident on CUDA, host on CPU); window row w is
 *                written at cachePos + w, and a row outside [0, maxKvLen) writes nothing (the other rows of the window
 *                still do)
 *
 * quantFormat (a KVQuantFormat) names the codes of the cache bytes: INT8 (the default) is the symmetric
 * absmax / 127 code; FP8_E4M3 / FP8_E5M2 are the real FP8 bytes of kv_cache_quantize (scale = absmax /
 * FP8_MAX, round-to-nearest-even saturating encode of x / scale, per_token_quant.h); INT4 is the compact packed-nibble
 * code of kv_cache_quantize (scale = absmax / 7, two codes per byte, ceil(headDim / 2) bytes per row), so every row
 * written here is byte-identical to the same row of kv_cache_quantize, whatever W is. The layout (row-inline
 * codeBytes + 4, or separate scales) is the same for all four. Any other format (unknown) throws.
 *
 * Per-row (per KV head, per window row) absmax in AccT (FLOAT32 for FP8) + code scatter + scale scatter. Every operand
 * is addressed through its own strides. Every row owns its bytes: no cross-row atomics → capture-safe.
 */
SD_LIB_HIDDEN void kvInPlaceWriteQuantisedBSHD(
    NDArray* quantCache,     // INT8 [batch, maxKvLen, kvHeads, codeBytes(+4)] — modified in-place
    NDArray* scaleCache,     // FLOAT32 [batch, maxKvLen, kvHeads] or nullptr — modified in-place
    NDArray* newKv,          // T [batch, W, kvHeads, headDim]               — source (current window)
    const void* cachePosPtr, // pointer to the int64 position of the first window row (scalar or [batch])
    LaunchContext* context,
    int quantFormat = static_cast<int>(KVQuantFormat::INT8),
    LongType cachePosBatchStride = 0);

/**
 * CPU GQA decode over INT8 / FP8 / INT4 K/V caches for seqQ >= 1 query rows (a plain decode step is seqQ = 1, a
 * speculative verify window seqQ = K + 1), with the same contract as the CUDA fusedGQADecodeQuantisedCuda (see
 * FlashAttentionHelper.h): the query, bias, current windows and output share the model dtype T; each cache row is
 * dequantized with its FLOAT32 scale; scores and softmax accumulate in AggregateType<T>.
 *
 * quantKeyCache  : INT8    [batch, seqKV, kvHeads, codeBytes] or [.., codeBytes + 4] row-inline
 * keyScaleCache  : FLOAT32 [batch, seqKV, kvHeads] or nullptr (row-inline)
 * quantValCache  : INT8    [batch, seqKV, kvHeads, codeBytes] or [.., codeBytes + 4] row-inline
 * valScaleCache  : FLOAT32 [batch, seqKV, kvHeads] or nullptr (row-inline)
 * query          : T       [batch, seqQ,  qHeads,  headDim]
 * output         : T       [batch, seqQ,  qHeads,  headDim]
 * attentionBias  : T       [batch, 1/qHeads, 1/seqQ, seqKV] (rank 1-4 broadcast) or nullptr
 *
 * (codeBytes = headDim for INT8/FP8, ceil(headDim / 2) for INT4.)
 *
 * quantFormat (a KVQuantFormat) names the cache codes. INT8 (the default) folds the row scale into the dot
 * product (K) and the softmax weight (V). FP8_E4M3 / FP8_E5M2 decode every element as decode(code) * scale
 * (per_token_quant.h's dequantizeFp8, one FLOAT32 product) and INT4 as kvDequantizeInt4 (the code of its packed
 * nibble times the scale, the product kvCacheDequantize writes); both run the float attention math on those
 * values. Any other format (unknown) throws.
 */
// currentKeyWindow/currentValueWindow/currentKvPosition: the pre-quantization current-window K/V
// rows (T [batch, currentSeq, kvHeads, headDim]) plus their host cache position (the position of window row 0).
// When non-null, attention covers only the written prefix [0, currentKvPosition + currentSeq), independent of
// attentionBias. Every row of that prefix is read from the quantised cache EXCEPT query row qi's own window row
// currentKvPosition + qi, which is read from the float window: exactly the key/value a sequential decode of the
// same rows reads (it attends over its own just-computed K/V in float and over the quantised history), so a
// verify window reproduces W sequential decode steps. nullptr attends over the full seqKV and relies on the bias
// alone to mask.
// isCausal: query row qi (absolute position currentKvPosition + qi when the windows are given, else
// qi + max(seqKV - seqQ, 0)) attends to cache rows [0, position + 1) only, so a verify window never sees its own later
// rows; false attends over the whole written prefix. With seqQ = 1 and the window at the end of the written prefix
// both give the same rows.
// attentionScores/attentionLogits: optional T [batch, qHeads, seqQ, seqKV] outputs; null or empty
// means not requested. Logits are the pre-softmax scores, scores the softmax weights applied to V;
// rows past a query row's attended prefix get the masked logit and a zero score.
SD_LIB_HIDDEN void fusedGQADecodeQuantisedCpu(
    NDArray* query,
    NDArray* quantKeyCache,
    NDArray* keyScaleCache,
    NDArray* quantValCache,
    NDArray* valScaleCache,
    NDArray* output,
    double scale,
    NDArray* attentionBias,
    LaunchContext* context,
    NDArray* currentKeyWindow = nullptr,
    NDArray* currentValueWindow = nullptr,
    const void* currentKvPosition = nullptr,
    NDArray* attentionScores = nullptr,
    NDArray* attentionLogits = nullptr,
    int quantFormat = static_cast<int>(KVQuantFormat::INT8),
    bool isCausal = false,
    int windowSize = 0,
    NDArray* sparseBlockIndices = nullptr,
    int sparseBlockSize = 0,
    LongType currentKvPositionBatchStride = 0);

}  // namespace helpers
}  // namespace ops
}  // namespace sd

#endif
