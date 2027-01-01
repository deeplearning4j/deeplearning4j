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

// The one window decode of the KV in-place writers (kv_scatter.h kvInPlaceWrite / kvInPlaceWriteBSHD,
// kv_cache_quantize.h kvInPlaceWriteQuantisedBSHD). The CPU writers, the CUDA kernels (which take the decoded
// window by value), the bodies of onnx_multi_head_attention and dot_product_attention_v2, and the plan's
// cache-position guard (graph/dispatch/CachePositionSlot.h) all ask these functions for the capacity, the rows and
// the refusal code, so no copy of the decode can drift from the writers.

#ifndef LIBND4J_HELPERS_KV_WINDOW_H
#define LIBND4J_HELPERS_KV_WINDOW_H

#include <array/NDArray.h>
#include <execution/KernelStatusRecord.h>
#include <helpers/IntegerScalar.h>
#include <ops/declarable/helpers/kv_cache_quantize.h>
#include <system/common.h>

#include <cstdint>

namespace sd {
namespace ops {
namespace helpers {

// The cache layout a KV in-place writer addresses.
enum class KvWindowLayout : int {
  // kvInPlaceWrite: cache BHSD [batch, heads, capacity, dim], window BSHD [batch, rows, heads, dim].
  BHSD = 0,
  // kvInPlaceWriteBSHD: cache [batch, capacity, heads, dim] or [batch, capacity, features].
  BSHD = 1,
  // kvInPlaceWriteQuantisedBSHD: INT8-stored cache [batch, capacity, heads, row bytes].
  QUANTISED = 2,
};

/**
 * The whole-window rule of one KV in-place write: rows [position, position + rows) must lie in [0, capacity), so
 * 0 <= position <= capacity - rows (a window without rows may start at the capacity itself). A refused window
 * writes nothing and reports `code`'s producer with the position and the largest admissible start
 * (describeKernelStatus). Plain values, so a CUDA writer hands the window to its kernel by value and the device
 * check is this same function.
 */
struct KvWindow {
  int32_t code = KERNEL_STATUS_OK;
  LongType capacity = 0;
  LongType rows = 0;

  SD_HOST_DEVICE SD_INLINE LongType maxStart() const { return capacity - rows; }
  SD_HOST_DEVICE SD_INLINE bool admits(LongType position) const { return position >= 0 && position <= maxStart(); }
  KernelStatusReport refusal(LongType position) const { return KernelStatusReport{code, position, maxStart()}; }
};

/**
 * The window a writer of `layout` addresses: the capacity is `cache`'s sequence axis (2 for BHSD, 1 otherwise),
 * `rows` the rows of the window it writes. `resolvedFormat` (kvResolveFp8Format's result) selects the QUANTISED
 * writer's code: INT4, an FP8 format (>= 0) or INT8; the other layouts ignore it.
 */
inline KvWindow describeKvWindow(KvWindowLayout layout, NDArray* cache, LongType rows,
                                 int resolvedFormat = KV_RESOLVED_INT8) {
  KvWindow window;
  window.rows = rows;
  switch (layout) {
    case KvWindowLayout::BHSD:
      window.code = KERNEL_STATUS_KV_IN_PLACE_WRITE;
      window.capacity = cache->sizeAt(2);
      break;
    case KvWindowLayout::BSHD:
      window.code = KERNEL_STATUS_KV_IN_PLACE_WRITE_BSHD;
      window.capacity = cache->sizeAt(1);
      break;
    case KvWindowLayout::QUANTISED:
      window.code = resolvedFormat == KV_RESOLVED_INT4 ? KERNEL_STATUS_KV_QUANTISED_INT4_WRITE
                    : resolvedFormat >= 0              ? KERNEL_STATUS_KV_QUANTISED_FP8_WRITE
                                                       : KERNEL_STATUS_KV_QUANTISED_INT8_WRITE;
      window.capacity = cache->sizeAt(1);
      break;
  }
  return window;
}

/** The key and value windows one attention call writes in place. */
struct KvWindowPair {
  KvWindow key;
  KvWindow value;
};

// onnx_multi_head_attention's operands (generic/nn/onnx_multi_head_attention.cpp).
constexpr int ONNX_MHA_KEY_INPUT = 1;
constexpr int ONNX_MHA_VALUE_INPUT = 2;
constexpr int ONNX_MHA_PAST_KEY_INPUT = 4;
constexpr int ONNX_MHA_PAST_VALUE_INPUT = 5;
constexpr int ONNX_MHA_CACHE_POSITION_INPUT = 6;

// dot_product_attention_v2's operands (generic/nn/dot_product_attention_v2.cpp).
constexpr int DPA_V2_QUERY_INPUT = 0;
constexpr int DPA_V2_VALUE_INPUT = 1;
constexpr int DPA_V2_KEY_INPUT = 2;
constexpr int DPA_V2_KEY_CACHE_INPUT = 5;
constexpr int DPA_V2_VALUE_CACHE_INPUT = 6;
constexpr int DPA_V2_CACHE_POSITION_INPUT = 7;
constexpr int DPA_V2_KV_QUANT_FORMAT_IARG = 1;

/** An onnx_multi_head_attention past: present, non-empty and not rank 0 (an absent optional input is either). */
inline bool onnxMhaPastPresent(NDArray* past) {
  return past != nullptr && !past->isEmpty() && past->rankOf() != 0;
}

/**
 * onnx_multi_head_attention's in-place cache position: scalar [1] or per-batch [batch] of any integer dtype
 * (the writers and the attention read it as INT64 through helpers::kvPositionAsInt64).
 */
inline bool onnxMhaCachePositionUsable(NDArray* position, LongType batch = 1) {
  if (position == nullptr || position->isEmpty() || !isIntegerScalarType(position->dataType())) return false;
  const LongType len = position->lengthOf();
  return len == 1 || (batch > 1 && position->rankOf() == 1 && len == batch);
}

/**
 * onnx_multi_head_attention's windows over its BHSD pasts. Both hold the current K/V's rows, none when the current
 * K or V is empty (a call that adds no key writes a window without rows).
 */
inline KvWindowPair describeOnnxMhaKvWindows(NDArray* key, NDArray* value, NDArray* pastKey, NDArray* pastValue) {
  const bool currentKvEmpty =
      key->isEmpty() || key->lengthOf() == 0 || value->isEmpty() || value->lengthOf() == 0;
  const LongType rows = currentKvEmpty ? static_cast<LongType>(0) : key->sizeAt(1);
  return KvWindowPair{describeKvWindow(KvWindowLayout::BHSD, pastKey, rows),
                      describeKvWindow(KvWindowLayout::BHSD, pastValue, rows)};
}

/** A dot_product_attention_v2 KV cache operand: present, non-empty, rank >= 2. */
inline bool dpaV2CacheUsable(NDArray* cache) {
  return cache != nullptr && !cache->isEmpty() && cache->rankOf() >= 2;
}

/** dot_product_attention_v2 writes its windows in place: both caches usable and a non-empty cache position. */
inline bool dpaV2WritesKvInPlace(NDArray* keyCache, NDArray* valueCache, NDArray* position) {
  return dpaV2CacheUsable(keyCache) && dpaV2CacheUsable(valueCache) && position != nullptr &&
         !position->isEmpty() && position->lengthOf() != 0;
}

/**
 * The KV quantization formats dot_product_attention_v2 reads from I_ARG(1) (KVQuantFormat). Checked at 64 bits:
 * narrowing first would turn 2^32 into INT8.
 */
inline bool dpaV2KvQuantFormatKnown(LongType format) {
  return format == static_cast<LongType>(KVQuantFormat::INT8) ||
         format == static_cast<LongType>(KVQuantFormat::FP8_E4M3) ||
         format == static_cast<LongType>(KVQuantFormat::FP8_E5M2) ||
         format == static_cast<LongType>(KVQuantFormat::INT4) ||
         format == static_cast<LongType>(KVQuantFormat::NVFP4);
}

/**
 * dot_product_attention_v2's windows, from its raw operands. A rank-2 (batchless) query lifts K and V to
 * [1, seq, f], so their rows are axis 0 of the raw operands; every other call keeps the sequence on axis 1 (a rank-3
 * K/V under a rank-4 query is only split into heads). An INT8 key cache selects the quantised writer, whose code
 * `kvQuantFormat` (a known format, dpaV2KvQuantFormatKnown) names; float caches the BSHD writer.
 */
inline KvWindowPair describeDpaV2KvWindows(int queryRank, NDArray* key, NDArray* value, NDArray* keyCache,
                                           NDArray* valueCache, LongType kvQuantFormat) {
  const LongType keyRows = queryRank == 2 ? key->sizeAt(0) : key->sizeAt(1);
  const LongType valueRows = queryRank == 2 ? value->sizeAt(0) : value->sizeAt(1);
  if (keyCache->dataType() == DataType::INT8) {
    const int resolved = kvResolveFp8Format(static_cast<int>(kvQuantFormat), "dot_product_attention_v2");
    return KvWindowPair{describeKvWindow(KvWindowLayout::QUANTISED, keyCache, keyRows, resolved),
                        describeKvWindow(KvWindowLayout::QUANTISED, valueCache, valueRows, resolved)};
  }
  return KvWindowPair{describeKvWindow(KvWindowLayout::BSHD, keyCache, keyRows),
                      describeKvWindow(KvWindowLayout::BSHD, valueCache, valueRows)};
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd

#endif  // LIBND4J_HELPERS_KV_WINDOW_H
