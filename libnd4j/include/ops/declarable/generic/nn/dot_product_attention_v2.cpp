/*
 *  ******************************************************************************
 *  *
 *  *
 *  * This program and the accompanying materials are made available under the
 *  * terms of the Apache License, Version 2.0 which is available at
 *  * https://www.apache.org/licenses/LICENSE-2.0.
 *  *
 *  * See the NOTICE file distributed with this work for additional
 *  * information regarding copyright ownership.
 *  * Unless required by applicable law or agreed to in writing, software
 *  * distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
 *  * WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
 *  * License for the specific language governing permissions and limitations
 *  * under the License.
 *  *
 *  * SPDX-License-Identifier: Apache-2.0
 *  *****************************************************************************
 */

//
// @author Paul Dubs
//

#include <system/op_boilerplate.h>
#if NOT_EXCLUDED(OP_dot_product_attention_v2)

#include <math/templatemath.h>
#include <ops/declarable/headers/nn.h>
#include <ops/declarable/helpers/reverse.h>
#include <graph/DspDeviceDispatch.h>
#include <ops/declarable/helpers/kv_scatter.h>
#include <ops/declarable/helpers/kv_cache_quantize.h>
#include <ops/declarable/helpers/kv_window.h>
#include <array/HostActualScalar.h>
#include <limits>
#include <graph/DspDiagnostics.h>
#include <helpers/AttentionHelper.h>
#include <helpers/FlashAttentionHelper.h>
#include <helpers/AttentionWorkspace.h>
#include <helpers/MmulHelper.h>
#include <ops/declarable/helpers/kv_position.h>
#include <graph/kernelspec/NativeFloatStorage.h>
#include <cmath>
#include <cstring>
#include <memory>
#if !defined(SD_CUDA) && !defined(SD_VULKAN) && (defined(__x86_64__) || defined(_M_X64)) && \
    (defined(__GNUC__) || defined(__clang__))
#include <helpers/cpu/x86_cpu_features.h>
#include <immintrin.h>
#endif

namespace sd {
namespace ops {

#if !defined(SD_CUDA) && !defined(SD_VULKAN)
namespace {

#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))
static bool dpaCpuHasAvx2F16c_() {
  static const bool supported = []() {
    __builtin_cpu_init();
    return __builtin_cpu_supports("avx2") && cpuSupportsF16c();
  }();
  return supported;
}

static __attribute__((target("avx2,f16c"))) void dpaCvtF16ToF32Avx2_(float* dst, const uint16_t* src, LongType n) {
  const LongType full = n - (n % 8);
  for (LongType i = 0; i < full; i += 8) {
    __m128i sh = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i));
    _mm256_storeu_ps(dst + i, _mm256_cvtph_ps(sh));
  }
  for (LongType i = full; i < n; ++i) {
    dst[i] = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(static_cast<int>(src[i]))));
  }
}

static __attribute__((target("avx2,f16c"))) void dpaCvtBF16ToF32Avx2_(float* dst, const uint16_t* src, LongType n) {
  const LongType full = n - (n % 8);
  for (LongType i = 0; i < full; i += 8) {
    __m128i sb = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i));
    _mm256_storeu_ps(dst + i, _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(sb), 16)));
  }
  for (LongType i = full; i < n; ++i) {
    uint32_t bits = static_cast<uint32_t>(src[i]) << 16;
    std::memcpy(dst + i, &bits, sizeof(float));
  }
}

static __attribute__((target("avx2,f16c"))) void dpaCvtF32ToF16Avx2_(uint16_t* dst, const float* src, LongType n) {
  const LongType full = n - (n % 8);
  for (LongType i = 0; i < full; i += 8) {
    __m256 sv = _mm256_loadu_ps(src + i);
    __m128i dh = _mm256_cvtps_ph(sv, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i), dh);
  }
  for (LongType i = full; i < n; ++i) {
    __m128 sv = _mm_set_ss(src[i]);
    __m128i dh = _mm_cvtps_ph(sv, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    dst[i] = static_cast<uint16_t>(_mm_cvtsi128_si32(dh));
  }
}
#endif

template <typename SrcT, typename DstT>
static void castKvPrefixContig_(NDArray* src, NDArray* dst, LongType writtenKV) {
  const LongType batch = src->sizeAt(0);
  const LongType seqLen = src->sizeAt(1);
  const LongType inner = src->sizeAt(2) * src->sizeAt(3);
  const LongType rows = writtenKV < seqLen ? writtenKV : seqLen;
  if (rows <= 0 || inner <= 0 || batch <= 0) return;
  const SrcT* sBuf = src->bufferAsT<SrcT>();
  DstT* dBuf = dst->bufferAsT<DstT>();
  const LongType batchStride = seqLen * inner;
  const LongType copyElems = rows * inner;
  for (LongType b = 0; b < batch; ++b) {
    const SrcT* s = sBuf + b * batchStride;
    DstT* d = dBuf + b * batchStride;
#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))
    if (dpaCpuHasAvx2F16c_()) {
      if constexpr (std::is_same<SrcT, float16>::value && std::is_same<DstT, float>::value) {
        dpaCvtF16ToF32Avx2_(d, reinterpret_cast<const uint16_t*>(s), copyElems);
        continue;
      } else if constexpr (std::is_same<SrcT, bfloat16>::value && std::is_same<DstT, float>::value) {
        dpaCvtBF16ToF32Avx2_(d, reinterpret_cast<const uint16_t*>(s), copyElems);
        continue;
      } else if constexpr (std::is_same<SrcT, float>::value && std::is_same<DstT, float16>::value) {
        dpaCvtF32ToF16Avx2_(reinterpret_cast<uint16_t*>(d), s, copyElems);
        continue;
      }
    }
#endif
    PRAGMA_OMP_SIMD
    for (LongType i = 0; i < copyElems; ++i) {
      d[i] = static_cast<DstT>(s[i]);
    }
  }
  dst->tickWriteHost();
}

struct TlKvCastBuffer_ {
  NDArray* arr = nullptr;
  ~TlKvCastBuffer_() { delete arr; }
  NDArray* ensure(NDArray* like, DataType dtype, LaunchContext* ctx) {
    const int rank = like->rankOf();
    if (arr != nullptr && arr->dataType() == dtype && arr->rankOf() == rank) {
      bool same = true;
      for (int i = 0; i < rank; ++i) {
        if (arr->sizeAt(i) != like->sizeAt(i)) {
          same = false;
          break;
        }
      }
      if (same) return arr;
    }
    delete arr;
    std::vector<LongType> shape(like->shapeOf(), like->shapeOf() + rank);
    arr = new NDArray('c', shape, dtype, ctx);
    return arr;
  }
};

static NDArray* castInPlaceKvPrefixHost_(NDArray* src, DataType dstType, LongType writtenKV,
                                         LaunchContext* ctx, bool isValue) {
  static thread_local TlKvCastBuffer_ tlKeyBuf;
  static thread_local TlKvCastBuffer_ tlValBuf;
  NDArray* dst = (isValue ? tlValBuf : tlKeyBuf).ensure(src, dstType, ctx);
  BUILD_DOUBLE_SELECTOR(src->dataType(), dstType, castKvPrefixContig_, (src, dst, writtenKV),
                        SD_FLOAT_TYPES, SD_FLOAT_TYPES);
  return dst;
}

}  // namespace
#endif

CUSTOM_OP_IMPL(dot_product_attention_v2, -2, -1, false, -2, -2) {
  auto queriesOrig = INPUT_VARIABLE(0);
  auto valuesOrig = INPUT_VARIABLE(1);

  REQUIRE_TRUE(queriesOrig->rankOf() >= 2 && queriesOrig->rankOf() <= 4, 0,
               "dot_product_attention_v2: Input rank must be 2, 3, or 4, got %i", queriesOrig->rankOf());
  REQUIRE_TRUE(queriesOrig->isR(), 0,
               "dot_product_attention_v2: queries must be floating-point/real type, got %i",
               static_cast<int>(queriesOrig->dataType()));
  REQUIRE_TRUE(valuesOrig->isR(), 0,
               "dot_product_attention_v2: values must be floating-point/real type, got %i",
               static_cast<int>(valuesOrig->dataType()));

  // In-place KV windows (inputs 5-7): a host-actual cache position is held to the writers' whole-window rule here,
  // before anything is allocated or launched, so a refusal throws at the call with the writer's own text
  // (describeKernelStatus). The in-place decision and the windows come from the writers' one decode
  // (helpers/kv_window.h), which the plan's cache-position guard (graph/dispatch/CachePositionSlot.h) uses too. A
  // device-resident position is never read on the host (no sync): the writers' kernels validate it and record the
  // refusal (execution/KernelStatusRecord.h). An unknown quantization format is refused below, as before.
  if (block.width() > helpers::DPA_V2_CACHE_POSITION_INPUT) {
    NDArray* keyCacheInput = INPUT_VARIABLE(helpers::DPA_V2_KEY_CACHE_INPUT);
    NDArray* valueCacheInput = INPUT_VARIABLE(helpers::DPA_V2_VALUE_CACHE_INPUT);
    NDArray* positionInput = INPUT_VARIABLE(helpers::DPA_V2_CACHE_POSITION_INPUT);
    const LongType formatArg = block.numI() > helpers::DPA_V2_KV_QUANT_FORMAT_IARG
                                   ? INT_ARG(helpers::DPA_V2_KV_QUANT_FORMAT_IARG)
                                   : static_cast<LongType>(helpers::KVQuantFormat::INT8);
    if (helpers::dpaV2WritesKvInPlace(keyCacheInput, valueCacheInput, positionInput) &&
        helpers::dpaV2KvQuantFormatKnown(formatArg) && positionInput->isActualOnHostSide()) {
      const helpers::KvWindowPair windows =
          helpers::describeDpaV2KvWindows(queriesOrig->rankOf(), INPUT_VARIABLE(helpers::DPA_V2_KEY_INPUT),
                                          valuesOrig, keyCacheInput, valueCacheInput, formatArg);
      if (positionInput->lengthOf() <= 1) {
        LongType hostPosition = 0;
        if (readHostActualScalarAsLong(positionInput, &hostPosition)) {
          if (!windows.key.admits(hostPosition)) throwKernelStatus(windows.key.refusal(hostPosition));
          if (!windows.value.admits(hostPosition)) throwKernelStatus(windows.value.refusal(hostPosition));
        }
      } else if (positionInput->buffer() != nullptr && isIntegerScalarType(positionInput->dataType())) {
        const LongType count = positionInput->lengthOf();
        const LongType elemStride = positionInput->rankOf() >= 1 ? positionInput->strideAt(0) : 1;
        const size_t elemSize = DataTypeUtils::sizeOfElement(positionInput->dataType());
        const auto* bytes = reinterpret_cast<const uint8_t*>(positionInput->buffer());
        for (LongType b = 0; b < count; ++b) {
          const LongType posVal =
              integerScalarAsLong(bytes + static_cast<size_t>(b * elemStride) * elemSize, positionInput->dataType());
          if (!windows.key.admits(posVal)) throwKernelStatus(windows.key.refusal(posVal));
          if (!windows.value.admits(posVal)) throwKernelStatus(windows.value.refusal(posVal));
        }
      }
    }
  }

  // Track reshaped arrays for cleanup
  NDArray* queries = nullptr;
  NDArray* values = nullptr;
  NDArray* keys = nullptr;
  NDArray* qMask = nullptr;
  NDArray* vMask = nullptr;
  bool reshapedQ = false;
  bool promotedV = false;
  // promotedKPtr captures the allocated reshape result so cleanup can free it
  // even after `keys` is overwritten by `keys = keyCache` in the KV-cache path.
  NDArray* promotedKPtr = nullptr;
  // Sliced attention bias (allocated when prefill bias is wider than K seq dim)
  NDArray* slicedBiasOwner = nullptr;

  // Auto-promote V from 3D to 4D when Q is 4D (GGUF models may pass flat V before head split)
  if (queriesOrig->rankOf() == 4 && valuesOrig->rankOf() == 3) {
    auto* keyInput = block.width() > 2 ? INPUT_VARIABLE(2) : valuesOrig;
    const auto qkDim = queriesOrig->sizeAt(3);
    const auto numKvHeads = keyInput->rankOf() == 4 ? keyInput->sizeAt(2)
        : qkDim > 0 ? keyInput->sizeAt(2) / qkDim : 0;
    const auto vDim = valuesOrig->sizeAt(2);
    REQUIRE_TRUE(numKvHeads > 0 && vDim % numKvHeads == 0, 0,
                 "dot_product_attention_v2: packed V width must divide into K's KV heads");
    std::vector<sd::LongType> vShape4d = {valuesOrig->sizeAt(0), valuesOrig->sizeAt(1), numKvHeads, vDim / numKvHeads};
    valuesOrig = valuesOrig->reshape('c', vShape4d);
    promotedV = true;
  }

  REQUIRE_TRUE(queriesOrig->rankOf() == valuesOrig->rankOf(), 0,
               "dot_product_attention_v2: Queries and values must have same rank, got %i vs %i",
               queriesOrig->rankOf(), valuesOrig->rankOf());

  bool isRank4 = (queriesOrig->rankOf() == 4);

  // Handle rank 2 inputs by adding batch dimension
  if(queriesOrig->rankOf() == 2) {
    reshapedQ = true;
    std::vector<sd::LongType> qShape = {1, queriesOrig->sizeAt(0), queriesOrig->sizeAt(1)};
    std::vector<sd::LongType> vShape = {1, valuesOrig->sizeAt(0), valuesOrig->sizeAt(1)};
    queries = queriesOrig->reshape('c', qShape);
    values = valuesOrig->reshape('c', vShape);
  } else {
    queries = queriesOrig;
    values = valuesOrig;
  }

  // Handle keys - defaults to values if not provided
  auto keysOrig = block.width() > 2 ? INPUT_VARIABLE(2) : valuesOrig;
  if(reshapedQ && block.width() > 2) {
    std::vector<sd::LongType> kShape = {1, keysOrig->sizeAt(0), keysOrig->sizeAt(1)};
    keys = keysOrig->reshape('c', kShape);
  } else if(reshapedQ) {
    keys = values;  // keys defaults to values
  } else {
    keys = keysOrig;
  }

  // Auto-promote K from 3D to 4D when Q is 4D (symmetric with V promotion)
  bool promotedK = false;
  if (isRank4 && keys->rankOf() == 3) {
    auto headDim = queriesOrig->sizeAt(3);
    auto kDim = keys->sizeAt(2);
    if (kDim % headDim == 0) {
      auto numKvHeads = kDim / headDim;
      std::vector<sd::LongType> kShape4d = {keys->sizeAt(0), keys->sizeAt(1), numKvHeads, headDim};
      keys = keys->reshape('c', kShape4d);
      promotedK = true;
      // Save the reshape allocation immediately. `keys` may be overwritten later
      // (e.g. by `keys = keyCache` in the in-place KV-cache path). Cleanup MUST
      // free this pointer, not whatever `keys` holds at cleanup time.
      promotedKPtr = keys;
    }
  }

  REQUIRE_TRUE(keys->isR(), 0,
               "dot_product_attention_v2: keys must be floating-point/real type, got %i",
               static_cast<int>(keys->dataType()));

  // Handle masks - check for empty arrays as well as nullptr
  auto qMaskOrig = block.width() > 3 ? INPUT_VARIABLE(3) : nullptr;
  auto vMaskOrig = block.width() > 4 ? INPUT_VARIABLE(4) : nullptr;

  // Treat empty arrays as no mask
  if(qMaskOrig != nullptr && qMaskOrig->isEmpty()) {
    qMaskOrig = nullptr;
  }
  if(vMaskOrig != nullptr && vMaskOrig->isEmpty()) {
    vMaskOrig = nullptr;
  }

  // Reshape masks if needed: a rank-2 mask of a rank-2 (batchless) call gains the unit batch
  // axis; a rank-1 mask ([seqQ] / [seqKV]) already broadcasts and is used as is.
  // The reshape results are owned here (freed at cleanup whatever qMask/vMask point to then).
  NDArray* qMaskReshaped = nullptr;
  NDArray* vMaskReshaped = nullptr;
  if(qMaskOrig != nullptr && reshapedQ && qMaskOrig->rankOf() == 2) {
    std::vector<sd::LongType> qmShape = {1, qMaskOrig->sizeAt(0), qMaskOrig->sizeAt(1)};
    qMaskReshaped = qMaskOrig->reshape('c', qmShape);
    qMask = qMaskReshaped;
  } else {
    qMask = qMaskOrig;
  }

  if(vMaskOrig != nullptr && reshapedQ && vMaskOrig->rankOf() == 2) {
    std::vector<sd::LongType> vmShape = {1, vMaskOrig->sizeAt(0), vMaskOrig->sizeAt(1)};
    vMaskReshaped = vMaskOrig->reshape('c', vmShape);
    vMask = vMaskReshaped;
  } else {
    vMask = vMaskOrig;
  }

  // Optional additive attention bias (input 5) for ONNX-style relative position bias / attn mask.
  // We intentionally infer this at runtime from tensor shape only; importer-time .arr/.shape is unreliable.
  // If input 6 is present, input 5 is treated as KV cache input instead.
  NDArray* attentionBias = nullptr;
  auto extraInput = block.width() > 5 ? INPUT_VARIABLE(5) : nullptr;
  auto extraInput2 = block.width() > 6 ? INPUT_VARIABLE(6) : nullptr;
  // Rank guard: empty/rank-0 arrays may lose the EMPTY flag through DSP wiring
  if (extraInput != nullptr && extraInput->rankOf() < 2) extraInput = nullptr;
  if (extraInput2 != nullptr && extraInput2->rankOf() < 2) extraInput2 = nullptr;
  if (extraInput != nullptr && !extraInput->isEmpty() &&
      (extraInput2 == nullptr || extraInput2->isEmpty())) {
    // Every shape the helpers read (and the backward reduces dL/dBias over) is a bias: broadcast
    // batch/head/query axes, a cache-sized key axis and the ONNX [..., Tv, Tq] ordering. Matching
    // only an exact [..., Tq, Tv] / [..., Tv, Tq] tail silently dropped a per-head [1, h, 1, Tv]
    // or a query-broadcast bias from the forward while the backward still differentiated it.
    // queries/values are rank 3 [b, seq, f] (a batchless call already lifted) or rank 4 BSHD.
    const sd::LongType biasHeads = isRank4 ? queries->sizeAt(2) : 1;
    if (FlashAttentionHelper::isAttentionBiasShape(extraInput, queries->sizeAt(0), biasHeads,
                                                   queries->sizeAt(1), values->sizeAt(1))) {
      attentionBias = extraInput;
    }
  }

  // In-place KV cache write: when cache_position (input 7) is present along with
  // keyCache (input 5) and valueCache (input 6), write current K/V at that position
  // in the cache buffers and use the full buffers for attention.
  auto cachePosInput = block.width() > 7 ? INPUT_VARIABLE(7) : nullptr;
  if (cachePosInput != nullptr && (cachePosInput->isEmpty() || cachePosInput->lengthOf() == 0)) cachePosInput = nullptr;

  bool useInPlaceKv = false;
  bool pendingInPlaceKvWrite = false;
  NDArray* keyCache = nullptr;
  NDArray* valueCache = nullptr;
  NDArray* pendingKeysSrc = nullptr;
  NDArray* pendingValuesSrc = nullptr;
  NDArray* currentKeyWindow = nullptr;
  NDArray* currentValueWindow = nullptr;
  const void* currentKvPosition = nullptr;

  // helpers::dpaV2WritesKvInPlace is the one in-place decision: the plan's cache-position guard
  // (graph/dispatch/CachePositionSlot.h) asks it over the same operands.
  if (helpers::dpaV2CacheUsable(extraInput) && helpers::dpaV2CacheUsable(extraInput2)) {
    keyCache = extraInput;
    valueCache = extraInput2;
    useInPlaceKv = helpers::dpaV2WritesKvInPlace(keyCache, valueCache, cachePosInput);
  }

  // V2 QUANTIZED path: detect INT8 key cache → quantised-on-write + quantised attention read.
  // The quantised scale caches are threaded through input[9] (keyScale) and input[10] (valScale).
  // When keyCache is INT8, the float K/V tensors (keys, values) are quantised into the INT8
  // caches at cachePosition, then the quantised GQA decode kernel is used for attention.
  // "INT8" is the storage type: the codes are INT8, FP8 (E4M3 / E5M2) or packed INT4 nibbles per I_ARG(1), see
  // kvQuantFormat below.
  NDArray* keyScaleCache = block.width() > 9 ? INPUT_VARIABLE(9) : nullptr;
  NDArray* valScaleCache = block.width() > 10 ? INPUT_VARIABLE(10) : nullptr;
  if (keyScaleCache != nullptr && keyScaleCache->isEmpty()) keyScaleCache = nullptr;
  if (valScaleCache != nullptr && valScaleCache->isEmpty()) valScaleCache = nullptr;

  // Determine if this is a V2 quantised call: keyCache is INT8.
  // ADR 0107 V2 ROW-INLINE SCALE: with inputs 9/10 absent, every INT8 cache row is
  // [headDim values | FLOAT32 scale] (last dim headDim + 4), so the scale travels with its row.
  // Non-empty inputs 9/10 are separate FLOAT32 [batch, maxKvLen, kvHeads] scale caches over an
  // INT8 [batch, maxKvLen, kvHeads, headDim] cache.
  bool useQuantisedKv = (keyCache != nullptr && keyCache->dataType() == DataType::INT8);

  // Codes of the INT8-stored caches: I_ARG order is kvCachePosition (the legacy Java constructor's; unused,
  // the position is input 7), then kvQuantFormat, a helpers::KVQuantFormat: 0 = INT8 (symmetric absmax / 127),
  // 1 = FP8_E4M3, 2 = FP8_E5M2 (real FP8 bytes, as kv_cache_quantize writes them), 3 = INT4 (two codes per byte:
  // element 2j in the low and 2j + 1 in the high nibble of byte j, as kv_cache_quantize writes them). Absent means
  // INT8, so graphs that never set it decode exactly as before. Every format keeps INT8 storage; a row is
  // codeBytes wide (+4 row-inline, the FLOAT32 scale right after the code bytes) or codeBytes with separate scales:
  // codeBytes = headDim for INT8/FP8 and the compact ceil(headDim / 2) for INT4 (half an INT8 row,
  // helpers::kvQuantizedRowWidth). The format names how the caches are written and read, so it is checked whenever
  // it is present: an unknown value or a quantised format over float caches is an error, never a silent INT8
  // decode.
  // I_ARG(1) is a 64-bit integer: it is checked at that width and narrowed to int only once it names a format, since
  // narrowing first would turn 2^32 into INT8 and 2^32 + 1 into FP8_E4M3 before the check ran.
  const LongType kvQuantFormatArg =
      block.numI() > 1 ? INT_ARG(1) : static_cast<LongType>(helpers::KVQuantFormat::INT8);
  REQUIRE_TRUE(helpers::dpaV2KvQuantFormatKnown(kvQuantFormatArg),
               0,
               "dot_product_attention_v2: unsupported KV quantization format %lld (I_ARG(1)); the quantised KV "
               "path decodes INT8 (0), FP8_E4M3 (1), FP8_E5M2 (2) or INT4 (3)",
               (long long)kvQuantFormatArg);
  const int kvQuantFormat = static_cast<int>(kvQuantFormatArg);
  REQUIRE_TRUE(kvQuantFormat == static_cast<int>(helpers::KVQuantFormat::INT8) || keyCache == nullptr ||
                   useQuantisedKv,
               0,
               "dot_product_attention_v2: KV quantization format %i needs INT8-stored key/value caches, got a key "
               "cache of dtype %i",
               kvQuantFormat, keyCache != nullptr ? static_cast<int>(keyCache->dataType()) : -1);

  // Optional I_ARG(2): sliding window size (0 = full attention). Checked at 64-bit width before narrowing
  // so an overflowing value is never truncated to a valid window.
  const LongType slidingWindowArg = block.numI() > 2 ? INT_ARG(2) : 0;
  REQUIRE_TRUE(slidingWindowArg >= 0 && slidingWindowArg <= static_cast<LongType>(std::numeric_limits<int>::max()), 0,
               "dot_product_attention_v2: sliding window size %lld (I_ARG(2)) must be in [0, %d]",
               (long long)slidingWindowArg, std::numeric_limits<int>::max());
  const int windowSize = static_cast<int>(slidingWindowArg);

  // Round 185: Optional I_ARG(3): compact QSA sparse block size C (0 = disabled).
  // When > 0 and input[8] is INT32 [B, Tq, topKBlocks], input[8] supplies sorted ascending
  // selected block indices (-2 at index 0 = dense causal) instead of a dense [B, 1, Tq, Tk] bias.
  const LongType sparseBlockSizeArg = block.numI() > 3 ? INT_ARG(3) : 0;
  REQUIRE_TRUE(sparseBlockSizeArg >= 0 && sparseBlockSizeArg <= 256, 0,
               "dot_product_attention_v2: sparse block size %lld (I_ARG(3)) must be in [0, 256]",
               (long long)sparseBlockSizeArg);
  const int sparseBlockSize = static_cast<int>(sparseBlockSizeArg);

  // ADR 0107 V2 diagnosis: record whether the quantised-KV path is taken at each call.
  // At CUDA-graph capture the taken branch is baked into the replayed graph, so a capture-time
  // useQuant=0 on an INT8 cache means the frozen plan will forever run the float-on-INT8 path.
  if (DSP_DIAG_ENABLED(KV_CACHE)) {
    int kcDt = keyCache != nullptr ? (int)keyCache->dataType() : -1;
    int in9 = block.width() > 9 ? (INPUT_VARIABLE(9)->isEmpty() ? 0 : 1) : -1;
    int in10 = block.width() > 10 ? (INPUT_VARIABLE(10)->isEmpty() ? 0 : 1) : -1;
    DSP_DIAG(KV_CACHE,
             "dpa_v2 width=%d keyCacheDt=%d in9=%d in10=%d keyScale=%s valScale=%s useQuant=%d kvQuantFormat=%d",
             (int)block.width(), kcDt, in9, in10,
             keyScaleCache ? "set" : "null", valScaleCache ? "set" : "null",
             useQuantisedKv ? 1 : 0, kvQuantFormat);
  }

  // The cache position as the one INT64 every writer and attention reader takes (helpers/kv_position.h): an INT64
  // position is its own buffer, any other integer dtype is converted where it lives (never read back). The scratch
  // and the host value back currentKvPosition for the whole call.
  PointersManager positionScratch(block.launchContext(), "dot_product_attention_v2 cache position");
  LongType positionHostValue = 0;
  std::vector<LongType> positionHostValues;
  const LongType cachePosBatchStride =
      useInPlaceKv ? helpers::kvPositionBatchStride(cachePosInput, queries->sizeAt(0)) : static_cast<LongType>(0);
  if (useInPlaceKv) {
    // CUDA graph compatible: kvInPlaceWriteBSHD / kvInPlaceWriteQuantisedBSHD reads
    // cache_position from a device-side pointer. The pointer ADDRESS is baked into the
    // graph at capture time; only the VALUE changes between replays (updated via D2D staging;
    // a converted position's kernel is captured and re-reads it).
    currentKvPosition =
        helpers::kvPositionAsInt64(block.launchContext(), cachePosInput, positionScratch,
                                   positionHostValue, positionHostValues);
    const void* cachePosPtr = currentKvPosition;

    // Keep the producer tensors available to the direct GQA attention kernel.
    // The cache scatter remains the write-back for future invocations, while this
    // invocation reads its own current window without a read-after-write dependency.
    // The window also bounds attention to the written cache prefix, so rank-3 [batch, seq,
    // features] calls carry it too (FlashAttentionHelper runs them as single-head rank 4).
    const int kvRank = isRank4 ? 4 : 3;
    if (!useQuantisedKv && queries->rankOf() == kvRank && keys->rankOf() == kvRank
        && values->rankOf() == kvRank && keyCache->rankOf() == kvRank && valueCache->rankOf() == kvRank) {
      currentKeyWindow = keys;
      currentValueWindow = values;
    }
    if (DSP_DIAG_ENABLED(KV_CACHE)) {
      DSP_DIAG(KV_CACHE,
               "dpa_current_window inPlace=%d rank4=%d quant=%d pos=%d "
               "qSeq=%lld currentKRank=%d currentKSeq=%lld currentKHeads=%lld currentKDim=%lld "
               "cacheSeq=%lld cacheHeads=%lld cacheDim=%lld",
               useInPlaceKv ? 1 : 0, isRank4 ? 1 : 0, useQuantisedKv ? 1 : 0,
               currentKvPosition != nullptr ? 1 : 0,
               (long long)queries->sizeAt(1),
               currentKeyWindow != nullptr ? currentKeyWindow->rankOf() : -1,
               currentKeyWindow != nullptr && currentKeyWindow->rankOf() > 1
                   ? (long long)currentKeyWindow->sizeAt(1) : -1LL,
               currentKeyWindow != nullptr && currentKeyWindow->rankOf() > 2
                   ? (long long)currentKeyWindow->sizeAt(2) : -1LL,
               currentKeyWindow != nullptr && currentKeyWindow->rankOf() > 3
                   ? (long long)currentKeyWindow->sizeAt(3) : -1LL,
               (long long)keyCache->sizeAt(1),
               keyCache->rankOf() > 2 ? (long long)keyCache->sizeAt(2) : -1LL,
               keyCache->rankOf() > 3 ? (long long)keyCache->sizeAt(3) : -1LL);
    }

    if (useQuantisedKv) {
      // V2 QUANTIZED: quantise the W >= 1 current-window K/V rows (model dtype, any float type; W = 1 for a plain
      // decode step, K + 1 for a speculative verify window) into the INT8 caches at cachePosition + w, each row
      // on its own (its own scale), byte-identical to kv_cache_quantize of that row. keys/values keep pointing at
      // those rows: the quantised read below takes them as its current window (a query row reads its own window
      // row from it and every other row from the quantised cache) instead of reading back the row just scattered.
      // The caches are rank-4 BSHD; the key and value windows hold the same W rows.
      REQUIRE_TRUE(isRank4 && keys->rankOf() == 4 && values->rankOf() == 4 && keys->sizeAt(1) == values->sizeAt(1), 0,
                   "dot_product_attention_v2: the INT8 KV cache needs rank-4 BSHD queries/keys/values "
                   "([batch, W, heads, headDim]) with the same window length W for keys and values; got query "
                   "rank %i seq %lld, key rank %i seq %lld, value rank %i seq %lld",
                   queries->rankOf(), (long long)queries->sizeAt(1), keys->rankOf(), (long long)keys->sizeAt(1),
                   values->rankOf(), (long long)values->sizeAt(1));
      helpers::kvInPlaceWriteQuantisedBSHD(keyCache, keyScaleCache, keys, cachePosPtr, block.launchContext(),
                                           kvQuantFormat, cachePosBatchStride);
      helpers::kvInPlaceWriteQuantisedBSHD(valueCache, valScaleCache, values, cachePosPtr, block.launchContext(),
                                           kvQuantFormat, cachePosBatchStride);
    } else {
      // Float path: defer the in-place write until mask/dropout/dtype decisions are resolved below,
      // so CUDA direct decode/verify can fuse it into FlashAttentionHelper with zero extra launch.
      pendingInPlaceKvWrite = true;
      pendingKeysSrc = keys;
      pendingValuesSrc = values;
    }

    // Use full cache buffers as K/V for attention (float path only; quantised handled below)
    if (!useQuantisedKv) {
      keys = keyCache;
      values = valueCache;
    }

    // Check for attention bias at input[8] when KV cache is active.
    // This is separate from the input[5] bias path (which is skipped when input[5] is keyCache).
    auto kvCacheBias = block.width() > 8 ? INPUT_VARIABLE(8) : nullptr;
    if (kvCacheBias != nullptr && kvCacheBias->isEmpty()) kvCacheBias = nullptr;
    if (kvCacheBias != nullptr) {
      attentionBias = kvCacheBias;
    }
  }

  // Fallback: when KV caches are empty (prefill) but attention bias is at input[8],
  // it was never read above because the useInPlaceKv block was skipped.
  // This happens during GGUF prefill: empty KV cache placeholders at input[5,6],
  // cache_position at input[7], and causal mask at input[8].
  if (attentionBias == nullptr && block.width() > 8) {
    auto prefillBias = INPUT_VARIABLE(8);
    if (prefillBias != nullptr && !prefillBias->isEmpty() && prefillBias->rankOf() >= 2) {
      // The bias at input[8] is sized for the full KV cache (maxKvLen), but during
      // prefill the raw K has only seqLen positions (no cache). Check if the bias
      // last dim matches K's seq dim — if not, slice it or fall back to built-in causal.
      auto biasLastDim = prefillBias->sizeAt(prefillBias->rankOf() - 1);
      auto kSeqDim = keys->sizeAt(isRank4 ? 1 : 1);
      if (biasLastDim == kSeqDim) {
        attentionBias = prefillBias;
      } else if (biasLastDim > kSeqDim) {
        // Bias is wider than K (designed for full cache) — slice to [.., Tq, kSeqDim]
        // Use subarray to take only the first kSeqDim columns
        std::vector<LongType> sliceIdx;
        for (int d = 0; d < prefillBias->rankOf() - 1; d++) {
          sliceIdx.push_back(0);
          sliceIdx.push_back(prefillBias->sizeAt(d));
        }
        sliceIdx.push_back(0);
        sliceIdx.push_back(kSeqDim);
        // Preserve batch/head/query axes, including the single-token [1,1,1,1] case.
        auto* slicedBias = (*prefillBias)(sliceIdx, true);
        if (slicedBias->dataType() != queries->dataType()) {
          // Keep only the view here: the stride-aware assign below converts directly
          // into the persistent, C-contiguous dpa_v2_biasCast workspace buffer.
          // Duplicating first would allocate a redundant full-size source-dtype bias.
          // Retain the view until op cleanup; its storage belongs to prefillBias.
          slicedBiasOwner = slicedBias;
        } else {
          // Preserve the existing contiguous preparation for same-dtype bias.
          // dup() already returns an owned, populated NDArray*; take it directly.
          // Wrapping it in `new NDArray(...)` would allocate independent uninitialized
          // storage instead of the contiguous copy, feeding attention zeros.
          slicedBiasOwner = slicedBias->dup();
          delete slicedBias;
        }
        attentionBias = slicedBiasOwner;
      }
      // else biasLastDim < kSeqDim: unexpected, skip bias
    }
  }

  // Get arguments - T_ARG order: scale, dropout
  const double scaleArg = block.numT() > 0 ? T_ARG(0) : 1.0;
  double scale = scaleArg;
  const double dropout = block.numT() > 1 ? T_ARG(1) : 0.0;

  // Auto scale when scale <= 0: 1/sqrt(headDim or dim)
  if (scale <= 0.0) {
    auto dim = isRank4 ? queries->sizeAt(3) : queries->sizeAt(2);
    scale = 1.0 / sd::math::sd_sqrt<double, double>(static_cast<double>(dim));
  }

  // B_ARG order: useCausalMask, training, useFlashAttention
  auto useCausalMask = block.numB() > 0 ? B_ARG(0) : false;
  auto training = block.numB() > 1 ? B_ARG(1) : false;
  auto useFlashAttention = block.numB() > 2 ? B_ARG(2) : true;

  // T_ARG(1) is the DROP probability p (Java "dropoutProbability"): a weight is kept with
  // probability 1 - p and a kept weight is scaled by 1 / (1 - p). Dropout applies only in
  // training; at inference (or p == 0) the weights are used as-is and the dropout mask output,
  // when present, is all ones. The keep mask is seeded from this context's RandomGenerator (the
  // framework RNG state the executioner copies in from Nd4j.getRandom()), which then advances by
  // one step per draw - see FlashAttentionHelper::forwardMasked.
  REQUIRE_TRUE(dropout >= 0.0 && dropout <= 1.0, 0,
               "dot_product_attention_v2: the dropout (drop) probability must be in [0, 1], got %f", dropout);
  const bool applyDropout = training && dropout > 0.0;

  // Get output variables. The DSP executor may leave inference-only auxiliary
  // outputs null when their logical values are not consumed; preserve output
  // numbering while allowing the fused path to avoid quadratic allocations.
  // The output count is the fastpath output count, or the shape function's (3, or 4 with the
  // dropout mask when p > 0) when the outputs live in the variable space.
  const int numOutputs = block.outputWidth() > 0 ? static_cast<int>(block.outputWidth()) : (dropout > 0.0 ? 4 : 3);
  auto applyScoresOut = OUTPUT_VARIABLE(0);
  NDArray* attentionScores = numOutputs > 1 ? OUTPUT_VARIABLE(1) : nullptr;
  NDArray* attentionLogits = numOutputs > 2 ? OUTPUT_VARIABLE(2) : nullptr;
  NDArray* dropoutMask = numOutputs > 3 ? OUTPUT_VARIABLE(3) : nullptr;
  if (attentionScores != nullptr && attentionScores->isEmpty()) attentionScores = nullptr;
  if (attentionLogits != nullptr && attentionLogits->isEmpty()) attentionLogits = nullptr;
  if (dropoutMask != nullptr && dropoutMask->isEmpty()) dropoutMask = nullptr;

  // Reshape outputs for rank 2 case
  if(reshapedQ) {
    applyScoresOut->reshapei('c', {1, applyScoresOut->sizeAt(0), applyScoresOut->sizeAt(1)});
    if (attentionLogits != nullptr) {
      attentionLogits->reshapei('c', {1, attentionLogits->sizeAt(0), attentionLogits->sizeAt(1)});
    }
    if (attentionScores != nullptr) {
      attentionScores->reshapei('c', {1, attentionScores->sizeAt(0), attentionScores->sizeAt(1)});
    }
    if (dropoutMask != nullptr) {
      dropoutMask->reshapei('c', {1, dropoutMask->sizeAt(0), dropoutMask->sizeAt(1)});
    }
  }

  // Setup FlashAttentionHelper config. An auto scale (<= 0) is left to the helpers, which
  // compute 1/sqrt(dim) in double; the backward does the same, so both use the identical scale.
  FlashAttentionHelper::Config config;
  config.scale = scaleArg > 0.0 ? scaleArg : 0.0;
  config.isCausal = useCausalMask;
  config.dropout = 0.0;
  config.windowSize = windowSize;
  if (isRank4) {
    // Rank 4: [batch, seq, numHeads, headDim] (BSHD format)
    config.numHeads = queries->sizeAt(2);
    config.numKvHeads = keys->sizeAt(2);
  } else {
    config.numHeads = 1;
    config.numKvHeads = 1;
  }
  config.currentKeyWindow = currentKeyWindow;
  config.currentValueWindow = currentValueWindow;
  config.currentKvPosition = currentKvPosition;
  config.currentKvPositionBatchStride = cachePosBatchStride;

  // Optional input 11: fused output gate (output = attn_out * sigmoid(outputGate)).
  NDArray* outputGate = block.width() > 11 ? INPUT_VARIABLE(11) : nullptr;
  NDArray* outputGateReshaped = nullptr;
  if (outputGate != nullptr && (outputGate->isEmpty() || outputGate->rankOf() == 0)) {
    outputGate = nullptr;
  }
  if (outputGate != nullptr) {
    if (isRank4 && outputGate->rankOf() == 3) {
      std::vector<LongType> gate4dShape = {applyScoresOut->sizeAt(0), applyScoresOut->sizeAt(1),
                                           applyScoresOut->sizeAt(2), applyScoresOut->sizeAt(3)};
      outputGateReshaped = outputGate->reshape('c', gate4dShape, false);
      outputGate = outputGateReshaped;
    } else if (reshapedQ && outputGate->rankOf() == 2) {
      std::vector<LongType> gate3dShape = {1, outputGate->sizeAt(0), outputGate->sizeAt(1)};
      outputGateReshaped = outputGate->reshape('c', gate3dShape, false);
      outputGate = outputGateReshaped;
    }
    REQUIRE_TRUE(outputGate->rankOf() == applyScoresOut->rankOf() && outputGate->lengthOf() == applyScoresOut->lengthOf(),
                 0, "dot_product_attention_v2: outputGate shape must match attention output");
    config.outputGate = outputGate;
  }

  // Treat empty or scalar arrays as no mask
  // SameDiff may create empty placeholders or rank-0 scalar arrays for null inputs
  if(qMask != nullptr && (qMask->isEmpty() || qMask->rankOf() == 0)) {
    qMask = nullptr;
  }
  if(vMask != nullptr && (vMask->isEmpty() || vMask->rankOf() == 0)) {
    vMask = nullptr;
  }

  bool hasInputMasks = (qMask != nullptr) || (vMask != nullptr);
  bool hasAttentionBias = (attentionBias != nullptr && !attentionBias->isEmpty());

  // Round 185: Compact QSA sparse block indices (INT32 [B, Tq, topKBlocks]) travel in input[8]
  // when I_ARG(3) (sparseBlockSize) > 0, bypassing the dense float bias cast and materialization.
  if (sparseBlockSize > 0 && hasAttentionBias &&
      attentionBias->dataType() == DataType::INT32 && attentionBias->rankOf() == 3) {
    config.sparseBlockIndices = attentionBias;
    config.sparseBlockSize = sparseBlockSize;
    config.isCausal = true;
    attentionBias = nullptr;
    hasAttentionBias = false;
  }

  // A native float bias (SD_FLOAT_TYPES) is read by the attention kernels in its own dtype and
  // converted straight to the accumulator, as the compiled row programs read it; it is never
  // narrowed to the query dtype. A BOOL/INT/FP8 bias or mask from an importer graph is converted
  // to the query's accumulator dtype (DOUBLE for a DOUBLE query, FLOAT32 otherwise -- the
  // attentionBiasKernelType rule of FlashAttentionHelper.cpp).
  // CAPTURE SAFETY: a call-local unique_ptr would be freed after this block, but CUDA graph
  // capture records the device address. On every replay that address would be stale (freed
  // memory). Use a persistent AttentionWorkspace buffer instead — its device address is stable
  // across capture/replay cycles. The buffer is only reallocated when the shape or dtype changes
  // (workspace internally checks shape-key).
  if (hasAttentionBias && !kernelspec::isNativeFloatStorage(attentionBias->dataType())) {
    auto* workspace = AttentionWorkspace::getInstance();
    std::vector<sd::LongType> biasShapeVec(
        attentionBias->shapeOf(), attentionBias->shapeOf() + attentionBias->rankOf());
    const DataType biasAccType = queries->dataType() == DataType::DOUBLE ? DataType::DOUBLE : DataType::FLOAT32;
    NDArray* biasCastBuf = workspace->getBuffer(
        "dpa_v2_biasCast", biasShapeVec, biasAccType, block.launchContext());
    biasCastBuf->assign(attentionBias);
    attentionBias = biasCastBuf;
  }

  // V2 QUANTIZED decode read: the INT8 caches were written above. Q, the current K/V window, the
  // bias and the output stay in the query dtype; only the cache rows are INT8, dequantized with
  // their FLOAT32 scales inside the kernel. This runs before the K/V auto-cast below so a window
  // cast can use persistent workspace buffers (same capture-safety rule as the bias cast above).
  // qMask, vMask and training dropout follow the float route's forwardMasked contract exactly
  // (FlashAttentionHelper::forwardMaskedQuantised); without them the fused kernel runs alone.
  if (useQuantisedKv && useInPlaceKv) {
    REQUIRE_TRUE(applyScoresOut->dataType() == queries->dataType(), 0,
                 "dot_product_attention_v2: the INT8 KV cache path writes the query dtype %i, got output dtype %i",
                 static_cast<int>(queries->dataType()), static_cast<int>(applyScoresOut->dataType()));
    auto* workspace = AttentionWorkspace::getInstance();
    auto windowInQueryType = [&](NDArray* window, const char* bufferKey) -> NDArray* {
      if (window->dataType() == queries->dataType()) return window;
      std::vector<sd::LongType> windowShape(window->shapeOf(), window->shapeOf() + window->rankOf());
      NDArray* castBuf = workspace->getBuffer(bufferKey, windowShape, queries->dataType(), block.launchContext());
      castBuf->assign(window);
      return castBuf;
    };
    NDArray* keyWindow = windowInQueryType(keys, "dpa_v2_quantKeyWindowCast");
    NDArray* valueWindow = windowInQueryType(values, "dpa_v2_quantValueWindowCast");
    NDArray* quantBias = hasAttentionBias ? attentionBias : nullptr;

    if (!hasInputMasks && !applyDropout) {
      // No masks and no training dropout: the single fused quantised decode kernel, nothing else. Query row qi of
      // a W-row window attends the history and window rows up to its own position when useCausalMask (the
      // in-window causal mask), and the whole written prefix otherwise (an additive bias then masks, as for W = 1).
#if defined(__CUDACC__) || defined(SD_CUDA)
      fusedGQADecodeQuantisedCuda(queries, keyCache, keyScaleCache, valueCache, valScaleCache, applyScoresOut, scale,
                                  block.launchContext(), quantBias, keyWindow, valueWindow, currentKvPosition,
                                  attentionScores, attentionLogits, kvQuantFormat, config.isCausal, config.windowSize,
                                  config.sparseBlockIndices, config.sparseBlockSize, cachePosBatchStride);
#else
      helpers::fusedGQADecodeQuantisedCpu(queries, keyCache, keyScaleCache, valueCache, valScaleCache, applyScoresOut,
                                          scale, quantBias, block.launchContext(), keyWindow, valueWindow,
                                          currentKvPosition, attentionScores, attentionLogits, kvQuantFormat,
                                          config.isCausal, config.windowSize,
                                          config.sparseBlockIndices, config.sparseBlockSize, cachePosBatchStride);
#endif
      if (dropoutMask != nullptr) {
        // No dropout was applied (inference or p == 0): every weight is kept.
        double one = 1.0;
        dropoutMask->assign(one);
      }
      if (outputGate != nullptr) {
        FlashAttentionHelper::applyOutputGate(applyScoresOut, outputGate, block.launchContext());
      }
    } else {
      // Masks and/or training dropout: the float in-place forwardMasked contract over the INT8
      // caches (key mask -> exclusion bias added to the bias, dropout keep mask + 1 / (1 - p),
      // query mask on the output), through the same shared helpers.
      config.currentKeyWindow = keyWindow;
      config.currentValueWindow = valueWindow;
      FlashAttentionHelper::QuantisedKv quantisedKv;
      quantisedKv.keyCache = keyCache;
      quantisedKv.keyScaleCache = keyScaleCache;
      quantisedKv.valueCache = valueCache;
      quantisedKv.valueScaleCache = valScaleCache;
      quantisedKv.quantFormat = kvQuantFormat;
      FlashAttentionHelper::forwardMaskedQuantised(queries, quantisedKv, applyScoresOut, config, qMask, vMask, dropout,
                                                   training, block.randomGenerator(), attentionScores, attentionLogits,
                                                   dropoutMask, block.launchContext(), quantBias);
    }

    // The rank-4 requirement above rules out the rank-2 reshape and K/V casts, so
    // only the auto-promotion and sliced-bias allocations can be live here. The attention kernels read
    // them asynchronously on the op's stream: they are retired behind that work (a view only loses its object),
    // not freed by a plain delete that nothing orders after it.
    if (promotedV) MmulHelper::deleteTemporary(valuesOrig);
    if (outputGateReshaped != nullptr) MmulHelper::deleteTemporary(outputGateReshaped);
    if (promotedK) MmulHelper::deleteTemporary(promotedKPtr);
    MmulHelper::deleteTemporary(slicedBiasOwner);
    return sd::Status::OK;
  }

  // Auto-cast K/V to match Q dtype when they differ (e.g. FusedRoPE promotes
  // Q/K to FLOAT while V stays HALF, or GraphOptimizer strips type casts).
  // This mirrors how MmulHelper handles mixed dtypes via pickPairwiseResultType.
  // Without this, CUDA kernels would reinterpret_cast the wrong dtype → silent corruption.
  NDArray* keysCastOwner = nullptr;
  NDArray* valuesCastOwner = nullptr;
  // Save pre-cast pointers for reshape cleanup (reshapedQ path).
  // After cast, `keys`/`values` will point to new allocations, but the
  // reshapedQ cleanup must still delete the original reshape results.
  NDArray* keysPreCast = keys;
  NDArray* valuesPreCast = values;
#if !defined(SD_CUDA) && !defined(SD_VULKAN)
  const bool canPrefixHostCast =
      useInPlaceKv && !useQuantisedKv && !hasInputMasks && !applyDropout && isRank4 &&
      cachePosBatchStride == 0 &&
      currentKeyWindow != nullptr && currentValueWindow != nullptr &&
      kernelspec::isNativeFloatStorage(queries->dataType()) &&
      keys->ordering() == 'c' && !keys->isView() &&
      values->ordering() == 'c' && !values->isView();
  const LongType hostPos =
      (canPrefixHostCast && currentKvPosition != nullptr)
          ? *reinterpret_cast<const LongType*>(currentKvPosition)
          : static_cast<LongType>(0);
  const LongType hostWrittenKV =
      canPrefixHostCast
          ? sd::math::sd_max<LongType>(static_cast<LongType>(0),
                                       hostPos + currentKeyWindow->sizeAt(1))
          : static_cast<LongType>(0);
#endif
#if defined(SD_CUDA)
  // On CUDA output-only paths (no masks, no dropout, no materialized scores/logits),
  // FlashAttentionHelper::forward4D / fusedGQADecodeCuda natively reads HALF/BFLOAT16 KV
  // caches with FLOAT32 queries (both in-place KV cache and direct GQA/prefill/decode),
  // avoiding full [B, maxKvLen, kvHeads, D] HALF->FLOAT32 workspace casts on every call
  // and preventing those casts from being baked into DSP CUDA graphs.
  const bool validGqaHeads =
      isRank4 && config.numKvHeads > 0 && config.numHeads > 0 && (config.numHeads % config.numKvHeads == 0);
  const LongType hpk = validGqaHeads ? (config.numHeads / config.numKvHeads) : 0;
  const bool supportedMixedDirect =
      useInPlaceKv || queries->sizeAt(1) == 1 || hpk > 1 || queries->sizeAt(1) >= 32;
  const bool nativeMixedKvCuda =
      validGqaHeads && supportedMixedDirect && !hasInputMasks && !applyDropout &&
      attentionScores == nullptr && attentionLogits == nullptr &&
      queries->dataType() == DataType::FLOAT32 && applyScoresOut->dataType() == DataType::FLOAT32 &&
      keys->dataType() == values->dataType() &&
      (keys->dataType() == DataType::HALF || keys->dataType() == DataType::BFLOAT16) &&
      !keys->isEmpty() && !values->isEmpty();

  // CAPTURE SAFETY: a call-local keys->cast()/values->cast() allocates a fresh temporary buffer on
  // every call (and frees it via MmulHelper::deleteTemporary at op exit). Under CUDA graph capture
  // (e.g. LFM2/GGUF FP16 KV caches with FP32 FusedRoPE queries), casting full KV caches overflows
  // tl_captureWorkspace and/or bakes freed temporary addresses into the graph. Use a persistent,
  // shape-qualified AttentionWorkspace buffer instead — warmed up before capture, zero allocations
  // during capture, and kept alive for the plan stream scope.
  auto castKvViaWorkspace = [&](NDArray* src, const char* prefix) -> NDArray* {
    auto* workspace = AttentionWorkspace::getInstance();
    std::vector<sd::LongType> shape(src->shapeOf(), src->shapeOf() + src->rankOf());
    std::string key(prefix);
    for (sd::LongType dim : shape) {
      key += '_';
      key += std::to_string(dim);
    }
    NDArray* castBuf = workspace->getBuffer(key, shape, queries->dataType(), block.launchContext());
    castBuf->assign(src);
    return castBuf;
  };
#endif
  if (pendingInPlaceKvWrite) {
    bool fuseKvWrite = false;
#if defined(SD_CUDA)
    if (!hasInputMasks && !applyDropout && isRank4 &&
        queries->sizeAt(0) > 0 && queries->sizeAt(1) >= 1 && queries->sizeAt(1) < 32 &&
        queries->sizeAt(2) > 0 && queries->sizeAt(3) > 0 &&
        values->sizeAt(3) > 0 && validGqaHeads &&
        attentionScores == nullptr && attentionLogits == nullptr &&
        currentKeyWindow != nullptr && currentValueWindow != nullptr &&
        !currentKeyWindow->isEmpty() && !currentValueWindow->isEmpty() &&
        currentKeyWindow->dataType() == queries->dataType() &&
        currentValueWindow->dataType() == queries->dataType() &&
        currentKeyWindow->dataBuffer() != keyCache->dataBuffer() &&
        currentValueWindow->dataBuffer() != valueCache->dataBuffer() &&
        (keys->dataType() == queries->dataType() || nativeMixedKvCuda)) {
      fuseKvWrite = true;
    }
#endif
    if (fuseKvWrite) {
      config.writeCurrentToCacheCode = KERNEL_STATUS_KV_IN_PLACE_WRITE_BSHD;
    } else {
      helpers::kvInPlaceWriteBSHDPair(keyCache, pendingKeysSrc, valueCache, pendingValuesSrc,
                                       currentKvPosition, block.launchContext(), cachePosBatchStride);
    }
  }
  if (keys->dataType() != queries->dataType()) {
#if defined(SD_CUDA)
    if (!nativeMixedKvCuda) {
      if (!keys->isEmpty()) {
        keys = castKvViaWorkspace(keys, "dpa_v2_keyCast");
      } else {
        keysCastOwner = keys->cast(queries->dataType());
        keys = keysCastOwner;
      }
    }
#elif !defined(SD_VULKAN)
    if (canPrefixHostCast && kernelspec::isNativeFloatStorage(keys->dataType())) {
      keys = castInPlaceKvPrefixHost_(keys, queries->dataType(), hostWrittenKV, block.launchContext(), false);
    } else {
      keysCastOwner = keys->cast(queries->dataType());
      keys = keysCastOwner;
    }
#else
    keysCastOwner = keys->cast(queries->dataType());
    keys = keysCastOwner;
#endif
  }
  if (values->dataType() != queries->dataType()) {
#if defined(SD_CUDA)
    if (!nativeMixedKvCuda) {
      if (!values->isEmpty()) {
        values = castKvViaWorkspace(values, "dpa_v2_valueCast");
      } else {
        valuesCastOwner = values->cast(queries->dataType());
        values = valuesCastOwner;
      }
    }
#elif !defined(SD_VULKAN)
    if (canPrefixHostCast && kernelspec::isNativeFloatStorage(values->dataType())) {
      values = castInPlaceKvPrefixHost_(values, queries->dataType(), hostWrittenKV, block.launchContext(), true);
    } else {
      valuesCastOwner = values->cast(queries->dataType());
      values = valuesCastOwner;
    }
#else
    valuesCastOwner = values->cast(queries->dataType());
    values = valuesCastOwner;
#endif
  }

  // One contract on every route (CPU, CUDA; the oneDNN sdpa helper matches it):
  //  - no masks and no training dropout: the flash helper (additive bias supported);
  //  - otherwise forwardMasked, with or without an in-place KV cache: logits = scale * Q K^T +
  //    bias + exclusion(vMask) (-inf for a masked key, added before the causal exclusion and the
  //    softmax), a fully masked row gives zero weights and a zero output, training dropout
  //    keeps a weight with probability 1 - p and scales it by 1 / (1 - p), and qMask multiplies
  //    the output as Keras does (output = (Pd V) * qMask[..., None]; the returned weights are not
  //    query-masked). The INT8 cache returned above, so the caches here are float.
  // useFlashAttention (B_ARG(2)) selected between two identical helper calls; it stays accepted
  // for graph compatibility and no longer changes the result.
  (void)useFlashAttention;
  if (!hasInputMasks && !applyDropout) {
    // Materialize auxiliary arrays when demanded by the graph. The DSP executor supplies
    // shape-preserving empty placeholders for dead inference-only outputs; the fused helper
    // treats those placeholders as not requested and avoids quadratic storage.
    FlashAttentionHelper::forward(queries, keys, values, applyScoresOut, config,
                                  nullptr, attentionScores, attentionLogits,
                                  block.launchContext(), attentionBias);
    if (dropoutMask != nullptr) {
      // No dropout was applied (inference or p == 0): every weight is kept.
      double one = 1.0;
      dropoutMask->assign(one);
    }
  } else {
    FlashAttentionHelper::forwardMasked(queries, keys, values, applyScoresOut, config, qMask, vMask,
                                        dropout, training, block.randomGenerator(), attentionScores,
                                        attentionLogits, dropoutMask, block.launchContext(),
                                        hasAttentionBias ? attentionBias : nullptr);
  }

  // Cleanup reshaped arrays and restore output shapes.
  // Use pre-cast pointers: if K/V were auto-cast, `keys`/`values` now point to
  // the cast copies (freed below as keysCastOwner/valuesCastOwner), while
  // keysPreCast/valuesPreCast still hold the reshape results that must be freed here.
  // Every array freed below is read by the helper's kernels asynchronously on the op's stream, so each is retired
  // behind that work by MmulHelper::deleteTemporary instead of a plain delete (a view only loses its object).
  if (outputGateReshaped != nullptr) {
    MmulHelper::deleteTemporary(outputGateReshaped);
  }
  if(reshapedQ) {
    MmulHelper::deleteTemporary(queries);
    MmulHelper::deleteTemporary(valuesPreCast);
    if(block.width() > 2) {
      MmulHelper::deleteTemporary(keysPreCast);
    }
    MmulHelper::deleteTemporary(qMaskReshaped);
    MmulHelper::deleteTemporary(vMaskReshaped);

    // Restore original shapes for outputs
    applyScoresOut->reshapei('c', {applyScoresOut->sizeAt(1), applyScoresOut->sizeAt(2)});
    if (attentionLogits != nullptr) {
      attentionLogits->reshapei('c', {attentionLogits->sizeAt(1), attentionLogits->sizeAt(2)});
    }
    if (attentionScores != nullptr) {
      attentionScores->reshapei('c', {attentionScores->sizeAt(1), attentionScores->sizeAt(2)});
    }
    if (dropoutMask != nullptr) {
      dropoutMask->reshapei('c', {dropoutMask->sizeAt(1), dropoutMask->sizeAt(2)});
    }
  }

  // Cleanup auto-promoted V/K arrays.
  // IMPORTANT: Use promotedKPtr, NOT `keys`. The `keys` pointer may have been
  // overwritten by `keys = keyCache` in the in-place KV-cache path, which would
  // cause us to delete a live INPUT_VARIABLE and corrupt subsequent executions.
  if (promotedV) MmulHelper::deleteTemporary(valuesOrig);
  if (promotedK) MmulHelper::deleteTemporary(promotedKPtr);
  MmulHelper::deleteTemporary(slicedBiasOwner);
  MmulHelper::deleteTemporary(keysCastOwner);
  MmulHelper::deleteTemporary(valuesCastOwner);

  return sd::Status::OK;
}

DECLARE_TYPES(dot_product_attention_v2) {
  // Training-mode dropout (T_ARG(1) = p > 0 and B_ARG(1) = training) draws the keep mask from
  // block.randomGenerator() and advances it by rewindH(batch * heads * seqQ * seqKV): the op is
  // STATEFUL exactly for those arguments. The gate lets plan compilers clear the trait per call,
  // so inference attention stays device-capturable and constant-foldable.
  getOpDescriptor()->addTraits(OP_TRAIT_ATTENTION | OP_TRAIT_FULLY_WRITING | OP_TRAIT_STATEFUL);
  getOpDescriptor()->setRandomStateArgumentGate(1, 1);
  // Cache-form attention (key/value caches 5/6 of rank >= 2 and a non-empty cache_position 7)
  // writes both caches in place, and with an INT8 key cache also the separate scale caches
  // (9/10, row-inline scales when absent). These guards are exactly the op body's useInPlaceKv
  // and useQuantisedKv conditions, so prefill and bias-only forms publish nothing.
  getOpDescriptor()->addInputWrites({5, 6}, {{5, 2}, {6, 2}, {7, 0}});
  getOpDescriptor()->addInputWrites({9, 10}, {{5, 2}, {6, 2}, {7, 0}}, 5, DataType::INT8);
  getOpDescriptor()
      ->setAllowedInputTypes(0, {ALL_FLOATS})                  // queries
      ->setAllowedInputTypes(1, {ALL_FLOATS})                  // values
      ->setAllowedInputTypes(2, {ALL_FLOATS})                  // keys
      ->setAllowedInputTypes(3, {ALL_FLOATS, ALL_INTS, BOOL})  // queryMask (optional)
      ->setAllowedInputTypes(4, {ALL_FLOATS, ALL_INTS, BOOL})  // valueMask (optional)
      // V2 quantised caches are INT8-typed whatever their codes: INT8 codes, the FP8 (E4M3 / E5M2) bytes of
      // kv_cache_quantize, or its INT4 packed nibbles, selected by I_ARG(1) (a helpers::KVQuantFormat; absent = INT8).
      ->setAllowedInputTypes(5, {ALL_FLOATS, ALL_INTS, BOOL, INT8})  // attentionBias/keyCache (V2: INT8/FP8/INT4 bytes)
      ->setAllowedInputTypes(6, {ALL_FLOATS, ALL_INTS, BOOL, INT8})  // valueCache (V2: INT8/FP8/INT4 bytes)
      ->setAllowedInputTypes(7, {ALL_INTS})                    // cache_position (optional): any integer dtype, read as INT64 (helpers/kv_position.h)
      ->setAllowedInputTypes(8, {ALL_FLOATS, ALL_INTS, BOOL})  // attention bias with KV cache (optional)
      ->setAllowedInputTypes(9, {DataType::FLOAT32})           // V2: separate key scale cache (optional)
      ->setAllowedInputTypes(10, {DataType::FLOAT32})          // V2: separate value scale cache (optional)
      ->setAllowedInputTypes(11, {ALL_FLOATS})                 // outputGate (optional): output *= sigmoid(gate)
      ->setAllowedOutputTypes({ALL_FLOATS})
      // KV cache mode (cache_position input 7 wired): key/value caches (5/6) and
      // the V2 scale caches (9/10) are written in place at cache_position.
      // Below width 8, input 5 is a plain attention bias and nothing is mutated.
      ->setInPlaceWrittenInputs({5, 6, 9, 10}, 8)
      // Overwriting rows [cache_position .. cache_position + seqLen) is idempotent
      // across pre-capture warmup + delivery replay (never reads pre-overwrite rows).
      ->setIdempotentInPlaceWrittenInputs({5, 6, 9, 10}, 8)
      // Same KV/scale-cache writes, declared separately for
      // writesCallerOwnedAttentionState's cross-device-homing exclusion
      // (AttentionWriteContract.cpp) -- see OpDescriptor::addCallerOwnedStateWrite.
      ->addCallerOwnedStateWrite(8, {5, 6, 9, 10})
      // Shape fn reads only input shapes and args, never any tensor values (e.g. device-resident cache_position).
      ->setShapeValueInputs({})
      ;
}

DECLARE_SHAPE_FN(dot_product_attention_v2) {
  auto queriesType = ArrayOptions::dataType(inputShape->at(0));
  // Output/scores dtype MUST equal the QUERIES dtype. The runtime (CUSTOM_OP_IMPL) auto-casts
  // K and V to the queries dtype — NOT to the widest of Q/K/V — so the fused CUDA kernels and
  // the cuBLAS/matmul fallback both compute in and write queries-typed results. Allocating the
  // output as the widest type (e.g. DOUBLE when Q=FLOAT but K/V default to DOUBLE) made a FLOAT
  // kernel write into a DOUBLE buffer: the 4-byte writes land in the first half of each 8-byte
  // slot, so the result reads back as reinterpreted garbage/denormals for the first half of the
  // elements and untouched zeros for the rest (manifested as an all-near-zero attention output).
  // Keep this in lockstep with the K/V auto-cast in CUSTOM_OP_IMPL.
  auto firstInputType = queriesType;
  auto queriesShape = inputShape->at(0);
  auto valuesShape = inputShape->at(1);
  auto keysShape = block.width() > 2 ? inputShape->at(2) : valuesShape;

  auto dropout = block.numT() > 1 ? block.getTArguments()->at(1) : 0.0;

  // Check for in-place KV cache mode: when cache_position (input 7) is present
  // with keyCache (input 5) and valueCache (input 6), Tv = cache seq dim.
  // Guard with rankOf() >= 2: empty/rank-0 arrays may lose the EMPTY flag through
  // DSP slot wiring, so isEmpty() alone is insufficient.
  auto input5Shape = block.width() > 5 ? inputShape->at(5) : nullptr;
  bool input5Valid = (input5Shape != nullptr && !shape::isEmpty(input5Shape) && shape::rank(input5Shape) >= 2);
  bool hasInPlaceKv = (block.width() > 7 && input5Valid);
  auto keyCacheShapePtr = input5Valid ? input5Shape : nullptr;

  // For rank 4: [batch, seq_len, numHeads, headDim] (BSHD)
  // For rank 3: [batch, seq_len, features]
  // For rank 2: [seq_len, features] - treated as batch=1
  std::vector<sd::LongType> outShape;
  std::vector<sd::LongType> scoresShape;

  if(shape::rank(queriesShape) == 4) {
    // Rank 4: [batch, Tq, numHeads, headDim] (BSHD format)
    sd::LongType batchSize = shape::sizeAt(queriesShape, static_cast<sd::LongType>(0));
    sd::LongType tq = shape::sizeAt(queriesShape, static_cast<sd::LongType>(1));
    sd::LongType numHeads = shape::sizeAt(queriesShape, static_cast<sd::LongType>(2));
    sd::LongType headDim = shape::sizeAt(queriesShape, static_cast<sd::LongType>(3));
    sd::LongType tv = (hasInPlaceKv && keyCacheShapePtr != nullptr)
                       ? shape::sizeAt(keyCacheShapePtr, static_cast<sd::LongType>(1))
                       : shape::sizeAt(valuesShape, static_cast<sd::LongType>(1));

    // The output has the query's rows and heads, but V's feature extent.
    const auto kvHeads = shape::rank(keysShape) == 4 ? shape::sizeAt(keysShape, static_cast<LongType>(2))
        : headDim > 0 ? shape::sizeAt(keysShape, static_cast<LongType>(2)) / headDim : 0;
    REQUIRE_TRUE(kvHeads > 0, 0, "dot_product_attention_v2: KV head count must be positive");
    const auto valueDim = shape::rank(valuesShape) == 4 ? shape::sizeAt(valuesShape, static_cast<LongType>(3))
        : shape::sizeAt(valuesShape, static_cast<LongType>(2)) / kvHeads;
    outShape = {batchSize, tq, numHeads, valueDim};
    // Attention scores shape: [batch, numHeads, Tq, Tv] (per-head scores)
    scoresShape = {batchSize, numHeads, tq, tv};
  } else if(shape::rank(queriesShape) == 3) {
    sd::LongType batchSize = shape::sizeAt(queriesShape, static_cast<sd::LongType>(0));
    sd::LongType tq = shape::sizeAt(queriesShape, static_cast<sd::LongType>(1));
    sd::LongType tv = (hasInPlaceKv && keyCacheShapePtr != nullptr)
                       ? shape::sizeAt(keyCacheShapePtr, static_cast<sd::LongType>(1))
                       : shape::sizeAt(valuesShape, static_cast<sd::LongType>(1));
    sd::LongType dim = shape::sizeAt(valuesShape, static_cast<sd::LongType>(2));

    outShape = {batchSize, tq, dim};
    scoresShape = {batchSize, tq, tv};
  } else {
    sd::LongType tq = shape::sizeAt(queriesShape, static_cast<sd::LongType>(0));
    sd::LongType tv = (hasInPlaceKv && keyCacheShapePtr != nullptr)
                       ? shape::sizeAt(keyCacheShapePtr, static_cast<sd::LongType>(0))
                       : shape::sizeAt(valuesShape, static_cast<sd::LongType>(0));
    sd::LongType dim = shape::sizeAt(valuesShape, static_cast<sd::LongType>(1));

    outShape = {tq, dim};
    scoresShape = {tq, tv};
  }

  auto outputShapeInfo = ConstantShapeHelper::getInstance().createShapeInfo(firstInputType, 'c', outShape);
  auto attentionScoresShapeInfo = ConstantShapeHelper::getInstance().createShapeInfo(firstInputType, 'c', scoresShape);
  auto attentionLogitsShapeInfo = ConstantShapeHelper::getInstance().createShapeInfo(firstInputType, 'c', scoresShape);

  if(dropout > 0) {
    auto dropoutMaskShapeInfo = ConstantShapeHelper::getInstance().createShapeInfo(firstInputType, 'c', scoresShape);
    return SHAPELIST(outputShapeInfo, attentionScoresShapeInfo, attentionLogitsShapeInfo, dropoutMaskShapeInfo);
  } else {
    return SHAPELIST(outputShapeInfo, attentionScoresShapeInfo, attentionLogitsShapeInfo);
  }
}

CUSTOM_OP_IMPL(dot_product_attention_v2_bp, -2, -1, false, 0, -2) {
  // Inputs (DotProductAttentionV2Bp): 0 queries, 1 values, 2 keys, 3 forward output, 4 forward
  // weights, 5 forward logits, 6 eps = dL/d(output), 7 dropout keep mask, 8 query mask,
  // 9 value mask, 10 the forward's additive attention bias (optional); absent optional inputs
  // arrive as empty arrays. Outputs: dL/dq, dL/dv, dL/dk, plus dL/dBias (output 3, the bias's
  // shape) when input 10 is a bias.
  //
  // One gradient definition for every rank, CPU and CUDA (FlashAttentionHelper::backward):
  //  - P = softmax(forward logits): the logits carry the scale, the additive bias, the value-mask
  //    exclusion and the causal exclusion as -inf, so P is exactly the forward's. Without logits
  //    they are recomputed as scale * Q K^T + bias + exclusion(vMask) with the right-aligned
  //    causal mask, the bias read exactly as the forward reads it (ONNX [..., Tv, Tq] flipped).
  //  - dL/dBias = dL/dlogits = P * (dP - rowsum(dP * P)), summed over the bias's broadcast dims.
  //  - training dropout p: Pd = P * M / (1 - p) with the forward's keep mask M (input 7), so
  //    dV = Pd^T eps and dP = (eps V^T) * M / (1 - p);
  //  - dS = P * (dP - rowsum(dP * P)) * scale, dQ = dS K, dK = dS^T Q. A fully masked row has
  //    P = 0: zero gradient, never NaN.
  //  - the forward multiplied its output by the query mask (Keras), so the attention's output
  //    gradient is eps * qMask[..., None]: a masked query row gets zero dQ and adds nothing to
  //    dK, dV or dL/dBias. The mask itself gets no gradient.
  auto queriesIn = INPUT_VARIABLE(0);
  auto valuesIn = INPUT_VARIABLE(1);
  auto keysIn = INPUT_VARIABLE(2);
  auto epsIn = INPUT_VARIABLE(6);
  NDArray* logitsIn = block.width() > 5 ? INPUT_VARIABLE(5) : nullptr;
  NDArray* keepMaskIn = block.width() > 7 ? INPUT_VARIABLE(7) : nullptr;
  NDArray* qMaskIn = block.width() > 8 ? INPUT_VARIABLE(8) : nullptr;
  NDArray* vMaskIn = block.width() > 9 ? INPUT_VARIABLE(9) : nullptr;
  if (logitsIn != nullptr && (logitsIn->isEmpty() || logitsIn->lengthOf() == 0)) logitsIn = nullptr;
  if (keepMaskIn != nullptr && (keepMaskIn->isEmpty() || keepMaskIn->lengthOf() == 0)) keepMaskIn = nullptr;
  // SameDiff may hand a rank-0 scalar placeholder for a null mask (as in the forward).
  if (qMaskIn != nullptr && (qMaskIn->isEmpty() || qMaskIn->rankOf() == 0)) qMaskIn = nullptr;
  if (vMaskIn != nullptr && (vMaskIn->isEmpty() || vMaskIn->rankOf() == 0)) vMaskIn = nullptr;
  NDArray* biasIn = block.width() > 10 ? INPUT_VARIABLE(10) : nullptr;
  if (biasIn != nullptr && (biasIn->isEmpty() || biasIn->lengthOf() == 0)) biasIn = nullptr;

  auto dLdq = OUTPUT_VARIABLE(0);
  auto dLdv = OUTPUT_VARIABLE(1);
  auto dLdk = OUTPUT_VARIABLE(2);
  // dL/dBias is output 3 whenever input 10 is passed (the shape function's fourth output, empty
  // for an empty bias); a fast-path caller may hand only 3 outputs and then requests no bias
  // gradient.
  const int numOutputs = block.outputWidth() > 0 ? static_cast<int>(block.outputWidth())
                                                 : (block.width() > 10 ? 4 : 3);
  NDArray* dLdBias = biasIn != nullptr && numOutputs > 3 ? OUTPUT_VARIABLE(3) : nullptr;
  if (dLdBias != nullptr && dLdBias->isEmpty()) dLdBias = nullptr;

  const int qRank = queriesIn->rankOf();
  REQUIRE_TRUE(qRank >= 2 && qRank <= 4, 0, "dot_product_attention_v2_bp: input rank must be 2, 3 or 4, got %i",
               qRank);
  REQUIRE_TRUE(queriesIn->isR() && keysIn->isR() && valuesIn->isR() && epsIn->isR(), 0,
               "dot_product_attention_v2_bp: queries, keys, values and eps must be floating point");

  // T_ARG order: scale, dropout (the forward's); B_ARG order: useCausalMask, training.
  const double scaleArg = block.numT() > 0 ? T_ARG(0) : 1.0;
  const double dropout = block.numT() > 1 ? T_ARG(1) : 0.0;
  REQUIRE_TRUE(dropout >= 0.0 && dropout <= 1.0, 0,
               "dot_product_attention_v2_bp: the dropout (drop) probability must be in [0, 1], got %f", dropout);
  const bool useCausalMask = block.numB() > 0 ? B_ARG(0) : false;
  const bool training = block.numB() > 1 ? B_ARG(1) : false;
  const LongType slidingWindowArg = block.numI() > 0 ? INT_ARG(0) : 0;
  REQUIRE_TRUE(slidingWindowArg >= 0 && slidingWindowArg <= static_cast<LongType>(std::numeric_limits<int>::max()), 0,
               "dot_product_attention_v2_bp: sliding window size %lld (I_ARG(0)) must be in [0, %d]",
               (long long)slidingWindowArg, std::numeric_limits<int>::max());
  const int windowSize = static_cast<int>(slidingWindowArg);

  // Views (never in-place reshapes of the caller's arrays). An input that cannot be viewed in
  // the new shape is read from a contiguous copy; a gradient that cannot be viewed is computed
  // into a contiguous temporary and assigned back afterwards.
  // Every array in `owned` is read by kernels queued on the op's stream (the helper's backward and the write-back
  // assigns below), so they are retired behind that work by MmulHelper::deleteTemporary before the op returns, not
  // freed by a destructor that nothing orders after it. A view only loses its object.
  std::vector<NDArray*> owned;
  std::vector<std::pair<NDArray*, NDArray*>> writeBack;  // (temporary, caller gradient)
  auto inputAs = [&](NDArray* arr, std::vector<sd::LongType> shape) -> NDArray* {
    NDArray* view = arr->reshape(arr->ordering(), shape, false);
    if (view->getDataBuffer() == arr->getDataBuffer()) {
      owned.emplace_back(view);
      return view;
    }
    delete view;
    // dup() already returns an owned, populated NDArray*; take it directly. Wrapping it
    // in `new NDArray(...)` would allocate independent uninitialized storage instead of
    // the contiguous copy.
    owned.emplace_back(arr->dup('c'));
    NDArray* contiguous = owned.back();
    owned.emplace_back(contiguous->reshape('c', shape, false));
    return owned.back();
  };
  auto gradientAs = [&](NDArray* arr, std::vector<sd::LongType> shape) -> NDArray* {
    NDArray* view = arr->reshape(arr->ordering(), shape, false);
    if (view->getDataBuffer() == arr->getDataBuffer()) {
      owned.emplace_back(view);
      return view;
    }
    delete view;
    owned.emplace_back(new NDArray('c', shape, arr->dataType(), block.launchContext()));
    writeBack.emplace_back(owned.back(), arr);
    return owned.back();
  };

  NDArray* q = queriesIn;
  NDArray* k = keysIn;
  NDArray* v = valuesIn;
  NDArray* eps = epsIn;
  NDArray* gq = dLdq;
  NDArray* gk = dLdk;
  NDArray* gv = dLdv;
  NDArray* logits = logitsIn;
  NDArray* keepMask = keepMaskIn;
  NDArray* vMask = vMaskIn;
  if (qRank == 2) {
    // Batchless [seq, features]: the unit batch axis, as in the forward.
    auto lift = [](NDArray* a) { return std::vector<sd::LongType>{1, a->sizeAt(0), a->sizeAt(1)}; };
    q = inputAs(queriesIn, lift(queriesIn));
    k = inputAs(keysIn, lift(keysIn));
    v = inputAs(valuesIn, lift(valuesIn));
    eps = inputAs(epsIn, lift(epsIn));
    gq = gradientAs(dLdq, lift(dLdq));
    gk = gradientAs(dLdk, lift(dLdk));
    gv = gradientAs(dLdv, lift(dLdv));
    if (logits != nullptr && logits->rankOf() == 2) logits = inputAs(logitsIn, lift(logitsIn));
    if (keepMask != nullptr && keepMask->rankOf() == 2) keepMask = inputAs(keepMaskIn, lift(keepMaskIn));
    if (vMask != nullptr && vMask->rankOf() == 2) vMask = inputAs(vMaskIn, lift(vMaskIn));
  } else if (qRank == 4) {
    // The forward auto-promotes flat rank-3 K/V [batch, seq, kvHeads * headDim] to BSHD.
    const sd::LongType headDim = queriesIn->sizeAt(3);
    auto promote = [&](NDArray* in, NDArray* grad, NDArray*& viewIn, NDArray*& viewGrad, LongType features) {
      if (in->rankOf() != 3) return;
      REQUIRE_TRUE(features > 0 && in->sizeAt(2) % features == 0, 0,
                   "dot_product_attention_v2_bp: packed width must divide into its head feature extent");
      std::vector<sd::LongType> shape4 = {in->sizeAt(0), in->sizeAt(1), in->sizeAt(2) / features, features};
      viewIn = inputAs(in, shape4);
      viewGrad = gradientAs(grad, shape4);
    };
    promote(keysIn, dLdk, k, gk, headDim);
    const LongType kvHeads = k->sizeAt(2);
    REQUIRE_TRUE(kvHeads > 0, 0, "dot_product_attention_v2_bp: KV head count must be positive");
    promote(valuesIn, dLdv, v, gv, valuesIn->sizeAt(2) / kvHeads);
  }

  if (qMaskIn != nullptr) {
    // The forward's query mask read the same way: [batch, seqQ], [seqQ] or a scalar with extra unit
    // dims outside them, a batchless call's rank-2 mask lifted by the unit batch axis first. The
    // mask (in eps's dtype) and eps * mask live in persistent workspace buffers, as the forward's
    // intermediates do, so a captured backward replays stable addresses.
    std::vector<sd::LongType> s(qMaskIn->shapeOf(), qMaskIn->shapeOf() + qMaskIn->rankOf());
    if (qRank == 2 && s.size() == 2) s.insert(s.begin(), 1);
    while (s.size() > 2 && s.back() == 1) s.pop_back();
    while (s.size() > 2 && s.front() == 1) s.erase(s.begin());
    REQUIRE_TRUE(s.size() <= 2, 0,
                 "dot_product_attention_v2_bp: the query mask (rank %i) must be [batch, seqQ], [seqQ] or a scalar",
                 qMaskIn->rankOf());
    // eps is [batch, seqQ, features] or [batch, seqQ, heads, headDim]: the mask broadcasts over the rest.
    std::vector<sd::LongType> maskShape(static_cast<size_t>(eps->rankOf()), 1);
    if (s.size() == 2) {
      maskShape[0] = s[0];
      maskShape[1] = s[1];
    } else if (s.size() == 1) {
      maskShape[1] = s[0];
    }
    REQUIRE_TRUE((maskShape[0] == 1 || maskShape[0] == eps->sizeAt(0)) &&
                     (maskShape[1] == 1 || maskShape[1] == eps->sizeAt(1)),
                 0,
                 "dot_product_attention_v2_bp: the query mask [%lld, %lld] does not broadcast to [batch %lld, seqQ "
                 "%lld]",
                 (long long)maskShape[0], (long long)maskShape[1], (long long)eps->sizeAt(0),
                 (long long)eps->sizeAt(1));
    auto* workspace = AttentionWorkspace::getInstance();
    std::vector<sd::LongType> maskInShape(qMaskIn->shapeOf(), qMaskIn->shapeOf() + qMaskIn->rankOf());
    NDArray* maskCast = workspace->getBuffer("dpa_v2_bp_queryMask", maskInShape, eps->dataType(), block.launchContext());
    maskCast->assign(qMaskIn);
    owned.emplace_back(maskCast->reshape('c', maskShape, false));
    std::vector<sd::LongType> epsShape(eps->shapeOf(), eps->shapeOf() + eps->rankOf());
    NDArray* maskedEps = workspace->getBuffer("dpa_v2_bp_maskedEps", epsShape, eps->dataType(), block.launchContext());
    eps->applyTrueBroadcast(sd::BroadcastOpsTuple::Multiply(), owned.back(), maskedEps, false);
    eps = maskedEps;
  }

  FlashAttentionHelper::Config config;
  // An auto scale (<= 0) is resolved by the helper as 1/sqrt(dim) in double, exactly as the
  // forward does.
  config.scale = scaleArg > 0.0 ? scaleArg : 0.0;
  config.isCausal = useCausalMask;
  config.dropout = training && dropout > 0.0 ? dropout : 0.0;
  config.windowSize = windowSize;
  config.numHeads = q->rankOf() == 4 ? static_cast<int>(q->sizeAt(2)) : 1;
  config.numKvHeads = k->rankOf() == 4 ? static_cast<int>(k->sizeAt(2)) : 1;
  // The bias and its gradient keep their own (unlifted) shapes: a batchless rank-2 call's
  // [Tq, Tv] bias is already the single-batch, single-head broadcast shape.
  FlashAttentionHelper::backward(eps, q, k, v, nullptr, nullptr, gq, gk, gv, config, block.launchContext(),
                                 logits, keepMask, vMask, biasIn, dLdBias);

  for (auto& pending : writeBack) {
    std::vector<sd::LongType> callerShape(pending.second->shapeOf(),
                                          pending.second->shapeOf() + pending.second->rankOf());
    NDArray* asCaller = pending.first->reshape('c', callerShape, false);
    pending.second->assign(asCaller);
    MmulHelper::deleteTemporary(asCaller);
  }

  // The views were pushed after the arrays they view: retire them first.
  for (auto it = owned.rbegin(); it != owned.rend(); ++it) MmulHelper::deleteTemporary(*it);

  return sd::Status::OK;
}

DECLARE_TYPES(dot_product_attention_v2_bp) {
  getOpDescriptor()
      ->setAllowedInputTypes(0, {ALL_FLOATS})                  // queries
      ->setAllowedInputTypes(1, {ALL_FLOATS})                  // values
      ->setAllowedInputTypes(2, {ALL_FLOATS})                  // keys
      ->setAllowedInputTypes(3, {ALL_FLOATS})                  // forward output
      ->setAllowedInputTypes(4, {ALL_FLOATS})                  // forward weights
      ->setAllowedInputTypes(5, {ALL_FLOATS})                  // forward logits
      ->setAllowedInputTypes(6, {ALL_FLOATS})                  // eps
      ->setAllowedInputTypes(7, {ALL_FLOATS, ALL_INTS, BOOL})  // dropout keep mask (optional)
      ->setAllowedInputTypes(8, {ALL_FLOATS, ALL_INTS, BOOL})  // query mask (optional)
      ->setAllowedInputTypes(9, {ALL_FLOATS, ALL_INTS, BOOL})  // value mask (optional)
      ->setAllowedInputTypes(10, {ALL_FLOATS, ALL_INTS, BOOL}) // forward attention bias (optional)
      ->setAllowedOutputTypes({ALL_FLOATS});
  getOpDescriptor()->addTraits(OP_TRAIT_ATTENTION | OP_TRAIT_FULLY_WRITING | OP_TRAIT_BACKWARD);
}

DECLARE_SHAPE_FN(dot_product_attention_v2_bp) {
  // dL/dq, dL/dv, dL/dk, plus output 3 = dL/dBias whenever input 10 is passed: the bias's shape
  // in the queries' dtype, or an empty array for an empty (absent) bias, so the output count
  // depends only on the input count (DotProductAttentionV2Bp declares 4 outputs with a bias input).
  if (block.width() > 10) {
    auto biasShape = inputShape->at(10);
    const auto queriesType = ArrayOptions::dataType(inputShape->at(0));
    sd::LongType* gradBiasShape = nullptr;
    if (shape::isEmpty(biasShape) || shape::length(biasShape) == 0) {
      gradBiasShape = ConstantShapeHelper::getInstance().emptyShapeInfo(queriesType);
    } else {
      std::vector<sd::LongType> biasDims(shape::shapeOf(biasShape), shape::shapeOf(biasShape) + shape::rank(biasShape));
      gradBiasShape = ConstantShapeHelper::getInstance().createShapeInfo(queriesType, 'c', biasDims);
    }
    return SHAPELIST(CONSTANT(inputShape->at(0)), CONSTANT(inputShape->at(1)), CONSTANT(inputShape->at(2)),
                     gradBiasShape);
  }
  return SHAPELIST(CONSTANT(inputShape->at(0)), CONSTANT(inputShape->at(1)), CONSTANT(inputShape->at(2)));
}

}  // namespace ops
}  // namespace sd

#endif
