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
// ONNX MultiHeadAttention op - takes pre-projected Q, K, V
// Compatible with Microsoft's ONNX MultiHeadAttention operator
//

#include <system/op_boilerplate.h>
#if NOT_EXCLUDED(OP_onnx_multi_head_attention)

#include <math/templatemath.h>
#include <helpers/FlashAttentionHelper.h>
#include <helpers/AttentionWorkspace.h>
#include <helpers/MmulHelper.h>
#include <ops/declarable/helpers/kv_scatter.h>
#include <ops/declarable/helpers/kv_window.h>
#include <ops/declarable/helpers/fused_llm_ops.h>
#include <array/HostActualScalar.h>
#include <ops/declarable/headers/nn.h>
#include <graph/DspDeviceDispatch.h>
#include <graph/kernelspec/NativeFloatStorage.h>
#include <ops/declarable/helpers/kv_position.h>
#include <execution/Threads.h>
#include <helpers/shape.h>
#include <system/Environment.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace sd {
namespace {
#if !defined(SD_CUDA) && !defined(SD_VULKAN)
// Fast 0-ULP bit-exact CPU BSHD [B, S, H, D] -> BHSD [B, H, S, D] contiguous row memcpy:
// replaces generic strided element-by-element assign on prefill present K/V outputs (60x/prefill).
bool tryFastCpuBshdToBhsdCopy_(NDArray* srcBshd, NDArray* dstBhsd) {
  if (srcBshd == nullptr || dstBhsd == nullptr) return false;
  if (srcBshd->rankOf() != 4 || dstBhsd->rankOf() != 4) return false;
  if (srcBshd->dataType() != dstBhsd->dataType() || srcBshd->isS()) return false;
  if (srcBshd->ordering() != 'c' || dstBhsd->ordering() != 'c') return false;
  if (!shape::strideDescendingCAscendingF(dstBhsd->shapeInfo())) return false;
  const LongType B = srcBshd->sizeAt(0);
  const LongType S = srcBshd->sizeAt(1);
  const LongType H = srcBshd->sizeAt(2);
  const LongType D = srcBshd->sizeAt(3);
  if (dstBhsd->sizeAt(0) != B || dstBhsd->sizeAt(1) != H ||
      dstBhsd->sizeAt(2) != S || dstBhsd->sizeAt(3) != D) return false;
  if (B <= 0 || S <= 0 || H <= 0 || D <= 0) return false;
  if (srcBshd->strideAt(3) != 1) return false;
  const size_t elemBytes = static_cast<size_t>(DataTypeUtils::sizeOfElement(srcBshd->dataType()));
  if (elemBytes == 0) return false;
  const auto* srcBytes = reinterpret_cast<const uint8_t*>(srcBshd->bufferWithOffset(0));
  auto* dstBytes = reinterpret_cast<uint8_t*>(dstBhsd->bufferWithOffset(0));
  if (srcBytes == nullptr || dstBytes == nullptr || srcBytes == dstBytes) return false;

  const size_t rowBytes = static_cast<size_t>(D) * elemBytes;
  const LongType srcS0 = srcBshd->strideAt(0) * static_cast<LongType>(elemBytes);
  const LongType srcS1 = srcBshd->strideAt(1) * static_cast<LongType>(elemBytes);
  const LongType srcS2 = srcBshd->strideAt(2) * static_cast<LongType>(elemBytes);
  const LongType dstHeadBytes = S * static_cast<LongType>(rowBytes);
  const LongType dstBatchBytes = H * dstHeadBytes;
  const LongType totalHeads = B * H;
  const size_t totalBytes = static_cast<size_t>(B * S * H) * rowBytes;

  NDArray::preparePrimaryUse({dstBhsd}, {srcBshd});
  auto copyHeadRange = [&](LongType bh, LongType s0, LongType s1) {
    const LongType b = bh / H;
    const LongType h = bh % H;
    const uint8_t* sBase = srcBytes + b * srcS0 + h * srcS2;
    uint8_t* dBase = dstBytes + b * dstBatchBytes + h * dstHeadBytes;
    for (LongType s = s0; s < s1; ++s) {
      std::memcpy(dBase + s * static_cast<LongType>(rowBytes), sBase + s * srcS1, rowBytes);
    }
  };

  if (totalBytes <= 65536) {
    for (LongType bh = 0; bh < totalHeads; ++bh) copyHeadRange(bh, 0, S);
  } else {
    const LongType maxThreads = std::min<LongType>(
        16, std::max<LongType>(1, static_cast<LongType>(sd::Environment::getInstance().maxMasterThreads())));
    const LongType seqChunks = (totalHeads < maxThreads && S >= 16)
                                   ? std::min<LongType>(S, (maxThreads + totalHeads - 1) / totalHeads)
                                   : 1;
    const LongType seqChunk = (S + seqChunks - 1) / seqChunks;
    const LongType totalTasks = totalHeads * seqChunks;
    const LongType numThreads = std::min<LongType>(maxThreads, totalTasks);
    auto func = PRAGMA_THREADS_FOR {
      for (auto task = start; task < stop; ++task) {
        const LongType bh = task / seqChunks;
        const LongType chunkIdx = task % seqChunks;
        const LongType s0 = chunkIdx * seqChunk;
        if (s0 >= S) continue;
        const LongType s1 = (s0 + seqChunk < S) ? (s0 + seqChunk) : S;
        copyHeadRange(bh, s0, s1);
      }
    };
    samediff::Threads::parallel_tad(func, 0, totalTasks, 1, numThreads);
  }
  NDArray::registerPrimaryUse({dstBhsd}, {srcBshd});
  return true;
}
#endif
}  // namespace
}  // namespace sd

namespace sd {
namespace detail {
bool tryCpuOnnxMhaInPlaceDecode(NDArray* query, NDArray* key, NDArray* value,
                                NDArray* pastKey, NDArray* pastValue,
                                NDArray* output, NDArray* attnBias,
                                const void* cachePosPtr,
                                LongType numHeads, LongType numKvHeads,
                                LongType headDim, LongType valueDim,
                                double scale);
}  // namespace detail

namespace ops {

// Whether an optional input is present. An absent one is empty (the SameDiff constructor and ONNX import pass
// Nd4j.empty) or a rank-0 scalar (the INDArray constructor's placeholder): the op's one absent rule.
static bool onnxMhaOptionalPresent(const LongType* shapeInfo) {
  return shapeInfo != nullptr && !shape::isEmptyConst(shapeInfo) && shape::rank(shapeInfo) != 0;
}

// The op's one compute and output dtype: the type-promotion join (ADR-0166, DataTypeUtils::resultType, never
// narrower than either side, so HALF with BFLOAT16 joins to FLOAT32) of Q, K, V and each present past. The shape
// function gives every output this dtype and the op body widens every operand to it, so no operand is ever
// narrowed to another's dtype. Java's OnnxMultiHeadAttention.calculateOutputDataTypes applies the same join.
static DataType onnxMhaComputeType(const LongType* query, const LongType* key, const LongType* value,
                                   const LongType* pastKey, const LongType* pastValue) {
  DataType type = DataTypeUtils::resultType(
      DataTypeUtils::resultType(ArrayOptions::dataType(query), ArrayOptions::dataType(key)),
      ArrayOptions::dataType(value));
  if (onnxMhaOptionalPresent(pastKey)) type = DataTypeUtils::resultType(type, ArrayOptions::dataType(pastKey));
  if (onnxMhaOptionalPresent(pastValue)) type = DataTypeUtils::resultType(type, ArrayOptions::dataType(pastValue));
  return type;
}

/**
 * ONNX MultiHeadAttention - for pre-projected queries, keys, values
 *
 * Inputs:
 *   0: query          [batch, seqQ, hidden] - already projected
 *   1: key            [batch, seqKV, hidden] - already projected
 *   2: value          [batch, seqKV, hidden] - already projected
 *   3: attn_bias      [batch, numHeads, seqQ, seqKV] or broadcastable (optional, can be empty)
 *   4: past_key       [batch, numHeads, pastSeq, headDim] (optional, can be empty)
 *   5: past_value     [batch, numHeads, pastSeq, headDim] (optional, can be empty)
 *   6: cache_position [1] integer scalar of any integer dtype (optional) - when present, enables in-place KV write mode:
 *        writes current K/V at this position in past_key/past_value (in-place),
 *        uses past_key/past_value as the full KV sequence (no concatenation).
 *        This fixes causal mask alignment: the model's causal mask uses position_ids
 *        to determine visibility, so current K must be at the same position as position_ids.
 *        Without this, concat places current K at pastSeq which is > position_ids, causing
 *        the causal mask to mask out the current token's own key.
 *
 * Int args:
 *   0: numHeads
 *   1: useCausalMask (0 or 1)
 *
 * Float args:
 *   0: scale (0 = auto compute 1/sqrt(headDim))
 *
 * Outputs:
 *   0: output         [batch, seqQ, hidden]
 *   1: present_key    [batch, numHeads, totalSeq, headDim] (optional)
 *   2: present_value  [batch, numHeads, totalSeq, headDim] (optional)
 */
CUSTOM_OP_IMPL(onnx_multi_head_attention, 3, -1, false, -2, 2) {
  auto query = INPUT_VARIABLE(0);   // [batch, seqQ, hidden]
  auto key = INPUT_VARIABLE(1);     // [batch, seqKV, hidden]
  auto value = INPUT_VARIABLE(2);   // [batch, seqKV, hidden]
  
  NDArray* attnBias = block.width() > 3 ? INPUT_VARIABLE(3) : nullptr;
  NDArray* pastKey = block.width() > 4 ? INPUT_VARIABLE(4) : nullptr;
  NDArray* pastValue = block.width() > 5 ? INPUT_VARIABLE(5) : nullptr;
  NDArray* cachePosInput = block.width() > 6 ? INPUT_VARIABLE(6) : nullptr;
  NDArray* ropeCos = block.width() > 7 ? INPUT_VARIABLE(7) : nullptr;
  NDArray* ropeSin = block.width() > 8 ? INPUT_VARIABLE(8) : nullptr;
  if (ropeCos != nullptr && (ropeCos->isEmpty() || ropeCos->rankOf() == 0)) ropeCos = nullptr;
  if (ropeSin != nullptr && (ropeSin->isEmpty() || ropeSin->rankOf() == 0)) ropeSin = nullptr;
  const bool hasFusedRope = (ropeCos != nullptr && ropeSin != nullptr);
  const int ropeType = (block.numI() > 2) ? static_cast<int>(INT_ARG(2)) : 0;

  // An absent optional input is empty (the SameDiff constructor and ONNX import pass Nd4j.empty) or a
  // rank-0 scalar (the INDArray constructor's placeholder). This one rule covers the bias and both pasts
  // (and the shape function's isPast): any rank >= 1 input is present whatever its length. A one-element
  // past ([1,1,1,1], headDim 1) is a real past. A one-element bias is added to every logit (the attention
  // kernels read its size-1 dims with stride zero): a -inf bias masks every key, so the row sees no key and
  // outputs zeros (OnlineSoftmaxTemplates.h softmaxInverseMass), and a NaN bias makes the output NaN.
  if (attnBias != nullptr && (attnBias->isEmpty() || attnBias->rankOf() == 0)) attnBias = nullptr;
  if (pastKey != nullptr && !helpers::onnxMhaPastPresent(pastKey)) pastKey = nullptr;
  if (pastValue != nullptr && !helpers::onnxMhaPastPresent(pastValue)) pastValue = nullptr;
  REQUIRE_TRUE(pastKey == nullptr || pastKey->rankOf() == 4, 0,
               "onnx_multi_head_attention: past_key must be rank-4 BHSD or absent (empty or rank 0), got %s",
               ShapeUtils::shapeAsString(pastKey).c_str());
  REQUIRE_TRUE(pastValue == nullptr || pastValue->rankOf() == 4, 0,
               "onnx_multi_head_attention: past_value must be rank-4 BHSD or absent (empty or rank 0), got %s",
               ShapeUtils::shapeAsString(pastValue).c_str());
  // cache_position is a capture-stable integer scalar of any integer dtype (the writers and the attention read it as
  // INT64 through helpers::kvPositionAsInt64). Use the selected backend pointer:
  // host builds legitimately have no specialBuffer(), while CUDA uses the device pointer.
  // helpers::onnxMhaPastPresent / onnxMhaCachePositionUsable are the in-place decision the plan's cache-position
  // guard (graph/dispatch/CachePositionSlot.h) asks too.
  const LongType pastBatch = pastKey != nullptr ? pastKey->sizeAt(0) : static_cast<LongType>(1);
  if (cachePosInput != nullptr && (!helpers::onnxMhaCachePositionUsable(cachePosInput, pastBatch)
      || sd::graph::dspBufferConst(cachePosInput) == nullptr))
    cachePosInput = nullptr;
  bool useInPlaceKv = (cachePosInput != nullptr && pastKey != nullptr && pastValue != nullptr);
  LongType hostPosition = 0;
  bool haveHostPosition = false;
  if (useInPlaceKv && cachePosInput->isActualOnHostSide()) {
    const helpers::KvWindowPair windows = helpers::describeOnnxMhaKvWindows(key, value, pastKey, pastValue);
    if (cachePosInput->lengthOf() <= 1) {
      haveHostPosition = readHostActualScalarAsLong(cachePosInput, &hostPosition);
      if (haveHostPosition) {
        if (!windows.key.admits(hostPosition)) throwKernelStatus(windows.key.refusal(hostPosition));
        if (!windows.value.admits(hostPosition)) throwKernelStatus(windows.value.refusal(hostPosition));
      }
    } else if (cachePosInput->buffer() != nullptr && isIntegerScalarType(cachePosInput->dataType())) {
      const LongType count = cachePosInput->lengthOf();
      const LongType elemStride = cachePosInput->rankOf() >= 1 ? cachePosInput->strideAt(0) : 1;
      const size_t elemSize = DataTypeUtils::sizeOfElement(cachePosInput->dataType());
      const auto* bytes = reinterpret_cast<const uint8_t*>(cachePosInput->buffer());
      for (LongType b = 0; b < count; ++b) {
        const LongType posVal =
            integerScalarAsLong(bytes + static_cast<size_t>(b * elemStride) * elemSize, cachePosInput->dataType());
        if (!windows.key.admits(posVal)) throwKernelStatus(windows.key.refusal(posVal));
        if (!windows.value.admits(posVal)) throwKernelStatus(windows.value.refusal(posVal));
      }
    }
  }
  
  auto output = OUTPUT_VARIABLE(0);
  // present_key/present_value (outputs 1/2) are optional: a DSP plan keeps an unconsumed one at
  // its ABI position as an empty placeholder (DynamicShapePlanCompiler's optional-output elision),
  // so only a materialized output is ever written.
  NDArray* presentKeyOut = block.outputWidth() > 1 && !OUTPUT_VARIABLE(1)->isEmpty() ? OUTPUT_VARIABLE(1) : nullptr;
  NDArray* presentValueOut = block.outputWidth() > 2 && !OUTPUT_VARIABLE(2)->isEmpty() ? OUTPUT_VARIABLE(2) : nullptr;

  LongType numHeads = INT_ARG(0);
  bool useCausalMask = INT_ARG(1) != 0;

  double scale = block.numT() > 0 ? T_ARG(0) : 0.0;

  // An empty current K/V adds no key-value pair. With a past (concat mode), the keys are the past
  // alone: the output attends over it and present_key/present_value are the past (the currentKvEmpty
  // branch of the KV selection below; the shape function sizes present from the past). With no past
  // there is nothing to attend to and the output is zero. In in-place cache mode (cache_position) the
  // empty current K/V is a window without rows: the call writes nothing and attends the cache prefix
  // [0, cache_position), exactly concat mode over the past cache[:, :, :cache_position]
  // (AttentionCacheWindow.h; the in-place branch below).
  const bool currentKvEmpty =
      key->isEmpty() || key->lengthOf() == 0 || value->isEmpty() || value->lengthOf() == 0;
  if (currentKvEmpty && (pastKey == nullptr || pastValue == nullptr)) {
    output->nullify();
    if (presentKeyOut != nullptr) presentKeyOut->nullify();
    if (presentValueOut != nullptr) presentValueOut->nullify();
    return sd::Status::OK;
  }

  // Mixed-type operands are widened, never narrowed: every operand is cast to the one compute dtype,
  // onnxMhaComputeType, the dtype the shape function gives every output. The kernels then compute in it
  // (their accumulator widens further), and the output already has it.
  // IMPORTANT: save original pastKey/pastValue pointers BEFORE casting.
  // kvInPlaceWrite must target the real persistent KV cache buffers,
  // not cast temporaries that get deleted at end of op.
  const DataType targetType = onnxMhaComputeType(query->shapeInfo(), key->shapeInfo(), value->shapeInfo(),
                                                 pastKey != nullptr ? pastKey->shapeInfo() : nullptr,
                                                 pastValue != nullptr ? pastValue->shapeInfo() : nullptr);
  NDArray* queryCast = nullptr;
  if (query->dataType() != targetType) {
    queryCast = query->cast(targetType);
    query = queryCast;
  }
  NDArray* keyCast = nullptr;
  NDArray* valueCast = nullptr;
  NDArray* pastKeyCast = nullptr;
  NDArray* pastValueCast = nullptr;
  NDArray* origPastKey = pastKey;
  NDArray* origPastValue = pastValue;
  if (!currentKvEmpty && key->dataType() != targetType) {
    keyCast = key->cast(targetType);
    key = keyCast;
  }
  if (!currentKvEmpty && value->dataType() != targetType) {
    valueCast = value->cast(targetType);
    value = valueCast;
  }
  if (pastKey && pastKey->dataType() != targetType) {
    pastKeyCast = pastKey->cast(targetType);
    pastKey = pastKeyCast;
  }
  if (pastValue && pastValue->dataType() != targetType) {
    pastValueCast = pastValue->cast(targetType);
    pastValue = pastValueCast;
  }

  auto batch = query->sizeAt(0);
  auto seqQ = query->sizeAt(1);
  auto hidden = query->sizeAt(2);
  auto seqKV = currentKvEmpty ? static_cast<LongType>(0) : key->sizeAt(1);
  auto headDim = hidden / numHeads;
  // An empty current K/V carries no head layout (it may be [batch, 0, 0]); the BHSD past it extends does.
  auto kvHidden = currentKvEmpty ? pastKey->sizeAt(1) * headDim : key->sizeAt(2);

  REQUIRE_TRUE(query->rankOf() == 3, 0,
               "onnx_multi_head_attention: query must be rank 3 [batch, seq, hidden], got %s",
               ShapeUtils::shapeAsString(query).c_str());
  REQUIRE_TRUE(key->rankOf() == 3, 0,
               "onnx_multi_head_attention: key must be rank 3, got %s",
               ShapeUtils::shapeAsString(key).c_str());
  REQUIRE_TRUE(value->rankOf() == 3, 0,
               "onnx_multi_head_attention: value must be rank 3, got %s",
               ShapeUtils::shapeAsString(value).c_str());
  REQUIRE_TRUE(hidden % numHeads == 0, 0,
               "onnx_multi_head_attention: hidden size %lld must be divisible by numHeads %lld",
               hidden, numHeads);

  // GQA (Grouped Query Attention): K/V may have fewer heads than Q.
  // Q hidden = numHeads * headDim, KV hidden = numKvHeads * headDim
  REQUIRE_TRUE(headDim > 0, 0, "onnx_multi_head_attention: headDim must be > 0");
  REQUIRE_TRUE(kvHidden % headDim == 0, 0,
               "onnx_multi_head_attention: KV hidden size %lld must be divisible by headDim %lld",
               kvHidden, headDim);
  LongType numKvHeads = kvHidden / headDim;
  REQUIRE_TRUE(numKvHeads > 0 && numHeads % numKvHeads == 0, 0,
               "onnx_multi_head_attention: numHeads %lld must be divisible by numKvHeads %lld (GQA constraint)",
               numHeads, numKvHeads);

  if (currentKvEmpty) {
    REQUIRE_TRUE(pastKey->sizeAt(0) == batch && pastValue->sizeAt(0) == batch && pastKey->sizeAt(3) == headDim &&
                     pastValue->sizeAt(1) == numKvHeads && pastValue->sizeAt(2) == pastKey->sizeAt(2), 0,
                 "onnx_multi_head_attention: past_key %s and past_value %s do not match query batch %lld and "
                 "headDim %lld",
                 ShapeUtils::shapeAsString(pastKey).c_str(), ShapeUtils::shapeAsString(pastValue).c_str(),
                 static_cast<long long>(batch), static_cast<long long>(headDim));
  } else {
    REQUIRE_TRUE(value->sizeAt(2) % numKvHeads == 0 && value->sizeAt(0) == batch &&
                     value->sizeAt(1) == seqKV, 0,
                 "onnx_multi_head_attention: V must share K's batch, sequence and KV-head count");
  }
  const LongType valueDim = currentKvEmpty ? pastValue->sizeAt(3) : value->sizeAt(2) / numKvHeads;

  // Compute scale if not provided
  if (scale <= 0.0) {
    scale = 1.0 / sd::math::sd_sqrt<double, double>(static_cast<double>(headDim));
  }

  // Zero-alloc CPU in-place KV decode fast path: writes current K/V directly into persistent
  // BHSD pastKey/pastValue and runs 1-barrier 0-ULP GQA decode on the shared decode spin pool
  // without allocating 6 reshape/permute NDArray views or waking samediff::ThreadPool.
  if (!sd::graph::dspHasDeviceMemory() && !hasFusedRope && useInPlaceKv && haveHostPosition && !currentKvEmpty &&
      seqQ == 1 && seqKV == 1 &&
      queryCast == nullptr && keyCast == nullptr && valueCast == nullptr &&
      pastKeyCast == nullptr && pastValueCast == nullptr &&
      sd::detail::tryCpuOnnxMhaInPlaceDecode(query, key, value, pastKey, pastValue, output, attnBias,
                                             &hostPosition, numHeads, numKvHeads, headDim, valueDim, scale)) {
    return sd::Status::OK;
  }

  // Reshape [batch, seq, hidden] -> [batch, seq, heads, headDim] (BSHD format for FlashAttentionHelper)
  // Q uses numHeads, K/V use numKvHeads (may differ for GQA)
  // reshape('c', ..., false) attempts a zero-copy view but falls back to copy if the source
  // has non-contiguous strides (checked internally via reshapeNoAlloc).
  std::vector<LongType> qShape4d = {batch, seqQ, numHeads, headDim};
  std::vector<LongType> kvShape4d = {batch, seqKV, numKvHeads, headDim};

  NDArray* qReshaped = query->reshape('c', qShape4d, false);
  // An empty current K/V has no row to reshape. Concat mode reads the past alone and needs no window;
  // in-place mode hands the kernels a [batch, 0, kvHeads, D] window, which carries cache_position and
  // bounds the attended prefix at it (AttentionCacheWindow.h).
  auto emptyWindow = [&](LongType width) -> NDArray* {
    std::vector<LongType> windowShape = {batch, 0, numKvHeads, width};
    return new NDArray(nullptr, ConstantShapeHelper::getInstance().emptyShapeInfoWithShape(targetType, windowShape),
                       block.launchContext(), false, 0);
  };
  NDArray* kReshaped = !currentKvEmpty ? key->reshape('c', kvShape4d, false)
                       : useInPlaceKv  ? emptyWindow(headDim)
                                       : nullptr;
  std::vector<LongType> vShape4d = {batch, seqKV, numKvHeads, valueDim};
  NDArray* vReshaped = !currentKvEmpty ? value->reshape('c', vShape4d, false)
                       : useInPlaceKv  ? emptyWindow(valueDim)
                                       : nullptr;

  // Optional fused cached RoPE (inputs 7 & 8: rope_cos, rope_sin).
  // On CUDA direct GQA split decode (seqQ == 1), FlashAttentionHelper rotates Q and currentK
  // in-register with zero extra launches or temporaries; on prefill, CPU, Vulkan, or non-split
  // decode, apply helpers::fusedRoPECached here so every path is 0-ULP identical.
  bool fuseRopeInFlash = false;
  NDArray* qRopeOwner = nullptr;
  NDArray* kRopeOwner = nullptr;
  if (hasFusedRope) {
#if defined(SD_CUDA)
    if (useInPlaceKv && !currentKvEmpty && seqQ == 1 &&
        batch > 0 && numHeads > 0 && numKvHeads > 0 && headDim > 0 && valueDim > 0 &&
        pastKey == origPastKey && pastValue == origPastValue &&
        kReshaped->dataBuffer() != origPastKey->dataBuffer() &&
        vReshaped->dataBuffer() != origPastValue->dataBuffer() &&
        kReshaped->dataType() == query->dataType() &&
        vReshaped->dataType() == query->dataType() &&
        (pastKey->dataType() == query->dataType() ||
         (query->dataType() == DataType::FLOAT32 &&
          pastKey->dataType() == pastValue->dataType() &&
          (pastKey->dataType() == DataType::HALF || pastKey->dataType() == DataType::BFLOAT16))) &&
        FlashAttentionHelper::supportsCudaFusedRopeDecode(
            qReshaped, pastKey, pastValue, ropeCos, ropeSin, ropeType)) {
      fuseRopeInFlash = true;
    }
#endif
    if (!fuseRopeInFlash) {
      qRopeOwner = new NDArray('c', qShape4d, qReshaped->dataType(), block.launchContext());
      helpers::fusedRoPECached(qReshaped, ropeCos, ropeSin, qRopeOwner, ropeType, block.launchContext());
      MmulHelper::deleteTemporary(qReshaped);
      qReshaped = qRopeOwner;
      qRopeOwner = nullptr;
      if (!currentKvEmpty && kReshaped != nullptr) {
        kRopeOwner = new NDArray('c', kvShape4d, kReshaped->dataType(), block.launchContext());
        helpers::fusedRoPECached(kReshaped, ropeCos, ropeSin, kRopeOwner, ropeType, block.launchContext());
        MmulHelper::deleteTemporary(kReshaped);
        kReshaped = kRopeOwner;
        kRopeOwner = nullptr;
      }
    }
  }
  
  // Handle past key/value concatenation
  // Use pointers and track ownership
  NDArray* kFinal = nullptr;
  NDArray* vFinal = nullptr;
  bool ownKVFinal = false;  // Whether we own kFinal/vFinal memory
  bool skipPresentOutput = false;  // True when present output was written in-place
  bool deferKvWriteToFlash = false;
  LongType totalSeqKV = seqKV;
  
  // Skip past_key concat when the upstream graph already handled it.
  // Detection: if past_key's head count (axis 1) doesn't match numKvHeads derived from
  // the key input, then GQA repeat was applied upstream and past_key is in raw format.
  // Also skip if K already includes past positions (seqKV > seqQ).
  auto pastKvHeadCount = (pastKey != nullptr) ? pastKey->sizeAt(1) : numKvHeads;
  bool pastAlreadyConcat = (pastKey != nullptr && pastKvHeadCount != numKvHeads);

  // The cache position as the one INT64 the writers and the attention read (helpers/kv_position.h): an INT64
  // position is its own buffer, any other integer dtype is converted where it lives (never read back). The scratch
  // and the host value back cachePosPtr for the whole call.
  PointersManager positionScratch(block.launchContext(), "onnx_multi_head_attention cache position");
  LongType positionHostValue = 0;
  std::vector<LongType> positionHostValues;
  const LongType cachePosBatchStride =
      useInPlaceKv ? helpers::kvPositionBatchStride(cachePosInput, batch) : static_cast<LongType>(0);
  const void* cachePosPtr =
      useInPlaceKv ? helpers::kvPositionAsInt64(block.launchContext(), cachePosInput, positionScratch,
                                                positionHostValue, positionHostValues)
                   : nullptr;

  if (useInPlaceKv) {
    REQUIRE_TRUE(pastKey->rankOf() == 4 && pastValue->rankOf() == 4, 0,
                 "onnx_multi_head_attention: in-place KV caches must be rank-4 BHSD");
    REQUIRE_TRUE(pastKey->sizeAt(0) == batch && pastValue->sizeAt(0) == batch
                     && pastKey->sizeAt(1) == numKvHeads && pastValue->sizeAt(1) == numKvHeads
                     && pastKey->sizeAt(3) == headDim && pastValue->sizeAt(3) == valueDim
                     && pastKey->sizeAt(2) == pastValue->sizeAt(2), 0,
                 "onnx_multi_head_attention: in-place KV cache shape does not match current K/V");
    // In-place KV write mode: write new K/V token(s) at cache_position directly
    // into the persistent pastKey/pastValue buffers. This eliminates the bulk
    // past→present copy (4 assign kernels per layer, 120 kernels/step for 30 layers).
    //
    // CUDA graph compatible: kvInPlaceWrite reads cache_position from a device-side
    // pointer. The pointer ADDRESS is baked into the graph at capture time; only
    // the VALUE changes between replays (updated via cudaMemcpyAsync before replay).
    // The old code used cachePosInput->e<LongType>(0) which bakes the HOST VALUE
    // into the graph — broken on replay.
    //
    // We write to pastKey/pastValue (ext inputs = persistent static KV buffers)
    // rather than presentKey/presentValue (plan outputs) because:
    // (a) past buffers have stable addresses across CUDA graph replays
    // (b) the next step reads from past, not present
    // (c) present outputs may be prezeroed on some plan paths

    // pastKey is BHSD [batch, numKvHeads, maxSeqLen, headDim]
    // kReshaped is BSHD [batch, seqKV, numKvHeads, headDim]
    // cachePosPtr (above): device pointer (CUDA) / host pointer (CPU) to the int64 position

    // Write into the ORIGINAL persistent KV cache buffers, not cast temporaries.
    // If pastKey was cast to a different dtype, origPastKey points to the real cache.
    // A window without rows (an empty current K/V) writes nothing: kvInPlaceWrite's zero-row case.
    // On CUDA decode/verify (1 <= seqQ < 32) without cache dtype cast, fuse the in-place write
    // directly into FlashAttentionHelper's decode/verify kernel (block 0 per (batch, kvHead)) to
    // eliminate 1 standalone kernel launch per layer (30 launches/step on SmolDocling).
#if defined(SD_CUDA)
    if (!currentKvEmpty && seqQ >= 1 && seqQ < 32 &&
        batch > 0 && numHeads > 0 && numKvHeads > 0 && headDim > 0 && valueDim > 0 &&
        pastKey == origPastKey && pastValue == origPastValue &&
        kReshaped->dataBuffer() != origPastKey->dataBuffer() &&
        vReshaped->dataBuffer() != origPastValue->dataBuffer() &&
        kReshaped->dataType() == query->dataType() &&
        vReshaped->dataType() == query->dataType() &&
        (pastKey->dataType() == query->dataType() ||
         (query->dataType() == DataType::FLOAT32 &&
          pastKey->dataType() == pastValue->dataType() &&
          (pastKey->dataType() == DataType::HALF || pastKey->dataType() == DataType::BFLOAT16)))) {
      deferKvWriteToFlash = true;
    }
#endif
    if (!deferKvWriteToFlash) {
      helpers::kvInPlaceWritePair(origPastKey, kReshaped, origPastValue, vReshaped,
                                  cachePosPtr, block.launchContext(), cachePosBatchStride);
    }

    // Use the (possibly cast) pastKey/pastValue for attention (permute BHSD→BSHD).
    // pastKey/pastValue were auto-cast to query dtype at lines 127-134 if needed.
    // origPastKey/origPastValue are the real cache buffers (may be HALF);
    // pastKey/pastValue are FLOAT copies if cast was needed.
    // totalSeqKV = maxSeqLen: the causal mask handles token visibility,
    // so we pass the full buffer. Positions beyond cachePos+seqKV contain
    // zeros or stale data but are masked out by the attention mask.
    totalSeqKV = pastKey->sizeAt(2);  // maxSeqLen

    std::vector<LongType> permBHSDtoBSHD = {0, 2, 1, 3};
    kFinal = pastKey->permute(permBHSDtoBSHD, false, false);
    vFinal = pastValue->permute(permBHSDtoBSHD, false, false);
    ownKVFinal = true;   // We own the permuted views (need delete)
    skipPresentOutput = true;  // No present output copy needed — past IS the cache
  } else if (currentKvEmpty) {
    // This call adds no key-value pair: the keys are the past alone (BHSD -> BSHD views), and the
    // present outputs are the past, written by the present copy after attention (ownKVFinal).
    totalSeqKV = pastKey->sizeAt(2);
    std::vector<LongType> permBHSDtoBSHD = {0, 2, 1, 3};
    kFinal = pastKey->permute(permBHSDtoBSHD, false, false);
    vFinal = pastValue->permute(permBHSDtoBSHD, false, false);
    ownKVFinal = true;
  } else if (pastKey != nullptr && pastValue != nullptr && !pastAlreadyConcat) {
    // Standard concat mode: concatenate past + current KV
    // Past is [batch, numKvHeads, pastSeq, headDim] (BHSD format from ONNX)
    // Need to permute to [batch, pastSeq, numKvHeads, headDim] (BSHD) for concat
    auto pastSeq = pastKey->sizeAt(2);
    totalSeqKV = pastSeq + seqKV;

    // Materialized present outputs take the concat directly.
    if (presentKeyOut != nullptr && presentValueOut != nullptr) {
      // Write directly to output buffers - they are already the correct size [batch, numKvHeads, totalSeqKV, headDim]
      // Permute output from BHSD to BSHD for use in attention
      std::vector<LongType> permBHSDtoBSHD = {0, 2, 1, 3};
      kFinal = presentKeyOut->permute(permBHSDtoBSHD, false, false);
      vFinal = presentValueOut->permute(permBHSDtoBSHD, false, false);
      ownKVFinal = false;

      // Copy past KV to [0:pastSeq] positions
      NDArray* pastKeyBSHD = pastKey->permute(permBHSDtoBSHD, false, false);
      NDArray* pastValueBSHD = pastValue->permute(permBHSDtoBSHD, false, false);

      // The slice views keep their unit dims, so they stay rank 4 like the K/V copied into them.
      // A view that drops them (one past or current token, one KV head, one sequence) no longer
      // lines up with a [batch, seq, heads, dim] source: the broadcast copy then reads batch row 0
      // for every sequence.
      std::vector<LongType> pastSliceIdx = {0, batch, 0, pastSeq, 0, numKvHeads, 0, headDim};
      NDArray* kPastSlice = (*kFinal)(pastSliceIdx, true);
      std::vector<LongType> vPastSliceIdx = pastSliceIdx;
      vPastSliceIdx.back() = valueDim;
      NDArray* vPastSlice = (*vFinal)(vPastSliceIdx, true);
      kPastSlice->assign(pastKeyBSHD);
      vPastSlice->assign(pastValueBSHD);
      delete kPastSlice;
      delete vPastSlice;
      delete pastKeyBSHD;
      delete pastValueBSHD;

      // Write current K/V to [pastSeq:totalSeqKV] position
      std::vector<LongType> curSliceIdx = {0, batch, pastSeq, totalSeqKV, 0, numKvHeads, 0, headDim};
      NDArray* kCurSlice = (*kFinal)(curSliceIdx, true);
      std::vector<LongType> vCurSliceIdx = curSliceIdx;
      vCurSliceIdx.back() = valueDim;
      NDArray* vCurSlice = (*vFinal)(vCurSliceIdx, true);

      if (kCurSlice->lengthOf() > 0 && kReshaped->lengthOf() > 0) {
        kCurSlice->applyTrueBroadcast(BroadcastOpsTuple::Assign(), kReshaped, kCurSlice, false);
        vCurSlice->applyTrueBroadcast(BroadcastOpsTuple::Assign(), vReshaped, vCurSlice, false);
      }

      delete kCurSlice;
      delete vCurSlice;
    } else {
      // Fallback: allocate new buffers
      std::vector<LongType> permBHSDtoBSHD = {0, 2, 1, 3};
      NDArray* pastKeyBSHD = pastKey->permute(permBHSDtoBSHD, false, false);
      NDArray* pastValueBSHD = pastValue->permute(permBHSDtoBSHD, false, false);

      std::vector<LongType> finalShape = {batch, totalSeqKV, numKvHeads, headDim};
      kFinal = new NDArray('c', finalShape, key->dataType(), block.launchContext());
      std::vector<LongType> finalValueShape = {batch, totalSeqKV, numKvHeads, valueDim};
      vFinal = new NDArray('c', finalValueShape, value->dataType(), block.launchContext());
      ownKVFinal = true;

      std::vector<LongType> pastSliceIdx = {0, batch, 0, pastSeq, 0, numKvHeads, 0, headDim};
      std::vector<LongType> curSliceIdx = {0, batch, pastSeq, totalSeqKV, 0, numKvHeads, 0, headDim};

      // Rank-4 views, as in the direct-write branch above.
      NDArray* kPastSlice = (*kFinal)(pastSliceIdx, true);
      std::vector<LongType> vPastSliceIdx = pastSliceIdx;
      vPastSliceIdx.back() = valueDim;
      NDArray* vPastSlice = (*vFinal)(vPastSliceIdx, true);
      kPastSlice->assign(pastKeyBSHD);
      vPastSlice->assign(pastValueBSHD);
      delete kPastSlice;
      delete vPastSlice;

      NDArray* kCurSlice = (*kFinal)(curSliceIdx, true);
      std::vector<LongType> vCurSliceIdx = curSliceIdx;
      vCurSliceIdx.back() = valueDim;
      NDArray* vCurSlice = (*vFinal)(vCurSliceIdx, true);
      kCurSlice->assign(kReshaped);
      vCurSlice->assign(vReshaped);
      delete kCurSlice;
      delete vCurSlice;

      delete pastKeyBSHD;
      delete pastValueBSHD;
    }
  } else {
    // No past - just use reshaped k/v directly
    kFinal = kReshaped;
    vFinal = vReshaped;
    ownKVFinal = false;  // Don't delete, kReshaped/vReshaped will be deleted later

    // Write current K/V as present outputs even without past
    // kReshaped is BSHD [batch, seqKV, numKvHeads, headDim], permute to BHSD for ONNX format
    std::vector<LongType> permBSHDtoBHSD = {0, 2, 1, 3};
    if (presentKeyOut != nullptr) {
#if !defined(SD_CUDA) && !defined(SD_VULKAN)
      if (!tryFastCpuBshdToBhsdCopy_(kReshaped, presentKeyOut))
#endif
      {
        NDArray* kBHSD = kReshaped->permute(permBSHDtoBHSD, false, false);
        presentKeyOut->assign(kBHSD);
        delete kBHSD;
      }
    }
    if (presentValueOut != nullptr) {
#if !defined(SD_CUDA) && !defined(SD_VULKAN)
      if (!tryFastCpuBshdToBhsdCopy_(vReshaped, presentValueOut))
#endif
      {
        NDArray* vBHSD = vReshaped->permute(permBSHDtoBHSD, false, false);
        presentValueOut->assign(vBHSD);
        delete vBHSD;
      }
    }
#if !defined(SD_CUDA) && !defined(SD_VULKAN)
    // On CPU, presentKeyOut/presentValueOut already hold contiguous per-head BHSD K/V
    // ([B, H_kv, S, D]). Pass zero-copy BSHD permute views backed by those packed buffers into
    // FlashAttentionHelper so cpuTiledFlashAttention4dF32_ sees strideAt(1) == headDim/valueDim
    // and skips redundant K/V re-packing (e.g. 141 MB saved across 30 SmolDocling prefill layers).
    if (presentKeyOut != nullptr && presentValueOut != nullptr &&
        presentKeyOut->rankOf() == 4 && presentValueOut->rankOf() == 4 &&
        presentKeyOut->dataType() == kReshaped->dataType() &&
        presentValueOut->dataType() == vReshaped->dataType() &&
        presentKeyOut->dataBuffer() != output->dataBuffer() &&
        presentValueOut->dataBuffer() != output->dataBuffer() &&
        presentKeyOut->strideAt(3) == 1 && presentKeyOut->strideAt(2) == headDim &&
        presentValueOut->strideAt(3) == 1 && presentValueOut->strideAt(2) == valueDim) {
      kFinal = presentKeyOut->permute(permBSHDtoBHSD, false, false);
      vFinal = presentValueOut->permute(permBSHDtoBHSD, false, false);
      ownKVFinal = true;
      skipPresentOutput = true;
    }
#endif
  }
  
  // Setup FlashAttentionHelper config
  FlashAttentionHelper::Config config;
  config.scale = scale;
  // In-place cache mode has a device-resident logical sequence length. Keep the physical
  // cache shape fixed for capture/replay, but make the fused attention kernel stop at
  // cache_position + currentSeq instead of scanning the entire padded envelope.
  // In-place cache mode is concat mode over the past cache[:, :, :cache_position] for every call, so it takes
  // the causal flag exactly as concat mode does. The written-prefix bound (AttentionCacheWindow.h:
  // [0, min(cache_position + currentSeq, maxSeq)), or [0, cache_position) for a window without rows) already
  // keeps the padding and stale rows out, which is all a forced causal cap ever did here. A window with rows
  // anchors query row qi at cache_position + qi, the right-aligned position concat mode gives it over
  // past ++ current (max(totalSeqKV - seqQ, 0) + qi with seqQ current rows); a window without rows
  // right-aligns the rows to cache_position.
  config.isCausal = useCausalMask;
  config.dropout = 0.0f;
  config.numHeads = numHeads;
  config.numKvHeads = numKvHeads;
#if !defined(SD_CUDA) && !defined(SD_VULKAN)
  NDArray* packedKeyWinView = nullptr;
  NDArray* packedValWinView = nullptr;
#endif
  if (useInPlaceKv) {
    config.currentKeyWindow = kReshaped;
    config.currentValueWindow = vReshaped;
    config.currentKvPosition = cachePosPtr;
    config.currentKvPositionBatchStride = cachePosBatchStride;
    if (deferKvWriteToFlash) {
      config.writeCurrentToCacheCode = KERNEL_STATUS_KV_IN_PLACE_WRITE;
      if (fuseRopeInFlash) {
        config.ropeCos = ropeCos;
        config.ropeSin = ropeSin;
        config.ropeType = ropeType;
      }
    }
#if !defined(SD_CUDA) && !defined(SD_VULKAN)
    // On CPU, kvInPlaceWrite already copied kReshaped/vReshaped synchronously into origPastKey/origPastValue
    // (contiguous per-head BHSD). When pastKey/pastValue share that storage and prefill starts at pos == 0,
    // pass the already-packed BHSD->BSHD views (or a zero-copy [0, seqKV) slice when seqKV < maxSeqLen) as
    // the current window so cpuTiledFlashAttention4dF32_ sees cK1 == headDim, cV1 == valueDim and skips
    // redundant K/V re-packing (e.g. 141 MB saved across 30 SmolDocling fixed-buffer prefill layers).
    if (cachePosBatchStride == 0 && pastKey == origPastKey && pastValue == origPastValue && cachePosPtr != nullptr &&
        *reinterpret_cast<const LongType*>(cachePosPtr) == 0 && seqKV > 0 && seqKV <= pastKey->sizeAt(2) &&
        kFinal->strideAt(3) == 1 && kFinal->strideAt(1) == headDim &&
        vFinal->strideAt(3) == 1 && vFinal->strideAt(1) == valueDim) {
      if (seqKV == pastKey->sizeAt(2)) {
        config.currentKeyWindow = kFinal;
        config.currentValueWindow = vFinal;
      } else {
        std::vector<LongType> kSliceIdx = {0, batch, 0, seqKV, 0, numKvHeads, 0, headDim};
        std::vector<LongType> vSliceIdx = {0, batch, 0, seqKV, 0, numKvHeads, 0, valueDim};
        packedKeyWinView = (*kFinal)(kSliceIdx, true);
        packedValWinView = (*vFinal)(vSliceIdx, true);
        if (packedKeyWinView != nullptr && packedValWinView != nullptr &&
            packedKeyWinView->strideAt(3) == 1 && packedKeyWinView->strideAt(1) == headDim &&
            packedValWinView->strideAt(3) == 1 && packedValWinView->strideAt(1) == valueDim) {
          config.currentKeyWindow = packedKeyWinView;
          config.currentValueWindow = packedValWinView;
        }
      }
    }
#endif
  }
  
  // A native float bias (SD_FLOAT_TYPES) is read by the attention kernels in its own dtype and
  // converted straight to the accumulator, as the compiled row programs read it; it is never
  // narrowed to the query dtype. Any other bias dtype (BOOL/INT masks, FP8) is converted to the
  // query's accumulator dtype (DOUBLE for a DOUBLE query, FLOAT32 otherwise -- the
  // attentionBiasKernelType rule of FlashAttentionHelper.cpp).
  NDArray* attnBiasCastOwner = nullptr;
  if (attnBias != nullptr && !kernelspec::isNativeFloatStorage(attnBias->dataType())) {
    attnBiasCastOwner =
        attnBias->cast(query->dataType() == DataType::DOUBLE ? DataType::DOUBLE : DataType::FLOAT32);
    attnBias = attnBiasCastOwner;
  }

  // Output in BSHD format [batch, seqQ, numHeads, headDim].
  //
  // reshape() may return either a zero-copy view or an allocated copy when the
  // DSP output has a non-contiguous layout. Write directly only when the
  // reshaped array demonstrably shares the output DataBuffer. Otherwise retain
  // the workspace + explicit copy-back path so non-contiguous outputs remain
  // correct. This removes one full output copy per layer on the common
  // contiguous decode path without weakening the allocator/layout contract.
  std::vector<LongType> outShape4d = {batch, seqQ, numHeads, valueDim};
  NDArray* outputView4d = output->reshape('c', outShape4d, false);
  const bool directOutput =
      outputView4d != nullptr && outputView4d->dataBuffer() != nullptr &&
      outputView4d->dataBuffer() == output->dataBuffer();

  auto workspace = AttentionWorkspace::getInstance();
  NDArray* attnOut4d = directOutput
      ? outputView4d
      : workspace->getBuffer("mha_attnOut4d", outShape4d, query->dataType(),
                             block.launchContext());

  // Call FlashAttentionHelper::forward with 4D tensors (BSHD format)
  FlashAttentionHelper::forward(qReshaped, kFinal, vFinal, attnOut4d, config,
                                nullptr, nullptr, nullptr,
                                block.launchContext(), attnBias);

  if (!directOutput) {
    std::vector<LongType> outShape3d = {batch, seqQ, numHeads * valueDim};
    NDArray* attnOutFinal = attnOut4d->reshape('c', outShape3d, false);
    output->assign(attnOutFinal);
    MmulHelper::deleteTemporary(attnOutFinal);
  }
  
  // Output present key/value if requested (in BHSD format for ONNX compatibility)
  // Skip if we already wrote directly to output buffers (in-place KV or direct write mode)
  if (presentKeyOut != nullptr && ownKVFinal && !skipPresentOutput) {
    // kFinal is BSHD [batch, totalSeqKV, numKvHeads, headDim], permute to BHSD
#if !defined(SD_CUDA) && !defined(SD_VULKAN)
    if (!tryFastCpuBshdToBhsdCopy_(kFinal, presentKeyOut))
#endif
    {
      std::vector<LongType> permBSHDtoBHSD = {0, 2, 1, 3};
      NDArray* kBHSD = kFinal->permute(permBSHDtoBHSD, false, false);
      presentKeyOut->assign(kBHSD);
      delete kBHSD;
    }
  }
  if (presentValueOut != nullptr && ownKVFinal && !skipPresentOutput) {
#if !defined(SD_CUDA) && !defined(SD_VULKAN)
    if (!tryFastCpuBshdToBhsdCopy_(vFinal, presentValueOut))
#endif
    {
      std::vector<LongType> permBSHDtoBHSD2 = {0, 2, 1, 3};
      NDArray* vBHSD = vFinal->permute(permBSHDtoBHSD2, false, false);
      presentValueOut->assign(vBHSD);
      delete vBHSD;
    }
  }
  
  // Clean up. FlashAttentionHelper's kernels and the copies above read these arrays asynchronously on the op's
  // stream: each is retired behind that work by MmulHelper::deleteTemporary instead of a plain delete (a view, such
  // as a permuted cache, only loses its object). Views go before the arrays whose storage they share.
#if !defined(SD_CUDA) && !defined(SD_VULKAN)
  MmulHelper::deleteTemporary(packedKeyWinView);
  MmulHelper::deleteTemporary(packedValWinView);
#endif
  if (ownKVFinal) {
    MmulHelper::deleteTemporary(kFinal);
    MmulHelper::deleteTemporary(vFinal);
  }
  MmulHelper::deleteTemporary(outputView4d);
  MmulHelper::deleteTemporary(qReshaped);
  MmulHelper::deleteTemporary(kReshaped);
  MmulHelper::deleteTemporary(vReshaped);

  MmulHelper::deleteTemporary(keyCast);
  MmulHelper::deleteTemporary(valueCast);
  MmulHelper::deleteTemporary(queryCast);
  MmulHelper::deleteTemporary(pastKeyCast);
  MmulHelper::deleteTemporary(pastValueCast);
  MmulHelper::deleteTemporary(attnBiasCastOwner);

  return sd::Status::OK;
}

DECLARE_TYPES(onnx_multi_head_attention) {
  getOpDescriptor()->addTraits(OP_TRAIT_ATTENTION | OP_TRAIT_FULLY_WRITING);
  getOpDescriptor()
      ->setAllowedInputTypes(0, {ALL_FLOATS})   // query
      ->setAllowedInputTypes(1, {ALL_FLOATS})   // key
      ->setAllowedInputTypes(2, {ALL_FLOATS})   // value
      ->setAllowedInputTypes(3, {ALL_FLOATS, ALL_INTS, BOOL})  // attn_bias (optional)
      ->setAllowedInputTypes(4, {ALL_FLOATS})   // past_key (optional)
      ->setAllowedInputTypes(5, {ALL_FLOATS})   // past_value (optional)
      ->setAllowedInputTypes(6, {ALL_INTS})  // cache_position (optional scalar): any integer dtype, read as INT64 (helpers/kv_position.h)
      ->setAllowedInputTypes(7, {ALL_FLOATS})  // rope_cos (optional cached RoPE table)
      ->setAllowedInputTypes(8, {ALL_FLOATS})  // rope_sin (optional cached RoPE table)
      ->setAllowedOutputTypes({ALL_FLOATS})
      // In-place KV mode (cache_position input 6 wired): past_key/past_value are
      // written at cache_position directly in their persistent buffers.
      ->setInPlaceWrittenInputs({4, 5}, 7)
      ->setIdempotentInPlaceWrittenInputs({4, 5}, 7)
      // Same past_key/past_value write, declared separately for
      // writesCallerOwnedAttentionState's cross-device-homing exclusion
      // (AttentionWriteContract.cpp) -- see OpDescriptor::addCallerOwnedStateWrite.
      ->addCallerOwnedStateWrite(7, {4, 5})
      // Shape fn reads only input shapes and INT_ARG(0), never any tensor values (e.g. device-resident cache_position).
      ->setShapeValueInputs({})
      ;
}

DECLARE_SHAPE_FN(onnx_multi_head_attention) {
  auto queryShape = inputShape->at(0);
  auto keyShape = inputShape->at(1);

  REQUIRE_TRUE(shape::rank(queryShape) >= 3, 0,
               "onnx_multi_head_attention: query shape must have rank >= 3, got rank %d", shape::rank(queryShape));
  REQUIRE_TRUE(shape::rank(keyShape) >= 3, 0,
               "onnx_multi_head_attention: key shape must have rank >= 3, got rank %d", shape::rank(keyShape));

  auto batch = shape::sizeAt(queryShape, static_cast<LongType>(0));
  auto seqQ = shape::sizeAt(queryShape, static_cast<LongType>(1));
  auto hidden = shape::sizeAt(queryShape, static_cast<LongType>(2));
  auto seqKV = shape::sizeAt(keyShape, static_cast<LongType>(1));
  auto kvHidden = shape::sizeAt(keyShape, static_cast<LongType>(2));

  LongType numHeads = INT_ARG(0);
  auto headDim = hidden / numHeads;
  // GQA: K/V may have fewer heads than Q
  LongType numKvHeads = (headDim > 0) ? (kvHidden / headDim) : numHeads;

  // Check for past key/value to determine total sequence length
  // Always use concat shape (pastSeq + seqKV) even with in-place KV write,
  // because the model's attn_mask_reformat subgraph derives shapes from
  // past_key_shape[2] + current_key_shape[1] and expects consistent dimensions.
  // An absent optional input is empty (SameDiff and ONNX import) or a rank-0 scalar (the INDArray
  // constructor's placeholder), the same test the op body applies. A present past is rank-4 BHSD, one
  // element ([1,1,1,1]) included.
  auto isPast = [](auto pastShape) {
    return pastShape != nullptr && !shape::isEmpty(pastShape) && shape::rank(pastShape) != 0;
  };
  auto pastKeyShape = inputShape->size() > 4 ? inputShape->at(4) : nullptr;
  auto pastValueShape = inputShape->size() > 5 ? inputShape->at(5) : nullptr;
  const bool hasPastKey = isPast(pastKeyShape);
  REQUIRE_TRUE(!hasPastKey || shape::rank(pastKeyShape) == 4, 0,
               "onnx_multi_head_attention: past_key must be rank-4 BHSD or absent (empty or rank 0), got rank %d",
               shape::rank(pastKeyShape));
  REQUIRE_TRUE(!isPast(pastValueShape) || shape::rank(pastValueShape) == 4, 0,
               "onnx_multi_head_attention: past_value must be rank-4 BHSD or absent (empty or rank 0), got rank %d",
               shape::rank(pastValueShape));
  LongType totalSeqKV = seqKV;
  if (hasPastKey) totalSeqKV += shape::sizeAt(pastKeyShape, static_cast<LongType>(2));

  // Every output takes the op's one compute dtype (onnxMhaComputeType: the ADR-0166 join of Q, K, V and the
  // present pasts), the dtype the op body widens every operand to.
  auto valueShape = inputShape->at(2);
  const LongType valueDim = numKvHeads > 0 ? shape::sizeAt(valueShape, static_cast<LongType>(2)) / numKvHeads : headDim;
  const DataType dtype = onnxMhaComputeType(queryShape, keyShape, valueShape,
                                            inputShape->size() > 4 ? inputShape->at(4) : nullptr,
                                            inputShape->size() > 5 ? inputShape->at(5) : nullptr);

  // Empty current K/V: the call adds no key-value pair.
  if (shape::isEmpty(keyShape) || seqKV == 0) {
    if (hasPastKey && isPast(pastValueShape)) {
      // The keys are the past alone (the op's currentKvEmpty branch): present_key/present_value are the
      // past, and the output carries the past value width.
      const LongType pastKvHeads = shape::sizeAt(pastKeyShape, static_cast<LongType>(1));
      const LongType pastHeadDim = shape::sizeAt(pastKeyShape, static_cast<LongType>(3));
      const LongType pastValueDim = shape::sizeAt(pastValueShape, static_cast<LongType>(3));
      auto outputShape =
          ConstantShapeHelper::getInstance().createShapeInfo(dtype, 'c', {batch, seqQ, numHeads * pastValueDim});
      auto presentKeyShape = ConstantShapeHelper::getInstance().createShapeInfo(
          dtype, 'c', {batch, pastKvHeads, totalSeqKV, pastHeadDim});
      auto presentValueShape = ConstantShapeHelper::getInstance().createShapeInfo(
          dtype, 'c', {batch, pastKvHeads, totalSeqKV, pastValueDim});
      return SHAPELIST(outputShape, presentKeyShape, presentValueShape);
    }
    // No past: nothing to attend to, and present is empty (ARRAY_EMPTY).
    auto outputShape = ConstantShapeHelper::getInstance().createShapeInfo(dtype, 'c', {batch, seqQ, numHeads * valueDim});
    std::vector<LongType> presentDims = {batch, numKvHeads, totalSeqKV, headDim};
    auto presentKeyShape = ConstantShapeHelper::getInstance().emptyShapeInfoWithShape(dtype, presentDims);
    presentDims.back() = valueDim;
    auto presentValueShape = ConstantShapeHelper::getInstance().emptyShapeInfoWithShape(dtype, presentDims);
    return SHAPELIST(outputShape, CONSTANT(presentKeyShape), CONSTANT(presentValueShape));
  }

  // Output: [batch, seqQ, numHeads * valueDim]
  auto outputShape = ConstantShapeHelper::getInstance().createShapeInfo(dtype, 'c', {batch, seqQ, numHeads * valueDim});

  // Present key/value: [batch,numKvHeads,totalSeqKV,headDim/valueDim] (BHSD for ONNX).
  auto presentKeyShape = ConstantShapeHelper::getInstance().createShapeInfo(dtype, 'c',
                                                                             {batch, numKvHeads, totalSeqKV, headDim});
  auto presentValueShape = ConstantShapeHelper::getInstance().createShapeInfo(dtype, 'c',
                                                                               {batch, numKvHeads, totalSeqKV, valueDim});

  return SHAPELIST(outputShape, presentKeyShape, presentValueShape);
}

}  // namespace ops
}  // namespace sd

#endif
