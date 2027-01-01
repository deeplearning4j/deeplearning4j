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

#include <system/op_boilerplate.h>
#if NOT_EXCLUDED(OP_autoregressive_decode)

#include <ops/declarable/headers/llm.h>
#include <ops/declarable/helpers/autoregressive_decode.h>
#include <graph/NativeDynamicShapePlan.h>
#include <graph/Context.h>
#include <system/Environment.h>

#include <limits>
#include <cmath>

namespace sd {
namespace ops {

/**
 * autoregressive_decode — full native decode loop.
 *
 * Inputs:
 *   0: prefillEmbeddings [1, seqLen, hidden]
 *   1: embeddingTable [vocabSize, hidden]
 *   2: inputIds [1, seqLen] INT64
 *   [optional, based on optionalMask bitmask:]
 *   3+: attentionMask [1, 1, 1, maxKvLen] (bit 0)
 *   3+: positionIds [1, 1] INT64 (bit 1)
 *   3+: staticKvBuffers [2*numKvPairs] (bit 2)
 *
 * Outputs:
 *   0: generatedTokenIds [maxNewTokens] INT64
 *   1: tokenCount [1] INT64
 *   2: timingInfo [10] FLOAT32 (negative [6] means explicit repetition finish)
 *
 * iArgs:
 *   0: maxNewTokens
 *   1: eosTokenId
 *   2: numKvPairs
 *   3: prefillSeqLen
 *   4: optionalInputMask (bitmask: bit0=mask, bit1=posIds, bit2=KV; bits 12-13 are not flags but the
 *      native KVQuantFormat of the INT8-stored KV caches, 0 = INT8 = absent)
 *   5: planHandleLow (lower 32 bits of plan pointer)
 *   6: planHandleHigh (upper 32 bits of plan pointer)
 *   7: contextHandleLow (lower 32 bits of OpaqueContext pointer)
 *   8: contextHandleHigh (upper 32 bits of OpaqueContext pointer)
 *   9: numPlanExternalInputs
 *  10: numPlanOutputs
 *  11: embeddingsExtIdx
 *  12: maskExtIdx
 *  13: causalMaskExtIdx (-1 if unused)
 *  14: posIdsExtIdx
 *  15: inputIdsExtIdx
 *  16: logitsOutputIdx
 *  17..17+2*numKvPairs-1: kvInputExtIndices
 *  17+2*numKvPairs..17+4*numKvPairs-1: kvOutputIndices
 *  [if bit 5 set in optionalMask: GDN/conv recurrent state]
 *  next: numGdnStatePairs, numConvStatePairs
 *  next+2..next+2+numGdnStatePairs-1: gdnStateExtIndices
 *  ..next+2+2*numGdnStatePairs-1: gdnStateOutputIndices
 *  ..+numConvStatePairs: convStateExtIndices
 *  ..+numConvStatePairs: convStateOutputIndices
 *  after state indices: additional stop token IDs
 *
 * tArgs:
 *   0: temperature
 *   1: topP
 *   2: topK (as double)
 *   3: repetitionPenalty
 *   4: decodeStrategy
 *   5: batchMax
 *   6: windowMax
 *   7: activeBatch
 *   8: activeWindow
 *   9: hiddenOutputIdx
 *  10: numBeams
 *  11: lengthPenalty
 *  12: penaltyAlpha
 *  13: contrastiveTopK
 *  14: minP
 *  15: frequencyPenalty
 *  16: presencePenalty
 *  17: minNewTokens
 *  18: generatedTokenOffset
 *  19: seed low 32 bits
 *  20: seed high 32 bits
 *  21: typicalP (1.0 = off)
 *  22: xtcProbability (0.0 = off)
 *  23: xtcThreshold (default 0.1)
 *
 * Plan external inputs and outputs are passed as additional input arrays after
 * the KV buffers. The indices in iArgs tell the C++ code which entries in the
 * plan's external input array correspond to mutable decode-step inputs.
 */
// NATIVE_HOST_LOOP_OP_IMPL (not CUSTOM_OP_IMPL): see op_boilerplate.h.
NATIVE_HOST_LOOP_OP_IMPL(autoregressive_decode, 3, 3, false, 3, 5) {
  auto prefillEmbeddings = INPUT_VARIABLE(0);  // [1, seqLen, hidden]
  auto embeddingTable = INPUT_VARIABLE(1);      // [vocabSize, hidden]
  auto inputIds = INPUT_VARIABLE(2);            // [1, seqLen] INT64

  auto generatedTokenIds = OUTPUT_VARIABLE(0);  // [maxNewTokens] INT64
  auto tokenCount = OUTPUT_VARIABLE(1);         // [1] INT64
  auto timingInfo = OUTPUT_VARIABLE(2);         // [10] FLOAT

  // Integer args: fixed layout
  int maxNewTokens = INT_ARG(0);
  int eosTokenId = INT_ARG(1);
  int numKvPairs = INT_ARG(2);
  int prefillSeqLen = INT_ARG(3);
  int optionalMask = INT_ARG(4);

  // Parse optional inputs based on the mask
  int nextInput = 3;
  NDArray* attentionMask = nullptr;
  NDArray* positionIds = nullptr;
  if (optionalMask & 1) {
    attentionMask = INPUT_VARIABLE(nextInput++);
  }
  if (optionalMask & 2) {
    positionIds = INPUT_VARIABLE(nextInput++);
  }

  // Collect static KV buffers (may be INT8 in V2 quantized mode)
  std::vector<NDArray*> staticKvBuffers;
  if (optionalMask & 4) {
    for (int i = 0; i < 2 * numKvPairs; i++) {
      staticKvBuffers.push_back(INPUT_VARIABLE(nextInput + i));
    }
    nextInput += 2 * numKvPairs;
  }

  // Bit 7 (128) once appended separate INT8 KV scale arrays. The INT8 caches carry their scales
  // row-inline (ADR 0107 V2), so nothing reads such inputs; a caller that still sends them would
  // shift every input after the KV buffers.
  REQUIRE_TRUE((optionalMask & 128) == 0, 0,
               "autoregressive_decode: optionalMask bit 128 (separate KV scale inputs) is no longer supported; "
               "INT8 KV caches carry their scales row-inline");

  // Qwen3.5 bundled MTP inputs (bit 8 / 256). These seven stable-address arrays follow
  // the target KV inputs in a fixed order.
  bool hasMtpPlan = (optionalMask & 256) != 0;
  // Draft-model drafter (bit 14 / 16384): a second full decoder whose arrays all live in its own ext-input
  // context, so unlike the bundled predictor it adds NO op inputs; its plan/context/index metadata rides in
  // tArgs[27..42] and the DRFT trailer (see the draft block below).
  const bool hasDraftPlan = (optionalMask & 16384) != 0;
  // Round 181: DFlash2 block-diffusion drafter (bit 18 / 262144, speculatorType=4;
  // or combined with bundled MTP for MoHP token-1 fusion when speculatorType=5).
  const bool hasDflash2Plan = (optionalMask & 262144) != 0;
  const bool isMohpCombo = hasMtpPlan && hasDflash2Plan && !hasDraftPlan;
  REQUIRE_TRUE(isMohpCombo || ((hasMtpPlan ? 1 : 0) + (hasDraftPlan ? 1 : 0) + (hasDflash2Plan ? 1 : 0) <= 1), 0,
               "autoregressive_decode: draft-model is mutually exclusive with MTP/DFlash2; MTP+DFlash2 requires MoHP");
  NDArray* mtpInputIds = nullptr;
  NDArray* mtpTargetHidden = nullptr;
  NDArray* mtpCausalMask = nullptr;
  NDArray* mtpPositionOffset = nullptr;
  NDArray* mtpCachePosition = nullptr;
  NDArray* mtpKeyCache = nullptr;
  NDArray* mtpValueCache = nullptr;
  const bool hasMtpBatchRepair = (optionalMask & 1024) != 0;
  NDArray* mtpRepairBatchInputIds = nullptr;
  NDArray* mtpRepairBatchTargetHidden = nullptr;
  NDArray* mtpRepairBatchCausalMask = nullptr;
  NDArray* mtpRepairBatchPositionOffset = nullptr;
  NDArray* mtpRepairBatchCachePosition = nullptr;
  if (hasMtpPlan) {
    REQUIRE_TRUE(block.width() >= nextInput + 7, 0,
                 "autoregressive_decode: MTP bit is set but only %d inputs remain (need 7)",
                 block.width() - nextInput);
    mtpInputIds = INPUT_VARIABLE(nextInput++);
    mtpTargetHidden = INPUT_VARIABLE(nextInput++);
    mtpCausalMask = INPUT_VARIABLE(nextInput++);
    mtpPositionOffset = INPUT_VARIABLE(nextInput++);
    mtpCachePosition = INPUT_VARIABLE(nextInput++);
    mtpKeyCache = INPUT_VARIABLE(nextInput++);
    mtpValueCache = INPUT_VARIABLE(nextInput++);
    if (hasMtpBatchRepair) {
      REQUIRE_TRUE(block.width() >= nextInput + 5, 0,
                   "autoregressive_decode: batched MTP repair bit is set but only %d inputs remain (need 5)",
                   block.width() - nextInput);
      mtpRepairBatchInputIds = INPUT_VARIABLE(nextInput++);
      mtpRepairBatchTargetHidden = INPUT_VARIABLE(nextInput++);
      mtpRepairBatchCausalMask = INPUT_VARIABLE(nextInput++);
      mtpRepairBatchPositionOffset = INPUT_VARIABLE(nextInput++);
      mtpRepairBatchCachePosition = INPUT_VARIABLE(nextInput++);
    }
  } else {
    REQUIRE_TRUE(!hasMtpBatchRepair, 0,
                 "autoregressive_decode: batched MTP repair inputs require the MTP plan bit");
  }

  // In-place recurrent commit flag (bit 11 / 2048): always the LAST input.
  const bool hasRecurrentCommitFlag = (optionalMask & 2048) != 0;
  NDArray* recurrentCommitFlag = nullptr;
  if (hasRecurrentCommitFlag) {
    REQUIRE_TRUE(block.width() > nextInput, 0,
                 "autoregressive_decode: recurrent commit flag bit is set but no input remains");
    recurrentCommitFlag = INPUT_VARIABLE(block.width() - 1);
    REQUIRE_TRUE(recurrentCommitFlag->rankOf() == 0 && recurrentCommitFlag->dataType() == DataType::INT32, 0,
                 "autoregressive_decode: the recurrent commit flag must be the last input, an INT32 scalar");
  }

  // Collect additional stop token IDs (always includes eosTokenId)
  std::vector<int> stopTokenIds;
  stopTokenIds.push_back(eosTokenId);

  // Float args: sampling config. Args 0..3 are the legacy scalar sampler contract;
  // args 4+ carry the ADR 0106 policy envelope without disturbing variable iArgs
  // (KV indices + stop token IDs).
  double temperature = T_ARG(0);
  double topP = T_ARG(1);
  int topK = static_cast<int>(T_ARG(2));
  double repPenalty = block.getTArguments()->size() > 3 ? T_ARG(3) : 1.0;

  helpers::TokenSampleConfig sampleConfig;
  sampleConfig.temperature = temperature;
  sampleConfig.topP = topP;
  sampleConfig.topK = topK;
  sampleConfig.repPenalty = repPenalty;
  sampleConfig.strategy = (temperature <= 0.0 || (topK <= 1 && topP <= 0.0))
                          ? helpers::TOKEN_SAMPLE_GREEDY : helpers::TOKEN_SAMPLE_SAMPLE;
  if (block.getTArguments()->size() > 4) sampleConfig.strategy = static_cast<int>(T_ARG(4));
  if (block.getTArguments()->size() > 5) sampleConfig.batchMax = static_cast<int>(T_ARG(5));
  if (block.getTArguments()->size() > 6) sampleConfig.windowMax = static_cast<int>(T_ARG(6));
  if (block.getTArguments()->size() > 7) sampleConfig.activeBatch = static_cast<int>(T_ARG(7));
  if (block.getTArguments()->size() > 8) sampleConfig.activeWindow = static_cast<int>(T_ARG(8));
  if (block.getTArguments()->size() > 9) sampleConfig.hiddenOutputIdx = static_cast<int>(T_ARG(9));
  if (block.getTArguments()->size() > 10) sampleConfig.numBeams = static_cast<int>(T_ARG(10));
  if (block.getTArguments()->size() > 11) sampleConfig.lengthPenalty = T_ARG(11);
  if (block.getTArguments()->size() > 12) sampleConfig.penaltyAlpha = T_ARG(12);
  if (block.getTArguments()->size() > 13) sampleConfig.contrastiveTopK = static_cast<int>(T_ARG(13));
  if (block.getTArguments()->size() > 14) sampleConfig.minP = T_ARG(14);
  if (block.getTArguments()->size() > 15) sampleConfig.freqPenalty = T_ARG(15);
  if (block.getTArguments()->size() > 16) sampleConfig.presPenalty = T_ARG(16);
  if (block.getTArguments()->size() > 17) sampleConfig.minNewTokens = static_cast<int>(T_ARG(17));
  if (block.getTArguments()->size() > 18) sampleConfig.generatedTokenOffset = static_cast<int>(T_ARG(18));
  if (block.getTArguments()->size() > 20) {
    uint64_t seedLow = static_cast<uint64_t>(static_cast<uint32_t>(T_ARG(19)));
    uint64_t seedHigh = static_cast<uint64_t>(static_cast<uint32_t>(T_ARG(20)));
    sampleConfig.seed = static_cast<LongType>((seedHigh << 32) | seedLow);
  }
  // tArgs 21-23 (appended, never renumber above):
  //   21: typicalP    (1.0 = off)
  //   22: xtcProbability (0.0 = off)
  //   23: xtcThreshold   (default 0.1)
  if (block.getTArguments()->size() > 21) sampleConfig.typicalP = T_ARG(21);
  if (block.getTArguments()->size() > 22) sampleConfig.xtcProbability = T_ARG(22);
  if (block.getTArguments()->size() > 23) sampleConfig.xtcThreshold = T_ARG(23);

  // ADR 0106 Phase 2: optional speculative decode parameters (tArgs 24 and 25).
  // Read early so they can be propagated into decodeConfig after the plan config block.
  int speculativeK_arg = 0;
  int speculatorType_arg = 0;
  if (block.getTArguments()->size() > 24) speculativeK_arg = static_cast<int>(T_ARG(24));
  if (block.getTArguments()->size() > 25) speculatorType_arg = static_cast<int>(T_ARG(25));
  int actualSequenceLengthExtIdx_arg = -1;
  if (block.getTArguments()->size() > 26) {
    actualSequenceLengthExtIdx_arg = static_cast<int>(T_ARG(26));
  }
  int nativeRepetitionLoopMaxPeriod = 0;
  int nativeRepetitionLoopMaxRepeats = 0;
  if (block.getTArguments()->size() > 43) {
    nativeRepetitionLoopMaxPeriod = static_cast<int>(T_ARG(43));
  }
  if (block.getTArguments()->size() > 44) {
    nativeRepetitionLoopMaxRepeats = static_cast<int>(T_ARG(44));
  }
  REQUIRE_TRUE(nativeRepetitionLoopMaxPeriod >= 0 && nativeRepetitionLoopMaxPeriod <= 1024, 0,
               "autoregressive_decode: native repetition max period must be in [0,1024], got %d",
               nativeRepetitionLoopMaxPeriod);
  REQUIRE_TRUE(nativeRepetitionLoopMaxRepeats >= 0 && nativeRepetitionLoopMaxRepeats <= 1024, 0,
               "autoregressive_decode: native repetition max repeats must be in [0,1024], got %d",
               nativeRepetitionLoopMaxRepeats);
  REQUIRE_TRUE((nativeRepetitionLoopMaxPeriod == 0) == (nativeRepetitionLoopMaxRepeats == 0)
                   && (nativeRepetitionLoopMaxRepeats == 0 || nativeRepetitionLoopMaxRepeats >= 2),
               0, "autoregressive_decode: native repetition termination requires 0/0 or period>=1,repeats>=2");
  REQUIRE_TRUE(!(nativeRepetitionLoopMaxPeriod > 0 && speculativeK_arg > 0), 0,
               "autoregressive_decode: native repetition termination is not supported with speculative decode");

  // Validate inputs
  REQUIRE_TRUE(prefillEmbeddings->rankOf() == 3, 0,
               "autoregressive_decode: prefillEmbeddings must be rank 3 [batch, seqLen, hidden], got %d",
               prefillEmbeddings->rankOf());
  REQUIRE_TRUE(embeddingTable->rankOf() == 2, 0,
               "autoregressive_decode: embeddingTable must be rank 2 [vocabSize, hidden], got %d",
               embeddingTable->rankOf());
  REQUIRE_TRUE(inputIds->rankOf() == 2, 0,
               "autoregressive_decode: inputIds must be rank 2 [1, seqLen], got %d",
               inputIds->rankOf());
  REQUIRE_TRUE(maxNewTokens > 0, 0,
               "autoregressive_decode: maxNewTokens must be > 0, got %d", maxNewTokens);
  REQUIRE_TRUE(numKvPairs >= 0, 0,
               "autoregressive_decode: numKvPairs must be >= 0, got %d", numKvPairs);

  auto hidden = prefillEmbeddings->sizeAt(2);
  auto tableHidden = embeddingTable->sizeAt(1);
  REQUIRE_TRUE(hidden == tableHidden, 0,
               "autoregressive_decode: embedding hidden size mismatch: prefill=%lld, table=%lld",
               hidden, tableHidden);

  // ── Build AutoregressiveDecodeConfig from iArgs ──
  helpers::AutoregressiveDecodeConfig decodeConfig;
  decodeConfig.sampleConfig = sampleConfig;
  decodeConfig.planHandle = nullptr;
  decodeConfig.extInputContext = nullptr;
  // Nested plan executions draw from this op's generator, as the eager graph would.
  decodeConfig.randomGenerator = &block.randomGenerator();
  decodeConfig.planExternalInputs = nullptr;
  decodeConfig.numPlanExternalInputs = 0;
  decodeConfig.planOutputs = nullptr;
  decodeConfig.numPlanOutputs = 0;
  decodeConfig.embeddingsExtIdx = -1;
  decodeConfig.maskExtIdx = -1;
  decodeConfig.causalMaskExtIdx = -1;
  decodeConfig.posIdsExtIdx = -1;
  decodeConfig.inputIdsExtIdx = -1;
  decodeConfig.logitsOutputIdx = -1;
  decodeConfig.attnMaskReformatExtIdx = -1;
  decodeConfig.kvInputExtIndices = nullptr;
  decodeConfig.kvOutputIndices = nullptr;
  // optionalMask bits 12-13 carry the native helpers::KVQuantFormat of the INT8-stored KV caches (0 = INT8, which
  // is also every caller that never sets it). The loop never decodes the cache bytes; the DSP_DIAG KV row readers
  // do, and the INT8 dtype does not say whether the bytes are INT8, FP8 or packed INT4 codes.
  constexpr int kKvQuantFormatShift = 12;
  constexpr int kKvQuantFormatMask = 3;
  decodeConfig.kvQuantFormat = (optionalMask >> kKvQuantFormatShift) & kKvQuantFormatMask;
  // ADR 0106 Phase 1: window substrate — propagate from tArgs into config.
  // windowGridMask and windowPositionGrid are owned by the Java caller and passed
  // via extInputContext / additional inputs; the C++ helpers update them in-place.
  // They remain nullptr when activeWindow == 1 (W=1 path unchanged).
  decodeConfig.windowMax = sampleConfig.windowMax;
  decodeConfig.activeWindow = sampleConfig.activeWindow;
  // windowGridMask / windowPositionGrid pointers are wired by the helper after
  // extracting them from the ext input context when activeWindow > 1.
  decodeConfig.windowGridMask = nullptr;
  decodeConfig.windowPositionGrid = nullptr;
  // ADR 0106 Phase 2: n-gram speculative decoding parameters.
  // speculativeK=0 (default) leaves Phase 1 path completely unchanged.
  decodeConfig.speculativeK = speculativeK_arg;
  decodeConfig.speculatorType = speculatorType_arg;
  const bool hasSoftChunkStop = (optionalMask & 32768) != 0;
  decodeConfig.softStopTokens = (hasSoftChunkStop && decodeConfig.speculativeK > 0 &&
                                 maxNewTokens > decodeConfig.speculativeK)
      ? (maxNewTokens - decodeConfig.speculativeK) : 0;
  decodeConfig.actualSequenceLengthExtIdx = actualSequenceLengthExtIdx_arg;
  decodeConfig.nativeRepetitionLoopMaxPeriod = nativeRepetitionLoopMaxPeriod;
  decodeConfig.nativeRepetitionLoopMaxRepeats = nativeRepetitionLoopMaxRepeats;
  decodeConfig.mtpRepairBatchInputIds = mtpRepairBatchInputIds;
  decodeConfig.mtpRepairBatchTargetHidden = mtpRepairBatchTargetHidden;
  decodeConfig.mtpRepairBatchCausalMask = mtpRepairBatchCausalMask;
  decodeConfig.mtpRepairBatchPositionOffset = mtpRepairBatchPositionOffset;
  decodeConfig.mtpRepairBatchCachePosition = mtpRepairBatchCachePosition;
  // Multi-row commit is lossless (every window row is bit-identical to the width-1
  // computation of its position, see allowMultiRowCommit docs / ADR 0122) and is the
  // production default (ON). The setting lives in sd::Environment
  // (dsp().mtpMultiRowCommit(), initial value from SD_MTP_MULTI_ROW_COMMIT where "0" is
  // the explicit single-row off switch) and is settable at runtime through
  // setMtpMultiRowCommit / Java Environment.setMtpMultiRowCommit.
  //
  // This op must keep reading through that one owner rather than re-parsing
  // SD_MTP_MULTI_ROW_COMMIT inline with std::getenv() -- a second,
  // independent parse of the same switch would drift from DspConfig's
  // semantics.
  decodeConfig.allowMultiRowCommit = sd::Environment::getInstance().dsp().mtpMultiRowCommit();

  // Accepted-prefix state-selection trailer (0x4D545050, AutoregressiveDecode
  // .withMtpPrefixSelect): its layout is independent of the draft source. With a
  // bundled MTP plan it follows the MTP trailers; for the n-gram speculator it is the
  // only trailer and starts at tArg 45.
  constexpr double PREFIX_SELECT_TRAILER_MARKER = 0x4D545050;
  auto parsePrefixSelectTrailer = [&](const size_t prefixStart) {
    const size_t tArgCount = block.getTArguments()->size();
    REQUIRE_TRUE(prefixStart + 4 <= tArgCount, 0,
                 "autoregressive_decode: truncated MTP prefix-select trailer");
    // Validate every numeric word BEFORE integer conversion: finite, integral,
    // and in the representable integer range.
    const auto validPrefixWord = [&](size_t i) {
      double v = T_ARG(i);
      return std::isfinite(v) && std::floor(v) == v
          && v >= static_cast<double>(std::numeric_limits<int>::min())
          && v <= static_cast<double>(std::numeric_limits<int>::max());
    };
    REQUIRE_TRUE(validPrefixWord(prefixStart + 1)
                     && validPrefixWord(prefixStart + 2)
                     && validPrefixWord(prefixStart + 3),
                 0, "autoregressive_decode: non-integral prefix-select header word");
    const int prefixMode = static_cast<int>(T_ARG(prefixStart + 1));
    const int gdnCount = static_cast<int>(T_ARG(prefixStart + 2));
    const int convCount = static_cast<int>(T_ARG(prefixStart + 3));
    REQUIRE_TRUE(prefixMode == 2, 0,
                 "autoregressive_decode: prefix-select mode %d unsupported (shadow "
                 "requires an implemented comparison transaction; OFF is no trailer)",
                 prefixMode);
    REQUIRE_TRUE(gdnCount >= 0 && convCount >= 0
                     && gdnCount + convCount > 0
                     && gdnCount <= helpers::AutoregressiveDecodeConfig::MTP_PREFIX_MAX_LAYERS
                     && convCount <= helpers::AutoregressiveDecodeConfig::MTP_PREFIX_MAX_LAYERS,
                 0, "autoregressive_decode: invalid prefix-select layer counts");
    // Canonical wire layout: 4 + 3*(G+C) words - G inputs, G
    // ordinary state outputs, C inputs, C ordinary state outputs, G checkpoint
    // outputs, C checkpoint outputs. Overflow-safe arithmetic; the cursor must
    // land exactly on tArgCount.
    const size_t totalLayers = static_cast<size_t>(gdnCount) + static_cast<size_t>(convCount);
    REQUIRE_TRUE(tArgCount >= prefixStart + 4, 0,
                 "autoregressive_decode: truncated MTP prefix-select trailer");
    const size_t remaining = tArgCount - (prefixStart + 4);
    REQUIRE_TRUE(remaining == 3u * totalLayers, 0,
                 "autoregressive_decode: prefix-select trailer length mismatch: "
                 "expected %zu index words, got %zu",
                 3u * totalLayers, remaining);
    decodeConfig.mtpPrefixSelectMode = prefixMode;
    decodeConfig.mtpPrefixGdnLayerCount = gdnCount;
    decodeConfig.mtpPrefixConvLayerCount = convCount;
    size_t cursor = prefixStart + 4;
    for (int i = 0; i < gdnCount; ++i) {
      REQUIRE_TRUE(validPrefixWord(cursor), 0,
                   "autoregressive_decode: invalid GDN input index word");
      decodeConfig.mtpPrefixGdnInputIndices[i] = static_cast<int>(T_ARG(cursor++));
    }
    for (int i = 0; i < gdnCount; ++i) {
      REQUIRE_TRUE(validPrefixWord(cursor), 0,
                   "autoregressive_decode: invalid GDN ordinary-output index word");
      decodeConfig.mtpPrefixGdnStateOutputIndices[i] = static_cast<int>(T_ARG(cursor++));
    }
    for (int i = 0; i < convCount; ++i) {
      REQUIRE_TRUE(validPrefixWord(cursor), 0,
                   "autoregressive_decode: invalid conv input index word");
      decodeConfig.mtpPrefixConvInputIndices[i] = static_cast<int>(T_ARG(cursor++));
    }
    for (int i = 0; i < convCount; ++i) {
      REQUIRE_TRUE(validPrefixWord(cursor), 0,
                   "autoregressive_decode: invalid conv ordinary-output index word");
      decodeConfig.mtpPrefixConvStateOutputIndices[i] = static_cast<int>(T_ARG(cursor++));
    }
    for (int i = 0; i < gdnCount; ++i) {
      REQUIRE_TRUE(validPrefixWord(cursor), 0,
                   "autoregressive_decode: invalid GDN checkpoint index word");
      decodeConfig.mtpPrefixGdnOutputIndices[i] = static_cast<int>(T_ARG(cursor++));
    }
    for (int i = 0; i < convCount; ++i) {
      REQUIRE_TRUE(validPrefixWord(cursor), 0,
                   "autoregressive_decode: invalid conv checkpoint index word");
      decodeConfig.mtpPrefixConvOutputIndices[i] = static_cast<int>(T_ARG(cursor++));
    }
    REQUIRE_TRUE(cursor == tArgCount, 0,
                 "autoregressive_decode: prefix-select trailer has trailing words");
    // Validate every field in its actual input/output domain. The iArgs that
    // carry the plan dimensions are parsed AFTER the tArg trailers (and
    // iArgCount is declared later still), so read the argument list directly
    // here; without a declared plan geometry the binding is unusable.
    const size_t prefixIArgCount = block.getIArguments() != nullptr
        ? block.getIArguments()->size() : 0;
    const int prefixPlanExtInputs = (prefixIArgCount > 10) ? INT_ARG(9) : 0;
    const int prefixPlanOutputs = (prefixIArgCount > 10) ? INT_ARG(10) : 0;
    REQUIRE_TRUE(prefixPlanExtInputs > 0 && prefixPlanOutputs > 0, 0,
                 "autoregressive_decode: prefix-select requires a declared plan geometry");
    for (int i = 0; i < gdnCount; ++i) {
      REQUIRE_TRUE(decodeConfig.mtpPrefixGdnInputIndices[i] >= 0
                       && decodeConfig.mtpPrefixGdnInputIndices[i] < prefixPlanExtInputs
                       && decodeConfig.mtpPrefixGdnStateOutputIndices[i] >= 0
                       && decodeConfig.mtpPrefixGdnStateOutputIndices[i] < prefixPlanOutputs
                       && decodeConfig.mtpPrefixGdnOutputIndices[i] >= 0
                       && decodeConfig.mtpPrefixGdnOutputIndices[i] < prefixPlanOutputs,
                   0, "autoregressive_decode: GDN prefix binding %d out of range", i);
    }
    for (int i = 0; i < convCount; ++i) {
      REQUIRE_TRUE(decodeConfig.mtpPrefixConvInputIndices[i] >= 0
                       && decodeConfig.mtpPrefixConvInputIndices[i] < prefixPlanExtInputs
                       && decodeConfig.mtpPrefixConvStateOutputIndices[i] >= 0
                       && decodeConfig.mtpPrefixConvStateOutputIndices[i] < prefixPlanOutputs
                       && decodeConfig.mtpPrefixConvOutputIndices[i] >= 0
                       && decodeConfig.mtpPrefixConvOutputIndices[i] < prefixPlanOutputs,
                   0, "autoregressive_decode: conv prefix binding %d out of range", i);
    }
  };

  size_t mtpTrailerEnd = 0;
  if (hasMtpPlan) {
    REQUIRE_TRUE(speculatorType_arg == 2 || (speculatorType_arg == 5 && hasDflash2Plan), 0,
                 "autoregressive_decode: MTP inputs require speculatorType=2 (or 5 with DFlash2 MoHP), got %d",
                 speculatorType_arg);
    REQUIRE_TRUE(block.getTArguments()->size() > 42, 0,
                 "autoregressive_decode: MTP metadata requires tArgs[27..42], got %d tArgs",
                 static_cast<int>(block.getTArguments()->size()));

    uint64_t mtpPlanAddr =
        (static_cast<uint64_t>(static_cast<uint32_t>(T_ARG(28))) << 32)
        | static_cast<uint64_t>(static_cast<uint32_t>(T_ARG(27)));
    uint64_t mtpContextAddr =
        (static_cast<uint64_t>(static_cast<uint32_t>(T_ARG(30))) << 32)
        | static_cast<uint64_t>(static_cast<uint32_t>(T_ARG(29)));

    decodeConfig.mtpPlanHandle =
        reinterpret_cast<graph::NativeDynamicShapePlan*>(mtpPlanAddr);
    decodeConfig.mtpExtInputContext = reinterpret_cast<void*>(mtpContextAddr);
    decodeConfig.mtpNumPlanExternalInputs = static_cast<int>(T_ARG(31));
    decodeConfig.mtpNumPlanOutputs = static_cast<int>(T_ARG(32));
    decodeConfig.mtpInputIdsExtIdx = static_cast<int>(T_ARG(33));
    decodeConfig.mtpTargetHiddenExtIdx = static_cast<int>(T_ARG(34));
    decodeConfig.mtpCausalMaskExtIdx = static_cast<int>(T_ARG(35));
    decodeConfig.mtpPositionOffsetExtIdx = static_cast<int>(T_ARG(36));
    decodeConfig.mtpCachePositionExtIdx = static_cast<int>(T_ARG(37));
    decodeConfig.mtpKvInputExtIndices[0] = static_cast<int>(T_ARG(38));
    decodeConfig.mtpKvInputExtIndices[1] = static_cast<int>(T_ARG(39));
    decodeConfig.mtpLogitsOutputIdx = static_cast<int>(T_ARG(40));
    decodeConfig.mtpHiddenOutputIdx = static_cast<int>(T_ARG(41));
    decodeConfig.targetHiddenOutputIdx = static_cast<int>(T_ARG(42));

    // Optional versioned KV-only repair trailer. There is no longer a scalar
    // plan ABI here: the native decode loop never executes a separate
    // width-one plan - every rerun (single-row or multi-row) narrows
    // config->activeWindow on the single window plan instead.
    constexpr double MTP_REPAIR_TRAILER_MARKER = 0x4D545052;
    constexpr double MTP_BATCH_REPAIR_TRAILER_MARKER = 0x4D545042;
    constexpr double MTP_PREFIX_TRAILER_MARKER = 0x4D545050;
    const size_t tArgCount = block.getTArguments()->size();
    size_t repairStart = tArgCount;
    if (tArgCount > 45) {
      repairStart = 45;
    }
    if (repairStart < tArgCount && T_ARG(repairStart) == MTP_REPAIR_TRAILER_MARKER) {
      REQUIRE_TRUE(tArgCount >= repairStart + 16 && T_ARG(repairStart) == MTP_REPAIR_TRAILER_MARKER,
                   0, "autoregressive_decode: malformed MTP repair trailer");
      for (size_t i = repairStart; i < repairStart + 16; ++i) {
        double value = T_ARG(i);
        const bool pointerHalf = i >= repairStart + 1 && i <= repairStart + 4;
        const bool optionalIndex = i == repairStart + 9   // causal mask
            || i == repairStart + 10                       // position offset (pruned on NoPE predictors)
            || i == repairStart + 11                       // cache position
            || i == repairStart + 14                       // key-cache input
            || i == repairStart + 15;                      // value-cache input
        const double minimum = optionalIndex ? -1.0 : 0.0;
        const double maximum = pointerHalf
            ? 4294967295.0 : static_cast<double>(std::numeric_limits<int>::max());
        REQUIRE_TRUE(std::isfinite(value) && value >= minimum
                         && value <= maximum && std::floor(value) == value,
                     0, "autoregressive_decode: invalid MTP repair metadata at tArg %d", static_cast<int>(i));
      }
      const size_t r = repairStart + 1;
      uint64_t repairPlanAddr =
          (static_cast<uint64_t>(static_cast<uint32_t>(T_ARG(r + 1))) << 32)
          | static_cast<uint64_t>(static_cast<uint32_t>(T_ARG(r)));
      uint64_t repairCtxAddr =
          (static_cast<uint64_t>(static_cast<uint32_t>(T_ARG(r + 3))) << 32)
          | static_cast<uint64_t>(static_cast<uint32_t>(T_ARG(r + 2)));
      decodeConfig.mtpRepairPlanHandle =
          reinterpret_cast<graph::NativeDynamicShapePlan*>(repairPlanAddr);
      decodeConfig.mtpRepairExtInputContext = reinterpret_cast<void*>(repairCtxAddr);
      decodeConfig.mtpRepairNumPlanExternalInputs = static_cast<int>(T_ARG(r + 4));
      decodeConfig.mtpRepairNumPlanOutputs = static_cast<int>(T_ARG(r + 5));
      decodeConfig.mtpRepairInputIdsExtIdx = static_cast<int>(T_ARG(r + 6));
      decodeConfig.mtpRepairTargetHiddenExtIdx = static_cast<int>(T_ARG(r + 7));
      decodeConfig.mtpRepairCausalMaskExtIdx = static_cast<int>(T_ARG(r + 8));
      decodeConfig.mtpRepairPositionOffsetExtIdx = static_cast<int>(T_ARG(r + 9));
      decodeConfig.mtpRepairCachePositionExtIdx = static_cast<int>(T_ARG(r + 10));
      decodeConfig.mtpRepairKeyOutputIdx = static_cast<int>(T_ARG(r + 11));
      decodeConfig.mtpRepairValueOutputIdx = static_cast<int>(T_ARG(r + 12));
      decodeConfig.mtpRepairKvInputExtIndices[0] = static_cast<int>(T_ARG(r + 13));
      decodeConfig.mtpRepairKvInputExtIndices[1] = static_cast<int>(T_ARG(r + 14));
      REQUIRE_TRUE(decodeConfig.mtpRepairPlanHandle != nullptr
                       && decodeConfig.mtpRepairExtInputContext != nullptr
                       && decodeConfig.mtpRepairNumPlanExternalInputs > 0
                       && decodeConfig.mtpRepairNumPlanOutputs > 0
                       && decodeConfig.mtpRepairInputIdsExtIdx >= 0
                       && decodeConfig.mtpRepairTargetHiddenExtIdx >= 0
                       && decodeConfig.mtpRepairPositionOffsetExtIdx >= -1
                       && decodeConfig.mtpRepairPositionOffsetExtIdx < decodeConfig.mtpRepairNumPlanExternalInputs
                       && decodeConfig.mtpRepairKeyOutputIdx >= 0
                       && decodeConfig.mtpRepairValueOutputIdx >= 0,
                   0, "autoregressive_decode: invalid MTP repair plan metadata");
    }

    const bool hasScalarRepairTrailer = repairStart < tArgCount
        && T_ARG(repairStart) == MTP_REPAIR_TRAILER_MARKER;
    const size_t batchRepairStart = hasScalarRepairTrailer ? repairStart + 16 : repairStart;
    if (hasMtpBatchRepair) {
      // The prefix-select trailer may follow every repair-trailer combination, so the
      // batch trailer occupies exactly 16 tArgs at batchRepairStart; anything beyond
      // that belongs to the prefix trailer parsed after this block.
      REQUIRE_TRUE(tArgCount >= batchRepairStart + 16
                       && T_ARG(batchRepairStart) == MTP_BATCH_REPAIR_TRAILER_MARKER,
                   0, "autoregressive_decode: malformed batched MTP repair trailer");
      for (size_t i = batchRepairStart; i < batchRepairStart + 16; ++i) {
        double value = T_ARG(i);
        const bool pointerHalf = i >= batchRepairStart + 1 && i <= batchRepairStart + 4;
        const bool optionalIndex = i == batchRepairStart + 9
            || i == batchRepairStart + 10
            || i == batchRepairStart + 11
            || i == batchRepairStart + 14
            || i == batchRepairStart + 15;
        const double minimum = optionalIndex ? -1.0 : 0.0;
        const double maximum = pointerHalf
            ? 4294967295.0 : static_cast<double>(std::numeric_limits<int>::max());
        REQUIRE_TRUE(std::isfinite(value) && value >= minimum
                         && value <= maximum && std::floor(value) == value,
                     0, "autoregressive_decode: invalid batched MTP repair metadata at tArg %d",
                     static_cast<int>(i));
      }
      const size_t r = batchRepairStart + 1;
      uint64_t repairPlanAddr =
          (static_cast<uint64_t>(static_cast<uint32_t>(T_ARG(r + 1))) << 32)
          | static_cast<uint64_t>(static_cast<uint32_t>(T_ARG(r)));
      uint64_t repairCtxAddr =
          (static_cast<uint64_t>(static_cast<uint32_t>(T_ARG(r + 3))) << 32)
          | static_cast<uint64_t>(static_cast<uint32_t>(T_ARG(r + 2)));
      decodeConfig.mtpRepairBatchPlanHandle =
          reinterpret_cast<graph::NativeDynamicShapePlan*>(repairPlanAddr);
      decodeConfig.mtpRepairBatchExtInputContext = reinterpret_cast<void*>(repairCtxAddr);
      decodeConfig.mtpRepairBatchNumPlanExternalInputs = static_cast<int>(T_ARG(r + 4));
      decodeConfig.mtpRepairBatchNumPlanOutputs = static_cast<int>(T_ARG(r + 5));
      decodeConfig.mtpRepairBatchInputIdsExtIdx = static_cast<int>(T_ARG(r + 6));
      decodeConfig.mtpRepairBatchTargetHiddenExtIdx = static_cast<int>(T_ARG(r + 7));
      decodeConfig.mtpRepairBatchCausalMaskExtIdx = static_cast<int>(T_ARG(r + 8));
      decodeConfig.mtpRepairBatchPositionOffsetExtIdx = static_cast<int>(T_ARG(r + 9));
      decodeConfig.mtpRepairBatchCachePositionExtIdx = static_cast<int>(T_ARG(r + 10));
      decodeConfig.mtpRepairBatchKeyOutputIdx = static_cast<int>(T_ARG(r + 11));
      decodeConfig.mtpRepairBatchValueOutputIdx = static_cast<int>(T_ARG(r + 12));
      decodeConfig.mtpRepairBatchKvInputExtIndices[0] = static_cast<int>(T_ARG(r + 13));
      decodeConfig.mtpRepairBatchKvInputExtIndices[1] = static_cast<int>(T_ARG(r + 14));
      REQUIRE_TRUE(decodeConfig.mtpRepairBatchPlanHandle != nullptr
                       && decodeConfig.mtpRepairBatchExtInputContext != nullptr
                       && decodeConfig.mtpRepairBatchNumPlanExternalInputs > 0
                       && decodeConfig.mtpRepairBatchNumPlanOutputs > 0
                       && decodeConfig.mtpRepairBatchInputIdsExtIdx >= 0
                       && decodeConfig.mtpRepairBatchInputIdsExtIdx < decodeConfig.mtpRepairBatchNumPlanExternalInputs
                       && decodeConfig.mtpRepairBatchTargetHiddenExtIdx >= 0
                       && decodeConfig.mtpRepairBatchTargetHiddenExtIdx < decodeConfig.mtpRepairBatchNumPlanExternalInputs
                       && decodeConfig.mtpRepairBatchKeyOutputIdx >= 0
                       && decodeConfig.mtpRepairBatchKeyOutputIdx < decodeConfig.mtpRepairBatchNumPlanOutputs
                       && decodeConfig.mtpRepairBatchValueOutputIdx >= 0
                       && decodeConfig.mtpRepairBatchValueOutputIdx < decodeConfig.mtpRepairBatchNumPlanOutputs,
                   0, "autoregressive_decode: invalid batched MTP repair plan metadata");
      // Optional K/V-only pruned inputs: -1 means absent; otherwise in range.
      const auto optionalBatchIdxValid = [&](int idx) {
        return idx == -1 || (idx >= 0 && idx < decodeConfig.mtpRepairBatchNumPlanExternalInputs);
      };
      REQUIRE_TRUE(optionalBatchIdxValid(decodeConfig.mtpRepairBatchCausalMaskExtIdx)
                       && optionalBatchIdxValid(decodeConfig.mtpRepairBatchPositionOffsetExtIdx)
                       && optionalBatchIdxValid(decodeConfig.mtpRepairBatchCachePositionExtIdx)
                       && optionalBatchIdxValid(decodeConfig.mtpRepairBatchKvInputExtIndices[0])
                       && optionalBatchIdxValid(decodeConfig.mtpRepairBatchKvInputExtIndices[1]),
                   0, "autoregressive_decode: invalid optional batched MTP repair index");
    } else {
      // No batched repair trailer: the region from batchRepairStart onward is empty,
      // the MoHP DFlash2 trailer (0x44464D48), or the prefix-select trailer.
      constexpr double DFLASH2_MOHP_TRAILER_MARKER = 0x44464D48;  // "DFMH"
      REQUIRE_TRUE(batchRepairStart == tArgCount
                       || T_ARG(batchRepairStart) == MTP_PREFIX_TRAILER_MARKER
                       || (hasDflash2Plan && T_ARG(batchRepairStart) == DFLASH2_MOHP_TRAILER_MARKER),
                   0, "autoregressive_decode: unexpected trailing MTP repair metadata");
    }

    // Accepted-prefix capture trailer (0x4D545050): self-contained and optional, and
    // it may follow ANY combination of the repair trailers. When MoHP (hasDflash2Plan)
    // is active, the DFMH trailer sits immediately after the repair trailers and
    // precedes the optional prefix trailer.
    {
      size_t trailerEnd = batchRepairStart;
      if (hasMtpBatchRepair) {
        trailerEnd = batchRepairStart + 16;
      }
      mtpTrailerEnd = trailerEnd;
      if (!hasDflash2Plan) {
        if (trailerEnd < tArgCount && T_ARG(trailerEnd) == MTP_PREFIX_TRAILER_MARKER) {
          parsePrefixSelectTrailer(trailerEnd);
        } else {
          REQUIRE_TRUE(trailerEnd == tArgCount, 0,
                       "autoregressive_decode: unexpected trailing MTP metadata");
        }
      }
    }

    decodeConfig.mtpInputIds = mtpInputIds;
    decodeConfig.mtpTargetHidden = mtpTargetHidden;
    decodeConfig.mtpCausalMask = mtpCausalMask;
    decodeConfig.mtpPositionOffset = mtpPositionOffset;
    decodeConfig.mtpCachePosition = mtpCachePosition;
    decodeConfig.mtpKvBuffers[0] = mtpKeyCache;
    decodeConfig.mtpKvBuffers[1] = mtpValueCache;

    REQUIRE_TRUE(decodeConfig.mtpPlanHandle != nullptr
                     && decodeConfig.mtpExtInputContext != nullptr,
                 0, "autoregressive_decode: MTP plan/context handles must be non-null");
    REQUIRE_TRUE(decodeConfig.mtpNumPlanExternalInputs > 0
                     && decodeConfig.mtpNumPlanOutputs > 0,
                 0, "autoregressive_decode: invalid MTP plan dimensions: inputs=%d outputs=%d",
                 decodeConfig.mtpNumPlanExternalInputs, decodeConfig.mtpNumPlanOutputs);
    REQUIRE_TRUE(mtpInputIds->rankOf() == 2 && mtpInputIds->lengthOf() == 1, 0,
                 "autoregressive_decode: mtpInputIds must be scalar-shaped [1,1], got rank=%d length=%lld",
                 mtpInputIds->rankOf(), mtpInputIds->lengthOf());
    REQUIRE_TRUE(mtpTargetHidden->rankOf() == 3 && mtpTargetHidden->sizeAt(0) == 1
                     && mtpTargetHidden->sizeAt(1) == 1,
                 0, "autoregressive_decode: mtpTargetHidden must be [1,1,hidden]");
    REQUIRE_TRUE(mtpCausalMask->rankOf() == 4, 0,
                 "autoregressive_decode: mtpCausalMask must be rank 4, got %d",
                 mtpCausalMask->rankOf());
    REQUIRE_TRUE(mtpPositionOffset->lengthOf() == 1 && mtpCachePosition->lengthOf() == 1,
                 0, "autoregressive_decode: MTP position/cache inputs must be scalar arrays");
    REQUIRE_TRUE(mtpKeyCache != nullptr && mtpValueCache != nullptr, 0,
                 "autoregressive_decode: MTP key/value cache arrays must be non-null");
    REQUIRE_TRUE(decodeConfig.mtpInputIdsExtIdx >= 0
                     && decodeConfig.mtpInputIdsExtIdx < decodeConfig.mtpNumPlanExternalInputs
                     && decodeConfig.mtpTargetHiddenExtIdx >= 0
                     && decodeConfig.mtpTargetHiddenExtIdx < decodeConfig.mtpNumPlanExternalInputs
                     && decodeConfig.mtpCausalMaskExtIdx >= -1
                     && decodeConfig.mtpCausalMaskExtIdx < decodeConfig.mtpNumPlanExternalInputs
                     && decodeConfig.mtpPositionOffsetExtIdx >= -1
                     && decodeConfig.mtpPositionOffsetExtIdx < decodeConfig.mtpNumPlanExternalInputs
                     && decodeConfig.mtpCachePositionExtIdx >= 0
                     && decodeConfig.mtpCachePositionExtIdx < decodeConfig.mtpNumPlanExternalInputs
                     && decodeConfig.mtpKvInputExtIndices[0] >= 0
                     && decodeConfig.mtpKvInputExtIndices[0] < decodeConfig.mtpNumPlanExternalInputs
                     && decodeConfig.mtpKvInputExtIndices[1] >= 0
                     && decodeConfig.mtpKvInputExtIndices[1] < decodeConfig.mtpNumPlanExternalInputs
                     && decodeConfig.mtpLogitsOutputIdx >= 0
                     && decodeConfig.mtpLogitsOutputIdx < decodeConfig.mtpNumPlanOutputs
                     && decodeConfig.mtpHiddenOutputIdx >= 0
                     && decodeConfig.mtpHiddenOutputIdx < decodeConfig.mtpNumPlanOutputs
                     && decodeConfig.targetHiddenOutputIdx >= 0,
                 0, "autoregressive_decode: unresolved or out-of-range MTP plan index");

    if (hasMtpBatchRepair) {
      REQUIRE_TRUE(mtpRepairBatchInputIds != nullptr && mtpRepairBatchTargetHidden != nullptr
                       && mtpRepairBatchCausalMask != nullptr
                       && mtpRepairBatchPositionOffset != nullptr
                       && mtpRepairBatchCachePosition != nullptr,
                   0, "autoregressive_decode: batched MTP repair input is null");
      REQUIRE_TRUE(mtpRepairBatchInputIds->rankOf() == 2, 0,
                   "autoregressive_decode: batched MTP repair ids must be rank 2");
      const LongType repairWidth = mtpRepairBatchInputIds->sizeAt(1);
      decodeConfig.mtpRepairBatchWidth = static_cast<int>(repairWidth);
      REQUIRE_TRUE(mtpRepairBatchInputIds->dataType() == DataType::INT64
                       && mtpRepairBatchInputIds->sizeAt(0) == 1 && repairWidth > 0
                       && mtpRepairBatchTargetHidden->rankOf() == 3
                       && mtpRepairBatchTargetHidden->sizeAt(0) == 1
                       && mtpRepairBatchTargetHidden->sizeAt(1) == repairWidth
                       && mtpRepairBatchCausalMask->rankOf() == 4
                       && mtpRepairBatchCausalMask->sizeAt(0) == 1
                       && mtpRepairBatchCausalMask->sizeAt(1) == 1
                       && mtpRepairBatchCausalMask->sizeAt(2) == repairWidth
                       && mtpRepairBatchCausalMask->sizeAt(3) > 0
                       && mtpRepairBatchPositionOffset->dataType() == DataType::INT64
                       && mtpRepairBatchCachePosition->dataType() == DataType::INT64
                       && mtpRepairBatchPositionOffset->lengthOf() == 1
                       && mtpRepairBatchCachePosition->lengthOf() == 1,
                   0, "autoregressive_decode: batched MTP repair arrays must be "
                      "ids [1,W] INT64, hidden [1,W,H], mask [1,1,W,L], scalar pos/cache");
      REQUIRE_TRUE(decodeConfig.mtpRepairBatchInputIdsExtIdx >= 0
                       && decodeConfig.mtpRepairBatchInputIdsExtIdx
                           < decodeConfig.mtpRepairBatchNumPlanExternalInputs
                       && decodeConfig.mtpRepairBatchTargetHiddenExtIdx >= 0
                       && decodeConfig.mtpRepairBatchTargetHiddenExtIdx
                           < decodeConfig.mtpRepairBatchNumPlanExternalInputs
                       && decodeConfig.mtpRepairBatchKeyOutputIdx >= 0
                       && decodeConfig.mtpRepairBatchKeyOutputIdx
                           < decodeConfig.mtpRepairBatchNumPlanOutputs
                       && decodeConfig.mtpRepairBatchValueOutputIdx >= 0
                       && decodeConfig.mtpRepairBatchValueOutputIdx
                           < decodeConfig.mtpRepairBatchNumPlanOutputs,
                   0, "autoregressive_decode: unresolved batched MTP repair plan indices");
      // Optional K/V-only pruned indices (-1 allowed, in-range otherwise) are
      // re-verified here so the bounds block agrees with the trailer contract.
      const int numBatchPlanInputs = decodeConfig.mtpRepairBatchNumPlanExternalInputs;
      const auto batchOptionalIdxValid = [numBatchPlanInputs](int idx) {
        return idx == -1 || (idx >= 0 && idx < numBatchPlanInputs);
      };
      REQUIRE_TRUE(batchOptionalIdxValid(decodeConfig.mtpRepairBatchCausalMaskExtIdx)
                       && batchOptionalIdxValid(decodeConfig.mtpRepairBatchPositionOffsetExtIdx)
                       && batchOptionalIdxValid(decodeConfig.mtpRepairBatchCachePositionExtIdx)
                       && batchOptionalIdxValid(decodeConfig.mtpRepairBatchKvInputExtIndices[0])
                       && batchOptionalIdxValid(decodeConfig.mtpRepairBatchKvInputExtIndices[1]),
                   0, "autoregressive_decode: out-of-range optional batched MTP repair index");
    }
  }

  // Draft-model drafter (speculatorType 3). Wire layout:
  //   tArgs[27,28]  draft plan handle low / high 32 bits
  //   tArgs[29,30]  draft ext-input Context handle low / high 32 bits
  //   tArgs[31,32]  numPlanExternalInputs, numPlanOutputs of the draft plan
  //   tArgs[33]     inputIdsExtIdx (required)       tArgs[34] positionIdsExtIdx (-1 = none)
  //   tArgs[35]     causalMaskExtIdx (-1 = none)    tArgs[36] positionOffsetExtIdx (-1 = none)
  //   tArgs[37]     cachePositionExtIdx (-1 = none) tArgs[38] attentionMaskExtIdx (-1 = none)
  //   tArgs[39]     attnMaskReformatExtIdx (-1)     tArgs[40] logitsOutputIdx
  //   tArgs[41]     number N of KV-cache ext inputs (even)           tArgs[42] reserved, 0
  //   tArgs[45..]   DRFT trailer: marker 0x44524654, then the N KV ext-input indices; the optional
  //                 accepted-prefix state-selection trailer (0x4D545050) follows it.
  size_t draftTrailerEnd = 0;
  constexpr double DRAFT_TRAILER_MARKER = 0x44524654;
  if (hasDraftPlan) {
    REQUIRE_TRUE(speculatorType_arg == 3, 0,
                 "autoregressive_decode: the draft-model plan bit requires speculatorType=3, got %d",
                 speculatorType_arg);
    const size_t draftTArgCount = block.getTArguments()->size();
    REQUIRE_TRUE(draftTArgCount > 45, 0,
                 "autoregressive_decode: draft-model metadata requires tArgs[27..42] and the DRFT trailer at tArg 45, "
                 "got %d tArgs", static_cast<int>(draftTArgCount));
    for (size_t i = 27; i <= 42; ++i) {
      const double value = T_ARG(i);
      const bool pointerHalf = i <= 30;
      const bool optionalIndex = i >= 34 && i <= 39;
      const double minimum = optionalIndex ? -1.0 : 0.0;
      const double maximum = pointerHalf ? 4294967295.0 : static_cast<double>(std::numeric_limits<int>::max());
      REQUIRE_TRUE(std::isfinite(value) && value >= minimum && value <= maximum && std::floor(value) == value, 0,
                   "autoregressive_decode: invalid draft-model metadata at tArg %d", static_cast<int>(i));
    }
    const uint64_t draftPlanAddr = (static_cast<uint64_t>(static_cast<uint32_t>(T_ARG(28))) << 32)
                                   | static_cast<uint64_t>(static_cast<uint32_t>(T_ARG(27)));
    const uint64_t draftContextAddr = (static_cast<uint64_t>(static_cast<uint32_t>(T_ARG(30))) << 32)
                                      | static_cast<uint64_t>(static_cast<uint32_t>(T_ARG(29)));
    decodeConfig.draftPlanHandle = reinterpret_cast<graph::NativeDynamicShapePlan*>(draftPlanAddr);
    decodeConfig.draftExtInputContext = reinterpret_cast<void*>(draftContextAddr);
    decodeConfig.draftNumPlanExternalInputs = static_cast<int>(T_ARG(31));
    decodeConfig.draftNumPlanOutputs = static_cast<int>(T_ARG(32));
    decodeConfig.draftInputIdsExtIdx = static_cast<int>(T_ARG(33));
    decodeConfig.draftPosIdsExtIdx = static_cast<int>(T_ARG(34));
    decodeConfig.draftCausalMaskExtIdx = static_cast<int>(T_ARG(35));
    decodeConfig.draftPositionOffsetExtIdx = static_cast<int>(T_ARG(36));
    decodeConfig.draftCachePositionExtIdx = static_cast<int>(T_ARG(37));
    decodeConfig.draftAttentionMaskExtIdx = static_cast<int>(T_ARG(38));
    decodeConfig.draftAttnMaskReformatExtIdx = static_cast<int>(T_ARG(39));
    decodeConfig.draftLogitsOutputIdx = static_cast<int>(T_ARG(40));
    decodeConfig.draftNumKvInputs = static_cast<int>(T_ARG(41));
    REQUIRE_TRUE(T_ARG(42) == 0.0, 0, "autoregressive_decode: draft-model reserved tArg 42 must be 0");
    REQUIRE_TRUE(decodeConfig.draftPlanHandle != nullptr && decodeConfig.draftExtInputContext != nullptr
                     && decodeConfig.draftNumPlanExternalInputs > 0 && decodeConfig.draftNumPlanOutputs > 0
                     && decodeConfig.draftInputIdsExtIdx >= 0 && decodeConfig.draftLogitsOutputIdx >= 0,
                 0, "autoregressive_decode: invalid draft-model plan metadata");
    const int draftExt = decodeConfig.draftNumPlanExternalInputs;
    const auto draftExtOk = [&](int idx) { return idx < draftExt; };
    REQUIRE_TRUE(draftExtOk(decodeConfig.draftInputIdsExtIdx) && draftExtOk(decodeConfig.draftPosIdsExtIdx)
                     && draftExtOk(decodeConfig.draftCausalMaskExtIdx)
                     && draftExtOk(decodeConfig.draftPositionOffsetExtIdx)
                     && draftExtOk(decodeConfig.draftCachePositionExtIdx)
                     && draftExtOk(decodeConfig.draftAttentionMaskExtIdx)
                     && draftExtOk(decodeConfig.draftAttnMaskReformatExtIdx)
                     && decodeConfig.draftLogitsOutputIdx < decodeConfig.draftNumPlanOutputs,
                 0, "autoregressive_decode: draft-model external-input / output index is out of range");
    REQUIRE_TRUE(decodeConfig.draftNumKvInputs >= 0
                     && decodeConfig.draftNumKvInputs <= helpers::AutoregressiveDecodeConfig::DRAFT_MAX_KV_INPUTS
                     && decodeConfig.draftNumKvInputs % 2 == 0,
                 0, "autoregressive_decode: draft-model KV input count %d must be even and in [0,%d]",
                 decodeConfig.draftNumKvInputs, helpers::AutoregressiveDecodeConfig::DRAFT_MAX_KV_INPUTS);
    const size_t kvWords = static_cast<size_t>(decodeConfig.draftNumKvInputs);
    REQUIRE_TRUE(draftTArgCount >= 46 + kvWords && T_ARG(45) == DRAFT_TRAILER_MARKER, 0,
                 "autoregressive_decode: malformed draft-model DRFT trailer");
    for (size_t i = 0; i < kvWords; ++i) {
      const double value = T_ARG(46 + i);
      REQUIRE_TRUE(std::isfinite(value) && std::floor(value) == value && value >= 0.0 && value < draftExt, 0,
                   "autoregressive_decode: invalid draft-model KV ext-input index at word %d", static_cast<int>(i));
      decodeConfig.draftKvInputExtIndices[i] = static_cast<int>(value);
    }
    draftTrailerEnd = 46 + kvWords;
  } else {
    REQUIRE_TRUE(speculatorType_arg != 3, 0,
                 "autoregressive_decode: speculatorType=3 (draft model) requires the draft-model plan bit (16384)");
  }

  // DFlash2 block-diffusion drafter (speculatorType 4 standalone, or 5 MoHP combined with MTP; bit 18 / 262144).
  size_t dflash2TrailerEnd = 0;
  constexpr double DFLASH2_TRAILER_MARKER = 0x44464C32;       // "DFL2"
  constexpr double DFLASH2_MOHP_TRAILER_MARKER = 0x44464D48;  // "DFMH"
  if (hasDflash2Plan && !hasMtpPlan) {
    REQUIRE_TRUE(speculatorType_arg == 4, 0,
                 "autoregressive_decode: standalone DFlash2 plan bit (262144) requires speculatorType=4, got %d",
                 speculatorType_arg);
    const size_t tArgCount = block.getTArguments()->size();
    REQUIRE_TRUE(tArgCount >= 55, 0,
                 "autoregressive_decode: DFlash2 metadata requires at least 55 tArgs, got %d",
                 static_cast<int>(tArgCount));
    const uint64_t draftPlanAddr = (static_cast<uint64_t>(static_cast<uint32_t>(T_ARG(28))) << 32)
                                   | static_cast<uint64_t>(static_cast<uint32_t>(T_ARG(27)));
    const uint64_t draftCtxAddr = (static_cast<uint64_t>(static_cast<uint32_t>(T_ARG(30))) << 32)
                                  | static_cast<uint64_t>(static_cast<uint32_t>(T_ARG(29)));
    decodeConfig.dflashDraftPlanHandle = reinterpret_cast<graph::NativeDynamicShapePlan*>(draftPlanAddr);
    decodeConfig.dflashDraftExtInputContext = reinterpret_cast<void*>(draftCtxAddr);
    decodeConfig.dflashDraftNumPlanExternalInputs = static_cast<int>(T_ARG(31));
    decodeConfig.dflashDraftNumPlanOutputs = static_cast<int>(T_ARG(32));
    decodeConfig.dflashDraftInputIdsExtIdx = static_cast<int>(T_ARG(33));
    decodeConfig.dflashDraftAnchorIdExtIdx = static_cast<int>(T_ARG(34));
    decodeConfig.dflashDraftCausalMaskExtIdx = static_cast<int>(T_ARG(35));
    decodeConfig.dflashDraftPositionOffsetExtIdx = static_cast<int>(T_ARG(36));
    decodeConfig.dflashDraftCachePositionExtIdx = static_cast<int>(T_ARG(37));
    decodeConfig.dflashDraftIdsOutputIdx = static_cast<int>(T_ARG(38));
    decodeConfig.dflashTargetHiddenOutputIdx = static_cast<int>(T_ARG(39));
    decodeConfig.dflashBlockSize = static_cast<int>(T_ARG(40));
    decodeConfig.dflashMaskTokenId = static_cast<LongType>(T_ARG(41));
    decodeConfig.dflashSlidingWindow = static_cast<int>(T_ARG(42));
    REQUIRE_TRUE(T_ARG(45) == DFLASH2_TRAILER_MARKER, 0,
                 "autoregressive_decode: missing DFL2 trailer marker at tArg 45");
    const uint64_t kvPlanAddr = (static_cast<uint64_t>(static_cast<uint32_t>(T_ARG(47))) << 32)
                                | static_cast<uint64_t>(static_cast<uint32_t>(T_ARG(46)));
    const uint64_t kvCtxAddr = (static_cast<uint64_t>(static_cast<uint32_t>(T_ARG(49))) << 32)
                               | static_cast<uint64_t>(static_cast<uint32_t>(T_ARG(48)));
    decodeConfig.dflashKvPlanHandle = reinterpret_cast<graph::NativeDynamicShapePlan*>(kvPlanAddr);
    decodeConfig.dflashKvExtInputContext = reinterpret_cast<void*>(kvCtxAddr);
    decodeConfig.dflashKvNumPlanExternalInputs = static_cast<int>(T_ARG(50));
    decodeConfig.dflashKvNumPlanOutputs = static_cast<int>(T_ARG(51));
    decodeConfig.dflashKvCtxHiddenExtIdx = static_cast<int>(T_ARG(52));
    decodeConfig.dflashKvPositionOffsetExtIdx = static_cast<int>(T_ARG(53));
    decodeConfig.dflashNumLayers = static_cast<int>(T_ARG(54));
    REQUIRE_TRUE(decodeConfig.dflashDraftPlanHandle != nullptr && decodeConfig.dflashDraftExtInputContext != nullptr
                     && decodeConfig.dflashKvPlanHandle != nullptr && decodeConfig.dflashKvExtInputContext != nullptr
                     && decodeConfig.dflashBlockSize >= 2 && decodeConfig.dflashBlockSize <= 33
                     && decodeConfig.dflashNumLayers >= 1
                     && decodeConfig.dflashNumLayers <= helpers::AutoregressiveDecodeConfig::DFLASH2_MAX_LAYERS
                     && decodeConfig.dflashTargetHiddenOutputIdx >= 0,
                 0, "autoregressive_decode: invalid DFlash2 plan metadata");
    const size_t kvPairs = static_cast<size_t>(2 * decodeConfig.dflashNumLayers);
    REQUIRE_TRUE(tArgCount >= 55 + 2 * kvPairs, 0,
                 "autoregressive_decode: truncated DFL2 trailer (need %d tArgs, got %d)",
                 static_cast<int>(55 + 2 * kvPairs), static_cast<int>(tArgCount));
    for (size_t i = 0; i < kvPairs; ++i) {
      decodeConfig.dflashDraftKvInputExtIndices[i] = static_cast<int>(T_ARG(55 + i));
      decodeConfig.dflashKvOutputIndices[i] = static_cast<int>(T_ARG(55 + kvPairs + i));
    }
    dflash2TrailerEnd = 55 + 2 * kvPairs;
    constexpr double DFLASH_PREFIX_TRAILER_MARKER = 0x4D545050;
    if (dflash2TrailerEnd < tArgCount && T_ARG(dflash2TrailerEnd) == DFLASH_PREFIX_TRAILER_MARKER) {
      parsePrefixSelectTrailer(dflash2TrailerEnd);
    } else {
      REQUIRE_TRUE(dflash2TrailerEnd == tArgCount, 0,
                   "autoregressive_decode: unexpected trailing DFlash2 metadata");
    }
  } else if (hasDflash2Plan && hasMtpPlan) {
    REQUIRE_TRUE(speculatorType_arg == 5, 0,
                 "autoregressive_decode: combined MTP+DFlash2 MoHP requires speculatorType=5, got %d",
                 speculatorType_arg);
    const size_t tArgCount = block.getTArguments()->size();
    const size_t base = mtpTrailerEnd;
    REQUIRE_TRUE(tArgCount >= base + 27 && T_ARG(base) == DFLASH2_MOHP_TRAILER_MARKER, 0,
                 "autoregressive_decode: missing or truncated DFMH trailer at tArg %d (total=%d)",
                 static_cast<int>(base), static_cast<int>(tArgCount));
    const uint64_t draftPlanAddr = (static_cast<uint64_t>(static_cast<uint32_t>(T_ARG(base + 2))) << 32)
                                   | static_cast<uint64_t>(static_cast<uint32_t>(T_ARG(base + 1)));
    const uint64_t draftCtxAddr = (static_cast<uint64_t>(static_cast<uint32_t>(T_ARG(base + 4))) << 32)
                                  | static_cast<uint64_t>(static_cast<uint32_t>(T_ARG(base + 3)));
    decodeConfig.dflashDraftPlanHandle = reinterpret_cast<graph::NativeDynamicShapePlan*>(draftPlanAddr);
    decodeConfig.dflashDraftExtInputContext = reinterpret_cast<void*>(draftCtxAddr);
    decodeConfig.dflashDraftNumPlanExternalInputs = static_cast<int>(T_ARG(base + 5));
    decodeConfig.dflashDraftNumPlanOutputs = static_cast<int>(T_ARG(base + 6));
    decodeConfig.dflashDraftInputIdsExtIdx = static_cast<int>(T_ARG(base + 7));
    decodeConfig.dflashDraftAnchorIdExtIdx = static_cast<int>(T_ARG(base + 8));
    decodeConfig.dflashDraftCausalMaskExtIdx = static_cast<int>(T_ARG(base + 9));
    decodeConfig.dflashDraftPositionOffsetExtIdx = static_cast<int>(T_ARG(base + 10));
    decodeConfig.dflashDraftCachePositionExtIdx = static_cast<int>(T_ARG(base + 11));
    decodeConfig.dflashDraftIdsOutputIdx = static_cast<int>(T_ARG(base + 12));
    decodeConfig.dflashTargetHiddenOutputIdx = static_cast<int>(T_ARG(base + 13));
    decodeConfig.dflashBlockSize = static_cast<int>(T_ARG(base + 14));
    decodeConfig.dflashMaskTokenId = static_cast<LongType>(T_ARG(base + 15));
    decodeConfig.dflashSlidingWindow = static_cast<int>(T_ARG(base + 16));
    decodeConfig.dflashMtpLogitsExtIdx = static_cast<int>(T_ARG(base + 17));
    const uint64_t kvPlanAddr = (static_cast<uint64_t>(static_cast<uint32_t>(T_ARG(base + 19))) << 32)
                                | static_cast<uint64_t>(static_cast<uint32_t>(T_ARG(base + 18)));
    const uint64_t kvCtxAddr = (static_cast<uint64_t>(static_cast<uint32_t>(T_ARG(base + 21))) << 32)
                               | static_cast<uint64_t>(static_cast<uint32_t>(T_ARG(base + 20)));
    decodeConfig.dflashKvPlanHandle = reinterpret_cast<graph::NativeDynamicShapePlan*>(kvPlanAddr);
    decodeConfig.dflashKvExtInputContext = reinterpret_cast<void*>(kvCtxAddr);
    decodeConfig.dflashKvNumPlanExternalInputs = static_cast<int>(T_ARG(base + 22));
    decodeConfig.dflashKvNumPlanOutputs = static_cast<int>(T_ARG(base + 23));
    decodeConfig.dflashKvCtxHiddenExtIdx = static_cast<int>(T_ARG(base + 24));
    decodeConfig.dflashKvPositionOffsetExtIdx = static_cast<int>(T_ARG(base + 25));
    decodeConfig.dflashNumLayers = static_cast<int>(T_ARG(base + 26));
    REQUIRE_TRUE(decodeConfig.dflashDraftPlanHandle != nullptr && decodeConfig.dflashDraftExtInputContext != nullptr
                     && decodeConfig.dflashKvPlanHandle != nullptr && decodeConfig.dflashKvExtInputContext != nullptr
                     && decodeConfig.dflashBlockSize >= 2 && decodeConfig.dflashBlockSize <= 33
                     && decodeConfig.dflashNumLayers >= 1
                     && decodeConfig.dflashNumLayers <= helpers::AutoregressiveDecodeConfig::DFLASH2_MAX_LAYERS
                     && decodeConfig.dflashTargetHiddenOutputIdx >= 0
                     && decodeConfig.dflashMtpLogitsExtIdx >= 0
                     && decodeConfig.dflashMtpLogitsExtIdx < decodeConfig.dflashDraftNumPlanExternalInputs,
                 0, "autoregressive_decode: invalid DFlash2 MoHP plan metadata");
    const size_t kvPairs = static_cast<size_t>(2 * decodeConfig.dflashNumLayers);
    REQUIRE_TRUE(tArgCount >= base + 27 + 2 * kvPairs, 0,
                 "autoregressive_decode: truncated DFMH trailer (need %d tArgs, got %d)",
                 static_cast<int>(base + 27 + 2 * kvPairs), static_cast<int>(tArgCount));
    for (size_t i = 0; i < kvPairs; ++i) {
      decodeConfig.dflashDraftKvInputExtIndices[i] = static_cast<int>(T_ARG(base + 27 + i));
      decodeConfig.dflashKvOutputIndices[i] = static_cast<int>(T_ARG(base + 27 + kvPairs + i));
    }
    dflash2TrailerEnd = base + 27 + 2 * kvPairs;
    constexpr double DFLASH_PREFIX_TRAILER_MARKER = 0x4D545050;
    if (dflash2TrailerEnd < tArgCount && T_ARG(dflash2TrailerEnd) == DFLASH_PREFIX_TRAILER_MARKER) {
      parsePrefixSelectTrailer(dflash2TrailerEnd);
    } else {
      REQUIRE_TRUE(dflash2TrailerEnd == tArgCount, 0,
                   "autoregressive_decode: unexpected trailing DFlash2 MoHP metadata");
    }
  } else {
    REQUIRE_TRUE(speculatorType_arg != 4 && speculatorType_arg != 5, 0,
                 "autoregressive_decode: speculatorType=%d (DFlash2/MoHP) requires bit 18 (262144)",
                 speculatorType_arg);
  }

  int iArgCount = block.getIArguments()->size();

  // Optional MTP QSA indexer key-cache trailer (optionalMask bit 17 / 131072, e.g. Qwen4-35B-A3B).
  // Placed at the very end of iArgs (after any PLEN and stop-sequence trailers) and peeled first.
  const bool hasMtpQsaTrailer = (optionalMask & 131072) != 0;
  int parsedMtpQsaExtIdx = -1;
  int parsedMtpQsaKRawOutIdx = -1;
  int parsedMtpRepairQsaKRawOutIdx = -1;
  int parsedMtpRepairBatchQsaKRawOutIdx = -1;
  if (hasMtpQsaTrailer) {
    constexpr LongType kMtpQsaMagic = 0x4D515341LL;  // "MQSA"
    REQUIRE_TRUE(iArgCount > 6, 0, "autoregressive_decode: missing MQSA trailer");
    LongType mqsaLen = INT_ARG(iArgCount - 1);
    REQUIRE_TRUE(mqsaLen == 6 && mqsaLen <= iArgCount - 5, 0,
                 "autoregressive_decode: invalid MQSA trailer length %lld",
                 static_cast<long long>(mqsaLen));
    int mqsaStart = iArgCount - static_cast<int>(mqsaLen);
    REQUIRE_TRUE(INT_ARG(mqsaStart) == kMtpQsaMagic, 0,
                 "autoregressive_decode: MQSA trailer magic mismatch");
    parsedMtpQsaExtIdx = static_cast<int>(INT_ARG(mqsaStart + 1));
    parsedMtpQsaKRawOutIdx = static_cast<int>(INT_ARG(mqsaStart + 2));
    parsedMtpRepairQsaKRawOutIdx = static_cast<int>(INT_ARG(mqsaStart + 3));
    parsedMtpRepairBatchQsaKRawOutIdx = static_cast<int>(INT_ARG(mqsaStart + 4));
    iArgCount = mqsaStart;
  }

  // Optional native PLE n-gram hasher trailer (optionalMask bit 16 / 65536).
  // Placed at the very end of iArgs (after any stop-sequence trailer) so existing
  // stop-sequence and plan-config offsets remain 100% untouched.
  const bool hasPleTrailer = (optionalMask & 65536) != 0;
  std::vector<LongType> pleMultipliersVec;
  std::vector<LongType> pleHeadVocabSizesVec;
  std::vector<LongType> pleHeadOffsetsVec;
  std::vector<LongType> pleInitialHistoryVec;
  int parsedPleExtIdx = -1;
  int parsedPleNgramSize = 0;
  int parsedPleHeadsPerNgram = 0;
  LongType parsedPleEosTokenId = 0;
  if (hasPleTrailer) {
    constexpr LongType kPleMagic = 0x504C454ELL;  // "PLEN"
    REQUIRE_TRUE(iArgCount > 6, 0, "autoregressive_decode: missing PLE trailer length");
    LongType pleLenArg = INT_ARG(iArgCount - 1);
    REQUIRE_TRUE(pleLenArg >= 6 && pleLenArg <= iArgCount - 5, 0,
                 "autoregressive_decode: invalid PLE trailer length %lld",
                 static_cast<long long>(pleLenArg));
    int pleStart = iArgCount - static_cast<int>(pleLenArg);
    REQUIRE_TRUE(INT_ARG(pleStart) == kPleMagic, 0,
                 "autoregressive_decode: PLE trailer magic mismatch");
    LongType extIdxArg = INT_ARG(pleStart + 1);
    LongType ngramSizeArg = INT_ARG(pleStart + 2);
    LongType headsPerNgramArg = INT_ARG(pleStart + 3);
    LongType pleEosArg = INT_ARG(pleStart + 4);
    REQUIRE_TRUE(extIdxArg >= 0 && extIdxArg <= std::numeric_limits<int>::max(), 0,
                 "autoregressive_decode: invalid PLE ext index %lld", static_cast<long long>(extIdxArg));
    REQUIRE_TRUE(ngramSizeArg >= 2 && ngramSizeArg <= helpers::AutoregressiveDecodeConfig::PLE_MAX_NGRAM_SIZE, 0,
                 "autoregressive_decode: invalid PLE ngramSize %lld", static_cast<long long>(ngramSizeArg));
    REQUIRE_TRUE(headsPerNgramArg >= 1 && headsPerNgramArg <= helpers::AutoregressiveDecodeConfig::PLE_MAX_TOTAL_HEADS, 0,
                 "autoregressive_decode: invalid PLE headsPerNgram %lld", static_cast<long long>(headsPerNgramArg));
    const int ngramSize = static_cast<int>(ngramSizeArg);
    const int headsPerNgram = static_cast<int>(headsPerNgramArg);
    const int nPrev = ngramSize - 1;
    const int totalHeads = nPrev * headsPerNgram;
    REQUIRE_TRUE(totalHeads >= 1 && totalHeads <= helpers::AutoregressiveDecodeConfig::PLE_MAX_TOTAL_HEADS, 0,
                 "autoregressive_decode: invalid PLE totalHeads %d", totalHeads);
    const LongType expectedPleLen = 5LL + ngramSize + 2LL * totalHeads + nPrev + 1LL;
    REQUIRE_TRUE(pleLenArg == expectedPleLen, 0,
                 "autoregressive_decode: PLE trailer length mismatch (got %lld, expected %lld)",
                 static_cast<long long>(pleLenArg), static_cast<long long>(expectedPleLen));
    int cur = pleStart + 5;
    pleMultipliersVec.resize(static_cast<size_t>(ngramSize));
    for (int i = 0; i < ngramSize; ++i) pleMultipliersVec[i] = INT_ARG(cur++);
    pleHeadVocabSizesVec.resize(static_cast<size_t>(totalHeads));
    for (int i = 0; i < totalHeads; ++i) {
      LongType v = INT_ARG(cur++);
      REQUIRE_TRUE(v > 0, 0, "autoregressive_decode: PLE head vocab size must be > 0");
      pleHeadVocabSizesVec[i] = v;
    }
    pleHeadOffsetsVec.resize(static_cast<size_t>(totalHeads));
    for (int i = 0; i < totalHeads; ++i) pleHeadOffsetsVec[i] = INT_ARG(cur++);
    pleInitialHistoryVec.resize(static_cast<size_t>(nPrev));
    for (int i = 0; i < nPrev; ++i) pleInitialHistoryVec[i] = INT_ARG(cur++);
    parsedPleExtIdx = static_cast<int>(extIdxArg);
    parsedPleNgramSize = ngramSize;
    parsedPleHeadsPerNgram = headsPerNgram;
    parsedPleEosTokenId = pleEosArg;
    // Peel PLE trailer off iArgCount so downstream stop-sequence & plan-config parsers stay unchanged.
    iArgCount = pleStart;
  }

  bool hasStopSequenceTrailer = (optionalMask & 512) != 0;
  int declaredTrailerStart = -1;
  if (hasStopSequenceTrailer) {
    REQUIRE_TRUE(iArgCount > 5, 0, "autoregressive_decode: missing stop trailer length");
    LongType trailerLengthArg = INT_ARG(iArgCount - 1);
    REQUIRE_TRUE(trailerLengthArg >= 6 && trailerLengthArg <= iArgCount - 5, 0,
                 "autoregressive_decode: invalid stop trailer length %lld",
                 static_cast<long long>(trailerLengthArg));
    declaredTrailerStart = iArgCount - static_cast<int>(trailerLengthArg);
    REQUIRE_TRUE(INT_ARG(declaredTrailerStart) == -1398034256LL, 0,
                 "autoregressive_decode: stop trailer magic mismatch");
  }
  bool hasPlanConfig = hasStopSequenceTrailer
      ? (declaredTrailerStart >= 0 && declaredTrailerStart + 3 < iArgCount
          && INT_ARG(declaredTrailerStart + 2) != 0)
      : (iArgCount > 8);

  std::vector<int> kvInputExtIndicesVec;
  std::vector<int> kvOutputIndicesVec;
  std::vector<int> gdnStateExtIndicesVec;
  std::vector<int> gdnStateOutputIndicesVec;
  std::vector<int> convStateExtIndicesVec;
  std::vector<int> convStateOutputIndicesVec;

  int stopTokenStartIdx = 5;  // default: additional stop IDs start at iArg[5]

  if (hasPlanConfig) {
    // Reconstruct plan pointer from two 32-bit halves (iArgs 5-6)
    LongType planLow = INT_ARG(5);
    LongType planHigh = INT_ARG(6);
    uint64_t planAddr = (static_cast<uint64_t>(static_cast<uint32_t>(planHigh)) << 32)
                      | static_cast<uint64_t>(static_cast<uint32_t>(planLow));
    decodeConfig.planHandle = reinterpret_cast<graph::NativeDynamicShapePlan*>(planAddr);

    // Reconstruct OpaqueContext pointer from two 32-bit halves (iArgs 7-8)
    LongType ctxLow = INT_ARG(7);
    LongType ctxHigh = INT_ARG(8);
    uint64_t ctxAddr = (static_cast<uint64_t>(static_cast<uint32_t>(ctxHigh)) << 32)
                     | static_cast<uint64_t>(static_cast<uint32_t>(ctxLow));
    decodeConfig.extInputContext = reinterpret_cast<void*>(ctxAddr);

    if (iArgCount > 10) {
      decodeConfig.numPlanExternalInputs = INT_ARG(9);
      decodeConfig.numPlanOutputs = INT_ARG(10);
    }
    if (iArgCount > 16) {
      decodeConfig.embeddingsExtIdx = INT_ARG(11);
      decodeConfig.maskExtIdx = INT_ARG(12);
      decodeConfig.causalMaskExtIdx = INT_ARG(13);
      decodeConfig.posIdsExtIdx = INT_ARG(14);
      decodeConfig.inputIdsExtIdx = INT_ARG(15);
      decodeConfig.logitsOutputIdx = INT_ARG(16);
    }

    // optionalMask bit 3 indicates attnMaskReformatExtIdx is present.
    // When present, iArg 17 is attnMaskReformatExtIdx and KV indices start at 18.
    // Otherwise KV indices start at 17 for backward compatibility.
    bool hasAttnMaskReformat = (optionalMask & 8) != 0;
    int kvStart = 17;
    if (hasAttnMaskReformat && iArgCount > 17) {
      decodeConfig.attnMaskReformatExtIdx = INT_ARG(17);
      kvStart = 18;
    }

    // optionalMask bit 4 indicates in-graph KV cache mode (GGUF pattern).
    // Two additional iArgs at kvStart: positionOffsetExtIdx, cachePositionExtIdx.
    // planOwnsKvScatter is set true since the attention op writes KV in-place.
    bool hasInGraphKvCache = (optionalMask & 16) != 0;
    if (hasInGraphKvCache && iArgCount > kvStart + 1) {
      decodeConfig.positionOffsetExtIdx = INT_ARG(kvStart);
      decodeConfig.cachePositionExtIdx = INT_ARG(kvStart + 1);
      decodeConfig.planOwnsKvScatter = true;
      kvStart += 2;
    }

    // KV indices: kvStart..kvStart+2*numKvPairs-1 are kvInputExtIndices
    //             For non-GGUF: kvStart+2*numKvPairs..kvStart+4*numKvPairs-1 are kvOutputIndices
    //             For in-graph KV (GGUF): no kvOutputIndices sent (attention writes KV in-place)
    if (numKvPairs > 0 && iArgCount > kvStart) {
      for (int i = 0; i < 2 * numKvPairs && (kvStart + i) < iArgCount; i++) {
        kvInputExtIndicesVec.push_back(INT_ARG(kvStart + i));
      }
      decodeConfig.kvInputExtIndices = kvInputExtIndicesVec.data();

      if (!hasInGraphKvCache) {
        // Non-GGUF path: kvOutputIndices follow kvInputExtIndices
        int kvOutStart = kvStart + 2 * numKvPairs;
        for (int i = 0; i < 2 * numKvPairs && (kvOutStart + i) < iArgCount; i++) {
          kvOutputIndicesVec.push_back(INT_ARG(kvOutStart + i));
        }
        decodeConfig.kvOutputIndices = kvOutputIndicesVec.data();
      }
    }

    // In-graph KV: only kvInput indices present (2*numKvPairs)
    // Non-GGUF: both kvInput and kvOutput present (4*numKvPairs)
    int nextIdx = kvStart + 2 * numKvPairs + (hasInGraphKvCache ? 0 : 2 * numKvPairs);

    // GDN/conv state indices (optionalMask bit 5).
    // Layout: numGdnStatePairs, numConvStatePairs,
    //         gdnStateExtIndices[numGdnStatePairs],
    //         gdnStateOutputIndices[numGdnStatePairs],
    //         convStateExtIndices[numConvStatePairs],
    //         convStateOutputIndices[numConvStatePairs]
    bool hasRecurrentState = (optionalMask & 32) != 0;
    if (hasRecurrentState && nextIdx + 1 < iArgCount) {
      decodeConfig.numGdnStatePairs = INT_ARG(nextIdx);
      decodeConfig.numConvStatePairs = INT_ARG(nextIdx + 1);
      nextIdx += 2;

      int numGdn = decodeConfig.numGdnStatePairs;
      int numConv = decodeConfig.numConvStatePairs;

      if (numGdn > 0 && nextIdx + 2 * numGdn <= iArgCount) {
        gdnStateExtIndicesVec.resize(numGdn);
        gdnStateOutputIndicesVec.resize(numGdn);
        for (int i = 0; i < numGdn; i++) {
          gdnStateExtIndicesVec[i] = INT_ARG(nextIdx + i);
        }
        nextIdx += numGdn;
        for (int i = 0; i < numGdn; i++) {
          gdnStateOutputIndicesVec[i] = INT_ARG(nextIdx + i);
        }
        nextIdx += numGdn;
        decodeConfig.gdnStateExtIndices = gdnStateExtIndicesVec.data();
        decodeConfig.gdnStateOutputIndices = gdnStateOutputIndicesVec.data();
      }

      if (numConv > 0 && nextIdx + 2 * numConv <= iArgCount) {
        convStateExtIndicesVec.resize(numConv);
        convStateOutputIndicesVec.resize(numConv);
        for (int i = 0; i < numConv; i++) {
          convStateExtIndicesVec[i] = INT_ARG(nextIdx + i);
        }
        nextIdx += numConv;
        for (int i = 0; i < numConv; i++) {
          convStateOutputIndicesVec[i] = INT_ARG(nextIdx + i);
        }
        nextIdx += numConv;
        decodeConfig.convStateExtIndices = convStateExtIndicesVec.data();
        decodeConfig.convStateOutputIndices = convStateOutputIndicesVec.data();
      }
    }
    REQUIRE_TRUE(recurrentCommitFlag == nullptr || decodeConfig.numGdnStatePairs > 0, 0,
                 "autoregressive_decode: the recurrent commit flag requires GDN state pairs");
    decodeConfig.recurrentCommitFlag = recurrentCommitFlag;

    if (hasPleTrailer) {
      REQUIRE_TRUE(parsedPleExtIdx >= 0 && parsedPleExtIdx < decodeConfig.numPlanExternalInputs, 0,
                   "autoregressive_decode: PLE ext input index %d out of range [0, %d)",
                   parsedPleExtIdx, decodeConfig.numPlanExternalInputs);
      decodeConfig.pleNgramExtIdx = parsedPleExtIdx;
      decodeConfig.pleNgramSize = parsedPleNgramSize;
      decodeConfig.pleHeadsPerNgram = parsedPleHeadsPerNgram;
      decodeConfig.pleEosTokenId = parsedPleEosTokenId;
      decodeConfig.pleMultipliers = pleMultipliersVec.data();
      decodeConfig.pleHeadVocabSizes = pleHeadVocabSizesVec.data();
      decodeConfig.pleHeadOffsets = pleHeadOffsetsVec.data();
      decodeConfig.pleInitialHistory = pleInitialHistoryVec.data();
    }

    if (hasMtpQsaTrailer) {
      REQUIRE_TRUE(hasMtpPlan, 0,
                   "autoregressive_decode: MQSA trailer requires bundled MTP plan");
      REQUIRE_TRUE(parsedMtpQsaExtIdx >= 0 && parsedMtpQsaExtIdx < decodeConfig.mtpNumPlanExternalInputs, 0,
                   "autoregressive_decode: mtpQsaKeyCacheExtIdx %d out of range [0, %d)",
                   parsedMtpQsaExtIdx, decodeConfig.mtpNumPlanExternalInputs);
      REQUIRE_TRUE(parsedMtpQsaKRawOutIdx >= 0 && parsedMtpQsaKRawOutIdx < decodeConfig.mtpNumPlanOutputs, 0,
                   "autoregressive_decode: mtpQsaKRawOutputIdx %d out of range [0, %d)",
                   parsedMtpQsaKRawOutIdx, decodeConfig.mtpNumPlanOutputs);
      if (parsedMtpRepairQsaKRawOutIdx >= 0) {
        REQUIRE_TRUE(parsedMtpRepairQsaKRawOutIdx < decodeConfig.mtpRepairNumPlanOutputs, 0,
                     "autoregressive_decode: mtpRepairQsaKRawOutputIdx %d out of range [0, %d)",
                     parsedMtpRepairQsaKRawOutIdx, decodeConfig.mtpRepairNumPlanOutputs);
      }
      if (parsedMtpRepairBatchQsaKRawOutIdx >= 0) {
        REQUIRE_TRUE(parsedMtpRepairBatchQsaKRawOutIdx < decodeConfig.mtpRepairBatchNumPlanOutputs, 0,
                     "autoregressive_decode: mtpRepairBatchQsaKRawOutputIdx %d out of range [0, %d)",
                     parsedMtpRepairBatchQsaKRawOutIdx, decodeConfig.mtpRepairBatchNumPlanOutputs);
      }
      decodeConfig.mtpQsaKeyCacheExtIdx = parsedMtpQsaExtIdx;
      decodeConfig.mtpQsaKRawOutputIdx = parsedMtpQsaKRawOutIdx;
      decodeConfig.mtpRepairQsaKRawOutputIdx = parsedMtpRepairQsaKRawOutIdx;
      decodeConfig.mtpRepairBatchQsaKRawOutputIdx = parsedMtpRepairBatchQsaKRawOutIdx;
    }

    // Exact tuple coverage against the declared ordinary GDN/conv
    // feedback mappings - this runs only AFTER the ordinary arrays are parsed
    // above. Counts must agree for GDN; conv prefix count may be <= numConvStatePairs
    // when causal-masked QSA indexer caches also reside in convStateExtIndices (those
    // do not need prefix rollback and are committed directly from planOutputs).
    if (decodeConfig.mtpPrefixSelectMode != 0) {
      REQUIRE_TRUE(decodeConfig.mtpPrefixGdnLayerCount == decodeConfig.numGdnStatePairs
                       && decodeConfig.mtpPrefixConvLayerCount <= decodeConfig.numConvStatePairs,
                   0, "autoregressive_decode: prefix layer coverage disagrees with "
                      "ordinary recurrent mappings (gdn %d vs %d, conv %d vs %d)",
                   decodeConfig.mtpPrefixGdnLayerCount, decodeConfig.numGdnStatePairs,
                   decodeConfig.mtpPrefixConvLayerCount, decodeConfig.numConvStatePairs);
      for (int i = 0; i < decodeConfig.mtpPrefixGdnLayerCount; ++i) {
        const int extIdx = decodeConfig.mtpPrefixGdnInputIndices[i];
        bool matched = false;
        for (int s = 0; s < decodeConfig.numGdnStatePairs && !matched; ++s) {
          matched = decodeConfig.gdnStateExtIndices != nullptr
              && decodeConfig.gdnStateExtIndices[s] == extIdx;
        }
        REQUIRE_TRUE(matched, 0,
                     "autoregressive_decode: GDN prefix input %d does not match any "
                     "declared GDN state input", extIdx);
        for (int j = 0; j < i; ++j) {
          REQUIRE_TRUE(decodeConfig.mtpPrefixGdnInputIndices[j] != extIdx, 0,
                       "autoregressive_decode: duplicate GDN prefix state tuple");
        }
      }
      for (int i = 0; i < decodeConfig.mtpPrefixConvLayerCount; ++i) {
        const int extIdx = decodeConfig.mtpPrefixConvInputIndices[i];
        bool matched = false;
        for (int s = 0; s < decodeConfig.numConvStatePairs && !matched; ++s) {
          matched = decodeConfig.convStateExtIndices != nullptr
              && decodeConfig.convStateExtIndices[s] == extIdx;
        }
        REQUIRE_TRUE(matched, 0,
                     "autoregressive_decode: conv prefix input %d does not match any "
                     "declared conv state input", extIdx);
        for (int j = 0; j < i; ++j) {
          REQUIRE_TRUE(decodeConfig.mtpPrefixConvInputIndices[j] != extIdx, 0,
                       "autoregressive_decode: duplicate conv prefix state tuple");
        }
      }
    }

    // ADR 0106 Phase 1: window substrate ext input indices (optionalMask bit 6).
    // Layout: windowGridMaskExtIdx (INT), windowPosGridExtIdx (INT)
    // These point into the plan's external input array at the pre-allocated
    // [1,1,W_max,past+W_max] mask and [1,W_max] position grid respectively.
    // When optionalMask bit 6 is NOT set, windowGridMaskExtIdx / windowPosGridExtIdx
    // are -1 and the W=1 path runs unchanged.
    bool hasWindowSubstrate = (optionalMask & 64) != 0;
    if (hasWindowSubstrate && nextIdx + 1 < iArgCount) {
      int windowGridMaskExtIdx = INT_ARG(nextIdx);
      int windowPosGridExtIdx = INT_ARG(nextIdx + 1);
      nextIdx += 2;

      // Wire the pre-allocated window tensors from the ext input context.
      // The Java caller pre-allocates these at [1,1,W_max,past+W_max] and [1,W_max]
      // and registers them in the ext input context before calling the op.
      auto* extCtx = reinterpret_cast<graph::Context*>(decodeConfig.extInputContext);
      int numExtInputs = decodeConfig.numPlanExternalInputs;
      if (extCtx != nullptr) {
        if (windowGridMaskExtIdx >= 0 && windowGridMaskExtIdx < numExtInputs) {
          decodeConfig.windowGridMask = extCtx->array(windowGridMaskExtIdx);
        }
        if (windowPosGridExtIdx >= 0 && windowPosGridExtIdx < numExtInputs) {
          decodeConfig.windowPositionGrid = extCtx->array(windowPosGridExtIdx);
        }
      }
    }

    // GGUF in-graph KV decode reuses the model's fixed W-wide causal-mask input as
    // the speculative window grid. Position IDs are derived internally from the
    // scalar position_offset, so no separate position grid is required.
    if (decodeConfig.planOwnsKvScatter && decodeConfig.windowMax > 1
        && decodeConfig.windowGridMask == nullptr) {
      auto* extCtx = reinterpret_cast<graph::Context*>(decodeConfig.extInputContext);
      if (extCtx != nullptr && decodeConfig.causalMaskExtIdx >= 0
          && decodeConfig.causalMaskExtIdx < decodeConfig.numPlanExternalInputs) {
        decodeConfig.windowGridMask = extCtx->array(decodeConfig.causalMaskExtIdx);
      }
    }

    stopTokenStartIdx = nextIdx;

    // Plan external inputs are read from the extInputContext (OpaqueContext).
    // Plan outputs are allocated locally in the decode helper.
    decodeConfig.planExternalInputs = nullptr;
    decodeConfig.planOutputs = nullptr;
  }

  std::vector<std::vector<int>> stopTokenSequences;
  std::vector<int> stopTokenHistory;
  int scalarStopEnd = iArgCount;
  if (hasStopSequenceTrailer) {
    constexpr LongType kStopMagic = -1398034256LL;
    int trailerStart = declaredTrailerStart;
    REQUIRE_TRUE(trailerStart >= 0 && trailerStart + 3 < iArgCount, 0,
                 "autoregressive_decode: malformed stop-sequence trailer");
    scalarStopEnd = trailerStart;
    REQUIRE_TRUE(INT_ARG(trailerStart + 1) == 1, 0,
                 "autoregressive_decode: unsupported stop-sequence trailer version %lld",
                 static_cast<long long>(INT_ARG(trailerStart + 1)));
    LongType planLayoutFlag = INT_ARG(trailerStart + 2);
    REQUIRE_TRUE(planLayoutFlag == 0 || planLayoutFlag == 1, 0,
                 "autoregressive_decode: invalid stop-sequence plan-layout flag");
    LongType countArg = INT_ARG(trailerStart + 3);
    REQUIRE_TRUE(countArg >= 0 && countArg <= std::numeric_limits<int>::max(), 0,
                 "autoregressive_decode: invalid stop sequence count");
    int count = static_cast<int>(countArg);
    int cursor = trailerStart + 4;
    for (int sequenceIndex = 0; sequenceIndex < count; sequenceIndex++) {
      REQUIRE_TRUE(cursor < iArgCount, 0,
                   "autoregressive_decode: truncated stop sequence length");
      LongType lengthArg = INT_ARG(cursor++);
      REQUIRE_TRUE(lengthArg > 0 && lengthArg <= std::numeric_limits<int>::max(), 0,
                   "autoregressive_decode: invalid stop sequence length");
      int length = static_cast<int>(lengthArg);
      REQUIRE_TRUE(cursor <= iArgCount - 1 && length <= (iArgCount - 1) - cursor, 0,
                   "autoregressive_decode: truncated stop sequence");
      std::vector<int> sequence;
      sequence.reserve(length);
      for (int j = 0; j < length; j++) {
        LongType token = INT_ARG(cursor++);
        REQUIRE_TRUE(token >= 0 && token <= std::numeric_limits<int>::max(), 0,
                     "autoregressive_decode: invalid stop sequence token %lld",
                     static_cast<long long>(token));
        sequence.push_back(static_cast<int>(token));
      }
      stopTokenSequences.push_back(std::move(sequence));
    }
    REQUIRE_TRUE(cursor < iArgCount, 0,
                 "autoregressive_decode: missing stop-sequence history length");
    LongType historyLengthArg = INT_ARG(cursor++);
    REQUIRE_TRUE(historyLengthArg >= 0 && historyLengthArg <= std::numeric_limits<int>::max(), 0,
                 "autoregressive_decode: invalid stop-sequence history length");
    int historyLength = static_cast<int>(historyLengthArg);
    REQUIRE_TRUE(cursor <= iArgCount - 1 && historyLength == (iArgCount - 1) - cursor, 0,
                 "autoregressive_decode: truncated or trailing stop history");
    for (int i = 0; i < historyLength; i++) {
      LongType token = INT_ARG(cursor++);
      REQUIRE_TRUE(token >= 0 && token <= std::numeric_limits<int>::max(), 0,
                   "autoregressive_decode: invalid stop history token %lld",
                   static_cast<long long>(token));
      stopTokenHistory.push_back(static_cast<int>(token));
    }
    cursor++;  // consume the validated final trailer-length word
    REQUIRE_TRUE(cursor == iArgCount, 0, "autoregressive_decode: malformed stop trailer");
  }

  // Collect legacy additional scalar stop token IDs before the optional trailer.
  for (int i = stopTokenStartIdx; i < scalarStopEnd; i++) {
    stopTokenIds.push_back(INT_ARG(i));
  }

  if (hasDraftPlan) {
    // The prefix-select trailer, when present, follows the DRFT trailer.
    if (block.getTArguments()->size() > draftTrailerEnd) {
      REQUIRE_TRUE(T_ARG(draftTrailerEnd) == PREFIX_SELECT_TRAILER_MARKER, 0,
                   "autoregressive_decode: unexpected tArgs after the draft-model DRFT trailer");
      parsePrefixSelectTrailer(draftTrailerEnd);
    }
  } else if (hasDflash2Plan) {
    // The prefix-select trailer, when present, follows the DFL2 trailer.
    if (block.getTArguments()->size() > dflash2TrailerEnd) {
      REQUIRE_TRUE(T_ARG(dflash2TrailerEnd) == PREFIX_SELECT_TRAILER_MARKER, 0,
                   "autoregressive_decode: unexpected tArgs after the DFlash2 DFL2 trailer");
      parsePrefixSelectTrailer(dflash2TrailerEnd);
    }
  } else if (!hasMtpPlan && block.getTArguments()->size() > 45) {
    REQUIRE_TRUE(T_ARG(45) == PREFIX_SELECT_TRAILER_MARKER, 0,
                 "autoregressive_decode: MTP repair metadata requires MTP");
    parsePrefixSelectTrailer(45);
  }
  helpers::AutoregressiveDecodeConfig* configPtr = hasPlanConfig ? &decodeConfig : nullptr;

  helpers::autoregressiveDecode(
      prefillEmbeddings, embeddingTable, inputIds, attentionMask, positionIds,
      staticKvBuffers.empty() ? nullptr : staticKvBuffers.data(), numKvPairs,
      generatedTokenIds, tokenCount, timingInfo,
      maxNewTokens, prefillSeqLen, stopTokenIds, stopTokenSequences, stopTokenHistory,
      temperature, topK, topP, repPenalty,
      block.launchContext(), configPtr);

  return sd::Status::OK;
}

DECLARE_TYPES(autoregressive_decode) {
  getOpDescriptor()->addTraits(OP_TRAIT_DATA_DEPENDENT);
  getOpDescriptor()->addTraits(OP_TRAIT_FULLY_WRITING | (OP_TRAIT_DATA_DEPENDENT));
  // Host-orchestrated decode loop: a variable number of backend-owned plan
  // replays interleaved with per-step host branching (sampled-token readback,
  // stop-sequence matching) - not a bounded tensor-math kernel. On SD_VULKAN
  // builds this trait makes VulkanEagerExecutor run this op's own
  // validateAndExecute() (which calls the shared helpers::autoregressiveDecode(),
  // compiled into libnd4jvulkan - see MainBuildFlow.cmake's SD_VULKAN
  // _vulkan_host_generation_helpers allowlist) instead of a KernelSpec-lowered
  // SPIR-V program.
  getOpDescriptor()->addTraits(OP_TRAIT_NATIVE_HOST_LOOP);
  // The output shapes come from iArg 0 alone (see the shape function below): no
  // input value is read for shape, so a shape query must not copy inputs to host.
  getOpDescriptor()->setShapeValueInputs({});
  // Allow INT8 for V2 quantized KV buffers (ADR 0107), INT32 for recurrent
  // commit flags / integer position inputs, and INT64 for token IDs.
  // ALL_FLOATS covers the embedding table, attention mask, and KV scale buffers.
  getOpDescriptor()->setAllowedInputTypes({ALL_FLOATS, INT64, INT32, INT8});
  getOpDescriptor()->setAllowedOutputTypes(0, {INT64});
  getOpDescriptor()->setAllowedOutputTypes(1, {INT64});
  getOpDescriptor()->setAllowedOutputTypes(2, {FLOAT32});
}

DECLARE_SHAPE_FN(autoregressive_decode) {
  int maxNewTokens = INT_ARG(0);

  // Output 0: generatedTokenIds [maxNewTokens] INT64
  auto tokenIdsShape = ConstantShapeHelper::getInstance().vectorShapeInfo(
      static_cast<LongType>(maxNewTokens), INT64);

  // Output 1: tokenCount [1] INT64 scalar
  auto tokenCountShape = ConstantShapeHelper::getInstance().vectorShapeInfo(1, INT64);

  // Output 2: timingInfo [16] FLOAT32
  // [0]=totalMs [1]=avgDecodeMs [2]=tokPerSec [3]=p50Ms [4]=p99Ms (every step, warmup included)
  // [5]=settled-window tokPerSec [6]=settled-window avgMs, or -1 when explicit native
  //     repetition termination fired. The settled window is the steps after the last one
  //     whose plan forwards compiled, captured, warmed up or failed a segment
  //     (decode::SettledSteps); it is empty, not replaced, when no step settled.
  // [7]=speculativeProposed [8]=speculativeAccepted [9]=speculativeSteps
  // [10]=first settled step (-1 none) [11]=settled steps [12]=unsettled steps
  // [13]=unsettled total ms [14]=max unsettled step ms [15]=settled total ms
  auto timingShape = ConstantShapeHelper::getInstance().vectorShapeInfo(16, FLOAT32);

  return SHAPELIST(tokenIdsShape, tokenCountShape, timingShape);
}

}  // namespace ops
}  // namespace sd

#endif
