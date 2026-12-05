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

#include <array/ArrayOptions.h>
#include <array/DataTypeUtils.h>
#include <graph/kernelspec/MatmulContract.h>
#include <graph/kernelspec/MetaOpTable.h>
#include <graph/kernelspec/NativeFloatStorage.h>
#include <graph/kernelspec/TokenFilterContract.h>
#include <graph/kernelspec/TokenSamplerContract.h>
#include <helpers/shape.h>
#include <ops/declarable/helpers/speculative_decoding.h>
#include <ops/declarable/helpers/token_sample.h>
#include <ops/declarable/helpers/token_sample_semantics.h>

#include <limits>
#include <type_traits>

namespace sd {
namespace kernelspec {

namespace {

// tokenSampleRowsAndVocab's own rank rule (ops/declarable/helpers/token_sample.h
// and the CUDA/CPU launchers): rank 1 is one row (no leading batch axis), rank 2
// is [rows, V], rank 3 is [rows, seqLen, V] and the sampled position is always
// the LAST sequence position (seqLen itself never changes this contract's
// per-row algorithm, only the row base offset a lane's own addressing applies).
bool decodeLogitsGeometry(const TokenSamplerOperandShape& logits, int64_t& rows, int64_t& seqLen,
                          int64_t& vocabSize, std::string& reason) {
  if (logits.rank == 1) {
    rows = 1;
    seqLen = 1;
    vocabSize = logits.dimAt(0);
  } else if (logits.rank == 2) {
    rows = logits.dimAt(0);
    seqLen = 1;
    vocabSize = logits.dimAt(1);
  } else if (logits.rank == 3) {
    rows = logits.dimAt(0);
    seqLen = logits.dimAt(1);
    vocabSize = logits.dimAt(2);
  } else {
    reason = "token_sample logits must be rank 1, 2 or 3";
    return false;
  }
  if (vocabSize <= 0) {
    reason = "token_sample logits has no vocabulary columns";
    return false;
  }
  return true;
}

// resolveTokenSampleMask's own format rules (token_sample.h), reapplied here
// against shape-only data: this contract validates dtype/rank/word-count/
// row-count and leaves strides to the lane's own tensor representation (see
// TokenSamplerContract.h's hasMask field doc).
bool decodeMaskFormat(const TokenSamplerOperandShape& mask, int64_t rows, int64_t vocabSize, std::string& reason) {
  if (mask.dtype != DataType::INT32) {
    reason = "token mask must be INT32 (packed allow-bits, 32 columns per word)";
    return false;
  }
  const LongType words = ops::helpers::tokenSampleMaskWords(vocabSize);
  if (mask.rank == 1) {
    if (mask.dimAt(0) != words) {
      reason = "token mask [W] must hold exactly ceil(vocabSize / 32) words";
      return false;
    }
    return true;
  }
  if (mask.rank == 2) {
    if (mask.dimAt(1) != words) {
      reason = "token mask [rows, W] must hold exactly ceil(vocabSize / 32) words per row";
      return false;
    }
    if (mask.dimAt(0) != rows && mask.dimAt(0) != 1) {
      reason = "token mask [rows, W] must have 1 row or one row per logits row";
      return false;
    }
    return true;
  }
  reason = "token mask must be rank 1 [W] or rank 2 [rows, W]";
  return false;
}

}  // namespace

TokenSamplerContract describeTokenSamplerParameters(TokenSamplerExpansion expansion, int numTArgs,
                                                     const double* tArgs, int numIArgs, const LongType* iArgs) {
  TokenSamplerContract c;
  auto reject = [&](std::string why) {
    c.reason = std::move(why);
    return c;
  };
  if (expansion != TokenSamplerExpansion::TOKEN_SAMPLE &&
      expansion != TokenSamplerExpansion::TOKEN_SAMPLE_PROBABILITIES &&
      expansion != TokenSamplerExpansion::PROBABILITY_ROW_SAMPLE &&
      expansion != TokenSamplerExpansion::SPECULATIVE_VERIFY)
    return reject("row names no token-sampler program");
  // The stored-rows readers (ADR-0188 decision 3): their uniforms come from the
  // ROOT_SEED IArg (a resolved positive step root the caller states per call),
  // never from a RandomGenerator lease; no temperature/topK/topP, no mask, no
  // policy tail, no mode. PROBABILITY_ROW_SAMPLE IArgs: [rootSeed, firstRow].
  // SPECULATIVE_VERIFY IArgs: [rootSeed, rowBase] (rowBase default
  // kSpeculativeVerifyRowBase = 1; row 0 is the scalar sampler's own).
  if (expansion == TokenSamplerExpansion::PROBABILITY_ROW_SAMPLE ||
      expansion == TokenSamplerExpansion::SPECULATIVE_VERIFY) {
    if (numIArgs < (expansion == TokenSamplerExpansion::SPECULATIVE_VERIFY ? 1 : 2))
      return reject(expansion == TokenSamplerExpansion::PROBABILITY_ROW_SAMPLE
                        ? "probability_row_sample needs [rootSeed, firstRow] as Int args"
                        : "speculative_verify needs [rootSeed, rowBase] as Int args");
    c.storedRows = true;
    c.rootSeedIArg = 0;
    c.rootSeed = iArgs[0];
    if (c.rootSeed <= 0) return reject("the ROOT_SEED IArg must be a positive resolved step root");
    // The ROOT_SEED IArg IS the row's per-call seed: describeRuntimeState (RowDispatchSelect.cpp) wires it as the
    // live STEP_SEED operand, whose bytes runtimeStateBytes reads at seedIArg (runtimeStateIArgOrdinal) and whose
    // class compilationIArgRule projects, so a new step root rebinds the operand and reuses the compiled program.
    // A validated positive root is the FIXED source.
    c.seedSource = TokenSamplerSeedSource::FIXED;
    c.fixedRootSeed = c.rootSeed;
    c.seedIArg = c.rootSeedIArg;
    if (expansion == TokenSamplerExpansion::PROBABILITY_ROW_SAMPLE) {
      c.rowBaseIArg = 1;
      c.rowBase = iArgs[1];
      if (c.rowBase < 0) return reject("the FIRST_ROW IArg must be non-negative");
    } else {
      c.rowBaseIArg = numIArgs > 1 ? 1 : -1;
      c.rowBase = numIArgs > 1 ? iArgs[1] : ops::helpers::kSpeculativeVerifyRowBase;
      if (c.rowBase < 1) return reject("the ROW_BASE IArg must be >= 1 (row 0 is the scalar sampler's own)");
    }
    return c;
  }
  // The distribution row (token_sample_probabilities, ADR-0188) shares token_sample's
  // parameter layout minus the seed: its IArgs are [topK, tail...] with the decode-policy
  // tail at base 1 (there is no draw, so no seed and no generator read), and its mode /
  // invTemperature / topK / topP / suppression decode identically.
  const bool distribution = expansion == TokenSamplerExpansion::TOKEN_SAMPLE_PROBABILITIES;
  const size_t baseIArgs = distribution ? 1 : 2;
  if (numTArgs < 0 || numIArgs < 0 || (numTArgs > 0 && !tArgs) || (numIArgs > 0 && !iArgs))
    return reject("token_sample argument storage is unresolved");
  // generic/nn/token_sample.cpp explicitly permits omitted arguments.
  const double temperature = numTArgs > 0 ? tArgs[0] : 0.0;
  const double topP = numTArgs > 1 ? tArgs[1] : 0.0;
  // Match the generic op's INT_ARG -> int conversion before mode selection.
  const int32_t topK = numIArgs > 0 ? static_cast<int32_t>(iArgs[0]) : 0;
  const LongType seed = (!distribution && numIArgs > 1) ? iArgs[1] : 0;
  c.seedIArg = (!distribution && numIArgs > 1) ? 1 : -1;

  // tokenSampleLauncher's own greedy predicate.
  c.mode = (temperature <= 0.0 && topK <= 0 && topP <= 0.0) ? TokenSamplerMode::GREEDY : TokenSamplerMode::SAMPLE;
  c.invTemperature = ops::helpers::tokenSampleInverseTemperature(temperature);
  c.topK = topK;
  c.topP = static_cast<float>(topP);

  if (seed > 0) {
    c.seedSource = TokenSamplerSeedSource::FIXED;
    c.fixedRootSeed = seed;  // resolveTokenSampleSeed's seed > 0 branch: used as-is.
  } else {
    c.seedSource = TokenSamplerSeedSource::CONTEXT_ROOT;
    c.fixedRootSeed = 0;
  }

  // Decode-policy tail (parseTokenSamplePolicyTail at the row's own baseIArgs:
  // 2 = topK, seed for token_sample; 1 = topK for the distribution row). A
  // malformed tail is a genuine structural error; an absent one is not
  // suppression at all.
  std::vector<LongType> iArgsVec;
  if (numIArgs > 0) iArgsVec.assign(iArgs, iArgs + numIArgs);
  ops::helpers::TokenSamplePolicyTail tail;
  const char* tailError = nullptr;
  if (!ops::helpers::parseTokenSamplePolicyTail(iArgsVec, baseIArgs, tail, &tailError)) {
    return reject(tailError != nullptr ? tailError : "the row's decode-policy tail is malformed");
  }
  if (tail.present) {
    c.minNewTokens = tail.minNewTokens;
    // The tail's generatedOffset word, through the one layout parseTokenSamplePolicyTail decodes with
    // ([minNewTokens, generatedOffset, stopCount, ids...]).
    c.generatedOffsetIArg =
        static_cast<int32_t>(baseIArgs + ops::helpers::TokenSamplePolicyTailLayout::kGeneratedOffset);
    if (tail.minNewTokens > 0)
      c.policyStopIds.assign(tail.stopTokenIds.begin(), tail.stopTokenIds.end());
    if (tail.suppresses()) c.suppressedIds = c.policyStopIds;
  }

  return c;
}

TokenSamplerContract describeTokenSamplerContractFromShapes(TokenSamplerExpansion expansion,
                                                              const TokenSamplerOperandShape* inputs, int numInputs,
                                                              int numTArgs, const double* tArgs, int numIArgs,
                                                              const LongType* iArgs) {
  auto c = describeTokenSamplerParameters(expansion, numTArgs, tArgs, numIArgs, iArgs);
  if (!c.ok()) return c;
  auto reject = [&](std::string why) { c.reason = std::move(why); return c; };
  if (c.storedRows) {
    // The stored-rows readers (ADR-0188 decision 3): the draw is over caller
    // probability rows, so the geometry is the rows' own, and the uniforms come
    // from the ROOT_SEED IArg (never a generator lease). storedRows, rootSeedIArg, seedIArg and rowBaseIArg are
    // describeTokenSamplerParameters' own (rowBaseIArg is -1 for the one-IArg speculative_verify form).
    if (inputs == nullptr || inputs[0].rank < 0) return reject("the stored probability rows' shape is unresolved");
    if (!isNativeFloatStorage(inputs[0].dtype))
      return reject("the stored probability rows must use native floating storage");
    c.logitsIdx = 0;  // the probability rows ride input 0 (the draw/verify rows).
    c.storageType = inputs[0].dtype;
    c.accType = floatAccumulatorOf(c.storageType, FloatAccumulatorPolicy::DOUBLE_OR_FLOAT32);
    if (expansion == TokenSamplerExpansion::PROBABILITY_ROW_SAMPLE) {
      // [rows, vocab] (or any rank whose product is rows * vocab): the row
      // count of the draw is the weights' total element count over vocab.
      LongType elements = 1;
      for (int d = 0; d < inputs[0].rank; d++) elements *= inputs[0].dimAt(d);
      c.vocabSize = inputs[0].rank > 0 ? inputs[0].dimAt(inputs[0].rank - 1) : 1;
      if (c.vocabSize <= 0 || elements % c.vocabSize != 0)
        return reject("the stored probability rows must hold a whole number of rows of a positive vocab");
      c.rows = elements / c.vocabSize;
      c.seqLen = 1;
      c.outSlot = 0;
      return c;
    }
    // SPECULATIVE_VERIFY: [0] targetProbs [1, K+1, V], [1] draftProbs when hasDraftProbs,
    // then draftTokenIds [K] of an admitted integer type (speculativeDraftIdsTypeAdmitted). The stochastic form is the three-input one; the
    // deterministic point-mass form (the n-gram proposer) is the two-input one.
    if (inputs[0].rank != 3 || inputs[0].dimAt(0) != 1 || inputs[0].dimAt(1) < 1)
      return reject("speculative_verify targetProbs must be [1, K+1, vocab]");
    c.hasDraftProbs = numInputs >= 3;
    c.rows = 1;
    c.seqLen = 1;
    c.vocabSize = inputs[0].dimAt(2);
    const LongType specLen = inputs[0].dimAt(1) - 1;
    if (c.hasDraftProbs) {
      if (numInputs < 3 || inputs[1].rank != 3 || inputs[1].dimAt(0) != 1 ||
          inputs[1].dimAt(1) != specLen || inputs[1].dimAt(2) != c.vocabSize ||
          inputs[1].dtype != inputs[0].dtype)
        return reject("speculative_verify draftProbs must be [1, K, vocab] of targetProbs' dtype");
      c.draftProbsIdx = 1;
      c.draftTokenIdsIdx = 2;
    } else {
      if (numInputs < 2) return reject("speculative_verify takes the draft ids after the target rows");
      c.draftTokenIdsIdx = 1;
    }
    // The op's own rule (speculative_decoding.h): the ids hold exactly K elements, any rank, read flat in
    // C order. The emission takes K from targetProbs, never from the ids' leading extent.
    const TokenSamplerOperandShape& ids = inputs[c.draftTokenIdsIdx];
    if (ids.rank < 0 || ids.rank > SD_MAX_RANK) return reject("speculative_verify draftTokenIds shape is unresolved");
    LongType idCount = 1;
    for (int d = 0; d < ids.rank; d++) idCount *= ids.dimAt(d);
    if (idCount != specLen) return reject("speculative_verify draftTokenIds must hold K ids (any rank, K elements)");
    if (!ops::helpers::speculativeDraftIdsTypeAdmitted(inputs[c.draftTokenIdsIdx].dtype))
      return reject("speculative_verify draftTokenIds must be an integer type (INT8..INT64, UINT8..UINT64)");
    c.outSlot = 0;
    return c;
  }
  if (numInputs != 1 && numInputs != 2) return reject("token_sample takes one logits input and one optional mask");
  if (inputs == nullptr || inputs[0].rank < 0) return reject("token_sample logits shape is unresolved");
  if (!decodeLogitsGeometry(inputs[0], c.rows, c.seqLen, c.vocabSize, c.reason)) return c;
  c.logitsIdx = 0;
  c.storageType = inputs[0].dtype;
  if (!isNativeFloatStorage(c.storageType)) return reject("token_sample logits must use native floating storage");
  c.accType = floatAccumulatorOf(c.storageType, FloatAccumulatorPolicy::DOUBLE_OR_FLOAT32);
  c.hasMask = numInputs == 2;
  if (c.hasMask) {
    if (inputs[1].rank < 0) return reject("token_sample mask shape is unresolved");
    if (!decodeMaskFormat(inputs[1], c.rows, c.vocabSize, c.reason)) return c;
    c.maskIdx = 1;
  }

  return c;
}

TokenFilterContract describeTokenFilterParameters(TokenSamplerExpansion expansion, int numTArgs, const double* tArgs,
                                                  int numIArgs, const LongType* iArgs) {
  TokenFilterContract c;
  c.kind = expansion;
  auto reject = [&](std::string why) {
    c.reason = std::move(why);
    return c;
  };
  if (!isTokenFilterExpansion(expansion)) return reject("row names no token-filter program");
  if (numTArgs < 0 || numIArgs < 0 || (numTArgs > 0 && !tArgs) || (numIArgs > 0 && !iArgs))
    return reject("token filter argument storage is unresolved");
  // generic/nn/sampling_penalties.cpp's own defaults and activity gates, decided
  // in double and kept at full double precision here -- the contract fields are
  // double (TokenFilterContract.h) and narrow to the invocation's AccT (accType:
  // DOUBLE for DOUBLE storage, else FLOAT32) only where the token program
  // materializes them (TokenStageHooks.h's acc.fill), matching native's
  // SamplerAcc<T>/AccType<T>.
  auto tArg = [&](int i, double fallback) { return numTArgs > i ? tArgs[i] : fallback; };
  size_t baseIArgs = 0;
  if (expansion == TokenSamplerExpansion::PENALTIES) {
    const double rep = tArg(0, 1.0), freq = tArg(1, 0.0), pres = tArg(2, 0.0), minP = tArg(3, 0.0);
    c.penaltiesActive = rep != 1.0 || freq != 0.0 || pres != 0.0;
    c.repetitionPenalty = rep;
    c.frequencyPenalty = freq;
    c.presencePenalty = pres;
    c.minPActive = minP > 0.0;
    c.logMinP = c.minPActive ? ops::helpers::tokenSampleMinPLogThreshold<double>(minP) : 0.0;
  } else if (expansion == TokenSamplerExpansion::TYPICAL_P) {
    const double typicalP = tArg(0, 1.0);
    c.typicalPActive = typicalP > 0.0 && typicalP < 1.0;
    c.typicalP = typicalP;
  } else {
    const double probability = tArg(0, 0.0), threshold = tArg(1, 0.1);
    const LongType seed = numIArgs > 0 ? iArgs[0] : 0;
    c.seedIArg = numIArgs > 0 ? 0 : -1;
    c.xtcActive = probability > 0.0;
    c.xtcProbability = probability;
    c.xtcThreshold = threshold;
    // An inactive filter never draws, so only an active unseeded one consumes
    // the context generator (ADR 0126).
    if (c.xtcActive && seed <= 0) {
      c.seedSource = TokenSamplerSeedSource::CONTEXT_ROOT;
      c.fixedRootSeed = 0;
    } else {
      c.seedSource = TokenSamplerSeedSource::FIXED;
      c.fixedRootSeed = seed > 0 ? seed : 0;
    }
    baseIArgs = 1;
  }

  std::vector<LongType> iArgsVec;
  if (numIArgs > 0) iArgsVec.assign(iArgs, iArgs + numIArgs);
  ops::helpers::TokenSamplePolicyTail tail;
  const char* tailError = nullptr;
  if (!ops::helpers::parseTokenSamplePolicyTail(iArgsVec, baseIArgs, tail, &tailError)) {
    return reject(tailError != nullptr ? tailError : "token filter decode-policy tail is malformed");
  }
  if (tail.present) {
    c.minNewTokens = tail.minNewTokens;
    c.generatedOffsetIArg = static_cast<int>(baseIArgs + ops::helpers::TokenSamplePolicyTailLayout::kGeneratedOffset);
    if (tail.minNewTokens > 0)
      c.policyStopIds.assign(tail.stopTokenIds.begin(), tail.stopTokenIds.end());
    if (tail.suppresses()) c.suppressedIds = c.policyStopIds;
  }
  return c;
}

TokenFilterContract describeTokenFilterContractFromShapes(TokenSamplerExpansion expansion,
                                                          const TokenSamplerOperandShape* inputs, int numInputs,
                                                          int numTArgs, const double* tArgs, int numIArgs,
                                                          const LongType* iArgs) {
  auto c = describeTokenFilterParameters(expansion, numTArgs, tArgs, numIArgs, iArgs);
  if (!c.ok()) return c;
  auto reject = [&](std::string why) { c.reason = std::move(why); return c; };
  const bool penalties = expansion == TokenSamplerExpansion::PENALTIES;
  const int required = penalties ? 2 : 1;
  if (numInputs != required && numInputs != required + 1)
    return reject(penalties ? "sampling_penalties takes logits, ids and one optional mask"
                            : "token filter takes one logits input and one optional mask");
  if (inputs == nullptr || inputs[0].rank < 0) return reject("token filter logits shape is unresolved");
  if (!decodeLogitsGeometry(inputs[0], c.rows, c.seqLen, c.vocabSize, c.reason)) return c;
  c.logitsIdx = 0;
  c.storageType = inputs[0].dtype;
  if (!isNativeFloatStorage(c.storageType)) return reject("token filter logits must use native floating storage");
  c.accType = floatAccumulatorOf(c.storageType, FloatAccumulatorPolicy::DOUBLE_OR_FLOAT32);

  if (penalties) {
    // sampling_penalties's own ids rules: scalar, [L], or [1 | rows, L].
    const TokenSamplerOperandShape& ids = inputs[1];
    if (ids.rank < 0) return reject("sampling_penalties ids shape is unresolved");
    if (ids.dtype != DataType::INT32 && ids.dtype != DataType::INT64)
      return reject("sampling_penalties ids must be INT32 or INT64");
    c.historyType = ids.dtype;
    if (ids.rank == 0) {
      c.historyRows = 1;
      c.historyLength = 1;
    } else if (ids.rank == 1) {
      c.historyRows = 1;
      c.historyLength = ids.dimAt(0);
    } else if (ids.rank == 2) {
      if (ids.dimAt(0) != 1 && ids.dimAt(0) != c.rows)
        return reject("sampling_penalties rank-2 ids must have 1 row or one row per logits row");
      c.historyRows = ids.dimAt(0);
      c.historyLength = ids.dimAt(1);
    } else {
      return reject("sampling_penalties ids must be scalar, rank 1 or rank 2");
    }
    c.historyIdx = 1;
    c.hasHistory = c.penaltiesActive;
  }

  c.hasMask = numInputs == required + 1;
  if (c.hasMask) {
    if (inputs[required].rank < 0) return reject("token filter mask shape is unresolved");
    if (!decodeMaskFormat(inputs[required], c.rows, c.vocabSize, c.reason)) return c;
    c.maskIdx = required;
  }
  return c;
}

namespace {

// Shared by describeTokenSamplerContract / describeTokenFilterContract:
// builds the operand shapes from the descriptor, delegates every
// geometry/arg decision to the contract's FromShapes function, and then adds
// what that function cannot know -- the KernelSpec row and the dispatch-local
// sources of the returned *Idx operand positions (input i is source i, output
// k is source numInputs + k). Mirrors RecurrentScanContract.cpp's
// describeImpl exactly.
template <typename Contract, typename FromShapes>
Contract describeImpl(const SlotDescriptor& slot, const char* label, FromShapes&& fromShapes) {
  auto reject = [&](const char* why) {
    Contract c;
    c.reason = std::string(label) + why;
    return c;
  };

  const int n = static_cast<int>(slot.inputs.size());

  const KernelSpec* row = slotRow(slot);
  if (!row) return reject(": no op-table row for this slot");
  if (slot.outputs.empty()) return reject(" writes one output");

  constexpr int kMaxOperands = 3;
  if (n > kMaxOperands) return reject(" has more operands than this contract supports");
  TokenSamplerOperandShape shapes[kMaxOperands];
  for (int i = 0; i < n; ++i) {
    const SlotOperand& operand = slot.inputs[static_cast<size_t>(i)];
    shapes[i].rank = static_cast<int>(operand.shape.size());
    shapes[i].dtype = operandLiveType(operand);
    for (int d = 0; d < shapes[i].rank && d < SD_MAX_RANK; ++d) shapes[i].dims[d] = operand.shape[static_cast<size_t>(d)];
  }

  Contract c = fromShapes(row->tokenSamplerExpansion, shapes, n, static_cast<int>(slot.tArgs.size()),
                          slot.tArgs.empty() ? nullptr : slot.tArgs.data(), static_cast<int>(slot.iArgs.size()),
                          slot.iArgs.empty() ? nullptr : slot.iArgs.data());
  c.row = row;
  if (!c.reason.empty()) return c;

  c.outSlot = n;

  auto translate = [](int idx) { return idx >= 0 ? idx : -1; };
  c.logitsSrc = translate(c.logitsIdx);
  c.maskSrc = c.hasMask ? translate(c.maskIdx) : -1;
  if constexpr (std::is_same_v<Contract, TokenFilterContract>) c.historySrc = translate(c.historyIdx);

  return c;
}

}  // namespace

TokenSamplerContract describeTokenSamplerContract(const SlotDescriptor& slot) {
  return describeImpl<TokenSamplerContract>(slot, "token_sample", describeTokenSamplerContractFromShapes);
}

TokenFilterContract describeTokenFilterContract(const SlotDescriptor& slot) {
  return describeImpl<TokenFilterContract>(slot, "token filter", describeTokenFilterContractFromShapes);
}

}  // namespace kernelspec
}  // namespace sd
