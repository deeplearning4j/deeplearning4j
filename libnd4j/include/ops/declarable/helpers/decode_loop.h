/*
 * This program and the accompanying materials are made available under the
 * terms of the Apache License, Version 2.0 which is available at
 * https://www.apache.org/licenses/LICENSE-2.0.
 * See the NOTICE file distributed with this work for additional information
 * regarding copyright ownership.
 * SPDX-License-Identifier: Apache-2.0
 */
#ifndef LIBND4J_HELPERS_DECODE_LOOP_H
#define LIBND4J_HELPERS_DECODE_LOOP_H

#include <ops/declarable/DeclarableOp.h>
#include <ops/declarable/helpers/autoregressive_decode.h>
#include <ops/declarable/helpers/token_sample_semantics.h>
#include <graph/DspDiagnostics.h>

#include <algorithm>
#include <chrono>
#include <string>
#include <vector>

namespace sd {
namespace ops {
namespace helpers {
namespace decode {

using Clock = std::chrono::high_resolution_clock;

struct Step {
  int index;
  int tokensBefore;
  Clock::time_point started;
};

/** The host loop, shared by CPU/Vulkan and CUDA. A backend step executes the
 *  target/predictor and returns false only after a terminal committed step.
 *  No tensor access, device dispatch, allocation or synchronization lives here.
 *  In particular, the step index is NOT the emitted-token count: speculative
 *  commits may emit several tokens, but scalar RNG/history advance per step.
 */
inline int effectiveStopTokens(const AutoregressiveDecodeConfig* config, int maxNewTokens) {
  return (config != nullptr && config->softStopTokens > 0 && config->softStopTokens < maxNewTokens)
      ? config->softStopTokens : maxNewTokens;
}

template <typename BackendStep, typename AfterStep>
inline void runDecodeLoop(AutoregressiveDecodeConfig* config, int maxNewTokens,
                          int& tokensGenerated, BackendStep&& backendStep, AfterStep&& afterStep) {
  const int stopTokens = effectiveStopTokens(config, maxNewTokens);
  for (int step = 0; step < maxNewTokens; ++step) {
    // Poll only at a complete commit boundary, including the capacity boundary.
    if (config->cancelCallback != nullptr && config->cancelCallback(config->callbackUserData)) break;
    if (tokensGenerated >= stopTokens) break;
    const Step state{step, tokensGenerated, Clock::now()};
    const bool more = backendStep(state);
    afterStep();
    if (!more) break;
  }
}

/** Which decode steps ran only on cached artifacts, for throughput.
 *
 *  A step is settled when every plan forward it ran kept the plan phase,
 *  compiled nothing (the compilation seal's mid-execution counter did not
 *  move), and ran no segment as warmup, capture or failure
 *  (PlanExecutionContext::SegmentRun as published by the plan's
 *  last-execution stats; non-capturable SLOT_BY_SLOT and compiled DIRECT
 *  segments are settled work). Steady-state throughput is measured only over
 *  the steps after the last step that was not settled, so compile and capture
 *  time never enters it, whatever step it happens at. Host counter reads only:
 *  no tensor access, device dispatch or synchronization.
 */
class SettledSteps {
 public:
  struct Forward {
    int phase;
    long long compiles;
  };

  template <typename Plan>
  static Forward before(const Plan* plan) {
    if (plan == nullptr) return Forward{-1, 0};
    return Forward{static_cast<int>(plan->getPlanPhase()),
                   static_cast<long long>(plan->getMidExecutionCompileCount())};
  }

  /** Call after each plan forward with the value before() returned for it. */
  template <typename Plan>
  void after(const Plan* plan, const Forward& before) {
    if (plan == nullptr) return;
    if (static_cast<int>(plan->getPlanPhase()) != before.phase ||
        static_cast<long long>(plan->getMidExecutionCompileCount()) != before.compiles ||
        plan->getLastExecSegmentsWarmup() != 0 || plan->getLastExecSegmentsCaptured() != 0 ||
        plan->getLastExecSegmentsFailed() != 0) {
      stepSettled_ = false;
    }
  }

  /** Classifies the steps recorded since the previous call (a backend step
   *  records at most one) and starts the next step settled. */
  void close(size_t recordedSteps) {
    while (settled_.size() < recordedSteps) settled_.push_back(stepSettled_ ? 1 : 0);
    stepSettled_ = true;
  }

  /** Publishes the settled window into timingInfo:
   *  [5] tok/s and [6] average ms over the window (0 when empty),
   *  [10] first settled step (-1 none), [11] settled steps, [12] unsettled steps,
   *  [13] unsettled total ms, [14] max unsettled step ms, [15] settled total ms.
   *  There is no fallback rate: a decode that never settled reports an empty window. */
  void publish(const std::vector<double>& times, const std::vector<int>& tokenCounts,
               NDArray* timingInfo) const {
    const int steps = static_cast<int>(times.size());
    int windowStart = 0;
    int unsettledSteps = 0;
    double unsettledMs = 0.0;
    double maxUnsettledMs = 0.0;
    for (int i = 0; i < steps; ++i) {
      const bool settled = i < static_cast<int>(settled_.size()) && settled_[i] != 0;
      if (settled) continue;
      windowStart = i + 1;
      ++unsettledSteps;
      unsettledMs += times[i];
      maxUnsettledMs = std::max(maxUnsettledMs, times[i]);
    }
    double windowMs = 0.0;
    LongType windowTokens = 0;
    for (int i = windowStart; i < steps; ++i) {
      windowMs += times[i];
      windowTokens += tokenCounts[i];
    }
    const int windowSteps = steps - windowStart;
    const double tokPerSec = windowSteps > 0 && windowMs > 0.0 ? windowTokens * 1000.0 / windowMs : 0.0;
    const double avgMs = windowSteps > 0 ? windowMs / windowSteps : 0.0;
    auto put = [timingInfo](int index, double value) {
      if (timingInfo->lengthOf() > index) timingInfo->p(index, static_cast<float>(value));
    };
    put(5, tokPerSec);
    put(6, avgMs);
    put(10, windowSteps > 0 ? windowStart : -1);
    put(11, windowSteps);
    put(12, unsettledSteps);
    put(13, unsettledMs);
    put(14, maxUnsettledMs);
    put(15, windowMs);
    DSP_DIAG(TIMING,
             "SETTLED_WINDOW: %d of %d decode steps settled (from step %d), %.2f tok/s over the window; "
             "%d unsettled steps (%.1f ms total, max %.1f ms) excluded",
             windowSteps, steps, windowSteps > 0 ? windowStart : -1, tokPerSec, unsettledSteps, unsettledMs,
             maxUnsettledMs);
  }

 private:
  std::vector<char> settled_;
  bool stepSettled_ = true;
};

// Reserve one output/KV slot for the target's correction or bonus token.
inline int proposalLimit(int speculativeK, int maxNewTokens, int tokensGenerated,
                         LongType maxKvLen, LongType position) {
  int limit = std::min(speculativeK, 32);
  limit = std::min(limit, maxNewTokens - tokensGenerated - 1);
  const LongType kvCapacity = maxKvLen - position - 1;
  if (kvCapacity < static_cast<LongType>(limit)) {
    limit = kvCapacity > 0 ? static_cast<int>(kvCapacity) : 0;
  }
  return std::max(0, limit);
}

/** Whole-run KV admission for the native decode loop (the whole-window rule of
 *  kv_scatter.h, applied by the scheduler before any work).
 *
 *  Every committed token occupies one cache row, and every step writes its full
 *  physical window at the step's start position: the configured window envelope
 *  when the plan writes K/V in place (dot_product_attention_v2 / onnx_mha write
 *  all W input rows, masked inactive rows included), one row per stored token when
 *  the loop scatters plan outputs into the static buffers. The last step can start
 *  at startPosition + maxNewTokens - 1, so the run is admitted only when that
 *  step's window fits: startPosition + maxNewTokens - 1 + windowRows <= KV rows.
 *  KV rows are the in-graph cache length (the mask width) or, for external
 *  scatter, the static buffers' sequence length (dimension 2, the dstSeqLen
 *  contract of the post-execution kv_scatter; that mask is one row wider because
 *  it also covers the appended query). Refused before any allocation, mask
 *  update or plan execution: nothing is decoded or written.
 */
inline void requireDecodeKvCapacity(const AutoregressiveDecodeConfig* config, NDArray** staticKvBuffers,
                                    int numKvPairs, LongType startPosition, int maxNewTokens,
                                    LongType maxKvLen) {
  if (maxNewTokens <= 0) return;
  const bool writesInPlace = config != nullptr && config->planOwnsKvScatter;
  const LongType windowRows = writesInPlace ? static_cast<LongType>(std::max(1, config->windowMax)) : 1;
  LongType kvRows = maxKvLen;
  if (!writesInPlace && config != nullptr && config->kvOutputIndices != nullptr && staticKvBuffers != nullptr) {
    for (int kv = 0; kv < 2 * numKvPairs; ++kv) {
      NDArray* buffer = staticKvBuffers[kv];
      if (buffer != nullptr && buffer->rankOf() == 4) kvRows = std::min(kvRows, buffer->sizeAt(2));
    }
  }
  const LongType lastWindowEnd = startPosition + static_cast<LongType>(maxNewTokens) - 1 + windowRows;
  REQUIRE_TRUE(startPosition >= 0 && lastWindowEnd <= kvRows, 0,
               "autoregressive_decode: %d new tokens from cache position %lld need KV rows up to %lld "
               "(each step writes a %lld-row window at its start position), but the KV capacity is "
               "%lld rows; nothing was decoded",
               maxNewTokens, (long long)startPosition, (long long)lastWindowEnd, (long long)windowRows,
               (long long)kvRows);
}

// Host n-gram state is shared orchestration, not backend tensor execution.
// Draft lookups never change the persistent history; only finalized emissions do.
template <typename Bigrams, typename Trigrams>
inline int proposeNgramTokens(int limit, LongType previous, LongType current,
                               const Bigrams& bigrams, const Trigrams& trigrams,
                               LongType* drafts, int& order3Hits, int& order2Hits) {
  int count = 0;
  for (int row = 0; row < limit; ++row) {
    LongType next = -1;
    bool found = false;
    if (previous >= 0) {
      auto outer = trigrams.find(previous);
      if (outer != trigrams.end()) {
        auto inner = outer->second.find(current);
        if (inner != outer->second.end()) {
          next = inner->second;
          found = true;
          ++order3Hits;
        }
      }
    }
    if (!found) {
      auto backoff = bigrams.find(current);
      if (backoff != bigrams.end()) {
        next = backoff->second;
        found = true;
        ++order2Hits;
      }
    }
    if (!found) break;
    drafts[row] = next;
    ++count;
    previous = current;
    current = next;
  }
  return count;
}

template <typename Bigrams, typename Trigrams, typename Observe>
inline void learnNgramTokens(const LongType* tokens, int count, LongType& previousToken,
                             LongType& currentToken, Bigrams& bigrams, Trigrams& trigrams,
                             Observe&& observe) {
  LongType previous = previousToken;
  LongType current = currentToken;
  for (int row = 0; row < count; ++row) {
    const LongType token = tokens[row];
    if (current >= 0) {
      bigrams[current] = token;
      if (previous >= 0) trigrams[previous][current] = token;
      observe(row, previous, current, token);
    }
    previous = current;
    current = token;
  }
  previousToken = previous;
  currentToken = current;
}

inline TokenSampleConfig scalarSampleConfig(const AutoregressiveDecodeConfig* config,
                                            LongType resolvedSeed, int step,
                                            double temperature, int topK, double topP,
                                            double repPenalty, const std::vector<int>& stops) {
  TokenSampleConfig sample = config != nullptr ? config->sampleConfig : TokenSampleConfig();
  const int generatedOffset = sample.generatedTokenOffset;
  sample.temperature = temperature;
  sample.topK = topK;
  sample.topP = topP;
  sample.repPenalty = repPenalty;
  sample.batchMax = sample.windowMax = sample.activeBatch = sample.activeWindow = 1;
  if (sample.strategy == TOKEN_SAMPLE_SPECULATIVE) sample.strategy = TOKEN_SAMPLE_GREEDY;
  sample.seed = tokenSampleStepSeed(resolvedSeed, static_cast<LongType>(step));
  sample.generatedTokenOffset = generatedOffset + step;
  sample.stopTokenIds = stops.empty() ? nullptr : stops.data();
  sample.stopTokenCount = static_cast<int>(stops.size());
  return sample;
}

inline void validateScalarToken(LongType token, LongType logitsVocab, int step) {
  // Use logits, not the possibly dummy embedding table, as the vocabulary bound.
  REQUIRE_TRUE(token >= 0 && token < logitsVocab, 0,
               "autoregressive_decode: token_sample returned token %lld at step %d, outside "
               "[0,%lld). %s",
               (long long)token, step, (long long)logitsVocab,
               token == logitsVocab
                   ? "Every logit in the row is masked (stop suppression or filters left no "
                     "valid candidate); generation cannot continue."
                   : "The sampler produced an invalid token id.");
}

inline void notifyToken(const AutoregressiveDecodeConfig* config, LongType token) {
  if (config->tokenCallback != nullptr) config->tokenCallback(token, config->callbackUserData);
}

/** Publish only the finalized speculative prefix. Storage is backend-native;
 *  the count and notification follow each store, never a provisional draft.
 */
template <typename Store>
inline int commitTokenPrefix(const AutoregressiveDecodeConfig* config, const LongType* tokens,
                             int count, int maxNewTokens, int& tokensGenerated, Store&& store) {
  int stored = 0;
  for (int row = 0; row < count && tokensGenerated < maxNewTokens; ++row) {
    store(tokensGenerated, row, tokens[row]);
    ++tokensGenerated;
    ++stored;
    notifyToken(config, tokens[row]);
  }
  return stored;
}

struct PositionUpdate {
  LongType written;
  LongType next;
  LongType causal;
};

inline PositionUpdate advancePosition(LongType& position, bool planOwnsKvScatter) {
  const LongType written = position++;
  // External scatter exposes the next slot; in-graph scatter exposes the slot
  // just consumed. Attention/reformat masks always expose written.
  return PositionUpdate{written, position, planOwnsKvScatter ? written : position};
}

template <typename UpdateMasks>
inline void advancePositions(int count, LongType& position, bool planOwnsKvScatter,
                             UpdateMasks&& updateMasks) {
  for (int row = 0; row < count; ++row) updateMasks(advancePosition(position, planOwnsKvScatter));
}

template <typename WritePosition>
inline void publishPositionScalars(const AutoregressiveDecodeConfig* config, NDArray** inputs,
                                   int inputCount, LongType position, WritePosition&& write) {
  const int indices[] = {config->positionOffsetExtIdx, config->cachePositionExtIdx};
  for (int index : indices) {
    if (index >= 0 && index < inputCount && inputs[index] != nullptr) write(inputs[index], position);
  }
}

inline Clock::time_point recordStep(const Step& step, int tokensGenerated,
                                    std::vector<double>& times, std::vector<int>& tokenCounts) {
  const auto ended = Clock::now();
  times.push_back(std::chrono::duration<double, std::milli>(ended - step.started).count());
  tokenCounts.push_back(tokensGenerated - step.tokensBefore);
  return ended;
}

/** Common scalar commit lifecycle. Hooks retain backend work and its ordering:
 *  beforeNotification finishes the backend's commit, afterNotification retains
 *  its diagnostic/history ordering, and continueStep publishes the next input.
 *
 *  CUDA deliberately enqueues output/KV/mask/position work BEFORE its existing
 *  single-token readback and enters here with those counters already advanced.
 *  CPU/Vulkan enters just after sampling, commits in beforeNotification, and
 *  advances/publishes only in continueStep. Keeping these hooks at the original
 *  boundaries preserves terminal-state and capture/replay scheduling contracts.
 */
template <typename BeforeNotification, typename AfterNotification, typename ContinueStep>
inline bool commitScalarStep(AutoregressiveDecodeConfig* config, const Step& step,
                             LongType token, LongType logitsVocab, int& tokensGenerated,
                             StopSequenceMatcher& stops, RepetitionLoopMatcher& repetitions,
                             std::vector<double>& times, std::vector<int>& tokenCounts,
                             BeforeNotification&& beforeNotification,
                             AfterNotification&& afterNotification, ContinueStep&& continueStep) {
  validateScalarToken(token, logitsVocab, step.index);
  beforeNotification();
  notifyToken(config, token);
  afterNotification();
  const bool matchedStop = stops.accept(token);
  const bool shouldStop = matchedStop && stopTerminationAllowed(config, tokensGenerated);
  const bool matchedRepetition = repetitions.accept(token);
  const auto ended = recordStep(step, tokensGenerated, times, tokenCounts);
  // Stop takes precedence over repetition, but both matchers consume the token.
  if (shouldStop) return false;
  if (matchedRepetition) {
    config->nativeFinishReason = 1;
    return false;
  }
  continueStep(ended);
  return true;
}

/** Host-side admission check for the ADR 0106 SPEC_STATE_SELECT commit. The
 *  verification pass runs every proposed row's GDN/conv recurrent ops and leaves a
 *  per-row checkpoint of their post-state; when checkpoint[requiredRows-1] can be
 *  copied straight into the live recurrent ext input for every configured layer,
 *  that copy replaces a full window-plan rerun. Every predicate here is pure
 *  NDArray metadata (shape, dtype, layout) or pointer arithmetic on the address
 *  bufferOf resolves - there is no device dispatch and no data movement, so CPU
 *  and CUDA share the identical admission decision and differ only in which
 *  buffer bufferOf resolves (primary on CPU, special on CUDA) and in how the
 *  admitted copy itself is carried out. Admission is all-or-nothing across every
 *  configured GDN and conv layer: selectPrefixSrc/selectStateDst are populated in
 *  full only when every layer admits, and are left empty otherwise. report gates
 *  the SELECT_INELIGIBLE diagnostics emitted for the first failing predicate (the
 *  pre-verification probe passes report=false to stay silent; the
 *  post-verification commit attempt passes report=true).
 */
template <typename BufferOf>
inline bool admitPrefixSelect(AutoregressiveDecodeConfig* config,
                              NDArray** extInputs, int numExtInputs,
                              NDArray** planOutputs, int numPlanOutputs,
                              int requiredRows,
                              std::vector<NDArray*>& selectPrefixSrc,
                              std::vector<NDArray*>& selectStateDst,
                              bool report, BufferOf&& bufferOf) {
  bool selectEligible = config->mtpPrefixSelectMode == 2
      && (config->mtpPrefixGdnLayerCount + config->mtpPrefixConvLayerCount) > 0;
  // Every rejection before the layer loops gets its own reason record.
  if (!selectEligible) {
    if (report) DSP_DIAG(KV_CACHE,
             "SELECT_INELIGIBLE reason=%s mode=%d gdnLayers=%d convLayers=%d",
             config->mtpPrefixSelectMode != 2 ? "mode-not-select" : "empty-layer-mapping",
             config->mtpPrefixSelectMode,
             config->mtpPrefixGdnLayerCount, config->mtpPrefixConvLayerCount);
  }
  selectPrefixSrc.clear();
  selectStateDst.clear();
  // The selected row must be a row of THIS verification window.
  if (selectEligible && requiredRows < 1) {
    selectEligible = false;
    if (report) DSP_DIAG(KV_CACHE,
             "SELECT_INELIGIBLE reason=invalid-consumed-count consumed=%d mode=%d",
             requiredRows, config->mtpPrefixSelectMode);
  }
  if (selectEligible && (config->actualSequenceLengthExtIdx < 0
          || config->actualSequenceLengthExtIdx >= numExtInputs
          || extInputs[config->actualSequenceLengthExtIdx] == nullptr)) {
    selectEligible = false;
    if (report) DSP_DIAG(KV_CACHE,
             "SELECT_INELIGIBLE reason=actual-length-control-unavailable extIdx=%d",
             config->actualSequenceLengthExtIdx);
  }
  if (selectEligible) {
    selectPrefixSrc.reserve(static_cast<size_t>(config->mtpPrefixGdnLayerCount)
                            + static_cast<size_t>(config->mtpPrefixConvLayerCount));
    selectStateDst.reserve(static_cast<size_t>(config->mtpPrefixGdnLayerCount)
                           + static_cast<size_t>(config->mtpPrefixConvLayerCount));
    // ews() alone is not proof of density: a singleton dimension reports ews()==0
    // even when storage is contiguous. Verify the C-order stride contract directly.
    auto isDenseCOrder = [](NDArray* a) -> bool {
      if (a == nullptr || a->isEmpty()) return false;
      const int rank = a->rankOf();
      if (a->ordering() != 'c') return false;
      if (rank == 0) return true;
      LongType expected = 1;
      for (int d = rank - 1; d >= 0; --d) {
        if (a->sizeAt(d) != 1 && a->strideAt(d) != expected) return false;
        expected *= a->sizeAt(d);
      }
      return true;
    };
    auto shapeString = [](NDArray* a) {
      if (a == nullptr) return std::string("null");
      std::string s = "[";
      for (int d = 0; d < a->rankOf(); ++d) {
        if (d) s += ",";
        s += std::to_string(static_cast<long long>(a->sizeAt(d)));
      }
      return s + "]";
    };
    auto strideString = [](NDArray* a) {
      if (a == nullptr) return std::string("null");
      std::string s = "[";
      for (int d = 0; d < a->rankOf(); ++d) {
        if (d) s += ",";
        s += std::to_string(static_cast<long long>(a->strideAt(d)));
      }
      return s + "]";
    };
    // Resolves one layer and reports the first failed predicate with full host-side
    // metadata when it fails. Returns the failure reason, or nullptr when admitted.
    auto resolveLayer = [&](const char* kind, int pairOrdinal,
            int stateExtIdx, int prefixOutIdx) -> const char* {
      NDArray* dst = (stateExtIdx >= 0 && stateExtIdx < numExtInputs)
          ? extInputs[stateExtIdx] : nullptr;
      NDArray* src = (prefixOutIdx >= 0 && prefixOutIdx < numPlanOutputs)
          ? planOutputs[prefixOutIdx] : nullptr;
      const char* reason = nullptr;
      if (dst == nullptr) {
        reason = "missing-destination";
      } else if (src == nullptr) {
        reason = "missing-checkpoint-output";
      } else if (src->rankOf() != dst->rankOf() + 1) {
        reason = "wrong-rank";
      } else if (src->sizeAt(0) < requiredRows) {
        reason = "insufficient-checkpoint-capacity";
      } else {
        // Full trailing-dim match including the last state dimension: src [W, B,
        // s0, ...] needs src->sizeAt(d+1) == dst->sizeAt(d) for every d.
        for (int d = 0; d < dst->rankOf(); ++d) {
          if (src->sizeAt(d + 1) != dst->sizeAt(d)) {
            reason = "trailing-dimension-mismatch";
            break;
          }
        }
      }
      if (reason == nullptr && src->dataType() != dst->dataType()) reason = "dtype-mismatch";
      if (reason == nullptr && !isDenseCOrder(src)) reason = "source-layout";
      if (reason == nullptr && !isDenseCOrder(dst)) reason = "destination-layout";
      if (reason == nullptr) {
        // Overlap over the FULL checkpoint span (all W rows), not just the selected
        // row: any overlap between the whole prefix storage and the destination
        // disqualifies.
        const char* srcB = static_cast<const char*>(bufferOf(src));
        char* dstB = static_cast<char*>(bufferOf(dst));
        const size_t srcBytes = static_cast<size_t>(src->lengthOf()) * static_cast<size_t>(src->sizeOfT());
        const size_t dstBytes = static_cast<size_t>(dst->lengthOf()) * static_cast<size_t>(dst->sizeOfT());
        if (srcB < dstB + dstBytes && dstB < srcB + srcBytes) reason = "overlapping-storage";
      }
      if (reason != nullptr) {
        if (report) DSP_DIAG(KV_CACHE,
                 "SELECT_INELIGIBLE reason=%s layer=%s.%d consumed=%d "
                 "stateExtIdx=%d prefixOutIdx=%d "
                 "dstShape=%s srcShape=%s dstStride=%s srcStride=%s "
                 "dstOrder=%c srcOrder=%c dstDtype=%d srcDtype=%d",
                 reason, kind, pairOrdinal, requiredRows,
                 stateExtIdx, prefixOutIdx,
                 shapeString(dst).c_str(), shapeString(src).c_str(),
                 strideString(dst).c_str(), strideString(src).c_str(),
                 dst != nullptr ? dst->ordering() : '?',
                 src != nullptr ? src->ordering() : '?',
                 dst != nullptr ? (int)dst->dataType() : -1,
                 src != nullptr ? (int)src->dataType() : -1);
      } else {
        selectPrefixSrc.push_back(src);
        selectStateDst.push_back(dst);
      }
      return reason;
    };
    for (int s = 0; s < config->mtpPrefixGdnLayerCount && selectEligible; s++) {
      if (resolveLayer("gdn", s, config->mtpPrefixGdnInputIndices[s],
                        config->mtpPrefixGdnOutputIndices[s]) != nullptr) selectEligible = false;
    }
    for (int s = 0; s < config->mtpPrefixConvLayerCount && selectEligible; s++) {
      if (resolveLayer("conv", s, config->mtpPrefixConvInputIndices[s],
                        config->mtpPrefixConvOutputIndices[s]) != nullptr) selectEligible = false;
    }
  }
  if (selectEligible) {
    // Every admitted layer must have recorded exactly one copy pair: an incomplete
    // list would commit state for some layers and leave others stale with no
    // diagnostic trail.
    const size_t expectedLayers = static_cast<size_t>(config->mtpPrefixGdnLayerCount)
        + static_cast<size_t>(config->mtpPrefixConvLayerCount);
    REQUIRE_TRUE(
        expectedLayers > 0 && selectPrefixSrc.size() == expectedLayers
            && selectStateDst.size() == expectedLayers, 0,
        "autoregressive_decode: SELECT admission produced an incomplete copy list "
        "(expected %zu layers, got %zu sources / %zu destinations); refusing to "
        "commit or fall back silently",
        expectedLayers, selectPrefixSrc.size(), selectStateDst.size());
    // Cross-layer overlap: no destination may alias any checkpoint source (not only
    // its own) or any other destination. Sort every range by start and sweep: a
    // range overlaps an earlier one exactly when it starts before the furthest end
    // seen so far for the class it can alias, so tracking that end per class finds
    // every destination-involved overlap in O(n log n).
    struct SelectRange {
      const char* begin;
      const char* end;
      bool destination;
      size_t layer;
    };
    std::vector<SelectRange> selectRanges;
    selectRanges.reserve(selectStateDst.size() + selectPrefixSrc.size());
    auto addRange = [&](NDArray* a, bool destination, size_t layer) {
      const char* b = static_cast<const char*>(bufferOf(a));
      const size_t bytes = static_cast<size_t>(a->lengthOf()) * static_cast<size_t>(a->sizeOfT());
      selectRanges.push_back({b, b + bytes, destination, layer});
    };
    for (size_t li = 0; li < selectStateDst.size(); li++) addRange(selectStateDst[li], true, li);
    for (size_t li = 0; li < selectPrefixSrc.size(); li++) addRange(selectPrefixSrc[li], false, li);
    std::sort(selectRanges.begin(), selectRanges.end(),
              [](const SelectRange& x, const SelectRange& y) { return x.begin < y.begin; });
    const SelectRange* furthestAny = nullptr;
    const SelectRange* furthestDst = nullptr;
    for (const SelectRange& r : selectRanges) {
      const SelectRange* earlier = r.destination ? furthestAny : furthestDst;
      if (earlier != nullptr && r.begin < earlier->end) {
        const SelectRange& dstRange = r.destination ? r : *earlier;
        const SelectRange& other = r.destination ? *earlier : r;
        REQUIRE_TRUE(false, 0,
            "autoregressive_decode: SELECT destination %zu overlaps %s %zu; refusing to commit",
            dstRange.layer, other.destination ? "destination" : "checkpoint source", other.layer);
      }
      if (furthestAny == nullptr || r.end > furthestAny->end) furthestAny = &r;
      if (r.destination && (furthestDst == nullptr || r.end > furthestDst->end)) furthestDst = &r;
    }
  }
  return selectEligible;
}

}  // namespace decode
}  // namespace helpers
}  // namespace ops
}  // namespace sd
#endif  // LIBND4J_HELPERS_DECODE_LOOP_H
