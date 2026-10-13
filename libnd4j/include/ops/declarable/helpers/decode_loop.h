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

#include <chrono>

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
template <typename BackendStep>
inline void runDecodeLoop(AutoregressiveDecodeConfig* config, int maxNewTokens,
                          int& tokensGenerated, BackendStep&& backendStep) {
  for (int step = 0; step < maxNewTokens; ++step) {
    // Poll only at a complete commit boundary, including the capacity boundary.
    if (config->cancelCallback != nullptr && config->cancelCallback(config->callbackUserData)) break;
    if (tokensGenerated >= maxNewTokens) break;
    const Step state{step, tokensGenerated, Clock::now()};
    if (!backendStep(state)) break;
  }
}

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

}  // namespace decode
}  // namespace helpers
}  // namespace ops
}  // namespace sd
#endif  // LIBND4J_HELPERS_DECODE_LOOP_H
