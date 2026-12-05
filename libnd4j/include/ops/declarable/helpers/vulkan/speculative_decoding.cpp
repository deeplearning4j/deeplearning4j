/*
 *  ******************************************************************************
 *  *
 *  *
 *  * This program and the accompanying materials are made available under the
 *  * terms of the Apache License, Version 2.0 which is available at
 *  * https://www.apache.org/licenses/LICENSE-2.0.
 *  *
 *  * See the NOTICE file distributed with this work for additional
 *  * information regarding copyright ownership. Unless required by applicable
 *  * law or agreed to in writing, software distributed under the License is
 *  * distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
 *  * KIND, either express or implied. See the License for the specific
 *  * language governing permissions and limitations under the License.
 *  *
 *  * SPDX-License-Identifier: Apache-2.0
 *  *****************************************************************************
 */

//
// Speculative decoding — Vulkan implementation.
//
// The speculative_decoding.h exports on the device: sampled speculation state
// (pure allocations, identical to the CPU's), the two seed-taking op bodies
// (the ops' VULKAN PROGRAMS execute through the eager executor -- the generic
// bodies are never re-entered), and the sampled verification / draft enqueue
// mirroring cpu/speculative_decoding.cpp enqueueSampledVerification /
// enqueueSampledDraft stage for stage: the per-row decode-policy stages run on
// the scratch row through the in-place exports of vulkan/token_sample.cpp
// (suppressStopTokens sentinel copy / applyLogitPenalties / applyMinPFilter /
// applyTypicalPFilter), then the token_sample_probabilities op dispatches the
// distribution row program, then the seed-taking verify / draw dispatches its
// op. No uniforms array crosses a host boundary: the ops draw in-kernel from
// the step root seed (the reason the seed-taking exports exist -- pre-drawn
// uniforms have no operand to enter a device program).
//
// The uniform-taking exports (tokenSampleUniforms / probabilityRowSample /
// treeSpeculativeSampling / treeVerifyGreedy) are intentionally NOT defined
// here: once the seed-taking exports carry the op bodies, nothing on Vulkan
// references them, and a pre-drawn-uniforms draw has no faithful device
// implementation.

#include <config.h>

#if defined(SD_VULKAN) && defined(HAVE_VULKAN) && HAVE_VULKAN

#include <array/DataTypeUtils.h>
#include <array/NDArrayFactory.h>
#include <execution/vulkan/VulkanExecutionStream.h>
#include <execution/vulkan/VulkanLaunchContext.h>
#include <graph/Context.h>
#include <graph/DspDeviceDispatch.h>
#include <graph/vulkan/VulkanDeviceContext.h>
#include <graph/vulkan/VulkanEagerExecutor.h>
#include <graph/vulkan/VulkanMemoryPool.h>
#include <graph/vulkan/VulkanSpirvDiskCache.h>
#include <legacy/vulkan/NativeOpsVulkan.h>
#include <ops/declarable/headers/nn.h>
#include <ops/declarable/helpers/decode_token_step.h>
#include <ops/declarable/helpers/sampling_penalties.h>
#include <ops/declarable/helpers/speculative_decoding.h>
#include <ops/declarable/helpers/token_sample.h>
#include <ops/declarable/helpers/token_sample_semantics.h>

#include <algorithm>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <sstream>
#include <vector>

namespace sd {
namespace ops {
namespace helpers {
namespace {

// ---------------------------------------------------------------------------
// Stream / eager-dispatch plumbing. TU-local duplicates of the idiom in
// vulkan/token_sample.cpp:89-101 and :399-433 (which mirrors
// kv_scatter.cpp / choose.cpp) -- those are anonymous-namespace functions of
// another translation unit, so this TU carries its own.
// ---------------------------------------------------------------------------

graph::VulkanExecutionStream* resolveStream(LaunchContext* context,
                                            int deviceId) {
  const auto contextStream =
      context == nullptr ? nullptr : graph::vulkanExecutionStream(context);
  auto* stream = contextStream == nullptr
                     ? graph::VulkanExecutionStream::defaultExecution(deviceId)
                     : graph::VulkanExecutionStream::fromOpaque(contextStream,
                                                                false);
  if (stream == nullptr || !stream->isActive() ||
      stream->deviceId() != deviceId) {
    THROW_EXCEPTION("Vulkan speculative decoding received an invalid execution stream");
  }
  return stream;
}

template <typename Op>
void dispatchEager(LaunchContext* launchContext,
                   const std::vector<NDArray*>& inputs,
                   const std::vector<NDArray*>& outputs,
                   const std::vector<LongType>& iArgs,
                   const std::vector<double>& tArgs,
                   const graph::GraphCompilationPolicy& compilationPolicy) {
  if (outputs.empty() || outputs.front() == nullptr) {
    THROW_EXCEPTION("Vulkan speculative decoding requires non-null output arrays");
  }

  NDArray::prepareSpecialUse(outputs, inputs);

  graph::Context opContext(0);
  opContext.setInputArrays(static_cast<int>(inputs.size()),
                           const_cast<NDArray**>(inputs.data()), false);
  opContext.setOutputArrays(static_cast<int>(outputs.size()),
                            const_cast<NDArray**>(outputs.data()), false);
  if (!iArgs.empty()) opContext.setIArguments(iArgs);
  if (!tArgs.empty()) opContext.setTArguments(tArgs);

  const int deviceId = inputs.front()->getDataBuffer()->deviceId();
  auto* stream = resolveStream(launchContext, deviceId);

  Op descriptor;
  std::string error;
  const Status status = graph::VulkanEagerExecutor::execute(
      descriptor.getOpHash(), opContext, *stream, compilationPolicy, &error);
  if (status != Status::OK) {
    if (error.empty()) error = "Vulkan speculative decoding descriptor execution failed";
    THROW_EXCEPTION(error.c_str());
  }

  NDArray::registerSpecialUse(outputs, inputs);
}

// The processed distribution of ONE logits row under the decode sampling
// policy, on the scratch row: exactly speculativeRowProbabilities' stage order
// (cpu/speculative_decoding.cpp:314-359 -- the CPU's own XTC refusal text and
// gates), through the in-place exports, ending in the token_sample_probabilities
// op (the distribution row program). The policy tail travels no decode-policy
// IArgs: the suppression already ran in place on the scratch row, and the op's
// own tail gate would re-apply it -- same sentinel, same result, but the plain
// arity keeps the recorded program the sampler's own.
void speculativeRowDistribution(NDArray* scratch, NDArray* history,
                                NDArray* probabilitiesRow,
                                const TokenSampleConfig& config,
                                LaunchContext* context) {
  if (config.xtcProbability > 0.0) {
    THROW_EXCEPTION("speculativeRowDistribution: XTC sampling is not a deterministic transform of the "
                    "distribution, so a sampled speculative window cannot verify it; disable XTC "
                    "(xtcProbability = 0) or speculation");
  }
  suppressStopTokens(scratch, config, context);
  if (history != nullptr && (config.repPenalty != 1.0 || config.freqPenalty != 0.0 || config.presPenalty != 0.0)) {
    applyLogitPenalties(scratch, history, config.repPenalty, config.freqPenalty, config.presPenalty, context);
  }
  if (config.minP > 0.0) applyMinPFilter(scratch, config.minP, context);
  if (config.typicalP > 0.0 && config.typicalP < 1.0) applyTypicalPFilter(scratch, config.typicalP, context);
  dispatchEager<sd::ops::token_sample_probabilities>(
      context, {scratch}, {probabilitiesRow}, {static_cast<LongType>(config.topK)},
      {config.temperature, config.topP}, graph::GraphCompilationPolicy::standaloneEagerOp());
}

}  // namespace

void probabilityRowSampleFromSeed(NDArray* probabilities, LongType rootSeed, LongType firstRow,
                                  NDArray* tokens, LaunchContext* context) {
  dispatchEager<sd::ops::probability_row_sample>(
      context, {probabilities}, {tokens}, {rootSeed, firstRow}, {},
      graph::GraphCompilationPolicy::standaloneEagerOp());
}

void treeSpeculativeSamplingFromSeed(LaunchContext* context, NDArray* targetProbs, NDArray* draftProbs,
                                     NDArray* draftTokenIds, LongType rootSeed, LongType rowBase,
                                     NDArray* outputTokenIds, NDArray* numAccepted) {
  // The structural check before anything dispatches (speculative_verify's body
  // contract: a structural error never reaches a device program).
  treeSpeculativeSamplingCheck(targetProbs, draftProbs, draftTokenIds, nullptr, outputTokenIds, numAccepted);
  std::vector<NDArray*> inputs{targetProbs, draftTokenIds};
  if (draftProbs != nullptr) inputs.insert(inputs.begin() + 1, draftProbs);
  dispatchEager<sd::ops::speculative_verify>(
      context, inputs, {outputTokenIds, numAccepted}, {rootSeed, rowBase}, {},
      graph::GraphCompilationPolicy::standaloneEagerOp());
}

void sampledSpeculationEnsure(SampledSpeculation& state, LongType vocab, int specK, bool stochasticDrafts,
                              LongType historyCapacity, LaunchContext* context) {
  if (specK < 1 || specK > 32 || vocab < 1 || historyCapacity < 1) {
    THROW_EXCEPTION("sampledSpeculationEnsure: specK must be in [1, 32] and vocab / historyCapacity positive");
  }
  if (state.targetProbs != nullptr) {
    if (state.capacityK != specK || state.vocab != vocab || (stochasticDrafts && state.draftProbs == nullptr)) {
      THROW_EXCEPTION("sampledSpeculationEnsure: the speculation geometry changed within one decode call");
    }
    return;
  }
  state.capacityK = specK;
  state.vocab = vocab;
  std::vector<LongType> targetShape{1, specK + 1, vocab};
  std::vector<LongType> draftShape{1, specK, vocab};
  std::vector<LongType> idsShape{specK};
  std::vector<LongType> uniformsShape{specK + 1};
  std::vector<LongType> oneShape{1};
  std::vector<LongType> tokensShape{1, specK + 1};
  std::vector<LongType> historyShape{historyCapacity};
  state.targetProbs = new NDArray('c', targetShape, DataType::FLOAT32, context);
  if (stochasticDrafts) state.draftProbs = new NDArray('c', draftShape, DataType::FLOAT32, context);
  state.draftIds = new NDArray('c', idsShape, DataType::INT64, context);
  state.uniforms = new NDArray('c', uniformsShape, DataType::FLOAT32, context);
  state.draftUniform = new NDArray('c', oneShape, DataType::FLOAT32, context);
  state.outTokens = new NDArray('c', tokensShape, DataType::INT64, context);
  state.numAccepted = new NDArray('c', oneShape, DataType::INT64, context);
  state.history = new NDArray('c', historyShape, DataType::INT64, context);
}

void enqueueSampledVerification(SampledSpeculation& state, NDArray* windowLogits, int proposed,
                                NDArray* generatedTokenIds, int tokensGenerated, NDArray* fallbackHistory,
                                const TokenSampleConfig& windowConfig, LongType stepRootSeed,
                                LaunchContext* context) {
  if (state.targetProbs == nullptr || proposed < 1 || proposed > state.capacityK || windowLogits == nullptr ||
      windowLogits->rankOf() != 3 || windowLogits->sizeAt(2) != state.vocab ||
      windowLogits->sizeAt(1) < proposed + 1 || tokensGenerated < 0) {
    THROW_EXCEPTION("enqueueSampledVerification: the window does not match the sampled speculation state");
  }
  NDArray* scratch = speculativeScratchFor(state.targetScratch, windowLogits, context);

  // Penalty history of row r = the output ids so far ++ drafts [0, r): exactly what the scalar sampler
  // would read at the step that consumes the r accepted drafts (token_sample.h tokenSamplePolicyReadsHistory).
  const bool readsHistory = tokenSamplePolicyReadsHistory(windowConfig);
  if (readsHistory) {
    if (tokensGenerated + state.capacityK > state.history->lengthOf()) {
      THROW_EXCEPTION("enqueueSampledVerification: generated tokens + window exceed the history capacity");
    }
    if (tokensGenerated > 0) {
      NDArray* generated = (*generatedTokenIds)({0, tokensGenerated}, true);
      NDArray* generatedDst = (*state.history)({0, tokensGenerated}, true);
      generatedDst->assign(generated);
      delete generatedDst;
      delete generated;
    }
    NDArray* draftsSrc = (*state.draftIds)({0, static_cast<LongType>(proposed)}, true);
    NDArray* draftsDst = (*state.history)({static_cast<LongType>(tokensGenerated),
                                           static_cast<LongType>(tokensGenerated + proposed)}, true);
    draftsDst->assign(draftsSrc);
    delete draftsDst;
    delete draftsSrc;
  }

  for (int row = 0; row <= proposed; ++row) {
    TokenSampleConfig rowConfig = windowConfig;
    rowConfig.generatedTokenOffset = windowConfig.generatedTokenOffset + row;
    NDArray* history = nullptr;
    if (readsHistory) {
      const LongType length = static_cast<LongType>(tokensGenerated) + row;
      history = length > 0 ? (*state.history)({0, length}, true) : fallbackHistory;
    }
    // The logits row into the scratch (device assign), the row's stages on it, the distribution
    // row program writing this row of the target state (a same-buffer view of the destination).
    const std::vector<LongType> rowIndices{0, 1, static_cast<LongType>(row), static_cast<LongType>(row) + 1,
                                           0, state.vocab};
    NDArray* rowView = (*windowLogits)(rowIndices, true);
    scratch->assign(rowView);
    delete rowView;
    NDArray* probabilitiesRow = (*state.targetProbs)({0, 1, static_cast<LongType>(row),
                                                      static_cast<LongType>(row) + 1, 0, state.vocab}, true);
    speculativeRowDistribution(scratch, history, probabilitiesRow, rowConfig, context);
    delete probabilitiesRow;
    if (history != nullptr && history != fallbackHistory) delete history;
  }

  // The verification: the seed-taking form dispatches the op, whose program
  // draws the capacity window's uniforms in-kernel from the step root (the
  // rows base + r and the single draw at base + K -- no host uniforms array).
  treeSpeculativeSamplingFromSeed(context, state.targetProbs, state.draftProbs, state.draftIds,
                                  stepRootSeed, kSpeculativeVerifyRowBase, state.outTokens,
                                  state.numAccepted);
}

void enqueueSampledDraft(SampledSpeculation& state, NDArray* draftLogits, int slot,
                         const TokenSampleConfig& stepConfig, LongType stepRootSeed, NDArray* tokenOut,
                         LaunchContext* context) {
  if (state.draftProbs == nullptr || slot < 0 || slot >= state.capacityK || draftLogits == nullptr ||
      (draftLogits->rankOf() != 2 && draftLogits->rankOf() != 3) || draftLogits->sizeAt(-1) != state.vocab ||
      tokenOut == nullptr || tokenOut->dataType() != DataType::INT64 || tokenOut->lengthOf() != 1) {
    THROW_EXCEPTION("enqueueSampledDraft: the draft logits / slot / token slot do not match the sampled "
                    "speculation state (a drafter must share the target vocabulary)");
  }
  // Any distribution is a valid draft distribution, so no history, stop floor or filter stage runs
  // on it (the CPU's own draft config).
  TokenSampleConfig draftConfig = stepConfig;
  draftConfig.minNewTokens = 0;
  draftConfig.stopTokenIds = nullptr;
  draftConfig.stopTokenCount = 0;
  draftConfig.repPenalty = 1.0;
  draftConfig.freqPenalty = 0.0;
  draftConfig.presPenalty = 0.0;
  draftConfig.minP = 0.0;
  draftConfig.typicalP = 1.0;
  draftConfig.xtcProbability = 0.0;
  NDArray* scratch = speculativeScratchFor(state.draftScratch, draftLogits, context);
  const int rank = draftLogits->rankOf();
  std::vector<LongType> rowIndices = rank == 3
      ? std::vector<LongType>{0, 1, 0, 1, 0, state.vocab}
      : std::vector<LongType>{0, 1, 0, state.vocab};
  NDArray* rowView = (*draftLogits)(rowIndices, true);
  scratch->assign(rowView);
  delete rowView;
  NDArray* draftRow = (*state.draftProbs)({0, 1, static_cast<LongType>(slot), static_cast<LongType>(slot + 1),
                                           0, state.vocab}, true);
  speculativeRowDistribution(scratch, nullptr, draftRow, draftConfig, context);
  // The draft token: the index-order draw over the stored draft row, the uniforms drawn in-kernel
  // from the step root at stream row kSpeculativeDraftRowBase + slot. The stored row stays alive
  // through the dispatch (its view is the op's input).
  dispatchEager<sd::ops::probability_row_sample>(
      context, {draftRow}, {tokenOut}, {stepRootSeed, kSpeculativeDraftRowBase + slot}, {},
      graph::GraphCompilationPolicy::standaloneEagerOp());
  delete draftRow;
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd

#endif  // SD_VULKAN && HAVE_VULKAN
