/*
 *  ******************************************************************************
 *  *
 *  * This program and the accompanying materials are made available under the
 *  * terms of the Apache License, Version 2.0.
 *  *
 *  * SPDX-License-Identifier: Apache-2.0
 *  *****************************************************************************
 */

#include <dsp/runtime/dsp_runtime_c.h>
#include <dsp/runtime/detail/DspRuntimeInternal.h>
#include <dsp/runtime/detail/SdxTextGenerationMetadata.h>

#include <array/DataTypeUtils.h>
#include <array/NDArray.h>
#include <array/NDArrayFactory.h>
#include <execution/LaunchContext.h>
#include <graph/DspDeviceDispatch.h>
#include <graph/DspDiagnostics.h>
#include <graph/GraphBackend.h>
#include <graph/NativeDynamicShapePlan.h>
#include <ops/declarable/helpers/autoregressive_decode.h>
#include <ops/declarable/helpers/decode_token_step.h>
#include <ops/declarable/helpers/token_sample.h>
#include <system/common.h>
#if defined(SD_VULKAN) && defined(HAVE_VULKAN) && HAVE_VULKAN
#include <graph/vulkan/VulkanDeviceManager.h>
#include <graph/vulkan/VulkanMemoryPool.h>
#endif

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <new>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

namespace sd {
namespace detail {
bool tryRunCpuDecodeSpinTasks(int numTasks, void (*fn)(int, void*), void* ctx);
}  // namespace detail
#if defined(SD_VULKAN) && defined(HAVE_VULKAN) && HAVE_VULKAN
namespace graph {
SD_LIB_HIDDEN void vulkanSegmentRecorderTrimCompileCaches();
}  // namespace graph
#endif
}  // namespace sd

namespace {

using Clock = std::chrono::steady_clock;
using sd::DataType;
using sd::LongType;
using sd::NDArray;
using sd::NDArrayFactory;
using sd::dsp::runtime::detail::TextGenerationMetadata;
using sd::dsp::runtime::detail::TextGenerationRecurrentState;
using sd::dsp::runtime::detail::TextGenerationRecurrentStateKind;
using sd::ops::helpers::AutoregressiveDecodeConfig;
using sd::ops::helpers::TokenSampleConfig;
using sd::ops::helpers::TokenSampleResult;

// Plan convergence is phase-driven because a frozen execution may transfer a
// segment from one backend artifact to the next (for example NNAPI -> functional
// replay). The bound keeps a genuinely broken lifecycle from stalling model load.
constexpr int kMaxFixedPlanConvergencePasses = 8;

struct NamedArray {
  std::string name;
  std::unique_ptr<NDArray> array;
};

struct GenerationPolicy {
  int32_t maxNewTokens = 0;
  int32_t minNewTokens = 0;
  double temperature = 0.0;
  int32_t topK = 0;
  double topP = 1.0;
  double minP = 0.0;
  double repetitionPenalty = 1.0;
  double frequencyPenalty = 0.0;
  double presencePenalty = 0.0;
  double typicalP = 1.0;
  double xtcProbability = 0.0;
  double xtcThreshold = 0.1;
  int64_t seed = 0;
};

uint64_t elapsedNanos(Clock::time_point start, Clock::time_point end) {
  return static_cast<uint64_t>(
      std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count());
}

bool compatibleStructSize(uint32_t size, size_t required) {
  return size == 0 || size >= required;
}

bool finite(double value) {
  return std::isfinite(value);
}

void assignScalar(NDArray* array, double value) {
  array->assign(value);
}

std::unique_ptr<NDArray> createArray(
    const std::vector<LongType>& shape,
    DataType dataType) {
  return std::unique_ptr<NDArray>(NDArrayFactory::create(
      'c', shape, dataType, sd::LaunchContext::defaultContext()));
}

std::unique_ptr<NDArray> createLongScalar(LongType value) {
  return std::unique_ptr<NDArray>(
      NDArrayFactory::create<LongType>(
          value, sd::LaunchContext::defaultContext()));
}

NDArray* findNamed(
    std::vector<NamedArray>& arrays,
    const std::string& name) {
  for (auto& entry : arrays) {
    if (entry.name == name) return entry.array.get();
  }
  return nullptr;
}

const NDArray* findNamed(
    const std::vector<NamedArray>& arrays,
    const std::string& name) {
  for (const auto& entry : arrays) {
    if (entry.name == name) return entry.array.get();
  }
  return nullptr;
}

bool addNamed(
    std::vector<NamedArray>* arrays,
    const std::string& name,
    std::unique_ptr<NDArray> array,
    std::string* error) {
  if (arrays == nullptr || name.empty() || array == nullptr) {
    if (error != nullptr) *error = "cannot bind an empty generation input";
    return false;
  }
  if (findNamed(*arrays, name) != nullptr) {
    if (error != nullptr) {
      *error = "duplicate generation input name in metadata: " + name;
    }
    return false;
  }
  arrays->push_back(NamedArray{name, std::move(array)});
  return true;
}

bool isEos(const TextGenerationMetadata& metadata, LongType token) {
  return std::find(
             metadata.eosIds.begin(),
             metadata.eosIds.end(),
             static_cast<int>(token)) != metadata.eosIds.end();
}

double maskFillValue(DataType dataType) {
  return dataType == DataType::HALF ? -65504.0 : -1.0e9;
}

bool outputIndexByName(
    sdx_context_t* context,
    const std::string& name,
    int32_t* outIndex) {
  if (context == nullptr || outIndex == nullptr || name.empty()) return false;
  const int32_t count = sdxGetNumOutputs(context);
  for (int32_t i = 0; i < count; ++i) {
    const char* candidate = sdxGetOutputName(context, i);
    if (candidate != nullptr && name == candidate) {
      *outIndex = i;
      return true;
    }
  }
  return false;
}

bool inputIndexByName(
    sdx_context_t* context,
    const std::string& name,
    int32_t* outIndex) {
  if (context == nullptr || outIndex == nullptr || name.empty()) return false;
  const int32_t count = sdxGetNumInputs(context);
  for (int32_t i = 0; i < count; ++i) {
    const char* candidate = sdxGetInputName(context, i);
    if (candidate != nullptr && name == candidate) {
      *outIndex = i;
      return true;
    }
  }
  return false;
}

bool orderPublicInputs(
    sdx_context_t* context,
    std::vector<NamedArray>& named,
    std::vector<NDArray*>* ordered,
    std::string* error) {
  if (context == nullptr || ordered == nullptr) {
    if (error != nullptr) *error = "generation context is null";
    return false;
  }

  const int32_t count = sdxGetNumInputs(context);
  if (count < 0) {
    if (error != nullptr) *error = "generation context has no input signature";
    return false;
  }

  ordered->assign(static_cast<size_t>(count), nullptr);
  std::unordered_set<std::string> consumed;
  for (int32_t i = 0; i < count; ++i) {
    const char* rawName = sdxGetInputName(context, i);
    if (rawName == nullptr || rawName[0] == '\0') {
      if (error != nullptr) {
        *error = "generation context contains an unnamed public input";
      }
      return false;
    }
    const std::string name(rawName);
    NDArray* array = findNamed(named, name);
    if (array == nullptr) {
      if (error != nullptr) {
        *error = "text-generation metadata does not bind public graph input: " +
                 name;
      }
      return false;
    }
    (*ordered)[static_cast<size_t>(i)] = array;
    consumed.insert(name);
  }

  if (consumed.size() != named.size()) {
    for (const auto& entry : named) {
      if (consumed.find(entry.name) == consumed.end()) {
        if (error != nullptr) {
          *error = "text-generation metadata names an input absent from the "
                   "bound graph signature: " +
                   entry.name;
        }
        return false;
      }
    }
  }
  return true;
}

sdx_status_t createBoundContext(
    sdx_model_t* model,
    const std::vector<std::string>& outputNames,
    sdx_context_t** outContext) {
  std::vector<const char*> rawNames;
  rawNames.reserve(outputNames.size());
  for (const auto& name : outputNames) rawNames.push_back(name.c_str());

  sdx_context_options_t options{};
  options.struct_size = sizeof(options);
  options.bind_model_parameters = 1;
  return sdxCreateContextWithOptions(
      model,
      rawNames.empty() ? nullptr : rawNames.data(),
      static_cast<int32_t>(rawNames.size()),
      &options,
      outContext);
}

bool validatePolicy(const GenerationPolicy& policy, std::string* error) {
  if (policy.maxNewTokens <= 0) {
    if (error != nullptr) *error = "max_new_tokens must be positive";
    return false;
  }
  if (policy.minNewTokens < 0 ||
      policy.minNewTokens > policy.maxNewTokens) {
    if (error != nullptr) {
      *error = "min_new_tokens must be in [0, max_new_tokens]";
    }
    return false;
  }
  if (policy.topK < 0) {
    if (error != nullptr) *error = "top_k cannot be negative";
    return false;
  }
  if (!finite(policy.temperature) || policy.temperature < 0.0 ||
      !finite(policy.topP) || !finite(policy.minP) ||
      policy.minP < 0.0 || policy.minP > 1.0 ||
      !finite(policy.repetitionPenalty) ||
      policy.repetitionPenalty <= 0.0 ||
      !finite(policy.frequencyPenalty) ||
      !finite(policy.presencePenalty) ||
      !finite(policy.typicalP) ||
      policy.typicalP <= 0.0 || policy.typicalP > 1.0 ||
      !finite(policy.xtcProbability) ||
      policy.xtcProbability < 0.0 || policy.xtcProbability > 1.0 ||
      !finite(policy.xtcThreshold) ||
      policy.xtcThreshold < 0.0 || policy.xtcThreshold > 1.0) {
    if (error != nullptr) {
      *error = "generation sampling options contain an invalid value";
    }
    return false;
  }
  return true;
}

GenerationPolicy metadataPolicy(const TextGenerationMetadata& metadata) {
  GenerationPolicy result;
  result.maxNewTokens = metadata.sampling.maxNewTokens;
  result.minNewTokens = metadata.sampling.minNewTokens;
  result.temperature = metadata.sampling.temperature;
  result.topK = metadata.sampling.topK;
  result.topP = metadata.sampling.topP;
  result.minP = metadata.sampling.minP;
  result.repetitionPenalty = metadata.sampling.repetitionPenalty;
  result.frequencyPenalty = metadata.sampling.frequencyPenalty;
  result.presencePenalty = metadata.sampling.presencePenalty;
  result.typicalP = metadata.sampling.typicalP;
  result.xtcProbability = metadata.sampling.xtcProbability;
  result.xtcThreshold = metadata.sampling.xtcThreshold;
  result.seed = metadata.sampling.seed;
  return result;
}

bool resolvePolicy(
    const TextGenerationMetadata& metadata,
    const sdx_generation_options_t* options,
    GenerationPolicy* out,
    std::string* error) {
  if (out == nullptr) return false;
  if (options == nullptr) {
    *out = metadataPolicy(metadata);
    return validatePolicy(*out, error);
  }
  if (!compatibleStructSize(options->struct_size, sizeof(*options))) {
    if (error != nullptr) {
      *error = "sdx_generation_options_t is smaller than this ABI requires";
    }
    return false;
  }

  GenerationPolicy result;
  result.maxNewTokens = options->max_new_tokens;
  result.minNewTokens = options->min_new_tokens;
  result.temperature = options->temperature;
  result.topK = options->top_k;
  result.topP = options->top_p;
  result.minP = options->min_p;
  result.repetitionPenalty =
      options->repetition_penalty <= 0.0 ? 1.0 : options->repetition_penalty;
  result.frequencyPenalty = options->frequency_penalty;
  result.presencePenalty = options->presence_penalty;
  result.typicalP = options->typical_p;
  result.xtcProbability = options->xtc_probability;
  result.xtcThreshold = options->xtc_threshold;
  result.seed = options->seed;
  if (!validatePolicy(result, error)) return false;
  *out = result;
  return true;
}

bool validateCallbacks(
    const sdx_generation_callbacks_t* callbacks,
    std::string* error) {
  if (callbacks == nullptr) return true;
  if (!compatibleStructSize(callbacks->struct_size, sizeof(*callbacks))) {
    if (error != nullptr) {
      *error = "sdx_generation_callbacks_t is smaller than this ABI requires";
    }
    return false;
  }
  return true;
}

TokenSampleConfig sampleConfig(
    const GenerationPolicy& policy,
    const TextGenerationMetadata& metadata,
    int generatedOffset) {
  TokenSampleConfig config;
  config.temperature = policy.temperature;
  config.topK = policy.topK;
  config.topP = policy.topP;
  config.minP = policy.minP;
  config.repPenalty = policy.repetitionPenalty;
  config.freqPenalty = policy.frequencyPenalty;
  config.presPenalty = policy.presencePenalty;
  config.minNewTokens = policy.minNewTokens;
  config.generatedTokenOffset = generatedOffset;
  config.stopTokenIds =
      metadata.eosIds.empty() ? nullptr : metadata.eosIds.data();
  config.stopTokenCount = static_cast<int>(metadata.eosIds.size());
  config.seed = policy.seed > 0
                    ? static_cast<LongType>(policy.seed) + generatedOffset
                    : 0;
  config.typicalP = policy.typicalP;
  config.xtcProbability = policy.xtcProbability;
  config.xtcThreshold = policy.xtcThreshold;
  return config;
}

std::unique_ptr<NDArray> historyArray(
    const std::vector<LongType>& history) {
  if (history.empty()) return nullptr;
  return std::unique_ptr<NDArray>(NDArrayFactory::create<LongType>(
      'c', {1, static_cast<LongType>(history.size())}, history,
      sd::LaunchContext::defaultContext()));
}

bool sampleFromLogits(
    NDArray* logits,
    int32_t requestedPosition,
    const std::vector<LongType>& history,
    const GenerationPolicy& policy,
    const TextGenerationMetadata& metadata,
    int generatedOffset,
    const sd::graph::GraphCompilationPolicy& compilationPolicy,
    LongType* outToken,
    std::string* error) {
  if (logits == nullptr || outToken == nullptr) {
    if (error != nullptr) *error = "generation graph did not produce logits";
    return false;
  }

  NDArray* logitsForSample = logits;
  std::unique_ptr<NDArray> slice;
  const int rank = logits->rankOf();
  if (rank == 3) {
    if (logits->sizeAt(0) != 1 || logits->sizeAt(1) <= 0 ||
        logits->sizeAt(2) <= 0) {
      if (error != nullptr) {
        *error = "logits must have shape [1, sequence, vocabulary]";
      }
      return false;
    }
    const LongType sequence = logits->sizeAt(1);
    const LongType position =
        sequence == 1 ? 0 : static_cast<LongType>(requestedPosition);
    if (position < 0 || position >= sequence) {
      if (error != nullptr) {
        *error = "requested logits position is outside the graph output";
      }
      return false;
    }
#if defined(SD_VULKAN)
    // Vulkan's token sampler (helpers/vulkan/token_sample.cpp) runs on
    // rank-2 [rows, vocab] rows; its asRank2 only promotes a rank-1 [vocab]
    // view to rank-2 [1, vocab] and does not squeeze a rank-3 one.
    // Both sliced dims here are already unit extents (batch=1, exactly one
    // sequence position), so passing keepUnitiesInShape=false squeezes this
    // down to a rank-1 [vocab] view instead of the rank-3 [1,1,vocab] view
    // CPU/CUDA keep below -- asRank2 then promotes it right back to
    // [1, vocab], so the effective logical shape sampled from is identical
    // on every backend; only the intermediate NDArray's rank differs.
    slice.reset((*logits)(
        std::vector<LongType>{
            0, 1, position, position + 1, 0, logits->sizeAt(2)},
        false));
#else
    slice.reset((*logits)(
        std::vector<LongType>{
            0, 1, position, position + 1, 0, logits->sizeAt(2)},
        true));
#endif
    logitsForSample = slice.get();
  } else if (rank == 2) {
    if (logits->sizeAt(0) != 1 || logits->sizeAt(1) <= 0) {
      if (error != nullptr) *error = "rank-2 logits must have shape [1, vocabulary]";
      return false;
    }
  } else if (rank == 1) {
    if (logits->sizeAt(0) <= 0) {
      if (error != nullptr) *error = "logits vocabulary cannot be empty";
      return false;
    }
  } else {
    if (error != nullptr) {
      *error = "only rank-1, rank-2, and rank-3 logits are supported";
    }
    return false;
  }

  // No logits-row host sync: every backend's tokenSamplePolicy reads the
  // buffer it owns (CPU host memory; CUDA and Vulkan sample on the device via
  // prepareSpecialUse), so the full [vocab] row never leaves the device. The
  // only per-step host transfer is readSampledTokenId's 8-byte readback.
  auto sampled = createArray({1}, DataType::INT64);
  TokenSampleConfig config =
      sampleConfig(policy, metadata, generatedOffset);
  // Only sampling penalties read the history.
  std::unique_ptr<NDArray> prior;
  if (sd::ops::helpers::tokenSamplePolicyReadsHistory(config)) {
    prior = historyArray(history);
  }
  TokenSampleResult result;
  sd::LaunchContext* launchContext = sd::LaunchContext::defaultContext();
  // One step submission, as in the native decode loop: the sampler stages and
  // the readback join one queue submit, flushed by the readback's single wait.
  sd::ops::helpers::DecodeSubmissionScope submissionScope(launchContext);
  sd::ops::helpers::tokenSamplePolicy(
      logitsForSample,
      sampled.get(),
      prior.get(),
      config,
      &result,
      launchContext,
      compilationPolicy);
  // The one unavoidable per-call host readback: 8 bytes, not a logits row.
  // Routed through decode_token_step.h so CPU/CUDA/Vulkan share one call
  // site instead of each needing their own syncToHost()-shaped idiom here.
  const LongType token = sd::ops::helpers::readSampledTokenId(sampled.get(), launchContext);
  // NO-CANDIDATE TERMINAL (token_sample_semantics.h), same contract as the
  // native autoregressive_decode readback check: token_sample yields V (the
  // vocabulary size) when every logit of the row is masked. Fail the step with
  // an explicit error before the id reaches commitToken (output, history,
  // callback) or the next fixed step's input_ids -> in-graph embedding gather,
  // which does not range-check under DSP.
  const LongType vocabulary = logits->sizeAt(rank - 1);
  if (token < 0 || token >= vocabulary) {
    if (error != nullptr) {
      std::string diag;
      if (token == vocabulary && logitsForSample != nullptr && logitsForSample->lengthOf() > 0) {
        logitsForSample->syncToHost();
        LongType nanCount = 0, negInfCount = 0, posInfCount = 0, finiteCount = 0;
        double minFin = std::numeric_limits<double>::infinity();
        double maxFin = -std::numeric_limits<double>::infinity();
        const LongType sampleLen = logitsForSample->lengthOf();
        for (LongType i = 0; i < sampleLen; ++i) {
          const double v = logitsForSample->e<double>(i);
          if (std::isnan(v)) ++nanCount;
          else if (std::isinf(v)) {
            if (v < 0) ++negInfCount;
            else ++posInfCount;
          } else {
            ++finiteCount;
            if (v < minFin) minFin = v;
            if (v > maxFin) maxFin = v;
          }
        }
        diag = " [logits dtype=" + sd::DataTypeUtils::asString(logitsForSample->dataType()) +
               " len=" + std::to_string(sampleLen) +
               " nan=" + std::to_string(nanCount) +
               " -inf=" + std::to_string(negInfCount) +
               " +inf=" + std::to_string(posInfCount) +
               " finite=" + std::to_string(finiteCount) +
               " min=" + std::to_string(minFin) +
               " max=" + std::to_string(maxFin) +
               " stopCount=" + std::to_string(config.stopTokenCount) + "]";
      }
      *error = "token_sample returned token " + std::to_string(token) +
               ", outside [0," + std::to_string(vocabulary) + "). " +
               (token == vocabulary
                    ? "Every logit in the row is masked (stop suppression or filters "
                      "left no valid candidate); generation cannot continue." + diag
                    : "The sampler produced an invalid token id.");
    }
    return false;
  }
  *outToken = token;
  return true;
}

bool copyPrefillKv(
    NDArray* source,
    int32_t cacheCapacity,
    DataType expectedType,
    std::unique_ptr<NDArray>* out,
    std::string* error) {
  if (source == nullptr || out == nullptr) {
    if (error != nullptr) *error = "prefill graph did not produce a KV tensor";
    return false;
  }
  if (source->rankOf() != 4 || source->sizeAt(0) != 1 ||
      source->sizeAt(1) <= 0 || source->sizeAt(2) <= 0 ||
      source->sizeAt(3) <= 0 || source->sizeAt(1) > cacheCapacity) {
    if (error != nullptr) {
      *error = "prefill KV tensor must use BSHD [1, sequence, heads, dim]";
    }
    return false;
  }
  if (source->dataType() != expectedType) {
    if (error != nullptr) {
      *error = "prefill KV tensor dtype does not match text-generation metadata";
    }
    return false;
  }

  source->syncToHost();
  std::unique_ptr<NDArray> contiguous;
  NDArray* copySource = source;
  if (source->ordering() != 'c' || source->ews() != 1) {
    contiguous.reset(source->dup('c'));
    copySource = contiguous.get();
  }

  auto destination = createArray(
      {1, static_cast<LongType>(cacheCapacity), source->sizeAt(2),
       source->sizeAt(3)},
      expectedType);
  assignScalar(destination.get(), 0.0);

  const size_t elementSize =
      sd::DataTypeUtils::sizeOfElement(expectedType);
  const uint64_t elements = static_cast<uint64_t>(copySource->lengthOf());
  if (elementSize != 0 &&
      elements > std::numeric_limits<size_t>::max() / elementSize) {
    if (error != nullptr) *error = "prefill KV tensor byte size overflow";
    return false;
  }
  const size_t bytes = static_cast<size_t>(elements) * elementSize;
  std::memcpy(destination->buffer(), copySource->buffer(), bytes);
  destination->tickWriteHost();
  *out = std::move(destination);
  return true;
}

bool validateRecurrentArray(
    NDArray* array,
    const TextGenerationRecurrentState& state,
    std::string* error) {
  if (array == nullptr) {
    if (error != nullptr) {
      *error = "recurrent state output is null: " + state.output;
    }
    return false;
  }
  if (array->dataType() != state.dataType) {
    if (error != nullptr) {
      *error = "recurrent state dtype does not match metadata: " + state.output;
    }
    return false;
  }
  if (array->rankOf() != static_cast<LongType>(state.shape.size())) {
    if (error != nullptr) {
      *error = "recurrent state rank does not match metadata: " + state.output;
    }
    return false;
  }
  for (size_t i = 0; i < state.shape.size(); ++i) {
    if (array->sizeAt(static_cast<int>(i)) !=
        static_cast<LongType>(state.shape[i])) {
      if (error != nullptr) {
        *error = "recurrent state shape does not match metadata: " + state.output;
      }
      return false;
    }
  }
  return true;
}

std::unique_ptr<NDArray> createRecurrentArray(
    const TextGenerationRecurrentState& state) {
  std::vector<LongType> shape(state.shape.begin(), state.shape.end());
  // createArray() returns a host-owned, zero-initialized buffer. Do not route
  // initialization through assign(), which can make an accelerator/device
  // buffer authoritative and leave the host pointer unavailable to the SDX
  // tensor-view ABI.
  return createArray(shape, state.dataType);
}

bool copyRecurrentArrayInto(
    NDArray* source,
    NDArray* destination,
    const TextGenerationRecurrentState& state,
    std::string* error) {
  if (!validateRecurrentArray(source, state, error) ||
      !validateRecurrentArray(destination, state, error)) {
    return false;
  }

  // Recurrent outputs can be returned by an accelerator segment with the
  // device copy authoritative. Materialize both sides at this context
  // boundary, then copy bytes explicitly so the next host-only tensor view
  // never observes a borrowed or null pointer.
  source->forceSyncToHost();
  destination->forceSyncToHost();

  const size_t elementSize =
      sd::DataTypeUtils::sizeOfElement(state.dataType);
  const uint64_t elements = static_cast<uint64_t>(source->lengthOf());
  if (elementSize != 0 &&
      elements > std::numeric_limits<size_t>::max() / elementSize) {
    if (error != nullptr) {
      *error = "recurrent state byte size overflow: " + state.output;
    }
    return false;
  }
  const size_t bytes = static_cast<size_t>(elements) * elementSize;

  auto* sourceData = source->dataBuffer();
  auto* destinationData = destination->dataBuffer();
  if (bytes > 0 && (sourceData == nullptr || destinationData == nullptr)) {
    if (error != nullptr) {
      *error = "recurrent state has no DataBuffer: " + state.output;
    }
    return false;
  }
  if (bytes > 0 && destination->buffer() == nullptr) {
    // Plan-owned recurrent inputs may be metadata-only placeholders. They
    // still need a real host allocation before being exposed to SDX.
    destinationData->allocatePrimary();
  }

  void* sourceBuffer = source->buffer();
  void* destinationBuffer = destination->buffer();
  if (bytes > 0 && (sourceBuffer == nullptr || destinationBuffer == nullptr)) {
    if (error != nullptr) {
      *error = "recurrent state has no host buffer: " + state.output;
    }
    return false;
  }
  if (bytes > 0 &&
      (sourceData->getLenInBytes() < bytes ||
       destinationData->getLenInBytes() < bytes)) {
    if (error != nullptr) {
      *error = "recurrent state DataBuffer is smaller than its shape: " +
               state.output;
    }
    return false;
  }

  if (bytes > 0) {
    std::memcpy(destinationBuffer, sourceBuffer, bytes);
    destination->tickWriteHost();
  }
  return true;
}

bool copyRecurrentArray(
    NDArray* source,
    const TextGenerationRecurrentState& state,
    std::unique_ptr<NDArray>* out,
    std::string* error) {
  auto destination = createRecurrentArray(state);
  if (!copyRecurrentArrayInto(source, destination.get(), state, error)) {
    return false;
  }

  *out = std::move(destination);
  return true;
}

}  // namespace

struct sdx_generation_session {
  sdx_model_t* model = nullptr;
  TextGenerationMetadata metadata;
  std::mutex mutex;
  std::atomic<bool> cancelRequested{false};

  sdx_context_t* decodeContext = nullptr;
  std::vector<NamedArray> decodeOwned;
  std::vector<NDArray*> decodePublic;

  std::vector<int> decodeKvPlanIndices;
  std::vector<NDArray*> decodeKvPlanArrays;
  std::vector<int> decodeGdnStatePlanIndices;
  std::vector<int> decodeGdnStateOutputIndices;
  std::vector<int> decodeConvStatePlanIndices;
  std::vector<int> decodeConvStateOutputIndices;
  int decodeInputIdsPlanIndex = -1;
  int decodeCausalMaskPlanIndex = -1;
  int decodePositionOffsetPlanIndex = -1;
  int decodeCachePositionPlanIndex = -1;
  int decodeActualSequenceLengthPlanIndex = -1;
  int decodeLogitsOutputIndex = -1;

  std::unique_ptr<NDArray> dummyEmbedding;
  std::unique_ptr<NDArray> dummyEmbeddingTable;

  bool hasPrompt = false;
  bool decodeReady = false;
  bool reachedEos = false;
  int32_t promptTokenCount = 0;
  int32_t cachePosition = 0;
  int32_t activeContextCapacity = 0;
  LongType lastToken = -1;
  int32_t totalGenerated = 0;
  std::vector<LongType> history;

  uint64_t lastPrefillNanos = 0;
  bool hasExecutionReport = false;
  sdx_execution_report_t lastExecutionReport{};

  // Artifact policy of the decode plan, captured once the plan is compiled and
  // threaded into every step's sampler. Fail-closed (precompiled-only, no
  // bundle) until then.
  sd::graph::GraphCompilationPolicy samplerCompilationPolicy{false, {}, {}};
};

namespace {

void destroyContext(sdx_context_t** context) {
  if (context != nullptr && *context != nullptr) {
    sdxDestroyContext(*context);
    *context = nullptr;
  }
}

void captureExecutionReport(
    sdx_generation_session_t* session,
    const sdx_context_t* context) {
  if (session == nullptr || context == nullptr) return;
  sdx_execution_report_t report{};
  report.struct_size = sizeof(report);
  if (sdxGetExecutionReport(context, &report) == SDX_STATUS_OK) {
    session->lastExecutionReport = report;
    session->hasExecutionReport = true;
  }
}

void destroyExecutionState(sdx_generation_session_t* session) {
  if (session == nullptr) return;
  destroyContext(&session->decodeContext);
  session->samplerCompilationPolicy = {false, {}, {}};
  session->decodeKvPlanArrays.clear();
  session->decodeKvPlanIndices.clear();
  session->decodeGdnStatePlanIndices.clear();
  session->decodeGdnStateOutputIndices.clear();
  session->decodeConvStatePlanIndices.clear();
  session->decodeConvStateOutputIndices.clear();
  session->decodePublic.clear();
  session->decodeOwned.clear();
  session->dummyEmbedding.reset();
  session->dummyEmbeddingTable.reset();
  session->decodeInputIdsPlanIndex = -1;
  session->decodeCausalMaskPlanIndex = -1;
  session->decodePositionOffsetPlanIndex = -1;
  session->decodeCachePositionPlanIndex = -1;
  session->decodeActualSequenceLengthPlanIndex = -1;
  session->decodeLogitsOutputIndex = -1;
  session->hasPrompt = false;
  session->decodeReady = false;
  session->reachedEos = false;
  session->promptTokenCount = 0;
  session->cachePosition = 0;
  session->lastToken = -1;
  session->totalGenerated = 0;
  session->history.clear();
  session->lastPrefillNanos = 0;
  session->hasExecutionReport = false;
  session->lastExecutionReport = {};
}

sdx_status_t fail(
    sdx_generation_session_t* session,
    sdx_status_t status,
    const std::string& message) {
  if (session != nullptr) {
    sd::dsp::runtime::detail::setModelError(session->model, message);
  }
  return status;
}

void clearError(sdx_generation_session_t* session) {
  if (session != nullptr) {
    sd::dsp::runtime::detail::setModelError(session->model, "");
  }
}

bool cancellationRequested(
    sdx_generation_session_t* session,
    const sdx_generation_callbacks_t* callbacks) {
  if (session == nullptr) return true;
  if (session->cancelRequested.load(std::memory_order_acquire)) return true;
  return callbacks != nullptr && callbacks->should_cancel != nullptr &&
         callbacks->should_cancel(callbacks->user_data) != 0;
}

void commitToken(
    sdx_generation_session_t* session,
    LongType token,
    const sdx_generation_callbacks_t* callbacks,
    int64_t* output,
    int32_t capacity,
    int32_t* count) {
  const int32_t index = *count;
  if (output != nullptr && index < capacity) output[index] = token;
  *count = index + 1;
  session->lastToken = token;
  session->totalGenerated++;
  session->history.push_back(token);
  if (isEos(session->metadata, token)) session->reachedEos = true;
  if (callbacks != nullptr && callbacks->on_token != nullptr) {
    callbacks->on_token(token, callbacks->user_data);
  }
}

void fillReport(
    sdx_generation_session_t* session,
    int32_t finishReason,
    int32_t generatedThisCall,
    uint64_t elapsed,
    uint64_t prefill,
    uint64_t decode,
    sdx_generation_report_t* outReport) {
  if (outReport == nullptr || session == nullptr) return;
  sdx_generation_report_t report{};
  report.struct_size = sizeof(report);
  report.finish_reason = finishReason;
  report.prompt_token_count = session->promptTokenCount;
  report.generated_token_count = generatedThisCall;
  report.total_generated_token_count = session->totalGenerated;
  report.context_position = session->cachePosition;
  report.elapsed_time_ns = elapsed;
  report.prefill_time_ns = prefill;
  report.decode_time_ns = decode;
  report.decode_tokens_per_second =
      decode == 0
          ? 0.0
          : static_cast<double>(generatedThisCall) * 1.0e9 /
                static_cast<double>(decode);
  report.backend_report_available = 0;
  report.requested_backend = static_cast<int32_t>(SDX_BACKEND_AUTO);
  report.applied_backend = static_cast<int32_t>(SDX_BACKEND_AUTO);
  report.backend_status_code = static_cast<int32_t>(SDX_STATUS_OK);
  report.used_fallback = -1;
  report.requested_gpu_target = static_cast<int32_t>(SDX_GPU_TARGET_AUTO);
  report.applied_gpu_target = static_cast<int32_t>(SDX_GPU_TARGET_AUTO);
  report.plan_phase = -1;
  report.execution_count = 0;

  // A route name or requested model option is not proof of execution. The
  // report is captured immediately after native execution and retained even
  // when the short-lived prefill context is destroyed before a one-token call
  // returns.
  if (session->hasExecutionReport) {
    const auto& execution = session->lastExecutionReport;
    report.backend_report_available = 1;
    report.requested_backend = execution.requested_backend;
    report.applied_backend = execution.applied_backend;
    report.backend_status_code = execution.status_code;
    report.used_fallback = execution.used_fallback;
    report.requested_gpu_target = execution.requested_gpu_target;
    report.applied_gpu_target = execution.applied_gpu_target;
    report.plan_phase = execution.plan_phase;
    report.execution_count = execution.execution_count;
  }

  size_t destinationSize = outReport->struct_size;
  if (destinationSize == 0) destinationSize = sizeof(report);
  std::memcpy(outReport, &report, std::min(destinationSize, sizeof(report)));
}

bool updateFixedStepInputs(
    sdx_generation_session_t* session,
    LongType token,
    int32_t position,
    std::string* error) {
  NDArray* inputIds = findNamed(session->decodeOwned, session->metadata.inputIds);
  NDArray* mask = findNamed(session->decodeOwned, session->metadata.causalMask);
  NDArray* positionOffset =
      findNamed(session->decodeOwned, session->metadata.positionOffset);
  NDArray* cachePosition =
      findNamed(session->decodeOwned, session->metadata.cachePosition);
  NDArray* actualLength =
      findNamed(session->decodeOwned, session->metadata.actualSequenceLength);
  if (inputIds == nullptr || mask == nullptr || positionOffset == nullptr ||
      cachePosition == nullptr || actualLength == nullptr || position < 0 ||
      position >= session->activeContextCapacity) {
    if (error != nullptr) *error = "fixed generation plan lost a mutable input";
    return false;
  }
  inputIds->p(0, token);
  mask->p(static_cast<LongType>(position), 0.0);
  positionOffset->p(0, static_cast<LongType>(position));
  cachePosition->p(0, static_cast<LongType>(position));
  actualLength->p(0, static_cast<LongType>(1));
  return true;
}

bool feedbackRecurrentState(
    sdx_generation_session_t* session,
    std::string* error) {
  const auto& recurrentStates = session->metadata.recurrentStates;
  if (recurrentStates.empty()) return true;

  struct CopyJob {
    const void* src = nullptr;
    void* dst = nullptr;
    size_t bytes = 0;
    NDArray* destination = nullptr;
  };
  std::vector<CopyJob> jobs;
  jobs.reserve(recurrentStates.size());
  size_t totalBytes = 0;

  for (const auto& state : recurrentStates) {
    const int inputIndex =
        sd::dsp::runtime::detail::contextPlanInputIndex(
            session->decodeContext, state.input);
    int32_t outputIndex = -1;
    if (inputIndex < 0 ||
        !outputIndexByName(session->decodeContext, state.output, &outputIndex)) {
      if (error != nullptr) {
        *error = "failed to resolve recurrent state feedback: " + state.input;
      }
      return false;
    }
    NDArray* source = sd::dsp::runtime::detail::contextOutputArray(
        session->decodeContext, outputIndex);
    NDArray* destination = sd::dsp::runtime::detail::contextPlanInputArray(
        session->decodeContext, inputIndex);
    if (!validateRecurrentArray(source, state, error) ||
        !validateRecurrentArray(destination, state, error)) {
      return false;
    }
    source->forceSyncToHost();
    destination->forceSyncToHost();

    const size_t elementSize =
        sd::DataTypeUtils::sizeOfElement(state.dataType);
    const uint64_t elements = static_cast<uint64_t>(source->lengthOf());
    if (elementSize != 0 &&
        elements > std::numeric_limits<size_t>::max() / elementSize) {
      if (error != nullptr) {
        *error = "recurrent state byte size overflow: " + state.output;
      }
      return false;
    }
    const size_t bytes = static_cast<size_t>(elements) * elementSize;
    if (bytes == 0) continue;

    auto* sourceData = source->dataBuffer();
    auto* destinationData = destination->dataBuffer();
    if (sourceData == nullptr || destinationData == nullptr) {
      if (error != nullptr) {
        *error = "recurrent state has no DataBuffer: " + state.output;
      }
      return false;
    }
    if (destination->buffer() == nullptr) {
      destinationData->allocatePrimary();
    }
    void* sourceBuffer = source->buffer();
    void* destinationBuffer = destination->buffer();
    if (sourceBuffer == nullptr || destinationBuffer == nullptr) {
      if (error != nullptr) {
        *error = "recurrent state has no host buffer: " + state.output;
      }
      return false;
    }
    if (sourceData->getLenInBytes() < bytes ||
        destinationData->getLenInBytes() < bytes) {
      if (error != nullptr) {
        *error = "recurrent state DataBuffer is smaller than its shape: " +
                 state.output;
      }
      return false;
    }
    jobs.push_back({sourceBuffer, destinationBuffer, bytes, destination});
    totalBytes += bytes;
  }

  if (jobs.empty()) return true;

  bool copiedInParallel = false;
  if (jobs.size() > 1 && totalBytes >= 65536) {
    struct FeedbackCopyCtx {
      const CopyJob* jobs;
      size_t count;
      std::atomic<size_t> nextIndex;
    } ctx{jobs.data(), jobs.size(), {0}};
    auto worker = +[](int /*tid*/, void* raw) {
      auto* c = static_cast<FeedbackCopyCtx*>(raw);
      for (;;) {
        const size_t idx = c->nextIndex.fetch_add(1, std::memory_order_relaxed);
        if (idx >= c->count) break;
        const auto& job = c->jobs[idx];
        std::memcpy(job.dst, job.src, job.bytes);
      }
    };
    const int numTasks = static_cast<int>(std::min<size_t>(jobs.size(), 5));
    copiedInParallel = sd::detail::tryRunCpuDecodeSpinTasks(numTasks, worker, &ctx);
  }
  if (!copiedInParallel) {
    for (const auto& job : jobs) {
      std::memcpy(job.dst, job.src, job.bytes);
    }
  }
  for (const auto& job : jobs) {
    job.destination->tickWriteHost();
  }
  return true;
}

sdx_status_t executeFixedStep(
    sdx_generation_session_t* session,
    LongType token,
    int32_t position,
    const GenerationPolicy* policy,
    LongType* sampledToken,
    std::string* error) {
  if (!updateFixedStepInputs(session, token, position, error)) {
    return SDX_STATUS_INVALID_ARGUMENT;
  }
  const sdx_status_t status = sd::dsp::runtime::detail::runOwnedArrays(
      session->decodeContext, session->decodePublic);
  if (status != SDX_STATUS_OK) {
    if (error != nullptr) {
      *error = sd::dsp::runtime::detail::contextError(session->decodeContext);
      if (error->empty()) {
        *error = "fixed generation step failed with status " +
                 std::to_string(static_cast<int>(status));
      }
    }
    return status;
  }
  captureExecutionReport(session, session->decodeContext);
  if (!feedbackRecurrentState(session, error)) {
    return SDX_STATUS_EXECUTION_FAILED;
  }
  if (policy != nullptr && sampledToken != nullptr) {
    NDArray* logits = sd::dsp::runtime::detail::contextOutputArray(
        session->decodeContext, session->decodeLogitsOutputIndex);
    if (!sampleFromLogits(
            logits, 0, session->history, *policy, session->metadata,
            session->totalGenerated, session->samplerCompilationPolicy,
            sampledToken, error)) {
      if (error != nullptr) {
        const auto* plan = sd::dsp::runtime::detail::contextPlan(session->decodeContext);
        if (plan != nullptr && plan->getSlots() != nullptr) {
          const auto* slots = plan->getSlots();
          const int numSlots = plan->getNumSlots();
          const auto& segments = plan->getSegments();
          std::string firstNanInfo = " [pos=" + std::to_string(position) + " numSlots=" + std::to_string(numSlots) +
                                     " numSegs=" + std::to_string(segments.size());
          int foundSlot = -1;
          int foundOut = -1;
          LongType foundNanCount = 0;
          LongType foundLen = 0;
          std::string foundOp;
          std::string foundDtype;
          std::string foundSegInfo = "no-seg";
          for (int s = 0; s < numSlots && foundSlot < 0; ++s) {
            const auto& slot = slots[s];
            for (int o = 0; o < slot.wiring.numOutputs && foundSlot < 0; ++o) {
              const int outIdx = slot.wiring.outputSlotIndices != nullptr ? slot.wiring.outputSlotIndices[o] : -1;
              if (outIdx < 0 || !plan->ownsSlotArray(outIdx)) continue;
              NDArray* arr = plan->getSlotOutputArray(outIdx);
              if (arr == nullptr || !sd::DataTypeUtils::isR(arr->dataType()) || arr->lengthOf() <= 0) continue;
              arr->syncToHost();
              const LongType len = arr->lengthOf();
              LongType nans = 0;
              for (LongType i = 0; i < len; ++i) {
                if (std::isnan(arr->e<double>(i))) ++nans;
              }
              if (nans > 0) {
                foundSlot = s;
                foundOut = o;
                foundNanCount = nans;
                foundLen = len;
                foundOp = slot.ident.opName;
                foundDtype = sd::DataTypeUtils::asString(arr->dataType());
                for (size_t segIdx = 0; segIdx < segments.size(); ++segIdx) {
                  const auto& seg = segments[segIdx];
                  if (s >= seg.def.startSlot && s <= seg.def.endSlot) {
                    foundSegInfo = "seg#" + std::to_string(segIdx) + "[" + std::to_string(seg.def.startSlot) + ".." +
                                   std::to_string(seg.def.endSlot) + "] backend=" +
                                   (seg.executedByBackend.empty() ? "<native>" : seg.executedByBackend);
                    break;
                  }
                }
              }
            }
          }
          if (foundSlot >= 0) {
            firstNanInfo += " firstNan=slot#" + std::to_string(foundSlot) + "(" + foundOp + ":out" +
                            std::to_string(foundOut) + " " + foundDtype + " " + std::to_string(foundNanCount) + "/" +
                            std::to_string(foundLen) + " " + foundSegInfo + ")";
          } else {
            firstNanInfo += " firstNan=none-in-owned-slots";
          }
          firstNanInfo += "]";
          *error += firstNanInfo;
        }
      }
      return SDX_STATUS_EXECUTION_FAILED;
    }
  }
  return SDX_STATUS_OK;
}

bool tryRunPrefillDirectPlan(
    sdx_generation_session_t* session,
    const int64_t* prompt,
    int32_t promptCount,
    const GenerationPolicy& policy,
    const sdx_generation_callbacks_t* callbacks,
    LongType* firstTokenOut,
    sdx_status_t* statusOut,
    std::string* error) {
  if (session == nullptr || !session->decodeReady || promptCount <= 0 ||
      promptCount > session->activeContextCapacity) {
    return false;
  }
  auto* plan = sd::dsp::runtime::detail::contextPlan(session->decodeContext);
  auto* extCtx = sd::dsp::runtime::detail::contextGraph(session->decodeContext);
  const int32_t numInputs = sd::dsp::runtime::detail::contextPlanInputCount(session->decodeContext);
  const int32_t numOutputs = sd::dsp::runtime::detail::contextOutputCount(session->decodeContext);
  if (plan == nullptr || extCtx == nullptr ||
      plan->getPlanPhase() != sd::graph::PlanPhase::REPLAYING ||
      numInputs <= 0 || numOutputs <= 0 ||
      session->decodeLogitsOutputIndex < 0 || session->decodeLogitsOutputIndex >= numOutputs) {
    return false;
  }

  NDArray* inputIds = sd::dsp::runtime::detail::contextPlanInputArray(
      session->decodeContext, session->decodeInputIdsPlanIndex);
  NDArray* mask = sd::dsp::runtime::detail::contextPlanInputArray(
      session->decodeContext, session->decodeCausalMaskPlanIndex);
  NDArray* positionOffset = sd::dsp::runtime::detail::contextPlanInputArray(
      session->decodeContext, session->decodePositionOffsetPlanIndex);
  NDArray* cachePosition = sd::dsp::runtime::detail::contextPlanInputArray(
      session->decodeContext, session->decodeCachePositionPlanIndex);
  NDArray* actualLength = sd::dsp::runtime::detail::contextPlanInputArray(
      session->decodeContext, session->decodeActualSequenceLengthPlanIndex);
  if (inputIds == nullptr || mask == nullptr || positionOffset == nullptr ||
      cachePosition == nullptr || actualLength == nullptr) {
    return false;
  }

  std::vector<NDArray*> extInputs(static_cast<size_t>(numInputs), nullptr);
  for (int32_t i = 0; i < numInputs; ++i) {
    extInputs[static_cast<size_t>(i)] = extCtx->array(i);
    if (extInputs[static_cast<size_t>(i)] == nullptr) return false;
  }

  struct RecurrentPair {
    int32_t inputIndex = -1;
    int32_t outputIndex = -1;
    size_t elementSize = 0;
    const TextGenerationRecurrentState* state = nullptr;
  };
  std::vector<RecurrentPair> recurrentPairs;
  recurrentPairs.reserve(session->metadata.recurrentStates.size());
  std::vector<bool> deliverOutputs(static_cast<size_t>(numOutputs), false);
  for (const auto& state : session->metadata.recurrentStates) {
    const int32_t inIdx =
        sd::dsp::runtime::detail::contextPlanInputIndex(session->decodeContext, state.input);
    int32_t outIdx = -1;
    if (inIdx < 0 || inIdx >= numInputs ||
        !outputIndexByName(session->decodeContext, state.output, &outIdx) ||
        outIdx < 0 || outIdx >= numOutputs) {
      return false;
    }
    recurrentPairs.push_back(RecurrentPair{
        inIdx, outIdx, sd::DataTypeUtils::sizeOfElement(state.dataType), &state});
    deliverOutputs[static_cast<size_t>(outIdx)] = true;
  }

  // Ensure the plan's causal mask starts completely masked before token 0.
  // resetFixedExecutionState resets decodeOwned's mask, which may be distinct from
  // the plan's bound input array until runOwnedArrays runs.
  assignScalar(mask, maskFillValue(session->metadata.maskDataType));
  mask->syncToDevice();

  std::vector<NDArray*> planOutputs(static_cast<size_t>(numOutputs), nullptr);
  void* stream = sd::graph::dspHasDeviceMemory()
                     ? sd::graph::dspGetExecutionStream()
                     : nullptr;

  struct DirectCopyJob {
    const void* src = nullptr;
    void* dst = nullptr;
    size_t bytes = 0;
    NDArray* destination = nullptr;
  };
  std::vector<DirectCopyJob> copyJobs;
  copyJobs.reserve(recurrentPairs.size());

  for (int32_t index = 0; index < promptCount; ++index) {
    if (cancellationRequested(session, callbacks)) break;
    const bool isLastToken = (index + 1 == promptCount);
    inputIds->p(0, static_cast<LongType>(prompt[index]));
    mask->p(static_cast<LongType>(index), 0.0);
    positionOffset->p(0, static_cast<LongType>(index));
    cachePosition->p(0, static_cast<LongType>(index));
    actualLength->p(0, static_cast<LongType>(1));
    inputIds->syncToDevice();
    mask->syncToDevice();
    positionOffset->syncToDevice();
    cachePosition->syncToDevice();
    actualLength->syncToDevice();

    deliverOutputs[static_cast<size_t>(session->decodeLogitsOutputIndex)] = isLastToken;
    sd::Status planStatus = plan->executeSteadyState(
        extInputs.data(), numInputs,
        planOutputs.data(), numOutputs,
        stream, &deliverOutputs);
    if (planStatus == sd::Status::BAD_ARGUMENTS) {
      planStatus = plan->execute(
          extInputs.data(), numInputs,
          planOutputs.data(), numOutputs,
          stream);
    }
    if (planStatus != sd::Status::OK) {
      if (error != nullptr) {
        *error = "direct prefill plan step failed at position " + std::to_string(index) +
                 " with status " + std::to_string(static_cast<int>(planStatus));
      }
      *statusOut = SDX_STATUS_EXECUTION_FAILED;
      return true;
    }

    if (!recurrentPairs.empty()) {
      copyJobs.clear();
      size_t totalBytes = 0;
      for (const auto& pair : recurrentPairs) {
        NDArray* source = planOutputs[static_cast<size_t>(pair.outputIndex)];
        NDArray* destination = extInputs[static_cast<size_t>(pair.inputIndex)];
        if (!validateRecurrentArray(source, *pair.state, error) ||
            !validateRecurrentArray(destination, *pair.state, error)) {
          *statusOut = SDX_STATUS_EXECUTION_FAILED;
          return true;
        }
        source->forceSyncToHost();
        destination->forceSyncToHost();
        const uint64_t elements = static_cast<uint64_t>(source->lengthOf());
        if (pair.elementSize != 0 &&
            elements > std::numeric_limits<size_t>::max() / pair.elementSize) {
          if (error != nullptr) {
            *error = "recurrent state byte size overflow: " + pair.state->output;
          }
          *statusOut = SDX_STATUS_EXECUTION_FAILED;
          return true;
        }
        const size_t bytes = static_cast<size_t>(elements) * pair.elementSize;
        if (bytes == 0) continue;
        auto* srcData = source->dataBuffer();
        auto* dstData = destination->dataBuffer();
        if (srcData == nullptr || dstData == nullptr) {
          if (error != nullptr) {
            *error = "recurrent state has no DataBuffer: " + pair.state->output;
          }
          *statusOut = SDX_STATUS_EXECUTION_FAILED;
          return true;
        }
        if (destination->buffer() == nullptr) {
          dstData->allocatePrimary();
        }
        void* srcBuf = source->buffer();
        void* dstBuf = destination->buffer();
        if (srcBuf == nullptr || dstBuf == nullptr ||
            srcData->getLenInBytes() < bytes || dstData->getLenInBytes() < bytes) {
          if (error != nullptr) {
            *error = "recurrent state buffer invalid during direct prefill: " + pair.state->output;
          }
          *statusOut = SDX_STATUS_EXECUTION_FAILED;
          return true;
        }
        copyJobs.push_back(DirectCopyJob{srcBuf, dstBuf, bytes, destination});
        totalBytes += bytes;
      }
      if (!copyJobs.empty()) {
        bool copiedInParallel = false;
        if (copyJobs.size() > 1 && totalBytes >= 65536) {
          struct DirectFeedbackCtx {
            const DirectCopyJob* jobs;
            size_t count;
            std::atomic<size_t> nextIndex;
          } fctx{copyJobs.data(), copyJobs.size(), {0}};
          auto worker = +[](int /*tid*/, void* raw) {
            auto* c = static_cast<DirectFeedbackCtx*>(raw);
            for (;;) {
              const size_t idx = c->nextIndex.fetch_add(1, std::memory_order_relaxed);
              if (idx >= c->count) break;
              const auto& job = c->jobs[idx];
              std::memcpy(job.dst, job.src, job.bytes);
            }
          };
          const int numTasks = static_cast<int>(std::min<size_t>(copyJobs.size(), 5));
          copiedInParallel = sd::detail::tryRunCpuDecodeSpinTasks(numTasks, worker, &fctx);
        }
        if (!copiedInParallel) {
          for (const auto& job : copyJobs) {
            std::memcpy(job.dst, job.src, job.bytes);
          }
        }
        for (const auto& job : copyJobs) {
          job.destination->tickWriteHost();
          job.destination->syncToDevice();
        }
      }
    }

    session->cachePosition = index + 1;

    if (isLastToken && firstTokenOut != nullptr) {
      NDArray* logits = planOutputs[static_cast<size_t>(session->decodeLogitsOutputIndex)];
      if (logits == nullptr) {
        logits = sd::dsp::runtime::detail::contextOutputArray(
            session->decodeContext, session->decodeLogitsOutputIndex);
      }
      if (!sampleFromLogits(
              logits, 0, session->history, policy, session->metadata,
              session->totalGenerated, session->samplerCompilationPolicy,
              firstTokenOut, error)) {
        *statusOut = SDX_STATUS_EXECUTION_FAILED;
        return true;
      }
    }
  }

  captureExecutionReport(session, session->decodeContext);
  if (NDArray* ownedMask = findNamed(session->decodeOwned, session->metadata.causalMask);
      ownedMask != nullptr && ownedMask != mask) {
    for (int32_t i = 0; i < session->cachePosition; ++i) {
      ownedMask->p(static_cast<LongType>(i), 0.0);
    }
  }
  *statusOut = SDX_STATUS_OK;
  return true;
}

sdx_status_t runPrefill(
    sdx_generation_session_t* session,
    const int64_t* prompt,
    int32_t promptCount,
    const GenerationPolicy& policy,
    const sdx_generation_callbacks_t* callbacks,
    int64_t* output,
    int32_t capacity,
    int32_t* count) {
  const auto start = Clock::now();
  DSP_DIAG(
      TIMING,
      "SDX_PHASE_BEGIN phase=prefill prompt_tokens=%d cache_capacity=%d",
      promptCount,
      session->activeContextCapacity);
  std::string error;
  LongType firstToken = -1;
  sdx_status_t directStatus = SDX_STATUS_OK;
  if (tryRunPrefillDirectPlan(
          session, prompt, promptCount, policy, callbacks, &firstToken,
          &directStatus, &error)) {
    if (directStatus != SDX_STATUS_OK) return fail(session, directStatus, error);
  } else {
    for (int32_t index = 0; index < promptCount; ++index) {
      if (cancellationRequested(session, callbacks)) break;
      const GenerationPolicy* samplePolicy =
          index + 1 == promptCount ? &policy : nullptr;
      LongType* sampleOutput = index + 1 == promptCount ? &firstToken : nullptr;
      const sdx_status_t status = executeFixedStep(
          session, static_cast<LongType>(prompt[index]), index,
          samplePolicy, sampleOutput, &error);
      if (status != SDX_STATUS_OK) return fail(session, status, error);
      session->cachePosition = index + 1;
    }
  }

  session->hasPrompt = true;
  session->promptTokenCount = promptCount;
  if (!cancellationRequested(session, callbacks) && firstToken >= 0) {
    commitToken(session, firstToken, callbacks, output, capacity, count);
  }
  session->lastPrefillNanos = elapsedNanos(start, Clock::now());
  DSP_DIAG(
      TIMING,
      "SDX_PHASE_END phase=prefill elapsed_us=%llu emitted_tokens=1",
      static_cast<unsigned long long>(session->lastPrefillNanos / 1000ULL));
  return SDX_STATUS_OK;
}

bool addDecodeInputs(
    sdx_generation_session_t* session,
    std::string* error) {
  const auto& metadata = session->metadata;
  if (!addNamed(
          &session->decodeOwned,
          metadata.inputIds,
          createArray({1, 1}, DataType::INT64),
          error)) {
    return false;
  }
  findNamed(session->decodeOwned, metadata.inputIds)
      ->p(0, session->lastToken);

  auto mask = createArray(
      {1, 1, 1, static_cast<LongType>(session->activeContextCapacity)},
      metadata.maskDataType);
  assignScalar(mask.get(), maskFillValue(metadata.maskDataType));
  for (int32_t i = 0; i <= session->cachePosition; ++i) {
    mask->p(static_cast<LongType>(i), 0.0);
  }

  if (!addNamed(
          &session->decodeOwned,
          metadata.causalMask,
          std::move(mask),
          error)) {
    return false;
  }
  if (!addNamed(
             &session->decodeOwned,
             metadata.positionOffset,
             createLongScalar(session->cachePosition),
             error) ||
      !addNamed(
             &session->decodeOwned,
             metadata.cachePosition,
             createLongScalar(session->cachePosition),
             error) ||
      !addNamed(
             &session->decodeOwned,
             metadata.actualSequenceLength,
             createLongScalar(1),
             error)) {
    return false;
  }

  auto addKvInputs = [&](const std::vector<std::string>& names,
                         const std::vector<std::vector<int64_t>>& templates)
      -> bool {
    if (!templates.empty() && names.size() != templates.size()) return false;
    for (size_t index = 0; index < names.size(); ++index) {
      std::vector<int64_t> declaredShape;
      const std::vector<int64_t>* shapeTemplate = nullptr;
      if (!templates.empty()) {
        shapeTemplate = &templates[index];
      } else if (sd::dsp::runtime::detail::modelVariableShape(
                     session->model, names[index], &declaredShape)) {
        shapeTemplate = &declaredShape;
      }
      if (shapeTemplate == nullptr || shapeTemplate->size() != 4 ||
          (*shapeTemplate)[2] <= 0 || (*shapeTemplate)[3] <= 0) {
        if (error != nullptr) {
          *error = "could not derive a BSHD KV shape from model input: " +
                   names[index];
        }
        return false;
      }
      std::vector<LongType> shape{
          1,
          static_cast<LongType>(session->activeContextCapacity),
          static_cast<LongType>((*shapeTemplate)[2]),
          static_cast<LongType>((*shapeTemplate)[3])};
      auto array = createArray(shape, metadata.kvDataType);
      assignScalar(array.get(), 0.0);
      if (!addNamed(&session->decodeOwned, names[index], std::move(array), error)) {
        return false;
      }
    }
    return true;
  };
  const bool derivedKvShapes =
      metadata.kvKeyShapes.empty() && metadata.kvValueShapes.empty();
  if (!addKvInputs(metadata.kvKeyInputs, metadata.kvKeyShapes) ||
      !addKvInputs(metadata.kvValueInputs, metadata.kvValueShapes)) {
    if (error != nullptr && error->empty()) {
      *error = "invalid fixed-capacity KV shape metadata";
    }
    return false;
  }
  if (derivedKvShapes) {
    DSP_DIAG(
        SHAPE,
        "FIXED_PLAN_KV_SHAPES_DERIVED source=flatgraph inputs=%d capacity=%d",
        static_cast<int>(metadata.kvKeyInputs.size() +
                         metadata.kvValueInputs.size()),
        session->activeContextCapacity);
  }
  for (const auto& state : metadata.recurrentStates) {
    auto array = createRecurrentArray(state);
    assignScalar(array.get(), 0.0);
    if (!addNamed(
            &session->decodeOwned, state.input, std::move(array), error)) {
      return false;
    }
  }
  // The graph's in-place recurrent commit flag: SDX commits recurrent state through
  // its outputs, so the flag stays 0 (the flagless behavior).
  if (!metadata.recurrentCommitFlag.empty() &&
      !addNamed(&session->decodeOwned, metadata.recurrentCommitFlag,
                std::unique_ptr<NDArray>(NDArrayFactory::create<int32_t>(
                    0, sd::LaunchContext::defaultContext())),
                error)) {
    return false;
  }
  return true;
}

bool resolveDecodePlanBindings(
    sdx_generation_session_t* session,
    std::string* error) {
  auto planIndex = [&](const std::string& name, int* out) -> bool {
    const int index =
        sd::dsp::runtime::detail::contextPlanInputIndex(
            session->decodeContext, name);
    if (index < 0) {
      if (error != nullptr) {
        *error = "decode plan is missing metadata input: " + name;
      }
      return false;
    }
    *out = index;
    return true;
  };

  if (!planIndex(
          session->metadata.inputIds,
          &session->decodeInputIdsPlanIndex) ||
      !planIndex(
          session->metadata.causalMask,
          &session->decodeCausalMaskPlanIndex) ||
      !planIndex(
          session->metadata.positionOffset,
          &session->decodePositionOffsetPlanIndex) ||
      !planIndex(
          session->metadata.cachePosition,
          &session->decodeCachePositionPlanIndex) ||
      !planIndex(
          session->metadata.actualSequenceLength,
          &session->decodeActualSequenceLengthPlanIndex)) {
    return false;
  }

  session->decodeKvPlanIndices.clear();
  for (const auto& name : session->metadata.kvKeyInputs) {
    int index = -1;
    if (!planIndex(name, &index)) return false;
    session->decodeKvPlanIndices.push_back(index);
  }
  for (const auto& name : session->metadata.kvValueInputs) {
    int index = -1;
    if (!planIndex(name, &index)) return false;
    session->decodeKvPlanIndices.push_back(index);
  }

  session->decodeKvPlanArrays.clear();
  for (int index : session->decodeKvPlanIndices) {
    NDArray* array =
        sd::dsp::runtime::detail::contextPlanInputArray(
            session->decodeContext, index);
    if (array == nullptr) {
      if (error != nullptr) {
        *error = "decode plan did not retain a KV input binding";
      }
      return false;
    }
    session->decodeKvPlanArrays.push_back(array);
  }

  session->decodeGdnStatePlanIndices.clear();
  session->decodeGdnStateOutputIndices.clear();
  session->decodeConvStatePlanIndices.clear();
  session->decodeConvStateOutputIndices.clear();
  for (const auto& state : session->metadata.recurrentStates) {
    int inputIndex = -1;
    int32_t outputIndex = -1;
    if (!planIndex(state.input, &inputIndex)) return false;
    if (!outputIndexByName(
            session->decodeContext, state.output, &outputIndex)) {
      if (error != nullptr) {
        *error = "decode recurrent output is absent from the compiled graph: " +
                 state.output;
      }
      return false;
    }
    if (state.kind == TextGenerationRecurrentStateKind::GDN) {
      session->decodeGdnStatePlanIndices.push_back(inputIndex);
      session->decodeGdnStateOutputIndices.push_back(outputIndex);
    } else {
      session->decodeConvStatePlanIndices.push_back(inputIndex);
      session->decodeConvStateOutputIndices.push_back(outputIndex);
    }
  }

  if (!outputIndexByName(
          session->decodeContext,
          session->metadata.logits,
          &session->decodeLogitsOutputIndex)) {
    if (error != nullptr) {
      *error = "decode logits output is absent from the compiled graph";
    }
    return false;
  }
  return true;
}

bool resetFixedExecutionState(
    sdx_generation_session_t* session, std::string* error) {
  if (session == nullptr) {
    if (error != nullptr) *error = "fixed execution session is null";
    return false;
  }
  NDArray* inputIds = findNamed(session->decodeOwned, session->metadata.inputIds);
  NDArray* mask = findNamed(session->decodeOwned, session->metadata.causalMask);
  NDArray* positionOffset =
      findNamed(session->decodeOwned, session->metadata.positionOffset);
  NDArray* cachePosition =
      findNamed(session->decodeOwned, session->metadata.cachePosition);
  NDArray* actualLength =
      findNamed(session->decodeOwned, session->metadata.actualSequenceLength);
  if (inputIds == nullptr || mask == nullptr || positionOffset == nullptr ||
      cachePosition == nullptr || actualLength == nullptr) {
    if (error != nullptr) {
      *error = "fixed execution reset is missing a required public input";
    }
    return false;
  }
  inputIds->p(0, session->metadata.padId);
  assignScalar(mask, maskFillValue(session->metadata.maskDataType));
  positionOffset->p(0, 0);
  cachePosition->p(0, 0);
  actualLength->p(0, 1);

  auto resetPlanInput = [&](const std::string& name) -> bool {
    const int index = sd::dsp::runtime::detail::contextPlanInputIndex(
        session->decodeContext, name);
    NDArray* array = index >= 0
                         ? sd::dsp::runtime::detail::contextPlanInputArray(
                               session->decodeContext, index)
                         : nullptr;
    if (array == nullptr) array = findNamed(session->decodeOwned, name);
    if (array == nullptr) {
      if (error != nullptr) {
        *error = "fixed execution reset could not resolve input: " + name;
      }
      return false;
    }
    assignScalar(array, 0.0);
    return true;
  };

  for (const auto& name : session->metadata.kvKeyInputs) {
    if (!resetPlanInput(name)) return false;
  }
  for (const auto& name : session->metadata.kvValueInputs) {
    if (!resetPlanInput(name)) return false;
  }
  for (const auto& state : session->metadata.recurrentStates) {
    if (!resetPlanInput(state.input)) return false;
  }

  session->hasPrompt = false;
  session->reachedEos = false;
  session->promptTokenCount = 0;
  session->cachePosition = 0;
  session->lastToken = -1;
  session->totalGenerated = 0;
  session->history.clear();
  session->lastPrefillNanos = 0;
  session->hasExecutionReport = false;
  session->lastExecutionReport = {};
  return true;
}

sdx_status_t initializeFixedPlan(sdx_generation_session_t* session) {
  if (session == nullptr || session->activeContextCapacity < 2) {
    return SDX_STATUS_INVALID_ARGUMENT;
  }
  std::string error;
  if (!addDecodeInputs(session, &error)) {
    return fail(session, SDX_STATUS_INVALID_ARGUMENT, error);
  }
  std::vector<std::string> outputNames{session->metadata.logits};
  for (const auto& state : session->metadata.recurrentStates) {
    outputNames.push_back(state.output);
  }
  sdx_status_t status = createBoundContext(
      session->model,
      outputNames,
      &session->decodeContext);
  if (status != SDX_STATUS_OK) return status;
  if (!orderPublicInputs(
          session->decodeContext,
          session->decodeOwned,
          &session->decodePublic,
          &error)) {
    return fail(session, SDX_STATUS_INVALID_ARGUMENT, error);
  }

  int32_t publicIndex = -1;
  const std::vector<std::string> placeholderNames{
      session->metadata.inputIds,
      session->metadata.causalMask,
      session->metadata.positionOffset,
      session->metadata.cachePosition,
      session->metadata.actualSequenceLength};
  for (const auto& name : placeholderNames) {
    if (!inputIndexByName(session->decodeContext, name, &publicIndex)) {
      return fail(
          session,
          SDX_STATUS_INVALID_ARGUMENT,
          "decode graph is missing public input: " + name);
    }
    status = sdxMarkInputPlaceholder(session->decodeContext, publicIndex);
    if (status != SDX_STATUS_OK) return status;
  }
  for (const auto& name : session->metadata.kvKeyInputs) {
    if (!inputIndexByName(session->decodeContext, name, &publicIndex)) {
      return fail(
          session,
          SDX_STATUS_INVALID_ARGUMENT,
          "decode graph is missing KV input: " + name);
    }
    status = sdxMarkInputVariable(session->decodeContext, publicIndex);
    if (status != SDX_STATUS_OK) return status;
  }
  for (const auto& name : session->metadata.kvValueInputs) {
    if (!inputIndexByName(session->decodeContext, name, &publicIndex)) {
      return fail(
          session,
          SDX_STATUS_INVALID_ARGUMENT,
          "decode graph is missing KV input: " + name);
    }
    status = sdxMarkInputVariable(session->decodeContext, publicIndex);
    if (status != SDX_STATUS_OK) return status;
  }
  for (const auto& state : session->metadata.recurrentStates) {
    if (!inputIndexByName(
            session->decodeContext, state.input, &publicIndex)) {
      return fail(
          session,
          SDX_STATUS_INVALID_ARGUMENT,
          "decode graph is missing recurrent state input: " + state.input);
    }
    status = sdxMarkInputVariable(session->decodeContext, publicIndex);
    if (status != SDX_STATUS_OK) return status;
  }

  DSP_DIAG(
      COMPILE,
      "SDX_FIXED_PLAN_INIT capacity=%d public_inputs=%zu",
      session->activeContextCapacity, session->decodePublic.size());
  const LongType warmupToken = session->metadata.bosId >= 0
                                   ? session->metadata.bosId
                                   : session->metadata.padId;
  status = executeFixedStep(
      session, warmupToken, 0, nullptr, nullptr, &error);
  if (status != SDX_STATUS_OK) return fail(session, status, error);
  status = sd::dsp::runtime::detail::precompileBoundContext(
      session->decodeContext);
  if (status != SDX_STATUS_OK) {
    return fail(session, status, "fixed generation plan precompile failed");
  }
  {
    const auto* plan =
        sd::dsp::runtime::detail::contextPlan(session->decodeContext);
    if (plan == nullptr) {
      return fail(session, SDX_STATUS_EXECUTION_FAILED,
                  "fixed generation plan is unavailable after precompile");
    }
    session->samplerCompilationPolicy = {plan->isRuntimeCompilationAllowed(),
                                         plan->getRuntimeArtifactDirectory(),
                                         {}};
  }
  int convergencePasses = 0;
  while ((!session->hasExecutionReport ||
          session->lastExecutionReport.plan_phase != 2) &&
         convergencePasses < kMaxFixedPlanConvergencePasses) {
    // Lifecycle convergence must replay the same logical input state. Feeding
    // recurrent outputs back across synthetic warmup passes advances a fake
    // token sequence, changes calibrated activation ranges, and forces direct
    // NNAPI artifacts to surrender ownership one segment at a time. Reset the
    // fixed buffers in place before every pass so pointer stability is measured
    // without semantic state drift; real prefill starts from this same state.
    if (!resetFixedExecutionState(session, &error)) {
      return fail(session, SDX_STATUS_EXECUTION_FAILED, error);
    }
    status = executeFixedStep(
        session, warmupToken, 0, nullptr, nullptr, &error);
    if (status != SDX_STATUS_OK) return fail(session, status, error);
    ++convergencePasses;
    DSP_DIAG(
        COMPILE,
        "SDX_FIXED_PLAN_CONVERGENCE pass=%d/%d plan_phase=%d execution_count=%d",
        convergencePasses, kMaxFixedPlanConvergencePasses,
        session->hasExecutionReport
            ? session->lastExecutionReport.plan_phase
            : -1,
        session->hasExecutionReport
            ? session->lastExecutionReport.execution_count
            : -1);
  }
  if (!resolveDecodePlanBindings(session, &error)) {
    return fail(session, SDX_STATUS_EXECUTION_FAILED, error);
  }
  if (!session->hasExecutionReport ||
      session->lastExecutionReport.plan_phase != 2) {
    const int32_t finalPhase = session->hasExecutionReport
                                   ? session->lastExecutionReport.plan_phase
                                   : -1;
    std::string diag;
    const auto* plan =
        sd::dsp::runtime::detail::contextPlan(session->decodeContext);
    if (plan != nullptr) {
      const auto& segments = plan->getSegments();
      int directSegs = 0;
      int replaySegs = 0;
      int capturableSegs = 0;
      int frozenSegs = 0;
      int unsealedSegs = 0;
      int needsRefreshSegs = 0;
      int failedSegs = 0;
      std::string firstBlocker;
      std::string firstNonCapturable;
      for (size_t si = 0; si < segments.size(); ++si) {
        const auto& seg = segments[si];
        if (seg.def.allFrozenConstants) {
          ++frozenSegs;
          continue;
        }
        if (seg.def.isCapturable) ++capturableSegs;
        if (seg.exec.compilationFailed) ++failedSegs;
        if (seg.exec.outcome == sd::graph::SegmentExecOutcome::DIRECT_COMPILED) {
          ++directSegs;
        } else if (seg.exec.outcome == sd::graph::SegmentExecOutcome::GRAPH_REPLAY) {
          ++replaySegs;
        }
        const bool blocks = seg.def.isCapturable && !seg.exec.compilationFailed;
        const bool unsealed = blocks && !seg.exec.segPhase.isSealed();
        const bool staleEmulated =
            blocks &&
            seg.def.selectedBackend == sd::graph::SelectedBackend::EMULATED_REPLAY &&
            seg.exec.needsArgRefresh();
        if (unsealed) ++unsealedSegs;
        if (staleEmulated) ++needsRefreshSegs;
        auto describeSeg = [&]() {
          return "seg#" + std::to_string(si) + "[" +
                 std::to_string(seg.def.startSlot) + ".." +
                 std::to_string(seg.def.endSlot) + "] backend=" +
                 std::to_string(static_cast<int>(seg.def.selectedBackend)) +
                 " capturable=" + std::to_string(seg.def.isCapturable ? 1 : 0) +
                 " phase=" + seg.exec.displayPhaseName() + " outcome=" +
                 std::to_string(static_cast<int>(seg.exec.outcome)) +
                 " needsRefresh=" + std::to_string(seg.exec.needsArgRefresh() ? 1 : 0) +
                 " execCount=" + std::to_string(seg.exec.executionCount) +
                 " compiledBy=" +
                 (seg.exec.compiledByBackend.empty() ? "<none>"
                                                     : seg.exec.compiledByBackend);
        };
        if (firstBlocker.empty() && (unsealed || staleEmulated)) {
          firstBlocker = describeSeg();
        } else if (firstNonCapturable.empty() && !seg.def.isCapturable) {
          firstNonCapturable = describeSeg();
        }
      }
      diag = " [pointersStable=" +
             std::to_string(plan->arePointersStable() ? 1 : 0) +
             " segs=" + std::to_string(segments.size()) +
             " capturable=" + std::to_string(capturableSegs) +
             " frozen=" + std::to_string(frozenSegs) +
             " direct=" + std::to_string(directSegs) +
             " replay=" + std::to_string(replaySegs) +
             " unsealed=" + std::to_string(unsealedSegs) +
             " needsRefresh=" + std::to_string(needsRefreshSegs) +
             " failed=" + std::to_string(failedSegs);
      if (!firstBlocker.empty()) {
        diag += " firstBlocker=" + firstBlocker;
      } else if (capturableSegs == 0 && !firstNonCapturable.empty()) {
        diag += " firstNonCapturable=" + firstNonCapturable;
      }
      diag += "]";
    }
    return fail(
        session, SDX_STATUS_EXECUTION_FAILED,
        "fixed generation plan did not reach REPLAYING during session load after " +
            std::to_string(convergencePasses) + " convergence passes (phase=" +
            std::to_string(finalPhase) + ")" + diag);
  }

  session->dummyEmbedding =
      createArray({1, 1, 1}, DataType::FLOAT32);
  session->dummyEmbeddingTable =
      createArray({1, 1}, DataType::FLOAT32);
  assignScalar(session->dummyEmbedding.get(), 0.0);
  assignScalar(session->dummyEmbeddingTable.get(), 0.0);

  const int32_t loadExecutionCount =
      session->lastExecutionReport.execution_count;
  session->decodeReady = true;
  if (!resetFixedExecutionState(session, &error)) {
    return fail(session, SDX_STATUS_EXECUTION_FAILED, error);
  }
  session->decodeReady = true;
  size_t readySegs = 0;
  int readyDirectSegs = 0;
  int readyReplaySegs = 0;
  if (const auto* readyPlan =
          sd::dsp::runtime::detail::contextPlan(session->decodeContext)) {
    const auto& segs = readyPlan->getSegments();
    readySegs = segs.size();
    for (const auto& seg : segs) {
      if (seg.def.allFrozenConstants) continue;
      if (seg.exec.outcome == sd::graph::SegmentExecOutcome::DIRECT_COMPILED) {
        ++readyDirectSegs;
      } else if (seg.exec.outcome == sd::graph::SegmentExecOutcome::GRAPH_REPLAY) {
        ++readyReplaySegs;
      }
    }
  }
  DSP_DIAG(
      COMPILE,
      "SDX_FIXED_PLAN_READY capacity=%d plan_phase=2 execution_count=%d segs=%zu direct=%d replay=%d",
      session->activeContextCapacity,
      loadExecutionCount,
      readySegs,
      readyDirectSegs,
      readyReplaySegs);
#if defined(SD_VULKAN) && defined(HAVE_VULKAN) && HAVE_VULKAN
  // Fixed decode plan is sealed in REPLAYING; drop compile-time RowDispatch/MLIR
  // caches and return any empty VulkanMemoryPool slabs to the OS immediately.
  sd::graph::vulkanSegmentRecorderTrimCompileCaches();
  const int vulkanDevId = sd::graph::VulkanDeviceManager::currentDeviceId();
  if (vulkanDevId >= 0) {
    sd::graph::VulkanMemoryPool::getInstance().trim(vulkanDevId);
  }
#endif
  return SDX_STATUS_OK;
}

struct NativeCallbackState {
  sdx_generation_session_t* session = nullptr;
  const sdx_generation_callbacks_t* callbacks = nullptr;
  int64_t* output = nullptr;
  int32_t capacity = 0;
  int32_t* count = nullptr;
};

void nativeTokenCallback(LongType token, void* userData) {
  auto* state = static_cast<NativeCallbackState*>(userData);
  commitToken(
      state->session,
      token,
      state->callbacks,
      state->output,
      state->capacity,
      state->count);
}

bool nativeCancelCallback(void* userData) {
  auto* state = static_cast<NativeCallbackState*>(userData);
  return cancellationRequested(state->session, state->callbacks);
}

sdx_status_t runNativeDecode(
    sdx_generation_session_t* session,
    int32_t requestedTokens,
    const GenerationPolicy& policy,
    const sdx_generation_callbacks_t* callbacks,
    int64_t* output,
    int32_t capacity,
    int32_t* count,
    uint64_t* decodeNanos) {
  if (requestedTokens <= 0) return SDX_STATUS_OK;
  const int32_t remainingContext =
      session->activeContextCapacity - session->cachePosition;
  const int32_t steps = std::min(requestedTokens, remainingContext);
  if (steps <= 0) return SDX_STATUS_OK;

  NDArray* inputIds =
      sd::dsp::runtime::detail::contextPlanInputArray(
          session->decodeContext, session->decodeInputIdsPlanIndex);
  NDArray* mask =
      sd::dsp::runtime::detail::contextPlanInputArray(
          session->decodeContext, session->decodeCausalMaskPlanIndex);
  NDArray* positionOffset =
      sd::dsp::runtime::detail::contextPlanInputArray(
          session->decodeContext, session->decodePositionOffsetPlanIndex);
  NDArray* cachePosition =
      sd::dsp::runtime::detail::contextPlanInputArray(
          session->decodeContext, session->decodeCachePositionPlanIndex);
  NDArray* actualLength =
      sd::dsp::runtime::detail::contextPlanInputArray(
          session->decodeContext,
          session->decodeActualSequenceLengthPlanIndex);
  if (inputIds == nullptr || mask == nullptr || positionOffset == nullptr ||
      cachePosition == nullptr || actualLength == nullptr) {
    return fail(
        session,
        SDX_STATUS_EXECUTION_FAILED,
        "decode plan lost a mutable input binding");
  }

  inputIds->p(0, session->lastToken);
  positionOffset->p(0, static_cast<LongType>(session->cachePosition));
  cachePosition->p(0, static_cast<LongType>(session->cachePosition));
  actualLength->p(0, static_cast<LongType>(1));
  inputIds->syncToDevice();
  positionOffset->syncToDevice();
  cachePosition->syncToDevice();
  actualLength->syncToDevice();

  auto generated =
      createArray({static_cast<LongType>(steps)}, DataType::INT64);
  auto tokenCount = createArray({1}, DataType::INT64);
  auto timing = createArray({10}, DataType::FLOAT32);
  assignScalar(tokenCount.get(), 0.0);
  assignScalar(timing.get(), 0.0);

  AutoregressiveDecodeConfig config{};
  config.planHandle =
      sd::dsp::runtime::detail::contextPlan(session->decodeContext);
  config.planExternalInputs = nullptr;
  config.numPlanExternalInputs =
      sd::dsp::runtime::detail::contextPlanInputCount(
          session->decodeContext);
  config.planOutputs = nullptr;
  config.numPlanOutputs =
      sd::dsp::runtime::detail::contextOutputCount(
          session->decodeContext);
  config.extInputContext =
      sd::dsp::runtime::detail::contextGraph(session->decodeContext);
  config.embeddingsExtIdx = -1;
  config.maskExtIdx = -1;
  config.causalMaskExtIdx = session->decodeCausalMaskPlanIndex;
  config.posIdsExtIdx = -1;
  config.inputIdsExtIdx = session->decodeInputIdsPlanIndex;
  config.logitsOutputIdx = session->decodeLogitsOutputIndex;
  config.kvInputExtIndices =
      session->decodeKvPlanIndices.empty()
          ? nullptr
          : session->decodeKvPlanIndices.data();
  config.kvOutputIndices = nullptr;
  config.positionOffsetExtIdx = session->decodePositionOffsetPlanIndex;
  config.cachePositionExtIdx = session->decodeCachePositionPlanIndex;
  config.actualSequenceLengthExtIdx =
      session->decodeActualSequenceLengthPlanIndex;
  config.planOwnsKvScatter = true;
  config.gdnStateExtIndices =
      session->decodeGdnStatePlanIndices.empty()
          ? nullptr
          : session->decodeGdnStatePlanIndices.data();
  config.gdnStateOutputIndices =
      session->decodeGdnStateOutputIndices.empty()
          ? nullptr
          : session->decodeGdnStateOutputIndices.data();
  config.numGdnStatePairs =
      static_cast<int>(session->decodeGdnStatePlanIndices.size());
  config.convStateExtIndices =
      session->decodeConvStatePlanIndices.empty()
          ? nullptr
          : session->decodeConvStatePlanIndices.data();
  config.convStateOutputIndices =
      session->decodeConvStateOutputIndices.empty()
          ? nullptr
          : session->decodeConvStateOutputIndices.data();
  config.numConvStatePairs =
      static_cast<int>(session->decodeConvStatePlanIndices.size());
  config.sampleConfig =
      sampleConfig(
          policy, session->metadata, session->totalGenerated);

  NativeCallbackState callbackState{
      session, callbacks, output, capacity, count};
  config.tokenCallback = nativeTokenCallback;
  config.cancelCallback = nativeCancelCallback;
  config.callbackUserData = &callbackState;

  const auto start = Clock::now();
  const int32_t before = *count;
  const std::vector<std::vector<int>> stopTokenSequences;
  const std::vector<int> stopTokenHistory;
  DSP_DIAG(
      TIMING,
      "SDX_PHASE_BEGIN phase=native_decode steps=%d cache_position=%d cache_capacity=%d",
      steps,
      session->cachePosition,
      session->activeContextCapacity);
  try {
    sd::ops::helpers::autoregressiveDecode(
        session->dummyEmbedding.get(),
        session->dummyEmbeddingTable.get(),
        inputIds,
        mask,
        nullptr,
        session->decodeKvPlanArrays.empty()
            ? nullptr
            : session->decodeKvPlanArrays.data(),
        static_cast<int>(session->metadata.kvKeyInputs.size()),
        generated.get(),
        tokenCount.get(),
        timing.get(),
        steps,
        session->cachePosition,
        session->metadata.eosIds,
        stopTokenSequences,
        stopTokenHistory,
        policy.temperature,
        policy.topK,
        policy.topP,
        policy.repetitionPenalty,
        sd::LaunchContext::defaultContext(),
        &config);
  } catch (const std::exception& e) {
    safeSetErrorContext(1, e.what());
    session->cachePosition += *count - before;
    return fail(
        session,
        SDX_STATUS_EXECUTION_FAILED,
        std::string("native autoregressive decode failed: ") + e.what());
  } catch (...) {
    safeSetErrorContext(1, "native autoregressive decode failed");
    session->cachePosition += *count - before;
    return fail(
        session,
        SDX_STATUS_EXECUTION_FAILED,
        "native autoregressive decode failed");
  }

  tokenCount->syncToHost();
  const int32_t emitted =
      static_cast<int32_t>(tokenCount->e<LongType>(0));
  if (emitted != *count - before) {
    return fail(
        session,
        SDX_STATUS_EXECUTION_FAILED,
        "native decode callback count does not match token count");
  }
  session->cachePosition += emitted;
  const uint64_t nativeDecodeNanos = elapsedNanos(start, Clock::now());
  if (decodeNanos != nullptr) {
    *decodeNanos += nativeDecodeNanos;
  }
  DSP_DIAG(
      TIMING,
      "SDX_PHASE_END phase=native_decode elapsed_us=%llu emitted_tokens=%d",
      static_cast<unsigned long long>(nativeDecodeNanos / 1000ULL),
      emitted);
  return SDX_STATUS_OK;
}

int32_t finishReason(
    sdx_generation_session_t* session,
    const sdx_generation_callbacks_t* callbacks,
    int32_t generatedThisCall,
    int32_t requested) {
  if (session->reachedEos) return SDX_GENERATION_FINISH_EOS;
  if (cancellationRequested(session, callbacks)) {
    return SDX_GENERATION_FINISH_CANCELLED;
  }
  if (session->cachePosition >= session->activeContextCapacity &&
      generatedThisCall < requested) {
    return SDX_GENERATION_FINISH_CONTEXT_LIMIT;
  }
  return generatedThisCall >= requested
             ? SDX_GENERATION_FINISH_MAX_TOKENS
             : SDX_GENERATION_FINISH_NONE;
}

sdx_status_t validateCall(
    sdx_generation_session_t* session,
    const GenerationPolicy& policy,
    const sdx_generation_callbacks_t* callbacks,
    int64_t* output,
    int32_t capacity,
    int32_t* count,
    sdx_generation_report_t* report) {
  if (session == nullptr || count == nullptr || capacity < 0) {
    return SDX_STATUS_INVALID_ARGUMENT;
  }
  std::string error;
  if (!validateCallbacks(callbacks, &error)) {
    return fail(session, SDX_STATUS_INCOMPATIBLE_ABI, error);
  }
  if (output != nullptr && capacity < policy.maxNewTokens) {
    return fail(
        session,
        SDX_STATUS_INVALID_ARGUMENT,
        "out_capacity must be at least max_new_tokens");
  }
  if (report != nullptr &&
      report->struct_size != 0 &&
      report->struct_size < sizeof(uint32_t)) {
    return fail(
        session,
        SDX_STATUS_INCOMPATIBLE_ABI,
        "sdx_generation_report_t is smaller than this ABI requires");
  }
  *count = 0;
  return SDX_STATUS_OK;
}

sdx_status_t continueLocked(
    sdx_generation_session_t* session,
    const GenerationPolicy& policy,
    const sdx_generation_callbacks_t* callbacks,
    int64_t* output,
    int32_t capacity,
    int32_t* count,
    sdx_generation_report_t* report,
    bool fromGenerate) {
  const auto callStart = Clock::now();
  uint64_t prefillNanos = fromGenerate ? session->lastPrefillNanos : 0;
  uint64_t decodeNanos = 0;

  if (!session->hasPrompt) {
    return fail(
        session,
        SDX_STATUS_INVALID_ARGUMENT,
        "generation continuation requires a prior prompt");
  }

  if (!session->reachedEos &&
      !cancellationRequested(session, callbacks) &&
      *count < policy.maxNewTokens &&
      session->cachePosition < session->activeContextCapacity) {
    sdx_status_t status = runNativeDecode(
        session,
        policy.maxNewTokens - *count,
        policy,
        callbacks,
        output,
        capacity,
        count,
        &decodeNanos);
    if (status != SDX_STATUS_OK) return status;
  }

  const int32_t reason =
      finishReason(
          session, callbacks, *count, policy.maxNewTokens);
  fillReport(
      session,
      reason,
      *count,
      elapsedNanos(callStart, Clock::now()) + prefillNanos,
      prefillNanos,
      decodeNanos,
      report);
  clearError(session);
  return SDX_STATUS_OK;
}

#if defined(__ANDROID__)
int32_t clampDefaultAndroidContextCapacity(
    const sdx_generation_session_t* session,
    int32_t candidate) {
  if (session == nullptr || candidate <= 2) return candidate;

  int32_t maxDefaultCap = 2048;
  if (const char* envMax = std::getenv("ND4J_SDX_ANDROID_DEFAULT_MAX_CONTEXT");
      envMax != nullptr && envMax[0] != '\0') {
    char* end = nullptr;
    const long parsed = std::strtol(envMax, &end, 10);
    if (end != envMax && parsed >= 2 &&
        parsed <= static_cast<long>(std::numeric_limits<int32_t>::max())) {
      maxDefaultCap = static_cast<int32_t>(parsed);
    }
  }

  uint64_t kvBudgetBytes = 64ULL * 1024ULL * 1024ULL;
  if (const char* envBudget = std::getenv("ND4J_SDX_ANDROID_KV_BUDGET_MB");
      envBudget != nullptr && envBudget[0] != '\0') {
    char* end = nullptr;
    const long parsed = std::strtol(envBudget, &end, 10);
    if (end != envBudget && parsed >= 8 && parsed <= 4096) {
      kvBudgetBytes = static_cast<uint64_t>(parsed) * 1024ULL * 1024ULL;
    }
  }

  const auto& metadata = session->metadata;
  const uint64_t kvElemBytes =
      static_cast<uint64_t>(sd::DataTypeUtils::sizeOfElement(metadata.kvDataType));
  uint64_t bytesPerToken =
      static_cast<uint64_t>(sd::DataTypeUtils::sizeOfElement(metadata.maskDataType));

  auto accumulateKvBytes = [&](const std::vector<std::string>& names,
                               const std::vector<std::vector<int64_t>>& templates) {
    if (kvElemBytes == 0) return;
    for (size_t i = 0; i < names.size(); ++i) {
      std::vector<int64_t> declaredShape;
      const std::vector<int64_t>* shape = nullptr;
      if (i < templates.size()) {
        shape = &templates[i];
      } else if (sd::dsp::runtime::detail::modelVariableShape(
                     session->model, names[i], &declaredShape)) {
        shape = &declaredShape;
      }
      if (shape != nullptr && shape->size() == 4 &&
          (*shape)[2] > 0 && (*shape)[3] > 0) {
        const uint64_t heads = static_cast<uint64_t>((*shape)[2]);
        const uint64_t headDim = static_cast<uint64_t>((*shape)[3]);
        bytesPerToken += heads * headDim * kvElemBytes;
      }
    }
  };
  accumulateKvBytes(metadata.kvKeyInputs, metadata.kvKeyShapes);
  accumulateKvBytes(metadata.kvValueInputs, metadata.kvValueShapes);

  int32_t clamped = std::min(candidate, maxDefaultCap);
  if (bytesPerToken > 0) {
    const uint64_t budgetCap = kvBudgetBytes / bytesPerToken;
    const int32_t floorCap = std::min(clamped, 256);
    if (budgetCap < static_cast<uint64_t>(clamped)) {
      clamped = std::max(floorCap, static_cast<int32_t>(budgetCap));
    }
  }
  clamped = std::max<int32_t>(2, std::min(candidate, clamped));
  if (clamped != candidate) {
    DSP_DIAG(
        COMPILE,
        "SDX_ANDROID_DEFAULT_CONTEXT_CAP raw=%d clamped=%d kv_bytes_per_token=%llu budget_mb=%llu",
        candidate, clamped, static_cast<unsigned long long>(bytesPerToken),
        static_cast<unsigned long long>(kvBudgetBytes / (1024ULL * 1024ULL)));
  }
  return clamped;
}
#endif

}  // namespace

extern "C" {

SDX_API sdx_status_t sdxCreateGenerationSession(
    sdx_model_t* model,
    const sdx_generation_session_options_t* options,
    sdx_generation_session_t** outSession) {
  if (model == nullptr || outSession == nullptr) {
    return SDX_STATUS_INVALID_ARGUMENT;
  }
  *outSession = nullptr;
  if (options != nullptr &&
      !compatibleStructSize(options->struct_size, sizeof(*options))) {
    sd::dsp::runtime::detail::setModelError(
        model,
        "sdx_generation_session_options_t is smaller than this ABI requires");
    return SDX_STATUS_INCOMPATIBLE_ABI;
  }

  const char* metadataPath = sdxGetTextGenerationConfigPath(model);
  if (metadataPath == nullptr || metadataPath[0] == '\0') {
    sd::dsp::runtime::detail::setModelError(
        model,
        "bundle does not declare a text-generation metadata asset");
    return SDX_STATUS_UNSUPPORTED;
  }

  std::unique_ptr<sdx_generation_session_t> session(
      new (std::nothrow) sdx_generation_session_t());
  if (session == nullptr) {
    sd::dsp::runtime::detail::setModelError(
        model, "failed to allocate generation session");
    return SDX_STATUS_EXECUTION_FAILED;
  }
  session->model = model;

  std::string error;
  if (!sd::dsp::runtime::detail::loadTextGenerationMetadata(
          metadataPath, &session->metadata, &error)) {
    sd::dsp::runtime::detail::setModelError(model, error);
    return SDX_STATUS_UNSUPPORTED;
  }
  const int32_t requestedCapacity =
      options == nullptr ? 0 : options->fixed_context_capacity;
  if (requestedCapacity < 0) {
    sd::dsp::runtime::detail::setModelError(
        model, "fixed_context_capacity must not be negative");
    return SDX_STATUS_INVALID_ARGUMENT;
  }
  session->activeContextCapacity = std::min(
      session->metadata.contextLength - 1,
      requestedCapacity > 0
          ? requestedCapacity
          : session->metadata.maxPrefillLength);
#if defined(__ANDROID__)
  // Mobile providers with fixedTextContextCapacity == 0 (e.g. Android Vulkan)
  // inherit the raw model context_length (up to 262144 for Qwen3.5), which
  // would preallocate 3-6+ GiB of fixed KV cache tensors on UMA and trigger an
  // immediate Android LMKD OOM kill during LOAD_MODEL_BUNDLE.
  if (requestedCapacity == 0 && session->activeContextCapacity >= 2) {
    session->activeContextCapacity = clampDefaultAndroidContextCapacity(
        session.get(), session->activeContextCapacity);
  }
#endif
  if (session->activeContextCapacity < 2) {
    sd::dsp::runtime::detail::setModelError(
        model, "fixed generation context capacity must be at least 2");
    return SDX_STATUS_UNSUPPORTED;
  }
  const sdx_status_t initializeStatus = initializeFixedPlan(session.get());
  if (initializeStatus != SDX_STATUS_OK) {
    destroyExecutionState(session.get());
    return initializeStatus;
  }
  sd::dsp::runtime::detail::setModelError(model, "");
  *outSession = session.release();
  return SDX_STATUS_OK;
}

SDX_API int32_t sdxGetGenerationContextCapacity(
    const sdx_generation_session_t* session) {
  return session == nullptr ? -1 : session->activeContextCapacity;
}

SDX_API void sdxDestroyGenerationSession(
    sdx_generation_session_t* session) {
  if (session == nullptr) return;
  {
    std::lock_guard<std::mutex> lock(session->mutex);
    destroyExecutionState(session);
  }
  delete session;
}

SDX_API sdx_status_t sdxResetGenerationSession(
    sdx_generation_session_t* session) {
  if (session == nullptr) return SDX_STATUS_INVALID_ARGUMENT;
  std::lock_guard<std::mutex> lock(session->mutex);
  std::string error;
  if (!resetFixedExecutionState(session, &error)) {
    return fail(session, SDX_STATUS_EXECUTION_FAILED, error);
  }
  session->decodeReady = true;
  session->cancelRequested.store(false, std::memory_order_release);
  clearError(session);
  return SDX_STATUS_OK;
}

SDX_API void sdxCancelGeneration(
    sdx_generation_session_t* session) {
  if (session != nullptr) {
    session->cancelRequested.store(true, std::memory_order_release);
  }
}

SDX_API sdx_status_t sdxGenerationGenerate(
    sdx_generation_session_t* session,
    const int64_t* promptTokenIds,
    int32_t numPromptTokens,
    const sdx_generation_options_t* options,
    const sdx_generation_callbacks_t* callbacks,
    int64_t* outTokenIds,
    int32_t outCapacity,
    int32_t* outCount,
    sdx_generation_report_t* outReport) {
  if (session == nullptr || promptTokenIds == nullptr ||
      numPromptTokens <= 0) {
    return session == nullptr
               ? SDX_STATUS_INVALID_ARGUMENT
               : fail(
                     session,
                     SDX_STATUS_INVALID_ARGUMENT,
                     "promptTokenIds must not be empty");
  }

  GenerationPolicy policy;
  std::string error;
  if (!resolvePolicy(session->metadata, options, &policy, &error)) {
    return fail(session, SDX_STATUS_INVALID_ARGUMENT, error);
  }

  std::lock_guard<std::mutex> lock(session->mutex);
  const int32_t effectivePromptCount = std::min(
      numPromptTokens, session->activeContextCapacity - 1);
  const int32_t droppedPromptTokens =
      numPromptTokens - effectivePromptCount;
  const int64_t* effectivePrompt =
      promptTokenIds + droppedPromptTokens;
  const int32_t remainingContext =
      session->activeContextCapacity - effectivePromptCount;
  // Physical buffer capacity is a ceiling, not a replacement for the request budget.
  policy.maxNewTokens = std::min(policy.maxNewTokens, remainingContext);
  policy.minNewTokens = std::min(policy.minNewTokens, policy.maxNewTokens);
  sdx_status_t status = validateCall(
      session,
      policy,
      callbacks,
      outTokenIds,
      outCapacity,
      outCount,
      outReport);
  if (status != SDX_STATUS_OK) return status;

  if (!resetFixedExecutionState(session, &error)) {
    return fail(session, SDX_STATUS_EXECUTION_FAILED, error);
  }
  session->decodeReady = true;
  session->cancelRequested.store(false, std::memory_order_release);
  DSP_DIAG(
      TIMING,
      "SDX_FIXED_CONTEXT prompt_tokens=%d effective_prompt_tokens=%d dropped_prompt_tokens=%d generation_capacity=%d active=%d model_context=%d",
      numPromptTokens,
      effectivePromptCount,
      droppedPromptTokens,
      policy.maxNewTokens,
      session->activeContextCapacity,
      session->metadata.contextLength);
  session->history.reserve(static_cast<size_t>(session->activeContextCapacity));
  for (int32_t i = 0; i < effectivePromptCount; ++i) {
    session->history.push_back(
        static_cast<LongType>(effectivePrompt[i]));
  }

  const auto callStart = Clock::now();
  status = runPrefill(
      session,
      effectivePrompt,
      effectivePromptCount,
      policy,
      callbacks,
      outTokenIds,
      outCapacity,
      outCount);
  if (status != SDX_STATUS_OK) return status;

  if (session->reachedEos ||
      cancellationRequested(session, callbacks) ||
      *outCount >= policy.maxNewTokens) {
    const int32_t reason =
        finishReason(
            session, callbacks, *outCount, policy.maxNewTokens);
    fillReport(
        session,
        reason,
        *outCount,
        elapsedNanos(callStart, Clock::now()),
        session->lastPrefillNanos,
        0,
        outReport);
    clearError(session);
    return SDX_STATUS_OK;
  }

  return continueLocked(
      session,
      policy,
      callbacks,
      outTokenIds,
      outCapacity,
      outCount,
      outReport,
      true);
}

SDX_API sdx_status_t sdxGenerationContinue(
    sdx_generation_session_t* session,
    const sdx_generation_options_t* options,
    const sdx_generation_callbacks_t* callbacks,
    int64_t* outTokenIds,
    int32_t outCapacity,
    int32_t* outCount,
    sdx_generation_report_t* outReport) {
  if (session == nullptr) return SDX_STATUS_INVALID_ARGUMENT;

  GenerationPolicy policy;
  std::string error;
  if (!resolvePolicy(session->metadata, options, &policy, &error)) {
    return fail(session, SDX_STATUS_INVALID_ARGUMENT, error);
  }

  std::lock_guard<std::mutex> lock(session->mutex);
  const int32_t remainingContext = std::max(
      0, session->activeContextCapacity - session->cachePosition);
  // Physical buffer capacity is a ceiling, not a replacement for the request budget.
  policy.maxNewTokens = std::min(policy.maxNewTokens, remainingContext);
  policy.minNewTokens = std::min(policy.minNewTokens, policy.maxNewTokens);
  sdx_status_t status = validateCall(
      session,
      policy,
      callbacks,
      outTokenIds,
      outCapacity,
      outCount,
      outReport);
  if (status != SDX_STATUS_OK) return status;
  session->cancelRequested.store(false, std::memory_order_release);
  return continueLocked(
      session,
      policy,
      callbacks,
      outTokenIds,
      outCapacity,
      outCount,
      outReport,
      false);
}

}  // extern "C"
