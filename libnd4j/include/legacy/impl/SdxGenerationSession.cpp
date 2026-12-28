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
#include <helpers/ContentDigest.h>
#include <ops/declarable/helpers/autoregressive_decode.h>
#include <ops/declarable/helpers/decode_token_step.h>
#include <ops/declarable/helpers/sampling_penalties.h>
#include <ops/declarable/helpers/token_sample.h>
#include <system/common.h>
#if defined(SD_VULKAN) && defined(HAVE_VULKAN) && HAVE_VULKAN
#include <execution/vulkan/VulkanExecutionStream.h>
#include <execution/vulkan/VulkanLaunchContext.h>
#include <graph/Context.h>
#include <graph/vulkan/VulkanDeviceContext.h>
#include <graph/vulkan/VulkanDeviceManager.h>
#include <graph/vulkan/VulkanEagerExecutor.h>
#include <graph/vulkan/VulkanMemoryPool.h>
#include <ops/declarable/headers/nn.h>
#endif

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <new>
#include <set>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

#if defined(__has_include)
#if __has_include(<filesystem>)
#include <filesystem>
#define SDX_SESSION_HAS_FILESYSTEM 1
#else
#define SDX_SESSION_HAS_FILESYSTEM 0
#endif
#else
#define SDX_SESSION_HAS_FILESYSTEM 0
#endif

#if defined(__APPLE__)
#include <TargetConditionals.h>
#if defined(TARGET_OS_IPHONE) && TARGET_OS_IPHONE
#define SDX_SESSION_IS_IOS 1
#if defined(__has_include) && __has_include(<os/proc.h>)
#include <os/proc.h>
#define SDX_SESSION_HAS_OS_PROC 1
#else
#define SDX_SESSION_HAS_OS_PROC 0
#endif
#else
#define SDX_SESSION_IS_IOS 0
#define SDX_SESSION_HAS_OS_PROC 0
#endif
#else
#define SDX_SESSION_IS_IOS 0
#define SDX_SESSION_HAS_OS_PROC 0
#endif

#if defined(__ANDROID__) || SDX_SESSION_IS_IOS
#define SDX_SESSION_IS_MOBILE 1
#else
#define SDX_SESSION_IS_MOBILE 0
#endif

#if !defined(_WIN32)
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace sd {
namespace detail {
bool tryRunCpuDecodeSpinTasks(int numTasks, void (*fn)(int, void*), void* ctx);
}  // namespace detail
#if defined(SD_VULKAN) && defined(HAVE_VULKAN) && HAVE_VULKAN
namespace graph {
SD_LIB_HIDDEN void vulkanSegmentRecorderTrimCompileCaches();

struct VulkanBatchedD2DCopyItem {
  void* dstSpecial = nullptr;
  void* srcSpecial = nullptr;
  uint64_t bytes = 0;
  uint64_t dstOffset = 0;
  uint64_t srcOffset = 0;
  uint64_t cachedEpoch = 0;
  uint64_t cachedDstVkBuf = 0;
  uint64_t cachedDstBaseOff = 0;
  uint64_t cachedDstLogicalSize = 0;
  uint64_t cachedSrcVkBuf = 0;
  uint64_t cachedSrcBaseOff = 0;
  uint64_t cachedSrcLogicalSize = 0;
  int cachedDeviceId = -1;
};

extern bool vulkanEnqueueSameDeviceD2DBatch(VulkanExecutionStream* stream,
                                            VulkanBatchedD2DCopyItem* items,
                                            size_t count);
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
  if (array == nullptr || array->isEmpty()) return;
  auto* db = array->getDataBuffer();
  const size_t n = static_cast<size_t>(array->lengthOf());
  if (!array->isView() && !array->isS() && db != nullptr && n == db->getNumElements()) {
    if (value == 0.0) {
      if (db->special() != nullptr) {
        // Direct device fill (vkCmdFillBuffer / cudaMemsetAsync) — avoids
        // allocating a temporary scalar NDArray and launching an eager assign op.
        array->nullify();
        return;
      }
      if (db->primary() != nullptr) {
        std::memset(db->primary(), 0, n * array->sizeOfT());
        array->tickWriteHost();
        return;
      }
    } else if (array->ews() == 1 && array->offset() == 0) {
      // Host-direct fill for contiguous non-zero buffers (e.g., causal masks),
      // avoiding temporary scalar NDArray allocation, eager shader launch, and
      // any subsequent D2H sync when callers unmask prefix positions on host.
      const DataType dt = array->dataType();
      if (dt == DataType::FLOAT32 || dt == DataType::HALF || dt == DataType::BFLOAT16 ||
          dt == DataType::DOUBLE) {
        if (db->primary() == nullptr) db->allocatePrimary();
        void* hostPtr = db->primary();
        if (hostPtr != nullptr) {
          switch (dt) {
            case DataType::FLOAT32:
              std::fill_n(static_cast<float*>(hostPtr), n, static_cast<float>(value));
              break;
            case DataType::HALF:
              std::fill_n(static_cast<float16*>(hostPtr), n, static_cast<float16>(value));
              break;
            case DataType::BFLOAT16:
              std::fill_n(static_cast<bfloat16*>(hostPtr), n, static_cast<bfloat16>(value));
              break;
            case DataType::DOUBLE:
              std::fill_n(static_cast<double*>(hostPtr), n, value);
              break;
            default:
              break;
          }
          array->tickWriteHost();
          return;
        }
      }
    }
  }
  array->assign(value);
}

// Host-direct element write without forcing an immediate syncToDevice()
// round-trip on Vulkan. The subsequent plan->executeSteadyState() /
// performPreReplaySync() uploads host-dirty scalars directly from primary()
// into the plan's staging replica (inside the step's single deferred batch)
// or syncs via prepareSpecialUse() on non-staged/warmup paths.
void writeHostInt64ElementNoSync(NDArray* array, LongType index, LongType value) {
  if (array == nullptr || array->isEmpty()) return;
  auto* db = array->getDataBuffer();
  const LongType len = array->lengthOf();
  if (!array->isView() && db != nullptr && array->offset() == 0 && array->ews() == 1 &&
      index >= 0 && index < len) {
    const DataType dt = array->dataType();
    if (dt == DataType::INT64 || dt == DataType::INT32) {
      if (len > 1 && !db->isPrimaryActual() && db->isSpecialActual()) {
        array->syncToHost();
      }
      if (db->primary() == nullptr) db->allocatePrimary();
      void* hostPtr = db->primary();
      if (hostPtr != nullptr) {
        if (dt == DataType::INT64) {
          static_cast<LongType*>(hostPtr)[index] = value;
        } else {
          static_cast<int32_t*>(hostPtr)[index] = static_cast<int32_t>(value);
        }
        array->tickWriteHost();
        return;
      }
    }
  }
  array->p(index, value);
}

void writeHostZeroElementNoSync(NDArray* array, LongType index) {
  if (array == nullptr || array->isEmpty()) return;
  auto* db = array->getDataBuffer();
  const LongType len = array->lengthOf();
  if (!array->isView() && db != nullptr && array->offset() == 0 && array->ews() == 1 &&
      index >= 0 && index < len) {
    const DataType dt = array->dataType();
    if (dt == DataType::FLOAT32 || dt == DataType::HALF || dt == DataType::BFLOAT16 ||
        dt == DataType::DOUBLE) {
      if (len > 1 && !db->isPrimaryActual() && db->isSpecialActual()) {
        array->syncToHost();
      }
      if (db->primary() == nullptr) db->allocatePrimary();
      void* hostPtr = db->primary();
      if (hostPtr != nullptr) {
        switch (dt) {
          case DataType::FLOAT32:
            static_cast<float*>(hostPtr)[index] = 0.0f;
            break;
          case DataType::HALF:
            static_cast<uint16_t*>(hostPtr)[index] = 0;
            break;
          case DataType::BFLOAT16:
            static_cast<uint16_t*>(hostPtr)[index] = 0;
            break;
          case DataType::DOUBLE:
            static_cast<double*>(hostPtr)[index] = 0.0;
            break;
          default:
            break;
        }
        array->tickWriteHost();
        return;
      }
    }
  }
  array->p(index, 0.0);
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
    std::string* error,
    std::unique_ptr<sd::ops::helpers::DecodeTokenSampler>* cachedSampler = nullptr,
    sd::graph::GraphCompilationPolicy* cachedSamplerPolicy = nullptr) {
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
  // Reuse the session's persistent DecodeTokenSampler when available (Vulkan /
  // CUDA) so prefill, stepDecode, and sampler prewarm replay cached parallel
  // GPU greedy/sampled handles instead of rebuilding eager RowDispatch graphs
  // via VulkanEagerExecutor::execute on every prompt.
  LongType token = -1;
  bool sampledViaCached = false;
  if (cachedSampler != nullptr && cachedSamplerPolicy != nullptr) {
    const bool policyChanged =
        (*cachedSampler) == nullptr ||
        cachedSamplerPolicy->runtimeCompilationAllowed != compilationPolicy.runtimeCompilationAllowed ||
        cachedSamplerPolicy->runtimeArtifactDirectory != compilationPolicy.runtimeArtifactDirectory ||
        cachedSamplerPolicy->artifactOutputDirectory != compilationPolicy.artifactOutputDirectory;
    if (policyChanged) {
      *cachedSampler = sd::ops::helpers::createDecodeTokenSampler(launchContext, compilationPolicy);
      *cachedSamplerPolicy = compilationPolicy;
    }
    if (*cachedSampler != nullptr) {
      try {
        sd::ops::helpers::DecodeSubmissionScope submissionScope(launchContext);
        token = (*cachedSampler)->sample(
            logitsForSample,
            prior.get(),
            config,
            static_cast<LongType>(generatedOffset),
            &result);
        sampledViaCached = true;
      } catch (const std::exception&) {
        // Fall back cleanly to tokenSamplePolicy (e.g. >kDecodeSamplerHistoryCapacity
        // history or NO-CANDIDATE terminal so the rich diagnostic block below runs).
        token = -1;
        sampledViaCached = false;
      }
    }
  }
  std::unique_ptr<NDArray> sampled;
  if (!sampledViaCached) {
    sampled = createArray({1}, DataType::INT64);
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
    token = sd::ops::helpers::readSampledTokenId(sampled.get(), launchContext);
  }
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
        const bool wasDevActual = logitsForSample->isActualOnDeviceSide();
        const bool wasHostActual = logitsForSample->isActualOnHostSide();
        const LongType logitsOffset = logitsForSample->offset();
        const LongType logitsLastStride =
            logitsForSample->rankOf() > 0 ? logitsForSample->stridesOf()[logitsForSample->rankOf() - 1] : 0;
        logitsForSample->syncToHost();
        LongType nanCount = 0, negInfCount = 0, posInfCount = 0, finiteCount = 0;
        LongType hostArgMax = -1;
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
            if (v > maxFin) {
              maxFin = v;
              hostArgMax = i;
            }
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
               " hostArgMax=" + std::to_string(hostArgMax) +
               " stopCount=" + std::to_string(config.stopTokenCount) +
               " cfg(t=" + std::to_string(config.temperature) +
               " k=" + std::to_string(config.topK) +
               " p=" + std::to_string(config.topP) +
               " mp=" + std::to_string(config.minP) +
               " rep=" + std::to_string(config.repPenalty) +
               " typ=" + std::to_string(config.typicalP) +
               " xtc=" + std::to_string(config.xtcProbability) +
               " minNew=" + std::to_string(config.minNewTokens) +
               " genOff=" + std::to_string(config.generatedTokenOffset) +
               " seed=" + std::to_string(config.seed) + ")" +
               " arr(r=" + std::to_string(logitsForSample->rankOf()) +
               " off=" + std::to_string(logitsOffset) +
               " st=" + std::to_string(logitsLastStride) +
               " dev=" + std::to_string(wasDevActual ? 1 : 0) +
               " host=" + std::to_string(wasHostActual ? 1 : 0) + ")";
#if defined(SD_VULKAN) && defined(HAVE_VULKAN) && HAVE_VULKAN
        if (auto* vkCtx = sd::graph::VulkanDeviceContext::existingContext(launchContext->getDeviceID())) {
          const auto& c = vkCtx->caps();
          char vkBuf[384];
          unsigned memFlags = 0;
          int memHostVis = -1;
          sd::graph::VulkanAllocRecord sRec;
          if (sampled != nullptr && sampled->specialBuffer() != nullptr &&
              sd::graph::VulkanMemoryPool::getInstance().queryRecord(sampled->specialBuffer(), sRec)) {
            memFlags = static_cast<unsigned>(sRec.memoryPropertyFlags);
            memHostVis = sRec.hostVisible ? 1 : 0;
          }
          std::snprintf(
              vkBuf, sizeof(vkBuf),
              " vk(api=%u.%u uma=%d fp16=%d fp64=%d i64=%d bda=%d sg=%u sgs=0x%x wg=%u smem=%u dn=0x%x hwdn=0x%x hwops=0x%x sz=0x%x mem=0x%x hv=%d jit=%d)",
              VK_API_VERSION_MAJOR(c.apiVersion), VK_API_VERSION_MINOR(c.apiVersion),
              c.uma ? 1 : 0, c.fp16 ? 1 : 0, c.fp64 ? 1 : 0, c.int64 ? 1 : 0,
              c.bufferDeviceAddress ? 1 : 0, c.subgroupSize, c.subgroupSupportedOperations,
              c.maxComputeWorkGroupInvocations, c.maxComputeSharedMemorySize,
              static_cast<unsigned>(c.denormPreserveMask),
              static_cast<unsigned>(c.hardwareDenormPreserveMask),
              static_cast<unsigned>(c.hardwareDenormPreserveOps),
              static_cast<unsigned>(c.signedZeroInfNanPreserveMask),
              memFlags, memHostVis,
              compilationPolicy.runtimeCompilationAllowed ? 1 : 0);
          diag += vkBuf;
        }
#endif
        const bool allSuppressedByStops =
            config.minNewTokens > config.generatedTokenOffset && config.stopTokenCount >= vocabulary;
        if (finiteCount > 0 && !allSuppressedByStops) {
          auto runProbe = [&](const char* label, NDArray* srcLogits, TokenSampleConfig pCfg) {
            try {
              auto pOut = createArray({1}, DataType::INT64);
              TokenSampleResult pRes;
              sd::ops::helpers::tokenSamplePolicy(
                  srcLogits, pOut.get(), nullptr, pCfg, &pRes, launchContext, compilationPolicy);
              const LongType pid = sd::ops::helpers::readSampledTokenId(pOut.get(), launchContext);
              diag += std::string(" ") + label + "=" + std::to_string(pid);
            } catch (const std::exception& ex) {
              diag += std::string(" ") + label + "=ERR(" + ex.what() + ")";
            }
          };
          TokenSampleConfig baseProbe;
          baseProbe.seed = config.seed > 0 ? config.seed : 1;
          baseProbe.minNewTokens = 0;
          baseProbe.stopTokenIds = nullptr;
          baseProbe.stopTokenCount = 0;
          const double probeTemp = config.temperature > 0.0 ? config.temperature : 0.7;
          const int probeTopK = config.topK > 0 ? config.topK : 40;
          const double probeTopP = (config.topP > 0.0 && config.topP < 1.0) ? config.topP : 0.9;
          {
            TokenSampleConfig p = baseProbe;
            p.strategy = sd::ops::helpers::TOKEN_SAMPLE_GREEDY;
            p.temperature = 0.0; p.topK = 0; p.topP = 0.0;
            runProbe("pGreedy", logitsForSample, p);
          }
          {
            TokenSampleConfig p = baseProbe;
            p.strategy = sd::ops::helpers::TOKEN_SAMPLE_SAMPLE;
            p.temperature = probeTemp; p.topK = 0; p.topP = 0.0;
            runProbe("pSamplePure", logitsForSample, p);
          }
          {
            TokenSampleConfig p = baseProbe;
            p.strategy = sd::ops::helpers::TOKEN_SAMPLE_SAMPLE;
            p.temperature = 1.0; p.topK = 0; p.topP = 0.0;
            runProbe("pSampleT1", logitsForSample, p);
          }
          {
            TokenSampleConfig p = baseProbe;
            p.strategy = sd::ops::helpers::TOKEN_SAMPLE_SAMPLE;
            p.temperature = probeTemp; p.topK = probeTopK; p.topP = 0.0;
            runProbe("pTopK", logitsForSample, p);
          }
          {
            TokenSampleConfig p = baseProbe;
            p.strategy = sd::ops::helpers::TOKEN_SAMPLE_SAMPLE;
            p.temperature = probeTemp; p.topK = 0; p.topP = probeTopP;
            runProbe("pTopP", logitsForSample, p);
          }
          std::unique_ptr<NDArray> fresh16;
          try {
            fresh16 = createArray({1, 16}, DataType::FLOAT32);
            for (LongType i = 0; i < 16; ++i) {
              fresh16->p<float>(i, static_cast<float>(i));
            }
            fresh16->syncToDevice();
            {
              TokenSampleConfig p = baseProbe;
              p.strategy = sd::ops::helpers::TOKEN_SAMPLE_GREEDY;
              p.temperature = 0.0; p.topK = 0; p.topP = 0.0;
              runProbe("p16Greedy", fresh16.get(), p);
            }
            {
              TokenSampleConfig p = baseProbe;
              p.strategy = sd::ops::helpers::TOKEN_SAMPLE_SAMPLE;
              p.temperature = probeTemp; p.topK = 0; p.topP = 0.0;
              runProbe("p16Pure", fresh16.get(), p);
            }
            {
              TokenSampleConfig p = baseProbe;
              p.strategy = sd::ops::helpers::TOKEN_SAMPLE_SAMPLE;
              p.temperature = probeTemp; p.topK = 4; p.topP = 0.0;
              runProbe("p16TopK", fresh16.get(), p);
            }
            {
              TokenSampleConfig p = baseProbe;
              p.strategy = sd::ops::helpers::TOKEN_SAMPLE_SAMPLE;
              p.temperature = probeTemp; p.topK = 0; p.topP = probeTopP;
              runProbe("p16TopP", fresh16.get(), p);
            }
            {
              TokenSampleConfig p = baseProbe;
              p.strategy = sd::ops::helpers::TOKEN_SAMPLE_SAMPLE;
              p.seed = 0;
              p.temperature = probeTemp; p.topK = 0; p.topP = 0.0;
              runProbe("p16Seed0", fresh16.get(), p);
            }
            try {
              auto pen16 = createArray({1, 16}, DataType::FLOAT32);
              for (LongType i = 0; i < 16; ++i) {
                pen16->p<float>(i, static_cast<float>(i));
              }
              pen16->syncToDevice();
              auto hist1 = createArray({1, 1}, DataType::INT64);
              hist1->p<LongType>(0, 15);
              hist1->syncToDevice();
              sd::ops::helpers::applyLogitPenalties(
                  pen16.get(), hist1.get(), 2.0, 0.0, 0.0, launchContext);
              pen16->syncToHost();
              char pBuf[48];
              std::snprintf(pBuf, sizeof(pBuf), " pen15=%.3f", static_cast<double>(pen16->e<float>(15)));
              diag += pBuf;
            } catch (const std::exception& ex) {
              diag += std::string(" pen15=ERR(") + ex.what() + ")";
            }
            try {
              auto penP = createArray({1, 16}, DataType::FLOAT32);
              for (LongType i = 0; i < 16; ++i) {
                penP->p<float>(i, static_cast<float>(i));
              }
              penP->syncToDevice();
              auto hist1 = createArray({1, 1}, DataType::INT64);
              hist1->p<LongType>(0, 15);
              hist1->syncToDevice();
              sd::ops::helpers::applyLogitPenalties(
                  penP.get(), hist1.get(), 1.0, 0.0, 5.0, launchContext);
              penP->syncToHost();
              char pBuf[48];
              std::snprintf(pBuf, sizeof(pBuf), " penPres=%.3f", static_cast<double>(penP->e<float>(15)));
              diag += pBuf;
            } catch (const std::exception& ex) {
              diag += std::string(" penPres=ERR(") + ex.what() + ")";
            }
            try {
              auto mp16 = createArray({1, 16}, DataType::FLOAT32);
              for (LongType i = 0; i < 16; ++i) {
                mp16->p<float>(i, static_cast<float>(i));
              }
              mp16->syncToDevice();
              sd::ops::helpers::applyMinPFilter(mp16.get(), 0.5, launchContext);
              mp16->syncToHost();
              char pBuf[64];
              std::snprintf(pBuf, sizeof(pBuf), " minp16=%.3f,%.3f",
                            static_cast<double>(mp16->e<float>(0)),
                            static_cast<double>(mp16->e<float>(15)));
              diag += pBuf;
            } catch (const std::exception& ex) {
              diag += std::string(" minp16=ERR(") + ex.what() + ")";
            }
            try {
              auto addOut = createArray({1, 16}, DataType::FLOAT32);
              fresh16->applyScalar(sd::scalar::Add, 2.0f, addOut.get());
              addOut->syncToHost();
              char pBuf[48];
              std::snprintf(pBuf, sizeof(pBuf), " add15=%.3f", static_cast<double>(addOut->e<float>(15)));
              diag += pBuf;
            } catch (const std::exception& ex) {
              diag += std::string(" add15=ERR(") + ex.what() + ")";
            }
          } catch (const std::exception& ex) {
            diag += std::string(" p16=ERR(") + ex.what() + ")";
          }
#if defined(SD_VULKAN) && defined(HAVE_VULKAN) && HAVE_VULKAN && NOT_EXCLUDED(OP_token_sample_probabilities)
          auto runProbsProbe = [&](const char* label, NDArray* srcLogits, LongType expectedMaxIdx,
                                   double temp, int topK, double topP) {
            try {
              const LongType vLen = srcLogits->sizeAt(srcLogits->rankOf() - 1);
              auto probs = createArray({1, vLen}, DataType::FLOAT32);
              NDArray::prepareSpecialUse({probs.get()}, {srcLogits});
              sd::graph::Context opCtx(0);
              NDArray* inArrs[1] = {srcLogits};
              NDArray* outArrs[1] = {probs.get()};
              opCtx.setInputArrays(1, inArrs, false);
              opCtx.setOutputArrays(1, outArrs, false);
              opCtx.setIArguments({static_cast<LongType>(topK)});
              opCtx.setTArguments({temp, topP});
              const int devId = srcLogits->getDataBuffer()->deviceId();
              const auto ctxStream =
                  launchContext == nullptr ? nullptr : sd::graph::vulkanExecutionStream(launchContext);
              auto* vkStream = ctxStream == nullptr
                                   ? sd::graph::VulkanExecutionStream::defaultExecution(devId)
                                   : sd::graph::VulkanExecutionStream::fromOpaque(ctxStream, false);
              if (vkStream == nullptr || !vkStream->isActive()) {
                diag += std::string(" ") + label + "=ERR(noStream)";
                return;
              }
              sd::ops::token_sample_probabilities desc;
              std::string pErr;
              const sd::Status st = sd::graph::VulkanEagerExecutor::execute(
                  desc.getOpHash(), opCtx, *vkStream, compilationPolicy, &pErr);
              if (st != sd::Status::OK) {
                diag += std::string(" ") + label + "=ERR(" + pErr + ")";
                return;
              }
              NDArray::registerSpecialUse({probs.get()}, {srcLogits});
              probs->syncToHost();
              LongType nz = 0, nans = 0;
              double sum = 0.0;
              double pMax = -1.0;
              for (LongType i = 0; i < vLen; ++i) {
                const double pv = static_cast<double>(probs->e<float>(i));
                if (std::isnan(pv)) ++nans;
                else {
                  if (pv > 0.0) ++nz;
                  if (std::isfinite(pv)) sum += pv;
                }
                if (i == expectedMaxIdx) pMax = pv;
              }
              char prBuf[96];
              std::snprintf(prBuf, sizeof(prBuf), " %s=%lld,%lld,%.3f,%.3f",
                            label, static_cast<long long>(nz), static_cast<long long>(nans), sum, pMax);
              diag += prBuf;
            } catch (const std::exception& ex) {
              diag += std::string(" ") + label + "=ERR(" + ex.what() + ")";
            }
          };
          if (fresh16 != nullptr) {
            runProbsProbe("pr16G", fresh16.get(), 15, 0.0, 0, 0.0);
            runProbsProbe("pr16Pure", fresh16.get(), 15, probeTemp, 0, 0.0);
            runProbsProbe("pr16K", fresh16.get(), 15, probeTemp, 4, 0.0);
            runProbsProbe("pr16P", fresh16.get(), 15, probeTemp, 0, probeTopP);
          }
          runProbsProbe("prFullPure", logitsForSample, hostArgMax, probeTemp, 0, 0.0);
#endif
        }
        diag += "]";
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

  const size_t elementSize =
      sd::DataTypeUtils::sizeOfElement(expectedType);
  const uint64_t elements = static_cast<uint64_t>(copySource->lengthOf());
  if (elementSize != 0 &&
      elements > std::numeric_limits<size_t>::max() / elementSize) {
    if (error != nullptr) *error = "prefill KV tensor byte size overflow";
    return false;
  }
  const size_t bytes = static_cast<size_t>(elements) * elementSize;
  const size_t totalBytes = static_cast<size_t>(destination->lengthOf()) * elementSize;
  auto* dstDb = destination->getDataBuffer();
  if (dstDb != nullptr && dstDb->primary() == nullptr) {
    dstDb->allocatePrimary();
  }
  auto* dstHost = static_cast<char*>(
      dstDb != nullptr && dstDb->primary() != nullptr ? dstDb->primary() : destination->buffer());
  std::memcpy(dstHost, copySource->buffer(), bytes);
  if (totalBytes > bytes) {
    std::memset(dstHost + bytes, 0, totalBytes - bytes);
  }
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

#if defined(SD_VULKAN) && defined(HAVE_VULKAN) && HAVE_VULKAN
struct ScopedVulkanDeferredStepBatch {
  sd::graph::VulkanDeviceContext* ctx = nullptr;
  bool active = false;
  ScopedVulkanDeferredStepBatch() {
    auto* candidate = sd::graph::VulkanDeviceContext::getContext(
        sd::graph::VulkanDeviceManager::currentDeviceId());
    if (candidate != nullptr && candidate->beginDeferredSubmission()) {
      ctx = candidate;
      active = true;
    }
  }
  ~ScopedVulkanDeferredStepBatch() {
    if (active && ctx != nullptr) {
      active = false;
      (void)ctx->endDeferredSubmission();
    }
  }
};

bool tryCopyRecurrentDeviceToDevice(
    NDArray* source,
    NDArray* destination,
    size_t elementSize,
    size_t bytes) {
  if (bytes == 0) return true;
  auto* sourceData = source->dataBuffer();
  auto* destinationData = destination->dataBuffer();
  if (sourceData == nullptr || destinationData == nullptr) return false;
  if (sourceData == destinationData && source->offset() == destination->offset()) {
    return true;
  }
  const LongType length = source->lengthOf();
  if (source->ordering() == destination->ordering() &&
      shape::strideDescendingCAscendingF(const_cast<LongType*>(source->shapeInfo())) &&
      shape::strideDescendingCAscendingF(const_cast<LongType*>(destination->shapeInfo())) &&
      source->offset() >= 0 && destination->offset() >= 0 &&
      static_cast<uint64_t>(source->offset() + length) * elementSize <=
          static_cast<uint64_t>(sourceData->getLenInBytes()) &&
      static_cast<uint64_t>(destination->offset() + length) * elementSize <=
          static_cast<uint64_t>(destinationData->getLenInBytes())) {
    destinationData->copyBufferFrom(
        *sourceData, bytes, destination->offset(), source->offset());
    return true;
  }
  return false;
}
#else
struct ScopedVulkanDeferredStepBatch {};
#endif

bool copyRecurrentArrayInto(
    NDArray* source,
    NDArray* destination,
    const TextGenerationRecurrentState& state,
    std::string* error) {
  if (!validateRecurrentArray(source, state, error) ||
      !validateRecurrentArray(destination, state, error)) {
    return false;
  }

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
#if defined(SD_VULKAN) && defined(HAVE_VULKAN) && HAVE_VULKAN
  if (tryCopyRecurrentDeviceToDevice(source, destination, elementSize, bytes)) {
    return true;
  }
#endif

  // Recurrent outputs can be returned by an accelerator segment with the
  // device copy authoritative. Materialize both sides at this context
  // boundary, then copy bytes explicitly so the next host-only tensor view
  // never observes a borrowed or null pointer.
  source->forceSyncToHost();
  destination->forceSyncToHost();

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
  std::vector<int> decodeRecurrentStatePlanIndices;
  std::vector<int32_t> decodeRecurrentStateOutputIndices;
#if defined(SD_VULKAN) && defined(HAVE_VULKAN) && HAVE_VULKAN
  struct CachedRecurrentD2DEntry {
    NDArray* source = nullptr;
    NDArray* destination = nullptr;
    sd::DataBuffer* sourceData = nullptr;
    sd::DataBuffer* destData = nullptr;
    const LongType* sourceShapeInfo = nullptr;
    const LongType* destShapeInfo = nullptr;
    LongType sourceOffset = -1;
    LongType destOffset = -1;
    size_t bytes = 0;
    size_t srcByteOff = 0;
    size_t dstByteOff = 0;
    sd::graph::VulkanBatchedD2DCopyItem batchItem{};
    bool valid = false;
  };
  std::vector<CachedRecurrentD2DEntry> decodeRecurrentD2DCache;
#endif
  int decodeInputIdsPlanIndex = -1;
  int decodeCausalMaskPlanIndex = -1;
  int decodePositionOffsetPlanIndex = -1;
  int decodeCachePositionPlanIndex = -1;
  int decodeActualSequenceLengthPlanIndex = -1;
  int decodeRecurrentCommitFlagPlanIndex = -1;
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
  // Exact token sequence currently coherent inside the live KV + recurrent
  // state buffers (committedTokens.size() == cachePosition whenever coherent).
  std::vector<LongType> committedTokens;

  // Content-addressed L3 on-disk KV + recurrent prefix cache configuration.
  bool kvPrefixCacheEnabled = false;
  std::string kvPrefixCacheDir;
  uint64_t kvPrefixCacheMaxBytes = 512ULL * 1024ULL * 1024ULL;
  int32_t kvPrefixCacheMinTokens = 64;
  std::string kvPrefixCacheSalt;

  int32_t lastPrefixCacheHitTokens = 0;
  int32_t lastPrefixCacheHitTier = 0;  // 0 = miss, 1 = L1 live, 2 = L3 disk
  uint64_t lastPrefixCacheLoadNanos = 0;

  uint64_t lastPrefillNanos = 0;
  bool hasExecutionReport = false;
  sdx_execution_report_t lastExecutionReport{};

  // Artifact policy of the decode plan, captured once the plan is compiled and
  // threaded into every step's sampler. Fail-closed (precompiled-only, no
  // bundle) until then.
  sd::graph::GraphCompilationPolicy samplerCompilationPolicy{false, {}, {}};

  // Session-scoped device token sampler reused across prewarm, prefill, and
  // stepDecode so cached parallel GPU greedy/sampled handles are replayed.
  std::unique_ptr<sd::ops::helpers::DecodeTokenSampler> sessionSampler;
  sd::graph::GraphCompilationPolicy sessionSamplerPolicy{false, {}, {}};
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
  session->sessionSampler.reset();
  session->sessionSamplerPolicy = {false, {}, {}};
  destroyContext(&session->decodeContext);
  session->samplerCompilationPolicy = {false, {}, {}};
  session->decodeKvPlanArrays.clear();
  session->decodeKvPlanIndices.clear();
  session->decodeGdnStatePlanIndices.clear();
  session->decodeGdnStateOutputIndices.clear();
  session->decodeConvStatePlanIndices.clear();
  session->decodeConvStateOutputIndices.clear();
  session->decodeRecurrentStatePlanIndices.clear();
  session->decodeRecurrentStateOutputIndices.clear();
#if defined(SD_VULKAN) && defined(HAVE_VULKAN) && HAVE_VULKAN
  session->decodeRecurrentD2DCache.clear();
#endif
  session->decodePublic.clear();
  session->decodeOwned.clear();
  session->dummyEmbedding.reset();
  session->dummyEmbeddingTable.reset();
  session->decodeInputIdsPlanIndex = -1;
  session->decodeCausalMaskPlanIndex = -1;
  session->decodePositionOffsetPlanIndex = -1;
  session->decodeCachePositionPlanIndex = -1;
  session->decodeActualSequenceLengthPlanIndex = -1;
  session->decodeRecurrentCommitFlagPlanIndex = -1;
  session->decodeLogitsOutputIndex = -1;
  session->hasPrompt = false;
  session->decodeReady = false;
  session->reachedEos = false;
  session->promptTokenCount = 0;
  session->cachePosition = 0;
  session->lastToken = -1;
  session->totalGenerated = 0;
  session->history.clear();
  session->committedTokens.clear();
  session->lastPrefillNanos = 0;
  session->lastPrefixCacheHitTokens = 0;
  session->lastPrefixCacheHitTier = 0;
  session->lastPrefixCacheLoadNanos = 0;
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
  report.prefix_cache_hit_tokens = session->lastPrefixCacheHitTokens;
  report.prefix_cache_hit_tier = session->lastPrefixCacheHitTier;
  report.prefix_cache_load_time_ns = session->lastPrefixCacheLoadNanos;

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
  writeHostInt64ElementNoSync(inputIds, 0, token);
  writeHostZeroElementNoSync(mask, static_cast<LongType>(position));
  writeHostInt64ElementNoSync(positionOffset, 0, static_cast<LongType>(position));
  writeHostInt64ElementNoSync(cachePosition, 0, static_cast<LongType>(position));
  writeHostInt64ElementNoSync(actualLength, 0, static_cast<LongType>(1));
  {
    ScopedVulkanDeferredStepBatch deferredBatch;
    inputIds->syncToDevice();
    mask->syncToDevice();
    positionOffset->syncToDevice();
    cachePosition->syncToDevice();
    actualLength->syncToDevice();
  }
  return true;
}

bool feedbackRecurrentState(
    sdx_generation_session_t* session,
    std::string* error) {
  const auto& recurrentStates = session->metadata.recurrentStates;
  if (recurrentStates.empty()) return true;

  ScopedVulkanDeferredStepBatch deferredBatch;
  struct CopyJob {
    const void* src = nullptr;
    void* dst = nullptr;
    size_t bytes = 0;
    NDArray* destination = nullptr;
  };
  std::vector<CopyJob> jobs;
  jobs.reserve(recurrentStates.size());
  size_t totalBytes = 0;

  const bool useCachedRecurrentIndices =
      (&recurrentStates == &session->metadata.recurrentStates) &&
      session->decodeRecurrentStatePlanIndices.size() == recurrentStates.size() &&
      session->decodeRecurrentStateOutputIndices.size() == recurrentStates.size();
#if defined(SD_VULKAN) && defined(HAVE_VULKAN) && HAVE_VULKAN
  if (useCachedRecurrentIndices) {
    if (session->decodeRecurrentD2DCache.size() != recurrentStates.size()) {
      session->decodeRecurrentD2DCache.assign(recurrentStates.size(), {});
    }
    struct FastPair {
      sd::DataBuffer* srcData = nullptr;
      sd::DataBuffer* dstData = nullptr;
      size_t cacheIdx = 0;
    };
    std::vector<FastPair> activePairs;
    std::vector<sd::graph::VulkanBatchedD2DCopyItem> batchItems;
    activePairs.reserve(recurrentStates.size());
    batchItems.reserve(recurrentStates.size());
    int sharedDevice = -1;
    bool canBatch = true;

    for (size_t i = 0; i < recurrentStates.size(); ++i) {
      const int inputIndex = session->decodeRecurrentStatePlanIndices[i];
      const int32_t outputIndex = session->decodeRecurrentStateOutputIndices[i];
      if (inputIndex < 0 || outputIndex < 0) {
        canBatch = false;
        break;
      }
      NDArray* source = sd::dsp::runtime::detail::contextOutputArray(
          session->decodeContext, outputIndex);
      NDArray* destination = sd::dsp::runtime::detail::contextPlanInputArray(
          session->decodeContext, inputIndex);
      if (source == nullptr || destination == nullptr) {
        canBatch = false;
        break;
      }
      auto* sourceData = source->dataBuffer();
      auto* destData = destination->dataBuffer();
      if (sourceData == nullptr || destData == nullptr) {
        canBatch = false;
        break;
      }
      if (sourceData == destData && source->offset() == destination->offset()) {
        continue;
      }
      void* srcSpecial = sourceData->special();
      void* dstSpecial = destData->special();
      if (srcSpecial == nullptr || dstSpecial == nullptr ||
          !sourceData->isSpecialActual()) {
        canBatch = false;
        break;
      }

      auto& entry = session->decodeRecurrentD2DCache[i];
      const LongType* srcShape = source->shapeInfo();
      const LongType* dstShape = destination->shapeInfo();
      const LongType srcOff = source->offset();
      const LongType dstOff = destination->offset();
      const bool entryMatch =
          entry.valid &&
          entry.source == source && entry.destination == destination &&
          entry.sourceData == sourceData && entry.destData == destData &&
          entry.sourceShapeInfo == srcShape && entry.destShapeInfo == dstShape &&
          entry.sourceOffset == srcOff && entry.destOffset == dstOff &&
          entry.batchItem.srcSpecial == srcSpecial &&
          entry.batchItem.dstSpecial == dstSpecial;
      if (!entryMatch) {
        const auto& state = recurrentStates[i];
        if (!validateRecurrentArray(source, state, error) ||
            !validateRecurrentArray(destination, state, error)) {
          return false;
        }
        const size_t elementSize = sd::DataTypeUtils::sizeOfElement(state.dataType);
        const uint64_t elements = static_cast<uint64_t>(source->lengthOf());
        if (elementSize == 0 ||
            elements > std::numeric_limits<size_t>::max() / elementSize) {
          canBatch = false;
          break;
        }
        const size_t bytes = static_cast<size_t>(elements) * elementSize;
        if (bytes == 0) continue;
        if (source->ordering() != destination->ordering() ||
            !shape::strideDescendingCAscendingF(const_cast<LongType*>(srcShape)) ||
            !shape::strideDescendingCAscendingF(const_cast<LongType*>(dstShape)) ||
            srcOff < 0 || dstOff < 0 ||
            static_cast<uint64_t>(srcOff + source->lengthOf()) * elementSize >
                static_cast<uint64_t>(sourceData->getLenInBytes()) ||
            static_cast<uint64_t>(dstOff + source->lengthOf()) * elementSize >
                static_cast<uint64_t>(destData->getLenInBytes())) {
          canBatch = false;
          break;
        }
        entry = {};
        entry.source = source;
        entry.destination = destination;
        entry.sourceData = sourceData;
        entry.destData = destData;
        entry.sourceShapeInfo = srcShape;
        entry.destShapeInfo = dstShape;
        entry.sourceOffset = srcOff;
        entry.destOffset = dstOff;
        entry.bytes = bytes;
        entry.srcByteOff = static_cast<size_t>(srcOff) * elementSize;
        entry.dstByteOff = static_cast<size_t>(dstOff) * elementSize;
        entry.batchItem.dstSpecial = dstSpecial;
        entry.batchItem.srcSpecial = srcSpecial;
        entry.batchItem.bytes = static_cast<uint64_t>(bytes);
        entry.batchItem.dstOffset = static_cast<uint64_t>(entry.dstByteOff);
        entry.batchItem.srcOffset = static_cast<uint64_t>(entry.srcByteOff);
        entry.valid = true;
      }

      if (entry.bytes == 0) continue;
      if (entry.bytes < static_cast<size_t>(destData->getLenInBytes()) &&
          !destData->isSpecialActual() && destData->isPrimaryActual()) {
        canBatch = false;
        break;
      }
      const int srcDev = sourceData->deviceId();
      const int dstDev = destData->deviceId();
      if (srcDev < 0 || dstDev < 0 || srcDev != dstDev) {
        canBatch = false;
        break;
      }
      if (sharedDevice < 0) {
        sharedDevice = dstDev;
      } else if (sharedDevice != dstDev) {
        canBatch = false;
        break;
      }
      activePairs.push_back({sourceData, destData, i});
      batchItems.push_back(entry.batchItem);
    }

    if (canBatch) {
      if (activePairs.empty()) {
        return true;
      }
      auto* copyStream =
          sd::graph::VulkanExecutionStream::currentOrDefault(sharedDevice);
      if (copyStream != nullptr && copyStream->isActive() &&
          copyStream->deviceId() == sharedDevice) {
        for (const auto& pair : activePairs) {
          pair.dstData->waitForSpecialWriteEvent(copyStream);
          pair.srcData->waitForSpecialWriteEvent(copyStream);
        }
        if (sd::graph::vulkanEnqueueSameDeviceD2DBatch(
                copyStream, batchItems.data(), batchItems.size())) {
          for (size_t k = 0; k < activePairs.size(); ++k) {
            const auto& pair = activePairs[k];
            session->decodeRecurrentD2DCache[pair.cacheIdx].batchItem = batchItems[k];
            pair.srcData->readSpecial();
            pair.dstData->recordSpecialWriteEvent(copyStream);
            pair.dstData->writeSpecial();
          }
          return true;
        }
      }
    }
  }
#endif
  for (size_t i = 0; i < recurrentStates.size(); ++i) {
    const auto& state = recurrentStates[i];
    int inputIndex = -1;
    int32_t outputIndex = -1;
    if (useCachedRecurrentIndices) {
      inputIndex = session->decodeRecurrentStatePlanIndices[i];
      outputIndex = session->decodeRecurrentStateOutputIndices[i];
    } else {
      inputIndex = sd::dsp::runtime::detail::contextPlanInputIndex(
          session->decodeContext, state.input);
      if (inputIndex >= 0 &&
          !outputIndexByName(session->decodeContext, state.output, &outputIndex)) {
        outputIndex = -1;
      }
    }
    if (inputIndex < 0 || outputIndex < 0) {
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

#if defined(SD_VULKAN) && defined(HAVE_VULKAN) && HAVE_VULKAN
    if (tryCopyRecurrentDeviceToDevice(source, destination, elementSize, bytes)) {
      continue;
    }
#endif
    source->forceSyncToHost();
    destination->forceSyncToHost();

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
  ScopedVulkanDeferredStepBatch deferredBatch;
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
            sampledToken, error, &session->sessionSampler,
            &session->sessionSamplerPolicy)) {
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
    int32_t startIndex,
    const GenerationPolicy& policy,
    const sdx_generation_callbacks_t* callbacks,
    LongType* firstTokenOut,
    sdx_status_t* statusOut,
    std::string* error) {
  if (session == nullptr || !session->decodeReady || promptCount <= 0 ||
      startIndex < 0 || startIndex >= promptCount ||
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

  NDArray* recurrentCommitFlag =
      session->decodeRecurrentCommitFlagPlanIndex >= 0
          ? sd::dsp::runtime::detail::contextPlanInputArray(
                session->decodeContext, session->decodeRecurrentCommitFlagPlanIndex)
          : nullptr;
  const bool inPlaceGdnCommit =
      recurrentCommitFlag != nullptr &&
      !session->decodeGdnStatePlanIndices.empty() &&
      plan->steadyStateFastPathReady();
  struct DirectPrefillCommitFlagGuard {
    NDArray* flag = nullptr;
    bool active = false;
    void enable() {
      if (flag == nullptr || active) return;
      flag->p(0, static_cast<int32_t>(1));
      flag->syncToDevice();
      active = true;
    }
    ~DirectPrefillCommitFlagGuard() {
      if (flag != nullptr && active) {
        flag->p(0, static_cast<int32_t>(0));
        flag->syncToDevice();
        active = false;
      }
    }
  } commitFlagGuard{recurrentCommitFlag, false};
  if (inPlaceGdnCommit) {
    plan->markExternalInputVariable(session->decodeRecurrentCommitFlagPlanIndex);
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
  const bool useCachedRecurrentIndices =
      session->decodeRecurrentStatePlanIndices.size() == session->metadata.recurrentStates.size() &&
      session->decodeRecurrentStateOutputIndices.size() == session->metadata.recurrentStates.size();
  for (size_t i = 0; i < session->metadata.recurrentStates.size(); ++i) {
    const auto& state = session->metadata.recurrentStates[i];
    if (inPlaceGdnCommit && state.kind == TextGenerationRecurrentStateKind::GDN) {
      continue;
    }
    int32_t inIdx = -1;
    int32_t outIdx = -1;
    if (useCachedRecurrentIndices) {
      inIdx = session->decodeRecurrentStatePlanIndices[i];
      outIdx = session->decodeRecurrentStateOutputIndices[i];
    } else {
      inIdx = sd::dsp::runtime::detail::contextPlanInputIndex(session->decodeContext, state.input);
      if (inIdx >= 0 && !outputIndexByName(session->decodeContext, state.output, &outIdx)) {
        outIdx = -1;
      }
    }
    if (inIdx < 0 || inIdx >= numInputs || outIdx < 0 || outIdx >= numOutputs) {
      return false;
    }
    recurrentPairs.push_back(RecurrentPair{
        inIdx, outIdx, sd::DataTypeUtils::sizeOfElement(state.dataType), &state});
    deliverOutputs[static_cast<size_t>(outIdx)] = true;
  }

  // Prepare the plan's causal mask: unmask reused prefix [0..startIndex-1] and
  // mask [startIndex..activeContextCapacity-1] before stepping the suffix.
  assignScalar(mask, maskFillValue(session->metadata.maskDataType));
  for (int32_t i = 0; i < startIndex; ++i) {
    writeHostZeroElementNoSync(mask, static_cast<LongType>(i));
  }
  writeHostInt64ElementNoSync(actualLength, 0, static_cast<LongType>(1));
#if defined(SD_VULKAN) && defined(HAVE_VULKAN) && HAVE_VULKAN
  const bool deferPrefillScalarSyncToStaging =
      (plan->getPlanPhase() == sd::graph::PlanPhase::REPLAYING);
#else
  const bool deferPrefillScalarSyncToStaging = false;
#endif
  if (!deferPrefillScalarSyncToStaging) {
    mask->syncToDevice();
    actualLength->syncToDevice();
  }
  if (inPlaceGdnCommit) {
    commitFlagGuard.enable();
  }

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

#if defined(SD_VULKAN) && defined(HAVE_VULKAN) && HAVE_VULKAN
  // Bound in-flight Vulkan prefill step batches to a 2-step sliding window.
  // Without backpressure, a multi-dozen or multi-hundred token prompt queues
  // every token's full replay command buffer + copy/staging buffers into the
  // GPU driver simultaneously (e.g., +1.3 GB /dev/mali0 RssFile on Pixel 8a
  // Mali-G715 for a 72-token prompt, triggering mali-mem-purge and 800ms+
  // swap-in stalls on decode step 0). Waiting on step (t - 2) before recording
  // step t keeps 2 steps queued in hardware at all times (zero GPU bubble)
  // while reaping and recycling staging buffers and one-shot copy command
  // buffers every token.
  constexpr size_t kMaxInFlightPrefillSteps = 2;
  std::array<uint64_t, kMaxInFlightPrefillSteps> inFlightPrefillSeqs = {};
  size_t inFlightPrefillCount = 0;
  size_t inFlightPrefillHead = 0;
  const int prefillVkDeviceId = sd::graph::VulkanDeviceManager::currentDeviceId();
  sd::graph::VulkanExecutionStream* prefillVkStream =
      stream != nullptr
          ? sd::graph::VulkanExecutionStream::fromOpaque(stream, false)
          : nullptr;
  if (prefillVkStream == nullptr || prefillVkStream->deviceId() != prefillVkDeviceId) {
    prefillVkStream = sd::graph::VulkanExecutionStream::currentOrDefault(prefillVkDeviceId);
  }
  sd::graph::VulkanExecutionStream* prefillVkCopyStream =
      sd::graph::VulkanExecutionStream::defaultCopy(prefillVkDeviceId);
  struct PrefillActiveD2DPair {
    sd::DataBuffer* srcData = nullptr;
    sd::DataBuffer* dstData = nullptr;
    size_t cacheIdx = 0;
  };
  std::vector<sdx_generation_session_t::CachedRecurrentD2DEntry> prefillD2DCache(recurrentPairs.size());
  std::vector<PrefillActiveD2DPair> prefillActiveD2DPairs;
  std::vector<sd::graph::VulkanBatchedD2DCopyItem> prefillD2DBatchItems;
  prefillActiveD2DPairs.reserve(recurrentPairs.size());
  prefillD2DBatchItems.reserve(recurrentPairs.size());
#endif

  for (int32_t index = startIndex; index < promptCount; ++index) {
    if (cancellationRequested(session, callbacks)) break;
    const bool isLastToken = (index + 1 == promptCount);
#if defined(SD_VULKAN) && defined(HAVE_VULKAN) && HAVE_VULKAN
    if (prefillVkStream != nullptr &&
        inFlightPrefillCount >= kMaxInFlightPrefillSteps) {
      const uint64_t oldestSeq = inFlightPrefillSeqs[inFlightPrefillHead];
      inFlightPrefillHead = (inFlightPrefillHead + 1) % kMaxInFlightPrefillSteps;
      --inFlightPrefillCount;
      if (oldestSeq != 0) {
        (void)prefillVkStream->waitThrough(oldestSeq);
        // Reap completed staging buffers and one-shot copy command buffers on
        // the copy stream now (non-blocking atomic timeline check) so this
        // token's H2D/D2D transfers immediately reuse pooled handles.
        if (prefillVkCopyStream != nullptr &&
            prefillVkCopyStream != prefillVkStream) {
          const uint64_t copySeq = prefillVkCopyStream->lastSequence();
          if (copySeq != 0) {
            (void)prefillVkCopyStream->isComplete(copySeq);
          }
        }
      }
    }
#endif
    {
      // Batch the step's 4 H2D parameter uploads, recorded Vulkan replay, conv D2D
      // recurrent state copies (GDN states commit in-place when inPlaceGdnCommit is
      // active), and (on the last prompt token) sampler kernels into a single
      // vkQueueSubmit with zero intermediate GPU->CPU stalls.
      ScopedVulkanDeferredStepBatch deferredBatch;
      writeHostInt64ElementNoSync(inputIds, 0, static_cast<LongType>(prompt[index]));
      writeHostZeroElementNoSync(mask, static_cast<LongType>(index));
      writeHostInt64ElementNoSync(positionOffset, 0, static_cast<LongType>(index));
      writeHostInt64ElementNoSync(cachePosition, 0, static_cast<LongType>(index));
      if (!deferPrefillScalarSyncToStaging ||
          plan->getPlanPhase() != sd::graph::PlanPhase::REPLAYING) {
        inputIds->syncToDevice();
        mask->syncToDevice();
        positionOffset->syncToDevice();
        cachePosition->syncToDevice();
      }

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
        bool handledByVulkanBatch = false;
#if defined(SD_VULKAN) && defined(HAVE_VULKAN) && HAVE_VULKAN
        if (!prefillD2DCache.empty()) {
          prefillActiveD2DPairs.clear();
          prefillD2DBatchItems.clear();
          int sharedDevice = -1;
          bool canBatch = true;
          for (size_t pi = 0; pi < recurrentPairs.size(); ++pi) {
            const auto& pair = recurrentPairs[pi];
            NDArray* source = planOutputs[static_cast<size_t>(pair.outputIndex)];
            NDArray* destination = extInputs[static_cast<size_t>(pair.inputIndex)];
            if (source == nullptr || destination == nullptr) {
              canBatch = false;
              break;
            }
            sd::DataBuffer* sourceData = source->dataBuffer();
            sd::DataBuffer* destData = destination->dataBuffer();
            if (sourceData == nullptr || destData == nullptr ||
                !sourceData->isSpecialActual()) {
              canBatch = false;
              break;
            }
            void* srcSpecial = sourceData->special();
            void* dstSpecial = destData->special();
            if (dstSpecial == nullptr) {
              destData->allocateSpecial();
              dstSpecial = destData->special();
            }
            if (srcSpecial == nullptr || dstSpecial == nullptr) {
              canBatch = false;
              break;
            }
            const LongType* srcShape = source->shapeInfo();
            const LongType* dstShape = destination->shapeInfo();
            const LongType srcOff = source->offset();
            const LongType dstOff = destination->offset();
            auto& entry = prefillD2DCache[pi];
            const bool cacheHit =
                entry.valid &&
                entry.source == source &&
                entry.destination == destination &&
                entry.sourceData == sourceData &&
                entry.destData == destData &&
                entry.sourceShapeInfo == srcShape &&
                entry.destShapeInfo == dstShape &&
                entry.sourceOffset == srcOff &&
                entry.destOffset == dstOff &&
                entry.batchItem.srcSpecial == srcSpecial &&
                entry.batchItem.dstSpecial == dstSpecial;
            if (!cacheHit) {
              if (!validateRecurrentArray(source, *pair.state, error) ||
                  !validateRecurrentArray(destination, *pair.state, error)) {
                *statusOut = SDX_STATUS_EXECUTION_FAILED;
                return true;
              }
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
              if (source->dataType() != destination->dataType() ||
                  source->ordering() != destination->ordering() ||
                  source->isEmpty() || destination->isEmpty() ||
                  !shape::strideDescendingCAscendingF(const_cast<LongType*>(srcShape)) ||
                  !shape::strideDescendingCAscendingF(const_cast<LongType*>(dstShape)) ||
                  srcOff < 0 || dstOff < 0 ||
                  static_cast<uint64_t>(srcOff + source->lengthOf()) * pair.elementSize >
                      static_cast<uint64_t>(sourceData->getLenInBytes()) ||
                  static_cast<uint64_t>(dstOff + source->lengthOf()) * pair.elementSize >
                      static_cast<uint64_t>(destData->getLenInBytes())) {
                canBatch = false;
                break;
              }
              entry = {};
              entry.source = source;
              entry.destination = destination;
              entry.sourceData = sourceData;
              entry.destData = destData;
              entry.sourceShapeInfo = srcShape;
              entry.destShapeInfo = dstShape;
              entry.sourceOffset = srcOff;
              entry.destOffset = dstOff;
              entry.bytes = bytes;
              entry.srcByteOff = static_cast<size_t>(srcOff) * pair.elementSize;
              entry.dstByteOff = static_cast<size_t>(dstOff) * pair.elementSize;
              entry.batchItem.dstSpecial = dstSpecial;
              entry.batchItem.srcSpecial = srcSpecial;
              entry.batchItem.bytes = static_cast<uint64_t>(bytes);
              entry.batchItem.dstOffset = static_cast<uint64_t>(entry.dstByteOff);
              entry.batchItem.srcOffset = static_cast<uint64_t>(entry.srcByteOff);
              entry.valid = true;
            }
            if (entry.bytes == 0) continue;
            if (entry.bytes < static_cast<size_t>(destData->getLenInBytes()) &&
                !destData->isSpecialActual() && destData->isPrimaryActual()) {
              canBatch = false;
              break;
            }
            const int srcDev = sourceData->deviceId();
            const int dstDev = destData->deviceId();
            if (srcDev < 0 || dstDev < 0 || srcDev != dstDev) {
              canBatch = false;
              break;
            }
            if (sharedDevice < 0) {
              sharedDevice = dstDev;
            } else if (sharedDevice != dstDev) {
              canBatch = false;
              break;
            }
            prefillActiveD2DPairs.push_back({sourceData, destData, pi});
            prefillD2DBatchItems.push_back(entry.batchItem);
          }
          if (canBatch) {
            if (prefillActiveD2DPairs.empty()) {
              handledByVulkanBatch = true;
            } else {
              auto* copyStream =
                  (prefillVkStream != nullptr && prefillVkStream->isActive() &&
                   prefillVkStream->deviceId() == sharedDevice)
                      ? prefillVkStream
                      : sd::graph::VulkanExecutionStream::currentOrDefault(sharedDevice);
              if (copyStream != nullptr && copyStream->isActive() &&
                  copyStream->deviceId() == sharedDevice) {
                for (const auto& active : prefillActiveD2DPairs) {
                  active.dstData->waitForSpecialWriteEvent(copyStream);
                  active.srcData->waitForSpecialWriteEvent(copyStream);
                }
                if (sd::graph::vulkanEnqueueSameDeviceD2DBatch(
                        copyStream, prefillD2DBatchItems.data(), prefillD2DBatchItems.size())) {
                  for (size_t k = 0; k < prefillActiveD2DPairs.size(); ++k) {
                    const auto& active = prefillActiveD2DPairs[k];
                    prefillD2DCache[active.cacheIdx].batchItem = prefillD2DBatchItems[k];
                    active.srcData->readSpecial();
                    active.dstData->recordSpecialWriteEvent(copyStream);
                    active.dstData->writeSpecial();
                  }
                  handledByVulkanBatch = true;
                }
              }
            }
          }
        }
#endif
        if (!handledByVulkanBatch) {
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
#if defined(SD_VULKAN) && defined(HAVE_VULKAN) && HAVE_VULKAN
          if (tryCopyRecurrentDeviceToDevice(source, destination, pair.elementSize, bytes)) {
            continue;
          }
#endif
          source->forceSyncToHost();
          destination->forceSyncToHost();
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
      }

      session->cachePosition = index + 1;
      session->committedTokens.push_back(static_cast<LongType>(prompt[index]));
      {
        sd::graph::DspDiagnostics::LivePhaseUpdate upd;
        upd.phase = "prefill";
        upd.detail = "Evaluating prompt tokens on accelerator";
        upd.promptTokens = promptCount;
        upd.prefillDone = index + 1;
        upd.force = isLastToken;
        sd::graph::DspDiagnostics::getInstance().publishLivePhase(upd);
      }

      if (isLastToken && firstTokenOut != nullptr) {
        NDArray* logits = planOutputs[static_cast<size_t>(session->decodeLogitsOutputIndex)];
        if (logits == nullptr) {
          logits = sd::dsp::runtime::detail::contextOutputArray(
              session->decodeContext, session->decodeLogitsOutputIndex);
        }
        if (!sampleFromLogits(
                logits, 0, session->history, policy, session->metadata,
                session->totalGenerated, session->samplerCompilationPolicy,
                firstTokenOut, error, &session->sessionSampler,
                &session->sessionSamplerPolicy)) {
          *statusOut = SDX_STATUS_EXECUTION_FAILED;
          return true;
        }
      }
    }
#if defined(SD_VULKAN) && defined(HAVE_VULKAN) && HAVE_VULKAN
    if (prefillVkStream != nullptr && !isLastToken) {
      const uint64_t seq = prefillVkStream->lastSequence();
      if (seq != 0) {
        const size_t tail =
            (inFlightPrefillHead + inFlightPrefillCount) % kMaxInFlightPrefillSteps;
        inFlightPrefillSeqs[tail] = seq;
        ++inFlightPrefillCount;
      }
    }
#endif
  }

  captureExecutionReport(session, session->decodeContext);
  if (NDArray* ownedMask = findNamed(session->decodeOwned, session->metadata.causalMask);
      ownedMask != nullptr && ownedMask != mask) {
    for (int32_t i = 0; i < session->cachePosition; ++i) {
      writeHostZeroElementNoSync(ownedMask, static_cast<LongType>(i));
    }
    ownedMask->syncToDevice();
  }
  *statusOut = SDX_STATUS_OK;
  return true;
}

sdx_status_t runPrefill(
    sdx_generation_session_t* session,
    const int64_t* prompt,
    int32_t promptCount,
    int32_t startIndex,
    const GenerationPolicy& policy,
    const sdx_generation_callbacks_t* callbacks,
    int64_t* output,
    int32_t capacity,
    int32_t* count) {
  const auto start = Clock::now();
  DSP_DIAG(
      TIMING,
      "SDX_PHASE_BEGIN phase=prefill prompt_tokens=%d reused_prefix=%d suffix_tokens=%d cache_capacity=%d",
      promptCount,
      startIndex,
      promptCount - startIndex,
      session->activeContextCapacity);
  {
    sd::graph::DspDiagnostics::LivePhaseUpdate upd;
    upd.phase = "prefill";
    upd.detail = startIndex > 0 ? "Reused KV prefix; evaluating prompt suffix"
                                : "Evaluating prompt tokens on accelerator";
    upd.promptTokens = promptCount;
    upd.prefillDone = startIndex;
    upd.force = true;
    sd::graph::DspDiagnostics::getInstance().publishLivePhase(upd);
  }
  std::string error;
  LongType firstToken = -1;
  sdx_status_t directStatus = SDX_STATUS_OK;
  if (tryRunPrefillDirectPlan(
          session, prompt, promptCount, startIndex, policy, callbacks, &firstToken,
          &directStatus, &error)) {
    if (directStatus != SDX_STATUS_OK) {
      session->committedTokens.clear();
      return fail(session, directStatus, error);
    }
  } else {
    if (NDArray* ownedMask = findNamed(session->decodeOwned, session->metadata.causalMask)) {
      assignScalar(ownedMask, maskFillValue(session->metadata.maskDataType));
      for (int32_t i = 0; i < startIndex; ++i) {
        writeHostZeroElementNoSync(ownedMask, static_cast<LongType>(i));
      }
      ownedMask->syncToDevice();
    }
    for (int32_t index = startIndex; index < promptCount; ++index) {
      if (cancellationRequested(session, callbacks)) break;
      const GenerationPolicy* samplePolicy =
          index + 1 == promptCount ? &policy : nullptr;
      LongType* sampleOutput = index + 1 == promptCount ? &firstToken : nullptr;
      const sdx_status_t status = executeFixedStep(
          session, static_cast<LongType>(prompt[index]), index,
          samplePolicy, sampleOutput, &error);
      if (status != SDX_STATUS_OK) {
        session->committedTokens.clear();
        return fail(session, status, error);
      }
      session->cachePosition = index + 1;
      session->committedTokens.push_back(static_cast<LongType>(prompt[index]));
      {
        sd::graph::DspDiagnostics::LivePhaseUpdate upd;
        upd.phase = "prefill";
        upd.detail = "Evaluating prompt tokens on accelerator";
        upd.promptTokens = promptCount;
        upd.prefillDone = index + 1;
        upd.force = (index + 1 == promptCount);
        sd::graph::DspDiagnostics::getInstance().publishLivePhase(upd);
      }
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
    writeHostZeroElementNoSync(mask.get(), static_cast<LongType>(i));
  }
  mask->syncToDevice();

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

  session->decodeRecurrentCommitFlagPlanIndex = -1;
  if (!session->metadata.recurrentCommitFlag.empty()) {
    const int flagIdx = sd::dsp::runtime::detail::contextPlanInputIndex(
        session->decodeContext, session->metadata.recurrentCommitFlag);
    if (flagIdx >= 0) {
      session->decodeRecurrentCommitFlagPlanIndex = flagIdx;
      if (auto* plan = sd::dsp::runtime::detail::contextPlan(session->decodeContext);
          plan != nullptr) {
        plan->markExternalInputVariable(flagIdx);
      }
    }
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
  session->decodeRecurrentStatePlanIndices.clear();
  session->decodeRecurrentStateOutputIndices.clear();
#if defined(SD_VULKAN) && defined(HAVE_VULKAN) && HAVE_VULKAN
  session->decodeRecurrentD2DCache.clear();
#endif
  session->decodeRecurrentStatePlanIndices.reserve(session->metadata.recurrentStates.size());
  session->decodeRecurrentStateOutputIndices.reserve(session->metadata.recurrentStates.size());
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
    session->decodeRecurrentStatePlanIndices.push_back(inputIndex);
    session->decodeRecurrentStateOutputIndices.push_back(outputIndex);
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
  writeHostInt64ElementNoSync(inputIds, 0, session->metadata.padId);
  assignScalar(mask, maskFillValue(session->metadata.maskDataType));
  writeHostInt64ElementNoSync(positionOffset, 0, 0);
  writeHostInt64ElementNoSync(cachePosition, 0, 0);
  writeHostInt64ElementNoSync(actualLength, 0, 1);

  {
  // Coalesce all KV cache and recurrent state vkCmdFillBuffer clears into one
  // Vulkan command buffer + single vkQueueSubmit instead of ~48 one-shot submits.
  ScopedVulkanDeferredStepBatch resetDeferredBatch;
  auto resetPlanInputByIndexOrName = [&](int cachedIndex, const std::string& name) -> bool {
    const int index = cachedIndex >= 0
                          ? cachedIndex
                          : sd::dsp::runtime::detail::contextPlanInputIndex(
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

  const size_t expectedKvCount =
      session->metadata.kvKeyInputs.size() + session->metadata.kvValueInputs.size();
  if (session->decodeKvPlanArrays.size() == expectedKvCount) {
    for (NDArray* kvArr : session->decodeKvPlanArrays) {
      if (kvArr == nullptr) {
        if (error != nullptr) *error = "fixed execution reset encountered null KV input";
        return false;
      }
      assignScalar(kvArr, 0.0);
    }
  } else {
    for (const auto& name : session->metadata.kvKeyInputs) {
      if (!resetPlanInputByIndexOrName(-1, name)) return false;
    }
    for (const auto& name : session->metadata.kvValueInputs) {
      if (!resetPlanInputByIndexOrName(-1, name)) return false;
    }
  }
  const bool hasCachedRec =
      session->decodeRecurrentStatePlanIndices.size() == session->metadata.recurrentStates.size();
  for (size_t i = 0; i < session->metadata.recurrentStates.size(); ++i) {
    const int cachedIdx = hasCachedRec ? session->decodeRecurrentStatePlanIndices[i] : -1;
    if (!resetPlanInputByIndexOrName(cachedIdx, session->metadata.recurrentStates[i].input)) {
      return false;
    }
  }
  }

  session->hasPrompt = false;
  session->reachedEos = false;
  session->promptTokenCount = 0;
  session->cachePosition = 0;
  session->lastToken = -1;
  session->totalGenerated = 0;
  session->history.clear();
  session->committedTokens.clear();
  session->lastPrefillNanos = 0;
  session->lastPrefixCacheHitTokens = 0;
  session->lastPrefixCacheHitTier = 0;
  session->lastPrefixCacheLoadNanos = 0;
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
    // Recurrent states (conv_state and gdn_state) live in permanent session-owned
    // decodeOwned buffers updated between steps via D2D feedback copies (or in-place).
    // Registering them as device-managed BEFORE warmup capture lets the plan bind
    // directly to the live state buffers without allocating duplicate staging replicas
    // or issuing redundant D2D copies of 18x72KiB conv_state on every prefill/decode token.
    if (auto* plan = sd::dsp::runtime::detail::contextPlan(session->decodeContext);
        plan != nullptr) {
      if (NDArray* ownedRec = findNamed(session->decodeOwned, state.input);
          ownedRec != nullptr) {
        const int planIdx = sd::dsp::runtime::detail::contextPlanInputIndex(
            session->decodeContext, state.input);
        if (planIdx >= 0 && !plan->isDeviceManagedExternalInput(planIdx, ownedRec)) {
          plan->registerDeviceManagedExternalInput(ownedRec);
        }
      }
    }
  }

  DSP_DIAG(
      COMPILE,
      "SDX_FIXED_PLAN_INIT capacity=%d public_inputs=%zu",
      session->activeContextCapacity, session->decodePublic.size());
  sd::graph::DspDiagnostics::getInstance().resetLiveCompileCounters();
  {
    sd::graph::DspDiagnostics::LivePhaseUpdate upd;
    upd.phase = "plan_warmup";
    upd.detail = "Precompiling & warming fixed decode plan";
    upd.pass = 0;
    upd.totalPasses = kMaxFixedPlanConvergencePasses;
    upd.force = true;
    sd::graph::DspDiagnostics::getInstance().publishLivePhase(upd);
  }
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
    {
      sd::graph::DspDiagnostics::LivePhaseUpdate upd;
      upd.phase = "plan_warmup";
      upd.detail = "Freezing shapes & capturing replay graph";
      upd.pass = convergencePasses;
      upd.totalPasses = kMaxFixedPlanConvergencePasses;
      upd.planPhase = session->hasExecutionReport
                          ? session->lastExecutionReport.plan_phase
                          : -1;
      upd.force = true;
      sd::graph::DspDiagnostics::getInstance().publishLivePhase(upd);
    }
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

  const int32_t loadExecutionCount =
      session->lastExecutionReport.execution_count;
#if defined(SD_VULKAN) && defined(HAVE_VULKAN) && HAVE_VULKAN
  // Best-effort prewarm of Vulkan token-sampler shaders (greedy + standard sampled
  // chain) during startup plan warmup so turn-1 chat incurs zero mid-execution
  // shader loads or compilations at the end of prefill.
  if (NDArray* warmupLogits = sd::dsp::runtime::detail::contextOutputArray(
          session->decodeContext, session->decodeLogitsOutputIndex);
      warmupLogits != nullptr) {
    LongType dummyToken = -1;
    std::string prewarmError;
    const std::vector<LongType> dummyHistory{warmupToken};
    GenerationPolicy greedyPolicy;
    greedyPolicy.temperature = 0.0;
    if (!sampleFromLogits(
            warmupLogits, 0, dummyHistory, greedyPolicy, session->metadata, 0,
            session->samplerCompilationPolicy, &dummyToken, &prewarmError,
            &session->sessionSampler, &session->sessionSamplerPolicy)) {
      DSP_DIAG(COMPILE, "SDX_SAMPLER_PREWARM greedy skipped: %s", prewarmError.c_str());
    }
    prewarmError.clear();
    GenerationPolicy sampledPolicy;
    sampledPolicy.temperature = 0.7;
    sampledPolicy.topK = 40;
    sampledPolicy.topP = 0.9;
    sampledPolicy.repetitionPenalty = 1.05;
    sampledPolicy.seed = 42;
    if (!sampleFromLogits(
            warmupLogits, 0, dummyHistory, sampledPolicy, session->metadata, 0,
            session->samplerCompilationPolicy, &dummyToken, &prewarmError,
            &session->sessionSampler, &session->sessionSamplerPolicy)) {
      DSP_DIAG(COMPILE, "SDX_SAMPLER_PREWARM sampled skipped: %s", prewarmError.c_str());
    }
  }
#endif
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

  writeHostInt64ElementNoSync(inputIds, 0, session->lastToken);
  writeHostInt64ElementNoSync(positionOffset, 0, static_cast<LongType>(session->cachePosition));
  writeHostInt64ElementNoSync(cachePosition, 0, static_cast<LongType>(session->cachePosition));
  writeHostInt64ElementNoSync(actualLength, 0, static_cast<LongType>(1));
#if defined(SD_VULKAN) && defined(HAVE_VULKAN) && HAVE_VULKAN
  auto* decodePlanForSync = sd::dsp::runtime::detail::contextPlan(session->decodeContext);
  const bool deferNativeDecodeSyncToStaging =
      (decodePlanForSync != nullptr &&
       decodePlanForSync->getPlanPhase() == sd::graph::PlanPhase::REPLAYING);
#else
  const bool deferNativeDecodeSyncToStaging = false;
#endif
  if (!deferNativeDecodeSyncToStaging) {
    inputIds->syncToDevice();
    positionOffset->syncToDevice();
    cachePosition->syncToDevice();
    actualLength->syncToDevice();
  }

  auto generated =
      createArray({static_cast<LongType>(steps)}, DataType::INT64);
  auto tokenCount = createArray({1}, DataType::INT64);
  auto timing = createArray({10}, DataType::FLOAT32);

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
  config.recurrentCommitFlag =
      session->decodeRecurrentCommitFlagPlanIndex >= 0
          ? sd::dsp::runtime::detail::contextPlanInputArray(
                session->decodeContext,
                session->decodeRecurrentCommitFlagPlanIndex)
          : nullptr;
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
  {
    sd::graph::DspDiagnostics::LivePhaseUpdate upd;
    upd.phase = "decode";
    upd.detail = "Running autoregressive decode on accelerator";
    upd.promptTokens = session->promptTokenCount;
    upd.emittedTokens = before;
    upd.maxTokens = steps;
    upd.force = true;
    sd::graph::DspDiagnostics::getInstance().publishLivePhase(upd);
  }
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
    session->committedTokens.clear();
    return fail(
        session,
        SDX_STATUS_EXECUTION_FAILED,
        std::string("native autoregressive decode failed: ") + e.what());
  } catch (...) {
    safeSetErrorContext(1, "native autoregressive decode failed");
    session->cachePosition += *count - before;
    session->committedTokens.clear();
    return fail(
        session,
        SDX_STATUS_EXECUTION_FAILED,
        "native autoregressive decode failed");
  }

  tokenCount->syncToHost();
  const int32_t emitted =
      static_cast<int32_t>(tokenCount->e<LongType>(0));
  if (emitted != *count - before) {
    session->committedTokens.clear();
    return fail(
        session,
        SDX_STATUS_EXECUTION_FAILED,
        "native decode callback count does not match token count");
  }
  session->cachePosition += emitted;
  if (session->cachePosition >= 0 &&
      static_cast<size_t>(session->cachePosition) <= session->history.size()) {
    session->committedTokens.assign(
        session->history.begin(),
        session->history.begin() + static_cast<ptrdiff_t>(session->cachePosition));
  } else {
    session->committedTokens.clear();
  }
  const uint64_t nativeDecodeNanos = elapsedNanos(start, Clock::now());
  if (decodeNanos != nullptr) {
    *decodeNanos += nativeDecodeNanos;
  }
  DSP_DIAG(
      TIMING,
      "SDX_PHASE_END phase=native_decode elapsed_us=%llu emitted_tokens=%d",
      static_cast<unsigned long long>(nativeDecodeNanos / 1000ULL),
      emitted);
  {
    sd::graph::DspDiagnostics::LivePhaseUpdate upd;
    upd.phase = "idle";
    upd.promptTokens = session->promptTokenCount;
    upd.emittedTokens = emitted;
    upd.force = true;
    sd::graph::DspDiagnostics::getInstance().publishLivePhase(upd);
  }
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

uint64_t queryMobileAvailableMemoryBytes() {
#if defined(__ANDROID__)
  std::ifstream meminfo("/proc/meminfo");
  if (!meminfo.is_open()) return 0;
  std::string line;
  uint64_t memFreeBytes = 0;
  while (std::getline(meminfo, line)) {
    if (line.rfind("MemAvailable:", 0) == 0) {
      unsigned long long kb = 0;
      if (std::sscanf(line.c_str() + 13, "%llu", &kb) == 1 && kb > 0) {
        return static_cast<uint64_t>(kb) * 1024ULL;
      }
    } else if (line.rfind("MemFree:", 0) == 0) {
      unsigned long long kb = 0;
      if (std::sscanf(line.c_str() + 8, "%llu", &kb) == 1 && kb > 0) {
        memFreeBytes = static_cast<uint64_t>(kb) * 1024ULL;
      }
    }
  }
  return memFreeBytes;
#elif SDX_SESSION_IS_IOS && SDX_SESSION_HAS_OS_PROC
  return static_cast<uint64_t>(os_proc_available_memory());
#else
  return 0;
#endif
}

int32_t snapDownPowerOfTwoCapacity(int32_t value, int32_t minFloor) {
  if (value <= minFloor) return value;
  int32_t pow2 = 1;
  while (pow2 <= (value >> 1)) {
    pow2 <<= 1;
  }
  return std::max(minFloor, pow2);
}

int32_t resolveDefaultMobileContextCapacity(
    const sdx_generation_session_t* session,
    int32_t candidate) {
  if (session == nullptr || candidate <= 2) return candidate;

  auto readEnvLong = [](const char* primary, const char* legacy, long minVal, long maxVal,
                        long& out) -> bool {
    const char* raw = std::getenv(primary);
    if ((raw == nullptr || raw[0] == '\0') && legacy != nullptr) {
      raw = std::getenv(legacy);
    }
    if (raw == nullptr || raw[0] == '\0') return false;
    char* end = nullptr;
    const long parsed = std::strtol(raw, &end, 10);
    if (end != raw && parsed >= minVal && parsed <= maxVal) {
      out = parsed;
      return true;
    }
    return false;
  };

  int32_t maxDefaultCap = 2048;
  long envMax = 0;
  if (readEnvLong("ND4J_SDX_MOBILE_DEFAULT_MAX_CONTEXT",
                  "ND4J_SDX_ANDROID_DEFAULT_MAX_CONTEXT",
                  2L, static_cast<long>(std::numeric_limits<int32_t>::max()), envMax)) {
    maxDefaultCap = static_cast<int32_t>(envMax);
  }

  const uint64_t availBytes = queryMobileAvailableMemoryBytes();
  uint64_t kvBudgetBytes = 64ULL * 1024ULL * 1024ULL;
  long envBudgetMb = 0;
  if (readEnvLong("ND4J_SDX_MOBILE_KV_BUDGET_MB",
                  "ND4J_SDX_ANDROID_KV_BUDGET_MB",
                  8L, 4096L, envBudgetMb)) {
    kvBudgetBytes = static_cast<uint64_t>(envBudgetMb) * 1024ULL * 1024ULL;
  } else if (availBytes > 0) {
    // Scale KV budget to available mobile RAM / iOS Jetsam headroom (~1/16th,
    // capped at [16 MiB .. 256 MiB] and never exceeding 1/8th of available RAM).
    const uint64_t sixteenth = availBytes / 16ULL;
    const uint64_t eighth = availBytes / 8ULL;
    constexpr uint64_t kMinBudget = 16ULL * 1024ULL * 1024ULL;
    constexpr uint64_t kMaxBudget = 256ULL * 1024ULL * 1024ULL;
    kvBudgetBytes = std::min(kMaxBudget, std::max(kMinBudget, std::min(sixteenth, eighth)));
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
      const int32_t rawBudget = std::max(floorCap, static_cast<int32_t>(budgetCap));
      // Snap budget-clamped capacities to discrete power-of-2 buckets (256, 512, 1024, 2048...)
      // so fixed-shape DSP plans and SPIR-V caches stay reusable across runs and RAM levels.
      clamped = snapDownPowerOfTwoCapacity(rawBudget, floorCap);
    }
  }
  clamped = std::max<int32_t>(2, std::min(candidate, clamped));
  if (clamped != candidate) {
#if defined(__ANDROID__)
    const char* platformTag = "android";
#elif SDX_SESSION_IS_IOS
    const char* platformTag = "ios";
#else
    const char* platformTag = "desktop";
#endif
    DSP_DIAG(
        COMPILE,
        "SDX_MOBILE_DEFAULT_CONTEXT_CAP platform=%s raw=%d clamped=%d kv_bytes_per_token=%llu budget_mb=%llu avail_mb=%llu",
        platformTag, candidate, clamped, static_cast<unsigned long long>(bytesPerToken),
        static_cast<unsigned long long>(kvBudgetBytes / (1024ULL * 1024ULL)),
        static_cast<unsigned long long>(availBytes / (1024ULL * 1024ULL)));
  }
  return clamped;
}

// ── Content-addressed L3 on-disk KV + recurrent prefix cache (SDXK v1) ───────

constexpr uint32_t kSdxkMagic = 0x4B584453u;  // "SDXK"
constexpr uint32_t kSdxkVersion = 1u;
constexpr uint64_t kDefaultMobileKvPrefixCacheMaxBytes = 512ULL * 1024ULL * 1024ULL;
constexpr int32_t kDefaultMobileKvPrefixCacheMinTokens = 64;

struct SdxkHeader {
  uint32_t magic = kSdxkMagic;
  uint32_t version = kSdxkVersion;
  int32_t prefixLen = 0;
  uint32_t numKvTensors = 0;
  uint32_t numRecurrentTensors = 0;
  uint32_t kvElemBytes = 0;
  char saltHex[64]{};
  char tokenHashHex[64]{};
};

uint32_t sdxkCrc32Update(uint32_t crc, const void* data, size_t len) {
  static const std::array<std::array<uint32_t, 256>, 8> tables = []() {
    std::array<std::array<uint32_t, 256>, 8> t{};
    for (uint32_t i = 0; i < 256; ++i) {
      uint32_t c = i;
      for (int bit = 0; bit < 8; ++bit) {
        c = (c & 1u) ? (0xEDB88320u ^ (c >> 1)) : (c >> 1);
      }
      t[0][i] = c;
    }
    for (size_t k = 1; k < 8; ++k) {
      for (uint32_t i = 0; i < 256; ++i) {
        const uint32_t prev = t[k - 1][i];
        t[k][i] = (prev >> 8) ^ t[0][prev & 0xFFu];
      }
    }
    return t;
  }();
  const auto* bytes = static_cast<const uint8_t*>(data);
  uint32_t c = ~crc;
  size_t i = 0;
#if defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__
  while (i + 8 <= len) {
    uint32_t lo = 0;
    uint32_t hi = 0;
    std::memcpy(&lo, bytes + i, sizeof(lo));
    std::memcpy(&hi, bytes + i + 4, sizeof(hi));
    c ^= lo;
    c = tables[7][c & 0xFFu] ^ tables[6][(c >> 8) & 0xFFu] ^
        tables[5][(c >> 16) & 0xFFu] ^ tables[4][(c >> 24) & 0xFFu] ^
        tables[3][hi & 0xFFu] ^ tables[2][(hi >> 8) & 0xFFu] ^
        tables[1][(hi >> 16) & 0xFFu] ^ tables[0][(hi >> 24) & 0xFFu];
    i += 8;
  }
#endif
  for (; i < len; ++i) {
    c = tables[0][(c ^ bytes[i]) & 0xFFu] ^ (c >> 8);
  }
  return ~c;
}

std::string computeKvPrefixTokenHash(
    const std::string& saltHex,
    const int64_t* tokens,
    int32_t length) {
  std::vector<uint8_t> buf;
  buf.reserve(saltHex.size() + 1 + static_cast<size_t>(length) * sizeof(int64_t));
  buf.insert(buf.end(), saltHex.begin(), saltHex.end());
  buf.push_back(static_cast<uint8_t>('|'));
  for (int32_t i = 0; i < length; ++i) {
    uint64_t v = static_cast<uint64_t>(tokens[i]);
    for (int b = 0; b < 8; ++b) {
      buf.push_back(static_cast<uint8_t>((v >> (b * 8)) & 0xFFu));
    }
  }
  return sd::sha256Hex(buf.data(), buf.size());
}

std::string computeKvPrefixCacheSalt(
    const sdx_generation_session_t* session,
    const std::string& modelFingerprint) {
  std::string material = "SDXK-v1|fp=" + modelFingerprint +
                         "|profile=" + session->metadata.profile +
                         "|kvLayout=" + session->metadata.kvLayout +
                         "|kvDtype=" + std::to_string(static_cast<int>(session->metadata.kvDataType)) +
                         "|maskDtype=" + std::to_string(static_cast<int>(session->metadata.maskDataType));
  auto appendKv = [&](const char* tag,
                      const std::vector<std::string>& names,
                      const std::vector<std::vector<int64_t>>& templates) {
    material += "|";
    material += tag;
    material += "=" + std::to_string(names.size());
    for (size_t i = 0; i < names.size(); ++i) {
      material += "," + names[i];
      if (i < templates.size()) {
        for (int64_t d : templates[i]) {
          material += ":" + std::to_string(static_cast<long long>(d));
        }
      }
    }
  };
  appendKv("kvK", session->metadata.kvKeyInputs, session->metadata.kvKeyShapes);
  appendKv("kvV", session->metadata.kvValueInputs, session->metadata.kvValueShapes);
  material += "|rec=" + std::to_string(session->metadata.recurrentStates.size());
  for (const auto& state : session->metadata.recurrentStates) {
    material += "," + state.input + ":" +
                std::to_string(static_cast<int>(state.kind)) + ":" +
                std::to_string(static_cast<int>(state.dataType));
    for (int64_t d : state.shape) {
      material += ":" + std::to_string(static_cast<long long>(d));
    }
  }
  return sd::sha256Hex(material.data(), material.size());
}

void configureKvPrefixCache(
    sdx_generation_session_t* session,
    const sdx_generation_session_options_t* options) {
  if (session == nullptr) return;
  if (const char* envDisable = std::getenv("ND4J_SDX_KV_PREFIX_CACHE");
      envDisable != nullptr && envDisable[0] == '0') {
    session->kvPrefixCacheEnabled = false;
    return;
  }

  std::string dir;
  uint64_t maxBytes = kDefaultMobileKvPrefixCacheMaxBytes;
  int32_t minTokens = kDefaultMobileKvPrefixCacheMinTokens;
  int32_t enabledMode = 0;  // 0 = auto, >0 = enable, <0 = disable
  std::string fingerprint;

  if (options != nullptr) {
    const size_t sz = options->struct_size == 0
                          ? sizeof(sdx_generation_session_options_t)
                          : static_cast<size_t>(options->struct_size);
    if (sz >= offsetof(sdx_generation_session_options_t, kv_prefix_cache_directory) +
                  sizeof(options->kv_prefix_cache_directory) &&
        options->kv_prefix_cache_directory != nullptr &&
        options->kv_prefix_cache_directory[0] != '\0') {
      dir = options->kv_prefix_cache_directory;
    }
    if (sz >= offsetof(sdx_generation_session_options_t, kv_prefix_cache_max_bytes) +
                  sizeof(options->kv_prefix_cache_max_bytes) &&
        options->kv_prefix_cache_max_bytes > 0) {
      maxBytes = options->kv_prefix_cache_max_bytes;
    }
    if (sz >= offsetof(sdx_generation_session_options_t, kv_prefix_cache_min_tokens) +
                  sizeof(options->kv_prefix_cache_min_tokens) &&
        options->kv_prefix_cache_min_tokens > 0) {
      minTokens = options->kv_prefix_cache_min_tokens;
    }
    if (sz >= offsetof(sdx_generation_session_options_t, kv_prefix_cache_enabled) +
                  sizeof(options->kv_prefix_cache_enabled)) {
      enabledMode = options->kv_prefix_cache_enabled;
    }
    if (sz >= offsetof(sdx_generation_session_options_t, kv_prefix_cache_model_fingerprint) +
                  sizeof(options->kv_prefix_cache_model_fingerprint) &&
        options->kv_prefix_cache_model_fingerprint != nullptr &&
        options->kv_prefix_cache_model_fingerprint[0] != '\0') {
      fingerprint = options->kv_prefix_cache_model_fingerprint;
    }
  }

  if (enabledMode < 0) {
    session->kvPrefixCacheEnabled = false;
    return;
  }

  if (dir.empty()) {
#if defined(__ANDROID__) || defined(__APPLE__)
    const std::string deviceCache =
        sd::dsp::runtime::detail::modelDeviceCompilationCacheDirectory(session->model);
    if (!deviceCache.empty()) {
      dir = deviceCache + "/kv-prefix-cache";
    }
#endif
  }
  if (dir.empty()) {
    session->kvPrefixCacheEnabled = false;
    return;
  }

  if (fingerprint.empty()) {
    fingerprint = sd::dsp::runtime::detail::modelCacheFingerprint(session->model);
  }

#if SDX_SESSION_HAS_FILESYSTEM
  std::error_code ec;
  std::filesystem::create_directories(dir, ec);
  if (ec) {
    session->kvPrefixCacheEnabled = false;
    return;
  }
#if !defined(_WIN32)
  (void)::chmod(dir.c_str(), 0700);
#endif
  session->kvPrefixCacheEnabled = true;
  session->kvPrefixCacheDir = std::move(dir);
  session->kvPrefixCacheMaxBytes = maxBytes;
  session->kvPrefixCacheMinTokens = std::max<int32_t>(1, minTokens);
  session->kvPrefixCacheSalt = computeKvPrefixCacheSalt(session, fingerprint);
  DSP_DIAG(
      COMPILE,
      "SDX_KV_PREFIX_CACHE_INIT enabled=1 dir=%s max_mb=%llu min_tokens=%d salt=%.16s",
      session->kvPrefixCacheDir.c_str(),
      static_cast<unsigned long long>(session->kvPrefixCacheMaxBytes / (1024ULL * 1024ULL)),
      session->kvPrefixCacheMinTokens,
      session->kvPrefixCacheSalt.c_str());
#else
  session->kvPrefixCacheEnabled = false;
#endif
}

#if SDX_SESSION_HAS_FILESYSTEM
std::string sdxkSnapshotFilename(
    const std::string& saltHex,
    const std::string& tokenHashHex,
    int32_t prefixLen) {
  return "sdxk_" + saltHex.substr(0, 16) + "_" + tokenHashHex.substr(0, 32) + "_" +
         std::to_string(prefixLen) + ".kvk";
}

void evictKvDiskCacheIfNeeded(const std::string& dir, uint64_t maxBytes) {
  if (dir.empty() || maxBytes == 0) return;
  struct Entry {
    std::filesystem::path path;
    uint64_t bytes = 0;
    std::filesystem::file_time_type mtime{};
  };
  std::vector<Entry> entries;
  uint64_t totalBytes = 0;
  std::error_code ec;
  for (const auto& it : std::filesystem::directory_iterator(dir, ec)) {
    if (ec) break;
    if (!it.is_regular_file(ec)) continue;
    const std::string name = it.path().filename().string();
    if (name.size() < 5 || name.rfind("sdxk_", 0) != 0 ||
        name.compare(name.size() - 4, 4, ".kvk") != 0) {
      continue;
    }
    const uint64_t sz = static_cast<uint64_t>(it.file_size(ec));
    if (ec) continue;
    const auto mt = it.last_write_time(ec);
    if (ec) continue;
    entries.push_back(Entry{it.path(), sz, mt});
    totalBytes += sz;
  }
  if (totalBytes <= maxBytes) return;
  std::sort(entries.begin(), entries.end(),
            [](const Entry& a, const Entry& b) { return a.mtime < b.mtime; });
  for (const auto& e : entries) {
    if (totalBytes <= maxBytes) break;
    std::error_code rmEc;
    if (std::filesystem::remove(e.path, rmEc)) {
      totalBytes = totalBytes >= e.bytes ? (totalBytes - e.bytes) : 0;
    }
  }
}

bool savePrefixSnapshotToDisk(
    sdx_generation_session_t* session,
    int32_t prefixLen) {
  if (session == nullptr || !session->kvPrefixCacheEnabled ||
      session->kvPrefixCacheDir.empty() ||
      prefixLen < session->kvPrefixCacheMinTokens ||
      prefixLen > session->activeContextCapacity ||
      static_cast<int32_t>(session->committedTokens.size()) != prefixLen ||
      session->kvPrefixCacheSalt.size() != 64) {
    return false;
  }

  std::vector<int64_t> tokens64(static_cast<size_t>(prefixLen));
  for (int32_t i = 0; i < prefixLen; ++i) {
    tokens64[static_cast<size_t>(i)] = static_cast<int64_t>(session->committedTokens[static_cast<size_t>(i)]);
  }
  const std::string tokHash =
      computeKvPrefixTokenHash(session->kvPrefixCacheSalt, tokens64.data(), prefixLen);
  if (tokHash.size() != 64) return false;

  const std::filesystem::path finalPath =
      std::filesystem::path(session->kvPrefixCacheDir) /
      sdxkSnapshotFilename(session->kvPrefixCacheSalt, tokHash, prefixLen);
  std::error_code existsEc;
  if (std::filesystem::is_regular_file(finalPath, existsEc) && !existsEc) {
    std::error_code touchEc;
    std::filesystem::last_write_time(
        finalPath, std::filesystem::file_time_type::clock::now(), touchEc);
    return true;
  }

  if (sd::graph::dspHasDeviceMemory()) {
    void* stream = sd::graph::dspGetExecutionStream();
    if (stream != nullptr) {
      sd::graph::dspSynchronizeStream(stream);
    }
  }

  const size_t kvElemBytes = sd::DataTypeUtils::sizeOfElement(session->metadata.kvDataType);
  if (kvElemBytes == 0 && !session->decodeKvPlanArrays.empty()) return false;

  SdxkHeader header{};
  header.magic = kSdxkMagic;
  header.version = kSdxkVersion;
  header.prefixLen = prefixLen;
  header.numKvTensors = static_cast<uint32_t>(session->decodeKvPlanArrays.size());
  header.numRecurrentTensors = static_cast<uint32_t>(session->metadata.recurrentStates.size());
  header.kvElemBytes = static_cast<uint32_t>(kvElemBytes);
  std::memcpy(header.saltHex, session->kvPrefixCacheSalt.data(), 64);
  std::memcpy(header.tokenHashHex, tokHash.data(), 64);

  static std::atomic<uint64_t> sTmpSeq{0};
  const uint64_t seq = sTmpSeq.fetch_add(1, std::memory_order_relaxed);
#if !defined(_WIN32)
  const long pid = static_cast<long>(::getpid());
#else
  const long pid = 0;
#endif
  const std::filesystem::path tmpPath =
      std::filesystem::path(session->kvPrefixCacheDir) /
      (".sdxk_" + std::to_string(pid) + "_" + std::to_string(seq) + ".tmp");

  std::ofstream out(tmpPath, std::ios::binary | std::ios::trunc);
  if (!out.is_open()) return false;

  uint32_t crc = 0;
  auto writeChecked = [&](const void* ptr, size_t bytes) -> bool {
    if (bytes == 0) return true;
    out.write(reinterpret_cast<const char*>(ptr), static_cast<std::streamsize>(bytes));
    if (!out.good()) return false;
    crc = sdxkCrc32Update(crc, ptr, bytes);
    return true;
  };

  bool ok = writeChecked(&header, sizeof(header));
  for (size_t i = 0; ok && i < session->decodeKvPlanArrays.size(); ++i) {
    NDArray* kvArr = session->decodeKvPlanArrays[i];
    if (kvArr == nullptr || kvArr->rankOf() != 4 || kvArr->ordering() != 'c' ||
        kvArr->sizeAt(0) != 1 || kvArr->sizeAt(1) < prefixLen) {
      ok = false;
      break;
    }
    kvArr->syncToHost();
    const void* src = kvArr->dataBuffer() != nullptr ? kvArr->dataBuffer()->primary() : nullptr;
    const uint64_t sliceBytes =
        static_cast<uint64_t>(prefixLen) *
        static_cast<uint64_t>(kvArr->sizeAt(2)) *
        static_cast<uint64_t>(kvArr->sizeAt(3)) *
        static_cast<uint64_t>(kvElemBytes);
    if (src == nullptr || kvArr->dataBuffer()->getLenInBytes() < sliceBytes) {
      ok = false;
      break;
    }
    ok = writeChecked(&sliceBytes, sizeof(sliceBytes)) &&
         writeChecked(src, static_cast<size_t>(sliceBytes));
  }

  for (size_t i = 0; ok && i < session->metadata.recurrentStates.size(); ++i) {
    const auto& state = session->metadata.recurrentStates[i];
    const int inIdx = (i < session->decodeRecurrentStatePlanIndices.size())
                          ? session->decodeRecurrentStatePlanIndices[i]
                          : sd::dsp::runtime::detail::contextPlanInputIndex(
                                session->decodeContext, state.input);
    NDArray* recArr = inIdx >= 0
                          ? sd::dsp::runtime::detail::contextPlanInputArray(
                                session->decodeContext, inIdx)
                          : findNamed(session->decodeOwned, state.input);
    if (recArr == nullptr || recArr->dataBuffer() == nullptr) {
      ok = false;
      break;
    }
    recArr->syncToHost();
    const void* src = recArr->dataBuffer()->primary();
    const uint64_t stateBytes = static_cast<uint64_t>(recArr->dataBuffer()->getLenInBytes());
    if (src == nullptr || stateBytes == 0) {
      ok = false;
      break;
    }
    ok = writeChecked(&stateBytes, sizeof(stateBytes)) &&
         writeChecked(src, static_cast<size_t>(stateBytes));
  }

  if (ok) {
    out.write(reinterpret_cast<const char*>(&crc), sizeof(crc));
    out.flush();
    ok = out.good();
  }
  out.close();

  if (!ok) {
    std::error_code rmEc;
    std::filesystem::remove(tmpPath, rmEc);
    return false;
  }
#if !defined(_WIN32)
  (void)::chmod(tmpPath.c_str(), 0600);
#endif
  std::error_code renameEc;
  std::filesystem::rename(tmpPath, finalPath, renameEc);
  if (renameEc) {
    std::error_code rmEc;
    std::filesystem::remove(tmpPath, rmEc);
    return false;
  }
  evictKvDiskCacheIfNeeded(session->kvPrefixCacheDir, session->kvPrefixCacheMaxBytes);
  DSP_DIAG(
      TIMING,
      "SDX_KV_PREFIX_CACHE_SAVE prefix_tokens=%d file=%s",
      prefixLen,
      finalPath.filename().string().c_str());
  return true;
}

int32_t tryRestorePrefixFromDisk(
    sdx_generation_session_t* session,
    const int64_t* prompt,
    int32_t minExclusiveLen,
    int32_t maxInclusiveLen,
    uint64_t* loadNanosOut) {
  if (session == nullptr || !session->kvPrefixCacheEnabled ||
      session->kvPrefixCacheDir.empty() ||
      session->kvPrefixCacheSalt.size() != 64 ||
      prompt == nullptr || maxInclusiveLen <= minExclusiveLen) {
    return 0;
  }

  const std::string saltPrefix = "sdxk_" + session->kvPrefixCacheSalt.substr(0, 16) + "_";
  std::set<int32_t, std::greater<int32_t>> candidateLengths;
  std::error_code ec;
  for (const auto& entry : std::filesystem::directory_iterator(session->kvPrefixCacheDir, ec)) {
    if (ec) break;
    if (!entry.is_regular_file(ec)) continue;
    const std::string name = entry.path().filename().string();
    if (name.rfind(saltPrefix, 0) != 0 || name.size() < 5 ||
        name.compare(name.size() - 4, 4, ".kvk") != 0) {
      continue;
    }
    const size_t lastUnderscore = name.rfind('_');
    if (lastUnderscore == std::string::npos || lastUnderscore + 1 >= name.size() - 4) {
      continue;
    }
    const std::string lenStr =
        name.substr(lastUnderscore + 1, name.size() - 4 - (lastUnderscore + 1));
    char* end = nullptr;
    const long parsed = std::strtol(lenStr.c_str(), &end, 10);
    if (end != lenStr.c_str() && *end == '\0' &&
        parsed > minExclusiveLen && parsed <= maxInclusiveLen &&
        parsed < session->activeContextCapacity) {
      candidateLengths.insert(static_cast<int32_t>(parsed));
    }
  }
  if (candidateLengths.empty()) return 0;

  const size_t kvElemBytes = sd::DataTypeUtils::sizeOfElement(session->metadata.kvDataType);

  for (int32_t candLen : candidateLengths) {
    const std::string tokHash =
        computeKvPrefixTokenHash(session->kvPrefixCacheSalt, prompt, candLen);
    if (tokHash.size() != 64) continue;
    const std::filesystem::path candidatePath =
        std::filesystem::path(session->kvPrefixCacheDir) /
        sdxkSnapshotFilename(session->kvPrefixCacheSalt, tokHash, candLen);
    std::error_code existEc;
    if (!std::filesystem::is_regular_file(candidatePath, existEc) || existEc) {
      continue;
    }

    const auto loadStart = Clock::now();
    std::ifstream in(candidatePath, std::ios::binary);
    if (!in.is_open()) continue;

    SdxkHeader header{};
    in.read(reinterpret_cast<char*>(&header), sizeof(header));
    bool valid =
        in.good() &&
        header.magic == kSdxkMagic &&
        header.version == kSdxkVersion &&
        header.prefixLen == candLen &&
        header.numKvTensors == session->decodeKvPlanArrays.size() &&
        header.numRecurrentTensors == session->metadata.recurrentStates.size() &&
        header.kvElemBytes == kvElemBytes &&
        std::memcmp(header.saltHex, session->kvPrefixCacheSalt.data(), 64) == 0 &&
        std::memcmp(header.tokenHashHex, tokHash.data(), 64) == 0;

    std::vector<std::vector<uint8_t>> kvPayloads;
    std::vector<std::vector<uint8_t>> recPayloads;
    uint32_t computedCrc = valid ? sdxkCrc32Update(0, &header, sizeof(header)) : 0;

    if (valid) {
      kvPayloads.resize(header.numKvTensors);
      for (size_t i = 0; valid && i < header.numKvTensors; ++i) {
        NDArray* kvArr = session->decodeKvPlanArrays[i];
        if (kvArr == nullptr || kvArr->rankOf() != 4 || kvArr->ordering() != 'c' ||
            kvArr->sizeAt(0) != 1 || kvArr->sizeAt(1) < candLen) {
          valid = false;
          break;
        }
        const uint64_t expectedBytes =
            static_cast<uint64_t>(candLen) *
            static_cast<uint64_t>(kvArr->sizeAt(2)) *
            static_cast<uint64_t>(kvArr->sizeAt(3)) *
            static_cast<uint64_t>(kvElemBytes);
        uint64_t storedBytes = 0;
        in.read(reinterpret_cast<char*>(&storedBytes), sizeof(storedBytes));
        if (!in.good() || storedBytes != expectedBytes) {
          valid = false;
          break;
        }
        computedCrc = sdxkCrc32Update(computedCrc, &storedBytes, sizeof(storedBytes));
        kvPayloads[i].resize(static_cast<size_t>(storedBytes));
        if (storedBytes > 0) {
          in.read(reinterpret_cast<char*>(kvPayloads[i].data()),
                  static_cast<std::streamsize>(storedBytes));
          if (!in.good()) {
            valid = false;
            break;
          }
          computedCrc = sdxkCrc32Update(computedCrc, kvPayloads[i].data(), kvPayloads[i].size());
        }
      }
    }

    if (valid) {
      recPayloads.resize(header.numRecurrentTensors);
      for (size_t i = 0; valid && i < header.numRecurrentTensors; ++i) {
        const auto& state = session->metadata.recurrentStates[i];
        const int inIdx = (i < session->decodeRecurrentStatePlanIndices.size())
                              ? session->decodeRecurrentStatePlanIndices[i]
                              : sd::dsp::runtime::detail::contextPlanInputIndex(
                                    session->decodeContext, state.input);
        NDArray* recArr = inIdx >= 0
                              ? sd::dsp::runtime::detail::contextPlanInputArray(
                                    session->decodeContext, inIdx)
                              : findNamed(session->decodeOwned, state.input);
        if (recArr == nullptr || recArr->dataBuffer() == nullptr) {
          valid = false;
          break;
        }
        const uint64_t expectedBytes =
            static_cast<uint64_t>(recArr->dataBuffer()->getLenInBytes());
        uint64_t storedBytes = 0;
        in.read(reinterpret_cast<char*>(&storedBytes), sizeof(storedBytes));
        if (!in.good() || storedBytes != expectedBytes) {
          valid = false;
          break;
        }
        computedCrc = sdxkCrc32Update(computedCrc, &storedBytes, sizeof(storedBytes));
        recPayloads[i].resize(static_cast<size_t>(storedBytes));
        if (storedBytes > 0) {
          in.read(reinterpret_cast<char*>(recPayloads[i].data()),
                  static_cast<std::streamsize>(storedBytes));
          if (!in.good()) {
            valid = false;
            break;
          }
          computedCrc = sdxkCrc32Update(computedCrc, recPayloads[i].data(), recPayloads[i].size());
        }
      }
    }

    if (valid) {
      uint32_t storedCrc = 0;
      in.read(reinterpret_cast<char*>(&storedCrc), sizeof(storedCrc));
      valid = in.good() && storedCrc == computedCrc;
    }
    in.close();

    if (!valid) {
      // Auto-purge corrupt/truncated snapshot and continue searching shorter prefixes.
      std::error_code rmEc;
      std::filesystem::remove(candidatePath, rmEc);
      continue;
    }

    // Apply verified KV slices and recurrent states into the session buffers.
    if (sd::graph::dspHasDeviceMemory()) {
      void* stream = sd::graph::dspGetExecutionStream();
      if (stream != nullptr) {
        sd::graph::dspSynchronizeStream(stream);
      }
    }

    const size_t numKeys = session->metadata.kvKeyInputs.size();
    for (size_t i = 0; i < session->decodeKvPlanArrays.size(); ++i) {
      NDArray* planKv = session->decodeKvPlanArrays[i];
      planKv->dataBuffer()->allocatePrimary();
      if (void* dst = planKv->dataBuffer()->primary(); dst != nullptr && !kvPayloads[i].empty()) {
        std::memcpy(dst, kvPayloads[i].data(), kvPayloads[i].size());
        planKv->tickWriteHost();
        planKv->syncToDevice();
      }
      const std::string& name =
          i < numKeys ? session->metadata.kvKeyInputs[i]
                      : session->metadata.kvValueInputs[i - numKeys];
      if (NDArray* ownedKv = findNamed(session->decodeOwned, name);
          ownedKv != nullptr && ownedKv != planKv && !kvPayloads[i].empty()) {
        ownedKv->dataBuffer()->allocatePrimary();
        if (void* dst = ownedKv->dataBuffer()->primary(); dst != nullptr) {
          std::memcpy(dst, kvPayloads[i].data(), kvPayloads[i].size());
          ownedKv->tickWriteHost();
          ownedKv->syncToDevice();
        }
      }
    }

    for (size_t i = 0; i < session->metadata.recurrentStates.size(); ++i) {
      const auto& state = session->metadata.recurrentStates[i];
      const int inIdx = (i < session->decodeRecurrentStatePlanIndices.size())
                            ? session->decodeRecurrentStatePlanIndices[i]
                            : sd::dsp::runtime::detail::contextPlanInputIndex(
                                  session->decodeContext, state.input);
      NDArray* planRec = inIdx >= 0
                             ? sd::dsp::runtime::detail::contextPlanInputArray(
                                   session->decodeContext, inIdx)
                             : nullptr;
      if (planRec != nullptr && !recPayloads[i].empty()) {
        planRec->dataBuffer()->allocatePrimary();
        if (void* dst = planRec->dataBuffer()->primary(); dst != nullptr) {
          std::memcpy(dst, recPayloads[i].data(), recPayloads[i].size());
          planRec->tickWriteHost();
          planRec->syncToDevice();
        }
      }
      if (NDArray* ownedRec = findNamed(session->decodeOwned, state.input);
          ownedRec != nullptr && ownedRec != planRec && !recPayloads[i].empty()) {
        ownedRec->dataBuffer()->allocatePrimary();
        if (void* dst = ownedRec->dataBuffer()->primary(); dst != nullptr) {
          std::memcpy(dst, recPayloads[i].data(), recPayloads[i].size());
          ownedRec->tickWriteHost();
          ownedRec->syncToDevice();
        }
      }
    }

    std::error_code touchEc;
    std::filesystem::last_write_time(
        candidatePath, std::filesystem::file_time_type::clock::now(), touchEc);

    session->cachePosition = candLen;
    session->committedTokens.resize(static_cast<size_t>(candLen));
    for (int32_t i = 0; i < candLen; ++i) {
      session->committedTokens[static_cast<size_t>(i)] = static_cast<LongType>(prompt[i]);
    }
    const uint64_t loadNanos = elapsedNanos(loadStart, Clock::now());
    if (loadNanosOut != nullptr) *loadNanosOut = loadNanos;
    DSP_DIAG(
        TIMING,
        "SDX_KV_PREFIX_CACHE_HIT tier=L3_DISK restored_tokens=%d load_us=%llu file=%s",
        candLen,
        static_cast<unsigned long long>(loadNanos / 1000ULL),
        candidatePath.filename().string().c_str());
    return candLen;
  }
  return 0;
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
  constexpr size_t kMinSessionOptionsSize =
      offsetof(sdx_generation_session_options_t, fixed_context_capacity) +
      sizeof(int32_t);
  if (options != nullptr &&
      !compatibleStructSize(options->struct_size, kMinSessionOptionsSize)) {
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
  // Mobile providers with fixedTextContextCapacity == 0 (Android Vulkan, Hexagon,
  // Tensor G5, iOS Metal/CoreML) inherit the raw model context_length (up to 262144
  // for Qwen3.5), which would preallocate 3-6+ GiB of fixed KV cache tensors on UMA
  // and trigger an immediate Android LMKD or iOS Jetsam OOM kill during model load.
  const bool explicitMobileClampEnv =
      (std::getenv("ND4J_SDX_MOBILE_DEFAULT_MAX_CONTEXT") != nullptr &&
       std::getenv("ND4J_SDX_MOBILE_DEFAULT_MAX_CONTEXT")[0] != '\0') ||
      (std::getenv("ND4J_SDX_MOBILE_KV_BUDGET_MB") != nullptr &&
       std::getenv("ND4J_SDX_MOBILE_KV_BUDGET_MB")[0] != '\0');
  if (requestedCapacity == 0 && session->activeContextCapacity >= 2 &&
      (SDX_SESSION_IS_MOBILE || explicitMobileClampEnv)) {
    session->activeContextCapacity = resolveDefaultMobileContextCapacity(
        session.get(), session->activeContextCapacity);
  }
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
  configureKvPrefixCache(session.get(), options);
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

  // Resolve L1 (in-session live KV+recurrent) and L3 (content-addressed disk)
  // prefix reuse. Always leave at least the final prompt token to prefill so
  // fresh logits are computed for sampling.
  const int32_t maxReusable = std::max<int32_t>(0, effectivePromptCount - 1);
  int32_t reuseLen = 0;
  int32_t hitTier = 0;
  uint64_t diskLoadNanos = 0;

  if (session->decodeReady && maxReusable > 0 &&
      !session->committedTokens.empty() &&
      session->cachePosition == static_cast<int32_t>(session->committedTokens.size())) {
    const int32_t liveLen = static_cast<int32_t>(session->committedTokens.size());
    int32_t common = 0;
    while (common < liveLen && common < maxReusable &&
           session->committedTokens[static_cast<size_t>(common)] ==
               static_cast<LongType>(effectivePrompt[common])) {
      ++common;
    }
    const bool pureKv = session->metadata.recurrentStates.empty();
    if (pureKv && common > 0) {
      reuseLen = common;
      hitTier = 1;
    } else if (!pureKv && common == liveLen && common > 0) {
      // Hybrid recurrent models (GDN/Conv1D) can reuse live state directly at
      // the exact committed recurrent checkpoint.
      reuseLen = liveLen;
      hitTier = 1;
    }
  }

#if SDX_SESSION_HAS_FILESYSTEM
  if (session->kvPrefixCacheEnabled && reuseLen < maxReusable) {
    uint64_t restoredLoadNanos = 0;
    const int32_t diskRestored = tryRestorePrefixFromDisk(
        session, effectivePrompt, reuseLen, maxReusable, &restoredLoadNanos);
    if (diskRestored > reuseLen) {
      reuseLen = diskRestored;
      hitTier = 2;
      diskLoadNanos = restoredLoadNanos;
    }
  }
#endif

  if (reuseLen == 0) {
    if (!resetFixedExecutionState(session, &error)) {
      return fail(session, SDX_STATUS_EXECUTION_FAILED, error);
    }
  } else {
    session->hasPrompt = false;
    session->reachedEos = false;
    session->promptTokenCount = 0;
    session->cachePosition = reuseLen;
    session->committedTokens.resize(static_cast<size_t>(reuseLen));
    session->lastToken = -1;
    session->totalGenerated = 0;
    session->history.clear();
    session->lastPrefillNanos = 0;
    session->hasExecutionReport = false;
    session->lastExecutionReport = {};
  }
  session->lastPrefixCacheHitTokens = reuseLen;
  session->lastPrefixCacheHitTier = hitTier;
  session->lastPrefixCacheLoadNanos = diskLoadNanos;
  session->decodeReady = true;
  session->cancelRequested.store(false, std::memory_order_release);
  DSP_DIAG(
      TIMING,
      "SDX_FIXED_CONTEXT prompt_tokens=%d effective_prompt_tokens=%d dropped_prompt_tokens=%d reused_prefix=%d hit_tier=%d generation_capacity=%d active=%d model_context=%d",
      numPromptTokens,
      effectivePromptCount,
      droppedPromptTokens,
      reuseLen,
      hitTier,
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
      reuseLen,
      policy,
      callbacks,
      outTokenIds,
      outCapacity,
      outCount);
  if (status != SDX_STATUS_OK) return status;

#if SDX_SESSION_HAS_FILESYSTEM
  // Persist prompt-boundary snapshot (system prompt + conversation prefix) if
  // new tokens were prefilled so subsequent regenerations/restarts skip prefill.
  if (!cancellationRequested(session, callbacks) &&
      session->kvPrefixCacheEnabled &&
      effectivePromptCount > reuseLen &&
      effectivePromptCount >= session->kvPrefixCacheMinTokens &&
      static_cast<int32_t>(session->committedTokens.size()) == effectivePromptCount) {
    (void)savePrefixSnapshotToDisk(session, effectivePromptCount);
  }
#endif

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

  const sdx_status_t decodeStatus = continueLocked(
      session,
      policy,
      callbacks,
      outTokenIds,
      outCapacity,
      outCount,
      outReport,
      true);
#if SDX_SESSION_HAS_FILESYSTEM
  // Persist end-of-turn snapshot (prompt + committed decode tokens) so the next
  // turn survives app restart/LMKD kill with zero re-prefill of prior turns.
  if (decodeStatus == SDX_STATUS_OK &&
      session->kvPrefixCacheEnabled &&
      session->cachePosition > effectivePromptCount &&
      session->cachePosition >= session->kvPrefixCacheMinTokens &&
      static_cast<int32_t>(session->committedTokens.size()) == session->cachePosition) {
    (void)savePrefixSnapshotToDisk(session, session->cachePosition);
  }
#endif
  return decodeStatus;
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
