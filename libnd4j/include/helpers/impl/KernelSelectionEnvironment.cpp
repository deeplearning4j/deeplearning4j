/* ******************************************************************************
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

#include <helpers/KernelSelectionEnvironment.h>
#include <helpers/KernelAutoTuner.h>
#include <ops/declarable/DeclarableOp.h>
#include <ops/declarable/OpRegistrator.h>

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <sstream>

namespace sd {
namespace ops {
namespace platforms {
SD_BACKEND_PLATFORMS_INLINE_NAMESPACE_BEGIN

// Use lazy initialization to avoid static initialization order fiasco.
// All state is wrapped in a function-local static struct that's only
// initialized on first access.
struct KernelSelectionState {
  bool initialized = false;
  bool autoTuneEnabled = false;
  bool verbose = false;
  samediff::Engine forcedEngine = DEFAULT_ENGINE;
  bool hasForcedEngine = false;
  std::vector<samediff::Engine> disabledEngines;
  std::string cachePath;
  std::vector<std::string> pluginPaths;
  bool pluginAutoLoad = false;
};

static KernelSelectionState& getState() {
  static KernelSelectionState state;
  return state;
}

void KernelSelectionEnvironment::initialize() {
  auto& state = getState();
  if (state.initialized) return;

  // SD_KERNEL_AUTOTUNE
  const char* autoTuneEnv = std::getenv("SD_KERNEL_AUTOTUNE");
  if (autoTuneEnv != nullptr) {
    std::string val(autoTuneEnv);
    state.autoTuneEnabled = (val == "1" || val == "true" || val == "TRUE");
  }

  // SD_KERNEL_VERBOSE
  const char* verboseEnv = std::getenv("SD_KERNEL_VERBOSE");
  if (verboseEnv != nullptr) {
    std::string val(verboseEnv);
    state.verbose = (val == "1" || val == "true" || val == "TRUE");
  }

  // SD_KERNEL_FORCE_ENGINE
  const char* forceEnv = std::getenv("SD_KERNEL_FORCE_ENGINE");
  if (forceEnv != nullptr) {
    state.forcedEngine = engineFromString(forceEnv);
    state.hasForcedEngine = state.forcedEngine != samediff::ENGINE_ANY;
  }

  // SD_KERNEL_DISABLE_ENGINES
  const char* disableEnv = std::getenv("SD_KERNEL_DISABLE_ENGINES");
  if (disableEnv != nullptr) {
    std::string val(disableEnv);
    std::stringstream ss(val);
    std::string engine;
    while (std::getline(ss, engine, ',')) {
      // Trim whitespace
      engine.erase(0, engine.find_first_not_of(" \t"));
      engine.erase(engine.find_last_not_of(" \t") + 1);
      if (!engine.empty()) {
        state.disabledEngines.push_back(engineFromString(engine));
      }
    }
  }

  // SD_KERNEL_CACHE_PATH
  const char* cacheEnv = std::getenv("SD_KERNEL_CACHE_PATH");
  if (cacheEnv != nullptr) {
    state.cachePath = cacheEnv;
    KernelPerformanceRegistry::getInstance().setCachePath(state.cachePath);
    KernelPerformanceRegistry::getInstance().loadFromFile(state.cachePath);
  }

  // SD_KERNEL_PLUGIN_PATH
  const char* pluginPathEnv = std::getenv("SD_KERNEL_PLUGIN_PATH");
  if (pluginPathEnv != nullptr) {
    std::string val(pluginPathEnv);
#ifdef _WIN32
    char delimiter = ';';
#else
    char delimiter = ':';
#endif
    std::stringstream ss(val);
    std::string path;
    while (std::getline(ss, path, delimiter)) {
      if (!path.empty()) {
        state.pluginPaths.push_back(path);
      }
    }
  }

  // SD_KERNEL_PLUGIN_AUTO
  const char* pluginAutoEnv = std::getenv("SD_KERNEL_PLUGIN_AUTO");
  if (pluginAutoEnv != nullptr) {
    std::string val(pluginAutoEnv);
    state.pluginAutoLoad = (val == "1" || val == "true" || val == "TRUE");
  }

  // Configure the global KernelSelectionConfig
  const char* warmupEnv = std::getenv("SD_KERNEL_WARMUP_RUNS");
  if (warmupEnv != nullptr) {
    try {
      KernelSelectionConfig::global().warmupRuns = std::stoi(warmupEnv);
    } catch (...) {
      // Ignore invalid value
    }
  }

  const char* benchmarkEnv = std::getenv("SD_KERNEL_BENCHMARK_RUNS");
  if (benchmarkEnv != nullptr) {
    try {
      KernelSelectionConfig::global().benchmarkRuns = std::stoi(benchmarkEnv);
    } catch (...) {
      // Ignore invalid value
    }
  }

  KernelSelectionConfig::global().verbose = state.verbose;

  state.initialized = true;
}

bool KernelSelectionEnvironment::isAutoTuneEnabled() {
  initialize();
  return getState().autoTuneEnabled;
}

bool KernelSelectionEnvironment::isVerbose() {
  initialize();
  return getState().verbose;
}

samediff::Engine KernelSelectionEnvironment::getForcedEngine() {
  initialize();
  return getState().forcedEngine;
}

bool KernelSelectionEnvironment::hasForcedEngine() {
  initialize();
  return getState().hasForcedEngine;
}

bool KernelSelectionEnvironment::isEngineDisabled(samediff::Engine engine) {
  initialize();
  auto& state = getState();
  return std::find(state.disabledEngines.begin(), state.disabledEngines.end(), engine) !=
         state.disabledEngines.end();
}

const std::string& KernelSelectionEnvironment::getCachePath() {
  initialize();
  return getState().cachePath;
}

const std::vector<std::string>& KernelSelectionEnvironment::getPluginPaths() {
  initialize();
  return getState().pluginPaths;
}

bool KernelSelectionEnvironment::isPluginAutoLoadEnabled() {
  initialize();
  return getState().pluginAutoLoad;
}

samediff::Engine KernelSelectionEnvironment::engineFromString(
    const std::string& name) {
  std::string lower = name;
  std::transform(lower.begin(), lower.end(), lower.begin(),
                 [](unsigned char value) {
                   return static_cast<char>(std::tolower(value));
                 });

  if (lower == "default" || lower == "native") return DEFAULT_ENGINE;
  if (lower == "cpu") return samediff::ENGINE_CPU;
  if (lower == "cuda") return samediff::ENGINE_CUDA;
  if (lower == "tpu" || lower == "pjrt") return samediff::ENGINE_TPU;
  if (lower == "zluda_amd" || lower == "zluda-amd")
    return samediff::ENGINE_ZLUDA_AMD;
  if (lower == "zluda_intel" || lower == "zluda-intel")
    return samediff::ENGINE_ZLUDA_INTEL;
  if (lower == "metal") return samediff::ENGINE_METAL;
  if (lower == "vulkan") return samediff::ENGINE_VULKAN;
  if (lower == "opencl") return samediff::ENGINE_OPENCL;
  if (lower == "vlm") return samediff::ENGINE_VLM;
  if (lower == "mps") return samediff::ENGINE_MPS;
  if (lower == "accelerate") return samediff::ENGINE_ACCELERATE;
  if (lower == "onednn" || lower == "mkldnn" || lower == "mkl")
    return samediff::ENGINE_ONEDNN;
  if (lower == "arm" || lower == "armcompute")
    return samediff::ENGINE_ARM;
  if (lower == "mlir") return samediff::ENGINE_MLIR;
  if (lower == "any" || lower == "auto") return samediff::ENGINE_ANY;

  const std::string message =
      "Unknown kernel engine '" + name + "'";
  THROW_EXCEPTION(message.c_str());
  return samediff::ENGINE_ANY;
}

std::string KernelSelectionEnvironment::engineToString(
    samediff::Engine engine) {
  return samediff::getEngineName(engine);
}

void KernelSelectionEnvironment::reinitialize() {
  getState() = KernelSelectionState{};
  initialize();
}

// KernelDispatchHelper implementation

int KernelDispatchHelper::helperEngines(const samediff::Engine*& engines) {
  // Fixed, documented order (see KernelSelectionEnvironment.h). The artifact's
  // own engine first, then the vendor libraries a CPU artifact can co-build.
  static constexpr samediff::Engine kCpuArtifactOrder[kMaxHelperEngines] = {
      samediff::ENGINE_CPU, samediff::ENGINE_ONEDNN, samediff::ENGINE_ARM,
      samediff::ENGINE_ACCELERATE, samediff::ENGINE_MLIR, samediff::ENGINE_MPS};
  static constexpr samediff::Engine kDeviceArtifactOrder[1] = {DEFAULT_ENGINE};
  if (DEFAULT_ENGINE == samediff::ENGINE_CPU) {
    engines = kCpuArtifactOrder;
    return kMaxHelperEngines;
  }
  engines = kDeviceArtifactOrder;
  return 1;
}

bool KernelDispatchHelper::helperEngineEnabled(samediff::Engine engine, bool useONEDNN, bool useMPS,
                                               bool useAccelerate) {
  switch (engine) {
    case samediff::ENGINE_ONEDNN: return useONEDNN;
    case samediff::ENGINE_MPS: return useMPS;
    case samediff::ENGINE_ACCELERATE: return useAccelerate;
    default: return true;  // CPU, ARM, MLIR, device engines: build-time only
  }
}

bool KernelDispatchHelper::isHelperEngineAdmitted(samediff::Engine engine, sd::graph::Context& context) {
  const samediff::Engine* engines = nullptr;
  const int count = helperEngines(engines);
  if (std::find(engines, engines + count, engine) == engines + count) return false;
  return !KernelSelectionEnvironment::isEngineDisabled(engine) &&
         helperEngineEnabled(engine, context.isUseONEDNN(), context.isUseMPS(), context.isUseAccelerate());
}

// Walks helperEngines() in order: one (hash, engine) lookup per admitted engine,
// selecting into the caller's fixed array. Never allocates.
static int selectUsableHelpers(OpRegistrator& registrator, LongType hash, sd::graph::Context& context,
                               PlatformHelper** usable, bool firstOnly) {
  const samediff::Engine* engines = nullptr;
  const int engineCount = KernelDispatchHelper::helperEngines(engines);
  const bool useONEDNN = context.isUseONEDNN();
  const bool useMPS = context.isUseMPS();
  const bool useAccelerate = context.isUseAccelerate();
  int count = 0;
  for (int i = 0; i < engineCount; ++i) {
    const auto engine = engines[i];
    if (!KernelDispatchHelper::helperEngineEnabled(engine, useONEDNN, useMPS, useAccelerate) ||
        KernelSelectionEnvironment::isEngineDisabled(engine))
      continue;
    auto* helper = registrator.findPlatformHelper(hash, engine);
    if (helper == nullptr) continue;
    const bool isUsable = helper->isUsable(context);
    sd_debug("KernelDispatch: helper=%s engine=%d usable=%d\n", helper->name().c_str(), (int)engine, isUsable);
    if (!isUsable) continue;
    usable[count++] = helper;
    if (firstOnly) break;
  }
  return count;
}

bool KernelDispatchHelper::shouldUseHelper(DeclarableOp* op, sd::graph::Context& context) {
  if (op == nullptr) return false;

  auto& registrator = OpRegistrator::getInstance();
  LongType hash = op->getOpHash();

  // One hash-set lookup: native-only ops never touch the engine list.
  if (!registrator.hasAnyHelper(hash)) {
    return false;
  }

  // Check forced engine
  if (KernelSelectionEnvironment::hasForcedEngine()) {
    samediff::Engine forced = KernelSelectionEnvironment::getForcedEngine();
    if (KernelSelectionEnvironment::isEngineDisabled(forced)) {
      return false;
    }
    auto* helper = registrator.findPlatformHelper(hash, forced);
    return helper != nullptr && helper->isUsable(context);
  }

  PlatformHelper* usable[kMaxHelperEngines];
  return selectUsableHelpers(registrator, hash, context, usable, true) > 0;
}

std::pair<bool, Status> KernelDispatchHelper::dispatchWithAutoTune(DeclarableOp* op, sd::graph::Context& context) {
  if (op == nullptr) {
    return {false, Status::BAD_INPUT};
  }

  auto& registrator = OpRegistrator::getInstance();
  LongType hash = op->getOpHash();

  // Debug: Log helper dispatch attempts
  sd_debug("KernelDispatch: op=%s hash=%lld\n", op->getOpName()->c_str(), hash);

  // If forced engine, use that
  if (KernelSelectionEnvironment::hasForcedEngine()) {
    samediff::Engine forced = KernelSelectionEnvironment::getForcedEngine();
    sd_debug("KernelDispatch: forced engine=%d\n", (int)forced);
    if (KernelSelectionEnvironment::isEngineDisabled(forced)) {
      return {true, Status::BAD_INPUT};
    }
    auto* helper = registrator.findPlatformHelper(hash, forced);
    if (helper != nullptr && helper->isUsable(context)) {
      sd_debug("KernelDispatch: using forced helper %s\n", helper->name().c_str());
      Status status = helper->invokeHelper(context);
      return {true, status};
    }
    if (forced == DEFAULT_ENGINE) {
      return {false, Status::OK};
    }
    return {true, Status::BAD_INPUT};
  }

  // A disabled artifact engine can no longer run the native body; an admitted
  // helper on another engine of this artifact still may.
  const bool nativeDisabled = KernelSelectionEnvironment::isEngineDisabled(DEFAULT_ENGINE);

  // One hash-set lookup: native-only ops never touch the engine list.
  if (!registrator.hasAnyHelper(hash)) {
    return nativeDisabled ? std::pair<bool, Status>{true, Status::BAD_INPUT}
                          : std::pair<bool, Status>{false, Status::OK};
  }

  // Without auto-tuning the first usable helper in helperEngines() order wins,
  // so stop probing at it.
  const bool autoTune = KernelSelectionEnvironment::isAutoTuneEnabled();
  PlatformHelper* usableHelpers[kMaxHelperEngines];
  const int usableCount = selectUsableHelpers(registrator, hash, context, usableHelpers, !autoTune);
  sd_debug("KernelDispatch: %d usable helpers\n", usableCount);

  if (usableCount == 0) {
    if (nativeDisabled) return {true, Status::BAD_INPUT};
    return {false, Status::OK};  // Continue on this artifact's native engine
  }

  if (usableCount == 1 || !autoTune) {
    Status status = usableHelpers[0]->invokeHelper(context);
    return {true, status};
  }

  // Opt-in auto-tuning (SD_KERNEL_AUTOTUNE) only: benchmark the usable helpers.
  std::vector<KernelExecutor*> executors;
  std::vector<std::unique_ptr<PlatformHelperExecutor>> ownedExecutors;

  for (int i = 0; i < usableCount; ++i) {
    auto executor = std::make_unique<PlatformHelperExecutor>(usableHelpers[i]);
    executors.push_back(executor.get());
    ownedExecutors.push_back(std::move(executor));
  }

  auto* bestExecutor = KernelAutoTuner::getInstance().selectBest(context, executors, hash);
  if (bestExecutor != nullptr) {
    Status status = bestExecutor->execute(context);
    return {true, status};
  }

  // No benchmark winner: execute the first helper in helperEngines() order.
  Status status = usableHelpers[0]->invokeHelper(context);
  return {true, status};
}

SD_BACKEND_PLATFORMS_INLINE_NAMESPACE_END
}  // namespace platforms
}  // namespace ops
}  // namespace sd
