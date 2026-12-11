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
#include <execution/EngineNames.h>
#include <execution/LaunchContext.h>
#include <execution/OpIdentityKey.h>
#include <graph/WrittenInputOverlap.h>
#include <graph/kernelspec/MatmulEpilogueBinding.h>
#include <graph/kernelspec/RoutingIdentityKeys.h>
#include <ops/declarable/DeclarableOp.h>
#include <ops/declarable/HelperAdmissionScope.h>
#include <ops/declarable/OpRegistrator.h>
#include <system/Environment.h>
#include <system/config/RoutingPolicy.h>

#include <algorithm>
#include <array>
#include <cctype>
#include <cstdlib>
#include <sstream>

namespace sd {
namespace kernelspec {
bool hasDelegationResolutionCapture();
}  // namespace kernelspec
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

  // "default"/"native" and "auto" are shorthands specific to this caller
  // (SD_KERNEL_FORCE_ENGINE / SD_KERNEL_DISABLE_ENGINES), not part of the
  // shared engine/vendor-alias table: they resolve DEFAULT_ENGINE, a
  // build-time macro EngineNames.h deliberately does not know about.
  if (lower == "default" || lower == "native") return DEFAULT_ENGINE;
  if (lower == "auto") return samediff::ENGINE_ANY;

  samediff::Engine engine;
  if (samediff::tryParseEngineName(lower, engine)) return engine;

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
  // Fixed, documented build-time order (see KernelSelectionEnvironment.h).
  // The artifact's own engine first, then the vendor libraries a CPU
  // artifact can co-build.
  static constexpr samediff::Engine kCpuArtifactOrder[kMaxHelperEngines] = {
      samediff::ENGINE_CPU, samediff::ENGINE_ONEDNN, samediff::ENGINE_ARM,
      samediff::ENGINE_ACCELERATE, samediff::ENGINE_MLIR, samediff::ENGINE_MPS};
  static constexpr samediff::Engine kDeviceArtifactOrder[1] = {DEFAULT_ENGINE};
  const samediff::Engine* base;
  int baseCount;
  if (DEFAULT_ENGINE == samediff::ENGINE_CPU) {
    base = kCpuArtifactOrder;
    baseCount = kMaxHelperEngines;
  } else {
    base = kDeviceArtifactOrder;
    baseCount = 1;
  }

  // Runtime override (ADR-0163, CoreConfig::helperEnginePriorityOrder):
  // named engines first in the order given, then every other base-order
  // engine this artifact admits, in its original relative order. All
  // current callers consume the returned pointer synchronously within the
  // same call, so a thread_local scratch buffer is safe to reuse.
  const std::vector<samediff::Engine> priority = sd::Environment::getInstance().core().helperEnginePriorityOrder();
  if (priority.empty()) {
    engines = base;
    return baseCount;
  }

  thread_local std::array<samediff::Engine, kMaxHelperEngines> reordered{};
  int count = 0;
  for (samediff::Engine candidate : priority) {
    if (count >= baseCount) break;
    const bool inBase = std::find(base, base + baseCount, candidate) != base + baseCount;
    const bool alreadyPlaced =
        std::find(reordered.begin(), reordered.begin() + count, candidate) != reordered.begin() + count;
    if (inBase && !alreadyPlaced) reordered[count++] = candidate;
  }
  for (int i = 0; i < baseCount && count < kMaxHelperEngines; ++i) {
    const bool alreadyPlaced =
        std::find(reordered.begin(), reordered.begin() + count, base[i]) != reordered.begin() + count;
    if (!alreadyPlaced) reordered[count++] = base[i];
  }
  engines = reordered.data();
  return count;
}

bool KernelDispatchHelper::helperEngineEnabled(samediff::Engine engine, bool useONEDNN, bool useMPS,
                                               bool useAccelerate) {
  // Generic per-engine runtime disable (ADR-0163), keyed by the same engine
  // identity every PlatformHelper carries -- covers every engine, including
  // ones with no dedicated bool below (ARM, MLIR, and the CUDA artifact's
  // single ENGINE_CUDA slot, which is where DerivedDelegationHelper bridges
  // cuDNN/cuSOLVER). Checked before the legacy per-library bools so disabling
  // "onednn" through either mechanism has the same effect.
  if (sd::Environment::getInstance().core().isHelperEngineDisabled(engine)) return false;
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

// ADR-0167 per-op routing policy: resolves the nd4j.helpers.opPriority rule
// (if any) matching this op/dtype/device. Returns a default-constructed
// (hasRule == false) decision when none matches, so the caller's existing
// fixed-engine-order walk runs completely unmodified -- "no rule matches:
// today's behaviour, unchanged".
static sd::config::RoutingDecision resolveEagerRoutingPolicy(OpRegistrator& registrator, LongType hash,
                                                              sd::graph::Context& context) {
  // Lock-free fast path: every op dispatch reaches this function, so an
  // unconfigured registry (the overwhelmingly common case) must cost nothing
  // beyond one atomic load -- no op-name lookup, no dtype probe, no mutex.
  if (!sd::config::RoutingPolicy::getInstance().hasRules(sd::config::RoutingLevel::EAGER_HELPER))
    return sd::config::RoutingDecision{};
  DeclarableOp* op = registrator.getOperation(hash);
  if (op == nullptr || op->getOpName() == nullptr) return sd::config::RoutingDecision{};
  // Context::dataType() throws for a zero-input, zero-d-arg op (nothing to
  // read a representative dtype from); treat that as "no concrete dtype"
  // (matches only a rule written without a ':dtype' clause) instead of
  // letting a routing-policy lookup newly crash an op that dispatches fine
  // today.
  std::string dtype = sd::execution::noDtypeToken();
  try {
    dtype = sd::execution::dtypeToken(context.dataType());
  } catch (...) {
  }
  // The one key order every routing level resolves (RoutingIdentityKeys.h): this op's own
  // declarable/<name>, then the KernelSpec row it lowers to. An eager declarable dispatch is never a
  // legacy entry point, so it has no legacy key.
  const long long descriptorHash =
      op->getOpDescriptor() != nullptr ? static_cast<long long>(op->getOpDescriptor()->getHash()) : 0;
  for (const std::string& key : sd::kernelspec::routingIdentityKeys(
           0, -1, *op->getOpName(), sd::kernelspec::routingRowNameFor(0, -1, descriptorHash))) {
    const sd::config::RoutingDecision decision = sd::config::RoutingPolicy::getInstance().resolve(
        sd::config::RoutingLevel::EAGER_HELPER, key, dtype, sd::execution::currentArtifactDeviceProfileName());
    if (decision.hasRule) {
      sd_debug("KernelDispatch: routing policy rule '%s' applied for op='%s'\n", decision.ruleText.c_str(),
               op->getOpName()->c_str());
      return decision;
    }
  }
  return sd::config::RoutingDecision{};
}

// ADR-0167 "Fail-closed": the eager level reports a rule it could not honor through the error
// reference, so the exception the caller sees names the rule, the op and the choices -- the same
// contract the DSP level (recordPlanFailureIfMissing) and the in-lane level (typed decline) follow.
// Failure path only; never reached while a rule is honored.
static void recordEagerRoutingPolicyFailure(DeclarableOp* op, const sd::config::RoutingDecision& routing,
                                            const char* why) {
  std::string choices;
  for (const std::string& choice : routing.choices) {
    if (!choices.empty()) choices += ", ";
    choices += choice;
  }
  const std::string message = "nd4j.helpers.opPriority rule '" + routing.ruleText + "' excludes 'native' for op '" +
                              (op != nullptr && op->getOpName() != nullptr ? *op->getOpName() : std::string("?")) +
                              "' and lists [" + choices + "], but " + why +
                              "; failing closed instead of running the native body";
  auto* error = sd::LaunchContext::defaultContext()->errorReference();
  error->setErrorMessage(message.c_str());
  error->setErrorCode(static_cast<int>(Status::BAD_INPUT));
}

// Walks helperEngines() in order: one (hash, engine) lookup per admitted engine,
// selecting into the caller's fixed array. Never allocates.
//
// When an ADR-0167 routing policy rule matches this op/dtype/device, the walk
// below instead iterates the rule's own ordered, exclusive choice list (a
// subset of samediff::Engine names, plus the "native" sentinel) in place of
// the fixed build-time engine order. A rule that is exhausted without any
// usable choice AND without listing "native" sets
// *ruleBlocksNativeFallback = true, which the caller (dispatchWithAutoTune)
// turns into a fail-closed BAD_INPUT instead of silently falling through to
// the native body -- the same contract the forced-engine path already uses.
//
// The Context's TARGET ENGINE (setTargetEngine, ADR-0159's per-call engine
// tag; the cuDNN-integration commit introduced it so a caller could direct one
// op at one platform engine -- "test for MKL/CUDNN combined use") NARROWS the
// candidate helpers to that engine alone, on both walks: a pinned engine's
// helper is the only helper considered, and when it declines the op runs
// native (the pin is a per-call preference between co-built helpers, not the
// fail-closed requirement the global forced engine is). ENGINE_ANY, the
// default, pins nothing.
static int selectUsableHelpers(OpRegistrator& registrator, LongType hash, sd::graph::Context& context,
                               PlatformHelper** usable, bool firstOnly, bool* ruleBlocksNativeFallback = nullptr) {
  if (ruleBlocksNativeFallback != nullptr) *ruleBlocksNativeFallback = false;
  const bool useONEDNN = context.isUseONEDNN();
  const bool useMPS = context.isUseMPS();
  const bool useAccelerate = context.isUseAccelerate();
  const samediff::Engine pinned = context.engine();
  const bool pinActive = pinned != samediff::ENGINE_ANY;

  const sd::config::RoutingDecision routing = resolveEagerRoutingPolicy(registrator, hash, context);
  if (!routing.hasRule) {
    const samediff::Engine* engines = nullptr;
    const int engineCount = KernelDispatchHelper::helperEngines(engines);
    int count = 0;
    for (int i = 0; i < engineCount; ++i) {
      const auto engine = engines[i];
      if (pinActive && engine != pinned) continue;
      if (!KernelDispatchHelper::helperEngineEnabled(engine, useONEDNN, useMPS, useAccelerate) ||
          KernelSelectionEnvironment::isEngineDisabled(engine))
        continue;
      auto* helper = registrator.findPlatformHelper(hash, engine);
      if (helper == nullptr) continue;
      // The version-checked gate, the one legacy helper selection admits through
      // (OpRegistrator::invokeLegacyHelpers): a helper that declares a library version or capability
      // requirement is held to it on every dispatch path.
      const bool isUsable = helper->isUsableWithVersionCheck(context);
      sd_debug("KernelDispatch: helper=%s engine=%d usable=%d\n", helper->name().c_str(), (int)engine, isUsable);
      if (!isUsable) continue;
      usable[count++] = helper;
      if (firstOnly) break;
    }
    return count;
  }

  bool sawNative = false;
  int count = 0;
  for (const std::string& choice : routing.choices) {
    // `native` always realizes an op, so no choice listed after it is reachable (ADR-0167: "Only
    // the listed choices are candidates, in the listed order"). The graph-lane level stops at it
    // the same way (RoutingPolicySegmentHelpers.cpp's applyGraphLaneRoutingPolicy); helpers listed
    // before it stay candidates.
    if (sd::config::isNativeRoutingChoice(choice)) { sawNative = true; break; }
    samediff::Engine engine;
    if (!samediff::tryParseEngineName(choice, engine)) continue;  // validated at setText() time; defensive only
    if (pinActive && engine != pinned) continue;  // the Context's target engine narrows every walk
    if (!KernelDispatchHelper::helperEngineEnabled(engine, useONEDNN, useMPS, useAccelerate) ||
        KernelSelectionEnvironment::isEngineDisabled(engine))
      continue;
    auto* helper = registrator.findPlatformHelper(hash, engine);
    if (helper == nullptr) continue;
    const bool isUsable = helper->isUsableWithVersionCheck(context);
    sd_debug("KernelDispatch: routing policy choice helper=%s engine=%d usable=%d\n", helper->name().c_str(),
             (int)engine, isUsable);
    if (!isUsable) continue;
    usable[count++] = helper;
    if (firstOnly) break;
  }
  if (count == 0 && !sawNative) {
    if (ruleBlocksNativeFallback != nullptr) *ruleBlocksNativeFallback = true;
    sd_debug("KernelDispatch: routing policy rule '%s' exhausted with no usable choice and no 'native' listed; "
              "failing BAD_INPUT\n",
              routing.ruleText.c_str());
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
    return helper != nullptr && helper->isUsableWithVersionCheck(context);
  }

  PlatformHelper* usable[kMaxHelperEngines];
  return selectUsableHelpers(registrator, hash, context, usable, true) > 0;
}

std::pair<bool, Status> KernelDispatchHelper::dispatchWithAutoTune(DeclarableOp* op, sd::graph::Context& context,
                                                                   int* ranEngine) {
  if (ranEngine != nullptr) *ranEngine = -1;
  // Reports the engine of `helper` to the caller, then runs it.
  const auto invoke = [ranEngine, &context](PlatformHelper* helper) {
    if (ranEngine != nullptr) *ranEngine = static_cast<int>(helper->engine());
    return helper->invokeHelper(context);
  };
  if (op == nullptr) {
    return {false, Status::BAD_INPUT};
  }

  auto& registrator = OpRegistrator::getInstance();
  LongType hash = op->getOpHash();

#if !defined(SD_CUDA) && !defined(SD_VULKAN) && !defined(SD_TPU)
  // Fast native dispatch for unforced, unrouted CPU FP32 plain M=1 decode matmul:
  // matmul has no written inputs (writtenInputOverlapRefusal is a no-op) and OneDnnMatmulPrimitive
  // delegates FP32 plain M=1 straight to MmulHelper::matmul's 0-ULP AVX2+FMA short-spin pool.
  if (!KernelSelectionEnvironment::hasForcedEngine() &&
      !KernelSelectionEnvironment::isEngineDisabled(DEFAULT_ENGINE) &&
      !sd::kernelspec::hasDelegationResolutionCapture() &&
      context.engine() == samediff::ENGINE_ANY &&
      !sd::config::RoutingPolicy::getInstance().hasRules(sd::config::RoutingLevel::EAGER_HELPER) &&
      !sd::kernelspec::anyEpilogueOffered() && context.isFastPath()) {
    static const LongType kMatmulOpHash = [&]() -> LongType {
      auto* m = registrator.getOperation("matmul");
      return m != nullptr ? m->getOpHash() : 0;
    }();
    if (kMatmulOpHash != 0 && hash == kMatmulOpHash) {
      const auto& fIn = context.fastpath_in();
      const auto& fOut = context.fastpath_out();
      if (fIn.size() == 2 && fOut.size() == 1 && fIn[0] != nullptr && fIn[1] != nullptr && fOut[0] != nullptr) {
        const auto* iArgs = context.getIArguments();
        const auto* tArgs = context.getTArguments();
        const auto* dArgs = context.getDArguments();
        const bool defaultI = (iArgs == nullptr || iArgs->empty()) ||
                              ((iArgs->size() <= 0 || (*iArgs)[0] == 0) &&
                               (iArgs->size() <= 2 || (*iArgs)[2] == 0) &&
                               (iArgs->size() <= 3 || (*iArgs)[3] == 0));
        const bool defaultT = (tArgs == nullptr || tArgs->empty()) ||
                              ((tArgs->size() <= 0 || (*tArgs)[0] == 1.0) &&
                               (tArgs->size() <= 1 || (*tArgs)[1] == 0.0));
        if (defaultI && defaultT && (dArgs == nullptr || dArgs->empty())) {
          NDArray* x = fIn[0];
          NDArray* y = fIn[1];
          NDArray* z = fOut[0];
          if (x->dataType() == DataType::FLOAT32 && y->dataType() == DataType::FLOAT32 &&
              z->dataType() == DataType::FLOAT32 && x->buffer() != z->buffer() && y->buffer() != z->buffer()) {
            const int xRank = x->rankOf();
            const int yRank = y->rankOf();
            const int zRank = z->rankOf();
            const bool m1Rank3 = (xRank == 3 && yRank == 2 && zRank == 3 &&
                                  x->sizeAt(0) == 1 && x->sizeAt(1) == 1 && z->sizeAt(0) == 1 && z->sizeAt(1) == 1);
            const bool m1Rank2 = (xRank == 2 && yRank == 2 && zRank == 2 &&
                                  x->sizeAt(0) == 1 && z->sizeAt(0) == 1);
            if (m1Rank3 || m1Rank2) {
              return {false, Status::OK};
            }
          }
        }
      }
    }
  }
#endif

  // ADR-0141: a written input that shares bytes with an output (or another written input) without being the same view
  // is refused by every helper before any device work (graph/WrittenInputOverlap.h); native decides the call
  // (gated_delta_rule's native helper THROWs its own "partially overlaps" error). A forced helper or a disabled native
  // engine leaves nothing to decide it: the refusal THROWs.
  {
    const std::string overlap = sd::graph::writtenInputOverlapRefusal(op, context);
    if (!overlap.empty()) {
      if (KernelSelectionEnvironment::hasForcedEngine() &&
          KernelSelectionEnvironment::getForcedEngine() != DEFAULT_ENGINE) {
        const std::string message = overlap + "; the forced helper engine cannot run it";
        THROW_EXCEPTION(message.c_str());
      }
      if (KernelSelectionEnvironment::isEngineDisabled(DEFAULT_ENGINE)) {
        const std::string message = overlap + "; native execution is disabled, so nothing can run it";
        THROW_EXCEPTION(message.c_str());
      }
      return {false, Status::OK};
    }
  }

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
    // Admission and invocation of the forced helper are one span on this thread: what the helper
    // resolved to answer isUsable is carried to invokeHelper instead of being resolved twice.
    HelperAdmissionScope admission(&context);
    if (helper != nullptr && helper->isUsableWithVersionCheck(context)) {
      sd_debug("KernelDispatch: using forced helper %s\n", helper->name().c_str());
      admission.seal();
      Status status = invoke(helper);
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

  // One hash-set lookup: native-only ops never touch the engine list. Still
  // consulted against ADR-0167 routing policy: a rule naming only non-native
  // choices for an op that has literally no registered helper for any engine
  // must fail closed (BAD_INPUT) rather than silently running native, the
  // same contract selectUsableHelpers enforces below for the general case.
  if (!registrator.hasAnyHelper(hash)) {
    const sd::config::RoutingDecision routing = resolveEagerRoutingPolicy(registrator, hash, context);
    const bool pinned = routing.excludesNative();
    if (pinned) {
      recordEagerRoutingPolicyFailure(op, routing, "no helper is registered for this op on any engine");
    }
    if (nativeDisabled || pinned) return {true, Status::BAD_INPUT};
    return {false, Status::OK};
  }

  // Without auto-tuning the first usable helper in helperEngines() order wins,
  // so stop probing at it.
  const bool autoTune = KernelSelectionEnvironment::isAutoTuneEnabled();
  PlatformHelper* usableHelpers[kMaxHelperEngines];
  bool ruleBlocksNativeFallback = false;
  // Selection and invocation below are one span on this thread with nothing in between that changes
  // `context`: what the selected helper resolved to answer isUsable is carried to its invokeHelper
  // (HelperAdmissionScope.h) instead of being resolved a second time.
  HelperAdmissionScope admission(&context);
  const int usableCount =
      selectUsableHelpers(registrator, hash, context, usableHelpers, !autoTune, &ruleBlocksNativeFallback);
  admission.seal();
  sd_debug("KernelDispatch: %d usable helpers\n", usableCount);

  if (usableCount == 0) {
    // ADR-0167: a routing policy rule that named no usable choice and did not
    // list "native" fails closed exactly like the forced-engine path above,
    // rather than silently running the native body the rule deliberately
    // excluded.
    if (ruleBlocksNativeFallback) {
      recordEagerRoutingPolicyFailure(
          op, resolveEagerRoutingPolicy(registrator, hash, context),
          "none of the listed helper engines is registered for this op, enabled, and usable for this call");
    }
    if (nativeDisabled || ruleBlocksNativeFallback) return {true, Status::BAD_INPUT};
    return {false, Status::OK};  // Continue on this artifact's native engine
  }

  if (usableCount == 1 || !autoTune) {
    Status status = invoke(usableHelpers[0]);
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
    if (ranEngine != nullptr) {
      for (int i = 0; i < usableCount; ++i)
        if (executors[i] == bestExecutor) *ranEngine = static_cast<int>(usableHelpers[i]->engine());
    }
    Status status = bestExecutor->execute(context);
    return {true, status};
  }

  // No benchmark winner: execute the first helper in helperEngines() order.
  Status status = invoke(usableHelpers[0]);
  return {true, status};
}

SD_BACKEND_PLATFORMS_INLINE_NAMESPACE_END
}  // namespace platforms
}  // namespace ops
}  // namespace sd
