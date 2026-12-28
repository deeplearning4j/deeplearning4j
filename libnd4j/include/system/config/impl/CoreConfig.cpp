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

#include <array/DataTypeUtils.h>
#include <config.h>
#include <execution/EngineNames.h>
#include <graph/DspDiagnosticsCore.h>
#include <graph/GraphBackendNames.h>
#include <system/config/CoreConfig.h>
#include <system/config/DispatchEpoch.h>
#include <system/config/EnvHelper.h>
#include <system/config/RoutingPolicy.h>
#include <helpers/logger.h>

#if !defined(SD_VULKAN)
#include <helpers/BlasHelper.h>
#endif

#include <algorithm>
#include <cstdlib>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>

#ifdef _OPENMP
#include <omp.h>
#endif

// Portable setenv: MinGW/MSVC lack POSIX setenv(); use _putenv instead.
#ifdef _WIN32
static inline void sd_setenv(const char* name, const char* value, int /*overwrite*/) {
  std::string s = std::string(name) + "=" + value;
  _putenv(s.c_str());
}
#else
static inline void sd_setenv(const char* name, const char* value, int overwrite) {
  setenv(name, value, overwrite);
}
#endif

namespace {

// Canonical (non-alias) name for an engine, matching the primary spelling
// samediff::tryParseEngineName (execution/EngineNames.h) accepts for it. Used
// for diagnostics/Java introspection; never used for parsing.
std::string engineCanonicalName(samediff::Engine engine) {
  switch (engine) {
    case samediff::ENGINE_CPU: return "cpu";
    case samediff::ENGINE_CUDA: return "cuda";
    case samediff::ENGINE_TPU: return "tpu";
    case samediff::ENGINE_ZLUDA_AMD: return "zluda_amd";
    case samediff::ENGINE_ZLUDA_INTEL: return "zluda_intel";
    case samediff::ENGINE_METAL: return "metal";
    case samediff::ENGINE_VULKAN: return "vulkan";
    case samediff::ENGINE_OPENCL: return "opencl";
    case samediff::ENGINE_VLM: return "vlm";
    case samediff::ENGINE_MPS: return "mps";
    case samediff::ENGINE_ACCELERATE: return "accelerate";
    case samediff::ENGINE_ONEDNN: return "onednn";
    case samediff::ENGINE_ARM: return "arm";
    case samediff::ENGINE_MLIR: return "mlir";
    default: return "any";
  }
}

std::string joinEngineNames(const std::vector<samediff::Engine>& engines) {
  std::ostringstream out;
  for (size_t i = 0; i < engines.size(); ++i) {
    if (i > 0) out << ",";
    out << engineCanonicalName(engines[i]);
  }
  return out.str();
}

// Every helper engine actually compiled into this artifact: its own native
// engine (DEFAULT_ENGINE), plus every vendor library this translation unit
// was built with HAVE_<LIB>=1 for. Same macro set build_info.cpp's
// buildInfo() report uses, so this list and that report can never disagree
// about what is compiled in.
std::vector<samediff::Engine> compiledInHelperEngineList() {
  std::vector<samediff::Engine> engines;
#if defined(DEFAULT_ENGINE)
  engines.push_back(DEFAULT_ENGINE);
#else
  engines.push_back(samediff::ENGINE_CPU);
#endif
#if defined(HAVE_ONEDNN) && HAVE_ONEDNN
  engines.push_back(samediff::ENGINE_ONEDNN);
#endif
#if defined(HAVE_ARMCOMPUTE) && HAVE_ARMCOMPUTE
  engines.push_back(samediff::ENGINE_ARM);
#endif
#if defined(HAVE_ACCELERATE) && HAVE_ACCELERATE
  engines.push_back(samediff::ENGINE_ACCELERATE);
#endif
#if defined(HAVE_MPS) && HAVE_MPS
  engines.push_back(samediff::ENGINE_MPS);
#endif
#if defined(HAVE_MLIR) && HAVE_MLIR
  engines.push_back(samediff::ENGINE_MLIR);
#endif
  // cuDNN and cuSOLVER both register as ENGINE_CUDA (DerivedDelegationHelper
  // bridges their DelegatedOp tables into the ordinary PlatformHelper
  // registry under that tag); MIOpen registers as ENGINE_ZLUDA_AMD. Neither
  // adds an Engine value beyond DEFAULT_ENGINE/ENGINE_CUDA above when this is
  // a CUDA artifact, so they are not listed again here -- "cudnn"/"cusolver"
  // remain accepted spellings (EngineNames.h) that resolve to the same entry
  // as "cuda".
  return engines;
}

// Parses a comma-separated engine/vendor-alias list (execution/EngineNames.h
// spellings), validating every name against `compiledIn`. Throws, listing
// `compiledIn`, on the first name that is unrecognized or not compiled into
// this artifact -- never silently dropped. Whitespace-only input returns an
// empty vector without throwing (that is how callers clear an override).
std::vector<samediff::Engine> parseEngineList(const std::string& commaSeparatedNames,
                                               const std::vector<samediff::Engine>& compiledIn) {
  std::vector<samediff::Engine> result;
  std::stringstream ss(commaSeparatedNames);
  std::string token;
  while (std::getline(ss, token, ',')) {
    size_t begin = token.find_first_not_of(" \t");
    if (begin == std::string::npos) continue;
    size_t end = token.find_last_not_of(" \t");
    token = token.substr(begin, end - begin + 1);

    samediff::Engine parsed;
    const bool known = samediff::tryParseEngineName(token, parsed);
    const bool compiled = known &&
        std::find(compiledIn.begin(), compiledIn.end(), parsed) != compiledIn.end();
    if (!known || !compiled) {
      std::string message = "Unknown or not-compiled-in helper engine '" + token +
          "'. Helper engines compiled into this artifact: " + joinEngineNames(compiledIn);
      THROW_EXCEPTION(message.c_str());
    }
    if (std::find(result.begin(), result.end(), parsed) == result.end()) {
      result.push_back(parsed);
    }
  }
  return result;
}

}  // namespace

namespace sd {
namespace config {

CoreConfig::CoreConfig() {
  _maxThreads.store(std::thread::hardware_concurrency());
  _maxMasterThreads.store(_maxThreads.load());
}

void CoreConfig::setMaxMasterThreads(int max) {
  if (max > maxThreads()) max = maxThreads();
  if (max < 1) return;
  _maxMasterThreads.store(max);
#ifdef _OPENMP
  omp_set_num_threads(max);
#endif
#if !defined(SD_VULKAN)
  if (_openBlasThreads.load() == 0 && std::getenv("SD_OPENBLAS_THREADS") == nullptr &&
      std::getenv("OPENBLAS_NUM_THREADS") == nullptr && std::getenv("MKL_NUM_THREADS") == nullptr) {
    BlasHelper::getInstance().setOpenblasThreads(max);
  }
#endif
}

void CoreConfig::setDefaultFloatDataType(sd::DataType dtype) {
  // Java's Nd4j.setDefaultDataTypes sets this to its default floating type, so any floating type
  // the build includes is valid; BFLOAT16 and FLOAT8_E5M2 were rejected.
  if (!DataTypeUtils::isR(dtype))
    THROW_EXCEPTION("Default Float data type must be a floating point type included in this build");
  _dataType.store(dtype);
}

#if !defined(SD_VULKAN)
bool CoreConfig::isSerializeBlasCalls() {
  return BlasHelper::getInstance().isSerializeBlasCalls();
}

void CoreConfig::setSerializeBlasCalls(bool serialize) {
  _serializeBlasCalls.store(serialize);
  _serializeBlasCallsSet.store(true);
  BlasHelper::getInstance().setSerializeBlasCalls(serialize);
}

int CoreConfig::getOpenBlasThreads() {
  return BlasHelper::getInstance().getOpenblasThreads();
}

void CoreConfig::setOpenBlasThreads(int threads) {
  _openBlasThreads.store(threads);
  BlasHelper::getInstance().setOpenblasThreads(threads);
}
#endif

std::string CoreConfig::compiledInHelperEngines() const { return joinEngineNames(compiledInHelperEngineList()); }

std::string CoreConfig::disabledHelperEngines() const {
  std::vector<samediff::Engine> disabled;
  for (samediff::Engine engine : compiledInHelperEngineList()) {
    if (isHelperEngineDisabled(engine)) disabled.push_back(engine);
  }
  return joinEngineNames(disabled);
}

void CoreConfig::setDisabledHelperEngines(const std::string& commaSeparatedNames) {
  const auto compiledIn = compiledInHelperEngineList();
  const auto requested = parseEngineList(commaSeparatedNames, compiledIn);
  // Replace the whole set: clear every compiled-in engine first, then set
  // only the requested ones, so a shrinking update (fewer names than last
  // time) actually re-enables what it dropped.
  // The replacement is ONE compare-and-swap on the mask (not a clear pass followed by a set pass), so no
  // intermediate mask is ever observable or reported to the DispatchEpoch.
  uint32_t compiledInBits = 0;
  for (samediff::Engine engine : compiledIn) {
    const int id = static_cast<int>(engine);
    if (id >= 0 && id < kMaxHelperEngineId) compiledInBits |= 1u << id;
  }
  uint32_t requestedBits = 0;
  for (samediff::Engine engine : requested) {
    const int id = static_cast<int>(engine);
    if (id >= 0 && id < kMaxHelperEngineId) requestedBits |= 1u << id;
  }
  uint32_t prev = _disabledHelperEngineMask.load();
  uint32_t next;
  do {
    next = (prev & ~compiledInBits) | requestedBits;
  } while (!_disabledHelperEngineMask.compare_exchange_weak(prev, next));
  publishHelperConfig();
}

std::string CoreConfig::helperEnginePriority() const { return joinEngineNames(helperEnginePriorityOrder()); }

void CoreConfig::setHelperEnginePriority(const std::string& commaSeparatedNames) {
  auto requested = parseEngineList(commaSeparatedNames, compiledInHelperEngineList());
  {
    std::lock_guard<std::mutex> lock(_helperEnginePriorityMutex);
    _helperEnginePriority = std::move(requested);
  }
  publishHelperConfig();
}

void CoreConfig::publishDebugVerboseState() {
  sd::graph::dspDiagSyncDebugVerbose(
      _debug.load(std::memory_order_relaxed) && _verbose.load(std::memory_order_relaxed));
}

// --- ADR-0168 DispatchEpoch owner reports. Each takes a process-wide mutex around "compute the canonical
// value, then report it", so two concurrent setters cannot report in the opposite order of their
// stores and leave a stale value as the final one. Setters are rare; the read paths never come here. ---
void CoreConfig::publishHelperConfig() {
  static std::mutex publishMutex;
  std::lock_guard<std::mutex> lock(publishMutex);
  DispatchEpoch& epoch = DispatchEpoch::getInstance();
  epoch.reportComponent(DispatchInput::HELPER_CONFIG, "allowHelpers", _allowHelpers.load() ? "1" : "0");
  epoch.reportComponent(DispatchInput::HELPER_CONFIG, "useOneDnn", _useONEDNN.load() ? "1" : "0");
  epoch.reportComponent(DispatchInput::HELPER_CONFIG, "useMps", _useMPS.load() ? "1" : "0");
  epoch.reportComponent(DispatchInput::HELPER_CONFIG, "useAccelerate", _useAccelerate.load() ? "1" : "0");
  epoch.reportComponent(DispatchInput::HELPER_CONFIG, "disabledEngineMask",
                        std::to_string(static_cast<unsigned int>(_disabledHelperEngineMask.load())));
  // The priority order by canonical engine name, in the order given ("" = the build-time default order).
  epoch.reportComponent(DispatchInput::HELPER_CONFIG, "enginePriority", helperEnginePriority());
}

// --- Per-op routing policy (ADR-0167) -- thin forwarders to the RoutingPolicy
// singleton, matching the existing CoreConfig::helperEnginePriority()/
// setHelperEnginePriority() pattern above. ---
std::string CoreConfig::opHelperPriority() const {
  return RoutingPolicy::getInstance().text(RoutingLevel::EAGER_HELPER);
}
void CoreConfig::setOpHelperPriority(const std::string& rules) {
  RoutingPolicy::getInstance().setText(RoutingLevel::EAGER_HELPER, rules);
}
void CoreConfig::clearOpHelperPriority() {
  RoutingPolicy::getInstance().clear(RoutingLevel::EAGER_HELPER);
}

std::string CoreConfig::compiledInGraphBackends() const {
  std::string joined;
  for (const std::string& name : sd::graph::compiledInGraphBackendNames()) {
    if (!joined.empty()) joined += ",";
    joined += name;
  }
  return joined;
}

std::string CoreConfig::dspOpBackendPriority() const {
  return RoutingPolicy::getInstance().text(RoutingLevel::DSP_GRAPH_LANE);
}
void CoreConfig::setDspOpBackendPriority(const std::string& rules) {
  RoutingPolicy::getInstance().setText(RoutingLevel::DSP_GRAPH_LANE, rules);
}
void CoreConfig::clearDspOpBackendPriority() {
  RoutingPolicy::getInstance().clear(RoutingLevel::DSP_GRAPH_LANE);
}

std::string CoreConfig::dspOpLaneRoute() const {
  return RoutingPolicy::getInstance().text(RoutingLevel::DSP_LANE_ROUTE);
}
void CoreConfig::setDspOpLaneRoute(const std::string& rules) {
  RoutingPolicy::getInstance().setText(RoutingLevel::DSP_LANE_ROUTE, rules);
}
void CoreConfig::clearDspOpLaneRoute() {
  RoutingPolicy::getInstance().clear(RoutingLevel::DSP_LANE_ROUTE);
}

void CoreConfig::setKernelSpecProbeCacheCapacity(int capacity) {
  if (capacity < 0) {
    const std::string message = "KernelSpec probe cache capacity must be >= 0 (0 keeps no verdict), got " +
                                std::to_string(capacity);
    THROW_EXCEPTION(message.c_str());
  }
  _kernelSpecProbeCacheCapacity.store(capacity);
}

std::string CoreConfig::homeDirectory() const {
#ifdef _WIN32
  const char* homeDrive = std::getenv("HOMEDRIVE");
  const char* homePath = std::getenv("HOMEPATH");
  if (homeDrive != nullptr && homePath != nullptr && homeDrive[0] != '\0' &&
      homePath[0] != '\0') {
    return std::string(homeDrive) + std::string(homePath);
  }
#endif
  const char* home = std::getenv("HOME");
  if (home != nullptr && home[0] != '\0') return std::string(home);
  return "";
}

void CoreConfig::setCpuSoftLimitPercent(int percent) {
  if (percent < 0) percent = 0;
  if (percent > 100) percent = 100;
  _cpuSoftLimitPercent.store(percent);
}

std::string CoreConfig::cudaToolkitPath() const {
  const char* cudaPath = std::getenv("CUDA_PATH");
  if (cudaPath != nullptr && cudaPath[0] != '\0') return std::string(cudaPath);
  return "";
}

void CoreConfig::initFromEnvironment() {
#ifndef ANDROID
  {
    int v = readIntEnv("OMP_NUM_THREADS", -1);
    if (v > 0) {
      _maxThreads.store(v);
      _maxMasterThreads.store(v);
    }
  }
  {
    int v = readIntEnv("ND4J_CPU_THREADS", -1);
    if (v > 0) {
      _maxThreads.store(v);
      _maxMasterThreads.store(v);
    }
  }
#endif

  {
    int v = readIntEnv("SD_MAX_THREADS", -1);
    if (v > 0) _maxThreads.store(v);
  }

  {
    int v = readIntEnv("SD_MASTER_THREADS", -1);
    if (v > 0) _maxMasterThreads.store(v);
  }

  if (_maxMasterThreads.load() > _maxThreads.load()) {
    sd_printf("Warning! MAX_MASTER_THREADS > MAX_THREADS, tuning them down to match each other\n", "");
    _maxMasterThreads.store(_maxThreads.load());
  }

  // ── OMP inference tuning ─────────────────────────────────────────────────
  // These settings apply to ALL OpenMP-threaded code (libnd4j ops, OneDNN,
  // OpenBLAS if OMP-built, etc.). Tuned for inference (low-latency,
  // single-request, sequential execution).
#ifdef _OPENMP
  // KMP_BLOCKTIME: Intel OpenMP spin-wait time (ms) after parallel region.
  // Default is 200ms — threads burn CPU waiting for work between ops.
  // For inference, each op is a brief burst followed by host-side work;
  // sleeping immediately (blocktime=0) frees cores for the host thread
  // and reduces power/heat on high-core-count systems.
  // Only set if user hasn't explicitly configured it.
  if (!std::getenv("KMP_BLOCKTIME")) {
    sd_setenv("KMP_BLOCKTIME", "0", 0);
  }

  // KMP_AFFINITY: Thread-to-core binding (Intel OpenMP).
  // compact,1,0,granularity=fine: pack threads onto physical cores first
  // before using HT siblings. Maximizes per-thread memory bandwidth for
  // memory-bound matmul/attention ops.
  // Only set if user hasn't explicitly configured it.
  if (!std::getenv("KMP_AFFINITY")) {
    sd_setenv("KMP_AFFINITY", "compact,1,0,granularity=fine", 0);
  }

  // GOMP_SPINCOUNT: GCC OpenMP spin-wait count (equivalent to KMP_BLOCKTIME).
  // 0 = sleep immediately after parallel region.
  if (!std::getenv("GOMP_SPINCOUNT")) {
    sd_setenv("GOMP_SPINCOUNT", "0", 0);
  }

  // The first OpenMP API call can initialize the runtime and cache its environment.
  // Install all defaults above before applying our configured thread count.
  omp_set_num_threads(_maxThreads.load());
#endif

  // NOTE: Do NOT configure OpenBLAS threads here. This runs inside Environment's
  // construction (Environment ctor -> CoreConfig::initFromEnvironment), and touching
  // BlasHelper::getInstance() from here re-enters Environment::getInstance() via
  // BlasHelper's ctor (env_isDebug), deadlocking the singleton's call_once at .so load.
  // OpenBLAS thread count is owned by BlasHelper (below Environment in init order); its
  // default was changed there from "pin to 1" to "native multi-threaded default".

  if (const char* forbidHelpers = std::getenv("SD_FORBID_HELPERS")) {
    if (*forbidHelpers != '\0' && readBoolEnv("SD_FORBID_HELPERS", true)) {
      _allowHelpers.store(false);
    }
  }
  {
    int64_t v = readInt64Env("SD_MAX_PRIMARY_BYTES", -1);
    if (v >= 0) _maxTotalPrimaryMemory.store(v);
  }
  {
    int64_t v = readInt64Env("SD_MAX_SPECIAL_BYTES", -1);
    if (v >= 0) _maxTotalSpecialMemory.store(v);
  }
  {
    int64_t v = readInt64Env("SD_MAX_DEVICE_BYTES", -1);
    if (v >= 0) _maxDeviceMemory.store(v);
  }

  // SD_BLAS_FALLBACK turns every vendor GEMM off process-wide (BlasHelper::delegationOff). An empty value is unset,
  // so platform-tests can wire it through a -D property (Surefire passes an unset property as ""); an explicit
  // 0/false/OFF/no is off, and any other value is on.
  if (const char* blasFallback = std::getenv("SD_BLAS_FALLBACK")) {
    if (*blasFallback != '\0' && readBoolEnv("SD_BLAS_FALLBACK", true)) _blasFallback = true;
  }

  // Debug / verbose flags — settable via ND4J_DEBUG=1 and ND4J_VERBOSE=1 env vars.
  // When debug is on, DataBuffer::validateIntegrity() checks magic bytes on every
  // NDArray construction, catching use-after-free and heap corruption early.
  if (readBoolEnv("ND4J_DEBUG", false)) {
    _debug.store(true);
  }
  if (readBoolEnv("ND4J_VERBOSE", false)) {
    _verbose.store(true);
  }
  publishDebugVerboseState();

  {
    int v = readIntEnv("SD_CPU_SOFT_LIMIT_PERCENT", -1);
    if (v >= 0 && v <= 100) _cpuSoftLimitPercent.store(v);
  }
  {
    int v = readIntEnv("SD_KERNELSPEC_PROBE_CACHE_CAPACITY", -1);
    if (v >= 0) _kernelSpecProbeCacheCapacity.store(v);
  }

  // ADR-0168: the initial values of the dispatch inputs this class owns, after every environment read
  // above (SD_FORBID_HELPERS). DispatchEpoch is an independent leaf
  // singleton, so reporting here does not re-enter Environment.
  publishHelperConfig();
  // RoutingPolicy reports its levels' initial (empty) rule text when it is constructed (RoutingPolicy::getInstance);
  // constructing it here makes that happen in every process at initialization, never first at a later routing read
  // or write, so the ROUTING_POLICY input of an unset policy is the same in every process.
  (void)RoutingPolicy::getInstance();
}

}  // namespace config
}  // namespace sd
