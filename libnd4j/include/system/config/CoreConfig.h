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

#ifndef LIBND4J_CORE_CONFIG_H
#define LIBND4J_CORE_CONFIG_H

#include <array/DataType.h>
#include <execution/Engine.h>
#include <system/common.h>

#include <atomic>
#include <mutex>
#include <string>
#include <vector>

namespace sd {
namespace config {

/**
 * Core runtime configuration: verbose/debug mode, threading, memory limits,
 * BLAS settings, data type, helpers, and general diagnostics.
 *
 * This subsystem covers the foundational settings that existed from the
 * earliest versions of libnd4j.
 */
class SD_LIB_EXPORT CoreConfig {
 private:
  std::atomic<int> _tadThreshold{1};
  std::atomic<int> _elementThreshold{1024};
  std::atomic<bool> _verbose{false};
  std::atomic<bool> _debug{false};
  std::atomic<bool> _leaks{false};
  std::atomic<bool> _profile{false};
  std::atomic<sd::DataType> _dataType{FLOAT32};
  std::atomic<bool> _precBoost{false};
  std::atomic<bool> _useONEDNN{true};
  std::atomic<bool> _useMPS{true};
  std::atomic<bool> _useAccelerate{true};
  std::atomic<bool> _allowHelpers{true};
  std::atomic<bool> _funcTracePrintDeallocate{false};
  std::atomic<bool> _funcTracePrintAllocate{false};

  std::atomic<int> _maxThreads;
  std::atomic<int> _maxMasterThreads;
  std::atomic<bool> _deleteSpecial{true};
  std::atomic<bool> _deletePrimary{true};
  std::atomic<bool> _deleteShapeInfo{true};
  std::atomic<bool> _checkInputChange{false};
  std::atomic<bool> _checkOutputChange{false};
  std::atomic<bool> _logNDArrayEvents{false};
  std::atomic<bool> _logNativeNDArrayCreation{false};

  std::atomic<int64_t> _maxTotalPrimaryMemory{-1};
  std::atomic<int64_t> _maxTotalSpecialMemory{-1};
  std::atomic<int64_t> _maxDeviceMemory{-1};
  bool _blasFallback{false};
  std::atomic<bool> _enableBlasFall{true};

  std::atomic<bool> _serializeBlasCalls{true};
  std::atomic<bool> _serializeBlasCallsSet{false};
  std::atomic<int> _openBlasThreads{0};
  std::atomic<int> _cpuSoftLimitPercent{0};  // proactive memory soft limit (0=disabled, 1-100)
  // KernelSpec emission-probe verdict cache capacity (EmissionProbe.h's LRU); 0 stores nothing.
  std::atomic<int> _kernelSpecProbeCacheCapacity{defaultKernelSpecProbeCacheCapacity()};

  // --- Helper engine runtime selection (ADR-0163) ---
  // One bit per samediff::Engine value (0-31); ENGINE_ANY (99) and any future
  // value >= kMaxHelperEngineId are never disableable through this mask and
  // always read as "not disabled".
  static constexpr int kMaxHelperEngineId = 32;
  std::atomic<uint32_t> _disabledHelperEngineMask{0};
  mutable std::mutex _helperEnginePriorityMutex;
  std::vector<samediff::Engine> _helperEnginePriority;  // empty = build-time default order

  // ADR-0168 DispatchEpoch owners (defined in CoreConfig.cpp, so this header needs no new include):
  // report the current VALUE of the helper configuration this class owns.
  // Called from the setters and at the end of initFromEnvironment(); never from a read path.
  void publishHelperConfig();
  void publishDebugVerboseState();

 public:
  CoreConfig();

  // --- Verbose / Debug / Profile ---
  bool isVerbose() { return _verbose.load(); }
  void setVerbose(bool v) {
    _verbose.store(v);
    publishDebugVerboseState();
  }
  bool isDebug() { return _debug.load(); }
  void setDebug(bool v) {
    _debug.store(v);
    publishDebugVerboseState();
  }
  bool isDebugAndVerbose() { return isDebug() && isVerbose(); }
  bool isProfiling() { return _profile.load(); }
  void setProfiling(bool v) { _profile.store(v); }
  bool isDetectingLeaks() { return _leaks.load(); }
  void setLeaksDetector(bool v) { _leaks.store(v); }

  // --- Helpers ---
  bool helpersAllowed() { return _allowHelpers.load(); }
  void allowHelpers(bool v) {
    _allowHelpers.store(v);
    publishHelperConfig();
  }
  bool isUseONEDNN() { return _useONEDNN.load(); }
  void setUseONEDNN(bool v) {
    _useONEDNN.store(v);
    publishHelperConfig();
  }
  bool isUseMPS() { return _useMPS.load(); }
  void setUseMPS(bool v) {
    _useMPS.store(v);
    publishHelperConfig();
  }
  bool isUseAccelerate() { return _useAccelerate.load(); }
  void setUseAccelerate(bool v) {
    _useAccelerate.store(v);
    publishHelperConfig();
  }

  // --- Per-helper-engine runtime selection (ADR-0163) ---
  // Keyed by the same samediff::Engine identity every PlatformHelper carries
  // (hand-written PLATFORM_IMPL/PLATFORM_CHECK, or a vendor's DelegatedOp
  // table bridged into the ordinary OpRegistrator registry by
  // DerivedDelegationHelper), not by op name. This is the single admission
  // gate every eager dispatch path consults before invoking a helper
  // (KernelDispatchHelper::helperEngineEnabled, which
  // DeclarableOp::execute -> KernelDispatchHelper::dispatchWithAutoTune and
  // every legacy-family/MultiPlatformDispatcher caller already route
  // through). _allowHelpers above remains the coarser global gate; both must
  // allow a given engine for its helper to run.
  //
  // Disabling an engine here means every op that would have used a helper on
  // that engine instead runs its own native implementation -- that native
  // body IS the op's own implementation, not a fallback.
  bool isHelperEngineDisabled(samediff::Engine engine) const {
    const int id = static_cast<int>(engine);
    if (id < 0 || id >= kMaxHelperEngineId) return false;
    return (_disabledHelperEngineMask.load() >> id) & 1u;
  }
  void setHelperEngineDisabled(samediff::Engine engine, bool disabled) {
    const int id = static_cast<int>(engine);
    if (id < 0 || id >= kMaxHelperEngineId) return;
    uint32_t bit = 1u << id;
    uint32_t prev = _disabledHelperEngineMask.load();
    uint32_t next;
    do {
      next = disabled ? (prev | bit) : (prev & ~bit);
    } while (!_disabledHelperEngineMask.compare_exchange_weak(prev, next));
    publishHelperConfig();
  }
  // Comma-separated canonical engine names currently disabled (diagnostics,
  // Java-side introspection). Empty string when nothing is disabled.
  std::string disabledHelperEngines() const;
  // Replaces the entire disabled-engine set from a comma-separated list of
  // engine/vendor names (see execution/EngineNames.h for accepted spellings).
  // An empty or whitespace-only string clears every disable. Throws,
  // enumerating every helper engine actually compiled into this artifact,
  // when any name does not resolve to one of them -- never silently ignored.
  void setDisabledHelperEngines(const std::string& commaSeparatedNames);

  // Runtime override of the build-time SD_HELPER_PRIORITY engine order
  // (KernelDispatchHelper::helperEngines). Named engines take priority in the
  // order given; every other engine this artifact admits keeps its original
  // relative order, appended after. Empty means "no override" (pure
  // build-time default order).
  bool hasHelperEnginePriority() const {
    std::lock_guard<std::mutex> lock(_helperEnginePriorityMutex);
    return !_helperEnginePriority.empty();
  }
  std::vector<samediff::Engine> helperEnginePriorityOrder() const {
    std::lock_guard<std::mutex> lock(_helperEnginePriorityMutex);
    return _helperEnginePriority;
  }
  std::string helperEnginePriority() const;
  // Throws under the same compiled-in-helper validation as
  // setDisabledHelperEngines. An empty string is equivalent to
  // clearHelperEnginePriority().
  void setHelperEnginePriority(const std::string& commaSeparatedNames);
  void clearHelperEnginePriority() {
    {
      std::lock_guard<std::mutex> lock(_helperEnginePriorityMutex);
      _helperEnginePriority.clear();
    }
    publishHelperConfig();
  }

  // Comma-separated canonical names of every helper engine actually compiled
  // into this artifact (this artifact's own native engine, plus every vendor
  // library HAVE_* compiled in) -- the same list setDisabledHelperEngines /
  // setHelperEnginePriority validate against and report on rejection.
  std::string compiledInHelperEngines() const;

  // --- Per-op routing policy (ADR-0167) ---
  // Extends ADR-0163 above with per-(op, dtype, device) exclusivity instead
  // of a per-engine/per-backend global switch. State lives in
  // sd::config::RoutingPolicy (system/config/RoutingPolicy.h, a separate leaf
  // header/singleton, never a CoreConfig member) so this header needs no new
  // include; every method below is a one-line forward. Grammar, validation
  // and fail-closed semantics are documented on RoutingPolicy::setText().
  std::string opHelperPriority() const;
  void setOpHelperPriority(const std::string& rules);
  void clearOpHelperPriority();

  std::string dspOpBackendPriority() const;
  void setDspOpBackendPriority(const std::string& rules);
  void clearDspOpBackendPriority();

  // Comma-separated GraphBackend::name() of every DSP graph backend compiled into this artifact
  // (e.g. "OpenVINO,OneDNN Graph,Triton CPU") -- the exact set nd4j.dsp.opBackendPriority rules are
  // validated against at set time and reported against on rejection. "Compiled in" is not
  // "available for a plan": a rule naming a compiled-in backend the plan's execution mode does not
  // resolve fails closed at plan admission, naming that reason.
  std::string compiledInGraphBackends() const;

  std::string dspOpLaneRoute() const;
  void setDspOpLaneRoute(const std::string& rules);
  void clearDspOpLaneRoute();

  // --- KernelSpec emission-probe cache (EmissionProbe.h) ---
  // How many admission-probe verdicts (row, lane, device, dtypes, ranks, args) the process keeps in its LRU. The
  // default is EmissionProbe.h's kMaxProbeCacheEntries. 0 keeps none: every admission re-runs the lane's dry-run
  // emission, which is how a test forces a probe miss between two stages of one dispatch. A lower value trims the
  // cache at its next store. Never negative.
  static constexpr int defaultKernelSpecProbeCacheCapacity() { return 8192; }
  int kernelSpecProbeCacheCapacity() const { return _kernelSpecProbeCacheCapacity.load(); }
  void setKernelSpecProbeCacheCapacity(int capacity);

  // --- Threading ---
  int maxThreads() { return _maxThreads.load(); }
  void setMaxThreads(int max) { _maxThreads.store(max); }
  int maxMasterThreads() { return _maxMasterThreads.load(); }
  void setMaxMasterThreads(int max);
  int tadThreshold() { return _tadThreshold.load(); }
  void setTadThreshold(int v) { _tadThreshold.store(v); }
  int elementwiseThreshold() { return _elementThreshold.load(); }
  void setElementwiseThreshold(int v) { _elementThreshold.store(v); }

  // --- Data type ---
  sd::DataType defaultFloatDataType() { return _dataType.load(); }
  void setDefaultFloatDataType(sd::DataType dtype);
  bool precisionBoostAllowed() { return _precBoost.load(); }
  void allowPrecisionBoost(bool v) { _precBoost.store(v); }

  // --- Memory limits ---
  void setMaxPrimaryMemory(uint64_t maxBytes) { _maxTotalPrimaryMemory.store(maxBytes); }
  void setMaxSpecialMemory(uint64_t maxBytes) { _maxTotalSpecialMemory.store(maxBytes); }
  void setMaxDeviceMemory(uint64_t maxBytes) { _maxDeviceMemory.store(maxBytes); }
  uint64_t maxPrimaryMemory() { return _maxTotalPrimaryMemory.load(); }
  uint64_t maxSpecialMemory() { return _maxTotalSpecialMemory.load(); }
  // Per-process device (GPU) memory budget in bytes; -1 means unbounded (default).
  // Returned as int64_t so the -1 "unset" sentinel survives (siblings return
  // uint64_t and rely on consumers handling the wrap). Read by CudaMemoryPool to
  // cap this process's device pool usage and fail over to host/peer past it.
  int64_t maxDeviceMemory() { return _maxDeviceMemory.load(); }

  // --- CPU soft limit ---
  int cpuSoftLimitPercent() { return _cpuSoftLimitPercent.load(); }
  void setCpuSoftLimitPercent(int percent);

  // --- BLAS ---
  bool blasFallback() { return _blasFallback; }
  bool isEnableBlas() { return _enableBlasFall.load(); }
  void setEnableBlas(bool v) { _enableBlasFall.store(v); }
  bool isSerializeBlasCalls();
  void setSerializeBlasCalls(bool serialize);
  int getOpenBlasThreads();
  void setOpenBlasThreads(int threads);

  // --- Deletion control ---
  bool isDeleteSpecial() { return _deleteSpecial.load(); }
  void setDeleteSpecial(bool v) { _deleteSpecial.store(v); }
  bool isDeletePrimary() { return _deletePrimary.load(); }
  void setDeletePrimary(bool v) { _deletePrimary.store(v); }
  bool isDeleteShapeInfo() { return _deleteShapeInfo.load(); }
  void setDeleteShapeInfo(bool v) { _deleteShapeInfo.store(v); }

  // --- Diagnostics ---
  bool isCheckOutputChange() { return _checkOutputChange.load(); }
  void setCheckOutputChange(bool v) { _checkOutputChange.store(v); }
  bool isCheckInputChange() { return _checkInputChange.load(); }
  void setCheckInputChange(bool v) { _checkInputChange.store(v); }
  bool isLogNDArrayEvents() { return _logNDArrayEvents.load(); }
  void setLogNDArrayEvents(bool v) { _logNDArrayEvents.store(v); }
  bool isLogNativeNDArrayCreation() { return _logNativeNDArrayCreation.load(); }
  void setLogNativeNDArrayCreation(bool v) { _logNativeNDArrayCreation.store(v); }
  bool isFuncTracePrintAllocate() { return _funcTracePrintAllocate.load(); }
  void setFuncTracePrintAllocate(bool v) { _funcTracePrintAllocate.store(v); }
  bool isFuncTracePrintDeallocate() { return _funcTracePrintDeallocate.load(); }
  void setFuncTracePrintDeallocate(bool v) { _funcTracePrintDeallocate.store(v); }

  // --- Path helpers ---
  std::string homeDirectory() const;
  std::string cudaToolkitPath() const;

  /**
   * Initialize from environment variables.
   * Called once during Environment construction.
   */
  void initFromEnvironment();
};

}  // namespace config
}  // namespace sd

#endif  // LIBND4J_CORE_CONFIG_H
