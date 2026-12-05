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

#ifndef LIBND4J_TRITON_CONFIG_H
#define LIBND4J_TRITON_CONFIG_H

#include <system/common.h>

#include <atomic>
#include <string>

namespace sd {
namespace config {

/**
 * Triton GPU compilation configuration: build threads, caching, cooperative
 * launch, kernel tuning (warps/stages/CTAs/registers), CUDA graph integration,
 * segment fusion, debugging flags, section fusion scoring, and op exclusions.
 */
class SD_LIB_EXPORT TritonConfig {
 private:
  // Build settings
  std::atomic<int> _buildThreads{8};
  std::atomic<bool> _cacheEnabled{true};
  // Soft byte budget for resident CUmodule handles per device. When exceeded,
  // least-recently-used kernels are evicted via cuModuleUnload and reloaded
  // from the disk cache on next use. 0 = unlimited (no eviction).
  // Default 512MB — sufficient for all SmolDocling Triton kernels while
  // preventing unbounded GPU memory consumption when more op types are compiled.
  // Set via ND4J_TRITON_MODULE_RESIDENCY_BUDGET_BYTES.
  std::atomic<int64_t> _moduleResidencyBudgetBytes{536870912LL};
  // If >0, warn (DSP_DIAG + sd_printf) when per-device compiled-module memory
  // exceeds this byte threshold. 0 = no warning. Backend-neutral: governs
  // Triton CUmodules and Vulkan SPIR-V pipelines alike (see
  // graph/ModuleResidencyWarning.h). Set via ND4J_TRITON_MODULE_RESIDENCY_WARN_BYTES.
  std::atomic<int64_t> _moduleResidencyWarnBytes{0};
  // Counter incremented every time the module-residency warn path fires
  // (once per device per latch owner per warn epoch). Exposed for tests —
  // sd_printf writes to native fd 1 which Java's System.setOut cannot
  // intercept, so tests observe the warn path via this counter instead.
  std::atomic<int64_t> _moduleResidencyWarnFireCount{0};
  // Warn epoch. Clearing the fire counter starts a new epoch, which re-arms
  // every ModuleResidencyWarnLatch so the next crossing is reported again.
  std::atomic<int64_t> _moduleResidencyWarnEpoch{0};
  // Backend-neutral residency LRU counters, shared by Triton CUmodule eviction
  // and Vulkan VkPipeline eviction (both enforce _moduleResidencyBudgetBytes
  // per device). Eviction count/bytes move when an unpinned resident module is
  // unloaded to get back under budget; reload count moves when an evicted
  // module is rebuilt from its retained binary (Triton disk cache / Vulkan
  // in-memory SPIR-V tier) instead of being compiled again; pinned-over-budget
  // moves once per device per warn epoch when the modules pinned by live
  // captures/recordings alone exceed the budget (nothing left to evict).
  std::atomic<int64_t> _moduleEvictionCount{0};
  std::atomic<int64_t> _moduleEvictedBytes{0};
  std::atomic<int64_t> _moduleReloadCount{0};
  std::atomic<int64_t> _modulePinnedOverBudgetCount{0};
  // How a compiled GPU module was obtained when a segment needed it. Shared by
  // every backend with a module-residency LRU:
  //   CUDA (Triton): compiles = TTIR->binary compilations, diskLoads = binaries
  //     read from the Triton disk cache (first load of that content on the
  //     device), sharedHits = the resident module of an identical kernel (same
  //     disk-cache key, same device) was reused with neither.
  //   Vulkan (VulkanPipelineCache::acquire): compiles = MLIR->SPIR-V lowerings,
  //     diskLoads = pipelines built from SPIR-V read from a bundle artifact or
  //     the Tier-1 SPIR-V disk cache, sharedHits = a resident pipeline with the
  //     same content key on the same device was reused.
  // Reloads after eviction count under _moduleReloadCount only.
  std::atomic<int64_t> _moduleCompileCount{0};
  std::atomic<int64_t> _moduleDiskLoadCount{0};
  std::atomic<int64_t> _moduleSharedHitCount{0};
  // If true (default), all compiled CompiledKernel modules are force-loaded into
  // GPU memory in a single batched pass at the end of platformPrecompileSegments,
  // rather than being loaded lazily on first use. Set via
  // ND4J_TRITON_BATCH_PRELOAD_MODULES.
  std::atomic<bool> _batchPreloadModules{true};
  std::atomic<bool> _cooperativeLaunch{false};
  std::atomic<int> _coopTargetBlocks{0};
  std::atomic<int> _maxSubsegmentOps{0};
  std::atomic<int> _maxSubsegmentSections{0};
  std::atomic<bool> _verbose{false};
  std::atomic<bool> _dumpSections{false};
  std::atomic<bool> _dumpArgs{false};
  std::atomic<bool> _logAllPatterns{false};
  std::atomic<bool> _alwaysCompile{false};
  std::atomic<bool> _kernelDump{false};
  std::atomic<bool> _kernelOverride{false};
  std::atomic<bool> _invalidateOnPlanFree{false};

  // Kernel tuning
  std::atomic<int> _numWarps{0};
  std::atomic<int> _numStages{0};
  std::atomic<int> _numCTAs{1};
  std::atomic<int> _maxNreg{0};
  std::atomic<int> _attentionBlockN{0};
  std::atomic<bool> _enableFpFusion{true};
  std::atomic<bool> _disableLineInfo{false};

  // Directories
  std::string _cacheDir;
  std::string _dumpDir;
  std::string _overrideDir;
  std::string _overrideArch;

  // CUDA graph integration
  std::atomic<bool> _allowFallbackCapture{true};
  std::atomic<bool> _graphCapture{true};
  std::atomic<bool> _dumpGraphDot{false};
  std::atomic<bool> _graphCtxPush{false};
  std::atomic<bool> _graphReinstantiate{false};
  std::atomic<bool> _graphAutoFree{false};
  std::atomic<bool> _graphDotVerbose{false};
  std::atomic<bool> _mergedCaptureThroughViews{true};

  // Compilation scope
  std::atomic<bool> _compileAll{false};
  std::string _includeTypes;

  // Segment fusion
  std::atomic<bool> _fuseIdentityShapes{true};
  std::atomic<bool> _fuseCastChains{true};
  std::atomic<bool> _specializePermuteSeq1{true};
  std::atomic<bool> _fusedMatmul{false};
  std::atomic<bool> _fuseAttentionNeighborhoods{true};

  // Debugging
  std::atomic<bool> _skipKernels{false};
  std::atomic<bool> _verifyKernels{false};
  std::atomic<bool> _verifyKeepNative{false};
  std::atomic<int> _maxSubKernelIndex{-1};
  std::atomic<bool> _verifyFullSnapshot{false};
  std::atomic<bool> _forceRecapture{false};
  std::atomic<bool> _warmupOnly{false};
  std::atomic<int> _captureMinExec{2};

  // Optimization flags shared between Triton and cuBLAS
  std::atomic<bool> _tf32Enabled{false};
  std::atomic<bool> _consolidatedArgTable{false};
  std::atomic<bool> _argDirtyTracking{false};
  std::atomic<bool> _sectionFusion{true};
  std::atomic<bool> _fusionScoring{true};
  std::atomic<float> _fusionMinScore{5.0f};

  // ADR-0168 DispatchEpoch owners (defined in TritonConfig.cpp, so this header needs no new include):
  // report _tf32Enabled (a numerics permission) and the compile scope (_compileAll, _includeTypes,
  // _graphCapture). Called from the setters and at the end of initFromEnvironment().
  void publishNumericsPermission();
  void publishCompileScope();

 public:
  TritonConfig();

  // --- Build settings ---
  int buildThreads() { return _buildThreads.load(); }
  void setBuildThreads(int threads);
  bool cacheEnabled() { return _cacheEnabled.load(); }
  void setCacheEnabled(bool v) { _cacheEnabled.store(v); }
  int64_t moduleResidencyBudgetBytes() { return _moduleResidencyBudgetBytes.load(); }
  void setModuleResidencyBudgetBytes(int64_t bytes) {
    _moduleResidencyBudgetBytes.store(bytes < 0 ? 0 : bytes);
  }
  int64_t moduleResidencyWarnBytes() { return _moduleResidencyWarnBytes.load(); }
  void setModuleResidencyWarnBytes(int64_t bytes) {
    _moduleResidencyWarnBytes.store(bytes < 0 ? 0 : bytes);
  }
  int64_t moduleResidencyWarnFireCount() { return _moduleResidencyWarnFireCount.load(); }
  void incrementModuleResidencyWarnFireCount() {
    _moduleResidencyWarnFireCount.fetch_add(1, std::memory_order_relaxed);
  }
  void clearModuleResidencyWarnFireCount() {
    _moduleResidencyWarnFireCount.store(0);
    _moduleResidencyWarnEpoch.fetch_add(1, std::memory_order_acq_rel);
  }
  int64_t moduleResidencyWarnEpoch() { return _moduleResidencyWarnEpoch.load(std::memory_order_acquire); }
  int64_t moduleEvictionCount() { return _moduleEvictionCount.load(std::memory_order_relaxed); }
  int64_t moduleEvictedBytes() { return _moduleEvictedBytes.load(std::memory_order_relaxed); }
  int64_t moduleReloadCount() { return _moduleReloadCount.load(std::memory_order_relaxed); }
  int64_t modulePinnedOverBudgetCount() {
    return _modulePinnedOverBudgetCount.load(std::memory_order_relaxed);
  }
  void recordModuleEviction(int64_t bytes) {
    _moduleEvictionCount.fetch_add(1, std::memory_order_relaxed);
    _moduleEvictedBytes.fetch_add(bytes < 0 ? 0 : bytes, std::memory_order_relaxed);
  }
  void recordModuleReload() { _moduleReloadCount.fetch_add(1, std::memory_order_relaxed); }
  void incrementModulePinnedOverBudgetCount() {
    _modulePinnedOverBudgetCount.fetch_add(1, std::memory_order_relaxed);
  }
  int64_t moduleCompileCount() { return _moduleCompileCount.load(std::memory_order_relaxed); }
  int64_t moduleDiskLoadCount() { return _moduleDiskLoadCount.load(std::memory_order_relaxed); }
  int64_t moduleSharedHitCount() { return _moduleSharedHitCount.load(std::memory_order_relaxed); }
  void recordModuleCompile() { _moduleCompileCount.fetch_add(1, std::memory_order_relaxed); }
  void recordModuleDiskLoad() { _moduleDiskLoadCount.fetch_add(1, std::memory_order_relaxed); }
  void recordModuleSharedHit() { _moduleSharedHitCount.fetch_add(1, std::memory_order_relaxed); }
  // Zeroes the LRU counters and the module-source counters (compiles, disk
  // loads, shared hits). Shares the warn epoch with
  // clearModuleResidencyWarnFireCount(): bumping it re-arms the
  // pinned-over-budget latches too, so a test can observe a fresh crossing.
  void clearModuleEvictionCounters() {
    _moduleEvictionCount.store(0);
    _moduleEvictedBytes.store(0);
    _moduleReloadCount.store(0);
    _modulePinnedOverBudgetCount.store(0);
    _moduleCompileCount.store(0);
    _moduleDiskLoadCount.store(0);
    _moduleSharedHitCount.store(0);
    _moduleResidencyWarnEpoch.fetch_add(1, std::memory_order_acq_rel);
  }
  bool batchPreloadModules() { return _batchPreloadModules.load(); }
  void setBatchPreloadModules(bool v) { _batchPreloadModules.store(v); }
  bool cooperativeLaunch() { return _cooperativeLaunch.load(); }
  void setCooperativeLaunch(bool v) { _cooperativeLaunch.store(v); }
  int coopTargetBlocks() { return _coopTargetBlocks.load(); }
  void setCoopTargetBlocks(int blocks);
  int maxSubsegmentOps() { return _maxSubsegmentOps.load(); }
  void setMaxSubsegmentOps(int ops);
  int maxSubsegmentSections() { return _maxSubsegmentSections.load(); }
  void setMaxSubsegmentSections(int sections);
  bool isVerbose() { return _verbose.load(); }
  void setVerbose(bool v) { _verbose.store(v); }
  bool dumpSections() { return _dumpSections.load(); }
  void setDumpSections(bool v) { _dumpSections.store(v); }
  bool dumpArgs() { return _dumpArgs.load(); }
  void setDumpArgs(bool v) { _dumpArgs.store(v); }
  bool logAllPatterns() { return _logAllPatterns.load(); }
  void setLogAllPatterns(bool v) { _logAllPatterns.store(v); }
  bool alwaysCompile() { return _alwaysCompile.load(); }
  void setAlwaysCompile(bool v) { _alwaysCompile.store(v); }
  bool invalidateOnPlanFree() { return _invalidateOnPlanFree.load(); }
  void setInvalidateOnPlanFree(bool v) { _invalidateOnPlanFree.store(v); }
  bool kernelDump() { return _kernelDump.load(); }
  void setKernelDump(bool v) { _kernelDump.store(v); }
  bool kernelOverride() { return _kernelOverride.load(); }
  void setKernelOverride(bool v) { _kernelOverride.store(v); }

  // --- Kernel tuning ---
  int numWarps() { return _numWarps.load(); }
  void setNumWarps(int warps);
  int numStages() { return _numStages.load(); }
  void setNumStages(int stages);
  int numCTAs() { return _numCTAs.load(); }
  void setNumCTAs(int ctas);
  int maxNreg() { return _maxNreg.load(); }
  void setMaxNreg(int v);
  int attentionBlockN() { return _attentionBlockN.load(); }
  void setAttentionBlockN(int v);
  bool enableFpFusion() { return _enableFpFusion.load(); }
  void setEnableFpFusion(bool v) { _enableFpFusion.store(v); }
  bool disableLineInfo() { return _disableLineInfo.load(); }
  void setDisableLineInfo(bool v) { _disableLineInfo.store(v); }

  // --- Directories ---
  std::string cacheDir() const { return _cacheDir; }
  void setCacheDir(const std::string& v) { _cacheDir = v; }
  std::string dumpDir() const { return _dumpDir; }
  void setDumpDir(const std::string& v) { _dumpDir = v; }
  std::string overrideDir() const { return _overrideDir; }
  void setOverrideDir(const std::string& v) { _overrideDir = v; }
  std::string overrideArch() const { return _overrideArch; }
  void setOverrideArch(const std::string& v) { _overrideArch = v; }

  // --- CUDA graph integration ---
  bool allowFallbackCapture() { return _allowFallbackCapture.load(); }
  void setAllowFallbackCapture(bool v) { _allowFallbackCapture.store(v); }
  bool graphCapture() { return _graphCapture.load(); }
  void setGraphCapture(bool v) {
    _graphCapture.store(v);
    publishCompileScope();
  }
  bool dumpGraphDot() { return _dumpGraphDot.load(); }
  void setDumpGraphDot(bool v) { _dumpGraphDot.store(v); }
  bool graphCtxPush() { return _graphCtxPush.load(); }
  void setGraphCtxPush(bool v) { _graphCtxPush.store(v); }
  bool graphReinstantiate() { return _graphReinstantiate.load(); }
  void setGraphReinstantiate(bool v) { _graphReinstantiate.store(v); }
  bool graphAutoFree() { return _graphAutoFree.load(); }
  void setGraphAutoFree(bool v) { _graphAutoFree.store(v); }
  bool graphDotVerbose() { return _graphDotVerbose.load(); }
  void setGraphDotVerbose(bool v) { _graphDotVerbose.store(v); }
  bool mergedCaptureThroughViews() { return _mergedCaptureThroughViews.load(); }
  void setMergedCaptureThroughViews(bool v) { _mergedCaptureThroughViews.store(v); }

  // --- Compilation scope ---
  bool compileAll() { return _compileAll.load(); }
  void setCompileAll(bool v) {
    _compileAll.store(v);
    publishCompileScope();
  }
  std::string includeTypes() const { return _includeTypes; }
  void setIncludeTypes(const std::string& v) {
    _includeTypes = v;
    publishCompileScope();
  }

  // --- Segment fusion ---
  bool fuseIdentityShapes() { return _fuseIdentityShapes.load(); }
  void setFuseIdentityShapes(bool v) { _fuseIdentityShapes.store(v); }
  bool fuseCastChains() { return _fuseCastChains.load(); }
  void setFuseCastChains(bool v) { _fuseCastChains.store(v); }
  bool specializePermuteSeq1() { return _specializePermuteSeq1.load(); }
  void setSpecializePermuteSeq1(bool v) { _specializePermuteSeq1.store(v); }
  bool fusedMatmul() { return _fusedMatmul.load(); }
  void setFusedMatmul(bool v) { _fusedMatmul.store(v); }
  bool fuseAttentionNeighborhoods() { return _fuseAttentionNeighborhoods.load(); }
  void setFuseAttentionNeighborhoods(bool v) { _fuseAttentionNeighborhoods.store(v); }

  // --- Debugging ---
  bool skipKernels() { return _skipKernels.load(); }
  void setSkipKernels(bool v) { _skipKernels.store(v); }
  bool verifyKernels() { return _verifyKernels.load(); }
  void setVerifyKernels(bool v) { _verifyKernels.store(v); }
  bool verifyKeepNative() { return _verifyKeepNative.load(); }
  void setVerifyKeepNative(bool v) { _verifyKeepNative.store(v); }
  int maxSubKernelIndex() { return _maxSubKernelIndex.load(); }
  void setMaxSubKernelIndex(int v) { _maxSubKernelIndex.store(v); }
  bool verifyFullSnapshot() { return _verifyFullSnapshot.load(); }
  void setVerifyFullSnapshot(bool v) { _verifyFullSnapshot.store(v); }
  bool forceRecapture() { return _forceRecapture.load(); }
  void setForceRecapture(bool v) { _forceRecapture.store(v); }
  bool warmupOnly() { return _warmupOnly.load(); }
  void setWarmupOnly(bool v) { _warmupOnly.store(v); }
  int captureMinExec() { return _captureMinExec.load(); }
  void setCaptureMinExec(int v) { _captureMinExec.store(v); }

  // --- Optimization flags ---
  bool tf32Enabled() { return _tf32Enabled.load(); }
  void setTf32Enabled(bool v) {
    _tf32Enabled.store(v);
    publishNumericsPermission();
  }
  bool consolidatedArgTable() { return _consolidatedArgTable.load(); }
  void setConsolidatedArgTable(bool v) { _consolidatedArgTable.store(v); }
  bool argDirtyTracking() { return _argDirtyTracking.load(); }
  void setArgDirtyTracking(bool v) { _argDirtyTracking.store(v); }
  bool sectionFusion() { return _sectionFusion.load(); }
  void setSectionFusion(bool v) { _sectionFusion.store(v); }
  bool fusionScoring() { return _fusionScoring.load(); }
  void setFusionScoring(bool v) { _fusionScoring.store(v); }
  float fusionMinScore() { return _fusionMinScore.load(); }
  void setFusionMinScore(float v) { _fusionMinScore.store(v); }

  /**
   * Initialize from environment variables.
   */
  void initFromEnvironment();
};

}  // namespace config
}  // namespace sd

#endif  // LIBND4J_TRITON_CONFIG_H
