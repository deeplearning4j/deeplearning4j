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

#ifndef LIBND4J_DSP_CONFIG_H
#define LIBND4J_DSP_CONFIG_H

#include <system/common.h>

#include <atomic>

namespace sd {
namespace config {

/**
 * DSP (DynamicShapePlan) configuration: batch-zero, batched GEMM,
 * cast elimination, frozen-constant folding, matmul segmentation, FP16 compute, cuBLAS settings,
 * symbolic shapes, frozen-shape transitions, capture pool, and OOM retry.
 */
class SD_LIB_EXPORT DspConfig {
 private:
  // Batch operations
  std::atomic<bool> _batchZero{true};
  std::atomic<bool> _batchZeroVerbose{false};
  std::atomic<bool> _batchZeroGapOnly{true};
  std::atomic<bool> _batchZeroKernel{false};
  std::atomic<bool> _batchedGemm{true};

  // Pool trim
  std::atomic<int> _trimInterval{5};

  // Optimization flags
  std::atomic<bool> _castElimination{true};
  // On: NativeDynamicShapePlan::detectFrozenConstants() seals slots whose output cannot change
  // (value-independent shape outputs, constant-only chains) as FROZEN_CONSTANT, and a segment of
  // only such slots is never dispatched. Off: no slot is sealed, every segment is dispatched on
  // every call. Read on each detection pass.
  std::atomic<bool> _frozenConstantFolding{true};
  std::atomic<bool> _matmulSegmentation{false};
  std::atomic<bool> _fp16Compute{false};
  std::atomic<bool> _cublasTf32Enabled{false};
  // The user's explicit opt-in to TF32 for the MLX lane's FLOAT32 contractions (graph/cpu/MlxNumerics.cpp). MLX reads
  // MLX_ENABLE_TF32 once per process and defaults it ON, so the lane writes this field into that variable before MLX's
  // first evaluation instead of leaving the default. Default OFF: a vendor contraction is configured for the reference
  // reading unless the user chooses otherwise (ADR-0184 decision 5). Env: ND4J_MLX_TF32.
  std::atomic<bool> _mlxTf32Enabled{false};
  std::atomic<bool> _cublasCaptureWorkspace{true};
  std::atomic<bool> _castSinkMatmul{false};
  std::atomic<bool> _gapTensorCores{false};  // default OFF: cublasSetMathMode switching overhead > benefit (~3 tok/s cost)

  // Gap capture tuning knobs
  std::atomic<int> _maxCapturableGapSlots{32};
  std::atomic<bool> _gapCaptureBlockExternalWorkspace{true};  // true = keep cuBLAS-backed gaps live
  std::atomic<int> _gapCaptureTensorCoreWarmup{5};  // exec count before enabling tensor cores in gaps

  // Symbolic shape ranges
  std::atomic<bool> _symbolicShapes{true};
  // Warmup steps baked in as a compile-time constant (formerly DSP_SYMBOLIC_SHAPE_WARMUP).
  // No runtime tuning is supported — the value was never tuned in practice.
  static constexpr int kSymbolicShapeWarmup = 2;

  // Frozen-shape transition
  std::atomic<bool> _freezeMergeSegments{true};
  std::atomic<bool> _freezeRecompile{false};

  // autoregressive_decode speculative multi-row commit (default ON; lossless, ADR 0106 Phase 2b /
  // ADR 0122: every window row is bit-identical to the width-1 computation of its position). See
  // AutoregressiveDecodeConfig::allowMultiRowCommit. SD_MTP_MULTI_ROW_COMMIT=0 (Java:
  // -Dnd4j.mtp.multiRowCommit=0 / Environment.setMtpMultiRowCommit(false)) is the explicit OFF switch
  // that commits exactly one token per speculative step through the scalar plan.
  std::atomic<bool> _mtpMultiRowCommit{true};

  // Capture buffer pool
  std::atomic<bool> _capturePoolEnabled{true};
  std::atomic<long long> _capturePoolMaxBytes{1073741824LL};
  // Disk budget of each compiled-kernel artifact tier's cache directory (KernelArtifactStore:
  // Triton, NVRTC, Vulkan SPIR-V, ...). A store that leaves a tier above it removes that
  // tier's least recently used entries. 0 = unbounded.
  std::atomic<long long> _kernelArtifactCacheMaxBytes{4LL * 1024 * 1024 * 1024};
  std::atomic<int> _captureHostWorkspaceMb{32};
  std::atomic<int> _captureWorkspaceMb{512};

  // OOM retry
  std::atomic<int> _captureOomMaxRetries{3};
  std::atomic<int> _captureOomRetryInterval{4};
  std::atomic<int> _cublasWorkspaceMb{256};
  std::atomic<int> _graphMetadataSafetyMb{256};
  std::atomic<bool> _proactiveEvictBeforeCapture{true};
  std::atomic<bool> _lruEviction{true};

  // Diagnostics
  std::string _diagnosticsCategories;
  std::string _diagnosticsLevel;
  std::string _diagnosticsFile;
  std::atomic<bool> _diagnosticsTrace{false};
  std::atomic<bool> _diagnosticsTiming{false};
  std::atomic<bool> _diagnosticsNativeDump{false};

  // Diagnostic limits
  std::atomic<int> _diagExecLimit{0};       // max exec count for verbose output dumps (0 = no limit)
  std::atomic<int> _diagDetailLimit{20};    // max mismatch/detail entries to log
  std::atomic<int> _traceExtInput{-1};      // specific external input index to trace (-1 = none)

  // Replay graph cache
  std::string _replayCacheDir;
  std::atomic<bool> _replayCacheEnabled{true};
  std::atomic<int> _traceSlot{-1};

  // Shape-keyed plan cache (one NativeDynamicShapePlan per (outputSet, shapeSig))
  std::atomic<float> _planCacheBudgetFraction{0.25f};  // fraction of free device memory (was 0.05 — too low for LLM plans)
  std::atomic<int> _planCacheMaxPlans{64};             // hard cap on cached plan count (GPU default)
  std::atomic<int> _planCacheMaxPlansCpu{4};           // hard cap for CPU builds (need prefill + decode plans)

  // Isolation flags for debugging composite replay accuracy
  std::atomic<bool> _disableViewFastpath{false};
  std::atomic<bool> _disableCastHwm{false};
  std::atomic<bool> _disableWorkspaceSkip{false};

  // Disk plan cache (persists serialized plan bytes across JVM restarts)
  std::string _planCacheDiskDir;
  std::atomic<bool> _planCacheDiskEnabled{true};
  std::atomic<bool> _planCacheDiskForceRecompile{false};
  std::string _planCacheOverrideDir;

  // ADR-0168 DispatchEpoch owner (defined in DspConfig.cpp): reports _fp16Compute / _cublasTf32Enabled.
  void publishNumericsPermission();

 public:
  DspConfig();

  // --- Batch operations ---
  bool batchZero() { return _batchZero.load(); }
  void setBatchZero(bool v) { _batchZero.store(v); }
  bool batchZeroVerbose() { return _batchZeroVerbose.load(); }
  void setBatchZeroVerbose(bool v) { _batchZeroVerbose.store(v); }
  bool batchZeroGapOnly() { return _batchZeroGapOnly.load(); }
  void setBatchZeroGapOnly(bool v) { _batchZeroGapOnly.store(v); }
  bool batchZeroKernel() { return _batchZeroKernel.load(); }
  void setBatchZeroKernel(bool v) { _batchZeroKernel.store(v); }
  bool batchedGemm() { return _batchedGemm.load(); }
  void setBatchedGemm(bool v) { _batchedGemm.store(v); }

  // --- Pool trim ---
  int trimInterval() { return _trimInterval.load(); }
  void setTrimInterval(int v) { _trimInterval.store(v); }

  // --- Optimization flags ---
  bool castElimination() { return _castElimination.load(); }
  void setCastElimination(bool v) { _castElimination.store(v); }
  bool frozenConstantFolding() { return _frozenConstantFolding.load(); }
  void setFrozenConstantFolding(bool v) { _frozenConstantFolding.store(v); }
  bool matmulSegmentation() { return _matmulSegmentation.load(); }
  void setMatmulSegmentation(bool v) { _matmulSegmentation.store(v); }
  // fp16Compute and cublasTf32Enabled are numerics permissions that admission reads live
  // (RowDispatch.cpp contractReadingPermitted); a change is reported to the ADR-0168 DispatchEpoch.
  bool fp16Compute() { return _fp16Compute.load(); }
  void setFp16Compute(bool v) {
    _fp16Compute.store(v);
    publishNumericsPermission();
  }
  bool cublasTf32Enabled() { return _cublasTf32Enabled.load(); }
  void setCublasTf32Enabled(bool v) {
    _cublasTf32Enabled.store(v);
    publishNumericsPermission();
  }
  // mlxTf32Enabled is read when the MLX lane first obtains a stream, and MLX keeps the value it was given for the rest of
  // the process: the lane refuses a change made after that point instead of running with a value MLX no longer reads.
  // It decides no admission, so it is not a DispatchEpoch input.
  bool mlxTf32Enabled() { return _mlxTf32Enabled.load(); }
  void setMlxTf32Enabled(bool v) { _mlxTf32Enabled.store(v); }
  bool cublasCaptureWorkspace() { return _cublasCaptureWorkspace.load(); }
  void setCublasCaptureWorkspace(bool v) { _cublasCaptureWorkspace.store(v); }
  bool castSinkMatmul() { return _castSinkMatmul.load(); }
  void setCastSinkMatmul(bool v) { _castSinkMatmul.store(v); }
  bool gapTensorCores() { return _gapTensorCores.load(); }
  void setGapTensorCores(bool v) { _gapTensorCores.store(v); }

  // --- Gap capture tuning ---
  int maxCapturableGapSlots() { return _maxCapturableGapSlots.load(); }
  void setMaxCapturableGapSlots(int v) { _maxCapturableGapSlots.store(v); }
  bool gapCaptureBlockExternalWorkspace() { return _gapCaptureBlockExternalWorkspace.load(); }
  void setGapCaptureBlockExternalWorkspace(bool v) { _gapCaptureBlockExternalWorkspace.store(v); }
  int gapCaptureTensorCoreWarmup() { return _gapCaptureTensorCoreWarmup.load(); }
  void setGapCaptureTensorCoreWarmup(int v) { _gapCaptureTensorCoreWarmup.store(v); }

  // --- Symbolic shapes ---
  bool symbolicShapes() { return _symbolicShapes.load(); }
  void setSymbolicShapes(bool v) { _symbolicShapes.store(v); }
  // Warmup step count is a compile-time constant; setter is a no-op for backward compat.
  static constexpr int symbolicShapeWarmup() { return kSymbolicShapeWarmup; }
  void setSymbolicShapeWarmup(int /*v*/) { /* baked-in constant; setter retained as no-op */ }

  // --- Frozen-shape transition ---
  bool freezeMergeSegments() { return _freezeMergeSegments.load(); }
  void setFreezeMergeSegments(bool v) { _freezeMergeSegments.store(v); }
  bool freezeRecompile() { return _freezeRecompile.load(); }
  void setFreezeRecompile(bool v) { _freezeRecompile.store(v); }

  // --- autoregressive_decode MTP multi-row commit ---
  // Read by every autoregressive_decode call (CPU, CUDA, Vulkan-via-CPU loop) when it builds its
  // decode config, so a change applies to the next decode call, not to one already running.
  bool mtpMultiRowCommit() { return _mtpMultiRowCommit.load(); }
  void setMtpMultiRowCommit(bool v) { _mtpMultiRowCommit.store(v); }

  // --- Capture buffer pool ---
  bool capturePoolEnabled() { return _capturePoolEnabled.load(); }
  void setCapturePoolEnabled(bool v) { _capturePoolEnabled.store(v); }
  long long capturePoolMaxBytes() { return _capturePoolMaxBytes.load(); }
  void setCapturePoolMaxBytes(long long v) { _capturePoolMaxBytes.store(v); }
  long long kernelArtifactCacheMaxBytes() { return _kernelArtifactCacheMaxBytes.load(); }
  void setKernelArtifactCacheMaxBytes(long long v) { _kernelArtifactCacheMaxBytes.store(v < 0 ? 0 : v); }
  int captureHostWorkspaceMb() { return _captureHostWorkspaceMb.load(); }
  void setCaptureHostWorkspaceMb(int mb) { _captureHostWorkspaceMb.store(mb); }
  int captureWorkspaceMb() { return _captureWorkspaceMb.load(); }
  void setCaptureWorkspaceMb(int mb) { _captureWorkspaceMb.store(mb); }

  // --- OOM retry ---
  int captureOomMaxRetries() { return _captureOomMaxRetries.load(); }
  void setCaptureOomMaxRetries(int v) { _captureOomMaxRetries.store(v); }
  int captureOomRetryInterval() { return _captureOomRetryInterval.load(); }
  void setCaptureOomRetryInterval(int v) { _captureOomRetryInterval.store(v); }
  int cublasWorkspaceMb() { return _cublasWorkspaceMb.load(); }
  void setCublasWorkspaceMb(int v) { _cublasWorkspaceMb.store(v); }
  int graphMetadataSafetyMb() { return _graphMetadataSafetyMb.load(); }
  void setGraphMetadataSafetyMb(int v) { _graphMetadataSafetyMb.store(v); }
  bool proactiveEvictBeforeCapture() { return _proactiveEvictBeforeCapture.load(); }
  void setProactiveEvictBeforeCapture(bool v) { _proactiveEvictBeforeCapture.store(v); }
  bool lruEviction() { return _lruEviction.load(); }
  void setLruEviction(bool v) { _lruEviction.store(v); }

  // --- Diagnostics ---
  const std::string& diagnosticsCategories() const { return _diagnosticsCategories; }
  void setDiagnosticsCategories(const std::string& v) { _diagnosticsCategories = v; }
  const std::string& diagnosticsLevel() const { return _diagnosticsLevel; }
  void setDiagnosticsLevel(const std::string& v) { _diagnosticsLevel = v; }
  const std::string& diagnosticsFile() const { return _diagnosticsFile; }
  void setDiagnosticsFile(const std::string& v) { _diagnosticsFile = v; }
  bool diagnosticsTrace() { return _diagnosticsTrace.load(); }
  void setDiagnosticsTrace(bool v) { _diagnosticsTrace.store(v); }
  bool diagnosticsTiming() { return _diagnosticsTiming.load(); }
  void setDiagnosticsTiming(bool v) { _diagnosticsTiming.store(v); }
  bool diagnosticsNativeDump() { return _diagnosticsNativeDump.load(); }
  void setDiagnosticsNativeDump(bool v) { _diagnosticsNativeDump.store(v); }

  // --- Diagnostic limits ---
  int diagExecLimit() { return _diagExecLimit.load(); }
  void setDiagExecLimit(int v) { _diagExecLimit.store(v); }
  int diagDetailLimit() { return _diagDetailLimit.load(); }
  void setDiagDetailLimit(int v) { _diagDetailLimit.store(v); }
  int traceExtInput() { return _traceExtInput.load(); }
  void setTraceExtInput(int v) { _traceExtInput.store(v); }

  // --- Replay graph cache ---
  const std::string& replayCacheDir() const { return _replayCacheDir; }
  void setReplayCacheDir(const std::string& v) { _replayCacheDir = v; }
  bool replayCacheEnabled() { return _replayCacheEnabled.load(); }
  void setReplayCacheEnabled(bool v) { _replayCacheEnabled.store(v); }
  int traceSlot() { return _traceSlot.load(); }
  void setTraceSlot(int v) { _traceSlot.store(v); }

  // --- Shape-keyed plan cache ---
  float planCacheBudgetFraction() { return _planCacheBudgetFraction.load(); }
  void setPlanCacheBudgetFraction(float v) { _planCacheBudgetFraction.store(v); }
  int planCacheMaxPlans() { return _planCacheMaxPlans.load(); }
  void setPlanCacheMaxPlans(int v) { _planCacheMaxPlans.store(v); }
  int planCacheMaxPlansCpu() { return _planCacheMaxPlansCpu.load(); }
  void setPlanCacheMaxPlansCpu(int v) { _planCacheMaxPlansCpu.store(v); }

  // --- Isolation flags ---
  bool dspDisableViewFastpath() { return _disableViewFastpath.load(); }
  void setDspDisableViewFastpath(bool v) { _disableViewFastpath.store(v); }
  bool dspDisableCastHwm() { return _disableCastHwm.load(); }
  void setDspDisableCastHwm(bool v) { _disableCastHwm.store(v); }
  bool dspDisableWorkspaceSkip() { return _disableWorkspaceSkip.load(); }
  void setDspDisableWorkspaceSkip(bool v) { _disableWorkspaceSkip.store(v); }

  // --- Disk plan cache ---
  const std::string& planCacheDiskDir() const { return _planCacheDiskDir; }
  void setPlanCacheDiskDir(const std::string& v) { _planCacheDiskDir = v; }
  bool planCacheDiskEnabled() { return _planCacheDiskEnabled.load(); }
  void setPlanCacheDiskEnabled(bool v) { _planCacheDiskEnabled.store(v); }
  bool planCacheDiskForceRecompile() { return _planCacheDiskForceRecompile.load(); }
  void setPlanCacheDiskForceRecompile(bool v) { _planCacheDiskForceRecompile.store(v); }
  const std::string& planCacheOverrideDir() const { return _planCacheOverrideDir; }
  void setPlanCacheOverrideDir(const std::string& v) { _planCacheOverrideDir = v; }

  /**
   * Initialize from environment variables.
   */
  void initFromEnvironment();
};

}  // namespace config
}  // namespace sd

#endif  // LIBND4J_DSP_CONFIG_H
