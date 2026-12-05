/*
 *  ******************************************************************************
 *  *
 *  *
 *  * This program and the accompanying materials are made available under the
 *  * terms of the Apache License, Version 2.0 which is available at
 *  * https://www.apache.org/licenses/LICENSE-2.0.
 *  *
 *  *  See the NOTICE file distributed with this work for additional
 *  *  information regarding copyright ownership.
 *  * Unless required by applicable law or agreed to in writing, software
 *  * distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
 *  * WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
 *  * License for the specific language governing permissions and limitations
 *  * under the License.
 *  *
 *  * SPDX-License-Identifier: Apache-2.0
 *  *****************************************************************************
 */

package org.nd4j.linalg.hexagon;

import org.bytedeco.javacpp.BytePointer;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.factory.Environment;
import org.nd4j.linalg.hexagon.bindings.Nd4jHexagon;

/**
 * {@link Environment} for the Hexagon NPU backend, forwarding to the native
 * {@code sd::Environment} singleton through the JavaCPP-generated {@link Nd4jHexagon} binding,
 * plus the Hexagon NPU device-info queries ({@link #getNpuVersion()}, {@link #getHvxVectorWidth()},
 * {@link #getTcmCapacity()}, {@link #prefersInt8()}).
 *
 * <p>The nd4jhexagon artifact is built from the same {@code sd::Environment} /
 * {@code sd::config::*Config} sources as every other backend
 * ({@code libnd4j/include/system/Environment.h} is the source of truth), so the core,
 * lifecycle, Triton, DSP and print knobs are real native forwards. Knobs only a cuBLAS / CUDA
 * runtime reads have no native reader in a Hexagon build: their getters report absence
 * ({@code -1} / {@code false}) and their setters throw (same contract as
 * {@code VulkanEnvironment}).</p>
 *
 * <p>The checked-in binding predates the TritonConfig module-residency counters
 * (eviction / evicted-bytes / reload / pinned-over-budget / compile / disk-load / shared-hit)
 * and DspConfig {@code mtpMultiRowCommit}. Those exist natively but cannot be reached until
 * the binding is regenerated ({@code -Djavacpp.generate}); until then their getters report
 * {@code -1} / {@code false} (unknown) and their writers throw, rather than returning
 * the interface's zero defaults as if they were measured.</p>
 *
 * <p>Native code is loaded lazily: {@link #getInstance()} and the NPU device-info methods never
 * touch the native library, so {@code HexagonBackend.getCapabilities()} stays answerable on
 * hosts without NPU hardware. The first native-backed call loads it.</p>
 *
 * See ADR 0088 (Hexagon MLIR Backend) for the binding plan and HexagonBackendSmokeTest for the
 * contract tests.
 */
public class HexagonEnvironment implements Environment {

    /** Lazily-initialised singleton; constructing it loads no native code. */
    private static final class Holder {
        private static final HexagonEnvironment INSTANCE = new HexagonEnvironment();
    }

    /** Loads the native library and binds {@code sd::Environment::getInstance()} on first use. */
    private static final class NativeEnvironment {
        private static final Nd4jHexagon.Environment INSTANCE = Nd4jHexagon.Environment.getInstance();
    }

    /**
     * HAVE_MLIR is a build capability of the loaded artifact. The Hexagon preset does not parse
     * config.h, so the binding has no HAVE_MLIR constant; libnd4j's buildInfo() emits one bare
     * {@code HAVE_*} line per compiled-in capability, which is the authoritative report.
     */
    private static final class MlirCapability {
        private static final boolean ENABLED =
                Environment.buildInfoDeclares(new Nd4jHexagon().buildInfo(), "HAVE_MLIR");
    }

    protected boolean funcTracePrintJavaOnly = false;
    protected boolean workspaceTrackOpenClose = false;
    protected int numEventsToKeep = -1;
    protected boolean truncateNDArrayLongStrings = false;
    protected boolean variableTracingEnabled = false;

    private HexagonEnvironment() {
        // Private constructor for singleton
    }

    public static HexagonEnvironment getInstance() {
        return Holder.INSTANCE;
    }

    private static Nd4jHexagon.Environment e() {
        return NativeEnvironment.INSTANCE;
    }

    private static UnsupportedOperationException cudaUnsupported() {
        return new UnsupportedOperationException(
                "CUDA/cuBLAS configuration is not available on the Hexagon backend");
    }

    private static UnsupportedOperationException staleBinding(String what) {
        return new UnsupportedOperationException(what + " exists in libnd4j but is not in the "
                + "checked-in Nd4jHexagon binding; regenerate it with -Djavacpp.generate");
    }

    // ─── Hexagon NPU device info (no native code required) ────────────────────

    /**
     * Get the Hexagon NPU version string (e.g., "v68", "v69", "v73", "v75").
     * The Hexagon binding exports no NPU version query, so this reads HEXAGON_NPU_VERSION.
     * @return NPU version, or "v73" when not configured
     */
    public String getNpuVersion() {
        return System.getenv().getOrDefault("HEXAGON_NPU_VERSION", "v73");
    }

    /**
     * HVX vector register width in bytes.
     * @return 128 — HVX operates on 128-byte vectors on all supported NPU versions
     */
    public int getHvxVectorWidth() {
        return 128;
    }

    /**
     * Get TCM (Tightly Coupled Memory) capacity in bytes for the configured NPU version.
     * Architectural sizes per version: the Hexagon binding exports no TCM query.
     */
    public long getTcmCapacity() {
        String version = getNpuVersion();
        switch (version) {
            case "v75":
                return 1024L * 1024;      // 1 MB
            case "v73":
                return 512L * 1024;       // 512 KB
            case "v68":
            case "v69":
            default:
                return 256L * 1024;       // 256 KB
        }
    }

    /**
     * Check if INT8 is the preferred data type.
     * @return true — Hexagon NPUs are optimized for INT8 quantized inference
     */
    public boolean prefersInt8() {
        return true;
    }

    // ─── Build capabilities ───────────────────────────────────────────────────

    @Override
    public boolean isMlirEnabled() {
        return MlirCapability.ENABLED;
    }

    /** A Hexagon build carries no cuBLAS handle policy, so the TF32 flag has no native reader. */
    @Override
    public boolean isCublasTf32Supported() {
        return false;
    }

    /** A Hexagon build has no CUDA graph capture, so the capture-workspace flag has no reader. */
    @Override
    public boolean isCublasCaptureWorkspaceSupported() {
        return false;
    }

    // ─── Core settings (sd::config::CoreConfig via sd::Environment) ───────────

    @Override public boolean isEnableBlas() { return e().isEnableBlas(); }
    @Override public void setEnableBlas(boolean reallyEnable) { e().setEnableBlas(reallyEnable); }
    @Override public boolean isLogNativeNDArrayCreation() { return e().isLogNativeNDArrayCreation(); }
    @Override public void setLogNativeNDArrayCreation(boolean v) { e().setLogNativeNDArrayCreation(v); }
    @Override public boolean isCheckOutputChange() { return e().isCheckOutputChange(); }
    @Override public void setCheckOutputChange(boolean reallyCheck) { e().setCheckOutputChange(reallyCheck); }
    @Override public boolean isCheckInputChange() { return e().isCheckInputChange(); }
    @Override public void setCheckInputChange(boolean reallyCheck) { e().setCheckInputChange(reallyCheck); }
    @Override public void setLogNDArrayEvents(boolean logNDArrayEvents) { e().setLogNDArrayEvents(logNDArrayEvents); }
    @Override public boolean isLogNDArrayEvents() { return e().isLogNDArrayEvents(); }
    @Override public boolean isDeleteShapeInfo() { return e().isDeleteShapeInfo(); }
    @Override public void setDeleteShapeInfo(boolean reallyDelete) { e().setDeleteShapeInfo(reallyDelete); }
    @Override public int blasMajorVersion() { return e().blasMajorVersion(); }
    @Override public int blasMinorVersion() { return e().blasMinorVersion(); }
    @Override public int blasPatchVersion() { return e().blasPatchVersion(); }
    @Override public boolean isVerbose() { return e().isVerbose(); }
    @Override public void setVerbose(boolean reallyVerbose) { e().setVerbose(reallyVerbose); }
    @Override public boolean isDebug() { return e().isDebug(); }
    @Override public boolean isProfiling() { return e().isProfiling(); }
    @Override public boolean isDetectingLeaks() { return e().isDetectingLeaks(); }
    @Override public boolean isDebugAndVerbose() { return e().isDebugAndVerbose(); }
    @Override public void setDebug(boolean reallyDebug) { e().setDebug(reallyDebug); }
    @Override public void setProfiling(boolean reallyProfile) { e().setProfiling(reallyProfile); }
    @Override public void setLeaksDetector(boolean reallyDetect) { e().setLeaksDetector(reallyDetect); }
    @Override public boolean helpersAllowed() { return e().helpersAllowed(); }
    @Override public void allowHelpers(boolean reallyAllow) { e().allowHelpers(reallyAllow); }

    // CoreConfig::{disabledHelperEngines,setDisabledHelperEngines,helperEnginePriority,
    // setHelperEnginePriority,clearHelperEnginePriority,compiledInHelperEngines} (ADR-0163)
    // exist natively but are not yet in the checked-in binding: report "unset" rather than a
    // measured empty set, and throw on write rather than silently storing a value nothing
    // applies.
    @Override public String disabledHelperEngines() { return ""; }
    @Override public void setDisabledHelperEngines(String names) { throw helperSelectionUnsupported(); }
    @Override public String helperEnginePriority() { return ""; }
    @Override public void setHelperEnginePriority(String names) { throw helperSelectionUnsupported(); }
    @Override public void clearHelperEnginePriority() { }
    @Override public String compiledInHelperEngines() { return ""; }

    // sd::config::CoreConfig::{opHelperPriority,setOpHelperPriority,clearOpHelperPriority,
    // dspOpBackendPriority,setDspOpBackendPriority,clearDspOpBackendPriority,compiledInGraphBackends,
    // dspOpLaneRoute,setDspOpLaneRoute,clearDspOpLaneRoute} (ADR-0167) exist natively but are not yet
    // in the checked-in binding -- same stale-binding contract as the ADR-0163 block above
    // (compiledInGraphBackends reports "unset", like compiledInHelperEngines).
    @Override public String opHelperPriority() { return ""; }
    @Override public void setOpHelperPriority(String rules) { throw staleBinding("CoreConfig::setOpHelperPriority"); }
    @Override public void clearOpHelperPriority() { }
    @Override public String dspOpBackendPriority() { return ""; }
    @Override public void setDspOpBackendPriority(String rules) { throw staleBinding("CoreConfig::setDspOpBackendPriority"); }
    @Override public void clearDspOpBackendPriority() { }
    @Override public String compiledInGraphBackends() { return ""; }
    @Override public String dspOpLaneRoute() { return ""; }
    @Override public void setDspOpLaneRoute(String rules) { throw staleBinding("CoreConfig::setDspOpLaneRoute"); }
    @Override public void clearDspOpLaneRoute() { }
    // CoreConfig::{kernelSpecProbeCacheCapacity,setKernelSpecProbeCacheCapacity}: same stale-binding contract; the
    // native default (8192) is what this binding's native side runs with.
    @Override public int kernelSpecProbeCacheCapacity() { return 8192; }
    @Override public void setKernelSpecProbeCacheCapacity(int capacity) {
        throw staleBinding("CoreConfig::setKernelSpecProbeCacheCapacity");
    }

    private static UnsupportedOperationException helperSelectionUnsupported() {
        return new UnsupportedOperationException(
                "Per-helper-engine runtime selection (ADR-0163) is not available on this Hexagon "
                        + "binding until it is regenerated against the current native headers");
    }
    @Override public int tadThreshold() { return e().tadThreshold(); }
    @Override public void setTadThreshold(int threshold) { e().setTadThreshold(threshold); }
    @Override public int elementwiseThreshold() { return e().elementwiseThreshold(); }
    @Override public void setElementwiseThreshold(int threshold) { e().setElementwiseThreshold(threshold); }
    @Override public int maxThreads() { return e().maxThreads(); }
    @Override public void setMaxThreads(int max) { e().setMaxThreads(max); }
    @Override public int maxMasterThreads() { return e().maxMasterThreads(); }
    @Override public void setMaxMasterThreads(int max) { e().setMaxMasterThreads(max); }
    @Override public DataType defaultFloatDataType() { return DataType.fromInt(e().defaultFloatDataType()); }
    @Override public void setDefaultFloatDataType(DataType dataType) { e().setDefaultFloatDataType(dataType.toInt()); }
    @Override public void setMaxPrimaryMemory(long maxBytes) { e().setMaxPrimaryMemory(maxBytes); }
    @Override public void setMaxSpecialMemory(long maxBytes) { e().setMaxSpecialyMemory(maxBytes); }
    @Override public void setMaxDeviceMemory(long maxBytes) { e().setMaxDeviceMemory(maxBytes); }
    @Override public boolean isCPU() { return e().isCPU(); }
    @Override public void setGroupLimit(int group, long numBytes) { e().setGroupLimit(group, numBytes); }
    @Override public void setDeviceLimit(int deviceId, long numBytes) { e().setDeviceLimit(deviceId, numBytes); }
    @Override public long getGroupLimit(int group) { return e().getGroupLimit(group); }
    @Override public long getDeviceLimit(int deviceId) { return e().getDeviceLimit(deviceId); }
    @Override public long getDeviceCounter(int deviceId) { return e().getDeviceCounter(deviceId); }
    @Override public long getGroupCounter(int group) { return e().getGroupCounter(group); }
    @Override public boolean isFuncTracePrintDeallocate() { return e().isFuncTracePrintDeallocate(); }
    @Override public boolean isFuncTracePrintAllocate() { return e().isFuncTracePrintAllocate(); }
    @Override public void setFuncTraceForDeallocate(boolean reallyTrace) { e().setFuncTracePrintDeallocate(reallyTrace); }
    @Override public void setFuncTraceForAllocate(boolean reallyTrace) { e().setFuncTracePrintAllocate(reallyTrace); }
    @Override public boolean isDeletePrimary() { return e().isDeletePrimary(); }
    @Override public boolean isDeleteSpecial() { return e().isDeleteSpecial(); }
    @Override public void setDeletePrimary(boolean reallyDelete) { e().setDeletePrimary(reallyDelete); }
    @Override public void setDeleteSpecial(boolean reallyDelete) { e().setDeleteSpecial(reallyDelete); }

    // ─── Java-side settings (no native counterpart in sd::Environment) ────────

    @Override public boolean isTruncateNDArrayLogStrings() { return truncateNDArrayLongStrings; }
    @Override public void setTruncateLogStrings(boolean truncateLogStrings) { this.truncateNDArrayLongStrings = truncateLogStrings; }
    @Override public int numWorkspaceEventsToKeep() { return numEventsToKeep; }
    @Override public boolean isTrackWorkspaceOpenClose() { return workspaceTrackOpenClose; }
    @Override public void setTrackWorkspaceOpenClose(boolean v) { this.workspaceTrackOpenClose = v; }
    @Override public boolean isFuncTracePrintJavaOnly() { return funcTracePrintJavaOnly; }
    @Override public void setFuncTracePrintJavaOnly(boolean reallyTrace) { this.funcTracePrintJavaOnly = reallyTrace; }
    @Override public boolean isVariableTracingEnabled() { return variableTracingEnabled; }
    @Override public void setVariableTracingEnabled(boolean enabled) { this.variableTracingEnabled = enabled; }

    // ─── CUDA settings: no CUDA runtime in a Hexagon build ────────────────────
    // Getters report absence (-1 / false); setters fail explicitly instead of silently
    // storing a value no native code reads.

    @Override public int cudaDeviceCount() { return -1; }
    @Override public int cudaCurrentDevice() { return -1; }
    @Override public void setCudaCurrentDevice(int device) { throw cudaUnsupported(); }
    @Override public boolean cudaMemoryPinned() { return false; }
    @Override public void setCudaMemoryPinned(boolean pinned) { throw cudaUnsupported(); }
    @Override public boolean cudaUseManagedMemory() { return false; }
    @Override public void setCudaUseManagedMemory(boolean managed) { throw cudaUnsupported(); }
    @Override public int cudaMemoryPoolSize() { return -1; }
    @Override public void setCudaMemoryPoolSize(int sizeInMB) { throw cudaUnsupported(); }
    @Override public boolean cudaForceP2P() { return false; }
    @Override public void setCudaForceP2P(boolean forceP2P) { throw cudaUnsupported(); }
    @Override public boolean cudaAllocatorEnabled() { return false; }
    @Override public void setCudaAllocatorEnabled(boolean enabled) { throw cudaUnsupported(); }
    @Override public int cudaMaxBlocks() { return -1; }
    @Override public void setCudaMaxBlocks(int blocks) { throw cudaUnsupported(); }
    @Override public int cudaMaxThreadsPerBlock() { return -1; }
    @Override public void setCudaMaxThreadsPerBlock(int threads) { throw cudaUnsupported(); }
    @Override public boolean cudaAsyncExecution() { return false; }
    @Override public void setCudaAsyncExecution(boolean async) { throw cudaUnsupported(); }
    @Override public int cudaStreamLimit() { return -1; }
    @Override public void setCudaStreamLimit(int limit) { throw cudaUnsupported(); }
    @Override public boolean cudaUseDeviceHost() { return false; }
    @Override public void setCudaUseDeviceHost(boolean useDeviceHost) { throw cudaUnsupported(); }
    @Override public int cudaEventLimit() { return -1; }
    @Override public void setCudaEventLimit(int limit) { throw cudaUnsupported(); }
    @Override public int cudaCachingAllocatorLimit() { return -1; }
    @Override public void setCudaCachingAllocatorLimit(int limitInMB) { throw cudaUnsupported(); }
    @Override public long cudaPinnedHostLimit() { return -1; }
    @Override public void setCudaPinnedHostLimit(long limitInMB) { throw cudaUnsupported(); }
    @Override public boolean cudaUseUnifiedMemory() { return false; }
    @Override public void setCudaUseUnifiedMemory(boolean unified) { throw cudaUnsupported(); }
    @Override public int cudaPrefetchSize() { return -1; }
    @Override public void setCudaPrefetchSize(int sizeInMB) { throw cudaUnsupported(); }
    @Override public boolean cudaGraphOptimization() { return false; }
    @Override public void setCudaGraphOptimization(boolean enabled) { throw cudaUnsupported(); }
    @Override public boolean cudaTensorCoreEnabled() { return false; }
    @Override public void setCudaTensorCoreEnabled(boolean enabled) { throw cudaUnsupported(); }
    @Override public int cudaBlockingSync() { return -1; }
    @Override public void setCudaBlockingSync(int mode) { throw cudaUnsupported(); }
    @Override public int cudaDeviceSchedule() { return -1; }
    @Override public void setCudaDeviceSchedule(int schedule) { throw cudaUnsupported(); }
    @Override public long cudaStackSize() { return -1; }
    @Override public void setCudaStackSize(long size) { throw cudaUnsupported(); }
    @Override public long cudaMallocHeapSize() { return -1; }
    @Override public void setCudaMallocHeapSize(long size) { throw cudaUnsupported(); }
    @Override public long cudaPrintfFifoSize() { return -1; }
    @Override public void setCudaPrintfFifoSize(long size) { throw cudaUnsupported(); }
    @Override public long cudaDevRuntimeSyncDepth() { return -1; }
    @Override public void setCudaDevRuntimeSyncDepth(long depth) { throw cudaUnsupported(); }
    @Override public long cudaDevRuntimePendingLaunchCount() { return -1; }
    @Override public void setCudaDevRuntimePendingLaunchCount(long count) { throw cudaUnsupported(); }
    @Override public long cudaMaxL2FetchGranularity() { return -1; }
    @Override public void setCudaMaxL2FetchGranularity(long size) { throw cudaUnsupported(); }
    @Override public long cudaPersistingL2CacheSize() { return -1; }
    @Override public void setCudaPersistingL2CacheSize(long size) { throw cudaUnsupported(); }
    @Override public int setCudaDeviceLimit(int limitType, long value) { throw cudaUnsupported(); }
    @Override public long cudaGetLimit(int limitType) { return -1L; }
    @Override public void cudaSetLimit(int limitType, long value) { throw cudaUnsupported(); }

    // ─── Lifecycle tracking (sd::config::LifecycleConfig) ─────────────────────

    @Override public boolean isLifecycleTracking() { return e().isLifecycleTracking(); }
    @Override public void setLifecycleTracking(boolean enabled) { e().setLifecycleTracking(enabled); }
    @Override public boolean isTrackViews() { return e().isTrackViews(); }
    @Override public void setTrackViews(boolean track) { e().setTrackViews(track); }
    @Override public boolean isTrackDeletions() { return e().isTrackDeletions(); }
    @Override public void setTrackDeletions(boolean track) { e().setTrackDeletions(track); }
    @Override public int getStackDepth() { return e().getStackDepth(); }
    @Override public void setStackDepth(int depth) { e().setStackDepth(depth); }
    @Override public int getReportInterval() { return e().getReportInterval(); }
    @Override public void setReportInterval(int seconds) { e().setReportInterval(seconds); }
    @Override public long getMaxDeletionHistory() { return e().getMaxDeletionHistory(); }
    @Override public void setMaxDeletionHistory(long max) { e().setMaxDeletionHistory(max); }
    @Override public boolean isSnapshotFiles() { return e().isSnapshotFiles(); }
    @Override public void setSnapshotFiles(boolean enabled) { e().setSnapshotFiles(enabled); }
    @Override public boolean isTrackOperations() { return e().isTrackOperations(); }
    @Override public void setTrackOperations(boolean enabled) { e().setTrackOperations(enabled); }
    @Override public boolean isNDArrayTracking() { return e().isNDArrayTracking(); }
    @Override public void setNDArrayTracking(boolean enabled) { e().setNDArrayTracking(enabled); }
    @Override public boolean isDataBufferTracking() { return e().isDataBufferTracking(); }
    @Override public void setDataBufferTracking(boolean enabled) { e().setDataBufferTracking(enabled); }
    @Override public boolean isTADCacheTracking() { return e().isTADCacheTracking(); }
    @Override public void setTADCacheTracking(boolean enabled) { e().setTADCacheTracking(enabled); }
    @Override public boolean isShapeCacheTracking() { return e().isShapeCacheTracking(); }
    @Override public void setShapeCacheTracking(boolean enabled) { e().setShapeCacheTracking(enabled); }
    @Override public boolean isOpContextTracking() { return e().isOpContextTracking(); }
    @Override public void setOpContextTracking(boolean enabled) { e().setOpContextTracking(enabled); }

    // ─── Triton settings (sd::config::TritonConfig — backend-neutral) ─────────

    @Override public int tritonBuildThreads() { return e().tritonBuildThreads(); }
    @Override public void setTritonBuildThreads(int v) { e().setTritonBuildThreads(v); }
    @Override public boolean tritonCacheEnabled() { return e().tritonCacheEnabled(); }
    @Override public void setTritonCacheEnabled(boolean v) { e().setTritonCacheEnabled(v); }
    @Override public boolean tritonCooperativeLaunch() { return e().tritonCooperativeLaunch(); }
    @Override public void setTritonCooperativeLaunch(boolean v) { e().setTritonCooperativeLaunch(v); }
    @Override public int tritonCoopTargetBlocks() { return e().tritonCoopTargetBlocks(); }
    @Override public void setTritonCoopTargetBlocks(int v) { e().setTritonCoopTargetBlocks(v); }
    @Override public int tritonMaxSubsegmentOps() { return e().tritonMaxSubsegmentOps(); }
    @Override public void setTritonMaxSubsegmentOps(int v) { e().setTritonMaxSubsegmentOps(v); }
    @Override public int tritonMaxSubsegmentSections() { return e().tritonMaxSubsegmentSections(); }
    @Override public void setTritonMaxSubsegmentSections(int v) { e().setTritonMaxSubsegmentSections(v); }
    @Override public boolean tritonVerbose() { return e().tritonVerbose(); }
    @Override public void setTritonVerbose(boolean v) { e().setTritonVerbose(v); }
    @Override public boolean tritonDumpSections() { return e().tritonDumpSections(); }
    @Override public void setTritonDumpSections(boolean v) { e().setTritonDumpSections(v); }
    @Override public boolean tritonDumpArgs() { return e().tritonDumpArgs(); }
    @Override public void setTritonDumpArgs(boolean v) { e().setTritonDumpArgs(v); }
    @Override public boolean tritonLogAllPatterns() { return e().tritonLogAllPatterns(); }
    @Override public void setTritonLogAllPatterns(boolean v) { e().setTritonLogAllPatterns(v); }
    @Override public boolean tritonAlwaysCompile() { return e().tritonAlwaysCompile(); }
    @Override public void setTritonAlwaysCompile(boolean v) { e().setTritonAlwaysCompile(v); }
    @Override public boolean tritonKernelDump() { return e().tritonKernelDump(); }
    @Override public void setTritonKernelDump(boolean v) { e().setTritonKernelDump(v); }
    @Override public boolean tritonKernelOverride() { return e().tritonKernelOverride(); }
    @Override public void setTritonKernelOverride(boolean v) { e().setTritonKernelOverride(v); }
    @Override public int tritonNumWarps() { return e().tritonNumWarps(); }
    @Override public void setTritonNumWarps(int v) { e().setTritonNumWarps(v); }
    @Override public int tritonNumStages() { return e().tritonNumStages(); }
    @Override public void setTritonNumStages(int v) { e().setTritonNumStages(v); }
    @Override public int tritonNumCTAs() { return e().tritonNumCTAs(); }
    @Override public void setTritonNumCTAs(int v) { e().setTritonNumCTAs(v); }
    @Override public int tritonMaxNreg() { return e().tritonMaxNreg(); }
    @Override public void setTritonMaxNreg(int v) { e().setTritonMaxNreg(v); }
    @Override public int tritonAttentionBlockN() { return e().tritonAttentionBlockN(); }
    @Override public void setTritonAttentionBlockN(int v) { e().setTritonAttentionBlockN(v); }
    @Override public boolean tritonEnableFpFusion() { return e().tritonEnableFpFusion(); }
    @Override public void setTritonEnableFpFusion(boolean v) { e().setTritonEnableFpFusion(v); }
    @Override public boolean tritonDisableLineInfo() { return e().tritonDisableLineInfo(); }
    @Override public void setTritonDisableLineInfo(boolean v) { e().setTritonDisableLineInfo(v); }
    @Override public String tritonCacheDir() { return str(e().tritonCacheDir()); }
    @Override public void setTritonCacheDir(String v) { e().setTritonCacheDir(nonNull(v)); }
    @Override public String tritonDumpDir() { return str(e().tritonDumpDir()); }
    @Override public void setTritonDumpDir(String v) { e().setTritonDumpDir(nonNull(v)); }
    @Override public String tritonOverrideDir() { return str(e().tritonOverrideDir()); }
    @Override public void setTritonOverrideDir(String v) { e().setTritonOverrideDir(nonNull(v)); }
    @Override public String tritonOverrideArch() { return str(e().tritonOverrideArch()); }
    @Override public void setTritonOverrideArch(String v) { e().setTritonOverrideArch(nonNull(v)); }
    @Override public boolean tritonAllowFallbackCapture() { return e().tritonAllowFallbackCapture(); }
    @Override public void setTritonAllowFallbackCapture(boolean v) { e().setTritonAllowFallbackCapture(v); }
    @Override public boolean tritonGraphCapture() { return e().tritonGraphCapture(); }
    @Override public void setTritonGraphCapture(boolean v) { e().setTritonGraphCapture(v); }
    @Override public boolean tritonDumpGraphDot() { return e().tritonDumpGraphDot(); }
    @Override public void setTritonDumpGraphDot(boolean v) { e().setTritonDumpGraphDot(v); }
    @Override public boolean tritonMergedCaptureThroughViews() { return e().tritonMergedCaptureThroughViews(); }
    @Override public void setTritonMergedCaptureThroughViews(boolean v) { e().setTritonMergedCaptureThroughViews(v); }
    @Override public boolean tritonSkipKernels() { return e().tritonSkipKernels(); }
    @Override public void setTritonSkipKernels(boolean v) { e().setTritonSkipKernels(v); }
    @Override public boolean tritonVerifyKernels() { return e().tritonVerifyKernels(); }
    @Override public void setTritonVerifyKernels(boolean v) { e().setTritonVerifyKernels(v); }
    @Override public boolean tritonVerifyKeepNative() { return e().tritonVerifyKeepNative(); }
    @Override public void setTritonVerifyKeepNative(boolean v) { e().setTritonVerifyKeepNative(v); }
    @Override public int tritonMaxSubKernelIndex() { return e().tritonMaxSubKernelIndex(); }
    @Override public void setTritonMaxSubKernelIndex(int v) { e().setTritonMaxSubKernelIndex(v); }
    @Override public boolean tritonVerifyFullSnapshot() { return e().tritonVerifyFullSnapshot(); }
    @Override public void setTritonVerifyFullSnapshot(boolean v) { e().setTritonVerifyFullSnapshot(v); }
    @Override public boolean tritonForceRecapture() { return e().tritonForceRecapture(); }
    @Override public void setTritonForceRecapture(boolean v) { e().setTritonForceRecapture(v); }
    @Override public int tritonCaptureMinExec() { return e().tritonCaptureMinExec(); }
    @Override public void setTritonCaptureMinExec(int v) { e().setTritonCaptureMinExec(v); }
    @Override public boolean tritonCompileAll() { return e().tritonCompileAll(); }
    @Override public void setTritonCompileAll(boolean v) { e().setTritonCompileAll(v); }
    @Override public String tritonIncludeTypes() { return str(e().tritonIncludeTypes()); }
    @Override public void setTritonIncludeTypes(String v) { e().setTritonIncludeTypes(nonNull(v)); }
    @Override public boolean tritonFusionScoring() { return e().tritonFusionScoring(); }
    @Override public void setTritonFusionScoring(boolean v) { e().setTritonFusionScoring(v); }
    @Override public float tritonFusionMinScore() { return e().tritonFusionMinScore(); }
    @Override public void setTritonFusionMinScore(float v) { e().setTritonFusionMinScore(v); }
    @Override public boolean tritonFuseIdentityShapes() { return e().tritonFuseIdentityShapes(); }
    @Override public void setTritonFuseIdentityShapes(boolean v) { e().setTritonFuseIdentityShapes(v); }
    @Override public boolean tritonFuseCastChains() { return e().tritonFuseCastChains(); }
    @Override public void setTritonFuseCastChains(boolean v) { e().setTritonFuseCastChains(v); }
    @Override public boolean tritonSpecializePermuteSeq1() { return e().tritonSpecializePermuteSeq1(); }
    @Override public void setTritonSpecializePermuteSeq1(boolean v) { e().setTritonSpecializePermuteSeq1(v); }
    @Override public boolean tritonFusedMatmul() { return e().tritonFusedMatmul(); }
    @Override public void setTritonFusedMatmul(boolean v) { e().setTritonFusedMatmul(v); }
    @Override public boolean tritonFuseAttentionNeighborhoods() { return e().tritonFuseAttentionNeighborhoods(); }
    @Override public void setTritonFuseAttentionNeighborhoods(boolean v) { e().setTritonFuseAttentionNeighborhoods(v); }
    @Override public boolean tritonSectionFusion() { return e().tritonSectionFusion(); }
    @Override public void setTritonSectionFusion(boolean v) { e().setTritonSectionFusion(v); }
    @Override public boolean tritonConsolidatedArgTable() { return e().tritonConsolidatedArgTable(); }
    @Override public void setTritonConsolidatedArgTable(boolean v) { e().setTritonConsolidatedArgTable(v); }
    @Override public boolean tritonArgDirtyTracking() { return e().tritonArgDirtyTracking(); }
    @Override public void setTritonArgDirtyTracking(boolean v) { e().setTritonArgDirtyTracking(v); }
    @Override public boolean tritonInvalidateOnPlanFree() { return e().tritonInvalidateOnPlanFree(); }
    @Override public void setTritonInvalidateOnPlanFree(boolean v) { e().setTritonInvalidateOnPlanFree(v); }
    // Residency budget/warn knobs live on sd::config::TritonConfig (backend-neutral) and are
    // present in the checked-in binding.
    @Override public long tritonModuleResidencyBudgetBytes() { return e().triton().moduleResidencyBudgetBytes(); }
    @Override public void setTritonModuleResidencyBudgetBytes(long bytes) { e().triton().setModuleResidencyBudgetBytes(bytes); }
    @Override public long tritonModuleResidencyWarnBytes() { return e().triton().moduleResidencyWarnBytes(); }
    @Override public void setTritonModuleResidencyWarnBytes(long bytes) { e().triton().setModuleResidencyWarnBytes(bytes); }
    @Override public long tritonModuleResidencyWarnFireCount() { return e().triton().moduleResidencyWarnFireCount(); }
    @Override public void clearTritonModuleResidencyWarnFireCount() { e().triton().clearModuleResidencyWarnFireCount(); }
    @Override public boolean tritonBatchPreloadModules() { return e().triton().batchPreloadModules(); }
    @Override public void setTritonBatchPreloadModules(boolean v) { e().triton().setBatchPreloadModules(v); }
    // The eviction / compile / disk-load / shared-hit counters exist on the native
    // TritonConfig but not in the checked-in binding: report unknown (-1), not a measured 0.
    @Override public long moduleResidencyEvictionCount() { return -1L; }
    @Override public long moduleResidencyEvictedBytes() { return -1L; }
    @Override public long moduleResidencyReloadCount() { return -1L; }
    @Override public long moduleResidencyPinnedOverBudgetCount() { return -1L; }
    @Override public long moduleResidencyCompileCount() { return -1L; }
    @Override public long moduleResidencyDiskLoadCount() { return -1L; }
    @Override public long moduleResidencySharedHitCount() { return -1L; }
    @Override public void clearModuleResidencyEvictionCounters() {
        throw staleBinding("TritonConfig::clearModuleEvictionCounters");
    }

    // ─── DSP settings (sd::config::DspConfig) ─────────────────────────────────

    @Override public boolean dspBatchZero() { return e().dspBatchZero(); }
    @Override public void setDspBatchZero(boolean v) { e().setDspBatchZero(v); }
    @Override public boolean dspBatchZeroVerbose() { return e().dspBatchZeroVerbose(); }
    @Override public void setDspBatchZeroVerbose(boolean v) { e().setDspBatchZeroVerbose(v); }
    @Override public boolean dspBatchZeroGapOnly() { return e().dspBatchZeroGapOnly(); }
    @Override public void setDspBatchZeroGapOnly(boolean v) { e().setDspBatchZeroGapOnly(v); }
    @Override public boolean dspBatchZeroKernel() { return e().dspBatchZeroKernel(); }
    @Override public void setDspBatchZeroKernel(boolean v) { e().setDspBatchZeroKernel(v); }
    @Override public boolean dspBatchedGemm() { return e().dspBatchedGemm(); }
    @Override public void setDspBatchedGemm(boolean v) { e().setDspBatchedGemm(v); }
    @Override public boolean dspCastElimination() { return e().dspCastElimination(); }
    @Override public void setDspCastElimination(boolean v) { e().setDspCastElimination(v); }
    @Override public boolean dspFrozenConstantFolding() { return e().dspFrozenConstantFolding(); }
    @Override public void setDspFrozenConstantFolding(boolean v) { e().setDspFrozenConstantFolding(v); }
    @Override public boolean dspMatmulSegmentation() { return e().dspMatmulSegmentation(); }
    @Override public void setDspMatmulSegmentation(boolean v) { e().setDspMatmulSegmentation(v); }
    @Override public boolean dspFp16Compute() { return e().dspFp16Compute(); }
    @Override public void setDspFp16Compute(boolean v) { e().setDspFp16Compute(v); }
    // cuBLAS-only knobs: no cuBLAS handle policy or CUDA graph capture exists in a Hexagon
    // build, so nothing native reads them (see isCublasTf32Supported /
    // isCublasCaptureWorkspaceSupported). Report absence; reject writes.
    @Override public boolean cublasTf32Enabled() { return false; }
    @Override public void setCublasTf32Enabled(boolean v) { throw cudaUnsupported(); }
    @Override public boolean cublasCaptureWorkspace() { return false; }
    @Override public void setCublasCaptureWorkspace(boolean v) { throw cudaUnsupported(); }
    @Override public int dspCublasWorkspaceMb() { return -1; }
    @Override public void setDspCublasWorkspaceMb(int mb) { throw cudaUnsupported(); }
    @Override public boolean tritonTf32Enabled() { return e().tritonTf32Enabled(); }
    @Override public void setTritonTf32Enabled(boolean v) { e().setTritonTf32Enabled(v); }
    @Override public boolean dspCastSinkMatmul() { return e().dspCastSinkMatmul(); }
    @Override public void setDspCastSinkMatmul(boolean v) { e().setDspCastSinkMatmul(v); }
    @Override public boolean dspFreezeMergeSegments() { return e().dspFreezeMergeSegments(); }
    @Override public void setDspFreezeMergeSegments(boolean v) { e().setDspFreezeMergeSegments(v); }
    @Override public boolean dspFreezeRecompile() { return e().dspFreezeRecompile(); }
    @Override public void setDspFreezeRecompile(boolean v) { e().setDspFreezeRecompile(v); }
    // DspConfig::mtpMultiRowCommit exists natively but not in the checked-in binding.
    @Override public boolean mtpMultiRowCommit() { return false; }
    @Override public void setMtpMultiRowCommit(boolean v) { throw staleBinding("DspConfig::setMtpMultiRowCommit"); }
    @Override public int dspGraphMetadataSafetyMb() { return e().dspGraphMetadataSafetyMb(); }
    @Override public void setDspGraphMetadataSafetyMb(int mb) { e().setDspGraphMetadataSafetyMb(mb); }
    @Override public boolean dspGapCaptureBlockExternalWorkspace() { return e().dspGapCaptureBlockExternalWorkspace(); }
    @Override public void setDspGapCaptureBlockExternalWorkspace(boolean v) { e().setDspGapCaptureBlockExternalWorkspace(v); }
    @Override public boolean dspSymbolicShapes() { return e().dspSymbolicShapes(); }
    @Override public void setDspSymbolicShapes(boolean v) { e().setDspSymbolicShapes(v); }
    @Override public boolean dspCapturePoolEnabled() { return e().dspCapturePoolEnabled(); }
    @Override public void setDspCapturePoolEnabled(boolean v) { e().setDspCapturePoolEnabled(v); }
    @Override public long dspCapturePoolMaxBytes() { return e().dspCapturePoolMaxBytes(); }
    @Override public void setDspCapturePoolMaxBytes(long bytes) { e().setDspCapturePoolMaxBytes(bytes); }
    @Override public long dspKernelArtifactCacheMaxBytes() { return e().dspKernelArtifactCacheMaxBytes(); }
    @Override public void setDspKernelArtifactCacheMaxBytes(long bytes) { e().setDspKernelArtifactCacheMaxBytes(bytes); }
    @Override public int dspCaptureOomMaxRetries() { return e().dspCaptureOomMaxRetries(); }
    @Override public void setDspCaptureOomMaxRetries(int retries) { e().setDspCaptureOomMaxRetries(retries); }
    @Override public int dspCaptureOomRetryInterval() { return e().dspCaptureOomRetryInterval(); }
    @Override public void setDspCaptureOomRetryInterval(int interval) { e().setDspCaptureOomRetryInterval(interval); }
    @Override public boolean dspProactiveEvictBeforeCapture() { return e().dspProactiveEvictBeforeCapture(); }
    @Override public void setDspProactiveEvictBeforeCapture(boolean v) { e().setDspProactiveEvictBeforeCapture(v); }
    @Override public boolean dspLruEviction() { return e().dspLruEviction(); }
    @Override public void setDspLruEviction(boolean v) { e().setDspLruEviction(v); }
    @Override public int dspCaptureHostWorkspaceMb() { return e().dsp().captureHostWorkspaceMb(); }
    @Override public void setDspCaptureHostWorkspaceMb(int mb) { e().dsp().setCaptureHostWorkspaceMb(mb); }
    @Override public int dspCaptureWorkspaceMb() { return e().dsp().captureWorkspaceMb(); }
    @Override public void setDspCaptureWorkspaceMb(int mb) { e().dsp().setCaptureWorkspaceMb(mb); }
    @Override public String dspReplayCacheDir() { return str(e().dsp().replayCacheDir()); }
    @Override public void setDspReplayCacheDir(String dir) { e().dsp().setReplayCacheDir(nonNull(dir)); }
    @Override public boolean dspReplayCacheEnabled() { return e().dsp().replayCacheEnabled(); }
    @Override public void setDspReplayCacheEnabled(boolean v) { e().dsp().setReplayCacheEnabled(v); }
    @Override public int dspTraceSlot() { return e().dsp().traceSlot(); }
    @Override public void setDspTraceSlot(int slot) { e().dsp().setTraceSlot(slot); }

    // ─── NDArray print options (sd::config::PrintConfig) ──────────────────────

    @Override public int printEdgeItems() { return e().printEdgeItems(); }
    @Override public void setPrintEdgeItems(int v) { e().setPrintEdgeItems(v); }
    @Override public int printThreshold() { return e().printThreshold(); }
    @Override public void setPrintThreshold(int v) { e().setPrintThreshold(v); }
    @Override public int printLineWidth() { return e().printLineWidth(); }
    @Override public void setPrintLineWidth(int v) { e().setPrintLineWidth(v); }
    @Override public int printPrecision() { return e().printPrecision(); }
    @Override public void setPrintPrecision(int v) { e().setPrintPrecision(v); }

    // ─── Device-profile override (sd::config::DeviceProfileConfig, ADR 0189) ──────────────

    @Override public String deviceProfileOverride() { return str(e().deviceProfile().overrideSpec()); }
    @Override public String setDeviceProfileOverride(String spec) { return e().deviceProfile().setOverrideSpec(nonNull(spec)); }

    private static String str(BytePointer p) {
        return p == null ? "" : p.getString();
    }

    private static String nonNull(String v) {
        return v == null ? "" : v;
    }
}
