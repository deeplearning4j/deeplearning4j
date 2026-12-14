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
package org.nd4j.linalg.vulkan;

import org.bytedeco.javacpp.BytePointer;
import org.nd4j.common.config.ND4JSystemProperties;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.vulkan.bindings.Nd4jVulkan;
import org.nd4j.linalg.factory.Environment;

public class VulkanEnvironment implements Environment {

    private static final VulkanEnvironment INSTANCE = new VulkanEnvironment(Nd4jVulkan.Environment.getInstance());
    protected boolean funcTracePrintJavaOnly = false;
    protected boolean workspaceTrackOpenClose = false;
    protected int numEventsToKeep = -1;
    private final Nd4jVulkan.Environment e;
    private final Nd4jVulkan.VulkanConfig vulkanConfig;

    protected boolean truncateNDArrayLongStrings = false;

    // Variable origin tracing flag for debugging import issues
    protected boolean variableTracingEnabled = false;

    public static VulkanEnvironment getInstance(){
        return INSTANCE;
    }

    protected VulkanEnvironment(Nd4jVulkan.Environment environment) {
        this.e = environment;
        this.vulkanConfig = Nd4jVulkan.VulkanConfig.getInstance();
        applyVulkanCacheSystemProperties();
        applyHelperSelectionSystemProperties();
    }

    /**
     * Applies {@code nd4j.helpers.disabled} / {@code nd4j.helpers.priority} (ADR-0163) at backend
     * init. Unlike {@link #applyVulkanCacheSystemProperties()}, an unknown or not-compiled-in name
     * throws rather than being swallowed: a typo here must fail backend init loudly, not silently
     * leave every helper engine enabled.
     */
    private void applyHelperSelectionSystemProperties() {
        String disabled = System.getProperty(ND4JSystemProperties.HELPERS_DISABLED);
        if (disabled != null && !disabled.isEmpty()) setDisabledHelperEngines(disabled);
        String priority = System.getProperty(ND4JSystemProperties.HELPERS_PRIORITY);
        if (priority != null && !priority.isEmpty()) setHelperEnginePriority(priority);
        // ADR-0167 per-op routing policy: same unknown-name-throws-at-init contract as above.
        String opPriority = System.getProperty(ND4JSystemProperties.HELPERS_OP_PRIORITY);
        if (opPriority != null && !opPriority.isEmpty()) setOpHelperPriority(opPriority);
        String dspBackendPriority = System.getProperty(ND4JSystemProperties.DSP_OP_BACKEND_PRIORITY);
        if (dspBackendPriority != null && !dspBackendPriority.isEmpty()) setDspOpBackendPriority(dspBackendPriority);
        String dspLaneRoute = System.getProperty(ND4JSystemProperties.DSP_OP_LANE_ROUTE);
        if (dspLaneRoute != null && !dspLaneRoute.isEmpty()) setDspOpLaneRoute(dspLaneRoute);
        String probeCacheCapacity = System.getProperty(ND4JSystemProperties.KERNELSPEC_PROBE_CACHE_CAPACITY);
        if (probeCacheCapacity != null && !probeCacheCapacity.trim().isEmpty())
            setKernelSpecProbeCacheCapacity(Integer.parseInt(probeCacheCapacity.trim()));
    }

    /**
     * Apply {@code nd4j.environment.vulkan*} system properties to the native
     * VulkanConfig singleton (ADR 0115). Runs once at backend init, after the
     * Vulkan-owned singleton has read the ND4J_VULKAN_* env vars — so a set property
     * wins over the matching env var, matching the DSP plan disk cache
     * resolution contract (property → env var → default).
     */
    private void applyVulkanCacheSystemProperties() {
        try {
            String v = System.getProperty(ND4JSystemProperties.ENV_VULKAN_SPIRV_CACHE_ENABLED);
            if (v != null && !v.isEmpty()) setVulkanSpirvCacheEnabled(Boolean.parseBoolean(v));
            v = System.getProperty(ND4JSystemProperties.ENV_VULKAN_SPIRV_CACHE_DIR);
            if (v != null && !v.isEmpty()) setVulkanSpirvCacheDir(v);
            v = System.getProperty(ND4JSystemProperties.ENV_VULKAN_SPIRV_OVERRIDE_DIR);
            if (v != null && !v.isEmpty()) setVulkanSpirvOverrideDir(v);
            v = System.getProperty(ND4JSystemProperties.ENV_VULKAN_ALWAYS_COMPILE);
            if (v != null && !v.isEmpty()) setVulkanAlwaysCompile(Boolean.parseBoolean(v));
            v = System.getProperty(ND4JSystemProperties.ENV_VULKAN_KERNEL_DUMP);
            if (v != null && !v.isEmpty()) setVulkanKernelDump(Boolean.parseBoolean(v));
            v = System.getProperty(ND4JSystemProperties.ENV_VULKAN_PIPELINE_CACHE_ENABLED);
            if (v != null && !v.isEmpty()) setVulkanPipelineCacheEnabled(Boolean.parseBoolean(v));
            v = System.getProperty(ND4JSystemProperties.ENV_VULKAN_PIPELINE_CACHE_DIR);
            if (v != null && !v.isEmpty()) setVulkanPipelineCacheDir(v);
            v = System.getProperty(ND4JSystemProperties.ENV_VULKAN_DISABLE_SHADER_FLOAT64);
            if (v != null && !v.isEmpty()) setVulkanDisableShaderFloat64(Boolean.parseBoolean(v));
            v = System.getProperty(ND4JSystemProperties.ENV_VULKAN_DISABLE_SHADER_INT64);
            if (v != null && !v.isEmpty()) setVulkanDisableShaderInt64(Boolean.parseBoolean(v));
        } catch (Throwable t) {
            // Cache configuration must never break backend init — the native
            // env-var defaults remain in effect.
            System.err.println("VulkanEnvironment: failed to apply vulkan cache system properties: " + t);
        }
    }

    /**
     * The Vulkan preset parses config.h, so the generated binding carries the
     * library's HAVE_MLIR as a compile-time constant (Nd4jVulkan.HAVE_MLIR).
     */
    @Override
    public boolean isMlirEnabled() {
        return Nd4jVulkan.HAVE_MLIR == 1;
    }

    @Override
    public boolean isEnableBlas() {
        return e.isEnableBlas();
    }

    @Override
    public void setEnableBlas(boolean reallyEnable) {
        e.setEnableBlas(reallyEnable);
    }

    @Override
    public boolean isLogNativeNDArrayCreation() {
        return e.isLogNativeNDArrayCreation();
    }

    @Override
    public void setLogNativeNDArrayCreation(boolean logNativeNDArrayCreation) {
        e.setLogNativeNDArrayCreation(logNativeNDArrayCreation);
    }

    @Override
    public boolean isCheckOutputChange() {
        return e.isCheckOutputChange();
    }

    @Override
    public void setCheckOutputChange(boolean reallyCheck) {
        e.setCheckOutputChange(reallyCheck);
    }

    @Override
    public boolean isCheckInputChange() {
        return e.isCheckInputChange();
    }

    @Override
    public void setCheckInputChange(boolean reallyCheck) {
        e.setCheckInputChange(reallyCheck);
    }

    @Override
    public void setLogNDArrayEvents(boolean logNDArrayEvents) {
        e.setLogNDArrayEvents(logNDArrayEvents);
    }

    @Override
    public boolean isLogNDArrayEvents() {
        return e.isLogNDArrayEvents();
    }

    @Override
    public boolean isTruncateNDArrayLogStrings() {
        return truncateNDArrayLongStrings;
    }

    @Override
    public void setTruncateLogStrings(boolean truncateLogStrings) {
        this.truncateNDArrayLongStrings = truncateLogStrings;
    }

    @Override
    public int numWorkspaceEventsToKeep() {
        return numEventsToKeep;
    }

    @Override
    public boolean isTrackWorkspaceOpenClose() {
        return workspaceTrackOpenClose;
    }

    @Override
    public void setTrackWorkspaceOpenClose(boolean trackWorkspaceOpenClose) {
        this.workspaceTrackOpenClose = trackWorkspaceOpenClose;
    }

    @Override
    public boolean isFuncTracePrintJavaOnly() {
        return funcTracePrintJavaOnly;
    }

    @Override
    public void setFuncTracePrintJavaOnly(boolean reallyTrace) {
        this.funcTracePrintJavaOnly = reallyTrace;
    }

    @Override
    public boolean isDeleteShapeInfo() {
        return e.isDeleteShapeInfo();
    }

    @Override
    public void setDeleteShapeInfo(boolean reallyDelete) {
        e.setDeleteShapeInfo(reallyDelete);
    }

    @Override
    public int blasMajorVersion() {
        return 0;
    }

    @Override
    public int blasMinorVersion() {
        return 0;
    }

    @Override
    public int blasPatchVersion() {
        return 0;
    }

    @Override
    public boolean isVerbose() {
        return e.isVerbose();
    }

    @Override
    public void setVerbose(boolean reallyVerbose) {
        e.setVerbose(reallyVerbose);
    }

    @Override
    public boolean isDebug() {
        return e.isDebug();
    }

    @Override
    public boolean isProfiling() {
        return e.isProfiling();
    }

    @Override
    public boolean isDetectingLeaks() {
        return e.isDetectingLeaks();
    }

    @Override
    public boolean isDebugAndVerbose() {
        return e.isDebugAndVerbose();
    }

    @Override
    public void setDebug(boolean reallyDebug) {
        e.setDebug(reallyDebug);
    }

    @Override
    public void setProfiling(boolean reallyProfile) {
        e.setProfiling(reallyProfile);
    }

    @Override
    public void setLeaksDetector(boolean reallyDetect) {
        e.setLeaksDetector(reallyDetect);
    }

    @Override
    public boolean helpersAllowed() {
        return e.helpersAllowed();
    }

    @Override
    public void allowHelpers(boolean reallyAllow) {
        e.allowHelpers(reallyAllow);
    }

    // Per-helper-engine runtime selection (ADR-0163): sd::Environment's CoreConfig forwarders.
    // Native validates every name and throws on one this artifact does not compile in.
    @Override
    public String disabledHelperEngines() {
        BytePointer p = e.disabledHelperEngines();
        return p == null ? "" : p.getString();
    }

    @Override
    public void setDisabledHelperEngines(String names) {
        try {
            e.setDisabledHelperEngines(names == null ? "" : names);
        } catch (RuntimeException ex) {
            VulkanRuntime.getInstance().nativeOps().clearLastError();
            throw ex;
        }
    }

    @Override
    public String helperEnginePriority() {
        BytePointer p = e.helperEnginePriority();
        return p == null ? "" : p.getString();
    }

    @Override
    public void setHelperEnginePriority(String names) {
        try {
            e.setHelperEnginePriority(names == null ? "" : names);
        } catch (RuntimeException ex) {
            VulkanRuntime.getInstance().nativeOps().clearLastError();
            throw ex;
        }
    }

    @Override
    public void clearHelperEnginePriority() {
        e.clearHelperEnginePriority();
    }

    @Override
    public String compiledInHelperEngines() {
        BytePointer p = e.compiledInHelperEngines();
        return p == null ? "" : p.getString();
    }

    // ADR-0167 per-op routing policy: sd::config::CoreConfig's new methods, reached via
    // e.core() per Environment.h's "new config options go on the subsystem classes" rule.
    @Override
    public String opHelperPriority() {
        BytePointer p = e.core().opHelperPriority();
        return p == null ? "" : p.getString();
    }

    @Override
    public void setOpHelperPriority(String rules) {
        try {
            e.core().setOpHelperPriority(rules == null ? "" : rules);
        } catch (RuntimeException ex) {
            VulkanRuntime.getInstance().nativeOps().clearLastError();
            throw ex;
        }
    }

    @Override
    public void clearOpHelperPriority() {
        e.core().clearOpHelperPriority();
    }

    @Override
    public String dspOpBackendPriority() {
        BytePointer p = e.core().dspOpBackendPriority();
        return p == null ? "" : p.getString();
    }

    @Override
    public void setDspOpBackendPriority(String rules) {
        try {
            e.core().setDspOpBackendPriority(rules == null ? "" : rules);
        } catch (RuntimeException ex) {
            VulkanRuntime.getInstance().nativeOps().clearLastError();
            throw ex;
        }
    }

    @Override
    public void clearDspOpBackendPriority() {
        e.core().clearDspOpBackendPriority();
    }

    @Override
    public String compiledInGraphBackends() {
        BytePointer p = e.core().compiledInGraphBackends();
        return p == null ? "" : p.getString();
    }

    @Override
    public String dspOpLaneRoute() {
        BytePointer p = e.core().dspOpLaneRoute();
        return p == null ? "" : p.getString();
    }

    @Override
    public void setDspOpLaneRoute(String rules) {
        try {
            e.core().setDspOpLaneRoute(rules == null ? "" : rules);
        } catch (RuntimeException ex) {
            VulkanRuntime.getInstance().nativeOps().clearLastError();
            throw ex;
        }
    }

    @Override
    public void clearDspOpLaneRoute() {
        e.core().clearDspOpLaneRoute();
    }

    @Override
    public int kernelSpecProbeCacheCapacity() {
        return e.core().kernelSpecProbeCacheCapacity();
    }

    @Override
    public void setKernelSpecProbeCacheCapacity(int capacity) {
        e.core().setKernelSpecProbeCacheCapacity(capacity);
    }

    @Override
    public int tadThreshold() {
        return e.tadThreshold();
    }

    @Override
    public void setTadThreshold(int threshold) {
        e.setTadThreshold(threshold);
    }

    @Override
    public int elementwiseThreshold() {
        return e.elementwiseThreshold();
    }

    @Override
    public void setElementwiseThreshold(int threshold) {
        e.setElementwiseThreshold(threshold);
    }

    @Override
    public int maxThreads() {
        return e.maxThreads();
    }

    @Override
    public void setMaxThreads(int max) {
        e.setMaxThreads(max);
    }

    @Override
    public DataType defaultFloatDataType() {
        return DataType.fromInt(e.defaultFloatDataType());
    }

    @Override
    public void setDefaultFloatDataType(DataType dataType) {
        e.setDefaultFloatDataType(dataType.toInt());
    }

    @Override
    public int maxMasterThreads() {
        return e.maxMasterThreads();
    }

    @Override
    public void setMaxMasterThreads(int max) {
        e.setMaxMasterThreads(max);
    }

    @Override
    public void setMaxPrimaryMemory(long maxBytes) {
        e.setMaxPrimaryMemory(maxBytes);
    }

    @Override
    public void setMaxSpecialMemory(long maxBytes) {
        e.setMaxSpecialyMemory(maxBytes);
    }

    @Override
    public void setMaxDeviceMemory(long maxBytes) {
        e.setMaxDeviceMemory(maxBytes);
    }

    @Override
    public boolean isCPU() {
        return e.isCPU();
    }

    @Override
    public void setGroupLimit(int group, long numBytes) {
        e.setGroupLimit(group, numBytes);
    }

    @Override
    public void setDeviceLimit(int deviceId, long numBytes) {
        e.setDeviceLimit(deviceId, numBytes);
    }

    @Override
    public long getGroupLimit(int group) {
        return e.getGroupLimit(group);
    }

    @Override
    public long getDeviceLimit(int deviceId) {
        return e.getDeviceLimit(deviceId);
    }

    @Override
    public long getDeviceCounter(int deviceId) {
        return e.getDeviceCounter(deviceId);
    }

    @Override
    public long getGroupCounter(int group) {
        return e.getGroupCounter(group);
    }

    @Override
    public boolean isFuncTracePrintDeallocate() {
        return e.isFuncTracePrintDeallocate();
    }

    @Override
    public boolean isFuncTracePrintAllocate() {
        return e.isFuncTracePrintAllocate();
    }

    @Override
    public void setFuncTraceForDeallocate(boolean reallyTrace) {
        e.setFuncTracePrintDeallocate(reallyTrace);
    }

    @Override
    public void setFuncTraceForAllocate(boolean reallyTrace) {
        e.setFuncTracePrintAllocate(reallyTrace);
    }

    @Override
    public boolean isDeletePrimary() {
        return e.isDeletePrimary();
    }

    @Override
    public boolean isDeleteSpecial() {
        return e.isDeleteSpecial();
    }

    @Override
    public void setDeletePrimary(boolean reallyDelete) {
        e.setDeletePrimary(reallyDelete);
    }

    @Override
    public void setDeleteSpecial(boolean reallyDelete) {
        e.setDeleteSpecial(reallyDelete);
    }

    @Override
    public boolean isVariableTracingEnabled() {
        return variableTracingEnabled;
    }

    @Override
    public void setVariableTracingEnabled(boolean enabled) {
        this.variableTracingEnabled = enabled;
    }

    private static UnsupportedOperationException cudaUnsupported() {
        return new UnsupportedOperationException("CUDA configuration is not available on the Vulkan backend");
    }

    // CUDA-specific capability queries report absence; mutations fail explicitly.
    @Override
    public int cudaDeviceCount() {
        return 0;
    }

    @Override
    public int cudaCurrentDevice() {
        return -1;
    }

    @Override
    public void setCudaCurrentDevice(int device) {
        throw cudaUnsupported();
    }

    @Override
    public boolean cudaMemoryPinned() {
        return false;
    }

    @Override
    public void setCudaMemoryPinned(boolean pinned) {
        throw cudaUnsupported();
    }

    @Override
    public boolean cudaUseManagedMemory() {
        return false;
    }

    @Override
    public void setCudaUseManagedMemory(boolean managed) {
        throw cudaUnsupported();
    }

    @Override
    public int cudaMemoryPoolSize() {
        return -1;
    }

    @Override
    public void setCudaMemoryPoolSize(int sizeInMB) {
        throw cudaUnsupported();
    }

    @Override
    public boolean cudaForceP2P() {
        return false;
    }

    @Override
    public void setCudaForceP2P(boolean forceP2P) {
        throw cudaUnsupported();
    }

    @Override
    public boolean cudaAllocatorEnabled() {
        return false;
    }

    @Override
    public void setCudaAllocatorEnabled(boolean enabled) {
        throw cudaUnsupported();
    }

    @Override
    public int cudaMaxBlocks() {
        return -1;
    }

    @Override
    public void setCudaMaxBlocks(int blocks) {
        throw cudaUnsupported();
    }

    @Override
    public int cudaMaxThreadsPerBlock() {
        return -1;
    }

    @Override
    public void setCudaMaxThreadsPerBlock(int threads) {
        throw cudaUnsupported();
    }

    @Override
    public boolean cudaAsyncExecution() {
        return false;
    }

    @Override
    public void setCudaAsyncExecution(boolean async) {
        throw cudaUnsupported();
    }

    @Override
    public int cudaStreamLimit() {
        return -1;
    }

    @Override
    public void setCudaStreamLimit(int limit) {
        throw cudaUnsupported();
    }

    @Override
    public boolean cudaUseDeviceHost() {
        return false;
    }

    @Override
    public void setCudaUseDeviceHost(boolean useDeviceHost) {
        throw cudaUnsupported();
    }

    @Override
    public int cudaEventLimit() {
        return -1;
    }

    @Override
    public void setCudaEventLimit(int limit) {
        throw cudaUnsupported();
    }

    @Override
    public int cudaCachingAllocatorLimit() {
        return -1;
    }

    @Override
    public void setCudaCachingAllocatorLimit(int limitInMB) {
        throw cudaUnsupported();
    }

    @Override
    public long cudaPinnedHostLimit() {
        return -1;
    }

    @Override
    public void setCudaPinnedHostLimit(long limitInMB) {
        throw cudaUnsupported();
    }

    @Override
    public boolean cudaUseUnifiedMemory() {
        return false;
    }

    @Override
    public void setCudaUseUnifiedMemory(boolean unified) {
        throw cudaUnsupported();
    }

    @Override
    public int cudaPrefetchSize() {
        return -1;
    }

    @Override
    public void setCudaPrefetchSize(int sizeInMB) {
        throw cudaUnsupported();
    }

    @Override
    public boolean cudaGraphOptimization() {
        return false;
    }

    @Override
    public void setCudaGraphOptimization(boolean enabled) {
        throw cudaUnsupported();
    }

    @Override
    public boolean cudaTensorCoreEnabled() {
        return false;
    }

    @Override
    public void setCudaTensorCoreEnabled(boolean enabled) {
        throw cudaUnsupported();
    }

    @Override
    public int cudaBlockingSync() {
        return -1;
    }

    @Override
    public void setCudaBlockingSync(int mode) {
        throw cudaUnsupported();
    }

    @Override
    public int cudaDeviceSchedule() {
        return -1;
    }

    @Override
    public void setCudaDeviceSchedule(int schedule) {
        throw cudaUnsupported();
    }

    @Override
    public long cudaStackSize() {
        return -1;
    }

    @Override
    public void setCudaStackSize(long size) {
        throw cudaUnsupported();
    }

    @Override
    public long cudaMallocHeapSize() {
        return -1;
    }

    @Override
    public void setCudaMallocHeapSize(long size) {
        throw cudaUnsupported();
    }

    @Override
    public long cudaPrintfFifoSize() {
        return -1;
    }

    @Override
    public void setCudaPrintfFifoSize(long size) {
        throw cudaUnsupported();
    }

    @Override
    public long cudaDevRuntimeSyncDepth() {
        return -1;
    }

    @Override
    public void setCudaDevRuntimeSyncDepth(long depth) {
        throw cudaUnsupported();
    }

    @Override
    public long cudaDevRuntimePendingLaunchCount() {
        return -1;
    }

    @Override
    public void setCudaDevRuntimePendingLaunchCount(long count) {
        throw cudaUnsupported();
    }

    @Override
    public long cudaMaxL2FetchGranularity() {
        return -1;
    }

    @Override
    public void setCudaMaxL2FetchGranularity(long size) {
        throw cudaUnsupported();
    }

    @Override
    public long cudaPersistingL2CacheSize() {
        return -1;
    }

    @Override
    public void setCudaPersistingL2CacheSize(long size) {
        throw cudaUnsupported();
    }

    @Override
    public int setCudaDeviceLimit(int limitType, long value) {
        throw cudaUnsupported();
    }

    // Lifecycle tracking methods (delegated to native Environment)

    @Override
    public boolean isLifecycleTracking() {
        return e.isLifecycleTracking();
    }

    @Override
    public void setLifecycleTracking(boolean enabled) {
        e.setLifecycleTracking(enabled);
    }

    @Override
    public boolean isTrackViews() {
        return e.isTrackViews();
    }

    @Override
    public void setTrackViews(boolean track) {
        e.setTrackViews(track);
    }

    @Override
    public boolean isTrackDeletions() {
        return e.isTrackDeletions();
    }

    @Override
    public void setTrackDeletions(boolean track) {
        e.setTrackDeletions(track);
    }

    @Override
    public int getStackDepth() {
        return e.getStackDepth();
    }

    @Override
    public void setStackDepth(int depth) {
        e.setStackDepth(depth);
    }

    @Override
    public int getReportInterval() {
        return e.getReportInterval();
    }

    @Override
    public void setReportInterval(int seconds) {
        e.setReportInterval(seconds);
    }

    @Override
    public long getMaxDeletionHistory() {
        return e.getMaxDeletionHistory();
    }

    @Override
    public void setMaxDeletionHistory(long max) {
        e.setMaxDeletionHistory(max);
    }

    @Override
    public boolean isSnapshotFiles() {
        return e.isSnapshotFiles();
    }

    @Override
    public void setSnapshotFiles(boolean enabled) {
        e.setSnapshotFiles(enabled);
    }

    @Override
    public boolean isTrackOperations() {
        return e.isTrackOperations();
    }

    @Override
    public void setTrackOperations(boolean enabled) {
        e.setTrackOperations(enabled);
    }

    @Override
    public boolean isNDArrayTracking() {
        return e.isNDArrayTracking();
    }

    @Override
    public void setNDArrayTracking(boolean enabled) {
        e.setNDArrayTracking(enabled);
    }

    @Override
    public boolean isDataBufferTracking() {
        return e.isDataBufferTracking();
    }

    @Override
    public void setDataBufferTracking(boolean enabled) {
        e.setDataBufferTracking(enabled);
    }

    @Override
    public boolean isTADCacheTracking() {
        return e.isTADCacheTracking();
    }

    @Override
    public void setTADCacheTracking(boolean enabled) {
        e.setTADCacheTracking(enabled);
    }

    @Override
    public boolean isShapeCacheTracking() {
        return e.isShapeCacheTracking();
    }

    @Override
    public void setShapeCacheTracking(boolean enabled) {
        e.setShapeCacheTracking(enabled);
    }

    @Override
    public boolean isOpContextTracking() {
        return e.isOpContextTracking();
    }

    @Override
    public void setOpContextTracking(boolean enabled) {
        e.setOpContextTracking(enabled);
    }

    // Triton settings (delegated to native C++ Environment)
    @Override public int tritonBuildThreads() { return e.tritonBuildThreads(); }
    @Override public void setTritonBuildThreads(int v) { e.setTritonBuildThreads(v); }
    @Override public boolean tritonCacheEnabled() { return e.tritonCacheEnabled(); }
    @Override public void setTritonCacheEnabled(boolean v) { e.setTritonCacheEnabled(v); }
    @Override public boolean tritonCooperativeLaunch() { return e.tritonCooperativeLaunch(); }
    @Override public void setTritonCooperativeLaunch(boolean v) { e.setTritonCooperativeLaunch(v); }
    @Override public int tritonCoopTargetBlocks() { return e.tritonCoopTargetBlocks(); }
    @Override public void setTritonCoopTargetBlocks(int v) { e.setTritonCoopTargetBlocks(v); }
    @Override public int tritonMaxSubsegmentOps() { return e.tritonMaxSubsegmentOps(); }
    @Override public void setTritonMaxSubsegmentOps(int v) { e.setTritonMaxSubsegmentOps(v); }
    @Override public int tritonMaxSubsegmentSections() { return e.tritonMaxSubsegmentSections(); }
    @Override public void setTritonMaxSubsegmentSections(int v) { e.setTritonMaxSubsegmentSections(v); }
    @Override public boolean tritonVerbose() { return e.tritonVerbose(); }
    @Override public void setTritonVerbose(boolean v) { e.setTritonVerbose(v); }
    @Override public boolean tritonDumpSections() { return e.tritonDumpSections(); }
    @Override public void setTritonDumpSections(boolean v) { e.setTritonDumpSections(v); }
    @Override public boolean tritonDumpArgs() { return e.tritonDumpArgs(); }
    @Override public void setTritonDumpArgs(boolean v) { e.setTritonDumpArgs(v); }
    @Override public boolean tritonLogAllPatterns() { return e.tritonLogAllPatterns(); }
    @Override public void setTritonLogAllPatterns(boolean v) { e.setTritonLogAllPatterns(v); }
    @Override public boolean tritonAlwaysCompile() { return e.tritonAlwaysCompile(); }
    @Override public void setTritonAlwaysCompile(boolean v) { e.setTritonAlwaysCompile(v); }
    @Override public boolean tritonKernelDump() { return e.tritonKernelDump(); }
    @Override public void setTritonKernelDump(boolean v) { e.setTritonKernelDump(v); }
    @Override public boolean tritonKernelOverride() { return e.tritonKernelOverride(); }
    @Override public void setTritonKernelOverride(boolean v) { e.setTritonKernelOverride(v); }
    @Override public int tritonNumWarps() { return e.tritonNumWarps(); }
    @Override public void setTritonNumWarps(int v) { e.setTritonNumWarps(v); }
    @Override public int tritonNumStages() { return e.tritonNumStages(); }
    @Override public void setTritonNumStages(int v) { e.setTritonNumStages(v); }
    @Override public int tritonNumCTAs() { return e.tritonNumCTAs(); }
    @Override public void setTritonNumCTAs(int v) { e.setTritonNumCTAs(v); }
    @Override public int tritonMaxNreg() { return e.tritonMaxNreg(); }
    @Override public void setTritonMaxNreg(int v) { e.setTritonMaxNreg(v); }
    @Override public int tritonAttentionBlockN() { return e.tritonAttentionBlockN(); }
    @Override public void setTritonAttentionBlockN(int v) { e.setTritonAttentionBlockN(v); }
    @Override public boolean tritonEnableFpFusion() { return e.tritonEnableFpFusion(); }
    @Override public void setTritonEnableFpFusion(boolean v) { e.setTritonEnableFpFusion(v); }
    @Override public boolean tritonDisableLineInfo() { return e.tritonDisableLineInfo(); }
    @Override public void setTritonDisableLineInfo(boolean v) { e.setTritonDisableLineInfo(v); }
    @Override public String tritonCacheDir() { BytePointer p = e.tritonCacheDir(); return p == null ? "" : p.getString(); }
    @Override public void setTritonCacheDir(String v) { e.setTritonCacheDir(v); }
    @Override public String tritonDumpDir() { BytePointer p = e.tritonDumpDir(); return p == null ? "" : p.getString(); }
    @Override public void setTritonDumpDir(String v) { e.setTritonDumpDir(v); }
    @Override public String tritonOverrideDir() { BytePointer p = e.tritonOverrideDir(); return p == null ? "" : p.getString(); }
    @Override public void setTritonOverrideDir(String v) { e.setTritonOverrideDir(v); }
    @Override public String tritonOverrideArch() { BytePointer p = e.tritonOverrideArch(); return p == null ? "" : p.getString(); }
    @Override public void setTritonOverrideArch(String v) { e.setTritonOverrideArch(v); }
    @Override public boolean tritonAllowFallbackCapture() { return e.tritonAllowFallbackCapture(); }
    @Override public void setTritonAllowFallbackCapture(boolean v) { e.setTritonAllowFallbackCapture(v); }
    @Override public boolean tritonGraphCapture() { return e.tritonGraphCapture(); }
    @Override public void setTritonGraphCapture(boolean v) { e.setTritonGraphCapture(v); }
    @Override public boolean tritonDumpGraphDot() { return e.tritonDumpGraphDot(); }
    @Override public void setTritonDumpGraphDot(boolean v) { e.setTritonDumpGraphDot(v); }
    @Override public boolean tritonMergedCaptureThroughViews() { return e.tritonMergedCaptureThroughViews(); }
    @Override public void setTritonMergedCaptureThroughViews(boolean v) { e.setTritonMergedCaptureThroughViews(v); }
    @Override public boolean tritonSkipKernels() { return e.tritonSkipKernels(); }
    @Override public void setTritonSkipKernels(boolean v) { e.setTritonSkipKernels(v); }
    @Override public boolean tritonVerifyKernels() { return e.tritonVerifyKernels(); }
    @Override public void setTritonVerifyKernels(boolean v) { e.setTritonVerifyKernels(v); }
    @Override public boolean tritonVerifyKeepNative() { return e.tritonVerifyKeepNative(); }
    @Override public void setTritonVerifyKeepNative(boolean v) { e.setTritonVerifyKeepNative(v); }
    @Override public int tritonMaxSubKernelIndex() { return e.tritonMaxSubKernelIndex(); }
    @Override public void setTritonMaxSubKernelIndex(int v) { e.setTritonMaxSubKernelIndex(v); }
    @Override public boolean tritonVerifyFullSnapshot() { return e.tritonVerifyFullSnapshot(); }
    @Override public void setTritonVerifyFullSnapshot(boolean v) { e.setTritonVerifyFullSnapshot(v); }
    @Override public boolean tritonForceRecapture() { return e.tritonForceRecapture(); }
    @Override public void setTritonForceRecapture(boolean v) { e.setTritonForceRecapture(v); }
    @Override public int tritonCaptureMinExec() { return e.tritonCaptureMinExec(); }
    @Override public void setTritonCaptureMinExec(int v) { e.setTritonCaptureMinExec(v); }
    @Override public boolean tritonCompileAll() { return e.tritonCompileAll(); }
    @Override public void setTritonCompileAll(boolean v) { e.setTritonCompileAll(v); }
    @Override public String tritonIncludeTypes() { BytePointer p = e.tritonIncludeTypes(); return p == null ? "" : p.getString(); }
    @Override public void setTritonIncludeTypes(String v) { e.setTritonIncludeTypes(v); }
    @Override public boolean tritonFusionScoring() { return e.tritonFusionScoring(); }
    @Override public void setTritonFusionScoring(boolean v) { e.setTritonFusionScoring(v); }
    @Override public float tritonFusionMinScore() { return e.tritonFusionMinScore(); }
    @Override public void setTritonFusionMinScore(float v) { e.setTritonFusionMinScore(v); }
    @Override public boolean tritonFuseIdentityShapes() { return e.tritonFuseIdentityShapes(); }
    @Override public void setTritonFuseIdentityShapes(boolean v) { e.setTritonFuseIdentityShapes(v); }
    @Override public boolean tritonFuseCastChains() { return e.tritonFuseCastChains(); }
    @Override public void setTritonFuseCastChains(boolean v) { e.setTritonFuseCastChains(v); }
    @Override public boolean tritonSpecializePermuteSeq1() { return e.tritonSpecializePermuteSeq1(); }
    @Override public void setTritonSpecializePermuteSeq1(boolean v) { e.setTritonSpecializePermuteSeq1(v); }
    @Override public boolean tritonFusedMatmul() { return e.tritonFusedMatmul(); }
    @Override public void setTritonFusedMatmul(boolean v) { e.setTritonFusedMatmul(v); }
    @Override public boolean tritonFuseAttentionNeighborhoods() { return e.tritonFuseAttentionNeighborhoods(); }
    @Override public void setTritonFuseAttentionNeighborhoods(boolean v) { e.setTritonFuseAttentionNeighborhoods(v); }
    @Override public boolean tritonSectionFusion() { return e.tritonSectionFusion(); }
    @Override public void setTritonSectionFusion(boolean v) { e.setTritonSectionFusion(v); }
    @Override public boolean tritonConsolidatedArgTable() { return e.tritonConsolidatedArgTable(); }
    @Override public void setTritonConsolidatedArgTable(boolean v) { e.setTritonConsolidatedArgTable(v); }
    @Override public boolean tritonArgDirtyTracking() { return e.tritonArgDirtyTracking(); }
    @Override public void setTritonArgDirtyTracking(boolean v) { e.setTritonArgDirtyTracking(v); }
    @Override public boolean tritonInvalidateOnPlanFree() { return e.tritonInvalidateOnPlanFree(); }
    @Override public void setTritonInvalidateOnPlanFree(boolean v) { e.setTritonInvalidateOnPlanFree(v); }

    // DSP settings
    @Override public boolean dspBatchZero() { return e.dspBatchZero(); }
    @Override public void setDspBatchZero(boolean v) { e.setDspBatchZero(v); }
    @Override public boolean dspBatchZeroVerbose() { return e.dspBatchZeroVerbose(); }
    @Override public void setDspBatchZeroVerbose(boolean v) { e.setDspBatchZeroVerbose(v); }
    @Override public boolean dspBatchZeroGapOnly() { return e.dspBatchZeroGapOnly(); }
    @Override public void setDspBatchZeroGapOnly(boolean v) { e.setDspBatchZeroGapOnly(v); }
    @Override public boolean dspBatchZeroKernel() { return e.dspBatchZeroKernel(); }
    @Override public void setDspBatchZeroKernel(boolean v) { e.setDspBatchZeroKernel(v); }
    @Override public boolean dspBatchedGemm() { return e.dspBatchedGemm(); }
    @Override public void setDspBatchedGemm(boolean v) { e.setDspBatchedGemm(v); }
    @Override public boolean dspCastElimination() { return e.dspCastElimination(); }
    @Override public void setDspCastElimination(boolean v) { e.setDspCastElimination(v); }
    @Override public boolean dspFrozenConstantFolding() { return e.dspFrozenConstantFolding(); }
    @Override public void setDspFrozenConstantFolding(boolean v) { e.setDspFrozenConstantFolding(v); }
    @Override public boolean dspMatmulSegmentation() { return e.dspMatmulSegmentation(); }
    @Override public void setDspMatmulSegmentation(boolean v) { e.setDspMatmulSegmentation(v); }
    @Override public boolean dspFp16Compute() { return e.dspFp16Compute(); }
    @Override public void setDspFp16Compute(boolean v) { e.setDspFp16Compute(v); }
    @Override public boolean cublasTf32Enabled() { return false; }
    @Override public void setCublasTf32Enabled(boolean v) { throw cudaUnsupported(); }
    @Override public boolean tritonTf32Enabled() { return e.tritonTf32Enabled(); }
    @Override public void setTritonTf32Enabled(boolean v) { e.setTritonTf32Enabled(v); }
    // cublasCaptureWorkspace is a misnomer: the field itself is a shared
    // sd::config::DspConfig/sd::Environment knob (Environment.h, no CUDA
    // ifdef guard) compiled into every backend. Only its READS are
    // CUDA-specific (NativeDynamicShapePlan_cublas.cu,
    // NativeDynamicShapePlan_gpubackend.cu gate cuBLAS graph-capture
    // workspace reuse on it) -- nothing on the Vulkan execution path reads
    // it, so setting it is a harmless no-op here, exactly like on CPU
    // (CpuEnvironment delegates to the same real native accessor, and CPU
    // doesn't read this flag either). It must not throw: generic DSP test
    // code (e.g. TestDspViewCaptureCorrectness) calls this unconditionally
    // across all backends.
    @Override public boolean cublasCaptureWorkspace() { return e.cublasCaptureWorkspace(); }
    @Override public void setCublasCaptureWorkspace(boolean v) { e.setCublasCaptureWorkspace(v); }
    @Override public int dspCublasWorkspaceMb() { return 0; }
    @Override public void setDspCublasWorkspaceMb(int mb) { throw cudaUnsupported(); }
    @Override public boolean dspCastSinkMatmul() { return e.dspCastSinkMatmul(); }
    @Override public void setDspCastSinkMatmul(boolean v) { e.setDspCastSinkMatmul(v); }
    @Override public boolean dspFreezeMergeSegments() { return e.dspFreezeMergeSegments(); }
    @Override public void setDspFreezeMergeSegments(boolean v) { e.setDspFreezeMergeSegments(v); }
    @Override public boolean dspFreezeRecompile() { return e.dspFreezeRecompile(); }
    @Override public void setDspFreezeRecompile(boolean v) { e.setDspFreezeRecompile(v); }
    @Override public boolean mtpMultiRowCommit() { return e.dsp().mtpMultiRowCommit(); }
    @Override public void setMtpMultiRowCommit(boolean v) { e.dsp().setMtpMultiRowCommit(v); }
    // Shared sd::config::DspConfig knobs (no CUDA guard natively); delegate to the real
    // native accessors so get/set stay coherent, as for cublasCaptureWorkspace above.
    @Override public int dspGraphMetadataSafetyMb() { return e.dspGraphMetadataSafetyMb(); }
    @Override public void setDspGraphMetadataSafetyMb(int mb) { e.setDspGraphMetadataSafetyMb(mb); }
    @Override public boolean dspGapCaptureBlockExternalWorkspace() { return e.dspGapCaptureBlockExternalWorkspace(); }
    @Override public void setDspGapCaptureBlockExternalWorkspace(boolean v) { e.setDspGapCaptureBlockExternalWorkspace(v); }
    @Override public boolean dspSymbolicShapes() { return e.dspSymbolicShapes(); }
    @Override public void setDspSymbolicShapes(boolean v) { e.setDspSymbolicShapes(v); }
    @Override public boolean dspCapturePoolEnabled() { return e.dspCapturePoolEnabled(); }
    @Override public void setDspCapturePoolEnabled(boolean v) { e.setDspCapturePoolEnabled(v); }
    @Override public long dspCapturePoolMaxBytes() { return e.dspCapturePoolMaxBytes(); }
    @Override public void setDspCapturePoolMaxBytes(long bytes) { e.setDspCapturePoolMaxBytes(bytes); }
    @Override public long dspKernelArtifactCacheMaxBytes() { return e.dspKernelArtifactCacheMaxBytes(); }
    @Override public void setDspKernelArtifactCacheMaxBytes(long bytes) { e.setDspKernelArtifactCacheMaxBytes(bytes); }
    @Override public int dspCaptureOomMaxRetries() { return e.dspCaptureOomMaxRetries(); }
    @Override public void setDspCaptureOomMaxRetries(int retries) { e.setDspCaptureOomMaxRetries(retries); }
    @Override public int dspCaptureOomRetryInterval() { return e.dspCaptureOomRetryInterval(); }
    @Override public void setDspCaptureOomRetryInterval(int interval) { e.setDspCaptureOomRetryInterval(interval); }
    @Override public boolean dspProactiveEvictBeforeCapture() { return e.dspProactiveEvictBeforeCapture(); }
    @Override public void setDspProactiveEvictBeforeCapture(boolean v) { e.setDspProactiveEvictBeforeCapture(v); }
    @Override public boolean dspLruEviction() { return e.dspLruEviction(); }
    @Override public void setDspLruEviction(boolean v) { e.setDspLruEviction(v); }
    @Override public int dspCaptureHostWorkspaceMb() { return e.dsp().captureHostWorkspaceMb(); }
    @Override public void setDspCaptureHostWorkspaceMb(int mb) { e.dsp().setCaptureHostWorkspaceMb(mb); }
    @Override public int dspCaptureWorkspaceMb() { return e.dsp().captureWorkspaceMb(); }
    @Override public void setDspCaptureWorkspaceMb(int mb) { e.dsp().setCaptureWorkspaceMb(mb); }
    @Override public String dspReplayCacheDir() { BytePointer p = e.dsp().replayCacheDir(); return p == null ? "" : p.getString(); }
    @Override public void setDspReplayCacheDir(String dir) { e.dsp().setReplayCacheDir(dir == null ? "" : dir); }
    @Override public boolean dspReplayCacheEnabled() { return e.dsp().replayCacheEnabled(); }
    @Override public void setDspReplayCacheEnabled(boolean v) { e.dsp().setReplayCacheEnabled(v); }
    @Override public int dspTraceSlot() { return e.dsp().traceSlot(); }
    @Override public void setDspTraceSlot(int slot) { e.dsp().setTraceSlot(slot); }

    // NDArray print options (sd::config::PrintConfig)
    @Override public int printEdgeItems() { return e.printEdgeItems(); }
    @Override public void setPrintEdgeItems(int v) { e.setPrintEdgeItems(v); }
    @Override public int printThreshold() { return e.printThreshold(); }
    @Override public void setPrintThreshold(int v) { e.setPrintThreshold(v); }
    @Override public int printLineWidth() { return e.printLineWidth(); }
    @Override public void setPrintLineWidth(int v) { e.setPrintLineWidth(v); }
    @Override public int printPrecision() { return e.printPrecision(); }
    @Override public void setPrintPrecision(int v) { e.setPrintPrecision(v); }

    // Device-profile override (sd::config::DeviceProfileConfig, ADR 0189)
    @Override public String deviceProfileOverride() { BytePointer p = e.deviceProfile().overrideSpec(); return p == null ? "" : p.getString(); }
    @Override public String setDeviceProfileOverride(String spec) { return e.deviceProfile().setOverrideSpec(spec == null ? "" : spec); }

    // Vulkan disk caches (ADR 0115) — delegate to the native VulkanConfig subsystem
    @Override public boolean vulkanSpirvCacheEnabled() { return vulkanConfig.spirvCacheEnabled(); }
    @Override public void setVulkanSpirvCacheEnabled(boolean v) { vulkanConfig.setSpirvCacheEnabled(v); }
    @Override public String vulkanSpirvCacheDir() { BytePointer p = vulkanConfig.spirvCacheDir(); return p == null ? "" : p.getString(); }
    @Override public void setVulkanSpirvCacheDir(String v) { vulkanConfig.setSpirvCacheDir(v); }
    @Override public String vulkanSpirvOverrideDir() { BytePointer p = vulkanConfig.spirvOverrideDir(); return p == null ? "" : p.getString(); }
    @Override public void setVulkanSpirvOverrideDir(String v) { vulkanConfig.setSpirvOverrideDir(v); }
    @Override public boolean vulkanAlwaysCompile() { return vulkanConfig.alwaysCompile(); }
    @Override public void setVulkanAlwaysCompile(boolean v) { vulkanConfig.setAlwaysCompile(v); }
    @Override public boolean vulkanKernelDump() { return vulkanConfig.kernelDump(); }
    @Override public void setVulkanKernelDump(boolean v) { vulkanConfig.setKernelDump(v); }
    @Override public boolean vulkanPipelineCacheEnabled() { return vulkanConfig.pipelineCacheEnabled(); }
    @Override public void setVulkanPipelineCacheEnabled(boolean v) { vulkanConfig.setPipelineCacheEnabled(v); }
    @Override public String vulkanPipelineCacheDir() { BytePointer p = vulkanConfig.pipelineCacheDir(); return p == null ? "" : p.getString(); }
    @Override public void setVulkanPipelineCacheDir(String v) { vulkanConfig.setPipelineCacheDir(v); }
    @Override public boolean vulkanDisableShaderFloat64() { return vulkanConfig.disableShaderFloat64(); }
    @Override public void setVulkanDisableShaderFloat64(boolean v) { vulkanConfig.setDisableShaderFloat64(v); }
    @Override public boolean vulkanDisableShaderInt64() { return vulkanConfig.disableShaderInt64(); }
    @Override public void setVulkanDisableShaderInt64(boolean v) { vulkanConfig.setDisableShaderInt64(v); }
    @Override public long vulkanSpirvDiskHits() { return vulkanConfig.spirvDiskHits(); }
    @Override public long vulkanSpirvDiskMisses() { return vulkanConfig.spirvDiskMisses(); }
    @Override public long vulkanSpirvDiskStores() { return vulkanConfig.spirvDiskStores(); }
    @Override public long vulkanPipelineBlobLoads() { return vulkanConfig.pipelineBlobLoads(); }
    @Override public long vulkanPipelineBlobSaves() { return vulkanConfig.pipelineBlobSaves(); }
    @Override public void clearVulkanCacheCounters() { vulkanConfig.clearCacheCounters(); }

    // Module residency knobs are backend-neutral natively (ModuleResidencyWarnLatch):
    // the warn threshold and fire counter cover the SPIR-V pipelines that
    // VulkanPipelineCache keeps resident per device, exactly as CudaEnvironment
    // exposes them for Triton CUmodules.
    @Override public long tritonModuleResidencyBudgetBytes() { return e.triton().moduleResidencyBudgetBytes(); }
    @Override public void setTritonModuleResidencyBudgetBytes(long bytes) { e.triton().setModuleResidencyBudgetBytes(bytes); }
    @Override public long tritonModuleResidencyWarnBytes() { return e.triton().moduleResidencyWarnBytes(); }
    @Override public void setTritonModuleResidencyWarnBytes(long bytes) { e.triton().setModuleResidencyWarnBytes(bytes); }
    @Override public long tritonModuleResidencyWarnFireCount() { return e.triton().moduleResidencyWarnFireCount(); }
    @Override public void clearTritonModuleResidencyWarnFireCount() { e.triton().clearModuleResidencyWarnFireCount(); }
    // The budget above is enforced per device by VulkanPipelineCache's LRU, which
    // shares these counters with the Triton CUmodule LRU.
    @Override public long moduleResidencyEvictionCount() { return e.triton().moduleEvictionCount(); }
    @Override public long moduleResidencyEvictedBytes() { return e.triton().moduleEvictedBytes(); }
    @Override public long moduleResidencyReloadCount() { return e.triton().moduleReloadCount(); }
    @Override public long moduleResidencyPinnedOverBudgetCount() { return e.triton().modulePinnedOverBudgetCount(); }
    // Module sources, recorded by VulkanPipelineCache::acquire into the same native
    // counters the Triton module cache uses: compiles = MLIR->SPIR-V lowerings,
    // disk loads = SPIR-V read from a bundle artifact or the Tier-1 disk cache,
    // shared hits = resident pipelines reused by content key on the same device.
    @Override public long moduleResidencyCompileCount() { return e.triton().moduleCompileCount(); }
    @Override public long moduleResidencyDiskLoadCount() { return e.triton().moduleDiskLoadCount(); }
    @Override public long moduleResidencySharedHitCount() { return e.triton().moduleSharedHitCount(); }
    @Override public void clearModuleResidencyEvictionCounters() { e.triton().clearModuleEvictionCounters(); }
    @Override public boolean tritonBatchPreloadModules() { return e.triton().batchPreloadModules(); }
    @Override public void setTritonBatchPreloadModules(boolean v) { e.triton().setBatchPreloadModules(v); }
}
