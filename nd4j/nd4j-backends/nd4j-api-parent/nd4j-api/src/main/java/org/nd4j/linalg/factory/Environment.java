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
package org.nd4j.linalg.factory;

import org.nd4j.common.config.ND4JSystemProperties;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.memory.WorkspaceUseMetaData;
import org.nd4j.linalg.factory.config.CoreEnvironmentConfig;
import org.nd4j.linalg.factory.config.CudaEnvironmentConfig;
import org.nd4j.linalg.factory.config.DeviceProfileEnvironmentConfig;
import org.nd4j.linalg.factory.config.DspEnvironmentConfig;
import org.nd4j.linalg.factory.config.LifecycleEnvironmentConfig;
import org.nd4j.linalg.factory.config.MemoryConfig;
import org.nd4j.linalg.factory.config.PjrtEnvironmentConfig;
import org.nd4j.linalg.factory.config.PrintEnvironmentConfig;
import org.nd4j.linalg.factory.config.TritonEnvironmentConfig;
import org.nd4j.linalg.factory.config.VulkanEnvironmentConfig;

/**
 * This interface describes environment for ND4J.
 * It's used to control memory, profiling, debugging and other options.
 * It's also used to store backend-specific information, like BLAS version, etc
 *
 * <p>Configuration is organized into subsystem groups accessible via typed sub-interfaces:
 * <ul>
 *   <li>{@link CoreEnvironmentConfig} - verbose/debug, threading, memory, BLAS</li>
 *   <li>{@link CudaEnvironmentConfig} - CUDA device settings and limits</li>
 *   <li>{@link TritonEnvironmentConfig} - Triton compiler settings</li>
 *   <li>{@link DspEnvironmentConfig} - DSP optimization flags</li>
 *   <li>{@link LifecycleEnvironmentConfig} - lifecycle tracking</li>
 *   <li>{@link PrintEnvironmentConfig} - NDArray print options</li>
 *   <li>{@link VulkanEnvironmentConfig} - Vulkan SPIR-V / pipeline disk caches (ADR 0115)</li>
 *   <li>{@link PjrtEnvironmentConfig} - PJRT plugin selection: the PJRT CPU oracle target of the StableHLO lane (ADR 0072)</li>
 *   <li>{@link DeviceProfileEnvironmentConfig} - the device-profile override: removes capabilities from the profile the
 *       lanes see, so a capable device runs the legalizing paths of one that lacks them (ADR 0189)</li>
 * </ul>
 *
 * <p>All methods remain on this interface for backward compatibility.
 * New code may reference the sub-interfaces for clarity.</p>
 *
 * <p>PLEASE NOTE: This interface is NOT supposed to be used by users directly.</p>
 */
public interface Environment extends CoreEnvironmentConfig, CudaEnvironmentConfig,
    TritonEnvironmentConfig, DspEnvironmentConfig, LifecycleEnvironmentConfig,
    PrintEnvironmentConfig, VulkanEnvironmentConfig, PjrtEnvironmentConfig, DeviceProfileEnvironmentConfig {

    // CUDA limit type definitions
    public static final int
        CUDA_LIMIT_STACK_SIZE = 0,
        CUDA_LIMIT_MALLOC_HEAP_SIZE = 1,
        CUDA_LIMIT_PRINTF_FIFO_SIZE = 2,
        CUDA_LIMIT_DEV_RUNTIME_SYNC_DEPTH = 3,
        CUDA_LIMIT_DEV_RUNTIME_PENDING_LAUNCH_COUNT = 4,
        CUDA_LIMIT_MAX_L2_FETCH_GRANULARITY = 5,
        CUDA_LIMIT_PERSISTING_L2_CACHE_SIZE = 6;

    /**
     * Whether the loaded native library was compiled with {@code HAVE_MLIR=1}, i.e. it
     * carries the MLIR/LLVM compiler stack (MLIR CPU helpers, the Vulkan MLIR-to-SPIR-V
     * JIT, MLIR-lowered DSP segments). This is a build capability of the native
     * artifact, not a runtime toggle: when it returns false no MLIR-lowered path
     * exists in the loaded library.
     *
     * @return true when the loaded native library was compiled with HAVE_MLIR=1
     */
    boolean isMlirEnabled();

    /**
     * Whole-line check of a native {@code buildInfo()} report for a compiled-in
     * capability flag. libnd4j's buildInfo() emits one bare {@code HAVE_*} line per
     * capability compiled into the library; matching whole lines keeps a flag that is
     * a prefix of another (HAVE_TRITON vs HAVE_TRITON_CPU) from false-matching.
     *
     * @param buildInfo the multi-line report returned by the native buildInfo()
     * @param flag      the capability line to look for, e.g. {@code HAVE_MLIR}
     * @return true when the report contains {@code flag} as a line of its own
     */
    static boolean buildInfoDeclares(String buildInfo, String flag) {
        if (buildInfo == null || flag == null || flag.isEmpty()) {
            return false;
        }
        for (String line : buildInfo.split("\\R")) {
            if (line.trim().equals(flag)) {
                return true;
            }
        }
        return false;
    }

    /**
     * Whether this backend's native GEMM path honours {@link #setCublasTf32Enabled(boolean)}:
     * the flag is read by libnd4j's cuBLAS handle policy (cublasHelper.cu), which selects
     * {@code CUBLAS_TF32_TENSOR_OP_MATH} (reduced-mantissa fp32 inputs, fp32 accumulate) on
     * devices that report compute capability 8.0 or newer, and which also lets the TF32 opt-in
     * override the deterministic (PEDANTIC) cuBLAS window. Only the cuBLAS-backed backends
     * (CUDA, and ZLUDA which runs the same CUDA libnd4j artifact) read it; on every other
     * backend the knob either has no native reader or the setter rejects it, so callers must
     * not apply it there.
     *
     * @return true when the backend's native cuBLAS path reads the cuBLAS TF32 flag
     */
    default boolean isCublasTf32Supported() {
        return false;
    }

    /**
     * Whether this backend's native graph-capture path honours
     * {@link #setCublasCaptureWorkspace(boolean)}: the flag gates cuBLAS workspace reuse during
     * CUDA graph capture (NativeDynamicShapePlan_cublas.cu / _gpubackend.cu). Only the
     * cuBLAS-backed backends (CUDA, ZLUDA) read it; elsewhere the shared native field is stored
     * but nothing reads it.
     *
     * @return true when the backend's native capture path reads the cuBLAS capture-workspace flag
     */
    default boolean isCublasCaptureWorkspaceSupported() {
        return false;
    }

    /**
     * Whether to enable blas library or not.
     * Disabling this should mainly be used for debugging
     * purposes.
     * @return
     */
    boolean isEnableBlas();

    void setEnableBlas(boolean reallyEnable);

    /**
     * Set this to true to
     * trigger logging of native c++ ndarray constructors.
     * Use this to debug behavior of individual ops
     * with confusing pointer issues like outputs not
     * updating due to some views being created.
     * @return
     */
    boolean isLogNativeNDArrayCreation();
    void setLogNativeNDArrayCreation(boolean logNativeNDArrayCreation);

    /**
     * If true exceptions will be thrown when an output is NOT changed
     * during ops that are not in place.
     * Note the overhead here can be significant.
     * Inputs are verified by duplicating the inputs and checking
     * for equality.
     * This defaults to false.
     * @return
     */
    boolean isCheckOutputChange();

    void setCheckOutputChange(boolean reallyCheck);

    /**
     * If true exceptions will be thrown when an input is changed
     * during ops that are not in place.
     * Note the overhead here can be significant.
     * Inputs are verified by duplicating the inputs and checking
     * for equality.
     * This defaults to false.
     * @return
     */
    boolean isCheckInputChange();

    void setCheckInputChange(boolean reallyCheck);

    /**
     * Sets whether to write ndarray log events or not.
     * @param logNDArrayEvents the logNDArrayWrites to set
     */
    void setLogNDArrayEvents(boolean logNDArrayEvents);


    /**
     * Returns whether to add write events
     * to ndarrays. A write event is an event
     * where an array is the output of an operation
     * or a put operation happens.
     * @return
     */
    boolean isLogNDArrayEvents();


    /**
     * This method returns whether to truncate ndarray
     * metadata strings or not when {@link #isLogNDArrayEvents()}
     * is true.
     * @return
     */
    boolean isTruncateNDArrayLogStrings();

    /**
     * This method sets whether to truncate
     * ndarray long strings when {@link #isLogNDArrayEvents()}
     * is true
     * @param truncateLogStrings
     */
    void setTruncateLogStrings(boolean truncateLogStrings);

    /**
     * This is the number of {@link WorkspaceUseMetaData} to keep
     * in the memory manager. The default is -1 (unlimited)
     * @return
     */
    int numWorkspaceEventsToKeep();

    /**
     * This is a java side environment flag
     * that controls whether the memory manager records
     * metadata about workspace usage.
     *
     * Note enabling this should only be for tracking down a quick workspace issue
     * in a very limited setting but should otherwise be turned off.
     * The metadata captured is very intensive including stack
     * traces and timestamps.
     * @return
     */
    boolean isTrackWorkspaceOpenClose();

    void setTrackWorkspaceOpenClose(boolean trackWorkspaceOpenClose);

    /**
     * This is a separate flag from {@link #isFuncTracePrintAllocate()}
     * that only records java stack traces rather than c++.
     * This exists due to the amount of overhead that printing c++ stack traces
     * can cause.
     * @return
     */
    boolean isFuncTracePrintJavaOnly();

    void setFuncTracePrintJavaOnly(boolean reallyTrace);

    /**
     * Whether to delete shape info descriptors or not.
     * This is mainly used to control deallocation of
     * shape info descriptors. Shape info descriptors
     * are heap allocated because they are often reused
     * as keys in ConstantSHapeBuffer.
     * Historically, they used to be deallocated
     * on the stack. Due to "smart" deallocation
     * by the stack allocation it would cause random
     * segfaults depending on how it was used.
     * This flag allows for debugging of that behavior
     * while maintaining control over shape descriptor
     * allocation.
     * @return
     */
    boolean isDeleteShapeInfo();
    void setDeleteShapeInfo(boolean reallyDelete);

    /** BLAS major version number (if applicable) */
    int blasMajorVersion();
    /** BLAS minor version number (if applicable) */
    int blasMinorVersion();
    /** BLAS patch version number (if applicable) */
    int blasPatchVersion();

    /** Returns true if ND4J is set to verbose mode */
    boolean isVerbose();
    /** Set verbose mode */
    void setVerbose(boolean reallyVerbose);
    /** Returns true if ND4J is set to debug mode */
    boolean isDebug();
    /** Returns true if ND4J is set to profiling mode */
    boolean isProfiling();
    /** Returns true if ND4J is set to detecting leaks mode */
    boolean isDetectingLeaks();
    /** Returns true if ND4J is set to debug and verbose mode */
    boolean isDebugAndVerbose();

    /** Set debug mode */
    void setDebug( boolean reallyDebug);
    /** Set profiling mode */
    void setProfiling( boolean reallyProfile);
    /** Set leaks detection mode */
    void setLeaksDetector( boolean reallyDetect);
    /** Returns true if helpers (cuDNN, DNNL/MKLDNN etc) are allowed */
    boolean helpersAllowed();
    /** Set whether helpers (cuDNN, DNNL/MKLDNN etc) are allowed */
    void allowHelpers(boolean reallyAllow);

    /** Returns the TAD (tensor along dimension) threshold for ops */
    int tadThreshold();
    /** Set the TAD (tensor along dimension) threshold for ops */
    void setTadThreshold(int threshold);

    /** Returns the elementwise threshold for ops */
    int elementwiseThreshold();
    /** Set the elementwise threshold for ops */
    void setElementwiseThreshold(int threshold);

    /** Returns the maximum number of threads for C++ op execution (if applicable) */
    int maxThreads();
    /** Set the maximum number of threads for C++ op execution (if applicable) */
    void setMaxThreads(int max);

    /** Returns the maximum number of master threads for C++ op execution (if applicable) */
    int maxMasterThreads();
    /** Set the maximum number of master threads for C++ op execution (if applicable) */
    void setMaxMasterThreads(int max);

    /**
     * The floating type native code gives a result that must be floating point when no input
     * supplies one (a mean of integers, for example). It must equal
     * {@link Nd4j#defaultFloatingPointType()}, which the Java ops predict for SameDiff; use
     * {@link Nd4j#setDefaultDataTypes(DataType, DataType)} to change both.
     */
    DataType defaultFloatDataType();
    /** Set the native default floating type; {@link Nd4j#setDefaultDataTypes(DataType, DataType)} calls this. */
    void setDefaultFloatDataType(DataType dataType);

    /** Set the maximum primary memory */
    void setMaxPrimaryMemory(long maxBytes);
    /** Set the maximum special memory */
    void setMaxSpecialMemory(long maxBytes);
    /** Set the maximum device memory */
    void setMaxDeviceMemory(long maxBytes);

    /** Return true if the backend is a CPU backend, or false otherwise */
    boolean isCPU();

    /**
     * This method allows to set memory limit for a specific group of devices. I.e. CUDA or CPU
     * @param group
     * @param numBytes
     */
    void setGroupLimit(int group, long numBytes);

    /**
     * This method allows to set memory limit for a specific device. I.e. GPU_0
     * @param deviceId
     * @param numBytes
     */
    void setDeviceLimit(int deviceId, long numBytes);

    /**
     * This method returns current group limit
     * @param group
     * @return
     */
    long getGroupLimit(int group);

    /**
     * This method returns current device limit
     * @param deviceId
     * @return
     */
    long getDeviceLimit(int deviceId);

    /**
     * This method returns current allocated amount for a specific device. I.e. GPU_0
     * @param deviceId
     * @return
     */
    long getDeviceCounter(int deviceId);

    /**
     * This method returns current allocated amount for a specific group of devices. I.e. 0 = HOST, 10 = DEVICE
     * @param group
     * @return
     */
    long getGroupCounter(int group);

    // ============== Native MemoryCounter accounting (sd::memory::MemoryCounter) ==============
    //
    // Direct access to the process-wide native allocation ledger behind
    // getDeviceCounter/getGroupCounter/get*Limit. These are low-level accounting
    // primitives (preflight/commit of charges, synthetic charge injection for
    // accounting tests); allocators call them natively, so ordinary Java code never
    // needs them. Only the CUDA JavaCPP binding (Nd4jCuda.MemoryCounter) maps the
    // native class, so the defaults throw and CUDA-binding environments override.
    // Read the per-group charge with getGroupCounter(int) and the per-device charge
    // with getDeviceCounter(int) (MemoryCounter::allocatedGroup/allocatedDevice).

    /**
     * Proactive system-RAM soft limit enforced by the native MemoryCounter
     * ({@code MemoryCounter::getSoftLimitPercent}). Distinct from the CPU/CUDA config
     * soft limits: the counter is seeded from {@code cpuSoftLimitPercent} once, at
     * construction, and then owns its own value.
     * @return 0 when disabled, otherwise the active threshold in percent (1-100)
     * @throws UnsupportedOperationException if this backend's binding does not map MemoryCounter
     */
    default int memoryCounterSoftLimitPercent() {
        throw new UnsupportedOperationException(
                "memoryCounterSoftLimitPercent is only available on the CUDA backend");
    }

    /**
     * Set the native MemoryCounter's system-RAM soft limit
     * ({@code MemoryCounter::setSoftLimitPercent}); clamped natively to 0-100, 0 disables it.
     * @param percent threshold percentage
     * @throws UnsupportedOperationException if this backend's binding does not map MemoryCounter
     */
    default void setMemoryCounterSoftLimitPercent(int percent) {
        throw new UnsupportedOperationException(
                "setMemoryCounterSoftLimitPercent is only available on the CUDA backend");
    }

    /**
     * Add {@code numBytes} (may be negative) to the per-device charge of {@code deviceId}
     * ({@code MemoryCounter::countIn(int, LongType)}). Performs no allocation and no limit
     * check; it only mutates the ledger.
     * @throws UnsupportedOperationException if this backend's binding does not map MemoryCounter
     */
    default void memoryCounterCountIn(int deviceId, long numBytes) {
        throw new UnsupportedOperationException(
                "memoryCounterCountIn is only available on the CUDA backend");
    }

    /**
     * Add {@code numBytes} (may be negative) to the charge of memory group {@code group}
     * (0 = HOST, 10 = DEVICE; {@code MemoryCounter::countIn(MemoryType, LongType)}).
     * Performs no allocation and no limit check.
     * @throws UnsupportedOperationException if this backend's binding does not map MemoryCounter
     */
    default void memoryCounterCountInGroup(int group, long numBytes) {
        throw new UnsupportedOperationException(
                "memoryCounterCountInGroup is only available on the CUDA backend");
    }

    /**
     * Subtract {@code numBytes} from the charge of memory group {@code group}
     * ({@code MemoryCounter::countOut(MemoryType, LongType)}). Performs no free and no check.
     * @throws UnsupportedOperationException if this backend's binding does not map MemoryCounter
     */
    default void memoryCounterCountOutGroup(int group, long numBytes) {
        throw new UnsupportedOperationException(
                "memoryCounterCountOutGroup is only available on the CUDA backend");
    }

    /**
     * Validate and atomically replace a DEVICE allocation charge
     * ({@code MemoryCounter::transferDeviceAllocation}): debit {@code fromBytes} from
     * {@code fromDevice} and charge {@code toBytes} to {@code toDevice}. Zero bytes means no
     * charge (its device id is ignored). Device and DEVICE-group limits apply only to positive
     * net deltas. With {@code commit=false} this is a preflight only. Corrupt accounting or
     * invalid arguments throw (as a RuntimeException) before any limit check.
     * @return true if the transfer fits (and, when committing, was applied); false leaves every
     *         counter unchanged
     * @throws UnsupportedOperationException if this backend's binding does not map MemoryCounter
     */
    default boolean memoryCounterTransferDeviceAllocation(int fromDevice, long fromBytes,
                                                          int toDevice, long toBytes, boolean commit) {
        throw new UnsupportedOperationException(
                "memoryCounterTransferDeviceAllocation is only available on the CUDA backend");
    }

    /**
     * Atomically check and reserve logical HOST growth
     * ({@code MemoryCounter::reserveHostGrowth}). {@code ownedBytes} is the caller's existing
     * HOST charge, validated against the ledger (not debited); {@code growth} is the additional
     * charge requested. Invalid accounting throws (as a RuntimeException) before soft/group cap
     * checks. With {@code commit=false} this is a preflight only.
     * @return true if the growth fits (and, when committing, was charged); false changes nothing
     * @throws UnsupportedOperationException if this backend's binding does not map MemoryCounter
     */
    default boolean memoryCounterReserveHostGrowth(long ownedBytes, long growth, boolean commit) {
        throw new UnsupportedOperationException(
                "memoryCounterReserveHostGrowth is only available on the CUDA backend");
    }

    /**
     * Undo a HOST reservation or release a retired HOST charge without cap checks
     * ({@code MemoryCounter::releaseHostGrowth}). Negative or over-large debits throw
     * (as a RuntimeException) without mutating the ledger.
     * @throws UnsupportedOperationException if this backend's binding does not map MemoryCounter
     */
    default void memoryCounterReleaseHostGrowth(long bytes) {
        throw new UnsupportedOperationException(
                "memoryCounterReleaseHostGrowth is only available on the CUDA backend");
    }

    /**
     * This function returns whether functrace deallocate is on or not.
     * This means that stack traces will be printed every time a data buffer deallocation happens.
     * This is used for debugging events like double frees
     * @return
     */
    boolean isFuncTracePrintDeallocate();

    /**
     * This function returns whether functrace allocate is on or not.
     * This means that stack traces will be printed every time a data buffer allocation happens
     * when a delete method is called. This is used for debugging events like double frees
     * tracing where a databuffer was created in the context of where it was deleted.
     * @return
     */
    boolean isFuncTracePrintAllocate();

    /**
     * This method sets whether to print stack traces on deallocate or not
     * See {@link #isFuncTracePrintAllocate()} for more information.

     * @param reallyTrace
     */
    void setFuncTraceForDeallocate(boolean reallyTrace);

    /**
     * This method sets whether to print stack traces on allocate or not
     * See {@link #isFuncTracePrintAllocate()} for more information.
     *
     * @param reallyTrace
     */
    void setFuncTraceForAllocate(boolean reallyTrace);

    /**
     * Returns whether NDArray lifecycle tracking is enabled.
     * When enabled (and libnd4j is compiled with SD_GCC_FUNCTRACE), tracks all NDArray
     * allocations and deallocations with stack traces for leak detection.
     * Automatically generates flamegraphs and leak reports at program exit.
     *
     * @return true if lifecycle tracking is enabled
     */
    boolean isLifecycleTracking();

    /**
     * Enable or disable NDArray lifecycle tracking.
     * Requires libnd4j to be compiled with SD_GCC_FUNCTRACE.
     * When enabled, tracks allocations/deallocations and generates leak reports.
     *
     * @param enabled true to enable tracking
     */
    void setLifecycleTracking(boolean enabled);

    /**
     * Returns whether view wrapper tracking is enabled.
     * Views share the underlying buffer but create new NDArray objects.
     * Tracking views can help identify wrapper leaks.
     *
     * @return true if view tracking is enabled
     */
    boolean isTrackViews();

    /**
     * Enable or disable tracking of view wrappers.
     *
     * @param track true to track views
     */
    void setTrackViews(boolean track);

    /**
     * Returns whether deletion stack trace tracking is enabled.
     * Useful for analyzing where deallocations happen and generating deletion flamegraphs.
     *
     * @return true if deletion tracking is enabled
     */
    boolean isTrackDeletions();

    /**
     * Enable or disable deletion stack trace tracking.
     *
     * @param track true to track deletions
     */
    void setTrackDeletions(boolean track);

    /**
     * Returns the stack trace depth for lifecycle tracking.
     * Deeper stacks provide more context but use more memory.
     *
     * @return stack depth (1-64), default 32
     */
    int getStackDepth();

    /**
     * Set the stack trace depth for allocation/deallocation tracking.
     *
     * @param depth stack depth (1-64)
     */
    void setStackDepth(int depth);

    /**
     * Returns the periodic report interval in seconds.
     * The lifecycle tracker prints statistics to stderr at this interval.
     *
     * @return interval in seconds, default 300 (5 minutes)
     */
    int getReportInterval();

    /**
     * Set the periodic report interval.
     *
     * @param seconds interval in seconds
     */
    void setReportInterval(int seconds);

    /**
     * Returns the maximum number of deletion records to keep in history.
     * Used for generating deletion flamegraphs.
     *
     * @return maximum deletion records, default 10000
     */
    long getMaxDeletionHistory();

    /**
     * Set the maximum deletion history size.
     *
     * @param max maximum records
     */
    void setMaxDeletionHistory(long max);

    /**
     * Returns whether periodic file-based snapshots are enabled.
     * When enabled, lifecycle tracker writes timestamped snapshot files
     * (not just stderr output) at each report interval.
     * Files are named: {@code ndarray_snapshot_pid<PID>_<timestamp>_<sequence>.txt}
     *
     * @return true if file snapshots are enabled
     */
    boolean isSnapshotFiles();

    /**
     * Enable or disable periodic file-based snapshots.
     * When enabled, snapshots are written to SD_LIFECYCLE_LOG_DIR (or /tmp if not set).
     *
     * @param enabled true to enable file snapshots
     */
    void setSnapshotFiles(boolean enabled);

    /**
     * Returns whether operation name tracking is enabled.
     * When enabled, tracks which operations (Conv2D, MatMul, etc.) are leaking.
     * Reports show top 20 leaking operations by memory.
     *
     * @return true if operation tracking is enabled
     */
    boolean isTrackOperations();

    /**
     * Enable or disable operation name tracking.
     * Useful for identifying which operations contribute most to leaks.
     *
     * @param enabled true to enable operation tracking
     */
    void setTrackOperations(boolean enabled);

    /**
     * Returns whether NDArray lifecycle tracking is enabled.
     * This controls the NDArrayLifecycleTracker specifically.
     *
     * @return true if NDArray tracking is enabled
     */
    boolean isNDArrayTracking();

    /**
     * Enable or disable NDArray lifecycle tracking.
     *
     * @param enabled true to enable NDArray tracking
     */
    void setNDArrayTracking(boolean enabled);

    /**
     * Returns whether DataBuffer lifecycle tracking is enabled.
     * This controls the DataBufferLifecycleTracker specifically.
     *
     * @return true if DataBuffer tracking is enabled
     */
    boolean isDataBufferTracking();

    /**
     * Enable or disable DataBuffer lifecycle tracking.
     *
     * @param enabled true to enable DataBuffer tracking
     */
    void setDataBufferTracking(boolean enabled);

    /**
     * Returns whether TAD cache lifecycle tracking is enabled.
     * This controls the TADCacheLifecycleTracker specifically.
     *
     * @return true if TAD cache tracking is enabled
     */
    boolean isTADCacheTracking();

    /**
     * Enable or disable TAD cache lifecycle tracking.
     *
     * @param enabled true to enable TAD cache tracking
     */
    void setTADCacheTracking(boolean enabled);

    /**
     * Returns whether shape cache lifecycle tracking is enabled.
     * This controls the ShapeCacheLifecycleTracker specifically.
     *
     * @return true if shape cache tracking is enabled
     */
    boolean isShapeCacheTracking();

    /**
     * Enable or disable shape cache lifecycle tracking.
     *
     * @param enabled true to enable shape cache tracking
     */
    void setShapeCacheTracking(boolean enabled);

    /**
     * Returns whether OpContext lifecycle tracking is enabled.
     * This controls the OpContextLifecycleTracker specifically.
     *
     * @return true if OpContext tracking is enabled
     */
    boolean isOpContextTracking();

    /**
     * Enable or disable OpContext lifecycle tracking.
     *
     * @param enabled true to enable OpContext tracking
     */
    void setOpContextTracking(boolean enabled);

    /**
     * This method returns whether to delete cpu side (host side in gpu terms)
     */
    boolean isDeletePrimary();


    /**
     * This method returns whether to delete special (device side in gpu terms)
     * @return
     */
    boolean isDeleteSpecial();

    /**
     * This method sets whether to deleted cpu side (host side in gpu terms)
     * databuffers. Disabling this should be for debugging double frees only.
     * @param reallyDelete
     */
    void setDeletePrimary(boolean reallyDelete);


    /**
     * This method sets whether to deleted special (device side in gpu terms)
     * databuffers. Disabling this should be for debugging double frees only.
     * @param reallyDelete
     */
    void setDeleteSpecial(boolean reallyDelete);

    /**
     * Returns whether variable origin tracing is enabled for debugging import issues.
     * When enabled, operations will trace variable resolution attempts to help debug
     * "unknown array" issues during ONNX graph import.
     * This defaults to false and should only be enabled for debugging purposes.
     * @return true if variable tracing is enabled
     */
    boolean isVariableTracingEnabled();

    /**
     * Set whether to enable variable origin tracing for debugging import issues.
     * When enabled, operations will trace variable resolution attempts which helps
     * debug "unknown array" issues during ONNX graph import by showing exactly
     * where variables come from and why they might be missing.
     * @param enabled true to enable tracing
     */
    void setVariableTracingEnabled(boolean enabled);
    
    // CUDA specific methods
    
    /** Returns the number of CUDA devices available */
    int cudaDeviceCount();
    
    /** Returns the current CUDA device */
    int cudaCurrentDevice();
    
    /** Set the current CUDA device */
    void setCudaCurrentDevice(int device);
    
    /** Returns whether pinned memory is used */
    boolean cudaMemoryPinned();
    
    /** Set whether to use pinned memory */
    void setCudaMemoryPinned(boolean pinned);
    
    /** Returns whether managed memory is used */
    boolean cudaUseManagedMemory();
    
    /** Set whether to use managed memory */
    void setCudaUseManagedMemory(boolean managed);
    
    /** Returns the memory pool size in MB */
    int cudaMemoryPoolSize();
    
    /** Set the memory pool size in MB */
    void setCudaMemoryPoolSize(int sizeInMB);
    
    /** Returns whether P2P memory access is forced */
    boolean cudaForceP2P();
    
    /** Set whether to force P2P memory access */
    void setCudaForceP2P(boolean forceP2P);
    
    /** Returns whether the CUDA allocator is enabled */
    boolean cudaAllocatorEnabled();
    
    /** Set whether the CUDA allocator is enabled */
    void setCudaAllocatorEnabled(boolean enabled);
    
    /** Returns the maximum number of CUDA blocks */
    int cudaMaxBlocks();
    
    /** Set the maximum number of CUDA blocks */
    void setCudaMaxBlocks(int blocks);
    
    /** Returns the maximum threads per block */
    int cudaMaxThreadsPerBlock();
    
    /** Set the maximum threads per block */
    void setCudaMaxThreadsPerBlock(int threads);
    
    /** Returns whether async execution is enabled */
    boolean cudaAsyncExecution();
    
    /** Set whether to use async execution */
    void setCudaAsyncExecution(boolean async);
    
    /** Returns the stream limit */
    int cudaStreamLimit();
    
    /** Set the stream limit */
    void setCudaStreamLimit(int limit);
    
    /** Returns whether device host is used */
    boolean cudaUseDeviceHost();
    
    /** Set whether to use device host */
    void setCudaUseDeviceHost(boolean useDeviceHost);
    
    /** Returns the event limit */
    int cudaEventLimit();
    
    /** Set the event limit */
    void setCudaEventLimit(int limit);
    
    /** Returns the caching allocator limit in MB */
    int cudaCachingAllocatorLimit();

    /** Set the caching allocator limit in MB */
    void setCudaCachingAllocatorLimit(int limitInMB);

    /** Returns the pinned host memory limit in MB (default 8192 = 8 GB) */
    long cudaPinnedHostLimit();

    /** Set the pinned host memory limit in MB. Controls the maximum host memory
     *  used as fallback when GPU memory is exhausted. */
    void setCudaPinnedHostLimit(long limitInMB);
    
    /** Returns whether unified memory is used */
    boolean cudaUseUnifiedMemory();
    
    /** Set whether to use unified memory */
    void setCudaUseUnifiedMemory(boolean unified);
    
    /** Returns the prefetch size in MB */
    int cudaPrefetchSize();
    
    /** Set the prefetch size in MB */
    void setCudaPrefetchSize(int sizeInMB);
    
    /** Returns whether graph optimization is enabled */
    boolean cudaGraphOptimization();
    
    /** Set whether to use graph optimization */
    void setCudaGraphOptimization(boolean enabled);
    
    /** Returns whether tensor core is enabled */
    boolean cudaTensorCoreEnabled();
    
    /** Set whether to use tensor core */
    void setCudaTensorCoreEnabled(boolean enabled);
    
    /** Returns the blocking sync mode */
    int cudaBlockingSync();
    
    /** Set the blocking sync mode */
    void setCudaBlockingSync(int mode);
    
    /** Returns the device schedule mode */
    int cudaDeviceSchedule();
    
    /** Set the device schedule mode */
    void setCudaDeviceSchedule(int schedule);
    
    /** Returns the stack size */
    long cudaStackSize();
    
    /** Set the stack size */
    void setCudaStackSize(long size);
    
    /** Returns the malloc heap size */
    long cudaMallocHeapSize();
    
    /** Set the malloc heap size */
    void setCudaMallocHeapSize(long size);
    
    /** Returns the printf fifo size */
    long cudaPrintfFifoSize();
    
    /** Set the printf fifo size */
    void setCudaPrintfFifoSize(long size);
    
    /** Returns the device runtime sync depth */
    long cudaDevRuntimeSyncDepth();
    
    /** Set the device runtime sync depth */
    void setCudaDevRuntimeSyncDepth(long depth);
    
    /** Returns the device runtime pending launch count */
    long cudaDevRuntimePendingLaunchCount();
    
    /** Set the device runtime pending launch count */
    void setCudaDevRuntimePendingLaunchCount(long count);
    
    /** Returns the maximum L2 fetch granularity */
    long cudaMaxL2FetchGranularity();
    
    /** Set the maximum L2 fetch granularity */
    void setCudaMaxL2FetchGranularity(long size);
    
    /** Returns the persisting L2 cache size */
    long cudaPersistingL2CacheSize();
    
    /** Set the persisting L2 cache size */
    void setCudaPersistingL2CacheSize(long size);
    
    /**
     * Sets a CUDA device limit
     * @param limitType the limit type (use CUDA_LIMIT_* constants)
     * @param value the limit value
     * @return status code (0 for success, non-zero for failure)
     */
    int setCudaDeviceLimit(int limitType, long value);
    
    // ============== Triton GPU Settings ==============
    
    /**
     * Returns the number of parallel threads for Triton kernel compilation.
     * Higher values compile more sub-kernels concurrently but use more memory (~1-2GB per thread).
     * @return number of parallel compilation threads (default: 1)
     */
    default int tritonBuildThreads() {
        return 1;
    }
    
    /**
     * Set the number of parallel threads for Triton kernel compilation.
     * @param threads number of parallel compilation threads (1-16)
     */
    default void setTritonBuildThreads(int threads) {}
    
    /**
     * Returns whether Triton disk cache is enabled for compiled kernels.
     * @return true if cache enabled, false otherwise
     */
    default boolean tritonCacheEnabled() {
        return true;
    }
    
    /**
     * Set whether Triton disk cache is enabled.
     * @param enabled true to enable cache, false to disable
     */
    default void setTritonCacheEnabled(boolean enabled) {}

    /**
     * Returns the cooperative-launch target grid size (in blocks) for Triton sectioned kernels.
     * Value {@code 0} means auto (device-dependent default).
     * @return cooperative launch target blocks
     */
    /**
     * Whether Triton cooperative launch (cuLaunchCooperativeKernel) is enabled.
     * Default is false — sections run without grid-wide sync barriers,
     * allowing arbitrary grid sizes.
     * @return true if cooperative launch is enabled
     */
    default boolean tritonCooperativeLaunch() {
        return false;
    }

    /**
     * Enable or disable Triton cooperative launch.
     * @param enabled true to enable cooperative launch (requires grid fits in SM capacity)
     */
    default void setTritonCooperativeLaunch(boolean enabled) {}

    default int tritonCoopTargetBlocks() {
        return 0;
    }

    /**
     * Set the cooperative-launch target grid size (in blocks) for Triton sectioned kernels.
     * Use {@code 0} for auto.
     * @param blocks target number of cooperative blocks (0 = auto)
     */
    default void setTritonCoopTargetBlocks(int blocks) {}

    /**
     * Returns the adaptive Triton sub-segment op cap. {@code 0} means auto/adaptive.
     */
    default int tritonMaxSubsegmentOps() {
        return 0;
    }

    /**
     * Set adaptive Triton sub-segment op cap. Use {@code 0} for auto/adaptive behavior.
     */
    default void setTritonMaxSubsegmentOps(int ops) {}

    /**
     * Returns the adaptive Triton sub-segment section cap. {@code 0} means auto/adaptive.
     */
    default int tritonMaxSubsegmentSections() {
        return 0;
    }

    /**
     * Set adaptive Triton sub-segment section cap. Use {@code 0} for auto/adaptive behavior.
     */
    default void setTritonMaxSubsegmentSections(int sections) {}

    /**
     * Returns whether verbose Triton diagnostics are enabled.
     */
    default boolean tritonVerbose() {
        return false;
    }

    /**
     * Enable or disable verbose Triton diagnostics.
     */
    default void setTritonVerbose(boolean verbose) {}

    /**
     * Returns whether section diagnostics dump is enabled.
     */
    default boolean tritonDumpSections() {
        return false;
    }

    /**
     * Enable or disable section diagnostics dump.
     */
    default void setTritonDumpSections(boolean dumpSections) {}

    /**
     * Returns whether argument mapping diagnostics dump is enabled.
     */
    default boolean tritonDumpArgs() {
        return false;
    }

    /**
     * Enable or disable argument mapping diagnostics dump.
     */
    default void setTritonDumpArgs(boolean dumpArgs) {}

    /**
     * Returns whether all Triton pattern matches are logged.
     */
    default boolean tritonLogAllPatterns() {
        return false;
    }

    /**
     * Enable or disable full Triton pattern logging.
     */
    default void setTritonLogAllPatterns(boolean logAllPatterns) {}

    /**
     * Returns whether Triton always recompiles kernels (bypassing disk-cache lookup).
     */
    default boolean tritonAlwaysCompile() {
        return false;
    }

    /**
     * Enable or disable always-compile mode for Triton.
     */
    default void setTritonAlwaysCompile(boolean alwaysCompile) {}

    /**
     * Returns whether Triton kernel artifact dumping is enabled.
     */
    default boolean tritonKernelDump() {
        return false;
    }

    /**
     * Enable or disable Triton kernel artifact dumping.
     */
    default void setTritonKernelDump(boolean kernelDump) {}

    /**
     * Returns whether Triton kernel override loading is enabled.
     */
    default boolean tritonKernelOverride() {
        return false;
    }

    /**
     * Enable or disable Triton kernel override loading.
     */
    default void setTritonKernelOverride(boolean kernelOverride) {}

    /**
     * Returns the Triton module residency budget in bytes. {@code 0} means
     * unlimited (no LRU eviction of cached modules).
     */
    default long tritonModuleResidencyBudgetBytes() {
        return 0L;
    }

    /**
     * Set the Triton module residency budget in bytes. {@code 0} means
     * unlimited. Non-zero values enable LRU eviction when aggregate module
     * memory exceeds the budget. The budget is per device and backend-neutral:
     * it bounds Triton CUmodules on CUDA and resident SPIR-V VkPipelines on
     * Vulkan. Modules referenced by a live captured graph / recorded replay are
     * pinned and never evicted.
     */
    default void setTritonModuleResidencyBudgetBytes(long bytes) {}

    /**
     * Returns the Triton module residency warn threshold in bytes. {@code 0}
     * disables the warning.
     */
    default long tritonModuleResidencyWarnBytes() {
        return 0L;
    }

    /**
     * Set the Triton module residency warn threshold in bytes. Emits a
     * diagnostic when aggregate module memory crosses this threshold.
     * The threshold is backend-neutral: it covers Triton CUmodules on CUDA and
     * compiled SPIR-V pipelines on Vulkan (one shared native warn latch).
     */
    default void setTritonModuleResidencyWarnBytes(long bytes) {}

    /**
     * Returns the number of times the Triton module residency warn path
     * has fired since process start (or since
     * {@link #clearTritonModuleResidencyWarnFireCount()} was last called).
     * Exposed for tests — the native warn message is emitted via {@code sd_printf}
     * which writes to native fd 1 and is not visible to Java's
     * {@code System.setOut}, so tests observe the warn path via this counter.
     */
    default long tritonModuleResidencyWarnFireCount() {
        return 0L;
    }

    /**
     * Reset the Triton module residency warn fire count to zero. This also
     * starts a new warn epoch, re-arming the per-device warn latches of every
     * backend so the next threshold crossing is reported again.
     */
    default void clearTritonModuleResidencyWarnFireCount() {}

    /**
     * Number of compiled device modules evicted by the module-residency LRU to get
     * back under {@link #tritonModuleResidencyBudgetBytes()} since process start (or
     * {@link #clearModuleResidencyEvictionCounters()}). Backend-neutral: counts Triton
     * CUmodules unloaded on CUDA and VkPipelines destroyed on Vulkan. Modules pinned
     * by a live captured graph / recorded replay are never evicted.
     */
    default long moduleResidencyEvictionCount() {
        return 0L;
    }

    /** Total compiled-module bytes evicted by the module-residency LRU. */
    default long moduleResidencyEvictedBytes() {
        return 0L;
    }

    /**
     * Number of evicted modules rebuilt from their retained binary (the Triton disk
     * cache on CUDA, the in-memory evicted SPIR-V tier on Vulkan) instead of being
     * compiled again.
     */
    default long moduleResidencyReloadCount() {
        return 0L;
    }

    /**
     * Number of times the modules pinned by live captures/recordings alone exceeded
     * the residency budget, leaving nothing evictable (fires at most once per device
     * per warn epoch; also logged natively as a module-residency warning).
     */
    default long moduleResidencyPinnedOverBudgetCount() {
        return 0L;
    }

    /**
     * Number of compiled device modules a DSP segment obtained by a real compile:
     * a TTIR to binary compile of a Triton kernel on CUDA, an MLIR to SPIR-V lowering
     * of a compute pipeline on Vulkan. A module whose content (the Triton disk-cache key /
     * the pipeline content key) is already resident on the device is shared and counts
     * under {@link #moduleResidencySharedHitCount()} instead. Reloads after an LRU
     * eviction count under {@link #moduleResidencyReloadCount()} only.
     *
     * @return the count, or {@code -1} when the backend has no compiled device modules
     *         (CPU, TPU, Hexagon, Metal, CUDA without Triton) -- "not applicable", never
     *         a count that merely reads 0
     */
    default long moduleResidencyCompileCount() {
        return -1L;
    }

    /**
     * Number of compiled device modules loaded from a persisted binary instead of being
     * compiled: the Triton disk cache on CUDA (a binary compiled earlier, not resident on
     * the device), a bundle artifact or the Tier-1 SPIR-V disk cache on Vulkan.
     *
     * @return the count, or {@code -1} when the backend has no compiled device modules
     */
    default long moduleResidencyDiskLoadCount() {
        return -1L;
    }

    /**
     * Number of module requests served by the resident module of identical content on the
     * same device, with neither a compile nor a disk read -- e.g. an equivalent plan built
     * after another was destroyed. CUDA: Triton kernels sharing a module by disk-cache key;
     * Vulkan: pipeline-cache hits by content key.
     *
     * @return the count, or {@code -1} when the backend has no compiled device modules
     */
    default long moduleResidencySharedHitCount() {
        return -1L;
    }

    /**
     * Zero the module-residency LRU counters and the module-source counters (compiles,
     * disk loads, shared hits). Also starts a new warn epoch, so the per-device
     * pinned-over-budget latches report the next crossing again.
     */
    default void clearModuleResidencyEvictionCounters() {}

    /**
     * Returns whether batched Triton module preload is enabled during
     * {@code platformPrecompileSegments}. When on, every {@code CompiledKernel}'s
     * gpuModule slot is populated at compile time so the first kernel launches
     * do not block on {@code cuModuleLoad}.
     */
    default boolean tritonBatchPreloadModules() {
        return true;
    }

    /**
     * Enable or disable batched Triton module preload during compilation.
     */
    default void setTritonBatchPreloadModules(boolean enabled) {}

    /**
     * Returns explicit Triton warp override (0 means auto).
     */
    default int tritonNumWarps() {
        return 0;
    }

    /**
     * Set explicit Triton warp override (0 means auto).
     */
    default void setTritonNumWarps(int numWarps) {}

    /**
     * Returns explicit Triton pipeline stage override (0 means auto).
     */
    default int tritonNumStages() {
        return 0;
    }

    /**
     * Set explicit Triton pipeline stage override (0 means auto).
     */
    default void setTritonNumStages(int numStages) {}

    /**
     * Returns Triton cluster CTA override used during TTIR-&gt;TTGIR conversion.
     */
    default int tritonNumCTAs() {
        return 1;
    }

    /**
     * Set Triton cluster CTA override used during TTIR-&gt;TTGIR conversion.
     */
    default void setTritonNumCTAs(int numCTAs) {}

    /**
     * Returns Triton max register override (0 means unset).
     */
    default int tritonMaxNreg() {
        return 0;
    }

    /**
     * Set Triton max register override (0 means unset).
     */
    default void setTritonMaxNreg(int maxNreg) {}

    /**
     * Returns explicit attention blockN override (0 means auto).
     * Controls the K-loop tile size in fused attention kernels.
     */
    default int tritonAttentionBlockN() {
        return 0;
    }

    /**
     * Set explicit attention blockN override (0 means auto).
     * Use 64 for better occupancy or 128 for better bandwidth efficiency.
     */
    default void setTritonAttentionBlockN(int blockN) {}

    /**
     * Returns whether LLVM floating-point fusion is enabled for Triton compilation.
     */
    default boolean tritonEnableFpFusion() {
        return true;
    }

    /**
     * Enable or disable LLVM floating-point fusion for Triton compilation.
     */
    default void setTritonEnableFpFusion(boolean enableFpFusion) {}

    /**
     * Returns whether line-info generation is disabled for CUDA JIT module load.
     */
    default boolean tritonDisableLineInfo() {
        return false;
    }

    /**
     * Enable or disable line-info generation for CUDA JIT module load.
     */
    default void setTritonDisableLineInfo(boolean disableLineInfo) {}

    /**
     * Returns Triton disk cache directory override, or empty string if unset.
     */
    default String tritonCacheDir() {
        return "";
    }

    /**
     * Set Triton disk cache directory override.
     */
    default void setTritonCacheDir(String cacheDir) {}

    /**
     * Returns Triton artifact dump directory override, or empty string if unset.
     */
    default String tritonDumpDir() {
        return "";
    }

    /**
     * Set Triton artifact dump directory override.
     */
    default void setTritonDumpDir(String dumpDir) {}

    /**
     * Returns Triton kernel override directory, or empty string if unset.
     */
    default String tritonOverrideDir() {
        return "";
    }

    /**
     * Set Triton kernel override directory.
     */
    default void setTritonOverrideDir(String overrideDir) {}

    /**
     * Returns Triton target architecture override, or empty string if unset.
     */
    default String tritonOverrideArch() {
        return "";
    }

    /**
     * Set Triton target architecture override.
     */
    default void setTritonOverrideArch(String overrideArch) {}

    // ============== Triton + CUDA Graph Integration ==============

    /**
     * Whether fallback executor (cuBLAS/native ops) is allowed during CUDA graph capture.
     * When true, segments with fallback ranges can be captured as a single CUDA graph
     * containing both Triton kernels and native cuBLAS/attention calls.
     * This is the key to minimizing kernel launch overhead (like pytorch.compile).
     * @return true if fallback during capture is allowed (default: true)
     */
    default boolean tritonAllowFallbackCapture() {
        return true;
    }

    /**
     * Set whether fallback executor is allowed during CUDA graph capture.
     */
    default void setTritonAllowFallbackCapture(boolean allow) {}

    /**
     * Whether CUDA graph capture of Triton execution is enabled.
     * When disabled, Triton kernels execute directly each step (no capture/replay).
     * @return true if graph capture is enabled (default: true)
     */
    default boolean tritonGraphCapture() {
        return true;
    }

    /**
     * Set whether CUDA graph capture of Triton execution is enabled.
     */
    default void setTritonGraphCapture(boolean enable) {}

    /**
     * Whether to dump captured Triton graph to DOT file for debugging.
     * @return true if DOT dump is enabled (default: false)
     */
    default boolean tritonDumpGraphDot() {
        return false;
    }

    /**
     * Set whether to dump captured Triton graph to DOT file.
     */
    default void setTritonDumpGraphDot(boolean dump) {}

    /**
     * Whether Triton sub-kernels should be skipped and native fallback used instead.
     * For debugging Triton accuracy issues.
     * @return true if Triton kernels are skipped (default: false)
     */
    default boolean tritonSkipKernels() {
        return false;
    }

    default void setTritonSkipKernels(boolean skip) {}

    /**
     * Whether Triton sub-kernel outputs should be verified against native execution.
     * Runs both Triton and native, compares outputs, logs mismatches.
     * @return true if verification is enabled (default: false)
     */
    default boolean tritonVerifyKernels() {
        return false;
    }

    default void setTritonVerifyKernels(boolean verify) {}

    /**
     * When true and tritonVerifyKernels is also true, keep native outputs for
     * continued execution instead of Triton outputs. Tests error accumulation.
     */
    default boolean tritonVerifyKeepNative() {
        return false;
    }

    default void setTritonVerifyKeepNative(boolean v) {}

    /**
     * Max sub-kernel index to run via Triton (-1 = unlimited).
     * Sub-kernels with index &gt; max run native fallback instead.
     * Used for binary search to find which sub-kernel causes corruption.
     */
    default int tritonMaxSubKernelIndex() {
        return -1;
    }

    default void setTritonMaxSubKernelIndex(int idx) {}

    /**
     * When true and tritonVerifyKernels is also true, save/restore ALL outputSlots
     * (not just the sub-kernel's outputs) to detect memory corruption by Triton kernels.
     * Also diffs all slots after each sub-kernel to identify exactly which slot was corrupted.
     */
    default boolean tritonVerifyFullSnapshot() {
        return false;
    }

    default void setTritonVerifyFullSnapshot(boolean v) {}

    /**
     * Force CUDA graph re-capture every step (diagnostic).
     * When enabled, invalidate the cached graph after each replay/capture
     * so every step does a fresh capture instead of replaying.
     */
    default boolean tritonForceRecapture() { return false; }
    default void setTritonForceRecapture(boolean v) {}

    /**
     * Minimum execution count before CUDA graph capture begins.
     * Default=2 (capture on 3rd Triton execution). Set to 9999 to effectively disable capture.
     */
    default int tritonCaptureMinExec() { return 2; }
    default void setTritonCaptureMinExec(int v) {}

    /**
     * Whether Triton compiles ALL section types (not just elementwise).
     * When false (default), only ELEMENTWISE/IDENTITY sections are compiled.
     * @return true if compile-all mode is enabled (default: false)
     */
    default boolean tritonCompileAll() {
        return false;
    }

    default void setTritonCompileAll(boolean v) {}

    // ============== Triton Segment Fusion Flags (Temporary Testing) ==============

    /**
     * Fuse identity reshape/expand_dims/squeeze into element-wise sections.
     * Reduces section count by ~200-300 for typical decoder models.
     * Controlled by ND4J_TRITON_FUSE_IDENTITY_SHAPES env var.
     * @return true if enabled (default: true)
     */
    default boolean tritonFuseIdentityShapes() { return true; }
    default void setTritonFuseIdentityShapes(boolean v) {}

    /**
     * Fuse consecutive cast ops into single cast kernel.
     * Reduces section count by ~50-100 when cast chains present.
     * Controlled by ND4J_TRITON_FUSE_CAST_CHAINS env var.
     * @return true if enabled (default: true)
     */
    default boolean tritonFuseCastChains() { return true; }
    default void setTritonFuseCastChains(boolean v) {}

    /**
     * Treat identity permute patterns as no-op for seq=1 decode.
     * Reduces section count by ~60-100 for typical attention patterns.
     * Controlled by ND4J_TRITON_SPECIALIZE_PERMUTE_SEQ1 env var.
     * @return true if enabled (default: true)
     */
    default boolean tritonSpecializePermuteSeq1() { return true; }
    default void setTritonSpecializePermuteSeq1(boolean v) {}

    /**
     * Fuse matmul→bias→activation patterns (HIGH RISK - accuracy issues possible).
     * Disabled by default. Enable only for testing.
     * Controlled by ND4J_TRITON_FUSED_MATMUL env var.
     * @return true if enabled (default: false)
     */
    default boolean tritonFusedMatmul() { return false; }
    default void setTritonFusedMatmul(boolean v) {}

    /**
     * Bias Triton fusion toward GATHER/CONCAT/STACK ops around attention neighborhoods.
     * Reduces section fragmentation around flash attention by preferring larger
     * Triton compile ranges near attention-adjacent data movement patterns.
     * Controlled by ND4J_TRITON_FUSE_ATTENTION_NEIGHBORHOODS env var.
     * @return true if enabled (default: true)
     */
    default boolean tritonFuseAttentionNeighborhoods() { return true; }
    default void setTritonFuseAttentionNeighborhoods(boolean v) {}

    // ============== Triton Include Types ==============

    /**
     * When tritonCompileAll=true, only compile these section types (plus ELEMENTWISE/IDENTITY).
     * Comma-separated: "CONST_GEN,SHAPE_MANIP,GATHER,CONCAT,SPLIT,STACK,REDUCTION,ATTENTION,MATMUL"
     * Empty = compile ALL types (original compileAll behavior).
     */
    default String tritonIncludeTypes() {
        return "";
    }

    default void setTritonIncludeTypes(String types) {}

    // ============== DSP Batch-Zero Flags ==============

    /**
     * Replace per-slot memsets with a single batch-zero kernel during CUDA graph capture.
     * Reduces graph node count by ~800. Controlled by ND4J_DSP_BATCH_ZERO env var.
     * @return true if batch-zero is enabled (default: true)
     */
    default boolean dspBatchZero() { return true; }
    default void setDspBatchZero(boolean v) {}

    /**
     * Log every buffer collected for batch-zero (very verbose).
     * Controlled by ND4J_DSP_BATCH_ZERO_VERBOSE env var.
     */
    default boolean dspBatchZeroVerbose() { return false; }
    default void setDspBatchZeroVerbose(boolean v) {}

    /**
     * When true (default), only zero gap (native fallback) slot outputs.
     * When false, zero ALL slot outputs including Triton sub-kernel outputs.
     * Controlled by ND4J_DSP_BATCH_ZERO_GAP_ONLY env var.
     */
    default boolean dspBatchZeroGapOnly() { return true; }
    default void setDspBatchZeroGapOnly(boolean v) {}

    /**
     * When true, use a single CUDA kernel to zero all buffers instead of N cudaMemsetAsync calls.
     * Reduces graph nodes by ~797 but may have memory ordering differences.
     * Controlled by ND4J_DSP_BATCH_ZERO_KERNEL env var.
     */
    default boolean dspBatchZeroKernel() { return false; }
    default void setDspBatchZeroKernel(boolean v) {}

    // ============== DSP Batched GEMM ==============

    /**
     * Group consecutive same-shape matmul slots into single cublasGemmBatchedEx calls.
     * Reduces CUDA graph node count by ~96 nodes for typical transformer models.
     * Controlled by ND4J_DSP_BATCHED_GEMM env var.
     * @return true if batched GEMM grouping is enabled (default: true)
     */
    default boolean dspBatchedGemm() { return true; }
    default void setDspBatchedGemm(boolean v) {}

    // ============== DSP Optimization Flags ==============

    /**
     * Whether cast elimination pass is enabled in FusionPass.
     * Removes redundant cast pairs (e.g., FP16-&gt;FP32 followed by FP32-&gt;FP16).
     * @return true if cast elimination is enabled (default: true)
     */
    default boolean dspCastElimination() {
        return true;
    }

    default void setDspCastElimination(boolean enabled) {}

    /**
     * Whether the plan folds slots whose output cannot change into FROZEN_CONSTANT slots after
     * warmup: value-independent shape outputs (rank, shape_of, size, size_at) and chains of
     * constants. A segment of only such slots is then never dispatched. When false no slot is
     * folded and every segment is dispatched on every call, so a lane's compiled kernel runs
     * even for rows whose output is value-independent. A plan classifies its slots on its first
     * post-warmup execution, so set the option before then.
     * Controlled by ND4J_DSP_FROZEN_CONSTANT_FOLDING env var.
     * @return true if frozen-constant folding is enabled (default: true)
     */
    default boolean dspFrozenConstantFolding() {
        return true;
    }

    default void setDspFrozenConstantFolding(boolean enabled) {}

    /**
     * Whether matmul segmentation is enabled in frozen-shapes rebuild.
     * Breaks mega-segments at matmul boundaries so element-wise chains between
     * matmuls get separate Triton fusion.
     * @return true if matmul segmentation is enabled (default: false, matching
     *         sd::config::DspConfig; ND4J_DSP_MATMUL_SEGMENTATION overrides natively)
     */
    default boolean dspMatmulSegmentation() {
        return false;
    }

    default void setDspMatmulSegmentation(boolean enabled) {}

    /**
     * Whether FP16 compute is enabled for matmuls.
     * Auto-casts FP32 matmul inputs to FP16 for TensorCore GEMM with FP32 accumulation.
     * @return true if FP16 compute is enabled (default: false)
     */
    default boolean dspFp16Compute() {
        return false;
    }

    default void setDspFp16Compute(boolean enabled) {}

    /**
     * Whether TF32 math mode is enabled for cuBLAS on sm_80+ (Ampere+).
     * Uses tensor cores with 10-bit mantissa for FP32 GEMMs.
     * @return true if TF32 is enabled (default: false)
     */
    default boolean cublasTf32Enabled() { return false; }
    default void setCublasTf32Enabled(boolean enabled) {}

    /**
     * Whether TF32 precision is enabled for Triton-compiled DotOps on sm_80+ (Ampere+).
     * TF32 uses 10-bit mantissa for FP32 matmuls/attention, giving ~2x throughput
     * but compounding precision loss across thousands of ops per decode step.
     * @return true if Triton TF32 is enabled (default: false)
     */
    default boolean tritonTf32Enabled() { return false; }
    default void setTritonTf32Enabled(boolean enabled) {}

    /**
     * Whether to pre-allocate an explicit cuBLAS workspace for CUDA graph capture.
     * Prevents cuBLAS from creating MemAlloc/MemFree graph nodes during capture,
     * but may cause algorithm divergence (split-K selection) for some configurations.
     * @return true if capture workspace is enabled (default: true)
     */
    default boolean cublasCaptureWorkspace() { return true; }
    default void setCublasCaptureWorkspace(boolean enabled) {}

    /**
     * Whether cast sinking through matmul is enabled in FusionPass.
     * Marks FP16→FP32 casts as identity ops when their only consumer is a matmul,
     * since MmulHelper already handles mixed-precision internally.
     * @return true if cast sink is enabled (default: false)
     */
    default boolean dspCastSinkMatmul() { return false; }
    default void setDspCastSinkMatmul(boolean enabled) {}

    /**
     * Whether consolidated arg table is enabled for Triton sub-kernels.
     * Replaces per-kernel arg table H2D copies with a single consolidated copy.
     * @return true if enabled (default: false)
     */
    default boolean tritonConsolidatedArgTable() { return false; }
    default void setTritonConsolidatedArgTable(boolean enabled) {}

    /**
     * Whether dirty tracking is enabled for Triton arg table refresh.
     * Skips refreshing arg tables for sub-kernels with only static (constant weight) args.
     * @return true if enabled (default: false)
     */
    default boolean tritonArgDirtyTracking() { return false; }
    default void setTritonArgDirtyTracking(boolean enabled) {}

    /**
     * Whether section fusion is enabled for Triton compile-range fusion.
     * When enabled, the compiler may coalesce adjacent Triton-compatible sections into
     * larger launch ranges and safely post-merge sections that share the same 1D skeleton.
     * @return true if section fusion is enabled (default: true)
     */
    default boolean tritonSectionFusion() { return true; }
    default void setTritonSectionFusion(boolean enabled) {}

    /**
     * Whether cost-model fusion scoring is enabled for Triton section merging.
     * @return true if enabled (default: true)
     */
    default boolean tritonFusionScoring() { return true; }
    default void setTritonFusionScoring(boolean enabled) {}

    /**
     * Minimum fusion score required to merge two adjacent sections.
     * @return the minimum score (default: 5.0)
     */
    default float tritonFusionMinScore() { return 5.0f; }
    default void setTritonFusionMinScore(float score) {}

    /**
     * Whether symbolic shape ranges are enabled for DSP segment caching.
     * Dynamic dimensions use rank/dtype-only hashing to avoid recompilation.
     * @return true if enabled (default: true)
     */
    default boolean dspSymbolicShapes() { return true; }
    default void setDspSymbolicShapes(boolean enabled) {}

    // dspSymbolicShapeWarmup removed — warmup steps are baked in as a compile-time
    // constant (2) in DspConfig::kSymbolicShapeWarmup on the C++ side.

    /**
     * Whether capture buffer allocations are routed through CudaMemoryPool for cross-segment reuse.
     * @return true if enabled (default: true)
     */
    default boolean dspCapturePoolEnabled() { return true; }
    default void setDspCapturePoolEnabled(boolean enabled) {}

    /**
     * Maximum bytes for capture buffer pool allocations.
     * @return max bytes (default: 1GB)
     */
    default long dspCapturePoolMaxBytes() { return 1073741824L; }
    default void setDspCapturePoolMaxBytes(long bytes) {}

    // ============== CUDA Graph Capture OOM Retry / Memory Management ==============

    /** Max OOM retry attempts before permanent failure (default: 3) */
    default int dspCaptureOomMaxRetries() { return 3; }
    default void setDspCaptureOomMaxRetries(int retries) {}

    /** Executions between OOM retry attempts (default: 4) */
    default int dspCaptureOomRetryInterval() { return 4; }
    default void setDspCaptureOomRetryInterval(int interval) {}

    /**
     * cuBLAS workspace size in MB of each DSP plan. On CUDA the default is the size cuBLAS recommends
     * for the visible GPUs: 32 from Hopper (compute capability 9) on, 4 before. Backends without
     * cuBLAS report 0.
     */
    default int dspCublasWorkspaceMb() { return 0; }
    default void setDspCublasWorkspaceMb(int mb) {}

    /**
     * Post-alloc safety margin in MB for CUDA driver graph metadata, used by the capture
     * admission gate (sd::Environment::dspGraphMetadataSafetyMb; native default: 256).
     */
    default int dspGraphMetadataSafetyMb() { return 256; }
    default void setDspGraphMetadataSafetyMb(int mb) {}

    /**
     * Whether DSP gap capture keeps gaps that use an external (cuBLAS) workspace live instead
     * of capturing them (sd::Environment::dspGapCaptureBlockExternalWorkspace; native
     * default: true). Set false to capture external-workspace gaps in isolation.
     */
    default boolean dspGapCaptureBlockExternalWorkspace() { return true; }
    default void setDspGapCaptureBlockExternalWorkspace(boolean block) {
        throw new UnsupportedOperationException(
                "setDspGapCaptureBlockExternalWorkspace is not supported by " + getClass().getName());
    }

    /** Enable proactive eviction of LRU graphs before capture (default: true) */
    default boolean dspProactiveEvictBeforeCapture() { return true; }
    default void setDspProactiveEvictBeforeCapture(boolean enabled) {}

    /** Use LRU eviction ordering (true) or smallest-first (false) (default: true) */
    default boolean dspLruEviction() { return true; }
    default void setDspLruEviction(boolean enabled) {}

    // ============== DSP Freeze / Merge ==============

    /** Whether to merge value-dependent ops into capturable segments after shapes freeze (default: true) */
    default boolean dspFreezeMergeSegments() { return true; }
    default void setDspFreezeMergeSegments(boolean enabled) {}

    /** Whether to recompile segments when shapes freeze (default: false) */
    default boolean dspFreezeRecompile() { return false; }
    default void setDspFreezeRecompile(boolean enabled) {}

    // ============== autoregressive_decode MTP ==============

    /**
     * Whether autoregressive_decode commits a multi-token accepted speculative prefix (n-gram, MTP
     * or draft model) in one window-plan re-execution. Default true (lossless: every window row is
     * bit-identical to the width-1 computation of its position, ADR 0106 Phase 2b / ADR 0122);
     * false commits exactly one token per speculative step through the scalar plan. Initial value
     * from the {@code SD_MTP_MULTI_ROW_COMMIT} environment variable ({@code 0} / {@code false} /
     * {@code OFF} / {@code no} is the explicit off switch; platform-tests wire it through
     * {@code -Dnd4j.mtp.multiRowCommit=0}); a change applies to the next decode call.
     */
    default boolean mtpMultiRowCommit() { return true; }
    default void setMtpMultiRowCommit(boolean enabled) {}

    // ============== LLM Benchmark Config Presets ==============

    /**
     * Apply the optimal configuration for LLM workloads (inference,
     * embedding, and other GPU-accelerated workflows).
     *
     * Sets Triton compilation flags, cuBLAS TF32, DSP batch optimizations,
     * section fusion, graph capture, and consolidated arg table.
     * GenerationPipeline applies this profile automatically when no explicit
     * benchmark config is supplied. This method remains useful as an explicit
     * reset hook after tests or tools intentionally modify environment flags.
     *
     * <p>The profile is backend-honest: the cuBLAS-only knobs (TF32 math mode and the
     * graph-capture workspace) are applied only when {@link #isCublasTf32Supported()} /
     * {@link #isCublasCaptureWorkspaceSupported()} report a native reader, so the profile
     * applies cleanly on every backend (a backend that rejects a cuBLAS knob is never asked
     * to set it). The Triton and DSP knobs live in the backend-neutral native
     * TritonConfig/DspConfig compiled into every libnd4j artifact and are always applied.</p>
     *
     * @see "BenchmarkConfig.optimal() in the model benchmark module"
     */
    default void applyOptimalLLMConfig() {
        // Reset diagnostic/debug toggles first, then apply the explicit LLM
        // execution profile. This is not a native process-wide default; it is
        // the profile GenerationPipeline selects when the caller does not pass
        // a benchmark config.
        setTritonSkipKernels(false);
        setTritonVerifyKernels(false);
        setTritonVerifyKeepNative(false);
        setTritonVerifyFullSnapshot(false);
        setTritonForceRecapture(false);
        setTritonCaptureMinExec(1);
        setTritonCooperativeLaunch(false);
        setTritonVerbose(false);
        setTritonDumpSections(false);
        setTritonDumpArgs(false);
        setTritonDumpGraphDot(false);
        setDspBatchZero(false);
        setDspBatchZeroKernel(false);
        setDspCastSinkMatmul(false);
        setDspFp16Compute(false);
        setDspCastElimination(false);
        setDspFrozenConstantFolding(true);

        setTritonCacheEnabled(true);
        setTritonAlwaysCompile(false);
        setTritonDisableLineInfo(true);
        setTritonBuildThreads(4);
        setTritonModuleResidencyBudgetBytes(536870912L);
        setTritonNumCTAs(1);
        setTritonEnableFpFusion(true);

        setTritonFuseIdentityShapes(true);
        setTritonFuseCastChains(true);
        setTritonSpecializePermuteSeq1(true);
        setTritonFuseAttentionNeighborhoods(true);
        setTritonFusedMatmul(false);  // HIGH RISK — disabled by default

        // NEVER compile MATMUL (cuBLAS 2.8x faster)
        // Flash attention (+ATTENTION) gives +30% decode speed with CUDA graph capture
        setTritonIncludeTypes(TritonEnvironmentConfig.DEFAULT_LLM_TRITON_INCLUDE_TYPES);
        setTritonSectionFusion(true);
        setTritonCompileAll(true);
        setTritonGraphCapture(true);
        setTritonAllowFallbackCapture(false);
        setTritonConsolidatedArgTable(true);
        setTritonArgDirtyTracking(true);
        setTritonFusionScoring(false);
        setTritonMergedCaptureThroughViews(true);
        // 0 keeps each kernel's own warps and stages (tritonNumWarps()/tritonNumStages() document
        // 0 as "auto" -- its pipelined loops need their own stage counts); a global override is a
        // tuning experiment, not a default.
        setTritonNumWarps(0);
        setTritonNumStages(0);
        if (isCublasTf32Supported()) {
            setCublasTf32Enabled(true);
        }
        setTritonTf32Enabled(true);
        setDspBatchedGemm(true);
        setDspFreezeMergeSegments(true);
        setDspFreezeRecompile(false);
        if (isCublasCaptureWorkspaceSupported()) {
            setCublasCaptureWorkspace(true);
        }
    }

    /**
     * Apply a conservative configuration suitable for LLM inference on
     * systems where Triton/CUDA graph capture may not be available.
     * Enables basic DSP optimizations, plus cuBLAS TF32 where the backend's
     * native cuBLAS path reads it ({@link #isCublasTf32Supported()}).
     */
    default void applyBasicLLMConfig() {
        if (isCublasTf32Supported()) {
            setCublasTf32Enabled(true);
        }
        setDspBatchedGemm(true);
        setDspCastElimination(true);
        setDspFrozenConstantFolding(true);
    }

    /**
     * Apply a debug-friendly LLM configuration with verbose logging
     * and kernel verification enabled.
     */
    default void applyDebugLLMConfig() {
        applyOptimalLLMConfig();
        setTritonVerbose(true);
        setTritonDumpSections(true);
        setTritonVerifyKernels(true);
        setTritonBuildThreads(1);
        setTritonNumWarps(2);
        setTritonNumStages(2);
    }

    // Memory environment methods
    default double heapPressureThreshold() {
        String val = System.getProperty(ND4JSystemProperties.HEAP_PRESSURE_THRESHOLD);
        if (val == null) return 0.9;
        try {
            return Double.parseDouble(val);
        } catch (NumberFormatException e) {
            return 0.9;
        }
    }

    default boolean isFuncTracePrintFree() {
        String val = System.getProperty(ND4JSystemProperties.FUNCTRACE_PRINT_FREE);
        return val != null && Boolean.parseBoolean(val);
    }

    // CUDA limit methods (stubs - actual implementation in CUDA backend)
    default long cudaGetLimit(int limitType) {
        return 0L;
    }

    default void cudaSetLimit(int limitType, long value) {
        // No-op stub
    }

    /**
     * Returns the {@link MemoryConfig} subsystem which exposes pool-level memory
     * tuning knobs (pool release threshold, non-peer headroom, etc.).
     *
     * @return singleton MemoryConfig instance
     */
    default MemoryConfig memory() {
        return MemoryConfig.getInstance();
    }
}
