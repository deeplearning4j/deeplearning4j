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

package org.nd4j.autodiff.samediff.execution;

import lombok.Getter;
import lombok.extern.slf4j.Slf4j;
import org.eclipse.deeplearning4j.nd4j.autodiff.samediff.NativePlanCacheOwner;
import org.nd4j.autodiff.samediff.ArrayHolder;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.VariableType;
import org.nd4j.autodiff.samediff.internal.SessionMemMgr;
import org.nd4j.autodiff.samediff.internal.Variable;
import org.nd4j.autodiff.samediff.internal.memory.ArrayCacheMemoryMgr;
import org.nd4j.autodiff.samediff.diagnostics.DspDiagnostics;
import org.nd4j.common.config.ND4JSystemProperties;
import org.nd4j.linalg.api.concurrency.AffinityManager;
import org.nd4j.linalg.api.device.DeviceDescriptor;
import org.nd4j.linalg.api.device.DeviceMemoryManager;
import org.nd4j.linalg.api.device.DeviceType;
import org.nd4j.linalg.api.device.MultiGpuTracer;
import org.nd4j.linalg.api.shape.options.ArrayOptionsHelper;
import org.nd4j.linalg.api.buffer.BaseDataBuffer;
import org.nd4j.linalg.api.buffer.DataBuffer;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.CustomOp;
import org.nd4j.linalg.api.ops.executioner.DeviceAwareOpExecutioner;
import org.nd4j.linalg.api.ops.executioner.OpStatus;
import org.nd4j.linalg.exception.DeviceOutOfMemoryException;
import org.nd4j.linalg.api.shape.Shape;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.framework.device.TransferDirection;
import org.nd4j.linalg.framework.device.TransferReason;
import org.nd4j.linalg.framework.device.TransferEvent;
import org.nd4j.linalg.framework.device.TransferSubsystem;
import org.nd4j.linalg.framework.device.ReplicaLeakDetector;
import org.nd4j.linalg.framework.device.PointerStabilityGuard;
import org.nd4j.nativeblas.MultiBackendNativeOpsHolder;
import org.nd4j.nativeblas.NativeBufferOwner;
import org.nd4j.nativeblas.NativeOps;
import org.nd4j.nativeblas.NativeOpsHolder;
import org.nd4j.nativeblas.OpaqueDataBuffer;
import org.nd4j.nativeblas.OpaqueLaunchContext;
import org.nd4j.nativeblas.OpaqueContext;
import org.nd4j.nativeblas.OpaqueNDArray;
import org.nd4j.nativeblas.OpaqueRandomGenerator;
import org.bytedeco.javacpp.BytePointer;
import org.bytedeco.javacpp.LongPointer;
import org.bytedeco.javacpp.Pointer;
import org.bytedeco.javacpp.PointerPointer;

import org.nd4j.linalg.api.memory.MemoryWorkspace;

import java.io.Closeable;
import java.lang.ref.Reference;
import java.lang.reflect.Method;
import java.util.*;
import java.util.concurrent.*;
import java.util.concurrent.locks.ReentrantLock;

/**
 * Executes a compiled {@link DynamicShapePlan} with pre-wired index-based slot access.
 *
 * <p>Key optimizations over standard InferenceSession execution:</p>
 * <ol>
 *   <li><b>Array-indexed variable storage</b> — {@code INDArray[] slots} replaces
 *       {@code Map<String, SDValue>}</li>
 *   <li><b>Pre-resolved input wiring</b> — integer indices replace {@code op.argNames()}
 *       + HashMap.get()</li>
 *   <li><b>Pre-computed liveness</b> — {@code releaseAtStep[i]} replaces
 *       {@code arrayUseTracker}</li>
 *   <li><b>shapeFunctionOverride(true)</b> — tells C++ to skip redundant shape calc +
 *       prepareOutputs</li>
 *   <li><b>Pre-allocated OpContext pool</b> — {@code OpContext[step]} replaces per-op
 *       pool polling</li>
 *   <li><b>Per-slot shape cache</b> — avoids hash key computation when shapes unchanged</li>
 * </ol>
 *
 * @see DynamicShapePlan
 * @see DynamicShapeSlot
 */
@Slf4j
public class DynamicShapePlanExecutor implements Closeable {

    /** Whether native C++ graph executor is enabled. When true, the entire plan is executed
     *  in C++ via a single JNI call instead of per-op Java dispatch. Default: true. */
    private static final boolean NATIVE_EXECUTOR_ENABLED = !"false".equalsIgnoreCase(
            System.getProperty(ND4JSystemProperties.DSP_NATIVE_EXECUTOR_ENABLED, "true"));

    /**
     * Returns true while a native plan cache, process-wide, holds a plan that reached the
     * frozen phase and may therefore have TAD device pointers baked into its kernel argument
     * tables and captured CUDA graphs. While it does, {@code Nd4j.clearTADCache()} must NOT be
     * called: the global TAD cache (ConstantTadHelper) holds the only strong reference to those
     * device buffers, and freeing them leaves the next replay reading freed memory (err700).
     *
     * <p>The cache, not the executor, carries the count ({@link NativePlanCacheOwner#frozenCacheCount()}):
     * a frozen plan stays in its graph's cache, replayable by the graph's next executor, after the
     * executor that froze it is closed, reset or collected. Only the cache's destruction (an
     * explicit close of the graph with every lease returned, or the graph's collection) takes the
     * baked pointers with it.
     */
    public static boolean hasFrozenPlans() {
        return NativePlanCacheOwner.frozenCacheCount() > 0;
    }

    /**
     * The native plan cache this executor last recorded as holding a frozen plan, compared by
     * identity: an executor records each cache once, not on every execution. The handle object
     * is the one {@link SameDiff#getOrCreateNativePlanCache()} returned, so a destroyed cache's
     * address reused by a new cache is not mistaken for it.
     */
    private Pointer frozenRecordedCache;

    /**
     * Records the borrowed native plan cache as holding a frozen plan, unless this executor has
     * already recorded it. An executor without a native plan has nothing baked yet; its first
     * native execution in a frozen phase records the cache.
     *
     * @return true when this call recorded it
     */
    private boolean recordCacheHoldsFrozenPlan() {
        Pointer cache = nativePlanCacheHandle;
        if (cache == null || cache.isNull() || cache == frozenRecordedCache) return false;
        sd.markNativePlanCacheFrozen(cache);
        frozenRecordedCache = cache;
        return true;
    }

    /**
     * True once this executor has owned a plan that reached a frozen lifecycle.
     * This is not a phase mirror: it is retained only across a shape-keyed native
     * handle swap so the cast-cache protection policy can distinguish a fresh plan
     * from a frozen-to-frozen switch.
     */
    private boolean hadFrozenPlan;

    /** Hash of placeholder shapes from the last dispatchNativePlan call.
     *  Used to detect when placeholder shapes change between executions so that
     *  the executor can redispatch to a different plan even when frozen.
     *  This enables the VLM multi-page pattern where prefill (seqLen=N) and
     *  decode (seqLen=1) alternate on the same frozen executor. The C++ NativePlanCache
     *  already handles shape-keyed dispatch — this hash just tells Java WHEN to call it. */
    private long lastDispatchedShapeHash;

    private final SameDiff sd;
    private final SessionMemMgr mmgr;

    /** The plan this executor is currently configured for. */
    @Getter
    private DynamicShapePlan currentPlan;
    private RuntimeIArgsBinding runtimeIArgsBinding;
    private CpuSpilloverSubPlanRunner cpuSpilloverRunner;
    private DynamicShapePlan cpuSpilloverRunnerPlan;

    /**
     * Number of CPU spillover sub-plan stages executed by this executor (0 for GPU-only plans).
     */
    public long getCpuSpilloverStageExecutionCount() {
        return cpuSpilloverRunner != null ? cpuSpilloverRunner.getCpuStageExecutionCount() : 0L;
    }

    /**
     * Number of GPU sub-plan stages executed alongside CPU spillover by this executor.
     */
    public long getGpuSpilloverStageExecutionCount() {
        return cpuSpilloverRunner != null ? cpuSpilloverRunner.getGpuStageExecutionCount() : 0L;
    }

    /**
     * Number of CPU-spillover stages dynamically streamed H2D into bounded GPU staging buffers
     * by {@link SpilloverExecutionCostModel}.
     */
    public long getStreamedGpuSpilloverStageExecutionCount() {
        return cpuSpilloverRunner != null ? cpuSpilloverRunner.getStreamedGpuStageExecutionCount() : 0L;
    }

    /**
     * Number of streamed stages whose CPU weights were prefetched asynchronously overlapped with
     * the preceding GPU stage.
     */
    public long getAsyncPrefetchHitCount() {
        return cpuSpilloverRunner != null ? cpuSpilloverRunner.getAsyncPrefetchHitCount() : 0L;
    }

    /**
     * Total bytes of CPU-resident weights streamed H2D into temporary GPU staging buffers.
     */
    public long getTotalStreamedWeightBytes() {
        return cpuSpilloverRunner != null ? cpuSpilloverRunner.getTotalStreamedWeightBytes() : 0L;
    }

    /** Per-invoker packet, never stored in a shared plan definition or module.
     * Slot ordinals are serialized-plan ordinals, not flat output indices. */
    static final class RuntimeIArgsBinding {
        private static final long[] EMPTY = new long[0];
        final DynamicShapePlan plan;
        final CustomOp[] operations;
        final int[] slotIndices;
        final int[] offsets;
        final long[][] sourceArgs;
        final long[][] compiledArgs;
        final long[] values;

        RuntimeIArgsBinding(DynamicShapePlan plan) {
            this.plan = plan;
            DynamicShapeSlot[] slots = plan.getSlots();
            int count = 0, total = 0;
            for (DynamicShapeSlot slot : slots) {
                if (!slot.isCustomOp() || !(slot.getOp() instanceof CustomOp)) continue;
                ++count;
                total = Math.addExact(total, slot.getIArgs() == null ? 0 : slot.getIArgs().length);
            }
            operations = new CustomOp[count];
            slotIndices = new int[count];
            offsets = new int[count + 1];
            sourceArgs = new long[count][];
            compiledArgs = new long[count][];
            values = new long[total];
            int member = 0;
            for (int ordinal = 0; ordinal < slots.length; ++ordinal) {
                DynamicShapeSlot slot = slots[ordinal];
                if (!slot.isCustomOp() || !(slot.getOp() instanceof CustomOp)) continue;
                if (slot.getStepIndex() != ordinal)
                    throw new IllegalStateException("Invocation IArgs slot ordinal differs from serialized plan order");
                operations[member] = (CustomOp) slot.getOp();
                slotIndices[member] = ordinal;
                compiledArgs[member] = slot.getIArgs() == null ? EMPTY : slot.getIArgs().clone();
                sourceArgs[member] = slot.getSourceIArgs() == null
                        ? compiledArgs[member] : slot.getSourceIArgs().clone();
                offsets[member + 1] = offsets[member] + compiledArgs[member].length;
                ++member;
            }
        }

        void resolveCurrentValues() {
            for (int member = 0; member < operations.length; ++member) {
                // This is the actual current graph/custom-op instance, including
                // inlined sub-function owners, not slot.getIArgs()'s frozen copy.
                long[] current = operations[member].iArgs();
                if (current == null) current = EMPTY;
                // Preserve compiler normalization ONLY for an unchanged Java
                // source. Any mutation is validated by central native metadata.
                long[] args = Arrays.equals(current, sourceArgs[member]) ? compiledArgs[member] : current;
                if (args.length != offsets[member + 1] - offsets[member])
                    throw new IllegalStateException("Invocation IArgs changed compiled argument count at slot " + slotIndices[member]);
                System.arraycopy(args, 0, values, offsets[member], args.length);
            }
        }

        void publish(NativeOps ops, Pointer handle, OpaqueContext invocation) {
            resolveCurrentValues();  // every invocation, even when every value is unchanged
            int status = ops.updatePlanRuntimeIArgs(handle, invocation, operations.length, slotIndices, offsets,
                                                    values.length, values);
            if (status != 0) {
                String message = ops.lastErrorMessage();
                ops.clearLastError();
                throw new IllegalStateException("Native invocation IArgs binding failed: " + message);
            }
        }
    }

    private void refreshRuntimeIArgs(NativeOps nativeOps, DynamicShapePlan plan, Pointer handle,
                                     OpaqueContext invocation) {
        if (!nativeExecLock.isHeldByCurrentThread())
            throw new IllegalStateException("Invocation IArgs require the current executor lease");
        if (runtimeIArgsBinding == null || runtimeIArgsBinding.plan != plan)
            runtimeIArgsBinding = new RuntimeIArgsBinding(plan);
        runtimeIArgsBinding.publish(nativeOps, handle, invocation);
    }

    /** Flat output array slots: stores op outputs by slot index. */
    private INDArray[] outputSlots;

    /**
     * Introspection snapshot of the Java-side output slot array (most recent execution results,
     * indexed by slot). Returns a shallow copy — replacing entries in the returned array never
     * affects this executor — or {@code null} before the plan has been initialized. The Java
     * array is introspection-only: the native plan keeps its own output slots.
     */
    public INDArray[] getOutputSlotsSnapshot() {
        INDArray[] slots = outputSlots;
        return slots == null ? null : slots.clone();
    }

    /** External input array cache: resolved constant/variable/placeholder arrays. */
    private INDArray[] externalInputs;

    /** Pending DataBuffers to close. Used by closeSlotArrayCache for cleanup. */
    private ArrayList<DataBuffer> pendingClose = new ArrayList<>();

    /** Buffers deferred from a flush because their GPU address was still
     *  used by a live slot (view of parent). */
    private ArrayList<DataBuffer> deferredClose = new ArrayList<>();

    /** Cached device count from nativeOps.getAvailableDevices(). Computed once during
     *  initialize(). Defaults to 1 for CPU backend. */
    private int cachedNumDevices = 1;

    /** Slot-indexed array cache: persists across execute() calls for O(1) array reuse.
     *  Used by closeSlotArrayCache for cleanup during session resets. */
    private INDArray[] slotArrayCache;

    /** Accumulated freed buffer count and bytes across all flushes in one execution. */
    private int totalFlushedCount;
    private long totalFlushedBytes;

    /**
     * Serializes this session executor's dispatch, native execution, readback, cache
     * maintenance, and teardown. NativePlanCache keys include the executing thread, so
     * different SameDiff worker sessions receive independent mutable C++ plans; this lock
     * protects one executor from concurrent close/reset while its own plan is in use.
     */
    final ReentrantLock nativeExecLock =
            new ReentrantLock();

    /** Native C++ plan handle. Compiled once from the serialized plan on first native
     *  execution attempt. Freed on close(). null means not yet compiled or compilation failed.
     *  Can be swapped across executeNative() calls by redispatchForCurrentShapes() when
     *  placeholder shapes change — the C++ NativePlanCache returns the shape-matched plan. */
    @Getter
    private Pointer nativePlanHandle;

    /** Exact native cache from which this executor borrowed its pinned handles. */
    private Pointer nativePlanCacheHandle;

    /** Final teardown is idempotent; set only after every native lease is released. */
    private volatile boolean closed;

    /** Last immutable native lifecycle observation for this handle. */
    private DspLifecycleSnapshot observedLifecycleSnapshot = DspLifecycleSnapshot.unavailable();
    private long observedLifecycleHandleAddress;

    /** Track which plan the native handle was compiled from. If the plan changes,
     *  the native handle must be recompiled. */
    private DynamicShapePlan nativePlanSource;

    /** Cached inputs to dispatchNativePlan — kept across executes so
     *  redispatchForCurrentShapes() can rebuild JNI arguments without re-serializing. */
    private byte[] cachedSerializedPlan;
    private String[] cachedSortedOutputs;
    private String[] cachedPhKeys;

    /** Per-handle settings cached at compile time and re-applied whenever
     *  redispatchForCurrentShapes() swaps in a newly-cached native plan handle. */
    private boolean cachedCudaGraphsEnabled;
    private int cachedJitModeInt = -1;       // -1 = leave default
    private boolean cachedExecTiming;
    private boolean cachedTraceEnabled;
    /** The artifact policy (native GraphCompilationPolicy) every native plan handle receives before its first
     *  execute; see {@link #setArtifactPolicy}. Survives reset like the diagnostic overrides below. */
    private boolean runtimeCompilationAllowed = true;
    private String runtimeArtifactDirectory = "";
    private String artifactOutputDirectory = "";
    /** Explicit runtime diagnostic overrides survive native plan compilation, reset,
     *  and shape-keyed handle swaps. null means use the JVM property default. */
    private Boolean executionTimingOverride;
    private Boolean traceEnabledOverride;
    /** Explicit graph-backend priority. Like the diagnostic overrides it survives
     *  compilation, reset, and handle swaps: every layout-keyed native plan of this
     *  executor places its segments under the same priority. null = native default. */
    private String backendPriority;
    private int cachedEffectiveGraphModeCode = -1;   // -1 = leave default
    private final Set<Long> configuredHandleAddresses = new HashSet<>();

    /** Cache leases owned by this executor, including both sides of a frozen prefill/decode switch.
     *  Exactly one lease per handle. */
    final Map<Long, Pointer> pinnedPlanHandles = new HashMap<>();

    /** Number of native plans this executor holds cache leases on. */
    public int getPinnedPlanCount() {
        return pinnedPlanHandles.size();
    }

    /** Independent bindings retain both native resources and their exact Java input owners. */
    private final Set<NativeExecutionBinding> nativeExecutionBindings = new HashSet<>();
    private NativeBufferOwner completedExecutionOwner;
    private Pointer completedExecutionHandle;

    /** Frozen plan parked across a prefill↔decode switch: serialized identity + residency guarantee.
     *  independentLease=true means the C++ cache holds a retainNativePlan lease taken at park
     *  time — the handle is cache-resident no matter what executor-side release paths run
     *  meanwhile (swap-path unpins, capacity ejection). proc-022 proved executor-level pins
     *  do NOT survive a decode generate; the independent lease is what does. */
    static final class RetainedFrozenPlan {
        final byte[] serialized;
        final Pointer handle;
        /** The plan cache that issued the independent lease. The executor drops its own
         *  borrowed cache handle on every teardown, so the release must not rely on it. */
        final Pointer cache;
        final boolean independentLease;
        final String[] sortedOutputs;
        final String[] phKeys;
        /** Graph execution mode the native handle was actually compiled under.
         *  Captured at park time from configuredGraphExecutionMode — the teardown
         *  tail resets that field to AUTO, so restore must use this, not the live
         *  field, to validate against the caller's requested mode. */
        final GraphExecutionMode parkedMode;
        RetainedFrozenPlan(byte[] serialized, Pointer handle, Pointer cache, boolean independentLease,
                           String[] sortedOutputs, String[] phKeys, GraphExecutionMode parkedMode) {
            this.serialized = serialized;
            this.handle = handle;
            this.cache = cache;
            this.independentLease = independentLease;
            this.sortedOutputs = sortedOutputs;
            this.phKeys = phKeys;
            this.parkedMode = parkedMode;
        }
    }

    /** Bounded retention: fixed-buffer pipelines alternate decode + full prefill + short-tail prefill plans.
     *  Keyed by serialized-bytes hash — each generate builds FRESH Java plan objects,
     *  so identity keys never match across generates (proc-013: parks fired 3x,
     *  restores 0x). The serialized bytes are the stable cross-generate identity. */
    private static final int RETAINED_FROZEN_PLAN_LIMIT = 3;
    final Map<Integer, RetainedFrozenPlan> retainedFrozenPlans = new LinkedHashMap<>();
    private DynamicShapePlan completedExecutionPlan;
    private INDArray[] completedExecutionInputs;
    private String[] completedExecutionKeys;
    private List<String> completedExecutionOutputs;
    private NativeExecutionBinding activeNativeBinding;

    private void invalidateCompletedExecution() {
        completedExecutionOwner = null;
        completedExecutionHandle = null;
        completedExecutionPlan = null;
        completedExecutionInputs = null;
        completedExecutionKeys = null;
        completedExecutionOutputs = null;
    }

    private boolean hasNativeBinding(long address) {
        for (NativeExecutionBinding binding : nativeExecutionBindings) {
            if (binding.planHandle.address() == address) return true;
        }
        return false;
    }

    private void requireNoNativeBindings(String operation) {
        if (!nativeExecutionBindings.isEmpty()) {
            throw new IllegalStateException(operation + " would invalidate live native execution bindings");
        }
    }

    /**
     * Capture the last successfully completed current native execution. The caller must serialize
     * capture with its logical execution sequence. No device synchronization is added here.
     * Native use MUST be bracketed by beginNativeUse()/completeNativeUse(); completion is the
     * caller's assertion that all submitted work AND output readback have finished.
     */
    public NativeExecutionBinding captureNativeExecutionBinding() {
        nativeExecLock.lock();
        int callerDevice = currentDeviceForTeardown();
        NativeExecutionBinding binding = null;
        try {
            if (closed || activeNativeBinding != null || migrationCleanupPending || outputReadbackThread != null
                    || completedExecutionOwner == null || completedExecutionHandle != nativePlanHandle
                    || completedExecutionPlan != currentPlan || nativePlanCacheHandle == null
                    || nativePlanCacheHandle.isNull() || nativePlanHandle == null || nativePlanHandle.isNull()) {
                throw new IllegalStateException("Binding requires a completed current native execution");
            }
            INDArray[] inputs = completedExecutionInputs;
            String[] keys = completedExecutionKeys;
            if (inputs == null || keys == null || inputs.length != keys.length) {
                throw new IllegalStateException("Completed execution input mapping is unavailable");
            }
            binding = new NativeExecutionBinding(completedExecutionOwner,
                    nativePlanCacheHandle, nativePlanHandle, keys, inputs,
                    new ArrayList<>(completedExecutionOutputs));
            nativeExecutionBindings.add(binding);
            try (MemoryWorkspace ignored = Nd4j.getWorkspaceManager().scopeOutOfWorkspaces()) {
                ensureExecutionDevice();
                binding.populate();
                return binding;
            } catch (RuntimeException | Error failure) {
                try { binding.close(); } catch (RuntimeException | Error cleanup) {
                    failure.addSuppressed(cleanup);
                    throw new BindingCaptureException(binding, failure);
                }
                throw failure;
            }
        } finally {
            try {
                restoreCallerDeviceAfterTeardown(callerDevice);
            } catch (RuntimeException | Error restoreFailure) {
                if (binding != null) {
                    try { binding.close(); } catch (RuntimeException | Error cleanup) {
                        restoreFailure.addSuppressed(cleanup);
                        throw new BindingCaptureException(binding, restoreFailure);
                    }
                }
                throw restoreFailure;
            } finally {
                nativeExecLock.unlock();
            }
        }
    }

    /** Failed partial cleanup retains ownership; retry close through the returned binding. */
    public static final class BindingCaptureException extends IllegalStateException {
        private final NativeExecutionBinding binding;

        private BindingCaptureException(NativeExecutionBinding binding, Throwable cause) {
            super("Binding capture failed and cleanup must be retried", cause);
            this.binding = binding;
        }

        public NativeExecutionBinding getBinding() { return binding; }
    }

    /**
     * An independent native plan lease and context; inputs are borrowed, never closed here.
     * Do not close/rebind the exposed context or wrappers yourself. Do not close input arrays,
     * their buffers, the model or its native cache until this binding is closed. In-place input
     * updates must also be serialized with native use. Native handles are valid only while open.
     */
    public final class NativeExecutionBinding implements AutoCloseable {
        private final NativeBufferOwner owner;
        private final Pointer cacheHandle;
        private final Pointer planHandle;
        private final RuntimeIArgsBinding invocationIArgs;
        private final int executionDevice;
        private final String[] keys;
        private final INDArray[] inputs;
        private final List<String> outputs;
        private final OpaqueNDArray[] inputWrappers;
        private final OpaqueNDArray[] outputWrappers;
        private final INDArray[] placeholders;
        private OpaqueContext context;
        private boolean leaseHeld;
        private volatile boolean bindingClosed;
        private Thread useThread;

        private NativeExecutionBinding(NativeBufferOwner owner, Pointer cache, Pointer plan,
                                       String[] keys, INDArray[] inputs, List<String> outputs) {
            this.owner = owner;
            this.cacheHandle = cache;
            this.planHandle = plan;
            this.invocationIArgs = new RuntimeIArgsBinding(completedExecutionPlan);
            this.executionDevice = nativeExecutionDevice;
            this.keys = keys.clone();
            this.inputs = inputs.clone();
            this.outputs = Collections.unmodifiableList(outputs);
            inputWrappers = new OpaqueNDArray[inputs.length];
            outputWrappers = new OpaqueNDArray[outputs.size()];
            placeholders = new INDArray[outputs.size()];
        }

        private void populate() {
            // Validate before acquiring a lease or allocating context resources.
            for (int i = 0; i < inputs.length; i++) {
                INDArray input = inputs[i];
                if (keys[i] == null || input == null || input.wasClosed()
                        || input.shapeInfoDataBuffer() == null || input.shapeInfoDataBuffer().wasClosed()
                        || (!input.isEmpty() && (input.data() == null || input.data().wasClosed()))) {
                    throw new IllegalStateException("Invalid captured external input at index " + i);
                }
            }
            if (owner.nativeOps().retainNativePlan(cacheHandle, planHandle) != 1) {
                throw new IllegalStateException("Native cache rejected execution binding lease");
            }
            leaseHeld = true;
            context = OpaqueContext.create(owner, 1);
            for (int i = 0; i < inputs.length; i++) {
                inputWrappers[i] = OpaqueNDArray.fromINDArrayUncached(owner, inputs[i]);
                owner.nativeOps().setGraphContextInputArray(context, i, inputWrappers[i]);
            }
            for (int i = 0; i < outputs.size(); i++) {
                placeholders[i] = Nd4j.scalar(DataType.FLOAT, 0.0f);
                outputWrappers[i] = OpaqueNDArray.fromINDArrayUncached(owner, placeholders[i]);
                owner.nativeOps().setGraphContextOutputArray(context, i, outputWrappers[i]);
            }
        }

        private void requireOpen() {
            if (bindingClosed || context == null) throw new IllegalStateException("Native execution binding is not open");
        }

        public NativeBufferOwner getBackendOwner() { requireOpen(); return owner; }
        public int getExecutionDevice() { return executionDevice; }
        public Pointer getPlanHandle() { requireOpen(); return planHandle; }
        public Pointer getCacheHandle() { requireOpen(); return cacheHandle; }
        public OpaqueContext getContextHandle() { requireOpen(); return context; }
        public int getInputCount() { return keys.length; }
        public int getOutputCount() { return outputs.size(); }
        public String[] getExternalInputKeysSnapshot() { return keys.clone(); }
        public INDArray[] getExternalInputsSnapshot() { requireOpen(); return inputs.clone(); }
        public List<String> getRequestedOutputs() { return outputs; }
        public int findExternalInputIndex(String name) {
            return DynamicShapePlanExecutor.findExternalInputIndex(keys, name);
        }
        public int findOutputIndex(String name) { return outputs.indexOf(name); }

        /**
         * Hold executor serialization until the caller has proved native completion.
         * The caller must execute through getBackendOwner() on getExecutionDevice();
         * do not call executor mutation APIs from inside this reentrant critical section.
         */
        public void beginNativeUse() {
            nativeExecLock.lock();
            boolean acquired = false;
            try {
                requireOpen();
                if (activeNativeBinding != null) throw new IllegalStateException("Native binding already in use");
                // A retained direct binding may outlive a redispatch of this
                // executor. Publish to THIS binding's checkout using ITS op map.
                invocationIArgs.publish(owner.nativeOps(), planHandle, context);
                activeNativeBinding = this;
                useThread = Thread.currentThread();
                acquired = true;
            } finally {
                if (!acquired) nativeExecLock.unlock();
            }
        }

        /** Call on the begin thread ONLY AFTER device work and output readback complete. */
        public void completeNativeUse() {
            if (useThread != Thread.currentThread() || activeNativeBinding != this) {
                throw new IllegalStateException("Native use must complete on its issuing thread");
            }
            useThread = null;
            activeNativeBinding = null;
            nativeExecLock.unlock();
        }

        @Override
        public void close() {
            nativeExecLock.lock();
            try {
                if (bindingClosed) return;
                if (useThread != null) throw new IllegalStateException("Complete native use before closing binding");
                // Retryable ordered cleanup: never drop ownership after a failed release.
                if (context != null) { context.close(); context = null; }
                for (int i = 0; i < inputWrappers.length; i++) {
                    if (inputWrappers[i] != null) { inputWrappers[i].close(); inputWrappers[i] = null; }
                }
                for (int i = 0; i < outputWrappers.length; i++) {
                    if (outputWrappers[i] != null) { outputWrappers[i].close(); outputWrappers[i] = null; }
                    if (placeholders[i] != null) { placeholders[i].close(); placeholders[i] = null; }
                }
                if (leaseHeld) { owner.nativeOps().unpinNativePlan(cacheHandle, planHandle); leaseHeld = false; }
                Arrays.fill(inputs, null);
                nativeExecutionBindings.remove(this);
                bindingClosed = true;
            } finally {
                nativeExecLock.unlock();
            }
        }
    }

    /** Complete native cache identity owned by one executor lease. */
    static final class PlanLeaseKey {
        private final long shapeHash;
        private final int graphMode;

        PlanLeaseKey(long shapeHash, int graphMode) {
            this.shapeHash = shapeHash;
            this.graphMode = graphMode;
        }

        @Override
        public boolean equals(Object other) {
            if (this == other) return true;
            if (!(other instanceof PlanLeaseKey)) return false;
            PlanLeaseKey that = (PlanLeaseKey) other;
            return shapeHash == that.shapeHash && graphMode == that.graphMode;
        }

        @Override
        public int hashCode() {
            return 31 * Long.hashCode(shapeHash) + graphMode;
        }
    }

    /** Shape+mode identity to native handle mapping for idempotent A/B/A redispatch leases. */
    final Map<PlanLeaseKey, Long> pinnedPlanHandlesByIdentity = new HashMap<>();

    /** Identity → last-use nanos for capacity-aware LRU ejection of pinned leases. */
    private final Map<PlanLeaseKey, Long> pinnedLeaseLastUseNanos = new HashMap<>();

    /** Identity → estimated device bytes held by that pinned plan (KV pinning + inputs). */
    final Map<PlanLeaseKey, Long> pinnedLeaseEstimatedBytes = new HashMap<>();

    /**
     * Fraction of total device memory that pinned plan leases may collectively occupy.
     * When a new lease would push the projected total past this budget, the least-recently-used
     * non-active identities are unpinned (native cache may then LRU-evict their plans) until
     * the projection fits. Each lease costs at least DEFAULT_LEASE_COST_ESTIMATE_BYTES, so the
     * default admits roughly (budget / 512 MiB) concurrent shape plans — e.g. a 0.10 fraction
     * on a 24 GB device admits ~4 plans plus the incoming one. Unit tests set an explicit
     * tiny fraction; do not shrink this default without re-validating the e2e LLM matrix.
     */
    private static final String PLAN_LEASE_BUDGET_FRACTION_PROPERTY = "nd4j.dsp.planLeaseBudgetFraction";
    private final double planLeaseBudgetFraction;

    {
        double fraction = 0.10;
        try {
            String raw = System.getProperty(PLAN_LEASE_BUDGET_FRACTION_PROPERTY);
            if (raw != null && !raw.isBlank()) {
                double parsed = Double.parseDouble(raw.trim());
                if (parsed > 0.0 && parsed <= 1.0) fraction = parsed;
            }
        } catch (NumberFormatException ignore) {
            // keep default
        }
        planLeaseBudgetFraction = fraction;
    }

    private long planLeaseBudgetBytes() {
        // Budget against the registered descriptor of the device this executor's plans run
        // on, bounded by any active per-device cap (Environment.setDeviceLimit or
        // DeviceMemoryManager.setMemoryCap) so small-budget multi-GPU configs size plan
        // lease eviction against the effective cap rather than raw physical VRAM.
        AffinityManager affinity = Nd4j.getAffinityManager();
        int device = nativeExecutionDevice >= 0
                ? nativeExecutionDevice : affinity.getDeviceForCurrentThread();
        DeviceDescriptor descriptor = DeviceMemoryManager.getInstance()
                .getRegisteredDevice(affinity.getDeviceType(device), device);
        long total = descriptor != null ? descriptor.getTotalMemory() : 0;
        // On CPU host backends, CpuDeviceDescriptor.getTotalMemory() reports JVM heap (-Xmx),
        // not off-heap native RAM. When no explicit per-device cap is configured, size the
        // native DSP lease budget against the JavaCPP off-heap physical limit so -Xmx512m does
        // not falsely cap native plan storage at ~40-50 MB and thrash plan eviction.
        if (descriptor != null && descriptor.getDeviceType() == DeviceType.CPU) {
            long nativeHostLimit = Math.max(Pointer.maxPhysicalBytes(), Pointer.maxBytes());
            if (nativeHostLimit > total) {
                total = nativeHostLimit;
            }
        }
        long envLimit = Nd4j.getEnvironment().getDeviceLimit(device);
        long mgrCap = descriptor != null ? DeviceMemoryManager.getInstance().getMemoryCap(descriptor) : 0;
        long effectiveTotal = total;
        if (envLimit > 0) {
            effectiveTotal = effectiveTotal > 0 ? Math.min(effectiveTotal, envLimit) : envLimit;
        }
        if (mgrCap > 0) {
            effectiveTotal = effectiveTotal > 0 ? Math.min(effectiveTotal, mgrCap) : mgrCap;
        }
        if (effectiveTotal > 0) {
            long budget = Math.max(1L, (long) (effectiveTotal * planLeaseBudgetFraction));
            if (descriptor != null && descriptor.getDeviceType() == DeviceType.CPU) {
                long cacheMaxBytes = SameDiff.resolveEffectiveNativeCacheMaxBytes();
                if (cacheMaxBytes > 0L) {
                    budget = Math.min(budget, cacheMaxBytes);
                }
            }
            return budget;
        }
        return SameDiff.resolveEffectiveNativeCacheMaxBytes();
    }

    /**
     * Java external-input owners retained by each pinned native plan handle.
     *
     * <p>A frozen executor can alternate between shape-keyed native plans (for example VLM
     * prefill and decode). The active execution replaces {@link #externalInputs}, but the
     * inactive pinned plan still owns its previously-bound input buffers through captured native
     * pointers. Keep one Java snapshot per pinned handle so per-execution cache cleanup cannot
     * close an inactive plan's buffers before that handle is unpinned.</p>
     */
    final Map<Long, INDArray[]> retainedExternalInputsByPlanHandle = new HashMap<>();

    /**
     * External inputs that are mutable at runtime even though their SameDiff
     * variable type is VARIABLE rather than PLACEHOLDER. Training parameters use
     * this path: their shapes are stable, but Java-side updaters change contents
     * between DSP replay calls.
     */
    private final Set<String> mutableExternalInputNames = new LinkedHashSet<>();
    private final Set<Long> mutableExternalInputsConfiguredHandleAddresses = new HashSet<>();

    /** Graph execution mode currently configured on the native plan handle. */
    private GraphExecutionMode configuredGraphExecutionMode = GraphExecutionMode.AUTO;

    /** If native compilation fails, disable native execution for this executor instance
     *  to avoid repeated failure overhead. */
    private boolean nativeExecutorFailed;

    /** True when the plan has zero slots (all outputs are direct placeholders/constants).
     *  execute() returns passthrough results without native compilation. */
    private boolean zeroSlotPassthrough;

    /** If CUDA graph capture fails, disable CUDA graphs but keep using slot-by-slot native execution. */
    private boolean cudaGraphsFailed;

    // Bespoke C++ KV cache retention state was removed — KV cache append now runs as
    // an ordinary in-graph op (KvScatter via KvCacheManager.scatterNewEntries) on every
    // decode step and is captured into the CUDA graph like any other op. The C++ DSP
    // plan is a pure graph executor: no decode-specific or KV-specific lifecycle.

    /** Cached OpaqueContext for native execution. Reused across executeNative() calls
     *  to avoid JNI create/delete overhead (~1-2ms). Freed on close(). */
    @Getter
    private OpaqueContext cachedOpContext;
    private int cachedOpContextInputCount;
    private int cachedOpContextOutputCount;

    /** Zero-copy output cache: when the native lifecycle is frozen, wraps C++ output pointers via
     *  dbCreateExternalDataBuffer instead of allocating + copyBuffer per step.
     *  These INDArrays point directly to C++ memory and must NOT be closed by callers.
     *  Cleared on close(), releaseGpuIntermediates(), and resetForNextPage(). */
    private Map<String, INDArray> zeroCopyOutputCache;

    /** Native-layout publication storage behind each zeroCopyOutputCache entry whose native
     *  output is not dense (a stepped or permuted view). A frozen step copies the native span
     *  here, then assigns it into the dense cached array. Closed with zeroCopyOutputCache. */
    private Map<String, INDArray> zeroCopyOutputStaging;

    /** Readback tracing for the frozen zero-copy refresh path: logs src/dst device
     *  addresses per output copy so pool-reuse mis-maps can be correlated with
     *  native DB_DELETE traces. See {@link ND4JSystemProperties#DSP_READBACK_TRACE}. */
    private static final boolean READBACK_TRACE =
            Boolean.getBoolean(ND4JSystemProperties.DSP_READBACK_TRACE);

    /** Cached OpaqueNDArray wrappers for external inputs when the native lifecycle is frozen.
     *  Avoids recreating wrappers + JNI setGraphContextInputArray calls each step.
     *  Only inputs that changed (by INDArray identity) are re-sent to C++. */
    private OpaqueNDArray[] cachedInputOpaques;
    private INDArray[] cachedInputArrays;

    /** Reusable working copy of cachedInputArrays for the frozen fast path.
     *  Avoids allocating a new INDArray[1332] array on every decode step. */
    private INDArray[] frozenExtInputsWorkingCopy;

    /** Strong references to ALL OpaqueNDArrays currently registered in the C++ context.
     *  Prevents GC from collecting OpaqueNDArray wrappers (and thus deleting the C++ NDArray
     *  objects they wrap) while the C++ context holds raw NDArray* pointers to them.
     *  Without this, the DeallocatorService can delete C++ NDArrays between steps,
     *  leaving dangling pointers that cause SIGSEGV or "db=(nil)" stale buffer errors.
     *  Always populated after setting inputs, regardless of frozen/non-frozen state. */
    private OpaqueNDArray[] contextInputRefs;

    /** Bitmap: true for external inputs that are placeholders (may be modified on host).
     *  Only these need syncToSpecial on the frozen fast path. Constants never change. */
    private boolean[] inputIsPlaceholder;

    /**
     * Introspection snapshot of the frozen-path OpaqueNDArray wrapper cache, indexed by external
     * input. Returns a shallow copy (element identity preserved, so callers can compare wrappers
     * with {@code ==} against {@link #getContextInputRefsSnapshot()}), or {@code null} when the
     * cache is not populated. Replacing entries in the returned array never affects this executor.
     */
    public OpaqueNDArray[] getCachedInputOpaquesSnapshot() {
        OpaqueNDArray[] cached = cachedInputOpaques;
        return cached == null ? null : cached.clone();
    }

    /**
     * Introspection snapshot of the wrappers strongly retained for the persistent native context,
     * indexed by external input. Every wrapper installed in the native context must appear here
     * (same object) so GC cannot delete the native NDArray behind the context's raw pointer.
     * Returns a shallow copy, or {@code null} when no context inputs are retained.
     */
    public OpaqueNDArray[] getContextInputRefsSnapshot() {
        OpaqueNDArray[] retained = contextInputRefs;
        return retained == null ? null : retained.clone();
    }

    /**
     * Introspection snapshot of the placeholder classification for external inputs ({@code true}
     * for placeholders that may change between executions). Returns a copy, or {@code null} when
     * the classification has not been computed for the current plan.
     */
    public boolean[] getInputIsPlaceholderSnapshot() {
        boolean[] placeholders = inputIsPlaceholder;
        return placeholders == null ? null : placeholders.clone();
    }

    /** Strong references to ALL constant DataBuffers used by this plan.
     *  Prevents session cleanup from closing constants that are shared across
     *  multiple plans (e.g., vision encoder + decoder). These references ensure
     *  the DataBuffers remain alive for the lifetime of this executor.
     *  Populated at compile time, nulled on close(). */
    @Getter
    private IdentityHashMap<DataBuffer, Boolean> protectedConstantBuffers;

    /** Cached indices of placeholder inputs. Built on first frozen call to avoid
     *  iterating all 1332 external inputs every step. Only ~3 are placeholders
     *  (input_ids, attention_mask, position_ids). Saves ~0.5-1ms per step. */
    private int[] placeholderIndices;

    /** Cached indices of non-placeholder small integral control inputs. These
     *  arrays drive value-dependent shape/controller chains and must be refreshed
     *  into the native opContext during frozen execution just like placeholders. */
    private int[] frozenControlInputIndices;

    /** Cached indices of non-placeholder VARIABLE-type external inputs.
     *  Only these can be rebound via associateArrayWithVariable(). Built on first
     *  frozen call to avoid HashMap lookups on all 1332+ entries every step.
     *  In LLM models, typically 0-5 entries (cos/sin caches, embedding weights). */
    private int[] cachedVariableTypeIndices;

    /** Cached indices of external inputs backed by derived SameDiff variables.
     *  These values are produced by upstream ops outside the current native replay
     *  unit and must be re-resolved on every frozen execution. */
    private int[] frozenDerivedExternalInputIndices;

    /** True once dummy outputs have been set on the context for frozen execution.
     *  After the first frozen call, C++ manages its own output slots — skip dummy setup. */
    private boolean frozenOutputsInitialized;

    /** Cached requested output names list — avoids allocating a new ArrayList per step. */
    List<String> cachedRequestedOutputNames;

    /**
     * When true, the current call was initiated from SameDiff.outputDirect() — meaning
     * the caller manages output array lifetimes and zeroCopyOutputCache may be safely
     * populated and reused (callers do NOT dup the result).
     *
     * When false (default), the call was initiated from SameDiff.output() which DUPS all
     * results into independent copies before returning them. In that case zeroCopyOutputCache
     * must NOT be used as a fast-path return, because KV close in the caller only touches the
     * duped copies — not the cached originals — leaving the cache stale (it holds the
     * previous step's logits) while appearing valid to the staleness guard.
     *
     * Set to true by SameDiff.outputDirect() BEFORE calling is.output(); reset to false
     * immediately afterward. This field is intentionally not thread-safe — outputDirect()
     * and output() are always called on the same thread that owns this executor.
     */
    private boolean directOutputMode = false;

    /** Allow the SameDiff front-end to tell the executor whether this is a direct-mode call.
     *  Called from SameDiff.outputDirect() before invoking the InferenceSession. */
    public void setDirectOutputMode(boolean directOutputMode) {
        this.directOutputMode = directOutputMode;
    }

    public boolean isDirectOutputMode() {
        return directOutputMode;
    }

    /**
     * Optional per-call axis-1 row slice readback map for 3D contiguous C-order outputs
     * (e.g. prefill logits [1, seqLen, vocab] when the caller only samples one position).
     * Full native execution still runs unchanged; only host publication copies [1, 1, vocab]
     * at the clamped row index instead of materializing the full [1, seqLen, vocab] buffer.
     * Caller must clear via {@link #clearOutputAxis1SliceIndices()} in a finally block.
     */
    private static final long OUTPUT_AXIS1_SLICE_IARG_MAGIC = 0x534C494345415831L;
    private static final long[] EMPTY_LONG_IARGS = new long[0];

    private Map<String, Integer> outputAxis1SliceIndices;

    public void setOutputAxis1SliceIndex(String outputName, int rowIndex) {
        if (outputName == null) return;
        if (outputAxis1SliceIndices == null) {
            outputAxis1SliceIndices = new LinkedHashMap<>();
        }
        outputAxis1SliceIndices.put(outputName, rowIndex);
    }

    public void clearOutputAxis1SliceIndices() {
        if (outputAxis1SliceIndices != null) {
            outputAxis1SliceIndices.clear();
        }
    }

    private long[] encodeOutputAxis1SliceIArgs(DynamicShapePlan plan) {
        if (outputAxis1SliceIndices == null || outputAxis1SliceIndices.isEmpty()
                || Boolean.getBoolean(ND4JSystemProperties.DSP_NATIVE_DUMP_OUTPUTS)) {
            return null;
        }
        Map<String, Integer> outputNameToSlotIndex = plan.getOutputNameToSlotIndex();
        if (outputNameToSlotIndex == null || outputNameToSlotIndex.isEmpty()) {
            return null;
        }
        Map<Integer, Integer> slotToRow = new LinkedHashMap<>();
        Set<Integer> conflictedSlots = null;
        for (String outName : plan.getRequestedOutputs()) {
            Integer slotIdx = outputNameToSlotIndex.get(outName);
            if (slotIdx == null || slotIdx < 0) continue;
            Integer rowIdx = outputAxis1SliceIndices.get(outName);
            if (rowIdx == null) {
                if (conflictedSlots == null) conflictedSlots = new HashSet<>();
                conflictedSlots.add(slotIdx);
                slotToRow.remove(slotIdx);
                continue;
            }
            if (conflictedSlots != null && conflictedSlots.contains(slotIdx)) continue;
            Integer existing = slotToRow.get(slotIdx);
            if (existing == null) {
                slotToRow.put(slotIdx, rowIdx);
            } else if (!existing.equals(rowIdx)) {
                if (conflictedSlots == null) conflictedSlots = new HashSet<>();
                conflictedSlots.add(slotIdx);
                slotToRow.remove(slotIdx);
            }
        }
        if (slotToRow.isEmpty()) {
            return null;
        }
        long[] encoded = new long[2 + slotToRow.size() * 2];
        encoded[0] = OUTPUT_AXIS1_SLICE_IARG_MAGIC;
        encoded[1] = slotToRow.size();
        int pos = 2;
        for (Map.Entry<Integer, Integer> entry : slotToRow.entrySet()) {
            encoded[pos++] = entry.getKey().longValue();
            encoded[pos++] = entry.getValue().longValue();
        }
        return encoded;
    }

    /** Count of frozen executeNative() calls. Used to force full input re-set on the
     *  first few calls (warmup + Triton compile) to prevent stale OpaqueNDArray pointers. */
    private int frozenCallCount;

    /** Frozen external input buffer identities: DataBuffer references captured on first
     *  frozen execution. Used to detect buffer replacement/closure between frozen steps.
     *  Violations are IllegalStateException (hard error, not log). */
    private DataBuffer[] frozenExtBufferSnapshot;
    /** Frozen external input shapes: shape arrays captured on first frozen execution.
     *  Used to detect shape changes during frozen execution. */
    private long[][] frozenExtShapeSnapshot;

    /** Cached execution stream pointer. Avoids 2 JNI calls per step. */
    private Pointer cachedExecStream;
    private boolean execStreamCached;

    /** Device ID where this DSP executor runs native execution. Determined from the
     *  majority device of external inputs on first executeNative() call. For multi-GPU
     *  scenarios (e.g., draft model on device 1 while target model on device 0), the
     *  entire DSP including CUDA graph capture/replay happens on this device.
     *  -1 means not yet determined. */
    private int nativeExecutionDevice = -1;

    /**
     * Ensure the current thread is on this plan's execution device.
     * Call this before building decoder inputs (position_ids, attention_mask, etc.)
     * so that Nd4j array allocations land on the correct GPU. On multi-GPU systems,
     * ops that run between decode steps (token sampling, embedding) can leave the
     * thread on a different device, causing wrong-device allocations that require
     * cross-device migration and produce CUDA error 700 on non-peer GPUs.
     *
     * <p>If the execution device hasn't been determined yet (first call),
     * does NOT preemptively select one. The data-locality-based device selection
     * in {@link #executeNative} will determine the correct device on first execution.
     * Using selectBestGpu() here would pick by free memory alone, which on asymmetric
     * multi-GPU systems (e.g., 24GB + 8GB) routes execution to the small GPU that
     * cannot fit the model weights — producing garbage logits.
     */
    public void ensureExecutionDevice() {
        int numDevices = Nd4j.getAffinityManager().getNumberOfDevices();
        if (numDevices <= 1) return;
        // Only pin if the device was already determined by executeNative's
        // data-locality scan. Do NOT initialize nativeExecutionDevice here —
        // selectBestGpu() picks by free memory which is wrong for asymmetric GPUs.
        if (nativeExecutionDevice < 0) {
            return;  // let executeNative determine the correct device
        }
        int currentDevice = DeviceMemoryManager.getInstance().getCurrentDeviceId();
        if (currentDevice != nativeExecutionDevice) {
            DeviceMemoryManager.getInstance().switchDevice(nativeExecutionDevice,
                    "DSP.ensureExecutionDevice", "pin-to-plan-device");
        }
    }

    /**
     * Resolve the physical home device for an external input array.
     *
     * <p>Prefer {@link NativeOps#dbDeviceId}, which queries the owning device of an
     * existing CUDA special pointer. The AllocationPoint metadata returned by
     * {@link AffinityManager#getDeviceForArray} is only a logical hint and may be
     * stale after allocator routing or replication. Using that hint first can make
     * a newly compiled plan migrate an already-resident model to another GPU.
     * On asymmetric systems that can select a device which cannot hold the plan.
     *
     * <p>For host-only arrays with no placed special pointer, dbDeviceId falls back
     * to DataBuffer metadata. If neither source yields a valid device, use
     * {@code fallbackDevice}.
     */
    private int resolveArrayDevice(INDArray arr, int numDevices, int fallbackDevice) {
        try {
            if (arr.data() != null && arr.data().opaqueBuffer() != null) {
                NativeOps nOps = NativeOpsHolder.getInstance().getDeviceNativeOps();
                int dbDevice = nOps.dbDeviceId(arr.data().opaqueBuffer());
                if (dbDevice >= 0 && dbDevice < numDevices) {
                    return dbDevice;
                }
            }
        } catch (Exception ignored) {
            // A host-only, closed, or poisoned buffer may not have a queryable
            // native allocation. Fall through to logical metadata.
        }
        try {
            Integer devIdObj = Nd4j.getAffinityManager().getDeviceForArray(arr);
            if (devIdObj != null) {
                int devId = devIdObj.intValue();
                if (devId >= 0 && devId < numDevices) {
                    return devId;
                }
            }
        } catch (Exception ignored) {
            // AffinityManager may throw on arrays whose allocation point is
            // gone (closed, poisoned). Treat as unknown.
        }
        return fallbackDevice;
    }

    /** Cache of constant replicas for the native execution path. Keyed by external input
     *  index. When constants live on a different device than nativeExecutionDevice (e.g.,
     *  draft model weights on device 1, execution on device 0), replicateToDevice() copies
     *  them to the execution device. Cached here to avoid re-copying 100s of MB of weights
     *  on every decode step. Cleared on close() and when nativeExecutionDevice changes. */
    Map<Integer, INDArray> nativeConstantReplicaCache;

    /** Source DataBuffer identity corresponding to each nativeConstantReplicaCache entry so
     *  rebound or replaced model weights invalidate stale replicas instead of silently reusing them. */
    Map<Integer, DataBuffer> nativeConstantReplicaSources;

    /** Mutable destinations belong to an input of one native plan lease, not a caller
     * array identity. Refresh their contents on EVERY call; A/B/A keeps separate owners. */
    final Map<Long, Map<String, INDArray>> nativeMutableReplicaCaches = new HashMap<>();

    /** Packed copy sources owned by this call, retained until their async readers complete.
     * Never contains caller arrays, graph-baked replicas, or native output aliases. */
    final List<INDArray> retiredMigrationArrays = new ArrayList<>();
    private final Set<String> pendingMutableReplicaNames = new HashSet<>();
    final Set<Integer> migrationCopyDevices = new HashSet<>();
    // Native output delivery arrays remain borrowed until these thread-local copies finish.
    final Set<Integer> outputReadbackDevices = new LinkedHashSet<>();
    Thread outputReadbackThread;
    boolean migrationInputsBound;
    private boolean migrationCleanupPending;

    /** Maximum KV cache length for pre-allocation. When > 0 and CUDA graphs enabled,
     *  output slots for KV cache are pre-allocated at max size to keep addresses stable.
     *  Can be set programmatically via setMaxKvCacheLength() or via system property
     *  {@link ND4JSystemProperties#DSP_MAX_KV_CACHE_LENGTH}. */
    private int maxKvCacheLength = Integer.parseInt(
            System.getProperty(ND4JSystemProperties.DSP_MAX_KV_CACHE_LENGTH, "0"));

    /** True once max-allocation has been configured (done after the first execution step). */
    private boolean maxAllocationConfigured = false;

    /**
     * Whether KV max-allocation pinning succeeded for the current plan. When false, every
     * decode step allocates fresh full-length KV output buffers (unbounded pool growth on
     * architectures whose KV output names the legacy heuristic does not recognize).
     * Exposed for lifecycle tests and serving-side observability.
     */
    public boolean isMaxAllocationConfigured() {
        return maxAllocationConfigured;
    }

    public DynamicShapePlanExecutor(SameDiff sd, SessionMemMgr mmgr) {
        this.sd = sd;
        this.mmgr = mmgr;
    }

    /**
     * Initialize the executor for a specific plan.
     *
     * <p>IMPORTANT: This always clears the plan's per-slot shape caches, even if the same plan
     * is being reused. After a session reset, the cached DynamicShapePlan may contain stale
     * DataBuffer references in slot.cachedOutputShapes that point to freed GPU memory.
     * Using these stale references causes memory corruption ("double free or corruption (out)").</p>
     */
    public void initialize(DynamicShapePlan plan) {
        nativeExecLock.lock();
        int callerDevice = currentDeviceForTeardown();
        try {
        if (closed) throw new IllegalStateException("Cannot initialize a closed DSP executor");
        requireNoNativeBindings("initialize");
        invalidateCompletedExecution();
        if (migrationCleanupPending) cleanupFailedMigrations();
        ensureExecutionDevice();
        // ALWAYS clear shape caches to avoid stale DataBuffer references from previous sessions.
        plan.clearAllShapeCaches();

        if (currentPlan == plan) {
            // Same plan reused after resetSession() — clear cached external input state
            // to prevent stale arrays from the previous session being reused.
            // Without this, the fast-path in executeNative() would copy old
            // cachedInputArrays (e.g., old gather indices) into the new execution,
            // causing out-of-bounds errors on the gather (embedding lookup) op.
            cachedInputArrays = null;
            cachedInputOpaques = null;
            contextInputRefs = null;
            inputIsPlaceholder = null;
            placeholderIndices = null;
            cachedVariableTypeIndices = null;
            frozenControlInputIndices = null;
            frozenDerivedExternalInputIndices = null;
            // Release C++ GPU intermediates (planOwnedArrays_, CUDA graph workspaces,
            // replay handles, cuBLAS workspace) BEFORE nulling the Java handle.
            // The C++ plan is cache-owned and survives freeNativePlanHandle(), but its
            // intermediates hold gigabytes of GPU memory. Without this, vision encoder
            // intermediates (~3.6GB per frame) accumulate across resetSession() calls
            // and cause OOM during decoder graph capture.
            releaseGpuIntermediates();
            // Free native plan handle reference (skips C++ plan destruction since it's
            // cache-owned, but clears Java-side cached state).
            freeNativePlanHandle("SESSION_RESET");
            nativeExecutorFailed = false;
            // The plan stays in the graph's native plan cache, which keeps its frozen count
            // (hasFrozenPlans()) until the cache itself is destroyed.
            hadFrozenPlan = false;
            nativeExecutionDevice = -1;
            return;
        }

        // BYTE-IDENTICAL PLAN ADOPTION (one-shot fixed-buffer reuse lifecycle):
        // A NEW Java DynamicShapePlan object that serializes identically to the currently
        // compiled frozen plan is the SAME logical plan. Reaching here with a fresh object
        // used to take the PLAN_CHANGED teardown below, which destroys the native plan
        // (CUDA graphs + TAD pointers + graph context) that the retained generation state
        // still holds captured external-input addresses into — the next decode then failed
        // with CUDA_ERROR_INVALID_RESOURCE_HANDLE (r36 evidence: "Reusing cached fixed-buffer
        // state" at log 14125 immediately followed by "PLAN_DESTRUCTION reason='PLAN_CHANGED'
        // execCount=114 frozen=true" at 14133 → assignKernel failed [400]).
        // Adopt the incoming object instead and keep the native plan, its frozen phase,
        // cast caches, and pinned cache leases fully intact.
        if (currentPlan != plan && cachedSerializedPlan != null && nativePlanSource != null) {
            byte[] incomingBytes;
            try {
                incomingBytes = plan.serialize();
            } catch (Exception serializationFailure) {
                incomingBytes = null;
            }
            // The bytes name outputs by slot index only: a graph whose output was renamed
            // serializes identically, but results are keyed by the requested names.
            if (incomingBytes != null && incomingBytes.length == cachedSerializedPlan.length
                    && Arrays.equals(incomingBytes, cachedSerializedPlan)
                    && new ArrayList<>(plan.getRequestedOutputs())
                            .equals(new ArrayList<>(nativePlanSource.getRequestedOutputs()))) {
                log.info("initialize: PLAN_CHANGED suppressed — incoming plan is byte-identical to the "
                                + "compiled frozen plan (execCount={}, frozen={}); adopting Java object, "
                                + "keeping native handle and captured graph state",
                        lifecycleExecutionCount(), isShapesFrozen());
                currentPlan = plan;
                nativePlanSource = plan;
                // Clear only the pure-Java per-execution input metadata so stale arrays from
                // the previous generate cannot leak into the fast path — with cachedInputArrays
                // null, the next executeNative() takes the full input-resolution path, rebuilds
                // every cache, and ATOMICALLY swaps contextInputRefs after all wrappers are set
                // (the only safe replacement point while cachedOpContext stays alive).
                // contextInputRefs itself MUST be retained here: cachedOpContext still holds
                // raw NDArray* pointers into those C++ OpaqueNDArray wrappers, and nulling the
                // only strong refs would let the DeallocatorService free them while the native
                // context still references them — the exact UAF the atomic-swap contract
                // (line ~5018) exists to prevent.
                cachedInputArrays = null;
                cachedInputOpaques = null;
                inputIsPlaceholder = null;
                placeholderIndices = null;
                cachedVariableTypeIndices = null;
                frozenControlInputIndices = null;
                frozenDerivedExternalInputIndices = null;
                return;
            }
        }
        // Plan changed — flush old slot cache when switching plans
        closeSlotArrayCache();
        closeZeroCopyOutputCache();
        unbindNativeConstantReplicas();
        closeNativeConstantReplicaCache();
        currentPlan = plan;
        int totalSlots = plan.getTotalOutputSlots();
        outputSlots = new INDArray[totalSlots];
        externalInputs = new INDArray[plan.getExternalInputKeys().length];
        pendingClose = new ArrayList<>();
        slotArrayCache = new INDArray[totalSlots];
        // Capture hadFrozenPlan BEFORE freeNativePlanHandle clears Java state.
        // This history bit drives the frozen multi-plan switch gate in redispatchForCurrentShapes()
        // (line ~1645: isShapeChange && (native frozen state || hadFrozenPlan)).
        boolean wasPreviouslyFrozen = hadFrozenPlan;

        // FROZEN PLAN PARKING — the real implementation of the frozen multi-plan switch.
        // The prefill↔decode alternation used to destroy the outgoing frozen plan here
        // (freeNativePlanHandle unpinned its lease, so the C++ cache evicted the warm
        // native plan) and the next generate paid a full slot-by-slot re-warm (~23s/doc,
        // proc-011). Instead: if the outgoing plan is frozen with a live pinned lease,
        // PARK its Java identity and keep the native lease pinned; the incoming plan
        // compiles normally, and a later return to the parked plan restores identity
        // without recompilation (see compileNativePlan) and resumes frozen via the
        // C++ cache's O(1) warm-handle hit.
        boolean outgoingFrozen;
        try {
            outgoingFrozen = isShapesFrozen();
        } catch (Exception frozenProbeFailure) {
            outgoingFrozen = hadFrozenPlan;
        }
        boolean parkedFrozenOutgoing = outgoingFrozen
                && nativePlanHandle != null && !nativePlanHandle.isNull()
                && cachedSerializedPlan != null && nativePlanSource != null
                && pinnedPlanHandles.containsKey(nativePlanHandle.address())
                // Park ONLY the prefill plan: it is the one with the expensive slot-by-slot
                // warmup. The decode plan re-warms in a few seconds under CUDA_GRAPHS, so
                // releasing its intermediates on switch keeps single-plan peak memory at
                // prefill+weights — required for two-plan residency under reduced caps
                // (proc-043: both working sets resident exceeded the 85% cap).
                && isPrefillPlan(cachedSortedOutputs);
        if (parkedFrozenOutgoing) {
            long parkedHandleAddress = nativePlanHandle.address();
            int parkedSerializedBytes = cachedSerializedPlan.length;
            int parkedKey = Arrays.hashCode(cachedSerializedPlan);
            // Take an INDEPENDENT cache lease for the parked plan. Executor-level pins are
            // consumed by swap-path unpins and capacity ejection during the other plan's
            // generate (proc-022: parked handle was unpinned mid-decode → restore miss →
            // 23s re-warm). The independent lease guarantees cache residency across all of
            // that; nothing executor-side releases it except restore adoption and teardown.
            boolean independentLease = false;
            Pointer parkCache = nativePlanCacheHandle;
            NativeOps parkOps = NativeOpsHolder.getInstance().getDeviceNativeOps();
            try {
                if (parkCache != null && !parkCache.isNull()) {
                    independentLease = parkOps.retainNativePlan(parkCache, nativePlanHandle) != 0;
                }
            } catch (Exception retainFailure) {
                log.warn("parked-plan retainNativePlan failed for 0x{}: {} — falling back to "
                                + "executor-pin retention (may be unpinned by the other plan's generate)",
                        Long.toHexString(parkedHandleAddress), retainFailure.getMessage());
            }
            if (independentLease) {
                // Residency is now the independent lease's job. It replaces the executor's
                // dispatch lease, so return that one, then remove executor-level bookkeeping
                // so swap-path unpins, capacity ejection, and the freeNativePlanHandle release
                // loop cannot touch the parked handle. If the return fails, the bookkeeping
                // stays and teardown releases the executor lease.
                boolean executorLeaseReturned = false;
                try {
                    parkOps.unpinNativePlan(parkCache, nativePlanHandle);
                    executorLeaseReturned = true;
                } catch (Exception unpinFailure) {
                    log.warn("parked-plan executor lease release failed for 0x{}: {} — teardown releases it",
                            Long.toHexString(parkedHandleAddress), unpinFailure.getMessage());
                }
                if (executorLeaseReturned) {
                    pinnedPlanHandles.remove(parkedHandleAddress);
                    pinnedPlanHandlesByIdentity.entrySet().removeIf(
                            e -> e.getValue() != null && e.getValue().longValue() == parkedHandleAddress);
                    pinnedLeaseLastUseNanos.keySet().retainAll(pinnedPlanHandlesByIdentity.keySet());
                    pinnedLeaseEstimatedBytes.keySet().retainAll(pinnedPlanHandlesByIdentity.keySet());
                    configuredHandleAddresses.remove(parkedHandleAddress);
                    mutableExternalInputsConfiguredHandleAddresses.remove(parkedHandleAddress);
                }
            }
            // A record already under this key (a restore rejected for a mode change, or a
            // hash collision) holds its own lease; replacing it must release that lease.
            RetainedFrozenPlan displaced = retainedFrozenPlans.put(parkedKey,
                    new RetainedFrozenPlan(cachedSerializedPlan, nativePlanHandle, parkCache, independentLease,
                            cachedSortedOutputs, cachedPhKeys, configuredGraphExecutionMode));
            releaseRetainedFrozenPlan(displaced);
            while (retainedFrozenPlans.size() > RETAINED_FROZEN_PLAN_LIMIT) {
                Integer evictKey = retainedFrozenPlans.keySet().iterator().next();
                releaseRetainedFrozenPlan(retainedFrozenPlans.remove(evictKey));
            }
            // Keep: nativePlanCacheHandle, the other executor leases (and this plan's own
            // lease when no independent lease replaced it), cachedOpContext +
            // contextInputRefs (shared across plan swaps; only executeNative() may
            // atomically replace the refs), retainedExternalInputsByPlanHandle,
            // frozenRecordedCache.
            //
            // The independentLease bookkeeping removal already ran above, before this
            // plan was stored into retainedFrozenPlans and before eviction — do not repeat
            // it here. Running it a second time would be a harmless no-op (Map.remove on
            // an absent key), but it would leave the removal logic living in two places.
            // Drop only the CURRENT identity + per-execution input caches so the next
            // executeNative() compiles-or-restores for the incoming plan.
            nativePlanHandle = null;
            nativePlanSource = null;
            cachedSerializedPlan = null;
            cachedSortedOutputs = null;
            cachedPhKeys = null;
            observedLifecycleSnapshot = DspLifecycleSnapshot.unavailable();
            observedLifecycleHandleAddress = 0L;
            cachedInputArrays = null;
            cachedInputOpaques = null;
            inputIsPlaceholder = null;
            placeholderIndices = null;
            cachedVariableTypeIndices = null;
            frozenControlInputIndices = null;
            frozenDerivedExternalInputIndices = null;
            frozenExtInputsWorkingCopy = null;
            frozenExtBufferSnapshot = null;
            frozenExtShapeSnapshot = null;
            frozenOutputsInitialized = false;
            frozenCallCount = 0;
            log.info("initialize: PLAN_CHANGED — parked frozen plan with lease pinned "
                            + "(handle=0x{}, serializedBytes={}, retained={})",
                    Long.toHexString(parkedHandleAddress), parkedSerializedBytes,
                    retainedFrozenPlans.size());
        } else {
            // Outgoing plan is NOT being parked (this is the decode switch).
            // DO NOT passivate/release the decode plan's GPU arrays. The nested
            // autoregressive_decode loop retains committed-state pointers (static KV
            // scatter tables, staging addresses) across invocations; releasing them
            // invalidates those pointers and the next decode dies with
            // rebound_transfer cudaError=1 (proc-076: passivation freed 1556 arrays,
            // decode plan recompiled fresh, warmup OK, nested loop still hit stale
            // staging). Decode-plan arrays are LIVE for the model's lifetime — two
            // full plans resident is a REQUIREMENT of the native decode contract.
            freeNativePlanHandle("PLAN_CHANGED");
        }
        // Parked or not, the outgoing plan stays in the graph's native plan cache, which keeps
        // its frozen count (hasFrozenPlans()) until the cache itself is destroyed.
        nativeExecutorFailed = false;
        // FROZEN→FROZEN MULTI-PLAN SWITCH: if the outgoing plan was ever frozen, preserve
        // hadFrozenPlan so that redispatchForCurrentShapes() takes the frozen
        // multi-plan switch path (gate at ~line 1645). That path calls
        // setPlanShapesFrozen(newHandle, true) on the incoming plan's C++ handle, which
        // starts it in SHAPES_FROZEN phase — skipping SLOT_BY_SLOT warmup and therefore
        // skipping platformClearCastCache(). Without this, platformClearCastCache() frees
        // the FP32 cast buffers that the outgoing frozen plan's CUDA graph baked as device
        // addresses; when the outgoing plan's composite-replay resumes, cuBLAS reads the
        // freed address and produces NaN (test39_RmsNormLinearFp16AfterPlanSwap).
        //
        // FRESH PLAN PATH: if wasPreviouslyFrozen is false (first-ever compile, no prior
        // freeze), hadFrozenPlan resets to false normally, preserving the standard
        // warmup path for genuinely new plans.
        if (wasPreviouslyFrozen) {
            // Preserve frozen-plan history: the incoming plan will be started frozen by
            // redispatchForCurrentShapes(). hadFrozenPlan stays true so the gate at ~1645
            // fires on the very next redispatch call.
            hadFrozenPlan = true;
            log.info("initialize: PLAN_CHANGED from frozen plan — preserving native frozen " +
                    "so redispatch takes the frozen multi-plan switch path (preserves cast cache)");
        } else {
            // Genuinely new plan (never frozen before): reset frozen flags so the incoming
            // plan starts with a clean SLOT_BY_SLOT warmup, exactly as before.
            hadFrozenPlan = false;
        }

        // Cache device count once.
        try {
            NativeOps nativeOps = NativeOpsHolder.getInstance().getDeviceNativeOps();
            cachedNumDevices = nativeOps.getAvailableDevices();
        } catch (Exception e) {
            cachedNumDevices = 1;
        }
        } finally {
            restoreCallerDeviceAfterTeardown(callerDevice);
            nativeExecLock.unlock();
        }
    }

    private int closeOwnedArrays(Iterable<INDArray> arrays, boolean makeCloseable) {
        if (arrays == null) {
            return 0;
        }

        IdentityHashMap<DataBuffer, Boolean> uniqueBuffers = new IdentityHashMap<>();
        for (INDArray arr : arrays) {
            if (arr == null) {
                continue;
            }

            try {
                arr.clearOpaqueNDArray();
            } catch (Exception ignored) {
                // Best-effort cleanup only.
            }

            if (makeCloseable && !arr.closeable()) {
                try {
                    arr.setCloseable(true);
                } catch (Exception ignored) {
                    // Best-effort cleanup only.
                }
            }

            DataBuffer buf = arr.data();
            if (buf != null && !buf.wasClosed()) {
                uniqueBuffers.put(buf, Boolean.TRUE);
            }
        }

        int closed = 0;
        for (DataBuffer buf : uniqueBuffers.keySet()) {
            if (buf == null || buf.wasClosed()) {
                continue;
            }

            // Zero-copy outputs of VIEW chains share the CURRENT external
            // input's DataBuffer (the output IS a view over the input).
            // Force-closing it here kills the plan's installed view slots over
            // that same buffer — the native side then reads a closed parent
            // (isValid()=false -> getSlotOutput length-0 -> "null output slots
            // in REPLAYING phase", longViewChain/EMULATED_REPLAY, task #52).
            // Protected externals are never ours to close, shared or not.
            if (isProtectedExternalBuffer(buf)) {
                continue;
            }

            if (buf.isConstant() && !buf.isAttached()) {
                try {
                    buf.setConstant(false);
                } catch (Exception ignored) {
                    // Best-effort cleanup only.
                }
            }

            if (buf.closeable()) {
                try {
                    buf.close();
                    closed++;
                } catch (Exception ignored) {
                    // Best-effort cleanup only.
                }
            }
        }

        return closed;
    }

    private boolean isCurrentExternalInputBuffer(DataBuffer buf) {
        if (buf == null || externalInputs == null) {
            return false;
        }

        for (INDArray input : externalInputs) {
            if (input == null || input.wasClosed()) {
                continue;
            }

            DataBuffer inputBuf = input.data();
            if (inputBuf == buf) {
                return true;
            }
        }

        return false;
    }

    private boolean isProtectedExternalBuffer(DataBuffer buf) {
        if (isBindingInputBuffer(buf)) return true;
        if (isCurrentExternalInputBuffer(buf)) return true;
        if (protectedConstantBuffers != null && protectedConstantBuffers.containsKey(buf)) return true;
        for (Map<String, INDArray> replicas : nativeMutableReplicaCaches.values()) {
            for (INDArray replica : replicas.values()) {
                if (isArrayLive(replica) && replica.data() == buf) return true;
            }
        }
        return false;
    }

    /**
     * Single authoritative check: is this array's data accessible for GPU execution?
     * Checks Java DataBuffer, OpaqueDataBuffer pointer, and wasClosed flag in one place.
     * Empty arrays (shape=[], data=null) are always considered live — they have no
     * DataBuffer by design (Nd4j.empty() creates arrays with null data).
     */
    public static boolean isArrayLive(INDArray arr) {
        if (arr == null || arr.wasClosed()) return false;
        if (arr.isEmpty()) return true;
        DataBuffer db = arr.data();
        if (db == null || db.wasClosed()) return false;
        OpaqueDataBuffer odb = db.opaqueBuffer();
        return odb != null && !odb.isNull();
    }

    private int closeReplicaCache(Map<Integer, INDArray> cache) {
        if (cache == null || cache.isEmpty()) {
            return 0;
        }

        int closed = closeOwnedArrays(cache.values(), true);
        cache.clear();
        return closed;
    }

    private INDArray refreshMutableReplica(NativeOps nativeOps, String inputName,
                                           INDArray source, int numDevices) {
        Map<String, INDArray> replicas = nativeMutableReplicaCaches.computeIfAbsent(
                nativePlanHandle.address(), ignored -> new HashMap<>());
        INDArray replica = replicas.get(inputName);
        if (replica == null) {
            try (MemoryWorkspace ws = Nd4j.getMemoryManager().scopeOutOfWorkspaces()) {
                replica = Nd4j.createUninitialized(source.dataType(), source.shape(), source.ordering());
            }
            // Publish ownership before copying: an exception must not orphan the allocation.
            replicas.put(inputName, replica);
            pendingMutableReplicaNames.add(inputName);
            PlanLeaseKey lease = leaseIdentityForHandle(nativePlanHandle);
            if (lease != null) pinnedLeaseEstimatedBytes.merge(lease,
                    replica.length() * replica.dataType().width(), Long::sum);
        } else if (!isArrayLive(replica) || replica.isView() || replica.offset() != 0
                || !Shape.hasDefaultStridesForShape(replica)
                || replica.dataType() != source.dataType() || replica.ordering() != source.ordering()
                || !Arrays.equals(replica.shape(), source.shape())) {
            // Shape info (including dtype/order/strides) is part of native dispatch identity.
            // Replacing storage inside this lease could free a graph-baked address.
            throw new IllegalStateException("Mutable migration input '" + inputName
                    + "' changed storage contract without a native plan lease change");
        }

        DeviceMemoryManager devices = DeviceMemoryManager.getInstance();
        Throwable failure = null;
        try {
            int sourceDevice = resolveArrayDevice(source, numDevices, nativeExecutionDevice);
            migrationCopyDevices.add(sourceDevice);
            devices.switchDevice(sourceDevice, "DSP.refreshMutableReplica", "prepare-source");
            INDArray packedSource = source;
            if (source.isView() || source.offset() != 0 || !Shape.hasDefaultStridesForShape(source)) {
                // Raw DataBuffer copies do not understand strides or array offsets. Materialize
                // on the source device, outside workspaces, and retain through async readback.
                try (MemoryWorkspace ws = Nd4j.getMemoryManager().scopeOutOfWorkspaces()) {
                    packedSource = source.dup(source.ordering());
                }
                retiredMigrationArrays.add(packedSource);
                migrationCopyDevices.add(resolveArrayDevice(packedSource, numDevices, sourceDevice));
            }
            nativeOps.dbSyncToSpecial(packedSource.data().opaqueBuffer());
            // Native pre-replay may have moved the destination to a secondary device.
            // Allocation affinity is NOT authoritative. copyBuffer uses the destination
            // LC stream and write events, like frozen output readback; pre-replay orders
            // LC work before consumption rather than using the now-invalid primary stream.
            int replicaDevice = resolveArrayDevice(replica, numDevices, nativeExecutionDevice);
            migrationCopyDevices.add(replicaDevice);
            devices.switchDevice(replicaDevice, "DSP.refreshMutableReplica", "refresh-owned-destination");
            nativeOps.copyBuffer(replica.data().opaqueBuffer(), replica.length(),
                    packedSource.data().opaqueBuffer(), 0, 0);
            return replica;
        } catch (RuntimeException | Error t) {
            failure = t;
            throw t;
        } finally {
            try {
                devices.switchDevice(nativeExecutionDevice, "DSP.refreshMutableReplica", "restore-plan-device");
            } catch (RuntimeException | Error restoreFailure) {
                if (failure == null) throw restoreFailure;
                failure.addSuppressed(restoreFailure);
            }
        }
    }

    /**
     * Copy a cross-device constant external into a new plan-device replica, the same way a
     * mutable replica is refreshed: strided or offset sources are packed on their own device,
     * and copyBuffer runs on the plan device's LC stream. That copy waits on the source's
     * write event, syncs a host-only source and records the replica's write event, and the
     * DSP stream waits on the LC stream at dispatch entry. The packed source (and, for a failed
     * call, the destination) stays retired until readback or failed-call completion commits.
     */
    private INDArray migrateConstantReplica(NativeOps nativeOps, INDArray source, int sourceDevice,
                                            int numDevices) {
        DeviceMemoryManager devices = DeviceMemoryManager.getInstance();
        Throwable failure = null;
        INDArray migrated = null;
        try {
            migrationCopyDevices.add(sourceDevice);
            devices.switchDevice(sourceDevice, "DSP.migrateConstantReplica", "prepare-source");
            INDArray packedSource = source;
            if (source.isView() || source.offset() != 0 || !Shape.hasDefaultStridesForShape(source)) {
                // Raw DataBuffer copies do not understand strides or array offsets.
                try (MemoryWorkspace ws = Nd4j.getMemoryManager().scopeOutOfWorkspaces()) {
                    packedSource = source.dup(source.ordering());
                }
                retiredMigrationArrays.add(packedSource);
                migrationCopyDevices.add(resolveArrayDevice(packedSource, numDevices, sourceDevice));
            }
            nativeOps.dbSyncToSpecial(packedSource.data().opaqueBuffer());
            migrationCopyDevices.add(nativeExecutionDevice);
            devices.switchDevice(nativeExecutionDevice, "DSP.migrateConstantReplica", "bind-destination");
            try (MemoryWorkspace ws = Nd4j.getMemoryManager().scopeOutOfWorkspaces()) {
                migrated = Nd4j.createUninitialized(source.dataType(), source.shape(), source.ordering());
            }
            nativeOps.copyBuffer(migrated.data().opaqueBuffer(), migrated.length(),
                    packedSource.data().opaqueBuffer(), 0, 0);
            return migrated;
        } catch (RuntimeException | Error t) {
            failure = t;
            throw t;
        } finally {
            try {
                devices.switchDevice(nativeExecutionDevice, "DSP.migrateConstantReplica", "restore-plan-device");
            } catch (RuntimeException | Error restoreFailure) {
                if (failure != null) {
                    failure.addSuppressed(restoreFailure);
                } else {
                    failure = restoreFailure;
                    throw restoreFailure;
                }
            } finally {
                // An enqueued copy may still write a failed call's destination.
                if (failure != null && migrated != null) retiredMigrationArrays.add(migrated);
            }
        }
    }

    /** Unpin alone leaves replay state alive. Drain/release native borrowers and detach the
     * Java context BEFORE freeing our copies, while the lease still protects the handle. */
    private int releaseCopiedNativeResources(NativeOps nativeOps, Pointer handle) {
        if (hasNativeBinding(handle.address())) {
            throw new IllegalStateException("Cannot release resources of a bound native plan");
        }
        // Both executor readback paths return independently allocated Java
        // destinations. Drain their existing completion boundary before native
        // producer retirement; caller-held Java results remain untouched.
        completeOutputReadbacks();
        detachMigrationContext(nativeOps);
        return nativeOps.releaseGpuIntermediatesAfterOutputCopy(handle);
    }

    private void prepareMutableReplicaRelease(NativeOps nativeOps, Pointer handle) {
        if (handle != null && nativeMutableReplicaCaches.containsKey(handle.address())) {
            releaseCopiedNativeResources(nativeOps, handle);
            if (nativePlanHandle != null && nativePlanHandle.address() == handle.address()) {
                resetReleasedMigrationPlanState();
            }
            detachMigrationContext(nativeOps);
            closeMutableReplicas(handle, null);
        }
    }

    private void resetReleasedMigrationPlanState() {
        observedLifecycleSnapshot = DspLifecycleSnapshot.unavailable();
        observedLifecycleHandleAddress = 0L;
        frozenCallCount = 0;
        frozenExtBufferSnapshot = null;
        frozenExtShapeSnapshot = null;
        frozenOutputsInitialized = false;
        maxAllocationConfigured = false;
    }

    private void detachMigrationContext(NativeOps nativeOps) {
        if (cachedOpContext != null) {
            nativeOps.deleteGraphContext(cachedOpContext);
            cachedOpContext = null;
        }
        cachedInputArrays = null;
        cachedInputOpaques = null;
        frozenExtInputsWorkingCopy = null;
        // Keep exact wrappers for OTHER still-pinned plans alive until the next full
        // context population replaces them. Deleting a context does not own its inputs.
    }

    /** Close only explicit owned destinations. Keep ownership/cost on any failed close so
     * admission cannot count unfreed bytes as headroom, and teardown can retry. */
    private void closeMutableReplicas(Pointer handle, Set<String> names) {
        if (hasNativeBinding(handle.address())) {
            throw new IllegalStateException("Cannot retire replicas of a bound native plan");
        }
        Map<String, INDArray> replicas = nativeMutableReplicaCaches.get(handle.address());
        if (replicas == null) return;
        for (Map.Entry<String, INDArray> entry : replicas.entrySet()) {
            if ((names == null || names.contains(entry.getKey())) && isBindingInputBuffer(entry.getValue().data())) {
                throw new IllegalStateException("Cannot retire captured replica storage");
            }
        }
        PlanLeaseKey lease = leaseIdentityForHandle(handle);
        for (Iterator<Map.Entry<String, INDArray>> it = replicas.entrySet().iterator(); it.hasNext();) {
            Map.Entry<String, INDArray> entry = it.next();
            if (names != null && !names.contains(entry.getKey())) continue;
            INDArray owned = entry.getValue();
            long bytes = owned.length() * owned.dataType().width();
            closeMigrationArray(owned);
            it.remove();
            if (lease != null) pinnedLeaseEstimatedBytes.computeIfPresent(lease,
                    (key, cost) -> Math.max(0L, cost - bytes));
            if (externalInputs != null) {
                for (int i = 0; i < externalInputs.length; i++) {
                    if (externalInputs[i] == owned) externalInputs[i] = null;
                }
            }
            INDArray[] retained = retainedExternalInputsByPlanHandle.get(handle.address());
            if (retained != null) {
                for (int i = 0; i < retained.length; i++) {
                    if (retained[i] == owned) retained[i] = null;
                }
            }
        }
        if (replicas.isEmpty()) nativeMutableReplicaCaches.remove(handle.address());
    }

    private boolean isBindingInputBuffer(DataBuffer buffer) {
        if (buffer == null) return false;
        for (NativeExecutionBinding binding : nativeExecutionBindings) {
            for (INDArray input : binding.inputs) {
                if (input != null && input.data() == buffer) return true;
            }
        }
        return false;
    }

    private void closeMigrationArray(INDArray owned) {
        if (isBindingInputBuffer(owned.data())) {
            throw new IllegalStateException("Cannot retire a captured native input owner");
        }
        DataBuffer buffer = owned.data();
        owned.clearOpaqueNDArray();
        if (buffer != null && !buffer.wasClosed()) {
            if (buffer.isConstant()) buffer.setConstant(false);
            buffer.close();
        }
    }

    /** Only after successful readback, or explicit completion of failed-call copies. */
    private void closeRetiredMigrationArrays() {
        for (Iterator<INDArray> it = retiredMigrationArrays.iterator(); it.hasNext();) {
            INDArray retired = it.next();
            if (isBindingInputBuffer(retired.data())) continue;
            closeMigrationArray(retired);
            it.remove();
        }
    }

    private void beginOutputReadback(INDArray destination) {
        if (outputReadbackThread != null && outputReadbackThread != Thread.currentThread()) {
            throw new IllegalStateException("Pending output readback must complete on its issuing thread");
        }
        DeviceMemoryManager devices = DeviceMemoryManager.getInstance();
        int device = resolveArrayDevice(destination, Nd4j.getAffinityManager().getNumberOfDevices(),
                nativeExecutionDevice);
        if (!outputReadbackDevices.isEmpty() && !outputReadbackDevices.contains(device)) {
            completeOutputReadbacks();
        }
        // Bind before copyBuffer: its destination-device switch otherwise uses a
        // per-thread CUDA stream which commit() on the caller's LC does not drain.
        devices.switchDevice(device, "DSP.outputReadback", "bind-destination");
        outputReadbackThread = Thread.currentThread();
        outputReadbackDevices.add(device);
    }

    private void completeOutputReadbacks() {
        if (outputReadbackThread == null) return;
        if (outputReadbackThread != Thread.currentThread()) {
            throw new IllegalStateException("Pending output readback must complete on its issuing thread before release");
        }
        DeviceMemoryManager devices = DeviceMemoryManager.getInstance();
        int originalDevice = devices.getCurrentDeviceId();
        Throwable failure = null;
        try {
            NativeOps nativeOps = NativeOpsHolder.getInstance().getDeviceNativeOps();
            for (int device : outputReadbackDevices) {
                devices.switchDevice(device, "DSP.outputReadback", "complete-copy");
                Nd4j.getExecutioner().commit();
                // commit() throws when the stream wait fails; an error an earlier call left on the error
                // reference is still caught here. Retain both sides of the copy until completion is proven.
                if (nativeOps.lastErrorCode() != 0) {
                    throw new IllegalStateException("Output readback completion failed: " + nativeOps.lastErrorMessage());
                }
            }
            outputReadbackDevices.clear();
            outputReadbackThread = null;
        } catch (RuntimeException | Error t) {
            failure = t;
            throw t;
        } finally {
            try {
                devices.switchDevice(originalDevice, "DSP.outputReadback", "restore-device");
            } catch (RuntimeException | Error restoreFailure) {
                if (failure == null) throw restoreFailure;
                failure.addSuppressed(restoreFailure);
            }
        }
    }

    private void cleanupFailedMigrations() {
        // Complete on the issuing thread under nativeExecLock before retiring native
        // delivery or Java destination storage. Failed completion retains ownership.
        completeOutputReadbacks();
        DeviceMemoryManager devices = DeviceMemoryManager.getInstance();
        int originalDevice = devices.getCurrentDeviceId();
        Throwable failure = null;
        try {
            // copyBuffer/packing use source and destination LaunchContexts, not necessarily
            // the plan stream. This barrier is failure-only; successful readback already commits.
            for (int device : migrationCopyDevices) {
                devices.switchDevice(device, "DSP.cleanupFailedMigrations", "complete-copy");
                Nd4j.getExecutioner().commit();
            }
            if (!pendingMutableReplicaNames.isEmpty()) {
                devices.switchDevice(nativeExecutionDevice, "DSP.cleanupFailedMigrations", "release-plan-borrowers");
                NativeOps nativeOps = NativeOpsHolder.getInstance().getDeviceNativeOps();
                if (migrationInputsBound) {
                    releaseCopiedNativeResources(nativeOps, nativePlanHandle);
                    resetReleasedMigrationPlanState();
                    // As on a frozen multi-plan switch, retain the frozen entry policy:
                    // cold warmup must not clear cast caches borrowed by OTHER pinned graphs.
                    if (hadFrozenPlan) nativeOps.setPlanShapesFrozen(nativePlanHandle, true);
                }
                detachMigrationContext(nativeOps);
                // Earlier successful calls' graph-baked destinations remain owned and live.
                // Only this failed call's new destinations are rolled back.
                closeMutableReplicas(nativePlanHandle, pendingMutableReplicaNames);
            }
            closeRetiredMigrationArrays();
            pendingMutableReplicaNames.clear();
            migrationCopyDevices.clear();
            migrationInputsBound = false;
            migrationCleanupPending = false;
        } catch (RuntimeException | Error t) {
            failure = t;
            throw t;
        } finally {
            try {
                devices.switchDevice(originalDevice, "DSP.cleanupFailedMigrations", "restore-device");
            } catch (RuntimeException | Error restoreFailure) {
                if (failure == null) throw restoreFailure;
                failure.addSuppressed(restoreFailure);
            }
        }
    }

    private int closeNativeConstantReplicaCache() {
        requireNoNativeBindings("constant replica retirement");
        // Unregister replicas from leak detector before closing
        ReplicaLeakDetector replicaDetector = null;
        try {
            replicaDetector = Nd4j.framework.device().replicaLeaks();
        } catch (Exception e) {
            // Subsystem may not be initialized
        }
        
        if (replicaDetector != null && nativeConstantReplicaCache != null) {
            for (Map.Entry<Integer, INDArray> entry : nativeConstantReplicaCache.entrySet()) {
                INDArray replica = entry.getValue();
                if (replica != null && !replica.wasClosed()) {
                    replicaDetector.unregisterReplica(replica.getId());
                }
            }
        }
        
        int closed = closeReplicaCache(nativeConstantReplicaCache);
        nativeConstantReplicaCache = null;
        nativeConstantReplicaSources = null;
        return closed;
    }

    /**
     * Drop the current and retained external-input references to the constant replicas. While
     * an input still names a replica its buffer counts as a protected caller input, so the
     * replica close skips it and the cache drops it unfreed. The replicas are this executor's
     * own copies; the next full input resolution migrates and binds fresh ones.
     */
    private void unbindNativeConstantReplicas() {
        if (nativeConstantReplicaCache == null) return;
        for (INDArray replica : nativeConstantReplicaCache.values()) {
            if (replica == null) continue;
            if (externalInputs != null) {
                for (int i = 0; i < externalInputs.length; i++) {
                    if (externalInputs[i] == replica) externalInputs[i] = null;
                }
            }
            for (INDArray[] retained : retainedExternalInputsByPlanHandle.values()) {
                if (retained == null) continue;
                for (int i = 0; i < retained.length; i++) {
                    if (retained[i] == replica) retained[i] = null;
                }
            }
        }
    }

    /**
     * Clear replica caches to release GPU memory without destroying the compiled plan.
     * Call between pages/sessions to free cross-device constant copies while keeping
     * the native plan handle intact (avoiding expensive recompilation).
     * The replicas will be re-created on the next execution via lazy migration.
     */
    public void clearReplicaCaches() {
        nativeExecLock.lock();
        int callerDevice = currentDeviceForTeardown();
        try {
            requireNoNativeBindings("clearReplicaCaches");
            invalidateCompletedExecution();
            ensureExecutionDevice();
            // Mutable replicas remain owned by their live plan leases: clearing them here
            // would invalidate native baked aliases. Lease retirement/close releases them.
            unbindNativeConstantReplicas();
            int nativeClosed = closeNativeConstantReplicaCache();
            if (nativeClosed > 0) {
                log.info("DSP clearReplicaCaches: freed {} native replicas", nativeClosed);
            }
            // Drop the frozen input caches rather than emptying them: the fast path skips
            // null entries, so the cleared constants would never be re-migrated or rebound
            // and the native context would keep the closed replicas. Without the caches the
            // next call resolves every input, migrates fresh replicas and rebinds them all.
            cachedInputArrays = null;
            cachedInputOpaques = null;
            frozenExtInputsWorkingCopy = null;
            // Keep nativeExecutionDevice: the retained native plan and its streams are
            // device-specific. Replicas are lazily recreated on that same device.
            frozenOutputsInitialized = false;
            frozenCallCount = 0;
        } finally {
            restoreCallerDeviceAfterTeardown(callerDevice);
            nativeExecLock.unlock();
        }
    }

    int closeZeroCopyOutputCache() {
        completeOutputReadbacks();
        int closed = 0;
        if (zeroCopyOutputStaging != null) {
            closed += closeOwnedArrays(zeroCopyOutputStaging.values(), true);
            zeroCopyOutputStaging = null;
        }
        if (zeroCopyOutputCache == null || zeroCopyOutputCache.isEmpty()) {
            zeroCopyOutputCache = null;
            return closed;
        }

        closed += closeOwnedArrays(zeroCopyOutputCache.values(), true);
        zeroCopyOutputCache.clear();
        zeroCopyOutputCache = null;
        return closed;
    }

    /**
     * Collect DataBuffers from the model's constants and variables that must NOT be
     * force-closed during ArrayCacheMemoryMgr cleanup. Without this, "constant-poisoned"
     * intermediates that happen to share DataBuffers with model weights get force-closed,
     * leaving the native DSP plan with stale pointers and preventing CUDA graph replay.
     */
    /**
     * Return all resident copies of {@code var} without triggering DeviceLocalNDArray lazy
     * cross-device replication onto the calling thread's device.
     */
    private List<INDArray> peekAllVariableCopies(SDVariable var) {
        if (var == null) return Collections.emptyList();
        SameDiff owner = var.getSameDiff();
        if (owner != null) {
            ArrayHolder holder = null;
            if (var.getVariableType() == VariableType.CONSTANT) {
                holder = owner.getConstantArrays();
            } else if (var.getVariableType() == VariableType.VARIABLE) {
                holder = owner.getVariablesArrays();
            }
            if (holder != null && holder.hasArray(var.name())) {
                List<INDArray> copies = holder.peekAllCopies(var.name());
                if (copies != null && !copies.isEmpty()) {
                    return copies;
                }
            }
        }
        INDArray arr = var.getArr();
        return arr == null ? Collections.emptyList() : Collections.singletonList(arr);
    }

    /**
     * Resolve a variable's resident array WITHOUT triggering DeviceLocalNDArray lazy cross-device
     * replication onto the calling thread's device. Prefers an already-resident copy on the
     * current thread's device if one exists; otherwise returns the variable's existing copy on
     * its owning device so DSP's own multi-device placement and replica cache remain authoritative.
     */
    private INDArray peekVariableArray(SDVariable var) {
        if (var == null) return null;
        SameDiff owner = var.getSameDiff();
        if (owner != null) {
            ArrayHolder holder = null;
            if (var.getVariableType() == VariableType.CONSTANT) {
                holder = owner.getConstantArrays();
            } else if (var.getVariableType() == VariableType.VARIABLE) {
                holder = owner.getVariablesArrays();
            }
            if (holder != null && holder.hasArray(var.name())) {
                List<INDArray> copies = holder.peekAllCopies(var.name());
                if (copies != null && !copies.isEmpty()) {
                    if (copies.size() == 1) {
                        return copies.get(0);
                    }
                    int currentDev = Nd4j.getAffinityManager().getDeviceForCurrentThread();
                    for (INDArray copy : copies) {
                        if (copy != null && !copy.wasClosed()) {
                            Integer copyDev = Nd4j.getAffinityManager().getDeviceForArray(copy);
                            if (copyDev != null && copyDev == currentDev) {
                                return copy;
                            }
                        }
                    }
                    return copies.get(0);
                }
            }
        }
        return var.getArr();
    }

    private IdentityHashMap<DataBuffer, Boolean> collectProtectedModelBuffers() {
        IdentityHashMap<DataBuffer, Boolean> protectedBuffers = new IdentityHashMap<>();
        for (NativeExecutionBinding binding : nativeExecutionBindings) {
            collectLiveInputBuffers(binding.inputs, protectedBuffers);
        }
        if (sd == null) return protectedBuffers;
        for (SDVariable variable : sd.variables()) {
            if (variable == null) continue;
            VariableType type = variable.getVariableType();
            if (type != VariableType.CONSTANT && type != VariableType.VARIABLE) continue;
            for (INDArray arr : peekAllVariableCopies(variable)) {
                if (arr != null && !arr.wasClosed() && arr.data() != null) {
                    protectedBuffers.put(arr.data(), Boolean.TRUE);
                }
            }
        }
        // Also include DataBuffers captured at compile time — these may no longer
        // be reachable via sd.variables() if the variable's array was swapped.
        if (protectedConstantBuffers != null) {
            protectedBuffers.putAll(protectedConstantBuffers);
        }
        return protectedBuffers;
    }

    private static final int DIRECT_SLOT_MAPPING_OFFSET = 2;

    private static int encodeDirectOutputSlot(int slotIdx) {
        return -(slotIdx + DIRECT_SLOT_MAPPING_OFFSET);
    }

    private static int findExternalInputIndex(String[] extKeys, String inputName) {
        for (int i = 0; i < extKeys.length; i++) {
            if (extKeys[i].equals(inputName)) {
                return i;
            }
        }
        return -1;
    }

    /**
     * Resolve the SameDiff variable for a plan external input by name, consulting the
     * plan's {@code externalInputOwners} map first: a sub-function constant/variable
     * spliced in by invoke inlining ({@link DynamicShapePlanCompiler}) is owned by the
     * invoked function's own SameDiff instance, not this executor's {@link #sd}. Looking
     * it up against the wrong instance would miss updates made through the owning
     * instance's own variable (e.g. a later {@code setArray} on the sub-function) and
     * silently serve a stale or missing value instead.
     */
    private SDVariable resolveExternalVariable(DynamicShapePlan planRef, String key) {
        if (planRef != null) {
            Map<String, SameDiff> owners = planRef.getExternalInputOwners();
            if (owners != null && !owners.isEmpty()) {
                SameDiff owner = owners.get(key);
                if (owner != null) {
                    // `key` is the splice-time "__invoke$<seq>$..." name DynamicShapePlanCompiler
                    // assigned when inlining the invoke that owns this name -- that renaming only
                    // ever happens in the compiler's/executor's own bookkeeping (this owners map,
                    // ExecutionNode input/output lists); it never touches `owner`'s own SameDiff
                    // variable map, which still only knows the bare, un-prefixed name. Looking it
                    // up by the prefixed key here always missed, silently returning null and
                    // routing every renamed sub-function VARIABLE/CONSTANT through the "missing
                    // external input" RuntimeException below instead of resolving it.
                    return owner.getVariable(DynamicShapePlanCompiler.stripInvokePrefix(key));
                }
            }
        }
        return sd.getVariable(key);
    }

    private static boolean isSmallIntegralControlArray(INDArray arr) {
        if (arr == null || arr.isEmpty()) {
            return false;
        }
        DataType dt = arr.dataType();
        if (dt != DataType.INT32 && dt != DataType.INT64 && dt != DataType.BOOL) {
            return false;
        }
        long len = arr.length();
        return len > 0 && len <= 32;
    }

    private boolean isDerivedExternalInput(String varName) {
        if (sd == null || varName == null) {
            return false;
        }
        Variable meta = sd.getVariables().get(varName);
        if (meta == null) {
            return false;
        }
        String outputOfOp = meta.getOutputOfOp();
        return outputOfOp != null && !outputOfOp.isEmpty();
    }

    private INDArray resolveCanonicalExternalInput(DynamicShapePlan planRef, String varName,
                                                   Map<String, INDArray> placeholderArrays) {
        if (varName == null) {
            return null;
        }
        if (placeholderArrays != null) {
            INDArray placeholder = placeholderArrays.get(varName);
            if (placeholder != null) {
                return detachIfWorkspaceBacked(placeholder, varName);
            }
        }
        if (sd == null) {
            return null;
        }
        SDVariable var = resolveExternalVariable(planRef, varName);
        return var != null ? detachIfWorkspaceBacked(peekVariableArray(var), varName) : null;
    }

    /**
     * DSP plans retain external-input INDArrays across executions, but a
     * workspace-attached array's native DataBuffer holds a raw {@code Workspace*}
     * whose lifetime ends with the Java {@code MemoryWorkspace} scope — NOT with
     * the buffer object. {@code wasClosed()}/{@code isArrayLive()} do NOT catch
     * this: the buffer stays "live" while its {@code _workspace} field dangles,
     * and a later {@code allocateSpecial()} self-heal inside the native plan then
     * calls {@code Workspace::allocateBytes} on the freed workspace object
     * (MALLOC_PERTURB_-poisoned {@code this=0xaaaa...}) — mid-decode SIGSEGV at
     * DataBuffer.cu:821 (hs_err pids 983764/1001349/2010769, Jul 4 2026;
     * reproduces under CPU-load-shifted GC/workspace-cycle timing).
     *
     * Fix at the ingestion boundary: detach (copy off-workspace) any attached
     * array before the plan may retain it. Only fires for attached arrays —
     * zero cost on the normal path.
     */
    private static INDArray detachIfWorkspaceBacked(INDArray arr, String key) {
        if (arr == null || !arr.isAttached()) {
            return arr;
        }
        INDArray detached = arr.detach();
        DspDiagnostics.record(DspDiagnostics.MEMORY,
                "Java: detached workspace-backed external input '" + key
                        + "' before plan ingestion (plan outlives workspace scope)");
        return detached;
    }

    private static int findOutputSlotIndex(DynamicShapePlan plan, String outputName) {
        Integer requestedSlot = plan.getOutputNameToSlotIndex().get(outputName);
        if (requestedSlot != null) {
            return requestedSlot;
        }

        for (DynamicShapeSlot slot : plan.getSlots()) {
            String[] outputVarNames = slot.getOutputVarNames();
            int[] outputSlotIndices = slot.getOutputSlotIndices();
            if (outputVarNames == null || outputSlotIndices == null) {
                continue;
            }
            int limit = Math.min(outputVarNames.length, outputSlotIndices.length);
            for (int i = 0; i < limit; i++) {
                if (outputName.equals(outputVarNames[i])) {
                    return outputSlotIndices[i];
                }
            }
        }

        return -1;
    }

    // The bespoke KV cache retention + decode-input APIs were removed. KV cache
    // append now runs as an ordinary in-graph op (KvScatter via
    // KvCacheManager.scatterNewEntries) on every decode step, and decoder inputs
    // (input_ids, position_ids, attention_mask) are plain ext input NDArrays that
    // Java writes via normal assign/putScalar. The C++ DSP plan is a pure graph
    // executor with no decode-specific lifecycle.

    /**
     * Find the index of an external input by name.
     * Returns -1 if not found.
     */
    public int findExternalInputIndex(String name) {
        if (name == null || currentPlan == null) return -1;
        String[] extKeys = currentPlan.getExternalInputKeys();
        return findExternalInputIndex(extKeys, name);
    }

    /**
     * Find the index of a requested output by name.
     * Returns -1 if not found.
     */
    public int findOutputIndex(String name) {
        if (name == null || currentPlan == null) return -1;
        List<String> outputs = new ArrayList<>(currentPlan.getRequestedOutputs());
        for (int i = 0; i < outputs.size(); i++) {
            if (outputs.get(i).equals(name)) return i;
        }
        return -1;
    }

    /**
     * Find the flat output slot index for a SameDiff variable name by scanning every
     * op's declared output variable names across the plan's entire slot table --
     * not just the requested-outputs set that {@link #findOutputIndex(String)} is
     * restricted to. Needed for intermediate variables that were never passed to
     * output(...) but whose live slot still needs inspection (e.g. alias/view
     * publication audits that must not perturb the plan's requested-output set,
     * which is itself part of the shape-keyed plan cache key).
     *
     * <p>Each {@link DynamicShapeSlot} corresponds to one op (execution step) and
     * carries parallel {@code outputVarNames} / {@code outputSlotIndices} arrays --
     * one entry per output of that op. The returned value is the real flat output
     * slot index ({@code outputSlotIndices[k]}), not the op's position in the plan's
     * step array, so callers can pass it directly to native slot APIs such as
     * {@code NativeOps.getPlanSlotOutputArray}.
     *
     * @return the flat output slot index, or -1 if no op in the plan produced a
     *         variable with this name.
     */
    public int findSlotForVariable(String name) {
        if (name == null || currentPlan == null) return -1;
        DynamicShapeSlot[] slots = currentPlan.getSlots();
        if (slots == null) return -1;
        for (DynamicShapeSlot slot : slots) {
            if (slot == null) continue;
            String[] outputVarNames = slot.getOutputVarNames();
            int[] outputSlotIndices = slot.getOutputSlotIndices();
            if (outputVarNames == null || outputSlotIndices == null) continue;
            int n = Math.min(outputVarNames.length, outputSlotIndices.length);
            for (int k = 0; k < n; k++) {
                if (name.equals(outputVarNames[k])) return outputSlotIndices[k];
            }
        }
        return -1;
    }

    /**
     * Get a snapshot of the current external inputs array.
     * This is the full array of INDArrays that the native plan needs for execution.
     * Returns null if no plan is compiled.
     */
    public INDArray[] getExternalInputsSnapshot() {
        if (externalInputs == null) return null;
        return Arrays.copyOf(externalInputs, externalInputs.length);
    }

    /**
     * Return whether an external-input snapshot is safe for pointer-stable frozen-plan reuse.
     *
     * <p>A strong Java reference is not a liveness guarantee: cleanup may close the array's
     * {@link DataBuffer} while the executor still retains the {@link INDArray}. Reusing such a
     * snapshot would fail on the first in-place update and leave the poisoned frozen plan cached
     * across subsequent requests.</p>
     *
     * @param candidates external inputs captured by a frozen plan
     * @return true only when the snapshot is non-empty and every array and DataBuffer is open
     */
    public static boolean areExternalInputsReusable(INDArray[] candidates) {
        if (candidates == null || candidates.length == 0) return false;
        for (INDArray candidate : candidates) {
            try {
                if (candidate == null || candidate.wasClosed()) return false;
                // Empty sentinel inputs (e.g. elided optional causal_mask) have no backing DataBuffer.
                if (candidate.isEmpty()) continue;
                DataBuffer buffer = candidate.data();
                if (buffer == null || buffer.wasClosed()) return false;
            } catch (RuntimeException e) {
                return false;
            }
        }
        return true;
    }

    /**
     * Retain the Java external-input owners for one pinned native plan handle.
     * The array container is copied because the frozen fast path reuses a mutable working array
     * while alternating between shape-keyed plans.
     */
    private void retainExternalInputsForPlan(long planHandleAddress, INDArray[] inputs) {
        if (planHandleAddress == 0 || inputs == null) return;

        INDArray[] retained = retainedExternalInputsByPlanHandle.get(planHandleAddress);
        if (retained == null || retained.length != inputs.length) {
            retainedExternalInputsByPlanHandle.put(
                    planHandleAddress, Arrays.copyOf(inputs, inputs.length));
            return;
        }

        for (int i = 0; i < inputs.length; i++) {
            retained[i] = inputs[i];
        }
    }

    /**
     * Retain {@code inputs} as the Java external-input owners of the pinned native plan whose
     * handle address is {@code planHandleAddress}, exactly as native execution does when it pins
     * a shape-keyed plan. Retained arrays are reported by {@link #isRetainedExternalInput(INDArray)}
     * and protected by {@link #collectRetainedExternalInputBuffers(IdentityHashMap)} until the plan
     * handle is evicted/freed or this executor is closed. The array container is copied; the
     * INDArrays themselves are retained by identity and are not duplicated or closed by this call.
     * A zero handle or {@code null} inputs is a no-op. Acquires the executor's native execution
     * lock, so it is safe to call concurrently with execution and cleanup.
     *
     * @param planHandleAddress native address of the pinned plan handle (non-zero)
     * @param inputs            external inputs owned by that plan, indexed as the plan's inputs
     */
    public void retainExternalInputsForPlanHandle(long planHandleAddress, INDArray[] inputs) {
        nativeExecLock.lock();
        try {
            retainExternalInputsForPlan(planHandleAddress, inputs);
        } finally {
            nativeExecLock.unlock();
        }
    }

    /**
     * Add every live external-input buffer owned by this executor's pinned native plans to a
     * cleanup protection set.
     *
     * <p>Per-execution SameDiff cleanup is thread-local but an executor may have multiple pinned
     * shape plans. Protecting only the active call's placeholders can close inputs retained by an
     * inactive plan (for example the VLM decode attention mask while page prefill runs).</p>
     */
    public void collectRetainedExternalInputBuffers(
            IdentityHashMap<DataBuffer, Boolean> protectedBuffers) {
        if (protectedBuffers == null) return;
        nativeExecLock.lock();
        try {
        for (NativeExecutionBinding binding : nativeExecutionBindings) {
            collectLiveInputBuffers(binding.inputs, protectedBuffers);
        }
        for (INDArray[] inputs : retainedExternalInputsByPlanHandle.values()) {
            collectLiveInputBuffers(inputs, protectedBuffers);
        }
        for (Map<String, INDArray> replicas : nativeMutableReplicaCaches.values()) {
            for (INDArray replica : replicas.values()) {
                if (isArrayLive(replica)) protectedBuffers.put(replica.data(), Boolean.TRUE);
            }
        }
        // Include the current inputs before the first native handle snapshot is published.
        collectLiveInputBuffers(externalInputs, protectedBuffers);
        } finally {
            nativeExecLock.unlock();
        }
    }

    /** Whether the exact INDArray is retained by any currently pinned native plan. */
    public boolean isRetainedExternalInput(INDArray candidate) {
        if (candidate == null) return false;
        nativeExecLock.lock();
        try {
        for (NativeExecutionBinding binding : nativeExecutionBindings) {
            for (INDArray input : binding.inputs) if (input == candidate) return true;
        }
        for (Map<String, INDArray> replicas : nativeMutableReplicaCaches.values()) {
            for (INDArray replica : replicas.values()) {
                if (replica == candidate) return true;
            }
        }
        for (INDArray[] inputs : retainedExternalInputsByPlanHandle.values()) {
            if (inputs == null) continue;
            for (INDArray input : inputs) {
                if (input == candidate) return true;
            }
        }
        if (externalInputs != null) {
            for (INDArray input : externalInputs) {
                if (input == candidate) return true;
            }
        }
        return false;
        } finally {
            nativeExecLock.unlock();
        }
    }

    private static void collectLiveInputBuffers(
            INDArray[] inputs, IdentityHashMap<DataBuffer, Boolean> protectedBuffers) {
        if (inputs == null) return;
        for (INDArray input : inputs) {
            if (!isArrayLive(input)) continue;
            DataBuffer buffer = input.data();
            if (buffer != null) {
                protectedBuffers.put(buffer, Boolean.TRUE);
            }
        }
    }

    /**
     * Override a specific external input slot with a new array.
     * Used by DspHandle to inject buffers directly into the plan's ext input array.
     * Package-private — only accessible from the execution package.
     *
     * @param extIdx the external input index
     * @param arr    the array to inject (must not be null)
     */
    void overrideExternalInput(int extIdx, INDArray arr) {
        nativeExecLock.lock();
        try {
        if (activeNativeBinding != null) throw new IllegalStateException("Complete binding use before rebinding inputs");
        // A rebind is not a completed native execution from which to capture a context.
        invalidateCompletedExecution();
        if (externalInputs == null || extIdx < 0 || extIdx >= externalInputs.length) {
            throw new IndexOutOfBoundsException("overrideExternalInput: extIdx=" + extIdx +
                    " len=" + (externalInputs == null ? 0 : externalInputs.length));
        }
        externalInputs[extIdx] = arr;
        if (nativePlanHandle != null && !nativePlanHandle.isNull()) {
            retainExternalInputsForPlan(nativePlanHandle.address(), externalInputs);
        }
        } finally {
            nativeExecLock.unlock();
        }
    }

    /**
     * Rebind named external-input slots to caller-owned arrays in one locked batch.
     *
     * <p>Session-ownership fix for recurrent (GDN/conv) state: the executor's
     * {@code externalInputs} cache persists across executions AND across sessions
     * on the same loaded graph. A newly opened session must explicitly rebind its
     * own state buffers over the slots, or the plan can serve a previous session's
     * array (in-flight or stale) as the state input — observed as cross-session
     * token divergence on hybrid GDN models.</p>
     *
     * <p>Each entry rebinds slot {name → array} exactly like
     * {@link #overrideExternalInput(int, INDArray)}: identity replacement in the
     * ext-input array plus a retain of the refreshed array against the current
     * native plan handle. Unknown names fail loudly — silent skips would leave a
     * session reading another session's state.</p>
     *
     * @param arraysByName external input variable name → session-owned array
     */
    public void overrideExternalInputs(Map<String, INDArray> arraysByName) {
        if (arraysByName == null || arraysByName.isEmpty()) return;
        nativeExecLock.lock();
        try {
            if (activeNativeBinding != null)
                throw new IllegalStateException("Complete binding use before rebinding inputs");
            invalidateCompletedExecution();
            if (externalInputs == null) {
                throw new IllegalStateException("overrideExternalInputs: no external inputs resolved for the current plan");
            }
            boolean changed = false;
            for (Map.Entry<String, INDArray> e : arraysByName.entrySet()) {
                int extIdx = findExternalInputIndex(e.getKey());
                if (extIdx < 0) {
                    throw new IllegalStateException(
                            "overrideExternalInputs: no external input named '" + e.getKey()
                                    + "' in the current plan");
                }
                INDArray arr = e.getValue();
                if (arr == null || arr.wasClosed()) {
                    throw new IllegalStateException(
                            "overrideExternalInputs: closed/null array for '" + e.getKey() + "'");
                }
                externalInputs[extIdx] = arr;
                changed = true;
            }
            if (changed && nativePlanHandle != null && !nativePlanHandle.isNull()) {
                retainExternalInputsForPlan(nativePlanHandle.address(), externalInputs);
            }
        } finally {
            nativeExecLock.unlock();
        }
    }

    /**
     * Freeze shapes on the native plan, enabling CUDA graph capture and buffer reuse.
     * When frozen, shape inference and cache clearing are skipped between executions.
     * Use during static KV decode where all external input shapes are guaranteed constant.
     * The first execution after enabling will still do full shape inference to populate
     * the cache; subsequent executions skip shape work entirely.
     * <p>
     * Plan phases are strictly linear: SLOT_BY_SLOT → SHAPES_FROZEN → REPLAYING.
     * Calling this method with {@code frozen=false} is illegal — backward transitions are
     * architectural errors. If shapes change, call {@link #resetForNextPage()} to destroy the
     * current plan and let the cache compile a fresh entry.
     *
     * @param frozen true to freeze shapes; false throws IllegalArgumentException
     * @throws IllegalArgumentException if frozen is false
     */
    public void setShapesFrozen(boolean frozen) {
        if (!frozen) {
            throw new IllegalArgumentException(
                "LIFECYCLE VIOLATION: setShapesFrozen(false) is illegal. " +
                "Plan phases are strictly linear (SLOT_BY_SLOT → SHAPES_FROZEN → REPLAYING). " +
                "Backward transitions are banned. To handle a shape change, call " +
                "resetForNextPage() to destroy the current plan and let the cache compile a fresh one.");
        }
        boolean wasFrozen = isShapesFrozen();
        if (wasFrozen) {
            // Idempotent: already frozen, nothing to do.
            return;
        }
        enterJavaFrozenState("explicit", -1);
        if (nativePlanHandle != null && !nativePlanHandle.isNull()) {
            NativeOps nativeOps = NativeOpsHolder.getInstance().getDeviceNativeOps();
            nativeOps.setPlanShapesFrozen(nativePlanHandle, true);
            getLifecycleSnapshot();
        }
    }

    private void enterJavaFrozenState(String reason, int nativePhaseCode) {
        this.hadFrozenPlan = true;
        // Count the borrowed native plan cache as holding a frozen plan, so clearTADCache()
        // does not free TAD device pointers its kernel argument tables and captured graphs bake.
        recordCacheHoldsFrozenPlan();
        log.info("FROZEN_TRANSITION: unfrozen → FROZEN (reason={}, nativePhase={}, frozenCallCount reset, plan={}, frozenPlanCaches={})",
                reason, nativePhaseCode,
                nativePlanHandle != null && !nativePlanHandle.isNull() ? "native" : "java",
                NativePlanCacheOwner.frozenCacheCount());
        DspDiagnostics.record(DspDiagnostics.SHAPE,
                "Java: shapes FROZEN (reason=" + reason + ", executionCount=" + lifecycleExecutionCount() + ")");
        // Clear frozen-state caches when entering frozen mode. Stale caches from a previous
        // plan/seqLen would cause shape mismatches (e.g., zeroCopyOutputCache has [1,576]
        // from seqLen=1 but new plan needs [6,576] for seqLen=6).
        closeZeroCopyOutputCache();
        cachedInputOpaques = null;
        cachedInputArrays = null;
        // Do NOT null contextInputRefs here. Unlike the index caches above, this is the
        // strong-reference array that keeps the C++ OpaqueNDArray wrappers alive while the
        // cachedOpContext still holds raw NDArray* pointers into them. setShapesFrozen() runs
        // BEFORE the context is handed to autoregressive_decode, so clearing the refs here lets
        // the DeallocatorService free those C++ objects → dangling context pointers (stale
        // specialBuffer). It is only safe to replace contextInputRefs atomically in executeNative().
        inputIsPlaceholder = null;
        placeholderIndices = null;
        cachedVariableTypeIndices = null;
        frozenControlInputIndices = null;
        frozenDerivedExternalInputIndices = null;
        frozenOutputsInitialized = false;
        frozenCallCount = 0;
        cachedExecStream = null;
        execStreamCached = false;
        frozenExtBufferSnapshot = null;
        frozenExtShapeSnapshot = null;
    }

    public boolean isShapesFrozen() {
        DspLifecycleSnapshot snapshot = currentLifecycleSnapshot();
        return snapshot.isShapesFrozenOrReplaying();
    }

    /**
     * Read one immutable lifecycle snapshot from the native plan.
     * This is the only Java-to-native lifecycle state boundary; callers must not
     * reconstruct phase state from local counters or segment heuristics.
     */
    public DspLifecycleSnapshot getLifecycleSnapshot() {
        if (nativePlanHandle == null || nativePlanHandle.isNull()) {
            observedLifecycleSnapshot = DspLifecycleSnapshot.unavailable();
            observedLifecycleHandleAddress = 0L;
            return DspLifecycleSnapshot.unavailable();
        }
        NativeOps nativeOps = NativeOpsHolder.getInstance().getDeviceNativeOps();
        DspLifecycleSnapshot snapshot = DspLifecycleSnapshot.fromNativePayload(
                nativeOps.getPlanLifecycleSnapshot(nativePlanHandle));
        observedLifecycleSnapshot = snapshot;
        observedLifecycleHandleAddress = nativePlanHandle.address();
        return snapshot;
    }

    private DspLifecycleSnapshot currentLifecycleSnapshot() {
        if (nativePlanHandle == null || nativePlanHandle.isNull()) {
            return DspLifecycleSnapshot.unavailable();
        }
        if (!observedLifecycleSnapshot.isValid()
                || observedLifecycleHandleAddress != nativePlanHandle.address()) {
            return getLifecycleSnapshot();
        }
        return observedLifecycleSnapshot;
    }

    private int lifecycleExecutionCount() {
        DspLifecycleSnapshot snapshot = currentLifecycleSnapshot();
        return snapshot.isValid() ? snapshot.getExecutionCount() : 0;
    }

    /**
     * Get the current plan-level phase from the native C++ plan.
     * Returns the phase that represents the overall plan lifecycle:
     * SLOT_BY_SLOT → SHAPES_FROZEN → REPLAYING.
     *
     * @return the current PlanPhase, or null if no native plan is compiled
     */
    public PlanPhase getPlanPhase() {
        return getLifecycleSnapshot().getPlanPhase();
    }

    /**
     * Check if all buffer pointers are stable across executions.
     * Pointer stability is required before graph capture/replay can begin.
     *
     * @return true if pointers are stable, false otherwise
     */
    public boolean arePointersStable() {
        DspLifecycleSnapshot snapshot = getLifecycleSnapshot();
        return snapshot.isValid() && snapshot.getPointersStableCount() >= 2;
    }

    /**
     * Get the slot state for a specific slot in the native plan.
     *
     * @param slotIdx the slot index
     * @return the SlotState, or null if invalid
     */
    public SlotState getSlotState(int slotIdx) {
        if (nativePlanHandle == null || nativePlanHandle.isNull()) return null;
        NativeOps nativeOps = NativeOpsHolder.getInstance().getDeviceNativeOps();
        int code = nativeOps.getPlanSlotState(nativePlanHandle, slotIdx);
        return SlotState.fromNativeCode(code);
    }

    /**
     * Get the number of executions since shapes were frozen.
     *
     * @return frozen execution count, or -1 if shapes are not frozen
     */
    public int getFrozenExecutionCount() {
        DspLifecycleSnapshot snapshot = getLifecycleSnapshot();
        return snapshot.isValid() && snapshot.isShapesFrozenOrReplaying()
                ? snapshot.getPostFreezeExecutionCount() : -1;
    }

    /**
     * Reset executor state for next-page reuse.
     * Releases GPU intermediates (CUDA graphs, replay workspaces) and destroys the current
     * native plan handle so the next execution starts with a fresh plan from the cache.
     * Plan phases are strictly linear (SLOT_BY_SLOT → SHAPES_FROZEN → REPLAYING) and cannot
     * go backwards — unfreezing is illegal. Destroying the handle and letting the cache create
     * a fresh entry is the only correct reset path.
     */
    public void resetForNextPage() {
        resetForNextPage(true);
    }

    /**
     * Reset executor state for next-page reuse, optionally deferring cleanup of the shared
     * thread-local {@link ArrayCacheMemoryMgr} state.
     *
     * <p>The array cache is shared by every SameDiff executor on the current thread. A component
     * in a multi-model pipeline must therefore pass {@code false}, reset all disposable executors,
     * and let the pipeline owner perform one cache sweep with every surviving model buffer
     * protected. Sweeping here with only this executor's protections can close another executor's
     * retained external inputs.</p>
     *
     * @param clearSharedArrayCache whether this reset owns the complete thread-local cache boundary
     */
    public void resetForNextPage(boolean clearSharedArrayCache) {
        nativeExecLock.lock();
        int callerDevice = currentDeviceForTeardown();
        try {
        if (closed) throw new IllegalStateException("Cannot reset a closed DSP executor");
        requireNoNativeBindings("resetForNextPage");
        invalidateCompletedExecution();
        ensureExecutionDevice();
        log.info("DSP resetForNextPage: releasing GPU intermediates and destroying native plan handle");
        cachedInputArrays = null;
        cachedInputOpaques = null;
        contextInputRefs = null;
        inputIsPlaceholder = null;
        placeholderIndices = null;
        cachedVariableTypeIndices = null;
        frozenControlInputIndices = null;
        frozenDerivedExternalInputIndices = null;

        // Release C++ intermediate GPU memory (CUDA graphs, replay workspaces, cuBLAS workspace,
        // non-weight output slot NDArrays). This also calls closeSlotArrayCache() internally.
        // releaseGpuIntermediates does a teardown-only shapesFrozen_=false reset in C++ so the
        // plan goes cold before the handle is unpinned back to the cache.
        releaseGpuIntermediates();

        closeZeroCopyOutputCache();

        // Free the native plan handle — unpin it back to the cache so it is eligible for
        // eviction. The next call to executeDynamicShapePlanBased() will compile a fresh plan
        // for whatever shape the next page uses. Plan phases are linear and immutable, so we
        // cannot reuse a frozen plan for a different shape.
        freeNativePlanHandle("PAGE_RESET");
        // The destroyed plan no longer owns external inputs. Drop these references before a
        // pipeline-level cache sweep so buffers from the reset executor are reclaimable, while
        // preserved executors can still publish their live inputs as protected.
        externalInputs = null;
        // The unpinned plan stays in the graph's native plan cache, which keeps its frozen
        // count (hasFrozenPlans()) until the cache itself is destroyed.
        // The native lifecycle is gone with the handle; only cache history is reset here.
        hadFrozenPlan = false;
        nativeExecutorFailed = false;
        lastDispatchedShapeHash = 0;

        if (clearSharedArrayCache) {
            // Drain ArrayCacheMemoryMgr state only when this reset owns the entire thread-local
            // cache boundary. Multi-model pipelines defer this sweep until every disposable
            // executor is reset, then protect the external inputs of executors that survive.
            // IMPORTANT: Pass model constant/variable buffers as protected so that force-closing
            // "constant-poisoned" intermediates doesn't destroy buffers the native DSP plan still
            // references. Without this, 60+ model constants get closed → stale buffer scan fails
            // → CUDA graph replay can't proceed → 13x slowdown.
            IdentityHashMap<DataBuffer, Boolean> protectedModelBuffers = collectProtectedModelBuffers();
            ArrayCacheMemoryMgr.closeDeferredBuffers(protectedModelBuffers);
            ArrayCacheMemoryMgr.clearCacheState();
            ArrayCacheMemoryMgr.setEnableCache(false);
        }
        if (currentPlan != null) {
            currentPlan.clearAllShapeCaches();
        }
        frozenOutputsInitialized = false;
        frozenCallCount = 0;
        // Do NOT reset nativeExecutionDevice here. The next page should use the same GPU device
        // for consistency (CUDA contexts, memory topology, etc. are device-specific).

        // KV cache retention and decode-input direct-update state were removed —
        // decode is now expressed as ordinary in-graph ops and Java-written ext inputs,
        // so there is no bespoke state to reset here.
        } finally {
            restoreCallerDeviceAfterTeardown(callerDevice);
            nativeExecLock.unlock();
        }
    }

    /**
     * Reset executor state for next-page decode reuse with MAXIMAL state preservation.
     *
     * <p>This variant is optimized for VLM decode where page shapes are INVARIANT.
     * It preserves:</p>
     * <ul>
     *   <li>Output slot arrays (same shapes for decode)</li>
     *   <li>CUDA graph replay handles</li>
     *   <li>cuBLAS workspace</li>
     *   <li>Batch optimization resources</li>
     * </ul>
     *
     * <p>Only resets:</p>
     * <ul>
     *   <li>KV cache position</li>
     *   <li>Pending decode update flag</li>
     * </ul>
     *
     * <p>Call this between pages when decode shapes are invariant (always [1,1] for input_ids/position_ids).</p>
     */
    public void resetForNextPageDecode() {
        log.info("DSP resetForNextPageDecode: no-op (KV cache is an in-graph scatter; no native state to reset)");
    }

    /**
     * Clear Java-side output caches and trim the CUDA memory pool, WITHOUT destroying
     * the native plan handle or CUDA graphs.
     *
     * <p>Use this between pages for models whose plans are preserved across pages
     * (vision encoder, embedTokens). The slot array cache and zero-copy output cache
     * hold references to intermediate GPU buffers from the last execution. Clearing
     * them allows the JavaCPP deallocator to free those native buffers, preventing
     * GPU memory from accumulating across pages.</p>
     *
     * <p>Unlike {@link #releaseGpuIntermediates()}, this does NOT call the C++
     * {@code releaseGpuIntermediates()} which would destroy CUDA graphs and replay
     * state. The frozen plan handle stays intact for shape-keyed switching.</p>
     */
    public void clearOutputCaches() {
        nativeExecLock.lock();
        int callerDevice = currentDeviceForTeardown();
        try {
            requireNoNativeBindings("clearOutputCaches");
            invalidateCompletedExecution();
            ensureExecutionDevice();
            log.info("DSP clearOutputCaches: clearing Java-side caches (plan preserved)");
            closeSlotArrayCache();
            closeZeroCopyOutputCache();
            frozenOutputsInitialized = false;

            // Trim CUDA memory pool so freed buffers are returned to the driver.
            if (nativePlanHandle != null && !nativePlanHandle.isNull()) {
                Pointer stream = DeviceMemoryManager.getInstance().getFreshExecutionStream();
                if (stream != null) {
                    NativeOps nativeOps = NativeOpsHolder.getInstance().getDeviceNativeOps();
                    int currentDevice = Nd4j.getAffinityManager().getDeviceForCurrentThread();
                    nativeOps.trimMemoryPoolOnStream(currentDevice, stream);
                }
            }
        } finally {
            restoreCallerDeviceAfterTeardown(callerDevice);
            nativeExecLock.unlock();
        }
    }

    /**
     * Reserved compatibility hook for the removed external-input staging path.
     *
     * <p>DSP replay now reads canonical external input buffers directly and
     * invalidates/re-captures when those addresses drift, so there is no
     * separate native staging lifecycle to configure here.</p>
     *
     * @param extIndices    Unused
     * @param maxSizes      Unused
     */
    public void setExternalInputMaxSizes(int[] extIndices, long[] maxSizes) {
        if (nativePlanHandle != null && !nativePlanHandle.isNull()) {
            log.info("setExternalInputMaxSizes: no-op; replay uses canonical external buffers directly");
        }
    }

    /**
     * Enable/disable execution timing breakdown logging on the native plan.
     */
    private static boolean isExecutionTimingEnabledByDefault() {
        String prop = System.getProperty(ND4JSystemProperties.DSP_EXECUTION_TIMING);
        if (prop != null && !prop.isEmpty()) {
            return "true".equalsIgnoreCase(prop) || "1".equals(prop);
        }
        String env = System.getenv("ND4J_DSP_EXECUTION_TIMING");
        return env != null && ("1".equals(env) || "true".equalsIgnoreCase(env) || "yes".equalsIgnoreCase(env));
    }

    public void setExecutionTimingEnabled(boolean enabled) {
        executionTimingOverride = enabled;
        cachedExecTiming = enabled;
        if (nativePlanHandle != null && !nativePlanHandle.isNull()) {
            NativeOps nativeOps = NativeOpsHolder.getInstance().getDeviceNativeOps();
            nativeOps.setPlanExecutionTimingEnabled(nativePlanHandle, enabled);
        }
    }

    /**
     * The plan's artifact policy (the native GraphCompilationPolicy), applied to every native plan handle this
     * executor creates, before that plan's first execute -- the only phase in which a native plan accepts it.
     *
     * @param runtimeCompilationAllowed false = bundle-only: a backend artifact neither the bundle nor the persistent
     *                                  tiers serve is never compiled at run time (a build fails; an admission whose
     *                                  emission probe finds no artifact declines the slot)
     * @param runtimeArtifactDirectory  bundle directory of precompiled artifacts; null or empty names none
     * @param artifactOutputDirectory   bundle generation: every artifact the plan builds or loads is also exported
     *                                  here in the layout {@code runtimeArtifactDirectory} reads; null or empty
     *                                  exports nothing
     * @throws IllegalStateException when a native plan of this executor has already been configured (executed): it
     *                               no longer accepts a policy, and a silently ignored policy is not applied
     */
    public void setArtifactPolicy(boolean runtimeCompilationAllowed, String runtimeArtifactDirectory,
                                  String artifactOutputDirectory) {
        if (!configuredHandleAddresses.isEmpty()) {
            throw new IllegalStateException("The DSP artifact policy must be set before the plan's first execute: "
                    + "a native plan accepts it only while it is still slot-by-slot");
        }
        this.runtimeCompilationAllowed = runtimeCompilationAllowed;
        this.runtimeArtifactDirectory = runtimeArtifactDirectory == null ? "" : runtimeArtifactDirectory;
        this.artifactOutputDirectory = artifactOutputDirectory == null ? "" : artifactOutputDirectory;
    }

    /**
     * Enable/disable trace logging for DSP execution decisions.
     */
    public void setTraceEnabled(boolean enabled) {
        traceEnabledOverride = enabled;
        cachedTraceEnabled = enabled;
        if (nativePlanHandle != null && !nativePlanHandle.isNull()) {
            NativeOps nativeOps = NativeOpsHolder.getInstance().getDeviceNativeOps();
            nativeOps.setPlanTraceEnabled(nativePlanHandle, enabled);
        }
    }

    /**
     * Set the graph-backend priority (backend names, highest first) for every native
     * plan of this executor. Recorded so the shape- and layout-keyed plans created by
     * later dispatches inherit it; the plans already held re-place their segments now.
     */
    public void setBackendPriority(String... backendNames) {
        if (backendNames == null || backendNames.length == 0) {
            throw new IllegalArgumentException("Backend priority needs at least one backend name");
        }
        nativeExecLock.lock();
        int callerDevice = currentDeviceForTeardown();
        try {
            if (closed) {
                throw new IllegalStateException("Cannot set backend priority on a closed DSP executor");
            }
            backendPriority = String.join(",", backendNames);
            Map<Long, Pointer> heldHandles = new HashMap<>(pinnedPlanHandles);
            if (nativePlanHandle != null && !nativePlanHandle.isNull()) {
                heldHandles.put(nativePlanHandle.address(), nativePlanHandle);
            }
            if (!heldHandles.isEmpty()) {
                ensureExecutionDevice();
                NativeOps nativeOps = NativeOpsHolder.getInstance().getDeviceNativeOps();
                for (Pointer handle : heldHandles.values()) {
                    applyBackendPriority(nativeOps, handle);
                }
            }
        } finally {
            try {
                restoreCallerDeviceAfterTeardown(callerDevice);
            } finally {
                nativeExecLock.unlock();
            }
        }
    }

    private void applyBackendPriority(NativeOps nativeOps, Pointer handle) {
        if (backendPriority == null) return;
        nativeOps.setPlanBackendPriority(handle, backendPriority);
        if (nativeOps.lastErrorCode() != 0) {
            String message = nativeOps.lastErrorMessage();
            nativeOps.clearLastError();
            throw new IllegalStateException("setPlanBackendPriority(" + backendPriority + ") failed: " + message);
        }
    }

    /**
     * Enable/disable shape-only dry-run mode on the native plan.
     *
     * When enabled, executeSlot() runs the full DSP dispatch machinery — slot
     * iteration, shape caching, frozen-constant checks, identity/fusion detection,
     * segment dispatch, output allocation — but SKIPS the actual op kernel execution.
     * Outputs retain their values from the previous real execution (uninitialized
     * on the very first pass).
     *
     * Purpose: measure pure dispatch/infrastructure overhead independently from
     * compute.  With 1683 ops per CPU decode step and 185 ms of kernel time versus
     * 367 ms of dispatch overhead, this mode lets dispatch optimizations be
     * profiled and iterated ~100x faster.
     *
     * Can also be activated via system property {@code nd4j.dsp.shape.only=true}.
     *
     * @param enabled true to enable shape-only mode, false to disable
     */
    public void setShapeOnlyMode(boolean enabled) {
        if (nativePlanHandle != null && !nativePlanHandle.isNull()) {
            NativeOps nativeOps = NativeOpsHolder.getInstance().getDeviceNativeOps();
            nativeOps.setPlanShapeOnlyMode(nativePlanHandle, enabled);
        }
    }

    /**
     * Set the maximum KV cache length for pre-allocation.
     * When set &gt; 0 and CUDA graphs are enabled, output slots for KV cache
     * are pre-allocated at max size [batch, numHeads, maxLen, headDim] to keep
     * buffer addresses stable across decode steps. This enables CUDA graph capture.
     * 
     * Must be called before the first execute() call.
     * 
     * @param maxLen Maximum sequence length for KV cache
     */
    public void setMaxKvCacheLength(int maxLen) {
        this.maxKvCacheLength = maxLen;
    }

    /**
     * Get the configured maximum KV cache length.
     */
    public int getMaxKvCacheLength() {
        return maxKvCacheLength;
    }

    /**
     * Configure max-allocation for KV cache output slots from an already-run
     * decode step. This is used by native decode loops that warm up once, then
     * replay the same native plan directly.
     */
    public boolean configureMaxAllocationForKvCache(Map<String, INDArray> firstStepResults) {
        return configureMaxAllocationForKvCache(firstStepResults, (Collection<String>) null);
    }

    /**
     * Configure max-allocation for explicitly known KV cache output names.
     */
    public boolean configureMaxAllocationForKvCache(Map<String, INDArray> firstStepResults,
                                                    Collection<String> kvOutputNames) {
        if (currentPlan == null) return false;
        Set<String> explicitKvOutputs = kvOutputNames == null
                ? null : new LinkedHashSet<>(kvOutputNames);
        boolean configured = configureMaxAllocationForKvCache(firstStepResults, currentPlan, explicitKvOutputs);
        if (configured) {
            maxAllocationConfigured = true;
        }
        return configured;
    }

    /**
     * Whether a native plan has been compiled for the given plan. Compilation caches the
     * serialized bytes and per-handle settings; the actual native handle is obtained per
     * execute via the C++ NativePlanCache (shape-keyed), so we check the cached artifacts
     * rather than {@code nativePlanHandle}, which is swapped by redispatchForCurrentShapes.
     */
    public boolean isNativePlanCompiled(DynamicShapePlan plan) {
        if (zeroSlotPassthrough && nativePlanSource == plan) return true;
        return cachedSerializedPlan != null && nativePlanSource == plan;
    }

    /**
     * The graph execution mode currently configured on the native plan handle.
     */
    public GraphExecutionMode getConfiguredGraphExecutionMode() {
        return configuredGraphExecutionMode;
    }

    /**
     * Compile (or reuse) the native plan handle and configure graph execution mode.
     *
     * @param plan the DynamicShapePlan to compile
     * @param requestedMode desired graph execution mode, or null to use SameDiff/system property
     * @param fallbackToAutoIfTritonUnavailable if true, TRITON mode degrades to AUTO when Triton is unavailable
     * @return the effective mode configured on the native plan
     */
    public GraphExecutionMode compileNativePlan(DynamicShapePlan plan,
                                                GraphExecutionMode requestedMode,
                                                boolean fallbackToAutoIfTritonUnavailable) {
        nativeExecLock.lock();
        int callerDevice = currentDeviceForTeardown();
        try {
        if (closed) throw new IllegalStateException("Cannot compile a closed DSP executor");
        requireNoNativeBindings("compileNativePlan");
        invalidateCompletedExecution();
        ensureExecutionDevice();
        if (currentPlan != plan) {
            initialize(plan);
        }

        // Zero-slot plans (all outputs are direct placeholders/constants) need no native
        // compilation. This happens when the GraphOptimizer eliminates all ops (e.g.
        // pow(x,1) → x, div(x,1) → x). execute() handles the passthrough.
        DynamicShapeSlot[] planSlots = plan.getSlots();
        if (planSlots == null || planSlots.length == 0) {
            zeroSlotPassthrough = true;
            nativePlanSource = plan;
            log.debug("Native executor: zero-slot plan detected, using passthrough mode");
            return requestedMode != null ? requestedMode : GraphExecutionMode.SLOT_BY_SLOT;
        }
        zeroSlotPassthrough = false;

        NativeOps nativeOps = NativeOpsHolder.getInstance().getDeviceNativeOps();
        boolean planChanged = nativePlanSource != null && nativePlanSource != plan;

        if (cachedSerializedPlan == null || nativePlanSource != plan) {
            // RESTORE PARKED FROZEN PLAN: the incoming plan was parked by initialize()
            // with its native lease still pinned — restore identity and skip recompilation.
            // Keyed by serialized-bytes hash because Java plan identity does not survive
            // across generates (fresh objects each call). The C++ cache returns the same
            // warm handle (O(1)), the frozen phase and cast caches are intact, and
            // redispatch resumes replay without slot-by-slot warmup.
            boolean restoreRejectedForModeChange = false;
            byte[] incomingSerialized = null;
            int incomingKey = 0;
            try {
                incomingSerialized = plan.serialize();
                if (incomingSerialized == null || incomingSerialized.length == 0) incomingSerialized = null;
            } catch (Exception serializationFailure) {
                incomingSerialized = null;
            }
            if (incomingSerialized != null && !restoreRejectedForModeChange) {
                incomingKey = Arrays.hashCode(incomingSerialized);
                RetainedFrozenPlan retained = retainedFrozenPlans.remove(incomingKey);
                boolean pinOk = retained != null && retained.handle != null && !retained.handle.isNull()
                        && pinnedPlanHandles.containsKey(retained.handle.address());
                // independentLease entries are cache-resident by retainNativePlan lease —
                // the executor pin bookkeeping was deliberately dropped at park time and
                // must NOT be required here (proc-022: it never survives the other plan's
                // generate; requiring it is what forced the disk-cache recompile).
                // An adopted independent lease is released against the cache this executor
                // borrows, so it must come from that cache. Teardown drops the borrowed handle;
                // adoption then borrows the record's cache, and the next dispatch fails closed
                // if SameDiff has replaced it in the meantime.
                boolean leaseCacheOk = retained != null && (!retained.independentLease
                        || nativePlanCacheHandle == null || nativePlanCacheHandle.isNull()
                        || nativePlanCacheHandle.address() == retained.cache.address());
                boolean residencyOk = retained != null && leaseCacheOk
                        && (retained.independentLease || pinOk);
                // Same bytes with other output names (a renamed output) is another plan.
                List<String> incomingSortedOutputs = new ArrayList<>(plan.getRequestedOutputs());
                Collections.sort(incomingSortedOutputs);
                boolean outputNamesOk = retained != null && retained.sortedOutputs != null
                        && Arrays.asList(retained.sortedOutputs).equals(incomingSortedOutputs);
                if (retained != null
                        && retained.handle != null && !retained.handle.isNull()
                        && residencyOk
                        && outputNamesOk
                        && Arrays.equals(retained.serialized, incomingSerialized)) {
                    cachedSerializedPlan = retained.serialized;
                    nativePlanSource = plan;
                    nativePlanHandle = retained.handle;
                    cachedSortedOutputs = retained.sortedOutputs;
                    cachedPhKeys = retained.phKeys;
                    observedLifecycleSnapshot = DspLifecycleSnapshot.unavailable();
                    observedLifecycleHandleAddress = 0L;
                    nativeExecutorFailed = false;

                    // RESTORE CACHED SETTINGS — the teardown tail (freeNativePlanHandle)
                    // reset these to defaults; the parked plan's native handle still
                    // carries the mode it was compiled under (mode is part of the C++
                    // cache key). Mode authority is retained.parkedMode — captured at
                    // park time BEFORE the teardown reset. Validate it against the
                    // caller's requested mode: a genuine mode change (request differs
                    // from what the handle runs) still recompiles; same-mode restore
                    // proceeds without the spurious "mode change detected" recompile
                    // that destroyed every restored plan since proc-041.
                    // configuredHandleAddresses is cleared so applySettingsIfNewHandle()
                    // re-applies per-handle settings on the next redispatch.
                    GraphExecutionMode requestedRestoreMode = resolveRequestedGraphExecutionMode(requestedMode);
                    boolean tritonAvailableRestore = requestedRestoreMode != GraphExecutionMode.TRITON
                            || isTritonAvailable(nativeOps);
                    GraphExecutionMode effectiveRequestedMode = resolveEffectiveGraphExecutionMode(
                            requestedRestoreMode, tritonAvailableRestore, sd.isDspFallbackToAutoIfTritonUnavailable());
                    if (retained.parkedMode != null
                            && effectiveRequestedMode != retained.parkedMode) {
                        // Genuine mode change vs the parked handle: fall through to a
                        // full recompile with the requested mode (same contract as a
                        // fresh compile). Do not relabel the handle.
                        log.info("Native executor: parked plan 0x{} was compiled under {} but {} is "
                                        + "requested — recompiling with the requested mode",
                                Long.toHexString(retained.handle.address()),
                                retained.parkedMode, effectiveRequestedMode);
                        retainedFrozenPlans.put(incomingKey, retained);
                        restoreRejectedForModeChange = true;
                    } else {
                    GraphExecutionMode effectiveRestoreMode = retained.parkedMode != null
                            ? retained.parkedMode : effectiveRequestedMode;
                    cachedEffectiveGraphModeCode = effectiveRestoreMode.getNativeCode();
                    configuredGraphExecutionMode = effectiveRestoreMode;
                    configuredHandleAddresses.clear();
                    mutableExternalInputsConfiguredHandleAddresses.clear();
                    cachedJitModeInt = restoreJitModeInt();
                    cachedCudaGraphsEnabled = !cudaGraphsFailed && !"false".equalsIgnoreCase(
                            System.getProperty(ND4JSystemProperties.DSP_CUDA_GRAPHS_ENABLED, "true"));
                    cachedExecTiming = executionTimingOverride != null
                            ? executionTimingOverride
                            : isExecutionTimingEnabledByDefault();
                    cachedTraceEnabled = traceEnabledOverride != null
                            ? traceEnabledOverride
                            : System.getProperty(ND4JSystemProperties.DSP_TRACE) != null;

                    // Re-protect constant/variable DataBuffers the restored plan references
                    // (same loop as the fresh-compile path). Without this, session cleanup
                    // could close constants the restored plan still reads.
                    rebuildProtectedConstantBuffers(plan);

                    if (retained.independentLease) {

                        // Convert the independent lease into executor ownership: the plan
                        // is the ACTIVE handle for this generate (swap path never evicts
                        // the active handle), and the next generate boundary re-parks it
                        // with a fresh independent lease. Bookkeeping restored so the
                        // dispatch lease-acquire and teardown unpin paths stay balanced.
                        // The adopted lease has no lease identity yet, so the next dispatch
                        // acquires a second one; redispatchForCurrentShapes returns it.
                        if (nativePlanCacheHandle == null || nativePlanCacheHandle.isNull()) {
                            nativePlanCacheHandle = retained.cache;
                        }
                        pinnedPlanHandles.put(retained.handle.address(), retained.handle);
                        configuredHandleAddresses.add(retained.handle.address());
                        applyBackendPriority(nativeOps, retained.handle);
                    }
                    log.info("Native executor: restored parked frozen plan 0x{} without recompilation "
                                    + "({} bytes serialized identity, independentLease={}, mode={})",
                            Long.toHexString(retained.handle.address()), retained.serialized.length,
                            retained.independentLease, configuredGraphExecutionMode);
                    return configuredGraphExecutionMode;
                    }
                }
                if (retained != null && !restoreRejectedForModeChange) {
                    // Name the exact failed condition — restore misses must be diagnosable
                    // from the log alone, not inferred across runs (proc-019 lesson).
                    String why;
                    if (retained.handle == null || retained.handle.isNull()) {
                        why = "parked handle is null";
                    } else if (!leaseCacheOk) {
                        why = "parked lease came from plan cache 0x" + Long.toHexString(retained.cache.address())
                                + " but the executor borrows 0x" + Long.toHexString(nativePlanCacheHandle.address());
                    } else if (!retained.independentLease
                            && !pinnedPlanHandles.containsKey(retained.handle.address())) {
                        why = "parked handle 0x" + Long.toHexString(retained.handle.address())
                                + " no longer pinned and no independent lease (evicted or released)";
                    } else if (!outputNamesOk) {
                        why = "requested outputs differ (stored=" + Arrays.toString(retained.sortedOutputs)
                                + ", incoming=" + incomingSortedOutputs + ")";
                    } else {
                        why = "serialized bytes differ (stored=" + retained.serialized.length
                                + "B, incoming=" + incomingSerialized.length + "B)";
                    }
                    log.info("Native executor: parked-plan restore MISS ({}); falling through to compile", why);
                    // Hash collision or unpinned handle — put it back; fall through to compile.
                    retainedFrozenPlans.put(incomingKey, retained);
                } else if (!restoreRejectedForModeChange) {
                    log.debug("Native executor: no parked plan for incoming hash {} (retained={})",
                            incomingKey, retainedFrozenPlans.size());
                }
            }
            if (planChanged && cudaGraphsFailed) {
                log.info("Native executor: resetting cudaGraphsFailed on plan recompilation");
                cudaGraphsFailed = false;
            }

            // Recompiling the OTHER plan must not evict parked frozen plans — that is what
            // forced the 23s slot-by-slot re-warm on every generate (proc-015). Their
            // independent leases survive freeNativePlanHandle; every executor lease is released.
            freeNativePlanHandle("PLAN_RECOMPILATION");
            configuredHandleAddresses.clear();
            mutableExternalInputsConfiguredHandleAddresses.clear();

            // --- Disk cache: try loading serialized plan bytes from disk ---
            byte[] serialized = null;
            long structureHash = 0;
            boolean loadedFromDiskCache = false;

            if (DspPlanDiskCache.isEnabled() && !DspPlanDiskCache.isForceRecompile()) {
                // Try model-identity lookup first (works without serializing the plan).
                // Pass the compiled slots themselves (not just the count) so the identity
                // hash is a true structural fingerprint — op name/args/wiring per slot —
                // and can no longer collide across structurally different graphs that
                // happen to share output names, external input keys and slot count.
                //
                // Deliberately NOT keyed by GraphExecutionMode: DynamicShapePlanCompiler.compile()
                // has zero GraphExecutionMode references, so this hash (and plan.serialize()'s
                // bytes) are mode-independent by construction — see DspPlanDiskCache's
                // computeModelIdentityHash javadoc and ADR-0115's "Tier 0 comes free" section.
                // Mode-dependent compilation happens downstream, natively, and is already
                // correctly isolated per mode by NativePlanCache::Key::graphExecutionMode.
                byte[] diskBytes = DspPlanDiskCache.tryLoadByModelIdentity(
                        plan.getRequestedOutputs(), plan.getExternalInputKeys(),
                        plan.getSlots());
                if (diskBytes != null && DynamicShapePlan.isValidSerializedPlan(diskBytes)) {
                    // Validate the cached plan matches the current graph structure.
                    // The model identity hash only covers variable names and slot count,
                    // so graphs with different iArgs (e.g. different reshape dimensions)
                    // can collide. Serialize the current plan and compare structure hashes
                    // to catch stale cache entries.
                    byte[] freshSerialized = plan.serialize();
                    long freshHash = DynamicShapePlan.computeStructureHash(freshSerialized);
                    long diskHash = DynamicShapePlan.computeStructureHash(diskBytes);
                    if (freshHash == diskHash && Arrays.equals(freshSerialized, diskBytes)) {
                        // Accept only byte-identical disk plans. The structure hash covers graph
                        // structure but was never a uniqueness guarantee for the captured slot
                        // inventory (the stale-cache comment below already documents iArgs
                        // collisions). Proc-004 showed hash-equal but byte-different in practice:
                        // the disk plan was adopted and the run's first matmul exceeded its
                        // device cap. Identical bytes guarantee the exact plan that previously
                        // validated; anything else must recompile from the current plan.
                        serialized = diskBytes;
                        structureHash = diskHash;
                        loadedFromDiskCache = true;
                        log.info("Native executor: loaded plan from disk cache (model identity hit, byte-identical, {} bytes)", diskBytes.length);
                    } else {
                        log.info("Native executor: disk cache plan STALE (bytes differ: disk=0x{} fresh=0x{}), recompiling",
                                Long.toHexString(diskHash), Long.toHexString(freshHash));
                        serialized = freshSerialized;
                        structureHash = freshHash;
                    }
                }
            }

            if (serialized == null) {
                serialized = plan.serialize();
                if (serialized == null || serialized.length == 0) {
                    nativeExecutorFailed = true;
                    throw new RuntimeException("Native executor: plan serialization returned empty. " +
                            "Cannot compile native plan. No fallback permitted.");
                }
                structureHash = DynamicShapePlan.computeStructureHash(serialized);
            }

            // Cache inputs for shape-keyed dispatch. The actual native plan handle is
            // obtained per-execute through the C++ NativePlanCache; placeholder arrays
            // aren't required to be bound at compile time (they arrive via sd.output(Map)).
            List<String> sortedOutputs = new ArrayList<>(plan.getRequestedOutputs());
            Collections.sort(sortedOutputs);

            String[] extKeys = plan.getExternalInputKeys();
            // Hash ALL external input shapes into the plan cache key, not just
            // placeholders. Any external shape change (KV cache growth, attention
            // mask resize, etc.) must dispatch to a different plan instance.
            // Intermediates are deterministic from externals, so only externals matter.
            List<String> phKeys = new ArrayList<>();
            for (int pi = 0; pi < extKeys.length; pi++) {
                phKeys.add(extKeys[pi]);
            }

            cachedSerializedPlan = serialized;
            cachedSortedOutputs = sortedOutputs.toArray(new String[0]);
            cachedPhKeys = phKeys.toArray(new String[0]);

            // --- Disk cache: store serialized plan bytes to disk ---
            // Store whenever this compile is fresh (not loaded from disk): the byte-identity
            // gate above means a hash match with differing bytes recompiles every start until
            // the entry is refreshed. exists() previously blocked that refresh, leaving a
            // stale entry permanently shadowing the current plan under the same hash.
            if (DspPlanDiskCache.isEnabled() && !loadedFromDiskCache) {
                String outputSetStr = String.join(",", cachedSortedOutputs);
                DspPlanDiskCache.store(structureHash, serialized,
                        plan.getSlots().length, extKeys.length,
                        plan.getRequestedOutputs().size(), outputSetStr);
            }
            // Model identity index is updated whenever this plan was compiled fresh
            // (bytes may already exist on disk from a prior run — only the index entry
            // is missing). Gating on exists(structureHash) left poisoned single-hash
            // index entries permanently shadowing newer valid plans for multi-shape
            // models (one plan per distinct prompt length).
            if (DspPlanDiskCache.isEnabled() && !loadedFromDiskCache) {
                DspPlanDiskCache.storeModelIdentityIndex(
                        plan.getRequestedOutputs(), extKeys, plan.getSlots(), structureHash);
            }

            cachedCudaGraphsEnabled = !cudaGraphsFailed && !"false".equalsIgnoreCase(
                    System.getProperty(ND4JSystemProperties.DSP_CUDA_GRAPHS_ENABLED, "true"));

            cachedJitModeInt = restoreJitModeInt();

            cachedExecTiming = executionTimingOverride != null
                    ? executionTimingOverride
                    : isExecutionTimingEnabledByDefault();
            cachedTraceEnabled = traceEnabledOverride != null
                    ? traceEnabledOverride
                    : System.getProperty(ND4JSystemProperties.DSP_TRACE) != null;

            nativePlanSource = plan;
            nativeExecutorFailed = false;
            maxAllocationConfigured = false;
            nativeExecutionDevice = -1;
            log.debug("Native executor: compiled plan with {} slots, {} external inputs, {} outputs (cudaGraphs={}, nativeFrozen={})",
                    plan.getSlots().length, plan.getExternalInputKeys().length,
                    plan.getRequestedOutputs().size(), cachedCudaGraphsEnabled, isShapesFrozen());
            DspDiagnostics.record(DspDiagnostics.COMPILE,
                    "Java: compiled native plan " + plan.getSlots().length + " slots, " +
                    plan.getExternalInputKeys().length + " inputs, " +
                    plan.getRequestedOutputs().size() + " outputs (dispatch deferred to execute time)");

            // Hold strong references to ALL constant DataBuffers used by this plan.
            // This prevents session cleanup (destroySession / closePooledResources) from
            // closing constants that are shared across multiple plans (e.g., vision encoder
            // + decoder). The protection set is checked by all cleanup paths.
            protectedConstantBuffers = new IdentityHashMap<>();
            int protectedCount = 0;
            for (int i = 0; i < extKeys.length; i++) {
                SDVariable var = resolveExternalVariable(plan, extKeys[i]);
                if (var != null && (var.getVariableType() == VariableType.CONSTANT || var.getVariableType() == VariableType.VARIABLE)) {
                    for (INDArray arr : peekAllVariableCopies(var)) {
                        if (arr != null && arr.data() != null && !arr.data().wasClosed()) {
                            protectedConstantBuffers.put(arr.data(), Boolean.TRUE);
                            protectedCount++;
                        }
                    }
                }
            }
            if (protectedCount > 0) {
                log.debug("Native executor: protecting {} constant/variable DataBuffers for plan lifetime", protectedCount);
            }
        }

        GraphExecutionMode resolvedMode = resolveRequestedGraphExecutionMode(requestedMode);
        boolean tritonAvailable = isTritonAvailable(nativeOps);
        GraphExecutionMode effectiveMode = resolveEffectiveGraphExecutionMode(
                resolvedMode, tritonAvailable, fallbackToAutoIfTritonUnavailable);
        if (resolvedMode == GraphExecutionMode.TRITON && effectiveMode == GraphExecutionMode.AUTO) {
            log.warn("Native executor: TRITON mode requested but Triton is unavailable; falling back to AUTO");
        }

        cachedEffectiveGraphModeCode = effectiveMode.getNativeCode();
        configuredGraphExecutionMode = effectiveMode;
        // Invalidate any previously-configured handles so the new mode is re-applied
        // to every handle the NativePlanCache returns on the next redispatch.
        configuredHandleAddresses.clear();
        mutableExternalInputsConfiguredHandleAddresses.clear();
        log.debug("Native executor: mode resolution requested={} resolved={} effective={} tritonAvailable={} fallbackToAuto={}",
                requestedMode, resolvedMode, effectiveMode, tritonAvailable, fallbackToAutoIfTritonUnavailable);
        DspDiagnostics.record(DspDiagnostics.BACKEND,
                "Java: mode resolution requested=" + requestedMode + " effective=" + effectiveMode +
                " triton=" + tritonAvailable + " (applied lazily on first redispatch)");

        return effectiveMode;
        } finally {
            restoreCallerDeviceAfterTeardown(callerDevice);
            nativeExecLock.unlock();
        }
    }

    private GraphExecutionMode resolveRequestedGraphExecutionMode(GraphExecutionMode requestedMode) {
        // Explicit AUTO is property-overridable (proc-068): AUTO means "auto-select",
        // so an explicit -Dnd4j.dsp.graphExecutionMode=CUDA_GRAPHS must take effect
        // even when a caller (e.g. the eager BenchmarkConfig compile) passes AUTO.
        // Without this, plans are born AUTO and execute()'s property-based check
        // recompiles every plan (double compile), and parked-plan restores are
        // rejected on parkedMode(CUDA_GRAPHS) vs requested(AUTO).
        if (requestedMode != null && requestedMode != GraphExecutionMode.AUTO) {
            return requestedMode;
        }

        GraphExecutionMode gem = sd.getGraphExecutionMode();
        String gemStr = System.getProperty(ND4JSystemProperties.DSP_GRAPH_EXECUTION_MODE);
        if (gemStr != null) {
            try {
                try {
                    gem = GraphExecutionMode.valueOf(gemStr.toUpperCase());
                } catch (IllegalArgumentException nameEx) {
                    gem = GraphExecutionMode.fromNativeCode(Integer.parseInt(gemStr));
                }
            } catch (Exception e) {
                log.warn("Invalid graph execution mode '{}', using {}", gemStr, gem);
            }
        }
        return gem;
    }

    /**
     * Resolve only policy owned by the Java layer. NativeDynamicShapePlan is the
     * authority for backend capability selection because it can discover both GPU
     * and CPU graph backends (oneDNN, OpenVINO, Arm Compute, MLIR, NNAPI, MLX).
     */
    static GraphExecutionMode resolveEffectiveGraphExecutionMode(
            GraphExecutionMode resolvedMode,
            boolean tritonAvailable,
            boolean fallbackToAutoIfTritonUnavailable) {
        if (resolvedMode == GraphExecutionMode.TRITON &&
                fallbackToAutoIfTritonUnavailable &&
                !tritonAvailable) {
            return GraphExecutionMode.AUTO;
        }
        return resolvedMode;
    }

    /**
     * Re-derive the JIT mode integer from the system property, exactly as the
     * fresh-compile path does (proc-049: the restore branch previously left the
     * teardown's default, letting per-plan settings drift across a park/restore).
     */
    private int restoreJitModeInt() {
        String jitModeStr = System.getProperty(ND4JSystemProperties.DSP_JIT_MODE, "graph");
        if ("graph".equalsIgnoreCase(jitModeStr)) {
            return -1;  // leave default
        } else if ("jit".equalsIgnoreCase(jitModeStr)) {
            return 1;
        } else if ("graph+jit".equalsIgnoreCase(jitModeStr)) {
            return 2;
        } else if ("off".equalsIgnoreCase(jitModeStr)
                || "none".equalsIgnoreCase(jitModeStr)
                || "false".equalsIgnoreCase(jitModeStr)) {
            return 3;  // JIT disabled (no runtime graph-backend compilation)
        }
        return 0;  // GRAPH_ONLY fallback
    }

    /**
     * Rebuild the protected constant/variable DataBuffer set for a (re)adopted plan —
     * identical to the fresh-compile protection loop. Restored plans must not rely on
     * a protection set left over from the previous plan's teardown (it is nulled there).
     */
    private void rebuildProtectedConstantBuffers(DynamicShapePlan plan) {
        if (plan == null) {
            protectedConstantBuffers = null;
            return;
        }
        String[] extKeys = plan.getExternalInputKeys();
        if (extKeys == null || extKeys.length == 0) {
            protectedConstantBuffers = new IdentityHashMap<>();
            return;
        }
        IdentityHashMap<DataBuffer, Boolean> rebuilt = new IdentityHashMap<>();
        int protectedCount = 0;
        for (String extKey : extKeys) {
            SDVariable var = resolveExternalVariable(plan, extKey);
            if (var != null && (var.getVariableType() == VariableType.CONSTANT
                    || var.getVariableType() == VariableType.VARIABLE)) {
                for (INDArray arr : peekAllVariableCopies(var)) {
                    if (arr != null && arr.data() != null && !arr.data().wasClosed()) {
                        rebuilt.put(arr.data(), Boolean.TRUE);
                        protectedCount++;
                    }
                }
            }
        }
        protectedConstantBuffers = rebuilt;
        if (protectedCount > 0) {
            log.info("Native executor: protecting {} constant/variable DataBuffers for restored plan", protectedCount);
        }
    }

    /**
     * Backend Triton capability query. A failing native query propagates: reporting it as
     * "unavailable" would silently downgrade a TRITON request to AUTO and hide the failure.
     */
    private boolean isTritonAvailable(NativeOps nativeOps) {
        return nativeOps.isTritonAvailable();
    }

    /**
     * Compute a hash of current external shape-info descriptors.
     * Used to detect when native cache identity changes between frozen executions
     * so that the executor can switch between shape-keyed plans in the C++ cache.
     *
     * @param placeholderArrays the placeholder name → array map from sd.output()
     * @return a hash combining all placeholder shape info, or 0 if no placeholders
     */
    private long computePlaceholderShapeHash(Map<String, INDArray> placeholderArrays) {
        if (cachedPhKeys == null || cachedPhKeys.length == 0) return 0;
        long hash = 17;
        // D1a per-token trim: once shapes are frozen, only DYNAMIC-shape external inputs
        // (placeholders + derived KV/mask + integral control) can change shape between
        // tokens. Constant weights have fixed shapes, so hashing all ~N ext inputs (incl.
        // every weight) each token is wasted work (thousands of map lookups/token on VLM).
        // When the frozen classifier is built, hash only that dynamic subset (indices into
        // cachedPhKeys, which mirrors getExternalInputKeys()); otherwise fall back to all
        // keys (pre-freeze / classifier absent). Excluding fixed-shape weights cannot change
        // the hash's ability to distinguish dynamic-shape configs; the bounds guard + fallback
        // keep it safe if indices ever misalign.
        final int[][] dynIdxGroups = (placeholderIndices != null)
                ? new int[][]{ placeholderIndices, frozenDerivedExternalInputIndices, frozenControlInputIndices }
                : null;
        if (dynIdxGroups != null) {
            for (int[] group : dynIdxGroups) {
                if (group == null) continue;
                for (int gi : group) {
                    if (gi < 0 || gi >= cachedPhKeys.length) continue;
                    hash = hashPlaceholderKeyShape(placeholderArrays, hash, cachedPhKeys[gi]);
                }
            }
            return hash;
        }
        for (String phKey : cachedPhKeys) {
            hash = hashPlaceholderKeyShape(placeholderArrays, hash, phKey);
        }
        return hash;
    }

    /**
     * Fold the raw shape-info words into the running plan-cache hash. Native
     * dispatch hashes rank, dimensions, strides, dtype/order, and extras; using
     * the same Java shape-info payload avoids treating a stride/order/dtype
     * change as a same-shape lease lookup. Both sides skip the legacy
     * element-wise-stride word (second to last): an op's output and a fresh array
     * with the same layout differ only there, and must reach the same plan.
     */
    private long hashPlaceholderKeyShape(Map<String, INDArray> placeholderArrays, long hash, String phKey) {
        INDArray arr = placeholderArrays != null ? placeholderArrays.get(phKey) : null;
        if (arr == null) {
            SDVariable v = sd.getVariable(phKey);
            arr = v != null ? peekVariableArray(v) : null;
        }
        if (arr != null) {
            long[] shapeInfo = arr.shapeInfoJava();
            if (shapeInfo != null) {
                int ewsWord = shapeInfo.length - 2;
                for (int w = 0; w < shapeInfo.length; w++) {
                    if (w != ewsWord) hash = hash * 31 + shapeInfo[w];
                }
            } else {
                hash = hash * 31 - 1;
            }
        } else {
            hash = hash * 31;
        }
        return hash;
    }

    /**
     * Compute the stable shape identity used for native-plan lease ownership.
     *
     * <p>The execution redispatch hash may intentionally omit fixed-shape inputs
     * after the frozen classifier is built. Lease ownership cannot use that
     * optimized form because the classifier transition would look like a new
     * shape and acquire a second native pin for the same plan.</p>
     */
    private long computeStablePlaceholderShapeHash(Map<String, INDArray> placeholderArrays) {
        if (cachedPhKeys == null || cachedPhKeys.length == 0) return 0;
        long hash = 17;
        for (String phKey : cachedPhKeys) {
            hash = hashPlaceholderKeyShape(placeholderArrays, hash, phKey);
        }
        return hash;
    }

    /**
     * Re-dispatch through the C++ NativePlanCache using the current placeholder
     * shape-info pointers. The cache is O(1) for matching shapes (returns the same
     * plan handle) and swaps to a different cached plan when shapes differ. This is
     * what makes shape drift safe — each (outputs, shape-sig) pair gets its own
     * NativeDynamicShapePlan with its own immutable slots.
     *
     * <p>Must be called at the start of every executeNative() after compileNativePlan()
     * has cached the serialized plan bytes and output/placeholder key lists.
     *
     * @param isShapeChangeExpected true when caller detected that the placeholder shape hash
     *        changed since the last dispatch. When true, the C++ cache may return a different
     *        plan handle for this executor's frozen multi-plan switch. This remains the same
     *        borrower: the executor pins every acquired handle until reset, and the native
     *        staging path refreshes runtime inputs without discarding captured plan state.
     */
    /**
     * Evict least-recently-used pinned plan leases — other than the pending identity and the
     * currently active handle — while the projected pinned total exceeds the lease budget.
     *
     * <p>Pinning a native plan blocks the native cache's capacity-based LRU eviction for that
     * plan, so the executor must manage capacity for its own leases. Cost per identity is the
     * estimated device bytes held by that plan (external input buffers plus any KV slot max
     * sizes recorded against it). The incoming lease's cost is included in the projection so a
     * large new plan forces ejection BEFORE it is pinned.</p>
     *
     * @param pendingIdentity identity about to be leased (never evicted)
     */
    void evictPinnedLeasesForCapacity(PlanLeaseKey pendingIdentity) {
        long budget = planLeaseBudgetBytes();
        // A post-switch check already includes the incoming lease in total.
        long incomingCost = pinnedLeaseEstimatedBytes.containsKey(pendingIdentity)
                ? 0L : defaultLeaseCostEstimateBytes();
        // Costs recorded at lease time cover only external inputs; executed plans hold far
        // larger slot intermediates. Refresh from measured owned bytes BEFORE the budget
        // decision, or the projection stays near zero and eviction never fires.
        refreshPinnedLeaseCosts();
        long total = 0;
        for (Long bytes : pinnedLeaseEstimatedBytes.values()) total += bytes;

        if (total + incomingCost <= budget) return;

        List<PlanLeaseKey> lruOrder = new ArrayList<>();
        pinnedLeaseLastUseNanos.entrySet().stream()
                .filter(e -> pinnedPlanHandlesByIdentity.containsKey(e.getKey()))
                .filter(e -> !e.getKey().equals(pendingIdentity))
                .sorted(Map.Entry.comparingByValue())
                .forEach(e -> lruOrder.add(e.getKey()));

        NativeOps nativeOps = NativeOpsHolder.getInstance().getDeviceNativeOps();
        Pointer cache = nativePlanCacheHandle != null && !nativePlanCacheHandle.isNull()
                ? nativePlanCacheHandle : sd.getOrCreateNativePlanCache();

        boolean evictedAny = false;
        for (PlanLeaseKey victim : lruOrder) {
            if (total + incomingCost <= budget) break;
            Long handleAddress = pinnedPlanHandlesByIdentity.get(victim);
            if (handleAddress == null || hasNativeBinding(handleAddress)) continue;
            if (nativePlanHandle != null && nativePlanHandle.address() == handleAddress.longValue()) {
                continue; // never evict the currently active plan
            }
            Pointer handle = pinnedPlanHandles.get(handleAddress.longValue());
            if (handle == null) continue;
            // Costs were refreshed from measured owned bytes above; the recorded
            // value is the real device footprint this eviction frees.
            long evictedBytes = pinnedLeaseEstimatedBytes.getOrDefault(victim, 0L);
            // Fail closed if release/close/unpin fails. Keep the remaining lease and cost
            // visible rather than admitting an incoming plan against imaginary headroom.
            if (nativeMutableReplicaCaches.containsKey(handle.address())) {
                prepareMutableReplicaRelease(nativeOps, handle);
            } else {
                // Native-only migration copies and intermediates also consume
                // capacity. Unpin alone deliberately does not evict the native cache.
                releaseCopiedNativeResources(nativeOps, handle);
                detachMigrationContext(nativeOps);
            }
            nativeOps.unpinNativePlan(cache, handle);
            pinnedPlanHandles.remove(handleAddress.longValue());
            pinnedPlanHandlesByIdentity.remove(victim);
            pinnedLeaseLastUseNanos.remove(victim);
            pinnedLeaseEstimatedBytes.remove(victim);
            // Borrowed caller placeholders/weights are only detached, never closed.
            retainedExternalInputsByPlanHandle.remove(handleAddress.longValue());
            configuredHandleAddresses.remove(handleAddress.longValue());
            mutableExternalInputsConfiguredHandleAddresses.remove(handleAddress.longValue());
            total = Math.max(0, total - evictedBytes);
            evictedAny = true;
            log.info("Capacity-based plan ejection: unpinned lease {} (estimated {} MB) — "
                            + "projected pinned total now {} MB of {} MB budget",
                    victim, evictedBytes / (1024 * 1024), total / (1024 * 1024), budget / (1024 * 1024));
        }
        if (evictedAny && cache != null && !cache.isNull()) {
            // Reclaim unpinned victims immediately instead of waiting for a later cache miss
            // so the incoming plan does not spike RSS on top of unpinned plans.
            nativeOps.trimNativePlanCacheHandle(cache, budget);
        }
    }

    /**
     * Unpin all cached plan leases except the currently active plan handle (and any handle
     * referenced by an open native execution binding) so the native plan cache can passivate
     * or evict them immediately under memory pressure.
     *
     * @return number of inactive leases released
     */
    public int releaseInactivePinnedLeases() {
        nativeExecLock.lock();
        try {
            if (pinnedPlanHandlesByIdentity.isEmpty()) {
                return 0;
            }
            NativeOps nativeOps = NativeOpsHolder.getInstance().getDeviceNativeOps();
            Pointer cache = nativePlanCacheHandle != null && !nativePlanCacheHandle.isNull()
                    ? nativePlanCacheHandle : sd.getNativePlanCache();
            if (cache == null || cache.isNull()) {
                return 0;
            }
            int released = 0;
            List<PlanLeaseKey> keys = new ArrayList<>(pinnedPlanHandlesByIdentity.keySet());
            for (PlanLeaseKey key : keys) {
                Long handleAddress = pinnedPlanHandlesByIdentity.get(key);
                if (handleAddress == null || hasNativeBinding(handleAddress)) continue;
                if (nativePlanHandle != null && nativePlanHandle.address() == handleAddress.longValue()) {
                    continue;
                }
                Pointer handle = pinnedPlanHandles.get(handleAddress.longValue());
                if (handle == null) continue;
                if (nativeMutableReplicaCaches.containsKey(handle.address())) {
                    prepareMutableReplicaRelease(nativeOps, handle);
                } else {
                    releaseCopiedNativeResources(nativeOps, handle);
                    detachMigrationContext(nativeOps);
                }
                nativeOps.unpinNativePlan(cache, handle);
                pinnedPlanHandles.remove(handleAddress.longValue());
                pinnedPlanHandlesByIdentity.remove(key);
                pinnedLeaseLastUseNanos.remove(key);
                pinnedLeaseEstimatedBytes.remove(key);
                retainedExternalInputsByPlanHandle.remove(handleAddress.longValue());
                configuredHandleAddresses.remove(handleAddress.longValue());
                mutableExternalInputsConfiguredHandleAddresses.remove(handleAddress.longValue());
                released++;
            }
            return released;
        } finally {
            nativeExecLock.unlock();
        }
    }

    /**
     * Estimate the device bytes held by a pinned plan lease.
     *
     * <p>External input arrays are borrowed caller storage, not plan-owned
     * footprint — charging them alone once recorded lease costs of only a few KB
     * while real plans hold hundreds of MB, so capacity ejection never fired in
     * real e2e runs. Every pinned plan carries structure (2527 slots on Gemma),
     * workspaces, and captured replay state; the DEFAULT floor is the
     * conservative minimum, refreshed upward from measured owned array bytes at
     * eviction time.</p>
     */
    private long estimateLeaseCostBytes() {
        long inputs = 0;
        if (externalInputs != null) {
            for (INDArray arr : externalInputs) {
                if (arr != null) inputs += (long) arr.length() * arr.dataType().width();
            }
        }
        return defaultLeaseCostEstimateBytes() + inputs;
    }

    private boolean usesMeasuredLeaseFootprint() {
        AffinityManager affinity = Nd4j.getAffinityManager();
        int device = nativeExecutionDevice >= 0
                ? nativeExecutionDevice : affinity.getDeviceForCurrentThread();
        DeviceType deviceType = affinity.getDeviceType(device);
        // Only CUDA/ROCm plans hold hidden per-plan capture and cuBLAS workspaces
        // (~512 MiB) outside getPlanOwnedArrayBytes(). CPU and Vulkan plans have no
        // such workspaces, so their real owned array bytes + a small metadata floor
        // reflect actual residency without falsely evicting pooled plans (e.g. multi-shape
        // TTS on desktop or Pi 4B Vulkan).
        return deviceType == DeviceType.CPU || deviceType == DeviceType.VULKAN_GPU;
    }

    private long defaultLeaseCostEstimateBytes() {
        return usesMeasuredLeaseFootprint()
                ? DEFAULT_LIGHTWEIGHT_LEASE_COST_ESTIMATE_BYTES
                : DEFAULT_LEASE_COST_ESTIMATE_BYTES;
    }

    /**
     * Measure the arrays a pinned plan allocated itself. Slots are allocated
     * lazily on first execution, so this is only meaningful for plans that have
     * run at least once — exactly the case that matters for eviction of LRU
     * victims. Never walk the slots from here: this runs between that plan's
     * calls, when a slot may still hold a caller's input or a view of one that
     * the caller has already freed. Workspaces are left out because
     * DEFAULT_LEASE_COST_ESTIMATE_BYTES already stands in for them; charging the
     * per-device capture and cuBLAS workspaces as well admits fewer resident
     * leases than the budget was calibrated for, so shape switches eject leases
     * the caller is about to revisit. Returns 0 when the handle is not a pinned
     * lease or nothing has been allocated.
     */
    private long measurePlanOwnedBytes(PlanLeaseKey victim) {
        Long handleAddress = pinnedPlanHandlesByIdentity.get(victim);
        if (handleAddress == null) return 0;
        Pointer handle = pinnedPlanHandles.get(handleAddress.longValue());
        if (handle == null) return 0;
        NativeOps nativeOps = NativeOpsHolder.getInstance().getDeviceNativeOps();
        long ownedArrays = Math.max(0L, nativeOps.getPlanOwnedArrayBytes(handle));
        long estimatedOwned = Math.max(0L, nativeOps.getPlanEstimatedOwnedBytes(handle));
        return Math.max(ownedArrays, estimatedOwned);
    }

    /** Fallback per-lease cost on CUDA/ROCm GPUs with hidden capture/cuBLAS workspaces (0.5 GiB). */
    private static final long DEFAULT_LEASE_COST_ESTIMATE_BYTES = 512L * 1024 * 1024;
    /** Fallback per-lease cost on CPU/Vulkan backends without capture/cuBLAS workspaces (64 MiB). */
    private static final long DEFAULT_LIGHTWEIGHT_LEASE_COST_ESTIMATE_BYTES = 64L * 1024 * 1024;
    /** Floor for measured CPU/Vulkan lease cost after execution (16 MiB). */
    private static final long MIN_MEASURED_LIGHTWEIGHT_LEASE_BYTES = 16L * 1024 * 1024;

    /**
     * Refresh every pinned lease's recorded cost from its measured owned array bytes.
     * Costs recorded at lease time cover only the external input buffers; the
     * slot intermediates an executed plan holds (KV caches, fused activations)
     * are the dominant device footprint and only exist after that plan has run.
     * On CUDA/ROCm GPUs this is monotone above the workspace floor; on CPU and
     * Vulkan backends (which have no CUDA capture/cuBLAS workspaces), once owned
     * bytes are measured we record the real measured footprint so pooled plans
     * are not falsely evicted against a 512 MiB CUDA workspace floor.
     */
    private void refreshPinnedLeaseCosts() {
        boolean measuredFootprint = usesMeasuredLeaseFootprint();
        for (PlanLeaseKey identity : pinnedPlanHandlesByIdentity.keySet().toArray(new PlanLeaseKey[0])) {
            long measured = measurePlanOwnedBytes(identity);
            if (measured <= 0) continue;
            if (measuredFootprint) {
                pinnedLeaseEstimatedBytes.put(identity, Math.max(measured, MIN_MEASURED_LIGHTWEIGHT_LEASE_BYTES));
            } else {
                pinnedLeaseEstimatedBytes.merge(identity, measured, Math::max);
            }
        }
    }

    /**
     * Resolve the lease identity whose pinned handle matches the given handle address.
     *
     * @param handle native plan handle to look up
     * @return the owning identity, or null when the handle is not a pinned lease
     */
    private PlanLeaseKey leaseIdentityForHandle(Pointer handle) {
        if (handle == null || handle.isNull()) return null;
        long address = handle.address();
        for (Map.Entry<PlanLeaseKey, Long> entry : pinnedPlanHandlesByIdentity.entrySet()) {
            if (entry.getValue() != null && entry.getValue().longValue() == address) {
                return entry.getKey();
            }
        }
        return null;
    }

    /** Byte width for the KV cost estimate; falls back to 2 bytes (FP16) when unknown. */
    private static int dataTypeWidthOrDefault() {
        try {
            return Nd4j.dataType().width();
        } catch (Throwable ignore) {
            return 2;
        }
    }

    void redispatchForCurrentShapes(Map<String, INDArray> placeholderArrays,
                                            boolean isShapeChangeExpected) {
        if (cachedSerializedPlan == null) {
            throw new IllegalStateException(
                "redispatchForCurrentShapes: plan not compiled yet — " +
                "compileNativePlan() must run before executeNative().");
        }
        NativeOps nativeOps = NativeOpsHolder.getInstance().getDeviceNativeOps();
        requireCurrentDispatchAbi(nativeOps);
        Pointer cache = sd.getOrCreateNativePlanCache();
        if (nativePlanCacheHandle == null || nativePlanCacheHandle.isNull()) {
            nativePlanCacheHandle = cache;
        } else if (nativePlanCacheHandle.address() != cache.address()) {
            if (!pinnedPlanHandles.isEmpty()) {
                throw new IllegalStateException("Native plan cache changed while this executor still owns "
                        + pinnedPlanHandles.size() + " lease(s): borrowed=0x"
                        + Long.toHexString(nativePlanCacheHandle.address()) + ", current=0x"
                        + Long.toHexString(cache.address()));
            }
            nativePlanCacheHandle = cache;
        }

        BytePointer planBytes = new BytePointer(cachedSerializedPlan);
        BytePointer[] namePointers = new BytePointer[cachedSortedOutputs.length];
        for (int ni = 0; ni < cachedSortedOutputs.length; ni++) {
            // BytePointer(String) appends a NUL terminator, which is required for
            // the C++ std::string(const char*) constructor to read the correct string.
            // BytePointer(byte[]) does NOT append NUL, causing std::string to read
            // garbage bytes past the end, producing unstable outputSetHash values
            // and triggering unnecessary plan re-creation every ~20 decode steps.
            namePointers[ni] = new BytePointer(cachedSortedOutputs[ni]);
        }
        PointerPointer outputNamesPtr = cachedSortedOutputs.length == 0
                ? new PointerPointer(0)
                : new PointerPointer(namePointers);

        List<Pointer> phPtrs = new ArrayList<>();
        for (String phKey : cachedPhKeys) {
            INDArray arr = placeholderArrays != null ? placeholderArrays.get(phKey) : null;
            if (arr == null) {
                SDVariable v = sd.getVariable(phKey);
                arr = v != null ? peekVariableArray(v) : null;
            }
            // NOTE: closed arrays are safe to shape-key here — shape-info buffers are
            // ConstantShapeHelper-owned and outlive the array's DataBuffer, and the key
            // must stay stable across a borrower's close/reopen of same-shaped inputs
            // (rerouting closed arrays to the any-shape sentinel changed plan cache
            // keys and regressed lifecycle/staleness gates).
            if (arr == null || arr.shapeInfoDataBuffer() == null) {
                // Empty constants (e.g., scalar placeholders compiled as EMPTY_CONSTANT)
                // may have no backing array at execute time. Use a Pointer(0) as the
                // shape sentinel — the C++ cache key treats null shape pointers as "any shape"
                // which is correct for empty/scalar constants whose shape never changes.
                phPtrs.add(new Pointer());
                continue;
            }
            phPtrs.add(arr.shapeInfoDataBuffer().addressPointer());
        }
        PointerPointer phPtrsPacked = phPtrs.isEmpty()
                ? new PointerPointer(0)
                : new PointerPointer(phPtrs.toArray(new Pointer[0]));

        try {
            // Pass mode as part of cache key — each mode gets its own plan (one flow).
            int modeForDispatch = cachedEffectiveGraphModeCode >= 0
                    ? cachedEffectiveGraphModeCode : 0;
            // A cache lease is acquired once per executor/shape/mode identity. The native
            // cache increments its reference count for newBorrower=1 and leaves
            // the count unchanged for same-executor same-identity redispatch. This
            // preserves both sides of an A/B/A frozen switch without accumulating
            // one pin per token. Use the stable all-input identity here so the
            // post-freeze dynamic-subset optimization cannot reacquire a lease
            // for the same native plan.
            long dispatchShapeHash = computeStablePlaceholderShapeHash(placeholderArrays);
            PlanLeaseKey leaseIdentity = new PlanLeaseKey(dispatchShapeHash, modeForDispatch);
            Long leasedHandleAddress = pinnedPlanHandlesByIdentity.get(leaseIdentity);
            boolean leaseAlreadyHeld = leasedHandleAddress != null;
            int newBorrower = leaseAlreadyHeld ? 0 : 1;
            if (newBorrower != 0) {
                evictPinnedLeasesForCapacity(leaseIdentity);
            }
            Pointer newHandle = nativeOps.dispatchNativePlan(
                    cache,
                    planBytes, cachedSerializedPlan.length,
                    outputNamesPtr, cachedSortedOutputs.length,
                    phPtrsPacked, phPtrs.size(),
                    modeForDispatch, newBorrower);
            if (newHandle == null || newHandle.isNull()) {
                String cppError = null;
                try {
                    cppError = nativeOps.lastErrorMessage();
                } catch (Throwable t) {
                    // swallow - diagnostic only
                }
                StringBuilder hex = new StringBuilder();
                for (int i = 0; i < cachedSerializedPlan.length; i++) {
                    if (i % 16 == 0) hex.append(String.format("%n  %04d: ", i));
                    hex.append(String.format("%02x ", cachedSerializedPlan[i] & 0xff));
                }
                throw new RuntimeException(
                    "redispatchForCurrentShapes: dispatchNativePlan returned null. " +
                    "C++ lastErrorMessage=" + (cppError != null && !cppError.isEmpty() ? cppError : "(empty)") +
                    " — planBytes=" + cachedSerializedPlan.length +
                    " outputs=" + cachedSortedOutputs.length +
                    " placeholders=" + phPtrs.size() +
                    " hexDump:" + hex);
            }
            boolean leaseRotated = false;
            if (leaseAlreadyHeld && leasedHandleAddress.longValue() != newHandle.address()) {
                // NativePlanCache::Key also includes threadId and ADR-0168 dispatchFingerprint
                // (routing policy, numerics permissions, helper config, Triton scope). When a
                // configuration change (e.g. BenchmarkConfigApplier) or thread change rotates
                // the native key for the same (shapeHash, mode), adopt the new handle and
                // retire the superseded inactive lease.
                leaseRotated = true;
                long oldAddr = leasedHandleAddress.longValue();
                log.info("redispatchForCurrentShapes: native cache rotated lease for (shapeHash={}, mode={}) "
                                + "from 0x{} to 0x{} (dispatch epoch or thread changed)",
                        dispatchShapeHash, modeForDispatch,
                        Long.toHexString(oldAddr), Long.toHexString(newHandle.address()));
                if (!pinnedPlanHandles.containsKey(newHandle.address())) {
                    pinnedPlanHandles.put(newHandle.address(), newHandle);
                }
                pinnedPlanHandlesByIdentity.put(leaseIdentity, newHandle.address());
                pinnedLeaseLastUseNanos.put(leaseIdentity, System.nanoTime());
                pinnedLeaseEstimatedBytes.put(leaseIdentity, estimateLeaseCostBytes());
                boolean oldIsActiveNative = nativePlanHandle != null && !nativePlanHandle.isNull()
                        && nativePlanHandle.address() == oldAddr;
                if (!oldIsActiveNative && !hasNativeBinding(oldAddr)
                        && !pinnedPlanHandlesByIdentity.containsValue(oldAddr)) {
                    Pointer oldHandle = pinnedPlanHandles.remove(oldAddr);
                    if (oldHandle != null) {
                        prepareMutableReplicaRelease(nativeOps, oldHandle);
                        nativeOps.unpinNativePlan(cache, oldHandle);
                    }
                    retainedExternalInputsByPlanHandle.remove(oldAddr);
                    configuredHandleAddresses.remove(oldAddr);
                    mutableExternalInputsConfiguredHandleAddresses.remove(oldAddr);
                }
            } else if (newBorrower != 0) {
                // Track each lease exactly once per executor/shape/mode. Frozen multi-plan
                // switches intentionally retain both handles until the executor is reset or
                // capacity-based ejection removes an inactive lease.
                if (pinnedPlanHandles.containsKey(newHandle.address())) {
                    // The executor already holds this handle's lease without this identity (a
                    // restored parked plan adopts its park-time lease). One lease per handle:
                    // return the one this dispatch just acquired.
                    nativeOps.unpinNativePlan(cache, newHandle);
                } else {
                    pinnedPlanHandles.put(newHandle.address(), newHandle);
                }
                pinnedPlanHandlesByIdentity.put(leaseIdentity, newHandle.address());
                pinnedLeaseLastUseNanos.put(leaseIdentity, System.nanoTime());
                pinnedLeaseEstimatedBytes.put(leaseIdentity, estimateLeaseCostBytes());
            } else if (!pinnedPlanHandles.containsKey(newHandle.address())) {
                throw new IllegalStateException("Lease identity is present but executor does not retain handle 0x"
                        + Long.toHexString(newHandle.address()));
            } else {
                pinnedLeaseLastUseNanos.put(leaseIdentity, System.nanoTime());
            }
            // Swap handle if the cache returned a different plan for current shapes.
            // The C++ cache owns plan lifetimes, so we don't free the old one.
            boolean swapped = nativePlanHandle == null
                    || nativePlanHandle.isNull()
                    || newHandle.address() != nativePlanHandle.address();
            if (swapped) {
                if (nativePlanHandle != null && !nativePlanHandle.isNull()) {
                    // Check if this swap is due to a legitimate shape change (multi-plan switching)
                    // or a same-shape cache key instability bug.
                    long currentShapeHash = computePlaceholderShapeHash(placeholderArrays);
                    boolean isShapeChange = (lastDispatchedShapeHash != 0 && currentShapeHash != lastDispatchedShapeHash);

                    if (leaseAlreadyHeld && !leaseRotated && (isShapesFrozen() || frozenCallCount > 2) && !isShapeChange) {
                        // HARD ERROR: plan swapped for the SAME shapes after frozen state —
                        // the cache is returning different plans for identical shapes. This means
                        // every decode step creates a new plan, destroying all replay/capture
                        // progress and annihilating throughput. This is a catastrophic bug.
                        throw new RuntimeException(
                            "PLAN_CACHE_BUG: plan handle swapped from " +
                            Long.toHexString(nativePlanHandle.address()) + " to " +
                            Long.toHexString(newHandle.address()) + " AFTER frozen state was established " +
                            "(frozenCallCount=" + frozenCallCount + ", nativeFrozen=" + isShapesFrozen() + "). " +
                            "The plan cache is returning different plans for the same shapes on every step, " +
                            "destroying all graph replay progress. This indicates the cache key is not " +
                            "stable across steps (pointer-address vs content-based hashing bug). " +
                            "executionCount=" + lifecycleExecutionCount() +
                            " phKeys=" + (cachedPhKeys != null ? cachedPhKeys.length : "null") +
                            " outputs=" + (cachedSortedOutputs != null ? cachedSortedOutputs.length : "null"));
                    }

                    if (isShapeChange && (isShapesFrozen() || hadFrozenPlan)) {
                        // FROZEN MULTI-PLAN SWITCH: shapes changed while frozen. This is the
                        // VLM multi-page pattern (prefill seq=N ↔ decode seq=1). The C++ cache
                        // returned a different plan for the new shape — accept it. Both handles
                        // stay pinned in the C++ cache so we can switch between them freely;
                        // pinnedPlanHandles records both so reset/close can release them.
                        log.info("redispatchForCurrentShapes: frozen multi-plan switch from {} to {} " +
                                "(shapeHash {} → {}, nativeFrozen={}, executionCount={})",
                                Long.toHexString(nativePlanHandle.address()),
                                Long.toHexString(newHandle.address()),
                                lastDispatchedShapeHash, currentShapeHash,
                                isShapesFrozen(), lifecycleExecutionCount());
                        nativePlanHandle = newHandle;
                        observedLifecycleSnapshot = DspLifecycleSnapshot.unavailable();
                        observedLifecycleHandleAddress = 0L;
                        // Both handles remain leased: preserve their LRU/cost entries so
                        // inactive mutable replica owners remain eligible for capacity eviction.
                        // Clear per-shape caches — the new plan has different input mappings.
                        // Keep the wrappers currently installed in cachedOpContext strongly reachable
                        // until executeNative() has populated every replacement and atomically swaps
                        // contextInputRefs. Clearing them here creates a raw-pointer UAF window during
                        // prefill/decode plan switches.
                        cachedInputArrays = null;
                        cachedInputOpaques = null;
                        inputIsPlaceholder = null;
                        frozenExtInputsWorkingCopy = null;
                        frozenExtBufferSnapshot = null;
                        frozenExtShapeSnapshot = null;
                        frozenOutputsInitialized = false;
                        closeZeroCopyOutputCache();
                        // Reset frozen-call counter and variable-type index cache for the new plan.
                        // After a frozen multi-plan switch, the new plan's C++ executeCount_ is 0
                        // (reset by phaseFreeze). Java's frozenCallCount must also be 0 so the
                        // first execution of the new plan takes the frozenCallCount==1 snapshot
                        // path (line 3418) and the C++ broadPrepare=true gate (executeCount_<=1)
                        // ensures ALL external inputs — including CONSTANT/SOURCE_CONSTANT weight
                        // buffers — receive prepareSpecialUse() → host→device sync before the
                        // first CUDA graph capture on the new plan.
                        //
                        // Without this reset: frozenCallCount is e.g. 250 from the old plan →
                        // the snapshot is never taken for the new plan → no lifecycle validation.
                        // More critically, cachedVariableTypeIndices (built for old plan's input
                        // layout) may map wrong indices for the new plan, causing stale VARIABLE
                        // data to be skipped on the frozen fast path.
                        //
                        // Risk: none. The new plan starts fresh (executeCount_=0) so resetting
                        // frozenCallCount to 0 correctly reflects that. The snapshot will be
                        // captured on the very next execute() call (frozenCallCount 0→1).
                        frozenCallCount = 0;
                        cachedVariableTypeIndices = null;
                        // Apply per-handle settings while the newly created handle is still
                        // in SLOT_BY_SLOT phase: native setters (setPlanCudaGraphsEnabled,
                        // setPlanJitMode, artifact policy, backend priority) enforce the
                        // SLOT_BY_SLOT lifecycle contract and reject/assert calls after freeze.
                        applySettingsIfNewHandle(nativeOps, nativePlanHandle);
                        // Freeze the new plan handle too — it needs frozen C++ state for replay
                        nativeOps.setPlanShapesFrozen(nativePlanHandle, true);
                    } else if (leaseAlreadyHeld && !leaseRotated && hadFrozenPlan && !isShapeChange) {
                        // PLAN SWAP SUPPRESSION: same shapes but different handle after freeze.
                        // This is a cache key instability bug. Suppress the swap to prevent
                        // cascading performance loss.
                        // Only release a lease acquired by this dispatch. A
                        // same-shape cache instability result was intentionally
                        // looked up without acquiring another lease.
                        if (newBorrower != 0) {
                            nativeOps.unpinNativePlan(cache, newHandle);
                            pinnedPlanHandlesByIdentity.entrySet().removeIf(
                                    e -> e.getValue() == newHandle.address());
                        }
                        pinnedPlanHandles.remove(newHandle.address());
                        configuredHandleAddresses.remove(newHandle.address());
                        mutableExternalInputsConfiguredHandleAddresses.remove(newHandle.address());
                        log.warn("redispatchForCurrentShapes: SUPPRESSED plan swap from {} to {} " +
                                "(hadFrozenPlan=true, nativeFrozen={}, executionCount={}). " +
                                "Keeping existing plan to preserve graph replay state.",
                                nativePlanHandle.address(), newHandle.address(),
                                isShapesFrozen(), lifecycleExecutionCount());
                    } else {
                        // Unpin the old plan so it becomes eligible for LRU eviction.
                        // This MUST happen before the new plan is pinned (which
                        // getOrInsert already did) to avoid dangling pointers — the
                        // old plan's GPU resources are freed on eviction.
                        // Preserve leased resources and their measured byte accounting.
                        if (!hasNativeBinding(nativePlanHandle.address())) {
                            prepareMutableReplicaRelease(nativeOps, nativePlanHandle);
                            nativeOps.unpinNativePlan(cache, nativePlanHandle);
                            retainedExternalInputsByPlanHandle.remove(nativePlanHandle.address());
                            pinnedPlanHandles.remove(nativePlanHandle.address());
                            pinnedPlanHandlesByIdentity.entrySet().removeIf(
                                    e -> e.getValue() == nativePlanHandle.address());
                            pinnedLeaseLastUseNanos.keySet().retainAll(pinnedPlanHandlesByIdentity.keySet());
                            pinnedLeaseEstimatedBytes.keySet().retainAll(pinnedPlanHandlesByIdentity.keySet());
                            configuredHandleAddresses.remove(nativePlanHandle.address());
                            mutableExternalInputsConfiguredHandleAddresses.remove(nativePlanHandle.address());
                        }
                        log.info("redispatchForCurrentShapes: plan swapped from {} to {} — resetting frozen state",
                                nativePlanHandle.address(), newHandle.address());
                        frozenOutputsInitialized = false;
                        frozenCallCount = 0;
                        frozenExtInputsWorkingCopy = null;
                        frozenExtBufferSnapshot = null;
                        frozenExtShapeSnapshot = null;
                        cachedVariableTypeIndices = null;
                        closeZeroCopyOutputCache();
                        // Clear cached input arrays: the new plan may have different
                        // external input mappings or slot assignments. cachedOpContext survives the
                        // plan swap, so retain its current wrappers until the next full population
                        // atomically replaces contextInputRefs.
                        cachedInputArrays = null;
                        cachedInputOpaques = null;
                        inputIsPlaceholder = null;
                        nativePlanHandle = newHandle;
                        observedLifecycleSnapshot = DspLifecycleSnapshot.unavailable();
                        observedLifecycleHandleAddress = 0L;
                    }
                } else {
                    nativePlanHandle = newHandle;
                    observedLifecycleSnapshot = DspLifecycleSnapshot.unavailable();
                    observedLifecycleHandleAddress = 0L;
                }
            }
            // Before dispatch the outgoing plan was active and could not be
            // evicted. Once the new handle is installed, enforce the same budget
            // again before warmup allocates another shape's device replicas.
            if (swapped && nativePlanHandle != null && nativePlanHandle.address() == newHandle.address()) {
                evictPinnedLeasesForCapacity(leaseIdentity);
            }
            // Apply per-handle settings the first time we see each cached handle.
            applySettingsIfNewHandle(nativeOps, newHandle);
        } finally {
            planBytes.close();
        }
    }

    /**
     * Whether the active ND4J backend compiles native DSP plans: its binding implements the
     * current 9-argument {@code dispatchNativePlan} ABI. A binding class compiled against an
     * older {@link NativeOps} leaves that abstract method unimplemented.
     *
     * <p>Every graph routed through DSP is executed by the native C++ plan executor, so on a
     * backend that answers {@code true} a successful {@code sd.output()} with DSP enabled
     * always leaves a compiled native plan behind. That holds independently of which segment
     * backends (CUDA graphs, Triton, Vulkan compute, MLIR CPU JIT) the build offers: those
     * only decide how segments of an already-compiled plan are lowered.
     */
    public static boolean isNativePlanCompilationSupported() {
        try {
            return dispatchAbiMethod(NativeOpsHolder.getInstance().getDeviceNativeOps())
                    .getDeclaringClass() != NativeOps.class;
        } catch (NoSuchMethodException e) {
            return false;
        }
    }

    private static Method dispatchAbiMethod(NativeOps nativeOps) throws NoSuchMethodException {
        return nativeOps.getClass().getMethod(
                "dispatchNativePlan",
                Pointer.class, Pointer.class, long.class,
                Pointer.class, long.class, Pointer.class, long.class,
                int.class, int.class);
    }

    private static void requireCurrentDispatchAbi(NativeOps nativeOps) {
        try {
            Method dispatch = dispatchAbiMethod(nativeOps);
            if (dispatch.getDeclaringClass() == NativeOps.class) {
                Package bindingPackage = nativeOps.getClass().getPackage();
                String implementationVersion = bindingPackage == null
                        ? null : bindingPackage.getImplementationVersion();
                throw new IllegalStateException(
                        "Mixed or stale ND4J native artifacts: active binding "
                                + nativeOps.getClass().getName()
                                + " does not override the current 9-argument dispatchNativePlan ABI"
                                + (implementationVersion == null ? "" : " (version " + implementationVersion + ")")
                                + ". Rebuild nd4j-api, the native preset, backend, and platform classifier "
                                + "from the same commit.");
            }
        } catch (NoSuchMethodException e) {
            throw new IllegalStateException(
                    "ND4J native binding does not expose the current dispatchNativePlan ABI: "
                            + nativeOps.getClass().getName(), e);
        }
    }

    /**
     * Apply the per-handle settings captured at compile time (cudaGraphs, JIT mode,
     * exec timing, trace, graph execution mode) to a native plan handle the first
     * time it is seen. Handles returned repeatedly by the C++ NativePlanCache keep
     * their configuration across executes, so we only configure each address once.
     */
    private void applySettingsIfNewHandle(NativeOps nativeOps, Pointer handle) {
        if (handle == null || handle.isNull()) return;
        long addr = handle.address();
        if (!configuredHandleAddresses.add(addr)) {
            applyMutableExternalInputsIfNeeded(nativeOps, handle);
            return;
        }

        // Only enable CUDA graph capture if the configured mode supports it.
        // SLOT_BY_SLOT and EMULATED_REPLAY must never capture/replay CUDA graphs.
        boolean modeSupportsGraphCapture = configuredGraphExecutionMode.requiresGraphBackend();
        if (cachedCudaGraphsEnabled && modeSupportsGraphCapture) {
            nativeOps.setPlanCudaGraphsEnabled(handle, true);
            DspDiagnostics.record(DspDiagnostics.COMPILE,
                    "Java: CUDA graphs ENABLED on native plan (addr=" + Long.toHexString(addr) +
                    " mode=" + configuredGraphExecutionMode + ")");
        } else {
            DspDiagnostics.record(DspDiagnostics.COMPILE,
                    "Java: CUDA graphs DISABLED (cudaGraphsFailed=" + cudaGraphsFailed +
                    " modeSupportsGraphCapture=" + modeSupportsGraphCapture +
                    " mode=" + configuredGraphExecutionMode + ")");
        }

        if (cachedJitModeInt >= 0) {
            nativeOps.setPlanJitMode(handle, cachedJitModeInt);
            log.info("Native executor: JIT mode set to {}", cachedJitModeInt);
        }

        // The artifact policy, while this new plan is still slot-by-slot (the native setters' contract). The
        // default policy is the native default, so it needs no call.
        boolean effectiveRuntimeCompilationAllowed = runtimeCompilationAllowed && (cachedJitModeInt != 3);
        if (!effectiveRuntimeCompilationAllowed || !runtimeArtifactDirectory.isEmpty() || !artifactOutputDirectory.isEmpty()) {
            nativeOps.setPlanRuntimeCompilationAllowed(handle, effectiveRuntimeCompilationAllowed);
            nativeOps.setPlanRuntimeArtifactDirectory(handle, runtimeArtifactDirectory);
            nativeOps.setPlanArtifactOutputDirectory(handle, artifactOutputDirectory);
            DspDiagnostics.record(DspDiagnostics.COMPILE,
                    "Java: artifact policy on native plan (addr=" + Long.toHexString(addr)
                            + " runtimeCompilationAllowed=" + effectiveRuntimeCompilationAllowed
                            + " runtimeArtifactDirectory=" + runtimeArtifactDirectory
                            + " artifactOutputDirectory=" + artifactOutputDirectory + ")");
        }

        nativeOps.setPlanExecutionTimingEnabled(handle, cachedExecTiming);
        nativeOps.setPlanTraceEnabled(handle, cachedTraceEnabled);
        // A caller-placed plan is pinned: the native capacity check reports a placement
        // its devices cannot hold as out of memory instead of moving its slots.
        nativeOps.setPlanExplicitPlacement(handle,
                nativePlanSource != null && nativePlanSource.isExplicitPlacement());

        applyBackendPriority(nativeOps, handle);

        // NOTE: graphExecutionMode is part of the cache key — each mode gets its
        // own plan at creation time (one flow, no reclassification). No need to call
        // setPlanGraphExecutionMode here.

        // NOTE: Do NOT propagate shapesFrozen here. The C++ plan manages its own frozen
        // state transition independently based on execution count and shape stability.
        // Calling setPlanShapesFrozen prematurely (before any execution) causes phaseWarmup
        // to be dispatched at executeCount_=0, which corrupts slot arrays / shape caches
        // for subsequent phaseSlotBySlot steps, producing wrong output tokens.
        // Java fast paths query the native lifecycle snapshot through isShapesFrozen().
        applyMutableExternalInputsIfNeeded(nativeOps, handle);
    }

    /**
     * Mark an input on this retained executor, rather than the calling thread's session.
     * Safe against concurrent execution, reset and close. The owning session must remain
     * alive; no native pointer escapes the lifecycle lock. Returns false for a redundant mark.
     */
    public boolean markExternalInputVariable(String name) {
        nativeExecLock.lock();
        int callerDevice = currentDeviceForTeardown();
        try {
            if (closed || nativePlanHandle == null || nativePlanHandle.isNull()) {
                throw new IllegalStateException("Cannot mark input on a closed or uncompiled DSP executor");
            }
            ensureExecutionDevice();
            int index = findExternalInputIndex(name);
            if (index < 0) throw new IllegalArgumentException("Unknown DSP external input: " + name);
            NativeOps ops = NativeOpsHolder.getInstance().getDeviceNativeOps();
            boolean changed = !ops.getPlanIsExternalInputVariable(nativePlanHandle, index);
            ops.markPlanExternalInputVariable(nativePlanHandle, index);
            return changed;
        } finally {
            try {
                restoreCallerDeviceAfterTeardown(callerDevice);
            } finally {
                nativeExecLock.unlock();
            }
        }
    }

    /**
     * Monotonically add external inputs that native replay must treat as mutable.
     * Native plans can safely add variable externals, but cannot unmark an input
     * after freeze/capture analysis has seen it.
     */
    public void addMutableExternalInputs(Collection<String> names) {
        if (names == null || names.isEmpty()) {
            return;
        }

        boolean changed = false;
        for (String name : names) {
            if (name != null && mutableExternalInputNames.add(name)) {
                changed = true;
            }
        }

        if (changed) {
            mutableExternalInputsConfiguredHandleAddresses.clear();
            if (nativePlanHandle != null && !nativePlanHandle.isNull()) {
                applyMutableExternalInputsIfNeeded(
                        NativeOpsHolder.getInstance().getDeviceNativeOps(), nativePlanHandle);
            }
        }
    }

    private void applyMutableExternalInputsIfNeeded(NativeOps nativeOps, Pointer handle) {
        if (handle == null || handle.isNull() || currentPlan == null || mutableExternalInputNames.isEmpty()) {
            return;
        }

        long addr = handle.address();
        if (!mutableExternalInputsConfiguredHandleAddresses.add(addr)) {
            return;
        }

        String[] extKeys = currentPlan.getExternalInputKeys();
        int marked = 0;
        for (int i = 0; i < extKeys.length; i++) {
            if (mutableExternalInputNames.contains(extKeys[i])) {
                nativeOps.markPlanExternalInputVariable(handle, i);
                marked++;
            }
        }

        if (marked > 0) {
            DspDiagnostics.record(DspDiagnostics.EXECUTE,
                    "Java: marked " + marked + " mutable VARIABLE external inputs on native plan addr="
                            + Long.toHexString(addr));
        }
    }

    /**
     * Configure max-allocation for KV cache output slots.
     * Called after the first execution step when actual output shapes are known.
     * Finds present_key/present_value outputs and configures C++ to pre-allocate
     * them at maximum sequence length so buffer addresses stay stable for CUDA graphs.
     */
    private boolean configureMaxAllocationForKvCache(Map<String, INDArray> firstStepResults, DynamicShapePlan plan) {
        return configureMaxAllocationForKvCache(firstStepResults, plan, null);
    }

    private boolean configureMaxAllocationForKvCache(Map<String, INDArray> firstStepResults, DynamicShapePlan plan,
                                                     Set<String> explicitKvOutputNames) {
        if (nativePlanHandle == null || nativePlanHandle.isNull() || maxKvCacheLength <= 0) return false;
        if (firstStepResults == null || firstStepResults.isEmpty()) return false;

        Map<String, Integer> outputNameToSlot = plan.getOutputNameToSlotIndex();

        List<Integer> kvSlotIndices = new ArrayList<>();
        List<Long> kvMaxSizes = new ArrayList<>();

        // Get shapes from actual output arrays returned by the first execution step.
        // Match logic: explicit names win; otherwise the legacy heuristic matches llama-style
        // present+key / present+value names. Architectures with different KV output names
        // (e.g. gemma's k_rope_N / v_heads_N) MUST use the explicit-names overload — unmatched
        // slots are never max-length pinned, and decode then allocates fresh full-length KV
        // buffers every step.
        for (Map.Entry<String, INDArray> entry : firstStepResults.entrySet()) {
            String outputName = entry.getKey();
            boolean isExplicitKv = explicitKvOutputNames != null && explicitKvOutputNames.contains(outputName);
            boolean isKvKey   = outputName.contains("present") && outputName.contains("key");
            boolean isKvValue = outputName.contains("present") && outputName.contains("value");
            if (isExplicitKv || isKvKey || isKvValue) {
                Integer slotIdx = outputNameToSlot.get(outputName);
                if (slotIdx == null || slotIdx < 0) {
                    int resolvedSlot = findOutputSlotIndex(plan, outputName);
                    slotIdx = resolvedSlot >= 0 ? resolvedSlot : null;
                }
                if (slotIdx != null && slotIdx >= 0) {
                    INDArray arr = entry.getValue();
                    if (arr != null && arr.rank() == 4) {
                        // Shape is [batch, numHeads, seqLen, headDim]
                        long batchSize = arr.size(0);
                        long numHeads  = arr.size(1);
                        long headDim   = arr.size(3);
                        long configuredMaxSize = batchSize * numHeads * maxKvCacheLength * headDim;
                        long currentSize = arr.length();
                        long maxSize = Math.max(configuredMaxSize, currentSize);

                        kvSlotIndices.add(slotIdx);
                        kvMaxSizes.add(maxSize);
                        log.debug("Max-allocating KV cache slot {} ({}): shape={} -> maxSize={}",
                                slotIdx, outputName, Arrays.toString(arr.shape()), maxSize);
                    }
                }
            }
        }

        if (!kvSlotIndices.isEmpty()) {
            int[] indices = kvSlotIndices.stream().mapToInt(Integer::intValue).toArray();
            long[] sizes   = kvMaxSizes.stream().mapToLong(Long::longValue).toArray();

            NativeOps nativeOps = NativeOpsHolder.getInstance().getDeviceNativeOps();
            nativeOps.setPlanOutputSlotMaxSizes(nativePlanHandle, indices.length, indices, sizes);
            log.info("Configured max-allocation for {} KV cache slots with maxSeqLen={}",
                    kvSlotIndices.size(), maxKvCacheLength);
            // Account for the pinned KV bytes in the owning lease's cost estimate so
            // capacity-based lease ejection reflects the true device footprint.
            long kvBytes = 0;
            for (long size : sizes) kvBytes += size * dataTypeWidthOrDefault();
            PlanLeaseKey owner = leaseIdentityForHandle(nativePlanHandle);
            if (owner != null) {
                pinnedLeaseEstimatedBytes.merge(owner, kvBytes, Long::sum);
            }
            return true;
        }

        String message = "KV cache max-allocation requested (maxSeqLen=" + maxKvCacheLength
                + ") but no KV output slots were matched. outputs=" + firstStepResults.keySet()
                + " explicitKvOutputs=" + explicitKvOutputNames;
        if (explicitKvOutputNames != null) {
            log.warn(message);
        } else {
            log.debug(message);
        }
        return false;
    }

    /**
     * Configure native plan KV scatter for CUDA-graph-compatible decode loops.
     *
     * <p>After this call the C++ plan executes batched KV scatter after each execute(),
     * writing present KV outputs into static KV buffers at the current position.
     * This eliminates the Java-side scatterNewEntries() round-trip.</p>
     *
     * <p>Must be called after the first execution step (when slot indices are known)
     * and before the decode loop begins.</p>
     *
     * @param firstStepResults  Output map from the first execution step
     * @param plan              The compiled DSP plan (for slot index lookup)
     * @param staticKvBuffers   Map from present-KV output name to static buffer INDArray
     * @param kvPositionPtr     LongPointer to device-accessible int64 position scalar
     */
    public void configureNativePlanKvScatter(Map<String, INDArray> firstStepResults,
                                              DynamicShapePlan plan,
                                              Map<String, INDArray> staticKvBuffers,
                                              LongPointer kvPositionPtr) {
        if (nativePlanHandle == null || nativePlanHandle.isNull()) {
            throw new IllegalStateException("configureNativePlanKvScatter requires a compiled native plan");
        }
        if (plan == null || firstStepResults == null || staticKvBuffers == null || staticKvBuffers.isEmpty()
                || kvPositionPtr == null || kvPositionPtr.isNull()) {
            throw new IllegalArgumentException("configureNativePlanKvScatter requires outputs, static KV buffers and position");
        }

        Map<String, Integer> outputNameToSlot = plan.getOutputNameToSlotIndex();

        List<Integer> presentSlotIndices = new ArrayList<>();
        List<OpaqueNDArray> staticBufList = new ArrayList<>();
        Set<String> matchedStaticNames = new HashSet<>();
        long heads = -1, srcSeqLen = -1, dstSeqLen = -1, dim = -1;
        int dtypeInt = -1;

        for (Map.Entry<String, INDArray> entry : firstStepResults.entrySet()) {
            String outputName = entry.getKey();
            boolean isKvPresent = outputName.contains("present")
                    && (outputName.contains("key") || outputName.contains("value"));
            if (!isKvPresent) continue;

            Integer slotIdx = outputNameToSlot.get(outputName);
            if (slotIdx == null || slotIdx < 0) {
                throw new IllegalArgumentException("KV present output has no native slot: " + outputName);
            }

            INDArray presentArr = entry.getValue();
            if (presentArr == null || presentArr.rank() != 4 || presentArr.isEmpty()) {
                throw new IllegalArgumentException("KV present output must be nonempty rank 4: " + outputName);
            }

            // Find the corresponding static buffer
            // The static buffer is keyed by the past input name, which is derived from the present name.
            // Try several common naming conventions:
            String staticName = outputName;
            INDArray staticBuf = staticKvBuffers.get(staticName);
            if (staticBuf == null) {
                staticName = outputName.replace("present_", "past_");
                staticBuf = staticKvBuffers.get(staticName);
            }
            if (staticBuf == null || staticBuf.rank() != 4 || staticBuf.isEmpty()
                    || !presentArr.dataType().isFPType() || staticBuf.dataType() != presentArr.dataType()
                    || staticBuf.size(0) != presentArr.size(0) || staticBuf.size(1) != presentArr.size(1)
                    || staticBuf.size(3) != presentArr.size(3)) {
                throw new IllegalArgumentException("Missing/incompatible static KV buffer for " + outputName);
            }
            matchedStaticNames.add(staticName);

            presentSlotIndices.add(slotIdx);
            staticBufList.add(OpaqueNDArray.fromINDArray(staticBuf));

            // Extract shape info from first pair (all pairs are assumed uniform)
            if (heads < 0) {
                heads = presentArr.size(1);
                srcSeqLen = presentArr.size(2);
                dstSeqLen = staticBuf.size(2);
                dim = presentArr.size(3);
                dtypeInt = presentArr.dataType().toInt();
            } else if (heads != presentArr.size(1) || dim != presentArr.size(3)
                    || dstSeqLen != staticBuf.size(2) || dtypeInt != presentArr.dataType().toInt()) {
                throw new IllegalArgumentException("Plan KV scatter pairs must share heads, dim, capacity and dtype");
            }

            log.debug("KV scatter: slot {} ({}) -> static buf shape={}", slotIdx, outputName,
                    Arrays.toString(staticBuf.shape()));
        }

        if (presentSlotIndices.isEmpty() || heads < 0 || !matchedStaticNames.containsAll(staticKvBuffers.keySet())) {
            throw new IllegalArgumentException("configureNativePlanKvScatter: missing present outputs for static KV buffers");
        }

        int numPairs = presentSlotIndices.size();
        int[] slotIndicesArr = presentSlotIndices.stream().mapToInt(Integer::intValue).toArray();

        // The native side reads each element as an sd::NDArray*. The OpaqueNDArray wrapper
        // address is the slot holding that pointer, not the array. The wrappers are cached on
        // the static INDArrays, which the caller keeps alive while the scatter is configured.
        Pointer[] staticPtrs = new Pointer[numPairs];
        for (int i = 0; i < numPairs; i++) {
            staticPtrs[i] = OpaqueNDArray.rawNDArrayPointer(staticBufList.get(i));
        }

        NativeOps nativeOps = NativeOpsHolder.getInstance().getDeviceNativeOps();
        nativeOps.configurePlanKvScatter(nativePlanHandle,
                slotIndicesArr, staticPtrs, numPairs,
                dtypeInt, heads, srcSeqLen, dstSeqLen, dim,
                kvPositionPtr);
        if (nativeOps.lastErrorCode() != 0) {
            String errMsg = nativeOps.lastErrorMessage();
            nativeOps.clearLastError();
            throw new IllegalStateException("configureNativePlanKvScatter: " + errMsg);
        }

        log.info("Configured native plan KV scatter: {} pairs, heads={}, srcSeq={}, dstSeq={}, dim={}",
                numPairs, heads, srcSeqLen, dstSeqLen, dim);
    }

    /**
     * Reset the KV cache position tracked by the native plan.
     * Call this after prefill with the prefill sequence length.
     *
     * @param position  new cache position (e.g., prefill sequence length)
     */
    public void resetNativePlanKvPosition(long position) {
        if (nativePlanHandle == null || nativePlanHandle.isNull()) {
            throw new IllegalStateException("resetNativePlanKvPosition requires a compiled native plan");
        }
        NativeOps nativeOps = NativeOpsHolder.getInstance().getDeviceNativeOps();
        nativeOps.resetPlanKvCachePosition(nativePlanHandle, position);
        if (nativeOps.lastErrorCode() != 0) {
            String errMsg = nativeOps.lastErrorMessage();
            nativeOps.clearLastError();
            throw new IllegalStateException("resetNativePlanKvPosition: " + errMsg);
        }
    }

    /**
     * Get the current KV cache position tracked by the native plan.
     * Returns -1 if KV scatter is not configured.
     */
    public long getNativePlanKvPosition() {
        if (nativePlanHandle == null || nativePlanHandle.isNull()) return -1L;
        NativeOps nativeOps = NativeOpsHolder.getInstance().getDeviceNativeOps();
        long position = nativeOps.getPlanKvCachePosition(nativePlanHandle);
        if (nativeOps.lastErrorCode() != 0) {
            String errMsg = nativeOps.lastErrorMessage();
            nativeOps.clearLastError();
            throw new IllegalStateException("getNativePlanKvPosition: " + errMsg);
        }
        return position;
    }

    /**
     * Execute the plan with the given placeholder arrays.
     *
     * @param plan              the compiled plan
     * @param placeholderArrays placeholder name -&gt; INDArray
     * @return map of requested output variable name -&gt; INDArray
     */
    public Map<String, INDArray> execute(DynamicShapePlan plan, Map<String, INDArray> placeholderArrays) {
        if (currentPlan != plan) {
            initialize(plan);
        }

        // Identity passthrough: when the optimizer eliminates all ops (e.g. pow(x,1) → x),
        // the plan has zero slots and all outputs map directly to external inputs (placeholders
        // or constants). Return them directly without native plan compilation.
        DynamicShapeSlot[] slots = plan.getSlots();
        if (slots == null || slots.length == 0) {
            Map<String, INDArray> result = new LinkedHashMap<>();
            Set<String> requested = plan.getRequestedOutputs();
            String[] extKeys = plan.getExternalInputKeys();
            byte[] extTypes = plan.getExternalInputSourceTypes();
            Set<String> extPlaceholders = new HashSet<>();
            for (int i = 0; i < extKeys.length; i++) {
                if (extTypes[i] == DynamicShapeSlot.SOURCE_PLACEHOLDER) {
                    extPlaceholders.add(extKeys[i]);
                }
            }
            for (String output : requested) {
                if (placeholderArrays != null && placeholderArrays.containsKey(output)) {
                    result.put(output, placeholderArrays.get(output));
                } else if (extPlaceholders.contains(output)) {
                    result.put(output, placeholderArrays.get(output));
                } else {
                    // Constant or variable — resolve from SameDiff (or, for a sub-function
                    // constant spliced in by invoke inlining, its owning instance)
                    SDVariable outputVar = resolveExternalVariable(plan, output);
                    INDArray arr = outputVar != null ? outputVar.getArr() : null;
                    if (arr != null) {
                        result.put(output, arr);
                    } else {
                        throw new IllegalStateException("Zero-op plan output '" + output +
                                "' is not a placeholder and has no array in SameDiff.");
                    }
                }
            }
            return result;
        }

        // Partitioned GPU+CPU execution when plan has slots spilled to CPU_SPILLOVER_DEVICE_ID:
        // GPU ranges execute natively with full CUDA graph / Vulkan replay, while CPU spillover
        // ranges execute natively on libnd4jcpu with host data locality.
        if (plan.hasCpuSpilloverSlots()) {
            if (cpuSpilloverRunner == null || cpuSpilloverRunnerPlan != plan) {
                if (cpuSpilloverRunner != null) {
                    cpuSpilloverRunner.close();
                }
                cpuSpilloverRunner = new CpuSpilloverSubPlanRunner(sd, mmgr, plan);
                cpuSpilloverRunnerPlan = plan;
            }
            return cpuSpilloverRunner.execute(placeholderArrays);
        }

        // Native C++ graph executor — no fallback to Java allowed.
        if (NATIVE_EXECUTOR_ENABLED) {
            if (nativeExecutorFailed) {
                throw new RuntimeException("Native DSP executor compilation previously failed. " +
                        "No fallback to Java permitted. Fix the native compilation issue.");
            }
            // Detect mode changes after initial compilation. Resolve through the same
            // SameDiff/system-property path and Triton fallback used by compileNativePlan()
            // so mode comparison stays stable throughout the plan lifetime. Native code
            // remains responsible for selecting the available GPU or CPU graph backend.
            // The input is the SameDiff-configured mode, exactly what InferenceSession hands
            // compileNativePlan(): a non-AUTO SameDiff mode is an explicit request there, so
            // resolving null here (where -Dnd4j.dsp.graphExecutionMode overrides even a
            // non-AUTO SameDiff mode) disagreed with the compile whenever the property named
            // another mode, and every execution "detected" a mode change and recompiled the
            // plan -- discarding its frozen state before any post-freeze execution.
            GraphExecutionMode currentSdMode = resolveRequestedGraphExecutionMode(sd.getGraphExecutionMode());
            boolean tritonAvailableForCurrentMode =
                    currentSdMode != GraphExecutionMode.TRITON ||
                    isTritonAvailable(NativeOpsHolder.getInstance().getDeviceNativeOps());
            GraphExecutionMode effectiveCurrentMode = resolveEffectiveGraphExecutionMode(
                    currentSdMode,
                    tritonAvailableForCurrentMode,
                    sd.isDspFallbackToAutoIfTritonUnavailable());
            if (isNativePlanCompiled(plan) && effectiveCurrentMode != configuredGraphExecutionMode) {
                log.info("Native executor: mode change detected ({} -> {} effective={}), recompiling native plan",
                        configuredGraphExecutionMode, currentSdMode, effectiveCurrentMode);
                compileNativePlan(plan, currentSdMode, sd.isDspFallbackToAutoIfTritonUnavailable());
            }
            if (!isNativePlanCompiled(plan) && sd.isDspNativeAutoCompileEnabled()) {
                // Reuse the previously configured execution mode (e.g. SLOT_BY_SLOT)
                // so that plan recompilation after frozen transition doesn't reset to AUTO.
                GraphExecutionMode recompileMode = configuredGraphExecutionMode != GraphExecutionMode.AUTO
                        ? configuredGraphExecutionMode : null;
                compileNativePlan(plan, recompileMode, sd.isDspFallbackToAutoIfTritonUnavailable());
            }
            // No try/catch — native executor failures must crash, not be masked.
            // executeNative suppresses DeviceAware re-routing for the whole execution.
            return executeNative(plan, placeholderArrays);
        }

        // Java slot-by-slot execution path has been removed. Native execution is always used.
        throw new UnsupportedOperationException(
                "Java slot-by-slot DSP execution has been removed. " +
                "Native execution (NATIVE_EXECUTOR_ENABLED) must be true.");
    }

    /**
     * Core buffer freeing logic shared by flushPendingClose() and closePendingBuffers().
     * Each buffer is freed only if its release claim is won here.
     *
     * Frees GPU memory on the execution stream (not stream 0) so the pool can reuse
     * freed memory for subsequent allocations on the same stream without cross-stream sync.
     *
     * @param liveGpuAddresses Sorted GPU addresses from live slots (may be null for final close).
     *                         Owner buffers whose allocation range overlaps with any live address
     *                         are deferred — a view in a live slot still references the parent memory.
     * @return int[3] = {freedCount, totalInBatch, freedMB}
     */
    private int[] freePendingBuffers(NativeOps nativeOps, Pointer execStream, long[] liveGpuAddresses) {
        int freedCount = 0;
        long freedBytes = 0;
        int batchSize = pendingClose.size();

        // GPU address dedup is per-batch (not persistent across flushes).
        // Between flushes, the CUDA pool may reuse freed addresses for new allocations.
        // Those are legitimate new allocations that must be freed in the next flush.
        // Persistent GPU dedup would incorrectly skip them → memory leak.
        HashSet<Long> batchGpuAddresses = new HashSet<>();

        for (DataBuffer buf : pendingClose) {
            // NOTE: Don't gate on buf.closeable(). Oversized buffers from slot cache
            // growth factor have data().length() > length() → closeable()=false. But these
            // are OWNED arrays (not sub-views) that the DSP executor allocated. They must
            // be freed to prevent permanent GPU memory leaks. Only skip already-closed buffers.
            // Don't skip isConstant() — constant-poisoned intermediates have already been
            // un-poisoned at release time, but as a safety net, un-poison any remaining ones.
            if (buf == null || buf.wasClosed()) continue;
            // Never touch buffers still owned by current external inputs.
            if (isProtectedExternalBuffer(buf)) continue;
            if (buf.isConstant()) {
                buf.setConstant(false);
            }

            OpaqueDataBuffer odb = buf.opaqueBuffer();
            if (odb == null || odb.isNull()) continue;

            boolean isOwner = nativeOps.dbIsOwner(odb);
            long gpuAddr = 0;

            if (isOwner) {
                Pointer special = nativeOps.dbSpecialBuffer(odb);
                if (special != null && special.address() != 0) {
                    gpuAddr = special.address();
                }
            }

            // Check if this owner buffer's GPU memory is still used by a live slot.
            // This happens when C++ creates a view (reshape/slice/identity) — the view
            // ODB points into the parent's allocation range. If the parent slot is marked
            // dead while a view slot is still live, freeing the parent would invalidate
            // the view's memory. Range check catches both zero-offset and offset views.
            if (isOwner && gpuAddr != 0 && liveGpuAddresses != null && liveGpuAddresses.length > 0) {
                long allocSize = buf.length() * buf.getElementSize();
                if (hasLiveViewInRange(liveGpuAddresses, gpuAddr, allocSize)) {
                    deferredClose.add(buf);
                    continue;
                }
            }

            // GPU address dedup for OWNER ODBs only (per-batch).
            // Only owner ODBs will actually free GPU memory in C++. Non-owner views
            // (isOwner=false) skip this check so the actual owner can be freed later.
            // This prevents: (a) non-owner views blocking owner frees (the old leak bug),
            // and (b) two different owner ODBs double-freeing the same GPU address.
            if (isOwner && gpuAddr != 0 && !batchGpuAddresses.add(gpuAddr)) continue;

            // Claim the release shared with explicit close and the GC cleanup action, so a
            // buffer reached again (the same buffer queued twice, or already freed through
            // another path) is skipped.
            if (!odb.tryMarkForDeallocation()) continue;

            try {
                long bufBytes = buf.length() * buf.getElementSize();
                freedBytes += bufBytes;
                freedCount++;
                MultiGpuTracer.traceBufferFree(-1,
                        Nd4j.getAffinityManager().getDeviceForCurrentThread(),
                        bufBytes, execStream != null ? "dbFreeBuffersOnStream" : "dbFreeBuffersOnly");
                // Free on the execution stream so the pool can reuse this memory
                // for the next cudaMallocAsync on the same stream.
                if (execStream != null) {
                    nativeOps.dbFreeBuffersOnStream(odb, execStream);
                } else {
                    nativeOps.dbFreeBuffersOnly(odb);
                }

                // The registration stays: its cleanup action frees the native wrapper once
                // this facade is unreachable.
                odb.setNull();
                // Mark the Java buffer released so later cleanup passes (SameDiff.close(),
                // session reset walking constantArrays/variablesArrays/eagerArrays) observe
                // wasClosed()==true and skip it. Without this, the shutdown path re-enters
                // the deallocator for already-freed native memory → glibc "double free or
                // corruption" → SIGABRT during serving shutdown.
                if (buf instanceof BaseDataBuffer) {
                    ((BaseDataBuffer) buf).markReleased();
                }
            } catch (Exception e) {
                log.warn("  dbFreeBuffersOnStream failed ({}B): {}",
                        buf.length() * buf.getElementSize(), e.getMessage());
            }
        }

        totalFlushedCount += freedCount;
        totalFlushedBytes += freedBytes;
        return new int[]{freedCount, batchSize, (int) (freedBytes / (1024 * 1024))};
    }

    /**
     * Check if any live GPU address falls within the allocation range [base, base+size).
     * This catches both zero-offset views (same base pointer) and offset views
     * (pointer within the parent's allocation). Uses binary search on sorted live addresses.
     */
    private static boolean hasLiveViewInRange(long[] sortedLiveAddresses, long base, long size) {
        if (sortedLiveAddresses.length == 0 || size <= 0) return false;
        long end = base + size;
        // Binary search for the first address >= base
        int idx = Arrays.binarySearch(sortedLiveAddresses, base);
        if (idx < 0) idx = -(idx + 1); // insertion point
        // Check if any address starting from idx is within [base, end)
        while (idx < sortedLiveAddresses.length && sortedLiveAddresses[idx] < end) {
            return true;
        }
        return false;
    }



    /**
     * Free GPU memory held by cached arrays in the slot cache. Routes buffers through
     * freePendingBuffers() to get full dedup protection (release claim, GPU address
     * owner-only). Without dedup, views sharing GPU memory with their parent cause double-free
     * heap corruption. Called during close() to prevent GPU memory leaks between
     * execute() calls (e.g., between vision encoder chunks).
     */
    private void closeSlotArrayCache() {
        completeOutputReadbacks();
        if (slotArrayCache == null) return;
        log.debug("    closeSlotArrayCache: START (length={})", slotArrayCache.length);

        // Merge any remaining deferred buffers from mid-execution flushes.
        if (!deferredClose.isEmpty()) {
            pendingClose.addAll(deferredClose);
            deferredClose.clear();
        }

        // Build a set of DataBuffers that belong to zeroCopyOutputCache entries.
        // These must NOT be freed here — they're still needed by callers until
        // closeZeroCopyOutputCache() runs later in the releaseGpuIntermediates sequence.
        // By identity: a value set would protect (and leak) every slot buffer whose contents equal an output's, and
        // read device contents for each check.
        Set<DataBuffer> outputProtectedBuffers = Collections.newSetFromMap(new IdentityHashMap<>());
        if (zeroCopyOutputCache != null) {
            for (INDArray outArr : zeroCopyOutputCache.values()) {
                if (outArr != null && !outArr.wasClosed() && outArr.data() != null) {
                    outputProtectedBuffers.add(outArr.data());
                }
            }
        }

        // Collect eligible buffers from the cache into pendingClose.
        // freePendingBuffers skips buffers whose release was already claimed.
        int collected = 0;
        int protectedOutputCount = 0;
        for (int i = 0; i < slotArrayCache.length; i++) {
            INDArray arr = slotArrayCache[i];
            if (arr != null && !arr.wasClosed()) {
                DataBuffer buf = arr.data();
                if (buf != null && !buf.wasClosed()) {
                    // Skip buffers that belong to requested outputs (zeroCopyOutputCache).
                    // These will be freed by closeZeroCopyOutputCache() later.
                    if (outputProtectedBuffers.contains(buf)) {
                        protectedOutputCount++;
                        slotArrayCache[i] = null;
                        continue;
                    }
                    // Undo setCloseable(false) poisoning from directExecHelper().
                    // Session intermediates are marked constant via setCloseable(false)
                    // → setConstant(true). Without undoing this, the slot cache cannot
                    // free ANY buffers during session reset, leaking all GPU memory.
                    // BUT: never un-poison real constants protected by the plan.
                    if (buf.isConstant() && !buf.isAttached()) {
                        if (protectedConstantBuffers == null || !protectedConstantBuffers.containsKey(buf)) {
                            try {
                                buf.setConstant(false);
                            } catch (Exception ignored) {}
                        }
                    }
                    if (!buf.isConstant()) {
                        pendingClose.add(buf);
                        collected++;
                    }
                }
            }
            slotArrayCache[i] = null;
        }
        if (protectedOutputCount > 0) {
            log.debug("    closeSlotArrayCache: protected {} output buffers from premature free",
                     protectedOutputCount);
        }

        if (collected == 0) {
            log.debug("    closeSlotArrayCache: nothing to free");
            return;
        }

        log.debug("    closeSlotArrayCache: collected {} buffers, calling freePendingBuffers", collected);

        NativeOps nativeOps = NativeOpsHolder.getInstance().getDeviceNativeOps();
        Pointer stream = null;
        if (nativePlanHandle != null && !nativePlanHandle.isNull()) {
            stream = nativeOps.dspGetExecutionStream(nativePlanHandle);
        }
        if (stream == null) {
            stream = DeviceMemoryManager.getInstance().getFreshExecutionStream();
        }

        // Free with full dedup. liveGpuAddresses=null because no slots are live during close().
        int[] stats = freePendingBuffers(nativeOps, stream, null);
        pendingClose.clear();

        log.debug("    closeSlotArrayCache: freePendingBuffers done ({}/{} freed, {}MB)", stats[0], stats[1], stats[2]);

        // Trim memory pool so freed memory is immediately available
        if (stream != null) {
            int currentDevice = Nd4j.getAffinityManager().getDeviceForCurrentThread();
            nativeOps.trimMemoryPoolOnStream(currentDevice, stream);
            // Cross-device frees use stream 0 on target device — sync that stream
            for (int d = 0; d < cachedNumDevices; d++) {
                if (d != currentDevice) {
                    nativeOps.trimMemoryPoolOnStream(d, null);
                }
            }
        }
        log.debug("    closeSlotArrayCache: DONE");
    }

    /**
     * Release all GPU memory held by intermediate computation results on the C++ native
     * plan, while keeping the plan handle alive for reuse. This frees:
     * <ul>
     *   <li>Non-weight NDArrays from output slots (SLOT_OWNED buffers)</li>
     *   <li>Per-segment CUDA graph replay handles (workspaces, host pointers)</li>
     *   <li>cuBLAS workspace (~256 MB)</li>
     *   <li>Batch-zero, batch-D2D, and batched-GEMM device arrays</li>
     *   <li>MmulHelper cast cache (thread-local FP16-to-FP32 staging)</li>
     * </ul>
     *
     * <p>After this call the plan is in a "cold" state — the next {@code execute()} will
     * re-warm (re-detect view producers, re-capture CUDA graphs, re-allocate workspace, etc.)
     * just like the very first execution after compilation.</p>
     *
     * <p>Use this between VLM decode runs to reclaim GPU memory (~14 GB for large models)
     * without the cost of plan re-compilation.</p>
     *
     * <p>Also clears the Java-side slot array cache and trims the CUDA memory pool.</p>
     *
     * @return the number of intermediate NDArrays freed on the C++ side, or 0 if no
     *         native plan is compiled
     */
    public int releaseGpuIntermediates() {
        nativeExecLock.lock();
        int callerDevice = currentDeviceForTeardown();
        try {
            requireNoNativeBindings("releaseGpuIntermediates");
            ensureExecutionDevice();
            return releaseGpuIntermediatesLocked();
        } finally {
            restoreCallerDeviceAfterTeardown(callerDevice);
            nativeExecLock.unlock();
        }
    }

    /** Must be called with {@link #nativeExecLock} held on the plan's execution device. */
    private int releaseGpuIntermediatesLocked() {
        requireNoNativeBindings("releaseGpuIntermediates");
        invalidateCompletedExecution();
        if (migrationCleanupPending) cleanupFailedMigrations();
        log.debug("releaseGpuIntermediates: START");

        // Step 1: Clear Java-side slot array cache (frees Java-managed DataBuffers)
        closeSlotArrayCache();

        // Step 2: Call C++ releaseGpuIntermediates (frees CUDA graphs, replay workspaces,
        //         cuBLAS workspace, and non-weight output slot NDArrays)
        int freedCount = 0;
        if (nativePlanHandle != null && !nativePlanHandle.isNull()) {
            NativeOps nativeOps = NativeOpsHolder.getInstance().getDeviceNativeOps();
            freedCount = releaseCopiedNativeResources(nativeOps, nativePlanHandle);
            log.debug("releaseGpuIntermediates: C++ freed {} intermediate arrays", freedCount);

            // Step 3: Trim CUDA memory pool so freed memory is returned to CUDA
            Pointer stream = DeviceMemoryManager.getInstance().getFreshExecutionStream();
            if (stream != null) {
                int currentDevice = Nd4j.getAffinityManager().getDeviceForCurrentThread();
                nativeOps.trimMemoryPoolOnStream(currentDevice, stream);
                int numDevices = Nd4j.getAffinityManager().getNumberOfDevices();
                for (int d = 0; d < numDevices; d++) {
                    if (d != currentDevice) {
                        nativeOps.trimMemoryPoolOnStream(d, null);
                    }
                }
            }
        } else {
            log.debug("releaseGpuIntermediates: no native plan handle, skipping C++ release");
        }

        // Step 4: Reset Java-side execution state for re-warming
        frozenOutputsInitialized = false;
        frozenCallCount = 0;
        closeZeroCopyOutputCache();

        log.debug("releaseGpuIntermediates: DONE (freed {} C++ arrays)", freedCount);
        return freedCount;
    }

    private int currentDeviceForTeardown() {
        try {
            return DeviceMemoryManager.getInstance().getCurrentDeviceId();
        } catch (Throwable ignored) {
            return -1;
        }
    }

    private void restoreCallerDeviceAfterTeardown(int callerDevice) {
        if (callerDevice < 0) return;
        try {
            int currentDevice = DeviceMemoryManager.getInstance().getCurrentDeviceId();
            if (currentDevice != callerDevice) {
                DeviceMemoryManager.getInstance().switchDevice(
                        callerDevice, "DSP.executorTeardown", "restore-caller-device");
            }
        } catch (Throwable restoreFailure) {
            log.warn("Unable to restore caller device {} after DSP teardown: {}",
                    callerDevice, restoreFailure.getMessage());
        }
    }

    /**
     * Returns an output wrapper owned by the exact backend that created the graph context.
     */
    private static OpaqueNDArray getOwnedOutput(OpaqueContext context, int outputIndex) {
        NativeBufferOwner owner = context.backendOwner();
        OpaqueNDArray output = owner.nativeOps().getOutputArrayNative(context, outputIndex);
        if (output != null && !output.isNull()) {
            output.attachOwner(owner);
        }
        return output;
    }

    /**
     * Reads the underlying {@code sd::NDArray*} pointer stored inside a JavaCPP {@link OpaqueNDArray}
     * wrapper slot ({@code sd::NDArray**}), returning {@code 0L} if the wrapper or inner pointer is null.
     * {@link OpaqueNDArray#address()} returns the wrapper slot address, which differs between separate
     * JNI wrappers (e.g. {@code OpaqueNDArray.fromINDArray} vs {@code getOutputArrayNative}) even when
     * both wrap the exact same native {@code sd::NDArray*}.
     */
    private static long rawNDArrayAddress(OpaqueNDArray array) {
        if (array == null || array.isNull()) {
            return 0L;
        }
        return new LongPointer(array).get(0);
    }

    /**
     * Resolve a flat native output-slot index back to its Java plan producer.
     * Native lifecycle validation reports flat slots because it intentionally does
     * not retain Java variable names; appending this context turns an otherwise
     * opaque ownership failure into an actionable op/output diagnosis.
     */
    private static String describePlanOutputSlot(DynamicShapePlan plan, String errorMessage) {
        if (plan == null || errorMessage == null) {
            return "";
        }

        int marker = errorMessage.indexOf("slot ");
        if (marker < 0) {
            return "";
        }
        int start = marker + "slot ".length();
        int end = start;
        while (end < errorMessage.length() && Character.isDigit(errorMessage.charAt(end))) {
            end++;
        }
        if (end == start) {
            return "";
        }

        final int outputSlot;
        try {
            outputSlot = Integer.parseInt(errorMessage.substring(start, end));
        } catch (NumberFormatException ignored) {
            return "";
        }

        DynamicShapeSlot[] planSlots = plan.getSlots();
        if (planSlots == null) {
            return " [flat output slot " + outputSlot + ", Java plan has no slots]";
        }
        for (int step = 0; step < planSlots.length; step++) {
            DynamicShapeSlot slot = planSlots[step];
            if (slot == null || slot.getOutputSlotIndices() == null) {
                continue;
            }
            int[] indices = slot.getOutputSlotIndices();
            String[] names = slot.getOutputVarNames();
            for (int output = 0; output < indices.length; output++) {
                if (indices[output] == outputSlot) {
                    String variable = names != null && output < names.length
                            ? names[output] : "<unnamed>";
                    return " [plan step " + step + ", op='" + slot.getOpName()
                            + "', output=" + output + ", variable='" + variable + "']";
                }
            }
        }
        return " [flat output slot " + outputSlot + " has no Java plan producer]";
    }

    /**
     * Retain the exact OpaqueNDArray wrapper most recently installed at an input index in
     * {@link #cachedOpContext}. The native context stores a raw NDArray pointer; retaining an older
     * wrapper for the same INDArray is insufficient because every OpaqueNDArray wrapper owns a
     * distinct native NDArray object.
     */
    private void retainContextInputRef(int index, OpaqueNDArray opaque, int inputCount) {
        if (opaque == null || index < 0 || index >= inputCount) {
            return;
        }
        if (contextInputRefs == null || contextInputRefs.length != inputCount) {
            OpaqueNDArray[] retained = new OpaqueNDArray[inputCount];
            if (contextInputRefs != null) {
                System.arraycopy(contextInputRefs, 0, retained, 0,
                        Math.min(contextInputRefs.length, retained.length));
            }
            contextInputRefs = retained;
        }
        contextInputRefs[index] = opaque;
    }

    /**
     * Execute the plan entirely in C++ via a single JNI call.
     *
     * <p>Requires a previously compiled native plan handle (via {@link #compileNativePlan(DynamicShapePlan, GraphExecutionMode, boolean)}
     * or session-level auto-compile). External inputs are resolved and passed as OpaqueNDArray pointers.
     * C++ handles shape inference, memory allocation, op execution, and release scheduling internally.</p>
     *
     * @return output map if native execution succeeded, or null if native execution
     *         is not available (e.g., backend doesn't support it)
     * @throws RuntimeException if native execution fails (caller should fall back to Java)
     */
    Map<String, INDArray> executeNative(DynamicShapePlan plan, Map<String, INDArray> placeholderArrays) {
        return executeNative(plan, placeholderArrays, false);
    }

    /**
     * Invoke the native decode entry on an already compiled plan. This uses the
     * same locked external-input resolution, context binding and output delivery
     * as ordinary execution; only the native entry point differs. Native lifecycle
     * admission remains authoritative. Unsupported bindings fail without retry.
     */
    public Map<String, INDArray> executeSteadyState(DynamicShapePlan plan,
                                                  Map<String, INDArray> placeholderArrays) {
        return executeNative(plan, placeholderArrays, true);
    }

    private Map<String, INDArray> executeNative(DynamicShapePlan plan,
                                               Map<String, INDArray> placeholderArrays,
                                               boolean steadyState) {
        DeviceMemoryManager devices = DeviceMemoryManager.getInstance();
        int callerDevice = devices.getCurrentDeviceId();
        // Every native entry (ordinary, steady-state decode, test access) suppresses
        // DeviceAwareOpExecutioner input-location re-routing from input resolution through
        // readback. Inside a plan, all slots live in plan-managed pools and the plan itself
        // performs cross-segment movement; a DeviceAware-triggered migrate of a plan-internal
        // buffer fights the plan's allocator and target-device caps (observed as
        // MIGRATION_ADMISSION_REJECT → "copy failed: invalid argument" on slot 3901/3970
        // during Gemma serving prefill). The caller's own marker is restored afterwards, so
        // a nested execution never clears an enclosing suppression.
        boolean callerSuppressed = DeviceAwareOpExecutioner.isDspRoutingSuppressionMarked();
        Throwable executionFailure = null;
        nativeExecLock.lock();
        try {
            DeviceAwareOpExecutioner.setDspRoutingSuppressed(true);
            if (closed) throw new IllegalStateException("Cannot execute a closed DSP executor");
            if (activeNativeBinding != null) throw new IllegalStateException("Complete binding use before executor execution");
            invalidateCompletedExecution();
            // A failed completion/close must be retried BEFORE another dispatch can evict
            // leases or rebind contexts. Never free a still-pending async source on success.
            if (migrationCleanupPending) cleanupFailedMigrations();
            // Everything allocated here is owned by this executor (closed explicitly) or
            // handed to the caller as a result, and both outlive the caller's session
            // workspace. Allocated inside it, the readback copies would train a FIRST_LOOP
            // workspace to a one-off prefill peak and be detached (copied) again on return.
            try (MemoryWorkspace ignored = Nd4j.getMemoryManager().scopeOutOfWorkspaces()) {
                Map<String, INDArray> result = executeNativeLocked(plan, placeholderArrays, steadyState);
                // Commit the actual installed inputs only after migration, execution and
                // readback succeed. Inactive handle snapshots retain their own borrowers.
                if (nativePlanHandle != null && !nativePlanHandle.isNull()) {
                    retainExternalInputsForPlan(nativePlanHandle.address(), externalInputs);
                }
                // Destinations now belong to a successful lease (possibly captured graphs).
                pendingMutableReplicaNames.clear();
                migrationCopyDevices.clear();
                migrationInputsBound = false;
                Set<INDArray> returnedArrays = Collections.newSetFromMap(new IdentityHashMap<>());
                returnedArrays.addAll(result.values());
                retiredMigrationArrays.removeIf(returnedArrays::contains);
                closeRetiredMigrationArrays();
                completedExecutionOwner = MultiBackendNativeOpsHolder.getInstance().getOwnerForNativeOps(
                        NativeOpsHolder.getInstance().getDeviceNativeOps());
                completedExecutionHandle = nativePlanHandle;
                completedExecutionPlan = plan;
                completedExecutionInputs = externalInputs.clone();
                completedExecutionKeys = plan.getExternalInputKeys().clone();
                completedExecutionOutputs = new ArrayList<>(plan.getRequestedOutputs());
                return result;
            } catch (RuntimeException | Error failure) {
                migrationCleanupPending = true;
                try {
                    cleanupFailedMigrations();
                } catch (RuntimeException | Error cleanupFailure) {
                    failure.addSuppressed(cleanupFailure);
                }
                throw failure;
            }
        } catch (RuntimeException | Error failure) {
            executionFailure = failure;
            throw failure;
        } finally {
            try {
                if (devices.getCurrentDeviceId() != callerDevice) {
                    devices.switchDevice(callerDevice, "DSP.executeNative", "restore-caller-device");
                }
            } catch (RuntimeException | Error restoreFailure) {
                if (executionFailure == null) throw restoreFailure;
                executionFailure.addSuppressed(restoreFailure);
            } finally {
                DeviceAwareOpExecutioner.setDspRoutingSuppressed(callerSuppressed);
                nativeExecLock.unlock();
            }
        }
    }

    /** Execute while holding the executor lifecycle lock from dispatch through readback. */
    private Map<String, INDArray> executeNativeLocked(DynamicShapePlan plan, Map<String, INDArray> placeholderArrays,
                                                     boolean steadyState) {
        NativeOps nativeOps = NativeOpsHolder.getInstance().getDeviceNativeOps();
        NativeBufferOwner backendOwner =
                MultiBackendNativeOpsHolder.getInstance().getOwnerForNativeOps(nativeOps);

        // Pin thread to the plan's execution device at the VERY START, before any
        // input resolution or array allocation. Without this, ops that ran between
        // decode steps (token sampling, embedding) can leave the thread on a different
        // device, causing Nd4j.create* / arange / scalar calls during input resolution
        // to allocate arrays on the wrong GPU. On non-peer multi-GPU systems, those
        // wrong-device arrays then require cross-device migration which can produce
        // stale pointers and CUDA error 700.
        if (nativeExecutionDevice >= 0) {
            int currentDevice = DeviceMemoryManager.getInstance().getCurrentDeviceId();
            if (currentDevice != nativeExecutionDevice) {
                DeviceMemoryManager.getInstance().switchDevice(nativeExecutionDevice,
                        "DSP.executeNative", "pin-to-plan-device");
            }
        }

        // Native plan compilation is explicit (or controlled by InferenceSession auto-compile).
        if (!isNativePlanCompiled(plan)) {
            throw new RuntimeException("Native executor: plan not precompiled for native execution. " +
                    "Ensure compileNativePlan() is called before executeNative().");
        }

        // Re-dispatch through the C++ NativePlanCache for current placeholder shapes.
        // O(1) cache hit for matching shapes; swaps to a different plan when shapes drift.
        // This is what lets the plan cache's shape-keyed dispatch enforce slot immutability —
        // each shape-sig gets its own plan with its own bound slots.
        //
        // When shapes are frozen, we still need to detect when placeholder shapes CHANGE
        // (e.g., VLM prefill seq=N → decode seq=1 → prefill seq=N on next page).
        // Each distinct shape gets its own plan in the C++ cache. The C++ cache handles
        // shape-keyed dispatch natively — we just need to call it when shapes change.
        // Skip redispatch ONLY when frozen AND shapes are the same (performance optimization).
        long currentShapeHash = computePlaceholderShapeHash(placeholderArrays);
        boolean shapesChanged = (lastDispatchedShapeHash != 0 && currentShapeHash != lastDispatchedShapeHash);
        boolean needsRedispatch = (nativePlanHandle == null || nativePlanHandle.isNull())
                || (!isShapesFrozen() && !hadFrozenPlan)
                || shapesChanged;
        if (needsRedispatch) {
            redispatchForCurrentShapes(placeholderArrays, shapesChanged);
        }
        lastDispatchedShapeHash = currentShapeHash;
        applyMutableExternalInputsIfNeeded(nativeOps, nativePlanHandle);

        // Per-execute diagnostics are gated before the message is built: record() would drop it
        // when EXECUTE is off, but only after the concatenation had already run on every call.
        final boolean executeDiagnostics = DspDiagnostics.isEnabled(DspDiagnostics.EXECUTE);
        if (executeDiagnostics) {
            DspDiagnostics.record(DspDiagnostics.EXECUTE,
                    "Java: executeNative ENTER executionCount=" + lifecycleExecutionCount() +
                    " frozen=" + isShapesFrozen() + " slots=" + plan.getSlots().length);
        }

         // Resolve external inputs (constants, variables, placeholders)
        // When frozen, cache constant/variable arrays and only re-resolve placeholders
        String[] extKeys = plan.getExternalInputKeys();
        // Debug: identify external input 1331 (slot -1332) for H2D sync diagnostics
        if (Nd4j.getEnvironment().isDebug() && extKeys.length > 1331) {
            log.info("EXT_INPUT_1331: name='{}' total={}", extKeys[1331], extKeys.length);
        }
        INDArray[] extInputs;
        // Track indices of stale non-placeholder inputs refreshed in the fast path.
        // Declared here (outer scope) so the frozen fast path can access them.
        int[] staleNonPlaceholderIndices = null;
        int staleNonPlaceholderCount = 0;
        if (isShapesFrozen() && cachedInputArrays != null && cachedInputArrays.length == extKeys.length) {
            if (executeDiagnostics) {
                DspDiagnostics.record(DspDiagnostics.EXECUTE,
                        "Java: external inputs FAST PATH (frozen, " + extKeys.length + " cached)");
            }
            // Fast path: reuse cached constant/variable arrays, only re-resolve placeholders.
            // Use a reusable working array so we don't corrupt cachedInputArrays (needed for identity comparison)
            // but also don't allocate a new array on every decode step (1332+ entries × 250 tokens = GC pressure).
            if (frozenExtInputsWorkingCopy == null || frozenExtInputsWorkingCopy.length != extKeys.length) {
                frozenExtInputsWorkingCopy = new INDArray[extKeys.length];
            }
            System.arraycopy(cachedInputArrays, 0, frozenExtInputsWorkingCopy, 0, extKeys.length);
            extInputs = frozenExtInputsWorkingCopy;
            // Re-resolve VARIABLE-type inputs that may have been rebound via
            // associateArrayWithVariable(). That method updates SameDiff's storage
            // (variablesArrays) but not cachedInputArrays, so the frozen fast path
            // would silently use the old INDArray forever. Re-resolve from
            // sd.getVariable(name).getArr() and update extInputs[i] (but NOT
            // cachedInputArrays[i]) so the generic catch-all at the bottom of
            // the frozen path detects the identity change and properly rebinds
            // the C++ opContext with setGraphContextInputArray.
            //
            // Use cached variable-type indices to avoid HashMap lookups on all
            // 1332+ entries every step. Only VARIABLE-type entries (not CONSTANT,
            // not PLACEHOLDER) can be rebound — typically 0-5 entries in LLM models.
            if (cachedVariableTypeIndices == null) {
                // Build index cache on first frozen call
                int count = 0;
                for (int i = 0; i < extKeys.length; i++) {
                    if (inputIsPlaceholder != null && inputIsPlaceholder[i]) continue;
                    SDVariable var = resolveExternalVariable(plan, extKeys[i]);
                    if (var != null && var.getVariableType() == VariableType.VARIABLE) {
                        count++;
                    }
                }
                cachedVariableTypeIndices = new int[count];
                int idx = 0;
                for (int i = 0; i < extKeys.length; i++) {
                    if (inputIsPlaceholder != null && inputIsPlaceholder[i]) continue;
                    SDVariable var = resolveExternalVariable(plan, extKeys[i]);
                    if (var != null && var.getVariableType() == VariableType.VARIABLE) {
                        cachedVariableTypeIndices[idx++] = i;
                    }
                }
                DspDiagnostics.record(DspDiagnostics.EXECUTE,
                        "Java: cached " + count + " VARIABLE-type ext input indices out of "
                                + extKeys.length + " total");
            }
            int variableRebindCount = 0;
            for (int vi : cachedVariableTypeIndices) {
                INDArray current = peekVariableArray(resolveExternalVariable(plan, extKeys[vi]));
                if (current != null && current != cachedInputArrays[vi]) {
                    extInputs[vi] = detachIfWorkspaceBacked(current, extKeys[vi]);
                    variableRebindCount++;
                }
            }
            if (variableRebindCount > 0) {
                DspDiagnostics.record(DspDiagnostics.EXECUTE,
                        "Java: FROZEN_FAST_PATH re-resolved " + variableRebindCount
                                + " VARIABLE-type inputs (associateArrayWithVariable rebind)");
            }
            // Re-resolve any inputs whose DataBuffer has been freed between steps.
            // This can happen when setCloseable(true)+close() is called on KV outputs
            // that share a DataBuffer with past_key_values inputs.
            // Constants are protected by protectedConstantBuffers and should never be stale.
            int staleCount = 0;
            int resolvedCount = 0;
            int staleConstantCount = 0;
            int stalePlaceholderCount = 0;
            int staleOtherCount = 0;
            for (int i = 0; i < extKeys.length; i++) {
                if (extInputs[i] != null && !isArrayLive(extInputs[i])) {
                    staleCount++;
                    boolean overriddenByPlaceholder = inputIsPlaceholder != null && i < inputIsPlaceholder.length
                            && inputIsPlaceholder[i] && placeholderArrays != null
                            && placeholderArrays.containsKey(extKeys[i]);
                    SDVariable var = resolveExternalVariable(plan, extKeys[i]);
                    VariableType vt = var != null ? var.getVariableType() : null;
                    if (!overriddenByPlaceholder && var != null && (vt == VariableType.CONSTANT
                            || vt == VariableType.VARIABLE)) {
                        staleConstantCount++;
                        INDArray fresh = peekVariableArray(var);
                        if (isArrayLive(fresh)) {
                            // The Java layer can re-resolve to the new array, but the C++ frozen
                            // plan holds raw NDArray* pointers baked into segment snapshots and
                            // CUDA graph arg tables from the ORIGINAL buffer. Those pointers are
                            // now dangling (the old buffer was freed). setGraphContextInputArray
                            // updates the opContext, but frozen segments don't re-read from opContext —
                            // they use their baked snapshot. Continuing would cause a use-after-free
                            // crash in native code (SIGSEGV in Workspace::allocateBytes).
                            // Throw here so callers get a clean Java exception instead of a JVM crash.
                            throw new RuntimeException(
                                "LIFECYCLE_ERROR: external input '" + extKeys[i] + "' (type=" + vt +
                                ") DataBuffer was closed and re-resolved to a new buffer between " +
                                "frozen DSP executions. The C++ frozen plan holds baked pointers to " +
                                "the OLD buffer which is now freed — continuing would cause a " +
                                "use-after-free crash. Close the plan executor or unfreeze shapes " +
                                "before swapping variable buffers. " +
                                "(dtype=" + fresh.dataType() +
                                ", shape=" + Arrays.toString(fresh.shape()) + ")");
                        } else {
                            throw new RuntimeException(
                                "LIFECYCLE_ERROR: external input '" + extKeys[i] + "' (type=" + vt +
                                ") DataBuffer was closed between DSP executions — " +
                                "constant/variable was freed while plan active. " +
                                "This indicates a bug in session cleanup: protectedConstantBuffers " +
                                "should have prevented this closure. " +
                                "(dtype=" + (fresh != null ? fresh.dataType() : "unknown") +
                                ", shape=" + (fresh != null ? Arrays.toString(fresh.shape()) : "unknown") + ")");
                        }
                    } else if ((overriddenByPlaceholder || vt == VariableType.PLACEHOLDER) && placeholderArrays != null) {
                        stalePlaceholderCount++;
                        INDArray ph = placeholderArrays.get(extKeys[i]);
                        if (ph != null && isArrayLive(ph)) {
                            extInputs[i] = detachIfWorkspaceBacked(ph, extKeys[i]);
                            resolvedCount++;
                        } else {
                            // Stale placeholder with no live replacement in the map.
                            // Passing a closed DataBuffer to native code causes SIGSEGV —
                            // the C++ plan dereferences freed GPU memory in Workspace::allocateBytes.
                            // Throw a clean Java exception instead of crashing the JVM.
                            throw new RuntimeException(
                                "LIFECYCLE_ERROR: external input '" + extKeys[i] + "' (type=PLACEHOLDER)" +
                                " DataBuffer was closed between DSP executions and no live replacement " +
                                "was provided in placeholderArrays. " +
                                (ph != null ? "(placeholder present but closed)" :
                                    "(placeholder missing from map)") +
                                " — cannot proceed, would use-after-free in native code.");
                        }
                    } else {
                        staleOtherCount++;
                        // Stale input of unrecognized type (null variable or unexpected VariableType).
                        // We cannot re-resolve it. Passing the closed DataBuffer to native code
                        // causes SIGSEGV. Throw a clean Java exception.
                        throw new RuntimeException(
                            "LIFECYCLE_ERROR: external input '" + extKeys[i] + "' (type=" + vt + ")" +
                            " DataBuffer was closed between DSP executions and cannot be re-resolved — " +
                            "variable type is not CONSTANT/VARIABLE/PLACEHOLDER. " +
                            "Continuing would use-after-free in native code.");
                    }
                }
            }
            if (staleCount > 0) {
                DspDiagnostics.record(DspDiagnostics.MEMORY,
                    "Java: external inputs fast path: " + staleCount + " stale, " +
                    resolvedCount + " resolved, " + (staleCount - resolvedCount) + " unresolvable");
                log.info("STALE_BUFFER_SCAN: total={} constants={} placeholders={} other={} resolved={}",
                        staleCount, staleConstantCount, stalePlaceholderCount, staleOtherCount, resolvedCount);
            }
            if (placeholderArrays != null && !placeholderArrays.isEmpty()
                    && inputIsPlaceholder != null) {
                for (int i = 0; i < extKeys.length; i++) {
                    if (inputIsPlaceholder[i]) {
                        INDArray ph = placeholderArrays.get(extKeys[i]);
                        if (ph != null) {
                            if (!isArrayLive(ph)) {
                                throw new RuntimeException(
                                    "LIFECYCLE_ERROR: placeholder input '" + extKeys[i] +
                                    "' DataBuffer was closed — cannot pass freed buffer to native plan.");
                            }
                            extInputs[i] = detachIfWorkspaceBacked(ph, extKeys[i]);
                        }
                    }
                }
            }
        } else {
            if (executeDiagnostics) {
                DspDiagnostics.record(DspDiagnostics.EXECUTE,
                        "Java: external inputs SLOW PATH (resolving " + extKeys.length + " inputs fresh)");
            }
            extInputs = new INDArray[extKeys.length];
            for (int i = 0; i < extKeys.length; i++) {
                String varName = extKeys[i];
                INDArray arr = null;
                if (placeholderArrays != null) {
                    arr = placeholderArrays.get(varName);
                    if (arr != null && !isArrayLive(arr)) {
                        throw new RuntimeException(
                            "LIFECYCLE_ERROR: external input '" + varName + "' (type=PLACEHOLDER)" +
                            " DataBuffer was closed — cannot pass freed buffer to native plan.");
                    }
                    arr = detachIfWorkspaceBacked(arr, varName);
                }
                if (arr == null) {
                    SDVariable var = resolveExternalVariable(plan, varName);
                    if (var != null &&
                            (var.getVariableType() == VariableType.CONSTANT ||
                                    var.getVariableType() == VariableType.VARIABLE ||
                                    var.getVariableType() == VariableType.ARRAY)) {
                        arr = detachIfWorkspaceBacked(peekVariableArray(var), varName);
                        if (arr != null && !isArrayLive(arr)) {
                            throw new RuntimeException(
                                "LIFECYCLE_ERROR: external input '" + varName + "' (type=" +
                                var.getVariableType() + ") DataBuffer was closed between DSP executions — " +
                                "constant/variable was freed while plan active. " +
                                "This indicates a bug in session cleanup: protectedConstantBuffers " +
                                "should have prevented this closure. " +
                                "(dtype=" + arr.dataType() + ", shape=" + Arrays.toString(arr.shape()) + ")");
                        }
                    }
                }
                if (arr == null) {
                    SDVariable missing = resolveExternalVariable(plan, varName);
                    if (missing != null && missing.getVariableType() == VariableType.PLACEHOLDER) {
                        if (isSwitchGatedExternalInput(plan, i)) {
                            // Control-flow Switch data placeholder omitted on an untaken branch
                            // (e.g., ONNX If past_key_values when use_cache_branch=false): pass an
                            // empty sentinel matching its declared dtype so Switch routes the live
                            // arm without reading the inactive branch.
                            DataType dt = missing.dataType() != null ? missing.dataType() : DataType.FLOAT;
                            arr = Nd4j.empty(dt);
                        } else {
                            // The caller's mistake, reported as the non-DSP path reports it.
                            throw new IllegalArgumentException("No array was provided for required placeholder variable \""
                                    + varName + "\"");
                        }
                    } else {
                        throw new RuntimeException("Native executor: missing external input '" + varName +
                                "' (index " + i + "/" + extKeys.length + "). " +
                                "All external inputs must be resolved. No fallback permitted." +
                                " | extKeys=" + Arrays.toString(extKeys) +
                                " planOutputs=" + (currentPlan != null ? currentPlan.getRequestedOutputs() : null) +
                                " planId=" + System.identityHashCode(currentPlan) +
                                " sdVars=" + (sd != null ? sd.variableMap().keySet() : null));
                    }
                }
                extInputs[i] = arr;
            }
        }

        // Publish in-flight inputs for failure protection. Do not overwrite the committed
        // handle snapshot yet: migration can replace these entries with owned replicas.
        this.externalInputs = extInputs;

        // Debug metadata only; value reductions would force host reads on CUDA.
        if (Nd4j.getEnvironment().isDebug() && extInputs.length > 1331 && extInputs[1331] != null) {
            INDArray ext1331 = extInputs[1331];
            log.info("EXT_INPUT_1331_METADATA: shape={} dtype={} length={} isAttached={}",
                    Arrays.toString(ext1331.shape()),
                    ext1331.dataType(),
                    ext1331.length(),
                    ext1331.isAttached());
        }

        // ATTN_DIAG + EXT_INPUT_WRITE diagnostics — only when debug is enabled
        if (log.isDebugEnabled()) {
            for (int i = 0; i < extKeys.length; i++) {
                if (extKeys[i].contains("past_key_values")) {
                    INDArray arr = extInputs[i];
                    log.debug("ATTN_DIAG_JAVA: extIdx={} name='{}' rank={} shape={} empty={} length={} dtype={}",
                            i, extKeys[i],
                            arr != null ? arr.rank() : -1,
                            arr != null ? Arrays.toString(arr.shape()) : "null",
                            arr != null ? arr.isEmpty() : true,
                            arr != null ? arr.length() : 0,
                            arr != null ? arr.dataType() : "null");
                }
            }

            int nullCount = 0, emptyCount = 0, dataCount = 0;
            for (int i = 0; i < extInputs.length; i++) {
                INDArray arr = extInputs[i];
                if (arr == null) {
                    nullCount++;
                    log.debug("EXT_INPUT_WRITE: idx={} name='{}' shape=null empty=true written=false", i, extKeys[i]);
                } else if (arr.isEmpty() || arr.length() == 0) {
                    emptyCount++;
                    log.debug("EXT_INPUT_WRITE: idx={} name='{}' shape={} empty=true written=false",
                            i, extKeys[i], Arrays.toString(arr.shape()));
                } else {
                    dataCount++;
                }
            }
            log.debug("EXT_INPUT_WRITE_SUMMARY: total={} null={} empty={} withData={}", extInputs.length, nullCount, emptyCount, dataCount);
        }

        // GATHER DIAGNOSTIC: dump external inputs that are [1,1] INT64 (likely position_ids for gather slot 0)
        // Gated behind isDebugEnabled — getInt(0) forces D2H sync, log.info() allocates strings.
        // Running unconditionally on every decode step costs ~1-5ms/step from the D2H sync alone.
        if (log.isDebugEnabled()) {
            for (int i = 0; i < Math.min(extInputs.length, 1333); i++) {
                INDArray arr = extInputs[i];
                if (arr != null && arr.rank() == 2 && arr.shape()[0] == 1 && arr.shape()[1] == 1
                        && arr.dataType() == DataType.INT64) {
                    long val = arr.getInt(0);
                    log.debug("GATHER_DIAG: extIdx={} name='{}' shape=[1,1] INT64 value={} executionCount={}",
                            i, extKeys[i], val, lifecycleExecutionCount());
                }
            }
        }

        // ═══════════════════════════════════════════════════════════════════
        // MULTI-GPU DEVICE COHERENCY
        // ═══════════════════════════════════════════════════════════════════
        // Determine which device holds the majority of external input data.
        // For multi-GPU scenarios (e.g., draft model weights on device 1 after
        // failover from OOM device 0), the entire DSP execution — including
        // CUDA graph capture and replay — must happen on the device where the
        // data lives. Non-peer GPUs cannot cross-access each other's memory.
        //
        // On first call: scan all external inputs to find majority device.
        // On subsequent calls: reuse cached device (data doesn't move).
        // ═══════════════════════════════════════════════════════════════════
        int previousDevice = Nd4j.getAffinityManager().getDeviceForCurrentThread();
        boolean deviceSwitched = false;
        int numDevices = Nd4j.getAffinityManager().getNumberOfDevices();
        if (numDevices > 1) {
            NativeOps nOps = NativeOpsHolder.getInstance().getDeviceNativeOps();
            if (nativeExecutionDevice < 0) {
                // First call: determine best execution device.
                // Strategy: prefer the device with the most data (data locality).
                // "Most free memory" is wrong for asymmetric multi-GPU (e.g., 24GB + 8GB):
                // the small GPU may have more free memory initially but OOMs when
                // model constants (~5GB) get replicated to it.
                // Tiebreaker: most free memory among devices with equal data.
                //
                // resolveArrayDevice() prefers actual native pointer ownership.
                // AllocationPoint metadata is only the fallback for host-only inputs:
                // allocator routing and replication can leave that logical metadata
                // pointing at a different device than the resident CUDA allocation.
                long[] deviceBytes = new long[numDevices];
                for (INDArray arr : extInputs) {
                    if (arr != null && arr.data() != null && !arr.data().wasClosed()) {
                        // Pass -1 as fallback so host-only / unplaced arrays don't
                        // bias selection toward the current thread's device.
                        int devId = resolveArrayDevice(arr, numDevices, -1);
                        if (devId >= 0 && devId < numDevices) {
                            deviceBytes[devId] += arr.length() * arr.data().getElementSize();
                        }
                    }
                }

                // Data locality is the primary selection criterion: native kernels
                // (Triton, cuBLAS, scalarSimpleShaped, etc.) launch with arg tables
                // containing raw device pointers, and those pointers are only valid
                // on the device where the DataBuffer was allocated. Executing on a
                // different device produces CUDA error 700 (illegal memory access),
                // which poisons the CUDA context for the entire process.
                //
                // Pick the device holding the largest share of input bytes. Ties and
                // empty-data edge cases (no external inputs placed on any device)
                // fall back to free-memory selection via selectBestGpu().
                int bestDataDevice = -1;
                long bestDataBytes = 0;
                boolean dataTied = false;
                for (int d = 0; d < numDevices; d++) {
                    if (deviceBytes[d] > bestDataBytes) {
                        bestDataDevice = d;
                        bestDataBytes = deviceBytes[d];
                        dataTied = false;
                    } else if (deviceBytes[d] == bestDataBytes && bestDataBytes > 0) {
                        dataTied = true;
                    }
                }

                int bestDevice;
                if (bestDataDevice >= 0 && !dataTied) {
                    bestDevice = bestDataDevice;
                } else if (bestDataDevice < 0 && previousDevice >= 0 && previousDevice < numDevices) {
                    // No data placed on any device: run where the caller is, which is where the
                    // outputs are wanted, so nothing moves. Free memory alone picked another device
                    // (on Vulkan the llvmpipe CPU device, whose free memory is the host's), and a
                    // device with no path to the caller's then could not return the outputs.
                    bestDevice = previousDevice;
                } else {
                    // Exact tie: the tied device with the most pool-aware free memory.
                    List<Integer> tied = new ArrayList<>();
                    for (int d = 0; d < numDevices; d++) {
                        if (deviceBytes[d] == bestDataBytes) tied.add(d);
                    }
                    bestDevice = DeviceMemoryManager.getInstance().selectBestGpu(tied);
                }
                nativeExecutionDevice = bestDevice;
                // The report queries every device's free/total memory: build it only when it is logged.
                if (log.isDebugEnabled()) {
                    StringBuilder sb = new StringBuilder("DSP device selection: ");
                    for (int d = 0; d < numDevices; d++) {
                        long freeMem = nOps.getDeviceFreeMemory(d);
                        long totalMem = nOps.getDeviceTotalMemory(d);
                        sb.append("dev").append(d).append("(data=").append(deviceBytes[d] / (1024 * 1024))
                                .append("MB free=").append(freeMem / (1024 * 1024))
                                .append("MB total=").append(totalMem / (1024 * 1024)).append("MB) ");
                    }
                    sb.append("-> execution on device ").append(bestDevice);
                    log.debug(sb.toString());
                }
                if (nativeExecutionDevice != previousDevice && log.isDebugEnabled()) {
                    log.debug("DSP native executor: best device={} ({}MB free), switching from device {}",
                            nativeExecutionDevice,
                            nOps.getDeviceFreeMemory(bestDevice) / (1024 * 1024),
                            previousDevice);
                }
            }

            // Switch CUDA context to the target device if we're not already on it.
            // This is independent from input migration below — the thread may already
            // be on nativeExecutionDevice yet still receive inputs from a different
            // device (second call with the same cached plan but fresh placeholders).
            if (nativeExecutionDevice != previousDevice) {
                DeviceMemoryManager.getInstance().switchDevice(nativeExecutionDevice,
                        "DSP.executeNative", "multi-gpu-coherency");
                deviceSwitched = true;

                // Invalidate cached exec stream — it belongs to the previous device
                cachedExecStream = null;
                execStreamCached = false;
            }

            // Migrate any off-device inputs to nativeExecutionDevice, regardless of
            // whether we just switched devices. The cached nativeExecutionDevice may
            // match previousDevice while inputs still come from a different device
            // (e.g. testCrossDeviceMatmulExecution feeds a device-1 placeholder into
            // a plan that was captured on device 0). Without this migration kernels
            // launch with cross-device pointers and trigger CUDA error 700.
            //
            // For non-peer GPUs, cross-device memory access causes error 700.
            // Use replicateToDevice() instead of dup() because dup() does a direct
            // GPU-to-GPU cudaMemcpy which requires peer access. replicateToDevice()
            // stages through host memory for non-peer GPUs.
            // Cache constant replicas to avoid re-copying model weights every step.
            {
                if (nativeConstantReplicaCache == null) {
                    nativeConstantReplicaCache = new HashMap<>();
                }
                if (nativeConstantReplicaSources == null) {
                    nativeConstantReplicaSources = new HashMap<>();
                }

                // Get device management subsystems for tracking
                TransferSubsystem transferSubsystem = null;
                ReplicaLeakDetector replicaDetector = null;
                PointerStabilityGuard stabilityGuard = null;
                try {
                    transferSubsystem = Nd4j.framework.device().transfers();
                    replicaDetector = Nd4j.framework.device().replicaLeaks();
                    stabilityGuard = Nd4j.framework.device().pointerStability();
                } catch (Exception e) {
                    // Subsystems may not be initialized - continue without tracking
                }

                // ── Multi-GPU sharding: per-external-input consuming device ─────────────
                // For a sharded plan, an external weight consumed ONLY by a secondary-device
                // segment must live on that device, NOT be pulled to the primary execution
                // device below. Pulling it back device-ping-pongs the weight: the device-1
                // segment migrates it to device 1 (warmup), then this loop yanks it to device 0,
                // and on captured-graph replay the baked device-1 address is stale → CUDA err700
                // (illegal access) in the device-1 op. Compute each external input's consuming
                // device from the plan's slot targetDeviceIds; -1=unknown, -2=mixed(both devices).
                int[] extConsumerDevice = null;
                if (numDevices > 1 && currentPlan != null && currentPlan.getSlots() != null) {
                    extConsumerDevice = new int[extInputs.length];
                    Arrays.fill(extConsumerDevice, -1);
                    for (DynamicShapeSlot slot : currentPlan.getSlots()) {
                        int slotDev = slot.getTargetDeviceId();
                        if (slotDev < 0) continue;  // unassigned (single-GPU path) — no constraint
                        int[] srcs = slot.getInputSourceIndices();
                        if (srcs == null) continue;
                        for (int s : srcs) {
                            if (s >= 0) continue;              // internal slot input
                            int extIdx = -(s + 1);
                            if (extIdx < 0 || extIdx >= extConsumerDevice.length) continue;
                            if (extConsumerDevice[extIdx] == -1) extConsumerDevice[extIdx] = slotDev;
                            else if (extConsumerDevice[extIdx] != slotDev) extConsumerDevice[extIdx] = -2;
                        }
                    }
                }

                int migratedCount = 0;
                long migratedBytes = 0;
                for (int i = 0; i < extInputs.length; i++) {
                    INDArray arr = extInputs[i];
                    if (arr != null && arr.data() != null && !arr.data().wasClosed()) {
                        int arrDevice = resolveArrayDevice(arr, numDevices, nativeExecutionDevice);
                        boolean mutablePlaceholder = placeholderArrays != null
                                && placeholderArrays.containsKey(extKeys[i]);
                        Map<String, INDArray> mutableReplicas =
                                nativeMutableReplicaCaches.get(nativePlanHandle.address());
                        boolean hasMutableReplica = mutableReplicas != null
                                && mutableReplicas.containsKey(extKeys[i]);
                        // Native state externals have input/output semantics. Java's
                        // ordinary replicas only refresh inputs and would hide native
                        // writeback. Query classification only when migration is needed.
                        if ((arrDevice != nativeExecutionDevice || hasMutableReplica)
                                && nativeOps.getPlanIsExternalInputVariable(nativePlanHandle, i)
                                && !nativeOps.getPlanIsExternalInputPlaceholder(nativePlanHandle, i)) {
                            continue;
                        }
                        boolean secondaryOnly = extConsumerDevice != null
                                && extConsumerDevice[i] >= 0
                                && extConsumerDevice[i] != nativeExecutionDevice;
                        if (mutablePlaceholder && (hasMutableReplica
                                || (arrDevice != nativeExecutionDevice && !secondaryOnly))) {
                            // Reuse storage, never values. Even a same-device replacement input
                            // must refresh an already installed replica for this plan/input.
                            extInputs[i] = refreshMutableReplica(nativeOps, extKeys[i], arr, numDevices);
                            continue; // the placeholder binding loop below always rebinds it
                        }
                        // Sharding: an input consumed solely by a secondary (non-primary) device
                        // stays on that device — the native per-segment path placed it there and
                        // the captured graph baked its address. Do NOT pull it to the primary.
                        if (extConsumerDevice != null
                                && extConsumerDevice[i] >= 0
                                && extConsumerDevice[i] != nativeExecutionDevice) {
                            continue;
                        }
                        if (arrDevice >= 0 && arrDevice != nativeExecutionDevice) {
                            // Check if migration is blocked by frozen buffer (pointer stability)
                            if (stabilityGuard != null && stabilityGuard.isFrozen(arr)) {
                                // Skip migration - buffer is frozen for graph replay
                                if (log.isDebugEnabled()) {
                                    log.debug("Skipping migration for input[{}]: buffer is frozen (graph replay)", i);
                                }
                                continue;
                            }
                            
                            // Cache any non-placeholder input that doesn't change between
                            // decoder steps. Both CONSTANT and VARIABLE (model weights) are
                            // stable — only placeholders (input_ids, attention_mask, etc.)
                            // change shape/value per step.
                            boolean isPlaceholder = placeholderArrays != null
                                    && extKeys[i] != null && placeholderArrays.containsKey(extKeys[i]);
                            boolean isCacheable = !isPlaceholder;

                            if (isCacheable) {
                                INDArray cached = nativeConstantReplicaCache.get(i);
                                DataBuffer cachedSource = nativeConstantReplicaSources.get(i);
                                boolean sourceMatches = cachedSource == arr.data()
                                        && cached != null && !cached.wasClosed()
                                        && cached.data() != null && !cached.data().wasClosed()
                                        && cached.dataType() == arr.dataType()
                                        && Arrays.equals(cached.shape(), arr.shape())
                                        && resolveArrayDevice(cached, numDevices, nativeExecutionDevice) == nativeExecutionDevice;
                                if (sourceMatches) {
                                    extInputs[i] = cached;
                                    if (cachedInputArrays != null && i < cachedInputArrays.length) {
                                        cachedInputArrays[i] = cached;
                                    }
                                    continue;
                                } else if (cached != null) {
                                    // Source weight was rebound/reshaped/replaced; drop stale replica cleanly
                                    nativeConstantReplicaCache.remove(i);
                                    nativeConstantReplicaSources.remove(i);
                                    if (replicaDetector != null && !cached.wasClosed()) {
                                        replicaDetector.unregisterReplica(cached.getId());
                                    }
                                    if (!cached.wasClosed() && cached.closeable()) {
                                        try {
                                            cached.close();
                                        } catch (Exception ignored) {
                                            // Best-effort cleanup of replaced replica
                                        }
                                    }
                                }
                            }

                            // Cross-device copy into a new plan-device replica (async, no host relay).
                            log.info("DSP MIGRATE: ext[{}] '{}' shape={} dtype={} from device {} to {} (placeholder={}, view={})",
                                    i, extKeys != null && i < extKeys.length ? extKeys[i] : "?",
                                    Arrays.toString(arr.shape()), arr.dataType(),
                                    arrDevice, nativeExecutionDevice, isPlaceholder, arr.isView());
                            long startTime = System.nanoTime();
                            INDArray migrated = migrateConstantReplica(nativeOps, arr, arrDevice, numDevices);
                            long durationNs = System.nanoTime() - startTime;

                            extInputs[i] = migrated;
                            migratedCount++;
                            long elemSize = arr.data().getElementSize();
                            long bytes = arr.length() * elemSize;
                            migratedBytes += bytes;

                            // Record transfer event if tracking is enabled
                            if (transferSubsystem != null && transferSubsystem.isEnabled()) {
                                transferSubsystem.record(TransferEvent.builder()
                                    .variableName(extKeys != null && i < extKeys.length ? extKeys[i] : null)
                                    .sourceDeviceId(arrDevice)
                                    .destDeviceId(nativeExecutionDevice)
                                    .direction(TransferDirection.D2D)
                                    .reason(TransferReason.CONSTANT_REPLICATION)
                                    .bytes(bytes)
                                    .durationNanos(durationNs)
                                    .callerContext("DSP.executeNative")
                                    .build());
                            }

                            // Register replica for leak detection if enabled
                            if (replicaDetector != null && replicaDetector.isEnabled() && isCacheable) {
                                replicaDetector.registerReplica(migrated, 
                                    extKeys != null && i < extKeys.length ? extKeys[i] : "input[" + i + "]",
                                    arrDevice, nativeExecutionDevice);
                            }

                            // Cache non-placeholder replicas for reuse across decode steps
                            if (isCacheable) {
                                nativeConstantReplicaCache.put(i, migrated);
                                nativeConstantReplicaSources.put(i, arr.data());
                            }

                            // Update frozen cache AND invalidate cached opaque pointer.
                            // The frozen fast path compares extInputs[i] identity against
                            // cachedInputArrays[i] to decide whether to re-set the C++ opContext.
                            // Migration changes both to the same migrated object, so identity
                            // matches and the stale C++ pointer is never updated.
                            // Nulling cachedInputOpaques[i] forces the frozen path to re-set it.
                            if (cachedInputArrays != null && i < cachedInputArrays.length) {
                                cachedInputArrays[i] = migrated;
                            }
                            if (cachedInputOpaques != null && i < cachedInputOpaques.length) {
                                cachedInputOpaques[i] = null;
                            }
                            // Track migrated non-placeholder for opContext re-set in frozen path.
                            // The frozen fast path only iterates placeholderIndices — migrated
                            // constants/variables would be skipped, leaving C++ with stale pointers.
                            if (!isPlaceholder) {
                                if (staleNonPlaceholderIndices == null) staleNonPlaceholderIndices = new int[16];
                                if (staleNonPlaceholderCount >= staleNonPlaceholderIndices.length)
                                    staleNonPlaceholderIndices = Arrays.copyOf(
                                            staleNonPlaceholderIndices, staleNonPlaceholderIndices.length * 2);
                                staleNonPlaceholderIndices[staleNonPlaceholderCount++] = i;
                            }
                        }
                    }
                }
                if (migratedCount > 0) {
                    // No commit() needed: each copy ran on the plan device's LC stream, which
                    // the DSP stream waits on at dispatch entry. Packed sources stay retired
                    // until readback (or failed-call completion) commits the copies.

                    // Value updates do not invalidate output storage: frozen direct readback
                    // refreshes every cached output after execution. Shape/plan/dtype changes
                    // still invalidate the cache at their structural lifecycle boundaries.
                    log.info("DSP native executor: migrated {} inputs ({}MB) to device {}, replicaCache={}",
                            migratedCount, migratedBytes / (1024 * 1024), nativeExecutionDevice,
                            nativeConstantReplicaCache != null ? nativeConstantReplicaCache.size() : 0);
                }
            }
        }

        // Wrap remaining execution in try/finally to restore device if we switched
        try {

        // Reuse OpaqueContext across calls to avoid JNI create/delete overhead.
        // Only recreate if input/output count changes.
        int numOutputs = plan.getRequestedOutputs().size();
        int numInputs = extInputs.length;
        if (cachedOpContext == null || numInputs != cachedOpContextInputCount || numOutputs != cachedOpContextOutputCount) {
            if (cachedOpContext != null) {
                nativeOps.deleteGraphContext(cachedOpContext);
            }
            cachedOpContext = OpaqueContext.create(backendOwner, 1);
            cachedOpContextInputCount = numInputs;
            cachedOpContextOutputCount = numOutputs;
        }
        OpaqueContext opContext = cachedOpContext;
        migrationInputsBound = true;
        {
            // Set inputs on context — when frozen, only update inputs that changed.
            if (isShapesFrozen() && cachedInputOpaques != null
                    && cachedInputOpaques.length == extInputs.length) {
                // Fast path: only re-set inputs where the INDArray identity changed.
                // For same-identity placeholder inputs (modified via putScalar), sync to device.
                // Constants/variables are never modified on host — skip sync entirely.
                
                // Build cached frozen fast-path index lists on first use.
                // Placeholders and derived externals are phase-dynamic and must be
                // re-resolved on every frozen execution. Small integral root externals
                // are phase-stable but still need opContext refresh so value-shaped
                // native chains read current device-visible values.
                if ((placeholderIndices == null || frozenControlInputIndices == null
                        || frozenDerivedExternalInputIndices == null) && inputIsPlaceholder != null) {
                    int count = 0;
                    for (boolean b : inputIsPlaceholder) if (b) count++;
                    placeholderIndices = new int[count];
                    int derivedCount = 0;
                    for (int i = 0; i < extInputs.length; i++) {
                        if (!inputIsPlaceholder[i] && isDerivedExternalInput(extKeys[i])) {
                            derivedCount++;
                        }
                    }
                    frozenDerivedExternalInputIndices = new int[derivedCount];
                    int controlCount = 0;
                    for (int i = 0; i < extInputs.length; i++) {
                        if (!inputIsPlaceholder[i]
                                && !isDerivedExternalInput(extKeys[i])
                                && isSmallIntegralControlArray(extInputs[i])) {
                            controlCount++;
                        }
                    }
                    frozenControlInputIndices = new int[controlCount];
                    int idx = 0;
                    int derivedIdx = 0;
                    int controlIdx = 0;
                    for (int i = 0; i < inputIsPlaceholder.length; i++) {
                        if (inputIsPlaceholder[i]) {
                            placeholderIndices[idx++] = i;
                        } else if (isDerivedExternalInput(extKeys[i])) {
                            frozenDerivedExternalInputIndices[derivedIdx++] = i;
                        } else if (isSmallIntegralControlArray(extInputs[i])) {
                            frozenControlInputIndices[controlIdx++] = i;
                        }
                    }
                    log.info("FROZEN_INPUT_OPT: built placeholderIndices[{}], derivedIndices[{}], controlIndices[{}] (extInputs={})",
                            count, derivedCount, controlCount, extInputs.length);
                    // Validate: check that all non-constant external inputs are in placeholderIndices.
                    // If a PLACEHOLDER variable is missing, it won't get synced on the frozen fast path.
                    int missingCount = 0;
                    for (int i = 0; i < extKeys.length; i++) {
                        if (!inputIsPlaceholder[i]) {
                            SDVariable var = resolveExternalVariable(plan, extKeys[i]);
                            if (var != null && var.getVariableType() == VariableType.PLACEHOLDER) {
                                missingCount++;
                                log.warn("PLACEHOLDER_SYNC_GAP: ext[{}] '{}' is type PLACEHOLDER " +
                                        "but not in placeholderIndices — will be skipped on frozen fast path",
                                        i, extKeys[i]);
                            }
                        }
                    }
                    if (missingCount > 0) {
                        log.warn("PLACEHOLDER_SYNC_GAP: {} placeholder(s) missing from placeholderIndices " +
                                "(total extInputs={}, placeholderIndices={}). These inputs will NOT be " +
                                "synced during frozen execution.", missingCount, extKeys.length, count);
                    }
                }
                
                // Frozen fast path: only iterate placeholder indices (not all 1332 inputs)
                if (placeholderIndices != null) {
                    if (executeDiagnostics) {
                        DspDiagnostics.record(DspDiagnostics.EXECUTE,
                            "Java: FROZEN_FAST_PATH entering placeholder loop, " +
                            placeholderIndices.length + " placeholders");
                    }
                    for (int pi : placeholderIndices) {
                        INDArray arr = extInputs[pi];
                        if (arr != null && isArrayLive(arr)) {
                            OpaqueNDArray opaqueIn = OpaqueNDArray.fromINDArray(arr);
                            nativeOps.setGraphContextInputArray(opContext, pi, opaqueIn);
                            retainContextInputRef(pi, opaqueIn, extInputs.length);
                            cachedInputOpaques[pi] = opaqueIn;
                            cachedInputArrays[pi] = arr;
                        }
                    }
                    for (int di : frozenDerivedExternalInputIndices) {
                        INDArray arr = resolveCanonicalExternalInput(plan, extKeys[di], placeholderArrays);
                        if (!isArrayLive(arr)) {
                            throw new IllegalStateException("Frozen replay phase violation: derived external input '"
                                    + extKeys[di] + "' is not live during frozen execution");
                        }
                        extInputs[di] = arr;
                        OpaqueNDArray opaqueIn = OpaqueNDArray.fromINDArray(arr);
                        nativeOps.setGraphContextInputArray(opContext, di, opaqueIn);
                        retainContextInputRef(di, opaqueIn, extInputs.length);
                        cachedInputOpaques[di] = opaqueIn;
                        cachedInputArrays[di] = arr;
                    }
                    for (int ci : frozenControlInputIndices) {
                        INDArray arr = resolveCanonicalExternalInput(plan, extKeys[ci], placeholderArrays);
                        if (arr == null) {
                            arr = extInputs[ci];
                        }
                        if (arr != null && isArrayLive(arr)) {
                            extInputs[ci] = arr;
                            OpaqueNDArray opaqueIn = OpaqueNDArray.fromINDArray(arr);
                            nativeOps.setGraphContextInputArray(opContext, ci, opaqueIn);
                            retainContextInputRef(ci, opaqueIn, extInputs.length);
                            cachedInputOpaques[ci] = opaqueIn;
                            cachedInputArrays[ci] = arr;
                        }
                    }
                    // Re-set any stale non-placeholder inputs (constants/variables) that
                    // were refreshed in the stale buffer scan above. The placeholder loop
                    // only iterates placeholderIndices, so these would otherwise be skipped,
                    // leaving C++ with stale pointers to freed GPU memory.
                    if (staleNonPlaceholderIndices != null && staleNonPlaceholderCount > 0) {
                        for (int sc = 0; sc < staleNonPlaceholderCount; sc++) {
                            int ci = staleNonPlaceholderIndices[sc];
                            INDArray arr = extInputs[ci];
                            if (arr != null && isArrayLive(arr)) {
                                OpaqueNDArray opaqueIn = OpaqueNDArray.fromINDArray(arr);
                                nativeOps.setGraphContextInputArray(opContext, ci, opaqueIn);
                                retainContextInputRef(ci, opaqueIn, extInputs.length);
                                cachedInputOpaques[ci] = opaqueIn;
                                DspDiagnostics.record(DspDiagnostics.MEMORY,
                                    "Java: FROZEN_FAST_PATH re-set stale constant ext[" + ci + "] '" + extKeys[ci] + "'");
                            }
                        }
                    }

                    // Generic catch-all: any external input whose INDArray identity changed
                    // must be rebound into the native context, even if it was not classified
                    // as a placeholder, derived external, or small integral control input.
                    // This keeps the frozen fast path correct for graphs where mutable
                    // execution inputs are surfaced as non-placeholder externals.
                    int genericRebindCount = 0;
                    for (int i = 0; i < extInputs.length; i++) {
                        INDArray arr = extInputs[i];
                        if (arr == null || arr == cachedInputArrays[i]) {
                            continue;
                        }
                        if (!isArrayLive(arr)) {
                            throw new IllegalStateException(
                                    "FROZEN_FAST_PATH: external input '" + extKeys[i]
                                            + "' changed identity but is not live");
                        }

                        OpaqueNDArray opaqueIn = OpaqueNDArray.fromINDArray(arr);
                        nativeOps.setGraphContextInputArray(opContext, i, opaqueIn);
                        retainContextInputRef(i, opaqueIn, extInputs.length);
                        cachedInputOpaques[i] = opaqueIn;
                        cachedInputArrays[i] = arr;
                        genericRebindCount++;
                    }
                    if (genericRebindCount > 0) {
                        DspDiagnostics.record(DspDiagnostics.EXECUTE,
                                "Java: FROZEN_FAST_PATH rebound " + genericRebindCount
                                        + " identity-changed external inputs");
                    }
                } else {
                    // Fallback: full iteration (should not happen after first frozen call)
                    for (int i = 0; i < extInputs.length; i++) {
                        boolean staleBuffer = false;
                        if (extInputs[i] != null && !extInputs[i].isEmpty()) {
                            DataBuffer db = extInputs[i].data();
                            if (db == null || db.wasClosed()) {
                                staleBuffer = true;
                                SDVariable var = resolveExternalVariable(plan, extKeys[i]);
                                if (var != null && (var.getVariableType() == VariableType.CONSTANT
                                        || var.getVariableType() == VariableType.VARIABLE)) {
                                    extInputs[i] = peekVariableArray(var);
                                }
                            }
                        }
                        if (extInputs[i] != cachedInputArrays[i] || staleBuffer) {
                            // Guard: ensure buffer is live before creating OpaqueNDArray.
                            // Control flow dead branches may have closed buffers.
                            INDArray arrToSet = extInputs[i];
                            if (arrToSet != null && !arrToSet.isEmpty()
                                    && (arrToSet.data() == null || arrToSet.data().wasClosed())) {
                                try {
                                    arrToSet = Nd4j.zeros(arrToSet.dataType(), arrToSet.shape());
                                } catch (Exception e) {
                                    arrToSet = Nd4j.scalar(0.0f);
                                }
                                extInputs[i] = arrToSet;
                            }
                            OpaqueNDArray opaqueIn = OpaqueNDArray.fromINDArray(arrToSet);
                            nativeOps.setGraphContextInputArray(opContext, i, opaqueIn);
                            retainContextInputRef(i, opaqueIn, extInputs.length);
                            cachedInputOpaques[i] = opaqueIn;
                            cachedInputArrays[i] = extInputs[i];
                        }
                    }
                }
            } else {
                // First call or non-frozen: set all inputs and keep strong refs.
                // contextInputRefs prevents GC from collecting OpaqueNDArrays (and thus
                // deleting the C++ NDArray objects they wrap) while the C++ context holds
                // raw NDArray* pointers to them. Without this, closeable arrays (variables,
                // placeholders) whose OpaqueNDArrays are not marked constant can be deleted
                // by the DeallocatorService between steps, causing db=(nil) SIGSEGV.
                // IMPORTANT: Keep old refs alive until ALL new refs are populated.
                // If we replace contextInputRefs before the loop completes, old OpaqueNDArrays
                // become GC-eligible and the DeallocatorService can delete C++ NDArrays while
                // the opContext still holds raw pointers to them → _buffer becomes nullptr.
                OpaqueNDArray[] oldRefs = contextInputRefs;  // prevent GC of old wrappers
                OpaqueNDArray[] newRefs = new OpaqueNDArray[extInputs.length];
                for (int i = 0; i < extInputs.length; i++) {
                    INDArray arr = extInputs[i];
                    // Guard against closed buffers from control flow dead branches.
                    // Switch/Merge ops selectively enable/disable branches; dead-branch
                    // outputs may have their DataBuffers freed by session cleanup. Creating
                    // an OpaqueNDArray from a closed buffer causes PointerWrapper::pointer()
                    // null dereference in native code. Replace with a zero-filled placeholder
                    // of the same shape/dtype — the native plan's control flow routing will
                    // never actually read from the dead branch's slot.
                    //
                    // IMPORTANT: empty arrays (e.g., Const with shape [0]) legitimately have
                    // data() == null (BaseNDArray.createBufferForDescriptor returns null for
                    // non-scalar empty arrays). They are NOT dead branches. OpaqueNDArray.fromINDArray
                    // handles them correctly via the nativeLength==0 path. Skip the dead-branch
                    // guard entirely for empty arrays — only apply it to non-empty arrays whose
                    // data buffer is null or closed (genuinely dead control-flow branches).
                    if (arr != null && !arr.isEmpty() && (arr.data() == null || arr.data().wasClosed())) {
                        // Try to resolve a fresh copy from the variable
                        SDVariable var = resolveExternalVariable(plan, extKeys[i]);
                        if (var != null) {
                            INDArray fresh = peekVariableArray(var);
                            if (fresh != null && !fresh.isEmpty() && fresh.data() != null && !fresh.data().wasClosed()) {
                                arr = fresh;
                            } else if (fresh != null && fresh.isEmpty()) {
                                // Fresh copy is also empty — use it as-is
                                arr = fresh;
                            } else {
                                // Create zeros — guard against null shape/dtype from dead arrays
                                try {
                                    arr = Nd4j.zeros(arr.dataType(), arr.shape());
                                } catch (Exception e) {
                                    arr = Nd4j.scalar(0.0f);
                                }
                            }
                        } else {
                            try {
                                arr = Nd4j.zeros(arr.dataType(), arr.shape());
                            } catch (Exception e) {
                                arr = Nd4j.scalar(0.0f);
                            }
                        }
                        extInputs[i] = arr;
                    }
                    if (arr == null || (!arr.isEmpty() && (arr.data() == null || arr.data().wasClosed()))) {
                        log.error("DEAD_INPUT_AT_SET: ext[{}] '{}' still dead after guard (arr={}, data={})",
                                i, extKeys[i], arr != null ? "id=" + arr.getId() : "null",
                                arr != null ? (arr.data() == null ? "null" : "closed=" + arr.data().wasClosed()) : "N/A");
                        arr = Nd4j.scalar(DataType.FLOAT, 0.0f);
                        extInputs[i] = arr;
                    }
                    OpaqueNDArray opaqueIn = OpaqueNDArray.fromINDArray(arr);
                    nativeOps.setGraphContextInputArray(opContext, i, opaqueIn);
                    newRefs[i] = opaqueIn;
                }
                contextInputRefs = newRefs;  // atomically swap after all refs are set
                // Cache for subsequent frozen calls
                if (isShapesFrozen()) {
                    cachedInputOpaques = new OpaqueNDArray[extInputs.length];
                    cachedInputArrays = new INDArray[extInputs.length];
                    System.arraycopy(extInputs, 0, cachedInputArrays, 0, extInputs.length);
                    inputIsPlaceholder = new boolean[extInputs.length];
                    // Build cached frozen fast-path index lists for subsequent calls.
                    int placeholderCount = 0;
                    int derivedCount = 0;
                    int controlCount = 0;
                    for (int i = 0; i < extInputs.length; i++) {
                        cachedInputOpaques[i] = OpaqueNDArray.fromINDArray(extInputs[i]);
                        // Mark as placeholder if it came from the placeholderArrays map
                        inputIsPlaceholder[i] = placeholderArrays != null
                                && placeholderArrays.containsKey(extKeys[i]);
                        if (inputIsPlaceholder[i]) placeholderCount++;
                        else if (isDerivedExternalInput(extKeys[i])) derivedCount++;
                        else if (isSmallIntegralControlArray(extInputs[i])) controlCount++;
                    }
                    // Build frozen fast-path index arrays
                    placeholderIndices = new int[placeholderCount];
                    frozenDerivedExternalInputIndices = new int[derivedCount];
                    frozenControlInputIndices = new int[controlCount];
                    int idx = 0;
                    int derivedIdx = 0;
                    int controlIdx = 0;
                    for (int i = 0; i < extInputs.length; i++) {
                        if (inputIsPlaceholder[i]) placeholderIndices[idx++] = i;
                        else if (isDerivedExternalInput(extKeys[i])) frozenDerivedExternalInputIndices[derivedIdx++] = i;
                        else if (isSmallIntegralControlArray(extInputs[i])) frozenControlInputIndices[controlIdx++] = i;
                    }
                    log.info("FROZEN_INPUT_OPT: built placeholderIndices[{}], derivedIndices[{}], controlIndices[{}] (extInputs={})",
                            placeholderCount, derivedCount, controlCount, extInputs.length);
                    // Validate: check that all non-constant external inputs are in placeholderIndices.
                    int missingCount = 0;
                    for (int i = 0; i < extInputs.length; i++) {
                        if (!inputIsPlaceholder[i]) {
                            SDVariable var = resolveExternalVariable(plan, extKeys[i]);
                            if (var != null && var.getVariableType() == VariableType.PLACEHOLDER) {
                                missingCount++;
                                log.warn("PLACEHOLDER_SYNC_GAP: ext[{}] '{}' is type PLACEHOLDER " +
                                        "but not in placeholderIndices — will be skipped on frozen fast path",
                                        i, extKeys[i]);
                            }
                        }
                    }
                    if (missingCount > 0) {
                        log.warn("PLACEHOLDER_SYNC_GAP: {} placeholder(s) missing from placeholderIndices " +
                                "(total extInputs={}, placeholderIndices={}). These inputs will NOT be " +
                                "synced during frozen execution.", missingCount, extInputs.length, placeholderCount);
                    }
                }
            }

            // Set placeholder output slots on context — C++ plan will allocate and fill them.
            // Must be done every call (not just first frozen call) because C++ may
            // reorder output slot indices across executions, and skipping this causes
            // multi-output graphs to return wrong outputs after shape freezing.
            // Use a zero scalar rather than Nd4j.empty() because the empty singleton's
            // native shapeInfo layout can produce "not empty but null buffer" in
            // createOpaqueNDArray on first execution. Any valid array works here —
            // C++ replaces the output buffer during execution.
            INDArray[] dummyOutputArrays = new INDArray[numOutputs];
            OpaqueNDArray[] dummyOutputOpaques = new OpaqueNDArray[numOutputs];
            long[] dummyOutputAddrs = new long[numOutputs];
            for (int i = 0; i < numOutputs; i++) {
                INDArray dummy = Nd4j.scalar(DataType.FLOAT, 0.0f);
                OpaqueNDArray opaqueOut = OpaqueNDArray.fromINDArray(dummy);
                dummyOutputArrays[i] = dummy;
                dummyOutputOpaques[i] = opaqueOut;
                dummyOutputAddrs[i] = rawNDArrayAddress(opaqueOut);
                nativeOps.setGraphContextOutputArray(opContext, i, opaqueOut);
            }

            // Get execution stream — resolve it FRESH every execution; never reuse a
            // cached raw CUDA stream pointer. The plan-owned stream (dspGetExecutionStream)
            // is destroyed+recreated across recompiles (platformFreePlanResources deletes
            // it), and the LaunchContext fallback stream is thread-local — a cached pointer
            // to either can dangle. When that stale pointer is later handed to
            // dbFreeBuffersOnStream, cudaFreeAsync fails with CUDA 201 (invalid device
            // context). Re-resolving is a trivial JNI getter relative to a decode step.
            // (Native platformBeginExecution also no longer trusts this pointer for the
            // execution path — it uses its own ownedStream_ / live thread-local stream.)
            Pointer execStream = null;
            try {
                // Prefer plan-owned stream (created after first execution)
                if (nativePlanHandle != null) {
                    execStream = nativeOps.dspGetExecutionStream(nativePlanHandle);
                }
                // Fallback to LaunchContext default before plan has executed
                if (execStream == null) {
                    OpaqueLaunchContext lc = nativeOps.defaultLaunchContext();
                    if (lc != null) {
                        execStream = nativeOps.lcExecutionStream(lc);
                    }
                }
                if (execStream != null) execStream.retainReference();
            } catch (Exception e) {
                // CPU backend
            }

            // Clear native shape caches before each execution — unless shapes are frozen.
            // During autoregressive decoding with dynamic shapes, KV cache dimensions grow
            // by 1 each step, so shapes are stale. When frozen, clearing is unnecessary.
            // Native phases are strictly linear; if a cache-owned native plan is already
            // SHAPES_FROZEN/REPLAYING while the Java wrapper is not, mirror the native
            // lifecycle instead of attempting an illegal rollback to SLOT_BY_SLOT.
            if (!isShapesFrozen() && nativePlanHandle != null && !nativePlanHandle.isNull()) {
                int currentNativePhase = nativeOps.getPlanPhase(nativePlanHandle);
                if (log.isTraceEnabled()) {
                    log.trace("SHAPE_RESET_CHECK: native lifecycle not frozen, C++ phase={}, handle=0x{}", currentNativePhase,
                            Long.toHexString(nativePlanHandle.address()));
                }
                if (currentNativePhase >= 1) {
                    enterJavaFrozenState("native-phase-sync-before-execute", currentNativePhase);
                }
            }
            if (!isShapesFrozen()) {
                nativeOps.clearDynamicShapePlanCaches(nativePlanHandle);
            }

            // Track frozen call count for input re-set logic
            if (isShapesFrozen()) frozenCallCount++;

            // ── Java-side lifecycle validation (frozen execution) ──────────────
            // On first frozen execution: external buffer snapshot.
            // On subsequent frozen executions: validate buffers haven't been
            // closed, replaced, or had their shapes change.
            // Violations are IllegalStateException (hard error, not log).
            if (isShapesFrozen() && frozenCallCount == 1) {
                // Capture snapshot of external input buffers and shapes
                frozenExtBufferSnapshot = new DataBuffer[extInputs.length];
                frozenExtShapeSnapshot = new long[extInputs.length][];
                for (int i = 0; i < extInputs.length; i++) {
                    if (extInputs[i] != null) {
                        frozenExtBufferSnapshot[i] = extInputs[i].data();
                        frozenExtShapeSnapshot[i] = extInputs[i].shape();
                    }
                }
                log.info("LIFECYCLE: captured frozen external input snapshot ({} inputs)", extInputs.length);
            } else if (isShapesFrozen() && frozenCallCount > 1
                       && frozenExtBufferSnapshot != null) {
                // Validate: no buffer closed, no shape change for non-placeholders
                for (int i = 0; i < Math.min(extInputs.length, frozenExtBufferSnapshot.length); i++) {
                    if (frozenExtBufferSnapshot[i] == null) continue;
                    if (extInputs[i] == null) {
                        throw new IllegalStateException(
                                "LIFECYCLE_ERROR: external input " + i + " (" + extKeys[i] +
                                ") was non-null at freeze but is NULL now — buffer freed during frozen execution");
                    }
                    DataBuffer currentDb = extInputs[i].data();
                    if (currentDb != null && currentDb.wasClosed()) {
                        throw new IllegalStateException(
                                "LIFECYCLE_ERROR: external input " + i + " (" + extKeys[i] +
                                ") DataBuffer is CLOSED during frozen execution — " +
                                "use-after-free will occur. Close frozen session before freeing buffers.");
                    }
                    // Shape check for non-placeholders only (placeholders may have same shape
                    // but different data, which is fine)
                    if (inputIsPlaceholder != null && !inputIsPlaceholder[i]
                            && frozenExtShapeSnapshot[i] != null && extInputs[i].shape() != null) {
                        long[] snapShape = frozenExtShapeSnapshot[i];
                        long[] currShape = extInputs[i].shape();
                        if (!Arrays.equals(snapShape, currShape)) {
                            throw new IllegalStateException(
                                    "LIFECYCLE_ERROR: external input " + i + " (" + extKeys[i] +
                                    ") shape changed during frozen execution: " +
                                    Arrays.toString(snapShape) + " → " +
                                    Arrays.toString(currShape) +
                                    ". Unfreeze shapes before changing constant/variable shapes.");
                        }
                    }
                }
            }

            // Final safety check: ensure no closed DataBuffer will reach native code.
            // This catches any remaining paths where a closed buffer slipped through
            // earlier validation. A SIGSEGV in Workspace::allocateBytes or DataBuffer::migrate
            // is far harder to diagnose than a clean Java exception thrown here.
            for (int i = 0; i < extInputs.length; i++) {
                INDArray arr = extInputs[i];
                if (arr != null && !arr.isEmpty()) {
                    DataBuffer db = arr.data();
                    if (db != null && db.wasClosed()) {
                        throw new IllegalStateException(
                            "LIFECYCLE_ERROR: external input " + i + " ('" + extKeys[i] +
                            "') has a CLOSED DataBuffer immediately before native execution — " +
                            "use-after-free would occur in native code. " +
                            "This indicates a validation gap upstream.");
                    }
                }
            }

            // Execute the plan in C++ + readback outputs atomically.
            // The native plan shares output slots across all executions. If another
            // thread calls execute() before this thread finishes readback (copyBuffer),
            // it overwrites the output slots — causing stale/wrong results. The lock
            // spans execute + readback to prevent this race.
            nativeExecLock.lock();
            try {
            if (log.isTraceEnabled()) {
                log.trace("DSP_EXEC_PRE: handle={} executionCount={} numInputs={} numOutputs={} frozen={}",
                        nativePlanHandle != null ? "0x" + Long.toHexString(nativePlanHandle.address()) : "null",
                        lifecycleExecutionCount(), numInputs, numOutputs, isShapesFrozen());
            }
            // Random ops inside the plan must draw from (and advance) the same native
            // generator as eager execution, so a seed set via Nd4j.getRandom().setSeed(..)
            // reproduces the eager stream under DSP and CUDA graph replay. The plan binds the
            // framework generator itself, as DefaultOpExecutioner.bindRandomGenerator does for a
            // single op: its stream moves into the plan and back out on device (no host read-back
            // after a replay). The native side is O(1) when the binding is unchanged; null state
            // (pure-Java Random) is skipped, and a plan with random slots then fails loudly.
            Pointer rngState = Nd4j.getRandom().getStatePointer();
            if (rngState != null && !rngState.isNull()) {
                nativeOps.setPlanRandomGenerator(nativePlanHandle, new OpaqueRandomGenerator(rngState));
            }
            // Both normal and steady execution, including retained/redispatched
            // plans, bind current invocation values before entering native DSP.
            refreshRuntimeIArgs(nativeOps, plan, nativePlanHandle, opContext);
            long[] outputAxis1SliceIArgs = encodeOutputAxis1SliceIArgs(plan);
            if (outputAxis1SliceIArgs != null) {
                nativeOps.setGraphContextIArguments(opContext, outputAxis1SliceIArgs, outputAxis1SliceIArgs.length);
            }
            long execStart = System.nanoTime();
            int status;
            try {
                status = steadyState
                        ? nativeOps.executeSteadyStatePlan(nativePlanHandle, opContext, execStream)
                        : nativeOps.executeDynamicShapePlan(nativePlanHandle, opContext, execStream);
            } finally {
                if (outputAxis1SliceIArgs != null) {
                    nativeOps.setGraphContextIArguments(opContext, EMPTY_LONG_IARGS, 0);
                }
            }
            long execMs = (System.nanoTime() - execStart) / 1_000_000;
            if (log.isTraceEnabled()) {
                log.trace("DSP_EXEC_POST: status={} execMs={} executionCount={}", status, execMs,
                        lifecycleExecutionCount());
            }

            if (status != 0) {
                String errMsg = nativeOps.lastErrorMessage();
                nativeOps.clearLastError();
                String planSlotContext = describePlanOutputSlot(plan, errMsg);
                // A rejected device index or kernel failure is an execution
                // failure, not evidence that another backend/SBS was used.
                // Actual fallback paths record their own FALLBACK events.
                DspDiagnostics.recordTimed(DspDiagnostics.EXECUTE, -1, -1, "executeNative",
                        execMs * 1000, "Java: native execution FAILED status=" + status +
                        " msg=" + errMsg + planSlotContext + " executionCount=" + lifecycleExecutionCount());
                if (DspDiagnostics.isEnabled(DspDiagnostics.LIFECYCLE)) {
                    try {
                        String lifecycleReport = DspDiagnostics.getPlanReport();
                        if (lifecycleReport != null && !lifecycleReport.isBlank()) {
                            log.error("DSP lifecycle diagnostics captured at native failure:\n{}", lifecycleReport);
                        }
                        String lifecycleJson = DspDiagnostics.getJsonReport();
                        if (lifecycleJson != null && !lifecycleJson.isBlank()) {
                            Deque<String> transitions = new ArrayDeque<>();
                            for (String line : lifecycleJson.split("\\R")) {
                                String upper = line.toUpperCase(Locale.ROOT);
                                if (upper.contains("RESET_FOR_WARMUP")
                                        || upper.contains("SEGMENT_EXEC_RESET")
                                        || upper.contains("INVALIDAT")
                                        || upper.contains("EVICT")
                                        || upper.contains("REACTIVATE")
                                        || upper.contains("REBIND")
                                        || upper.contains("PROTECTED_EXT")
                                        || upper.contains("POINTERS_UNSTABLE")
                                        || upper.contains("NEW_BORROWER")
                                        || upper.contains("UNSEAL")
                                        || upper.contains("OOM")) {
                                    // A large plan can emit one UNSEAL event per slot. Keep enough
                                    // history to retain the single causal rebind event that precedes
                                    // those transitions instead of logging only the resulting churn.
                                    if (transitions.size() == 1000) {
                                        transitions.removeFirst();
                                    }
                                    transitions.addLast(line);
                                }
                            }
                            if (!transitions.isEmpty()) {
                                log.error("DSP lifecycle transitions preceding native failure:\n{}",
                                        String.join(System.lineSeparator(), transitions));
                            }
                        }
                    } catch (Throwable diagnosticsError) {
                        log.warn("Unable to capture DSP lifecycle diagnostics after native failure: {}",
                                diagnosticsError.getMessage());
                    }
                }
                if (status == OpStatus.OUT_OF_MEMORY_CODE) {
                    // A device cannot hold what the plan places on it (native checked before allocating):
                    // a capacity condition of the caller's configuration, reported as native states it.
                    throw new DeviceOutOfMemoryException((errMsg != null ? errMsg : "out of device memory")
                            + planSlotContext);
                }
                throw new RuntimeException("Native plan execution failed with status " + status
                        + " (" + OpStatus.nameOf(status) + "): " + (errMsg != null ? errMsg : "unknown error")
                        + planSlotContext);
            }

            // Refresh the immutable native lifecycle snapshot after each execution.
            // The C++ plan advances SLOT_BY_SLOT → SHAPES_FROZEN → REPLAYING autonomously via
            // auto-seal (fires inside execute() on the first slot-by-slot pass). Java must mirror
            // this state so redispatchForCurrentShapes() takes the frozen multi-plan switch path
            // (line 1645) instead of the standard swap path (line 1683).
            //
            // Without this sync: plan swaps always take the else-branch which resets frozenCallCount=0
            // and clears cachedInputArrays. More critically, on the next plan's FIRST execution
            // (planLifecycle_.isSlotBySlot()=true), platformClearCastCache() is called, destroying
            // the persistent HALF-weight FP32 cast entries that compositeReplay baked at capture time.
            // When the original plan resumes compositeReplay, it finds an empty or stale cast cache,
            // reuses a wrong entry (sourceChanged=false check skips assign), and cuBLAS reads
            // partially-written garbage → NaN at index 2 of lm_logits output.
            //
            // With this sync: plan swaps use the frozen multi-plan switch path which:
            //   (a) calls setPlanShapesFrozen(newHandle, true) so the new plan starts SHAPES_FROZEN,
            //       skipping slot-by-slot warmup and therefore skipping platformClearCastCache()
            //   (b) keeps both plan handles pinned, preserving cast cache across swaps
            //   (c) does NOT reset frozenCallCount, preserving the frozen execution fast path
            //
            // CUDA graphs and TAD device pointers: when frozen or replaying, CUDA graphs may have
            // TAD device pointers baked in as kernel args. Count the plan's cache so
            // InferenceSession suppresses clearTADCache() until the cache is destroyed.
            DspLifecycleSnapshot lifecycleSnapshot = getLifecycleSnapshot();
            if (lifecycleSnapshot.isValid() && lifecycleSnapshot.isShapesFrozenOrReplaying()) {
                    int nativePhaseCode = lifecycleSnapshot.getPlanPhase().getNativeCode();
                    if (recordCacheHoldsFrozenPlan()) {
                        log.info("DSP_TAD_GUARD: plan reached native phase {} — its cache counted, frozen plan caches {}",
                                nativePhaseCode, NativePlanCacheOwner.frozenCacheCount());
                    }
                    // Retain only the cross-handle policy bit; phase state itself remains native.
                    hadFrozenPlan = true;
            }

            if (executeDiagnostics) {
                DspDiagnostics.recordTimed(DspDiagnostics.EXECUTE, -1, -1, "executeNative",
                        execMs * 1000, "Java: native execution OK " + execMs + "ms" +
                        " frozen=" + lifecycleSnapshot.isShapesFrozenOrReplaying() +
                        " executionCount=" + lifecycleSnapshot.getExecutionCount());
            }

            // ── Always-on: validate output arrays immediately after native returns ──
            // C++ execution succeeded (status=0) but output arrays may still be
            // invalid (null OpaqueDataBuffer, closed buffer, wrong device). Catch
            // these NOW rather than when getFloat()/toFloatVector() crashes later.
            for (int i = 0; i < numOutputs; i++) {
                OpaqueNDArray opaqueOut = getOwnedOutput(opContext, i);
                long rawOutAddr = rawNDArrayAddress(opaqueOut);
                if (opaqueOut == null || opaqueOut.isNull() || rawOutAddr == 0L) {
                    if (plan.hasControlFlowOps()) {
                        continue;
                    }
                    throw new IllegalStateException(
                        "ARRAY_INVALID: C++ returned null OpaqueNDArray for output " + i +
                        " after successful DSP execution (executionCount=" + lifecycleSnapshot.getExecutionCount() +
                        ", frozen=" + lifecycleSnapshot.isShapesFrozenOrReplaying() + "). " +
                        "This indicates the output slot was never populated by any op.");
                }
                if (dummyOutputAddrs[i] != 0L && rawOutAddr == dummyOutputAddrs[i]) {
                    // C++ left the pre-bound dummy untouched (e.g., dead Switch/If branch or
                    // direct constant/variable/placeholder request handled in extraction below).
                    continue;
                }
                // Check the underlying buffers are accessible
                Pointer specialBuf = nativeOps.getOpaqueNDArraySpecialBufferNoSync(opaqueOut);
                long length = OpaqueNDArray.getOpaqueNDArrayLength(opaqueOut);
                if (length > 0 && (specialBuf == null || specialBuf.isNull())) {
                    Pointer primaryBuf = nativeOps.getOpaqueNDArrayPrimaryBufferNoSync(opaqueOut);
                    if (primaryBuf == null || primaryBuf.isNull()) {
                        throw new IllegalStateException(
                            "ARRAY_INVALID: output " + i + " has length=" + length +
                            " but both GPU and host buffers are null after DSP execution " +
                            "(executionCount=" + lifecycleSnapshot.getExecutionCount() +
                            ", frozen=" + lifecycleSnapshot.isShapesFrozenOrReplaying() + "). " +
                            "The DataBuffer was likely closed/freed during execution.");
                    }
                }
            }

            // Extract output arrays from context.
            // C++ wrote NDArray* pointers back into the context's output slots.
            long copyStart = System.nanoTime();
            List<String> requestedOutputs;
            if (cachedRequestedOutputNames != null) {
                requestedOutputs = cachedRequestedOutputNames;
            } else {
                requestedOutputs = new ArrayList<>(plan.getRequestedOutputs());
                if (isShapesFrozen()) {
                    cachedRequestedOutputNames = requestedOutputs;
                }
            }

            // Frozen fast path: reuse pre-allocated destination arrays (skip allocation,
            // copy all requested outputs — KV cache append is now an ordinary in-graph op
            // whose writes land directly in Java-owned static buffers, so nothing gets skipped).
            //
            // IMPORTANT: Only use the zeroCopyOutputCache when directOutputMode=true.
            // SameDiff.output() (directOutputMode=false) hands the caller arrays it owns and
            // may hold across calls; writing the next step into them would change results the
            // caller already has. Non-direct calls therefore always get fresh arrays, and the
            // cache is only built/used for direct calls, whose results are valid until the
            // next call and whose KV close invalidates the cache.
            //
            // Guard: if any cached output array has been externally closed (e.g., KV outputs
            // closed by the GenerationPipeline after scatter), the cache is stale. Drop it so
            // we fall through to the allocation path below and rebuild a fresh cache.
            boolean hasOutputAxis1Slices = outputAxis1SliceIndices != null && !outputAxis1SliceIndices.isEmpty();
            if (!hasOutputAxis1Slices && !plan.hasControlFlowOps() && directOutputMode && isShapesFrozen() && zeroCopyOutputCache != null) {
                List<INDArray> cachedArrays = new ArrayList<>(zeroCopyOutputCache.values());
                if (zeroCopyOutputStaging != null) cachedArrays.addAll(zeroCopyOutputStaging.values());
                for (INDArray arr : cachedArrays) {
                    if (arr == null || arr.wasClosed() || arr.data() == null || arr.data().wasClosed()) {
                        log.info("Native executor: zeroCopyOutputCache stale (closed array detected) — rebuilding");
                        closeZeroCopyOutputCache();
                        break;
                    }
                }
            }
            if (!hasOutputAxis1Slices && !plan.hasControlFlowOps() && directOutputMode && isShapesFrozen() && zeroCopyOutputCache != null) {
                int copiedOutputs = 0;
                boolean cacheDtypeMismatch = false;
                for (int i = 0; i < numOutputs; i++) {
                    String outputName = requestedOutputs.get(i);

                    OpaqueNDArray opaqueOut = getOwnedOutput(opContext, i);
                    if (opaqueOut == null || opaqueOut.isNull()) continue;

                    INDArray cached = zeroCopyOutputCache.get(outputName);
                    if (cached == null) continue;
                    // A non-dense native output publishes through its native-layout staging
                    // array; the cached array is that array's dense copy.
                    INDArray staging = zeroCopyOutputStaging != null ? zeroCopyOutputStaging.get(outputName) : null;
                    INDArray layout = staging != null ? staging : cached;

                    long length = OpaqueNDArray.getOpaqueNDArrayLength(opaqueOut);

                    // CRITICAL: Use the dtype reported by C++ for the actual output array, NOT
                    // the cached array's dtype.  When Triton compilation fails and the native
                    // CUDA fallback runs, the C++ output dtype may change relative to the dtype
                    // that was cached on the first execution (e.g. DOUBLE from warmup →  FLOAT
                    // after model-variable normalization).  Using the cached DOUBLE dtype to wrap
                    // a FLOAT device buffer causes dbCreateExternalDataBuffer to interpret the
                    // buffer as having 8-byte elements when it only has 4-byte elements, reading
                    // twice as many bytes as exist — the upper half is uninitialized GPU memory,
                    // which reads back as NaN when the DOUBLE-typed destination array is synced.
                    long[] nativeShapeInfo = OpaqueNDArray.getOpaqueNDArrayShapeInfo(opaqueOut);
                    DataType nativeDtype = ArrayOptionsHelper.dataType(nativeShapeInfo);

                    // Empty arrays have no data to copy. A runtime-sized output (e.g. the
                    // selected indices of non_max_suppression) can be empty on one step and
                    // non-empty on the next, so the cached array is only reusable while the
                    // native output has the same empty descriptor.
                    boolean nativeEmpty = Shape.isEmpty(nativeShapeInfo) || length == 0;
                    if (cached.isEmpty() && nativeEmpty && nativeDtype == cached.dataType()
                            && Arrays.equals(Shape.shape(nativeShapeInfo), cached.shape())) {
                        copiedOutputs++;
                        continue;
                    }

                    if (cached.isEmpty() || nativeEmpty
                            || nativeDtype != cached.dataType() || length != cached.length()
                            || !Arrays.equals(Shape.shape(nativeShapeInfo), cached.shape())
                            || !Arrays.equals(Shape.stride(nativeShapeInfo), layout.stride())) {
                        // C++ output descriptor changed since cache was built (e.g. Triton fallback
                        // path changed dtype from DOUBLE warmup to FLOAT native execution).
                        // The cache is no longer valid — drop it and rebuild below.
                        log.info("Native executor: zeroCopyOutputCache descriptor mismatch for '{}' " +
                                 "(cached={} {}, native={} {}) — invalidating cache and rebuilding",
                                 outputName, cached.dataType(), Arrays.toString(layout.stride()),
                                 nativeDtype, Arrays.toString(Shape.stride(nativeShapeInfo)));
                        cacheDtypeMismatch = true;
                        break;
                    }

                    OpaqueDataBuffer dstOdb = layout.data().opaqueBuffer();
                    if (dstOdb == null || dstOdb.isNull()) {
                        throw new IllegalStateException("Missing publication storage for '" + outputName + "'");
                    }
                    // Readback trace (-Dnd4j.dsp.readbackTrace=true): source vs
                    // destination device addresses for the frozen zero-copy refresh.
                    // Ground-truth instrument for the close-weight readback mis-map
                    // (batch-only wrong 'afterClose' values with correct native slots):
                    // correlates with native DB_DELETE_BUFFERS / pool-reuse traces to
                    // show whether src or dst was freed-and-repurposed.
                    if (READBACK_TRACE) {
                        // NoSync: never migrate an address already baked into the replay graph.
                        Pointer nativeSpecial = nativeOps.getOpaqueNDArraySpecialBufferNoSync(opaqueOut);
                        Pointer dstSpecial = nativeOps.dbSpecialBuffer(dstOdb);
                        Pointer dstPrimary = nativeOps.dbPrimaryBuffer(dstOdb);
                        log.info("READBACK_TRACE out='{}' i={} len={} srcSpecial=0x{} "
                                + "dstSpecial=0x{} dstPrimary=0x{} dstArrId={} dstClosed={}",
                                outputName, i, length,
                                Long.toHexString(nativeSpecial != null ? nativeSpecial.address() : 0L),
                                Long.toHexString(dstSpecial != null ? dstSpecial.address() : 0L),
                                Long.toHexString(dstPrimary != null ? dstPrimary.address() : 0L),
                                System.identityHashCode(cached),
                                cached.wasClosed());
                    }
                    beginOutputReadback(cached);
                    // Copy from the output's own DataBuffer so its pending events order
                    // the read and record its retirement; no sync or migration.
                    nativeOps.clearLastError();
                    int copyStatus = nativeOps.copyBufferFromNDArray(dstOdb, length, opaqueOut, 0, layout.offset());
                    if (copyStatus != 0) {
                        throw new IllegalStateException("Native output publication failed for '"
                                + outputName + "': " + nativeOps.lastErrorMessage());
                    }
                    if (staging != null) {
                        cached.assign(staging);
                    }
                    copiedOutputs++;
                }

                if (cacheDtypeMismatch) {
                    closeZeroCopyOutputCache();
                    // Fall through to the fresh-allocation path below which rebuilds
                    // zeroCopyOutputCache with the correct dtype.
                } else {

                // Update outputSlots from zeroCopyOutputCache for introspection access
                if (outputSlots != null) {
                    Map<String, Integer> outputNameToSlot = plan.getOutputNameToSlotIndex();
                    for (Map.Entry<String, INDArray> entry : zeroCopyOutputCache.entrySet()) {
                        Integer slotIdx = outputNameToSlot.get(entry.getKey());
                        if (slotIdx == null || slotIdx < 0) {
                            slotIdx = findOutputSlotIndex(plan, entry.getKey());
                        }
                        if (slotIdx != null && slotIdx >= 0 && slotIdx < outputSlots.length) {
                            outputSlots[slotIdx] = entry.getValue();
                        }
                    }
                }

                // Sync execution stream to ensure async D2D copies are complete before
                // returning cached arrays. Same rationale as the non-frozen path below.
                if (outputReadbackThread == null) Nd4j.getExecutioner().commit();
                else completeOutputReadbacks();

                long copyMs = (System.nanoTime() - copyStart) / 1_000_000;
                if (execMs > 100) {
                    log.info("Native executor: exec={}ms copy={}ms (frozen, {}/{} outputs copied)",
                            execMs, copyMs, copiedOutputs, numOutputs);
                }
                return zeroCopyOutputCache;
                }  // end else (no dtype mismatch)
            }

            Map<String, INDArray> results = new LinkedHashMap<>();
            // Native-layout destinations of the non-dense outputs, kept if this call builds the cache.
            Map<String, INDArray> resultStaging = new LinkedHashMap<>();
            boolean anyOutputSliced = false;
            boolean dumpNativeOutputs = Boolean.getBoolean(ND4JSystemProperties.DSP_NATIVE_DUMP_OUTPUTS);
            for (int i = 0; i < numOutputs; i++) {
                String outputName = requestedOutputs.get(i);

                // When a constant or variable is directly requested as an output (not an op
                // output), it has no slot index in the native plan. The native plan writes -1
                // for its slot, so the C++ side sets requestedOutputs[i] = nullptr and the
                // opContext output is the initial dummy. Detect this by checking if the output
                // variable is a CONSTANT or VARIABLE in the SameDiff graph (not an op output) —
                // but only when it genuinely has no native slot: the dummy output of an inlined
                // ExternalErrorsFunction (and a raw invoke pass-through output) IS declared
                // CONSTANT/VARIABLE in sd yet compiles to a real `identity` slot (see
                // DynamicShapePlanCompiler), so it must go through the native slot lookup below
                // like any other op output instead of returning the type's static array.
                boolean outputHasNativeSlot = plan.getOutputNameToSlotIndex().get(outputName) != null;
                SDVariable sdVar = outputHasNativeSlot ? null : sd.getVariable(outputName);
                if (sdVar != null && (sdVar.getVariableType() == VariableType.CONSTANT
                        || sdVar.getVariableType() == VariableType.VARIABLE)) {
                    INDArray sdArr = sd.getArrForVarName(outputName);
                    if (sdArr != null) {
                        results.put(outputName, sdArr.dup());
                        continue;
                    }
                }

                // Placeholders also have no slot in the native plan (slot -1).
                // Return the caller-supplied placeholder array directly.
                if (sdVar != null && sdVar.getVariableType() == VariableType.PLACEHOLDER
                        && placeholderArrays != null) {
                    INDArray phArr = placeholderArrays.get(outputName);
                    if (phArr != null) {
                        results.put(outputName, phArr.dup());
                        continue;
                    }
                }

                OpaqueNDArray opaqueOut = getOwnedOutput(opContext, i);
                long rawOutAddr = rawNDArrayAddress(opaqueOut);
                boolean isUntouchedDummy = rawOutAddr != 0L
                        && dummyOutputAddrs[i] != 0L && rawOutAddr == dummyOutputAddrs[i];
                if (opaqueOut == null || opaqueOut.isNull() || rawOutAddr == 0L || isUntouchedDummy) {
                    if (plan.hasControlFlowOps()) {
                        // Legitimately dead/untaken control-flow branch output (e.g., Switch dead
                        // arm on If/whileLoop where native execution sets outputPtrs[i] = nullptr
                        // and leaves the pre-bound scalar dummy untouched): omit from the results
                        // map, matching InferenceSession's standard path.
                        continue;
                    }
                    throw new RuntimeException("Native executor: null/unpopulated output at index " + i + " for '" + outputName + "'");
                }

                // Read shape info from the C++ output NDArray
                long[] shapeInfo = OpaqueNDArray.getOpaqueNDArrayShapeInfo(opaqueOut);
                long[] shape = Shape.shape(shapeInfo);
                long[] strides = Shape.stride(shapeInfo);
                DataType dtype = ArrayOptionsHelper.dataType(shapeInfo);
                long length = OpaqueNDArray.getOpaqueNDArrayLength(opaqueOut);
                char ordering = Shape.order(shapeInfo);
                if (DspDiagnostics.isEnabled(DspDiagnostics.SHAPE)) {
                    DspDiagnostics.record(DspDiagnostics.SHAPE,
                            "Java: native output '" + outputName + "' shape=" + Arrays.toString(shape)
                                    + " strides=" + Arrays.toString(strides) + " order=" + ordering);
                }

                // Empty-tensor short-circuit: when the C++ output is empty (ARRAY_EMPTY bit set
                // in shapeInfo, or zero-element shape), create a Java empty array with the
                // ARRAY_EMPTY flag preserved. Nd4j.createUninitialized() always creates DENSE
                // arrays, which would lose the ARRAY_EMPTY flag and cause equalShapes() to
                // return false when comparing against TF reference arrays that DO have ARRAY_EMPTY.
                boolean isEmptyOutput = Shape.isEmpty(shapeInfo) || length == 0;
                INDArray result;
                if (isEmptyOutput) {
                    result = Nd4j.emptyWithShape(shape, dtype);
                    results.put(outputName, result);
                    continue;
                }

                Integer requestedSliceRow = (hasOutputAxis1Slices && !dumpNativeOutputs)
                        ? outputAxis1SliceIndices.get(outputName) : null;
                boolean canSliceAxis1 = requestedSliceRow != null
                        && shape.length == 3 && shape[0] == 1 && shape[1] > 1 && shape[2] > 0
                        && ordering == 'c'
                        && strides[2] == 1 && strides[1] == shape[2] && strides[0] == shape[1] * shape[2];
                if (canSliceAxis1) {
                    long sliceRow = Math.max(0L, Math.min(requestedSliceRow.longValue(), shape[1] - 1L));
                    long sliceCols = shape[2];
                    long fromElemOffset = sliceRow * sliceCols;
                    result = Nd4j.createUninitialized(dtype, new long[]{1, 1, sliceCols}, 'c');
                    retiredMigrationArrays.add(result);
                    OpaqueDataBuffer dstOdb = result.data().opaqueBuffer();
                    if (dstOdb == null || dstOdb.isNull()) {
                        throw new IllegalStateException("Missing publication storage for '" + outputName + "'");
                    }
                    beginOutputReadback(result);
                    nativeOps.clearLastError();
                    int copyStatus = nativeOps.copyBufferFromNDArray(
                            dstOdb, sliceCols, opaqueOut, fromElemOffset, result.offset());
                    if (copyStatus != 0) {
                        throw new IllegalStateException("Native output publication failed for '"
                                + outputName + "': " + nativeOps.lastErrorMessage());
                    }
                    anyOutputSliced = true;
                    results.put(outputName, result);
                    continue;
                }

                // Create a Java-owned INDArray with the EXACT strides from the C++ output.
                // The raw buffer copy below is a flat memcpy — the destination must have
                // matching strides so elements are interpreted correctly. If the C++ output
                // has non-contiguous strides (e.g., from a view-based permute op whose shape
                // function inherited the input's strides), using contiguous strides here
                // would mis-interpret the buffer layout and produce wrong results.
                // copyBufferFromNDArray moves a non-dense view's whole reachable storage
                // span (a stepped strided_slice of [4,32] by 2 spans 127 elements for 64
                // values), so the destination holds that span, not lengthOf() elements.
                long storageSpan = 1;
                for (int d = 0; d < shape.length; d++) {
                    storageSpan += (shape[d] - 1) * Math.abs(strides[d]);
                }
                result = storageSpan > length
                        ? Nd4j.create(Nd4j.createBuffer(dtype, storageSpan, false), shape, strides, 0, ordering)
                        : Nd4j.createUninitialized(dtype, shape, strides, ordering);
                // Retain failed-call destinations through completion. Successful
                // results transfer to their caller in executeNative.
                retiredMigrationArrays.add(result);

                OpaqueDataBuffer dstOdb = result.data().opaqueBuffer();
                if (dstOdb == null || dstOdb.isNull()) {
                    throw new IllegalStateException("Missing publication storage for '" + outputName + "'");
                }
                if (READBACK_TRACE) {
                    // NoSync: never migrate an address already baked into the replay graph.
                    Pointer nativeSpecial = nativeOps.getOpaqueNDArraySpecialBufferNoSync(opaqueOut);
                    Pointer nativePrimary = nativeOps.getOpaqueNDArrayPrimaryBufferNoSync(opaqueOut);
                    Pointer dstSpecial = nativeOps.dbSpecialBuffer(dstOdb);
                    Pointer dstPrimary = nativeOps.dbPrimaryBuffer(dstOdb);
                    log.info("READBACK_TRACE FRESH out='{}' i={} len={} opaque=0x{} srcSpecial=0x{} "
                                    + "srcPrimary=0x{} dstSpecial=0x{} dstPrimary=0x{} dstArrId={}",
                            outputName, i, length, Long.toHexString(opaqueOut.address()),
                            Long.toHexString(nativeSpecial != null ? nativeSpecial.address() : 0L),
                            Long.toHexString(nativePrimary != null ? nativePrimary.address() : 0L),
                            Long.toHexString(dstSpecial != null ? dstSpecial.address() : 0L),
                            Long.toHexString(dstPrimary != null ? dstPrimary.address() : 0L),
                            System.identityHashCode(result));
                }
                beginOutputReadback(result);
                // Copy from the output's own DataBuffer so its pending events order
                // the read and record its retirement; no sync or migration.
                nativeOps.clearLastError();
                int copyStatus = nativeOps.copyBufferFromNDArray(dstOdb, length, opaqueOut, 0, result.offset());
                if (copyStatus != 0) {
                    throw new IllegalStateException("Native output publication failed for '"
                            + outputName + "': " + nativeOps.lastErrorMessage());
                }

                // If the C++ output had non-contiguous strides (from view ops like permute),
                // dup to contiguous layout so downstream Java code doesn't need to handle
                // non-contiguous arrays. This is a safety net — ideally C++ shape functions
                // should return contiguous strides for output arrays.
                if (shape.length > 1) {
                    boolean isContiguous = true;
                    if (ordering == 'c') {
                        long expected = 1;
                        for (int d = shape.length - 1; d >= 0; d--) {
                            if (strides[d] != expected) { isContiguous = false; break; }
                            expected *= shape[d];
                        }
                    } else {
                        long expected = 1;
                        for (int d = 0; d < shape.length; d++) {
                            if (strides[d] != expected) { isContiguous = false; break; }
                            expected *= shape[d];
                        }
                    }
                    if (!isContiguous) {
                        INDArray contiguous = result.dup(ordering);
                        retiredMigrationArrays.add(contiguous);
                        resultStaging.put(outputName, result);
                        result = contiguous;
                    }
                }

                if (DspDiagnostics.isEnabled(DspDiagnostics.SHAPE)) {
                    DspDiagnostics.record(DspDiagnostics.SHAPE,
                            "Java: readback output '" + outputName + "' strides="
                                    + Arrays.toString(result.stride()) + " order=" + result.ordering());
                }

                if (Nd4j.getEnvironment().isDebugAndVerbose() && result.rank() >= 2 && result.length() > 0) {
                    log.info("DSP_COPY_VERIFY[{}] shape={} dtype={} len={} asyncCopy=true",
                            outputName, Arrays.toString(result.shape()),
                            result.dataType(), result.length());
                }
                results.put(outputName, result);
            }

            // Sync the execution stream to ensure all async D2D copies (copyBuffer above)
            // are complete before returning results to the caller. Without this, the caller
            // receives INDArrays whose device buffers may still have in-flight D2D memcpy
            // operations, causing zero/stale data on host read (syncToPrimary uses stream 0
            // which has no ordering guarantee with the LC default stream's async copies).
            if (outputReadbackThread == null) Nd4j.getExecutioner().commit();
            else completeOutputReadbacks();

            // Populate the outputSlots array with the results at their corresponding slot indices.
            // The outputSlots field is allocated at plan initialization but was never populated
            // with actual arrays during execution. Tests and introspection APIs access this field
            // via reflection to inspect the live output arrays after execution.
            if (outputSlots != null) {
                Map<String, Integer> outputNameToSlot = plan.getOutputNameToSlotIndex();
                for (Map.Entry<String, INDArray> entry : results.entrySet()) {
                    Integer slotIdx = outputNameToSlot.get(entry.getKey());
                    if (slotIdx == null || slotIdx < 0) {
                        slotIdx = findOutputSlotIndex(plan, entry.getKey());
                    }
                    if (slotIdx != null && slotIdx >= 0 && slotIdx < outputSlots.length) {
                        outputSlots[slotIdx] = entry.getValue();
                    }
                }
            }

            // Cache allocated arrays for reuse on subsequent frozen direct-mode executions.
            // Only cache when directOutputMode=true: SameDiff.output() results belong to the
            // caller, so a later call must never write into them.
            if (!anyOutputSliced && !plan.hasControlFlowOps() && directOutputMode && isShapesFrozen() && zeroCopyOutputCache == null && !results.isEmpty()) {
                zeroCopyOutputCache = new LinkedHashMap<>(results);
                // Mark cached outputs as non-closeable — they are reused across steps
                for (INDArray arr : zeroCopyOutputCache.values()) {
                    arr.setCloseable(false);
                }
                // The cache owns each non-dense output's native-layout destination, which
                // the frozen path copies into on every step; it is no longer this call's to retire.
                if (!resultStaging.isEmpty()) {
                    Set<INDArray> kept = Collections.newSetFromMap(new IdentityHashMap<>());
                    kept.addAll(resultStaging.values());
                    retiredMigrationArrays.removeIf(kept::contains);
                    for (INDArray arr : resultStaging.values()) {
                        arr.setCloseable(false);
                    }
                    zeroCopyOutputStaging = resultStaging;
                }
                if (READBACK_TRACE) {
                    for (Map.Entry<String, INDArray> e : zeroCopyOutputCache.entrySet()) {
                        OpaqueDataBuffer odb = e.getValue().data().opaqueBuffer();
                        Pointer sp = odb != null ? nativeOps.dbSpecialBuffer(odb) : null;
                        Pointer pp = odb != null ? nativeOps.dbPrimaryBuffer(odb) : null;
                        log.info("READBACK_TRACE CACHE_BUILD out='{}' dstSpecial=0x{} dstPrimary=0x{} dstArrId={}",
                                e.getKey(),
                                Long.toHexString(sp != null ? sp.address() : 0L),
                                Long.toHexString(pp != null ? pp.address() : 0L),
                                System.identityHashCode(e.getValue()));
                    }
                }
                log.info("Native executor: cached {} output arrays for frozen reuse (skip allocation)", results.size());
            }

            long copyMs = (System.nanoTime() - copyStart) / 1_000_000;
            if (copyMs > 5 || execMs > 100) {
                log.info("Native executor: exec={}ms copy={}ms ({} outputs)", execMs, copyMs, numOutputs);
            }

            // Configure max-allocation for KV cache output slots after the first execution.
            // This pre-allocates oversized DataBuffers at max capacity so that subsequent
            // steps can reuse the same buffer with a new shape wrapper. The C++ plan
            // creates NDArrays with the actual output shape (not the max shape) — only the
            // underlying buffer is oversized. This keeps buffer addresses stable for CUDA
            // graph replay while giving op kernels the correct shape info.
            if (!maxAllocationConfigured && maxKvCacheLength > 0) {
                maxAllocationConfigured = configureMaxAllocationForKvCache(results, plan);
            }

            // Diagnostic: dump first few values of each output to compare with Java executor
            if (Boolean.getBoolean(ND4JSystemProperties.DSP_NATIVE_DUMP_OUTPUTS)) {
                for (Map.Entry<String, INDArray> entry : results.entrySet()) {
                    String name = entry.getKey();
                    INDArray arr = entry.getValue();
                    if (arr != null && arr.length() > 0) {
                        StringBuilder sb = new StringBuilder();
                        sb.append("NATIVE_OUT ").append(name).append(" shape=").append(Arrays.toString(arr.shape()));
                        sb.append(" first5=[");
                        long limit = Math.min(5, arr.length());
                        for (long j = 0; j < limit; j++) {
                            if (j > 0) sb.append(", ");
                            sb.append(String.format("%.6f", arr.getFloat(j)));
                        }
                        sb.append("]");
                        log.info(sb.toString());
                    }
                }
            }

            return results;
        } finally {
            nativeExecLock.unlock();
            // The graph's plan cache is freed once the graph is collected; the graph must stay
            // reachable until the native execution and the readback of its plan are done.
            Reference.reachabilityFence(sd);
            Reference.reachabilityFence(dummyOutputArrays);
            Reference.reachabilityFence(dummyOutputOpaques);
        }
        }  // end bare block from input-setting
        } finally {
            // DO NOT restore to previousDevice. Stay on the plan's execution device
            // (nativeExecutionDevice) so that arrays created between decode steps
            // (position_ids, attention_mask, input_ids) are allocated on the correct
            // device. Restoring to previousDevice causes allocations on the wrong
            // device, requiring cross-device migration on the next step, which leads
            // to CUDA error 700 on non-peer GPU configurations.
            //
            // The thread's device affinity is a global resource — CudaExecutioner's
            // per-op device routing can change it at any time. By staying on the plan's
            // device after execution, we ensure the decode loop's allocations land on
            // the device where they'll be consumed.
        }
    }

    /**
     * Returns true iff external input {@code extIdx} in a control-flow plan is exclusively
     * consumed as the data input (index 0) of {@code CF_SWITCH} slots — never as a predicate or
     * by any unconditional op. Such placeholders (e.g., ONNX {@code If} {@code past_key_values.*}
     * when {@code use_cache_branch=false}) are legitimately omitted when their branch is untaken.
     */
    private static boolean isSwitchGatedExternalInput(DynamicShapePlan plan, int extIdx) {
        if (plan == null || !plan.hasControlFlowOps()) {
            return false;
        }
        int targetSrc = -(extIdx + 1);
        boolean sawConsumer = false;
        for (DynamicShapeSlot slot : plan.getSlots()) {
            int[] srcs = slot.getInputSourceIndices();
            if (srcs == null) continue;
            for (int k = 0; k < srcs.length; k++) {
                if (srcs[k] == targetSrc) {
                    sawConsumer = true;
                    if (slot.getControlFlowType() != DynamicShapeSlot.CF_SWITCH || k != 0) {
                        return false;
                    }
                }
            }
        }
        return sawConsumer;
    }

    /**
     * The prefill plan requests {@code lm_logits_last} (single last-position logit);
     * the decode plan requests {@code lm_logits} (per-token logits). Used to decide
     * which plan is worth parking across a generate switch.
     */
    private static boolean isPrefillPlan(String[] sortedOutputs) {
        if (sortedOutputs == null) return false;
        for (String out : sortedOutputs) {
            if ("lm_logits_last".equals(out)) return true;
        }
        return false;
    }

    /** Release one parked frozen plan: LRU eviction beyond the retention limit, or a record
     *  displaced by a re-park under the same key. Releases its mutable replicas, its independent
     *  lease against the cache recorded at park time, and any executor lease still held on it. */
    private void releaseRetainedFrozenPlan(RetainedFrozenPlan retained) {
        if (retained == null || retained.handle == null || retained.handle.isNull()) return;
        boolean executorPinned = pinnedPlanHandles.containsKey(retained.handle.address());
        if (!retained.independentLease && !executorPinned) return;
        // Executor leases are held against the borrowed cache; the independent lease against
        // the cache recorded at park time, which survives the executor's teardowns.
        Pointer executorCache = nativePlanCacheHandle;
        if (executorPinned && (executorCache == null || executorCache.isNull())) return;
        try {
            NativeOps nativeOps = NativeOpsHolder.getInstance().getDeviceNativeOps();
            // Replicas and intermediates go first, while a lease still protects the handle.
            prepareMutableReplicaRelease(nativeOps, retained.handle);
            if (executorPinned) nativeOps.unpinNativePlan(executorCache, retained.handle);
            if (retained.independentLease) nativeOps.unpinNativePlan(retained.cache, retained.handle);
        } catch (Exception unpinFailure) {
            log.warn("retained frozen plan unpin failed for handle 0x{}: {}",
                    Long.toHexString(retained.handle.address()), unpinFailure.getMessage());
        } finally {
            long address = retained.handle.address();
            pinnedPlanHandles.remove(address);
            pinnedPlanHandlesByIdentity.entrySet().removeIf(
                    e -> e.getValue() != null && e.getValue().longValue() == address);
            pinnedLeaseLastUseNanos.keySet().retainAll(pinnedPlanHandlesByIdentity.keySet());
            pinnedLeaseEstimatedBytes.keySet().retainAll(pinnedPlanHandlesByIdentity.keySet());
            configuredHandleAddresses.remove(address);
            mutableExternalInputsConfiguredHandleAddresses.remove(address);
            retainedExternalInputsByPlanHandle.remove(address);
        }
    }

    /**
     * Release the native plan handle with a descriptive reason for diagnostics.
     * Handles are always destroyed here so replay state cannot survive across
     * plan changes or session resets. Every executor lease is released; parked plans
     * keep their independent leases (see {@link #retainedFrozenPlans}), so recompiling
     * the OTHER plan cannot evict them (proc-015: every PLAN_RECOMPILATION unpinned all
     * leases, evicting the parked plan and forcing the 23s slot-by-slot warm each generate).
     *
     * @param reason descriptive reason for plan destruction (e.g., "SESSION_RESET", "PLAN_RECOMPILATION")
     */
    private void freeNativePlanHandle(String reason) {
        requireNoNativeBindings(reason);
        invalidateCompletedExecution();
        if (migrationCleanupPending) cleanupFailedMigrations();
        if (nativePlanHandle != null && !nativePlanHandle.isNull()) {
            log.info("PLAN_DESTRUCTION: reason='{}' handle={} execCount={} frozen={}",
                    reason, nativePlanHandle.address(), lifecycleExecutionCount(), isShapesFrozen());
        }
        // Free cached OpaqueContext first (it references the plan)
        if (cachedOpContext != null) {
            log.info("    freeNativePlanHandle: deleteGraphContext");
            NativeOps nativeOps = NativeOpsHolder.getInstance().getDeviceNativeOps();
            nativeOps.deleteGraphContext(cachedOpContext);
            cachedOpContext = null;
        }
        // Plan lifetime is managed by sd::graph::NativePlanCache (C++) — do NOT free directly.
        // Release leases against the exact cache they came from. Never create/rebind a cache
        // during teardown, and never discard failed leases: the caller must retain this
        // executor and retry before the cache or model buffers can be destroyed.
        // Parked entries holding INDEPENDENT leases survive every path: their residency is
        // owned by the cache lease taken at park time, which nothing here may consume.
        // (proc-044: decode's PLAN_CHANGED teardown cleared the parked prefill entry,
        // erasing the restore candidate.) Only close() releases them. Every executor lease
        // IS released, including one a parked entry relied on because its independent lease
        // could not be taken: that entry is dropped below, so skipping it orphaned the lease.
        Set<Long> parkedAddresses = new HashSet<>();
        for (RetainedFrozenPlan retained : retainedFrozenPlans.values()) {
            if (retained.handle != null && !retained.handle.isNull() && retained.independentLease) {
                parkedAddresses.add(retained.handle.address());
            }
        }
        Map<Long, Pointer> handles = new LinkedHashMap<>(pinnedPlanHandles);
        if (handles.isEmpty() && nativePlanHandle != null && !nativePlanHandle.isNull()
                && !parkedAddresses.contains(nativePlanHandle.address())) {
            handles.put(nativePlanHandle.address(), nativePlanHandle);
        }
        if (!handles.isEmpty()) {
            Pointer cache = nativePlanCacheHandle;
            if (cache == null || cache.isNull()) {
                throw new IllegalStateException("Cannot release " + handles.size()
                        + " native plan lease(s): borrowed cache handle is unavailable");
            }
            NativeOps nativeOps2 = NativeOpsHolder.getInstance().getDeviceNativeOps();
            RuntimeException unpinFailure = null;
            int released = 0;
            for (Map.Entry<Long, Pointer> entry : handles.entrySet()) {
                Pointer handle = entry.getValue();
                if (handle == null || handle.isNull()) continue;
                try {
                    prepareMutableReplicaRelease(nativeOps2, handle);
                    nativeOps2.unpinNativePlan(cache, handle);
                    released++;
                    long address = entry.getKey();
                    pinnedPlanHandles.remove(address);
                    pinnedPlanHandlesByIdentity.entrySet().removeIf(e -> e.getValue() == address);
                    pinnedLeaseLastUseNanos.entrySet().removeIf(e -> {
                        Long h = pinnedPlanHandlesByIdentity.get(e.getKey());
                        return h == null || h.longValue() == address;
                    });
                    pinnedLeaseEstimatedBytes.keySet().removeIf(k -> !pinnedPlanHandlesByIdentity.containsKey(k));
                    retainedExternalInputsByPlanHandle.remove(address);
                    configuredHandleAddresses.remove(address);
                    mutableExternalInputsConfiguredHandleAddresses.remove(address);
                } catch (Exception e) {
                    IllegalStateException one = new IllegalStateException(
                            "Failed to unpin native plan handle 0x"
                                    + Long.toHexString(handle.address()), e);
                    if (unpinFailure == null) unpinFailure = one;
                    else unpinFailure.addSuppressed(one);
                }
            }
            log.info("    freeNativePlanHandle: released {} cache pin(s)", released);
            if (unpinFailure != null) {
                if (!pinnedPlanHandles.isEmpty()) {
                    nativePlanHandle = pinnedPlanHandles.values().iterator().next();
                }
                throw unpinFailure;
            }
        }
        // Parked entries with independent leases survive this call unconditionally —
        // see the parkedAddresses contract above. Entries that relied on an executor
        // lease lost it in the release loop, so they go too (proc-044: the unconditional
        // clear erased the parked prefill entry when the decode plan tore down).
        retainedFrozenPlans.keySet().removeIf(key -> {
            RetainedFrozenPlan r = retainedFrozenPlans.get(key);
            return !r.independentLease;
        });
        for (Long parkedAddress : parkedAddresses) {
            pinnedPlanHandles.remove(parkedAddress);
            pinnedPlanHandlesByIdentity.entrySet().removeIf(
                    e -> e.getValue() != null && e.getValue().longValue() == parkedAddress);
            retainedExternalInputsByPlanHandle.remove(parkedAddress);
        }
        pinnedLeaseLastUseNanos.keySet().retainAll(pinnedPlanHandlesByIdentity.keySet());
        pinnedLeaseEstimatedBytes.keySet().retainAll(pinnedPlanHandlesByIdentity.keySet());
        nativePlanCacheHandle = null;
        frozenRecordedCache = null;
        nativePlanHandle = null;
        observedLifecycleSnapshot = DspLifecycleSnapshot.unavailable();
        observedLifecycleHandleAddress = 0L;
        nativePlanSource = null;
        configuredGraphExecutionMode = GraphExecutionMode.AUTO;
        // Dispatch-input cache and per-handle settings must also drop so
        // isNativePlanCompiled() returns false until compileNativePlan() runs again.
        cachedSerializedPlan = null;
        cachedSortedOutputs = null;
        cachedPhKeys = null;
        cachedEffectiveGraphModeCode = -1;
        cachedJitModeInt = -1;
        cachedCudaGraphsEnabled = false;
        cachedExecTiming = false;
        cachedTraceEnabled = false;
        configuredHandleAddresses.clear();
        mutableExternalInputsConfiguredHandleAddresses.clear();
        cachedInputOpaques = null;
        cachedInputArrays = null;
        contextInputRefs = null;
        closeRetiredMigrationArrays();
        inputIsPlaceholder = null;
        placeholderIndices = null;
        cachedVariableTypeIndices = null;
        frozenControlInputIndices = null;
        frozenDerivedExternalInputIndices = null;
        frozenOutputsInitialized = false;
        frozenCallCount = 0;
        cachedExecStream = null;
        execStreamCached = false;
        closeZeroCopyOutputCache();
        unbindNativeConstantReplicas();
        closeNativeConstantReplicaCache();
        cachedRequestedOutputNames = null;
        nativeExecutionDevice = -1;
    }

    @Override
    public void close() {
        // Serialize every destructive step with executeNative's execute+readback critical
        // section and perform it on the device that owns the plan. A failed teardown keeps
        // the executor and its remaining leases intact so the owning session can retry.
        nativeExecLock.lock();
        int callerDevice = currentDeviceForTeardown();
        try {
            if (closed) return;
            requireNoNativeBindings("close");
            ensureExecutionDevice();

            int gpuIntermediatesClosed = releaseGpuIntermediatesLocked();

            int nativeReplicaCount = nativeConstantReplicaCache != null ? nativeConstantReplicaCache.size() : 0;
            if (nativeReplicaCount > 0) {
                log.debug("  DSP close() step 2: native constant replicas ({})", nativeReplicaCount);
            }
            unbindNativeConstantReplicas();
            int nativeReplicasClosed = closeNativeConstantReplicaCache();

            log.debug("  DSP close() step 3: outputSlots");
            if (outputSlots != null) {
                Arrays.fill(outputSlots, null);
            }
            if (externalInputs != null) {
                Arrays.fill(externalInputs, null);
            }

            int zeroCopyEntries = zeroCopyOutputCache != null ? zeroCopyOutputCache.size() : 0;
            if (zeroCopyEntries > 0) {
                log.debug("  DSP close() step 4: zeroCopyOutputCache ({} entries)", zeroCopyEntries);
            }
            int zeroCopyClosed = closeZeroCopyOutputCache();

            cachedInputOpaques = null;
            cachedInputArrays = null;
            contextInputRefs = null;
            inputIsPlaceholder = null;
            frozenOutputsInitialized = false;
            frozenCallCount = 0;
            cachedExecStream = null;
            execStreamCached = false;

            if (cachedOpContext != null) {
                log.debug("  DSP close() step 5: deleteGraphContext");
                NativeOps nativeOps = NativeOpsHolder.getInstance().getDeviceNativeOps();
                nativeOps.deleteGraphContext(cachedOpContext);
                cachedOpContext = null;
            }

            lastDispatchedShapeHash = 0;

            log.debug("  DSP close() step 6: freeNativePlanHandle");
            // Full executor close releases the parked entries too. SameDiff frees the plan cache
            // right after closing its sessions, and the cache refuses to free while any lease
            // remains, so each independent lease goes back to the cache it came from. A failed
            // release propagates and keeps the remaining entries for a retried close.
            NativeOps parkedOps = NativeOpsHolder.getInstance().getDeviceNativeOps();
            for (Iterator<RetainedFrozenPlan> it = retainedFrozenPlans.values().iterator(); it.hasNext();) {
                RetainedFrozenPlan parked = it.next();
                if (parked.handle != null && !parked.handle.isNull()) {
                    // Replicas and intermediates go first, while the lease still protects the handle.
                    prepareMutableReplicaRelease(parkedOps, parked.handle);
                    if (parked.independentLease) parkedOps.unpinNativePlan(parked.cache, parked.handle);
                }
                it.remove();
            }
            freeNativePlanHandle("EXECUTOR_CLOSE");

            if (cpuSpilloverRunner != null) {
                cpuSpilloverRunner.close();
                cpuSpilloverRunner = null;
                cpuSpilloverRunnerPlan = null;
            }

            // Only after every native lease has been released may protected Java buffer owners
            // be dropped. The TAD-cache guard stays with the plan cache (hasFrozenPlans()).
            currentPlan = null;
            protectedConstantBuffers = null;
            closed = true;
            log.info("  DSP close() complete (gpuIntermediatesClosed={}, nativeReplicasClosed={}, zeroCopyClosed={})",
                    gpuIntermediatesClosed, nativeReplicasClosed, zeroCopyClosed);
        } finally {
            restoreCallerDeviceAfterTeardown(callerDevice);
            nativeExecLock.unlock();
        }
    }

    // ── ADR-0103 Verify-Then-Race Execution-Mode Auction (opt-in) ──────────

    private volatile ExecutionModeLedger executionModeLedger;
    private volatile ExecutionModeAuction executionModeAuction;

    /**
     * Returns this executor's ADR-0103 performance ledger, creating it lazily
     * on first access.
     */
    public ExecutionModeLedger getExecutionModeLedger() {
        ExecutionModeLedger ledger = executionModeLedger;
        if (ledger == null) {
            synchronized (this) {
                ledger = executionModeLedger;
                if (ledger == null) {
                    ledger = new ExecutionModeLedger();
                    executionModeLedger = ledger;
                }
            }
        }
        return ledger;
    }

    /**
     * Returns this executor's ADR-0103 verify-then-race execution-mode auction,
     * backed by {@link #getExecutionModeLedger()}.
     */
    public ExecutionModeAuction getExecutionModeAuction() {
        ExecutionModeAuction auction = executionModeAuction;
        if (auction == null) {
            synchronized (this) {
                auction = executionModeAuction;
                if (auction == null) {
                    auction = new ExecutionModeAuction(getExecutionModeLedger());
                    executionModeAuction = auction;
                }
            }
        }
        return auction;
    }
}
