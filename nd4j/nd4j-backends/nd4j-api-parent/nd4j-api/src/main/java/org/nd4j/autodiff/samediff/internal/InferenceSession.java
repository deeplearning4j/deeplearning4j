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

package org.nd4j.autodiff.samediff.internal;

import lombok.*;
import lombok.extern.slf4j.Slf4j;
import org.eclipse.deeplearning4j.nd4j.autodiff.samediff.OpTraits;
import org.nd4j.autodiff.functions.DifferentialFunction;
import org.nd4j.autodiff.listeners.At;
import org.nd4j.autodiff.listeners.Listener;
import org.nd4j.autodiff.samediff.ArrayHolder;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.VariableType;
import org.nd4j.linalg.api.concurrency.AffinityManager;
import org.nd4j.autodiff.samediff.config.ExecutionResult;
import org.nd4j.autodiff.samediff.config.SDValue;
import org.nd4j.autodiff.samediff.config.SDValueType;
import org.nd4j.autodiff.samediff.execution.ExecutionNode;
import org.nd4j.autodiff.samediff.execution.ForwardExecutionDAG;
import org.nd4j.autodiff.samediff.execution.DAGCache;
import org.nd4j.autodiff.samediff.execution.ForwardExecutionDAGBuilder;
import org.nd4j.autodiff.samediff.execution.DynamicShapePlan;
import org.nd4j.autodiff.samediff.execution.DynamicShapePlanCompiler;
import org.nd4j.autodiff.samediff.execution.DynamicShapePlanExecutor;
import org.nd4j.autodiff.samediff.execution.DynamicShapeSlot;
import org.nd4j.autodiff.samediff.execution.GraphExecutionMode;
import org.nd4j.autodiff.samediff.internal.memory.ArrayCacheMemoryMgr;
import org.nd4j.autodiff.samediff.internal.memory.CleanupDiagnostics;
import org.nd4j.autodiff.samediff.internal.memory.HashDependencyTracker;
import org.nd4j.common.config.ND4JSystemProperties;
import org.nd4j.common.base.Preconditions;
import org.nd4j.common.primitives.Pair;
import org.nd4j.common.util.ArrayUtil;
import org.nd4j.imports.VariableUtils;
import org.nd4j.linalg.api.buffer.DataBuffer;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.memory.MemoryWorkspace;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.*;
import org.nd4j.linalg.api.ops.custom.Invoke;
import org.nd4j.linalg.api.ops.executioner.DefaultOpExecutioner;
import org.nd4j.linalg.api.ops.impl.controlflow.compat.*;
import org.nd4j.linalg.api.ops.impl.layers.ExternalErrorsFunction;
import org.nd4j.linalg.api.ops.impl.shape.Concat;
import org.nd4j.linalg.api.ops.impl.shape.CreateView;
import org.nd4j.linalg.api.ops.impl.shape.ReshapeNoCopy;
import org.nd4j.linalg.api.ops.impl.shape.Stack;
import org.nd4j.linalg.api.ops.impl.shape.tensorops.*;
import org.nd4j.linalg.api.ops.impl.transforms.Assert;
import org.nd4j.linalg.api.ops.impl.transforms.custom.Assign;
import org.nd4j.linalg.api.ops.impl.transforms.gradient.GradientBackwardsMarker;
import org.nd4j.linalg.api.ops.impl.transforms.same.Identity;
import org.nd4j.linalg.api.shape.Shape;
import org.nd4j.linalg.api.shape.options.ArrayOptionsHelper;
import org.nd4j.linalg.dataset.api.MultiDataSet;
import org.nd4j.linalg.exception.DeviceOutOfMemoryException;
import org.nd4j.linalg.exception.ND4JIllegalStateException;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.indexing.INDArrayIndex;
import org.nd4j.linalg.indexing.NDArrayIndex;
import org.nd4j.nativeblas.NativeOps;
import org.nd4j.nativeblas.NativeOpsHolder;
import org.nd4j.nativeblas.OpaqueDataBuffer;
import org.nd4j.linalg.api.memory.deallocation.OpaqueDataBufferDeallocator;
import org.bytedeco.javacpp.Pointer;
import org.nd4j.linalg.api.device.DeviceMemoryManager;
import org.bytedeco.javacpp.LongPointer;

import org.nd4j.shade.wstx.util.StringUtil;

import java.util.*;
import java.util.concurrent.ConcurrentHashMap;
import java.util.stream.Collectors;

@Slf4j
public class InferenceSession extends AbstractSession<INDArray, Pair<SameDiffOp,OpContext>> {
    private static final String SCOPE_PANIC_MSG = "If required, arrays in workspaces can be detached using INDArray.detach() before being passed to the SameDiff instance.\n" +
            "Alternatively, arrays defined in a workspace must be replaced after the workspace has been closed.";

    /**
     * Sentinel value passed to {@link org.nd4j.linalg.api.memory.MemoryManager#setAutoGcWindow}
     * to disable the DeallocatorService's periodic {@code System.gc()} calls during inference.
     * ND4J rejects 0 (CudaConfiguration.setNoGcWindowMs requires >= 1), so Integer.MAX_VALUE
     * is used as the agreed-upon "no GC" sentinel.
     */
    private static final int GC_DISABLED_WINDOW = Integer.MAX_VALUE;

    /**
     * The auto-GC window is process-wide, so suppression is counted across every executing
     * session: the first one in saves the window, the last one out restores it. A per-execution
     * save/restore let two overlapping sessions restore each other's sentinel, which left the
     * window at {@link #GC_DISABLED_WINDOW} after both had finished.
     */
    private static final Object AUTO_GC_SUPPRESSION_LOCK = new Object();
    private static int autoGcSuppressionDepth;
    private static int autoGcWindowBeforeSuppression;

    private static void suppressAutoGc() {
        synchronized (AUTO_GC_SUPPRESSION_LOCK) {
            if (autoGcSuppressionDepth == 0) {
                autoGcWindowBeforeSuppression = Nd4j.getMemoryManager().getAutoGcWindow();
                Nd4j.getMemoryManager().setAutoGcWindow(GC_DISABLED_WINDOW);
            }
            autoGcSuppressionDepth++;
        }
    }

    private static void restoreAutoGc() {
        synchronized (AUTO_GC_SUPPRESSION_LOCK) {
            if (--autoGcSuppressionDepth == 0) {
                Nd4j.getMemoryManager().setAutoGcWindow(autoGcWindowBeforeSuppression);
            }
        }
    }


    // Ops with OpTraits.DYNAMIC_OUTPUT_SIZE size their output from the FULL CONTENT of a
    // potentially large input (e.g. Where, unique, segment_sum, confusion_matrix, bincount,
    // dynamic_partition) rather than from a handful of small shape-value-control inputs. They are
    // never shape-cacheable and always require INT/LONG input sync.
    //
    // This is deliberately NOT OpTraits.DATA_DEPENDENT: that broader native trait means "this op's
    // output VALUES depend on input data" -- true of reshape/range/create_view/fill/onehot/eye/
    // sequence_mask(with maxlen)/etc., whose output SHAPE is nonetheless fully determined by a
    // handful of small shape-value-control inputs and is therefore perfectly shape-cacheable
    // (ShapeCacheKey captures those controls' exact values). Gating on DATA_DEPENDENT used to
    // block shape caching for every one of those ops too.
    private static boolean isDataDependentOutputOp(String opName) {
        return OpTraits.has(opName, OpTraits.DYNAMIC_OUTPUT_SIZE);
    }

    /**
     * Runs a custom op through this session's own context. An op that draws from the random
     * generator ({@link OpTraits#STATEFUL}) has the context bound to the thread's
     * {@link Nd4j#getRandom()} for this execution, as {@code Nd4j.exec(CustomOp)} binds the context
     * it creates ({@link DefaultOpExecutioner#bindRandomGenerator}): it draws from and advances that
     * generator in place, with no state copied in or out (on CUDA no host read-back after a replay).
     * A session's context otherwise brings its own generator, seeded from the clock, so
     * {@code Nd4j.getRandom().setSeed} never reached SameDiff's random ops.
     */
    private static INDArray[] execWithThreadRandom(CustomOp op, OpContext opContext) {
        if (!OpTraits.has(op.opName(), OpTraits.STATEFUL)) {
            return Nd4j.exec(op, opContext);
        }
        int rngBinding = DefaultOpExecutioner.bindRandomGenerator(op, opContext);
        try {
            return Nd4j.exec(op, opContext);
        } finally {
            DefaultOpExecutioner.releaseRandomGenerator(opContext, rngBinding);
        }
    }

    protected Collection<String> dspMutableExternalInputNames() {
        return Collections.emptySet();
    }

    protected static final String KERAS_TRAIN_TEST = "keras_learning_phase";
    //freed array ids to track for allocation, sometimes SDValues contain dup arrays that get freed twice.
    //we track the ids to avoid double frees
    protected final Set<Long> freedArrayIds = new LinkedHashSet<>();

    @Getter
    @Setter
    private SessionMemMgr mmgr;     //Used for allocating and deallocating memory
    /**
     * Array use tracker: What needs to happen before the array can be closed/released?
     * As the name suggests, the INDArrays are tracked using object identity, not equality
     */
    private AbstractDependencyTracker<SDValue, Dep> arrayUseTracker =
            new HashDependencyTracker<>();


    // SameDiff creates one InferenceSession per thread. Keep native contexts on the
    // session itself so a different thread can deterministically close the worker's state.
    private final Map<String,OpContext> opContexts = new ConcurrentHashMap<>();

    // Session-local OpContext pool: reuse OpContexts via purge() instead of close()/rebuild.
    // This avoids the native alloc/dealloc cost of creating a new OpContext per op per step.
    private final Deque<OpContext> opContextPool = new ArrayDeque<>();

    // DAG cache for avoiding expensive convergence process
    protected final DAGCache dagCache = new DAGCache();

    // Cached inputs list to avoid iterating all variables on every output() call
    private volatile List<String> cachedInputsList;

    // Cached constant/variable values to avoid repeated PatriciaTrie lookups on every output() call.
    // Key is a DAGCache.CacheKey-like identifier; value is a pre-built map of const/var name -> SDValue.
    private volatile Map<String, SDValue> cachedConstVarValues;

    // Shape cache: keyed by an exact (opName, input shapes, args, [values]) ShapeCacheKey to avoid
    // redundant calculateOutputShape JNI calls. For autoregressive generation, most ops have
    // identical input shapes across decode steps. Was keyed by a folded 64-bit hash (Map<Long, ...>)
    // until that was found to collide on structured integer sequences (e.g. {2,62} and {3,31} fold
    // identically under h=h*31+v) -- see ShapeCacheKey's class doc.
    private final Map<ShapeCacheKey, List<DataBuffer>> outputShapeCache = new HashMap<>();

    // Output array cache: reuse intermediate arrays whose shapes don't change between steps.
    // Keyed by variable name. Only non-output (intermediate) arrays are cached.
    private final Map<String, INDArray> outputArrayCache = new HashMap<>();

    // Requested outer-frame outputs from the most recent execution. These provide the
    // post-inference ARRAY lookup contract used by SameDiff/SDVariable without restoring
    // the old behavior of retaining every intermediate in nodeValueOutputs. They are the
    // arrays output() returned, so they belong to its caller: the session drops these
    // references and never closes them.
    private final Map<String, SDValue> latestRequestedOutputs = new LinkedHashMap<>();

    // The current DAG being executed. Set at the start of executeOperations() so that
    // sub-methods (executeNode, executeRegularOperation, etc.) can look up variable consumers
    // for proper last-consumer-based liveness tracking without passing the DAG through every call.
    private ForwardExecutionDAG currentExecutionDAG;

    // Live DataBuffer reference counts: tracks how many arrays in variableValues share each DataBuffer.
    // Used by mid-execution release to determine if it's safe to close an array without
    // corrupting views (reshape/permute outputs) that share the same DataBuffer.
    // Count > 1 means another live array shares the buffer — do NOT close.
    // Reset at start of each executeOperations() call.
    //
    // KEYED BY NATIVE BUFFER ADDRESS (not Java DataBuffer object identity): in-place/no-op
    // ops (broadcast_to with input shape==output shape) and view-producers (reshape_no_copy)
    // can produce an output that wraps the SAME native buffer in a DIFFERENT Java DataBuffer
    // object. Object-identity keying counted those as 1 each, so freeing the upstream array
    // (e.g. repeat_kv Unsqueeze_5) while its no-op consumer's output still aliased that memory
    // dangled the buffer -> reshape_no_copy read <released> -> K/V=0 -> dead GQA attention.
    private final HashMap<Long, Integer> liveDataBufferRefs = new HashMap<>();

    private HashMap<Long, Integer> liveDataBufferRefs() {
        return liveDataBufferRefs;
    }

    /** Increment live reference count for the DataBuffer of the given array. */
    void trackLiveBuffer(INDArray array) {
        bufferLifecycleManager.trackLiveBuffer(array, liveDataBufferRefs());
    }

    /** Decrement live reference count and remove entry when it reaches zero. */
    void untrackLiveBuffer(INDArray array) {
        bufferLifecycleManager.untrackLiveBuffer(array, liveDataBufferRefs());
    }

    /** Return true if the DataBuffer is exclusively owned (ref count == 1 or not tracked). */
    boolean isBufferExclusivelyOwned(INDArray array) {
        return bufferLifecycleManager.isBufferExclusivelyOwned(array, liveDataBufferRefs());
    }

    // DataBuffers from externally-provided placeholder arrays. These must NOT be closed during
    // resetSession() — they are owned by the caller, not by this session.
    @Getter
    private final IdentityHashMap<DataBuffer, Boolean> externalPlaceholderBuffers = new IdentityHashMap<>();

    // Delegate helpers extracted from this class for cohesion
    final ControlFlowExecutor controlFlowExecutor = new ControlFlowExecutor(this);
    final BufferLifecycleManager bufferLifecycleManager = new BufferLifecycleManager(this);


    // ---- Java-side execution timing ----
    // Enable with -Dorg.nd4j.inference.timing=true
    // Tracks where wall-clock time goes during graph execution (shape calc, alloc, exec, etc.)
    private static final boolean TIMING_ENABLED = Boolean.parseBoolean(
            System.getProperty(ND4JSystemProperties.INFERENCE_TIMING, "false"));

    /**
     * Encapsulates all per-call timing accumulators for InferenceSession execution.
     * Fields are package-private for direct access from the enclosing class without
     * accessor overhead in hot paths.
     */
    @Slf4j
    private static class TimingState {
        // Per-call accumulators (reset each output() call)
        long dagLookupNs, initValuesNs, execLoopNs, outputDupNs, cleanupNs;
        // Per-op phase accumulators within executeOperations
        long opContextAcquireNs, inputResolveNs, shapeCalcNs;
        long memAllocNs, nativeExecNs, resultStoreNs;
        long depTrackNs, arrayReleaseNs;
        long intLongSyncNs;
        int intLongSyncCount, intLongSyncSkipCount;
        int opCount, shapeCacheHits, shapeCacheMisses;
        int reshapeTotal, reshapeViewUsed, reshapeViewSkipped;

        void reset() {
            dagLookupNs = initValuesNs = execLoopNs = outputDupNs = cleanupNs = 0;
            opContextAcquireNs = inputResolveNs = shapeCalcNs = 0;
            memAllocNs = nativeExecNs = resultStoreNs = 0;
            depTrackNs = arrayReleaseNs = 0;
            intLongSyncNs = 0;
            intLongSyncCount = intLongSyncSkipCount = 0;
            opCount = shapeCacheHits = shapeCacheMisses = 0;
            reshapeTotal = reshapeViewUsed = reshapeViewSkipped = 0;
        }

        void printSummary() {
            double totalMs = (dagLookupNs + initValuesNs + execLoopNs +
                    outputDupNs + cleanupNs) / 1_000_000.0;
            log.info("=== InferenceSession Timing ({} ops, {}ms total) ===", opCount,
                    String.format("%.1f", totalMs));
            log.info("  DAG lookup:       {}ms", String.format("%.2f", dagLookupNs / 1_000_000.0));
            log.info("  Init values:      {}ms", String.format("%.2f", initValuesNs / 1_000_000.0));
            log.info("  Exec loop:        {}ms", String.format("%.2f", execLoopNs / 1_000_000.0));
            log.info("    OpCtx acquire:  {}ms", String.format("%.2f", opContextAcquireNs / 1_000_000.0));
            log.info("    Input resolve:  {}ms", String.format("%.2f", inputResolveNs / 1_000_000.0));
            log.info("    INT/LONG sync:  {}ms (synced={}, skipped={})",
                    String.format("%.2f", intLongSyncNs / 1_000_000.0), intLongSyncCount, intLongSyncSkipCount);
            log.info("    Shape calc:     {}ms (hits={}, misses={})",
                    String.format("%.2f", shapeCalcNs / 1_000_000.0), shapeCacheHits, shapeCacheMisses);
            long[] cc = ArrayCacheMemoryMgr.getCacheCounters();
            log.info("    Mem alloc:      {}ms (exact={}, capacity={}, miss={}, viewSkip={}, cached={}, capKeys={})",
                    String.format("%.2f", memAllocNs / 1_000_000.0), cc[0], cc[1], cc[2], cc[3], cc[4], cc[5]);
            ArrayCacheMemoryMgr.resetCacheCounters();
            if (reshapeTotal > 0) {
                log.info("    Reshape views:  {}/{} used, {} skipped (non-contiguous)",
                        reshapeViewUsed, reshapeTotal, reshapeViewSkipped);
            }
            log.info("    Native exec:    {}ms", String.format("%.2f", nativeExecNs / 1_000_000.0));
            log.info("    Result store:   {}ms", String.format("%.2f", resultStoreNs / 1_000_000.0));
            log.info("    Dep tracking:   {}ms", String.format("%.2f", depTrackNs / 1_000_000.0));
            log.info("    Array release:  {}ms", String.format("%.2f", arrayReleaseNs / 1_000_000.0));
            log.info("  Output dup:       {}ms", String.format("%.2f", outputDupNs / 1_000_000.0));
            log.info("  Cleanup:          {}ms", String.format("%.2f", cleanupNs / 1_000_000.0));
        }
    }

    private final TimingState timing = new TimingState();

    private void resetTimingCounters() {
        timing.reset();
    }

    private void printTimingSummary() {
        timing.printSummary();
    }

    // ---- DynamicShapePlan-based execution (for autoregressive inference with dynamic shapes) ----
    // When enabled, pre-compiles graph wiring (input/output index mapping, liveness schedule) once,
    // then executes using flat array-indexed slots instead of string-keyed HashMaps.
    // Unlike static ExecutionPlan, this handles shapes that change every step (e.g., growing KV cache).
    // Execution can auto-compile plans only if SameDiff.dspAutoCompileEnabled is true.
    // Disable this path entirely with -Dorg.nd4j.inference.dynamicShapePlan=false.
    private static volatile boolean DYNAMIC_SHAPE_PLAN_ENABLED = Boolean.parseBoolean(
            System.getProperty(ND4JSystemProperties.DYNAMIC_SHAPE_PLAN_ENABLED, "true"));

    /**
     * Enable or disable DynamicShapePlan execution at runtime (primarily for tests).
     */
    public static void setDynamicShapePlanEnabled(boolean enabled) {
        DYNAMIC_SHAPE_PLAN_ENABLED = enabled;
    }

    /**
     * Accessor for tests.
     */
    public static boolean isDynamicShapePlanEnabled() {
        return DYNAMIC_SHAPE_PLAN_ENABLED;
    }

    protected volatile DynamicShapePlan dynamicShapePlan;
    /**
     * One executor per InferenceSession. SameDiff already keys InferenceSession by
     * thread ID, so a nested ThreadLocal only hides the worker-owned executor when
     * the model is closed from another thread and prevents native-plan unpinning.
     */
    protected volatile DynamicShapePlanExecutor dynamicShapePlanExecutor;

    /**
     * When true, the current call was initiated from SameDiff.outputDirect().
     * Propagated to DynamicShapePlanExecutor.setDirectOutputMode() in
     * executeDynamicShapePlanBased() to gate zeroCopyOutputCache population and reuse.
     * Set/cleared by SameDiff.outputDirect() around the is.output() call.
     */
    protected boolean directOutputMode = false;

    // ---- Conditional pool trim ----
    // During steady-state decode, the CUDA memory pool reuses freed memory without trimming.
    // Trimming every step wastes time on cudaStreamSynchronize + cudaMemPoolTrimTo when there's
    // nothing meaningful to return. Only trim periodically and always on step 0/1
    // (prefill→decode transition where large buffers are freed).
    protected int dspStepCount = 0;
    /** Session-owned materializations. Reclaim only after successful rebind/readback
     *  proves that no pinned plan or returned output still borrows their storage. */
    protected final List<INDArray> pendingCastPlaceholderCloses = new ArrayList<>();
    private final IdentityHashMap<INDArray, DataBuffer> castPlaceholderBuffers = new IdentityHashMap<>();
    // Failed native rebinding is not proof of release. Returned aliases can also outlive
    // latestRequestedOutputs (which is cleared at the start of each call).
    private final Set<INDArray> castPlaceholdersUntilTeardown =
            Collections.newSetFromMap(new IdentityHashMap<>());
    /**
     * Session-owned staging buffer per placeholder name for inputs that need a dtype
     * cast. Reused (assigned in place) while dtype and shape match, so the plan
     * sees the SAME external address on every call. Materializing a fresh copy per call gave
     * the plan a new address each step, so the native address comparison never confirmed
     * pointer stability and every step paid the arg-refresh path. Entries are owned through
     * {@link #pendingCastPlaceholderCloses} and closed at teardown.
     */
    private final Map<String, INDArray> placeholderStaging = new HashMap<>();
    protected static final int TRIM_INTERVAL = Integer.getInteger(ND4JSystemProperties.DSP_TRIM_INTERVAL, 10);

    // ---- Variable sync tracking ----
    // The variable sync loop in executeDynamicShapePlanBased iterates ALL model weights
    // and calls syncToDevice() on each. For large models (thousands of weights), even
    // the JNI overhead of no-op syncs adds measurable latency (~5-15ms per call).
    // After the first sync, weights are on-device and never modified during inference.
    // This flag skips the loop on subsequent calls. Reset on session reset.
    protected volatile boolean variablesSyncedToDevice = false;

    // CUDA-graph capture-time VARIABLE sync:
    // When the DSP plan transitions to SHAPES_FROZEN, C++ calls cudaStreamBeginCapture on
    // the FIRST frozen execution (the "capture call"). Any VARIABLE (model weight) whose
    // device buffer has NOT been synced before that cudaStreamBeginCapture will have its
    // uninitialised/stale device value baked permanently into the CUDA graph — causing
    // every subsequent replay to read 0.0 and produce wrong outputs (e.g. score → 0.0).
    //
    // The variablesSyncedToDevice flag (above) is set to true on call 0 (the first
    // SLOT_BY_SLOT warmup pass) and suppresses re-sync on calls 1-N, INCLUDING the
    // capture call. The suppress is intentional for performance (weights do not change
    // during inference), but it must not apply to the single capture call.
    //
    // This flag tracks whether we have performed the mandatory pre-capture sync.
    // It is reset alongside variablesSyncedToDevice whenever the plan cache is cleared
    // or the session is reset (any of which will trigger a new capture).
    protected volatile boolean variablesSyncedBeforeCapture = false;

    /**
     * Sync every resident {@link VariableType#VARIABLE} array on its OWN owning device without
     * triggering {@code DeviceLocalNDArray} lazy cross-device replication or native
     * {@code DataBuffer::migrate()}.
     */
    private void syncVariablesOnResidentDevices() {
        ArrayHolder varHolder = sameDiff.getVariablesArrays();
        if (varHolder == null) {
            return;
        }
        AffinityManager affinity = Nd4j.getAffinityManager();
        NativeOps nativeOps = NativeOpsHolder.getInstance().getDeviceNativeOps();
        int numDevices = affinity != null ? affinity.getNumberOfDevices() : 1;
        int callerDevice = affinity != null ? affinity.getDeviceForCurrentThread() : 0;
        int activeDevice = callerDevice;
        try {
            for (SDVariable var : sameDiff.variables()) {
                if (var.getVariableType() != VariableType.VARIABLE) {
                    continue;
                }
                List<INDArray> copies = varHolder.peekAllCopies(var.name());
                for (INDArray arr : copies) {
                    if (arr == null || arr.isEmpty() || arr.wasClosed()
                            || arr.data() == null || arr.data().wasClosed()) {
                        continue;
                    }
                    int targetDevice = activeDevice;
                    if (numDevices > 1) {
                        int dbDev = -1;
                        if (arr.data().opaqueBuffer() != null) {
                            dbDev = nativeOps.dbDeviceId(arr.data().opaqueBuffer());
                        }
                        if (dbDev < 0 && affinity != null) {
                            Integer affDev = affinity.getDeviceForArray(arr);
                            if (affDev != null) {
                                dbDev = affDev;
                            }
                        }
                        if (dbDev >= 0 && dbDev < numDevices) {
                            targetDevice = dbDev;
                        }
                    }
                    if (targetDevice != activeDevice && numDevices > 1) {
                        DeviceMemoryManager.getInstance().switchDevice(
                                targetDevice, "InferenceSession.syncVariablesOnResidentDevices", "resident-sync");
                        activeDevice = targetDevice;
                    }
                    arr.syncToDevice();
                }
            }
        } finally {
            if (activeDevice != callerDevice && numDevices > 1) {
                DeviceMemoryManager.getInstance().switchDevice(
                        callerDevice, "InferenceSession.syncVariablesOnResidentDevices", "restore-caller");
            }
        }
    }

    private Set<Long> freedArrays() {
        return freedArrayIds;
    }

    private AbstractDependencyTracker<SDValue, Dep> arrayUseTracker() {
        return arrayUseTracker;
    }

    public AbstractDependencyTracker<SDValue, Dep> getArrayUseTracker() {
        return arrayUseTracker();
    }

    /**
     * Get the executor owned by this per-thread InferenceSession (if any).
     * The direct field remains visible when a different thread performs model teardown.
     */
    public DynamicShapePlanExecutor getDynamicShapePlanExecutor() {
        return dynamicShapePlanExecutor;
    }

    /**
     * The executor owned by this per-thread InferenceSession, created when absent. This is the one creation point
     * every path uses (compileNativeDynamicShapePlan, the output path, and configuration made before the first
     * execution such as {@link org.nd4j.autodiff.samediff.execution.DspHandle#setBackendPriority}), so a setting
     * recorded before the first output lands on the executor that later compiles the plan.
     */
    public DynamicShapePlanExecutor getOrCreateDynamicShapePlanExecutor() {
        DynamicShapePlanExecutor executor = dynamicShapePlanExecutor;
        if (executor == null) {
            executor = new DynamicShapePlanExecutor(sameDiff, mmgr);
            dynamicShapePlanExecutor = executor;
        }
        return executor;
    }

    /** Graph that owns this session; used for detached training-session teardown. */
    public SameDiff getSessionSameDiff() {
        return sameDiff;
    }

    /**
     * Close the session-owned executor and clear the field only after all native
     * intermediates and cache leases were released successfully.
     */
    public boolean closeDynamicShapePlanExecutor() {
        DynamicShapePlanExecutor executor = dynamicShapePlanExecutor;
        if (executor == null) return false;
        executor.close();
        if (dynamicShapePlanExecutor == executor) {
            dynamicShapePlanExecutor = null;
        }
        return true;
    }

    /** Set whether the current call was initiated from SameDiff.outputDirect(). */
    public void setDirectOutputMode(boolean directOutputMode) {
        this.directOutputMode = directOutputMode;
    }

    public boolean isDirectOutputMode() {
        return directOutputMode;
    }

    /**
     * Explicitly compile (or reuse) a DynamicShapePlan for the given outputs.
     * This does not execute the graph.
     */
    public DynamicShapePlan compileDynamicShapePlan(@NonNull List<String> requestedOutputs) {
        List<String> outputs = resolveRequestedOutputs(requestedOutputs);
        Set<String> allRequired = new LinkedHashSet<>(outputs);
        ForwardExecutionDAG dag = dagCache.getOrCompute(allRequired, () -> {
            ForwardExecutionDAGBuilder builder = new ForwardExecutionDAGBuilder(sameDiff);
            return builder.buildForwardDAG(allRequired);
        });

        DynamicShapePlan plan = getOrCompileDynamicShapePlan(dag, outputs, true);
        if (plan == null) {
            throw new IllegalStateException("DynamicShapePlan compilation failed (control flow or unsupported graph)");
        }
        dynamicShapePlan = plan;
        return plan;
    }

    /**
     * Explicitly compile a native DSP plan handle and configure graph execution mode.
     *
     * @return effective graph execution mode configured on the native plan
     */
    public GraphExecutionMode compileNativeDynamicShapePlan(@NonNull List<String> requestedOutputs,
                                                            GraphExecutionMode requestedMode,
                                                            boolean fallbackToAutoIfTritonUnavailable) {
        DynamicShapePlan plan = compileDynamicShapePlan(requestedOutputs);
        DynamicShapePlanExecutor executor = getOrCreateDynamicShapePlanExecutor();

        GraphExecutionMode effectiveMode = executor.compileNativePlan(
                plan, requestedMode, fallbackToAutoIfTritonUnavailable);
        if (!executor.isNativePlanCompiled(plan)) {
            throw new IllegalStateException("Native DSP plan compilation failed");
        }
        return effectiveMode;
    }

    /**
     * Forget the compiled forms of the graph, all of which name its variables: the execution DAGs,
     * the plan and the constant/variable lookup. Nothing is closed, so outputs this session already
     * returned stay valid. The next execution rebuilds them from the graph; an executor still holding
     * the previous plan adopts or replaces it then.
     */
    public void invalidateCompiledGraph() {
        dynamicShapePlan = null;
        currentExecutionDAG = null;
        dagCache.clear();
        cachedConstVarValues = null;
        cachedInputsList = null;
    }

    /**
     * Clear only the node output buffers and plan, preserving the array cache
     * and model constants. Use this during decode recompile cycles where
     * stale prefill outputs must be cleared but model weights must survive.
     */
    public void clearNodeOutputsOnly() {
        DynamicShapePlan sessionPlan = dynamicShapePlan;
        if (sessionPlan != null) {
            sessionPlan.close();
            dynamicShapePlan = null;
        }
        int nodeOutputsClosed = closeNodeValueOutputBuffers();
        if (nodeOutputsClosed > 0) {
            log.debug("clearNodeOutputsOnly: closed {} node output buffers", nodeOutputsClosed);
        }
    }

    /**
     * Clear all caches (DAG cache, plan cache, constant/variable cache).
     * Call when the graph structure changes.
     */
    public void clearAllCaches() {
        IdentityHashMap<DataBuffer, Boolean> protectedBuffers = snapshotProtectedBuffersForCleanup();
        DynamicShapePlan sessionPlan = dynamicShapePlan;
        if (sessionPlan != null) {
            sessionPlan.close();
            dynamicShapePlan = null;
        }

        int nodeOutputsClosed = closeNodeValueOutputBuffers();
        closePooledResources();
        flushArrayCache(protectedBuffers);

        // When the plan cache is cleared (e.g. by GradCheckUtil.invalidateAllPlanCaches),
        // variable arrays on the Java side may have been mutated via putScalar since the
        // last sync. Reset the flag so the next DSP execution re-syncs all VARIABLE arrays
        // to device, ensuring the new plan sees the correct (perturbed) values.
        variablesSyncedToDevice = false;
        // A plan-cache clear means the next plan will have a new capture call — reset
        // the capture-sync guard so the pre-capture VARIABLE sync fires again.
        variablesSyncedBeforeCapture = false;

        if (nodeOutputsClosed > 0) {
            log.debug("Session cache invalidation closed {} node output buffers", nodeOutputsClosed);
        }
    }

    public void setArrayUseTracker(AbstractDependencyTracker<SDValue, Dep> tracker) {
        arrayUseTracker = tracker;
    }

    public Map<String,OpContext> getOpContexts() {
        return opContexts;
    }

    private Map<String,OpContext> opContexts() {
        return opContexts;
    }

    private IdentityHashMap<DataBuffer, Boolean> snapshotProtectedBuffersForCleanup() {
        IdentityHashMap<DataBuffer, Boolean> snapshot = new IdentityHashMap<>();
        snapshot.putAll(externalPlaceholderBuffers);
        for (SDVariable variable : sameDiff.variables()) {
            if (variable == null) {
                continue;
            }
            VariableType type = variable.getVariableType();
            if (type != VariableType.CONSTANT && type != VariableType.VARIABLE) {
                continue;
            }

            for (INDArray arr : sameDiff.peekAllArrsForVarName(variable.name())) {
                if (arr != null && !arr.wasClosed() && arr.data() != null) {
                    snapshot.put(arr.data(), Boolean.TRUE);
                }
            }
        }
        // Include DataBuffers captured by the executor at compile time.
        // These may no longer be reachable via sameDiff.variables() if a constant's
        // array was swapped during execution (associateArrayWithVariable).
        DynamicShapePlanExecutor exec = dynamicShapePlanExecutor;
        if (exec != null) {
            IdentityHashMap<DataBuffer, Boolean> execProtected = exec.getProtectedConstantBuffers();
            if (execProtected != null) {
                snapshot.putAll(execProtected);
            }
            // A frozen executor may own multiple pinned shape plans at once (for example VLM
            // prefill and decode). The inactive plan's inputs are not present in this call's
            // placeholder map, but its captured native pointers remain live until the executor
            // releases that plan pin.
            exec.collectRetainedExternalInputBuffers(snapshot);
        }
        return snapshot;
    }

    private int closeNodeValueOutputBuffers() {
        IdentityHashMap<DataBuffer, Boolean> protectedBuffers = snapshotProtectedBuffersForCleanup();
        return bufferLifecycleManager.closeNodeValueOutputBuffers(nodeValueOutputs, protectedBuffers);
    }

    /**
     * Close all pooled OpContexts and clear accumulated session-local state.
     * Must be called during resetSession() to prevent stale native pointers
     * from being reused in subsequent sessions.
     */
    public void closePooledResources() {
        // Release CUDA graphs, replay workspaces, and native cache leases before any
        // Java/native context or cached buffer that those plans may reference.
        boolean planExecutorClosed = closeDynamicShapePlanExecutor();

        Map<String, OpContext> activeContexts = opContexts;
        int activeClosed = 0;
        RuntimeException contextCloseFailure = null;
        for (Map.Entry<String, OpContext> entry : new ArrayList<>(activeContexts.entrySet())) {
            OpContext ctx = entry.getValue();
            if (ctx != null) {
                try {
                    ctx.close();
                    activeClosed++;
                    activeContexts.remove(entry.getKey(), ctx);
                } catch (Exception e) {
                    IllegalStateException one = new IllegalStateException(
                            "Failed to close active OpContext '" + entry.getKey() + "'", e);
                    if (contextCloseFailure == null) contextCloseFailure = one;
                    else contextCloseFailure.addSuppressed(one);
                }
            }
        }

        // Close pooled OpContexts that were returned via purge() during execution.
        // These hold live native pointers that become stale after session reset.
        Deque<OpContext> pool = opContextPool;
        int pooledClosed = 0;
        for (OpContext ctx : new ArrayList<>(pool)) {
            if (ctx != null) {
                try {
                    ctx.close();
                    pooledClosed++;
                    pool.remove(ctx);
                } catch (Exception e) {
                    IllegalStateException one = new IllegalStateException(
                            "Failed to close pooled OpContext", e);
                    if (contextCloseFailure == null) contextCloseFailure = one;
                    else contextCloseFailure.addSuppressed(one);
                }
            }
        }
        if (contextCloseFailure != null) throw contextCloseFailure;

        // Clear freed arrays tracker to avoid stale entries
        freedArrayIds.clear();

        // Clear dependency tracking and live buffer refs held by this thread's last execution.
        arrayUseTracker.clear();
        liveDataBufferRefs().clear();

        // Clear output shape and array caches
        outputShapeCache.clear();
        outputArrayCache.clear();

        // Executor and contexts have closed successfully, including all inactive pins.
        // Failed/no-op closes remain owned so a subsequent teardown can retry them.
        castPlaceholdersUntilTeardown.clear();
        placeholderStaging.clear();
        closeCastPlaceholderCopies(new ArrayList<>(pendingCastPlaceholderCloses));
        // Reset DSP step counter so the next session starts with immediate trim
        dspStepCount = 0;
        // Reset variable sync flag — weights may have changed between sessions
        variablesSyncedToDevice = false;
        // Reset capture-sync guard — a new session will have a new capture call
        variablesSyncedBeforeCapture = false;

        // Session-local caches do not survive resetSession(): a new session instance will be
        // created on the next output() call and can retrieve any reusable DynamicShapePlan
        // from SameDiff's model-level cache.
        cachedConstVarValues = null;
        cachedInputsList = null;
        currentExecutionDAG = null;
        dynamicShapePlan = null;
        dagCache.clear();

        externalPlaceholderBuffers.clear();

        // The latest outputs went to the caller of output(), which owns them. Closing them
        // here freed arrays that callers were still using after resetSession(), close(),
        // clearAllCaches() or a factory rebind.
        latestRequestedOutputs.clear();
        liveDataBufferRefs.clear();

        // Sync streams and trim pool to release freed memory back to the driver.
        try {
            NativeOps nativeOps = NativeOpsHolder.getInstance().getDeviceNativeOps();
            int nDevices = Nd4j.getAffinityManager().getNumberOfDevices();
            Nd4j.getExecutioner().commit();
            for (int d = 0; d < nDevices; d++) {
                nativeOps.trimMemoryPoolOnStream(d, null);
            }
        } catch (Exception e) {
            log.debug("Pool trim during closePooledResources failed: {}", e.getMessage());
        }

        if (activeClosed > 0 || pooledClosed > 0 || planExecutorClosed) {
            log.info("Session cleanup closed activeCtx={}, pooledCtx={}, planExecutor={}",
                    activeClosed, pooledClosed, planExecutorClosed);
        }
    }

    /**
     * Flush the array cache, freeing all cached intermediate arrays.
     * Call this between phases (e.g., after prefill, before decode) to release
     * large cached arrays that are no longer needed. The cache will refill with
     * appropriately-sized arrays for the new phase.
     *
     * @param protectedBuffers DataBuffers to skip (e.g., static KV buffers).
     *                         May be null if no protection is needed.
     */
    public void flushArrayCache(IdentityHashMap<DataBuffer, Boolean> protectedBuffers) {
        bufferLifecycleManager.flushArrayCache(mmgr, protectedBuffers);
    }

    public InferenceSession(@NonNull SameDiff sameDiff) {
        super(sameDiff);
        mmgr = new ArrayCacheMemoryMgr();
    }

    /**
     * Create an InferenceSession with a custom SessionMemMgr.
     * Use {@link org.nd4j.autodiff.samediff.internal.memory.WorkspaceSessionMemMgr}
     * for workspace-backed memory management during inference.
     *
     * @param sameDiff the SameDiff instance
     * @param memMgr   the memory manager to use for allocations
     */
    public InferenceSession(@NonNull SameDiff sameDiff, @NonNull SessionMemMgr memMgr) {
        super(sameDiff);
        mmgr = memMgr;
    }


    @Override
    @SneakyThrows
    public ExecutionResult output(@NonNull List<String> variables,
                                  Map<String, INDArray> placeholderValues,
                                  Map<String, SDValue> otherPlaceHolderValues,
                                  MultiDataSet batch,
                                  Collection<String> requiredActivations,
                                  List<Listener> listeners, At at) {

        // Clear freed arrays tracking from previous execution
        freedArrays().clear();
        latestRequestedOutputs.clear();

        // Clear and repopulate externally-provided placeholder DataBuffers.
        // Without clearing, this map accumulates references to DataBuffers from ALL previous
        // output() calls (e.g., 5 draft model steps per speculative decode round), preventing
        // GC of closed DataBuffer objects and causing Java heap growth.
        externalPlaceholderBuffers.clear();
        if (placeholderValues != null) {
            for (Map.Entry<String, INDArray> phEntry : placeholderValues.entrySet()) {
                INDArray arr = phEntry.getValue();
                if (arr != null && !arr.wasClosed() && arr.data() != null) {
                    externalPlaceholderBuffers.put(arr.data(), Boolean.TRUE);
                }
            }
        }

        if (TIMING_ENABLED) resetTimingCounters();

        log.debug("Executing forward pass for {} variables", variables.size());

        Map<String, SDValue> filteredResults = null;
        boolean dspHandledExecution = false;
        try {
            // Prepare all required outputs
            Set<String> allRequired = new LinkedHashSet<>(variables);
            if (requiredActivations != null) {
                allRequired.addAll(requiredActivations);
            }

            // Build corrected DAG with caching (replaces broken initSubgraph)
            long t0 = TIMING_ENABLED ? System.nanoTime() : 0;
            ForwardExecutionDAG dag = dagCache.getOrCompute(allRequired, () -> {
                ForwardExecutionDAGBuilder builder = new ForwardExecutionDAGBuilder(sameDiff);
                return builder.buildForwardDAG(allRequired);
            });
            if (TIMING_ENABLED) timing.dagLookupNs = System.nanoTime() - t0;

            // Debug: Print execution plan when debug mode is enabled
            if (Nd4j.getEnvironment().isDebug()) {
                List<ExecutionNode> execOrder = dag.getFrameAwareExecutionOrder();
                StringBuilder sb = new StringBuilder();
                sb.append("\n╔══════════════════════════════════════════════════════════════════════════════╗\n");
                sb.append("║                    SAMEDIFF EXECUTION PLAN (DEBUG MODE)                      ║\n");
                sb.append("╠══════════════════════════════════════════════════════════════════════════════╣\n");
                sb.append("║ Requested Outputs: ").append(variables).append("\n");
                sb.append("║ Total Operations: ").append(execOrder.size()).append("\n");
                sb.append("╠══════════════════════════════════════════════════════════════════════════════╣\n");

                // List all placeholders with their shapes/types
                sb.append("║ PLACEHOLDERS:\n");
                Set<String> placeholders = dag.getRequiredPlaceholders();
                if (placeholders.isEmpty()) {
                    sb.append("║   (none)\n");
                } else {
                    for (String ph : placeholders) {
                        SDVariable var = sameDiff.getVariable(ph);
                        sb.append("║   • ").append(ph);
                        if (var != null) {
                            sb.append(" : dtype=").append(var.dataType());
                            if (var.getShape() != null) {
                                sb.append(", shape=").append(formatShape(var.getShape()));
                            }
                        }
                        sb.append("\n");
                    }
                }

                // List all constants
                sb.append("╠──────────────────────────────────────────────────────────────────────────────╣\n");
                sb.append("║ CONSTANTS:\n");
                Set<String> constants = dag.getConstants();
                if (constants.isEmpty()) {
                    sb.append("║   (none)\n");
                } else {
                    for (String c : constants) {
                        SDVariable var = sameDiff.getVariable(c);
                        sb.append("║   • ").append(c);
                        if (var != null) {
                            sb.append(" : dtype=").append(var.dataType());
                            if (var.getShape() != null) {
                                sb.append(", shape=").append(formatShape(var.getShape()));
                            }
                        }
                        sb.append("\n");
                    }
                }

                // List all trainable variables
                sb.append("╠──────────────────────────────────────────────────────────────────────────────╣\n");
                sb.append("║ TRAINABLE VARIABLES:\n");
                Set<String> trainableVars = dag.getVariables();
                if (trainableVars.isEmpty()) {
                    sb.append("║   (none)\n");
                } else {
                    for (String v : trainableVars) {
                        SDVariable var = sameDiff.getVariable(v);
                        sb.append("║   • ").append(v);
                        if (var != null) {
                            sb.append(" : dtype=").append(var.dataType());
                            if (var.getShape() != null) {
                                sb.append(", shape=").append(formatShape(var.getShape()));
                            }
                        }
                        sb.append("\n");
                    }
                }

                // List all graph variables
                sb.append("╠──────────────────────────────────────────────────────────────────────────────╣\n");
                sb.append("║ ALL GRAPH VARIABLES (").append(sameDiff.getVariables().size()).append(" total):\n");
                for (String varName : sameDiff.getVariables().keySet()) {
                    SDVariable var = sameDiff.getVariable(varName);
                    if (var != null) {
                        sb.append("║   • ").append(String.format("%-30s", var.name()));
                        sb.append(" [").append(String.format("%-11s", var.getVariableType())).append("] ");
                        sb.append("dtype=").append(var.dataType());
                        if (var.getShape() != null) {
                            sb.append(", shape=").append(formatShape(var.getShape()));
                        }
                        sb.append("\n");
                    }
                }

                // Execution order with full details
                sb.append("╠══════════════════════════════════════════════════════════════════════════════╣\n");
                sb.append("║ EXECUTION ORDER (").append(execOrder.size()).append(" nodes):\n");
                sb.append("╠──────────────────────────────────────────────────────────────────────────────╣\n");

                int opIndex = 0;
                for (ExecutionNode node : execOrder) {
                    SameDiffOp sdOp = sameDiff.getOps().get(node.getOperationName());
                    DifferentialFunction op = sdOp != null ? sdOp.getOp() : null;
                    String opType = op != null ? op.opName() : "?";
                    String opClass = op != null ? op.getClass().getSimpleName() : "?";

                    sb.append("║ ").append(String.format("%4d", opIndex++)).append(". ");
                    sb.append(node.getOperationName()).append("\n");
                    sb.append("║       Type: ").append(opType).append(" (").append(opClass).append(")\n");
                    sb.append("║       NodeType: ").append(node.getNodeType()).append("\n");

                    // Show inputs with variable info
                    List<String> inputs = node.getInputVariables();
                    if (!inputs.isEmpty()) {
                        sb.append("║       Inputs:\n");
                        for (int i = 0; i < inputs.size(); i++) {
                            String inputName = inputs.get(i);
                            SDVariable inputVar = sameDiff.getVariable(inputName);
                            sb.append("║         [").append(i).append("] ").append(inputName);
                            if (inputVar != null) {
                                sb.append(" : ").append(inputVar.getVariableType());
                                sb.append(", dtype=").append(inputVar.dataType());
                                if (inputVar.getShape() != null) {
                                    sb.append(", shape=").append(formatShape(inputVar.getShape()));
                                }
                            }
                            sb.append("\n");
                        }
                    }

                    // Show outputs with variable info
                    List<String> outputs = node.getOutputVariables();
                    if (!outputs.isEmpty()) {
                        sb.append("║       Outputs:\n");
                        for (int i = 0; i < outputs.size(); i++) {
                            String outputName = outputs.get(i);
                            SDVariable outputVar = sameDiff.getVariable(outputName);
                            sb.append("║         [").append(i).append("] ").append(outputName);
                            if (outputVar != null) {
                                sb.append(" : ").append(outputVar.getVariableType());
                                sb.append(", dtype=").append(outputVar.dataType());
                                if (outputVar.getShape() != null) {
                                    sb.append(", shape=").append(formatShape(outputVar.getShape()));
                                }
                            }
                            sb.append("\n");
                        }
                    }

                    // Show dependencies
                    Set<String> deps = node.getDependsOnOperations();
                    if (deps != null && !deps.isEmpty()) {
                        sb.append("║       DependsOn: ").append(deps).append("\n");
                    }

                    sb.append("║\n");
                }
                sb.append("╚══════════════════════════════════════════════════════════════════════════════╝\n");
                log.debug(sb.toString());
            }

            // Enter memory manager scope before any allocations
            mmgr.scopeIn();

            // ---- DynamicShapePlan fast path ----
            // Check DSP BEFORE preprocessPlaceholders to avoid iterating all variables
            // (6000+ in large models) when DSP will handle execution. DSP resolves
            // external inputs directly and doesn't use arrayUseTracker.
            if (DYNAMIC_SHAPE_PLAN_ENABLED &&
                (otherPlaceHolderValues == null || otherPlaceHolderValues.isEmpty())) {
                try {
                    // Lightweight type casting: cast mismatched placeholder dtypes without
                    // the full preprocessPlaceholders overhead (arrayUseTracker iteration).
                    Map<String, INDArray> dspPlaceholders = castPlaceholderTypes(placeholderValues);
                    // When listeners are active, augment allRequired with all op output variables
                    // so that DSP returns intermediate arrays. This enables activationAvailable
                    // callbacks for every executed op, matching the standard execution path.
                    // Gated on listeners being present to avoid performance cost in production.
                    Set<String> dspAllRequired = allRequired;
                    boolean listenerNeedsEveryOutput = listeners != null
                            && listeners.stream().anyMatch(Listener::requiresAllActivations);
                    if (listenerNeedsEveryOutput) {
                        dspAllRequired = new LinkedHashSet<>(allRequired);
                        List<ExecutionNode> dagExecOrder = dag.getExecutionOrder();
                        for (ExecutionNode node : dagExecOrder) {
                            if (node.getNodeType() == ExecutionNode.ExecutionNodeType.STANDARD_OP
                                    || node.getNodeType() == ExecutionNode.ExecutionNodeType.MULTI_OUTPUT_OP) {
                                List<String> nodeOutputs = node.getOutputVariables();
                                if (nodeOutputs != null) {
                                    dspAllRequired.addAll(nodeOutputs);
                                }
                            }
                        }
                    }
                    Map<String, SDValue> dynamicPlanResults = executeDynamicShapePlanBased(
                            dag, dspPlaceholders, dspAllRequired, variables);
                    if (dynamicPlanResults == null) {
                        releaseUnretainedPlaceholderCopies(Collections.emptyMap());
                    }
                    if (dynamicPlanResults != null) {
                        log.debug("[EXEC-PATH] DSP path succeeded for {} outputs", dynamicPlanResults.size());
                        filteredResults = dynamicPlanResults;
                        dspHandledExecution = true;
                        dspStepCount++;

                        // Check if shapes are frozen (steady-state decode with CUDA graph replay).
                        // When frozen, the C++ fast path already does cudaStreamSynchronize before
                        // graph launch, so outputs are ready when executeDynamicShapePlan() returns.
                        // We can skip commit() and make trim periodic to save ~2-5ms/step.
                        DynamicShapePlanExecutor dspExec = dynamicShapePlanExecutor;
                        boolean frozen = dspExec != null && dspExec.isShapesFrozen();

                        // Periodically trim the device memory pool to reclaim freed memory.
                        // Only a backend with device memory has such a pool (isCPU() is
                        // !dspHasDeviceMemory()). On a host-only build trimMemoryPool is the
                        // explicit host-allocator purge, malloc_trim(0) over the whole process
                        // heap: run here it cost 21% of an eager 768-element add (the heap walk
                        // plus madvise, then page faults re-touching the trimmed pages) and
                        // reclaimed nothing a steady loop does not reallocate. Explicit purge
                        // points (session close, test teardown, post-import) keep calling it.
                        if ((dspStepCount % TRIM_INTERVAL == 0 || dspStepCount <= 2)
                                && !Nd4j.getEnvironment().isCPU()) {
                            Nd4j.getExecutioner().commit();
                            NativeOps trimOps = NativeOpsHolder.getInstance().getDeviceNativeOps();
                            int nDevicesTrim = Nd4j.getAffinityManager().getNumberOfDevices();
                            for (int d = 0; d < nDevicesTrim; d++) {
                                trimOps.trimMemoryPool(d);
                            }
                        }

                        log.debug("DynamicShapePlan-based execution completed successfully");
                        // Do NOT call mmgr.scopeOut() here. The finally block closes the
                        // workspace scope; closing it here would make detach() below fail with
                        // "leaked workspace pointer" because the workspace is no longer active.
                        // Detach once, in place, while the scope is still active: the getArr()
                        // map, the listeners and the returned map all take their arrays from
                        // filteredResults, so the finally block then finds nothing attached.
                        // Detaching a separate returned map instead copied every output twice.
                        if (mmgr.isWorkspaceBacked()) {
                            detachWorkspaceBackedValues(filteredResults);
                        }
                        // Populate latestRequestedOutputs so that subsequent getArr() calls
                        // on ARRAY-type output variables can find the computed values.
                        // Without this, sd.outputAll() succeeds but variable.getArr() returns null.
                        latestRequestedOutputs.putAll(filteredResults);

                        // Fire listener callbacks after DSP execution.
                        // DSP executes the entire plan natively as a single unit. We iterate
                        // all STANDARD_OP nodes in the DAG (in topological order) and fire
                        // preOpExecution, opExecution, and activationAvailable for each op.
                        // This mirrors the per-op callback sequence from the standard path so
                        // that listeners such as ProfilingListener see every executed op.
                        if (listeners != null && !listeners.isEmpty() && at != null && at.operation() != null) {
                            List<ExecutionNode> execOrder = dag.getExecutionOrder();
                            for (ExecutionNode node : execOrder) {
                                if (node.getNodeType() != ExecutionNode.ExecutionNodeType.STANDARD_OP
                                        && node.getNodeType() != ExecutionNode.ExecutionNodeType.CONTROL_FLOW_OP
                                        && node.getNodeType() != ExecutionNode.ExecutionNodeType.MULTI_OUTPUT_OP) {
                                    continue;
                                }
                                SameDiffOp sdOp = sameDiff.getOps().get(node.getOperationName());
                                if (sdOp == null) {
                                    continue;
                                }
                                // Collect output arrays for this op from filteredResults.
                                // Intermediate ops whose outputs are not in filteredResults will
                                // have null entries — this is acceptable per the Listener contract.
                                List<String> outVars = node.getOutputVariables();
                                INDArray[] outputArrays = new INDArray[outVars != null ? outVars.size() : 0];
                                if (outVars != null) {
                                    for (int oi = 0; oi < outVars.size(); oi++) {
                                        SDValue val = filteredResults.get(outVars.get(oi));
                                        if (val != null && val.getSdValueType() == SDValueType.TENSOR) {
                                            outputArrays[oi] = val.getTensorValue();
                                        }
                                    }
                                }
                                for (Listener l : listeners) {
                                    if (l.isActive(at.operation())) {
                                        l.preOpExecution(sameDiff, at, sdOp, null);
                                        l.opExecution(sameDiff, at, batch, sdOp, null, outputArrays);
                                        // Fire activationAvailable for each output variable that
                                        // has a result array (requested outputs and allRequired vars).
                                        if (outVars != null) {
                                            for (int oi = 0; oi < outVars.size(); oi++) {
                                                if (outputArrays[oi] != null) {
                                                    l.activationAvailable(sameDiff, at, batch, sdOp, outVars.get(oi), outputArrays[oi]);
                                                }
                                            }
                                        }
                                    }
                                }
                            }

                        }

                        // Filter DSP results to only include the originally requested output variables.
                        // Both allRequired and dspAllRequired may contain listener-required variables
                        // (requiredActivations) and intermediate op outputs added for listener callbacks.
                        // These must NOT appear in the returned ExecutionResult — callers like
                        // stackOutputs() would include them in the output map, breaking assertions like
                        // assertEquals(1, m.size()) in listener tests.
                        // The non-DSP path (lines below) filters to `variables` for the same reason.
                        Map<String, SDValue> returnableResults = new LinkedHashMap<>();
                        for (String requestedVar : variables) {
                            SDValue val = filteredResults.get(requestedVar);
                            if (val != null) {
                                returnableResults.put(requestedVar, val);
                            }
                        }
                        return ExecutionResult.builder().valueOutputs(returnableResults).build();
                    }
                } catch (Error e) {
                    consumeNativeErrorAfterFailure(e);
                    releaseUnretainedPlaceholderCopiesAfterFailure(e);
                    throw e;
                } catch (IllegalArgumentException e) {
                    // The caller's arguments (a placeholder without an array, for one), not an
                    // executor fault: reported as the standard path reports it.
                    releaseUnretainedPlaceholderCopiesAfterFailure(e);
                    throw e;
                } catch (DeviceOutOfMemoryException e) {
                    // A device cannot hold what the plan places on it (native checked before
                    // allocating): the caller's capacity configuration, not an executor fault, so it
                    // reaches the caller as native reported it.
                    consumeNativeErrorAfterFailure(e);
                    releaseUnretainedPlaceholderCopiesAfterFailure(e);
                    throw e;
                } catch (Exception e) {
                    consumeNativeErrorAfterFailure(e);
                    releaseUnretainedPlaceholderCopiesAfterFailure(e);
                    log.error("DynamicShapePlan-based execution failed — no fallback allowed: {}", e.getMessage());
                    throw new RuntimeException("DSP execution failed. No fallback to standard path. " +
                            "Fix the DSP executor. Error: " + e.getMessage(), e);
                }
            }

            // Preprocess placeholders using existing logic (needed for standard path)
            Map<String, INDArray> processedPlaceholders = preprocessPlaceholders(placeholderValues, at);

            log.info("[EXEC-PATH] Falling through to standard executeOperations (DSP_ENABLED={})",
                    DYNAMIC_SHAPE_PLAN_ENABLED);
            // Reset growth factor to 1.0 but keep cache ENABLED.
            // The DSP side effect enables cache + growth factor 1.1x before checking if plan exists.
            // Growth factor > 1.0 creates oversized buffers (output arrays become views) and
            // Growth factor is now scoped to DSP execution via withGrowthFactor() in
            // executeDynamicShapePlanBased(). No need to reset here — the scope auto-restores.
            // IMPORTANT: Do NOT disable the cache here. The cache prevents premature DataBuffer
            // close in the standard executeOperations path — the no-cache cleanup aggressively
            // closes DataBuffers of intermediate variables, which destroys shared buffers for
            // view-producing ops (reshape_no_copy, permute, etc.).
            Map<String, SDValue> processedOtherPlaceholders = preprocessValuePlaceholders(otherPlaceHolderValues, at);
            // Execute with corrected ordering
            long tExec0 = TIMING_ENABLED ? System.nanoTime() : 0;
            Map<String, SDValue> results = executeOperations(dag, processedPlaceholders,
                    processedOtherPlaceholders, allRequired, listeners, at, batch);
            if (TIMING_ENABLED) timing.execLoopNs = System.nanoTime() - tExec0;

            // No stream drain before handing out results: a host read waits for that buffer's writer, and
            // a consumer on another stream joins the writer's event when it prepares the buffer.

            // Post-process results using existing logic
            Map<String, SDValue> finalResults = postProcessOutputValues(results);

            // Return only requested variables
            filteredResults = new HashMap<>();
            for (String var : variables) {
                if (finalResults.containsKey(var)) {
                    SDValue val = finalResults.get(var);
                    filteredResults.put(var, val);
                }
            }

            // Debug: Print execution summary
            if (Nd4j.getEnvironment().isDebug()) {
                StringBuilder sb = new StringBuilder();
                sb.append("\n╔══════════════════════════════════════════════════════════════════╗\n");
                sb.append("║              EXECUTION COMPLETE - RESULTS SUMMARY                ║\n");
                sb.append("╠══════════════════════════════════════════════════════════════════╣\n");
                sb.append("║ Total Results: ").append(filteredResults.size()).append("\n");
                for (Map.Entry<String, SDValue> entry : filteredResults.entrySet()) {
                    sb.append("║   ").append(entry.getKey()).append(": ");
                    SDValue val = entry.getValue();
                    if (val == null) {
                        sb.append("null");
                    } else if (val.getSdValueType() == SDValueType.TENSOR) {
                        INDArray arr = val.getTensorValue();
                        if (arr != null) {
                            sb.append("shape=").append(formatShape(arr.shape()))
                              .append(", dtype=").append(arr.dataType());
                        } else {
                            sb.append("null tensor");
                        }
                    } else {
                        sb.append(val.getSdValueType());
                    }
                    sb.append("\n");
                }
                sb.append("╚══════════════════════════════════════════════════════════════════╝\n");
                log.debug(sb.toString());
            }

            // Mark output dependencies as satisfied so buffers can be released before clearing tracker
            for (String outputVar : variables) {
                arrayUseTracker().markSatisfied(new ReqOutputDep(outputVar), true);
            }

            // Release any arrays that became releasable (will NOT release outputs we're returning)
            if (arrayUseTracker().hasNewAllSatisfied()) {
                arrayUseTracker().getNewAllSatisfiedList(); // Just pop them off the queue
            }

            // Clear array use tracker to prevent stale dependencies from accumulating
            arrayUseTracker().clear();
        } finally {
            long tCleanup0 = TIMING_ENABLED ? System.nanoTime() : 0;
            // Close any remaining OpContext instances.
            // Skip when DSP handled execution: DSP manages its own OpContext pool
            // and the standard session's opContexts map is empty.
            if (!dspHandledExecution) {
                try {
                    for (Map.Entry<String, OpContext> entry : opContexts().entrySet()) {
                        OpContext ctx = entry.getValue();
                        if (ctx != null) {
                            try {
                                ctx.close();
                            } catch (Exception e) {
                                log.warn("Error closing OpContext: {}", e.getMessage());
                            }
                        }
                    }
                } catch (Exception e) {
                    log.warn("Error iterating OpContexts for cleanup: {}", e.getMessage());
                } finally {
                    opContexts().clear();
                }
            }

            // Detach workspace-backed output arrays BEFORE scopeOut resets the workspace.
            // Views and workspace-backed arrays become invalid when the workspace cycles.
            if (mmgr.isWorkspaceBacked() && filteredResults != null) {
                detachWorkspaceBackedValues(filteredResults);
            }

            // Exit memory manager scope to release/recycle cached arrays
            if (mmgr != null) {
                try {
                    mmgr.scopeOut();
                } catch (Exception e) {
                    log.warn("Error in memory manager scope out: {}", e.getMessage());
                }
            }

            // TAD packs accumulate during operation execution and MUST be cleared after EVERY inference.
            // Skip when DSP handled execution: DSP manages its own memory lifecycle and the
            // synchronized JNI call adds ~10-50ms overhead per token.
            //
            // ALSO skip while ANY native plan cache process-wide holds a plan that reached the
            // frozen phase (DynamicShapePlanExecutor.hasFrozenPlans() == true), whether or not
            // the executor that froze it is still open. In frozen/replaying
            // mode the C++ kernel-arg tables bake raw TAD offset device pointers directly from
            // ConstantTadHelper. Calling clearTADCache() here frees those device buffers via
            // CudaPointerDeallocator, making the baked CUDA-graph kernel args dangling.
            // The next cudaGraphLaunch then reads freed/recycled memory → CUDA error 700.
            // This races even when the DSP session that did the capture is a DIFFERENT SameDiff
            // instance from the one whose close() triggers this path (e.g. a reference SD in a
            // test loop). The TAD cache is process-global; it must survive for the lifetime of
            // any captured CUDA graph. The cache is bounded (one entry per unique TAD descriptor)
            // so deferring the clear is not a leak.
            if (!dspHandledExecution && !DynamicShapePlanExecutor.hasFrozenPlans()) {
                Nd4j.clearTADCache();
            }

            // Note: nodeValueOutputs is intentionally NOT cleared or closed here.
            // Closing arrays causes double-free crashes because native data buffers
            // are shared across multiple INDArray objects (views, reshapes). Even clearing
            // without closing causes GC-triggered JavaCPP deallocation to hit freed buffers.
            // Memory reclamation between output() calls relies on executeOperations()
            // closing an ArrayCacheMemoryMgr's cache, on the mmgr.scopeOut() above recycling
            // a workspace-backed manager, and on the arrayUseTracker releasing intermediate
            // arrays during execution.

            if (TIMING_ENABLED) {
                timing.cleanupNs = System.nanoTime() - tCleanup0;
                printTimingSummary();
            }
            log.debug("CLEANUP: all phases complete");
        }

        latestRequestedOutputs.putAll(filteredResults);
        return ExecutionResult.builder().valueOutputs(filteredResults).build();
    }

    @Override
    public boolean contains(String variable, String frame, int iteration, FrameIter parentFrameIter) {
        if (super.contains(variable, frame, iteration, parentFrameIter)) {
            return true;
        }

        return isLatestRequestedOutputLookup(frame, iteration, parentFrameIter)
                && latestRequestedOutputs.containsKey(variable);
    }

    @Override
    public SDValue get(String variable, String frame, int iteration, FrameIter parentFrameIter,
                       boolean enforceExistence) {
        SDValue out = super.get(variable, frame, iteration, parentFrameIter, false);
        if (out != null || super.contains(variable, frame, iteration, parentFrameIter)) {
            return out;
        }

        if (isLatestRequestedOutputLookup(frame, iteration, parentFrameIter)) {
            SDValue latest = latestRequestedOutputs.get(variable);
            if (latest != null || latestRequestedOutputs.containsKey(variable)) {
                return latest;
            }
        }

        if (enforceExistence) {
            Preconditions.checkNotNull(null,
                    "No output found for variable %s (frame %s, iteration %s)", variable, frame, iteration);
        }
        return null;
    }

    private boolean isLatestRequestedOutputLookup(String frame, int iteration, FrameIter parentFrameIter) {
        return OUTER_FRAME.equals(frame) && iteration == 0 && parentFrameIter == null;
    }


    private List<String> resolveRequestedOutputs(List<String> requestedOutputs) {
        if (requestedOutputs != null && !requestedOutputs.isEmpty()) {
            return requestedOutputs;
        }

        List<String> configuredOutputs = sameDiff.outputs();
        Preconditions.checkState(configuredOutputs != null && !configuredOutputs.isEmpty(),
                "No outputs were provided and SameDiff has no configured outputs");
        return configuredOutputs;
    }

    private DynamicShapePlan getOrCompileDynamicShapePlan(ForwardExecutionDAG dag,
                                                          List<String> requestedOutputs,
                                                          boolean allowCompile) {
        Set<String> outputSet = new LinkedHashSet<>(requestedOutputs);

        // Always check for an existing cached plan first, even when allowCompile=false.
        // An explicitly compiled plan must still be usable during subsequent output() calls.
        // Without this, the decode loop falls through to executeOperations (standard path)
        // which has different cleanup semantics and can close KV cache placeholder arrays.
        DynamicShapePlan plan = dynamicShapePlan;
        if (plan != null) {
            Set<String> existingOutputs = new LinkedHashSet<>(plan.getRequestedOutputs());
            if (!existingOutputs.equals(outputSet)) {
                plan = null;
            }
        }

        if (plan == null) {
            plan = sameDiff.getCachedDynamicShapePlan(outputSet);
            if (plan != null) {
                dynamicShapePlan = plan;
                return plan;
            }
        }

        if (plan != null) {
            dynamicShapePlan = plan;
            return plan;
        }

        // No cached plan — compile a new one only if allowed.
        if (!allowCompile) {
            return null;
        }

        log.debug("Compiling DynamicShapePlan for {} outputs", outputSet.size());
        plan = DynamicShapePlanCompiler.compile(sameDiff, dag, outputSet);
        if (plan == null) {
            log.debug("DynamicShapePlan compilation returned null");
            return null;
        }
        if (plan.isHasControlFlowOps()) {
            log.debug("DynamicShapePlan has control flow ops - native CF execution enabled");
        }

        plan.assignDevices(sameDiff.isForceMultiGpuSharding());
        sameDiff.cacheDynamicShapePlan(outputSet, plan);
        dynamicShapePlan = plan;
        return plan;
    }

    /**
     * Replace every workspace-attached array in {@code values} with a detached copy, in place.
     * Values that are already detached are left as they are, so a second pass copies nothing.
     */
    private static void detachWorkspaceBackedValues(Map<String, SDValue> values) {
        try (MemoryWorkspace ws = Nd4j.getMemoryManager().scopeOutOfWorkspaces()) {
            for (Map.Entry<String, SDValue> entry : values.entrySet()) {
                SDValue val = entry.getValue();
                if (val != null && val.getSdValueType() == SDValueType.TENSOR) {
                    INDArray arr = val.getTensorValue();
                    if (arr != null && arr.isAttached()) {
                        entry.setValue(SDValue.create(arr.detach()));
                    }
                } else if (val != null && val.getSdValueType() == SDValueType.LIST) {
                    List<INDArray> list = val.getListValue();
                    boolean needsDetach = false;
                    for (INDArray arr : list) {
                        if (arr != null && arr.isAttached()) {
                            needsDetach = true;
                            break;
                        }
                    }
                    if (needsDetach) {
                        List<INDArray> detached = new ArrayList<>(list.size());
                        for (INDArray arr : list) {
                            detached.add(arr != null && arr.isAttached() ? arr.detach() : arr);
                        }
                        entry.setValue(SDValue.create(detached));
                    }
                }
            }
        }
    }

    /**
     * Execute using DynamicShapePlan-based path: pre-compile graph wiring once, then execute
     * with flat array-indexed slots and per-slot shape cache. Handles dynamic shapes (e.g.,
     * growing KV cache in autoregressive generation).
     * Compilation is explicit unless SameDiff.dspAutoCompileEnabled is true.
     *
     * @return results as SDValue map, or null if DynamicShapePlan execution is not possible
     */
    protected Map<String, SDValue> executeDynamicShapePlanBased(ForwardExecutionDAG dag,
                                                               Map<String, INDArray> placeholderArrays,
                                                               Set<String> allRequired,
                                                               List<String> requestedOutputs) {
        // Once per inference call: a debug diagnostic, never an INFO write on the hot path.
        log.debug("DSP_ENTRY: requestedOutputs={}", requestedOutputs);
        // DynamicShapePlan is allocation-heavy: force-enable the ArrayCacheMemoryMgr cache
        // to reduce cudaMalloc churn for growing shapes (KV cache).
        // NOTE: Cache must be enabled before the plan check — it also prevents premature
        // DataBuffer close in the standard executeOperations path.
        // Growth factor is pinned to 1.0 (exact match) during DSP via withGrowthFactor;
        // any oversize allocation leaves a tail that nullify() cannot zero.
        if (mmgr instanceof ArrayCacheMemoryMgr) {
            ArrayCacheMemoryMgr.setEnableCache(true);
        }

        // Build the effective plan output list: merge allRequired + requestedOutputs so that
        // evaluation variables (e.g. "notRequiredForLoss") are included in the plan's
        // computation even when they are not in the caller's requestedOutputs.
        // allRequired is built by TrainingSession to include trainEvaluation variable names,
        // but requestedOutputs (finalEffectiveOutputVars) only contains grad vars + losses.
        // Without this merge, eval vars are never computed by the plan and their results
        // are absent from rawResults, so activationAvailable callbacks can't fire for them.
        List<String> planOutputs;
        if (allRequired != null && !allRequired.isEmpty()) {
            Set<String> planOutputSet = new LinkedHashSet<>(allRequired);
            if (requestedOutputs != null) {
                planOutputSet.addAll(requestedOutputs);
            }
            planOutputs = new ArrayList<>(planOutputSet);
        } else {
            planOutputs = requestedOutputs;
        }

        DynamicShapePlan plan = getOrCompileDynamicShapePlan(
                dag, planOutputs, sameDiff.isDspAutoCompileEnabled());
        if (plan == null) {
            log.info("DynamicShapePlan not available (auto-compile disabled or compilation unsupported), using standard path. isDspAutoCompileEnabled={}", sameDiff.isDspAutoCompileEnabled());
            // Do NOT disable the cache here. The caller's executeOperations() path depends on
            // the cache being enabled to prevent premature DataBuffer close of intermediate
            // variables. The no-cache cleanup path (cacheEnabled=false) aggressively calls
            // arr.close() on intermediate DataBuffers mid-execution and in postProcessOutputValues(),
            // which causes double-close corruption and wrong results in graphs with many
            // intermediate arrays (e.g. multi-head attention, BGE encoder).
            // The cache was enabled above and must remain enabled for executeOperations().
            return null;
        }

        // Get or create the executor owned by this per-thread InferenceSession.
        // The executor persists between output() calls on the same session, so the slot
        // array cache enables O(1) array reuse in autoregressive decode steps.
        DynamicShapePlanExecutor executor = getOrCreateDynamicShapePlanExecutor();

        // Propagate directOutputMode to the executor. This controls whether zeroCopyOutputCache
        // is used — only safe when the caller uses the returned references directly (outputDirect),
        // not when the caller dups them (output), which would leave the cache stale.
        executor.setDirectOutputMode(directOutputMode);
        executor.addMutableExternalInputs(dspMutableExternalInputNames());

        if (!executor.isNativePlanCompiled(plan)) {
            // Pass the SameDiff-configured mode explicitly so the native plan receives the
            // correct mode (e.g. SLOT_BY_SLOT) rather than relying on the system-property
            // fallback in resolveRequestedGraphExecutionMode(null).
            executor.compileNativePlan(plan, sameDiff.getGraphExecutionMode(),
                    sameDiff.isDspFallbackToAutoIfTritonUnavailable());
        }

        // Mark SOURCE_PLACEHOLDER external inputs as mutable so the C++ plan allocates
        // staging buffers for them.
        //
        // PLACEHOLDER: required for CUDA graph replay correctness — callers pass new
        //   INDArray objects per call (e.g. VLM vision encoder per-frame inputs, the
        //   per-step autoregressive decode token), which may be allocated at different
        //   GPU addresses or closed between calls. Without staging buffers, the CUDA graph
        //   has stale device pointers baked into graph nodes, causing CUDA error 700
        //   (illegal memory access) on replay. The staging buffer D2D-copies the caller's
        //   array into a plan-owned buffer with a stable address, so closing the caller's
        //   array is safe.
        //
        // SOURCE_VARIABLE (model weights) are deliberately NOT auto-marked here. During
        // inference, weights are constants; marking every weight variable makes
        // computeSlotVariableDependency() treat all dependent slots as variable-dependent,
        // PREVENTING detectFrozenConstants() from freezing them and forcing D2D staging
        // copies that corrupt the CUDA graph's baked-in addresses — the autoregressive
        // decode then replays a stale token and repeats it (TestNativeDecodeLoopRegression
        // freeze at step 4). See the matching note in NativePlanCompiler.cpp. Variables
        // that genuinely change between calls are marked only through explicit paths:
        // TrainingSession via dspMutableExternalInputNames() and callers that report
        // SameDiff in-place mutations via markDynamicShapePlanInputsMutable().
        {
            String[] extKeys = plan.getExternalInputKeys();
            byte[] extSourceTypes = plan.getExternalInputSourceTypes();
            if (extKeys != null && extSourceTypes != null && extKeys.length > 0) {
                Set<String> mutableSameDiffInputs = sameDiff.getDynamicShapePlanMutableInputs();
                List<String> mutableInputNames = new ArrayList<>();
                for (int i = 0; i < extKeys.length && i < extSourceTypes.length; i++) {
                    if (extSourceTypes[i] == DynamicShapeSlot.SOURCE_PLACEHOLDER
                            || mutableSameDiffInputs.contains(extKeys[i])) {
                        mutableInputNames.add(extKeys[i]);
                    }
                }
                if (!mutableInputNames.isEmpty()) {
                    executor.addMutableExternalInputs(mutableInputNames);
                }
            }
        }

        // DSP replay executes a fixed plan with known shapes, so exact-match allocation has
        // no amortization cost. A >1.0 growth factor creates a gap between logical length
        // and allocated bytes that nullify() (which zeros logical bytes only) cannot cover,
        // leaving stale tail data visible to any op that writes fewer bytes than allocated.
        // Sync VARIABLE-type inputs to device once, before the first execution, so their
        // device copies exist before the plan's first prepare.
        //
        // Skip on subsequent calls: after the first sync, model weights are on-device and
        // never modified during inference. For large models (thousands of weights), even
        // no-op syncToDevice() calls add ~5-15ms of JNI overhead per decoder.output() call.
        // In-place host writes to a variable between calls (GradCheckUtil putScalar) do NOT
        // rely on this block: the native execute() prepare H2D-syncs every external input
        // whose device copy is not actual, and the caller marks such variables mutable
        // (markDynamicShapePlanInputsMutable, applied above) so no slot derived from them
        // is frozen as a constant.
        if (!variablesSyncedToDevice) {
            syncVariablesOnResidentDevices();
            variablesSyncedToDevice = true;
        }

        // CUDA-graph capture-time VARIABLE sync (capture-entry gate).
        //
        // When the DSP plan transitions SLOT_BY_SLOT → SHAPES_FROZEN, C++ calls
        // cudaStreamBeginCapture on the FIRST frozen execution ("the capture call").
        // Any VARIABLE (model weight) whose device buffer has not been synced before
        // cudaStreamBeginCapture will have its stale/uninitialised device value baked
        // permanently into the CUDA graph — every subsequent replay reads 0.0 and
        // produces wrong outputs (e.g. sigmoid-cross-entropy score → 0.0).
        //
        // Sync each variable on its OWN resident device (never via var.getArr() +
        // caller-device syncToDevice, which would replicate or migrate GPU-1 weights
        // and STATE_HOME KV caches back to GPU 0).
        if (executor.isShapesFrozen() && (!variablesSyncedBeforeCapture || executor.getFrozenExecutionCount() == 0)) {
            log.debug("DSP_CAPTURE_SYNC: plan entered SHAPES_FROZEN — syncing all resident VARIABLE " +
                    "arrays on their owning devices before graph capture bakes their addresses");
            syncVariablesOnResidentDevices();
            variablesSyncedBeforeCapture = true;
        }

        Map<String, INDArray> rawResults;
        try (AutoCloseable gfScope = ArrayCacheMemoryMgr.withGrowthFactor(1.0)) {
            rawResults = executor.execute(plan, placeholderArrays);
        } catch (RuntimeException | Error e) {
            // A partial native rebind may still borrow both old and new materializations.
            // A later success on another handle must not reclaim these owners.
            castPlaceholdersUntilTeardown.addAll(pendingCastPlaceholderCloses);
            throw e;
        } catch (Exception e) {
            castPlaceholdersUntilTeardown.addAll(pendingCastPlaceholderCloses);
            throw new RuntimeException("DSP execution failed", e);
        }
        // Shared inference/training boundary: native execution and readback are complete.
        // Do this before debug reads, output wrapping, listeners or trimming can fail.
        releaseUnretainedPlaceholderCopies(rawResults);

        // Debug: log key output values for diagnosis. toStringFull() reads every small output
        // back to the host, so it must never run on the default (non-debug) execution path.
        if (rawResults != null && log.isDebugEnabled()) {
            for (Map.Entry<String, INDArray> e : rawResults.entrySet()) {
                INDArray v = e.getValue();
                if (v != null && v.length() <= 20) {
                    log.debug("DSP_RESULT: key={} shape={} dtype={} values={}", e.getKey(),
                            Arrays.toString(v.shape()), v.dataType(), v.toStringFull());
                }
            }
        }

        // Wrap results as SDValues.
        // Include ALL allRequired variables (not just requestedOutputs) so that
        // listener activationAvailable callbacks can fire for evaluation variables
        // that are required but not in requestedOutputs (e.g. trainEvaluation variables).
        Map<String, SDValue> sdResults = new LinkedHashMap<>();
        for (String outputName : requestedOutputs) {
            INDArray arr = rawResults.get(outputName);
            if (arr != null) {
                sdResults.put(outputName, SDValue.create(arr));
            }
        }
        // Also include allRequired variables that are not already in requestedOutputs
        if (allRequired != null) {
            for (String requiredName : allRequired) {
                if (!sdResults.containsKey(requiredName)) {
                    INDArray arr = rawResults.get(requiredName);
                    if (arr != null) {
                        sdResults.put(requiredName, SDValue.create(arr));
                    }
                }
            }
        }

        return sdResults;
    }

    private Map<String, SDValue> executeOperations(ForwardExecutionDAG dag,
                                                   Map<String, INDArray> placeholderValues,
                                                   Map<String, SDValue> otherPlaceholderValues,
                                                   Set<String> allRequired,
                                                   List<Listener> listeners,
                                                   At at,
                                                   MultiDataSet batch) {

        Map<String, SDValue> variableValues = new LinkedHashMap<>();
        Map<String, SDValue> results = new LinkedHashMap<>();
        Set<String> completedOps = new LinkedHashSet<>();

        // Reset live DataBuffer reference tracking for this execution pass.
        liveDataBufferRefs().clear();

        // Store DAG reference so sub-methods can look up variable consumers
        // for last-consumer-based liveness tracking without passing DAG through every call.
        currentExecutionDAG = dag;

        // Initialize constants, variables, and placeholders
        long tInit0 = TIMING_ENABLED ? System.nanoTime() : 0;
        initializeValues(variableValues, dag, placeholderValues, otherPlaceholderValues);
        // Count the caller's placeholders and the graph's variables and constants as live
        // buffer holders. They outlive this pass, so a full-length view of one (a reshape
        // of a placeholder shares its DataBuffer) is never exclusively owned and the
        // mid-execution release must not close or cache it.
        trackPersistentBuffers(variableValues);
        if (TIMING_ENABLED) timing.initValuesNs = System.nanoTime() - tInit0;


        // Execute operations in topological order.
        // Use getExecutionOrder() (not getFrameAwareExecutionOrder()) to preserve
        // dependency ordering for control flow ops. Frame-aware ordering incorrectly
        // groups Enter ops into child frames, placing them after their consumers.
        List<ExecutionNode> executionOrder = dag.getExecutionOrder();

        // Suppress the DeallocatorService's auto-GC heap check while the graph executes.
        // InferenceSession frees its intermediates itself, through consumer-based OpDep
        // dependencies, when their last consumer op completes, so a heap-pressure
        // System.gc() here only adds a Full GC pause. The deallocator keeps draining its
        // queues while the check is suppressed.
        suppressAutoGc();

        try {
        // Detect while-loop regions and build skip sets for control flow
        Set<String> skipOps = new HashSet<>();
        Map<String, WhileLoopRegion> whileLoopRegions = detectWhileLoopRegions(dag);
        // Only outermost loops are dispatched here; a nested loop runs inside its parent.
        Map<String, String> whileLoopRegionOfOp = new HashMap<>();
        for (Map.Entry<String, WhileLoopRegion> r : whileLoopRegions.entrySet()) {
            if (r.getValue().parent != null) continue;
            for (String loopOp : r.getValue().allOpsDeep()) {
                whileLoopRegionOfOp.putIfAbsent(loopOp, r.getKey());
            }
        }
        // Track which while-loop regions have been executed
        Set<String> executedWhileLoops = new HashSet<>();
        // Ops run ahead of their place in execution order because a loop needed them
        Set<String> ranAheadOfLoops = new HashSet<>();
        Map<String, Integer> executionOrderIndex = whileLoopRegions.isEmpty()
                ? Collections.emptyMap() : executionOrderIndex(dag);

        if (log.isDebugEnabled() && !whileLoopRegions.isEmpty()) {
            for (Map.Entry<String, WhileLoopRegion> rEntry : whileLoopRegions.entrySet()) {
                WhileLoopRegion r = rEntry.getValue();
                log.debug("While-loop region '{}': {} merges, {} condOps, {} switches, {} bodyOps, {} nextIter, {} exits",
                        r.frameName, r.mergeOps.size(), r.condOps.size(),
                        r.switchOps.size(), r.bodyOps.size(), r.nextIterOps.size(), r.exitOps.size());
            }
        }

        int totalOps = executionOrder.size();
        int opIdx = 0;
        List<ExecutionNode> deferredMerges = new ArrayList<>();
        for (ExecutionNode node : executionOrder) {
            opIdx++;
            if (node.getNodeType() == ExecutionNode.ExecutionNodeType.VARIABLE_INIT ||
                    node.getNodeType() == ExecutionNode.ExecutionNodeType.PLACEHOLDER_SET) {
                // Skip - already handled in initialization
                continue;
            }

            String opName = node.getOperationName();
            if (ranAheadOfLoops.contains(opName)) continue;

            // Skip ops marked inactive (e.g., inactive if-branch after Switch).
            // Publish explicit NULL MARKERS for the skipped op's outputs: a bare skip
            // leaves them ABSENT, which downstream readiness logic reads as "still
            // pending" — deferred merges then hang forever on dead branches.
            if (skipOps.contains(opName)) {
                for (String outputName : node.getOutputVariables()) {
                    if (!variableValues.containsKey(outputName)) {
                        variableValues.put(outputName, null);
                    }
                }
                completedOps.add(opName);
                continue;
            }

            // If this op is part of a while-loop, check if it's the first Merge
            // of that region and execute the entire loop
            String regionKey = whileLoopRegionOfOp.get(opName);
            if (regionKey != null) {
                if (!executedWhileLoops.contains(regionKey)) {
                    // Check if we're at the first op of this region in execution order
                    WhileLoopRegion region = whileLoopRegions.get(regionKey);
                    if (region.mergeOps.contains(opName)) {
                        // What the loop reads from outside it and has not run yet runs first
                        for (String pending : pendingLoopPrerequisites(region.allOpsDeep(), dag, completedOps,
                                whileLoopRegionOfOp, executionOrderIndex)) {
                            executeNode(dag.getOperationNodes().get(pending), variableValues, allRequired,
                                    listeners, at, batch);
                            completedOps.add(pending);
                            ranAheadOfLoops.add(pending);
                        }
                        // Execute the entire while loop
                        executeWhileLoop(region, dag, variableValues, completedOps,
                                allRequired, listeners, at, batch);
                        executedWhileLoops.add(regionKey);
                    }
                }
                // Skip individual execution - handled by executeWhileLoop. A nested loop's
                // Merge can precede its outer loop's Merges in execution order; it runs
                // inside the outer loop too.
                continue;
            }

            // For Merge nodes (in if-conditionals), relax readiness: only need
            // at least one input value to be non-null, not all dependencies completed
            DifferentialFunction nodeOp = node.getOperation();
            if (nodeOp instanceof Merge) {
                // Check if at least one input has a value
                boolean hasInput = false;
                for (String input : node.getInputVariables()) {
                    if (variableValues.get(input) != null) {
                        hasInput = true;
                        break;
                    }
                }
                if (!hasInput) {
                    // Distinguish PENDING from DEAD: an ABSENT input (no map entry) has
                    // simply not executed yet — deciding "fully inactive" now kills the
                    // merge permanently even though its live side arrives later (observed:
                    // dead side NULL_MARKER + live side ABSENT when DAG ordering placed
                    // the merge early). Defer such merges to a post-pass; only inputs
                    // that are ALL explicit null markers mean a truly dead branch.
                    boolean anyAbsent = false;
                    for (String input : node.getInputVariables()) {
                        if (!variableValues.containsKey(input)) { anyAbsent = true; break; }
                    }
                    if (anyAbsent) {
                        deferredMerges.add(node);
                        continue;
                    }
                    StringBuilder inState = new StringBuilder();
                    for (String input : node.getInputVariables()) {
                        inState.append(' ').append(input).append('=')
                                .append(variableValues.containsKey(input) ? "NULL_MARKER" : "ABSENT");
                        inState.append(DebugFormatHelper.provenanceOf(sameDiff, variableValues, input));
                    }
                    log.info("Merge {} has no available inputs (fully inactive branch), skipping. Inputs:{}",
                            opName, inState);
                    completedOps.add(opName);
                    // BFS from Merge outputs to mark downstream ops for skipping
                    for (String output : node.getOutputVariables()) {
                        Queue<String> inactiveQueue = new LinkedList<>();
                        Set<String> consumers = dag.getVariableConsumers().get(output);
                        if (consumers != null) inactiveQueue.addAll(consumers);
                        while (!inactiveQueue.isEmpty()) {
                            String consumer = inactiveQueue.poll();
                            if (skipOps.contains(consumer)) continue;
                            ExecutionNode consumerNode = dag.getOperationNodes().get(consumer);
                            if (consumerNode == null) continue;
                            // Stop at next Merge — let it decide based on its own inputs.
                            // Stop at Switch too: it re-gates and handles dead data itself.
                            if (consumerNode.getOperation() instanceof Merge
                                    || consumerNode.getOperation() instanceof Switch) continue;
                            skipOps.add(consumer);
                            for (String consumerOutput : consumerNode.getOutputVariables()) {
                                Set<String> nextConsumers = dag.getVariableConsumers().get(consumerOutput);
                                if (nextConsumers != null) inactiveQueue.addAll(nextConsumers);
                            }
                        }
                    }
                    continue;
                }
            } else {
                // Check dependencies are satisfied
                if (!node.isReadyToExecute(completedOps)) {
                    Set<String> missing = new HashSet<>(node.getDependsOnOperations());
                    missing.removeAll(completedOps);
                    throw new IllegalStateException("Operation " + opName +
                            " not ready. Missing dependencies: " + missing);
                }
            }

            // Execute the operation
            executeNode(node, variableValues, allRequired, listeners, at, batch);

            // Mark as completed
            long tDep0 = TIMING_ENABLED ? System.nanoTime() : 0;
            completedOps.add(opName);

            // After Switch, mark inactive branch ops for skipping
            if (nodeOp instanceof Switch) {
                markInactiveBranchForSkipping(node, dag, variableValues, skipOps);
            }

            // NOTE: We intentionally do NOT sync results to nodeValueOutputs here.
            // nodeValueOutputs is part of AbstractSession's old execution path and is
            // never read during our executeOperations flow. Writing to it causes unbounded
            // memory growth during autoregressive generation (5000+ intermediate arrays
            // per step x hundreds of steps). All lookups during execution use the local
            // variableValues map instead.

            // Mark operation dependency as satisfied in arrayUseTracker
            Dep opDep = new OpDep(opName, OUTER_FRAME, 0, null);
            arrayUseTracker().markSatisfied(opDep, true);

            if (TIMING_ENABLED) timing.depTrackNs += System.nanoTime() - tDep0;

            // Mid-execution release: free arrays whose all consumers have completed.
            // Uses liveDataBufferRefs to safely skip arrays whose DataBuffer is shared
            // with another live array (reshape/permute/transpose views).
            // Only arrays whose buffer is exclusively owned (ref count == 1) are closed.
            long tRelease0 = TIMING_ENABLED ? System.nanoTime() : 0;
            if (arrayUseTracker().hasNewAllSatisfied()) {
                List<SDValue> satisfied = arrayUseTracker().getNewAllSatisfiedList();
                for (SDValue value : satisfied) {
                    if (value == null) continue;
                    switch (value.getSdValueType()) {
                        case TENSOR: {
                            INDArray arr = value.getTensorValue();
                            if (arr == null || arr.wasClosed() || freedArrays().contains(arr.getId())) break;
                            if (arr.data() != null && arr.data().isConstant()) {
                                // Never close constants, but DO untrack so ref counts stay accurate
                                untrackLiveBuffer(arr);
                                break;
                            }
                            // Safe to close only when this array's DataBuffer is not shared with
                            // any other live tracked array (view safety check).
                            if (isBufferExclusivelyOwned(arr)) {
                                untrackLiveBuffer(arr);
                                mmgr.release(arr);
                                freedArrays().add(arr.getId());
                            }
                            // If buffer is shared, leave it — it will be cleaned up at end-of-execution.
                            break;
                        }
                        case LIST: {
                            if (value.getListValue() != null) {
                                for (INDArray arr : value.getListValue()) {
                                    if (arr == null || arr.wasClosed() || freedArrays().contains(arr.getId())) continue;
                                    if (arr.data() != null && arr.data().isConstant()) continue;
                                    if (isBufferExclusivelyOwned(arr)) {
                                        untrackLiveBuffer(arr);
                                        mmgr.release(arr);
                                        freedArrays().add(arr.getId());
                                    }
                                }
                            }
                            break;
                        }
                    }
                }
            }
            if (TIMING_ENABLED) timing.arrayReleaseNs += System.nanoTime() - tRelease0;
        }

        // Post-pass for merges deferred on ABSENT (pending) inputs: by now every
        // producer has run, so each either has a live side (execute normally) or
        // all-dead inputs (skip with null outputs). Bounded passes because a
        // deferred merge's output can be another deferred merge's input.
        for (int pass = 0; pass < 4 && !deferredMerges.isEmpty(); pass++) {
            Iterator<ExecutionNode> it = deferredMerges.iterator();
            while (it.hasNext()) {
                ExecutionNode dm = it.next();
                boolean anyLive = false;
                boolean anyAbsent = false;
                for (String input : dm.getInputVariables()) {
                    SDValue v = variableValues.get(input);
                    if (v != null) { anyLive = true; break; }
                    if (!variableValues.containsKey(input)) anyAbsent = true;
                }
                if (anyLive) {
                    executeNode(dm, variableValues, allRequired, listeners, at, batch);
                    completedOps.add(dm.getOperationName());
                    it.remove();
                } else if (!anyAbsent) {
                    log.info("Deferred merge {} resolved fully dead — outputs null", dm.getOperationName());
                    for (String output : dm.getOutputVariables()) {
                        variableValues.put(output, null);
                    }
                    completedOps.add(dm.getOperationName());
                    it.remove();
                }
            }
        }
        if (!deferredMerges.isEmpty()) {
            log.warn("{} deferred merges never resolved (inputs still absent): {}",
                    deferredMerges.size(),
                    deferredMerges.stream().map(ExecutionNode::getOperationName).limit(5).collect(Collectors.toList()));
            // Name WHY each absent input never materialized: producer scheduled at all?
            // skip-marked? completed-but-valueless? — distinguishes DAG-reachability
            // gaps from skip-BFS overreach without another debugging round.
            Set<String> orderedOps = new HashSet<>();
            for (ExecutionNode en : executionOrder) orderedOps.add(en.getOperationName());
            int shown = 0;
            for (ExecutionNode dm : deferredMerges) {
                if (shown++ >= 3) break;
                for (String input : dm.getInputVariables()) {
                    if (variableValues.containsKey(input)) continue;
                    Variable meta = sameDiff.getVariables().get(input);
                    String producer = meta != null ? meta.getOutputOfOp() : null;
                    log.warn("  unresolved merge '{}' input '{}': producer='{}' inExecutionOrder={} skipMarked={} completed={}",
                            dm.getOperationName(), input, producer,
                            producer != null && orderedOps.contains(producer),
                            producer != null && skipOps.contains(producer),
                            producer != null && completedOps.contains(producer));
                }
            }
        }

        } catch (Exception execException) {
            // Execution failed — close intermediate DataBuffers to prevent GPU memory
            // accumulation across retries/frames. Without this, 1953+ ops' intermediates
            // leak on each failed vision encoder frame → GPU OOM on subsequent frames.
            try {
                emergencyCleanupIntermediates(dag, placeholderValues, variableValues);
            } catch (Exception cleanupEx) {
                log.warn("Emergency cleanup failed: {}", cleanupEx.getMessage());
            }
            throw execException;
        } finally {
            restoreAutoGc();
            currentExecutionDAG = null;
        }

        // No stream drain: dup() below is a stream-ordered copy queued behind the last op's kernel.

        // Collect output arrays and detach them (create independent copies).
        // This breaks shared data buffer references with intermediates so
        // intermediates can be safely closed to free GPU memory immediately.
        long tDup0 = TIMING_ENABLED ? System.nanoTime() : 0;
        for(String output : allRequired) {
            if(!variableValues.containsKey(output)) {
                log.debug("Output '{}' not in variableValues after execution, skipping", output);
                continue;
            }
            SDValue val = variableValues.get(output);
            if (val == null) {
                log.debug("Output '{}' has null value (inactive control flow branch), skipping", output);
                continue;
            }
            if (val != null && val.getSdValueType() == SDValueType.TENSOR) {
                INDArray arr = val.getTensorValue();
                if (arr != null) {
                    // dup(arr.ordering()) creates an independent copy with its own data buffer
                    // while preserving the array's layout order (e.g. 'f' from F-order ops like eye).
                    results.put(output, SDValue.create(arr.dup(arr.ordering())));
                } else {
                    results.put(output, val);
                }
            } else if (val != null && val.getSdValueType() == SDValueType.LIST) {
                List<INDArray> list = val.getListValue();
                if (list != null) {
                    List<INDArray> duped = new ArrayList<>(list.size());
                    for (INDArray arr : list) {
                        duped.add(arr != null ? arr.dup(arr.ordering()) : null);
                    }
                    results.put(output, SDValue.create(duped));
                } else {
                    results.put(output, val);
                }
            } else {
                results.put(output, val);
            }
        }

        if (TIMING_ENABLED) timing.outputDupNs = System.nanoTime() - tDup0;

        // Handle intermediate arrays: either return to cache or close directly.
        Set<String> preserveNames = new HashSet<>();
        preserveNames.addAll(dag.getConstants());
        preserveNames.addAll(dag.getVariables());
        if (placeholderValues != null) {
            preserveNames.addAll(placeholderValues.keySet());
        }
        boolean cacheEnabled = ArrayCacheMemoryMgr.isCacheEnabled();

        if (cacheEnabled) {
            // Cache-enabled path: release to cache, then force-close non-closeable arrays.
            // mmgr.release() silently DROPS non-closeable arrays (closeable() returns false
            // when DataBuffer is oversized from growth factor). These dropped arrays leak GPU
            // memory unless we force-close their DataBuffers directly.
            int releasedToCache = 0;
            int forceClosedCount = 0;
            long forceClosedBytes = 0;
            Set<INDArray> seen = Collections.newSetFromMap(new IdentityHashMap<>());
            // Start with session-wide owners, including inputs retained by every pinned DSP
            // shape plan. Building protection only from this call's placeholders closes the
            // inactive decode plan's buffers while a VLM prefill plan is active.
            IdentityHashMap<DataBuffer, Boolean> protectedBuffers = snapshotProtectedBuffersForCleanup();

            // Collect protected DataBuffers (constants, variables, placeholders)
            for (String name : preserveNames) {
                SDValue value = variableValues.get(name);
                if (value == null) continue;
                if (value.getSdValueType() == SDValueType.TENSOR) {
                    INDArray t = value.getTensorValue();
                    if (t != null && !t.wasClosed() && t.data() != null) {
                        protectedBuffers.put(t.data(), Boolean.TRUE);
                    }
                } else if (value.getSdValueType() == SDValueType.LIST && value.getListValue() != null) {
                    for (INDArray a : value.getListValue()) {
                        if (a != null && !a.wasClosed() && a.data() != null) {
                            protectedBuffers.put(a.data(), Boolean.TRUE);
                        }
                    }
                }
            }
            // Also protect the ORIGINAL (pre-cast) placeholder DataBuffers.
            // preprocessPlaceholders may cast a placeholder to a different dtype,
            // so variableValues holds the cast copy with a different DataBuffer.
            // externalPlaceholderBuffers holds the original DataBuffers as passed
            // by the caller (e.g., static KV buffers in autoregressive decode).
            protectedBuffers.putAll(externalPlaceholderBuffers);

            // Two-pass approach: HashMap iteration order is non-deterministic, so a
            // non-closeable view might be processed BEFORE its closeable parent. If we
            // force-close the view's DataBuffer before the parent is cached, the shared
            // buffer is destroyed and the cached parent gets a dead buffer.
            //
            // Pass 1: Cache all closeable arrays and collect their DataBuffers as protected.
            // Pass 2: Force-close non-closeable arrays, skipping any with protected DataBuffers.
            List<INDArray> nonCloseableArrays = new ArrayList<>();

            // Pass 1: cache closeable arrays, build complete protection set
            for (Map.Entry<String, SDValue> entry : variableValues.entrySet()) {
                if (preserveNames.contains(entry.getKey())) continue;
                SDValue value = entry.getValue();
                if (value == null) continue;
                switch (value.getSdValueType()) {
                    case TENSOR:
                        INDArray tensor = value.getTensorValue();
                        if (tensor != null && !tensor.wasClosed() && seen.add(tensor)
                                && !freedArrays().contains(tensor.getId())) {
                            if (tensor.closeable()) {
                                mmgr.release(tensor);
                                DataBuffer cachedBuf = tensor.data();
                                if (cachedBuf != null) {
                                    protectedBuffers.put(cachedBuf, Boolean.TRUE);
                                }
                            } else {
                                nonCloseableArrays.add(tensor);
                            }
                            freedArrays().add(tensor.getId());
                            releasedToCache++;
                        }
                        break;
                    case LIST:
                        if (value.getListValue() != null) {
                            for (INDArray arr : value.getListValue()) {
                                if (arr != null && !arr.wasClosed() && seen.add(arr)
                                        && !freedArrays().contains(arr.getId())) {
                                    if (arr.closeable()) {
                                        mmgr.release(arr);
                                        DataBuffer cachedBuf = arr.data();
                                        if (cachedBuf != null) {
                                            protectedBuffers.put(cachedBuf, Boolean.TRUE);
                                        }
                                    } else {
                                        nonCloseableArrays.add(arr);
                                    }
                                    freedArrays().add(arr.getId());
                                    releasedToCache++;
                                }
                            }
                        }
                        break;
                }
            }

            // Pass 2: route non-closeable arrays through mmgr.release() which handles
            // them via the deferred close path. Direct force-close here is unsafe because
            // it can destroy DataBuffers shared with cached arrays (the cache returned an
            // oversized buffer, making the array non-closeable, but the buffer is still
            // valid and referenced by the cached entry). The deferred close path in
            // closeDeferredBuffers() protects all cached arrays' DataBuffers.
            for (INDArray arr : nonCloseableArrays) {
                mmgr.release(arr);
            }
            variableValues.clear();

            // Close deferred buffers from non-closeable arrays dropped by release().
            // Now that all ops are complete, views are no longer in use, so it's safe.
            long[] deferredStats = ArrayCacheMemoryMgr.closeDeferredBuffers(protectedBuffers);
            int deferredClosed = (int) deferredStats[0];
            long deferredBytes = deferredStats[1];

            // Close ALL cached arrays to reclaim GPU memory for the next step.
            // The cache served its purpose during this step's execution: preventing premature
            // DataBuffer close for view-producing ops (reshape_no_copy, permute, etc.).
            // Now that execution is complete and outputs have been dup'd, we can safely
            // close all cached arrays. cudaFreeAsync returns memory to the pool, and
            // cudaMallocAsync reuses freed pool entries — no explicit trim needed.
            // IMPORTANT: Do NOT call trimMemoryPoolOnStream here. Trim physically frees
            // pool entries back to the OS, but can corrupt live arrays whose addresses
            // coincide with freed pool entries (the pool reuses virtual addresses).
            if (mmgr instanceof ArrayCacheMemoryMgr) {
                ((ArrayCacheMemoryMgr) mmgr).close(protectedBuffers);
            } else if (!mmgr.isWorkspaceBacked()) {
                // A workspace-backed manager is recycled by the scopeOut in output()'s finally
                // block, after the outputs are detached. Closing it here would free the session
                // workspace the outputs still live in, and destroy the native workspace for good.
                mmgr.close();
            }
            Nd4j.getExecutioner().commit();

            try (LongPointer pu = new LongPointer(1);
                 LongPointer pr = new LongPointer(1)) {
                NativeOpsHolder.getInstance().getDeviceNativeOps().getMemoryPoolStats(
                        Nd4j.getAffinityManager().getDeviceForCurrentThread(), pu, pr);
                log.debug("Cleanup: released={} to cache, force-closed={} ({}MB), deferred-closed={} ({}MB), poolUsed={}MB",
                        releasedToCache - forceClosedCount, forceClosedCount, forceClosedBytes / (1024 * 1024),
                        deferredClosed, deferredBytes / (1024 * 1024),
                        pu.get() / (1024 * 1024));
            } catch (Exception e) {
                log.debug("Cleanup: released={} to cache, force-closed={} ({}MB), deferred-closed={} ({}MB)",
                        releasedToCache - forceClosedCount, forceClosedCount, forceClosedBytes / (1024 * 1024),
                        deferredClosed, deferredBytes / (1024 * 1024));
            }
        } else {
            // No-cache path: close DataBuffers directly to free GPU memory immediately.
            // First, collect DataBuffers belonging to constants/variables/placeholders.
            IdentityHashMap<DataBuffer, Boolean> protectedBuffers = new IdentityHashMap<>();
            for (String name : preserveNames) {
                SDValue value = variableValues.get(name);
                if (value == null) continue;
                switch (value.getSdValueType()) {
                    case TENSOR:
                        INDArray tensor = value.getTensorValue();
                        if (tensor != null && !tensor.wasClosed() && tensor.data() != null) {
                            protectedBuffers.put(tensor.data(), Boolean.TRUE);
                        }
                        break;
                    case LIST:
                        if (value.getListValue() != null) {
                            for (INDArray arr : value.getListValue()) {
                                if (arr != null && !arr.wasClosed() && arr.data() != null) {
                                    protectedBuffers.put(arr.data(), Boolean.TRUE);
                                }
                            }
                        }
                        break;
                }
            }
            // Also protect original (pre-cast) placeholder DataBuffers — same as cache path.
            protectedBuffers.putAll(externalPlaceholderBuffers);

            IdentityHashMap<DataBuffer, Boolean> uniqueBuffers = new IdentityHashMap<>();
            for (Map.Entry<String, SDValue> entry : variableValues.entrySet()) {
                if (preserveNames.contains(entry.getKey())) continue;
                SDValue value = entry.getValue();
                if (value == null) continue;
                switch (value.getSdValueType()) {
                    case TENSOR:
                        INDArray tensor = value.getTensorValue();
                        if (tensor != null && !tensor.wasClosed() && tensor.data() != null) {
                            boolean isProtected = protectedBuffers.containsKey(tensor.data());
                            if (!isProtected) {
                                uniqueBuffers.put(tensor.data(), Boolean.TRUE);
                            }
                        }
                        break;
                    case LIST:
                        if (value.getListValue() != null) {
                            for (INDArray arr : value.getListValue()) {
                                if (arr != null && !arr.wasClosed() && arr.data() != null
                                        && !protectedBuffers.containsKey(arr.data())) {
                                    uniqueBuffers.put(arr.data(), Boolean.TRUE);
                                }
                            }
                        }
                        break;
                }
            }
            log.info("CLEANUP: variableValues={} entries, preserveNames={}, uniqueBuffers={}, protectedBuffers={}",
                    variableValues.size(), preserveNames.size(), uniqueBuffers.size(), protectedBuffers.size());
            variableValues.clear();

            NativeOps nativeOps = NativeOpsHolder.getInstance().getDeviceNativeOps();
            int numDevices = Nd4j.getAffinityManager().getNumberOfDevices();
            Nd4j.getExecutioner().commit();

            // Pool stats BEFORE cleanup
            long poolUsedBeforeMB = 0;
            try (LongPointer pBefore = new LongPointer(2);
                 LongPointer pResBefore = new LongPointer(1)) {
                nativeOps.getMemoryPoolStats(Nd4j.getAffinityManager().getDeviceForCurrentThread(), pBefore, pResBefore);
                poolUsedBeforeMB = pBefore.get(0) / (1024 * 1024);
            } catch (Exception e) { /* ignore */ }

            int releasedCount = 0;
            long releasedBytes = 0;
            int skippedConstant = 0, skippedAttached = 0, skippedReleased = 0;
            int forceClosedConstant = 0;
            long forceClosedConstantBytes = 0;
            int closeErrors = 0;
            nativeOps.dbCloseResetDiagnostics();
            OpaqueDataBuffer.resetCloseBufferStats();
            for (DataBuffer buf : uniqueBuffers.keySet()) {
                if (buf.closeable()) {
                    try {
                        releasedBytes += buf.length() * buf.getElementSize();
                        buf.close();
                        releasedCount++;
                    } catch (Exception e) {
                        closeErrors++;
                        log.info("Error closing buffer: {}", e.getMessage());
                    }
                } else {
                    if (buf.wasClosed()) {
                        skippedReleased++;
                    } else if (buf.isAttached()) {
                        skippedAttached++;
                    } else if (buf.isConstant()) {
                        // Buffer is marked constant — leave it alone. Force-closing constant
                        // buffers was destroying model constant values needed by subsequent
                        // DSP executions (scalar epsilon, scale, attention mask values).
                        // The memory "leak" from poisoned intermediates is acceptable — they
                        // are typically small scalars and get cleaned up on session/model close.
                        skippedConstant++;
                    }
                }
            }
            try (LongPointer nativeStats = new LongPointer(9)) {
                nativeOps.dbCloseGetDiagnostics(nativeStats);
                log.info("Native dbClose stats: total={}, null={}, constant={}, alreadyClosed={}, noDataBuffer={}, notOwner={}, deviceError={}, deleted={}, freedBytes={}MB",
                        nativeStats.get(0), nativeStats.get(1), nativeStats.get(2), nativeStats.get(3),
                        nativeStats.get(4), nativeStats.get(5), nativeStats.get(6), nativeStats.get(7),
                        nativeStats.get(8) / (1024 * 1024));
                nativeOps.dbCloseResetDiagnostics();
                log.info("Java {}", OpaqueDataBuffer.getCloseBufferStats());
            } catch (Exception e) {
                log.debug("Could not get native dbClose diagnostics: {}", e.getMessage());
            }
            if (closeErrors > 0) {
                log.warn("Close errors: {}", closeErrors);
            }
            if (releasedCount > 0 || uniqueBuffers.size() > 0) {
                // commit() syncs the current thread's execution stream
                Nd4j.getExecutioner().commit();
                try {
                    // Trim all devices — cross-device frees use stream 0 on target device
                    for (int d = 0; d < numDevices; d++) {
                        nativeOps.trimMemoryPoolOnStream(d, null);
                    }
                } catch (Exception e) {
                    log.debug("Failed to trim memory pool: {}", e.getMessage());
                }

                // Pool stats after cleanup + trim
                long poolUsedMB = 0;
                try (LongPointer pStats = new LongPointer(2);
                     LongPointer pResStats = new LongPointer(1)) {
                    nativeOps.getMemoryPoolStats(Nd4j.getAffinityManager().getDeviceForCurrentThread(), pStats, pResStats);
                    poolUsedMB = pStats.get(0) / (1024 * 1024);
                } catch (Exception e) { /* ignore */ }
                log.info("CLEANUP: Released {} of {} unique data buffers ({} MB), force-closed {} constant-poisoned ({}MB). Pool: before={}MB after={}MB delta={}MB. Skipped: constant={}, attached={}, released={}",
                        releasedCount, uniqueBuffers.size(), releasedBytes / (1024 * 1024),
                        forceClosedConstant, forceClosedConstantBytes / (1024 * 1024),
                        poolUsedBeforeMB, poolUsedMB, poolUsedMB - poolUsedBeforeMB,
                        skippedConstant, skippedAttached, skippedReleased);
            }
        }

        // Clear cross-device constant replica cache so replicas are freed between forward passes.
        // Without this, constant replicas accumulate indefinitely in multi-device execution.
        Nd4j.getExecutioner().clearConstantReplicaCache();

        return results;
    }



    /**
     * Get all dependent values for a variable as a formatted string.
     *
     * @param variableValues Current variable values from execution
     * @param variableName Variable to get dependencies for
     * @return Formatted string with dependent values
     */
    public String getDependentValuesString(Map<String, SDValue> variableValues, String variableName) {
        return DebugFormatHelper.getDependentValuesString(variableValues, variableName, sameDiff);
    }

    /**
     * Get all dependent values for a variable as a map.
     *
     * @param variableValues Current variable values from execution
     * @param variableName Variable to get dependencies for
     * @return Map of variable names to their values
     */
    public Map<String, String> getDependentValuesMap(Map<String, SDValue> variableValues, String variableName) {
        return DebugFormatHelper.getDependentValuesMap(variableValues, variableName, sameDiff);
    }

    private void collectDependentValues(Map<String, SDValue> variableValues, String varName,
                                        Map<String, String> result, Set<String> visited) {
        DebugFormatHelper.collectDependentValues(variableValues, varName, result, visited, sameDiff);
    }

    private String formatValue(SDValue value) {
        return DebugFormatHelper.formatValue(value);
    }
    private void initializeValues(Map<String, SDValue> variableValues,
                                  ForwardExecutionDAG dag,
                                  Map<String, INDArray> placeholderValues,
                                  Map<String, SDValue> otherPlaceholderValues) {

        // Use cached constant values to avoid thousands of PatriciaTrie lookups per call.
        // Constants never change, so caching is safe.
        // The cache holds the constants of every DAG this session has run: one for other outputs
        // can need constants the earlier ones did not.
        Map<String, SDValue> constVarCache = cachedConstVarValues;
        if (constVarCache == null) {
            constVarCache = new HashMap<>();
        }
        for (String constName : dag.getConstants()) {
            if (!constVarCache.containsKey(constName)) {
                INDArray constValue = getConstantOrVariable(constName);
                if (constValue != null) {
                    constVarCache.put(constName, SDValue.create(constValue));
                }
            }
        }
        cachedConstVarValues = constVarCache;
        variableValues.putAll(constVarCache);

        // Variables (model weights) must be re-read every call because they can be
        // modified externally (e.g., gradient checking perturbs weights via putScalar).
        // Do NOT cache these — the array contents may change between calls.
        for (String varName : dag.getVariables()) {
            INDArray varValue = getConstantOrVariable(varName);
            if (varValue != null) {
                variableValues.put(varName, SDValue.create(varValue));
            }
        }

        // Initialize placeholders (these change every call)
        if (placeholderValues != null) {
            for (Map.Entry<String, INDArray> entry : placeholderValues.entrySet()) {
                variableValues.put(entry.getKey(), SDValue.create(entry.getValue()));
            }
        }

        if (otherPlaceholderValues != null) {
            variableValues.putAll(otherPlaceholderValues);
        }
    }

    private void trackPersistentBuffers(Map<String, SDValue> initialValues) {
        for (SDValue value : initialValues.values()) {
            if (value == null) continue;
            if (value.getSdValueType() == SDValueType.TENSOR) {
                INDArray arr = value.getTensorValue();
                if (arr != null && !arr.wasClosed() && arr.data() != null) {
                    trackLiveBuffer(arr);
                }
            } else if (value.getSdValueType() == SDValueType.LIST && value.getListValue() != null) {
                for (INDArray arr : value.getListValue()) {
                    if (arr != null && !arr.wasClosed() && arr.data() != null) {
                        trackLiveBuffer(arr);
                    }
                }
            }
        }
    }

// =============================================================================
// OVERRIDE 4: Execute single node (add this to InferenceSession)
// =============================================================================

    /**
     * Emergency cleanup: close intermediate DataBuffers when execution fails.
     * Protects constants, variables, and placeholder DataBuffers from being closed.
     */
    private void emergencyCleanupIntermediates(ForwardExecutionDAG dag, Map<String, INDArray> placeholderValues, Map<String, SDValue> variableValues) {
        Set<String> preserveNames = new HashSet<>();
        if (dag != null) {
            preserveNames.addAll(dag.getConstants());
            preserveNames.addAll(dag.getVariables());
        }
        if (placeholderValues != null) {
            preserveNames.addAll(placeholderValues.keySet());
        }

        IdentityHashMap<DataBuffer, Boolean> protectedBuffers = new IdentityHashMap<>();
        for (String name : preserveNames) {
            SDValue value = variableValues.get(name);
            if (value == null) continue;
            if (value.getSdValueType() == SDValueType.TENSOR) {
                INDArray t = value.getTensorValue();
                if (t != null && !t.wasClosed() && t.data() != null) {
                    protectedBuffers.put(t.data(), Boolean.TRUE);
                }
            }
        }
        // Protect original placeholder DataBuffers (pre-cast).
        protectedBuffers.putAll(externalPlaceholderBuffers);
        // Protect every CONSTANT / VARIABLE array owned by the SameDiff instance, regardless of
        // whether the DAG names them: op outputs can alias a constant's buffer under another
        // name, and shared singletons such as Nd4j.empty(dtype) are registered as constants
        // (e.g. absent optional attention inputs). Closing those here poisons every later
        // execution of this graph and of any other graph sharing the singleton.
        for (SDVariable v : sameDiff.variables()) {
            VariableType vt = v.getVariableType();
            if (vt != VariableType.CONSTANT && vt != VariableType.VARIABLE) continue;
            try {
                INDArray owned = sameDiff.getArrForVarName(v.name());
                if (owned != null && !owned.wasClosed() && owned.data() != null) {
                    protectedBuffers.put(owned.data(), Boolean.TRUE);
                }
            } catch (RuntimeException e) {
                log.debug("Emergency cleanup: could not resolve owned array '{}' for protection: {}",
                        v.name(), e.toString());
            }
        }

        int closed = 0;
        for (Map.Entry<String, SDValue> entry : variableValues.entrySet()) {
            if (preserveNames.contains(entry.getKey())) continue;
            SDValue value = entry.getValue();
            if (value == null) continue;
            if (value.getSdValueType() == SDValueType.TENSOR) {
                INDArray t = value.getTensorValue();
                // Constant buffers and non-closeable arrays/buffers are never owned by this
                // session's intermediate set (shared singletons, cached constants, pinned
                // buffers); closing them would invalidate every other holder.
                if (t != null && !t.wasClosed() && t.data() != null
                        && t.closeable() && t.data().closeable() && !t.data().isConstant()
                        && !protectedBuffers.containsKey(t.data())) {
                    try {
                        t.data().close();
                        closed++;
                    } catch (Exception e) { /* ignore */ }
                }
            }
        }
        variableValues.clear();
        if (closed > 0) {
            log.info("Emergency cleanup: closed {} intermediate DataBuffers after execution failure", closed);
        }
    }

    /**
     * Formats a shape array as a readable string for debug output.
     */
    private String formatShape(long[] shape) {
        return DebugFormatHelper.formatShape(shape);
    }

    /**
     * Formats input information for debug output.
     */
    private String formatInputsDebug(ExecutionNode node, Map<String, SDValue> variableValues) {
        return DebugFormatHelper.formatInputsDebug(node, variableValues);
    }

    /**
     * Formats output information for debug output.
     */
    private String formatOutputsDebug(ExecutionNode node, Map<String, SDValue> variableValues) {
        return DebugFormatHelper.formatOutputsDebug(node, variableValues, sameDiff);
    }

    /**
     * Formats comprehensive node metadata for error messages.
     * This includes the operation name, input variable names with their shapes/values,
     * and expected output variable names.
     *
     * @param node the execution node that failed
     * @param variableValues current variable values map
     * @return formatted string with node metadata for error context
     */
    private String formatNodeErrorContext(ExecutionNode node, Map<String, SDValue> variableValues) {
        return DebugFormatHelper.formatNodeErrorContext(node, variableValues, sameDiff);
    }

    /**
     * Add consumer-based dependencies for an output variable's SDValue.
     * Instead of using ExecDoneDep (which defers all frees to end-of-execution),
     * this registers an OpDep for each consuming operation. When the last consumer
     * op completes and calls markSatisfied(OpDep), the array becomes releasable
     * immediately, freeing GPU memory mid-execution.
     *
     * Falls back to ExecDoneDep only when no consumer information is available
     * (e.g., when currentExecutionDAG is null or the variable has no consumers).
     *
     * @param outputValue The SDValue wrapping the output array
     * @param varName     The variable name (output of the producing op)
     * @param allRequired Set of required output variable names
     */
    void addConsumerDependencies(SDValue outputValue, String varName, Set<String> allRequired) {
        // Track this array's DataBuffer for mid-execution release safety.
        // ALL arrays are tracked (including those marked constant) to ensure
        // correct ref counting for shared buffers (reshape/permute views).
        // Without this, a view's parent buffer gets released while the view
        // is still live — causing use-after-free SIGSEGV.
        if (outputValue != null && outputValue.getSdValueType() == SDValueType.TENSOR) {
            INDArray arr = outputValue.getTensorValue();
            if (arr != null && arr.data() != null) {
                trackLiveBuffer(arr);
            }
        }
        registerConsumerDependencies(outputValue, varName, allRequired);
    }

    /**
     * Registers the consumers of a name that a forwarding op gives to an array it did not produce:
     * Identity, Enter, Exit, NextIteration, LoopCond, the taken side of a Switch, and a later
     * iteration's Merge pass the same array on under their own output name. Its consumers there
     * must hold the array as its first consumers do, or it is released, and its cached object
     * reissued with another shape, once the forwarding op's own dependency is satisfied. The buffer
     * is not tracked again: the alias is the same array.
     */
    void addAliasConsumerDependencies(SDValue value, String aliasVar, Set<String> allRequired) {
        if (value != null) {
            registerConsumerDependencies(value, aliasVar, allRequired);
        }
    }

    /** After a forwarding op ran: each output that is one of its inputs registers its own consumers. */
    private void registerForwardedOutputs(ExecutionNode node, Map<String, SDValue> variableValues,
                                          Set<String> allRequired) {
        for (String output : node.getOutputVariables()) {
            SDValue value = variableValues.get(output);
            if (value == null) {
                continue;   // a Switch's untaken side
            }
            for (String input : node.getInputVariables()) {
                if (variableValues.get(input) == value) {
                    addAliasConsumerDependencies(value, output, allRequired);
                    break;
                }
            }
        }
    }

    private void registerConsumerDependencies(SDValue outputValue, String varName, Set<String> allRequired) {
        if (allRequired.contains(varName)) {
            // This is a final output: protect from deallocation until explicitly released
            arrayUseTracker().addDependency(outputValue, new ReqOutputDep(varName));
            return;
        }

        // Look up consuming ops from the DAG
        ForwardExecutionDAG dag = currentExecutionDAG;
        if (dag != null) {
            Set<ExecutionNode> consumerNodes = dag.getConsumerNodes(varName);
            if (consumerNodes != null && !consumerNodes.isEmpty()) {
                for (ExecutionNode consumerNode : consumerNodes) {
                    Dep d = new OpDep(consumerNode.getOperationName(), OUTER_FRAME, 0, null);
                    arrayUseTracker().addDependency(outputValue, d);
                }
                return;
            }
        }

        // Fallback: no consumer info available, use ExecDoneDep (freed at end of execution)
        arrayUseTracker().addDependency(outputValue, new ExecDoneDep());
    }

    /**
     * create_view yields a view of its input that shares the input's buffer, as the graph means it
     * to: SDVariable.put assigns each slice through such a view of the array it updates. Run as a
     * regular op, create_view copies the viewed elements into an output of its own.
     */
    private void executeCreateViewNode(ExecutionNode node, Map<String, SDValue> variableValues,
                                       Set<String> allRequired) {
        List<String> inputs = node.getInputVariables();
        INDArray[] arrays = new INDArray[inputs.size()];
        for (int i = 0; i < inputs.size(); i++) {
            SDValue value = variableValues.get(inputs.get(i));
            if (value == null || value.getTensorValue() == null) {
                throw new IllegalStateException("Input variable " + inputs.get(i) + " not found for create_view "
                        + node.getOperationName());
            }
            arrays[i] = value.getTensorValue();
        }
        INDArray view = CreateView.createFrom(arrays[0], Arrays.copyOfRange(arrays, 1, arrays.length));
        String output = node.getOutputVariables().get(0);
        SDValue outputValue = SDValue.create(view);
        variableValues.put(output, outputValue);
        addConsumerDependencies(outputValue, output, allRequired);
    }

    void executeNode(ExecutionNode node,
                     Map<String, SDValue> variableValues,
                     Set<String> allRequired,
                     List<Listener> listeners,
                     At at,
                     MultiDataSet batch) {

        String opName = node.getOperationName();
        boolean debugMode = Nd4j.getEnvironment().isDebug();
        long startTime = debugMode ? System.nanoTime() : 0;

        if (debugMode) {
            SameDiffOp sameDiffOp = sameDiff.getOps().get(opName);
            DifferentialFunction op = sameDiffOp != null ? sameDiffOp.getOp() : null;

            StringBuilder sb = new StringBuilder();
            sb.append("\n┌──────────────────────────────────────────────────────────────────────────────┐\n");
            sb.append("│ EXECUTING: ").append(opName).append("\n");
            sb.append("├──────────────────────────────────────────────────────────────────────────────┤\n");
            sb.append("│ Op Type: ").append(op != null ? op.opName() : "unknown");
            sb.append(" (").append(op != null ? op.getClass().getSimpleName() : "unknown").append(")\n");
            sb.append("│ Node Type: ").append(node.getNodeType()).append("\n");

            // Frame info for control flow
            if (node.getFrameInfo() != null) {
                sb.append("│ Frame: ").append(node.getFrameInfo()).append("\n");
            }

            // Dependencies
            Set<String> deps = node.getDependsOnOperations();
            if (deps != null && !deps.isEmpty()) {
                sb.append("│ Dependencies: ").append(deps).append("\n");
            }

            // Input variables with full details
            sb.append("├──────────────────────────────────────────────────────────────────────────────┤\n");
            sb.append("│ INPUT VARIABLES:\n");
            List<String> inputs = node.getInputVariables();
            if (inputs == null || inputs.isEmpty()) {
                sb.append("│   (none)\n");
            } else {
                for (int i = 0; i < inputs.size(); i++) {
                    String inputName = inputs.get(i);
                    SDVariable inputVar = sameDiff.getVariable(inputName);
                    SDValue value = variableValues.get(inputName);

                    sb.append("│   [").append(i).append("] ").append(inputName).append("\n");
                    if (inputVar != null) {
                        sb.append("│       varType: ").append(inputVar.getVariableType()).append("\n");
                        sb.append("│       dtype: ").append(inputVar.dataType()).append("\n");
                        if (inputVar.getShape() != null) {
                            sb.append("│       declaredShape: ").append(formatShape(inputVar.getShape())).append("\n");
                        }
                    }
                    if (value != null) {
                        if (value.getSdValueType() == SDValueType.TENSOR) {
                            INDArray arr = value.getTensorValue();
                            if (arr != null) {
                                sb.append("│       runtimeShape: ").append(formatShape(arr.shape())).append("\n");
                                sb.append("│       runtimeDtype: ").append(arr.dataType()).append("\n");
                                // Show first few values for small arrays or scalars
                                if (arr.isScalar()) {
                                    sb.append("│       value: ").append(arr.getDouble(0)).append("\n");
                                } else if (arr.length() <= 6) {
                                    sb.append("│       values: ").append(arr.toStringFull()).append("\n");
                                }
                            } else {
                                sb.append("│       runtime: null tensor\n");
                            }
                        } else if (value.getSdValueType() == SDValueType.LIST) {
                            List<INDArray> list = value.getListValue();
                            sb.append("│       runtime: list[").append(list != null ? list.size() : 0).append("]\n");
                        }
                    } else {
                        sb.append("│       runtime: NOT YET COMPUTED\n");
                    }
                }
            }

            // Output variables with expected info
            sb.append("├──────────────────────────────────────────────────────────────────────────────┤\n");
            sb.append("│ OUTPUT VARIABLES:\n");
            List<String> outputs = node.getOutputVariables();
            if (outputs == null || outputs.isEmpty()) {
                sb.append("│   (none)\n");
            } else {
                for (int i = 0; i < outputs.size(); i++) {
                    String outputName = outputs.get(i);
                    SDVariable outputVar = sameDiff.getVariable(outputName);

                    sb.append("│   [").append(i).append("] ").append(outputName).append("\n");
                    if (outputVar != null) {
                        sb.append("│       varType: ").append(outputVar.getVariableType()).append("\n");
                        sb.append("│       dtype: ").append(outputVar.dataType()).append("\n");
                        if (outputVar.getShape() != null) {
                            sb.append("│       expectedShape: ").append(formatShape(outputVar.getShape())).append("\n");
                        }
                    }
                }
            }
            sb.append("└──────────────────────────────────────────────────────────────────────────────┘\n");

            log.debug(sb.toString());
        }

        try {
            // Get the operation
            SameDiffOp sameDiffOp = sameDiff.getOps().get(opName);
            if (sameDiffOp == null) {
                throw new IllegalStateException("Operation not found: " + opName);
            }

            DifferentialFunction op = sameDiffOp.getOp();

            // Handle special control flow operations directly
            if (op instanceof Identity) {
                executeIdentityNode(node, variableValues);
                registerForwardedOutputs(node, variableValues, allRequired);
                return;
            }

            // Using opName() is more robust than instanceof for control flow ops
            String opNameLowerCase = op.opName().toLowerCase();
            switch (opNameLowerCase) {
                case "switch":
                    executeSwitchNode(node, variableValues, op);
                    registerForwardedOutputs(node, variableValues, allRequired);
                    return;
                case "enter":
                    executeEnterNode(node, variableValues, op);
                    registerForwardedOutputs(node, variableValues, allRequired);
                    return;
                case "exit":
                    executeExitNode(node, variableValues, op);
                    registerForwardedOutputs(node, variableValues, allRequired);
                    return;
                case "next_iteration":
                    executeNextIterationNode(node, variableValues, op);
                    registerForwardedOutputs(node, variableValues, allRequired);
                    return;
                case "merge":
                    executeMergeNode(node, variableValues, op, allRequired);
                    return;
                case "loop_cond":
                    executeLoopCondNode(node, variableValues, op);
                    registerForwardedOutputs(node, variableValues, allRequired);
                    return;
            }


            if (op instanceof BaseTensorOp) {
                executeTensorArrayNode(node, variableValues, op, allRequired);
                return;
            }

            if (op instanceof Invoke) {
                executeInvokeNode(node, variableValues, (Invoke) op);
                return;
            }

            if (op instanceof CreateView) {
                executeCreateViewNode(node, variableValues, allRequired);
                return;
            }

            // ExternalErrorsFunction is a LOGIC op used in gradient graphs built with
            // SameDiffUtils.externalErrors(). Its gradient placeholder already appears
            // in variableValues via the placeholder mechanism. The op itself just
            // passes through the gradient placeholder as its "dummy" output — no
            // native execution is needed or possible (calculateOutputShape returns null).
            if (op instanceof ExternalErrorsFunction) {
                ExternalErrorsFunction fn = (ExternalErrorsFunction) op;
                String gradPlaceholderName = fn.getGradPlaceholderName();
                SDValue gradVal = variableValues.get(gradPlaceholderName);
                Preconditions.checkState(gradVal != null,
                        "ExternalErrorsFunction: could not find gradient placeholder array for '%s'. " +
                        "Ensure the placeholder is populated via calculateGradients(placeholderVals, ...)",
                        gradPlaceholderName);
                INDArray gradArr = gradVal.getTensorValue();
                // The dummy output variable is the first (and only) output of this op
                List<String> outputVarNames = node.getOutputVariables();
                if (outputVarNames != null && !outputVarNames.isEmpty()) {
                    // Allocate a copy so downstream cleanup doesn't affect the placeholder
                    INDArray out = mmgr.allocate(false, gradArr.dataType(), gradArr.shape());
                    out.assign(gradArr);
                    variableValues.put(outputVarNames.get(0), SDValue.create(out));
                }
                return;
            }

            // For regular operations, use the existing doExec infrastructure
            executeRegularOperation(node, variableValues, allRequired, listeners, at, batch);

        } catch (Exception e) {
            // Format comprehensive node context for the error message
            String nodeContext = formatNodeErrorContext(node, variableValues);
            log.error("Failed to execute operation: {}\n{}", opName, nodeContext, e);
            throw new RuntimeException("Operation execution failed: " + opName + nodeContext, e);
        } finally {
            // Log completion with timing and output shapes
            if (debugMode) {
                long endTime = System.nanoTime();
                double elapsedMs = (endTime - startTime) / 1_000_000.0;

                StringBuilder sb = new StringBuilder();
                sb.append("┌─ COMPLETED: ").append(opName);
                sb.append(" [").append(String.format("%.3f", elapsedMs)).append(" ms] ─────────────────────────────────┐\n");

                // Show actual computed outputs after execution
                List<String> outputs = node.getOutputVariables();
                if (outputs != null && !outputs.isEmpty()) {
                    sb.append("│ COMPUTED OUTPUTS:\n");
                    for (int i = 0; i < outputs.size(); i++) {
                        String outputName = outputs.get(i);
                        SDValue computed = variableValues.get(outputName);

                        sb.append("│   [").append(i).append("] ").append(outputName).append("\n");
                        if (computed != null) {
                            if (computed.getSdValueType() == SDValueType.TENSOR) {
                                INDArray arr = computed.getTensorValue();
                                if (arr != null) {
                                    sb.append("│       shape: ").append(formatShape(arr.shape())).append("\n");
                                    sb.append("│       dtype: ").append(arr.dataType()).append("\n");
                                    // Show values for small arrays or scalars
                                    // All value access is wrapped in try-catch because arrays may be
                                    // on a different GPU device in multi-GPU DSP execution, and
                                    // accessing values triggers CUDA ops that can fail across devices.
                                    if (arr.isScalar()) {
                                        try {
                                            sb.append("│       value: ").append(arr.getDouble(0)).append("\n");
                                        } catch (Exception e) {
                                            sb.append("│       value: (unavailable)\n");
                                        }
                                    } else if (arr.length() <= 6) {
                                        try {
                                            sb.append("│       values: ").append(arr.toStringFull()).append("\n");
                                        } catch (Exception e) {
                                            sb.append("│       values: (unavailable)\n");
                                        }
                                    } else {
                                        // Show summary for larger arrays (skip min/max for non-numeric types)
                                        DataType dt = arr.dataType();
                                        if (dt != DataType.BOOL && dt != DataType.UTF8 && dt != DataType.UTF16 && dt != DataType.UTF32) {
                                            try {
                                                sb.append("│       min: ").append(arr.minNumber()).append(", max: ").append(arr.maxNumber()).append("\n");
                                            } catch (Exception e) {
                                                // min/max may fail for cross-device arrays (CUDA error 700)
                                                sb.append("│       (").append(arr.length()).append(" elements, stats unavailable)\n");
                                            }
                                        } else {
                                            sb.append("│       (non-numeric type, ").append(arr.length()).append(" elements)\n");
                                        }
                                    }
                                } else {
                                    sb.append("│       result: null tensor\n");
                                }
                            } else if (computed.getSdValueType() == SDValueType.LIST) {
                                List<INDArray> list = computed.getListValue();
                                sb.append("│       result: list[").append(list != null ? list.size() : 0).append("]\n");
                            }
                        } else {
                            sb.append("│       result: NOT COMPUTED (null)\n");
                        }
                    }
                }
                sb.append("└──────────────────────────────────────────────────────────────────────────────┘\n");

                log.debug(sb.toString());
            }
        }
    }

    private void executeIdentityNode(ExecutionNode node, Map<String, SDValue> variableValues) {
        controlFlowExecutor.executeIdentityNode(node, variableValues);
    }

    private void executeSwitchNode(ExecutionNode node, Map<String, SDValue> variableValues, DifferentialFunction op) {
        controlFlowExecutor.executeSwitchNode(node, variableValues, op);
    }

    private void executeEnterNode(ExecutionNode node, Map<String, SDValue> variableValues, DifferentialFunction op) {
        controlFlowExecutor.executeEnterNode(node, variableValues, op);
    }

    private void executeExitNode(ExecutionNode node, Map<String, SDValue> variableValues, DifferentialFunction op) {
        controlFlowExecutor.executeExitNode(node, variableValues, op);
    }

    private void executeNextIterationNode(ExecutionNode node, Map<String, SDValue> variableValues, DifferentialFunction op) {
        controlFlowExecutor.executeNextIterationNode(node, variableValues, op);
    }

    private void executeMergeNode(ExecutionNode node, Map<String, SDValue> variableValues,
                                   DifferentialFunction op, Set<String> allRequired) {
        controlFlowExecutor.executeMergeNode(node, variableValues, op, allRequired);
    }

    private void executeLoopCondNode(ExecutionNode node, Map<String, SDValue> variableValues, DifferentialFunction op) {
        controlFlowExecutor.executeLoopCondNode(node, variableValues, op);
    }

    // ======================== Control Flow Helpers ========================

    /**
     * The ops in the order a DSP plan runs while loops in. Each loop is one block: its Merges,
     * condition, Switches, body, NextIteration and Exit ops, with a loop nested in its condition
     * or body placed as a block where that loop runs. The outside ops a loop reads come before
     * its block; every other op keeps its place. The native executor restarts a loop from its
     * first Merge once its last NextIteration has run, so nothing outside the loop may sit in
     * between.
     */
    public static List<ExecutionNode> loopStructuredOrder(ForwardExecutionDAG dag, List<ExecutionNode> ops) {
        Map<String, WhileLoopRegion> regions = detectWhileLoopRegions(dag);
        if (regions.isEmpty()) return ops;
        Map<String, ExecutionNode> byName = new HashMap<>();
        for (ExecutionNode node : ops) byName.put(node.getOperationName(), node);
        Map<String, String> rootLoopOfOp = new HashMap<>();
        for (Map.Entry<String, WhileLoopRegion> r : regions.entrySet()) {
            if (r.getValue().parent != null) continue;
            for (String loopOp : r.getValue().allOpsDeep()) {
                rootLoopOfOp.putIfAbsent(loopOp, r.getKey());
            }
        }
        Map<String, Integer> orderIndex = executionOrderIndex(dag);
        List<ExecutionNode> ordered = new ArrayList<>(ops.size());
        Set<String> placed = new HashSet<>();
        for (ExecutionNode node : ops) {
            String name = node.getOperationName();
            if (placed.contains(name)) continue;
            String root = rootLoopOfOp.get(name);
            if (root == null) {
                placeOp(name, byName, placed, ordered);
                continue;
            }
            // The loop's first op: what it reads from outside, then the whole loop
            WhileLoopRegion region = regions.get(root);
            for (String prerequisite : pendingLoopPrerequisites(region.allOpsDeep(), dag, placed,
                    rootLoopOfOp, orderIndex)) {
                placeOp(prerequisite, byName, placed, ordered);
            }
            placeLoop(region, byName, placed, ordered, orderIndex);
        }
        if (ordered.size() != ops.size()) {
            List<String> missing = new ArrayList<>();
            for (ExecutionNode node : ops) {
                if (!placed.contains(node.getOperationName())) missing.add(node.getOperationName());
            }
            throw new IllegalStateException("While loop layout left out ops " + missing);
        }
        return ordered;
    }

    private static void placeLoop(WhileLoopRegion region, Map<String, ExecutionNode> byName, Set<String> placed,
                                  List<ExecutionNode> ordered, Map<String, Integer> orderIndex) {
        Comparator<String> byOrder = Comparator.comparingInt(op -> orderIndex.getOrDefault(op, Integer.MAX_VALUE));
        for (String merge : sorted(region.mergeOps, byOrder)) placeOp(merge, byName, placed, ordered);
        for (String condOp : region.condOps) placeLoopStep(condOp, region, byName, placed, ordered, orderIndex);
        if (region.loopCondOp != null) placeOp(region.loopCondOp, byName, placed, ordered);
        for (String switchOp : sorted(region.switchOps, byOrder)) placeOp(switchOp, byName, placed, ordered);
        for (String bodyOp : region.bodyOps) placeLoopStep(bodyOp, region, byName, placed, ordered, orderIndex);
        for (String nextIteration : sorted(region.nextIterOps, byOrder)) placeOp(nextIteration, byName, placed, ordered);
        for (String exit : sorted(region.exitOps, byOrder)) placeOp(exit, byName, placed, ordered);
    }

    /** One step of a loop's condition or body: an op, or a nested loop standing at its first Merge. */
    private static void placeLoopStep(String step, WhileLoopRegion region, Map<String, ExecutionNode> byName,
                                      Set<String> placed, List<ExecutionNode> ordered, Map<String, Integer> orderIndex) {
        WhileLoopRegion nested = region.nestedRegions.get(step);
        if (nested != null) {
            placeLoop(nested, byName, placed, ordered, orderIndex);
        } else {
            placeOp(step, byName, placed, ordered);
        }
    }

    private static void placeOp(String op, Map<String, ExecutionNode> byName, Set<String> placed,
                                List<ExecutionNode> ordered) {
        ExecutionNode node = byName.get(op);
        if (node != null && placed.add(op)) ordered.add(node);
    }

    private static List<String> sorted(List<String> ops, Comparator<String> order) {
        List<String> copy = new ArrayList<>(ops);
        copy.sort(order);
        return copy;
    }

    /**
     * Detect while-loop regions in the DAG by finding Merge ops whose inputs
     * include both an Enter output and a NextIteration output. A loop whose Merges
     * are reachable from another loop's Merges, short of that loop's NextIteration and
     * Exit ops, is nested in it: the innermost such loop is its parent, the nested
     * loop's ops stay out of the parent's own lists, and its first Merge stands for it
     * in the parent's condition or body (ControlFlowExecutor.executeWhileLoop runs it
     * to completion there). The map holds every region, nested ones included.
     */
    static Map<String, WhileLoopRegion> detectWhileLoopRegions(ForwardExecutionDAG dag) {
        Map<String, WhileLoopRegion> regions = new LinkedHashMap<>();
        List<ExecutionNode> executionOrder = dag.getExecutionOrder();
        Map<String, ExecutionNode> opNodes = dag.getOperationNodes();

        // Find all Merge ops that have a NextIteration input (while-loop Merges)
        // Group by frame name from the associated Enter op
        Map<String, List<String>> frameToMerges = new LinkedHashMap<>();
        Map<String, String> mergeToFrame = new HashMap<>();

        for (ExecutionNode node : executionOrder) {
            if (!(node.getOperation() instanceof Merge)) continue;

            // Check if any input comes from a NextIteration op
            boolean hasNextIterInput = false;
            String frameName = null;
            for (String inputVar : node.getInputVariables()) {
                String producerOp = dag.getVariableProducers().get(inputVar);
                if (producerOp == null) continue;
                ExecutionNode producer = opNodes.get(producerOp);
                if (producer == null) continue;
                if (producer.getOperation() instanceof NextIteration) {
                    hasNextIterInput = true;
                }
                if (producer.getOperation() instanceof Enter) {
                    Enter enter = (Enter) producer.getOperation();
                    frameName = enter.getFrameName();
                }
            }

            if (hasNextIterInput && frameName != null) {
                frameToMerges.computeIfAbsent(frameName, k -> new ArrayList<>())
                        .add(node.getOperationName());
                mergeToFrame.put(node.getOperationName(), frameName);
            }
        }

        if (frameToMerges.isEmpty()) return regions;

        // Each frame's ops reachable from its Merge outputs, up to its NextIteration and
        // Exit ops (a nested loop's ops included).
        Map<String, Set<String>> reachableByFrame = new LinkedHashMap<>();
        for (Map.Entry<String, List<String>> entry : frameToMerges.entrySet()) {
            reachableByFrame.put(entry.getKey(), reachableFromMerges(dag, entry.getValue()));
        }

        // A loop's parent is the innermost other loop that reaches one of its Merges. Not
        // necessarily all: a nested loop variable entered from a loop invariant (a constant
        // the outer loop enters once) has a Merge upstream of the outer loop's Merges.
        Map<String, String> parentFrame = new HashMap<>();
        for (Map.Entry<String, List<String>> inner : frameToMerges.entrySet()) {
            String parent = null;
            int parentSize = Integer.MAX_VALUE;
            for (Map.Entry<String, Set<String>> outer : reachableByFrame.entrySet()) {
                if (outer.getKey().equals(inner.getKey())) continue;
                if (!Collections.disjoint(outer.getValue(), inner.getValue()) && outer.getValue().size() < parentSize) {
                    parent = outer.getKey();
                    parentSize = outer.getValue().size();
                }
            }
            if (parent != null) parentFrame.put(inner.getKey(), parent);
        }

        // For each frame, build the complete while-loop region
        for (Map.Entry<String, List<String>> entry : frameToMerges.entrySet()) {
            String frameName = entry.getKey();
            List<String> mergeOps = entry.getValue();

            // Ops of loops nested (at any depth) in this one, and the first Merge of each
            // directly nested loop, which stands for that loop here.
            Set<String> nestedOps = new HashSet<>();
            Map<String, String> nestedFrameByFirstMerge = new HashMap<>();
            for (String other : frameToMerges.keySet()) {
                String ancestor = parentFrame.get(other);
                while (ancestor != null && !ancestor.equals(frameName)) {
                    ancestor = parentFrame.get(ancestor);
                }
                if (ancestor == null) continue;
                nestedOps.addAll(frameToMerges.get(other));
                nestedOps.addAll(reachableByFrame.get(other));
                if (frameName.equals(parentFrame.get(other))) {
                    // The nested loop runs where its first Merge that this loop reaches stands:
                    // after the body ops it enters. (A Merge of a loop invariant can come
                    // earlier in execution order, ahead of this loop's Merges.)
                    for (String nestedMerge : frameToMerges.get(other)) {
                        if (reachableByFrame.get(frameName).contains(nestedMerge)) {
                            nestedFrameByFirstMerge.put(nestedMerge, other);
                            break;
                        }
                    }
                }
            }

            WhileLoopRegion region = new WhileLoopRegion();
            region.frameName = frameName;
            region.mergeOps = new ArrayList<>(mergeOps);
            region.condOps = new ArrayList<>();
            region.loopCondOp = null;
            region.switchOps = new ArrayList<>();
            region.bodyOps = new ArrayList<>();
            region.nextIterOps = new ArrayList<>();
            region.exitOps = new ArrayList<>();

            // Walk the execution order and classify ops by their role in the loop.
            // An op belongs to this loop if it consumes (transitively) from a Merge
            // output and feeds into a NextIteration or Exit.
            // Simpler approach: classify all control flow ops with matching frame,
            // and all ops between Switch:true outputs and NextIteration inputs.

            // This loop's own ops: those reachable from its Merges that no nested loop owns.
            Set<String> reachableOps = new HashSet<>(reachableByFrame.get(frameName));
            reachableOps.removeAll(nestedOps);

            // Classify reachable ops
            // Condition ops: between Merge and Switch (including LoopCond)
            // Body ops: between Switch:true and NextIteration
            // We use execution order to maintain proper ordering
            //
            // IMPORTANT: Only classify a Switch as a while-loop Switch if its data input
            // (first input) comes from a Merge output. This distinguishes while-loop
            // switches (switchOp(merged[i], condResult)) from nested if-conditional
            // switches that happen to be inside the loop body.
            Set<String> switchOutputTrueVars = new HashSet<>();
            for (String opName : reachableOps) {
                ExecutionNode n = opNodes.get(opName);
                if (n == null) continue;
                DifferentialFunction op = n.getOperation();
                if (op instanceof LoopCond) {
                    region.loopCondOp = opName;
                } else if (op instanceof Switch) {
                    // Check if this is a while-loop Switch (data input from Merge)
                    // vs a nested if Switch (data input from elsewhere in the body)
                    boolean isWhileSwitch = false;
                    List<String> inputs = n.getInputVariables();
                    if (!inputs.isEmpty()) {
                        String dataInput = inputs.get(0); // First input is data
                        // Check if the data input is produced by one of our Merge ops
                        String producerOp = dag.getVariableProducers().get(dataInput);
                        if (producerOp != null && mergeOps.contains(producerOp)) {
                            isWhileSwitch = true;
                        }
                    }

                    if (isWhileSwitch) {
                        region.switchOps.add(opName);
                        // Track true-branch outputs (index 1)
                        List<String> outputs = n.getOutputVariables();
                        if (outputs.size() >= 2) {
                            switchOutputTrueVars.add(outputs.get(1));
                        }
                    }
                    // Non-while Switches will be classified as bodyOps later
                } else if (op instanceof NextIteration) {
                    region.nextIterOps.add(opName);
                } else if (op instanceof Exit) {
                    region.exitOps.add(opName);
                }
            }

            // Also find Exit ops (reachable from Switch false outputs)
            for (String switchOp : region.switchOps) {
                ExecutionNode switchNode = opNodes.get(switchOp);
                if (switchNode == null) continue;
                List<String> outputs = switchNode.getOutputVariables();
                if (outputs.size() >= 2) {
                    String falseOutput = outputs.get(0);
                    Set<String> consumers = dag.getVariableConsumers().get(falseOutput);
                    if (consumers != null) {
                        for (String consumer : consumers) {
                            ExecutionNode consumerNode = opNodes.get(consumer);
                            if (consumerNode != null && consumerNode.getOperation() instanceof Exit) {
                                region.exitOps.add(consumer);
                                reachableOps.add(consumer);
                            }
                        }
                    }
                }
            }

            // Now classify into condOps vs bodyOps using execution order
            // condOps: reachable from Merge but not from Switch:true
            // bodyOps: reachable from Switch:true outputs
            Set<String> bodyReachable = new HashSet<>();
            Queue<String> bodyQueue = new LinkedList<>();
            for (String trueVar : switchOutputTrueVars) {
                Set<String> consumers = dag.getVariableConsumers().get(trueVar);
                if (consumers != null) bodyQueue.addAll(consumers);
            }
            while (!bodyQueue.isEmpty()) {
                String current = bodyQueue.poll();
                if (bodyReachable.contains(current)) continue;
                ExecutionNode cn = opNodes.get(current);
                if (cn == null) continue;
                // As for the loop's reach: stop at its own NextIteration only. A nested loop
                // is body through all of its ops, its Merges fed by invariants included.
                if (isLoopNextIteration(dag, cn, mergeOps)) {
                    bodyReachable.add(current);
                    continue;
                }
                bodyReachable.add(current);
                for (String output : cn.getOutputVariables()) {
                    Set<String> consumers = dag.getVariableConsumers().get(output);
                    if (consumers != null) {
                        for (String c : consumers) {
                            if (!bodyReachable.contains(c)) bodyQueue.add(c);
                        }
                    }
                }
            }

            // Use execution order for proper ordering. A directly nested loop's first Merge
            // stands for that loop in the condition or the body.
            for (ExecutionNode ordered : executionOrder) {
                String name = ordered.getOperationName();
                if (nestedFrameByFirstMerge.containsKey(name)) {
                    if (bodyReachable.contains(name)) {
                        region.bodyOps.add(name);
                    } else {
                        region.condOps.add(name);
                    }
                    region.nestedRegionFrames.put(name, nestedFrameByFirstMerge.get(name));
                    continue;
                }
                if (!reachableOps.contains(name)) continue;
                if (region.switchOps.contains(name) || region.nextIterOps.contains(name) ||
                        region.exitOps.contains(name) || name.equals(region.loopCondOp)) {
                    continue;
                }
                if (bodyReachable.contains(name)) {
                    region.bodyOps.add(name);
                } else {
                    region.condOps.add(name);
                }
            }

            regions.put(frameName, region);
            log.debug("Detected while-loop region '{}': {} merges, {} cond ops, {} switches, {} body ops, {} nextIter, {} exits",
                    frameName, region.mergeOps.size(), region.condOps.size(),
                    region.switchOps.size(), region.bodyOps.size(),
                    region.nextIterOps.size(), region.exitOps.size());
        }

        for (WhileLoopRegion region : regions.values()) {
            for (Map.Entry<String, String> nested : region.nestedRegionFrames.entrySet()) {
                WhileLoopRegion child = regions.get(nested.getValue());
                region.nestedRegions.put(nested.getKey(), child);
                child.parent = region;
            }
        }
        // Execution order alone does not place a nested loop: an op of this loop that the
        // nested loop reads (an Enter of a value its body captures) may come after the
        // nested loop's first Merge. Order each list so that a nested loop follows what it
        // reads and precedes what reads its Exits.
        Map<String, Integer> orderIndex = executionOrderIndex(dag);
        for (WhileLoopRegion region : regions.values()) {
            if (region.nestedRegions.isEmpty()) continue;
            region.condOps = orderWithNestedLoops(region.condOps, region.nestedRegions, dag, orderIndex);
            region.bodyOps = orderWithNestedLoops(region.bodyOps, region.nestedRegions, dag, orderIndex);
        }
        return regions;
    }

    private static Map<String, Integer> executionOrderIndex(ForwardExecutionDAG dag) {
        Map<String, Integer> orderIndex = new HashMap<>();
        List<ExecutionNode> executionOrder = dag.getExecutionOrder();
        for (int i = 0; i < executionOrder.size(); i++) {
            orderIndex.putIfAbsent(executionOrder.get(i).getOperationName(), i);
        }
        return orderIndex;
    }

    /**
     * A loop's condition or body ops in dependency order, each nested loop (the key of
     * nested, which stands in ops) taken as one step reading every input its ops (at any
     * depth) take from outside it. Ready steps go in execution order.
     */
    private static List<String> orderWithNestedLoops(List<String> ops, Map<String, WhileLoopRegion> nested,
                                                     ForwardExecutionDAG dag, Map<String, Integer> orderIndex) {
        Map<String, String> stepOfOp = new HashMap<>();
        Map<String, Set<String>> opsOfStep = new LinkedHashMap<>();
        for (String op : ops) {
            WhileLoopRegion loop = nested.get(op);
            Set<String> stepOps = loop != null ? loop.allOpsDeep() : Collections.singleton(op);
            opsOfStep.put(op, stepOps);
            for (String stepOp : stepOps) stepOfOp.put(stepOp, op);
        }
        Map<String, Set<String>> dependsOn = new HashMap<>();
        Map<String, Set<String>> dependents = new HashMap<>();
        for (Map.Entry<String, Set<String>> step : opsOfStep.entrySet()) {
            Set<String> deps = new HashSet<>();
            for (String stepOp : step.getValue()) {
                ExecutionNode node = dag.getOperationNodes().get(stepOp);
                if (node == null) continue;
                for (String input : node.getInputVariables()) {
                    String producer = dag.getVariableProducers().get(input);
                    String producerStep = producer != null ? stepOfOp.get(producer) : null;
                    if (producerStep != null && !producerStep.equals(step.getKey())) deps.add(producerStep);
                }
            }
            dependsOn.put(step.getKey(), deps);
            for (String dep : deps) dependents.computeIfAbsent(dep, k -> new HashSet<>()).add(step.getKey());
        }
        PriorityQueue<String> ready = new PriorityQueue<>(
                Comparator.comparingInt(step -> orderIndex.getOrDefault(step, Integer.MAX_VALUE)));
        Map<String, Integer> remaining = new HashMap<>();
        for (String step : opsOfStep.keySet()) {
            remaining.put(step, dependsOn.get(step).size());
            if (dependsOn.get(step).isEmpty()) ready.add(step);
        }
        List<String> ordered = new ArrayList<>(ops.size());
        while (!ready.isEmpty()) {
            String step = ready.poll();
            ordered.add(step);
            for (String dependent : dependents.getOrDefault(step, Collections.emptySet())) {
                if (remaining.merge(dependent, -1, Integer::sum) == 0) ready.add(dependent);
            }
        }
        if (ordered.size() != ops.size()) {
            List<String> cyclic = new ArrayList<>(ops);
            cyclic.removeAll(ordered);
            throw new IllegalStateException("While loop steps depend on each other in a cycle: " + cyclic);
        }
        return ordered;
    }

    /**
     * The ops a while loop needs that run outside it and have not run yet, upstream ones
     * first: a loop invariant entered into a nested loop (an Enter chain from a constant)
     * can come after the loop's first Merge in execution order.
     */
    private static List<String> pendingLoopPrerequisites(Set<String> loopOps, ForwardExecutionDAG dag,
                                                         Set<String> completedOps,
                                                         Map<String, String> whileLoopRegionOfOp,
                                                         Map<String, Integer> orderIndex) {
        Set<String> needed = new HashSet<>();
        Deque<String> work = new ArrayDeque<>(loopOps);
        Set<String> visited = new HashSet<>();
        while (!work.isEmpty()) {
            String op = work.poll();
            if (!visited.add(op)) continue;
            ExecutionNode node = dag.getOperationNodes().get(op);
            if (node == null) continue;
            for (String input : node.getInputVariables()) {
                String producer = dag.getVariableProducers().get(input);
                if (producer == null || loopOps.contains(producer) || completedOps.contains(producer)) continue;
                // Another loop's op: that loop precedes this one and runs as a whole
                if (whileLoopRegionOfOp.containsKey(producer)) continue;
                if (needed.add(producer)) work.add(producer);
            }
        }
        List<String> ordered = new ArrayList<>(needed);
        ordered.sort(Comparator.comparingInt(op -> orderIndex.getOrDefault(op, Integer.MAX_VALUE)));
        return ordered;
    }

    /**
     * The ops reachable from a loop's Merge outputs, not past its own NextIteration and Exit
     * ops (both included). A nested loop's Exit leads back into this loop's body, so the
     * walk goes on past it.
     */
    private static Set<String> reachableFromMerges(ForwardExecutionDAG dag, List<String> mergeOps) {
        Map<String, ExecutionNode> opNodes = dag.getOperationNodes();
        Set<String> reachableOps = new HashSet<>();
        Queue<String> toVisit = new LinkedList<>();
        for (String mergeOp : mergeOps) {
            ExecutionNode mergeNode = opNodes.get(mergeOp);
            if (mergeNode == null) continue;
            for (String mergeOutput : mergeNode.getOutputVariables()) {
                Set<String> consumers = dag.getVariableConsumers().get(mergeOutput);
                if (consumers == null) continue;
                for (String consumer : consumers) {
                    if (!mergeOps.contains(consumer)) toVisit.add(consumer);
                }
            }
        }
        while (!toVisit.isEmpty()) {
            String current = toVisit.poll();
            if (reachableOps.contains(current)) continue;
            reachableOps.add(current);
            ExecutionNode currentNode = opNodes.get(current);
            if (currentNode == null) continue;
            // The loop's Exit leaves it; its NextIteration feeds back to its Merges
            if (isLoopExit(dag, currentNode, mergeOps) || isLoopNextIteration(dag, currentNode, mergeOps)) continue;
            for (String output : currentNode.getOutputVariables()) {
                Set<String> consumers = dag.getVariableConsumers().get(output);
                if (consumers == null) continue;
                for (String consumer : consumers) {
                    if (!reachableOps.contains(consumer) && !mergeOps.contains(consumer)) {
                        toVisit.add(consumer);
                    }
                }
            }
        }
        return reachableOps;
    }

    /** An Exit of the loop with these Merges: it reads a Switch whose data is one of them. */
    private static boolean isLoopExit(ForwardExecutionDAG dag, ExecutionNode node, List<String> mergeOps) {
        if (!(node.getOperation() instanceof Exit)) return false;
        for (String input : node.getInputVariables()) {
            String switchOp = dag.getVariableProducers().get(input);
            ExecutionNode switchNode = switchOp == null ? null : dag.getOperationNodes().get(switchOp);
            if (switchNode == null || !(switchNode.getOperation() instanceof Switch)
                    || switchNode.getInputVariables().isEmpty()) continue;
            String merge = dag.getVariableProducers().get(switchNode.getInputVariables().get(0));
            if (merge != null && mergeOps.contains(merge)) return true;
        }
        return false;
    }

    /** A NextIteration of the loop with these Merges: one of them reads it. */
    private static boolean isLoopNextIteration(ForwardExecutionDAG dag, ExecutionNode node, List<String> mergeOps) {
        if (!(node.getOperation() instanceof NextIteration)) return false;
        for (String output : node.getOutputVariables()) {
            Set<String> consumers = dag.getVariableConsumers().get(output);
            if (consumers != null && !Collections.disjoint(consumers, mergeOps)) return true;
        }
        return false;
    }

    /**
     * Execute a while-loop region iteratively until the condition is false.
     */
    private void executeWhileLoop(WhileLoopRegion region, ForwardExecutionDAG dag,
                                   Map<String, SDValue> variableValues,
                                   Set<String> completedOps,
                                   Set<String> allRequired,
                                   List<Listener> listeners, At at, MultiDataSet batch) {
        controlFlowExecutor.executeWhileLoop(region, dag, variableValues, completedOps,
                allRequired, listeners, at, batch);
    }

    /**
     * After a Switch op executes, mark all ops on the inactive branch for skipping.
     * BFS from null Switch outputs through consumer ops. Stop at Merge nodes.
     */
    private void markInactiveBranchForSkipping(ExecutionNode switchNode, ForwardExecutionDAG dag,
                                                Map<String, SDValue> variableValues,
                                                Set<String> skipOps) {
        controlFlowExecutor.markInactiveBranchForSkipping(switchNode, dag, variableValues, skipOps);
    }

    /**
     * Represents a while-loop region in the graph. Contains all ops organized
     * by their role in the loop execution cycle.
     */
    static class WhileLoopRegion {
        String frameName;
        List<String> mergeOps;       // Merge ops that start the loop
        List<String> condOps;        // Ops between Merge outputs and LoopCond (ordered)
        String loopCondOp;           // The LoopCond op
        List<String> switchOps;      // Switch ops (one per loop var)
        List<String> bodyOps;        // Body ops in execution order
        List<String> nextIterOps;    // NextIteration ops
        List<String> exitOps;        // Exit ops
        // Loops nested in this one's condition or body, keyed by the nested loop's first Merge.
        // That Merge stands in condOps or bodyOps for the whole nested loop, which runs to
        // completion there; none of the nested loop's ops are in this region's own lists.
        Map<String, WhileLoopRegion> nestedRegions = new LinkedHashMap<>();
        Map<String, String> nestedRegionFrames = new LinkedHashMap<>();
        WhileLoopRegion parent;

        /** This region's ops and those of every loop nested in it. */
        Set<String> allOpsDeep() {
            Set<String> all = allOps();
            for (WhileLoopRegion nested : nestedRegions.values()) {
                all.addAll(nested.allOpsDeep());
            }
            return all;
        }

        Set<String> allOps() {
            Set<String> all = new HashSet<>();
            all.addAll(mergeOps);
            all.addAll(condOps);
            if (loopCondOp != null) all.add(loopCondOp);
            all.addAll(switchOps);
            all.addAll(bodyOps);
            all.addAll(nextIterOps);
            all.addAll(exitOps);
            return all;
        }
    }

    private void executeTensorArrayNode(ExecutionNode node, Map<String, SDValue> variableValues,
                                         DifferentialFunction op, Set<String> allRequired) {
        // Convert to VarId-based approach for tensor array operations
        // This maintains compatibility with existing tensor array handling

        FrameIter frameIter = new FrameIter(OUTER_FRAME, 0, null);
        Set<VarId> opInputs = new HashSet<>();
        Set<VarId> allIterInputs = new HashSet<>();

        // Convert string-based inputs to VarIds for tensor array compatibility
        for (String inputVar : node.getInputVariables()) {
            VarId vid = new VarId(inputVar, OUTER_FRAME, 0, null);
            // Store the variable value in nodeValueOutputs for tensor array ops
            SDValue value = variableValues.get(inputVar);
            if (value != null) {
                putNodeValue(value, vid);
            }
            opInputs.add(vid);
        }

        try {
            ExecutionResult result = getOutputsHelperTensorArrayOps(op, frameIter, opInputs, allIterInputs, variableValues);

            // Store results back in variableValues and track for deallocation
            if (result.hasValues()) {
                Map<String, SDValue> outputs = result.getValueOutputs();
                for (Map.Entry<String, SDValue> entry : outputs.entrySet()) {
                    String varName = entry.getKey();
                    SDValue outputValue = entry.getValue();
                    variableValues.put(varName, outputValue);
                    addConsumerDependencies(outputValue, varName, allRequired);
                }
            } else if (result.hasSingle()) {
                List<String> outputNames = node.getOutputVariables();
                for (int i = 0; i < outputNames.size() && i < result.numResults(); i++) {
                    INDArray resultArray = result.resultAt(i);
                    if (resultArray != null) {
                        String varName = outputNames.get(i);
                        SDValue outputValue = SDValue.create(resultArray);
                        variableValues.put(varName, outputValue);
                        addConsumerDependencies(outputValue, varName, allRequired);
                    }
                }
            }
        } catch (Exception e) {
            throw new RuntimeException("Failed to execute tensor array operation " + node.getOperationName(), e);
        }
    }

    private void executeInvokeNode(ExecutionNode node, Map<String, SDValue> variableValues, Invoke invoke) {
        List<String> inputNames = node.getInputVariables();
        List<String> outputNames = node.getOutputVariables();

        // Collect input arrays and value inputs from variableValues
        Map<String, INDArray> placeholders = new LinkedHashMap<>();
        Map<String, SDValue> valuePlaceholders = new LinkedHashMap<>();

        boolean hasValues = false;
        for (String inputVar : inputNames) {
            SDValue val = variableValues.get(inputVar);
            if (val == null) {
                // Try constants/variables from the model
                INDArray arr = sameDiff.getArrForVarName(inputVar);
                if (arr != null) {
                    placeholders.put(inputVar, arr);
                }
            } else if (val.getSdValueType() == SDValueType.TENSOR) {
                placeholders.put(inputVar, val.getTensorValue());
            } else {
                hasValues = true;
                valuePlaceholders.put(inputVar, val);
            }
        }

        // If we have any non-tensor values, promote all inputs to value placeholders
        if (hasValues) {
            for (Map.Entry<String, INDArray> entry : placeholders.entrySet()) {
                valuePlaceholders.put(entry.getKey(), SDValue.create(entry.getValue()));
            }
            placeholders.clear();
        }

        ExecutionResult result = Invoke.doInvoke(invoke, placeholders, valuePlaceholders);

        // Store results in variableValues
        if (result.hasValues()) {
            Map<String, SDValue> valueOutputs = result.getValueOutputs();
            for (Map.Entry<String, SDValue> entry : valueOutputs.entrySet()) {
                variableValues.put(entry.getKey(), entry.getValue());
            }
        } else if (result.hasSingle()) {
            for (int i = 0; i < outputNames.size() && i < result.numResults(); i++) {
                INDArray arr = result.resultAt(i);
                if (arr != null) {
                    variableValues.put(outputNames.get(i), SDValue.create(arr));
                }
            }
        }
    }

    private void executeRegularOperation(ExecutionNode node, Map<String, SDValue> variableValues,
                                         Set<String> allRequired, List<Listener> listeners,
                                         At at, MultiDataSet batch) {
        String opName = node.getOperationName();
        SameDiffOp sameDiffOp = sameDiff.getOps().get(opName);
        DifferentialFunction op = sameDiffOp.getOp();

        // Reuse OpContext from pool when available, avoiding native alloc/dealloc per op.
        long tOpCtx0 = TIMING_ENABLED ? System.nanoTime() : 0;
        Deque<OpContext> pool = opContextPool;
        OpContext opContext = pool.pollFirst();
        if (opContext == null) {
            opContext = Nd4j.getExecutioner().buildContext();
        }
        if (TIMING_ENABLED) timing.opContextAcquireNs += System.nanoTime() - tOpCtx0;

        // Prepare inputs
        long tInput0 = TIMING_ENABLED ? System.nanoTime() : 0;
        String[] argNames = op.argNames();
        if (argNames == null || argNames.length == 0) {
            // Safety check: if no input names are available but the operation requires inputs,
            // throw an exception to prevent native code crashes from null/uninitialized pointers.
            if (op instanceof CustomOp) {
                CustomOpDescriptor desc = ((CustomOp) op).getDescriptor();
                // getNumInputs() returns -1 for variadic, 0 for no inputs required, >0 for fixed number
                if (desc != null && desc.getNumInputs() > 0) {
                    throw new IllegalStateException("Operation " + opName + " (" + op.opName() +
                            ") has no registered input variable names, but descriptor requires " +
                            desc.getNumInputs() + " inputs. This indicates an improperly constructed operation. " +
                            "Ensure all required inputs are connected before execution.");
                }
            }
        }
        if (argNames != null && argNames.length > 0) {
            INDArray[] inputArrays = new INDArray[argNames.length];

            for (int i = 0; i < argNames.length; i++) {
                String argName = argNames[i];
                SDValue argValue = variableValues.get(argName);

                if (argValue == null) {
                    // Start of fix: Manually resolve Merge op outputs if not found
                    SDVariable argVar = sameDiff.getVariable(argName);
                    if (argVar != null && argVar.getCreator() != null) {
                        SameDiffOp producerOp = sameDiff.getOps().get(argVar.getCreator().getOwnName());
                        if (producerOp != null && producerOp.getOp() instanceof Merge) {
                            for (String mergeInputName : producerOp.getInputsToOp()) {
                                if(variableValues.containsKey(mergeInputName)) {
                                    SDValue v = variableValues.get(mergeInputName);
                                    if (v != null) {
                                        argValue = v;
                                        variableValues.put(argName, argValue); // Cache the resolved value
                                        break;
                                    }
                                }
                            }
                        }
                    }
                    // End of fix
                }

                if (argValue == null) {
                    // This can happen if a variable is an output of a control flow op (like Switch) and that branch was not taken
                    SDVariable variable = sameDiff.getVariable(argName);
                    if (variable != null && (variable.isConstant() || variable.getVariableType() == VariableType.VARIABLE)) {
                        inputArrays[i] = getConstantOrVariable(argName);
                    } else {
                        inputArrays[i] = null;
                    }
                } else {
                    switch (argValue.getSdValueType()) {
                        case TENSOR:
                            inputArrays[i] = argValue.getTensorValue();
                            break;
                        case LIST:
                            // For list values, try to use the first non-null, non-closed element
                            List<INDArray> list = argValue.getListValue();
                            inputArrays[i] = null;  //Default to null
                            if (list != null && !list.isEmpty()) {
                                for (INDArray arr : list) {
                                    if (arr != null && !arr.wasClosed()) {
                                        inputArrays[i] = arr;
                                        break;
                                    }
                                }
                            }
                            break;
                        default:
                            throw new IllegalStateException("Unsupported SDValue type for op " + opName + " input " + argName + ": " + argValue.getSdValueType());
                    }
                }

                // Centralized check for null or closed arrays, performed immediately after resolving each input.
                // This prevents nulls from ever reaching the OpContext.
                if (inputArrays[i] != null && inputArrays[i].wasClosed()) {
                    throw new ND4JIllegalStateException("Input array was closed! For argument '" + argName + "' at index " + i + " for op '" + op.getOwnName() + "' (" + op.opName() + ") with id " + inputArrays[i].getId());
                }

                // Use-after-free corruption checks for scalar INT64 arrays.
                // Guarded by isDebug() because getLong(0) forces a D→H sync on GPU,
                // causing thousands of GPU-blocking transfers per step.
                if (Nd4j.getEnvironment().isDebug() && inputArrays[i] != null && inputArrays[i].isScalar() && inputArrays[i].dataType() == DataType.INT64) {
                    long value = inputArrays[i].getLong(0);
                    // InteropDataBuffer magic number: 0xAB12CD34EF56 = 188097240559446
                    if (value == 0xAB12CD34EF56L) {
                        throw new ND4JIllegalStateException(
                            "USE-AFTER-FREE DETECTED: Input scalar at index " + i + " for op '" + op.getOwnName() +
                            "' contains InteropDataBuffer magic number (0xAB12CD34EF56). " +
                            "This indicates the array's data buffer was deallocated and the memory was reused. " +
                            "Variable name: '" + argName + "'. Array id: " + inputArrays[i].getId() + ". " +
                            "This is a critical memory management bug - please report this issue.");
                    }
                    if (value > 0x100000000000L && value != Long.MAX_VALUE && value != Long.MIN_VALUE) {
                        throw new ND4JIllegalStateException(
                            "USE-AFTER-FREE DETECTED: Input scalar at index " + i + " for op '" + op.getOwnName() +
                            "' contains pointer-like value: " + value + " (hex: 0x" + Long.toHexString(value) + "). " +
                            "This indicates the array's data buffer was deallocated and memory was reused for another allocation. " +
                            "Variable name: '" + argName + "'. Array id: " + inputArrays[i].getId() + ". " +
                            "Array wasClosed: " + inputArrays[i].wasClosed() + ". " +
                            "Data buffer address: 0x" + Long.toHexString(inputArrays[i].data().pointer().address()) + ". " +
                            "This is a critical memory management bug.");
                    }
                }
            }

            if (log.isInfoEnabled() && opName.contains("/then/")
                    && (opName.contains("embed_tokens/Gather") || opName.endsWith("/then//model/decoder/Reshape_output_0"))) {
                StringBuilder argDump = new StringBuilder();
                for (int i = 0; i < argNames.length; i++) {
                    SDValue av = variableValues.get(argNames[i]);
                    argDump.append(' ').append(argNames[i]).append('=')
                            .append(av == null ? (variableValues.containsKey(argNames[i]) ? "NULL_MARKER" : "ABSENT")
                                    : (av.getTensorValue() == null ? "NULL_TENSOR"
                                    : (av.getTensorValue().isEmpty() ? "EMPTY" : Arrays.toString(av.getTensorValue().shape()))))
                            .append("(resolved=").append(inputArrays[i] == null ? "null" : Arrays.toString(inputArrays[i].shape())).append(')');
                }
                log.info("PROBE then-frame Gather '{}' args:{}", opName, argDump);
            }

            for(int i = 0; i < inputArrays.length; i++) {
                if(inputArrays[i] == null) {
                    // Check if this null is from a Switch operation (inactive branch)
                    // In that case, we should skip this entire operation rather than throw an exception
                    String argName = argNames[i];
                    SDVariable argVar = sameDiff.getVariable(argName);
                    boolean isFromSwitch = false;
                    if (argVar != null && argVar.getCreator() != null) {
                        DifferentialFunction creator = argVar.getCreator();
                        if (creator instanceof Switch) {
                            isFromSwitch = true;
                        }
                    }
                    // Dead-path nulls are TRANSITIVE: an upstream op skipped on an
                    // inactive Switch branch publishes an explicit null marker
                    // (containsKey && null). Any op consuming such a marker is itself
                    // on the dead path and must skip — creator-type alone only covers
                    // DIRECT Switch consumers, making every second-level consumer a
                    // false "control flow management failure".
                    boolean deadPathMarker = variableValues.containsKey(argName)
                            && variableValues.get(argName) == null;

                    if (isFromSwitch || deadPathMarker) {
                        // This operation depends on an inactive Switch branch - skip execution
                        // The Merge node will select the output from the active branch
                        if (log.isTraceEnabled()) {
                            log.trace("Skipping operation {} because input {} is from inactive Switch branch",
                                    op.getOwnName(), argName);
                        }
                        // Return opContext to pool before returning
                        try {
                            opContext.purgeForReuse();
                            pool.offerFirst(opContext);
                        } catch (Exception e) {
                            try { opContext.close(); } catch (Exception ignored) {}
                            if (log.isTraceEnabled()) {
                                log.trace("Error returning OpContext to pool while skipping {}: {}", opName, e.getMessage());
                            }
                        }
                        // Store null for this operation's outputs so Merge can properly select the active branch
                        for (String outputName : node.getOutputVariables()) {
                            variableValues.put(outputName, null);
                        }
                        return; // Skip this operation entirely
                    }

                    // For non-Switch cases, this indicates a real problem
                    throw new ND4JIllegalStateException("Unexpected null input array at index " + i + " for operation '" +
                            op.getOwnName() + "' (op name: " + op.opName() + "). Input variable name: '" + argNames[i] + "'. " +
                            "This indicates a failure in control flow management, where a null from an inactive branch " +
                            "was propagated past a Merge node. \nDependent values for this operation:\n" +
                            getDependentValuesString(variableValues, argNames[i]));
                }
            }

            opContext.setInputArrays(inputArrays);
        }
        if (TIMING_ENABLED) timing.inputResolveNs += System.nanoTime() - tInput0;

        // Fire preOpExecution listener callback before executing the operation.
        // This matches the behavior of the old opPair-based execution path.
        if (listeners != null && !listeners.isEmpty()) {
            for (Listener l : listeners) {
                if (l.isActive(at.operation())) {
                    l.preOpExecution(sameDiff, at, sameDiffOp, opContext);
                }
            }
        }

        // Handle different operation types
        // NOTE: Do NOT call clearOpaqueNDArraysFromOpContext here!
        // The OpaqueNDArrays are cached in the INDArrays and shared with the OpContext's
        // OpaqueNDArrayArr. Closing them prematurely can cause dangling pointers and
        // heap corruption. The OpaqueNDArrays will be properly cleaned up when:
        // 1. The OpContext is closed (immediately after operation execution below)
        // 2. The INDArrays are garbage collected

        // Attach native workspace to OpContext if available - this allows C++ ops to
        // use bump allocation for internal temporaries instead of per-op malloc/cudaMalloc
        Pointer wsPtr = mmgr.getNativeWorkspacePointer();
        if (wsPtr != null) {
            opContext.attachWorkspace(wsPtr);
        }

        try {
            if (op instanceof CustomOp) {
                executeCustomOp((CustomOp) op, opContext, node, variableValues, allRequired);
            } else if (op instanceof Op) {
                executeStandardOp((Op) op, opContext, node, variableValues, allRequired);
            } else {
                throw new UnsupportedOperationException("Unsupported operation type: " + op.getClass().getName());
            }

            // View safety: if workspace-backed, replace view outputs with detached copies
            // to prevent dangling pointers when workspace resets on next scopeIn/scopeOut cycle
            if (mmgr.isWorkspaceBacked()) {
                List<String> viewCheckNames = node.getOutputVariables();
                for (String outName : viewCheckNames) {
                    SDValue val = variableValues.get(outName);
                    if (val != null && val.getSdValueType() == SDValueType.TENSOR) {
                        INDArray arr = val.getTensorValue();
                        if (arr != null && arr.isView()) {
                            try (MemoryWorkspace ws = Nd4j.getMemoryManager().scopeOutOfWorkspaces()) {
                                INDArray detached = arr.dup();
                                variableValues.put(outName, SDValue.create(detached));
                            }
                        }
                    }
                }
            }

            // Call listeners after operation execution
            if (listeners != null && !listeners.isEmpty()) {
                // Collect output arrays for the listener
                List<String> outputNames = node.getOutputVariables();
                INDArray[] outputArrays = new INDArray[outputNames.size()];
                for (int i = 0; i < outputNames.size(); i++) {
                    SDValue val = variableValues.get(outputNames.get(i));
                    outputArrays[i] = val != null ? val.getTensorValue() : null;
                }

                for (Listener l : listeners) {
                    if (l.isActive(at.operation())) {
                        l.opExecution(sameDiff, at, batch, sameDiffOp, opContext, outputArrays);

                        // Also call activationAvailable for each output
                        for (int i = 0; i < outputNames.size(); i++) {
                            if (outputArrays[i] != null) {
                                l.activationAvailable(sameDiff, at, batch, sameDiffOp, outputNames.get(i), outputArrays[i]);
                            }
                        }
                    }
                }
            }
        } finally {
            // Detach workspace before returning OpContext to pool.
            // Do NOT commit() here - the op has already been enqueued on the CUDA stream.
            // Calling commit() per-op forces a GPU sync which serializes all work.
            if (wsPtr != null) {
                opContext.detachWorkspace();
            }

            // Return OpContext to pool after purging, avoiding native alloc/dealloc overhead.
            // purge() clears input/output arrays but keeps the native context alive for reuse.
            try {
                opContext.purgeForReuse();
                opContextPool.offerFirst(opContext);
            } catch (Exception e) {
                try { opContext.close(); } catch (Exception ignored) {}
                if (log.isTraceEnabled()) {
                    log.trace("Error returning OpContext to pool for {}: {}", opName, e.getMessage());
                }
            }
        }
    }

    private void executeCustomOp(CustomOp customOp, OpContext opContext, ExecutionNode node,
                                 Map<String, SDValue> variableValues, Set<String> allRequired) {
        DynamicCustomOp dynOp = (DynamicCustomOp) customOp;

        // Set op arguments (NOT input arrays - they are already set by executeRegularOperation)
        // customOp.inputArguments() returns stale arrays from graph import/construction,
        // NOT the arrays from the current execution context. The correct inputs were
        // already set by executeRegularOperation via opContext.setInputArrays(inputArrays).
        // Only set arguments when non-empty to avoid unnecessary array allocations and JNI calls.
        opContext.setIArguments(dynOp.iArgs());
        opContext.setTArguments(dynOp.tArgs());
        opContext.setDArguments(dynOp.dArgs());
        opContext.setBArguments(dynOp.bArgs());
        opContext.setSArguments(dynOp.sArgs());

        // assign writes y into x, its first input: SDVariable.put assigns each slice through a view
        // of the array it updates, which an output of its own would leave untouched.
        if (customOp instanceof Assign && opContext.getInputArrays().size() > 1) {
            INDArray target = opContext.getInputArray(0);
            opContext.setOutputArray(0, target);
            Nd4j.exec(dynOp, opContext);
            String outputName = node.getOutputVariables().get(0);
            SDValue outputValue = SDValue.create(target);
            variableValues.put(outputName, outputValue);
            addConsumerDependencies(outputValue, outputName, allRequired);
            return;
        }

        // Calculate output shapes with caching: for autoregressive generation, most ops
        // have identical input shapes across decode steps. Cache by (opName + input shapes + args).
        // Ops with OpTraits.DYNAMIC_OUTPUT_SIZE (content-sized output, e.g. Where, unique,
        // segment_sum, confusion_matrix, bincount) are never cacheable.
        // Ops with INT/LONG inputs (reshape, permute, create, etc.) ARE cacheable but we
        // include the actual input values in the cache key to handle different values correctly.
        boolean isDataDependent = isDataDependentOutputOp(customOp.opName());
        boolean cacheable = !isDataDependent;
        boolean hasIntLongInputs = false;
        if (cacheable) {
            List<INDArray> cacheCheckInputs = opContext.getInputArrays();
            for (int ci = 0; ci < cacheCheckInputs.size(); ci++) {
                INDArray cin = cacheCheckInputs.get(ci);
                if (cin != null && (cin.dataType() == DataType.INT || cin.dataType() == DataType.LONG)) {
                    hasIntLongInputs = true;
                    break;
                }
            }
        }

        // For ops with INT/LONG inputs, sync those inputs from device to host BEFORE
        // Check shape cache FIRST before syncing INT/LONG arrays.
        // This avoids expensive device-to-host sync for cache hits (majority of ops).
        long tShape0 = TIMING_ENABLED ? System.nanoTime() : 0;
        List<DataBuffer> outShape = null;
        Map<ShapeCacheKey, List<DataBuffer>> shapeCache = null;
        ShapeCacheKey shapeKey = null;
        if (cacheable) {
            shapeCache = outputShapeCache;
            shapeKey = computeShapeKey(customOp.opName(), opContext);
            outShape = shapeCache.get(shapeKey);
        }

        if (outShape != null) {
            // Cache hit - no need for INT/LONG sync or shape calculation
            if (TIMING_ENABLED) {
                timing.shapeCacheHits++;
                timing.intLongSyncSkipCount++;
            }
        } else {
            // Cache miss - need to sync INT/LONG arrays and calculate shape
            // INT/LONG arrays need device-to-host sync before C++ shape functions can read them.
            // Optimizations:
            // 1. Skip sync for constant buffers - their host data is always current.
            // 2. Only sync small arrays (length <= 32) - these carry shape/axis parameters.
            // 3. DYNAMIC_OUTPUT_SIZE ops (Where, unique, segment_sum, ...) always need full sync.
            long tSync0 = TIMING_ENABLED ? System.nanoTime() : 0;
            if (hasIntLongInputs || isDataDependent) {
                boolean needsSync = isDataDependent;
                if (!needsSync) {
                    List<INDArray> inputArrays = opContext.getInputArrays();
                    for (int i = 0; i < inputArrays.size(); i++) {
                        INDArray in = inputArrays.get(i);
                        if (in != null && !in.isEmpty() && in.data() != null && !in.data().wasClosed()
                                && (in.dataType() == DataType.INT || in.dataType() == DataType.LONG
                                || in.dataType() == DataType.BOOL)
                                && !in.data().isConstant()
                                && in.length() <= 32) {
                            needsSync = true;
                            break;
                        }
                    }
                }
                if (needsSync) {
                    if (TIMING_ENABLED) timing.intLongSyncCount++;
                    // No stream drain: each forced host read below waits for that buffer's writer.
                    NativeOps syncNativeOps = NativeOpsHolder.getInstance().getDeviceNativeOps();
                    // DSP gate: if DSP owns the current thread (capture or replay),
                    // pre-shape-calc D2H on protected buffers would either break
                    // graph capture or race the replay handle. Skip per-buffer.
                    final boolean dspOwnsThread = syncNativeOps.dspIsOwned();
                    List<INDArray> inputArrays = opContext.getInputArrays();
                    for (int i = 0; i < inputArrays.size(); i++) {
                        INDArray in = inputArrays.get(i);
                        if (in != null && !in.isEmpty() && in.data() != null && !in.data().wasClosed()
                                && (in.dataType() == DataType.INT || in.dataType() == DataType.LONG
                                || in.dataType() == DataType.BOOL)
                                && !in.data().isConstant()) {
                            if (isDataDependent || in.length() <= 32) {
                                OpaqueDataBuffer opaque = in.data().opaqueBuffer();
                                if (dspOwnsThread && syncNativeOps.dbDspProtects(opaque)) {
                                    continue;
                                }
                                syncNativeOps.dbForceSyncToPrimary(opaque);
                            }
                        }
                    }
                } else {
                    if (TIMING_ENABLED) timing.intLongSyncSkipCount++;
                }
            }
            if (TIMING_ENABLED) timing.intLongSyncNs += System.nanoTime() - tSync0;

            if (TIMING_ENABLED) timing.shapeCacheMisses++;

            // Calculate shape outside workspace scope so shape buffers are heap-allocated
            try (MemoryWorkspace ws = Nd4j.getMemoryManager().scopeOutOfWorkspaces()) {
                outShape = dynOp.calculateOutputShape(opContext);
            }
            if (outShape == null || outShape.isEmpty()) {
                throw new IllegalStateException("No output shapes calculated for op: " + customOp.opName());
            }
            if (cacheable && shapeCache != null) {
                shapeCache.put(shapeKey, outShape);
            }
        }
        if (TIMING_ENABLED) timing.shapeCalcNs += System.nanoTime() - tShape0;

        // Allocate output arrays
        long tAlloc0 = TIMING_ENABLED ? System.nanoTime() : 0;
        List<String> outputNames = node.getOutputVariables();
        INDArray[] outputArrays = new INDArray[outShape.size()];

        // Check if op needs zeroed output buffers (sparse output ops like where, scatter_nd, unique)
        boolean requiresZeroed = customOp.requiresZeroedOutput();

        // Get input arrays for potential view creation
        List<INDArray> inputArrays = opContext.getInputArrays();

        // Special handling for reshape: check if view is possible.
        // reshape and reshape_no_copy encode their order in different iArg positions.
        boolean isReshapeNoCopyOp = "reshape_no_copy".equals(customOp.opName());
        boolean isReshapeOp = "reshape".equals(customOp.opName()) || isReshapeNoCopyOp;
        INDArray reshapeView = null;
        char reshapeOrder = 'c';
        if (isReshapeOp && inputArrays != null && !inputArrays.isEmpty() && outShape.size() == 1) {
            if (TIMING_ENABLED) timing.reshapeTotal++;
            INDArray reshapeInput = inputArrays.get(0);
            if (reshapeInput != null && !reshapeInput.isEmpty()) {
                long[] iArgs = customOp.iArgs();
                // Determine order from the op-specific iArg contract, defaulting to C order
                // for shape-tensor variants that do not carry an order marker.
                if (iArgs != null && iArgs.length > 0) {
                    if (isReshapeNoCopyOp) {
                        long marker = iArgs[iArgs.length - 1];
                        if (marker == ReshapeNoCopy.RESHAPE_NO_COPY_C_ORDER_MARKER) {
                            reshapeOrder = 'c';
                        } else if (marker == ReshapeNoCopy.RESHAPE_NO_COPY_F_ORDER_MARKER) {
                            reshapeOrder = 'f';
                        } else {
                            throw new ND4JIllegalStateException("Invalid reshape_no_copy order marker: " + marker);
                        }
                    } else {
                        // reshape stores -order (negative of 'c' or 'f') as its first iArg.
                        reshapeOrder = (char) -iArgs[0];
                    }
                }
                boolean isFOrder = (reshapeOrder == 'f');
                long[] targetShape = Shape.shape(outShape.get(0).asLong());
                // The view takes its strides from the input (numpy's no-copy reshape), not the
                // target shape's canonical strides: a permuted input whose axes the reshape keeps
                // apart stays strided, and canonical strides would read it in storage order.
                reshapeView = Shape.newShapeNoCopy(reshapeInput, targetShape, isFOrder);
                if (TIMING_ENABLED) {
                    if (reshapeView != null) timing.reshapeViewUsed++;
                    else timing.reshapeViewSkipped++;
                }
            }
        }

        try {
            for (int i = 0; i < outShape.size(); i++) {
                DataBuffer shapeBuffer = outShape.get(i);
                long[] shapeInfo = shapeBuffer.asLong();

                // Special case: reshape with view possible
                if (reshapeView != null && i == 0) {
                    outputArrays[i] = reshapeView;
                    continue;
                }

                // Check if C++ shape function indicates output should be a view of an input
                int copyOffsetInputIndex = ArrayOptionsHelper.getCopyOffsetInputIndex(shapeInfo);
                if (copyOffsetInputIndex >= 0 && inputArrays != null && copyOffsetInputIndex < inputArrays.size()) {
                    // View case: create output sharing the specified input's buffer and offset
                    INDArray input = inputArrays.get(copyOffsetInputIndex);
                    long[] actualShape = Shape.shape(shapeInfo);
                    long[] strides = Shape.stride(shapeInfo);
                    char ordering = Shape.order(shapeInfo);

                    // Create output as a view sharing the input's buffer at the input's offset
                    outputArrays[i] = Nd4j.create(input.data(), actualShape, strides, input.offset(), ordering, true);
                } else if (Shape.isEmpty(shapeInfo) || Shape.order(shapeInfo) != 'c') {
                    // Preserve descriptor-only layout metadata that shape-only allocation drops:
                    // ARRAY_EMPTY for empty arrays and F-order strides/order for non-C outputs.
                    boolean isOutput = i < outputNames.size() && allRequired.contains(outputNames.get(i));
                    outputArrays[i] = mmgr.allocateFromDescriptor(isOutput, shapeBuffer, requiresZeroed);
                } else {
                    // Standard case: allocate new array (including empty arrays with 0 dimensions)
                    DataType dt = Shape.dataType(shapeInfo);
                    long[] actualShape = Shape.shape(shapeInfo);

                    boolean isOutput = i < outputNames.size() && allRequired.contains(outputNames.get(i));
                    outputArrays[i] = mmgr.allocate(isOutput, dt, actualShape, requiresZeroed);
                }

                if (Nd4j.getEnvironment().isDebugAndVerbose()) {
                    // A zero-length output is empty whether or not its descriptor says so: a shape
                    // function may describe one without ARRAY_EMPTY (shape_of of a scalar), the
                    // allocator marks it, and native code counts either as empty.
                    boolean descriptorEmpty = Shape.isEmpty(shapeInfo) || Shape.length(shapeInfo) == 0;
                    INDArray allocated = outputArrays[i];
                    if (allocated == null || (allocated.isEmpty() || allocated.length() == 0) != descriptorEmpty) {
                        throw new ND4JIllegalStateException(
                                "Output allocation does not match calculated descriptor for op '" +
                                        customOp.opName() + "' output " + i +
                                        ": descriptor=" + Arrays.toString(shapeInfo) +
                                        ", allocated=" + (allocated == null ? "null" :
                                        Arrays.toString(allocated.shapeInfoJava())));
                    }
                    long[] allocatedJavaShapeInfo = allocated.shapeInfoJava();
                    DataBuffer allocatedNativeShapeBuffer = allocated.shapeInfoDataBuffer();
                    long[] allocatedNativeShapeInfo = allocatedNativeShapeBuffer == null
                            ? null : allocatedNativeShapeBuffer.asLong();
                    if (!Arrays.equals(allocatedJavaShapeInfo, allocatedNativeShapeInfo)) {
                        throw new ND4JIllegalStateException(
                                "Output allocation has divergent Java/native shape descriptors for op '" +
                                        customOp.opName() + "' output " + i +
                                        ": requested=" + Arrays.toString(shapeInfo) +
                                        ", java=" + Arrays.toString(allocatedJavaShapeInfo) +
                                        ", native=" + Arrays.toString(allocatedNativeShapeInfo));
                    }
                    if (!descriptorEmpty && (allocated.data() == null
                            || allocated.data().length() < Shape.length(shapeInfo))) {
                        throw new ND4JIllegalStateException(
                                "Non-empty output allocation has no usable backing buffer for op '" +
                                        customOp.opName() + "' output " + i +
                                        ": descriptor=" + Arrays.toString(shapeInfo) +
                                        ", bufferLength=" + (allocated.data() == null ? -1 :
                                        allocated.data().length()));
                    }
                    if (!descriptorEmpty) {
                        OpaqueDataBuffer opaque = allocated.data().opaqueBuffer();
                        boolean opaqueMissing = opaque == null || opaque.isNull();
                        Pointer primary = opaqueMissing ? null : Nd4j.getNativeOps().dbPrimaryBuffer(opaque);
                        Pointer special = opaqueMissing ? null : Nd4j.getNativeOps().dbSpecialBuffer(opaque);
                        boolean primaryMissing = primary == null || primary.isNull();
                        boolean specialMissing = special == null || special.isNull();
                        if (opaqueMissing || (primaryMissing && specialMissing)) {
                            throw new ND4JIllegalStateException(
                                    "Non-empty output allocation has no native storage for op '" +
                                            customOp.opName() + "' output " + i +
                                            ": descriptor=" + Arrays.toString(shapeInfo) +
                                            ", arrayId=" + allocated.getId() +
                                            ", opaqueAddress=" + (opaqueMissing ? 0 : opaque.address()) +
                                            ", primaryMissing=" + primaryMissing +
                                            ", specialMissing=" + specialMissing);
                        }
                    }
                }
            }

            opContext.setOutputArrays(outputArrays);
        } finally {
            // Shape buffers from calculateOutputShape() are CACHED by ConstantShapeHelper - do not close.
        }
        if (TIMING_ENABLED) timing.memAllocNs += System.nanoTime() - tAlloc0;

        // Re-sync input arrays to device after calculateOutputShape().
        // Shape functions (e.g. Where) call syncToHost() on inputs to read data values,
        // which marks the host buffer as primary. The GPU kernel then accesses a stale
        // device buffer, producing wrong results (e.g. Where selects wrong branch →
        // broadcast_to gets [1,1] instead of [1,32]). Re-syncing ensures device buffers
        // are current before the kernel launches.
        //
        // DSP gate: dspShouldSkipResync is true iff DSP owns the current thread AND the
        // buffer is DSP-protected. In that case DSP's own capture path already baked the
        // correct H2D into the replay handle; issuing a second H2D here inserts a stray
        // stream-0 memcpy node (during capture) or races the replay launch. Skip it.
        if (isDataDependent) {
            NativeOps nativeOps = NativeOpsHolder.getInstance().getDeviceNativeOps();
            List<INDArray> syncInputs = opContext.getInputArrays();
            for (int si = 0; si < syncInputs.size(); si++) {
                INDArray in = syncInputs.get(si);
                if (in != null && !in.isEmpty() && in.data() != null && !in.data().wasClosed()) {
                    OpaqueDataBuffer opaque = in.data().opaqueBuffer();
                    if (nativeOps.dspShouldSkipResync(opaque)) {
                        continue;
                    }
                    nativeOps.dbSyncToSpecial(opaque);
                }
            }
        }

        // Execute the operation
        // DIAGNOSTIC: check if inputs are closed right before exec
        {
            List<INDArray> preExecInputs = opContext.getInputArrays();
            for (int di = 0; di < preExecInputs.size(); di++) {
                INDArray dArr = preExecInputs.get(di);
                if (dArr != null && dArr.wasClosed()) {
                    String opNameDiag = customOp.opName();
                    String ownNameDiag = dynOp.getOwnName();
                    log.warn("DIAG-PRE-EXEC: Op '{}' ({}) input[{}] is CLOSED right before Nd4j.exec. " +
                            "id={} identityHash={} shape={} dtype={}",
                            ownNameDiag, opNameDiag, di, dArr.getId(),
                            System.identityHashCode(dArr),
                            Arrays.toString(dArr.shape()), dArr.dataType());
                    String[] diagArgNames = dynOp.argNames();
                    if (diagArgNames != null && di < diagArgNames.length) {
                        INDArray modelArr = sameDiff.getArrForVarName(diagArgNames[di]);
                        log.warn("DIAG-PRE-EXEC:   model array for '{}': closed={} id={} identityHash={} sameObject={}",
                                diagArgNames[di],
                                modelArr == null ? "null" : modelArr.wasClosed(),
                                modelArr == null ? -1 : modelArr.getId(),
                                modelArr == null ? -1 : System.identityHashCode(modelArr),
                                modelArr == dArr);
                    }
                }
            }
        }
        long tExec0 = TIMING_ENABLED ? System.nanoTime() : 0;
        INDArray[] execOutputArrays = execWithThreadRandom(dynOp, opContext);
        if (TIMING_ENABLED) {
            timing.nativeExecNs += System.nanoTime() - tExec0;
            timing.opCount++;
        }

        // After exec, use the arrays actually written by the executor.
        // On multi-GPU systems, ensureDeviceCoherency may replace output arrays in opContext
        // with fresh device-local copies (e.g. when the op migrates from device 0 to device 1).
        // The local outputArrays[] still holds the original (pre-migration) device-0 arrays,
        // which were never written to.  Use execOutputArrays[] — the return value from exec —
        // which reflects whatever is currently in opContext after the op ran.
        // Fall back to outputArrays[i] only when execOutputArrays is shorter (shouldn't happen).
        final INDArray[] effectiveOutputs = (execOutputArrays != null && execOutputArrays.length >= outputArrays.length)
                ? execOutputArrays : outputArrays;

        // Release any pre-exec output arrays that were replaced by ensureDeviceCoherency.
        // When an op migrates to a different device, ensureDeviceCoherency allocates fresh
        // device-local output buffers and replaces them in opContext.  The original arrays
        // (in outputArrays[]) were allocated by this method and are not referenced anywhere
        // else — they must be freed immediately to prevent GPU OOM.
        // Skip if effectiveOutputs IS outputArrays (no migration happened).
        //
        // DSP gate: dspShouldDeferClose is true iff (a) the buffer is DSP-protected
        // (frozen-plan ref or constant) OR (b) DSP owns the thread. Either condition
        // means freeing here would yank memory out from under a live replay handle.
        // Defer the close — the buffer will be reaped by the plan destructor or the
        // Java use-tracker once DSP releases its reference.
        if (effectiveOutputs != outputArrays) {
            NativeOps closeNativeOps = NativeOpsHolder.getInstance().getDeviceNativeOps();
            for (int i = 0; i < outputArrays.length; i++) {
                INDArray preExecArr = outputArrays[i];
                if (preExecArr == null || preExecArr.wasClosed()) continue;
                // Only close if it's not a view (views share another array's buffer;
                // closing would corrupt the source) and not already the effective output.
                boolean isEffective = (i < effectiveOutputs.length && effectiveOutputs[i] == preExecArr);
                if (!isEffective && !preExecArr.isView()) {
                    OpaqueDataBuffer preOpaque = preExecArr.data() != null ? preExecArr.data().opaqueBuffer() : null;
                    if (preOpaque != null && closeNativeOps.dspShouldDeferClose(preOpaque)) {
                        continue;
                    }
                    try {
                        preExecArr.close();
                    } catch (Exception e) {
                        // Non-fatal: log and continue
                        log.warn("executeCustomOp: failed to close orphaned pre-exec output[{}]: {}", i, e.getMessage());
                    }
                }
            }
        }

        // Store results and track for deallocation
        long tStore0 = TIMING_ENABLED ? System.nanoTime() : 0;
        for (int i = 0; i < effectiveOutputs.length && i < outputNames.size(); i++) {
            SDValue outputValue = SDValue.create(effectiveOutputs[i]);
            variableValues.put(outputNames.get(i), outputValue);

            // Add to arrayUseTracker so it can be released when no longer needed
            String varName = outputNames.get(i);
            addConsumerDependencies(outputValue, varName, allRequired);
        }
        if (TIMING_ENABLED) timing.resultStoreNs += System.nanoTime() - tStore0;
    }

    private void executeStandardOp(Op op, OpContext opContext, ExecutionNode node,
                                   Map<String, SDValue> variableValues, Set<String> allRequired) {

        // For reduce ops with axis as second input, extract dimensions before shape calculation.
        // TF semantics: empty axis = no reduction (return input unchanged).
        if (op instanceof ReduceOp && ((ReduceOp) op).getOpType() != Op.Type.REDUCE3
                && opContext.getInputArrays().size() >= 2) {
            handleReduceOpAxis(op, opContext);
        }

        // Handle empty reduce: allocate output with input shape, skip shape calculation
        boolean emptyReduce = (op instanceof BaseReduceOp) && ((BaseReduceOp) op).isEmptyReduce();

        List<String> outputNames = node.getOutputVariables();
        INDArray outputArray = null;

        if (emptyReduce) {
            // TF semantics: empty axis = no reduction, output shape = input shape.
            // Output DTYPE must agree with whatever each family's native
            // LegacyReduce{Same,Float,Bool,Long}Op.cpp identity branch actually
            // produces -- NOT with calculateOutputDataTypes() in general.
            //
            // Bool/Long families (Any/All/CountNonZero/CountZero/
            // matchConditionCount) ALWAYS force BOOL/LONG output at the native
            // layer, in both the identity branch
            // (ShapeBuilders::copyShapeInfoWithNewType(inShape, BOOL/INT64)) and
            // the normal non-identity branch (evalReduceShapeInfo's
            // explicit-dtype overload). That forced dtype is relied on by
            // downstream consumers/shape functions across every call, including
            // calls where the axes placeholder later turns out non-empty.
            // Allocating the identity branch with the raw input dtype instead
            // would make the SDVariable's actual runtime dtype disagree with its
            // own declared dtype (BaseReduceBoolOp/BaseReduceLongOp.
            // calculateOutputDataTypes()), so for these two families we route
            // through calculateOutputDataTypes() to force BOOL/LONG here too.
            //
            // Same/Float families are different: their native shape function
            // NEVER forces a dtype in EITHER branch (evalReduceShapeInfo's
            // no-explicit-dtype overload always preserves the raw input dtype),
            // even though BaseReduceFloatOp.calculateOutputDataTypes() declares
            // FP promotion for non-FP input on the Java-only static-dtype-
            // inference path. That Java-vs-native gap in the NORMAL reduction
            // case is pre-existing and out of scope here; using
            // calculateOutputDataTypes() for Same/Float would make the identity
            // branch pick up a promotion the native executor never actually
            // performs, diverging from the DSP/native path. So Same/Float (and
            // any other BaseReduceOp that isn't Bool/Long) keep the raw input
            // dtype, matching native ground truth exactly.
            long tAlloc0 = TIMING_ENABLED ? System.nanoTime() : 0;
            INDArray input = opContext.getInputArray(0);
            boolean isOutput = !outputNames.isEmpty() && allRequired.contains(outputNames.get(0));
            DataType outputDtype;
            if (op instanceof BaseReduceBoolOp || op instanceof BaseReduceLongOp) {
                List<DataType> inputDtypes = opContext.getInputArrays().stream()
                        .map(INDArray::dataType)
                        .collect(Collectors.toList());
                outputDtype = ((DifferentialFunction) op).calculateOutputDataTypes(inputDtypes).get(0);
            } else {
                outputDtype = input.dataType();
            }
            outputArray = mmgr.allocate(isOutput, outputDtype, input.shape());
            opContext.setOutputArray(0, outputArray);
            if (TIMING_ENABLED) timing.memAllocNs += System.nanoTime() - tAlloc0;

            if (op instanceof BaseReduceBoolOp || op instanceof BaseReduceLongOp) {
                // A straight dtype cast (outputArray.assign(input)) is WRONG for these two
                // families: it answers "is x nonzero" for every element, not the op's actual
                // per-element predicate. isinf(5.0) must be false, not cast(5.0 != 0) == true;
                // countNonZero(2.5) must be 1 (one nonzero element), not truncate-cast(2.5) == 2;
                // matchConditionCount's T-arg condition is dropped entirely by a cast. Instead,
                // run the op's own kernel (its real update()/postProcess()) over a synthetic
                // trailing unit axis -- mathematically identical to a true singleton reduction,
                // and the exact mechanism mirrored natively in
                // LegacyReduceBoolOp.cpp/LegacyReduceLongOp.cpp's identity branch so eager and
                // native/DSP execution agree. handleReduceOpAxis() set dimensions to null for
                // the empty-axis case; here we deliberately override that with the new trailing
                // axis index, which is NOT "reduce all" and is shape-compatible with the
                // input-shaped outputArray allocated above (rank+1 view, reduce 1 axis -> rank).
                int rank = input.rank();
                INDArray inputView = Nd4j.expandDims(input, rank);
                INDArray savedInput0 = opContext.getInputArray(0);
                long[] savedDimensions = ((DifferentialFunction) op).getDimensions();
                // This call is a genuine singleton reduction over the synthetic trailing
                // axis, NOT the identity no-op that isEmptyReduce() normally signals. If
                // the flag is left set, NativeOpExecutioner/CudaExecutioner's
                // exec(ReduceOp, OpContext) unconditionally short-circuits on
                // isEmptyReduce() to an x.equalShapes(z)-checked assign(): x here is the
                // rank+1 expanded view and z is the original (unexpanded) outputArray, so
                // that shape check throws ("x=[2, 3, 1], z=[2, 3]") before the real kernel
                // ever runs -- and even if the shapes happened to match, it would still
                // just perform the same cast this whole branch exists to avoid. Clear the
                // flag for the duration of this one call so the executioner runs the
                // op's real per-element kernel instead, then restore it: the op is still
                // logically an empty-axes reduction for every other caller/field read.
                boolean savedEmptyReduce = ((BaseReduceOp) op).isEmptyReduce();
                boolean savedKeepDims = ((BaseReduceOp) op).isKeepDims();
                try {
                    opContext.setInputArray(0, inputView);
                    ((DifferentialFunction) op).setDimensions(new long[]{rank});
                    ((BaseReduceOp) op).setEmptyReduce(false);
                    ((BaseReduceOp) op).setKeepDims(false);
                    Nd4j.exec(op, opContext);
                } finally {
                    opContext.setInputArray(0, savedInput0);
                    ((DifferentialFunction) op).setDimensions(savedDimensions);
                    ((BaseReduceOp) op).setEmptyReduce(savedEmptyReduce);
                    ((BaseReduceOp) op).setKeepDims(savedKeepDims);
                }
            } else {
                // Same/Float: cast-free passthrough IS the correct ONNX noop contract --
                // reducing a singleton with sum/mean/max/min/prod equals the value itself, so
                // no kernel execution is needed. Do NOT change this branch; only Bool/Long's
                // predicate-style ops diverge from a plain cast.
                //
                // Do the no-op copy directly instead of calling Nd4j.exec(op, opContext) below.
                // handleReduceOpAxis() set this op's dimensions to null for the empty-axis case,
                // but the legacy/native reduce executors have no "reduce over zero dimensions"
                // mode: a null/empty dimensions array means "reduce over ALL dimensions" to them
                // (e.g. Nd4j.sum(x) with no axis args), which is the opposite of TF/ONNX
                // noop_with_empty_axes semantics and is shape-incompatible with the
                // input-shaped (not scalar) outputArray allocated above. Calling exec here would
                // either write a scalar into outputArray[0] or be silently skipped, leaving the
                // rest of outputArray at its zero-initialized allocation - exactly the "Y[0] == 0.0
                // instead of the passed-through input value" failure this is fixing.
                outputArray.assign(input);
            }
        } else {
            // Calculate output shape outside workspace scope so shape buffers are heap-allocated
            long tShape0 = TIMING_ENABLED ? System.nanoTime() : 0;
            List<DataBuffer> outputShape;
            try (MemoryWorkspace ws = Nd4j.getMemoryManager().scopeOutOfWorkspaces()) {
                outputShape = ((BaseOp) op).calculateOutputShape(opContext);
            }
            if (outputShape == null || outputShape.isEmpty()) {
                throw new IllegalStateException("No output shape calculated for op: " + op.opName());
            }
            if (TIMING_ENABLED) {
                timing.shapeCalcNs += System.nanoTime() - tShape0;
                timing.shapeCacheMisses++; // standard ops don't use shape cache
            }

            long tAlloc0 = TIMING_ENABLED ? System.nanoTime() : 0;
            try {
                DataBuffer shapeBuffer = outputShape.get(0);
                boolean isOutput = !outputNames.isEmpty() && allRequired.contains(outputNames.get(0));
                outputArray = mmgr.allocateFromDescriptor(isOutput, shapeBuffer);

                opContext.setOutputArray(0, outputArray);
            } finally {
            }
            if (TIMING_ENABLED) timing.memAllocNs += System.nanoTime() - tAlloc0;
        }

        // Execute the operation (already done above via direct copy for the empty-reduce
        // no-op case; see the comment in the `if (emptyReduce)` branch).
        if (!emptyReduce) {
            long tExec0 = TIMING_ENABLED ? System.nanoTime() : 0;
            Nd4j.exec(op, opContext);
            if (TIMING_ENABLED) {
                timing.nativeExecNs += System.nanoTime() - tExec0;
                timing.opCount++;
            }
        }

        // Trace removed — use --debug flag for InferenceSession tracing

        // Store result and track for deallocation
        long tStore0 = TIMING_ENABLED ? System.nanoTime() : 0;
        if (!outputNames.isEmpty()) {
            SDValue outputValue = SDValue.create(outputArray);
            String varName = outputNames.get(0);
            variableValues.put(varName, outputValue);
            addConsumerDependencies(outputValue, varName, allRequired);
        }
        if (TIMING_ENABLED) timing.resultStoreNs += System.nanoTime() - tStore0;
    }

    private void handleReduceOpAxis(Op op, OpContext opContext) {
        if (opContext.getInputArrays().size() >= 2) {
            INDArray axisArray = opContext.getInputArray(1);
            // FIX: Check both isEmpty() flag AND length() == 0.
            // TF empty axis tensor has shape [0] with length 0, but may not have ARRAY_EMPTY flag set.
            if (axisArray.length() > 0 && !axisArray.isEmpty()) {
                long[] axis = axisArray.toLongVector();
                int rank = opContext.getInputArray(0).rank();
                axis = Shape.normalizeAxis(rank, axis);
                ((DifferentialFunction) op).setDimensions(axis);
                ((BaseReduceOp) op).setEmptyReduce(false);
            } else {
                ((DifferentialFunction) op).setDimensions(null);
                ((BaseReduceOp) op).setEmptyReduce(true);
            }
        }
    }


    @Override
    protected Map<String, INDArray> preprocessPlaceholders(Map<String, INDArray> placeholders, At at) {
        arrayUseTracker().clear();

        //We'll also use this method as a "pre execution" hook-in, to mark variables as something we should never deallocate
        //This occurs by never marking these "ConstantDep" and "VariableDep" instances as satisfied, so there's always
        // an unsatisfied dependency for them in the array use tracker
        //TODO we shouldn't be clearing this on every single iteration, in 99.5% of cases variables will be same as last iteration...
        for (SDVariable v : sameDiff.variables()) {
            if (v.getVariableType() == VariableType.CONSTANT) {
                INDArray arr = v.getArr();
                if (arr != null) {
                    arrayUseTracker().addDependency(SDValue.create(arr), new ConstantDep(v.name()));
                }
            } else if (v.getVariableType() == VariableType.VARIABLE) {
                INDArray arr = v.getArr();
                if (arr != null) {
                    arrayUseTracker().addDependency(SDValue.create(arr), new VariableDep(v.name()));
                }
            }
        }

        //Workaround for some TF/Keras based models that require explicit train/test as a placeholder
        boolean kerasWorkaround = false;
        // Cache inputs list to avoid iterating all 7000+ variables on every call
        List<String> phs = cachedInputsList;
        if (phs == null) {
            phs = sameDiff.inputs();
            cachedInputsList = phs;
        }
        if (phs != null && !phs.isEmpty()) {
            for (String s : phs) {
                if (s.endsWith(KERAS_TRAIN_TEST) && !placeholders.containsKey(s)) {
                    // The behaviour of some Keras layers (like GRU) differs depending on whether the model is training.
                    // We provide this value directly, unless the user has provided this manually
                    INDArray scalar = mmgr.allocate(false, DataType.BOOL).assign(at.operation().isTrainingPhase());
                    placeholders = new HashMap<>(placeholders); //Array might be singleton, or otherwise unmodifiable
                    placeholders.put(s, scalar);
                    kerasWorkaround = true;
                }
            }
        }


        if (placeholders == null || placeholders.isEmpty()) {
            return placeholders;
        }

        //Handle casting of the input array automatically.
        //The idea here is to avoid unexpected errors if the user (for example) tries to perform inference with a double
        // array for a float placeholder
        //TODO eventually we might have ops that support multiple input types, and hence won't need this casting
        Map<String, INDArray> out = new HashMap<>();
        for (Map.Entry<String, INDArray> e : placeholders.entrySet()) {
            Preconditions.checkState(sameDiff.hasVariable(e.getKey()), "Invalid placeholder passed for execution: " +
                    "No variable/placeholder with name %s exists", e.getKey());
            INDArray arr = e.getValue();
            SDValue arrValue = SDValue.create(arr);
            //First: check workspaces
            if (arr.isAttached()) {
                MemoryWorkspace ws = arr.data() == null ? null : arr.data().getParentWorkspace();
                if (ws != null && ws.getWorkspaceType() != MemoryWorkspace.Type.CIRCULAR) {
                    if (!ws.isScopeActive()) {
                        throw new ND4JIllegalStateException("Placeholder \"" + e.getKey() + "\" array uses leaked workspace pointer from workspace ["
                                + ws.getId() + "]: Workspace the array was defined in is no longer open.\nAll open workspaces: " + DefaultOpExecutioner.allOpenWorkspaces()
                                + "\n" + SCOPE_PANIC_MSG);
                    }

                    if (ws.getGenerationId() != arr.data().getGenerationId())
                        throw new ND4JIllegalStateException("Placeholder \"" + e.getKey() + "\" array uses outdated workspace pointer from workspace ["
                                + ws.getId() + "]: Workspace array was defined in has been closed and reopened at least once since array creation. Array WS iteration: " +
                                arr.data().getGenerationId() + ". Workspace current iteration: " +
                                ws.getGenerationId() + "\nAll open workspaces: " + DefaultOpExecutioner.allOpenWorkspaces() + "\n" + SCOPE_PANIC_MSG);
                }
            }


            //Second: cast the input to the required type
            //TODO For the casting case, we SHOULD actually deallocate this when we're done with it, which is usually sooner than "exec done"
            DataType dt = sameDiff.getVariable(e.getKey()).dataType();
            if (kerasWorkaround && e.getKey().endsWith(KERAS_TRAIN_TEST)) {
                arrayUseTracker().addDependency(arrValue, new ExecDoneDep());
            } else if (arr.dataType() == dt) {
                // A view's backing storage and descriptor are part of the op contract.
                // Packing it here changes raw-buffer ops (linear_copy/bitcast) and
                // prevents view-producing ops from aliasing the caller's storage.
                arrayUseTracker().addDependency(arrValue,
                        PlaceholderDep.builder()
                        .phName(e.getKey())
                        .frame(currentFrame).parentFrame(currParentFrame)
                        .build());
            } else {
                INDArray cast = mmgr.allocate(false, dt, arr.shape());
                cast.assign(arr);
                arr = cast;
                //This array CAN be deallocated once consumed, because of the cast
                //TODO we can likely close this sooner
                arrayUseTracker().addDependency(arrValue, ExecDoneDep.builder()
                        .frame(currentFrame)
                        .parentFrame(currParentFrame)
                        .build());
            }
            out.put(e.getKey(), arr);
        }

        return out;
    }

    /**
     * Lightweight placeholder type casting for the DynamicShapePlan fast path.
     * Only casts arrays whose dtype doesn't match the placeholder's declared dtype.
     * Skips the expensive arrayUseTracker iteration in preprocessPlaceholders.
     */
    protected Map<String, INDArray> castPlaceholderTypes(Map<String, INDArray> placeholders) {
        if (placeholders == null || placeholders.isEmpty()) {
            return placeholders;
        }
        Map<String, INDArray> out = null;
        List<INDArray> created = new ArrayList<>();
        Map<String, INDArray> newStaging = new HashMap<>();
        // Pinned shape handles can outlive the caller's active workspace.
        try (MemoryWorkspace ignored = Nd4j.getMemoryManager().scopeOutOfWorkspaces()) {
            for (Map.Entry<String, INDArray> e : placeholders.entrySet()) {
                INDArray source = e.getValue();
                if (source == null) continue;
                SDVariable var = sameDiff.getVariable(e.getKey());
                boolean cast = var != null && source.dataType() != var.dataType();
                // Preserve same-dtype views, including their full backing buffer,
                // offset and strides. Shared layout lowering owns their addressing.
                if (!cast) continue;
                if (out == null) out = new HashMap<>(placeholders);
                DataType target = var.dataType();
                INDArray copy = reusablePlaceholderStaging(e.getKey(), source, target);
                if (copy != null) {
                    // Same storage as the previous call: the plan's bound address is unchanged.
                    copy.assign(source);
                } else {
                    copy = source.castTo(target);
                    if (copy != source && !castPlaceholderBuffers.containsKey(copy)) {
                        // Register before publishing or attempting the next materialization.
                        pendingCastPlaceholderCloses.add(copy);
                        castPlaceholderBuffers.put(copy, copy.isEmpty() ? null : copy.data());
                        created.add(copy);
                        if (!copy.isEmpty()) newStaging.put(e.getKey(), copy);
                    }
                }
                out.put(e.getKey(), copy);
            }
        } catch (RuntimeException | Error failure) {
            // No new copy has reached DSP yet. Earlier calls' owners are unaffected.
            try {
                closeCastPlaceholderCopies(created);
            } catch (RuntimeException | Error cleanupFailure) {
                if (cleanupFailure != failure) failure.addSuppressed(cleanupFailure);
            }
            throw failure;
        }
        placeholderStaging.putAll(newStaging);
        return out != null ? out : placeholders;
    }

    /**
     * The staging array for {@code name} when it can absorb {@code source} in place: alive,
     * still session-owned, not aliased by a returned output or a failed rebind, and of the
     * same dtype and shape. Otherwise the entry is dropped (it is then reclaimed like any
     * other materialization once nothing borrows it) and null is returned.
     */
    private INDArray reusablePlaceholderStaging(String name, INDArray source, DataType target) {
        INDArray staging = placeholderStaging.get(name);
        if (staging == null) return null;
        DataBuffer owned = castPlaceholderBuffers.get(staging);
        boolean reusable = owned != null
                && !staging.wasClosed()
                && !owned.wasClosed()
                && staging.data() == owned
                && !castPlaceholdersUntilTeardown.contains(staging)
                && !source.isEmpty()
                && staging.dataType() == target
                && Arrays.equals(staging.shape(), source.shape())
                && source.data() != owned;
        if (reusable) return staging;
        placeholderStaging.remove(name);
        return null;
    }

    private boolean isCurrentPlaceholderStaging(INDArray copy) {
        for (INDArray staging : placeholderStaging.values()) {
            if (staging == copy) return true;
        }
        return false;
    }

    /** Close only unborrowed session allocations; caller inputs are never registered here. */
    protected void releaseUnretainedPlaceholderCopies(Map<String, INDArray> rawResults) {
        if (pendingCastPlaceholderCloses.isEmpty()) return;
        IdentityHashMap<DataBuffer, Boolean> protectedBuffers = new IdentityHashMap<>();
        if (dynamicShapePlanExecutor != null) {
            dynamicShapePlanExecutor.collectRetainedExternalInputBuffers(protectedBuffers);
        }
        IdentityHashMap<DataBuffer, Boolean> returnedBuffers = new IdentityHashMap<>();
        if (rawResults != null) {
            for (INDArray result : rawResults.values()) {
                if (result != null && !result.wasClosed() && !result.isEmpty()) {
                    returnedBuffers.put(result.data(), Boolean.TRUE);
                }
            }
        }
        List<INDArray> reclaimable = new ArrayList<>();
        for (INDArray copy : pendingCastPlaceholderCloses) {
            DataBuffer buffer = castPlaceholderBuffers.get(copy);
            if (buffer != null && returnedBuffers.containsKey(buffer)) {
                castPlaceholdersUntilTeardown.add(copy);
            }
            // The live staging buffer is reused next call; it is closed at teardown or
            // once it stops matching (reusablePlaceholderStaging drops it).
            if (isCurrentPlaceholderStaging(copy)) continue;
            if (!castPlaceholdersUntilTeardown.contains(copy)
                    && !protectedBuffers.containsKey(buffer)) reclaimable.add(copy);
        }
        closeCastPlaceholderCopies(reclaimable);
    }

    protected void releaseUnretainedPlaceholderCopiesAfterFailure(Throwable failure) {
        try {
            releaseUnretainedPlaceholderCopies(Collections.emptyMap());
        } catch (RuntimeException | Error cleanupFailure) {
            if (cleanupFailure != failure) failure.addSuppressed(cleanupFailure);
        }
    }

    /**
     * A native exception that escaped through JavaCPP leaves its message in this
     * thread's native error state, and the next op's pre-check would report it as
     * that op's own failure. Clear it; keep it as suppressed when it is not the
     * failure being thrown.
     */
    private static void consumeNativeErrorAfterFailure(Throwable failure) {
        try {
            NativeOps nativeOps = NativeOpsHolder.getInstance().getDeviceNativeOps();
            if (nativeOps.lastErrorCode() == 0) return;
            String nativeMessage = nativeOps.lastErrorMessage();
            nativeOps.clearLastError();
            if (nativeMessage == null || nativeMessage.isEmpty()) return;
            for (Throwable t = failure; t != null; t = t.getCause()) {
                if (t.getMessage() != null && t.getMessage().contains(nativeMessage)) return;
            }
            failure.addSuppressed(new IllegalStateException(
                    "Native error left by the failed DSP execution: " + nativeMessage));
        } catch (RuntimeException | Error cleanupFailure) {
            if (cleanupFailure != failure) failure.addSuppressed(cleanupFailure);
        }
    }

    private void closeCastPlaceholderCopies(Collection<INDArray> copies) {
        RuntimeException closeFailure = null;
        for (INDArray copy : copies) {
            try {
                DataBuffer buffer = castPlaceholderBuffers.get(copy);
                // Empty arrays have no allocation and their close() is intentionally a no-op.
                if (buffer != null) {
                    if (!copy.wasClosed()) copy.close();
                    if (!copy.wasClosed() || !buffer.wasClosed()) {
                        throw new IllegalStateException("Placeholder materialization close did not release storage");
                    }
                }
                // Never INDArray.equals/hashCode: they may read released device data.
                pendingCastPlaceholderCloses.removeIf(candidate -> candidate == copy);
                placeholderStaging.values().removeIf(candidate -> candidate == copy);
                castPlaceholderBuffers.remove(copy);
                castPlaceholdersUntilTeardown.remove(copy);
            } catch (RuntimeException e) {
                IllegalStateException one = new IllegalStateException(
                        "Failed to close owned placeholder materialization", e);
                if (closeFailure == null) closeFailure = one;
                else closeFailure.addSuppressed(one);
            }
        }
        if (closeFailure != null) throw closeFailure;
    }

    @Override
    protected Map<String, SDValue> postProcessOutputValues(Map<String, SDValue> output) {
        //For any queued (not yet processed) ops - mark them as satisfied, so we can deallocate any arrays
        // that are waiting on them
        if (dt.hasNewAllSatisfied()) {
            List<ExecStep> execSteps = dt.getNewAllSatisfiedList();
            for (ExecStep es : execSteps) {
                if (es.getType() == ExecType.OP) {
                    OpDep od = new OpDep(es.getName(), es.getFrameIter().getFrame(), es.getFrameIter().getIteration(), es.getFrameIter().getParentFrame());
                    arrayUseTracker().markSatisfied(od, true);
                }
            }
        }

        //Also mark "end of execution" for array dependency tracker. Mainly used for TensorArray arrays at present.
        //TODO Optimize for reduced memory for some TensorArray operations - i.e., close/deallocate earlier
        arrayUseTracker().markSatisfied(new ExecDoneDep(), true);
        if (arrayUseTracker().hasNewAllSatisfied()) {
            List<SDValue> l = arrayUseTracker().getNewAllSatisfiedList();
            for (SDValue value : l) {
                switch(value.getSdValueType()) {
                    case LIST:
                        for(INDArray arr : value.getListValue())
                            if(arr != null && !freedArrays().contains(arr.getId())) {
                                mmgr.release(arr);
                                freedArrays().add(arr.getId());
                            }
                        break;
                    case TENSOR:
                        if(!freedArrays().contains(value.getTensorValue().getId())) {
                            mmgr.release(value.getTensorValue());
                            freedArrays().add(value.getTensorValue().getId());
                        }
                        break;
                }
            }
        }

        return output;
    }



    @Override
    public ExecutionResult getOutputs(Pair<SameDiffOp, OpContext> opPair,
                                      FrameIter outputFrameIter,
                                      Set<VarId> opInputs,
                                      Set<VarId> allIterInputs,
                                      Set<String> constAndPhInputs,
                                      List<Listener> listeners,
                                      At at, MultiDataSet batch,
                                      Set<String> allReqVariables,
                                      Map<String, SDValue> otherPlaceHolders) {
        SameDiffOp op = opPair.getFirst();
        at.setFrameIter(outputFrameIter);
        if (listeners != null && listeners.size() > 0) {
            SameDiffOp sdOp = sameDiff.getOps().get(op.getOp().getOwnName());
            for (Listener l : listeners) {
                if (l.isActive(at.operation()))
                    l.preOpExecution(sameDiff, at, sdOp, opPair.getSecond());
            }
        }

        if(Nd4j.getEnvironment().isDebug()) {
            log.info("Executing samediff op: " + op.getName());
        }

        ExecutionResult out = doExec(
                op.getOp(),
                opPair.getRight(),
                outputFrameIter, opInputs,
                allIterInputs,
                constAndPhInputs,
                otherPlaceHolders);
        List<String> opOutNames = op.getOutputsOfOp();

        if (log.isTraceEnabled()) {
            StringBuilder sb = new StringBuilder();
            sb.append(op.getName()).append(" - ").append(outputFrameIter).append(" outputs: ");
            for (int i = 0; i < out.numResults(); i++) {
                if (i > 0)
                    sb.append(", ");
                if(out.hasSingle())
                    sb.append("(").append(i).append(" - ").append(opOutNames.get(i)).append(" = ").append(
                            out.resultAt(i) == null ? null :  out.resultAt(i) .getId()).append(")");

                else if(out.hasValues()) {
                    SDValue value = out.valueWithKeyAtIndex(i, false);
                    //append either the list of associated array ids or the singular one similar to the singular array case
                    String append = value != null && value.getSdValueType() == SDValueType.LIST ? StringUtil.concatEntries(value.getListValue().stream()
                            .map(input -> input == null ? "" : input.getId()).collect(Collectors.toList()),",",",") : value != null ? String.valueOf(value.getTensorValue().getId()) : null;
                    sb.append("(").append(i).append(" - ").append(opOutNames.get(i)).append(" = ").append(
                            value == null ? null : append).append(")");

                }
            }
            log.trace(sb.toString());
        }

        //Call listeners, before we (maybe) deallocate input arrays
        if (listeners != null && listeners.size() > 0) {
            Map<String, INDArray> namedOuts = null;

            for (Listener l : listeners) {
                if (l.isActive(at.operation())) {
                    //Lazily create map, only if required
                    if (namedOuts == null) {
                        Map<String, INDArray> namedOutsBuilder = new HashMap<>();

                        for (int i = 0; i < out.numResults(); i++)
                            namedOutsBuilder.put(op.outputsOfOp.get(i), out.resultAt(i));
                        namedOuts = Collections.unmodifiableMap(namedOutsBuilder);
                    }


                    l.opExecution(sameDiff, at, batch, op, opPair.getSecond(), out.outputsToArray(opOutNames));

                    for (String varName : namedOuts.keySet()) {
                        l.activationAvailable(sameDiff, at, batch, op, varName, namedOuts.get(varName));
                    }
                }
            }
        }
        // op.getOp().clearArrays(); // Removed for thread safety when sharing ops across threads
        if(opPair.getSecond() != null)
            opPair.getSecond().purge();


        //Record array uses for memory management/deallocation
        SameDiffOp o = sameDiff.getOps().get(op.getName());
        List<String> outVarNames = o.getOutputsOfOp();
        for (int i = 0; i < out.numResults(); i++) {
            if (out.hasSingle() && out.resultAt(i) == null   || out.hasValues()
                    && out.valueWithKeyAtIndex(i, false) == null
                    && o.getOp() instanceof Switch)
                continue;   //Switch case: we only ever get one of 2 outputs, other is null (branch not executed)
            String name = outVarNames.get(i);
            Variable v = sameDiff.getVariables().get(name);
            List<String> inputsForOps = v.getInputsForOp();
            if (inputsForOps != null) {
                for (String opName : inputsForOps) {
                    //Only add dependencies if we actually need the op this feeds into, otherwise the dependency
                    // will never be marked as satisfied
                    if (!subgraphOps.contains(opName))
                        continue;

                    SameDiffOp forOp = sameDiff.getOps().get(opName);

                    //TODO do switch or merge need special handling also?
                    if (forOp.getOp() instanceof Enter) {
                        Enter e = (Enter) forOp.getOp();
                        if (e.isConstant()) {
                        /*
                        Constant enter case: Need to keep this array around for the entire duration of the frame, including
                        any nested frames, and all iterations.
                        Unfortunately, we don't know exactly when we're done with a frame for good
                        This isn't a great solution, but other possibilities (frame close, trying to detect all exit ops,
                        detecting return to parent frame, etc all fail in certain circumstances, such as due to control dependencies
                        on variables).
                         */
                            Dep d = new ExecDoneDep();
                            addToArrayTracker(out,i,d);
                        } else {
                            Dep d = new OpDep(opName, e.getFrameName(), 0, outputFrameIter);
                            addToArrayTracker(out,i,d);
                        }
                    } else if (forOp.getOp() instanceof NextIteration) {
                        //The array is needed by the NEXT iteration op, not the current one
                        Dep d = new OpDep(opName, outputFrameIter.getFrame(), outputFrameIter.getIteration() + 1, outputFrameIter.getParentFrame());
                        addToArrayTracker(out,i,d);
                    } else if (forOp.getOp() instanceof Exit) {
                        //The array is needed at the EXIT frame (i.e., parent frame), not the inner/just executed one
                        FrameIter fi = outputFrameIter.getParentFrame();
                        Dep d = new OpDep(opName, fi.getFrame(), fi.getIteration(), fi.getParentFrame());
                        addToArrayTracker(out,i,d);
                    } else {
                        //All other ops...
                        Dep d = new OpDep(opName, outputFrameIter.getFrame(), outputFrameIter.getIteration(), outputFrameIter.getParentFrame());
                        addToArrayTracker(out,i,d);
                    }
                }
            }

            if (OUTER_FRAME.equals(outputFrameIter.getFrame()) && allReqVariables.contains(name)) {
                //This variable is an output, record that in the array use tracker, so we don't deallocate it
                //the specific value here
                addToArrayTracker(out,i,new ReqOutputDep(name));
            } else {
                SDValue array = null;
                if (out.getValueOutputs() != null) {
                    array = out.valueWithKeyAtIndex(i, false);
                } else if (out.getOutputs() != null) {
                    INDArray arr = out.resultAt(i);
                    if (arr != null) {
                        array = SDValue.create(arr);
                    }
                }
                if (array != null) {
                    arrayUseTracker().addDependency(array, new ExecDoneDep());
                }
            }
        }

        //Mark current op dependency as satisfied...
        Dep d = new OpDep(op.getName(), outputFrameIter.getFrame(), outputFrameIter.getIteration(), outputFrameIter.getParentFrame());
        arrayUseTracker().markSatisfied(d, true);


        //Close any no longer required arrays
        if (arrayUseTracker().hasNewAllSatisfied()) {
            List<SDValue> canClose = arrayUseTracker().getNewAllSatisfiedList();
            for (SDValue value : canClose) {
                if (log.isTraceEnabled()) {
                    if(value.getSdValueType() == SDValueType.TENSOR) {
                        INDArray arr = value.getTensorValue();
                        log.trace("Closing array... id={}, {}", arr.getId(), arr.shapeInfoToString());

                    }
                }

                //don't free anything that's an output
                boolean containsOutput = false;
                for(String output : outVarNames) {
                    if(op.getOutputsOfOp().contains(output)) {
                        containsOutput = true;
                    }
                }

                if(!(op.getOp() instanceof Switch))
                    switch(value.getSdValueType()) {
                        case TENSOR:
                            if(!freedArrays().contains(value.getTensorValue().getId()) &&
                                    !containsOutput) {
                                mmgr.release(value.getTensorValue());
                                freedArrays().add(value.getTensorValue().getId());
                            }
                            break;
                        case LIST:
                            for(INDArray arr : value.getListValue())
                                if(arr != null && !freedArrays().contains(arr.getId()) && !containsOutput) {
                                    mmgr.release(arr);
                                    freedArrays().add(arr.getId());
                                }
                            break;
                    }

            }
        }

        return out;
    }


    private void addToArrayTracker(ExecutionResult out,int i,Dep d) {
        if(out.hasSingle()) {
            arrayUseTracker().addDependency(SDValue.create(out.resultOrValueAt(i,false)), d);       //Op defined by "d" needs to be executed before specified array can be closed
        } else {
            arrayUseTracker().addDependency(out.valueWithKeyAtIndex(i,false),d);
        }
    }

    public ExecutionResult doExec(DifferentialFunction op,
                                  OpContext opContext,
                                  FrameIter outputFrameIter,
                                  Set<VarId> opInputs, Set<VarId> allIterInputs,
                                  Set<String> constAndPhInputs,
                                  Map<String, SDValue> otherPlaceHolders) {

        int totalInputs = (opInputs == null ? 0 : opInputs.size()) + (constAndPhInputs == null ? 0 : constAndPhInputs.size())
                + (allIterInputs == null ? 0 : allIterInputs.size());

        boolean constPhInput = (opInputs == null || opInputs.size() == 0) && (allIterInputs == null || allIterInputs.size() == 0);

        // Initialize visualization if enabled - mimic output() method
        if (visualizationEnabled && visualizer != null) {
            // Prepare visualization data
            List<String> stepInputs = getStepInputsForVisualization(opInputs, constAndPhInputs, allIterInputs);
            List<String> stepOutputs = getStepOutputsForVisualization(op);
            String executionStatus = "INITIALIZING";
            String detailedStatus = String.format("Operation: %s, Type: %s, Inputs: %d",
                    op.getOwnName(), op.getClass().getSimpleName(), totalInputs);

            visualizer.recordStep(
                    ExecType.OP,
                    op.getOwnName(),
                    outputFrameIter,
                    stepInputs,
                    stepOutputs,
                    executionStatus + " | " + detailedStatus
            );
        }

        // Execution status tracking for visualization
        String executionStatus = "SUCCESS";
        String detailedStatus = "";
        List<String> outputNames = new ArrayList<>();

        try {
            if (op instanceof Identity) {
                Identity i = (Identity) op;
                String[] argNames = i.argNames();
                Preconditions.checkState(argNames.length == 1, "Expected only 1 arg name in identity op, got %s", (Object) argNames);
                VarId vid = outputFrameIter.toVarId(argNames[0]);
                SDValue orig = getSdValue(vid);

                executionStatus = "SUCCESS";
                detailedStatus = "Identity passthrough";
                outputNames.add(vid.getVariable());

                ExecutionResult result = ExecutionResult.createValue(vid.getVariable(), orig);

                // Record successful execution
                if (visualizationEnabled && visualizer != null) {
                    visualizer.recordStep(
                            ExecType.OP,
                            op.getOwnName(),
                            outputFrameIter,
                            Arrays.asList(argNames[0]),
                            outputNames,
                            executionStatus + " | " + detailedStatus
                    );
                }

                return result;

            } else if (op instanceof Switch) {
                Switch s = (Switch) op;
                String[] argNames = s.argNames();       //Order: input, boolean array
                VarId vidPredicate = outputFrameIter.toVarId(argNames[1]);
                SDValue sdValuePred = getSdValue(vidPredicate);
                INDArray predicate = sdValuePred.getSdValueType() == SDValueType.LIST ? sdValuePred.getListValue().get(0) :
                        sdValuePred.getTensorValue();
                if(predicate != null && predicate.isEmpty()) {
                    predicate = Nd4j.scalar(false);
                }
                if(predicate == null && !constAndPhInputs.isEmpty() && constAndPhInputs.contains(argNames[1])) {
                    //Constant predicate...
                    predicate = getTensorFromOutputs(new VarId(argNames[1], OUTER_FRAME, 0, null));
                }
                Preconditions.checkNotNull(predicate, "Error during graph execution: Predicate array was null. VarId=%s", vidPredicate);
                Preconditions.checkState(predicate.isScalar() && predicate.dataType() == DataType.BOOL, "Expected boolean predicate: got %ndSInfo", predicate);
                VarId vid = outputFrameIter.toVarId(argNames[0]);
                SDValue sdValue = getSdValue(vid);
                Map<String,SDValue> values = new LinkedHashMap<>();
                ExecutionResult.ExecutionResultBuilder executionResultBuilder = ExecutionResult.builder()
                        .valueOutputs(values);

                boolean predicateValue = predicate.getDouble(0) != 0.0;
                String branchTaken = predicateValue ? "RIGHT" : "LEFT";
                executionStatus = "SWITCH_" + branchTaken;
                detailedStatus = String.format("SWITCH decision: %s branch taken (frame: %s, iter: %d) | Exec count: 1, Switches: 1",
                        branchTaken, outputFrameIter.getFrame(), outputFrameIter.getIteration());

                if (predicate.getDouble(0) == 0.0) {
                    //tensorflow import case
                    if(vid.getVariable().equals(vidPredicate.getVariable())) {
                        SDValue sdValue1 = SDValue.create(Arrays.asList(sdValue.getTensorValue(), null));
                        values.put(vidPredicate.getVariable(),sdValue1);
                        putNodeValue(sdValue1,vid);
                        VarId varId1 = new VarId(vid.getVariable() + ":1", vid.getFrame(), vid.getIteration(),vid.getParentFrame());
                        putNodeValue(sdValue1,varId1);
                        outputNames.add(vid.getVariable());
                    } else {
                        values.put(vid.getVariable(),sdValue);
                        values.put(vidPredicate.getVariable(),null);
                        outputNames.add(vid.getVariable());
                    }
                } else {
                    //tensorflow import case
                    if(vid.getVariable().equals(vidPredicate.getVariable())) {
                        SDValue sdValue1 = SDValue.create(Arrays.asList(null,sdValue.getTensorValue()));
                        values.put(vidPredicate.getVariable(),sdValue1);
                        values.put(vidPredicate.getVariable() + ":1",sdValue1);
                        outputNames.add(vidPredicate.getVariable());
                    } else {
                        values.put(vid.getVariable(),null);
                        values.put(vidPredicate.getVariable(),sdValue);
                        outputNames.add(vidPredicate.getVariable());
                    }
                }

                ExecutionResult result = executionResultBuilder.build();

                // Record switch execution with enhanced details
                if (visualizationEnabled && visualizer != null) {
                    visualizer.recordStep(
                            ExecType.OP,
                            op.getOwnName(),
                            outputFrameIter,
                            Arrays.asList(argNames),
                            outputNames,
                            executionStatus + " | " + detailedStatus
                    );
                }

                return result;

            } else if (op instanceof Enter) {
                Enter e = (Enter) op;
                String[] input = e.argNames();
                Preconditions.checkState(input.length == 1, "Expected only 1 arg name for enter op: got %s", (Object) input);
                Preconditions.checkState(totalInputs == 1, "Expected exactly 1 op input for Enter op \"%s\", got %s+%s", e.getOwnName(), opInputs, constAndPhInputs);

                VarId inputVarId;
                if (constPhInput) {
                    inputVarId = new VarId(constAndPhInputs.iterator().next(), OUTER_FRAME, 0, null);
                } else if (allIterInputs != null && allIterInputs.size() > 0) {
                    inputVarId = allIterInputs.iterator().next();
                } else {
                    inputVarId = opInputs.iterator().next();
                }

                inputVarId.setVariable(VariableUtils.stripVarSuffix(inputVarId.getVariable()));

                // Create explicit dependency aliases for cross-frame access
                SameDiffOp enterOp = sameDiff.getOps().get(e.getOwnName());
                List<String> enterOutputs = enterOp.getOutputsOfOp();
                String outFrame = e.getFrameName();
                FrameIter enterOutFrameIter = new FrameIter(outFrame, 0, outputFrameIter);

                if (enterOutputs != null) {
                    for (String outputVar : enterOutputs) {
                        String inputVar = enterOp.getInputsToOp().get(0);

                        ExecStep expectedStep = new ExecStep(ExecType.OP, outputVar, enterOutFrameIter);
                        ExecStep actualStep = new ExecStep(ExecType.OP, e.getOwnName(), enterOutFrameIter);
                        dt.createDependeeAlias(expectedStep, actualStep);

                        log.debug("Created Enter dependency alias: {} -> {} (frame: {} -> {})",
                                outputVar, inputVar, outputFrameIter.getFrame(), outFrame);
                    }

                    // Handle frame transition to ensure cross-frame dependencies are properly established
                    handleFrameTransition(e.getOwnName(), outputFrameIter, enterOutFrameIter, enterOutputs);

                    // Validate that dependent Merge operations will be able to find the Enter outputs
                    validateMergeDependencies(enterOutFrameIter, enterOutputs);
                }

                ExecutionResult result;
                if(nodeValueOutputs.containsKey(inputVarId)) {
                    SDValue value = getSdValue(inputVarId);
                    if(value != null && value.getSdValueType() == SDValueType.LIST) {
                        result = ExecutionResult.createValue(inputVarId.getVariable(), value);
                    } else if(value != null &&  value.getSdValueType() == SDValueType.TENSOR) {
                        INDArray inArr = getTensorFromOutputs(inputVarId);
                        if (inArr == null) {
                            Preconditions.throwStateEx("Could not find array for Enter operation %s with output %s (frame=%s, iteration=%s)",
                                    op.getOwnName(), sameDiff.getOps().get(op.getOwnName()).getOutputsOfOp().get(0), enterOutFrameIter.getFrame(), enterOutFrameIter.getIteration());
                        }
                        result = ExecutionResult.createFrom(Arrays.asList(inputVarId.getVariable()),new INDArray[]{inArr});
                    } else {
                        throw new IllegalStateException("Illegal value type " + value.getSdValueType() + " for input " + inputVarId);
                    }
                } else {
                    INDArray inArr = getTensorFromOutputs(inputVarId);
                    if (inArr == null) {
                        Preconditions.throwStateEx("Could not find array for Enter operation %s with output %s (frame=%s, iteration=%s)",
                                op.getOwnName(), sameDiff.getOps().get(op.getOwnName()).getOutputsOfOp().get(0), enterOutFrameIter.getFrame(), enterOutFrameIter.getIteration());
                    }
                    result = ExecutionResult.createFrom(Arrays.asList(inputVarId.getVariable()),new INDArray[]{inArr});
                }

                return result;
            }else if (op instanceof Exit) {
                //Exit node forwards input to parent frame
                VarId inputVarId;
                if (constPhInput) {
                    //Constant or placeholder
                    inputVarId = new VarId(constAndPhInputs.iterator().next(), OUTER_FRAME, 0, null);
                } else if (allIterInputs != null && allIterInputs.size() > 0) {
                    inputVarId = allIterInputs.iterator().next();
                } else {
                    inputVarId = opInputs.iterator().next();
                }

                executionStatus = "EXIT_FRAME";
                detailedStatus = String.format("EXIT from frame '%s' (iter: %d) | Variables exiting: %d",
                        outputFrameIter.getFrame(), outputFrameIter.getIteration(), 1);
                outputNames.add(inputVarId.getVariable());

                SDValue sdValue = getSdValue(inputVarId);
                ExecutionResult result = ExecutionResult.createValue(inputVarId.getVariable(), sdValue);

                // Record exit execution
                if (visualizationEnabled && visualizer != null) {
                    visualizer.recordStep(
                            ExecType.OP,
                            op.getOwnName(),
                            outputFrameIter,
                            Arrays.asList(inputVarId.getVariable()),
                            outputNames,
                            executionStatus + " | " + detailedStatus
                    );
                }

                return result;

            } else if (op instanceof NextIteration) {
                //NextIteration op: forwards its single input to the output of the current frame, but increments the iteration number
                Preconditions.checkState(totalInputs == 1, "Expected exactly 1 op input for NextIteration: got %s+%s", opInputs, constAndPhInputs);
                VarId in = (allIterInputs != null && !allIterInputs.isEmpty() ? allIterInputs.iterator().next() : opInputs.iterator().next());
                Preconditions.checkState(outputFrameIter.getFrame().equals(in.getFrame()), "Expected same frame for NextIteration input vs. output:" +
                        " got input %s, output %s", in, outputFrameIter);
                Preconditions.checkState(outputFrameIter.getIteration() == in.getIteration() + 1, "Expected output iteration for NextIteration output to" +
                        " be 1 larger than the input iteration. Input: %s, output %s", in, outputFrameIter);

                executionStatus = "NEXT_ITERATION";
                detailedStatus = String.format("NEXT_ITERATION in frame '%s' (iter: %d -> %d)",
                        outputFrameIter.getFrame(), in.getIteration(), outputFrameIter.getIteration());
                outputNames.add(in.getVariable());

                ExecutionResult result;
                if(nodeValueOutputs.containsKey(in) && getSdValue(in) != null) {
                    SDValue value = getSdValue(in);
                    if(value != null && value.getSdValueType() == SDValueType.LIST) {
                        result = ExecutionResult.createValue(in.getVariable(),value);
                    } else if(value != null && value.getSdValueType() == SDValueType.TENSOR) {
                        INDArray inArr = getTensorFromOutputs(in);
                        if (inArr == null) {
                            Preconditions.throwStateEx("Could not find array for NextIteration operation %s with output %s (frame=%s, iteration=%s)",
                                    op.getOwnName(), sameDiff.getOps().get(op.getOwnName()).getOutputsOfOp().get(0), outputFrameIter.getFrame(), outputFrameIter.getIteration());
                        }
                        result = ExecutionResult.createFrom(Arrays.asList(in.getVariable()),new INDArray[]{inArr});
                    } else {
                        throw new IllegalStateException("Illegal value type " + value.getSdValueType() + " for input " + in);
                    }
                } else {
                    INDArray inArr = getTensorFromOutputs(in);
                    if (inArr == null) {
                        Preconditions.throwStateEx("Could not find array for NextIteration operation %s with output %s (frame=%s, iteration=%s)",
                                op.getOwnName(), sameDiff.getOps().get(op.getOwnName()).getOutputsOfOp().get(0), outputFrameIter.getFrame(), outputFrameIter.getIteration());
                    }
                    result = ExecutionResult.createFrom(Arrays.asList(in.getVariable()),new INDArray[]{inArr});
                }

                // Record next iteration execution
                if (visualizationEnabled && visualizer != null) {
                    visualizer.recordStep(
                            ExecType.OP,
                            op.getOwnName(),
                            outputFrameIter,
                            Arrays.asList(in.getVariable()),
                            outputNames,
                            executionStatus + " | " + detailedStatus
                    );
                }

                return result;

            } else if (op instanceof Merge) {
                Merge m = (Merge) op;
                String[] in = sameDiff.getInputsForOp(op);

                // Multi-frame input resolution for Merge operations
                List<VarId> candidateInputs = new ArrayList<>();
                List<SDValue> availableValues = new ArrayList<>();

                for (String inputName : in) {
                    SDValue foundValue = null;
                    VarId foundVarId = null;

                    // Strategy 1: Current frame lookup
                    VarId currentFrameVid = outputFrameIter.toVarId(inputName);
                    foundValue = getSdValue(currentFrameVid);
                    if (foundValue != null) {
                        candidateInputs.add(currentFrameVid);
                        availableValues.add(foundValue);
                        continue;
                    }

                    // Strategy 2: Cross-frame lookup for Enter operations
                    for (Map.Entry<VarId, SDValue> entry : nodeValueOutputs.entrySet()) {
                        VarId storedVid = entry.getKey();

                        if (storedVid.getFrame().equals(outputFrameIter.getFrame())) {
                            String producerOp = findVariableProducer(storedVid.getVariable());
                            if (producerOp != null) {
                                SameDiffOp producer = sameDiff.getOps().get(producerOp);
                                if (producer != null && producer.getOp() instanceof Enter) {
                                    List<String> enterOutputs = producer.getOutputsOfOp();
                                    if (enterOutputs != null && enterOutputs.contains(inputName)) {
                                        foundValue = entry.getValue();
                                        foundVarId = storedVid;
                                        break;
                                    }
                                }
                            }
                        }
                    }

                    // Strategy 3: Look for alias mappings in dependency tracker
                    if (foundValue == null) {
                        VarId aliasVid = resolveVarIdAlias(currentFrameVid);
                        if (aliasVid != null && !aliasVid.equals(currentFrameVid)) {
                            foundValue = getSdValue(aliasVid);
                            foundVarId = aliasVid;
                        }
                    }

                    if (foundValue != null) {
                        candidateInputs.add(foundVarId != null ? foundVarId : currentFrameVid);
                        availableValues.add(foundValue);
                    }
                }

                if (log.isDebugEnabled()) {
                    log.debug("Merge operation {} found {} available inputs out of {} expected",
                            m.getOwnName(), availableValues.size(), in.length);
                    for (int i = 0; i < candidateInputs.size(); i++) {
                        log.debug("  Input {}: {} -> {}", i, candidateInputs.get(i),
                                availableValues.get(i) != null ? "AVAILABLE" : "NULL");
                    }
                }

                if (availableValues.isEmpty()) {
                    throw new IllegalStateException(String.format(
                            "Merge node %s has no available inputs (expected: %s, frame: %s) - cross-frame dependency resolution failure",
                            m.getOwnName(), Arrays.toString(in), outputFrameIter));
                }

                // Use first available input (standard Merge behavior)
                SDValue selectedValue = availableValues.get(0);
                VarId selectedVarId = candidateInputs.get(0);

                log.trace("Merge {} selected input: {} from frame {}",
                        m.getOwnName(), selectedVarId.getVariable(), selectedVarId.getFrame());

                ExecutionResult result;
                if(selectedValue.getSdValueType() == SDValueType.LIST) {
                    result = ExecutionResult.createValue(selectedVarId.getVariable(), selectedValue);
                } else if(selectedValue.getSdValueType() == SDValueType.TENSOR) {
                    INDArray inArr = getTensorFromOutputs(selectedVarId);
                    if (inArr == null) {
                        inArr = selectedValue.getTensorValue();
                    }
                    if (inArr == null) {
                        throw new IllegalStateException(String.format(
                                "Could not resolve tensor for Merge operation %s input %s (frame=%s, iteration=%s)",
                                op.getOwnName(), selectedVarId.getVariable(), outputFrameIter.getFrame(), outputFrameIter.getIteration()));
                    }
                    result = ExecutionResult.createFrom(Arrays.asList(selectedVarId.getVariable()), new INDArray[]{inArr});
                } else {
                    throw new IllegalStateException("Illegal value type " + selectedValue.getSdValueType() + " for Merge input " + selectedVarId);
                }

                return result;
            }else if (op instanceof LoopCond) {
                //LoopCond just forwards scalar boolean to output
                LoopCond lc = (LoopCond) op;
                String[] argNames = lc.argNames();
                Preconditions.checkState(argNames.length == 1, "Expected only 1 arg name in LoopCond op, got %s", (Object) argNames);
                VarId vid = outputFrameIter.toVarId(argNames[0]);
                SDValue getValue = getSdValue(vid);
                if(getValue.getTensorValue() == null) {
                    throw new IllegalStateException("Node value output at " + vid.getVariable() + " was not a boolean tensor!");
                }
                Preconditions.checkNotNull(getValue, "Input to LoopCond op must not be null");
                Preconditions.checkState(getValue.getTensorValue().isScalar() && getValue.getTensorValue().dataType() == DataType.BOOL, "LoopCond input must be a scalar boolean, got %ndShape");

                boolean conditionValue = getValue.getTensorValue().getDouble(0) != 0.0;
                executionStatus = "SUCCESS";
                detailedStatus = String.format("LoopCond forwarded: %s", conditionValue);
                outputNames.add(vid.getVariable());

                ExecutionResult result = ExecutionResult.createValue(vid.getVariable(), getValue);

                // Record loop condition execution
                if (visualizationEnabled && visualizer != null) {
                    visualizer.recordStep(
                            ExecType.OP,
                            op.getOwnName(),
                            outputFrameIter,
                            Arrays.asList(argNames[0]),
                            outputNames,
                            executionStatus + " | " + detailedStatus
                    );
                }

                return result;

            } else if (op instanceof BaseTensorOp) {
                //TensorOps - special cases...
                executionStatus = "SUCCESS";
                detailedStatus = "TensorArray operation";

                ExecutionResult result = getOutputsHelperTensorArrayOps(op, outputFrameIter, opInputs, allIterInputs, otherPlaceHolders);

                // Record tensor op execution
                if (visualizationEnabled && visualizer != null) {
                    visualizer.recordStep(
                            ExecType.OP,
                            op.getOwnName(),
                            outputFrameIter,
                            getStepInputsForVisualization(opInputs, constAndPhInputs, allIterInputs),
                            getStepOutputsForVisualization(op),
                            executionStatus + " | " + detailedStatus
                    );
                }

                return result;

            } else if(op instanceof Identity) {
                List<VarId> orderedInputs = new ArrayList<>(opInputs);
                SDValue sdValue = getSdValue(orderedInputs.get(0));
                executionStatus = "SUCCESS";
                detailedStatus = "Identity operation";
                outputNames.add(op.outputVariablesNames()[0]);

                ExecutionResult result = ExecutionResult.createValue(op.outputVariablesNames()[0], sdValue);

                // Record identity execution
                if (visualizationEnabled && visualizer != null) {
                    visualizer.recordStep(
                            ExecType.OP,
                            op.getOwnName(),
                            outputFrameIter,
                            Arrays.asList(orderedInputs.get(0).getVariable()),
                            outputNames,
                            executionStatus + " | " + detailedStatus
                    );
                }

                return result;

            } else if(op instanceof Assign) {
                List<VarId> orderedInputs = new ArrayList<>(opInputs);
                executionStatus = "SUCCESS";
                detailedStatus = "Assign operation";
                outputNames.add(op.outputVariablesNames()[0]);

                ExecutionResult result;
                if(orderedInputs.size() > 1) {
                    SDValue sdValue = getSdValue(orderedInputs.get(0));
                    SDValue sdValue1 = getSdValue(orderedInputs.get(1));
                    switch(sdValue.getSdValueType()) {
                        case TENSOR:
                            Assign c = (Assign) op;
                            try {
                                Nd4j.exec(c, opContext);
                                result = ExecutionResult.createFrom(c,opContext);
                            } finally {
                                // LEAK FIX: Clean up Assign operation's internal arrays
                                // ((DifferentialFunction) c).clearArrays(); // Removed for thread safety
                            }
                            break;
                        case LIST:
                            result = ExecutionResult.createValue(op.outputVariablesNames()[0], sdValue1);
                            break;
                        default:
                            throw new IllegalStateException("Unknown SDValue type: " + sdValue.getSdValueType());
                    }
                } else {
                    SDValue sdValue = getSdValue(orderedInputs.get(0));
                    result = ExecutionResult.createValue(op.outputVariablesNames()[0], sdValue);
                }

                // Record assign execution
                if (visualizationEnabled && visualizer != null) {
                    List<String> inputs = new ArrayList<>();
                    for (VarId vid : orderedInputs) {
                        inputs.add(vid.getVariable());
                    }
                    visualizer.recordStep(
                            ExecType.OP,
                            op.getOwnName(),
                            outputFrameIter,
                            inputs,
                            outputNames,
                            executionStatus + " | " + detailedStatus
                    );
                }

                return result;

            } else if (op instanceof GradientBackwardsMarker) {
                INDArray out = mmgr.allocate(false, DataType.FLOAT).assign(1.0f);
                executionStatus = "SUCCESS";
                detailedStatus = "Gradient backwards marker";
                outputNames.add("gradientbackwardsmarker");

                ExecutionResult result = ExecutionResult.createFrom(Arrays.asList("gradientbackwardsmarker"), new INDArray[]{out});

                // Track for deallocation
                if (!freedArrays().contains(out.getId())) {
                    mmgr.release(out);
                    freedArrays().add(out.getId());
                }

                // Record gradient marker execution
                if (visualizationEnabled && visualizer != null) {
                    visualizer.recordStep(
                            ExecType.OP,
                            op.getOwnName(),
                            outputFrameIter,
                            Collections.emptyList(),
                            outputNames,
                            executionStatus + " | " + detailedStatus
                    );
                }

                return result;

            } else if(op instanceof CreateView) {
                Map<String,VarId> inputVars = new LinkedHashMap<>();
                String[] argNames = op.argNames();
                for(Iterator<VarId> iter = opInputs.iterator(); iter.hasNext();) {
                    VarId varId  = iter.next();
                    inputVars.put(varId.getVariable(),varId);
                }

                executionStatus = "SUCCESS";
                detailedStatus = String.format("CreateView with %d indices", argNames.length - 1);
                outputNames.add(op.outputVariablesNames()[0]);

                SDValue sdValue = getSdValue(inputVars.get(argNames[0]));
                if(sdValue == null) {
                    sdValue = SDValue.create(opContext.getInputArray(0));
                }
                INDArray[] indices = new INDArray[argNames.length - 1];
                for(int i = 1; i < argNames.length; i++) {
                    indices[i - 1] = getSdValue(inputVars.get(argNames[i])).getTensorValue();
                }

                INDArray from = CreateView.createFrom(sdValue.getTensorValue(), indices);
                from.setCloseable(false);
                sdValue.getTensorValue().setCloseable(false);
                for(INDArray arr : indices)
                    arr.setCloseable(false);
                ExecutionResult result = ExecutionResult.createFrom(op.outputVariablesNames()[0], from);

                // Record create view execution
                if (visualizationEnabled && visualizer != null) {
                    visualizer.recordStep(
                            ExecType.OP,
                            op.getOwnName(),
                            outputFrameIter,
                            Arrays.asList(argNames),
                            outputNames,
                            executionStatus + " | " + detailedStatus
                    );
                }

                return result;

            } else if (op instanceof ExternalErrorsFunction) {
                ExternalErrorsFunction fn = (ExternalErrorsFunction) op;
                String n = fn.getGradPlaceholderName();
                INDArray arr = getTensorFromOutputs(new VarId(n, OUTER_FRAME, 0, null));
                Preconditions.checkState(arr != null, "Could not find external errors placeholder array: %s", arr);

                executionStatus = "SUCCESS";
                detailedStatus = "External errors function";
                outputNames.add(n);

                INDArray out = mmgr.allocate(false, arr.dataType(), arr.shape());
                out.assign(arr);
                ExecutionResult result = ExecutionResult.createFrom(Arrays.asList(n), new INDArray[]{out});

                // Track for deallocation - this is typically an output array
                arrayUseTracker().addDependency(SDValue.create(out), new ReqOutputDep(n));

                // Record external errors execution
                if (visualizationEnabled && visualizer != null) {
                    visualizer.recordStep(
                            ExecType.OP,
                            op.getOwnName(),
                            outputFrameIter,
                            Arrays.asList(n),
                            outputNames,
                            executionStatus + " | " + detailedStatus
                    );
                }

                return result;

            } else if(op instanceof Invoke) {
                Invoke invoke = (Invoke) op;

                executionStatus = "SUCCESS";
                detailedStatus = String.format("Invoke with %d inputs", invoke.getInputVarNames().length);
                outputNames.addAll(Arrays.asList(invoke.getOutputVarNames()));

                boolean hasValues = false;
                for(VarId varId : opInputs) {
                    //need to invoke with values
                    if(nodeValueOutputs.containsKey(varId)) {
                        hasValues = true;
                        break;
                    }
                }

                //no need to check placeholders if other values are present
                if(!hasValues)
                    for(Map.Entry<String,SDValue> entry : otherPlaceHolders.entrySet()) {
                        if(constAndPhInputs.contains(entry.getKey())) {
                            hasValues = true;
                            break;
                        }
                    }

                Map<String,INDArray> inputs = new LinkedHashMap<>();
                Map<String,SDValue> valueInputs = new LinkedHashMap<>();
                //need to pull from tensor arrays
                if(!hasValues) {
                    //simple linear scan of inputs over inputs
                    int currInput = 0;
                    for(VarId opInput : opInputs) {
                        inputs.put(opInput.getVariable(),opContext.getInputArray(currInput));
                        currInput++;
                    }
                } else {
                    //simple linear scan of inputs over inputs
                    Map<String,VarId> varIdsByVariable = new HashMap<>();
                    for(VarId opInput : opInputs) {
                        varIdsByVariable.put(opInput.getVariable(),opInput);
                    }

                    for(int i = 0; i < invoke.getInputVarNames().length; i++) {
                        VarId opInput = varIdsByVariable.get(invoke.getInputVarNames()[i]);
                        if(constAndPhInputs.contains(invoke.getInputVarNames()[i])) {
                            if(otherPlaceHolders.containsKey(invoke.getInputVarNames()[i]))
                                valueInputs.put(invoke.getInputVarNames()[i],otherPlaceHolders.get(invoke.getInputVarNames()[i]));
                            else if(inputs.containsKey(invoke.getInputVarNames()[i]))
                                valueInputs.put(invoke.getInputVarNames()[i],SDValue.create(inputs.get(invoke.getInputVarNames()[i])));
                        }else if(sameDiff.getArrForVarName(invoke.getInputVarNames()[i]) != null) {
                            valueInputs.put(invoke.getInputVarNames()[i],SDValue.create(sameDiff.getArrForVarName(invoke.getInputVarNames()[i])));
                        }  else if(nodeValueOutputs.containsKey(opInput)) {
                            valueInputs.put(opInput.getVariable(), getSdValue(opInput));
                        } else {
                            valueInputs.put(opInput.getVariable(),SDValue.create(opContext.getInputArray(i)));
                        }
                    }
                }

                if(valueInputs.size() + inputs.size() != op.args().length) {
                    throw new IllegalArgumentException("Value inputs and inputs combined did not fulfill all arguments. Inputs were: " + Arrays.toString(op.argNames()) + " for op name " + op.getOwnName());
                }

                ExecutionResult result = Invoke.doInvoke(invoke,inputs,valueInputs);

                // Record invoke execution
                if (visualizationEnabled && visualizer != null) {
                    visualizer.recordStep(
                            ExecType.OP,
                            op.getOwnName(),
                            outputFrameIter,
                            Arrays.asList(invoke.getInputVarNames()),
                            outputNames,
                            executionStatus + " | " + detailedStatus
                    );
                }

                return result;

            } else if (op instanceof Assert) {
                Assert a = (Assert) op;
                boolean condition = !opContext.getInputArray(0).isEmpty() && opContext.getInputArray(0).getDouble(0) != 0.0;

                executionStatus = "SUCCESS";
                detailedStatus = String.format("Assert condition: %s", condition);

                if(!condition) {
                    //Assertion failed
                    String s = "Assertion failed for operation \"" + op.getOwnName() + "\" during execution";
                    if(a.numInputArguments() >= 3) {
                        INDArray msg = opContext.getInputArray(2);
                        if (msg != null && msg.dataType() == DataType.UTF8) {
                            s += ": " + msg.getString(0);
                        }
                    }
                    if(a.numInputArguments() >= 5) {
                        INDArray arr = opContext.getInputArray(4);
                        s += "\n" + arr;
                    }

                    // Record failed assertion
                    if (visualizationEnabled && visualizer != null) {
                        visualizer.recordStep(
                                ExecType.OP,
                                op.getOwnName(),
                                outputFrameIter,
                                getStepInputsForVisualization(opInputs, constAndPhInputs, allIterInputs),
                                Collections.emptyList(),
                                "EXECUTION_FAILED | Assertion failed: " + s
                        );
                    }

                    throw new IllegalStateException(s);
                }

                ExecutionResult result = ExecutionResult.createFrom(a,opContext);

                // Record successful assertion
                if (visualizationEnabled && visualizer != null) {
                    visualizer.recordStep(
                            ExecType.OP,
                            op.getOwnName(),
                            outputFrameIter,
                            getStepInputsForVisualization(opInputs, constAndPhInputs, allIterInputs),
                            getStepOutputsForVisualization(op),
                            executionStatus + " | " + detailedStatus
                    );
                }

                return result;

            } else if (op instanceof CustomOp) {
                CustomOp c = (CustomOp) op;

                executionStatus = "SUCCESS";
                detailedStatus = String.format("CustomOp: %s", c.opName());

                ExecutionResult result;
                try {
                    execWithThreadRandom(c, opContext);
                    result = ExecutionResult.createFrom((DifferentialFunction) c,opContext);
                } finally {
                    // LEAK FIX: Clean up operation's internal arrays to prevent memory leaks
                    // This must happen AFTER createFrom() captures the results
                    // ((DifferentialFunction) c).clearArrays(); // Removed for thread safety
                }

                // Record custom op execution
                if (visualizationEnabled && visualizer != null) {
                    visualizer.recordStep(
                            ExecType.OP,
                            op.getOwnName(),
                            outputFrameIter,
                            getStepInputsForVisualization(opInputs, constAndPhInputs, allIterInputs),
                            getStepOutputsForVisualization(op),
                            executionStatus + " | " + detailedStatus
                    );
                }

                return result;

            } else if (op instanceof Op) {
                Op o = (Op) op;

                executionStatus = "SUCCESS";
                detailedStatus = String.format("Op: %s", o.opName());

                ExecutionResult result;
                try {
                    Nd4j.exec(o, opContext);
                    result = ExecutionResult.createFrom((DifferentialFunction)o,opContext);
                } finally {
                    // LEAK FIX: Clean up operation's internal arrays (dimensionz, scalarValue, etc.)
                    // This must happen AFTER createFrom() captures the results
                    // ((DifferentialFunction) o).clearArrays(); // Removed for thread safety
                }

                // Record op execution
                if (visualizationEnabled && visualizer != null) {
                    visualizer.recordStep(
                            ExecType.OP,
                            op.getOwnName(),
                            outputFrameIter,
                            getStepInputsForVisualization(opInputs, constAndPhInputs, allIterInputs),
                            getStepOutputsForVisualization(op),
                            executionStatus + " | " + detailedStatus
                    );
                }

                return result;

            } else {
                throw new UnsupportedOperationException("Execution not yet implemented for: " + op.getClass().getName());
            }

        } catch (Exception e) {
            // Enhanced error visualization - mimic output() method error handling
            executionStatus = "EXECUTION_FAILED";
            detailedStatus = String.format("Exception: %s - %s", e.getClass().getSimpleName(), e.getMessage());

            // Record failed execution with comprehensive context
            if (visualizationEnabled && visualizer != null) {
                String failureContext = generateOperationFailureContext(op, opInputs, constAndPhInputs, allIterInputs, e);

                visualizer.recordStep(
                        ExecType.OP,
                        op.getOwnName(),
                        outputFrameIter,
                        getStepInputsForVisualization(opInputs, constAndPhInputs, allIterInputs),
                        getStepOutputsForVisualization(op),
                        executionStatus + " | " + detailedStatus + " | " + failureContext
                );

                // Enhanced failure analysis for control flow operations
                if (op instanceof Switch || op instanceof Merge || op instanceof Enter ||
                        op instanceof Exit || op instanceof NextIteration || op instanceof LoopCond) {

                    visualizer.analyzeControlFlowFailure(op, opInputs, allIterInputs, constAndPhInputs,
                            outputFrameIter, nodeValueOutputs, e);
                }
            }

            throw e; // Re-throw the exception
        }
    }



    /**
     * Initialize variable values from constants, variables, and placeholders
     */
    private void initializeVariableValues(Map<String, SDValue> variableValues,
                                          ForwardExecutionDAG dag,
                                          Map<String, INDArray> placeholderValues,
                                          Map<String, SDValue> otherPlaceholderValues) {

        // Initialize constants
        for (String constName : dag.getConstants()) {
            INDArray constValue = getConstantOrVariable(constName);
            if (constValue != null) {
                variableValues.put(constName, SDValue.create(constValue));
            }
        }

        // Initialize variables
        for (String varName : dag.getVariables()) {
            INDArray varValue = getConstantOrVariable(varName);
            if (varValue != null) {
                variableValues.put(varName, SDValue.create(varValue));
            }
        }

        // Initialize placeholders
        if (placeholderValues != null) {
            for (Map.Entry<String, INDArray> entry : placeholderValues.entrySet()) {
                variableValues.put(entry.getKey(), SDValue.create(entry.getValue()));
            }
        }

        if (otherPlaceholderValues != null) {
            variableValues.putAll(otherPlaceholderValues);
        }
    }

    // Helper methods for visualization - mimic the output() method approach

    private List<String> getStepInputsForVisualization(Set<VarId> opInputs, Set<String> constAndPhInputs, Set<VarId> allIterInputs) {
        List<String> stepInputs = new ArrayList<>();

        if (opInputs != null) {
            for (VarId vid : opInputs) {
                stepInputs.add(vid.getVariable());
            }
        }

        if (constAndPhInputs != null) {
            stepInputs.addAll(constAndPhInputs);
        }

        if (allIterInputs != null) {
            for (VarId vid : allIterInputs) {
                stepInputs.add(vid.getVariable());
            }
        }

        return stepInputs;
    }

    private List<String> getStepOutputsForVisualization(DifferentialFunction op) {
        if (op.outputVariablesNames() != null) {
            return Arrays.asList(op.outputVariablesNames());
        }

        // For ops that might not have standard output variable names
        SameDiffOp sdOp = sameDiff.getOps().get(op.getOwnName());
        if (sdOp != null && sdOp.getOutputsOfOp() != null) {
            return sdOp.getOutputsOfOp();
        }

        return Collections.emptyList();
    }

    private String generateOperationFailureContext(DifferentialFunction op, Set<VarId> opInputs,
                                                   Set<String> constAndPhInputs, Set<VarId> allIterInputs,
                                                   Exception e) {
        StringBuilder context = new StringBuilder();

        context.append("Op: ").append(op.getClass().getSimpleName());
        context.append(", Inputs: ").append(opInputs != null ? opInputs.size() : 0);
        context.append(", ConstPh: ").append(constAndPhInputs != null ? constAndPhInputs.size() : 0);
        context.append(", AllIter: ").append(allIterInputs != null ? allIterInputs.size() : 0);

        // Add input availability analysis
        if (opInputs != null) {
            int availableInputs = 0;
            for (VarId vid : opInputs) {
                if (getSdValue(vid) != null) {
                    availableInputs++;
                }
            }
            context.append(", Available: ").append(availableInputs).append("/").append(opInputs.size());
        }

        return context.toString();
    }

    private SDValue getPreviousValue(VarId varId) {
        return getPreviousValue(varId,1);
    }

    private SDValue getPreviousValue(VarId varId,int offset) {
        VarId ret = new VarId(varId.getVariable(), varId.getFrame(), varId.getIteration() - offset,varId.getParentFrame());
        return nodeValueOutputs.get(ret);
    }

    private SDValue getValueAtIteration(String var,String frame, int iteration,FrameIter parentFrame) {
        VarId varId = new VarId(var,frame,iteration,parentFrame);
        return nodeValueOutputs.get(varId);
    }

    /**
     * Refuse a string-typed CONTROL/INDEX input read as a number on the Java TensorArray path
     * (mirroring native {@code admitInputDataType} in {@code DataTypeAdmission.h}, since
     * {@link DynamicShapePlanCompiler} declines graphs carrying string inputs).
     */
    private static void rejectStringReadAsNumber(DifferentialFunction op, int inputIndex, INDArray input) {
        if (input != null && input.isS()) {
            throw new IllegalArgumentException(
                    "Op: [" + op.opName() + "] failed check for input [" + inputIndex +
                    "], DataType: [" + input.dataType() +
                    "] - STRING_READ_AS_NUMBER: the op reads this input as numbers (a CONTROL, INDEX or shape-value input) and " +
                    "strings do not convert to numbers");
        }
    }

    /**
     * Forward pass for TensorArray ops
     */
    public ExecutionResult getOutputsHelperTensorArrayOps(DifferentialFunction op, FrameIter outputFrameIter, Set<VarId> opInputs, Set<VarId> allIterInputs, Map<String, SDValue> otherPlaceHolders) {
        /*
        TODO: TensorArray memory management note: For now, we'll close any INDArrays stored in the TensorArray at the end of
        graph execution. This uses more memory than necessary for an earlier close strategy, but simplifies memory management.
        This should be revisited and optimized later
         */

        if (op instanceof TensorArray) {
            //Create a TensorArray
            VarId vid = outputFrameIter.toVarId(op.outputVariable().name());
            if(nodeValueOutputs.containsKey(vid)) {
                // Note that TensorArray has 2 outputs - a 'dummy' SDVariable that represents it, and a second output (return a scalar 0.0)
                return ExecutionResult.createValue(vid.getVariable(),nodeValueOutputs.get(vid));
            }
            Preconditions.checkState(!nodeValueOutputs.containsKey(vid), "TensorArray already exists for %s when executing TensorArrayV3", vid);
            List<INDArray> createList = new ArrayList<>();

            if(op.args().length > 0) {
                SDVariable size = op.arg(0);
                INDArray arr = size.getArr();
                rejectStringReadAsNumber(op, 0, arr);
                TensorArray tensorArray = (TensorArray) op;
                long[] requiredShape = tensorArray.args().length > 1 ? tensorArray.requiredShape() : null;
                for(int i = 0; i  < arr.getInt(0); i++) {
                    createList.add(null);
                }

            }


            SDValue listValue = SDValue.create(createList);
            putNodeValue(listValue, vid);

            // Note that TensorArray has 2 outputs - a 'dummy' SDVariable that represents it, and a second output (return a scalar 0.0)
            return ExecutionResult.createValue(vid.getVariable(),listValue);
        } else if (op instanceof TensorArrayRead) {
            //Do lookup and return
            //Input 0 is the TensorArray (or dummy variable that represents it). Sometimes (for import) this can be like (TensorArray -> Enter -> TensorArrayRead)
            //Input 1 is the index
            SDVariable idxSDV = op.arg(1);
            INDArray idxArr = getArray(idxSDV, opInputs, allIterInputs);
            rejectStringReadAsNumber(op, 1, idxArr);
            Preconditions.checkState(idxArr.isScalar(), "TensorArrayRead input argument 1 should be scalar - has shape %ndShape", idxArr);
            int i = idxArr.getInt(0);

            SDVariable inTensorArray = op.arg(0);   //Dummy variable representing the tensor array

            //Work out the frame/iteration:
            VarId v = (opInputs == null ? null : lookup(inTensorArray.name(), opInputs, false));
            if (v == null && allIterInputs != null) {
                v = lookup(inTensorArray.name(), allIterInputs, false);
            }


            Preconditions.checkState(v != null, "Could not find input %s", inTensorArray.name());

            TensorArray tensorArray1 = TensorArray.getTensorArray(sameDiff, inTensorArray);

            List<INDArray> list = null;
            if(!nodeValueOutputs.containsKey(v)) {
                TensorArray tensorArray = TensorArray.getTensorArray(sameDiff,inTensorArray);
                SDVariable output = tensorArray.getVar();
                list = getTensorArraysInSession(output.name());

            } else {
                list = getSdValue(v).getListValue();
            }

            //we specify a shape every element should be and validate it
            if(tensorArray1.args().length > 1) {
                long[] inputShapeArr = tensorArray1.requiredShape();
                for(int j = 0; j < list.size(); j++) {
                    if(list.get(j) != null)
                        if(!Arrays.equals(inputShapeArr,list.get(j).shape()) && inputShapeArr.length > 0) {
                            throw new IllegalArgumentException("Element " + j  + " of list " + v.getVariable() + " did not have correct shape of " + Arrays.toString(inputShapeArr) + " was shape " + Arrays.toString(list.get(j).shape()));
                        }

                }
            }
            Preconditions.checkState(list != null, "Could not find TensorList for %s", v);
            Preconditions.checkState(list.size() > i, "Cannot get index %s from TensorList of size %s (array not present?) - VarId=%s", i, list.size(), v);

            INDArray out = list.get(i);
            // index i < list.size() only means i is within the null-padded dense range
            // (see TensorArrayWrite's "while l.size() <= idx: l.add(null)" growth); it does
            // not mean index i was actually written. Reject that case explicitly here,
            // matching read_list.cpp's REQUIRE_TRUE(list->isWritten(index), ...) on the
            // native side, rather than returning a null INDArray the caller would NPE on.
            Preconditions.checkState(out != null, "TensorArrayRead: requested index %s wasn't written yet (list size %s) for %s", i, list.size(), v);

            log.trace("Reading item at index " + i + " for list " + v + " with value " + out + " with list of " + list);
            return ExecutionResult.createFrom(v.getVariable(),out);
        } else if (op instanceof TensorArrayWrite) {
            //TensorArrayWrite - also has a scalar 0.0 that it returns...
            SDVariable inTensorArray = op.arg(0);   //Dummy variable representing the tensor array
            //Work out the varid (frame/iteration) of the tensor array:
            VarId tArr = (opInputs == null ? null : lookup(inTensorArray.name(), opInputs, false));
            if (tArr == null && allIterInputs != null) {
                tArr = lookup(inTensorArray.name(), allIterInputs, false);
            }



            //create new tensor array for placeholder referencing a passed in variable
            if(tArr == null && inTensorArray.getVariableType() == VariableType.PLACEHOLDER) {
                VarId varId = new VarId(inTensorArray.name(),outputFrameIter.getFrame(),outputFrameIter.getIteration(),outputFrameIter.getParentFrame());
                tArr = varId;
                SDValue sdValue = otherPlaceHolders.get(inTensorArray.name());
                //putNodeValue(sdValue, tArr);
            }

            Preconditions.checkState(tArr != null, "Could not find input %s", inTensorArray.name());



            //Input 0 is the TensorArray (or dummy variable that represents it) - but sometimes Enter, in TensorArray -> Enter -> TensorARrayRead
            //Input 1 is the index
            //Input 2 is the value to write

            String idxName = op.arg(1).name();
            SDVariable idxSDV = sameDiff.getVariable(idxName);
            INDArray idxArr = getArray(idxSDV, opInputs, allIterInputs);
            rejectStringReadAsNumber(op, 1, idxArr);
            Preconditions.checkState(idxArr.isScalar(), "Index variable ID for TensorArrayWrite should be a scalar, got %ndShape", idxArr);
            int idx = idxArr.getInt(0);

            String inName = op.arg(2).name();
            SDVariable inSDV = sameDiff.getVariable(inName);
            INDArray arr = getArray(inSDV, opInputs, allIterInputs);
            Preconditions.checkState(arr != null, "Could not find array for %s", inName);
            TensorArray tArrOp = TensorArray.getTensorArray(sameDiff,inTensorArray);
            tArr = new VarId(tArrOp.outputVariable().name(),OUTER_FRAME,0,null);
            if(tArrOp.args().length > 1) {
                long[] shape = tArrOp.arg(1).getArr().toLongVector();
                if(!Arrays.equals(arr.shape(),shape) && shape.length > 0) {
                    throw new IllegalArgumentException("Unable to write array of shape " + Arrays.toString(arr.shape()) + " must be " + Arrays.toString(shape) + " for op " + op.getOwnName() + " and tensor array " + tArrOp.getOwnName());
                }
            }


            Preconditions.checkState(nodeValueOutputs.containsKey(tArr), "Tensor array does not exist for %s", tArr);
            //TODO is this always safe to insert by index for all execution orders?
            SDValue sdValue1 = getSdValue(tArr);
            List<INDArray> l = sdValue1.getListValue(); //.set(idx, arr);
            if(idx < 0 && l != null && !l.isEmpty()) {
                idx += l.size() + 1;
            } else if(idx < 0) {
                idx = 0;
            }
            while (l.size() <= idx) {
                //Can't use set(int, E) if index >= size
                l.add(null);
            }

            setArrayAtIndex(l, idx, arr);
            log.trace("Setting item at index " + idx + " for list " + tArr + " with value " + arr + " with whole list of after write " + l + " and value array " + arr);
            log.trace("Writing value " + inSDV + " to list " + tArr.getVariable() + " at iteration " + tArr.getIteration());

            //Add a dependency
            Dep d = new ExecDoneDep();
            arrayUseTracker().addDependency(sdValue1, d);
            return ExecutionResult.createValue(op.outputVariable().name(),sdValue1);
        } else if (op instanceof TensorArraySize) {
            //Index 0 is the TensorArray (or dummy variable that represents it)
            SDVariable inTensorArray = op.arg(0);   //Dummy variable representing the tensor array
            TensorArray tensorArray = TensorArray.getTensorArray(sameDiff,inTensorArray);
            VarId tArr = (opInputs == null ? null : lookup(inTensorArray.name(), opInputs, false));
            if (tArr == null && allIterInputs != null) {
                tArr = lookup(inTensorArray.name(), allIterInputs, false);
            }


            List<INDArray> l = getSdValue(tArr).getListValue();
            int size = l == null ? 0 : l.size();
            INDArray scalar = mmgr.allocate(false, DataType.INT).assign(size);
            return ExecutionResult.createFrom(tensorArray.getVar().name(),scalar);
        } else if (op instanceof TensorArrayConcat) {
            SDVariable inTensorArray = op.arg(0);   //Dummy variable representing the tensor array
            VarId tArr = (opInputs == null ? null : lookup(inTensorArray.name(), opInputs, false));
            if (tArr == null && allIterInputs != null) {
                tArr = lookup(inTensorArray.name(), allIterInputs, false);
            }
            List<INDArray> l = getSdValue(tArr).getListValue();

            //Unwritten indices of a non-contiguous list are null gaps: drop them before detach.
            Concat c = new Concat(0, l.stream().filter(input -> input != null && !input.wasClosed()).map(INDArray::detach)
                    .toArray(INDArray[]::new));
            try (OpContext opContext = Nd4j.getExecutioner().buildContext()) {
                opContext.setInputArrays(c.inputArguments());
                opContext.setOutputArrays(c.outputArguments());
                opContext.setIArguments(c.iArgs());
                opContext.setTArguments(c.tArgs());
                opContext.setBArguments(c.bArgs());
                opContext.setDArguments(c.dArgs());
                opContext.setSArguments(c.sArgs());
                List<DataBuffer> shape;
                try (MemoryWorkspace ws2 = Nd4j.getMemoryManager().scopeOutOfWorkspaces()) {
                    shape = c.calculateOutputShape(opContext);
                }
                try {
                    // shape.get(0) is OWNED by the output array after allocation - don't close it
                    INDArray out = mmgr.allocateFromDescriptor(false, shape.get(0));
                    c.setOutputArgument(0, out);
                    // The context took the op's (then empty) outputs above; exec reads only the context.
                    opContext.setOutputArray(0, out);
                    Nd4j.getExecutioner().exec(c, opContext);
                    c.setInputArguments(new INDArray[0]);
                    return ExecutionResult.createFrom(tArr.getVariable(),out);
                } finally {
                    // NOTE: c.clearArrays() was removed.
                    // The original "LEAK FIX" was causing a use-after-free bug by deallocating the input arrays
                    // which are part of the persistent TensorArray state. It also deallocated the output array
                    // 'out' before it was returned.
                    // The temporary OpContext is closed by the try-with-resources block, which cleans up native resources.
                    // The input arrays are persistent state. The output array is returned to the caller.

                    // NOTE: Shape buffers returned by calculateOutputShape() are CACHED by ConstantShapeHelper
                    // and must NOT be closed here - they are shared across operations.
                    // Closing them would corrupt the shape cache, leading to use-after-free bugs.
                }            } catch (Exception e) {
                throw new RuntimeException(e);
            }
        } else if (op instanceof TensorArrayGather) {
            //Input 0: the TensorArray
            //Input 1: the indices (1d integer vector)

            SDVariable inTensorArray = op.arg(0);   //Dummy variable representing the tensor array
            VarId tArr = (opInputs == null ? null : lookup(inTensorArray.name(), opInputs, false));
            if (tArr == null && allIterInputs != null) {
                tArr = lookup(inTensorArray.name(), allIterInputs, false);
            }


            List<INDArray> l = getSdValue(tArr).getListValue();
            Preconditions.checkState(l != null, "Could not find TensorArray: %s", tArr);

            String indicesName = op.arg(1).name();
            SDVariable indicesSDV = sameDiff.getVariable(indicesName);
            INDArray idxArr = indicesSDV.getArr();
            rejectStringReadAsNumber(op, 1, idxArr);
            Preconditions.checkState(idxArr.isVector(), "Indices variable for TensorArrayGather should be a vector, got %ndShape for %s", idxArr, indicesName);
            Preconditions.checkState(idxArr.dataType().isIntType(), "Indices variable for TensorArrayGather should be an integer type, got %s for array %s", idxArr.dataType(), indicesName);

            int[] idxArrInt = idxArr.toIntVector();
            log.trace("Gathering op " + op.getOwnName() + " from indices " + Arrays.toString(idxArrInt) + " named " + indicesName + " from list " + tArr.getVariable());
            if(idxArrInt.length > 0) {
                //Edge case: a single -1 means "all" (stack axis 0, the default); a
                //leading -1 followed by one more element means "all, stacked along
                //that axis instead" - used by UnstackList#doDiff to invert an
                //unstack_list built with a non-zero axis (see UnstackList's iArg(0)).
                List<INDArray> newList = new ArrayList<>();
                int stackAxis = 0;
                if (idxArrInt.length >= 1 && idxArrInt[0] == -1) {
                    newList.addAll(l);
                    if (idxArrInt.length == 2) {
                        stackAxis = idxArrInt[1];
                    }
                } else {
                    for (int id : idxArrInt) {
                        Preconditions.checkState(id >= 0, "Index for TensorArrayGather must be >= 0, got %s", id);
                        if(l.get(id) != null) {
                            log.trace("Gathering op " + op.getOwnName() + " at index " + id + " adding value " + l.get(id).toStringFull() + " from full list " + l);
                            newList.add(l.get(id));

                        }
                    }
                }

                //The -1 ("all") form copies the list's null gaps (unwritten indices): drop them before detach.
                Stack s = new Stack(newList.stream().filter(input -> input != null && !input.wasClosed()).map(INDArray::detach)
                        .toArray(INDArray[]::new), null, stackAxis);
                try (OpContext opContext = Nd4j.getExecutioner().buildContext()) {
                    opContext.setInputArrays(s.inputArguments());
                    opContext.setOutputArrays(s.outputArguments());
                    opContext.setIArguments(s.iArgs());
                    opContext.setTArguments(s.tArgs());
                    opContext.setBArguments(s.bArgs());
                    opContext.setDArguments(s.dArgs());
                    opContext.setSArguments(s.sArgs());
                    List<DataBuffer> shape;
                    try (MemoryWorkspace ws = Nd4j.getMemoryManager().scopeOutOfWorkspaces()) {
                        shape = s.calculateOutputShape(opContext);
                    }
                    try {
                        // shape.get(0) is OWNED by the output array after allocation - don't close it
                        INDArray out = mmgr.allocateFromDescriptor(false, shape.get(0));
                        s.setOutputArgument(0, out);
                        // The context took the op's (then empty) outputs above; exec reads only the context.
                        opContext.setOutputArray(0, out);
                        Nd4j.getExecutioner().exec(s, opContext);
                        return ExecutionResult.createFrom(tArr.getVariable(),out);
                    } finally {
                        // NOTE: s.clearArrays() was removed.
                        // The original "LEAK FIX" was causing a use-after-free bug by deallocating the input arrays
                        // which are part of the persistent TensorArray state. It also deallocated the output array
                        // 'out' before it was returned.
                        // The temporary OpContext is closed by the try-with-resources block, which cleans up native resources.
                        // The input arrays are persistent state. The output array is returned to the caller.

                        // NOTE: Shape buffers returned by calculateOutputShape() are CACHED by ConstantShapeHelper
                        // and must NOT be closed here - they are shared across operations.
                        // Closing them would corrupt the shape cache, leading to use-after-free bugs.
                    }                } catch (Exception e) {
                    throw new RuntimeException(e);
                }
            } else {
                return ExecutionResult.createFrom(tArr.getVariable(),Nd4j.zeros(op.arg().dataType(),0));
            }

        } else if (op instanceof TensorArrayScatter) {
            //Scatter values from a rank (N+1)d tensor into specific indices of the TensorArray
            //Input 0: the TensorArray
            //Input 1: the indices (1d integer vector)
            //Input 2: The values to scatter

            SDVariable inTensorArray = op.arg(0);   //Dummy variable representing the tensor array
            TensorArray ta = TensorArray.getTensorArray(sameDiff,inTensorArray);
            VarId tArr = (opInputs == null ? null : lookup(ta.outputVariablesNames()[0], opInputs, false));
            if (tArr == null && allIterInputs != null) {
                tArr = lookup(ta.outputVariablesNames()[0], allIterInputs, false);
            }

            SDValue retValue = getSdValue(tArr);
            List<INDArray> l = retValue.getListValue();
            Preconditions.checkState(l != null, "Could not find TensorArray: %s", tArr);

            String indicesName = op.arg(1).name();
            SDVariable indicesSDV = sameDiff.getVariable(indicesName);
            INDArray idxArr = indicesSDV.getArr();
            rejectStringReadAsNumber(op, 1, idxArr);
            Preconditions.checkState(idxArr.isVector(), "Indices variable for TensorArrayScatter should be a vector, got %ndShape for %s", idxArr, indicesName);
            Preconditions.checkState(idxArr.dataType().isIntType(), "Indices variable for TensorArrayScatter should be an integer type, got %s for array %s", idxArr.dataType(), indicesName);
            int[] idxs = idxArr.toIntVector();

            String valuesName = op.arg(2).name();
            SDVariable valuesSDV = sameDiff.getVariable(valuesName);
            INDArray valuesArr = getArray(valuesSDV, opInputs, allIterInputs);

            while (l.size() < idxs.length) { //Can't use set(int, E) if index >= size
                l.add(null);
            }


            //Edge case: idxs being [-1] means "all sub arrays" (i.e., "unstack" case)
            if (idxs.length == 1 && idxs[0] == -1) {
                idxs = ArrayUtil.range(0, (int) valuesArr.size(0));
            }

            // values are indexed by their SEQUENTIAL position i (the i-th TAD along values'
            // dim0); the TARGET list position is idxs[i]. This matches the native reference
            // (ops/declarable/generic/list/scatter_list.cpp: "for (e = 0; e < tads.size();
            // e++) { idx = indices[e]; arr = tads.at(e); list->write(idx, arr); }") - values
            // and indices are two separate, same-length arrays; values is read in its own
            // sequential order regardless of what the indices' values are.
            for(int i = 0; i < idxs.length; i++) {
                if(valuesArr.size(0) < i) {
                    throw new IllegalArgumentException("Unable to obtain slice from values array named " + valuesName +  " with shape " + Arrays.toString(valuesArr.shape()) + " at sequential position " + i + " (target index " + idxs[i] + ") at node named " + op.getOwnName()  + " with inputs " + Arrays.toString(op.argNames()));
                }
            }

            for (int i = 0; i < idxs.length; i++) {
                if(i >= valuesArr.size(0)) {
                    throw new IllegalStateException("Unable to pull slice from value array " + valuesSDV.name() + " of shape " + Arrays.toString(valuesArr.shape()) + " sequential position was " + i + " (target index " + idxs[i] + ") all indices were " + Arrays.toString(idxs));
                }
                INDArray getView = valuesArr.slice(i);
                INDArray get = mmgr.dup(getView);
                if(ta.args().length > 1) {
                    long[] shape = ta.arg(1).getArr().toLongVector();
                    if(!Arrays.equals(get.shape(),shape) && shape.length > 0) {
                        throw new IllegalArgumentException("Unable to write array of shape " + Arrays.toString(get.shape()) + " must be " + shape + " for op " + op.getOwnName() + " and tensor array " + ta.getOwnName());
                    }
                }
                SDValue newValue = SDValue.create(get);
                int outIdx = idxs[i];
                if (valuesArr.rank() == 1 && get.rank() > 0) {
                    get = get.reshape();
                }

                //reflect the expanded storage
                if(outIdx >= l.size()) {
                    while(l.size() <= outIdx) {
                        l.add(null);
                    }
                }

                log.trace("Scattering item at index " + i + " for list " + tArr + " with value " + get + " from whole list of " + l + " from values array " + valuesArr.toStringFull() + " named " + valuesSDV.name());
                setArrayAtIndex(l, outIdx, get);

                //Add dependency for values array until end of execution
                arrayUseTracker().addDependency(newValue, new ExecDoneDep());
            }


            // Register under this op's OWN output variable, matching TensorArrayWrite's
            // convention a few branches up: TensorArray#scatter()/#unstack() both return
            // op.outputVariable() to callers expecting a chainable reference to "the list,
            // now with my contribution written in" (e.g. a subsequent TensorArrayGather/
            // doDiff built against that returned variable), and that reference is looked
            // up by this exact name at execution time.
            return ExecutionResult.createValue(op.outputVariable().name(),retValue);
        } else if (op instanceof TensorArraySplit) {
            //Split values from a rank (N+1)d tensor into sequential indices of the TensorArray
            //For example, orig=[8,2] sizearray with split (4,4) means TensorArray[0] = orig[0:4,:] and TensorArray[1] = orig[4:8,:]
            //Input 0: the TensorArray
            //Input 1: The values to split
            //Input 2: the size of each split (1d integer vector)

            SDVariable inTensorArray = op.arg(0);   //Dummy variable representing the tensor array
            VarId tArr = (opInputs == null ? null : lookup(inTensorArray.name(), opInputs, false));
            if (tArr == null && allIterInputs != null) {
                tArr = lookup(inTensorArray.name(), allIterInputs, false);
            }


            while (sameDiff.getVariableOutputOp(inTensorArray.name()) instanceof Enter) {
                //Handle the Enter case: this is like TensorArray -> Enter -> TensorArrayWrite
                //TODO also TensorArrayScatter, etc??
                inTensorArray = sameDiff.getVariableOutputOp(inTensorArray.name()).arg();
                tArr = tArr.getParentFrame().toVarId(inTensorArray.name());
            }

            SDValue sdValue = getSdValue(tArr);
            List<INDArray> l = sdValue.getListValue();
            Preconditions.checkState(l != null, "Could not find TensorArray: %s", tArr);

            String splitName = op.arg(1).name();
            INDArray splitArr = getArray(sameDiff.getVariable(splitName), opInputs, allIterInputs);


            String sizeName = op.arg(2).name();
            int[] sizes;
            if (sameDiff.getVariableOutputOp(sizeName) instanceof BaseTensorOp) {
                // "sizes" is actually a reference to another list (TensorArrayConcat's
                // split <-> concat gradient pairing, see TensorArrayConcat#doDiff): derive
                // each piece's size directly from that list's actual runtime elements, so
                // backprop through concat works regardless of how many elements the
                // forward list holds or which op (TensorArrayWrite/TensorArrayScatter/
                // TensorArraySplit/UnstackList) populated it - no graph-construction-time
                // knowledge of the list's length is required.
                VarId refVarId = (opInputs == null ? null : lookup(sizeName, opInputs, false));
                if (refVarId == null && allIterInputs != null) {
                    refVarId = lookup(sizeName, allIterInputs, false);
                }
                Preconditions.checkState(refVarId != null, "Could not resolve auto-size reference list %s for TensorArraySplit", sizeName);
                List<INDArray> referenceList = getSdValue(refVarId).getListValue();
                Preconditions.checkState(referenceList != null, "Could not resolve auto-size reference list %s for TensorArraySplit", sizeName);
                sizes = new int[referenceList.size()];
                for (int i = 0; i < sizes.length; i++) {
                    INDArray element = referenceList.get(i);
                    sizes[i] = element == null ? 0 : (int) element.size(0);
                }
            } else {
                SDVariable sizeSDV = sameDiff.getVariable(sizeName);
                INDArray sizeArr = getArray(sizeSDV, opInputs, allIterInputs);
                rejectStringReadAsNumber(op, 2, sizeArr);
                Preconditions.checkState(sizeArr.isVector(), "Indices variable for TensorArraySplit should be a vector, got %ndShape for %s", sizeArr, sizeName);
                Preconditions.checkState(sizeArr.dataType().isIntType(), "Indices variable for TensorArraySplit should be an integer type, got %s for array %s", sizeArr.dataType(), sizeName);
                sizes = sizeArr.toIntVector();
            }

            while (l.size() <= sizes.length) { //Can't use set(int, E) if index >= size
                l.add(null);
            }

            INDArrayIndex[] idx = ArrayUtil.nTimes(splitArr.rank(), NDArrayIndex.all(), INDArrayIndex.class);
            int soFar = 0;
            for (int i = 0; i < sizes.length; i++) {
                idx[0] = NDArrayIndex.interval(soFar, soFar + sizes[i]);
                INDArray sub = mmgr.dup(splitArr.get(idx));
                SDValue subValue = SDValue.create(sub);
                setArrayAtIndex(l, i, sub);
                soFar += sizes[i];

                //Add dependency for values array until end of execution
                arrayUseTracker().addDependency(subValue, new ExecDoneDep());
            }

            // Register under this op's OWN output variable, matching TensorArrayScatter's
            // convention a few branches up: callers (e.g. TensorArrayConcat's split <->
            // concat gradient pairing) build a chainable reference against
            // op.outputVariable(), looked up by this exact name at execution time.
            return ExecutionResult.createValue(op.outputVariable().name(),sdValue);
        } else if (op instanceof TensorArrayRemove) {
            SDVariable inTensorArray = op.arg(0);   //Dummy variable representing the tensor array
            SDVariable index = op.arg(1);
            List<INDArray> l = getTensorArraysInSession(inTensorArray.name());
            if(l == null)
                l = new ArrayList<>();
            else {
                INDArray indexArr = index.getArr(true);
                rejectStringReadAsNumber(op, 1, indexArr);
                l.remove(indexArr.getInt(0));
            }
            VarId tArr = (opInputs == null ? null : lookup(inTensorArray.name(), opInputs, false));
            if (tArr == null && allIterInputs != null) {
                tArr = lookup(inTensorArray.name(), allIterInputs, false);
            }

            while (sameDiff.getVariableOutputOp(inTensorArray.name()) instanceof Enter) {
                //Handle the Enter case: this is like TensorArray -> Enter -> TensorArrayWrite
                //TODO also TensorArrayScatter, etc??
                inTensorArray = sameDiff.getVariableOutputOp(inTensorArray.name()).arg();
                tArr = tArr.getParentFrame().toVarId(inTensorArray.name());
            }

            //setup an extra reference to the removed list
            putNodeValue(SDValue.create(l), tArr);
            // Register under this op's OWN output variable, matching TensorArrayWrite's/
            // TensorArrayScatter's/TensorArraySplit's convention: any downstream consumer
            // that chains through TensorArrayRemove's result via a real data edge (a
            // gradient built against op.outputVariable(), or a TensorArrayGather/Read on
            // "the list after removal") looks that variable up by this exact name.
            return ExecutionResult.createValue(op.outputVariable().name(),l);
        } else if (op instanceof UnstackList) {
            //Unstack the tensor along iArg(0) into either a brand new list (1 input)
            //or an existing one (2 inputs: list, then tensor) - mirrors unstack_list's
            //native INPUT_LIST(0)-optional body (NDArrayList::unstack: slice along the
            //axis, write(e, chunk) for each resulting slice) in Java, the same way
            //every other op in this family is re-expressed here so it runs identically
            //on every backend.
            UnstackList unstackOp = (UnstackList) op;
            boolean newList = unstackOp.args().length == 1;
            SDVariable inputVar = newList ? unstackOp.arg(0) : unstackOp.arg(1);
            INDArray input = getArray(inputVar, opInputs, allIterInputs);
            int axis = unstackOp.iArgs().length > 0 ? (int) unstackOp.iArgs()[0] : 0;
            Preconditions.checkState(axis >= 0 && axis < input.rank(),
                    "UnstackList axis %s out of range for rank %s input %s", axis, input.rank(), inputVar.name());

            List<INDArray> l;
            VarId tArr;
            if (newList) {
                l = new ArrayList<>();
                tArr = outputFrameIter.toVarId(unstackOp.outputVariable().name());
            } else {
                SDVariable inTensorArray = unstackOp.arg(0);
                tArr = (opInputs == null ? null : lookup(inTensorArray.name(), opInputs, false));
                if (tArr == null && allIterInputs != null) {
                    tArr = lookup(inTensorArray.name(), allIterInputs, false);
                }
                Preconditions.checkState(tArr != null, "Could not find input %s", inTensorArray.name());
                l = getSdValue(tArr).getListValue();
                Preconditions.checkState(l != null, "Could not find TensorArray: %s", tArr);
            }

            long numSlices = input.size(axis);
            INDArrayIndex[] idx = ArrayUtil.nTimes(input.rank(), NDArrayIndex.all(), INDArrayIndex.class);
            while (l.size() < numSlices) {
                l.add(null);
            }
            for (int i = 0; i < numSlices; i++) {
                idx[axis] = NDArrayIndex.point(i);
                INDArray slice = mmgr.dup(input.get(idx));
                setArrayAtIndex(l, i, slice);
                arrayUseTracker().addDependency(SDValue.create(slice), new ExecDoneDep());
            }

            SDValue listValue = SDValue.create(l);
            putNodeValue(listValue, tArr);
            return ExecutionResult.createValue(tArr.getVariable(), listValue);
        } else if (op instanceof CloneList) {
            //Deep-copy an existing list into a brand new, independent one - mirrors
            //clone_list's native NDArrayList::clone() body in Java.
            SDVariable inTensorArray = op.arg(0);
            VarId srcVarId = (opInputs == null ? null : lookup(inTensorArray.name(), opInputs, false));
            if (srcVarId == null && allIterInputs != null) {
                srcVarId = lookup(inTensorArray.name(), allIterInputs, false);
            }
            Preconditions.checkState(srcVarId != null, "Could not find input %s", inTensorArray.name());
            List<INDArray> src = getSdValue(srcVarId).getListValue();
            Preconditions.checkState(src != null, "Could not find TensorArray: %s", srcVarId);

            List<INDArray> cloned = new ArrayList<>(src.size());
            for (INDArray element : src) {
                INDArray copy = element == null ? null : mmgr.dup(element);
                cloned.add(copy);
                if (copy != null) {
                    arrayUseTracker().addDependency(SDValue.create(copy), new ExecDoneDep());
                }
            }

            VarId tArr = outputFrameIter.toVarId(op.outputVariable().name());
            SDValue clonedValue = SDValue.create(cloned);
            putNodeValue(clonedValue, tArr);
            return ExecutionResult.createValue(tArr.getVariable(), clonedValue);
        } else if (op instanceof PickList) {
            //Select a set of already-written indices out of an existing list and
            //materialize them as a single, real tensor (NDArrayList::pick()) - reuses
            //the same Stack-based materialization as the TensorArrayGather
            //specific-indices branch above, since the two ops share identical
            //"pick these indices, stack them" semantics.
            SDVariable inTensorArray = op.arg(0);
            VarId tArr = (opInputs == null ? null : lookup(inTensorArray.name(), opInputs, false));
            if (tArr == null && allIterInputs != null) {
                tArr = lookup(inTensorArray.name(), allIterInputs, false);
            }
            Preconditions.checkState(tArr != null, "Could not find input %s", inTensorArray.name());
            List<INDArray> l = getSdValue(tArr).getListValue();
            Preconditions.checkState(l != null, "Could not find TensorArray: %s", tArr);

            PickList pickOp = (PickList) op;
            int[] idxArrInt;
            if (pickOp.args().length > 1) {
                SDVariable indicesVar = pickOp.arg(1);
                INDArray idxArr = getArray(indicesVar, opInputs, allIterInputs);
                rejectStringReadAsNumber(op, 1, idxArr);
                Preconditions.checkState(idxArr.isVector(), "Indices variable for PickList should be a vector, got %ndShape for %s", idxArr, indicesVar.name());
                Preconditions.checkState(idxArr.dataType().isIntType(), "Indices variable for PickList should be an integer type, got %s for array %s", idxArr.dataType(), indicesVar.name());
                idxArrInt = idxArr.toIntVector();
            } else {
                long[] iargs = pickOp.iArgs();
                idxArrInt = new int[iargs.length];
                for (int i = 0; i < iargs.length; i++) {
                    idxArrInt[i] = (int) iargs[i];
                }
            }
            Preconditions.checkState(idxArrInt.length > 0, "PickList requires at least one index");

            List<INDArray> newList = new ArrayList<>();
            for (int id : idxArrInt) {
                Preconditions.checkState(id >= 0 && id < l.size() && l.get(id) != null,
                        "PickList: requested index [%s] wasn't written yet (list size %s)", id, l.size());
                newList.add(l.get(id));
            }

            Stack s = new Stack(newList.stream().map(INDArray::detach).filter(input -> input != null && !input.wasClosed()).collect(Collectors.toList())
                    .toArray(new INDArray[0]), null, 0);
            try (OpContext opContext = Nd4j.getExecutioner().buildContext()) {
                opContext.setInputArrays(s.inputArguments());
                opContext.setOutputArrays(s.outputArguments());
                opContext.setIArguments(s.iArgs());
                opContext.setTArguments(s.tArgs());
                opContext.setBArguments(s.bArgs());
                opContext.setDArguments(s.dArgs());
                opContext.setSArguments(s.sArgs());
                List<DataBuffer> shape;
                try (MemoryWorkspace ws = Nd4j.getMemoryManager().scopeOutOfWorkspaces()) {
                    shape = s.calculateOutputShape(opContext);
                }
                INDArray out = mmgr.allocateFromDescriptor(false, shape.get(0));
                s.setOutputArgument(0, out);
                opContext.setOutputArray(0, out);
                Nd4j.getExecutioner().exec(s, opContext);
                return ExecutionResult.createFrom(tArr.getVariable(), out);
            } catch (Exception e) {
                throw new RuntimeException(e);
            }
        }

        else {
            throw new IllegalStateException("Execution support not yet implemented for: " + op.getClass().getName());
        }
    }


    private Map<Pair<String,Integer>,SDValue> valuesFor(String varName) {
        Map<Pair<String,Integer>,SDValue> ret = new HashMap<>();
        for(Map.Entry<VarId,SDValue> values : nodeValueOutputs.entrySet()) {
            if(values.getKey().getVariable().equals(varName)) {
                ret.put(Pair.of(values.getKey().getVariable(),values.getKey().getIteration()),values.getValue());
            }
        }

        return ret;
    }


    @Override
    public INDArray getConstantOrVariable(String variableName) {
        SDVariable v = sameDiff.getVariable(variableName);
        Preconditions.checkState(sameDiff.getVariable(variableName).isConstant() || v.getVariableType() == VariableType.VARIABLE,
                "Variable %s is not a constant", variableName);
        INDArray arr = sameDiff.getArrForVarName(variableName);
        // Mark constant arrays' DataBuffers as constant so the multi-GPU replica cache
        // routes them to constantReplicaCache (cached across ops within a forward pass)
        // instead of pendingReplicaClose (closed after each op). Without this, constant
        // replicas like sin_cache/cos_cache get closed prematurely between ops.
        if (arr != null && arr.data() != null && v.isConstant() && !arr.data().isConstant()) {
            arr.data().setConstant(true);
        }
        return arr;
    }

    @Override
    public Pair<SameDiffOp,OpContext> getAndParameterizeOp(String opName, FrameIter frameIter, Set<VarId> opInputs, Set<VarId> allIterInputs,
                                                           Set<String> constAndPhInputs, Map<String, INDArray> placeholderValues, Set<String> allReqVariables, Map<String, SDValue> otherPlaceholders) {
        SameDiffOp sdo = sameDiff.getOps().get(opName);
        DifferentialFunction df = sdo.getOp();

        //TODO Switch to OpContext - and make sure executing like that is thread safe (i.e., array fields in ops are not used etc)

        Preconditions.checkNotNull(df, "No differential function found with name \"%s\"", opName);

        if (df instanceof LoopCond || df instanceof Enter || df instanceof Exit || df instanceof NextIteration ||
                df instanceof Merge || df instanceof Switch || df instanceof BaseTensorOp || df instanceof Invoke) {
            //Control dependencies and tensor ops (like TensorArray, TensorArrayRead etc) don't need inputs set, execution is a special case
            return new Pair<>(sdo, null);
        }

        //Infer the args based on the inputs (variable + frame + iteration)
        String[] argNames = df.argNames();
        int numArgs = (argNames == null ? 0 : argNames.length);
        int numNonConstIns = (opInputs == null ? 0 : opInputs.size());
        int numNonConstInsAllIters = (allIterInputs == null ? 0 : allIterInputs.size());
        int numConstPhIns = (constAndPhInputs == null ? 0 : constAndPhInputs.size());

        if (numArgs != (numNonConstIns + numConstPhIns + numNonConstInsAllIters)) {
            if (numArgs > 1) {
                //Might be due to repeated inputs
                Set<String> uniqueArgNames = new LinkedHashSet<>();
                Collections.addAll(uniqueArgNames, argNames);

            } else {
                Preconditions.checkState(numArgs == (numNonConstIns + numConstPhIns),
                        "Different number of arg names as op inputs for op %s (%s): arg names %s vs. op inputs %s+%s", df.getClass().getSimpleName(),
                        opName, argNames, opInputs, constAndPhInputs);
            }
        }

        INDArray[] args = null;
        if (argNames != null && argNames.length > 0) {
            args = new INDArray[argNames.length];
            int i = 0;
            for (String s : argNames) {
                SDVariable v = sameDiff.getVariable(s);
                if (v.isConstant()) {
                    args[i] = v.getArr();
                } else if (v.getVariableType() == VariableType.VARIABLE) {
                    args[i] = v.getArr();
                } else if (v.isPlaceHolder()) {
                    if(placeholderValues != null && placeholderValues.containsKey(s))
                        args[i] = placeholderValues.get(s);
                    else if(otherPlaceholders != null && otherPlaceholders.containsKey(s)) {
                        args[i] = otherPlaceholders.get(s).getTensorValue();
                    }
                    else
                        throw new IllegalArgumentException(String.format("No array was provided for required placeholder variable \"%s\"", s));
                } else {
                    VarId vid = lookup(s, opInputs, allIterInputs, true);
                    SDValue getValue = getSdValue(vid);
                    if(getValue != null)
                        switch(getValue.getSdValueType()) {
                            case TENSOR:
                                args[i] = getValue.getTensorValue();
                                break;
                            case LIST:
                                DifferentialFunction variableOutputOp = sameDiff.getVariableOutputOp(s);
                                //tensorflow import case: when switch is imported and 2 are input names are equal
                                //we output a list with 1 value that's null and 1 that's not
                                if(variableOutputOp instanceof Switch && variableOutputOp.argNames().length == 2 && variableOutputOp.argNames()[0].equals(variableOutputOp.argNames()[1])) {
                                    //find the non null value
                                    for(int j = 0; j < getValue.getListValue().size(); j++) {
                                        if(getValue.getListValue().get(j) !=  null) {
                                            args[i] = getValue.getListValue().get(j);
                                            break;
                                        }
                                    }
                                }
                                else
                                    args[i] = Nd4j.empty(DataType.FLOAT);
                                break;

                        }
                }


                Preconditions.checkNotNull(args[i], "Could not parameterize op %s: array %s (variable %s) is null", opName, i, v.name());
                i++;
            }
        }

        if(df.needsConfigure()) {
            SDVariable[] vars = df.args();
            for(int i = 0; i < vars.length; i++) {
                vars[i].setShape(args[i].shape());
            }

            df.configureWithSameDiff(sameDiff);
        }


        //Set the op inputs and output arguments
        //Note that when we are in a loop (and non-first iteration), we want to allocate new arrays even if shapes are
        // ok: this is because we need the values in past iterations for backprop (potentially)
        //TODO let's find a way to use in-place modification for loops where possible to reduce memory requirements
        boolean isLoop = !frameIter.getFrame().equals(OUTER_FRAME) && frameIter.getIteration() > 0;

        OpContext oc = opContexts().get(opName);
        if(oc == null) {
            oc = Nd4j.getExecutioner().buildContext();
            opContexts().put(opName, oc);
        }

        if (df instanceof CustomOp) {
            DynamicCustomOp customOp = (DynamicCustomOp) df;
            if (df instanceof Identity || df instanceof CreateView) {
                if (args != null) {
                    oc.setInputArrays(args);
                }

                //set a dummy result to be replaced
                oc.setOutputArrays(args[0]);
                //We don't need to allocate an output array for Identity, we pass through the input array without copying
                return new Pair<>(sdo, oc);
            }

            oc.setArgs(args, customOp.iArgs(), customOp.dArgs(), customOp.tArgs(), customOp.bArgs(), customOp.sArgs());

            //input and output should be same for assign
            if((df instanceof Assign)) {
                oc.setOutputArray(0, oc.getInputArray(0));

            } else {
                List<DataBuffer> outShape;
                try (MemoryWorkspace ws = Nd4j.getMemoryManager().scopeOutOfWorkspaces()) {
                    outShape = customOp.calculateOutputShape(oc);
                }
                Preconditions.checkState(outShape != null && outShape.size() > 0, "Failed to calculate output shapes for op %s (%s) - no shapes were returned by calculateOutputShape()", customOp.opName(), customOp.getOwnName());
                String[] outNames = df.outputVariablesNames();
                Preconditions.checkState(outNames.length == outShape.size(), "Error in operation shape calculation for op \"%s\": Got %s op output shapes for an operation" +
                        " with %s outputs (number of shapes and outputs must be equal)", df.opName(), outShape.size(), outNames.length);
                try {
                    for (int i = 0; i < outShape.size(); i++) {
                        DataBuffer reqShape = outShape.get(i);
                        long[] asJava = reqShape.asLong();;
                        //Issue: many ops have multiple valid output datatypes, and output shape calc can't at present know which: https://github.com/eclipse/deeplearning4j/issues/6872
                        //As a workaround, we'll use the output variable datatype instead.
                        DataType dt = sameDiff.getVariable(outNames[i]).dataType();
                        DataType currDT = reqShape.dataType();
                        if (dt != currDT) {
                            ArrayOptionsHelper.setDataTypeInShapeInfo(asJava, dt);
                        }

                        //Always allocate new output array, rely on memory manager for efficient memory management and array reuse etc
                        boolean isOutput = allReqVariables.contains(outNames[i]);
                        // Note: the shape buffer created here is OWNED by the output array allocated below
                        // Do NOT close it - the INDArray owns and manages the shape buffer's lifecycle
                        DataBuffer newShapeBuffer = Nd4j.createBuffer(asJava);
                        INDArray out = mmgr.allocateFromDescriptor(isOutput, newShapeBuffer);
                        if(Shape.isEmpty(asJava) && !out.isEmpty()) {
                            throw new IllegalStateException("Output shape was empty, but created array was not.");
                        }

                        oc.setOutputArray(i, out);
                    }
                } finally {
                    // NOTE: Shape buffers returned by calculateOutputShape() are CACHED by ConstantShapeHelper
                    // and must NOT be closed here - they are shared across operations.
                    // Closing them would corrupt the shape cache, leading to use-after-free bugs that
                    // manifest as JVM heap corruption (crashes in SymbolTable::do_lookup, G1 GC, etc.)
                }
            }


        } else if (df instanceof Op) {
            Op op = (Op) df;

            boolean axisArg = false;
            boolean emptyReduce = false;
            if (op instanceof ReduceOp && ((ReduceOp) op).getOpType() != Op.Type.REDUCE3 && df.argNames().length == 2) {
                //2nd input should be treated as integer axis arg...
                SDVariable axisArgVar = df.arg(1);
                Preconditions.checkState(axisArgVar.dataType().isIntType(), "Legacy op %s input 1 (axis) was expected to be an integer type, is %s", df.getClass(), axisArgVar.dataType());

                INDArray arr = getArray(axisArgVar, opInputs, allIterInputs);
                Preconditions.checkState(arr != null, "Could not get axis argument for op %s: %s", df.getOwnName(), df.getClass());
                if (!arr.isEmpty()) {
                    long[] axis = arr.toLongVector();
                    int rank = args[0].rank();
                    axis = Shape.normalizeAxis(rank, axis);
                    df.setDimensions(axis);
                    ((BaseReduceOp) op).setEmptyReduce(false);
                } else {
                    df.setDimensions(null);
                    emptyReduce = true;
                    //Note: edge case: [x,y].sum(empty) = [x,y] for TF import compatibility.
                    //Note also that empty is not the same as int[0] as in INDArray.sum(new int[0])
                    ((BaseReduceOp) op).setEmptyReduce(true);
                }
                axisArg = true;
            } else if (op instanceof ScalarOp) {
                if (df.argNames().length == 2) {
                    //Scalar ops: 2nd input should be treated as scalar...
                    SDVariable scalarVar = df.arg(1);
                    INDArray scalar = getArray(scalarVar, opInputs, allIterInputs);
                    Preconditions.checkState(scalar != null, "Could not get scalar argument for op %s: %s", df.getOwnName(), df.getClass());
                    Preconditions.checkState(scalar.isScalar(), "Scalar argument for op %s (%s) is not a scalar: has shape %ndShape", df.getOwnName(), df.getClass(), scalar);
                    ((ScalarOp) op).setScalar(scalar);
                } else if (df.argNames().length == 1) {
                    // Handle scalar ops where the scalar was set directly (e.g., in.add(2.0))
                    // In this case, the scalar value is stored in the op's scalarValue field
                    INDArray existingScalar = ((ScalarOp) op).scalar();
                    if (existingScalar == null) {
                        log.warn("ScalarOp {} has no scalar value set - operations may produce incorrect results", df.getOwnName());
                    }
                    // The scalar is already set in the op from construction, no action needed
                }
            }

            if (args != null && args.length > 0) {
                oc.setInputArray(0, args[0]);
                if (args.length == 2 && !axisArg)
                    oc.setInputArray(1, args[1]);
            }


            //Check output shape; allocate a new Z if required
            //For example, if minibatch size has changed since last op execution
            boolean isOutput = allReqVariables.contains(((BaseOp) op).outputVariablesNames()[0]);
            if (emptyReduce) {
                //Always allocate new output array, rely on memory manager for efficient memory management and array reuse etc
                INDArray z = mmgr.allocate(false, oc.getInputArray(0).dataType(), oc.getInputArray(0).shape());
                oc.setOutputArray(0, z);
            } else {
                List<DataBuffer> outputShape;
                try (MemoryWorkspace ws = Nd4j.getMemoryManager().scopeOutOfWorkspaces()) {
                    outputShape = ((BaseOp) op).calculateOutputShape(oc);
                }
                Preconditions.checkState(outputShape != null && outputShape.size() == 1, "Could not calculate output shape for op: %s", op.getClass());
                // Note: outputShape.get(0) (stored as lsd) is OWNED by the output array after allocation
                // We must NOT close it as it becomes the array's shape descriptor
                DataBuffer lsd = outputShape.get(0);
                INDArray z = mmgr.allocateFromDescriptor(isOutput, lsd);
                oc.setOutputArray(0, z);
                // Since size == 1, no other buffers to clean up
            }
        }

        return new Pair<>(sdo, oc);
    }


    protected INDArray getArray(SDVariable sdv, Collection<VarId> opInputs, Collection<VarId> allIterInputs) {
        String n = sdv.name();
        if (sdv.getVariableType() == VariableType.CONSTANT || sdv.getVariableType() == VariableType.VARIABLE) {
            return getConstantOrVariable(n);

        }   else {
            VarId inVarId = lookup(n, opInputs, allIterInputs, false);
            Preconditions.checkState(inVarId != null, "Could not find array for variable %s", sdv.name());
            return getTensorFromOutputs(inVarId);
        }
    }

    /**
     * DEPRECATED: Do NOT use this method!
     *
     * This method was causing NaN values and potential heap corruption by closing OpaqueNDArrays
     * that are still referenced by the OpContext's OpaqueNDArrayArr. The OpaqueNDArrays are
     * CACHED in the INDArrays and SHARED with the OpContext. Closing them here causes:
     * 1. Dangling pointers in the OpContext's OpaqueNDArrayArr (PointerPointer still has old ptrs)
     * 2. Potential use-after-free if native code accesses the freed sd::NDArray* objects
     * 3. NaN values appearing in reduce operations due to reading freed/corrupted memory
     *
     * The OpaqueNDArrays are properly cleaned up when:
     * 1. The OpContext is closed (at end of inference via opContexts().clear())
     * 2. The INDArrays are garbage collected (their cached OpaqueNDArrays are cleaned up)
     *
     * @param opContext The OpContext (not used - method is deprecated)
     * @deprecated This method causes memory corruption. Let the normal cleanup path handle it.
     */
    @Deprecated
    @SuppressWarnings("unused")
    private void clearOpaqueNDArraysFromOpContext(OpContext opContext) {
        // DO NOT USE THIS METHOD
        // Left here for documentation purposes only
        log.warn("clearOpaqueNDArraysFromOpContext is deprecated and should not be called - ignoring");
    }

    /**
     * Build an exact key for output shape caching from the complete input shape descriptors and
     * all op arguments (iArgs, tArgs, dArgs, bArgs, sArgs).
     *
     * <p>Dimensions and dtype alone are not sufficient: EMPTY, VIEW, copy-offset, strides, EWS, and
     * order can all change shape-function results or whether an output must be materialized. In
     * particular, empty and non-empty arrays may intentionally have identical dimensions.
     *
     * <p>This used to fold every one of those fields into a single 64-bit XOR/multiply hash and
     * compare cache hits/misses on that hash alone -- a hash is not an identity check, and such a
     * reduction can collide on structured integer sequences (e.g. a reshape/broadcast_to/create
     * shape tensor of {@code [3,62]} then {@code [2,93]} -- both valid reshapes of the same
     * 186-element array -- risk folding to the same value). {@link ShapeCacheKey} replaces the
     * fold with an exact, defensively-copied key;
     * see its class doc for which input values it captures. Callers never
     * reach this method for {@code OpTraits.DYNAMIC_OUTPUT_SIZE} ops (unique, listdiff, where,
     * segment_sum, confusion_matrix, bincount, etc. -- see the {@code cacheable}/
     * {@code isDataDependentOutputOp} gate above): those never cache at all. This is narrower than
     * {@code OpTraits.DATA_DEPENDENT} (reshape/range/create_view/fill/onehot/etc. also carry that
     * trait but DO reach this method -- their output shape is cacheable, only their output values
     * are data-dependent).
     */
    private ShapeCacheKey computeShapeKey(String opName, OpContext opContext) {
        // Values are captured only for the invocation's shape-value control inputs (tiny
        // integral/BOOL tensors, tiny REAL tensors at declared indices -- see ShapeCacheKey), so
        // payload operands are never read to build a key.
        return ShapeCacheKey.fromOpContext(opName, opContext, false, null, true);
    }

}
