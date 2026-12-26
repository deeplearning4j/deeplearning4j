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

package org.nd4j.linalg.jcublas.ops.executioner;


import lombok.Getter;
import lombok.NonNull;
import lombok.extern.slf4j.Slf4j;
import lombok.val;
import org.bytedeco.javacpp.*;
import org.bytedeco.javacpp.indexer.LongIndexer;
import org.nd4j.autodiff.samediff.execution.DynamicShapeSlot;
import org.nd4j.common.base.Preconditions;
import org.nd4j.jita.allocator.impl.AtomicAllocator;
import org.nd4j.jita.allocator.pointers.CudaPointer;
import org.nd4j.jita.allocator.tad.DeviceTADManager;
import org.nd4j.jita.conf.CudaEnvironment;
import org.nd4j.linalg.api.buffer.DataBuffer;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.concurrency.AffinityManager;
import org.nd4j.linalg.api.device.DeviceDescriptor;
import org.nd4j.linalg.api.device.DeviceMemoryManager;
import org.nd4j.linalg.api.device.MultiGpuTracer;
import org.nd4j.linalg.api.environment.Nd4jEnvironment;
import org.nd4j.linalg.api.memory.pointers.PagedPointer;
import org.nd4j.linalg.api.ndarray.INDArray;
import java.lang.ref.Reference;
import org.nd4j.linalg.api.ndarray.INDArrayStatistics;
import org.nd4j.linalg.api.ops.*;
import org.nd4j.linalg.api.ops.executioner.DefaultOpExecutioner;
import org.nd4j.linalg.api.ops.executioner.LegacyOpExecution;
import org.nd4j.linalg.api.ops.executioner.OpStatus;
import org.nd4j.linalg.api.ops.impl.scatter.ScatterUpdate;
import org.nd4j.linalg.api.ops.impl.summarystats.Variance;
import org.nd4j.linalg.api.ops.performance.PerformanceTracker;
import org.nd4j.linalg.api.ops.random.BaseRandomOp;
import org.nd4j.linalg.api.rng.Random;
import org.nd4j.linalg.api.shape.LongShapeDescriptor;
import org.nd4j.linalg.api.shape.Shape;
import org.nd4j.linalg.api.shape.TadPack;
import org.nd4j.linalg.api.shape.options.ArrayOptionsHelper;
import org.nd4j.linalg.api.shape.options.ArrayType;
import org.nd4j.linalg.cache.TADManager;
import org.nd4j.linalg.exception.ND4JIllegalStateException;
import org.nd4j.linalg.exception.ND4JOpExceptionUtils;
import org.nd4j.linalg.exception.ND4JOpProfilerException;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.jcublas.bindings.Nd4jCuda;
import org.nd4j.linalg.jcublas.buffer.AddressRetriever;
import org.nd4j.linalg.jcublas.buffer.BaseCudaDataBuffer;
import org.nd4j.linalg.jcublas.buffer.CudaLongDataBuffer;
import org.nd4j.linalg.jcublas.buffer.CudaUtf16Buffer;
import org.nd4j.linalg.jcublas.buffer.CudaUtf32Buffer;
import org.nd4j.linalg.jcublas.buffer.CudaUtf8Buffer;
import org.nd4j.linalg.jcublas.context.CudaContext;
import org.nd4j.common.primitives.AtomicBoolean;
import org.nd4j.common.primitives.Pair;
import org.nd4j.common.util.ArrayUtil;
import org.nd4j.nativeblas.*;

import java.util.*;
import java.util.concurrent.ConcurrentHashMap;

import org.nd4j.linalg.jcublas.JCublasNDArray;

/**
 * JCuda executioner.
 * <p>
 * Runs ops directly on the gpu
 *
 * If requested Op doesn't exist within GPU context, DefaultOpExecutioner will be used, with arrays/buffers updated after that.
 *
 * @author Adam Gibson
 * @author raver119@gmail.com
 */
@Slf4j
public class CudaExecutioner extends DefaultOpExecutioner {


    @Getter
    protected static TADManager tadManager = new DeviceTADManager();

    /**
     * Java wrappers for native TAD packs, keyed by pack address. tadOnlyShapeInfo registers every pack
     * it returns in the native g_tadPackRegistry and nothing releases them (deleteTadPack and
     * clearTadPackRegistry have no callers), so an address names one immutable pack for the life of the
     * process. Clearing the TAD cache keeps every registered pack, so a repeated request returns the same
     * pack. The wrappers are constant and never freed, so wrapping each pack once keeps them bounded by
     * the number of distinct TADs instead of growing with every lookup. If packs ever become releasable,
     * their wrappers must be evicted here first.
     */
    private final Map<Long, TadPack> tadPacks = new ConcurrentHashMap<>();

    protected ThreadLocal<PointerPointer> extraz = new ThreadLocal<>();
    protected volatile transient Properties properties;

    protected ThreadLocal<String> lastOp = new ThreadLocal<>();

    /** Per-thread flag to skip device coherency in exec() calls.
     * Set by DSP parallel workers that handle device placement themselves. */
    private static final ThreadLocal<Boolean> skipDeviceCoherency = ThreadLocal.withInitial(() -> false);

    @Override
    public void setSkipDeviceCoherency(boolean skip) {
        skipDeviceCoherency.set(skip);
    }

    protected Map<String, CustomOpDescriptor> customOps = null;

    protected AtomicBoolean experimentalMode = new AtomicBoolean(false);

    /** Cached device count — queried once, never changes during JVM lifetime. */
    private volatile int cachedDeviceCount = -1;

    /** Diagnostic counter: how many cross-device replications happened since last reset. */
    private static final ThreadLocal<long[]> replicationCounter = ThreadLocal.withInitial(() -> new long[]{0, 0}); // [count, bytes]

    /**
     * Per-op replicated input buffers created by ensureDeviceCoherency.
     * These are temporary copies of cross-device inputs that must be freed after
     * the op completes. Without tracking, each op that uses a cross-device input
     * leaks a replica buffer permanently (GC cleanup is broken for GPU buffers).
     *
     * Cleared after each exec() call in closeReplicatedBuffers().
     */
    private static final ThreadLocal<List<DataBuffer>> pendingReplicaClose =
            ThreadLocal.withInitial(ArrayList::new);

    /**
     * Cache of constant input replicas across ops within a single forward pass.
     * Key: identity hash code of the source DataBuffer + target device ID.
     * Value: replicated INDArray on the target device.
     *
     * Without this cache, every op that uses a cross-device constant creates a
     * new replica (~258MB total for a 1962-op forward pass with 500+ constant-using ops).
     * With the cache, each unique constant is replicated once per forward pass.
     *
     * Must be cleared between forward passes via clearConstantReplicaCache() to allow
     * the underlying buffers to be freed. InferenceSession calls this at cleanup time.
     */
    private static final ThreadLocal<Map<Long, INDArray>> constantReplicaCache =
            ThreadLocal.withInitial(HashMap::new);

    /**
     * Tracks source DataBuffer identity for each constant replica cache entry.
     * Key: same cache key as constantReplicaCache.
     * Value: System.identityHashCode of the SOURCE DataBuffer.
     * Used by clearConstantReplicaCache() to verify we only close genuine replicas
     * (different DataBuffer objects), never the original model constants.
     */
    private static final ThreadLocal<Map<Long, Integer>> constantReplicaSourceIds =
            ThreadLocal.withInitial(HashMap::new);

    /**
     * Close all replicated input buffers from the current op's ensureDeviceCoherency calls.
     * Called after each exec() to prevent per-op replica leaks.
     *
     * IMPORTANT: Skip when skipDeviceCoherency is true (inside ensureDeviceCoherency).
     * During migration, replicateToDevice may trigger inner exec() calls (e.g., dup() for
     * views). Those inner exec() calls have their own finally{closeReplicatedBuffers()},
     * which would prematurely close replicas added by the outer ensureDeviceCoherency loop.
     * The outer exec()'s finally block runs with skipDeviceCoherency=false (restored by
     * ensureDeviceCoherency's own finally), so it properly cleans up all replicas.
     */
    private void closeReplicatedBuffers() {
        if (skipDeviceCoherency.get()) return;
        List<DataBuffer> pending = pendingReplicaClose.get();
        if (pending.isEmpty()) return;
        // The op kernel may still be reading these replicas: their native free is ordered after the kernel's recorded
        // use on the GPU (DataBuffer::deleteSpecial -> prepareSpecialFree), so closing them needs no host wait.
        for (DataBuffer buf : pending) {
            if (buf != null && !buf.wasClosed()) {
                try {
                    // Replicas may have acquired constant flag via directExecHelper's
                    // setCloseable(false) → setConstant(true). Force-unset before closing.
                    if (buf.isConstant()) {
                        buf.setConstant(false);
                    }
                    buf.close();
                } catch (Exception e) {
                    // Non-fatal: buffer may have been closed through an alias
                }
            }
        }
        pending.clear();
    }

    /**
     * Clear the per-thread constant replica cache. Call this between forward passes
     * (e.g., from InferenceSession cleanup) to allow replica buffers to be freed.
     * The cache entries themselves hold INDArray references that prevent GC.
     */
    @Override
    public void clearConstantReplicaCache() {
        Map<Long, INDArray> cache = constantReplicaCache.get();
        Map<Long, Integer> sourceIds = constantReplicaSourceIds.get();
        if (cache.isEmpty()) {
            sourceIds.clear();
            return;
        }
        int closedCount = 0;
        long closedBytes = 0;
        int skippedSameObject = 0;
        for (Map.Entry<Long, INDArray> entry : cache.entrySet()) {
            INDArray arr = entry.getValue();
            if (arr != null && !arr.wasClosed()) {
                DataBuffer buf = arr.data();
                if (buf != null && !buf.wasClosed()) {
                    // Safety: verify the cached buffer is a genuine replica (different
                    // object identity from the source). If somehow the original got cached,
                    // do NOT close it — that would destroy the model constant.
                    Integer srcId = sourceIds.get(entry.getKey());
                    if (srcId != null && System.identityHashCode(buf) == srcId) {
                        skippedSameObject++;
                        continue;
                    }
                    try {
                        // Replicas of constants may acquire the constant flag via
                        // directExecHelper's setCloseable(false) → setConstant(true).
                        // Force-unset it so close() works.
                        if (buf.isConstant()) {
                            buf.setConstant(false);
                        }
                        closedBytes += buf.length() * buf.getElementSize();
                        buf.close();
                        closedCount++;
                    } catch (Exception e) {
                        // Non-fatal
                    }
                }
            }
        }
        if (closedCount > 0 || skippedSameObject > 0) {
            log.info("Cleared constant replica cache: closed {} buffers ({}MB), skipped {} same-object",
                    closedCount, closedBytes / (1024 * 1024), skippedSameObject);
        }
        cache.clear();
        sourceIds.clear();
    }

    @Override
    public long[] resetReplicationCounter() {
        long[] prev = replicationCounter.get();
        long[] result = new long[]{prev[0], prev[1]};
        prev[0] = 0;
        prev[1] = 0;
        return result;
    }

    public CudaExecutioner() {
        experimentalMode.set(Nd4j.getNativeOps().isExperimentalEnabled());
    }

    /**
     * Replicate an input array to the target device, using the constant replica cache
     * for constant inputs and tracking non-constant replicas for cleanup after op execution.
     *
     * @param input           the input array to replicate
     * @param targetDeviceId  the target device
     * @param constCache      per-thread constant replica cache
     * @param replicaPending  per-op list of non-constant replica buffers to close after exec
     * @return the replicated array on the target device
     */
    private INDArray replicateWithCache(INDArray input, int targetDeviceId,
                                         Map<Long, INDArray> constCache,
                                         List<DataBuffer> replicaPending) {
        boolean isConstant = input.data() != null && input.data().isConstant();
        long cacheKey = isConstant ?
                ((long) System.identityHashCode(input.data()) << 32) | targetDeviceId : 0;

        INDArray migrated = null;
        if (isConstant) {
            migrated = constCache.get(cacheKey);
            if (migrated != null && migrated.wasClosed()) {
                constCache.remove(cacheKey);
                constantReplicaSourceIds.get().remove(cacheKey);
                migrated = null;
            }
        }

        if (migrated == null) {
            migrated = Nd4j.getAffinityManager().replicateToDevice(targetDeviceId, input);
            if (isConstant) {
                constCache.put(cacheKey, migrated);
                // Track source identity so clearConstantReplicaCache() can verify
                // the cached entry is a genuine replica, not the original.
                constantReplicaSourceIds.get().put(cacheKey, System.identityHashCode(input.data()));
            } else {
                DataBuffer replicaBuf = migrated.data();
                if (replicaBuf != null) {
                    replicaPending.add(replicaBuf);
                }
            }
        }
        return migrated;
    }

    /**
     * Minimum free memory (bytes) a device must have beyond migration needs to be
     * selected as the target. Prevents choosing a device that is too full for
     * computation workspace (cuDNN, intermediates, output allocations).
     *
     * Set to 1 GB (was 128 MB). Under memory pressure, cudaMemGetInfo reports free
     * memory MINUS the async memory pool's reserved set. The pool can reuse freed
     * entries via cudaMallocAsync even when cudaMemGetInfo reports near-zero free.
     * A 128 MB threshold caused premature cross-device routing: device 0 had 12.7 GB
     * pool_used on a 24 GB GPU, cudaMemGetInfo showed ~25 MB free, but the pool had
     * ~11 GB of reusable entries. Routing to device 1 triggered DIAG-MIGRATE and
     * subsequent CUDA context corruption.
     */
    private static final long MIN_FREE_MEMORY_FOR_TARGET = 1024L * 1024 * 1024;

    /**
     * Select the optimal device for op execution, minimizing cross-device data copies.
     *
     * Strategy (in priority order):
     * 1. Output device: if outputs exist and are already allocated on a device, execute there.
     *    Outputs cannot be safely migrated (DSP tracks output buffer addresses for lifecycle
     *    management — replacing them orphans the originals).
     * 2. Input majority by data size: if no outputs have a device, pick the device where the
     *    most input data (by bytes) already resides — BUT only if that device has enough free
     *    memory for the migration of remaining inputs plus computation workspace. If the
     *    data-locality winner is too full, fall through to capacity-based selection.
     * 3. Capacity tiebreaker: pick the device with the most free memory.
     *
     * @param inputs  input arrays from OpContext (may be null)
     * @param outputs output arrays from OpContext (may be null)
     * @return target device ID ({@code >= 0}), or -1 if single-GPU or no arrays
     */
    private int selectTargetDevice(List<INDArray> inputs, List<INDArray> outputs) {
        int numDevices = getDeviceCount();
        if (numDevices <= 1) return 0;

        // An allocated output is part of the caller's storage contract. SameDiff/DSP may
        // retain its pointer across executions, so replacing it with an allocation on a
        // capacity-selected device would orphan the caller's buffer. All allocated outputs
        // must therefore agree on the execution device and take precedence over input
        // locality and memory-pressure routing.
        int outputDevice = -1;
        if (outputs != null) {
            for (INDArray output : outputs) {
                if (output == null || output.data() == null) {
                    continue;
                }
                int deviceId = AtomicAllocator.getInstance().getDeviceId(output);
                if (deviceId < 0) {
                    continue;
                }
                if (deviceId >= numDevices) {
                    throw new ND4JIllegalStateException("CUDA output is assigned to unavailable device "
                            + deviceId + " (available devices=" + numDevices + ")");
                }
                if (outputDevice < 0) {
                    outputDevice = deviceId;
                } else if (outputDevice != deviceId) {
                    throw new ND4JIllegalStateException("CUDA op outputs span multiple devices: first="
                            + outputDevice + ", conflicting=" + deviceId);
                }
            }
        }
        if (outputDevice >= 0) {
            return outputDevice;
        }

        // Delegate to DeviceMemoryManager which handles memory pressure,
        // device priorities, simulation mode, and fallback routing centrally.
        // Use input data locality to pick a preferred device.
        DeviceMemoryManager mgr = DeviceMemoryManager.getInstance();

        // Find which device holds the most input data (data-locality preference)
        int preferredDevice = -1;
        if (inputs != null && !inputs.isEmpty()) {
            long[] inputDeviceBytes = new long[numDevices];
            for (INDArray input : inputs) {
                if (input != null && input.data() != null) {
                    int devId = AtomicAllocator.getInstance().getDeviceId(input);
                    if (devId >= 0 && devId < numDevices) {
                        inputDeviceBytes[devId] += input.length() * input.data().getElementSize();
                    }
                }
            }
            long bestBytes = 0;
            for (int d = 0; d < numDevices; d++) {
                if (inputDeviceBytes[d] > bestBytes) {
                    bestBytes = inputDeviceBytes[d];
                    preferredDevice = d;
                }
            }
        }

        // Delegate to DeviceMemoryManager which handles memory pressure,
        // device priorities, and fallback routing centrally.
        long workspaceBytes = MIN_FREE_MEMORY_FOR_TARGET;

        DeviceDescriptor preferredDesc = preferredDevice >= 0
                ? mgr.getRegisteredDevice(preferredDevice)
                : null;

        DeviceDescriptor selected;
        if (preferredDesc != null) {
            selected = mgr.selectDeviceForAllocation(workspaceBytes, preferredDesc);
        } else {
            selected = mgr.selectDeviceForAllocation(workspaceBytes);
        }
        return selected != null ? selected.getDeviceIndex() : 0;
    }

    /** Get the number of CUDA devices (cached after first query). */
    private int getDeviceCount() {
        if (cachedDeviceCount < 0) {
            cachedDeviceCount = Nd4j.getNativeOps().getAvailableDevices();
        }
        return cachedDeviceCount;
    }

    /**
     * Ensure all OpContext arrays are coherent on a single device.
     * Sets the CUDA context to the target device and migrates any inputs
     * that are not on the target device.
     *
     * Inputs the op writes in place ({@link CustomOp#writesInputInPlace(int, int)}) are never
     * replicated: the replica is closed after the op, so the op's writes would be lost. The
     * native op owns their cross-device access exactly as it does for its outputs.
     *
     * @param op the op being executed, or null when it declares no in-place inputs
     * @return the target device ID, or -1 if no device change was needed
     */
    private int ensureDeviceCoherency(List<INDArray> inputs, List<INDArray> outputs, OpContext oc, CustomOp op) {
        int numDevices = getDeviceCount();
        if (numDevices <= 1) return 0;

        int targetDeviceId = selectTargetDevice(inputs, outputs);
        if (targetDeviceId < 0) return -1;

        int previousDevice = Nd4j.getAffinityManager().getDeviceForCurrentThread();

        // Fast path: if already on the target device, check if any inputs need migration
        if (previousDevice == targetDeviceId) {
            boolean needsMigration = false;
            if (inputs != null) {
                for (int i = 0; i < inputs.size(); i++) {
                    INDArray input = inputs.get(i);
                    if (input != null && input.data() != null
                            && (op == null || !op.writesInputInPlace(i, inputs.size()))) {
                        int inputDeviceId = AtomicAllocator.getInstance().getDeviceId(input);
                        if (inputDeviceId >= 0 && inputDeviceId != targetDeviceId) {
                            needsMigration = true;
                            break;
                        }
                    }
                }
            }
            if (!needsMigration) return targetDeviceId;
        }

        // Set CUDA context to the target device
        DeviceMemoryManager.getInstance().switchDevice(targetDeviceId, "CudaExecutioner.ensureDeviceCoherency", "coherency");
        if (previousDevice != targetDeviceId) {
            MultiGpuTracer.traceDeviceSwitch("CudaExecutioner.ensureDeviceCoherency",
                    previousDevice, targetDeviceId, "target-device-selected");
        }

        // Migrate inputs not on the target device. Allocated outputs define the target
        // device in selectTargetDevice and must never be replaced here.
        // Set skipDeviceCoherency to prevent infinite recursion:
        // replicateToDevice -> dup -> assign -> exec -> ensureDeviceCoherency
        skipDeviceCoherency.set(true);
        try {
            if (inputs != null) {
                Map<Long, INDArray> constCache = constantReplicaCache.get();
                List<DataBuffer> replicaPending = pendingReplicaClose.get();
                for (int i = 0; i < inputs.size(); i++) {
                    INDArray input = inputs.get(i);
                    if (input != null && input.data() != null
                            && (op == null || !op.writesInputInPlace(i, inputs.size()))) {
                        int inputDeviceId = AtomicAllocator.getInstance().getDeviceId(input);
                        if (inputDeviceId >= 0 && inputDeviceId != targetDeviceId) {
                            log.warn("DIAG-MIGRATE: input[{}] shape={} dtype={} const={} devId={} → target={} id={} identityHash={}",
                                    i, Arrays.toString(input.shape()), input.dataType(),
                                    input.data().isConstant(), inputDeviceId, targetDeviceId,
                                    input.getId(), System.identityHashCode(input));
                            MultiGpuTracer.traceDataTransfer(inputDeviceId, targetDeviceId,
                                    input.shape(), input.dataType(),
                                    input.length() * input.data().getElementSize(),
                                    input.isView(),
                                    input.data().isConstant());
                            INDArray migrated = replicateWithCache(input, targetDeviceId, constCache, replicaPending);
                            log.warn("DIAG-MIGRATE: migrated id={} closed={} identityHash={}",
                                    migrated.getId(), migrated.wasClosed(), System.identityHashCode(migrated));
                            oc.setInputArray(i, migrated);
                            long[] rc = replicationCounter.get();
                            rc[0]++;
                            rc[1] += input.length() * input.data().getElementSize();
                        }
                    }
                }
            }
        } finally {
            skipDeviceCoherency.set(false);
        }

        return targetDeviceId;
    }

    /**
     * Device coherency for legacy Op interface (no OpContext).
     * Called from exec(Op, null) for ops like assign/dup that don't use OpContext.
     * Ensures all op arrays (x, y, z) are on the same device before kernel launch.
     */
    private void ensureDeviceCoherencyForOp(Op op) {
        int numDevices = getDeviceCount();
        if (numDevices <= 1) return;

        INDArray x = op.x();
        INDArray y = op.y();
        INDArray z = op.z();

        // Build input/output lists for selectTargetDevice
        List<INDArray> inputs = new ArrayList<>(2);
        if (x != null) inputs.add(x);
        if (y != null) inputs.add(y);
        List<INDArray> outputs = (z != null) ? List.of(z) : null;

        int targetDeviceId = selectTargetDevice(inputs, outputs);
        if (targetDeviceId < 0) return;

        int currentDevice = Nd4j.getAffinityManager().getDeviceForCurrentThread();
        if (targetDeviceId != currentDevice) {
            DeviceMemoryManager.getInstance().switchDevice(targetDeviceId,
                    "CudaExecutioner.ensureDeviceCoherencyForOp", "op-coherency");
        }

        // Migrate inputs not on the target device.
        // Set skipDeviceCoherency to prevent infinite recursion:
        // replicateToDevice -> dup -> assign -> exec -> ensureDeviceCoherencyForOp
        skipDeviceCoherency.set(true);
        try {
            Map<Long, INDArray> constCache = constantReplicaCache.get();
            List<DataBuffer> replicaPending = pendingReplicaClose.get();
            if (x != null && x.data() != null) {
                int xDevice = AtomicAllocator.getInstance().getDeviceId(x);
                if (xDevice >= 0 && xDevice != targetDeviceId) {
                    INDArray migrated = replicateWithCache(x, targetDeviceId, constCache, replicaPending);
                    op.setX(migrated);
                }
            }
            if (y != null && y.data() != null) {
                int yDevice = AtomicAllocator.getInstance().getDeviceId(y);
                if (yDevice >= 0 && yDevice != targetDeviceId) {
                    INDArray migrated = replicateWithCache(y, targetDeviceId, constCache, replicaPending);
                    op.setY(migrated);
                }
            }
        } finally {
            skipDeviceCoherency.set(false);
        }
    }

    @Override
    public String getLastOp() {
        return lastOp.get();
    }

    @Override
    public INDArray exec(BroadcastOp op) {
        // Handle in-place broadcast on views: dup to contiguous, execute, assign back.
        // Without this, the CUDA kernel writes to a shared DataBuffer region but only
        // updates the view's portion, leaving the host-side stale for the parent array.
        boolean viewInPlace = false;
        INDArray originalView = null;
        try {
            op.validateDataTypes(null, experimentalMode.get());
            // Coherency setup and any view duplication are inside the cleanup scope so
            // a setup exception cannot leak replicas, depth, or caller affinity.
            if (!skipDeviceCoherency.get()) {
                ensureDeviceCoherencyForOp(op);
            }
            if (op.x() == op.z() && op.x() != null && op.x().isView()) {
                viewInPlace = true;
                originalView = op.x();
                INDArray xDup = op.x().dup(op.x().ordering());
                op.setX(xDup);
                op.setZ(xDup);
            }
            long st = profilingConfigurableHookIn(op);

            checkForCompression(op);

            // Handle null dimensions or dimensions with null data buffer
            INDArray dimArray = op.dimensions();
            long[] dimensions = dimArray == null || dimArray.data() == null
                    ? new long[0]
                    : Shape.normalizeAxis(op.x().rank(), dimArray.toLongVector());

            if (CudaEnvironment.getInstance().getConfiguration().isDebug())
                lastOp.set(op.opName());

            // ADR-0203 §7: the family's legacy wrapper through DeclarableOp::execute (which also records the
            // call in the op-coverage ledger).
            try {
                LegacyOpExecution.broadcast(this, Nd4j.getNativeOps(), op, legacyBroadcastFamily(op),
                        op.x(), op.y(), op.z(), dimensions);
            } catch (ND4JIllegalStateException e) {
                throw ND4JOpExceptionUtils.opExecutionException(op, e.getMessage());
            }
            actualizeLegacyOperands(op.x(), op.y(), op.z());

            profilingConfigurableHookOut(op, null, st);

            // Assign result back to the original view if we duped for in-place broadcast
            if (viewInPlace && originalView != null) {
                originalView.assign(op.z());
                op.setX(originalView);
                op.setZ(originalView);
                return originalView;
            }

            return op.z();
        } finally {
            closeReplicatedBuffers();
        }
    }

    /**
     *
     * @param op
     * @param dimension
     * @return
     */
    protected INDArray naiveExec(ReduceOp op, long... dimension) {
        long st = profilingConfigurableHookIn(op);

        if(op instanceof BaseReduceOp && ((BaseReduceOp)op).isEmptyReduce()) {
            //Edge case for TF import compatibility: [x,y].reduce(empty) = [x,y]
            //Note that "empty" axis is NOT the same as length 0, as in INDArray.sum(new int[0]), which means "all dimensions"
            if(op.z() != null) {
                Preconditions.checkState(op.x().equalShapes(op.z()), "For empty reductions, result (z) array must have same shape as x shape." +
                        " Got: x=%ndShape, z=%ndShape", op.x(), op.z());
                op.z().assign(op.x());
                return op.z();
            } else {
                op.setZ(op.x().dup());
                return op.z();
            }
        }

        INDArray ret = op.z();

        checkForCompression(op);
        op.validateDataTypes(null);

        // Normalize negative axes first (e.g., -1 → rank-1), then check for "reduce all"
        dimension = Shape.normalizeAxis(op.x().rank(), dimension);
        if (Shape.wholeArrayDimension(dimension)) {
            dimension = new long[0];
        }

        // Validate dimensions are within rank bounds
        for (int i = 0; i < dimension.length; i++)
            if (dimension[i] >= op.x().rank())
                throw new ND4JIllegalStateException("Op target dimension " + Arrays.toString(dimension)
                        + " contains element that higher then rank of op.X: [" + op.x().rank() + "]");

        if (CudaEnvironment.getInstance().getConfiguration().isDebug())
            lastOp.set(op.opName());

        if (op.y() != null && (dimension.length == 0
                || op.x().tensorAlongDimension(0, dimension).length() != op.y().length())
                && !op.isComplexAccumulation() && op.x().length() != op.y().length()) {
            throw new ND4JIllegalStateException("Op.X [" + op.x().length() + "] and Op.Y [" + op.y().length() + "] lengths should match");
        }

        // ADR-0203 §7: the family's legacy wrapper through DeclarableOp::execute (which also records the call
        // in the op-coverage ledger). A scalar z is a whole-array reduction, as the *Scalar entries were.
        long[] reduceDimensions = ret.isScalar() ? new long[0] : dimension;
        if (op instanceof Variance) {
            LegacyOpExecution.summaryStats(this, Nd4j.getNativeOps(), op, op.x(), op.z(), reduceDimensions,
                    op.isKeepDims(), ((Variance) op).isBiasCorrected());
        } else if (op.y() != null && op.getOpType() == Op.Type.REDUCE3) {
            // Only use Reduce3 for actual two-input reductions (dot, cosine, etc.)
            // NOT for single-input reductions where y contains the axes tensor.
            // Complex accumulation (allEuclideanDistances, allManhattanDistances, allCosineSimilarities):
            // x has shape [xRows, dims], y has shape [yRows, dims], z has shape [xRows, yRows] -- every x TAD
            // against every y TAD.
            LegacyOpExecution.reduce3(this, Nd4j.getNativeOps(), op, op.x(), op.y(), op.z(), reduceDimensions,
                    !ret.isScalar() && op.isComplexAccumulation());
        } else {
            LegacyOpExecution.reduce(this, Nd4j.getNativeOps(), op, legacyReduceFamily(op), op.x(), op.z(),
                    reduceDimensions, op.isKeepDims());
        }
        actualizeLegacyOperands(op.x(), op.y(), op.z());

        profilingConfigurableHookOut(op, null, st);

        return op.z();
    }

    /** The legacy-slot family code of a broadcast op (ADR-0203 §7). */
    private static int legacyBroadcastFamily(BroadcastOp op) {
        switch (op.getOpType()) {
            case BROADCAST:
                return DynamicShapeSlot.LEGACY_BROADCAST;
            case BROADCAST_BOOL:
                return DynamicShapeSlot.LEGACY_BROADCAST_BOOL;
            default:
                throw new UnsupportedOperationException("Unknown op type: " + op.getOpType());
        }
    }

    /** The legacy-slot family code of a single-input reduction (ADR-0203 §7). */
    private static int legacyReduceFamily(ReduceOp op) {
        switch (op.getOpType()) {
            case REDUCE_FLOAT:
                return DynamicShapeSlot.LEGACY_REDUCE_FLOAT;
            case REDUCE_SAME:
                return DynamicShapeSlot.LEGACY_REDUCE_SAME;
            case REDUCE_BOOL:
                return DynamicShapeSlot.LEGACY_REDUCE_BOOL;
            case REDUCE_LONG:
                return DynamicShapeSlot.LEGACY_REDUCE_LONG;
            default:
                throw new UnsupportedOperationException("Unknown reduce type: " + op.getOpType());
        }
    }

    /**
     * Refreshes the Java-side pointers of a legacy call's operands. Native owns their actuality (each
     * op registers its own writes), so no write is ticked here, as in {@link #exec(CustomOp, OpContext)}.
     */
    private static void actualizeLegacyOperands(INDArray... operands) {
        for (INDArray operand : operands) {
            if (operand != null && !operand.isEmpty() && operand.data() != null)
                ((BaseCudaDataBuffer) operand.data()).actualizePointerAndIndexer();
        }
    }

    @Override
    public INDArray exec(Variance op) {
        return exec((ReduceOp) op);
    }

    @Override
    public INDArray exec(ReduceOp op) {
        try {
            if (!skipDeviceCoherency.get()) {
                ensureDeviceCoherencyForOp(op);
            }
            checkForCompression(op);

            if(op instanceof BaseReduceOp && ((BaseReduceOp)op).isEmptyReduce()) {
                //Edge case for TF import compatibility: [x,y].reduce(empty) = [x,y]
                //Note that "empty" axis is NOT the same as length 0, as in INDArray.sum(new int[0]), which means "all dimensions"
                if(op.z() != null) {
                    Preconditions.checkState(op.x().equalShapes(op.z()), "For empty reductions, result (z) array must have same shape as x shape." +
                            " Got: x=%ndShape, z=%ndShape", op.x(), op.z());
                    op.z().assign(op.x());
                    return op.z();
                } else {
                    op.setZ(op.x().dup());
                    return op.z();
                }
            }

            // Match CPU behavior: check for null dimensions before calling toLongVector()
            // op.dimensions() can be null OR return an array with null data buffer
            // In either case, pass null to normalizeAxis which returns empty array meaning "reduce all"
            INDArray dimArray = op.dimensions();
            long[] dimLong = null;
            if (dimArray != null && dimArray.data() != null) {
                dimLong = dimArray.toLongVector();
            }

            // Normalize negative axes first (e.g., -1 → rank-1), then check for "reduce all"
            dimLong = Shape.normalizeAxis(op.x().rank(), dimLong);
            if (Shape.wholeArrayDimension(dimLong)) {
                dimLong = new long[0];
            }

            val dimension = dimLong;

            if (extraz.get() == null)
                extraz.set(new PointerPointer(32));


            val wholeDims = Shape.wholeArrayDimension(dimension) || op.x().rank() == dimension.length || dimension.length == 0;
            final long[] retShape;
            if (op.isComplexAccumulation()) {
                if (dimension.length == 0)
                    throw new ND4JIllegalStateException("Complex accumulation requires dimensions to be specified");
                retShape = new long[] {op.x().tensorsAlongDimension(dimension),
                        op.y().tensorsAlongDimension(dimension)};
            } else {
                retShape = Shape.reductionShape(op.y() == null ? op.x() : op.x().length() > op.y().length() ? op.x() : op.y(), dimension, true, op.isKeepDims());
            }

            // Match NativeOpExecutioner: do not short-circuit vector reductions via op.noOp(), which
            // preserves x's rank/dtype instead of retShape/op.resultType() (e.g. [1,4] axis 0 -> [4]).

            val dtype = op.resultType();
            INDArray ret = null;
            if (op.z() == null || op.z() == op.x()) {
                if (op.isComplexAccumulation()) {
                    ret = Nd4j.createUninitialized(dtype, retShape);
                } else {
                    if (op.y() != null) {
                        //2 options here: either pairwise, equal sizes - OR every X TAD vs. entirety of Y
                        if (op.x().length() == op.y().length()) {
                            //Pairwise
                            if (!wholeDims && op.x().tensorsAlongDimension(dimension) != op.y().tensorsAlongDimension(dimension)) {
                                throw new ND4JIllegalStateException("Number of TADs along dimension don't match: (x shape = " +
                                        Arrays.toString(op.x().shape()) + ", y shape = " + Arrays.toString(op.y().shape()) +
                                        ", dimension = " + Arrays.toString(dimension) + ")");
                            }
                        } else {
                            if (dimension.length == 0)
                                throw new ND4JIllegalStateException("TAD vs TAD comparison requires dimension (or other comparison mode was supposed to be used?)");

                            //Every X TAD vs. entirety of Y
                            val xTADSize = op.x().length() / op.x().tensorsAlongDimension(dimension);

                            if (xTADSize != op.y().length()) {
                                throw new ND4JIllegalStateException("Size of TADs along dimension don't match for pairwise execution:" +
                                        " (x TAD size = " + xTADSize + ", y size = " + op.y().length());
                            }
                        }
                    }

                    // in case of regular accumulation we don't care about array state before op
                    ret = Nd4j.create(dtype, retShape);
                }
                op.setZ(ret);
            } else {
                // compare length

                if (op.z().length() != (retShape.length == 0 ? 1 : ArrayUtil.prodLong(retShape)))
                    throw new ND4JIllegalStateException("Shape of target array for reduction [" + Arrays.toString(op.z().shape()) + "] doesn't match expected [" + Arrays.toString(retShape) + "]");
            }

            long st = profilingConfigurableHookIn(op);
            naiveExec(op, dimension);

            profilingConfigurableHookOut(op, null, st);

            return op.z();
        } finally {
            closeReplicatedBuffers();
        }
    }

    @Override
    public INDArray exec(IndexAccumulation op) {
        try {
            if (!skipDeviceCoherency.get()) {
                ensureDeviceCoherencyForOp(op);
            }
            // Check for null dimensions or null data buffer before calling toLongVector()
            INDArray dimArray = op.dimensions();
            long[] dimLong = null;
            if (dimArray != null && dimArray.data() != null) {
                dimLong = dimArray.toLongVector();
            }
            // Normalize negative axes first, then check for "reduce all"
            dimLong = Shape.normalizeAxis(op.x().rank(), dimLong);
            if (Shape.wholeArrayDimension(dimLong)) {
                dimLong = new long[0];
            }
            val dimension = dimLong;

            // op.x().isEmpty() with a reduced axis of size 0 is NOT an error: the native
            // IndexReduce<X,Z>::transform kernel (loops/cuda/indexreduce.cu) answers it the
            // same way the CPU loop does -- every z slot keeps startingIndexValue's "no
            // match" sentinel (-1) because its TAD's element loop runs zero iterations.
            if (op.z() == null) {
                val retShape = Shape.reductionShape(op.x(), dimension, true, op.isKeepDims());
                op.setZ(Nd4j.createUninitialized(DataType.LONG, retShape));
            }

            long st = profilingConfigurableHookIn(op);

            checkForCompression(op);


            if (extraz.get() == null)
                extraz.set(new PointerPointer(32));

            if (op.x().isVector() && op.x().length() == op.z().length()) {
                return op.x();
            }

            if (op.z().isEmpty())
                return op.z();

            if (CudaEnvironment.getInstance().getConfiguration().isDebug())
                lastOp.set(op.opName());

            // ADR-0203 §7: the index-reduce wrapper through DeclarableOp::execute (which also records the call
            // in the op-coverage ledger), over the normalized axes. An empty x reaches the native IndexReduce
            // loop, which leaves every z slot at the "no match" sentinel.
            LegacyOpExecution.reduce(this, Nd4j.getNativeOps(), op, DynamicShapeSlot.LEGACY_INDEX_REDUCE,
                    op.x(), op.z(), dimension, op.isKeepDims());
            actualizeLegacyOperands(op.x(), op.z());

            profilingConfigurableHookOut(op, null, st);

            return op.z();
        } finally {
            closeReplicatedBuffers();
        }
    }


    @Override
    public INDArray exec(Op op) {
        return exec(op, null);
    }

    @Override
    public INDArray exec(Op op, OpContext oc) {
        try {
            // Keep setup inside the cleanup boundary so tracer/compression failures cannot
            // strand a switched device or pending input replicas.
            if (!skipDeviceCoherency.get()) {
                if (oc != null) {
                    ensureDeviceCoherency(oc.getInputArrays(), oc.getOutputArrays(), oc,
                            op instanceof CustomOp ? (CustomOp) op : null);
                } else {
                    ensureDeviceCoherencyForOp(op);
                }
            }
            if (MultiGpuTracer.ENABLED) {
                int currentDev = Nd4j.getAffinityManager().getDeviceForCurrentThread();
                MultiGpuTracer.verifyDeviceContext(op.opName(), currentDev, currentDev);
            }
            checkForCompression(op);

            if (op instanceof TransformOp) {
                TransformOp t = (TransformOp) op;
                invoke(t, oc);
            } else if (op instanceof ReduceOp) {
                ReduceOp acc = (ReduceOp) op;
                invoke(acc, oc, acc.dimensionsArr());
            } else if (op instanceof ScalarOp) {
                ScalarOp sc = (ScalarOp) op;
                invoke(sc, oc);
            } else if (op instanceof BroadcastOp) {
                BroadcastOp broadcastOp = (BroadcastOp) op;
                invoke(broadcastOp, oc);
            } else if (op instanceof IndexAccumulation) {
                IndexAccumulation indexAccumulation = (IndexAccumulation) op;
                INDArray idxDims = indexAccumulation.dimensions();
                long[] idxDimLong = (idxDims != null && idxDims.data() != null) ? idxDims.toLongVector() : new long[0];
                invoke(indexAccumulation, oc, idxDimLong);
            } else if (op instanceof RandomOp) {
                exec((RandomOp) op, oc, Nd4j.getRandom());
            } else if (op instanceof CustomOp) {
                exec((CustomOp) op, oc);
            }
        } finally {
            // Free non-constant replicated input buffers created by ensureDeviceCoherency.
            // Without this, every op that uses a cross-device input leaks a replica buffer.
            closeReplicatedBuffers();
        }

        return getZ(op, oc);
    }


    @Override
    public TransformOp execAndReturn(TransformOp op) {
        // Route through exec(Op, OpContext) to get device coherency
        exec((Op) op, (OpContext) null);
        return op;
    }



    protected CudaContext invoke(BroadcastOp op, OpContext oc) {
        op.validateDataTypes(oc, experimentalMode.get());
        long st = profilingConfigurableHookIn(op, oc);

        INDArray x = getX(op, oc);
        INDArray y = getY(op, oc);
        INDArray z = getZ(op, oc);

        checkForCompression(op);

        if (CudaEnvironment.getInstance().getConfiguration().isDebug())
            lastOp.set(op.opName());



        // ADR-0203 §7: the family's legacy wrapper through DeclarableOp::execute (which also records the call
        // in the op-coverage ledger), over the normalized broadcast axes.
        long[] broadcastDimensions = op.getDimension(oc);
        broadcastDimensions = broadcastDimensions == null
                ? new long[0] : Shape.normalizeAxis(x.rank(), broadcastDimensions);
        LegacyOpExecution.broadcast(this, Nd4j.getNativeOps(), op, legacyBroadcastFamily(op), x, y, z,
                broadcastDimensions);
        actualizeLegacyOperands(x, y, z);

        profilingConfigurableHookOut(op, oc, st);

        return null;
    }



    protected CudaContext invoke(IndexAccumulation op, OpContext oc, long[] dimension) {
        INDArray x = getX(op, oc);
        INDArray y = getY(op, oc);
        INDArray z = getZ(op, oc);

        // Normalize negative axes first, then check for "reduce all"
        dimension = Shape.normalizeAxis(x.rank(), dimension);
        if (Shape.wholeArrayDimension(dimension)) {
            dimension = new long[0];
        }

        // Empty dimension array means "reduce all dimensions" (scalar output)
        if (dimension.length == 0) {
            if(z == x || z == null) {
                z = Nd4j.createUninitialized(DataType.LONG, new long[0], 'c');
                setZ(z, op, oc);
            }
        }

        boolean keepDims = op.isKeepDims();
        long[] retShape = Shape.reductionShape(x, dimension, true, keepDims);

        if(z == null || x == z) {
            val ret = Nd4j.createUninitialized(DataType.LONG, retShape);

            setZ(ret, op, oc);
            z = ret;
        } else if(!Arrays.equals(retShape, z.shape())){
            throw new IllegalStateException("Z array shape does not match expected return type for op " + op
                    + ": expected shape " + Arrays.toString(retShape) + ", z.shape()=" + Arrays.toString(z.shape()));
        }

        long st = profilingConfigurableHookIn(op);

        checkForCompression(op);


        if (extraz.get() == null)
            extraz.set(new PointerPointer(32));

        if (CudaEnvironment.getInstance().getConfiguration().isDebug())
            lastOp.set(op.opName());

        // Validate dimensions are within rank bounds
        for (int i = 0; i < dimension.length; i++)
            if (dimension[i] >= x.rank())
                throw new ND4JIllegalStateException("Op target dimension " + Arrays.toString(dimension) + " contains element that higher then rank of op.X: [" + x.rank() + "]");

        // ADR-0203 §7: the index-reduce wrapper through DeclarableOp::execute (which also records the call in
        // the op-coverage ledger). A scalar z is a whole-array reduction, as execIndexReduceScalar was; an
        // empty x reaches the native IndexReduce loop, which leaves every z slot at the "no match" sentinel.
        long[] reduceDimensions = z.isScalar() ? new long[0] : dimension;
        if (reduceDimensions.length > 1)
            Arrays.sort(reduceDimensions);
        LegacyOpExecution.reduce(this, Nd4j.getNativeOps(), op, DynamicShapeSlot.LEGACY_INDEX_REDUCE, x, z,
                reduceDimensions, keepDims);
        actualizeLegacyOperands(x, z);

        profilingConfigurableHookOut(op, oc, st);

        return null;

    }


    protected CudaContext invoke(ReduceOp op, OpContext oc, long[] dimension) {
        val context = AtomicAllocator.getInstance().getDeviceContext();

        INDArray x = getX(op, oc);
        INDArray y = getY(op, oc);
        INDArray z = getZ(op, oc);

        if(op instanceof BaseReduceOp && ((BaseReduceOp)op).isEmptyReduce()) {
            //Edge case for TF import compatibility: [x,y].reduce(empty) = [x,y]
            //Note that "empty" axis is NOT the same as length 0, as in INDArray.sum(new int[0]), which means "all dimensions"
            if(z != null) {
                if(!x.isScalar() && !z.isScalar())
                    Preconditions.checkState(x.equalShapes(z), "For empty reductions, result (z) array must have same shape as x shape." +
                            " Got: x=%ndShape, z=%ndShape", x, z);
                z.assign(x);
                return context;
            } else {
                setZ(x.dup(), op, oc);
                return context;
            }
        }

        long st = profilingConfigurableHookIn(op);

        checkForCompression(op);

        // Normalize negative axes first (e.g., -1 → rank-1), then check for "reduce all"
        dimension = Shape.normalizeAxis(x.rank(), dimension);
        if (Shape.wholeArrayDimension(dimension)) {
            dimension = new long[0];
        }

        // FIXME: this should be moved down to C++ on per-op basis
        // reduce to scalar case, ReduceBool ops require special treatment
        // dimension.length == 0 means "reduce all dimensions"
        if (op instanceof BaseReduceBoolOp && x.isEmpty() && dimension.length == 0) {
            if (z == null) {
                op.setZ(Nd4j.scalar(((BaseReduceBoolOp) op).emptyValue()));
            } else {
                z.assign(((BaseReduceBoolOp) op).emptyValue());
            }

            return context;
        }

        if (dimension.length > 1)
            Arrays.sort(dimension);

        // Validate dimensions are within rank bounds
        for (int i = 0; i < dimension.length; i++)
            if (dimension[i] >= x.rank())
                throw new ND4JIllegalStateException("Op target dimension " + Arrays.toString(dimension)
                        + " contains element that higher then rank of op.X: [" + x.rank() + "]");

        if (CudaEnvironment.getInstance().getConfiguration().isDebug())
            lastOp.set(op.opName());

        long[] retShape = Shape.reductionShape(x, dimension, true, op.isKeepDims());

        if (y != null && dimension.length > 0) {
            // Only do TAD validation when we have specific dimensions (not full array reduction)
            //2 options here: either pairwise, equal sizes - OR every X TAD vs. entirety of Y
            if (x.length() == y.length()) {
                //Pairwise
                if (x.tensorsAlongDimension(dimension) != y.tensorsAlongDimension(dimension)) {
                    throw new ND4JIllegalStateException("Number of TADs along dimension don't match: (x shape = " +
                            Arrays.toString(x.shape()) + ", y shape = " + Arrays.toString(y.shape()) +
                            ", dimension = " + Arrays.toString(dimension) + ")");
                }
            } else if(!(op instanceof ReduceOp)) {
                //Every X TAD vs. entirety of Y
                val xTADSize = x.length() / x.tensorsAlongDimension(dimension);

                if (xTADSize != y.length()) {
                    throw new ND4JIllegalStateException("Size of TADs along dimension don't match for pairwise execution:" +
                            " (x TAD size = " + xTADSize + ", y size = " + y.length());
                }
            }
        }

        val dataType = oc != null ? op.resultType(oc) : op.resultType();

        if( z == null ) {
            val ret = Nd4j.createUninitialized(dataType, retShape);
            setZ(ret, op, oc);
            z = ret;
        } else if(z.dataType() != dataType || !Arrays.equals(retShape, z.shape())){
            throw new ND4JIllegalStateException("Output array for op " + op.getClass().getSimpleName() + " should have type " + dataType + " and shape " + Arrays.toString(retShape)
                    + " but has datatype " + z.dataType() + " and shape " + Arrays.toString(z.shape()));
        }

        op.validateDataTypes(null);

        // ADR-0203 §7: the family's legacy wrapper through DeclarableOp::execute (which also records the call
        // in the op-coverage ledger). A scalar z is a whole-array reduction, as the *Scalar entries were.
        long[] reduceDimensions = z.isScalar() ? new long[0] : dimension;
        if (op instanceof Variance && !(y != null && op.getOpType() == Op.Type.REDUCE3)) {
            LegacyOpExecution.summaryStats(this, Nd4j.getNativeOps(), op, x, z, reduceDimensions, op.isKeepDims(),
                    ((Variance) op).isBiasCorrected());
        } else if (y != null && op.getOpType() == Op.Type.REDUCE3) {
            // Only use Reduce3 for actual two-input reductions (dot, cosine, etc.). A broadcast Reduce3
            // compares each X TAD with the whole Y array; complex accumulation (allEuclideanDistances, etc.:
            // x=[xRows,d], y=[yRows,d], z=[xRows,yRows]) compares every X TAD with every Y TAD.
            LegacyOpExecution.reduce3(this, Nd4j.getNativeOps(), op, x, y, z, reduceDimensions,
                    !z.isScalar() && op.isComplexAccumulation());
        } else {
            LegacyOpExecution.reduce(this, Nd4j.getNativeOps(), op, legacyReduceFamily(op), x, z, reduceDimensions,
                    op.isKeepDims());
        }
        actualizeLegacyOperands(x, y, z);

        // No stream drain: a host read of z syncs it through its own counters (syncToPrimary waits for this write).
        profilingConfigurableHookOut(op, oc, st);

        return context;
    }


    protected CudaContext intercept(ScalarOp op, long[] dimension) {
        return intercept(op, null, dimension);
    }

    protected CudaContext intercept(ScalarOp op, OpContext oc, long[] dimension) {
        op.validateDataTypes(oc, experimentalMode.get());
        INDArray scalars = getY(op, oc);
        if (scalars == null)
            throw new ND4JIllegalStateException("Scalar op along dimensions requires one scalar per TAD as its second input");
        long st = profilingConfigurableHookIn(op, oc);

        if (CudaEnvironment.getInstance().getConfiguration().isDebug())
            lastOp.set(op.opName());

        INDArray x = getX(op, oc);
        INDArray z = getZ(op, oc);
        // ADR-0203 §7: the family's legacy wrapper through DeclarableOp::execute (which also records the call
        // in the op-coverage ledger). The scalars travel as an x-rank view with unit extents on the TAD axes;
        // the wrapper types the operands natively.
        long[] scalarDimensions = Shape.normalizeAxis(x.rank(), dimension);
        LegacyOpExecution.scalarAlongDimensions(this, Nd4j.getNativeOps(), op, legacyScalarFamily(op), x,
                scalars, z, scalarDimensions);
        actualizeLegacyOperands(x, scalars, z);

        profilingConfigurableHookOut(op, oc, st);

        return null;
    }

    /** The legacy-slot family code of a scalar op (ADR-0203 §7). */
    private static int legacyScalarFamily(ScalarOp op) {
        switch (op.getOpType()) {
            case SCALAR:
                return DynamicShapeSlot.LEGACY_SCALAR;
            case SCALAR_BOOL:
                return DynamicShapeSlot.LEGACY_SCALAR_BOOL;
            default:
                throw new UnsupportedOperationException("Unknown op type: " + op.getOpType());
        }
    }

    @Override
    public INDArray exec(ScalarOp op) {
        // Route through exec(Op, OpContext) to get device coherency
        return exec((Op) op, (OpContext) null);
    }

    protected CudaContext invoke(ScalarOp op, OpContext oc) {
        // Device coherency is handled by exec(Op, OpContext) before dispatch here.
        INDArray x = getX(op, oc);

        // Handle empty arrays - if input is empty (0 elements), return early with empty output
        if (x != null && x.isEmpty()) {
            INDArray z = getZ(op, oc);
            if (z == null) {
                z = Nd4j.create(op.getOpType() == Op.Type.SCALAR_BOOL ? DataType.BOOL : x.dataType(), x.shape());
                setZ(z, op, oc);
            }
            op.validateDataTypes(oc, experimentalMode.get());
            return null;
        }

        long st = profilingConfigurableHookIn(op, oc);

        checkForCompression(op);

        INDArray y = getY(op, oc);
        INDArray z = getZ(op, oc);


        if(z == null){
            switch (op.getOpType()) {
                case SCALAR:
                    z = x.ulike();
                    setZ(z, op, oc);
                    break;
                case SCALAR_BOOL:
                    z = Nd4j.createUninitialized(DataType.BOOL, x.shape());
                    setZ(z, op, oc);
                    break;
                default:
                    throw new ND4JIllegalStateException("Unknown op type: [" + op.getOpType() +"]");
            }
        }

        op.validateDataTypes(oc, experimentalMode.get());

        if (x.length() != z.length()) {
            // Detailed diagnostic: compare Java-side shape (jvmShapeInfo) vs native shape info buffer
            String xDiag = "x.length()=" + x.length() + " rank=" + x.rank()
                    + " shape=" + Arrays.toString(x.shape())
                    + " empty=" + x.isEmpty()
                    + " nativeShapeInfo=" + Arrays.toString(x.shapeInfoDataBuffer().asInt())
                    + " data.length=" + (x.data() != null ? x.data().length() : "null")
                    + " class=" + x.getClass().getSimpleName();
            String zDiag = "z.length()=" + z.length() + " rank=" + z.rank()
                    + " shape=" + Arrays.toString(z.shape())
                    + " empty=" + z.isEmpty()
                    + " nativeShapeInfo=" + Arrays.toString(z.shapeInfoDataBuffer().asInt())
                    + " data.length=" + (z.data() != null ? z.data().length() : "null")
                    + " class=" + z.getClass().getSimpleName()
                    + " z==oc.out0=" + (oc != null && oc.getOutputArray(0) == z)
                    + " zFromOc=" + (oc != null ? (oc.getOutputArray(0) != null ? "rank=" + oc.getOutputArray(0).rank() + " len=" + oc.getOutputArray(0).length() : "null") : "no-oc");
            throw new ND4JIllegalStateException("op.X length should be equal to op.Z length: ["
                    + Arrays.toString(x.shapeInfoDataBuffer().asInt()) + "] != ["
                    + Arrays.toString(z.shapeInfoDataBuffer().asInt()) + "]\n"
                    + "  X: " + xDiag + "\n"
                    + "  Z: " + zDiag);
        }

        if (CudaEnvironment.getInstance().getConfiguration().isDebug())
            lastOp.set(op.opName());

        // Check for null dimensions AND null data buffer before calling toLongVector()
        INDArray dimArr = op.dimensions();
        if (dimArr != null && dimArr.data() != null) {
            intercept(op, oc, dimArr.toLongVector());
            return null;
        }

        // Ensure scalar is on the current device — op.scalar() may be a constant
        // allocated on device 0 (model load), but the kernel target device may differ
        // (e.g. device 1 after emergency reclaim). Non-P2P access causes error 700.
        INDArray scalar = op.scalar() != null ? op.scalar() : y;
        if (scalar == null)
            throw new ND4JIllegalStateException("Scalar op " + op.opName() + " has no scalar operand");
        if (scalar.data() != null && getDeviceCount() > 1) {
            int scalarDevice = AtomicAllocator.getInstance().getDeviceId(scalar);
            int currentDevice = Nd4j.getAffinityManager().getDeviceForCurrentThread();
            if (scalarDevice >= 0 && scalarDevice != currentDevice) {
                scalar = Nd4j.getAffinityManager().replicateToDevice(currentDevice, scalar);
            }
        }

        // ADR-0203 §7: the family's legacy wrapper through DeclarableOp::execute (which also records the call
        // in the op-coverage ledger). The wrapper types x, the scalar and z natively, so no operand is
        // pre-converted here.
        LegacyOpExecution.scalar(this, Nd4j.getNativeOps(), op, legacyScalarFamily(op), x, scalar, z);
        actualizeLegacyOperands(x, scalar, z);

        profilingConfigurableHookOut(op, oc, st);

        return null;
    }

    protected CudaContext invoke(TransformOp op, OpContext oc) {
        // Device coherency is handled by exec(Op, OpContext) before dispatch here.
        INDArray x = getX(op, oc);

        long st = profilingConfigurableHookIn(op);

        INDArray y = getY(op, oc);
        INDArray z = getZ(op, oc);

        checkForCompression(op);


        if (CudaEnvironment.getInstance().getConfiguration().isDebug())
            lastOp.set(op.opName());

        INDArray ret = null;


        if (z == null) {
            ret = Nd4j.createUninitialized(op.resultType(), x.shape(), x.ordering());
            setZ(ret, op, oc);
            z = ret;
        }

        // In-place transform on a view: the view shares its DataBuffer with a parent array.
        // On CUDA, OpaqueNDArray.fromINDArray() calls syncToSpecial() on the shared DataBuffer
        // which does H→D for the entire buffer. The kernel writes results to the view's region
        // on device, but the shared DataBuffer's actuality counters track the whole buffer, not
        // per-element regions. When the same buffer is later read, syncToPrimary (D→H) may not
        // correctly round-trip the view's portion because the host still holds pre-op values and
        // the counter state can get confused when the same OpaqueNDArray serves as both x and z.
        // Fix: dup the view to a contiguous standalone array, execute the op on it, then copy
        // results back to the original view.
        boolean viewInPlace = false;
        INDArray originalView = null;
        if (x == z && x.isView()) {
            viewInPlace = true;
            originalView = x;
            x = x.dup(x.ordering());
            z = x;
            if (oc != null) {
                oc.setInputArray(0, x);
                oc.setOutputArray(0, z);
            } else {
                op.setX(x);
                op.setZ(z);
            }
        }

        op.validateDataTypes(oc, experimentalMode.get());

        // DSP lifecycle diagnostic: detect closed DataBuffers before kernel launch.
        if (op.getOpType() == Op.Type.TRANSFORM_ANY) {
            if (z != null && z.data() != null && z.data().wasClosed()) {
                throw new IllegalStateException(String.format(
                    "TRANSFORM_ANY: destination has CLOSED DataBuffer. " +
                    "z.shape=%s z.dtype=%s z.id=%d op=%s",
                    Arrays.toString(z.shape()), z.dataType(), z.getId(), op.opName()));
            }
            if (x != null && x.data() != null && x.data().wasClosed()) {
                throw new IllegalStateException(String.format(
                    "TRANSFORM_ANY: source has CLOSED DataBuffer. " +
                    "x.shape=%s x.dtype=%s x.id=%d op=%s",
                    Arrays.toString(x.shape()), x.dataType(), x.getId(), op.opName()));
            }
        }

        // ADR-0203 §7: the family's legacy wrapper through DeclarableOp::execute (which also records the call
        // in the op-coverage ledger).
        if (y != null) {
            switch (op.getOpType()) {
                case TRANSFORM_BOOL:
                case PAIRWISE_BOOL:
                    LegacyOpExecution.pairwise(this, Nd4j.getNativeOps(), op, DynamicShapeSlot.LEGACY_PAIRWISE_BOOL,
                            x, y, z);
                    break;
                default:
                    LegacyOpExecution.pairwise(this, Nd4j.getNativeOps(), op,
                            DynamicShapeSlot.LEGACY_PAIRWISE_TRANSFORM, x, y, z);
                    break;
            }
        } else {
            switch (op.getOpType()) {
                case TRANSFORM_ANY:
                    LegacyOpExecution.transform(this, Nd4j.getNativeOps(), op, DynamicShapeSlot.LEGACY_TRANSFORM_ANY,
                            x, z);
                    break;
                case TRANSFORM_FLOAT:
                    LegacyOpExecution.transform(this, Nd4j.getNativeOps(), op,
                            DynamicShapeSlot.LEGACY_TRANSFORM_FLOAT, x, z);
                    break;
                case TRANSFORM_BOOL:
                    LegacyOpExecution.transform(this, Nd4j.getNativeOps(), op, DynamicShapeSlot.LEGACY_TRANSFORM_BOOL,
                            x, z);
                    break;
                case TRANSFORM_SAME:
                    LegacyOpExecution.transform(this, Nd4j.getNativeOps(), op, DynamicShapeSlot.LEGACY_TRANSFORM_SAME,
                            x, z);
                    break;
                case TRANSFORM_STRICT: {
                    // Some "strict" ops (e.g. log1p, tanh) declare setAllowedInputTypes(ANY) and
                    // widen a non-floating input to a floating output natively; cast up-front so
                    // native always sees matching floating types for both operands, mirroring
                    // NDArray::applyTransform(StrictOps,...) on the C++ side. castTo() returns
                    // `x` itself when the dtype already matches, so this is a no-op in the
                    // common case.
                    INDArray xStrict = x.castTo(z.dataType());
                    LegacyOpExecution.transform(this, Nd4j.getNativeOps(), op,
                            DynamicShapeSlot.LEGACY_TRANSFORM_STRICT, xStrict, z);
                    break;
                }
                default:
                    throw new UnsupportedOperationException("Unknown transform type: [" + op.getOpType() + "]");
            }
        }
        actualizeLegacyOperands(x, y, z);

        // Copy results from the temporary contiguous array back to the original view and restore
        // op/context bindings so callers (e.g. Transforms.exp(view, false)) receive the original view.
        if (viewInPlace && originalView != null) {
            originalView.assign(z);
            if (oc != null) {
                oc.setInputArray(0, originalView);
                oc.setOutputArray(0, originalView);
            } else {
                op.setX(originalView);
                op.setZ(originalView);
            }
        }

        profilingConfigurableHookOut(op, oc, st);

        return null;
    }


    /**
     * This method executes specified RandomOp using default RNG available via Nd4j.getRandom()
     *
     * @param op
     */
    @Override
    public INDArray exec(RandomOp op) {
        return exec(op, Nd4j.getRandom());
    }


    @Override
    public INDArray exec(RandomOp op, Random rng) {
        return exec(op, null, rng);
    }

    public INDArray exec(RandomOp op, OpContext oc, Random rng) {
        try {
            if (!skipDeviceCoherency.get()) {
                if (oc != null) {
                    ensureDeviceCoherency(oc.getInputArrays(), oc.getOutputArrays(), oc,
                            op instanceof CustomOp ? (CustomOp) op : null);
                } else {
                    ensureDeviceCoherencyForOp(op);
                }
            }
            INDArray x = getX(op, oc);
            INDArray y = getY(op, oc);
            INDArray z = getZ(op, oc);

            if(op instanceof BaseRandomOp && ((BaseRandomOp)op).isTripleArgRngOp() && z != null && x == null && y == null){
                //Ugly hack to ensure the triple arg call occurs
                //See GaussianDistribution.setZ etc
                x = z;
                y = z;
            }

            long st = profilingConfigurableHookIn(op);

            checkForCompression(op);


            if (rng.getStatePointer() == null)
                throw new IllegalStateException(
                        "You should use one of NativeRandom classes for NativeOperations execution");

            if (CudaEnvironment.getInstance().getConfiguration().isDebug())
                lastOp.set(op.opName());

            // ADR-0203 §7: the random wrapper through DeclarableOp::execute (which also records the call in
            // the op-coverage ledger), drawing from and advancing rng in place. The operands are execRandom3's
            // (x and y), execRandom2's (x) or execRandom's (none); native keeps the ones the op reads, and a
            // missing required operand (DropOut without x) fails there.
            INDArray randomX = x != null && z != null ? x : null;
            INDArray randomY = randomX != null && y != null ? y : null;
            LegacyOpExecution.random(this, Nd4j.getNativeOps(), op, randomX, randomY, z, rng);
            actualizeLegacyOperands(randomX, randomY, z);

            profilingConfigurableHookOut(op, oc, st);

            return z;
        } finally {
            closeReplicatedBuffers();
        }
    }

    /**
     * This method return set of key/value
     * and key/key/value objects,
     * describing current environment
     *
     * @return
     */
    @Override
    public synchronized Properties getEnvironmentInformation() {
        if (properties == null) {
            Properties props = super.getEnvironmentInformation();

            List<Map<String, Object>> devicesList = new ArrayList<>();

            // fill with per-device information: name, memory, versions
            for (int i = 0; i < Nd4j.getNativeOps().getAvailableDevices(); i++) {
                Map<String, Object> deviceProps = new HashMap<>();

                deviceProps.put(Nd4jEnvironment.CUDA_DEVICE_NAME_KEY, Nd4j.getNativeOps().getDeviceName(i));
                deviceProps.put(Nd4jEnvironment.CUDA_FREE_MEMORY_KEY, Nd4j.getNativeOps().getDeviceFreeMemory(i));
                deviceProps.put(Nd4jEnvironment.CUDA_TOTAL_MEMORY_KEY, Nd4j.getNativeOps().getDeviceTotalMemory(i));
                deviceProps.put(Nd4jEnvironment.CUDA_DEVICE_MAJOR_VERSION_KEY, (long) Nd4j.getNativeOps().getDeviceMajor(i));
                deviceProps.put(Nd4jEnvironment.CUDA_DEVICE_MINOR_VERSION_KEY, (long) Nd4j.getNativeOps().getDeviceMinor(i));

                devicesList.add(i, deviceProps);
            }

            // fill with basic general info
            props.put(Nd4jEnvironment.BACKEND_KEY, "CUDA");
            props.put(Nd4jEnvironment.CUDA_NUM_GPUS_KEY, Nd4j.getNativeOps().getAvailableDevices());
            props.put(Nd4jEnvironment.CUDA_DEVICE_INFORMATION_KEY, devicesList);
            props.put(Nd4jEnvironment.BLAS_VENDOR_KEY, (Nd4j.factory().blas()).getBlasVendor().toString());
            props.put(Nd4jEnvironment.HOST_FREE_MEMORY_KEY, Pointer.maxBytes() - Pointer.totalBytes());

            // fill bandwidth information
            props.put(Nd4jEnvironment.MEMORY_BANDWIDTH_KEY, PerformanceTracker.getInstance().getCurrentBandwidth());

            properties = props;
        } else {

            List<Map<String, Object>> devicesList = (List<Map<String, Object>>) properties.get(Nd4jEnvironment.CUDA_DEVICE_INFORMATION_KEY);

            // just update information that might change over time
            for (int i = 0; i < Nd4j.getNativeOps().getAvailableDevices(); i++) {
                Map<String, Object> dev = devicesList.get(i);

                dev.put(Nd4jEnvironment.CUDA_FREE_MEMORY_KEY, Nd4j.getNativeOps().getDeviceFreeMemory(i));
                dev.put(Nd4jEnvironment.CUDA_TOTAL_MEMORY_KEY, Nd4j.getNativeOps().getDeviceTotalMemory(i));
            }

            properties.put(Nd4jEnvironment.CUDA_DEVICE_INFORMATION_KEY, devicesList);
            properties.put(Nd4jEnvironment.HOST_FREE_MEMORY_KEY, Pointer.maxBytes() - Pointer.totalBytes());

            // fill bandwidth information
            properties.put(Nd4jEnvironment.MEMORY_BANDWIDTH_KEY, PerformanceTracker.getInstance().getCurrentBandwidth());
        }
        return properties;
    }

    @Override
    public TADManager getTADManager() {
        return tadManager;
    }

    @Override
    @SuppressWarnings("unchecked")
    public void printEnvironmentInformation() {
        super.printEnvironmentInformation();
    }

    @Override
    public void commit() {
        val ctx = AtomicAllocator.getInstance().getDeviceContext();
        ctx.syncOldStream();
        ctx.syncSpecialStream();
    }

    /**
     * Native CUDA release is ordered behind the queued work that still uses the storage: the device
     * free waits on the GPU for the buffer's last write and every recorded use
     * ({@code DataBuffer::deleteSpecial -> prepareSpecialFree}, which keeps the block out of the pool if that
     * ordering fails), and a host primary is freed only after its own pending copies. Releasing
     * therefore needs no host wait; a commit() here drained the launch stream on every close(),
     * related work or not.
     */
    @Override
    public void prepareRelease() {
    }

    @Override
    public synchronized void refreshCustomOperations() {
        customOps = null;
    }

    @Override
    public synchronized Map<String, CustomOpDescriptor> getCustomOperations() {
        if(customOps == null) {
            String list = Nd4j.getNativeOps().getAllCustomOps();

            if (list == null || list.isEmpty()) {
                log.warn("No customs ops available!");
                customOps = Collections.emptyMap();
                return customOps;
            }

            val map = new HashMap<String, CustomOpDescriptor>();

            String[] split = list.split(";");
            for (String op : split) {
                if (op == null || op.isEmpty())
                    continue;

                String[] another = op.split(":");

                CustomOpDescriptor descriptor = CustomOpDescriptor.builder()
                        .hash(Long.valueOf(another[1]))
                        .numInputs(Integer.valueOf(another[2]))
                        .numOutputs(Integer.valueOf(another[3]))
                        .allowsInplace(Integer.valueOf(another[4]) == 1)
                        .numTArgs(Integer.valueOf(another[5]))
                        .numIArgs(Integer.valueOf(another[6]))
                        .build();

                map.put(another[0], descriptor);
            }

            customOps = Collections.unmodifiableMap(map);
        }

        return customOps;
    }


    /**
     * This method executes given CustomOp
     *
     * PLEASE NOTE: You're responsible for input/output validation
     * @param op Operation to execute
     */
    @Override
    public  INDArray[] exec(@NonNull CustomOp op) {
        // Device placement is centralized in exec(op, context) after finalized outputs
        // have been installed. A second pre-context migration scope here used to switch
        // affinity without restoring it and leaked untracked input replicas.
        val name = op.opName();
        // Set allocation context BEFORE any native calls so allocations are tagged with op name
        if (name != null) {
            Nd4j.getNativeOps().setAllocationContext(name);
        }
        try (val context = buildContext()) {
            op.setupOpContextFromCustomOp(context);
            boolean shapeOverride = op.initializeOutputs(context);
            if (shapeOverride) {
                // Shape calculation reuses this native context and leaves fastpath array bindings behind.
                // Reset them before repopulating the execution context with the finalized outputs.
                context.purgeForReuse();
            }
            long start = profilingConfigurableHookIn(op,context);
            initOpContext(op, shapeOverride, context);

            // Random ops advance Nd4j.getRandom() in place (a device-resident state is read and
            // advanced on the device, no host round-trip); other ops never touch it.
            int rngBinding = bindRandomGenerator(op, context);
            INDArray[] result;
            try {
                result = exec(op, context);
            } finally {
                releaseRandomGenerator(context, rngBinding);
            }
            // NOTE: Do NOT call profilingConfigurableHookOut here.
            // exec(op, context) already calls hookOut internally (at line 2453) and then
            // calls closeReplicatedBuffers() in its finally block. If we call hookOut here
            // after exec(op, context) returns, the OpContext inputs have already been freed
            // by closeReplicatedBuffers(), causing false "closed before call" errors for
            // non-constant cross-device inputs that were migrated as temporary replicas.
            // The inner exec(op,context) handles the complete hookIn/hookOut/cleanup cycle.

            return result;
        } catch (ND4JOpProfilerException e) {
            throw e;
        } catch (Exception e) {
            throw ND4JOpExceptionUtils.opExecutionException(op, null, e);
        } finally {
            // Clear allocation context after op execution
            Nd4j.getNativeOps().clearAllocationContext();
            // Clear ThreadLocal to prevent stale context references
            clearOpContext();
        }


    }




    @Override
    public ExecutionerType type() {
        return ExecutionerType.CUDA;
    }

    @Override
    public String getString(DataBuffer buffer, long index) {
        if (buffer instanceof CudaUtf8Buffer)
            return ((CudaUtf8Buffer) buffer).getString(index);
        if (buffer instanceof CudaUtf16Buffer)
            return ((CudaUtf16Buffer) buffer).getString(index);
        if (buffer instanceof CudaUtf32Buffer)
            return ((CudaUtf32Buffer) buffer).getString(index);
        throw new IllegalArgumentException("getString takes a CUDA string buffer (UTF8, UTF16 or UTF32), got "
                + buffer.getClass().getSimpleName() + " of " + buffer.dataType());
    }

    @Override
    public boolean isExperimentalMode() {
        return experimentalMode.get();
    }



    @Override
    public OpContext buildContext() {
        return new CudaOpContext();
    }

    @Override
    public INDArray[] exec(CustomOp op, OpContext context) {
        try {
            if (!skipDeviceCoherency.get()) {
                ensureDeviceCoherency(context.getInputArrays(), context.getOutputArrays(), context, op);
            }
            if (MultiGpuTracer.ENABLED) {
                int currentDev = Nd4j.getAffinityManager().getDeviceForCurrentThread();
                MultiGpuTracer.verifyDeviceContext(op.opName(), currentDev, currentDev);
            }
            // No stream drain: the op is queued on this thread's stream after its operands' writers (prepare above).
            long st = profilingConfigurableHookIn(op, context);
            if(op instanceof UserDefinedCustomOp) {
                ((UserDefinedCustomOp) op).exec(context);
                // Tick device write for UserDefinedCustomOp outputs too
                for (val out : context.getOutputArrays()) {
                    if (out != null && !out.isEmpty() && out.data() != null) {
                        ((BaseCudaDataBuffer) out.data()).actualizePointerAndIndexer();
                        AtomicAllocator.getInstance().tickDeviceWrite(out);
                    }
                }
                return context.getOutputArrays().toArray(new INDArray[0]);
            }



            if (Nd4j.getEnvironment().isDebugAndVerbose()) {
                for (int outputIndex = 0; outputIndex < context.getOutputArrays().size(); outputIndex++) {
                    INDArray javaOutput = context.getOutputArray(outputIndex);
                    if (javaOutput == null) {
                        continue;
                    }
                    long[] expectedDescriptor = javaOutput.shapeInfoJava();
                    OpaqueNDArray nativeOutput = Nd4j.getNativeOps().getOutputArrayNative(
                            (OpaqueContext) context.contextPointer(), outputIndex);
                    nativeOutput.attachOwner(javaOutput.shapeInfoDataBuffer().opaqueBuffer().backendOwner());
                    long[] nativeDescriptor = nativeOutput.shapeInfo();
                    if (!Arrays.equals(expectedDescriptor, nativeDescriptor)) {
                        throw new ND4JIllegalStateException("CUDA graph context output descriptor diverged before native execution: index="
                                + outputIndex + ", java=" + Arrays.toString(expectedDescriptor)
                                + ", native=" + Arrays.toString(nativeDescriptor));
                    }
                }
            }

            Nd4j.getNativeOps().clearLastError();
            val status = Nd4j.getNativeOps().execCustomOp2(null, op.opHash(), context.contextPointer());
            if (Nd4j.getNativeOps().lastErrorCode() != 0) {
                String msg = Nd4j.getNativeOps().lastErrorMessage();
                Nd4j.getNativeOps().clearLastError();
                throw ND4JOpExceptionUtils.opExecutionException(op, msg, null);
            }

            if (status != 0)
                throw ND4JOpExceptionUtils.opExecutionException(op, "Status code: " + status, null);

            // An in-place call whose output dtype promoted away from its input (see
            // DeclarableOp::getZ) now holds a freshly-allocated native output instead of the
            // staged, wrongly-typed input; adopt it before the actualize/tick loops below so they
            // operate on the array the kernel actually wrote.
            publishInplaceDtypePromotion(op, context);

            // Actualize pointers for context arrays (NOT op.inputArguments()/op.outputArguments()
            // which are stale arrays from graph construction, not the current execution's arrays).
            for (val in : context.getInputArrays()) {
                if (in != null && !in.isEmpty() && in.data() != null)
                    ((BaseCudaDataBuffer) in.data()).actualizePointerAndIndexer();
            }

            // Output actuality is native's: execCustomOp2 keeps each op's own write registration (a
            // host-side write such as legacy_shuffle or the async device-to-host offload stays
            // host-current) and marks device-written only the outputs the op registered no write
            // for. A device-write tick here would override a host write, so the next host read
            // copied the never-written device buffer over it.
            for (val out : context.getOutputArrays()) {
                if (out != null && !out.isEmpty() && out.data() != null)
                    ((BaseCudaDataBuffer) out.data()).actualizePointerAndIndexer();
            }
            publishRuntimeSizedOutputs(op, context);

            profilingConfigurableHookOut(op, context, st);

            if (context.getOutputArrays().isEmpty())
                return new INDArray[0];
            else
                return context.getOutputArrays().toArray(new INDArray[context.getOutputArrays().size()]);
        } finally {
            // Free non-constant replicated input buffers created by ensureDeviceCoherency.
            // Safe to call even if already called by exec(Op, OpContext) — the list is
            // cleared after each call, so the second call finds an empty list.
            closeReplicatedBuffers();
        }
    }

    @Override
    public INDArrayStatistics inspectArray(@NonNull INDArray array) {
        val debugInfo = new Nd4jCuda.DebugInfo();
        val ctx = AtomicAllocator.getInstance().getDeviceContext();
        AtomicAllocator.getInstance().synchronizeHostData(array);

        if (extraz.get() == null)
            extraz.set(new PointerPointer(32));

        val extras = extraz.get().put(
                null,
                ctx.getOldStream(),
                AtomicAllocator.getInstance().getDeviceIdPointer(),
                ctx.getBufferAllocation(),
                ctx.getBufferReduction(),
                ctx.getBufferScalar(),
                ctx.getBufferSpecial());


        Nd4j.getNativeOps().clearLastError();
        Nd4j.getNativeOps().inspectArray(extras, AtomicAllocator.getInstance().getHostPointer(array), (LongPointer) AtomicAllocator.getInstance().getHostPointer(array.shapeInfoDataBuffer()), AtomicAllocator.getInstance().getPointer(array, ctx), (LongPointer) AtomicAllocator.getInstance().getPointer(array.shapeInfoDataBuffer()), debugInfo);

        if (Nd4j.getNativeOps().lastErrorCode() != 0) {
            String msg = Nd4j.getNativeOps().lastErrorMessage();
            Nd4j.getNativeOps().clearLastError();
            throw new RuntimeException(msg);
        }

        return INDArrayStatistics.builder()
                .minValue(debugInfo._minValue())
                .maxValue(debugInfo._maxValue())
                .meanValue(debugInfo._meanValue())
                .stdDevValue(debugInfo._stdDevValue())
                .countInf(debugInfo._infCount())
                .countNaN(debugInfo._nanCount())
                .countNegative(debugInfo._negativeCount())
                .countPositive(debugInfo._positiveCount())
                .countZero(debugInfo._zeroCount())
                .build();
    }


    @Override
    public DataBuffer createShapeInfo(long[] shape, long[] stride, long elementWiseStride, char order, DataType dtype, boolean empty) {
        long extras = ArrayOptionsHelper.composeTypicalChecks(empty, dtype, false, false, false, false, false);
        return createShapeInfo(shape, stride, elementWiseStride, order, dtype, extras);
    }

    @Override
    public DataBuffer createShapeInfo(long[] shape, long[] stride, long elementWiseStride, char order, DataType dtype, boolean empty, boolean isView) {
        long extras = ArrayOptionsHelper.composeTypicalChecks(empty, dtype, false, false, isView, false, false);
        return createShapeInfo(shape, stride, elementWiseStride, order, dtype, extras);
    }

    @Override
    public DataBuffer createShapeInfo(long[] shape, long[] stride, long elementWiseStride, char order, DataType dtype, long extras) {
        LongPointer shapePointer = new LongPointer(shape);
        LongPointer stridePointer = new LongPointer(stride);
        Nd4j.getNativeOps().clearLastError();
        OpaqueConstantShapeBuffer dbf = Nd4j.getNativeOps().shapeBufferEx(shape.length, shapePointer, stridePointer, dtype.toInt(), order, elementWiseStride, extras);
        if (Nd4j.getNativeOps().lastErrorCode() != 0) {
            String msg = Nd4j.getNativeOps().lastErrorMessage();
            Nd4j.getNativeOps().clearLastError();
            throw new RuntimeException(msg);
        }

        dbf.retainReference();

        Pointer primaryShapeInfo = Nd4j.getNativeOps().getConstantShapeBufferPrimary(dbf);
        Pointer specialShapeInfo = Nd4j.getNativeOps().getConstantShapeBufferSpecial(dbf);
        long shapeInfoLength = Shape.shapeInfoLength(shape.length);

        val result = new CudaLongDataBuffer(primaryShapeInfo, specialShapeInfo, shapeInfoLength, true);

        return result;
    }

    @Override
    public TadPack tadShapeInfoAndOffsets(INDArray array, long[] dimension) {
        Nd4j.getNativeOps().clearLastError();
        OpaqueTadPack pack;
        // tadForDimensions copies the axes, so the pointer can be freed right after the call
        try (LongPointer dims = new LongPointer(ArrayUtil.toLongArray(dimension))) {
            pack = Nd4j.getNativeOps().tadOnlyShapeInfo(array.shapeInfoDataBuffer().opaqueBuffer(), dims, dimension.length);
        }

        if (Nd4j.getNativeOps().lastErrorCode() != 0) {
            String msg = Nd4j.getNativeOps().lastErrorMessage();
            Nd4j.getNativeOps().clearLastError();
            throw new RuntimeException(msg);
        }
        if (pack == null || pack.isNull())
            throw new IllegalStateException("tadOnlyShapeInfo returned no TAD pack for dimensions " + Arrays.toString(dimension));

        return tadPacks.computeIfAbsent(pack.address(), address -> {
            LongPointer primaryShapeInfo = Nd4j.getNativeOps().getPrimaryShapeInfo(pack).retainReference();
            LongPointer specialShapeInfo = Nd4j.getNativeOps().getSpecialShapeInfo(pack).retainReference();
            long shapeInfoLength =  Nd4j.getNativeOps().getShapeInfoLength(pack);
            LongPointer primaryOffsets = Nd4j.getNativeOps().getPrimaryOffsets(pack).retainReference();
            LongPointer specialOffsets =  Nd4j.getNativeOps().getSpecialOffsets(pack).retainReference();
            long numTads = Nd4j.getNativeOps().getNumberOfTads(pack);

            val tadShape = new CudaLongDataBuffer(primaryShapeInfo, specialShapeInfo, shapeInfoLength, true);
            val tadOffsets = new CudaLongDataBuffer(primaryOffsets, specialOffsets, numTads, true);

            return new TadPack(tadShape, tadOffsets);
        });
    }

    @Override
    public INDArray createFromDescriptor(DataBuffer shapeInformation) {
        JCublasNDArray ndArray = new JCublasNDArray();
        // Allocate outputs from the descriptor's shape, not its input-view strides or flags.
        ndArray.setShapeInfoDataBuffer(Shape.allocationShapeInfo(shapeInformation));
        long[] shapeInfo = ndArray.shapeInfoJava();
        // Empty descriptors carry their shape and dtype in shape info and have no data buffer.
        if (!Shape.isEmpty(shapeInfo)) {
            ndArray.setData(Nd4j.createBuffer(Shape.dataType(shapeInfo), Shape.length(shapeInfo), false));
        }
        return ndArray;
    }


    @Override
    public DataBuffer createConstantBuffer(long[] values, DataType desiredType) {
        Nd4j.getNativeOps().clearLastError();
        val dbf = Nd4j.getNativeOps().constantBufferLong(desiredType.toInt(), new LongPointer(values), values.length);
        if (Nd4j.getNativeOps().lastErrorCode() != 0) {
            String msg = Nd4j.getNativeOps().lastErrorMessage();
            Nd4j.getNativeOps().clearLastError();
            throw new RuntimeException(msg);
        }
        dbf.retainReference();

        val buffer = Nd4j.createBuffer(Nd4j.getNativeOps().getConstantDataBufferPrimary(dbf), Nd4j.getNativeOps().getConstantDataBufferSpecial(dbf), values.length, desiredType);
        buffer.setConstant(true);

        return buffer;
    }

    @Override
    public DataBuffer createConstantBuffer(double[] values, DataType desiredType)  {
        Nd4j.getNativeOps().clearLastError();
        val dbf = Nd4j.getNativeOps().constantBufferDouble(desiredType.toInt(), new DoublePointer(values), values.length);
        if (Nd4j.getNativeOps().lastErrorCode() != 0) {
            String msg = Nd4j.getNativeOps().lastErrorMessage();
            Nd4j.getNativeOps().clearLastError();
            throw new RuntimeException(msg);
        }
        dbf.retainReference();

        val buffer = Nd4j.createBuffer(Nd4j.getNativeOps().getConstantDataBufferPrimary(dbf), Nd4j.getNativeOps().getConstantDataBufferSpecial(dbf), values.length, desiredType);
        buffer.setConstant(true);

        return buffer;
    }
}

