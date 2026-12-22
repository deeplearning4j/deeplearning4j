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

import lombok.Data;
import lombok.Getter;
import lombok.Setter;
import lombok.extern.slf4j.Slf4j;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.linalg.api.buffer.DataBuffer;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.concurrency.AffinityManager;
import org.nd4j.linalg.api.device.DeviceDescriptor;
import org.nd4j.linalg.api.device.DeviceMemoryManager;
import org.nd4j.linalg.api.device.DeviceRoutingConfiguration;
import org.nd4j.linalg.api.device.MultiGpuTracer;
import org.nd4j.linalg.api.ops.OpContext;
import org.nd4j.linalg.api.ops.executioner.DeviceAwareOpExecutioner;
import org.nd4j.linalg.api.shape.Shape;
import org.nd4j.linalg.api.shape.options.ArrayOptionsHelper;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.nativeblas.NativeOps;
import org.nd4j.nativeblas.NativeOpsHolder;

import org.bytedeco.javacpp.LongPointer;
import org.bytedeco.javacpp.Pointer;

import java.io.Closeable;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.util.*;

/**
 * A compiled execution plan for autoregressive inference with dynamic shapes.
 *
 * <p>Unlike a static execution plan which pre-allocates a fixed workspace,
 * DynamicShapePlan handles the case where shapes change every step (e.g., growing KV cache).
 * It pre-compiles the graph wiring (input/output index mapping, liveness schedule) once,
 * then uses flat array-indexed slots instead of string-keyed HashMaps on each step.</p>
 *
 * <p>Key components:</p>
 * <ul>
 *   <li>{@code slots} — pre-compiled per-op descriptors with integer-indexed wiring</li>
 *   <li>{@code releaseAtStep} — pre-computed liveness: which output slots to release after each step</li>
 *   <li>{@code opContextPool} — pre-allocated OpContext pool (one per slot, reused across calls)</li>
 *   <li>{@code externalInputKeys} — ordered array of constant/variable/placeholder names for external resolution</li>
 * </ul>
 *
 * @see DynamicShapeSlot
 * @see DynamicShapePlanCompiler
 * @see DynamicShapePlanExecutor
 */
@Slf4j
@Getter
public class DynamicShapePlan implements Closeable {

    /**
     * Sentinel {@code targetDeviceId} indicating that a slot is spilled onto the secondary CPU
     * backend (distinct from {@code -1} = default GPU and {@code >= 0} = GPU device index).
     */
    public static final int CPU_SPILLOVER_DEVICE_ID = -2;

    /** Pre-compiled per-op descriptors in execution order. */
    private final DynamicShapeSlot[] slots;

    /** Total number of flat output slots (for INDArray[] allocation). */
    private final int totalOutputSlots;

    /**
     * Release schedule: {@code releaseAtStep[i]} contains the flat output slot indices
     * that become dead after step {@code i} completes. Empty array if nothing to release.
     */
    private final int[][] releaseAtStep;

    /** Pre-allocated OpContext pool, one per slot. Reused across execute() calls. */
    private final OpContext[] opContextPool;

    /**
     * Ordered array of external input variable names (constants, variables, placeholders).
     * External inputs are referenced by negative indices in DynamicShapeSlot.inputSourceIndices:
     * {@code -(index + 1)} maps into this array.
     */
    private final String[] externalInputKeys;

    /**
     * Source type for each external input, parallel to {@code externalInputKeys}.
     * Values: {@link DynamicShapeSlot#SOURCE_CONSTANT}, {@link DynamicShapeSlot#SOURCE_VARIABLE},
     * {@link DynamicShapeSlot#SOURCE_PLACEHOLDER}.
     */
    @Getter private final byte[] externalInputSourceTypes;

    /**
     * Size in bytes of each external input's underlying array (0 when unknown),
     * parallel to {@code externalInputKeys}. Populated for constants and variables
     * at compile time so device placement can pin consumers of huge weights to the
     * device that actually holds the weight instead of planning a cross-device copy
     * that may exceed the target device's capacity limit.
     */
    @Getter private final long[] externalInputBytes;

    /**
     * Threshold above which an external input is treated as a device-placement
     * anchor: the first consumer of such an input is pinned to the device holding
     * the input (largest-budget device). 32 MiB keeps attention norms etc. mobile
     * while anchoring LLM-scale weights.
     */
    public static final long DEVICE_AFFINITY_THRESHOLD_BYTES = 32L * 1024 * 1024;

    /**
     * Owning SameDiff instance for external inputs spliced in from an inlined
     * {@code invoke} sub-function, keyed by the (renamed, collision-safe) external
     * input key. A key absent from this map is owned by the plan's own root SameDiff
     * instance — {@link DynamicShapePlanExecutor} falls back to its own {@code sd}
     * field in that case. Resolving a sub-function-owned constant/variable against
     * the wrong instance would miss updates made through the owning instance's own
     * variable (e.g. a later {@code setArray} on the sub-function), so every lookup
     * of an external input by name must consult this map first.
     *
     * <p>Empty for every plan that does not inline an invoke. Populated only by
     * {@link DynamicShapePlanCompiler}; never serialized to the native plan format.</p>
     */
    @Setter
    private Map<String, SameDiff> externalInputOwners = Collections.emptyMap();

    /**
     * Device holding each external input's array at compile time (-1 when unknown or not a
     * constant/variable), parallel to {@code externalInputKeys}. Device placement anchors on the
     * device that holds the largest share of these bytes ({@link #weightResidentDevice()}).
     * Populated only by {@link DynamicShapePlanCompiler}; never serialized to the native plan
     * format.
     */
    @Setter
    private int[] externalInputDevices;

    /** The set of output variable names this plan was compiled for. */
    private final Set<String> requestedOutputs;

    /**
     * Pre-built mapping from requested output variable name to its flat output slot index.
     * Enables O(1) output collection instead of O(outputs * slots) linear search.
     */
    private final Map<String, Integer> outputNameToSlotIndex;

    /** Whether this plan contains control flow ops (Switch/Merge/Enter/Exit/NextIteration/LoopCond). */
    private final boolean hasControlFlowOps;

    /**
     * Loop regions detected during compilation. Each region describes a while-loop
     * with Merge/LoopCond/Switch/NextIteration/Exit slot indices.
     */
    @Getter private final LoopRegion[] loopRegions;

    /**
     * Describes a while-loop region in the DSP plan.
     */
    @Data
    public static class LoopRegion {
        /** Step index of the Merge op (loop entry / back-edge target). */
        public final int mergeSlot;
        /** Step index of the Switch op (loop gate). */
        public final int switchSlot;
        /** Step index of the NextIteration op (triggers jump-back). */
        public final int nextIterSlot;
        /** Step index of the Exit op (output when loop ends). */
        public final int exitSlot;
        /** First body slot after Switch. */
        public final int bodyStartSlot;
        /** Last body slot (= nextIterSlot). */
        public final int bodyEndSlot;
    }

    // --- Dependency graph for async parallel execution ---

    /** Initial predecessor count per step. A step is ready when its count reaches 0. */
    @Getter private final int[] predecessorCounts;

    /** Predecessor step indices per step (for building predecessor sets for parallel group detection). */
    @Getter private final int[][] predecessors;

    /** Successor step indices per step. When step i completes, decrement predecessorCounts for each successor. */
    @Getter private final int[][] successors;

    /** Consumer count per output slot. A slot is freeable when its consumer count reaches 0. */
    @Getter private final int[] consumerCounts;

    /** Steps with 0 predecessors — execution entry points for async mode. */
    @Getter private final int[] rootSlots;

    /** Number of distinct devices in slot assignments. Computed by assignDevices(). */
    @Getter private int numDistinctDevices = 0;

    /**
     * True once the caller placed this plan's slots explicitly (see
     * {@link #applyExplicitPlacement(int[])}). Automatic placement
     * ({@link #assignDevices()}, {@link #reassignDevices()}) then leaves every slot where
     * the caller put it.
     */
    @Getter private boolean explicitPlacement = false;

    /**
     * Full constructor with dependency graph and loop regions.
     */
    public DynamicShapePlan(DynamicShapeSlot[] slots, int totalOutputSlots, int[][] releaseAtStep,
                            OpContext[] opContextPool, String[] externalInputKeys,
                            byte[] externalInputSourceTypes, long[] externalInputBytes,
                            Set<String> requestedOutputs, Map<String, Integer> outputNameToSlotIndex,
                            boolean hasControlFlowOps, LoopRegion[] loopRegions,
                            int[] predecessorCounts, int[][] predecessors, int[][] successors,
                            int[] consumerCounts, int[] rootSlots) {
        this.slots = slots;
        this.totalOutputSlots = totalOutputSlots;
        this.releaseAtStep = releaseAtStep;
        this.opContextPool = opContextPool;
        this.externalInputKeys = externalInputKeys;
        this.externalInputSourceTypes = externalInputSourceTypes;
        this.externalInputBytes = externalInputBytes != null
                ? externalInputBytes : new long[externalInputKeys.length];
        this.requestedOutputs = requestedOutputs;
        this.outputNameToSlotIndex = outputNameToSlotIndex;
        this.hasControlFlowOps = hasControlFlowOps;
        this.loopRegions = loopRegions;
        this.predecessorCounts = predecessorCounts;
        this.predecessors = predecessors;
        this.successors = successors;
        this.consumerCounts = consumerCounts;
        this.rootSlots = rootSlots;
    }

    /**
     * Backward-compatible constructor without external input sizes or dependency graph.
     */
    public DynamicShapePlan(DynamicShapeSlot[] slots, int totalOutputSlots, int[][] releaseAtStep,
                            OpContext[] opContextPool, String[] externalInputKeys,
                            byte[] externalInputSourceTypes,
                            Set<String> requestedOutputs, Map<String, Integer> outputNameToSlotIndex,
                            boolean hasControlFlowOps, LoopRegion[] loopRegions,
                            int[] predecessorCounts, int[][] predecessors, int[][] successors,
                            int[] consumerCounts, int[] rootSlots) {
        this(slots, totalOutputSlots, releaseAtStep, opContextPool, externalInputKeys,
                externalInputSourceTypes, null,
                requestedOutputs, outputNameToSlotIndex, hasControlFlowOps, loopRegions,
                predecessorCounts, predecessors, successors, consumerCounts, rootSlots);
    }

    /**
     * Backward-compatible constructor without dependency graph.
     */
    public DynamicShapePlan(DynamicShapeSlot[] slots, int totalOutputSlots, int[][] releaseAtStep,
                            OpContext[] opContextPool, String[] externalInputKeys,
                            Set<String> requestedOutputs, Map<String, Integer> outputNameToSlotIndex,
                            boolean hasControlFlowOps) {
        this(slots, totalOutputSlots, releaseAtStep, opContextPool, externalInputKeys,
                new byte[externalInputKeys.length], null,
                requestedOutputs, outputNameToSlotIndex, hasControlFlowOps, null,
                null, null, null, null, null);
    }

    /**
     * Get a human-readable summary of this plan.
     */
    public String getSummary() {
        int totalReleasable = 0;
        for (int[] releases : releaseAtStep) {
            totalReleasable += releases.length;
        }
        return "DynamicShapePlan{slots=" + slots.length +
                ", outputSlots=" + totalOutputSlots +
                ", externalInputs=" + externalInputKeys.length +
                ", releasableSlots=" + totalReleasable +
                ", outputs=" + requestedOutputs +
                "}";
    }

    /**
     * Clear all per-slot shape caches.
     *
     * <p>This MUST be called when a session resets or when a new executor initializes with this plan.
     * The cached DataBuffer references in each slot's {@code cachedOutputShapes} may point to freed
     * GPU memory from a previous session. Reusing these stale references causes memory corruption.</p>
     *
     * <p>The plan itself survives session resets (cached at SameDiff level) because the graph wiring
     * doesn't change. Only the runtime shape cache contents are session-specific.</p>
     */
    public void clearAllShapeCaches() {
        if (slots != null) {
            for (DynamicShapeSlot slot : slots) {
                if (slot != null) {
                    slot.clearShapeCache();
                }
            }
        }
    }

    /**
     * Auto-assign target devices to plan slots for multi-GPU model parallelism.
     * Queries available CUDA devices and their free memory, then distributes
     * ops across devices proportionally to available memory.
     *
     * <p>For single-GPU or CPU backends, this is a no-op (all slots stay at
     * targetDeviceId=-1, meaning "use current thread's device").</p>
     */
    public void assignDevices() {
        assignDevices(false);
    }

    /**
     * Auto-assign target devices, as {@link #assignDevices()}, with the fit-aware
     * single-device shortcut optionally disabled.
     *
     * @param forceShard when true, skip the "whole plan fits one device" check (see
     *                   {@link #assignDevices(Map, boolean)}) and always run the
     *                   proportional band-fill across every discovered device. Exists
     *                   for callers (e.g. {@code SameDiff#setForceMultiGpuSharding})
     *                   that must exercise the real cross-device split/migrate/replay
     *                   path on a plan that would otherwise comfortably fit one GPU.
     *                   Default (via {@link #assignDevices()}) is false: fit-aware.
     */
    public void assignDevices(boolean forceShard) {
        // An explicit placement is the caller's decision; automatic placement does not revise it.
        if (explicitPlacement) return;
        int numDevices;
        try {
            numDevices = NativeOpsHolder.getInstance().getDeviceNativeOps().getAvailableDevices();
        } catch (Exception e) {
            return; // CPU backend or no devices
        }
        if (slots == null || slots.length == 0 || numDevices <= 0) return;
        DeviceRoutingConfiguration routingConfig = DeviceRoutingConfiguration.current();
        boolean cpuSpilloverAvailable = DeviceAwareOpExecutioner.isCpuExecutionAvailable()
                && routingConfig != null && routingConfig.isAutoFallbackEnabled();
        if (numDevices <= 1 && !cpuSpilloverAvailable) return;

        NativeOps nativeOps = NativeOpsHolder.getInstance().getDeviceNativeOps();
        DeviceMemoryManager memoryManager = DeviceMemoryManager.getInstance();
        boolean simulationActive = memoryManager.isMemorySimulationEnabled();

        // Include every available device. Non-P2P boundaries are handled by the native
        // segment input/output migration path, so peer topology must not remove a GPU
        // from placement. Use pool-aware capacity because cudaMemGetInfo excludes
        // reserved-but-reusable cudaMallocAsync blocks, then cap it by the remaining
        // per-device allocation allowance when one is configured.
        //
        // A device that cannot exchange data with the caller's at all (a Vulkan device of another
        // physical device: Vulkan stages nothing through host memory) could neither receive the
        // plan's inputs nor return its outputs, so it takes no part. Devices without peer access
        // whose transfers stage through host memory stay in.
        AffinityManager affinity = Nd4j.getAffinityManager();
        int callerDevice = affinity.getDeviceForCurrentThread();
        Map<Integer, Long> freeMemory = new LinkedHashMap<>();
        long totalGpuBudget = 0L;
        for (int d = 0; d < numDevices; d++) {
            if (callerDevice >= 0 && d != callerDevice
                    && (!affinity.canTransferBetweenDevices(callerDevice, d)
                            || !affinity.canTransferBetweenDevices(d, callerDevice))) {
                continue;
            }
            long cudaFree = nativeOps.getDeviceFreeMemory(d);
            long total = nativeOps.getDeviceTotalMemory(d);
            boolean p2p = (d == 0) || nativeOps.isPeerAccessSupported(0, d);

            // Add reusable pool memory (reserved but not used by live allocations).
            // cudaMallocAsync can allocate from this without going to the driver.
            long poolReusable = 0;
            try (LongPointer usedPtr = new LongPointer(1);
                 LongPointer reservedPtr = new LongPointer(1)) {
                nativeOps.getMemoryPoolStats(d, usedPtr, reservedPtr);
                long poolUsed = usedPtr.get();
                long poolReserved = reservedPtr.get();
                poolReusable = Math.max(0, poolReserved - poolUsed);
            } catch (Exception ignored) {}

            long physicalAvailable = cudaFree + poolReusable;
            long deviceLimit = Nd4j.getEnvironment().getDeviceLimit(d);
            long deviceAllocated = Nd4j.getEnvironment().getDeviceCounter(d);
            long limitAvailable = deviceLimit > 0
                    ? Math.max(0L, deviceLimit - deviceAllocated)
                    : Long.MAX_VALUE;
            long available = Math.min(physicalAvailable, limitAvailable);

            DeviceDescriptor regDev = memoryManager.getRegisteredDevice(d);
            if (regDev != null && (simulationActive || memoryManager.getMemoryCap(regDev) > 0L)) {
                available = Math.min(available, memoryManager.getAvailableMemory(regDev));
            }

            if (available > 0) {
                freeMemory.put(d, available);
                totalGpuBudget += available;
            }
            log.debug("  Device {}: {}MB cudaFree + {}MB poolReusable = {}MB physical, "
                            + "{}MB placement budget / {}MB total (limit: {}, allocated: {}MB, P2P: {})",
                    d, cudaFree / (1024 * 1024), poolReusable / (1024 * 1024),
                    physicalAvailable / (1024 * 1024), available / (1024 * 1024), total / (1024 * 1024),
                    deviceLimit > 0 ? deviceLimit / (1024 * 1024) + "MB" : "unlimited",
                    deviceAllocated / (1024 * 1024),
                    d == 0 ? "self" : p2p ? "yes" : "no (host-staged transfers)");
        }

        // Include CPU as a 3rd/secondary spillover device ONLY when aggregate GPU budgets cannot
        // hold the plan's additional footprint (excluding external weights already resident on
        // those GPUs, whose bytes are already subtracted from cudaFree/deviceAllocated) or when
        // weights are already CPU-resident. When all GPUs comfortably fit the plan, keep 100% of
        // slots on GPU without triggering unnecessary CPU spillover on >50%-VRAM models.
        if (cpuSpilloverAvailable) {
            long additionalGpuFootprint = estimateAdditionalGpuFootprintBytes(freeMemory.keySet());
            boolean cpuResidentWeights = hasCpuResidentExternalInputs();
            if (freeMemory.isEmpty() || cpuResidentWeights
                    || (additionalGpuFootprint > 0L && totalGpuBudget < additionalGpuFootprint)) {
                long cpuAvailable = memoryManager.getAvailableMemory(DeviceDescriptor.cpu());
                if (cpuAvailable > 0L) {
                    freeMemory.put(CPU_SPILLOVER_DEVICE_ID, cpuAvailable);
                    log.info("DSP placement: enabling CPU spillover (gpuBudget={}MB, additionalFootprint={}MB, "
                                    + "cpuResidentWeights={}, cpuAvailable={}MB)",
                            totalGpuBudget / (1024 * 1024), additionalGpuFootprint / (1024 * 1024),
                            cpuResidentWeights, cpuAvailable / (1024 * 1024));
                }
            }
        }

        if (freeMemory.isEmpty()) return;
        if (freeMemory.size() == 1 && !freeMemory.containsKey(CPU_SPILLOVER_DEVICE_ID) && numDevices <= 1) {
            return;
        }
        MultiGpuTracer.traceParallelExec("device-discovery",
                "found " + numDevices + " devices, " + freeMemory.size() + " usable");
        assignDevices(freeMemory, forceShard);
    }

    /**
     * Returns true if any slot in this plan is assigned to {@link #CPU_SPILLOVER_DEVICE_ID}.
     */
    public boolean hasCpuSpilloverSlots() {
        if (slots == null) return false;
        for (DynamicShapeSlot slot : slots) {
            if (slot != null && slot.getTargetDeviceId() == CPU_SPILLOVER_DEVICE_ID) {
                return true;
            }
        }
        return false;
    }

    /**
     * Returns true if every slot in this plan is assigned to {@link #CPU_SPILLOVER_DEVICE_ID}.
     */
    public boolean isAllCpuSpillover() {
        if (slots == null || slots.length == 0) return false;
        for (DynamicShapeSlot slot : slots) {
            if (slot == null || slot.getTargetDeviceId() != CPU_SPILLOVER_DEVICE_ID) {
                return false;
            }
        }
        return true;
    }

    /**
     * Returns the count of slots assigned to {@link #CPU_SPILLOVER_DEVICE_ID}.
     */
    public int getCpuSpilloverSlotCount() {
        if (slots == null) return 0;
        int count = 0;
        for (DynamicShapeSlot slot : slots) {
            if (slot != null && slot.getTargetDeviceId() == CPU_SPILLOVER_DEVICE_ID) {
                count++;
            }
        }
        return count;
    }

    private boolean hasCpuResidentExternalInputs() {
        if (externalInputDevices == null) return false;
        for (int dev : externalInputDevices) {
            if (dev == CPU_SPILLOVER_DEVICE_ID) {
                return true;
            }
        }
        return false;
    }

    private long estimateAdditionalGpuFootprintBytes(Set<Integer> gpuDeviceIds) {
        long total = 0L;
        if (externalInputBytes != null) {
            for (int i = 0; i < externalInputBytes.length; i++) {
                if (externalInputBytes[i] <= 0L) {
                    continue;
                }
                int dev = (externalInputDevices != null && i < externalInputDevices.length)
                        ? externalInputDevices[i] : -1;
                if (dev == CPU_SPILLOVER_DEVICE_ID) {
                    continue;
                }
                if (dev >= 0 && gpuDeviceIds != null && gpuDeviceIds.contains(dev)) {
                    // Already allocated on a target GPU — already reflected in cudaFree / deviceAllocated.
                    continue;
                }
                total += externalInputBytes[i];
            }
        }
        if (slots != null) {
            for (DynamicShapeSlot slot : slots) {
                if (slot != null) {
                    total += estimateSlotOutputBytes(slot);
                }
            }
        }
        return total;
    }

    /**
     * Assign target devices using provided memory budgets per device.
     * Devices with more memory get proportionally more ops. Ops are assigned
     * in execution order, so early ops (typically early layers) go to the
     * device with most memory.
     *
     * @param deviceMemoryBudgets map of deviceId to available bytes for computation
     */
    public void assignDevices(Map<Integer, Long> deviceMemoryBudgets) {
        assignDevices(deviceMemoryBudgets, false);
    }

    /**
     * The device holding the largest share of this plan's constant and variable input bytes
     * (lowest device id on a tie), or -1 when no external input has a known device.
     */
    int weightResidentDevice() {
        if (externalInputDevices == null || externalInputBytes == null) return -1;
        Map<Integer, Long> bytesByDevice = new HashMap<>();
        int n = Math.min(externalInputDevices.length, externalInputBytes.length);
        for (int i = 0; i < n; i++) {
            if (externalInputDevices[i] >= 0 && externalInputBytes[i] > 0) {
                bytesByDevice.merge(externalInputDevices[i], externalInputBytes[i], Long::sum);
            }
        }
        int resident = -1;
        long residentBytes = 0;
        for (Map.Entry<Integer, Long> entry : bytesByDevice.entrySet()) {
            int device = entry.getKey();
            long bytes = entry.getValue();
            if (bytes > residentBytes || (bytes == residentBytes && resident >= 0 && device < resident)) {
                resident = device;
                residentBytes = bytes;
            }
        }
        return resident;
    }

    /**
     * Assign target devices using provided memory budgets per device, as
     * {@link #assignDevices(Map)}, with the fit-aware single-device shortcut
     * optionally disabled.
     *
     * <p>Explicit per-device budgets (as already passed by every direct caller of
     * {@link #assignDevices(Map)}, including tests forcing a split via tiny budgets
     * like {@code Map.of(0, 1L, 1, 1L)}) are unaffected by {@code forceShard=false}:
     * a genuinely tiny budget already fails the fit check on its own. {@code
     * forceShard=true} exists for the no-arg/automatic path (see {@link
     * #assignDevices(boolean)}), which discovers real, multi-gigabyte free memory —
     * there, skipping the fit check is the only way to force the proportional split
     * on a plan that actually fits.</p>
     *
     * @param deviceMemoryBudgets map of deviceId to available bytes for computation
     * @param forceShard          when true, skip the "whole plan fits one device" check
     */
    public void assignDevices(Map<Integer, Long> deviceMemoryBudgets, boolean forceShard) {
        if (deviceMemoryBudgets == null || deviceMemoryBudgets.isEmpty()
                || slots == null || slots.length == 0) return;

        Long cpuBudget = deviceMemoryBudgets.get(CPU_SPILLOVER_DEVICE_ID);
        if (cpuBudget != null && cpuBudget > 0L) {
            assignDevicesWithCpuSpillover(deviceMemoryBudgets, forceShard);
            return;
        }

        // RESIDENT-DEVICE GUARD: the device that holds THIS plan's model (its constant and
        // variable inputs) is the weight-residency anchor. Its REMAINING budget is small by
        // definition (the model is on it), so remaining-budget math must never prune it from
        // the split and never redirect weight consumers away from it. Excluding it inverted
        // the split on the fpna capture host: after load, dev0's remaining allowance was 653MB
        // vs dev1's 7.8GB, so the 10% rule dropped the 24GB card and placed ALL slots on the
        // 8GB card, whose cap then rejected every weight migration. New ops may still land on
        // other devices via their budgets; the resident device is always viable.
        // The anchor is where this plan's own weights live, never the device with the most
        // process-wide allocated bytes: those count every other graph's slots, so a prior
        // graph whose plan sat on device 1 made device 1 the "resident" device of a new model
        // whose weights are all on device 0, and the new plan was placed wholesale on the
        // smaller card (Dsp700BgeWarmupReproTest: a [32 x 512] bge plan spilling to host).
        int residentDevice = weightResidentDevice();

        List<Map.Entry<Integer, Long>> sorted = new ArrayList<>();
        double totalMem = 0.0;
        for (Map.Entry<Integer, Long> entry : deviceMemoryBudgets.entrySet()) {
            Long mem = entry.getValue();
            if (mem != null && mem > 0) {
                sorted.add(entry);
                totalMem += mem;
            }
        }
        if (sorted.isEmpty() || totalMem <= 0.0) return;

        // Capacity sanity: a device whose usable budget is a tiny fraction of the
        // total cannot hold a proportional share of activations + resident weights.
        // Assigning it slots forces mid-plan cross-device migrations that fight its
        // cap (observed: MIGRATION_ADMISSION_REJECT on a 4 GiB secondary with an
        // asymmetric 24 GiB primary — Gemma serving prefill). Drop such devices from
        // the split; the remaining (largest) device absorbs their slots instead.
        // 10% keeps genuinely balanced pairs sharded while pruning token devices.
        final double MIN_DEVICE_BUDGET_FRACTION = 0.10;
        long largestBudget = 0;
        for (Map.Entry<Integer, Long> entry : sorted) {
            largestBudget = Math.max(largestBudget, entry.getValue());
        }
        List<Map.Entry<Integer, Long>> viable = new ArrayList<>(sorted.size());
        for (Map.Entry<Integer, Long> entry : sorted) {
            long budget = entry.getValue();
            if (entry.getKey() == residentDevice
                    || budget >= totalMem * MIN_DEVICE_BUDGET_FRACTION || budget == largestBudget) {
                viable.add(entry);
            } else {
                log.info("Device placement: excluding device {} from DSP split — budget {}MB " +
                                "is below {}% of the {}MB total; its slots stay on larger devices",
                        entry.getKey(), budget / (1024 * 1024),
                        (int) (MIN_DEVICE_BUDGET_FRACTION * 100), totalMem / (1024 * 1024));
            }
        }
        if (viable.isEmpty()) return;
        if (viable.size() < sorted.size()) {
            long viableTotal = 0;
            for (Map.Entry<Integer, Long> entry : viable) viableTotal += entry.getValue();
            totalMem = viableTotal;
            sorted = viable;
        }

        // CAPABILITY-STABLE SORT (proc-064 trace): sort by device IDENTITY order, not
        // remaining budget. Budgets are remaining-FREE memory at compile time, so they
        // flip between generates as devices fill up — doc2's prefill sorted dev1 first
        // (7300MB free) after doc1 left dev0 with 3479MB, assigning ALL slots to the
        // 8GB card, baking that into serialized bytes (breaking park/restore byte
        // identity), and pushing the capture band onto a device that cannot hold its
        // margin. Capability must come from what the card CAN hold: total memory,
        // resident first. This keeps assignments identical across generates, which is
        // also what makes parked-plan serialization byte-identical.
        final int residentFinal = residentDevice;
        final Map<Integer, Long> totalsById = new HashMap<>();
        try {
            NativeOps totalOps = NativeOpsHolder.getInstance().getDeviceNativeOps();
            for (Map.Entry<Integer, Long> entry : sorted) {
                int devId = entry.getKey();
                long physicalTotal = totalOps.getDeviceTotalMemory(devId);
                long deviceLimit = Nd4j.getEnvironment().getDeviceLimit(devId);
                long effectiveTotal = (deviceLimit > 0 && physicalTotal > 0)
                        ? Math.min(physicalTotal, deviceLimit)
                        : (deviceLimit > 0 ? deviceLimit : physicalTotal);
                totalsById.put(devId, effectiveTotal);
            }
        } catch (Exception totalQueryFailure) {
            log.warn("Device placement: total-memory query failed ({}); retaining budget order",
                    totalQueryFailure.getMessage());
            for (Map.Entry<Integer, Long> entry : deviceMemoryBudgets.entrySet()) {
                totalsById.putIfAbsent(entry.getKey(), entry.getValue());
            }
        }
        sorted.sort((a, b) -> {
            // resident anchor always first
            if (a.getKey() == residentFinal) return -1;
            if (b.getKey() == residentFinal) return 1;
            long totalA = totalsById.getOrDefault(a.getKey(), 0L);
            long totalB = totalsById.getOrDefault(b.getKey(), 0L);
            if (totalA != totalB) return Long.compare(totalB, totalA);
            return Integer.compare(a.getKey(), b.getKey());  // deterministic tiebreak
        });

        // Device-affinity pinning: constants/variables larger than
        // DEVICE_AFFINITY_THRESHOLD_BYTES are copied to the target device when a
        // consumer lands on a different device (see native migrateSlotInputsToTargetDevice).
        // A consumer of such a weight therefore needs the whole weight resident on its
        // device, so pin the FIRST consumer of each anchored external input to the
        // device that physically holds the input. This prevents plan-killing migrations
        // of multi-GB weights to small-capacity devices (e.g. the tied lm-head embedding
        // copy to a 4 GiB secondary device).
        int anchorDevice = residentDevice >= 0 ? residentDevice : sorted.get(0).getKey();

        // Capture-capacity gate (proc-051 contract): native graph capture (cudagraph.cu
        // pre-capture check) requires 20% of a segment's slot bytes FREE on the capturing
        // device at capture time. A device whose entire budget is consumed by its own
        // slot band fails that check at runtime, killing the nested generate with
        // KERNEL_FAILURE. Band assignment below therefore caps each device's band at
        // budget/1.2 — leaving 20% of the band as free capture headroom — instead of
        // allowing the proportional split to fill the budget exactly. Devices that
        // cannot even hold that margin over a minimal band stay in the split (their
        // target shrinks to ~0 and they simply receive no band).
        // NOTE (proc-053 lesson): a gate computed from estimateSlotOutputBytes() here is
        // inert — slot shapes are unknown before warmup, so the estimate is 0. The
        // reservation must live in the BAND FILL where budgets are known per device.

        boolean[] pinned = new boolean[slots.length];
        int pinnedCount = 0;
        long[] externalInputBytes = getExternalInputBytes();
        if (externalInputBytes != null) {
            int[] firstConsumer = new int[externalInputBytes.length];
            Arrays.fill(firstConsumer, -1);
            for (int s = 0; s < slots.length; s++) {
                DynamicShapeSlot slot = slots[s];
                int[] srcIdx = slot.getInputSourceIndices();
                byte[] srcTypes = slot.getInputSourceTypes();
                if (srcIdx == null || srcTypes == null) continue;
                for (int i = 0; i < srcIdx.length && i < srcTypes.length; i++) {
                    if (srcIdx[i] >= 0 || srcTypes[i] == DynamicShapeSlot.SOURCE_OP_OUTPUT) continue;
                    int extIdx = -(srcIdx[i] + 1);
                    if (extIdx < 0 || extIdx >= externalInputBytes.length) continue;
                    if (externalInputBytes[extIdx] < DEVICE_AFFINITY_THRESHOLD_BYTES) continue;
                    // Placeholder-backed anchors (e.g. caller-managed KV cache) have no
                    // stable resident device — pin only constants/variables. The source
                    // type check at native time uses the same distinction.
                    if (externalInputSourceTypes != null
                            && extIdx < externalInputSourceTypes.length
                            && externalInputSourceTypes[extIdx] != DynamicShapeSlot.SOURCE_CONSTANT
                            && externalInputSourceTypes[extIdx] != DynamicShapeSlot.SOURCE_VARIABLE) {
                        continue;
                    }
                    if (firstConsumer[extIdx] < 0) firstConsumer[extIdx] = s;
                }
            }
            for (int extIdx = 0; extIdx < firstConsumer.length; extIdx++) {
                int consumer = firstConsumer[extIdx];
                if (consumer >= 0 && !pinned[consumer]) {
                    slots[consumer].setTargetDeviceId(anchorDevice);
                    pinned[consumer] = true;
                    pinnedCount++;
                }
            }
            if (pinnedCount > 0) {
                log.debug("Device affinity: pinned {} anchor-weight consumer(s) to device {}",
                        pinnedCount, anchorDevice);
            }
        }

        // Proportional fill over the remaining unpinned slots, preserving execution
        // order: devices with more memory get proportionally more of the unpinned ops.
        //
        // BYTE-AWARE band fill: each device's target is a share of the total
        // slot BYTES, not a share of slot count. A count split on a heterogeneous
        // byte distribution strands consecutive large intermediates on a small
        // device whose cap then rejects mid-plan migrations (observed: 62MB
        // slot-3969 output planned onto a 4 GiB secondary whose ~40MB headroom
        // could not admit the copy — Gemma serving, slot 3900 matmul). Shapes are
        // known at placement time only from static shape-infos (zero-input ops; the
        // Java slot shape cache is never populated); unknown-shape slots consume the
        // mean bytes of the known slots (0 when nothing is known — then the
        // fill falls back to the COUNT-proportional target computed in the band
        // loop below, matching the pre-byte-aware split).
        int assigned = 0;
        long totalUnpinnedBytes = 0L;
        long[] slotBytes = new long[slots.length];
        int knownShapeSlots = 0;
        long knownShapeBytes = 0L;
        for (int s = 0; s < slots.length; s++) {
            if (pinned[s]) {
                slotBytes[s] = -1L; // pinned: no quota consumption
                continue;
            }
            long bytes = estimateSlotOutputBytes(slots[s]);
            slotBytes[s] = bytes;
            if (bytes > 0) {
                knownShapeSlots++;
                knownShapeBytes += bytes;
            }
            totalUnpinnedBytes += bytes;
        }
        long avgUnpinnedBytes = knownShapeSlots > 0 ? knownShapeBytes / knownShapeSlots : 0L;
        // Treat every unpinned slot as at least average-sized so a band of
        // unknown-shape slots still reserves proportional capacity per device.
        long effectiveTotalBytes = 0L;
        for (int s = 0; s < slots.length; s++) {
            if (slotBytes[s] < 0) continue;
            effectiveTotalBytes += Math.max(slotBytes[s], avgUnpinnedBytes);
        }

        // WHOLE-PLAN-FITS-THE-FIRST-BAND short-circuit (byte-aware only — this must
        // never engage for the count-proportional fallback below, which legitimately
        // spreads small symbolic-weight budgets like {0:1,1:8} across every device).
        // The proportional loop below sizes each non-last device's band as a SHARE of
        // the plan's total bytes (cumulativeMem/totalMem * effectiveTotalBytes), which
        // is always strictly less than the plan's full size whenever more than one
        // device is present. A plan that cannot be subdivided below one slot (most
        // obviously a single-slot plan, where effectiveTotalBytes IS that one slot's
        // cost) therefore always overflows every non-last device's band on its very
        // first slot and free-falls, device after device, until it lands on whichever
        // device happens to be LAST — even when the first (resident/largest) device
        // could hold the entire plan many times over. Fix: if the whole byte-known,
        // unpinned plan fits within the first sorted device's own real budget, place
        // it there in full and leave every other device's band empty — bands still
        // fill in device order, but a plan that fits the first band must stay there.
        long firstDeviceBudget = sorted.get(0).getValue();
        // CAPTURE-HEADROOM MARGIN for the single-device fit decision: native graph
        // capture (cudagraph.cu pre-capture check, see the capture-capacity gate note
        // above) requires ~20% of a device's budget free at capture time. A plan judged
        // to "fit" must leave that margin, not exactly fill the budget, or it stays on
        // one device only to fail capture there. This margin applies ONLY to the
        // single-device fit check below — it must never feed into the proportional
        // band-fill, which already has its own (reverted, see the NOTE below) history
        // with margins computed from unknown pre-warmup shapes.
        final double CAPTURE_HEADROOM_FACTOR = 1.2;
        long firstDeviceBudgetWithHeadroom = (long) (firstDeviceBudget / CAPTURE_HEADROOM_FACTOR);

        // KNOWN-FOOTPRINT FIT CHECK (byte-aware AND pre-warmup unknown-shape cases
        // alike): the plan's resident constants/variables are known at compile time via
        // getExternalInputBytes(), independent of warmup, and effectiveTotalBytes adds
        // whatever slot-output sizes ARE known here: only zero-input ops' static shapes,
        // since this placement runs before the plan's first execution. Slot activations
        // are therefore NOT part of this decision; the native plan re-checks placement
        // against each device's capacity after its first shape pre-pass resolves every
        // slot's output shape, and moves slots that would not fit (placeSlotsByCapacity
        // in NativeDynamicShapePlan.cpp). The sum here is the plan's known compile-time
        // requirement. If that fits the anchor device's own budget (minus headroom),
        // auto-sharding buys nothing but cross-device migrations for a model that was
        // always going to live on one GPU — place every slot there and leave every
        // other device's band empty. A plan that has NEITHER known external-input bytes
        // NOR known slot bytes has a known footprint of exactly zero, which trivially
        // "fits" too: there is nothing yet to prove it needs more than one device, and
        // the real limiter — resident weight size once materialized — is still caught
        // by this same check the moment externalInputBytes is non-trivial (the fpna and
        // Gemma-prefill production cases this guards: large resident weights that
        // exceed the anchor device's own budget correctly fall through to the
        // proportional band logic below, same as before this check existed).
        long knownExternalInputBytes = 0L;
        for (long bytes : externalInputBytes) {
            if (bytes > 0) knownExternalInputBytes += bytes;
        }
        long knownFootprintBytes = knownExternalInputBytes + effectiveTotalBytes;
        if (!forceShard && knownFootprintBytes <= firstDeviceBudgetWithHeadroom) {
            int firstDeviceId = sorted.get(0).getKey();
            for (int s = 0; s < slots.length; s++) {
                slots[s].setTargetDeviceId(firstDeviceId);
            }
            computeNumDistinctDevices();
            log.debug("Device placement: whole plan ({} known footprint bytes = {} external-input + "
                            + "{} slot-output) fits device {}'s {} MB budget (20% capture headroom "
                            + "reserved) — staying there, {} trailing device(s) left empty",
                    knownFootprintBytes, knownExternalInputBytes, effectiveTotalBytes, firstDeviceId,
                    firstDeviceBudget / (1024 * 1024), sorted.size() - 1);
            return;
        } else if (forceShard && knownFootprintBytes <= firstDeviceBudgetWithHeadroom) {
            log.debug("Device placement: whole plan ({} known footprint bytes) fits device {}'s {} MB "
                            + "budget, but forceShard=true — proportionally sharding anyway",
                    knownFootprintBytes, sorted.get(0).getKey(), firstDeviceBudget / (1024 * 1024));
        }

        long cumulativeMem = 0L;
        long assignedBytes = 0L;
        long unpinnedAssignedTotal = 0L;
        int remainingSlots = slots.length - pinnedCount;
        for (int i = 0; i < sorted.size(); i++) {
            int deviceId = sorted.get(i).getKey();
            long deviceMem = sorted.get(i).getValue();
            cumulativeMem += deviceMem;

            boolean lastDevice = i == sorted.size() - 1;
            long bytesTarget = lastDevice
                    ? effectiveTotalBytes
                    : (long) Math.round((double) cumulativeMem / totalMem * effectiveTotalBytes);

            // NOTE: a capture-margin band cap (proc-051/053/059) was tried here and
            // removed: it compared the CUMULATIVE assignedBytes against a PER-DEVICE
            // allowance, the last device bypassed it via !lastDevice, and with
            // unknown pre-warmup shapes both sides are ~0 so it never fired
            // (proc-061/068 traces). Capture-time free memory is enforced by the
            // native pre-capture check; this Java layer must not guess margins.

            // COUNT-PROPORTIONAL TARGET (parallel to the byte target). Pre-warmup
            // placement often runs with zero shape-known slots: then avgUnpinnedBytes=0,
            // slotCost=0 for every slot, and the byte stop condition (assignedBytes +
            // slotCost > bytesTarget, i.e. 0 > 0) can never fire — so the band never
            // fills and EVERY slot lands on the first (largest) device. Observed as
            // DevicePlacement{device0=N ops} on the 2-GPU sharding host
            // (assertUsesEveryCudaDevice failures, proc-034/035/037): the comment
            // above claiming a degrade to "the old count split" was wrong — the old
            // loop (pre-ecdb405f9e) computed slotsForDevice from a count target.
            // Restore that invariant: when nothing is byte-known, the old loop's
            // CUMULATIVE count boundary decides each device's band — a device
            // stops once the running total of unpinned slots reaches
            // round(cumulativeMem/totalMem * remainingSlots), and the last device
            // takes the remainder (26/3/3 for 8:1:1 over 32 slots).
            long cumulativeCountTarget = lastDevice
                    ? remainingSlots
                    : (long) Math.round((double) cumulativeMem / totalMem * remainingSlots);
            boolean byteAware = avgUnpinnedBytes > 0;
            int deviceSlotStart = assigned;
            while (assigned < slots.length) {
                if (pinned[assigned]) {
                    // Skip pinned slots without consuming budget: their device is
                    // dictated by weight residency, not by the proportional split.
                    assigned++;
                    continue;
                }
                if (!lastDevice) {
                    if (byteAware) {
                        long slotCost = Math.max(slotBytes[assigned], avgUnpinnedBytes);
                        if (assignedBytes + slotCost > bytesTarget) {
                            break; // this device's byte band is full; next device takes over
                        }
                    } else if (unpinnedAssignedTotal >= cumulativeCountTarget) {
                        break; // this device's count band is full; next device takes over
                    }
                }
                slots[assigned].setTargetDeviceId(deviceId);
                assignedBytes += Math.max(slotBytes[assigned], avgUnpinnedBytes);
                unpinnedAssignedTotal++;
                assigned++;
            }
            MultiGpuTracer.traceDeviceAssignment(deviceId, assigned - deviceSlotStart, slots.length,
                    deviceMem / (1024 * 1024), (long) (totalMem / (1024 * 1024)),
                    true /* P2P status not tracked here, logged in assignDevices() */);
        }
        if (avgUnpinnedBytes > 0) {
            log.debug("Device placement: byte-aware band split over {} unpinned slots, "
                            + "{}MB total (avg {}MB/slot, {} shape-known slots)",
                    remainingSlots, effectiveTotalBytes / (1024 * 1024),
                    avgUnpinnedBytes / (1024 * 1024), knownShapeSlots);
        }

        // OBSERVABILITY (2026-09-23 review): bounded one-line placement trace. The
        // multi-GPU capture failure (proc-051/053/059/061) cannot be root-caused
        // without knowing who assigned slots where. This logs the assignment inputs
        // and outcome for every placement; the reviewer-mandated diagnostic before
        // any further policy change.
        StringBuilder placementTrace = new StringBuilder("assignDevices: budgets=[");
        boolean firstEntry = true;
        for (Map.Entry<Integer, Long> entry : sorted) {
            if (!firstEntry) placementTrace.append(", ");
            placementTrace.append("dev").append(entry.getKey())
                    .append("=").append(entry.getValue() / (1024 * 1024)).append("MB");
            firstEntry = false;
        }
        placementTrace.append("] resident=").append(residentDevice)
                .append(" totalBytes=").append(effectiveTotalBytes / (1024 * 1024)).append("MB")
                .append(" knownShapes=").append(knownShapeSlots).append("/").append(slots.length)
                .append(" avgSlot=").append(avgUnpinnedBytes / 1024).append("KB")
                .append(" pinned=").append(pinnedCount)
                .append(" ranges=");
        long traceCumulative = 0L;
        firstEntry = true;
        for (int i = 0; i < sorted.size(); i++) {
            int deviceId = sorted.get(i).getKey();
            long bytesTargetForTrace = lastDeviceTrace(i, sorted)
                    ? effectiveTotalBytes
                    : (long) Math.round((double) (traceCumulative += sorted.get(i).getValue())
                            / totalMem * effectiveTotalBytes);
            placementTrace.append("dev").append(deviceId).append("->")
                    .append(bytesTargetForTrace / (1024 * 1024)).append("MB");
            if (i < sorted.size() - 1) placementTrace.append(", ");
        }
        placementTrace.append(" result=").append(getDeviceAssignmentSummary());
        log.info(placementTrace.toString());

        // Compute numDistinctDevices from actual assignments
        computeNumDistinctDevices();

        log.debug("Device placement: {} slots across {} devices — {}",
                slots.length, numDistinctDevices, getDeviceAssignmentSummary());
    }

    /**
     * Capacity-bounded placement when {@link #CPU_SPILLOVER_DEVICE_ID} is present as a
     * 3rd/secondary spillover target.
     *
     * <p>Unlike GPU-only proportional sharding, CPU host RAM (typically 64-256 GB) must NEVER
     * drown out GPU devices via a naive budget ratio. Instead:
     * <ol>
     *   <li>Any slot whose weight is already CPU-resident is pinned to CPU for data locality.</li>
     *   <li>GPU devices (ordered resident-first, then largest capability) fill consecutive slots
     *       up to each GPU's real remaining byte budget.</li>
     *   <li>Once all GPU budgets are exhausted, overflow tail slots spill onto
     *       {@link #CPU_SPILLOVER_DEVICE_ID}.</li>
     *   <li>Loop regions remain cohesive (never split across GPU and CPU inside a loop).</li>
     * </ol></p>
     */
    private void assignDevicesWithCpuSpillover(Map<Integer, Long> deviceMemoryBudgets, boolean forceShard) {
        int residentDevice = weightResidentDevice();

        // Separate GPUs (>= 0) from CPU spillover (-2)
        List<Map.Entry<Integer, Long>> gpuEntries = new ArrayList<>();
        for (Map.Entry<Integer, Long> entry : deviceMemoryBudgets.entrySet()) {
            Integer devId = entry.getKey();
            Long mem = entry.getValue();
            if (devId != null && devId >= 0 && mem != null && mem > 0L) {
                gpuEntries.add(entry);
            }
        }

        // Order GPUs deterministically: resident anchor first, then largest total memory, then id
        Map<Integer, Long> totalsById = new HashMap<>();
        try {
            NativeOps totalOps = NativeOpsHolder.getInstance().getDeviceNativeOps();
            for (Map.Entry<Integer, Long> entry : gpuEntries) {
                int devId = entry.getKey();
                long physicalTotal = totalOps.getDeviceTotalMemory(devId);
                long deviceLimit = Nd4j.getEnvironment().getDeviceLimit(devId);
                long effectiveTotal = (deviceLimit > 0 && physicalTotal > 0)
                        ? Math.min(physicalTotal, deviceLimit)
                        : (deviceLimit > 0 ? deviceLimit : physicalTotal);
                totalsById.put(devId, effectiveTotal);
            }
        } catch (Exception e) {
            for (Map.Entry<Integer, Long> entry : gpuEntries) {
                totalsById.putIfAbsent(entry.getKey(), entry.getValue());
            }
        }
        final int residentFinal = residentDevice;
        gpuEntries.sort((a, b) -> {
            if (a.getKey() == residentFinal) return -1;
            if (b.getKey() == residentFinal) return 1;
            long totalA = totalsById.getOrDefault(a.getKey(), 0L);
            long totalB = totalsById.getOrDefault(b.getKey(), 0L);
            if (totalA != totalB) return Long.compare(totalB, totalA);
            return Integer.compare(a.getKey(), b.getKey());
        });

        // Compute per-slot cost: slot's own output bytes + first-use external weight bytes
        long[] slotCost = new long[slots.length];
        boolean[] pinnedToCpu = new boolean[slots.length];
        long[] extBytes = getExternalInputBytes();
        int[] extDevs = getExternalInputDevices();
        boolean[] extCounted = extBytes != null ? new boolean[extBytes.length] : null;
        long knownCostSum = 0L;
        int knownCostCount = 0;

        for (int s = 0; s < slots.length; s++) {
            DynamicShapeSlot slot = slots[s];
            long cost = estimateSlotOutputBytes(slot);
            int[] srcIdx = slot.getInputSourceIndices();
            byte[] srcTypes = slot.getInputSourceTypes();
            if (srcIdx != null && srcTypes != null) {
                for (int i = 0; i < srcIdx.length && i < srcTypes.length; i++) {
                    byte type = srcTypes[i];
                    if ((type == DynamicShapeSlot.SOURCE_CONSTANT || type == DynamicShapeSlot.SOURCE_VARIABLE)
                            && srcIdx[i] < 0) {
                        int extIdx = -(srcIdx[i] + 1);
                        if (extDevs != null && extIdx >= 0 && extIdx < extDevs.length
                                && extDevs[extIdx] == CPU_SPILLOVER_DEVICE_ID) {
                            pinnedToCpu[s] = true;
                        }
                        if (extBytes != null && extIdx >= 0 && extIdx < extBytes.length
                                && extBytes[extIdx] > 0L && !extCounted[extIdx]) {
                            extCounted[extIdx] = true;
                            if (!pinnedToCpu[s]) {
                                cost += extBytes[extIdx];
                            }
                        }
                    }
                }
            }
            slotCost[s] = cost;
            if (cost > 0L) {
                knownCostSum += cost;
                knownCostCount++;
            }
        }
        long defaultSlotCost = knownCostCount > 0 ? Math.max(1L, knownCostSum / knownCostCount) : 1L;

        // Track remaining budget per GPU and fill GPUs in order until budgets are exhausted
        long[] gpuRemaining = new long[gpuEntries.size()];
        for (int i = 0; i < gpuEntries.size(); i++) {
            gpuRemaining[i] = gpuEntries.get(i).getValue();
        }

        int gpuCursor = 0;
        for (int s = 0; s < slots.length; s++) {
            if (pinnedToCpu[s]) {
                slots[s].setTargetDeviceId(CPU_SPILLOVER_DEVICE_ID);
                continue;
            }
            long cost = slotCost[s] > 0L ? slotCost[s] : defaultSlotCost;

            // Advance past GPUs that cannot fit this slot
            while (gpuCursor < gpuEntries.size() && gpuRemaining[gpuCursor] < cost) {
                gpuCursor++;
            }

            if (gpuCursor < gpuEntries.size()) {
                int gpuId = gpuEntries.get(gpuCursor).getKey();
                slots[s].setTargetDeviceId(gpuId);
                gpuRemaining[gpuCursor] -= cost;
            } else {
                // All GPUs exhausted: spill remaining tail slots to CPU
                slots[s].setTargetDeviceId(CPU_SPILLOVER_DEVICE_ID);
            }
        }

        // Keep loop regions cohesive: if any slot in a loop body spilled to CPU,
        // place the entire loop region on CPU to avoid per-iteration GPU<->CPU bouncing.
        if (loopRegions != null) {
            for (LoopRegion lr : loopRegions) {
                int start = Math.max(0, Math.min(lr.mergeSlot, lr.bodyStartSlot));
                int end = Math.min(slots.length - 1, Math.max(lr.exitSlot, lr.bodyEndSlot));
                boolean anyCpu = false;
                for (int s = start; s <= end; s++) {
                    if (slots[s].getTargetDeviceId() == CPU_SPILLOVER_DEVICE_ID) {
                        anyCpu = true;
                        break;
                    }
                }
                if (anyCpu) {
                    for (int s = start; s <= end; s++) {
                        slots[s].setTargetDeviceId(CPU_SPILLOVER_DEVICE_ID);
                    }
                }
            }
        }

        computeNumDistinctDevices();
        log.info("assignDevicesWithCpuSpillover: {} slots (cpuSpillover={}) -> {}",
                slots.length, getCpuSpilloverSlotCount(), getDeviceAssignmentSummary());
    }

    private static boolean lastDeviceTrace(int i, List<Map.Entry<Integer, Long>> sorted) {
        return i == sorted.size() - 1;
    }

    /**
     * Estimate this slot's output footprint in bytes for byte-aware device
     * placement. Prefers static shape-infos (zero-input ops with compile-time
     * shapes), then the per-slot shape cache from a previous invocation. Returns
     * 0 when the shape is unknown (dynamic shapes not yet observed).
     */
    private static long estimateSlotOutputBytes(DynamicShapeSlot slot) {
        long total = 0L;
        long[][] staticInfos = slot.getStaticOutputShapeInfos();
        if (staticInfos != null && staticInfos.length > 0) {
            for (long[] info : staticInfos) {
                total += shapeInfoBytes(info);
            }
            return total;
        }
        List<DataBuffer> cached = slot.getCachedOutputShapes();
        if (cached != null && !cached.isEmpty()) {
            for (DataBuffer shapeBuf : cached) {
                if (shapeBuf == null) continue;
                total += shapeInfoBytes(shapeBuf.asLong());
            }
        }
        return total;
    }

    /**
     * Byte length of the array described by a ND4J shape-info buffer
     * ({@code [rank, shape..., stride..., extras, ews, order]}). The dtype is
     * encoded in the extras word, so it is decoded with
     * {@link ArrayOptionsHelper#dataType(long[])}; the word right after the
     * shape is a stride (the extras word at rank 1). Returns 0 for an unknown
     * dimension or a dtype without a fixed element width (UTF8/16/32).
     */
    private static long shapeInfoBytes(long[] info) {
        if (info == null || info.length == 0) return 0L;
        int rank = (int) info[0];
        if (rank < 0 || info.length < Shape.shapeInfoLength(rank)) return 0L;
        long elements = 1L;
        for (int d = 1; d <= rank; d++) {
            long dim = info[d];
            if (dim <= 0) return 0L; // dynamic placeholder — unknown
            elements *= dim;
        }
        int width = ArrayOptionsHelper.dataType(info).width();
        return width > 0 ? elements * width : 0L;
    }

    /**
     * Compute numDistinctDevices from actual slot assignments.
     */
    private void computeNumDistinctDevices() {
        if (slots == null || slots.length == 0) {
            numDistinctDevices = 0;
            return;
        }
        Set<Integer> devices = new HashSet<>();
        for (DynamicShapeSlot slot : slots) {
            int dev = slot.getTargetDeviceId();
            devices.add(dev >= 0 ? dev : 0);
        }
        numDistinctDevices = devices.size();
    }

    /**
     * Re-run device assignment with fresh memory budgets. Called after memory-intensive
     * phases (e.g., vision encoder) complete and free GPU memory on secondary devices.
     * Resets all slot assignments to default (-1) before re-running assignDevices().
     */
    public void reassignDevices() {
        reassignDevices(false);
    }

    /**
     * Re-run device assignment with fresh memory budgets, as {@link #reassignDevices()},
     * with the fit-aware single-device shortcut optionally disabled.
     *
     * @param forceShard when true, skip the "whole plan fits one device" check (see
     *                   {@link #assignDevices(boolean)}) on the re-run
     */
    public void reassignDevices(boolean forceShard) {
        if (slots == null || slots.length == 0) return;
        // An explicit placement is not rebalanced: resetting it here would drop the caller's devices.
        if (explicitPlacement) return;
        // Reset all slots to default device
        for (DynamicShapeSlot slot : slots) {
            slot.setTargetDeviceId(-1);
        }
        assignDevices(forceShard); // Re-runs with fresh memory budgets
    }

    /**
     * Place slots on caller-chosen devices: slot {@code i} runs on {@code slotDeviceIds[i]}.
     * The placement is authoritative. {@link #assignDevices()} and {@link #reassignDevices()},
     * which {@code InferenceSession} and {@code SameDiff#reassignDynamicShapePlanDevices()} run
     * for every plan, leave it untouched afterwards.
     *
     * @param slotDeviceIds device id per slot; slots past its length keep their current device
     */
    public void applyExplicitPlacement(int[] slotDeviceIds) {
        if (slots == null || slotDeviceIds == null) return;
        int len = Math.min(slots.length, slotDeviceIds.length);
        for (int i = 0; i < len; i++) {
            slots[i].setTargetDeviceId(slotDeviceIds[i]);
        }
        explicitPlacement = true;
        computeNumDistinctDevices();
    }

    /**
     * Assign a specific device to a range of slots [startSlot, endSlot).
     * Useful for manual pipeline parallelism where layer boundaries are known.
     *
     * @param startSlot inclusive start index
     * @param endSlot   exclusive end index
     * @param deviceId  CUDA device ID to assign
     */
    public void assignDeviceToRange(int startSlot, int endSlot, int deviceId) {
        if (slots == null) return;
        for (int i = Math.max(0, startSlot); i < Math.min(endSlot, slots.length); i++) {
            slots[i].setTargetDeviceId(deviceId);
        }
    }

    /**
     * Get a human-readable summary of device assignments across slots.
     */
    public String getDeviceAssignmentSummary() {
        if (slots == null) return "No slots";
        Map<Integer, Integer> counts = new LinkedHashMap<>();
        for (DynamicShapeSlot slot : slots) {
            counts.merge(slot.getTargetDeviceId(), 1, Integer::sum);
        }
        StringBuilder sb = new StringBuilder("DevicePlacement{");
        boolean first = true;
        for (Map.Entry<Integer, Integer> entry : counts.entrySet()) {
            if (!first) sb.append(", ");
            int devId = entry.getKey();
            sb.append("device").append(devId < 0 ? "Default" : String.valueOf(devId));
            sb.append("=").append(entry.getValue()).append(" ops");
            first = false;
        }
        sb.append("}");
        return sb.toString();
    }

    // ─── Binary Serialization for Native C++ Executor ─────────────────────────

    /** Magic bytes identifying a serialized DSP plan. */
    private static final int DSP_MAGIC = 0x44535031;  // "DSP1" in big-endian
    /** Serialization format version. V2 adds legacy ops. V3 adds control flow. V4 adds external names. V5 adds string args. V6 adds static zero-input output shapes. V7 adds output demand masks. */
    private static final int DSP_VERSION = 7;

    /**
     * Serialize this plan into a compact binary format for the native C++ executor.
     *
     * <p>Binary format:</p>
     * <pre>
     *   Header: magic("DSP1") + version(int32) + numSlots(int32) + totalOutputSlots(int32)
     *           + numExternalInputs(int32) + numRequestedOutputs(int32)
     *   Per-slot: opNameHash(int64), opName(int32 len + UTF-8), numInputs(int32), numOutputs(int32),
     *             inputSourceIndices[numInputs](int32),
     *             inputSourceTypes[numInputs](int8),
     *             outputSlotIndices[numOutputs](int32),
     *             optionalOutputMask[numOutputs](byte),
     *             numIArgs(int32), iArgs[](int64),
     *             numTArgs(int32), tArgs[](double),
     *             numBArgs(int32), bArgs[](byte),
     *             numDArgs(int32), dArgs[](int32),
     *             numSArgs(int32), sArgs[](int32 len + UTF-8),
     *             flags: needsZeroedOutput(byte), isDataDependent(byte),
     *                    outputShapeDependsOnInputValues(byte), needsIntLongSync(byte),
     *                    isCustomOp(byte), targetDeviceId(int32),
     *             legacyOpType(int32), legacyOpNum(int32),
     *             controlFlowType(byte), loopBackTarget(int32), loopRegionIndex(int32),
     *             numStaticOutputShapes(int32),
     *             staticOutputShapes[numStaticOutputShapes](int32 length + int64[length])
     *   Release schedule: for each step: count(int32) + slotIndices[count](int32)
     *   Requested outputs: for each output: slotIndex(int32)
     * </pre>
     *
     * @return serialized plan bytes, or null if serialization fails
     */
    public byte[] serialize() {
        if (slots == null || slots.length == 0) return null;

        // Validate release schedule matches slot count
        if (releaseAtStep.length != slots.length) {
            throw new IllegalStateException(
                "Release schedule length (" + releaseAtStep.length +
                ") does not match slot count (" + slots.length +
                "). The release schedule must have exactly one entry per execution step.");
        }

        // Calculate buffer size
        int size = 24; // Header: magic + version + numSlots + totalOutputSlots + numExternalInputs + numRequestedOutputs
        for (DynamicShapeSlot slot : slots) {
            size += 8;  // opNameHash (long)
            // opName string: 4-byte length + UTF-8 bytes
            byte[] opNameBytes = slot.getOpName() != null ? slot.getOpName().getBytes(StandardCharsets.UTF_8) : new byte[0];
            size += 4 + opNameBytes.length;
            size += 8;  // numInputs + numOutputs (2 ints)
            size += slot.getInputSourceIndices().length * 4;  // inputSourceIndices
            size += slot.getInputSourceTypes().length;          // inputSourceTypes (bytes)
            size += slot.getOutputSlotIndices().length * 4;     // outputSlotIndices
            size += slot.getOutputSlotIndices().length;        // optionalOutputMask
            size += 20; // 5 arg counts (int each)
            size += (slot.getIArgs() != null ? slot.getIArgs().length : 0) * 8;  // iArgs (long)
            size += (slot.getTArgs() != null ? slot.getTArgs().length : 0) * 8;  // tArgs (double)
            size += (slot.getBArgs() != null ? slot.getBArgs().length : 0);       // bArgs (byte)
            size += (slot.getDArgs() != null ? slot.getDArgs().length : 0) * 4;  // dArgs (int toInt/C++ enum)
            String[] sArgs = slot.getSArgs();
            size += 4;
            if (sArgs != null) {
                for (String sArg : sArgs) {
                    byte[] sArgBytes = sArg != null ? sArg.getBytes(StandardCharsets.UTF_8) : new byte[0];
                    size += 4 + sArgBytes.length;
                }
            }
            size += 5 + 4; // 5 flag bytes + targetDeviceId int
            size += 8; // legacyOpType (int32) + legacyOpNum (int32)
            size += 1 + 4 + 4; // controlFlowType (byte) + loopBackTarget (int32) + loopRegionIndex (int32)
            long[][] staticOutputShapeInfos = slot.getStaticOutputShapeInfos();
            size += 4; // numStaticOutputShapes
            if (staticOutputShapeInfos != null) {
                for (long[] shapeInfo : staticOutputShapeInfos) {
                    size += 4 + (shapeInfo != null ? shapeInfo.length : 0) * 8;
                }
            }
        }
        // Release schedule
        for (int[] releases : releaseAtStep) {
            size += 4 + releases.length * 4; // count + indices
        }
        // Loop regions: count + 6 ints per region
        int numLoopRegions = (loopRegions != null) ? loopRegions.length : 0;
        size += 4 + numLoopRegions * 24; // count(int32) + 6 ints per region

        // Requested outputs — one valid native slot-index per requestedOutputs entry.
        // External passthrough outputs leave DSP before serialization; -1 is never
        // a valid native output mapping.
        size += requestedOutputs.size() * 4;

        // External input names (v4+): count + per-name (int32 len + UTF-8 bytes)
        byte[][] extNameBytes = new byte[externalInputKeys.length][];
        for (int i = 0; i < externalInputKeys.length; i++) {
            extNameBytes[i] = externalInputKeys[i] != null
                ? externalInputKeys[i].getBytes(StandardCharsets.UTF_8) : new byte[0];
            size += 4 + extNameBytes[i].length;
        }

        ByteBuffer buf = ByteBuffer.allocate(size);
        buf.order(ByteOrder.LITTLE_ENDIAN);

        // Header
        buf.putInt(DSP_MAGIC);
        buf.putInt(DSP_VERSION);
        buf.putInt(slots.length);
        buf.putInt(totalOutputSlots);
        buf.putInt(externalInputKeys.length);
        buf.putInt(requestedOutputs.size());

        // Per-slot
        for (DynamicShapeSlot slot : slots) {
            buf.putLong(slot.getOpNameHash());
            // Write opName string: int32 length + UTF-8 bytes
            byte[] opNameBytes = slot.getOpName() != null ? slot.getOpName().getBytes(StandardCharsets.UTF_8) : new byte[0];
            buf.putInt(opNameBytes.length);
            buf.put(opNameBytes);
            buf.putInt(slot.getInputSourceIndices().length);
            buf.putInt(slot.getOutputSlotIndices().length);

            for (int idx : slot.getInputSourceIndices()) buf.putInt(idx);
            for (byte type : slot.getInputSourceTypes()) buf.put(type);
            for (int idx : slot.getOutputSlotIndices()) buf.putInt(idx);
            boolean[] optionalOutputMask = slot.getOptionalOutputMask();
            for (int i = 0; i < slot.getOutputSlotIndices().length; i++) {
                buf.put(optionalOutputMask != null && i < optionalOutputMask.length && optionalOutputMask[i]
                        ? (byte) 1 : (byte) 0);
            }

            long[] iArgs = slot.getIArgs();
            double[] tArgs = slot.getTArgs();
            boolean[] bArgs = slot.getBArgs();
            DataType[] dArgs = slot.getDArgs();
            String[] sArgs = slot.getSArgs();

            // Write args interleaved: count then data for each arg type.
            buf.putInt(iArgs != null ? iArgs.length : 0);
            if (iArgs != null) for (long a : iArgs) buf.putLong(a);

            buf.putInt(tArgs != null ? tArgs.length : 0);
            if (tArgs != null) for (double a : tArgs) buf.putDouble(a);

            buf.putInt(bArgs != null ? bArgs.length : 0);
            if (bArgs != null) for (boolean a : bArgs) buf.put(a ? (byte) 1 : (byte) 0);

            buf.putInt(dArgs != null ? dArgs.length : 0);
            if (dArgs != null) for (DataType a : dArgs) buf.putInt(a.toInt());

            buf.putInt(sArgs != null ? sArgs.length : 0);
            if (sArgs != null) {
                for (String sArg : sArgs) {
                    byte[] sArgBytes = sArg != null ? sArg.getBytes(StandardCharsets.UTF_8) : new byte[0];
                    buf.putInt(sArgBytes.length);
                    buf.put(sArgBytes);
                }
            }

            buf.put((byte) 0);  // needsZeroedOutput — format placeholder, derived from OpTraitTable in C++
            buf.put((byte) 0);  // isDataDependent — format placeholder, derived from OpTraitTable in C++
            buf.put(slot.isOutputShapeDependsOnInputValues() ? (byte) 1 : (byte) 0);
            buf.put(slot.isNeedsIntLongSync() ? (byte) 1 : (byte) 0);
            buf.put(slot.isCustomOp() ? (byte) 1 : (byte) 0);
            buf.putInt(slot.getTargetDeviceId());
            buf.putInt(slot.getLegacyOpType());
            buf.putInt(slot.getLegacyOpNum());

            // V3: control flow metadata
            buf.put(slot.getControlFlowType());
            buf.putInt(slot.getLoopBackTarget());
            buf.putInt(slot.getLoopRegionIndex());

            // V6: full shape-info buffers for zero-input ops with declared static outputs.
            long[][] staticOutputShapeInfos = slot.getStaticOutputShapeInfos();
            buf.putInt(staticOutputShapeInfos != null ? staticOutputShapeInfos.length : 0);
            if (staticOutputShapeInfos != null) {
                for (long[] shapeInfo : staticOutputShapeInfos) {
                    buf.putInt(shapeInfo != null ? shapeInfo.length : 0);
                    if (shapeInfo != null) {
                        for (long value : shapeInfo) buf.putLong(value);
                    }
                }
            }
        }

        // Release schedule
        for (int[] releases : releaseAtStep) {
            buf.putInt(releases.length);
            for (int idx : releases) buf.putInt(idx);
        }

        // Loop regions
        buf.putInt(numLoopRegions);
        if (loopRegions != null) {
            for (LoopRegion lr : loopRegions) {
                buf.putInt(lr.mergeSlot);
                buf.putInt(lr.switchSlot);
                buf.putInt(lr.nextIterSlot);
                buf.putInt(lr.exitSlot);
                buf.putInt(lr.bodyStartSlot);
                buf.putInt(lr.bodyEndSlot);
            }
        }

        // Requested output slot indices — MUST match the order of requestedOutputs iteration,
        // because Java executeNative() maps results using new ArrayList<>(getRequestedOutputs()).
        for (String outputName : requestedOutputs) {
            Integer slotIdx = outputNameToSlotIndex.get(outputName);
            if (slotIdx == null || slotIdx < 0 || slotIdx >= totalOutputSlots) {
                throw new IllegalStateException(
                        "Cannot serialize unresolved requested output '" + outputName +
                        "': native DSP plans require a valid producer/output slot. " +
                        "External passthrough outputs must be handled before native serialization.");
            }
            buf.putInt(slotIdx);
        }

        // External input names (v4+)
        for (byte[] nameBytes : extNameBytes) {
            buf.putInt(nameBytes.length);
            buf.put(nameBytes);
        }

        buf.flip();
        byte[] result = new byte[buf.remaining()];
        buf.get(result);
        return result;
    }

    // ─── Structure Hash for Disk Cache ────────────────────────────────────────

    /**
     * Compute the FNV-1a 64-bit hash of serialized plan bytes.
     * This hash serves as the disk cache key — it uniquely identifies the
     * graph structure (ops, wiring, args, control flow, outputs).
     *
     * <p>Matches the FNV-1a implementation in {@code DspHashUtils.h} (C++ side)
     * and {@code TritonGraphBackend_cache.cpp::computeDiskCacheHash()}.</p>
     *
     * @param serializedPlanBytes output of {@link #serialize()}
     * @return FNV-1a 64-bit hash, or 0 if input is null/empty
     */
    public static long computeStructureHash(byte[] serializedPlanBytes) {
        if (serializedPlanBytes == null || serializedPlanBytes.length == 0) return 0L;
        long hash = 0xcbf29ce484222325L;  // FNV-1a offset basis
        for (byte b : serializedPlanBytes) {
            hash ^= (b & 0xFFL);
            hash *= 0x100000001b3L;       // FNV-1a prime
        }
        return hash;
    }

    /**
     * Compute the structure hash of this plan by serializing it first.
     *
     * @return FNV-1a 64-bit hash of the serialized plan bytes
     */
    public long computeStructureHash() {
        return computeStructureHash(serialize());
    }

    /**
     * Deserialize a plan from binary bytes (for testing/validation).
     * This is the inverse of {@link #serialize()}.
     *
     * @param data serialized plan bytes
     * @return true if the data has a valid DSP1 header
     */
    public static boolean isValidSerializedPlan(byte[] data) {
        if (data == null || data.length < 24) return false;
        ByteBuffer buf = ByteBuffer.wrap(data).order(ByteOrder.LITTLE_ENDIAN);
        int magic = buf.getInt();
        int version = buf.getInt();
        return magic == DSP_MAGIC && (version >= 1 && version <= DSP_VERSION);
    }

    /**
     * Get a detailed multi-line summary of this plan including per-slot info,
     * segment boundaries, op histogram, device placement, and memory timeline.
     */
    public String getDetailedSummary() {
        return PlanIntrospection.formatPlan(this);
    }

    /**
     * Export this plan as a DOT format string for Graphviz visualization.
     */
    public String toDot() {
        return PlanIntrospection.toDot(this);
    }

    /**
     * Compute segment boundaries from slot data.
     */
    public List<PlanIntrospection.SegmentInfo> getSegments() {
        return PlanIntrospection.getSegments(this);
    }

    /**
     * Find groups of slots that share the same predecessor set and could execute concurrently.
     */
    public List<List<Integer>> getParallelGroups() {
        return PlanIntrospection.getParallelGroups(this);
    }

    /**
     * Get segments with full replay state (requires native plan handle).
     */
    public List<PlanIntrospection.SegmentInfo> getSegmentsWithReplayState(Pointer nativePlanHandle) {
        if (nativePlanHandle == null) return PlanIntrospection.getSegments(this);
        return PlanIntrospection.getSegmentsWithReplayState(this, nativePlanHandle);
    }

    /**
     * Get compact replay summary string for logging.
     */
    public String getReplaySummary(Pointer nativePlanHandle) {
        if (nativePlanHandle == null) return "No native plan handle";
        return PlanIntrospection.formatReplaySummary(nativePlanHandle);
    }

    /**
     * Returns the pre-compiled slot descriptors in execution order.
     */
    public DynamicShapeSlot[] getSlots() {
        return slots;
    }

    /**
     * Returns the mapping from requested output variable name to its flat output slot index.
     */
    public Map<String, Integer> getOutputNameToSlotIndex() {
        return outputNameToSlotIndex;
    }

    /**
     * Returns the ordered array of external input variable names
     * (constants, variables, placeholders).
     */
    public String[] getExternalInputKeys() {
        return externalInputKeys;
    }

    /**
     * Returns the total number of flat output slots.
     */
    public int getTotalOutputSlots() {
        return totalOutputSlots;
    }

    /**
     * Returns the set of output variable names this plan was compiled for.
     */
    public Set<String> getRequestedOutputs() {
        return requestedOutputs;
    }

    /**
     * Returns the release schedule.
     */
    public int[][] getReleaseAtStep() {
        return releaseAtStep;
    }

    /**
     * Returns whether this plan contains control flow ops.
     */
    public boolean hasControlFlowOps() {
        return hasControlFlowOps;
    }

    @Override
    public void close() {
        // Clear shape caches first to release DataBuffer references
        clearAllShapeCaches();

        if (opContextPool != null) {
            for (OpContext ctx : opContextPool) {
                if (ctx != null) {
                    try {
                        ctx.close();
                    } catch (Exception e) {
                        // ignore cleanup errors
                    }
                }
            }
        }
    }
}
