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

import lombok.extern.slf4j.Slf4j;
import org.bytedeco.javacpp.BytePointer;
import org.bytedeco.javacpp.Pointer;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.internal.SessionMemMgr;
import org.nd4j.common.util.ArrayUtil;
import org.nd4j.linalg.api.buffer.DataBuffer;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.buffer.HybridDataBuffer;
import org.nd4j.linalg.api.concurrency.AffinityManager;
import org.nd4j.linalg.api.device.DeviceDescriptor;
import org.nd4j.linalg.api.device.DeviceType;
import org.nd4j.linalg.api.memory.MemoryWorkspace;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.executioner.CpuBackendLoader;
import org.nd4j.linalg.api.shape.Shape;
import org.nd4j.linalg.api.shape.options.ArrayOptionsHelper;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.nativeblas.MultiBackendNativeOpsHolder;
import org.nd4j.nativeblas.NativeBufferOwner;
import org.nd4j.nativeblas.NativeOps;
import org.nd4j.nativeblas.OpaqueContext;
import org.nd4j.nativeblas.OpaqueDataBuffer;
import org.nd4j.nativeblas.OpaqueNDArray;

import java.io.Closeable;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collection;
import java.util.Collections;
import java.util.HashMap;
import java.util.HashSet;
import java.util.LinkedHashMap;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.ThreadFactory;
import java.util.concurrent.atomic.AtomicInteger;

/**
 * Partitioned DSP runner for plans whose slots span GPU device(s) and
 * {@link DynamicShapePlan#CPU_SPILLOVER_DEVICE_ID}.
 *
 * <p>Contiguous GPU slot ranges execute as normal native GPU {@link DynamicShapePlan}s via child
 * {@link DynamicShapePlanExecutor}s (preserving full CUDA graph / Vulkan replay on GPU segments).
 * Contiguous CPU spillover slot ranges compile and execute natively through the secondary CPU
 * {@link NativeOps} ({@code libnd4jcpu}), bridging host pointers cleanly across the GPU&lt;-&gt;CPU
 * boundary and returning host-only CPU-owned arrays for downstream CPU data locality.</p>
 */
@Slf4j
final class CpuSpilloverSubPlanRunner implements Closeable {

    private static final String BOUNDARY_PREFIX = "__dsp_cpu_spill_slot_";
    private static final AtomicInteger PREFETCH_THREAD_SEQ = new AtomicInteger(1);

    private static final class Stage {
        final boolean cpu;
        final DynamicShapePlan subPlan;
        final List<String> orderedOutputs;
        DynamicShapePlanExecutor gpuExecutor;
        DynamicShapePlanExecutor streamedGpuExecutor;
        Pointer cpuPlanHandle;

        Stage(boolean cpu, DynamicShapePlan subPlan, List<String> orderedOutputs) {
            this.cpu = cpu;
            this.subPlan = subPlan;
            this.orderedOutputs = orderedOutputs;
        }
    }

    private static final class PrefetchedWeights {
        final int targetStageIdx;
        final CompletableFuture<Map<String, INDArray>> future;
        final long weightBytes;

        PrefetchedWeights(int targetStageIdx, CompletableFuture<Map<String, INDArray>> future, long weightBytes) {
            this.targetStageIdx = targetStageIdx;
            this.future = future;
            this.weightBytes = weightBytes;
        }
    }

    private final SameDiff sd;
    private final SessionMemMgr mmgr;
    private final DynamicShapePlan parentPlan;
    private final List<Stage> stages;
    private final NativeOps cpuNativeOps;
    private final NativeBufferOwner cpuOwner;
    private final Map<String, Integer> boundaryLastConsumerStage;
    private final ExecutorService prefetchExecutor;
    private long cpuStageExecutionCount = 0L;
    private long gpuStageExecutionCount = 0L;
    private long streamedGpuStageExecutionCount = 0L;
    private long asyncPrefetchHitCount = 0L;
    private long totalStreamedWeightBytes = 0L;
    private boolean closed = false;

    CpuSpilloverSubPlanRunner(SameDiff sd, SessionMemMgr mmgr, DynamicShapePlan parentPlan) {
        this.sd = sd;
        this.mmgr = mmgr;
        this.parentPlan = parentPlan;
        this.cpuNativeOps = CpuBackendLoader.loadCpuNativeOps();
        if (this.cpuNativeOps == null) {
            throw new IllegalStateException(
                    "DSP plan contains CPU spillover slots, but secondary CPU NativeOps is not available");
        }
        MultiBackendNativeOpsHolder.getInstance().registerPreloadedBackend(DeviceType.CPU, this.cpuNativeOps);
        this.cpuOwner = MultiBackendNativeOpsHolder.getInstance().getOwnerForNativeOps(this.cpuNativeOps);
        this.boundaryLastConsumerStage = new HashMap<>();
        this.stages = partitionPlan(parentPlan);
        this.prefetchExecutor = Executors.newSingleThreadExecutor(new ThreadFactory() {
            @Override
            public Thread newThread(Runnable r) {
                Thread t = new Thread(r, "dsp-weight-prefetch-" + PREFETCH_THREAD_SEQ.getAndIncrement());
                t.setDaemon(true);
                return t;
            }
        });
    }

    long getCpuStageExecutionCount() {
        return cpuStageExecutionCount;
    }

    long getGpuStageExecutionCount() {
        return gpuStageExecutionCount;
    }

    long getStreamedGpuStageExecutionCount() {
        return streamedGpuStageExecutionCount;
    }

    long getAsyncPrefetchHitCount() {
        return asyncPrefetchHitCount;
    }

    long getTotalStreamedWeightBytes() {
        return totalStreamedWeightBytes;
    }

    int getStageCount() {
        return stages.size();
    }

    private List<Stage> partitionPlan(DynamicShapePlan plan) {
        DynamicShapeSlot[] parentSlots = plan.getSlots();
        int n = parentSlots.length;
        int[] slotToStage = new int[n];
        List<int[]> stageRanges = new ArrayList<>();
        List<Boolean> stageIsCpu = new ArrayList<>();

        int start = 0;
        while (start < n) {
            boolean cpu = parentSlots[start].getTargetDeviceId() == DynamicShapePlan.CPU_SPILLOVER_DEVICE_ID;
            int end = start + 1;
            while (end < n && (parentSlots[end].getTargetDeviceId() == DynamicShapePlan.CPU_SPILLOVER_DEVICE_ID) == cpu) {
                end++;
            }
            int stageIdx = stageRanges.size();
            for (int s = start; s < end; s++) {
                slotToStage[s] = stageIdx;
            }
            stageRanges.add(new int[]{start, end});
            stageIsCpu.add(cpu);
            start = end;
        }

        // Map each parent flat output slot index -> producing stage index
        int totalParentOutSlots = plan.getTotalOutputSlots();
        int[] outSlotProducerStage = new int[totalParentOutSlots];
        Arrays.fill(outSlotProducerStage, -1);
        for (int s = 0; s < n; s++) {
            int[] outIndices = parentSlots[s].getOutputSlotIndices();
            if (outIndices != null) {
                for (int outIdx : outIndices) {
                    if (outIdx >= 0 && outIdx < totalParentOutSlots) {
                        outSlotProducerStage[outIdx] = slotToStage[s];
                    }
                }
            }
        }

        // Determine which parent output slots cross a stage boundary
        Set<Integer> crossStageOutSlots = new HashSet<>();
        for (int s = 0; s < n; s++) {
            int myStage = slotToStage[s];
            int[] inIdx = parentSlots[s].getInputSourceIndices();
            byte[] inTypes = parentSlots[s].getInputSourceTypes();
            if (inIdx == null || inTypes == null) continue;
            for (int i = 0; i < inIdx.length && i < inTypes.length; i++) {
                if (inIdx[i] >= 0 && inTypes[i] == DynamicShapeSlot.SOURCE_OP_OUTPUT) {
                    int prodStage = outSlotProducerStage[inIdx[i]];
                    if (prodStage >= 0 && prodStage != myStage) {
                        crossStageOutSlots.add(inIdx[i]);
                        String key = BOUNDARY_PREFIX + inIdx[i];
                        boundaryLastConsumerStage.merge(key, myStage, Math::max);
                    }
                }
            }
        }

        // Reverse map: parent output slot index -> requested parent output names
        Map<Integer, List<String>> outSlotToRequestedNames = new HashMap<>();
        Map<String, Integer> parentOutMap = plan.getOutputNameToSlotIndex();
        for (String reqName : plan.getRequestedOutputs()) {
            Integer slotIdx = parentOutMap.get(reqName);
            if (slotIdx != null) {
                outSlotToRequestedNames.computeIfAbsent(slotIdx, k -> new ArrayList<>()).add(reqName);
            }
        }

        String[] parentExtKeys = plan.getExternalInputKeys();
        byte[] parentExtTypes = plan.getExternalInputSourceTypes();
        long[] parentExtBytes = plan.getExternalInputBytes();
        int[] parentExtDevices = plan.getExternalInputDevices();
        Map<String, SameDiff> parentExtOwners = plan.getExternalInputOwners();

        List<Stage> builtStages = new ArrayList<>(stageRanges.size());
        for (int stageIdx = 0; stageIdx < stageRanges.size(); stageIdx++) {
            int sStart = stageRanges.get(stageIdx)[0];
            int sEnd = stageRanges.get(stageIdx)[1];
            boolean cpu = stageIsCpu.get(stageIdx);
            int stageLen = sEnd - sStart;

            List<String> stageExtKeys = new ArrayList<>();
            List<Byte> stageExtTypes = new ArrayList<>();
            List<Long> stageExtBytesList = new ArrayList<>();
            List<Integer> stageExtDevsList = new ArrayList<>();
            Map<String, Integer> stageExtKeyToIdx = new HashMap<>();
            Map<String, SameDiff> stageExtOwners = new HashMap<>();

            Map<Integer, Integer> parentOutToLocalOut = new HashMap<>();
            int nextLocalOutSlot = 0;

            DynamicShapeSlot[] stageSlots = new DynamicShapeSlot[stageLen];
            int[] explicitGpuDevices = new int[stageLen];

            for (int localStep = 0; localStep < stageLen; localStep++) {
                DynamicShapeSlot orig = parentSlots[sStart + localStep];
                int[] origInIdx = orig.getInputSourceIndices();
                byte[] origInTypes = orig.getInputSourceTypes();
                String[] origInNames = orig.getInputVarNames();

                int inCount = origInIdx != null ? origInIdx.length : 0;
                int[] newInIdx = new int[inCount];
                byte[] newInTypes = new byte[inCount];
                String[] newInNames = origInNames != null ? origInNames.clone() : new String[inCount];

                for (int i = 0; i < inCount; i++) {
                    int idx = origInIdx[i];
                    byte type = origInTypes[i];
                    if (idx < 0) {
                        int parentExtIdx = -(idx + 1);
                        String extKey = parentExtKeys[parentExtIdx];
                        Integer localExt = stageExtKeyToIdx.get(extKey);
                        if (localExt == null) {
                            localExt = stageExtKeys.size();
                            stageExtKeyToIdx.put(extKey, localExt);
                            stageExtKeys.add(extKey);
                            stageExtTypes.add(parentExtTypes != null && parentExtIdx < parentExtTypes.length
                                    ? parentExtTypes[parentExtIdx] : type);
                            stageExtBytesList.add(parentExtBytes != null && parentExtIdx < parentExtBytes.length
                                    ? parentExtBytes[parentExtIdx] : 0L);
                            stageExtDevsList.add(parentExtDevices != null && parentExtIdx < parentExtDevices.length
                                    ? parentExtDevices[parentExtIdx] : -1);
                            if (parentExtOwners != null && parentExtOwners.containsKey(extKey)) {
                                stageExtOwners.put(extKey, parentExtOwners.get(extKey));
                            }
                        }
                        newInIdx[i] = -(localExt + 1);
                        newInTypes[i] = stageExtTypes.get(localExt);
                    } else {
                        Integer localOut = parentOutToLocalOut.get(idx);
                        if (localOut != null) {
                            newInIdx[i] = localOut;
                            newInTypes[i] = DynamicShapeSlot.SOURCE_OP_OUTPUT;
                        } else {
                            String boundaryKey = BOUNDARY_PREFIX + idx;
                            Integer localExt = stageExtKeyToIdx.get(boundaryKey);
                            if (localExt == null) {
                                localExt = stageExtKeys.size();
                                stageExtKeyToIdx.put(boundaryKey, localExt);
                                stageExtKeys.add(boundaryKey);
                                stageExtTypes.add(DynamicShapeSlot.SOURCE_PLACEHOLDER);
                                stageExtBytesList.add(0L);
                                stageExtDevsList.add(-1);
                            }
                            newInIdx[i] = -(localExt + 1);
                            newInTypes[i] = DynamicShapeSlot.SOURCE_PLACEHOLDER;
                            if (i < newInNames.length) {
                                newInNames[i] = boundaryKey;
                            }
                        }
                    }
                }

                int[] origOutIdx = orig.getOutputSlotIndices();
                int outCount = origOutIdx != null ? origOutIdx.length : 0;
                int[] newOutIdx = new int[outCount];
                for (int o = 0; o < outCount; o++) {
                    int localOut = nextLocalOutSlot++;
                    parentOutToLocalOut.put(origOutIdx[o], localOut);
                    newOutIdx[o] = localOut;
                }

                int stageTargetDev = cpu ? 0 : orig.getTargetDeviceId();
                explicitGpuDevices[localStep] = stageTargetDev;

                stageSlots[localStep] = DynamicShapeSlot.builder()
                        .opName(orig.getOpName())
                        .op(orig.getOp())
                        .customOp(orig.isCustomOp())
                        .inputSourceIndices(newInIdx)
                        .inputSourceTypes(newInTypes)
                        .inputVarNames(newInNames)
                        .outputSlotIndices(newOutIdx)
                        .outputVarNames(orig.getOutputVarNames() != null ? orig.getOutputVarNames().clone() : null)
                        .optionalOutputMask(orig.getOptionalOutputMask() != null ? orig.getOptionalOutputMask().clone() : new boolean[0])
                        .iArgs(orig.getIArgs() != null ? orig.getIArgs().clone() : null)
                        .sourceIArgs(orig.getSourceIArgs() != null ? orig.getSourceIArgs().clone() : null)
                        .tArgs(orig.getTArgs() != null ? orig.getTArgs().clone() : null)
                        .bArgs(orig.getBArgs() != null ? orig.getBArgs().clone() : null)
                        .dArgs(orig.getDArgs() != null ? orig.getDArgs().clone() : null)
                        .sArgs(orig.getSArgs() != null ? orig.getSArgs().clone() : null)
                        .staticOutputShapeInfos(orig.getStaticOutputShapeInfos())
                        .needsIntLongSync(orig.isNeedsIntLongSync())
                        .requiresDynamicShapeInference(orig.isRequiresDynamicShapeInference())
                        .allIntLongInputsExternal(orig.isAllIntLongInputsExternal())
                        .outputShapeDependsOnInputValues(orig.isOutputShapeDependsOnInputValues())
                        .legacyOpType(orig.getLegacyOpType())
                        .legacyOpNum(orig.getLegacyOpNum())
                        .controlFlowType(orig.getControlFlowType())
                        .loopBackTarget(orig.getLoopBackTarget() >= 0 ? orig.getLoopBackTarget() - sStart : -1)
                        .loopRegionIndex(orig.getLoopRegionIndex())
                        .stepIndex(localStep)
                        .opNameHash(orig.getOpNameHash())
                        .targetDeviceId(stageTargetDev)
                        .inputArraysBuffer(new INDArray[inCount])
                        .build();
            }

            // Determine requested outputs of this stage (both boundary outputs and parent requested outputs)
            LinkedHashSet<String> stageRequested = new LinkedHashSet<>();
            Map<String, Integer> stageOutNameToLocal = new LinkedHashMap<>();
            Set<Integer> pinnedLocalOutputs = new HashSet<>();

            for (int localStep = 0; localStep < stageLen; localStep++) {
                int[] origOutIdx = parentSlots[sStart + localStep].getOutputSlotIndices();
                if (origOutIdx == null) continue;
                for (int parentOut : origOutIdx) {
                    Integer localOut = parentOutToLocalOut.get(parentOut);
                    if (localOut == null) continue;
                    if (crossStageOutSlots.contains(parentOut)) {
                        String bKey = BOUNDARY_PREFIX + parentOut;
                        stageRequested.add(bKey);
                        stageOutNameToLocal.put(bKey, localOut);
                        pinnedLocalOutputs.add(localOut);
                    }
                    List<String> reqNames = outSlotToRequestedNames.get(parentOut);
                    if (reqNames != null) {
                        for (String reqName : reqNames) {
                            stageRequested.add(reqName);
                            stageOutNameToLocal.put(reqName, localOut);
                            pinnedLocalOutputs.add(localOut);
                        }
                    }
                }
            }

            // Build stage-local liveness releaseAtStep (keep requested/boundary outputs alive)
            int[] lastUseStep = new int[nextLocalOutSlot];
            Arrays.fill(lastUseStep, -1);
            for (int localStep = 0; localStep < stageLen; localStep++) {
                int[] inIdx = stageSlots[localStep].getInputSourceIndices();
                byte[] inTypes = stageSlots[localStep].getInputSourceTypes();
                if (inIdx == null || inTypes == null) continue;
                for (int i = 0; i < inIdx.length && i < inTypes.length; i++) {
                    if (inIdx[i] >= 0 && inTypes[i] == DynamicShapeSlot.SOURCE_OP_OUTPUT) {
                        lastUseStep[inIdx[i]] = localStep;
                    }
                }
            }
            int[][] releaseAtStep = new int[stageLen][];
            for (int localStep = 0; localStep < stageLen; localStep++) {
                List<Integer> rel = new ArrayList<>();
                for (int outIdx = 0; outIdx < nextLocalOutSlot; outIdx++) {
                    if (!pinnedLocalOutputs.contains(outIdx) && lastUseStep[outIdx] == localStep) {
                        rel.add(outIdx);
                    }
                }
                releaseAtStep[localStep] = new int[rel.size()];
                for (int k = 0; k < rel.size(); k++) {
                    releaseAtStep[localStep][k] = rel.get(k);
                }
            }

            // Remap any loop regions fully contained inside this stage
            DynamicShapePlan.LoopRegion[] stageLoops = null;
            if (plan.getLoopRegions() != null && plan.getLoopRegions().length > 0) {
                List<DynamicShapePlan.LoopRegion> localLoops = new ArrayList<>();
                for (DynamicShapePlan.LoopRegion lr : plan.getLoopRegions()) {
                    if (lr.mergeSlot >= sStart && lr.mergeSlot < sEnd
                            && lr.exitSlot >= sStart && lr.exitSlot < sEnd) {
                        localLoops.add(new DynamicShapePlan.LoopRegion(
                                lr.mergeSlot - sStart,
                                lr.switchSlot >= 0 ? lr.switchSlot - sStart : -1,
                                lr.nextIterSlot >= 0 ? lr.nextIterSlot - sStart : -1,
                                lr.exitSlot - sStart,
                                lr.bodyStartSlot - sStart,
                                lr.bodyEndSlot - sStart));
                    }
                }
                if (!localLoops.isEmpty()) {
                    stageLoops = localLoops.toArray(new DynamicShapePlan.LoopRegion[0]);
                }
            }

            byte[] extTypesArr = new byte[stageExtTypes.size()];
            long[] extBytesArr = new long[stageExtBytesList.size()];
            int[] extDevsArr = new int[stageExtDevsList.size()];
            for (int i = 0; i < stageExtTypes.size(); i++) {
                extTypesArr[i] = stageExtTypes.get(i);
                extBytesArr[i] = stageExtBytesList.get(i);
                extDevsArr[i] = stageExtDevsList.get(i);
            }

            DynamicShapePlan subPlan = new DynamicShapePlan(
                    stageSlots,
                    nextLocalOutSlot,
                    releaseAtStep,
                    null,
                    stageExtKeys.toArray(new String[0]),
                    extTypesArr,
                    extBytesArr,
                    stageRequested,
                    stageOutNameToLocal,
                    stageLoops != null,
                    stageLoops,
                    null, null, null, null, null
            );
            if (!stageExtOwners.isEmpty()) {
                subPlan.setExternalInputOwners(stageExtOwners);
            }
            subPlan.setExternalInputDevices(extDevsArr);
            // Lock placement on the sub-plan so child GPU executors preserve the parent's GPU split
            subPlan.applyExplicitPlacement(explicitGpuDevices);

            builtStages.add(new Stage(cpu, subPlan, new ArrayList<>(stageRequested)));
        }

        log.info("CpuSpilloverSubPlanRunner: partitioned {} slots into {} stages ({})",
                n, builtStages.size(), describeStages(builtStages));
        return builtStages;
    }

    private String describeStages(List<Stage> stageList) {
        StringBuilder sb = new StringBuilder();
        for (int i = 0; i < stageList.size(); i++) {
            if (i > 0) sb.append(" -> ");
            Stage st = stageList.get(i);
            sb.append(st.cpu ? "CPU" : "GPU").append("(").append(st.subPlan.getSlots().length).append(" slots)");
        }
        return sb.toString();
    }

    Map<String, INDArray> execute(Map<String, INDArray> placeholderArrays) {
        if (closed) {
            throw new IllegalStateException("Cannot execute a closed CpuSpilloverSubPlanRunner");
        }

        Map<String, INDArray> workingPlaceholders = new HashMap<>();
        if (placeholderArrays != null) {
            workingPlaceholders.putAll(placeholderArrays);
        }
        Map<String, INDArray> finalResults = new LinkedHashMap<>();
        Set<String> parentRequested = parentPlan.getRequestedOutputs();
        SpilloverExecutionCostModel costModel = SpilloverExecutionCostModel.current();
        int activeGpuDevice = resolveActiveGpuDevice();
        PrefetchedWeights inFlightPrefetch = null;

        try {
            for (int stageIdx = 0; stageIdx < stages.size(); stageIdx++) {
                Stage stage = stages.get(stageIdx);

                // Look ahead to stageIdx + 1: if the current stage runs on GPU (or is streamed to GPU)
                // and the next stage is a CPU-weight stage whose cost model chooses STREAM_TO_GPU,
                // launch async H2D weight prefetch overlapped with the current stage's GPU compute.
                PrefetchedWeights nextPrefetch = null;
                if (costModel.isAsyncPrefetchEnabled() && stageIdx + 1 < stages.size()) {
                    Stage nextStage = stages.get(stageIdx + 1);
                    if (nextStage.cpu) {
                        nextPrefetch = maybeLaunchAsyncPrefetch(
                                stageIdx + 1, stage, nextStage, workingPlaceholders, costModel, activeGpuDevice);
                    }
                }

                Map<String, INDArray> stageOut;
                try {
                    if (!stage.cpu) {
                        stageOut = executeGpuStage(stage, workingPlaceholders);
                    } else {
                        PrefetchedWeights readyForThisStage =
                                (inFlightPrefetch != null && inFlightPrefetch.targetStageIdx == stageIdx)
                                        ? inFlightPrefetch : null;
                        inFlightPrefetch = null;
                        stageOut = executeCpuOrStreamedStage(
                                stage, workingPlaceholders, costModel, activeGpuDevice, readyForThisStage);
                    }
                } catch (RuntimeException | Error ex) {
                    closePrefetchSilently(nextPrefetch);
                    throw ex;
                }

                // Carry forward the prefetch launched for stageIdx + 1
                if (inFlightPrefetch != null) {
                    closePrefetchSilently(inFlightPrefetch);
                }
                inFlightPrefetch = nextPrefetch;

                for (Map.Entry<String, INDArray> entry : stageOut.entrySet()) {
                    String name = entry.getKey();
                    INDArray arr = entry.getValue();
                    if (parentRequested.contains(name)) {
                        finalResults.put(name, arr);
                    }
                    if (name.startsWith(BOUNDARY_PREFIX)) {
                        workingPlaceholders.put(name, arr);
                    }
                }

                // Release temporary boundary tensors whose last consumer stage just completed
                // (never closing caller-owned placeholders or parent-requested final outputs).
                // Use reference identity (==) — never Map.containsValue(), which invokes INDArray.equals()
                // and would launch a GPU comparison op that migrates CPU-resident results back to GPU!
                for (Map.Entry<String, Integer> bEntry : boundaryLastConsumerStage.entrySet()) {
                    if (bEntry.getValue() == stageIdx) {
                        String bKey = bEntry.getKey();
                        INDArray staleBoundary = workingPlaceholders.remove(bKey);
                        if (staleBoundary != null && !containsIdentity(finalResults.values(), staleBoundary)
                                && !staleBoundary.wasClosed()) {
                            staleBoundary.close();
                        }
                    }
                }
            }
            return finalResults;
        } finally {
            closePrefetchSilently(inFlightPrefetch);
            // Ensure no unconsumed boundary intermediates leak on exception
            for (Map.Entry<String, INDArray> entry : workingPlaceholders.entrySet()) {
                if (entry.getKey().startsWith(BOUNDARY_PREFIX)) {
                    INDArray leftover = entry.getValue();
                    if (leftover != null && !containsIdentity(finalResults.values(), leftover)
                            && !leftover.wasClosed()) {
                        leftover.close();
                    }
                }
            }
        }
    }

    private Map<String, INDArray> executeCpuOrStreamedStage(Stage stage,
                                                            Map<String, INDArray> workingPlaceholders,
                                                            SpilloverExecutionCostModel costModel,
                                                            int activeGpuDevice,
                                                            PrefetchedWeights prefetched) {
        Map<String, INDArray> resolved = resolveAllStageInputs(stage, workingPlaceholders);
        double overlapSec = prefetched != null ? Double.POSITIVE_INFINITY : 0.0;
        SpilloverExecutionCostModel.Evaluation eval = costModel.evaluate(stage.subPlan, resolved, overlapSec);

        if (eval.getDecision() == SpilloverExecutionCostModel.Decision.STREAM_TO_GPU) {
            if (log.isDebugEnabled()) {
                log.debug("DSP spillover stage -> STREAM_TO_GPU ({}, prefetched={})",
                        eval.getReason(), prefetched != null);
            }
            return executeStreamedGpuStage(stage, workingPlaceholders, resolved, activeGpuDevice, prefetched);
        }

        // Decision is COMPUTE_ON_CPU — discard any speculative prefetch cleanly so zero GPU VRAM leaks
        closePrefetchSilently(prefetched);
        if (log.isDebugEnabled()) {
            log.debug("DSP spillover stage -> COMPUTE_ON_CPU ({})", eval.getReason());
        }
        return executeCpuStage(stage, workingPlaceholders);
    }

    private PrefetchedWeights maybeLaunchAsyncPrefetch(int nextStageIdx,
                                                       Stage currentStage,
                                                       Stage nextStage,
                                                       Map<String, INDArray> workingPlaceholders,
                                                       SpilloverExecutionCostModel costModel,
                                                       int activeGpuDevice) {
        if (!SpilloverExecutionCostModel.isAcceleratorPrimaryBackend()) {
            return null;
        }
        Map<String, INDArray> curResolved = resolveAvailableStageInputs(currentStage, workingPlaceholders);
        Map<String, long[]> shapeHints = costModel.estimateOutputShapes(currentStage.subPlan, curResolved);
        double overlapSec = currentStage.cpu ? 0.0 : costModel.estimateGpuStageDurationSec(currentStage.subPlan, curResolved);

        Map<String, INDArray> nextResolved = resolveAvailableStageInputs(nextStage, workingPlaceholders);
        SpilloverExecutionCostModel.Evaluation eval =
                costModel.evaluate(nextStage.subPlan, nextResolved, shapeHints, overlapSec);
        if (eval.getDecision() != SpilloverExecutionCostModel.Decision.STREAM_TO_GPU) {
            return null;
        }

        Map<String, INDArray> cpuWeightsToPrefetch = collectCpuResidentInputs(nextResolved);
        if (cpuWeightsToPrefetch.isEmpty()) {
            return null;
        }

        long bytes = eval.getWeightBytes();
        CompletableFuture<Map<String, INDArray>> future = CompletableFuture.supplyAsync(
                () -> stageWeightsToGpu(cpuWeightsToPrefetch, activeGpuDevice),
                prefetchExecutor);
        return new PrefetchedWeights(nextStageIdx, future, bytes);
    }

    private Map<String, INDArray> executeStreamedGpuStage(Stage stage,
                                                          Map<String, INDArray> workingPlaceholders,
                                                          Map<String, INDArray> resolved,
                                                          int activeGpuDevice,
                                                          PrefetchedWeights prefetched) {
        Map<String, INDArray> stagedWeights = new LinkedHashMap<>();
        try {
            if (prefetched != null) {
                Map<String, INDArray> prefetchedMap = prefetched.future.join();
                if (prefetchedMap != null && !prefetchedMap.isEmpty()) {
                    stagedWeights.putAll(prefetchedMap);
                    asyncPrefetchHitCount++;
                }
            }

            // Stage any remaining CPU-resident external inputs not already prefetched (e.g. stage 0 or
            // CPU-owned boundary tensors from an earlier COMPUTE_ON_CPU stage).
            Map<String, INDArray> missingCpuInputs = new LinkedHashMap<>();
            for (Map.Entry<String, INDArray> entry : resolved.entrySet()) {
                if (!stagedWeights.containsKey(entry.getKey())
                        && SpilloverExecutionCostModel.isCpuResident(entry.getValue())) {
                    missingCpuInputs.put(entry.getKey(), entry.getValue());
                }
            }
            if (!missingCpuInputs.isEmpty()) {
                stagedWeights.putAll(stageWeightsToGpu(missingCpuInputs, activeGpuDevice));
            }

            long streamedBytes = 0L;
            for (INDArray staged : stagedWeights.values()) {
                if (staged != null && !staged.isEmpty()) {
                    streamedBytes += staged.length() * (long) staged.dataType().width();
                }
            }

            Map<String, INDArray> stagePlaceholders = new HashMap<>(workingPlaceholders);
            stagePlaceholders.putAll(stagedWeights);

            if (stage.streamedGpuExecutor == null) {
                stage.streamedGpuExecutor = new DynamicShapePlanExecutor(sd, mmgr);
            }
            Map<String, INDArray> out = stage.streamedGpuExecutor.execute(stage.subPlan, stagePlaceholders);
            streamedGpuStageExecutionCount++;
            totalStreamedWeightBytes += streamedBytes;
            return out;
        } finally {
            // Immediately release every temporary GPU staging copy so VRAM returns to budget
            // while original CPU-resident weights remain untouched and CPU-owned.
            for (INDArray staged : stagedWeights.values()) {
                if (staged != null && !staged.wasClosed()) {
                    try {
                        staged.close();
                    } catch (Throwable t) {
                        log.warn("Error closing temporary streamed GPU weight: {}", t.getMessage());
                    }
                }
            }
        }
    }

    private Map<String, INDArray> resolveAllStageInputs(Stage stage, Map<String, INDArray> placeholders) {
        String[] extKeys = stage.subPlan.getExternalInputKeys();
        byte[] extTypes = stage.subPlan.getExternalInputSourceTypes();
        Map<String, INDArray> resolved = new LinkedHashMap<>(extKeys.length);
        for (int i = 0; i < extKeys.length; i++) {
            INDArray arr = resolveStageInput(stage.subPlan, extKeys[i], extTypes[i], placeholders);
            if (arr != null) {
                resolved.put(extKeys[i], arr);
            }
        }
        return resolved;
    }

    private Map<String, INDArray> resolveAvailableStageInputs(Stage stage, Map<String, INDArray> placeholders) {
        return resolveAllStageInputs(stage, placeholders);
    }

    private static Map<String, INDArray> collectCpuResidentInputs(Map<String, INDArray> resolved) {
        Map<String, INDArray> cpuInputs = new LinkedHashMap<>();
        for (Map.Entry<String, INDArray> entry : resolved.entrySet()) {
            if (!entry.getKey().startsWith(BOUNDARY_PREFIX)
                    && SpilloverExecutionCostModel.isCpuResident(entry.getValue())) {
                cpuInputs.put(entry.getKey(), entry.getValue());
            }
        }
        return cpuInputs;
    }

    private static Map<String, INDArray> stageWeightsToGpu(Map<String, INDArray> cpuWeights, int targetDeviceId) {
        if (cpuWeights.isEmpty()) {
            return Collections.emptyMap();
        }
        if (targetDeviceId >= 0) {
            Nd4j.getAffinityManager().setDeviceForCurrentThread(targetDeviceId);
        }
        Map<String, INDArray> stagedMap = new LinkedHashMap<>(cpuWeights.size());
        try (MemoryWorkspace ignored = Nd4j.getMemoryManager().scopeOutOfWorkspaces()) {
            for (Map.Entry<String, INDArray> entry : cpuWeights.entrySet()) {
                INDArray staged = stageSingleWeightToGpu(entry.getValue());
                stagedMap.put(entry.getKey(), staged);
            }
            // Ensure H2D DMA transfers on this thread's stream/queue finish before returning so the
            // consumer GPU stream never races with an in-flight async copy.
            Nd4j.getExecutioner().commit();
            return stagedMap;
        } catch (RuntimeException | Error ex) {
            for (INDArray staged : stagedMap.values()) {
                if (staged != null && !staged.wasClosed()) {
                    try {
                        staged.close();
                    } catch (Throwable ignoredClose) {
                    }
                }
            }
            throw ex;
        }
    }

    private static INDArray stageSingleWeightToGpu(INDArray cpuWeight) {
        DataType dt = cpuWeight.dataType();
        long[] shape = cpuWeight.shape();
        char order = cpuWeight.ordering();
        INDArray contiguousSrc = cpuWeight;
        boolean closeContiguous = false;
        if (cpuWeight.offset() != 0L || !(order == 'c' && Shape.strideDescendingCAscendingF(cpuWeight))) {
            try (OpaqueDataBuffer.CpuSpilloverScope ignored = OpaqueDataBuffer.enterCpuSpilloverAllocationScope()) {
                contiguousSrc = cpuWeight.dup('c');
                closeContiguous = true;
            }
            order = 'c';
        }
        try {
            INDArray staged = Nd4j.createUninitialized(dt, shape, order);
            long totalBytes = contiguousSrc.length() * (long) dt.width();
            if (totalBytes > 0L) {
                DataBuffer srcBuf = contiguousSrc.data();
                if (srcBuf.isHybrid()) {
                    srcBuf.asHybrid().ensureAvailableOn(DeviceDescriptor.cpu());
                }
                Pointer srcHost = srcBuf.opaqueBuffer().primaryBuffer();
                DataBuffer dstBuf = staged.data();
                Pointer dstHost = dstBuf.opaqueBuffer().primaryBuffer();
                if (dstHost == null || dstHost.isNull()) {
                    dstBuf.opaqueBuffer().syncToPrimary();
                    dstHost = dstBuf.opaqueBuffer().primaryBuffer();
                }
                Pointer.memcpy(dstHost, srcHost, totalBytes);
                OpaqueDataBuffer dstOpaque = dstBuf.opaqueBuffer();
                dstOpaque.backendOwner().nativeOps().dbTickHostWrite(dstOpaque);
                Nd4j.getAffinityManager().tagLocation(staged, AffinityManager.Location.HOST);
                dstOpaque.syncToSpecial();
            }
            return staged;
        } finally {
            if (closeContiguous && contiguousSrc != null && !contiguousSrc.wasClosed()) {
                contiguousSrc.close();
            }
        }
    }

    private static int resolveActiveGpuDevice() {
        try {
            Integer dev = Nd4j.getAffinityManager().getDeviceForCurrentThread();
            return dev != null ? dev : 0;
        } catch (Throwable ignored) {
            return 0;
        }
    }

    private static void closePrefetchSilently(PrefetchedWeights prefetched) {
        if (prefetched == null || prefetched.future == null) {
            return;
        }
        try {
            Map<String, INDArray> map = prefetched.future.join();
            if (map != null) {
                for (INDArray arr : map.values()) {
                    if (arr != null && !arr.wasClosed()) {
                        arr.close();
                    }
                }
            }
        } catch (Throwable ignored) {
        }
    }

    private static boolean containsIdentity(Collection<INDArray> arrays, INDArray target) {
        for (INDArray arr : arrays) {
            if (arr == target) {
                return true;
            }
        }
        return false;
    }

    private Map<String, INDArray> executeGpuStage(Stage stage, Map<String, INDArray> placeholders) {
        if (stage.gpuExecutor == null) {
            stage.gpuExecutor = new DynamicShapePlanExecutor(sd, mmgr);
        }
        gpuStageExecutionCount++;
        return stage.gpuExecutor.execute(stage.subPlan, placeholders);
    }

    private Map<String, INDArray> executeCpuStage(Stage stage, Map<String, INDArray> placeholders) {
        if (stage.cpuPlanHandle == null || stage.cpuPlanHandle.isNull()) {
            byte[] serialized = stage.subPlan.serialize();
            if (serialized == null || serialized.length == 0) {
                throw new IllegalStateException("CPU spillover sub-plan serialization returned empty bytes");
            }
            try (BytePointer planBuf = new BytePointer(serialized)) {
                cpuNativeOps.clearLastError();
                stage.cpuPlanHandle = cpuNativeOps.compileDynamicShapePlan(planBuf, serialized.length);
                if (stage.cpuPlanHandle == null || stage.cpuPlanHandle.isNull()) {
                    String err = cpuNativeOps.lastErrorMessage();
                    throw new IllegalStateException("Failed to compile CPU spillover DSP sub-plan: " + err);
                }
            }
        }

        String[] extKeys = stage.subPlan.getExternalInputKeys();
        byte[] extTypes = stage.subPlan.getExternalInputSourceTypes();
        OpaqueContext cpuCtx = OpaqueContext.create(cpuOwner, 1);
        List<OpaqueNDArray> tempCpuArrays = new ArrayList<>(extKeys.length);
        List<OpaqueDataBuffer> tempCpuBuffers = new ArrayList<>(extKeys.length * 2);

        try {
            // Bridge external inputs (boundary tensors + constants + variables + placeholders) into libnd4jcpu
            for (int i = 0; i < extKeys.length; i++) {
                INDArray src = resolveStageInput(stage.subPlan, extKeys[i], extTypes[i], placeholders);
                if (src == null) {
                    throw new IllegalStateException(
                            "CPU spillover DSP stage could not resolve external input '" + extKeys[i] + "'");
                }
                OpaqueNDArray cpuArr = bridgeInputToCpu(src, tempCpuBuffers, tempCpuArrays);
                cpuNativeOps.setGraphContextInputArray(cpuCtx, i, cpuArr);
            }

            cpuNativeOps.clearLastError();
            int status = cpuNativeOps.executeDynamicShapePlan(stage.cpuPlanHandle, cpuCtx, null);
            if (status != 0) {
                String err = cpuNativeOps.lastErrorMessage();
                cpuNativeOps.clearLastError();
                throw new RuntimeException("CPU spillover DSP stage execution failed (status=" + status + "): " + err);
            }
            cpuStageExecutionCount++;

            // Materialize CPU stage outputs into host-only CPU-owned primary-backend INDArrays
            Map<String, INDArray> results = new LinkedHashMap<>();
            List<String> outNames = stage.orderedOutputs;
            try (OpaqueDataBuffer.CpuSpilloverScope ignored = OpaqueDataBuffer.enterCpuSpilloverAllocationScope()) {
                for (int i = 0; i < outNames.size(); i++) {
                    OpaqueNDArray cpuOut = cpuNativeOps.getOutputArrayNative(cpuCtx, i);
                    if (cpuOut == null || cpuOut.isNull()) {
                        throw new IllegalStateException(
                                "CPU spillover DSP stage returned null output for '" + outNames.get(i) + "'");
                    }
                    cpuOut.attachOwner(cpuOwner);
                    INDArray hostArray = copyCpuOutputToHostOnlyArray(cpuOut);
                    if (log.isDebugEnabled() && hostArray != null && hostArray.data() != null) {
                        log.debug("CPU stage output '{}': bufClass={} hybrid={} owner={} pinned={} allocDev={}",
                                outNames.get(i),
                                hostArray.data().getClass().getSimpleName(),
                                hostArray.data().isHybrid(),
                                hostArray.data().isHybrid() ? hostArray.data().asHybrid().getOwnerDevice() : null,
                                hostArray.data().isHybrid() ? hostArray.data().asHybrid().getPinnedDevice() : null,
                                hostArray.data().opaqueBuffer() != null ? hostArray.data().opaqueBuffer().allocationDevice() : null);
                    }
                    results.put(outNames.get(i), hostArray);
                }
            }
            return results;
        } finally {
            if (cpuCtx != null && !cpuCtx.isNull()) {
                cpuNativeOps.ctxPurge(cpuCtx);
            }
            for (OpaqueNDArray arr : tempCpuArrays) {
                if (arr != null && !arr.isNull()) {
                    arr.close();
                }
            }
            for (OpaqueDataBuffer buf : tempCpuBuffers) {
                if (buf != null && !buf.isNull()) {
                    buf.closeBuffer();
                }
            }
            if (cpuCtx != null && !cpuCtx.isNull()) {
                cpuCtx.close();
            }
        }
    }

    private INDArray resolveStageInput(DynamicShapePlan subPlan, String key, byte sourceType,
                                       Map<String, INDArray> placeholders) {
        if (placeholders != null && placeholders.containsKey(key)) {
            return placeholders.get(key);
        }
        SameDiff ownerSd = subPlan.getExternalInputOwners() != null
                && subPlan.getExternalInputOwners().containsKey(key)
                ? subPlan.getExternalInputOwners().get(key)
                : sd;
        INDArray arr = ownerSd.peekArrForVarName(key);
        if (arr == null) {
            SDVariable var = ownerSd.getVariable(key);
            if (var != null) {
                arr = var.getArr();
            }
        }
        if (arr == null && key.contains(":")) {
            String base = key.substring(0, key.lastIndexOf(':'));
            arr = ownerSd.peekArrForVarName(base);
            if (arr == null) {
                SDVariable var = ownerSd.getVariable(base);
                if (var != null) {
                    arr = var.getArr();
                }
            }
        }
        return arr;
    }

    private OpaqueNDArray bridgeInputToCpu(INDArray array,
                                           List<OpaqueDataBuffer> tempBuffers,
                                           List<OpaqueNDArray> tempArrays) {
        DataBuffer shapeInfo = array.shapeInfoDataBuffer();
        OpaqueDataBuffer foreignShape = shapeInfo.opaqueBuffer();
        Pointer hostShapePtr = foreignShape.primaryBuffer();
        if (hostShapePtr == null || hostShapePtr.isNull()) {
            foreignShape.syncToPrimary();
            hostShapePtr = foreignShape.primaryBuffer();
        }
        OpaqueDataBuffer cpuShape = OpaqueDataBuffer.externalizedDataBuffer(
                shapeInfo.length(), DataType.INT64, hostShapePtr, null, false, cpuOwner);
        tempBuffers.add(cpuShape);

        OpaqueDataBuffer cpuData = null;
        if (!array.isEmpty()) {
            DataBuffer dataBuf = array.data();
            if (dataBuf.isHybrid()) {
                dataBuf.asHybrid().ensureAvailableOn(DeviceDescriptor.cpu());
            } else {
                dataBuf.opaqueBuffer().syncToPrimary();
            }
            OpaqueDataBuffer foreignData = dataBuf.opaqueBuffer();
            Pointer hostDataPtr = foreignData.primaryBuffer();
            if (hostDataPtr == null || hostDataPtr.isNull()) {
                foreignData.syncToPrimary();
                hostDataPtr = foreignData.primaryBuffer();
            }
            cpuData = OpaqueDataBuffer.externalizedDataBuffer(
                    dataBuf.length(), dataBuf.dataType(), hostDataPtr, null, false, cpuOwner);
            tempBuffers.add(cpuData);
        }

        OpaqueNDArray cpuArr = OpaqueNDArray.create(cpuOwner, cpuShape, cpuData, cpuData, array.offset());
        tempArrays.add(cpuArr);
        return cpuArr;
    }

    private INDArray copyCpuOutputToHostOnlyArray(OpaqueNDArray cpuOut) {
        long[] shapeInfo = OpaqueNDArray.getOpaqueNDArrayShapeInfo(cpuOut);
        if (shapeInfo == null || shapeInfo.length == 0) {
            throw new IllegalStateException("CPU spillover output has null/empty shapeInfo");
        }
        DataType dt = ArrayOptionsHelper.dataType(Shape.extras(shapeInfo));
        long[] shape = Shape.shape(shapeInfo);
        char order = Shape.order(shapeInfo);
        boolean isEmpty = Shape.isEmpty(shapeInfo) || ArrayOptionsHelper.isEmpty(Shape.extras(shapeInfo));
        if (isEmpty) {
            return Nd4j.empty(dt);
        }

        long length = Shape.length(shapeInfo);
        long elemBytes = dt.width();
        long offset = OpaqueNDArray.getOpaqueNDArrayOffset(cpuOut);
        Pointer srcBase = OpaqueNDArray.getOpaqueNDArrayBuffer(cpuOut);
        if (srcBase == null || srcBase.isNull()) {
            throw new IllegalStateException("CPU spillover output has null host data pointer");
        }

        long[] strides = Shape.stride(shapeInfo);
        long[] expectedStrides = order == 'f' ? ArrayUtil.calcStridesFortran(shape) : ArrayUtil.calcStrides(shape);
        boolean denseContiguous = offset == 0L
                && !ArrayOptionsHelper.isView(Shape.extras(shapeInfo))
                && Arrays.equals(strides, expectedStrides);

        if (denseContiguous) {
            INDArray dst = Nd4j.createUninitialized(dt, shape, order);
            long totalBytes = length * elemBytes;
            if (totalBytes > 0L) {
                Pointer dstHost = dst.data().opaqueBuffer().primaryBuffer();
                Pointer.memcpy(dstHost, srcBase, totalBytes);
            }
            markHostOnlyCpuResult(dst);
            return dst;
        }

        // Non-contiguous or offset view output: copy exact accessed span into a host-only view
        // and materialize a contiguous C-order host-only result on CPU.
        long maxElem = offset;
        for (int d = 0; d < shape.length; d++) {
            if (shape[d] > 1) {
                maxElem += (shape[d] - 1) * strides[d];
            }
        }
        long spanElems = maxElem + 1L;
        DataBuffer spanBuf = Nd4j.createBuffer(dt, spanElems, false);
        Pointer.memcpy(spanBuf.opaqueBuffer().primaryBuffer(), srcBase, spanElems * elemBytes);
        INDArray view = Nd4j.create(spanBuf, shape, strides, offset, order);
        markHostOnlyCpuResult(view);
        INDArray materialized = view.dup('c');
        markHostOnlyCpuResult(materialized);
        if (view != materialized && !view.wasClosed()) {
            view.close();
        }
        return materialized;
    }

    private static void markHostOnlyCpuResult(INDArray arr) {
        if (arr == null || arr.isEmpty() || arr.data() == null) {
            return;
        }
        OpaqueDataBuffer opaque = arr.data().opaqueBuffer();
        if (opaque != null && !opaque.isNull()) {
            opaque.backendOwner().nativeOps().dbTickHostWrite(opaque);
        }
        if (arr.data().isHybrid()) {
            HybridDataBuffer hybrid = arr.data().asHybrid();
            hybrid.markValidOn(DeviceDescriptor.cpu());
            if (hybrid.getPinnedDevice() == null) {
                hybrid.setOwnerDevice(DeviceDescriptor.cpu());
            }
        }
    }

    @Override
    public void close() {
        if (closed) {
            return;
        }
        closed = true;
        prefetchExecutor.shutdownNow();
        for (Stage stage : stages) {
            if (stage.gpuExecutor != null) {
                try {
                    stage.gpuExecutor.close();
                } catch (Throwable t) {
                    log.warn("Error closing child GPU DSP executor: {}", t.getMessage());
                }
                stage.gpuExecutor = null;
            }
            if (stage.streamedGpuExecutor != null) {
                try {
                    stage.streamedGpuExecutor.close();
                } catch (Throwable t) {
                    log.warn("Error closing streamed GPU DSP executor: {}", t.getMessage());
                }
                stage.streamedGpuExecutor = null;
            }
            if (stage.cpuPlanHandle != null && !stage.cpuPlanHandle.isNull()) {
                try {
                    cpuNativeOps.freeDynamicShapePlan(stage.cpuPlanHandle);
                } catch (Throwable t) {
                    log.warn("Error freeing CPU spillover DSP plan handle: {}", t.getMessage());
                }
                stage.cpuPlanHandle = null;
            }
        }
    }
}
