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

import lombok.Builder;
import lombok.Getter;
import lombok.NonNull;
import org.nd4j.linalg.api.buffer.DataBuffer;
import org.nd4j.linalg.api.device.DeviceDescriptor;
import org.nd4j.linalg.api.device.DeviceType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;

import java.util.Collections;
import java.util.HashMap;
import java.util.Locale;
import java.util.Map;

/**
 * Analytical roofline + PCIe transfer cost model for choosing between local CPU execution
 * ({@code libnd4jcpu}) and bounded H2D GPU layer streaming for CPU-spilled DSP stages.
 *
 * <p>For each CPU-spillover stage with runtime input shapes:
 * <ul>
 *   <li>{@code cpuTimeSec = max(flops / cpuPeakFlops, (weightBytes + activationBytes) / cpuMemBandwidthBytesPerSec)}</li>
 *   <li>{@code h2dTransferSec = weightBytes / pcieH2dBandwidthBytesPerSec}</li>
 *   <li>{@code effectiveTransferSec = max(0, h2dTransferSec - overlapBudgetSec)}</li>
 *   <li>{@code gpuStreamTimeSec = streamOverheadSec + effectiveTransferSec + max(flops / gpuPeakFlops, (weightBytes + activationBytes) / gpuMemBandwidthBytesPerSec)}</li>
 * </ul>
 * Low-arithmetic-intensity stages (e.g., decode {@code batch=1} GEMV where DDR5 bandwidth exceeds
 * PCIe H2D bandwidth, elementwise chains, sparse MoE experts) stay on CPU; high-arithmetic-intensity
 * stages (e.g., large-batch prefill dense matmuls) stream CPU weights into a bounded GPU staging
 * buffer (freeing immediately after the stage so VRAM returns to budget).</p>
 */
@Getter
@Builder(toBuilder = true)
public final class SpilloverExecutionCostModel {

    public enum Decision {
        COMPUTE_ON_CPU,
        STREAM_TO_GPU
    }

    @Getter
    public static final class Evaluation {
        private final Decision decision;
        private final long weightBytes;
        private final long activationBytes;
        private final double estimatedFlops;
        private final double cpuTimeSec;
        private final double gpuStreamTimeSec;
        private final String reason;

        Evaluation(Decision decision, long weightBytes, long activationBytes, double estimatedFlops,
                   double cpuTimeSec, double gpuStreamTimeSec, String reason) {
            this.decision = decision;
            this.weightBytes = weightBytes;
            this.activationBytes = activationBytes;
            this.estimatedFlops = estimatedFlops;
            this.cpuTimeSec = cpuTimeSec;
            this.gpuStreamTimeSec = gpuStreamTimeSec;
            this.reason = reason;
        }
    }

    private static final SpilloverExecutionCostModel DEFAULT_INSTANCE = SpilloverExecutionCostModel.builder().build();
    private static volatile SpilloverExecutionCostModel globalConfig = DEFAULT_INSTANCE;
    private static final ThreadLocal<SpilloverExecutionCostModel> THREAD_OVERRIDE = new ThreadLocal<>();

    public interface ConfigScope extends AutoCloseable {
        @Override
        void close();
    }

    @Builder.Default
    private final SpilloverExecutionPolicy policy = SpilloverExecutionPolicy.AUTO;

    /** Effective GPU dense compute throughput (FLOP/s). Default: 20 TFLOP/s. */
    @Builder.Default
    private final double gpuPeakFlops = 20e12;

    /** Effective GPU HBM/GDDR memory bandwidth (bytes/s). Default: 500 GB/s. */
    @Builder.Default
    private final double gpuMemBandwidthBytesPerSec = 500e9;

    /** Effective PCIe Host-to-Device transfer bandwidth (bytes/s). Default: 16 GB/s (Gen4 x16 effective). */
    @Builder.Default
    private final double pcieH2dBandwidthBytesPerSec = 16e9;

    /** Effective CPU compute throughput (FLOP/s). Default: 400 GFLOP/s. */
    @Builder.Default
    private final double cpuPeakFlops = 400e9;

    /** Effective CPU DRAM memory bandwidth (bytes/s). Default: 50 GB/s. */
    @Builder.Default
    private final double cpuMemBandwidthBytesPerSec = 50e9;

    /** Per-stage GPU staging & dispatch overhead (seconds). Default: 50 microseconds. */
    @Builder.Default
    private final double streamOverheadSec = 50e-6;

    /**
     * Maximum GPU VRAM staging budget for streaming a single stage's CPU weights (bytes).
     * Stages whose CPU weights exceed this budget always execute on CPU so GPU VRAM stays bounded.
     * Default: 256 MiB.
     */
    @Builder.Default
    private final long gpuStagingBudgetBytes = 256L * 1024 * 1024;

    /** Whether async H2D prefetch overlapped with the preceding GPU stage is enabled. */
    @Builder.Default
    private final boolean asyncPrefetchEnabled = true;

    public static SpilloverExecutionCostModel current() {
        SpilloverExecutionCostModel threadLocal = THREAD_OVERRIDE.get();
        return threadLocal != null ? threadLocal : globalConfig;
    }

    public static void setGlobal(@NonNull SpilloverExecutionCostModel config) {
        globalConfig = config;
    }

    public static void resetGlobal() {
        globalConfig = DEFAULT_INSTANCE;
    }

    public static ConfigScope scoped(@NonNull SpilloverExecutionCostModel config) {
        SpilloverExecutionCostModel previous = THREAD_OVERRIDE.get();
        THREAD_OVERRIDE.set(config);
        return () -> {
            if (previous == null) {
                THREAD_OVERRIDE.remove();
            } else {
                THREAD_OVERRIDE.set(previous);
            }
        };
    }

    /**
     * Evaluates whether a CPU spillover DSP sub-plan should compute on CPU or stream weights H2D to GPU.
     *
     * @param subPlan          the contiguous CPU spillover sub-plan
     * @param resolvedInputs   external input key -&gt; live runtime INDArray (may be partial during lookahead)
     * @param overlapBudgetSec estimated seconds of H2D overlap available from the preceding GPU stage (&gt;= 0)
     */
    public Evaluation evaluate(@NonNull DynamicShapePlan subPlan,
                               @NonNull Map<String, INDArray> resolvedInputs,
                               double overlapBudgetSec) {
        return evaluate(subPlan, resolvedInputs, Collections.emptyMap(), overlapBudgetSec);
    }

    /**
     * Evaluates whether a CPU spillover DSP sub-plan should compute on CPU or stream weights H2D to GPU,
     * optionally using {@code shapeHints} for boundary activations not yet materialized during lookahead prefetch.
     */
    public Evaluation evaluate(@NonNull DynamicShapePlan subPlan,
                               @NonNull Map<String, INDArray> resolvedInputs,
                               @NonNull Map<String, long[]> shapeHints,
                               double overlapBudgetSec) {
        if (!isAcceleratorPrimaryBackend()) {
            return new Evaluation(Decision.COMPUTE_ON_CPU, 0L, 0L, 0.0, 0.0, Double.POSITIVE_INFINITY,
                    "primary backend is CPU");
        }
        if (policy == SpilloverExecutionPolicy.COMPUTE_ON_CPU) {
            return new Evaluation(Decision.COMPUTE_ON_CPU, 0L, 0L, 0.0, 0.0, Double.POSITIVE_INFINITY,
                    "policy=COMPUTE_ON_CPU");
        }

        String[] extKeys = subPlan.getExternalInputKeys();
        long weightBytes = 0L;
        long activationBytes = 0L;
        for (int i = 0; i < extKeys.length; i++) {
            INDArray arr = resolvedInputs.get(extKeys[i]);
            if (arr != null && !arr.isEmpty()) {
                long arrBytes = arr.length() * (long) arr.dataType().width();
                if (isCpuResident(arr)) {
                    weightBytes += arrBytes;
                } else {
                    activationBytes += arrBytes;
                }
            } else {
                long[] hint = shapeHints.get(extKeys[i]);
                if (hint != null) {
                    activationBytes += product(hint) * 4L;
                }
            }
        }

        if (weightBytes <= 0L) {
            return new Evaluation(Decision.COMPUTE_ON_CPU, 0L, activationBytes, 0.0, 0.0, Double.POSITIVE_INFINITY,
                    "no CPU-resident weights to stream");
        }
        if (weightBytes > gpuStagingBudgetBytes) {
            return new Evaluation(Decision.COMPUTE_ON_CPU, weightBytes, activationBytes, 0.0, 0.0,
                    Double.POSITIVE_INFINITY,
                    "weightBytes(" + weightBytes + ") > gpuStagingBudgetBytes(" + gpuStagingBudgetBytes + ")");
        }

        double estimatedFlops = estimateSubPlanFlops(subPlan, resolvedInputs, shapeHints);
        double totalTrafficBytes = (double) weightBytes + (double) activationBytes;

        double cpuComputeSec = estimatedFlops / Math.max(1.0, cpuPeakFlops);
        double cpuMemSec = totalTrafficBytes / Math.max(1.0, cpuMemBandwidthBytesPerSec);
        double cpuTimeSec = Math.max(cpuComputeSec, cpuMemSec);

        double h2dSec = (double) weightBytes / Math.max(1.0, pcieH2dBandwidthBytesPerSec);
        double effectiveTransferSec = Math.max(0.0, h2dSec - Math.max(0.0, overlapBudgetSec));
        double gpuComputeSec = estimatedFlops / Math.max(1.0, gpuPeakFlops);
        double gpuMemSec = totalTrafficBytes / Math.max(1.0, gpuMemBandwidthBytesPerSec);
        double gpuStreamTimeSec = streamOverheadSec + effectiveTransferSec + Math.max(gpuComputeSec, gpuMemSec);

        if (policy == SpilloverExecutionPolicy.STREAM_TO_GPU) {
            return new Evaluation(Decision.STREAM_TO_GPU, weightBytes, activationBytes, estimatedFlops,
                    cpuTimeSec, gpuStreamTimeSec, "policy=STREAM_TO_GPU");
        }

        if (estimatedFlops > 0.0 && gpuStreamTimeSec < cpuTimeSec) {
            return new Evaluation(Decision.STREAM_TO_GPU, weightBytes, activationBytes, estimatedFlops,
                    cpuTimeSec, gpuStreamTimeSec,
                    String.format(Locale.ROOT, "gpuStream=%.3fms < cpu=%.3fms (flops=%.2e, weights=%dB)",
                            gpuStreamTimeSec * 1e3, cpuTimeSec * 1e3, estimatedFlops, weightBytes));
        }

        return new Evaluation(Decision.COMPUTE_ON_CPU, weightBytes, activationBytes, estimatedFlops,
                cpuTimeSec, gpuStreamTimeSec,
                String.format(Locale.ROOT, "cpu=%.3fms <= gpuStream=%.3fms (flops=%.2e, weights=%dB)",
                        cpuTimeSec * 1e3, gpuStreamTimeSec * 1e3, estimatedFlops, weightBytes));
    }

    /**
     * Propagates approximate output shapes of a sub-plan for its requested output names so a
     * lookahead prefetcher can estimate downstream stage FLOPs before the current stage finishes.
     */
    public Map<String, long[]> estimateOutputShapes(@NonNull DynamicShapePlan subPlan,
                                                    @NonNull Map<String, INDArray> resolvedInputs) {
        DynamicShapeSlot[] slots = subPlan.getSlots();
        String[] extKeys = subPlan.getExternalInputKeys();
        if (slots == null || slots.length == 0) {
            return Collections.emptyMap();
        }
        int totalOutSlots = Math.max(subPlan.getTotalOutputSlots(), slots.length);
        long[][] slotOutputShapes = new long[totalOutSlots][];
        propagateSlotShapesAndFlops(slots, extKeys, resolvedInputs, Collections.emptyMap(), slotOutputShapes);

        Map<String, long[]> outShapes = new HashMap<>();
        Map<String, Integer> outMap = subPlan.getOutputNameToSlotIndex();
        if (outMap != null) {
            for (Map.Entry<String, Integer> entry : outMap.entrySet()) {
                int idx = entry.getValue();
                if (idx >= 0 && idx < slotOutputShapes.length && slotOutputShapes[idx] != null) {
                    outShapes.put(entry.getKey(), slotOutputShapes[idx]);
                }
            }
        }
        return outShapes;
    }

    /**
     * Estimates execution time (seconds) of a GPU stage for computing async H2D prefetch overlap.
     */
    public double estimateGpuStageDurationSec(@NonNull DynamicShapePlan subPlan,
                                              @NonNull Map<String, INDArray> resolvedInputs) {
        double flops = estimateSubPlanFlops(subPlan, resolvedInputs, Collections.emptyMap());
        long totalBytes = 0L;
        for (String key : subPlan.getExternalInputKeys()) {
            INDArray arr = resolvedInputs.get(key);
            if (arr != null && !arr.isEmpty()) {
                totalBytes += arr.length() * (long) arr.dataType().width();
            }
        }
        double computeSec = flops / Math.max(1.0, gpuPeakFlops);
        double memSec = (double) totalBytes / Math.max(1.0, gpuMemBandwidthBytesPerSec);
        return Math.max(computeSec, memSec);
    }

    /**
     * Estimates floating-point operations for a sub-plan using runtime shapes of resolved inputs.
     */
    static double estimateSubPlanFlops(DynamicShapePlan subPlan, Map<String, INDArray> resolvedInputs,
                                       Map<String, long[]> shapeHints) {
        DynamicShapeSlot[] slots = subPlan.getSlots();
        String[] extKeys = subPlan.getExternalInputKeys();
        if (slots == null || slots.length == 0) {
            return 0.0;
        }
        int totalOutSlots = Math.max(subPlan.getTotalOutputSlots(), slots.length);
        long[][] slotOutputShapes = new long[totalOutSlots][];
        return propagateSlotShapesAndFlops(slots, extKeys, resolvedInputs, shapeHints, slotOutputShapes);
    }

    private static double propagateSlotShapesAndFlops(DynamicShapeSlot[] slots, String[] extKeys,
                                                      Map<String, INDArray> resolvedInputs,
                                                      Map<String, long[]> shapeHints,
                                                      long[][] slotOutputShapes) {
        double totalFlops = 0.0;

        for (DynamicShapeSlot slot : slots) {
            if (slot == null) {
                continue;
            }
            String opName = slot.getOpName() != null ? slot.getOpName().toLowerCase(Locale.ROOT) : "";
            int[] inIdx = slot.getInputSourceIndices();
            long[] shape0 = resolveInputShape(inIdx, 0, extKeys, resolvedInputs, shapeHints, slotOutputShapes);
            long[] shape1 = resolveInputShape(inIdx, 1, extKeys, resolvedInputs, shapeHints, slotOutputShapes);
            long[] outShape = null;

            if (isMatMulOp(opName) && shape0 != null && shape1 != null && shape0.length >= 2 && shape1.length >= 2) {
                boolean transA = slot.getBArgs() != null && slot.getBArgs().length > 0 && slot.getBArgs()[0];
                boolean transB = slot.getBArgs() != null && slot.getBArgs().length > 1 && slot.getBArgs()[1];
                int r0 = shape0.length;
                int r1 = shape1.length;
                long m = transA ? shape0[r0 - 1] : shape0[r0 - 2];
                long k = transA ? shape0[r0 - 2] : shape0[r0 - 1];
                long n = transB ? shape1[r1 - 2] : shape1[r1 - 1];
                long batch = 1L;
                for (int d = 0; d < r0 - 2; d++) {
                    batch *= Math.max(1L, shape0[d]);
                }
                totalFlops += 2.0 * batch * m * k * n;
                outShape = new long[r0];
                System.arraycopy(shape0, 0, outShape, 0, r0 - 2);
                outShape[r0 - 2] = m;
                outShape[r0 - 1] = n;
            } else {
                long elems = Math.max(product(shape0), product(shape1));
                if (elems > 0) {
                    totalFlops += 2.0 * elems;
                }
                outShape = product(shape0) >= product(shape1) ? shape0 : shape1;
            }

            int[] outIdx = slot.getOutputSlotIndices();
            if (outIdx != null && outIdx.length > 0 && outIdx[0] >= 0 && outIdx[0] < slotOutputShapes.length) {
                slotOutputShapes[outIdx[0]] = outShape;
            }
        }
        return totalFlops;
    }

    private static boolean isMatMulOp(String opName) {
        return opName.contains("matmul") || opName.equals("mmul") || opName.equals("xw_plus_b")
                || opName.equals("tensormmul") || opName.equals("linear");
    }

    private static long[] resolveInputShape(int[] inIdx, int argPos, String[] extKeys,
                                            Map<String, INDArray> resolvedInputs,
                                            Map<String, long[]> shapeHints,
                                            long[][] slotOutputShapes) {
        if (inIdx == null || argPos >= inIdx.length) {
            return null;
        }
        int src = inIdx[argPos];
        if (src < 0) {
            int extIdx = -(src + 1);
            if (extIdx >= 0 && extIdx < extKeys.length) {
                INDArray arr = resolvedInputs.get(extKeys[extIdx]);
                if (arr != null) {
                    return arr.shape();
                }
                return shapeHints.get(extKeys[extIdx]);
            }
            return null;
        }
        if (src < slotOutputShapes.length) {
            return slotOutputShapes[src];
        }
        return null;
    }

    private static long product(long[] shape) {
        if (shape == null || shape.length == 0) {
            return 0L;
        }
        long p = 1L;
        for (long d : shape) {
            if (d <= 0) {
                return 0L;
            }
            p *= d;
        }
        return p;
    }

    static boolean isCpuResident(INDArray arr) {
        if (arr == null || arr.isEmpty() || arr.data() == null) {
            return false;
        }
        DataBuffer buf = arr.data();
        if (buf.isHybrid()) {
            DeviceDescriptor owner = buf.asHybrid().getOwnerDevice();
            return owner != null && owner.getDeviceType() == DeviceType.CPU;
        }
        return false;
    }

    static boolean isAcceleratorPrimaryBackend() {
        try {
            int count = Nd4j.getAffinityManager().getNumberOfDevices();
            if (count <= 0) {
                return false;
            }
            DeviceDescriptor dev = Nd4j.getAffinityManager().getDeviceDescriptor(0);
            return dev != null && dev.getDeviceType().isAccelerator();
        } catch (Throwable ignored) {
            return false;
        }
    }
}
