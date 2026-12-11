/*
 *  ******************************************************************************
 *  *
 *  * This program and the accompanying materials are made available under the
 *  * terms of the Apache License, Version 2.0 which is available at
 *  * https://www.apache.org/licenses/LICENSE-2.0.
 *  *
 *  * See the NOTICE file distributed with this work for additional
 *  * information regarding copyright ownership.
 *  * Unless required by applicable law or agreed to in writing, software
 *  * distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
 *  * WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
 *  * License for the specific language governing permissions and limitations
 *  * under the License.
 *  *
 *  * SPDX-License-Identifier: Apache-2.0
 *  *****************************************************************************
 */

package org.eclipse.deeplearning4j.nd4j.autodiff.samediff;

import lombok.extern.slf4j.Slf4j;
import org.bytedeco.javacpp.LongPointer;
import org.bytedeco.javacpp.Pointer;
import org.eclipse.deeplearning4j.llm.generation.SameDiffMemoryUtils;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.EnumSource;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.diagnostics.DspDiagnostics;
import org.nd4j.autodiff.samediff.execution.DspHandle;
import org.nd4j.autodiff.samediff.execution.DspPlanAssertions;
import org.nd4j.autodiff.samediff.execution.ExecutionPhase;
import org.nd4j.autodiff.samediff.execution.GraphExecutionMode;
import org.nd4j.autodiff.samediff.execution.PlanPhase;
import org.nd4j.autodiff.samediff.execution.DynamicShapePlan;
import org.nd4j.autodiff.samediff.execution.DynamicShapePlanExecutor;
import org.nd4j.autodiff.samediff.execution.DynamicShapeSlot;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.common.config.ND4JSystemProperties;
import org.nd4j.common.tests.BaseND4JTest;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.OpContext;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.indexing.NDArrayIndex;
import org.nd4j.nativeblas.NativeOps;
import org.nd4j.nativeblas.NativeOpsHolder;
import org.nd4j.nativeblas.OpaqueContext;
import org.nd4j.nativeblas.OpaqueDataBuffer;
import org.nd4j.nativeblas.OpaqueNDArray;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.List;
import java.util.HashSet;
import java.util.LinkedHashMap;
import java.util.Map;
import java.util.Set;
import java.util.function.IntFunction;
import java.util.regex.Matcher;
import java.util.regex.Pattern;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.*;
import static org.junit.jupiter.api.Assumptions.assumeTrue;
import static org.nd4j.autodiff.samediff.execution.DynamicShapePlanExecutorTestAccess.*;

/**
 * Isolated behavior tests for automatic DSP multi-GPU op-segment sharding.
 *
 * <p>These flesh out the non-P2P cross-device execution path — input migration,
 * secondary-device constant replication, and output-back-migration — on minimal
 * MLPs with both single-GPU parity and independent scalar Java references, so
 * shared accelerator math bugs cannot pass solely by agreeing with themselves.</p>
 *
 * <p>Requires &gt;1 accelerator device (CUDA or Vulkan); every test is skipped otherwise.</p>
 */
@Slf4j
public class DspMultiGpuShardingTest extends BaseND4JTest {

    @Override
    public DataType getDataType() {
        return DataType.FLOAT;
    }

    @Override
    public long getTimeoutMilliseconds() {
        return 10 * 60 * 1000L;
    }

    // -----------------------------------------------------------------------
    // Helpers
    // -----------------------------------------------------------------------

    /**
     * A small tanh MLP.  Same seed → same weight initialisation so single-GPU
     * and sharded instances are numerically identical before any execution.
     */
    private static SameDiff buildMlp(int inDim, int hidden, int layers, int outDim, long seed) {
        Nd4j.getRandom().setSeed(seed);
        SameDiff sd = SameDiff.create();
        SDVariable h = sd.placeHolder("x", DataType.FLOAT, -1, inDim);
        int dim = inDim;
        for (int l = 0; l < layers; l++) {
            SDVariable w = sd.var("w" + l, Nd4j.rand(DataType.FLOAT, dim, hidden).muli(0.1));
            SDVariable b = sd.var("b" + l, Nd4j.rand(DataType.FLOAT, hidden).muli(0.01));
            h = sd.math().tanh(h.mmul(w).add(b));
            dim = hidden;
        }
        SDVariable wo = sd.var("wo", Nd4j.rand(DataType.FLOAT, dim, outDim).muli(0.1));
        SDVariable out = h.mmul(wo);
        out.rename("out");
        return sd;
    }

    /**
     * Host snapshot in logical C order, including offset/strided views. Only readback
     * uses ND4J: the reference below never invokes SameDiff or backend tensor math.
     * One bulk read avoids a device synchronization for every scalar.
     */
    private static double[] javaValues(INDArray array) {
        float[] storage = array.data().asFloat();
        double[] values = new double[Math.toIntExact(array.length())];
        long[] shape = array.shape();
        long[] stride = array.stride();
        for (int i = 0; i < values.length; i++) {
            long remaining = i;
            long offset = array.offset();
            for (int axis = shape.length - 1; axis >= 0; axis--) {
                offset += (remaining % shape[axis]) * stride[axis];
                remaining /= shape[axis];
            }
            values[i] = storage[Math.toIntExact(offset)];
        }
        return values;
    }

    private static double[][] javaMatrix(INDArray array) {
        assertEquals(2, array.rank(), "Java matrix reference requires rank 2");
        int rows = Math.toIntExact(array.size(0));
        int cols = Math.toIntExact(array.size(1));
        double[] values = javaValues(array);
        double[][] matrix = new double[rows][cols];
        for (int row = 0; row < rows; row++) {
            System.arraycopy(values, row * cols, matrix[row], 0, cols);
        }
        return matrix;
    }

    /** Double scalar accumulation of the actual FLOAT inputs/weights, not regenerated seeds. */
    private static double[][] javaMatmul(double[][] input, INDArray weight) {
        double[][] weights = javaMatrix(weight);
        assertEquals(input[0].length, weights.length, "Java matmul inner dimension");
        double[][] output = new double[input.length][weights[0].length];
        for (int row = 0; row < input.length; row++) {
            for (int col = 0; col < weights[0].length; col++) {
                double sum = 0.0;
                for (int k = 0; k < weights.length; k++) sum += input[row][k] * weights[k][col];
                output[row][col] = sum;
            }
        }
        return output;
    }

    /** h[l+1] = tanh(h[l] W[l] + b[l]); out = h[last] Wo, optionally transposed. */
    private static double[][] javaMlp(SameDiff sd, INDArray input, int layers, boolean viewOutput) {
        double[][] h = javaMatrix(input);
        for (int layer = 0; layer < layers; layer++) {
            h = javaMatmul(h, sd.getVariable("w" + layer).getArr());
            double[] bias = javaValues(sd.getVariable("b" + layer).getArr());
            for (double[] row : h) {
                for (int col = 0; col < row.length; col++) row[col] = Math.tanh(row[col] + bias[col]);
            }
        }
        double[][] output = javaMatmul(h, sd.getVariable("wo").getArr());
        if (!viewOutput) return output;
        double[][] transposed = new double[output[0].length][output.length];
        for (int row = 0; row < output.length; row++) {
            for (int col = 0; col < output[0].length; col++) transposed[col][row] = output[row][col];
        }
        return transposed;
    }

    private static void assertJavaMatrix(double[][] expected, INDArray actual, double tolerance, String label) {
        assertEquals(DataType.FLOAT, actual.dataType(), label + " dtype");
        assertArrayEquals(new long[]{expected.length, expected[0].length}, actual.shape(), label + " shape");
        double[] values = javaValues(actual);
        for (int row = 0; row < expected.length; row++) {
            for (int col = 0; col < expected[0].length; col++) {
                double value = values[row * expected[0].length + col];
                assertTrue(Double.isFinite(value), label + " non-finite at [" + row + "," + col + "]");
                assertEquals(expected[row][col], value, tolerance,
                        label + " Java reference at [" + row + "," + col + "]");
            }
        }
    }

    /** Check both the written HALF KV prefix and every untouched sentinel in its suffix. */
    private static void assertJavaKv(INDArray cache, double[] initial, double[] row, int writtenRows, String label) {
        assertEquals(DataType.HALF, cache.dataType(), label + " dtype");
        assertArrayEquals(new long[]{1, 8, 1, row.length}, cache.shape(), label + " shape");
        double[] actual = javaValues(cache);
        for (int i = 0; i < actual.length; i++) {
            // This identity-weight/all-ones fixture's row and sentinels are exactly
            // representable in HALF, so neither writes nor suffix preservation need epsilon.
            double expected = i < writtenRows * row.length ? row[i % row.length] : initial[i];
            assertEquals(expected, actual[i], 0.0, label + " row=" + i / row.length + " col=" + i % row.length);
        }
    }

    /** A small fan-out graph whose parallel matmuls share one predecessor. */
    private static SameDiff buildParallelMlp(int inDim, int branches, int outDim, long seed) {
        Nd4j.getRandom().setSeed(seed);
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, -1, inDim);
        SDVariable shared = sd.math().tanh(x);
        SDVariable sum = null;
        for (int branch = 0; branch < branches; branch++) {
            SDVariable weight = sd.var("pw" + branch,
                    Nd4j.rand(DataType.FLOAT, inDim, outDim).muli(0.1));
            SDVariable value = shared.mmul(weight);
            sum = sum == null ? value : sum.add(value);
        }
        sum.rename("out");
        return sd;
    }

    /** Device-local staging must not repeat plan-wide H2D preparation on a secondary GPU. */
    @Test
    public void testPreReplayKeepsPrimaryOnlyInputOnItsDevice() {
        assumeTrue(Nd4j.getAffinityManager().getNumberOfDevices() == 2, "requires two devices");
        NativeOps nativeOps = NativeOpsHolder.getInstance().getDeviceNativeOps();
        int originalDevice = Nd4j.getAffinityManager().getDeviceForCurrentThread();
        boolean originalDsp = InferenceSession.isDynamicShapePlanEnabled();
        long originalLimit = Nd4j.getEnvironment().getDeviceLimit(1);
        final int width = 4 * 1024 * 1024;
        SameDiff sd = null;
        INDArray input = null;
        try {
            InferenceSession.setDynamicShapePlanEnabled(true);
            Nd4j.getAffinityManager().setDeviceForCurrentThread(0);
            input = Nd4j.create(DataType.FLOAT, 1, width).assign(1.0);
            nativeOps.dbSyncToSpecial(input.data().opaqueBuffer());
            sd = SameDiff.create();
            SDVariable x = sd.placeHolder("primaryOnly", DataType.FLOAT, 1, width);
            x.sum("primarySum", 1).add("out", 1.0);
            DynamicShapePlan plan = sd.compileDynamicShapePlan("out");
            for (var slot : plan.getSlots()) {
                slot.setTargetDeviceId(Arrays.asList(slot.getOutputVarNames()).contains("out") ? 1 : 0);
            }
            sd.compileNativeDynamicShapePlan("out");
            long limit = Nd4j.getEnvironment().getDeviceCounter(1) + 8L * 1024 * 1024;
            if (originalLimit > 0) limit = Math.min(limit, originalLimit);
            Nd4j.getEnvironment().setDeviceLimit(1, limit);
            for (int iteration = 0; iteration < 6; iteration++) {
                Nd4j.getAffinityManager().setDeviceForCurrentThread(0);
                input.assign((iteration + 1) * 0.125);
                INDArray output = sd.output(Map.of("primaryOnly", input), "out").get("out");
                try {
                    assertEquals(0, nativeOps.dbDeviceId(input.data().opaqueBuffer()),
                            "secondary staging must not migrate a primary-only input");
                    assertTrue(Nd4j.getEnvironment().getDeviceCounter(1) <= limit);
                    assertEquals(width * (iteration + 1) * 0.125 + 1.0, output.getDouble(0), 0.0);
                } finally {
                    SameDiffMemoryUtils.safeClose(output);
                }
            }
            assertTrue(countAssignedSlots(plan, 0) > 0);
            assertTrue(countAssignedSlots(plan, 1) > 0);
        } finally {
            try {
                if (sd != null) sd.close();
            } finally {
                SameDiffMemoryUtils.safeClose(input);
                Nd4j.getEnvironment().setDeviceLimit(1, originalLimit);
                InferenceSession.setDynamicShapePlanEnabled(originalDsp);
                Nd4j.getAffinityManager().setDeviceForCurrentThread(originalDevice);
                SameDiffMemoryUtils.reclaimClosedGraphResources();
            }
        }
    }

    /**
     * The shape pre-pass computes tiny integral controls before the first functional
     * slot. It allocates each control on its slot's device, so the kernels that compute
     * one must run there too: on another device the op migrates the control's storage,
     * and functional execution then stages copies around the misplaced original.
     */
    @Test
    public void testShapePrepassMaterializesControlsOnTheirDevice() {
        assumeTrue(Nd4j.getAffinityManager().getNumberOfDevices() == 2, "requires two devices");
        int originalDevice = Nd4j.getAffinityManager().getDeviceForCurrentThread();
        boolean originalDsp = InferenceSession.isDynamicShapePlanEnabled();
        SameDiff sd = null;
        try {
            InferenceSession.setDynamicShapePlanEnabled(true);
            Nd4j.getAffinityManager().setDeviceForCurrentThread(0);
            sd = SameDiff.create();
            // A plan in the default AUTO mode never runs the pre-pass; an explicit mode does.
            sd.setGraphExecutionMode(GraphExecutionMode.CUDA_GRAPHS);
            SDVariable x = sd.placeHolder("x", DataType.FLOAT, -1, 8, 6);
            // The pre-pass materializes all three controls: shape_of from h's metadata,
            // then the cast and the add from those values. Each launches a CUDA kernel.
            sd.shape("dims", x.add("h", 1.0)).castTo("dims32", DataType.INT32).add("out", 1);
            DynamicShapePlan plan = sd.compileDynamicShapePlan("out");
            for (var slot : plan.getSlots()) {
                slot.setTargetDeviceId(Arrays.asList(slot.getOutputVarNames()).contains("h") ? 0 : 1);
            }
            sd.compileNativeDynamicShapePlan("out");
            for (var slot : plan.getSlots()) {
                if (Arrays.asList(slot.getOutputVarNames()).contains("dims32")) {
                    assertEquals(1, slot.getTargetDeviceId(), plan.getDeviceAssignmentSummary());
                }
            }
            for (int batch = 2; batch <= 4; batch++) {
                Nd4j.getAffinityManager().setDeviceForCurrentThread(0);
                try (INDArray input = Nd4j.ones(DataType.FLOAT, batch, 8, 6)) {
                    INDArray output = sd.output(Map.of("x", input), "out").get("out");
                    try {
                        assertArrayEquals(new int[]{batch + 1, 9, 7}, output.toIntVector(), "batch " + batch);
                    } finally {
                        SameDiffMemoryUtils.safeClose(output);
                    }
                }
                if (batch == 2) {
                    // Only this first plan ran the pre-pass.
                    DspHandle dsp = new DspHandle(sd);
                    Set<String> checked = new HashSet<>();
                    for (DynamicShapeSlot slot : sd.getOrCreateSession().getDynamicShapePlanExecutor()
                            .getCurrentPlan().getSlots()) {
                        String[] names = slot.getOutputVarNames();
                        int[] indices = slot.getOutputSlotIndices();
                        if (names == null || indices == null) continue;
                        for (int i = 0; i < Math.min(names.length, indices.length); i++) {
                            if (!names[i].equals("dims") && !names[i].equals("dims32")) continue;
                            checked.add(names[i]);
                            assertEquals(1, dsp.slotOutputDevice(indices[i]),
                                    "the shape pre-pass moved " + names[i] + " off its slot's device");
                        }
                    }
                    assertEquals(Set.of("dims", "dims32"), checked);
                }
            }
        } finally {
            try {
                if (sd != null) sd.close();
            } finally {
                InferenceSession.setDynamicShapePlanEnabled(originalDsp);
                Nd4j.getAffinityManager().setDeviceForCurrentThread(originalDevice);
                SameDiffMemoryUtils.reclaimClosedGraphResources();
            }
        }
    }

    /**
     * A pre-pass control can read a constant from another device, such as a gather
     * index on the primary consumed by a control on the secondary. Without peer access
     * its kernel cannot read the constant there (CUDA error 700), and access-time
     * migration never moves a constant, so materialization must stage its inputs the
     * way functional execution stages a segment's inputs.
     */
    @Test
    public void testShapePrepassStagesCrossDeviceConstantInputs() {
        assumeTrue(Nd4j.getAffinityManager().getNumberOfDevices() == 2, "requires two devices");
        NativeOps nativeOps = NativeOpsHolder.getInstance().getDeviceNativeOps();
        int originalDevice = Nd4j.getAffinityManager().getDeviceForCurrentThread();
        boolean originalDsp = InferenceSession.isDynamicShapePlanEnabled();
        SameDiff sd = null;
        try {
            InferenceSession.setDynamicShapePlanEnabled(true);
            Nd4j.getAffinityManager().setDeviceForCurrentThread(0);
            sd = SameDiff.create();
            // A plan in the default AUTO mode never runs the pre-pass; an explicit mode does.
            sd.setGraphExecutionMode(GraphExecutionMode.CUDA_GRAPHS);
            SDVariable x = sd.placeHolder("x", DataType.FLOAT, -1, 8, 6);
            SDVariable picks = sd.constant("picks", Nd4j.createFromArray(0L, 2L));
            // Resident on the primary, where the plan's H2D preparation leaves a constant.
            INDArray picksArr = picks.getArr();
            nativeOps.dbSyncToSpecial(picksArr.data().opaqueBuffer());
            // The pre-pass materializes all three controls: shape_of from h's metadata,
            // then the gather, whose kernel reads the constant index, and the add.
            sd.gather("picked", sd.shape("dims", x.add("h", 1.0)), picks, 0).add("out", 1);
            DynamicShapePlan plan = sd.compileDynamicShapePlan("out");
            for (var slot : plan.getSlots()) {
                slot.setTargetDeviceId(Arrays.asList(slot.getOutputVarNames()).contains("h") ? 0 : 1);
            }
            sd.compileNativeDynamicShapePlan("out");
            for (var slot : plan.getSlots()) {
                if (Arrays.asList(slot.getOutputVarNames()).contains("picked")) {
                    assertEquals(1, slot.getTargetDeviceId(), plan.getDeviceAssignmentSummary());
                }
            }
            for (int batch = 2; batch <= 4; batch++) {
                Nd4j.getAffinityManager().setDeviceForCurrentThread(0);
                try (INDArray input = Nd4j.ones(DataType.FLOAT, batch, 8, 6)) {
                    INDArray output = sd.output(Map.of("x", input), "out").get("out");
                    try {
                        assertArrayEquals(new long[]{batch + 1, 7}, output.toLongVector(), "batch " + batch);
                    } finally {
                        SameDiffMemoryUtils.safeClose(output);
                    }
                }
                assertEquals(0, nativeOps.dbDeviceId(picksArr.data().opaqueBuffer()),
                        "staging must copy the constant index, never move it");
                if (batch == 2) {
                    // Only this first plan ran the pre-pass.
                    DspHandle dsp = new DspHandle(sd);
                    boolean checked = false;
                    for (DynamicShapeSlot slot : sd.getOrCreateSession().getDynamicShapePlanExecutor()
                            .getCurrentPlan().getSlots()) {
                        String[] names = slot.getOutputVarNames();
                        int[] indices = slot.getOutputSlotIndices();
                        if (names == null || indices == null) continue;
                        for (int i = 0; i < Math.min(names.length, indices.length); i++) {
                            if (!names[i].equals("picked")) continue;
                            checked = true;
                            assertEquals(1, dsp.slotOutputDevice(indices[i]),
                                    "the shape pre-pass moved picked off its slot's device");
                        }
                    }
                    assertTrue(checked, "picked must be a plan slot output");
                }
            }
        } finally {
            try {
                if (sd != null) sd.close();
            } finally {
                InferenceSession.setDynamicShapePlanEnabled(originalDsp);
                Nd4j.getAffinityManager().setDeviceForCurrentThread(originalDevice);
                SameDiffMemoryUtils.reclaimClosedGraphResources();
            }
        }
    }

    /** Physical space on the secondary must not hide a tighter allocation cap. */
    @Test
    public void testMigrationCapacityShiftHonorsDeviceLimit() {
        assumeTrue(Nd4j.getAffinityManager().getNumberOfDevices() == 2, "requires two devices");
        NativeOps nativeOps = NativeOpsHolder.getInstance().getDeviceNativeOps();
        int originalDevice = Nd4j.getAffinityManager().getDeviceForCurrentThread();
        boolean originalDsp = InferenceSession.isDynamicShapePlanEnabled();
        long originalLimit = Nd4j.getEnvironment().getDeviceLimit(1);
        SameDiff graph = null;
        INDArray input = null;
        try {
            SameDiffMemoryUtils.reclaimClosedGraphResources();
            nativeOps.trimMemoryPool(1);
            // Prior tests can leave reusable reservations even after trimming.
            // Size the transfer above that credit rather than relying on an empty pool.
            final long quantum = 128L * 1024 * 1024;
            long transferBytes;
            try (LongPointer used = new LongPointer(1);
                 LongPointer reserved = new LongPointer(1)) {
                nativeOps.getMemoryPoolStats(1, used, reserved);
                long reusable = Math.max(0L, reserved.get() - used.get());
                transferBytes = (reusable / quantum + 2) * quantum;
            }
            assertTrue(transferBytes <= 1024L * 1024 * 1024,
                    "unexpected retained pool credit would make this fixture exceed its 1 GiB safety bound");
            final int width = Math.toIntExact(transferBytes / Float.BYTES);
            assumeTrue(nativeOps.getDeviceFreeMemory(1) > transferBytes,
                    "physical capacity must not be the reason for rejection");
            InferenceSession.setDynamicShapePlanEnabled(true);
            Nd4j.getAffinityManager().setDeviceForCurrentThread(0);
            input = Nd4j.ones(DataType.FLOAT, 1, width);
            nativeOps.dbSyncToSpecial(input.data().opaqueBuffer());
            graph = SameDiff.create();
            SDVariable x = graph.placeHolder("x", DataType.FLOAT, 1, width);
            x.add("producer", 1.0).sum("out", 1);
            DynamicShapePlan plan = graph.compileDynamicShapePlan("out");
            for (var slot : plan.getSlots()) {
                slot.setTargetDeviceId(Arrays.asList(slot.getOutputVarNames()).contains("out") ? 1 : 0);
            }
            graph.compileNativeDynamicShapePlan("out");
            long limit = Nd4j.getEnvironment().getDeviceCounter(1) + 8L * 1024 * 1024;
            if (originalLimit > 0) limit = Math.min(limit, originalLimit);
            Nd4j.getEnvironment().setDeviceLimit(1, limit);
            try (LongPointer used = new LongPointer(1);
                 LongPointer reserved = new LongPointer(1)) {
                nativeOps.getMemoryPoolStats(1, used, reserved);
                long reusable = Math.max(0L, reserved.get() - used.get());
                assertTrue((long) width * Float.BYTES > reusable
                                + Math.max(0L, limit - Nd4j.getEnvironment().getDeviceCounter(1)),
                        "fixture must exceed allocation allowance INCLUDING reusable pool credit");
            }
            for (int iteration = 0; iteration < 4; iteration++) {
                input.assign(iteration + 1.0);
                INDArray output = graph.output(Map.of("x", input), "out").get("out");
                try {
                    assertEquals((iteration + 2.0) * width, output.getDouble(0), 0.0);
                    assertTrue(Nd4j.getEnvironment().getDeviceCounter(1) <= limit,
                            "capacity shift must not increase the configured cap");
                } finally {
                    SameDiffMemoryUtils.safeClose(output);
                }
            }
        } finally {
            try {
                if (graph != null) graph.close();
            } finally {
                SameDiffMemoryUtils.safeClose(input);
                Nd4j.getEnvironment().setDeviceLimit(1, originalLimit);
                InferenceSession.setDynamicShapePlanEnabled(originalDsp);
                Nd4j.getAffinityManager().setDeviceForCurrentThread(originalDevice);
                SameDiffMemoryUtils.reclaimClosedGraphResources();
            }
        }
    }

    @Test
    public void testReusablePoolDoesNotDiscountLiveAllocationCap() {
        int device = Nd4j.getAffinityManager().getDeviceForCurrentThread();
        long originalLimit = Nd4j.getEnvironment().getDeviceLimit(device);
        NativeOps ops = NativeOpsHolder.getInstance().getDeviceNativeOps();
        assumeTrue(ops.isMemoryPoolEnabled(), "requires device memory pools");
        final long bytes = 8L * 1024 * 1024;
        try {
            // Return a real allocation to the pool, retaining physical reservation.
            try (INDArray seed = Nd4j.ones(DataType.FLOAT, 4 * 1024 * 1024)) {
                ops.dbSyncToSpecial(seed.data().opaqueBuffer());
                assertEquals(1.0, seed.getDouble(0), 0.0);
            }
            long limit = Nd4j.getEnvironment().getDeviceCounter(device) + 1024 * 1024;
            if (originalLimit > 0) limit = Math.min(limit, originalLimit);
            Nd4j.getEnvironment().setDeviceLimit(device, limit);
            long poolUsedBefore;
            try (LongPointer used = new LongPointer(1);
                 LongPointer reserved = new LongPointer(1)) {
                ops.getMemoryPoolStats(device, used, reserved);
                poolUsedBefore = used.get();
                assertTrue(reserved.get() - poolUsedBefore >= bytes,
                        "fixture must have physical pool credit available");
            }
            boolean threw = false;
            try (INDArray forbidden = Nd4j.create(DataType.FLOAT, bytes / Float.BYTES)) {
                ops.dbSyncToSpecial(forbidden.data().opaqueBuffer());
                int placedDevice = ops.dbDeviceId(forbidden.data().opaqueBuffer());
                long poolUsedAfter;
                try (LongPointer used = new LongPointer(1);
                     LongPointer reserved = new LongPointer(1)) {
                    ops.getMemoryPoolStats(device, used, reserved);
                    poolUsedAfter = used.get();
                }
                // On non-peer multi-GPU hosts, failover satisfies an over-cap request with
                // host-resident managed/pinned memory (logical deviceId stays `device`, zero VRAM
                // pool draw and zero MemoryCounter charge); on peer hosts it lands on another GPU.
                boolean failedOverOffCappedVram = placedDevice != device
                        || poolUsedAfter < poolUsedBefore + bytes / 2;
                assertTrue(failedOverOffCappedVram,
                        "free pool blocks must not satisfy an over-cap allocation from capped device "
                                + device + " VRAM (placedDevice=" + placedDevice
                                + ", poolUsedBefore=" + poolUsedBefore + ", poolUsedAfter=" + poolUsedAfter + ")");
            } catch (RuntimeException expectedWhenNoFailoverTarget) {
                threw = true;
            }
            assertTrue(threw || Nd4j.getEnvironment().getDeviceCounter(device) <= limit,
                    "free pool blocks must not bypass the live-byte device cap");
            assertTrue(Nd4j.getEnvironment().getDeviceCounter(device) <= limit);
        } finally {
            Nd4j.getEnvironment().setDeviceLimit(device, originalLimit);
            SameDiffMemoryUtils.reclaimClosedGraphResources();
        }
    }

    private static int countAssignedSlots(DynamicShapePlan plan, int deviceId) {
        int count = 0;
        for (var slot : plan.getSlots()) {
            if (slot.getTargetDeviceId() == deviceId) count++;
        }
        return count;
    }

    private static long poolAwareAvailableMemory(NativeOps nativeOps, int deviceId) {
        long cudaFree = nativeOps.getDeviceFreeMemory(deviceId);
        try (LongPointer used = new LongPointer(1);
             LongPointer reserved = new LongPointer(1)) {
            nativeOps.getMemoryPoolStats(deviceId, used, reserved);
            return cudaFree + Math.max(0L, reserved.get() - used.get());
        }
    }

    /**
     * Run {@code sd} once. {@code useStandardPath} executes through the standard
     * (non-DSP) path as the parity reference; otherwise DSP runs with automatic
     * multi-GPU placement. Returns a {@code dup()} of the output (avoids CUDA
     * view-staleness on the caller side). Saves and restores the DSP-enabled flag.
     */
    private static INDArray runOnce(SameDiff sd, INDArray x, boolean useStandardPath) {
        boolean prevDsp = InferenceSession.isDynamicShapePlanEnabled();
        // The single-GPU DSP mode (nd4j.dsp.singleGpu) was removed intentionally.
        // The reference run now executes through the standard non-DSP path, which
        // keeps the parity comparison meaningful without resurrecting that mode.
        InferenceSession.setDynamicShapePlanEnabled(!useStandardPath);
        try {
            Map<String, INDArray> res = sd.output(Collections.singletonMap("x", x), "out");
            // output(), unlike outputDirect(), returns an independently owned copy.
            // Close that copy after duplicating it so pool-retention checks measure
            // DSP migration storage rather than one leaked readback per invocation.
            try (INDArray output = res.get("out")) {
                return output.dup();
            }
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(prevDsp);
        }
    }

    private static void assertUsesEveryCudaDevice(SameDiff sd) {
        DynamicShapePlanExecutor executor = sd.getOrCreateSession().getDynamicShapePlanExecutor();
        assertNotNull(executor, "automatic multi-GPU run did not create a DSP executor");
        DynamicShapePlan plan = executor.getCurrentPlan();
        assertNotNull(plan, "automatic multi-GPU run did not retain its DSP plan");

        Set<Integer> assignedDevices = new HashSet<>();
        for (var slot : plan.getSlots()) {
            if (slot.getTargetDeviceId() >= 0) assignedDevices.add(slot.getTargetDeviceId());
        }
        int availableDevices = Nd4j.getAffinityManager().getNumberOfDevices();
        for (int device = 0; device < availableDevices; device++) {
            assertTrue(assignedDevices.contains(device),
                    "automatic DSP placement omitted CUDA device " + device + ": "
                            + plan.getDeviceAssignmentSummary());
        }
        assertEquals(availableDevices, plan.getNumDistinctDevices(),
                "DSP plan must report every available CUDA device");
    }

    // -----------------------------------------------------------------------
    // Test 1 — sharded first-pass correctness
    // -----------------------------------------------------------------------

    /**
     * Behavior 1 (correctness): a sharded plan must produce the same output as the
     * single-GPU plan.  Exercises cross-device input migration, secondary-device
     * constant replication, and output-back-migration end-to-end on a 6-layer MLP.
     */
    @Test
    public void testShardedMlpMatchesSingleGpu() {
        assumeTrue(Nd4j.getAffinityManager().getNumberOfDevices() > 1,
                "multi-GPU sharding requires >1 CUDA device");

        INDArray x = Nd4j.rand(DataType.FLOAT, 8, 64);
        SameDiff single  = buildMlp(64, 128, 6, 16, 12345L);
        SameDiff sharded = buildMlp(64, 128, 6, 16, 12345L);
        // This MLP's weights comfortably fit one device's real free memory, so
        // automatic placement is fit-aware and would otherwise keep it on one GPU.
        // Force the split explicitly to exercise the cross-device path this test
        // is named for.
        sharded.setForceMultiGpuSharding(true);

        double[][] javaReference = javaMlp(sharded, x, 6, false);
        INDArray ref = runOnce(single,  x.dup(), true);
        INDArray got = runOnce(sharded, x.dup(), false);
        assertUsesEveryCudaDevice(sharded);
        assertJavaMatrix(javaReference, got, 1e-4, "sharded MLP");

        assertArrayEquals(ref.shape(), got.shape(), "sharded output shape must match single-GPU");
        double maxDiff = ref.sub(got).amaxNumber().doubleValue();
        log.info("testShardedMlpMatchesSingleGpu: maxAbsDiff={}, refMaxAbs={}", maxDiff, ref.amaxNumber());
        assertFalse(got.isNaN().any(), "sharded output has NaN");
        assertTrue(got.equalsWithEps(ref, 1e-3),
                "sharded output must match single-GPU within 1e-3 (maxAbsDiff=" + maxDiff + ")");
    }

    // -----------------------------------------------------------------------
    // Test 2 — steady-state replay: same SameDiff instance, N iterations
    // -----------------------------------------------------------------------

    /**
     * Behavior 2 (steady-state replay): run the same sharded SameDiff instance
     * {@value #REPLAY_ITERATIONS} times with the same input shapes and assert every
     * iteration still matches the single-GPU reference within 1e-3.
     *
     * <p>The first few iterations are slot-by-slot warmup; later ones replay the
     * captured per-device CUDA graphs.  Regressions here indicate
     * capture→replay divergence, not just first-pass correctness.</p>
     */
    private static final int REPLAY_ITERATIONS = 10;

    @Test
    public void testRepeatedShardedExecutionMatchesSingleGpu() {
        assumeTrue(Nd4j.getAffinityManager().getNumberOfDevices() > 1,
                "multi-GPU sharding requires >1 CUDA device");

        INDArray x = Nd4j.rand(DataType.FLOAT, 8, 64);

        // Standard-path reference evaluated once — its output is stable.
        SameDiff single = buildMlp(64, 128, 6, 16, 42L);
        INDArray ref = runOnce(single, x.dup(), true);

        // ONE sharded instance reused across all iterations to exercise steady state.
        SameDiff sharded = buildMlp(64, 128, 6, 16, 42L);
        // Weights are trivially small relative to real device memory; force the split
        // so steady-state replay still exercises the cross-device capture/replay path.
        sharded.setForceMultiGpuSharding(true);
        double[][] javaReference = javaMlp(sharded, x, 6, false);

        boolean prevDsp   = InferenceSession.isDynamicShapePlanEnabled();
        InferenceSession.setDynamicShapePlanEnabled(true);
        try {
            for (int i = 0; i < REPLAY_ITERATIONS; i++) {
                Map<String, INDArray> res = sharded.output(Collections.singletonMap("x", x.dup()), "out");
                INDArray got = res.get("out").dup();
                assertUsesEveryCudaDevice(sharded);
                assertJavaMatrix(javaReference, got, 1e-4, "sharded MLP replay iteration=" + i);

                assertArrayEquals(ref.shape(), got.shape(),
                        "sharded output shape mismatch at iteration " + i);
                assertFalse(got.isNaN().any(),
                        "sharded output has NaN at iteration " + i);

                double maxDiff = ref.sub(got).amaxNumber().doubleValue();
                log.info("testRepeatedShardedExecutionMatchesSingleGpu iteration {}: maxAbsDiff={}", i, maxDiff);
                assertTrue(got.equalsWithEps(ref, 1e-3),
                        "sharded output diverged at iteration " + i
                                + " (maxAbsDiff=" + maxDiff + ")");
            }
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(prevDsp);
        }
    }

    /** A reused sharded plan must not retain the previous caller's stream/device. */
    @Test
    public void testShardedReplayWithAlternatingCallerDevice() {
        int deviceCount = Nd4j.getAffinityManager().getNumberOfDevices();
        assumeTrue(deviceCount > 1, "requires multiple devices");
        int originalDevice = Nd4j.getAffinityManager().getDeviceForCurrentThread();
        SameDiff single = null;
        SameDiff sharded = null;
        INDArray input = null;
        INDArray reference = null;
        boolean originalDsp = InferenceSession.isDynamicShapePlanEnabled();
        try {
            InferenceSession.setDynamicShapePlanEnabled(true);
            Nd4j.getAffinityManager().setDeviceForCurrentThread(0);
            input = Nd4j.rand(DataType.FLOAT, 8, 64);
            single = buildViewMlp(64, 128, 6, 16, 42L);
            reference = runOnce(single, input, true);
            sharded = buildViewMlp(64, 128, 6, 16, 42L);
            sharded.setGraphExecutionMode(GraphExecutionMode.TRITON);
            // Trivially small weights fit one device; force the split so alternating
            // caller-device replay still exercises cross-device execution.
            sharded.setForceMultiGpuSharding(true);
            double[][] javaReference = javaMlp(sharded, input, 6, true);
            for (int iteration = 0; iteration < REPLAY_ITERATIONS; iteration++) {
                int callerDevice = iteration % deviceCount;
                Nd4j.getAffinityManager().setDeviceForCurrentThread(callerDevice);
                Map<String, INDArray> result = sharded.output(Collections.singletonMap("x", input), "out");
                assertEquals(callerDevice, Nd4j.getAffinityManager().getDeviceForCurrentThread(),
                        "execution/readback changed caller device at iteration " + iteration);
                try (INDArray got = result.get("out").dup()) {
                    assertUsesEveryCudaDevice(sharded);
                    assertJavaMatrix(javaReference, got, 1e-4, "alternating caller iteration=" + iteration);
                    assertTrue(got.equalsWithEps(reference, 1e-3),
                            "alternating-device replay diverged at iteration " + iteration);
                }
            }
            DspPlanAssertions.assertNoCaptureFailures(sharded, "alternating caller device");
        } finally {
            try {
                if (sharded != null) sharded.close();
                if (single != null) single.close();
                SameDiffMemoryUtils.safeClose(reference);
                SameDiffMemoryUtils.safeClose(input);
            } finally {
                InferenceSession.setDynamicShapePlanEnabled(originalDsp);
                Nd4j.getAffinityManager().setDeviceForCurrentThread(originalDevice);
            }
        }
    }

    /** DspNativeOnlyCaptureTest#test78's vision encoder: reshape, rmsNorm, mmul, mean, reshape, identity. */
    private static SameDiff buildVisionEncoder(int dim, long seed) {
        Nd4j.getRandom().setSeed(seed);
        SameDiff sd = SameDiff.create();
        SDVariable patches = sd.placeHolder("x", DataType.FLOAT, 1, 4, dim);
        SDVariable weight = sd.var("w_enc", Nd4j.randn(DataType.FLOAT, dim, dim).muli(0.01f));
        SDVariable gamma = sd.var("gamma_enc", Nd4j.ones(DataType.FLOAT, dim));
        SDVariable normed = sd.nn().rmsNorm("enc_norm", sd.reshape("patch_flat", patches, 4, dim), gamma, 1e-5);
        SDVariable pooled = sd.mean("enc_pooled", sd.mmul("enc_out", normed, weight), 0);
        sd.identity("out", sd.reshape("enc_reshape", pooled, 1, 1, dim));
        return sd;
    }

    /**
     * The count-proportional split puts the encoder's last two ops (reshape, identity)
     * on device 1, so the plan output is a view produced on the secondary device while
     * the caller stays on device 0. DspNativeOnlyCaptureTest#test78 only gets this 4/2
     * split after earlier tests have filled the GPUs (budgets 6283/4293 MB). Capping
     * both devices at those budgets makes the split deterministic.
     */
    @ParameterizedTest(name = "viewOnlySecondaryBand mode={0}")
    @EnumSource(value = GraphExecutionMode.class, names = {"AUTO", "TRITON"})
    public void testViewOnlySecondaryBandReturnsOutputToCaller(GraphExecutionMode mode) {
        assumeTrue(Nd4j.getAffinityManager().getNumberOfDevices() == 2, "requires two devices");
        int originalDevice = Nd4j.getAffinityManager().getDeviceForCurrentThread();
        boolean originalDsp = InferenceSession.isDynamicShapePlanEnabled();
        long[] originalLimits = {Nd4j.getEnvironment().getDeviceLimit(0), Nd4j.getEnvironment().getDeviceLimit(1)};
        long[] budgetMb = {6283, 4293};
        SameDiff single = null;
        SameDiff sharded = null;
        List<INDArray> owned = new ArrayList<>();
        try {
            InferenceSession.setDynamicShapePlanEnabled(true);
            Nd4j.getAffinityManager().setDeviceForCurrentThread(0);
            single = buildVisionEncoder(64, 78L);
            sharded = buildVisionEncoder(64, 78L);
            sharded.setGraphExecutionMode(mode);
            // The encoder's real weights are tiny; even the capped per-device budgets
            // below comfortably fit one device under fit-aware automatic placement.
            // Force the split so this still reproduces the count-proportional
            // view-only-secondary-band scenario the test is named for.
            sharded.setForceMultiGpuSharding(true);
            for (int device = 0; device < 2; device++) {
                long limit = Nd4j.getEnvironment().getDeviceCounter(device) + budgetMb[device] * 1024 * 1024;
                if (originalLimits[device] > 0) limit = Math.min(limit, originalLimits[device]);
                Nd4j.getEnvironment().setDeviceLimit(device, limit);
            }
            for (int page = 0; page < 3; page++) {
                INDArray patches = Nd4j.randn(DataType.FLOAT, 1, 4, 64).muli(0.1f);
                owned.add(patches);
                INDArray expected = runOnce(single, patches, true);
                owned.add(expected);
                INDArray got = runOnce(sharded, patches, false);
                owned.add(got);
                assertTrue(got.equalsWithEps(expected, 1e-4),
                        "page " + page + " diverged from the standard path: expected " + expected + " got " + got);
            }
            DynamicShapePlan plan = sharded.getOrCreateSession().getDynamicShapePlanExecutor().getCurrentPlan();
            assertNotNull(plan, "the sharded run did not retain its DSP plan");
            assertEquals(2, countAssignedSlots(plan, 1),
                    "the view band must run on device 1: " + plan.getDeviceAssignmentSummary());
        } finally {
            try {
                if (sharded != null) sharded.close();
                if (single != null) single.close();
                for (INDArray array : owned) SameDiffMemoryUtils.safeClose(array);
            } finally {
                Nd4j.getEnvironment().setDeviceLimit(0, originalLimits[0]);
                Nd4j.getEnvironment().setDeviceLimit(1, originalLimits[1]);
                InferenceSession.setDynamicShapePlanEnabled(originalDsp);
                Nd4j.getAffinityManager().setDeviceForCurrentThread(originalDevice);
            }
        }
    }

    /** Exercise the native nested-plan entry, not only Java executor dispatch. */
    @Test
    public void testNativeDecodeAfterShardedJavaWarmup() {
        runNativeDecodeAfterShardedJavaWarmup(false);
    }

    @Test
    public void testNativeKvAttentionAfterShardedJavaWarmup() {
        runNativeDecodeAfterShardedJavaWarmup(true);
    }

    @Test
    public void testNativeFullPlanReentryFromForeignDevice() {
        runNativeDecodeAfterShardedJavaWarmup(true, true);
    }

    private void runNativeDecodeAfterShardedJavaWarmup(boolean withKvAttention) {
        runNativeDecodeAfterShardedJavaWarmup(withKvAttention, false);
    }

    private void runNativeDecodeAfterShardedJavaWarmup(boolean withKvAttention, boolean fullPlanReentry) {
        assumeTrue(Nd4j.getAffinityManager().getNumberOfDevices() == 2, "requires two devices");
        int originalDevice = Nd4j.getAffinityManager().getDeviceForCurrentThread();
        boolean originalDsp = InferenceSession.isDynamicShapePlanEnabled();
        SameDiff graph = null;
        java.util.List<INDArray> owned = new java.util.ArrayList<>();
        boolean originalAllocationLogging = Nd4j.getEnvironment().isLogNativeNDArrayCreation();
        try {
            if (Boolean.getBoolean("dsp.test.traceNativeLifetime")) {
                Nd4j.getEnvironment().setLogNativeNDArrayCreation(true);
            }
            InferenceSession.setDynamicShapePlanEnabled(true);
            Nd4j.getAffinityManager().setDeviceForCurrentThread(0);
            graph = SameDiff.create();
            graph.setGraphExecutionMode(GraphExecutionMode.TRITON);
            // The identity-weight graph below is trivially small relative to real
            // device memory; force the split so native decode/KV-attention/full-plan
            // re-entry after Java warmup still exercises the cross-device path.
            graph.setForceMultiGpuSharding(true);
            Map<String, INDArray> feeds = new java.util.LinkedHashMap<>();
            java.util.List<INDArray> kvArrays = new java.util.ArrayList<>();
            java.util.List<String> kvNames = new java.util.ArrayList<>();
            SDVariable cachePosition = null;
            if (withKvAttention) {
                cachePosition = graph.placeHolder("cache_position", DataType.LONG);
                INDArray position = Nd4j.scalar(DataType.LONG, 0);
                owned.add(position);
                feeds.put("cache_position", position);
            }
            SDVariable h = graph.placeHolder("embeddings", DataType.FLOAT, 1, 1, 16).reshape(1, 16);
            for (int layer = 0; layer < 6; layer++) {
                INDArray weights = Nd4j.eye(16).castTo(DataType.FLOAT);
                owned.add(weights);
                h = graph.nn.relu(graph.linalg.mmul(h, graph.constant("w" + layer, weights)), 0);
                if (withKvAttention) {
                    String keyName = "past_key_values." + layer + ".key";
                    String valueName = "past_key_values." + layer + ".value";
                    // Distinct sentinels make omitted, overrun and K/V-crossed writes visible.
                    INDArray key = Nd4j.create(DataType.HALF, 1, 8, 1, 16).assign(-23);
                    INDArray value = Nd4j.create(DataType.HALF, 1, 8, 1, 16).assign(31);
                    Collections.addAll(owned, key, value);
                    Collections.addAll(kvArrays, key, value);
                    Collections.addAll(kvNames, keyName, valueName);
                    feeds.put(keyName, key);
                    feeds.put(valueName, value);
                    SDVariable qkv = h.reshape(1, 1, 1, 16);
                    h = graph.nn.dotProductAttentionV2("attention" + layer, qkv, qkv, qkv, null, null,
                            graph.placeHolder(keyName, DataType.HALF, 1, 8, 1, 16),
                            graph.placeHolder(valueName, DataType.HALF, 1, 8, 1, 16),
                            cachePosition, null, 0.0, 0.0, false, false).reshape(1, 16);
                }
            }
            float[][] logitsWeights = new float[16][8];
            for (int row = 0; row < 16; row++) {
                for (int col = 0; col < 8; col++) logitsWeights[row][col] = (col + 1) / 16.0f;
            }
            INDArray projection = Nd4j.createFromArray(logitsWeights);
            owned.add(projection);
            graph.reshape("logits", graph.linalg.mmul(h, graph.constant("projection", projection)), 1, 1, 8);
            INDArray embeddings = Nd4j.ones(DataType.FLOAT, 1, 1, 16);
            INDArray table = Nd4j.ones(DataType.FLOAT, 8, 16);
            INDArray ids = Nd4j.zeros(DataType.LONG, 1, 1);
            INDArray mask = Nd4j.ones(DataType.FLOAT, 1, 8);
            INDArray positions = Nd4j.zeros(DataType.LONG, 1, 1);
            Collections.addAll(owned, embeddings, table, ids, mask, positions);
            feeds.put("embeddings", embeddings);

            // Independent scalar CPU contract for this fixture: h = ReLU(h W).
            // Every embedding-table row equals the initial input, so all historical
            // K/V rows at a given layer are identical. Scaled-dot-product softmax
            // weights sum to one; attention over its written prefix therefore returns
            // that same row, irrespective of the prefix length. No GPU attention,
            // matmul, activation, or sampling result participates in the reference.
            double[][] javaHidden = new double[][]{javaValues(embeddings)};
            for (double[] tableRow : javaMatrix(table)) {
                assertArrayEquals(javaHidden[0], tableRow, 0.0, "uniform decode embedding fixture");
            }
            List<double[]> javaKvRows = new ArrayList<>();
            for (int layer = 0; layer < 6; layer++) {
                javaHidden = javaMatmul(javaHidden, graph.getVariable("w" + layer).getArr());
                for (int col = 0; col < javaHidden[0].length; col++) {
                    javaHidden[0][col] = Math.max(0.0, javaHidden[0][col]);
                }
                javaKvRows.add(javaHidden[0].clone());
            }
            double[] javaLogits = javaMatmul(javaHidden, projection)[0];
            int javaToken = 0; // Greedy temperature=0, no penalties; ties select the first maximum.
            for (int token = 1; token < javaLogits.length; token++) {
                if (javaLogits[token] > javaLogits[javaToken]) javaToken = token;
            }
            List<double[]> initialKv = new ArrayList<>();
            for (INDArray cache : kvArrays) initialKv.add(javaValues(cache));

            for (int iteration = 0; iteration < 12; iteration++) {
                Map<String, INDArray> warmup = graph.output(feeds, "logits");
                INDArray logits = warmup.get("logits");
                assertEquals(DataType.FLOAT, logits.dataType(), "Java decode logits dtype");
                assertArrayEquals(new long[]{1, 1, javaLogits.length}, logits.shape(), "Java decode logits shape");
                assertArrayEquals(javaLogits, javaValues(logits), 1e-4,
                        "Java decode warmup CPU reference iteration=" + iteration);
                if (withKvAttention) {
                    float[] actual = warmup.get("logits").data().asFloat();
                    for (int token = 0; token < 8; token++) {
                        assertEquals(token + 1, actual[token], 1e-4,
                                "Java KV warmup iteration=" + iteration + " logit=" + token);
                    }
                }
            }
            for (int cache = 0; cache < kvArrays.size(); cache++) {
                assertJavaKv(kvArrays.get(cache), initialKv.get(cache), javaKvRows.get(cache / 2), 1,
                        "Java warmup " + kvNames.get(cache));
            }
            assertUsesEveryCudaDevice(graph);
            assertTrue(DspPlanAssertions.getTotalGraphReplays(graph) > 0, "warmup must reach graph replay");
            DynamicShapePlanExecutor executor = graph.getOrCreateSession().getDynamicShapePlanExecutor();
            String[] externalKeys = executor.getCurrentPlan().getExternalInputKeys();
            int embeddingIndex = java.util.Arrays.asList(externalKeys).indexOf("embeddings");
            assertTrue(embeddingIndex >= 0);
            int cachePositionIndex = java.util.Arrays.asList(externalKeys).indexOf("cache_position");
            int[] kvIndices = kvNames.stream().mapToInt(name -> java.util.Arrays.asList(externalKeys).indexOf(name)).toArray();
            for (int index : kvIndices) assertTrue(index >= 0, "KV input missing from native plan");
            if (withKvAttention) {
                assertTrue(cachePositionIndex >= 0);
                // Native decode consumes caller-staged step-0 inputs and publishes
                // positions only after each commit (GenerationPipeline stages
                // cache_position = prefill length before the handoff). The Java
                // warmup wrote row 0; the first native step must write row 1.
                feeds.get("cache_position").assign(1);
            }
            Nd4j.getAffinityManager().setDeviceForCurrentThread(1);
            if (fullPlanReentry) {
                // Enter the full native lifecycle directly, as executeSteadyState does
                // after invalidation. Do not let Java's executor choose the plan device.
                NativeOps nativeOps = NativeOpsHolder.getInstance().getDeviceNativeOps();
                int status = nativeOps.executeDynamicShapePlan(executor.getNativePlanHandle(),
                        executor.getCachedOpContext(), nativeOps.dspGetExecutionStream(executor.getNativePlanHandle()));
                assertEquals(0, status, "foreign-device full-plan reentry: " + nativeOps.lastErrorMessage());
                assertEquals(1, Nd4j.getAffinityManager().getDeviceForCurrentThread(),
                        "full-plan reentry must restore the caller device");
            }
            var decode = new org.nd4j.linalg.api.ops.impl.transforms.custom.AutoregressiveDecode(
                    embeddings, table, ids, mask, positions,
                    withKvAttention ? kvArrays.toArray(new INDArray[0]) : null,
                    executor.getNativePlanHandle(), executor.getCachedOpContext(),
                    externalKeys.length, 1, embeddingIndex, -1, -1, -1, -1, 0, -1, cachePositionIndex,
                    kvIndices, new int[0], 3, -1, kvArrays.size() / 2, 1, 0.0, 0, 0.0, 1.0,
                    Collections.emptySet());
            INDArray[] outputs = Nd4j.getExecutioner().exec(decode);
            Collections.addAll(owned, outputs);
            assertEquals(3, outputs[1].getLong(0), "native loop must execute all three steps");
            assertEquals(DataType.LONG, outputs[0].dataType(), "native greedy tokens dtype");
            for (int token = 0; token < 3; token++) {
                assertEquals(7, outputs[0].getLong(token), "wrong token at native step " + token);
                assertEquals(javaToken, outputs[0].getLong(token),
                        "native device greedy token must match Java logits at step " + token);
            }
            for (int cache = 0; cache < kvArrays.size(); cache++) {
                // One prefill row plus three native steps: every row [0,4) must be
                // written, and [4,8) must retain its original sentinel exactly.
                assertJavaKv(kvArrays.get(cache), initialKv.get(cache), javaKvRows.get(cache / 2), 4,
                        "native decode " + kvNames.get(cache));
            }

            // Steady state, measured on further calls after the first one captured
            // everything on the foreign device (no capture-time work counts). Two calls
            // of different length separate per-call work from per-step work: their
            // difference is exactly the extra step's cost.
            //  - host waits: exactly ONE per step (the sampled-token readback) plus one
            //    per call (the pinned snapshot drain before the pinned buffers are
            //    freed). Cross-device migration, result delivery, staging and
            //    drifted-input refresh are event-ordered on the streams.
            //  - KV traffic: a steady step adds NO REBOUND staging copy, NO REBOUND
            //    write-back, NO state copy-in and NO state write-back. The KV storage is
            //    address-stable (the captured/refreshed addresses stay current) and is
            //    homed on the device whose segments write it, so no replica round trip.
            NativeOps statsOps = NativeOpsHolder.getInstance().getDeviceNativeOps();
            Pointer planHandle = executor.getNativePlanHandle();
            final int expectedToken = javaToken;
            IntFunction<INDArray[]> steadyDecode = steps -> {
                var decodeCall = new org.nd4j.linalg.api.ops.impl.transforms.custom.AutoregressiveDecode(
                        embeddings, table, ids, mask, positions,
                        withKvAttention ? kvArrays.toArray(new INDArray[0]) : null,
                        planHandle, executor.getCachedOpContext(),
                        externalKeys.length, 1, embeddingIndex, -1, -1, -1, -1, 0, -1, cachePositionIndex,
                        kvIndices, new int[0], steps, -1, kvArrays.size() / 2, 1, 0.0, 0, 0.0, 1.0,
                        Collections.emptySet());
                INDArray[] steadyOutputs = Nd4j.getExecutioner().exec(decodeCall);
                Collections.addAll(owned, steadyOutputs);
                assertEquals(steps, steadyOutputs[1].getLong(0),
                        "steady native loop must execute all " + steps + " steps");
                for (int token = 0; token < steps; token++) {
                    assertEquals(expectedToken, steadyOutputs[0].getLong(token),
                            "steady native greedy token must match Java logits at step " + token);
                }
                return steadyOutputs;
            };
            final int shortSteps = 1;
            final int longSteps = 2;
            Map<String, Long> beforeShort = planCounters(statsOps, planHandle);
            steadyDecode.apply(shortSteps);
            Map<String, Long> afterShort = planCounters(statsOps, planHandle);
            steadyDecode.apply(longSteps);
            Map<String, Long> afterLong = planCounters(statsOps, planHandle);
            String steadyStats = "stats beforeShort=" + beforeShort + " afterShort=" + afterShort
                    + " afterLong=[" + statsOps.getPlanCaptureStats(planHandle) + "]";
            assertEquals(shortSteps + 1L, delta(beforeShort, afterShort, "hostWaits"),
                    "steady-state sharded decode must take exactly one host wait per step (+1 final "
                            + "drain per call); " + steadyStats);
            assertEquals(longSteps + 1L, delta(afterShort, afterLong, "hostWaits"),
                    "steady-state sharded decode must take exactly one host wait per step (+1 final "
                            + "drain per call); " + steadyStats);
            // The KV state is homed on the device that consumes it (its owning shard),
            // so a steady step also writes NO replica back to a foreign home.
            for (String transfer : new String[]{"reboundCopies", "reboundCopyBytes", "reboundWritebacks",
                    "reboundWritebackBytes", "stateCopies", "stateCopyBytes",
                    "stateWritebacks", "stateWritebackBytes"}) {
                long perStep = delta(afterShort, afterLong, transfer) - delta(beforeShort, afterShort, transfer);
                assertEquals(0L, perStep, "a steady decode step must add no KV " + transfer
                        + " (no avoidable per-step KV copy); " + steadyStats);
            }
            DspPlanAssertions.assertNoCaptureFailures(graph, "native decode handoff");
        } finally {
            try {
                if (graph != null) graph.close();
                for (INDArray array : owned) SameDiffMemoryUtils.safeClose(array);
            } finally {
                Nd4j.getEnvironment().setLogNativeNDArrayCreation(originalAllocationLogging);
                InferenceSession.setDynamicShapePlanEnabled(originalDsp);
                Nd4j.getAffinityManager().setDeviceForCurrentThread(originalDevice);
            }
        }
    }

    /** Integer {@code key=value} counters of getPlanCaptureStats ('|' or space separated). */
    private static Map<String, Long> planCounters(NativeOps nativeOps, Pointer planHandle) {
        String stats = nativeOps.getPlanCaptureStats(planHandle);
        assertNotNull(stats, "getPlanCaptureStats returned null");
        Map<String, Long> counters = new LinkedHashMap<>();
        for (String token : stats.trim().split("[|\\s]+")) {
            int separator = token.indexOf('=');
            if (separator <= 0) continue;
            String value = token.substring(separator + 1);
            if (value.matches("[0-9]+")) counters.put(token.substring(0, separator), Long.parseLong(value));
        }
        for (String required : new String[]{"hostWaits", "reboundCopies", "reboundCopyBytes",
                "reboundWritebacks", "reboundWritebackBytes", "stateCopies", "stateCopyBytes",
                "stateWritebacks", "stateWritebackBytes"}) {
            assertTrue(counters.containsKey(required),
                    "getPlanCaptureStats does not expose " + required + "=: " + stats);
        }
        return counters;
    }

    private static long delta(Map<String, Long> before, Map<String, Long> after, String counter) {
        return after.get(counter) - before.get(counter);
    }

    // -----------------------------------------------------------------------
    // Test 3 — cross-device output back-migration
    // -----------------------------------------------------------------------

    /**
     * Behavior 3 (cross-device back-migration): a minimal 2-layer graph is executed
     * with sharding ON so the last segment may run on the secondary device; the output
     * must be migrated back to device 0 before Java reads it.  Verifies that the
     * back-migration path preserves values accurately (tol 1e-4, tighter than the
     * 6-layer MLP because the graph is tiny and accumulates less FP rounding).
     *
     * <p>This 2-layer graph's weights are trivially small relative to any real
     * device's free memory, so automatic placement is fit-aware and would otherwise
     * keep it on one GPU. {@code sharded.setForceMultiGpuSharding(true)} opts back
     * into DSP's proportional split so the back-migration path is deterministically
     * exercised rather than left to chance.</p>
     */
    @Test
    public void testCrossDeviceTransferPreservesValues() {
        assumeTrue(Nd4j.getAffinityManager().getNumberOfDevices() > 1,
                "multi-GPU sharding requires >1 CUDA device");

        final long seed = 7777L;
        // Small input — 4 rows × 32 features keeps the test fast.
        INDArray x = Nd4j.rand(DataType.FLOAT, 4, 32);

        SameDiff single  = buildMlp(32, 64, 2, 8, seed);
        SameDiff sharded = buildMlp(32, 64, 2, 8, seed);
        sharded.setForceMultiGpuSharding(true);

        double[][] javaReference = javaMlp(sharded, x, 2, false);
        INDArray ref = runOnce(single,  x.dup(), true);
        INDArray got = runOnce(sharded, x.dup(), false);
        assertUsesEveryCudaDevice(sharded);
        assertJavaMatrix(javaReference, got, 1e-4, "cross-device transfer");

        assertArrayEquals(ref.shape(), got.shape(),
                "cross-device: output shape must match single-GPU");
        assertFalse(got.isNaN().any(),     "cross-device output has NaN");
        assertFalse(got.isInfinite().any(), "cross-device output has Inf");

        double maxDiff = ref.sub(got).amaxNumber().doubleValue();
        log.info("testCrossDeviceTransferPreservesValues: maxAbsDiff={} "
                + "(0 = same device, >0 = migration path exercised)", maxDiff);
        assertTrue(got.equalsWithEps(ref, 1e-4),
                "cross-device output must match single-GPU within 1e-4 (maxAbsDiff=" + maxDiff + ")");
    }

    // -----------------------------------------------------------------------
    // Test 4 — no NaN/Inf across multiple batch sizes (parameterized)
    // -----------------------------------------------------------------------

    /** Batch sizes swept by {@link #testShardedMlpNoNaNAcrossShapes(int)}. */
    static Stream<Integer> batchSizes() {
        return Stream.of(4, 8, 16);
    }

    /**
     * Behavior 4 (multi-shape stability): run the sharded 6-layer MLP at several batch
     * sizes and assert no NaN/Inf and that the output shape and values match the
     * single-GPU reference within 1e-3.
     *
     * <p>Each batch size drives a distinct shape-keyed plan entry in the DSP plan cache.
     * Regressions here typically indicate per-device plan-keying bugs or workspace
     * sizing that depends on a hardcoded batch dimension.</p>
     */
    @ParameterizedTest
    @MethodSource("batchSizes")
    public void testShardedMlpNoNaNAcrossShapes(int batch) {
        assumeTrue(Nd4j.getAffinityManager().getNumberOfDevices() > 1,
                "multi-GPU sharding requires >1 CUDA device");

        INDArray x = Nd4j.rand(DataType.FLOAT, batch, 64);

        SameDiff single  = buildMlp(64, 128, 6, 16, 55555L);
        SameDiff sharded = buildMlp(64, 128, 6, 16, 55555L);
        sharded.setForceMultiGpuSharding(true);

        double[][] javaReference = javaMlp(sharded, x, 6, false);
        INDArray ref = runOnce(single,  x.dup(), true);
        INDArray got = runOnce(sharded, x.dup(), false);
        assertUsesEveryCudaDevice(sharded);
        assertJavaMatrix(javaReference, got, 1e-4, "sharded MLP batch=" + batch);

        assertArrayEquals(new long[]{batch, 16}, got.shape(),
                "unexpected output shape for batch=" + batch);
        assertFalse(got.isNaN().any(),
                "NaN in sharded output for batch=" + batch);
        assertFalse(got.isInfinite().any(),
                "Inf in sharded output for batch=" + batch);

        double maxDiff = ref.sub(got).amaxNumber().doubleValue();
        log.info("testShardedMlpNoNaNAcrossShapes batch={}: maxAbsDiff={}", batch, maxDiff);
        assertTrue(got.equalsWithEps(ref, 1e-3),
                "sharded output diverged from single-GPU for batch=" + batch
                        + " (maxAbsDiff=" + maxDiff + ")");
    }

    // -----------------------------------------------------------------------
    // Test 6 — VIEW ops across the device boundary (aliasing lifetime)
    // -----------------------------------------------------------------------

    /**
     * A tanh MLP with a transpose/transpose-back (view-capable) op after every layer.
     * When a view op lands at a device-segment boundary it reads a cross-segment input,
     * which the sharded executor migrates to the consuming device as a per-segment copy.
     * A view aliases its input's DataBuffer — so if that migrated copy is freed at segment
     * cleanup while the view output still references it, the alias dangles (garbage / crash),
     * and on captured replay the baked buffer address is stale.
     */
    private static SameDiff buildViewMlp(int inDim, int hidden, int layers, int outDim, long seed) {
        Nd4j.getRandom().setSeed(seed);
        SameDiff sd = SameDiff.create();
        SDVariable h = sd.placeHolder("x", DataType.FLOAT, -1, inDim);
        int dim = inDim;
        for (int l = 0; l < layers; l++) {
            SDVariable w = sd.var("w" + l, Nd4j.rand(DataType.FLOAT, dim, hidden).muli(0.1));
            SDVariable b = sd.var("b" + l, Nd4j.rand(DataType.FLOAT, hidden).muli(0.01));
            h = sd.math().tanh(h.mmul(w).add(b));
            // View-capable ops: transpose then transpose back. Each permute shares its
            // input's DataBuffer (a view), so it exercises the alias-of-migrated-input path.
            SDVariable ht = sd.permute("ht" + l, h, 1, 0);   // [B,H] -> [H,B] (view)
            h = sd.permute("hb" + l, ht, 1, 0);              // [H,B] -> [B,H] (view of view)
            dim = hidden;
        }
        SDVariable wo = sd.var("wo", Nd4j.rand(DataType.FLOAT, dim, outDim).muli(0.1));
        // Make the PLAN OUTPUT itself a view (permute of the final matmul). This exercises
        // output-view materialization + device-N -> device-0 output back-migration of a view
        // in the sharded path, on top of the interior cross-segment view aliasing above.
        SDVariable out = sd.permute("out", h.mmul(wo), 1, 0);  // [B,outDim] -> [outDim,B] (view output)
        return sd;
    }

    /**
     * Behavior 6: a sharded model containing view-capable ops (transpose) at layer
     * boundaries must match the standard-path reference across {@value #REPLAY_ITERATIONS}
     * iterations — i.e. a view aliasing a cross-device migrated input must not dangle
     * after per-segment migration cleanup, in either slot-by-slot warmup or captured replay.
     */
    @Test
    public void testRepeatedShardedViewOpsMatchSingleGpu() {
        assumeTrue(Nd4j.getAffinityManager().getNumberOfDevices() > 1,
                "multi-GPU sharding requires >1 CUDA device");

        INDArray x = Nd4j.rand(DataType.FLOAT, 8, 64);

        SameDiff single = buildViewMlp(64, 128, 6, 16, 7L);
        INDArray ref = runOnce(single, x.dup(), true);

        SameDiff sharded = buildViewMlp(64, 128, 6, 16, 7L);
        sharded.setForceMultiGpuSharding(true);
        double[][] javaReference = javaMlp(sharded, x, 6, true);

        boolean prevDsp  = InferenceSession.isDynamicShapePlanEnabled();
        InferenceSession.setDynamicShapePlanEnabled(true);
        try {
            for (int i = 0; i < REPLAY_ITERATIONS; i++) {
                Map<String, INDArray> res = sharded.output(Collections.singletonMap("x", x.dup()), "out");
                INDArray got = res.get("out").dup();
                assertUsesEveryCudaDevice(sharded);
                assertJavaMatrix(javaReference, got, 1e-4, "sharded view replay iteration=" + i);

                assertArrayEquals(ref.shape(), got.shape(),
                        "sharded view-op output shape mismatch at iteration " + i);
                assertFalse(got.isNaN().any(),
                        "sharded view-op output has NaN at iteration " + i);
                double maxDiff = ref.sub(got).amaxNumber().doubleValue();
                log.info("testRepeatedShardedViewOpsMatchSingleGpu iteration {}: maxAbsDiff={}", i, maxDiff);
                assertTrue(got.equalsWithEps(ref, 1e-3),
                        "sharded view-op output diverged at iteration " + i
                                + " (maxAbsDiff=" + maxDiff + ")");
            }
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(prevDsp);
        }
    }

    /** Behavior 7: automatic placement must exercise a non-P2P view boundary correctly. */
    @Test
    public void testAutomaticShardedViewInputBoundary() {
        assumeTrue(Nd4j.getAffinityManager().getNumberOfDevices() > 1,
                "multi-GPU sharding requires >1 CUDA device");

        INDArray x = Nd4j.rand(DataType.FLOAT, 8, 64);
        SameDiff single = buildViewMlp(64, 128, 6, 16, 99L);
        SameDiff sharded = buildViewMlp(64, 128, 6, 16, 99L);
        sharded.setForceMultiGpuSharding(true);
        double[][] javaReference = javaMlp(sharded, x, 6, true);
        INDArray ref = runOnce(single, x.dup(), true);
        INDArray got = runOnce(sharded, x.dup(), false);

        assertUsesEveryCudaDevice(sharded);
        assertJavaMatrix(javaReference, got, 1e-4, "automatic sharded view boundary");
        assertArrayEquals(ref.shape(), got.shape(), "automatic sharded output shape mismatch");
        assertFalse(got.isNaN().any(), "automatic sharded output has NaN");
        double maxDiff = ref.sub(got).amaxNumber().doubleValue();
        assertTrue(got.equalsWithEps(ref, 1e-3),
                "automatic sharded view output diverged (maxAbsDiff=" + maxDiff + ")");
    }

    /**
     * Functional execution must retire migrated external weights, not pin a fresh
     * replica until plan teardown on every invocation. Each weight is 256 KiB,
     * larger than the 64 KiB steady-state allowance, so even one retained replica
     * per call cannot hide behind the allowance. No captured CUDA addresses are used.
     *
     * <p>CUDA pool used bytes are physical allocations (including deferred pinned
     * frees), unlike MemoryCounter. Reserved bytes include reusable cache capacity
     * and are logged, not asserted. Run this test in the serialized GPU lane.</p>
     */
    @Test
    public void testFunctionalShardedExternalWeightsPoolPlateaus() {
        int deviceCount = Nd4j.getAffinityManager().getNumberOfDevices();
        assumeTrue(deviceCount == 2, "bounded regression requires two devices");
        NativeOps nativeOps = NativeOpsHolder.getInstance().getDeviceNativeOps();
        assumeTrue(nativeOps.isMemoryPoolEnabled(), "physical retention check requires device memory pools");

        final long allowance = 64L * 1024 * 1024;
        final long plateauSlack = 64L * 1024;
        final int warmupLast = 4;
        int originalDevice = Nd4j.getAffinityManager().getDeviceForCurrentThread();
        boolean originalDsp = InferenceSession.isDynamicShapePlanEnabled();
        long[] originalLimits = new long[deviceCount];
        long[] limits = new long[deviceCount];
        long[] plateau = new long[deviceCount];
        for (int device = 0; device < deviceCount; device++) {
            originalLimits[device] = Nd4j.getEnvironment().getDeviceLimit(device);
            assumeTrue(poolAwareAvailableMemory(nativeOps, device) >= allowance,
                    "insufficient memory for 64 MiB allowance on device " + device);
        }

        SameDiff sharded = null;
        INDArray x = null;
        try {
            Nd4j.getAffinityManager().setDeviceForCurrentThread(0);
            InferenceSession.setDynamicShapePlanEnabled(true);
            for (int device = 0; device < deviceCount; device++) {
                limits[device] = Nd4j.getEnvironment().getDeviceCounter(device) + allowance;
                Nd4j.getEnvironment().setDeviceLimit(device, limits[device]);
            }
            sharded = SameDiff.create();
            sharded.setGraphExecutionMode(GraphExecutionMode.EMULATED_REPLAY);
            // The 8 migration weights total ~2MB, trivially small next to the 64MB
            // per-device allowance below; force the split so this plateau check still
            // exercises real cross-device external-weight migration.
            sharded.setForceMultiGpuSharding(true);
            SDVariable h = sharded.placeHolder("x", DataType.FLOAT, 2, 256);
            // VARIABLE, not CONSTANT: these primary-device weights become
            // SOURCE_VARIABLE external inputs to secondary-device segments.
            for (int layer = 0; layer < 8; layer++) {
                SDVariable weight = sharded.var("migrationWeight" + layer,
                        Nd4j.create(DataType.FLOAT, 256, 256).assign(1.0 / 256));
                h = sharded.math().tanh(h.mmul(weight));
            }
            h.rename("out");
            x = Nd4j.create(DataType.FLOAT, 2, 256);
            for (int iteration = 0; iteration < REPLAY_ITERATIONS; iteration++) {
                // Changing values catches stale external-input publication while
                // retaining shapes and caller allocations for a clean pool sample.
                double expected = 0.125 + iteration * 0.03125;
                x.assign(expected);
                for (int layer = 0; layer < 8; layer++) expected = Math.tanh(expected);
                try (INDArray got = runOnce(sharded, x, false)) {
                    assertUsesEveryCudaDevice(sharded);
                    assertEquals(DataType.FLOAT, got.dataType());
                    assertArrayEquals(new long[]{2, 256}, got.shape());
                    // Bulk host read avoids allocating comparison temporaries in
                    // the device pool we are measuring.
                    for (float value : got.data().asFloat()) {
                        assertTrue(Float.isFinite(value), "non-finite output at " + iteration);
                        assertEquals(expected, value, 1e-5, "parity at iteration " + iteration);
                    }
                }
                assertEquals(0, Nd4j.getAffinityManager().getDeviceForCurrentThread(),
                        "functional sharding must restore caller device");
                if (iteration >= warmupLast) {
                    DspPlanAssertions.assertPhaseReached(sharded, PlanPhase.SHAPES_FROZEN,
                            "pool sample must exercise frozen input pinning");
                    DspPlanAssertions.assertAllCapturableSegmentsReachedPhase(
                            sharded, ExecutionPhase.REPLAYING, "functional sharded pool sample");
                    assertTrue(DspPlanAssertions.getTotalGraphReplays(sharded) > 0,
                            "must execute the published functional program");
                }
                Nd4j.getExecutioner().commit();
                for (int device = 0; device < deviceCount; device++) {
                    // Drains pending cudaFreeAsync streams before querying used
                    // bytes. Trimming cannot free a live graph-baked pinned block.
                    nativeOps.trimMemoryPool(device);
                    try (LongPointer used = new LongPointer(1);
                         LongPointer reserved = new LongPointer(1)) {
                        nativeOps.getMemoryPoolStats(device, used, reserved);
                        assertTrue(used.get() > 0, "pool stats unavailable on device " + device);
                        log.info("Functional migration iteration={} device={} poolUsed={} poolReserved={}",
                                iteration, device, used.get(), reserved.get());
                        if (iteration == warmupLast) plateau[device] = used.get();
                        if (iteration > warmupLast) {
                            assertTrue(used.get() <= plateau[device] + plateauSlack,
                                    "retained migration allocation on device " + device
                                            + " iteration=" + iteration + " baseline=" + plateau[device]
                                            + " used=" + used.get());
                        }
                    }
                    assertTrue(Nd4j.getEnvironment().getDeviceCounter(device) <= limits[device],
                            "device " + device + " exceeded bounded allowance");
                }
                assertEquals(0, nativeOps.lastErrorCode(), "native error at iteration " + iteration);
            }
            DspPlanAssertions.assertNoCaptureFailures(sharded, "functional migration regression");
        } finally {
            try {
                if (sharded != null) sharded.close();
            } finally {
                try {
                    SameDiffMemoryUtils.safeClose(x);
                    Nd4j.getExecutioner().commit();
                    for (int device = 0; device < deviceCount; device++) nativeOps.trimMemoryPool(device);
                } finally {
                    for (int device = 0; device < deviceCount; device++) {
                        Nd4j.getEnvironment().setDeviceLimit(device, originalLimits[device]);
                    }
                    InferenceSession.setDynamicShapePlanEnabled(originalDsp);
                    Nd4j.getAffinityManager().setDeviceForCurrentThread(originalDevice);
                }
            }
        }
    }

    /**
     * Mutable migration storage must be bounded independently of Java GC. Force both
     * placeholders to be consumed on BOTH GPUs: Java copies device-1 inputs to the primary,
     * and native pre-replay can move those very DataBuffers back to the secondary.
     * Exercise FLOAT GDN-size (1 MiB) and HALF KV-size (640 KiB) inputs, A/B/A shape leases,
     * an offset/stepped input, and ordinary/direct output interleaving without changing caps.
     */
    @Test
    public void testMutableShardedInputReplicasAreFreshAndPoolPlateaus() {
        assumeTrue(Nd4j.getAffinityManager().getNumberOfDevices() == 2, "requires two real devices");
        NativeOps nativeOps = NativeOpsHolder.getInstance().getDeviceNativeOps();
        assumeTrue(nativeOps.isMemoryPoolEnabled(), "requires physical used-pool accounting");
        final int gdnWidth = 262144;
        final int kvWidth = 327680;
        final int warmupCalls = 18; // six executions of each shape/layout before measuring
        final long slack = 256L * 1024; // smaller than either single leaked migration buffer
        int originalDevice = Nd4j.getAffinityManager().getDeviceForCurrentThread();
        boolean originalDsp = InferenceSession.isDynamicShapePlanEnabled();
        List<INDArray> callerRoots = new ArrayList<>();
        INDArray[] gdnInputs = new INDArray[3];
        INDArray[] kvInputs = new INDArray[3];
        SameDiff sd = null;
        try {
            InferenceSession.setDynamicShapePlanEnabled(true);
            Nd4j.getAffinityManager().setDeviceForCurrentThread(0);
            sd = SameDiff.create();
            SDVariable gdn = sd.placeHolder("mutableGdn", DataType.FLOAT, -1, gdnWidth);
            SDVariable kv = sd.placeHolder("mutableKv", DataType.HALF, -1, kvWidth);
            gdn.add("gdnPrimary", 1.0).add("gdnOut", gdn);
            kv.add("kvPrimary", 1.0).add("kvOut", kv);
            DynamicShapePlan plan = sd.compileDynamicShapePlan("gdnOut", "kvOut");
            plan.assignDevices(Map.of(0, 1L, 1, 1L));
            for (var slot : plan.getSlots()) {
                boolean primary = Arrays.asList(slot.getOutputVarNames()).contains("gdnPrimary")
                        || Arrays.asList(slot.getOutputVarNames()).contains("kvPrimary");
                slot.setTargetDeviceId(primary ? 0 : 1);
            }
            sd.compileNativeDynamicShapePlan("gdnOut", "kvOut");
            for (String input : new String[]{"mutableGdn", "mutableKv"}) {
                Set<Integer> consumers = new HashSet<>();
                for (var slot : plan.getSlots()) {
                    if (Arrays.asList(slot.getInputVarNames()).contains(input)) {
                        consumers.add(slot.getTargetDeviceId());
                    }
                }
                assertEquals(Set.of(0, 1), consumers, "must exercise primary migration and secondary use: " + input);
            }

            // Establish the execution device from primary-resident caller inputs, not a
            // private executor field or a forced execution mode. DSP advances normally.
            INDArray primeGdn = Nd4j.create(DataType.FLOAT, 1, gdnWidth).assign(0.0);
            INDArray primeKv = Nd4j.create(DataType.HALF, 1, kvWidth).assign(0.0);
            callerRoots.add(primeGdn);
            callerRoots.add(primeKv);
            Map<String, INDArray> primed = sd.output(Map.of("mutableGdn", primeGdn, "mutableKv", primeKv),
                    "gdnOut", "kvOut");
            for (INDArray value : primed.values()) SameDiffMemoryUtils.safeClose(value);

            Nd4j.getAffinityManager().setDeviceForCurrentThread(1);
            for (int scenario = 0; scenario < 3; scenario++) {
                int rows = scenario == 1 ? 2 : 1;
                if (scenario == 2) {
                    INDArray gdnRoot = Nd4j.create(DataType.FLOAT, 3, 2L * gdnWidth + 1).assign(-123.0);
                    INDArray kvRoot = Nd4j.create(DataType.HALF, 3, 2L * kvWidth + 1).assign(-123.0);
                    callerRoots.add(gdnRoot);
                    callerRoots.add(kvRoot);
                    gdnInputs[scenario] = gdnRoot.get(NDArrayIndex.interval(1, 2),
                            NDArrayIndex.interval(1, 2, 2L * gdnWidth + 1));
                    kvInputs[scenario] = kvRoot.get(NDArrayIndex.interval(1, 2),
                            NDArrayIndex.interval(1, 2, 2L * kvWidth + 1));
                    assertTrue(gdnInputs[scenario].isView());
                    assertTrue(gdnInputs[scenario].offset() > 0);
                } else {
                    char order = scenario == 1 ? 'f' : 'c';
                    gdnInputs[scenario] = Nd4j.createUninitialized(DataType.FLOAT,
                            new long[]{rows, gdnWidth}, order);
                    kvInputs[scenario] = Nd4j.createUninitialized(DataType.HALF,
                            new long[]{rows, kvWidth}, order);
                    callerRoots.add(gdnInputs[scenario]);
                    callerRoots.add(kvInputs[scenario]);
                }
                assertEquals(1, nativeOps.dbDeviceId(gdnInputs[scenario].data().opaqueBuffer()));
                assertEquals(1, nativeOps.dbDeviceId(kvInputs[scenario].data().opaqueBuffer()));
            }

            long[] plateau = new long[2];
            Map<Long, INDArray[]> ownersByLease = new LinkedHashMap<>();
            boolean sawPrimaryReplica = false;
            // Finish warmup with the largest Java readback cache, after every
            // native shape lease is resident. A smaller final cache understates
            // the steady-state peak when the two-row lease is revisited.
            int[] scenarioOrder = {0, 2, 1};
            for (int iteration = 0; iteration < 42; iteration++) {
                int scenario = scenarioOrder[(iteration / 6) % scenarioOrder.length];
                INDArray gdnInput = gdnInputs[scenario];
                INDArray kvInput = kvInputs[scenario];
                double value = 0.125 * (iteration + 1); // exactly representable in HALF
                gdnInput.assign(value);
                kvInput.assign(value + 0.5);
                gdnInput.putScalar(new long[]{gdnInput.size(0) - 1, gdnWidth - 1}, value + 0.25);
                kvInput.putScalar(new long[]{kvInput.size(0) - 1, kvWidth - 1}, value + 0.75);
                // The last producer is a device kernel on device 1. Do not read
                // the host or commit between it and DSP's migration/packing path.
                Nd4j.getAffinityManager().setDeviceForCurrentThread(1);
                gdnInput.addi(0.125);
                kvInput.addi(0.125);
                Map<String, INDArray> inputs = Map.of("mutableGdn", gdnInput, "mutableKv", kvInput);
                boolean direct = iteration % 4 != 0;
                Map<String, INDArray> result = direct ? sd.outputDirect(inputs, "gdnOut", "kvOut")
                        : sd.output(inputs, "gdnOut", "kvOut");
                try {
                    assertMutableMigrationValues(result.get("gdnOut"), gdnInput.shape(), DataType.FLOAT,
                            2 * value + 1.25, iteration);
                    assertMutableMigrationValues(result.get("kvOut"), kvInput.shape(), DataType.HALF,
                            2 * value + 2.25, iteration);
                } catch (AssertionError failure) {
                    try {
                        snapshotMutableKvFailure(sd, plan, kvInput, iteration);
                    } catch (Throwable diagnosticFailure) {
                        failure.addSuppressed(diagnosticFailure);
                    }
                    throw failure;
                }
                if (!direct) {
                    // output() owns independent copies; outputDirect() borrows its cached arrays.
                    for (INDArray output : result.values()) SameDiffMemoryUtils.safeClose(output);
                }
                DynamicShapePlanExecutor executor = sd.getOrCreateSession().getDynamicShapePlanExecutor();
                INDArray[] installed = executor.getExternalInputsSnapshot();
                long handleAddress = executor.getNativePlanHandle().address();
                Map<Long, INDArray[]> retainedByHandle = retainedExternalInputsByPlanHandle(executor);
                INDArray[] retained = retainedByHandle.get(handleAddress);
                assertNotNull(retained, "Successful execution must publish its retained input owners");
                assertEquals(installed.length, retained.length);
                for (int index = 0; index < installed.length; index++) {
                    assertSame(installed[index], retained[index],
                            "Retained snapshot still names a pre-migration source: iteration=" + iteration
                                    + " input=" + index);
                }
                INDArray[] previous = ownersByLease.putIfAbsent(handleAddress, installed);
                for (String name : inputs.keySet()) {
                    int index = Arrays.asList(plan.getExternalInputKeys()).indexOf(name);
                    assertNotSame(inputs.get(name), installed[index], "caller buffer must not become the owned replica");
                    sawPrimaryReplica |= nativeOps.dbDeviceId(installed[index].data().opaqueBuffer()) == 0;
                    if (previous != null) assertSame(previous[index], installed[index],
                            "mutable replica changed for the same lease/input at iteration " + iteration);
                    assertFalse(inputs.get(name).wasClosed(), "caller array closed: " + name);
                    assertFalse(inputs.get(name).data().wasClosed(), "caller buffer closed: " + name);
                }
                if (iteration >= warmupCalls) {
                    DspPlanAssertions.assertPhaseReached(sd, PlanPhase.SHAPES_FROZEN, "mutable migration plateau");
                    assertTrue(DspPlanAssertions.getTotalGraphReplays(sd) > 0, "must exercise replay");
                }
                Nd4j.getExecutioner().commit();
                for (int device = 0; device < 2; device++) {
                    nativeOps.trimMemoryPool(device); // drain deferred frees; never GC
                    try (LongPointer used = new LongPointer(1); LongPointer reserved = new LongPointer(1)) {
                        nativeOps.getMemoryPoolStats(device, used, reserved);
                        assertTrue(used.get() > 0, "pool stats unavailable: " + device);
                        if (iteration < warmupCalls && iteration % 6 == 5) {
                            plateau[device] = Math.max(plateau[device], used.get());
                            log.info("Mutable migration warmup scenario={} device={} used={} reserved={}",
                                    scenario, device, used.get(), reserved.get());
                        }
                        if (iteration >= warmupCalls) assertTrue(used.get() <= plateau[device] + slack,
                                "mutable migration retention: iteration=" + iteration + " device=" + device
                                        + " used=" + used.get() + " warmupPeak=" + plateau[device]);
                    }
                }
                assertEquals(0, nativeOps.lastErrorCode(), "native failure at iteration " + iteration);
            }
            assertTrue(ownersByLease.size() >= 2, "must exercise multiple native shape leases");
            assertTrue(sawPrimaryReplica && plateau[1] > 0,
                    "must keep Java's primary-allocated mutable replica stable while staging secondary-device execution");
            assertEquals(-123.0f, callerRoots.get(callerRoots.size() - 2).getFloat(0, 0),
                    "GDN view copy overwrote the caller's sentinel");
            assertEquals(-123.0f, callerRoots.get(callerRoots.size() - 1).getFloat(0, 0),
                    "KV view copy overwrote the caller's sentinel");
            DspPlanAssertions.assertNoCaptureFailures(sd, "mutable migration");
            sd.close();
            sd = null;
            for (INDArray[] owned : ownersByLease.values()) {
                for (String name : new String[]{"mutableGdn", "mutableKv"}) {
                    int index = Arrays.asList(plan.getExternalInputKeys()).indexOf(name);
                    assertFalse(DynamicShapePlanExecutor.isArrayLive(owned[index]),
                            "teardown retained an owned migration replica: " + name);
                }
            }
            for (INDArray caller : callerRoots) {
                assertTrue(DynamicShapePlanExecutor.isArrayLive(caller), "teardown closed a caller allocation");
            }
            for (int scenario = 0; scenario < 3; scenario++) {
                assertTrue(DynamicShapePlanExecutor.isArrayLive(gdnInputs[scenario]), "closed caller alias");
                assertTrue(DynamicShapePlanExecutor.isArrayLive(kvInputs[scenario]), "closed caller alias");
            }
        } finally {
            try {
                if (sd != null) sd.close();
            } finally {
                for (INDArray root : callerRoots) SameDiffMemoryUtils.safeClose(root);
                InferenceSession.setDynamicShapePlanEnabled(originalDsp);
                Nd4j.getAffinityManager().setDeviceForCurrentThread(originalDevice);
            }
        }
    }

    @ParameterizedTest
    @org.junit.jupiter.params.provider.ValueSource(ints = {0, 1})
    public void testShapeSwitchEnforcesLeaseBudgetAfterOutgoingBecomesInactive(int inputDevice) throws Exception {
        assumeTrue(Nd4j.getAffinityManager().getNumberOfDevices() == 2, "requires two devices");
        int originalDevice = Nd4j.getAffinityManager().getDeviceForCurrentThread();
        boolean originalDsp = InferenceSession.isDynamicShapePlanEnabled();
        String property = "nd4j.dsp.planLeaseBudgetFraction";
        String originalBudget = System.getProperty(property);
        SameDiff graph = null;
        List<INDArray> callers = new ArrayList<>();
        try {
            InferenceSession.setDynamicShapePlanEnabled(true);
            System.setProperty(property, "0.000001");
            Nd4j.getAffinityManager().setDeviceForCurrentThread(0);
            graph = SameDiff.create();
            configureMutableReplicaGraph(graph, 4096);
            Nd4j.getAffinityManager().setDeviceForCurrentThread(inputDevice);
            INDArray a = Nd4j.create(DataType.FLOAT, 1, 4096);
            INDArray ak = Nd4j.create(DataType.HALF, 1, 4096);
            INDArray b = Nd4j.create(DataType.FLOAT, 2, 4096);
            INDArray bk = Nd4j.create(DataType.HALF, 2, 4096);
            Collections.addAll(callers, a, ak, b, bk);
            for (int i = 0; i < 6; i++) runMutableReplicaInputs(graph, a, ak, i * 0.125);
            DynamicShapePlanExecutor executor = graph.getOrCreateSession().getDynamicShapePlanExecutor();
            long oldHandle = executor.getNativePlanHandle().address();
            DspPlanAssertions.assertPhaseReached(graph, PlanPhase.SHAPES_FROZEN, "outgoing plan must be frozen");
            runMutableReplicaInputs(graph, b, bk, 1.0);
            long activeHandle = executor.getNativePlanHandle().address();
            assertNotEquals(oldHandle, activeHandle);
            assertFalse(pinnedPlanHandlesByIdentity(executor).containsValue(oldHandle),
                    "outgoing active exemption must end at the shape switch without manual eviction");
            assertTrue(pinnedPlanHandlesByIdentity(executor).containsValue(activeHandle));
            assertEquals(pinnedPlanHandlesByIdentity(executor).keySet(), pinnedLeaseEstimatedBytes(executor).keySet());
            for (int i = 0; i < 6; i++) runMutableReplicaInputs(graph, b, bk, 1.0 + i * 0.125);
            runMutableReplicaInputs(graph, a, ak, 2.0);
            for (INDArray caller : callers) assertTrue(DynamicShapePlanExecutor.isArrayLive(caller),
                    "capacity enforcement must not close caller storage");
        } finally {
            try { if (graph != null) graph.close(); }
            finally {
                for (INDArray caller : callers) SameDiffMemoryUtils.safeClose(caller);
                InferenceSession.setDynamicShapePlanEnabled(originalDsp);
                if (originalBudget == null) System.clearProperty(property); else System.setProperty(property, originalBudget);
                Nd4j.getAffinityManager().setDeviceForCurrentThread(originalDevice);
            }
        }
    }

    @Test
    public void testRuntimeGroupedCastReplay() {
        testTransposedHalfCastAcrossDeviceReplay(3);
    }

    @ParameterizedTest
    @org.junit.jupiter.params.provider.ValueSource(ints = {0, 1, 2, 3})
    public void testTransposedHalfCastAcrossDeviceReplay(int scenario) {
        boolean groupedCasts = scenario != 0;
        boolean shapeSwitch = scenario >= 2;
        boolean runtimeWeight = scenario == 3;
        List<INDArray> runtimeWeights = new ArrayList<>();
        Map<String, INDArray> runtimeFeeds = new LinkedHashMap<>();
        String budgetProperty = "nd4j.dsp.planLeaseBudgetFraction";
        String savedBudget = System.getProperty(budgetProperty);
        assumeTrue(Nd4j.getAffinityManager().getNumberOfDevices() == 2, "requires two devices");
        int originalDevice = Nd4j.getAffinityManager().getDeviceForCurrentThread();
        boolean originalDsp = InferenceSession.isDynamicShapePlanEnabled();
        SameDiff graph = null;
        try {
            InferenceSession.setDynamicShapePlanEnabled(true);
            Nd4j.getAffinityManager().setDeviceForCurrentThread(0);
            graph = SameDiff.create();
            if (shapeSwitch) System.setProperty(budgetProperty, "0.000001");
            graph.setGraphExecutionMode(GraphExecutionMode.TRITON);
            float[] values = new float[256 * 1536];
            for (int i = 0; i < values.length; i++) values[i] = ((i % 127) - 63) / 256.0f;
            INDArray source = Nd4j.createFromArray(values).reshape(256, 1536).castTo(DataType.HALF);
            SDVariable weight;
            if (runtimeWeight) {
                runtimeWeights.add(source);
                runtimeFeeds.put("weight", source);
                weight = graph.placeHolder("weight", DataType.HALF, 256, 1536);
            } else weight = graph.var("weight", source);
            SDVariable cast = weight.permute(1, 0).castTo("wide", DataType.FLOAT);
            SDVariable shift = graph.placeHolder("shift", DataType.FLOAT, -1, 1);
            cast.add("out", shift);
            String[] outputs = groupedCasts ? new String[]{"out", "outLarge", "outSmall"} : new String[]{"out"};
            if (groupedCasts) {
                for (int index = 0; index < 2; index++) {
                    String name = index == 0 ? "largeWeight" : "smallWeight";
                    int rows = index == 0 ? 8960 : 257;
                    INDArray array = Nd4j.valueArrayOf(new long[]{rows, 1536}, index == 0 ? 0.125 : -0.25, DataType.HALF);
                    SDVariable variable;
                    if (runtimeWeight) {
                        runtimeWeights.add(array);
                        runtimeFeeds.put(name, array);
                        variable = graph.placeHolder(name, DataType.HALF, rows, 1536);
                    } else variable = graph.var(name, array);
                    variable.permute(1, 0).castTo(index == 0 ? "wideLarge" : "wideSmall", DataType.FLOAT)
                            .add(index == 0 ? "outLarge" : "outSmall", shift);
                }
                // All cast producers must precede every secondary-device consumer;
                // otherwise topological traversal interleaves GPU0/GPU1 and each
                // cast compiles alone instead of exercising a grouped cast range.
                for (String name : outputs) {
                    for (String prerequisite : new String[]{"wide", "wideLarge", "wideSmall"})
                        graph.getVariable(name).addControlDependency(graph.getVariable(prerequisite));
                }
            }
            DynamicShapePlan plan = graph.compileDynamicShapePlan(outputs);
            for (var slot : plan.getSlots()) slot.setTargetDeviceId(
                    Arrays.stream(slot.getOutputVarNames()).anyMatch(n -> n.startsWith("out")) ? 1 : 0);
            graph.compileNativeDynamicShapePlan(outputs);
            try (INDArray feed = Nd4j.zeros(DataType.FLOAT, 1, 1);
                 INDArray expandedFeed = Nd4j.zeros(DataType.FLOAT, 1536, 1)) {
                for (int iteration = 0; iteration < (shapeSwitch ? 36 : 12); iteration++) {
                    INDArray currentFeed = shapeSwitch && iteration >= 12 && iteration < 24 ? expandedFeed : feed;
                    currentFeed.assign(iteration / 16.0f);
                    runtimeFeeds.put("shift", currentFeed);
                    Map<String, INDArray> results = graph.output(runtimeFeeds, outputs);
                    INDArray actual = results.get("out");
                    try (INDArray dense = actual.dup('c')) {
                        float[] result = dense.data().asFloat();
                        for (int k = 0; k < 1536; k++) for (int n = 0; n < 256; n++)
                            assertEquals(values[n * 1536 + k] + iteration / 16.0f,
                                    result[k * 256 + n], 0.0f, "iteration=" + iteration + " k=" + k + " n=" + n);
                        if (groupedCasts) {
                            for (float value : results.get("outLarge").data().asFloat())
                                assertEquals(0.125f + iteration / 16.0f, value, 0.0f);
                            for (float value : results.get("outSmall").data().asFloat())
                                assertEquals(-0.25f + iteration / 16.0f, value, 0.0f);
                        }
                    } finally { for (INDArray result : results.values()) SameDiffMemoryUtils.safeClose(result); }
                }
            }
            assertTrue(DspPlanAssertions.getTotalGraphReplays(graph) > 0, "must exercise replay");
        } finally {
            try { if (graph != null) graph.close(); }
            finally {
                for (INDArray runtimeArray : runtimeWeights) SameDiffMemoryUtils.safeClose(runtimeArray);
                if (savedBudget == null) System.clearProperty(budgetProperty);
                else System.setProperty(budgetProperty, savedBudget);
                InferenceSession.setDynamicShapePlanEnabled(originalDsp);
                Nd4j.getAffinityManager().setDeviceForCurrentThread(originalDevice);
            }
        }
    }

    /**
     * Mixed-precision matmuls (FLOAT activations x HALF weights) upcast each weight into a
     * cast-cache slot. When every segment shared one thread-wide slot list, each device's
     * composite replay rewound it and re-cast or migrated the other device's slots, so every
     * decode step retained new cast arrays (SmolDocling: ~160 MB per step).
     *
     * <p>The graph is a chain of gated MLP blocks. The gate x up product reads two separate
     * matmul sections, which gives the lane's compiler two independently-sized pieces to work
     * with; whether it ends up compiling an island around native gap matmuls (the steady-state
     * path that consults the cast cache on every step) is read below from the plan's own
     * per-segment replay-mode/island/gap counts, never assumed from an op name. CUDA_GRAPHS
     * always replays monolithically, so it covers only the capture-time casts and parity.
     * Device 0 runs the F=1024 blocks and device 1 the F=512 blocks, so the two halves differ
     * in weight shape at every slot position and a shared slot list re-casts on every step.
     */
    @ParameterizedTest
    @EnumSource(value = GraphExecutionMode.class, names = {"TRITON", "CUDA_GRAPHS"})
    public void testMixedPrecisionCastSlotsStayPerSegmentAcrossDevices(GraphExecutionMode mode) {
        int deviceCount = Nd4j.getAffinityManager().getNumberOfDevices();
        assumeTrue(deviceCount == 2, "requires two devices");
        NativeOps nativeOps = NativeOpsHolder.getInstance().getDeviceNativeOps();
        boolean poolEnabled = nativeOps.isMemoryPoolEnabled();
        int hidden = 256;
        int[] blockWidths = {1024, 1024, 512, 512};
        int firstSecondaryBlock = 2;
        float bias = 0.125f;
        int iterations = 20;
        int warmupLast = 8;
        long slack = 64L * 1024;
        int originalDevice = Nd4j.getAffinityManager().getDeviceForCurrentThread();
        boolean originalDsp = InferenceSession.isDynamicShapePlanEnabled();
        long[] counterPlateau = new long[deviceCount];
        long[] poolPlateau = new long[deviceCount];
        SameDiff graph = null;
        INDArray x = null;
        try {
            InferenceSession.setDynamicShapePlanEnabled(true);
            Nd4j.getAffinityManager().setDeviceForCurrentThread(0);
            graph = SameDiff.create();
            graph.setGraphExecutionMode(mode);
            // The HALF-precision block weights total a few MB, trivially small next to
            // real device memory; force the split so mixed-precision cast slots still
            // land per-segment across real devices.
            graph.setForceMultiGpuSharding(true);
            SDVariable h = graph.placeHolder("x", DataType.FLOAT, 1, hidden);
            for (int block = 0; block < blockWidths.length; block++) {
                int width = blockWidths[block];
                // Every weight value is a power of two, so it is exact in HALF. With h = v
                // everywhere: gate = v, up = 2v, act = 2v^2, down = 2 * scale * v^2.
                SDVariable gate = graph.mmul("gate_" + block, h, graph.constant("gateWeight_" + block,
                        Nd4j.valueArrayOf(new long[]{hidden, width}, 1f / hidden, DataType.HALF)));
                SDVariable up = graph.mmul("up_" + block, h, graph.constant("upWeight_" + block,
                        Nd4j.valueArrayOf(new long[]{hidden, width}, 2f / hidden, DataType.HALF)));
                SDVariable act = gate.mul("act_" + block, up);
                SDVariable down = graph.mmul("down_" + block, act, graph.constant("downWeight_" + block,
                        Nd4j.valueArrayOf(new long[]{width, hidden}, mixedPrecisionLayerScale(block) / width,
                                DataType.HALF)));
                h = down.add(block + 1 == blockWidths.length ? "out" : "h_" + block, graph.constant(
                        "bias_" + block, Nd4j.valueArrayOf(new long[]{1, hidden}, bias, DataType.FLOAT)));
            }
            String[] outputs = {"out"};
            DynamicShapePlan plan = graph.compileDynamicShapePlan(outputs);
            for (var slot : plan.getSlots()) slot.setTargetDeviceId(
                    mixedPrecisionBlockDevice(slot.getOutputVarNames(), firstSecondaryBlock));
            graph.compileNativeDynamicShapePlan(outputs);

            x = Nd4j.create(DataType.FLOAT, 1, hidden);
            for (int iteration = 0; iteration < iterations; iteration++) {
                double expected = (4 + iteration % 8) / 32.0;
                x.assign(expected);
                for (int block = 0; block < blockWidths.length; block++) {
                    expected = 2 * mixedPrecisionLayerScale(block) * expected * expected + bias;
                }
                try (INDArray got = runOnce(graph, x, false)) {
                    assertArrayEquals(new long[]{1, hidden}, got.shape());
                    for (float value : got.data().asFloat()) {
                        assertEquals(expected, value, 1e-3, mode + " parity at iteration " + iteration);
                    }
                }
                if (iteration == 0) assertUsesEveryCudaDevice(graph);
                assertEquals(0, nativeOps.lastErrorCode(), "native error at iteration " + iteration);
                if (iteration == warmupLast) {
                    DspPlanAssertions.assertPhaseReached(graph, PlanPhase.SHAPES_FROZEN,
                            "memory sample must come from frozen execution");
                    DspPlanAssertions.assertAllCapturableSegmentsReachedPhase(
                            graph, ExecutionPhase.REPLAYING, "mixed-precision cast sample");
                }
                Nd4j.getExecutioner().commit();
                for (int device = 0; device < deviceCount; device++) {
                    long counter = Nd4j.getEnvironment().getDeviceCounter(device);
                    long poolUsed = -1;
                    if (poolEnabled) {
                        nativeOps.trimMemoryPool(device);
                        try (LongPointer used = new LongPointer(1);
                             LongPointer reserved = new LongPointer(1)) {
                            nativeOps.getMemoryPoolStats(device, used, reserved);
                            poolUsed = used.get();
                        }
                    }
                    log.info("Mixed-precision cast mode={} iteration={} device={} counter={} poolUsed={}",
                            mode, iteration, device, counter, poolUsed);
                    if (iteration == warmupLast) {
                        counterPlateau[device] = counter;
                        poolPlateau[device] = poolUsed;
                    } else if (iteration > warmupLast) {
                        assertTrue(counter <= counterPlateau[device] + slack,
                                mode + ": device " + device + " allocations grew at iteration " + iteration
                                        + " (baseline=" + counterPlateau[device] + " now=" + counter + ")");
                        assertTrue(!poolEnabled || poolUsed <= poolPlateau[device] + slack,
                                mode + ": device " + device + " pool usage grew at iteration " + iteration
                                        + " (baseline=" + poolPlateau[device] + " now=" + poolUsed + ")");
                    }
                }
            }
            assertTrue(DspPlanAssertions.getTotalGraphReplays(graph) > 0, "must exercise replay");
            DspPlanAssertions.assertNoCaptureFailures(graph, "mixed-precision cast slots across devices");
            // The composite island/gap split is the CUDA Triton replay shape. Vulkan resolves
            // TRITON to its MLIR graph backend and replays each device segment as one recorded
            // command buffer (no islands or gaps), so the cast-cache parity and pool plateau
            // above are the whole contract there.
            if (mode == GraphExecutionMode.TRITON && Nd4j.backends().isCudaAvailable()) {
                // Each device half must replay a compiled island around a live native gap
                // (per the plan's own replay-mode/island/gap counts, not an assumed op split);
                // a monolithic replay never consults the cast cache.
                int segments = nativeOps.getPlanSegmentCount(DspPlanAssertions.getPlanHandleForQuery(graph));
                int liveGapSegments = 0;
                for (int segment = 0; segment < segments; segment++) {
                    if (DspPlanAssertions.getSegmentReplayMode(graph, segment) == DspPlanAssertions.REPLAY_MODE_COMPOSITE
                            && DspPlanAssertions.getSegmentIslandUnitCount(graph, segment) > 0
                            && DspPlanAssertions.getSegmentGapUnitCount(graph, segment) > 0
                            && DspPlanAssertions.getSegmentReplayCount(graph, segment) > 0) {
                        liveGapSegments++;
                    }
                }
                log.info("Mixed-precision cast plan: {}", DspPlanAssertions.snapshotPlanState(graph));
                assertTrue(liveGapSegments >= deviceCount, "expected a composite island + gap replay per device, got "
                        + liveGapSegments + ": " + DspPlanAssertions.snapshotPlanState(graph));
            }
        } finally {
            try { if (graph != null) graph.close(); }
            finally {
                SameDiffMemoryUtils.safeClose(x);
                InferenceSession.setDynamicShapePlanEnabled(originalDsp);
                Nd4j.getAffinityManager().setDeviceForCurrentThread(originalDevice);
            }
        }
    }

    /** 0.5, 1, 2, 0.5, ...: each block of the mixed-precision chain scales differently. */
    private static float mixedPrecisionLayerScale(int block) {
        return (float) Math.pow(2, block % 3 - 1);
    }

    /** Blocks from {@code firstSecondaryBlock} on, and the output, run on device 1. */
    private static int mixedPrecisionBlockDevice(String[] outputNames, int firstSecondaryBlock) {
        for (String name : outputNames) {
            if (name.equals("out")) return 1;
            Matcher block = Pattern.compile("(gate|up|act|down|h)_([0-9]+)").matcher(name);
            if (block.matches() && Integer.parseInt(block.group(2)) >= firstSecondaryBlock) return 1;
        }
        return 0;
    }

    /** Eviction must return logical headroom BEFORE incoming allocation or execution. */
    @Test
    public void testMutableReplicaEvictionFreesBeforeAdmission() throws Exception {
        assumeTrue(Nd4j.getAffinityManager().getNumberOfDevices() == 2, "requires two real devices");
        final int width = 262144;
        NativeOps nativeOps = NativeOpsHolder.getInstance().getDeviceNativeOps();
        int originalDevice = Nd4j.getAffinityManager().getDeviceForCurrentThread();
        boolean originalDsp = InferenceSession.isDynamicShapePlanEnabled();
        String budgetProperty = "nd4j.dsp.planLeaseBudgetFraction";
        String originalBudget = System.getProperty(budgetProperty);
        long[] originalLimits = {Nd4j.getEnvironment().getDeviceLimit(0),
                Nd4j.getEnvironment().getDeviceLimit(1)};
        List<INDArray> callers = new ArrayList<>();
        SameDiff sd = null;
        try {
            InferenceSession.setDynamicShapePlanEnabled(true);
            System.setProperty(budgetProperty, "0.000001");
            Nd4j.getAffinityManager().setDeviceForCurrentThread(0);
            sd = SameDiff.create();
            configureMutableReplicaGraph(sd, width);
            INDArray primeGdn = Nd4j.create(DataType.FLOAT, 1, width);
            INDArray primeKv = Nd4j.create(DataType.HALF, 1, width);
            callers.add(primeGdn);
            callers.add(primeKv);
            runMutableReplicaInputs(sd, primeGdn, primeKv, 0.0);

            Nd4j.getAffinityManager().setDeviceForCurrentThread(1);
            INDArray aGdn = Nd4j.create(DataType.FLOAT, 1, width);
            INDArray aKv = Nd4j.create(DataType.HALF, 1, width);
            INDArray bGdn = Nd4j.create(DataType.FLOAT, 2, width);
            INDArray bKv = Nd4j.create(DataType.HALF, 2, width);
            Collections.addAll(callers, aGdn, aKv, bGdn, bKv);
            for (INDArray input : new INDArray[]{aGdn, aKv, bGdn, bKv}) assertEquals(1,
                    nativeOps.dbDeviceId(input.data().opaqueBuffer()), "must start on the secondary device");
            for (int i = 0; i < 6; i++) runMutableReplicaInputs(sd, aGdn, aKv, i * 0.125);
            DynamicShapePlanExecutor executor = sd.getOrCreateSession().getDynamicShapePlanExecutor();
            long aHandle = executor.getNativePlanHandle().address();
            // NOTE: executor-owned mutable replicas of A's shape are NOT captured here.
            // Under the committed post-switch recheck contract, every shape switch
            // evicts the inactive lease and reclaims its executor-owned replicas
            // (see testShapeSwitchEnforcesLeaseBudgetAfterOutgoingBecomesInactive).
            // Only caller-owned arrays are guaranteed to survive — asserted below.
            for (int i = 0; i < 6; i++) runMutableReplicaInputs(sd, bGdn, bKv, 1.0 + i * 0.125);
            long bHandle = executor.getNativePlanHandle().address();
            assertNotEquals(aHandle, bHandle);
            DspPlanAssertions.assertPhaseReached(sd, PlanPhase.SHAPES_FROZEN, "eviction victim must be frozen");
            assertTrue(DspPlanAssertions.getTotalGraphReplays(sd) > 0, "eviction must release replay borrowers");
            List<INDArray> victims = new ArrayList<>(mutableReplicaCaches(executor).get(bHandle).values());
            assertEquals(2, victims.size());
            // Capture the admission template and byte baseline BEFORE the switch: once the
            // inactive B lease is reclaimed its replica buffers are closed for good.
            long ownedBytes = victims.stream().mapToLong(a -> a.length() * a.dataType().width()).sum();
            INDArray admissionTemplate = victims.get(0);
            int admissionDevice = nativeOps.dbDeviceId(admissionTemplate.data().opaqueBuffer());
            DataType admissionType = admissionTemplate.dataType();
            long[] admissionShape = admissionTemplate.shape().clone();
            long admissionBytes = admissionTemplate.length() * admissionType.width();
            long before = logicalDeviceBytes();

            // Dispatch A without rebinding. The post-switch capacity recheck evicts the
            // inactive B lease at the switch itself, which detaches the cached context
            // holding B's raw input pointers and immediately returns B's owned bytes.
            redispatchForCurrentShapes(executor,
                    Map.of("mutableGdn", aGdn, "mutableKv", aKv), true);
            assertEquals(aHandle, executor.getNativePlanHandle().address());
            Map<?, Long> identitiesAfterSwitch = pinnedPlanHandlesByIdentity(executor);
            assertFalse(identitiesAfterSwitch.containsValue(bHandle),
                    "post-switch recheck must reclaim the inactive B lease at the switch");
            assertTrue(identitiesAfterSwitch.containsValue(aHandle));
            assertNull(executor.getCachedOpContext(),
                    "context holding B's raw input pointers must be detached once B is evicted");
            assertTrue(before - logicalDeviceBytes() >= ownedBytes,
                    "switch reclaim did not immediately return owned replica bytes to logical admission");
            for (INDArray victim : victims) assertFalse(DynamicShapePlanExecutor.isArrayLive(victim));
            // B was already reclaimed at the switch, so the tight budget equals the
            // exact headroom that reclamation returned plus small slack for op-level
            // migrate bookkeeping during the assign below: the admission proves the
            // reclaimed bytes are genuinely usable, not merely counted as free.
            long slackBytes = 4L * 1024 * 1024;
            long[] tightLimits = new long[2];
            for (int device = 0; device < 2; device++) {
                tightLimits[device] = Nd4j.getEnvironment().getDeviceCounter(device) + admissionBytes + slackBytes;
                Nd4j.getEnvironment().setDeviceLimit(device, tightLimits[device]);
            }
            assertTrue(admissionBytes > 4096, "incoming allocation must not fit before eviction");
            evictPinnedLeasesForCapacity(executor, Long.MIN_VALUE, -1);

            // No incoming execution, GC, pool trimming or extra commit between eviction and
            // these checks: queued retirement until a future successful call fails decisively.
            assertFalse(mutableReplicaCaches(executor).containsKey(bHandle));
            assertNull(executor.getCachedOpContext());
            for (INDArray victim : victims) assertFalse(DynamicShapePlanExecutor.isArrayLive(victim));
            for (INDArray caller : callers) assertTrue(DynamicShapePlanExecutor.isArrayLive(caller),
                    "eviction closed caller-owned storage");
            assertTrue(retiredMigrationArrays(executor).isEmpty());
            Map<?, Long> identities = pinnedPlanHandlesByIdentity(executor);
            Map<?, Long> costs = pinnedLeaseEstimatedBytes(executor);
            assertFalse(identities.containsValue(bHandle));
            assertEquals(identities.keySet(), costs.keySet(), "eviction left stale lease costs");

            Nd4j.getAffinityManager().setDeviceForCurrentThread(admissionDevice);
            try (INDArray admitted = Nd4j.createUninitialized(admissionType, admissionShape)) {
                admitted.assign(0.25);
                assertTrue(DynamicShapePlanExecutor.isArrayLive(admitted));
                for (int device = 0; device < 2; device++) assertTrue(
                        Nd4j.getEnvironment().getDeviceCounter(device) <= tightLimits[device]);
            }
            // A's captured addresses survived B's context detachment. Caps remain unchanged.
            // Live-byte admission intentionally refuses pool-credit workarounds, so the
            // survivorship re-run restores the original limits first: this pass only
            // proves B's eviction did not corrupt A's captured graph bindings, and the
            // tight-cap admission was already verified by the try-with-resources block above.
            for (int device = 0; device < 2; device++) {
                Nd4j.getEnvironment().setDeviceLimit(device, originalLimits[device]);
            }
            runMutableReplicaInputs(sd, aGdn, aKv, 2.0);
            for (int device = 0; device < 2; device++) {
                Nd4j.getEnvironment().setDeviceLimit(device, tightLimits[device]);
            }
        } finally {
            try {
                if (sd != null) sd.close();
            } finally {
                for (int device = 0; device < 2; device++) Nd4j.getEnvironment().setDeviceLimit(device, originalLimits[device]);
                for (INDArray caller : callers) SameDiffMemoryUtils.safeClose(caller);
                InferenceSession.setDynamicShapePlanEnabled(originalDsp);
                if (originalBudget == null) System.clearProperty(budgetProperty);
                else System.setProperty(budgetProperty, originalBudget);
                Nd4j.getAffinityManager().setDeviceForCurrentThread(originalDevice);
            }
        }
    }

    /** Abort after real packed-view copies, before/after binding and during replay; retry in place. */
    @Test
    public void testMutableReplicaFailureRetryReleasesOwnedCopies() throws Exception {
        assumeTrue(Nd4j.getAffinityManager().getNumberOfDevices() == 2, "requires two real devices");
        final int width = 262144;
        int originalDevice = Nd4j.getAffinityManager().getDeviceForCurrentThread();
        boolean originalDsp = InferenceSession.isDynamicShapePlanEnabled();
        long[] originalLimits = {Nd4j.getEnvironment().getDeviceLimit(0),
                Nd4j.getEnvironment().getDeviceLimit(1)};
        List<INDArray> callers = new ArrayList<>();
        SameDiff sd = null;
        try {
            InferenceSession.setDynamicShapePlanEnabled(true);
            Nd4j.getAffinityManager().setDeviceForCurrentThread(0);
            sd = SameDiff.create();
            configureMutableReplicaGraph(sd, width);
            INDArray primeGdn = Nd4j.create(DataType.FLOAT, 1, width);
            INDArray primeKv = Nd4j.create(DataType.HALF, 1, width);
            Collections.addAll(callers, primeGdn, primeKv);
            for (int i = 0; i < 6; i++) {
                try {
                    runMutableReplicaInputs(sd, primeGdn, primeKv, 0.0);
                } catch (AssertionError failure) {
                    try {
                        snapshotMutableKvFailure(sd,
                                sd.getOrCreateSession().getDynamicShapePlanExecutor().getCurrentPlan(), primeKv, i);
                    } catch (Exception | AssertionError diagnosticFailure) {
                        failure.addSuppressed(diagnosticFailure);
                    }
                    throw failure;
                }
            }
            Nd4j.getAffinityManager().setDeviceForCurrentThread(1);
            INDArray gdnRoot = Nd4j.create(DataType.FLOAT, 3, 2L * width + 1).assign(-123.0);
            INDArray kvRoot = Nd4j.create(DataType.HALF, 3, 2L * width + 1).assign(-123.0);
            Collections.addAll(callers, gdnRoot, kvRoot);
            INDArray gdnView = gdnRoot.get(NDArrayIndex.interval(1, 2), NDArrayIndex.interval(1, 2, 2L * width + 1));
            INDArray kvView = kvRoot.get(NDArrayIndex.interval(1, 2), NDArrayIndex.interval(1, 2, 2L * width + 1));
            assertTrue(gdnView.isView() && gdnView.offset() > 0);
            gdnView.assign(0.5);
            kvView.assign(1.0);
            DynamicShapePlanExecutor executor = sd.getOrCreateSession().getDynamicShapePlanExecutor();
            DynamicShapePlan plan = executor.getCurrentPlan();
            Map<String, INDArray> inputs = Map.of("mutableGdn", gdnView, "mutableKv", kvView);
            redispatchForCurrentShapes(executor, inputs, true);
            long stridedHandle = executor.getNativePlanHandle().address();
            for (int device = 0; device < 2; device++) Nd4j.getEnvironment().setDeviceLimit(device,
                    Nd4j.getEnvironment().getDeviceCounter(device) + 64L * 1024 * 1024);

            for (int attempt = 0; attempt < 4; attempt++) {
                boolean afterBinding = attempt == 2;
                boolean existingLease = attempt == 3;
                if (existingLease) {
                    // Match the injection boundary: outputDirect materializes these views,
                    // selecting a contiguous lease instead of the raw strided lease.
                    for (int i = 0; i < 6; i++) {
                        try {
                            runMutableReplicaInputs(executor, gdnView, kvView, 1.0 + i * 0.125);
                        } catch (AssertionError failure) {
                            try {
                                System.err.println("MUTABLE_FAILURE phase=existing-lease-warmup");
                                snapshotMutableKvFailure(sd, plan, kvView, i);
                            } catch (Exception | AssertionError diagnosticFailure) {
                                failure.addSuppressed(diagnosticFailure);
                            }
                            throw failure;
                        }
                        assertEquals(stridedHandle, executor.getNativePlanHandle().address(),
                                "warm-up must establish the same strided lease used by failure injection");
                    }
                    DspPlanAssertions.assertPhaseReached(sd, PlanPhase.SHAPES_FROZEN, "retry before replay failure");
                    assertTrue(DspPlanAssertions.getTotalGraphReplays(sd) > 0);
                }
                Map<String, INDArray> established = existingLease
                        ? new LinkedHashMap<>(mutableReplicaCaches(executor).get(executor.getNativePlanHandle().address()))
                        : Collections.emptyMap();
                RuntimeException injected = new IllegalStateException("abort after packed mutable migration " + attempt);
                List<INDArray> packed = retiredMigrationArrays(executor);
                List<INDArray> failedAllocations = new ArrayList<>();
                Map<String, INDArray> failing = new LinkedHashMap<>(inputs) {
                    @Override
                    public boolean containsKey(Object key) {
                        // The migration loop checks the next input only AFTER the first
                        // refresh has allocated, packed, and enqueued its real device copy.
                        if (!packed.isEmpty() && (!afterBinding
                                || migrationInputsBound(executor))) {
                            failedAllocations.addAll(packed);
                            Map<String, INDArray> owned = mutableReplicaCaches(executor)
                                    .get(executor.getNativePlanHandle().address());
                            assertNotNull(owned);
                            if (!existingLease) failedAllocations.addAll(owned.values());
                            throw injected;
                        }
                        return super.containsKey(key);
                    }
                };
                long[] beforeDevices = {Nd4j.getEnvironment().getDeviceCounter(0),
                        Nd4j.getEnvironment().getDeviceCounter(1)};
                long before = beforeDevices[0] + beforeDevices[1];
                System.err.println("MUTABLE_FAILURE_ACCOUNTING before attempt=" + attempt
                        + " devices=" + Arrays.toString(beforeDevices));
                RuntimeException failure = assertThrows(RuntimeException.class,
                        () -> executeNative(executor, plan, failing));
                assertSame(injected, failure, "cleanup replaced the original execution error");
                assertEquals(stridedHandle, executor.getNativePlanHandle().address(),
                        "failure injection must not switch shape leases");
                assertEquals(0, failure.getSuppressed().length, "cleanup itself failed");
                assertTrue(failedAllocations.size() >= (existingLease ? 1 : afterBinding ? 4 : 2),
                        "must exercise packed sources and new owned destinations at the requested failure boundary");
                for (INDArray owned : failedAllocations) assertFalse(DynamicShapePlanExecutor.isArrayLive(owned),
                        "failed call retained an owned copy until later execution/teardown");
                assertTrue(packed.isEmpty(), "packed source cleanup must finish before returning the failure");
                if (existingLease) {
                    Map<String, INDArray> current = mutableReplicaCaches(executor).get(stridedHandle);
                    assertNotNull(current, "failure must retain the established strided lease's replicas");
                    for (Map.Entry<String, INDArray> entry : established.entrySet()) {
                        assertSame(entry.getValue(), current.get(entry.getKey()));
                        assertTrue(DynamicShapePlanExecutor.isArrayLive(entry.getValue()),
                                "failure closed a previously successful graph-baked replica");
                    }
                } else {
                    assertFalse(mutableReplicaCaches(executor).containsKey(executor.getNativePlanHandle().address()));
                }
                long[] afterDevices = {Nd4j.getEnvironment().getDeviceCounter(0),
                        Nd4j.getEnvironment().getDeviceCounter(1)};
                long after = afterDevices[0] + afterDevices[1];
                System.err.println("MUTABLE_FAILURE_ACCOUNTING after attempt=" + attempt
                        + " devices=" + Arrays.toString(afterDevices) + " delta=" + (after - before));
                assertTrue(after <= before, "failure leaked logical device bytes: attempt=" + attempt
                        + " before=" + Arrays.toString(beforeDevices) + " after=" + Arrays.toString(afterDevices)
                        + " delta=" + (after - before));
                for (INDArray caller : callers) assertTrue(DynamicShapePlanExecutor.isArrayLive(caller));
                assertTrue(DynamicShapePlanExecutor.isArrayLive(gdnView));
                assertTrue(DynamicShapePlanExecutor.isArrayLive(kvView));
            }
            // Same executor, same strided lease, same caps: no reset/recompile/GC recovery.
            for (int i = 0; i < 6; i++) {
                try {
                    runMutableReplicaInputs(executor, gdnView, kvView, 1.0 + i * 0.125);
                } catch (AssertionError failure) {
                    try {
                        System.err.println("MUTABLE_FAILURE phase=post-injection-retry");
                        snapshotMutableKvFailure(sd, plan, kvView, i);
                    } catch (Exception | AssertionError diagnosticFailure) {
                        failure.addSuppressed(diagnosticFailure);
                    }
                    throw failure;
                }
                assertEquals(stridedHandle, executor.getNativePlanHandle().address(),
                        "retry must execute the failed lease, not a normalized replacement");
            }
            DspPlanAssertions.assertPhaseReached(sd, PlanPhase.SHAPES_FROZEN, "retry must reach frozen execution");
            assertTrue(DspPlanAssertions.getTotalGraphReplays(sd) > 0);
            DspPlanAssertions.assertNoCaptureFailures(sd, "mutable failure/retry");
            assertEquals(-123.0f, gdnRoot.getFloat(0, 0));
            assertEquals(-123.0f, kvRoot.getFloat(0, 0));
        } finally {
            try {
                if (sd != null) sd.close();
            } finally {
                for (int device = 0; device < 2; device++) Nd4j.getEnvironment().setDeviceLimit(device, originalLimits[device]);
                for (INDArray caller : callers) SameDiffMemoryUtils.safeClose(caller);
                InferenceSession.setDynamicShapePlanEnabled(originalDsp);
                Nd4j.getAffinityManager().setDeviceForCurrentThread(originalDevice);
            }
        }
    }

    @Test
    public void testOutputReadbackFailureCompletesBeforeCrossThreadRelease() throws Exception {
        assumeTrue(Nd4j.getAffinityManager().getNumberOfDevices() == 2, "requires two real devices");
        int originalDevice = Nd4j.getAffinityManager().getDeviceForCurrentThread();
        boolean originalDsp = InferenceSession.isDynamicShapePlanEnabled();
        SameDiff sd = null;
        INDArray gdn = null;
        INDArray kv = null;
        var releaser = java.util.concurrent.Executors.newSingleThreadExecutor();
        try {
            InferenceSession.setDynamicShapePlanEnabled(true);
            Nd4j.getAffinityManager().setDeviceForCurrentThread(0);
            sd = SameDiff.create();
            configureOutputReadbackGraph(sd, 262144);
            gdn = Nd4j.create(DataType.FLOAT, 1, 262144);
            kv = Nd4j.create(DataType.HALF, 1, 262144);
            for (boolean fresh : new boolean[]{false, true}) {
                for (int i = 0; i < 6; i++) {
                    try {
                        runMutableReplicaInputs(sd, gdn, kv, 0.125 * i);
                    } catch (AssertionError failure) {
                        snapshotMutableKvFailure(sd, sd.getOrCreateSession()
                                .getDynamicShapePlanExecutor().getCurrentPlan(), kv, i);
                        throw failure;
                    }
                }
                DynamicShapePlanExecutor executor = sd.getOrCreateSession().getDynamicShapePlanExecutor();
                assertTrue(mutableReplicaCaches(executor).isEmpty(),
                        "output-only readback fixture must not need mutable input replicas");
                if (fresh) closeZeroCopyOutputCache(executor);
                List<String> names = cachedRequestedOutputNames(executor);
                assertNotNull(names);
                List<INDArray> retired = retiredMigrationArrays(executor);
                List<INDArray> abandoned = new ArrayList<>();
                RuntimeException injected = new IllegalStateException("abort after first output readback fresh=" + fresh);
                setCachedRequestedOutputNames(executor, new java.util.AbstractList<String>() {
                    @Override public int size() { return names.size(); }
                    @Override public String get(int index) {
                        if (index == 1) {
                            assertSame(Thread.currentThread(), outputReadbackThread(executor),
                                    "first real copy must be pending at injection");
                            Set<Integer> pending = outputReadbackDevices(executor);
                            assertEquals(Set.of(0), pending);
                            Set<Integer> migrations = migrationCopyDevices(executor);
                            assertTrue(migrations.isEmpty(), "readback completion must not rely on input migration: " + migrations);
                            abandoned.addAll(retired);
                            throw injected;
                        }
                        return names.get(index);
                    }
                });
                Map<String, INDArray> inputs = Map.of("mutableGdn", gdn, "mutableKv", kv);
                try {
                    RuntimeException failure = assertThrows(RuntimeException.class, () -> executeNative(executor,
                            executor.getCurrentPlan(), inputs));
                    assertSame(injected, failure);
                    assertEquals(0, failure.getSuppressed().length);
                } finally {
                    setCachedRequestedOutputNames(executor, names);
                }
                assertNull(outputReadbackThread(executor), "completion precedes exception return");
                assertTrue(outputReadbackDevices(executor).isEmpty());
                assertTrue(retired.isEmpty());
                if (fresh) assertFalse(abandoned.isEmpty(), "fresh destination must have been retained");
                for (INDArray array : abandoned) assertFalse(DynamicShapePlanExecutor.isArrayLive(array));
                // No test-side commit, host read, GC or trim before release on a different LC/thread.
                releaser.submit(() -> {
                    assertNull(outputReadbackThread(executor));
                    executor.releaseGpuIntermediates();
                }).get(30, java.util.concurrent.TimeUnit.SECONDS);
                for (int i = 0; i < 6; i++) runMutableReplicaInputs(sd, gdn, kv, 1.0 + 0.125 * i);
                DspPlanAssertions.assertPhaseReached(sd, PlanPhase.SHAPES_FROZEN, "output readback failure retry");
                DspPlanAssertions.assertNoCaptureFailures(sd, "output readback failure retry");
            }
        } finally {
            releaser.shutdownNow();
            try {
                if (sd != null) sd.close();
            } finally {
                SameDiffMemoryUtils.safeClose(gdn);
                SameDiffMemoryUtils.safeClose(kv);
                InferenceSession.setDynamicShapePlanEnabled(originalDsp);
                Nd4j.getAffinityManager().setDeviceForCurrentThread(originalDevice);
            }
        }
    }

    /** Keep real two-device execution without Java mutable-input migration masking readback cleanup. */
    private static void configureOutputReadbackGraph(SameDiff sd, int width) {
        SDVariable gdn = sd.placeHolder("mutableGdn", DataType.FLOAT, -1, width);
        SDVariable kv = sd.placeHolder("mutableKv", DataType.HALF, -1, width);
        gdn.add("gdnPrimary", gdn).add("gdnOut", 1.0);
        kv.add("kvPrimary", kv).add("kvOut", 1.0);
        DynamicShapePlan plan = sd.compileDynamicShapePlan("gdnOut", "kvOut");
        plan.assignDevices(Map.of(0, 1L, 1, 1L));
        for (var slot : plan.getSlots()) {
            boolean consumesInput = Arrays.asList(slot.getOutputVarNames()).contains("gdnPrimary")
                    || Arrays.asList(slot.getOutputVarNames()).contains("kvPrimary");
            // External inputs have one consumer device; only intermediates cross back to GPU0.
            slot.setTargetDeviceId(consumesInput ? 1 : 0);
        }
        sd.compileNativeDynamicShapePlan("gdnOut", "kvOut");
    }

    private static void configureMutableReplicaGraph(SameDiff sd, int width) {
        SDVariable gdn = sd.placeHolder("mutableGdn", DataType.FLOAT, -1, width);
        SDVariable kv = sd.placeHolder("mutableKv", DataType.HALF, -1, width);
        gdn.add("gdnPrimary", 1.0).add("gdnOut", gdn);
        kv.add("kvPrimary", 1.0).add("kvOut", kv);
        DynamicShapePlan plan = sd.compileDynamicShapePlan("gdnOut", "kvOut");
        plan.assignDevices(Map.of(0, 1L, 1, 1L));
        for (var slot : plan.getSlots()) {
            boolean primary = Arrays.asList(slot.getOutputVarNames()).contains("gdnPrimary")
                    || Arrays.asList(slot.getOutputVarNames()).contains("kvPrimary");
            slot.setTargetDeviceId(primary ? 0 : 1);
        }
        sd.compileNativeDynamicShapePlan("gdnOut", "kvOut");
    }

    private static void runMutableReplicaInputs(SameDiff sd, INDArray gdn, INDArray kv, double value) {
        gdn.assign(value);
        kv.assign(value + 0.5);
        gdn.putScalar(new long[]{gdn.size(0) - 1, gdn.size(1) - 1}, value + 0.25);
        kv.putScalar(new long[]{kv.size(0) - 1, kv.size(1) - 1}, value + 0.75);
        Map<String, INDArray> outputs = sd.outputDirect(Map.of("mutableGdn", gdn, "mutableKv", kv), "gdnOut", "kvOut");
        assertMutableMigrationValues(outputs.get("gdnOut"), gdn.shape(), DataType.FLOAT, 2 * value + 1, 0);
        assertMutableMigrationValues(outputs.get("kvOut"), kv.shape(), DataType.HALF, 2 * value + 2, 0);
    }

    /** Exercise the executor's packed-view migration, without session-side materialization. */
    private static void runMutableReplicaInputs(DynamicShapePlanExecutor executor,
                                                INDArray gdn, INDArray kv, double value) {
        gdn.assign(value);
        kv.assign(value + 0.5);
        gdn.putScalar(new long[]{gdn.size(0) - 1, gdn.size(1) - 1}, value + 0.25);
        kv.putScalar(new long[]{kv.size(0) - 1, kv.size(1) - 1}, value + 0.75);
        Map<String, INDArray> outputs = executeNative(executor, executor.getCurrentPlan(),
                Map.of("mutableGdn", gdn, "mutableKv", kv));
        assertMutableMigrationValues(outputs.get("gdnOut"), gdn.shape(), DataType.FLOAT, 2 * value + 1, 0);
        assertMutableMigrationValues(outputs.get("kvOut"), kv.shape(), DataType.HALF, 2 * value + 2, 0);
    }

    private static long logicalDeviceBytes() {
        return Nd4j.getEnvironment().getDeviceCounter(0) + Nd4j.getEnvironment().getDeviceCounter(1);
    }

    /** Capture only after an assertion fails, so diagnostics cannot repair staging before execution. */
    private static void snapshotMutableKvFailure(SameDiff sd, DynamicShapePlan plan, INDArray caller, int iteration) {
        NativeOps ops = NativeOpsHolder.getInstance().getDeviceNativeOps();
        DynamicShapePlanExecutor executor = sd.getOrCreateSession().getDynamicShapePlanExecutor();
        Pointer handle = executor.getNativePlanHandle();
        int index = sd.dsp().extInputIndex("mutableKv");
        // This address was recorded during execute; querying it does not dereference
        // or migrate a native array. Do not dereference it after the call either.
        // Keep failure evidence visible even with the test runtime's NOP SLF4J binding.
        System.err.println("MUTABLE_FAILURE iteration=" + iteration + " extIndex=" + index
                + " execute-recorded-address=" + Long.toHexString(ops.getPlanLastExternalInputAddress(handle, index)));
        for (int slot = 0; slot < plan.getSlots().length; slot++) {
            String[] names = plan.getSlots()[slot].getOutputVarNames();
            if (Arrays.asList(names).contains("kvPrimary") || Arrays.asList(names).contains("kvOut")) {
                try (INDArray snapshot = sd.dsp().getSlotOutput(slot)) {
                    // getSlotOutput is a synchronizing readback, not a raw device probe.
                    logMutableSnapshot(iteration, "post-failure-readback slot=" + slot + " "
                            + Arrays.toString(names), snapshot);
                }
            }
        }
        // Do not inspect staging through specialBuffer(): both the opaque-array
        // getter and getPlanStagingBufferAddress can migrate the buffer. Likewise,
        // copyPlanStagingToBuffer refreshes it. None proves its execution-time contents.
        // Use native pre-replay tracing for that evidence, not these post-failure reads.
        logMutableSnapshot(iteration, "post-failure-owned-replica", executor.getExternalInputsSnapshot()[index]);
        logMutableSnapshot(iteration, "post-failure-caller", caller);
    }

    private static void logMutableSnapshot(int iteration, String label, INDArray snapshot) {
        if (snapshot == null) {
            System.err.println("MUTABLE_FAILURE iteration=" + iteration + " " + label + "=null");
            return;
        }
        if (snapshot.isView()) {
            // A stepped view's DataBuffer is the caller's entire root, including
            // sentinel gaps. Materialize only for this already-failed diagnostic.
            try (INDArray logicalCopy = snapshot.dup('c')) {
                logMutableSnapshot(iteration, label + " (logical-view-copy)", logicalCopy);
            }
            return;
        }
        float[] values = snapshot.data().asFloat();
        System.err.println("MUTABLE_FAILURE iteration=" + iteration + " " + label
                + " dtype=" + snapshot.dataType() + " shape=" + Arrays.toString(snapshot.shape())
                + " first=" + values[0] + " middle=" + values[values.length / 2]
                + " last=" + values[values.length - 1]);
    }

    private static void assertMutableMigrationValues(INDArray output, long[] shape, DataType dtype,
                                                     double expected, int iteration) {
        assertEquals(dtype, output.dataType());
        assertArrayEquals(shape, output.shape());
        float[] values = output.data().asFloat();
        assertEquals(output.length(), values.length);
        for (int index = 0; index < values.length; index++) {
            double expectedValue = expected + (index == values.length - 1 ? 0.5 : 0.0);
            if (values[index] != expectedValue) {
                // Avoid millions of per-element diagnostic strings/allocations (and GC)
                // in the successful pool-measurement path.
                assertEquals(expectedValue, values[index], 0.0,
                        "fresh mutable input at iteration " + iteration + " index=" + index);
            }
        }
    }

    /** Borrowed, non-migrating device storage of a native plan output slot. */
    private static Pointer planSlotSpecialPointer(NativeOps nativeOps, Pointer planHandle, int outputSlot) {
        OpaqueNDArray slotArray = nativeOps.getPlanSlotOutputArray(planHandle, outputSlot);
        assertTrue(slotArray != null && !slotArray.isNull(),
                "native plan output slot " + outputSlot + " must hold an array");
        Pointer special = nativeOps.getOpaqueNDArraySpecialBufferNoSync(slotArray);
        assertTrue(special != null && !special.isNull(),
                "native plan output slot " + outputSlot + " must have device storage");
        return special;
    }

    /** CUDA device that physically owns a borrowed device pointer. */
    private static int deviceOwningPointer(NativeOps nativeOps, Pointer special, long elements, DataType dataType) {
        OpaqueDataBuffer probe = nativeOps.dbCreateExternalDataBuffer(elements, dataType.toInt(), null, special);
        assertNotNull(probe, "non-owning device pointer probe must be created");
        try {
            return nativeOps.dbDeviceId(probe);
        } finally {
            nativeOps.deleteDataBuffer(probe);
        }
    }

    /**
     * Capture rehome must stage an in-place producer once and keep its exact
     * output/source wrapper alias through capture, commit, and replay.
     *
     * <p>This uses bounded physical pressure on the source GPU to force the real
     * capture-admission path. Keep it in the serialized multi-GPU test lane.</p>
     */
    @Test
    public void testCaptureRehomePreservesExactInPlaceAlias() {
        // CUDA-only by construction: this drives the CUDA graph capture-admission
        // rehome (cudaStreamBeginCapture under physical cudaMemGetInfo pressure). Vulkan
        // records command buffers per segment and has no capture-admission rehome stage.
        assumeTrue(Nd4j.backends().isCudaAvailable(), "CUDA graph capture-admission rehome");
        assumeTrue(Nd4j.getAffinityManager().getNumberOfDevices() == 2,
                "requires exactly two CUDA devices");

        NativeOps nativeOps = NativeOpsHolder.getInstance().getDeviceNativeOps();
        int sourceDevice = nativeOps.getDeviceFreeMemory(0) < nativeOps.getDeviceFreeMemory(1) ? 0 : 1;
        int candidateDevice = 1 - sourceDevice;
        final long elements = 67_108_864L; // 256 MiB FLOAT input and producer output
        final long tensorBytes = elements * DataType.FLOAT.width();
        final long mib = 1024L * 1024L;
        // Leave a 64 MiB margin after the default 256 MiB cuBLAS workspace,
        // while staying below this graph's ~358 MiB capture-admission estimate.
        final long leaveFreeBytes = 320L * mib;
        final long candidateReserveBytes = 1024L * mib;
        final long candidateFree = nativeOps.getDeviceFreeMemory(candidateDevice);
        assumeTrue(candidateFree > 2 * tensorBytes + candidateReserveBytes,
                "candidate GPU lacks conservative space for input/output staging and capture workspace");

        final int originalDevice = Nd4j.getAffinityManager().getDeviceForCurrentThread();
        final boolean originalDsp = InferenceSession.isDynamicShapePlanEnabled();
        final long[] originalLimits = {
                Nd4j.getEnvironment().getDeviceLimit(0),
                Nd4j.getEnvironment().getDeviceLimit(1)
        };
        SameDiff graph = null;
        INDArray input = null;
        INDArray pressure = null;
        try {
            InferenceSession.setDynamicShapePlanEnabled(true);
            for (int device = 0; device < 2; device++) {
                long physicalFree = nativeOps.getDeviceFreeMemory(device);
                long counter = Nd4j.getEnvironment().getDeviceCounter(device);
                Nd4j.getEnvironment().setDeviceLimit(device, counter + physicalFree);
            }
            Nd4j.getAffinityManager().setDeviceForCurrentThread(sourceDevice);

            graph = SameDiff.create();
            graph.setGraphExecutionMode(GraphExecutionMode.CUDA_GRAPHS);
            SDVariable x = graph.placeHolder("x", DataType.FLOAT, 1, elements);
            SDVariable producer = x.add("producer", 1.0f);
            // Non-zero threshold avoids ELEMENTWISE_CHAIN fusion with add_scalar so relu runs
            // IN_PLACE_FUSED over producer's SLOT_OWNED buffer while preserving outputs (>= 2.0).
            graph.nn.relu("out", producer, 0.5);
            DynamicShapePlan plan = graph.compileDynamicShapePlan("out");
            for (var slot : plan.getSlots()) slot.setTargetDeviceId(sourceDevice);
            graph.compileNativeDynamicShapePlan("out");

            input = Nd4j.ones(DataType.FLOAT, 1, elements);
            nativeOps.dbSyncToSpecial(input.data().opaqueBuffer());
            assertEquals(sourceDevice, nativeOps.dbDeviceId(input.data().opaqueBuffer()),
                    "input must be resident on the initially assigned source device");

            int producerStep = -1;
            int inPlaceStep = -1;
            for (int i = 0; i < plan.getSlots().length; i++) {
                if ("relu".equals(plan.getSlots()[i].getOpName())) inPlaceStep = i;
                String[] names = plan.getSlots()[i].getOutputVarNames();
                if (names != null && Arrays.asList(names).contains("producer")) producerStep = i;
            }
            assertTrue(inPlaceStep >= 0, "test graph must contain a relu slot");
            assertTrue(producerStep >= 0, "test graph must contain the scalar-add producer slot");

            // The first call is the documented initial slot-by-slot warmup.
            // Apply pressure only after the producer has a real source allocation,
            // immediately before its first eligible capture attempt.
            input.assign(1.0);
            Nd4j.getExecutioner().commit();
            assertEquals(1.0f, input.getFloat(0), 0.0f,
                    "host-side warmup input must contain the assigned value");
            Map<String, INDArray> warmup = graph.outputDirect(Map.of("x", input), "out");
            assertEquals(2.0f, warmup.get("out").getFloat(0), 0.0f);
            assertEquals(2.0f, warmup.get("out").getFloat(elements - 1), 0.0f,
                    "warmup scalar-add result must reach the final element before capture pressure");
            DspPlanAssertions.assertSlotHasTrait(graph, inPlaceStep, 4,
                    "relu must use in-place fusion for this regression");
            assertEquals(0, DspPlanAssertions.getTotalGraphReplays(graph),
                    "the initial warmup must not capture before pressure is applied");

            // Return only reusable pool reservations before sizing pressure, so
            // capture's own preflight trim cannot create unexpected source headroom.
            nativeOps.trimMemoryPool(sourceDevice);
            // Drain only unused reservation so the pressure size corresponds to
            // actual CUDA free bytes; the warmup input/output remain live.
            nativeOps.trimMemoryPool(sourceDevice);
            long freeAfterWarmup = nativeOps.getDeviceFreeMemory(sourceDevice);
            long pressureBytes = freeAfterWarmup - leaveFreeBytes;
            assumeTrue(pressureBytes > 64L * mib,
                    "not enough source-device headroom to force a bounded capture rejection");
            pressure = Nd4j.create(DataType.BYTE, 1, pressureBytes);
            nativeOps.dbSyncToSpecial(pressure.data().opaqueBuffer());
            assertEquals(sourceDevice, nativeOps.dbDeviceId(pressure.data().opaqueBuffer()),
                    "pressure reservation must stay on the source device");
            assertTrue(nativeOps.getDeviceFreeMemory(sourceDevice) < 384L * mib,
                    "pressure reservation must leave <384 MiB free before capture is attempted");

            for (int iteration = 2; iteration <= 5; iteration++) {
                input.assign(iteration);
                Nd4j.getExecutioner().commit();
                Map<String, INDArray> output = graph.outputDirect(Map.of("x", input), "out");
                assertEquals(iteration + 1.0f, output.get("out").getFloat(0), 0.0f,
                        "capture/replay parity at iteration " + iteration);
                assertEquals(iteration + 1.0f,
                        output.get("out").getFloat(elements - 1), 0.0f,
                        "capture/replay tail parity at iteration " + iteration);
            }

            // Native placement and aliasing are read from the plan's own output
            // slots. The Java result is a detached readback copy whose placement
            // follows the executor's input-locality contract, so its device alone
            // proves nothing about where the captured segment executes.
            Pointer planHandle = DspPlanAssertions.getPlanHandleForQuery(graph);
            int producerOutputSlot = plan.getSlots()[producerStep].getOutputSlotIndices()[0];
            int reluOutputSlot = plan.getSlots()[inPlaceStep].getOutputSlotIndices()[0];
            long replayedStorage = planSlotSpecialPointer(nativeOps, planHandle, reluOutputSlot).address();
            int replaysBeforeFinal = DspPlanAssertions.getTotalGraphReplays(graph);

            Map<String, INDArray> finalOutput = graph.outputDirect(Map.of("x", input), "out");
            INDArray finalResult = finalOutput.get("out");

            // 1. The committed segment replays on the admitted candidate device.
            assertTrue(DspPlanAssertions.getTotalGraphReplays(graph) > replaysBeforeFinal,
                    "the final call must replay the committed capture");
            Pointer producerStorage = planSlotSpecialPointer(nativeOps, planHandle, producerOutputSlot);
            Pointer reluStorage = planSlotSpecialPointer(nativeOps, planHandle, reluOutputSlot);
            assertEquals(candidateDevice,
                    deviceOwningPointer(nativeOps, reluStorage, elements, DataType.FLOAT),
                    "captured relu storage must live on the admitted candidate device");

            // 2. The exact in-place alias and the captured address survive replay.
            assertEquals(producerStorage.address(), reluStorage.address(),
                    "in-place relu must keep writing the producer's exact rehomed storage");
            assertEquals(replayedStorage, reluStorage.address(),
                    "replay must reuse the captured output storage");
            DspPlanAssertions.assertPointersStable(graph, "exact in-place alias capture rehome");

            // 3. Java delivery is a detached copy on the input-locality device,
            //    and the caller's device affinity is restored.
            OpaqueDataBuffer resultBuffer = finalResult.data().opaqueBuffer();
            Pointer resultStorage = nativeOps.dbSpecialBuffer(resultBuffer);
            assertTrue(resultStorage != null && !resultStorage.isNull(),
                    "Java output must own device storage");
            assertNotEquals(reluStorage.address(), resultStorage.address(),
                    "Java output must be detached from the captured plan storage");
            assertEquals(sourceDevice, nativeOps.dbDeviceId(resultBuffer),
                    "Java output must be delivered on the input-locality device");
            assertEquals(sourceDevice, Nd4j.getAffinityManager().getDeviceForCurrentThread(),
                    "outputDirect must restore the caller's device affinity");

            // 4. Every element is relu(5 + 1), and the alias never reaches the caller input.
            assertEquals(6.0f, finalResult.minNumber().floatValue(), 0.0f, "final replay minimum");
            assertEquals(6.0f, finalResult.maxNumber().floatValue(), 0.0f, "final replay maximum");
            assertEquals(5.0f, input.minNumber().floatValue(), 0.0f,
                    "in-place alias must not write the caller input");
            assertEquals(5.0f, input.maxNumber().floatValue(), 0.0f,
                    "in-place alias must not write the caller input");
            DspPlanAssertions.assertAllCapturableSegmentsReachedPhase(graph,
                    ExecutionPhase.REPLAYING, "exact in-place alias capture rehome");
            DspPlanAssertions.assertNoCaptureFailures(graph, "exact in-place alias capture rehome");
            assertTrue(DspPlanAssertions.getTotalGraphReplays(graph) > 0,
                    "the segment must capture and replay, never fall back to slot-by-slot");
        } finally {
            try {
                if (graph != null) graph.close();
            } finally {
                try {
                    Nd4j.getExecutioner().commit();
                } finally {
                    try {
                        SameDiffMemoryUtils.safeClose(pressure);
                    } finally {
                        try {
                            SameDiffMemoryUtils.safeClose(input);
                        } finally {
                            for (int device = 0; device < 2; device++)
                                Nd4j.getEnvironment().setDeviceLimit(device, originalLimits[device]);
                            InferenceSession.setDynamicShapePlanEnabled(originalDsp);
                            Nd4j.getAffinityManager().setDeviceForCurrentThread(originalDevice);
                        }
                    }
                }
            }
        }
    }

    /**
     * Capture-admission rehome must not exclude a candidate device for lacking peer access (INC-c658 rehome
     * unit, R1 variant (i)). The graph is {@code out = relu(x + w)} with {@code w} a SameDiff VARIABLE, i.e. a
     * device-managed external resident on the source device. Before the fix the rehome marks a non-peer candidate
     * ineligible because the variable lives on another non-unified device, no rehome request is issued, and the
     * capture under source-device pressure fails closed. After the fix the candidate is admitted, the rehome
     * commits, the segment replays on the candidate and every output equals the unpressured baseline.
     *
     * <p>The row is meaningful only on a non-peer pair: when the two devices can access each other the
     * {@code assumeTrue} below skips it, and the gate report must show it RAN (0 skipped) on the 3070 Ti + 4090
     * host. It reuses the pressure sizing of {@link #testCaptureRehomePreservesExactInPlaceAlias()}.
     */
    @Test
    public void testCaptureRehomeAdmitsNonPeerCandidateForDeviceManagedVariable() {
        runNonPeerVariableCaptureRehome(true);
    }

    /**
     * Variant (iii): the same row with a host-current variable, one whose host side is its only current copy
     * ({@code dbLocality == -1}). The rehome must still admit the non-peer candidate (the host-source replica). What
     * is proved is "host-current", not "host-only": a stale special buffer may remain and still occupies source-device
     * memory, which does not affect the pressure sizing because pressure is sized from the measured free memory after
     * the warmup. The row's precondition gate fails it, never passes or skips it, when the variable's host side is not
     * its only current copy at graph build time.
     */
    @Test
    public void testCaptureRehomeAdmitsNonPeerCandidateForHostCurrentVariable() {
        runNonPeerVariableCaptureRehome(false);
    }

    /**
     * Shared body of the non-peer rehome rows.
     *
     * @param variableOnDevice true: the variable is synced to the source device's special buffer before the graph
     *                         is built (variant (i)); false: its host side is the only current copy (variant (iii))
     */
    private void runNonPeerVariableCaptureRehome(boolean variableOnDevice) {
        assumeTrue(Nd4j.backends().isCudaAvailable(), "CUDA graph capture-admission rehome");
        assumeTrue(Nd4j.getAffinityManager().getNumberOfDevices() == 2,
                "requires exactly two CUDA devices");

        NativeOps nativeOps = NativeOpsHolder.getInstance().getDeviceNativeOps();
        assumeTrue(!nativeOps.isPeerAccessSupported(0, 1) || !nativeOps.isPeerAccessSupported(1, 0),
                "the row is meaningful only on a non-peer device pair");
        int sourceDevice = nativeOps.getDeviceFreeMemory(0) < nativeOps.getDeviceFreeMemory(1) ? 0 : 1;
        int candidateDevice = 1 - sourceDevice;
        final long elements = 67_108_864L; // 256 MiB FLOAT input, variable and producer output
        final long tensorBytes = elements * DataType.FLOAT.width();
        final long mib = 1024L * 1024L;
        final long leaveFreeBytes = 320L * mib;
        final long candidateReserveBytes = 1024L * mib;
        final long candidateFree = nativeOps.getDeviceFreeMemory(candidateDevice);
        assumeTrue(candidateFree > 3 * tensorBytes + candidateReserveBytes,
                "candidate GPU lacks conservative space for input, variable and output staging plus capture workspace");

        final int originalDevice = Nd4j.getAffinityManager().getDeviceForCurrentThread();
        final boolean originalDsp = InferenceSession.isDynamicShapePlanEnabled();
        final long[] originalLimits = {
                Nd4j.getEnvironment().getDeviceLimit(0),
                Nd4j.getEnvironment().getDeviceLimit(1)
        };
        SameDiff graph = null;
        INDArray input = null;
        INDArray pressure = null;
        try {
            InferenceSession.setDynamicShapePlanEnabled(true);
            for (int device = 0; device < 2; device++) {
                long physicalFree = nativeOps.getDeviceFreeMemory(device);
                long counter = Nd4j.getEnvironment().getDeviceCounter(device);
                Nd4j.getEnvironment().setDeviceLimit(device, counter + physicalFree);
            }
            Nd4j.getAffinityManager().setDeviceForCurrentThread(sourceDevice);

            // The variable is created on the source device and synced to its device buffer, so it is a
            // device-managed external resident there.
            INDArray variableValue;
            if (variableOnDevice) {
                variableValue = Nd4j.ones(DataType.FLOAT, 1, elements);
                nativeOps.dbSyncToSpecial(variableValue.data().opaqueBuffer());
                assertEquals(sourceDevice, nativeOps.dbDeviceId(variableValue.data().opaqueBuffer()),
                        "the variable must be resident on the initially assigned source device");
            } else {
                // The host side is the variable's only current copy and holds REAL host data
                // (DataTransferManagerTest.hostCurrent recipe: create from host values, then tick the host write).
                // Nd4j.ones fills on the device, which left the host copy at zero in the w2 run. The 256 MiB float[]
                // and the 256 MiB off-heap copy are small against the test JVM's -Xmx8g / maxbytes 24g
                // (platform-tests/pom.xml test.heap.size, test.offheap.size).
                float[] hostOnes = new float[(int) elements];
                Arrays.fill(hostOnes, 1.0f);
                variableValue = Nd4j.create(hostOnes, new long[]{1, elements}, 'c');
                hostOnes = null;
                OpaqueDataBuffer variableBuffer = variableValue.data().opaqueBuffer();
                nativeOps.dbTickHostWrite(variableBuffer);
                // PRECONDITION gates: when the device side is still current, or the host copy does not hold the
                // data, the row does not exercise the host-source path, so it FAILS instead of passing.
                final int observedLocality = nativeOps.dbLocality(variableBuffer);
                final Pointer observedSpecial = nativeOps.dbSpecialBuffer(variableBuffer);
                assertEquals(-1, observedLocality,
                        "precondition: the host-current variable's host side must be its only current copy before the "
                                + "graph is built (observed dbLocality=" + observedLocality + ", special buffer exists="
                                + (observedSpecial != null && !observedSpecial.isNull()) + ")");
                final float observedFirst = variableValue.getFloat(0);
                final float observedLast = variableValue.getFloat(elements - 1);
                assertTrue(observedFirst == 1.0f && observedLast == 1.0f,
                        "precondition: the host-current variable must hold 1.0 on the host (observed first="
                                + observedFirst + ", last=" + observedLast + ", dbLocality=" + observedLocality + ")");
            }

            graph = SameDiff.create();
            graph.setGraphExecutionMode(GraphExecutionMode.CUDA_GRAPHS);
            SDVariable x = graph.placeHolder("x", DataType.FLOAT, 1, elements);
            SDVariable w = graph.var("w", variableValue);
            SDVariable producer = x.add("producer", w);
            graph.nn.relu("out", producer, 0.0);
            DynamicShapePlan plan = graph.compileDynamicShapePlan("out");
            for (var slot : plan.getSlots()) slot.setTargetDeviceId(sourceDevice);
            graph.compileNativeDynamicShapePlan("out");

            input = Nd4j.ones(DataType.FLOAT, 1, elements);
            nativeOps.dbSyncToSpecial(input.data().opaqueBuffer());
            assertEquals(sourceDevice, nativeOps.dbDeviceId(input.data().opaqueBuffer()),
                    "input must be resident on the initially assigned source device");

            int inPlaceStep = -1;
            for (int i = 0; i < plan.getSlots().length; i++) {
                if ("relu".equals(plan.getSlots()[i].getOpName())) inPlaceStep = i;
            }
            assertTrue(inPlaceStep >= 0, "test graph must contain a relu slot");

            // The first call is the documented initial slot-by-slot warmup; pressure is applied only afterwards,
            // immediately before the first eligible capture attempt.
            input.assign(1.0);
            Nd4j.getExecutioner().commit();
            Map<String, INDArray> warmup = graph.outputDirect(Map.of("x", input), "out");
            assertEquals(2.0f, warmup.get("out").getFloat(0), 0.0f);
            assertEquals(2.0f, warmup.get("out").getFloat(elements - 1), 0.0f,
                    "warmup result must reach the final element before capture pressure");
            assertEquals(0, DspPlanAssertions.getTotalGraphReplays(graph),
                    "the initial warmup must not capture before pressure is applied");

            nativeOps.trimMemoryPool(sourceDevice);
            nativeOps.trimMemoryPool(sourceDevice);
            long freeAfterWarmup = nativeOps.getDeviceFreeMemory(sourceDevice);
            long pressureBytes = freeAfterWarmup - leaveFreeBytes;
            assumeTrue(pressureBytes > 64L * mib,
                    "not enough source-device headroom to force a bounded capture rejection");
            pressure = Nd4j.create(DataType.BYTE, 1, pressureBytes);
            nativeOps.dbSyncToSpecial(pressure.data().opaqueBuffer());
            assertEquals(sourceDevice, nativeOps.dbDeviceId(pressure.data().opaqueBuffer()),
                    "pressure reservation must stay on the source device");
            assertTrue(nativeOps.getDeviceFreeMemory(sourceDevice) < 384L * mib,
                    "pressure reservation must leave <384 MiB free before capture is attempted");

            for (int iteration = 2; iteration <= 5; iteration++) {
                input.assign(iteration);
                Nd4j.getExecutioner().commit();
                Map<String, INDArray> output = graph.outputDirect(Map.of("x", input), "out");
                assertEquals(iteration + 1.0f, output.get("out").getFloat(0), 0.0f,
                        "capture/replay parity at iteration " + iteration);
                assertEquals(iteration + 1.0f, output.get("out").getFloat(elements - 1), 0.0f,
                        "capture/replay tail parity at iteration " + iteration);
            }

            // The row is meaningful only if the non-peer candidate is admitted at the FIRST capture gate (the first
            // eligible capture attempt, execution 2). A source-device headroom deferral retries only after
            // retryAfter=7 executions, which exceeds this row's seven executions, so a fix that merely retries
            // would still leave the final call slot-by-slot and fail the replay assertion below.
            // The non-peer candidate must have been admitted: the segment replays from captured storage that
            // lives on the candidate device, with no capture failure and no slot-by-slot fallback.
            Pointer planHandle = DspPlanAssertions.getPlanHandleForQuery(graph);
            int reluOutputSlot = plan.getSlots()[inPlaceStep].getOutputSlotIndices()[0];
            int replaysBeforeFinal = DspPlanAssertions.getTotalGraphReplays(graph);
            Map<String, INDArray> finalOutput = graph.outputDirect(Map.of("x", input), "out");
            INDArray finalResult = finalOutput.get("out");
            assertTrue(DspPlanAssertions.getTotalGraphReplays(graph) > replaysBeforeFinal,
                    "the final call must replay the committed capture");
            Pointer reluStorage = planSlotSpecialPointer(nativeOps, planHandle, reluOutputSlot);
            assertEquals(candidateDevice,
                    deviceOwningPointer(nativeOps, reluStorage, elements, DataType.FLOAT),
                    "captured relu storage must live on the admitted non-peer candidate device");
            DspPlanAssertions.assertPointersStable(graph, "non-peer variable capture rehome");

            assertEquals(6.0f, finalResult.minNumber().floatValue(), 0.0f, "final replay minimum");
            assertEquals(6.0f, finalResult.maxNumber().floatValue(), 0.0f, "final replay maximum");
            assertEquals(5.0f, input.minNumber().floatValue(), 0.0f, "the caller input must be untouched");
            assertEquals(5.0f, input.maxNumber().floatValue(), 0.0f, "the caller input must be untouched");
            assertEquals(1.0f, variableValue.getFloat(0), 0.0f, "the variable must not be written by the rehome");
            assertEquals(sourceDevice, Nd4j.getAffinityManager().getDeviceForCurrentThread(),
                    "outputDirect must restore the caller's device affinity");
            DspPlanAssertions.assertAllCapturableSegmentsReachedPhase(graph,
                    ExecutionPhase.REPLAYING, "non-peer variable capture rehome");
            DspPlanAssertions.assertNoCaptureFailures(graph, "non-peer variable capture rehome");
            assertTrue(DspPlanAssertions.getTotalGraphReplays(graph) > 0,
                    "the segment must capture and replay, never fall back to slot-by-slot");
        } finally {
            try {
                if (graph != null) graph.close();
            } finally {
                try {
                    Nd4j.getExecutioner().commit();
                } finally {
                    try {
                        SameDiffMemoryUtils.safeClose(pressure);
                    } finally {
                        try {
                            SameDiffMemoryUtils.safeClose(input);
                        } finally {
                            for (int device = 0; device < 2; device++)
                                Nd4j.getEnvironment().setDeviceLimit(device, originalLimits[device]);
                            InferenceSession.setDynamicShapePlanEnabled(originalDsp);
                            Nd4j.getAffinityManager().setDeviceForCurrentThread(originalDevice);
                        }
                    }
                }
            }
        }
    }

    /**
     * Behavior 8: automatic placement must use each device's remaining configured
     * allocation allowance, and later placement logic must preserve that weighted split.
     */
    @Test
    public void testAutomaticPlacementHonorsPerDeviceMemoryLimits() {
        int deviceCount = Nd4j.getAffinityManager().getNumberOfDevices();
        assumeTrue(deviceCount > 1, "per-device DSP placement requires >1 CUDA device");

        int originalDevice = Nd4j.getAffinityManager().getDeviceForCurrentThread();
        NativeOps nativeOps = NativeOpsHolder.getInstance().getDeviceNativeOps();
        int preferredDevice = 0;
        long smallestPhysicalAvailable = Long.MAX_VALUE;
        for (int device = 0; device < deviceCount; device++) {
            long physicalAvailable = poolAwareAvailableMemory(nativeOps, device);
            if (physicalAvailable < smallestPhysicalAvailable) {
                preferredDevice = device;
                smallestPhysicalAvailable = physicalAvailable;
            }
        }
        long mib = 1024L * 1024L;
        long preferredMultiplier = Math.max(8L, 2L * deviceCount);
        long smallAllowance = Math.min(64L * mib,
                smallestPhysicalAvailable / (2L * preferredMultiplier));
        assumeTrue(smallAllowance >= 16L * mib,
                "insufficient free device memory for bounded placement regression");
        long preferredAllowance = smallAllowance * preferredMultiplier;
        long[] originalLimits = new long[deviceCount];
        long[] configuredLimits = new long[deviceCount];
        for (int device = 0; device < deviceCount; device++) {
            originalLimits[device] = Nd4j.getEnvironment().getDeviceLimit(device);
        }

        SameDiff single = null;
        SameDiff sharded = null;
        INDArray x = null;
        INDArray singleInput = null;
        INDArray shardedInput = null;
        INDArray ref = null;
        INDArray got = null;
        try {
            Nd4j.getAffinityManager().setDeviceForCurrentThread(0);
            x = Nd4j.rand(DataType.FLOAT, 8, 64);
            single = buildParallelMlp(64, 16, 32, 20260905L);
            sharded = buildParallelMlp(64, 16, 32, 20260905L);
            // The parallel MLP's real weights (~128 KB) are trivially small next to
            // even the smallest configured per-device allowance below (>=16 MiB); force
            // the split so this still exercises per-device budget enforcement under
            // automatic placement rather than fitting on one device.
            sharded.setForceMultiGpuSharding(true);

            singleInput = x.dup();
            ref = runOnce(single, singleInput, true);
            single.close();
            single = null;
            SameDiffMemoryUtils.safeClose(singleInput);
            singleInput = null;

            for (int device = 0; device < deviceCount; device++) {
                long allowance = device == preferredDevice ? preferredAllowance : smallAllowance;
                configuredLimits[device] = Nd4j.getEnvironment().getDeviceCounter(device) + allowance;
                Nd4j.getEnvironment().setDeviceLimit(device, configuredLimits[device]);
            }

            shardedInput = x.dup();
            got = runOnce(sharded, shardedInput, false);
            DynamicShapePlan plan = sharded.getOrCreateSession()
                    .getDynamicShapePlanExecutor().getCurrentPlan();
            assertNotNull(plan, "capped automatic run did not retain its DSP plan");
            assertUsesEveryCudaDevice(sharded);

            int preferredDeviceSlots = countAssignedSlots(plan, preferredDevice);
            log.info("Capped DSP placement: physically least-available device {} received {}MiB allowance "
                            + "versus {}MiB on peers; {}",
                    preferredDevice, preferredAllowance / mib, smallAllowance / mib,
                    plan.getDeviceAssignmentSummary());
            for (int device = 0; device < deviceCount; device++) {
                if (device != preferredDevice) {
                    assertTrue(preferredDeviceSlots > countAssignedSlots(plan, device),
                            "larger allowance must receive more slots than each smaller allowance: "
                                    + plan.getDeviceAssignmentSummary());
                }
                assertTrue(Nd4j.getEnvironment().getDeviceCounter(device) <= configuredLimits[device],
                        "device " + device + " exceeded configured allocation limit");
            }
            assertEquals(0, Nd4j.getAffinityManager().getDeviceForCurrentThread(),
                    "sharded execution must restore the caller's device");
            assertFalse(got.isNaN().any(), "capped sharded output has NaN");
            assertTrue(got.equalsWithEps(ref, 1e-3),
                    "capped sharded output must match the single-GPU reference");
            assertEquals(0, Nd4j.getNativeOps().lastErrorCode(),
                    "capped sharded execution left a native error");

            // A three-device ratio verifies cumulative apportionment without access to
            // three physical GPUs. A round-robin parallel-group rewrite changes these counts.
            Map<Integer, Long> weightedBudgets = new LinkedHashMap<>();
            weightedBudgets.put(0, 8L);
            weightedBudgets.put(1, 1L);
            weightedBudgets.put(2, 1L);
            plan.assignDevices(weightedBudgets);
            int expectedDeviceZeroSlots = (int) Math.round(0.8 * plan.getSlots().length);
            int expectedDeviceOneSlots = (int) Math.round(0.9 * plan.getSlots().length)
                    - expectedDeviceZeroSlots;
            assertEquals(expectedDeviceZeroSlots, countAssignedSlots(plan, 0),
                    "parallel-group placement must preserve the weighted device budget");
            assertEquals(expectedDeviceOneSlots, countAssignedSlots(plan, 1),
                    "second device must receive its cumulative weighted share");
            assertEquals(plan.getSlots().length - expectedDeviceZeroSlots - expectedDeviceOneSlots,
                    countAssignedSlots(plan, 2), "last device must receive only the final remainder");

            plan.assignDevices(Collections.singletonMap(preferredDevice, 1L));
            assertEquals(plan.getSlots().length, countAssignedSlots(plan, preferredDevice),
                    "a sole usable device must receive every slot");
            assertEquals(1, plan.getNumDistinctDevices(),
                    "singleton placement must report one distinct device");
        } finally {
            try {
                Nd4j.getExecutioner().commit();
                if (sharded != null) sharded.close();
                if (single != null) single.close();
                SameDiffMemoryUtils.safeClose(got);
                SameDiffMemoryUtils.safeClose(ref);
                SameDiffMemoryUtils.safeClose(shardedInput);
                SameDiffMemoryUtils.safeClose(singleInput);
                SameDiffMemoryUtils.safeClose(x);
            } finally {
                for (int device = 0; device < deviceCount; device++) {
                    Nd4j.getEnvironment().setDeviceLimit(device, originalLimits[device]);
                }
                Nd4j.getAffinityManager().setDeviceForCurrentThread(originalDevice);
            }
        }

        for (int device = 0; device < deviceCount; device++) {
            assertEquals(originalLimits[device], Nd4j.getEnvironment().getDeviceLimit(device),
                    "test must restore device " + device + " memory limit");
        }
        assertEquals(originalDevice, Nd4j.getAffinityManager().getDeviceForCurrentThread(),
                "test must restore the original caller device");
    }

    /**
     * Byte-aware placement must decode each static output's dtype from the shape-info
     * extras word. It read {@code info[rank + 2]} instead — a stride at rank >= 2, the
     * extras word itself at rank 1 — so a C-order BOOL [64, 64] output decoded its last
     * stride of 1 as BOOL, the legacy width table rejected BOOL, and every DSP compile of
     * the SmolDocling vision encoder failed with "Illegal opType for length".
     */
    @Test
    public void testBytePlacementDecodesStaticOutputDtypes() {
        assumeTrue(Nd4j.getAffinityManager().getNumberOfDevices() > 1,
                "per-device DSP placement requires >1 CUDA device");

        // Every fixed-width output is 4096 bytes. UTF8 has no fixed width, so each
        // UTF8 output is sized as the average known slot (also 4096 bytes). An even
        // two-device split therefore puts slots 0-2 on one device and 3-5 on the other.
        // The 4096-element outputs lead, so sizing by element count (BFLOAT16 and FLOAT
        // hold fewer elements than bytes) or by one fixed width moves the boundary.
        INDArray[] outputs = {
                Nd4j.create(DataType.BOOL, 64, 64),
                Nd4j.createUninitialized(DataType.INT8, new long[]{64, 64}, 'f'),
                Nd4j.create("a", "b"),
                Nd4j.create("c", "d"),
                Nd4j.create(DataType.BFLOAT16, 2, 32, 32),
                Nd4j.create(DataType.FLOAT, 1024)
        };
        // A scalar's shape info has its own layout (extras at index 3).
        INDArray[] scalarSet = {
                Nd4j.scalar(DataType.DOUBLE, 1.0),
                Nd4j.create(DataType.FLOAT, 1),
                Nd4j.create(DataType.FLOAT, 1),
                Nd4j.create(DataType.FLOAT, 1)
        };
        DynamicShapePlan plan = staticOutputPlan(outputs);
        DynamicShapePlan scalarPlan = staticOutputPlan(scalarSet);
        try {
            plan.assignDevices(Map.of(0, 1L, 1, 1L));
            DynamicShapeSlot[] slots = plan.getSlots();
            int first = slots[0].getTargetDeviceId();
            int second = slots[3].getTargetDeviceId();
            assertTrue(first >= 0 && second >= 0 && first != second,
                    "an even byte split must use both devices: " + plan.getDeviceAssignmentSummary());
            for (int s = 0; s < slots.length; s++) {
                assertEquals(s < 3 ? first : second, slots[s].getTargetDeviceId(),
                        "slot " + s + " is on the wrong side of the byte split: "
                                + plan.getDeviceAssignmentSummary());
            }

            // The three 4-byte outputs are costed at the 5-byte average, so the total is
            // 23 and the first device's half is 12: the 8-byte scalar fits, the next 5
            // bytes do not. A scalar sized smaller (unknown, or decoded from the wrong
            // word) lets slot 1 in too.
            scalarPlan.assignDevices(Map.of(0, 1L, 1, 1L));
            DynamicShapeSlot[] scalarSlots = scalarPlan.getSlots();
            assertTrue(scalarSlots[0].getTargetDeviceId() >= 0
                            && scalarSlots[1].getTargetDeviceId() >= 0
                            && scalarSlots[0].getTargetDeviceId() != scalarSlots[1].getTargetDeviceId(),
                    "the 8-byte scalar alone must fill the first device's half: "
                            + scalarPlan.getDeviceAssignmentSummary());
        } finally {
            plan.close();
            scalarPlan.close();
            for (INDArray output : outputs) SameDiffMemoryUtils.safeClose(output);
            for (INDArray output : scalarSet) SameDiffMemoryUtils.safeClose(output);
        }
    }

    /**
     * Byte-aware placement (see {@code assignDevices(Map)} around
     * "this device's byte band is full; next device takes over") sizes each non-last
     * device's band as a PROPORTIONAL SHARE of the plan's total bytes
     * ({@code round(cumulativeMem/totalMem * effectiveTotalBytes)}), which is always
     * strictly less than the plan's full byte size whenever more than one device is
     * present. A single-slot plan's {@code effectiveTotalBytes} IS that one slot's own
     * cost, so it always overflows the first device's band on its only slot and falls
     * through — device after device — until it lands on whichever device happens to be
     * LAST, even when the first (resident) device could hold the plan many times over.
     *
     * <p>A real-sized budget (gigabytes, as production {@code assignDevices()}
     * actually passes from discovered free memory) must keep a trivially small plan
     * on the first device instead.</p>
     */
    @Test
    public void testSingleSlotPlanStaysOnFirstDeviceWhenItFits() {
        assumeTrue(Nd4j.getAffinityManager().getNumberOfDevices() > 1,
                "per-device DSP placement requires >1 CUDA device");

        int originalDevice = Nd4j.getAffinityManager().getDeviceForCurrentThread();
        INDArray residencyAnchor = null;
        INDArray[] outputs = null;
        DynamicShapePlan plan = null;
        try {
            // This plan has no constant/variable inputs, so it has no weight-resident device
            // (DynamicShapePlan.weightResidentDevice) and assignDevices() orders devices by
            // capability (total memory); what other tests left allocated no longer moves it.
            // The thread device and the allocation below only keep the test's own arrays on 0.
            Nd4j.getAffinityManager().setDeviceForCurrentThread(0);
            residencyAnchor = Nd4j.create(DataType.FLOAT, 4L * 1024 * 1024); // 16MB (FLOAT)

            final long bigBudget = 8L * 1024 * 1024 * 1024; // 8 GiB: comfortably holds one 4096-byte slot
            outputs = new INDArray[]{Nd4j.create(DataType.FLOAT, 1024)}; // 4096 bytes, known static shape
            plan = staticOutputPlan(outputs);

            plan.assignDevices(Map.of(0, bigBudget, 1, bigBudget));
            DynamicShapeSlot[] slots = plan.getSlots();
            assertEquals(0, slots[0].getTargetDeviceId(),
                    "a single-slot plan that fits the first device's real budget must stay there, "
                            + "not fall through to the last device: " + plan.getDeviceAssignmentSummary());
            assertEquals(1, plan.getNumDistinctDevices(),
                    "a plan that stays entirely on one device must report one distinct device");
        } finally {
            if (plan != null) plan.close();
            if (outputs != null) for (INDArray output : outputs) SameDiffMemoryUtils.safeClose(output);
            SameDiffMemoryUtils.safeClose(residencyAnchor);
            Nd4j.getAffinityManager().setDeviceForCurrentThread(originalDevice);
        }
    }

    /**
     * Same defect, a few slots: none individually overflows the first device's real
     * budget, but the proportional byte target derived from cumulativeMem/totalMem is
     * minuscule next to a real multi-gigabyte GPU budget, so the unfixed band-fill
     * strands every slot on the last device instead of keeping the (trivially small)
     * whole plan on the first.
     */
    @Test
    public void testSmallMultiSlotPlanStaysOnFirstDeviceWhenItFits() {
        assumeTrue(Nd4j.getAffinityManager().getNumberOfDevices() > 1,
                "per-device DSP placement requires >1 CUDA device");

        int originalDevice = Nd4j.getAffinityManager().getDeviceForCurrentThread();
        INDArray residencyAnchor = null;
        INDArray[] outputs = null;
        DynamicShapePlan plan = null;
        try {
            Nd4j.getAffinityManager().setDeviceForCurrentThread(0);
            residencyAnchor = Nd4j.create(DataType.FLOAT, 4L * 1024 * 1024); // 16MB (FLOAT)

            final long bigBudget = 8L * 1024 * 1024 * 1024; // 8 GiB
            outputs = new INDArray[]{
                    Nd4j.create(DataType.FLOAT, 1024),
                    Nd4j.create(DataType.FLOAT, 1024),
                    Nd4j.create(DataType.FLOAT, 1024)
            }; // 3 x 4096 bytes = 12288 bytes total, trivially small next to 8 GiB
            plan = staticOutputPlan(outputs);

            plan.assignDevices(Map.of(0, bigBudget, 1, bigBudget));
            DynamicShapeSlot[] slots = plan.getSlots();
            for (int s = 0; s < slots.length; s++) {
                assertEquals(0, slots[s].getTargetDeviceId(),
                        "a small plan that fits the first device's real budget must stay there entirely, "
                                + "slot " + s + ": " + plan.getDeviceAssignmentSummary());
            }
            assertEquals(1, plan.getNumDistinctDevices(),
                    "a plan that stays entirely on one device must report one distinct device");
        } finally {
            if (plan != null) plan.close();
            if (outputs != null) for (INDArray output : outputs) SameDiffMemoryUtils.safeClose(output);
            SameDiffMemoryUtils.safeClose(residencyAnchor);
            Nd4j.getAffinityManager().setDeviceForCurrentThread(originalDevice);
        }
    }

    /**
     * The AUTOMATIC (no-arg) placement path — what {@code InferenceSession} actually calls on every
     * compile, via {@code assignDevices()} / {@code reassignDevices()} — must stay fit-aware the same
     * way the explicit real-budget calls above do. A trivially small plan (a handful of 4KB static
     * outputs) must not be sharded across both real CUDA devices just because a second device exists:
     * the real free-memory budget it discovers is many orders of magnitude larger than this plan's
     * known footprint, so every slot should land on one (the resident/anchor) device.
     */
    @Test
    public void testAutoAssignDevicesKeepsSmallPlanOnOneDeviceWithTwoDevicesAvailable() {
        assumeTrue(Nd4j.getAffinityManager().getNumberOfDevices() > 1,
                "per-device DSP placement requires >1 CUDA device");

        int originalDevice = Nd4j.getAffinityManager().getDeviceForCurrentThread();
        INDArray residencyAnchor = null;
        INDArray[] outputs = null;
        DynamicShapePlan plan = null;
        try {
            // As in the explicit-budget tests above: a plan without constant/variable inputs has
            // no weight-resident device, so assignDevices() orders devices by capability, and
            // the automatic path queries the SAME real device free memory.
            Nd4j.getAffinityManager().setDeviceForCurrentThread(0);
            residencyAnchor = Nd4j.create(DataType.FLOAT, 4L * 1024 * 1024); // 16MB (FLOAT)

            outputs = new INDArray[]{
                    Nd4j.create(DataType.FLOAT, 1024),
                    Nd4j.create(DataType.FLOAT, 1024)
            }; // 2 x 4096 bytes, trivially small next to any real device's free memory
            plan = staticOutputPlan(outputs);

            // The automatic, no-arg path: this is what InferenceSession and
            // SameDiff.reassignDynamicShapePlanDevices() actually call in production.
            plan.assignDevices();

            assertEquals(1, plan.getNumDistinctDevices(),
                    "a trivially small plan must stay on one device under automatic placement "
                            + "even with 2+ real devices available: " + plan.getDeviceAssignmentSummary());
            DynamicShapeSlot[] slots = plan.getSlots();
            int firstDevice = slots[0].getTargetDeviceId();
            for (int s = 0; s < slots.length; s++) {
                assertEquals(firstDevice, slots[s].getTargetDeviceId(),
                        "every slot of a fitting plan must share the same device under automatic "
                                + "placement, slot " + s + ": " + plan.getDeviceAssignmentSummary());
            }
        } finally {
            if (plan != null) plan.close();
            if (outputs != null) for (INDArray output : outputs) SameDiffMemoryUtils.safeClose(output);
            SameDiffMemoryUtils.safeClose(residencyAnchor);
            Nd4j.getAffinityManager().setDeviceForCurrentThread(originalDevice);
        }
    }

    /** A plan of zero-input slots, one per array, each declaring that array's shape info. */
    private static DynamicShapePlan staticOutputPlan(INDArray[] outputs) {
        DynamicShapeSlot[] slots = new DynamicShapeSlot[outputs.length];
        for (int s = 0; s < outputs.length; s++) {
            slots[s] = DynamicShapeSlot.builder()
                    .opName("static_output_" + s)
                    .outputSlotIndices(new int[]{s})
                    .staticOutputShapeInfos(new long[][]{outputs[s].shapeInfoJava()})
                    .build();
        }
        int[][] releaseAtStep = new int[slots.length][0];
        return new DynamicShapePlan(slots, slots.length, releaseAtStep, new OpContext[slots.length],
                new String[0], Collections.emptySet(), Collections.emptyMap(), false);
    }

    /**
     * clearReplicaCaches() between pages frees the executor's cross-device constant replicas.
     * The next page must migrate a fresh replica and rebind the native context to it; a
     * context still holding the closed replica replays freed memory.
     */
    @Test
    public void testClearReplicaCachesBetweenPages() {
        runClearReplicaCachesBetweenPages(false, false);
    }

    /**
     * The same, with the replica feeding a reshape: the native view slot installed over the
     * freed replica must be re-minted over the fresh one instead of replaying its dead parent.
     */
    @Test
    public void testClearReplicaCachesBetweenPagesUnderView() {
        runClearReplicaCachesBetweenPages(true, false);
    }

    /**
     * The same, entering each page through executeSteadyState(). That decode entry skips the
     * protected-weight refresh, so it must notice the destroyed pin itself and fall back to
     * execute() instead of replaying the capture taken over the freed replica.
     */
    @Test
    public void testClearReplicaCachesBetweenPagesSteadyState() {
        runClearReplicaCachesBetweenPages(false, true);
    }

    private void runClearReplicaCachesBetweenPages(boolean viewOfBias, boolean steadyState) {
        assumeTrue(Nd4j.getAffinityManager().getNumberOfDevices() == 2, "requires two devices");
        NativeOps nativeOps = NativeOpsHolder.getInstance().getDeviceNativeOps();
        int originalDevice = Nd4j.getAffinityManager().getDeviceForCurrentThread();
        boolean originalDsp = InferenceSession.isDynamicShapePlanEnabled();
        int diagMask = nativeOps.dspDiagGetEnabledMask(), diagLevel = nativeOps.dspDiagGetLevel();
        final int width = 64;
        float[] biasValues = new float[width];
        for (int i = 0; i < width; i++) biasValues[i] = 0.25f * (i + 1);
        SameDiff sd = null;
        List<INDArray> owned = new ArrayList<>();
        try {
            InferenceSession.setDynamicShapePlanEnabled(true);
            if (steadyState) {
                // EXECUTE records which path the native decode entry took.
                DspDiagnostics.setCategories(diagMask | DspDiagnostics.EXECUTE);
                DspDiagnostics.setLevel(DspDiagnostics.LEVEL_FULL);
            }
            // The bias constant lives on device 1; every slot executes on device 0.
            Nd4j.getAffinityManager().setDeviceForCurrentThread(1);
            INDArray bias = Nd4j.create(biasValues,
                    viewOfBias ? new long[]{width} : new long[]{1, width}, DataType.FLOAT);
            owned.add(bias);
            nativeOps.dbSyncToSpecial(bias.data().opaqueBuffer());
            assertEquals(1, nativeOps.dbDeviceId(bias.data().opaqueBuffer()));
            Nd4j.getAffinityManager().setDeviceForCurrentThread(0);
            Nd4j.getRandom().setSeed(42);
            INDArray weight = Nd4j.rand(DataType.FLOAT, width, width).muli(0.1);
            INDArray x = Nd4j.rand(DataType.FLOAT, 8, width);
            INDArray localBias = Nd4j.create(biasValues, new long[]{1, width}, DataType.FLOAT);
            INDArray expected = x.mmul(weight).addiRowVector(localBias);
            double[][] javaReference = javaMatmul(javaMatrix(x), weight);
            double[] javaBias = javaValues(bias);
            for (double[] row : javaReference) {
                for (int col = 0; col < width; col++) row[col] += javaBias[col];
            }
            owned.addAll(List.of(weight, x, localBias, expected));
            sd = SameDiff.create();
            SDVariable in = sd.placeHolder("x", DataType.FLOAT, -1, width);
            SDVariable b = sd.constant("b", bias);
            in.mmul(sd.constant("w", weight)).add("out", viewOfBias ? b.reshape(1, width) : b);
            DynamicShapePlan plan = sd.compileDynamicShapePlan("out");
            if (viewOfBias) {
                assertTrue(Arrays.stream(plan.getSlots()).anyMatch(s -> "reshape".equals(s.getOpName())),
                        "the bias must feed a reshape slot");
            }
            for (var slot : plan.getSlots()) slot.setTargetDeviceId(0);
            sd.compileNativeDynamicShapePlan("out");

            INDArray previousReplica = null;
            int replaysBefore = 0;
            int[] segmentReplays = new int[0];
            // Several pages: the allocator often hands a freed replica's DataBuffer, NDArray and
            // device addresses to its successor, so pointer equality cannot tell the two apart.
            for (int page = 0; page < 5; page++) {
                for (int call = 0; call < REPLAY_ITERATIONS; call++) {
                    Nd4j.getAffinityManager().setDeviceForCurrentThread(0);
                    // The decode entry takes a page's first call, which follows the replica's
                    // free, and its last call, when every pin is intact.
                    boolean decode = steadyState && (call == 0 ? page > 0 : call == REPLAY_ITERATIONS - 1);
                    INDArray got = decode
                            ? executeSteadyState(sd, x, call == 0, "page " + page + " call " + call)
                            : sd.output(Map.of("x", x), "out").get("out");
                    try {
                        assertTrue(expected.equalsWithEps(got, 1e-4), "page " + page + " call " + call);
                        assertJavaMatrix(javaReference, got, 1e-4, "constant replica page=" + page + " call=" + call);
                    } finally {
                        SameDiffMemoryUtils.safeClose(got);
                    }
                    if (call > 0) continue;
                    // A segment's replay count belongs to its current capture. The first call
                    // after the replica was freed must not replay a capture taken over it, even
                    // when the successor landed at the same addresses.
                    for (int s = 0; s < segmentReplays.length; s++) {
                        int now = DspPlanAssertions.getSegmentReplayCount(sd, s);
                        assertTrue(segmentReplays[s] == 0 || now <= segmentReplays[s],
                                "page " + page + ": segment " + s + " replayed a capture taken over the freed replica ("
                                        + segmentReplays[s] + " -> " + now + " replays)");
                    }
                }
                DynamicShapePlanExecutor executor = sd.getOrCreateSession().getDynamicShapePlanExecutor();
                assertTrue(executor.isShapesFrozen(), "page " + page + " must reach the frozen fast path");
                int biasIndex = Arrays.asList(executor.getCurrentPlan().getExternalInputKeys()).indexOf("b");
                assertTrue(biasIndex >= 0, "the bias constant must be an external input");
                INDArray replica = nativeConstantReplicas(executor).get(biasIndex);
                assertNotNull(replica, "page " + page + " must migrate the device-1 bias");
                assertNotSame(bias, replica);
                assertFalse(replica.wasClosed());
                assertEquals(0, nativeOps.dbDeviceId(replica.data().opaqueBuffer()));
                assertEquals(1, nativeOps.dbDeviceId(bias.data().opaqueBuffer()),
                        "migration must copy the caller's constant, not move it");
                assertArrayEquals(javaBias, javaValues(replica), 0.0, "replicated constant page=" + page);
                if (previousReplica != null) {
                    assertNotSame(previousReplica, replica, "page " + page + " kept the cleared replica");
                }
                INDArray[] inputs = executor.getExternalInputsSnapshot();
                assertTrue(DynamicShapePlanExecutor.areExternalInputsReusable(inputs),
                        "page " + page + ": every bound external input must be open");
                assertSame(replica, inputs[biasIndex]);
                OpaqueContext ctx = executor.getCachedOpContext();
                // Borrowed from the context: no deallocator, so never close it.
                OpaqueNDArray bound = nativeOps.getInputArrayNative(ctx, biasIndex);
                assertEquals(nativeArray(replica.getOrCreateOpaqueNDArray()), nativeArray(bound),
                        "page " + page + ": the native context must bind the live replica");
                int replays = DspPlanAssertions.getTotalGraphReplays(sd);
                assertTrue(replays > replaysBefore, "page " + page + " must reach graph replay");
                replaysBefore = replays;
                segmentReplays = new int[nativeOps.getPlanSegmentCount(DspPlanAssertions.getPlanHandleForQuery(sd))];
                for (int s = 0; s < segmentReplays.length; s++) {
                    segmentReplays[s] = DspPlanAssertions.getSegmentReplayCount(sd, s);
                }
                assertTrue(Arrays.stream(segmentReplays).anyMatch(r -> r > 0),
                        "page " + page + " must end on a live capture");

                executor.clearReplicaCaches();
                assertTrue(replica.wasClosed(), "clearReplicaCaches must free the replica");
                assertTrue(nativeConstantReplicas(executor).isEmpty());
                previousReplica = replica;
            }
            DspPlanAssertions.assertNoCaptureFailures(sd, "clearReplicaCaches between pages"
                    + (viewOfBias ? " under a view" : "") + (steadyState ? " through executeSteadyState" : ""));
        } finally {
            try {
                if (sd != null) sd.close();
            } finally {
                for (INDArray array : owned) SameDiffMemoryUtils.safeClose(array);
                InferenceSession.setDynamicShapePlanEnabled(originalDsp);
                Nd4j.getAffinityManager().setDeviceForCurrentThread(originalDevice);
                if (steadyState) {
                    DspDiagnostics.setCategories(diagMask);
                    DspDiagnostics.setLevel(diagLevel);
                }
                SameDiffMemoryUtils.reclaimClosedGraphResources();
            }
        }
    }

    /**
     * One call through the native decode entry. It must take the FAST path while every pin
     * the plan trusts is alive, and fall back to execute() once one of them was destroyed.
     */
    private static INDArray executeSteadyState(SameDiff sd, INDArray x, boolean pinDestroyed, String label) {
        DynamicShapePlanExecutor executor = sd.getOrCreateSession().getDynamicShapePlanExecutor();
        DspDiagnostics.clear(); // Only diagnostic events, never the live plan.
        INDArray got = executor.executeSteadyState(executor.getCurrentPlan(), Map.of("x", x)).get("out");
        Matcher gate = Pattern.compile("\\[DSP_GATE\\][^\"]*").matcher(DspDiagnostics.getJsonReport());
        List<String> gates = new ArrayList<>();
        while (gate.find()) gates.add(gate.group());
        assertEquals(1, gates.size(), label + ": one native gate decision per call: " + gates);
        if (pinDestroyed) {
            assertTrue(gates.get(0).startsWith("[DSP_GATE] FALLBACK execute()")
                            && gates.get(0).contains("pinDestroyed=1"),
                    label + " follows the freed replica and must fall back to execute(): " + gates);
        } else {
            assertTrue(gates.get(0).startsWith("[DSP_GATE] FAST executeSteadyState()"),
                    label + " must take the native FAST path: " + gates);
        }
        return got;
    }

    /**
     * The {@code sd::NDArray*} behind a wrapper. OpaqueNDArray is a JavaCPP {@code @ByVal}
     * handle: {@code address()} is the cell holding the pointer, and every native call that
     * returns one allocates a new cell.
     */
    private static long nativeArray(OpaqueNDArray handle) {
        return handle == null || handle.isNull() ? 0 : new LongPointer(handle).get(0L);
    }
}
