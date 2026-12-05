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
package org.eclipse.deeplearning4j.nd4j.backends;

import lombok.extern.slf4j.Slf4j;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.diagnostics.DspDiagnostics;
import org.nd4j.autodiff.samediff.execution.DspPlanAssertions;
import org.nd4j.common.config.ND4JSystemProperties;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.device.DeviceType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.impl.transforms.custom.LayerNorm;
import org.nd4j.linalg.api.ops.impl.transforms.custom.LogSoftMax;
import org.nd4j.linalg.api.ops.impl.transforms.custom.RmsNorm;
import org.nd4j.linalg.api.ops.impl.transforms.custom.SoftMax;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.indexing.INDArrayIndex;
import org.nd4j.linalg.indexing.NDArrayIndex;
import org.nd4j.nativeblas.MultiBackendNativeOpsHolder;
import org.nd4j.nativeblas.NativeOps;
import org.nd4j.nativeblas.NativeOpsHolder;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.function.IntFunction;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Shape coverage for the block-per-row Vulkan row kernels (the CUDA shape: a
 * workgroup per row or per block of short rows, lanes striding the row with
 * coalesced reads, a workgroup tree reduction in the accumulator type, a second
 * lane pass that normalizes / writes, argmax ties resolved to the lowest index,
 * and the two-stage partial + finalize reduce for long single-output
 * reductions).
 *
 * <p>Ops: rms_norm, layer_norm, softmax, log_softmax, reduce_sum, reduce_mean,
 * reduce_max, argmax and reduce_norm2. Row lengths 1, 7, 255, 256, 257, 4096 and
 * 151937 plus many short rows; last and non-last axes; F-order and offset
 * views; f16 / bf16 inputs with f32 accumulation.</p>
 *
 * <p>Every case is a one-op SameDiff graph compiled into a DSP plan that must
 * replay on Vulkan with changing input data and no slot-by-slot or fallback
 * execution. Row ops are exactly one compute dispatch; single-output
 * reductions longer than 32 elements per workgroup invocation are the
 * two-dispatch split (always the case for 151937 elements, whose workgroup would
 * have to exceed 4747 invocations to stay single-stage). References are pure
 * Java and accumulate in double. Input values are k/64 with |k| <= 32, exact in
 * f32, f16 and bf16, and with only 65 distinct values every long argmax row has
 * many tied maxima.</p>
 *
 * <p>Run from platform-tests (needs a Vulkan device and HAVE_MLIR=1):</p>
 * <pre>
 *   /home/agibsonccc/dev-apps/mvn/bin/mvn -Ptest-vulkan -Dnd4j.dsp.graphExecutionMode=VULKAN -Dtest=VulkanRowReductionShapesTest test
 * </pre>
 */
@Slf4j
@Tag(TagNames.VULKAN)
@DisplayName("Vulkan block-per-row norms, softmax and reductions: shapes, axes, layouts, dtypes")
public class VulkanRowReductionShapesTest {

    private static final String VULKAN_BINDINGS_CLASS =
            "org.nd4j.linalg.vulkan.bindings.Nd4jVulkan";
    private static final String OUTPUT = "out";
    /** Step 0 captures; every later step replays the captured dispatches with new data. */
    private static final int STEPS = 4;
    /** Row lengths every row op and reduction is checked at. */
    private static final int[] ROW_LENGTHS = {1, 7, 255, 256, 257, 4096, 151937};
    /** Lengths at or below this are single-dispatch even at a 128-invocation workgroup. */
    private static final long SINGLE_STAGE_MAX = 32L * 128L;
    /** Lengths at or above this are split for any workgroup of at most 4747 invocations. */
    private static final long ALWAYS_SPLIT_MIN = 151937L;
    private static final double EPS = 1.0e-5;

    private static NativeOps nativeOps;
    private static int selectedDeviceId;
    private static String selectedDeviceName;

    @BeforeAll
    static void setupVulkan() {
        assertNotNull(Nd4j.getBackend(),
                "The Vulkan test profile did not initialize an ND4J backend");
        NativeOps activeOps = NativeOpsHolder.getInstance().getDeviceNativeOps();
        assertNotNull(activeOps, "The Vulkan test profile did not initialize NativeOps");
        assertEquals(VULKAN_BINDINGS_CLASS, activeOps.getClass().getName(),
                "VulkanRowReductionShapesTest must run through the Vulkan backend (-Ptest-vulkan)");
        nativeOps = MultiBackendNativeOpsHolder.getInstance()
                .getOpsForDeviceType(DeviceType.VULKAN_GPU);
        assertSame(activeOps, nativeOps,
                "NativeOpsHolder and the multi-backend registry must share one Vulkan binding");

        VulkanTestDevices.Selection selection = VulkanTestDevices.select(nativeOps);
        assertNotNull(selection, "VulkanRowReductionShapesTest requires an enumerated Vulkan device");
        selectedDeviceId = selection.deviceId();
        selectedDeviceName = selection.deviceName();
        selection.activate();
        assertEquals("VULKAN",
                System.getProperty(ND4JSystemProperties.DSP_GRAPH_EXECUTION_MODE),
                "Run with -Dnd4j.dsp.graphExecutionMode=VULKAN");
        log.info("VulkanRowReductionShapesTest selected device[{}]='{}'",
                selectedDeviceId, selectedDeviceName);
    }

    // ── tolerances ──────────────────────────────────────────────────────────

    private static final class Tol {
        final float abs;
        final float rel;

        Tol(float abs, float rel) {
            this.abs = abs;
            this.rel = rel;
        }
    }

    /** Normalized outputs of magnitude ~1..4. */
    private static Tol normTol(DataType t) {
        switch (t) {
            case HALF: return new Tol(4.0e-3f, 2.0e-3f);
            case BFLOAT16: return new Tol(3.0e-2f, 1.0e-2f);
            default: return new Tol(2.0e-4f, 2.0e-4f);
        }
    }

    /** Probabilities down to ~1/151937: relative error dominates. */
    private static Tol softmaxTol(DataType t) {
        switch (t) {
            case HALF: return new Tol(1.0e-6f, 3.0e-3f);
            case BFLOAT16: return new Tol(1.0e-6f, 1.6e-2f);
            default: return new Tol(1.0e-9f, 2.0e-4f);
        }
    }

    /** Log-probabilities of magnitude up to ~13. */
    private static Tol logSoftmaxTol(DataType t) {
        switch (t) {
            case HALF: return new Tol(8.0e-3f, 2.0e-3f);
            case BFLOAT16: return new Tol(6.0e-2f, 1.0e-2f);
            default: return new Tol(2.0e-4f, 2.0e-5f);
        }
    }

    /** Sums / means / max / norm2 rounded to the output type. */
    private static Tol reduceTol(DataType t) {
        switch (t) {
            case HALF: return new Tol(2.0e-3f, 2.0e-3f);
            case BFLOAT16: return new Tol(2.0e-2f, 1.0e-2f);
            default: return new Tol(1.0e-5f, 2.0e-5f);
        }
    }

    private static final Tol EXACT = new Tol(0.0f, 0.0f);

    // ── rms_norm ────────────────────────────────────────────────────────────

    @Test
    @DisplayName("rms_norm: every row length, many short rows, rank 1 and rank 3, f16 / bf16")
    void rmsNormShapes() {
        for (int n : ROW_LENGTHS) {
            runRowOp(RowOp.RMS_NORM, "rms_norm [3," + n + "]", DataType.FLOAT,
                    new long[]{3, n}, 1, Layout.DENSE_C);
        }
        runRowOp(RowOp.RMS_NORM, "rms_norm many short rows [100000,7]", DataType.FLOAT,
                new long[]{100000, 7}, 1, Layout.DENSE_C);
        runRowOp(RowOp.RMS_NORM, "rms_norm many rows [4400000,3] (grid-strides at <= 256 invocations)",
                DataType.FLOAT, new long[]{4400000, 3}, 1, Layout.DENSE_C);
        runRowOp(RowOp.RMS_NORM, "rms_norm rank 1 [4096]", DataType.FLOAT,
                new long[]{4096}, 0, Layout.DENSE_C);
        runRowOp(RowOp.RMS_NORM, "rms_norm decode rank 3 [1,1,2048]", DataType.FLOAT,
                new long[]{1, 1, 2048}, 2, Layout.DENSE_C);
        runRowOp(RowOp.RMS_NORM, "rms_norm rank 3 [2,5,257]", DataType.FLOAT,
                new long[]{2, 5, 257}, 2, Layout.DENSE_C);
        runRowOp(RowOp.RMS_NORM, "rms_norm f16 [4,4096]", DataType.HALF,
                new long[]{4, 4096}, 1, Layout.DENSE_C);
        runRowOp(RowOp.RMS_NORM, "rms_norm bf16 [5,257]", DataType.BFLOAT16,
                new long[]{5, 257}, 1, Layout.DENSE_C);
        runRowOp(RowOp.RMS_NORM, "rms_norm F-order [257,255]", DataType.FLOAT,
                new long[]{257, 255}, 1, Layout.FORTRAN);
        runRowOp(RowOp.RMS_NORM, "rms_norm offset view [33,4096]", DataType.FLOAT,
                new long[]{33, 4096}, 1, Layout.OFFSET);
    }

    // ── layer_norm ──────────────────────────────────────────────────────────

    @Test
    @DisplayName("layer_norm: every row length, rank 3 channels-last, f16 / bf16, F-order and offset views")
    void layerNormShapes() {
        for (int n : ROW_LENGTHS) {
            runRowOp(RowOp.LAYER_NORM, "layer_norm [3," + n + "]", DataType.FLOAT,
                    new long[]{3, n}, 1, Layout.DENSE_C);
        }
        runRowOp(RowOp.LAYER_NORM, "layer_norm many short rows [100000,7]", DataType.FLOAT,
                new long[]{100000, 7}, 1, Layout.DENSE_C);
        runRowOp(RowOp.LAYER_NORM, "layer_norm rank 3 [2,5,256]", DataType.FLOAT,
                new long[]{2, 5, 256}, 2, Layout.DENSE_C);
        runRowOp(RowOp.LAYER_NORM, "layer_norm f16 [4,4096]", DataType.HALF,
                new long[]{4, 4096}, 1, Layout.DENSE_C);
        runRowOp(RowOp.LAYER_NORM, "layer_norm bf16 [5,257]", DataType.BFLOAT16,
                new long[]{5, 257}, 1, Layout.DENSE_C);
        runRowOp(RowOp.LAYER_NORM, "layer_norm F-order [257,255]", DataType.FLOAT,
                new long[]{257, 255}, 1, Layout.FORTRAN);
        runRowOp(RowOp.LAYER_NORM, "layer_norm offset view [33,4096]", DataType.FLOAT,
                new long[]{33, 4096}, 1, Layout.OFFSET);
    }

    // ── softmax / log_softmax ───────────────────────────────────────────────

    @Test
    @DisplayName("softmax: every row length, non-last axes, f16 / bf16, F-order and offset views")
    void softmaxShapes() {
        runSoftmaxFamily(RowOp.SOFTMAX);
    }

    @Test
    @DisplayName("log_softmax: every row length, non-last axes, f16 / bf16, F-order and offset views")
    void logSoftmaxShapes() {
        runSoftmaxFamily(RowOp.LOG_SOFTMAX);
    }

    private void runSoftmaxFamily(RowOp op) {
        final String name = op.opName;
        for (int n : ROW_LENGTHS) {
            runRowOp(op, name + " [2," + n + "]", DataType.FLOAT,
                    new long[]{2, n}, 1, Layout.DENSE_C);
        }
        runRowOp(op, name + " vocab [1,151936]", DataType.FLOAT,
                new long[]{1, 151936}, 1, Layout.DENSE_C);
        runRowOp(op, name + " many short rows [100000,7]", DataType.FLOAT,
                new long[]{100000, 7}, 1, Layout.DENSE_C);
        runRowOp(op, name + " axis 0 [257,7]", DataType.FLOAT,
                new long[]{257, 7}, 0, Layout.DENSE_C);
        runRowOp(op, name + " middle axis [3,4096,5]", DataType.FLOAT,
                new long[]{3, 4096, 5}, 1, Layout.DENSE_C);
        runRowOp(op, name + " rank 1 [255]", DataType.FLOAT,
                new long[]{255}, 0, Layout.DENSE_C);
        runRowOp(op, name + " f16 [4,4096]", DataType.HALF,
                new long[]{4, 4096}, 1, Layout.DENSE_C);
        runRowOp(op, name + " bf16 [3,257]", DataType.BFLOAT16,
                new long[]{3, 257}, 1, Layout.DENSE_C);
        runRowOp(op, name + " bf16 axis 0 [256,9]", DataType.BFLOAT16,
                new long[]{256, 9}, 0, Layout.DENSE_C);
        runRowOp(op, name + " F-order [257,255]", DataType.FLOAT,
                new long[]{257, 255}, 1, Layout.FORTRAN);
        runRowOp(op, name + " F-order axis 0 [257,255]", DataType.FLOAT,
                new long[]{257, 255}, 0, Layout.FORTRAN);
        runRowOp(op, name + " offset view [33,4096]", DataType.FLOAT,
                new long[]{33, 4096}, 1, Layout.OFFSET);
    }

    // ── reductions ──────────────────────────────────────────────────────────

    @Test
    @DisplayName("reduce_sum / reduce_mean / reduce_max / reduce_norm2: rows, full tensors, axes, keepDims")
    void reductionShapes() {
        for (Reduction r : new Reduction[]{Reduction.SUM, Reduction.MEAN, Reduction.MAX,
                Reduction.NORM2}) {
            runReductionSuite(r);
        }
    }

    @Test
    @DisplayName("argmax: lowest index wins every tie; rows, full tensors, axes, keepDims, bf16")
    void argmaxShapes() {
        runReductionSuite(Reduction.ARGMAX);
        // Constant rows: every element ties, the answer is index 0 of every row.
        runReduction(Reduction.ARGMAX, "argmax constant rows [5,4096]", DataType.FLOAT,
                new long[]{5, 4096}, new int[]{1}, false, Layout.DENSE_C,
                (step, shape) -> filled(shape, 0.25f));
        // Two maxima per row, far apart: the lower one must win.
        runReduction(Reduction.ARGMAX, "argmax paired maxima [7,151937]", DataType.FLOAT,
                new long[]{7, 151937}, new int[]{1}, false, Layout.DENSE_C,
                (step, shape) -> pairedMaxima(step, shape));
        runReduction(Reduction.ARGMAX, "argmax paired maxima full vocab [151937]", DataType.FLOAT,
                new long[]{151937}, null, false, Layout.DENSE_C,
                (step, shape) -> pairedMaxima(step, shape));
        runReduction(Reduction.ARGMAX, "argmax paired maxima bf16 [3,257]", DataType.BFLOAT16,
                new long[]{3, 257}, new int[]{1}, false, Layout.DENSE_C,
                (step, shape) -> pairedMaxima(step, shape));
    }

    private void runReductionSuite(Reduction r) {
        final String name = r.opName;
        for (int n : ROW_LENGTHS) {
            runReduction(r, name + " rows [3," + n + "] axis 1", DataType.FLOAT,
                    new long[]{3, n}, new int[]{1}, false, Layout.DENSE_C, null);
            runReduction(r, name + " full [" + n + "]", DataType.FLOAT,
                    new long[]{n}, null, false, Layout.DENSE_C, null);
        }
        runReduction(r, name + " decode row [1,151937] axis 1 keepDims", DataType.FLOAT,
                new long[]{1, 151937}, new int[]{1}, true, Layout.DENSE_C, null);
        runReduction(r, name + " many short rows [100000,7] axis 1", DataType.FLOAT,
                new long[]{100000, 7}, new int[]{1}, false, Layout.DENSE_C, null);
        runReduction(r, name + " axis 0 [4096,7]", DataType.FLOAT,
                new long[]{4096, 7}, new int[]{0}, false, Layout.DENSE_C, null);
        runReduction(r, name + " middle axis [3,257,5] keepDims", DataType.FLOAT,
                new long[]{3, 257, 5}, new int[]{1}, true, Layout.DENSE_C, null);
        if (r != Reduction.ARGMAX) {
            runReduction(r, name + " axes {0,2} [7,9,255]", DataType.FLOAT,
                    new long[]{7, 9, 255}, new int[]{0, 2}, false, Layout.DENSE_C, null);
            runReduction(r, name + " full rank 2 [389,391]", DataType.FLOAT,
                    new long[]{389, 391}, null, false, Layout.DENSE_C, null);
        }
        runReduction(r, name + " f16 rows [4,4096] axis 1", DataType.HALF,
                new long[]{4, 4096}, new int[]{1}, false, Layout.DENSE_C, null);
        runReduction(r, name + " bf16 rows [5,257] axis 1", DataType.BFLOAT16,
                new long[]{5, 257}, new int[]{1}, false, Layout.DENSE_C, null);
        runReduction(r, name + " f16 full [151937]", DataType.HALF,
                new long[]{151937}, null, false, Layout.DENSE_C, null);
        runReduction(r, name + " F-order [257,255] axis 1", DataType.FLOAT,
                new long[]{257, 255}, new int[]{1}, false, Layout.FORTRAN, null);
        runReduction(r, name + " F-order [257,255] axis 0", DataType.FLOAT,
                new long[]{257, 255}, new int[]{0}, false, Layout.FORTRAN, null);
        runReduction(r, name + " offset view [33,4096] axis 1", DataType.FLOAT,
                new long[]{33, 4096}, new int[]{1}, false, Layout.OFFSET, null);
    }

    // ── decode throughput ───────────────────────────────────────────────────

    @Test
    @DisplayName("perf: rms_norm [1,2048] and softmax [1,151936] replay us/op (prints, no floor)")
    void decodeRowOpThroughput() {
        measure("rms_norm [1,2048]", new long[]{1, 2048}, RowOp.RMS_NORM);
        measure("softmax [1,151936]", new long[]{1, 151936}, RowOp.SOFTMAX);
    }

    private void measure(String label, long[] shape, RowOp op) {
        assertEquals(1, nativeOps.setDevice(selectedDeviceId), label + ": setDevice must succeed");
        final int axis = shape.length - 1;
        SameDiff sd = SameDiff.create();
        try {
            Map<String, SDVariable> vars = new LinkedHashMap<>();
            Map<String, INDArray> inputs = new LinkedHashMap<>();
            vars.put("x", sd.placeHolder("x", DataType.FLOAT, shape));
            inputs.put("x", Nd4j.create(values(0, 1, shape), shape, DataType.FLOAT));
            if (op.hasGain) {
                long[] gShape = {shape[axis]};
                vars.put("g", sd.placeHolder("g", DataType.FLOAT, gShape));
                inputs.put("g", Nd4j.create(gain(0, gShape), gShape, DataType.FLOAT));
            }
            SDVariable out = op.build(sd, vars, axis);
            sd.updateVariableNameAndReference(out, OUTPUT);
            sd.getSessions().clear();
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);
            sd.setDspFallbackToAutoIfTritonUnavailable(false);
            sd.compileDynamicShapePlan(OUTPUT).assignDevices(Collections.singletonMap(
                    Nd4j.getAffinityManager().getDeviceForCurrentThread(), 1L));

            INDArray first = null;
            for (int warm = 0; warm < 10; warm++) {
                first = sd.output(inputs, OUTPUT).get(OUTPUT);
            }
            assertNotNull(first, label + ": no output");
            float[] expected = rowOracle(op, values(0, 1, shape),
                    op.hasGain ? gain(0, new long[]{shape[axis]}) : null, shape, axis);
            Tol tol = op.tolerance(DataType.FLOAT);
            assertClose(expected, first.dup('c').toFloatVector(), tol.abs, tol.rel,
                    "perf " + label + " numerical result");
            DspPlanAssertions.assertFullyReplaying(sd, "perf " + label);
            DspPlanAssertions.assertNoSlotBySlotFallback(sd, "perf " + label);

            final int iterations = 200;
            long start = System.nanoTime();
            for (int iteration = 0; iteration < iterations; iteration++) {
                sd.output(inputs, OUTPUT);
            }
            long elapsed = System.nanoTime() - start;
            String line = String.format(Locale.ROOT,
                    "VulkanRowReductionShapesTest perf: %s f32 on '%s': %.1f us/op "
                            + "(includes SameDiff output() host overhead)",
                    label, selectedDeviceName, elapsed / 1.0e3 / iterations);
            log.info(line);
            System.out.println(line);
        } finally {
            sd.close();
        }
    }

    // ── case builders ───────────────────────────────────────────────────────

    private enum Layout { DENSE_C, FORTRAN, OFFSET }

    private enum RowOp {
        RMS_NORM("rms_norm", true),
        LAYER_NORM("layer_norm", true),
        SOFTMAX("softmax", false),
        LOG_SOFTMAX("log_softmax", false);

        final String opName;
        final boolean hasGain;

        RowOp(String opName, boolean hasGain) {
            this.opName = opName;
            this.hasGain = hasGain;
        }

        SDVariable build(SameDiff sd, Map<String, SDVariable> v, int axis) {
            switch (this) {
                case RMS_NORM:
                    return new RmsNorm(sd, v.get("x"), v.get("g"), EPS).outputVariable();
                case LAYER_NORM:
                    // Channels-last: the gain dimension is the normalized last axis.
                    return new LayerNorm(sd, v.get("x"), v.get("g"), false, axis)
                            .outputVariable();
                case SOFTMAX:
                    return new SoftMax(sd, new SDVariable[]{v.get("x")}, axis).outputVariable();
                case LOG_SOFTMAX:
                    return new LogSoftMax(sd, v.get("x"), axis).outputVariable();
                default:
                    throw new IllegalArgumentException(name());
            }
        }

        Tol tolerance(DataType t) {
            switch (this) {
                case SOFTMAX: return softmaxTol(t);
                case LOG_SOFTMAX: return logSoftmaxTol(t);
                default: return normTol(t);
            }
        }
    }

    private enum Reduction {
        SUM("reduce_sum"), MEAN("reduce_mean"), MAX("reduce_max"), NORM2("reduce_norm2"),
        ARGMAX("argmax");

        final String opName;

        Reduction(String opName) {
            this.opName = opName;
        }

        SDVariable build(SameDiff sd, SDVariable x, boolean keepDims, long[] dims) {
            switch (this) {
                case SUM: return sd.sum(x, keepDims, dims);
                case MEAN: return sd.mean(x, keepDims, dims);
                case MAX: return sd.max(x, keepDims, dims);
                case NORM2: return sd.norm2(x, keepDims, dims);
                case ARGMAX: return sd.argmax(x, keepDims, dims);
                default: throw new IllegalArgumentException(name());
            }
        }
    }

    @FunctionalInterface
    private interface ValueSource {
        float[] values(int step, long[] shape);
    }

    private void runRowOp(RowOp op, String label, DataType dataType, long[] shape, int axis,
                          Layout layout) {
        assertTrue(op != RowOp.RMS_NORM && op != RowOp.LAYER_NORM || axis == shape.length - 1,
                label + ": norms normalize the last axis");
        final long[] gShape = {shape[shape.length - 1]};
        final List<InputSpec> inputs = new ArrayList<>();
        inputs.add(new InputSpec("x", dataType, shape,
                step -> laidOut(values(step, 1, shape), shape, dataType, layout)));
        if (op.hasGain) {
            inputs.add(new InputSpec("g", dataType, gShape, step -> gain(step, gShape)));
        }
        final Tol tol = op.tolerance(dataType);
        runCase(label, op.opName, inputs,
                (sd, v) -> op.build(sd, v, axis),
                new OutputSpec(dataType, shape,
                        step -> rowOracle(op, values(step, 1, shape),
                                op.hasGain ? gain(step, gShape) : null, shape, axis),
                        tol),
                1L, 1L, STEPS);
    }

    /**
     * @param dims reduced dimensions, null for the full-tensor reduction
     * @param source logical C-order input values, null for {@link #values}
     */
    private void runReduction(Reduction r, String label, DataType dataType, long[] shape,
                              int[] dims, boolean keepDims, Layout layout, ValueSource source) {
        final ValueSource values = source != null ? source : (step, s) -> values(step, 1, s);
        final int[] reduced = dims != null ? dims : allDims(shape.length);
        final long[] outShape = reducedShape(shape, reduced, keepDims, dims == null);
        final DataType outType = r == Reduction.ARGMAX ? DataType.LONG : dataType;
        final long outputs = product(outShape);
        final long rowLength = product(shape) / Math.max(1L, outputs);
        // A single output longer than 32 elements per invocation is the
        // partial + finalize split; its exact threshold scales with the
        // device workgroup size, which the test does not pin.
        final long minDispatches;
        final long maxDispatches;
        if (outputs == 1 && rowLength >= ALWAYS_SPLIT_MIN) {
            minDispatches = 2;
            maxDispatches = 2;
        } else if (outputs == 1 && rowLength > SINGLE_STAGE_MAX) {
            minDispatches = 1;
            maxDispatches = 2;
        } else {
            minDispatches = 1;
            maxDispatches = 1;
        }
        final List<InputSpec> inputs = List.of(new InputSpec("x", dataType, shape,
                step -> laidOut(values.values(step, shape), shape, dataType, layout)));
        final long[] dimArgs = dims == null ? new long[0] : toLongs(dims);
        runCase(label, r.opName, inputs,
                (sd, v) -> r.build(sd, v.get("x"), keepDims, dimArgs),
                new OutputSpec(outType, outShape,
                        step -> reduceOracle(r, values.values(step, shape), shape, reduced),
                        r == Reduction.ARGMAX ? EXACT : reduceTol(dataType)),
                minDispatches, maxDispatches, STEPS);
    }

    // ── strict replay runner ────────────────────────────────────────────────

    private void runCase(String label, String canonicalOpName, List<InputSpec> inputSpecs,
                         GraphBuilder graphBuilder, OutputSpec expected,
                         long minDispatches, long maxDispatches, int steps) {
        assertEquals(1, nativeOps.setDevice(selectedDeviceId),
                label + ": setDevice must succeed");
        DspDiagnostics.clear();
        // GRAPH_REPLAY for the vulkan_backend capture/replay JSON summary (device_name,
        // num_dispatches, replay_count: libnd4j/include/graph/impl/DspDiagnostics.cpp:677-699);
        // FALLBACK so assertNoFallbacks below observes rather than vacuously passes — the
        // native ring only records a category's events while that category is enabled.
        DspDiagnostics.Scope replayEvents = DspDiagnostics.scope(
                DspDiagnostics.GRAPH_REPLAY | DspDiagnostics.FALLBACK);

        SameDiff sameDiff = SameDiff.create();
        String diagnosticJson;
        try {
            Map<String, SDVariable> variables = new LinkedHashMap<>();
            Map<String, INDArray> inputs = new LinkedHashMap<>();
            for (InputSpec spec : inputSpecs) {
                variables.put(spec.name, sameDiff.placeHolder(spec.name, spec.dataType, spec.shape));
                inputs.put(spec.name, spec.arrayAt(0));
            }
            SDVariable output = graphBuilder.build(sameDiff, variables);
            sameDiff.updateVariableNameAndReference(output, OUTPUT);
            sameDiff.getSessions().clear();
            sameDiff.setDspAutoCompileEnabled(true);
            sameDiff.setDspNativeAutoCompileEnabled(true);
            sameDiff.setDspFallbackToAutoIfTritonUnavailable(false);
            sameDiff.compileDynamicShapePlan(OUTPUT).assignDevices(Collections.singletonMap(
                    Nd4j.getAffinityManager().getDeviceForCurrentThread(), 1L));

            for (int step = 0; step < steps; step++) {
                if (step > 0) {
                    for (InputSpec spec : inputSpecs) {
                        // assign keeps the step-0 array (and its layout / view) bound.
                        inputs.get(spec.name).assign(spec.arrayAt(step));
                    }
                }
                INDArray result = sameDiff.output(inputs, OUTPUT).get(OUTPUT);
                assertNotNull(result, label + ": no output at step " + step);
                assertEquals(expected.dataType, result.dataType(),
                        label + ": output dtype at step " + step);
                assertArrayEquals(expected.shape, result.shape(),
                        label + ": output shape at step " + step);
                assertClose(expected.oracle.apply(step), asFloats(result),
                        expected.tolerance.abs, expected.tolerance.rel,
                        label + " at step " + step);
            }

            assertEquals(1, sameDiff.dsp().numSegments(),
                    label + ": a one-op graph must compile as exactly one segment");
            DspPlanAssertions.assertOpPresentInPlan(sameDiff, canonicalOpName, label);
            DspPlanAssertions.assertFullyReplaying(sameDiff, label);
            assertTrue(DspPlanAssertions.getTotalGraphReplays(sameDiff) > 0,
                    label + ": no graph replay was recorded");
            DspPlanAssertions.assertAllSegmentsCompiledWith(sameDiff, "Vulkan", label);
            DspPlanAssertions.assertNoSlotBySlotFallback(sameDiff, label);
            DspPlanAssertions.assertNoFallbacks(sameDiff, label);
            diagnosticJson = nativeOps.dspDiagGetJsonReport();
        } finally {
            replayEvents.close();
            sameDiff.close();
        }

        assertNotNull(diagnosticJson, label + ": Vulkan diagnostic report is null");
        assertTrue(diagnosticJson.contains("vulkan_backend CAPTURE_DONE"),
                () -> label + ": no real Vulkan capture event:\n" + diagnosticJson);
        assertTrue(diagnosticJson.contains("vulkan_backend REPLAY_DONE"),
                () -> label + ": no real Vulkan replay event:\n" + diagnosticJson);
        final long dispatches = jsonLongMetric(diagnosticJson, "num_dispatches");
        assertTrue(dispatches >= minDispatches && dispatches <= maxDispatches,
                () -> label + ": expected " + minDispatches
                        + (maxDispatches != minDispatches ? ".." + maxDispatches : "")
                        + " compute dispatch(es), got " + dispatches + ":\n" + diagnosticJson);
        assertTrue(jsonLongMetric(diagnosticJson, "replay_count") > 0,
                () -> label + ": replay_count must be positive:\n" + diagnosticJson);
        assertEquals(selectedDeviceName, jsonStringMetric(diagnosticJson, "device_name"),
                label + ": replay ran on a different Vulkan device");
        if (Boolean.getBoolean("nd4j.vulkan.test.requireHardware")) {
            String lower = selectedDeviceName.toLowerCase(Locale.ROOT);
            assertFalse(lower.contains("lavapipe") || lower.contains("llvmpipe"),
                    label + ": strict hardware mode selected a software device");
        }
        log.info("{}: PASS ({} steps, {} dispatch(es))", label, steps, dispatches);
    }

    // ── inputs ──────────────────────────────────────────────────────────────

    /**
     * Logical (C-order) values k/64, |k| <= 32: exact in f32, f16 and bf16.
     * {@code operand} decorrelates the operands of one case.
     */
    private static float[] values(int step, int operand, long[] shape) {
        float[] out = new float[(int) product(shape)];
        long seed = step * 7919L + operand * 104729L;
        for (int i = 0; i < out.length; i++) {
            long mix = i * 1103L + seed + (i >>> 5) * 13L + (i % 7) * 389L;
            out[i] = (int) (Math.floorMod(mix, 65L) - 32L) / 64.0f;
        }
        return out;
    }

    /** Positive gains 1/2 .. 3/2 in steps of 1/64 (exact in every float type). */
    private static float[] gain(int step, long[] shape) {
        float[] out = new float[(int) product(shape)];
        for (int i = 0; i < out.length; i++) {
            out[i] = (32 + Math.floorMod(i * 37L + step * 11L, 65L)) / 64.0f;
        }
        return out;
    }

    private static float[] filled(long[] shape, float value) {
        float[] out = new float[(int) product(shape)];
        Arrays.fill(out, value);
        return out;
    }

    /**
     * Rows of values strictly below 1 with exactly two maxima of 1 per row,
     * the first at a step-dependent position and the second far after it.
     */
    private static float[] pairedMaxima(int step, long[] shape) {
        float[] out = values(step, 3, shape);
        int rowLength = (int) shape[shape.length - 1];
        int rows = out.length / rowLength;
        for (int r = 0; r < rows; r++) {
            int first = (int) Math.floorMod(r * 31L + step * 17L + 3L, (long) rowLength);
            int second = first + (rowLength - first) / 2 + 1;
            out[r * rowLength + first] = 1.0f;
            if (second < rowLength) out[r * rowLength + second] = 1.0f;
        }
        return out;
    }

    private static INDArray laidOut(float[] logical, long[] shape, DataType dataType,
                                    Layout layout) {
        INDArray dense = Nd4j.create(logical, shape, dataType);
        switch (layout) {
            case DENSE_C:
                return dense;
            case FORTRAN: {
                INDArray f = Nd4j.createUninitialized(dataType, shape, 'f');
                f.assign(dense);
                assertEquals('f', f.ordering(), "F-order operand ordering");
                return f;
            }
            case OFFSET: {
                long[] storageShape = shape.clone();
                storageShape[0] += 5;
                INDArray storage = Nd4j.zeros(dataType, storageShape);
                INDArrayIndex[] index = new INDArrayIndex[shape.length];
                index[0] = NDArrayIndex.interval(5, storageShape[0]);
                for (int d = 1; d < shape.length; d++) index[d] = NDArrayIndex.all();
                INDArray view = storage.get(index);
                view.assign(dense);
                assertTrue(view.isView(), "offset operand must stay a view");
                assertTrue(view.offset() > 0, "offset operand must have a non-zero offset");
                return view;
            }
            default:
                throw new IllegalArgumentException("layout " + layout);
        }
    }

    // ── pure-Java references (double accumulation) ──────────────────────────

    /** Row op along {@code axis} of logical C-order {@code x}; result in C order. */
    private static float[] rowOracle(RowOp op, float[] x, float[] g, long[] shape, int axis) {
        int n = (int) shape[axis];
        long inner = 1;
        for (int d = axis + 1; d < shape.length; d++) inner *= shape[d];
        long outer = x.length / ((long) n * inner);
        float[] out = new float[x.length];
        double[] row = new double[n];
        for (long o = 0; o < outer; o++) {
            for (long i = 0; i < inner; i++) {
                long base = o * n * inner + i;
                for (int k = 0; k < n; k++) row[k] = x[(int) (base + k * inner)];
                double[] y = applyRow(op, row, g);
                for (int k = 0; k < n; k++) out[(int) (base + k * inner)] = (float) y[k];
            }
        }
        return out;
    }

    private static double[] applyRow(RowOp op, double[] row, float[] g) {
        int n = row.length;
        double[] y = new double[n];
        switch (op) {
            case RMS_NORM: {
                double sq = 0;
                for (double v : row) sq += v * v;
                double inv = 1.0 / Math.sqrt(sq / n + EPS);
                for (int k = 0; k < n; k++) y[k] = row[k] * inv * g[k];
                return y;
            }
            case LAYER_NORM: {
                double mean = 0;
                for (double v : row) mean += v;
                mean /= n;
                double var = 0;
                for (double v : row) var += (v - mean) * (v - mean);
                double inv = 1.0 / Math.sqrt(var / n + EPS);
                for (int k = 0; k < n; k++) y[k] = (row[k] - mean) * inv * g[k];
                return y;
            }
            case SOFTMAX:
            case LOG_SOFTMAX: {
                double max = Double.NEGATIVE_INFINITY;
                for (double v : row) max = Math.max(max, v);
                double sum = 0;
                for (double v : row) sum += Math.exp(v - max);
                for (int k = 0; k < n; k++) {
                    y[k] = op == RowOp.SOFTMAX
                            ? Math.exp(row[k] - max) / sum
                            : row[k] - max - Math.log(sum);
                }
                return y;
            }
            default:
                throw new IllegalArgumentException(op.name());
        }
    }

    /**
     * Reduce logical C-order {@code x} over {@code reduced}; results in C order
     * of the kept dimensions. argmax (single axis or full tensor) reports the
     * coordinate along the axis / the C-order flat index, lowest on ties.
     */
    private static float[] reduceOracle(Reduction r, float[] x, long[] shape, int[] reduced) {
        boolean[] isReduced = new boolean[shape.length];
        for (int d : reduced) isReduced[d] = true;
        long outCount = 1;
        for (int d = 0; d < shape.length; d++) if (!isReduced[d]) outCount *= shape[d];
        double[] acc = new double[(int) outCount];
        long[] best = new long[(int) outCount];
        double[] bestValue = new double[(int) outCount];
        long[] count = new long[(int) outCount];
        Arrays.fill(bestValue, Double.NEGATIVE_INFINITY);
        if (r == Reduction.MAX) Arrays.fill(acc, Double.NEGATIVE_INFINITY);
        int[] coord = new int[shape.length];
        for (int flat = 0; flat < x.length; flat++) {
            long out = 0;
            long within = 0;
            for (int d = 0; d < shape.length; d++) {
                if (isReduced[d]) {
                    within = within * shape[d] + coord[d];
                } else {
                    out = out * shape[d] + coord[d];
                }
            }
            double v = x[flat];
            int o = (int) out;
            switch (r) {
                case SUM:
                case MEAN:
                    acc[o] += v;
                    break;
                case MAX:
                    acc[o] = Math.max(acc[o], v);
                    break;
                case NORM2:
                    acc[o] += v * v;
                    break;
                case ARGMAX:
                    // C-order visit: `within` ascends, so strict > keeps the lowest tie.
                    if (v > bestValue[o]) {
                        bestValue[o] = v;
                        best[o] = within;
                    }
                    break;
                default:
                    throw new IllegalArgumentException(r.name());
            }
            count[o]++;
            for (int d = shape.length - 1; d >= 0; d--) {
                if (++coord[d] < shape[d]) break;
                coord[d] = 0;
            }
        }
        float[] result = new float[(int) outCount];
        for (int o = 0; o < outCount; o++) {
            switch (r) {
                case SUM:
                case MAX:
                    result[o] = (float) acc[o];
                    break;
                case MEAN:
                    result[o] = (float) (acc[o] / count[o]);
                    break;
                case NORM2:
                    result[o] = (float) Math.sqrt(acc[o]);
                    break;
                case ARGMAX:
                    result[o] = best[o];
                    break;
                default:
                    throw new IllegalArgumentException(r.name());
            }
        }
        return result;
    }

    private static long[] reducedShape(long[] shape, int[] reduced, boolean keepDims,
                                       boolean full) {
        if (full && !keepDims) return new long[0];
        boolean[] isReduced = new boolean[shape.length];
        for (int d : reduced) isReduced[d] = true;
        List<Long> out = new ArrayList<>();
        for (int d = 0; d < shape.length; d++) {
            if (!isReduced[d]) {
                out.add(shape[d]);
            } else if (keepDims) {
                out.add(1L);
            }
        }
        long[] result = new long[out.size()];
        for (int i = 0; i < result.length; i++) result[i] = out.get(i);
        return result;
    }

    private static int[] allDims(int rank) {
        int[] dims = new int[rank];
        for (int d = 0; d < rank; d++) dims[d] = d;
        return dims;
    }

    private static long[] toLongs(int[] values) {
        long[] out = new long[values.length];
        for (int i = 0; i < values.length; i++) out[i] = values[i];
        return out;
    }

    private static long product(long[] shape) {
        long p = 1;
        for (long d : shape) p *= d;
        return p;
    }

    // ── assertions / diagnostics ────────────────────────────────────────────

    /** C-order values; argmax positions (INT64) convert exactly (all below 2^24). */
    private static float[] asFloats(INDArray result) {
        if (result.dataType() == DataType.LONG) {
            long[] positions = result.dup('c').toLongVector();
            float[] out = new float[positions.length];
            for (int i = 0; i < out.length; i++) out[i] = positions[i];
            return out;
        }
        return result.dup('c').toFloatVector();
    }

    private static void assertClose(float[] expected, float[] actual, float abs, float rel,
                                    String context) {
        assertNotNull(actual, context + ": actual output is null");
        assertEquals(expected.length, actual.length, context + ": output length");
        for (int i = 0; i < expected.length; i++) {
            float difference = Math.abs(expected[i] - actual[i]);
            float allowed = abs + rel * Math.abs(expected[i]);
            if (!(difference <= allowed)) {
                fail(context + ": element[" + i + "] expected=" + expected[i]
                        + " actual=" + actual[i] + " difference=" + difference
                        + " allowed=" + allowed);
            }
        }
    }

    private static long jsonLongMetric(String json, String key) {
        Matcher matcher = Pattern.compile(
                "\"" + Pattern.quote(key) + "\"\\s*:\\s*([0-9]+)").matcher(json);
        assertTrue(matcher.find(), () -> "Missing Vulkan diagnostic metric '" + key + "':\n" + json);
        return Long.parseLong(matcher.group(1));
    }

    private static String jsonStringMetric(String json, String key) {
        Matcher matcher = Pattern.compile(
                "\"" + Pattern.quote(key) + "\"\\s*:\\s*\"([^\"]+)\"").matcher(json);
        assertTrue(matcher.find(), () -> "Missing Vulkan diagnostic metric '" + key + "':\n" + json);
        return matcher.group(1);
    }

    @FunctionalInterface
    private interface GraphBuilder {
        SDVariable build(SameDiff sameDiff, Map<String, SDVariable> variables);
    }

    private static final class InputSpec {
        private final String name;
        private final DataType dataType;
        private final long[] shape;
        private final IntFunction<INDArray> arrays;

        private InputSpec(String name, DataType dataType, long[] shape,
                          IntFunction<Object> source) {
            this.name = name;
            this.dataType = dataType;
            this.shape = shape;
            this.arrays = step -> {
                Object produced = source.apply(step);
                return produced instanceof INDArray
                        ? (INDArray) produced
                        : Nd4j.create((float[]) produced, shape, dataType);
            };
        }

        private INDArray arrayAt(int step) {
            INDArray result = arrays.apply(step);
            assertEquals(dataType, result.dataType(), name + ": generated input dtype");
            assertArrayEquals(shape, result.shape(), name + ": generated input shape");
            return result;
        }
    }

    private static final class OutputSpec {
        private final DataType dataType;
        private final long[] shape;
        private final IntFunction<float[]> oracle;
        private final Tol tolerance;

        private OutputSpec(DataType dataType, long[] shape, IntFunction<float[]> oracle,
                           Tol tolerance) {
            this.dataType = dataType;
            this.shape = shape;
            this.oracle = oracle;
            this.tolerance = tolerance;
        }
    }
}
