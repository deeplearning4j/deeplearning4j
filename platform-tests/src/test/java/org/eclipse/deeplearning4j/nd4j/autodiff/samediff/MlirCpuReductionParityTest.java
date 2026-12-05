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
package org.eclipse.deeplearning4j.nd4j.autodiff.samediff;

import java.util.Arrays;
import java.util.Map;
import java.util.function.BiFunction;
import java.util.stream.Stream;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.execution.BackendPlanManager;
import org.nd4j.autodiff.samediff.execution.DspHandle;
import org.nd4j.autodiff.samediff.execution.GraphExecutionMode;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * MLIR CPU JIT reductions against eager execution of
 * the same graph: the reduction axes and keepDims are honored (non-trailing and
 * multi-axis reductions of a rank-3 input, not a whole-buffer reduction), and
 * variance / standard deviation use the stable two-pass form with the requested
 * bias correction.
 *
 * <p>Each reduction is fed by an element-wise producer in the same segment. The input
 * sits near 1500 with a small spread: a single-pass E[x^2] - E[x]^2 in FLOAT32 loses
 * almost every significant digit of the variance there, so only the stable form
 * matches eager.
 */
@Tag("dsp")
class MlirCpuReductionParityTest {

    private static final String MLIR_CPU = "MLIR CPU JIT";
    private static final long[] SHAPE = {3, 4, 5};
    private static final int ITERATIONS = 4;

    static final class ReductionCase {
        final String name;
        final long[] expectedShape;
        final BiFunction<SameDiff, SDVariable, SDVariable> reduction;

        ReductionCase(String name, long[] expectedShape, BiFunction<SameDiff, SDVariable, SDVariable> reduction) {
            this.name = name;
            this.expectedShape = expectedShape;
            this.reduction = reduction;
        }

        @Override
        public String toString() {
            return name;
        }
    }

    static Stream<ReductionCase> cases() {
        return Stream.of(
                new ReductionCase("sum_axis0", new long[]{4, 5},
                        (sd, v) -> sd.sum("out", v, false, 0)),
                new ReductionCase("sum_axis1_keepDims", new long[]{3, 1, 5},
                        (sd, v) -> sd.sum("out", v, true, 1)),
                new ReductionCase("mean_axes0_2", new long[]{4},
                        (sd, v) -> sd.mean("out", v, false, 0, 2)),
                new ReductionCase("mean_axes0_2_keepDims", new long[]{1, 4, 1},
                        (sd, v) -> sd.mean("out", v, true, 0, 2)),
                new ReductionCase("variance_axis1_biasCorrected", new long[]{3, 5},
                        (sd, v) -> sd.variance("out", v, true, false, 1)),
                new ReductionCase("variance_axis1_population", new long[]{3, 5},
                        (sd, v) -> sd.variance("out", v, false, false, 1)),
                new ReductionCase("variance_axes0_2_keepDims", new long[]{1, 4, 1},
                        (sd, v) -> sd.variance("out", v, false, true, 0, 2)),
                new ReductionCase("stdev_axis0_biasCorrected", new long[]{4, 5},
                        (sd, v) -> sd.standardDeviation("out", v, true, false, 0)),
                new ReductionCase("stdev_axis2_population_keepDims", new long[]{3, 4, 1},
                        (sd, v) -> sd.standardDeviation("out", v, false, true, 2)));
    }

    private static SameDiff graph(ReductionCase c) {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, SHAPE);
        // Element-wise producer fused into the reduction's segment.
        SDVariable v = x.mul("scaled", 1.5).add("shifted", 0.25);
        c.reduction.apply(sd, v);
        sd.setOutputs("out");
        return sd;
    }

    private static INDArray input(int iteration) {
        long n = SHAPE[0] * SHAPE[1] * SHAPE[2];
        float[] values = new float[(int) n];
        for (int i = 0; i < values.length; i++) {
            // Large common offset, small per-element spread that differs per axis.
            values[i] = 1000.0f + ((i * 7 + iteration * 3) % 11) * 0.0625f + (i % 5) * 0.001f;
        }
        return Nd4j.createFromArray(values).reshape(SHAPE);
    }

    private static INDArray eager(ReductionCase c, INDArray x) {
        boolean enabled = InferenceSession.isDynamicShapePlanEnabled();
        InferenceSession.setDynamicShapePlanEnabled(false);
        try (SameDiff sd = graph(c)) {
            return sd.output(Map.of("x", x), "out").get("out").dup();
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(enabled);
        }
    }

    private static void assertMatchesEager(ReductionCase c, INDArray expected, INDArray actual, String when) {
        assertArrayEquals(c.expectedShape, expected.shape(), c.name + ": eager shape " + when);
        assertArrayEquals(expected.shape(), actual.shape(), c.name + ": compiled shape " + when);
        assertEquals(DataType.FLOAT, actual.dataType(), c.name + ": compiled dtype " + when);
        float[] e = expected.data().asFloat();
        float[] a = actual.data().asFloat();
        for (int i = 0; i < e.length; i++) {
            float tolerance = 2e-6f * Math.max(1.0f, Math.abs(e[i]));
            assertEquals(e[i], a[i], tolerance, c.name + ": element " + i + " " + when
                    + " expected=" + Arrays.toString(e) + " actual=" + Arrays.toString(a));
        }
    }

    @ParameterizedTest(name = "{0}")
    @MethodSource("cases")
    void compiledReductionMatchesEager(ReductionCase c) {
        boolean enabled = InferenceSession.isDynamicShapePlanEnabled();
        InferenceSession.setDynamicShapePlanEnabled(true);
        try (SameDiff sd = graph(c)) {
            sd.setGraphExecutionMode(GraphExecutionMode.AUTO);
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);

            INDArray first = input(0);
            INDArray warm = sd.output(Map.of("x", first), "out").get("out").dup();
            assertMatchesEager(c, eager(c, first), warm, "before backend override");

            DspHandle handle = sd.dsp();
            DspPlanCompilation.requireCompiled(handle, c.name + " warm-up before MLIR override");
            DspPlanCompilation.requireSegmentBackend(handle, MLIR_CPU);

            // Route every segment through the MLIR CPU JIT and rebuild it.
            for (int i = 0; i < handle.numSegments(); i++) {
                BackendPlanManager.setSegmentBackendOverride(handle.getNativePlanHandle(), i, MLIR_CPU);
                handle.invalidateSegmentCache(i);
            }

            // The call that first recompiles under the override only warms up and compiles
            // the segment; it does not itself run the MLIR lane. Absorb that call here so
            // every iteration below (including iteration 0) is a genuine post-override run.
            DspPlanCompilation.executeUntilLaneExecuted(handle,
                    () -> sd.output(Map.of("x", first), "out").get("out"), c.name + " settle after MLIR override");

            for (int iteration = 0; iteration < ITERATIONS; iteration++) {
                INDArray x = input(iteration);
                INDArray actual = sd.output(Map.of("x", x), "out").get("out");
                assertMatchesEager(c, eager(c, x), actual, "at iteration " + iteration);
            }

            boolean compiledByMlir = false;
            StringBuilder backends = new StringBuilder();
            for (int i = 0; i < handle.numSegments(); i++) {
                String backend = handle.segmentCompiledBackend(i);
                backends.append(i).append('=').append(backend).append("; ");
                if (backend != null && backend.contains(MLIR_CPU)) compiledByMlir = true;
            }
            assertTrue(compiledByMlir, c.name + ": the reduction segment must be compiled by " + MLIR_CPU
                    + ", not executed by a fallback. Segments: " + backends);
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(enabled);
        }
    }

    // ── Whole-array (all-axes, no keepDims) SUM/PROD ─────────────────────────────────────
    // Exercises kernelspec::nativeCpuReduceOrder's order.chunks contiguous-partition-then-
    // linear-merge (kernel_templates::contiguousChunkedPass) at a real multi-threaded chunk
    // boundary, not just the axis-restricted (sequential, BLOCK-launch) cases above.
    // ThreadsHelper::numberOfThreads needs >= 1024 elements per thread before it splits past
    // one thread, and ThreadsHelper::threadRange hands any remainder to the LAST thread, not
    // an even split -- 2103 (3 x 701) is neither a multiple of 1024 nor of any small thread
    // count, so a wrong split or a wrong merge order shows up as a real numeric mismatch
    // rather than an accidental match.
    private static final long[] WHOLE_ARRAY_SHAPE = {3, 701};

    private static INDArray wholeArrayInput(boolean forProduct, int iteration) {
        long n = WHOLE_ARRAY_SHAPE[0] * WHOLE_ARRAY_SHAPE[1];
        float[] values = new float[(int) n];
        for (int i = 0; i < values.length; i++) {
            if (forProduct) {
                // Values near 1.0 so a 2103-term product stays representable in FLOAT32 while
                // still being sensitive to the chunk split/merge order.
                values[i] = 1.0f + (((i * 7 + iteration * 3) % 11) - 5) * 0.0005f;
            } else {
                values[i] = 1000.0f + ((i * 7 + iteration * 3) % 11) * 0.0625f + (i % 5) * 0.001f;
            }
        }
        return Nd4j.createFromArray(values).reshape(WHOLE_ARRAY_SHAPE);
    }

    private static SameDiff wholeArrayGraph(boolean product) {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, WHOLE_ARRAY_SHAPE);
        SDVariable v = x.mul("scaled", 1.5).add("shifted", 0.25);
        if (product) {
            sd.prod("out", v, false);
        } else {
            sd.sum("out", v, false);
        }
        sd.setOutputs("out");
        return sd;
    }

    private static INDArray wholeArrayEager(boolean product, INDArray x) {
        boolean enabled = InferenceSession.isDynamicShapePlanEnabled();
        InferenceSession.setDynamicShapePlanEnabled(false);
        try (SameDiff sd = wholeArrayGraph(product)) {
            return sd.output(Map.of("x", x), "out").get("out").dup();
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(enabled);
        }
    }

    private static void assertWholeArrayMatches(String label, INDArray expected, INDArray actual, String when) {
        assertArrayEquals(expected.shape(), actual.shape(), label + ": shape " + when);
        assertEquals(DataType.FLOAT, actual.dataType(), label + ": dtype " + when);
        float e = expected.data().asFloat()[0];
        float a = actual.data().asFloat()[0];
        float tolerance = 2e-6f * Math.max(1.0f, Math.abs(e));
        assertEquals(e, a, tolerance, label + ": scalar " + when + " expected=" + e + " actual=" + a);
    }

    private static void compiledWholeArrayMatchesEager(boolean product, String label) {
        boolean enabled = InferenceSession.isDynamicShapePlanEnabled();
        InferenceSession.setDynamicShapePlanEnabled(true);
        try (SameDiff sd = wholeArrayGraph(product)) {
            sd.setGraphExecutionMode(GraphExecutionMode.AUTO);
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);

            INDArray first = wholeArrayInput(product, 0);
            INDArray warm = sd.output(Map.of("x", first), "out").get("out").dup();
            assertWholeArrayMatches(label, wholeArrayEager(product, first), warm, "before backend override");

            DspHandle handle = sd.dsp();
            DspPlanCompilation.requireCompiled(handle, label + " warm-up before MLIR override");
            DspPlanCompilation.requireSegmentBackend(handle, MLIR_CPU);

            for (int i = 0; i < handle.numSegments(); i++) {
                BackendPlanManager.setSegmentBackendOverride(handle.getNativePlanHandle(), i, MLIR_CPU);
                handle.invalidateSegmentCache(i);
            }

            // The call that first recompiles under the override only warms up and compiles
            // the segment; it does not itself run the MLIR lane. Absorb that call here so
            // every iteration below (including iteration 0) is a genuine post-override run.
            DspPlanCompilation.executeUntilLaneExecuted(handle,
                    () -> sd.output(Map.of("x", first), "out").get("out"), label + " settle after MLIR override");

            for (int iteration = 0; iteration < ITERATIONS; iteration++) {
                INDArray x = wholeArrayInput(product, iteration);
                INDArray actual = sd.output(Map.of("x", x), "out").get("out");
                assertWholeArrayMatches(label, wholeArrayEager(product, x), actual, "at iteration " + iteration);
            }

            boolean compiledByMlir = false;
            StringBuilder backends = new StringBuilder();
            for (int i = 0; i < handle.numSegments(); i++) {
                String backend = handle.segmentCompiledBackend(i);
                backends.append(i).append('=').append(backend).append("; ");
                if (backend != null && backend.contains(MLIR_CPU)) compiledByMlir = true;
            }
            assertTrue(compiledByMlir, label + ": the reduction segment must be compiled by " + MLIR_CPU
                    + ", not executed by a fallback. Segments: " + backends);
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(enabled);
        }
    }

    @Test
    void compiledWholeArraySumMatchesEager() {
        compiledWholeArrayMatchesEager(false, "whole_array_sum_len2103");
    }

    @Test
    void compiledWholeArrayProdMatchesEager() {
        compiledWholeArrayMatchesEager(true, "whole_array_prod_len2103");
    }
}
