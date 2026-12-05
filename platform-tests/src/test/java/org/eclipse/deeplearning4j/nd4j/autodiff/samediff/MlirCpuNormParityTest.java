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
import java.util.HashMap;
import java.util.Map;
import java.util.stream.Stream;
import org.junit.jupiter.api.Tag;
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
import org.nd4j.linalg.api.ops.impl.transforms.custom.RmsNorm;
import org.nd4j.linalg.api.ops.impl.transforms.custom.SkipRmsNorm;
import org.nd4j.linalg.factory.Nd4j;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * MLIR CPU JIT normalization against eager execution of the same graph.
 *
 * <p>rms_norm and skip_rms_norm fold the row's sum-of-squares through the native 32
 * fixed SIMD lanes then a binary tree (rms_norm.cpp rowSumOfSquares), reproduced here by
 * kernel_templates::laneTreeSumPass. Row lengths below, at, and straddling the 32-lane
 * width exercise the remainder-lane path the tree fold must still get bit-exact.
 * skip_rms_norm additionally exercises the optional hidden (pre-norm) second output
 * (bArg 0 / NormContract.hiddenSlot), and the
 * optional bias term in its prologue (v = x + skip [+ bias]).
 */
@Tag("dsp")
class MlirCpuNormParityTest {

    private static final String MLIR_CPU = "MLIR CPU JIT";
    private static final double EPSILON = 1e-5;
    private static final int ITERATIONS = 4;

    static final class NormCase {
        final String name;
        final long[] shape; // [batch, features]; features is the normalized row length.
        final boolean skip;
        final boolean hasBias;
        final boolean hiddenOutput;

        NormCase(String name, long[] shape, boolean skip, boolean hasBias, boolean hiddenOutput) {
            this.name = name;
            this.shape = shape;
            this.skip = skip;
            this.hasBias = hasBias;
            this.hiddenOutput = hiddenOutput;
        }

        @Override
        public String toString() {
            return name;
        }
    }

    static Stream<NormCase> cases() {
        return Stream.of(
                // rms_norm: row length below, at, just above, and well above the 32-lane width.
                new NormCase("rms_norm_len7", new long[]{3, 7}, false, false, false),
                new NormCase("rms_norm_len32", new long[]{3, 32}, false, false, false),
                new NormCase("rms_norm_len37", new long[]{3, 37}, false, false, false),
                new NormCase("rms_norm_len100", new long[]{2, 100}, false, false, false),
                // skip_rms_norm: same row-length spread, plus bias and the optional hidden output.
                new NormCase("skip_rms_norm_len7", new long[]{3, 7}, true, false, false),
                new NormCase("skip_rms_norm_len32_bias", new long[]{3, 32}, true, true, false),
                new NormCase("skip_rms_norm_len37_bias", new long[]{3, 37}, true, true, false),
                new NormCase("skip_rms_norm_len37_hidden", new long[]{3, 37}, true, false, true),
                new NormCase("skip_rms_norm_len100_bias_hidden", new long[]{2, 100}, true, true, true));
    }

    private static long features(NormCase c) {
        return c.shape[c.shape.length - 1];
    }

    private static INDArray gammaFor(long features) {
        float[] values = new float[(int) features];
        for (int i = 0; i < values.length; i++) {
            values[i] = 0.8f + (i % 7) * 0.015f;
        }
        return Nd4j.createFromArray(values);
    }

    private static INDArray biasFor(long features) {
        float[] values = new float[(int) features];
        for (int i = 0; i < values.length; i++) {
            values[i] = ((i % 5) - 2) * 0.01f;
        }
        return Nd4j.createFromArray(values);
    }

    // salt separates "x" from "skip" so the prologue's two tensor operands are never
    // identical; otherwise a bug that read the wrong operand could still match.
    private static INDArray input(long[] shape, int iteration, int salt) {
        long n = 1;
        for (long d : shape) n *= d;
        float[] values = new float[(int) n];
        for (int i = 0; i < values.length; i++) {
            values[i] = 1000.0f + ((i * 7 + iteration * 3 + salt * 13) % 11) * 0.0625f + (i % 5) * 0.001f;
        }
        return Nd4j.createFromArray(values).reshape(shape);
    }

    private static SameDiff graph(NormCase c) {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, c.shape);
        // Element-wise producer fused into the normalization's segment, as
        // MlirCpuReductionParityTest does for reductions.
        SDVariable v = x.mul("scaled", 1.5).add("shifted", 0.25);
        SDVariable gamma = sd.placeHolder("gamma", DataType.FLOAT, new long[]{features(c)});
        if (!c.skip) {
            new RmsNorm(sd, v, gamma, EPSILON).outputVariable().rename("out");
            sd.setOutputs("out");
            return sd;
        }
        SDVariable skip = sd.placeHolder("skip", DataType.FLOAT, c.shape);
        SDVariable bias = c.hasBias ? sd.placeHolder("bias", DataType.FLOAT, new long[]{features(c)}) : null;
        int numOutputs = c.hiddenOutput ? 2 : 1;
        SDVariable[] outs = new SkipRmsNorm(sd, v, skip, gamma, bias, EPSILON, numOutputs).outputVariables();
        outs[0].rename("out");
        if (c.hiddenOutput) {
            outs[1].rename("hidden");
            sd.setOutputs("out", "hidden");
        } else {
            sd.setOutputs("out");
        }
        return sd;
    }

    private static String[] outputNames(NormCase c) {
        return c.hiddenOutput ? new String[]{"out", "hidden"} : new String[]{"out"};
    }

    private static Map<String, INDArray> feeds(NormCase c, int iteration) {
        Map<String, INDArray> feeds = new HashMap<>();
        feeds.put("x", input(c.shape, iteration, 0));
        feeds.put("gamma", gammaFor(features(c)));
        if (c.skip) {
            feeds.put("skip", input(c.shape, iteration, 1));
            if (c.hasBias) feeds.put("bias", biasFor(features(c)));
        }
        return feeds;
    }

    private static Map<String, INDArray> eager(NormCase c, int iteration) {
        boolean enabled = InferenceSession.isDynamicShapePlanEnabled();
        InferenceSession.setDynamicShapePlanEnabled(false);
        try (SameDiff sd = graph(c)) {
            String[] outputs = outputNames(c);
            Map<String, INDArray> result = sd.output(feeds(c, iteration), outputs);
            Map<String, INDArray> dup = new HashMap<>();
            for (String name : outputs) dup.put(name, result.get(name).dup());
            return dup;
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(enabled);
        }
    }

    private static void assertMatches(NormCase c, INDArray expected, INDArray actual, String which, String when) {
        assertArrayEquals(expected.shape(), actual.shape(), c.name + ": " + which + " shape " + when);
        assertEquals(DataType.FLOAT, actual.dataType(), c.name + ": " + which + " dtype " + when);
        float[] e = expected.data().asFloat();
        float[] a = actual.data().asFloat();
        for (int i = 0; i < e.length; i++) {
            float tolerance = 2e-6f * Math.max(1.0f, Math.abs(e[i]));
            assertEquals(e[i], a[i], tolerance, c.name + ": " + which + " element " + i + " " + when
                    + " expected=" + Arrays.toString(e) + " actual=" + Arrays.toString(a));
        }
    }

    @ParameterizedTest(name = "{0}")
    @MethodSource("cases")
    void compiledNormMatchesEager(NormCase c) {
        boolean enabled = InferenceSession.isDynamicShapePlanEnabled();
        InferenceSession.setDynamicShapePlanEnabled(true);
        try (SameDiff sd = graph(c)) {
            sd.setGraphExecutionMode(GraphExecutionMode.AUTO);
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);
            String[] outputs = outputNames(c);

            Map<String, INDArray> warm = sd.output(feeds(c, 0), outputs);
            Map<String, INDArray> warmExpected = eager(c, 0);
            for (String name : outputs) {
                assertMatches(c, warmExpected.get(name), warm.get(name).dup(), name, "before backend override");
            }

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
            DspPlanCompilation.executeUntilLaneExecuted(handle, () -> sd.output(feeds(c, 0), outputs),
                    c.name + " settle after MLIR override");

            for (int iteration = 0; iteration < ITERATIONS; iteration++) {
                Map<String, INDArray> actual = sd.output(feeds(c, iteration), outputs);
                Map<String, INDArray> expected = eager(c, iteration);
                for (String name : outputs) {
                    assertMatches(c, expected.get(name), actual.get(name), name, "at iteration " + iteration);
                }
            }

            boolean compiledByMlir = false;
            StringBuilder backends = new StringBuilder();
            for (int i = 0; i < handle.numSegments(); i++) {
                String backend = handle.segmentCompiledBackend(i);
                backends.append(i).append('=').append(backend).append("; ");
                if (backend != null && backend.contains(MLIR_CPU)) compiledByMlir = true;
            }
            assertTrue(compiledByMlir, c.name + ": the normalization segment must be compiled by " + MLIR_CPU
                    + ", not executed by a fallback. Segments: " + backends);
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(enabled);
        }
    }
}
