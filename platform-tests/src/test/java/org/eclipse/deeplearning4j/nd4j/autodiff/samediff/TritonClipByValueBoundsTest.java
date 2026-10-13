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

import java.util.HashMap;
import java.util.Map;
import java.util.stream.Stream;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.execution.DspHandle;
import org.nd4j.autodiff.samediff.execution.GraphExecutionMode;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.impl.transforms.clip.ClipByValue;
import org.nd4j.linalg.factory.Nd4j;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * Triton lowering of the three-input clip_by_value(x, min, max) against the eager op
 * (generic/transforms/clip_by_value.cpp): native clips every element against ELEMENT 0
 * of the min and max arrays, whatever their shapes, with
 * {@code x > hi ? hi : (x < lo ? lo : x)}.
 *
 * <p>The multi-element cases give every bound element other than element 0 a value that
 * changes the result, so a per-lane broadcast of the bound arrays (the previous lowering)
 * cannot pass. The input carries -0.0 at a zero lower bound and NaN: select semantics keep
 * both bit-exactly, while maximumf/minimumf would turn -0.0 into +0.0. Results are compared
 * with eager bit for bit and with a direct evaluation of the native formula.
 */
@Tag("dsp")
class TritonClipByValueBoundsTest {

    private static final long[] X_SHAPE = {8, 8};
    private static final int ITERATIONS = 5;

    private static boolean isTritonAvailable() {
        try {
            return Nd4j.backends().isCudaAvailable() && Nd4j.getNativeOps().isTritonAvailable();
        } catch (Throwable t) {
            return false;
        }
    }

    static final class BoundsCase {
        final String name;
        final float[] lo;
        final float[] hi;
        final long[] boundShape;

        BoundsCase(String name, long[] boundShape, float[] lo, float[] hi) {
            this.name = name;
            this.boundShape = boundShape;
            this.lo = lo;
            this.hi = hi;
        }

        @Override
        public String toString() {
            return name;
        }
    }

    static Stream<BoundsCase> cases() {
        return Stream.of(
                new BoundsCase("single_element_bounds", new long[]{1},
                        new float[]{-0.5f}, new float[]{0.75f}),
                new BoundsCase("zero_lower_bound_keeps_negative_zero", new long[]{1},
                        new float[]{0f}, new float[]{1.25f}),
                // Row-broadcastable bound vectors: lanes would see bound[column] if the bounds
                // were broadcast per lane; native uses bound[0] for every element.
                new BoundsCase("vector_bounds_use_element_zero", new long[]{8},
                        new float[]{-0.5f, 1.5f, -3f, 2f, 0.9f, -1f, 3f, 0.1f},
                        new float[]{0.5f, -1.5f, 3f, -2f, -0.9f, 1f, -3f, -0.1f}),
                // Bounds that do not broadcast against x at all.
                new BoundsCase("non_broadcast_bounds_use_element_zero", new long[]{3},
                        new float[]{-1f, 2f, -2f},
                        new float[]{1f, -2f, 2f}));
    }

    private static INDArray input(int iteration) {
        int n = (int) (X_SHAPE[0] * X_SHAPE[1]);
        float[] values = new float[n];
        for (int i = 0; i < n; i++) {
            values[i] = (i - n / 2) * 0.0625f + iteration * 0.03125f;
        }
        values[1] = -0.0f;
        values[2] = 0.0f;
        values[3] = Float.NaN;
        values[4] = Float.POSITIVE_INFINITY;
        values[5] = Float.NEGATIVE_INFINITY;
        return Nd4j.createFromArray(values).reshape(X_SHAPE);
    }

    /** z = x > hi ? hi : (x < lo ? lo : x) with lo/hi = element 0 of the bound arrays. */
    private static float[] nativeFormula(float[] x, float lo, float hi) {
        float[] z = new float[x.length];
        for (int i = 0; i < x.length; i++) {
            z[i] = x[i] > hi ? hi : (x[i] < lo ? lo : x[i]);
        }
        return z;
    }

    private static void assertSameBits(float[] expected, float[] actual, String message) {
        assertEquals(expected.length, actual.length, message + ": length");
        for (int i = 0; i < expected.length; i++) {
            if (Float.isNaN(expected[i])) {
                assertTrue(Float.isNaN(actual[i]), message + ": element " + i + " expected NaN, got " + actual[i]);
            } else {
                assertEquals(Float.floatToRawIntBits(expected[i]), Float.floatToRawIntBits(actual[i]),
                        message + ": element " + i + " expected " + expected[i] + ", got " + actual[i]);
            }
        }
    }

    @ParameterizedTest(name = "{0}")
    @MethodSource("cases")
    void threeInputClipUsesElementZeroBoundsLikeEager(BoundsCase c) {
        assumeTrue(isTritonAvailable(), "CUDA backend with Triton JIT unavailable on this build");

        final boolean previousAll = Nd4j.getEnvironment().tritonCompileAll();
        final boolean dspEnabled = InferenceSession.isDynamicShapePlanEnabled();
        InferenceSession.setDynamicShapePlanEnabled(true);
        try (INDArray lo = Nd4j.createFromArray(c.lo).reshape(c.boundShape);
             INDArray hi = Nd4j.createFromArray(c.hi).reshape(c.boundShape);
             SameDiff graph = SameDiff.create()) {

            Nd4j.getEnvironment().setTritonCompileAll(true);

            SDVariable x = graph.placeHolder("x", DataType.FLOAT, X_SHAPE);
            SDVariable loPh = graph.placeHolder("lo", DataType.FLOAT, c.boundShape);
            SDVariable hiPh = graph.placeHolder("hi", DataType.FLOAT, c.boundShape);
            // Two negations: an element-wise producer fused with the clip, bit-preserving.
            SDVariable producer = graph.math().neg("neg1", graph.math().neg("neg0", x));
            SDVariable out = new ClipByValue(graph, producer, loPh, hiPh).outputVariable();
            graph.setOutputs(out.name());
            graph.setGraphExecutionMode(GraphExecutionMode.TRITON);

            for (int iteration = 0; iteration < ITERATIONS; iteration++) {
                INDArray xIn = input(iteration);
                float[] formula = nativeFormula(xIn.data().asFloat(), c.lo[0], c.hi[0]);

                // Eager reference: the native op on the same inputs.
                INDArray eager = Nd4j.exec(new ClipByValue(xIn, lo, hi))[0];
                assertSameBits(formula, eager.data().asFloat(),
                        c.name + ": eager clip_by_value does not use element 0 of the bounds");

                Map<String, INDArray> placeholders = new HashMap<>();
                placeholders.put("x", xIn);
                placeholders.put("lo", lo);
                placeholders.put("hi", hi);
                INDArray actual = graph.output(placeholders, out.name()).get(out.name());
                assertArrayEquals(X_SHAPE, actual.shape(), c.name + ": shape at iteration " + iteration);
                assertSameBits(eager.data().asFloat(), actual.data().asFloat(),
                        c.name + ": Triton clip_by_value diverged from eager at iteration " + iteration);
            }

            DspHandle handle = graph.dsp();
            boolean compiledByTriton = false;
            StringBuilder backends = new StringBuilder();
            for (int i = 0; i < handle.numSegments(); i++) {
                String backend = handle.segmentCompiledBackend(i);
                backends.append(i).append('=').append(backend).append("; ");
                if (backend != null && backend.contains("Triton")) compiledByTriton = true;
            }
            assertTrue(compiledByTriton, c.name + ": the clip segment must be compiled by Triton, "
                    + "not executed natively. Segments: " + backends);
        } finally {
            Nd4j.getEnvironment().setTritonCompileAll(previousAll);
            InferenceSession.setDynamicShapePlanEnabled(dspEnabled);
        }
    }
}
