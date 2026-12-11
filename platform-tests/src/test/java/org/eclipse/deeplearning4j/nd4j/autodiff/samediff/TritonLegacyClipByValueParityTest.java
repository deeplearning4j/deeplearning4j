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

import java.util.Collections;
import java.util.List;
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
import org.nd4j.linalg.api.ops.BaseTransformSameOp;
import org.nd4j.linalg.api.ops.impl.transforms.clip.ClipByValue;
import org.nd4j.linalg.factory.Nd4j;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * The two libnd4j ops named "ClipByValue" through Triton against eager, bit for bit.
 *
 * <ul>
 *   <li>The declared custom op {@code clipbyvalue} (ops/declarable/headers/transforms.h), which
 *       the Java {@link ClipByValue} op reaches through its synonym "ClipByValue". Two-tArg form:
 *       bounds are tArgs, compared in double, and eager requires {@code lo < hi}.</li>
 *   <li>The legacy TRANSFORM_SAME op 19 (loops/legacy_ops.h, ops.h {@code ClipByValue}):
 *       bounds are extraParams, narrowed to T, compared in T with
 *       {@code x > hi ? hi : (x < lo ? lo : x)}, and there is NO {@code lo < hi} requirement.
 *       Before the fix the Triton builder matched it by a case-folded name and lowered it with
 *       the custom op's contract.</li>
 * </ul>
 *
 * <p>Inputs carry NaN, both infinities and both signed zeros. The bounds include values that
 * are not representable in the element type, so the narrowing of the bound is exercised, and
 * an inverted pair for the legacy op, where eager has a well-defined result. Each case asserts
 * that the clip segment was compiled by Triton (both ops have an exact lowering) and that its
 * result equals eager bit for bit.
 */
@Tag("dsp")
class TritonLegacyClipByValueParityTest {

    private static final long[] X_SHAPE = {8, 8};
    private static final int ITERATIONS = 3;

    /**
     * The legacy TRANSFORM_SAME ClipByValue (op 19). nd4j ships no Java class for it, so the
     * test defines one: a standard single-input transform whose extraArgs are {lo, hi}.
     */
    static final class LegacyClipByValueTransform extends BaseTransformSameOp {

        LegacyClipByValueTransform(SameDiff sameDiff, SDVariable x, double lo, double hi) {
            super(sameDiff, x, new Object[]{lo, hi});
        }

        LegacyClipByValueTransform(INDArray x, INDArray z, double lo, double hi) {
            super(x, z);
            this.extraArgs = new Object[]{lo, hi};
        }

        @Override
        public int opNum() {
            return 19;
        }

        @Override
        public String opName() {
            return "ClipByValue";
        }

        @Override
        public List<SDVariable> doDiff(List<SDVariable> gradients) {
            throw new UnsupportedOperationException("Inference-only test op");
        }

        @Override
        public List<DataType> calculateOutputDataTypes(List<DataType> inputDataTypes) {
            return Collections.singletonList(inputDataTypes.get(0));
        }
    }

    static final class ClipCase {
        final String name;
        final boolean legacy;
        final DataType dtype;
        final double lo;
        final double hi;

        ClipCase(String name, boolean legacy, DataType dtype, double lo, double hi) {
            this.name = name;
            this.legacy = legacy;
            this.dtype = dtype;
            this.lo = lo;
            this.hi = hi;
        }

        @Override
        public String toString() {
            return name;
        }
    }

    static Stream<ClipCase> cases() {
        return Stream.of(
                new ClipCase("legacy_float", true, DataType.FLOAT, -0.5, 0.75),
                new ClipCase("legacy_float_zero_lower_bound", true, DataType.FLOAT, 0.0, 1.25),
                // 0.1 and 0.3 are not floats: the bound is narrowed to T before the compare.
                new ClipCase("legacy_float_unrepresentable_bounds", true, DataType.FLOAT, -0.1, 0.3),
                // No lo < hi requirement: x > -1 -> -1, else x < 1 -> 1, NaN stays NaN.
                new ClipCase("legacy_float_inverted_bounds", true, DataType.FLOAT, 1.0, -1.0),
                new ClipCase("legacy_half_unrepresentable_bounds", true, DataType.HALF, -0.1, 0.3),
                new ClipCase("declarable_float", false, DataType.FLOAT, -0.5, 0.75),
                new ClipCase("declarable_float_zero_lower_bound", false, DataType.FLOAT, 0.0, 1.25),
                new ClipCase("declarable_float_unrepresentable_bounds", false, DataType.FLOAT, -0.1, 0.3),
                new ClipCase("declarable_half_unrepresentable_bounds", false, DataType.HALF, -0.1, 0.3));
    }

    private static boolean isTritonAvailable() {
        try {
            return Nd4j.getNativeOps().isTritonAvailable();
        } catch (Throwable t) {
            return false;
        }
    }

    private static INDArray input(int iteration, DataType dtype) {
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
        values[6] = 0.1f;
        values[7] = -0.1f;
        values[8] = 0.3f;
        INDArray asFloat = Nd4j.createFromArray(values).reshape(X_SHAPE);
        return dtype == DataType.FLOAT ? asFloat : asFloat.castTo(dtype);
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

    /** The legacy op's formula in T for FLOAT: bounds narrowed to float, compare in float. */
    private static float[] legacyFloatFormula(float[] x, double lo, double hi) {
        float loT = (float) lo;
        float hiT = (float) hi;
        float[] z = new float[x.length];
        for (int i = 0; i < x.length; i++) {
            z[i] = x[i] > hiT ? hiT : (x[i] < loT ? loT : x[i]);
        }
        return z;
    }

    @ParameterizedTest(name = "{0}")
    @MethodSource("cases")
    void clipThroughTritonMatchesEager(ClipCase c) {
        assumeTrue(isTritonAvailable(), "CUDA backend with Triton JIT unavailable on this build");

        final boolean previousAll = Nd4j.getEnvironment().tritonCompileAll();
        final boolean previousHelpers = Nd4j.getEnvironment().helpersAllowed();
        final boolean dspEnabled = InferenceSession.isDynamicShapePlanEnabled();
        InferenceSession.setDynamicShapePlanEnabled(true);
        Nd4j.getEnvironment().allowHelpers(false);
        try (SameDiff graph = SameDiff.create()) {
            Nd4j.getEnvironment().setTritonCompileAll(true);

            SDVariable x = graph.placeHolder("x", c.dtype, X_SHAPE);
            // Two negations: an element-wise producer fused with the clip, bit-preserving.
            SDVariable producer = graph.math().neg("neg1", graph.math().neg("neg0", x));
            SDVariable out = c.legacy
                    ? new LegacyClipByValueTransform(graph, producer, c.lo, c.hi).outputVariable()
                    : new ClipByValue(graph, producer, c.lo, c.hi).outputVariable();
            graph.setOutputs(out.name());
            graph.setGraphExecutionMode(GraphExecutionMode.TRITON);

            for (int iteration = 0; iteration < ITERATIONS; iteration++) {
                INDArray xIn = input(iteration, c.dtype);

                INDArray eager = c.legacy
                        ? Nd4j.exec(new LegacyClipByValueTransform(xIn, xIn.ulike(), c.lo, c.hi))
                        : Nd4j.exec(new ClipByValue(xIn, c.lo, c.hi))[0];
                float[] eagerValues = eager.castTo(DataType.FLOAT).data().asFloat();
                if (c.dtype == DataType.FLOAT) {
                    // Guard the reference itself: for FLOAT both ops reduce to the same
                    // select on the float bounds (the custom op compares in double, which
                    // selects the same lanes for float x and stores (float) bound).
                    assertSameBits(legacyFloatFormula(xIn.data().asFloat(), c.lo, c.hi), eagerValues,
                            c.name + ": eager result does not follow the native clip formula");
                }

                INDArray actual = graph.output(Collections.singletonMap("x", xIn), out.name()).get(out.name());
                assertArrayEquals(X_SHAPE, actual.shape(), c.name + ": shape at iteration " + iteration);
                assertEquals(c.dtype, actual.dataType(), c.name + ": dtype at iteration " + iteration);
                assertSameBits(eagerValues, actual.castTo(DataType.FLOAT).data().asFloat(),
                        c.name + ": Triton clip diverged from eager at iteration " + iteration);
            }

            DspHandle handle = graph.dsp();
            boolean compiledByTriton = false;
            StringBuilder backends = new StringBuilder();
            for (int i = 0; i < handle.numSegments(); i++) {
                String backend = handle.segmentCompiledBackend(i);
                backends.append(i).append('=').append(backend).append("; ");
                if (backend != null && backend.contains("Triton")) compiledByTriton = true;
            }
            assertTrue(compiledByTriton, c.name + ": the clip segment must be compiled by Triton with the "
                    + (c.legacy ? "legacy transform's" : "custom op's") + " own contract. Segments: " + backends);
        } finally {
            Nd4j.getEnvironment().allowHelpers(previousHelpers);
            Nd4j.getEnvironment().setTritonCompileAll(previousAll);
            InferenceSession.setDynamicShapePlanEnabled(dspEnabled);
        }
    }
}
