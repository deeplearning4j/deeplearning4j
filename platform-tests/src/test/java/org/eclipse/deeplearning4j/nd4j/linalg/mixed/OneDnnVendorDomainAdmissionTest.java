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
package org.eclipse.deeplearning4j.nd4j.linalg.mixed;

import org.eclipse.deeplearning4j.nd4j.autodiff.samediff.KernelCatalogComparison;
import org.junit.jupiter.api.parallel.Isolated;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.api.ops.impl.transforms.same.Cube;
import org.nd4j.linalg.api.ops.impl.transforms.strict.ELU;
import org.nd4j.linalg.api.ops.impl.transforms.strict.Mish;
import org.nd4j.linalg.api.ops.impl.transforms.strict.SoftPlus;
import org.nd4j.linalg.factory.Environment;
import org.nd4j.linalg.factory.Nd4j;

import java.util.ArrayList;
import java.util.List;
import java.util.function.Supplier;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * Pre-call admission of the CPU oneDNN eltwise helpers. The oneDNN eltwise helper runs on every operand: the vendor
 * domain scan that declined elements outside an activation's domain (platform/mkldnn/onednnPrimitives.cpp
 * {@code forwardDomainRejection}, {@code repeatedProductDomainRejection}) is gone, so no call is declined before the
 * vendor runs and the vendor result is compared with native.
 *
 * <p>For a transform (cube, the repeated-multiplication UNARY_MATH row, and Mish, the legacy strict transform's
 * ELEMENTWISE/1 row) and for the activations relu, softplus and elu this class proves:
 * <ul>
 *   <li>a finite operand is admitted: the oneDNN helper runs and its result is bit-exact with native for the exact
 *       rows (cube, relu) and within the row's declared delegation bound ({@code COVERAGE_DELEGATION_ULP}) for the
 *       rows that evaluate exp in the vendor's few-ulp form (Mish, softplus, elu);</li>
 *   <li>NaN, infinities, zeros and subnormal elements, wherever they sit in the operand -- the first element, either
 *       side of a block boundary, the middle and the last -- also run on the vendor, and the result is compared with
 *       native the same way. NEEDS_TOLERANCE: these special values are compared bit for bit here; no bound is
 *       declared for them in this file.</li>
 * </ul>
 */
@Isolated("Toggles the process-wide helper switch and the native op-timing tracker")
public class OneDnnVendorDomainAdmissionTest {

    /** Elements per operand: several 2048-element blocks, so the vendor kernel runs on several threads. */
    private static final int LENGTH = 131072;
    /** Where an edge element sits: first, either side of the first 2048-element boundary, the middle, last. */
    private static final int[] POSITIONS = {0, 2047, 2048, LENGTH / 2, LENGTH - 1};

    private static <T> T withHelpers(boolean helpers, Supplier<T> body) {
        Environment env = Nd4j.getEnvironment();
        boolean previous = env.helpersAllowed();
        env.allowHelpers(helpers);
        try {
            return body.get();
        } finally {
            env.allowHelpers(previous);
        }
    }

    private static void assumeOneDnn() {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        assumeTrue(DelegationHelperProbe.buildDeclares("HAVE_ONEDNN"), "HAVE_ONEDNN is not compiled in");
    }

    // ------------------------------------------------------------------------------------------
    // Edge elements and the ops under test
    // ------------------------------------------------------------------------------------------

    private interface Call {
        INDArray run(INDArray x);
    }

    private static final class Edge {
        final String name;
        final float value;

        Edge(String name, float value) {
            this.name = name;
            this.value = value;
        }

        @Override
        public String toString() {
            return name;
        }
    }

    private static final Edge NAN = new Edge("NaN", Float.NaN);
    private static final Edge POSITIVE_INFINITY = new Edge("+inf", Float.POSITIVE_INFINITY);
    private static final Edge NEGATIVE_INFINITY = new Edge("-inf", Float.NEGATIVE_INFINITY);
    private static final Edge POSITIVE_ZERO = new Edge("+0", 0f);
    private static final Edge NEGATIVE_ZERO = new Edge("-0", -0f);
    private static final Edge SUBNORMAL = new Edge("subnormal", Float.MIN_VALUE);
    private static final Edge NEGATIVE_SUBNORMAL = new Edge("-subnormal", -Float.MIN_VALUE);
    private static final Edge LARGEST_SUBNORMAL = new Edge("largest subnormal", Math.nextDown(Float.MIN_NORMAL));
    private static final Edge NEGATIVE_ELEMENT = new Edge("negative element", -1f);
    private static final Edge SQUARE_IS_SUBNORMAL = new Edge("square is subnormal", 1e-20f);
    private static final Edge CUBE_OVERFLOWS = new Edge("cube overflows", 1e13f);
    private static final Edge INSIDE_ZERO_BAND = new Edge("inside the band around zero", -0.25f);

    /** One op under test and the operand facts its admission is checked against. */
    private static final class Case {
        final String name;
        /** The registered row the call is recorded under: a declarable op name, or {@code <family>/<functor>}. */
        final String row;
        /** A legacy transform: its helper row is named by the helper, so "ran" is read from any legacy row. */
        final boolean legacy;
        /** The row evaluates exp in the vendor's few-ulp form and is held to its declared delegation bound. */
        final boolean approximate;
        final Call call;
        /** {@code LENGTH} finite elements. */
        final float[] inside;
        /** The edge elements every row runs on, each at every position of the operand. */
        final Edge[] edges;

        Case(String name, String row, boolean legacy, boolean approximate, Call call, float[] inside, Edge[] edges) {
            this.name = name;
            this.row = row;
            this.legacy = legacy;
            this.approximate = approximate;
            this.call = call;
            this.inside = inside;
            this.edges = edges;
        }

        @Override
        public String toString() {
            return name;
        }
    }

    private static INDArray exec(String op, INDArray x, Double... tArgs) {
        INDArray out = Nd4j.create(x.dataType(), x.shape());
        DynamicCustomOp.DynamicCustomOpsBuilder builder = DynamicCustomOp.builder(op).addInputs(x).addOutputs(out);
        if (tArgs.length > 0) builder.addFloatingPointArguments(tArgs);
        Nd4j.exec(builder.build());
        return out;
    }

    private static List<Case> allCases() {
        List<Case> cases = new ArrayList<>();
        // The transform: x * x * x, one binary_mul primitive with a binary_mul post-op. Exact on every element whose
        // partial products stay zero or normal and finite; NaN, infinities, subnormals and any x whose square or cube
        // leaves the normal range are edge elements the vendor runs on, compared with native.
        cases.add(new Case("cube", "cube", false, false, x -> Nd4j.exec(new Cube(x, null))[0],
                ramp(-3f, 0.0625f, 97),
                new Edge[]{NAN, POSITIVE_INFINITY, NEGATIVE_INFINITY, SUBNORMAL, NEGATIVE_SUBNORMAL, LARGEST_SUBNORMAL,
                        SQUARE_IS_SUBNORMAL, CUBE_OVERFLOWS}));
        // The legacy strict transform: mish(x) on the MISH row, over a non-negative finite operand.
        cases.add(new Case("mish (legacy transform)", "transform_strict/Mish", true, true, x -> {
            INDArray z = Nd4j.createUninitialized(x.dataType(), x.shape());
            Nd4j.getExecutioner().exec(new Mish(x, z));
            return z;
        }, ramp(0f, 0.0625f, 113),
                new Edge[]{NAN, POSITIVE_INFINITY, NEGATIVE_INFINITY, SUBNORMAL, NEGATIVE_SUBNORMAL, LARGEST_SUBNORMAL,
                        NEGATIVE_ELEMENT}));
        // The activations. relu is exact on the normal operands; its edge elements run on the vendor too.
        cases.add(new Case("relu", "relu", false, false, x -> exec("relu", x, 0.0), signedRamp(0.0625f, 0.0625f, 113),
                new Edge[]{NAN, POSITIVE_ZERO, NEGATIVE_ZERO, SUBNORMAL, NEGATIVE_SUBNORMAL, LARGEST_SUBNORMAL,
                        POSITIVE_INFINITY}));
        cases.add(new Case("softplus", "softplus", false, true, x -> Nd4j.exec(new SoftPlus(x, null))[0],
                ramp(-0.3125f, 0.0625f, 113),
                new Edge[]{NAN, POSITIVE_INFINITY, NEGATIVE_INFINITY, SUBNORMAL, NEGATIVE_SUBNORMAL, LARGEST_SUBNORMAL,
                        NEGATIVE_ELEMENT}));
        cases.add(new Case("elu", "elu", false, true, x -> Nd4j.exec(new ELU(x, null))[0],
                signedRamp(0.5f, 0.0625f, 113),
                new Edge[]{NAN, POSITIVE_ZERO, NEGATIVE_ZERO, SUBNORMAL, NEGATIVE_SUBNORMAL, LARGEST_SUBNORMAL,
                        INSIDE_ZERO_BAND, POSITIVE_INFINITY}));
        return cases;
    }

    /** {@link #LENGTH} finite values {@code start + (i % period) * step}, every step exactly representable. */
    private static float[] ramp(float start, float step, int period) {
        float[] values = new float[LENGTH];
        for (int i = 0; i < LENGTH; i++) {
            values[i] = start + (i % period) * step;
        }
        return values;
    }

    /** {@link #LENGTH} finite values of alternating sign whose magnitude is {@code first + k * step}, never below {@code first}. */
    private static float[] signedRamp(float first, float step, int period) {
        float[] values = new float[LENGTH];
        for (int i = 0; i < LENGTH; i++) {
            float magnitude = first + ((i / 2) % period) * step;
            values[i] = i % 2 == 0 ? magnitude : -magnitude;
        }
        return values;
    }

    private static float[] withEdge(float[] inside, int position, float value) {
        float[] values = inside.clone();
        values[position] = value;
        return values;
    }

    private static INDArray rowVector(float[] values) {
        return Nd4j.create(values).reshape(1, values.length).castTo(DataType.FLOAT);
    }

    static Stream<Arguments> cases() {
        return allCases().stream().map(Arguments::of);
    }

    static Stream<Arguments> edgeCases() {
        List<Arguments> out = new ArrayList<>();
        for (Case c : allCases()) {
            for (Edge edge : c.edges) {
                out.add(Arguments.of(c, edge));
            }
        }
        return out.stream();
    }

    // ------------------------------------------------------------------------------------------
    // Reading what ran
    // ------------------------------------------------------------------------------------------

    private static boolean ranOnOneDnn(Case c, Runnable body) {
        return c.legacy ? HelperEngineTiming.legacyHelperRanOn(HelperEngineTiming.ONEDNN, body)
                : HelperEngineTiming.helperRanOn(c.row, HelperEngineTiming.ONEDNN, body);
    }

    // ------------------------------------------------------------------------------------------
    // Comparisons
    // ------------------------------------------------------------------------------------------

    private static void assertBitExact(INDArray expected, INDArray actual, String what) {
        assertArrayEquals(expected.shape(), actual.shape(), what + ": shape mismatch");
        float[] e = expected.dup('c').data().asFloat();
        float[] a = actual.dup('c').data().asFloat();
        assertEquals(e.length, a.length, what + ": length mismatch");
        StringBuilder mismatches = new StringBuilder();
        int count = 0;
        for (int i = 0; i < e.length; i++) {
            if (Float.floatToRawIntBits(e[i]) != Float.floatToRawIntBits(a[i])) {
                if (count < 10) {
                    mismatches.append("\n  [").append(i).append("] expected=").append(e[i])
                            .append(" (0x").append(Integer.toHexString(Float.floatToRawIntBits(e[i]))).append(")")
                            .append(" actual=").append(a[i])
                            .append(" (0x").append(Integer.toHexString(Float.floatToRawIntBits(a[i]))).append(')');
                }
                count++;
            }
        }
        assertEquals(0, count, what + ": " + count + " of " + e.length + " elements differ" + mismatches);
    }

    /**
     * An exp-evaluated row is held to its one declared delegation bound on the oneDNN vendor (the native catalog's
     * {@code COVERAGE_DELEGATION_ULP}) and to the bit where none is declared; every other row is bit-exact.
     */
    private static void assertMatchesNative(Case c, INDArray nativeOut, INDArray helperOut, String what) {
        if (c.approximate) {
            KernelCatalogComparison.assertDelegationMatchesNative("oneDNN", c.row, what, nativeOut, helperOut);
        } else {
            assertBitExact(nativeOut, helperOut, what);
        }
    }

    // ------------------------------------------------------------------------------------------
    // The tests
    // ------------------------------------------------------------------------------------------

    /** A finite operand is admitted: the oneDNN helper runs, and its result equals native. */
    @ParameterizedTest(name = "{0}")
    @MethodSource("cases")
    void finiteOperandIsAdmittedAndMatchesNative(Case c) {
        assumeOneDnn();
        INDArray x = rowVector(c.inside);
        INDArray nativeOut = withHelpers(false, () -> c.call.run(x.dup()));
        INDArray[] helperOut = new INDArray[1];
        boolean ran = ranOnOneDnn(c, () -> helperOut[0] = withHelpers(true, () -> c.call.run(x.dup())));
        assertTrue(ran, c.name + ": the oneDNN helper must admit a finite operand");
        assertMatchesNative(c, nativeOut, helperOut[0], c.name + " finite operand");
    }

    /**
     * An edge element anywhere in the operand reaches the vendor: the helper runs at every position, and its result is
     * compared with native. NEEDS_TOLERANCE: NaN, the infinities, zeros and subnormals are compared bit for bit here;
     * no bound is declared for them in this file.
     */
    @ParameterizedTest(name = "{0} / {1}")
    @MethodSource("edgeCases")
    void edgeRunsOnTheVendorAndMatchesNative(Case c, Edge edge) {
        assumeOneDnn();
        for (int position : POSITIONS) {
            INDArray x = rowVector(withEdge(c.inside, position, edge.value));
            INDArray nativeOut = withHelpers(false, () -> c.call.run(x.dup()));
            INDArray[] helperOut = new INDArray[1];
            boolean ran = ranOnOneDnn(c, () -> helperOut[0] = withHelpers(true, () -> c.call.run(x.dup())));
            String what = c.name + " with " + edge.name + " at element " + position;
            assertTrue(ran, what + ": the oneDNN helper must run on the vendor");
            // onednnPrimitives.cpp (oneDnnEpilogueFactsExceptPickRule / VendorEdgeFacts.h oneDnnReluEdges):
            // eager oneDNN relu runs the raw vendor eltwise_relu and declares its NaN -> +0.0 and -0.0 -> +0.0 picks.
            if ("relu".equals(c.row) && (edge == NAN || edge == NEGATIVE_ZERO)) {
                assertEquals(0, Float.floatToRawIntBits(helperOut[0].getFloat(0, position)),
                        what + ": oneDNN relu declared edge fact maps " + edge.name + " to +0.0");
                INDArray expectedAdjusted = nativeOut.dup();
                expectedAdjusted.putScalar(0, position, 0.0f);
                assertMatchesNative(c, expectedAdjusted, helperOut[0], what);
            } else {
                assertMatchesNative(c, nativeOut, helperOut[0], what);
            }
        }
    }
}
