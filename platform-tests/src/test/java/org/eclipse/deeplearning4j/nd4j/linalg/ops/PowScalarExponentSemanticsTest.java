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
package org.eclipse.deeplearning4j.nd4j.linalg.ops;

import org.eclipse.deeplearning4j.nd4j.autodiff.samediff.KernelCatalogComparison;
import org.eclipse.deeplearning4j.nd4j.autodiff.samediff.VendorEdgeContract;
import org.eclipse.deeplearning4j.nd4j.linalg.mixed.DelegationHelperProbe;
import org.eclipse.deeplearning4j.nd4j.linalg.mixed.HelperEngineTiming;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.parallel.Isolated;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.EnumSource;
import org.junit.jupiter.params.provider.ValueSource;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.impl.transforms.custom.Pow;
import org.nd4j.linalg.factory.Environment;
import org.nd4j.linalg.factory.Nd4j;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * Pow with a scalar exponent. The native op (broadcastable/pow.cpp, scalar::Pow) rounds the exponent to the base's
 * type and evaluates p_pow: powf in f32 for float, half and bfloat16 storage, rounded once to the storage type. So
 * the results follow C pow: pow(-0, 0.5) = +0, pow(-inf, 0.5) = +inf, pow(-2, 3) = -8, pow(NaN, 0) = 1,
 * pow(-1, inf) = 1. The CPU powf (glibc) is within one ulp of the correctly rounded power, the CUDA device powf
 * within four (CUDA C Programming Guide, single-precision maximum ulp errors).
 *
 * The oneDNN helper (the eltwise_pow row of platform/mkldnn/onednnOps.cpp) runs eltwise_pow, which calls the same
 * powf except that its x64 JIT evaluates the exponents -1, 0.5 and 2 as 1 / x, sqrt(x) and x * x. With helpers
 * enabled every result must match the native op with helpers disabled: bit for bit for every exponent evaluated
 * through powf, and for the three rewritten exponents within one f32 ulp where both results are normal and bit for
 * bit everywhere else. The helper admits every call: the vendor runs on every base element, zeros, infinities,
 * subnormals and NaN included, and each result is held to the same bounds.
 */
@Isolated("Toggles the process-wide helper switch")
public class PowScalarExponentSemanticsTest {

    /** Signed zeros, infinities, NaN, subnormals, and the f32 overflow / subnormal boundaries of 1 / x and x * x. */
    private static final float[] VALUES = {
            -0.0f, 0.0f, Float.NEGATIVE_INFINITY, Float.POSITIVE_INFINITY, Float.NaN,
            Float.MIN_VALUE, -Float.MIN_VALUE, 1e-40f, -1e-40f, Float.MIN_NORMAL, -Float.MIN_NORMAL,
            0x1p-64f, 0x1p-63f, -0x1p-63f, 1e-20f, 1.5e19f, 0x1p63f, 0x1p64f, -0x1p64f, 1e20f,
            0x1p126f, -0x1p126f, 0x1p127f, Float.MAX_VALUE, -Float.MAX_VALUE,
            -3f, -2f, -1.5f, -1f, -0.5f, 0.1f, 0.25f, 0.5f, 1f, 1.5f, 2f, 3f, 10f, 1e-3f, 12345.678f};

    /** The exponents the x64 JIT does not evaluate with powf and checks only up to rounding. */
    private static boolean rewritten(float exponent) {
        return exponent == -1f || exponent == 0.5f || exponent == 2f;
    }

    /** Distance of the backend's powf from the correctly rounded power, in f32 ulps. */
    private static int nativePowUlps() {
        return Nd4j.getEnvironment().isCPU() ? 1 : 4;
    }

    @ParameterizedTest(name = "exponent {0}")
    @ValueSource(floats = {-1f, 0.5f, 2f, 0f, -0f, 1f, 3f, -2f, 1.5f, -2.5f, 0.25f, 100f,
            Float.POSITIVE_INFINITY, Float.NEGATIVE_INFINITY})
    public void helperMatchesNativeAndCPow(float exponent) {
        INDArray x = Nd4j.createFromArray(VALUES);
        INDArray y = Nd4j.scalar(exponent);

        float[] nativeResult = pow(x, y, false);
        float[] helper = withPowVendorEdges(x, y, nativeResult, pow(x, y, true), "pow exponent " + exponent);
        assertArrayEquals(VALUES, x.toFloatVector(), 0f, "the base must not be modified");

        for (int i = 0; i < VALUES.length; i++) {
            String what = "pow(" + VALUES[i] + ", " + exponent + ")";
            assertWithinUlps(cPow(VALUES[i], exponent), nativeResult[i], nativePowUlps(), "native " + what);
            if (rewritten(exponent) && normal(helper[i]) && normal(nativeResult[i]))
                assertWithinUlps(nativeResult[i], helper[i], 1, "helper " + what);
            else
                assertSameValue(nativeResult[i], helper[i], "helper " + what);
        }
    }

    /**
     * The output is the base. The full grid holds sqrt(-inf), which is NaN where native gives +inf: the vendor runs the
     * aliased call on it and the result is compared with native (modulo declared vendor edges). {@link #oneDnnRunsTheExactInPlaceAlias}
     * covers the alias on the same grid with the helper admitted.
     */
    @ParameterizedTest(name = "exponent {0}")
    @ValueSource(floats = {2f, 0.5f, -1f, 3f})
    public void inPlaceMatchesNative(float exponent) {
        INDArray base = Nd4j.createFromArray(VALUES);
        INDArray y = Nd4j.scalar(exponent);
        float[] expected = pow(base, y, false);

        INDArray x = Nd4j.createFromArray(VALUES);
        Pow op = new Pow(x, y);
        op.addOutputArgument(x);
        runWithHelpers(true, () -> Nd4j.exec(op));
        float[] actual = withPowVendorEdges(base, y, expected, x.toFloatVector(), "in-place pow exponent " + exponent);
        for (int i = 0; i < VALUES.length; i++)
            assertSameValue(expected[i], actual[i], "in-place pow(" + VALUES[i] + ", " + exponent + ")");
    }

    private static void assumeOneDnn() {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        assumeTrue(Environment.buildInfoDeclares(Nd4j.getBackend().buildInfo(), "HAVE_ONEDNN"),
                "HAVE_ONEDNN is not compiled in");
    }

    /**
     * The full grid holds NaN, zeros, infinities and subnormals: the oneDNN helper admits the whole call, runs the
     * vendor on every element, and the result is held to native's bounds element by element.
     */
    @ParameterizedTest(name = "exponent {0}")
    @ValueSource(floats = {-1f, 0.5f, 2f, 0f, -0f, 1f, 3f, -2f, 1.5f, -2.5f, 0.25f, 100f,
            Float.POSITIVE_INFINITY, Float.NEGATIVE_INFINITY})
    public void oneDnnRunsTheEdgeGrid(float exponent) {
        assumeOneDnn();
        INDArray x = Nd4j.createFromArray(VALUES);
        INDArray y = Nd4j.scalar(exponent);

        float[][] helper = new float[1][];
        boolean ran = HelperEngineTiming.helperRanOn("Pow", HelperEngineTiming.ONEDNN,
                () -> helper[0] = pow(x, y, true));
        assertTrue(ran, "pow with exponent " + exponent + ": the oneDNN helper must admit the edge grid");
        assertArrayEquals(VALUES, x.toFloatVector(), 0f, "the base must not be modified");
        float[] nativeResult = pow(x, y, false);
        assertHelperMatchesNative(VALUES, exponent, nativeResult,
                withPowVendorEdges(x, y, nativeResult, helper[0], "oneDnn pow exponent " + exponent));
    }

    /**
     * The output is the base: the exact in-place alias stays on the oneDNN path over the whole base and still matches
     * native.
     */
    @ParameterizedTest(name = "exponent {0}")
    @ValueSource(floats = {2f, 0.5f, -1f, 3f})
    public void oneDnnRunsTheExactInPlaceAlias(float exponent) {
        assumeOneDnn();
        INDArray base = Nd4j.createFromArray(VALUES);
        INDArray y = Nd4j.scalar(exponent);
        float[] expected = pow(base, y, false);

        INDArray x = Nd4j.createFromArray(VALUES);
        Pow op = new Pow(x, y);
        op.addOutputArgument(x);
        boolean ran = HelperEngineTiming.helperRanOn("Pow", HelperEngineTiming.ONEDNN,
                () -> runWithHelpers(true, () -> Nd4j.exec(op)));
        assertTrue(ran, "in-place pow with exponent " + exponent + ": the oneDNN helper must admit the exact alias");
        assertHelperMatchesNative(VALUES, exponent, expected,
                withPowVendorEdges(base, y, expected, x.toFloatVector(), "oneDnn in-place pow exponent " + exponent));
    }

    private static float[] withPowVendorEdges(INDArray x, INDArray y, float[] nativeResult, float[] helper,
                                              String context) {
        if (!Nd4j.getEnvironment().isCPU()
                || !Environment.buildInfoDeclares(Nd4j.getBackend().buildInfo(), "HAVE_ONEDNN")) {
            return helper;
        }
        return KernelCatalogComparison.withDeclaredVendorEdges("oneDNN", "Pow", context, new INDArray[]{x, y},
                VendorEdgeContract.CallParams.NONE, Nd4j.createFromArray(nativeResult), Nd4j.createFromArray(helper),
                null).toFloatVector();
    }

    private static void assertHelperMatchesNative(float[] base, float exponent, float[] nativeResult, float[] helper) {
        for (int i = 0; i < base.length; i++) {
            String what = "pow(" + base[i] + ", " + exponent + ")";
            assertWithinUlps(cPow(base[i], exponent), nativeResult[i], nativePowUlps(), "native " + what);
            if (rewritten(exponent) && normal(helper[i]) && normal(nativeResult[i]))
                assertWithinUlps(nativeResult[i], helper[i], 1, "helper " + what);
            else
                assertSameValue(nativeResult[i], helper[i], "helper " + what);
        }
    }

    /** A [1, 1] exponent is a scalar but broadcasts a rank-1 base to [1, n]; the output is not the base's shape. */
    @Test
    public void rankOneBaseWithMatrixExponent() {
        float[] base = {0.5f, 2f, 3f, -2f, 10f};
        INDArray x = Nd4j.createFromArray(base);
        INDArray y = Nd4j.createFromArray(new float[][]{{3f}});

        INDArray z = Nd4j.exec(new Pow(x, y))[0];
        assertArrayEquals(new long[]{1, base.length}, z.shape());
        float[] actual = z.toFloatVector();
        for (int i = 0; i < base.length; i++)
            assertWithinUlps(cPow(base[i], 3f), actual[i], nativePowUlps(),
                    "pow(" + base[i] + ", 3) broadcast to [1, n]");
    }

    enum LowPrecision {
        /** half(2.0004) = 2: 250^2 = 62500, 250^2.0004 = 62638, four half ulps (32) apart. */
        HALF(DataType.HALF, 250f, 2.0004, 10),
        /** bfloat16(2.003) = 2: 1e10^2.003 is 7% above 1e10^2, twelve bfloat16 ulps. */
        BFLOAT16(DataType.BFLOAT16, 1e10f, 2.003, 7);

        final DataType dataType;
        final float base;
        final double exponent;
        final int mantissaBits;

        LowPrecision(DataType dataType, float base, double exponent, int mantissaBits) {
            this.dataType = dataType;
            this.base = base;
            this.exponent = exponent;
            this.mantissaBits = mantissaBits;
        }

        double ulp(double v) {
            return Math.scalb(1.0, Math.getExponent(v) - mantissaBits);
        }
    }

    /**
     * ScalarOperandTypes.h widens scalar ops so no operand is narrowed: a DOUBLE scalar exponent against a HALF or
     * BFLOAT16 base computes in DOUBLE (preserving the unrounded exponent) and rounds once to the storage output.
     * Both helpers=true and helpers=false must agree with that widened computation.
     */
    @ParameterizedTest
    @EnumSource(LowPrecision.class)
    public void exponentIsRoundedToTheStorageType(LowPrecision type) {
        INDArray x = Nd4j.scalar(type.base).castTo(type.dataType).reshape(1);
        double storedBase = x.getDouble(0);
        double storedExponent = Nd4j.scalar(type.exponent).castTo(type.dataType).getDouble(0);
        double roundedPow = cPow(storedBase, storedExponent);
        double expected = cPow(storedBase, type.exponent);
        assertTrue(Math.abs(expected - roundedPow) > 2 * type.ulp(expected),
                "the base must separate the unrounded exponent's power from the rounded one");

        double[] results = new double[2];
        int idx = 0;
        for (boolean helpers : new boolean[]{true, false}) {
            INDArray z = Nd4j.create(type.dataType, 1);
            Pow op = new Pow(x, Nd4j.scalar(type.exponent));
            op.addOutputArgument(z);
            runWithHelpers(helpers, () -> Nd4j.exec(op));
            double actual = z.getDouble(0);
            results[idx++] = actual;
            assertTrue(Math.abs(actual - expected) <= type.ulp(expected),
                    type + " pow(" + storedBase + ", " + type.exponent + ") with helpers " + helpers
                            + ": expected " + expected + " (unrounded exponent " + type.exponent + "), got " + actual);
        }
        assertEquals(results[1], results[0], 0.0, type + ": helpers=true must match helpers=false");
    }

    private static float[] pow(INDArray x, INDArray y, boolean helpers) {
        INDArray z = Nd4j.create(DataType.FLOAT, x.length());
        Pow op = new Pow(x, y);
        op.addOutputArgument(z);
        runWithHelpers(helpers, () -> Nd4j.exec(op));
        return z.toFloatVector();
    }

    private static void runWithHelpers(boolean helpers, Runnable body) {
        Environment environment = Nd4j.getEnvironment();
        boolean previous = environment.helpersAllowed();
        environment.allowHelpers(helpers);
        try {
            body.run();
        } finally {
            environment.allowHelpers(previous);
        }
    }

    /** C pow, which differs from Java's at |x| == 1 with an infinite exponent. */
    private static double cPow(double x, double e) {
        if (x == 1.0 || (x == -1.0 && Double.isInfinite(e)))
            return 1.0;
        return StrictMath.pow(x, e);
    }

    private static float cPow(float x, float e) {
        return (float) cPow((double) x, (double) e);
    }

    private static boolean normal(float v) {
        float a = Math.abs(v);
        return a >= Float.MIN_NORMAL && a <= Float.MAX_VALUE;
    }

    /** Equal, NaN included; a zero must keep its sign. */
    private static void assertSameValue(float expected, float actual, String what) {
        if (Float.isNaN(expected)) {
            assertTrue(Float.isNaN(actual), what + ": expected NaN, got " + actual);
            return;
        }
        assertEquals(Float.floatToIntBits(expected), Float.floatToIntBits(actual),
                what + ": expected " + expected + ", got " + actual);
    }

    /**
     * At most {@code maxUlps} representable f32 values apart: the overflow to infinity and the underflow to zero are
     * one step each, like any other rounding. NaN must stay NaN, and two zeros must have the same sign.
     */
    private static void assertWithinUlps(float expected, float actual, int maxUlps, String what) {
        if (Float.isNaN(expected) || Float.isNaN(actual) || (expected == 0f && actual == 0f)) {
            assertSameValue(expected, actual, what);
            return;
        }
        long distance = Math.abs(orderedBits(expected) - orderedBits(actual));
        assertTrue(distance <= maxUlps,
                what + ": expected " + expected + " within " + maxUlps + " ulp, got " + actual + " (" + distance + ")");
    }

    /** The float's position on the number line: consecutive floats differ by one, and -0 and +0 coincide. */
    private static long orderedBits(float v) {
        int bits = Float.floatToIntBits(v);
        return bits >= 0 ? bits : -(long) (bits & Integer.MAX_VALUE);
    }
}
