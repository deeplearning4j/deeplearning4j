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

import org.eclipse.deeplearning4j.nd4j.autodiff.samediff.TranscendentalUlp;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.parallel.Isolated;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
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
 * Measures how far cuDNN's own transcendental kernels sit from native's, the figures the {@code CUDNN} evaluator
 * (TranscendentalUlpBounds.h) declares once measured -- never a guessed number. Until then the evaluator declares
 * nothing and the catalog prints cuDNN's approximate rows as COVERAGE_DELEGATION_UNTESTED.
 *
 * <p>Each probe runs one approximate cuDNN row helpers-on and helpers-off over a dense finite domain and prints
 * {@code CUDNN_ULP_MEASURED <probe> <leaf> <dtype> max=<ulp> at x=... nonFinite=<n> signedZero=<n>}:
 * <ul>
 *   <li>A LEAF probe IS the declared op: tanh (TranscendentalUlpBounds.h's TANH). Only it may become a declared
 *       CUDNN figure, and only from its true maximum: {@link #tanhExhaustiveHalf} and {@link #tanhExhaustiveFloat}
 *       visit every bit pattern, and {@link #tanhDenseDouble} states its sampling beside the figure
 *       ({@code CUDNN_ULP_DECLARABLE}).</li>
 *   <li>Every other probe is a ROW figure ({@code CUDNN_ULP_MEASURED}), printed for the record and never declared as
 *       a leaf ULP. sigmoid is not a transcendentalOps() member, and its exp error reaches the output with gain
 *       (1 - s), which vanishes for x &gt; 0; whether cuDNN even builds it from exp is not visible. softmax,
 *       log_softmax (over a row) and lrn (over a channel window) also carry the vendor's fold order. So CUDNN's EXP,
 *       LOG and POW stay undeclared and those rows stay DELEGATED-UNTESTED.</li>
 * </ul>
 * A different non-finite or signed-zero outcome is never inside a bound (TranscendentalUlpBounds.h, NumericsPermission.h
 * "SIGNIFICANT"): it is counted and printed as a defect to fix at its root. The test asserts only that cuDNN ran each
 * row, so a measurement never turns into a known-red cell.
 */
@Isolated("Toggles the process-wide helper switch and op timing")
public class CudnnTranscendentalUlpMeasurementTest {

    private static boolean cudaBackendWithCudnn() {
        return !Nd4j.getEnvironment().isCPU()
                && Environment.buildInfoDeclares(Nd4j.getBackend().buildInfo(), "HAVE_CUDNN");
    }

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

    /** A cuDNN approximate row, the leaf its measurement speaks for, and whether that leaf reaches the output alone. */
    enum Probe {
        SIGMOID("sigmoid", "sigmoid", false),
        TANH("tanh", "tanh", true),
        SOFTMAX("softmax", "exp", false),
        LOG_SOFTMAX("log_softmax", "log", false),
        LRN("lrn", "pow", false);

        final String op;
        final String leaf;
        final boolean elementwise;

        Probe(String op, String leaf, boolean elementwise) {
            this.op = op;
            this.leaf = leaf;
            this.elementwise = elementwise;
        }
    }

    static Stream<Arguments> cases() {
        List<Arguments> out = new ArrayList<>();
        for (Probe probe : Probe.values())
            for (DataType dtype : new DataType[]{DataType.HALF, DataType.FLOAT, DataType.DOUBLE})
                // cuDNN's dtype table (cudnnUtils.cu cudnnFamilyStorage): LRN forward stores FLOAT32 / DOUBLE only
                // (cudnnUtils.h: cuDNN rounds lrnAlpha / lrnBeta / lrnK to the tensor type), so no HALF LRN row exists.
                if (!(probe == Probe.LRN && dtype == DataType.HALF)) out.add(Arguments.of(probe, dtype));
        return out.stream();
    }

    /** Dense finite values across [-lo, hi], 4096 of them, plus both zeros. */
    private static double[] sweep(double lo, double hi) {
        int n = 4096;
        double[] values = new double[n + 2];
        for (int i = 0; i < n; i++) values[i] = -lo + (hi + lo) * i / (n - 1);
        values[n] = 0.0;
        values[n + 1] = -0.0;
        return values;
    }

    private static INDArray input(Probe probe, DataType dtype) {
        switch (probe) {
            case SIGMOID:
            case TANH:
                // Past |x| = 20 both saturate in every storage type; inside it every exponent band is visited.
                return Nd4j.createFromArray(sweep(20.0, 20.0)).castTo(dtype);
            case SOFTMAX:
            case LOG_SOFTMAX: {
                // 64 rows of 64 logits, the row spread growing from 1 to 80 so the shifts cover exp's whole domain.
                double[] values = new double[64 * 64];
                for (int r = 0; r < 64; r++) {
                    double spread = 1.0 + 79.0 * r / 63.0;
                    for (int j = 0; j < 64; j++) values[r * 64 + j] = -spread * ((7919L * j) % 64) / 63.0 + 2.0;
                }
                return Nd4j.createFromArray(values).reshape(64, 64).castTo(dtype);
            }
            case LRN: {
                // NCHW [2, 16, 8, 8], positive and negative activations of ordinary size.
                double[] values = new double[2 * 16 * 8 * 8];
                for (int i = 0; i < values.length; i++) values[i] = ((i * 37) % 97) / 16.0 - 3.0;
                return Nd4j.createFromArray(values).reshape(2, 16, 8, 8).castTo(dtype);
            }
            default:
                throw new IllegalArgumentException(probe.name());
        }
    }

    private static INDArray run(Probe probe, boolean helpers, INDArray x) {
        return withHelpers(helpers, () -> {
            DynamicCustomOp.DynamicCustomOpsBuilder call = DynamicCustomOp.builder(probe.op).addInputs(x);
            if (probe == Probe.LRN) call.addFloatingPointArguments(1.0, 1e-2, 0.75).addIntegerArguments(2, 2);
            if (probe == Probe.SOFTMAX || probe == Probe.LOG_SOFTMAX) call.addIntegerArguments(1);
            return Nd4j.exec(call.build())[0].dup();
        });
    }

    @ParameterizedTest(name = "{0} {1}")
    @MethodSource("cases")
    void measureCudnnAgainstNative(Probe probe, DataType dtype) {
        assumeTrue(cudaBackendWithCudnn(), "needs the CUDA backend with HAVE_CUDNN");
        INDArray x = input(probe, dtype);
        INDArray nativeOut = run(probe, false, x);
        INDArray[] vendorOut = new INDArray[1];
        boolean ran = HelperEngineTiming.helperRanOn(probe.op, HelperEngineTiming.CUDA,
                () -> vendorOut[0] = run(probe, true, x));
        String what = probe.op + " " + dtype;
        assertTrue(ran, what + ": the cuDNN row did not run, so nothing was measured");
        assertArrayEquals(nativeOut.shape(), vendorOut[0].shape(), what + ": shape");
        assertEquals(nativeOut.dataType(), vendorOut[0].dataType(), what + ": dtype");

        double[] xs = x.castTo(DataType.DOUBLE).dup('c').data().asDouble();
        double[] e = nativeOut.castTo(DataType.DOUBLE).dup('c').data().asDouble();
        double[] a = vendorOut[0].castTo(DataType.DOUBLE).dup('c').data().asDouble();
        long max = 0;
        int at = -1;
        int nonFinite = 0;
        int signedZero = 0;
        for (int i = 0; i < e.length; i++) {
            boolean eFinite = Double.isFinite(e[i]);
            boolean aFinite = Double.isFinite(a[i]);
            if (!eFinite || !aFinite) {
                if (Double.compare(e[i], a[i]) != 0) nonFinite++;
                continue;
            }
            if (e[i] == 0.0 && a[i] == 0.0 && Double.compare(e[i], a[i]) != 0) signedZero++;
            long distance = TranscendentalUlp.ulpDistance(e[i], a[i], dtype);
            if (distance > max) {
                max = distance;
                at = i;
            }
        }
        String where = at < 0 ? "-" : ("x=" + (at < xs.length ? xs[at] : Double.NaN) + " native=" + e[at]
                + " cuDNN=" + a[at]);
        System.out.println("CUDNN_ULP_MEASURED " + probe.name() + " " + probe.leaf + " " + dtype + " max=" + max
                + " at " + where + " nonFinite=" + nonFinite + " signedZero=" + signedZero
                + (probe.elementwise ? " (leaf probe; the declarable figure is the exhaustive one below)"
                        : " (row figure, never a declared leaf)"));
    }

    // ---- the declarable leaf: tanh, at its true maximum ----------------------------------------------

    /** A running maximum plus the outcome mismatches that never belong inside a bound. */
    private static final class Extremum {
        long max;
        double atX = Double.NaN;
        double atNative = Double.NaN;
        double atVendor = Double.NaN;
        long nonFinite;
        long signedZero;
        long visited;

        void add(double[] xs, double[] e, double[] a, DataType dtype) {
            for (int i = 0; i < e.length; i++) {
                visited++;
                boolean eFinite = Double.isFinite(e[i]);
                boolean aFinite = Double.isFinite(a[i]);
                if (!eFinite || !aFinite) {
                    if (Double.compare(e[i], a[i]) != 0 && !(Double.isNaN(e[i]) && Double.isNaN(a[i]))) nonFinite++;
                    continue;
                }
                if (e[i] == 0.0 && a[i] == 0.0 && Double.compare(e[i], a[i]) != 0) signedZero++;
                long distance = TranscendentalUlp.ulpDistance(e[i], a[i], dtype);
                if (distance > max) {
                    max = distance;
                    atX = xs[i];
                    atNative = e[i];
                    atVendor = a[i];
                }
            }
        }

        void print(DataType dtype, String coverage) {
            System.out.println("CUDNN_ULP_DECLARABLE TANH " + dtype + " max=" + max + " at x=" + atX + " native="
                    + atNative + " cuDNN=" + atVendor + " coverage=" + coverage + " visited=" + visited
                    + " nonFinite=" + nonFinite + " signedZero=" + signedZero
                    + (nonFinite + signedZero > 0 ? " (OUTCOME MISMATCH: a defect for a native fix-up, never bounded)"
                            : ""));
        }
    }

    /** Runs tanh helpers-off and helpers-on over {@code x} and folds the pair into {@code into}. */
    private static void tanhChunk(INDArray x, DataType dtype, Extremum into) {
        INDArray nativeOut = run(Probe.TANH, false, x);
        INDArray[] vendorOut = new INDArray[1];
        boolean ran = HelperEngineTiming.helperRanOn("tanh", HelperEngineTiming.CUDA,
                () -> vendorOut[0] = run(Probe.TANH, true, x));
        assertTrue(ran, "tanh " + dtype + ": the cuDNN row did not run, so nothing was measured");
        into.add(x.castTo(DataType.DOUBLE).dup('c').data().asDouble(),
                nativeOut.castTo(DataType.DOUBLE).dup('c').data().asDouble(),
                vendorOut[0].castTo(DataType.DOUBLE).dup('c').data().asDouble(), dtype);
    }

    /** IEEE binary16 bits to float (exact: every half is a float). */
    private static float halfToFloat(int bits) {
        int sign = (bits >>> 15) & 1;
        int exponent = (bits >>> 10) & 0x1f;
        int mantissa = bits & 0x3ff;
        float magnitude;
        if (exponent == 0) magnitude = mantissa * 0x1p-24f;
        else if (exponent == 31) magnitude = mantissa == 0 ? Float.POSITIVE_INFINITY : Float.NaN;
        else magnitude = (1.0f + mantissa * 0x1p-10f) * (float) Math.pow(2, exponent - 15);
        return sign == 1 ? -magnitude : magnitude;
    }

    /** HALF, exhaustive: every one of the 65536 bit patterns. */
    @Test
    void tanhExhaustiveHalf() {
        assumeTrue(cudaBackendWithCudnn(), "needs the CUDA backend with HAVE_CUDNN");
        float[] all = new float[1 << 16];
        for (int bits = 0; bits < all.length; bits++) all[bits] = halfToFloat(bits);
        Extremum extremum = new Extremum();
        tanhChunk(Nd4j.createFromArray(all).castTo(DataType.HALF), DataType.HALF, extremum);
        extremum.print(DataType.HALF, "exhaustive (all 2^16 bit patterns)");
    }

    /** FLOAT, exhaustive: every one of the 2^32 bit patterns, in 2^22-element chunks. */
    @Test
    void tanhExhaustiveFloat() {
        assumeTrue(cudaBackendWithCudnn(), "needs the CUDA backend with HAVE_CUDNN");
        final int chunk = 1 << 22;
        float[] values = new float[chunk];
        Extremum extremum = new Extremum();
        for (long base = 0; base < (1L << 32); base += chunk) {
            for (int i = 0; i < chunk; i++) values[i] = Float.intBitsToFloat((int) (base + i));
            tanhChunk(Nd4j.createFromArray(values), DataType.FLOAT, extremum);
        }
        extremum.print(DataType.FLOAT, "exhaustive (all 2^32 bit patterns)");
    }

    /** DOUBLE: 2^20 dense points over [-20, 20] (tanh saturates to +-1 beyond), plus every edge class. */
    @Test
    void tanhDenseDouble() {
        assumeTrue(cudaBackendWithCudnn(), "needs the CUDA backend with HAVE_CUDNN");
        final int dense = 1 << 20;
        double[] edges = {0.0, -0.0, Double.MIN_VALUE, -Double.MIN_VALUE, Double.MIN_NORMAL, -Double.MIN_NORMAL,
                1e-300, -1e-300, 1e-8, -1e-8, 0.5, -0.5, 1.0, -1.0, 19.0, -19.0, 20.0, -20.0, 1e300, -1e300,
                Double.MAX_VALUE, -Double.MAX_VALUE, Double.POSITIVE_INFINITY, Double.NEGATIVE_INFINITY, Double.NaN};
        double[] values = new double[dense + edges.length];
        for (int i = 0; i < dense; i++) values[i] = -20.0 + 40.0 * i / (dense - 1);
        System.arraycopy(edges, 0, values, dense, edges.length);
        Extremum extremum = new Extremum();
        tanhChunk(Nd4j.createFromArray(values), DataType.DOUBLE, extremum);
        extremum.print(DataType.DOUBLE, "sampled (2^20 uniform points over [-20, 20] plus " + edges.length
                + " edges: zeros, subnormal and normal minima, 1e-300, 1e-8, 0.5, 1, 19, 20, 1e300, max, infinities, NaN)");
    }
}
