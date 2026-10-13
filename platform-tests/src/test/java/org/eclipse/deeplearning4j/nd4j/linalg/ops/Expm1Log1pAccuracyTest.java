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

import org.junit.jupiter.api.Test;
import org.nd4j.linalg.BaseNd4jTestWithBackends;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.Op;
import org.nd4j.linalg.api.ops.CustomOp;
import org.nd4j.linalg.api.ops.impl.transforms.strict.ELU;
import org.nd4j.linalg.api.ops.impl.transforms.strict.Expm1;
import org.nd4j.linalg.api.ops.impl.transforms.strict.LogSigmoid;
import org.nd4j.linalg.api.ops.impl.transforms.strict.Mish;
import org.nd4j.linalg.api.ops.impl.transforms.strict.SELU;
import org.nd4j.linalg.api.ops.impl.transforms.strict.SoftPlus;
import org.nd4j.linalg.api.ops.impl.transforms.strict.Log1p;
import org.nd4j.linalg.factory.Nd4j;

import java.util.ArrayList;
import java.util.List;
import java.util.function.BiFunction;
import java.util.function.DoubleUnaryOperator;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.fail;

/**
 * Expm1 and Log1p are true expm1/log1p on every backend (sd_expm1/sd_log1p on CPU and CUDA, the fdlibm ports on
 * Vulkan), not sd_exp(x) - 1 and sd_log(1 + x): those cancelled to 0 for |x| below half an ulp of 1 and lost every
 * digit below ulp(1) for small x. Runs on whichever backend the test JVM has, in FLOAT, DOUBLE and HALF, against
 * StrictMath with the native edge policy:
 * <ul>
 *   <li>expm1: the input is clamped to [-88, 88] like sd_exp, so +-inf give expm1(+-88) and x &lt;= -88 is -1; NaN
 *   stays NaN; HALF evaluates in float and caps the result at 65504 like sd_exp&lt;float16&gt;.</li>
 *   <li>log1p: x == -1 returns sd_log(0), i.e. log(SD_EPSILON) with SD_EPSILON = 1e-5 in the storage type (half-
 *   rounded for HALF); x &lt; -1 and -inf are NaN, +inf is +inf, NaN stays NaN.</li>
 * </ul>
 * +-0 must keep its sign through both ops. FLOAT and DOUBLE are held to 2 ulp of the reference rounded to the storage
 * type; HALF (float evaluation, one rounding) to 1 half ulp.
 */
public class Expm1Log1pAccuracyTest extends BaseNd4jTestWithBackends {

    private static final double HALF_MAX = 65504.0;

    @Override
    public char ordering() {
        return 'c';
    }

    @Test
    public void testExpm1Float() {
        checkOp("expm1", DataType.FLOAT, expm1Inputs(-149, 127), Expm1::new, Expm1Log1pAccuracyTest::sdExpm1, 2);
    }

    @Test
    public void testExpm1Double() {
        checkOp("expm1", DataType.DOUBLE, expm1Inputs(-1074, 1023), Expm1::new, Expm1Log1pAccuracyTest::sdExpm1, 2);
    }

    @Test
    public void testExpm1Half() {
        checkOp("expm1", DataType.HALF, expm1Inputs(-24, 15), Expm1::new,
                x -> Math.min(sdExpm1(x), HALF_MAX), 1);
    }

    @Test
    public void testLog1pFloat() {
        double pole = StrictMath.log((float) 1e-5);
        checkOp("log1p", DataType.FLOAT, log1pInputs(-149, 127), Log1p::new, x -> sdLog1p(x, pole), 2);
    }

    @Test
    public void testLog1pDouble() {
        double pole = StrictMath.log(1e-5);
        checkOp("log1p", DataType.DOUBLE, log1pInputs(-1074, 1023), Log1p::new, x -> sdLog1p(x, pole), 2);
    }

    @Test
    public void testLog1pHalf() {
        // p_log<float16>(0) = logf(float(half(1e-5))); 1e-5 is a binary16 subnormal (multiple of 2^-24).
        double halfEpsilon = Math.rint(1e-5 * 0x1p24) * 0x1p-24;
        double pole = StrictMath.log((float) halfEpsilon);
        checkOp("log1p", DataType.HALF, log1pInputs(-24, 15), Log1p::new, x -> sdLog1p(x, pole), 1);
    }

    /** Cancellation regression: compare the true functions, not x with a loose relative tolerance. */
    @Test
    public void testTinyArgumentsAreNotCancelled() {
        double[] tiny = {0.0, -0.0, 1e-30, -1e-30, 1e-20, -1e-20, 1e-10, -1e-10,
                1e-8, -1e-8, 1e-7, -1e-7, 0x1p-24, -0x1p-24};
        for (DataType dtype : new DataType[]{DataType.FLOAT, DataType.DOUBLE}) {
            checkOp("expm1 tiny", dtype, tiny, Expm1::new, Expm1Log1pAccuracyTest::sdExpm1, 2);
            double pole = StrictMath.log(dtype == DataType.FLOAT ? (double) (float) 1e-5 : 1e-5);
            checkOp("log1p tiny", dtype, tiny, Log1p::new, x -> sdLog1p(x, pole), 2);
        }
    }

    @Test
    public void testActivationConsumersNearZero() {
        double[] tiny = {0.0, -0.0, 1e-30, -1e-30, 1e-20, -1e-20, 1e-10, -1e-10,
                1e-8, -1e-8, 1e-7, -1e-7, 0x1p-24, -0x1p-24};
        for (DataType dtype : new DataType[]{DataType.FLOAT, DataType.DOUBLE}) {
            checkOp("elu tiny", dtype, tiny, ELU::new, x -> x >= 0 ? x : sdExpm1(x), 2);
            double alpha = rounded(dtype, 1.6732632423543772848170429916717);
            double lambda = rounded(dtype, 1.0507009873554804934193349852946);
            checkOp("selu tiny", dtype, tiny, SELU::new,
                    x -> x > 0 ? rounded(dtype, lambda * x)
                            : rounded(dtype, lambda * rounded(dtype, alpha * rounded(dtype, sdExpm1(x)))), 2);
            checkOp("softplus tiny", dtype, tiny, SoftPlus::new, x -> sdSoftplus(x, dtype), 2);
            checkOp("logsigmoid tiny", dtype, tiny, LogSigmoid::new, x -> sdLogSigmoid(x, dtype), 2);
            checkOp("mish tiny", dtype, tiny, Mish::new, x -> {
                double s = sdSoftplus(x, dtype);
                // Native sd_tanh uses pow((T)M_E, -2*s), not mathematical tanh(s).
                double p = rounded(dtype, StrictMath.pow(rounded(dtype, Math.E), rounded(dtype, -2 * s)));
                double t = rounded(dtype, rounded(dtype, 1 - p) / rounded(dtype, 1 + p));
                return rounded(dtype, x * t);
            }, 2);
            // Values near zero in the output: the old rounded 1+exp form lost these tails.
            checkOp("softplus tail", dtype, new double[]{-20, -40}, SoftPlus::new, x -> sdSoftplus(x, dtype), 2);
            checkOp("logsigmoid tail", dtype, new double[]{20, 40}, LogSigmoid::new, x -> sdLogSigmoid(x, dtype), 2);
        }
    }

    private static double rounded(DataType dtype, double value) {
        return dtype == DataType.FLOAT ? (double) (float) value : value;
    }

    private static double sdSoftplus(double x, DataType dtype) {
        double tail = rounded(dtype, StrictMath.exp(Math.max(-88.0, Math.min(88.0, -Math.abs(x)))));
        return rounded(dtype, (x > 0 ? x : 0) + rounded(dtype, StrictMath.log1p(tail)));
    }

    private static double sdLogSigmoid(double x, DataType dtype) {
        double e = rounded(dtype, StrictMath.exp(Math.max(-88.0, Math.min(88.0, -x))));
        return -rounded(dtype, StrictMath.log1p(e));
    }

    // ── references ──────────────────────────────────────────────────────────

    /** sd_expm1: expm1 of the input clamped to [-88, 88]; NaN stays NaN. */
    private static double sdExpm1(double x) {
        if (Double.isNaN(x)) {
            return Double.NaN;
        }
        return StrictMath.expm1(Math.max(-88.0, Math.min(88.0, x)));
    }

    /** sd_log1p: log1p, with sd_log(0) = log(SD_EPSILON in the storage type) at x == -1. */
    private static double sdLog1p(double x, double pole) {
        return x == -1.0 ? pole : StrictMath.log1p(x);
    }

    // ── inputs ──────────────────────────────────────────────────────────────

    /**
     * Tiny arguments of both signs at every exponent from minExponent to -1, the decades 1e-30 .. 1e-3, a sweep past
     * both clamp edges, the k*ln2 reduction points from both sides, the clamp edges themselves, and the specials.
     * Values outside the storage type's range round to +-inf or +-0 when stored; the reference uses the stored value.
     */
    private static double[] expm1Inputs(int minExponent, int maxExponent) {
        List<Double> values = new ArrayList<>();
        for (double mantissa : new double[]{1.0, 1.37, 1.9990234375}) {
            for (int exponent = minExponent; exponent <= -1; exponent++) {
                double v = Math.scalb(mantissa, exponent);
                values.add(v);
                values.add(-v);
            }
        }
        for (double v : new double[]{1e-30, 1e-20, 1e-10, 1e-8, 3e-8, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3}) {
            values.add(v);
            values.add(-v);
        }
        for (int i = -1100; i <= 1100; i++) {
            values.add(i * 0.0917);
        }
        for (int k = -127; k <= 127; k++) {
            double point = k * Math.log(2.0);
            values.add(point);
            values.add(Math.nextUp(point));
            values.add(Math.nextDown(point));
        }
        for (double v : new double[]{0.5 * Math.log(2.0), 1.5 * Math.log(2.0), 27 * Math.log(2.0), 11.09, 11.1, 88.0,
                Math.nextUp(88.0), Math.nextDown(88.0), 100.0, Math.scalb(1.0, maxExponent)}) {
            values.add(v);
            values.add(-v);
        }
        for (double v : new double[]{0.0, -0.0, Double.POSITIVE_INFINITY, Double.NEGATIVE_INFINITY, Double.NaN}) {
            values.add(v);
        }
        return toArray(values);
    }

    /**
     * Tiny arguments of both signs at every exponent, -(1 - 2^-k) walking onto -1, -1 and values below it, the edges
     * of the direct interval (sqrt(2) - 1 and 1 - sqrt(2)/2), a sweep of (-1, 27], every exponent up to the type's
     * maximum, and the specials.
     */
    private static double[] log1pInputs(int minExponent, int maxExponent) {
        List<Double> values = new ArrayList<>();
        for (double mantissa : new double[]{1.0, 1.37, 1.9990234375}) {
            for (int exponent = minExponent; exponent <= maxExponent; exponent++) {
                double v = Math.scalb(mantissa, exponent);
                values.add(v);
                if (v < 1.0) {
                    values.add(-v);
                }
            }
        }
        for (double v : new double[]{1e-30, 1e-20, 1e-10, 1e-8, 3e-8, 6e-8, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3}) {
            values.add(v);
            values.add(-v);
        }
        for (int k = 1; k <= 53; k++) {
            values.add(-(1.0 - Math.scalb(1.0, -k)));
        }
        for (int i = -72; i <= 2000; i++) {
            values.add(i * 0.0137);
        }
        for (double v : new double[]{Math.sqrt(2.0) - 1.0, 1.0 - Math.sqrt(2.0) / 2.0}) {
            for (double w : new double[]{v, Math.nextUp(v), Math.nextDown(v)}) {
                values.add(w);
                values.add(-w);
            }
        }
        for (double v : new double[]{-1.0, -1.0009765625, -1.5, -2.0, -1e4, Double.NEGATIVE_INFINITY,
                Double.POSITIVE_INFINITY, 0.0, -0.0, Double.NaN}) {
            values.add(v);
        }
        return toArray(values);
    }

    private static double[] toArray(List<Double> values) {
        double[] out = new double[values.size()];
        for (int i = 0; i < out.length; i++) {
            out[i] = values.get(i);
        }
        return out;
    }

    // ── execution and comparison ────────────────────────────────────────────

    /**
     * Stores the inputs in dtype, runs the op, and compares each element with the reference evaluated on the stored
     * input and rounded once to dtype (by the backend's own DOUBLE -> dtype cast). NaN must stay NaN; zeros (with
     * their sign) and infinities must match exactly; everything else within maxUlps ulps of dtype.
     */
    private static void checkOp(String op, DataType dtype, double[] requested,
                                BiFunction<INDArray, INDArray, ?> factory,
                                DoubleUnaryOperator reference, double maxUlps) {
        INDArray x = Nd4j.createFromArray(requested).castTo(dtype);
        assertEquals(dtype, x.dataType());
        double[] inputs = x.castTo(DataType.DOUBLE).toDoubleVector();
        INDArray z = Nd4j.create(dtype, inputs.length);
        Object operation = factory.apply(x, z);
        if (operation instanceof Op) {
            Nd4j.exec((Op) operation);
        } else if (operation instanceof CustomOp) {
            Nd4j.exec((CustomOp) operation);
        } else {
            throw new IllegalArgumentException("Expected a native math op: " + operation);
        }
        double[] actual = z.castTo(DataType.DOUBLE).toDoubleVector();

        double[] references = new double[inputs.length];
        for (int i = 0; i < inputs.length; i++) {
            references[i] = reference.applyAsDouble(inputs[i]);
        }
        double[] expected = Nd4j.createFromArray(references).castTo(dtype).castTo(DataType.DOUBLE).toDoubleVector();

        List<String> failures = new ArrayList<>();
        for (int i = 0; i < inputs.length; i++) {
            double want = expected[i];
            double got = actual[i];
            boolean ok;
            if (Double.isNaN(want)) {
                ok = Double.isNaN(got);
            } else if (want == 0.0 || Double.isInfinite(want)) {
                ok = Double.compare(want, got) == 0;
            } else {
                ok = Math.abs(got - want) <= maxUlps * ulp(dtype, want);
            }
            if (!ok) {
                failures.add(String.format("%s %s(%s) = %s, expected %s (%.1f ulp, limit %.0f)", dtype, op,
                        Double.toString(inputs[i]), Double.toString(got), Double.toString(want),
                        Math.abs(got - want) / ulp(dtype, want), maxUlps));
            }
        }
        if (!failures.isEmpty()) {
            int shown = Math.min(failures.size(), 60);
            fail(failures.size() + " of " + inputs.length + " element(s) out of tolerance on "
                    + Nd4j.getBackend().getClass().getSimpleName() + ":\n"
                    + String.join("\n", failures.subList(0, shown))
                    + (shown < failures.size() ? "\n..." : ""));
        }
    }

    /** One ulp of v in dtype (v finite and non-zero). */
    private static double ulp(DataType dtype, double v) {
        switch (dtype) {
            case DOUBLE:
                return Math.ulp(v);
            case FLOAT:
                return Math.ulp((float) v);
            case HALF:
                return Math.scalb(1.0, Math.max(Math.getExponent(v), -14) - 10);
            default:
                throw new IllegalArgumentException("Unsupported dtype " + dtype);
        }
    }
}
