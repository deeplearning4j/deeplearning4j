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

package org.eclipse.deeplearning4j.nd4j.linalg.rng;

import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.rng.Random;

import java.util.List;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Java mirror of libnd4j's {@code CounterSampling} (ops/random_ops.h), the single definition behind legacy random
 * ops 15 ({@link org.nd4j.linalg.api.ops.random.impl.PoissonDistribution}) and 16
 * ({@link org.nd4j.linalg.api.ops.random.impl.GammaDistribution}) on CPU and CUDA and the scheme the Vulkan lowering
 * reproduces. Every operation is rounded to the backend's compute type (binary32 for FLOAT, binary64 for DOUBLE) in
 * the order the C++ evaluates it, so a backend that follows the scheme yields the same integers (Poisson) and the same
 * values to within a few ulp (Gamma) for every element.
 *
 * <p>An accept/reject decision or a floor whose operands lie within a few hundred ulp of each other can legitimately
 * go the other way under a backend's own last-ulp differences (a libm that rounds differently, a contracted
 * multiply-add). The mirror marks those elements fragile; parity checks skip them and assert they stay rare.
 */
public final class CounterSamplingMirror {

    public static final int POISSON_KNUTH_DRAWS = 64;
    public static final int POISSON_PTRS_ATTEMPTS = 32;
    public static final int GAMMA_ATTEMPTS = 16;

    /** relativeT&lt;float&gt;(c) + 2^-24 is the open uniform every draw uses. */
    private static final double OPEN_OFFSET = 5.9604644775390625e-08;

    private static final double[] LOG_FACTORIAL = {0.0, 0.0, 0.69314718055994530942, 1.79175946922805500081,
            3.17805383034794561964, 4.78749174278204599425, 6.57925121201010099506, 8.52516136106541430017,
            10.6046029027452502284, 12.8018274800814696112};

    /** numpy random_loggam coefficients, highest power of 1/x0^2 first (the Horner order of poissonLogBound). */
    private static final double[] STIRLING = {-1.39243221690590e+00, 1.796443723688307e-01,
            -2.955065359477124e-02, 6.410256410256410e-03, -1.917526917526918e-03, 8.417508417508418e-04,
            -5.952380952380952e-04, 7.936507936507937e-04, -2.777777777777778e-03, 8.333333333333333e-02};

    private final long root;
    private final long node;
    private final boolean single;
    private final double decisionTolerance;
    private final double unitRoundoff;

    public CounterSamplingMirror(long root, long node, boolean single) {
        this.root = root;
        this.node = node;
        this.single = single;
        // Relative to the magnitude of the terms that meet in a decision: ~34-67 binary32 ulp (a backend's libm and
        // division differ by 1-3 ulp per operation), ~45000 binary64 ulp. Small enough that even PTRS at
        // lambda = 1000, whose floor argument is ~1000, flags under 1% of its elements.
        this.decisionTolerance = single ? 4e-6 : 1e-11;
        this.unitRoundoff = single ? 0x1p-24 : 0x1p-53;
    }

    /** Mirror of the generator {@code random} holds now (read before the op runs). */
    public static CounterSamplingMirror of(Random random, DataType type) {
        // Philox4x32-10 keys/counters on the full 64 bits of each state word (PhiloxReference.block);
        // unlike the retired xoroshiro32 hash, truncating to the low 32 bits would drop key/counter
        // bits the block cipher actually mixes in.
        return new CounterSamplingMirror(random.rootState(), random.nodeState(), type != DataType.DOUBLE);
    }

    /** One expected element: its value, whether a decision was too close to call, and the value tolerance. */
    public static final class Sample {
        public final double value;
        public final boolean fragile;
        public final double tolerance;

        Sample(double value, boolean fragile, double tolerance) {
            this.value = value;
            this.fragile = fragile;
            this.tolerance = tolerance;
        }
    }

    /**
     * RandomGenerator::relativeT&lt;float&gt;(counter) (libnd4j graph/RandomGenerator.h): Philox4x32-10
     * over the counter (counter, nodeState) keyed by rootState, via {@link PhiloxReference}.
     */
    public static float uniform(long root, long node, long counter) {
        return PhiloxReference.uniformFloat(root, node, counter);
    }

    // ── compute-type arithmetic ─────────────────────────────────────────────
    // +, -, *, / and sqrt evaluated in binary64 and rounded once to binary32 are exactly the binary32 operations.

    private double r(double v) {
        return single ? (double) (float) v : v;
    }

    /** static_cast&lt;C&gt;(double literal). */
    private double c(double v) {
        return r(v);
    }

    private double log(double v) {
        return r(StrictMath.log(v));
    }

    private double exp(double v) {
        return r(StrictMath.exp(v));
    }

    private double cos(double v) {
        return r(StrictMath.cos(v));
    }

    private double sqrt(double v) {
        return r(Math.sqrt(v));
    }

    /** The open uniform for {@code counter}; exact in binary32 and binary64. */
    private double u(long counter) {
        return r((double) uniform(root, node, counter) + OPEN_OFFSET);
    }

    private static final class Decisions {
        private final double tolerance;
        boolean fragile;

        Decisions(double tolerance) {
            this.tolerance = tolerance;
        }

        /** a vs b, where the operands carry rounding noise proportional to {@code scale}. */
        void compare(double a, double b, double scale) {
            if (Math.abs(a - b) <= tolerance * scale) {
                fragile = true;
            }
        }

        /** floor(arg), where arg carries rounding noise proportional to {@code scale}. */
        void floor(double arg, double scale) {
            double fraction = arg - Math.floor(arg);
            if (Math.min(fraction, 1.0 - fraction) <= tolerance * scale) {
                fragile = true;
            }
        }
    }

    // ── Poisson (op 15) ─────────────────────────────────────────────────────

    /** CounterSampling::poissonSample for element {@code e} of {@code n}. */
    public Sample poisson(long e, long n, double lambdaArgument) {
        double lambda = r(lambdaArgument);
        Decisions decisions = new Decisions(decisionTolerance);
        if (!(lambda > 0.0)) {
            return new Sample(0.0, false, 0.0);
        }
        if (lambda < 10.0) {
            double limit = exp(-lambda);
            double product = 1.0;
            double count = 0.0;
            for (int j = 0; j < POISSON_KNUTH_DRAWS; j++) {
                product = r(product * u((long) j * n + e));
                decisions.compare(product, limit, limit);
                if (!(product > limit)) {
                    break;
                }
                count += 1.0;
            }
            return new Sample(count, decisions.fragile, 0.0);
        }

        double slam = sqrt(lambda);
        double logLambda = log(lambda);
        double b = r(c(0.931) + r(c(2.53) * slam));
        double a = r(c(-0.059) + r(c(0.02483) * b));
        double twoA = r(2.0 * a);
        double logInvAlpha = log(r(c(1.1239) + r(c(1.1328) / r(b - c(3.4)))));
        double vr = r(c(0.9277) - r(c(3.6224) / r(b - 2.0)));
        for (int k = 0; k < POISSON_PTRS_ATTEMPTS; k++) {
            long base = 2L * k * n + e;
            double U = r(u(base) - 0.5);
            double V = u(base + n);
            double us = r(0.5 - Math.abs(U));
            double slope = r(twoA / us);
            double arg = r(r(r(r(slope + b) * U) + lambda) + c(0.43));
            decisions.floor(arg, Math.abs(slope * U) + Math.abs(b * U) + lambda + 1.0);
            double kk = Math.floor(arg);
            if (us >= c(0.07)) {
                decisions.compare(V, vr, 1.0);
                if (V <= vr) {
                    return new Sample(kk, decisions.fragile, 0.0);
                }
            }
            if (kk < 0.0 || (us < c(0.013) && V > us)) {
                continue;
            }
            double logV = log(V);
            double logHat = log(r(r(a / r(us * us)) + b));
            double lhs = r(r(logV + logInvAlpha) - logHat);
            double[] bound = poissonLogBound(kk, lambda, logLambda);
            decisions.compare(lhs, bound[0], Math.abs(logV) + Math.abs(logInvAlpha) + Math.abs(logHat) + bound[1]);
            if (lhs <= bound[0]) {
                return new Sample(kk, decisions.fragile, 0.0);
            }
        }
        return new Sample(Math.floor(lambda), decisions.fragile, 0.0);
    }

    /** {bound, magnitude of its terms}: CounterSampling::poissonLogBound. */
    private double[] poissonLogBound(double k, double lambda, double logLambda) {
        if (k < 10.0) {
            double logFactorial = c(LOG_FACTORIAL[(int) k]);
            double term = r(k * logLambda);
            double value = r(r(-lambda + term) - logFactorial);
            return new double[]{value, lambda + Math.abs(term) + logFactorial};
        }
        double x0 = r(k + 1.0);
        double x2 = r(1.0 / r(x0 * x0));
        double series = c(STIRLING[0]);
        for (int i = 1; i < STIRLING.length; i++) {
            series = r(r(series * x2) + c(STIRLING[i]));
        }
        double d = r(r(lambda - x0) / x0);
        double w = r(1.0 + d);
        double log1p = w == 1.0 ? d : r(log(w) * r(d / r(w - 1.0)));
        double leading = r(k * log1p);
        double shift = r(x0 - lambda);
        double halfLog = r(c(0.5) * log(x0));
        double tail = r(series / x0);
        double value = r(r(r(r(leading + shift) - halfLog) - c(0.91893853320467274178)) - tail);
        return new double[]{value, Math.abs(leading) + Math.abs(shift) + halfLog + 1.0 + Math.abs(tail)};
    }

    // ── Gamma (op 16) ───────────────────────────────────────────────────────

    /** CounterSampling::gammaSample for element {@code e} of {@code n}: Gamma(alpha, rate beta). */
    public Sample gamma(long e, long n, double alphaArgument, double betaArgument) {
        double alpha = r(alphaArgument);
        double beta = r(betaArgument);
        if (!(beta > 0.0)) {
            return new Sample(Double.NaN, false, 0.0);
        }
        if (!(alpha > 0.0)) {
            return new Sample(0.0, false, 0.0);
        }
        Decisions decisions = new Decisions(decisionTolerance);
        boolean boost = alpha < 1.0;
        double shape = boost ? r(alpha + 1.0) : alpha;
        double d = r(shape - r(1.0 / 3.0));
        double cScale = r(1.0 / sqrt(r(9.0 * d)));
        double twoPi = c(6.283185307179586);
        double value = d;
        // Relative condition of the accepted value on the noise in normal (v = (1 + c normal)^3).
        double condition = 0.0;
        for (int k = 0; k < GAMMA_ATTEMPTS; k++) {
            long base = 3L * k * n + e;
            double r0 = u(base);
            double r1 = u(base + n);
            double uniform = u(base + 2 * n);
            double radius = sqrt(r(-2.0 * log(r0)));
            double normal = r(radius * cos(r(twoPi * r1)));
            double offset = r(cScale * normal);
            double rootValue = r(1.0 + offset);
            decisions.compare(rootValue, 0.0, 1.0 + Math.abs(offset));
            if (!(rootValue > 0.0)) {
                continue;
            }
            double v = r(r(rootValue * rootValue) * rootValue);
            double n2 = r(normal * normal);
            double squeeze = r(c(0.0331) * r(n2 * n2));
            double squeezeBound = r(1.0 - squeeze);
            decisions.compare(uniform, squeezeBound, 1.0 + squeeze);
            boolean accept = uniform < squeezeBound;
            if (!accept) {
                double logU = log(uniform);
                double logV = log(v);
                double oneMinusV = r(1.0 - v);
                double rhs = r(r(c(0.5) * n2) + r(d * r(oneMinusV + logV)));
                decisions.compare(logU, rhs,
                        Math.abs(logU) + 0.5 * n2 + d * (Math.abs(oneMinusV) + Math.abs(logV) + 1.0));
                accept = logU < rhs;
            }
            if (accept) {
                value = r(d * v);
                condition = 3.0 * cScale * (radius + 1.0) / rootValue;
                break;
            }
        }
        double relative = 32.0 * unitRoundoff * (4.0 + condition);
        if (boost) {
            double ub = u(3L * GAMMA_ATTEMPTS * n + e);
            double exponent = r(log(ub) / alpha);
            value = r(value * exp(exponent));
            relative += 32.0 * unitRoundoff * (1.0 + Math.abs(exponent));
        }
        value = r(value / beta);
        double floor = single ? Float.MIN_NORMAL : Double.MIN_NORMAL;
        return new Sample(value, decisions.fragile, relative * Math.abs(value) + floor);
    }

    // ── comparison helpers ──────────────────────────────────────────────────

    /**
     * Adds a line to {@code failures} for every non-fragile element of {@code got} outside its tolerance (NaN must stay
     * NaN) and returns the number of fragile elements skipped.
     */
    public static int collectMismatches(List<String> failures, String label, double[] got, Sample[] expected) {
        assertEquals(expected.length, got.length, label + " length");
        int fragile = 0;
        for (int e = 0; e < got.length; e++) {
            Sample s = expected[e];
            boolean ok;
            if (Double.isNaN(s.value)) {
                ok = Double.isNaN(got[e]);
            } else if (s.fragile) {
                fragile++;
                continue;
            } else {
                ok = Math.abs(got[e] - s.value) <= s.tolerance;
            }
            if (!ok && failures.size() < 60) {
                failures.add(String.format("%s e=%d got %s expected %s (tolerance %s)", label, e,
                        Double.toString(got[e]), Double.toString(s.value), Double.toString(s.tolerance)));
            }
        }
        return fragile;
    }

    /**
     * Sample mean and variance against the distribution's, each within five standard errors: sqrt(var / n) for the
     * mean and sqrt((mu4 - var^2) / n) for the variance, mu4 being the fourth central moment.
     */
    public static void assertMoments(String label, double[] values, double mean, double variance,
                                     double fourthCentral) {
        int n = values.length;
        double sum = 0.0;
        for (double v : values) {
            assertTrue(Double.isFinite(v), label + " produced a non-finite value " + v);
            sum += v;
        }
        double sampleMean = sum / n;
        double squares = 0.0;
        for (double v : values) {
            squares += (v - sampleMean) * (v - sampleMean);
        }
        double sampleVariance = squares / (n - 1);
        assertEquals(mean, sampleMean, 5.0 * Math.sqrt(variance / n), label + " mean");
        assertEquals(variance, sampleVariance, 5.0 * Math.sqrt((fourthCentral - variance * variance) / n),
                label + " variance");
    }
}
