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

import lombok.extern.slf4j.Slf4j;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.parallel.Execution;
import org.junit.jupiter.api.parallel.ExecutionMode;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.common.tests.tags.NativeTag;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.BaseNd4jTestWithBackends;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.random.impl.TruncatedNormalDistribution;
import org.nd4j.linalg.api.rng.Random;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assertions.fail;

/**
 * Legacy random op 11 (TruncatedNormalDistribution) against a Java mirror of
 * {@code TruncatedNormalDistribution::sample} (libnd4j special_random_ops.h): the first draw is the element's
 * GaussianDistribution value, and every rejection outside mean +- 2|sigma| takes a FRESH normal from the counters
 * {@code 2k*stride + e} and {@code (2k+1)*stride + e} (stride = 2 * middle, k = 1..32).
 *
 * The CPU, CUDA and Vulkan backends each run this class against the same mirror and the same generator states, so
 * all three are held to one stream. The former CPU fix-up re-evaluated the rejected draw itself for every element in
 * the first half and collapsed about 2.3% of all samples onto mean + min_positive. The former Vulkan lowering clamped
 * to +-2 sigma and piled about 4.6% of the mass onto the two bounds. The repeat, point-mass and bound-mass checks
 * fail on both.
 */
@Slf4j
@NativeTag
@Tag(TagNames.RNG)
@Execution(ExecutionMode.SAME_THREAD)
public class TruncatedNormalRedrawTest extends BaseNd4jTestWithBackends {

    private static final int MAX_REDRAWS = 32;
    private static final long ROOT_STATE = 0x5DEECE66DL;
    private static final long NODE_STATE = 0x2545F4914F6CDD1DL;

    @Override
    public char ordering() {
        return 'c';
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void doubleStreamMatchesCounterBasedReference(Nd4jBackend backend) {
        assertStreamParity(DataType.DOUBLE, 100_003, 0.75, 1.5);
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void floatStreamMatchesCounterBasedReference(Nd4jBackend backend) {
        assertStreamParity(DataType.FLOAT, 65_537, -1.0, 2.0);
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void noRepeatsNoPointMassAndTruncatedMoments(Nd4jBackend backend) {
        int n = 1 << 18;
        double mean = -1.0;
        double sigma = 2.0;
        double[] values = sample(DataType.DOUBLE, n, mean, sigma).values;
        double lower = mean - 2 * sigma;
        double upper = mean + 2 * sigma;

        double sum = 0.0;
        int nearLower = 0;
        int nearUpper = 0;
        int atMean = 0;
        double window = 1e-3 * sigma;
        for (int i = 0; i < n; i++) {
            double v = values[i];
            assertTrue(v >= lower && v <= upper,
                    "value " + i + " = " + v + " lies outside [" + lower + ", " + upper + "]");
            sum += v;
            if (v - lower < window) nearLower++;
            if (upper - v < window) nearUpper++;
            if (v == mean) atMean++;
        }

        // A continuous sample of 2^18 doubles built from two independent 23-bit uniforms has no repeats; the
        // retry-the-same-value defect produced thousands of copies of mean + min_positive.
        double[] sorted = values.clone();
        Arrays.sort(sorted);
        int repeats = 0;
        for (int i = 1; i < n; i++) {
            if (sorted[i] == sorted[i - 1]) repeats++;
        }
        assertEquals(0, repeats, "repeated truncated-normal values");
        assertTrue(atMean <= 1, atMean + " samples sit exactly on the mean (point mass)");

        // Density at +-2 sigma of the truncated normal is phi(2) / (2 Phi(2) - 1) / sigma = 0.0566 / sigma, so a
        // 1e-3 sigma window holds ~5.7e-5 of the mass (~15 samples); clamping put ~2.3% on each bound.
        double windowMass = 0.0566 * 1e-3;
        assertTrue(nearLower < 5 * windowMass * n + 10, nearLower + " samples within 1e-3 sigma of the lower bound");
        assertTrue(nearUpper < 5 * windowMass * n + 10, nearUpper + " samples within 1e-3 sigma of the upper bound");

        // Moments of N(mean, sigma) truncated at +-2 sigma: mean unchanged, sd = 0.87963 sigma.
        double sampleMean = sum / n;
        double squares = 0.0;
        for (double v : values) {
            squares += (v - sampleMean) * (v - sampleMean);
        }
        double sampleStd = Math.sqrt(squares / (n - 1));
        double expectedStd = 0.8796256685 * sigma;
        assertEquals(mean, sampleMean, 5.0 * expectedStd / Math.sqrt(n), "truncated-normal mean");
        assertEquals(expectedStd, sampleStd, 0.01 * expectedStd, "truncated-normal standard deviation");
    }

    // ── device run ──────────────────────────────────────────────────────────

    private static final class Draw {
        final double[] values;
        final int root;
        final int node;

        Draw(double[] values, int root, int node) {
            this.values = values;
            this.root = root;
            this.node = node;
        }
    }

    private static Draw sample(DataType type, int n, double mean, double sigma) {
        Random random = Nd4j.getRandomFactory().getNewRandomInstance(119);
        random.setStates(ROOT_STATE, NODE_STATE);
        // The generator mixes the low 32 bits of each state word; read back what the native generator holds.
        int root = (int) random.rootState();
        int node = (int) random.nodeState();
        INDArray z = Nd4j.create(type, n);
        Nd4j.getExecutioner().exec(new TruncatedNormalDistribution(z, mean, sigma), random);
        Nd4j.getExecutioner().commit();
        assertEquals(type, z.dataType());
        return new Draw(z.toDoubleVector(), root, node);
    }

    private static void assertStreamParity(DataType type, int n, double mean, double sigma) {
        boolean single = type == DataType.FLOAT;
        Draw draw = sample(type, n, mean, sigma);
        Mirror mirror = new Mirror(draw.root, draw.node, single);
        long middle = n / 2 + (n % 2);
        // Absolute agreement at the scale of the largest intermediate (|mean| + 4|sigma|). Every backend computes
        // binary32 sin/cos/log to within ~1-2 ulp (CPU/CUDA libm, Vulkan's fdlibm/musl ports - not GLSL's 2^-11
        // absolute sin/cos), and the Box-Muller chain adds a handful of roundings (sqrt, products, a possibly fused
        // multiply-add), so float is held to 8 ulp of that scale and double to 1e-12 relative.
        double scale = Math.abs(mean) + 4 * Math.abs(sigma);
        double tolerance = single ? 8.0 * Math.ulp((float) scale) : 1e-12 * scale;
        int redrawn = 0;
        int ambiguous = 0;
        List<String> failures = new ArrayList<>();
        for (int e = 0; e < n; e++) {
            Mirror.Result expected = mirror.sample(e, middle, mean, sigma);
            if (expected.redraws > 0) redrawn++;
            if (expected.margin < tolerance) {
                // An accept/reject decision this close to the bound may legitimately go either way under the
                // backend's own rounding; the element is still bounded, which the other test checks.
                ambiguous++;
                continue;
            }
            double got = draw.values[e];
            if (!(Math.abs(got - expected.value) <= tolerance) && failures.size() < 40) {
                failures.add(String.format("e=%d got %s expected %s (redraws %d)", e, Double.toString(got),
                        Double.toString(expected.value), expected.redraws));
            }
        }
        if (!failures.isEmpty()) {
            fail(type + " truncated-normal stream diverges from the counter-based reference:\n"
                    + String.join("\n", failures));
        }
        // ~4.55% of first draws fall outside +-2 sigma, so the redraw schedule is exercised thousands of times.
        assertTrue(redrawn > n / 40, "only " + redrawn + " of " + n + " elements needed a redraw");
        assertTrue(ambiguous < n / 100, ambiguous + " of " + n + " elements had a decision within tolerance");
    }

    // ── Java mirror of RandomGenerator + TruncatedNormalDistribution::sample ─

    private static final class Mirror {
        static final class Result {
            final double value;
            final int redraws;
            final double margin;

            Result(double value, int redraws, double margin) {
                this.value = value;
                this.redraws = redraws;
                this.margin = margin;
            }
        }

        private final int root;
        private final int node;
        private final boolean single;

        Mirror(int root, int node, boolean single) {
            this.root = root;
            this.node = node;
            this.single = single;
        }

        /** RandomGenerator::relativeT&lt;float&gt;(counter); relativeT&lt;double&gt; is (double) of it. */
        static float uniform(int root, int node, int counter) {
            int position = counter + 2;
            int s0 = root ^ (position * (node + 24243287));
            int s1 = node ^ (position * (s0 + 723829));
            int raw = Integer.rotateLeft((s1 ^ s0) * 0x9E3779BB, 5) * 5;
            return Float.intBitsToFloat(0x3f800000 | (raw >>> 9)) - 1.0f;
        }

        private double round(double v) {
            return single ? (double) (float) v : v;
        }

        /** relativeT&lt;T&gt;(counter, 1e-5, 1) = eps + T(t * (1 - eps)). */
        private double relative(long counter) {
            double eps = round(1e-5);
            double t = uniform(root, node, (int) counter);
            return round(eps + round(t * round(1.0 - eps)));
        }

        private double gaussian(double r0, double r1, boolean useSin, double mean, double sigma) {
            double twoPi = single ? (double) (2.0f * (float) Math.PI) : 2.0 * Math.PI;
            double radius = round(StrictMath.sqrt(round(-2.0 * round(StrictMath.log(r0)))));
            double angle = round(twoPi * r1);
            double trig = round(useSin ? StrictMath.sin(angle) : StrictMath.cos(angle));
            return round(round(round(radius * trig) * sigma) + mean);
        }

        Result sample(long e, long middle, double mean, double sigma) {
            mean = round(mean);
            sigma = round(sigma);
            double ds = round(Math.abs(sigma) * 2.0);
            double upper = round(mean + ds);
            double lower = round(mean - ds);

            boolean sinBranch = e >= middle;
            long pair = sinBranch ? e - middle : e;
            double value = gaussian(relative(pair), relative(pair + middle), sinBranch, mean, sigma);
            double margin = Math.min(Math.abs(value - upper), Math.abs(value - lower));

            long stride = middle * 2;
            int k = 1;
            for (; k <= MAX_REDRAWS && (value > upper || value < lower); k++) {
                long base = 2L * k * stride + e;
                value = gaussian(relative(base), relative(base + stride), false, mean, sigma);
                margin = Math.min(margin, Math.min(Math.abs(value - upper), Math.abs(value - lower)));
            }
            if (value > upper || value < lower) {
                value = mean;
            }
            return new Result(value, k - 1, margin);
        }
    }
}
