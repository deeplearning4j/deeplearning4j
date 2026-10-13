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
import org.eclipse.deeplearning4j.nd4j.linalg.rng.CounterSamplingMirror.Sample;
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
import org.nd4j.linalg.api.ops.random.BaseRandomOp;
import org.nd4j.linalg.api.ops.random.impl.GammaDistribution;
import org.nd4j.linalg.api.ops.random.impl.PoissonDistribution;
import org.nd4j.linalg.api.rng.Random;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;

import java.util.ArrayList;
import java.util.List;
import java.util.function.Function;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assertions.fail;

/**
 * Legacy random ops 15 (PoissonDistribution) and 16 (GammaDistribution) against {@link CounterSamplingMirror}, the
 * Java mirror of libnd4j's CounterSampling (ops/random_ops.h). CPU, CUDA and Vulkan each run this class with the same
 * generator states, so all three are held to one stream: Knuth's product method below lambda = 10 and PTRS above it
 * for Poisson, Marsaglia-Tsang (with the alpha &lt; 1 boost) for Gamma(alpha, rate beta).
 *
 * The former ops drew x uniformly from [-max/10, max/10] and returned igammac(floor(x), lambda) and
 * igamma(alpha, beta * x): 0 for x &lt;= 0 and ~1 otherwise, a fair coin whatever the parameters. The moment checks
 * fail on that (mean ~0.5 instead of lambda or alpha / beta), and the stream checks fail on any other draw schedule.
 */
@Slf4j
@NativeTag
@Tag(TagNames.RNG)
@Execution(ExecutionMode.SAME_THREAD)
public class PoissonGammaStreamTest extends BaseNd4jTestWithBackends {

    private static final long ROOT_STATE = 0x5DEECE66DL;
    private static final long NODE_STATE = 0x2545F4914F6CDD1DL;

    @Override
    public char ordering() {
        return 'c';
    }

    // ── Poisson ─────────────────────────────────────────────────────────────

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void poissonStreamMatchesCounterSampling(Nd4jBackend backend) {
        for (DataType type : new DataType[]{DataType.FLOAT, DataType.DOUBLE}) {
            // 3.5 runs Knuth, 10 is the first PTRS lambda, 40 and 1000 run PTRS deep into its tables.
            for (double lambda : new double[]{3.5, 9.75, 10.0, 40.0, 1000.0}) {
                int n = 65_537;
                assertParity(type + " poisson(" + lambda + ")", type, n,
                        z -> new PoissonDistribution(z, lambda), (m, e) -> m.poisson(e, n, lambda));
            }
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void poissonPerElementLambdaMatchesCounterSampling(Nd4jBackend backend) {
        for (DataType type : new DataType[]{DataType.FLOAT, DataType.DOUBLE}) {
            int n = 40_009;
            double[] lambdas = new double[n];
            for (int e = 0; e < n; e++) {
                // 0.5 .. 47.75 crosses the Knuth/PTRS switch; every 97th element is an invalid lambda (-> 0).
                lambdas[e] = e % 97 == 0 ? -1.5 : 0.5 + (e % 64) * 0.75;
            }
            lambdas[1] = 0.0;
            lambdas[2] = Double.NaN;
            INDArray x = Nd4j.createFromArray(lambdas).castTo(type);
            assertParity(type + " poisson(x)", type, n, z -> new PoissonDistribution(z, x),
                    (m, e) -> m.poisson(e, n, lambdas[(int) e]));
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void poissonMomentsAreLambda(Nd4jBackend backend) {
        for (DataType type : new DataType[]{DataType.FLOAT, DataType.DOUBLE}) {
            for (double lambda : new double[]{0.7, 3.5, 40.0, 250.0}) {
                double[] values = draw(type, 1 << 17, z -> new PoissonDistribution(z, lambda));
                for (double v : values) {
                    assertTrue(v >= 0 && v == Math.rint(v), type + " poisson(" + lambda + ") produced " + v);
                }
                // Poisson: mean = variance = lambda, fourth central moment lambda (1 + 3 lambda).
                CounterSamplingMirror.assertMoments(type + " poisson(" + lambda + ")", values, lambda, lambda,
                        lambda * (1 + 3 * lambda));
            }
        }
    }

    // ── Gamma ───────────────────────────────────────────────────────────────

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void gammaStreamMatchesCounterSampling(Nd4jBackend backend) {
        for (DataType type : new DataType[]{DataType.FLOAT, DataType.DOUBLE}) {
            // alpha < 1 runs the boost; 1 is the boundary; the rest run Marsaglia-Tsang directly.
            for (double[] params : new double[][]{{0.3, 1.0}, {0.5, 2.0}, {1.0, 1.0}, {2.5, 0.5}, {30.0, 4.0}}) {
                int n = 65_537;
                double alpha = params[0];
                double beta = params[1];
                assertParity(type + " gamma(" + alpha + ", " + beta + ")", type, n,
                        z -> new GammaDistribution(z, alpha, beta), (m, e) -> m.gamma(e, n, alpha, beta));
            }
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void gammaPerElementAlphaMatchesCounterSampling(Nd4jBackend backend) {
        for (DataType type : new DataType[]{DataType.FLOAT, DataType.DOUBLE}) {
            int n = 40_009;
            double beta = 1.5;
            double[] alphas = new double[n];
            for (int e = 0; e < n; e++) {
                // 0.25 .. 8.05 crosses the boost switch; every 89th element is an invalid alpha (-> 0).
                alphas[e] = e % 89 == 0 ? -0.5 : 0.25 + (e % 40) * 0.2;
            }
            alphas[1] = 0.0;
            alphas[2] = Double.NaN;
            INDArray x = Nd4j.createFromArray(alphas).castTo(type);
            assertParity(type + " gamma(x, " + beta + ")", type, n, z -> new GammaDistribution(z, x, beta),
                    (m, e) -> m.gamma(e, n, alphas[(int) e], beta));
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void gammaInvalidRateIsNaN(Nd4jBackend backend) {
        for (DataType type : new DataType[]{DataType.FLOAT, DataType.DOUBLE}) {
            for (double beta : new double[]{0.0, -2.0, Double.NaN}) {
                double[] values = draw(type, 1024, z -> new GammaDistribution(z, 2.0, beta));
                for (int e = 0; e < values.length; e++) {
                    assertTrue(Double.isNaN(values[e]), type + " gamma(2, " + beta + ") e=" + e + " is " + values[e]);
                }
            }
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void gammaMomentsAreAlphaOverBeta(Nd4jBackend backend) {
        for (DataType type : new DataType[]{DataType.FLOAT, DataType.DOUBLE}) {
            for (double[] params : new double[][]{{0.5, 2.0}, {2.5, 0.5}, {9.0, 3.0}}) {
                double alpha = params[0];
                double beta = params[1];
                double[] values = draw(type, 1 << 17, z -> new GammaDistribution(z, alpha, beta));
                for (double v : values) {
                    assertTrue(v >= 0, type + " gamma(" + alpha + ", " + beta + ") produced " + v);
                }
                // Gamma(alpha, rate beta): mean alpha / beta, variance alpha / beta^2,
                // fourth central moment 3 alpha (alpha + 2) / beta^4.
                double beta2 = beta * beta;
                CounterSamplingMirror.assertMoments(type + " gamma(" + alpha + ", " + beta + ")", values,
                        alpha / beta, alpha / beta2, 3 * alpha * (alpha + 2) / (beta2 * beta2));
            }
        }
    }

    // ── device run ──────────────────────────────────────────────────────────

    private interface Expectation {
        Sample at(CounterSamplingMirror mirror, long e);
    }

    private static Random seededRandom() {
        Random random = Nd4j.getRandomFactory().getNewRandomInstance(119);
        random.setStates(ROOT_STATE, NODE_STATE);
        return random;
    }

    private static double[] draw(DataType type, int n, Function<INDArray, BaseRandomOp> factory) {
        INDArray z = Nd4j.create(type, n);
        Nd4j.getExecutioner().exec(factory.apply(z), seededRandom());
        Nd4j.getExecutioner().commit();
        assertEquals(type, z.dataType());
        return z.toDoubleVector();
    }

    private static void assertParity(String label, DataType type, int n, Function<INDArray, BaseRandomOp> factory,
                                     Expectation expectation) {
        Random random = seededRandom();
        CounterSamplingMirror mirror = CounterSamplingMirror.of(random, type);
        INDArray z = Nd4j.create(type, n);
        Nd4j.getExecutioner().exec(factory.apply(z), random);
        Nd4j.getExecutioner().commit();
        assertEquals(type, z.dataType());
        double[] got = z.toDoubleVector();

        Sample[] expected = new Sample[n];
        for (int e = 0; e < n; e++) {
            expected[e] = expectation.at(mirror, e);
        }
        List<String> failures = new ArrayList<>();
        int fragile = CounterSamplingMirror.collectMismatches(failures, label, got, expected);
        if (!failures.isEmpty()) {
            fail(label + " diverges from CounterSampling:\n" + String.join("\n", failures));
        }
        // Near-tie decisions are rare; a schedule that differs from the mirror fails above, not here.
        assertTrue(fragile < n / 50, label + ": " + fragile + " of " + n + " elements had a near-tie decision");
        log.info("{}: {} of {} elements matched exactly or within tolerance, {} near-ties skipped", label,
                n - fragile, n, fragile);
    }
}
