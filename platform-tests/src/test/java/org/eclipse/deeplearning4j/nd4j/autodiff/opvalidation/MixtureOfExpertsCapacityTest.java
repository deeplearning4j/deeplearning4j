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

package org.eclipse.deeplearning4j.nd4j.autodiff.opvalidation;

import org.junit.jupiter.api.Tag;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.common.tests.tags.NativeTag;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.BaseNd4jTestWithBackends;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.api.ops.impl.transforms.custom.MixtureOfExperts;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;

import java.util.Arrays;
import java.util.Collections;
import java.util.Map;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * mixture_of_experts applies its capacity factor exactly as moe_shared_experts does (ADR-0186): the factor used to be
 * accepted from the Java op and ignored.
 *
 * capacity = ceil(capacityFactor * tokens * topK / numExperts) assignments per expert, tokens = batch * seq_len, limited
 * to {@code tokens}. The tokens are visited in ascending flat order (b * seq_len + s) and an expert keeps the first
 * {@code capacity} of them that selected it. A dropped assignment contributes nothing for that token and expert: no
 * redistribution of its score, no renormalization and no bias, so a token that lost every expert is the zero row (the op
 * has no shared expert). The router probabilities, the indices and the router logits report the router's choice before
 * any drop. An absent argument, or a factor {@code <= 0}, is unlimited.
 */
@NativeTag
@Tag(TagNames.SAMEDIFF)
public class MixtureOfExpertsCapacityTest extends BaseNd4jTestWithBackends {

    private static final DataType[] FLOAT_TYPES = {DataType.FLOAT, DataType.DOUBLE, DataType.HALF, DataType.BFLOAT16};

    private static Stream<Arguments> backendsAndTypes() {
        return BACKENDS.stream().flatMap(backend -> Arrays.stream(FLOAT_TYPES).map(type -> Arguments.of(backend, type)));
    }

    /** What the Java reference returns: every output of the op, the assignments the capacity dropped and their number. */
    private static final class Reference {
        final double[][] output;
        final double[][] logits;
        final double[][] probs;
        final long[][] indices;
        final boolean[][] dropped;
        int droppedCount;

        Reference(int tokens, int hidden, int numExperts, int topK) {
            this.output = new double[tokens][hidden];
            this.logits = new double[tokens][numExperts];
            this.probs = new double[tokens][numExperts];
            this.indices = new long[tokens][topK];
            this.dropped = new boolean[tokens][topK];
        }
    }

    /**
     * The routing (softmax, top-k by repeated selection with the lower expert index first among equal probabilities, the
     * optional renormalization), the capacity drop in ascending token order and the kept assignments' weighted sum, all in
     * double. An operand of another type is read as its exact double value.
     */
    private static Reference reference(INDArray input, INDArray gating, INDArray experts, INDArray bias, int topK,
                                       boolean normalizeProbs, double capacityFactor) {
        final int seqLen = (int) input.size(1);
        final int hidden = (int) input.size(2);
        final int numExperts = (int) gating.size(1);
        final int tokens = (int) input.size(0) * seqLen;

        // capacity = ceil(capacityFactor * tokens * topK / numExperts), limited to `tokens` (it can never bind past it); a
        // factor <= 0 is unlimited
        long capacity = tokens;
        if (capacityFactor > 0.0) {
            final double perExpert = Math.ceil(capacityFactor * tokens * topK / numExperts);
            if (perExpert < tokens) {
                capacity = perExpert < 1.0 ? 1L : (long) perExpert;
            }
        }

        final Reference ref = new Reference(tokens, hidden, numExperts, topK);
        final double[][] xs = new double[tokens][hidden];
        final double[][] scores = new double[tokens][topK];
        for (int t = 0; t < tokens; t++) {
            final int b = t / seqLen;
            final int s = t % seqLen;
            for (int d = 0; d < hidden; d++) {
                xs[t][d] = input.getDouble(b, s, d);
            }
            final double[] p = new double[numExperts];
            double max = Double.NEGATIVE_INFINITY;
            for (int e = 0; e < numExperts; e++) {
                double logit = 0;
                for (int d = 0; d < hidden; d++) {
                    logit += xs[t][d] * gating.getDouble(d, e);
                }
                p[e] = logit;
                ref.logits[t][e] = logit;
                max = Math.max(max, logit);
            }
            double sum = 0;
            for (int e = 0; e < numExperts; e++) {
                p[e] = Math.exp(p[e] - max);
                sum += p[e];
            }
            for (int e = 0; e < numExperts; e++) {
                p[e] /= sum;
                ref.probs[t][e] = p[e];
            }

            final boolean[] taken = new boolean[numExperts];
            double scoreSum = 0;
            for (int k = 0; k < topK; k++) {
                int best = -1;
                for (int e = 0; e < numExperts; e++) {
                    if (!taken[e] && (best < 0 || p[e] > p[best])) {
                        best = e;
                    }
                }
                taken[best] = true;
                ref.indices[t][k] = best;
                scores[t][k] = p[best];
                scoreSum += p[best];
            }
            if (normalizeProbs && scoreSum > 0) {
                for (int k = 0; k < topK; k++) {
                    scores[t][k] /= scoreSum;
                }
            }
        }

        // Capacity: ascending token order, an expert keeps the first `capacity` assignments it is given
        final long[] load = new long[numExperts];
        for (int t = 0; t < tokens; t++) {
            for (int k = 0; k < topK; k++) {
                final int e = (int) ref.indices[t][k];
                if (load[e] < capacity) {
                    load[e]++;
                } else {
                    ref.dropped[t][k] = true;
                    ref.droppedCount++;
                }
            }
        }

        // Each kept assignment's weighted expert result (a dropped one adds nothing, bias included)
        for (int t = 0; t < tokens; t++) {
            for (int k = 0; k < topK; k++) {
                if (ref.dropped[t][k]) {
                    continue;
                }
                final int e = (int) ref.indices[t][k];
                for (int od = 0; od < hidden; od++) {
                    double v = 0;
                    for (int id = 0; id < hidden; id++) {
                        v += xs[t][id] * experts.getDouble(e, id, od);
                    }
                    if (bias != null) {
                        v += bias.getDouble(e, od);
                    }
                    ref.output[t][od] += scores[t][k] * v;
                }
            }
        }
        return ref;
    }

    /**
     * The op's outputs against the reference: the output, the router probabilities and (when asked for) the logits within
     * {@code eps}, the indices exactly.
     */
    private static void assertMatches(Reference ref, INDArray[] actual, int batch, int seqLen, double eps,
                                      boolean withLogits, String what) {
        assertEquals(withLogits ? 4 : 3, actual.length, what + ": number of outputs");
        for (int t = 0; t < batch * seqLen; t++) {
            final int b = t / seqLen;
            final int s = t % seqLen;
            for (int d = 0; d < ref.output[t].length; d++) {
                assertEquals(ref.output[t][d], actual[0].getDouble(b, s, d), eps,
                        what + ": output[" + b + "," + s + "," + d + "]");
            }
            for (int e = 0; e < ref.probs[t].length; e++) {
                assertEquals(ref.probs[t][e], actual[1].getDouble(b, s, e), eps,
                        what + ": router_probs[" + b + "," + s + "," + e + "]");
                if (withLogits) {
                    assertEquals(ref.logits[t][e], actual[3].getDouble(b, s, e), eps * 1e2,
                            what + ": router_logits[" + b + "," + s + "," + e + "]");
                }
            }
            for (int k = 0; k < ref.indices[t].length; k++) {
                assertEquals(ref.indices[t][k], actual[2].getLong(b, s, k),
                        what + ": expert_indices[" + b + "," + s + "," + k + "]");
            }
        }
    }

    /**
     * mixture_of_experts through the raw op, so the capacity argument can be left out ({@code null}) or sent as any value,
     * including one the Java class would not send. Inputs: input, router, experts and (when {@code withBias}) the bias.
     */
    private static INDArray[] exec(INDArray[] model, boolean withBias, int numExperts, int topK, boolean normalizeProbs,
                                   boolean returnRouterLogits, Double capacityFactor) {
        final INDArray[] inputs = withBias ? new INDArray[]{model[0], model[1], model[2], model[3]}
                : new INDArray[]{model[0], model[1], model[2]};
        final DynamicCustomOp.DynamicCustomOpsBuilder builder = DynamicCustomOp.builder("mixture_of_experts")
                .addInputs(inputs)
                .addIntegerArguments(numExperts, topK, normalizeProbs ? 1 : 0)
                .addBooleanArguments(true, returnRouterLogits);
        if (capacityFactor != null) {
            builder.addFloatingPointArguments(capacityFactor);
        }
        return Nd4j.exec(builder.build());
    }

    /** A small random model: input, router, experts and the bias, all DOUBLE. */
    private static INDArray[] randomModel(int batch, int seqLen, int hidden, int numExperts) {
        return new INDArray[]{
                Nd4j.randn(DataType.DOUBLE, batch, seqLen, hidden),
                Nd4j.randn(DataType.DOUBLE, hidden, numExperts),
                Nd4j.randn(DataType.DOUBLE, numExperts, hidden, hidden).mul(0.5),
                Nd4j.randn(DataType.DOUBLE, numExperts, hidden).mul(0.2)};
    }

    /**
     * A model every token of which selects experts 0 and 1, in that order, whatever its features: positive features and
     * router columns 2, 1, -2, -2, ... (the logit of expert 0 beats expert 1 beats the rest by at least the feature sum).
     */
    private static INDArray[] steeredModel(DataType type, int batch, int seqLen, int hidden, int numExperts) {
        final INDArray input = Nd4j.rand(DataType.DOUBLE, batch, seqLen, hidden).add(0.5);
        final INDArray router = Nd4j.zeros(DataType.DOUBLE, hidden, numExperts);
        for (int d = 0; d < hidden; d++) {
            router.putScalar(d, 0, 2.0);
            router.putScalar(d, 1, 1.0);
            for (int e = 2; e < numExperts; e++) {
                router.putScalar(d, e, -2.0);
            }
        }
        return new INDArray[]{
                input.castTo(type),
                router.castTo(type),
                Nd4j.randn(DataType.DOUBLE, numExperts, hidden, hidden).mul(0.5).castTo(type),
                Nd4j.randn(DataType.DOUBLE, numExperts, hidden).mul(0.2).castTo(type)};
    }

    /** One token's output row of {@code expected} against the same token of {@code actual}. */
    private static void assertTokenEquals(INDArray expected, INDArray actual, int b, int s, double eps, String what) {
        for (int d = 0; d < expected.size(2); d++) {
            assertEquals(expected.getDouble(b, s, d), actual.getDouble(b, s, d), eps,
                    what + " [" + b + "," + s + "," + d + "]");
        }
    }

    /** One token's output row is the zero row. */
    private static void assertTokenIsZero(INDArray actual, int b, int s, String what) {
        for (int d = 0; d < actual.size(2); d++) {
            assertEquals(0.0, actual.getDouble(b, s, d), 0.0, what + " [" + b + "," + s + "," + d + "]");
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testCapacityDropsTheLaterTokensOfAFullExpert(Nd4jBackend backend) {
        final int batch = 2, seqLen = 3, hidden = 4, numExperts = 4, topK = 2;
        final int tokens = batch * seqLen;
        Nd4j.getRandom().setSeed(20261119);
        final INDArray[] m = steeredModel(DataType.DOUBLE, batch, seqLen, hidden, numExperts);

        // Every token selects experts 0 and 1, so with a capacity of c the first c tokens (batch-major flat order, so the
        // second batch row comes after the first) keep both and every later token loses both:
        // capacity = ceil(factor * 6 * 2 / 4) = 2, 3, 3, 4 and, at `tokens`, no limit
        final double[] factors = {0.5, 0.75, 1.0, 1.25, 2.0};
        final int[] capacities = {2, 3, 3, 4, 6};

        final INDArray[] unlimited = exec(m, true, numExperts, topK, false, true, null);
        assertTrue(unlimited[0].norm2Number().doubleValue() > 0.0, "the unlimited output must not be zero");

        for (int f = 0; f < factors.length; f++) {
            final int capacity = capacities[f];
            final String what = "capacityFactor " + factors[f];
            final INDArray[] limited = exec(m, true, numExperts, topK, false, true, factors[f]);

            // The reference drops exactly the later tokens' assignments: (tokens - capacity) tokens * topK experts
            final Reference ref = reference(m[0], m[1], m[2], m[3], topK, false, factors[f]);
            assertEquals(Math.max(0, tokens - capacity) * topK, ref.droppedCount,
                    what + ": assignments the reference dropped");
            assertMatches(ref, limited, batch, seqLen, 1e-9, true, what);

            for (int t = 0; t < tokens; t++) {
                final int b = t / seqLen;
                final int s = t % seqLen;
                // The router's selection is reported whether or not the capacity drops it
                assertEquals(0L, limited[2].getLong(b, s, 0), what + ": first expert of token " + t);
                assertEquals(1L, limited[2].getLong(b, s, 1), what + ": second expert of token " + t);
                if (t < capacity) {
                    assertTokenEquals(unlimited[0], limited[0], b, s, 1e-12, what + ": token " + t + " keeps both experts");
                } else {
                    // Both its experts are full: the zero row -- a dropped assignment adds neither its expert's result
                    // nor its bias, and this op has no shared expert
                    assertTokenIsZero(limited[0], b, s, what + ": token " + t + " lost both experts");
                }
            }
            // The router rows are the router's own: dropping an assignment never changes them
            assertTrue(unlimited[1].equalsWithEps(limited[1], 1e-12), what + ": router probabilities");
            assertArrayEquals(unlimited[2].toLongVector(), limited[2].toLongVector(), what + ": expert indices");
            assertTrue(unlimited[3].equalsWithEps(limited[3], 1e-12), what + ": router logits");
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testCapacityOfExactlyTheLoadDropsNothing(Nd4jBackend backend) {
        // 4 tokens, 2 experts, top-1: capacityFactor 1.0 gives ceil(1.0 * 4 * 1 / 2) = 2 tokens per expert
        final int batch = 1, seqLen = 4, hidden = 2, numExperts = 2, topK = 1;
        Nd4j.getRandom().setSeed(11);
        final INDArray[] m = randomModel(batch, seqLen, hidden, numExperts);
        m[1] = Nd4j.createFromArray(new double[][]{{5.0, -5.0}, {-5.0, 5.0}});

        // Balanced: tokens 0 and 1 select expert 0, tokens 2 and 3 expert 1 -- each expert is exactly at its capacity
        m[0] = Nd4j.createFromArray(new double[][][]{{{1, 0}, {1, 0}, {0, 1}, {0, 1}}});
        final INDArray[] unlimitedBalanced = exec(m, true, numExperts, topK, false, false, null);
        final INDArray[] balanced = exec(m, true, numExperts, topK, false, false, 1.0);
        final Reference balancedRef = reference(m[0], m[1], m[2], m[3], topK, false, 1.0);
        assertEquals(0, balancedRef.droppedCount, "a capacity equal to the load drops nothing");
        assertMatches(balancedRef, balanced, batch, seqLen, 1e-9, false, "balanced");
        for (int i = 0; i < 3; i++) {
            assertTrue(unlimitedBalanced[i].equalsWithEps(balanced[i], 1e-12), "balanced, output " + i);
        }

        // Skewed: every token selects expert 0, which keeps tokens 0 and 1 and drops tokens 2 and 3
        m[0] = Nd4j.createFromArray(new double[][][]{{{1, 0}, {1, 0.1}, {1, 0.2}, {1, 0.3}}});
        final INDArray[] unlimitedSkewed = exec(m, true, numExperts, topK, false, false, null);
        final INDArray[] skewed = exec(m, true, numExperts, topK, false, false, 1.0);
        final Reference skewedRef = reference(m[0], m[1], m[2], m[3], topK, false, 1.0);
        assertEquals(2, skewedRef.droppedCount, "expert 0 keeps 2 of its 4 tokens");
        assertMatches(skewedRef, skewed, batch, seqLen, 1e-9, false, "skewed");
        for (int t = 0; t < seqLen; t++) {
            assertEquals(0L, skewed[2].getLong(0, t, 0), "token " + t + " selects expert 0, dropped or not");
            if (t < 2) {
                assertTokenEquals(unlimitedSkewed[0], skewed[0], 0, t, 1e-12, "skewed: token " + t + " keeps expert 0");
            } else {
                assertTokenIsZero(skewed[0], 0, t, "skewed: token " + t + " lost expert 0");
            }
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testCapacityMatchesTheJavaReference(Nd4jBackend backend) {
        final int batch = 2, seqLen = 3, hidden = 4, numExperts = 4, topK = 2;
        Nd4j.getRandom().setSeed(7);
        for (final boolean normalize : new boolean[]{false, true}) {
            // Random routing with the bias: whichever assignments the capacity drops, the reference drops the same
            final INDArray[] m = randomModel(batch, seqLen, hidden, numExperts);
            for (final double factor : new double[]{0.5, 0.75, 1.0, 1.25}) {
                final String what = "normalizeProbs=" + normalize + ", capacityFactor=" + factor;
                final INDArray[] actual = exec(m, true, numExperts, topK, normalize, true, factor);
                final Reference ref = reference(m[0], m[1], m[2], m[3], topK, normalize, factor);
                if (factor == 0.5) {
                    // 12 assignments and a capacity of 2 over 4 experts: at most 8 are kept
                    assertTrue(ref.droppedCount >= 4, what + ": the scenario must drop assignments");
                }
                assertMatches(ref, actual, batch, seqLen, 1e-9, true, what);
            }
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testCapacityOverManyTokensMatchesTheJavaReference(Nd4jBackend backend) {
        // 150 tokens and 300 assignments: the CUDA capacity scan splits the assignment list over several threads of a block,
        // so an expert's running count has to carry from one thread's run to the next
        final int batch = 3, seqLen = 50, hidden = 8, numExperts = 8, topK = 2;
        Nd4j.getRandom().setSeed(99);
        final INDArray[] m = randomModel(batch, seqLen, hidden, numExperts);
        for (final double factor : new double[]{0.5, 1.0, 1.25}) {
            final String what = "150 tokens, capacityFactor=" + factor;
            final INDArray[] actual = exec(m, true, numExperts, topK, true, false, factor);
            final Reference ref = reference(m[0], m[1], m[2], m[3], topK, true, factor);
            if (factor == 0.5) {
                // 300 assignments, a capacity of ceil(0.5 * 150 * 2 / 8) = 19 over 8 experts: at most 152 are kept
                assertTrue(ref.droppedCount >= 148, what + ": the scenario must drop assignments");
            }
            assertMatches(ref, actual, batch, seqLen, 1e-9, false, what);
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testAnAbsentOrNonPositiveCapacityIsUnlimited(Nd4jBackend backend) {
        final int batch = 2, seqLen = 3, hidden = 4, numExperts = 4, topK = 2;
        Nd4j.getRandom().setSeed(5);
        // Steered to one pair of experts so that any capacity limit would show: a factor of 1.0 drops 6 assignments
        final INDArray[] m = steeredModel(DataType.DOUBLE, batch, seqLen, hidden, numExperts);

        final INDArray[] absent = exec(m, true, numExperts, topK, false, false, null);
        final Reference unlimitedRef = reference(m[0], m[1], m[2], m[3], topK, false, 0.0);
        assertEquals(0, unlimitedRef.droppedCount);
        assertMatches(unlimitedRef, absent, batch, seqLen, 1e-9, false, "absent");
        assertTrue(reference(m[0], m[1], m[2], m[3], topK, false, 1.0).droppedCount > 0,
                "a capacity of 1.0 would drop assignments in this scenario");

        // A factor <= 0 reads as absent, and a factor so large that its capacity reaches `tokens` can never bind
        for (final double factor : new double[]{0.0, -1.0, -0.0001, 1e9, Double.POSITIVE_INFINITY}) {
            final INDArray[] actual = exec(m, true, numExperts, topK, false, false, factor);
            for (int i = 0; i < 3; i++) {
                assertTrue(absent[i].equalsWithEps(actual[i], 1e-12), "capacityFactor " + factor + ", output " + i);
            }
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testTheFormerDefaultOfOneNowAppliesTheCapacity(Nd4jBackend backend) {
        // A graph serialized while the argument was accepted and ignored carries the old default of 1.0: it now bounds every
        // expert to its fair share, ceil(1.0 * 6 * 2 / 4) = 3 tokens
        final int batch = 2, seqLen = 3, hidden = 4, numExperts = 4, topK = 2;
        Nd4j.getRandom().setSeed(21);
        final INDArray[] m = steeredModel(DataType.DOUBLE, batch, seqLen, hidden, numExperts);
        final INDArray[] unlimited = exec(m, true, numExperts, topK, false, false, null);
        final INDArray[] oldDefault = exec(m, true, numExperts, topK, false, false, 1.0);
        for (int t = 0; t < batch * seqLen; t++) {
            final int b = t / seqLen;
            final int s = t % seqLen;
            if (t < 3) {
                assertTokenEquals(unlimited[0], oldDefault[0], b, s, 1e-12, "token " + t);
            } else {
                assertTokenIsZero(oldDefault[0], b, s, "token " + t);
            }
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testANaNCapacityIsRejected(Nd4jBackend backend) {
        final int batch = 1, seqLen = 2, hidden = 4, numExperts = 4, topK = 2;
        Nd4j.getRandom().setSeed(3);
        final INDArray[] m = randomModel(batch, seqLen, hidden, numExperts);
        // The native op rejects it (it compares false against every bound and would silently read as unlimited) ...
        assertThrows(RuntimeException.class, () -> exec(m, true, numExperts, topK, false, false, Double.NaN));
        // ... and the Java class rejects it before the op is built
        assertThrows(IllegalArgumentException.class,
                () -> new MixtureOfExperts(m[0], m[1], m[2], m[3], numExperts, topK, false, Double.NaN));
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testTheJavaClassSendsTheCapacityOnlyWhenPositive(Nd4jBackend backend) {
        final int batch = 2, seqLen = 3, hidden = 4, numExperts = 4, topK = 2;
        Nd4j.getRandom().setSeed(8);
        final INDArray[] m = steeredModel(DataType.DOUBLE, batch, seqLen, hidden, numExperts);
        final INDArray[] unlimited = exec(m, false, numExperts, topK, false, false, null);

        // The default is unlimited and sends no argument
        final MixtureOfExperts byDefault = new MixtureOfExperts(m[0], m[1], m[2], numExperts, topK);
        assertEquals(0.0, byDefault.getCapacityFactor(), 0.0);
        assertEquals(0, byDefault.tArgs().length);
        final INDArray[] defaulted = Nd4j.exec(byDefault);
        for (int i = 0; i < 3; i++) {
            assertTrue(unlimited[i].equalsWithEps(defaulted[i], 1e-12), "default, output " + i);
        }

        // A factor <= 0 is the same as the default
        for (final double factor : new double[]{0.0, -2.0}) {
            final MixtureOfExperts nonPositive = new MixtureOfExperts(m[0], m[1], m[2], null, numExperts, topK, false,
                    factor);
            assertEquals(0, nonPositive.tArgs().length, "capacityFactor " + factor + " sends no argument");
        }

        // A positive factor is sent, and the op applies it
        final MixtureOfExperts limited = new MixtureOfExperts(m[0], m[1], m[2], null, numExperts, topK, false, 1.0);
        assertArrayEquals(new double[]{1.0}, limited.tArgs(), 0.0);
        final INDArray[] actual = Nd4j.exec(limited);
        final Reference ref = reference(m[0], m[1], m[2], null, topK, false, 1.0);
        assertEquals(6, ref.droppedCount, "tokens 3..5 lose both experts");
        assertMatches(ref, actual, batch, seqLen, 1e-9, false, "capacityFactor 1.0 through the Java class");
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testTheConvenienceOverloadsAreUnlimitedAndTheFullOnesApplyTheFactor(Nd4jBackend backend) {
        final int batch = 2, seqLen = 3, hidden = 4, numExperts = 4, topK = 2;
        Nd4j.getRandom().setSeed(13);
        final INDArray[] m = steeredModel(DataType.DOUBLE, batch, seqLen, hidden, numExperts);
        final Reference unlimitedRef = reference(m[0], m[1], m[2], null, topK, false, 0.0);
        final Reference limitedRef = reference(m[0], m[1], m[2], null, topK, false, 1.0);
        assertEquals(6, limitedRef.droppedCount, "the factor 1.0 drops assignments in this scenario");

        // INDArray API: the five-argument overload leaves the capacity unlimited
        assertMatches(unlimitedRef, Nd4j.nn.mixtureOfExperts(m[0], m[1], m[2], numExperts, topK), batch, seqLen, 1e-9,
                false, "Nd4j.nn.mixtureOfExperts, convenience overload");
        assertMatches(limitedRef, Nd4j.nn.mixtureOfExperts(m[0], m[1], m[2], null, numExperts, topK, false, 1.0), batch,
                seqLen, 1e-9, false, "Nd4j.nn.mixtureOfExperts, capacityFactor 1.0");

        // SameDiff API: the same two overloads
        final SameDiff sd = SameDiff.create();
        final SDVariable in = sd.constant("capIn", m[0]);
        final SDVariable gating = sd.constant("capGating", m[1]);
        final SDVariable experts = sd.constant("capExperts", m[2]);
        sd.nn.mixtureOfExperts(new String[]{"defOut", "defProbs", "defIdx"}, in, gating, experts, numExperts, topK);
        sd.nn.mixtureOfExperts(new String[]{"limOut", "limProbs", "limIdx"}, in, gating, experts, null, numExperts, topK,
                false, 1.0);
        final Map<String, INDArray> result = sd.output(Collections.<String, INDArray>emptyMap(), "defOut", "defProbs",
                "defIdx", "limOut", "limProbs", "limIdx");
        assertMatches(unlimitedRef,
                new INDArray[]{result.get("defOut"), result.get("defProbs"), result.get("defIdx")}, batch, seqLen, 1e-9,
                false, "sd.nn.mixtureOfExperts, convenience overload");
        assertMatches(limitedRef,
                new INDArray[]{result.get("limOut"), result.get("limProbs"), result.get("limIdx")}, batch, seqLen, 1e-9,
                false, "sd.nn.mixtureOfExperts, capacityFactor 1.0");
    }

    /**
     * Every floating type of the op: the steered model with a capacity of 3 of 6 tokens. The kept tokens' rows are the rows
     * the unlimited run returns (the same arithmetic on the same operands), the dropped tokens' rows are exactly zero, and
     * the router rows and the indices are the unlimited run's.
     */
    @ParameterizedTest
    @MethodSource("backendsAndTypes")
    public void testCapacityOfEveryFloatType(Nd4jBackend backend, DataType type) {
        final int batch = 2, seqLen = 3, hidden = 4, numExperts = 4, topK = 2;
        Nd4j.getRandom().setSeed(1000 + type.ordinal());
        final INDArray[] m = steeredModel(type, batch, seqLen, hidden, numExperts);
        final INDArray[] unlimited = exec(m, true, numExperts, topK, false, true, null);
        final INDArray[] limited = exec(m, true, numExperts, topK, false, true, 1.0);
        assertEquals(type, limited[0].dataType());
        for (int t = 0; t < batch * seqLen; t++) {
            final int b = t / seqLen;
            final int s = t % seqLen;
            assertEquals(0L, limited[2].getLong(b, s, 0), type + ": first expert of token " + t);
            assertEquals(1L, limited[2].getLong(b, s, 1), type + ": second expert of token " + t);
            if (t < 3) {
                assertTokenEquals(unlimited[0], limited[0], b, s, 0.0, type + ": token " + t + " keeps both experts");
            } else {
                assertTokenIsZero(limited[0], b, s, type + ": token " + t + " lost both experts");
            }
        }
        // Equal to the last bit: a HALF / BFLOAT16 value differs from another by far more than this tolerance
        assertTrue(unlimited[1].castTo(DataType.DOUBLE).equalsWithEps(limited[1].castTo(DataType.DOUBLE), 1e-12),
                type + ": router probabilities");
        assertTrue(unlimited[3].castTo(DataType.DOUBLE).equalsWithEps(limited[3].castTo(DataType.DOUBLE), 1e-12),
                type + ": router logits");
    }
}
