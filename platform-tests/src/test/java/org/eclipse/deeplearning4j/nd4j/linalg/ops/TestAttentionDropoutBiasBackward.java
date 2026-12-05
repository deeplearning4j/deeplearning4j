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

import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.validation.OpValidation;
import org.nd4j.autodiff.validation.TestCase;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.api.ops.impl.transforms.custom.DotProductAttentionV2;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.indexing.NDArrayIndex;
import org.eclipse.deeplearning4j.nd4j.linalg.rng.PhiloxReference;

import java.util.Arrays;
import java.util.Map;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Dropout, additive bias and backward contract of the attention ops on every backend route
 * (generic FlashAttentionHelper, forwardMasked, in-place KV, the oneDNN sdpa helper, CUDA).
 *
 * <p>Forward contract of dot_product_attention_v2 (T args {scale, p}, B args {causal, training}):
 * <pre>
 *   logits = scale * Q K^T + bias, then -inf at keys excluded by the value mask and (causal) at
 *            keys t &gt; r + max(seqKV - seqQ, 0)   (right-aligned causal)
 *   P      = row softmax(logits); a row with every key excluded has P = 0 (zero output, no NaN)
 *   training and p &gt; 0: binary keep mask M with keep probability 1 - p, Pd = P * M / (1 - p)
 *   otherwise         : M = 1 (output 3, present whenever p &gt; 0, is all ones), Pd = P
 *   output = (Pd V) * queryMask; returned weights (output 1) = Pd, not scaled by queryMask; logits
 *            (output 2) as above
 * </pre>
 * Backward: dV = Pd^T eps, dP = (eps V^T) * M / (1 - p), dS = P * (dP - rowsum(dP * P)) * scale,
 * dQ = dS K, dK = dS^T Q, GQA summing the query heads of a kv head. A fully excluded row gets zero
 * gradients and never NaN. With the bias as bp input 10, output 3 is dBias = dS / scale summed over the
 * bias's broadcast dimensions, in the bias's own shape.
 */
public class TestAttentionDropoutBiasBackward {

    /** FLOAT op vs double reference. */
    private static final double FLOAT_TOLERANCE = 1e-5;
    /** DOUBLE op vs double reference (same formula, different summation order). */
    private static final double DOUBLE_TOLERANCE = 1e-9;
    /** DOUBLE op gradient vs central finite differences of the DOUBLE forward op. */
    private static final double FINITE_DIFFERENCE_TOLERANCE = 1e-6;

    // ─────────────────────────────────────────────────────────────────────────────
    // Dropout convention: T_ARG(1) is the DROP probability
    // ─────────────────────────────────────────────────────────────────────────────

    /**
     * p = 0.1 in training keeps ~90% of the weights (binary mask, output 3), scales each kept weight
     * by exactly 1 / 0.9, zeroes the dropped ones, leaves the logits untouched and sums the output
     * from the dropped weights. p = 1 drops everything: zero weights, zero output, no NaN.
     */
    @Test
    @DisplayName("Training dropout p=0.1 keeps ~90% of weights and scales kept weights by 1/0.9")
    public void testTrainingDropoutKeepsOneMinusPAndScalesKeptWeights() {
        int batch = 2, seqQ = 16, seqKV = 32, heads = 4, dim = 8;
        double p = 0.1;
        Nd4j.getRandom().setSeed(9001L);
        INDArray q = Nd4j.randn(DataType.FLOAT, batch, seqQ, heads, dim).muli(0.5);
        INDArray k = Nd4j.randn(DataType.FLOAT, batch, seqKV, heads, dim).muli(0.5);
        INDArray v = Nd4j.randn(DataType.FLOAT, batch, seqKV, heads, dim).muli(0.5);

        INDArray[] undropped = execDpa(q, v, k, null, null, null, 0.0, 0.0, false, true);
        INDArray[] dropped = execDpa(q, v, k, null, null, null, 0.0, p, false, true);
        assertEquals(3, undropped.length, "p=0 output count");
        assertEquals(4, dropped.length, "p>0 output count");
        assertNoNaN(dropped, "p=0.1");
        // Same values, not the same bits: on CPU the p=0 call is admitted by the oneDNN sdpa helper
        // (MKL sgemm) while training p>0 is declined by it and runs the generic forwardMasked
        // route, so the FLOAT logits of the two calls come from different GEMM kernels and may
        // differ by an ULP of summation order. "Taken before dropout" means equal up to that.
        // (The bit-exact checks below compare calls that share one route.)
        assertClose(undropped[2], dropped[2], FLOAT_TOLERANCE, "logits are taken before dropout");
        assertArrayEquals(dropped[1].shape(), dropped[3].shape(), "keep mask shape");

        float[] before = flatFloat(undropped[1]);
        float[] after = flatFloat(dropped[1]);
        float[] keep = flatFloat(dropped[3]);
        long kept = 0;
        for (int i = 0; i < keep.length; i++) {
            assertTrue(keep[i] == 0.0f || keep[i] == 1.0f, "keep mask must be binary, got " + keep[i] + " at " + i);
            if (keep[i] == 0.0f) {
                assertTrue(after[i] == 0.0f, "dropped weight at " + i + " must be 0, got " + after[i]);
                continue;
            }
            kept++;
            double expected = before[i] / (1.0 - p);
            assertEquals(expected, after[i], 1e-5 * Math.max(1.0, Math.abs(expected)),
                    "kept weight at " + i + " must be the undropped weight times 1/(1-p)");
        }
        double keptFraction = kept / (double) keep.length;
        assertEquals(1.0 - p, keptFraction, 0.03, "kept fraction for p=" + p);
        assertClose(weightedValues(dropped[1], v), dropped[0], FLOAT_TOLERANCE,
                "output equals the dropped weights times V");

        INDArray[] allDropped = execDpa(q, v, k, null, null, null, 0.0, 1.0, false, true);
        assertNoNaN(allDropped, "p=1");
        assertAllZero(allDropped[3], "p=1 keep mask");
        assertAllZero(allDropped[1], "p=1 weights");
        assertAllZero(allDropped[0], "p=1 output");
    }

    /**
     * Inference (training=false) with p &gt; 0, or p = 0 in training, is exactly no dropout on every
     * route: outputs bit-equal to the p = 0 inference call and, when the fourth output exists, an
     * all-ones keep mask. Routes: rank-4 no mask (flash helper / oneDNN sdpa / CUDA), rank-4 value
     * mask (forwardMasked), rank 3, rank 2, in-place KV decode with and without a value mask.
     */
    @Test
    @DisplayName("Inference dropout and p=0 equal no dropout on every route, keep mask all ones")
    public void testInferenceDropoutIsIdentityOnEveryRoute() {
        Nd4j.getRandom().setSeed(424242L);
        int batch = 2, seqQ = 3, seqKV = 6, heads = 4, dim = 8;
        INDArray q4 = Nd4j.randn(DataType.FLOAT, batch, seqQ, heads, dim).muli(0.3);
        INDArray k4 = Nd4j.randn(DataType.FLOAT, batch, seqKV, heads, dim).muli(0.3);
        INDArray v4 = Nd4j.randn(DataType.FLOAT, batch, seqKV, heads, dim).muli(0.3);
        INDArray vMask = keyKeepMask(batch, seqKV, new int[][]{{1, 4}, {0}});
        assertInferenceIdentity(q4, v4, k4, null, false, "rank-4 no mask");
        assertInferenceIdentity(q4, v4, k4, null, true, "rank-4 causal no mask");
        assertInferenceIdentity(q4, v4, k4, vMask, false, "rank-4 value mask");
        assertInferenceIdentity(q4, v4, k4, vMask, true, "rank-4 causal value mask");

        INDArray q3 = Nd4j.randn(DataType.FLOAT, batch, seqQ, dim).muli(0.3);
        INDArray k3 = Nd4j.randn(DataType.FLOAT, batch, seqKV, dim).muli(0.3);
        INDArray v3 = Nd4j.randn(DataType.FLOAT, batch, seqKV, dim).muli(0.3);
        assertInferenceIdentity(q3, v3, k3, null, false, "rank-3 no mask");
        assertInferenceIdentity(q3, v3, k3, vMask, true, "rank-3 causal value mask");

        INDArray q2 = Nd4j.randn(DataType.FLOAT, seqQ, dim).muli(0.3);
        INDArray k2 = Nd4j.randn(DataType.FLOAT, seqKV, dim).muli(0.3);
        INDArray v2 = Nd4j.randn(DataType.FLOAT, seqKV, dim).muli(0.3);
        assertInferenceIdentity(q2, v2, k2, null, false, "rank-2 no mask");

        // In-place KV decode (cache_position present): the generic op's window route.
        int maxKv = 16, position = 5, kvHeads = 2;
        INDArray query = Nd4j.randn(DataType.FLOAT, 1, 1, heads, dim).muli(0.3);
        INDArray key = Nd4j.randn(DataType.FLOAT, 1, 1, kvHeads, dim).muli(0.3);
        INDArray value = Nd4j.randn(DataType.FLOAT, 1, 1, kvHeads, dim).muli(0.3);
        INDArray keyCache = Nd4j.randn(DataType.FLOAT, 1, maxKv, kvHeads, dim).muli(0.3);
        INDArray valueCache = Nd4j.randn(DataType.FLOAT, 1, maxKv, kvHeads, dim).muli(0.3);
        for (INDArray mask : new INDArray[]{null, keyKeepMask(1, maxKv, new int[][]{{2, 3}})}) {
            String label = mask == null ? "in-place decode" : "in-place decode value mask";
            INDArray[] base = execInPlace(query, key, value, mask, keyCache, valueCache, position, 0.0, false);
            INDArray[] inference = execInPlace(query, key, value, mask, keyCache, valueCache, position, 0.3, false);
            INDArray[] zeroP = execInPlace(query, key, value, mask, keyCache, valueCache, position, 0.0, true);
            assertEquals(3, base.length, label + " p=0 output count");
            assertEquals(4, inference.length, label + " inference p>0 output count");
            for (int i = 0; i < 3; i++) {
                assertBitEqual(base[i], inference[i], label + " inference p=0.3 output " + i);
                assertBitEqual(base[i], zeroP[i], label + " training p=0 output " + i);
            }
            assertArrayEquals(inference[1].shape(), inference[3].shape(), label + " keep mask shape");
            assertAllOne(inference[3], label + " inference keep mask");
        }
    }

    private static void assertInferenceIdentity(INDArray q, INDArray v, INDArray k, INDArray vMask, boolean causal,
                                                String label) {
        INDArray[] base = execDpa(q, v, k, null, vMask, null, 0.0, 0.0, causal, false);
        INDArray[] inference = execDpa(q, v, k, null, vMask, null, 0.0, 0.3, causal, false);
        INDArray[] zeroP = execDpa(q, v, k, null, vMask, null, 0.0, 0.0, causal, true);
        assertEquals(3, base.length, label + " p=0 output count");
        assertEquals(4, inference.length, label + " inference p>0 output count");
        assertEquals(3, zeroP.length, label + " training p=0 output count");
        for (int i = 0; i < 3; i++) {
            assertBitEqual(base[i], inference[i], label + " inference p=0.3 output " + i);
            assertBitEqual(base[i], zeroP[i], label + " training p=0 output " + i);
        }
        assertArrayEquals(inference[1].shape(), inference[3].shape(), label + " keep mask shape");
        assertAllOne(inference[3], label + " inference keep mask");
    }

    // ─────────────────────────────────────────────────────────────────────────────
    // Dropout seed contract: the framework generator, identical on every backend
    // ─────────────────────────────────────────────────────────────────────────────

    /**
     * The keep mask of a training call is helpers/dropout.h's draw over
     * RandomGenerator(DROPOUT_ROOT_SEED = 3019, seed) with seed = the framework generator's node state
     * before the call, indexed in C order over [batch, heads, seqQ, seqKV]:
     * keep(n) = relativeT&lt;float&gt;(n) &lt; 1 - p. The call then advances Nd4j.getRandom() by one
     * rewindH(batch * heads * seqQ * seqKV) and leaves the root state alone. The expected mask is
     * recomputed here bit for bit from that contract, so CPU, CUDA and Vulkan must all produce the
     * same mask for the same seed. The same seed reproduces mask and post-call state, the next call
     * draws a fresh mask, and a call without dropout leaves the generator untouched.
     */
    @Test
    @DisplayName("Same framework seed gives the same keep mask on every backend; the generator advances once per draw")
    public void testDropoutKeepMaskFollowsFrameworkSeed() {
        int batch = 2, seqQ = 5, seqKV = 7, heads = 3, dim = 4;
        double p = 0.3;
        long seed = 8675309L;
        Nd4j.getRandom().setSeed(seed);
        INDArray q = Nd4j.randn(DataType.FLOAT, batch, seqQ, heads, dim).muli(0.5);
        INDArray k = Nd4j.randn(DataType.FLOAT, batch, seqKV, heads, dim).muli(0.5);
        INDArray v = Nd4j.randn(DataType.FLOAT, batch, seqKV, heads, dim).muli(0.5);

        Nd4j.getRandom().setSeed(seed);
        long rootBefore = Nd4j.getRandom().rootState();
        long nodeBefore = Nd4j.getRandom().nodeState();
        INDArray[] first = execDpa(q, v, k, null, null, null, 0.0, p, false, true);
        long rootAfter = Nd4j.getRandom().rootState();
        long nodeAfter = Nd4j.getRandom().nodeState();
        assertEquals(4, first.length, "training p>0 output count");
        assertArrayEquals(new long[]{batch, heads, seqQ, seqKV}, first[3].shape(), "keep mask shape");
        assertEquals(rootBefore, rootAfter, "the dropout draw must not change the framework root state");
        assertEquals(rewound(nodeBefore, (long) batch * heads * seqQ * seqKV), nodeAfter,
                "the framework node state must advance by exactly one rewindH(B*H*Sq*KV)");

        float[] keep = flatFloat(first[3]);
        long kept = 0;
        for (int n = 0; n < keep.length; n++) {
            boolean expected = relativeFloat(DROPOUT_ROOT_SEED, nodeBefore, n) < 1.0 - p;
            assertEquals(expected ? 1.0f : 0.0f, keep[n], 0.0f,
                    "keep mask at " + n + " must be the dropout draw seeded with the pre-call node state");
            if (expected) kept++;
        }
        assertEquals(1.0 - p, kept / (double) keep.length, 0.1, "kept fraction");

        Nd4j.getRandom().setSeed(seed);
        INDArray[] repeat = execDpa(q, v, k, null, null, null, 0.0, p, false, true);
        assertBitEqual(first[3], repeat[3], "same framework seed, same keep mask");
        assertBitEqual(first[1], repeat[1], "same framework seed, same dropped weights");
        assertBitEqual(first[0], repeat[0], "same framework seed, same output");
        assertEquals(nodeAfter, Nd4j.getRandom().nodeState(), "same framework seed, same post-call node state");

        INDArray[] next = execDpa(q, v, k, null, null, null, 0.0, p, false, true);
        assertFalse(Arrays.equals(keep, flatFloat(next[3])),
                "the next training call must draw from the advanced generator, not repeat the mask");

        long nodeIdle = Nd4j.getRandom().nodeState();
        execDpa(q, v, k, null, null, null, 0.0, p, false, false);
        execDpa(q, v, k, null, null, null, 0.0, 0.0, false, true);
        assertEquals(nodeIdle, Nd4j.getRandom().nodeState(),
                "inference or p=0 consumes no random numbers and must leave the framework generator untouched");
    }

    /** helpers/dropout.h DROPOUT_ROOT_SEED. */
    private static final long DROPOUT_ROOT_SEED = 3019L;

    /**
     * graph::RandomGenerator(root, node).relativeT&lt;float&gt;(index): Philox4x32-10
     * (RandomGenerator::philoxBlock) via {@link PhiloxReference}. A node seed of 0 maps to the
     * constructor default 1298567341.
     */
    private static float relativeFloat(long root, long node, long index) {
        long effectiveNode = node == 0L ? 1298567341L : node;
        return PhiloxReference.uniformFloat(root, effectiveNode, index);
    }

    /** graph::RandomGenerator::rewindH(steps) applied to a node state. */
    private static long rewound(long node, long steps) {
        int s0 = (int) node;
        int s1 = (int) (node >>> 32);
        s1 ^= s0;
        int v0 = Integer.rotateLeft(s0, 26) ^ s1 ^ (s1 << 9);
        int v1 = Integer.rotateLeft(s1, 13);
        long advanced = (v0 & 0xFFFFFFFFL) | ((long) v1 << 32);
        return advanced ^ (steps ^ 0xdeadbeefL);
    }

    // ─────────────────────────────────────────────────────────────────────────────
    // Additive bias together with masks, causal and dropout
    // ─────────────────────────────────────────────────────────────────────────────

    /**
     * Bias + value mask (+ query mask): the bias is added to the logits, the mask excludes keys on
     * top of it (-inf, score 0), a batch whose every key is masked yields zeros, and the query mask
     * scales only the output rows (the returned weights are not scaled by it).
     */
    @Test
    @DisplayName("Bias with value and query masks matches the reference")
    public void testBiasWithValueMask() {
        int batch = 2, seqQ = 3, seqKV = 5, heads = 2, dim = 4;
        Nd4j.getRandom().setSeed(1701L);
        INDArray q = Nd4j.randn(DataType.FLOAT, batch, seqQ, heads, dim).muli(0.5);
        INDArray k = Nd4j.randn(DataType.FLOAT, batch, seqKV, heads, dim).muli(0.5);
        INDArray v = Nd4j.randn(DataType.FLOAT, batch, seqKV, heads, dim).muli(0.5);
        INDArray bias = Nd4j.randn(DataType.FLOAT, batch, 1, seqQ, seqKV).muli(0.7);
        // batch 0 masks keys 1 and 3; batch 1 masks every key (fully masked rows).
        INDArray vMask = keyKeepMask(batch, seqKV, new int[][]{{1, 3}, {0, 1, 2, 3, 4}});
        INDArray qMask = Nd4j.ones(DataType.FLOAT, batch, seqQ);
        qMask.putScalar(new long[]{0, 1}, 0.0);

        INDArray[] actual = execDpa(q, v, k, qMask, vMask, bias, 0.0, 0.0, false, false);
        Problem pr = new Problem(q, k, v);
        Reference expected = pr.forward(denseBias(bias, pr), flat(vMask), false, scaleOf(dim), null, 0.0, flat(qMask));
        assertReference(pr, expected, actual, FLOAT_TOLERANCE, "bias + masks");
        assertAllZero(actual[0].get(NDArrayIndex.point(1)), "fully masked batch output");
        assertAllZero(actual[1].get(NDArrayIndex.point(1)), "fully masked batch weights");
    }

    /** Bias + value mask + right-aligned causal with seqQ &lt; seqKV, including a fully excluded row. */
    @Test
    @DisplayName("Bias with value mask and right-aligned causal matches the reference")
    public void testBiasWithValueMaskAndRightAlignedCausal() {
        int batch = 2, seqQ = 3, seqKV = 5, heads = 2, dim = 4;
        Nd4j.getRandom().setSeed(1702L);
        INDArray q = Nd4j.randn(DataType.FLOAT, batch, seqQ, heads, dim).muli(0.5);
        INDArray k = Nd4j.randn(DataType.FLOAT, batch, seqKV, heads, dim).muli(0.5);
        INDArray v = Nd4j.randn(DataType.FLOAT, batch, seqKV, heads, dim).muli(0.5);
        INDArray bias = Nd4j.randn(DataType.FLOAT, batch, 1, seqQ, seqKV).muli(0.7);
        // Row r sees keys t <= r + 2. Batch 1 masks keys 0..2, so its row 0 is fully excluded while
        // rows 1 and 2 still see keys 3 / 3-4.
        INDArray vMask = keyKeepMask(batch, seqKV, new int[][]{{4}, {0, 1, 2}});

        INDArray[] actual = execDpa(q, v, k, null, vMask, bias, 0.0, 0.0, true, false);
        Problem pr = new Problem(q, k, v);
        Reference expected = pr.forward(denseBias(bias, pr), flat(vMask), true, scaleOf(dim), null, 0.0, null);
        assertReference(pr, expected, actual, FLOAT_TOLERANCE, "bias + mask + causal");
        INDArray row0 = actual[1].get(NDArrayIndex.point(1), NDArrayIndex.all(), NDArrayIndex.point(0),
                NDArrayIndex.all());
        assertAllZero(row0, "fully excluded causal row weights");
    }

    /**
     * Bias + training dropout, with and without a value mask: logits carry the bias, the weights are
     * P * M / (1 - p) with the returned mask M and the output is those weights times V.
     */
    @Test
    @DisplayName("Bias with training dropout (and value mask) matches the reference with the returned mask")
    public void testBiasWithDropout() {
        int batch = 2, seqQ = 4, seqKV = 6, heads = 2, dim = 4;
        double p = 0.25;
        Nd4j.getRandom().setSeed(1703L);
        INDArray q = Nd4j.randn(DataType.FLOAT, batch, seqQ, heads, dim).muli(0.5);
        INDArray k = Nd4j.randn(DataType.FLOAT, batch, seqKV, heads, dim).muli(0.5);
        INDArray v = Nd4j.randn(DataType.FLOAT, batch, seqKV, heads, dim).muli(0.5);
        INDArray bias = Nd4j.randn(DataType.FLOAT, batch, 1, seqQ, seqKV).muli(0.7);
        Problem pr = new Problem(q, k, v);
        for (INDArray vMask : new INDArray[]{null, keyKeepMask(batch, seqKV, new int[][]{{2}, {0, 5}})}) {
            for (boolean causal : new boolean[]{false, true}) {
                String label = "bias + dropout" + (vMask == null ? "" : " + mask") + (causal ? " + causal" : "");
                INDArray[] actual = execDpa(q, v, k, null, vMask, bias, 0.0, p, causal, true);
                assertEquals(4, actual.length, label + " output count");
                assertNoNaN(actual, label);
                Reference expected = pr.forward(denseBias(bias, pr), vMask == null ? null : flat(vMask), causal,
                        scaleOf(dim), flat(actual[3]), p, null);
                assertReference(pr, expected, actual, FLOAT_TOLERANCE, label);
            }
        }
    }

    /** Rank-3 [batch, seq, features] with a rank-3 [batch, seqQ, seqKV] bias and a value mask. */
    @Test
    @DisplayName("Rank-3 bias with value mask and causal matches the reference")
    public void testRank3BiasWithValueMask() {
        int batch = 2, seqQ = 3, seqKV = 5, dim = 8;
        Nd4j.getRandom().setSeed(1704L);
        INDArray q = Nd4j.randn(DataType.FLOAT, batch, seqQ, dim).muli(0.5);
        INDArray k = Nd4j.randn(DataType.FLOAT, batch, seqKV, dim).muli(0.5);
        INDArray v = Nd4j.randn(DataType.FLOAT, batch, seqKV, dim).muli(0.5);
        INDArray bias = Nd4j.randn(DataType.FLOAT, batch, seqQ, seqKV).muli(0.7);
        INDArray vMask = keyKeepMask(batch, seqKV, new int[][]{{0}, {3}});

        INDArray[] actual = execDpa(q, v, k, null, vMask, bias, 0.0, 0.0, true, false);
        Problem pr = new Problem(q.reshape(batch, seqQ, 1, dim), k.reshape(batch, seqKV, 1, dim),
                v.reshape(batch, seqKV, 1, dim));
        Reference expected = pr.forward(denseBias(bias.reshape(batch, 1, seqQ, seqKV), pr), flat(vMask), true,
                scaleOf(dim), null, 0.0, null);
        INDArray[] actual4 = {
                actual[0].reshape(batch, seqQ, 1, dim),
                actual[1].reshape(batch, 1, seqQ, seqKV),
                actual[2].reshape(batch, 1, seqQ, seqKV)};
        assertReference(pr, expected, actual4, FLOAT_TOLERANCE, "rank-3 bias + mask + causal");
    }

    // ─────────────────────────────────────────────────────────────────────────────
    // dot_product_attention_v2_bp
    // ─────────────────────────────────────────────────────────────────────────────

    /**
     * SameDiff gradient checks of dot_product_attention_v2 (finite differences of the forward):
     * right-aligned causal (seqQ &lt; seqKV) with a value mask and a bias; a value mask that excludes
     * a whole batch (fully masked rows); rank 3 causal with a value mask; GQA with a mask.
     */
    @Test
    @DisplayName("dot_product_attention_v2 backward passes gradient checks with causal, masks and bias")
    public void testDpaV2BackwardGradientChecks() {
        // Right-aligned causal + value mask + bias.
        gradCheckDpa(new long[]{2, 2, 2, 4}, new long[]{2, 5, 2, 4},
                keyKeepMaskD(2, 5, new int[][]{{3}, {0, 1}}), true, true, "causal right-aligned + mask + bias");
        // Fully masked batch 1, non-causal.
        gradCheckDpa(new long[]{2, 3, 2, 4}, new long[]{2, 4, 2, 4},
                keyKeepMaskD(2, 4, new int[][]{{2}, {0, 1, 2, 3}}), false, false, "fully masked batch");
        // GQA (4 query heads over 2 kv heads), causal + mask.
        gradCheckDpa(new long[]{1, 3, 4, 4}, new long[]{1, 5, 2, 4},
                keyKeepMaskD(1, 5, new int[][]{{1}}), true, false, "GQA causal + mask");
        // Rank 3, causal + mask.
        gradCheckDpa(new long[]{2, 3, 4}, new long[]{2, 5, 4},
                keyKeepMaskD(2, 5, new int[][]{{4}, {0, 2}}), true, false, "rank-3 causal + mask");
    }

    private static void gradCheckDpa(long[] qShape, long[] kvShape, INDArray vMask, boolean causal, boolean withBias,
                                     String label) {
        Nd4j.getRandom().setSeed(label.hashCode());
        SameDiff sd = SameDiff.create();
        SDVariable q = sd.var("q", Nd4j.randn(DataType.DOUBLE, qShape).muli(0.5));
        SDVariable k = sd.var("k", Nd4j.randn(DataType.DOUBLE, kvShape).muli(0.5));
        SDVariable v = sd.var("v", Nd4j.randn(DataType.DOUBLE, kvShape).muli(0.5));
        SDVariable mask = sd.constant("vMask", vMask);
        SDVariable bias = null;
        if (withBias) {
            bias = sd.constant("bias", Nd4j.randn(DataType.DOUBLE, qShape[0], 1, qShape[1], kvShape[1]).muli(0.5));
        }
        SDVariable attention = new DotProductAttentionV2(sd, q, v, k, null, mask, null, null, null, bias,
                0.0, 0.0, causal, true).outputVariables()[0];
        // The output has the query's shape (value dim == query dim here).
        SDVariable weights = sd.constant("lossWeights", Nd4j.randn(DataType.DOUBLE, qShape));
        SDVariable loss = attention.mul(weights).sum("loss");
        loss.markAsLoss();

        String err = validateInDouble(new TestCase(sd)
                .gradientCheck(true)
                .gradCheckMaxRelativeError(1e-3)
                .gradCheckMinAbsError(1e-5));
        assertNull(err, label + " gradient check failed: " + err);

        Map<String, INDArray> grads = sd.calculateGradients(null, "q", "k", "v");
        for (String name : new String[]{"q", "k", "v"}) {
            assertFalse(grads.get(name).isNaN().any(), label + " d" + name + " contains NaN");
        }
        double[] keepFlags = flat(vMask);
        int seqKV = (int) kvShape[1];
        for (int b = 0; b < qShape[0]; b++) {
            boolean allMasked = true;
            for (int t = 0; t < seqKV; t++) allMasked &= keepFlags[b * seqKV + t] == 0.0;
            if (!allMasked) continue;
            for (String name : new String[]{"q", "k", "v"}) {
                assertAllZero(grads.get(name).get(NDArrayIndex.point(b)), label + " fully masked batch " + b + " d" + name);
            }
        }
    }

    /**
     * dot_product_attention_v2_bp executed directly on the forward's outputs, against the reference
     * gradient: training dropout (the forward's keep mask), GQA, right-aligned causal, value mask with
     * a fully masked batch, bias (carried by the forward logits). Without the logits input the bp
     * recomputes them from Q K^T, the value mask and the causal mask and must agree (no bias).
     */
    @Test
    @DisplayName("dot_product_attention_v2_bp matches the reference with dropout, GQA, causal and masks")
    public void testDpaV2BackwardMatchesReference() {
        int batch = 2, seqQ = 3, seqKV = 5, heads = 4, kvHeads = 2, dim = 4;
        Nd4j.getRandom().setSeed(2718L);
        INDArray q = Nd4j.randn(DataType.DOUBLE, batch, seqQ, heads, dim).muli(0.5);
        INDArray k = Nd4j.randn(DataType.DOUBLE, batch, seqKV, kvHeads, dim).muli(0.5);
        INDArray v = Nd4j.randn(DataType.DOUBLE, batch, seqKV, kvHeads, dim).muli(0.5);
        INDArray eps = Nd4j.randn(DataType.DOUBLE, batch, seqQ, heads, dim);
        INDArray bias = Nd4j.randn(DataType.DOUBLE, batch, 1, seqQ, seqKV).muli(0.5);
        INDArray vMask = keyKeepMaskD(batch, seqKV, new int[][]{{1}, {0, 1, 2, 3, 4}});
        Problem pr = new Problem(q, k, v);
        double scale = scaleOf(dim);

        for (double p : new double[]{0.0, 0.3}) {
            for (boolean causal : new boolean[]{false, true}) {
                for (boolean withBias : new boolean[]{false, true}) {
                    String label = "p=" + p + (causal ? " causal" : "") + (withBias ? " bias" : "");
                    INDArray[] fwd = execDpa(q, v, k, null, vMask, withBias ? bias : null, 0.0, p, causal, true);
                    INDArray keep = p > 0.0 ? fwd[3] : Nd4j.empty(DataType.DOUBLE);
                    INDArray[] grads = execDpaBp(q, v, k, fwd, fwd[2], eps, keep, vMask, p, causal, true);
                    assertEquals(3, grads.length, label + " gradient count");

                    Reference ref = pr.forward(withBias ? denseBias(bias, pr) : null, flat(vMask), causal, scale,
                            p > 0.0 ? flat(keep) : null, p, null);
                    double[][] expected = pr.backward(ref.probs, p > 0.0 ? flat(keep) : null, p, flat(eps), scale);
                    // dot_product_attention_v2_bp outputs: dL/dq, dL/dv, dL/dk.
                    assertGradients(pr, expected, grads[0], grads[2], grads[1], DOUBLE_TOLERANCE, label);
                    for (int g = 0; g < 3; g++) {
                        assertAllZero(grads[g].get(NDArrayIndex.point(1)), label + " fully masked batch gradient " + g);
                    }

                    if (!withBias) {
                        INDArray[] recomputed = execDpaBp(q, v, k, fwd, Nd4j.empty(DataType.DOUBLE), eps, keep, vMask,
                                p, causal, true);
                        for (int g = 0; g < 3; g++) {
                            assertClose(grads[g], recomputed[g], DOUBLE_TOLERANCE,
                                    label + " recomputed-logits gradient " + g);
                        }
                    }
                }
            }
        }

        // Inference: p > 0 with training=false is no dropout - the all-ones mask is ignored.
        INDArray[] fwd = execDpa(q, v, k, null, vMask, null, 0.0, 0.3, true, false);
        INDArray[] grads = execDpaBp(q, v, k, fwd, fwd[2], eps, fwd[3], vMask, 0.3, true, false);
        Reference ref = pr.forward(null, flat(vMask), true, scale, null, 0.0, null);
        double[][] expected = pr.backward(ref.probs, null, 0.0, flat(eps), scale);
        assertGradients(pr, expected, grads[0], grads[2], grads[1], DOUBLE_TOLERANCE, "inference p=0.3");
    }

    /**
     * dot_product_attention_v2_bp with the forward's bias as input 10 returns dL/dBias as output 3:
     * dL/dlogits = P * (dP - rowsum(dP * P)) summed over the bias's broadcast dimensions, in the
     * bias's own shape. Covered: rank 4 per batch, per head and full; the ONNX [..., seqKV, seqQ]
     * layout (rank 4 and rank 2); rank 3; rank 2; a key dim wider than seqKV (the unread entries get
     * zero gradient); with and without training dropout, causal, a value mask; the recomputed-logits
     * path (empty input 5) agrees; at p = 0 every dBias entry equals central finite differences of
     * the forward.
     */
    @Test
    @DisplayName("dot_product_attention_v2_bp returns dL/dBias for every bias layout")
    public void testDpaV2BackwardBiasGradient() {
        int batch = 2, seqQ = 3, seqKV = 5, heads = 4, kvHeads = 2, dim = 4;
        Nd4j.getRandom().setSeed(16180L);
        INDArray q = Nd4j.randn(DataType.DOUBLE, batch, seqQ, heads, dim).muli(0.5);
        INDArray k = Nd4j.randn(DataType.DOUBLE, batch, seqKV, kvHeads, dim).muli(0.5);
        INDArray v = Nd4j.randn(DataType.DOUBLE, batch, seqKV, kvHeads, dim).muli(0.5);
        INDArray eps = Nd4j.randn(DataType.DOUBLE, batch, seqQ, heads, dim);
        INDArray vMask = keyKeepMaskD(batch, seqKV, new int[][]{{1}, {0, 3}});
        Problem pr = new Problem(q, k, v);
        double scale = scaleOf(dim);
        long[][] biasShapes = {
                {batch, 1, seqQ, seqKV},      // per batch
                {1, heads, 1, seqKV},         // per head, broadcast over batch and query
                {batch, heads, seqQ, seqKV},  // full
                {batch, 1, seqKV, seqQ},      // ONNX [..., seqKV, seqQ]
                {batch, seqQ, seqKV},         // rank 3
                {seqQ, seqKV},                // rank 2
                {seqKV, seqQ},                // rank 2 ONNX
                {1, 1, seqQ, seqKV + 2}};     // key dim wider than seqKV

        for (long[] biasShape : biasShapes) {
            INDArray bias = Nd4j.randn(DataType.DOUBLE, biasShape).muli(0.5);
            double[] dense = denseBiasAny(bias, pr);
            for (double p : new double[]{0.0, 0.3}) {
                for (boolean causal : new boolean[]{false, true}) {
                    for (INDArray mask : new INDArray[]{null, vMask}) {
                        String label = "bias " + Arrays.toString(biasShape) + " p=" + p
                                + (causal ? " causal" : "") + (mask == null ? "" : " mask");
                        INDArray[] fwd = execDpa(q, v, k, null, mask, bias, 0.0, p, causal, true);
                        INDArray keep = p > 0.0 ? fwd[3] : Nd4j.empty(DataType.DOUBLE);
                        double[] keepFlat = p > 0.0 ? flat(keep) : null;
                        Reference ref = pr.forward(dense, mask == null ? null : flat(mask), causal, scale, keepFlat, p,
                                null);
                        assertReference(pr, ref, fwd, DOUBLE_TOLERANCE, label + " forward");

                        INDArray[] grads = execDpaBp(q, v, k, fwd, fwd[2], eps, keep, mask, p, causal, true, bias);
                        assertEquals(4, grads.length, label + " gradient count");
                        assertArrayEquals(biasShape, grads[3].shape(), label + " dBias shape");
                        assertEquals(DataType.DOUBLE, grads[3].dataType(), label + " dBias dtype");
                        double[][] expected = pr.backward(ref.probs, keepFlat, p, flat(eps), scale);
                        assertGradients(pr, expected, grads[0], grads[2], grads[1], DOUBLE_TOLERANCE, label);
                        INDArray expectedBias = reduceToBias(pr.dLogits(ref.probs, keepFlat, p, flat(eps)), pr,
                                biasShape);
                        assertClose(expectedBias, grads[3], DOUBLE_TOLERANCE, label + " dBias");

                        INDArray[] recomputed = execDpaBp(q, v, k, fwd, Nd4j.empty(DataType.DOUBLE), eps, keep, mask,
                                p, causal, true, bias);
                        assertEquals(4, recomputed.length, label + " recomputed gradient count");
                        for (int g = 0; g < 4; g++) {
                            assertClose(grads[g], recomputed[g], DOUBLE_TOLERANCE,
                                    label + " recomputed-logits gradient " + g);
                        }

                        if (p == 0.0) {
                            INDArray numeric = numericBiasGradient(q, v, k, mask, bias, eps, causal);
                            assertClose(numeric, grads[3], FINITE_DIFFERENCE_TOLERANCE,
                                    label + " finite-difference dBias");
                        }
                    }
                }
            }
        }
    }

    /**
     * SameDiff differentiates a trainable bias through DotProductAttentionV2.doDiff (bias as input 5,
     * bp output 3): gradient checks with a per-batch bias plus causal and value mask, a rank-2 bias,
     * and an ONNX-layout bias; the masks (constants) receive no gradient.
     */
    @Test
    @DisplayName("SameDiff gradient of a trainable attention bias passes gradient checks")
    public void testDpaV2SameDiffBiasGradient() {
        gradCheckTrainableBias(new long[]{2, 2, 2, 4}, new long[]{2, 5, 2, 4}, new long[]{2, 1, 2, 5},
                keyKeepMaskD(2, 5, new int[][]{{3}, {0, 1}}), true, "per-batch bias causal + mask");
        gradCheckTrainableBias(new long[]{2, 3, 2, 4}, new long[]{2, 4, 2, 4}, new long[]{3, 4},
                null, false, "rank-2 bias");
        gradCheckTrainableBias(new long[]{1, 2, 2, 4}, new long[]{1, 5, 2, 4}, new long[]{1, 1, 5, 2},
                keyKeepMaskD(1, 5, new int[][]{{2}}), false, "ONNX-layout bias + mask");
    }

    private static void gradCheckTrainableBias(long[] qShape, long[] kvShape, long[] biasShape, INDArray vMask,
                                               boolean causal, String label) {
        Nd4j.getRandom().setSeed(label.hashCode());
        SameDiff sd = SameDiff.create();
        SDVariable q = sd.var("q", Nd4j.randn(DataType.DOUBLE, qShape).muli(0.5));
        SDVariable k = sd.var("k", Nd4j.randn(DataType.DOUBLE, kvShape).muli(0.5));
        SDVariable v = sd.var("v", Nd4j.randn(DataType.DOUBLE, kvShape).muli(0.5));
        SDVariable bias = sd.var("bias", Nd4j.randn(DataType.DOUBLE, biasShape).muli(0.5));
        SDVariable mask = vMask == null ? null : sd.constant("vMask", vMask);
        SDVariable attention = new DotProductAttentionV2(sd, q, v, k, null, mask, null, null, null, bias,
                0.0, 0.0, causal, true).outputVariables()[0];
        SDVariable weights = sd.constant("lossWeights", Nd4j.randn(DataType.DOUBLE, qShape));
        SDVariable loss = attention.mul(weights).sum("loss");
        loss.markAsLoss();

        String err = validateInDouble(new TestCase(sd)
                .gradientCheck(true)
                .gradCheckMaxRelativeError(1e-3)
                .gradCheckMinAbsError(1e-5));
        assertNull(err, label + " gradient check failed: " + err);

        Map<String, INDArray> grads = sd.calculateGradients(null, "q", "k", "v", "bias");
        assertArrayEquals(biasShape, grads.get("bias").shape(), label + " dBias shape");
        assertFalse(grads.get("bias").isNaN().any(), label + " dBias contains NaN");
        if (mask != null) {
            assertFalse(sd.getVariable("vMask").hasGradient(), label + " a constant mask must not get a gradient");
        }
    }

    /** Central finite differences of L = sum(dot_product_attention_v2(...)[0] * eps) w.r.t. the bias. */
    private static INDArray numericBiasGradient(INDArray q, INDArray v, INDArray k, INDArray vMask, INDArray bias,
                                                INDArray eps, boolean causal) {
        INDArray x = bias.dup();
        INDArray gradient = Nd4j.zeros(DataType.DOUBLE, x.shape());
        double h = 1e-6;
        for (long i = 0; i < x.length(); i++) {
            double original = x.getDouble(i);
            x.putScalar(i, original + h);
            double plus = execDpa(q, v, k, null, vMask, x, 0.0, 0.0, causal, true)[0].mul(eps).sumNumber()
                    .doubleValue();
            x.putScalar(i, original - h);
            double minus = execDpa(q, v, k, null, vMask, x, 0.0, 0.0, causal, true)[0].mul(eps).sumNumber()
                    .doubleValue();
            x.putScalar(i, original);
            gradient.putScalar(i, (plus - minus) / (2 * h));
        }
        return gradient;
    }

    // ─────────────────────────────────────────────────────────────────────────────
    // flash_attention_bp / grouped_query_attention_bp
    // ─────────────────────────────────────────────────────────────────────────────

    /**
     * flash_attention_bp (rank 4 and rank 3, causal right-aligned with seqQ &lt; seqKV and
     * non-causal): equals the reference gradient and central finite differences of flash_attention.
     */
    @Test
    @DisplayName("flash_attention_bp matches the reference and finite differences")
    public void testFlashAttentionBackward() {
        Nd4j.getRandom().setSeed(31415L);
        int batch = 2, seqQ = 3, seqKV = 5, heads = 2, dim = 4;
        INDArray q4 = Nd4j.randn(DataType.DOUBLE, batch, seqQ, heads, dim).muli(0.5);
        INDArray k4 = Nd4j.randn(DataType.DOUBLE, batch, seqKV, heads, dim).muli(0.5);
        INDArray v4 = Nd4j.randn(DataType.DOUBLE, batch, seqKV, heads, dim).muli(0.5);
        INDArray eps4 = Nd4j.randn(DataType.DOUBLE, batch, seqQ, heads, dim);
        for (boolean causal : new boolean[]{true, false}) {
            checkFusedAttentionBackward("flash_attention", q4, k4, v4, eps4, causal, new long[0],
                    "flash rank-4" + (causal ? " causal" : ""));
        }

        INDArray q3 = Nd4j.randn(DataType.DOUBLE, batch, seqQ, dim).muli(0.5);
        INDArray k3 = Nd4j.randn(DataType.DOUBLE, batch, seqKV, dim).muli(0.5);
        INDArray v3 = Nd4j.randn(DataType.DOUBLE, batch, seqKV, dim).muli(0.5);
        INDArray eps3 = Nd4j.randn(DataType.DOUBLE, batch, seqQ, dim);
        for (boolean causal : new boolean[]{true, false}) {
            checkFusedAttentionBackward("flash_attention", q3, k3, v3, eps3, causal, new long[0],
                    "flash rank-3" + (causal ? " causal" : ""));
        }
    }

    /** grouped_query_attention_bp (4 query heads over 2 kv heads), causal right-aligned and not. */
    @Test
    @DisplayName("grouped_query_attention_bp matches the reference and finite differences")
    public void testGroupedQueryAttentionBackward() {
        Nd4j.getRandom().setSeed(27182L);
        int batch = 2, seqQ = 2, seqKV = 5, heads = 4, kvHeads = 2, dim = 4;
        INDArray q = Nd4j.randn(DataType.DOUBLE, batch, seqQ, heads, dim).muli(0.5);
        INDArray k = Nd4j.randn(DataType.DOUBLE, batch, seqKV, kvHeads, dim).muli(0.5);
        INDArray v = Nd4j.randn(DataType.DOUBLE, batch, seqKV, kvHeads, dim).muli(0.5);
        INDArray eps = Nd4j.randn(DataType.DOUBLE, batch, seqQ, heads, dim);
        for (boolean causal : new boolean[]{true, false}) {
            checkFusedAttentionBackward("grouped_query_attention", q, k, v, eps, causal, new long[]{heads, kvHeads},
                    "gqa" + (causal ? " causal" : ""));
            // Head counts taken from the shapes when the iArgs are absent.
            checkFusedAttentionBackward("grouped_query_attention", q, k, v, eps, causal, new long[0],
                    "gqa no iArgs" + (causal ? " causal" : ""));
        }
    }

    /**
     * {@code <op>_bp} (outputs dQ, dK, dV) against the double reference gradient and against central
     * finite differences of {@code <op>} for L = sum(output * eps); the forward also matches the
     * reference.
     */
    private static void checkFusedAttentionBackward(String op, INDArray q, INDArray k, INDArray v, INDArray eps,
                                                    boolean causal, long[] iArgs, String label) {
        boolean rank3 = q.rank() == 3;
        INDArray q4 = rank3 ? q.reshape(q.size(0), q.size(1), 1, q.size(2)) : q;
        INDArray k4 = rank3 ? k.reshape(k.size(0), k.size(1), 1, k.size(2)) : k;
        INDArray v4 = rank3 ? v.reshape(v.size(0), v.size(1), 1, v.size(2)) : v;
        INDArray eps4 = rank3 ? eps.reshape(eps.size(0), eps.size(1), 1, eps.size(2)) : eps;
        Problem pr = new Problem(q4, k4, v4);
        double scale = scaleOf(pr.dim);
        Reference ref = pr.forward(null, null, causal, scale, null, 0.0, null);

        INDArray out = execFused(op, new INDArray[]{q, k, v}, causal, iArgs)[0];
        assertClose(Nd4j.create(ref.out, q4.shape(), DataType.DOUBLE).reshape(q.shape()), out, DOUBLE_TOLERANCE,
                label + " forward output");

        INDArray[] grads = execFused(op + "_bp", new INDArray[]{q, k, v, eps}, causal, iArgs);
        assertEquals(3, grads.length, label + " gradient count");
        for (int g = 0; g < 3; g++) assertFalse(grads[g].isNaN().any(), label + " gradient " + g + " NaN");
        double[][] expected = pr.backward(ref.probs, null, 0.0, flat(eps4), scale);
        INDArray dq = rank3 ? grads[0].reshape(q4.shape()) : grads[0];
        INDArray dk = rank3 ? grads[1].reshape(k4.shape()) : grads[1];
        INDArray dv = rank3 ? grads[2].reshape(v4.shape()) : grads[2];
        assertGradients(pr, expected, dq, dk, dv, DOUBLE_TOLERANCE, label);

        INDArray[] inputs = {q.dup(), k.dup(), v.dup()};
        for (int which = 0; which < 3; which++) {
            INDArray numeric = numericGradient(op, inputs, which, eps, causal, iArgs);
            assertClose(numeric, grads[which], FINITE_DIFFERENCE_TOLERANCE,
                    label + " finite-difference gradient " + "qkv".charAt(which));
        }
    }

    private static INDArray numericGradient(String op, INDArray[] inputs, int which, INDArray eps, boolean causal,
                                            long[] iArgs) {
        INDArray x = inputs[which];
        INDArray gradient = Nd4j.zeros(DataType.DOUBLE, x.shape());
        double h = 1e-6;
        for (long i = 0; i < x.length(); i++) {
            double original = x.getDouble(i);
            x.putScalar(i, original + h);
            double plus = execFused(op, inputs, causal, iArgs)[0].mul(eps).sumNumber().doubleValue();
            x.putScalar(i, original - h);
            double minus = execFused(op, inputs, causal, iArgs)[0].mul(eps).sumNumber().doubleValue();
            x.putScalar(i, original);
            gradient.putScalar(i, (plus - minus) / (2 * h));
        }
        return gradient;
    }

    // ─────────────────────────────────────────────────────────────────────────────
    // Op execution helpers
    // ─────────────────────────────────────────────────────────────────────────────

    /** Eager dot_product_attention_v2 without KV cache; absent masks are passed as empty arrays. */
    private static INDArray[] execDpa(INDArray q, INDArray v, INDArray k, INDArray qMask, INDArray vMask,
                                      INDArray bias, double scale, double p, boolean causal, boolean training) {
        DataType dt = q.dataType();
        INDArray qm = qMask == null ? Nd4j.empty(dt) : qMask;
        INDArray vm = vMask == null ? Nd4j.empty(dt) : vMask;
        if (bias == null) {
            return Nd4j.exec(new DotProductAttentionV2(q, v, k, qm, vm, scale, p, causal, training));
        }
        return Nd4j.exec(new DotProductAttentionV2(q, v, k, qm, vm, bias, scale, p, causal, training));
    }

    /** Eager in-place KV decode (fresh cache copies per call). */
    private static INDArray[] execInPlace(INDArray q, INDArray k, INDArray v, INDArray vMask, INDArray keyCache,
                                          INDArray valueCache, long position, double p, boolean training) {
        DataType dt = q.dataType();
        return Nd4j.exec(new DotProductAttentionV2(
                q, v, k, Nd4j.empty(dt), vMask == null ? Nd4j.empty(dt) : vMask,
                keyCache.dup(), valueCache.dup(), Nd4j.scalar(DataType.INT64, position), null,
                0.0, p, false, training));
    }

    /**
     * dot_product_attention_v2_bp inputs: 0 q, 1 v, 2 k, 3 output, 4 weights, 5 logits, 6 eps,
     * 7 keep mask, 8 query mask, 9 value mask; T {scale, p}; B {causal, training}.
     */
    private static INDArray[] execDpaBp(INDArray q, INDArray v, INDArray k, INDArray[] fwd, INDArray logits,
                                        INDArray eps, INDArray keep, INDArray vMask, double p, boolean causal,
                                        boolean training) {
        return execDpaBp(q, v, k, fwd, logits, eps, keep, vMask, p, causal, training, null);
    }

    /** As above; a non-null {@code bias} is input 10 and the op then returns dL/dBias as output 3. */
    private static INDArray[] execDpaBp(INDArray q, INDArray v, INDArray k, INDArray[] fwd, INDArray logits,
                                        INDArray eps, INDArray keep, INDArray vMask, double p, boolean causal,
                                        boolean training, INDArray bias) {
        DynamicCustomOp.DynamicCustomOpsBuilder builder = DynamicCustomOp.builder("dot_product_attention_v2_bp")
                .addInputs(q, v, k, fwd[0], fwd[1], logits, eps, keep, Nd4j.empty(q.dataType()),
                        vMask == null ? Nd4j.empty(q.dataType()) : vMask)
                .addFloatingPointArguments(0.0, p)
                .addBooleanArguments(causal, training);
        if (bias != null) builder.addInputs(bias);
        return Nd4j.exec(builder.build());
    }

    /** flash_attention / grouped_query_attention (+ _bp): T {scale = auto}, B {causal}, I {heads, kvHeads}. */
    private static INDArray[] execFused(String op, INDArray[] inputs, boolean causal, long[] iArgs) {
        DynamicCustomOp.DynamicCustomOpsBuilder builder = DynamicCustomOp.builder(op)
                .addInputs(inputs)
                .addFloatingPointArguments(0.0)
                .addBooleanArguments(causal);
        if (iArgs.length > 0) builder.addIntegerArguments(iArgs);
        return Nd4j.exec(builder.build());
    }

    // ─────────────────────────────────────────────────────────────────────────────
    // Double-precision reference
    // ─────────────────────────────────────────────────────────────────────────────

    private static final class Reference {
        double[] out;      // [b, seqQ, heads, valueDim]
        double[] weights;  // returned weights [b, heads, seqQ, seqKV]
        double[] logits;   // [b, heads, seqQ, seqKV]
        double[] probs;    // undropped softmax P [b, heads, seqQ, seqKV]
    }

    /** BSHD problem dimensions and double copies of Q/K/V. */
    private static final class Problem {
        final int batch, seqQ, seqKV, heads, kvHeads, dim, valueDim;
        final double[] q, k, v;

        Problem(INDArray query, INDArray key, INDArray value) {
            batch = (int) query.size(0);
            seqQ = (int) query.size(1);
            heads = (int) query.size(2);
            dim = (int) query.size(3);
            seqKV = (int) key.size(1);
            kvHeads = (int) key.size(2);
            valueDim = (int) value.size(3);
            q = flat(query);
            k = flat(key);
            v = flat(value);
        }

        int qi(int b, int r, int h, int d) { return ((b * seqQ + r) * heads + h) * dim + d; }
        int ki(int b, int t, int g, int d) { return ((b * seqKV + t) * kvHeads + g) * dim + d; }
        int vi(int b, int t, int g, int d) { return ((b * seqKV + t) * kvHeads + g) * valueDim + d; }
        int oi(int b, int r, int h, int d) { return ((b * seqQ + r) * heads + h) * valueDim + d; }
        int si(int b, int h, int r, int t) { return ((b * heads + h) * seqQ + r) * seqKV + t; }

        /**
         * @param bias    dense [b, heads, seqQ, seqKV] additive bias or null
         * @param keyKeep [b, seqKV] value mask (0 = excluded) or null
         * @param keep    dense binary keep mask [b, heads, seqQ, seqKV] (training dropout) or null
         * @param qMask   [b, seqQ] query mask scaling the output rows (not the returned weights), or null
         */
        Reference forward(double[] bias, double[] keyKeep, boolean causal, double scale, double[] keep, double p,
                          double[] qMask) {
            Reference ref = new Reference();
            int scores = batch * heads * seqQ * seqKV;
            ref.out = new double[batch * seqQ * heads * valueDim];
            ref.weights = new double[scores];
            ref.logits = new double[scores];
            ref.probs = new double[scores];
            double keptScale = keep == null ? 1.0 : (p < 1.0 ? 1.0 / (1.0 - p) : 0.0);
            int offset = Math.max(seqKV - seqQ, 0);
            int headsPerKv = heads / kvHeads;
            for (int b = 0; b < batch; b++) {
                for (int h = 0; h < heads; h++) {
                    int g = h / headsPerKv;
                    for (int r = 0; r < seqQ; r++) {
                        double max = Double.NEGATIVE_INFINITY;
                        for (int t = 0; t < seqKV; t++) {
                            boolean excluded = (keyKeep != null && keyKeep[b * seqKV + t] == 0.0)
                                    || (causal && t > r + offset);
                            double logit = Double.NEGATIVE_INFINITY;
                            if (!excluded) {
                                double dot = 0;
                                for (int d = 0; d < dim; d++) dot += q[qi(b, r, h, d)] * k[ki(b, t, g, d)];
                                logit = dot * scale + (bias == null ? 0.0 : bias[si(b, h, r, t)]);
                            }
                            ref.logits[si(b, h, r, t)] = logit;
                            max = Math.max(max, logit);
                        }
                        double sum = 0;
                        for (int t = 0; t < seqKV; t++) {
                            double l = ref.logits[si(b, h, r, t)];
                            double e = l == Double.NEGATIVE_INFINITY ? 0.0 : Math.exp(l - max);
                            ref.probs[si(b, h, r, t)] = e;
                            sum += e;
                        }
                        double inv = sum > 0 ? 1.0 / sum : 0.0;
                        // qMask contract (R/Keras, ADR 0129:114-116): out = (dropout(W) @ V) * queryMask;
                        // the returned weights (W, output 1) are NOT scaled by the query mask.
                        double rowMask = qMask == null ? 1.0 : qMask[b * seqQ + r];
                        for (int t = 0; t < seqKV; t++) {
                            int s = si(b, h, r, t);
                            ref.probs[s] *= inv;
                            double dropped = ref.probs[s] * (keep == null ? 1.0 : keep[s] * keptScale);
                            ref.weights[s] = dropped;
                            for (int d = 0; d < valueDim; d++) {
                                ref.out[oi(b, r, h, d)] += dropped * rowMask * v[vi(b, t, g, d)];
                            }
                        }
                    }
                }
            }
            return ref;
        }

        /** {dQ, dK, dV} of L = sum(output * eps) for the forward with probabilities {@code probs}. */
        double[][] backward(double[] probs, double[] keep, double p, double[] eps, double scale) {
            double[] dq = new double[q.length];
            double[] dk = new double[k.length];
            double[] dv = new double[v.length];
            double keptScale = keep == null ? 1.0 : (p < 1.0 ? 1.0 / (1.0 - p) : 0.0);
            int headsPerKv = heads / kvHeads;
            double[] dP = new double[seqKV];
            for (int b = 0; b < batch; b++) {
                for (int h = 0; h < heads; h++) {
                    int g = h / headsPerKv;
                    for (int r = 0; r < seqQ; r++) {
                        double rowSum = 0;
                        for (int t = 0; t < seqKV; t++) {
                            int s = si(b, h, r, t);
                            double m = keep == null ? 1.0 : keep[s] * keptScale;
                            double dot = 0;
                            for (int d = 0; d < valueDim; d++) {
                                dv[vi(b, t, g, d)] += probs[s] * m * eps[oi(b, r, h, d)];
                                dot += eps[oi(b, r, h, d)] * v[vi(b, t, g, d)];
                            }
                            dP[t] = dot * m;
                            rowSum += dP[t] * probs[s];
                        }
                        for (int t = 0; t < seqKV; t++) {
                            double dS = probs[si(b, h, r, t)] * (dP[t] - rowSum) * scale;
                            for (int d = 0; d < dim; d++) {
                                dq[qi(b, r, h, d)] += dS * k[ki(b, t, g, d)];
                                dk[ki(b, t, g, d)] += dS * q[qi(b, r, h, d)];
                            }
                        }
                    }
                }
            }
            return new double[][]{dq, dk, dv};
        }

        /** dL/dlogits [b, heads, seqQ, seqKV] = P * (dP - rowsum(dP * P)) of L = sum(output * eps). */
        double[] dLogits(double[] probs, double[] keep, double p, double[] eps) {
            double[] out = new double[probs.length];
            double keptScale = keep == null ? 1.0 : (p < 1.0 ? 1.0 / (1.0 - p) : 0.0);
            int headsPerKv = heads / kvHeads;
            double[] dP = new double[seqKV];
            for (int b = 0; b < batch; b++) {
                for (int h = 0; h < heads; h++) {
                    int g = h / headsPerKv;
                    for (int r = 0; r < seqQ; r++) {
                        double rowSum = 0;
                        for (int t = 0; t < seqKV; t++) {
                            int s = si(b, h, r, t);
                            double m = keep == null ? 1.0 : keep[s] * keptScale;
                            double dot = 0;
                            for (int d = 0; d < valueDim; d++) dot += eps[oi(b, r, h, d)] * v[vi(b, t, g, d)];
                            dP[t] = dot * m;
                            rowSum += dP[t] * probs[s];
                        }
                        for (int t = 0; t < seqKV; t++) {
                            int s = si(b, h, r, t);
                            out[s] = probs[s] * (dP[t] - rowSum);
                        }
                    }
                }
            }
            return out;
        }
    }

    /**
     * Flat c-order offset into a bias of shape {@code biasShape} read at [b, h, r, t], following the
     * forward's layout rules: rank 4 [b|1, h|1, r|1, t], rank 3 [b|1, r|1, t], rank 2 [r|1, t], rank 1
     * [t]; the ONNX [..., seqKV, seqQ] form (seqQ != seqKV) swaps the last two; size-1 dims broadcast.
     */
    private static int biasOffset(long[] biasShape, Problem pr, int b, int h, int r, int t) {
        int rank = biasShape.length;
        boolean flipped = rank >= 2 && pr.seqQ != pr.seqKV && biasShape[rank - 2] == pr.seqKV
                && biasShape[rank - 1] == pr.seqQ;
        int[] coords;
        if (rank == 4) coords = flipped ? new int[]{b, h, t, r} : new int[]{b, h, r, t};
        else if (rank == 3) coords = flipped ? new int[]{b, t, r} : new int[]{b, r, t};
        else if (rank == 2) coords = flipped ? new int[]{t, r} : new int[]{r, t};
        else if (rank == 1) coords = new int[]{t};
        else coords = new int[0];
        long offset = 0;
        for (int d = 0; d < rank; d++) offset = offset * biasShape[d] + (biasShape[d] == 1 ? 0 : coords[d]);
        return (int) offset;
    }

    /** Any supported bias layout expanded to dense [b, heads, seqQ, seqKV]. */
    private static double[] denseBiasAny(INDArray bias, Problem pr) {
        double[] values = flat(bias);
        long[] shape = bias.shape();
        double[] dense = new double[pr.batch * pr.heads * pr.seqQ * pr.seqKV];
        for (int b = 0; b < pr.batch; b++)
            for (int h = 0; h < pr.heads; h++)
                for (int r = 0; r < pr.seqQ; r++)
                    for (int t = 0; t < pr.seqKV; t++)
                        dense[pr.si(b, h, r, t)] = values[biasOffset(shape, pr, b, h, r, t)];
        return dense;
    }

    /** Dense [b, heads, seqQ, seqKV] gradient summed into a bias of shape {@code biasShape}. */
    private static INDArray reduceToBias(double[] dense, Problem pr, long[] biasShape) {
        long length = 1;
        for (long s : biasShape) length *= s;
        double[] out = new double[(int) length];
        for (int b = 0; b < pr.batch; b++)
            for (int h = 0; h < pr.heads; h++)
                for (int r = 0; r < pr.seqQ; r++)
                    for (int t = 0; t < pr.seqKV; t++)
                        out[biasOffset(biasShape, pr, b, h, r, t)] += dense[pr.si(b, h, r, t)];
        return Nd4j.create(out, biasShape, DataType.DOUBLE);
    }

    private static double scaleOf(int dim) {
        return 1.0 / Math.sqrt(dim);
    }

    /** A rank-4 [b|1, 1|heads, seqQ, seqKV] bias expanded to dense [b, heads, seqQ, seqKV]. */
    private static double[] denseBias(INDArray bias4, Problem pr) {
        double[] dense = new double[pr.batch * pr.heads * pr.seqQ * pr.seqKV];
        for (int b = 0; b < pr.batch; b++) {
            for (int h = 0; h < pr.heads; h++) {
                for (int r = 0; r < pr.seqQ; r++) {
                    for (int t = 0; t < pr.seqKV; t++) {
                        dense[pr.si(b, h, r, t)] = bias4.getDouble(
                                bias4.size(0) == 1 ? 0 : b, bias4.size(1) == 1 ? 0 : h,
                                bias4.size(2) == 1 ? 0 : r, t);
                    }
                }
            }
        }
        return dense;
    }

    /** A FLOAT [batch, seqKV] keep mask: 1 everywhere except maskedKeys[b] in batch b. */
    private static INDArray keyKeepMask(int batch, int seqKV, int[][] maskedKeys) {
        INDArray mask = Nd4j.ones(DataType.FLOAT, batch, seqKV);
        for (int b = 0; b < maskedKeys.length; b++) {
            for (int t : maskedKeys[b]) mask.putScalar(new long[]{b, t}, 0.0);
        }
        return mask;
    }

    private static INDArray keyKeepMaskD(int batch, int seqKV, int[][] maskedKeys) {
        return keyKeepMask(batch, seqKV, maskedKeys).castTo(DataType.DOUBLE);
    }

    /** Weights [b, heads, seqQ, seqKV] times BSHD values [b, seqKV, kvHeads, dim] (double). */
    private static INDArray weightedValues(INDArray weights, INDArray values) {
        int batch = (int) weights.size(0), heads = (int) weights.size(1), seqQ = (int) weights.size(2);
        int seqKV = (int) weights.size(3), kvHeads = (int) values.size(2), dim = (int) values.size(3);
        int headsPerKv = heads / kvHeads;
        double[] w = flat(weights);
        double[] v = flat(values);
        double[] out = new double[batch * seqQ * heads * dim];
        for (int b = 0; b < batch; b++) {
            for (int h = 0; h < heads; h++) {
                for (int r = 0; r < seqQ; r++) {
                    for (int d = 0; d < dim; d++) {
                        double acc = 0;
                        for (int t = 0; t < seqKV; t++) {
                            acc += w[((b * heads + h) * seqQ + r) * seqKV + t]
                                    * v[((b * seqKV + t) * kvHeads + h / headsPerKv) * dim + d];
                        }
                        out[((b * seqQ + r) * heads + h) * dim + d] = acc;
                    }
                }
            }
        }
        return Nd4j.create(out, new long[]{batch, seqQ, heads, dim}, DataType.DOUBLE);
    }

    // ─────────────────────────────────────────────────────────────────────────────
    // Assertions
    // ─────────────────────────────────────────────────────────────────────────────

    /** Output, returned weights and logits (-inf exactly where the reference has -inf). */
    private static void assertReference(Problem pr, Reference expected, INDArray[] actual, double tolerance,
                                        String what) {
        assertNoNaN(actual, what);
        assertClose(Nd4j.create(expected.out, new long[]{pr.batch, pr.seqQ, pr.heads, pr.valueDim}, DataType.DOUBLE),
                actual[0], tolerance, what + " output");
        long[] scoresShape = {pr.batch, pr.heads, pr.seqQ, pr.seqKV};
        assertClose(Nd4j.create(expected.weights, scoresShape, DataType.DOUBLE), actual[1], tolerance,
                what + " weights");
        assertArrayEquals(scoresShape, actual[2].shape(), what + " logits shape");
        double[] logits = flat(actual[2]);
        for (int i = 0; i < logits.length; i++) {
            if (expected.logits[i] == Double.NEGATIVE_INFINITY) {
                assertEquals(Double.NEGATIVE_INFINITY, logits[i], what + " logit at " + i + " must be -inf");
            } else {
                assertEquals(expected.logits[i], logits[i], tolerance * Math.max(1.0, Math.abs(expected.logits[i])),
                        what + " logit at " + i);
            }
        }
    }

    private static void assertGradients(Problem pr, double[][] expected, INDArray dq, INDArray dk, INDArray dv,
                                        double tolerance, String what) {
        assertClose(Nd4j.create(expected[0], new long[]{pr.batch, pr.seqQ, pr.heads, pr.dim}, DataType.DOUBLE), dq,
                tolerance, what + " dQ");
        assertClose(Nd4j.create(expected[1], new long[]{pr.batch, pr.seqKV, pr.kvHeads, pr.dim}, DataType.DOUBLE),
                dk, tolerance, what + " dK");
        assertClose(Nd4j.create(expected[2], new long[]{pr.batch, pr.seqKV, pr.kvHeads, pr.valueDim},
                DataType.DOUBLE), dv, tolerance, what + " dV");
    }

    /**
     * GradCheckUtil refuses to run unless the GLOBAL default dtype is DOUBLE (its finite-difference
     * arrays follow it), whatever the graph's own dtypes. These graphs are DOUBLE throughout; the
     * global default is switched for the check only and restored, so other tests keep theirs.
     */
    private static String validateInDouble(TestCase testCase) {
        DataType previousDefault = Nd4j.dataType();
        DataType previousFloatingPoint = Nd4j.defaultFloatingPointType();
        Nd4j.setDefaultDataTypes(DataType.DOUBLE, DataType.DOUBLE);
        try {
            return OpValidation.validate(testCase);
        } finally {
            Nd4j.setDefaultDataTypes(previousDefault, previousFloatingPoint);
        }
    }

    private static double[] flat(INDArray array) {
        return array.castTo(DataType.DOUBLE).dup('c').data().asDouble();
    }

    private static float[] flatFloat(INDArray array) {
        return array.castTo(DataType.FLOAT).dup('c').data().asFloat();
    }

    private static void assertClose(INDArray expected, INDArray actual, double tolerance, String what) {
        assertArrayEquals(expected.shape(), actual.shape(), what + " shape");
        assertFalse(actual.isNaN().any(), what + " contains NaN");
        double maxDiff = expected.castTo(DataType.DOUBLE).sub(actual.castTo(DataType.DOUBLE))
                .amaxNumber().doubleValue();
        assertTrue(maxDiff < tolerance, what + " differs from the reference by " + maxDiff);
    }

    private static void assertBitEqual(INDArray expected, INDArray actual, String what) {
        assertArrayEquals(expected.shape(), actual.shape(), what + " shape");
        double[] e = flat(expected);
        double[] a = flat(actual);
        for (int i = 0; i < e.length; i++) {
            assertEquals(Double.doubleToLongBits(e[i]), Double.doubleToLongBits(a[i]),
                    what + " differs at flat index " + i + ": " + e[i] + " vs " + a[i]);
        }
    }

    private static void assertAllZero(INDArray array, String what) {
        double[] values = flat(array);
        for (int i = 0; i < values.length; i++) {
            // Value comparison: -0.0 is a zero.
            assertTrue(values[i] == 0.0, what + " must be zero at flat index " + i + ", got " + values[i]);
        }
    }

    private static void assertAllOne(INDArray array, String what) {
        double[] values = flat(array);
        assertTrue(values.length > 0, what + " is empty");
        for (int i = 0; i < values.length; i++) {
            assertTrue(values[i] == 1.0, what + " must be one at flat index " + i + ", got " + values[i]);
        }
    }

    private static void assertNoNaN(INDArray[] outputs, String what) {
        for (int i = 0; i < outputs.length; i++) {
            assertFalse(outputs[i].isNaN().any(), what + ": output " + i + " contains NaN");
        }
    }
}
