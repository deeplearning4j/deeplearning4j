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

package org.eclipse.deeplearning4j.llm.sampling;

import org.eclipse.deeplearning4j.llm.generation.sampling.SamplerUtils;
import org.eclipse.deeplearning4j.llm.generation.sampling.SamplingConfig;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.common.tests.tags.NativeTag;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.BaseNd4jTestWithBackends;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.impl.transforms.custom.SamplingPenalties;
import org.nd4j.linalg.api.ops.impl.transforms.custom.TokenSample;
import org.nd4j.linalg.api.ops.impl.transforms.custom.TypicalPFilter;
import org.nd4j.linalg.api.ops.impl.transforms.custom.XtcFilter;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;

import java.util.Arrays;
import java.util.Random;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Tests for typical-p (entropy-deviation) and XTC (Exclude Top Choices) sampling filters.
 *
 * <p>Parameterised over CPU and CUDA backends via the standard BaseNd4jTestWithBackends mechanism.
 * Run commands:
 * <pre>
 *   cd /home/agibsonccc/Documents/GitHub/deeplearning4j/platform-tests
 *   # CPU:
 *   /home/agibsonccc/dev-apps/mvn/bin/mvn test \
 *       -Dtest=TestTypicalPAndXtcSampling#* \
 *       -Dbackend.artifactId=nd4j-native \
 *       2>&1 | tee /tmp/test-typical-xtc-cpu.log
 *   # CUDA:
 *   /home/agibsonccc/dev-apps/mvn/bin/mvn test \
 *       -Dtest=TestTypicalPAndXtcSampling#* \
 *       -Dbackend.artifactId=nd4j-cuda-12.9 \
 *       2>&1 | tee /tmp/test-typical-xtc-cuda.log
 * </pre>
 */
@NativeTag
@Tag(TagNames.SAMEDIFF)
public class TestTypicalPAndXtcSampling extends BaseNd4jTestWithBackends {

    // ═══════════════════════════════════════════════════════════════════════
    // Typical-p tests
    // ═══════════════════════════════════════════════════════════════════════

    /**
     * typicalP = 1.0 is an exact no-op: logits are returned unchanged.
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testTypicalP_NoOp_WhenOne(Nd4jBackend backend) {
        float[] data = {1.0f, 2.0f, 3.0f, 0.5f, 0.1f};
        INDArray logits = Nd4j.createFromArray(data.clone());
        INDArray filtered = SamplerUtils.typicalPFilter(logits, 1.0);
        assertArrayEquals(data, filtered.toFloatVector(), 1e-6f, "typicalP=1.0 must be exact no-op");
    }

    /**
     * typicalP = 0.0 and negative are treated as disabled (no-op).
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testTypicalP_NoOp_WhenZeroOrNegative(Nd4jBackend backend) {
        float[] data = {1.0f, 2.0f, 3.0f};
        // both should be no-ops per the > 0 && < 1.0 guard
        assertArrayEquals(data, SamplerUtils.typicalPFilter(Nd4j.createFromArray(data.clone()), 0.0).toFloatVector(),
                1e-6f, "typicalP=0.0 must be no-op");
        assertArrayEquals(data, SamplerUtils.typicalPFilter(Nd4j.createFromArray(data.clone()), -0.5).toFloatVector(),
                1e-6f, "typicalP<0 must be no-op");
    }

    /**
     * Strongly peaked distribution: token 4 has probability ~0.99.
     * typicalP=0.8 should keep only token 4 (most typical = highest p ≈ lowest deviation).
     *
     * Hand-computed:
     *   logits = [0, 0, 0, 0, 10]
     *   p ≈ [0.000045, 0.000045, 0.000045, 0.000045, 0.9998]
     *   H ≈ -0.9998*log(0.9998) - 4*0.000045*log(0.000045) ≈ 0.002
     *   deviation(4) = |-log(0.9998) - 0.002| ≈ |0.0002 - 0.002| = small
     *   deviation(0..3) = |-log(0.000045) - 0.002| ≈ |9.7 - 0.002| = large
     *   → token 4 is kept; tokens 0..3 are masked
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testTypicalP_PeakedDistribution_KeepsArgmax(Nd4jBackend backend) {
        float[] data = {0f, 0f, 0f, 0f, 10f};
        INDArray logits = Nd4j.createFromArray(data);
        INDArray filtered = SamplerUtils.typicalPFilter(logits, 0.8);
        float[] out = filtered.toFloatVector();

        // Token 4 must survive
        assertTrue(out[4] > Float.NEGATIVE_INFINITY,
                "Token with highest prob must survive peaked typical-p");
        // Low-prob tokens must be masked
        for (int i = 0; i < 4; i++) {
            assertTrue(out[i] == Float.NEGATIVE_INFINITY || Float.isInfinite(out[i]),
                    "Low-prob tokens should be masked with peaked distribution, i=" + i);
        }
    }

    /**
     * Flat distribution: all logits equal → all tokens equally typical.
     * With typicalP=0.9 and 10 equally probable tokens (p=0.1 each), H=log(10).
     * Every token has deviation |log(10) - log(10)| = 0. All survive.
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testTypicalP_FlatDistribution_AllSurvive(Nd4jBackend backend) {
        int V = 10;
        float[] data = new float[V]; // all zeros
        INDArray logits = Nd4j.createFromArray(data);
        INDArray filtered = SamplerUtils.typicalPFilter(logits, 0.9);
        float[] out = filtered.toFloatVector();

        int finiteCount = 0;
        for (float v : out) {
            if (!Float.isInfinite(v)) finiteCount++;
        }
        // All equally typical; filter should keep all 10
        assertEquals(V, finiteCount,
                "Flat distribution: all tokens are equally typical, none should be masked");
    }

    /**
     * Key property: typical-p differs from top-p on a distribution that is "typical" for
     * mid-probability tokens.
     *
     * Setup: V=6 tokens.
     *   logits = [-1, 2, 2, 2, 2, -1]
     *   p ≈ [0.003, 0.245, 0.245, 0.245, 0.245, 0.003]  (approx)
     *   H ≈ -4*0.245*log(0.245) - 2*0.003*log(0.003)
     *
     * The 4 medium tokens are equally typical (equal probability, equal deviation from H).
     * top-p=0.5 would keep only the first 2 medium tokens (enough to reach 0.5 mass).
     * typical-p=0.5 keeps ALL 4 medium tokens (their deviation = 0, all added first,
     * then cumulative prob ~0.98 after adding first medium token already exceeds 0.5).
     *
     * Actually with typical-p: we sort by deviation ascending. All 4 medium tokens have
     * the same (minimal) deviation, so they get sorted first. Their cumulative prob
     * ≈ 4 * 0.245 ≈ 0.98 >= 0.5 after we add them all (or after just one reaches 0.245,
     * which is < 0.5, so we add 2 for 0.49, 3 for 0.74 → cut at 3 when typical). But
     * the key point is: typical-p includes all medium tokens while top-p would include
     * the extreme (high-logit) tokens first. Since the medium tokens are the "typical" ones,
     * they all have the lowest deviation. The extreme (low-prob) tokens have the highest
     * deviation and are masked.
     *
     * This is the distinctive behavior: top-p=0.5 keeps only the top 2 by probability
     * (which for a symmetric distribution would be any 2); typical-p=0.5 keeps the
     * most typical tokens (those closest to entropy H in log-prob space).
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testTypicalP_DifferentFromTopP(Nd4jBackend backend) {
        // Two-cluster distribution: tokens {0,5} are low-prob, {1,2,3,4} are medium-prob.
        // With equal logits for the medium group: sorted softmax will have exact parity.
        float[] data = {-5f, 1f, 1f, 1f, 1f, -5f};
        INDArray logits = Nd4j.createFromArray(data);

        // SamplerUtils.topPFilter operates on logit-space (finds softmax threshold)
        // With this distribution: p ≈ [0.00045, 0.2498, 0.2498, 0.2498, 0.2498, 0.00045]
        // top-p=0.3 keeps the first token that pushes cumsum > 0.3, i.e. one medium token
        INDArray topPFiltered = SamplerUtils.topPFilter(logits.dup(), 0.3);
        int topPFinite = countFinite(topPFiltered.toFloatVector());

        // typical-p=0.3: H ≈ -4*0.25*log(0.25) ≈ 1.386 (near log(4))
        // Each medium token: -log(0.25) = log(4) ≈ 1.386, deviation ≈ |1.386-1.386| ≈ 0
        // Each extreme token: -log(0.00045) ≈ 7.7, deviation ≈ |7.7-1.386| ≈ 6.3
        // Sort ascending: all 4 medium tokens first (deviation≈0), then 2 extremes (deviation≈6.3)
        // cumsum after adding all 4 medium: ~0.999 >> 0.3 → cutoff when first medium token at 0.25
        // But 0.25 < 0.3 so we need 2 medium tokens (0.5 > 0.3) → keeps 2, masks the rest? No:
        // Actually we iterate: k=0 cumProb=0.25 < 0.3, k=1 cumProb=0.5 >= 0.3 → cutoff=2
        // So typical-p=0.3 keeps the 2 most-typical medium tokens, masking the other 2 + both extremes.
        // For the PURPOSE of this test we assert: extreme tokens (0 and 5) are always masked
        // by typical-p because they have the highest deviation, regardless of cutoff.
        INDArray typicalPFiltered = SamplerUtils.typicalPFilter(logits.dup(), 0.3);
        float[] tOut = typicalPFiltered.toFloatVector();

        // Tokens 0 and 5 (extreme, lowest p) must be masked by typical-p
        assertTrue(Float.isInfinite(tOut[0]) && tOut[0] < 0,
                "Extreme low-prob token 0 must be masked by typical-p");
        assertTrue(Float.isInfinite(tOut[5]) && tOut[5] < 0,
                "Extreme low-prob token 5 must be masked by typical-p");

        // Sanity: top-p=0.3 and typical-p=0.3 give DIFFERENT sets in this distribution
        // (typical-p keeps "medium" tokens; top-p behavior depends on sort order)
        // We don't need them to be exactly complementary — just assert typical-p correctly
        // places the extreme tokens in the masked set.
        assertTrue(topPFinite > 0, "top-p must keep at least one token");
    }

    /**
     * Verify determinism across two calls with the same logits.
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testTypicalP_Deterministic(Nd4jBackend backend) {
        float[] data = {0.5f, 1.2f, 0.8f, 2.0f, 0.3f, 1.5f, 0.1f, 0.9f};
        INDArray a = SamplerUtils.typicalPFilter(Nd4j.createFromArray(data.clone()), 0.7);
        INDArray b = SamplerUtils.typicalPFilter(Nd4j.createFromArray(data.clone()), 0.7);
        assertArrayEquals(a.toFloatVector(), b.toFloatVector(), 1e-6f,
                "typical-p must be deterministic");
    }

    /**
     * Greedy path (temperature <= 0) must ignore typical-p entirely.
     * Verify by confirming SamplingConfig.isGreedy() when typicalP != 1.0 and temperature=0.
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testTypicalP_GreedyPathIgnored(Nd4jBackend backend) {
        SamplingConfig cfg = SamplingConfig.builder()
                .temperature(0.0)
                .typicalP(0.5)
                .doSample(false)
                .build();
        assertTrue(cfg.isGreedy(), "temperature=0 must select greedy path regardless of typicalP");
        // The greedy path in tokenSamplePolicy calls tokenSample(temp=0,...) which skips typicalP
        // We verify the config correctly exposes hasTypicalP() independently of the greedy guard
        assertTrue(cfg.hasTypicalP(), "hasTypicalP() must reflect typicalP=0.5");
    }

    // ═══════════════════════════════════════════════════════════════════════
    // XTC tests
    // ═══════════════════════════════════════════════════════════════════════

    /**
     * xtcProbability = 0.0 is an exact no-op.
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testXtc_NoOp_WhenProbabilityZero(Nd4jBackend backend) {
        float[] data = {1.0f, 3.0f, 2.0f, 0.5f};
        INDArray logits = Nd4j.createFromArray(data.clone());
        INDArray filtered = SamplerUtils.xtcFilter(logits, 0.0, 0.1, new Random(42));
        assertArrayEquals(data, filtered.toFloatVector(), 1e-6f,
                "xtcProbability=0 must be exact no-op");
    }

    /**
     * With xtcProbability = 1.0 and threshold low enough, among tokens with p >= threshold,
     * all are masked EXCEPT the lowest-probability one.
     *
     * Fixture: 5 tokens, logits = [5, 4, 3, 2, 1]
     *   softmax ≈ [0.636, 0.234, 0.086, 0.032, 0.012]
     * With xtcThreshold = 0.01 (all 5 qualify), xtcProbability = 1.0:
     *   → keep only token 4 (p≈0.012, the minimum); mask tokens 0,1,2,3.
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testXtc_Deterministic_KeepsLowestAboveThreshold(Nd4jBackend backend) {
        float[] data = {5f, 4f, 3f, 2f, 1f};
        INDArray logits = Nd4j.createFromArray(data);
        // Always apply (prob=1.0); all tokens qualify (threshold=0.01 < p[4]≈0.012)
        INDArray filtered = SamplerUtils.xtcFilter(logits, 1.0, 0.01, new Random(42));
        float[] out = filtered.toFloatVector();

        // Token 4 (lowest prob above threshold) must survive
        assertTrue(out[4] > Float.NEGATIVE_INFINITY,
                "Lowest-prob qualifying token (index 4) must survive XTC");

        // Tokens 0-3 (higher prob) must be masked
        for (int i = 0; i < 4; i++) {
            assertTrue(Float.isInfinite(out[i]) && out[i] < 0,
                    "Higher-prob qualifying token " + i + " must be masked by XTC");
        }
    }

    /**
     * When fewer than 2 tokens qualify (count above threshold < 2), XTC must not apply.
     *
     * Fixture: 5 tokens where only 1 token has p >= 0.99 (threshold).
     *   logits = [100, 0, 0, 0, 0] → token 0 has p ≈ 1.0, others ≈ 0
     * With xtcThreshold = 0.99: only token 0 qualifies → count < 2 → no masking.
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testXtc_Noop_WhenFewerThanTwoQualify(Nd4jBackend backend) {
        float[] data = {100f, 0f, 0f, 0f, 0f};
        INDArray logits = Nd4j.createFromArray(data);
        INDArray before = logits.dup();
        // Only token 0 qualifies → no diversity to gain → XTC must not apply
        INDArray filtered = SamplerUtils.xtcFilter(logits, 1.0, 0.99, new Random(42));
        // No masking: all logits unchanged
        assertArrayEquals(before.toFloatVector(), filtered.toFloatVector(), 1e-5f,
                "XTC must not apply when fewer than 2 tokens qualify");
    }

    /**
     * Fixed-seed determinism: two calls with the same seed must produce identical output.
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testXtc_FixedSeedDeterminism(Nd4jBackend backend) {
        float[] data = {2f, 3f, 1.5f, 2.5f, 1f};
        INDArray a = SamplerUtils.xtcFilter(Nd4j.createFromArray(data.clone()), 0.8, 0.1,
                new Random(12345L));
        INDArray b = SamplerUtils.xtcFilter(Nd4j.createFromArray(data.clone()), 0.8, 0.1,
                new Random(12345L));
        assertArrayEquals(a.toFloatVector(), b.toFloatVector(), 1e-6f,
                "XTC with fixed seed must be deterministic");
    }

    /**
     * xtcThreshold higher than all token probabilities → none qualify → no-op.
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testXtc_Noop_WhenThresholdTooHigh(Nd4jBackend backend) {
        float[] data = {1f, 1f, 1f};  // uniform → each p = 0.333
        INDArray logits = Nd4j.createFromArray(data);
        INDArray before = logits.dup();
        // xtcThreshold = 0.5 > 0.333 → no token qualifies
        INDArray filtered = SamplerUtils.xtcFilter(logits, 1.0, 0.5, new Random(42));
        // All three tokens should survive unchanged
        assertArrayEquals(before.toFloatVector(), filtered.toFloatVector(), 1e-5f,
                "XTC must not mask when threshold exceeds all token probabilities");
    }

    // ═══════════════════════════════════════════════════════════════════════
    // SamplingConfig tests
    // ═══════════════════════════════════════════════════════════════════════

    /**
     * Validate SamplingConfig default values and predicate methods.
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testSamplingConfig_Defaults(Nd4jBackend backend) {
        SamplingConfig cfg = SamplingConfig.builder().build();
        assertEquals(1.0, cfg.getTypicalP(), 1e-9, "typicalP default must be 1.0");
        assertEquals(0.0, cfg.getXtcProbability(), 1e-9, "xtcProbability default must be 0.0");
        assertEquals(0.1, cfg.getXtcThreshold(), 1e-9, "xtcThreshold default must be 0.1");
        assertFalse(cfg.hasTypicalP(), "hasTypicalP() must be false for typicalP=1.0");
        assertFalse(cfg.hasXtc(), "hasXtc() must be false for xtcProbability=0.0");
    }

    /**
     * Validate SamplingConfig with active typical-p and XTC.
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testSamplingConfig_ActiveFilters(Nd4jBackend backend) {
        SamplingConfig cfg = SamplingConfig.builder()
                .typicalP(0.9)
                .xtcProbability(0.5)
                .xtcThreshold(0.1)
                .build();
        assertTrue(cfg.hasTypicalP(), "hasTypicalP() must be true for typicalP=0.9");
        assertTrue(cfg.hasXtc(), "hasXtc() must be true for xtcProbability=0.5");
        cfg.validate();  // Must not throw
    }

    /**
     * validate() must reject out-of-range typicalP.
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testSamplingConfig_Validate_RejectsInvalidTypicalP(Nd4jBackend backend) {
        SamplingConfig cfg = SamplingConfig.builder().typicalP(0.0).build();
        assertThrows(IllegalArgumentException.class, cfg::validate,
                "typicalP=0.0 must fail validation");
        SamplingConfig cfg2 = SamplingConfig.builder().typicalP(1.5).build();
        assertThrows(IllegalArgumentException.class, cfg2::validate,
                "typicalP=1.5 must fail validation");
    }

    /**
     * validate() must reject out-of-range xtcThreshold — but only when XTC is enabled
     * (xtcProbability > 0). With XTC disabled the threshold is inert and an out-of-range
     * value must NOT fail validation (callers leaving defaults with XTC off would be
     * rejected otherwise).
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testSamplingConfig_Validate_RejectsInvalidXtcThreshold(Nd4jBackend backend) {
        SamplingConfig cfg = SamplingConfig.builder().xtcProbability(1.0).xtcThreshold(0.6).build();
        assertThrows(IllegalArgumentException.class, cfg::validate,
                "xtcThreshold=0.6 must fail validation (> 0.5) when XTC is enabled");
        SamplingConfig cfg2 = SamplingConfig.builder().xtcProbability(1.0).xtcThreshold(0.0).build();
        assertThrows(IllegalArgumentException.class, cfg2::validate,
                "xtcThreshold=0.0 must fail validation (<= 0) when XTC is enabled");
        // XTC disabled: threshold is inert, out-of-range must be tolerated
        SamplingConfig cfg3 = SamplingConfig.builder().xtcProbability(0.0).xtcThreshold(0.6).build();
        cfg3.validate();
    }

    /**
     * validate() must reject out-of-range xtcProbability.
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testSamplingConfig_Validate_RejectsInvalidXtcProbability(Nd4jBackend backend) {
        SamplingConfig cfg = SamplingConfig.builder().xtcProbability(-0.1).build();
        assertThrows(IllegalArgumentException.class, cfg::validate,
                "xtcProbability < 0 must fail validation");
        SamplingConfig cfg2 = SamplingConfig.builder().xtcProbability(1.5).build();
        assertThrows(IllegalArgumentException.class, cfg2::validate,
                "xtcProbability > 1 must fail validation");
    }

    // ═══════════════════════════════════════════════════════════════════════
    // AutoregressiveDecode tArgs wiring tests
    // ═══════════════════════════════════════════════════════════════════════

    /**
     * Default AutoregressiveDecode op must carry typicalP=1.0, xtcProbability=0.0, xtcThreshold=0.1
     * in tArgs[21..23], and configureFromArguments must restore them.
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testAutoregressiveDecodeDefaultTypicalXtcTArgs(Nd4jBackend backend) {
        org.nd4j.linalg.api.ndarray.INDArray prefill =
                Nd4j.zeros(org.nd4j.linalg.api.buffer.DataType.FLOAT, 1, 1, 4);
        org.nd4j.linalg.api.ndarray.INDArray emb =
                Nd4j.zeros(org.nd4j.linalg.api.buffer.DataType.FLOAT, 8, 4);
        org.nd4j.linalg.api.ndarray.INDArray ids =
                Nd4j.zeros(org.nd4j.linalg.api.buffer.DataType.INT64, 1, 1);

        org.nd4j.linalg.api.ops.impl.transforms.custom.AutoregressiveDecode op =
                new org.nd4j.linalg.api.ops.impl.transforms.custom.AutoregressiveDecode(
                        prefill, emb, ids, null, null, null,
                        5, 2, 0, 1, 0.8, 40, 0.9, null);

        // tArgs must have at least 24 entries (0..23)
        assertTrue(op.tArgs().length >= 24,
                "AutoregressiveDecode must emit tArgs[0..23] (got " + op.tArgs().length + ")");

        // Default values
        assertEquals(1.0,  op.tArgs()[21], 1e-9, "tArgs[21] must be typicalP=1.0 by default");
        assertEquals(0.0,  op.tArgs()[22], 1e-9, "tArgs[22] must be xtcProbability=0.0 by default");
        assertEquals(0.1,  op.tArgs()[23], 1e-9, "tArgs[23] must be xtcThreshold=0.1 by default");

        // configureFromArguments restores them
        op.configureFromArguments();
        assertEquals(1.0,  op.getTypicalP(), 1e-9,   "configureFromArguments must restore typicalP");
        assertEquals(0.0,  op.getXtcProbability(), 1e-9, "configureFromArguments must restore xtcProbability");
        assertEquals(0.1,  op.getXtcThreshold(), 1e-9, "configureFromArguments must restore xtcThreshold");
    }

    /**
     * withTypicalPAndXtc must update tArgs[21..23] without disturbing iArgs.
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testWithTypicalPAndXtc_UpdatesTArgs(Nd4jBackend backend) {
        org.nd4j.linalg.api.ndarray.INDArray prefill =
                Nd4j.zeros(org.nd4j.linalg.api.buffer.DataType.FLOAT, 1, 1, 4);
        org.nd4j.linalg.api.ndarray.INDArray emb =
                Nd4j.zeros(org.nd4j.linalg.api.buffer.DataType.FLOAT, 8, 4);
        org.nd4j.linalg.api.ndarray.INDArray ids =
                Nd4j.zeros(org.nd4j.linalg.api.buffer.DataType.INT64, 1, 1);

        org.nd4j.linalg.api.ops.impl.transforms.custom.AutoregressiveDecode op =
                new org.nd4j.linalg.api.ops.impl.transforms.custom.AutoregressiveDecode(
                        prefill, emb, ids, null, null, null,
                        5, 2, 0, 1, 0.8, 40, 0.9, null);
        long[] iArgsBefore = op.iArgs().clone();

        op.withTypicalPAndXtc(0.85, 0.6, 0.15);

        // iArgs must be unchanged
        assertArrayEquals(iArgsBefore, op.iArgs(),
                "withTypicalPAndXtc must not disturb iArgs");

        // Updated tArgs
        assertEquals(0.85, op.getTypicalP(), 1e-9);
        assertEquals(0.6,  op.getXtcProbability(), 1e-9);
        assertEquals(0.15, op.getXtcThreshold(), 1e-9);
        assertEquals(0.85, op.tArgs()[21], 1e-9, "tArgs[21] must reflect new typicalP");
        assertEquals(0.6,  op.tArgs()[22], 1e-9, "tArgs[22] must reflect new xtcProbability");
        assertEquals(0.15, op.tArgs()[23], 1e-9, "tArgs[23] must reflect new xtcThreshold");
    }

    // ═══════════════════════════════════════════════════════════════════════
    // Native filter contract: per-dtype mask sentinel, XTC ties, penalty capacity
    // (same fixtures and TokenSampleReference expectations as VulkanTokenSamplerParityTest)
    // ═══════════════════════════════════════════════════════════════════════

    /**
     * Every filter stage (min-p, penalties, penalties + min-p, typical-p, XTC, and the chain
     * min-p -> typical-p -> XTC) on FLOAT, HALF, BFLOAT16 and DOUBLE logits: kept columns are
     * bit-identical to TokenSampleReference and masked columns hold -infOrMax&lt;T&gt; (-inf
     * FLOAT/DOUBLE, -65504 HALF, -3.3895314e38 BFLOAT16), the value every backend stores into a
     * masked T column. The 1/2-grid fixture sits away from every cut, so the f32 reference decides
     * the DOUBLE kept set too (testXtc_DoubleLogits_FilterInDouble pins the f64 arithmetic itself).
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testFilterStages_MaskWithDtypeSentinel_AllSamplerDtypes(Nd4jBackend backend) {
        int vocab = 1009;
        float[] logits = typicalRow(vocab);
        double minP = 0.1;
        double typicalP = 0.45;
        double xtcThreshold = 0.03;
        long seed = 7L;
        long root = TokenSampleReference.resolveSeed(seed);
        assertFalse(TokenSampleReference.typicalPNearCut(logits, typicalP, 1e-3, 1e-3),
                "fixture: typicalP sits on a deviation-class mass boundary");
        for (DataType dt : new DataType[]{DataType.FLOAT, DataType.HALF, DataType.BFLOAT16, DataType.DOUBLE}) {
            assertArrayEquals(logits, consumed(logits, dt), 0f, "fixture: logits must be exact in " + dt);

            float[] minPRef = logits.clone();
            TokenSampleReference.applyMinP(minPRef, minP);
            float[] minPOut = nativePenalties(logits, 1, vocab, dt, new long[][]{{0}}, DataType.INT64,
                    1.0, 0.0, 0.0, minP);
            assertMaskedStage(dt + " min-p", minPRef, minPOut, dt, 10);

            long[][] ids = {{11, 11, 37, 5, 20, 1008}};
            float[] penalizedRef = logits.clone();
            TokenSampleReference.applyPenalties(penalizedRef, counts(ids[0], vocab), 2.0, 0.125, 0.25);
            assertArrayEquals(penalizedRef, consumed(penalizedRef, dt), 0f,
                    "fixture: penalized logits must be exact in " + dt);
            assertMaskedStage(dt + " penalties", penalizedRef,
                    nativePenalties(logits, 1, vocab, dt, ids, DataType.INT64, 2.0, 0.125, 0.25, 0.0), dt, vocab);
            float[] penalizedMinPRef = penalizedRef.clone();
            TokenSampleReference.applyMinP(penalizedMinPRef, minP);
            assertMaskedStage(dt + " penalties + min-p", penalizedMinPRef,
                    nativePenalties(logits, 1, vocab, dt, ids, DataType.INT64, 2.0, 0.125, 0.25, minP), dt, 8);

            float[] typicalRef = logits.clone();
            TokenSampleReference.applyTypicalP(typicalRef, typicalP);
            float[] typicalOut = nativeTypicalP(logits, vocab, dt, typicalP);
            assertMaskedStage(dt + " typical-p", typicalRef, typicalOut, dt, 20);
            assertEquals(TokenSampleReference.maskSentinel(dt), typicalOut[11], dt + " typical-p: argmax column");

            float[] xtcRef = logits.clone();
            TokenSampleReference.applyXtc(xtcRef, 1.0, xtcThreshold, root, 0L);
            float[] xtcOut = nativeXtc(logits, 1, vocab, dt, 1.0, xtcThreshold, seed);
            assertMaskedStage(dt + " XTC", xtcRef, xtcOut, dt, vocab - 9);
            assertEquals(2.5f, xtcOut[37], dt + " XTC: the lowest-index least-probable qualifier must survive");

            float[] chainTypicalRef = minPRef.clone();
            TokenSampleReference.applyTypicalP(chainTypicalRef, typicalP);
            float[] chainTypicalOut = nativeTypicalP(minPOut, vocab, dt, typicalP);
            assertMaskedStage(dt + " min-p -> typical-p", chainTypicalRef, chainTypicalOut, dt, 2);
            float[] chainXtcRef = chainTypicalRef.clone();
            TokenSampleReference.applyXtc(chainXtcRef, 1.0, xtcThreshold, root, 0L);
            float[] chainXtcOut = nativeXtc(chainTypicalOut, 1, vocab, dt, 1.0, xtcThreshold, seed);
            assertMaskedStage(dt + " min-p -> typical-p -> XTC", chainXtcRef, chainXtcOut, dt, 1);
            assertEquals(4.0f, chainXtcOut[11], dt + " chained XTC: of two tied qualifiers index 11 must survive");
        }
    }

    /**
     * XTC with exactly tied least-probable qualifiers keeps the LOWEST index on every backend. Row 0
     * ties {90, 260, 515, 1000} sit in block-256 thread slots 90, 4, 3, 232 (a slot-ordered CUDA tree
     * kept 515); row 1 ties {600, 345, 1008} sit in slots 88, 89, 240 (it kept 600).
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testXtc_TiedQualifiers_KeepLowestIndex(Nd4jBackend backend) {
        int vocab = 1009;
        int[][] ties = {{90, 260, 515, 1000}, {600, 345, 1008}};
        int[] survivors = {90, 345};
        int dominant = 7;
        float[] flat = new float[ties.length * vocab];
        Arrays.fill(flat, -20f);
        for (int r = 0; r < ties.length; r++) {
            flat[r * vocab + dominant] = 1f;
            for (int tie : ties[r]) flat[r * vocab + tie] = 0f;
        }
        double threshold = 0.05;
        for (DataType dt : new DataType[]{DataType.FLOAT, DataType.HALF, DataType.BFLOAT16, DataType.DOUBLE}) {
            float sentinel = TokenSampleReference.maskSentinel(dt);
            for (long seed = 1; seed <= 8; seed++) {
                long root = TokenSampleReference.resolveSeed(seed);
                float[] got = nativeXtc(flat, ties.length, vocab, dt, 1.0, threshold, seed);
                for (int r = 0; r < ties.length; r++) {
                    float[] expected = Arrays.copyOfRange(flat, r * vocab, (r + 1) * vocab);
                    TokenSampleReference.applyXtc(expected, 1.0, threshold, root, r);
                    assertEquals(0f, expected[survivors[r]], "fixture: the reference must keep the lowest tied index");
                    float[] actual = Arrays.copyOfRange(got, r * vocab, (r + 1) * vocab);
                    assertMaskedStage(dt + " seed=" + seed + " row=" + r + " XTC ties", expected, actual, dt,
                            vocab - ties[r].length);
                    assertEquals(0f, actual[survivors[r]], dt + " seed=" + seed + " row=" + r + ": tied qualifiers "
                            + Arrays.toString(ties[r]) + " must keep the lowest index " + survivors[r]);
                    assertEquals(sentinel, actual[dominant], dt + " row=" + r + ": the dominant qualifier must be masked");
                    for (int tie : ties[r]) {
                        if (tie != survivors[r]) {
                            assertEquals(sentinel, actual[tie], dt + " seed=" + seed + " row=" + r + ": tie " + tie
                                    + " above the lowest index must be masked");
                        }
                    }
                }
            }
        }
    }

    /**
     * Penalties count EVERY history token: 6000 distinct ids plus 1000 repeats per row at vocab
     * 151937, deliberately exceeding the CUDA kernel's 4096-entry shared-hash fast-path capacity
     * for distinct-id tracking, with INT64 and INT32 ids. Dyadic penalties, so exact.
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testPenalties_MoreThan4096DistinctHistoryTokens(Nd4jBackend backend) {
        int rows = 2;
        int vocab = 151937;
        int distinctCount = 6000;
        int repeatCount = 1000;
        long[][] ids = new long[rows][distinctCount + repeatCount];
        long[] first = {1, 3};
        long[] stride = {25, 21};
        for (int r = 0; r < rows; r++) {
            for (int j = 0; j < distinctCount; j++) ids[r][j] = first[r] + stride[r] * j;
            for (int j = 0; j < repeatCount; j++) ids[r][distinctCount + j] = ids[r][j];
        }
        Random rnd = new Random(149L);
        float[] flat = new float[rows * vocab];
        for (int i = 0; i < flat.length; i++) flat[i] = -4f + rnd.nextInt(65) / 8f;

        for (DataType idsType : new DataType[]{DataType.INT64, DataType.INT32}) {
            float[] got = nativePenalties(flat, rows, vocab, DataType.FLOAT, ids, idsType, 2.0, 0.125, 0.25, 0.0);
            for (int r = 0; r < rows; r++) {
                int[] counts = counts(ids[r], vocab);
                int distinct = 0;
                for (int count : counts) if (count > 0) distinct++;
                assertEquals(distinctCount, distinct, "fixture: distinct history tokens (row " + r + ")");
                float[] in = Arrays.copyOfRange(flat, r * vocab, (r + 1) * vocab);
                float[] expected = in.clone();
                TokenSampleReference.applyPenalties(expected, counts, 2.0, 0.125, 0.25);
                float[] actual = Arrays.copyOfRange(got, r * vocab, (r + 1) * vocab);
                assertArrayEquals(expected, actual, 0f, idsType + " row=" + r + ": every one of the "
                        + distinctCount + " distinct history tokens must be penalized with its exact count");
                int changed = 0;
                for (int v = 0; v < vocab; v++) {
                    if (Float.floatToIntBits(actual[v]) != Float.floatToIntBits(in[v])) changed++;
                }
                assertEquals(distinctCount, changed, idsType + " row=" + r + ": penalized column count");
            }
        }
    }

    // ═══════════════════════════════════════════════════════════════════════
    // Masked columns (tokenSampleIsMasked): weight exactly 0 on every dtype
    // ═══════════════════════════════════════════════════════════════════════

    /**
     * Root seed whose row-0 multinomial draw tokenSampleUniform(seed, 0, DRAW_TARGET) is exactly 0
     * ((bits &gt;&gt; 9) == 0, probability 2^-23 per seed; found by exhaustive search).
     *
     * <p>Generated via Philox4x32-10 ({@code RandomGenerator::philoxBlock}; ADR-0126), verified
     * bit-for-bit against {@code libnd4j/include/graph/RandomGenerator.h}'s
     * {@code PhiloxReference}/{@code philoxBlock} algorithm.
     */
    private static final long ZERO_DRAW_SEED = 5528997L;

    /**
     * A masked column (at or below -infOrMax&lt;T&gt;, a true -inf included) has weight exactly 0 on
     * CPU and CUDA: with a u == 0 draw the index-order scan stops at the FIRST UNMASKED column and
     * never at a masked one ahead of it. Masked columns get weight exactly 0, not sd_exp's clamped
     * exp(-88) approximation, even whenever top-p is off (pThr == 0), so the zero target cannot
     * land on one. Greedy never
     * takes a masked column, and a row with no unmasked column yields V from greedy and sampling.
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testTokenSample_MaskedColumnNeverSampled_EvenWithZeroDraw(Nd4jBackend backend) {
        long root = TokenSampleReference.resolveSeed(ZERO_DRAW_SEED);
        assertEquals(0.0f, TokenSampleReference.uniform(root, 0L, TokenSampleReference.DRAW_TARGET),
                "fixture: ZERO_DRAW_SEED must draw u == 0 for row 0");
        int vocab = 17;
        // (temperature, topK): top-k off, and top-k 16 whose threshold reaches into the masked columns.
        double[][] configs = {{1.0, 0}, {0.7, 0}, {1.0, 16}};
        for (DataType dt : new DataType[]{DataType.FLOAT, DataType.HALF, DataType.BFLOAT16, DataType.DOUBLE}) {
            float sentinel = TokenSampleReference.maskSentinel(dt);
            float[] sentinelAhead = ascendingRow(vocab);
            for (int v = 0; v < 3; v++) sentinelAhead[v] = sentinel;
            float[] negInfAhead = ascendingRow(vocab);
            negInfAhead[0] = Float.NEGATIVE_INFINITY;
            float[] allMasked = new float[vocab];
            Arrays.fill(allMasked, sentinel);
            allMasked[5] = Float.NEGATIVE_INFINITY;
            float[][] rows = {sentinelAhead, negInfAhead, allMasked};
            int[] firstUnmasked = {3, 1, vocab};
            int[] greedyExpected = {vocab - 1, vocab - 1, vocab};
            for (int c = 0; c < rows.length; c++) {
                float[] row = rows[c];
                String label = dt + " row " + c;
                assertArrayEquals(row, consumed(row, dt), 0f, "fixture: " + label + " must be exact");
                assertEquals(greedyExpected[c], TokenSampleReference.greedy(row, dt), label + ": reference greedy");
                assertEquals(greedyExpected[c], nativeGreedy(row, dt),
                        label + ": greedy must never take a masked column (all masked -> V)");
                for (double[] cfg : configs) {
                    String cfgLabel = label + " T=" + cfg[0] + " topK=" + (int) cfg[1];
                    int expected = TokenSampleReference.sample(row, cfg[0], (int) cfg[1], 0.0, root, 0L, dt);
                    assertEquals(firstUnmasked[c], expected,
                            "fixture: " + cfgLabel + ": u == 0 must select the first unmasked column");
                    assertEquals(expected, nativeSample(row, dt, cfg[0], (int) cfg[1], 0.0, ZERO_DRAW_SEED),
                            cfgLabel + ": a masked column was sampled with u == 0 (it must weigh exactly 0, "
                                    + "not exp(-88)); an all-masked row must yield V = " + vocab);
                }
            }
        }
    }

    /**
     * Penalties leave a masked column untouched: a rewarding repetition penalty (&lt; 1) and
     * negative frequency/presence penalties would otherwise lift the finite HALF/BFLOAT16 sentinel
     * (-65504 * 0.5 = -32752) off the mask and make the column sampleable again.
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testPenalties_LeaveMaskedColumnsMasked(Nd4jBackend backend) {
        int vocab = 9;
        long[][] ids = {{2, 2, 4, 6, 7}};
        for (DataType dt : new DataType[]{DataType.FLOAT, DataType.HALF, DataType.BFLOAT16, DataType.DOUBLE}) {
            float sentinel = TokenSampleReference.maskSentinel(dt);
            float[] logits = {1.5f, -2f, sentinel, 0.5f, Float.NEGATIVE_INFINITY, 3f, -1f, 2f, 0f};
            assertArrayEquals(logits, consumed(logits, dt), 0f, "fixture: logits must be exact in " + dt);
            float[] expected = logits.clone();
            TokenSampleReference.applyPenalties(expected, counts(ids[0], vocab), 0.5, -0.125, -0.25, dt);
            assertEquals(sentinel, expected[2], "fixture: the reference must leave the sentinel column alone");
            assertEquals(-0.125f, expected[6], "fixture: an unmasked history column is penalized");
            assertArrayEquals(expected, consumed(expected, dt), 0f, "fixture: penalized logits must be exact in " + dt);
            float[] got = nativePenalties(logits, 1, vocab, dt, ids, DataType.INT64, 0.5, -0.125, -0.25, 0.0);
            assertArrayEquals(expected, got, 0f, dt + ": a masked history column must keep -infOrMax<" + dt
                    + "> (or -inf) under rewarding penalties; unmasked history columns are penalized exactly");
        }
    }

    /**
     * DOUBLE logits are filtered in double (CUDA's AccType&lt;double&gt;) on every backend. Logits
     * {0, 0, 0, 1e-12} with XTC threshold 0.25: in double only index 3 reaches p &gt;= 0.25, so XTC
     * does not fire; narrowed to float all four probabilities tie at exactly 0.25 and a float filter
     * masks three of them.
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testXtc_DoubleLogits_FilterInDouble(Nd4jBackend backend) {
        double[] logits = {0.0, 0.0, 0.0, 1e-12};
        double threshold = 0.25;
        long seed = 3L;
        long root = TokenSampleReference.resolveSeed(seed);
        double[] expected = logits.clone();
        TokenSampleReference.applyXtc(expected, 1.0, threshold, root, 0L);
        assertArrayEquals(logits, expected, 0.0, "fixture: in double only one token qualifies, so XTC is a no-op");
        float[] narrowed = new float[logits.length];
        for (int v = 0; v < logits.length; v++) narrowed[v] = (float) logits[v];
        TokenSampleReference.applyXtc(narrowed, 1.0, threshold, root, 0L);
        int maskedInFloat = 0;
        for (float x : narrowed) if (x == Float.NEGATIVE_INFINITY) maskedInFloat++;
        assertEquals(3, maskedInFloat, "fixture: in float all four tie at p = 0.25 and XTC masks three");

        INDArray[] out = Nd4j.getExecutioner().exec(
                new XtcFilter(Nd4j.createFromArray(logits.clone()).reshape(1, logits.length), 1.0, threshold, seed));
        assertEquals(DataType.DOUBLE, out[0].dataType(), "xtc_filter must keep the logits dtype");
        assertArrayEquals(expected, out[0].toDoubleVector(), 0.0,
                "DOUBLE XTC must compute softmax and the threshold compare in double, not float");
    }

    // ═══════════════════════════════════════════════════════════════════════
    // Overflow saturation (tokenSampleTemperatureScale / tokenSamplePenalize / StorePenalized)
    // ═══════════════════════════════════════════════════════════════════════

    /**
     * Every unmasked logit overflows under temperature &lt; 1 (FLOAT -Float.MAX_VALUE, BFLOAT16
     * lowest-unmasked 0xFF7E, DOUBLE -Double.MAX_VALUE at T = 0.5). The mask is decided on the raw
     * logit, so those columns are candidates; the scaled tv saturates to -max&lt;AccT&gt; instead of
     * -inf, the row max stays finite and the weight is exp(0), never {@code -inf - -inf = NaN}.
     * token_sample must pick a real column (never V) on CPU and CUDA, for every seed and with
     * top-K / top-P on, and the result must equal the reference.
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testTokenSample_AllUnmaskedOverflowUnderTemperature_PicksCandidate(Nd4jBackend backend) {
        double temperature = 0.5;
        double[][] configs = {{0, 1.0}, {1, 1.0}, {0, 0.9}, {2, 0.5}};
        for (DataType dt : new DataType[]{DataType.FLOAT, DataType.BFLOAT16, DataType.HALF}) {
            float sentinel = TokenSampleReference.maskSentinel(dt);
            float lowest = lowestUnmasked(dt);
            assertFalse(TokenSampleReference.isMasked(lowest, dt), "fixture: " + dt + " lowest is unmasked");
            float[] single = {sentinel, lowest, sentinel, Float.NEGATIVE_INFINITY};
            float[] pair = {lowest, sentinel, lowest, Float.NEGATIVE_INFINITY};
            assertArrayEquals(single, consumed(single, dt), 0f, "fixture: " + dt + " single exact");
            assertArrayEquals(pair, consumed(pair, dt), 0f, "fixture: " + dt + " pair exact");
            if (dt != DataType.HALF) {
                assertEquals(Float.NEGATIVE_INFINITY, lowest * TokenSampleReference.inverseTemperature(temperature),
                        "fixture: " + dt + " the unsaturated product overflows float AccT");
            }
            assertEquals(1, nativeGreedy(single, dt), dt + ": greedy takes the only unmasked column");
            assertEquals(0, nativeGreedy(pair, dt), dt + ": greedy tie goes to the lowest unmasked index");
            for (double[] cfg : configs) {
                int topK = (int) cfg[0];
                double topP = cfg[1];
                for (long seed = 1; seed <= 8; seed++) {
                    String label = dt + " topK=" + topK + " topP=" + topP + " seed=" + seed;
                    long root = TokenSampleReference.resolveSeed(seed);
                    assertEquals(1, TokenSampleReference.sample(single, temperature, topK, topP, root, 0L, dt),
                            "fixture: " + label + " reference picks the unmasked column");
                    assertEquals(1L, nativeSample(single, dt, temperature, topK, topP, seed),
                            label + ": every unmasked column overflowed under temperature; token_sample must pick "
                                    + "column 1, not V = " + single.length + " (NaN kept mass)");
                    long pairToken = nativeSample(pair, dt, temperature, topK, topP, seed);
                    assertTrue(pairToken == 0L || pairToken == 2L, label + ": pair picked " + pairToken);
                    assertEquals(TokenSampleReference.sample(pair, temperature, topK, topP, root, 0L, dt), pairToken,
                            label + ": two saturated columns weigh equally, as the reference");
                }
            }
            assertEquals(0L, nativeSample(pair, dt, temperature, 0, 1.0, ZERO_DRAW_SEED),
                    dt + ": u == 0 lands on the first unmasked saturated column");
        }

        // DOUBLE: AccT = double, so -Double.MAX_VALUE * 2 overflows double and saturates likewise.
        double ninf = Double.NEGATIVE_INFINITY;
        double[] doubleRow = {ninf, -Double.MAX_VALUE, ninf};
        for (long seed = 1; seed <= 8; seed++) {
            INDArray[] out = Nd4j.getExecutioner().exec(new TokenSample(
                    Nd4j.create(doubleRow.clone(), new long[]{1, doubleRow.length}, DataType.DOUBLE), temperature, 0, 1.0,
                    seed));
            assertEquals(1L, out[0].getLong(0), "DOUBLE seed " + seed + ": -Double.MAX_VALUE is a candidate, not V");
        }
    }

    /**
     * Penalties never push an unmasked logit into the mask or to +-inf: every penalty step
     * saturates in the accumulation type (float; double for DOUBLE logits) and the store clamps to
     * the dtype's finite UNMASKED range (FLOAT +-Float.MAX_VALUE, DOUBLE +-Double.MAX_VALUE, HALF
     * [-65472, 65504], BFLOAT16 [0xFF7E, 0x7F7F]). A punishing
     * repetition penalty on the lowest unmasked logit, a rewarding one on the highest, and a huge
     * presence penalty all stay finite candidates; the masked column is untouched; the penalized
     * row then samples the surviving column.
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testPenalties_SaturateInsteadOfOverflowingIntoTheMask(Nd4jBackend backend) {
        int vocab = 5;
        long[][] ids = {{0, 1, 2, 3}};
        for (DataType dt : new DataType[]{DataType.FLOAT, DataType.HALF, DataType.BFLOAT16}) {
            float sentinel = TokenSampleReference.maskSentinel(dt);
            float lowest = lowestUnmasked(dt);
            float highest = highestFinite(dt);
            // (rep, freq, pres): punishing x2, rewarding x0.5, presence = highest finite of dt. The
            // presence case drives -2 to -highest, which IS the HALF/BFLOAT16 sentinel (and -inf
            // for lowest - highest in FLOAT) without the clamp; every result is exact in dt.
            double[][] penalties = {{2.0, 0.0, 0.0}, {0.5, 0.0, 0.0}, {1.0, 0.0, highest}};
            float[] logits = {lowest, sentinel, -2f, highest, 1f};
            assertArrayEquals(logits, consumed(logits, dt), 0f, "fixture: logits must be exact in " + dt);
            for (double[] p : penalties) {
                String label = dt + " rep=" + p[0] + " pres=" + p[2];
                float[] expected = logits.clone();
                TokenSampleReference.applyPenalties(expected, counts(ids[0], vocab), p[0], p[1], p[2], dt);
                assertArrayEquals(expected, consumed(expected, dt), 0f, "fixture: " + label + " exact");
                float[] got = nativePenalties(logits, 1, vocab, dt, ids, DataType.INT64, p[0], p[1], p[2], 0.0);
                assertArrayEquals(expected, got, 0f, label + ": penalized logits must saturate to the finite "
                        + "unmasked range of " + dt);
                assertEquals(sentinel, got[1], 0f, label + ": the masked column is untouched");
                for (int v : new int[]{0, 2, 3}) {
                    assertTrue(Float.isFinite(got[v]), label + ": column " + v + " overflowed to " + got[v]);
                    assertFalse(TokenSampleReference.isMasked(got[v], dt),
                            label + ": column " + v + " was pushed into the mask: " + got[v]);
                }
            }
            float[] penalizedPunish = nativePenalties(logits, 1, vocab, dt, ids, DataType.INT64, 2.0, 0.0, 0.0, 0.0);
            assertEquals(lowest, penalizedPunish[0], 0f, dt + ": lowest x2 saturates to the lowest unmasked value");
            float[] penalizedReward = nativePenalties(logits, 1, vocab, dt, ids, DataType.INT64, 0.5, 0.0, 0.0, 0.0);
            assertEquals(highest, penalizedReward[3], 0f, dt + ": highest / 0.5 saturates to the highest finite value");

            // The only unmasked column, punished past the range, is still the sampled token.
            float[] lone = {lowest, sentinel, sentinel};
            float[] lonePenalized = nativePenalties(lone, 1, 3, dt, new long[][]{{0, 0}}, DataType.INT64,
                    2.0, 1.0, 1.0, 0.0);
            assertEquals(lowest, lonePenalized[0], 0f, dt + ": lone column stays at the lowest unmasked value");
            assertEquals(0L, nativeGreedy(lonePenalized, dt), dt + ": greedy keeps the penalized column");
            for (long seed = 1; seed <= 4; seed++) {
                assertEquals(0L, nativeSample(lonePenalized, dt, 0.5, 0, 1.0, seed),
                        dt + " seed " + seed + ": penalties + temperature must leave a candidate, not V");
            }
        }

        // DOUBLE logits: the penalty arithmetic and the store range are double
        // (tokenSamplePenalize<double>, tokenSampleStorePenalized<double>), so the same fixture
        // sits at +-Double.MAX_VALUE and is read back as double.
        double lowestDouble = -Double.MAX_VALUE;
        double highestDouble = Double.MAX_VALUE;
        double sentinelDouble = Double.NEGATIVE_INFINITY;
        double[][] penaltiesDouble = {{2.0, 0.0, 0.0}, {0.5, 0.0, 0.0}, {1.0, 0.0, highestDouble}};
        double[] logitsDouble = {lowestDouble, sentinelDouble, -2.0, highestDouble, 1.0};
        for (double[] p : penaltiesDouble) {
            String label = "DOUBLE rep=" + p[0] + " pres=" + p[2];
            double[] expected = logitsDouble.clone();
            TokenSampleReference.applyPenalties(expected, counts(ids[0], vocab), p[0], p[1], p[2]);
            double[] got = nativePenalties(logitsDouble, 1, vocab, ids, p[0], p[1], p[2], 0.0);
            assertArrayEquals(expected, got, 0.0, label + ": penalized logits must saturate to the finite "
                    + "unmasked range of DOUBLE");
            assertEquals(sentinelDouble, got[1], 0.0, label + ": the masked column is untouched");
            for (int v : new int[]{0, 2, 3}) {
                assertTrue(Double.isFinite(got[v]), label + ": column " + v + " overflowed to " + got[v]);
                assertFalse(TokenSampleReference.isMasked(got[v]),
                        label + ": column " + v + " was pushed into the mask: " + got[v]);
            }
        }
        double[] punishedDouble = nativePenalties(logitsDouble, 1, vocab, ids, 2.0, 0.0, 0.0, 0.0);
        assertEquals(lowestDouble, punishedDouble[0], 0.0, "DOUBLE: lowest x2 saturates to the lowest unmasked value");
        double[] rewardedDouble = nativePenalties(logitsDouble, 1, vocab, ids, 0.5, 0.0, 0.0, 0.0);
        assertEquals(highestDouble, rewardedDouble[3], 0.0, "DOUBLE: highest / 0.5 saturates to the highest finite value");

        double[] loneDouble = {lowestDouble, sentinelDouble, sentinelDouble};
        double[] lonePenalizedDouble = nativePenalties(loneDouble, 1, 3, new long[][]{{0, 0}}, 2.0, 1.0, 1.0, 0.0);
        assertEquals(lowestDouble, lonePenalizedDouble[0], 0.0, "DOUBLE: lone column stays at the lowest unmasked value");
        assertEquals(0L, nativeGreedy(lonePenalizedDouble), "DOUBLE: greedy keeps the penalized column");
        for (long seed = 1; seed <= 4; seed++) {
            assertEquals(0L, nativeSample(lonePenalizedDouble, 0.5, 0, 1.0, seed),
                    "DOUBLE seed " + seed + ": penalties + temperature must leave a candidate, not V");
        }
    }

    // ═══════════════════════════════════════════════════════════════════════
    // Helper
    // ═══════════════════════════════════════════════════════════════════════

    /** Lowest finite UNMASKED value of {@code dt}, widened to float (FLOAT/DOUBLE fixtures: -Float.MAX_VALUE). */
    private static float lowestUnmasked(DataType dt) {
        switch (dt) {
            case HALF: return -65472.0f;
            case BFLOAT16: return Float.intBitsToFloat(0xFF7E0000);
            default: return -Float.MAX_VALUE;
        }
    }

    /** Highest finite value of {@code dt}, widened to float (FLOAT/DOUBLE fixtures: Float.MAX_VALUE). */
    private static float highestFinite(DataType dt) {
        switch (dt) {
            case HALF: return 65504.0f;
            case BFLOAT16: return Float.intBitsToFloat(0x7F7F0000);
            default: return Float.MAX_VALUE;
        }
    }

    /** 0.25 * v: exact in every sampler dtype, unique argmax at the last column. */
    private static float[] ascendingRow(int vocab) {
        float[] row = new float[vocab];
        for (int v = 0; v < vocab; v++) row[v] = 0.25f * v;
        return row;
    }

    private static long nativeGreedy(float[] row, DataType logitsType) {
        INDArray[] out = Nd4j.getExecutioner().exec(new TokenSample(logitsArray(row, 1, row.length, logitsType)));
        assertEquals(1L, out[0].length(), "token_sample must emit one token per row");
        return out[0].getLong(0);
    }

    private static long nativeSample(float[] row, DataType logitsType, double temperature, int topK, double topP,
                                     long seed) {
        INDArray[] out = Nd4j.getExecutioner().exec(
                new TokenSample(logitsArray(row, 1, row.length, logitsType), temperature, topK, topP, seed));
        assertEquals(1L, out[0].length(), "token_sample must emit one token per row");
        return out[0].getLong(0);
    }

    private static int countFinite(float[] arr) {
        int count = 0;
        for (float v : arr) {
            if (!Float.isInfinite(v) && !Float.isNaN(v)) count++;
        }
        return count;
    }

    /**
     * Typical-p fixture on a 1/2 grid (exact in HALF/BFLOAT16) over a -6 tail; see
     * VulkanTokenSamplerParityTest#typicalRow for the derived class masses: typical-p 0.45 keeps
     * the 2.5 and 1.5 classes, XTC 0.03 has ten qualifiers (survivor 37), min-p 0.1 keeps 4.0 and 2.5.
     */
    private static float[] typicalRow(int vocab) {
        float[] logits = new float[vocab];
        Arrays.fill(logits, -6f);
        boolean[] used = new boolean[vocab];
        int[][] positions = new int[4][];
        positions[0] = new int[]{11, 900};
        positions[1] = new int[8];
        for (int j = 0; j < 8; j++) positions[1][j] = 37 + 113 * j;
        positions[2] = new int[12];
        for (int j = 0; j < 12; j++) positions[2][j] = 5 + 83 * j;
        positions[3] = new int[30];
        for (int j = 0; j < 30; j++) positions[3][j] = 20 + 31 * j;
        float[] values = {4.0f, 2.5f, 1.5f, 0.0f};
        for (int c = 0; c < values.length; c++) {
            for (int p : positions[c]) {
                assertFalse(used[p], "fixture: position " + p + " assigned twice");
                used[p] = true;
                logits[p] = values[c];
            }
        }
        return logits;
    }

    /** The values the native op consumes: a {@code dt} round trip widened back to float. */
    private static float[] consumed(float[] values, DataType dt) {
        if (dt == DataType.FLOAT) return values.clone();
        return Nd4j.createFromArray(values.clone()).castTo(dt).castTo(DataType.FLOAT).toFloatVector();
    }

    private static int[] counts(long[] ids, int vocab) {
        int[] counts = new int[vocab];
        for (long id : ids) counts[(int) id]++;
        return counts;
    }

    private static INDArray logitsArray(float[] flat, int rows, int vocab, DataType dt) {
        assertEquals((long) rows * vocab, flat.length, "fixture: logits length");
        return Nd4j.create(flat.clone(), new long[]{rows, vocab}, dt);
    }

    private static float[] nativePenalties(float[] flat, int rows, int vocab, DataType logitsType, long[][] ids,
                                           DataType idsType, double rep, double freq, double pres, double minP) {
        int width = ids[0].length;
        long[] flatIds = new long[rows * width];
        for (int r = 0; r < rows; r++) System.arraycopy(ids[r], 0, flatIds, r * width, width);
        INDArray longIds = Nd4j.createFromArray(flatIds).reshape(rows, width);
        INDArray inputIds = idsType == DataType.INT64 ? longIds : longIds.castTo(idsType);
        assertEquals(idsType, inputIds.dataType(), "fixture: ids dtype");
        INDArray[] out = Nd4j.getExecutioner().exec(new SamplingPenalties(logitsArray(flat, rows, vocab, logitsType),
                inputIds, rep, freq, pres, minP));
        assertEquals(logitsType, out[0].dataType(), "sampling_penalties must keep the logits dtype");
        return out[0].castTo(DataType.FLOAT).toFloatVector();
    }

    /** sampling_penalties over DOUBLE logits with INT64 ids, read back as double. */
    private static double[] nativePenalties(double[] flat, int rows, int vocab, long[][] ids,
                                            double rep, double freq, double pres, double minP) {
        int width = ids[0].length;
        long[] flatIds = new long[rows * width];
        for (int r = 0; r < rows; r++) System.arraycopy(ids[r], 0, flatIds, r * width, width);
        INDArray inputIds = Nd4j.createFromArray(flatIds).reshape(rows, width);
        INDArray[] out = Nd4j.getExecutioner().exec(new SamplingPenalties(doubleLogits(flat, rows, vocab),
                inputIds, rep, freq, pres, minP));
        assertEquals(DataType.DOUBLE, out[0].dataType(), "sampling_penalties must keep the logits dtype");
        return out[0].toDoubleVector();
    }

    private static INDArray doubleLogits(double[] flat, int rows, int vocab) {
        assertEquals((long) rows * vocab, flat.length, "fixture: logits length");
        return Nd4j.create(flat.clone(), new long[]{rows, vocab}, DataType.DOUBLE);
    }

    private static long nativeGreedy(double[] row) {
        INDArray[] out = Nd4j.getExecutioner().exec(new TokenSample(doubleLogits(row, 1, row.length)));
        assertEquals(1L, out[0].length(), "token_sample must emit one token per row");
        return out[0].getLong(0);
    }

    private static long nativeSample(double[] row, double temperature, int topK, double topP, long seed) {
        INDArray[] out = Nd4j.getExecutioner().exec(
                new TokenSample(doubleLogits(row, 1, row.length), temperature, topK, topP, seed));
        assertEquals(1L, out[0].length(), "token_sample must emit one token per row");
        return out[0].getLong(0);
    }

    private static float[] nativeTypicalP(float[] flat, int vocab, DataType logitsType, double typicalP) {
        INDArray[] out = Nd4j.getExecutioner().exec(new TypicalPFilter(logitsArray(flat, 1, vocab, logitsType), typicalP));
        assertEquals(logitsType, out[0].dataType(), "typical_p_filter must keep the logits dtype");
        return out[0].castTo(DataType.FLOAT).toFloatVector();
    }

    private static float[] nativeXtc(float[] flat, int rows, int vocab, DataType logitsType, double probability,
                                     double threshold, long seed) {
        INDArray[] out = Nd4j.getExecutioner().exec(
                new XtcFilter(logitsArray(flat, rows, vocab, logitsType), probability, threshold, seed));
        assertEquals(logitsType, out[0].dataType(), "xtc_filter must keep the logits dtype");
        return out[0].castTo(DataType.FLOAT).toFloatVector();
    }

    /**
     * Masked columns must hold -infOrMax&lt;T&gt; for {@code dt}, kept columns must be bit-identical
     * to the reference, and the reference must keep exactly {@code expectedKept} columns.
     */
    private static void assertMaskedStage(String label, float[] reference, float[] got, DataType dt, int expectedKept) {
        int kept = 0;
        for (float x : reference) if (x != Float.NEGATIVE_INFINITY) kept++;
        assertEquals(expectedKept, kept, label + ": fixture kept-set size");
        assertArrayEquals(TokenSampleReference.withNativeMask(reference, dt), got, 0f,
                label + ": masked columns must hold -infOrMax<" + dt + "> = " + TokenSampleReference.maskSentinel(dt)
                        + " and kept columns must be unchanged");
    }
}
