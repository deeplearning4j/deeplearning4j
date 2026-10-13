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

import org.junit.jupiter.api.Test;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.impl.transforms.custom.SamplingPenalties;
import org.nd4j.linalg.api.ops.impl.transforms.custom.TypicalPFilter;
import org.nd4j.linalg.api.ops.impl.transforms.custom.XtcFilter;
import org.nd4j.linalg.factory.Nd4j;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Parity tests for the native {@code sampling_penalties} (penalties + min-p), {@code typical_p_filter},
 * and {@code xtc_filter} declarable ops (backed by
 * {@code libnd4j/include/ops/declarable/helpers/{cpu,cuda}/sampling_penalties.*}) against the
 * independent Java re-derivation in {@link TokenSampleReference}.
 *
 * <p>Typical-p is deliberately exercised only as a general tie-keeping regression check (its
 * existing CPU/CUDA tie-keeping logic was verified, not re-derived in Java — see
 * {@code token_sample_semantics.h} and the Part-A task notes); penalties, min-p, and XTC are
 * checked for exact parity against {@link TokenSampleReference}.
 *
 * <p>Run: {@code mvn test -Dtest=TokenSamplePipelineParityTest -Dbackend.artifactId=nd4j-cuda-12.9}
 * (and {@code -Dbackend.artifactId=nd4j-native} for the CPU sanity pass).
 */
class TokenSamplePipelineParityTest {

    // ------------------------------------------------------------------
    // sampling_penalties: repetition/frequency/presence penalties (minP=0 -> no-op min-p)
    // ------------------------------------------------------------------

    @Test
    void penaltiesOnlyMatchesReference() {
        float[] base = {1f, 2f, 3f, 4f, 5f, 0f, -1f, -2f};
        int vocabSize = base.length;
        long[] seenTokenIds = {2, 2, 2, 5, 5, 7}; // token 2 seen 3x, token 5 2x, token 7 1x

        INDArray logits = Nd4j.create(base.clone(), new long[]{1, vocabSize});
        INDArray inputIds = Nd4j.createFromArray(seenTokenIds).reshape(1, seenTokenIds.length);

        double rep = 1.3, freq = 0.1, pres = 0.2, minP = 0.0; // minP=0 -> native min-p is a no-op
        SamplingPenalties op = new SamplingPenalties(logits, inputIds, rep, freq, pres, minP);
        INDArray[] out = Nd4j.getExecutioner().exec(op);
        float[] actual = out[0].toFloatVector();

        int[] counts = new int[vocabSize];
        for (long id : seenTokenIds) counts[(int) id]++;
        float[] expected = base.clone();
        TokenSampleReference.applyPenalties(expected, counts, rep, freq, pres);

        assertArrayEquals(expected, actual, 1e-5f, "penalties-only output must match the reference");
    }

    @Test
    void penaltiesAreNoOpWhenNeutral() {
        float[] base = {1f, 2f, 3f, 4f, 5f};
        INDArray logits = Nd4j.create(base.clone(), new long[]{1, base.length});
        long[] seenTokenIds = {0, 1, 2};
        INDArray inputIds = Nd4j.createFromArray(seenTokenIds).reshape(1, seenTokenIds.length);

        // repPenalty=1.0 (neutral), freq/pres=0 (neutral), minP=0 (neutral) -> output == input
        SamplingPenalties op = new SamplingPenalties(logits, inputIds, 1.0, 0.0, 0.0, 0.0);
        INDArray[] out = Nd4j.getExecutioner().exec(op);
        assertArrayEquals(base, out[0].toFloatVector(), 1e-6f, "fully-neutral penalties config must be a no-op");
    }

    // ------------------------------------------------------------------
    // sampling_penalties: min-p filter in isolation (penalties neutral)
    // ------------------------------------------------------------------

    @Test
    void minPOnlyMatchesReference() {
        float[] base = {5f, 4.5f, 3f, 1f, -1f, -3f};
        int vocabSize = base.length;
        INDArray logits = Nd4j.create(base.clone(), new long[]{1, vocabSize});
        long[] dummyIds = {0, 1, 2};
        INDArray inputIds = Nd4j.createFromArray(dummyIds).reshape(1, dummyIds.length);

        double minP = 0.1;
        // repPenalty=1.0, freq/pres=0 -> penalties are a no-op, isolating min-p.
        SamplingPenalties op = new SamplingPenalties(logits, inputIds, 1.0, 0.0, 0.0, minP);
        INDArray[] out = Nd4j.getExecutioner().exec(op);
        float[] actual = out[0].toFloatVector();

        float[] expected = base.clone();
        TokenSampleReference.applyMinP(expected, minP);

        assertArrayEquals(expected, actual, 1e-5f, "min-p-only output must match the reference");
    }

    @Test
    void minPKeepsOnlyRowMaxWhenVeryStrict() {
        float[] base = {5f, 4f, 3f, 2f, 1f};
        INDArray logits = Nd4j.create(base.clone(), new long[]{1, base.length});
        long[] dummyIds = {0};
        INDArray inputIds = Nd4j.createFromArray(dummyIds).reshape(1, 1);

        // minP close to 1.0 -> only the row max can satisfy (logit - rowMax) >= log(minP)
        double minP = 0.999999;
        SamplingPenalties op = new SamplingPenalties(logits, inputIds, 1.0, 0.0, 0.0, minP);
        INDArray[] out = Nd4j.getExecutioner().exec(op);
        float[] actual = out[0].toFloatVector();

        assertTrue(Float.isFinite(actual[0]), "row max must always survive min-p filtering");
        for (int v = 1; v < actual.length; v++) {
            assertFalse(Float.isFinite(actual[v]), "non-max token " + v + " must be masked under a near-1.0 minP");
        }
    }

    // ------------------------------------------------------------------
    // typical_p_filter: general tie-keeping regression (verify-only; not re-derived in Java)
    // ------------------------------------------------------------------

    @Test
    void typicalPKeepsExactTiesTogether() {
        // Indices 0, 1, 4 share logit 0.0 (identical probability, identical deviation from
        // entropy); 2 and 3 are far outliers. Whatever the cutoff decides for one of the tied
        // tokens must be decided identically for all three.
        float[] d = {0f, 0f, 5f, -5f, 0f};
        INDArray logits = Nd4j.create(d, new long[]{1, d.length});
        TypicalPFilter op = new TypicalPFilter(logits, 0.5);
        INDArray[] out = Nd4j.getExecutioner().exec(op);
        float[] filtered = out[0].toFloatVector();

        boolean kept0 = Float.isFinite(filtered[0]);
        boolean kept1 = Float.isFinite(filtered[1]);
        boolean kept4 = Float.isFinite(filtered[4]);
        assertEquals(kept0, kept1, "exact-tie tokens 0 and 1 must be kept/masked together");
        assertEquals(kept1, kept4, "exact-tie tokens 1 and 4 must be kept/masked together");
    }

    @Test
    void typicalPIsNoOpAtOne() {
        float[] base = {3f, 1f, -2f, 5f, 0f};
        INDArray logits = Nd4j.create(base.clone(), new long[]{1, base.length});
        TypicalPFilter op = new TypicalPFilter(logits, 1.0);
        INDArray[] out = Nd4j.getExecutioner().exec(op);
        assertArrayEquals(base, out[0].toFloatVector(), 1e-6f, "typicalP=1.0 must be a no-op");
    }

    // ------------------------------------------------------------------
    // xtc_filter: exact parity against the reference across many seeds
    // ------------------------------------------------------------------

    @Test
    void xtcFilterMatchesReferenceAcrossSeeds() {
        float[] base = {5f, 4f, 3f, 2f, 1f, 0.5f, 0.2f};
        double prob = 1.0, thr = 0.01; // always apply; all tokens qualify (softmax tail > 0.01)

        for (long seed = 1; seed <= 200; seed++) {
            INDArray logits = Nd4j.create(base.clone(), new long[]{1, base.length});
            XtcFilter op = new XtcFilter(logits, prob, thr, seed);
            INDArray[] out = Nd4j.getExecutioner().exec(op);
            float[] actual = out[0].toFloatVector();

            float[] expected = base.clone();
            long rootSeed = TokenSampleReference.resolveSeed(seed);
            TokenSampleReference.applyXtc(expected, prob, thr, rootSeed, 0);

            assertArrayEquals(expected, actual, 0.0f,
                    "seed=" + seed + ": XTC filter output must exactly match the reference");
        }
    }

    @Test
    void xtcGateNeverFiresWhenProbabilityZero() {
        float[] base = {5f, 4f, 3f, 2f, 1f};
        for (long seed = 1; seed <= 20; seed++) {
            INDArray logits = Nd4j.create(base.clone(), new long[]{1, base.length});
            XtcFilter op = new XtcFilter(logits, 0.0, 0.01, seed);
            INDArray[] out = Nd4j.getExecutioner().exec(op);
            assertArrayEquals(base, out[0].toFloatVector(), 1e-6f,
                    "seed=" + seed + ": xtcProbability=0.0 must never fire");
        }
    }
}
