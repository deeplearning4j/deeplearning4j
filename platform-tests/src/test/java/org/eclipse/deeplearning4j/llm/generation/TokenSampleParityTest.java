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

package org.eclipse.deeplearning4j.llm.generation;

import org.eclipse.deeplearning4j.llm.sampling.TokenSampleReference;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.CsvSource;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.impl.transforms.custom.TokenSample;
import org.nd4j.linalg.factory.Nd4j;

import java.util.Arrays;
import java.util.HashSet;
import java.util.Random;
import java.util.Set;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Individual-op tests for the native {@code token_sample} op (temperature / top-k / top-p / greedy).
 *
 * <p>Backend-agnostic correctness properties — the same assertions must hold on CPU and CUDA. Run on
 * CUDA these verify the CUDA kernel honors top-k / top-p (ignoring them would mean
 * {@code topK=1} would <em>not</em> reliably return the argmax). Run on CPU they validate the
 * expectations themselves.</p>
 *
 * Run: {@code mvn test -Dtest=TokenSampleParityTest -Dbackend.artifactId=nd4j-cuda-12.9} (and
 * {@code -Dbackend.artifactId=nd4j-native} for the CPU sanity pass).
 */
class TokenSampleParityTest {

    private static final int V = 48;

    /** Distinct logits with a clear argmax at index 17. */
    private static float[] logitsData() {
        float[] d = new float[V];
        for (int i = 0; i < V; i++) d[i] = (float) (Math.sin(i * 1.37) * 2.0);
        d[17] = 10.0f;   // unambiguous argmax
        return d;
    }

    private static int argmax(float[] d) {
        int best = 0;
        for (int i = 1; i < d.length; i++) if (d[i] > d[best]) best = i;
        return best;
    }

    /** Indices of the n largest logits. */
    private static Set<Integer> topNSet(float[] d, int n) {
        Integer[] idx = new Integer[d.length];
        for (int i = 0; i < d.length; i++) idx[i] = i;
        java.util.Arrays.sort(idx, (a, b) -> Float.compare(d[b], d[a]));
        Set<Integer> s = new HashSet<>();
        for (int i = 0; i < n && i < idx.length; i++) s.add(idx[i]);
        return s;
    }

    private static long sample(float[] d, double temp, int topK, double topP, long seed) {
        INDArray logits = Nd4j.create(d, new long[]{1, d.length});
        TokenSample op = new TokenSample(logits, temp, topK, topP, seed);
        INDArray[] out = Nd4j.getExecutioner().exec(op);
        return out[0].getLong(0);
    }

    @Test
    void greedyReturnsArgmax() {
        float[] d = logitsData();
        int am = argmax(d);
        // greedy via temperature=0
        assertEquals(am, sample(d, 0.0, 0, 0.0, 0), "temp=0 must be argmax");
        // greedy via the no-arg-sampling ctor
        INDArray logits = Nd4j.create(d, new long[]{1, V});
        INDArray[] out = Nd4j.getExecutioner().exec(new TokenSample(logits));
        assertEquals(am, out[0].getLong(0), "greedy ctor must be argmax");
    }

    @Test
    void topK1AlwaysArgmax() {
        float[] d = logitsData();
        int am = argmax(d);
        for (long seed = 1; seed <= 64; seed++) {
            assertEquals(am, sample(d, 1.0, 1, 0.0, seed),
                    "topK=1 must collapse to argmax regardless of seed (seed=" + seed + ")");
        }
    }

    @Test
    void tinyTopPAlwaysArgmax() {
        float[] d = logitsData();
        int am = argmax(d);
        for (long seed = 1; seed <= 64; seed++) {
            assertEquals(am, sample(d, 1.0, 0, 0.001, seed),
                    "top-p≈0 nucleus is just the argmax (seed=" + seed + ")");
        }
    }

    @Test
    void topKRestrictsToTopKSet() {
        float[] d = logitsData();
        Set<Integer> top5 = topNSet(d, 5);
        for (long seed = 1; seed <= 200; seed++) {
            int tok = (int) sample(d, 2.0, 5, 0.0, seed);   // high temp = spread mass, still must stay in top-5
            assertTrue(top5.contains(tok),
                    "topK=5 sample " + tok + " must be within the top-5 set " + top5 + " (seed=" + seed + ")");
        }
    }

    @Test
    void topKTopPCombinedStaysInTopK() {
        float[] d = logitsData();
        Set<Integer> top10 = topNSet(d, 10);
        for (long seed = 1; seed <= 200; seed++) {
            int tok = (int) sample(d, 1.0, 10, 0.9, seed);
            assertTrue(top10.contains(tok),
                    "topK=10,topP=0.9 sample " + tok + " must be within the top-10 set (seed=" + seed + ")");
        }
    }

    @Test
    void batchTopK1EachRowArgmax() {
        int B = 3;
        float[][] rows = new float[B][];
        int[] am = new int[B];
        float[] flat = new float[B * V];
        for (int b = 0; b < B; b++) {
            float[] d = new float[V];
            for (int i = 0; i < V; i++) d[i] = (float) (Math.cos(i * 0.7 + b) * 2.0);
            d[(b * 7 + 3) % V] = 9.0f;         // distinct argmax per row
            rows[b] = d;
            am[b] = argmax(d);
            System.arraycopy(d, 0, flat, b * V, V);
        }
        INDArray logits = Nd4j.create(flat, new long[]{B, V});
        INDArray[] out = Nd4j.getExecutioner().exec(new TokenSample(logits, 1.0, 1, 0.0, 123));
        for (int b = 0; b < B; b++) {
            assertEquals(am[b], out[0].getLong(b), "batch row " + b + " topK=1 must be its argmax");
        }
    }

    // ------------------------------------------------------------------
    // Reference-mirror parity: these check the native CPU/CUDA op against the independent Java
    // re-derivation in TokenSampleReference (token_sample_semantics.h), not against each other.
    // ------------------------------------------------------------------

    @Test
    void largeVocabGreedyMatchesReference() {
        // Realistic LLM vocab size (e.g. Qwen-family tokenizers): exercises the exact top-k key
        // radix-select path's degenerate topK<=0 greedy branch at scale, not just the V=48 fixture.
        final int bigV = 151936;
        float[] d = new float[bigV];
        Random rnd = new Random(99);
        for (int i = 0; i < bigV; i++) d[i] = (rnd.nextFloat() - 0.5f) * 4.0f;

        int expected = TokenSampleReference.greedy(d);
        assertEquals(expected, sample(d, 0.0, 0, 0.0, 0),
                "large-V (" + bigV + ") greedy must match the independent Java reference argmax");
    }

    @Test
    void greedyHandlesTiesLowestIndexWins() {
        float[] d = new float[8];
        Arrays.fill(d, 3.0f);
        d[2] = 5.0f;
        d[5] = 5.0f; // exact tie between index 2 and 5 at the row max
        long actual = sample(d, 0.0, 0, 0.0, 0);
        assertEquals(2, actual, "tie at the max value must resolve to the LOWER index");
        assertEquals(TokenSampleReference.greedy(d), actual);
    }

    @Test
    void greedyHandlesNegativeInfinityMasking() {
        float[] d = logitsData();
        d[17] = Float.NEGATIVE_INFINITY; // mask out the normal unambiguous argmax
        int expected = TokenSampleReference.greedy(d);
        assertEquals(expected, sample(d, 0.0, 0, 0.0, 0),
                "greedy must skip a -inf-masked former-argmax and match the reference");
    }

    @Test
    void greedyAllEqualRowsPicksIndexZero() {
        float[] d = new float[32];
        Arrays.fill(d, 1.0f);
        assertEquals(0, sample(d, 0.0, 0, 0.0, 0),
                "an all-equal row must resolve to index 0 under the lowest-index tie rule");
        assertEquals(TokenSampleReference.greedy(d), sample(d, 0.0, 0, 0.0, 0));
    }

    @Test
    void seededSamplingMatchesReferenceExactly() {
        // topK/topP/temperature all active: exercises the full pipeline (exact-key top-k, top-p
        // nucleus with value-based tie-keeping, index-order CDF scan) against the reference.
        // Seeds landing within epsilon of a CDF boundary are skipped: a sub-ULP difference between
        // this JVM's Math.exp and the native sd::math::sd_exp could legitimately flip the pick
        // there, which is a known, accepted float-precision limitation (see
        // TokenSampleReference#nearCdfBoundary), not a correctness bug.
        float[] d = logitsData();
        int matched = 0, skipped = 0;
        for (long seed = 1; seed <= 500; seed++) {
            if (TokenSampleReference.nearCdfBoundary(d, 1.0, 10, 0.9, seed, 0, 1e-4f)) {
                skipped++;
                continue;
            }
            int expected = TokenSampleReference.sample(d, 1.0, 10, 0.9, seed, 0);
            long actual = sample(d, 1.0, 10, 0.9, seed);
            assertEquals(expected, actual, "seed=" + seed + " must match the independent Java reference");
            matched++;
        }
        assertTrue(matched > 400,
                "expected the vast majority of 500 seeds to be clear of CDF boundaries, got matched="
                        + matched + " skipped=" + skipped);
    }

    @Test
    void uniformDrawDrivesNativeSampleExactlyOnPowerOfTwoVocab() {
        // V=256, all logits equal -> every kept probability is exactly 1/256 (a dyadic fraction),
        // so softmax/CDF-scan arithmetic is exact in float with zero rounding ambiguity. This
        // isolates the RNG draw itself: no nearCdfBoundary skipping is needed, and an exact match
        // on every seed directly confirms TokenSampleReference.uniform() picks the same bucket as
        // the native tokenSampleUniform draw actually used by the CPU/CUDA op.
        final int pow2V = 256;
        float[] d = new float[pow2V];
        for (long seed = 1; seed <= 300; seed++) {
            int expected = TokenSampleReference.sample(d, 1.0, 0, 0.0, seed, 0);
            long actual = sample(d, 1.0, 0, 0.0, seed);
            assertEquals(expected, actual,
                    "seed=" + seed + ": exact dyadic-probability vocab removes all rounding ambiguity, so "
                            + "the native sample must match the bucket implied by TokenSampleReference.uniform()");
        }
    }

    /** CPU greedy contract: start at (-inf, vocabSize). helpers/cpu/token_sample.cpp:127-130 and
     *  helpers/token_sample_semantics.h:58-63 are explicit that a masked column (logit at or
     *  below the dtype mask sentinel, which a true -inf input satisfies too) is never a greedy
     *  candidate, and an all-masked/all-NaN row returns vocabSize -- never index 0 -- matching
     *  CUDA's greedyArgmaxKernel/greedyArgmaxMergeKernel (token_sample.cu:75). Replace only on a
     *  strictly larger value: NaN and masked (-inf, which never beats a best starting at -inf)
     *  entries never satisfy `>`, so both are excluded without a separate check. */
    private static int cpuArgmax(float[] d, int from, int length) {
        float best = Float.NEGATIVE_INFINITY;
        int idx = length;
        for (int v = 0; v < length; v++) {
            if (d[from + v] > best) {
                best = d[from + v];
                idx = v;
            }
        }
        return idx;
    }

    /**
     * Greedy selection at decode vocabulary sizes, including the unit-stride vector scan's
     * tail, rank-3 last-position rows (whose row offset may break 16-byte alignment), exact
     * ties (lowest index wins), rows with no value above -inf (index vocabSize, the shared
     * native ABSENT sentinel -- never 0) and NaN entries (never selected) — all against the
     * CPU argmax contract.
     */
    @ParameterizedTest(name = "greedy vocab={0} batch={1} seq={2}")
    @CsvSource({"48,1,1", "1023,2,1", "248320,1,1", "248321,3,1", "248320,2,3", "4099,2,2"})
    void greedyMatchesCpuContractAtDecodeSizes(int vocab, int batch, int seq) {
        java.util.Random random = new java.util.Random(vocab * 31L + batch * 7L + seq);
        float[] flat = new float[batch * seq * vocab];
        for (int i = 0; i < flat.length; i++) flat[i] = (float) random.nextGaussian();
        for (int b = 0; b < batch; b++) {
            int row = (b * seq + seq - 1) * vocab;   // the position greedy selection reads
            switch (b % 3) {
                case 0: {   // exact tie at three indices: the lowest wins
                    int[] at = {vocab / 3, vocab - 1, vocab / 7};
                    for (int a : at) flat[row + a] = 50.0f;
                    flat[row] = Float.NaN;   // leading NaN must not stick
                    break;
                }
                case 1: {   // nothing above -inf, NaN mixed in: CPU returns vocabSize (ABSENT)
                    for (int v = 0; v < vocab; v++) flat[row + v] = Float.NEGATIVE_INFINITY;
                    flat[row + vocab / 2] = Float.NaN;
                    break;
                }
                default: {  // NaN just after the true maximum
                    int at = (vocab * 5) / 8;
                    flat[row + at] = 40.0f;
                    flat[row + Math.min(at + 1, vocab - 1)] = Float.NaN;
                }
            }
        }
        long[] shape = seq == 1 ? new long[]{batch, vocab} : new long[]{batch, seq, vocab};
        INDArray logits = Nd4j.create(flat, shape);
        INDArray[] out = Nd4j.getExecutioner().exec(new TokenSample(logits));
        for (int b = 0; b < batch; b++) {
            int row = (b * seq + seq - 1) * vocab;
            assertEquals(cpuArgmax(flat, row, vocab), out[0].getLong(b),
                    "vocab=" + vocab + " batch row " + b + " seq=" + seq);
        }
    }
}
