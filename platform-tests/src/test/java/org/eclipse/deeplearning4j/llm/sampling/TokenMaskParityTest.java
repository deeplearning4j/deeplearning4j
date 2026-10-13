/*
 *  ******************************************************************************
 *  *
 *  *
 *  * This program and the accompanying materials are made available under the
 *  * terms of the Apache License, Version 2.0 which is available at
 *  * https://www.apache.org/licenses/LICENSE-2.0.
 *  *
 *  * See the NOTICE file distributed with this work for additional
 *  * information regarding copyright ownership.
 *  * Unless required by applicable law or agreed to in writing, software
 *  * distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
 *  * WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
 *  * License for the specific language governing permissions and limitations
 *  * under the License.
 *  *
 *  * SPDX-License-Identifier: Apache-2.0
 *  ******************************************************************************
 */
package org.eclipse.deeplearning4j.llm.sampling;

import org.eclipse.deeplearning4j.llm.generation.sampling.SampledTokenContract;
import org.eclipse.deeplearning4j.llm.generation.sampling.SamplerUtils;
import org.eclipse.deeplearning4j.llm.generation.sampling.SamplingConfig;
import org.eclipse.deeplearning4j.llm.generation.sampling.StopTokenSuppression;
import org.eclipse.deeplearning4j.llm.generation.sampling.TokenCandidates;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.execution.DynamicShapePlanExecutor;
import org.nd4j.common.tests.tags.NativeTag;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.BaseNd4jTestWithBackends;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.device.DeviceType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.api.ops.impl.transforms.custom.SamplingPenalties;
import org.nd4j.linalg.api.ops.impl.transforms.custom.TokenSample;
import org.nd4j.linalg.api.ops.impl.transforms.custom.TypicalPFilter;
import org.nd4j.linalg.api.ops.impl.transforms.custom.XtcFilter;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;

import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.Map;
import java.util.Random;
import java.util.function.Supplier;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Op-level contract of the optional INT32 token mask (packed allow-bits, {@code ceil(V/32)} words,
 * shape {@code [W]} shared or {@code [rows, W]} per row) on {@code token_sample} (input 1),
 * {@code sampling_penalties} (input 2), {@code typical_p_filter} (input 1) and
 * {@code xtc_filter} (input 1): every masked launch equals the same launch over a host-masked
 * copy (cleared columns at the dtype sentinel: -inf FLOAT, -65504 HALF, -max BFLOAT16), bit for
 * bit, greedy and sampled, FLOAT / HALF / BFLOAT16. Plus the all-masked no-candidate id
 * {@code V}, malformed-mask rejection, the device candidate ranking ({@link TokenCandidates})
 * against its host reference, the {@link SamplerUtils} mask helpers, and a SameDiff graph of the
 * masked ops run repeatedly with DSP auto-compile so the compiled-plan replay (the Vulkan
 * lowering on the Vulkan backend) re-reads a changing mask.
 *
 * <p>Runs on whichever backend the test profile selects (CPU, CUDA, Vulkan).</p>
 */
@NativeTag
@Tag(TagNames.SAMEDIFF)
public class TokenMaskParityTest extends BaseNd4jTestWithBackends {

    private static final DataType[] DTYPES = {DataType.FLOAT, DataType.HALF, DataType.BFLOAT16};
    /** Three mask words; the last one only partially used (bits 70..95 lie past V). */
    private static final int V = 70;
    private static final int W = TokenSample.tokenMaskWords(V);

    @Override
    public char ordering() {
        return 'c';
    }

    // ---------------------------------------------------------------------------------------------
    // Fixtures
    // ---------------------------------------------------------------------------------------------

    private static float[][] randomRows(int rows, int vocab, long seed) {
        Random random = new Random(seed);
        float[][] values = new float[rows][vocab];
        for (float[] row : values) {
            for (int v = 0; v < vocab; v++) {
                row[v] = (float) (random.nextGaussian() * 3.0);
            }
        }
        return values;
    }

    /** {@code count} distinct ids in {@code [0, vocab)} including one from every mask word. */
    private static int[] allowedIds(int vocab, int count, long seed) {
        Random random = new Random(seed);
        int words = TokenSample.tokenMaskWords(vocab);
        boolean[] chosen = new boolean[vocab];
        int[] ids = new int[count];
        int n = 0;
        for (int w = 0; w < words && n < count; w++) {
            int id = Math.min(vocab - 1, w * 32 + random.nextInt(32));
            if (!chosen[id]) {
                chosen[id] = true;
                ids[n++] = id;
            }
        }
        while (n < count) {
            int id = random.nextInt(vocab);
            if (!chosen[id]) {
                chosen[id] = true;
                ids[n++] = id;
            }
        }
        return ids;
    }

    /** Host reference: cleared columns of each row at the dtype mask sentinel. */
    private static float[][] maskedRows(float[][] values, int[][] rowWords, DataType dtype) {
        float sentinel = (float) SampledTokenContract.maskSentinel(dtype);
        float[][] out = new float[values.length][];
        for (int r = 0; r < values.length; r++) {
            out[r] = values[r].clone();
            for (int v = 0; v < out[r].length; v++) {
                if (!TokenSample.tokenMaskAllows(rowWords[r], v)) {
                    out[r][v] = sentinel;
                }
            }
        }
        return out;
    }

    private static int[][] sameWords(int rows, int[] words) {
        int[][] out = new int[rows][];
        Arrays.fill(out, words);
        return out;
    }

    private static INDArray matrix(float[][] values, DataType dtype) {
        return Nd4j.createFromArray(values).castTo(dtype);
    }

    private static INDArray first(DynamicCustomOp op) {
        INDArray[] out = Nd4j.exec(op);
        return out[0];
    }

    private static float[] flat(INDArray array) {
        return array.ravel().toFloatVector();
    }

    private static void assertBitsEqual(float[] expected, float[] actual, String context) {
        assertEquals(expected.length, actual.length, context + ": length");
        for (int i = 0; i < expected.length; i++) {
            if (Float.floatToIntBits(expected[i]) != Float.floatToIntBits(actual[i])) {
                fail(context + ": element " + i + " expected " + expected[i] + " but was " + actual[i]);
            }
        }
    }

    /** Masked columns of every row hold a masked value (at or below the dtype sentinel). */
    private static void assertMaskedColumns(float[] flatOut, int rows, int vocab, int[][] rowWords,
                                            DataType dtype, String context) {
        for (int r = 0; r < rows; r++) {
            for (int v = 0; v < vocab; v++) {
                if (!TokenSample.tokenMaskAllows(rowWords[r], v)) {
                    float value = flatOut[r * vocab + v];
                    assertTrue(SampledTokenContract.isMasked(value, dtype),
                            context + ": row " + r + " column " + v + " is cleared but holds " + value);
                }
            }
        }
    }

    /** One masked-mask layout: the device array and the per-row words it means. */
    private static final class Layout {
        final String name;
        final Supplier<INDArray> mask;
        final int[][] rowWords;

        Layout(String name, Supplier<INDArray> mask, int[][] rowWords) {
            this.name = name;
            this.mask = mask;
            this.rowWords = rowWords;
        }
    }

    private static Layout[] layouts(int rows) {
        int[] shared = TokenSample.packTokenMask(V, allowedIds(V, 9, 5));
        int[][] perRow = new int[rows][];
        for (int r = 0; r < rows; r++) {
            perRow[r] = TokenSample.packTokenMask(V, allowedIds(V, 7 + r, 100 + r));
        }
        return new Layout[]{
                new Layout("shared [W]", () -> Nd4j.createFromArray(shared), sameWords(rows, shared)),
                new Layout("shared [1, W]", () -> Nd4j.createFromArray(new int[][]{shared}), sameWords(rows, shared)),
                new Layout("per-row [rows, W]", () -> Nd4j.createFromArray(perRow), perRow)
        };
    }

    // ---------------------------------------------------------------------------------------------
    // token_sample
    // ---------------------------------------------------------------------------------------------

    /** Greedy and sampled token_sample with the mask == token_sample over the host-masked copy. */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void tokenSampleMaskMatchesMaskedCopy(Nd4jBackend backend) {
        final int rows = 3;
        float[][] values = randomRows(rows, V, 42L);
        double[][] params = {
                // temperature, topK, topP
                {0.0, 0, 0.0},
                {1.0, 0, 0.0},
                {0.8, 5, 0.9},
                {1.3, 3, 0.0}
        };
        for (DataType dtype : DTYPES) {
            for (Layout layout : layouts(rows)) {
                try (INDArray logits = matrix(values, dtype);
                     INDArray masked = matrix(maskedRows(values, layout.rowWords, dtype), dtype);
                     INDArray mask = layout.mask.get()) {
                    for (double[] p : params) {
                        for (long seed = 1; seed <= (p[0] == 0.0 ? 1 : 12); seed++) {
                            String context = dtype + " " + layout.name + " t=" + p[0] + " k=" + p[1]
                                    + " p=" + p[2] + " seed=" + seed;
                            long[] actual = first(new TokenSample(logits, p[0], (int) p[1], p[2], seed)
                                    .withTokenMask(mask)).toLongVector();
                            long[] expected = first(new TokenSample(masked, p[0], (int) p[1], p[2], seed))
                                    .toLongVector();
                            assertArrayEquals(expected, actual, context);
                            for (int r = 0; r < rows; r++) {
                                assertTrue(actual[r] >= 0 && actual[r] < V, context + ": row " + r + " id " + actual[r]);
                                assertTrue(TokenSample.tokenMaskAllows(layout.rowWords[r], (int) actual[r]),
                                        context + ": row " + r + " picked cleared id " + actual[r]);
                            }
                        }
                    }
                }
            }
        }
    }

    /** A fully cleared row is the no-candidate id {@code V}; the other rows still pick. */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void allMaskedRowReturnsNoCandidateId(Nd4jBackend backend) {
        float[][] values = randomRows(2, V, 7L);
        int[][] words = {new int[W], TokenSample.packTokenMask(V, 65)};
        for (DataType dtype : DTYPES) {
            try (INDArray logits = matrix(values, dtype);
                 INDArray perRow = Nd4j.createFromArray(words);
                 INDArray none = Nd4j.createFromArray(new int[W]);
                 INDArray single = Nd4j.createFromArray(values[0]).castTo(dtype)) {
                for (double temperature : new double[]{0.0, 1.0}) {
                    String context = dtype + " t=" + temperature;
                    assertArrayEquals(new long[]{V, 65},
                            first(new TokenSample(logits, temperature, 0, 0.0, 3L).withTokenMask(perRow)).toLongVector(),
                            context + ": per-row mask");
                    assertArrayEquals(new long[]{V, V},
                            first(new TokenSample(logits, temperature, 0, 0.0, 3L).withTokenMask(none)).toLongVector(),
                            context + ": shared empty mask");
                    assertEquals(V, first(new TokenSample(single, temperature, 0, 0.0, 3L).withTokenMask(none)).getLong(0),
                            context + ": rank-1 row");
                }
            }
        }
    }

    /** Bits past V in the last word are ignored by every masked op. */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void bitsPastVocabularyAreIgnored(Nd4jBackend backend) {
        final int vocab = 40;
        float[][] values = randomRows(2, vocab, 11L);
        int[] exact = {-1, 0xFF};
        int[] padded = {-1, -1};
        for (DataType dtype : DTYPES) {
            try (INDArray logits = matrix(values, dtype);
                 INDArray exactMask = Nd4j.createFromArray(exact);
                 INDArray paddedMask = Nd4j.createFromArray(padded);
                 INDArray history = Nd4j.createFromArray(new long[]{1, 39})) {
                for (double temperature : new double[]{0.0, 1.0}) {
                    assertArrayEquals(
                            first(new TokenSample(logits, temperature, 0, 0.0, 9L).withTokenMask(exactMask)).toLongVector(),
                            first(new TokenSample(logits, temperature, 0, 0.0, 9L).withTokenMask(paddedMask)).toLongVector(),
                            dtype + " t=" + temperature);
                }
                assertBitsEqual(
                        flat(first(new SamplingPenalties(logits, history, 1.2, 0.0, 0.0, 0.1).withTokenMask(exactMask))),
                        flat(first(new SamplingPenalties(logits, history, 1.2, 0.0, 0.0, 0.1).withTokenMask(paddedMask))),
                        dtype + " sampling_penalties");
                assertBitsEqual(flat(logits),
                        flat(first(new SamplingPenalties(logits, history, 1.0, 0.0, 0.0, 0.0).withTokenMask(paddedMask))),
                        dtype + ": an all-allowed mask is a plain copy");
            }
        }
    }

    // ---------------------------------------------------------------------------------------------
    // Filter ops
    // ---------------------------------------------------------------------------------------------

    /**
     * sampling_penalties / typical_p_filter / xtc_filter with the mask == the same op over the
     * host-masked copy (also with the stop-suppression tail), and every cleared column masked.
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void filterOpsWithMaskMatchMaskedCopy(Nd4jBackend backend) {
        final int rows = 3;
        float[][] values = randomRows(rows, V, 23L);
        for (DataType dtype : DTYPES) {
            for (Layout layout : layouts(rows)) {
                int allowedStop = firstAllowed(layout.rowWords[0]);
                try (INDArray logits = matrix(values, dtype);
                     INDArray masked = matrix(maskedRows(values, layout.rowWords, dtype), dtype);
                     INDArray mask = layout.mask.get();
                     INDArray history = Nd4j.createFromArray(new long[]{allowedStop, 2, 40, 2, 69})) {
                    String context = dtype + " " + layout.name;

                    float[] penalties = flat(first(new SamplingPenalties(logits, history, 1.3, 0.2, 0.1, 0.05)
                            .withTokenMask(mask)));
                    assertBitsEqual(flat(first(new SamplingPenalties(masked, history, 1.3, 0.2, 0.1, 0.05))),
                            penalties, context + " sampling_penalties");
                    assertMaskedColumns(penalties, rows, V, layout.rowWords, dtype, context + " sampling_penalties");

                    float[] typical = flat(first(new TypicalPFilter(logits, 0.9).withTokenMask(mask)));
                    assertBitsEqual(flat(first(new TypicalPFilter(masked, 0.9))), typical, context + " typical_p_filter");
                    assertMaskedColumns(typical, rows, V, layout.rowWords, dtype, context + " typical_p_filter");

                    for (long seed = 1; seed <= 6; seed++) {
                        float[] xtc = flat(first(new XtcFilter(logits, 1.0, 0.05, seed).withTokenMask(mask)));
                        assertBitsEqual(flat(first(new XtcFilter(masked, 1.0, 0.05, seed))), xtc,
                                context + " xtc_filter seed " + seed);
                        assertMaskedColumns(xtc, rows, V, layout.rowWords, dtype, context + " xtc_filter");
                    }

                    // Mask, then the stop-suppression tail: same as the tail over the masked copy.
                    float[] suppressed = flat(first(new TypicalPFilter(logits, 0.95).withTokenMask(mask)
                            .withStopTokenSuppression(2, 0, allowedStop)));
                    assertBitsEqual(flat(first(new TypicalPFilter(masked, 0.95)
                            .withStopTokenSuppression(2, 0, allowedStop))), suppressed, context + " mask + stop tail");
                    for (int r = 0; r < rows; r++) {
                        assertTrue(SampledTokenContract.isMasked(suppressed[r * V + allowedStop], dtype),
                                context + ": the suppressed stop id must be masked in row " + r);
                    }
                }
            }
        }
    }

    /** Rank-3 sampling_penalties masks only the last sequence position, per batch row. */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void rank3PenaltiesMaskLastPosition(Nd4jBackend backend) {
        final int batch = 2;
        final int seqLen = 3;
        final int vocab = 40;
        final int words = TokenSample.tokenMaskWords(vocab);
        float[][] rows = randomRows(batch * seqLen, vocab, 31L);
        int[][] rowWords = {
                TokenSample.packTokenMask(vocab, 1, 17, 33, 39),
                TokenSample.packTokenMask(vocab, 0, 31, 32)
        };
        for (DataType dtype : DTYPES) {
            float sentinel = (float) SampledTokenContract.maskSentinel(dtype);
            float[] input = new float[batch * seqLen * vocab];
            float[] reference = new float[input.length];
            for (int b = 0; b < batch; b++) {
                for (int s = 0; s < seqLen; s++) {
                    for (int v = 0; v < vocab; v++) {
                        int at = (b * seqLen + s) * vocab + v;
                        input[at] = rows[b * seqLen + s][v];
                        boolean cleared = s == seqLen - 1 && !TokenSample.tokenMaskAllows(rowWords[b], v);
                        reference[at] = cleared ? sentinel : input[at];
                    }
                }
            }
            try (INDArray logits = Nd4j.create(input, new long[]{batch, seqLen, vocab}, DataType.FLOAT).castTo(dtype);
                 INDArray masked = Nd4j.create(reference, new long[]{batch, seqLen, vocab}, DataType.FLOAT).castTo(dtype);
                 INDArray mask = Nd4j.createFromArray(rowWords);
                 INDArray history = Nd4j.createFromArray(new long[][]{{1, 5, 17}, {0, 0, 31}})) {
                assertEquals(words, mask.size(1));
                assertBitsEqual(flat(masked),
                        flat(first(new SamplingPenalties(logits, history, 1.0, 0.0, 0.0, 0.0).withTokenMask(mask))),
                        dtype + ": mask alone touches only the last position");
                assertBitsEqual(flat(first(new SamplingPenalties(masked, history, 1.4, 0.3, 0.2, 0.0))),
                        flat(first(new SamplingPenalties(logits, history, 1.4, 0.3, 0.2, 0.0).withTokenMask(mask))),
                        dtype + ": mask + penalties");
            }
        }
    }

    // ---------------------------------------------------------------------------------------------
    // Malformed masks
    // ---------------------------------------------------------------------------------------------

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void malformedMasksAreRejected(Nd4jBackend backend) {
        float[][] values = randomRows(2, V, 3L);
        try (INDArray logits = matrix(values, DataType.FLOAT);
             INDArray floatMask = Nd4j.zeros(DataType.FLOAT, W);
             INDArray rank3 = Nd4j.zeros(DataType.INT32, 1, 1, W);
             INDArray good = Nd4j.createFromArray(new int[W]);
             INDArray wide = Nd4j.createFromArray(new int[W + 1]);
             INDArray narrow = Nd4j.createFromArray(new int[W - 1]);
             INDArray threeRows = Nd4j.createFromArray(new int[3][W]);
             INDArray history = Nd4j.createFromArray(new long[]{1})) {
            // Java-side layout checks (TokenSample.appendTokenMask).
            assertThrows(IllegalArgumentException.class, () -> new TokenSample(logits).withTokenMask(floatMask));
            assertThrows(IllegalArgumentException.class, () -> new TokenSample(logits).withTokenMask(rank3));
            assertThrows(IllegalArgumentException.class, () -> new TokenSample(logits).withTokenMask(null));
            TokenSample twice = new TokenSample(logits).withTokenMask(good);
            assertThrows(IllegalStateException.class, () -> twice.withTokenMask(good));
            assertThrows(IllegalArgumentException.class,
                    () -> new SamplingPenalties(logits, history, 1.0, 0.0, 0.0, 0.0).withTokenMask(floatMask));
            assertThrows(IllegalArgumentException.class, () -> new TypicalPFilter(logits, 0.9).withTokenMask(rank3));
            assertThrows(IllegalArgumentException.class, () -> new XtcFilter(logits, 1.0, 0.1, 1L).withTokenMask(null));

            // Native shape checks (helpers::resolveTokenSampleMask).
            assertThrows(RuntimeException.class, () -> first(new TokenSample(logits).withTokenMask(wide)));
            assertThrows(RuntimeException.class, () -> first(new TokenSample(logits).withTokenMask(narrow)));
            assertThrows(RuntimeException.class, () -> first(new TokenSample(logits).withTokenMask(threeRows)));
            assertThrows(RuntimeException.class,
                    () -> first(new SamplingPenalties(logits, history, 1.0, 0.0, 0.0, 0.0).withTokenMask(wide)));
            assertThrows(RuntimeException.class, () -> first(new TypicalPFilter(logits, 0.9).withTokenMask(threeRows)));
            assertThrows(RuntimeException.class, () -> first(new XtcFilter(logits, 1.0, 0.1, 1L).withTokenMask(narrow)));
        }

        // Packing helpers.
        assertEquals(0, TokenSample.tokenMaskWords(0));
        assertEquals(1, TokenSample.tokenMaskWords(1));
        assertEquals(1, TokenSample.tokenMaskWords(32));
        assertEquals(2, TokenSample.tokenMaskWords(33));
        assertThrows(IllegalArgumentException.class, () -> TokenSample.tokenMaskWords(-1));
        int[] packed = TokenSample.packTokenMask(40, -1, 5, 33, 40, 99);
        assertArrayEquals(new int[]{1 << 5, 1 << 1}, packed, "out-of-range ids are ignored");
        assertTrue(TokenSample.tokenMaskAllows(packed, 33));
        assertFalse(TokenSample.tokenMaskAllows(packed, 34));
        assertFalse(TokenSample.tokenMaskAllows(packed, -1));
        assertFalse(TokenSample.tokenMaskAllows(packed, 64));
    }

    // ---------------------------------------------------------------------------------------------
    // Device candidate ranking
    // ---------------------------------------------------------------------------------------------

    /**
     * TokenCandidates over a device row == its host reference: rank order (NaN first, value desc,
     * ties to the lower id), the -inf exclusion, every NaN / +inf id, and the finite flag - with
     * ties, NaN beyond the limit (k widening), and rows without a finite value.
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void tokenCandidatesDeviceMatchesHostReference(Nd4jBackend backend) {
        Random random = new Random(17L);
        float[] ties = new float[V];
        for (int v = 0; v < V; v++) {
            ties[v] = Math.round(random.nextGaussian() * 4.0) * 0.5f;
        }
        float[] special = ties.clone();
        special[3] = Float.NaN;
        special[40] = Float.NaN;
        special[66] = Float.NaN;
        special[7] = Float.POSITIVE_INFINITY;
        special[50] = Float.POSITIVE_INFINITY;
        for (int v = 10; v < 20; v++) {
            special[v] = Float.NEGATIVE_INFINITY;
        }
        float[] manyNan = ties.clone();
        for (int v = 0; v < 8; v++) {
            manyNan[v * 9] = Float.NaN;
        }
        float[] allNegInf = new float[V];
        Arrays.fill(allNegInf, Float.NEGATIVE_INFINITY);
        float[] negInfAndNan = allNegInf.clone();
        negInfAndNan[33] = Float.NaN;
        float[] signedZeros = new float[V];
        for (int v = 0; v < V; v++) {
            signedZeros[v] = v % 2 == 0 ? 0.0f : -0.0f;
        }
        float[][] rows = {ties, special, manyNan, allNegInf, negInfAndNan, signedZeros};
        int[] limits = {0, 1, 4, 16, V};
        for (DataType dtype : DTYPES) {
            for (int c = 0; c < rows.length; c++) {
                try (INDArray device = Nd4j.createFromArray(rows[c]).castTo(dtype)) {
                    // A [1, V] view of the same buffer (owned by `device`).
                    INDArray deviceRow2 = device.reshape(1, V);
                    float[] host = device.toFloatVector();
                    for (int limit : limits) {
                        String context = dtype + " row " + c + " limit " + limit;
                        TokenCandidates expected = TokenCandidates.rank(host, limit);
                        assertSameCandidates(expected, TokenCandidates.rank(device, limit), context + " [V]");
                        assertSameCandidates(expected, TokenCandidates.rank(deviceRow2, limit), context + " [1, V]");
                        assertTrue(expected.rankedIds().length <= Math.min(limit, V), context);
                    }
                }
            }
        }
    }

    private static void assertSameCandidates(TokenCandidates expected, TokenCandidates actual, String context) {
        assertEquals(expected.vocabSize(), actual.vocabSize(), context + ": vocabSize");
        assertArrayEquals(expected.rankedIds(), actual.rankedIds(), context + ": rankedIds");
        assertBitsEqual(expected.rankedValues(), actual.rankedValues(), context + ": rankedValues");
        assertArrayEquals(expected.nanIds(), actual.nanIds(), context + ": nanIds");
        assertArrayEquals(expected.positiveInfinityIds(), actual.positiveInfinityIds(), context + ": +inf ids");
        assertEquals(expected.hasFiniteValue(), actual.hasFiniteValue(), context + ": hasFiniteValue");
    }

    // ---------------------------------------------------------------------------------------------
    // SamplerUtils mask helpers
    // ---------------------------------------------------------------------------------------------

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void samplerUtilsMaskHelpers(Nd4jBackend backend) {
        float[][] values = randomRows(1, V, 61L);
        int[] words = TokenSample.packTokenMask(V, allowedIds(V, 6, 8));
        int[][] rowWords = {words};
        SamplingConfig plain = SamplingConfig.sample(1.0, 0, 1.0);
        SamplingConfig minP = plain.toBuilder().minP(0.02).build();
        SamplingConfig penalized = plain.toBuilder().repetitionPenalty(1.2).build();
        for (DataType dtype : DTYPES) {
            try (INDArray row = Nd4j.createFromArray(values[0]).castTo(dtype);
                 INDArray mask = Nd4j.createFromArray(words)) {
                float[] before = row.toFloatVector();
                try (INDArray copy = SamplerUtils.applyTokenMaskCopy(row, mask)) {
                    assertBitsEqual(maskedRows(new float[][]{before}, rowWords, dtype)[0], copy.toFloatVector(),
                            dtype + ": applyTokenMaskCopy");
                }
                assertBitsEqual(before, row.toFloatVector(), dtype + ": the input must not be modified");
                try (INDArray copy = SamplerUtils.applyTokenMaskCopy(row, null)) {
                    assertBitsEqual(before, copy.toFloatVector(), dtype + ": no mask is a plain copy");
                }

                assertSame(mask, SamplerUtils.pickTokenMask(plain, null, mask), "no filter stage: the pick carries it");
                assertNull(SamplerUtils.pickTokenMask(minP, null, mask), "min-p carries the mask");
                assertNull(SamplerUtils.pickTokenMask(plain.toBuilder().typicalP(0.9).build(), null, mask));
                assertNull(SamplerUtils.pickTokenMask(plain.toBuilder().xtcProbability(0.5).build(), null, mask));
                assertNull(SamplerUtils.pickTokenMask(penalized, new int[]{1, 2}, mask), "penalties carry the mask");
                assertSame(mask, SamplerUtils.pickTokenMask(penalized, new int[0], mask),
                        "penalties without history launch no stage");

                assertSame(row, SamplerUtils.applyPreSampleFiltersForPick(row, plain, null, 5L,
                        StopTokenSuppression.none(), mask), "no filter stage: the row itself");
                for (long seed = 0; seed < 16; seed++) {
                    try (INDArray filtered = SamplerUtils.applyPreSampleFiltersForPick(row, minP, null, seed,
                            StopTokenSuppression.none(), mask)) {
                        assertMaskedColumns(filtered.toFloatVector(), 1, V, rowWords, dtype, dtype + " min-p stage");
                        long token = SamplerUtils.sampleFilteredToken(filtered, minP, seed, StopTokenSuppression.none(),
                                SamplerUtils.pickTokenMask(minP, null, mask));
                        assertTrue(TokenSample.tokenMaskAllows(words, (int) token), dtype + " seed " + seed + ": " + token);
                    }
                    long direct = SamplerUtils.sampleFilteredToken(row, plain, seed, StopTokenSuppression.none(), mask);
                    assertTrue(TokenSample.tokenMaskAllows(words, (int) direct), dtype + " seed " + seed + ": " + direct);
                }
                long greedy = SamplerUtils.greedyToken(row, StopTokenSuppression.none(), mask);
                assertEquals(SampledTokenContract.greedyArgmax(maskedRows(new float[][]{before}, rowWords, dtype)[0], dtype),
                        greedy, dtype + ": greedy with mask == host greedy over the masked copy");
            }
        }
    }

    // ---------------------------------------------------------------------------------------------
    // SameDiff graph: eager vs compiled-plan replay with a changing mask
    // ---------------------------------------------------------------------------------------------

    /**
     * The masked sampler ops in a SameDiff graph (the token-mask SameDiff constructors), executed
     * repeatedly with DSP auto-compile and a DIFFERENT mask each run: every run equals the eager
     * ops. On the Vulkan backend the plan must be natively compiled, so the later runs are the
     * Vulkan lowering's replay re-reading the mask buffer.
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void sameDiffMaskedOpsReplayWithChangingMask(Nd4jBackend backend) {
        final int rows = 2;
        float[][] values = randomRows(rows, V, 77L);
        long[] historyIds = {1, 33, 33, 64};
        for (DataType dtype : DTYPES) {
            SameDiff graph = SameDiff.create();
            try (INDArray logits = matrix(values, dtype);
                 INDArray history = Nd4j.createFromArray(historyIds)) {
                SDVariable logitsIn = graph.placeHolder("logits", dtype, rows, V);
                SDVariable maskIn = graph.placeHolder("mask", DataType.INT32, W);
                SDVariable historyIn = graph.placeHolder("history", DataType.INT64, historyIds.length);
                SDVariable scaled = logitsIn.mul("scaled", 1.0);
                String greedy = new TokenSample(graph, scaled, maskIn, 0.0, 0, 0.0, 0L).outputVariable().name();
                String sampled = new TokenSample(graph, scaled, maskIn, 1.0, 5, 0.0, 13L).outputVariable().name();
                String penalties = new SamplingPenalties(graph, scaled, historyIn, maskIn, 1.3, 0.1, 0.1, 0.05)
                        .outputVariable().name();
                String typical = new TypicalPFilter(graph, scaled, maskIn, 0.9).outputVariable().name();
                String xtc = new XtcFilter(graph, scaled, maskIn, 1.0, 0.05, 7L).outputVariable().name();
                graph.setDspAutoCompileEnabled(true);
                graph.setDspNativeAutoCompileEnabled(true);

                for (int run = 0; run < 8; run++) {
                    int[] words = TokenSample.packTokenMask(V, run, run + 9, 33 + run, 64 + (run % 6), 20 + 2 * run);
                    try (INDArray mask = Nd4j.createFromArray(words)) {
                        Map<String, INDArray> inputs = new LinkedHashMap<>();
                        inputs.put("logits", logits);
                        inputs.put("mask", mask);
                        inputs.put("history", history);
                        Map<String, INDArray> out = graph.output(inputs, greedy, sampled, penalties, typical, xtc);
                        String context = dtype + " run " + run;
                        assertArrayEquals(first(new TokenSample(logits, 0.0, 0, 0.0, 0L).withTokenMask(mask)).toLongVector(),
                                out.get(greedy).toLongVector(), context + ": greedy");
                        assertArrayEquals(first(new TokenSample(logits, 1.0, 5, 0.0, 13L).withTokenMask(mask)).toLongVector(),
                                out.get(sampled).toLongVector(), context + ": sampled");
                        assertBitsEqual(flat(first(new SamplingPenalties(logits, history, 1.3, 0.1, 0.1, 0.05)
                                        .withTokenMask(mask))), flat(out.get(penalties)), context + ": penalties");
                        assertBitsEqual(flat(first(new TypicalPFilter(logits, 0.9).withTokenMask(mask))),
                                flat(out.get(typical)), context + ": typical_p");
                        assertBitsEqual(flat(first(new XtcFilter(logits, 1.0, 0.05, 7L).withTokenMask(mask))),
                                flat(out.get(xtc)), context + ": xtc");
                        for (long token : out.get(greedy).toLongVector()) {
                            assertTrue(TokenSample.tokenMaskAllows(words, (int) token), context + ": greedy " + token);
                        }
                        for (long token : out.get(sampled).toLongVector()) {
                            assertTrue(TokenSample.tokenMaskAllows(words, (int) token), context + ": sampled " + token);
                        }
                    }
                }

                if (Nd4j.getBackendDeviceType() == DeviceType.VULKAN_GPU) {
                    DynamicShapePlanExecutor executor = graph.getOrCreateSession().getDynamicShapePlanExecutor();
                    assertNotNull(executor, dtype + ": Vulkan must compile the masked sampler graph");
                    assertNotNull(executor.getNativePlanHandle(), dtype + ": no native Vulkan plan");
                    assertFalse(executor.getNativePlanHandle().isNull(), dtype + ": no native Vulkan plan");
                }
            } finally {
                graph.close();
            }
        }
    }

    private static int firstAllowed(int[] words) {
        for (int v = 0; v < V; v++) {
            if (TokenSample.tokenMaskAllows(words, v)) {
                return v;
            }
        }
        throw new IllegalStateException("fixture: empty mask");
    }
}
