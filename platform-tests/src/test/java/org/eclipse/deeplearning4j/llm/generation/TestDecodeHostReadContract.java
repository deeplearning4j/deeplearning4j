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
 *  *****************************************************************************
 */

package org.eclipse.deeplearning4j.llm.generation;

import org.eclipse.deeplearning4j.llm.generation.sampling.SamplerUtils;
import org.eclipse.deeplearning4j.llm.generation.sampling.StopTokenSuppression;
import org.eclipse.deeplearning4j.nd4j.diagnostics.HostReadCounter;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.common.config.ND4JSystemProperties;
import org.nd4j.common.tests.tags.NativeTag;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.BaseNd4jTestWithBackends;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;
import org.nd4j.linalg.indexing.NDArrayIndex;

import java.util.Arrays;
import java.util.Random;

import static org.junit.jupiter.api.Assertions.*;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * Host-read contract of the decode step: a NORMAL step (diagnostics off, a non-suspect sampled
 * id) never reads the logits row on the host - the per-step logit-health check, the debug top-5
 * and every other full-row read only run under the explicit {@code vlm.decode.diagnostics}
 * switch or on a failure/suspect step. The device replacements of the former host loops
 * ({@code topPFilter}, {@code multinomialSample}, {@code greedyTokens}, the logit-health
 * reductions and the debug top-k) are checked against plain host references.
 *
 * <p>Host reads are counted by the DataBuffer-level {@link HostReadCounter} - the one host-read
 * mechanism, ticked where a device-to-host copy actually happens. A transfer moves a whole
 * buffer, so a one-element {@code getFloat} on the logits row counts as a full-row read. The CPU
 * backend has no device copy and records no read.</p>
 */
@NativeTag
@Tag(TagNames.SAMEDIFF)
public class TestDecodeHostReadContract extends BaseNd4jTestWithBackends {

    @Override
    public char ordering() {
        return 'c';
    }

    /** True when no diagnostics switch is set for this JVM (the production default). */
    private static boolean diagnosticsSwitchesUnset() {
        return System.getProperty(ND4JSystemProperties.VLM_DECODE_DIAGNOSTICS) == null
                && System.getProperty("vlm.decode.diagnostics.kvFingerprint") == null
                && System.getProperty("vlm.decode.diagnostics.logitHealth") == null
                && System.getProperty("vlm.decode.diagnostics.autoOnFailure") == null;
    }

    private static INDArray logits3d(float[][] rows) {
        INDArray out = Nd4j.create(DataType.FLOAT, 1, rows.length, rows[0].length);
        for (int s = 0; s < rows.length; s++) {
            out.get(NDArrayIndex.point(0), NDArrayIndex.point(s), NDArrayIndex.all())
                    .assign(Nd4j.createFromArray(rows[s]));
        }
        return out;
    }

    // ─────────────────────────────────────────────────────────────────────────
    // Normal step: no logits read at all
    // ─────────────────────────────────────────────────────────────────────────

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testNormalStepNeverReadsLogitsRow(Nd4jBackend backend) {
        assumeTrue(diagnosticsSwitchesUnset(), "a decode-diagnostics switch is set for this JVM");
        // Rows wider than the health check's eight-value head, so a head readback is not a row.
        final int vocab = 64;
        float[][] rows = new float[2][vocab];
        for (int c = 0; c < vocab; c++) {
            rows[0][c] = (c % 7) - 3.0f;
            rows[1][c] = (c % 5) * 0.5f - 1.0f;
        }
        rows[1][2] = 4.0f;
        DecodeStepDiagnostics diag = new DecodeStepDiagnostics();
        INDArray logits = logits3d(rows);
        HostReadCounter.watchReadsOfAtLeast(vocab);
        try {
            HostReadCounter.Snapshot before = HostReadCounter.snapshot();
            for (int step = 0; step < 32; step++) {
                // A non-zero sampled id is never a suspect step.
                diag.diagnoseStep(step, logits, null, null, null, null, 2);
            }
            HostReadCounter.Snapshot normal = HostReadCounter.snapshot().since(before);
            assertEquals(0, normal.getReads(), "a normal decode step must not read anything on the host: " + normal);

            // A suspect step (id 0 - the collapsed-row signature) runs the device health check:
            // scalar and head readbacks only, never the row.
            before = HostReadCounter.snapshot();
            diag.diagnoseStep(32, logits, null, null, null, null, 0);
            HostReadCounter.Snapshot suspect = HostReadCounter.snapshot().since(before);
            if (Nd4j.getEnvironment().isCPU()) {
                assertEquals(0, suspect.getReads(), "the CPU backend has no device copy to read: " + suspect);
            } else {
                assertTrue(suspect.getReads() > 0, "a suspect step must run the device health check: " + suspect);
            }
            assertEquals(0, suspect.getWideReads(), "the health check must not move the logits row: " + suspect);
        } finally {
            HostReadCounter.stopWatchingWideReads();
            logits.close();
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testGenerationPipelineDiagnosticsOffByDefault(Nd4jBackend backend) {
        assumeTrue(diagnosticsSwitchesUnset(), "a decode-diagnostics switch is set for this JVM");
        // Gates the per-step debug top-5 (logTopK) and every other diagnostic-only read in
        // GenerationPipeline's decode loops.
        assertFalse(GenerationPipeline.DECODE_DIAGNOSTICS,
                "decode diagnostics must be off unless vlm.decode.diagnostics is set");
    }

    // ─────────────────────────────────────────────────────────────────────────
    // Device logit-health reductions vs host reference
    // ─────────────────────────────────────────────────────────────────────────

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testLogitHealthMatchesHostReference(Nd4jBackend backend) {
        float[] last = {0.25f, -3.0f, 7.5f, 1.0f, -0.5f, 2.0f, 0.0f, 4.0f, -6.0f, 3.0f};
        INDArray logits = logits3d(new float[][]{{9f, 9f, 9f, 9f, 9f, 9f, 9f, 9f, 9f, 9f}, last});
        try {
            DecodeStepDiagnostics.LogitHealth h = new DecodeStepDiagnostics().checkLogitHealth(0, logits, 2);
            assertEquals(DecodeStepDiagnostics.LogitHealthStatus.NORMAL, h.status);
            assertEquals(2, h.argmaxId, "argmax of the LAST position");
            assertEquals(7.5f, h.argmaxValue, 0f);
            assertEquals(-6.0f, h.min, 0f);
            assertEquals(7.5f, h.max, 0f);
            double mean = 0;
            for (float v : last) mean += v;
            assertEquals(mean / last.length, h.mean, 1e-5);
            assertEquals(last.length, h.vocabSize);
            assertArrayEquals(Arrays.copyOf(last, 8), h.firstN, 0f);
        } finally {
            logits.close();
        }

        INDArray nan = logits3d(new float[][]{{1f, Float.NaN, 2f, 0f}});
        INDArray inf = logits3d(new float[][]{{1f, Float.POSITIVE_INFINITY, 2f, 0f}});
        INDArray zero = logits3d(new float[][]{{0f, 0f, 0f, 0f}});
        try {
            DecodeStepDiagnostics diag = new DecodeStepDiagnostics();
            assertEquals(DecodeStepDiagnostics.LogitHealthStatus.HAS_NAN, diag.checkLogitHealth(0, nan, 1).status);
            assertEquals(DecodeStepDiagnostics.LogitHealthStatus.HAS_INF, diag.checkLogitHealth(0, inf, 1).status);
            assertEquals(DecodeStepDiagnostics.LogitHealthStatus.ALL_ZERO, diag.checkLogitHealth(0, zero, 1).status);
        } finally {
            nan.close();
            inf.close();
            zero.close();
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testDebugTopKSummaryIsDeviceRanking(Nd4jBackend backend) {
        float[] row = {0.5f, 3.25f, -1.0f, 8.0f, 2.0f, 6.5f, 0.0f, 4.75f, -2.0f, 1.5f};
        INDArray logits = logits3d(new float[][]{{100f, 100f, 100f, 100f, 100f, 100f, 100f, 100f, 100f, 100f}, row});
        try {
            Integer[] order = new Integer[row.length];
            for (int i = 0; i < order.length; i++) order[i] = i;
            Arrays.sort(order, (a, b) -> Float.compare(row[b], row[a]));
            StringBuilder expected = new StringBuilder();
            for (int k = 0; k < 5; k++) {
                expected.append(String.format(" %d:%.2f", order[k], (double) row[order[k]]));
            }
            assertEquals(expected.toString(),
                    GenerationPipeline.topKSummary(logits, 1, StopTokenSuppression.none()));
        } finally {
            logits.close();
        }
    }

    // ─────────────────────────────────────────────────────────────────────────
    // Device sampler helpers vs host references
    // ─────────────────────────────────────────────────────────────────────────

    /** Host reference of the nucleus filter: true = column kept. */
    private static boolean[] hostTopPKeep(float[] logits, double p) {
        double max = Double.NEGATIVE_INFINITY;
        for (float v : logits) max = Math.max(max, v);
        double[] probs = new double[logits.length];
        double sum = 0;
        for (int i = 0; i < logits.length; i++) {
            probs[i] = Math.exp(logits[i] - max);
            sum += probs[i];
        }
        for (int i = 0; i < probs.length; i++) probs[i] /= sum;
        double[] sorted = probs.clone();
        Arrays.sort(sorted);
        double cumsum = 0;
        int cutoff = sorted.length - 1;
        for (int i = 0; i < sorted.length; i++) {
            cumsum += sorted[sorted.length - 1 - i];
            if (cumsum > p) {
                cutoff = i;
                break;
            }
        }
        double threshold = sorted[sorted.length - 1 - cutoff];
        boolean[] keep = new boolean[probs.length];
        for (int i = 0; i < probs.length; i++) keep[i] = probs[i] >= threshold;
        return keep;
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testTopPFilterMatchesHostReference(Nd4jBackend backend) {
        // Probabilities 0.5 / 0.25 / 0.15 / 0.07 / 0.03 (cumsum 0.5, 0.75, 0.9, 0.97, 1.0), in two
        // column orders; every p sits well clear of a cumsum value.
        float[][] rows = {
                {(float) Math.log(0.5), (float) Math.log(0.25), (float) Math.log(0.15),
                        (float) Math.log(0.07), (float) Math.log(0.03)},
                {(float) Math.log(0.07), (float) Math.log(0.5), (float) Math.log(0.03),
                        (float) Math.log(0.15), (float) Math.log(0.25)}};
        for (double p : new double[]{0.4, 0.6, 0.8, 0.95, 0.995}) {
            INDArray logits = Nd4j.createFromArray(rows);
            INDArray filtered = SamplerUtils.topPFilter(logits, p);
            try {
                for (int r = 0; r < rows.length; r++) {
                    boolean[] keep = hostTopPKeep(rows[r], p);
                    for (int c = 0; c < rows[r].length; c++) {
                        double got = filtered.getDouble(r, c);
                        if (keep[c]) {
                            assertEquals(rows[r][c], got, 1e-6, "kept column changed: p=" + p + " r=" + r + " c=" + c);
                        } else {
                            assertEquals(Double.NEGATIVE_INFINITY, got, "column not masked: p=" + p + " r=" + r + " c=" + c);
                        }
                    }
                }
                // The input is never modified.
                assertEquals(rows[0][4], logits.getFloat(0, 4), 0f);
            } finally {
                filtered.close();
                logits.close();
            }
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testMultinomialSampleMatchesHostCdf(Nd4jBackend backend) {
        float[] probs = {0.1f, 0.0f, 0.2f, 0.3f, 0.15f, 0.25f};
        INDArray probArr = Nd4j.createFromArray(probs);
        try {
            for (long seed = 0; seed < 200; seed++) {
                double r = new Random(seed).nextDouble();
                // First index whose running (double) mass reaches r; the last index past the total.
                double cumsum = 0;
                int expected = probs.length - 1;
                for (int i = 0; i < probs.length; i++) {
                    cumsum += probs[i];
                    if (cumsum >= r) {
                        expected = i;
                        break;
                    }
                }
                assertEquals(expected, SamplerUtils.multinomialSample(probArr, new Random(seed)), "seed=" + seed);
            }
            // A zero-mass column is never drawn.
            for (long seed = 0; seed < 200; seed++) {
                assertNotEquals(1, SamplerUtils.multinomialSample(probArr, new Random(seed)));
            }
        } finally {
            probArr.close();
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testGreedyTokensBatchedRowsMatchHostArgmax(Nd4jBackend backend) {
        float ninf = Float.NEGATIVE_INFINITY;
        float[][] rows = {
                {0.1f, 0.9f, 0.3f, -2.0f, 0.5f},
                {4.0f, -1.0f, 3.9f, 0.0f, 1.0f},
                {-3.0f, -2.5f, -9.0f, -2.0f, -2.6f},
                {ninf, ninf, ninf, ninf, ninf}};
        INDArray logits = Nd4j.createFromArray(rows);
        try {
            long[] tokens = SamplerUtils.greedyTokens(logits);
            assertArrayEquals(new long[]{1, 0, 3, rows[0].length}, tokens,
                    "row argmax; an all-masked row yields the no-candidate id V");
        } finally {
            logits.close();
        }
    }
}
