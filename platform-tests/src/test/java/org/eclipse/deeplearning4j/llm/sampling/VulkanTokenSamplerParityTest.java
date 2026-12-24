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

import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;
import org.eclipse.deeplearning4j.nd4j.backends.VulkanTestDevices;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.diagnostics.DspDiagnostics;
import org.nd4j.autodiff.samediff.execution.DspPlanAssertions;
import org.nd4j.autodiff.samediff.execution.DynamicShapePlanExecutor;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.device.DeviceType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.impl.transforms.custom.AutoregressiveDecode;
import org.nd4j.linalg.api.ops.impl.transforms.custom.SamplingPenalties;
import org.nd4j.linalg.api.ops.impl.transforms.custom.TokenSample;
import org.nd4j.linalg.api.ops.impl.transforms.custom.TokenSampleProbabilities;
import org.nd4j.linalg.api.ops.impl.transforms.custom.TypicalPFilter;
import org.nd4j.linalg.api.ops.impl.transforms.custom.XtcFilter;
import org.nd4j.linalg.factory.Environment;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.nativeblas.MultiBackendNativeOpsHolder;
import org.nd4j.nativeblas.NativeOps;
import org.nd4j.nativeblas.NativeOpsHolder;
import org.nd4j.nativeblas.VulkanNativeOps;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.Comparator;
import java.util.HashMap;
import java.util.HashSet;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Random;
import java.util.Set;
import java.util.regex.Matcher;
import java.util.regex.Pattern;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertSame;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assumptions.assumeFalse;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * Exact-token parity of the Vulkan device-side token sampler against the shared sampling contract
 * ({@code libnd4j/include/ops/declarable/helpers/token_sample_semantics.h}), using the ONE
 * independent Java re-derivation of that contract, {@link TokenSampleReference}.
 *
 * <p>Covered paths:</p>
 * <ul>
 *   <li>Eager catalog ops ({@code token_sample}, {@code sampling_penalties},
 *       {@code typical_p_filter}, {@code xtc_filter}) dispatched through
 *       {@code helpers/vulkan/token_sample.cpp}: greedy, temperature, top-k/top-p with exact ties,
 *       min-p, typical-p, XTC, penalties, every stage composed, batch rows, vocab sizes that are not
 *       a multiple of any power-of-two chunk (up to 151937), FLOAT/HALF/BFLOAT16 logits, rank-1
 *       [V] and rank-3 [B, S, V] (last position) logits, seeds &lt;= 0, step-seed progression and
 *       64-bit seeds whose low 32 bits are zero; the per-dtype mask sentinel {@code -infOrMax<T>}
 *       of every filter stage, exactly tied XTC qualifiers (lowest index survives) and penalties
 *       over more than 4096 distinct history ids (INT64 and INT32); masked columns (at or below
 *       -infOrMax&lt;T&gt;, -inf included) weigh exactly 0, so they are never sampled even by a
 *       u == 0 draw, never a greedy candidate, never an XTC qualifier and never penalized, and an
 *       all-masked row yields V; DOUBLE logits (gated on the device admitting fp64) filtered in
 *       double.</li>
 *   <li>Kernel structure: every sampler op is ONE compute dispatch per step (the CUDA
 *       token_sample.cu launch count), read from the captured segment's {@code num_dispatches}.</li>
 *   <li>CDF-boundary handling: flagged (seed, row) pairs must still select a kept token adjacent to
 *       the reference token, and the index-order scan must reach the last kept token instead of
 *       falling into the {@code greedyTakeOther} fallback.</li>
 *   <li>No recompilation when only parameter VALUES change (seed, temperature, top-k, top-p,
 *       min-p, typical-p, XTC, penalties), proven with the Java-reachable cache counters
 *       ({@link Environment#vulkanSpirvDiskHits()}, {@link Environment#vulkanSpirvDiskMisses()},
 *       {@link Environment#vulkanSpirvDiskStores()}, {@link NativeOps#getTritonCacheHitCount()}).</li>
 *   <li>The native decode session ({@link AutoregressiveDecode} on the Vulkan backend): the emitted
 *       token stream must equal the reference stream for a fixed seed, including stop-id
 *       suppression below {@code minNewTokens}, the stop-termination rule, penalties over the
 *       prompt/generated history, min-p (with and without penalties), typical-p, XTC and the
 *       per-step seed {@code resolved + step}.</li>
 * </ul>
 *
 * <p>Exact-match comparisons exempt only (seed, row) pairs that
 * {@link TokenSampleReference#nearCdfBoundary} flags (the documented exp-ULP limitation of the
 * reference); a flagged token must still lie in {@link TokenSampleReference#admissibleTokens},
 * the tokens whose CDF interval meets {@code target ± EPS}, and at least half of every loop must
 * be exact. Fixtures built from dyadic probabilities are compared with no exemption at all.</p>
 *
 * <p>Run:</p>
 * <pre>
 *   cd /home/agibsonccc/Documents/GitHub/deeplearning4j/platform-tests
 *   /home/agibsonccc/dev-apps/mvn/bin/mvn test -Ptest-vulkan \
 *     -Dtest=VulkanTokenSamplerParityTest 2&gt;&amp;1 | tee /tmp/vulkan-token-sampler-test.log
 * </pre>
 */
@Tag(TagNames.VULKAN)
@DisplayName("Vulkan device-side token sampler: exact parity with TokenSampleReference")
public class VulkanTokenSamplerParityTest {

    /** Absolute probability-mass margin that flags CDF-boundary-fragile (seed, row) pairs. */
    private static final float EPS = 1e-4f;
    /** Upper bound on the fraction of comparisons a parity loop may skip with no per-token check. */
    private static final double MAX_SKIPPED_FRACTION = 0.10;
    /**
     * Lower bound on the fraction of exact comparisons. Fixtures with wide tied tails (1/8-grid
     * rows at vocab 4099-151937) flag a quarter or more of their draws, since thousands of ~1e-4
     * CDF intervals sit inside the kept set; those draws are window-checked, not skipped.
     */
    private static final double MIN_EXACT_FRACTION = 0.5;

    /** Decode harness geometry (mirrors TestNativeArgmaxParity's TinyScalarPlan). */
    private static final int BASE_TARGET_POSITION = 1;
    private static final int CACHE = 16;
    private static final int PROMPT_TOKEN = 1;

    private static VulkanNativeOps nativeOps;
    /** The device the suite runs on; DOUBLE cases are gated on its enabled fp64 features. */
    private static VulkanTestDevices.Selection selection;

    @BeforeAll
    static void setup() {
        assertNotNull(Nd4j.getBackend(), "The Vulkan test profile did not initialize an ND4J backend");
        NativeOps activeOps = NativeOpsHolder.getInstance().getDeviceNativeOps();
        assertNotNull(activeOps, "The Vulkan test profile did not initialize NativeOps");
        nativeOps = VulkanNativeOps.of(MultiBackendNativeOpsHolder.getInstance().getOpsForDeviceType(DeviceType.VULKAN_GPU));
        assertNotNull(nativeOps, "No Vulkan NativeOps binding is registered; this suite must run on the Vulkan backend");
        assertSame(activeOps, nativeOps,
                "NativeOpsHolder and the multi-backend registry must share one Vulkan binding "
                        + "(this suite must run through the Vulkan backend)");
        selection = VulkanTestDevices.select(nativeOps);
        assertNotNull(selection, "No Vulkan device enumerated; this suite must run on a Vulkan device");
        selection.activate();
    }

    @ParameterizedTest(name = "physical-address logits={0}")
    @ValueSource(strings = {"FLOAT", "HALF", "BFLOAT16"})
    @DisplayName("physical buffer addressing matches direct descriptors and reuses its pipeline")
    void bufferAddressInterfaceMatchesDescriptors(String dtypeName) {
        int device = Nd4j.getAffinityManager().getDeviceForCurrentThread();
        assumeTrue(nativeOps.vulkanHasBufferDeviceAddress(device),
                "the selected Vulkan device does not expose bufferDeviceAddress");
        boolean previous = nativeOps.vulkanGetBufferAddressPreference();
        DataType dtype = DataType.valueOf(dtypeName);
        int rows = 2;
        int vocab = 257;
        float[] values = quantizedRows(810L, rows, vocab, -4f, 64);
        values[31] = 16f;
        values[vocab + 255] = 15f;
        try {
            nativeOps.vulkanSetBufferAddressPreference(false);
            long[] expected = nativeGreedy(values, rows, vocab, dtype);
            nativeOps.vulkanSetBufferAddressPreference(true);
            assertArrayEquals(expected, nativeGreedy(values, rows, vocab, dtype),
                    "same tensor values must produce the same result through physical pointers");
            nativeOps.resetVulkanPipelineCompileCount();
            for (int step = 0; step < 4; step++) {
                // A fresh allocation changes addresses, but not kernel identity.
                float[] changed = values.clone();
                changed[31] = -4f;
                changed[step + 1] = 32f;
                long[] actual = nativeGreedy(changed, rows, vocab, dtype);
                assertEquals(step + 1, actual[0]);
                assertEquals(255, actual[1]);
            }
            assertEquals(0L, nativeOps.getVulkanPipelineCompileCount(),
                    "changing buffer addresses alone must not recompile the physical kernel");
        } finally {
            nativeOps.vulkanSetBufferAddressPreference(previous);
        }
    }

    // =====================================================================================
    // 1. Greedy
    // =====================================================================================

    @ParameterizedTest(name = "greedy vocab={0}")
    @ValueSource(ints = {1, 2, 3, 17, 255, 257, 1009, 4099, 50257, 151936, 151937})
    @DisplayName("greedy argmax matches the reference for every vocab size (including the last chunk)")
    void greedyMatchesReferenceAcrossVocabSizes(int vocab) {
        int rows = 2;
        float[] flat = quantizedRows(31L * vocab + 7, rows, vocab, -4f, 64);
        // Row 0: unique maximum in the interior; row 1: unique maximum on the very last element.
        flat[(vocab * 7) / 11] = 9f;
        flat[vocab + vocab - 1] = 9f;

        long[] viaGreedyCtor = nativeGreedy(flat, rows, vocab, DataType.FLOAT);
        long[] viaZeroConfig = nativeSample(flat, rows, vocab, DataType.FLOAT, 0.0, 0, 0.0, 1L);
        for (int r = 0; r < rows; r++) {
            int expected = TokenSampleReference.greedy(row(flat, r, vocab));
            assertEquals(expected, viaGreedyCtor[r], "vocab=" + vocab + " row=" + r + ": greedy ctor");
            assertEquals(expected, viaZeroConfig[r],
                    "vocab=" + vocab + " row=" + r + ": temperature=0/topK=0/topP=0 must be greedy");
        }
    }

    @Test
    @DisplayName("greedy tie and absent-candidate rule matches greedyTakeOther")
    void greedyAbsentCandidateAndTieRulesMatchReference() {
        List<float[]> cases = new ArrayList<>();
        List<Integer> hardExpected = new ArrayList<>();

        float[] farTies = quantizedRows(11L, 1, 4099, -3f, 24);
        farTies[5] = 8f;
        farTies[4000] = 8f;
        cases.add(farTies);
        hardExpected.add(5);

        float[] tailTies = quantizedRows(12L, 1, 257, -3f, 24);
        tailTies[255] = 8f;
        tailTies[256] = 8f;
        cases.add(tailTies);
        hardExpected.add(255);

        float[] allEqual = new float[1009];
        Arrays.fill(allEqual, 0.375f);
        cases.add(allEqual);
        hardExpected.add(0);

        cases.add(new float[]{Float.NEGATIVE_INFINITY, -Float.MAX_VALUE, -Float.MAX_VALUE});
        hardExpected.add(1);

        cases.add(new float[]{-3e30f, -2e30f, -4e30f});
        hardExpected.add(1);

        float[] onlyLast = new float[300];
        Arrays.fill(onlyLast, Float.NEGATIVE_INFINITY);
        onlyLast[299] = -5f;
        cases.add(onlyLast);
        hardExpected.add(299);

        // Every column masked (tokenSampleIsMasked): no candidate, so greedy yields V, as CUDA
        // greedyArgmaxKernel does -- never a masked column.
        float[] allNegInf = new float[300];
        Arrays.fill(allNegInf, Float.NEGATIVE_INFINITY);
        cases.add(allNegInf);
        hardExpected.add(300);

        for (int c = 0; c < cases.size(); c++) {
            float[] logits = cases.get(c);
            int expected = TokenSampleReference.greedy(logits);
            assertEquals((int) hardExpected.get(c), expected, "case " + c + ": reference sanity");
            long[] got = nativeGreedy(logits, 1, logits.length, DataType.FLOAT);
            assertEquals(expected, got[0], "case " + c + " (vocab=" + logits.length + "): greedy tie/absent rule");
        }
    }

    @Test
    @DisplayName("greedy batch rows reduce independently")
    void greedyBatchRowsReduceIndependently() {
        int rows = 5;
        int vocab = 4099;
        float[] flat = quantizedRows(13L, rows, vocab, -4f, 64);
        int[][] maxima = {{0}, {4098}, {2048, 3000}, {17, 4097}, {1024}};
        for (int r = 0; r < rows; r++) {
            for (int idx : maxima[r]) flat[r * vocab + idx] = 12f;
        }
        long[] got = nativeGreedy(flat, rows, vocab, DataType.FLOAT);
        for (int r = 0; r < rows; r++) {
            int expected = TokenSampleReference.greedy(row(flat, r, vocab));
            assertEquals(maxima[r][0], expected, "row " + r + ": reference sanity");
            assertEquals(expected, got[r], "row " + r + ": per-row greedy reduction");
        }
    }

    // =====================================================================================
    // 2. Temperature only + exact uniform-draw bucket
    // =====================================================================================

    @ParameterizedTest(name = "temperature-only vocab={0}")
    @ValueSource(ints = {48, 1009, 4099})
    @DisplayName("temperature-only sampling over the full distribution matches the reference")
    void temperatureOnlyMatchesReference(int vocab) {
        float[] flat = peakedRows(17L * vocab, 1, vocab);
        Tally tally = new Tally("temperature-only vocab=" + vocab);
        for (double temperature : new double[]{0.5, 1.0, 1.7}) {
            for (long seed = 1; seed <= 40; seed++) {
                assertSampleParity("vocab=" + vocab + " T=" + temperature + " seed=" + seed,
                        flat, 1, vocab, DataType.FLOAT, temperature, 0, 0.0, seed, tally);
            }
        }
        tally.verify();
    }

    @Test
    @DisplayName("uniform draw selects the exact CDF bucket on a dyadic distribution")
    void uniformDrawSelectsExactBucketOnDyadicVocab() {
        int vocab = 256;
        float[] zeros = new float[vocab];
        for (long seed = 1; seed <= 64; seed++) {
            long root = TokenSampleReference.resolveSeed(seed);
            float u = TokenSampleReference.uniform(root, 0L, TokenSampleReference.DRAW_TARGET);
            int bucket = Math.max(0, (int) Math.ceil(u * vocab) - 1);
            int expected = TokenSampleReference.sample(zeros, 1.0, 0, 0.0, root, 0L);
            assertEquals(bucket, expected, "seed=" + seed + ": reference must select the analytic bucket");
            long[] got = nativeSample(zeros, 1, vocab, DataType.FLOAT, 1.0, 0, 0.0, seed);
            assertEquals(expected, got[0], "seed=" + seed + ": uniform(rootSeed,row,DRAW_TARGET) bucket");
        }
    }

    // =====================================================================================
    // 3. Top-k / top-p with ties
    // =====================================================================================

    @Test
    @DisplayName("top-k keeps every token tied at the k-th value")
    void topKKeepsTiesExactly() {
        int vocab = 1009;
        int[] tied = {5, 300, 700, 1008};
        float[] logits = quantizedRows(19L, 1, vocab, -6f, 48);
        for (int idx : tied) logits[idx] = 3f;

        // Exact (dyadic): topK=2 must keep all four ties at 3.0 -> p = 0.25 each.
        Set<Long> seen = new HashSet<>();
        for (long seed = 1; seed <= 200; seed++) {
            long root = TokenSampleReference.resolveSeed(seed);
            int expected = TokenSampleReference.sample(logits, 1.0, 2, 0.0, root, 0L);
            long[] got = nativeSample(logits, 1, vocab, DataType.FLOAT, 1.0, 2, 0.0, seed);
            assertEquals(expected, got[0], "seed=" + seed + ": top-k=2 over four exact ties");
            seen.add(got[0]);
        }
        Set<Long> tiedSet = new HashSet<>();
        for (int idx : tied) tiedSet.add((long) idx);
        assertEquals(tiedSet, seen, "every token tied at the k-th value must be kept and reachable");

        // Quantized rows (many natural ties at every threshold), skip-guarded.
        float[] quantized = quantizedRows(23L, 2, vocab, -3f, 48);
        Tally tally = new Tally("top-k quantized");
        for (int topK : new int[]{1, 5, 40}) {
            for (double temperature : new double[]{1.0, 0.7}) {
                for (long seed = 1; seed <= 30; seed++) {
                    assertSampleParity("topK=" + topK + " T=" + temperature + " seed=" + seed,
                            quantized, 2, vocab, DataType.FLOAT, temperature, topK, 0.0, seed, tally);
                }
            }
        }
        tally.verify();
    }

    @Test
    @DisplayName("top-p keeps every token tied at the cutoff weight")
    void topPKeepsTiesAndMatchesReference() {
        int vocab = 1009;
        int[] tied = {3, 250, 600, 1000};
        Set<Long> tiedSet = new HashSet<>();
        for (int idx : tied) tiedSet.add((long) idx);

        // Exact (dyadic): four ties, everything else excluded.
        float[] dyadic = new float[vocab];
        Arrays.fill(dyadic, Float.NEGATIVE_INFINITY);
        for (int idx : tied) dyadic[idx] = 4f;
        Set<Long> seen = new HashSet<>();
        for (long seed = 1; seed <= 200; seed++) {
            long root = TokenSampleReference.resolveSeed(seed);
            int expected = TokenSampleReference.sample(dyadic, 1.0, 0, 0.3, root, 0L);
            long[] got = nativeSample(dyadic, 1, vocab, DataType.FLOAT, 1.0, 0, 0.3, seed);
            assertEquals(expected, got[0], "seed=" + seed + ": top-p over four exact ties");
            seen.add(got[0]);
        }
        assertEquals(tiedSet, seen, "dyadic ties must all be reachable");

        // Cutoff inside the tied group: the nucleus reaches 0.3 after two of the four ties, so a
        // sorted-prefix implementation would keep only two; ties-kept must keep all four and drop
        // the six lower tokens.
        float[] cutInsideTies = new float[vocab];
        Arrays.fill(cutInsideTies, Float.NEGATIVE_INFINITY);
        for (int idx : tied) cutInsideTies[idx] = 4f;
        for (int idx : new int[]{0, 100, 400, 800, 1005, 1007}) cutInsideTies[idx] = 0f;
        seen.clear();
        Tally tally = new Tally("top-p cut inside ties");
        for (long seed = 1; seed <= 200; seed++) {
            long[] got = nativeSample(cutInsideTies, 1, vocab, DataType.FLOAT, 1.0, 0, 0.3, seed);
            assertTrue(tiedSet.contains(got[0]),
                    "seed=" + seed + ": top-p must keep exactly the tied group, got token " + got[0]);
            seen.add(got[0]);
            long root = TokenSampleReference.resolveSeed(seed);
            if (TokenSampleReference.nearCdfBoundary(cutInsideTies, 1.0, 0, 0.3, root, 0L, EPS)) {
                assertInsideCdfWindow("seed=" + seed, got[0], cutInsideTies, 1.0, 0, 0.3, root, 0);
                tally.windowed++;
                continue;
            }
            assertEquals(TokenSampleReference.sample(cutInsideTies, 1.0, 0, 0.3, root, 0L), got[0],
                    "seed=" + seed + ": top-p cut inside ties");
            tally.compared++;
        }
        tally.verify();
        assertEquals(tiedSet, seen, "every token tied at the cutoff weight must be reachable");

        Tally quantizedTally = new Tally("top-p quantized");
        float[] quantized = quantizedRows(29L, 2, vocab, -3f, 48);
        for (double topP : new double[]{0.25, 0.6, 0.9}) {
            for (double temperature : new double[]{1.0, 0.8}) {
                for (long seed = 1; seed <= 30; seed++) {
                    assertSampleParity("topP=" + topP + " T=" + temperature + " seed=" + seed,
                            quantized, 2, vocab, DataType.FLOAT, temperature, 0, topP, seed, quantizedTally);
                }
            }
        }
        quantizedTally.verify();
    }

    // =====================================================================================
    // 4. Min-p / typical-p / XTC / penalties, each alone
    // =====================================================================================

    @Test
    @DisplayName("min-p alone: exact mask parity, then sampling parity")
    void minPAloneMatchesReference() {
        int rows = 2;
        int vocab = 4099;
        float[] flat = quantizedRows(37L, rows, vocab, -6f, 64);
        long[][] dummyIds = {{0}, {1}};
        Tally tally = new Tally("min-p sampling");
        for (double minP : new double[]{0.02, 0.1, 0.5}) {
            for (int r = 0; r < rows; r++) {
                assertFalse(minPNearCut(row(flat, r, vocab), minP, 1e-3f),
                        "fixture: a logit sits on the min-p cut for minP=" + minP);
            }
            float[] filtered = nativePenalties(flat, rows, vocab, dummyIds, 1.0, 0.0, 0.0, minP);
            for (int r = 0; r < rows; r++) {
                float[] expected = row(flat, r, vocab);
                TokenSampleReference.applyMinP(expected, minP);
                assertArrayEquals(expected, row(filtered, r, vocab), 0f, "minP=" + minP + " row=" + r);
            }
            for (long seed = 1; seed <= 20; seed++) {
                assertSampleParity("minP=" + minP + " seed=" + seed, filtered, rows, vocab,
                        DataType.FLOAT, 1.0, 0, 0.0, seed, tally);
            }
        }
        tally.verify();
    }

    @Test
    @DisplayName("typical-p alone: survivors bit-identical, masked at -inf, ties consistent; sampler parity on its output")
    void typicalPAloneFeedsSamplerExactly() {
        int rows = 2;
        int vocab = 1009;
        float[] flat = quantizedRows(41L, rows, vocab, -4f, 64);
        Tally tally = new Tally("typical-p sampling");
        for (double typicalP : new double[]{0.2, 0.5, 0.9}) {
            float[] filtered = nativeTypicalP(flat, rows, vocab, typicalP);
            for (int r = 0; r < rows; r++) {
                float[] in = row(flat, r, vocab);
                float[] out = row(filtered, r, vocab);
                int kept = 0;
                int masked = 0;
                Map<Integer, Boolean> decisionByValue = new HashMap<>();
                for (int v = 0; v < vocab; v++) {
                    boolean survives = Float.floatToIntBits(out[v]) == Float.floatToIntBits(in[v]);
                    assertTrue(survives || out[v] == Float.NEGATIVE_INFINITY,
                            "typicalP=" + typicalP + " row=" + r + " v=" + v
                                    + ": a token must survive unchanged or be masked to -inf, got " + out[v]);
                    if (survives) kept++;
                    else masked++;
                    Boolean prior = decisionByValue.putIfAbsent(Float.floatToIntBits(in[v]), survives);
                    if (prior != null) {
                        assertEquals(prior, survives, "typicalP=" + typicalP + " row=" + r
                                + ": tokens with identical logits must be kept or masked together (v=" + v + ")");
                    }
                }
                assertTrue(kept > 0, "typicalP=" + typicalP + " row=" + r + ": at least one token must survive");
                if (typicalP <= 0.2) {
                    assertTrue(masked > 0, "typicalP=" + typicalP + " row=" + r + ": a strict typical set must mask tokens");
                }
            }
            for (long seed = 1; seed <= 20; seed++) {
                assertSampleParity("typicalP=" + typicalP + " seed=" + seed, filtered, rows, vocab,
                        DataType.FLOAT, 0.9, 0, 0.0, seed, tally);
            }
        }
        tally.verify();
    }

    @Test
    @DisplayName("XTC alone: exact parity across seeds and batch rows (gate draw = DRAW_XTC_GATE)")
    void xtcAloneMatchesReferenceAcrossSeedsAndRows() {
        int rows = 3;
        int vocab = 1009;
        float[] flat = xtcRows(rows, vocab);
        double threshold = 0.05;
        for (int r = 0; r < rows; r++) {
            assertFalse(xtcNearThreshold(row(flat, r, vocab), threshold, 1e-3),
                    "fixture: a probability sits on the XTC threshold (row " + r + ")");
        }
        for (double probability : new double[]{1.0, 0.5}) {
            boolean sawFire = false;
            boolean sawSkip = false;
            for (long seed = 1; seed <= 100; seed++) {
                float[] got = nativeXtc(flat, rows, vocab, probability, threshold, seed);
                long root = TokenSampleReference.resolveSeed(seed);
                for (int r = 0; r < rows; r++) {
                    float[] expected = row(flat, r, vocab);
                    TokenSampleReference.applyXtc(expected, probability, threshold, root, r);
                    assertArrayEquals(expected, row(got, r, vocab), 0f,
                            "p=" + probability + " seed=" + seed + " row=" + r + ": XTC output");
                    boolean fires = TokenSampleReference.xtcFires(
                            TokenSampleReference.uniform(root, r, TokenSampleReference.DRAW_XTC_GATE),
                            (float) probability);
                    sawFire |= fires;
                    sawSkip |= !fires;
                }
            }
            assertTrue(sawFire, "p=" + probability + ": the XTC gate never fired across the seed sweep");
            if (probability < 1.0) {
                assertTrue(sawSkip, "p=" + probability + ": the XTC gate fired for every (seed,row); the sweep cannot "
                        + "distinguish per-row gate draws");
            }
        }
    }

    @Test
    @DisplayName("repetition/frequency/presence penalties alone match the reference per batch row")
    void penaltiesAloneMatchesReference() {
        int rows = 2;
        int vocab = 4099;
        float[] flat = quantizedRows(43L, rows, vocab, -4f, 64);
        long[][] ids = {
                {2, 2, 2, 5, 5, 4098, 0, 0, 17, 17, 17, 17},
                {3, 3, 4097, 4097, 4097, 9, 9, 1, 2048, 2048, 7, 7}};

        // Non-dyadic penalties: tolerance of a few float ULPs relative to the magnitude.
        float[] got = nativePenalties(flat, rows, vocab, ids, 1.3, 0.1, 0.2, 0.0);
        for (int r = 0; r < rows; r++) {
            float[] expected = row(flat, r, vocab);
            TokenSampleReference.applyPenalties(expected, counts(ids[r], vocab), 1.3, 0.1, 0.2);
            float[] actual = row(got, r, vocab);
            for (int v = 0; v < vocab; v++) {
                float tol = 1e-6f * Math.max(1f, Math.abs(expected[v]));
                assertEquals(expected[v], actual[v], tol, "row=" + r + " v=" + v + ": non-dyadic penalties");
            }
        }

        // Dyadic penalties: exact.
        float[] exact = nativePenalties(flat, rows, vocab, ids, 2.0, 0.125, 0.25, 0.0);
        for (int r = 0; r < rows; r++) {
            float[] expected = row(flat, r, vocab);
            TokenSampleReference.applyPenalties(expected, counts(ids[r], vocab), 2.0, 0.125, 0.25);
            assertArrayEquals(expected, row(exact, r, vocab), 0f, "row=" + r + ": dyadic penalties must be exact");
        }

        Tally tally = new Tally("penalties sampling");
        for (long seed = 1; seed <= 10; seed++) {
            assertSampleParity("penalized seed=" + seed, exact, rows, vocab, DataType.FLOAT,
                    1.0, 40, 0.0, seed, tally);
        }
        tally.verify();
    }

    // =====================================================================================
    // 4b. Per-dtype mask sentinel, XTC ties, penalties beyond 4096 distinct history tokens
    // =====================================================================================

    @ParameterizedTest(name = "filter stages dtype={0}")
    @ValueSource(strings = {"FLOAT", "HALF", "BFLOAT16", "DOUBLE"})
    @DisplayName("min-p / penalties / typical-p / XTC, alone and chained: masked columns hold -infOrMax<T> "
            + "(-inf FLOAT/DOUBLE, -65504 HALF, -3.3895314e38 BFLOAT16), kept columns are bit-identical")
    void everyFilterStageMasksWithTheDtypeSentinel(String dtypeName) {
        DataType dt = DataType.valueOf(dtypeName);
        assumeDtypeAdmitted(dt);
        int vocab = 1009;
        float[] logits = typicalRow(vocab);
        assertArrayEquals(logits, consumed(logits, 1, vocab, dt), 0f, "fixture: logits must be exact in " + dt);
        double minP = 0.1;
        double typicalP = 0.45;
        double xtcThreshold = 0.03;
        long seed = 7L;
        long root = TokenSampleReference.resolveSeed(seed);
        assertFalse(minPNearCut(logits, minP, 1e-3f), "fixture: a logit sits on the min-p cut");
        assertFalse(TokenSampleReference.typicalPNearCut(logits, typicalP, 1e-3, 1e-3),
                "fixture: typicalP sits on a deviation-class mass boundary");
        assertFalse(xtcNearThreshold(logits, xtcThreshold, 1e-3), "fixture: a probability sits on the XTC threshold");

        // min-p alone (sampling_penalties with neutral penalties): keeps the 4.0 and 2.5 classes.
        float[] minPRef = logits.clone();
        TokenSampleReference.applyMinP(minPRef, minP);
        float[] minPOut = nativePenalties(logits, 1, vocab, dt, new long[][]{{0}}, DataType.INT64,
                1.0, 0.0, 0.0, minP);
        assertMaskedStage(dt + " min-p", minPRef, minPOut, dt, 10);

        // Penalties alone, then penalties + min-p in the same op (dyadic: exact in every dtype).
        long[][] ids = {{11, 11, 37, 5, 20, 1008}};
        float[] penalizedRef = logits.clone();
        TokenSampleReference.applyPenalties(penalizedRef, counts(ids[0], vocab), 2.0, 0.125, 0.25);
        assertArrayEquals(penalizedRef, consumed(penalizedRef, 1, vocab, dt), 0f,
                "fixture: penalized logits must be exact in " + dt);
        assertMaskedStage(dt + " penalties", penalizedRef,
                nativePenalties(logits, 1, vocab, dt, ids, DataType.INT64, 2.0, 0.125, 0.25, 0.0), dt, vocab);
        float[] penalizedMinPRef = penalizedRef.clone();
        assertFalse(minPNearCut(penalizedMinPRef, minP, 1e-3f), "fixture: a penalized logit sits on the min-p cut");
        TokenSampleReference.applyMinP(penalizedMinPRef, minP);
        assertMaskedStage(dt + " penalties + min-p", penalizedMinPRef,
                nativePenalties(logits, 1, vocab, dt, ids, DataType.INT64, 2.0, 0.125, 0.25, minP), dt, 8);

        // typical-p alone: keeps the 2.5 and 1.5 classes, drops the argmax class.
        float[] typicalRef = logits.clone();
        TokenSampleReference.applyTypicalP(typicalRef, typicalP);
        float[] typicalOut = nativeTypicalP(logits, 1, vocab, dt, typicalP);
        assertMaskedStage(dt + " typical-p", typicalRef, typicalOut, dt, 20);
        assertEquals(TokenSampleReference.maskSentinel(dt), typicalOut[11], dt + " typical-p: argmax column");

        // XTC alone: ten qualifiers; the lowest-index token of the least probable class survives.
        float[] xtcRef = logits.clone();
        TokenSampleReference.applyXtc(xtcRef, 1.0, xtcThreshold, root, 0L);
        float[] xtcOut = nativeXtc(logits, 1, vocab, dt, 1.0, xtcThreshold, seed);
        assertMaskedStage(dt + " XTC", xtcRef, xtcOut, dt, vocab - 9);
        assertEquals(2.5f, xtcOut[37], dt + " XTC: the lowest-index least-probable qualifier must survive");

        // Chained: the next stage reads the previous stage's sentinel as MASKED (weight exactly 0,
        // never a qualifier), not as an ordinary clamped exp(-88) value.
        float[] chainTypicalRef = minPRef.clone();
        assertFalse(TokenSampleReference.typicalPNearCut(chainTypicalRef, typicalP, 1e-3, 1e-3),
                "fixture: chained typicalP sits on a deviation-class mass boundary");
        TokenSampleReference.applyTypicalP(chainTypicalRef, typicalP);
        float[] chainTypicalOut = nativeTypicalP(minPOut, 1, vocab, dt, typicalP);
        assertMaskedStage(dt + " min-p -> typical-p", chainTypicalRef, chainTypicalOut, dt, 2);
        float[] chainXtcRef = chainTypicalRef.clone();
        TokenSampleReference.applyXtc(chainXtcRef, 1.0, xtcThreshold, root, 0L);
        float[] chainXtcOut = nativeXtc(chainTypicalOut, 1, vocab, dt, 1.0, xtcThreshold, seed);
        assertMaskedStage(dt + " min-p -> typical-p -> XTC", chainXtcRef, chainXtcOut, dt, 1);
        assertEquals(4.0f, chainXtcOut[11], dt + " chained XTC: of two exactly tied qualifiers index 11 must survive");
    }

    @ParameterizedTest(name = "XTC ties dtype={0}")
    @ValueSource(strings = {"FLOAT", "HALF", "BFLOAT16"})
    @DisplayName("XTC: exactly tied least-probable qualifiers keep the LOWEST index, whatever the launch geometry")
    void xtcTiedQualifiersKeepTheLowestIndex(String dtypeName) {
        DataType dt = DataType.valueOf(dtypeName);
        int vocab = 1009;
        float[] flat = xtcTieRows(vocab);
        assertArrayEquals(flat, consumed(flat, XTC_TIES.length, vocab, dt), 0f, "fixture: logits must be exact in " + dt);
        double threshold = 0.05;
        float sentinel = TokenSampleReference.maskSentinel(dt);
        for (int r = 0; r < XTC_TIES.length; r++) {
            assertFalse(xtcNearThreshold(row(flat, r, vocab), threshold, 1e-3),
                    "fixture: a probability sits on the XTC threshold (row " + r + ")");
        }
        for (long seed = 1; seed <= 8; seed++) {
            long root = TokenSampleReference.resolveSeed(seed);
            float[] got = nativeXtc(flat, XTC_TIES.length, vocab, dt, 1.0, threshold, seed);
            for (int r = 0; r < XTC_TIES.length; r++) {
                int survivor = XTC_TIE_SURVIVORS[r];
                float[] expected = row(flat, r, vocab);
                TokenSampleReference.applyXtc(expected, 1.0, threshold, root, r);
                assertEquals(0f, expected[survivor], "fixture: the reference must keep the lowest tied index");
                float[] actual = row(got, r, vocab);
                assertMaskedStage(dt + " seed=" + seed + " row=" + r + " XTC ties", expected, actual, dt,
                        vocab - XTC_TIES[r].length);
                assertEquals(0f, actual[survivor], dt + " seed=" + seed + " row=" + r + ": tied qualifiers "
                        + Arrays.toString(XTC_TIES[r]) + " must keep the lowest index " + survivor
                        + " (not the lowest thread slot)");
                assertEquals(sentinel, actual[XTC_DOMINANT], dt + " row=" + r + ": the dominant qualifier must be masked");
                for (int tie : XTC_TIES[r]) {
                    if (tie != survivor) {
                        assertEquals(sentinel, actual[tie], dt + " seed=" + seed + " row=" + r + ": tie " + tie
                                + " above the lowest index must be masked");
                    }
                }
            }
        }
    }

    /**
     * Root seed whose row-0 multinomial draw tokenSampleUniform(seed, 0, DRAW_TARGET) is exactly 0
     * ((bits &gt;&gt; 9) == 0, probability 2^-23 per seed; found by exhaustive search).
     *
     * <p>Generated via Philox4x32-10 ({@code RandomGenerator::philoxBlock}; ADR-0126), verified
     * bit-for-bit against {@code libnd4j/include/graph/RandomGenerator.h}'s
     * {@code PhiloxReference}/{@code philoxBlock} algorithm.
     */
    private static final long ZERO_DRAW_SEED = 5528997L;

    @ParameterizedTest(name = "masked columns, zero draw, dtype={0}")
    @ValueSource(strings = {"FLOAT", "HALF", "BFLOAT16", "DOUBLE"})
    @DisplayName("a masked column (-infOrMax<T> or -inf) weighs exactly 0: never sampled even with u == 0, "
            + "never a greedy candidate; an all-masked row yields V")
    void maskedColumnsAreNeverSampledEvenWithAZeroDraw(String dtypeName) {
        DataType dt = DataType.valueOf(dtypeName);
        assumeDtypeAdmitted(dt);
        long root = TokenSampleReference.resolveSeed(ZERO_DRAW_SEED);
        assertEquals(0.0f, TokenSampleReference.uniform(root, 0L, TokenSampleReference.DRAW_TARGET),
                "fixture: ZERO_DRAW_SEED must draw u == 0 for row 0");
        int vocab = 17;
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
        // (temperature, topK): top-k off, and top-k 16 whose threshold reaches into the masked columns.
        double[][] configs = {{1.0, 0}, {0.7, 0}, {1.0, 16}};
        for (int c = 0; c < rows.length; c++) {
            float[] row = rows[c];
            String label = dt + " row " + c;
            assertArrayEquals(row, consumed(row, 1, vocab, dt), 0f, "fixture: " + label + " must be exact");
            assertEquals(greedyExpected[c], TokenSampleReference.greedy(row, dt), "fixture: " + label + " greedy");
            assertEquals(greedyExpected[c], nativeGreedy(row, 1, vocab, dt)[0],
                    label + ": greedy must never take a masked column (all masked -> V)");
            for (double[] cfg : configs) {
                String cfgLabel = label + " T=" + cfg[0] + " topK=" + (int) cfg[1];
                int expected = TokenSampleReference.sample(row, cfg[0], (int) cfg[1], 0.0, root, 0L, dt);
                assertEquals(firstUnmasked[c], expected,
                        "fixture: " + cfgLabel + ": u == 0 must select the first unmasked column");
                assertEquals(expected, nativeSample(row, 1, vocab, dt, cfg[0], (int) cfg[1], 0.0, ZERO_DRAW_SEED)[0],
                        cfgLabel + ": a masked column was sampled with u == 0 (it must weigh exactly 0, not "
                                + "exp(-88)); an all-masked row must yield V = " + vocab);
            }
        }
    }

    @ParameterizedTest(name = "penalties skip masked columns dtype={0}")
    @ValueSource(strings = {"FLOAT", "HALF", "BFLOAT16", "DOUBLE"})
    @DisplayName("penalties leave a masked history column at -infOrMax<T> under a rewarding repetition penalty")
    void penaltiesLeaveMaskedColumnsMasked(String dtypeName) {
        DataType dt = DataType.valueOf(dtypeName);
        assumeDtypeAdmitted(dt);
        int vocab = 9;
        long[][] ids = {{2, 2, 4, 6, 7}};
        float sentinel = TokenSampleReference.maskSentinel(dt);
        float[] logits = {1.5f, -2f, sentinel, 0.5f, Float.NEGATIVE_INFINITY, 3f, -1f, 2f, 0f};
        assertArrayEquals(logits, consumed(logits, 1, vocab, dt), 0f, "fixture: logits must be exact in " + dt);
        float[] expected = logits.clone();
        TokenSampleReference.applyPenalties(expected, counts(ids[0], vocab), 0.5, -0.125, -0.25, dt);
        assertEquals(sentinel, expected[2], "fixture: the reference must leave the sentinel column alone");
        assertEquals(-0.125f, expected[6], "fixture: an unmasked history column is penalized");
        assertArrayEquals(expected, consumed(expected, 1, vocab, dt), 0f,
                "fixture: penalized logits must be exact in " + dt);
        float[] got = nativePenalties(logits, 1, vocab, dt, ids, DataType.INT64, 0.5, -0.125, -0.25, 0.0);
        assertArrayEquals(expected, got, 0f, dt + ": a masked history column must keep -infOrMax<" + dt
                + "> (or -inf) under rewarding penalties; unmasked history columns are penalized exactly");
    }

    @Test
    @DisplayName("DOUBLE logits: XTC computes softmax and the threshold compare in double (AccType<double>)")
    void xtcFiltersDoubleLogitsInDouble() {
        assumeDtypeAdmitted(DataType.DOUBLE);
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

        INDArray input = Nd4j.createFromArray(logits.clone()).reshape(1, logits.length);
        INDArray[] out = Nd4j.getExecutioner().exec(new XtcFilter(input, 1.0, threshold, seed));
        try {
            assertEquals(DataType.DOUBLE, out[0].dataType(), "xtc_filter must keep the logits dtype");
            assertArrayEquals(expected, out[0].toDoubleVector(), 0.0,
                    "DOUBLE XTC must compute softmax and the threshold compare in double, not float");
        } finally {
            closeAll(out);
            closeAll(input);
        }
    }

    @ParameterizedTest(name = "penalties > 4096 distinct ids={0}")
    @ValueSource(strings = {"LONG", "INT"})
    @DisplayName("penalties count EVERY history token: 6000 distinct ids plus 1000 repeats per row, vocab 151937")
    void penaltiesCountMoreThan4096DistinctHistoryTokens(String idsTypeName) {
        DataType idsType = DataType.valueOf(idsTypeName);
        int rows = 2;
        int vocab = 151937;
        long[][] ids = manyDistinctHistory(vocab);
        float[] flat = quantizedRows(149L, rows, vocab, -4f, 64);
        float[] got = nativePenalties(flat, rows, vocab, DataType.FLOAT, ids, idsType, 2.0, 0.125, 0.25, 0.0);
        for (int r = 0; r < rows; r++) {
            int[] counts = counts(ids[r], vocab);
            int distinct = 0;
            int repeated = 0;
            for (int count : counts) {
                if (count > 0) distinct++;
                if (count == 2) repeated++;
            }
            assertEquals(MANY_DISTINCT, distinct, "fixture: distinct history tokens (row " + r + ")");
            assertEquals(MANY_REPEATS, repeated, "fixture: repeated history tokens (row " + r + ")");
            float[] in = row(flat, r, vocab);
            float[] expected = in.clone();
            TokenSampleReference.applyPenalties(expected, counts, 2.0, 0.125, 0.25);
            float[] actual = row(got, r, vocab);
            assertArrayEquals(expected, actual, 0f, idsType + " row=" + r
                    + ": every one of the " + MANY_DISTINCT + " distinct history tokens must be penalized with its exact count");
            int changed = 0;
            for (int v = 0; v < vocab; v++) if (Float.floatToIntBits(actual[v]) != Float.floatToIntBits(in[v])) changed++;
            assertEquals(MANY_DISTINCT, changed, idsType + " row=" + r + ": penalized column count");
        }
    }

    // =====================================================================================
    // 5. Every stage composed
    // =====================================================================================

    @Test
    @DisplayName("penalties -> min-p -> typical-p -> XTC -> temperature/top-k/top-p/sample, stage by stage")
    void allStagesComposedEagerlyMatchReferenceStageByStage() {
        int rows = 2;
        int vocab = 4099;
        float[] flat = peakedRows(47L, rows, vocab);
        long[][] ids = {{1, 1, 4098, 7, 7, 7, 0, 300}, {2, 2, 2, 2, 900, 901, 4097, 4097}};
        double rep = 2.0, freq = 0.125, pres = 0.25, minP = 0.02;
        double typicalP = 0.95, xtcP = 0.7, xtcT = 0.05;
        double temperature = 0.8, topP = 0.9;
        int topK = 40;

        float[] stage1 = nativePenalties(flat, rows, vocab, ids, rep, freq, pres, minP);
        for (int r = 0; r < rows; r++) {
            float[] expected = row(flat, r, vocab);
            TokenSampleReference.applyPenalties(expected, counts(ids[r], vocab), rep, freq, pres);
            assertFalse(minPNearCut(expected, minP, 1e-3f), "fixture: penalized logit on the min-p cut (row " + r + ")");
            TokenSampleReference.applyMinP(expected, minP);
            assertArrayEquals(expected, row(stage1, r, vocab), 0f, "row=" + r + ": penalties + min-p stage");
        }

        float[] stage2 = nativeTypicalP(stage1, rows, vocab, typicalP);
        boolean[] xtcExact = new boolean[rows];
        int xtcExactRows = 0;
        for (int r = 0; r < rows; r++) {
            float[] in = row(stage1, r, vocab);
            float[] out = row(stage2, r, vocab);
            int kept = 0;
            for (int v = 0; v < vocab; v++) {
                boolean survives = Float.floatToIntBits(out[v]) == Float.floatToIntBits(in[v]);
                assertTrue(survives || out[v] == Float.NEGATIVE_INFINITY,
                        "row=" + r + " v=" + v + ": typical-p stage must keep or mask, got " + out[v]);
                if (survives && Float.isFinite(out[v])) kept++;
            }
            assertTrue(kept > 0, "row=" + r + ": typical-p stage removed every token");
            // A probability within float rounding of the XTC threshold could flip qualification
            // between exp implementations; such a row keeps sampling parity but skips the exact
            // XTC-mask comparison.
            xtcExact[r] = !xtcNearThreshold(out, xtcT, 1e-5);
            if (xtcExact[r]) xtcExactRows++;
        }
        assertTrue(xtcExactRows > 0, "fixture: every row sits on the XTC threshold");

        Tally tally = new Tally("all stages");
        for (long seed = 1; seed <= 30; seed++) {
            long root = TokenSampleReference.resolveSeed(seed);
            float[] stage3 = nativeXtc(stage2, rows, vocab, xtcP, xtcT, seed);
            for (int r = 0; r < rows; r++) {
                if (!xtcExact[r]) continue;
                float[] expected = row(stage2, r, vocab);
                TokenSampleReference.applyXtc(expected, xtcP, xtcT, root, r);
                assertArrayEquals(expected, row(stage3, r, vocab), 0f, "seed=" + seed + " row=" + r + ": XTC stage");
            }
            assertSampleParity("all stages seed=" + seed, stage3, rows, vocab, DataType.FLOAT,
                    temperature, topK, topP, seed, tally);
        }
        tally.verify();
    }

    // =====================================================================================
    // 6. Batch rows, odd vocab sizes, reduced precision
    // =====================================================================================

    @Test
    @DisplayName("each batch row draws from its own RNG row (index = row*2 + draw)")
    void batchRowsDrawFromTheirOwnRngRow() {
        int rows = 4;
        int vocab = 256;
        float[] zeros = new float[rows * vocab];
        boolean rowsDiffered = false;
        for (long seed = 1; seed <= 32; seed++) {
            long root = TokenSampleReference.resolveSeed(seed);
            long[] got = nativeSample(zeros, rows, vocab, DataType.FLOAT, 1.0, 0, 0.0, seed);
            for (int r = 0; r < rows; r++) {
                int expected = TokenSampleReference.sample(row(zeros, r, vocab), 1.0, 0, 0.0, root, r);
                assertEquals(expected, got[r], "seed=" + seed + " row=" + r);
            }
            for (int r = 1; r < rows; r++) rowsDiffered |= got[r] != got[0];
        }
        assertTrue(rowsDiffered, "identical rows always produced identical tokens: the row index is not "
                + "reaching the uniform draw");
    }

    @ParameterizedTest(name = "odd vocab={0}")
    @ValueSource(ints = {1009, 4099, 50257, 151936, 151937})
    @DisplayName("sampling on vocab sizes that are not a chunk multiple, up to 151937")
    void sampledVocabSizesNotMultipleOfChunkMatchReference(int vocab) {
        int rows = 2;
        float[] flat = peakedRows(53L * vocab, rows, vocab);
        Tally tally = new Tally("odd vocab=" + vocab);
        for (long seed = 1; seed <= 8; seed++) {
            assertSampleParity("vocab=" + vocab + " seed=" + seed, flat, rows, vocab, DataType.FLOAT,
                    0.8, 40, 0.9, seed, tally);
        }
        tally.verify();

        // Dyadic: four kept tokens spanning the first and the last (partial) chunk.
        float[] dyadic = new float[vocab];
        Arrays.fill(dyadic, Float.NEGATIVE_INFINITY);
        int[] kept = {0, vocab / 3, vocab - 2, vocab - 1};
        for (int idx : kept) dyadic[idx] = 0f;
        Set<Long> seen = new HashSet<>();
        for (long seed = 1; seed <= 64; seed++) {
            long root = TokenSampleReference.resolveSeed(seed);
            int expected = TokenSampleReference.sample(dyadic, 1.0, 0, 0.0, root, 0L);
            long[] got = nativeSample(dyadic, 1, vocab, DataType.FLOAT, 1.0, 0, 0.0, seed);
            assertEquals(expected, got[0], "vocab=" + vocab + " seed=" + seed + ": dyadic tail-chunk draw");
            seen.add(got[0]);
        }
        assertTrue(seen.contains((long) (vocab - 1)),
                "vocab=" + vocab + ": the last element of the last partial chunk was never selected");
    }

    @ParameterizedTest(name = "dtype={0}")
    @ValueSource(strings = {"HALF", "BFLOAT16"})
    @DisplayName("HALF/BFLOAT16 logits: sampler widens the consumed values exactly like the reference")
    void reducedPrecisionLogitsMatchReference(String dtypeName) {
        DataType dt = DataType.valueOf(dtypeName);

        // Greedy over the consumed (widened) values.
        int vocab = 4099;
        float[] greedyRows = quantizedRows(59L, 2, vocab, -4f, 64);
        greedyRows[333] = 6f;
        greedyRows[vocab + 4098] = 6f;
        float[] consumedGreedy = consumed(greedyRows, 2, vocab, dt);
        long[] greedy = nativeGreedy(greedyRows, 2, vocab, dt);
        for (int r = 0; r < 2; r++) {
            assertEquals(TokenSampleReference.greedy(row(consumedGreedy, r, vocab)), greedy[r],
                    dt + " row=" + r + ": greedy");
        }

        // Exact dyadic draws (values exactly representable in HALF and BFLOAT16).
        int small = 1009;
        float[] dyadic = new float[small];
        Arrays.fill(dyadic, Float.NEGATIVE_INFINITY);
        for (int idx : new int[]{2, 501, 1007, 1008}) dyadic[idx] = 2.5f;
        float[] tiesTopK = quantizedRows(61L, 1, small, -6f, 48);
        for (int idx : new int[]{5, 300, 700, 1008}) tiesTopK[idx] = 3f;
        float[] consumedTies = consumed(tiesTopK, 1, small, dt);
        for (long seed = 1; seed <= 64; seed++) {
            long root = TokenSampleReference.resolveSeed(seed);
            assertEquals(TokenSampleReference.sample(dyadic, 1.0, 0, 0.0, root, 0L),
                    nativeSample(dyadic, 1, small, dt, 1.0, 0, 0.0, seed)[0],
                    dt + " seed=" + seed + ": dyadic draw");
            assertEquals(TokenSampleReference.sample(consumedTies, 1.0, 2, 0.0, root, 0L),
                    nativeSample(tiesTopK, 1, small, dt, 1.0, 2, 0.0, seed)[0],
                    dt + " seed=" + seed + ": top-k ties");
        }

        // General rows, skip-guarded, reference over the consumed values.
        float[] peaked = peakedRows(67L, 2, small);
        Tally tally = new Tally(dt + " general");
        for (long seed = 1; seed <= 20; seed++) {
            assertSampleParity(dt + " seed=" + seed, peaked, 2, small, dt, 0.8, 40, 0.9, seed, tally);
        }
        tally.verify();
    }

    @ParameterizedTest(name = "rank-1 dtype={0}")
    @ValueSource(strings = {"FLOAT", "HALF", "BFLOAT16"})
    @DisplayName("rank-1 [V] logits: one row, same tokens as the reference")
    void rankOneLogitsSampleOneRow(String dtypeName) {
        DataType dt = DataType.valueOf(dtypeName);
        int vocab = 1009;
        float[] logits = peakedRows(107L, 1, vocab);
        logits[613] = 6f;
        float[] seen = consumed(logits, 1, vocab, dt);
        INDArray rank1 = Nd4j.create(logits.clone(), new long[]{vocab}, dt);
        try {
            assertEquals(TokenSampleReference.greedy(seen), shapedGreedy(rank1, 1)[0],
                    dt + ": rank-1 greedy");
            Tally tally = new Tally(dt + " rank-1");
            for (long seed = 1; seed <= 24; seed++) {
                long got = shapedSample(rank1, 1, 0.8, 40, 0.9, seed)[0];
                assertTokenParity(dt + " rank-1 seed=" + seed, got, seen, 0.8, 40, 0.9,
                        TokenSampleReference.resolveSeed(seed), 0, tally);
            }
            tally.verify();
        } finally {
            closeAll(rank1);
        }
    }

    @ParameterizedTest(name = "rank-3 dtype={0}")
    @ValueSource(strings = {"FLOAT", "HALF", "BFLOAT16"})
    @DisplayName("rank-3 [B, S, V] logits: every row samples its LAST position only")
    void rankThreeLogitsSampleTheLastPosition(String dtypeName) {
        DataType dt = DataType.valueOf(dtypeName);
        int batch = 2;
        int positions = 3;
        int vocab = 1009;
        float[] last = peakedRows(109L, batch, vocab);
        last[211] = 6f;
        last[vocab + 977] = 6f;
        // Earlier positions carry a far larger maximum elsewhere: reading any position but S-1
        // changes the greedy token.
        float[] full = new float[batch * positions * vocab];
        for (int b = 0; b < batch; b++) {
            for (int p = 0; p < positions; p++) {
                int base = (b * positions + p) * vocab;
                if (p == positions - 1) {
                    System.arraycopy(last, b * vocab, full, base, vocab);
                } else {
                    Arrays.fill(full, base, base + vocab, -4f);
                    full[base + 5 + p] = 9f;
                }
            }
        }
        float[] seen = consumed(last, batch, vocab, dt);
        INDArray rank3 = Nd4j.create(full, new long[]{batch, positions, vocab}, dt);
        try {
            long[] greedy = shapedGreedy(rank3, batch);
            for (int r = 0; r < batch; r++) {
                assertEquals(TokenSampleReference.greedy(row(seen, r, vocab)), greedy[r],
                        dt + " row=" + r + ": rank-3 greedy must read position S-1");
            }
            Tally tally = new Tally(dt + " rank-3");
            for (long seed = 1; seed <= 16; seed++) {
                long[] got = shapedSample(rank3, batch, 0.8, 40, 0.9, seed);
                for (int r = 0; r < batch; r++) {
                    assertTokenParity(dt + " rank-3 seed=" + seed + " row=" + r, got[r], row(seen, r, vocab),
                            0.8, 40, 0.9, TokenSampleReference.resolveSeed(seed), r, tally);
                }
            }
            tally.verify();
        } finally {
            closeAll(rank3);
        }
    }

    @Test
    @DisplayName("rank-3 [B, S, V] filters: position S-1 filtered like the rank-2 row, positions 0..S-2 copied")
    void rankThreeFiltersTouchOnlyTheLastPosition() {
        int batch = 2;
        int positions = 2;
        int vocab = 1009;
        float[] last = xtcRows(batch, vocab);
        float[] lead = quantizedRows(113L, batch, vocab, -4f, 64);
        float[] full = new float[batch * positions * vocab];
        for (int b = 0; b < batch; b++) {
            System.arraycopy(lead, b * vocab, full, (b * positions) * vocab, vocab);
            System.arraycopy(last, b * vocab, full, (b * positions + 1) * vocab, vocab);
        }
        double threshold = 0.05;
        long seed = 31L;
        long root = TokenSampleReference.resolveSeed(seed);
        INDArray rank3 = Nd4j.create(full.clone(), new long[]{batch, positions, vocab}, DataType.FLOAT);
        INDArray[] xtc = Nd4j.getExecutioner().exec(new XtcFilter(rank3, 1.0, threshold, seed));
        try {
            assertArrayEquals(new long[]{batch, positions, vocab}, xtc[0].shape(), "rank-3 XTC output shape");
            float[] got = xtc[0].castTo(DataType.FLOAT).toFloatVector();
            for (int b = 0; b < batch; b++) {
                assertArrayEquals(row(lead, b, vocab), Arrays.copyOfRange(got, (b * positions) * vocab,
                        (b * positions + 1) * vocab), 0f, "row=" + b + ": position 0 must be copied unchanged");
                float[] expected = row(last, b, vocab);
                TokenSampleReference.applyXtc(expected, 1.0, threshold, root, b);
                assertArrayEquals(expected, Arrays.copyOfRange(got, (b * positions + 1) * vocab,
                        (b * positions + 2) * vocab), 0f, "row=" + b + ": position S-1 XTC");
            }
        } finally {
            closeAll(xtc);
            closeAll(rank3);
        }
    }

    // =====================================================================================
    // 6b. Kernel structure: one dispatch per sampler op per step (CUDA launch count)
    // =====================================================================================

    @ParameterizedTest(name = "dispatches op={0}")
    @ValueSource(strings = {"greedy", "sample", "penalties", "typicalP", "xtc"})
    @DisplayName("each sampler op is exactly one compute dispatch per step in a captured segment")
    void everySamplerOpIsOneDispatchPerStep(String kind) {
        int rows = 2;
        int vocab = 1013;
        // Plan lifecycle (NativeDynamicShapePlan::execute/advancePlanPhase): step 0 runs
        // slot-by-slot and AUTO_SEALs to SHAPES_FROZEN; pointer-stability observations only
        // start at postFreezeExecCount >= 2 (step 2) and seal() needs TWO consecutive stable
        // observations (PlanLifecycle::pointersStable), so the plan first reaches REPLAYING
        // on step 3. Four steps is the minimum that can satisfy assertFullyReplaying.
        int steps = 4;
        long[][] ids = {{1, 1, 5, 9}, {0, 2, 700, 701}};
        DspDiagnostics.clear();
        // GRAPH_REPLAY for the vulkan_backend capture/replay JSON summary (device_name,
        // num_dispatches, replay_count: libnd4j/include/graph/impl/DspDiagnostics.cpp:677-699);
        // FALLBACK so assertNoFallbacks below observes rather than vacuously passes — the
        // native ring only records a category's events while that category is enabled.
        DspDiagnostics.Scope replayEvents = DspDiagnostics.scope(
                DspDiagnostics.GRAPH_REPLAY | DspDiagnostics.FALLBACK);
        SameDiff graph = SameDiff.create();
        String diagnosticJson;
        try {
            Map<String, INDArray> inputs = new LinkedHashMap<>();
            SDVariable logits = graph.placeHolder("logits", DataType.FLOAT, rows, vocab);
            inputs.put("logits", Nd4j.create(peakedRows(127L, rows, vocab), new long[]{rows, vocab}, DataType.FLOAT));
            SDVariable out;
            switch (kind) {
                case "greedy":
                    out = new TokenSample(graph, logits).outputVariable();
                    break;
                case "sample":
                    out = new TokenSample(graph, logits, 0.8, 40, 0.9, 77L).outputVariable();
                    break;
                case "penalties": {
                    long[] flatIds = new long[rows * ids[0].length];
                    for (int r = 0; r < rows; r++) System.arraycopy(ids[r], 0, flatIds, r * ids[r].length, ids[r].length);
                    SDVariable inputIds = graph.placeHolder("ids", DataType.INT64, rows, ids[0].length);
                    inputs.put("ids", Nd4j.createFromArray(flatIds).reshape(rows, ids[0].length));
                    out = new SamplingPenalties(graph, logits, inputIds, 2.0, 0.125, 0.25, 0.02).outputVariable();
                    break;
                }
                case "typicalP":
                    out = new TypicalPFilter(graph, logits, 0.5).outputVariable();
                    break;
                case "xtc":
                    out = new XtcFilter(graph, logits, 1.0, 0.05, 77L).outputVariable();
                    break;
                default:
                    throw new IllegalArgumentException(kind);
            }
            String outName = out.name();
            Tally sampleTally = new Tally(kind + " graph sampling");
            graph.getSessions().clear();
            graph.setDspAutoCompileEnabled(true);
            graph.setDspNativeAutoCompileEnabled(true);
            graph.setDspFallbackToAutoIfTritonUnavailable(false);
            graph.compileDynamicShapePlan(new String[]{outName}).assignDevices(Collections.singletonMap(
                    Nd4j.getAffinityManager().getDeviceForCurrentThread(), 1L));
            for (int step = 0; step < steps; step++) {
                if (step > 0) {
                    inputs.get("logits").assign(Nd4j.create(peakedRows(127L + step, rows, vocab),
                            new long[]{rows, vocab}, DataType.FLOAT));
                }
                float[] stepLogits = inputs.get("logits").toFloatVector();
                INDArray result = graph.output(inputs, outName).get(outName);
                assertNotNull(result, kind + ": no output at step " + step);
                if ("greedy".equals(kind)) {
                    for (int r = 0; r < rows; r++) {
                        assertEquals(TokenSampleReference.greedy(row(stepLogits, r, vocab)), result.getLong(r),
                                kind + " step=" + step + " row=" + r + ": greedy token");
                    }
                } else if ("xtc".equals(kind)) {
                    float[] got = result.castTo(DataType.FLOAT).toFloatVector();
                    long root = TokenSampleReference.resolveSeed(77L);
                    for (int r = 0; r < rows; r++) {
                        float[] expected = row(stepLogits, r, vocab);
                        if (xtcNearThreshold(expected, 0.05, 1e-5)) continue;
                        TokenSampleReference.applyXtc(expected, 1.0, 0.05, root, r);
                        assertArrayEquals(expected, row(got, r, vocab), 0f,
                                kind + " step=" + step + " row=" + r + ": XTC output");
                    }
                } else if ("penalties".equals(kind)) {
                    float[] got = result.castTo(DataType.FLOAT).toFloatVector();
                    for (int r = 0; r < rows; r++) {
                        float[] expected = row(stepLogits, r, vocab);
                        TokenSampleReference.applyPenalties(expected, counts(ids[r], vocab), 2.0, 0.125, 0.25);
                        if (minPNearCut(expected, 0.02, 1e-3f)) continue;
                        TokenSampleReference.applyMinP(expected, 0.02);
                        assertArrayEquals(expected, row(got, r, vocab), 0f,
                                kind + " step=" + step + " row=" + r + ": penalties + min-p output");
                    }
                } else if ("sample".equals(kind)) {
                    long root = TokenSampleReference.resolveSeed(77L);
                    for (int r = 0; r < rows; r++) {
                        assertTokenParity(kind + " step=" + step + " row=" + r, result.getLong(r),
                                row(stepLogits, r, vocab), 0.8, 40, 0.9, root, r, sampleTally);
                    }
                } else {
                    float[] got = result.castTo(DataType.FLOAT).toFloatVector();
                    for (int i = 0; i < got.length; i++) {
                        assertTrue(Float.floatToIntBits(got[i]) == Float.floatToIntBits(stepLogits[i])
                                        || got[i] == Float.NEGATIVE_INFINITY,
                                kind + " step=" + step + " i=" + i + ": typical-p must keep or mask, got " + got[i]);
                    }
                }
            }
            if ("sample".equals(kind)) sampleTally.verify();
            assertEquals(1, graph.dsp().numSegments(), kind + ": a one-op graph must compile as exactly one segment");
            DspPlanAssertions.assertFullyReplaying(graph, kind);
            DspPlanAssertions.assertAllSegmentsCompiledWith(graph, "Vulkan", kind);
            DspPlanAssertions.assertNoSlotBySlotFallback(graph, kind);
            DspPlanAssertions.assertNoFallbacks(graph, kind);
            diagnosticJson = nativeOps.dspDiagGetJsonReport();
        } finally {
            replayEvents.close();
            graph.close();
        }
        assertNotNull(diagnosticJson, kind + ": Vulkan diagnostic report is null");
        assertTrue(diagnosticJson.contains("vulkan_backend CAPTURE_DONE"),
                () -> kind + ": no real Vulkan capture event:\n" + diagnosticJson);
        assertEquals(1L, jsonLongMetric(diagnosticJson, "num_dispatches"),
                () -> kind + ": the sampler op must be ONE compute dispatch per step (CUDA token_sample.cu "
                        + "launch count; stop suppression and the history histogram are folded in):\n"
                        + diagnosticJson);
        assertTrue(jsonLongMetric(diagnosticJson, "replay_count") > 0,
                () -> kind + ": replay_count must be positive:\n" + diagnosticJson);
    }

    // =====================================================================================
    // 7. Seeds
    // =====================================================================================

    @Test
    @DisplayName("seed <= 0 resolves to a valid (wall-clock) root: in-range, kept-set tokens")
    void seedAtOrBelowZeroResolvesToAValidNondeterministicRoot() {
        int vocab = 1009;
        float[] logits = peakedRows(71L, 1, vocab);
        logits[777] = 9f;   // unique maximum
        boolean[] top8 = keptByTopK(logits, 1.0, 8);
        float[] xtc = xtcRows(1, vocab);
        float[] xtcExpected = xtc.clone();
        // Probability 1.0 fires for every root (u < 1), so the output is root-independent.
        TokenSampleReference.applyXtc(xtcExpected, 1.0, 0.05, 1L, 0L);
        float[] xtcOtherRoot = xtc.clone();
        TokenSampleReference.applyXtc(xtcOtherRoot, 1.0, 0.05, 987654321L, 0L);
        assertArrayEquals(xtcExpected, xtcOtherRoot, 0f, "fixture: XTC at p=1.0 must be root-independent");

        for (long seed : new long[]{0L, -1L, -7L, Long.MIN_VALUE}) {
            final long s = seed;
            assertThrows(IllegalArgumentException.class, () -> TokenSampleReference.resolveSeed(s),
                    "the reference must refuse to reproduce a wall-clock root");
            for (int repeat = 0; repeat < 8; repeat++) {
                long token = nativeSample(logits, 1, vocab, DataType.FLOAT, 1.0, 8, 0.0, seed)[0];
                assertTrue(token >= 0 && token < vocab, "seed=" + seed + ": token out of range " + token);
                assertTrue(top8[(int) token], "seed=" + seed + ": token " + token + " is outside the top-8 kept set");
                assertEquals(777L, nativeSample(logits, 1, vocab, DataType.FLOAT, 1.0, 1, 0.0, seed)[0],
                        "seed=" + seed + ": topK=1 over a unique maximum must select it");
            }
            assertArrayEquals(xtcExpected, nativeXtc(xtc, 1, vocab, 1.0, 0.05, seed), 0f,
                    "seed=" + seed + ": XTC at p=1.0");
        }
    }

    @Test
    @DisplayName("step seed = resolved + step (0 -> 1), including 64-bit bases")
    void stepSeedProgressionMatchesReference() {
        long[] bases = {1L, 977L, 1L << 32, (1L << 40) + 12345L, 0x7FFFFFFF00000000L + 5L};
        int vocab = 256;
        float[] zeros = new float[2 * vocab];
        float[] peaked = peakedRows(73L, 1, 1009);
        Tally tally = new Tally("step seeds");
        for (long base : bases) {
            long resolved = TokenSampleReference.resolveSeed(base);
            long previous = Long.MIN_VALUE;
            for (long step = 0; step < 16; step++) {
                long stepSeed = TokenSampleReference.resolveStepSeed(resolved, step);
                assertTrue(previous != stepSeed, "fixture: step seeds must advance");
                previous = stepSeed;
                long[] got = nativeSample(zeros, 2, vocab, DataType.FLOAT, 1.0, 0, 0.0, stepSeed);
                for (int r = 0; r < 2; r++) {
                    assertEquals(TokenSampleReference.sample(row(zeros, r, vocab), 1.0, 0, 0.0, stepSeed, r), got[r],
                            "base=" + base + " step=" + step + " row=" + r + ": dyadic step draw");
                }
                assertSampleParity("base=" + base + " step=" + step, peaked, 1, 1009, DataType.FLOAT,
                        0.9, 40, 0.9, stepSeed, tally);
            }
        }
        tally.verify();
        assertEquals(1L, TokenSampleReference.resolveStepSeed(-3L, 3L), "fixture: a zero step root maps to 1");
    }

    @Test
    @DisplayName("a 64-bit seed with zero low 32 bits is NOT remapped to 1")
    void seedWithZeroLow32BitsIsNotRemappedToOne() {
        int rows = 8;
        int vocab = 256;
        float[] zeros = new float[rows * vocab];
        float[] xtc = xtcRows(rows, 1009);
        for (long seed : new long[]{1L << 32, 5L << 32}) {
            boolean differsFromOne = false;
            for (int r = 0; r < rows; r++) {
                differsFromOne |= TokenSampleReference.uniform(seed, r, TokenSampleReference.DRAW_TARGET)
                        != TokenSampleReference.uniform(1L, r, TokenSampleReference.DRAW_TARGET);
            }
            assertTrue(differsFromOne, "fixture: seed " + seed + " must draw differently from seed 1");

            long[] got = nativeSample(zeros, rows, vocab, DataType.FLOAT, 1.0, 0, 0.0, seed);
            for (int r = 0; r < rows; r++) {
                assertEquals(TokenSampleReference.sample(row(zeros, r, vocab), 1.0, 0, 0.0, seed, r), got[r],
                        "seed=" + seed + " row=" + r + ": target draw (zero low word must not be remapped)");
            }
            float[] gotXtc = nativeXtc(xtc, rows, 1009, 0.5, 0.05, seed);
            for (int r = 0; r < rows; r++) {
                float[] expected = row(xtc, r, 1009);
                TokenSampleReference.applyXtc(expected, 0.5, 0.05, seed, r);
                assertArrayEquals(expected, row(gotXtc, r, 1009), 0f,
                        "seed=" + seed + " row=" + r + ": XTC gate draw (zero low word must not be remapped)");
            }
        }
    }

    // =====================================================================================
    // 8. CDF boundary and greedyTakeOther fallback
    // =====================================================================================

    @Test
    @DisplayName("near-CDF-boundary draws still select a kept token adjacent to the reference token")
    void nearCdfBoundarySeedsStillPickAKeptToken() {
        int vocab = 1009;
        int topK = 40;
        float[] logits = peakedRows(79L, 1, vocab);
        boolean[] kept = keptByTopK(logits, 1.0, topK);
        List<Integer> keptOrder = new ArrayList<>();
        for (int v = 0; v < vocab; v++) if (kept[v]) keptOrder.add(v);
        float wideEps = 2e-3f;
        int flagged = 0;
        for (long seed = 1; seed <= 1500; seed++) {
            long root = TokenSampleReference.resolveSeed(seed);
            int expected = TokenSampleReference.sample(logits, 1.0, topK, 0.0, root, 0L);
            long got = nativeSample(logits, 1, vocab, DataType.FLOAT, 1.0, topK, 0.0, seed)[0];
            assertTrue(got >= 0 && got < vocab && kept[(int) got],
                    "seed=" + seed + ": token " + got + " is not a kept top-k token");
            if (TokenSampleReference.nearCdfBoundary(logits, 1.0, topK, 0.0, root, 0L, wideEps)) {
                flagged++;
                int refPos = keptOrder.indexOf(expected);
                int gotPos = keptOrder.indexOf((int) got);
                assertTrue(Math.abs(refPos - gotPos) <= 1,
                        "seed=" + seed + ": a boundary flip may only move to the adjacent kept token (ref="
                                + expected + " got=" + got + ")");
            } else {
                assertEquals(expected, got, "seed=" + seed + ": not near a boundary, must match exactly");
            }
        }
        assertTrue(flagged > 0, "fixture: the sweep never exercised a near-boundary draw");
    }

    @Test
    @DisplayName("the index-order scan reaches the last kept token (no spurious greedyTakeOther fallback)")
    void lastKeptTokenIsReachedWithoutSpuriousGreedyFallback() {
        int vocab = 4099;
        int[][] keptSets = {{7, 4095}, {7, 1500, 4000, 4098}};
        for (int[] keptSet : keptSets) {
            float[] logits = new float[vocab];
            Arrays.fill(logits, Float.NEGATIVE_INFINITY);
            for (int idx : keptSet) logits[idx] = 0f;
            int first = keptSet[0];
            int last = keptSet[keptSet.length - 1];
            int highU = 0;
            int lowU = 0;
            for (long seed = 1; seed <= 20000 && (highU < 4 || lowU < 4); seed++) {
                long root = TokenSampleReference.resolveSeed(seed);
                float u = TokenSampleReference.uniform(root, 0L, TokenSampleReference.DRAW_TARGET);
                boolean high = u > 0.999f;
                boolean low = u < 0.001f;
                if (!high && !low && seed > 200) continue;
                int expected = TokenSampleReference.sample(logits, 1.0, 0, 0.0, root, 0L);
                long got = nativeSample(logits, 1, vocab, DataType.FLOAT, 1.0, 0, 0.0, seed)[0];
                assertEquals(expected, got, "kept=" + Arrays.toString(keptSet) + " seed=" + seed + " u=" + u);
                if (high) {
                    highU++;
                    assertEquals(last, got, "u=" + u + ": the scan must reach the LAST kept token; the greedy "
                            + "fallback would return the lowest-index tie " + first);
                }
                if (low) {
                    lowU++;
                    assertEquals(first, got, "u=" + u + ": a tiny target must stop at the FIRST kept token");
                }
            }
            assertTrue(highU > 0, "fixture: no seed with u > 0.999 found for " + Arrays.toString(keptSet));
            assertTrue(lowU > 0, "fixture: no seed with u < 0.001 found for " + Arrays.toString(keptSet));
        }
    }

    // =====================================================================================
    // 8b. Overflow saturation (TokenPrograms.cpp tokenTemperatureGraph / tokenPenaltyGraph,
    //     CUDA tokenSampleTemperatureScale)
    // =====================================================================================

    /**
     * Every unmasked logit of a row overflows under temperature 0.5: FLOAT -Float.MAX_VALUE and
     * BFLOAT16 lowest-unmasked (0xFF7E) times 2 exceed the float accumulator. The mask is decided
     * on the raw logit, so they are candidates; tokenTemperatureGraph saturates tv to -FLT_MAX, the
     * row max stays finite and the kept mass is exp(0) per column, not {@code -inf - -inf = NaN}.
     * The Vulkan sampler must pick a real column (never V) in every row of a multi-chunk vocab,
     * for every seed and with top-K / top-P on, exactly as the reference (and CUDA).
     */
    @Test
    @DisplayName("every unmasked logit overflowing under temperature still yields a candidate, never V")
    void allUnmaskedOverflowUnderTemperaturePicksACandidate() {
        int rows = 2;
        int vocab = 4099;
        double temperature = 0.5;
        double[][] configs = {{0, 0.0}, {1, 0.0}, {0, 0.9}, {3, 0.5}};
        for (DataType dt : new DataType[]{DataType.FLOAT, DataType.BFLOAT16, DataType.HALF}) {
            float sentinel = TokenSampleReference.maskSentinel(dt);
            float lowest = overflowLowestUnmasked(dt);
            assertFalse(TokenSampleReference.isMasked(lowest, dt), "fixture: " + dt + " lowest is unmasked");
            if (dt != DataType.HALF) {
                assertEquals(Float.NEGATIVE_INFINITY, lowest * TokenSampleReference.inverseTemperature(temperature),
                        "fixture: " + dt + " the unsaturated product overflows the float accumulator");
            }
            float[] flat = new float[rows * vocab];
            Arrays.fill(flat, sentinel);
            flat[17] = Float.NEGATIVE_INFINITY;
            flat[3001] = lowest;                                  // row 0: one candidate, mid-vocab
            flat[vocab + 5] = lowest;                             // row 1: two tied candidates,
            flat[vocab + vocab - 1] = lowest;                     //        first and last chunk
            assertArrayEquals(flat, consumed(flat, rows, vocab, dt), 0f, "fixture: " + dt + " exact");

            long[] greedy = nativeGreedy(flat, rows, vocab, dt);
            assertEquals(3001L, greedy[0], dt + ": greedy row 0");
            assertEquals(5L, greedy[1], dt + ": greedy row 1 tie goes to the lowest index");

            Tally tally = new Tally("overflow " + dt);
            for (double[] cfg : configs) {
                int topK = (int) cfg[0];
                double topP = cfg[1];
                for (long seed = 1; seed <= 12; seed++) {
                    String label = dt + " topK=" + topK + " topP=" + topP + " seed=" + seed;
                    long[] got = nativeSample(flat, rows, vocab, dt, temperature, topK, topP, seed);
                    assertEquals(3001L, got[0], label + ": every unmasked column overflowed; the sampler must pick "
                            + "column 3001, not V = " + vocab + " (NaN kept mass)");
                    assertTrue(got[1] == 5L || got[1] == vocab - 1,
                            label + ": row 1 must pick one of its two saturated candidates, got " + got[1]);
                    long root = TokenSampleReference.resolveSeed(seed);
                    for (int r = 0; r < rows; r++) {
                        float[] logits = row(flat, r, vocab);
                        if (TokenSampleReference.nearCdfBoundary(logits, temperature, topK, topP, root, (long) r, EPS,
                                dt)) {
                            tally.windowed++;
                            continue;
                        }
                        assertEquals(TokenSampleReference.sample(logits, temperature, topK, topP, root, (long) r, dt),
                                got[r], label + " row=" + r + ": saturated columns weigh as the reference");
                        tally.compared++;
                    }
                }
            }
            assertTrue(tally.compared > 0, "fixture: " + dt + " compared no draw against the reference");
        }
    }

    /** DOUBLE logits accumulate in double: -Double.MAX_VALUE * 2 saturates to -DBL_MAX, not -inf. */
    @Test
    @DisplayName("DOUBLE: -Double.MAX_VALUE under temperature 0.5 is a candidate, never V")
    void doubleAllUnmaskedOverflowUnderTemperaturePicksACandidate() {
        assumeDtypeAdmitted(DataType.DOUBLE);
        int vocab = 1009;
        double[] logits = new double[vocab];
        Arrays.fill(logits, Double.NEGATIVE_INFINITY);
        logits[700] = -Double.MAX_VALUE;
        for (long seed = 1; seed <= 8; seed++) {
            INDArray in = Nd4j.create(logits.clone(), new long[]{1, vocab}, DataType.DOUBLE);
            INDArray[] out = Nd4j.getExecutioner().exec(new TokenSample(in, 0.5, 0, 0.9, seed));
            try {
                assertEquals(700L, readTokens(out[0], 1)[0], "seed " + seed + ": DOUBLE overflow row must not yield V");
            } finally {
                closeAll(out);
                closeAll(in);
            }
        }
    }

    /**
     * lowerPenalties saturates every step and clamps the store to the dtype's finite unmasked
     * range, as tokenSamplePenalize / tokenSampleStorePenalized: a punishing repetition penalty on
     * the lowest unmasked logit, a rewarding one on the highest, and a presence penalty that would
     * land -2 exactly on the HALF / BFLOAT16 sentinel all stay finite candidates; the penalized row
     * then still samples its only candidate.
     */
    @Test
    @DisplayName("penalties saturate into the finite unmasked range instead of overflowing into the mask")
    void penaltiesSaturateInsteadOfOverflowingIntoTheMask() {
        int vocab = 5;
        long[][] ids = {{0, 1, 2, 3}};
        int[] counts = counts(ids[0], vocab);
        for (DataType dt : new DataType[]{DataType.FLOAT, DataType.HALF, DataType.BFLOAT16}) {
            float sentinel = TokenSampleReference.maskSentinel(dt);
            float lowest = overflowLowestUnmasked(dt);
            float highest = overflowHighestFinite(dt);
            float[] logits = {lowest, sentinel, -2f, highest, 1f};
            assertArrayEquals(logits, consumed(logits, 1, vocab, dt), 0f, "fixture: " + dt + " exact");
            double[][] penalties = {{2.0, 0.0, 0.0}, {0.5, 0.0, 0.0}, {1.0, 0.0, highest}};
            for (double[] p : penalties) {
                String label = dt + " rep=" + p[0] + " pres=" + p[2];
                float[] expected = logits.clone();
                TokenSampleReference.applyPenalties(expected, counts, p[0], p[1], p[2], dt);
                assertArrayEquals(expected, consumed(expected, 1, vocab, dt), 0f, "fixture: " + label + " exact");
                float[] got = nativePenalties(logits, 1, vocab, dt, ids, DataType.INT64, p[0], p[1], p[2], 0.0);
                assertArrayEquals(expected, got, 0f, label + ": Vulkan penalties must saturate like the reference");
                assertEquals(sentinel, got[1], 0f, label + ": the masked column is untouched");
                for (int v : new int[]{0, 2, 3}) {
                    assertTrue(Float.isFinite(got[v]), label + ": column " + v + " overflowed to " + got[v]);
                    assertFalse(TokenSampleReference.isMasked(got[v], dt),
                            label + ": column " + v + " was pushed into the mask: " + got[v]);
                }
            }
            float[] lone = {lowest, sentinel, sentinel};
            float[] lonePenalized = nativePenalties(lone, 1, 3, dt, new long[][]{{0, 0}}, DataType.INT64,
                    2.0, 1.0, 1.0, 0.0);
            assertEquals(lowest, lonePenalized[0], 0f, dt + ": lone column stays at the lowest unmasked value");
            assertEquals(0L, nativeGreedy(lonePenalized, 1, 3, dt)[0], dt + ": greedy keeps the penalized column");
            for (long seed = 1; seed <= 4; seed++) {
                assertEquals(0L, nativeSample(lonePenalized, 1, 3, dt, 0.5, 0, 0.0, seed)[0],
                        dt + " seed " + seed + ": penalties + temperature must leave a candidate, not V");
            }
        }
    }

    /** Lowest finite UNMASKED value of {@code dt}, widened to float. */
    private static float overflowLowestUnmasked(DataType dt) {
        switch (dt) {
            case HALF: return -65472.0f;
            case BFLOAT16: return Float.intBitsToFloat(0xFF7E0000);
            default: return -Float.MAX_VALUE;
        }
    }

    /** Highest finite value of {@code dt}, widened to float. */
    private static float overflowHighestFinite(DataType dt) {
        switch (dt) {
            case HALF: return 65504.0f;
            case BFLOAT16: return Float.intBitsToFloat(0x7F7F0000);
            default: return Float.MAX_VALUE;
        }
    }

    // =====================================================================================
    // 9. No recompilation across parameter values (eager)
    // =====================================================================================

    @Test
    @DisplayName("value-only changes (seed/temperature/top-k/top-p/min-p/typical-p/XTC/penalties) never recompile")
    void repeatedEagerSamplingAcrossSeedsAndConfigsDoesNotRecompile() throws IOException {
        Environment env = Nd4j.getEnvironment();
        String previousDir = env.vulkanSpirvCacheDir();
        boolean previousEnabled = env.vulkanSpirvCacheEnabled();
        Path dir = Files.createTempDirectory("vk-token-sampler-spirv");
        try {
            env.setVulkanSpirvCacheEnabled(true);
            env.setVulkanSpirvCacheDir(dir.toString());
            assumeFalse(env.vulkanAlwaysCompile(),
                    "vulkanAlwaysCompile forces a pipeline compile on every dispatch by design, so a "
                            + "no-recompile assertion is meaningless under that debug setting");

            int rows = 2;
            int vocab = 1013;
            float[] flat = peakedRows(83L, rows, vocab);
            long[][] ids = {{1, 1, 5, 9, 9, 1012}, {0, 2, 2, 2, 700, 701}};

            runEagerSamplerIteration(flat, rows, vocab, ids, 0);   // warm-up: compiles every structure once
            assertTrue(nativeOps.getVulkanPipelineCompileCount() >= 0,
                    "the Vulkan binding does not export getVulkanPipelineCompileCount()");

            env.clearVulkanCacheCounters();
            nativeOps.resetTritonCounters();
            nativeOps.resetVulkanPipelineCompileCount();
            for (int i = 1; i <= 16; i++) {
                runEagerSamplerIteration(flat, rows, vocab, ids, i);
            }
            long pipelineCompiles = nativeOps.getVulkanPipelineCompileCount();
            long spirvCompiles = nativeOps.getVulkanSpirvCompileCount();
            long misses = env.vulkanSpirvDiskMisses();
            long stores = env.vulkanSpirvDiskStores();
            long diskHits = env.vulkanSpirvDiskHits();
            long memoryHits = nativeOps.getTritonCacheHitCount();
            assertEquals(0L, pipelineCompiles, "value-only sampler changes built new Vulkan pipelines");
            assertEquals(0L, spirvCompiles, "value-only sampler changes lowered new SPIR-V modules");
            assertEquals(0L, misses, "value-only sampler changes compiled new SPIR-V modules (disk misses)");
            assertEquals(0L, stores, "value-only sampler changes stored new SPIR-V modules");
            assertEquals(0L, diskHits, "value-only sampler changes missed the in-memory pipeline cache "
                    + "(served from disk, i.e. a new pipeline key per value)");
            assertTrue(memoryHits > 0, "the eager sampler dispatches never reached the Vulkan pipeline cache "
                    + "(getTritonCacheHitCount() == 0 after 16 iterations)");
        } finally {
            env.setVulkanSpirvCacheDir(previousDir);
            env.setVulkanSpirvCacheEnabled(previousEnabled);
            deleteRecursively(dir);
        }
    }

    /** One iteration of every eager sampler structure; only VALUES depend on {@code i}. */
    private static void runEagerSamplerIteration(float[] flat, int rows, int vocab, long[][] ids, int i) {
        double rep = 1.1 + 0.05 * i;
        double freq = 0.05 + 0.01 * i;
        double pres = 0.1 + 0.02 * i;
        double minP = 0.01 + 0.002 * i;
        double typicalP = 0.5 + 0.02 * i;
        double xtcP = 0.3 + 0.03 * i;
        double xtcT = 0.04 + 0.001 * i;
        double temperature = 0.6 + 0.05 * i;
        int topK = 20 + i;
        double topP = 0.7 + 0.01 * i;
        long seed = 1000L + i;

        float[] penalized = nativePenalties(flat, rows, vocab, ids, rep, freq, pres, minP);
        float[] typical = nativeTypicalP(penalized, rows, vocab, typicalP);
        float[] xtc = nativeXtc(typical, rows, vocab, xtcP, xtcT, seed);
        long[] sampled = nativeSample(xtc, rows, vocab, DataType.FLOAT, temperature, topK, topP, seed);
        long[] greedy = nativeGreedy(flat, rows, vocab, DataType.FLOAT);
        for (int r = 0; r < rows; r++) {
            assertTrue(sampled[r] >= 0 && sampled[r] < vocab, "iteration " + i + " row " + r + ": token out of range");
            assertEquals(TokenSampleReference.greedy(row(flat, r, vocab)), greedy[r], "iteration " + i + " row " + r);
        }
    }

    // =====================================================================================
    // 10. Native decode session on Vulkan
    // =====================================================================================

    @Test
    @DisplayName("decode session: token stream equals the reference stream for a fixed seed")
    void decodeStreamMatchesReferenceForFixedSeed() {
        int vocab = 1009;
        float[] logits = peakedRows(89L, 1, vocab);
        DecodeCase base = new DecodeCase();
        base.maxNewTokens = 8;
        base.temperature = 0.9;
        base.topK = 40;
        base.topP = 0.9;
        try (SamplerPlan plan = new SamplerPlan(logits, DataType.FLOAT)) {
            long first = findStableSeed(logits, base, 1L);
            long second = findStableSeed(logits, base, first + 1);
            for (long seed : new long[]{first, second}) {
                DecodeCase c = base.withSeed(seed);
                long[] expected = referenceStream(logits, c, null);
                long[] got = runDecode(plan, c);
                assertArrayEquals(expected, got, "seed=" + seed + ": decode stream");
                assertArrayEquals(got, runDecode(plan, c), "seed=" + seed + ": a rerun must reproduce the stream");
            }
        }
    }

    @Test
    @DisplayName("decode session: stop ids are suppressed below minNewTokens and terminate afterwards")
    void decodeStopIdsAreSuppressedUntilMinNewTokens() {
        int vocab = 64;
        float[] logits = quantizedRows(97L, 1, vocab, -2f, 32);
        logits[9] = 6f;    // argmax, and a stop id
        logits[33] = 5f;   // second stop id
        Set<Integer> stops = new HashSet<>(Arrays.asList(9, 33));
        try (SamplerPlan plan = new SamplerPlan(logits, DataType.FLOAT)) {
            DecodeCase suppressed = new DecodeCase();
            suppressed.maxNewTokens = 8;
            suppressed.minNewTokens = 8;
            suppressed.temperature = 1.0;
            suppressed.topK = 16;
            suppressed.stopIds = stops;
            suppressed = suppressed.withSeed(findStableSeed(logits, suppressed, 1L));
            long[] got = runDecode(plan, suppressed);
            assertArrayEquals(referenceStream(logits, suppressed, null), got, "suppressed stream");
            for (long token : got) {
                assertFalse(stops.contains((int) token), "stop id " + token + " emitted below minNewTokens");
            }

            DecodeCase terminating = suppressed.copy();
            terminating.maxNewTokens = 10;
            terminating.minNewTokens = 4;
            terminating = terminating.withSeed(findStableSeed(logits, terminating, 1L));
            long[] expected = referenceStream(logits, terminating, null);
            long[] stream = runDecode(plan, terminating);
            assertArrayEquals(expected, stream, "stream with stop termination after minNewTokens");
            for (int s = 0; s < Math.min(4, stream.length); s++) {
                assertFalse(stops.contains((int) stream[s]), "stop id emitted at step " + s + " < minNewTokens");
            }
        }
    }

    @Test
    @DisplayName("decode session: penalties + min-p + XTC + temperature/top-k/top-p + stop ids, step by step")
    void decodeAllStagesMatchReferenceStream() {
        int vocab = 1009;
        float[] logits = peakedRows(101L, 1, vocab);
        logits[PROMPT_TOKEN] = 3.5f;   // the prompt token is a contender, so step-0 penalties matter
        logits[500] = 4.5f;            // unique argmax; used as the stop id below
        DecodeCase c = new DecodeCase();
        c.maxNewTokens = 10;
        c.minNewTokens = 6;
        c.temperature = 0.9;
        c.topK = 40;
        c.topP = 0.9;
        c.repetitionPenalty = 2.0;
        c.frequencyPenalty = 0.125;
        c.presencePenalty = 0.25;
        c.minP = 0.02;
        c.xtcProbability = 0.5;
        c.xtcThreshold = 0.05;
        c.stopIds = new HashSet<>(Collections.singletonList(greedyIndex(logits)));
        assertEquals(500, greedyIndex(logits), "fixture: the stop id must be the unique argmax");
        try (SamplerPlan plan = new SamplerPlan(logits, DataType.FLOAT)) {
            DecodeCase fixed = c.withSeed(findStableSeed(logits, c, 1L));
            assertArrayEquals(referenceStream(logits, fixed, null), runDecode(plan, fixed),
                    "seed=" + fixed.seed + ": all-stage decode stream");
        }
    }

    @ParameterizedTest(name = "decode stop suppression dtype={0}")
    @ValueSource(strings = {"FLOAT", "HALF", "BFLOAT16"})
    @DisplayName("decode session: stop suppression masks with the per-dtype sentinel -infOrMax<T> "
            + "(-inf FLOAT, -65504 HALF, -3.3895314e38 BFLOAT16)")
    void decodeStopSuppressionMasksWithNegativeInfinityAcrossDtypes(String dtypeName) {
        DataType dt = DataType.valueOf(dtypeName);
        int vocab = 17;
        int stop = 3;
        float[] logits = new float[vocab];
        Arrays.fill(logits, -8f);
        logits[stop] = 6f;
        DecodeCase c = new DecodeCase();
        c.maxNewTokens = 8;
        c.minNewTokens = 8;
        c.temperature = 1.0;
        c.topK = 16;
        c.stopIds = new HashSet<>(Collections.singletonList(stop));
        c = c.withSeed(4242L);
        float[] seen = consumed(logits, 1, vocab, dt);
        try (SamplerPlan plan = new SamplerPlan(logits, dt)) {
            long[] got = runDecode(plan, c);
            for (int s = 0; s < got.length; s++) {
                assertTrue(got[s] != stop, dt + " step " + s + ": the suppressed stop id was sampled; the "
                        + "stop column must hold -infOrMax<" + dt + "> = " + TokenSampleReference.maskSentinel(dt)
                        + " (a value such as 0.0 leaves it the row maximum)");
            }
            // Dyadic after masking: 16 equal survivors -> exact parity, no skip.
            assertArrayEquals(referenceStream(seen, c, null), got, dt + ": stop-suppressed stream");
        }
    }

    @ParameterizedTest(name = "decode stop suppression, zero draw, dtype={0}")
    @ValueSource(strings = {"FLOAT", "HALF", "BFLOAT16"})
    @DisplayName("decode session: a suppressed stop id at column 0 is never sampled, even by a u == 0 draw")
    void decodeSuppressedStopIdSurvivesAZeroDraw(String dtypeName) {
        DataType dt = DataType.valueOf(dtypeName);
        int vocab = 17;
        int stop = 0;
        float[] logits = new float[vocab];
        Arrays.fill(logits, -8f);
        logits[stop] = 6f;
        DecodeCase c = new DecodeCase();
        c.maxNewTokens = 4;
        c.minNewTokens = 4;
        c.temperature = 1.0;
        c.topK = vocab;   // top-k keeps every column: only the mask can exclude the stop id
        c.stopIds = new HashSet<>(Collections.singletonList(stop));
        c = c.withSeed(ZERO_DRAW_SEED);
        long step0Root = TokenSampleReference.resolveStepSeed(TokenSampleReference.resolveSeed(c.seed), 0L);
        assertEquals(0.0f, TokenSampleReference.uniform(step0Root, 0L, TokenSampleReference.DRAW_TARGET),
                "fixture: step 0 must draw u == 0, so the index-order scan starts AT the masked stop column");
        float[] seen = consumed(logits, 1, vocab, dt);
        try (SamplerPlan plan = new SamplerPlan(logits, dt)) {
            long[] got = runDecode(plan, c);
            assertEquals(c.maxNewTokens, got.length, dt + ": no stop may terminate below minNewTokens");
            assertEquals(1L, got[0], dt + " step 0: u == 0 must select the first UNMASKED column; the stop column "
                    + "holds -infOrMax<" + dt + "> and must weigh exactly 0, not exp(-88)");
            for (int s = 0; s < got.length; s++) {
                assertTrue(got[s] != stop, dt + " step " + s + ": the suppressed stop id was sampled");
            }
            // Dyadic after masking: 16 equal survivors -> exact parity, no skip.
            assertArrayEquals(referenceStream(seen, c, null), got, dt + ": stop-suppressed zero-draw stream");
        }
    }

    @Test
    @DisplayName("decode session: min-p WITHOUT penalties (the kMinP stage), alone and behind stop suppression")
    void decodeMinPWithoutPenaltiesMatchesReferenceStream() {
        int vocab = 1009;
        float[] logits = peakedRows(131L, 1, vocab);
        logits[700] = 4.5f;    // unique argmax (peakedRows peaks top out at 4.0)
        logits[11] = 4.0f;
        logits[300] = 3.5f;
        logits[1008] = 3.375f;
        logits[650] = 3.25f;   // just below the min-p cut against 4.5
        assertEquals(700, greedyIndex(logits), "fixture: 700 must be the unique argmax");
        DecodeCase c = new DecodeCase();
        c.maxNewTokens = 8;
        c.temperature = 1.0;
        c.topK = 40;
        c.minP = 0.3;
        assertEquals(1.0, c.repetitionPenalty, 0.0, "fixture: no penalties, so the session plans kMinP");
        float logMinP = TokenSampleReference.minPLogThreshold(c.minP);
        DecodeCase withoutMinP = c.copy();
        withoutMinP.minP = 0.0;
        try (SamplerPlan plan = new SamplerPlan(logits, DataType.FLOAT)) {
            DecodeCase fixed = c.withSeed(findDiscriminatingSeed(logits, c, withoutMinP));
            long[] got = runDecode(plan, fixed);
            assertArrayEquals(referenceStream(logits, fixed, null), got, "seed=" + fixed.seed + ": kMinP stream");
            for (long token : got) {
                assertTrue(TokenSampleReference.minPKeeps(logits[(int) token], 4.5f, logMinP),
                        "token " + token + " (logit " + logits[(int) token] + ") is below the min-p cut");
            }

            // The argmax is a stop id held below minNewTokens: min-p must cut against the NEXT max (4.0).
            DecodeCase suppressed = c.copy();
            suppressed.minNewTokens = suppressed.maxNewTokens;
            suppressed.stopIds = new HashSet<>(Collections.singletonList(700));
            DecodeCase suppressedWithout = suppressed.copy();
            suppressedWithout.minP = 0.0;
            suppressed = suppressed.withSeed(findDiscriminatingSeed(logits, suppressed, suppressedWithout));
            long[] stream = runDecode(plan, suppressed);
            assertArrayEquals(referenceStream(logits, suppressed, null), stream,
                    "seed=" + suppressed.seed + ": stop suppression -> kMinP stream");
            for (long token : stream) {
                assertTrue(token != 700, "the suppressed stop id was emitted below minNewTokens");
                assertTrue(TokenSampleReference.minPKeeps(logits[(int) token], 4.0f, logMinP),
                        "token " + token + " is below the min-p cut taken against the post-suppression max 4.0");
            }
        }
    }

    @ParameterizedTest(name = "decode typical-p dtype={0}")
    @ValueSource(strings = {"FLOAT", "HALF", "BFLOAT16"})
    @DisplayName("decode session: typical-p < 1, alone and with min-p + XTC, matches the reference stream")
    void decodeTypicalPMatchesReferenceStream(String dtypeName) {
        DataType dt = DataType.valueOf(dtypeName);
        int vocab = 1009;
        float[] logits = typicalRow(vocab);
        assertArrayEquals(logits, consumed(logits, 1, vocab, dt), 0f, "fixture: logits must be exact in " + dt);
        DecodeCase c = new DecodeCase();
        c.maxNewTokens = 10;
        c.temperature = 0.9;
        c.topK = 40;
        c.typicalP = 0.45;
        DecodeCase withoutTypical = c.copy();
        withoutTypical.typicalP = 1.0;
        try (SamplerPlan plan = new SamplerPlan(logits, dt)) {
            DecodeCase fixed = c.withSeed(findDiscriminatingSeed(logits, c, withoutTypical));
            long[] got = runDecode(plan, fixed);
            assertArrayEquals(referenceStream(logits, fixed, null), got,
                    dt + " seed=" + fixed.seed + ": typical-p stream");
            for (long token : got) {
                float logit = logits[(int) token];
                assertTrue(logit == 2.5f || logit == 1.5f, dt + ": token " + token + " (logit " + logit
                        + ") is outside the typical set {2.5, 1.5}; typical-p 0.45 drops the argmax class");
            }

            // min-p 0.1 keeps {4.0, 2.5}; typical-p 0.45 then keeps only the tied 4.0 pair {11, 900};
            // XTC (fires with p=0.5) masks 900 and keeps the lowest tied index 11.
            DecodeCase combined = c.copy();
            combined.minP = 0.1;
            combined.xtcProbability = 0.5;
            combined.xtcThreshold = 0.03;
            DecodeCase combinedWithout = combined.copy();
            combinedWithout.typicalP = 1.0;
            combined = combined.withSeed(findDiscriminatingSeed(logits, combined, combinedWithout));
            long[] stream = runDecode(plan, combined);
            assertArrayEquals(referenceStream(logits, combined, null), stream,
                    dt + " seed=" + combined.seed + ": min-p -> typical-p -> XTC stream");
            for (long token : stream) {
                assertTrue(token == 11 || token == 900, dt + ": token " + token + " is outside {11, 900}");
            }
        }
    }

    @Test
    @DisplayName("decode session: repeated sessions with new seeds/configs never recompile")
    void repeatedDecodeSessionsAcrossSeedsAndConfigsDoNotRecompile() throws IOException {
        Environment env = Nd4j.getEnvironment();
        String previousDir = env.vulkanSpirvCacheDir();
        boolean previousEnabled = env.vulkanSpirvCacheEnabled();
        Path dir = Files.createTempDirectory("vk-token-sampler-decode-spirv");
        try {
            env.setVulkanSpirvCacheEnabled(true);
            env.setVulkanSpirvCacheDir(dir.toString());
            assumeFalse(env.vulkanAlwaysCompile(),
                    "vulkanAlwaysCompile forces a pipeline compile on every dispatch by design, so a "
                            + "no-recompile assertion is meaningless under that debug setting");

            int vocab = 1021;
            float[] logits = peakedRows(103L, 1, vocab);
            try (SamplerPlan plan = new SamplerPlan(logits, DataType.FLOAT)) {
                runDecode(plan, decodeIteration(0));   // warm-up: plan + every sampler structure
                assertTrue(nativeOps.getVulkanPipelineCompileCount() >= 0,
                        "the Vulkan binding does not export getVulkanPipelineCompileCount()");

                env.clearVulkanCacheCounters();
                nativeOps.resetTritonCounters();
                nativeOps.resetVulkanPipelineCompileCount();
                Tally tally = new Tally("decode no-recompile parity");
                for (int i = 1; i <= 6; i++) {
                    DecodeCase c = decodeIteration(i);
                    long[] got = runDecode(plan, c);
                    boolean[] fragile = new boolean[1];
                    long[] expected = referenceStream(logits, c, fragile);
                    if (fragile[0]) {
                        tally.skipped++;
                        assertTrue(got.length > 0, "iteration " + i + ": empty stream");
                    } else {
                        assertArrayEquals(expected, got, "iteration " + i + ": decode stream");
                        tally.compared++;
                    }
                }
                assertTrue(tally.compared > 0, "every decode iteration was CDF-boundary-fragile; no parity evidence");
                assertEquals(0L, nativeOps.getVulkanPipelineCompileCount(),
                        "value-only decode changes built new Vulkan pipelines");
                assertEquals(0L, nativeOps.getVulkanSpirvCompileCount(),
                        "value-only decode changes lowered new SPIR-V modules");
                assertEquals(0L, env.vulkanSpirvDiskMisses(), "value-only decode changes compiled new SPIR-V modules");
                assertEquals(0L, env.vulkanSpirvDiskStores(), "value-only decode changes stored new SPIR-V modules");
                assertEquals(0L, env.vulkanSpirvDiskHits(), "value-only decode changes missed the in-memory "
                        + "pipeline cache");
                assertTrue(nativeOps.getTritonCacheHitCount() > 0,
                        "the decode sampler never reached the Vulkan pipeline cache");
            }
        } finally {
            env.setVulkanSpirvCacheDir(previousDir);
            env.setVulkanSpirvCacheEnabled(previousEnabled);
            deleteRecursively(dir);
        }
    }

    /** Decode config for the no-recompile sweep: same structure every iteration, new values. */
    private static DecodeCase decodeIteration(int i) {
        DecodeCase c = new DecodeCase();
        c.maxNewTokens = 6;
        c.temperature = 0.7 + 0.05 * i;
        c.topK = 30 + i;
        c.topP = 0.8 + 0.01 * i;
        c.repetitionPenalty = 1.2 + 0.05 * i;
        c.frequencyPenalty = 0.05 + 0.01 * i;
        c.presencePenalty = 0.1 + 0.01 * i;
        c.minP = 0.01 + 0.002 * i;
        c.xtcProbability = 0.3 + 0.05 * i;
        c.xtcThreshold = 0.05;
        c.seed = 5000L + 17L * i;
        return c;
    }

    // =====================================================================================
    // Eager op helpers (Vulkan dispatch via Nd4j.getExecutioner())
    // =====================================================================================

    private static long[] nativeSample(float[] flat, int rows, int vocab, DataType dt,
                                       double temperature, int topK, double topP, long seed) {
        INDArray logits = logitsArray(flat, rows, vocab, dt);
        INDArray[] out = Nd4j.getExecutioner().exec(new TokenSample(logits, temperature, topK, topP, seed));
        try {
            return readTokens(out[0], rows);
        } finally {
            closeAll(out);
            closeAll(logits);
        }
    }

    private static long[] nativeGreedy(float[] flat, int rows, int vocab, DataType dt) {
        INDArray logits = logitsArray(flat, rows, vocab, dt);
        INDArray[] out = Nd4j.getExecutioner().exec(new TokenSample(logits));
        try {
            return readTokens(out[0], rows);
        } finally {
            closeAll(out);
            closeAll(logits);
        }
    }

    private static float[] nativePenalties(float[] flat, int rows, int vocab, long[][] ids,
                                           double rep, double freq, double pres, double minP) {
        return nativePenalties(flat, rows, vocab, DataType.FLOAT, ids, DataType.INT64, rep, freq, pres, minP);
    }

    /** sampling_penalties on {@code logitsType} logits with {@code idsType} (INT64 or INT32) ids. */
    private static float[] nativePenalties(float[] flat, int rows, int vocab, DataType logitsType, long[][] ids,
                                           DataType idsType, double rep, double freq, double pres, double minP) {
        int width = ids[0].length;
        long[] flatIds = new long[rows * width];
        for (int r = 0; r < rows; r++) {
            assertEquals(width, ids[r].length, "fixture: ragged ids");
            System.arraycopy(ids[r], 0, flatIds, r * width, width);
        }
        INDArray logits = logitsArray(flat, rows, vocab, logitsType);
        INDArray longIds = Nd4j.createFromArray(flatIds).reshape(rows, width);
        INDArray inputIds = idsType == DataType.INT64 ? longIds : longIds.castTo(idsType);
        assertEquals(idsType, inputIds.dataType(), "fixture: ids dtype");
        INDArray[] out = Nd4j.getExecutioner().exec(new SamplingPenalties(logits, inputIds, rep, freq, pres, minP));
        try {
            assertEquals(logitsType, out[0].dataType(), "sampling_penalties must keep the logits dtype");
            return out[0].castTo(DataType.FLOAT).toFloatVector();
        } finally {
            closeAll(out);
            closeAll(logits, inputIds);
            if (inputIds != longIds) closeAll(longIds);
        }
    }

    private static float[] nativeTypicalP(float[] flat, int rows, int vocab, double typicalP) {
        return nativeTypicalP(flat, rows, vocab, DataType.FLOAT, typicalP);
    }

    private static float[] nativeTypicalP(float[] flat, int rows, int vocab, DataType logitsType, double typicalP) {
        INDArray logits = logitsArray(flat, rows, vocab, logitsType);
        INDArray[] out = Nd4j.getExecutioner().exec(new TypicalPFilter(logits, typicalP));
        try {
            assertEquals(logitsType, out[0].dataType(), "typical_p_filter must keep the logits dtype");
            return out[0].castTo(DataType.FLOAT).toFloatVector();
        } finally {
            closeAll(out);
            closeAll(logits);
        }
    }

    private static float[] nativeXtc(float[] flat, int rows, int vocab, double probability,
                                     double threshold, long seed) {
        return nativeXtc(flat, rows, vocab, DataType.FLOAT, probability, threshold, seed);
    }

    private static float[] nativeXtc(float[] flat, int rows, int vocab, DataType logitsType, double probability,
                                     double threshold, long seed) {
        INDArray logits = logitsArray(flat, rows, vocab, logitsType);
        INDArray[] out = Nd4j.getExecutioner().exec(new XtcFilter(logits, probability, threshold, seed));
        try {
            assertEquals(logitsType, out[0].dataType(), "xtc_filter must keep the logits dtype");
            return out[0].castTo(DataType.FLOAT).toFloatVector();
        } finally {
            closeAll(out);
            closeAll(logits);
        }
    }

    /** Greedy token_sample over logits of any accepted rank (1, 2 or 3). */
    private static long[] shapedGreedy(INDArray logits, int rows) {
        INDArray[] out = Nd4j.getExecutioner().exec(new TokenSample(logits));
        try {
            return readTokens(out[0], rows);
        } finally {
            closeAll(out);
        }
    }

    /** Full token_sample over logits of any accepted rank (1, 2 or 3). */
    private static long[] shapedSample(INDArray logits, int rows, double temperature, int topK, double topP,
                                       long seed) {
        INDArray[] out = Nd4j.getExecutioner().exec(new TokenSample(logits, temperature, topK, topP, seed));
        try {
            return readTokens(out[0], rows);
        } finally {
            closeAll(out);
        }
    }

    /** One token against the reference row, with the same CDF-boundary window rule as assertSampleParity. */
    private static void assertTokenParity(String label, long got, float[] logits, double temperature, int topK,
                                          double topP, long root, int row, Tally tally) {
        assertTrue(got >= 0 && got < logits.length, label + ": token out of range " + got);
        if (TokenSampleReference.nearCdfBoundary(logits, temperature, topK, topP, root, (long) row, EPS)) {
            assertInsideCdfWindow(label, got, logits, temperature, topK, topP, root, row);
            tally.windowed++;
            return;
        }
        assertEquals(TokenSampleReference.sample(logits, temperature, topK, topP, root, (long) row), got, label);
        tally.compared++;
    }

    private static long jsonLongMetric(String json, String key) {
        Matcher matcher = Pattern.compile("\"" + Pattern.quote(key) + "\"\\s*:\\s*([0-9]+)").matcher(json);
        assertTrue(matcher.find(), () -> "Missing Vulkan diagnostic metric '" + key + "':\n" + json);
        return Long.parseLong(matcher.group(1));
    }

    /**
     * DOUBLE cases need fp64 compute: on a selected device that does not enable shaderFloat64/shaderInt64
     * they are skipped, not passed; a probe failure fails the case.
     */
    private static void assumeDtypeAdmitted(DataType dt) {
        VulkanTestDevices.assumeFp64For(selection, dt);
    }

    /** 0.25 * v: exact in every sampler dtype, unique argmax at the last column. */
    private static float[] ascendingRow(int vocab) {
        float[] row = new float[vocab];
        for (int v = 0; v < vocab; v++) row[v] = 0.25f * v;
        return row;
    }

    private static INDArray logitsArray(float[] flat, int rows, int vocab, DataType dt) {
        assertEquals((long) rows * vocab, flat.length, "fixture: logits length");
        return Nd4j.create(flat.clone(), new long[]{rows, vocab}, dt);
    }

    /** The values the native sampler actually consumes (dtype round-trip, widened to float). */
    private static float[] consumed(float[] flat, int rows, int vocab, DataType dt) {
        if (dt == DataType.FLOAT) return flat.clone();
        INDArray narrow = logitsArray(flat, rows, vocab, dt);
        try {
            return narrow.castTo(DataType.FLOAT).toFloatVector();
        } finally {
            closeAll(narrow);
        }
    }

    private static long[] readTokens(INDArray tokens, int rows) {
        assertEquals(rows, tokens.length(), "token_sample must emit one token per batch row");
        long[] result = new long[rows];
        for (int r = 0; r < rows; r++) result[r] = tokens.getLong(r);
        return result;
    }

    /**
     * Native vs reference over every row; (seed,row) pairs flagged by nearCdfBoundary are skipped
     * but must still be top-k kept tokens. Reference consumes the dtype round-tripped values.
     */
    private static void assertSampleParity(String label, float[] flat, int rows, int vocab, DataType dt,
                                           double temperature, int topK, double topP, long seed, Tally tally) {
        long[] got = nativeSample(flat, rows, vocab, dt, temperature, topK, topP, seed);
        float[] seen = consumed(flat, rows, vocab, dt);
        long root = TokenSampleReference.resolveSeed(seed);
        for (int r = 0; r < rows; r++) {
            float[] logits = row(seen, r, vocab);
            assertTrue(got[r] >= 0 && got[r] < vocab, label + " row=" + r + ": token out of range " + got[r]);
            if (TokenSampleReference.nearCdfBoundary(logits, temperature, topK, topP, root, (long) r, EPS)) {
                assertInsideCdfWindow(label + " row=" + r, got[r], logits, temperature, topK, topP, root, r);
                tally.windowed++;
                continue;
            }
            int expected = TokenSampleReference.sample(logits, temperature, topK, topP, root, (long) r);
            assertEquals(expected, got[r], label + " row=" + r);
            tally.compared++;
        }
    }

    /**
     * A filter stage's native output against the reference (which masks to -inf): masked columns
     * must hold {@code -infOrMax<T>} for {@code dt}, kept columns must be bit-identical, and the
     * reference must keep exactly {@code expectedKept} columns.
     */
    private static void assertMaskedStage(String label, float[] reference, float[] got, DataType dt, int expectedKept) {
        int kept = 0;
        for (float x : reference) if (x != Float.NEGATIVE_INFINITY) kept++;
        assertEquals(expectedKept, kept, label + ": fixture kept-set size");
        assertArrayEquals(TokenSampleReference.withNativeMask(reference, dt), got, 0f,
                label + ": masked columns must hold -infOrMax<" + dt + "> = " + TokenSampleReference.maskSentinel(dt)
                        + " and kept columns must be unchanged");
    }

    /**
     * A CDF-boundary-flagged draw must still land on a token whose CDF interval meets the
     * {@code target ± EPS} window; that is the only freedom a sub-EPS summation difference gives.
     */
    private static void assertInsideCdfWindow(String label, long got, float[] logits, double temperature,
                                              int topK, double topP, long root, int row) {
        Set<Integer> window = TokenSampleReference.admissibleTokens(logits, temperature, topK, topP, root,
                (long) row, EPS);
        assertTrue(window.contains((int) got), label + ": boundary-flagged token " + got
                + " is outside the CDF window " + window);
    }

    // =====================================================================================
    // Decode harness
    // =====================================================================================

    /** Sampler configuration of one decode session. */
    private static final class DecodeCase {
        int maxNewTokens = 8;
        double temperature = 1.0;
        int topK = 0;
        double topP = 0.0;
        double repetitionPenalty = 1.0;
        double frequencyPenalty = 0.0;
        double presencePenalty = 0.0;
        double minP = 0.0;
        /** 1.0 = off (the AutoregressiveDecode default); the session stage runs for 0 &lt; typicalP &lt; 1. */
        double typicalP = 1.0;
        double xtcProbability = 0.0;
        double xtcThreshold = 0.1;
        int minNewTokens = 0;
        long seed = 1L;
        Set<Integer> stopIds = Collections.emptySet();

        DecodeCase copy() {
            DecodeCase c = new DecodeCase();
            c.maxNewTokens = maxNewTokens;
            c.temperature = temperature;
            c.topK = topK;
            c.topP = topP;
            c.repetitionPenalty = repetitionPenalty;
            c.frequencyPenalty = frequencyPenalty;
            c.presencePenalty = presencePenalty;
            c.minP = minP;
            c.typicalP = typicalP;
            c.xtcProbability = xtcProbability;
            c.xtcThreshold = xtcThreshold;
            c.minNewTokens = minNewTokens;
            c.seed = seed;
            c.stopIds = new HashSet<>(stopIds);
            return c;
        }

        DecodeCase withSeed(long newSeed) {
            DecodeCase c = copy();
            c.seed = newSeed;
            return c;
        }
    }

    /**
     * Runs one native decode session on {@code plan}. The plan's logits do not depend on the fed
     * token, so every step samples the same row through the decode loop's real policy path
     * (stop suppression, penalties over the prompt/generated history, min-p, typical-p, XTC,
     * sampler).
     */
    private static long[] runDecode(SamplerPlan plan, DecodeCase c) {
        assertTrue(c.temperature > 0.0 && (c.topK > 1 || c.topP > 0.0),
                "fixture: the decode case must resolve to the SAMPLE strategy");
        assertTrue(BASE_TARGET_POSITION + c.maxNewTokens < CACHE, "fixture: decode would overrun the mask");
        plan.resetInputs();
        try (INDArray embeddings = Nd4j.zeros(DataType.FLOAT, 1, 1, 1);
             INDArray table = Nd4j.ones(DataType.FLOAT, 2, 1);
             INDArray positions = Nd4j.valueArrayOf(new long[]{1, 1}, BASE_TARGET_POSITION, DataType.INT64)) {
            AutoregressiveDecode op = new AutoregressiveDecode(
                    embeddings, table, plan.input("ids"), plan.input("mask"), positions,
                    null, plan.executor.getNativePlanHandle(), plan.executor.getCachedOpContext(),
                    plan.executor.getCurrentPlan().getExternalInputKeys().length, plan.outputs.size(),
                    -1, -1, plan.ext("mask"), -1, plan.ext("ids"), plan.out("logits"),
                    -1, plan.ext("position"), plan.ext("cache_position"),
                    new int[0], new int[0], new int[0], new int[0], new int[0], new int[0],
                    c.maxNewTokens, -1, 0, BASE_TARGET_POSITION,
                    c.temperature, c.topK, c.topP, c.repetitionPenalty, c.stopIds);
            op.withSamplingPolicy(c.minP, c.frequencyPenalty, c.presencePenalty, c.minNewTokens, 0, c.seed)
                    .withTypicalPAndXtc(c.typicalP, c.xtcProbability, c.xtcThreshold);
            INDArray[] result = Nd4j.getExecutioner().exec(op);
            try {
                int count = (int) result[1].getLong(0);
                assertTrue(count >= 1 && count <= c.maxNewTokens, "decode emitted " + count + " tokens");
                long[] tokens = new long[count];
                for (int s = 0; s < count; s++) tokens[s] = result[0].getLong(s);
                return tokens;
            } finally {
                closeAll(result);
            }
        }
    }

    /**
     * The reference token stream of a decode session, composed ONLY from TokenSampleReference
     * primitives in the contract's stage order. Step s uses root resolveStepSeed(resolved, s) and RNG
     * row 0; penalty history is the prompt at step 0 and the generated tokens [0, s) afterwards.
     * {@code fragileOut[0]} (when supplied) reports whether any step sat on a CDF boundary, the
     * min-p cut, a typical-p class-mass boundary or the XTC threshold.
     */
    private static long[] referenceStream(float[] logits, DecodeCase c, boolean[] fragileOut) {
        int vocab = logits.length;
        long resolved = TokenSampleReference.resolveSeed(c.seed);
        long[] tokens = new long[c.maxNewTokens];
        int length = c.maxNewTokens;
        boolean fragile = false;
        for (int s = 0; s < c.maxNewTokens; s++) {
            long root = TokenSampleReference.resolveStepSeed(resolved, s);
            float[] work = logits.clone();
            if (c.minNewTokens > 0 && s < c.minNewTokens) {
                for (int stop : c.stopIds) if (stop >= 0 && stop < vocab) work[stop] = Float.NEGATIVE_INFINITY;
            }
            if (c.repetitionPenalty != 1.0 || c.frequencyPenalty != 0.0 || c.presencePenalty != 0.0) {
                int[] counts = new int[vocab];
                if (s == 0) counts[PROMPT_TOKEN]++;
                else for (int j = 0; j < s; j++) counts[(int) tokens[j]]++;
                TokenSampleReference.applyPenalties(work, counts, c.repetitionPenalty, c.frequencyPenalty,
                        c.presencePenalty);
            }
            if (c.minP > 0.0) {
                fragile |= minPNearCut(work, c.minP, 1e-4f);
                TokenSampleReference.applyMinP(work, c.minP);
            }
            if (c.typicalP > 0.0 && c.typicalP < 1.0) {
                fragile |= TokenSampleReference.typicalPNearCut(work, c.typicalP, 1e-4, 1e-4);
                TokenSampleReference.applyTypicalP(work, c.typicalP);
            }
            if (c.xtcProbability > 0.0) {
                fragile |= xtcNearThreshold(work, c.xtcThreshold, 1e-5);
                TokenSampleReference.applyXtc(work, c.xtcProbability, c.xtcThreshold, root, 0L);
            }
            fragile |= TokenSampleReference.nearCdfBoundary(work, c.temperature, c.topK, c.topP, root, 0L, EPS);
            tokens[s] = TokenSampleReference.sample(work, c.temperature, c.topK, c.topP, root, 0L);
            boolean terminationAllowed = c.minNewTokens <= 0 || s + 1 >= c.minNewTokens;
            if (c.stopIds.contains((int) tokens[s]) && terminationAllowed) {
                length = s + 1;
                break;
            }
        }
        if (fragileOut != null) fragileOut[0] = fragile;
        return Arrays.copyOf(tokens, length);
    }

    /** First seed &gt;= {@code from} whose reference stream has no fragile step. */
    private static long findStableSeed(float[] logits, DecodeCase template, long from) {
        boolean[] fragile = new boolean[1];
        for (long seed = from; seed < from + 500; seed++) {
            referenceStream(logits, template.withSeed(seed), fragile);
            if (!fragile[0]) return seed;
        }
        throw new AssertionError("fixture: no seed in [" + from + ", " + (from + 500)
                + ") yields a stream free of CDF-boundary steps");
    }

    /**
     * First stable seed whose reference stream for {@code withStage} differs from the one for
     * {@code withoutStage}: a native session that skips the stage cannot reproduce that stream.
     */
    private static long findDiscriminatingSeed(float[] logits, DecodeCase withStage, DecodeCase withoutStage) {
        boolean[] fragile = new boolean[1];
        for (long seed = 1; seed < 2000; seed++) {
            long[] with = referenceStream(logits, withStage.withSeed(seed), fragile);
            if (fragile[0]) continue;
            if (!Arrays.equals(with, referenceStream(logits, withoutStage.withSeed(seed), null))) return seed;
        }
        throw new AssertionError("fixture: no stable seed in [1, 2000) whose stream depends on the stage under test");
    }

    /**
     * W=1 scalar target whose logits row is a constant vector in {@code logitsType}. The logits are
     * COMPUTED ({@code ids * 0 + constant}) so the in-place sampler stages of the decode policy never
     * write into the graph constant.
     */
    private static final class SamplerPlan implements AutoCloseable {
        private final SameDiff graph = SameDiff.create();
        private final Map<String, INDArray> inputs = new LinkedHashMap<>();
        private final Map<String, INDArray> initial = new LinkedHashMap<>();
        private final List<String> outputs = new ArrayList<>();
        private final DynamicShapePlanExecutor executor;

        private SamplerPlan(float[] logitsRow, DataType logitsType) {
            int vocab = logitsRow.length;
            // ids needs an output consumer: a placeholder without a downstream op is dropped from
            // the compiled plan's external-input list.
            SDVariable ids = placeholder("ids", Nd4j.valueArrayOf(new long[]{1, 1}, PROMPT_TOKEN, DataType.INT64));
            output(ids.add("ids_echo", 1));
            INDArray mask = Nd4j.valueArrayOf(new long[]{1, 1, 1, CACHE}, -Float.MAX_VALUE, DataType.FLOAT);
            for (int k = 0; k < BASE_TARGET_POSITION; k++) mask.putScalar(new long[]{0, 0, 0, k}, 0);
            output(placeholder("mask", mask).add("mask_echo", 1));
            output(placeholder("position", Nd4j.valueArrayOf(new long[]{1}, BASE_TARGET_POSITION, DataType.INT64))
                    .add("position_echo", 1));
            output(placeholder("cache_position", Nd4j.valueArrayOf(new long[]{1}, BASE_TARGET_POSITION, DataType.INT64))
                    .add("cache_echo", 1));
            output(placeholder("actual_length", Nd4j.ones(DataType.INT64, 1)).add("len_echo", 1));
            SDVariable zero = ids.castTo(logitsType).mul(0).reshape(1, 1, 1);
            SDVariable raw = zero.add(graph.constant(Nd4j.create(logitsRow.clone(), new long[]{1, 1, vocab}, logitsType)));
            output(graph.reshape("logits", raw, 1, 1, vocab));
            graph.setDspAutoCompileEnabled(true);
            graph.setDspNativeAutoCompileEnabled(true);
            for (int i = 0; i < 8; i++) graph.output(inputs, outputs.toArray(new String[0]));
            executor = graph.getOrCreateSession().getDynamicShapePlanExecutor();
            assertNotNull(executor);
            assertNotNull(executor.getNativePlanHandle());
            assertFalse(executor.getNativePlanHandle().isNull());
        }

        private SDVariable placeholder(String name, INDArray value) {
            inputs.put(name, value);
            initial.put(name, value.dup());
            return graph.placeHolder(name, value.dataType(), value.shape());
        }

        /** The decode loop mutates ids/mask/positions in place; restore them before every session. */
        private void resetInputs() {
            for (Map.Entry<String, INDArray> e : initial.entrySet()) inputs.get(e.getKey()).assign(e.getValue());
        }

        private void output(SDVariable value) { outputs.add(value.name()); }
        private INDArray input(String name) { return inputs.get(name); }
        private int ext(String name) {
            int index = executor.findExternalInputIndex(name);
            assertTrue(index >= 0, "missing input " + name);
            return index;
        }
        private int out(String name) {
            int index = executor.findOutputIndex(name);
            assertTrue(index >= 0, "missing output " + name);
            return index;
        }
        @Override public void close() { graph.close(); }
    }

    // =====================================================================================
    // Fixtures and guards (no sampling semantics here; those live in TokenSampleReference)
    // =====================================================================================

    /**
     * Bookkeeping for boundary-guarded parity loops: {@code compared} are exact matches,
     * {@code windowed} are flagged draws checked against the {@code target ± EPS} window, and
     * {@code skipped} are flagged cases with no per-token check at all.
     */
    private static final class Tally {
        private final String label;
        int compared;
        int windowed;
        int skipped;

        Tally(String label) { this.label = label; }

        void verify() {
            int total = compared + windowed + skipped;
            assertTrue(compared > 0, label + ": every comparison was CDF-boundary-fragile");
            assertTrue(skipped <= Math.ceil(total * MAX_SKIPPED_FRACTION),
                    label + ": " + skipped + "/" + total + " comparisons skipped unchecked");
            assertTrue(compared >= total * MIN_EXACT_FRACTION,
                    label + ": only " + compared + "/" + total + " comparisons were exact (" + windowed
                            + " CDF-window checked); the fixture does not yield exact-parity evidence");
        }
    }

    /** Rows on a 1/8 grid: {@code lo + k/8} for k in [0, steps]. */
    private static float[] quantizedRows(long fixtureSeed, int rows, int vocab, float lo, int steps) {
        Random rnd = new Random(fixtureSeed);
        float[] flat = new float[rows * vocab];
        for (int i = 0; i < flat.length; i++) flat[i] = lo + rnd.nextInt(steps + 1) / 8f;
        return flat;
    }

    /** Peaked rows on a 1/8 grid: a tail in [-8, -2] with ~24 peaks in [1, 4], peaks on both ends. */
    private static float[] peakedRows(long fixtureSeed, int rows, int vocab) {
        Random rnd = new Random(fixtureSeed);
        float[] flat = new float[rows * vocab];
        for (int r = 0; r < rows; r++) {
            int base = r * vocab;
            for (int v = 0; v < vocab; v++) flat[base + v] = -8f + rnd.nextInt(49) / 8f;
            for (int p = 0; p < Math.min(vocab, 24); p++) flat[base + rnd.nextInt(vocab)] = 1f + rnd.nextInt(25) / 8f;
            flat[base] = 2f;
            flat[base + vocab - 1] = 2.5f;
        }
        return flat;
    }

    /** XTC rows: a six-token head at row-dependent positions over a -20 tail. */
    private static float[] xtcRows(int rows, int vocab) {
        float[] head = {2f, 1.5f, 1f, 0.5f, 0f, -3f};
        int[] positions = {10, 200, 401, 650, 777, 1000};
        float[] flat = new float[rows * vocab];
        Arrays.fill(flat, -20f);
        for (int r = 0; r < rows; r++) {
            for (int h = 0; h < head.length; h++) {
                int idx = positions[(h + r) % positions.length] % vocab;
                flat[r * vocab + idx] = head[h];
            }
        }
        return flat;
    }

    /**
     * Typical-p fixture on a 1/2 grid (exact in HALF and BFLOAT16) over a -6 tail: 4.0 at {11, 900},
     * 2.5 at 37 + 113j (j &lt; 8), 1.5 at 5 + 83j (j &lt; 12), 0.0 at 20 + 31j (j &lt; 30). At vocab 1009:
     * H = 3.129; class deviations 2.5 -&gt; 0.051, 1.5 -&gt; 1.051, 4.0 -&gt; 1.449 with cumulative mass
     * 0.333 / 0.517 / 0.889, so typical-p 0.45 keeps exactly the 2.5 and 1.5 classes; softmax
     * probabilities 0.187 / 0.042 / 0.015 / 0.0034, so XTC at 0.03 has ten qualifiers whose survivor
     * is index 37; min-p 0.1 keeps the 4.0 and 2.5 classes.
     */
    private static float[] typicalRow(int vocab) {
        assertTrue(vocab >= 1009, "fixture: typicalRow needs vocab >= 1009");
        float[] logits = new float[vocab];
        Arrays.fill(logits, -6f);
        boolean[] used = new boolean[vocab];
        placeClass(logits, used, 4.0f, new int[]{11, 900});
        int[] mid = new int[8];
        for (int j = 0; j < mid.length; j++) mid[j] = 37 + 113 * j;
        placeClass(logits, used, 2.5f, mid);
        int[] low = new int[12];
        for (int j = 0; j < low.length; j++) low[j] = 5 + 83 * j;
        placeClass(logits, used, 1.5f, low);
        int[] zero = new int[30];
        for (int j = 0; j < zero.length; j++) zero[j] = 20 + 31 * j;
        placeClass(logits, used, 0.0f, zero);
        return logits;
    }

    private static void placeClass(float[] logits, boolean[] used, float value, int[] positions) {
        for (int p : positions) {
            assertFalse(used[p], "fixture: position " + p + " assigned twice");
            used[p] = true;
            logits[p] = value;
        }
    }

    /** XTC tie rows: dominant qualifier at {@link #XTC_DOMINANT}; exactly tied least-probable qualifiers. */
    private static final int XTC_DOMINANT = 7;
    /**
     * Row 0: block-256 thread slots 90, 4, 3, 232, so a slot-ordered tree keeps 515; row 1: slots
     * 88, 89, 240, so it keeps 600. The contract keeps the lowest index: 90 and 345.
     */
    private static final int[][] XTC_TIES = {{90, 260, 515, 1000}, {600, 345, 1008}};
    private static final int[] XTC_TIE_SURVIVORS = {90, 345};

    private static float[] xtcTieRows(int vocab) {
        float[] flat = new float[XTC_TIES.length * vocab];
        Arrays.fill(flat, -20f);
        for (int r = 0; r < XTC_TIES.length; r++) {
            flat[r * vocab + XTC_DOMINANT] = 1f;
            for (int tie : XTC_TIES[r]) flat[r * vocab + tie] = 0f;
        }
        return flat;
    }

    /** History for the penalty-capacity test: distinct ids per row, then the first MANY_REPEATS again. */
    private static final int MANY_DISTINCT = 6000;
    private static final int MANY_REPEATS = 1000;

    private static long[][] manyDistinctHistory(int vocab) {
        long[][] ids = new long[2][MANY_DISTINCT + MANY_REPEATS];
        long[] first = {1, 3};
        long[] stride = {25, 21};
        for (int r = 0; r < 2; r++) {
            for (int j = 0; j < MANY_DISTINCT; j++) ids[r][j] = first[r] + stride[r] * j;
            for (int j = 0; j < MANY_REPEATS; j++) ids[r][MANY_DISTINCT + j] = ids[r][j];
            assertTrue(ids[r][MANY_DISTINCT - 1] < vocab, "fixture: history id out of range");
        }
        return ids;
    }

    private static float[] row(float[] flat, int r, int vocab) {
        return Arrays.copyOfRange(flat, r * vocab, (r + 1) * vocab);
    }

    private static int[] counts(long[] ids, int vocab) {
        int[] counts = new int[vocab];
        for (long id : ids) counts[(int) id]++;
        return counts;
    }

    private static int greedyIndex(float[] logits) {
        return TokenSampleReference.greedy(logits);
    }

    /** Tokens surviving temperature + top-k (ties kept): a superset of every token the scan can pick. */
    private static boolean[] keptByTopK(float[] logits, double temperature, int topK) {
        int vocab = logits.length;
        float invTemp = TokenSampleReference.inverseTemperature(temperature);
        float[] scaled = new float[vocab];
        // tv = saturate(logit * invTemp) on every column, as the native lowering; the mask is
        // decided on the RAW logit (a saturated -inf is -Float.MAX_VALUE but stays masked).
        for (int v = 0; v < vocab; v++) scaled[v] = TokenSampleReference.temperatureScale(logits[v], invTemp);
        float threshold = Float.NEGATIVE_INFINITY;
        if (topK > 0 && topK < vocab) {
            float[] sorted = scaled.clone();
            Arrays.sort(sorted);
            threshold = sorted[vocab - topK];
        }
        boolean[] kept = new boolean[vocab];
        for (int v = 0; v < vocab; v++) kept[v] = logits[v] > Float.NEGATIVE_INFINITY && scaled[v] >= threshold;
        return kept;
    }

    /** Fixture guard: whether any finite logit sits within {@code margin} of the min-p cut. */
    private static boolean minPNearCut(float[] logits, double minP, float margin) {
        float logMinP = TokenSampleReference.minPLogThreshold(minP);
        float rowMax = Float.NEGATIVE_INFINITY;
        for (float x : logits) if (x > rowMax) rowMax = x;
        if (!Float.isFinite(rowMax)) return false;
        for (float x : logits) {
            if (Float.isFinite(x) && Math.abs((x - rowMax) - logMinP) < margin) return true;
        }
        return false;
    }

    /** Fixture guard: whether any softmax probability sits within {@code margin} of the XTC threshold. */
    private static boolean xtcNearThreshold(float[] logits, double threshold, double margin) {
        double rowMax = Double.NEGATIVE_INFINITY;
        for (float x : logits) if (x > rowMax) rowMax = x;
        if (Double.isInfinite(rowMax)) return false;
        double sum = 0.0;
        for (float x : logits) sum += Math.exp(x - rowMax);
        for (float x : logits) {
            if (Math.abs(Math.exp(x - rowMax) / sum - threshold) < margin) return true;
        }
        return false;
    }

    @Test
    @DisplayName("Qwen3.5 vocab=248320 top-k + top-p sampling and probabilities match reference (including rank-3 slice)")
    void qwen248320TopKTopPAndProbabilitiesMatchReference() {
        int vocab = 248320;
        float[] row0 = peakedRows(777L, 1, vocab);
        for (int i = 0; i < vocab; i++) row0[i] = row0[i] * 2.5f;
        long seed = 1L;
        long resolved = TokenSampleReference.resolveSeed(seed);
        int expected = TokenSampleReference.sample(row0, 0.7, 40, 0.9, resolved, 0L);

        long[] sampled = nativeSample(row0, 1, vocab, DataType.FLOAT, 0.7, 40, 0.9, seed);
        assertEquals(expected, sampled[0], "vocab=248320 temp=0.7 topK=40 topP=0.9 must match reference (not return V)");

        // Exercise rank-3 [1, seq, vocab] sliced to rank-1 view at non-zero offset (SdxGenerationSession path).
        int seq = 3;
        float[] seqBuf = new float[seq * vocab];
        Arrays.fill(seqBuf, -12.0f);
        System.arraycopy(row0, 0, seqBuf, (seq - 1) * vocab, vocab);
        try (INDArray full3d = Nd4j.create(seqBuf, new long[]{1, seq, vocab}, DataType.FLOAT);
             INDArray slice1d = full3d.get(
                     org.nd4j.linalg.indexing.NDArrayIndex.point(0),
                     org.nd4j.linalg.indexing.NDArrayIndex.point(seq - 1),
                     org.nd4j.linalg.indexing.NDArrayIndex.all())) {
            INDArray[] sliceOut = Nd4j.getExecutioner().exec(new TokenSample(slice1d, 0.7, 40, 0.9, seed));
            try {
                assertEquals(expected, readTokens(sliceOut[0], 1)[0],
                        "rank-3 last-position slice view of vocab=248320 must match reference");
            } finally {
                closeAll(sliceOut);
            }
        }

        // TokenSampleProbabilities on vocab=248320 must preserve all surviving tail chunks and sum to 1.0.
        try (INDArray in248 = logitsArray(row0, 1, vocab, DataType.FLOAT)) {
            INDArray[] pOut = Nd4j.getExecutioner().exec(new TokenSampleProbabilities(in248, 0.7, 40, 0.9));
            try {
                float[] probs = pOut[0].toFloatVector();
                double sum = 0.0;
                int nz = 0;
                for (float p : probs) {
                    assertTrue(Float.isFinite(p) && p >= 0.0f, "probabilities must be finite and non-negative");
                    if (p > 0.0f) nz++;
                    sum += p;
                }
                assertTrue(nz > 0, "at least one token must have positive probability");
                assertEquals(1.0, sum, 1e-4, "vocab=248320 filtered probabilities must sum to 1.0");
                assertTrue(probs[expected] > 0.0f, "sampled token must have positive probability");
            } finally {
                closeAll(pOut);
            }
        }
    }

    @Test
    @DisplayName("SamplingPenalties with stop suppression, min-p, and 1M padded history matches reference")
    void penaltiesWithStopSuppressionMinPAndLargePaddedHistoryMatchesReference() {
        int vocab = 1009;
        float[] logits = peakedRows(101L, 1, vocab);
        logits[PROMPT_TOKEN] = 3.5f;
        logits[500] = 4.5f;

        float[] ref = logits.clone();
        ref[500] = Float.NEGATIVE_INFINITY;
        int[] counts = new int[vocab];
        counts[PROMPT_TOKEN] = 1;
        TokenSampleReference.applyPenalties(ref, counts, 2.0, 0.125, 0.25);
        TokenSampleReference.applyMinP(ref, 0.02);

        long[][] bigIds = new long[1][1 << 20];
        Arrays.fill(bigIds[0], -1L);
        bigIds[0][0] = PROMPT_TOKEN;

        try (INDArray lIn = logitsArray(logits, 1, vocab, DataType.FLOAT);
             INDArray idsBig = Nd4j.create(bigIds)) {
            SamplingPenalties op = new SamplingPenalties(lIn, idsBig, 2.0, 0.125, 0.25, 0.02);
            op.addIArgument(2L, 0L, 1L, 500L);
            INDArray[] out = Nd4j.getExecutioner().exec(op);
            try {
                float[] actual = out[0].toFloatVector();
                assertEquals(Float.NEGATIVE_INFINITY, actual[500], "stop id 500 must be suppressed when generatedOffset < minNewTokens");
                for (int i = 0; i < vocab; i++) {
                    assertEquals(ref[i], actual[i], 1e-5f,
                            "SamplingPenalties mismatch at col=" + i + " with 1M padded history + stop suppression + min-p");
                }
            } finally {
                closeAll(out);
            }
        }
    }

    private static void closeAll(INDArray... arrays) {
        if (arrays == null) return;
        for (INDArray a : arrays) {
            if (a != null && a.closeable()) a.close();
        }
    }

    private static void deleteRecursively(Path root) throws IOException {
        if (root == null || !Files.exists(root)) return;
        try (Stream<Path> walk = Files.walk(root)) {
            List<Path> paths = new ArrayList<>();
            walk.sorted(Comparator.reverseOrder()).forEach(paths::add);
            for (Path p : paths) Files.deleteIfExists(p);
        }
    }
}
