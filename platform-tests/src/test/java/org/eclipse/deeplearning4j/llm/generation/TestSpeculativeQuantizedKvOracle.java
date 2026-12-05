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

import lombok.extern.slf4j.Slf4j;
import org.eclipse.deeplearning4j.llm.data.LLMModelDownloader;
import org.eclipse.deeplearning4j.llm.generation.GenerationPipeline.GenerationSession;
import org.eclipse.deeplearning4j.llm.generation.kvcache.KvCacheStrategy;
import org.eclipse.deeplearning4j.llm.generation.sampling.SamplingConfig;
import org.eclipse.deeplearning4j.llm.tokenizer.HuggingFaceTokenizer;
import org.eclipse.deeplearning4j.llm.tokenizer.Tokenizer;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.optimize.GraphOptimizer;
import org.nd4j.common.config.ND4JSystemProperties;
import org.nd4j.ggml.GGMLModelImport;
import org.nd4j.linalg.factory.Nd4j;

import java.io.File;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Speculative decoding over a QUANTISED KV cache is lossless: a verify window of {@code K + 1} rows through the
 * quantised {@code dot_product_attention_v2} (every window row quantised in place at its own cache position, each
 * query row reading its own window row from the float window and every other row, history and window alike, from the
 * quantised cache) emits exactly the tokens that greedy decode of the same model over the same quantised cache
 * emits, one single-token step at a time.
 *
 * <p>The fixtures are those of {@code run-benchmark-mtp.sh}'s {@link TestQwen35MtpDecode}: the MTP-enabled Qwen3.5
 * 0.8B GGUF and its tokenizer, loaded from the same cached files (no model is added here). Two drafters run on it:
 * the model's bundled MTP predictor ({@link SpeculativeDrafter#MTP}; its own predictor KV cache is float and stays so,
 * only the target decoder's KV cache is quantised) and the native n-gram proposer ({@link SpeculativeDrafter#NGRAM}).
 * Both run with {@code KvCacheStrategy.QUANTIZED} in every code format of the quantised cache: INT8
 * ({@code kvQuantFormat = 1}), FP8 E4M3 ({@code kvQuantFormat = 2}), FP8 E5M2 ({@code kvQuantFormat = 3}) and the
 * packed INT4 nibbles of the compact {@code ceil(headDim / 2)}-byte row ({@code kvQuantFormat = 4}). Their window ==
 * chained-decode contract is pinned bit for bit at unit level for all four ({@code Fp8KvAttentionReaderTest}); here
 * the same contract runs end to end, through the DSP warmups, the frozen plan and the capture / replay of the
 * in-place multi-row write, whose cache position is read on the device.</p>
 *
 * <p>Every case follows the lossless-oracle protocol of {@link TestQwen35MtpDecode} and
 * {@link TestSpeculativeWindowDecode}: ONE pipeline, so ONE frozen plan on ONE set of buffer addresses, two sampling
 * policies. Two warmup generations take the plan to its captured steady state, then the speculative policy generates,
 * then {@code setSamplingConfig(greedy)} swaps the policy at runtime and the SAME plan generates the greedy tokens
 * (greedy is the one-row special case of the same plan). The tokens must be identical, the drafter must actually have
 * proposed and had drafts accepted (so verify windows wider than one row ran through the quantised cache), and a
 * session of the pipeline must report a live quantised cache in the requested format (so the comparison is not of
 * two float runs).</p>
 */
@Slf4j
public class TestSpeculativeQuantizedKvOracle {

    // The fixtures of TestQwen35MtpDecode (the test class of run-benchmark-mtp.sh): the same URLs and cache file names.
    private static final String MODEL_URL =
            "https://huggingface.co/unsloth/Qwen3.5-0.8B-MTP-GGUF/resolve/main/"
                    + "Qwen3.5-0.8B-Q4_K_M.gguf";
    private static final String MODEL_FILE = "Qwen3.5-0.8B-MTP-Q4_K_M.gguf";
    private static final String TOKENIZER_URL =
            "https://huggingface.co/Qwen/Qwen3.5-0.8B/resolve/main/tokenizer.json";
    private static final String TOKENIZER_FILE = "qwen35-0.8B-tokenizer.json";

    /** The MTP prompt of {@link TestQwen35MtpDecode}. */
    private static final String MTP_PROMPT =
            "The quick brown fox jumps over the lazy dog. Explain why this sentence is useful.";
    /** The repetitive prompt of {@link TestSpeculativeWindowDecode}: it fills the n-gram table, so drafts are accepted. */
    private static final String NGRAM_PROMPT =
            "the cat sat on the mat the cat sat on the mat the cat sat on the mat "
                    + "the cat sat on the mat the cat sat on the mat";

    /**
     * The public {@code GenerationPipelineConfig.kvQuantFormat} values (1 = INT8, 2 = FP8 E4M3, 3 = FP8 E5M2,
     * 4 = INT4); the pipeline maps them to the native {@code KVQuantFormat} 0..3 ({@code mapConfiguredKvQuantFormat}).
     */
    private static final int KV_INT8 = 1;
    private static final int KV_FP8_E4M3 = 2;
    private static final int KV_FP8_E5M2 = 3;
    private static final int KV_INT4 = 4;

    /** Draft depth K: a verify window is K + 1 = 5 rows. */
    private static final int SPEC_K = 4;
    private static final int TOKENS =
            Integer.getInteger(ND4JSystemProperties.BENCH_MAX_TOKENS, 60);

    /**
     * The bundled MTP predictor over a quantised target KV cache: its drafts are verified in windows of K + 1 rows
     * through the quantised attention, and the emitted tokens are greedy's.
     */
    @ParameterizedTest(name = "bundled MTP over a quantised KV cache, kvQuantFormat={0}")
    @ValueSource(ints = {KV_INT8, KV_FP8_E4M3, KV_FP8_E5M2, KV_INT4})
    public void testBundledMtpOverQuantisedKvIsLosslessAndEngaged(int kvQuantFormat) throws Exception {
        try (Fixture fixture = Fixture.load(true)) {
            assertSpeculativeEqualsGreedy(fixture, kvQuantFormat, SpeculativeDrafter.MTP, MTP_PROMPT);
        }
    }

    /**
     * The native n-gram proposer over a quantised KV cache (on the same MTP-enabled model, whose predictor the
     * {@link SpeculativeDrafter#NGRAM} drafter leaves unused): the same lossless contract, with a draft source that
     * needs no forward pass of its own.
     */
    @ParameterizedTest(name = "n-gram speculation over a quantised KV cache, kvQuantFormat={0}")
    @ValueSource(ints = {KV_INT8, KV_FP8_E4M3, KV_FP8_E5M2, KV_INT4})
    public void testNgramOverQuantisedKvIsLosslessAndEngaged(int kvQuantFormat) throws Exception {
        try (Fixture fixture = Fixture.load(false)) {
            assertSpeculativeEqualsGreedy(fixture, kvQuantFormat, SpeculativeDrafter.NGRAM, NGRAM_PROMPT);
        }
    }

    private static void assertSpeculativeEqualsGreedy(Fixture fixture, int kvQuantFormat, SpeculativeDrafter drafter,
                                                      String prompt) throws Exception {
        String label = drafter + "/kvQuantFormat=" + kvQuantFormat;
        SamplingConfig speculativeSampling = SamplingConfig.speculative().toBuilder()
                .minNewTokens(TOKENS)
                .build();
        SamplingConfig greedySampling = SamplingConfig.greedy().toBuilder()
                .minNewTokens(TOKENS)
                .build();
        GenerationPipelineConfig config = GenerationPipelineConfig.builder()
                .decoder(fixture.model)
                .tokenizer(fixture.tokenizer)
                .samplingConfig(speculativeSampling)
                .maxNewTokens(TOKENS)
                .maxSpeculativeTokens(SPEC_K)
                .speculativeDrafter(drafter)
                .maxPrefillLength(64)
                .maxKvCacheLength(Math.max(192, TOKENS + 64))
                .kvCacheStrategy(KvCacheStrategy.QUANTIZED)
                .kvQuantFormat(kvQuantFormat)
                .graphOptimizerEnabled(false)
                .dspEnabled(true)
                .build();

        try (GenerationPipeline pipeline = GenerationPipeline.create(config)) {
            // Warmups: the plan takes the DSP lifecycle (eager, frozen, captured) before the tokens are compared.
            for (int warmup = 0; warmup < 2; warmup++) {
                GenerationResult result = pipeline.generate(prompt, TOKENS);
                log.info("[SPEC-QKV-WARMUP {}] {} tokens={} proposed={} accepted={} steps={}", label, warmup + 1,
                        result.getTokenIds().length, result.getTotalSpeculativeTokens(),
                        result.getTotalAcceptedTokens(), result.getSpeculativeSteps());
            }

            GenerationResult speculative = pipeline.generate(prompt, TOKENS);
            log.info("[SPEC-QKV-METRICS {}] tokens={} proposed={} accepted={} steps={} acceptance={}", label,
                    speculative.getTokenIds().length, speculative.getTotalSpeculativeTokens(),
                    speculative.getTotalAcceptedTokens(), speculative.getSpeculativeSteps(),
                    speculative.getAverageAcceptanceRate());

            // The same pipeline, so the same frozen plan on the same buffers: only the sampling policy changes.
            pipeline.setSamplingConfig(greedySampling);
            GenerationResult greedy = pipeline.generate(prompt, TOKENS);

            int[] speculativeTokens = speculative.getTokenIds();
            int[] greedyTokens = greedy.getTokenIds();
            log.info("[SPEC-QKV-ORACLE {}] speculative={} greedy={} speculativeFirst={} greedyFirst={}", label,
                    speculativeTokens.length, greedyTokens.length,
                    Arrays.toString(Arrays.copyOf(speculativeTokens, Math.min(16, speculativeTokens.length))),
                    Arrays.toString(Arrays.copyOf(greedyTokens, Math.min(16, greedyTokens.length))));

            assertTrue(speculative.getTotalSpeculativeTokens() > 0,
                    label + ": the drafter proposed zero tokens, so no verify window ran over the quantised cache");
            assertTrue(speculative.getSpeculativeSteps() > 0,
                    label + ": zero speculative steps were reported");
            assertTrue(speculative.getTotalAcceptedTokens() > 0,
                    label + ": no draft was accepted, so a multi-row window never advanced the quantised cache");
            assertEquals(TOKENS, greedyTokens.length,
                    label + ": the greedy run did not reach the requested token count");
            assertEquals(TOKENS, speculativeTokens.length,
                    label + ": the speculative run did not reach the requested token count");
            assertArrayEquals(greedyTokens, speculativeTokens,
                    label + ": speculative decode over the quantised KV cache must be token-identical to greedy "
                            + "decode over the same quantised cache");

            // The comparison above is of two QUANTISED runs: a session of this pipeline holds the live INT8-stored
            // KV cache in the requested format, and no float copy of it.
            try (GenerationSession session = pipeline.startSession(prompt)) {
                assertTrue(session.isQuantizedV2(), label + ": the session's KV cache is not quantised");
                assertEquals(kvQuantFormat, session.getKvQuantFormat(),
                        label + ": the session's KV quantisation format");
                assertEquals(0L, session.getStaticKvTotalBytes(),
                        label + ": a quantised session keeps no float copy of the KV cache");
                assertTrue(session.getQuantizedKvTotalBytes() > 0,
                        label + ": the quantised KV cache is empty");
            }
        }
    }

    /** The model and tokenizer of one case, loaded for it and freed after it (no state is shared between cases). */
    private static final class Fixture implements AutoCloseable {
        final SameDiff model;
        final Tokenizer tokenizer;

        private Fixture(SameDiff model, Tokenizer tokenizer) {
            this.model = model;
            this.tokenizer = tokenizer;
        }

        /**
         * Loads the MTP-enabled GGUF the way {@link TestQwen35MtpDecode} does: import, GraphOptimizer once, tokenizer.
         *
         * @param requireBundledPredictor whether to assert that the imported graph carries the bundled MTP predictor
         */
        static Fixture load(boolean requireBundledPredictor) throws Exception {
            // Preload the selected backend before GGUF import, as TestQwen35MtpDecode does.
            Nd4j.getEnvironment();
            if (System.getProperty(ND4JSystemProperties.OPTIMIZER_ENABLED) == null) {
                System.setProperty(ND4JSystemProperties.OPTIMIZER_ENABLED, "true");
            }
            File modelFile = LLMModelDownloader.downloadCustom(MODEL_URL, MODEL_FILE);
            SameDiff rawModel = GGMLModelImport.importModel(modelFile.getAbsolutePath());
            if (requireBundledPredictor) {
                assertNotNull(rawModel.getVariable("mtp_logits"),
                        "MTP-enabled GGUF must import the bundled predictor logits");
                assertNotNull(rawModel.getVariable("mtp_hidden_states"),
                        "MTP-enabled GGUF must export predictor carry state");
            }
            List<String> outputs = rawModel.outputs() != null
                    ? new ArrayList<>(rawModel.outputs()) : new ArrayList<>();
            SameDiff model = GraphOptimizer.optimize(rawModel, outputs, GraphOptimizer.defaultOptimizations());
            if (model != rawModel) {
                SameDiffMemoryUtils.freeModelArrays(rawModel);
                rawModel.close();
            }
            File tokenizerFile = LLMModelDownloader.downloadCustom(TOKENIZER_URL, TOKENIZER_FILE);
            return new Fixture(model, HuggingFaceTokenizer.fromFile(tokenizerFile.getAbsolutePath()));
        }

        @Override
        public void close() {
            try {
                SameDiffMemoryUtils.freeModelArrays(model);
                model.close();
            } catch (Exception e) {
                log.warn("[SPEC-QKV-TEARDOWN] Error closing model: {}", e.getMessage());
            }
        }
    }
}
