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

import org.eclipse.deeplearning4j.llm.generation.GenerationPipeline.GenerationSession;
import org.eclipse.deeplearning4j.llm.generation.kvcache.KvCacheStrategy;
import org.eclipse.deeplearning4j.llm.generation.kvcache.KvPrefixBlockPool;
import org.eclipse.deeplearning4j.llm.generation.kvcache.PrefixLookupResult;
import org.eclipse.deeplearning4j.llm.generation.sampling.SamplingConfig;
import org.eclipse.deeplearning4j.llm.tokenizer.Encoding;
import org.eclipse.deeplearning4j.llm.tokenizer.Tokenizer;
import org.junit.jupiter.api.Assumptions;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.execution.DspPlanAssertions;
import org.nd4j.autodiff.samediff.execution.GraphExecutionMode;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.common.config.ND4JSystemProperties;
import org.nd4j.common.tests.tags.NativeTag;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.BaseNd4jTestWithBackends;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.impl.transforms.custom.DotProductAttentionV2;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;

import java.util.Arrays;
import java.util.Collections;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.concurrent.atomic.AtomicReference;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertSame;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Verifies {@link GenerationPipeline}'s native causal-mask elision and in-place KV chunked-prefill
 * optimizations against the materialized {@code _causal_mask} reference under SameDiff DSP CUDA
 * graph replay.
 */
@NativeTag
@Tag(TagNames.SAMEDIFF)
public class ChunkedPrefillCausalMaskElisionTest extends BaseNd4jTestWithBackends {

    @Override
    public char ordering() {
        return 'c';
    }

    private static SameDiff buildAttentionGraph(
            int numQHeads, int numKvHeads, int headDim, boolean extraMaskConsumer) {
        SameDiff sd = SameDiff.create();
        SDVariable q = sd.placeHolder("q", DataType.FLOAT, 1, -1, numQHeads, headDim);
        SDVariable k = sd.placeHolder("k_rope_0", DataType.FLOAT, 1, -1, numKvHeads, headDim);
        SDVariable v = sd.placeHolder("v_heads_0", DataType.FLOAT, 1, -1, numKvHeads, headDim);
        SDVariable kCache = sd.placeHolder("past_key_values.0.key", DataType.HALF, 1, -1, numKvHeads, headDim);
        SDVariable vCache = sd.placeHolder("past_key_values.0.value", DataType.HALF, 1, -1, numKvHeads, headDim);
        SDVariable cachePos = sd.placeHolder("cache_position", DataType.INT64);
        SDVariable causalMask = sd.placeHolder("_causal_mask", DataType.FLOAT, 1, 1, -1, -1);

        SDVariable scaledQ = q.mul("scaled_q", 1.0f);
        // Mirrors LFM2Architecture / GGUF converters: useCausalMask=false, attentionBias=_causal_mask.
        SDVariable attnOut = sd.nn().dotProductAttentionV2(
                "attn_out_0", scaledQ, v, k, null, null,
                kCache, vCache, cachePos, causalMask,
                0.0, 0.0, false, false);
        SDVariable out = attnOut.mul("out", 1.0f);
        if (extraMaskConsumer) {
            sd.math().add("mask_side_use", causalMask, 0.0);
        }
        sd.setOutputs(out.name());
        return sd;
    }

    @Test
    @DisplayName("Elision gate admits pure causal DotProductAttentionV2 decoders and rejects unsafe configs")
    public void elisionGateContract() {
        GenerationPipelineConfig standard = GenerationPipelineConfig.builder()
                .kvCacheStrategy(KvCacheStrategy.STATIC)
                .prefillChunkSize(2048)
                .build();
        GenerationPipelineConfig rotating = GenerationPipelineConfig.builder()
                .kvCacheStrategy(KvCacheStrategy.STATIC)
                .rotatingKvEnabled(true)
                .build();

        try (SameDiff sd = buildAttentionGraph(32, 8, 64, false)) {
            assertTrue(GenerationPipeline.canElideMaterializedCausalMask(
                    sd, "_causal_mask", standard, false, false, 1));
            assertFalse(GenerationPipeline.canElideMaterializedCausalMask(
                    sd, "_causal_mask", rotating, false, false, 1));
            assertFalse(GenerationPipeline.canElideMaterializedCausalMask(
                    sd, "_causal_mask", standard, true, false, 1));
            assertFalse(GenerationPipeline.canElideMaterializedCausalMask(
                    sd, "_causal_mask", standard, false, true, 1));
            assertFalse(GenerationPipeline.canElideMaterializedCausalMask(
                    sd, "_causal_mask", standard, false, false, 2));

            ModelIOConfig.KVCacheNames kvNames = new ModelIOConfig.KVCacheNames(
                    Collections.singletonList("past_key_values.0.key"),
                    Collections.singletonList("past_key_values.0.value"));
            assertTrue(GenerationPipeline.canSkipChunkedKvReadback(sd, kvNames, "cache_position"));
            assertFalse(GenerationPipeline.canSkipChunkedKvReadback(sd, kvNames, "other_pos"));

            int updated = GenerationPipeline.enableNativeCausalMaskOnDecoder(sd, "_causal_mask");
            assertEquals(1, updated);
            DotProductAttentionV2 op = (DotProductAttentionV2) sd.getVariable("attn_out_0")
                    .getCreator();
            assertNotNull(op);
            assertTrue(op.isUseCausalMask());
            assertTrue(op.bArgs()[0]);
        }

        try (SameDiff sdExtra = buildAttentionGraph(32, 8, 64, true)) {
            assertFalse(GenerationPipeline.canElideMaterializedCausalMask(
                    sdExtra, "_causal_mask", standard, false, false, 1));
        }

        try (INDArray emptyMask = Nd4j.empty(DataType.FLOAT);
             INDArray realMask = Nd4j.zeros(DataType.FLOAT, 1, 1, 1, 64)) {
            assertNull(GenerationPipeline.nativeDecodeAttentionMask(null));
            assertNull(GenerationPipeline.nativeDecodeAttentionMask(emptyMask));
            assertSame(realMask, GenerationPipeline.nativeDecodeAttentionMask(realMask));
        }
    }

    private static SameDiff buildMiniDecoderGraph(
            int vocabSize, int numQHeads, int numKvHeads, int headDim, boolean extraMaskConsumer) {
        int hidden = numQHeads * headDim;
        int kvHidden = numKvHeads * headDim;
        Nd4j.getRandom().setSeed(20261216L);
        INDArray embW = Nd4j.rand(DataType.FLOAT, vocabSize, hidden).subi(0.5f).muli(0.2f);
        INDArray qW = Nd4j.rand(DataType.FLOAT, hidden, hidden).subi(0.5f).muli(0.15f);
        INDArray kW = Nd4j.rand(DataType.FLOAT, hidden, kvHidden).subi(0.5f).muli(0.15f);
        INDArray vW = Nd4j.rand(DataType.FLOAT, hidden, kvHidden).subi(0.5f).muli(0.15f);
        INDArray lmW = Nd4j.rand(DataType.FLOAT, hidden, vocabSize).subi(0.5f).muli(0.2f);

        SameDiff sd = SameDiff.create();
        SDVariable inputIds = sd.placeHolder("input_ids", DataType.INT64, 1, -1);
        SDVariable kCache = sd.placeHolder("past_key_values.0.key", DataType.HALF, 1, -1, numKvHeads, headDim);
        SDVariable vCache = sd.placeHolder("past_key_values.0.value", DataType.HALF, 1, -1, numKvHeads, headDim);
        SDVariable cachePos = sd.placeHolder("cache_position", DataType.INT64);
        SDVariable causalMask = sd.placeHolder("_causal_mask", DataType.FLOAT, 1, 1, -1, -1);

        SDVariable embTable = sd.constant("embed_tokens.weight", embW);
        SDVariable x = sd.gather("embed", embTable, inputIds, 0); // [1, S, hidden]
        SDVariable qFlat = sd.linalg().mmul("q_proj", x, sd.constant("q_w", qW));
        SDVariable kFlat = sd.linalg().mmul("k_proj", x, sd.constant("k_w", kW));
        SDVariable vFlat = sd.linalg().mmul("v_proj", x, sd.constant("v_w", vW));

        SDVariable q = sd.reshape("q_4d", qFlat, 1, -1, numQHeads, headDim);
        SDVariable k = sd.reshape("k_rope_0", kFlat, 1, -1, numKvHeads, headDim);
        SDVariable v = sd.reshape("v_heads_0", vFlat, 1, -1, numKvHeads, headDim);

        SDVariable attnOut = sd.nn().dotProductAttentionV2(
                "attn_out_0", q, v, k, null, null,
                kCache, vCache, cachePos, causalMask,
                0.0, 0.0, false, false);
        SDVariable flatOut = sd.reshape("attn_flat", attnOut, 1, -1, hidden);
        SDVariable logits = sd.linalg().mmul("lm_logits", flatOut, sd.constant("lm_w", lmW));
        if (extraMaskConsumer) {
            // Forces materialized _causal_mask path without altering logits (zero weight on mask sum)
            SDVariable zeroTouch = sd.math().mul("mask_zero", causalMask, 0.0f);
            SDVariable scalarZero = sd.math().sum("mask_zero_sum", zeroTouch);
            logits = logits.add("lm_logits_ref", scalarZero);
        }
        sd.setOutputs(logits.name());
        return sd;
    }

    private static Tokenizer decodingStubTokenizer(int[] promptIds) {
        return decodingStubTokenizer(new AtomicReference<>(promptIds), 32);
    }

    private static Tokenizer decodingStubTokenizer(AtomicReference<int[]> promptRef, int vocabSize) {
        return new Tokenizer() {
            @Override public Set<Integer> getSpecialTokenIds() { return Collections.emptySet(); }
            @Override public Map<String, Integer> getAddedTokens() { return Collections.emptyMap(); }
            @Override public Encoding encode(String text, boolean addSpecialTokens) {
                return Encoding.builder().ids(promptRef.get()).build();
            }
            @Override public Encoding encodePrompt(String prompt) {
                return Encoding.builder().ids(promptRef.get()).build();
            }
            @Override public Encoding encodePrompt(String prompt, String chatTemplateOverride) {
                return Encoding.builder().ids(promptRef.get()).build();
            }
            @Override public List<Encoding> encodeBatch(List<String> texts, boolean addSpecialTokens) {
                return Collections.singletonList(encode(texts.get(0), addSpecialTokens));
            }
            @Override public String decode(int[] ids, boolean skipSpecialTokens) {
                return Arrays.toString(ids);
            }
            @Override public List<String> decodeBatch(List<int[]> idsBatch, boolean skipSpecialTokens) {
                return Collections.singletonList(decode(idsBatch.get(0), skipSpecialTokens));
            }
            @Override public int getVocabSize() { return vocabSize; }
            @Override public Integer getTokenId(String token) { return null; }
            @Override public String getToken(int id) { return "t" + id; }
            @Override public String getChatTemplate() { return null; }
            @Override public String getBosToken() { return ""; }
            @Override public String getEosToken() { return ""; }
            @Override public Map<String, Integer> getVocab() { return Collections.emptyMap(); }
            @Override public int getPadTokenId() { return -1; }
            @Override public int getBosTokenId() { return -1; }
            @Override public int getEosTokenId() { return 0; }
            @Override public int getUnkTokenId() { return -1; }
            @Override public boolean isValid() { return true; }
            @Override public void close() {}
        };
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("End-to-end GenerationPipeline chunked prefill + native AutoregressiveDecode succeeds with elided _causal_mask and matches materialized reference")
    public void nativeAutoregressiveDecodeWithElidedCausalMaskMatchesMaterialized(Nd4jBackend backend) {
        Assumptions.assumeTrue(Nd4j.getBackend().getClass().getSimpleName().contains("JCublas"),
                "CUDA native AutoregressiveDecode parity test");

        int vocabSize = 32;
        int numQHeads = 4;
        int numKvHeads = 2;
        int headDim = 16;
        int[] promptIds = new int[]{3, 7, 11, 2, 19, 5, 13, 29, 4, 8, 15, 21, 6, 10, 17, 25, 9, 14, 22, 30};
        int maxNewTokens = 6;

        GenerationPipelineConfig.GenerationPipelineConfigBuilder cfgBuilder = GenerationPipelineConfig.builder()
                .kvCacheStrategy(KvCacheStrategy.STATIC)
                .maxKvCacheLength(64)
                .prefillChunkSize(8)
                .dspEnabled(true)
                .samplingConfig(SamplingConfig.greedy().toBuilder()
                        .eosTokenId(0)
                        .maxNewTokens(maxNewTokens)
                        .build());

        int[] elidedTokens;
        int[] materializedTokens;

        try (SameDiff sdElided = buildMiniDecoderGraph(vocabSize, numQHeads, numKvHeads, headDim, false)) {
            ModelIOConfig io = ModelIOConfig.discover(sdElided);
            GenerationPipelineConfig cfg = cfgBuilder.build();
            try (GenerationPipeline pipeline = GenerationPipeline.forTesting(
                    sdElided, decodingStubTokenizer(promptIds), io, cfg)) {
                GenerationResult res = pipeline.generate("test", maxNewTokens, cfg.getSamplingConfig());
                elidedTokens = res.getTokenIds();
            }
        }

        try (SameDiff sdMat = buildMiniDecoderGraph(vocabSize, numQHeads, numKvHeads, headDim, true)) {
            ModelIOConfig io = ModelIOConfig.discover(sdMat);
            GenerationPipelineConfig cfg = cfgBuilder.build();
            try (GenerationPipeline pipeline = GenerationPipeline.forTesting(
                    sdMat, decodingStubTokenizer(promptIds), io, cfg)) {
                GenerationResult res = pipeline.generate("test", maxNewTokens, cfg.getSamplingConfig());
                materializedTokens = res.getTokenIds();
            }
        }

        assertNotNull(elidedTokens);
        assertEquals(maxNewTokens, elidedTokens.length,
                "Expected full native decode generation without KV capacity=0 rejection");
        assertArrayEquals(materializedTokens, elidedTokens,
                "Elided _causal_mask native AutoregressiveDecode tokens must match materialized reference");
    }

    @Test
    @DisplayName("KvPrefixBlockPool skips unusable unaligned/oversized recurrent stores and clamps oversized attention stores without evicting root")
    public void prefixBlockPoolSkipsOversizedAndUnalignedRecurrentStores() {
        final int blockSize = 4;
        // Each block: 2 layers (K+V) * [1, 4, 2, 4] FLOAT (4 bytes) = 2 * 32 * 4 = 256 bytes/block.
        final long budgetBytes = 512L; // fits at most 2 blocks (8 tokens)
        List<String> layers = Arrays.asList("past_key_values.0.key", "past_key_values.0.value");
        int[] tokens10 = new int[]{1, 2, 3, 4, 5, 6, 7, 8, 9, 10};
        int[] tokens12 = new int[]{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};

        INDArray kBuf = Nd4j.ones(DataType.FLOAT, 1, 16, 2, 4);
        INDArray vBuf = Nd4j.ones(DataType.FLOAT, 1, 16, 2, 4);
        INDArray convBuf = Nd4j.ones(DataType.FLOAT, 1, 4, 3);
        Map<String, INDArray> kv = new LinkedHashMap<>();
        kv.put("past_key_values.0.key", kBuf);
        kv.put("past_key_values.0.value", vBuf);
        Map<String, INDArray> rec = Collections.singletonMap("past_conv_state.0", convBuf);

        try (KvPrefixBlockPool pool = new KvPrefixBlockPool(blockSize, budgetBytes, 256L, 64)) {
            // 1. Recurrent model with unaligned prefillLen=10 (10 % 4 != 0) must be skipped immediately.
            pool.storeCompletedPrefill(tokens10, tokens10.length, kv, layers, rec);
            assertEquals(0L, pool.getCurrentBytes(), "Unaligned recurrent prefill must not allocate pool blocks");

            // 2. Recurrent model with block-aligned prefillLen=12 (3 blocks = 768B > 512B budget) must be skipped.
            pool.storeCompletedPrefill(tokens12, tokens12.length, kv, layers, rec);
            assertEquals(0L, pool.getCurrentBytes(), "Oversized recurrent prefill must not thrash pool budget");

            // 3. Pure attention model with oversized prefillLen=12 (768B > 512B) clamps to 2 blocks (8 tokens)
            //    so root block 0 is preserved instead of evicted mid-store.
            pool.storeCompletedPrefill(tokens12, tokens12.length, kv, layers, null);
            assertEquals(512L, pool.getCurrentBytes(), "Oversized attention prefill should clamp to fitting prefix");
            PrefixLookupResult lookup = pool.getRadixCache().lookup(tokens12);
            assertTrue(lookup.hasMatch(), "Root prefix blocks must remain intact after clamped store");
            assertEquals(8, lookup.getMatchedTokenCount(), "Expected first 2 blocks (8 tokens) cached");
        } finally {
            kBuf.close();
            vBuf.close();
            convBuf.close();
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("CUDA multi-turn in-place chunked prefix continuation matches cold prefill token-for-token")
    public void multiTurnInPlaceChunkedPrefixReuseMatchesColdPrefill(Nd4jBackend backend) throws Exception {
        Assumptions.assumeTrue(Nd4j.backends().isCudaAvailable(), "requires CUDA");

        final int vocabSize = 64;
        final int numQHeads = 4;
        final int numKvHeads = 2;
        final int headDim = 16;
        final int maxNewTokens = 4;

        int[] promptTurn1 = new int[]{
                3, 7, 11, 15, 19, 23, 27, 31,
                5, 9, 13, 17, 21, 25, 29, 33,
                4, 8, 12, 16
        };
        int[] userTurn2Suffix = new int[]{40, 41, 42, 43, 44};
        int[] divergedTurn3Suffix = new int[]{50, 51, 52, 53, 54, 55};

        GenerationPipelineConfig cfg = GenerationPipelineConfig.builder()
                .kvCacheStrategy(KvCacheStrategy.STATIC)
                .maxPrefillLength(48)
                .prefillChunkSize(8)
                .maxKvCacheLength(64)
                .maxNewTokens(maxNewTokens)
                .dspEnabled(true)
                .autoSizeRuntimeEnvelope(false)
                .samplingConfig(SamplingConfig.greedy().toBuilder()
                        .eosTokenId(0)
                        .maxNewTokens(maxNewTokens)
                        .build())
                .build();

        AtomicReference<int[]> activePrompt = new AtomicReference<>(promptTurn1);
        Tokenizer dynamicStub = decodingStubTokenizer(activePrompt, vocabSize);

        int[] reusedTurn2Tokens;
        int[] reusedTurn3Tokens;
        int[] promptTurn2;
        int[] promptTurn3;

        try (SameDiff sdReused = buildMiniDecoderGraph(vocabSize, numQHeads, numKvHeads, headDim, false)) {
            ModelIOConfig io = ModelIOConfig.discover(sdReused);
            try (GenerationPipeline pipeline = GenerationPipeline.forTesting(sdReused, dynamicStub, io, cfg)) {
                // Turn 1: cold 3-chunk prefill (20 tokens = 8+8+4) + 4 decode tokens
                GenerationResult turn1 = pipeline.generate("t1", maxNewTokens, cfg.getSamplingConfig());
                int[] t1Gen = turn1.getTokenIds();
                assertEquals(maxNewTokens, t1Gen.length);

                // Turn 2: prompt = turn1 prompt + turn1 reply + new user suffix (hits live post-decode prefix)
                promptTurn2 = new int[promptTurn1.length + t1Gen.length + userTurn2Suffix.length];
                System.arraycopy(promptTurn1, 0, promptTurn2, 0, promptTurn1.length);
                System.arraycopy(t1Gen, 0, promptTurn2, promptTurn1.length, t1Gen.length);
                System.arraycopy(userTurn2Suffix, 0, promptTurn2, promptTurn1.length + t1Gen.length, userTurn2Suffix.length);
                activePrompt.set(promptTurn2);
                reusedTurn2Tokens = pipeline.generate("t2", maxNewTokens, cfg.getSamplingConfig()).getTokenIds();

                // Turn 3: diverges right after turn1 prompt with different suffix (hits common prefix)
                promptTurn3 = new int[promptTurn1.length + divergedTurn3Suffix.length];
                System.arraycopy(promptTurn1, 0, promptTurn3, 0, promptTurn1.length);
                System.arraycopy(divergedTurn3Suffix, 0, promptTurn3, promptTurn1.length, divergedTurn3Suffix.length);
                activePrompt.set(promptTurn3);
                reusedTurn3Tokens = pipeline.generate("t3", maxNewTokens, cfg.getSamplingConfig()).getTokenIds();
            }
        }

        // Compare Turn 2 and Turn 3 against fresh cold pipelines (0 reused prefix).
        int[] coldTurn2Tokens;
        try (SameDiff sdCold2 = buildMiniDecoderGraph(vocabSize, numQHeads, numKvHeads, headDim, false)) {
            ModelIOConfig io = ModelIOConfig.discover(sdCold2);
            try (GenerationPipeline pipeline = GenerationPipeline.forTesting(
                    sdCold2, decodingStubTokenizer(promptTurn2), io, cfg)) {
                coldTurn2Tokens = pipeline.generate("cold2", maxNewTokens, cfg.getSamplingConfig()).getTokenIds();
            }
        }
        int[] coldTurn3Tokens;
        try (SameDiff sdCold3 = buildMiniDecoderGraph(vocabSize, numQHeads, numKvHeads, headDim, false)) {
            ModelIOConfig io = ModelIOConfig.discover(sdCold3);
            try (GenerationPipeline pipeline = GenerationPipeline.forTesting(
                    sdCold3, decodingStubTokenizer(promptTurn3), io, cfg)) {
                coldTurn3Tokens = pipeline.generate("cold3", maxNewTokens, cfg.getSamplingConfig()).getTokenIds();
            }
        }

        assertArrayEquals(coldTurn2Tokens, reusedTurn2Tokens,
                "Multi-turn in-place chunked prefix continuation (Turn 2) must match cold prefill token-for-token");
        assertArrayEquals(coldTurn3Tokens, reusedTurn3Tokens,
                "Diverged-branch in-place chunked prefix reuse (Turn 3) must match cold prefill token-for-token");
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("Fixed-buffer chunked prefill restores prefixBlockPool without variable-shape suffix poisoning")
    public void fixedBufferChunkedPrefillUsesPrefixBlockPoolWithoutVariableShapePoison(Nd4jBackend backend) throws Exception {
        final int vocabSize = 64;
        final int numQHeads = 4;
        final int numKvHeads = 2;
        final int headDim = 16;
        final int maxNewTokens = 4;
        final int chunkSize = 8;
        final int maxKvLen = 64;

        int[] promptTurn1 = new int[]{
                3, 7, 11, 15, 19, 23, 27, 31,
                5, 9, 13, 17, 21, 25, 29, 33,
                4, 8, 12, 16
        };
        int[] promptTurn2 = new int[]{
                3, 7, 11, 15, 19, 23, 27, 31,
                5, 9, 13, 17, 21, 25, 29, 33,
                4, 8, 12, 16, 40, 41, 42, 43, 44
        };
        int[] promptTurn3 = new int[]{
                3, 7, 11, 15, 19, 23, 27, 31,
                5, 9, 13, 17, 21, 25, 29, 33,
                4, 8, 12, 16, 50, 51, 52, 53, 54, 55
        };

        GenerationPipelineConfig cfg = GenerationPipelineConfig.builder()
                .kvCacheStrategy(KvCacheStrategy.STATIC)
                .maxPrefillLength(48)
                .prefillChunkSize(chunkSize)
                .maxKvCacheLength(maxKvLen)
                .maxNewTokens(maxNewTokens)
                .dspEnabled(true)
                .autoSizeRuntimeEnvelope(false)
                .prefixCacheEnabled(true)
                .prefixCacheBlockSize(4)
                .prefixCacheMaxBytes(16L * 1024 * 1024)
                .samplingConfig(SamplingConfig.greedy().toBuilder()
                        .eosTokenId(0)
                        .maxNewTokens(maxNewTokens)
                        .build())
                .build();

        AtomicReference<int[]> activePrompt = new AtomicReference<>(promptTurn1);
        Tokenizer dynamicStub = decodingStubTokenizer(activePrompt, vocabSize);

        int[] turn2Tokens;
        int[] turn3Tokens;
        try (SameDiff sd = buildMiniDecoderGraph(vocabSize, numQHeads, numKvHeads, headDim, false)) {
            GenerationPipelineConfig liveCfg = cfg.toBuilder()
                    .decoder(sd)
                    .tokenizer(dynamicStub)
                    .graphOptimizerEnabled(false)
                    .build();
            try (GenerationPipeline pipeline = GenerationPipeline.create(liveCfg)) {
                // 1. Cold chunked prefill populates prefixBlockPool and retains fixed-buffer state.
                GenerationResult turn1 = pipeline.generate("t1", maxNewTokens, cfg.getSamplingConfig());
                assertEquals(maxNewTokens, turn1.getTokenIds().length);
                assertNotNull(pipeline.retainedFixedBufferStateForInspection());

                // 2. One-shot maxNewTokens=1 drops cachedFixedBufferState while leaving prefixBlockPool populated.
                pipeline.generate("drop-cache", 1, cfg.getSamplingConfig().toBuilder().maxNewTokens(1).build());
                assertNull(pipeline.retainedFixedBufferStateForInspection(),
                        "maxNewTokens=1 one-shot must clear retained fixed-buffer state");

                // 3. Session start with shared prefix MUST stay on fixed chunked envelope (prefillSeqLen=chunkSize,
                //    maxKvLen=64), restore from prefixBlockPool, and NOT fall into variable-shape suffix prefill.
                activePrompt.set(promptTurn2);
                InGraphKvState turn2State;
                try (GenerationPipeline.GenerationSession session2 = pipeline.startSession("t2", maxNewTokens)) {
                    turn2State = session2.retainedStateForInspection();
                    assertEquals(chunkSize, turn2State.prefillSeqLen,
                            "Fixed-buffer session must preserve chunkSize prefillSeqLen after prefix pool restore");
                    assertEquals(maxKvLen, turn2State.maxKvLen,
                            "Fixed-buffer session must preserve fixed maxKvLen after prefix pool restore");
                    turn2Tokens = session2.generate(maxNewTokens).getTokenIds();
                }
                assertNotNull(pipeline.getPrefixBlockPool(), "prefixBlockPool must be initialized");
                assertTrue(pipeline.getPrefixBlockPool().getTotalHits() > 0,
                        "Fixed-buffer chunked prefill should restore matching blocks from prefixBlockPool");
                assertSame(turn2State, pipeline.retainedFixedBufferStateForInspection(),
                        "Closed fixed-buffer session must be retained in cachedFixedBufferState");

                // 4. Subsequent session MUST reuse turn2State in place (no signature mismatch / poison loop).
                activePrompt.set(promptTurn3);
                try (GenerationPipeline.GenerationSession session3 = pipeline.startSession("t3", maxNewTokens)) {
                    assertSame(turn2State, session3.retainedStateForInspection(),
                            "Subsequent fixed-buffer session must reuse the retained fixed-buffer state");
                    turn3Tokens = session3.generate(maxNewTokens).getTokenIds();
                }
            }
        }

        // Parity against cold no-prefix-cache baseline.
        GenerationPipelineConfig baselineCfg = cfg.toBuilder().prefixCacheEnabled(false).build();
        int[] coldTurn2;
        try (SameDiff sdCold2 = buildMiniDecoderGraph(vocabSize, numQHeads, numKvHeads, headDim, false)) {
            ModelIOConfig io = ModelIOConfig.discover(sdCold2);
            try (GenerationPipeline pipeline = GenerationPipeline.forTesting(
                    sdCold2, decodingStubTokenizer(promptTurn2), io, baselineCfg)) {
                coldTurn2 = pipeline.generate("cold2", maxNewTokens, baselineCfg.getSamplingConfig()).getTokenIds();
            }
        }
        int[] coldTurn3;
        try (SameDiff sdCold3 = buildMiniDecoderGraph(vocabSize, numQHeads, numKvHeads, headDim, false)) {
            ModelIOConfig io = ModelIOConfig.discover(sdCold3);
            try (GenerationPipeline pipeline = GenerationPipeline.forTesting(
                    sdCold3, decodingStubTokenizer(promptTurn3), io, baselineCfg)) {
                coldTurn3 = pipeline.generate("cold3", maxNewTokens, baselineCfg.getSamplingConfig()).getTokenIds();
            }
        }

        assertArrayEquals(coldTurn2, turn2Tokens,
                "Fixed-buffer chunked prefill restored from prefixBlockPool must match cold baseline token-for-token");
        assertArrayEquals(coldTurn3, turn3Tokens,
                "Reused fixed-buffer session after prefixBlockPool restore must match cold baseline token-for-token");
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("CUDA DSP REPLAYING multi-chunk prefill (with partial last chunk) + decode parity: elided vs materialized _causal_mask")
    public void chunkedPrefillAndDecodeElidedMaskMatchesMaterializedMask(Nd4jBackend backend) {
        Assumptions.assumeTrue(Nd4j.backends().isCudaAvailable(), "requires CUDA");

        final int chunkLen = 64;
        final int actualPrefillLen = 2 * chunkLen + 37; // 2 full chunks + 1 partial padded chunk
        final int maxKvLen = 256;
        final int numQHeads = 32;
        final int numKvHeads = 8;
        final int headDim = 64;

        Nd4j.getRandom().setSeed(12345L);
        INDArray[] chunkQs = new INDArray[3];
        INDArray[] chunkKs = new INDArray[3];
        INDArray[] chunkVs = new INDArray[3];
        for (int c = 0; c < 3; c++) {
            chunkQs[c] = Nd4j.randn(DataType.FLOAT, 1, chunkLen, numQHeads, headDim).muli(0.25f);
            chunkKs[c] = Nd4j.randn(DataType.FLOAT, 1, chunkLen, numKvHeads, headDim).muli(0.25f);
            chunkVs[c] = Nd4j.randn(DataType.FLOAT, 1, chunkLen, numKvHeads, headDim).muli(0.25f);
        }
        INDArray[] decodeQs = new INDArray[2];
        INDArray[] decodeKs = new INDArray[2];
        INDArray[] decodeVs = new INDArray[2];
        for (int d = 0; d < 2; d++) {
            decodeQs[d] = Nd4j.randn(DataType.FLOAT, 1, 1, numQHeads, headDim).muli(0.25f);
            decodeKs[d] = Nd4j.randn(DataType.FLOAT, 1, 1, numKvHeads, headDim).muli(0.25f);
            decodeVs[d] = Nd4j.randn(DataType.FLOAT, 1, 1, numKvHeads, headDim).muli(0.25f);
        }

        var env = Nd4j.getEnvironment();
        boolean prevTf32 = env.cublasTf32Enabled();
        boolean prevDsp = InferenceSession.isDynamicShapePlanEnabled();
        boolean prevGraphCapture = env.tritonGraphCapture();
        int prevMinExec = env.tritonCaptureMinExec();
        String prevForce = System.getProperty(ND4JSystemProperties.DSP_PLAN_CACHE_FORCE_RECOMPILE);
        System.setProperty(ND4JSystemProperties.DSP_PLAN_CACHE_FORCE_RECOMPILE, "true");

        try {
            InferenceSession.setDynamicShapePlanEnabled(true);
            env.setCublasTf32Enabled(true);
            env.setTritonGraphCapture(true);
            env.setTritonCaptureMinExec(1);

            float[][] refChunkOuts = new float[3][];
            float[][] refDecodeOuts = new float[2][];
            runChunkedAndDecode(false, chunkLen, actualPrefillLen, maxKvLen, numQHeads, numKvHeads, headDim,
                    chunkQs, chunkKs, chunkVs, decodeQs, decodeVs, decodeKs, refChunkOuts, refDecodeOuts);

            float[][] optChunkOuts = new float[3][];
            float[][] optDecodeOuts = new float[2][];
            runChunkedAndDecode(true, chunkLen, actualPrefillLen, maxKvLen, numQHeads, numKvHeads, headDim,
                    chunkQs, chunkKs, chunkVs, decodeQs, decodeVs, decodeKs, optChunkOuts, optDecodeOuts);

            final int rowStride = numQHeads * headDim;
            for (int c = 0; c < 3; c++) {
                int realRows = Math.min(chunkLen, actualPrefillLen - c * chunkLen);
                int realElems = realRows * rowStride;
                assertClose(refChunkOuts[c], optChunkOuts[c], realElems, 1e-4, "chunk=" + c);
            }
            for (int d = 0; d < 2; d++) {
                assertClose(refDecodeOuts[d], optDecodeOuts[d], rowStride, 1e-4, "decode=" + d);
            }
        } finally {
            for (int c = 0; c < 3; c++) {
                chunkQs[c].close();
                chunkKs[c].close();
                chunkVs[c].close();
            }
            for (int d = 0; d < 2; d++) {
                decodeQs[d].close();
                decodeKs[d].close();
                decodeVs[d].close();
            }
            env.setCublasTf32Enabled(prevTf32);
            env.setTritonGraphCapture(prevGraphCapture);
            env.setTritonCaptureMinExec(prevMinExec);
            InferenceSession.setDynamicShapePlanEnabled(prevDsp);
            if (prevForce == null) {
                System.clearProperty(ND4JSystemProperties.DSP_PLAN_CACHE_FORCE_RECOMPILE);
            } else {
                System.setProperty(ND4JSystemProperties.DSP_PLAN_CACHE_FORCE_RECOMPILE, prevForce);
            }
        }
    }

    private static void runChunkedAndDecode(
            boolean elideMask, int chunkLen, int actualPrefillLen, int maxKvLen,
            int numQHeads, int numKvHeads, int headDim,
            INDArray[] chunkQs, INDArray[] chunkKs, INDArray[] chunkVs,
            INDArray[] decodeQs, INDArray[] decodeVs, INDArray[] decodeKs,
            float[][] chunkOuts, float[][] decodeOuts) {
        try (SameDiff sd = buildAttentionGraph(numQHeads, numKvHeads, headDim, false);
             INDArray qBuf = Nd4j.zeros(DataType.FLOAT, 1, chunkLen, numQHeads, headDim);
             INDArray kBuf = Nd4j.zeros(DataType.FLOAT, 1, chunkLen, numKvHeads, headDim);
             INDArray vBuf = Nd4j.zeros(DataType.FLOAT, 1, chunkLen, numKvHeads, headDim);
             INDArray kCache = Nd4j.zeros(DataType.HALF, 1, maxKvLen, numKvHeads, headDim);
             INDArray vCache = Nd4j.zeros(DataType.HALF, 1, maxKvLen, numKvHeads, headDim);
             INDArray cachePos = Nd4j.scalar(DataType.INT64, 0L);
             INDArray prefillMask = elideMask
                     ? Nd4j.empty(DataType.FLOAT)
                     : Nd4j.zeros(DataType.FLOAT, 1, 1, chunkLen, maxKvLen);
             INDArray decMask = elideMask
                     ? Nd4j.empty(DataType.FLOAT)
                     : Nd4j.zeros(DataType.FLOAT, 1, 1, 1, maxKvLen)) {

            if (elideMask) {
                assertEquals(1, GenerationPipeline.enableNativeCausalMaskOnDecoder(sd, "_causal_mask"));
            }
            sd.setGraphExecutionMode(GraphExecutionMode.CUDA_GRAPHS);
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);
            sd.compileDynamicShapePlan("out");
            sd.compileNativeDynamicShapePlan("out");

            Map<String, INDArray> prefillInputs = new HashMap<>();
            prefillInputs.put("q", qBuf);
            prefillInputs.put("k_rope_0", kBuf);
            prefillInputs.put("v_heads_0", vBuf);
            prefillInputs.put("past_key_values.0.key", kCache);
            prefillInputs.put("past_key_values.0.value", vCache);
            prefillInputs.put("cache_position", cachePos);
            prefillInputs.put("_causal_mask", prefillMask);

            for (int c = 0; c < 3; c++) {
                int chunkOffset = c * chunkLen;
                int actualChunkLen = Math.min(chunkLen, actualPrefillLen - chunkOffset);
                qBuf.assign(chunkQs[c]);
                kBuf.assign(chunkKs[c]);
                vBuf.assign(chunkVs[c]);
                cachePos.assign((long) chunkOffset);
                if (!elideMask) {
                    try (INDArray built = GenerationPipeline.buildChunkedPrefillCausalMask(
                            chunkOffset, actualChunkLen, chunkLen, maxKvLen, DataType.FLOAT)) {
                        prefillMask.assign(built);
                    }
                }
                Nd4j.getExecutioner().commit();
                qBuf.syncToDevice();
                kBuf.syncToDevice();
                vBuf.syncToDevice();
                cachePos.syncToDevice();
                if (!elideMask) prefillMask.syncToDevice();

                Map<String, INDArray> out = sd.output(prefillInputs, "out");
                INDArray attn = out.get("out");
                chunkOuts[c] = attn.data().asFloat().clone();
                attn.close();
            }

            // Decode steps directly after chunked prefill (no Java K/V re-scatter: relies on in-place kvInPlaceWriteBSHD).
            for (int d = 0; d < 2; d++) {
                int decodePos = actualPrefillLen + d;
                cachePos.assign((long) decodePos);
                if (!elideMask) {
                    try (INDArray built = DecoderInputBuilder.buildInGraphDecodeMask(
                            decodePos, maxKvLen, DataType.FLOAT)) {
                        decMask.assign(built);
                    }
                }
                Nd4j.getExecutioner().commit();
                cachePos.syncToDevice();
                if (!elideMask) decMask.syncToDevice();

                Map<String, INDArray> decInputs = new HashMap<>();
                decInputs.put("q", decodeQs[d]);
                decInputs.put("k_rope_0", decodeKs[d]);
                decInputs.put("v_heads_0", decodeVs[d]);
                decInputs.put("past_key_values.0.key", kCache);
                decInputs.put("past_key_values.0.value", vCache);
                decInputs.put("cache_position", cachePos);
                decInputs.put("_causal_mask", decMask);

                Map<String, INDArray> out = sd.output(decInputs, "out");
                INDArray attn = out.get("out");
                decodeOuts[d] = attn.data().asFloat().clone();
                attn.close();
            }
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("Benchmark LFM2.5 [1,2048,32,64] maxKv=128000 chunked prefill: materialized 1.05GB _causal_mask vs elided native isCausal")
    public void benchmarkElidedVsMaterializedCausalMaskDspReplay(Nd4jBackend backend) {
        Assumptions.assumeTrue(Boolean.getBoolean("dl4j.bench.chunkedMask"),
                "Enable with -Ddl4j.bench.chunkedMask=true");
        Assumptions.assumeTrue(Nd4j.backends().isCudaAvailable(), "requires CUDA");

        final int chunkLen = Integer.getInteger("dl4j.bench.chunkLen", 2048);
        final int numChunks = Integer.getInteger("dl4j.bench.chunks", 15);
        final int maxKvLen = Integer.getInteger("dl4j.bench.maxKvLen", 128000);
        final int numQHeads = 32;
        final int numKvHeads = 8;
        final int headDim = 64;

        var env = Nd4j.getEnvironment();
        boolean prevTf32 = env.cublasTf32Enabled();
        boolean prevDsp = InferenceSession.isDynamicShapePlanEnabled();
        boolean prevFusion = env.tritonSectionFusion();
        boolean prevCapture = env.tritonGraphCapture();
        boolean prevCompileAll = env.tritonCompileAll();
        boolean prevArgTable = env.tritonConsolidatedArgTable();
        boolean prevDirty = env.tritonArgDirtyTracking();
        boolean prevMerge = env.dspFreezeMergeSegments();
        int prevMinExec = env.tritonCaptureMinExec();
        String prevForce = System.getProperty(ND4JSystemProperties.DSP_PLAN_CACHE_FORCE_RECOMPILE);
        System.setProperty(ND4JSystemProperties.DSP_PLAN_CACHE_FORCE_RECOMPILE, "true");

        try {
            InferenceSession.setDynamicShapePlanEnabled(true);
            env.setCublasTf32Enabled(true);
            env.setTritonSectionFusion(true);
            env.setTritonGraphCapture(true);
            env.setTritonCompileAll(true);
            env.setTritonConsolidatedArgTable(true);
            env.setTritonArgDirtyTracking(true);
            env.setDspFreezeMergeSegments(true);
            env.setTritonCaptureMinExec(1);

            BenchResult before = runBench(false, chunkLen, maxKvLen, numChunks, numQHeads, numKvHeads, headDim);
            BenchResult after = runBench(true, chunkLen, maxKvLen, numChunks, numQHeads, numKvHeads, headDim);

            System.out.println("=== LFM2.5 Chunked Prefill Causal Mask Benchmark (B=1, chunk=" + chunkLen
                    + ", maxKv=" + maxKvLen + ", Hq=32, Hkv=8, D=64, 1 attn layer, CUDA_GRAPHS REPLAYING) ===");
            System.out.println(String.format("%-6s | %-8s | %11s | %11s | %11s | %11s | %8s",
                    "chunk", "seqKV", "OLD prep", "OLD exec", "NEW prep", "NEW exec", "Speedup"));
            double oldPrepSum = 0, oldExecSum = 0, newPrepSum = 0, newExecSum = 0;
            for (int c = 2; c < numChunks; c++) {
                oldPrepSum += before.prepMs[c];
                oldExecSum += before.execMs[c];
                newPrepSum += after.prepMs[c];
                newExecSum += after.execMs[c];
                if (c == 2 || c == 5 || c == 9 || c == numChunks - 1) {
                    double oldTot = before.prepMs[c] + before.execMs[c];
                    double newTot = after.prepMs[c] + after.execMs[c];
                    System.out.println(String.format("%-6d | %-8d | %9.2fms | %9.2fms | %9.2fms | %9.2fms | %7.2fx",
                            c, (c + 1) * chunkLen,
                            before.prepMs[c], before.execMs[c],
                            after.prepMs[c], after.execMs[c],
                            oldTot / newTot));
                }
            }
            System.out.println(String.format(
                    "STEADY TOTAL (chunks 2..%d): OLD=%.1fms (prep=%.1fms + exec=%.1fms) | "
                            + "NEW=%.1fms (prep=%.1fms + exec=%.1fms) | Total Speedup=%.2fx | Exec Speedup=%.2fx",
                    numChunks - 1,
                    oldPrepSum + oldExecSum, oldPrepSum, oldExecSum,
                    newPrepSum + newExecSum, newPrepSum, newExecSum,
                    (oldPrepSum + oldExecSum) / (newPrepSum + newExecSum),
                    oldExecSum / newExecSum));
            System.out.flush();
        } finally {
            env.setCublasTf32Enabled(prevTf32);
            env.setTritonCaptureMinExec(prevMinExec);
            env.setDspFreezeMergeSegments(prevMerge);
            env.setTritonArgDirtyTracking(prevDirty);
            env.setTritonConsolidatedArgTable(prevArgTable);
            env.setTritonCompileAll(prevCompileAll);
            env.setTritonGraphCapture(prevCapture);
            env.setTritonSectionFusion(prevFusion);
            InferenceSession.setDynamicShapePlanEnabled(prevDsp);
            if (prevForce == null) {
                System.clearProperty(ND4JSystemProperties.DSP_PLAN_CACHE_FORCE_RECOMPILE);
            } else {
                System.setProperty(ND4JSystemProperties.DSP_PLAN_CACHE_FORCE_RECOMPILE, prevForce);
            }
        }
    }

    private static final class BenchResult {
        final double[] prepMs;
        final double[] execMs;

        BenchResult(int n) {
            this.prepMs = new double[n];
            this.execMs = new double[n];
        }
    }

    private static BenchResult runBench(
            boolean elideMask, int chunkLen, int maxKvLen, int numChunks,
            int numQHeads, int numKvHeads, int headDim) {
        BenchResult res = new BenchResult(numChunks);
        try (SameDiff sd = buildAttentionGraph(numQHeads, numKvHeads, headDim, false);
             INDArray qBuf = Nd4j.rand(DataType.FLOAT, 1, chunkLen, numQHeads, headDim).muli(0.25f);
             INDArray kBuf = Nd4j.rand(DataType.FLOAT, 1, chunkLen, numKvHeads, headDim).muli(0.25f);
             INDArray vBuf = Nd4j.rand(DataType.FLOAT, 1, chunkLen, numKvHeads, headDim).muli(0.25f);
             INDArray kCache = Nd4j.zeros(DataType.HALF, 1, maxKvLen, numKvHeads, headDim);
             INDArray vCache = Nd4j.zeros(DataType.HALF, 1, maxKvLen, numKvHeads, headDim);
             INDArray cachePos = Nd4j.scalar(DataType.INT64, 0L);
             INDArray prefillMask = elideMask
                     ? Nd4j.empty(DataType.FLOAT)
                     : Nd4j.zeros(DataType.FLOAT, 1, 1, chunkLen, maxKvLen)) {

            if (elideMask) {
                GenerationPipeline.enableNativeCausalMaskOnDecoder(sd, "_causal_mask");
            }
            sd.setGraphExecutionMode(GraphExecutionMode.CUDA_GRAPHS);
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);
            sd.compileDynamicShapePlan("out");
            sd.compileNativeDynamicShapePlan("out");

            Map<String, INDArray> inputs = new HashMap<>();
            inputs.put("q", qBuf);
            inputs.put("k_rope_0", kBuf);
            inputs.put("v_heads_0", vBuf);
            inputs.put("past_key_values.0.key", kCache);
            inputs.put("past_key_values.0.value", vCache);
            inputs.put("cache_position", cachePos);
            inputs.put("_causal_mask", prefillMask);

            for (int c = 0; c < numChunks; c++) {
                int chunkOffset = c * chunkLen;
                long t0 = System.nanoTime();
                cachePos.assign((long) chunkOffset);
                if (!elideMask) {
                    try (INDArray built = GenerationPipeline.buildChunkedPrefillCausalMask(
                            chunkOffset, chunkLen, chunkLen, maxKvLen, DataType.FLOAT)) {
                        prefillMask.assign(built);
                    }
                }
                Nd4j.getExecutioner().commit();
                cachePos.syncToDevice();
                if (!elideMask) prefillMask.syncToDevice();
                long t1 = System.nanoTime();

                Map<String, INDArray> out = sd.output(inputs, "out");
                Nd4j.getExecutioner().commit();
                long t2 = System.nanoTime();
                out.get("out").close();

                res.prepMs[c] = (t1 - t0) / 1e6;
                res.execMs[c] = (t2 - t1) / 1e6;
            }
            String label = elideMask ? "elided" : "materialized";
            DspPlanAssertions.assertNoCaptureFailures(sd, label + " capture");
            DspPlanAssertions.assertTotalGraphReplaysAtLeast(sd, Math.max(1, numChunks - 2),
                    label + " must reach steady-state CUDA graph replay");
            DspPlanAssertions.assertFullyReplaying(sd, label + " must stay REPLAYING");
        }
        return res;
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("Round 176: In-place GPU chunked causal mask fill matches CPU reference across chunks, tails, resets, and prefix jumps (FP32 & FP16)")
    public void testRound176InPlaceGpuChunkedCausalMaskMatchesReference(Nd4jBackend backend) {
        final int Q = 16;
        final long K = 128;
        final int[][] cases = new int[][]{
                {0, 16},   // chunk 0 full
                {16, 16},  // chunk 1 full (monotonic advance)
                {32, 7},   // chunk 2 partial tail (padding rows attend key 0 only)
                {0, 11},   // second request reset (dirtyCol > chunkOffset)
                {24, 10},  // prefix-cache jump (chunkOffset > prevDirtyCol)
                {16, 0},   // zero-actual edge case
                {120, 16}, // tail clipping at K boundary (chunkOffset + actual > K)
                {0, 16},   // full reset back to chunk 0
        };
        for (DataType dtype : new DataType[]{DataType.FLOAT, DataType.HALF}) {
            try (INDArray target = Nd4j.createUninitialized(dtype, new long[]{1, 1, Q, K}, 'c');
                 INDArray triTile = GenerationPipeline.buildLowerTriangularMaskTile(Q, dtype)) {
                int dirty = -1;
                for (int step = 0; step < cases.length; step++) {
                    int offset = cases[step][0];
                    int actual = cases[step][1];
                    dirty = GenerationPipeline.fillChunkedPrefillCausalMaskInPlace(
                            target, triTile, dirty, offset, actual, Q, K, dtype);
                    Nd4j.getExecutioner().commit();
                    try (INDArray ref = GenerationPipeline.buildChunkedPrefillCausalMask(offset, actual, Q, K, dtype);
                         INDArray gotF = dtype == DataType.FLOAT ? null : target.castTo(DataType.FLOAT);
                         INDArray refF = dtype == DataType.FLOAT ? null : ref.castTo(DataType.FLOAT)) {
                        float[] gotVals = (dtype == DataType.FLOAT ? target : gotF).data().asFloat();
                        float[] refVals = (dtype == DataType.FLOAT ? ref : refF).data().asFloat();
                        assertClose(refVals, gotVals, refVals.length, 0.0,
                                "dtype=" + dtype + " step=" + step + " offset=" + offset + " actual=" + actual);
                    }
                }
            }
        }
    }

    private static void assertClose(float[] expected, float[] actual, int len, double tol, String label) {
        double maxAbs = 0.0;
        int worstIdx = -1;
        for (int i = 0; i < len; i++) {
            assertFalse(Float.isNaN(actual[i]) || Float.isInfinite(actual[i]),
                    label + ": non-finite at idx=" + i + " got=" + actual[i]);
            double diff = Math.abs(expected[i] - actual[i]);
            if (diff > maxAbs) {
                maxAbs = diff;
                worstIdx = i;
            }
        }
        assertTrue(maxAbs <= tol,
                label + ": maxAbsDiff=" + maxAbs + " > tol=" + tol + " at idx=" + worstIdx
                        + " expected=" + (worstIdx >= 0 ? expected[worstIdx] : 0)
                        + " actual=" + (worstIdx >= 0 ? actual[worstIdx] : 0));
    }
}
