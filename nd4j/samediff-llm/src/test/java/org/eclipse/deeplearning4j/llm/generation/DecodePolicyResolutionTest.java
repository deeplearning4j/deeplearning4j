/*
 * Copyright (c) Eclipse Deeplearning4j Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
package org.eclipse.deeplearning4j.llm.generation;

import org.eclipse.deeplearning4j.llm.generation.constraint.ConstraintConfig;
import org.eclipse.deeplearning4j.llm.generation.constraint.ConstraintMasker;
import org.eclipse.deeplearning4j.llm.generation.constraint.JsonObjectConstraint;
import org.eclipse.deeplearning4j.llm.generation.kvcache.KvCacheStrategy;
import org.eclipse.deeplearning4j.llm.generation.sampling.SamplingConfig;
import org.eclipse.deeplearning4j.llm.tokenizer.Encoding;
import org.eclipse.deeplearning4j.llm.tokenizer.Tokenizer;
import org.junit.jupiter.api.Test;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;

import java.util.ArrayList;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Random;
import java.util.Set;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Verifies {@link GenerationPipeline#resolveDecodePolicy} across AUTO, GREEDY, SAMPLE,
 * SPECULATIVE, bundled MTP, and native-speculation-unsupported graphs (e.g. QSA / PLE).
 */
class DecodePolicyResolutionTest {

    private static GenerationPipelineConfig specConfig(SpeculativeDrafter drafter, int k) {
        return GenerationPipelineConfig.builder()
                .speculativeDrafter(drafter)
                .maxSpeculativeTokens(k)
                .build();
    }

    @Test
    void autoGreedyEntersSpeculativeForAnyDrafterWhenSpeculationEnabled() {
        SamplingConfig greedyAuto = SamplingConfig.builder()
                .temperature(0.0)
                .decodeStrategy(SamplingConfig.DecodeStrategy.AUTO)
                .build();

        GenerationPipeline.DecodePolicy autoMtp = GenerationPipeline.resolveDecodePolicy(
                greedyAuto, specConfig(SpeculativeDrafter.AUTO, 4), true, true);
        assertEquals(GenerationPipeline.DecodePolicyKind.SPECULATIVE, autoMtp.kind);
        assertEquals(5, autoMtp.windowMax);

        GenerationPipeline.DecodePolicy ngram = GenerationPipeline.resolveDecodePolicy(
                greedyAuto, specConfig(SpeculativeDrafter.NGRAM, 4), false, true);
        assertEquals(GenerationPipeline.DecodePolicyKind.SPECULATIVE, ngram.kind);
        assertEquals(5, ngram.windowMax);

        GenerationPipeline.DecodePolicy draft = GenerationPipeline.resolveDecodePolicy(
                greedyAuto, specConfig(SpeculativeDrafter.DRAFT, 3), false, true);
        assertEquals(GenerationPipeline.DecodePolicyKind.SPECULATIVE, draft.kind);
        assertEquals(4, draft.windowMax);

        GenerationPipeline.DecodePolicy mtpAutoNoMtp = GenerationPipeline.resolveDecodePolicy(
                greedyAuto, specConfig(SpeculativeDrafter.MTP_AUTO, 4), false, true);
        assertEquals(GenerationPipeline.DecodePolicyKind.GREEDY, mtpAutoNoMtp.kind);
        assertEquals(1, mtpAutoNoMtp.windowMax);

        GenerationPipeline.DecodePolicy mtpAutoWithMtp = GenerationPipeline.resolveDecodePolicy(
                greedyAuto, specConfig(SpeculativeDrafter.MTP_AUTO, 4), true, true);
        assertEquals(GenerationPipeline.DecodePolicyKind.SPECULATIVE, mtpAutoWithMtp.kind);
        assertEquals(5, mtpAutoWithMtp.windowMax);
    }

    @Test
    void explicitGreedyStaysScalarForNonMtpAutoDrafters() {
        SamplingConfig explicitGreedy = SamplingConfig.greedy();

        GenerationPipeline.DecodePolicy ngram = GenerationPipeline.resolveDecodePolicy(
                explicitGreedy, specConfig(SpeculativeDrafter.NGRAM, 4), false, true);
        assertEquals(GenerationPipeline.DecodePolicyKind.GREEDY, ngram.kind);
        assertEquals(1, ngram.windowMax);

        GenerationPipeline.DecodePolicy mtpAuto = GenerationPipeline.resolveDecodePolicy(
                explicitGreedy, specConfig(SpeculativeDrafter.MTP_AUTO, 4), true, true);
        assertEquals(GenerationPipeline.DecodePolicyKind.SPECULATIVE, mtpAuto.kind);
        assertEquals(5, mtpAuto.windowMax);
    }

    @Test
    void unsupportedNativeSpeculationClampsCleanlyToScalarWithoutThrowing() {
        SamplingConfig greedyAuto = SamplingConfig.builder()
                .temperature(0.0)
                .decodeStrategy(SamplingConfig.DecodeStrategy.AUTO)
                .build();
        SamplingConfig sampled = SamplingConfig.builder()
                .temperature(0.7)
                .decodeStrategy(SamplingConfig.DecodeStrategy.AUTO)
                .build();
        SamplingConfig explicitSpec = SamplingConfig.speculative();

        GenerationPipelineConfig cfg = specConfig(SpeculativeDrafter.AUTO, 4);

        GenerationPipeline.DecodePolicy greedyFallback = GenerationPipeline.resolveDecodePolicy(
                greedyAuto, cfg, true, false);
        assertEquals(GenerationPipeline.DecodePolicyKind.GREEDY, greedyFallback.kind);
        assertEquals(1, greedyFallback.windowMax);

        GenerationPipeline.DecodePolicy sampledFallback = GenerationPipeline.resolveDecodePolicy(
                sampled, cfg, true, false);
        assertEquals(GenerationPipeline.DecodePolicyKind.SAMPLE, sampledFallback.kind);
        assertEquals(1, sampledFallback.windowMax);

        GenerationPipeline.DecodePolicy specFallback = GenerationPipeline.resolveDecodePolicy(
                explicitSpec, cfg, true, false);
        assertEquals(GenerationPipeline.DecodePolicyKind.GREEDY, specFallback.kind);
        assertEquals(1, specFallback.windowMax);
    }

    @Test
    void chunkedPrefillIsAdmittedForNativeDraftModels() {
        SameDiff sd = SameDiff.create();
        sd.placeHolder("past_key_values.0.key", DataType.HALF, 1, -1, 8, 128);
        sd.placeHolder("past_key_values.0.value", DataType.HALF, 1, -1, 8, 128);
        ModelIOConfig.KVCacheNames kvNames = new ModelIOConfig.KVCacheNames(
                Collections.singletonList("past_key_values.0.key"),
                Collections.singletonList("past_key_values.0.value"));
        GenerationPipelineConfig cfg = GenerationPipelineConfig.builder()
                .kvCacheStrategy(KvCacheStrategy.STATIC)
                .prefillChunkSize(1024)
                .speculativeDrafter(SpeculativeDrafter.DRAFT)
                .maxSpeculativeTokens(4)
                .build();

        assertTrue(GenerationPipeline.canUseChunkedPrefill(cfg, sd, kvNames, "cache_position", true, false));
        assertTrue(DraftModelState.canUseChunkedPrefill(sd, kvNames, "cache_position"));
        assertFalse(DraftModelState.canUseChunkedPrefill(sd, kvNames, null));
    }

    @Test
    void nonPleQsaAndNativePleModelsUseNativeDecodeLoopWhileConstrainedOrUnresolvedPleStayInJavaLoop() {
        assertFalse(GenerationPipeline.requiresJavaConstrainedDecode(false, false, -1));
        assertFalse(GenerationPipeline.requiresJavaConstrainedDecode(false, true, 4));
        assertTrue(GenerationPipeline.requiresJavaConstrainedDecode(false, true, -1));
        assertTrue(GenerationPipeline.requiresJavaConstrainedDecode(true, false, -1));
        assertTrue(GenerationPipeline.requiresJavaConstrainedDecode(true, true, 4));
    }

    @Test
    void constrainedGreedyAndSampledRetainSpeculativeWindowPolicy() {
        ConstraintConfig jsonCfg = ConstraintConfig.jsonObject();
        SamplingConfig constrainedGreedy = SamplingConfig.builder()
                .temperature(0.0)
                .decodeStrategy(SamplingConfig.DecodeStrategy.AUTO)
                .constraintConfig(jsonCfg)
                .build();
        SamplingConfig constrainedSampled = SamplingConfig.builder()
                .temperature(0.7)
                .decodeStrategy(SamplingConfig.DecodeStrategy.AUTO)
                .constraintConfig(jsonCfg)
                .build();
        GenerationPipelineConfig cfg = specConfig(SpeculativeDrafter.MTP_AUTO, 4);

        GenerationPipeline.DecodePolicy greedyPolicy =
                GenerationPipeline.resolveDecodePolicy(constrainedGreedy, cfg, true, true);
        assertEquals(GenerationPipeline.DecodePolicyKind.SPECULATIVE, greedyPolicy.kind);
        assertEquals(5, greedyPolicy.windowMax);

        GenerationPipeline.DecodePolicy sampledPolicy =
                GenerationPipeline.resolveDecodePolicy(constrainedSampled, cfg, true, true);
        assertEquals(GenerationPipeline.DecodePolicyKind.SPECULATIVE, sampledPolicy.kind);
        assertEquals(5, sampledPolicy.windowMax);
    }

    @Test
    void verifyConstrainedDraftWindowAcceptsValidJsonPrefixAndRejectsSchemaViolatingDraft() {
        String[] vocab = {"{", "\"a\"", ":", "1", "}", "BAD"};
        Map<String, Integer> vocabMap = new LinkedHashMap<>();
        for (int i = 0; i < vocab.length; i++) {
            vocabMap.put(vocab[i], i);
        }
        Tokenizer stubTokenizer = new Tokenizer() {
            @Override public Encoding encode(String text, boolean addSpecialTokens) {
                return Encoding.builder().ids(new int[0]).tokens(new String[0]).attentionMask(new int[0]).build();
            }
            @Override public List<Encoding> encodeBatch(List<String> texts, boolean addSpecialTokens) {
                List<Encoding> out = new ArrayList<>(texts.size());
                for (String t : texts) out.add(encode(t, addSpecialTokens));
                return out;
            }
            @Override public String decode(int[] tokenIds, boolean skipSpecialTokens) {
                StringBuilder sb = new StringBuilder();
                for (int id : tokenIds) sb.append(vocab[id]);
                return sb.toString();
            }
            @Override public List<String> decodeBatch(List<int[]> idsBatch, boolean skipSpecialTokens) {
                List<String> out = new ArrayList<>(idsBatch.size());
                for (int[] ids : idsBatch) out.add(decode(ids, skipSpecialTokens));
                return out;
            }
            @Override public int getVocabSize() { return vocab.length; }
            @Override public Integer getTokenId(String token) { return vocabMap.get(token); }
            @Override public String getToken(int tokenId) { return vocab[tokenId]; }
            @Override public Map<String, Integer> getVocab() { return Collections.unmodifiableMap(vocabMap); }
            @Override public int getBosTokenId() { return -1; }
            @Override public int getEosTokenId() { return -1; }
            @Override public int getPadTokenId() { return -1; }
            @Override public int getUnkTokenId() { return -1; }
            @Override public boolean isValid() { return true; }
            @Override public void close() {}
        };

        // Row 0 favors "{" (0), Row 1 favors "\"a\"" (1), Row 2 favors "BAD" (5, illegal!) then ":" (2),
        // Row 3 favors "1" (3). Draft proposes [1, 5, 3] — row 1 hits, row 2 gets masked from 5 -> 2 (mismatch).
        INDArray logits = Nd4j.create(DataType.FLOAT, 1, 4, vocab.length);
        logits.putScalar(new long[]{0, 0, 0}, 10.0f); // "{"
        logits.putScalar(new long[]{0, 1, 1}, 10.0f); // "\"a\""
        logits.putScalar(new long[]{0, 2, 5}, 12.0f); // "BAD" (masked out by JSON constraint!)
        logits.putScalar(new long[]{0, 2, 2}, 9.0f);  // ":" (valid next JSON token)
        logits.putScalar(new long[]{0, 3, 3}, 10.0f); // "1"

        ConstraintMasker masker = new ConstraintMasker(new JsonObjectConstraint(), vocab.length);
        SamplingConfig sampling = SamplingConfig.builder()
                .temperature(0.0)
                .constraintConfig(ConstraintConfig.jsonObject())
                .build();
        List<Integer> generated = new ArrayList<>();
        int[] drafts = {0, 1, 5};

        GenerationPipeline.ConstrainedSpecVerifyResult res = GenerationPipeline.verifyConstrainedDraftWindow(
                logits, drafts, drafts.length, 8, sampling, generated, new Random(0),
                masker, stubTokenizer, Set.of(), () -> false);

        assertEquals(List.of(0, 1, 2), res.emittedTokens);
        assertEquals(2, res.draftAccepted);
        assertFalse(res.stopped);
        assertEquals("{\"a\":", masker.getEmittedText());
        logits.close();
    }
}
