/*
 * Copyright (c) Eclipse Deeplearning4j Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
package org.eclipse.deeplearning4j.llm.generation;

import org.eclipse.deeplearning4j.llm.generation.sampling.SamplingConfig;
import org.junit.jupiter.api.Test;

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
}
