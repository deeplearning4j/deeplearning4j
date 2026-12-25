/*
 * Copyright (c) Eclipse Deeplearning4j Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
package org.eclipse.deeplearning4j.llm.generation;

import org.eclipse.deeplearning4j.llm.generation.sampling.SamplingConfig;
import org.eclipse.deeplearning4j.llm.tokenizer.ChatTemplate;
import org.junit.jupiter.api.Test;
import org.nd4j.linalg.api.ndarray.INDArray;

import java.util.ArrayList;
import java.util.Collections;
import java.util.HashMap;
import java.util.List;
import java.util.function.Consumer;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Verifies {@link GenerationPipeline#resolveInPlaceChunkedReuse} shift-boundary fallthrough
 * when native MTP is enabled (e.g. Qwen3.6-27B hybrid GDN + Attention with bundled MTP).
 */
class MtpInPlacePrefixReuseTest {

    private static InGraphKvState makeHybridState(
            int[] chunkTokens, int[] prefillTokens, int[] liveTokens) {
        InGraphKvState state = new InGraphKvState();
        state.staticKvBuffers = new HashMap<>();
        state.residentChunkCheckpointTokenIds = chunkTokens;
        state.residentPrefillTokenIds = prefillTokens;
        state.residentTokenIds = liveTokens;
        // Non-empty maps suffice: resolveInPlaceChunkedReuse checks emptiness only.
        state.residentPrefillRecurrentSnapshot = Collections.singletonMap("s", (INDArray) null);
        state.residentChunkRecurrentSnapshot = Collections.singletonMap("s", (INDArray) null);
        return state;
    }

    @Test
    void hybridMtpFallsThroughFromLiveToPrefillSnapshotWhenFirstGenTokenMatches() {
        // Turn 1: chunk checkpoint [1,2,3], prefill [1,2,3,4,5], live after decode [1,2,3,4,5, 10,11]
        InGraphKvState state = makeHybridState(
                new int[]{1, 2, 3},
                new int[]{1, 2, 3, 4, 5},
                new int[]{1, 2, 3, 4, 5, 10, 11});
        // Tool-call Iteration 2 prompt extends live with tool result [12, 13]
        int[] nextPrompt = new int[]{1, 2, 3, 4, 5, 10, 11, 12, 13};

        // Without MTP, live post-decode state (len 7) is reused directly.
        GenerationPipeline.InPlacePrefixReuse nonMtp = GenerationPipeline.resolveInPlaceChunkedReuse(
                state, nextPrompt, nextPrompt.length, true, false);
        assertEquals(7, nonMtp.reusePrefixLen);
        assertFalse(nonMtp.restorePrefillRecurrentSnapshot);
        assertFalse(nonMtp.restoreChunkRecurrentSnapshot);

        // With MTP, live is skipped (row 6 has no paired token[7] yet) and falls through to
        // prefill snapshot (len 5) because live[5] == 10 == nextPrompt[5].
        GenerationPipeline.InPlacePrefixReuse mtp = GenerationPipeline.resolveInPlaceChunkedReuse(
                state, nextPrompt, nextPrompt.length, true, true);
        assertEquals(5, mtp.reusePrefixLen);
        assertTrue(mtp.restorePrefillRecurrentSnapshot);
        assertFalse(mtp.restoreChunkRecurrentSnapshot);
    }

    @Test
    void hybridMtpFallsThroughToChunkCheckpointWhenFirstGenTokenDiverges() {
        // Turn 1: chunk checkpoint [1,2,3], prefill [1,2,3,4,5], live [1,2,3,4,5, 10,11]
        InGraphKvState state = makeHybridState(
                new int[]{1, 2, 3},
                new int[]{1, 2, 3, 4, 5},
                new int[]{1, 2, 3, 4, 5, 10, 11});
        // Turn 2 shares prefill [1,2,3,4,5] but diverges at index 5 (99 != 10)
        int[] nextPrompt = new int[]{1, 2, 3, 4, 5, 99, 100};

        // Case #2 prefill snapshot fails MTP shift boundary (live[5]=10 != 99),
        // so it must fall through to Case #3 chunk checkpoint (len 3) because pre[3]=4 == nextPrompt[3]!
        GenerationPipeline.InPlacePrefixReuse mtp = GenerationPipeline.resolveInPlaceChunkedReuse(
                state, nextPrompt, nextPrompt.length, true, true);
        assertEquals(3, mtp.reusePrefixLen);
        assertFalse(mtp.restorePrefillRecurrentSnapshot);
        assertTrue(mtp.restoreChunkRecurrentSnapshot);
    }

    @Test
    void hybridMtpRejectsChunkCheckpointWhenShiftBoundaryTokenDiverges() {
        InGraphKvState state = makeHybridState(
                new int[]{1, 2, 3},
                new int[]{1, 2, 3, 4, 5},
                new int[]{1, 2, 3, 4, 5, 10});
        // Matches chunk [1,2,3] but diverges immediately at index 3 (88 != pre[3]=4)
        int[] nextPrompt = new int[]{1, 2, 3, 88, 89};

        GenerationPipeline.InPlacePrefixReuse mtp = GenerationPipeline.resolveInPlaceChunkedReuse(
                state, nextPrompt, nextPrompt.length, true, true);
        assertEquals(0, mtp.reusePrefixLen);
    }

    @Test
    void pureTransformerMtpBacksOffOneTokenWhenDivergingInsidePrefill() {
        InGraphKvState state = new InGraphKvState();
        state.staticKvBuffers = new HashMap<>();
        state.residentPrefillTokenIds = new int[]{1, 2, 3, 4, 5};
        state.residentTokenIds = new int[]{1, 2, 3, 4, 5, 10};

        // Matches [1,2,3,4] and diverges at index 4 (99 != 5):
        // MTP row 3 paired (5, h_3), which does NOT match 99; row 2 paired (4, h_2), which DOES match.
        int[] diverging = new int[]{1, 2, 3, 4, 99, 100};
        GenerationPipeline.InPlacePrefixReuse backOff = GenerationPipeline.resolveInPlaceChunkedReuse(
                state, diverging, diverging.length, false, true);
        assertEquals(3, backOff.reusePrefixLen);

        // Matches all of prefill [1,2,3,4,5] AND next token 10 == live[5]:
        // MTP row 4 paired (10, h_4), so all 5 rows are reusable.
        int[] continuing = new int[]{1, 2, 3, 4, 5, 10, 11};
        GenerationPipeline.InPlacePrefixReuse exact = GenerationPipeline.resolveInPlaceChunkedReuse(
                state, continuing, continuing.length, false, true);
        assertEquals(5, exact.reusePrefixLen);
    }

    @Test
    void wrapCallbackForPrefilledBlocksPrependsOpeningDelimiterOnce() {
        List<ChatTemplate.OutputBlockDefinition> qwenPrefilled = Collections.singletonList(
                new ChatTemplate.OutputBlockDefinition("think", "<think>", "</think>"));

        List<String> emitted = new ArrayList<>();
        Consumer<String> wrapped = GenerationPipeline.wrapCallbackForPrefilledBlocks(emitted::add, qwenPrefilled);
        wrapped.accept("");
        wrapped.accept("Planning answer...");
        wrapped.accept("</think>\n\nDONE");
        assertEquals(List.of("<think>", "Planning answer...", "</think>\n\nDONE"), emitted);

        // Already-prefixed delta does not double-emit <think>.
        List<String> alreadyPrefixed = new ArrayList<>();
        Consumer<String> wrappedAlready = GenerationPipeline.wrapCallbackForPrefilledBlocks(alreadyPrefixed::add, qwenPrefilled);
        wrappedAlready.accept("<think>Already open</think>OK");
        assertEquals(List.of("<think>Already open</think>OK"), alreadyPrefixed);

        // No prefilled blocks (e.g. Gemma-4 / Muse): pass through unchanged.
        Consumer<String> raw = s -> {};
        assertSame(raw, GenerationPipeline.wrapCallbackForPrefilledBlocks(raw, Collections.emptyList()));
        assertNull(GenerationPipeline.wrapCallbackForPrefilledBlocks(null, qwenPrefilled));
    }

    @Test
    void resolveChunkedPrefillBucketSelectsCompactShortTailWhenEligible() {
        // Warm follow-ups / tool calls with <= 256 new tokens shrink to 256-token bucket.
        assertEquals(256, GenerationPipeline.resolveChunkedPrefillBucket(2048, 20, 3684, 65536));
        assertEquals(256, GenerationPipeline.resolveChunkedPrefillBucket(1024, 66, 3560, 32768));
        assertEquals(256, GenerationPipeline.resolveChunkedPrefillBucket(2048, 256, 0, 65536));

        // Intermediate tails snap to the smallest covering power-of-2 bucket (512 or 1024)
        // instead of right-padding all the way to 2048/1024.
        assertEquals(512, GenerationPipeline.resolveChunkedPrefillBucket(2048, 257, 0, 65536));
        assertEquals(512, GenerationPipeline.resolveChunkedPrefillBucket(2048, 435, 4096, 32768));
        assertEquals(512, GenerationPipeline.resolveChunkedPrefillBucket(1024, 512, 0, 32768));
        assertEquals(1024, GenerationPipeline.resolveChunkedPrefillBucket(2048, 586, 4096, 65536));
        assertEquals(1024, GenerationPipeline.resolveChunkedPrefillBucket(2048, 1024, 4096, 65536));
        assertEquals(2048, GenerationPipeline.resolveChunkedPrefillBucket(2048, 1025, 0, 65536));
        assertEquals(1024, GenerationPipeline.resolveChunkedPrefillBucket(1024, 513, 0, 32768));

        // Small configured chunks (< 1024) or tail exceeding maxKvLen stay unchanged.
        assertEquals(512, GenerationPipeline.resolveChunkedPrefillBucket(512, 20, 0, 65536));
        assertEquals(2048, GenerationPipeline.resolveChunkedPrefillBucket(2048, 20, 65400, 65536));
        assertEquals(2048, GenerationPipeline.resolveChunkedPrefillBucket(2048, 0, 0, 65536));
    }

    @Test
    void resolveDecodePolicyEnablesBundledMtpForExplicitGreedyStrategy() {
        GenerationPipelineConfig mtpAutoCfg = GenerationPipelineConfig.builder()
                .speculativeDrafter(SpeculativeDrafter.MTP_AUTO)
                .maxSpeculativeTokens(4)
                .build();
        SamplingConfig explicitGreedy = SamplingConfig.greedy();
        assertEquals(SamplingConfig.DecodeStrategy.GREEDY, explicitGreedy.getDecodeStrategy());

        // With bundled MTP, explicit GREEDY (e.g. temperature=0.0 override) uses bit-identical
        // greedy speculative verification (W = K + 1 = 5, sampledVerification = false).
        GenerationPipeline.DecodePolicy withMtp =
                GenerationPipeline.resolveDecodePolicy(explicitGreedy, mtpAutoCfg, true);
        assertEquals(GenerationPipeline.DecodePolicyKind.SPECULATIVE, withMtp.kind);
        assertEquals(5, withMtp.windowMax);
        assertFalse(withMtp.sampledVerification);

        // Without bundled MTP, falls back to scalar GREEDY.
        GenerationPipeline.DecodePolicy withoutMtp =
                GenerationPipeline.resolveDecodePolicy(explicitGreedy, mtpAutoCfg, false);
        assertEquals(GenerationPipeline.DecodePolicyKind.GREEDY, withoutMtp.kind);
        assertEquals(1, withoutMtp.windowMax);

        // Scalar-only features (native repetition loop termination) still keep scalar GREEDY.
        SamplingConfig withRepLoop = explicitGreedy.toBuilder()
                .nativeRepetitionLoopMaxPeriod(8)
                .build();
        GenerationPipeline.DecodePolicy repLoopPolicy =
                GenerationPipeline.resolveDecodePolicy(withRepLoop, mtpAutoCfg, true);
        assertEquals(GenerationPipeline.DecodePolicyKind.GREEDY, repLoopPolicy.kind);
        assertEquals(1, repLoopPolicy.windowMax);
    }
}
