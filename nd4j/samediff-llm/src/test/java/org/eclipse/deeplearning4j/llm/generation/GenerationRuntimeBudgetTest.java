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

import org.eclipse.deeplearning4j.llm.generation.kvcache.KvCacheStrategy;
import org.junit.jupiter.api.Test;

import java.util.Collections;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Unit tests for {@link GenerationRuntimeBudget}, {@link GenerationPipeline.ModelMetadata} geometry,
 * and chunked fixed-buffer prefill helpers in {@link GenerationPipeline}.
 */
class GenerationRuntimeBudgetTest {

    private static final long GIB = 1024L * 1024L * 1024L;

    private static GenerationPipeline.ModelMetadata modelMeta(
            int declaredCtx, int layers, int attnLayers, long hidden, int kvHeads, int headDim, long weightBytes) {
        return GenerationPipeline.ModelMetadata.of(1, 2, 0, Boolean.TRUE, "{{prompt}}",
                Collections.singleton(2), Collections.singleton(1))
                .withGeometry(declaredCtx, layers, attnLayers, hidden, kvHeads, headDim, weightBytes, 2);
    }

    @Test
    void autoSizingScalesWithHardwareMemoryAndCapsAtDeclaredContext() {
        // 8B-class full-attention model (32 layers, 8 kv heads, 128 headDim, 5 GB weights, 131K declared ctx)
        GenerationPipeline.ModelMetadata meta = modelMeta(131072, 32, 32, 4096, 8, 128, 5L * GIB);

        GenerationRuntimeBudget.RuntimeEnvelope smallHost = GenerationRuntimeBudget.plan(
                meta, KvCacheStrategy.STATIC, 0, 3, 8L * GIB, true, 0, 0, 0, true);
        GenerationRuntimeBudget.RuntimeEnvelope mediumHost = GenerationRuntimeBudget.plan(
                meta, KvCacheStrategy.STATIC, 0, 3, 24L * GIB, true, 0, 0, 0, true);
        GenerationRuntimeBudget.RuntimeEnvelope largeHost = GenerationRuntimeBudget.plan(
                meta, KvCacheStrategy.STATIC, 0, 3, 128L * GIB, true, 0, 0, 0, true);

        assertEquals(GenerationRuntimeBudget.SizingMode.AUTO, smallHost.getSizingMode());
        assertEquals(GenerationRuntimeBudget.SizingMode.AUTO, mediumHost.getSizingMode());
        assertEquals(GenerationRuntimeBudget.SizingMode.AUTO, largeHost.getSizingMode());

        assertTrue(smallHost.getMaxKvCacheLength() < mediumHost.getMaxKvCacheLength(),
                "24GB host should fit a larger KV envelope than 8GB host: "
                        + smallHost.getSummary() + " vs " + mediumHost.getSummary());
        assertTrue(mediumHost.getMaxKvCacheLength() <= largeHost.getMaxKvCacheLength(),
                "128GB host should fit >= 24GB host");
        assertTrue(largeHost.getMaxKvCacheLength() <= 131072,
                "Must never exceed declared context length");
        assertTrue(mediumHost.getMaxPrefillLength() >= 12288,
                "24GB host with 5GB model should allow multi-10k agentic prompts, got " + mediumHost.getSummary());
        assertEquals(2048, mediumHost.getPrefillChunkSize(),
                "Chunked prefill should default to 2048 for large STATIC KV envelopes");
        assertTrue(mediumHost.getMaxKvCacheLength() > mediumHost.getMaxPrefillLength(),
                "Decode headroom must always be preserved");
    }

    @Test
    void hybridGdnModelUsesLessKvPerTokenThanFullAttention() {
        // Hybrid GDN: 32 total layers, only 8 attention layers (like Qwen3.5 / LFM2)
        GenerationPipeline.ModelMetadata hybrid = modelMeta(262144, 32, 8, 4096, 4, 256, 16L * GIB);
        GenerationPipeline.ModelMetadata fullAttn = modelMeta(262144, 32, 32, 4096, 4, 256, 16L * GIB);

        long hybridPerTok = GenerationRuntimeBudget.estimateKvBytesPerToken(hybrid, KvCacheStrategy.STATIC, 0, 3);
        long fullPerTok = GenerationRuntimeBudget.estimateKvBytesPerToken(fullAttn, KvCacheStrategy.STATIC, 0, 3);
        assertEquals(fullPerTok / 4, hybridPerTok, "8 attention layers must cost 1/4 the KV of 32 attention layers");

        // On a 24GB host with 16GB model (~6.4GB free after weights), hybrid fits a larger context window
        GenerationRuntimeBudget.RuntimeEnvelope hybridEnv = GenerationRuntimeBudget.plan(
                hybrid, KvCacheStrategy.STATIC, 0, 3, 24L * GIB, true, 0, 0, 0, true);
        GenerationRuntimeBudget.RuntimeEnvelope fullEnv = GenerationRuntimeBudget.plan(
                fullAttn, KvCacheStrategy.STATIC, 0, 3, 24L * GIB, true, 0, 0, 0, true);
        assertTrue(hybridEnv.getMaxKvCacheLength() > fullEnv.getMaxKvCacheLength(),
                "Hybrid GDN should size a larger KV cache than full attention: "
                        + hybridEnv.getSummary() + " vs " + fullEnv.getSummary());
    }

    @Test
    void quantizedAndTurboQuantReduceKvBytesPerToken() {
        GenerationPipeline.ModelMetadata meta = modelMeta(32768, 32, 32, 4096, 8, 128, 5L * GIB);
        long fp16 = GenerationRuntimeBudget.estimateKvBytesPerToken(meta, KvCacheStrategy.STATIC, 0, 3);
        long int8 = GenerationRuntimeBudget.estimateKvBytesPerToken(meta, KvCacheStrategy.QUANTIZED, 1, 3);
        long int4 = GenerationRuntimeBudget.estimateKvBytesPerToken(meta, KvCacheStrategy.QUANTIZED, 4, 3);
        long tq3 = GenerationRuntimeBudget.estimateKvBytesPerToken(meta, KvCacheStrategy.TURBOQUANT, 0, 3);

        assertTrue(int8 < fp16, "INT8 KV must be smaller than FP16");
        assertTrue(int4 < int8, "INT4 KV must be smaller than INT8");
        assertTrue(tq3 < int8, "3-bit TurboQuant must be smaller than INT8");
    }

    @Test
    void manualOverridesAreHonoredAndPreserveDecodeHeadroom() {
        GenerationPipeline.ModelMetadata meta = modelMeta(32768, 32, 32, 4096, 8, 128, 5L * GIB);

        // Explicit prefill + kv override
        GenerationRuntimeBudget.RuntimeEnvelope both = GenerationRuntimeBudget.plan(
                meta, KvCacheStrategy.STATIC, 0, 3, 24L * GIB, true, 12000, 16384, 1024, true);
        assertEquals(GenerationRuntimeBudget.SizingMode.MANUAL, both.getSizingMode());
        assertEquals(12000, both.getMaxPrefillLength());
        assertEquals(16384, both.getMaxKvCacheLength());
        assertEquals(1024, both.getPrefillChunkSize());
        assertEquals(12000, both.effectiveInputCeiling());

        // Manual kv <= prefill automatically widens kv to preserve decode headroom
        GenerationRuntimeBudget.RuntimeEnvelope clamped = GenerationRuntimeBudget.plan(
                meta, KvCacheStrategy.STATIC, 0, 3, 24L * GIB, true, 8192, 8192, 0, true);
        assertEquals(8192, clamped.getMaxPrefillLength());
        assertTrue(clamped.getMaxKvCacheLength() > 8192,
                "maxKvCacheLength must always exceed maxPrefillLength");
    }

    @Test
    void disabledAutoSizeWithZeroLimitsStaysUnboundedForBackwardCompatibility() {
        GenerationPipeline.ModelMetadata meta = modelMeta(32768, 32, 32, 4096, 8, 128, 5L * GIB);
        GenerationRuntimeBudget.RuntimeEnvelope env = GenerationRuntimeBudget.plan(
                meta, KvCacheStrategy.STATIC, 0, 3, 24L * GIB, true, 0, 0, 0, false);
        assertEquals(GenerationRuntimeBudget.SizingMode.UNBOUNDED, env.getSizingMode());
        assertEquals(0, env.getMaxPrefillLength());
        assertEquals(0, env.getMaxKvCacheLength());
        assertEquals(0, env.getPrefillChunkSize());
        assertEquals(32768, env.effectiveInputCeiling());
    }

    @Test
    void buildChunkedPrefillCausalMaskAttendsPriorAndCurrentChunkCausallyAndMasksPadding() {
        // Chunk 1: offset=4, actualChunkLen=3 (tokens at positions 4, 5, 6), chunkSize=4 (row 3 is pad), maxKvLen=10
        float maskVal = -1e9f;
        float[] row = new float[10];

        // Row q=0 (logical pos 4): attends 0..4, masks 5..9
        GenerationPipeline.fillChunkedPrefillCausalMaskRow(row, 4, 3, 0, maskVal);
        for (int k = 0; k < 10; k++) {
            if (k <= 4) {
                assertEquals(0.0f, row[k], 1e-6f, "row 0 should attend key " + k);
            } else {
                assertTrue(row[k] < -1e8f, "row 0 should mask future key " + k);
            }
        }
        // Row q=2 (logical pos 6): attends 0..6, masks 7..9
        GenerationPipeline.fillChunkedPrefillCausalMaskRow(row, 4, 3, 2, maskVal);
        for (int k = 0; k < 10; k++) {
            if (k <= 6) {
                assertEquals(0.0f, row[k], 1e-6f, "row 2 should attend key " + k);
            } else {
                assertTrue(row[k] < -1e8f, "row 2 should mask future key " + k);
            }
        }
        // Padding row q=3: attends ONLY key 0, masks 1..9
        GenerationPipeline.fillChunkedPrefillCausalMaskRow(row, 4, 3, 3, maskVal);
        assertEquals(0.0f, row[0], 1e-6f, "padding row should attend key 0 for FP16 safety");
        for (int k = 1; k < 10; k++) {
            assertTrue(row[k] < -1e8f, "padding row should mask key " + k);
        }

        // Chunk 0 (offset=0, actualChunkLen=2, maxKvLen=10): row 0 attends only key 0, row 1 attends 0..1
        GenerationPipeline.fillChunkedPrefillCausalMaskRow(row, 0, 2, 0, maskVal);
        assertEquals(0.0f, row[0], 1e-6f);
        assertTrue(row[1] < -1e8f);
        GenerationPipeline.fillChunkedPrefillCausalMaskRow(row, 0, 2, 1, maskVal);
        assertEquals(0.0f, row[0], 1e-6f);
        assertEquals(0.0f, row[1], 1e-6f);
        assertTrue(row[2] < -1e8f);
    }

    @Test
    void requirePrefillCapacityReportsExactCeilingInMessage() {
        GenerationPipelineConfig cfg = GenerationPipelineConfig.builder()
                .maxPrefillLength(4096)
                .maxKvCacheLength(8192)
                .prefillChunkSize(1024)
                .build();
        // Prompts within maxPrefillLength (even > prefillChunkSize) are admitted!
        GenerationPipeline.requirePrefillCapacity(cfg, 3500);
        GenerationPipeline.requirePrefillCapacity(cfg, 4096);

        IllegalArgumentException ex = assertThrows(IllegalArgumentException.class,
                () -> GenerationPipeline.requirePrefillCapacity(cfg, 7952));
        assertTrue(ex.getMessage().contains("Prompt length 7952 exceeds maxPrefillLength=4096"),
                "Unexpected message: " + ex.getMessage());
    }

    @Test
    void deepLargeHeadDimModelAutoDownsizesPrefillChunkOnTightMemoryAndKeeps2048OnSpark() {
        // Gemma-4-31B-Persona-Voice-GGUF: 60 layers (50 SWA @ 16x256 + 10 global @ 4x512 = 225,280 KV channels),
        // hidden=5376, 262144 declared ctx, 18.94 GiB Q4_K_M weights.
        long weights = 20_336_390_878L;
        long totalKvChannels = 50L * 16L * 256L + 10L * 4L * 512L;
        GenerationPipeline.ModelMetadata gemma4 = modelMeta(262144, 60, 60, 5376, 16, 512, weights)
                .withTotalKvChannels(totalKvChannels);

        // Exact per-layer KV channel sum avoids the 2.18x (16*512 vs actual) overestimate.
        long kvPerTok = GenerationRuntimeBudget.estimateKvBytesPerToken(gemma4, KvCacheStrategy.STATIC, 0, 3);
        assertEquals(2L * totalKvChannels * 2L, kvPerTok);

        // 1. On DGX Spark (72.3 GiB free after weights), fits 32K KV + 2048-token prefill chunk
        //    with >=20 GiB headroom (and still rejects 64K KV to avoid prefill OOM).
        long sparkPostLoadFree = 77_629_293_630L;
        GenerationRuntimeBudget.RuntimeEnvelope sparkEnv = GenerationRuntimeBudget.plan(
                gemma4, KvCacheStrategy.STATIC, 0, 3, sparkPostLoadFree, false, 0, 0, 0, true);
        assertEquals(GenerationRuntimeBudget.SizingMode.AUTO, sparkEnv.getSizingMode());
        assertEquals(32768, sparkEnv.getMaxKvCacheLength(), sparkEnv.getSummary());
        assertEquals(2048, sparkEnv.getPrefillChunkSize(),
                "Gemma-4 on 128 GB Spark must keep 2048-token prefill chunks instead of halving to 1024: "
                        + sparkEnv.getSummary());
        assertTrue(sparkEnv.estimatedWorkingMemoryBytes() < sparkPostLoadFree - 20L * GIB,
                "Working memory must leave >=20 GiB headroom: " + sparkEnv.getSummary());

        // 2. On a tighter 48 GB GPU (~29 GiB free after weights), automatically steps prefillChunkSize
        //    down from 2048 -> 1024 while still preserving a multi-10k KV window.
        long tightPostLoadFree = 29L * GIB;
        GenerationRuntimeBudget.RuntimeEnvelope tightEnv = GenerationRuntimeBudget.plan(
                gemma4, KvCacheStrategy.STATIC, 0, 3, tightPostLoadFree, false, 0, 0, 0, true);
        assertEquals(GenerationRuntimeBudget.SizingMode.AUTO, tightEnv.getSizingMode());
        assertTrue(tightEnv.getPrefillChunkSize() <= 1024,
                "Tight-memory device must step chunk down from 2048 to avoid prefill OOM, got "
                        + tightEnv.getSummary());
        assertTrue(tightEnv.getMaxKvCacheLength() >= 16384,
                "Should still preserve multi-10k context window, got " + tightEnv.getSummary());
    }

    @Test
    void quantizedKvStrategyEnablesChunkedPrefillAndPreservesFullContextWindow() {
        // EXAONE-3.5-7.8B class model (32 layers, 8 kv heads, 128 headDim, 5.4 GB BF16, 32K ctx)
        GenerationPipeline.ModelMetadata exaone = modelMeta(32768, 32, 32, 4096, 8, 128, 5L * GIB);

        GenerationRuntimeBudget.RuntimeEnvelope staticEnv = GenerationRuntimeBudget.plan(
                exaone, KvCacheStrategy.STATIC, 0, 3, 24L * GIB, true, 0, 0, 0, true);
        // kvQuantFormat=2 -> FP8_E4M3
        GenerationRuntimeBudget.RuntimeEnvelope fp8Env = GenerationRuntimeBudget.plan(
                exaone, KvCacheStrategy.QUANTIZED, 2, 3, 24L * GIB, true, 0, 0, 0, true);

        assertEquals(2048, fp8Env.getPrefillChunkSize(),
                "QUANTIZED KV must enable 2048-token chunked prefill just like STATIC: " + fp8Env.getSummary());
        assertTrue(fp8Env.getMaxKvCacheLength() >= staticEnv.getMaxKvCacheLength(),
                "QUANTIZED FP8 KV uses half the KV bytes of STATIC and must not shrink maxKvCacheLength: "
                        + fp8Env.getSummary() + " vs " + staticEnv.getSummary());
        assertTrue(fp8Env.getMaxPrefillLength() >= staticEnv.getMaxPrefillLength(),
                "QUANTIZED FP8 KV must not shrink maxPrefillLength: "
                        + fp8Env.getSummary() + " vs " + staticEnv.getSummary());
        assertTrue(fp8Env.getEstimatedKvBytes() < staticEnv.getEstimatedKvBytes(),
                "QUANTIZED FP8 KV estimate must be strictly smaller than STATIC: "
                        + fp8Env.getSummary() + " vs " + staticEnv.getSummary());
    }

    @Test
    void unfusedQsaAutoMaxKvCapBoundsPureAutoWithoutBlockingExplicitOverride() {
        // Qwen4-35B-A3B class hybrid QSA model (262K declared ctx, 40 layers, 10 attention layers, 22 GiB weights)
        GenerationPipeline.ModelMetadata qwen4 = modelMeta(262144, 40, 10, 2048, 2, 256, 22L * GIB)
                .withAutoMaxKvCap(12288);

        // Pure AUTO on 128 GB Spark stays at the fast 12288 KV cap instead of ballooning to 131072.
        GenerationRuntimeBudget.RuntimeEnvelope autoEnv = GenerationRuntimeBudget.plan(
                qwen4, KvCacheStrategy.STATIC, 0, 3, 72L * GIB, false, 0, 0, 0, true);
        assertEquals(GenerationRuntimeBudget.SizingMode.AUTO, autoEnv.getSizingMode());
        assertEquals(12288, autoEnv.getMaxKvCacheLength(), autoEnv.getSummary());
        assertTrue(autoEnv.getMaxPrefillLength() >= 8192, autoEnv.getSummary());

        // Explicit --max-kv-cache still honors caller intent above the auto cap.
        GenerationRuntimeBudget.RuntimeEnvelope explicitEnv = GenerationRuntimeBudget.plan(
                qwen4, KvCacheStrategy.STATIC, 0, 3, 72L * GIB, false, 0, 65536, 0, true);
        assertEquals(GenerationRuntimeBudget.SizingMode.MANUAL, explicitEnv.getSizingMode());
        assertEquals(65536, explicitEnv.getMaxKvCacheLength(), explicitEnv.getSummary());
    }
}
