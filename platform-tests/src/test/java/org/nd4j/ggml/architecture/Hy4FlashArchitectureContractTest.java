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
package org.nd4j.ggml.architecture;

import org.eclipse.deeplearning4j.llm.generation.ExternalEngramTableStore;
import org.eclipse.deeplearning4j.llm.template.Family;
import org.eclipse.deeplearning4j.llm.template.FamilyChatOptions;
import org.eclipse.deeplearning4j.llm.template.FamilyChatTemplates;
import org.eclipse.deeplearning4j.llm.template.FamilyMessage;
import org.eclipse.deeplearning4j.llm.template.Hy4FlashFamilyChatTemplate;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.ggml.convert.ConversionOptions;
import org.nd4j.ggml.format.GGMLMetadata;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertInstanceOf;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * End-to-end contract tests for Tencent Hy4.1-Flash ({@code hy_v4_flash} / {@code hy4-flash}):
 * <ul>
 *   <li>Architecture registry resolution across aliases ({@code hy_v4_flash}, {@code hy4-flash}, {@code hy4flash}).</li>
 *   <li>Multi-stream Hyper-Connections + hybrid SWA/Sparse MLA + external Engram injection + dense &amp; latent MoE forward pass.</li>
 *   <li>Streaming {@link ExternalEngramTableStore} positioned BF16 reads and rolling-XOR n-gram hash parity.</li>
 *   <li>{@link Hy4FlashFamilyChatTemplate} 2-level ({@code no_think}/{@code high}) and 4-level rendering.</li>
 * </ul>
 */
public class Hy4FlashArchitectureContractTest {

    @Test
    public void registryResolvesHy4FlashAliases() {
        for (String alias : new String[]{"hy_v4_flash", "hy4-flash", "hy4_flash", "hy4flash"}) {
            ModelArchitecture arch = ArchitectureRegistry.getArchitecture(alias);
            assertNotNull(arch, "Registry must resolve " + alias);
            assertInstanceOf(Hy4FlashArchitecture.class, arch);
        }
    }

    @Test
    public void syntheticHy4FlashForwardExecutesWithHyperConnectionsEngramAndHybridMla(@TempDir Path tempDir)
            throws Exception {
        final int vocab = 64;
        final int hidden = 32;
        final int hcMult = 2;
        final int qLora = 16;
        final int kvLora = 16;
        final int ropeDim = 8;
        final int qkHeadDim = 16; // 8 nope + 8 rope
        final int vHeadDim = 8;
        final int heads = 2;
        final int denseFf = 32;
        final int expertFf = 16;
        final int numExperts = 2;
        final int engramHeadDim = 8;
        final int engramHeads = 4; // (ngramSize=3 - 1) * headsPerNgram=2

        Map<String, Object> metaMap = new LinkedHashMap<>();
        metaMap.put("general.architecture", "hy_v4_flash");
        metaMap.put("hy_v4_flash.block_count", 2);
        metaMap.put("hy_v4_flash.leading_dense_block_count", 1);
        metaMap.put("hy_v4_flash.embedding_length", hidden);
        metaMap.put("hy_v4_flash.feed_forward_length", denseFf);
        metaMap.put("hy_v4_flash.vocab_size", vocab);
        metaMap.put("hy_v4_flash.context_length", 128);
        metaMap.put("hy_v4_flash.hyper_connection.count", hcMult);
        metaMap.put("hy_v4_flash.attention.q_lora_rank", qLora);
        metaMap.put("hy_v4_flash.attention.kv_lora_rank", kvLora);
        metaMap.put("hy_v4_flash.attention.key_length_mla", qkHeadDim);
        metaMap.put("hy_v4_flash.attention.value_length_mla", vHeadDim);
        metaMap.put("hy_v4_flash.attention.key_length", kvLora + ropeDim);
        metaMap.put("hy_v4_flash.attention.sliding_window", 32);
        metaMap.put("hy_v4_flash.attention.head_count", new int[]{heads, heads});
        metaMap.put("hy_v4_flash.attention.sliding_window_pattern", new int[]{1, 0});
        metaMap.put("hy_v4_flash.rope.dimension_count", ropeDim);
        metaMap.put("hy_v4_flash.rope.freq_base", 10_000_000.0f);
        metaMap.put("hy_v4_flash.rope.freq_base_swa", 10_000.0f);
        metaMap.put("hy_v4_flash.expert_count", numExperts);
        metaMap.put("hy_v4_flash.expert_used_count", 2);
        metaMap.put("hy_v4_flash.expert_feed_forward_length", expertFf);
        metaMap.put("hy_v4_flash.expert_gating_func", 2);
        metaMap.put("hy_v4_flash.swiglu_clamp_exp", 16.0f);
        metaMap.put("hy_v4_flash.ple.ngram_size", 3);
        metaMap.put("hy_v4_flash.ple.heads_per_ngram", 2);
        metaMap.put("hy_v4_flash.embedding_length_per_layer_input", engramHeadDim);
        metaMap.put("hy_v4_flash.ple.layers", new int[]{1});
        GGMLMetadata metadata = GGMLMetadata.builder()
                .architecture("hy_v4_flash")
                .rawMetadata(metaMap)
                .build();

        Nd4j.getRandom().setSeed(42L);
        Map<String, INDArray> weights = new LinkedHashMap<>();
        weights.put("token_embd.weight", Nd4j.randn(DataType.FLOAT, vocab, hidden).mul(0.1f));
        weights.put("output_norm.weight", Nd4j.ones(DataType.FLOAT, hidden));
        weights.put("output.weight", Nd4j.randn(DataType.FLOAT, vocab, hidden).mul(0.1f));
        weights.put("output_hc_fn.weight", Nd4j.randn(DataType.FLOAT, hcMult, hcMult * hidden).mul(0.05f));

        for (int l = 0; l < 2; l++) {
            String p = "blk." + l;
            weights.put(p + ".hc_attn_fn.weight", Nd4j.randn(DataType.FLOAT, 2 * hcMult, hcMult * hidden).mul(0.05f));
            weights.put(p + ".hc_ffn_fn.weight", Nd4j.randn(DataType.FLOAT, 2 * hcMult, hcMult * hidden).mul(0.05f));
            weights.put(p + ".attn_norm.weight", Nd4j.ones(DataType.FLOAT, hidden));
            weights.put(p + ".attn_q_a.weight", Nd4j.randn(DataType.FLOAT, qLora, hidden).mul(0.1f));
            weights.put(p + ".attn_q_a_norm.weight", Nd4j.ones(DataType.FLOAT, qLora));
            weights.put(p + ".attn_q_b.weight", Nd4j.randn(DataType.FLOAT, heads * qkHeadDim, qLora).mul(0.1f));
            weights.put(p + ".attn_kv_a_mqa.weight", Nd4j.randn(DataType.FLOAT, kvLora + ropeDim, hidden).mul(0.1f));
            weights.put(p + ".attn_kv_a_norm.weight", Nd4j.ones(DataType.FLOAT, kvLora));
            weights.put(p + ".attn_k_b.weight", Nd4j.randn(DataType.FLOAT, heads, kvLora, qkHeadDim - ropeDim).mul(0.1f));
            weights.put(p + ".attn_v_b.weight", Nd4j.randn(DataType.FLOAT, heads, vHeadDim, kvLora).mul(0.1f));
            weights.put(p + ".attn_gproj.weight", Nd4j.randn(DataType.FLOAT, heads * vHeadDim, hidden).mul(0.1f));
            weights.put(p + ".attn_output.weight", Nd4j.randn(DataType.FLOAT, hidden, heads * vHeadDim).mul(0.1f));
            weights.put(p + ".ffn_norm.weight", Nd4j.ones(DataType.FLOAT, hidden));
            if (l == 0) {
                weights.put(p + ".ffn_gate.weight", Nd4j.randn(DataType.FLOAT, denseFf, hidden).mul(0.1f));
                weights.put(p + ".ffn_up.weight", Nd4j.randn(DataType.FLOAT, denseFf, hidden).mul(0.1f));
                weights.put(p + ".ffn_down.weight", Nd4j.randn(DataType.FLOAT, hidden, denseFf).mul(0.1f));
            } else {
                weights.put(p + ".engram_proj.weight",
                        Nd4j.randn(DataType.FLOAT, hcMult * hidden, engramHeads * engramHeadDim).mul(0.05f));
                weights.put(p + ".ffn_gate_inp.weight", Nd4j.randn(DataType.FLOAT, numExperts, hidden).mul(0.1f));
                for (int e = 0; e < numExperts; e++) {
                    weights.put(p + ".ffn_gate." + e + ".weight", Nd4j.randn(DataType.FLOAT, expertFf, hidden).mul(0.1f));
                    weights.put(p + ".ffn_up." + e + ".weight", Nd4j.randn(DataType.FLOAT, expertFf, hidden).mul(0.1f));
                    weights.put(p + ".ffn_down." + e + ".weight", Nd4j.randn(DataType.FLOAT, hidden, expertFf).mul(0.1f));
                }
                weights.put(p + ".ffn_gate_shexp.weight", Nd4j.randn(DataType.FLOAT, expertFf, hidden).mul(0.1f));
                weights.put(p + ".ffn_up_shexp.weight", Nd4j.randn(DataType.FLOAT, expertFf, hidden).mul(0.1f));
                weights.put(p + ".ffn_down_shexp.weight", Nd4j.randn(DataType.FLOAT, hidden, expertFf).mul(0.1f));
            }
        }

        // Write a tiny BF16 external Engram shard on disk and stream rows via ExternalEngramTableStore
        int totalRows = 32;
        Path engramFile = tempDir.resolve("Hy4.1-flash-Engram-BF16.gguf");
        ByteBuffer bf16Bytes = ByteBuffer.allocate(totalRows * engramHeadDim * 2).order(ByteOrder.LITTLE_ENDIAN);
        for (int r = 0; r < totalRows; r++) {
            for (int d = 0; d < engramHeadDim; d++) {
                float val = (r + 1) * 0.01f + d * 0.001f;
                short bf16 = (short) (Float.floatToIntBits(val) >>> 16);
                bf16Bytes.putShort(bf16);
            }
        }
        Files.write(engramFile, bf16Bytes.array());

        ExternalEngramTableStore.HashParams hashParams = new ExternalEngramTableStore.HashParams(
                3, 2, 0L,
                new long[]{1315423911L, 2654435761L, 97531L},
                new long[]{7L, 7L, 7L, 7L},
                new long[]{0L, 7L, 14L, 21L},
                null);

        int[] promptTokens = new int[]{3, 7, 11, 5};
        INDArray streamedEngram;
        try (ExternalEngramTableStore store = new ExternalEngramTableStore(
                engramFile, 0L, totalRows, engramHeadDim, ExternalEngramTableStore.RowEncoding.BF16, 16)) {
            streamedEngram = store.gatherForTokens(hashParams, promptTokens, null, DataType.FLOAT);
            assertArrayEquals(new long[]{1, promptTokens.length, engramHeads * engramHeadDim}, streamedEngram.shape());
            assertTrue(store.getCachedRowCount() > 0 && store.getCachedRowCount() <= 16);
        }

        Hy4FlashArchitecture arch = new Hy4FlashArchitecture();
        SameDiff sd = arch.buildGraph(metadata, weights, ConversionOptions.builder().targetDataType(DataType.FLOAT).build());

        int seqLen = promptTokens.length;
        int maxKv = 16;
        INDArray causalMask = Nd4j.zeros(DataType.FLOAT, 1, 1, seqLen, maxKv);
        for (int i = 0; i < seqLen; i++) {
            for (int j = i + 1; j < maxKv; j++) {
                causalMask.putScalar(new long[]{0, 0, i, j}, -1.0e9f);
            }
        }
        Map<String, INDArray> feed = new LinkedHashMap<>();
        feed.put("input_ids", Nd4j.createFromArray(new long[][]{{3L, 7L, 11L, 5L}}));
        feed.put("position_offset", Nd4j.scalar(DataType.INT64, 0L));
        feed.put("cache_position", Nd4j.scalar(DataType.INT64, 0L));
        feed.put("_causal_mask", causalMask);
        feed.put("past_key_values.0.key", Nd4j.zeros(DataType.FLOAT, 1, maxKv, 1, kvLora + ropeDim));
        feed.put("past_key_values.0.value", Nd4j.zeros(DataType.FLOAT, 1, maxKv, 1, kvLora + ropeDim));
        feed.put("past_key_values.1.key", Nd4j.zeros(DataType.FLOAT, 1, maxKv, 1, kvLora + ropeDim));
        feed.put("past_key_values.1.value", Nd4j.zeros(DataType.FLOAT, 1, maxKv, 1, kvLora + ropeDim));
        feed.put(Hy4FlashArchitecture.ENGRAM_EMBD_INPUT_PREFIX + "1", streamedEngram);

        INDArray logits = sd.outputSingle(feed, "logits");
        assertNotNull(logits);
        assertArrayEquals(new long[]{1, seqLen, vocab}, logits.shape());
        assertEquals(DataType.FLOAT, logits.dataType());
        assertTrue(Nd4j.math().isFinite(logits).all(), "Hy4.1-Flash logits must be finite");
    }

    @Test
    public void hy4FlashChatTemplateHandlesTwoLevelAndFourLevelEfforts() {
        Hy4FlashFamilyChatTemplate official = (Hy4FlashFamilyChatTemplate) FamilyChatTemplates.forFamily(Family.HY4_FLASH);
        assertEquals("no_think", official.normalizeEffort("high", false));
        assertEquals("high", official.normalizeEffort("low", true));
        assertEquals("low", Hy4FlashFamilyChatTemplate.fourLevel().normalizeEffort("low", true));

        String rendered = official.applyForGeneration(
                List.of(FamilyMessage.system("Be concise."), FamilyMessage.user("Hi")),
                FamilyChatOptions.defaults());
        assertTrue(rendered.startsWith(Hy4FlashFamilyChatTemplate.START_HEAD));
        assertTrue(rendered.contains("Be concise."));
        assertTrue(rendered.contains("Hi"));
        assertTrue(rendered.endsWith(Hy4FlashFamilyChatTemplate.THINK_START + "\n"));
    }
}
