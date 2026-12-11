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

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.util.ArrayList;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.stream.Stream;

import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.execution.DynamicShapePlanExecutor;
import org.nd4j.ggml.architecture.ArchitectureConfig;
import org.nd4j.ggml.architecture.ArchitectureRegistry;
import org.nd4j.ggml.architecture.DeepSeek2Architecture;
import org.nd4j.ggml.architecture.GLMArchitecture;
import org.nd4j.ggml.architecture.LLaMAArchitecture;
import org.nd4j.ggml.architecture.ModelArchitecture;
import org.nd4j.ggml.convert.ConversionOptions;
import org.nd4j.ggml.format.GGMLMetadata;
import org.nd4j.linalg.BaseNd4jTestWithBackends;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.impl.transforms.custom.AutoregressiveDecode;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;
import org.nd4j.linalg.indexing.NDArrayIndex;

/**
 * Bundled NextN/MTP predictor support beyond Qwen3.5: DeepSeek-V3/R1 (GGUF architecture
 * {@code deepseek2}, multi-head latent attention + routed MoE) and GLM-4.5/4.6/Air
 * ({@code glm4moe}, grouped-query attention + routed MoE), on the same {@code mtp_*} placeholder ABI
 * that {@link GenerationPipeline#hasBundledMtpGraph(SameDiff)} / {@code prepareBundledMtp} and the native
 * decode loop consume for Qwen3.5.
 *
 * <p>Fixtures are tiny in-memory GGUF metadata plus deterministic synthetic weights (no files, no global
 * RNG state, CPU only). Each family is checked for: the trunk excluding the predictor layer
 * ({@code block_count - nextn_predict_layers}); the {@code mtp_*} graph being built so
 * {@code hasBundledMtpGraph} is true; the predictor forward yielding finite vocab-size logits with the
 * contract invariants of the family (post-norm carry, head selection, K/V geometry); a missing NextN or
 * predictor-block tensor failing with the tensor's name; and the Qwen3.5 predictor keeping its ABI after
 * being generalized into a per-family strategy.</p>
 */
@DisplayName("Bundled NextN/MTP predictor families (DeepSeek-V3, GLM-4.5) and Qwen3.5 regression")
public class TestMtpFamilyArchitectures {

    // ---- shared fixture dimensions -----------------------------------------------------------
    private static final int HIDDEN = 8;
    private static final int VOCAB = 16;
    private static final int TRUNK_LAYERS = 2;
    private static final int LEADING_DENSE = 1;
    private static final int HEADS = 2;
    private static final int DENSE_FF = 12;
    private static final int EXPERTS = 4;
    private static final int EXPERTS_USED = 2;
    private static final int EXPERT_FF = 6;
    private static final int SEQ = 3;
    private static final long MAX_KV = SEQ + 5L;

    // ---- DeepSeek-V3 latent-attention geometry -----------------------------------------------
    private static final int Q_LORA = 4;
    private static final int KV_LORA = 4;
    private static final int NOPE = 2;
    private static final int ROPE = 4;
    private static final int QK = NOPE + ROPE;
    private static final int VALUE = 3;
    /** One KV head of width kv_lora_rank + rope dims after latent absorption. */
    private static final int CACHE_WIDTH = KV_LORA + ROPE;

    // ---- GLM-4.5 grouped-query geometry ------------------------------------------------------
    private static final int GLM_KV_HEADS = 1;
    private static final int GLM_HEAD_DIM = 4;
    private static final int GLM_ROPE = 2;

    // ---- Qwen3.5 regression geometry (mirrors TestMtpPredictorContract) ----------------------
    private static final int QWEN_HIDDEN = 8;
    private static final int QWEN_INTERMEDIATE = 16;
    private static final int QWEN_VOCAB = 32;
    private static final int QWEN_HEADS = 2;
    private static final int QWEN_KV_HEADS = 2;
    private static final int QWEN_HEAD_DIM = 4;

    private static final String[] MTP_OUTPUTS = {
            "mtp_logits", "mtp_hidden_states", "mtp_key_states", "mtp_value_states"};

    // ========================================================================
    // Deterministic synthetic weights
    // ========================================================================

    /** Pseudo-random tensors with a distinct phase per tensor: no global RNG, identical on every run. */
    private static final class Weights {
        private final Map<String, INDArray> tensors = new HashMap<>();
        private int phase = 1;

        INDArray random(double amplitude, long... shape) {
            long count = 1;
            for (long dim : shape) {
                count *= dim;
            }
            float[] data = new float[(int) count];
            int tensorPhase = phase++;
            for (int i = 0; i < data.length; i++) {
                data[i] = (float) (amplitude * Math.sin(0.61 * i + 2.17 * tensorPhase
                        + 0.3 * Math.cos(1.7 * i * tensorPhase)));
            }
            return Nd4j.createFromArray(data).reshape(shape);
        }

        void put(String name, INDArray tensor) {
            tensors.put(name, tensor);
        }

        /** Projection / expert / embedding tensor. */
        void proj(String name, long... shape) {
            put(name, random(0.35, shape));
        }

        void bias(String name, long size) {
            put(name, random(0.1, size));
        }

        /** RMSNorm gamma near one. */
        void norm(String name, long size) {
            float[] data = new float[(int) size];
            int tensorPhase = phase++;
            for (int i = 0; i < data.length; i++) {
                data[i] = (float) (1.0 + 0.1 * Math.sin(1.3 * i + tensorPhase));
            }
            put(name, Nd4j.createFromArray(data));
        }

        Map<String, INDArray> build() {
            return tensors;
        }
    }

    private static void putDenseFfn(Weights w, String prefix) {
        w.proj(prefix + ".ffn_gate.weight", DENSE_FF, HIDDEN);
        w.proj(prefix + ".ffn_up.weight", DENSE_FF, HIDDEN);
        w.proj(prefix + ".ffn_down.weight", HIDDEN, DENSE_FF);
    }

    /** Routed experts (stacked, row-major [experts, out, in]), correction bias, router, one shared expert. */
    private static void putRoutedFfn(Weights w, String prefix) {
        w.proj(prefix + ".ffn_gate_inp.weight", EXPERTS, HIDDEN);
        w.bias(prefix + ".exp_probs_b.bias", EXPERTS);
        w.proj(prefix + ".ffn_gate_exps.weight", EXPERTS, EXPERT_FF, HIDDEN);
        w.proj(prefix + ".ffn_up_exps.weight", EXPERTS, EXPERT_FF, HIDDEN);
        w.proj(prefix + ".ffn_down_exps.weight", EXPERTS, HIDDEN, EXPERT_FF);
        w.proj(prefix + ".ffn_gate_shexp.weight", EXPERT_FF, HIDDEN);
        w.proj(prefix + ".ffn_up_shexp.weight", EXPERT_FF, HIDDEN);
        w.proj(prefix + ".ffn_down_shexp.weight", HIDDEN, EXPERT_FF);
    }

    /**
     * blk.N.nextn.* payload. {@code eh_proj} is {@code [hidden, 2*hidden]} (concat(enorm(embed),
     * hnorm(target)) @ W^T); the optional shared head / norm / embedding are shipped only when asked.
     */
    private static void putNextn(Weights w, String prefix, boolean shipsOptionalTensors) {
        String nextn = prefix + ".nextn";
        w.proj(nextn + ".eh_proj.weight", HIDDEN, 2L * HIDDEN);
        w.norm(nextn + ".enorm.weight", HIDDEN);
        w.norm(nextn + ".hnorm.weight", HIDDEN);
        if (shipsOptionalTensors) {
            w.norm(nextn + ".shared_head_norm.weight", HIDDEN);
            w.proj(nextn + ".shared_head_head.weight", VOCAB, HIDDEN);
            w.proj(nextn + ".embed_tokens.weight", VOCAB, HIDDEN);
        }
    }

    // ========================================================================
    // DeepSeek-V3 ("deepseek2") fixture
    // ========================================================================

    private static GGMLMetadata deepSeekMetadata(boolean withPredictor, boolean legacyKeyLengths) {
        Map<String, Object> raw = new HashMap<>();
        if (withPredictor) {
            raw.put("deepseek2.nextn_predict_layers", 1);
        }
        raw.put("deepseek2.attention.kv_lora_rank", KV_LORA);
        raw.put("deepseek2.attention.q_lora_rank", Q_LORA);
        if (!legacyKeyLengths) {
            raw.put("deepseek2.attention.key_length_mla", QK);
            raw.put("deepseek2.attention.value_length_mla", VALUE);
        }
        raw.put("deepseek2.expert_feed_forward_length", EXPERT_FF);
        raw.put("deepseek2.expert_shared_count", 1);
        raw.put("deepseek2.leading_dense_block_count", LEADING_DENSE);
        raw.put("deepseek2.expert_weights_norm", true);
        raw.put("deepseek2.expert_weights_scale", 2.5f);
        raw.put("deepseek2.expert_gating_func", ArchitectureConfig.EXPERT_GATING_SIGMOID);
        raw.put("deepseek2.expert_group_count", 2);
        raw.put("deepseek2.expert_group_used_count", 1);
        raw.put("deepseek2.rope.scaling.type", "yarn");
        raw.put("deepseek2.rope.scaling.factor", 4.0f);
        raw.put("deepseek2.rope.scaling.original_context_length", 8);
        raw.put("deepseek2.rope.scaling.yarn_log_multiplier", 0.1f);
        GGMLMetadata.GGMLMetadataBuilder builder = GGMLMetadata.builder()
                .architecture("deepseek2")
                .numLayers(TRUNK_LAYERS + (withPredictor ? 1 : 0))
                .hiddenSize(HIDDEN)
                .intermediateSize(DENSE_FF)
                .numAttentionHeads(HEADS)
                .numKVHeads(1)
                .contextLength(32)
                .vocabSize(VOCAB)
                .layerNormEpsilon(1e-6f)
                .ropeFreqBase(10000.0f)
                .ropeDimensionCount(ROPE)
                .expertCount(EXPERTS)
                .expertUsedCount(EXPERTS_USED)
                .rawMetadata(raw);
        if (legacyKeyLengths) {
            builder.attentionKeyLength(QK).attentionValueLength(VALUE);
        }
        return builder.build();
    }

    /**
     * GGUF-layout DeepSeek-V3 tensors. {@code attn_k_b} is row-major {@code [heads, kv_lora, nope]} and
     * {@code attn_v_b} {@code [heads, value, kv_lora]} (llama.cpp deepseek2.cpp); the unsplit legacy
     * {@code attn_kv_b} {@code [heads * (nope + value), kv_lora]} carries the SAME numbers, so both
     * spellings of one model must produce identical logits.
     */
    private static Map<String, INDArray> deepSeekWeights(boolean withPredictor, boolean unsplitKvB) {
        Weights w = new Weights();
        w.proj("token_embd.weight", VOCAB, HIDDEN);
        w.norm("output_norm.weight", HIDDEN);
        w.proj("output.weight", VOCAB, HIDDEN);
        int layers = TRUNK_LAYERS + (withPredictor ? 1 : 0);
        for (int layer = 0; layer < layers; layer++) {
            String prefix = "blk." + layer;
            w.norm(prefix + ".attn_norm.weight", HIDDEN);
            w.proj(prefix + ".attn_q_a.weight", Q_LORA, HIDDEN);
            w.norm(prefix + ".attn_q_a_norm.weight", Q_LORA);
            w.proj(prefix + ".attn_q_b.weight", (long) HEADS * QK, Q_LORA);
            w.proj(prefix + ".attn_kv_a_mqa.weight", KV_LORA + ROPE, HIDDEN);
            w.norm(prefix + ".attn_kv_a_norm.weight", KV_LORA);
            INDArray kvB = w.random(0.35, (long) HEADS * (NOPE + VALUE), KV_LORA);
            if (unsplitKvB) {
                w.put(prefix + ".attn_kv_b.weight", kvB);
            } else {
                INDArray[] split = splitKvB(kvB);
                w.put(prefix + ".attn_k_b.weight", split[0]);
                w.put(prefix + ".attn_v_b.weight", split[1]);
            }
            w.proj(prefix + ".attn_output.weight", HIDDEN, (long) HEADS * VALUE);
            w.norm(prefix + ".ffn_norm.weight", HIDDEN);
            if (layer < LEADING_DENSE) {
                putDenseFfn(w, prefix);
            } else {
                putRoutedFfn(w, prefix);
            }
        }
        if (withPredictor) {
            putNextn(w, "blk." + TRUNK_LAYERS, true);
        }
        return w.build();
    }

    /** k_b[h][r][n] = kv_b[h*(nope+value)+n][r];  v_b[h][v][r] = kv_b[h*(nope+value)+nope+v][r]. */
    private static INDArray[] splitKvB(INDArray kvB) {
        float[][][] keyUp = new float[HEADS][KV_LORA][NOPE];
        float[][][] valueUp = new float[HEADS][VALUE][KV_LORA];
        for (int h = 0; h < HEADS; h++) {
            for (int r = 0; r < KV_LORA; r++) {
                for (int n = 0; n < NOPE; n++) {
                    keyUp[h][r][n] = kvB.getFloat(h * (NOPE + VALUE) + n, r);
                }
            }
            for (int v = 0; v < VALUE; v++) {
                for (int r = 0; r < KV_LORA; r++) {
                    valueUp[h][v][r] = kvB.getFloat(h * (NOPE + VALUE) + NOPE + v, r);
                }
            }
        }
        return new INDArray[] {Nd4j.createFromArray(keyUp), Nd4j.createFromArray(valueUp)};
    }

    // ========================================================================
    // GLM-4.5 ("glm4moe") fixture
    // ========================================================================

    private static GGMLMetadata glmMetadata(String architecture, boolean withPredictor) {
        Map<String, Object> raw = new HashMap<>();
        if (withPredictor) {
            raw.put(architecture + ".nextn_predict_layers", 1);
        }
        raw.put(architecture + ".expert_feed_forward_length", EXPERT_FF);
        raw.put(architecture + ".expert_shared_count", 1);
        raw.put(architecture + ".leading_dense_block_count", LEADING_DENSE);
        raw.put(architecture + ".expert_weights_norm", true);
        raw.put(architecture + ".expert_weights_scale", 1.8f);
        return GGMLMetadata.builder()
                .architecture(architecture)
                .numLayers(TRUNK_LAYERS + (withPredictor ? 1 : 0))
                .hiddenSize(HIDDEN)
                .intermediateSize(DENSE_FF)
                .numAttentionHeads(HEADS)
                .numKVHeads(GLM_KV_HEADS)
                .contextLength(32)
                .vocabSize(VOCAB)
                .layerNormEpsilon(1e-5f)
                .ropeFreqBase(10000.0f)
                .ropeDimensionCount(GLM_ROPE)
                .attentionKeyLength(GLM_HEAD_DIM)
                .expertCount(EXPERTS)
                .expertUsedCount(EXPERTS_USED)
                .rawMetadata(raw)
                .build();
    }

    /** GLM-4.5 tensors: QKV bias, per-head Q/K norm, post_attention_norm; tied head; no shared-head norm. */
    private static Map<String, INDArray> glmWeights(boolean withPredictor) {
        Weights w = new Weights();
        w.proj("token_embd.weight", VOCAB, HIDDEN);
        w.norm("output_norm.weight", HIDDEN);
        int layers = TRUNK_LAYERS + (withPredictor ? 1 : 0);
        for (int layer = 0; layer < layers; layer++) {
            String prefix = "blk." + layer;
            w.norm(prefix + ".attn_norm.weight", HIDDEN);
            w.proj(prefix + ".attn_q.weight", (long) HEADS * GLM_HEAD_DIM, HIDDEN);
            w.bias(prefix + ".attn_q.bias", (long) HEADS * GLM_HEAD_DIM);
            w.proj(prefix + ".attn_k.weight", (long) GLM_KV_HEADS * GLM_HEAD_DIM, HIDDEN);
            w.bias(prefix + ".attn_k.bias", (long) GLM_KV_HEADS * GLM_HEAD_DIM);
            w.proj(prefix + ".attn_v.weight", (long) GLM_KV_HEADS * GLM_HEAD_DIM, HIDDEN);
            w.bias(prefix + ".attn_v.bias", (long) GLM_KV_HEADS * GLM_HEAD_DIM);
            w.norm(prefix + ".attn_q_norm.weight", GLM_HEAD_DIM);
            w.norm(prefix + ".attn_k_norm.weight", GLM_HEAD_DIM);
            w.proj(prefix + ".attn_output.weight", HIDDEN, (long) HEADS * GLM_HEAD_DIM);
            w.norm(prefix + ".post_attention_norm.weight", HIDDEN);
            if (layer < LEADING_DENSE) {
                putDenseFfn(w, prefix);
            } else {
                putRoutedFfn(w, prefix);
            }
        }
        if (withPredictor) {
            putNextn(w, "blk." + TRUNK_LAYERS, false);
        }
        return w.build();
    }

    // ========================================================================
    // Qwen3.5 regression fixture (same shapes as TestMtpPredictorContract)
    // ========================================================================

    private static LLaMAArchitecture qwenArchitecture() {
        return new LLaMAArchitecture() {
            @Override
            public ArchitectureConfig getConfig(GGMLMetadata metadata) {
                return ArchitectureConfig.builder()
                        .numLayers(1)
                        .numMtpLayers(1)
                        .hiddenSize(QWEN_HIDDEN)
                        .intermediateSize(QWEN_INTERMEDIATE)
                        .numAttentionHeads(QWEN_HEADS)
                        .numKVHeads(QWEN_KV_HEADS)
                        .vocabSize(QWEN_VOCAB)
                        .contextLength(16)
                        .headDim(QWEN_HEAD_DIM)
                        .build();
            }
        };
    }

    /** Qwen3.5 layout: plain trunk layer 0, gated-attention predictor block at blk.1, dense SwiGLU FFNs. */
    private static Map<String, INDArray> qwenWeights() {
        Weights w = new Weights();
        w.proj("token_embd.weight", QWEN_VOCAB, QWEN_HIDDEN);
        w.norm("output_norm.weight", QWEN_HIDDEN);
        putQwenBlock(w, "blk.0", QWEN_HEADS * QWEN_HEAD_DIM);
        // The bundled predictor mirrors the real Qwen3.5 layout: GATED attention, attn_q = Q + gate.
        putQwenBlock(w, "blk.1", 2 * QWEN_HEADS * QWEN_HEAD_DIM);
        String nextn = "blk.1.nextn";
        w.proj(nextn + ".eh_proj.weight", QWEN_HIDDEN, 2L * QWEN_HIDDEN);
        w.norm(nextn + ".enorm.weight", QWEN_HIDDEN);
        w.norm(nextn + ".hnorm.weight", QWEN_HIDDEN);
        w.norm(nextn + ".shared_head_norm.weight", QWEN_HIDDEN);
        return w.build();
    }

    private static void putQwenBlock(Weights w, String prefix, long queryOut) {
        w.norm(prefix + ".attn_norm.weight", QWEN_HIDDEN);
        w.proj(prefix + ".attn_q.weight", queryOut, QWEN_HIDDEN);
        w.proj(prefix + ".attn_k.weight", (long) QWEN_KV_HEADS * QWEN_HEAD_DIM, QWEN_HIDDEN);
        w.proj(prefix + ".attn_v.weight", (long) QWEN_KV_HEADS * QWEN_HEAD_DIM, QWEN_HIDDEN);
        w.proj(prefix + ".attn_output.weight", QWEN_HIDDEN, (long) QWEN_HEADS * QWEN_HEAD_DIM);
        w.norm(prefix + ".attn_q_norm.weight", QWEN_HEAD_DIM);
        w.norm(prefix + ".attn_k_norm.weight", QWEN_HEAD_DIM);
        w.proj(prefix + ".ffn_gate.weight", QWEN_INTERMEDIATE, QWEN_HIDDEN);
        w.proj(prefix + ".ffn_up.weight", QWEN_INTERMEDIATE, QWEN_HIDDEN);
        w.proj(prefix + ".ffn_down.weight", QWEN_HIDDEN, QWEN_INTERMEDIATE);
        w.norm(prefix + ".ffn_norm.weight", QWEN_HIDDEN);
    }

    // ========================================================================
    // Graph construction and execution helpers
    // ========================================================================

    private static ConversionOptions options() {
        return ConversionOptions.builder().targetDataType(DataType.FLOAT).build();
    }

    private static SameDiff buildDeepSeek(boolean withPredictor, boolean unsplitKvB) {
        return new DeepSeek2Architecture().buildGraph(
                deepSeekMetadata(withPredictor, false), deepSeekWeights(withPredictor, unsplitKvB), options());
    }

    private static SameDiff buildGlm(boolean withPredictor) {
        return new GLMArchitecture().buildGraph(
                glmMetadata("glm4moe", withPredictor), glmWeights(withPredictor), options());
    }

    private static SameDiff buildQwen() {
        return qwenArchitecture().buildGraph(
                GGMLMetadata.builder().architecture("llama").build(), qwenWeights(),
                ConversionOptions.builder().targetDataType(DataType.FLOAT).lastPositionLogitsOnly(true).build());
    }

    private static INDArray targetHidden(int hidden, double offset) {
        float[] data = new float[SEQ * hidden];
        for (int i = 0; i < data.length; i++) {
            data[i] = (float) (0.8 * Math.sin(0.43 * i + offset));
        }
        return Nd4j.createFromArray(data).reshape(1, SEQ, hidden);
    }

    /** Placeholders of the isolated predictor branch in the production prefill configuration. */
    private static Map<String, INDArray> mtpPlaceholders(int hidden, INDArray targetHiddenStates, long[] ids) {
        Map<String, INDArray> placeholders = new HashMap<>();
        placeholders.put("mtp_input_ids", Nd4j.createFromArray(new long[][] {ids}));
        placeholders.put("mtp_target_hidden_states", targetHiddenStates);
        placeholders.put("mtp_position_offset", Nd4j.scalar(DataType.INT64, 0L));
        placeholders.put("mtp_cache_position", Nd4j.scalar(DataType.INT64, 0L));
        placeholders.put("mtp_causal_mask", DecoderInputBuilder.buildInGraphCausalMask(SEQ, MAX_KV, DataType.FLOAT));
        placeholders.put("mtp_past_key_values.0.key", Nd4j.empty(DataType.FLOAT));
        placeholders.put("mtp_past_key_values.0.value", Nd4j.empty(DataType.FLOAT));
        return placeholders;
    }

    private static Map<String, INDArray> runMtp(SameDiff sd, int hidden, double hiddenOffset, long[] ids) {
        return sd.output(mtpPlaceholders(hidden, targetHidden(hidden, hiddenOffset), ids), MTP_OUTPUTS);
    }

    /** Placeholders of the target trunk in the production prefill configuration (empty KV caches). */
    private static Map<String, INDArray> trunkPlaceholders(int layers) {
        Map<String, INDArray> placeholders = new HashMap<>();
        placeholders.put("input_ids", Nd4j.createFromArray(new long[][] {{3L, 7L, 11L}}));
        placeholders.put("position_offset", Nd4j.scalar(DataType.INT64, 0L));
        placeholders.put("cache_position", Nd4j.scalar(DataType.INT64, 0L));
        placeholders.put("actual_sequence_length", Nd4j.scalar(DataType.INT64, (long) SEQ));
        placeholders.put("_causal_mask", DecoderInputBuilder.buildInGraphCausalMask(SEQ, MAX_KV, DataType.FLOAT));
        for (int layer = 0; layer < layers; layer++) {
            placeholders.put("past_key_values." + layer + ".key", Nd4j.empty(DataType.FLOAT));
            placeholders.put("past_key_values." + layer + ".value", Nd4j.empty(DataType.FLOAT));
        }
        return placeholders;
    }

    private static void assertFinite(String name, INDArray array) {
        double[] values = array.dup('c').data().asDouble();
        double magnitude = 0.0;
        for (int i = 0; i < values.length; i++) {
            assertTrue(Double.isFinite(values[i]), name + "[" + i + "] is not finite: " + values[i]);
            magnitude += Math.abs(values[i]);
        }
        assertTrue(magnitude > 0.0, name + " is identically zero");
    }

    private static double maxAbsDiff(INDArray a, INDArray b) {
        assertArrayEquals(a.shape(), b.shape(), "shape mismatch");
        return a.sub(b).amaxNumber().doubleValue();
    }

    private static void assertBuildFailsNaming(ModelArchitecture architecture, GGMLMetadata metadata,
            Map<String, INDArray> weights, String missingTensor) {
        IllegalStateException failure = assertThrows(IllegalStateException.class,
                () -> architecture.buildGraph(metadata, weights, options()),
                "a graph without " + missingTensor + " must not build");
        assertNotNull(failure.getMessage(), "failure for " + missingTensor + " carries no message");
        assertTrue(failure.getMessage().contains(missingTensor),
                "failure for missing '" + missingTensor + "' must name it, got: " + failure.getMessage());
    }

    // ========================================================================
    // DeepSeek-V3
    // ========================================================================

    @Test
    @DisplayName("deepseek2: trunk excludes the NextN layer; MLA / MoE / YaRN hparams are read")
    void deepSeekTrunkExcludesPredictorLayer() {
        GGMLMetadata metadata = deepSeekMetadata(true, false);
        ArchitectureConfig config = new DeepSeek2Architecture().getConfig(metadata);

        assertEquals(TRUNK_LAYERS + 1, metadata.getNumLayers(), "block_count includes the predictor");
        assertEquals(TRUNK_LAYERS, config.getNumLayers(), "trunk = block_count - nextn_predict_layers");
        assertEquals(1, config.getNumMtpLayers());
        assertEquals(1, config.getNumKVHeads(), "absorbed latent attention is MQA");
        assertEquals(QK, config.getHeadDimension());
        assertEquals(KV_LORA, config.getKvLoraRank());
        assertEquals(Q_LORA, config.getQueryLoraRank());
        assertEquals(QK, config.getKeyLengthMla());
        assertEquals(VALUE, config.getValueLengthMla());
        assertEquals(ROPE, config.getRopeDimensionCount());
        assertEquals(1, config.getRopeType(), "deepseek2 rotates adjacent pairs (ggml NORM)");
        assertEquals(EXPERTS, config.getNumExperts());
        assertEquals(EXPERTS_USED, config.getNumExpertsPerToken());
        assertEquals(1, config.getNumSharedExperts());
        assertEquals(LEADING_DENSE, config.getLeadingDenseBlockCount());
        assertTrue(config.isExpertWeightsNorm());
        assertEquals(2.5f, config.getExpertWeightsScale(), 0.0f);
        assertEquals(ArchitectureConfig.EXPERT_GATING_SIGMOID, config.getExpertGatingFunc());
        assertEquals(2, config.getExpertGroupCount());
        assertEquals(1, config.getExpertGroupUsedCount());
        assertEquals(4.0f, config.getRopeScalingFactor(), 0.0f);
        assertEquals(8, config.getRopeOriginalContextLength());
        assertEquals(0.1f, config.getRopeYarnLogMultiplier(), 0.0f);

        ModelArchitecture detected = ArchitectureRegistry.detectArchitecture(metadata);
        assertTrue(detected instanceof DeepSeek2Architecture,
                "deepseek2 GGUF must resolve to DeepSeek2Architecture, got " + detected.getClass());
        assertTrue(ArchitectureRegistry.getArchitecture("deepseek_v3") instanceof DeepSeek2Architecture);
        assertEquals("llama", ArchitectureRegistry.getArchitecture("deepseek").getName(),
                "the legacy 'deepseek' arch must keep resolving to the LLaMA decoder");
    }

    @Test
    @DisplayName("deepseek2: GGUFs without key_length_mla fall back to attention.key_length / value_length")
    void deepSeekLegacyKeyLengthKeys() {
        ArchitectureConfig config = new DeepSeek2Architecture().getConfig(deepSeekMetadata(true, true));
        assertEquals(QK, config.getKeyLengthMla());
        assertEquals(VALUE, config.getValueLengthMla());
        assertEquals(QK, config.getHeadDimension());
    }

    @Test
    @DisplayName("deepseek2: a GGUF without NextN builds a trunk-only graph (no mtp_* ABI)")
    void deepSeekWithoutNextnHasNoMtpGraph() {
        GGMLMetadata metadata = deepSeekMetadata(false, false);
        ArchitectureConfig config = new DeepSeek2Architecture().getConfig(metadata);
        assertEquals(TRUNK_LAYERS, config.getNumLayers());
        assertEquals(0, config.getNumMtpLayers());

        SameDiff sd = buildDeepSeek(false, false);
        assertFalse(GenerationPipeline.hasBundledMtpGraph(sd));
        assertFalse(sd.hasVariable("target_hidden_states"));
        assertFalse(sd.hasVariable("mtp_logits"));
    }

    @Test
    @DisplayName("deepseek2: mtp_* graph is built, hasBundledMtpGraph is true, caches are the absorbed latent")
    void deepSeekBuildsBundledMtpGraph() {
        SameDiff sd = buildDeepSeek(true, false);

        assertTrue(GenerationPipeline.hasBundledMtpGraph(sd));
        for (int layer = 0; layer < TRUNK_LAYERS; layer++) {
            assertTrue(sd.hasVariable("past_key_values." + layer + ".key"), "trunk layer " + layer + " K cache");
            assertTrue(sd.hasVariable("past_key_values." + layer + ".value"), "trunk layer " + layer + " V cache");
        }
        assertFalse(sd.hasVariable("past_key_values." + TRUNK_LAYERS + ".key"),
                "the NextN layer is not a trunk layer: it has no trunk KV placeholder");
        assertArrayEquals(new long[] {-1, -1, 1, CACHE_WIDTH}, sd.getVariable("past_key_values.0.key").getShape());
        assertArrayEquals(new long[] {-1, -1, 1, CACHE_WIDTH}, sd.getVariable("past_key_values.0.value").getShape());
        assertArrayEquals(new long[] {-1, -1, 1, CACHE_WIDTH},
                sd.getVariable("mtp_past_key_values.0.key").getShape());
        assertArrayEquals(new long[] {-1, -1, 1, CACHE_WIDTH},
                sd.getVariable("mtp_past_key_values.0.value").getShape());
        for (String name : new String[] {
                "mtp_input_ids", "mtp_target_hidden_states", "mtp_position_offset", "mtp_cache_position",
                "mtp_causal_mask", "mtp_key_states", "mtp_value_states", "mtp_hidden_states", "mtp_logits",
                "target_hidden_states", "k_rope_" + TRUNK_LAYERS, "v_heads_" + TRUNK_LAYERS}) {
            assertTrue(sd.hasVariable(name), "missing ABI variable " + name);
        }
        assertTrue(sd.hasVariable("model.layers.0.self_attn.k_up_proj.weight"),
                "the trunk runs latent attention with the split up-projections");
        assertTrue(sd.hasVariable("mtp.shared_head.head.weight"),
                "a shipped nextn.shared_head_head is the predictor's head");
        assertTrue(sd.hasVariable("mtp.embed_tokens.weight"),
                "a shipped nextn.embed_tokens is the predictor's embedding");
    }

    @Test
    @DisplayName("deepseek2: predictor forward yields finite vocab-size logits and the latent K/V invariants")
    void deepSeekPredictorForward() {
        SameDiff sd = buildDeepSeek(true, false);
        long[] ids = {1L, 5L, 9L};
        Map<String, INDArray> out = runMtp(sd, HIDDEN, 0.0, ids);

        INDArray logits = out.get("mtp_logits");
        INDArray hidden = out.get("mtp_hidden_states");
        INDArray keys = out.get("mtp_key_states");
        INDArray values = out.get("mtp_value_states");
        assertArrayEquals(new long[] {1, SEQ, VOCAB}, logits.shape(), "logits are vocab-sized");
        assertArrayEquals(new long[] {1, SEQ, HIDDEN}, hidden.shape());
        assertArrayEquals(new long[] {1, SEQ, 1, CACHE_WIDTH}, keys.shape());
        assertArrayEquals(new long[] {1, SEQ, 1, CACHE_WIDTH}, values.shape());
        assertFinite("mtp_logits", logits);
        assertFinite("mtp_hidden_states", hidden);
        assertFinite("mtp_key_states", keys);

        // The predictor head is nextn.shared_head_head applied to the POST-norm carry.
        INDArray head = deepSeekWeights(true, false).get("blk." + TRUNK_LAYERS + ".nextn.shared_head_head.weight");
        INDArray expected = hidden.reshape(SEQ, HIDDEN).mmul(head.transpose());
        assertTrue(maxAbsDiff(logits.reshape(SEQ, VOCAB), expected) < 1e-4,
                "mtp_logits must equal mtp_hidden_states @ shared_head_head^T");

        // V is the latent zero-padded to the key width, K = [latent, rotary key].
        INDArray keyLatent = keys.get(NDArrayIndex.all(), NDArrayIndex.all(), NDArrayIndex.all(),
                NDArrayIndex.interval(0, KV_LORA));
        INDArray valueLatent = values.get(NDArrayIndex.all(), NDArrayIndex.all(), NDArrayIndex.all(),
                NDArrayIndex.interval(0, KV_LORA));
        INDArray valuePadding = values.get(NDArrayIndex.all(), NDArrayIndex.all(), NDArrayIndex.all(),
                NDArrayIndex.interval(KV_LORA, CACHE_WIDTH));
        assertEquals(0.0, maxAbsDiff(keyLatent, valueLatent), 0.0, "K and V share the latent");
        assertEquals(0.0, valuePadding.amaxNumber().doubleValue(), 0.0, "V padding columns are zero");

        // The predictor consumes both inputs: target hidden state and token ids change the logits.
        INDArray otherHidden = runMtp(sd, HIDDEN, 1.7, ids).get("mtp_logits");
        assertTrue(maxAbsDiff(logits, otherHidden) > 1e-6, "mtp_logits ignores mtp_target_hidden_states");
        INDArray otherIds = runMtp(sd, HIDDEN, 0.0, new long[] {2L, 6L, 10L}).get("mtp_logits");
        assertTrue(maxAbsDiff(logits, otherIds) > 1e-6, "mtp_logits ignores mtp_input_ids");
    }

    @Test
    @DisplayName("deepseek2: trunk forward (dense layer, routed-MoE layer, latent attention) is finite")
    void deepSeekTrunkForward() {
        SameDiff sd = buildDeepSeek(true, false);
        Map<String, INDArray> out = sd.output(trunkPlaceholders(TRUNK_LAYERS),
                "lm_logits", "target_hidden_states", "k_rope_0", "v_heads_0", "k_rope_1", "v_heads_1");
        assertArrayEquals(new long[] {1, SEQ, VOCAB}, out.get("lm_logits").shape());
        assertArrayEquals(new long[] {1, SEQ, HIDDEN}, out.get("target_hidden_states").shape());
        assertArrayEquals(new long[] {1, SEQ, 1, CACHE_WIDTH}, out.get("k_rope_0").shape());
        assertArrayEquals(new long[] {1, SEQ, 1, CACHE_WIDTH}, out.get("v_heads_1").shape());
        assertFinite("lm_logits", out.get("lm_logits"));
        assertFinite("target_hidden_states", out.get("target_hidden_states"));
    }

    @Test
    @DisplayName("deepseek2: unsplit attn_kv_b and split attn_k_b/attn_v_b describe the same model")
    void deepSeekUnsplitKvBMatchesSplit() {
        Map<String, INDArray> split = buildDeepSeek(true, false).output(trunkPlaceholders(TRUNK_LAYERS),
                "lm_logits");
        Map<String, INDArray> unsplit = buildDeepSeek(true, true).output(trunkPlaceholders(TRUNK_LAYERS),
                "lm_logits");
        assertTrue(maxAbsDiff(split.get("lm_logits"), unsplit.get("lm_logits")) < 1e-5,
                "legacy attn_kv_b must be split exactly like attn_k_b / attn_v_b");

        Map<String, INDArray> splitMtp = runMtp(buildDeepSeek(true, false), HIDDEN, 0.0, new long[] {1L, 5L, 9L});
        Map<String, INDArray> unsplitMtp = runMtp(buildDeepSeek(true, true), HIDDEN, 0.0, new long[] {1L, 5L, 9L});
        assertTrue(maxAbsDiff(splitMtp.get("mtp_logits"), unsplitMtp.get("mtp_logits")) < 1e-5);
    }

    @Test
    @DisplayName("deepseek2: a missing NextN or predictor-block tensor throws naming that tensor")
    void deepSeekMissingTensorsAreNamed() {
        String predictor = "blk." + TRUNK_LAYERS;
        String[] required = {
                predictor + ".nextn.eh_proj.weight",
                predictor + ".nextn.enorm.weight",
                predictor + ".nextn.hnorm.weight",
                predictor + ".attn_norm.weight",
                predictor + ".attn_q_a.weight",
                predictor + ".attn_q_b.weight",
                predictor + ".attn_kv_a_mqa.weight",
                predictor + ".attn_kv_a_norm.weight",
                predictor + ".attn_output.weight",
                predictor + ".attn_k_b.weight",
                predictor + ".ffn_norm.weight",
                predictor + ".ffn_gate_inp.weight",
                predictor + ".ffn_down_exps.weight",
                predictor + ".ffn_gate_shexp.weight"};
        for (String tensor : required) {
            Map<String, INDArray> weights = deepSeekWeights(true, false);
            assertNotNull(weights.remove(tensor), "fixture must ship " + tensor);
            assertBuildFailsNaming(new DeepSeek2Architecture(), deepSeekMetadata(true, false), weights, tensor);
        }
        // shared_head_norm falls back to the trunk output_norm (llama.cpp graph_mtp), so it is optional ...
        Map<String, INDArray> fallback = deepSeekWeights(true, false);
        fallback.remove(predictor + ".nextn.shared_head_norm.weight");
        assertTrue(GenerationPipeline.hasBundledMtpGraph(new DeepSeek2Architecture().buildGraph(
                deepSeekMetadata(true, false), fallback, options())));
        // ... and a trunk tensor is named by the trunk's own check.
        Map<String, INDArray> trunk = deepSeekWeights(true, false);
        trunk.remove("blk.0.attn_kv_a_mqa.weight");
        assertBuildFailsNaming(new DeepSeek2Architecture(), deepSeekMetadata(true, false), trunk,
                "blk.0.attn_kv_a_mqa.weight");
    }

    @Test
    @DisplayName("deepseek2: a block-packed expert stack is rejected by name, not approximated")
    void deepSeekBlockPackedExpertsRejected() {
        Map<String, INDArray> weights = deepSeekWeights(true, false);
        weights.put("blk.1.ffn_down_exps.weight.__q__", Nd4j.createFromArray(new long[] {12L, 8L, 6L}));
        assertBuildFailsNaming(new DeepSeek2Architecture(), deepSeekMetadata(true, false), weights,
                "blk.1.ffn_down_exps.weight");
    }

    // ========================================================================
    // GLM-4.5
    // ========================================================================

    @Test
    @DisplayName("glm4moe: GLMArchitecture subtracts nextn_predict_layers from the trunk and exposes numMtpLayers")
    void glmTrunkExcludesPredictorLayer() {
        GGMLMetadata metadata = glmMetadata("glm4moe", true);
        ArchitectureConfig config = new GLMArchitecture().getConfig(metadata);

        assertEquals(TRUNK_LAYERS + 1, metadata.getNumLayers(), "block_count includes the predictor");
        assertEquals(TRUNK_LAYERS, config.getNumLayers(), "trunk = block_count - nextn_predict_layers");
        assertEquals(1, config.getNumMtpLayers());
        assertEquals(GLM_KV_HEADS, config.getNumKVHeads());
        assertEquals(GLM_HEAD_DIM, config.getHeadDimension());
        assertEquals(GLM_ROPE, config.getRopeDimensionCount());
        assertEquals(0, config.getRopeType(), "glm4moe rotates split-half pairs (ggml NEOX)");
        assertEquals(EXPERTS, config.getNumExperts());
        assertEquals(EXPERTS_USED, config.getNumExpertsPerToken());
        assertEquals(1, config.getNumSharedExperts());
        assertEquals(LEADING_DENSE, config.getLeadingDenseBlockCount());
        assertTrue(config.isExpertWeightsNorm());
        assertEquals(1.8f, config.getExpertWeightsScale(), 0.0f);
        assertEquals(ArchitectureConfig.EXPERT_GATING_SIGMOID, config.getExpertGatingFunc(),
                "GLM-4.5 gates experts with a sigmoid when the GGUF carries no gating key");

        assertTrue(ArchitectureRegistry.getArchitecture("glm4moe") instanceof GLMArchitecture);
        assertTrue(ArchitectureRegistry.detectArchitecture(metadata) instanceof GLMArchitecture);
    }

    @Test
    @DisplayName("GLM variants: every GLMArchitecture variant subtracts the NextN layers; an empty trunk throws")
    void glmNextnSubtractionAppliesToEveryVariant() {
        for (String architecture : new String[] {"glm4moe", "glm4_moe", "glm4", "chatglm4", "glm"}) {
            GGMLMetadata withPredictor = glmMetadata(architecture, true);
            ArchitectureConfig config = new GLMArchitecture().getConfig(withPredictor);
            assertEquals(TRUNK_LAYERS, config.getNumLayers(), architecture + " trunk excludes the predictor");
            assertEquals(1, config.getNumMtpLayers(), architecture + " numMtpLayers");

            ArchitectureConfig plain = new GLMArchitecture().getConfig(glmMetadata(architecture, false));
            assertEquals(TRUNK_LAYERS, plain.getNumLayers(), architecture + " without NextN keeps block_count");
            assertEquals(0, plain.getNumMtpLayers());
        }

        Map<String, Object> raw = new HashMap<>();
        raw.put("glm4moe.nextn_predict_layers", 1);
        GGMLMetadata empty = GGMLMetadata.builder().architecture("glm4moe").numLayers(1).hiddenSize(HIDDEN)
                .numAttentionHeads(HEADS).numKVHeads(GLM_KV_HEADS).expertCount(EXPERTS)
                .expertUsedCount(EXPERTS_USED).rawMetadata(raw).build();
        IllegalArgumentException failure = assertThrows(IllegalArgumentException.class,
                () -> new GLMArchitecture().getConfig(empty));
        assertTrue(failure.getMessage().contains("target trunk"), failure.getMessage());
    }

    @Test
    @DisplayName("GLM legacy dense variants carry no bundled predictor builder: NextN keys throw, not silently drop")
    void glmLegacyVariantWithNextnIsRejected() {
        IllegalStateException failure = assertThrows(IllegalStateException.class,
                () -> new GLMArchitecture().buildGraph(glmMetadata("glm4", true), new HashMap<>(), options()));
        assertTrue(failure.getMessage().contains("glm4") && failure.getMessage().contains("NextN"),
                failure.getMessage());
    }

    @Test
    @DisplayName("glm4moe: a GGUF without NextN builds a trunk-only graph (no mtp_* ABI)")
    void glmWithoutNextnHasNoMtpGraph() {
        SameDiff sd = buildGlm(false);
        assertFalse(GenerationPipeline.hasBundledMtpGraph(sd));
        assertFalse(sd.hasVariable("mtp_logits"));
        assertTrue(sd.hasVariable("past_key_values." + (TRUNK_LAYERS - 1) + ".key"));
    }

    @Test
    @DisplayName("glm4moe: mtp_* graph is built, hasBundledMtpGraph is true, caches use the trunk GQA geometry")
    void glmBuildsBundledMtpGraph() {
        SameDiff sd = buildGlm(true);

        assertTrue(GenerationPipeline.hasBundledMtpGraph(sd));
        assertFalse(sd.hasVariable("past_key_values." + TRUNK_LAYERS + ".key"),
                "the NextN layer is not a trunk layer");
        long[] cacheShape = {-1, -1, GLM_KV_HEADS, GLM_HEAD_DIM};
        assertArrayEquals(cacheShape, sd.getVariable("past_key_values.0.key").getShape());
        assertArrayEquals(cacheShape, sd.getVariable("mtp_past_key_values.0.key").getShape());
        assertArrayEquals(cacheShape, sd.getVariable("mtp_past_key_values.0.value").getShape());
        for (String name : new String[] {
                "mtp_input_ids", "mtp_target_hidden_states", "mtp_position_offset", "mtp_cache_position",
                "mtp_causal_mask", "mtp_key_states", "mtp_value_states", "mtp_hidden_states", "mtp_logits",
                "target_hidden_states", "k_rope_" + TRUNK_LAYERS, "v_heads_" + TRUNK_LAYERS}) {
            assertTrue(sd.hasVariable(name), "missing ABI variable " + name);
        }
        assertTrue(sd.hasVariable("model.layers.0.self_attn.q_norm.weight"),
                "GLM-4.5 normalizes Q and K per head before RoPE");
        assertFalse(sd.hasVariable("mtp.shared_head.head.weight"),
                "without nextn.shared_head_head the predictor shares the trunk head");
        assertFalse(sd.hasVariable("mtp.embed_tokens.weight"),
                "without nextn.embed_tokens the predictor shares the trunk embedding");
    }

    @Test
    @DisplayName("glm4moe: predictor forward yields finite vocab-size logits over the shared (tied) head")
    void glmPredictorForward() {
        SameDiff sd = buildGlm(true);
        long[] ids = {1L, 5L, 9L};
        Map<String, INDArray> out = runMtp(sd, HIDDEN, 0.0, ids);

        INDArray logits = out.get("mtp_logits");
        INDArray hidden = out.get("mtp_hidden_states");
        INDArray keys = out.get("mtp_key_states");
        INDArray values = out.get("mtp_value_states");
        assertArrayEquals(new long[] {1, SEQ, VOCAB}, logits.shape(), "logits are vocab-sized");
        assertArrayEquals(new long[] {1, SEQ, HIDDEN}, hidden.shape());
        assertArrayEquals(new long[] {1, SEQ, GLM_KV_HEADS, GLM_HEAD_DIM}, keys.shape());
        assertArrayEquals(new long[] {1, SEQ, GLM_KV_HEADS, GLM_HEAD_DIM}, values.shape());
        assertFinite("mtp_logits", logits);
        assertFinite("mtp_hidden_states", hidden);
        assertFinite("mtp_key_states", keys);
        assertFinite("mtp_value_states", values);

        // No output.weight and no nextn.shared_head_head: the head is the tied token embedding.
        INDArray head = glmWeights(true).get("token_embd.weight");
        INDArray expected = hidden.reshape(SEQ, HIDDEN).mmul(head.transpose());
        assertTrue(maxAbsDiff(logits.reshape(SEQ, VOCAB), expected) < 1e-4,
                "mtp_logits must equal mtp_hidden_states @ token_embd^T");

        INDArray otherHidden = runMtp(sd, HIDDEN, 1.7, ids).get("mtp_logits");
        assertTrue(maxAbsDiff(logits, otherHidden) > 1e-6, "mtp_logits ignores mtp_target_hidden_states");
        INDArray otherIds = runMtp(sd, HIDDEN, 0.0, new long[] {2L, 6L, 10L}).get("mtp_logits");
        assertTrue(maxAbsDiff(logits, otherIds) > 1e-6, "mtp_logits ignores mtp_input_ids");
    }

    @Test
    @DisplayName("glm4moe: trunk forward (dense layer, routed-MoE layer, GQA + QK norm) is finite")
    void glmTrunkForward() {
        SameDiff sd = buildGlm(true);
        Map<String, INDArray> out = sd.output(trunkPlaceholders(TRUNK_LAYERS),
                "lm_logits", "target_hidden_states", "k_rope_1", "v_heads_1");
        assertArrayEquals(new long[] {1, SEQ, VOCAB}, out.get("lm_logits").shape());
        assertArrayEquals(new long[] {1, SEQ, HIDDEN}, out.get("target_hidden_states").shape());
        assertArrayEquals(new long[] {1, SEQ, GLM_KV_HEADS, GLM_HEAD_DIM}, out.get("k_rope_1").shape());
        assertFinite("lm_logits", out.get("lm_logits"));
        assertFinite("target_hidden_states", out.get("target_hidden_states"));
    }

    @Test
    @DisplayName("glm4moe: a missing NextN or predictor-block tensor throws naming that tensor")
    void glmMissingTensorsAreNamed() {
        String predictor = "blk." + TRUNK_LAYERS;
        String[] required = {
                predictor + ".nextn.eh_proj.weight",
                predictor + ".nextn.enorm.weight",
                predictor + ".nextn.hnorm.weight",
                predictor + ".attn_norm.weight",
                predictor + ".attn_q.weight",
                predictor + ".attn_k.weight",
                predictor + ".attn_v.weight",
                predictor + ".attn_output.weight",
                predictor + ".post_attention_norm.weight",
                predictor + ".ffn_gate_inp.weight",
                predictor + ".exp_probs_b.bias",
                predictor + ".ffn_down_exps.weight",
                predictor + ".ffn_up_shexp.weight"};
        for (String tensor : required) {
            Map<String, INDArray> weights = glmWeights(true);
            assertNotNull(weights.remove(tensor), "fixture must ship " + tensor);
            assertBuildFailsNaming(new GLMArchitecture(), glmMetadata("glm4moe", true), weights, tensor);
        }
        Map<String, INDArray> trunk = glmWeights(true);
        trunk.remove("blk.1.post_attention_norm.weight");
        assertBuildFailsNaming(new GLMArchitecture(), glmMetadata("glm4moe", true), trunk,
                "blk.1.post_attention_norm.weight");
    }

    // ========================================================================
    // Qwen3.5 regression: the family strategy must not change the legacy predictor
    // ========================================================================

    @Test
    @DisplayName("Qwen3.5: predictor keeps its mtp_* ABI, variable names, KV geometry and forward")
    void qwen35PredictorKeepsLegacyAbi() {
        SameDiff sd = buildQwen();

        assertTrue(GenerationPipeline.hasBundledMtpGraph(sd));
        for (String name : new String[] {
                "mtp.enorm", "mtp.hnorm", "mtp_embedding_hidden_concat", "mtp.eh_proj.weight", "mtp_eh_projected",
                "mtp.shared_head.norm", "mtp_hidden_states", "mtp_logits", "mtp_key_states", "mtp_value_states",
                "k_rope_1", "v_heads_1", "target_hidden_states", "model.norm"}) {
            assertTrue(sd.hasVariable(name), "Qwen3.5 predictor variable '" + name + "' disappeared");
        }
        long[] cacheShape = {-1, -1, QWEN_KV_HEADS, QWEN_HEAD_DIM};
        assertArrayEquals(cacheShape, sd.getVariable("past_key_values.0.key").getShape());
        assertArrayEquals(cacheShape, sd.getVariable("mtp_past_key_values.0.key").getShape());
        assertArrayEquals(cacheShape, sd.getVariable("mtp_past_key_values.0.value").getShape());
        assertFalse(sd.hasVariable("past_key_values.1.key"), "the predictor layer is not a trunk layer");
        // Standard attention applies per-head QK norm whenever the GGUF ships attn_q_norm/k_norm
        // (qwenWeights populates them on blk.0), and omits it when those tensors are absent.
        assertTrue(sd.hasVariable("model.layers.0.self_attn.q_norm.weight"));
        assertFalse(sd.hasVariable("mtp.embed_tokens.weight"));
        assertFalse(sd.hasVariable("mtp.shared_head.head.weight"));

        Map<String, INDArray> noTrunkQkNormWeights = qwenWeights();
        noTrunkQkNormWeights.remove("blk.0.attn_q_norm.weight");
        noTrunkQkNormWeights.remove("blk.0.attn_k_norm.weight");
        SameDiff sdNoTrunkQkNorm = qwenArchitecture().buildGraph(
                GGMLMetadata.builder().architecture("llama").build(), noTrunkQkNormWeights,
                ConversionOptions.builder().targetDataType(DataType.FLOAT).lastPositionLogitsOnly(true).build());
        assertFalse(sdNoTrunkQkNorm.hasVariable("model.layers.0.self_attn.q_norm.weight"));

        Map<String, INDArray> out = runMtp(sd, QWEN_HIDDEN, 0.0, new long[] {1L, 5L, 9L});
        assertArrayEquals(new long[] {1, SEQ, QWEN_VOCAB}, out.get("mtp_logits").shape());
        assertArrayEquals(new long[] {1, SEQ, QWEN_KV_HEADS, QWEN_HEAD_DIM}, out.get("mtp_key_states").shape());
        assertFinite("mtp_logits", out.get("mtp_logits"));
        // Qwen3.5 shares the trunk head: output.weight is absent, so it is the tied token embedding.
        INDArray head = qwenWeights().get("token_embd.weight");
        INDArray expected = out.get("mtp_hidden_states").reshape(SEQ, QWEN_HIDDEN).mmul(head.transpose());
        assertTrue(maxAbsDiff(out.get("mtp_logits").reshape(SEQ, QWEN_VOCAB), expected) < 1e-4);
    }

    @Test
    @DisplayName("Qwen3.5: a missing NextN or predictor-block tensor still throws naming that tensor")
    void qwen35MissingTensorsAreNamed() {
        String[] required = {
                "blk.1.nextn.eh_proj.weight",
                "blk.1.nextn.enorm.weight",
                "blk.1.nextn.hnorm.weight",
                "blk.1.nextn.shared_head_norm.weight",
                "blk.1.attn_q_norm.weight",
                "blk.1.attn_k_norm.weight",
                "blk.1.ffn_down.weight"};
        for (String tensor : required) {
            Map<String, INDArray> weights = qwenWeights();
            assertNotNull(weights.remove(tensor), "fixture must ship " + tensor);
            assertBuildFailsNaming(qwenArchitecture(), GGMLMetadata.builder().architecture("llama").build(),
                    weights, tensor);
        }
    }

    @Test
    @DisplayName("Qwen3.5: the trunk still subtracts nextn_predict_layers like the default getConfig")
    void qwen35TrunkSubtractionUnchanged() {
        Map<String, Object> raw = new HashMap<>();
        raw.put("qwen35.nextn_predict_layers", 1);
        GGMLMetadata metadata = GGMLMetadata.builder().architecture("qwen35").numLayers(5).hiddenSize(HIDDEN)
                .numAttentionHeads(HEADS).numKVHeads(HEADS).rawMetadata(raw).build();
        ArchitectureConfig config = new LLaMAArchitecture().getConfig(metadata);
        assertEquals(4, config.getNumLayers());
        assertEquals(1, config.getNumMtpLayers());
    }

    // ========================================================================
    // Native decode loop: each family's real predictor against scalar greedy
    // ========================================================================
    //
    // The predictor branch of a family graph is compiled through DSP in its decode configuration (ids [1,1],
    // target hidden [1,1,hidden], mask [1,1,1,cache], scalar position and cache position, one K/V cache pair,
    // outputs mtp_logits and mtp_hidden_states) and attached to AutoregressiveDecode (speculator type MTP) next
    // to a tiny target plan: the logits row of a token is a table row and the hidden output is
    // [1,width,hidden]. The loop verifies every draft against the target, so it must emit the scalar greedy
    // stream whatever the predictor proposes. The agreeing wiring also makes the predictor's own argmax the
    // target's successor, so a nonzero acceptance is assertable.

    /** Drafts per speculative step: the target verifies a window of MTP_DEPTH + 1 token ids. */
    private static final int MTP_DEPTH = 2;
    private static final int DECODE_TOKENS = 48;
    private static final int DECODE_START_TOKEN = 0;
    /** KV and mask head-room beyond the decode budget and the verification window. */
    private static final int DECODE_CACHE_SLACK = 16;
    /** Target position of the first native step; target position P is predictor row P - 1. */
    private static final int DECODE_BASE_POSITION = 1;
    /** The target's successor of token t is (t + SUCCESSOR_SHIFT) % vocab; coprime with both vocabulary sizes. */
    private static final int SUCCESSOR_SHIFT = 3;
    /** Smallest lead of the successor logit over every other logit in the agreeing wiring. */
    private static final double SUCCESSOR_MARGIN = 0.1;

    /** A bundled predictor family: fixture geometry, graph construction and the tensors the agreeing wiring rewrites. */
    private enum MtpFamily {
        DEEPSEEK_V3("DeepSeek-V3", HIDDEN, VOCAB, 1, CACHE_WIDTH, CACHE_WIDTH, "blk." + TRUNK_LAYERS),
        GLM_4_5("GLM-4.5", HIDDEN, VOCAB, GLM_KV_HEADS, GLM_HEAD_DIM, GLM_HEAD_DIM, "blk." + TRUNK_LAYERS),
        QWEN_3_5("Qwen3.5", QWEN_HIDDEN, QWEN_VOCAB, QWEN_KV_HEADS, QWEN_HEAD_DIM, QWEN_HEAD_DIM, "blk.1");

        final String label;
        final int hidden;
        final int vocab;
        final int kvHeads;
        final int keyDim;
        final int valueDim;
        /** GGUF prefix of the predictor block. */
        final String predictor;

        MtpFamily(String label, int hidden, int vocab, int kvHeads, int keyDim, int valueDim, String predictor) {
            this.label = label;
            this.hidden = hidden;
            this.vocab = vocab;
            this.kvHeads = kvHeads;
            this.keyDim = keyDim;
            this.valueDim = valueDim;
            this.predictor = predictor;
        }

        @Override
        public String toString() {
            return label;
        }

        /** The fixture's own synthetic weights: a complete, unmodified predictor of this family. */
        Map<String, INDArray> weights() {
            switch (this) {
                case DEEPSEEK_V3:
                    return deepSeekWeights(true, false);
                case GLM_4_5:
                    return glmWeights(true);
                default:
                    return qwenWeights();
            }
        }

        SameDiff build(Map<String, INDArray> weights) {
            switch (this) {
                case DEEPSEEK_V3:
                    return new DeepSeek2Architecture().buildGraph(deepSeekMetadata(true, false), weights, options());
                case GLM_4_5:
                    return new GLMArchitecture().buildGraph(glmMetadata("glm4moe", true), weights, options());
                default:
                    return qwenArchitecture().buildGraph(GGMLMetadata.builder().architecture("llama").build(),
                            weights, ConversionOptions.builder().targetDataType(DataType.FLOAT)
                                    .lastPositionLogitsOnly(true).build());
            }
        }

        /** Tensors holding the predictor's token embedding and its output head. */
        String[] embeddingTensors() {
            if (this == DEEPSEEK_V3) {
                return new String[] {predictor + ".nextn.embed_tokens.weight",
                        predictor + ".nextn.shared_head_head.weight"};
            }
            return new String[] {"token_embd.weight"};
        }

        /** RMSNorm gammas on the predictor path: the token norm and the shared head norm. */
        String[] normTensors() {
            String headNorm = this == GLM_4_5 ? "output_norm.weight" : predictor + ".nextn.shared_head_norm.weight";
            return new String[] {predictor + ".nextn.enorm.weight", headNorm};
        }

        /** Output projections of the predictor block; with all of them zero the block is the identity. */
        String[] blockOutputTensors() {
            if (this == QWEN_3_5) {
                return new String[] {predictor + ".attn_output.weight", predictor + ".ffn_down.weight"};
            }
            return new String[] {predictor + ".attn_output.weight", predictor + ".ffn_down_exps.weight",
                    predictor + ".ffn_down_shexp.weight"};
        }

        /**
         * Weights whose predictor maps token t to token (t + SUCCESSOR_SHIFT) % vocab whatever its carry, position
         * and KV history. The block output projections are zero (the block is the identity), the carry half of
         * eh_proj is zero, the embedding and the head are the Fourier table of the vocabulary (row t holds
         * cos and sin of m * 2 pi t / vocab for m = 1..hidden/2) and the embedding half of eh_proj rotates row t
         * onto row t + SUCCESSOR_SHIFT. The norm gammas are one, so the head sees a positive multiple of that row
         * and its largest logit is the successor's.
         */
        Map<String, INDArray> agreeingWeights() {
            Map<String, INDArray> weights = weights();
            INDArray table = fourierTable(vocab, hidden);
            for (String name : embeddingTensors()) {
                weights.put(name, table.dup());
            }
            for (String name : normTensors()) {
                weights.put(name, Nd4j.ones(DataType.FLOAT, hidden));
            }
            for (String name : blockOutputTensors()) {
                INDArray original = weights.get(name);
                assertNotNull(original, "the fixture ships " + name);
                weights.put(name, Nd4j.zeros(DataType.FLOAT, original.shape()));
            }
            weights.put(predictor + ".nextn.eh_proj.weight", shiftProjection(hidden, vocab, SUCCESSOR_SHIFT));
            return weights;
        }
    }

    /** Row t holds cos and sin of m * 2 pi t / vocab for m = 1..hidden/2: unit-circle features of token t. */
    private static INDArray fourierTable(int vocab, int hidden) {
        float[][] table = new float[vocab][hidden];
        for (int token = 0; token < vocab; token++) {
            double angle = 2.0 * Math.PI * token / vocab;
            for (int harmonic = 1; harmonic <= hidden / 2; harmonic++) {
                table[token][2 * (harmonic - 1)] = (float) Math.cos(harmonic * angle);
                table[token][2 * (harmonic - 1) + 1] = (float) Math.sin(harmonic * angle);
            }
        }
        return Nd4j.createFromArray(table);
    }

    /**
     * eh_proj {@code [hidden, 2 * hidden]}: the embedding half is the block rotation that sends fourierTable row t
     * to row t + shift, the carry half is zero.
     */
    private static INDArray shiftProjection(int hidden, int vocab, int shift) {
        float[][] projection = new float[hidden][2 * hidden];
        double step = 2.0 * Math.PI * shift / vocab;
        for (int harmonic = 1; harmonic <= hidden / 2; harmonic++) {
            int row = 2 * (harmonic - 1);
            double cos = Math.cos(harmonic * step);
            double sin = Math.sin(harmonic * step);
            projection[row][row] = (float) cos;
            projection[row][row + 1] = (float) -sin;
            projection[row + 1][row] = (float) sin;
            projection[row + 1][row + 1] = (float) cos;
        }
        return Nd4j.createFromArray(projection);
    }

    /** Target logits: the row of token t peaks at its successor (t + SUCCESSOR_SHIFT) % vocab. */
    private static float[][] successorLogits(int vocab) {
        float[][] logits = new float[vocab][vocab];
        for (int token = 0; token < vocab; token++) {
            logits[token][(token + SUCCESSOR_SHIFT) % vocab] = 8.0f;
        }
        return logits;
    }

    /** Target hidden state of a token: a fixed, token-dependent vector. */
    private static float[][] tokenHiddenTable(int vocab, int hidden) {
        float[][] table = new float[vocab][hidden];
        for (int token = 0; token < vocab; token++) {
            for (int i = 0; i < hidden; i++) {
                table[token][i] = (float) (0.5 * Math.sin(0.9 * token + 0.37 * i + 0.2));
            }
        }
        return table;
    }

    /** The greedy stream of the successor table: the successor of the start token, then its successors. */
    private static long[] successorStream(int vocab) {
        long[] stream = new long[DECODE_TOKENS];
        long token = DECODE_START_TOKEN;
        for (int i = 0; i < stream.length; i++) {
            token = (token + SUCCESSOR_SHIFT) % vocab;
            stream[i] = token;
        }
        return stream;
    }

    private static int decodeCache(int width) {
        return DECODE_TOKENS + width + DECODE_CACHE_SLACK;
    }

    private static String describe(MtpFamily family, Nd4jBackend backend) {
        return family + " on " + backend.getClass().getSimpleName();
    }

    private static final class DecodeRun {
        final long[] tokens;
        final long proposed;
        final long accepted;

        DecodeRun(long[] tokens, long proposed, long accepted) {
            this.tokens = tokens;
            this.proposed = proposed;
            this.accepted = accepted;
        }
    }

    /** A SameDiff graph compiled through DSP into the native plan the decode loop drives. */
    private abstract static class DecodePlan {
        SameDiff graph;
        final Map<String, INDArray> inputs = new LinkedHashMap<>();
        final List<String> outputs = new ArrayList<>();
        DynamicShapePlanExecutor executor;

        SDVariable placeholder(String name, INDArray value) {
            inputs.put(name, value);
            return graph.placeHolder(name, value.dataType(), value.shape());
        }

        void output(SDVariable value) {
            outputs.add(value.name());
        }

        INDArray input(String name) {
            return inputs.get(name);
        }

        int ext(String name) {
            int index = executor.findExternalInputIndex(name);
            assertTrue(index >= 0, "the native plan has no input " + name);
            return index;
        }

        int out(String name) {
            int index = executor.findOutputIndex(name);
            assertTrue(index >= 0, "the native plan has no output " + name);
            return index;
        }

        void compile() {
            graph.setDspAutoCompileEnabled(true);
            graph.setDspNativeAutoCompileEnabled(true);
            for (int i = 0; i < 8; i++) {
                graph.output(inputs, outputs.toArray(new String[0]));
            }
            executor = graph.getOrCreateSession().getDynamicShapePlanExecutor();
            assertNotNull(executor, "the graph produced no DSP executor");
            assertNotNull(executor.getNativePlanHandle(), "the graph compiled no native plan");
            assertFalse(executor.getNativePlanHandle().isNull(), "the native plan handle is null");
        }
    }

    /**
     * The target: a window of {@code width} token ids whose logits row r is the table row of the id at window
     * position r and whose hidden output row r is the hidden table row of that id. Width 1 is the scalar loop's plan.
     */
    private static final class TargetPlan extends DecodePlan {
        final int width;

        TargetPlan(float[][] logits, float[][] hidden, int width, int cache) {
            this.width = width;
            this.graph = SameDiff.create();
            SDVariable ids = placeholder("ids",
                    Nd4j.valueArrayOf(new long[] {1, width}, DECODE_START_TOKEN, DataType.INT64));
            INDArray mask = Nd4j.valueArrayOf(new long[] {1, 1, width, cache}, -Float.MAX_VALUE, DataType.FLOAT);
            for (int row = 0; row < width; row++) {
                for (int k = 0; k < DECODE_BASE_POSITION; k++) {
                    mask.putScalar(new long[] {0, 0, row, k}, 0);
                }
            }
            output(placeholder("mask", mask).add("mask_echo", 1));
            output(placeholder("position",
                    Nd4j.valueArrayOf(new long[] {1}, DECODE_BASE_POSITION, DataType.INT64)).add("position_echo", 1));
            output(placeholder("cache_position",
                    Nd4j.valueArrayOf(new long[] {1}, DECODE_BASE_POSITION, DataType.INT64)).add("cache_echo", 1));
            output(placeholder("actual_length", Nd4j.ones(DataType.INT64, 1)).add("len_echo", 1));
            output(graph.gather("logits", graph.constant(Nd4j.createFromArray(logits)), ids, 0));
            output(graph.gather("hidden", graph.constant(Nd4j.createFromArray(hidden)), ids, 0));
            compile();
        }

        void close() {
            graph.close();
        }
    }

    /**
     * The family's real predictor branch in its native decode configuration. The caller owns the graph, which
     * stays usable for the whole decode.
     */
    private static final class PredictorPlan extends DecodePlan {
        final MtpFamily family;

        PredictorPlan(MtpFamily family, SameDiff predictorGraph, int cache) {
            this.family = family;
            this.graph = predictorGraph;
            inputs.put("mtp_input_ids", Nd4j.createFromArray(new long[][] {{DECODE_START_TOKEN}}));
            inputs.put("mtp_target_hidden_states", Nd4j.zeros(DataType.FLOAT, 1, 1, family.hidden));
            inputs.put("mtp_position_offset", Nd4j.scalar(DataType.INT64, 0L));
            inputs.put("mtp_cache_position", Nd4j.scalar(DataType.INT64, 0L));
            inputs.put("mtp_causal_mask", DecoderInputBuilder.buildInGraphDecodeMask(0, cache, DataType.FLOAT));
            inputs.put("mtp_past_key_values.0.key",
                    Nd4j.zeros(DataType.FLOAT, 1, cache, family.kvHeads, family.keyDim));
            inputs.put("mtp_past_key_values.0.value",
                    Nd4j.zeros(DataType.FLOAT, 1, cache, family.kvHeads, family.valueDim));
            outputs.add("mtp_logits");
            outputs.add("mtp_hidden_states");
            compile();
        }

        /**
         * Runs the compiled decode plan once per token and requires the largest logit to be the successor's, by a
         * clear margin, then returns the ids, caches and mask to their initial state for the native loop.
         */
        void assertRealizesSuccessorMap(String context) {
            INDArray ids = input("mtp_input_ids");
            String[] requested = outputs.toArray(new String[0]);
            for (int token = 0; token < family.vocab; token++) {
                ids.putScalar(new long[] {0, 0}, token);
                INDArray logits = graph.output(inputs, requested).get("mtp_logits");
                assertNotNull(logits, context + ": the predictor returned no mtp_logits");
                assertEquals(family.vocab, logits.length(), context + ": mtp_logits is not vocabulary sized");
                int best = -1;
                double bestValue = Double.NEGATIVE_INFINITY;
                double secondValue = Double.NEGATIVE_INFINITY;
                for (int candidate = 0; candidate < family.vocab; candidate++) {
                    double value = logits.getDouble(candidate);
                    if (value > bestValue) {
                        secondValue = bestValue;
                        bestValue = value;
                        best = candidate;
                    } else if (value > secondValue) {
                        secondValue = value;
                    }
                }
                assertEquals((token + SUCCESSOR_SHIFT) % family.vocab, best,
                        context + ": the agreeing wiring must predict the successor of token " + token);
                assertTrue(bestValue - secondValue > SUCCESSOR_MARGIN,
                        context + ": the successor logit of token " + token + " leads by only "
                                + (bestValue - secondValue));
            }
            ids.putScalar(new long[] {0, 0}, DECODE_START_TOKEN);
            input("mtp_past_key_values.0.key").assign(0);
            input("mtp_past_key_values.0.value").assign(0);
        }
    }

    /**
     * Runs the native loop over the target table: the scalar greedy loop when {@code predictor} is null,
     * otherwise MTP speculation drafting with the predictor's plan.
     */
    private static DecodeRun decodeNative(float[][] logits, float[][] hidden, PredictorPlan predictor) {
        int width = predictor == null ? 1 : MTP_DEPTH + 1;
        TargetPlan target = null;
        try {
            target = new TargetPlan(logits, hidden, width, decodeCache(width));
            try (INDArray embeddings = Nd4j.zeros(DataType.FLOAT, 1, 1, 1);
                    INDArray table = Nd4j.ones(DataType.FLOAT, 2, 1);
                    INDArray positions = Nd4j.valueArrayOf(new long[] {1, 1}, DECODE_BASE_POSITION, DataType.INT64)) {
                DynamicShapePlanExecutor t = target.executor;
                AutoregressiveDecode op = new AutoregressiveDecode(
                        embeddings, table, target.input("ids"), target.input("mask"), positions,
                        null, t.getNativePlanHandle(), t.getCachedOpContext(),
                        t.getCurrentPlan().getExternalInputKeys().length, target.outputs.size(),
                        -1, -1, target.ext("mask"), -1, target.ext("ids"), target.out("logits"),
                        -1, target.ext("position"), target.ext("cache_position"),
                        new int[0], new int[0], new int[0], new int[0], new int[0], new int[0],
                        DECODE_TOKENS, -1, 0, DECODE_BASE_POSITION,
                        0.0, 0, 0.0, 1.0, Set.of());
                if (predictor != null) {
                    attachMtpPredictor(op, target, predictor);
                }
                return readRun(Nd4j.getExecutioner().exec(op), predictor != null);
            }
        } finally {
            if (target != null) {
                target.close();
            }
        }
    }

    private static void attachMtpPredictor(AutoregressiveDecode op, TargetPlan target, PredictorPlan predictor) {
        DynamicShapePlanExecutor p = predictor.executor;
        op.withDecodePolicy(AutoregressiveDecode.DECODE_STRATEGY_SPECULATIVE,
                1, target.width, 1, 1, -1, 1, 1.0, 0.0, 0);
        op.withSpeculativeDecoding(MTP_DEPTH, AutoregressiveDecode.SPECULATOR_TYPE_MTP)
                .withActualSequenceLengthExtIdx(target.ext("actual_length"))
                .withMtpPlan(predictor.input("mtp_input_ids"), predictor.input("mtp_target_hidden_states"),
                        predictor.input("mtp_causal_mask"), predictor.input("mtp_position_offset"),
                        predictor.input("mtp_cache_position"),
                        new INDArray[] {predictor.input("mtp_past_key_values.0.key"),
                                predictor.input("mtp_past_key_values.0.value")},
                        p.getNativePlanHandle(), p.getCachedOpContext(),
                        p.getCurrentPlan().getExternalInputKeys().length, predictor.outputs.size(),
                        predictor.ext("mtp_input_ids"), predictor.ext("mtp_target_hidden_states"),
                        predictor.ext("mtp_causal_mask"), predictor.ext("mtp_position_offset"),
                        predictor.ext("mtp_cache_position"),
                        new int[] {predictor.ext("mtp_past_key_values.0.key"),
                                predictor.ext("mtp_past_key_values.0.value")},
                        predictor.out("mtp_logits"), predictor.out("mtp_hidden_states"), target.out("hidden"));
    }

    private static DecodeRun readRun(INDArray[] result, boolean speculative) {
        try {
            int count = Math.toIntExact(result[1].getLong(0));
            long[] tokens = new long[count];
            for (int i = 0; i < count; i++) {
                tokens[i] = result[0].getLong(i);
            }
            if (!speculative) {
                return new DecodeRun(tokens, 0, 0);
            }
            return new DecodeRun(tokens, (long) result[2].getFloat(7), (long) result[2].getFloat(8));
        } finally {
            for (INDArray array : result) {
                array.close();
            }
        }
    }

    /** One case per predictor family and available backend, the way the backend-parameterized suites run. */
    static Stream<Arguments> mtpFamilyCases() {
        List<Arguments> cases = new ArrayList<>();
        for (Nd4jBackend backend : BaseNd4jTestWithBackends.BACKENDS) {
            for (MtpFamily family : MtpFamily.values()) {
                cases.add(Arguments.of(family, backend));
            }
        }
        return cases.stream();
    }

    @ParameterizedTest(name = "{0}: the real predictor through the native MTP decode loop emits the scalar greedy stream")
    @MethodSource("mtpFamilyCases")
    void nativeMtpDecodeEmitsTheScalarGreedyStream(MtpFamily family, Nd4jBackend backend) {
        String context = describe(family, backend);
        float[][] logits = successorLogits(family.vocab);
        float[][] hidden = tokenHiddenTable(family.vocab, family.hidden);

        DecodeRun scalar = decodeNative(logits, hidden, null);
        assertArrayEquals(successorStream(family.vocab), scalar.tokens,
                context + ": the scalar greedy loop must follow the successor table");

        SameDiff graph = family.build(family.weights());
        try {
            assertTrue(GenerationPipeline.hasBundledMtpGraph(graph), context + ": the graph bundles no MTP predictor");
            PredictorPlan predictor = new PredictorPlan(family, graph, decodeCache(MTP_DEPTH + 1));
            DecodeRun speculative = decodeNative(logits, hidden, predictor);
            assertArrayEquals(scalar.tokens, speculative.tokens,
                    context + ": MTP speculation must emit exactly the scalar greedy stream");
            assertTrue(speculative.proposed > 0,
                    context + ": the loop must draft with the predictor, proposed " + speculative.proposed);
            assertTrue(speculative.accepted <= speculative.proposed,
                    context + ": accepted " + speculative.accepted + " of " + speculative.proposed);
        } finally {
            graph.close();
        }
    }

    @ParameterizedTest(name = "{0}: a predictor wired to agree with the target is accepted by the native MTP decode loop")
    @MethodSource("mtpFamilyCases")
    void nativeMtpDecodeAcceptsAnAgreeingPredictor(MtpFamily family, Nd4jBackend backend) {
        String context = describe(family, backend);
        float[][] logits = successorLogits(family.vocab);
        float[][] hidden = tokenHiddenTable(family.vocab, family.hidden);

        DecodeRun scalar = decodeNative(logits, hidden, null);
        assertArrayEquals(successorStream(family.vocab), scalar.tokens,
                context + ": the scalar greedy loop must follow the successor table");

        SameDiff graph = family.build(family.agreeingWeights());
        try {
            assertTrue(GenerationPipeline.hasBundledMtpGraph(graph), context + ": the graph bundles no MTP predictor");
            PredictorPlan predictor = new PredictorPlan(family, graph, decodeCache(MTP_DEPTH + 1));
            predictor.assertRealizesSuccessorMap(context);
            DecodeRun speculative = decodeNative(logits, hidden, predictor);
            assertArrayEquals(scalar.tokens, speculative.tokens,
                    context + ": MTP speculation must emit exactly the scalar greedy stream");
            assertTrue(speculative.proposed > 0,
                    context + ": the loop must draft with the predictor, proposed " + speculative.proposed);
            assertTrue(speculative.accepted > 0,
                    context + ": a predictor that names the target's successor must be accepted, proposed "
                            + speculative.proposed + " accepted " + speculative.accepted);
            assertTrue(speculative.accepted <= speculative.proposed,
                    context + ": accepted " + speculative.accepted + " of " + speculative.proposed);
        } finally {
            graph.close();
        }
    }
}
