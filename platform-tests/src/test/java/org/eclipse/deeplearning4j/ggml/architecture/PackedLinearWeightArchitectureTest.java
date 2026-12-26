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

package org.eclipse.deeplearning4j.ggml.architecture;

import lombok.extern.slf4j.Slf4j;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.VariableType;
import org.nd4j.autodiff.samediff.internal.SameDiffOp;
import org.nd4j.autodiff.samediff.internal.Variable;
import org.nd4j.common.config.ND4JInferenceWeightDataType;
import org.nd4j.ggml.architecture.GlmLoopArchitecture;
import org.nd4j.ggml.architecture.GraniteArchitecture;
import org.nd4j.ggml.architecture.HrmTextArchitecture;
import org.nd4j.ggml.architecture.Inkling2Architecture;
import org.nd4j.ggml.architecture.LFM3Architecture;
import org.nd4j.ggml.architecture.MiniCPMVArchitecture;
import org.nd4j.ggml.architecture.ModelArchitecture;
import org.nd4j.ggml.architecture.MuseGlimmerArchitecture;
import org.nd4j.ggml.architecture.MuseGlimmerVisionArchitecture;
import org.nd4j.ggml.architecture.NemoChonkArchitecture;
import org.nd4j.ggml.architecture.NemotronArchitecture;
import org.nd4j.ggml.architecture.OuroArchitecture;
import org.nd4j.ggml.architecture.Qwen3VLArchitecture;
import org.nd4j.ggml.architecture.SenseNovaLoopArchitecture;
import org.nd4j.ggml.architecture.SmolVLM2Architecture;
import org.nd4j.ggml.architecture.WhisperArchitecture;
import org.nd4j.ggml.convert.ConversionOptions;
import org.nd4j.ggml.format.GGMLDataType;
import org.nd4j.ggml.format.GGMLMetadata;
import org.nd4j.ggml.quantization.DequantizerFactory;
import org.nd4j.ggml.quantization.QuantizerFactory;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Set;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Every GGUF architecture must accept runtime-quantized (packed) linear weights.
 *
 * <p>Under {@code RUNTIME_QUANTIZED_INT4}/{@code INT8} (the policy {@code weightDtype=auto}
 * selects), the converter stores every eligible 2-D linear weight as a 1-D BYTE array of raw
 * GGML blocks plus a {@code "<name>.__q__"} = [quantType, N, K] descriptor, whatever the
 * architecture. Only {@code QuantizedLinear.matMul} understands that layout: it emits
 * {@code ggml_qmatmul}. A projection that runs a dense matmul on the raw weight, or reads N/K
 * from {@code weight.shape()}, fails at graph build ("SERIAL_FMA FLOAT output requires
 * HALF/BFLOAT16/FLOAT operands: [FLOAT, BYTE]") or builds wrong head shapes. LFM2's short-conv
 * hit this in production. The same bug was in the vision towers, resamplers and projectors of
 * MiniCPM-V, Qwen3-VL and SmolVLM2, the Mamba projections of Granite and Nemotron, and every
 * Whisper projection. None of them had a packed-weight test.</p>
 *
 * <p>Each test packs every converter-eligible weight of a synthetic model and builds the graph.
 * It asserts that every packed weight is consumed only by {@code ggml_qmatmul}, that each listed
 * section really runs packed, and that the dense import of the same (dequantized) weights emits
 * no {@code ggml_qmatmul}.</p>
 */
@Slf4j
@DisplayName("Packed GGUF linear weights reach ggml_qmatmul in every architecture")
public class PackedLinearWeightArchitectureTest {

    private static final String QMATMUL = "ggml_qmatmul";

    @BeforeEach
    void seed() {
        Nd4j.getRandom().setSeed(12345);
    }

    @Test
    @DisplayName("MiniCPM-V: vision tower, resampler, projector and LLM run Q4_K packed weights")
    void miniCpmV() {
        int hidden = 256;
        int visionHidden = 256;
        Map<String, INDArray> w = new LinkedHashMap<>();
        int patchDim = 3 * MiniCPMVArchitecture.VISION_PATCH_SIZE * MiniCPMVArchitecture.VISION_PATCH_SIZE;
        addLinear(w, "v.patch_embd", visionHidden, patchDim, true);
        addVisionBlock(w, "v.blk.0", "attn_norm", "ffn_norm", visionHidden, 1024);
        addLayerNorm(w, "v.post_ln", visionHidden);
        // The learned queries are activations, never quantized by llama.cpp (not a ".weight").
        w.put("resampler.query", rand(MiniCPMVArchitecture.RESAMPLER_OUTPUT_TOKENS, visionHidden));
        addLayerNorm(w, "resampler.ln_q", visionHidden);
        addLayerNorm(w, "resampler.ln_kv", visionHidden);
        for (String projection : new String[]{"attn_q", "attn_k", "attn_v", "attn_output"}) {
            addLinear(w, "resampler." + projection, visionHidden, visionHidden, true);
        }
        addLayerNorm(w, "resampler.ln_post", visionHidden);
        addLinear(w, "mm.0", 512, visionHidden, true);
        addLinear(w, "mm.2", hidden, 512, true);
        addDecoder(w, 1, hidden, 4, 2, 64, 512, 64);

        PackedWeights weights = packEligible(w, GGMLDataType.GGML_TYPE_Q4_K, DataType.HALF);
        assertEquals(20, weights.packedNames.size(), "packed: " + weights.packedNames);
        assertPackedAndDenseGraphs(new MiniCPMVArchitecture(),
                metadata("minicpmv", 1, hidden, 512, 4, 2, 64, 64, null), weights,
                ND4JInferenceWeightDataType.INT4, ND4JInferenceWeightDataType.FLOAT16,
                "vq_0", "vk_0", "vv_0", "v_attn_proj_0", "v_up_0", "v_down_0",
                "resampler.q", "resampler.k", "resampler.v", "resampler.attn_proj",
                "mm.0.proj", "mm.2.proj", "llm_q_0", "llm_down_0", "lm_logits");
    }

    @Test
    @DisplayName("Qwen3-VL: ViT, DeepStack projector and LLM run Q8_0 packed weights")
    void qwen3Vl() {
        // The ViT width is fixed at 1152 (not a Q4_K multiple), so this exercises the INT8 policy.
        int vitHidden = 1152;
        int hidden = 256;
        Map<String, INDArray> w = new LinkedHashMap<>();
        addLinear(w, "v.patch_embd", vitHidden, 3 * 14 * 14 * Qwen3VLArchitecture.TEMPORAL_PATCH_SIZE, true);
        addVisionBlock(w, "v.blk.0", "ln1", "ln2", vitHidden, 1536);
        addLayerNorm(w, "v.post_ln", vitHidden);
        // Final ViT output plus the three DeepStack captures, concatenated on the feature axis.
        int projectorInput = vitHidden * (1 + Qwen3VLArchitecture.DEEPSTACK_LAYERS.length);
        addLinear(w, "mm.0", vitHidden, projectorInput, true);
        addLinear(w, "mm.2", hidden, vitHidden, true);
        // M-RoPE sections (24+20+20) cover headDim/2, so the LLM head dim is 128.
        addDecoder(w, 1, hidden, 2, 1, 128, 512, 64);

        PackedWeights weights = packEligible(w, GGMLDataType.GGML_TYPE_Q8_0, DataType.HALF);
        assertEquals(16, weights.packedNames.size(), "packed: " + weights.packedNames);
        assertPackedAndDenseGraphs(new Qwen3VLArchitecture(),
                metadata("qwen3vl", 1, hidden, 512, 2, 1, 128, 64, null), weights,
                ND4JInferenceWeightDataType.INT8, ND4JInferenceWeightDataType.FLOAT16,
                "vit_q_0", "vit_k_0", "vit_v_0", "vit_attn_proj_0", "vit_up_0", "vit_down_0",
                "proj_fc1", "proj_fc2", "q_0", "down_0", "lm_logits");
    }

    @Test
    @DisplayName("SmolVLM2: SigLIP tower, pixel-shuffle projector and LLM run Q8_0 packed weights")
    void smolVlm2() {
        // SigLIP width 1152 and the 3x3 pixel shuffle (1152 * 9 inputs) are fixed by the architecture.
        int visionHidden = 1152;
        int hidden = 256;
        Map<String, INDArray> w = new LinkedHashMap<>();
        addLinear(w, "v.patch_embd", visionHidden, 14 * 14 * 3, true);
        addVisionBlock(w, "v.blk.0", "ln1", "ln2", visionHidden, 1536);
        addLayerNorm(w, "v.post_ln", visionHidden);
        addLinear(w, "mm.proj", hidden, visionHidden * 9, true);
        addDecoder(w, 1, hidden, 4, 2, 64, 512, 64);

        PackedWeights weights = packEligible(w, GGMLDataType.GGML_TYPE_Q8_0, DataType.HALF);
        assertEquals(15, weights.packedNames.size(), "packed: " + weights.packedNames);
        assertPackedAndDenseGraphs(new SmolVLM2Architecture(),
                metadata("smolvlm2", 1, hidden, 512, 4, 2, 64, 64, null), weights,
                ND4JInferenceWeightDataType.INT8, ND4JInferenceWeightDataType.FLOAT16,
                "v_q_0", "v_k_0", "v_v_0", "v_attn_proj_0", "v_up_0", "v_down_0",
                "mm_proj", "q_0", "down_0", "lm_logits");
    }

    @Test
    @DisplayName("Granite hybrid: Mamba2 and attention layers run Q4_K packed weights")
    void graniteHybrid() {
        int hidden = 256;
        Map<String, INDArray> w = new LinkedHashMap<>();
        w.put("token_embd.weight", rand(64, hidden));
        // Layer 0: Mamba2 (in_proj splits into gate/value halves, out_proj maps the half back).
        addNorm(w, "blk.0.attn_norm", hidden);
        addLinear(w, "blk.0.ssm_in", 1024, hidden, false);
        addLinear(w, "blk.0.ssm_out", hidden, 512, false);
        addNorm(w, "blk.0.ffn_norm", hidden);
        addSwiGLU(w, "blk.0", hidden, 512);
        // Layer 1: attention.
        addNorm(w, "blk.1.attn_norm", hidden);
        addAttention(w, "blk.1", hidden, 4, 2, 64);
        addNorm(w, "blk.1.ffn_norm", hidden);
        addSwiGLU(w, "blk.1", hidden, 512);
        addNorm(w, "output_norm", hidden);
        addLinear(w, "output", 64, hidden, false);

        PackedWeights weights = packEligible(w, GGMLDataType.GGML_TYPE_Q4_K, DataType.HALF);
        assertEquals(13, weights.packedNames.size(), "packed: " + weights.packedNames);
        assertPackedAndDenseGraphs(new GraniteArchitecture(),
                metadata("granitehybrid", 2, hidden, 512, 4, 2, 64, 64, Arrays.asList("mamba", "attention")),
                weights, ND4JInferenceWeightDataType.INT4, ND4JInferenceWeightDataType.FLOAT16,
                "mamba_in_0", "mamba_out_0", "gate_0", "q_1", "attn_proj_1", "down_1", "logits");
    }

    @Test
    @DisplayName("Nemotron-H: Mamba-2 SSM and attention layers run Q4_K packed weights")
    void nemotronHybrid() {
        int hidden = 256;
        int heads = 4;
        int headDim = 64;
        int ssmDim = heads * headDim;
        int ssmState = 16;
        Map<String, INDArray> w = new LinkedHashMap<>();
        w.put("token_embd.weight", rand(64, hidden));
        // Layer 0: Mamba-2.
        addNorm(w, "blk.0.attn_norm", hidden);
        addLinear(w, "blk.0.ssm_in", ssmDim, hidden, false);
        w.put("blk.0.ssm_a", rand(heads));
        addLinear(w, "blk.0.ssm_dt", heads, hidden, true);
        w.put("blk.0.ssm_d", rand(ssmDim));
        addLinear(w, "blk.0.ssm_b", ssmState, hidden, false);
        addLinear(w, "blk.0.ssm_c", ssmState, hidden, false);
        addLinear(w, "blk.0.ssm_out", hidden, ssmDim, false);
        addNorm(w, "blk.0.ffn_norm", hidden);
        addSwiGLU(w, "blk.0", hidden, 512);
        // Layer 1: attention.
        addNorm(w, "blk.1.attn_norm", hidden);
        addAttention(w, "blk.1", hidden, heads, 2, headDim);
        addNorm(w, "blk.1.ffn_norm", hidden);
        addSwiGLU(w, "blk.1", hidden, 512);
        addNorm(w, "output_norm", hidden);
        addLinear(w, "output", 64, hidden, false);

        PackedWeights weights = packEligible(w, GGMLDataType.GGML_TYPE_Q4_K, DataType.HALF);
        assertEquals(16, weights.packedNames.size(), "packed: " + weights.packedNames);
        assertPackedAndDenseGraphs(new NemotronArchitecture(),
                metadata("nemotron_h", 2, hidden, 512, heads, 2, headDim, 64, Arrays.asList("mamba2", "attention")),
                weights, ND4JInferenceWeightDataType.INT4, ND4JInferenceWeightDataType.FLOAT16,
                "ssm_in_proj_0", "ssm_dt_proj_0", "ssm_b_proj_0", "ssm_c_proj_0", "ssm_out_proj_0",
                "gate_0", "q_1", "attn_proj_1", "logits");
    }

    @Test
    @DisplayName("Whisper: encoder, decoder self- and cross-attention and MLPs run Q4_K packed weights")
    void whisper() {
        int hidden = 256;
        int intermediate = 1024;
        int melBins = 80;
        int maxSeqLen = 64;
        Map<String, INDArray> w = new LinkedHashMap<>();
        w.put("encoder.conv1.weight", rand(hidden, melBins, 1));
        w.put("encoder.conv1.bias", Nd4j.zeros(DataType.FLOAT, hidden));
        w.put("encoder.conv2.weight", rand(hidden, hidden, 1));
        w.put("encoder.conv2.bias", Nd4j.zeros(DataType.FLOAT, hidden));
        w.put("encoder.positional_embedding", rand(maxSeqLen, hidden));
        w.put("decoder.positional_embedding", rand(maxSeqLen, hidden));
        w.put("decoder.token_embedding.weight", rand(100, hidden));
        addWhisperAttention(w, "encoder.blocks.0.attn", hidden);
        addLayerNorm(w, "encoder.blocks.0.attn_ln", hidden);
        addLinear(w, "encoder.blocks.0.mlp.0", intermediate, hidden, true);
        addLinear(w, "encoder.blocks.0.mlp.2", hidden, intermediate, true);
        addLayerNorm(w, "encoder.blocks.0.mlp_ln", hidden);
        addWhisperAttention(w, "decoder.blocks.0.attn", hidden);
        addLayerNorm(w, "decoder.blocks.0.attn_ln", hidden);
        addWhisperAttention(w, "decoder.blocks.0.cross_attn", hidden);
        addLayerNorm(w, "decoder.blocks.0.cross_attn_ln", hidden);
        addLinear(w, "decoder.blocks.0.mlp.0", intermediate, hidden, true);
        addLinear(w, "decoder.blocks.0.mlp.2", hidden, intermediate, true);
        addLayerNorm(w, "decoder.blocks.0.mlp_ln", hidden);
        addLayerNorm(w, "encoder.ln_post", hidden);
        addLayerNorm(w, "decoder.ln", hidden);

        // Whisper computes in FLOAT (its placeholders are FLOAT), so its dense storage is FLOAT too.
        PackedWeights weights = packEligible(w, GGMLDataType.GGML_TYPE_Q4_K, DataType.FLOAT);
        assertEquals(16, weights.packedNames.size(), "packed: " + weights.packedNames);
        GGMLMetadata metadata = GGMLMetadata.builder()
                .architecture("whisper")
                .numLayers(1)
                .hiddenSize(hidden)
                .intermediateSize(intermediate)
                .numAttentionHeads(4)
                .numKVHeads(4)
                .vocabSize(100)
                .contextLength(448)
                .layerNormEpsilon(1e-5f)
                .build();
        assertPackedAndDenseGraphs(new WhisperArchitecture(), metadata, weights,
                ND4JInferenceWeightDataType.INT4, ND4JInferenceWeightDataType.FLOAT32,
                "encoder.blocks.0.attn.query.proj", "encoder.blocks.0.attn.out.proj",
                "encoder.blocks.0.mlp.0.proj", "decoder.blocks.0.attn.key.proj",
                "decoder.blocks.0.cross_attn.value.proj", "decoder.blocks.0.mlp.2.proj");
    }

    @Test
    @DisplayName("Muse Glimmer: SWA + NoPE layers, attention gate, FFN and LM head run Q4_K packed weights")
    void museGlimmer() {
        int hidden = 256;
        int intermediate = 512;
        int heads = 4;
        int kvHeads = 2;
        int headDim = 64;
        int vocab = 64;
        Map<String, INDArray> w = new LinkedHashMap<>();
        w.put("token_embd.weight", rand(vocab, hidden));
        w.put("output_norm.weight", Nd4j.ones(DataType.FLOAT, hidden));
        addLinear(w, "output", vocab, hidden, false);

        for (int l = 0; l < 2; l++) {
            String p = "blk." + l;
            addNorm(w, p + ".attn_norm", hidden);
            addNorm(w, p + ".post_attention_norm", hidden);
            addLinear(w, p + ".attn_q", heads * headDim, hidden, false);
            addLinear(w, p + ".attn_k", kvHeads * headDim, hidden, false);
            addLinear(w, p + ".attn_v", kvHeads * headDim, hidden, false);
            w.put(p + ".attn_q_norm.weight", Nd4j.valueArrayOf(new long[]{headDim}, 3.87f, DataType.FLOAT));
            w.put(p + ".attn_k_norm.weight", Nd4j.ones(DataType.FLOAT, headDim));
            addLinear(w, p + ".attn_gate", heads * headDim, hidden, false);
            addLinear(w, p + ".attn_output", hidden, heads * headDim, false);
            addNorm(w, p + ".ffn_norm", hidden);
            addNorm(w, p + ".post_ffw_norm", hidden);
            addSwiGLU(w, p, hidden, intermediate);
        }

        Map<String, Object> raw = new LinkedHashMap<>();
        raw.put("muse-glimmer.attention.sliding_window", 4);
        raw.put("muse-glimmer.attention.sliding_window_pattern", new boolean[]{true, false});
        raw.put("muse-glimmer.logit_scale", 0.25);
        raw.put("muse-glimmer.final_logit_softcapping", 20.0);

        GGMLMetadata metadata = GGMLMetadata.builder()
                .architecture("muse-glimmer")
                .numLayers(2)
                .hiddenSize(hidden)
                .intermediateSize(intermediate)
                .numAttentionHeads(heads)
                .numKVHeads(kvHeads)
                .attentionKeyLength(headDim)
                .attentionValueLength(headDim)
                .vocabSize(vocab)
                .contextLength(64)
                .layerNormEpsilon(1e-5f)
                .ropeFreqBase(500_000.0f)
                .rawMetadata(raw)
                .build();

        PackedWeights weights = packEligible(w, GGMLDataType.GGML_TYPE_Q4_K, DataType.HALF);
        assertEquals(17, weights.packedNames.size(), "packed: " + weights.packedNames);
        assertPackedAndDenseGraphs(new MuseGlimmerArchitecture(), metadata, weights,
                ND4JInferenceWeightDataType.INT4, ND4JInferenceWeightDataType.FLOAT16,
                "q_proj_0_fp32", "k_proj_0_fp32", "v_proj_0_fp32",
                "attn_gate_0_fp32", "attn_projection_0_fp32",
                "ffn_gate_0_fp32", "ffn_up_0_fp32", "ffn_down_0_fp32",
                "q_proj_1_fp32", "attn_gate_1_fp32", "logits_raw", "logits_last_raw");
    }

    @Test
    @DisplayName("Muse Glimmer vision encoder (mmproj): packed Q8_0 across all ViT + adapter/projection linears")
    void museGlimmerVision() {
        int hidden = 64;
        int intermediate = 128;
        int heads = 4;
        int mergeSize = 2;
        int outHidden = hidden * mergeSize * mergeSize;
        int projHidden = 64;
        int llmHidden = 64;
        int patchSize = 2;
        int patchInputDim = 2 * 3 * patchSize * patchSize;

        Map<String, INDArray> w = new LinkedHashMap<>();
        w.put("v.patch_embd.weight", rand(hidden, patchInputDim));
        w.put("v.position_embd.weight", rand(16, hidden));
        addLayerNorm(w, "v.pre_ln", hidden);
        addLayerNorm(w, "v.post_ln", hidden);

        for (int l = 0; l < 2; l++) {
            String p = "v.blk." + l;
            addLayerNorm(w, p + ".ln1", hidden);
            addLayerNorm(w, p + ".ln2", hidden);
            addLinear(w, p + ".attn_q", hidden, hidden, true);
            addLinear(w, p + ".attn_k", hidden, hidden, true);
            addLinear(w, p + ".attn_v", hidden, hidden, true);
            addLinear(w, p + ".attn_out", hidden, hidden, true);
            addLinear(w, p + ".ffn_up", intermediate, hidden, true);
            addLinear(w, p + ".ffn_down", hidden, intermediate, true);
        }
        addLinear(w, "mm.0", projHidden, outHidden, false);
        addLinear(w, "mm.1", projHidden, projHidden, false);
        addLinear(w, "mm.2", llmHidden, projHidden, false);

        Map<String, Object> raw = new LinkedHashMap<>();
        raw.put(MuseGlimmerVisionArchitecture.RAW_KEY_HAS_VISION_ENCODER, Boolean.TRUE);
        raw.put(MuseGlimmerVisionArchitecture.RAW_KEY_PROJECTOR_TYPE, MuseGlimmerVisionArchitecture.PROJECTOR_TYPE_V1_5);
        raw.put(MuseGlimmerVisionArchitecture.RAW_KEY_VISION_EMBEDDING_LENGTH, hidden);
        raw.put(MuseGlimmerVisionArchitecture.RAW_KEY_VISION_BLOCK_COUNT, 2);
        raw.put(MuseGlimmerVisionArchitecture.RAW_KEY_VISION_FFN_LENGTH, intermediate);
        raw.put(MuseGlimmerVisionArchitecture.RAW_KEY_VISION_HEAD_COUNT, heads);
        raw.put(MuseGlimmerVisionArchitecture.RAW_KEY_VISION_LN_EPS, 1e-5);
        raw.put(MuseGlimmerVisionArchitecture.RAW_KEY_VISION_PATCH_SIZE, patchSize);
        raw.put(MuseGlimmerVisionArchitecture.RAW_KEY_VISION_SPATIAL_MERGE_SIZE, mergeSize);
        raw.put(MuseGlimmerVisionArchitecture.RAW_KEY_POS_EMB_HEIGHT, 4);
        raw.put(MuseGlimmerVisionArchitecture.RAW_KEY_POS_EMB_WIDTH, 4);

        GGMLMetadata metadata = GGMLMetadata.builder()
                .architecture("clip")
                .numLayers(2)
                .hiddenSize(hidden)
                .intermediateSize(intermediate)
                .numAttentionHeads(heads)
                .numKVHeads(heads)
                .layerNormEpsilon(1e-5f)
                .ropeFreqBase(10_000.0f)
                .rawMetadata(raw)
                .build();

        PackedWeights weights = packEligible(w, GGMLDataType.GGML_TYPE_Q8_0, DataType.HALF);
        assertEquals(15, weights.packedNames.size(), "packed: " + weights.packedNames);
        assertPackedAndDenseGraphs(new MuseGlimmerVisionArchitecture(), metadata, weights,
                ND4JInferenceWeightDataType.INT8, ND4JInferenceWeightDataType.FLOAT16,
                "q_proj_0_fp32", "k_proj_0_fp32", "v_proj_0_fp32", "attn_proj_0_fp32",
                "ffn_up_0_fp32", "ffn_down_0_fp32",
                "q_proj_1_fp32", "ffn_down_1_fp32",
                "mm_0_fp32", "mm_1_fp32", "mm_2_fp32");
    }

    @Test
    @DisplayName("LFM-3: short-conv, full_attention, sliding_attention, head gate, FFN and LM head run Q4_K packed weights")
    void lfm3() {
        int hidden = 256;
        int intermediate = 512;
        int heads = 4;
        int kvHeads = 2;
        int headDim = 64;
        int vocab = 64;
        Map<String, INDArray> w = new LinkedHashMap<>();
        w.put("token_embd.weight", rand(vocab, hidden));
        w.put("output_norm.weight", Nd4j.ones(DataType.FLOAT, hidden));
        w.put("rope_freqs.weight", Nd4j.ones(DataType.FLOAT, headDim / 2));
        addLinear(w, "output", vocab, hidden, false);

        for (int l = 0; l < 3; l++) {
            String p = "blk." + l;
            addNorm(w, p + ".attn_norm", hidden);
            addNorm(w, p + ".post_attention_norm", hidden);
            addNorm(w, p + ".ffn_norm", hidden);
            addNorm(w, p + ".post_ffw_norm", hidden);
            addSwiGLU(w, p, hidden, intermediate);
            if (l == 0) {
                addLinear(w, p + ".shortconv.in_proj", 3 * hidden, hidden, false);
                addLinear(w, p + ".shortconv.out_proj", hidden, hidden, false);
                w.put(p + ".shortconv.conv.weight", rand(hidden, 7));
            } else {
                addLinear(w, p + ".attn_q", heads * headDim, hidden, false);
                addLinear(w, p + ".attn_k", kvHeads * headDim, hidden, false);
                addLinear(w, p + ".attn_v", kvHeads * headDim, hidden, false);
                addLinear(w, p + ".attn_output", hidden, heads * headDim, false);
                addLinear(w, p + ".attn_gate", heads, hidden, false);
                w.put(p + ".attn_q_norm.weight", Nd4j.ones(DataType.FLOAT, headDim));
                w.put(p + ".attn_k_norm.weight", Nd4j.ones(DataType.FLOAT, headDim));
            }
        }

        Map<String, Object> raw = new LinkedHashMap<>();
        raw.put(LFM3Architecture.RAW_KEY_SLIDING_WINDOW, 4);
        raw.put(LFM3Architecture.RAW_KEY_SLIDING_WINDOW_PATTERN, new boolean[]{false, false, true});
        raw.put(LFM3Architecture.RAW_KEY_ROPE_FREQ_BASE_SWA, 10_000.0);

        GGMLMetadata metadata = GGMLMetadata.builder()
                .architecture("lfm3")
                .numLayers(3)
                .hiddenSize(hidden)
                .intermediateSize(intermediate)
                .numAttentionHeads(heads)
                .numKVHeads(kvHeads)
                .kvHeadsPerLayer(Arrays.asList(0, kvHeads, kvHeads))
                .layerTypes(Arrays.asList("conv", "full_attention", "sliding_attention"))
                .attentionKeyLength(headDim)
                .attentionValueLength(headDim)
                .vocabSize(vocab)
                .contextLength(64)
                .layerNormEpsilon(1e-5f)
                .ropeFreqBase(1_000_000.0f)
                .rawMetadata(raw)
                .build();

        PackedWeights weights = packEligible(w, GGMLDataType.GGML_TYPE_Q4_K, DataType.HALF);
        assertTrue(weights.packedNames.size() >= 20, "packed: " + weights.packedNames);
        assertPackedAndDenseGraphs(new LFM3Architecture(), metadata, weights,
                ND4JInferenceWeightDataType.INT4, ND4JInferenceWeightDataType.FLOAT16,
                "conv_in_proj_0", "conv_out_proj_0", "q_1", "attn_gate_proj_1", "attn_proj_1",
                "q_2", "attn_gate_proj_2", "gate_0", "down_2", "lm_logits", "lm_logits_last");
    }

    @Test
    @DisplayName("Ouro: looped shared-weight Q/K/V/O/FFN and LM head run Q4_K packed weights")
    void ouro() {
        int hidden = 256;
        int intermediate = 512;
        int heads = 4;
        int kvHeads = 2;
        int headDim = 64;
        int vocab = 64;
        Map<String, INDArray> w = new LinkedHashMap<>();
        w.put("token_embd.weight", rand(vocab, hidden));
        w.put("output_norm.weight", Nd4j.ones(DataType.FLOAT, hidden));
        addLinear(w, "output", vocab, hidden, false);
        for (int l = 0; l < 2; l++) {
            String p = "blk." + l;
            addNorm(w, p + ".attn_norm", hidden);
            addNorm(w, p + ".post_attention_norm", hidden);
            addNorm(w, p + ".ffn_norm", hidden);
            addNorm(w, p + ".post_ffw_norm", hidden);
            addLinear(w, p + ".attn_q", heads * headDim, hidden, false);
            addLinear(w, p + ".attn_k", kvHeads * headDim, hidden, false);
            addLinear(w, p + ".attn_v", kvHeads * headDim, hidden, false);
            addLinear(w, p + ".attn_output", hidden, heads * headDim, false);
            addSwiGLU(w, p, hidden, intermediate);
        }
        Map<String, Object> raw = new LinkedHashMap<>();
        raw.put(OuroArchitecture.RAW_KEY_NUM_LOOPS, 2);
        raw.put(OuroArchitecture.RAW_KEY_ROPE_TYPE, 0);

        GGMLMetadata metadata = GGMLMetadata.builder()
                .architecture("ouro")
                .numLayers(2)
                .hiddenSize(hidden)
                .intermediateSize(intermediate)
                .numAttentionHeads(heads)
                .numKVHeads(kvHeads)
                .attentionKeyLength(headDim)
                .attentionValueLength(headDim)
                .vocabSize(vocab)
                .contextLength(64)
                .layerNormEpsilon(1e-6f)
                .ropeFreqBase(1_000_000.0f)
                .rawMetadata(raw)
                .build();

        PackedWeights weights = packEligible(w, GGMLDataType.GGML_TYPE_Q4_K, DataType.HALF);
        assertEquals(15, weights.packedNames.size(), "packed: " + weights.packedNames);
        assertPackedAndDenseGraphs(new OuroArchitecture(), metadata, weights,
                ND4JInferenceWeightDataType.INT4, ND4JInferenceWeightDataType.FLOAT16,
                "q_0", "attn_proj_0", "down_0", "q_2", "attn_proj_3", "down_3", "lm_logits", "lm_logits_last");
    }

    @Test
    @DisplayName("HRM-Text: alternating low/high stacks with attn_gate run Q4_K packed weights")
    void hrmText() {
        int hidden = 256;
        int intermediate = 512;
        int heads = 4;
        int kvHeads = 2;
        int headDim = 64;
        int vocab = 64;
        Map<String, INDArray> w = new LinkedHashMap<>();
        w.put("token_embd.weight", rand(vocab, hidden));
        w.put("hrm.z_l_init", Nd4j.zeros(DataType.FLOAT, hidden));
        addLinear(w, "output", vocab, hidden, false);
        for (int l = 0; l < 2; l++) {
            String p = "blk." + l;
            addLinear(w, p + ".attn_q", heads * headDim, hidden, false);
            addLinear(w, p + ".attn_k", kvHeads * headDim, hidden, false);
            addLinear(w, p + ".attn_v", kvHeads * headDim, hidden, false);
            addLinear(w, p + ".attn_gate", heads * headDim, hidden, false);
            addLinear(w, p + ".attn_output", hidden, heads * headDim, false);
            addSwiGLU(w, p, hidden, intermediate);
        }
        Map<String, Object> raw = new LinkedHashMap<>();
        raw.put(HrmTextArchitecture.RAW_KEY_LAYERS_PER_STACK, 1);
        raw.put(HrmTextArchitecture.RAW_KEY_H_CYCLES, 1);
        raw.put(HrmTextArchitecture.RAW_KEY_L_CYCLES, 2);

        GGMLMetadata metadata = GGMLMetadata.builder()
                .architecture("hrm_text")
                .numLayers(3)
                .hiddenSize(hidden)
                .intermediateSize(intermediate)
                .numAttentionHeads(heads)
                .numKVHeads(kvHeads)
                .attentionKeyLength(headDim)
                .attentionValueLength(headDim)
                .vocabSize(vocab)
                .contextLength(64)
                .layerNormEpsilon(1e-5f)
                .ropeFreqBase(10_000.0f)
                .rawMetadata(raw)
                .build();

        PackedWeights weights = packEligible(w, GGMLDataType.GGML_TYPE_Q4_K, DataType.HALF);
        assertEquals(17, weights.packedNames.size(), "packed: " + weights.packedNames);
        assertPackedAndDenseGraphs(new HrmTextArchitecture(), metadata, weights,
                ND4JInferenceWeightDataType.INT4, ND4JInferenceWeightDataType.FLOAT16,
                "q_0", "attn_gate_proj_0", "attn_proj_1", "down_2", "lm_logits", "lm_logits_last");
    }

    @Test
    @DisplayName("Inkling-2-Loop: Block AttnRes, loop controllers, rel/sink/gate projections and LM head run Q4_K packed weights")
    void inkling2Loop() {
        int hidden = 256;
        int heads = 4;
        int kvHeads = 2;
        int headDim = 64;
        int dRel = 16;
        int extent = 8;
        int nConv = 4;
        int nExperts = 2;
        int ffnExp = 256;
        int gateRank = 32;
        int vocabPadded = 64;
        int vocabUnpadded = 60;
        Map<String, INDArray> w = new LinkedHashMap<>();
        w.put("token_embd.weight", rand(vocabPadded, hidden));
        w.put("token_embd_norm.weight", Nd4j.ones(DataType.FLOAT, hidden));
        w.put("output_norm.weight", Nd4j.ones(DataType.FLOAT, hidden));
        w.put("output_res_query.weight", rand(1, hidden));
        addLinear(w, "output", vocabPadded, hidden, false);

        boolean[] isSwa = new boolean[]{true, false, true};
        for (int l = 0; l < 3; l++) {
            String p = "blk." + l;
            addLinear(w, p + ".attn_q", heads * headDim, hidden, false);
            addLinear(w, p + ".attn_k", kvHeads * headDim, hidden, false);
            addLinear(w, p + ".attn_v", kvHeads * headDim, hidden, false);
            addLinear(w, p + ".attn_output", hidden, heads * headDim, false);
            addLinear(w, p + ".attn_gate", heads * headDim, hidden, false);
            w.put(p + ".attn_q_clip.weight", Nd4j.ones(DataType.FLOAT, heads, headDim));
            addLinear(w, p + ".attn_sink_proj", heads, hidden, false);
            addLinear(w, p + ".attn_rel", heads * dRel, hidden, false);
            w.put(p + ".attn_rel_bias.weight", rand(extent, dRel));
            w.put(p + ".attn_rel_clip.weight", Nd4j.ones(DataType.FLOAT, heads, dRel));
            w.put(p + ".attn_k_conv.weight", rand(kvHeads * headDim, nConv));
            w.put(p + ".attn_v_conv.weight", rand(kvHeads * headDim, nConv));
            w.put(p + ".attn_post_conv.weight", rand(hidden, nConv));
            w.put(p + ".ffn_post_conv.weight", rand(hidden, nConv));
            if (isSwa[l]) {
                addNorm(w, p + ".attn_norm", hidden);
            } else {
                addNorm(w, p + ".attn_q_inp_norm", hidden);
                addNorm(w, p + ".attn_k_inp_norm", hidden);
                addNorm(w, p + ".attn_v_inp_norm", hidden);
                addLinear(w, p + ".attn_k_conv_proj", kvHeads * nConv, hidden, false);
                addLinear(w, p + ".attn_v_conv_proj", kvHeads * nConv, hidden, false);
            }
            if (l > 0) {
                w.put(p + ".attn_res_query.weight", rand(isSwa[l] ? 1 : 3, hidden));
            }
            w.put(p + ".ffn_res_query.weight", rand(1, hidden));
            addNorm(w, p + ".ffn_norm", hidden);
            addLinear(w, p + ".ffn_gate_inp", nExperts, hidden, false);
            w.put(p + ".ffn_gate_up_exps.weight", rand(nExperts, 2 * ffnExp, hidden));
            w.put(p + ".ffn_down_exps.weight", rand(nExperts, hidden, ffnExp));
            if (l == 1) {
                w.put(p + ".loop_msg_query.weight", rand(4, hidden));
                for (String ctrl : new String[]{"q", "k", "v", "ffn"}) {
                    addLinear(w, p + ".loop_" + ctrl + "_ctrl_down", gateRank, 2 * hidden, false);
                    addLinear(w, p + ".loop_" + ctrl + "_ctrl_gain", hidden, gateRank, false);
                    addLinear(w, p + ".loop_" + ctrl + "_ctrl_forget", hidden, gateRank, false);
                }
            }
        }

        Map<String, Object> raw = new LinkedHashMap<>();
        raw.put("inkling2_loop.attention.relative_length", dRel);
        raw.put("inkling2_loop.attention.relative_extent", extent);
        raw.put("inkling2_loop.attention.sliding_window", extent);
        raw.put("inkling2_loop.attention.sliding_window_pattern", isSwa);
        raw.put("inkling2_loop.attn_res.block_size", 1);
        raw.put("inkling2_loop.shortconv.l_cache", nConv);
        raw.put("inkling2_loop.vocab_size", vocabPadded);
        raw.put("inkling2_loop.vocab_size_unpadded", vocabUnpadded);
        raw.put("inkling2_loop.loop.start", 1);
        raw.put("inkling2_loop.loop.end", 2);
        raw.put("inkling2_loop.loop.count", 2);
        raw.put("inkling2_loop.loop.gate_rank", gateRank);

        GGMLMetadata metadata = GGMLMetadata.builder()
                .architecture("inkling2_loop")
                .numLayers(3)
                .hiddenSize(hidden)
                .intermediateSize(ffnExp)
                .numAttentionHeads(heads)
                .numKVHeads(kvHeads)
                .attentionKeyLength(headDim)
                .attentionValueLength(headDim)
                .vocabSize(vocabPadded)
                .contextLength(64)
                .layerNormEpsilon(1e-6f)
                .expertCount(nExperts)
                .expertUsedCount(1)
                .expertFeedForwardLength(ffnExp)
                .rawMetadata(raw)
                .build();

        PackedWeights weights = packEligible(w, GGMLDataType.GGML_TYPE_Q4_K, DataType.HALF);
        assertTrue(weights.packedNames.size() >= 25, "packed: " + weights.packedNames);
        assertPackedAndDenseGraphs(new Inkling2Architecture(), metadata, weights,
                ND4JInferenceWeightDataType.INT4, ND4JInferenceWeightDataType.FLOAT16,
                "q_0", "attn_gate_proj_0", "q_3", "ctrl_q_3_down", "logits_raw", "logits_last_raw");
    }

    @Test
    @DisplayName("GLM-Loop: MLA, Lightning Indexer, loop boundary gates and FFN run Q4_K packed weights")
    void glmLoop() {
        int hidden = 256;
        int intermediate = 512;
        int heads = 4;
        int kvLora = 64;
        int qLora = 256;
        int qkNope = 32;
        int qkRope = 32;
        int vDim = 32;
        int idxHeads = 2;
        int idxDim = 64;
        int vocab = 64;
        Map<String, INDArray> w = new LinkedHashMap<>();
        w.put("token_embd.weight", rand(vocab, hidden));
        w.put("output_norm.weight", Nd4j.ones(DataType.FLOAT, hidden));
        addLinear(w, "output", vocab, hidden, false);
        addLinear(w, "loop_gate_0", 1, hidden, true);
        addLinear(w, "loop_gate_1", 1, hidden, true);

        for (int l = 0; l < 3; l++) {
            String p = "blk." + l;
            addNorm(w, p + ".attn_norm", hidden);
            addNorm(w, p + ".attn_q_a_norm", qLora);
            addNorm(w, p + ".attn_kv_a_norm", kvLora);
            addLinear(w, p + ".attn_q_a", qLora, hidden, false);
            addLinear(w, p + ".attn_q_b", heads * (qkNope + qkRope), qLora, false);
            addLinear(w, p + ".attn_kv_a_mqa", kvLora + qkRope, hidden, false);
            w.put(p + ".attn_k_b.weight", rand(heads, qkNope, kvLora));
            w.put(p + ".attn_v_b.weight", rand(heads, kvLora, vDim));
            addLinear(w, p + ".attn_output", hidden, heads * vDim, false);
            addNorm(w, p + ".ffn_norm", hidden);
            addSwiGLU(w, p, hidden, intermediate);
            if (l != 2) {
                addLinear(w, p + ".indexer.wq_b", idxHeads * idxDim, qLora, false);
                addLinear(w, p + ".indexer.wk", idxDim, hidden, false);
                addLayerNorm(w, p + ".indexer.k_norm", idxDim);
                addLinear(w, p + ".indexer.proj", idxHeads, hidden, false);
            }
        }

        Map<String, Object> raw = new LinkedHashMap<>();
        raw.put("glm-loop.loop.start", 1);
        raw.put("glm-loop.loop.end", 2);
        raw.put("glm-loop.loop.count", 2);
        raw.put("glm-loop.attention.sliding_window", 4);
        raw.put("glm-loop.attention.kv_lora_rank", kvLora);
        raw.put("glm-loop.attention.q_lora_rank", qLora);
        raw.put("glm-loop.attention.key_length_mla", qkNope + qkRope);
        raw.put("glm-loop.attention.value_length_mla", vDim);
        raw.put("glm-loop.attention.indexer.head_count", idxHeads);
        raw.put("glm-loop.attention.indexer.key_length", idxDim);
        raw.put("glm-loop.attention.indexer.top_k", 4);
        raw.put("glm-loop.attention.indexer.types", Arrays.asList("full", "full", "shared"));
        raw.put("glm-loop.leading_dense_block_count", 3);

        GGMLMetadata metadata = GGMLMetadata.builder()
                .architecture("glm-loop")
                .numLayers(3)
                .hiddenSize(hidden)
                .intermediateSize(intermediate)
                .numAttentionHeads(heads)
                .numKVHeads(1)
                .attentionKeyLength(qkNope + qkRope)
                .attentionValueLength(vDim)
                .vocabSize(vocab)
                .contextLength(64)
                .layerNormEpsilon(1e-5f)
                .ropeFreqBase(8_000_000.0f)
                .ropeDimensionCount(qkRope)
                .rawMetadata(raw)
                .build();

        PackedWeights weights = packEligible(w, GGMLDataType.GGML_TYPE_Q4_K, DataType.HALF);
        assertTrue(weights.packedNames.size() >= 25, "packed: " + weights.packedNames);
        assertPackedAndDenseGraphs(new GlmLoopArchitecture(), metadata, weights,
                ND4JInferenceWeightDataType.INT4, ND4JInferenceWeightDataType.FLOAT16,
                "qr_proj_0", "q_b_0", "kv_a_0", "idx_q_proj_0", "loop_gate_mm_0", "loop_gate_mm_1",
                "qr_proj_2", "lm_logits", "lm_logits_last");
    }

    @Test
    @DisplayName("GLM-DSA: non-looped GLM-5 MLA + Lightning Indexer DSA + FFN run Q4_K packed weights")
    void glmDsa() {
        int hidden = 256;
        int intermediate = 512;
        int heads = 4;
        int kvLora = 64;
        int qLora = 256;
        int qkNope = 32;
        int qkRope = 32;
        int vDim = 32;
        int idxHeads = 2;
        int idxDim = 64;
        int vocab = 64;
        Map<String, INDArray> w = new LinkedHashMap<>();
        w.put("token_embd.weight", rand(vocab, hidden));
        w.put("output_norm.weight", Nd4j.ones(DataType.FLOAT, hidden));
        addLinear(w, "output", vocab, hidden, false);

        for (int l = 0; l < 3; l++) {
            String p = "blk." + l;
            addNorm(w, p + ".attn_norm", hidden);
            addNorm(w, p + ".attn_q_a_norm", qLora);
            addNorm(w, p + ".attn_kv_a_norm", kvLora);
            addLinear(w, p + ".attn_q_a", qLora, hidden, false);
            addLinear(w, p + ".attn_q_b", heads * (qkNope + qkRope), qLora, false);
            addLinear(w, p + ".attn_kv_a_mqa", kvLora + qkRope, hidden, false);
            w.put(p + ".attn_k_b.weight", rand(heads, qkNope, kvLora));
            w.put(p + ".attn_v_b.weight", rand(heads, kvLora, vDim));
            addLinear(w, p + ".attn_output", hidden, heads * vDim, false);
            addNorm(w, p + ".ffn_norm", hidden);
            addSwiGLU(w, p, hidden, intermediate);
            if (l != 2) {
                addLinear(w, p + ".indexer.wq_b", idxHeads * idxDim, qLora, false);
                addLinear(w, p + ".indexer.wk", idxDim, hidden, false);
                addLayerNorm(w, p + ".indexer.k_norm", idxDim);
                addLinear(w, p + ".indexer.proj", idxHeads, hidden, false);
            }
        }

        Map<String, Object> raw = new LinkedHashMap<>();
        raw.put("glm-dsa.attention.kv_lora_rank", kvLora);
        raw.put("glm-dsa.attention.q_lora_rank", qLora);
        raw.put("glm-dsa.attention.key_length_mla", qkNope + qkRope);
        raw.put("glm-dsa.attention.value_length_mla", vDim);
        raw.put("glm-dsa.attention.indexer.head_count", idxHeads);
        raw.put("glm-dsa.attention.indexer.key_length", idxDim);
        raw.put("glm-dsa.attention.indexer.top_k", 2);
        raw.put("glm-dsa.leading_dense_block_count", 3);

        GGMLMetadata metadata = GGMLMetadata.builder()
                .architecture("glm-dsa")
                .numLayers(3)
                .hiddenSize(hidden)
                .intermediateSize(intermediate)
                .numAttentionHeads(heads)
                .numKVHeads(1)
                .attentionKeyLength(qkNope + qkRope)
                .attentionValueLength(vDim)
                .vocabSize(vocab)
                .contextLength(64)
                .layerNormEpsilon(1e-5f)
                .ropeFreqBase(1_000_000.0f)
                .ropeDimensionCount(qkRope)
                .rawMetadata(raw)
                .build();

        PackedWeights weights = packEligible(w, GGMLDataType.GGML_TYPE_Q4_K, DataType.HALF);
        assertTrue(weights.packedNames.size() >= 25, "packed: " + weights.packedNames);
        assertPackedAndDenseGraphs(new GlmLoopArchitecture(), metadata, weights,
                ND4JInferenceWeightDataType.INT4, ND4JInferenceWeightDataType.FLOAT16,
                "qr_proj_0", "q_b_0", "kv_a_0", "idx_q_proj_0",
                "qr_proj_2", "lm_logits", "lm_logits_last");
    }

    @Test
    @DisplayName("SenseNova-Loop: looped Qwen3.5 full-attention + mHC FP32 routers run Q4_K packed weights")
    void senseNovaLoop() {
        int hidden = 256;
        int intermediate = 512;
        int heads = 4;
        int kvHeads = 2;
        int headDim = 64;
        int vocab = 64;
        int streams = 2;
        Map<String, INDArray> w = new LinkedHashMap<>();
        w.put("token_embd.weight", rand(vocab, hidden));
        w.put("output_norm.weight", Nd4j.ones(DataType.FLOAT, hidden));
        addLinear(w, "output", vocab, hidden, false);
        for (int l = 0; l < 2; l++) {
            String p = "blk." + l;
            addNorm(w, p + ".attn_norm", hidden);
            addNorm(w, p + ".ffn_norm", hidden);
            addLinear(w, p + ".attn_q", heads * headDim, hidden, false);
            addLinear(w, p + ".attn_k", kvHeads * headDim, hidden, false);
            addLinear(w, p + ".attn_v", kvHeads * headDim, hidden, false);
            addLinear(w, p + ".attn_output", hidden, heads * headDim, false);
            addSwiGLU(w, p, hidden, intermediate);
            if (l == 1) {
                int outDim = 2 * streams + streams * streams;
                w.put(p + ".mhc_attn.weight", rand(outDim, streams * hidden));
                w.put(p + ".mhc_attn.bias", Nd4j.zeros(DataType.FLOAT, outDim));
                w.put(p + ".mhc_ffn.weight", rand(outDim, streams * hidden));
                w.put(p + ".mhc_ffn.bias", Nd4j.zeros(DataType.FLOAT, outDim));
            }
        }
        Map<String, Object> raw = new LinkedHashMap<>();
        raw.put(SenseNovaLoopArchitecture.RAW_KEY_LOOP_START, 1);
        raw.put(SenseNovaLoopArchitecture.RAW_KEY_LOOP_END, 2);
        raw.put(SenseNovaLoopArchitecture.RAW_KEY_LOOP_COUNT, 2);
        raw.put(SenseNovaLoopArchitecture.RAW_KEY_MHC_ENABLED, true);
        raw.put(SenseNovaLoopArchitecture.RAW_KEY_MHC_START, 1);
        raw.put(SenseNovaLoopArchitecture.RAW_KEY_MHC_END, 2);
        raw.put(SenseNovaLoopArchitecture.RAW_KEY_MHC_STREAMS, streams);
        raw.put(SenseNovaLoopArchitecture.RAW_KEY_MHC_ITERATIONS, 4);

        GGMLMetadata metadata = GGMLMetadata.builder()
                .architecture("sensenova_loop")
                .numLayers(2)
                .hiddenSize(hidden)
                .intermediateSize(intermediate)
                .numAttentionHeads(heads)
                .numKVHeads(kvHeads)
                .attentionKeyLength(headDim)
                .attentionValueLength(headDim)
                .vocabSize(vocab)
                .contextLength(64)
                .layerNormEpsilon(1e-6f)
                .ropeFreqBase(10_000_000.0f)
                .ropeDimensionCount(headDim)
                .layerTypes(Arrays.asList("full_attention", "full_attention"))
                .rawMetadata(raw)
                .build();

        PackedWeights weights = packEligible(w, GGMLDataType.GGML_TYPE_Q4_K, DataType.HALF);
        assertTrue(weights.packedNames.size() >= 15, "packed: " + weights.packedNames);
        assertPackedAndDenseGraphs(new SenseNovaLoopArchitecture(), metadata, weights,
                ND4JInferenceWeightDataType.INT4, ND4JInferenceWeightDataType.FLOAT16,
                "q_full_0", "down_0", "q_full_1", "q_full_2", "mhc_attn_1_logits_mm", "mhc_ffn_2_logits_mm",
                "lm_logits", "lm_logits_last");
    }

    @Test
    @DisplayName("NemoChonk (Mistral 5): GDP, sparse-MQA, DSA indexer, dense FFN, latent MoE and LM head run Q4_K packed weights")
    void nemoChonk() {
        int hidden = 256;
        int heads = 4;
        int kvHeads = 1;
        int headDim = 64;
        int denseFfn = 512;
        int vocab = 64;
        int streams = 3;
        int gdpHeads = 4;
        int gdpQkDim = 64;
        int gdpVDim = 64;
        int householder = 3;
        int convK = 4;
        int idxHeads = 2;
        int idxDim = 64;
        int nExperts = 4;
        int expLatent = 256;
        int expFfn = 256;

        Map<String, INDArray> w = new LinkedHashMap<>();
        w.put("token_embd.weight", rand(vocab, hidden));
        w.put("output_norm.weight", Nd4j.ones(DataType.FLOAT, hidden));
        w.put("hc_head_read.weight", Nd4j.valueArrayOf(new long[]{streams}, 0.5f, DataType.FLOAT));
        addLinear(w, "output", vocab, hidden, false);

        // Layer 0: GDP + dense clamped squared-ReLU FFN
        addNorm(w, "blk.0.attn_norm", hidden);
        addNorm(w, "blk.0.ffn_norm", hidden);
        w.put("blk.0.hc_attn_read.weight", Nd4j.valueArrayOf(new long[]{streams}, 0.5f, DataType.FLOAT));
        w.put("blk.0.hc_attn_write.weight", Nd4j.valueArrayOf(new long[]{streams}, 1.0f, DataType.FLOAT));
        w.put("blk.0.hc_attn_mix.weight", Nd4j.eye(streams).castTo(DataType.FLOAT));
        w.put("blk.0.hc_ffn_read.weight", Nd4j.valueArrayOf(new long[]{streams}, 0.5f, DataType.FLOAT));
        w.put("blk.0.hc_ffn_write.weight", Nd4j.valueArrayOf(new long[]{streams}, 1.0f, DataType.FLOAT));
        w.put("blk.0.hc_ffn_mix.weight", Nd4j.eye(streams).castTo(DataType.FLOAT));
        int qDim = gdpHeads * gdpQkDim;
        int kDim = householder * gdpHeads * gdpQkDim;
        int vDim = householder * gdpHeads * gdpVDim;
        int oDim = gdpHeads * gdpVDim;
        addLinear(w, "blk.0.attn_q", qDim, hidden, false);
        addLinear(w, "blk.0.attn_k", kDim, hidden, false);
        addLinear(w, "blk.0.attn_v", vDim, hidden, false);
        addLinear(w, "blk.0.attn_gate", oDim, hidden, false);
        addLinear(w, "blk.0.attn_output", hidden, oDim, false);
        addLinear(w, "blk.0.ssm_alpha", gdpHeads, hidden, false);
        addLinear(w, "blk.0.ssm_beta", householder * gdpHeads, hidden, false);
        w.put("blk.0.ssm_a", Nd4j.valueArrayOf(new long[]{gdpHeads}, -0.5f, DataType.FLOAT));
        w.put("blk.0.ssm_dt.bias", Nd4j.zeros(DataType.FLOAT, gdpHeads));
        w.put("blk.0.ssm_norm.weight", Nd4j.ones(DataType.FLOAT, oDim));
        w.put("blk.0.ssm_conv1d.weight", rand(qDim + kDim + vDim, convK));
        addLinear(w, "blk.0.ffn_up", denseFfn, hidden, false);
        addLinear(w, "blk.0.ffn_down", hidden, denseFfn, false);

        // Layer 1: NoPE Sparse-MQA + DSA indexer + Shortcut Latent MoE
        addNorm(w, "blk.1.attn_norm", hidden);
        addNorm(w, "blk.1.ffn_norm", hidden);
        addNorm(w, "blk.1.ffn_pre_exp_norm", hidden);
        w.put("blk.1.hc_attn_read.weight", Nd4j.valueArrayOf(new long[]{streams}, 0.5f, DataType.FLOAT));
        w.put("blk.1.hc_attn_write.weight", Nd4j.valueArrayOf(new long[]{streams}, 1.0f, DataType.FLOAT));
        w.put("blk.1.hc_attn_mix.weight", Nd4j.eye(streams).castTo(DataType.FLOAT));
        w.put("blk.1.hc_ffn_read.weight", Nd4j.valueArrayOf(new long[]{streams}, 0.5f, DataType.FLOAT));
        w.put("blk.1.hc_ffn_write.weight", Nd4j.valueArrayOf(new long[]{streams}, 1.0f, DataType.FLOAT));
        w.put("blk.1.hc_ffn_mix.weight", Nd4j.eye(streams).castTo(DataType.FLOAT));
        w.put("blk.1.hc_moe_read.weight", Nd4j.valueArrayOf(new long[]{streams}, 0.5f, DataType.FLOAT));
        addLinear(w, "blk.1.attn_q", heads * headDim, hidden, false);
        addLinear(w, "blk.1.attn_k", kvHeads * headDim, hidden, false);
        addLinear(w, "blk.1.attn_v", kvHeads * headDim, hidden, false);
        addLinear(w, "blk.1.attn_output", hidden, heads * headDim, false);
        addLayerNorm(w, "blk.1.indexer.q_norm", hidden);
        addLayerNorm(w, "blk.1.indexer.k_norm", idxDim);
        addLinear(w, "blk.1.indexer.attn_q_b", idxHeads * idxDim, hidden, false);
        addLinear(w, "blk.1.indexer.attn_k", idxDim, hidden, false);
        addLinear(w, "blk.1.indexer.proj", idxHeads, hidden, false);
        addLinear(w, "blk.1.ffn_gate_inp", nExperts, hidden, false);
        w.put("blk.1.ffn_exp_probs_b.bias", Nd4j.zeros(DataType.FLOAT, nExperts));
        addLinear(w, "blk.1.ffn_latent_down", expLatent, hidden, false);
        addNorm(w, "blk.1.ffn_routed_norm", expLatent);
        addLinear(w, "blk.1.ffn_latent_up", hidden, expLatent, false);
        addLinear(w, "blk.1.ffn_up_shexp", expFfn, hidden, false);
        addLinear(w, "blk.1.ffn_down_shexp", hidden, expFfn, false);
        w.put("blk.1.ffn_up_exps.weight", rand(nExperts, expFfn, expLatent));
        w.put("blk.1.ffn_down_exps.weight", rand(nExperts, expLatent, expFfn));

        Map<String, Object> raw = new LinkedHashMap<>();
        raw.put("nemochonk.block_count", 2);
        raw.put("nemochonk.attention.head_count_kv", new int[]{0, kvHeads});
        raw.put("nemochonk.feed_forward_length", new int[]{denseFfn, 0});
        raw.put("nemochonk.expert_feed_forward_length", new int[]{0, expFfn});
        raw.put("nemochonk.attention.indexer.head_count", idxHeads);
        raw.put("nemochonk.attention.indexer.key_length", idxDim);
        raw.put("nemochonk.attention.indexer.top_k", 4);
        raw.put("nemochonk.ssm.conv_kernel", convK);
        raw.put("nemochonk.ssm.inner_size", gdpHeads * gdpVDim);
        raw.put("nemochonk.ssm.state_size", gdpQkDim);
        raw.put("nemochonk.ssm.time_step_rank", gdpHeads);
        raw.put("nemochonk.ssm.group_count", gdpHeads);
        raw.put("nemochonk.ssm.householder_count", householder);
        raw.put("nemochonk.hyper_connection.count", streams);
        raw.put("nemochonk.moe_latent_size", expLatent);
        raw.put("nemochonk.expert_weights_scale", 3.16);
        raw.put("nemochonk.expert_weights_norm", true);
        raw.put("nemochonk.router_bias_space", "score");

        GGMLMetadata metadata = GGMLMetadata.builder()
                .architecture("nemochonk")
                .numLayers(2)
                .hiddenSize(hidden)
                .intermediateSize(denseFfn)
                .numAttentionHeads(heads)
                .numKVHeads(kvHeads)
                .attentionKeyLength(headDim)
                .attentionValueLength(headDim)
                .vocabSize(vocab)
                .contextLength(64)
                .layerNormEpsilon(1e-5f)
                .expertCount(nExperts)
                .expertUsedCount(2)
                .expertFeedForwardLength(expFfn)
                .ssmGroupCount(gdpHeads)
                .ssmTimeStepRank(gdpHeads)
                .rawMetadata(raw)
                .build();

        PackedWeights weights = packEligible(w, GGMLDataType.GGML_TYPE_Q4_K, DataType.HALF);
        assertTrue(weights.packedNames.size() >= 20, "packed: " + weights.packedNames);
        assertPackedAndDenseGraphs(new NemoChonkArchitecture(), metadata, weights,
                ND4JInferenceWeightDataType.INT4, ND4JInferenceWeightDataType.FLOAT16,
                "gdp_q_proj_0", "gdp_out_0", "ffn_up_l0", "mqa_q_l1", "idx_q_proj_l1",
                "moe_latent_down_l1", "moe_sh_up_l1", "logits");
    }

    // ========================================================================
    // Packing (mirrors the converter) and graph assertions
    // ========================================================================

    /** The same weights three ways: packed as the converter stores them, and dense-dequantized. */
    private static final class PackedWeights {
        final Map<String, INDArray> packed;
        final Map<String, INDArray> dense;
        final Set<String> packedNames;

        PackedWeights(Map<String, INDArray> packed, Map<String, INDArray> dense, Set<String> packedNames) {
            this.packed = packed;
            this.dense = dense;
            this.packedNames = Collections.unmodifiableSet(packedNames);
        }
    }

    /**
     * Packs every weight a runtime-quantized import would pack, as {@code GGMLToSameDiffConverter}
     * does (isLinearWeight + hasRuntimePackedRowLayout + the ".__q__" descriptor). A real file only
     * holds quantized blocks for tensors llama.cpp quantized, which are ".weight" tensors. The
     * dense map holds the same values dequantized, so the two graphs differ only in how the
     * projections execute.
     */
    private static PackedWeights packEligible(Map<String, INDArray> source, GGMLDataType type, DataType storage) {
        Map<String, INDArray> packed = new LinkedHashMap<>();
        Map<String, INDArray> dense = new LinkedHashMap<>();
        Set<String> packedNames = new LinkedHashSet<>();
        for (Map.Entry<String, INDArray> entry : source.entrySet()) {
            String name = entry.getKey();
            INDArray weight = entry.getValue();
            if (isRuntimePackable(name, weight, type.getBlockSize())) {
                byte[] blocks = QuantizerFactory.quantize(weight.castTo(DataType.FLOAT).dup('c').data().asFloat(), type);
                packed.put(name, Nd4j.createFromArray(blocks));
                packed.put(name + ".__q__", Nd4j.createFromArray(
                        (long) type.toGgmlQuantType(), weight.size(0), weight.size(1)));
                dense.put(name, DequantizerFactory.dequantizeToArray(blocks, type, weight.shape(), storage));
                packedNames.add(name);
            } else {
                INDArray stored = weight.dataType().isFPType() ? weight.castTo(storage) : weight;
                packed.put(name, stored.dup());
                dense.put(name, stored.dup());
            }
        }
        return new PackedWeights(packed, dense, packedNames);
    }

    /** GGMLToSameDiffConverter.isLinearWeight and hasRuntimePackedRowLayout. */
    private static boolean isRuntimePackable(String name, INDArray weight, int blockSize) {
        String lower = name.toLowerCase(Locale.ROOT);
        return name.endsWith(".weight")
                && weight.rank() == 2
                && !lower.contains("embd")
                && !lower.contains("embedding")
                && weight.size(1) % blockSize == 0;
    }

    private static void assertPackedAndDenseGraphs(ModelArchitecture architecture, GGMLMetadata metadata,
                                                   PackedWeights weights,
                                                   ND4JInferenceWeightDataType packedPolicy,
                                                   ND4JInferenceWeightDataType densePolicy,
                                                   String... packedProjectionOutputs) {
        try (SameDiff packedGraph = architecture.buildGraph(metadata, weights.packed,
                     ConversionOptions.forInference(packedPolicy));
             SameDiff denseGraph = architecture.buildGraph(metadata, weights.dense,
                     ConversionOptions.forInference(densePolicy))) {
            assertPackedWeightsOnlyFeedQMatMul(packedGraph, weights.packedNames.size());
            for (String output : packedProjectionOutputs) {
                SameDiffOp op = producer(packedGraph, output);
                assertEquals(QMATMUL, op.getOp().opName(), output + " must run as " + QMATMUL);
                assertEquals(DataType.BYTE, packedGraph.getVariable(op.getInputsToOp().get(1)).dataType(),
                        output + " must read the packed weight");
            }
            assertEquals(0, countOps(denseGraph, QMATMUL), "dense import must not emit " + QMATMUL);
            log.info("{}: {} packed weights, {} {} ops", architecture.getName(),
                    weights.packedNames.size(), countOps(packedGraph, QMATMUL), QMATMUL);
        }
    }

    /**
     * Every BYTE weight in the graph is a packed GGML tensor. Only ggml_qmatmul can read it; any
     * other consumer (a dense matmul, permute, cast, reshape) means a projection bypassed
     * QuantizedLinear. The count check catches a packed tensor that never made it into the graph.
     */
    private static void assertPackedWeightsOnlyFeedQMatMul(SameDiff sd, int expectedPackedWeights) {
        List<String> packedVariables = new ArrayList<>();
        for (Variable variable : sd.getVariables().values()) {
            SDVariable sdVariable = variable.getVariable();
            VariableType type = sdVariable.getVariableType();
            if (sdVariable.dataType() != DataType.BYTE
                    || (type != VariableType.VARIABLE && type != VariableType.CONSTANT)) {
                continue;
            }
            packedVariables.add(sdVariable.name());
            List<String> consumers = variable.getInputsForOp();
            assertTrue(consumers != null && !consumers.isEmpty(),
                    "packed weight " + sdVariable.name() + " has no consumer");
            for (String consumer : consumers) {
                String opName = sd.getOps().get(consumer).getOp().opName();
                assertEquals(QMATMUL, opName, "packed weight " + sdVariable.name() + " feeds " + consumer
                        + " (" + opName + "), which cannot read GGML blocks");
            }
        }
        assertEquals(expectedPackedWeights, packedVariables.size(),
                "packed weight variables in graph: " + packedVariables);
    }

    private static SameDiffOp producer(SameDiff sd, String variable) {
        assertNotNull(sd.getVariable(variable), variable + " is not in the graph");
        String opName = sd.getVariables().get(variable).getOutputOfOp();
        assertNotNull(opName, variable + " is not an op output");
        return sd.getOps().get(opName);
    }

    private static long countOps(SameDiff sd, String opName) {
        return sd.getOps().values().stream().filter(op -> opName.equals(op.getOp().opName())).count();
    }

    // ========================================================================
    // Synthetic weights
    // ========================================================================

    private static GGMLMetadata metadata(String architecture, int layers, int hidden, int intermediate,
                                         int heads, int kvHeads, int headDim, int vocab, List<String> layerTypes) {
        GGMLMetadata metadata = GGMLMetadata.builder()
                .architecture(architecture)
                .numLayers(layers)
                .hiddenSize(hidden)
                .intermediateSize(intermediate)
                .numAttentionHeads(heads)
                .numKVHeads(kvHeads)
                .attentionKeyLength(headDim)
                .ropeDimensionCount(headDim)
                .vocabSize(vocab)
                .contextLength(128)
                .layerNormEpsilon(1e-6f)
                .build();
        if (layerTypes != null) {
            metadata.setLayerTypes(new ArrayList<>(layerTypes));
        }
        return metadata;
    }

    private static INDArray rand(long... shape) {
        return Nd4j.randn(DataType.FLOAT, shape).muli(0.02);
    }

    private static void addLinear(Map<String, INDArray> w, String prefix, int out, int in, boolean bias) {
        w.put(prefix + ".weight", rand(out, in));
        if (bias) {
            w.put(prefix + ".bias", Nd4j.zeros(DataType.FLOAT, out));
        }
    }

    private static void addNorm(Map<String, INDArray> w, String prefix, int dim) {
        w.put(prefix + ".weight", Nd4j.ones(DataType.FLOAT, dim));
    }

    private static void addLayerNorm(Map<String, INDArray> w, String prefix, int dim) {
        addNorm(w, prefix, dim);
        w.put(prefix + ".bias", Nd4j.zeros(DataType.FLOAT, dim));
    }

    /** ViT block: LayerNorm, biased Q/K/V/O, LayerNorm, biased GELU MLP (GGUF names). */
    private static void addVisionBlock(Map<String, INDArray> w, String prefix, String preAttnNorm,
                                       String preFfnNorm, int hidden, int intermediate) {
        addLayerNorm(w, prefix + "." + preAttnNorm, hidden);
        for (String projection : new String[]{"attn_q", "attn_k", "attn_v", "attn_output"}) {
            addLinear(w, prefix + "." + projection, hidden, hidden, true);
        }
        addLayerNorm(w, prefix + "." + preFfnNorm, hidden);
        addLinear(w, prefix + ".ffn_up", intermediate, hidden, true);
        addLinear(w, prefix + ".ffn_down", hidden, intermediate, true);
    }

    private static void addAttention(Map<String, INDArray> w, String prefix, int hidden,
                                     int heads, int kvHeads, int headDim) {
        addLinear(w, prefix + ".attn_q", heads * headDim, hidden, false);
        addLinear(w, prefix + ".attn_k", kvHeads * headDim, hidden, false);
        addLinear(w, prefix + ".attn_v", kvHeads * headDim, hidden, false);
        addLinear(w, prefix + ".attn_output", hidden, heads * headDim, false);
    }

    private static void addSwiGLU(Map<String, INDArray> w, String prefix, int hidden, int intermediate) {
        addLinear(w, prefix + ".ffn_gate", intermediate, hidden, false);
        addLinear(w, prefix + ".ffn_up", intermediate, hidden, false);
        addLinear(w, prefix + ".ffn_down", hidden, intermediate, false);
    }

    /** LLaMA-style decoder in GGUF names: token_embd, blk.N.*, output_norm, output. */
    private static void addDecoder(Map<String, INDArray> w, int layers, int hidden, int heads, int kvHeads,
                                   int headDim, int intermediate, int vocab) {
        w.put("token_embd.weight", rand(vocab, hidden));
        for (int layer = 0; layer < layers; layer++) {
            String prefix = "blk." + layer;
            addNorm(w, prefix + ".attn_norm", hidden);
            addAttention(w, prefix, hidden, heads, kvHeads, headDim);
            addNorm(w, prefix + ".ffn_norm", hidden);
            addSwiGLU(w, prefix, hidden, intermediate);
        }
        addNorm(w, "output_norm", hidden);
        addLinear(w, "output", vocab, hidden, false);
    }

    /** Whisper attention: biased query/value/out, unbiased key. */
    private static void addWhisperAttention(Map<String, INDArray> w, String prefix, int hidden) {
        addLinear(w, prefix + ".query", hidden, hidden, true);
        addLinear(w, prefix + ".key", hidden, hidden, false);
        addLinear(w, prefix + ".value", hidden, hidden, true);
        addLinear(w, prefix + ".out", hidden, hidden, true);
    }
}
