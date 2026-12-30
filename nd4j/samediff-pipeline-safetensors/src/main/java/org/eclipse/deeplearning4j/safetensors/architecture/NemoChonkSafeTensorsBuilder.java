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

package org.eclipse.deeplearning4j.safetensors.architecture;

import lombok.extern.slf4j.Slf4j;
import org.bytedeco.javacpp.BytePointer;
import org.eclipse.deeplearning4j.pipeline.PipelineLoader;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.ggml.architecture.NemoChonkArchitecture;
import org.nd4j.ggml.architecture.QuantizedLinear;
import org.nd4j.ggml.convert.ConversionOptions;
import org.nd4j.ggml.format.GGMLMetadata;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.concurrency.AffinityManager;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.ops.transforms.Transforms;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Set;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/**
 * SafeTensors architecture builder for Mistral 5 / NemoChonk models:
 * <ul>
 *   <li>Base Mistral checkpoints ({@code mistralai/NemoChonk-Nano-95B-A7B-Preview},
 *       {@code mistralai/NemoChonk-Flash-422B-A24B-Preview}): {@code params.json} +
 *       {@code consolidated.safetensors.index.json} + Megatron layer naming + BF16 dense trunk +
 *       packed MXFP4 routed experts ({@code PackMxfp4RoutedExperts: true}).</li>
 *   <li>NVFP4-Spark checkpoints ({@code elisepaul/NemoChonk-Nano-95B-A7B-Preview-NVFP4-Spark} and the
 *       {@code nemochonk-fast-inference} 56-byte {@code config.json} shim): {@code dense_nvfp4: true}
 *       with {@code prefix.weight} ({@code U8}, {@code [N, K/2]}), {@code prefix.weight_scale}
 *       ({@code F8_E4M3}, {@code [N, K/16]}), and reciprocal {@code prefix.weight_global_scale}
 *       ({@code F32} divisor), mapped natively onto {@code modelopt_nvfp4_linear} with zero
 *       double-quantization and tolerating the known unindexed orphan {@code mtp_linear.qscale_weight}.</li>
 * </ul>
 */
@Slf4j
public class NemoChonkSafeTensorsBuilder implements SafeTensorsArchitecture {

    private static final Set<String> SUPPORTED = Set.of(
            "nemochonk",
            "nemo_chonk",
            "nemo-chonk",
            "mistral5",
            "mistral_5",
            "mistral-5",
            "NemoChonkForConditionalGeneration",
            "NemoChonkForCausalLM",
            "Mistral5ForConditionalGeneration",
            "Mistral5ForCausalLM"
    );

    private static final Pattern BLOCK_PATTERN = Pattern.compile("[M*][-E]?");

    /** OCP E2M1 codebook matching {@code kvalues_mxfp4 / 2.0f}. */
    private static final float[] E2M1_TABLE = {
            0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
            -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
    };

    @Override
    public String getName() {
        return "nemochonk";
    }

    @Override
    public Set<String> getSupportedArchitectures() {
        return SUPPORTED;
    }

    @Override
    public boolean canHandle(Map<String, Object> config) {
        if (config == null || config.isEmpty()) {
            return false;
        }
        Object archField = config.get("architectures");
        if (archField instanceof List) {
            for (Object a : (List<?>) archField) {
                if (a != null) {
                    String norm = a.toString().toLowerCase(Locale.ROOT);
                    if (norm.contains("nemochonk") || norm.contains("mistral5")) {
                        return true;
                    }
                }
            }
        }
        Object modelType = config.get("model_type");
        if (modelType != null) {
            String mt = modelType.toString().toLowerCase(Locale.ROOT);
            if (mt.contains("nemochonk") || mt.contains("mistral5") || mt.equals("mistral_5")) {
                return true;
            }
        }
        // Mistral native params.json detection (no config.json required)
        return config.containsKey("hybrid_layer_pattern")
                && config.get("gdp") instanceof Map
                && config.get("residual") instanceof Map;
    }

    @Override
    public boolean shouldLoadTensor(String tensorName, Map<String, Object> config) {
        if (tensorName == null) {
            return false;
        }
        // Skip Pixtral vision encoder and multimodal adapter weights when loading the text decoder.
        if (tensorName.startsWith("vision_encoder.")
                || tensorName.startsWith("vision_language_adapter.")
                || tensorName.startsWith("patch_merger.")
                || tensorName.startsWith("pre_mm_projector_norm.")
                || tensorName.startsWith("mm_embeddings.")
                || tensorName.startsWith("model.vision_tower.")
                || tensorName.startsWith("model.multi_modal_projector.")) {
            return false;
        }
        // Skip calibration-only MXFP8 qscale_weight tensors (including the unindexed orphan
        // mtp_linear.qscale_weight in NVFP4-Spark shard 1) and dynamic activation scales.
        return !tensorName.endsWith(".qscale_weight")
                && !tensorName.endsWith(".input_global_scale")
                && !tensorName.endsWith(".input_scale")
                && !tensorName.endsWith(".k_scale")
                && !tensorName.endsWith(".v_scale");
    }

    @Override
    public Map<String, String> getWeightNameMappings() {
        Map<String, String> m = new LinkedHashMap<>();
        m.put("tok_embeddings.weight", "token_embd.weight");
        m.put("norm.weight", "output_norm.weight");
        m.put("output.weight", "output.weight");
        m.put("wide_residual_readout.read_logit", "hc_head_read.weight");
        m.put("layers.{layer}.attention_norm.weight", "blk.{layer}.attn_norm.weight");
        m.put("layers.{layer}.attention.wq.weight", "blk.{layer}.attn_q.weight");
        m.put("layers.{layer}.attention.wk.weight", "blk.{layer}.attn_k.weight");
        m.put("layers.{layer}.attention.wv.weight", "blk.{layer}.attn_v.weight");
        m.put("layers.{layer}.attention.wo.weight", "blk.{layer}.attn_output.weight");
        m.put("layers.{layer}.attention.wo_gate.weight", "blk.{layer}.attn_gate.weight");
        m.put("layers.{layer}.attention.w_decay.weight", "blk.{layer}.ssm_alpha.weight");
        m.put("layers.{layer}.attention.w_beta.weight", "blk.{layer}.ssm_beta.weight");
        m.put("layers.{layer}.attention.o_norm.weight", "blk.{layer}.ssm_norm.weight");
        m.put("layers.{layer}.ffn_norm.weight", "blk.{layer}.ffn_norm.weight");
        m.put("layers.{layer}.ffn.ffn.w1.weight", "blk.{layer}.ffn_up.weight");
        m.put("layers.{layer}.ffn.ffn.w2.weight", "blk.{layer}.ffn_down.weight");
        m.put("layers.{layer}.gate.weight", "blk.{layer}.ffn_gate_inp.weight");
        m.put("layers.{layer}.routed_expert_down_proj.weight", "blk.{layer}.ffn_latent_down.weight");
        m.put("layers.{layer}.routed_expert_norm.weight", "blk.{layer}.ffn_routed_norm.weight");
        m.put("layers.{layer}.routed_expert_up_proj.weight", "blk.{layer}.ffn_latent_up.weight");
        m.put("layers.{layer}.shared_experts.w1.weight", "blk.{layer}.ffn_up_shexp.weight");
        m.put("layers.{layer}.shared_experts.w2.weight", "blk.{layer}.ffn_down_shexp.weight");
        return m;
    }

    @Override
    public SameDiff buildGraph(Map<String, INDArray> weights, Map<String, Object> config) {
        return buildGraph(weights, config, null);
    }

    @Override
    public SameDiff buildGraph(Map<String, INDArray> weights, Map<String, Object> config,
                               PipelineLoader.LoadConfig loadConfig) {
        return buildInternal(weights, config, loadConfig, false);
    }

    @Override
    public SameDiff buildGraphOwned(Map<String, INDArray> weights, Map<String, Object> config,
                                    PipelineLoader.LoadConfig loadConfig) {
        return buildInternal(weights, config, loadConfig, true);
    }

    private SameDiff buildInternal(Map<String, INDArray> rawWeights, Map<String, Object> config,
                                   PipelineLoader.LoadConfig loadConfig, boolean releaseConsumed) {
        Map<String, Object> cfg = unwrapConfig(config);
        DataType targetDtype = resolveTargetDtype(loadConfig, rawWeights);

        String pattern = stringVal(cfg, "hybrid_layer_pattern", null);
        if (pattern == null || pattern.isEmpty()) {
            throw new IllegalArgumentException("NemoChonk SafeTensors config is missing hybrid_layer_pattern");
        }
        List<String> blocks = parseHybridPattern(pattern);
        int nSublayers = pattern.length();
        int[] sublayerToBlock = new int[nSublayers];
        int cursor = 0;
        for (int bid = 0; bid < blocks.size(); bid++) {
            String blk = blocks.get(bid);
            for (int c = 0; c < blk.length(); c++) {
                sublayerToBlock[cursor++] = bid;
            }
        }

        boolean hasMtp = rawWeights.containsKey("mtp_linear.weight")
                || rawWeights.containsKey("mtp_layers.0.attention_norm.weight");
        if (hasMtp) {
            blocks.add("*E");
        }

        int numBlocks = blocks.size();
        int dim = intVal(cfg, "dim", intVal(cfg, "hidden_size", 3072));
        int nHeads = intVal(cfg, "n_heads", intVal(cfg, "num_attention_heads", 16));
        int nKvHeads = intVal(cfg, "n_kv_heads", intVal(cfg, "num_key_value_heads", 1));
        int headDim = intVal(cfg, "head_dim", dim / Math.max(1, nHeads));
        int hiddenDim = intVal(cfg, "hidden_dim", intVal(cfg, "intermediate_size", dim * 4));
        int vocabSize = intVal(cfg, "vocab_size", 262144);
        int maxPos = intVal(cfg, "max_position_embeddings", 1048576);
        double normEps = doubleVal(cfg, "norm_eps", 1e-5);
        double reluClamp = doubleVal(cfg, "squared_relu_tanh_clamp_scale", 16.0);

        Map<String, Object> gdp = subMap(cfg, "gdp");
        int gdpHeads = intVal(gdp, "n_qk_heads", 24);
        int gdpVHeads = intVal(gdp, "n_v_heads", gdpHeads);
        int gdpQkDim = intVal(gdp, "qk_head_dim", 128);
        int gdpVDim = intVal(gdp, "v_head_dim", 64);
        int gdpConvKernel = intVal(gdp, "conv_kernel_size", 4);
        int numHouseholder = intVal(gdp, "num_householder", 3);
        Map<String, Object> decayCfg = subMap(gdp, "decay");
        double decayMin = decayCfg != null && decayCfg.get("lower_bound") instanceof Number
                ? ((Number) decayCfg.get("lower_bound")).doubleValue() : 0.0;

        Map<String, Object> dsa = subMap(cfg, "dsa");
        int idxHeads = intVal(dsa, "n_heads", 4);
        int idxHeadDim = intVal(dsa, "head_dim", 128);
        int idxTopK = intVal(dsa, "topk", 2048);
        double idxNormEps = doubleVal(dsa, "norm_eps", 1e-6);

        Map<String, Object> moe = subMap(cfg, "moe");
        int numExperts = intVal(moe, "num_experts", 0);
        int numExpertsPerTok = intVal(moe, "num_experts_per_tok", 0);
        int numSharedExperts = intVal(moe, "num_shared_experts", 1);
        int expertHiddenDim = intVal(moe, "expert_hidden_dim", 0);
        int expertLatentDim = intVal(moe, "expert_latent_dim", 0);
        double routedScale = doubleVal(moe, "routed_scale", 1.0);
        String renormStrategy = stringVal(moe, "renorm_strategy", "NORMALIZED_SIGMOID");
        boolean expertWeightsNorm = "NORMALIZED_SIGMOID".equalsIgnoreCase(renormStrategy);
        String routerBiasSpace = stringVal(moe, "router_bias_space", "score");

        Map<String, Object> residual = subMap(cfg, "residual");
        Map<String, Object> wideResidual = subMap(residual, "wide_residual");
        int numStreams = intVal(wideResidual, "num_residuals", 3);
        Map<String, Object> retention = subMap(wideResidual, "retention");
        float maxForget = (float) doubleVal(retention, "max_forget", 0.1);

        // Normalize all Megatron layers.{sublayer}.* and mtp_layers.0.* names to block-indexed layers.{bid}.*
        Map<String, INDArray> blockWeights = normalizeToBlockNames(rawWeights, sublayerToBlock, numBlocks - 1);

        // Build per-layer metadata arrays matching llama.cpp conversion/nemochonk.py
        int[] kvHeadsPerLayer = new int[numBlocks];
        int[] denseFfnPerLayer = new int[numBlocks];
        int[] expFfnPerLayer = new int[numBlocks];
        for (int bid = 0; bid < numBlocks; bid++) {
            String blk = blocks.get(bid);
            kvHeadsPerLayer[bid] = blk.indexOf('M') >= 0 ? 0 : nKvHeads;
            denseFfnPerLayer[bid] = blk.indexOf('-') >= 0 ? hiddenDim : 0;
            expFfnPerLayer[bid] = blk.indexOf('E') >= 0 ? expertHiddenDim : 0;
        }

        // Translate into canonical NemoChonk GGUF weight map
        Map<String, INDArray> ggufWeights = new LinkedHashMap<>();
        putTensor(ggufWeights, "token_embd.weight",
                findFirst(blockWeights, "tok_embeddings.weight", "model.embed_tokens.weight"),
                targetDtype, false);
        putTensor(ggufWeights, "output_norm.weight",
                findFirst(blockWeights, "norm.weight", "model.norm.weight"),
                DataType.FLOAT, false);
        putWideRead(ggufWeights, "hc_head_read.weight",
                findFirst(blockWeights, "wide_residual_readout.read_logit", "wide_residual_readout.read_logit.weight"));
        putLinear(ggufWeights, blockWeights, "output.weight", targetDtype, releaseConsumed, 0, 0,
                "output", "lm_head");

        int numTrunk = hasMtp ? numBlocks - 1 : numBlocks;
        for (int bid = 0; bid < numBlocks; bid++) {
            String lp = "layers." + bid + ".";
            String bp = "blk." + bid + ".";
            String blk = blocks.get(bid);
            boolean isMtp = bid >= numTrunk;

            putTensor(ggufWeights, bp + "attn_norm.weight",
                    blockWeights.get(lp + "attention_norm.weight"), DataType.FLOAT, false);
            if (!isMtp) {
                putWideRead(ggufWeights, bp + "hc_attn_read.weight",
                        findFirst(blockWeights, lp + "attention_connection.reader.read_logit",
                                lp + "attention_connection.reader.read_logit.weight"));
                putWideWrite(ggufWeights, bp + "hc_attn_write.weight",
                        findFirst(blockWeights, lp + "attention_connection.writer.write_logit",
                                lp + "attention_connection.writer.write_logit.weight"));
                putWideMix(ggufWeights, bp + "hc_attn_mix.weight",
                        findFirst(blockWeights, lp + "attention_connection.writer.discount.retention_logit",
                                lp + "attention_connection.writer.discount.retention_logit.weight"),
                        maxForget);
            }

            if (blk.indexOf('M') >= 0) {
                // GDP linear attention: reorder rows of wk, wv, w_beta, k_conv1d, v_conv1d from (H, r, ...) -> (r, H, ...)
                putLinear(ggufWeights, blockWeights, bp + "attn_q.weight", targetDtype, releaseConsumed, 0, 0,
                        lp + "attention.wq");
                putLinear(ggufWeights, blockWeights, bp + "attn_k.weight", targetDtype, releaseConsumed,
                        gdpHeads, numHouseholder, lp + "attention.wk");
                putLinear(ggufWeights, blockWeights, bp + "attn_v.weight", targetDtype, releaseConsumed,
                        gdpHeads, numHouseholder, lp + "attention.wv");
                putLinear(ggufWeights, blockWeights, bp + "attn_gate.weight", targetDtype, releaseConsumed, 0, 0,
                        lp + "attention.wo_gate");
                putLinear(ggufWeights, blockWeights, bp + "attn_output.weight", targetDtype, releaseConsumed, 0, 0,
                        lp + "attention.wo");
                putLinear(ggufWeights, blockWeights, bp + "ssm_alpha.weight", targetDtype, releaseConsumed, 0, 0,
                        lp + "attention.w_decay");
                putLinear(ggufWeights, blockWeights, bp + "ssm_beta.weight", targetDtype, releaseConsumed,
                        gdpHeads, numHouseholder, lp + "attention.w_beta");

                INDArray aLog = findFirst(blockWeights, lp + "attention.decay.A_log",
                        lp + "attention.decay.A_log.weight");
                if (aLog != null) {
                    INDArray aF32 = aLog.dataType() == DataType.FLOAT ? aLog.dup() : aLog.castTo(DataType.FLOAT);
                    ggufWeights.put(bp + "ssm_a", Transforms.exp(aF32, true).negi());
                }
                INDArray dtBias = findFirst(blockWeights, lp + "attention.decay.dt_bias",
                        lp + "attention.decay.dt_bias.bias");
                putTensor(ggufWeights, bp + "ssm_dt.bias", dtBias, DataType.FLOAT, false);
                putTensor(ggufWeights, bp + "ssm_norm.weight",
                        blockWeights.get(lp + "attention.o_norm.weight"), DataType.FLOAT, false);

                INDArray qConv = blockWeights.get(lp + "attention.q_conv1d.weight");
                INDArray kConv = blockWeights.get(lp + "attention.k_conv1d.weight");
                INDArray vConv = blockWeights.get(lp + "attention.v_conv1d.weight");
                if (qConv != null && kConv != null && vConv != null) {
                    INDArray qC = to2dConv(qConv, targetDtype);
                    INDArray kC = reorderRows(to2dConv(kConv, targetDtype), gdpHeads, numHouseholder);
                    INDArray vC = reorderRows(to2dConv(vConv, targetDtype), gdpHeads, numHouseholder);
                    ggufWeights.put(bp + "ssm_conv1d.weight", Nd4j.concat(0, qC, kC, vC));
                }
            } else {
                // NoPE Sparse-MQA + DSA Lightning Indexer
                putLinear(ggufWeights, blockWeights, bp + "attn_q.weight", targetDtype, releaseConsumed, 0, 0,
                        lp + "attention.wq");
                putLinear(ggufWeights, blockWeights, bp + "attn_k.weight", targetDtype, releaseConsumed, 0, 0,
                        lp + "attention.wk");
                putLinear(ggufWeights, blockWeights, bp + "attn_v.weight", targetDtype, releaseConsumed, 0, 0,
                        lp + "attention.wv");
                putLinear(ggufWeights, blockWeights, bp + "attn_output.weight", targetDtype, releaseConsumed, 0, 0,
                        lp + "attention.wo");

                String idxP = lp + "attention.indexer.";
                if (blockWeights.containsKey(idxP + "wk.weight")) {
                    putTensor(ggufWeights, bp + "indexer.q_norm.weight",
                            blockWeights.get(idxP + "q_input_norm.weight"), DataType.FLOAT, false);
                    putTensor(ggufWeights, bp + "indexer.q_norm.bias",
                            blockWeights.get(idxP + "q_input_norm.bias"), DataType.FLOAT, false);
                    putTensor(ggufWeights, bp + "indexer.k_norm.weight",
                            blockWeights.get(idxP + "k_norm.weight"), DataType.FLOAT, false);
                    putTensor(ggufWeights, bp + "indexer.k_norm.bias",
                            blockWeights.get(idxP + "k_norm.bias"), DataType.FLOAT, false);
                    putLinear(ggufWeights, blockWeights, bp + "indexer.attn_q_b.weight", targetDtype,
                            releaseConsumed, 0, 0, idxP + "wq_b");
                    putLinear(ggufWeights, blockWeights, bp + "indexer.attn_k.weight", targetDtype,
                            releaseConsumed, 0, 0, idxP + "wk");
                    putLinear(ggufWeights, blockWeights, bp + "indexer.proj.weight", targetDtype,
                            releaseConsumed, 0, 0, idxP + "weights_proj");
                }
            }

            if (blk.indexOf('-') >= 0 || blk.indexOf('E') >= 0) {
                putTensor(ggufWeights, bp + "ffn_norm.weight",
                        blockWeights.get(lp + "ffn_norm.weight"), DataType.FLOAT, false);
                if (!isMtp) {
                    putWideRead(ggufWeights, bp + "hc_ffn_read.weight",
                            findFirst(blockWeights, lp + "ffn_connection.reader.read_logit",
                                    lp + "ffn_connection.reader.read_logit.weight"));
                    putWideWrite(ggufWeights, bp + "hc_ffn_write.weight",
                            findFirst(blockWeights, lp + "ffn_connection.writer.write_logit",
                                    lp + "ffn_connection.writer.write_logit.weight"));
                    putWideMix(ggufWeights, bp + "hc_ffn_mix.weight",
                            findFirst(blockWeights, lp + "ffn_connection.writer.discount.retention_logit",
                                    lp + "ffn_connection.writer.discount.retention_logit.weight"),
                            maxForget);
                }

                if (blk.indexOf('-') >= 0) {
                    putLinear(ggufWeights, blockWeights, bp + "ffn_up.weight", targetDtype, releaseConsumed, 0, 0,
                            lp + "ffn.ffn.w1", lp + "ffn.w1");
                    putLinear(ggufWeights, blockWeights, bp + "ffn_down.weight", targetDtype, releaseConsumed, 0, 0,
                            lp + "ffn.ffn.w2", lp + "ffn.w2");
                } else {
                    if (!isMtp) {
                        putWideRead(ggufWeights, bp + "hc_moe_read.weight",
                                findFirst(blockWeights, lp + "shortcut_moe_reader.read_logit",
                                        lp + "shortcut_moe_reader.read_logit.weight"));
                    }
                    putTensor(ggufWeights, bp + "ffn_pre_exp_norm.weight",
                            blockWeights.get(lp + "shortcut_moe_pre_norm.weight"), DataType.FLOAT, false);
                    putLinear(ggufWeights, blockWeights, bp + "ffn_gate_inp.weight", targetDtype,
                            releaseConsumed, 0, 0, lp + "gate", lp + "ffn.gate");
                    INDArray routerBias = findFirst(blockWeights, lp + "router_biases",
                            lp + "router_biases.bias", lp + "ffn.router_biases");
                    putTensor(ggufWeights, bp + "ffn_exp_probs_b.bias", routerBias, DataType.FLOAT, false);
                    putLinear(ggufWeights, blockWeights, bp + "ffn_latent_down.weight", targetDtype,
                            releaseConsumed, 0, 0, lp + "routed_expert_down_proj", lp + "ffn.routed_expert_down_proj");
                    putTensor(ggufWeights, bp + "ffn_routed_norm.weight",
                            findFirst(blockWeights, lp + "routed_expert_norm.weight",
                                    lp + "ffn.routed_expert_norm.weight"),
                            DataType.FLOAT, false);
                    putLinear(ggufWeights, blockWeights, bp + "ffn_latent_up.weight", targetDtype,
                            releaseConsumed, 0, 0, lp + "routed_expert_up_proj", lp + "ffn.routed_expert_up_proj");
                    putLinear(ggufWeights, blockWeights, bp + "ffn_up_shexp.weight", targetDtype,
                            releaseConsumed, 0, 0, lp + "shared_experts.w1", lp + "ffn.shared_experts.w1");
                    putLinear(ggufWeights, blockWeights, bp + "ffn_down_shexp.weight", targetDtype,
                            releaseConsumed, 0, 0, lp + "shared_experts.w2", lp + "ffn.shared_experts.w2");

                    // Stack routed experts (MXFP4 packed or dense floating-point)
                    stackRoutedExperts(ggufWeights, blockWeights, lp, bp, numExperts,
                            expertHiddenDim, expertLatentDim, targetDtype, releaseConsumed);
                }
            }
        }

        if (hasMtp) {
            String np = "blk." + numTrunk + ".nextn.";
            putLinear(ggufWeights, blockWeights, np + "eh_proj.weight", targetDtype, releaseConsumed, 0, 0,
                    "mtp_linear");
            if (blockWeights.containsKey("mtp_fc_3tap.weight")) {
                putLinear(ggufWeights, blockWeights, np + "fc_3tap.weight", targetDtype, releaseConsumed, 0, 0,
                        "mtp_fc_3tap");
            }
            putTensor(ggufWeights, np + "enorm.weight", blockWeights.get("mtp_norm_e.weight"), DataType.FLOAT, false);
            putTensor(ggufWeights, np + "hnorm.weight", blockWeights.get("mtp_norm_h.weight"), DataType.FLOAT, false);
            putTensor(ggufWeights, np + "shared_head_norm.weight",
                    blockWeights.get("mtp_norm.weight"), DataType.FLOAT, false);
        }

        Map<String, Object> metaMap = new LinkedHashMap<>();
        metaMap.put("general.architecture", "nemochonk");
        metaMap.put("nemochonk.block_count", numBlocks);
        metaMap.put("nemochonk.embedding_length", dim);
        metaMap.put("nemochonk.attention.head_count", nHeads);
        metaMap.put("nemochonk.attention.head_count_kv", kvHeadsPerLayer);
        metaMap.put("nemochonk.attention.key_length", headDim);
        metaMap.put("nemochonk.attention.value_length", headDim);
        metaMap.put("nemochonk.context_length", maxPos);
        metaMap.put("nemochonk.attention.layer_norm_rms_epsilon", normEps);
        metaMap.put("nemochonk.attention.layer_norm_epsilon", idxNormEps);
        metaMap.put("nemochonk.attention.indexer.head_count", idxHeads);
        metaMap.put("nemochonk.attention.indexer.key_length", idxHeadDim);
        metaMap.put("nemochonk.attention.indexer.top_k", idxTopK);
        metaMap.put("nemochonk.ssm.conv_kernel", gdpConvKernel);
        metaMap.put("nemochonk.ssm.inner_size", gdpVHeads * gdpVDim);
        metaMap.put("nemochonk.ssm.state_size", gdpQkDim);
        metaMap.put("nemochonk.ssm.time_step_rank", gdpVHeads);
        metaMap.put("nemochonk.ssm.group_count", gdpHeads);
        metaMap.put("nemochonk.ssm.householder_count", numHouseholder);
        if (decayMin < 0.0) {
            metaMap.put("nemochonk.ssm.decay_min", decayMin);
        }
        metaMap.put("nemochonk.hyper_connection.count", numStreams);
        metaMap.put("nemochonk.feed_forward_length", denseFfnPerLayer);
        metaMap.put("nemochonk.expert_feed_forward_length", expFfnPerLayer);
        metaMap.put("nemochonk.expert_count", numExperts);
        metaMap.put("nemochonk.expert_used_count", numExpertsPerTok);
        metaMap.put("nemochonk.expert_shared_count", numSharedExperts);
        metaMap.put("nemochonk.moe_latent_size", expertLatentDim);
        metaMap.put("nemochonk.expert_weights_scale", routedScale);
        metaMap.put("nemochonk.expert_weights_norm", expertWeightsNorm);
        metaMap.put("nemochonk.expert_gating_func", 2);
        metaMap.put("nemochonk.router_bias_space", routerBiasSpace);
        metaMap.put("nemochonk.relu_clamp", reluClamp);
        if (hasMtp) {
            metaMap.put("nemochonk.nextn_predict_layers", 1);
        }

        GGMLMetadata metadata = GGMLMetadata.builder()
                .architecture("nemochonk")
                .numLayers(numBlocks)
                .hiddenSize(dim)
                .intermediateSize(hiddenDim)
                .numAttentionHeads(nHeads)
                .numKVHeads(nKvHeads)
                .attentionKeyLength(headDim)
                .attentionValueLength(headDim)
                .vocabSize(vocabSize)
                .contextLength(maxPos)
                .layerNormEpsilon((float) normEps)
                .expertCount(numExperts)
                .expertUsedCount(numExpertsPerTok)
                .expertFeedForwardLength(expertHiddenDim)
                .ssmGroupCount(gdpHeads)
                .ssmTimeStepRank(gdpVHeads)
                .rawMetadata(metaMap)
                .build();

        ConversionOptions convOpts = ConversionOptions.builder()
                .targetDataType(targetDtype)
                .build();

        return new NemoChonkArchitecture().buildGraph(metadata, ggufWeights, convOpts);
    }

    // -------------------------------------------------------------------------
    // Weight translation helpers
    // -------------------------------------------------------------------------

    static List<String> parseHybridPattern(String pattern) {
        List<String> blocks = new ArrayList<>();
        Matcher m = BLOCK_PATTERN.matcher(pattern);
        StringBuilder reconstructed = new StringBuilder();
        while (m.find()) {
            String tok = m.group();
            blocks.add(tok);
            reconstructed.append(tok);
        }
        if (!reconstructed.toString().equals(pattern)) {
            throw new IllegalArgumentException("Invalid NemoChonk hybrid_layer_pattern: " + pattern);
        }
        return blocks;
    }

    private static Map<String, INDArray> normalizeToBlockNames(Map<String, INDArray> rawWeights,
                                                               int[] sublayerToBlock, int mtpBlockIdx) {
        Map<String, INDArray> normalized = new LinkedHashMap<>(rawWeights.size());
        for (Map.Entry<String, INDArray> e : rawWeights.entrySet()) {
            String name = e.getKey();
            if (name.startsWith("mtp_layers.0.")) {
                name = "layers." + mtpBlockIdx + "." + name.substring("mtp_layers.0.".length());
            } else if (name.startsWith("layers.")) {
                int dot2 = name.indexOf('.', "layers.".length());
                if (dot2 > 0) {
                    int subIdx = Integer.parseInt(name.substring("layers.".length(), dot2));
                    if (subIdx >= 0 && subIdx < sublayerToBlock.length) {
                        name = "layers." + sublayerToBlock[subIdx] + name.substring(dot2);
                    }
                }
            }
            normalized.put(name, e.getValue());
        }
        return normalized;
    }

    private static void putLinear(Map<String, INDArray> out, Map<String, INDArray> src,
                                  String canonicalKey, DataType targetDtype, boolean releaseConsumed,
                                  int reorderHeads, int reorderSteps, String... bases) {
        for (String base : bases) {
            INDArray w = src.get(base + ".weight");
            if (w == null) {
                continue;
            }
            INDArray nvScale = src.get(base + ".weight_scale");
            INDArray nvGlobal = src.get(base + ".weight_global_scale");
            // 1. NemoChonk NVFP4-Spark dense_nvfp4: U8 weight [N, K/2] + F8_E4M3 weight_scale [N, K/16]
            //    + F32 reciprocal weight_global_scale (decoded = val * block_scale / global_scale).
            //    Maps directly onto ModelOptNvfp4Linear (val * block_scale * global_mul) with 1/global_scale.
            if (w.dataType() == DataType.UINT8 && nvScale != null && nvGlobal != null) {
                float rawDivisor = nvGlobal.getFloat(0);
                if (!Float.isFinite(rawDivisor) || rawDivisor <= 0.0f) {
                    throw new IllegalArgumentException(
                            "Invalid dense_nvfp4 weight_global_scale for " + base + ": " + rawDivisor);
                }
                INDArray packedW = w;
                INDArray blockS = nvScale;
                if (reorderHeads > 0 && reorderSteps > 1) {
                    // Row-only permutation preserves intra-row packed nibbles and 16-element block scales.
                    packedW = reorderRows(w, reorderHeads, reorderSteps);
                    blockS = reorderRows(nvScale, reorderHeads, reorderSteps);
                }
                sanitizeNvfp4ZeroBlockScales(packedW, blockS);
                out.put(canonicalKey, packedW);
                out.put(canonicalKey + QuantizedLinear.MODELOPT_BLOCK_SCALE, blockS);
                out.put(canonicalKey + QuantizedLinear.MODELOPT_GLOBAL_SCALE,
                        Nd4j.scalar(DataType.FLOAT, 1.0f / rawDivisor));
                if (releaseConsumed) {
                    closeRemoved(src, base + ".weight_global_scale");
                }
                return;
            }
            // 2. NVIDIA ModelOpt NVFP4: U8 weight + F8_E4M3 weight_scale + F32 weight_scale_2 multiplier
            INDArray nvScale2 = src.get(base + ".weight_scale_2");
            if (w.dataType() == DataType.UINT8 && nvScale != null && nvScale2 != null) {
                INDArray packedW = (reorderHeads > 0 && reorderSteps > 1)
                        ? reorderRows(w, reorderHeads, reorderSteps) : w;
                INDArray blockS = (reorderHeads > 0 && reorderSteps > 1)
                        ? reorderRows(nvScale, reorderHeads, reorderSteps) : nvScale;
                sanitizeNvfp4ZeroBlockScales(packedW, blockS);
                INDArray gScalar = nvScale2.rank() == 0
                        ? (nvScale2.dataType() == DataType.FLOAT ? nvScale2 : nvScale2.castTo(DataType.FLOAT))
                        : Nd4j.scalar(DataType.FLOAT, nvScale2.getFloat(0));
                out.put(canonicalKey, packedW);
                out.put(canonicalKey + QuantizedLinear.MODELOPT_BLOCK_SCALE, blockS);
                out.put(canonicalKey + QuantizedLinear.MODELOPT_GLOBAL_SCALE, gScalar);
                return;
            }
            // 3. Dense BF16 / FP16 / FP32
            INDArray dense = w.dataType() == targetDtype ? w : w.castTo(targetDtype);
            if (reorderHeads > 0 && reorderSteps > 1) {
                dense = reorderRows(dense, reorderHeads, reorderSteps);
            }
            out.put(canonicalKey, dense);
            return;
        }
    }

    /**
     * Real NVFP4 checkpoints (e.g. {@code NemoChonk-Nano-95B-A7B-Preview-NVFP4-Spark}, ModelOpt/compressed-tensors)
     * legitimately emit {@code 0x00} (or {@code 0x80} signed zero) {@code F8_E4M3} block scales for all-zero /
     * underflowed 16-element weight blocks. {@code modelopt_nvfp4_linear} enforces a strict positive-finite scale
     * contract (trapping on {@code 0x00}). Replacing any zero block scale with {@code 0x01} (smallest positive finite
     * E4M3 subnormal, {@code 2^-9}) while zeroing its 8 packed E2M1 weight bytes produces exact {@code 0.0f}
     * dequantized weights bit-for-bit without violating {@code ModelOptNvfp4Linear}'s scale contract.
     */
    static void sanitizeNvfp4ZeroBlockScales(INDArray packedW, INDArray blockScale) {
        if (packedW == null || blockScale == null || blockScale.dataType() != DataType.FLOAT8) {
            return;
        }
        long nBlocks = blockScale.length();
        if (nBlocks <= 0 || packedW.length() != nBlocks * 8L) {
            return;
        }
        Nd4j.getAffinityManager().ensureLocation(blockScale, AffinityManager.Location.HOST);
        BytePointer sPtr = new BytePointer(blockScale.data().pointer()).capacity(nBlocks);
        long firstZero = -1;
        for (long i = 0; i < nBlocks; i++) {
            if ((sPtr.get(i) & 0x7F) == 0) {
                firstZero = i;
                break;
            }
        }
        if (firstZero < 0) {
            return;
        }
        Nd4j.getAffinityManager().ensureLocation(packedW, AffinityManager.Location.HOST);
        BytePointer wPtr = new BytePointer(packedW.data().pointer()).capacity(nBlocks * 8L);
        for (long i = firstZero; i < nBlocks; i++) {
            if ((sPtr.get(i) & 0x7F) == 0) {
                sPtr.put(i, (byte) 1);
                long wOff = i * 8L;
                for (int j = 0; j < 8; j++) {
                    wPtr.put(wOff + j, (byte) 0);
                }
            }
        }
        Nd4j.getAffinityManager().tagLocation(blockScale, AffinityManager.Location.HOST);
        Nd4j.getAffinityManager().tagLocation(packedW, AffinityManager.Location.HOST);
    }

    private static void stackRoutedExperts(Map<String, INDArray> out, Map<String, INDArray> src,
                                           String lp, String bp, int numExperts,
                                           int expertHiddenDim, int expertLatentDim,
                                           DataType targetDtype, boolean releaseConsumed) {
        if (numExperts <= 0) {
            return;
        }
        String expPrefix = src.containsKey(lp + "experts.0.w1.weight")
                ? lp + "experts." : lp + "ffn.experts.";
        if (!src.containsKey(expPrefix + "0.w1.weight")) {
            return;
        }
        // Keep SafeTensors PackMxfp4RoutedExperts natively packed (U8 + U8 UE8M0) on GPU — zero CPU
        // dequantization and 4x smaller VRAM; executed directly by native moe_indexed_ffn.
        INDArray w1Zero = src.get(expPrefix + "0.w1.weight");
        INDArray s1Zero = src.get(expPrefix + "0.w1.weight_scale");
        INDArray w2Zero = src.get(expPrefix + "0.w2.weight");
        INDArray s2Zero = src.get(expPrefix + "0.w2.weight_scale");
        if (w1Zero != null && w1Zero.dataType() == DataType.UINT8
                && s1Zero != null && s1Zero.dataType() == DataType.UINT8
                && w2Zero != null && w2Zero.dataType() == DataType.UINT8
                && s2Zero != null && s2Zero.dataType() == DataType.UINT8) {
            out.put(bp + "ffn_up_exps.weight",
                    stackUint8Experts(src, expPrefix, "w1.weight", numExperts, releaseConsumed));
            out.put(bp + "ffn_up_exps.weight_scale",
                    stackUint8Experts(src, expPrefix, "w1.weight_scale", numExperts, releaseConsumed));
            out.put(bp + "ffn_down_exps.weight",
                    stackUint8Experts(src, expPrefix, "w2.weight", numExperts, releaseConsumed));
            out.put(bp + "ffn_down_exps.weight_scale",
                    stackUint8Experts(src, expPrefix, "w2.weight_scale", numExperts, releaseConsumed));
            return;
        }

        INDArray[] w1List = new INDArray[numExperts];
        INDArray[] w2List = new INDArray[numExperts];
        for (int e = 0; e < numExperts; e++) {
            String ep = expPrefix + e + ".";
            w1List[e] = loadExpertMatrix(src, ep + "w1", targetDtype, releaseConsumed);
            w2List[e] = loadExpertMatrix(src, ep + "w2", targetDtype, releaseConsumed);
        }
        out.put(bp + "ffn_up_exps.weight", Nd4j.stack(0, w1List));
        out.put(bp + "ffn_down_exps.weight", Nd4j.stack(0, w2List));
        for (int e = 0; e < numExperts; e++) {
            w1List[e].close();
            w2List[e].close();
        }
    }

    private static INDArray stackUint8Experts(Map<String, INDArray> src, String expPrefix, String suffix,
                                              int numExperts, boolean releaseConsumed) {
        INDArray first = src.get(expPrefix + "0." + suffix);
        if (first == null) {
            throw new IllegalStateException("Missing NemoChonk packed MXFP4 expert tensor: " + expPrefix + "0." + suffix);
        }
        long rows = first.size(0);
        long cols = first.size(1);
        long sliceBytes = rows * cols;
        INDArray stacked = Nd4j.create(DataType.UINT8, numExperts, rows, cols);
        BytePointer dstPtr = new BytePointer(stacked.data().addressPointer());
        byte[] tmp = new byte[(int) sliceBytes];
        for (int e = 0; e < numExperts; e++) {
            String key = expPrefix + e + "." + suffix;
            INDArray t = src.get(key);
            if (t == null || t.dataType() != DataType.UINT8 || t.size(0) != rows || t.size(1) != cols) {
                stacked.close();
                throw new IllegalStateException("Invalid MXFP4 expert tensor at " + key);
            }
            INDArray contig = (t.ordering() == 'c' && !t.isView()) ? t : t.dup('c');
            Nd4j.getAffinityManager().ensureLocation(contig, AffinityManager.Location.HOST);
            new BytePointer(contig.data().addressPointer()).get(tmp);
            dstPtr.position((long) e * sliceBytes).put(tmp);
            if (contig != t) {
                contig.close();
            }
            if (releaseConsumed) {
                closeRemoved(src, key);
            }
        }
        Nd4j.getAffinityManager().tagLocation(stacked, AffinityManager.Location.HOST);
        return stacked;
    }

    private static INDArray loadExpertMatrix(Map<String, INDArray> src, String prefix,
                                             DataType targetDtype, boolean releaseConsumed) {
        INDArray w = src.get(prefix + ".weight");
        if (w == null) {
            throw new IllegalStateException("Missing NemoChonk expert weight: " + prefix + ".weight");
        }
        INDArray scale = src.get(prefix + ".weight_scale");
        if (w.dataType() == DataType.UINT8 && scale != null && scale.dataType() == DataType.UINT8) {
            INDArray decoded = decodeMxfp4Matrix(w, scale, targetDtype);
            if (releaseConsumed) {
                closeRemoved(src, prefix + ".weight");
                closeRemoved(src, prefix + ".weight_scale");
            }
            return decoded;
        }
        return w.dataType() == targetDtype ? w.dup() : w.castTo(targetDtype);
    }

    /**
     * Decode SafeTensors packed MXFP4 ({@code PackMxfp4RoutedExperts: true}):
     * {@code packed} is {@code U8 [rows, cols/2]} (even col in low nibble, odd col in high nibble),
     * {@code scale} is {@code U8 [rows, cols/32]} (one UE8M0 biased exponent per 32-element block).
     */
    static INDArray decodeMxfp4Matrix(INDArray packed, INDArray scale, DataType targetDtype) {
        long rows = packed.size(0);
        long packedCols = packed.size(1);
        long cols = packedCols * 2L;
        long nBlocks = cols / 32L;
        if (cols % 32L != 0 || scale.size(0) != rows || scale.size(1) != nBlocks) {
            throw new IllegalArgumentException("Invalid MXFP4 expert geometry: weight="
                    + Arrays.toString(packed.shape()) + ", scale=" + Arrays.toString(scale.shape()));
        }
        INDArray pContig = packed.ordering() == 'c' && !packed.isView() ? packed : packed.dup('c');
        INDArray sContig = scale.ordering() == 'c' && !scale.isView() ? scale : scale.dup('c');
        Nd4j.getAffinityManager().ensureLocation(pContig, AffinityManager.Location.HOST);
        Nd4j.getAffinityManager().ensureLocation(sContig, AffinityManager.Location.HOST);

        byte[] pBytes = new byte[(int) (rows * packedCols)];
        byte[] sBytes = new byte[(int) (rows * nBlocks)];
        new BytePointer(pContig.data().addressPointer()).get(pBytes);
        new BytePointer(sContig.data().addressPointer()).get(sBytes);
        if (pContig != packed) pContig.close();
        if (sContig != scale) sContig.close();

        float[] out = new float[(int) (rows * cols)];
        int rInt = (int) rows;
        int nbInt = (int) nBlocks;
        int cInt = (int) cols;
        int pcInt = (int) packedCols;
        for (int r = 0; r < rInt; r++) {
            int pRow = r * pcInt;
            int sRow = r * nbInt;
            int oRow = r * cInt;
            for (int b = 0; b < nbInt; b++) {
                int expByte = sBytes[sRow + b] & 0xFF;
                float blockScale = Math.scalb(1.0f, expByte - 127);
                int pBase = pRow + b * 16;
                int oBase = oRow + b * 32;
                for (int j = 0; j < 16; j++) {
                    int v = pBytes[pBase + j] & 0xFF;
                    out[oBase + 2 * j] = E2M1_TABLE[v & 0x0F] * blockScale;
                    out[oBase + 2 * j + 1] = E2M1_TABLE[(v >>> 4) & 0x0F] * blockScale;
                }
            }
        }
        INDArray fp32 = Nd4j.create(out, new long[]{rows, cols}, 'c');
        if (targetDtype == DataType.FLOAT) {
            return fp32;
        }
        INDArray cast = fp32.castTo(targetDtype);
        fp32.close();
        return cast;
    }

    /**
     * Reorder rows from {@code [H, r, inner, cols]} to {@code [r, H, inner, cols]} (flattened back to
     * {@code [rows, cols]}), matching {@code llama.cpp/conversion/nemochonk.py::_reorder_updates}.
     */
    static INDArray reorderRows(INDArray tensor, int heads, int steps) {
        long rows = tensor.size(0);
        long cols = tensor.size(1);
        long group = (long) heads * steps;
        if (rows % group != 0) {
            throw new IllegalArgumentException("Cannot reorder GDP rows: rows=" + rows
                    + " not divisible by heads*steps=" + group);
        }
        long inner = rows / group;
        INDArray contig = tensor.ordering() == 'c' && !tensor.isView() ? tensor : tensor.dup('c');
        INDArray reshaped = contig.reshape('c', heads, steps, inner, cols);
        INDArray permuted = reshaped.permute(1, 0, 2, 3).dup('c');
        INDArray flat = permuted.reshape('c', rows, cols);
        if (contig != tensor) {
            contig.close();
        }
        return flat;
    }

    private static INDArray to2dConv(INDArray conv, DataType targetDtype) {
        INDArray c = conv.rank() == 3 && conv.size(1) == 1
                ? conv.reshape('c', conv.size(0), conv.size(2)) : conv;
        return c.dataType() == targetDtype ? c : c.castTo(targetDtype);
    }

    private static void putWideRead(Map<String, INDArray> out, String key, INDArray logit) {
        if (logit == null) return;
        INDArray f = logit.dataType() == DataType.FLOAT ? logit.dup() : logit.castTo(DataType.FLOAT);
        out.put(key, Transforms.sigmoid(f, true));
    }

    private static void putWideWrite(Map<String, INDArray> out, String key, INDArray logit) {
        if (logit == null) return;
        INDArray f = logit.dataType() == DataType.FLOAT ? logit.dup() : logit.castTo(DataType.FLOAT);
        out.put(key, Transforms.sigmoid(f, true).muli(2.0f));
    }

    private static void putWideMix(Map<String, INDArray> out, String key, INDArray logit, float maxForget) {
        if (logit == null) return;
        INDArray f = logit.dataType() == DataType.FLOAT ? logit.dup() : logit.castTo(DataType.FLOAT);
        int n = (int) f.length();
        float[] diag = new float[n * n];
        for (int i = 0; i < n; i++) {
            float x = f.getFloat(i);
            float sigNeg = (float) (1.0 / (1.0 + Math.exp(x)));
            diag[i * n + i] = 1.0f - maxForget * sigNeg;
        }
        f.close();
        out.put(key, Nd4j.create(diag, new long[]{n, n}, 'c'));
    }

    private static void putTensor(Map<String, INDArray> out, String key, INDArray val,
                                  DataType targetDtype, boolean forceDup) {
        if (val == null) return;
        if (val.dataType() == targetDtype) {
            out.put(key, forceDup ? val.dup() : val);
        } else {
            out.put(key, val.castTo(targetDtype));
        }
    }

    private static INDArray findFirst(Map<String, INDArray> map, String... keys) {
        for (String k : keys) {
            INDArray v = map.get(k);
            if (v != null) return v;
        }
        return null;
    }

    private static void closeRemoved(Map<String, INDArray> map, String key) {
        INDArray removed = map.remove(key);
        if (removed != null && !removed.wasClosed()) {
            removed.close();
        }
    }

    @SuppressWarnings("unchecked")
    private static Map<String, Object> unwrapConfig(Map<String, Object> config) {
        if (config != null && config.get("text_config") instanceof Map
                && !config.containsKey("hybrid_layer_pattern")) {
            return (Map<String, Object>) config.get("text_config");
        }
        return config;
    }

    @SuppressWarnings("unchecked")
    private static Map<String, Object> subMap(Map<String, Object> map, String key) {
        if (map == null) return null;
        Object v = map.get(key);
        return v instanceof Map ? (Map<String, Object>) v : null;
    }

    private static int intVal(Map<String, Object> map, String key, int def) {
        if (map == null) return def;
        Object v = map.get(key);
        return v instanceof Number ? ((Number) v).intValue() : def;
    }

    private static double doubleVal(Map<String, Object> map, String key, double def) {
        if (map == null) return def;
        Object v = map.get(key);
        return v instanceof Number ? ((Number) v).doubleValue() : def;
    }

    private static String stringVal(Map<String, Object> map, String key, String def) {
        if (map == null) return def;
        Object v = map.get(key);
        return v != null ? v.toString() : def;
    }

    private static DataType resolveTargetDtype(PipelineLoader.LoadConfig loadConfig, Map<String, INDArray> weights) {
        if (loadConfig != null && loadConfig.getDataType() != null && !loadConfig.getDataType().trim().isEmpty()) {
            String req = loadConfig.getDataType().trim().toLowerCase(Locale.ROOT);
            switch (req) {
                case "float":
                case "float32":
                case "fp32":
                case "f32":
                    return DataType.FLOAT;
                case "bfloat16":
                case "bf16":
                    return DataType.BFLOAT16;
                case "half":
                case "float16":
                case "fp16":
                case "f16":
                    return DataType.HALF;
                case "double":
                case "float64":
                case "fp64":
                case "f64":
                    return DataType.DOUBLE;
                default:
                    break;
            }
        }
        INDArray emb = weights.get("tok_embeddings.weight");
        if (emb != null && emb.dataType().isFPType()) {
            return emb.dataType();
        }
        return DataType.BFLOAT16;
    }
}
