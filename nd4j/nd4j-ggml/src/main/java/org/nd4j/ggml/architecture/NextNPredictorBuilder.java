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

import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.indexing.NDArrayIndex;

import java.util.HashMap;
import java.util.List;
import java.util.Map;

/**
 * Builds the bundled NextN/MTP predictor branch in the trunk's SameDiff instance and exposes it on the
 * family-independent {@code mtp_*} placeholder ABI consumed by {@code GenerationPipeline}
 * ({@code hasBundledMtpGraph} / {@code prepareBundledMtp}) and the native decode loop.
 *
 * <p>The target and predictor branches share immutable weights but use independent placeholders and
 * therefore independent DSP plans and KV caches. The caller (the trunk architecture) is responsible for the
 * one-position shift during prefill and for carrying the accepted target row between decode windows:
 * the predictor row {@code r} pairs token {@code x_(r+1)} with the post-final-norm trunk hidden state
 * {@code h_r} at RoPE position {@code r} (vLLM {@code deepseek_mtp.py}, {@code glm4_moe_mtp.py}).</p>
 *
 * <p>This class owns everything that is the same for every family; the per-family differences are
 * expressed by an {@link MtpPredictorStrategy}.</p>
 *
 * <p>The token embedding feeds {@code enorm} unmasked at every position, as in the llama.cpp NextN graphs
 * ({@code graph_mtp}). vLLM's {@code deepseek_mtp.py} and {@code glm4_moe_mtp.py} additionally zero it where
 * the position is 0; that changes only the first cached predictor row, so only the acceptance rate and never
 * the verified output.</p>
 */
public final class NextNPredictorBuilder {

    private NextNPredictorBuilder() {
    }

    /**
     * Build the predictor branch.
     *
     * @param architecture trunk architecture that owns RMSNorm construction
     * @param strategy     family-specific predictor definition
     * @param sd           graph that already contains the trunk
     * @param config       trunk configuration; exactly one predictor layer is supported
     * @param weights      logical weight map keyed by GGUF tensor name
     * @param dtype        model working dtype
     * @param tokenEmbed   trunk token-embedding variable (shared with the predictor unless the strategy
     *                     honors {@code nextn.embed_tokens})
     * @param lmHead       trunk output-head variable (shared with the predictor unless the strategy honors
     *                     {@code nextn.shared_head_head})
     * @param outputNames  graph output names to extend with {@code mtp_key_states}, {@code mtp_value_states},
     *                     {@code mtp_hidden_states} and {@code mtp_logits}
     */
    public static void build(LLaMAArchitecture architecture, MtpPredictorStrategy strategy, SameDiff sd,
            ArchitectureConfig config, Map<String, INDArray> weights, DataType dtype,
            SDVariable tokenEmbed, SDVariable lmHead, List<String> outputNames) {

        if (config.getNumMtpLayers() != 1) {
            throw new IllegalStateException(strategy.family()
                    + " native MTP currently requires exactly one predictor layer, found "
                    + config.getNumMtpLayers());
        }

        int layerIdx = config.getNumLayers();
        String prefix = "blk." + layerIdx;
        String nextnPrefix = prefix + ".nextn";
        strategy.validateWeights(config, weights, layerIdx);

        SDVariable inputIds = sd.placeHolder("mtp_input_ids", DataType.INT64, -1, -1);
        SDVariable targetHidden = sd.placeHolder("mtp_target_hidden_states", dtype, -1, -1, config.getHiddenSize());
        SDVariable positionOffset = sd.placeHolder("mtp_position_offset", DataType.INT64);
        SDVariable cachePosition = sd.placeHolder("mtp_cache_position", DataType.INT64);
        SDVariable causalMask = sd.placeHolder("mtp_causal_mask", DataType.FLOAT, -1, -1, -1, -1);
        SDVariable keyCache = sd.placeHolder("mtp_past_key_values.0.key", dtype,
                -1, -1, strategy.kvHeads(config), strategy.keyDim(config));
        SDVariable valueCache = sd.placeHolder("mtp_past_key_values.0.value", dtype,
                -1, -1, strategy.kvHeads(config), strategy.valueDim(config));

        SDVariable embeddingTable = tokenEmbed;
        String nextnEmbeddingKey = nextnPrefix + ".embed_tokens.weight";
        if (strategy.usesNextnEmbedding() && weights.containsKey(nextnEmbeddingKey)) {
            embeddingTable = sd.var("mtp.embed_tokens.weight", weights.get(nextnEmbeddingKey));
        }
        SDVariable tokenHidden = sd.gather("mtp_embedded_storage", embeddingTable, inputIds, 0);
        tokenHidden = GGMLDTypePolicy.castTo(tokenHidden, "mtp_embedded", dtype);
        SDVariable normalizedToken = architecture.buildRMSNorm(sd, tokenHidden, "mtp.enorm",
                nextnPrefix + ".enorm", weights, config, dtype);
        SDVariable normalizedTarget = architecture.buildRMSNorm(sd, targetHidden, "mtp.hnorm",
                nextnPrefix + ".hnorm", weights, config, dtype);
        SDVariable fusedInput = sd.concat("mtp_embedding_hidden_concat", -1,
                normalizedToken, normalizedTarget);

        String projectionKey = nextnPrefix + ".eh_proj.weight";
        SDVariable projection = sd.var("mtp.eh_proj.weight", weights.get(projectionKey));
        SDVariable predictorInput = QuantizedLinear.matMul(sd, "mtp_eh_projected",
                fusedInput, projection, weights, projectionKey, dtype);

        SDVariable predictorHidden = strategy.buildBlock(sd, predictorInput, layerIdx, config, weights, dtype,
                positionOffset, cachePosition, causalMask, keyCache, valueCache);

        // The recursive carry MUST be the POST-norm predictor state: the shared head norm normalizes the
        // predictor block output before the head, and chained drafting consumes the same normalized state
        // (vLLM/llama.cpp return the post-norm hidden from the predictor). A GGUF without a dedicated
        // shared_head_norm uses the trunk output_norm (llama.cpp deepseek2.cpp / glm4-moe.cpp graph_mtp:
        // head_norm_w = layer.nextn.shared_head_norm ? ... : model.output_norm).
        String headNormKey = weights.containsKey(nextnPrefix + ".shared_head_norm.weight")
                ? nextnPrefix + ".shared_head_norm" : "output_norm";
        if (!weights.containsKey(headNormKey + ".weight")) {
            throw new IllegalStateException("Bundled MTP payload is missing required tensor: "
                    + nextnPrefix + ".shared_head_norm.weight (or output_norm.weight)");
        }
        predictorHidden = architecture.buildRMSNorm(sd, predictorHidden,
                "mtp.shared_head.norm", headNormKey, weights, config, dtype);
        predictorHidden = sd.identity("mtp_hidden_states", predictorHidden);

        SDVariable head = lmHead;
        String headWeightName = weights.containsKey("output.weight") ? "output.weight" : "token_embd.weight";
        String sharedHeadKey = nextnPrefix + ".shared_head_head.weight";
        if (strategy.usesNextnSharedHead() && weights.containsKey(sharedHeadKey)) {
            head = sd.var("mtp.shared_head.head.weight", weights.get(sharedHeadKey));
            headWeightName = sharedHeadKey;
        }
        int draftVocab = ModelArchitecture.mtpDraftVocabSubset();
        if (draftVocab > 0) {
            buildSubsetDraftLogits(sd, predictorHidden, weights, headWeightName, draftVocab, dtype);
        } else {
            QuantizedLinear.matMulFloatOutput(sd, "mtp_logits", predictorHidden,
                    head, weights, headWeightName, dtype);
        }

        SDVariable keyStates = sd.getVariable("k_rope_" + layerIdx);
        SDVariable valueStates = sd.getVariable("v_heads_" + layerIdx);
        if (keyStates == null || valueStates == null) {
            throw new IllegalStateException("MTP predictor did not produce full-attention K/V states");
        }
        sd.identity("mtp_key_states", keyStates);
        sd.identity("mtp_value_states", valueStates);

        outputNames.add("mtp_key_states");
        outputNames.add("mtp_value_states");
        outputNames.add("mtp_hidden_states");
        outputNames.add("mtp_logits");
    }

    /**
     * Draft logits over the first {@code draftVocab} token ids only. The lm_head
     * (and every per-row quantization companion) is row-major {@code [vocab, hidden]},
     * so the id prefix is a zero-copy offset-0 view and the draft argmax index is the
     * token id itself. Verification still runs the full target lm_head, so the emitted
     * sequence is unchanged; a target token outside the prefix just cannot be drafted.
     */
    private static void buildSubsetDraftLogits(SameDiff sd, SDVariable predictorHidden,
            Map<String, INDArray> weights, String lmHeadWeightName, int draftVocab, DataType dtype) {
        INDArray full = weights.get(lmHeadWeightName);
        if (full == null || full.rank() != 2) {
            throw new IllegalStateException("MTP draft vocab subset requires a rank-2 " + lmHeadWeightName);
        }
        if (weights.containsKey(lmHeadWeightName + ".__q__")) {
            throw new IllegalArgumentException("MTP draft vocab subset does not support GGML block-packed "
                    + lmHeadWeightName + "; use a ModelOpt or dense lm_head");
        }
        long vocab = full.size(0);
        if (draftVocab >= vocab) {
            throw new IllegalArgumentException("nd4j.mtp.draftVocabSubset=" + draftVocab
                    + " must be smaller than the vocabulary (" + vocab + ")");
        }
        String subsetName = "mtp.draft_lm_head.weight";
        Map<String, INDArray> subsetWeights = new HashMap<>();
        for (String suffix : new String[] {"", QuantizedLinear.MODELOPT_BLOCK_SCALE,
                QuantizedLinear.MODELOPT_GLOBAL_SCALE, QuantizedLinear.MODELOPT_FP8_SCALE,
                QuantizedLinear.MODELOPT_INPUT_SCALE}) {
            INDArray companion = weights.get(lmHeadWeightName + suffix);
            if (companion == null) {
                continue;
            }
            boolean perRow = companion.rank() >= 1 && companion.size(0) == vocab;
            subsetWeights.put(subsetName + suffix, perRow
                    ? (companion.rank() == 1
                            ? companion.get(NDArrayIndex.interval(0, draftVocab))
                            : companion.get(NDArrayIndex.interval(0, draftVocab), NDArrayIndex.all()))
                    : companion);
        }
        SDVariable subsetHead = sd.constant(subsetName, subsetWeights.get(subsetName));
        QuantizedLinear.matMulFloatOutput(sd, "mtp_logits", predictorHidden,
                subsetHead, subsetWeights, subsetName, dtype);
    }
}
