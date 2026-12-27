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

import java.util.Map;

/**
 * Family-specific half of a bundled NextN/MTP predictor.
 *
 * <p>Every open family that ships a NextN predictor (Qwen3.5, DeepSeek-V3/R1, GLM-4.5/4.6 and their
 * descendants) shares one outer contract, which {@link NextNPredictorBuilder} implements once and which
 * {@code GenerationPipeline.hasBundledMtpGraph} / {@code prepareBundledMtp} consume through the
 * {@code mtp_*} placeholder ABI:</p>
 * <pre>
 *   h' = eh_proj( concat[ RMSNorm_enorm(Embed(token)), RMSNorm_hnorm(target_hidden) ] )   // embedding first
 *   h'' = decoder_block(h')                                                               // one standard block
 *   hidden = RMSNorm_shared_head_norm(h'')   // falls back to the trunk output_norm; this is both the
 *                                            // logits input and the recursive carry
 *   logits = head(hidden)                    // nextn.shared_head_head, else the trunk output head
 * </pre>
 * <p>(vLLM {@code deepseek_mtp.py} DeepSeekMultiTokenPredictorLayer.forward and {@code glm4_moe_mtp.py}
 * Glm4MoeMultiTokenPredictorLayer.forward; llama.cpp {@code src/models/deepseek2.cpp} and
 * {@code src/models/glm4-moe.cpp} {@code graph_mtp}.)</p>
 *
 * <p>What differs per family, and therefore lives in a strategy, is only: which tensors the predictor
 * requires, the predictor block itself (gated GQA + dense FFN for Qwen3.5, latent attention + routed
 * MoE for DeepSeek, GQA with QKV bias + routed MoE for GLM), the geometry of its KV cache, and whether
 * the optional {@code nextn.embed_tokens} / {@code nextn.shared_head_head} tensors are honored.</p>
 */
public interface MtpPredictorStrategy {

    /** Family label used in diagnostics, e.g. {@code "Qwen3.5"}, {@code "DeepSeek-V3"}, {@code "GLM-4.5"}. */
    String family();

    /**
     * Declarative behavior specification for the NextN/MTP glue around the predictor block
     * (concatenation order, fused vs split projection, optional position-0 embedding mask).
     * Existing strategies default to {@link MtpSpec#standard()}.
     */
    default MtpSpec spec() {
        return MtpSpec.standard();
    }

    /**
     * Throw when the weight map lacks any tensor the predictor needs. The failure is an
     * {@link IllegalStateException} whose message names the missing GGUF tensor; a predictor must never
     * be built from a partial payload.
     *
     * @param config   trunk configuration (predictor layer index is {@code config.getNumLayers()})
     * @param weights  logical weight map keyed by GGUF tensor name
     * @param layerIdx predictor block index (trunk layers precede it)
     */
    void validateWeights(ArchitectureConfig config, Map<String, INDArray> weights, int layerIdx);

    /** KV heads of the predictor cache placeholders {@code mtp_past_key_values.0.{key,value}}. */
    int kvHeads(ArchitectureConfig config);

    /** Per-head key width of the predictor cache. */
    int keyDim(ArchitectureConfig config);

    /** Per-head value width of the predictor cache (the pipeline sizes K and V from one geometry). */
    int valueDim(ArchitectureConfig config);

    /**
     * Whether the predictor embeds tokens with {@code blk.N.nextn.embed_tokens.weight} when the GGUF ships
     * it (DeepSeek/GLM, llama.cpp {@code tok_embd_w = layer.nextn.embed_tokens ? ... : model.tok_embd}).
     * Qwen3.5 always shares the trunk embedding table.
     */
    boolean usesNextnEmbedding();

    /**
     * Whether the predictor projects with {@code blk.N.nextn.shared_head_head.weight} when the GGUF ships
     * it, instead of the trunk output head. Qwen3.5 always uses the trunk head.
     */
    boolean usesNextnSharedHead();

    /**
     * The predictor's decoder block applied to the {@code eh_proj} output. The block must register the new
     * key/value rows as the variables {@code k_rope_<layerIdx>} and {@code v_heads_<layerIdx>}, which
     * {@link NextNPredictorBuilder} exports as {@code mtp_key_states} / {@code mtp_value_states}.
     *
     * @return the block output before the shared-head norm
     */
    SDVariable buildBlock(SameDiff sd, SDVariable predictorInput, int layerIdx, ArchitectureConfig config,
            Map<String, INDArray> weights, DataType dtype, SDVariable positionOffset, SDVariable cachePosition,
            SDVariable causalMask, SDVariable keyCache, SDVariable valueCache);
}
