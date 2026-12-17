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

import org.nd4j.linalg.api.ndarray.INDArray;

import java.util.Map;

/**
 * Bundled Qwen4 / Qwen4-Exp NextN predictor strategy ({@code llama.cpp src/models/qwen4exp.cpp}
 * {@code graph_mtp}).
 *
 * <p>Unlike Qwen3.5's single-stream NextN block, Qwen4's predictor operates over the full
 * {@code hc * hidden_size} Hyper-Connection residual stream:
 * <ol>
 *   <li>{@code hnorm} normalizes the full {@code [B, S, hc * D]} pre-final-mixer trunk residual;</li>
 *   <li>{@code enorm} normalizes the token embedding {@code [B, S, D]} and broadcasts it across
 *       all {@code hc} streams;</li>
 *   <li>{@code eh_proj} projects {@code [e_norm, h_norm_stream]} ({@code 2 * D -> D}) independently
 *       for each stream {@code 0..hc-1};</li>
 *   <li>One Qwen4 HC full/QSA attention + MoE/dense FFN layer runs at index {@code config.getNumLayers()};</li>
 *   <li>{@code mtp_hidden_states} exports the pre-head-mixer {@code [B, S, hc * D]} residual for
 *       chained drafting, while {@code nextn.hc_head_{norm,down,up}} collapses to {@code [B, S, D]}
 *       for {@code lm_head}.</li>
 * </ol></p>
 */
public final class Qwen4MtpStrategy extends DecoderMtpStrategy {

    public Qwen4MtpStrategy(Qwen4Architecture architecture) {
        super(architecture);
    }

    @Override
    public String family() {
        return "Qwen4";
    }

    @Override
    public void validateWeights(ArchitectureConfig config, Map<String, INDArray> weights, int layerIdx) {
        String prefix = "blk." + layerIdx;
        String nextnPrefix = prefix + ".nextn";
        requireAll(weights,
                nextnPrefix + ".eh_proj.weight",
                nextnPrefix + ".enorm.weight",
                nextnPrefix + ".hnorm.weight");
        if (config.getHyperConnectionCount() > 1) {
            requireAnyOf(weights, nextnPrefix + ".hc_head_norm.weight", "output_hc_norm.weight");
            requireAnyOf(weights, nextnPrefix + ".hc_head_down.weight", "output_hc_down.weight");
            requireAnyOf(weights, nextnPrefix + ".hc_head_up.weight", "output_hc_up.weight");
            requireAll(weights,
                    prefix + ".hc_attn_norm.weight",
                    prefix + ".hc_attn_up.weight",
                    prefix + ".hc_ffn_norm.weight",
                    prefix + ".hc_ffn_up.weight");
            requireAnyOf(weights, prefix + ".hc_attn_down_inject.weight", prefix + ".hc_attn_down.weight");
            requireAnyOf(weights, prefix + ".hc_ffn_down_inject.weight", prefix + ".hc_ffn_down.weight");
        } else {
            requireAnyOf(weights, nextnPrefix + ".shared_head_norm.weight", "output_norm.weight");
            requireAll(weights, prefix + ".attn_norm.weight");
        }
        requireAll(weights,
                prefix + ".attn_q.weight",
                prefix + ".attn_k.weight",
                prefix + ".attn_v.weight",
                prefix + ".attn_output.weight");
        if (config.getNumExperts() > 0) {
            requireAnyOf(weights,
                    prefix + ".ffn_gate_up_exps.weight",
                    prefix + ".ffn_gate_exps.weight");
            requireAll(weights, prefix + ".ffn_down_exps.weight", prefix + ".ffn_gate_inp.weight");
        } else {
            requireAll(weights,
                    prefix + ".ffn_gate.weight",
                    prefix + ".ffn_up.weight",
                    prefix + ".ffn_down.weight");
        }
    }

    @Override
    public boolean usesNextnEmbedding() {
        return true;
    }

    @Override
    public boolean usesNextnSharedHead() {
        return true;
    }
}
