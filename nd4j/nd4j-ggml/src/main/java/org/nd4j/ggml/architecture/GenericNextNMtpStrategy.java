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
import java.util.Objects;

/**
 * Data-driven {@link MtpPredictorStrategy} backed by any {@link MtpBlockHost} and {@link MtpSpec}.
 *
 * <p>Validates predictor weights structurally (adapting automatically to fused vs split QKV, MLA,
 * optional QK norms, dense SwiGLU/GELU FFN vs routed MoE, and fused {@code eh_proj} vs split
 * {@code e_proj}/{@code h_proj}) so any NextN-compatible model family can enable bundled MTP
 * drafting without writing a bespoke strategy class.</p>
 */
public class GenericNextNMtpStrategy implements MtpPredictorStrategy {

    private final String family;
    private final MtpBlockHost host;
    private final MtpSpec spec;

    public GenericNextNMtpStrategy(String family, MtpBlockHost host, MtpSpec spec) {
        this.family = (family == null || family.isBlank()) ? "GenericNextN" : family;
        this.host = Objects.requireNonNull(host, "A GenericNextNMtpStrategy requires an MtpBlockHost");
        this.spec = spec != null ? spec : MtpSpec.standard();
    }

    public GenericNextNMtpStrategy(String family, MtpBlockHost host) {
        this(family, host, MtpSpec.standard());
    }

    @Override
    public String family() {
        return family;
    }

    @Override
    public MtpSpec spec() {
        return spec;
    }

    @Override
    public int kvHeads(ArchitectureConfig config) {
        return spec.getKvHeadsOverride() > 0 ? spec.getKvHeadsOverride() : config.getNumKVHeads();
    }

    @Override
    public int keyDim(ArchitectureConfig config) {
        return spec.getKeyDimOverride() > 0 ? spec.getKeyDimOverride() : config.getHeadDimension();
    }

    @Override
    public int valueDim(ArchitectureConfig config) {
        return spec.getValueDimOverride() > 0 ? spec.getValueDimOverride() : config.getHeadDimension();
    }

    @Override
    public boolean usesNextnEmbedding() {
        return spec.isUsesNextnEmbedding();
    }

    @Override
    public boolean usesNextnSharedHead() {
        return spec.isUsesNextnSharedHead();
    }

    @Override
    public void validateWeights(ArchitectureConfig config, Map<String, INDArray> weights, int layerIdx) {
        String prefix = "blk." + layerIdx;
        String nextnPrefix = prefix + ".nextn";

        require(weights, nextnPrefix + ".enorm.weight");
        require(weights, nextnPrefix + ".hnorm.weight");

        String ehKey = nextnPrefix + ".eh_proj.weight";
        String eProjKey = nextnPrefix + ".e_proj.weight";
        String hProjKey = nextnPrefix + ".h_proj.weight";
        switch (spec.getProjectionMode()) {
            case FUSED_EH:
                require(weights, ehKey);
                break;
            case SPLIT_E_H:
                require(weights, eProjKey);
                require(weights, hProjKey);
                break;
            case AUTO:
            default:
                if (!weights.containsKey(ehKey)) {
                    if (weights.containsKey(eProjKey) || weights.containsKey(hProjKey)) {
                        require(weights, eProjKey);
                        require(weights, hProjKey);
                    } else {
                        throw new IllegalStateException(
                                "Bundled MTP payload is missing required tensor: " + ehKey
                                        + " (or " + eProjKey + " + " + hProjKey + ")");
                    }
                }
                break;
        }

        if (spec.isRequireSharedHeadNorm()) {
            require(weights, nextnPrefix + ".shared_head_norm.weight");
        } else {
            requireAnyOf(weights, nextnPrefix + ".shared_head_norm.weight", "output_norm.weight");
        }

        // Attention weights: MLA, fused QKV, or split Q/K/V
        require(weights, prefix + ".attn_norm.weight");
        if (config.getKvLoraRank() > 0 || weights.containsKey(prefix + ".attn_kv_a_mqa.weight")) {
            DeepSeek2Architecture.requireAttentionTensors(config, weights, layerIdx, "Bundled MTP payload");
        } else if (weights.containsKey(prefix + ".attn_qkv.weight")
                && !weights.containsKey(prefix + ".attn_q.weight")) {
            require(weights, prefix + ".attn_output.weight");
        } else {
            require(weights, prefix + ".attn_q.weight");
            require(weights, prefix + ".attn_k.weight");
            require(weights, prefix + ".attn_v.weight");
            require(weights, prefix + ".attn_output.weight");
        }

        // Post-attention / FFN norm
        requireAnyOf(weights, prefix + ".post_attention_norm.weight", prefix + ".ffn_norm.weight");

        // FFN weights: routed MoE vs dense SwiGLU/GELU
        if (weights.containsKey(prefix + ".ffn_gate_inp.weight")) {
            if (!weights.containsKey(RoutedMoeFfn.EXPERT_STREAM_STORE_ID_KEY)) {
                require(weights, prefix + ".ffn_down_exps.weight");
                if (!weights.containsKey(prefix + ".ffn_gate_up_exps.weight")) {
                    require(weights, prefix + ".ffn_gate_exps.weight");
                    require(weights, prefix + ".ffn_up_exps.weight");
                }
            }
            if (config.getNumSharedExperts() > 0) {
                require(weights, prefix + ".ffn_gate_shexp.weight");
                require(weights, prefix + ".ffn_up_shexp.weight");
                require(weights, prefix + ".ffn_down_shexp.weight");
            }
        } else if (weights.containsKey(prefix + ".ffn_gate.weight")) {
            require(weights, prefix + ".ffn_up.weight");
            require(weights, prefix + ".ffn_down.weight");
        } else if (weights.containsKey(prefix + ".ffn_up.weight")) {
            require(weights, prefix + ".ffn_down.weight");
        } else {
            throw new IllegalStateException("Bundled MTP payload is missing FFN weights at " + prefix
                    + " (expected ffn_gate.weight/ffn_up.weight or ffn_gate_inp.weight)");
        }
    }

    @Override
    public SDVariable buildBlock(SameDiff sd, SDVariable predictorInput, int layerIdx, ArchitectureConfig config,
                                 Map<String, INDArray> weights, DataType dtype, SDVariable positionOffset,
                                 SDVariable cachePosition, SDVariable causalMask,
                                 SDVariable keyCache, SDVariable valueCache) {
        return host.buildMtpDecoderBlock(sd, predictorInput, layerIdx, config, weights, dtype,
                positionOffset, cachePosition, causalMask, keyCache, valueCache);
    }

    private static void require(Map<String, INDArray> weights, String tensor) {
        if (!weights.containsKey(tensor)) {
            throw new IllegalStateException("Bundled MTP payload is missing required tensor: " + tensor);
        }
    }

    private static void requireAnyOf(Map<String, INDArray> weights, String... alternatives) {
        for (String tensor : alternatives) {
            if (weights.containsKey(tensor)) {
                return;
            }
        }
        StringBuilder names = new StringBuilder();
        for (int i = 0; i < alternatives.length; i++) {
            names.append(i == 0 ? "" : " (or ").append(alternatives[i]);
        }
        for (int i = 1; i < alternatives.length; i++) {
            names.append(')');
        }
        throw new IllegalStateException("Bundled MTP payload is missing required tensor: " + names);
    }
}
