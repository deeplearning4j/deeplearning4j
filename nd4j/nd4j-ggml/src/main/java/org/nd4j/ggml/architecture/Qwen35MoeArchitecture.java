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
 *  *  Unless required by applicable law or agreed to in writing, software
 *  *  distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
 *  *  WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
 *  *  License for the specific language governing permissions and limitations
 *  *  under the License.
 *  *
 *  * SPDX-License-Identifier: Apache-2.0
 *  *****************************************************************************
 */

package org.nd4j.ggml.architecture;

import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.ggml.convert.ConversionOptions;
import org.nd4j.ggml.format.GGMLMetadata;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;

import java.util.Map;
import java.util.Set;

/**
 * The Qwen3.5 MoE decoder (GGUF architecture {@code qwen35moe}): the same hybrid
 * gated-delta / full-attention layers the dense {@code qwen35} trunk builds, with a routed MoE
 * FFN on every layer (llama.cpp {@code src/models/qwen35moe.cpp}: softmax top-{@code
 * expert_used_count} renormalized, stacked {@code ffn_{gate,up,down}_exps} or the fused tensor,
 * and the sigmoid-gated shared expert {@code ffn_gate_inp_shexp}).
 *
 * <p>The gated-delta head order is TILED whenever the model's
 * {@code linear_num_key_heads != linear_num_value_heads} (value head h reads q/k head
 * {@code h % n_k}); equal-head models coincide with GROUPED, so the declaration is per
 * geometry, never a constant.</p>
 *
 * <p>The NextN block is one more full-attention decoder layer + MoE FFN after the trunk
 * ({@code nextn_predict_layers}), with {@code eh_proj} / {@code enorm} / {@code hnorm} and the
 * optional {@code nextn.*} tensors honored when shipped.</p>
 *
 * <p><b>Open (arch-resolve-exact §10 item 1):</b> llama.cpp's qwen35moe requires
 * {@code rope.dimension_sections} (IMROPE); this trunk inherits the dense qwen35 RoPE pairing
 * until the GgufReferenceLogitsTest row settles the pairing the sections name — the same
 * reference-logit comparison that report defers its rope-values question to. A qwen35moe GGUF
 * whose sections disagree with the dense pairing must not be trusted until that row runs.</p>
 */
public class Qwen35MoeArchitecture extends LLaMAArchitecture {

    private static final Set<String> VARIANTS = Set.of("qwen35moe");

    @Override
    public String getName() {
        return "qwen35moe";
    }

    @Override
    public Set<String> getSupportedVariants() {
        return VARIANTS;
    }

    @Override
    public boolean canHandle(GGMLMetadata metadata) {
        return "qwen35moe".equals(metadata.getArchitecture());
    }

    @Override
    public String getDefaultChatTemplateType() {
        return "chatml";
    }

    @Override
    public String getModelSystemProperty() {
        return "qwen35moe.gguf.path";
    }

    /**
     * Trunk configuration with the NextN layer(s) subtracted (the default {@code getConfig})
     * and the qwen35moe routed-MoE settings. The RoPE pairing stays the inherited qwen-family
     * one (see the class javadoc's open item).
     */
    @Override
    public ArchitectureConfig getConfig(GGMLMetadata metadata) {
        ArchitectureConfig config = super.getConfig(metadata);
        int experts = metadata.getExpertCount();
        int expertsPerToken = metadata.getExpertUsedCount();
        if (experts <= 0 || expertsPerToken <= 0) {
            throw new IllegalArgumentException("qwen35moe GGUF must declare a positive expert_count and "
                    + "expert_used_count, got " + experts + " and " + expertsPerToken);
        }
        config.setNumExperts(experts);
        config.setNumExpertsPerToken(expertsPerToken);
        config.setExpertFeedForwardLength(metadata.getExpertFeedForwardLength());
        int sharedWidth = metadata.getExpertSharedFeedForwardLength();
        config.setSharedIntermediateSize(sharedWidth);
        // llama.cpp qwen35moe.cpp: softmax over all experts, the top-k weights renormalized, and
        // the shared expert behind the sigmoid gate.
        config.setExpertWeightsNorm(true);
        config.setExpertGatingFunc(ArchitectureConfig.EXPERT_GATING_SOFTMAX);
        return config;
    }

    /**
     * TILED whenever the gated-delta model's key and value head counts differ (the qwen35
     * converter's order); the two orders coincide for equal heads.
     */
    @Override
    protected int gdnValueHeadOrder(int valueHeads, int keyHeads) {
        return valueHeads != keyHeads ? ArchitectureConfig.GDN_V_HEADS_TILED
                : ArchitectureConfig.GDN_V_HEADS_GROUPED;
    }

    /** Every qwen35moe layer, trunk and NextN alike, is the routed MoE FFN. */
    @Override
    protected SDVariable buildFeedForward(SameDiff sd, SDVariable ffnNormed, int layerIdx,
            ArchitectureConfig config, Map<String, INDArray> weights, DataType dtype) {
        return RoutedMoeFfn.build(sd, ffnNormed, layerIdx, config, weights, dtype);
    }

    @Override
    protected MtpPredictorStrategy mtpStrategy(ArchitectureConfig config) {
        return new Qwen35MoeMtpStrategy(this);
    }
}
