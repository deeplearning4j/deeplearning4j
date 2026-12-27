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

import java.util.List;
import java.util.Map;

/**
 * SafeTensors architecture builder for DeepSeek-V2 / DeepSeek-V3 / DeepSeek-R1 checkpoints
 * (Multi-Head Latent Attention + routed MoE + optional bundled NextN/MTP predictor layers).
 *
 * <p>Translates HuggingFace SafeTensors weights ({@code self_attn.q_a_proj}, {@code kv_a_proj_with_mqa},
 * {@code kv_b_proj}, per-expert or stacked {@code mlp.experts.*}, {@code mlp.shared_experts.*}, and
 * {@code model.layers.{N+m}.*} / {@code mtp.*} NextN layers) into canonical GGUF tensors and
 * delegates graph construction to {@code DeepSeek2Architecture}.</p>
 */
public class DeepSeekSafeTensorsBuilder extends DeclarativeSafeTensorsArchitecture {

    private static final SafeTensorsMappingSpec SPEC = SafeTensorsMappingSpec.builder()
            .name("deepseek_v3")
            .supportedArchitectures(List.of(
                    "DeepseekV3ForCausalLM",
                    "DeepseekV2ForCausalLM",
                    "deepseek_v3",
                    "deepseek_v2",
                    "deepseek3",
                    "deepseek2"))
            .targetGgmlArchitecture("deepseek2")
            .rmsNormPlusOne(false)
            .defaultRopeType(1)
            .defaultRopeTheta(10000.0f)
            .defaultRmsNormEps(1e-6f)
            .stackRoutedExperts(true)
            .configOverrides(Map.of("expert_gating_func", 2))
            .mtp(SafeTensorsMappingSpec.MtpConfig.builder()
                    .enabled(true)
                    .concatOrder("EMBED_FIRST")
                    .projectionMode("AUTO")
                    .usesNextnEmbedding(true)
                    .usesNextnSharedHead(true)
                    .requireSharedHeadNorm(false)
                    .build())
            .build();

    public DeepSeekSafeTensorsBuilder() {
        super(SPEC);
    }
}
