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

import org.nd4j.ggml.architecture.MtpSpec;
import org.nd4j.ggml.format.GGMLMetadata;

import java.util.List;
import java.util.Locale;
import java.util.Map;

/**
 * SafeTensors architecture builder for standard HuggingFace GQA + SwiGLU decoder families
 * (LLaMA, Qwen2, Qwen3, MiMo, EXAONE, InternLM2) with automatic bundled NextN/MTP support.
 *
 * <p>MiMo checkpoints automatically use {@link MtpSpec#hiddenFirst()} ({@code [h, e]} concat order
 * and position-0 embedding mask); other families use {@link MtpSpec#standard()} ({@code [e, h]}),
 * unless overridden by {@code mtp_hidden_states_first} / {@code mtp_mask_position_zero} in
 * {@code config.json}.</p>
 */
public class StandardDecoderSafeTensorsBuilder extends DeclarativeSafeTensorsArchitecture {

    private static final SafeTensorsMappingSpec SPEC = SafeTensorsMappingSpec.builder()
            .name("standard_decoder")
            .supportedArchitectures(List.of(
                    "LlamaForCausalLM",
                    "Qwen2ForCausalLM",
                    "Qwen3ForCausalLM",
                    "MiMoForCausalLM",
                    "ExaoneForCausalLM",
                    "InternLM2ForCausalLM",
                    "llama",
                    "qwen2",
                    "qwen3",
                    "mimo",
                    "exaone",
                    "internlm2"))
            .targetGgmlArchitecture("llama")
            .rmsNormPlusOne(false)
            .defaultRopeType(0)
            .defaultRopeTheta(10000.0f)
            .defaultRmsNormEps(1e-5f)
            .stackRoutedExperts(false)
            .mtp(SafeTensorsMappingSpec.MtpConfig.builder()
                    .enabled(true)
                    .concatOrder("EMBED_FIRST")
                    .projectionMode("AUTO")
                    .usesNextnEmbedding(true)
                    .usesNextnSharedHead(true)
                    .requireSharedHeadNorm(false)
                    .build())
            .build();

    public StandardDecoderSafeTensorsBuilder() {
        super(SPEC);
    }

    @Override
    protected GGMLMetadata buildMetadata(Map<String, Object> rootConfig, Map<String, Object> textCfg,
                                         int numTrunkLayers, int effectiveMtpLayers, MtpSpec mtpSpec) {
        MtpSpec effectiveSpec = mtpSpec;
        if (isMiMoConfig(rootConfig, textCfg)
                && SafeTensorsMtpWeightMapper.getOptionalBoolean(textCfg, "mtp_hidden_states_first") == null) {
            effectiveSpec = SafeTensorsMtpWeightMapper.extractMtpSpec(rootConfig, textCfg, MtpSpec.hiddenFirst());
        }
        return super.buildMetadata(rootConfig, textCfg, numTrunkLayers, effectiveMtpLayers, effectiveSpec);
    }

    private static boolean isMiMoConfig(Map<String, Object> rootConfig, Map<String, Object> textCfg) {
        String modelType = SafeTensorsMtpWeightMapper.getString(textCfg, "model_type",
                SafeTensorsMtpWeightMapper.getString(rootConfig, "model_type", ""));
        if (modelType != null && modelType.toLowerCase(Locale.ROOT).startsWith("mimo")) {
            return true;
        }
        Object archObj = rootConfig != null ? rootConfig.get("architectures") : null;
        if (archObj instanceof List) {
            for (Object item : (List<?>) archObj) {
                if (item != null && item.toString().toLowerCase(Locale.ROOT).contains("mimo")) {
                    return true;
                }
            }
        }
        return false;
    }
}
