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
 * SafeTensors architecture builder for GLM-4.5 / GLM-4.6 / GLM-4.5-Air MoE checkpoints
 * (GQA with QKV biases, optional QK norm, partial RoPE, routed MoE + shared expert, and optional
 * bundled NextN/MTP predictor layers).
 *
 * <p>Delegates canonical GGUF graph construction to {@code Glm4MoeDecoderArchitecture} (via
 * {@code GLMArchitecture}).</p>
 */
public class Glm4MoeSafeTensorsBuilder extends DeclarativeSafeTensorsArchitecture {

    private static final SafeTensorsMappingSpec SPEC = SafeTensorsMappingSpec.builder()
            .name("glm4_moe")
            .supportedArchitectures(List.of(
                    "Glm4MoeForCausalLM",
                    "glm4_moe",
                    "glm4moe"))
            .targetGgmlArchitecture("glm4moe")
            .rmsNormPlusOne(false)
            .defaultRopeType(0)
            .defaultRopeTheta(1_000_000.0f)
            .defaultRmsNormEps(1e-5f)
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

    public Glm4MoeSafeTensorsBuilder() {
        super(SPEC);
    }
}
