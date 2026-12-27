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

/**
 * SafeTensors architecture builder for Qwen3-Next checkpoints (hybrid GDN linear attention +
 * gated full attention with plus-one RMSNorms + routed MoE with shared expert gate + bundled
 * NextN/MTP predictor layers).
 *
 * <p>Delegates canonical GGUF graph construction to {@code Qwen3NextArchitecture}.</p>
 */
public class Qwen3NextSafeTensorsBuilder extends DeclarativeSafeTensorsArchitecture {

    private static final SafeTensorsMappingSpec SPEC = SafeTensorsMappingSpec.builder()
            .name("qwen3_next")
            .supportedArchitectures(List.of(
                    "Qwen3NextForCausalLM",
                    "qwen3_next",
                    "qwen3next"))
            .targetGgmlArchitecture("qwen3next")
            .rmsNormPlusOne(true)
            .defaultRopeType(0)
            .defaultRopeTheta(10_000_000.0f)
            .defaultRmsNormEps(1e-6f)
            .stackRoutedExperts(true)
            .mtp(SafeTensorsMappingSpec.MtpConfig.builder()
                    .enabled(true)
                    .concatOrder("EMBED_FIRST")
                    .projectionMode("AUTO")
                    .usesNextnEmbedding(true)
                    .usesNextnSharedHead(true)
                    .requireSharedHeadNorm(false)
                    .build())
            .build();

    public Qwen3NextSafeTensorsBuilder() {
        super(SPEC);
    }
}
