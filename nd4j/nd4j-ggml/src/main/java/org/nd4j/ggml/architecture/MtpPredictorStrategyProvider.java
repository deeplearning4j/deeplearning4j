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

import java.util.Set;

/**
 * Service Provider Interface (SPI) for registering custom {@link MtpPredictorStrategy}
 * implementations via {@code META-INF/services/org.nd4j.ggml.architecture.MtpPredictorStrategyProvider}
 * or programmatically through {@link MtpStrategyRegistry}.
 *
 * <p>Allows newly released models that reuse an existing trunk (for example a Qwen/LLaMA/DeepSeek
 * derivative with a bespoke MTP head) to register only their predictor strategy without duplicating
 * or modifying the trunk architecture class.</p>
 */
public interface MtpPredictorStrategyProvider {

    /**
     * Architecture names (case-insensitive, matching GGUF {@code general.architecture} or
     * {@link ArchitectureConfig#getArchitectureName()}) handled by this provider.
     */
    Set<String> getSupportedArchitectures();

    /**
     * Create the predictor strategy for the given host architecture and configuration.
     */
    MtpPredictorStrategy create(MtpBlockHost host, ArchitectureConfig config);

    /**
     * Provider precedence when multiple SPI providers claim the same architecture name.
     * Higher values win; built-in providers use priority {@code 0}.
     */
    default int priority() {
        return 0;
    }
}
