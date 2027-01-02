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
 * Base for predictors whose NextN block is a standard decoder layer of the owning architecture.
 *
 * <p>All NextN-bearing families (llama.cpp {@code deepseek2.cpp} / {@code glm4-moe.cpp} {@code graph_mtp},
 * vLLM {@code deepseek_mtp.py} / {@code glm4_moe_mtp.py}) run the predictor block as an ordinary decoder
 * layer of the trunk's own type, so the block is built by the trunk's {@code buildTransformerBlock}: the
 * predictor reuses the trunk's attention and FFN builders instead of duplicating them. The
 * family-specific facts (tensor list, cache geometry, optional-tensor policy) stay in the subclasses.</p>
 *
 * <p>Default cache geometry is grouped-query attention: {@code numKVHeads} heads of {@code headDim}.</p>
 */
public abstract class DecoderMtpStrategy implements MtpPredictorStrategy {

    /** Owning trunk architecture; its {@code buildTransformerBlock} builds the predictor block. */
    protected final LLaMAArchitecture architecture;

    protected DecoderMtpStrategy(LLaMAArchitecture architecture) {
        if (architecture == null) {
            throw new IllegalArgumentException("A MTP predictor strategy needs its trunk architecture");
        }
        this.architecture = architecture;
    }

    @Override
    public int kvHeads(ArchitectureConfig config) {
        return config.getNumKVHeads();
    }

    @Override
    public int keyDim(ArchitectureConfig config) {
        return config.getHeadDimension();
    }

    @Override
    public int valueDim(ArchitectureConfig config) {
        return config.getHeadDimension();
    }

    @Override
    public boolean usesNextnEmbedding() {
        return false;
    }

    @Override
    public boolean usesNextnSharedHead() {
        return false;
    }

    @Override
    public SDVariable buildBlock(SameDiff sd, SDVariable predictorInput, int layerIdx, ArchitectureConfig config,
            Map<String, INDArray> weights, DataType dtype, SDVariable positionOffset, SDVariable cachePosition,
            SDVariable causalMask, SDVariable keyCache, SDVariable valueCache) {
        return architecture.buildTransformerBlock(sd, predictorInput, layerIdx, config, weights, dtype,
                positionOffset, cachePosition, null, causalMask, keyCache, valueCache, null, null);
    }

    /** Throw {@link IllegalStateException} naming {@code tensor} when the payload lacks it. */
    protected static void require(Map<String, INDArray> weights, String tensor) {
        if (!weights.containsKey(tensor)) {
            throw new IllegalStateException("Bundled MTP payload is missing required tensor: " + tensor);
        }
    }

    /** Require every named tensor; the first missing one is named in the exception. */
    protected static void requireAll(Map<String, INDArray> weights, String... tensors) {
        for (String tensor : tensors) {
            require(weights, tensor);
        }
    }

    /**
     * Require at least one of several alternative spellings (for example a fused tensor or its split
     * halves). The exception names every acceptable tensor.
     */
    protected static void requireAnyOf(Map<String, INDArray> weights, String... alternatives) {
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

    /**
     * Validate routed MoE expert stacks for layer {@code prefix}: when NVMe SSD expert streaming is
     * active ({@link RoutedMoeFfn#EXPERT_STREAM_STORE_ID_KEY}), routed expert weights live in the
     * native {@code ExpertStreamStore} instead of the in-memory {@code weights} map.
     */
    protected static void requireRoutedMoeExperts(Map<String, INDArray> weights, String prefix) {
        if (weights.containsKey(RoutedMoeFfn.EXPERT_STREAM_STORE_ID_KEY)) {
            return;
        }
        requireAll(weights, prefix + ".ffn_down_exps.weight");
        if (!weights.containsKey(prefix + ".ffn_gate_up_exps.weight")) {
            requireAll(weights, prefix + ".ffn_gate_exps.weight", prefix + ".ffn_up_exps.weight");
        }
    }
}
