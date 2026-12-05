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
 * Bundled Qwen3.5 NextN predictor: a full-attention decoder layer (separate Q/K/V with per-head QK
 * norms and output gating, grouped-query cache) followed by a dense SwiGLU FFN, independent of the
 * trunk's hybrid linear-attention interval. This is the original {@code LLaMAArchitecture}
 * predictor, moved behind {@link MtpPredictorStrategy} without changing a single graph node: it shares
 * the trunk embedding table and output head, and requires {@code shared_head_norm}.
 */
public final class Qwen35MtpStrategy extends DecoderMtpStrategy {

    public Qwen35MtpStrategy(LLaMAArchitecture architecture) {
        super(architecture);
    }

    @Override
    public String family() {
        return "Qwen3.5";
    }

    @Override
    public void validateWeights(ArchitectureConfig config, Map<String, INDArray> weights, int layerIdx) {
        String prefix = "blk." + layerIdx;
        String nextnPrefix = prefix + ".nextn";
        requireAll(weights,
                nextnPrefix + ".eh_proj.weight",
                nextnPrefix + ".enorm.weight",
                nextnPrefix + ".hnorm.weight",
                nextnPrefix + ".shared_head_norm.weight",
                prefix + ".attn_norm.weight",
                prefix + ".attn_q.weight",
                prefix + ".attn_k.weight",
                prefix + ".attn_v.weight",
                prefix + ".attn_output.weight",
                prefix + ".attn_q_norm.weight",
                prefix + ".attn_k_norm.weight",
                prefix + ".ffn_gate.weight",
                prefix + ".ffn_up.weight",
                prefix + ".ffn_down.weight");
        if (!weights.containsKey(prefix + ".post_attention_norm.weight")
                && !weights.containsKey(prefix + ".ffn_norm.weight")) {
            throw new IllegalStateException("Bundled MTP payload is missing the predictor post-attention norm");
        }
    }
}
