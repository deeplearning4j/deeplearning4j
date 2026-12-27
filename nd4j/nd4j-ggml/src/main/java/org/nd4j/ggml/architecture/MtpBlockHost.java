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
 * Capability interface for any {@link ModelArchitecture} that can host a bundled NextN/MTP
 * predictor built by {@link NextNPredictorBuilder}.
 *
 * <p>Decouples {@link NextNPredictorBuilder} and {@link GenericNextNMtpStrategy} from
 * {@link LLaMAArchitecture}, allowing any decoder architecture (including custom plugin
 * architectures registered via {@link ArchitectureRegistry}) to reuse the standard {@code mtp_*}
 * predictor builder and native decode ABI without duplicating NextN glue logic.</p>
 */
public interface MtpBlockHost {

    /**
     * Apply the trunk's normalization layer (typically RMSNorm) using weight tensor
     * {@code weightPrefix + ".weight"}.
     */
    SDVariable buildMtpNorm(SameDiff sd, SDVariable input, String name, String weightPrefix,
                            Map<String, INDArray> weights, ArchitectureConfig config, DataType dtype);

    /**
     * Build one decoder layer for the NextN/MTP predictor at {@code layerIdx}. The block must
     * register {@code k_rope_<layerIdx>} and {@code v_heads_<layerIdx>} on {@code sd} so
     * {@link NextNPredictorBuilder} can export {@code mtp_key_states} / {@code mtp_value_states}.
     */
    SDVariable buildMtpDecoderBlock(SameDiff sd, SDVariable input, int layerIdx,
                                    ArchitectureConfig config, Map<String, INDArray> weights,
                                    DataType dtype, SDVariable positionOffset,
                                    SDVariable cachePosition, SDVariable causalMask,
                                    SDVariable keyCache, SDVariable valueCache);
}
