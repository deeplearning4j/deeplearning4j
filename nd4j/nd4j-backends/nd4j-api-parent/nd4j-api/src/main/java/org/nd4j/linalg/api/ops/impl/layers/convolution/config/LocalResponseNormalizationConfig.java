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

package org.nd4j.linalg.api.ops.impl.layers.convolution.config;

import java.util.LinkedHashMap;
import java.util.Map;
import lombok.Builder;
import lombok.Data;
import lombok.NoArgsConstructor;
import org.nd4j.linalg.util.ConvConfigUtil;

/**
 * Configuration of the native {@code lrn} / {@code lrn_bp} ops, which normalise along the LAST axis:
 * {@code y_i = x_i / (bias + alpha * sum_{s = i - depth}^{i + depthAfter} x_s^2)^beta}, window clipped to the axis,
 * alpha applied as given.
 * <ul>
 *     <li>{@code depth}: half window before the centre (INT arg 0). With {@code depthAfter} null it is also the
 *     half window after the centre: the symmetric TF {@code depth_radius} window of size {@code 2 * depth + 1}.</li>
 *     <li>{@code depthAfter}: optional half window after the centre (INT arg 1). An even ONNX LRN {@code size} maps
 *     to {@code depth = (size - 1) / 2}, {@code depthAfter = size / 2}.</li>
 * </ul>
 */
@Data
@Builder
@NoArgsConstructor
public class LocalResponseNormalizationConfig extends BaseConvolutionConfig {

    private double alpha, beta, bias;
    private int depth;
    private Integer depthAfter;

    public LocalResponseNormalizationConfig(double alpha, double beta, double bias, int depth) {
        this(alpha, beta, bias, depth, null);
    }

    public LocalResponseNormalizationConfig(double alpha, double beta, double bias, int depth, Integer depthAfter) {
        this.alpha = alpha;
        this.beta = beta;
        this.bias = bias;
        this.depth = depth;
        this.depthAfter = depthAfter;

        validate();
    }

    /**
     * @return the half window after the centre: {@code depthAfter} when set, else {@code depth}
     */
    public int effectiveDepthAfter() {
        return depthAfter != null ? depthAfter : depth;
    }

    /**
     * @return true when the window is centred (the only window the cuDNN / oneDNN / ARM Compute helpers take)
     */
    public boolean symmetricWindow() {
        return effectiveDepthAfter() == depth;
    }

    @Override
    public Map<String, Object> toProperties() {
        Map<String, Object> ret = new LinkedHashMap<>();
        ret.put("alpha", alpha);
        ret.put("beta", beta);
        ret.put("bias", bias);
        ret.put("depth", depth);
        if (depthAfter != null) {
            ret.put("depthAfter", depthAfter);
        }
        return ret;
    }

    @Override
    protected void validate() {
        ConvConfigUtil.validateLRN(alpha, beta, bias, depth, depthAfter);
    }

}
