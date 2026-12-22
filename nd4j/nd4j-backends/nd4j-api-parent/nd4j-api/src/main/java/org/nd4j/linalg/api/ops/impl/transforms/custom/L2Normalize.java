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

package org.nd4j.linalg.api.ops.impl.transforms.custom;

import lombok.Getter;
import lombok.NoArgsConstructor;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;

import java.util.Collections;
import java.util.List;

/**
 * L2 normalization along the last dimension (native op {@code l2_normalize}, llm_norm_moe_ops.cpp):
 * <pre>
 *   out = x / sqrt(sum(x^2, axis=-1, keepDims) + eps)
 * </pre>
 *
 * Inputs:
 *   0: input tensor, {@code rank >= 1}, floating point
 *
 * Float args:
 *   0: eps (default 1e-12)
 *
 * Output:
 *   0: normalized tensor, same shape and data type as the input
 *
 * The gradient is composed from SameDiff ops (there is no native backprop op): with
 * {@code n = sqrt(sum(x^2) + eps)} along the last axis,
 * {@code dL/dx = g / n - x * sum(g * x) / n^3}.
 */
@NoArgsConstructor
public class L2Normalize extends DynamicCustomOp {

    public static final double DEFAULT_EPS = 1e-12;

    @Getter private double eps = DEFAULT_EPS;

    public L2Normalize(SameDiff sameDiff, SDVariable input, double eps) {
        super(null, sameDiff, new SDVariable[]{input}, false);
        this.eps = eps;
        addTArgument(eps);
    }

    public L2Normalize(SameDiff sameDiff, SDVariable input) {
        this(sameDiff, input, DEFAULT_EPS);
    }

    public L2Normalize(INDArray input, INDArray output, double eps) {
        super(new INDArray[]{input}, output != null ? new INDArray[]{output} : null);
        this.eps = eps;
        addTArgument(eps);
    }

    public L2Normalize(INDArray input, double eps) {
        this(input, null, eps);
    }

    public L2Normalize(INDArray input) {
        this(input, null, DEFAULT_EPS);
    }

    @Override
    public void configureFromArguments() {
        super.configureFromArguments();
        if (!tArguments.isEmpty()) {
            this.eps = tArguments.get(0);
        }
    }

    @Override
    public String opName() {
        return "l2_normalize";
    }

    @Override
    public List<SDVariable> doDiff(List<SDVariable> gradients) {
        SDVariable x = arg(0);
        SDVariable g = gradients.get(0);
        SDVariable norm = sameDiff.math().sqrt(x.mul(x).sum(true, -1).add(eps));
        SDVariable projection = g.mul(x).sum(true, -1);
        SDVariable gradX = g.div(norm).sub(x.mul(projection).div(norm.mul(norm).mul(norm)));
        return Collections.singletonList(gradX);
    }

    @Override
    public List<DataType> calculateOutputDataTypes(List<DataType> inputDataTypes) {
        return Collections.singletonList(inputDataTypes.get(0));
    }

    @Override
    public int getNumOutputs() {
        return 1;
    }
}
