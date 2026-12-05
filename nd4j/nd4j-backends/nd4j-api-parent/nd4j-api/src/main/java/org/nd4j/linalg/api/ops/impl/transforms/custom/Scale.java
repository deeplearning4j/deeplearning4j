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

import lombok.NoArgsConstructor;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;

import java.util.Collections;
import java.util.List;

/**
 * Elementwise scalar multiply: {@code out = in * scale}. Matches the native {@code scale}
 * CUSTOM_OP_IMPL (libnd4j/include/ops/declarable/generic/nn/llm_compat_ops.cpp): 1 input, 1
 * output, an optional tArg (the scale factor, defaulting to 1.0 when absent, exactly as the
 * native op does with {@code block.getTArguments()->size() > 0 ? T_ARG(0) : 1.0}).
 *
 * <p>No native {@code scale_bp} op is registered; {@code out = in * scale} is a plain scalar
 * multiply, so {@code doDiff} is composed directly: {@code dL/dIn = dL/dOut * scale}.
 */
@NoArgsConstructor
public class Scale extends DynamicCustomOp {

    public static final double DEFAULT_SCALE = 1.0;

    private double scale = DEFAULT_SCALE;

    public Scale(SameDiff sameDiff, SDVariable x, double scale) {
        super(null, sameDiff, new SDVariable[]{x}, false);
        this.scale = scale;
        addTArgument(scale);
    }

    public Scale(INDArray x, INDArray output, double scale) {
        super(new INDArray[]{x}, output != null ? new INDArray[]{output} : null);
        this.scale = scale;
        addTArgument(scale);
    }

    public Scale(INDArray x, double scale) {
        this(x, null, scale);
    }

    @Override
    public String opName() {
        return "scale";
    }

    @Override
    public List<DataType> calculateOutputDataTypes(List<DataType> inputDataTypes) {
        return Collections.singletonList(inputDataTypes.get(0));
    }

    @Override
    public int getNumOutputs() {
        return 1;
    }

    @Override
    public void configureFromArguments() {
        super.configureFromArguments();
        if (!tArguments.isEmpty()) {
            this.scale = tArguments.get(0);
        }
    }

    @Override
    public List<SDVariable> doDiff(List<SDVariable> gradients) {
        return Collections.singletonList(gradients.get(0).mul(scale));
    }
}
