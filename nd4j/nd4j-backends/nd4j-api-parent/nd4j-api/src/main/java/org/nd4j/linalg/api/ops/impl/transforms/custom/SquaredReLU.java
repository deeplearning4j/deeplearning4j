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
 * Squared ReLU activation function.
 *
 * Computes: output = max(0, x)^2
 *
 * This is a simple element-wise activation that applies ReLU followed by
 * squaring. It has been shown to improve performance in certain transformer
 * architectures by providing sharper activation gradients.
 *
 * Input shape: any
 * Output shape: same as input
 *
 * @author Eclipse Deeplearning4j Contributors
 */
@NoArgsConstructor
public class SquaredReLU extends DynamicCustomOp {

    public SquaredReLU(INDArray input) {
        super(new INDArray[]{input}, null);
    }

    public SquaredReLU(SameDiff sd, SDVariable input) {
        super(null, sd, new SDVariable[]{input}, false);
    }

    @Override
    public String opName() {
        return "squared_relu";
    }

    @Override
    public List<DataType> calculateOutputDataTypes(List<DataType> inputDataTypes) {
        return Collections.singletonList(inputDataTypes.get(0));
    }

    @Override
    public int getNumOutputs() {
        return 1;
    }

    /**
     * squared_relu (native: generic/nn/squared_relu.cpp:36, out = max(0,x)^2) has the
     * native backward squared_relu_bp (squared_relu.cpp:61), {@code dIn = g*2*x*(x>0)}, which
     * {@link SquaredReLUBp} wraps. That bp op itself has a differentiable second order
     * (its doDiff), so the VJP is higher-order safe.
     */
    @Override
    public List<SDVariable> doDiff(List<SDVariable> gradients) {
        return Collections.singletonList(
                new SquaredReLUBp(sameDiff, arg(0), gradients.get(0)).outputVariable());
    }
}
