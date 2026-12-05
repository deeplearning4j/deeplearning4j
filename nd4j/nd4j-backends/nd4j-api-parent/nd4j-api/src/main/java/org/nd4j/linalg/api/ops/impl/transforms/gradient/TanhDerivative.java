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

package org.nd4j.linalg.api.ops.impl.transforms.gradient;


import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.imports.NoOpNameFoundException;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.api.ops.ValueInputDataTypes;

import java.util.Arrays;
import java.util.Collections;
import java.util.List;

public class TanhDerivative extends DynamicCustomOp {
    public TanhDerivative(SameDiff sameDiff, SDVariable i_v1, SDVariable i_v2) {
        super(sameDiff, new SDVariable[]{i_v1, i_v2});
    }

    /**
     *
     * @param x Input
     * @param y Gradient at output (dL/dOut)
     * @param z Output array, gradient at input (dL/dIn - to be calculated)
     */
    public TanhDerivative(INDArray x, INDArray y, INDArray z) {
        super(null, new INDArray[]{x, y}, new INDArray[]{z});
    }

    public TanhDerivative() {
    }

    /**
     * @param x Input
     * @param y Gradient at output (dL/dOut)
     */
    public TanhDerivative(INDArray x, INDArray y) {
        this(x, y, null);
    }

    @Override
    public int opNum() {
        return 0;
    }

    /**
     * The opName of this operation
     *
     * @return the opName of this operation
     */
    @Override
    public String opName() {
        return "tanh_bp";
    }


    @Override
    public String onnxName() {
        throw new NoOpNameFoundException("No onnx op opName found for " + opName());
    }

    @Override
    public String tensorflowName() {
        throw new NoOpNameFoundException("No tensorflow op opName found for " + opName());
    }

    /**
     * tanh_bp computes z = gradient * sech(x)^2 = gradient * (1-tanh(x)^2). dz/dx =
     * -2*tanh(x)*gradient*sech(x)^2 and dz/dgradient = sech(x)^2. The previous implementation
     * returned a single value, ignoring both the gradient input and the upstream i_v.get(0).
     */
    @Override
    public List<SDVariable> doDiff(List<SDVariable> i_v) {
        SDVariable x = arg(0);
        SDVariable g = arg(1);
        SDVariable dZ = i_v.get(0);

        SDVariable tanhX = sameDiff.math.tanh(x);
        SDVariable sech2 = tanhX.mul(tanhX).rsub(1.0);

        SDVariable dLdx = dZ.mul(g).mul(tanhX).mul(sech2).mul(-2.0);
        SDVariable dLdg = dZ.mul(sech2);
        return Arrays.asList(dLdx, dLdg);
    }

    @Override
    public List<DataType> calculateOutputDataTypes(List<DataType> inputDataTypes){
        // x's own type when it is floating, otherwise the gradient's floating type: native converts both to it
        return Collections.singletonList(
                ValueInputDataTypes.keyedOrJoinOfFloating(inputDataTypes.get(0), inputDataTypes));
    }
}
