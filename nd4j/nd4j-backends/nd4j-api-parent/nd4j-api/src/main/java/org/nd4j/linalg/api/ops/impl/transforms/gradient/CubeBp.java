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

import java.util.Arrays;
import java.util.Collections;
import java.util.List;
import lombok.NonNull;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.common.base.Preconditions;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.api.ops.ValueInputDataTypes;

public class CubeBp extends DynamicCustomOp {

    public CubeBp(){ }

    public CubeBp(SameDiff sd, SDVariable input, SDVariable gradient){
        super(sd, new SDVariable[]{input, gradient});
    }

    public CubeBp(@NonNull INDArray input, @NonNull INDArray gradient, INDArray output){
        super(new INDArray[]{input, gradient}, wrapOrNull(output));
    }

    @Override
    public String opName(){
        return "cube_bp";
    }

    @Override
    public List<DataType> calculateOutputDataTypes(List<DataType> dataTypes) {
        Preconditions
                .checkArgument(dataTypes != null && dataTypes.size() == 2, "Expected exactly 2 input datatypes, got %s", dataTypes);
        // x's own type when it is floating, otherwise the gradient's floating type: native converts both to it
        return Collections.singletonList(ValueInputDataTypes.keyedOrJoinOfFloating(dataTypes.get(0), dataTypes));
    }

    /**
     * cube_bp (native: legacy_helper.cpp cubeDerivative_: {@code y*(3*x*x)}): gradX = eps*3*x^2, a
     * smooth function of x with no kink. d(gradX)/dx = eps*6*x, d(gradX)/deps = 3*x^2.
     */
    @Override
    public List<SDVariable> doDiff(List<SDVariable> f1) {
        SDVariable x = arg(0);
        SDVariable eps = arg(1);
        SDVariable dZ = f1.get(0);

        SDVariable dLdx = dZ.mul(eps).mul(x).mul(6.0);
        SDVariable dLdEps = dZ.mul(x).mul(x).mul(3.0);
        return Arrays.asList(dLdx, dLdEps);
    }
}
