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
import org.nd4j.linalg.api.ops.ValueInputDataTypes;

import java.util.Arrays;
import java.util.Collections;
import java.util.List;

/**
 * Backward pass for Fast GELU Approximation
 *
 * Computes the gradient of x * sigmoid(1.702 * x)
 *
 * @author Adam Gibson
 */
@NoArgsConstructor
public class FusedGELUBp extends DynamicCustomOp {

    public FusedGELUBp(SameDiff sameDiff, SDVariable input, SDVariable gradOut) {
        super(null, sameDiff, new SDVariable[]{input, gradOut}, false);
    }

    public FusedGELUBp(INDArray input, INDArray gradOut, INDArray gradIn) {
        super(new INDArray[]{input, gradOut}, gradIn != null ? new INDArray[]{gradIn} : null);
    }

    public FusedGELUBp(INDArray input, INDArray gradOut) {
        this(input, gradOut, null);
    }

    @Override
    public String opName() {
        return "fused_gelu_bp";
    }

    @Override
    public List<DataType> calculateOutputDataTypes(List<DataType> inputDataTypes) {
        // x's own type when it is floating, otherwise the gradient's floating type: native converts both to it
        return Collections.singletonList(
                ValueInputDataTypes.keyedOrJoinOfFloating(inputDataTypes.get(0), inputDataTypes));
    }

    @Override
    public int getNumOutputs() {
        return 1;
    }

    /**
     * fused_gelu_bp (native: fused_llm_ops.cpp CONFIGURABLE_OP_IMPL(fused_gelu_bp),
     * helpers::fusedGELUBackward): with scale k = 1.702 and s = sigmoid(k*x),
     * {@code gradIn = gradOut * (s + x*k*s*(1-s))}. Writing G(x) = s*(1+k*x*(1-s)) = s + k*x*s*(1-s)
     * for that bracketed factor, this op computes gradIn = g*G(x). G'(x) = k*s*(1-s)*(2+k*x*(1-2s))
     * (same derivation family as SwishMulBp's h'(x), scaled by k throughout since s's own argument is
     * k*x here instead of x).
     */
    @Override
    public List<SDVariable> doDiff(List<SDVariable> i_v) {
        double k = 1.702;
        SDVariable x = arg(0);
        SDVariable g = arg(1);
        SDVariable dZ = i_v.get(0);

        SDVariable sig = sameDiff.nn().sigmoid(x.mul(k));
        SDVariable oneMinusSig = sig.rsub(1.0);
        SDVariable gVal = sig.mul(x.mul(k).mul(oneMinusSig).add(1.0));
        SDVariable gPrime = sig.mul(oneMinusSig).mul(k).mul(x.mul(k).mul(sig.mul(-2.0).add(1.0)).add(2.0));

        SDVariable dLdx = dZ.mul(g).mul(gPrime);
        SDVariable dLdg = dZ.mul(gVal);
        return Arrays.asList(dLdx, dLdg);
    }
}
