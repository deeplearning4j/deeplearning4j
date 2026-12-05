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

public class RationalTanhBp extends DynamicCustomOp {

    public RationalTanhBp(){ }

    public RationalTanhBp(SameDiff sd, SDVariable input, SDVariable gradient){
        super(sd, new SDVariable[]{input, gradient});
    }

    public RationalTanhBp(@NonNull INDArray input, @NonNull INDArray gradient, INDArray output){
        super(new INDArray[]{input, gradient}, wrapOrNull(output));
    }

    @Override
    public String opName(){
        return "rationaltanh_bp";
    }

    @Override
    public List<DataType> calculateOutputDataTypes(List<DataType> dataTypes) {
        Preconditions
                .checkArgument(dataTypes != null && dataTypes.size() == 2, "Expected exactly 2 input datatypes, got %s", dataTypes);
        // x's own type when it is floating, otherwise the gradient's floating type: native converts both to it
        return Collections.singletonList(ValueInputDataTypes.keyedOrJoinOfFloating(dataTypes.get(0), dataTypes));
    }

    private static final double C1 = 2.0 / 3.0;
    private static final double C2 = 1.7159;
    private static final double C3 = 1.41645;

    /**
     * rationaltanh_bp computes z = gradient * f(x), f = RationalTanhDerivative (native:
     * legacy_helper.cpp rationalTanhDerivative_). dz/dx = gradient*f'(x) (see
     * RationalTanhDerivative.doDiff for the f'(x) derivation, reproduced inline here) and
     * dz/dgradient = f(x), reusing the existing RationalTanhDerivative op to compute f(x) itself.
     */
    @Override
    public List<SDVariable> doDiff(List<SDVariable> f1) {
        SDVariable x = arg(0);
        SDVariable g = arg(1);
        SDVariable dZ = f1.get(0);

        SDVariable fx = new RationalTanhDerivative(sameDiff, x, false).outputVariable();

        SDVariable u = x.mul(C1);
        SDVariable absU = sameDiff.math.abs(u);
        SDVariable u2 = u.mul(u);
        SDVariable u3 = u2.mul(u);
        SDVariable u4 = u2.mul(u2);
        SDVariable sg = sameDiff.math.sign(u);

        SDVariable a = absU.add(u2).add(u4.mul(C3)).add(1.0);
        SDVariable b = u.mul(2.0).add(u3.mul(4.0 * C3));
        SDVariable aPrime = sg.add(b);
        SDVariable bPrime = u2.mul(12.0 * C3).add(2.0);
        SDVariable nVal = sg.mul(b).add(1.0);
        SDVariable nPrime = sg.mul(bPrime);

        SDVariable a2 = a.mul(a);
        SDVariable a3 = a2.mul(a);
        SDVariable hPrime = nPrime.div(a2).sub(nVal.mul(aPrime).mul(2.0).div(a3));
        SDVariable fPrime = hPrime.mul(C2 * C1 * C1);

        SDVariable dLdx = dZ.mul(g).mul(fPrime);
        SDVariable dLdg = dZ.mul(fx);
        return Arrays.asList(dLdx, dLdg);
    }
}
