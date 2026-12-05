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
import java.util.List;
import lombok.Getter;
import lombok.NoArgsConstructor;
import lombok.NonNull;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.common.base.Preconditions;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.api.ops.impl.transforms.pairwise.arithmetic.bp.AddBpOp;

@NoArgsConstructor
public class PReluBp extends DynamicCustomOp {

    @Getter
    protected int[] sharedAxes;

    public PReluBp(SameDiff sd, SDVariable input, SDVariable alpha, SDVariable gradient, int... sharedAxes){
        super(sd, new SDVariable[]{input, alpha, gradient});
        this.sharedAxes = sharedAxes;
        addIArgument(sharedAxes);
    }

    public PReluBp(@NonNull INDArray input, @NonNull INDArray alpha, @NonNull INDArray gradient, INDArray dLdI, INDArray dLdA, int... sharedAxes){
        super(new INDArray[]{input, alpha, gradient}, wrapFilterNull(dLdI, dLdA));
        this.sharedAxes = sharedAxes;
        addIArgument(sharedAxes);
    }

    @Override
    public String opName(){
        return "prelu_bp";
    }

    @Override
    public List<DataType> calculateOutputDataTypes(List<DataType> dataTypes) {
        Preconditions
                .checkArgument(dataTypes != null && dataTypes.size() == 3, "Expected exactly 3 input datatypes, got %s", dataTypes);
        Preconditions.checkArgument(dataTypes.get(0).isFPType() && dataTypes.get(1).isFPType() && dataTypes.get(2).isFPType(), "Input datatypes must be floating point, got %s", dataTypes);

        return Arrays.asList(dataTypes.get(0), dataTypes.get(1));
    }

    /**
     * prelu_bp(x, alpha, g) computes z1=dLdI, z2=dLdA (native: activations.cpp preluBP_): for
     * x&lt;0 (mask), z1 = g*alpha(broadcast) and z2 accumulates g*x into alpha's broadcast slot;
     * for x&gt;=0, z1 = g and alpha is untouched. Writing mask = (x&lt;0), M = 1+mask*(alpha-1)
     * (so z1 = g*M) and upstream p=dL/dz1 (x-shaped), q=dL/dz2 (alpha-shaped): dL/dx =
     * broadcast(q)*mask*g (mask's own kink derivative is treated as 0 a.e.), dL/dg =
     * p*M + broadcast(q)*mask*x, dL/dalpha = reduceToAlphaShape(p*g*mask) (the AddBpOp
     * broadcast-reduction trick, since z2 is itself a broadcast-sum of g*x*mask).
     */
    @Override
    public List<SDVariable> doDiff(List<SDVariable> f1) {
        SDVariable x = arg(0);
        SDVariable alpha = arg(1);
        SDVariable g = arg(2);
        SDVariable p = f1.get(0);
        SDVariable q = f1.get(1);

        SDVariable mask = x.lt(0.0).castTo(x.dataType());
        SDVariable m = mask.mul(alpha.sub(1.0)).add(1.0);

        SDVariable dLdx = q.mul(mask).mul(g);
        SDVariable dLdg = p.mul(m).add(q.mul(mask).mul(x));
        SDVariable dLdAlpha = new AddBpOp(sameDiff, x, alpha, p.mul(g).mul(mask)).outputs().get(1);
        return Arrays.asList(dLdx, dLdAlpha, dLdg);
    }
}
