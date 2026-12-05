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

import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.common.base.Preconditions;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;

import java.util.Arrays;
import java.util.List;

public class StandardizeBp extends DynamicCustomOp {

    public StandardizeBp(SameDiff sameDiff, SDVariable i_v, SDVariable grad, long... dimensions) {
        super(null, sameDiff, new SDVariable[]{i_v, grad}, false);
        setDimensions(dimensions);
    }

    public StandardizeBp(INDArray input, INDArray eps, INDArray result, long... dimensions){
        super("standardize_bp", new INDArray[]{input, eps}, new INDArray[]{result});
        setDimensions(dimensions);
    }

    public StandardizeBp() {
    }

    @Override
    public void setDimensions(long[] dimensions) {
        Preconditions.checkArgument(dimensions != null, "StandardizeBp: You have to provide dimensions");
        Preconditions.checkArgument(dimensions.length > 0, "StandardizeBp: You have to provide dimensions");

        this.dimensions = dimensions;
        addIArgument(dimensions);
    }

    @Override
    public void configureFromArguments() {
        dimensions = iArgs();
    }

    @Override
    public String opName() {
        return "standardize_bp";
    }


    /**
     * standardize_bp(x, h) = (1/sigma)*(h - mean(h) - s*mean(s*h)), s = (x-mean(x))/sigma,
     * sigma = population std of x, mean/sum taken over {@code dimensions}. Differentiating a
     * second time w.r.t. h at fixed x reapplies the exact same linear map, so
     * dL/dh = standardize_bp(x, dZ) (this op, called again with the upstream dZ) -- shared via
     * {@link NormSecondOrder#coreBp}. Differentiating w.r.t. x requires expanding through s and
     * sigma's dependence on every element in the reduction group; this is exactly
     * {@link NormSecondOrder#directSecondOrder}, the same direct second-order term
     * {@link LayerNormBp}/{@link FusedLayerNormBp} use for their own dL/dx.
     */
    @Override
    public List<SDVariable> doDiff(List<SDVariable> f1) {
        SDVariable x = arg(0);
        SDVariable h = arg(1);
        SDVariable dZ = f1.get(0);

        SDVariable meanX = x.mean(true, dimensions);
        SDVariable xc = x.sub(meanX);
        SDVariable variance = xc.mul(xc).mean(true, dimensions);
        SDVariable sigma = sameDiff.math.sqrt(variance);
        SDVariable s = xc.div(sigma);

        SDVariable dLdh = NormSecondOrder.coreBp(s, sigma, dZ, dimensions);
        SDVariable dLdx = NormSecondOrder.directSecondOrder(s, sigma, h, dZ, dimensions);

        return Arrays.asList(dLdx, dLdh);
    }

    @Override
    public List<DataType> calculateOutputDataTypes(List<DataType> dataTypes){
        Preconditions.checkState(dataTypes != null && dataTypes.size() == 2, "Expected exactly 2 input datatype for %s, got %s", getClass(), dataTypes);
        // dL/dx keeps the input's type whenever it is floating; an integer or boolean input's gradient takes the joined
        // floating type of the input and the gradient (native standardize_bp's shape function,
        // widened_gradient_operands.h).
        return Arrays.asList(JoinedFloatingOutputType.gradientOf(dataTypes.get(0), dataTypes));
    }
}
