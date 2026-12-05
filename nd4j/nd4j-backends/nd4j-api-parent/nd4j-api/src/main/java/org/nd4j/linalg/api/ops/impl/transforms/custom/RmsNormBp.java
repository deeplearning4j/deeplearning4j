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

import java.util.Arrays;
import java.util.Collections;
import java.util.List;

/**
 * Backpropagation for RmsNorm.
 *
 * Adam Gibson
 */
@NoArgsConstructor
public class RmsNormBp extends DynamicCustomOp {

    @Getter private double epsilon = 1e-5;

    public RmsNormBp(SameDiff sameDiff, SDVariable input, SDVariable gradOut, double epsilon) {
        super(null, sameDiff, new SDVariable[]{input, gradOut}, false);
        this.epsilon = epsilon;
        addTArgument(epsilon);
    }

    /**
     * Constructor with optional gamma (scale weights). When gamma is non-null a second
     * output (dL/dgamma) is produced in addition to the input gradient.
     */
    public RmsNormBp(SameDiff sameDiff, SDVariable input, SDVariable gradOut, SDVariable gamma, double epsilon) {
        super(null, sameDiff,
              gamma != null ? new SDVariable[]{input, gradOut, gamma} : new SDVariable[]{input, gradOut},
              false);
        this.epsilon = epsilon;
        addTArgument(epsilon);
    }

    public RmsNormBp(INDArray input, INDArray gradOut, INDArray gradIn, double epsilon) {
        super(new INDArray[]{input, gradOut}, gradIn != null ? new INDArray[]{gradIn} : null);
        this.epsilon = epsilon;
        addTArgument(epsilon);
    }

    public RmsNormBp(INDArray input, INDArray gradOut, double epsilon) {
        this(input, gradOut, (INDArray) null, epsilon);
    }

    public RmsNormBp(INDArray input, INDArray gradOut, INDArray gamma, INDArray gradIn, INDArray gradGamma, double epsilon) {
        super(gamma != null ? new INDArray[]{input, gradOut, gamma} : new INDArray[]{input, gradOut},
              buildOutputs(gradIn, gradGamma));
        this.epsilon = epsilon;
        addTArgument(epsilon);
    }

    private static INDArray[] buildOutputs(INDArray gradIn, INDArray gradGamma) {
        if (gradGamma != null) return new INDArray[]{gradIn, gradGamma};
        if (gradIn != null) return new INDArray[]{gradIn};
        return null;
    }

    @Override
    public void configureFromArguments() {
        super.configureFromArguments();
        if (!tArguments.isEmpty()) {
            this.epsilon = tArguments.get(0);
        }
    }

    @Override
    public String opName() {
        return "rms_norm_bp";
    }

    @Override
    public List<DataType> calculateOutputDataTypes(List<DataType> inputDataTypes) {
        // inputs: [input, gradOut] or [input, gradOut, gamma]
        // outputs: [gradInput] or [gradInput, gradGamma]
        if (inputDataTypes.size() >= 3) {
            // gamma is present — output both gradInput and gradGamma
            return Arrays.asList(inputDataTypes.get(0), inputDataTypes.get(2));
        }
        return Collections.singletonList(inputDataTypes.get(0));
    }

    @Override
    public int getNumOutputs() {
        // When gamma (input index 2) is present, we output an extra gradient for it.
        if (args() != null && args().length >= 3) return 2;
        if (inputArguments() != null && inputArguments().size() >= 3) return 2;
        return 1;
    }

    /**
     * rms_norm_bp(x,dy[,gamma]) computes r=1/sqrt(mean(x^2)+eps), a=dy*gamma (or dy),
     * dot=sum(a*x,lastDim), dx=a*r-x*r^3*dot/N, and (with gamma) gradGamma=batchsum(dy*x*r).
     * Second order, no-gamma case: dL/ddy reapplies this op with dZ as the new upstream
     * (self-adjoint in dy), and
     * dL/dx = (r^3/N)*[x*(3*r^2*dot*dotZX/N - dotZY) - dot*dZ - dotZX*dy],
     * dotZY=sum(dZ*dy), dotZX=sum(dZ*x), N a graph value ({@code sizeAt(x,-1)}) rather than a
     * Java-side shape read.
     * With gamma, decompose exactly as native does (a=dy*gamma, then the gamma-free core
     * above with a replacing dy) and add the separate gradGamma-output path (gamma does not
     * appear in gradGamma, so it never contributes to dL/dgamma beyond the core path); this
     * with-gamma case is shared via {@link RmsNormSecondOrder#withGamma}, reused verbatim by
     * {@link RmsNormLinearBp} and {@link FusedRmsNormSwiGLUBp} wherever this exact node recurs.
     */
    @Override
    public List<SDVariable> doDiff(List<SDVariable> f1) {
        SDVariable x = arg(0);
        SDVariable dy = arg(1);
        boolean hasGamma = args() != null && args().length >= 3;

        if (!hasGamma) {
            long[] lastDim = {-1};
            SDVariable dZ = f1.get(0);
            SDVariable lastDimSize = sameDiff.sizeAt(x, -1).castTo(x.dataType());
            SDVariable threeOverN = lastDimSize.rdiv(3.0);
            SDVariable r = RmsNormSecondOrder.computeR(sameDiff, x, epsilon);
            SDVariable r2 = r.mul(r);
            SDVariable r3 = r2.mul(r);

            SDVariable dot = dy.mul(x).sum(true, lastDim);
            SDVariable dotZY = dZ.mul(dy).sum(true, lastDim);
            SDVariable dotZX = dZ.mul(x).sum(true, lastDim);

            SDVariable dLddy = new RmsNormBp(sameDiff, x, dZ, epsilon).outputVariable();

            SDVariable bracket = x.mul(r2.mul(dot).mul(dotZX).mul(threeOverN).sub(dotZY))
                    .sub(dot.mul(dZ))
                    .sub(dotZX.mul(dy));
            SDVariable dLdx = r3.mul(bracket).div(lastDimSize);

            return Arrays.asList(dLdx, dLddy);
        }

        SDVariable gamma = arg(2);
        SDVariable dZdx = f1.get(0);
        SDVariable dZgamma = f1.get(1);

        RmsNormSecondOrder.WithGammaResult res =
                RmsNormSecondOrder.withGamma(sameDiff, x, dy, gamma, dZdx, dZgamma, epsilon);

        return Arrays.asList(res.dLdx(), res.dLddy, res.dLdgammaViaDx);
    }
}
