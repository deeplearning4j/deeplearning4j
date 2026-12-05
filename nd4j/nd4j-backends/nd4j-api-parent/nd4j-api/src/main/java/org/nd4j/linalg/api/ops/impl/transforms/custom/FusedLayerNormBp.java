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
import org.nd4j.common.base.Preconditions;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;

import java.util.Arrays;
import java.util.List;

/**
 * Backward pass for Fused Layer Normalization
 *
 * Computes gradients for input, gain (gamma), and optionally bias (beta).
 *
 * @author Adam Gibson
 */
@NoArgsConstructor
public class FusedLayerNormBp extends DynamicCustomOp {

    private double epsilon = 1e-5;

    public FusedLayerNormBp(SameDiff sameDiff, SDVariable input, SDVariable gain, SDVariable gradOut, SDVariable bias, double epsilon) {
        super(null, sameDiff, bias != null ? new SDVariable[]{input, gain, gradOut, bias} : new SDVariable[]{input, gain, gradOut}, false);
        this.epsilon = epsilon;
        addTArgument(epsilon);
    }

    public FusedLayerNormBp(SameDiff sameDiff, SDVariable input, SDVariable gain, SDVariable gradOut, double epsilon) {
        this(sameDiff, input, gain, gradOut, null, epsilon);
    }

    /**
     * Pass every gradient array (gradBias exactly when bias is present), or none to let the op allocate them.
     */
    public FusedLayerNormBp(INDArray input, INDArray gain, INDArray gradOut, INDArray bias,
                            INDArray gradInput, INDArray gradGain, INDArray gradBias, double epsilon) {
        super(bias != null ? new INDArray[]{input, gain, gradOut, bias} : new INDArray[]{input, gain, gradOut},
              buildOutputs(bias, gradInput, gradGain, gradBias));
        this.epsilon = epsilon;
        addTArgument(epsilon);
    }

    private static INDArray[] buildOutputs(INDArray bias, INDArray gradInput, INDArray gradGain, INDArray gradBias) {
        if (gradInput == null && gradGain == null && gradBias == null) {
            return null;
        }
        Preconditions.checkArgument(gradInput != null && gradGain != null,
                "fused_layer_norm_bp takes gradInput and gradGain together, or no gradient arrays");
        Preconditions.checkArgument((bias == null) == (gradBias == null),
                "fused_layer_norm_bp produces gradBias exactly when bias is supplied: bias %s, gradBias %s",
                bias == null ? "absent" : "present", gradBias == null ? "absent" : "present");
        return gradBias != null ? new INDArray[]{gradInput, gradGain, gradBias} : new INDArray[]{gradInput, gradGain};
    }

    @Override
    public void configureFromArguments() {
        super.configureFromArguments();
        if (tArguments.size() > 0) {
            this.epsilon = tArguments.get(0);
        }
    }

    @Override
    public String opName() {
        return "fused_layer_norm_bp";
    }

    @Override
    public List<DataType> calculateOutputDataTypes(List<DataType> inputDataTypes) {
        Preconditions.checkState(inputDataTypes != null && (inputDataTypes.size() == 3 || inputDataTypes.size() == 4),
                "fused_layer_norm_bp expects input, gain, gradOut and optional bias; got datatypes %s", inputDataTypes);
        // Each gradient takes the dtype of the tensor it differentiates: gradInput, gradGain[, gradBias].
        if (inputDataTypes.size() == 4) {
            return Arrays.asList(inputDataTypes.get(0), inputDataTypes.get(1), inputDataTypes.get(3));
        }
        return Arrays.asList(inputDataTypes.get(0), inputDataTypes.get(1));
    }

    @Override
    public int getNumOutputs() {
        // SameDiff restores inputs, not constructor-only optional-input state; the bias input
        // is what adds the gradBias output. args() is empty for an eager (INDArray-constructed) op,
        // so it cannot be the sole authority here -- fall back to numInputArguments() in that case.
        SDVariable[] inputs = args();
        int numInputs = inputs == null || inputs.length == 0 ? numInputArguments() : inputs.length;
        if (numInputs == 0) return super.getNumOutputs();
        return numInputs > 3 ? 3 : 2;
    }

    /**
     * fused_layer_norm_bp(x,gain,gradOut,[bias]) always normalizes over the last axis only
     * (unlike the multi-axis {@link LayerNormBp}): xhat=(x-mean)/sigma, sigma=sqrt(var+eps),
     * a=gradOut*gain (trailing-dim broadcast, gain/bias always rank-1 of the last dim's
     * size), gradInput=coreBp(a), gradGain=batchsum(gradOut*xhat over all but the last dim),
     * gradBias=batchsum(gradOut). Same coreBp(h)=(1/sigma)*(h-mean(h)-xhat*mean(xhat*h))
     * adjoint as {@link LayerNormBp}, shared via {@link NormSecondOrder#coreBp} rather than
     * duplicated; the all-but-last-dim batchsum is {@link NormSecondOrder#sumAllButChannel}
     * with channelsFirst=false (this op always normalizes the last axis only). With
     * dZ1/dZ2/dZ3 the upstream grads for
     * (gradInput,gradGain,gradBias): dL/da = coreBp(dZ1) drives dL/dgain += batchsum(coreBp
     * (dZ1)*gradOut), dL/dgradOut += coreBp(dZ1)*gain, plus the StandardizeBp-shaped direct
     * term into dL/dx; dZ2 broadcast to Dgain adds dL/dgradOut += Dgain*xhat and dL/dx +=
     * coreBp(Dgain*gradOut); dZ3 broadcast to Dbias adds dL/dgradOut += Dbias. Bias never
     * appears in any forward formula, so dL/dbias is always 0.
     */
    @Override
    public List<SDVariable> doDiff(List<SDVariable> f1) {
        SDVariable x = arg(0);
        SDVariable gain = arg(1);
        SDVariable gradOut = arg(2);
        boolean hasBias = args() != null && args().length > 3;
        SDVariable bias = hasBias ? arg(3) : null;

        SDVariable dZ1 = f1.get(0);
        SDVariable dZ2 = f1.get(1);
        SDVariable dZ3 = hasBias ? f1.get(2) : null;

        long[] lastDim = {-1};

        SDVariable meanX = x.mean(true, lastDim);
        SDVariable xc = x.sub(meanX);
        SDVariable variance = xc.mul(xc).mean(true, lastDim);
        SDVariable sigma = sameDiff.math.sqrt(variance.add(epsilon));
        SDVariable xhat = xc.div(sigma);

        SDVariable a = gradOut.mul(gain);

        SDVariable coreDZ1 = NormSecondOrder.coreBp(xhat, sigma, dZ1, lastDim);
        SDVariable dLdx_viaDirect = NormSecondOrder.directSecondOrder(xhat, sigma, a, dZ1, lastDim);

        SDVariable Dgain = dZ2;
        SDVariable dLdx_viaGain = NormSecondOrder.coreBp(xhat, sigma, Dgain.mul(gradOut), lastDim);

        SDVariable dLdx = dLdx_viaDirect.add(dLdx_viaGain);
        SDVariable dLdgain = NormSecondOrder.sumAllButChannel(sameDiff, x, gain, coreDZ1.mul(gradOut), false);

        SDVariable dLdGradOut = coreDZ1.mul(gain).add(Dgain.mul(xhat));
        if (hasBias) {
            SDVariable Dbias = dZ3;
            dLdGradOut = dLdGradOut.add(Dbias);
        }

        if (!hasBias) {
            return Arrays.asList(dLdx, dLdgain, dLdGradOut);
        }
        SDVariable dLdbias = sameDiff.zerosLike(bias);
        return Arrays.asList(dLdx, dLdgain, dLdGradOut, dLdbias);
    }
}
