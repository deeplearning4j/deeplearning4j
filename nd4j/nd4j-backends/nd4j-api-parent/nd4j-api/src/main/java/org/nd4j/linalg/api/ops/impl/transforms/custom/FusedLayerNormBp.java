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
        // is what adds the gradBias output.
        SDVariable[] inputs = args();
        int numInputs = inputs == null || inputs.length == 0 ? numInputArguments() : inputs.length;
        if (numInputs == 0) return super.getNumOutputs();
        return numInputs > 3 ? 3 : 2;
    }
}
