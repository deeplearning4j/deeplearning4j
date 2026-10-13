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
package org.nd4j.linalg.api.ops.impl.layers.recurrent;


import lombok.NoArgsConstructor;
import lombok.NonNull;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.common.base.Preconditions;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ops.DynamicCustomOp;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;

/**
 * Backprop of {@link GRU} (native op {@code gru_bp}).
 * <p>
 * Inputs are the GRU inputs followed by dLdh: {x, hI, Wx, Wh, b, dLdh} or, with the recurrent cell bias,
 * {x, hI, Wx, Wh, b, bRc, dLdh}. Outputs are dLdx, dLdhI, dLdWx, dLdWh, dLdb and, with the recurrent cell bias,
 * dLdbRc. Boolean argument 0 is linearBeforeReset, as for {@link GRU} (default true when absent).
 */
@NoArgsConstructor
public class GRUBp extends DynamicCustomOp {


    /** Backprop of the linear-before-reset GRU without a recurrent cell bias (no boolean argument). */
    public GRUBp(@NonNull SameDiff sameDiff, @NonNull SDVariable x, @NonNull SDVariable hI, @NonNull SDVariable Wx, @NonNull SDVariable Wh, @NonNull SDVariable biases, @NonNull SDVariable dLdh) {
        super(null, sameDiff, new SDVariable[]{x, hI, Wx, Wh, biases, dLdh});

    }

    /**
     * @param recurrentCellBias optional recurrent cell bias bRc [nOut], may be null
     * @param linearBeforeReset the cell form of the forward GRU being differentiated
     */
    public GRUBp(@NonNull SameDiff sameDiff, @NonNull SDVariable x, @NonNull SDVariable hI, @NonNull SDVariable Wx, @NonNull SDVariable Wh,
                 @NonNull SDVariable biases, SDVariable recurrentCellBias, @NonNull SDVariable dLdh, boolean linearBeforeReset) {
        super(null, sameDiff, recurrentCellBias == null
                ? new SDVariable[]{x, hI, Wx, Wh, biases, dLdh}
                : new SDVariable[]{x, hI, Wx, Wh, biases, recurrentCellBias, dLdh});
        addBArgument(linearBeforeReset);
    }

    GRUBp(SameDiff sd, GRU forward, SDVariable gradient) {
        super(null, sd, withGradient(forward.args(), gradient));
        addBArgument(forward.bArgs());
        addIArgument(forward.iArgs());
        addTArgument(forward.tArgs());
    }

    private static SDVariable[] withGradient(SDVariable[] inputs, SDVariable gradient) {
        SDVariable[] result = Arrays.copyOf(inputs, inputs.length + 1);
        result[inputs.length] = gradient;
        return result;
    }

    @Override
    public int getNumOutputs() {
        // SameDiff restores inputs and BArgs, not constructor-only optional-input fields.
        SDVariable[] inputs = args();
        int numInputs = inputs == null || inputs.length == 0 ? numInputArguments() : inputs.length;
        if (numInputs == 0) return super.getNumOutputs();
        boolean hasLengths = numBArguments() > 1 && getBArgument(1);
        int count = numInputs - 1 - (hasLengths ? 1 : 0);
        Preconditions.checkState(count == 5 || count == 6,
                "GRU backprop expects 5 or 6 floating forward inputs, optional lengths, and dLdh; got %s inputs", numInputs);
        return count; // No native gradient output for upstream dLdh or integer lengths.
    }

    @Override
    public List<DataType> calculateOutputDataTypes(List<DataType> inputDataTypes) {
        boolean hasLengths = numBArguments() > 1 && getBArgument(1);
        int count = inputDataTypes == null ? 0 : inputDataTypes.size() - 1 - (hasLengths ? 1 : 0);
        Preconditions.checkState(inputDataTypes != null && (count == 5 || count == 6),
                "Expected 6 inputs to GRU backprop (x, hI, Wx, Wh, b, dLdh) or 7 (x, hI, Wx, Wh, b, bRc, dLdh), got %s", inputDataTypes);
        DataType dt = inputDataTypes.get(1);
        // one gradient per forward input: dLdx, dLdhI, dLdWx, dLdWh, dLdb [, dLdbRc]
        int numGradients = count;  // Native contract: no output for integer length metadata.
        List<DataType> list = new ArrayList<>(numGradients);
        for (int i = 0; i < numGradients; i++) {
            list.add(dt);
        }
        return list;
    }

    @Override
    public String opName() {
        return "gru_bp";
    }
}
