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
import org.nd4j.imports.NoOpNameFoundException;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.api.ops.ValueInputDataTypes;

import java.util.Arrays;
import java.util.List;

/**
 * Elman RNN, time-major only (generic/nn/recurrent/staticRNN.cpp): h_t = tanh((x_t*Wx + b[0:nU]) +
 * h_{t-1}*Wh + b[nU:2nU]). x is [time, bS, inSize], Wx is [inSize, numUnits], Wh is
 * [numUnits, numUnits], b is [2*numUnits]; h0 (optional) is [bS, numUnits]. Two outputs: h (the
 * whole sequence, [time, bS, numUnits]) and hFinal (the last step's h, [bS, numUnits]). An
 * optional {@code maxTimeStep} [bS] integer vector (native's 5th or 6th input, disambiguated
 * from {@code h0} by rank -- staticRNN.cpp's {@code width==5}/{@code width==6} branches) masks
 * timesteps {@code >= maxTimeStep[batch]} per batch row. No backward op exists for this op
 * (helpers/impl/rnn.cpp has no bp counterpart), so this wrapper does not override doDiff and
 * relies on DynamicCustomOp's own default (forward/inference use only).
 */
@NoArgsConstructor
public class StaticRnn extends DynamicCustomOp {

    public StaticRnn(@NonNull SameDiff sameDiff, @NonNull SDVariable x, @NonNull SDVariable wx,
                      @NonNull SDVariable wh, @NonNull SDVariable b, SDVariable h0) {
        super(null, sameDiff, wrapFilterNull(x, wx, wh, b, h0));
    }

    public StaticRnn(@NonNull INDArray x, @NonNull INDArray wx, @NonNull INDArray wh, @NonNull INDArray b,
                      INDArray h0) {
        super(wrapFilterNull(x, wx, wh, b, h0), null);
    }

    /** @param maxTimeStep optional per-batch-row [bS] integer step limit, may be null */
    public StaticRnn(@NonNull SameDiff sameDiff, @NonNull SDVariable x, @NonNull SDVariable wx,
                      @NonNull SDVariable wh, @NonNull SDVariable b, SDVariable h0, SDVariable maxTimeStep) {
        super(null, sameDiff, wrapFilterNull(x, wx, wh, b, h0, maxTimeStep));
    }

    /** @param maxTimeStep optional per-batch-row [bS] integer step limit, may be null */
    public StaticRnn(@NonNull INDArray x, @NonNull INDArray wx, @NonNull INDArray wh, @NonNull INDArray b,
                      INDArray h0, INDArray maxTimeStep) {
        super(wrapFilterNull(x, wx, wh, b, h0, maxTimeStep), null);
    }

    @Override
    public List<DataType> calculateOutputDataTypes(List<DataType> inputDataTypes) {
        Preconditions.checkState(inputDataTypes != null && !inputDataTypes.isEmpty(),
                "Expected at least 1 input to static_rnn, got %s", inputDataTypes);
        DataType dt = ValueInputDataTypes.joinOfFloating(valueInputTypes(this, inputDataTypes));
        return Arrays.asList(dt, dt);
    }

    /**
     * The types of the inputs that decide the output type of static_rnn and dynamic_rnn: x, Wx, Wh, b and the
     * initial state h0. Native converts each of them to the join of their floating types; the step limit is never
     * converted and takes no part. With five inputs native tells h0 [bS, numUnits] from the step limit [bS] by rank
     * (staticRNN.cpp / dynamicRNN.cpp), so the rank of the op's own fifth input is read here; where no shape is known
     * yet, a floating fifth input is h0, the step limit being an integer vector.
     */
    static List<DataType> valueInputTypes(DynamicCustomOp op, List<DataType> inputDataTypes) {
        int count = inputDataTypes.size();
        if (count <= 4)
            return inputDataTypes;
        if (count >= 6)
            return inputDataTypes.subList(0, 5);
        Integer rank = null;
        if (op.numInputArguments() > 4) {
            rank = op.getInputArgument(4).rank();
        } else if (op.getSameDiff() != null) {
            SDVariable[] args = op.args();
            if (args != null && args.length > 4 && args[4].getShape() != null)
                rank = args[4].getShape().length;
        }
        boolean initialState = rank != null ? rank == 2 : inputDataTypes.get(4).isFPType();
        return initialState ? inputDataTypes : inputDataTypes.subList(0, 4);
    }

    // static_rnn (CUSTOM_OP_IMPL(static_rnn, 4, 2, false, 0, 0)) takes no IArgs/BArgs/TArgs and
    // keeps no higher-level configuration object (unlike LSTMLayerConfig) -- there is nothing to
    // rebuild from this op's flat args after deserialization.
    @Override
    public void configureFromArguments() {
        // no configuration object to rebuild.
    }

    // h (the full sequence) and hFinal are both unconditional outputs (OUTPUT_VARIABLE(0)/(1) in
    // staticRNN.cpp), never gated by a B_ARG the way LSTMLayer's retFullSequence/retLastH/retLastC are.
    @Override
    public int getNumOutputs() {
        return 2;
    }

    @Override
    public String opName() {
        return "static_rnn";
    }

    @Override
    public String onnxName() {
        throw new NoOpNameFoundException("No onnx op name for " + opName());
    }

    @Override
    public String tensorflowName() {
        throw new NoOpNameFoundException("No tensorflow op name for " + opName());
    }
}
