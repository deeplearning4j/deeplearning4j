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
 * Elman RNN, time-major or batch-major (generic/nn/recurrent/dynamicRNN.cpp): same cell as
 * {@link StaticRnn} (h_t = tanh((x_t*Wx + b[0:nU]) + h_{t-1}*Wh + b[nU:2nU])), with IArg 0 selecting
 * x/h's layout -- nonzero (timeMajor=true) is [time, bS, inSize] like static_rnn; absent or zero
 * (timeMajor=false, the native default) is [bS, time, inSize] and is permuted to time-major by the
 * native op itself before the cell loop runs. This wrapper always states timeMajor explicitly (no
 * absent-IArg default) so a graph built from it is unambiguous about which layout DSP's dataFormat
 * field will see. An optional {@code maxTimeStep} [bS] integer vector (native's 5th or 6th input,
 * disambiguated from {@code h0} by rank -- dynamicRNN.cpp's {@code width==5}/{@code width==6}
 * branches) masks timesteps {@code >= maxTimeStep[batch]} per batch row. No backward op exists for
 * this op (helpers/impl/rnn.cpp has no bp counterpart), so this wrapper does not override doDiff
 * and relies on DynamicCustomOp's own default (forward/inference use only).
 */
@NoArgsConstructor
public class DynamicRnn extends DynamicCustomOp {

    public DynamicRnn(@NonNull SameDiff sameDiff, @NonNull SDVariable x, @NonNull SDVariable wx,
                       @NonNull SDVariable wh, @NonNull SDVariable b, SDVariable h0, boolean timeMajor) {
        super(null, sameDiff, wrapFilterNull(x, wx, wh, b, h0));
        addIArgument(timeMajor ? 1 : 0);
    }

    public DynamicRnn(@NonNull INDArray x, @NonNull INDArray wx, @NonNull INDArray wh, @NonNull INDArray b,
                       INDArray h0, boolean timeMajor) {
        super(wrapFilterNull(x, wx, wh, b, h0), null);
        addIArgument(timeMajor ? 1 : 0);
    }

    /** @param maxTimeStep optional per-batch-row [bS] integer step limit, may be null */
    public DynamicRnn(@NonNull SameDiff sameDiff, @NonNull SDVariable x, @NonNull SDVariable wx,
                       @NonNull SDVariable wh, @NonNull SDVariable b, SDVariable h0, SDVariable maxTimeStep,
                       boolean timeMajor) {
        super(null, sameDiff, wrapFilterNull(x, wx, wh, b, h0, maxTimeStep));
        addIArgument(timeMajor ? 1 : 0);
    }

    /** @param maxTimeStep optional per-batch-row [bS] integer step limit, may be null */
    public DynamicRnn(@NonNull INDArray x, @NonNull INDArray wx, @NonNull INDArray wh, @NonNull INDArray b,
                       INDArray h0, INDArray maxTimeStep, boolean timeMajor) {
        super(wrapFilterNull(x, wx, wh, b, h0, maxTimeStep), null);
        addIArgument(timeMajor ? 1 : 0);
    }

    @Override
    public List<DataType> calculateOutputDataTypes(List<DataType> inputDataTypes) {
        Preconditions.checkState(inputDataTypes != null && !inputDataTypes.isEmpty(),
                "Expected at least 1 input to dynamic_rnn, got %s", inputDataTypes);
        // the join of the floating types of x, Wx, Wh, b and the initial state (the same inputs as static_rnn)
        DataType dt = ValueInputDataTypes.joinOfFloating(StaticRnn.valueInputTypes(this, inputDataTypes));
        return Arrays.asList(dt, dt);
    }

    // dynamic_rnn (CUSTOM_OP_IMPL(dynamic_rnn, 4, 2, false, 0, 0)) keeps no higher-level
    // configuration object (unlike LSTMLayerConfig) -- its only arg, timeMajor, is already the
    // flat IArg this wrapper's constructor writes directly, so there is nothing to rebuild.
    @Override
    public void configureFromArguments() {
        // no configuration object to rebuild.
    }

    // h (the full sequence) and hFinal are both unconditional outputs (OUTPUT_VARIABLE(0)/(1) in
    // dynamicRNN.cpp), never gated by a B_ARG the way LSTMLayer's retFullSequence/retLastH/retLastC are.
    @Override
    public int getNumOutputs() {
        return 2;
    }

    @Override
    public String opName() {
        return "dynamic_rnn";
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
