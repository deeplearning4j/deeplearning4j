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
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;

import java.util.Arrays;
import java.util.ArrayList;
import java.util.Collections;
import java.util.List;

/**
 * Gated Recurrent Unit over a whole sequence (native op {@code gru}).
 * <p>
 * Inputs: x [time, bS, nIn], hI [bS, nOut], Wx [nIn, 3*nOut], Wh [nOut, 3*nOut], b [3*nOut] and an optional
 * recurrent cell bias bRc [nOut]. Gate order along the 3*nOut axis is [reset, update, cell]:
 * <pre>
 *   r = sigmoid(x Wxr + h Whr + br),  u = sigmoid(x Wxu + h Whu + bu)
 *   linearBeforeReset = true : c = tanh(x Wxc + bc + r * (h Whc + bRc))   (cuDNN, ONNX linear_before_reset=1)
 *   linearBeforeReset = false: c = tanh(x Wxc + bc + (r * h) Whc + bRc)   (ONNX linear_before_reset=0)
 *   h = (1 - u) * c + u * h
 * </pre>
 * The mode is boolean argument 0. When no boolean argument is given the op computes linearBeforeReset = true, which
 * is what the op always computed before the mode existed.
 * Output: h [time, bS, nOut].
 */
@NoArgsConstructor
public class GRU extends DynamicCustomOp {

    /** Linear-before-reset GRU without a recurrent cell bias (the historical behaviour; no boolean argument). */
    public GRU(@NonNull SameDiff sameDiff, @NonNull SDVariable x, @NonNull SDVariable hI, @NonNull SDVariable Wx, @NonNull SDVariable Wh, @NonNull SDVariable biases) {
        super(null, sameDiff, new SDVariable[]{x, hI, Wx, Wh, biases});

    }

    /**
     * @param recurrentCellBias optional recurrent cell bias bRc [nOut], may be null
     * @param linearBeforeReset true: c = tanh(x Wxc + bc + r * (h Whc + bRc)); false: c = tanh(x Wxc + bc + (r * h) Whc + bRc)
     */
    public GRU(@NonNull SameDiff sameDiff, @NonNull SDVariable x, @NonNull SDVariable hI, @NonNull SDVariable Wx, @NonNull SDVariable Wh,
               @NonNull SDVariable biases, SDVariable recurrentCellBias, boolean linearBeforeReset) {
        super(null, sameDiff, recurrentCellBias == null
                ? new SDVariable[]{x, hI, Wx, Wh, biases}
                : new SDVariable[]{x, hI, Wx, Wh, biases, recurrentCellBias});
        addBArgument(linearBeforeReset);
    }

    /** Linear-before-reset GRU without a recurrent cell bias (the historical behaviour; no boolean argument). */
    public GRU(@NonNull INDArray x, @NonNull INDArray hI, @NonNull INDArray Wx, @NonNull INDArray Wh, @NonNull INDArray biases) {
        super(new INDArray[]{x, hI, Wx, Wh, biases}, null);

    }

    /**
     * @param recurrentCellBias optional recurrent cell bias bRc [nOut], may be null
     * @param linearBeforeReset true: c = tanh(x Wxc + bc + r * (h Whc + bRc)); false: c = tanh(x Wxc + bc + (r * h) Whc + bRc)
     */
    public GRU(@NonNull INDArray x, @NonNull INDArray hI, @NonNull INDArray Wx, @NonNull INDArray Wh, @NonNull INDArray biases,
               INDArray recurrentCellBias, boolean linearBeforeReset) {
        super(recurrentCellBias == null
                ? new INDArray[]{x, hI, Wx, Wh, biases}
                : new INDArray[]{x, hI, Wx, Wh, biases, recurrentCellBias}, null);
        addBArgument(linearBeforeReset);
    }

    /**
     * @return the cell form this op computes: boolean argument 0, or true (linear before reset) when it is absent
     */
    public boolean isLinearBeforeReset() {
        return numBArguments() == 0 || getBArgument(0);
    }

    /** Native sequence_lens is last, with BArg(1) distinguishing it from the optional recurrent bias. */
    public boolean hasSequenceLengths() {
        return numBArguments() > 1 && getBArgument(1);
    }

    public GRU(SameDiff sd, SDVariable x, SDVariable hI, SDVariable Wx, SDVariable Wh, SDVariable b,
               SDVariable bRc, SDVariable sequenceLengths, boolean linearBeforeReset, int gateActivation,
               int candidateActivation, double clip, double gateAlpha, double gateBeta,
               double candidateAlpha, double candidateBeta) {
        super(null, sd, inputs(x, hI, Wx, Wh, b, bRc, sequenceLengths));
        configure(linearBeforeReset, sequenceLengths != null, gateActivation, candidateActivation,
                clip, gateAlpha, gateBeta, candidateAlpha, candidateBeta);
    }

    public GRU(INDArray x, INDArray hI, INDArray Wx, INDArray Wh, INDArray b, INDArray bRc,
               INDArray sequenceLengths, boolean linearBeforeReset, int gateActivation, int candidateActivation,
               double clip, double gateAlpha, double gateBeta, double candidateAlpha, double candidateBeta) {
        super(inputs(x, hI, Wx, Wh, b, bRc, sequenceLengths), null);
        configure(linearBeforeReset, sequenceLengths != null, gateActivation, candidateActivation,
                clip, gateAlpha, gateBeta, candidateAlpha, candidateBeta);
    }

    private static SDVariable[] inputs(SDVariable x, SDVariable hI, SDVariable Wx, SDVariable Wh, SDVariable b,
                                       SDVariable bRc, SDVariable lengths) {
        List<SDVariable> inputs = new ArrayList<>(Arrays.asList(x, hI, Wx, Wh, b));
        if (bRc != null) inputs.add(bRc);
        if (lengths != null) inputs.add(lengths);
        return inputs.toArray(new SDVariable[0]);
    }

    private static INDArray[] inputs(INDArray x, INDArray hI, INDArray Wx, INDArray Wh, INDArray b,
                                     INDArray bRc, INDArray lengths) {
        List<INDArray> inputs = new ArrayList<>(Arrays.asList(x, hI, Wx, Wh, b));
        if (bRc != null) inputs.add(bRc);
        if (lengths != null) inputs.add(lengths);
        return inputs.toArray(new INDArray[0]);
    }

    private void configure(boolean mode, boolean lengths, int f, int g, double clip,
                           double af, double bf, double ag, double bg) {
        Preconditions.checkArgument(f >= 0 && f <= 10 && g >= 0 && g <= 10, "GRU activation IDs must be 0..10");
        Preconditions.checkArgument(Double.isFinite(clip) && (clip == -1 || clip >= 0), "GRU clip must be -1 or nonnegative");
        Preconditions.checkArgument(Double.isFinite(af) && Double.isFinite(bf) && Double.isFinite(ag) && Double.isFinite(bg),
                "GRU activation parameters must be finite");
        addBArgument(mode);
        if (lengths) addBArgument(true);
        // Sigmoid/Tanh have no alpha/beta parameters; do not perturb the no-option math path.
        if (f != 2 || g != 0 || clip != -1) {
            addIArgument(f, g);
            addTArgument(clip, af, bf, ag, bg);
        }
    }

    @Override
    public List<DataType> calculateOutputDataTypes(List<DataType> inputDataTypes) {
        int count = inputDataTypes == null ? 0 : inputDataTypes.size() - (hasSequenceLengths() ? 1 : 0);
        Preconditions.checkState(inputDataTypes != null && (count == 5 || count == 6),
                "Expected 5 inputs to GRU (input, initial cell output, input-to-hidden weights, hidden-to-hidden weights, biases)" +
                        " or 6 (plus the recurrent cell bias), got %s", inputDataTypes);
        DataType dt = inputDataTypes.get(1);
        for (int i = 0; i < count; i++) {
            Preconditions.checkState(inputDataTypes.get(i).isFPType() && inputDataTypes.get(i) == dt,
                    "All GRU data inputs must share a floating dtype, got %s at index %s", inputDataTypes.get(i), i);
        }
        if (hasSequenceLengths()) Preconditions.checkState(inputDataTypes.get(count).isIntType(), "GRU lengths must be integer");
        Preconditions.checkState(dt.isFPType(), "Input type 1 must be a floating point type, got %s", dt);
        return Collections.singletonList(dt);
    }

    @Override
    public List<SDVariable> doDiff(List<SDVariable> grads) {
        List<SDVariable> result = new ArrayList<>(Arrays.asList(new GRUBp(sameDiff, this, grads.get(0)).outputVariables()));
        if (hasSequenceLengths()) result.add(sameDiff.zerosLike(arg(args().length - 1)));
        return result;
    }


    @Override
    public String opName() {
        return "gru";
    }
}
