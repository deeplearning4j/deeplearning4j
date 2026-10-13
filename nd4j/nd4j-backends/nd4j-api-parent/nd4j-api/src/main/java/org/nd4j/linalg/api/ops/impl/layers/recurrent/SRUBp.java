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

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;

/**
 * Backprop of {@link SRU} (native op {@code sru_bp}).
 * <p>
 * Inputs are the SRU forward inputs plus the forward op's second output (the cell state
 * sequence) and the incoming gradients: {x, w, b, c0, c, inGradCt, inGradH} or, with the optional
 * dropout mask, {x, w, b, c0, c, inGradCt, inGradH, mask}.
 * <ul>
 *     <li>x [bS, inSize, time], w [3*inSize, inSize], b [2*inSize], c0 [bS, inSize] are the same
 *     arrays passed to the forward {@link SRU}.</li>
 *     <li>c [bS, inSize, time] is {@link SRU}'s second output (the cell state sequence).</li>
 *     <li>inGradCt is the cotangent of c. It accepts either rank 2 [bS, inSize] (the cotangent of
 *     only the <b>last</b> time step of c, matching c0's shape - retained for callers that only
 *     ever produce a last-step cotangent) or rank 3 [bS, inSize, time] (the full per-timestep
 *     cotangent of c, so that a graph consuming c at an interior time step contributes its
 *     gradient correctly instead of being silently dropped). {@link SRU#doDiff(List)} always
 *     passes the full rank-3 cotangent through.</li>
 *     <li>inGradH [bS, inSize, time] is the cotangent of {@link SRU}'s first output h.</li>
 *     <li>mask [bS, inSize], if present, is the same optional dropout mask passed to the forward
 *     {@link SRU}.</li>
 * </ul>
 * Outputs: gradX [bS, inSize, time], gradW [3*inSize, inSize] (reduced over the batch dimension),
 * gradB [2*inSize] (reduced over the batch and time dimensions), gradInit [bS, inSize] (gradient
 * wrt c0). There is no gradient output for the optional mask - it is a fixed dropout pattern, not
 * a learnable input.
 */
@NoArgsConstructor
public class SRUBp extends DynamicCustomOp {

    public SRUBp(@NonNull INDArray x, @NonNull INDArray w, @NonNull INDArray b, @NonNull INDArray c0,
                 @NonNull INDArray c, @NonNull INDArray inGradCt, @NonNull INDArray inGradH) {
        super(wrapFilterNull(x, w, b, c0, c, inGradCt, inGradH), null);
    }

    public SRUBp(@NonNull INDArray x, @NonNull INDArray w, @NonNull INDArray b, @NonNull INDArray c0,
                 @NonNull INDArray c, @NonNull INDArray inGradCt, @NonNull INDArray inGradH, INDArray mask) {
        super(wrapFilterNull(x, w, b, c0, c, inGradCt, inGradH, mask), null);
    }

    public SRUBp(@NonNull SameDiff sameDiff, @NonNull SDVariable x, @NonNull SDVariable w, @NonNull SDVariable b,
                 @NonNull SDVariable c0, @NonNull SDVariable c, @NonNull SDVariable inGradCt,
                 @NonNull SDVariable inGradH) {
        super(null, sameDiff, wrapFilterNull(x, w, b, c0, c, inGradCt, inGradH));
    }

    public SRUBp(@NonNull SameDiff sameDiff, @NonNull SDVariable x, @NonNull SDVariable w, @NonNull SDVariable b,
                 @NonNull SDVariable c0, @NonNull SDVariable c, @NonNull SDVariable inGradCt,
                 @NonNull SDVariable inGradH, SDVariable mask) {
        super(null, sameDiff, wrapFilterNull(x, w, b, c0, c, inGradCt, inGradH, mask));
    }

    /**
     * Built by {@link SRU#doDiff(List)} from the forward op's own inputs/outputs: forwards x, w,
     * b, c0 and the optional mask straight through from the forward op's args, and takes the
     * forward op's own second output (c) as the cell-state input. gradH and inGradCt are supplied
     * by the caller (the upstream cotangents of h and of c, respectively); {@link SRU#doDiff(List)}
     * passes the full, un-sliced rank-3 cotangent of c as inGradCt.
     */
    SRUBp(SameDiff sd, SRU forward, SDVariable gradH, SDVariable inGradCt) {
        super(null, sd, inputsFromForward(forward, gradH, inGradCt));
    }

    private static SDVariable[] inputsFromForward(SRU forward, SDVariable gradH, SDVariable inGradCt) {
        SDVariable[] args = forward.args();
        Preconditions.checkState(args.length == 4 || args.length == 5,
                "Expected 4 or 5 inputs to forward SRU (x, w, b, c0[, mask]), got %s", args.length);
        SDVariable x = args[0];
        SDVariable w = args[1];
        SDVariable b = args[2];
        SDVariable c0 = args[3];
        SDVariable mask = args.length > 4 ? args[4] : null;
        SDVariable c = forward.outputVariables()[1];
        List<SDVariable> inputs = new ArrayList<>(Arrays.asList(x, w, b, c0, c, inGradCt, gradH));
        if (mask != null) inputs.add(mask);
        return inputs.toArray(new SDVariable[0]);
    }

    @Override
    public int getNumOutputs() {
        // gradX, gradW, gradB, gradInit - fixed regardless of whether the optional mask is present.
        return 4;
    }

    @Override
    public List<DataType> calculateOutputDataTypes(List<DataType> inputDataTypes) {
        int count = inputDataTypes == null ? 0 : inputDataTypes.size();
        Preconditions.checkState(inputDataTypes != null && (count == 7 || count == 8),
                "Expected 7 inputs to SRU backprop (x, w, b, c0, c, inGradCt, inGradH) or 8 (plus the mask), got %s",
                inputDataTypes);
        DataType dt = inputDataTypes.get(0);
        Preconditions.checkState(dt.isFPType(), "SRU backprop input x must be a floating point type, got %s", dt);
        // One gradient per differentiable forward input: dLdx, dLdw, dLdb, dLdc0.
        return Arrays.asList(dt, dt, dt, dt);
    }

    @Override
    public String opName() {
        return "sru_bp";
    }
}
