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
import org.nd4j.autodiff.samediff.SDIndex;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.common.base.Preconditions;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ops.ValueInputDataTypes;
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
        // One gradient per differentiable forward input: dLdx, dLdw, dLdb, dLdc0. All have x's type when it is
        // floating, as before; for an integer or bool x, sru's compute type, the join of the floating operand types
        // (FLOAT32 when none is floating), as native's shape function gives it.
        DataType x = inputDataTypes.get(0);
        DataType dt = x.isFPType() ? x : ValueInputDataTypes.joinOfFloating(inputDataTypes);
        return Arrays.asList(dt, dt, dt, dt);
    }

    /**
     * Second order: reconstructs this op's own value by replaying {@link RecurrentCellMath#sruForward}
     * forward over the (static) time extent and {@link RecurrentCellMath#sruBackward} backward
     * through time (sweeps 1-2, exactly matching native {@code sru_bp}), then differentiates that
     * reconstruction a second time via {@link RecurrentCellMath#sruBackwardGrad} (sweep 3, threading
     * the second-order sensitivity on c0 through the time axis) followed by one more
     * {@link RecurrentCellMath#sruBackward} pass per step to push that same sensitivity back through
     * sweep 1's own x/W dependency (sweep 4) - see the architecture note on
     * {@link RecurrentCellMath.SruBackwardGrad}. x is masked, if a mask is present, before the time
     * loop (matching native, which applies the dropout mask once to the whole sequence); the
     * gradient wrt the original (unmasked) x is recovered by multiplying back through the same mask
     * after the loop.
     */
    @Override
    public List<SDVariable> doDiff(List<SDVariable> grads) {
        SDVariable[] a = args();
        int n = a.length;
        boolean hasMask = n == 8;
        SDVariable x = a[0];
        SDVariable w = a[1];
        SDVariable b = a[2];
        SDVariable c0 = a[3];
        SDVariable inGradCt = a[5];
        SDVariable inGradH = a[6];
        SDVariable mask = hasMask ? a[7] : null;

        // Three/two equal splits along a constant axis need no size value at all - sd.split's
        // num_split is a compile-time constant, so this works even when w/b are themselves
        // ARRAY-typed (the output of a cast, concat, or PEFT/optimizer weight merge), not just a
        // statically-shaped leaf.
        SDVariable[] wSplit = sameDiff.split(w, 3, 0);
        SDVariable Wz = wSplit[0], Wf = wSplit[1], Wr = wSplit[2];
        SDVariable[] bSplit = sameDiff.split(b, 2, 0);
        SDVariable bf = bSplit[0], br = bSplit[1];

        // expandDims instead of reshape(bS,K,1): mask can be an ARRAY (e.g. computed upstream by a
        // sampling op) rather than a leaf, so its batch size is not always a Java value.
        SDVariable maskReshaped = mask != null ? sameDiff.expandDims(mask, 2) : null;
        SDVariable xm = mask != null ? x.mul(maskReshaped) : x;
        // inGradCt's shape is unreadable when it is an ARRAY. The only production path that builds
        // this op - SRU#doDiff - always passes the full rank-3 cotangent (see this op's class
        // javadoc); the rank-2 "last step only" convention is reachable solely through the public
        // constructor with a caller-supplied, necessarily concretely-shaped tensor. So: trust the
        // shape when it is readable (covers every existing rank-2 and rank-3 static-shape case
        // unchanged), and default to the rank-3 convention - the only one a dynamic-shape ARRAY can
        // actually arrive through - when it is not.
        long[] inGradCtShape = inGradCt.getShape();
        boolean ctRank3 = inGradCtShape == null || inGradCtShape.length == 3;

        SDVariable c = a[4];
        SDVariable UxEff = mask != null ? grads.get(0).mul(maskReshaped) : grads.get(0);

        // x is [bS,inSize,time] - time is axis 2, not axis 0 like GRU/LSTM-layer's [T,bS,...]
        // convention - so the dynamic-T check reads x's shape at axis 2.
        long[] xShape = x.getShape();
        boolean dynamicT = xShape == null || xShape[2] < 0;
        if (dynamicT) {
            RecurrentCellMath.SruBpDynamicResult dyn = RecurrentCellMath.sruBpDynamicSecondOrder(sameDiff, xm, c0, c,
                    Wz, Wf, Wr, bf, br, inGradCt, inGradH, ctRank3, UxEff, grads.get(1), grads.get(2),
                    grads.get(3), x.dataType());
            SDVariable dXDyn = mask != null ? dyn.dX.mul(maskReshaped) : dyn.dX;

            List<SDVariable> dynResult = new ArrayList<>();
            dynResult.add(dXDyn);
            dynResult.add(dyn.dW);
            dynResult.add(dyn.dB);
            dynResult.add(dyn.dC0);
            dynResult.add(dyn.dC);
            dynResult.add(dyn.dLdInGradCt);
            dynResult.add(dyn.dLdInGradH);
            if (hasMask) dynResult.add(sameDiff.zerosLike(mask));
            return dynResult;
        }
        int N = (int) xShape[2];

        // ---- Per-step forward bundles using sru_bp's given cell-state input c (a[4]) ----
        RecurrentCellMath.SruForward[] fwdSteps = new RecurrentCellMath.SruForward[N];
        for (int t = 0; t < N; t++) {
            SDVariable xt = xm.get(SDIndex.all(), SDIndex.all(), SDIndex.point(t));
            SDVariable ct = c.get(SDIndex.all(), SDIndex.all(), SDIndex.point(t));
            SDVariable cPrev = t == 0 ? c0 : c.get(SDIndex.all(), SDIndex.all(), SDIndex.point(t - 1));
            fwdSteps[t] = RecurrentCellMath.sruForwardWithGivenC(sameDiff, xt, cPrev, ct, Wz, Wf, Wr, bf, br);
        }

        // ---- Sweep 1 (backward): SRUBp's own first-order value, t=N-1..0 ----
        RecurrentCellMath.SruBackward[] bwSteps = new RecurrentCellMath.SruBackward[N];
        SDVariable carried = null;
        for (int t = N - 1; t >= 0; t--) {
            SDVariable extCt;
            if (ctRank3) {
                extCt = inGradCt.get(SDIndex.all(), SDIndex.all(), SDIndex.point(t));
            } else {
                extCt = (t == N - 1) ? inGradCt : sameDiff.zerosLike(c0);
            }
            SDVariable dCt = carried == null ? extCt : extCt.add(carried);
            SDVariable dHt = inGradH.get(SDIndex.all(), SDIndex.all(), SDIndex.point(t));
            RecurrentCellMath.SruBackward bw = RecurrentCellMath.sruBackward(sameDiff, fwdSteps[t], dHt, dCt);
            bwSteps[t] = bw;
            carried = bw.dC0;
        }

        SDVariable UW = grads.get(1);
        SDVariable Ub = grads.get(2);
        SDVariable Uc0Ext = grads.get(3);
        SDVariable[] UWSplit = sameDiff.split(UW, 3, 0);
        SDVariable UWz = UWSplit[0], UWf = UWSplit[1], UWr = UWSplit[2];
        SDVariable[] UbSplit = sameDiff.split(Ub, 2, 0);
        SDVariable Ubf = UbSplit[0], Ubr = UbSplit[1];

        // ---- Sweep 2 (forward): differentiate sru_bp's per-step formula, t=0..N-1 ----
        SDVariable[] dXmTotal = new SDVariable[N];
        SDVariable[] dCTotal = new SDVariable[N];
        SDVariable[] dLdInGradHTotal = new SDVariable[N];
        SDVariable[] dLdInGradCtPerStep = new SDVariable[N];
        SDVariable dWTotal = null, dBTotal = null, dC0Total = null;
        SDVariable uc0T = Uc0Ext;
        for (int t = 0; t < N; t++) {
            SDVariable uxT = UxEff.get(SDIndex.all(), SDIndex.all(), SDIndex.point(t));
            RecurrentCellMath.SruBackwardGrad g3 = RecurrentCellMath.sruBackwardGrad(sameDiff, fwdSteps[t],
                    bwSteps[t], uxT, uc0T, UWz, UWf, UWr, Ubf, Ubr);
            dXmTotal[t] = g3.Vx;
            dWTotal = dWTotal == null ? g3.VW : dWTotal.add(g3.VW);
            dBTotal = dBTotal == null ? g3.Vb : dBTotal.add(g3.Vb);
            dCTotal[t] = g3.Vc;
            if (t == 0) {
                dC0Total = g3.Vc0;
            } else {
                dCTotal[t - 1] = dCTotal[t - 1].add(g3.Vc0);
            }
            dLdInGradHTotal[t] = g3.VdH;
            dLdInGradCtPerStep[t] = g3.VdC;
            uc0T = g3.VdC;
        }

        SDVariable dXm = sameDiff.stack(2, dXmTotal);
        SDVariable dX = mask != null ? dXm.mul(maskReshaped) : dXm;

        List<SDVariable> result = new ArrayList<>();
        result.add(dX);
        result.add(dWTotal);
        result.add(dBTotal);
        result.add(dC0Total);
        result.add(sameDiff.stack(2, dCTotal));
        result.add(ctRank3 ? sameDiff.stack(2, dLdInGradCtPerStep) : dLdInGradCtPerStep[N - 1]);
        result.add(sameDiff.stack(2, dLdInGradHTotal));
        if (hasMask) result.add(sameDiff.zerosLike(mask));
        return result;
    }

    @Override
    public String opName() {
        return "sru_bp";
    }
}
