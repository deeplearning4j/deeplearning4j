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

    /**
     * @param recurrentCellBias optional recurrent cell bias bRc [nOut], may be null
     * @param lengths optional native {@code sequence_lens} [bS], may be null. Mirrors every input
     *     the forward {@link GRU#GRU(SameDiff, SDVariable, SDVariable, SDVariable, SDVariable,
     *     SDVariable, SDVariable, SDVariable, boolean, int, int, double, double, double, double, double)}
     *     sequenceLengths constructor accepts, so GRUBp is directly constructible (not only
     *     reachable indirectly through {@link GRU#doDiff}) with the same lengths masking.
     * @param linearBeforeReset the cell form of the forward GRU being differentiated
     */
    public GRUBp(@NonNull SameDiff sameDiff, @NonNull SDVariable x, @NonNull SDVariable hI, @NonNull SDVariable Wx, @NonNull SDVariable Wh,
                 @NonNull SDVariable biases, SDVariable recurrentCellBias, SDVariable lengths, @NonNull SDVariable dLdh,
                 boolean linearBeforeReset) {
        super(null, sameDiff, inputsWithLengths(x, hI, Wx, Wh, biases, recurrentCellBias, lengths, dLdh));
        addBArgument(linearBeforeReset);
        addBArgument(lengths != null);
    }

    private static SDVariable[] inputsWithLengths(SDVariable x, SDVariable hI, SDVariable Wx, SDVariable Wh,
            SDVariable biases, SDVariable recurrentCellBias, SDVariable lengths, SDVariable dLdh) {
        List<SDVariable> inputs = new ArrayList<>(Arrays.asList(x, hI, Wx, Wh, biases));
        if (recurrentCellBias != null) inputs.add(recurrentCellBias);
        if (lengths != null) inputs.add(lengths);
        inputs.add(dLdh);
        return inputs.toArray(new SDVariable[0]);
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

    /**
     * Second-order gradient. Re-expresses GRUBp's own value as an unrolled, time-static graph of
     * {@link RecurrentCellMath#gruLayerForward} (sweep 1, t=0..T-1) immediately followed by
     * {@link RecurrentCellMath#gruLayerBackward} (sweep 2, t=T-1..0, the per-timestep closed form
     * that reconstructs GRUBp's own dX/dHI/dWx/dWh/dB/dBRc exactly), then differentiates that whole
     * graph a second time: sweep 3 ({@link RecurrentCellMath#gruLayerBackwardGrad}, t=0..T-1,
     * threading VG forward since sweep 2's own construction order was t=T-1..0) supplies Vx/Vh
     * (direct contributions) plus Vr/Vu/Vc (sensitivities on sweep 2's r/u/c arguments that still
     * need to flow back through sweep 1); sweep 4 (another call to
     * {@link RecurrentCellMath#gruLayerBackward}, t=T-1..0 - ordinary BPTT direction, since it is
     * differentiating sweep 1) feeds sweep 3's Vr/Vu/Vc back in as dR/dU/dC to pick up exactly that.
     * The two sweeps' per-timestep/per-weight contributions are summed.
     * <p>
     * {@code lengths} (native {@code sequence_lens}, reachable via the public constructor
     * {@code GRU(SameDiff, x, hI, Wx, Wh, b, bRc, sequenceLengths, ...)}) sits between {@code bRc}
     * and {@code dLdh} in {@code args()} and is masked exactly like {@link RecurrentCellMath#lstmLayerUnrolledForward}'s
     * sequence-length handling - every row's valid window is a prefix (native gru.cpp's gruTimeLoop never
     * computes anything past a row's own length at all, nullifying {@code h} first); a masked step
     * contributes zero to the full-sequence output and to every weight gradient (the mask scales the
     * gradient seed entering {@link RecurrentCellMath#gruLayerBackward} to exactly zero, which the
     * cell backward already turns into a zero contribution with no extra gating), while the
     * recurrence carry freezes at the last valid {@code h} so {@code dLdhI} comes out correct.
     * Native's own backward contract produces no gradient for the integer {@code lengths} input
     * (see {@link #calculateOutputDataTypes}'s comment), but {@code doDiff} still owes one gradient
     * per {@code args()} entry - {@code zerosLike(lengths)}, the same convention {@code LSTMBlock}
     * and {@code LSTMLayerBp} use for their own integer metadata inputs.
     */
    @Override
    public List<SDVariable> doDiff(List<SDVariable> grads) {
        SDVariable[] a = args();
        int n = a.length;
        boolean hasLengths = numBArguments() > 1 && getBArgument(1);
        boolean hasBRc = n - 1 - (hasLengths ? 1 : 0) == 6;
        SDVariable x = a[0];
        SDVariable hI = a[1];
        SDVariable Wx = a[2];
        SDVariable Wh = a[3];
        SDVariable b = a[4];
        int idx = 5;
        SDVariable bRc = hasBRc ? a[idx++] : null;
        SDVariable lengths = hasLengths ? a[idx++] : null;
        SDVariable dLdh = a[n - 1];
        boolean linearBeforeReset = numBArguments() == 0 || getBArgument(0);
        DataType dType = x.dataType();
        SDVariable seqLenFloat = lengths == null ? null : lengths.castTo(dType);

        // x is ARRAY (getShape()==null) whenever this op is reached from a real backprop graph -
        // x.getShape()[0] there is also -1 for a placeholder with an unknown time dim - so a Java
        // for-loop over T cannot be built; delegate to the whileLoop/TensorArray-based
        // reconstruction instead (see RecurrentCellMath#gruBpDynamicSecondOrder for why).
        long[] xShape = x.getShape();
        if (xShape == null || xShape[0] < 0) {
            SDVariable Ux = grads.get(0);
            SDVariable Uh0 = grads.get(1);
            SDVariable UWx = grads.get(2);
            SDVariable UWh = grads.get(3);
            SDVariable Ub = grads.get(4);
            SDVariable UbRc = hasBRc ? grads.get(5) : null;
            RecurrentCellMath.GruBpDynamicResult dyn = RecurrentCellMath.gruBpDynamicSecondOrder(sameDiff, x, hI,
                    Wx, Wh, b, bRc, seqLenFloat, linearBeforeReset, hasBRc, dLdh, Ux, Uh0, UWx, UWh, Ub, UbRc, dType);
            List<SDVariable> dynResult = new ArrayList<>();
            dynResult.add(dyn.dX);
            dynResult.add(dyn.dHI);
            dynResult.add(dyn.dWx);
            dynResult.add(dyn.dWh);
            dynResult.add(dyn.dB);
            if (hasBRc) dynResult.add(dyn.dBRc);
            if (hasLengths) dynResult.add(sameDiff.zerosLike(lengths));
            dynResult.add(dyn.dLdh);
            return dynResult;
        }
        int T = (int) xShape[0];

        // ---- Sweep 1: forward recurrence ----
        RecurrentCellMath.GruLayerUnrolledForward unrolled = RecurrentCellMath.gruLayerUnrolledForward(sameDiff, x,
                hI, Wx, Wh, b, bRc, seqLenFloat, linearBeforeReset, T, dType);
        SDVariable[] xSteps = unrolled.xSteps;
        SDVariable[] hPrevSteps = unrolled.hPrevSteps;
        RecurrentCellMath.GruLayerForward[] fwdSteps = unrolled.steps;

        // ---- Sweep 2: backward through time - GRUBp's own first-order value ----
        RecurrentCellMath.GruLayerBackward[] bwSteps = new RecurrentCellMath.GruLayerBackward[T];
        SDVariable[] gSteps = new SDVariable[T];
        SDVariable carried = null;
        for (int t = T - 1; t >= 0; t--) {
            SDVariable gT = dLdh.get(SDIndex.point(t), SDIndex.all(), SDIndex.all());
            SDVariable carriedIn = carried;
            SDVariable gTTotal = carriedIn == null ? gT : gT.add(carriedIn);
            RecurrentCellMath.GruLayerForward fwdT = fwdSteps[t];
            SDVariable mask = RecurrentCellMath.seqLenMask(sameDiff, seqLenFloat, t, T, false, dType);
            SDVariable gTMasked = mask == null ? gTTotal : mask.mul(gTTotal);
            gSteps[t] = gTMasked;
            SDVariable zero = sameDiff.zerosLike(fwdT.r);
            RecurrentCellMath.GruLayerBackward bw = RecurrentCellMath.gruLayerBackward(sameDiff, xSteps[t],
                    hPrevSteps[t], fwdT.r, fwdT.u, fwdT.c, Wx, Wh, bRc, linearBeforeReset, gTMasked, zero, zero,
                    zero);
            bwSteps[t] = bw;
            if (mask == null) {
                carried = bw.dHLast;
            } else {
                SDVariable oneMinus = mask.rsub(1.0);
                carried = bw.dHLast.add(oneMinus.mul(carriedIn == null ? sameDiff.zerosLike(fwdT.h) : carriedIn));
            }
        }

        SDVariable Ux = grads.get(0);
        SDVariable Uh0 = grads.get(1);
        SDVariable UWx = grads.get(2);
        SDVariable UWh = grads.get(3);
        SDVariable Ub = grads.get(4);
        SDVariable UbRc = hasBRc ? grads.get(5) : null;

        // ---- Sweep 3: differentiate sweep 2's per-step formula, t=0..T-1, threading VG ----
        RecurrentCellMath.GruLayerBackwardGrad[] g3Steps = new RecurrentCellMath.GruLayerBackwardGrad[T];
        SDVariable[] dLdhTotal = new SDVariable[T];
        SDVariable uhT = Uh0;
        for (int t = 0; t < T; t++) {
            SDVariable uxT = Ux.get(SDIndex.point(t), SDIndex.all(), SDIndex.all());
            RecurrentCellMath.GruLayerForward fwdT = fwdSteps[t];
            RecurrentCellMath.GruLayerBackwardGrad g3 = RecurrentCellMath.gruLayerBackwardGrad(sameDiff, xSteps[t],
                    hPrevSteps[t], fwdT.r, fwdT.u, fwdT.c, Wx, Wh, gSteps[t], hasBRc, linearBeforeReset, bwSteps[t],
                    uxT, uhT, UWx, UWh, Ub, UbRc);
            g3Steps[t] = g3;
            SDVariable mask = RecurrentCellMath.seqLenMask(sameDiff, seqLenFloat, t, T, false, dType);
            SDVariable gMask = mask == null ? g3.VG : mask.mul(g3.VG);
            SDVariable gSeed = mask == null ? g3.VG : gMask.add(mask.rsub(1.0).mul(uhT));
            dLdhTotal[t] = gMask;
            uhT = gSeed;
        }

        // ---- Sweep 4: propagate Vr/Vu/Vc back through sweep 1's own backward, t=T-1..0 ----
        SDVariable[] dXTotal = new SDVariable[T];
        SDVariable dWxTotal = null, dWhTotal = null, dBTotal = null, dBRcTotal = null;
        SDVariable carry4 = null;
        for (int t = T - 1; t >= 0; t--) {
            RecurrentCellMath.GruLayerForward fwdT = fwdSteps[t];
            SDVariable mask = RecurrentCellMath.seqLenMask(sameDiff, seqLenFloat, t, T, false, dType);
            SDVariable carry4In = carry4 == null ? sameDiff.zerosLike(fwdT.h) : carry4;
            SDVariable dHForSweep4 = mask == null ? carry4In : mask.mul(carry4In);
            RecurrentCellMath.GruLayerBackwardGrad g3T = g3Steps[t];
            SDVariable zeroR = sameDiff.zerosLike(fwdT.r);
            SDVariable zeroU = sameDiff.zerosLike(fwdT.u);
            SDVariable zeroC = sameDiff.zerosLike(fwdT.c);
            RecurrentCellMath.GruLayerBackward g4 = RecurrentCellMath.gruLayerBackward(sameDiff, xSteps[t],
                    hPrevSteps[t], fwdT.r, fwdT.u, fwdT.c, Wx, Wh, bRc, linearBeforeReset, dHForSweep4, zeroR,
                    zeroU, zeroC);

            dXTotal[t] = g3T.Vx.add(g4.dX);
            dWxTotal = dWxTotal == null ? g3T.VWx.add(g4.dWx) : dWxTotal.add(g3T.VWx).add(g4.dWx);
            dWhTotal = dWhTotal == null ? g3T.VWh.add(g4.dWh) : dWhTotal.add(g3T.VWh).add(g4.dWh);
            dBTotal = dBTotal == null ? g3T.Vb.add(g4.dB) : dBTotal.add(g3T.Vb).add(g4.dB);
            if (hasBRc) {
                dBRcTotal = dBRcTotal == null ? g3T.VbRc.add(g4.dBRc) : dBRcTotal.add(g3T.VbRc).add(g4.dBRc);
            }

            SDVariable bypass = mask == null ? sameDiff.zerosLike(fwdT.h) : mask.rsub(1.0).mul(carry4In);
            carry4 = g3T.Vh.add(g4.dHLast).add(bypass);
        }
        SDVariable dHITotal = carry4;

        SDVariable dX = sameDiff.stack(0, dXTotal);
        List<SDVariable> result = new ArrayList<>();
        result.add(dX);
        result.add(dHITotal);
        result.add(dWxTotal);
        result.add(dWhTotal);
        result.add(dBTotal);
        if (hasBRc) result.add(dBRcTotal);
        if (hasLengths) result.add(sameDiff.zerosLike(lengths));
        result.add(sameDiff.stack(0, dLdhTotal));
        return result;
    }
}
