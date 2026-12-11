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

import lombok.Getter;
import lombok.NoArgsConstructor;
import lombok.NonNull;
import org.nd4j.autodiff.samediff.SDIndex;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.common.base.Preconditions;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.api.ops.impl.transforms.custom.JoinedFloatingOutputType;
import org.nd4j.linalg.api.ops.impl.layers.recurrent.config.LSTMLayerConfig;
import org.nd4j.linalg.api.ops.impl.layers.recurrent.weights.LSTMLayerWeights;
import org.nd4j.linalg.api.ops.impl.shape.tensorops.TensorArray;
import org.nd4j.linalg.api.ops.impl.shape.tensorops.TensorArrayWrite;
import org.nd4j.shade.guava.primitives.Booleans;

import java.util.ArrayList;
import java.util.List;
import java.util.Map;


@NoArgsConstructor
public class LSTMLayerBp extends DynamicCustomOp {

    @Getter
    private LSTMLayerConfig configuration;

    @Getter
    private LSTMLayerWeights weights;

    private SDVariable cLast;
    private SDVariable yLast;
    private SDVariable maxTSLength;


    public LSTMLayerBp(@NonNull SameDiff sameDiff, @NonNull SDVariable x, SDVariable cLast, SDVariable yLast, SDVariable maxTSLength, @NonNull LSTMLayerWeights weights, @NonNull LSTMLayerConfig configuration,
                       SDVariable dLdh, SDVariable dLdhL, SDVariable dLdcL) {
        super("lstmLayer_bp", sameDiff, wrapFilterNull(x, weights.getWeights(), weights.getRWeights(), weights.getBias(),
                maxTSLength, yLast, cLast, weights.getPeepholeWeights(), dLdh, dLdhL, dLdcL));
        this.configuration = configuration;
        this.weights = weights;
        this.cLast = cLast;
        this.yLast = yLast;
        this.maxTSLength = maxTSLength;
        addIArgument(iArgs());
        addTArgument(tArgs());
        addBArgument(bArgs(weights, maxTSLength, yLast, cLast));


        Preconditions.checkState(this.configuration.isRetLastH() || this.configuration.isRetLastC() || this.configuration.isRetFullSequence(),
                "You have to specify at least one output you want to return. Use isRetLastC, isRetLast and isRetFullSequence  methods  in LSTMLayerConfig builder to specify them");


    }

    @Override
    public List<DataType> calculateOutputDataTypes(List<DataType> inputDataTypes) {
        // Gradient i is input i's (x, Wx, Wr, b?, seqLen?, hI?, cI?, Wp?): that type when it is floating, as before,
        // and otherwise the joined floating type of the value inputs, every input but the sequence lengths (an index,
        // following the optional bias), as native's shape function gives it. seqLen's own (zero) gradient is such a
        // widened gradient.
        int seqLenIndex = maxTSLength != null ? 3 + (weights.hasBias() ? 1 : 0) : -1;
        List<DataType> valueTypes = new ArrayList<>();
        for (int i = 0; i < inputDataTypes.size(); i++) {
            if (i != seqLenIndex)
                valueTypes.add(inputDataTypes.get(i));
        }

        int count = 3;
        if (weights.hasBias())
            count++;
        if (maxTSLength != null)
            count++;
        if (yLast != null)
            count++;
        if (cLast != null)
            count++;
        if (weights.hasPH())
            count++;
        List<DataType> ret = new ArrayList<>();
        for (int i = 0; i < count; i++)
            ret.add(JoinedFloatingOutputType.gradientOf(inputDataTypes.get(i), valueTypes));
        return ret;
    }


    private static final class DirInputs {
        SDVariable Wx, Wr, b, Wp, hI, cI, dLdhDirTns, dLdhL, dLdcL, UWx, UWr, Ub, UWp, UHLastExt, UCLastExt;
        boolean bwdTraversal, endAnchoredMask;
    }

    private static final class DirResult {
        // dX/dLdhGrad are already-stacked [T,bS,nIn]/[T,bS,nOut] tensors (stacked inside
        // runSingleDirection/runSingleDirectionDynamic, not by the caller) specifically so the
        // bidirectional-combining code below can operate on them as ordinary whole tensors
        // (add/concat) regardless of whether T was static or dynamic - a dynamic-T result has no
        // Java-side per-timestep array to index.
        SDVariable dX;
        SDVariable dWx, dWr, dB, dWp, dHI, dCI;
        SDVariable dLdhGrad;
        SDVariable dLdhLGrad, dLdcLGrad;
    }

    /**
     * Second order: reconstructs this op's own value by replaying {@link RecurrentCellMath#lstmLayerForward}
     * forward over the (static) time extent and {@link RecurrentCellMath#lstmLayerBackward} backward
     * through time (sweeps 1-2, exactly matching native {@code lstmLayer_bp}), then differentiates
     * that reconstruction a second time via {@link RecurrentCellMath#lstmLayerBackwardGrad} (sweep 3,
     * threading the second-order sensitivity on hLast/cLast through the time axis) followed by one
     * more {@link RecurrentCellMath#lstmLayerBackward} pass per step to push those same sensitivities
     * back through sweep 1's own x/Wx/Wr/Wp dependency (sweep 4) - see the architecture note on
     * {@link RecurrentCellMath.LstmLayerBackwardGrad}. {@link #runSingleDirection} is this single-direction
     * pipeline when T is statically known from {@code x.getShape()}; {@link #runSingleDirectionDynamic}
     * is the same pipeline expressed with {@link SameDiff#whileLoop} for an ARRAY/unknown-time-dim x,
     * selected by {@code doDiff}'s own {@code dynamicT} check - both return the same {@link DirResult}
     * shape so every call site and the whole bidirectional-combining block below is shared unchanged
     * between the two. FWD/BWD run whichever pipeline once (BWD traverses arrIdx = T-1-t). BIDIR_SUM/BIDIR_CONCAT (native
     * lstmLayer.cpp's bidirectional branches) slice Wx/Wr/Wp/b/hI/cI/dLdhL/dLdcL and their second-order seeds
     * on their own leading size-2 axis and run it twice (direction 1 is always a BWD-style traversal),
     * then recombine: dX adds (x is shared by both directions), dWx/dWr/dWp/db/dHI/dCI restack into the
     * size-2 axis, and dLdh either passes through unsplit (SUM: h = hFwd+hBwd, so both directions see
     * an identical copy of the seed and their contributions add back) or splits along the feature axis
     * (CONCAT: h = concat(hFwd, hBwd), so dLdh's first/second nOut-wide half feeds the matching
     * direction, and the two gradient halves concat back). BIDIR_EXTRA_DIM/T2NS are excluded together:
     * lstmLayer.cpp's own REQUIRE_TRUE ties directionMode==4 to dataFormat==3 one-for-one, and
     * T2NS is a 4D ONNX-only layout (LSTMLayerConfig's javadoc: {@code [sL,2,bS,nOut]}), not a
     * permutation of the TNS/NTS/NST family this op otherwise handles.
     *
     * Sequence-length masking (native lstmLayer.cpp's lstmLayerTimeLoop) is expressed as a per-step blend rather
     * than a shorter loop over just the valid steps, in both the static and dynamic-T pipelines: a
     * masked step freezes (h,c) at their last valid value for the recurrence carry while contributing zero to the
     * full-sequence output and to every parameter gradient (the mask multiplies the gradient seed
     * entering {@link RecurrentCellMath#lstmLayerBackward} to exactly zero, which the cell backward
     * already turns into a zero parameter contribution with no extra gating). Standalone BWD anchors
     * its valid window at the END of the row (lstmLayer.cpp's standalone-BWD window: valid = last seqLen steps);
     * every other case - FWD, and both halves of a bidirectional pair - anchors at the START
     * (lstmLayer.cpp's start-anchored windows: valid = first seqLen steps), which is why {@code endAnchored}
     * is keyed purely off the standalone/non-bidirectional BWD condition, never off traversal order
     * alone. A row with seqLen==0 is not covered: native explicitly zeroes hLast/cLast for it
     * (lstmLayer.cpp's masked-step nullify legs) where this construction's freeze would
     * instead leave them equal to hI/cI.
     */
    @Override
    public List<SDVariable> doDiff(List<SDVariable> grads) {
        boolean hasBias = getBArgument(0);
        boolean hasSeqLen = getBArgument(1);
        boolean hasInitH = getBArgument(2);
        boolean hasInitC = getBArgument(3);
        boolean peephole = getBArgument(4);
        boolean retFullSequence = getBArgument(5);
        boolean retLastH = getBArgument(6);
        boolean retLastC = getBArgument(7);

        int directionOrdinal = configuration.getDirectionMode().ordinal();
        boolean bidirectional = directionOrdinal >= 2;

        SDVariable[] a = args();
        int idx = 0;
        SDVariable x = a[idx++];
        SDVariable Wx = a[idx++];
        SDVariable Wr = a[idx++];
        SDVariable b = hasBias ? a[idx++] : null;
        SDVariable seqLen = hasSeqLen ? a[idx++] : null;
        SDVariable yLast = hasInitH ? a[idx++] : null;
        SDVariable cLast = hasInitC ? a[idx++] : null;
        SDVariable Wp = peephole ? a[idx++] : null;
        SDVariable dLdh = retFullSequence ? a[idx++] : null;
        SDVariable dLdhL = retLastH ? a[idx++] : null;
        SDVariable dLdcL = retLastC ? a[idx++] : null;

        int gateActId = configuration.getGateAct().ordinal();
        int cellActId = configuration.getCellAct().ordinal();
        int outActId = configuration.getOutAct().ordinal();
        double cellClip = configuration.getCellClip();
        int dataFormatOrdinal = configuration.getLstmdataformat().ordinal();
        DataType dType = x.dataType();

        // LSTMDataFormat's declared order is TNS, NTS, NST (note: NOT the same order as the sibling
        // RnnDataFormat enum used by LSTMBlock/LSTMConfiguration, which is TNS, NST, NTS) - ordinal 1
        // is NTS=[bS,T,nIn] (needs [1,0,2] to reach [T,bS,nIn]), ordinal 2 is NST=[bS,nIn,T] (needs [2,0,1]).
        long[] toTns = dataFormatOrdinal == 0 ? null : (dataFormatOrdinal == 1 ? new long[]{1, 0, 2} : new long[]{2, 0, 1});
        SDVariable xTns = toTns == null ? x : x.permute(toTns);
        SDVariable dLdhTns = dLdh == null ? null : (toTns == null ? dLdh : dLdh.permute(toTns));

        // xTnsShape is used only to pick the static-T fast path vs the dynamic-T path below - a
        // branch selector, safe even when x is ARRAY-typed (xTnsShape == null picks dynamic).
        long[] xTnsShape = xTns.getShape();
        boolean dynamicT = xTnsShape == null || xTnsShape[0] < 0;
        int T = dynamicT ? -1 : (int) xTnsShape[0];
        SDVariable seqLenFloat = seqLen == null ? null : seqLen.castTo(dType);

        // zeroInitFull is [bS,4*nOut] (the gate-projection width); its first of 4 equal splits is
        // [bS,nOut] - an equal split needs no size value, so Wr may be ARRAY-typed.
        SDVariable zeroInitFull = xTns.get(SDIndex.point(0), SDIndex.all(), SDIndex.all()).mmul(
                bidirectional ? Wx.get(SDIndex.point(0), SDIndex.all(), SDIndex.all()) : Wx).mul(0.0);
        SDVariable zeroInit = sameDiff.split(zeroInitFull, 4, 1)[0];

        int gi = 0;
        SDVariable UxRaw = grads.get(gi++);
        SDVariable Ux = toTns == null ? UxRaw : UxRaw.permute(toTns);
        SDVariable UWx = grads.get(gi++);
        SDVariable UWr = grads.get(gi++);
        SDVariable Ub = hasBias ? grads.get(gi++) : null;
        SDVariable USeqLen = hasSeqLen ? grads.get(gi++) : null;
        SDVariable UHLastExt = hasInitH ? grads.get(gi++) : null;
        SDVariable UCLastExt = hasInitC ? grads.get(gi++) : null;
        SDVariable UWp = peephole ? grads.get(gi++) : null;

        List<SDVariable> result = new ArrayList<>();
        SDVariable dX, dWx, dWr, dB, dWp, dHI, dCI, dLdhStack, dLdhLGrad, dLdcLGrad;

        if (!bidirectional) {
            boolean bwdTraversal = directionOrdinal == 1;
            DirInputs in = new DirInputs();
            in.Wx = Wx;
            in.Wr = Wr;
            in.b = b;
            in.Wp = Wp;
            in.hI = hasInitH ? yLast : zeroInit;
            in.cI = hasInitC ? cLast : zeroInit;
            in.dLdhDirTns = dLdhTns;
            in.dLdhL = dLdhL;
            in.dLdcL = dLdcL;
            in.UWx = UWx;
            in.UWr = UWr;
            in.Ub = Ub;
            in.UWp = UWp;
            in.UHLastExt = UHLastExt;
            in.UCLastExt = UCLastExt;
            in.bwdTraversal = bwdTraversal;
            in.endAnchoredMask = bwdTraversal;

            DirResult r = dynamicT
                    ? runSingleDirectionDynamic(in, xTns, Ux, hasBias, peephole, hasInitH, hasInitC,
                            retFullSequence, retLastH, retLastC, gateActId, cellActId, outActId, cellClip,
                            seqLenFloat, zeroInit, dType)
                    : runSingleDirection(in, xTns, Ux, T, hasBias, peephole, hasInitH, hasInitC,
                            retFullSequence, retLastH, retLastC, gateActId, cellActId, outActId, cellClip,
                            seqLenFloat, zeroInit, dType);

            SDVariable dXTns = r.dX;
            dX = toTns == null ? dXTns : dXTns.permute(RecurrentCellMath.inversePermute(toTns));
            dWx = r.dWx;
            dWr = r.dWr;
            dB = r.dB;
            dWp = r.dWp;
            dHI = r.dHI;
            dCI = r.dCI;
            dLdhStack = retFullSequence
                    ? (toTns == null ? r.dLdhGrad
                            : r.dLdhGrad.permute(RecurrentCellMath.inversePermute(toTns)))
                    : null;
            dLdhLGrad = r.dLdhLGrad;
            dLdcLGrad = r.dLdcLGrad;
        } else {
            boolean concat = directionOrdinal == 3;

            SDVariable WxF = Wx.get(SDIndex.point(0), SDIndex.all(), SDIndex.all());
            SDVariable WxB = Wx.get(SDIndex.point(1), SDIndex.all(), SDIndex.all());
            SDVariable WrF = Wr.get(SDIndex.point(0), SDIndex.all(), SDIndex.all());
            SDVariable WrB = Wr.get(SDIndex.point(1), SDIndex.all(), SDIndex.all());
            SDVariable bF = hasBias ? b.get(SDIndex.point(0), SDIndex.all()) : null;
            SDVariable bB = hasBias ? b.get(SDIndex.point(1), SDIndex.all()) : null;
            SDVariable WpF = peephole ? Wp.get(SDIndex.point(0), SDIndex.all()) : null;
            SDVariable WpB = peephole ? Wp.get(SDIndex.point(1), SDIndex.all()) : null;
            SDVariable hIF = hasInitH ? yLast.get(SDIndex.point(0), SDIndex.all(), SDIndex.all()) : zeroInit;
            SDVariable hIB = hasInitH ? yLast.get(SDIndex.point(1), SDIndex.all(), SDIndex.all()) : zeroInit;
            SDVariable cIF = hasInitC ? cLast.get(SDIndex.point(0), SDIndex.all(), SDIndex.all()) : zeroInit;
            SDVariable cIB = hasInitC ? cLast.get(SDIndex.point(1), SDIndex.all(), SDIndex.all()) : zeroInit;
            SDVariable dLdhLF = retLastH ? dLdhL.get(SDIndex.point(0), SDIndex.all(), SDIndex.all()) : null;
            SDVariable dLdhLB = retLastH ? dLdhL.get(SDIndex.point(1), SDIndex.all(), SDIndex.all()) : null;
            SDVariable dLdcLF = retLastC ? dLdcL.get(SDIndex.point(0), SDIndex.all(), SDIndex.all()) : null;
            SDVariable dLdcLB = retLastC ? dLdcL.get(SDIndex.point(1), SDIndex.all(), SDIndex.all()) : null;

            SDVariable UWxF = UWx.get(SDIndex.point(0), SDIndex.all(), SDIndex.all());
            SDVariable UWxB = UWx.get(SDIndex.point(1), SDIndex.all(), SDIndex.all());
            SDVariable UWrF = UWr.get(SDIndex.point(0), SDIndex.all(), SDIndex.all());
            SDVariable UWrB = UWr.get(SDIndex.point(1), SDIndex.all(), SDIndex.all());
            SDVariable UbF = hasBias ? Ub.get(SDIndex.point(0), SDIndex.all()) : null;
            SDVariable UbB = hasBias ? Ub.get(SDIndex.point(1), SDIndex.all()) : null;
            SDVariable UWpF = peephole ? UWp.get(SDIndex.point(0), SDIndex.all()) : null;
            SDVariable UWpB = peephole ? UWp.get(SDIndex.point(1), SDIndex.all()) : null;
            SDVariable UHLastF = hasInitH ? UHLastExt.get(SDIndex.point(0), SDIndex.all(), SDIndex.all()) : null;
            SDVariable UHLastB = hasInitH ? UHLastExt.get(SDIndex.point(1), SDIndex.all(), SDIndex.all()) : null;
            SDVariable UCLastF = hasInitC ? UCLastExt.get(SDIndex.point(0), SDIndex.all(), SDIndex.all()) : null;
            SDVariable UCLastB = hasInitC ? UCLastExt.get(SDIndex.point(1), SDIndex.all(), SDIndex.all()) : null;

            SDVariable dLdhTnsF, dLdhTnsB;
            if (!retFullSequence) {
                dLdhTnsF = null;
                dLdhTnsB = null;
            } else if (concat) {
                // Equal 2-way split along the feature axis - no size value needed.
                SDVariable[] dLdhTnsSplit = sameDiff.split(dLdhTns, 2, 2);
                dLdhTnsF = dLdhTnsSplit[0];
                dLdhTnsB = dLdhTnsSplit[1];
            } else {
                dLdhTnsF = dLdhTns;
                dLdhTnsB = dLdhTns;
            }

            DirInputs inF = new DirInputs();
            inF.Wx = WxF; inF.Wr = WrF; inF.b = bF; inF.Wp = WpF; inF.hI = hIF; inF.cI = cIF;
            inF.dLdhDirTns = dLdhTnsF; inF.dLdhL = dLdhLF; inF.dLdcL = dLdcLF;
            inF.UWx = UWxF; inF.UWr = UWrF; inF.Ub = UbF; inF.UWp = UWpF;
            inF.UHLastExt = UHLastF; inF.UCLastExt = UCLastF;
            inF.bwdTraversal = false;
            inF.endAnchoredMask = false;

            DirInputs inB = new DirInputs();
            inB.Wx = WxB; inB.Wr = WrB; inB.b = bB; inB.Wp = WpB; inB.hI = hIB; inB.cI = cIB;
            inB.dLdhDirTns = dLdhTnsB; inB.dLdhL = dLdhLB; inB.dLdcL = dLdcLB;
            inB.UWx = UWxB; inB.UWr = UWrB; inB.Ub = UbB; inB.UWp = UWpB;
            inB.UHLastExt = UHLastB; inB.UCLastExt = UCLastB;
            inB.bwdTraversal = true;
            inB.endAnchoredMask = false;

            DirResult rF = dynamicT
                    ? runSingleDirectionDynamic(inF, xTns, Ux, hasBias, peephole, hasInitH, hasInitC,
                            retFullSequence, retLastH, retLastC, gateActId, cellActId, outActId, cellClip,
                            seqLenFloat, zeroInit, dType)
                    : runSingleDirection(inF, xTns, Ux, T, hasBias, peephole, hasInitH, hasInitC,
                            retFullSequence, retLastH, retLastC, gateActId, cellActId, outActId, cellClip,
                            seqLenFloat, zeroInit, dType);
            DirResult rB = dynamicT
                    ? runSingleDirectionDynamic(inB, xTns, Ux, hasBias, peephole, hasInitH, hasInitC,
                            retFullSequence, retLastH, retLastC, gateActId, cellActId, outActId, cellClip,
                            seqLenFloat, zeroInit, dType)
                    : runSingleDirection(inB, xTns, Ux, T, hasBias, peephole, hasInitH, hasInitC,
                            retFullSequence, retLastH, retLastC, gateActId, cellActId, outActId, cellClip,
                            seqLenFloat, zeroInit, dType);

            SDVariable dXTns = rF.dX.add(rB.dX);
            dX = toTns == null ? dXTns : dXTns.permute(RecurrentCellMath.inversePermute(toTns));

            dWx = sameDiff.stack(0, rF.dWx, rB.dWx);
            dWr = sameDiff.stack(0, rF.dWr, rB.dWr);
            dB = hasBias ? sameDiff.stack(0, rF.dB, rB.dB) : null;
            dWp = peephole ? sameDiff.stack(0, rF.dWp, rB.dWp) : null;
            dHI = hasInitH ? sameDiff.stack(0, rF.dHI, rB.dHI) : null;
            dCI = hasInitC ? sameDiff.stack(0, rF.dCI, rB.dCI) : null;

            if (retFullSequence) {
                // rF.dLdhGrad/rB.dLdhGrad are [T,bS,nOut]; concat on the feature axis (2), not 1.
                SDVariable combined = concat ? sameDiff.concat(2, rF.dLdhGrad, rB.dLdhGrad)
                        : rF.dLdhGrad.add(rB.dLdhGrad);
                dLdhStack = toTns == null ? combined : combined.permute(RecurrentCellMath.inversePermute(toTns));
            } else {
                dLdhStack = null;
            }
            dLdhLGrad = retLastH ? sameDiff.stack(0, rF.dLdhLGrad, rB.dLdhLGrad) : null;
            dLdcLGrad = retLastC ? sameDiff.stack(0, rF.dLdcLGrad, rB.dLdcLGrad) : null;
        }

        result.add(dX);
        result.add(dWx);
        result.add(dWr);
        if (hasBias) result.add(dB);
        if (hasSeqLen) result.add(sameDiff.zerosLike(seqLen));
        if (hasInitH) result.add(dHI);
        if (hasInitC) result.add(dCI);
        if (peephole) result.add(dWp);
        if (retFullSequence) result.add(dLdhStack);
        if (retLastH) result.add(dLdhLGrad);
        if (retLastC) result.add(dLdcLGrad);
        return result;
    }

    /**
     * Single-direction sweep 1-4 pipeline shared by FWD, standalone BWD, and each half of a
     * bidirectional pair - see the architecture note on {@link #doDiff}.
     */
    private DirResult runSingleDirection(DirInputs in, SDVariable xTns, SDVariable Ux, int T,
            boolean hasBias, boolean peephole, boolean hasInitH, boolean hasInitC, boolean retFullSequence,
            boolean retLastH, boolean retLastC, int gateActId, int cellActId, int outActId, double cellClip,
            SDVariable seqLenFloat, SDVariable zeroInit, DataType dType) {
        boolean bwd = in.bwdTraversal;
        boolean endAnchored = in.endAnchoredMask;

        // ---- Sweep 1: forward recurrence, t=0..T-1 (array index T-1-t for BWD traversal) ----
        RecurrentCellMath.LstmLayerUnrolledForward unrolled = RecurrentCellMath.lstmLayerUnrolledForward(sameDiff,
                xTns, in.hI, in.cI, in.Wx, in.Wr, in.b, in.Wp, seqLenFloat, bwd, endAnchored, gateActId, cellActId,
                outActId, cellClip, T, dType);
        RecurrentCellMath.LstmLayerForward[] fwdStepsByArrIdx = unrolled.steps;
        RecurrentCellMath.LstmLayerForward[] fwdSteps = new RecurrentCellMath.LstmLayerForward[T];
        for (int t = 0; t < T; t++) {
            int arrIdx = bwd ? T - 1 - t : t;
            fwdSteps[t] = fwdStepsByArrIdx[arrIdx];
        }

        // ---- Sweep 2: backward through time - this op's own first-order value, t=T-1..0 ----
        RecurrentCellMath.LstmLayerBackward[] bwSteps = new RecurrentCellMath.LstmLayerBackward[T];
        SDVariable carriedH = null, carriedC = null;
        for (int t = T - 1; t >= 0; t--) {
            int arrIdx = bwd ? T - 1 - t : t;
            SDVariable dHt = in.dLdhDirTns != null
                    ? in.dLdhDirTns.get(SDIndex.point(arrIdx), SDIndex.all(), SDIndex.all())
                    : zeroInit;
            if (t == T - 1 && in.dLdhL != null) dHt = dHt.add(in.dLdhL);
            SDVariable carriedHIn = carriedH, carriedCIn = carriedC;
            SDVariable dHtTotal = carriedHIn == null ? dHt : dHt.add(carriedHIn);
            SDVariable dCSeedt;
            if (t == T - 1 && in.dLdcL != null) {
                dCSeedt = carriedCIn == null ? in.dLdcL : carriedCIn.add(in.dLdcL);
            } else {
                dCSeedt = carriedCIn == null ? zeroInit : carriedCIn;
            }
            SDVariable mask = RecurrentCellMath.seqLenMask(sameDiff, seqLenFloat, arrIdx, T, endAnchored, dType);
            SDVariable dHtTotalMasked = mask == null ? dHtTotal : mask.mul(dHtTotal);
            SDVariable dCSeedtMasked = mask == null ? dCSeedt : mask.mul(dCSeedt);
            RecurrentCellMath.LstmLayerBackward bw = RecurrentCellMath.lstmLayerBackward(sameDiff, fwdSteps[t],
                    hasBias, peephole, dHtTotalMasked, dCSeedtMasked);
            bwSteps[t] = bw;
            if (mask == null) {
                carriedH = bw.dHLast;
                carriedC = bw.dCLast;
            } else {
                SDVariable oneMinus = mask.rsub(1.0);
                carriedH = bw.dHLast.add(oneMinus.mul(carriedHIn == null ? zeroInit : carriedHIn));
                carriedC = bw.dCLast.add(oneMinus.mul(carriedCIn == null ? zeroInit : carriedCIn));
            }
        }

        // Equal 3-way split (peephole thirds) needs no size value.
        SDVariable[] UWpSplit = peephole ? sameDiff.split(in.UWp, 3, 0) : null;
        SDVariable UWpi = peephole ? UWpSplit[0] : null;
        SDVariable UWpf = peephole ? UWpSplit[1] : null;
        SDVariable UWpo = peephole ? UWpSplit[2] : null;

        // ---- Sweep 3: differentiate sweep 2's per-step formula, t=0..T-1, threading VhLast/VcLast ----
        RecurrentCellMath.LstmLayerBackwardGrad[] g3Steps = new RecurrentCellMath.LstmLayerBackwardGrad[T];
        SDVariable[] dLdDLdhTotal = new SDVariable[T];
        SDVariable dLdhLAtLastT = null;
        SDVariable dLdcLAtLastT = null;
        SDVariable uHLastOutT = hasInitH ? in.UHLastExt : sameDiff.zerosLike(zeroInit);
        SDVariable uCLastOutT = hasInitC ? in.UCLastExt : sameDiff.zerosLike(zeroInit);
        for (int t = 0; t < T; t++) {
            int arrIdx = bwd ? T - 1 - t : t;
            SDVariable uxT = Ux.get(SDIndex.point(arrIdx), SDIndex.all(), SDIndex.all());
            RecurrentCellMath.LstmLayerBackwardGrad g3 = RecurrentCellMath.lstmLayerBackwardGrad(sameDiff,
                    fwdSteps[t], bwSteps[t], hasBias, peephole, uxT, in.UWx, in.UWr, in.Ub, uHLastOutT, uCLastOutT,
                    UWpi, UWpf, UWpo);
            g3Steps[t] = g3;
            SDVariable mask = RecurrentCellMath.seqLenMask(sameDiff, seqLenFloat, arrIdx, T, endAnchored, dType);
            SDVariable dHMasked = mask == null ? g3.VdH : mask.mul(g3.VdH);
            SDVariable dCMasked = mask == null ? g3.VdCSeed : mask.mul(g3.VdCSeed);
            SDVariable dHtotalSeed, dCSeedtSeed;
            if (mask == null) {
                dHtotalSeed = dHMasked;
                dCSeedtSeed = dCMasked;
            } else {
                SDVariable oneMinus = mask.rsub(1.0);
                dHtotalSeed = dHMasked.add(oneMinus.mul(uHLastOutT));
                dCSeedtSeed = dCMasked.add(oneMinus.mul(uCLastOutT));
            }
            dLdDLdhTotal[arrIdx] = dHMasked;
            if (t == T - 1) {
                dLdhLAtLastT = dHMasked;
                dLdcLAtLastT = dCMasked;
            }
            uHLastOutT = dHtotalSeed;
            uCLastOutT = dCSeedtSeed;
        }

        // ---- Sweep 4: propagate VhLast/VcLast back through sweep 1's own backward, t=T-1..0 ----
        SDVariable[] dXTotal = new SDVariable[T];
        SDVariable dWxTotal = null, dWrTotal = null, dBTotal = null, dWpTotal = null;
        SDVariable carry4H = null, carry4C = null;
        for (int t = T - 1; t >= 0; t--) {
            RecurrentCellMath.LstmLayerForward fwdT = fwdSteps[t];
            int arrIdx = bwd ? T - 1 - t : t;
            SDVariable mask = RecurrentCellMath.seqLenMask(sameDiff, seqLenFloat, arrIdx, T, endAnchored, dType);
            SDVariable carry4HIn = carry4H == null ? sameDiff.zerosLike(fwdT.h) : carry4H;
            SDVariable carry4CIn = carry4C == null ? sameDiff.zerosLike(fwdT.c) : carry4C;
            SDVariable dHForSweep4 = mask == null ? carry4HIn : mask.mul(carry4HIn);
            SDVariable dCForSweep4 = mask == null ? carry4CIn : mask.mul(carry4CIn);
            RecurrentCellMath.LstmLayerBackward g4 = RecurrentCellMath.lstmLayerBackward(sameDiff, fwdT, hasBias,
                    peephole, dHForSweep4, dCForSweep4);

            RecurrentCellMath.LstmLayerBackwardGrad g3T = g3Steps[t];
            dXTotal[arrIdx] = g3T.Vx.add(g4.dX);
            dWxTotal = dWxTotal == null ? g3T.VWx.add(g4.dWx) : dWxTotal.add(g3T.VWx).add(g4.dWx);
            dWrTotal = dWrTotal == null ? g3T.VWr.add(g4.dWr) : dWrTotal.add(g3T.VWr).add(g4.dWr);
            if (hasBias) {
                dBTotal = dBTotal == null ? g3T.Vb.add(g4.dB) : dBTotal.add(g3T.Vb).add(g4.dB);
            }
            if (peephole) {
                dWpTotal = dWpTotal == null ? g3T.VWp.add(g4.dWp) : dWpTotal.add(g3T.VWp).add(g4.dWp);
            }

            SDVariable bypassH = mask == null ? sameDiff.zerosLike(fwdT.h) : mask.rsub(1.0).mul(carry4HIn);
            SDVariable bypassC = mask == null ? sameDiff.zerosLike(fwdT.c) : mask.rsub(1.0).mul(carry4CIn);
            carry4H = g3T.VhLast.add(g4.dHLast).add(bypassH);
            carry4C = g3T.VcLast.add(g4.dCLast).add(bypassC);
        }

        DirResult r = new DirResult();
        r.dX = sameDiff.stack(0, dXTotal);
        r.dWx = dWxTotal;
        r.dWr = dWrTotal;
        r.dB = dBTotal;
        r.dWp = dWpTotal;
        r.dHI = carry4H;
        r.dCI = carry4C;
        r.dLdhGrad = sameDiff.stack(0, dLdDLdhTotal);
        r.dLdhLGrad = dLdhLAtLastT;
        r.dLdcLGrad = dLdcLAtLastT;
        return r;
    }

    /**
     * Dynamic-T counterpart of {@link #runSingleDirection} - same sweep 1-4 pipeline and the same
     * bwd/endAnchored traversal convention, but T cannot drive a Java for-loop here (x is an ARRAY,
     * or a placeholder with an unknown time dim), so every sweep below is a {@link SameDiff#whileLoop}
     * over the graph value {@code sizeAt(xTns,0)} instead of {@code for(int t=0;t<T;t++)}. Unlike the
     * static path, the full per-step {@link RecurrentCellMath.LstmLayerForward}/{@link
     * RecurrentCellMath.LstmLayerBackward}/{@link RecurrentCellMath.LstmLayerBackwardGrad} bundles
     * cannot be held in a Java array indexed by timestep, so only the values a later sweep cannot
     * cheaply recompute - the sequential recurrence carries hPrev/cPrev (sweep 1), the masked dH/dCSeed
     * seed (sweep 2), and the forward-threaded uHLastOutT/uCLastOutT carry (sweep 3), plus sweep 3's
     * own dHtotalSeed/dCSeedtSeed output (needed verbatim for dLdhGrad/dLdhLGrad/dLdcLGrad) and sweep
     * 4's own dX output - are written into a {@link TensorArray} once per loop iteration and
     * materialized with {@link TensorArray#stack} right after that sweep's own loop (the same
     * write-then-stack pattern {@code DspTensorArrayWhileLoopTest#testWriteInWhileLoopThenStack}
     * exercises). Everything else (the fwd/bw/g3 bundles themselves) is cheap and pure given those
     * cached carries plus the loop-invariant weights, so each later sweep simply recomputes them
     * inline at the position it is already visiting - exactly {@link RecurrentCellMath#gruBpDynamicSecondOrder}'s
     * strategy, scaled up to LSTM-layer's larger per-step bundles. {@code t} is always the loop's own
     * natural per-sweep iteration count (0..T-1 for sweeps 1/3, T-1..0 for sweeps 2/4) and is what
     * every cache is keyed by; {@code arrIdx = bwd ? T-1-t : t} is only used where the static code
     * itself uses it - reading/writing the real x/dLdh/Ux/dX position - never for cache keys, exactly
     * mirroring {@link #runSingleDirection}'s own t-vs-arrIdx split.
     */
    private DirResult runSingleDirectionDynamic(DirInputs in, SDVariable xTns, SDVariable Ux,
            boolean hasBias, boolean peephole, boolean hasInitH, boolean hasInitC, boolean retFullSequence,
            boolean retLastH, boolean retLastC, int gateActId, int cellActId, int outActId, double cellClip,
            SDVariable seqLenFloat, SDVariable zeroInit, DataType dType) {
        boolean bwd = in.bwdTraversal;
        boolean endAnchored = in.endAnchoredMask;

        SDVariable T = sameDiff.sizeAt(xTns, 0);
        SDVariable zeroIdx = sameDiff.constant(0);
        SDVariable negOne = sameDiff.constant(-1);
        SDVariable lastIdx = T.sub(1);
        SDVariable zeroWx = in.Wx.mul(0.0);
        SDVariable zeroWr = in.Wr.mul(0.0);
        SDVariable zeroB = hasBias ? in.b.mul(0.0) : null;
        SDVariable zeroWp = peephole ? in.Wp.mul(0.0) : null;

        // ---- Sweep 1: forward recurrence, materializing only hPrev/cPrev (the carry-in at each t) ----
        TensorArray taHPrevIn = sameDiff.tensorArray(dType);
        TensorArray taCPrevIn = sameDiff.tensorArray(dType);
        SDVariable[] s1Out = sameDiff.whileLoop(
                new SDVariable[]{zeroIdx, in.hI, in.cI, taHPrevIn.getVar(), taCPrevIn.getVar()},
                (s, vars) -> vars[0].lt(T),
                (s, vars) -> {
                    SDVariable t = vars[0], hPrev = vars[1], cPrev = vars[2];
                    SDVariable arrIdx = bwd ? T.sub(t).sub(1) : t;
                    SDVariable xt = xTns.get(SDIndex.point(arrIdx), SDIndex.all(), SDIndex.all());
                    RecurrentCellMath.LstmLayerForward fwd = RecurrentCellMath.lstmLayerForward(s, xt, hPrev, cPrev,
                            in.Wx, in.Wr, in.b, in.Wp, gateActId, cellActId, outActId, cellClip);
                    SDVariable mask = RecurrentCellMath.seqLenMaskDyn(s, seqLenFloat, arrIdx, T, endAnchored, dType);
                    SDVariable hNext, cNext;
                    if (mask == null) {
                        hNext = fwd.h;
                        cNext = fwd.c;
                    } else {
                        SDVariable oneMinus = mask.rsub(1.0);
                        hNext = mask.mul(fwd.h).add(oneMinus.mul(hPrev));
                        cNext = mask.mul(fwd.c).add(oneMinus.mul(cPrev));
                    }
                    return new SDVariable[]{t.add(1), hNext, cNext,
                            new TensorArrayWrite(s, new SDVariable[]{taHPrevIn.getVar(), t, hPrev, vars[3]}).outputVariable(),
                            new TensorArrayWrite(s, new SDVariable[]{taCPrevIn.getVar(), t, cPrev, vars[4]}).outputVariable()};
                });
        SDVariable hPrevAll = taHPrevIn.stack(s1Out[3]);
        SDVariable cPrevAll = taCPrevIn.stack(s1Out[4]);

        // ---- Sweep 2: backward through time, materializing only the masked dH/dCSeed seed ----
        TensorArray taDHSeed = sameDiff.tensorArray(dType);
        TensorArray taDCSeed = sameDiff.tensorArray(dType);
        SDVariable[] s2Out = sameDiff.whileLoop(
                new SDVariable[]{lastIdx, zeroInit, zeroInit, taDHSeed.getVar(), taDCSeed.getVar()},
                (s, vars) -> vars[0].gt(negOne),
                (s, vars) -> {
                    SDVariable t = vars[0], carriedHIn = vars[1], carriedCIn = vars[2];
                    SDVariable arrIdx = bwd ? T.sub(t).sub(1) : t;
                    SDVariable isLastF = t.eq(lastIdx).castTo(dType);

                    SDVariable dHt = in.dLdhDirTns != null
                            ? in.dLdhDirTns.get(SDIndex.point(arrIdx), SDIndex.all(), SDIndex.all())
                            : zeroInit;
                    if (in.dLdhL != null) dHt = dHt.add(isLastF.mul(in.dLdhL));
                    SDVariable dHtTotal = dHt.add(carriedHIn);
                    SDVariable dCSeedt = carriedCIn;
                    if (in.dLdcL != null) dCSeedt = dCSeedt.add(isLastF.mul(in.dLdcL));

                    SDVariable mask = RecurrentCellMath.seqLenMaskDyn(s, seqLenFloat, arrIdx, T, endAnchored, dType);
                    SDVariable dHtTotalMasked = mask == null ? dHtTotal : mask.mul(dHtTotal);
                    SDVariable dCSeedtMasked = mask == null ? dCSeedt : mask.mul(dCSeedt);

                    SDVariable xt = xTns.get(SDIndex.point(arrIdx), SDIndex.all(), SDIndex.all());
                    SDVariable hPrevAtT = hPrevAll.get(SDIndex.point(t), SDIndex.all(), SDIndex.all());
                    SDVariable cPrevAtT = cPrevAll.get(SDIndex.point(t), SDIndex.all(), SDIndex.all());
                    RecurrentCellMath.LstmLayerForward fwd = RecurrentCellMath.lstmLayerForward(s, xt, hPrevAtT,
                            cPrevAtT, in.Wx, in.Wr, in.b, in.Wp, gateActId, cellActId, outActId, cellClip);
                    RecurrentCellMath.LstmLayerBackward bw = RecurrentCellMath.lstmLayerBackward(s, fwd, hasBias,
                            peephole, dHtTotalMasked, dCSeedtMasked);

                    SDVariable newCarriedH, newCarriedC;
                    if (mask == null) {
                        newCarriedH = bw.dHLast;
                        newCarriedC = bw.dCLast;
                    } else {
                        SDVariable oneMinus = mask.rsub(1.0);
                        newCarriedH = bw.dHLast.add(oneMinus.mul(carriedHIn));
                        newCarriedC = bw.dCLast.add(oneMinus.mul(carriedCIn));
                    }
                    return new SDVariable[]{t.sub(1), newCarriedH, newCarriedC,
                            new TensorArrayWrite(s, new SDVariable[]{taDHSeed.getVar(), t, dHtTotalMasked, vars[3]}).outputVariable(),
                            new TensorArrayWrite(s, new SDVariable[]{taDCSeed.getVar(), t, dCSeedtMasked, vars[4]}).outputVariable()};
                });
        SDVariable dHSeedAll = taDHSeed.stack(s2Out[3]);
        SDVariable dCSeedAll = taDCSeed.stack(s2Out[4]);

        // ---- Sweep 3: differentiate sweep 2's formula forward, t=0..T-1, threading uHLastOutT/uCLastOutT ----
        // Equal 3-way split (peephole thirds) needs no size value.
        SDVariable[] UWpSplit = peephole ? sameDiff.split(in.UWp, 3, 0) : null;
        SDVariable UWpi = peephole ? UWpSplit[0] : null;
        SDVariable UWpf = peephole ? UWpSplit[1] : null;
        SDVariable UWpo = peephole ? UWpSplit[2] : null;
        SDVariable uHLastInit = hasInitH ? in.UHLastExt : sameDiff.zerosLike(zeroInit);
        SDVariable uCLastInit = hasInitC ? in.UCLastExt : sameDiff.zerosLike(zeroInit);

        TensorArray taUHLastIn = sameDiff.tensorArray(dType);
        TensorArray taUCLastIn = sameDiff.tensorArray(dType);
        TensorArray taDLdDLdh = sameDiff.tensorArray(dType);
        TensorArray taDLdDLdc = sameDiff.tensorArray(dType);
        SDVariable[] s3Out = sameDiff.whileLoop(
                new SDVariable[]{zeroIdx, uHLastInit, uCLastInit,
                        taUHLastIn.getVar(), taUCLastIn.getVar(), taDLdDLdh.getVar(), taDLdDLdc.getVar()},
                (s, vars) -> vars[0].lt(T),
                (s, vars) -> {
                    SDVariable t = vars[0], uHLastOutT = vars[1], uCLastOutT = vars[2];
                    SDVariable arrIdx = bwd ? T.sub(t).sub(1) : t;

                    SDVariable xt = xTns.get(SDIndex.point(arrIdx), SDIndex.all(), SDIndex.all());
                    SDVariable hPrevAtT = hPrevAll.get(SDIndex.point(t), SDIndex.all(), SDIndex.all());
                    SDVariable cPrevAtT = cPrevAll.get(SDIndex.point(t), SDIndex.all(), SDIndex.all());
                    RecurrentCellMath.LstmLayerForward fwd = RecurrentCellMath.lstmLayerForward(s, xt, hPrevAtT,
                            cPrevAtT, in.Wx, in.Wr, in.b, in.Wp, gateActId, cellActId, outActId, cellClip);
                    SDVariable dHSeedAtT = dHSeedAll.get(SDIndex.point(t), SDIndex.all(), SDIndex.all());
                    SDVariable dCSeedAtT = dCSeedAll.get(SDIndex.point(t), SDIndex.all(), SDIndex.all());
                    RecurrentCellMath.LstmLayerBackward bw = RecurrentCellMath.lstmLayerBackward(s, fwd, hasBias,
                            peephole, dHSeedAtT, dCSeedAtT);

                    SDVariable uxT = Ux.get(SDIndex.point(arrIdx), SDIndex.all(), SDIndex.all());
                    RecurrentCellMath.LstmLayerBackwardGrad g3 = RecurrentCellMath.lstmLayerBackwardGrad(s, fwd, bw,
                            hasBias, peephole, uxT, in.UWx, in.UWr, in.Ub, uHLastOutT, uCLastOutT, UWpi, UWpf, UWpo);

                    SDVariable mask = RecurrentCellMath.seqLenMaskDyn(s, seqLenFloat, arrIdx, T, endAnchored, dType);
                    SDVariable dHMasked = mask == null ? g3.VdH : mask.mul(g3.VdH);
                    SDVariable dCMasked = mask == null ? g3.VdCSeed : mask.mul(g3.VdCSeed);
                    SDVariable dHtotalSeed, dCSeedtSeed;
                    if (mask == null) {
                        dHtotalSeed = dHMasked;
                        dCSeedtSeed = dCMasked;
                    } else {
                        SDVariable oneMinus = mask.rsub(1.0);
                        dHtotalSeed = dHMasked.add(oneMinus.mul(uHLastOutT));
                        dCSeedtSeed = dCMasked.add(oneMinus.mul(uCLastOutT));
                    }

                    return new SDVariable[]{t.add(1), dHtotalSeed, dCSeedtSeed,
                            new TensorArrayWrite(s, new SDVariable[]{taUHLastIn.getVar(), t, uHLastOutT, vars[3]}).outputVariable(),
                            new TensorArrayWrite(s, new SDVariable[]{taUCLastIn.getVar(), t, uCLastOutT, vars[4]}).outputVariable(),
                            new TensorArrayWrite(s, new SDVariable[]{taDLdDLdh.getVar(), arrIdx, dHMasked, vars[5]}).outputVariable(),
                            new TensorArrayWrite(s, new SDVariable[]{taDLdDLdc.getVar(), t, dCMasked, vars[6]}).outputVariable()};
                });
        SDVariable uHLastInAll = taUHLastIn.stack(s3Out[3]);
        SDVariable uCLastInAll = taUCLastIn.stack(s3Out[4]);
        SDVariable dLdDLdhAll = taDLdDLdh.stack(s3Out[5]);
        SDVariable dLdDLdcAll = taDLdDLdc.stack(s3Out[6]);
        SDVariable lastArrIdx = bwd ? zeroIdx : lastIdx;
        SDVariable dLdhLGradFinal = dLdDLdhAll.get(SDIndex.point(lastArrIdx), SDIndex.all(), SDIndex.all());
        SDVariable dLdcLGradFinal = dLdDLdcAll.get(SDIndex.point(lastIdx), SDIndex.all(), SDIndex.all());

        // ---- Sweep 4: propagate Vx/VWx/VWr/Vb/VWp/VhLast/VcLast back through sweep 1's own backward ----
        List<SDVariable> s4InitList = new ArrayList<>();
        s4InitList.add(lastIdx);
        s4InitList.add(zeroInit);
        s4InitList.add(zeroInit);
        s4InitList.add(zeroWx);
        s4InitList.add(zeroWr);
        if (hasBias) s4InitList.add(zeroB);
        if (peephole) s4InitList.add(zeroWp);
        TensorArray taDX = sameDiff.tensorArray(dType);
        s4InitList.add(taDX.getVar());
        SDVariable[] s4Init = s4InitList.toArray(new SDVariable[0]);

        SDVariable[] s4Out = sameDiff.whileLoop(s4Init,
                (s, vars) -> vars[0].gt(negOne),
                (s, vars) -> {
                    int idx = 0;
                    SDVariable t = vars[idx++];
                    SDVariable carry4HIn = vars[idx++];
                    SDVariable carry4CIn = vars[idx++];
                    SDVariable dWxAcc = vars[idx++];
                    SDVariable dWrAcc = vars[idx++];
                    SDVariable dBAcc = hasBias ? vars[idx++] : null;
                    SDVariable dWpAcc = peephole ? vars[idx++] : null;
                    SDVariable taDXFlow = vars[idx];

                    SDVariable arrIdx = bwd ? T.sub(t).sub(1) : t;
                    SDVariable xt = xTns.get(SDIndex.point(arrIdx), SDIndex.all(), SDIndex.all());
                    SDVariable hPrevAtT = hPrevAll.get(SDIndex.point(t), SDIndex.all(), SDIndex.all());
                    SDVariable cPrevAtT = cPrevAll.get(SDIndex.point(t), SDIndex.all(), SDIndex.all());
                    RecurrentCellMath.LstmLayerForward fwdT = RecurrentCellMath.lstmLayerForward(s, xt, hPrevAtT,
                            cPrevAtT, in.Wx, in.Wr, in.b, in.Wp, gateActId, cellActId, outActId, cellClip);

                    SDVariable mask = RecurrentCellMath.seqLenMaskDyn(s, seqLenFloat, arrIdx, T, endAnchored, dType);
                    SDVariable dHForSweep4 = mask == null ? carry4HIn : mask.mul(carry4HIn);
                    SDVariable dCForSweep4 = mask == null ? carry4CIn : mask.mul(carry4CIn);
                    RecurrentCellMath.LstmLayerBackward g4 = RecurrentCellMath.lstmLayerBackward(s, fwdT, hasBias,
                            peephole, dHForSweep4, dCForSweep4);

                    SDVariable dHSeedAtT = dHSeedAll.get(SDIndex.point(t), SDIndex.all(), SDIndex.all());
                    SDVariable dCSeedAtT = dCSeedAll.get(SDIndex.point(t), SDIndex.all(), SDIndex.all());
                    RecurrentCellMath.LstmLayerBackward bwT = RecurrentCellMath.lstmLayerBackward(s, fwdT, hasBias,
                            peephole, dHSeedAtT, dCSeedAtT);
                    SDVariable uHLastInAtT = uHLastInAll.get(SDIndex.point(t), SDIndex.all(), SDIndex.all());
                    SDVariable uCLastInAtT = uCLastInAll.get(SDIndex.point(t), SDIndex.all(), SDIndex.all());
                    SDVariable uxT = Ux.get(SDIndex.point(arrIdx), SDIndex.all(), SDIndex.all());
                    RecurrentCellMath.LstmLayerBackwardGrad g3T = RecurrentCellMath.lstmLayerBackwardGrad(s, fwdT,
                            bwT, hasBias, peephole, uxT, in.UWx, in.UWr, in.Ub, uHLastInAtT, uCLastInAtT, UWpi, UWpf,
                            UWpo);

                    SDVariable dXt = g3T.Vx.add(g4.dX);
                    SDVariable newDWxAcc = dWxAcc.add(g3T.VWx).add(g4.dWx);
                    SDVariable newDWrAcc = dWrAcc.add(g3T.VWr).add(g4.dWr);
                    SDVariable newDBAcc = hasBias ? dBAcc.add(g3T.Vb).add(g4.dB) : null;
                    SDVariable newDWpAcc = peephole ? dWpAcc.add(g3T.VWp).add(g4.dWp) : null;

                    SDVariable bypassH = mask == null ? s.zerosLike(fwdT.h) : mask.rsub(1.0).mul(carry4HIn);
                    SDVariable bypassC = mask == null ? s.zerosLike(fwdT.c) : mask.rsub(1.0).mul(carry4CIn);
                    SDVariable newCarry4H = g3T.VhLast.add(g4.dHLast).add(bypassH);
                    SDVariable newCarry4C = g3T.VcLast.add(g4.dCLast).add(bypassC);

                    List<SDVariable> next = new ArrayList<>();
                    next.add(t.sub(1));
                    next.add(newCarry4H);
                    next.add(newCarry4C);
                    next.add(newDWxAcc);
                    next.add(newDWrAcc);
                    if (hasBias) next.add(newDBAcc);
                    if (peephole) next.add(newDWpAcc);
                    next.add(new TensorArrayWrite(s, new SDVariable[]{taDX.getVar(), arrIdx, dXt, taDXFlow}).outputVariable());
                    return next.toArray(new SDVariable[0]);
                });

        int oidx = 1;
        SDVariable carry4HFinal = s4Out[oidx++];
        SDVariable carry4CFinal = s4Out[oidx++];
        SDVariable dWxTotal = s4Out[oidx++];
        SDVariable dWrTotal = s4Out[oidx++];
        SDVariable dBTotal = hasBias ? s4Out[oidx++] : null;
        SDVariable dWpTotal = peephole ? s4Out[oidx++] : null;
        SDVariable dXAll = taDX.stack(s4Out[oidx]);

        DirResult r = new DirResult();
        r.dX = dXAll;
        r.dWx = dWxTotal;
        r.dWr = dWrTotal;
        r.dB = dBTotal;
        r.dWp = dWpTotal;
        r.dHI = carry4HFinal;
        r.dCI = carry4CFinal;
        r.dLdhGrad = dLdDLdhAll;
        r.dLdhLGrad = dLdhLGradFinal;
        r.dLdcLGrad = dLdcLGradFinal;
        return r;
    }

    @Override
    public String opName() {
        return "lstmLayer_bp";
    }

    @Override
    public Map<String, Object> propertiesForFunction() {
        return configuration.toProperties(true, true);
    }


    public long[] iArgs() {
        return new long[]{
                configuration.getLstmdataformat().ordinal(),// INT_ARG(0)
                configuration.getDirectionMode().ordinal(), // INT_ARG(1)
                configuration.getGateAct().ordinal(),  // INT_ARG(2)
                configuration.getCellAct().ordinal(), // INT_ARG(3)
                configuration.getOutAct().ordinal()   // INT_ARG(4)

        };
    }

    public double[] tArgs() {
        return new double[]{this.configuration.getCellClip()}; // T_ARG(0)
    }


    protected <T> boolean[] bArgs(LSTMLayerWeights weights, T maxTSLength, T yLast, T cLast) {
        return new boolean[]{
                weights.hasBias(),         // hasBiases: B_ARG(0)
                maxTSLength != null,         // hasSeqLen: B_ARG(1)
                yLast != null,               // hasInitH: B_ARG(2)
                cLast != null,              // hasInitC: B_ARG(3)
                weights.hasPH(),          // hasPH: B_ARG(4)
                configuration.isRetFullSequence(), //retFullSequence: B_ARG(5)
                configuration.isRetLastH(),  //  retLastH: B_ARG(6)
                configuration.isRetLastC()   // retLastC: B_ARG(7)
        };

    }

    @Override
    public boolean isConfigProperties() {
        return true;
    }

    @Override
    public String configFieldName() {
        return "configuration";
    }


    @Override
    public int getNumOutputs() {
        int ret = 3;
        if(weights.hasBias()) {
            ret++;
        }


        if(maxTSLength != null) {
            ret++;
        }

        if(yLast != null) {
            ret++;
        }

        if(cLast != null) {
            ret++;
        }

        if(weights.hasPH()) {
            ret++;
        }


        return ret;
    }


}


