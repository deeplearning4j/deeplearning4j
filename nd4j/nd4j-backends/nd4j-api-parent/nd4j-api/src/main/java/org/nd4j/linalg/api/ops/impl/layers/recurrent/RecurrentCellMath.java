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
 *  *  SPDX-License-Identifier: Apache-2.0
 *  *****************************************************************************
 */
package org.nd4j.linalg.api.ops.impl.layers.recurrent;

import org.nd4j.autodiff.samediff.SDIndex;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ops.impl.shape.tensorops.TensorArray;
import org.nd4j.linalg.api.ops.impl.shape.tensorops.TensorArrayWrite;

/**
 * Forward, first-order-backward and second-order-backward cell math for GRU, LSTM and SRU,
 * expressed entirely through plain SameDiff ops (mmul, concat, slice, sigmoid, tanh, elementwise
 * arithmetic). Every op used here already has a correct {@code doDiff}, so a graph built from
 * these methods is differentiable to any order by SameDiff's own chain rule - the "backward"
 * methods below are plain hand-derived closed forms (matching the cited native helper exactly),
 * not a native call, and the "backwardGrad" methods are those same closed forms differentiated
 * once more by the identical technique (product/mmul/concat-slice rules applied term by term).
 * <p>
 * Native references:
 * <ul>
 *     <li>GRU simple cell: libnd4j/include/ops/declarable/helpers/impl/gru.cpp, gruCell/gruCellBp
 *     (lines 46-139, 339-509) - used by {@link GRUCell}.</li>
 *     <li>GRU layer cell: libnd4j/include/ops/declarable/helpers/impl/gru.cpp, gruCell/gruCellBp
 *     (lines 168-288, 512-769) - used by {@link GRU}/{@link GRUBp}.</li>
 *     <li>LSTM block cell: libnd4j/include/ops/declarable/helpers/cpu/lstm.cpp, lstmBlockCell
 *     (lines 181-293) - used by {@link LSTMBlockCell}/{@link LSTMBlock} (no native backward).</li>
 *     <li>LSTM layer cell: libnd4j/include/ops/declarable/helpers/impl/lstmLayer.cpp,
 *     lstmLayerCell/lstmLayerCellBp (lines 284-486, 489-872) - used by {@link LSTMLayer}/
 *     {@link LSTMLayerBp}.</li>
 *     <li>SRU cell: libnd4j/include/ops/declarable/generic/nn/recurrent/sru.cpp, sru/sru_bp
 *     (lines 38-163, 166-481) - used by {@link SRU}/{@link SRUBp}.</li>
 * </ul>
 */
public class RecurrentCellMath {

    private RecurrentCellMath() {
    }

    // =========================================================================================
    // Shared small building blocks
    // =========================================================================================

    static SDVariable cols(SDVariable x, long lo, long hi) {
        return x.get(SDIndex.all(), SDIndex.interval(lo, hi));
    }

    static SDVariable rows(SDVariable x, long lo, long hi) {
        return x.get(SDIndex.interval(lo, hi), SDIndex.all());
    }

    /** Slices a rank-1 vector (e.g. a bias) by element range, as opposed to {@link #cols}/{@link #rows}. */
    static SDVariable seg(SDVariable x, long lo, long hi) {
        return x.get(SDIndex.interval(lo, hi));
    }

    /**
     * Dynamic counterpart to {@link #rows}/{@link #cols}: the split boundary (lo, hi) is itself a
     * graph value rather than a Java long, for the few splits whose two pieces are NOT equal size
     * (an x/hLast-concatenated weight's nIn-sized block vs its nOut-sized block, where nIn != nOut
     * in general) - an equal-size split should use {@code sd.split} instead, which needs no size
     * value at all. x may itself be ARRAY-typed (getShape() == null); {@code sizeAt} is a graph op
     * that reads the runtime shape, so it works regardless of what static inference could resolve.
     */
    static SDVariable rowsDyn(SameDiff sd, SDVariable x, SDVariable lo, SDVariable hi) {
        DataType idt = lo.dataType();
        SDVariable begin = sd.stack(0, lo, sd.constant(0).castTo(idt));
        SDVariable size = sd.stack(0, hi.sub(lo), sd.sizeAt(x, 1).castTo(idt));
        return sd.slice(x, begin, size);
    }

    static SDVariable colsDyn(SameDiff sd, SDVariable x, SDVariable lo, SDVariable hi) {
        DataType idt = lo.dataType();
        SDVariable begin = sd.stack(0, sd.constant(0).castTo(idt), lo);
        SDVariable size = sd.stack(0, sd.sizeAt(x, 0).castTo(idt), hi.sub(lo));
        return sd.slice(x, begin, size);
    }

    static SDVariable sumBatch(SDVariable x) {
        return x.sum(0);
    }

    /** Batch-sum that keeps the reduced axis as size 1, for biases shaped [1, D] rather than [D]. */
    static SDVariable sumBatchKeep(SDVariable x) {
        return x.sum(true, 0);
    }

    /** a^T @ b */
    static SDVariable mmulTN(SameDiff sd, SDVariable a, SDVariable b) {
        return sd.transpose(a).mmul(b);
    }

    /** a @ b^T */
    static SDVariable mmulNT(SameDiff sd, SDVariable a, SDVariable b) {
        return a.mmul(sd.transpose(b));
    }

    static SDVariable addMaybe(SDVariable a, SDVariable b) {
        return b == null ? a : a.add(b);
    }

    /** Inverse of a permutation, so {@code x.permute(p).permute(inversePermute(p))} is a no-op. */
    static long[] inversePermute(long[] perm) {
        long[] inv = new long[perm.length];
        for (int i = 0; i < perm.length; i++) inv[(int) perm[i]] = i;
        return inv;
    }

    /**
     * Matches the 11 ONNX-style LSTM_LAYER activation ids (opId 0..10, see lstmLayerActivation /
     * applyActivation, libnd4j/include/ops/declarable/helpers/impl/lstmLayer.cpp's activation dispatch) using the
     * only alpha/beta values reachable from {@link org.nd4j.linalg.api.ops.impl.layers.recurrent.config.LSTMLayerConfig}:
     * the native op itself defaults alpha/beta to 0.2/0.5 for HARD_SIGMOID (opId 7) and to 0/0 for
     * every other alpha/beta-parameterised activation, because the Java side never emits extra
     * tArgs for them (libnd4j/include/ops/declarable/generic/nn/recurrent/lstmLayer.cpp's tArg defaults).
     * With alpha=0: AFFINE and SCALED_TAHN are identically zero, and LEAKY_RELU/THRESHHOLD_RELU/ELU
     * all reduce to the plain relu(x,0) used for opId 1.
     */
    static SDVariable lstmActivation(SameDiff sd, int opId, SDVariable x) {
        switch (opId) {
            case 0: return sd.math().tanh(x);
            case 1: case 4: case 5: case 8: return sd.nn().relu(x, 0.0);
            case 2: return sd.nn().sigmoid(x);
            case 3: case 6: return sd.zerosLike(x);
            case 7: return sd.nn().hardSigmoid(x);
            case 9: return sd.nn().softsign(x);
            case 10: return sd.nn().softplus(x);
            default: throw new IllegalStateException("Unsupported LSTM_LAYER activation id " + opId);
        }
    }

    /**
     * Derivative of {@link #lstmActivation}, evaluated at the pre-activation value x (matching the
     * convention of native's activationDeriv(x, opId, alpha, beta, z): the derivative is a function
     * of the pre-activation input, not of the activation's own output).
     */
    static SDVariable lstmActivationDeriv(SameDiff sd, int opId, SDVariable x) {
        switch (opId) {
            case 0: {
                SDVariable t = sd.math().tanh(x);
                return t.mul(t).rsub(1.0);
            }
            case 1: case 4: case 5: case 8:
                return sd.gt(x, 0.0).castTo(x.dataType());
            case 2: {
                SDVariable s = sd.nn().sigmoid(x);
                return s.mul(s.rsub(1.0));
            }
            case 3: case 6:
                return sd.zerosLike(x);
            case 7: {
                SDVariable inRange = sd.gt(x, -2.5).castTo(x.dataType()).mul(sd.lt(x, 2.5).castTo(x.dataType()));
                return inRange.mul(0.2);
            }
            case 9: {
                SDVariable denom = sd.math().abs(x).add(1.0);
                return denom.mul(denom).rdiv(1.0);
            }
            case 10:
                return sd.nn().sigmoid(x);
            default: throw new IllegalStateException("Unsupported LSTM_LAYER activation id " + opId);
        }
    }

    /**
     * Second derivative of {@link #lstmActivation}, evaluated at the pre-activation value x - needed
     * by {@link #lstmLayerBackwardGrad} because its reverse pass differentiates through the
     * activation-derivative nodes computed by {@link #lstmActivationDeriv} a second time. Every
     * closed form here re-differentiates the SAME closed form {@link #lstmActivationDeriv} uses,
     * reusing already-available forward/first-derivative values rather than introducing a new
     * primitive.
     */
    static SDVariable lstmActivationSecondDeriv(SameDiff sd, int opId, SDVariable x) {
        switch (opId) {
            case 0: {
                SDVariable t = sd.math().tanh(x);
                SDVariable first = t.mul(t).rsub(1.0);
                return t.mul(first).mul(-2.0);
            }
            case 1: case 4: case 5: case 8:
                return sd.zerosLike(x);
            case 2: {
                SDVariable s = sd.nn().sigmoid(x);
                SDVariable first = s.mul(s.rsub(1.0));
                return first.mul(s.mul(-2.0).add(1.0));
            }
            case 3: case 6: case 7:
                return sd.zerosLike(x);
            case 9: {
                SDVariable onePlusAbs = sd.math().abs(x).add(1.0);
                SDVariable cube = onePlusAbs.mul(onePlusAbs).mul(onePlusAbs);
                return sd.math().sign(x).mul(-2.0).div(cube);
            }
            case 10: {
                SDVariable s = sd.nn().sigmoid(x);
                return s.mul(s.rsub(1.0));
            }
            default: throw new IllegalStateException("Unsupported LSTM_LAYER activation id " + opId);
        }
    }

    // =========================================================================================
    // GRU - simple cell (GRUCell.java, native op "gruCell")
    // =========================================================================================

    public static final class GruSimpleForward {
        public final SDVariable r, u, c, h;

        GruSimpleForward(SDVariable r, SDVariable u, SDVariable c, SDVariable h) {
            this.r = r;
            this.u = u;
            this.c = c;
            this.h = h;
        }
    }

    /**
     * Matches helpers::gruCell(ctx,x,hI,W,Wc,b,bc,r,u,c,h), gru.cpp's gruCell body:
     * r=sigmoid(x@Wrx+hI@Wrh+br), u=sigmoid(x@Wux+hI@Wuh+bu), c=tanh(x@Wcx+(r*hI)@Wch+bc),
     * h=u*hI+(1-u)*c, where [Wrx|Wux]=W[0:nIn,:], [Wrh|Wuh]=W[nIn:nIn+nOut,:] (W is [nIn+nOut,2nOut]
     * with columns [r|u]), [br|bu]=b (b is the full [2*nOut] bru), Wc is [nIn+nOut,nOut] with rows
     * [Wcx;Wch]. Implemented via the concat-then-matmul identity xh@W = x@[Wrx|Wux]+hI@[Wrh|Wuh]
     * (verified algebraically against the native row/column block slicing).
     */
    public static GruSimpleForward gruSimpleForward(SameDiff sd, SDVariable x, SDVariable hLast,
                                                      SDVariable Wru, SDVariable Wc, SDVariable bru, SDVariable bc) {
        // Equal 2-way split of ru's last axis - sd.split's num_split is a compile-time constant,
        // so this needs no size value and bc may be ARRAY-typed.
        SDVariable xh = sd.concat(1, x, hLast);
        SDVariable ru = sd.nn().sigmoid(xh.mmul(Wru).add(bru));
        SDVariable[] ruSplit = sd.split(ru, 2, 1);
        SDVariable r = ruSplit[0];
        SDVariable u = ruSplit[1];
        SDVariable rh = sd.concat(1, x, r.mul(hLast));
        SDVariable c = sd.math().tanh(rh.mmul(Wc).add(bc));
        SDVariable h = u.mul(hLast).add(u.rsub(1.0).mul(c));
        return new GruSimpleForward(r, u, c, h);
    }

    public static final class GruSimpleBackward {
        public final SDVariable dX, dHLast, dWru, dWc, dBru, dBc;

        GruSimpleBackward(SDVariable dX, SDVariable dHLast, SDVariable dWru, SDVariable dWc, SDVariable dBru,
                           SDVariable dBc) {
            this.dX = dX;
            this.dHLast = dHLast;
            this.dWru = dWru;
            this.dWc = dWc;
            this.dBru = dBru;
            this.dBc = dBc;
        }
    }

    /**
     * First-order gradient of {@link #gruSimpleForward}, given independent upstream gradients on
     * each of its four outputs. Matches helpers::gruCellBp(ctx,x,hLast,W,Wc,b,bc,dLdr,dLdu,dLdc,
     * dLdh,dLdx,dLdhLast,dLdW,dLdWc,dLdb,dLdbc), gru.cpp's gruCellBp body, re-expressed through the same
     * concat-then-matmul identity used in the forward above (verified term by term against the
     * native per-block formula: dLdx=dLdZr@WrxT+dLdZu@WuxT+dLdZc@WcxT etc.). Used directly for
     * {@link GRUCell}'s own doDiff, and reused unchanged as the per-timestep "sweep 4" step when
     * differentiating {@link GRUBp}'s second-order gradient (there, dr/du/dc/dh are the sensitivities
     * produced by {@link #gruLayerBackwardGrad} instead of external grads on a lone cell).
     */
    public static GruSimpleBackward gruSimpleBackward(SameDiff sd, SDVariable x, SDVariable hLast,
                                                        SDVariable r, SDVariable u, SDVariable c,
                                                        SDVariable Wru, SDVariable Wc,
                                                        SDVariable dR, SDVariable dU, SDVariable dC, SDVariable dH) {
        SDVariable oneMinusU = u.rsub(1.0);
        SDVariable dCTotal = dH.mul(oneMinusU).add(dC);
        SDVariable dUTotal = dH.mul(hLast.sub(c)).add(dU);

        SDVariable dZc = dCTotal.mul(c.mul(c).rsub(1.0));
        SDVariable dZu = dUTotal.mul(u).mul(oneMinusU);

        // Wc is [nIn+nOut, nOut]: Wcx = rows 0:nIn (paired with x), Wch = rows nIn:nIn+nOut (paired
        // with r*hLast) - an UNEQUAL split (nIn != nOut in general), so sd.split cannot apply; nOut
        // and nIn are read from Wc's own graph shape (sizeAt), never x/hLast, so this works even
        // when Wc itself is ARRAY-typed (a cast/concat/PEFT-merged weight).
        SDVariable nOutV = sd.sizeAt(Wc, 1);
        SDVariable nInV = sd.sizeAt(Wc, 0).sub(nOutV);
        SDVariable zeroIdx = sd.constant(0).castTo(nInV.dataType());
        SDVariable Wcx = rowsDyn(sd, Wc, zeroIdx, nInV);
        SDVariable Wch = rowsDyn(sd, Wc, nInV, nInV.add(nOutV));

        SDVariable dZcWchT = mmulNT(sd, dZc, Wch);
        SDVariable dRTotal = dZcWchT.mul(hLast).add(dR);
        SDVariable oneMinusR = r.rsub(1.0);
        SDVariable dZr = dRTotal.mul(r).mul(oneMinusR);

        SDVariable dZru = sd.concat(1, dZr, dZu);
        SDVariable xh = sd.concat(1, x, hLast);
        SDVariable dXh = mmulNT(sd, dZru, Wru);
        SDVariable dX = colsDyn(sd, dXh, zeroIdx, nInV).add(mmulNT(sd, dZc, Wcx));
        SDVariable dHPart = colsDyn(sd, dXh, nInV, nInV.add(nOutV));

        SDVariable rh = sd.concat(1, x, r.mul(hLast));
        // (dLdZc x WchT) * r - the already-computed dZcWchT scaled by r AFTER the matmul, not
        // (dZc*r) matmul'd against Wch (those differ since the matmul contracts over nOut).
        SDVariable dHLast = dH.mul(u).add(dHPart).add(dZcWchT.mul(r));

        SDVariable dWru = mmulTN(sd, xh, dZru);
        SDVariable dWc = mmulTN(sd, rh, dZc);
        SDVariable dBru = sumBatch(dZru);
        SDVariable dBc = sumBatch(dZc);

        return new GruSimpleBackward(dX, dHLast, dWru, dWc, dBru, dBc);
    }

    // =========================================================================================
    // GRU - layer cell (GRU.java / GRUBp.java, native op "gru"/"gru_bp")
    // =========================================================================================

    public static final class GruLayerForward {
        public final SDVariable r, u, c, h;

        GruLayerForward(SDVariable r, SDVariable u, SDVariable c, SDVariable h) {
            this.r = r;
            this.u = u;
            this.c = c;
            this.h = h;
        }
    }

    /** Result of {@link #gruLayerUnrolledForward} - see that method's doc. */
    public static final class GruLayerUnrolledForward {
        public final SDVariable[] xSteps, hPrevSteps;
        public final GruLayerForward[] steps;
        public final SDVariable[] hOutput;
        public final SDVariable hLast;

        GruLayerUnrolledForward(SDVariable[] xSteps, SDVariable[] hPrevSteps, GruLayerForward[] steps,
                                 SDVariable[] hOutput, SDVariable hLast) {
            this.xSteps = xSteps;
            this.hPrevSteps = hPrevSteps;
            this.steps = steps;
            this.hOutput = hOutput;
            this.hLast = hLast;
        }
    }

    /**
     * Runs {@link #gruLayerForward} over T timesteps (GRU has no direction/bidirectional concept,
     * so always in forward time order), blending in per-row sequence-length masking exactly like
     * native gruTimeLoop's per-row length-sliced recursion (libnd4j/include/ops/declarable/helpers/impl/gru.cpp's gruTimeLoop):
     * every row's valid window is a prefix {@code [0,limit)} (GRU has no backward/bidirectional
     * mode, so there is no end-anchored case the way standalone-BWD lstmLayer has). A masked step
     * freezes {@code h} at its last valid value for the recurrence carry while contributing zero to
     * the full-sequence output (matching the explicit nullify of {@code h} past {@code limit}).
     * Shared by {@code GRUBp.doDiff}'s own forward reconstruction (sweep 1) and by tests that verify
     * this reconstruction against the native op's actual forward output.
     */
    public static GruLayerUnrolledForward gruLayerUnrolledForward(SameDiff sd, SDVariable x, SDVariable hI,
            SDVariable Wx, SDVariable Wh, SDVariable b, SDVariable bRc, SDVariable seqLenFloat,
            boolean linearBeforeReset, int T, DataType dtype) {
        SDVariable[] xSteps = new SDVariable[T];
        SDVariable[] hPrevSteps = new SDVariable[T];
        GruLayerForward[] steps = new GruLayerForward[T];
        SDVariable[] hOutput = new SDVariable[T];
        SDVariable hPrev = hI;
        for (int t = 0; t < T; t++) {
            SDVariable xt = x.get(SDIndex.point(t), SDIndex.all(), SDIndex.all());
            GruLayerForward fwd = gruLayerForward(sd, xt, hPrev, Wx, Wh, b, bRc, linearBeforeReset);
            xSteps[t] = xt;
            hPrevSteps[t] = hPrev;
            steps[t] = fwd;
            SDVariable mask = seqLenMask(sd, seqLenFloat, t, T, false, dtype);
            if (mask == null) {
                hOutput[t] = fwd.h;
                hPrev = fwd.h;
            } else {
                SDVariable oneMinus = mask.rsub(1.0);
                hOutput[t] = mask.mul(fwd.h);
                hPrev = mask.mul(fwd.h).add(oneMinus.mul(hPrev));
            }
        }
        return new GruLayerUnrolledForward(xSteps, hPrevSteps, steps, hOutput, hPrev);
    }

    /**
     * Matches helpers::gruCell(x,hI,Wx,Wh,b,bRc,gates,h,linearBeforeReset,params), gru.cpp's gruLayerForward candidate block:
     * (the {@code params.empty()} / default-sigmoid-tanh path): zru=sigmoid(x@Wx[:,:2nOut]+
     * hLast@Wh[:,:2nOut]+b[:2nOut]), r/u = its two nOut halves; linearBeforeReset: zc=x@Wxc+bc+
     * r*(hLast@Whc+bRc); else: zc=x@Wxc+bc+(r*hLast)@Whc+bRc; c=tanh(zc); h=(1-u)*c+u*hLast.
     */
    public static GruLayerForward gruLayerForward(SameDiff sd, SDVariable x, SDVariable hLast,
                                                    SDVariable Wx, SDVariable Wh, SDVariable b, SDVariable bRc,
                                                    boolean linearBeforeReset) {
        // Equal 3-way splits along a constant axis (r,u,c thirds) need no size value - sd.split's
        // num_split is a compile-time constant. "Ru" is the first two thirds recombined, so this
        // works even when Wx/Wh/b are themselves ARRAY-typed.
        SDVariable[] WxSplit = sd.split(Wx, 3, 1);
        SDVariable WxRu = sd.concat(1, WxSplit[0], WxSplit[1]);
        SDVariable Wxc = WxSplit[2];
        SDVariable[] WhSplit = sd.split(Wh, 3, 1);
        SDVariable WhRu = sd.concat(1, WhSplit[0], WhSplit[1]);
        SDVariable Whc = WhSplit[2];
        SDVariable[] bSplit = sd.split(b, 3, 0);
        SDVariable bRu = sd.concat(0, bSplit[0], bSplit[1]);
        SDVariable bc = bSplit[2];

        SDVariable ru = sd.nn().sigmoid(x.mmul(WxRu).add(hLast.mmul(WhRu)).add(bRu));
        SDVariable[] ruSplit = sd.split(ru, 2, 1);
        SDVariable r = ruSplit[0];
        SDVariable u = ruSplit[1];

        SDVariable zcLinear = x.mmul(Wxc).add(bc);
        SDVariable c;
        if (linearBeforeReset) {
            SDVariable hWhc = hLast.mmul(Whc);
            if (bRc != null) hWhc = hWhc.add(bRc);
            c = sd.math().tanh(zcLinear.add(r.mul(hWhc)));
        } else {
            SDVariable zc = zcLinear.add(r.mul(hLast).mmul(Whc));
            if (bRc != null) zc = zc.add(bRc);
            c = sd.math().tanh(zc);
        }
        SDVariable h = u.rsub(1.0).mul(c).add(u.mul(hLast));
        return new GruLayerForward(r, u, c, h);
    }

    /** Sweep-2/sweep-4 result: the 6 gradient outputs plus the intermediates sweep-3 needs. */
    public static final class GruLayerBackward {
        public final SDVariable dX, dHLast, dWx, dWh, dB, dBRc;
        final SDVariable dZc, dZru, hWhcOrGRhI, oneMinusU, oneMinusR, oneMinusC2, hMinusC, dZcPre, dZuPre;

        GruLayerBackward(SDVariable dX, SDVariable dHLast, SDVariable dWx, SDVariable dWh, SDVariable dB,
                          SDVariable dBRc, SDVariable dZc, SDVariable dZru,
                          SDVariable hWhcOrGRhI, SDVariable oneMinusU, SDVariable oneMinusR, SDVariable oneMinusC2,
                          SDVariable hMinusC, SDVariable dZcPre, SDVariable dZuPre) {
            this.dX = dX;
            this.dHLast = dHLast;
            this.dWx = dWx;
            this.dWh = dWh;
            this.dB = dB;
            this.dBRc = dBRc;
            this.dZc = dZc;
            this.dZru = dZru;
            this.hWhcOrGRhI = hWhcOrGRhI;
            this.oneMinusU = oneMinusU;
            this.oneMinusR = oneMinusR;
            this.oneMinusC2 = oneMinusC2;
            this.hMinusC = hMinusC;
            this.dZcPre = dZcPre;
            this.dZuPre = dZuPre;
        }
    }

    /**
     * First-order gradient of {@link #gruLayerForward} given independent upstream gradients dR,
     * dU, dC, dH on its four outputs. Matches helpers::gruCellBp(...,linearBeforeReset,...),
     * gru.cpp's gruCellBp body, generalized with the dR/dU/dC terms added at the point where native starts
     * each gate's total ({@code dLdzc = G*(1-u)*(1-c^2)} etc. become
     * {@code dZc = (G*(1-u)+dC)*(1-c^2)}) - native always calls with dR=dU=dC=0 (only h has an
     * external upstream at the layer level), which is how {@link #gruLayerBackwardGrad} below uses
     * it to reconstruct {@link GRUBp}'s own value; called with the real dR/dU/dC produced by
     * {@link #gruLayerBackwardGrad} this is also the per-timestep "sweep 4" step that propagates
     * those sensitivities through the forward cell, exactly mirroring {@link #gruSimpleBackward}'s
     * role for the simple cell.
     */
    public static GruLayerBackward gruLayerBackward(SameDiff sd, SDVariable x, SDVariable hLast,
                                                      SDVariable r, SDVariable u, SDVariable c,
                                                      SDVariable Wx, SDVariable Wh, SDVariable bRc,
                                                      boolean linearBeforeReset,
                                                      SDVariable dH, SDVariable dR, SDVariable dU, SDVariable dC) {
        // Equal 3-way splits (r,u,c thirds) need no size value - see gruLayerForward above.
        SDVariable[] WxSplit = sd.split(Wx, 3, 1);
        SDVariable WxRu = sd.concat(1, WxSplit[0], WxSplit[1]);
        SDVariable Wxc = WxSplit[2];
        SDVariable[] WhSplit = sd.split(Wh, 3, 1);
        SDVariable WhRu = sd.concat(1, WhSplit[0], WhSplit[1]);
        SDVariable Whc = WhSplit[2];

        SDVariable oneMinusU = u.rsub(1.0);
        SDVariable oneMinusC2 = c.mul(c).rsub(1.0);
        SDVariable hMinusC = hLast.sub(c);
        SDVariable dZc = dH.mul(oneMinusU).add(dC).mul(oneMinusC2);
        SDVariable dZuPre = dH.mul(hMinusC).add(dU);
        SDVariable dZu = dZuPre.mul(u).mul(oneMinusU);

        SDVariable oneMinusR = r.rsub(1.0);
        SDVariable hWhcOrGRhI;
        SDVariable dZcPre;
        SDVariable dZr;
        SDVariable dHLast;
        SDVariable dWhC;
        SDVariable dBRc;
        if (linearBeforeReset) {
            SDVariable hWhc = hLast.mmul(Whc);
            if (bRc != null) hWhc = hWhc.add(bRc);
            hWhcOrGRhI = hWhc;
            dZcPre = dZc.mul(hWhc).add(dR);
            dZr = dZcPre.mul(r).mul(oneMinusR);

            SDVariable dZru0 = sd.concat(1, dZr, dZu);
            SDVariable dHLastRu = dZru0.mmul(sd.transpose(WhRu));
            SDVariable dZcR = dZc.mul(r);
            dHLast = dH.mul(u).add(dHLastRu).add(mmulNT(sd, dZcR, Whc));
            dWhC = mmulTN(sd, hLast, dZcR);
            dBRc = bRc == null ? null : sumBatch(dZcR);

            SDVariable dZru = dZru0;
            SDVariable dWxRu = mmulTN(sd, x, dZru);
            SDVariable dWxC = mmulTN(sd, x, dZc);
            SDVariable dWx = sd.concat(1, dWxRu, dWxC);
            SDVariable dWhRu = mmulTN(sd, hLast, dZru);
            SDVariable dWh = sd.concat(1, dWhRu, dWhC);
            SDVariable dB = sd.concat(0, sumBatch(dZru), sumBatch(dZc));
            SDVariable dXFull = mmulNT(sd, dZru, WxRu).add(mmulNT(sd, dZc, Wxc));
            return new GruLayerBackward(dXFull, dHLast, dWx, dWh, dB, dBRc, dZc, dZru, hWhcOrGRhI,
                    oneMinusU, oneMinusR, oneMinusC2, hMinusC, dZcPre, dZuPre);
        } else {
            SDVariable gRhI = mmulNT(sd, dZc, Whc);
            hWhcOrGRhI = gRhI;
            dZcPre = gRhI.mul(hLast).add(dR);
            dZr = dZcPre.mul(r).mul(oneMinusR);

            SDVariable dZru = sd.concat(1, dZr, dZu);
            SDVariable dHLastRu = mmulNT(sd, dZru, WhRu);
            SDVariable dHLastC = gRhI.mul(r);
            dHLast = dH.mul(u).add(dHLastRu).add(dHLastC);

            SDVariable rh = r.mul(hLast);
            dWhC = mmulTN(sd, rh, dZc);
            dBRc = bRc == null ? null : sumBatch(dZc);

            SDVariable dWxRu = mmulTN(sd, x, dZru);
            SDVariable dWxC = mmulTN(sd, x, dZc);
            SDVariable dWx = sd.concat(1, dWxRu, dWxC);
            SDVariable dWhRu = mmulTN(sd, hLast, dZru);
            SDVariable dWh = sd.concat(1, dWhRu, dWhC);
            SDVariable dB = sd.concat(0, sumBatch(dZru), sumBatch(dZc));
            SDVariable dXFull = mmulNT(sd, dZru, WxRu).add(mmulNT(sd, dZc, Wxc));
            return new GruLayerBackward(dXFull, dHLast, dWx, dWh, dB, dBRc, dZc, dZru, hWhcOrGRhI,
                    oneMinusU, oneMinusR, oneMinusC2, hMinusC, dZcPre, dZuPre);
        }
    }

    /**
     * Vx/Vh/VWx/VWh/Vb/VbRc/VG are the complete second-order sensitivities on {@link GRUBp}'s own
     * (x, hLast, Wx, Wh, b, bRc, G=dH) inputs arising from this single timestep's combined
     * {@link #gruLayerForward} + zero-dR/dU/dC {@link #gruLayerBackward} computation - the reverse
     * pass walks all the way through both methods (r/u/c are treated as the forward functions of
     * x/hLast that they are, not as independent roots), so Vx/VWx/VWh/Vb/VbRc already include the
     * contribution that flows through r/u/c back into x/hLast. Vh is complete only with respect to
     * THIS call's own hLast argument; since hLast is itself the previous timestep's own
     * {@link #gruLayerForward} "h" output, {@link GRUBp#doDiff}'s outer time loop still has to push
     * Vh further back through that equality - by calling {@link #gruLayerBackward} once more at the
     * previous timestep with dH=Vh (added to that step's own carry) and dR=dU=dC=0 ("sweep 4").
     */
    public static final class GruLayerBackwardGrad {
        public final SDVariable Vx, Vh, VWx, VWh, Vb, VbRc, VG;

        GruLayerBackwardGrad(SDVariable Vx, SDVariable Vh, SDVariable VWx, SDVariable VWh, SDVariable Vb,
                              SDVariable VbRc, SDVariable VG) {
            this.Vx = Vx;
            this.Vh = Vh;
            this.VWx = VWx;
            this.VWh = VWh;
            this.Vb = Vb;
            this.VbRc = VbRc;
            this.VG = VG;
        }
    }

    /**
     * Second-order gradient: the gradient of {@link #gruLayerForward} immediately followed by
     * {@link #gruLayerBackward}'s zero-dR/dU/dC instantiation (i.e. of {@link GRUBp}'s own value,
     * recomputing r/u/c from scratch exactly as the native {@code gru_bp} kernel does) with
     * respect to GRUBp's own inputs (x, hLast, Wx, Wh, b, bRc, G=dH), given upstream sensitivities
     * Ux/Uh/UWx/UWh/Ub/UbRc on its six outputs (dX,dHLast,dWx,dWh,dB,dBRc). Derived by hand-walking
     * every elementary step of those two methods in reverse (the adjoint/"sweep 3" pass), applying
     * the product/matmul/concat-slice/sigmoid/tanh backward rules at each step exactly once; used
     * inside {@link GRUBp#doDiff}.
     */
    public static GruLayerBackwardGrad gruLayerBackwardGrad(SameDiff sd, SDVariable x, SDVariable hLast,
                                                              SDVariable r, SDVariable u, SDVariable c,
                                                              SDVariable Wx, SDVariable Wh, SDVariable G,
                                                              boolean hasBRc, boolean linearBeforeReset,
                                                              GruLayerBackward fwd,
                                                              SDVariable Ux, SDVariable Uh, SDVariable UWx,
                                                              SDVariable UWh, SDVariable Ub, SDVariable UbRc) {
        // Equal 3-way splits (r,u,c thirds) need no size value - see gruLayerForward above.
        SDVariable[] WxSplit = sd.split(Wx, 3, 1);
        SDVariable WxRu = sd.concat(1, WxSplit[0], WxSplit[1]), Wxc = WxSplit[2];
        SDVariable[] WhSplit = sd.split(Wh, 3, 1);
        SDVariable WhRu = sd.concat(1, WhSplit[0], WhSplit[1]), Whc = WhSplit[2];
        SDVariable[] UWxSplit = sd.split(UWx, 3, 1);
        SDVariable UWxRu = sd.concat(1, UWxSplit[0], UWxSplit[1]), UWxC = UWxSplit[2];
        SDVariable[] UWhSplit = sd.split(UWh, 3, 1);
        SDVariable UWhRu = sd.concat(1, UWhSplit[0], UWhSplit[1]), UWhC = UWhSplit[2];
        SDVariable[] UbSplit = sd.split(Ub, 3, 0);
        SDVariable UbRu = sd.concat(0, UbSplit[0], UbSplit[1]), UbC = UbSplit[2];

        SDVariable dZc = fwd.dZc, dZru = fwd.dZru;
        SDVariable oneMinusU = fwd.oneMinusU, oneMinusR = fwd.oneMinusR, oneMinusC2 = fwd.oneMinusC2;
        SDVariable hMinusC = fwd.hMinusC, dZcPre = fwd.dZcPre, dZuPre = fwd.dZuPre;

        // Contributions shared by both modes, from the dX_OUT/dB_OUT/dWx_OUT formulas.
        SDVariable adjDZc = Ux.mmul(Wxc).add(UbC).add(x.mmul(UWxC));
        SDVariable adjDZru = Ux.mmul(WxRu).add(UbRu).add(x.mmul(UWxRu));
        SDVariable adjX = mmulNT(sd, dZc, UWxC).add(mmulNT(sd, dZru, UWxRu));

        SDVariable adjHLast, adjG, adjWhRu, adjWhC, adjWxRu, adjWxC, adjB;
        if (linearBeforeReset) {
            SDVariable hWhc = fwd.hWhcOrGRhI;
            SDVariable dZcR = dZc.mul(r);

            SDVariable adjDZcR = hLast.mmul(UWhC);
            if (UbRc != null) adjDZcR = adjDZcR.add(UbRc);
            adjHLast = mmulNT(sd, dZcR, UWhC);
            adjDZcR = adjDZcR.add(Uh.mmul(Whc));
            adjHLast = adjHLast.add(mmulNT(sd, dZru, UWhRu));
            adjDZru = adjDZru.add(hLast.mmul(UWhRu));
            adjG = Uh.mul(u);
            SDVariable adjU = Uh.mul(G);
            adjDZru = adjDZru.add(Uh.mmul(WhRu));
            SDVariable adjWhRu0 = mmulTN(sd, Uh, dZru);

            adjDZc = adjDZc.add(adjDZcR.mul(r));
            SDVariable adjR = adjDZcR.mul(dZc);

            SDVariable[] adjDZruSplit = sd.split(adjDZru, 2, 1);
            SDVariable adjDZr = adjDZruSplit[0];
            SDVariable adjDZu = adjDZruSplit[1];

            SDVariable adjDZcPre = adjDZr.mul(r).mul(oneMinusR);
            adjR = adjR.add(adjDZr.mul(dZcPre).mul(oneMinusR));
            SDVariable adjOneMinusR = adjDZr.mul(dZcPre).mul(r);

            adjDZc = adjDZc.add(adjDZcPre.mul(hWhc));
            SDVariable adjHWhc = adjDZcPre.mul(dZc);

            SDVariable adjDUpre = adjDZu.mul(u).mul(oneMinusU);
            adjU = adjU.add(adjDZu.mul(dZuPre).mul(oneMinusU));
            SDVariable adjOneMinusU = adjDZu.mul(dZuPre).mul(u);

            adjG = adjG.add(adjDUpre.mul(hMinusC));
            SDVariable adjHMinusC = adjDUpre.mul(G);

            SDVariable tVal = G.mul(oneMinusU);
            SDVariable adjT = adjDZc.mul(oneMinusC2);
            SDVariable adjOneMinusC2 = adjDZc.mul(tVal);
            adjG = adjG.add(adjT.mul(oneMinusU));
            adjOneMinusU = adjOneMinusU.add(adjT.mul(G));

            adjR = adjR.add(adjOneMinusR.mul(-1.0));
            adjHLast = adjHLast.add(adjHMinusC);
            SDVariable adjC = adjHMinusC.mul(-1.0).add(adjOneMinusC2.mul(c).mul(-2.0));
            adjU = adjU.add(adjOneMinusU.mul(-1.0));

            SDVariable adjZc = adjC.mul(oneMinusC2);

            adjX = adjX.add(mmulNT(sd, adjZc, Wxc));
            SDVariable adjWxC2 = mmulTN(sd, x, adjZc);
            SDVariable adjBc = sumBatch(adjZc);
            adjR = adjR.add(adjZc.mul(hWhc));
            adjHWhc = adjHWhc.add(adjZc.mul(r));

            adjHLast = adjHLast.add(mmulNT(sd, adjHWhc, Whc));
            SDVariable adjWhC2 = mmulTN(sd, hLast, adjHWhc);
            SDVariable adjBRc = hasBRc ? sumBatch(adjHWhc) : null;

            SDVariable ruVal = sd.concat(1, r, u);
            SDVariable adjRu = sd.concat(1, adjR, adjU);
            SDVariable adjZru = adjRu.mul(ruVal).mul(ruVal.rsub(1.0));

            adjX = adjX.add(mmulNT(sd, adjZru, WxRu));
            adjHLast = adjHLast.add(mmulNT(sd, adjZru, WhRu));
            SDVariable adjWxRu2 = mmulTN(sd, x, adjZru);
            SDVariable adjWhRu2 = mmulTN(sd, hLast, adjZru);
            SDVariable adjBRu = sumBatch(adjZru);

            adjWxRu = mmulTN(sd, Ux, dZru).add(adjWxRu2);
            adjWxC = mmulTN(sd, Ux, dZc).add(adjWxC2);
            adjWhRu = adjWhRu0.add(adjWhRu2);
            adjWhC = mmulTN(sd, Uh, dZcR).add(adjWhC2);
            adjB = sd.concat(0, adjBRu, adjBc);
            return new GruLayerBackwardGrad(adjX, adjHLast, sd.concat(1, adjWxRu, adjWxC),
                    sd.concat(1, adjWhRu, adjWhC), adjB, adjBRc, adjG);
        } else {
            SDVariable gRhI = fwd.hWhcOrGRhI;
            SDVariable rh = r.mul(hLast);

            SDVariable adjRh = mmulNT(sd, dZc, UWhC);
            if (UbRc != null) adjDZc = adjDZc.add(UbRc);
            adjDZc = adjDZc.add(rh.mmul(UWhC));
            adjHLast = mmulNT(sd, dZru, UWhRu);
            adjDZru = adjDZru.add(hLast.mmul(UWhRu));
            adjG = Uh.mul(u);
            SDVariable adjU = Uh.mul(G);
            SDVariable adjGRhI = Uh.mul(r);
            SDVariable adjR = Uh.mul(gRhI);
            adjDZru = adjDZru.add(Uh.mmul(WhRu));
            SDVariable adjWhRu0 = mmulTN(sd, Uh, dZru);

            SDVariable[] adjDZruSplit = sd.split(adjDZru, 2, 1);
            SDVariable adjDZr = adjDZruSplit[0];
            SDVariable adjDZu = adjDZruSplit[1];

            SDVariable adjDZcPre = adjDZr.mul(r).mul(oneMinusR);
            adjR = adjR.add(adjDZr.mul(dZcPre).mul(oneMinusR));
            SDVariable adjOneMinusR = adjDZr.mul(dZcPre).mul(r);

            adjGRhI = adjGRhI.add(adjDZcPre.mul(hLast));
            adjHLast = adjHLast.add(adjDZcPre.mul(gRhI));

            adjDZc = adjDZc.add(adjGRhI.mmul(Whc));
            SDVariable adjWhc1 = mmulTN(sd, adjGRhI, dZc);

            SDVariable adjDUpre = adjDZu.mul(u).mul(oneMinusU);
            adjU = adjU.add(adjDZu.mul(dZuPre).mul(oneMinusU));
            SDVariable adjOneMinusU = adjDZu.mul(dZuPre).mul(u);

            adjG = adjG.add(adjDUpre.mul(hMinusC));
            SDVariable adjHMinusC = adjDUpre.mul(G);

            SDVariable tVal = G.mul(oneMinusU);
            SDVariable adjT = adjDZc.mul(oneMinusC2);
            SDVariable adjOneMinusC2 = adjDZc.mul(tVal);
            adjG = adjG.add(adjT.mul(oneMinusU));
            adjOneMinusU = adjOneMinusU.add(adjT.mul(G));

            adjR = adjR.add(adjOneMinusR.mul(-1.0));
            adjHLast = adjHLast.add(adjHMinusC);
            SDVariable adjC = adjHMinusC.mul(-1.0).add(adjOneMinusC2.mul(c).mul(-2.0));
            adjU = adjU.add(adjOneMinusU.mul(-1.0));

            SDVariable adjZc = adjC.mul(oneMinusC2);

            adjX = adjX.add(mmulNT(sd, adjZc, Wxc));
            SDVariable adjWxC2 = mmulTN(sd, x, adjZc);
            SDVariable adjBc = sumBatch(adjZc);
            adjRh = adjRh.add(mmulNT(sd, adjZc, Whc));
            SDVariable adjWhc2 = mmulTN(sd, rh, adjZc);
            SDVariable adjBRc = hasBRc ? sumBatch(adjZc) : null;

            adjR = adjR.add(adjRh.mul(hLast));
            adjHLast = adjHLast.add(adjRh.mul(r));

            SDVariable ruVal = sd.concat(1, r, u);
            SDVariable adjRu = sd.concat(1, adjR, adjU);
            SDVariable adjZru = adjRu.mul(ruVal).mul(ruVal.rsub(1.0));

            adjX = adjX.add(mmulNT(sd, adjZru, WxRu));
            adjHLast = adjHLast.add(mmulNT(sd, adjZru, WhRu));
            SDVariable adjWxRu2 = mmulTN(sd, x, adjZru);
            SDVariable adjWhRu2 = mmulTN(sd, hLast, adjZru);
            SDVariable adjBRu = sumBatch(adjZru);

            adjWxRu = mmulTN(sd, Ux, dZru).add(adjWxRu2);
            adjWxC = mmulTN(sd, Ux, dZc).add(adjWxC2);
            adjWhRu = adjWhRu0.add(adjWhRu2);
            adjWhC = adjWhc1.add(adjWhc2);
            adjB = sd.concat(0, adjBRu, adjBc);
            return new GruLayerBackwardGrad(adjX, adjHLast, sd.concat(1, adjWxRu, adjWxC),
                    sd.concat(1, adjWhRu, adjWhC), adjB, adjBRc, adjG);
        }
    }

    // =========================================================================================
    // GRU - layer cell, dynamic T (x is an ARRAY, or a placeholder with an unknown time dim, so
    // getShape() cannot drive a Java for-loop over time the way the static sweeps above do)
    // =========================================================================================

    /** Dynamic-T counterpart of {@link #seqLenMask}: same masking convention, t/T passed as graph
     * values instead of Java longs. */
    public static SDVariable seqLenMaskDyn(SameDiff sd, SDVariable seqLenFloat, SDVariable t, SDVariable T,
                                            boolean endAnchored, DataType dtype) {
        if (seqLenFloat == null) return null;
        SDVariable tF = t.castTo(dtype);
        SDVariable cmp = endAnchored
                ? sd.gt(seqLenFloat, T.castTo(dtype).sub(tF).sub(1.0))
                : sd.gt(seqLenFloat, tF);
        return sd.expandDims(cmp.castTo(dtype), 1);
    }

    /** Second-order {@code GRUBp} result for the dynamic-T path: the same seven gradients the
     * tail of the static {@link GRUBp#doDiff} assembles, computed here instead by
     * {@link #gruBpDynamicSecondOrder}. */
    public static final class GruBpDynamicResult {
        public final SDVariable dX, dHI, dWx, dWh, dB, dBRc, dLdh;

        GruBpDynamicResult(SDVariable dX, SDVariable dHI, SDVariable dWx, SDVariable dWh, SDVariable dB,
                            SDVariable dBRc, SDVariable dLdh) {
            this.dX = dX;
            this.dHI = dHI;
            this.dWx = dWx;
            this.dWh = dWh;
            this.dB = dB;
            this.dBRc = dBRc;
            this.dLdh = dLdh;
        }
    }

    /**
     * Dynamic-T counterpart of {@code GRUBp#doDiff}'s whole second-order construction (sweeps
     * 1-4 - see that method's own doc for the math itself, which is unchanged here). T cannot
     * drive a Java for-loop when it is only known at runtime, so every sweep below is a
     * {@link SameDiff#whileLoop} (TF-style Switch/Merge/Enter/Exit/NextIteration) over the graph
     * value {@code sizeAt(x,0)} instead of {@code for(int t=0;t<T;t++)}. The one thing the static
     * Java-array version gets for free - a later sweep randomly indexing an earlier sweep's
     * per-timestep result - needs an explicit cache here: each value a later sweep needs from an
     * earlier one at a MATCHING timestep is written into a {@link TensorArray} (one write per
     * loop iteration) and materialized with {@link TensorArray#stack} right after that sweep's
     * own loop - the same write-then-stack pattern
     * {@code DspTensorArrayWhileLoopTest#testWriteInWhileLoopThenStack} exercises. Once
     * materialized, any later sweep reads a position back with ordinary dynamic
     * {@code get(SDIndex.point(t),...)} indexing, exactly like the static path already does for
     * {@code x} itself - no TensorArrayRead is needed anywhere, only write and stack. Four caches
     * are needed: sweep 1's r/u/c/hPrev (read by sweeps 2-4), sweep 2's masked seed g (read by
     * sweep 3), sweep 3's per-step Vx/Vh (read by sweep 4), and sweep 4's own dX (the final
     * per-step output, materialized purely so it can be returned as one [T,bS,nIn] tensor).
     * Everything else each sweep needs from an earlier one - the bwSteps intermediates
     * {@code gruLayerBackward} recomputes internally - is cheap and pure given r/u/c/hPrev/x, so
     * it is simply recomputed inline at the position the loop is already visiting instead of
     * cached, keeping this O(T) overall rather than the O(T^2)/O(T^3) it would be if a later
     * sweep had to replay an earlier one's own time loop to recover a single position.
     */
    public static GruBpDynamicResult gruBpDynamicSecondOrder(SameDiff sd, SDVariable x, SDVariable hI,
            SDVariable Wx, SDVariable Wh, SDVariable b, SDVariable bRc, SDVariable seqLenFloat,
            boolean linearBeforeReset, boolean hasBRc,
            SDVariable dLdh, SDVariable Ux, SDVariable Uh0, SDVariable UWx, SDVariable UWh, SDVariable Ub,
            SDVariable UbRc, DataType dtype) {

        SDVariable T = sd.sizeAt(x, 0);
        SDVariable zeroIdx = sd.constant(0);
        SDVariable negOne = sd.constant(-1);
        SDVariable zeroH = hI.mul(0.0);

        // ---- Sweep 1: forward recurrence, materializing r/u/c/hPrev for random re-read ----
        TensorArray taR = sd.tensorArray(dtype), taU = sd.tensorArray(dtype), taC = sd.tensorArray(dtype),
                taHPrev = sd.tensorArray(dtype);
        SDVariable[] s1Out = sd.whileLoop(
                new SDVariable[]{zeroIdx, hI, taR.getVar(), taU.getVar(), taC.getVar(), taHPrev.getVar()},
                (s, vars) -> vars[0].lt(T),
                (s, vars) -> {
                    SDVariable t = vars[0], hPrev = vars[1];
                    SDVariable xt = x.get(SDIndex.point(t), SDIndex.all(), SDIndex.all());
                    GruLayerForward fwd = gruLayerForward(s, xt, hPrev, Wx, Wh, b, bRc, linearBeforeReset);
                    SDVariable mask = seqLenMaskDyn(s, seqLenFloat, t, T, false, dtype);
                    SDVariable newHPrev = mask == null ? fwd.h : mask.mul(fwd.h).add(mask.rsub(1.0).mul(hPrev));
                    return new SDVariable[]{t.add(1), newHPrev,
                            new TensorArrayWrite(s, new SDVariable[]{taR.getVar(), t, fwd.r, vars[2]}).outputVariable(),
                            new TensorArrayWrite(s, new SDVariable[]{taU.getVar(), t, fwd.u, vars[3]}).outputVariable(),
                            new TensorArrayWrite(s, new SDVariable[]{taC.getVar(), t, fwd.c, vars[4]}).outputVariable(),
                            new TensorArrayWrite(s, new SDVariable[]{taHPrev.getVar(), t, hPrev, vars[5]}).outputVariable()};
                });
        SDVariable rAll = taR.stack(s1Out[2]);
        SDVariable uAll = taU.stack(s1Out[3]);
        SDVariable cAll = taC.stack(s1Out[4]);
        SDVariable hPrevAll = taHPrev.stack(s1Out[5]);

        // ---- Sweep 2: backward through time, materializing only the masked seed g ----
        TensorArray taG = sd.tensorArray(dtype);
        SDVariable lastIdx = T.sub(1);
        SDVariable[] s2Out = sd.whileLoop(
                new SDVariable[]{lastIdx, zeroH, taG.getVar()},
                (s, vars) -> vars[0].gt(negOne),
                (s, vars) -> {
                    SDVariable t = vars[0], carried = vars[1];
                    SDVariable xt = x.get(SDIndex.point(t), SDIndex.all(), SDIndex.all());
                    SDVariable r = rAll.get(SDIndex.point(t), SDIndex.all(), SDIndex.all());
                    SDVariable u = uAll.get(SDIndex.point(t), SDIndex.all(), SDIndex.all());
                    SDVariable c = cAll.get(SDIndex.point(t), SDIndex.all(), SDIndex.all());
                    SDVariable hPrev = hPrevAll.get(SDIndex.point(t), SDIndex.all(), SDIndex.all());
                    SDVariable gT = dLdh.get(SDIndex.point(t), SDIndex.all(), SDIndex.all());
                    SDVariable gTTotal = gT.add(carried);
                    SDVariable mask = seqLenMaskDyn(s, seqLenFloat, t, T, false, dtype);
                    SDVariable gTMasked = mask == null ? gTTotal : mask.mul(gTTotal);
                    SDVariable zero = s.zerosLike(r);
                    GruLayerBackward bw = gruLayerBackward(s, xt, hPrev, r, u, c, Wx, Wh, bRc, linearBeforeReset,
                            gTMasked, zero, zero, zero);
                    SDVariable newCarried = mask == null ? bw.dHLast : bw.dHLast.add(mask.rsub(1.0).mul(carried));
                    return new SDVariable[]{t.sub(1), newCarried,
                            new TensorArrayWrite(s, new SDVariable[]{taG.getVar(), t, gTMasked, vars[2]}).outputVariable()};
                });
        SDVariable gAll = taG.stack(s2Out[2]);

        // ---- Sweep 3: differentiate sweep 2's formula forward, t=0..T-1, threading VG ----
        TensorArray taVx = sd.tensorArray(dtype), taVh = sd.tensorArray(dtype), taDLdh = sd.tensorArray(dtype);
        SDVariable zeroWx = Wx.mul(0.0), zeroWh = Wh.mul(0.0), zeroB = b.mul(0.0);
        SDVariable zeroBRc = hasBRc ? bRc.mul(0.0) : null;
        SDVariable[] s3Init = hasBRc
                ? new SDVariable[]{zeroIdx, Uh0, zeroWx, zeroWh, zeroB, zeroBRc, taVx.getVar(), taVh.getVar(), taDLdh.getVar()}
                : new SDVariable[]{zeroIdx, Uh0, zeroWx, zeroWh, zeroB, taVx.getVar(), taVh.getVar(), taDLdh.getVar()};
        SDVariable[] s3Out = sd.whileLoop(s3Init,
                (s, vars) -> vars[0].lt(T),
                (s, vars) -> {
                    SDVariable t = vars[0], uhT = vars[1];
                    int idx = 2;
                    SDVariable VWxAcc = vars[idx++], VWhAcc = vars[idx++], VbAcc = vars[idx++];
                    SDVariable VbRcAcc = hasBRc ? vars[idx++] : null;
                    SDVariable taVxFlow = vars[idx++], taVhFlow = vars[idx++], taDLdhFlow = vars[idx];

                    SDVariable xt = x.get(SDIndex.point(t), SDIndex.all(), SDIndex.all());
                    SDVariable r = rAll.get(SDIndex.point(t), SDIndex.all(), SDIndex.all());
                    SDVariable u = uAll.get(SDIndex.point(t), SDIndex.all(), SDIndex.all());
                    SDVariable c = cAll.get(SDIndex.point(t), SDIndex.all(), SDIndex.all());
                    SDVariable hPrev = hPrevAll.get(SDIndex.point(t), SDIndex.all(), SDIndex.all());
                    SDVariable gT = gAll.get(SDIndex.point(t), SDIndex.all(), SDIndex.all());
                    SDVariable zero = s.zerosLike(r);
                    GruLayerBackward bw = gruLayerBackward(s, xt, hPrev, r, u, c, Wx, Wh, bRc, linearBeforeReset,
                            gT, zero, zero, zero);
                    SDVariable uxT = Ux.get(SDIndex.point(t), SDIndex.all(), SDIndex.all());
                    GruLayerBackwardGrad g3 = gruLayerBackwardGrad(s, xt, hPrev, r, u, c, Wx, Wh, gT, hasBRc,
                            linearBeforeReset, bw, uxT, uhT, UWx, UWh, Ub, UbRc);
                    SDVariable mask = seqLenMaskDyn(s, seqLenFloat, t, T, false, dtype);
                    SDVariable gSeed = mask == null ? g3.VG : mask.mul(g3.VG).add(mask.rsub(1.0).mul(uhT));

                    SDVariable[] next = new SDVariable[hasBRc ? 9 : 8];
                    next[0] = t.add(1);
                    next[1] = gSeed;
                    next[2] = VWxAcc.add(g3.VWx);
                    next[3] = VWhAcc.add(g3.VWh);
                    next[4] = VbAcc.add(g3.Vb);
                    int o = 5;
                    if (hasBRc) next[o++] = VbRcAcc.add(g3.VbRc);
                    next[o++] = new TensorArrayWrite(s, new SDVariable[]{taVx.getVar(), t, g3.Vx, taVxFlow}).outputVariable();
                    next[o++] = new TensorArrayWrite(s, new SDVariable[]{taVh.getVar(), t, g3.Vh, taVhFlow}).outputVariable();
                    next[o] = new TensorArrayWrite(s, new SDVariable[]{taDLdh.getVar(), t, gSeed, taDLdhFlow}).outputVariable();
                    return next;
                });
        int si = 2;
        SDVariable VWxTotal = s3Out[si++], VWhTotal = s3Out[si++], VbTotal = s3Out[si++];
        SDVariable VbRcTotal = hasBRc ? s3Out[si++] : null;
        SDVariable Vx3All = taVx.stack(s3Out[si++]);
        SDVariable Vh3All = taVh.stack(s3Out[si++]);
        SDVariable dLdhAll = taDLdh.stack(s3Out[si]);

        // ---- Sweep 4: propagate Vr/Vu/Vc back through sweep 1's own backward, t=T-1..0 ----
        TensorArray taDX = sd.tensorArray(dtype);
        SDVariable[] s4Init = hasBRc
                ? new SDVariable[]{lastIdx, zeroH, VWxTotal, VWhTotal, VbTotal, VbRcTotal, taDX.getVar()}
                : new SDVariable[]{lastIdx, zeroH, VWxTotal, VWhTotal, VbTotal, taDX.getVar()};
        SDVariable[] s4Out = sd.whileLoop(s4Init,
                (s, vars) -> vars[0].gt(negOne),
                (s, vars) -> {
                    SDVariable t = vars[0], carry4 = vars[1];
                    int idx = 2;
                    SDVariable dWxAcc = vars[idx++], dWhAcc = vars[idx++], dBAcc = vars[idx++];
                    SDVariable dBRcAcc = hasBRc ? vars[idx++] : null;
                    SDVariable taDXFlow = vars[idx];

                    SDVariable xt = x.get(SDIndex.point(t), SDIndex.all(), SDIndex.all());
                    SDVariable r = rAll.get(SDIndex.point(t), SDIndex.all(), SDIndex.all());
                    SDVariable u = uAll.get(SDIndex.point(t), SDIndex.all(), SDIndex.all());
                    SDVariable c = cAll.get(SDIndex.point(t), SDIndex.all(), SDIndex.all());
                    SDVariable hPrev = hPrevAll.get(SDIndex.point(t), SDIndex.all(), SDIndex.all());
                    SDVariable mask = seqLenMaskDyn(s, seqLenFloat, t, T, false, dtype);
                    SDVariable dHForSweep4 = mask == null ? carry4 : mask.mul(carry4);
                    SDVariable zero = s.zerosLike(r);
                    GruLayerBackward g4 = gruLayerBackward(s, xt, hPrev, r, u, c, Wx, Wh, bRc, linearBeforeReset,
                            dHForSweep4, zero, zero, zero);
                    SDVariable vxT = Vx3All.get(SDIndex.point(t), SDIndex.all(), SDIndex.all());
                    SDVariable vhT = Vh3All.get(SDIndex.point(t), SDIndex.all(), SDIndex.all());

                    SDVariable dXt = vxT.add(g4.dX);
                    SDVariable bypass = mask == null ? s.zerosLike(carry4) : mask.rsub(1.0).mul(carry4);
                    SDVariable newCarry4 = vhT.add(g4.dHLast).add(bypass);

                    SDVariable[] next = new SDVariable[hasBRc ? 7 : 6];
                    next[0] = t.sub(1);
                    next[1] = newCarry4;
                    next[2] = dWxAcc.add(g4.dWx);
                    next[3] = dWhAcc.add(g4.dWh);
                    next[4] = dBAcc.add(g4.dB);
                    int o = 5;
                    if (hasBRc) next[o++] = dBRcAcc.add(g4.dBRc);
                    next[o] = new TensorArrayWrite(s, new SDVariable[]{taDX.getVar(), t, dXt, taDXFlow}).outputVariable();
                    return next;
                });
        int si4 = 2;
        SDVariable dWxTotal = s4Out[si4++], dWhTotal = s4Out[si4++], dBTotal = s4Out[si4++];
        SDVariable dBRcTotal = hasBRc ? s4Out[si4++] : null;
        SDVariable dX = taDX.stack(s4Out[si4]);
        SDVariable dHITotal = s4Out[1];

        return new GruBpDynamicResult(dX, dHITotal, dWxTotal, dWhTotal, dBTotal, dBRcTotal, dLdhAll);
    }

    // =========================================================================================
    // LSTM - block cell (LSTMBlockCell.java / LSTMBlock.java, native op "lstmBlockCell")
    // =========================================================================================

    public static final class LstmBlockForward {
        public final SDVariable i, c, f, o, z, h, y;
        final SDVariable cRaw;

        LstmBlockForward(SDVariable i, SDVariable c, SDVariable f, SDVariable o, SDVariable z, SDVariable h,
                          SDVariable y, SDVariable cRaw) {
            this.i = i;
            this.c = c;
            this.f = f;
            this.o = o;
            this.z = z;
            this.h = h;
            this.y = y;
            this.cRaw = cRaw;
        }
    }

    /**
     * Matches helpers::lstmBlockCell, libnd4j/include/ops/declarable/helpers/cpu/lstm.cpp's lstmBlockCell body.
     * Gate order along the 4*nOut axis of W/b is [input, block-input, forget, output] (not the
     * [i,f,z,o] TF doc comment - the actual slicing is i,z,f,o). Peephole adds cLast-weighted terms
     * to the input/forget pre-activations and (using the post-clip cell state) to the output
     * pre-activation. The cell state is clipped (if clippingCellValue&gt;0) before both {@code h}
     * and the output-gate peephole term use it; the pre-clip {@code h} that native computes in its
     * fused fast path is dead (immediately overwritten), so it is not reproduced here.
     */
    public static LstmBlockForward lstmBlockForward(SameDiff sd, SDVariable x, SDVariable cLast, SDVariable yLast,
                                                      SDVariable W, SDVariable Wci, SDVariable Wcf, SDVariable Wco,
                                                      SDVariable b, boolean peephole, double forgetBias,
                                                      double clippingCellValue) {
        // Equal 4-way split (i,z,f,o quarters) needs no size value - sd.split's num_split is a
        // compile-time constant, so W may be ARRAY-typed.
        SDVariable xh = sd.concat(1, x, yLast);
        SDVariable m = xh.mmul(W).add(b);
        SDVariable[] mSplit = sd.split(m, 4, 1);
        SDVariable zi = mSplit[0];
        SDVariable zz = mSplit[1];
        SDVariable zf = mSplit[2];
        SDVariable zo0 = mSplit[3];

        SDVariable zi1 = peephole ? zi.add(cLast.mul(Wci)) : zi;
        SDVariable zf1 = peephole ? zf.add(cLast.mul(Wcf)) : zf;
        SDVariable zf2 = forgetBias != 0.0 ? zf1.add(forgetBias) : zf1;

        SDVariable z = sd.math().tanh(zz);
        SDVariable i = sd.nn().sigmoid(zi1);
        SDVariable f = sd.nn().sigmoid(zf2);

        SDVariable cRaw = z.mul(i).add(f.mul(cLast));
        SDVariable c = clippingCellValue > 0.0 ? sd.math().clipByValue(cRaw, -clippingCellValue, clippingCellValue) : cRaw;

        SDVariable zo1 = peephole ? zo0.add(c.mul(Wco)) : zo0;
        SDVariable o = sd.nn().sigmoid(zo1);
        SDVariable h = sd.math().tanh(c);
        SDVariable y = o.mul(h);
        return new LstmBlockForward(i, c, f, o, z, h, y, cRaw);
    }

    public static final class LstmBlockBackward {
        public final SDVariable dX, dCLast, dYLast, dW, dWci, dWcf, dWco, dB;

        LstmBlockBackward(SDVariable dX, SDVariable dCLast, SDVariable dYLast, SDVariable dW, SDVariable dWci,
                           SDVariable dWcf, SDVariable dWco, SDVariable dB) {
            this.dX = dX;
            this.dCLast = dCLast;
            this.dYLast = dYLast;
            this.dW = dW;
            this.dWci = dWci;
            this.dWcf = dWcf;
            this.dWco = dWco;
            this.dB = dB;
        }
    }

    /**
     * Hand-derived first-order gradient of {@link #lstmBlockForward} (no native backward exists to
     * crib from) given upstream gradients on all seven outputs, in output order (i,c,f,o,z,h,y).
     * The clip's gradient mask matches {@link org.nd4j.linalg.api.ops.impl.transforms.clip.ClipByValue#doDiff}
     * exactly (1 strictly inside the clip range, 0 outside - the clip is a no-op pass-through when
     * {@code clippingCellValue<=0}, matching the forward's own convention).
     */
    public static LstmBlockBackward lstmBlockBackward(SameDiff sd, SDVariable x, SDVariable cLast, SDVariable yLast,
                                                        SDVariable W, SDVariable Wci, SDVariable Wcf, SDVariable Wco,
                                                        LstmBlockForward fwd, boolean peephole, double clippingCellValue,
                                                        SDVariable dI, SDVariable dC, SDVariable dF, SDVariable dO,
                                                        SDVariable dZ, SDVariable dH, SDVariable dY) {
        SDVariable i = fwd.i, c = fwd.c, f = fwd.f, o = fwd.o, z = fwd.z, h = fwd.h;

        SDVariable adjO = dO.add(dY.mul(h));
        SDVariable adjH = dH.add(dY.mul(o));
        SDVariable adjCFromH = adjH.mul(h.mul(h).rsub(1.0));
        SDVariable adjZo1 = adjO.mul(o).mul(o.rsub(1.0));

        SDVariable adjC = dC.add(adjCFromH);
        SDVariable adjWco = null;
        if (peephole) {
            adjC = adjC.add(adjZo1.mul(Wco));
            adjWco = sumBatch(adjZo1.mul(c));
        }

        SDVariable adjCRaw;
        if (clippingCellValue > 0.0) {
            SDVariable mask = sd.gt(fwd.cRaw, -clippingCellValue).castTo(fwd.cRaw.dataType())
                    .mul(sd.lt(fwd.cRaw, clippingCellValue).castTo(fwd.cRaw.dataType()));
            adjCRaw = adjC.mul(mask);
        } else {
            adjCRaw = adjC;
        }

        SDVariable adjZFromCRaw = adjCRaw.mul(i);
        SDVariable adjIFromCRaw = adjCRaw.mul(z);
        SDVariable adjFFromCRaw = adjCRaw.mul(cLast);
        SDVariable adjCLast = adjCRaw.mul(f);

        SDVariable adjZTotal = dZ.add(adjZFromCRaw);
        SDVariable adjITotal = dI.add(adjIFromCRaw);
        SDVariable adjFTotal = dF.add(adjFFromCRaw);

        SDVariable adjZf2 = adjFTotal.mul(f).mul(f.rsub(1.0));
        SDVariable adjZi1 = adjITotal.mul(i).mul(i.rsub(1.0));
        SDVariable adjZz = adjZTotal.mul(z.mul(z).rsub(1.0));

        SDVariable adjZf1 = adjZf2;
        SDVariable adjZi = adjZi1;
        SDVariable adjWci = null, adjWcf = null;
        if (peephole) {
            adjCLast = adjCLast.add(adjZf1.mul(Wcf)).add(adjZi.mul(Wci));
            adjWcf = sumBatch(adjZf1.mul(cLast));
            adjWci = sumBatch(adjZi.mul(cLast));
        }
        SDVariable adjM = sd.concat(1, adjZi, adjZz, adjZf1, adjZo1);
        SDVariable adjXh = mmulNT(sd, adjM, W);
        SDVariable adjW = mmulTN(sd, sd.concat(1, x, yLast), adjM);
        SDVariable adjB = sumBatchKeep(adjM);

        // Unequal split (nIn != nOut in general) - nOut read from the gate i's own graph
        // shape (sizeAt), which is already [bS,nOut], avoiding a W-width/4 division that
        // would risk promoting the integer size to a floating dtype; nIn comes from W's
        // graph shape. Neither read is x/cLast-derived, so this works even when W or the
        // gate tensors are ARRAY-typed.
        SDVariable nOutV = sd.sizeAt(i, 1);
        SDVariable nInV = sd.sizeAt(W, 0).sub(nOutV);
        SDVariable zeroIdx = sd.constant(0).castTo(nInV.dataType());
        SDVariable adjX = colsDyn(sd, adjXh, zeroIdx, nInV);
        SDVariable adjYLast = colsDyn(sd, adjXh, nInV, nInV.add(nOutV));
        return new LstmBlockBackward(adjX, adjCLast, adjYLast, adjW, adjWci, adjWcf, adjWco, adjB);
    }

    // =========================================================================================
    // SRU - simple recurrent unit (SRUBp.java / SRU.java / SRUCell.java, native op "sru"/"sru_bp")
    // =========================================================================================

    /**
     * Matches helpers::sruCell / sruTimeLoop, libnd4j/include/ops/declarable/helpers/cpu/sru.cpp,
     * and the pre-loop setup of the sru_bp CUSTOM_OP_IMPL,
     * libnd4j/include/ops/declarable/generic/nn/recurrent/sru.cpp. {@code w} is the combined
     * [3*K, K] weight (gate order along the 3K axis: block-input z, forget f, reset r); {@code b}
     * is the combined [2*K] bias (order: bf, br - the block-input has no bias). Only {@code c}
     * (not {@code h}) is carried to the next timestep.
     */
    public static final class SruForward {
        public final SDVariable x, c0, Wz, Wf, Wr, z, f, r, c, gc, h;

        SruForward(SDVariable x, SDVariable c0, SDVariable Wz, SDVariable Wf, SDVariable Wr, SDVariable z,
                    SDVariable f, SDVariable r, SDVariable c, SDVariable gc, SDVariable h) {
            this.x = x;
            this.c0 = c0;
            this.Wz = Wz;
            this.Wf = Wf;
            this.Wr = Wr;
            this.z = z;
            this.f = f;
            this.r = r;
            this.c = c;
            this.gc = gc;
            this.h = h;
        }
    }

    public static SruForward sruForward(SameDiff sd, SDVariable x, SDVariable c0, SDVariable Wz, SDVariable Wf,
                                          SDVariable Wr, SDVariable bf, SDVariable br) {
        SDVariable z = mmulNT(sd, x, Wz);
        SDVariable zf = mmulNT(sd, x, Wf).add(bf);
        SDVariable zr = mmulNT(sd, x, Wr).add(br);
        SDVariable f = sd.nn().sigmoid(zf);
        SDVariable r = sd.nn().sigmoid(zr);
        SDVariable c = f.mul(c0).add(f.rsub(1.0).mul(z));
        SDVariable gc = sd.math().tanh(c);
        SDVariable h = r.mul(gc).add(r.rsub(1.0).mul(x));
        return new SruForward(x, c0, Wz, Wf, Wr, z, f, r, c, gc, h);
    }

    /**
     * First-order backward of {@link #sruForward}, matching the per-step body of sru_bp's reverse
     * time loop (same file, the loop computing gradBRt/gradBFt/gradHXt/gradUZt/gradUFt/gradURt and
     * carrying gradCtRunning). Takes the two real upstream channels (dH on the h output, dC on the
     * c output - the latter already including whatever was carried from timestep t+1) and returns
     * the gradient with respect to every {@link #sruForward} input.
     */
    public static final class SruBackward {
        public final SDVariable dX, dC0, dWz, dWf, dWr, dBf, dBr;
        final SDVariable dH, dC, dCTotal, dR, dF, dZ, dZf, dZr, oneMinusF, oneMinusR, oneMinusGc2;

        SruBackward(SDVariable dX, SDVariable dC0, SDVariable dWz, SDVariable dWf, SDVariable dWr, SDVariable dBf,
                    SDVariable dBr, SDVariable dH, SDVariable dC, SDVariable dCTotal, SDVariable dR, SDVariable dF,
                    SDVariable dZ, SDVariable dZf, SDVariable dZr, SDVariable oneMinusF, SDVariable oneMinusR,
                    SDVariable oneMinusGc2) {
            this.dX = dX;
            this.dC0 = dC0;
            this.dWz = dWz;
            this.dWf = dWf;
            this.dWr = dWr;
            this.dBf = dBf;
            this.dBr = dBr;
            this.dH = dH;
            this.dC = dC;
            this.dCTotal = dCTotal;
            this.dR = dR;
            this.dF = dF;
            this.dZ = dZ;
            this.dZf = dZf;
            this.dZr = dZr;
            this.oneMinusF = oneMinusF;
            this.oneMinusR = oneMinusR;
            this.oneMinusGc2 = oneMinusGc2;
        }
    }

    public static SruBackward sruBackward(SameDiff sd, SruForward fwd, SDVariable dH, SDVariable dC) {
        SDVariable x = fwd.x, c0 = fwd.c0, z = fwd.z, f = fwd.f, r = fwd.r, gc = fwd.gc;
        SDVariable oneMinusF = f.rsub(1.0);
        SDVariable oneMinusR = r.rsub(1.0);
        SDVariable oneMinusGc2 = gc.mul(gc).rsub(1.0);

        SDVariable dCfromH = dH.mul(r).mul(oneMinusGc2);
        SDVariable dCTotal = dCfromH.add(dC);
        SDVariable dR = dH.mul(gc.sub(x));
        SDVariable dZr = dR.mul(r).mul(oneMinusR);
        SDVariable dF = dCTotal.mul(c0.sub(z));
        SDVariable dZf = dF.mul(f).mul(oneMinusF);
        SDVariable dZ = dCTotal.mul(oneMinusF);
        SDVariable dXDirect = dH.mul(oneMinusR);
        SDVariable dX = dXDirect.add(dZ.mmul(fwd.Wz)).add(dZf.mmul(fwd.Wf)).add(dZr.mmul(fwd.Wr));
        SDVariable dWz = mmulTN(sd, dZ, x);
        SDVariable dWf = mmulTN(sd, dZf, x);
        SDVariable dWr = mmulTN(sd, dZr, x);
        SDVariable dBf = sumBatch(dZf);
        SDVariable dBr = sumBatch(dZr);
        SDVariable dC0 = dCTotal.mul(f);
        return new SruBackward(dX, dC0, dWz, dWf, dWr, dBf, dBr, dH, dC, dCTotal, dR, dF, dZ, dZf, dZr, oneMinusF,
                oneMinusR, oneMinusGc2);
    }

    /**
     * Vx/Vc0/VW/Vb/VdH/VdC are the complete second-order sensitivities on {@link SRUBp}'s own
     * (x, c0, w=concat(Wz,Wf,Wr), b=concat(bf,br), inGradH, inGradCt) inputs arising from this
     * single timestep's combined {@link #sruForward} + {@link #sruBackward} computation - the
     * reverse pass walks all the way through both methods, so Vx/VW already include the
     * contribution that flows through f/r/z back into x. Vc0 is complete only with respect to
     * THIS call's own c0 argument; since c0 is itself the previous timestep's own
     * {@link #sruForward} "c" output, {@link SRUBp#doDiff}'s outer time loop still has to push Vc0
     * further back through that equality - by calling {@link #sruBackward} once more at the
     * previous timestep with dC=Vc0 (added to that step's own carry) and dH=0 ("sweep 4").
     */
    public static final class SruBackwardGrad {
        public final SDVariable Vx, Vc0, VW, Vb, VdH, VdC;

        SruBackwardGrad(SDVariable Vx, SDVariable Vc0, SDVariable VW, SDVariable Vb, SDVariable VdH,
                         SDVariable VdC) {
            this.Vx = Vx;
            this.Vc0 = Vc0;
            this.VW = VW;
            this.Vb = Vb;
            this.VdH = VdH;
            this.VdC = VdC;
        }
    }

    /**
     * Second-order gradient: the gradient of {@link #sruForward} immediately followed by
     * {@link #sruBackward} (i.e. of {@link SRUBp}'s own value, recomputing f/r/c from scratch
     * exactly as the native {@code sru_bp} kernel does) with respect to SRUBp's own inputs
     * (x, c0, w, b, dH, dC), given upstream sensitivities Ux/Uc0/UW/Ub on its four outputs
     * (gradX, gradInit, gradW, gradB). Derived by hand-walking every elementary step of both
     * methods in reverse; used inside {@link SRUBp#doDiff}.
     */
    public static SruBackwardGrad sruBackwardGrad(SameDiff sd, SruForward fwd, SruBackward bw, SDVariable Ux,
                                                    SDVariable Uc0, SDVariable UWz, SDVariable UWf, SDVariable UWr,
                                                    SDVariable Ubf, SDVariable Ubr) {
        SDVariable x = fwd.x, c0 = fwd.c0, z = fwd.z, f = fwd.f, r = fwd.r, gc = fwd.gc;
        SDVariable Wz = fwd.Wz, Wf = fwd.Wf, Wr = fwd.Wr;
        SDVariable dH = bw.dH, dC = bw.dC, dCTotal = bw.dCTotal, dR = bw.dR, dF = bw.dF;
        SDVariable dZ = bw.dZ, dZf = bw.dZf, dZr = bw.dZr;
        SDVariable oneMinusF = bw.oneMinusF, oneMinusR = bw.oneMinusR, oneMinusGc2 = bw.oneMinusGc2;

        // B13: dC0 = dCTotal*f.
        SDVariable adjDCTotal0 = Uc0.mul(f);
        SDVariable adjF0 = Uc0.mul(dCTotal);

        // B11/B12: dWz/dWf/dWr=mmulTN(dZ*,x), dBf/dBr=sumBatch(dZf/dZr).
        SDVariable adjDZ = mmulNT(sd, x, UWz);
        SDVariable adjDZf = mmulNT(sd, x, UWf).add(Ubf);
        SDVariable adjDZr = mmulNT(sd, x, UWr).add(Ubr);
        SDVariable adjX = dZ.mmul(UWz).add(dZf.mmul(UWf)).add(dZr.mmul(UWr));

        // B10: dX = dH*(1-r) + dZ.mmul(Wz) + dZf.mmul(Wf) + dZr.mmul(Wr).
        SDVariable adjDXDirect = Ux;
        adjDZ = adjDZ.add(mmulNT(sd, Ux, Wz));
        adjDZf = adjDZf.add(mmulNT(sd, Ux, Wf));
        adjDZr = adjDZr.add(mmulNT(sd, Ux, Wr));
        SDVariable adjWz = mmulTN(sd, dZ, Ux);
        SDVariable adjWf = mmulTN(sd, dZf, Ux);
        SDVariable adjWr = mmulTN(sd, dZr, Ux);

        // B9: dXDirect = dH*(1-r).
        SDVariable adjDH = adjDXDirect.mul(oneMinusR);
        SDVariable adjR = adjDXDirect.mul(dH).mul(-1.0);

        // B8: dZ = dCTotal*(1-f).
        SDVariable adjDCTotal = adjDZ.mul(oneMinusF).add(adjDCTotal0);
        SDVariable adjF = adjDZ.mul(dCTotal).mul(-1.0).add(adjF0);

        // B7: dZf = dF*f*(1-f).
        SDVariable adjDF = adjDZf.mul(f).mul(oneMinusF);
        adjF = adjF.add(adjDZf.mul(dF).mul(oneMinusF)).add(adjDZf.mul(dF).mul(f).mul(-1.0));

        // B6: dF = dCTotal*(c0-z).
        adjDCTotal = adjDCTotal.add(adjDF.mul(c0.sub(z)));
        SDVariable adjC0 = adjDF.mul(dCTotal);
        SDVariable adjZ = adjDF.mul(dCTotal).mul(-1.0);

        // B5: dZr = dR*r*(1-r).
        SDVariable adjDR = adjDZr.mul(r).mul(oneMinusR);
        adjR = adjR.add(adjDZr.mul(dR).mul(oneMinusR)).add(adjDZr.mul(dR).mul(r).mul(-1.0));

        // B4: dR = dH*(gc-x).
        adjDH = adjDH.add(adjDR.mul(gc.sub(x)));
        SDVariable adjGc = adjDR.mul(dH);
        adjX = adjX.add(adjDR.mul(dH).mul(-1.0));

        // B3: dCTotal = dCfromH + dC.
        SDVariable adjDCfromH = adjDCTotal;
        SDVariable adjDC = adjDCTotal;

        // B2: dCfromH = dH*r*(1-gc^2).
        adjDH = adjDH.add(adjDCfromH.mul(r).mul(oneMinusGc2));
        adjR = adjR.add(adjDCfromH.mul(dH).mul(oneMinusGc2));
        adjGc = adjGc.add(adjDCfromH.mul(dH).mul(r).mul(gc).mul(-2.0));

        // F7: gc = tanh(c).
        SDVariable adjC = adjGc.mul(oneMinusGc2);

        // F6: c = f*c0 + (1-f)*z.
        adjF = adjF.add(adjC.mul(c0.sub(z)));
        adjC0 = adjC0.add(adjC.mul(f));
        adjZ = adjZ.add(adjC.mul(oneMinusF));

        // F5/F4: r = sigmoid(zr), f = sigmoid(zf).
        SDVariable adjZrSweep1 = adjR.mul(r).mul(oneMinusR);
        SDVariable adjZfSweep1 = adjF.mul(f).mul(oneMinusF);

        // F3: zr = mmulNT(x,Wr)+br.
        adjX = adjX.add(adjZrSweep1.mmul(Wr));
        SDVariable adjWrSweep1 = mmulTN(sd, adjZrSweep1, x);
        SDVariable adjBr = sumBatch(adjZrSweep1);

        // F2: zf = mmulNT(x,Wf)+bf.
        adjX = adjX.add(adjZfSweep1.mmul(Wf));
        SDVariable adjWfSweep1 = mmulTN(sd, adjZfSweep1, x);
        SDVariable adjBf = sumBatch(adjZfSweep1);

        // F1: z = mmulNT(x,Wz).
        adjX = adjX.add(adjZ.mmul(Wz));
        SDVariable adjWzSweep1 = mmulTN(sd, adjZ, x);

        SDVariable VW = sd.concat(0, adjWz.add(adjWzSweep1), adjWf.add(adjWfSweep1), adjWr.add(adjWrSweep1));
        SDVariable Vb = sd.concat(0, adjBf, adjBr);
        return new SruBackwardGrad(adjX, adjC0, VW, Vb, adjDH, adjDC);
    }

    // =========================================================================================
    // LSTM - block cell, dynamic T (same rationale as the GRU dynamic-T section above)
    // =========================================================================================

    /** Dynamic-T {@code LSTMBlock} first-order doDiff result - the same eight gradients the tail
     * of the static {@link LSTMBlock#doDiff} assembles. */
    public static final class LstmBlockDynamicResult {
        public final SDVariable dX, dCLast, dYLast, dW, dWci, dWcf, dWco, dB;

        LstmBlockDynamicResult(SDVariable dX, SDVariable dCLast, SDVariable dYLast, SDVariable dW,
                                SDVariable dWci, SDVariable dWcf, SDVariable dWco, SDVariable dB) {
            this.dX = dX;
            this.dCLast = dCLast;
            this.dYLast = dYLast;
            this.dW = dW;
            this.dWci = dWci;
            this.dWcf = dWcf;
            this.dWco = dWco;
            this.dB = dB;
        }
    }

    /**
     * Dynamic-T counterpart of {@code LSTMBlock#doDiff}: the same two-sweep construction (forward
     * reconstruction, one backward-through-time pass - there is no second-order differentiation
     * here, unlike the GRU/LSTM-layer/SRU Bp ops), via {@link SameDiff#whileLoop} instead of a
     * Java for-loop. See {@link #gruBpDynamicSecondOrder}'s doc for the general write-then-stack
     * TensorArray pattern this reuses. Sweep 1 materializes everything {@code lstmBlockBackward}
     * needs back at a matching timestep (i/c/f/o/z/h/cRaw plus the fed-in cPrev/yPrev); sweep 2
     * has no later sweep to feed, so its own per-step dX goes straight into the one TensorArray
     * the final result needs, and dW/dWci/dWcf/dWco/dB/dCLast/dYLast are ordinary loop-carried
     * accumulators. {@code maxTSLengthFloat} masks sweep 2's seven incoming per-step gradients
     * exactly as the static path's doc explains (zeroing them is sufficient by itself - no
     * separate masking is needed in sweep 1's reconstruction).
     */
    public static LstmBlockDynamicResult lstmBlockDynamicBackward(SameDiff sd, SDVariable xTns, SDVariable cLast,
            SDVariable yLast, SDVariable W, SDVariable Wci, SDVariable Wcf, SDVariable Wco, SDVariable b,
            boolean peephole, double forgetBias, double clippingCellValue, SDVariable maxTSLengthFloat,
            SDVariable dISeq, SDVariable dCSeq, SDVariable dFSeq, SDVariable dOSeq, SDVariable dZSeq,
            SDVariable dHSeq, SDVariable dYSeq, DataType dtype) {

        SDVariable T = sd.sizeAt(xTns, 0);
        SDVariable zeroIdx = sd.constant(0);
        SDVariable negOne = sd.constant(-1);
        SDVariable zeroState = cLast.mul(0.0);

        // ---- Sweep 1: forward recurrence ----
        TensorArray taI = sd.tensorArray(dtype), taC = sd.tensorArray(dtype), taF = sd.tensorArray(dtype),
                taO = sd.tensorArray(dtype), taZ = sd.tensorArray(dtype), taH = sd.tensorArray(dtype),
                taCRaw = sd.tensorArray(dtype), taCPrev = sd.tensorArray(dtype), taYPrev = sd.tensorArray(dtype);
        SDVariable[] s1Out = sd.whileLoop(
                new SDVariable[]{zeroIdx, cLast, yLast, taI.getVar(), taC.getVar(), taF.getVar(), taO.getVar(),
                        taZ.getVar(), taH.getVar(), taCRaw.getVar(), taCPrev.getVar(), taYPrev.getVar()},
                (s, vars) -> vars[0].lt(T),
                (s, vars) -> {
                    SDVariable t = vars[0], cPrev = vars[1], yPrev = vars[2];
                    SDVariable xt = xTns.get(SDIndex.point(t), SDIndex.all(), SDIndex.all());
                    LstmBlockForward fwd = lstmBlockForward(s, xt, cPrev, yPrev, W, Wci, Wcf, Wco, b, peephole,
                            forgetBias, clippingCellValue);
                    return new SDVariable[]{t.add(1), fwd.c, fwd.y,
                            new TensorArrayWrite(s, new SDVariable[]{taI.getVar(), t, fwd.i, vars[3]}).outputVariable(),
                            new TensorArrayWrite(s, new SDVariable[]{taC.getVar(), t, fwd.c, vars[4]}).outputVariable(),
                            new TensorArrayWrite(s, new SDVariable[]{taF.getVar(), t, fwd.f, vars[5]}).outputVariable(),
                            new TensorArrayWrite(s, new SDVariable[]{taO.getVar(), t, fwd.o, vars[6]}).outputVariable(),
                            new TensorArrayWrite(s, new SDVariable[]{taZ.getVar(), t, fwd.z, vars[7]}).outputVariable(),
                            new TensorArrayWrite(s, new SDVariable[]{taH.getVar(), t, fwd.h, vars[8]}).outputVariable(),
                            new TensorArrayWrite(s, new SDVariable[]{taCRaw.getVar(), t, fwd.cRaw, vars[9]}).outputVariable(),
                            new TensorArrayWrite(s, new SDVariable[]{taCPrev.getVar(), t, cPrev, vars[10]}).outputVariable(),
                            new TensorArrayWrite(s, new SDVariable[]{taYPrev.getVar(), t, yPrev, vars[11]}).outputVariable()};
                });
        SDVariable iAll = taI.stack(s1Out[3]);
        SDVariable cAll = taC.stack(s1Out[4]);
        SDVariable fAll = taF.stack(s1Out[5]);
        SDVariable oAll = taO.stack(s1Out[6]);
        SDVariable zAll = taZ.stack(s1Out[7]);
        SDVariable hAll = taH.stack(s1Out[8]);
        SDVariable cRawAll = taCRaw.stack(s1Out[9]);
        SDVariable cPrevAll = taCPrev.stack(s1Out[10]);
        SDVariable yPrevAll = taYPrev.stack(s1Out[11]);

        // ---- Sweep 2: backward through time ----
        TensorArray taDX = sd.tensorArray(dtype);
        SDVariable zeroW = W.mul(0.0), zeroWci = Wci.mul(0.0), zeroWcf = Wcf.mul(0.0), zeroWco = Wco.mul(0.0),
                zeroB = b.mul(0.0);
        SDVariable lastIdx = T.sub(1);
        SDVariable[] s2Out = sd.whileLoop(
                new SDVariable[]{lastIdx, zeroState, zeroState, zeroW, zeroWci, zeroWcf, zeroWco, zeroB, taDX.getVar()},
                (s, vars) -> vars[0].gt(negOne),
                (s, vars) -> {
                    SDVariable t = vars[0], carriedDCLast = vars[1], carriedDYLast = vars[2];
                    SDVariable dWAcc = vars[3], dWciAcc = vars[4], dWcfAcc = vars[5], dWcoAcc = vars[6], dBAcc = vars[7];
                    SDVariable taDXFlow = vars[8];

                    SDVariable stepMask = s.gt(maxTSLengthFloat, t.castTo(dtype)).castTo(dtype);
                    SDVariable dIT = dISeq.get(SDIndex.point(t), SDIndex.all(), SDIndex.all()).mul(stepMask);
                    SDVariable dCT = dCSeq.get(SDIndex.point(t), SDIndex.all(), SDIndex.all()).mul(stepMask)
                            .add(carriedDCLast);
                    SDVariable dFT = dFSeq.get(SDIndex.point(t), SDIndex.all(), SDIndex.all()).mul(stepMask);
                    SDVariable dOT = dOSeq.get(SDIndex.point(t), SDIndex.all(), SDIndex.all()).mul(stepMask);
                    SDVariable dZT = dZSeq.get(SDIndex.point(t), SDIndex.all(), SDIndex.all()).mul(stepMask);
                    SDVariable dHT = dHSeq.get(SDIndex.point(t), SDIndex.all(), SDIndex.all()).mul(stepMask);
                    SDVariable dYT = dYSeq.get(SDIndex.point(t), SDIndex.all(), SDIndex.all()).mul(stepMask)
                            .add(carriedDYLast);

                    SDVariable iT = iAll.get(SDIndex.point(t), SDIndex.all(), SDIndex.all());
                    SDVariable cT = cAll.get(SDIndex.point(t), SDIndex.all(), SDIndex.all());
                    SDVariable fT = fAll.get(SDIndex.point(t), SDIndex.all(), SDIndex.all());
                    SDVariable oT = oAll.get(SDIndex.point(t), SDIndex.all(), SDIndex.all());
                    SDVariable zT = zAll.get(SDIndex.point(t), SDIndex.all(), SDIndex.all());
                    SDVariable hT = hAll.get(SDIndex.point(t), SDIndex.all(), SDIndex.all());
                    SDVariable cRawT = cRawAll.get(SDIndex.point(t), SDIndex.all(), SDIndex.all());
                    LstmBlockForward fwd = new LstmBlockForward(iT, cT, fT, oT, zT, hT, oT.mul(hT), cRawT);
                    SDVariable cPrevT = cPrevAll.get(SDIndex.point(t), SDIndex.all(), SDIndex.all());
                    SDVariable yPrevT = yPrevAll.get(SDIndex.point(t), SDIndex.all(), SDIndex.all());
                    SDVariable xt = xTns.get(SDIndex.point(t), SDIndex.all(), SDIndex.all());

                    LstmBlockBackward bw = lstmBlockBackward(s, xt, cPrevT, yPrevT, W, Wci, Wcf, Wco, fwd, peephole,
                            clippingCellValue, dIT, dCT, dFT, dOT, dZT, dHT, dYT);

                    return new SDVariable[]{t.sub(1), bw.dCLast, bw.dYLast,
                            dWAcc.add(bw.dW), dWciAcc.add(bw.dWci), dWcfAcc.add(bw.dWcf), dWcoAcc.add(bw.dWco),
                            dBAcc.add(bw.dB),
                            new TensorArrayWrite(s, new SDVariable[]{taDX.getVar(), t, bw.dX, taDXFlow}).outputVariable()};
                });
        SDVariable dX = taDX.stack(s2Out[8]);

        return new LstmBlockDynamicResult(dX, s2Out[1], s2Out[2], s2Out[3], s2Out[4], s2Out[5], s2Out[6], s2Out[7]);
    }

    // =========================================================================================
    // SRU - simple recurrent unit, dynamic T (SRUBp.java, x is an ARRAY or a placeholder with an
    // unknown time dim, so getShape() cannot drive a Java for-loop over time)
    // =========================================================================================

    /** Second-order {@code SRUBp} result for the dynamic-T path: the same six values the tail of
     * the static {@link SRUBp#doDiff} assembles into its output list (the forward-input gradients
     * dX/dW/dB/dC0 plus the two cotangent-of-cotangent outputs on inGradCt/inGradH), computed here
     * instead by {@link #sruBpDynamicSecondOrder}. */
    public static final class SruBpDynamicResult {
        public final SDVariable dX, dW, dB, dC0, dLdInGradCt, dLdInGradH;

        SruBpDynamicResult(SDVariable dX, SDVariable dW, SDVariable dB, SDVariable dC0, SDVariable dLdInGradCt,
                            SDVariable dLdInGradH) {
            this.dX = dX;
            this.dW = dW;
            this.dB = dB;
            this.dC0 = dC0;
            this.dLdInGradCt = dLdInGradCt;
            this.dLdInGradH = dLdInGradH;
        }
    }

    /**
     * Dynamic-T counterpart of {@code SRUBp#doDiff}'s whole second-order construction (sweeps 1-4 -
     * see that method's own doc for the math itself, which is unchanged here). x's time axis is
     * axis 2 ({@code [bS,inSize,time]}, not axis 0 like GRU/LSTM-layer), so T is
     * {@code sd.sizeAt(xm,2)} and every per-step slice reads {@code SDIndex.point(t)} on axis 2;
     * {@link TensorArray#stack} still always produces a new LEADING axis, so every materialized
     * {@code [T,bS,K]} cache is permuted back to {@code [bS,K,T]} before being handed to a caller
     * that expects the native layout. Same write-then-stack strategy as
     * {@link #gruBpDynamicSecondOrder}: sweep 1's c0Prev carry-in, sweep 2's masked carried-in, and
     * sweep 3's uc0T carry-in are cached (one {@link TensorArray} each) purely so sweep 4 can
     * recompute each step's fwd/bw/g3 bundle inline instead of holding a Java array of them; sweep
     * 3's own VdH/VdC outputs are cached too since those are returned verbatim as
     * dLdInGradH/dLdInGradCt. {@code xm} is the already-mask-multiplied x the caller passes in
     * (mirroring the static path's own {@code xm}); the caller re-applies the mask to this method's
     * {@code dX} afterward exactly as the static path does to its own {@code dXm}.
     */
    public static SruBpDynamicResult sruBpDynamicSecondOrder(SameDiff sd, SDVariable xm, SDVariable c0,
            SDVariable Wz, SDVariable Wf, SDVariable Wr, SDVariable bf, SDVariable br, SDVariable inGradCt,
            SDVariable inGradH, boolean ctRank3, SDVariable Ux, SDVariable UW, SDVariable Ub, SDVariable Uc0Ext,
            DataType dtype) {
        SDVariable T = sd.sizeAt(xm, 2);
        SDVariable zeroIdx = sd.constant(0);
        SDVariable negOne = sd.constant(-1);
        SDVariable lastIdx = T.sub(1);
        SDVariable zeroC0 = sd.zerosLike(c0);
        SDVariable zeroW = sd.zerosLike(sd.concat(0, Wz, Wf, Wr));
        SDVariable zeroB = sd.zerosLike(sd.concat(0, bf, br));

        // Equal splits along a constant axis - no size value needed, so UW/Ub can themselves be
        // ARRAY-typed (the dynamic-T path is exactly the case where every upstream value may be).
        SDVariable[] UWSplit = sd.split(UW, 3, 0);
        SDVariable UWz = UWSplit[0], UWf = UWSplit[1], UWr = UWSplit[2];
        SDVariable[] UbSplit = sd.split(Ub, 2, 0);
        SDVariable Ubf = UbSplit[0], Ubr = UbSplit[1];

        // ---- Sweep 1: forward recurrence, materializing only c0Prev (the carry-in at each t) ----
        TensorArray taC0PrevIn = sd.tensorArray(dtype);
        SDVariable[] s1Out = sd.whileLoop(
                new SDVariable[]{zeroIdx, c0, taC0PrevIn.getVar()},
                (s, vars) -> vars[0].lt(T),
                (s, vars) -> {
                    SDVariable t = vars[0], c0Prev = vars[1];
                    SDVariable xt = xm.get(SDIndex.all(), SDIndex.all(), SDIndex.point(t));
                    SruForward fwd = sruForward(s, xt, c0Prev, Wz, Wf, Wr, bf, br);
                    return new SDVariable[]{t.add(1), fwd.c,
                            new TensorArrayWrite(s, new SDVariable[]{taC0PrevIn.getVar(), t, c0Prev, vars[2]}).outputVariable()};
                });
        SDVariable c0PrevAll = taC0PrevIn.stack(s1Out[2]);

        // ---- Sweep 2: backward through time, materializing only the carry-in (pre-update) carried ----
        TensorArray taCarriedIn = sd.tensorArray(dtype);
        SDVariable[] s2Out = sd.whileLoop(
                new SDVariable[]{lastIdx, zeroC0, taCarriedIn.getVar()},
                (s, vars) -> vars[0].gt(negOne),
                (s, vars) -> {
                    SDVariable t = vars[0], carriedIn = vars[1];
                    SDVariable isLastF = t.eq(lastIdx).castTo(dtype);
                    SDVariable extCt = ctRank3
                            ? inGradCt.get(SDIndex.all(), SDIndex.all(), SDIndex.point(t))
                            : isLastF.mul(inGradCt);
                    SDVariable dCt = extCt.add(carriedIn);
                    SDVariable dHt = inGradH.get(SDIndex.all(), SDIndex.all(), SDIndex.point(t));

                    SDVariable xt = xm.get(SDIndex.all(), SDIndex.all(), SDIndex.point(t));
                    SDVariable c0PrevAtT = c0PrevAll.get(SDIndex.point(t), SDIndex.all(), SDIndex.all());
                    SruForward fwd = sruForward(s, xt, c0PrevAtT, Wz, Wf, Wr, bf, br);
                    SruBackward bw = sruBackward(s, fwd, dHt, dCt);

                    return new SDVariable[]{t.sub(1), bw.dC0,
                            new TensorArrayWrite(s, new SDVariable[]{taCarriedIn.getVar(), t, carriedIn, vars[2]}).outputVariable()};
                });
        SDVariable carriedInAll = taCarriedIn.stack(s2Out[2]);

        // ---- Sweep 3: differentiate sweep 2's formula forward, t=0..T-1, threading uc0T ----
        TensorArray taUc0In = sd.tensorArray(dtype);
        TensorArray taVdH = sd.tensorArray(dtype);
        TensorArray taVdC = sd.tensorArray(dtype);
        SDVariable[] s3Out = sd.whileLoop(
                new SDVariable[]{zeroIdx, Uc0Ext, taUc0In.getVar(), taVdH.getVar(), taVdC.getVar()},
                (s, vars) -> vars[0].lt(T),
                (s, vars) -> {
                    SDVariable t = vars[0], uc0TIn = vars[1];
                    SDVariable xt = xm.get(SDIndex.all(), SDIndex.all(), SDIndex.point(t));
                    SDVariable c0PrevAtT = c0PrevAll.get(SDIndex.point(t), SDIndex.all(), SDIndex.all());
                    SruForward fwd = sruForward(s, xt, c0PrevAtT, Wz, Wf, Wr, bf, br);

                    SDVariable carriedInAtT = carriedInAll.get(SDIndex.point(t), SDIndex.all(), SDIndex.all());
                    SDVariable isLastF = t.eq(lastIdx).castTo(dtype);
                    SDVariable extCt = ctRank3
                            ? inGradCt.get(SDIndex.all(), SDIndex.all(), SDIndex.point(t))
                            : isLastF.mul(inGradCt);
                    SDVariable dCt = extCt.add(carriedInAtT);
                    SDVariable dHt = inGradH.get(SDIndex.all(), SDIndex.all(), SDIndex.point(t));
                    SruBackward bw = sruBackward(s, fwd, dHt, dCt);

                    SDVariable uxT = Ux.get(SDIndex.all(), SDIndex.all(), SDIndex.point(t));
                    SruBackwardGrad g3 = sruBackwardGrad(s, fwd, bw, uxT, uc0TIn, UWz, UWf, UWr, Ubf, Ubr);

                    return new SDVariable[]{t.add(1), g3.VdC,
                            new TensorArrayWrite(s, new SDVariable[]{taUc0In.getVar(), t, uc0TIn, vars[2]}).outputVariable(),
                            new TensorArrayWrite(s, new SDVariable[]{taVdH.getVar(), t, g3.VdH, vars[3]}).outputVariable(),
                            new TensorArrayWrite(s, new SDVariable[]{taVdC.getVar(), t, g3.VdC, vars[4]}).outputVariable()};
                });
        SDVariable uc0InAll = taUc0In.stack(s3Out[2]);
        SDVariable dLdInGradHAll = taVdH.stack(s3Out[3]).permute(1, 2, 0);
        SDVariable dLdInGradCtStacked = taVdC.stack(s3Out[4]);
        SDVariable dLdInGradCtResult = ctRank3
                ? dLdInGradCtStacked.permute(1, 2, 0)
                : dLdInGradCtStacked.get(SDIndex.point(lastIdx), SDIndex.all(), SDIndex.all());

        // ---- Sweep 4: propagate Vc0 back through sweep 1's own backward, t=T-1..0 ----
        TensorArray taDXm = sd.tensorArray(dtype);
        SDVariable[] s4Out = sd.whileLoop(
                new SDVariable[]{lastIdx, zeroC0, zeroW, zeroB, taDXm.getVar()},
                (s, vars) -> vars[0].gt(negOne),
                (s, vars) -> {
                    SDVariable t = vars[0], carry4In = vars[1], dWAcc = vars[2], dBAcc = vars[3], taDXmFlow = vars[4];

                    SDVariable xt = xm.get(SDIndex.all(), SDIndex.all(), SDIndex.point(t));
                    SDVariable c0PrevAtT = c0PrevAll.get(SDIndex.point(t), SDIndex.all(), SDIndex.all());
                    SruForward fwdT = sruForward(s, xt, c0PrevAtT, Wz, Wf, Wr, bf, br);
                    SDVariable zeroHT = s.zerosLike(fwdT.h);
                    SruBackward g4 = sruBackward(s, fwdT, zeroHT, carry4In);

                    SDVariable carriedInAtT = carriedInAll.get(SDIndex.point(t), SDIndex.all(), SDIndex.all());
                    SDVariable isLastF = t.eq(lastIdx).castTo(dtype);
                    SDVariable extCt = ctRank3
                            ? inGradCt.get(SDIndex.all(), SDIndex.all(), SDIndex.point(t))
                            : isLastF.mul(inGradCt);
                    SDVariable dCt = extCt.add(carriedInAtT);
                    SDVariable dHt = inGradH.get(SDIndex.all(), SDIndex.all(), SDIndex.point(t));
                    SruBackward bwT = sruBackward(s, fwdT, dHt, dCt);

                    SDVariable uxT = Ux.get(SDIndex.all(), SDIndex.all(), SDIndex.point(t));
                    SDVariable uc0InAtT = uc0InAll.get(SDIndex.point(t), SDIndex.all(), SDIndex.all());
                    SruBackwardGrad g3T = sruBackwardGrad(s, fwdT, bwT, uxT, uc0InAtT, UWz, UWf, UWr, Ubf, Ubr);

                    SDVariable dXmt = g3T.Vx.add(g4.dX);
                    SDVariable g4W = s.concat(0, g4.dWz, g4.dWf, g4.dWr);
                    SDVariable g4B = s.concat(0, g4.dBf, g4.dBr);
                    SDVariable newDWAcc = dWAcc.add(g3T.VW).add(g4W);
                    SDVariable newDBAcc = dBAcc.add(g3T.Vb).add(g4B);
                    SDVariable newCarry4 = g3T.Vc0.add(g4.dC0);

                    return new SDVariable[]{t.sub(1), newCarry4, newDWAcc, newDBAcc,
                            new TensorArrayWrite(s, new SDVariable[]{taDXm.getVar(), t, dXmt, taDXmFlow}).outputVariable()};
                });
        SDVariable carry4Final = s4Out[1];
        SDVariable dWTotal = s4Out[2];
        SDVariable dBTotal = s4Out[3];
        SDVariable dXmAll = taDXm.stack(s4Out[4]).permute(1, 2, 0);

        return new SruBpDynamicResult(dXmAll, dWTotal, dBTotal, carry4Final, dLdInGradCtResult, dLdInGradHAll);
    }

    // =========================================================================================
    // LSTM - layer cell (LSTMLayerBp.java / LSTMLayer.java, native op "lstmLayer"/"lstmLayer_bp")
    // =========================================================================================

    /**
     * Matches helpers::lstmLayerCell (the z/a-caching overload) and the activation dispatch tables
     * in libnd4j/include/ops/declarable/helpers/impl/lstmLayer.cpp's activation dispatch tables. Gate order along
     * the 4*nOut axis of Wx/Wr/b is [i, f, g, o] (i=input, f=forget, g=cell/candidate, o=output -
     * NOT the [i,z,f,o] order used by LSTMBlockCell's native op); peephole order along the 3*nOut
     * axis of Wp is [i, f, o]. Peephole adds cLast-weighted terms to the input/forget
     * pre-activations and (using the post-clip cell state) to the output pre-activation - same
     * convention as LstmBlockForward. gateActId/cellActId/outActId are
     * {@link org.nd4j.linalg.api.ops.impl.layers.recurrent.config.LSTMActivations} ordinals.
     */
    /**
     * Per-row/per-step validity mask for {@code lstmLayer}'s {@code seqLen} argument, shaped
     * {@code [bS,1]} so it broadcasts directly against {@code [bS,nOut]} h/c tensors. Returns
     * {@code null} (no masking) when {@code seqLenFloat} is {@code null}. {@code endAnchored}
     * selects which end of the row the valid window is anchored to - see the native file:line
     * citations on {@link org.nd4j.linalg.api.ops.impl.layers.recurrent.LSTMLayerBp#doDiff}.
     */
    public static SDVariable seqLenMask(SameDiff sd, SDVariable seqLenFloat, long arrIdx, long T,
                                         boolean endAnchored, DataType dtype) {
        if (seqLenFloat == null) return null;
        SDVariable cmp = endAnchored
                ? sd.gt(seqLenFloat, (double) (T - arrIdx - 1))
                : sd.gt(seqLenFloat, (double) arrIdx);
        // expandDims instead of reshape(bS,1L): seqLenFloat can be an ARRAY (e.g. a lengths
        // tensor computed upstream rather than a leaf constant), so bS is not always a Java value.
        return sd.expandDims(cmp.castTo(dtype), 1);
    }

    /**
     * Result of {@link #lstmLayerUnrolledForward}: {@code steps} are the raw per-step cell bundles
     * (original time order, for reuse by the backward sweeps), {@code hOutput} is the masked
     * full-sequence output (zero past {@code seqLen}, matching native's explicit nullify), and
     * {@code hLast}/{@code cLast} are the final frozen recurrence-carry state.
     */
    public static final class LstmLayerUnrolledForward {
        public final LstmLayerForward[] steps;
        public final SDVariable[] hOutput;
        public final SDVariable hLast, cLast;

        LstmLayerUnrolledForward(LstmLayerForward[] steps, SDVariable[] hOutput, SDVariable hLast, SDVariable cLast) {
            this.steps = steps;
            this.hOutput = hOutput;
            this.hLast = hLast;
            this.cLast = cLast;
        }
    }

    /**
     * Runs {@link #lstmLayerForward} over T timesteps in the given traversal order, blending in
     * per-row sequence-length masking exactly like native lstmLayerTimeLoop's {@code limit} logic
     * (libnd4j/include/ops/declarable/helpers/impl/lstmLayer.cpp's lstmLayerTimeLoop): a masked step freezes
     * (h,c) at their last valid value for the recurrence carry (so hLast/cLast come out correct)
     * while the step's entry in the full-sequence output is zero (matching the explicit nullify of
     * {@code h} past {@code limit}). {@code endAnchored} selects which end of the row the valid
     * window is anchored to - see {@link org.nd4j.linalg.api.ops.impl.layers.recurrent.LSTMLayerBp#doDiff}
     * for which direction/mode combinations use which value. Shared by {@code LSTMLayerBp.doDiff}'s
     * own forward reconstruction (sweep 1) and by tests that verify this reconstruction against the
     * native op's actual forward output, so both exercise the identical code path.
     */
    public static LstmLayerUnrolledForward lstmLayerUnrolledForward(SameDiff sd, SDVariable xTns, SDVariable hI,
            SDVariable cI, SDVariable Wx, SDVariable Wr, SDVariable b, SDVariable Wp, SDVariable seqLenFloat,
            boolean bwdTraversal, boolean endAnchored, int gateActId, int cellActId, int outActId, double cellClip,
            int T, DataType dtype) {
        LstmLayerForward[] steps = new LstmLayerForward[T];
        SDVariable[] hOutput = new SDVariable[T];
        SDVariable hPrev = hI, cPrev = cI;
        for (int t = 0; t < T; t++) {
            int arrIdx = bwdTraversal ? T - 1 - t : t;
            SDVariable xt = xTns.get(SDIndex.point(arrIdx), SDIndex.all(), SDIndex.all());
            LstmLayerForward fwd = lstmLayerForward(sd, xt, hPrev, cPrev, Wx, Wr, b, Wp, gateActId, cellActId,
                    outActId, cellClip);
            steps[arrIdx] = fwd;
            SDVariable mask = seqLenMask(sd, seqLenFloat, arrIdx, T, endAnchored, dtype);
            if (mask == null) {
                hOutput[arrIdx] = fwd.h;
                hPrev = fwd.h;
                cPrev = fwd.c;
            } else {
                SDVariable oneMinus = mask.rsub(1.0);
                hOutput[arrIdx] = mask.mul(fwd.h);
                hPrev = mask.mul(fwd.h).add(oneMinus.mul(hPrev));
                cPrev = mask.mul(fwd.c).add(oneMinus.mul(cPrev));
            }
        }
        return new LstmLayerUnrolledForward(steps, hOutput, hPrev, cPrev);
    }

    public static final class LstmLayerForward {
        public final SDVariable x, hLast, cLast, Wx, Wr, Wp, zi, zf, zg, zo, i, f, g, o, cRaw, c, actHc, h;
        final int gateActId, cellActId, outActId;
        final double cellClip;

        LstmLayerForward(SDVariable x, SDVariable hLast, SDVariable cLast, SDVariable Wx, SDVariable Wr,
                          SDVariable Wp, SDVariable zi, SDVariable zf, SDVariable zg, SDVariable zo, SDVariable i,
                          SDVariable f, SDVariable g, SDVariable o, SDVariable cRaw, SDVariable c, SDVariable actHc,
                          SDVariable h, int gateActId, int cellActId, int outActId, double cellClip) {
            this.x = x;
            this.hLast = hLast;
            this.cLast = cLast;
            this.Wx = Wx;
            this.Wr = Wr;
            this.Wp = Wp;
            this.zi = zi;
            this.zf = zf;
            this.zg = zg;
            this.zo = zo;
            this.i = i;
            this.f = f;
            this.g = g;
            this.o = o;
            this.cRaw = cRaw;
            this.c = c;
            this.actHc = actHc;
            this.h = h;
            this.gateActId = gateActId;
            this.cellActId = cellActId;
            this.outActId = outActId;
            this.cellClip = cellClip;
        }
    }

    public static LstmLayerForward lstmLayerForward(SameDiff sd, SDVariable x, SDVariable hLast, SDVariable cLast,
                                                      SDVariable Wx, SDVariable Wr, SDVariable b, SDVariable Wp,
                                                      int gateActId, int cellActId, int outActId, double cellClip) {
        // Equal 4-way split (i,f,g,o quarters) and (where peephole) equal 3-way split (i,f,o
        // thirds) need no size value - sd.split's num_split is a compile-time constant, so Wr may
        // be ARRAY-typed.
        SDVariable z = x.mmul(Wx).add(hLast.mmul(Wr));
        if (b != null) z = z.add(b);
        SDVariable[] zSplit = sd.split(z, 4, 1);
        SDVariable zi = zSplit[0];
        SDVariable zf = zSplit[1];
        SDVariable zg = zSplit[2];
        SDVariable zo = zSplit[3];
        SDVariable[] WpSplit = Wp != null ? sd.split(Wp, 3, 0) : null;
        if (Wp != null) {
            zi = zi.add(cLast.mul(WpSplit[0]));
            zf = zf.add(cLast.mul(WpSplit[1]));
        }
        SDVariable i = lstmActivation(sd, gateActId, zi);
        SDVariable f = lstmActivation(sd, gateActId, zf);
        SDVariable g = lstmActivation(sd, cellActId, zg);
        SDVariable cRaw = f.mul(cLast).add(i.mul(g));
        SDVariable c = cellClip != 0 ? sd.math().clipByValue(cRaw, -cellClip, cellClip) : cRaw;
        if (Wp != null) {
            zo = zo.add(c.mul(WpSplit[2]));
        }
        SDVariable o = lstmActivation(sd, gateActId, zo);
        SDVariable actHc = lstmActivation(sd, outActId, c);
        SDVariable h = o.mul(actHc);
        return new LstmLayerForward(x, hLast, cLast, Wx, Wr, Wp, zi, zf, zg, zo, i, f, g, o, cRaw, c, actHc, h,
                gateActId, cellActId, outActId, cellClip);
    }

    /**
     * First-order backward of {@link #lstmLayerForward}, matching helpers::lstmLayerCellBp,
     * libnd4j/include/ops/declarable/helpers/impl/lstmLayer.cpp's lstmLayerCellBp body (including its clipDeriv
     * helper (the clip's derivative is a 0/1 mask - zero wherever the post-clip c sits
     * exactly at +-cellClip - applied to every pre-clip contribution to c, i.e. to the i/f/g gate
     * terms but not to the h/o-side terms, which depend on the already-clipped c directly). dH and
     * dCSeed are the two upstream channels, already fully combined by the caller (dLdh[t] plus
     * whatever carried over from timestep t+1, plus the boundary-only dLdhL/dLdcL where
     * applicable) - mirroring {@link #gruLayerBackward}'s dH/{@link #sruBackward}'s dC convention.
     */
    public static final class LstmLayerBackward {
        public final SDVariable dX, dWx, dWr, dB, dHLast, dCLast, dWp;
        final SDVariable dZiA, dZfA, dZgA, dZoA, dZi, dZf, dZg, dZo, clipMask, dcdcI2, dhdc1, dCTotal, dH, dCSeed;

        LstmLayerBackward(SDVariable dX, SDVariable dWx, SDVariable dWr, SDVariable dB, SDVariable dHLast,
                          SDVariable dCLast, SDVariable dWp, SDVariable dZiA, SDVariable dZfA, SDVariable dZgA,
                          SDVariable dZoA, SDVariable dZi, SDVariable dZf, SDVariable dZg, SDVariable dZo,
                          SDVariable clipMask, SDVariable dcdcI2, SDVariable dhdc1, SDVariable dCTotal,
                          SDVariable dH, SDVariable dCSeed) {
            this.dX = dX;
            this.dWx = dWx;
            this.dWr = dWr;
            this.dB = dB;
            this.dHLast = dHLast;
            this.dCLast = dCLast;
            this.dWp = dWp;
            this.dZiA = dZiA;
            this.dZfA = dZfA;
            this.dZgA = dZgA;
            this.dZoA = dZoA;
            this.dZi = dZi;
            this.dZf = dZf;
            this.dZg = dZg;
            this.dZo = dZo;
            this.clipMask = clipMask;
            this.dcdcI2 = dcdcI2;
            this.dhdc1 = dhdc1;
            this.dCTotal = dCTotal;
            this.dH = dH;
            this.dCSeed = dCSeed;
        }
    }

    public static LstmLayerBackward lstmLayerBackward(SameDiff sd, LstmLayerForward fwd, boolean hasBias,
                                                        boolean peephole, SDVariable dH, SDVariable dCSeed) {
        SDVariable x = fwd.x, hLast = fwd.hLast, cLast = fwd.cLast, Wx = fwd.Wx, Wr = fwd.Wr, Wp = fwd.Wp;
        SDVariable zi = fwd.zi, zf = fwd.zf, zg = fwd.zg, zo = fwd.zo;
        SDVariable i = fwd.i, f = fwd.f, g = fwd.g, o = fwd.o, c = fwd.c, actHc = fwd.actHc;

        SDVariable dZiA = lstmActivationDeriv(sd, fwd.gateActId, zi).mul(g);
        SDVariable dZfA = lstmActivationDeriv(sd, fwd.gateActId, zf).mul(cLast);
        SDVariable dZgA = lstmActivationDeriv(sd, fwd.cellActId, zg).mul(i);
        SDVariable dZoA = lstmActivationDeriv(sd, fwd.gateActId, zo).mul(actHc);

        SDVariable dcdcI0 = f;
        SDVariable clipMask = null;
        SDVariable dZiB = dZiA, dZfB = dZfA, dZgB = dZgA, dcdcI1 = dcdcI0;
        if (fwd.cellClip != 0) {
            clipMask = sd.gt(c, -fwd.cellClip).castTo(c.dataType()).mul(sd.lt(c, fwd.cellClip).castTo(c.dataType()));
            dZiB = dZiA.mul(clipMask);
            dZfB = dZfA.mul(clipMask);
            dZgB = dZgA.mul(clipMask);
            dcdcI1 = dcdcI0.mul(clipMask);
        }

        SDVariable dhdc0 = lstmActivationDeriv(sd, fwd.outActId, c).mul(o);
        SDVariable dhdc1 = dhdc0;
        SDVariable dcdcI2 = dcdcI1;
        SDVariable Wpi = null, Wpf = null, Wpo = null;
        if (peephole) {
            SDVariable[] WpSplit = sd.split(Wp, 3, 0);
            Wpi = WpSplit[0];
            Wpf = WpSplit[1];
            Wpo = WpSplit[2];
            dhdc1 = dhdc0.add(dZoA.mul(Wpo));
            dcdcI2 = dcdcI1.add(dZiB.mul(Wpi)).add(dZfB.mul(Wpf));
        }

        SDVariable dCTotal = dCSeed.add(dH.mul(dhdc1));

        SDVariable dZi = dZiB.mul(dCTotal);
        SDVariable dZf = dZfB.mul(dCTotal);
        SDVariable dZg = dZgB.mul(dCTotal);
        SDVariable dZo = dZoA.mul(dH);

        SDVariable dZ = sd.concat(1, dZi, dZf, dZg, dZo);
        SDVariable dX = mmulNT(sd, dZ, Wx);
        SDVariable dHLast = mmulNT(sd, dZ, Wr);
        SDVariable dCLast = dCTotal.mul(dcdcI2);
        SDVariable dWx = mmulTN(sd, x, dZ);
        SDVariable dWr = mmulTN(sd, hLast, dZ);
        SDVariable dB = hasBias ? sumBatch(dZ) : null;
        SDVariable dWp = null;
        if (peephole) {
            SDVariable dWpi = sumBatch(dZi.mul(cLast));
            SDVariable dWpf = sumBatch(dZf.mul(cLast));
            SDVariable dWpo = sumBatch(dZo.mul(c));
            dWp = sd.concat(0, dWpi, dWpf, dWpo);
        }
        return new LstmLayerBackward(dX, dWx, dWr, dB, dHLast, dCLast, dWp, dZiA, dZfA, dZgA, dZoA, dZi, dZf, dZg,
                dZo, clipMask, dcdcI2, dhdc1, dCTotal, dH, dCSeed);
    }

    /**
     * Vx/VhLast/VcLast/VWx/VWr/VWp/Vb/VdH/VdCSeed are the complete second-order sensitivities on
     * {@link LSTMLayerBp}'s own (x, hLast, cLast, Wx, Wr, Wp, b, dH, dCSeed) inputs arising from
     * this single timestep's combined {@link #lstmLayerForward} + {@link #lstmLayerBackward}
     * computation - the reverse pass walks all the way through both methods, so Vx/VWx/VWr/Vb/VWp
     * already include the contribution that flows through i/f/g/o back into x/hLast/Wx/Wr/Wp.
     * VhLast and VcLast are complete only with respect to THIS call's own hLast/cLast arguments;
     * since those are themselves the previous timestep's own {@link #lstmLayerForward} h/c outputs,
     * {@link LSTMLayerBp#doDiff}'s outer time loop still has to push them further back through that
     * equality - by calling {@link #lstmLayerBackward} once more at the previous timestep with
     * dH=VhLast and dCSeed=VcLast (each added to that step's own carry) - see the architecture note
     * on {@link RecurrentCellMath.GruLayerBackwardGrad} / {@link RecurrentCellMath.SruBackwardGrad}
     * for why this "sweep 4" reuses the plain first-order backward rather than needing its own
     * generalised channels.
     */
    public static final class LstmLayerBackwardGrad {
        public final SDVariable Vx, VhLast, VcLast, VWx, VWr, VWp, Vb, VdH, VdCSeed;

        LstmLayerBackwardGrad(SDVariable Vx, SDVariable VhLast, SDVariable VcLast, SDVariable VWx, SDVariable VWr,
                               SDVariable VWp, SDVariable Vb, SDVariable VdH, SDVariable VdCSeed) {
            this.Vx = Vx;
            this.VhLast = VhLast;
            this.VcLast = VcLast;
            this.VWx = VWx;
            this.VWr = VWr;
            this.VWp = VWp;
            this.Vb = Vb;
            this.VdH = VdH;
            this.VdCSeed = VdCSeed;
        }
    }

    /**
     * Second-order gradient: the gradient of {@link #lstmLayerForward} immediately followed by
     * {@link #lstmLayerBackward} (i.e. of {@link LSTMLayerBp}'s own value) with respect to
     * LSTMLayerBp's own inputs, given upstream sensitivities Ux/UWx/UWr/Ub/UHLastOut/UCLastOut/
     * UWpi/UWpf/UWpo on its outputs (gradX, gradWx, gradWr, gradB, gradHLast, gradCLast, split
     * three ways over gradWp). Derived by hand-walking every elementary step of both methods in
     * reverse; used inside {@link LSTMLayerBp#doDiff}.
     */
    public static LstmLayerBackwardGrad lstmLayerBackwardGrad(SameDiff sd, LstmLayerForward fwd,
            LstmLayerBackward bw, boolean hasBias, boolean peephole, SDVariable Ux, SDVariable UWx, SDVariable UWr,
            SDVariable Ub, SDVariable UHLastOut, SDVariable UCLastOut, SDVariable UWpi, SDVariable UWpf,
            SDVariable UWpo) {
        SDVariable x = fwd.x, hLast = fwd.hLast, cLast = fwd.cLast, Wx = fwd.Wx, Wr = fwd.Wr, Wp = fwd.Wp;
        SDVariable zi = fwd.zi, zf = fwd.zf, zg = fwd.zg, zo = fwd.zo;
        SDVariable i = fwd.i, f = fwd.f, g = fwd.g, o = fwd.o, c = fwd.c, actHc = fwd.actHc;

        SDVariable dZiA = bw.dZiA, dZfA = bw.dZfA, dZgA = bw.dZgA, dZoA = bw.dZoA;
        SDVariable dZi = bw.dZi, dZf = bw.dZf, dZg = bw.dZg, dZo = bw.dZo;
        SDVariable clipMask = bw.clipMask, dcdcI2 = bw.dcdcI2, dhdc1 = bw.dhdc1, dCTotal = bw.dCTotal;
        SDVariable dH = bw.dH, dCSeed = bw.dCSeed;
        SDVariable dZiB = clipMask != null ? dZiA.mul(clipMask) : dZiA;
        SDVariable dZfB = clipMask != null ? dZfA.mul(clipMask) : dZfA;
        SDVariable dZgB = clipMask != null ? dZgA.mul(clipMask) : dZgA;

        SDVariable Wpi = null, Wpf = null, Wpo = null;
        if (peephole) {
            SDVariable[] WpSplit = sd.split(Wp, 3, 0);
            Wpi = WpSplit[0];
            Wpf = WpSplit[1];
            Wpo = WpSplit[2];
        }

        // B16 (peephole): dWpi=sumBatch(dZi*cLast), dWpf=sumBatch(dZf*cLast), dWpo=sumBatch(dZo*c).
        SDVariable adjDZi, adjDZf, adjDZo, adjCLast, adjCFromB16, adjWpi = null, adjWpf = null, adjWpo = null;
        if (peephole) {
            adjDZi = UWpi.mul(cLast);
            adjCLast = UWpi.mul(dZi);
            adjDZf = UWpf.mul(cLast);
            adjCLast = adjCLast.add(UWpf.mul(dZf));
            adjDZo = UWpo.mul(c);
            adjCFromB16 = UWpo.mul(dZo);
        } else {
            adjDZi = sd.zerosLike(dZi);
            adjDZf = sd.zerosLike(dZf);
            adjDZo = sd.zerosLike(dZo);
            adjCLast = sd.zerosLike(cLast);
            adjCFromB16 = sd.zerosLike(c);
        }

        SDVariable dZFull = sd.concat(1, dZi, dZf, dZg, dZo);

        // B15: dB=sumBatch(dZ).
        SDVariable adjDZ = hasBias ? Ub : sd.zerosLike(dZFull);

        // B14: dWx=mmulTN(x,dZ), dWr=mmulTN(hLast,dZ).
        SDVariable adjX = mmulNT(sd, dZFull, UWx);
        adjDZ = adjDZ.add(x.mmul(UWx)).add(hLast.mmul(UWr));
        SDVariable adjHLast = mmulNT(sd, dZFull, UWr);

        // B13: dCLastOut=dCTotal*dcdcI2.
        SDVariable adjDCTotal = UCLastOut.mul(dcdcI2);
        SDVariable adjDcdcI2 = UCLastOut.mul(dCTotal);

        // B12: dX=mmulNT(dZ,Wx), dHLastOut=mmulNT(dZ,Wr).
        adjDZ = adjDZ.add(Ux.mmul(Wx)).add(UHLastOut.mmul(Wr));
        SDVariable adjWx = mmulTN(sd, Ux, dZFull);
        SDVariable adjWr = mmulTN(sd, UHLastOut, dZFull);

        // B11: dZ=concat(dZi,dZf,dZg,dZo) - split the combined adjoint back by gate (equal 4-way
        // split, no size value needed).
        SDVariable[] adjDZSplit = sd.split(adjDZ, 4, 1);
        adjDZi = adjDZi.add(adjDZSplit[0]);
        adjDZf = adjDZf.add(adjDZSplit[1]);
        SDVariable adjDZg = adjDZSplit[2];
        adjDZo = adjDZo.add(adjDZSplit[3]);

        // B10: dZi=dZiB*dCTotal, dZf=dZfB*dCTotal, dZg=dZgB*dCTotal, dZo=dZoA*dH.
        SDVariable adjDZiB = adjDZi.mul(dCTotal);
        adjDCTotal = adjDCTotal.add(adjDZi.mul(dZiB));
        SDVariable adjDZfB = adjDZf.mul(dCTotal);
        adjDCTotal = adjDCTotal.add(adjDZf.mul(dZfB));
        SDVariable adjDZgB = adjDZg.mul(dCTotal);
        adjDCTotal = adjDCTotal.add(adjDZg.mul(dZgB));
        SDVariable adjDZoA = adjDZo.mul(dH);
        SDVariable adjDH = adjDZo.mul(dZoA);

        // B9: dCTotal=dCSeed+dH*dhdc1.
        SDVariable adjDCSeed = adjDCTotal;
        adjDH = adjDH.add(adjDCTotal.mul(dhdc1));
        SDVariable adjDhdc1 = adjDCTotal.mul(dH);

        // B8 (peephole): dhdc1=dhdc0+dZoA*Wpo, dcdcI2=dcdcI1+dZiB*Wpi+dZfB*Wpf.
        SDVariable adjDhdc0 = adjDhdc1;
        SDVariable adjDcdcI1 = adjDcdcI2;
        if (peephole) {
            adjDZoA = adjDZoA.add(adjDhdc1.mul(Wpo));
            adjWpo = sumBatch(adjDhdc1.mul(dZoA));
            adjDZiB = adjDZiB.add(adjDcdcI2.mul(Wpi));
            adjWpi = sumBatch(adjDcdcI2.mul(dZiB));
            adjDZfB = adjDZfB.add(adjDcdcI2.mul(Wpf));
            adjWpf = sumBatch(adjDcdcI2.mul(dZfB));
        }

        // B7: dhdc0=doutDc*o.
        SDVariable doutDc = lstmActivationDeriv(sd, fwd.outActId, c);
        SDVariable adjDoutDc = adjDhdc0.mul(o);
        SDVariable adjO = adjDhdc0.mul(doutDc);

        // B6 (clip): dZiB=dZiA*mask, dZfB=dZfA*mask, dZgB=dZgA*mask, dcdcI1=dcdcI0*mask.
        SDVariable adjDZiA, adjDZfA, adjDZgA, adjDcdcI0;
        if (clipMask != null) {
            adjDZiA = adjDZiB.mul(clipMask);
            adjDZfA = adjDZfB.mul(clipMask);
            adjDZgA = adjDZgB.mul(clipMask);
            adjDcdcI0 = adjDcdcI1.mul(clipMask);
        } else {
            adjDZiA = adjDZiB;
            adjDZfA = adjDZfB;
            adjDZgA = adjDZgB;
            adjDcdcI0 = adjDcdcI1;
        }

        // B5: dcdcI0=f.
        SDVariable adjF = adjDcdcI0;

        // B4: dZoA=doDzo*actHc, doDzo=actGderiv(zo).
        SDVariable doDzo = lstmActivationDeriv(sd, fwd.gateActId, zo);
        SDVariable adjDoDzo = adjDZoA.mul(actHc);
        SDVariable adjActHc = adjDZoA.mul(doDzo);

        // B3: dZgA=dgDzg*i, dgDzg=actCderiv(zg).
        SDVariable dgDzg = lstmActivationDeriv(sd, fwd.cellActId, zg);
        SDVariable adjDgDzg = adjDZgA.mul(i);
        SDVariable adjI = adjDZgA.mul(dgDzg);

        // B2: dZfA=dfDzf*cLast, dfDzf=actGderiv(zf).
        SDVariable dfDzf = lstmActivationDeriv(sd, fwd.gateActId, zf);
        SDVariable adjDfDzf = adjDZfA.mul(cLast);
        adjCLast = adjCLast.add(adjDZfA.mul(dfDzf));

        // B1: dZiA=diDzi*g, diDzi=actGderiv(zi).
        SDVariable diDzi = lstmActivationDeriv(sd, fwd.gateActId, zi);
        SDVariable adjDiDzi = adjDZiA.mul(g);
        SDVariable adjG = adjDZiA.mul(diDzi);

        // Second-derivative chains: diDzi/dfDzf/dgDzg/doDzo/doutDc are themselves functions of
        // zi/zf/zg/zo/c, so their own adjoints must propagate through lstmActivationSecondDeriv.
        SDVariable adjZi = adjDiDzi.mul(lstmActivationSecondDeriv(sd, fwd.gateActId, zi));
        SDVariable adjZf = adjDfDzf.mul(lstmActivationSecondDeriv(sd, fwd.gateActId, zf));
        SDVariable adjZg = adjDgDzg.mul(lstmActivationSecondDeriv(sd, fwd.cellActId, zg));
        SDVariable adjZo = adjDoDzo.mul(lstmActivationSecondDeriv(sd, fwd.gateActId, zo));
        SDVariable adjC = adjDoutDc.mul(lstmActivationSecondDeriv(sd, fwd.outActId, c));

        // F9: actHc=actO(c).
        adjC = adjC.add(adjActHc.mul(doutDc));

        // F8: o=actG(zo).
        adjZo = adjZo.add(adjO.mul(doDzo));

        // F7 (peephole): zo=zo0+c*Wpo.
        SDVariable adjZo0 = adjZo;
        if (peephole) {
            adjC = adjC.add(adjZo.mul(Wpo));
            adjWpo = adjWpo.add(sumBatch(adjZo.mul(c)));
        }
        adjC = adjC.add(adjCFromB16);

        // F6: c=clip(cRaw).
        SDVariable adjCRaw = clipMask != null ? adjC.mul(clipMask) : adjC;

        // F5: cRaw=f*cLast+i*g.
        adjF = adjF.add(adjCRaw.mul(cLast));
        adjCLast = adjCLast.add(adjCRaw.mul(f));
        adjI = adjI.add(adjCRaw.mul(g));
        adjG = adjG.add(adjCRaw.mul(i));

        // F4a/F4b/F4c: i=actG(zi), f=actG(zf), g=actC(zg).
        adjZi = adjZi.add(adjI.mul(diDzi));
        adjZf = adjZf.add(adjF.mul(dfDzf));
        adjZg = adjZg.add(adjG.mul(dgDzg));

        // F3a/F3b (peephole): zi=zi0+cLast*Wpi, zf=zf0+cLast*Wpf.
        SDVariable adjZi0 = adjZi;
        SDVariable adjZf0 = adjZf;
        if (peephole) {
            adjCLast = adjCLast.add(adjZi.mul(Wpi)).add(adjZf.mul(Wpf));
            adjWpi = adjWpi.add(sumBatch(adjZi.mul(cLast)));
            adjWpf = adjWpf.add(sumBatch(adjZf.mul(cLast)));
        }

        // F2: zi0/zf0/zg/zo0 are column-slices of z - recombine into one adjoint on z.
        SDVariable adjZCombined = sd.concat(1, adjZi0, adjZf0, adjZg, adjZo0);

        // F1: z=x@Wx+hLast@Wr[+b].
        adjX = adjX.add(mmulNT(sd, adjZCombined, Wx));
        adjWx = adjWx.add(mmulTN(sd, x, adjZCombined));
        adjHLast = adjHLast.add(mmulNT(sd, adjZCombined, Wr));
        adjWr = adjWr.add(mmulTN(sd, hLast, adjZCombined));
        SDVariable adjB = hasBias ? sumBatch(adjZCombined) : null;

        SDVariable VWp = peephole ? sd.concat(0, adjWpi, adjWpf, adjWpo) : null;
        return new LstmLayerBackwardGrad(adjX, adjHLast, adjCLast, adjWx, adjWr, VWp, adjB, adjDH, adjDCSeed);
    }
}
