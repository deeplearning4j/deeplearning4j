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

package org.nd4j.autodiff.samediff.lastkv;

import lombok.Getter;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.common.base.Preconditions;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * Exact dual linear subspace adapter {@code (M_k, M_v)} with zero extra KV-cache bytes.
 *
 * <p>Mathematically equivalent to transforming every cached donor token
 * {@code (K_d @ M_k, V_d @ M_v)} without mutating or copying the shared donor KV cache:</p>
 * <ul>
 *   <li>Pre-attention: {@code Q_past = Q @ M_k^T} ({@code O(S_q)} instead of {@code O(S_donor)})</li>
 *   <li>Attention: attend {@code Q_past} against immutable {@code (K_donor, V_donor)} to produce
 *       {@code (O_donor, LSE_donor)}</li>
 *   <li>Post-attention: {@code O_donor_proj = O_donor @ M_v} before online-softmax LSE merge
 *       with {@code (O_own, LSE_own)}</li>
 * </ul>
 *
 * <p>Supports:</p>
 * <ul>
 *   <li>Per-KV-head mode ({@code crossHead=false}): {@code M_k, M_v} of shape {@code [H_kv, D, D]}</li>
 *   <li>Cross-head mode ({@code crossHead=true}): {@code M_k, M_v} of shape {@code [H_kv * D, H_kv * D]}</li>
 *   <li>Optional low-rank dynamic residual ({@code dynRank > 0}):
 *     <ul>
 *       <li>Linear ({@code gatedDyn=false}): {@code dyn_q [H_q, D, R]}, {@code dyn_o [H_q, R, D]}</li>
 *       <li>Gated SwiGLU ({@code gatedDyn=true}): per-head RMSNorm + SwiGLU {@code dynq_w1/w3/w2}
 *           and {@code dyno_w1/wq/w2}</li>
 *     </ul>
 *   </li>
 * </ul>
 */
public class DualSubspaceAdapter {

    private static final double RMS_EPS = 1e-6;
    private static final double DYN_INIT_SCALE = 0.02;

    @Getter
    private final int numKvHeads;
    @Getter
    private final int numQHeads;
    @Getter
    private final int numGroups;
    @Getter
    private final int headDim;
    @Getter
    private final boolean crossHead;
    @Getter
    private final int dynRank;
    @Getter
    private final boolean gatedDyn;

    @Getter
    private final INDArray mK;
    @Getter
    private final INDArray mV;
    @Getter
    private final INDArray dynQ;
    @Getter
    private final INDArray dynO;
    @Getter
    private final INDArray dynqW1;
    @Getter
    private final INDArray dynqW3;
    @Getter
    private final INDArray dynqW2;
    @Getter
    private final INDArray dynoW1;
    @Getter
    private final INDArray dynoWq;
    @Getter
    private final INDArray dynoW2;

    public DualSubspaceAdapter(int numKvHeads, int numQHeads, int headDim) {
        this(numKvHeads, numQHeads, headDim, false, 0, false, 42L);
    }

    public DualSubspaceAdapter(
            int numKvHeads,
            int numQHeads,
            int headDim,
            boolean crossHead,
            int dynRank,
            boolean gatedDyn) {
        this(numKvHeads, numQHeads, headDim, crossHead, dynRank, gatedDyn, 42L);
    }

    public DualSubspaceAdapter(
            int numKvHeads,
            int numQHeads,
            int headDim,
            boolean crossHead,
            int dynRank,
            boolean gatedDyn,
            long seed) {
        Preconditions.checkArgument(numKvHeads > 0 && numQHeads > 0 && headDim > 0,
                "Head counts and headDim must be positive");
        Preconditions.checkArgument(numQHeads % numKvHeads == 0,
                "numQHeads (%s) must be divisible by numKvHeads (%s)", numQHeads, numKvHeads);
        Preconditions.checkArgument(dynRank >= 0, "dynRank must be >= 0, got %s", dynRank);

        this.numKvHeads = numKvHeads;
        this.numQHeads = numQHeads;
        this.numGroups = numQHeads / numKvHeads;
        this.headDim = headDim;
        this.crossHead = crossHead;
        this.dynRank = dynRank;
        this.gatedDyn = gatedDyn;

        if (crossHead) {
            int dTot = numKvHeads * headDim;
            this.mK = Nd4j.eye(dTot).castTo(DataType.FLOAT);
            this.mV = Nd4j.eye(dTot).castTo(DataType.FLOAT);
        } else {
            INDArray eye = Nd4j.eye(headDim).castTo(DataType.FLOAT);
            INDArray[] eyesK = new INDArray[numKvHeads];
            INDArray[] eyesV = new INDArray[numKvHeads];
            for (int h = 0; h < numKvHeads; h++) {
                eyesK[h] = eye.dup();
                eyesV[h] = eye.dup();
            }
            this.mK = Nd4j.stack(0, eyesK);
            this.mV = Nd4j.stack(0, eyesV);
        }

        if (dynRank > 0 && !gatedDyn) {
            this.dynQ = Nd4j.zeros(DataType.FLOAT, numQHeads, headDim, dynRank);
            this.dynO = Nd4j.zeros(DataType.FLOAT, numQHeads, dynRank, headDim);
            this.dynqW1 = null;
            this.dynqW3 = null;
            this.dynqW2 = null;
            this.dynoW1 = null;
            this.dynoWq = null;
            this.dynoW2 = null;
        } else if (dynRank > 0) {
            this.dynQ = null;
            this.dynO = null;
            this.dynqW1 = LastKVOps.randnFloat(seed, numQHeads, headDim, dynRank).muli(DYN_INIT_SCALE);
            this.dynqW3 = LastKVOps.randnFloat(seed + 1, numQHeads, headDim, dynRank).muli(DYN_INIT_SCALE);
            this.dynqW2 = Nd4j.zeros(DataType.FLOAT, numQHeads, dynRank, headDim);
            this.dynoW1 = LastKVOps.randnFloat(seed + 2, numQHeads, headDim, dynRank).muli(DYN_INIT_SCALE);
            this.dynoWq = LastKVOps.randnFloat(seed + 3, numQHeads, headDim, dynRank).muli(DYN_INIT_SCALE);
            this.dynoW2 = Nd4j.zeros(DataType.FLOAT, numQHeads, dynRank, headDim);
        } else {
            this.dynQ = null;
            this.dynO = null;
            this.dynqW1 = null;
            this.dynqW3 = null;
            this.dynqW2 = null;
            this.dynoW1 = null;
            this.dynoWq = null;
            this.dynoW2 = null;
        }
    }

    /**
     * Register (or reuse) this adapter's trainable parameters as variables in {@code sd} under {@code prefix}.
     */
    public List<String> registerVariables(SameDiff sd, String prefix) {
        Preconditions.checkNotNull(sd, "SameDiff must not be null");
        String p = (prefix != null && !prefix.isEmpty()) ? prefix + "." : "";
        List<String> names = new ArrayList<>();
        registerVar(sd, p + "m_k", mK, names);
        registerVar(sd, p + "m_v", mV, names);
        if (dynQ != null) registerVar(sd, p + "dyn_q", dynQ, names);
        if (dynO != null) registerVar(sd, p + "dyn_o", dynO, names);
        if (dynqW1 != null) registerVar(sd, p + "dynq_w1", dynqW1, names);
        if (dynqW3 != null) registerVar(sd, p + "dynq_w3", dynqW3, names);
        if (dynqW2 != null) registerVar(sd, p + "dynq_w2", dynqW2, names);
        if (dynoW1 != null) registerVar(sd, p + "dyno_w1", dynoW1, names);
        if (dynoWq != null) registerVar(sd, p + "dyno_wq", dynoWq, names);
        if (dynoW2 != null) registerVar(sd, p + "dyno_w2", dynoW2, names);
        return Collections.unmodifiableList(names);
    }

    private static void registerVar(SameDiff sd, String name, INDArray backing, List<String> names) {
        if (!sd.hasVariable(name)) {
            sd.var(name, backing);
        }
        names.add(name);
    }

    /**
     * Differentiable SameDiff query projection {@code Q_past = Q @ M_k^T} for {@code qBhsd [B, H_q, Sq, D]}.
     */
    public SDVariable projectQuery(SameDiff sd, String prefix, SDVariable qBhsd, long batchSize, long seqLen) {
        registerVariables(sd, prefix);
        String p = (prefix != null && !prefix.isEmpty()) ? prefix + "." : "";
        SDVariable mkVar = sd.getVariable(p + "m_k");
        DataType origDt = qBhsd.dataType();
        SDVariable qF = qBhsd.castTo(DataType.FLOAT);
        SDVariable mkF = mkVar.castTo(DataType.FLOAT);

        SDVariable qPast;
        if (crossHead) {
            SDVariable qG = qF.reshape(batchSize, numKvHeads, numGroups, seqLen, headDim);
            SDVariable qFlat = sd.permute(qG, 0, 2, 3, 1, 4)
                    .reshape(batchSize * numGroups * seqLen, (long) numKvHeads * headDim);
            SDVariable outFlat = sd.linalg().mmul(qFlat, mkF, false, true, false);
            qPast = sd.permute(
                    outFlat.reshape(batchSize, numGroups, seqLen, numKvHeads, headDim),
                    0, 3, 1, 2, 4)
                    .reshape(batchSize, numQHeads, seqLen, headDim);
        } else {
            SDVariable qH = sd.permute(
                    qF.reshape(batchSize, numKvHeads, numGroups, seqLen, headDim),
                    1, 0, 2, 3, 4)
                    .reshape(numKvHeads, batchSize * numGroups * seqLen, headDim);
            SDVariable mkT = sd.permute(mkF, 0, 2, 1);
            SDVariable prod = sd.linalg().mmul(qH, mkT);
            qPast = sd.permute(
                    prod.reshape(numKvHeads, batchSize, numGroups, seqLen, headDim),
                    1, 0, 2, 3, 4)
                    .reshape(batchSize, numQHeads, seqLen, headDim);
        }

        if (dynQ != null && dynO != null) {
            SDVariable qh = sd.permute(qF, 1, 0, 2, 3).reshape(numQHeads, batchSize * seqLen, headDim);
            SDVariable res = sd.linalg().mmul(qh, sd.getVariable(p + "dyn_q").castTo(DataType.FLOAT));
            SDVariable dq = sd.linalg().mmul(res, sd.getVariable(p + "dyn_o").castTo(DataType.FLOAT))
                    .reshape(numQHeads, batchSize, seqLen, headDim);
            qPast = qPast.add(sd.permute(dq, 1, 0, 2, 3));
        } else if (gatedDyn && dynqW2 != null) {
            SDVariable qn = rmsNormLast(sd, qF);
            SDVariable qnH = sd.permute(qn, 1, 0, 2, 3).reshape(numQHeads, batchSize * seqLen, headDim);
            SDVariable h1 = sd.linalg().mmul(qnH, sd.getVariable(p + "dynq_w1").castTo(DataType.FLOAT));
            SDVariable h3 = sd.linalg().mmul(qnH, sd.getVariable(p + "dynq_w3").castTo(DataType.FLOAT));
            SDVariable gated = sd.nn().swish(h1).mul(h3);
            SDVariable dq = sd.linalg().mmul(gated, sd.getVariable(p + "dynq_w2").castTo(DataType.FLOAT))
                    .reshape(numQHeads, batchSize, seqLen, headDim);
            qPast = qPast.add(sd.permute(dq, 1, 0, 2, 3));
        }

        return origDt == DataType.FLOAT ? qPast : qPast.castTo(origDt);
    }

    /**
     * Differentiable SameDiff donor output projection {@code O_donor_proj = O_donor @ M_v}
     * for {@code oDonorBhsd [B, H_q, Sq, D]}.
     */
    public SDVariable projectDonorOutput(
            SameDiff sd, String prefix, SDVariable oDonorBhsd, SDVariable qRawBhsd, long batchSize, long seqLen) {
        registerVariables(sd, prefix);
        String p = (prefix != null && !prefix.isEmpty()) ? prefix + "." : "";
        SDVariable mvVar = sd.getVariable(p + "m_v");
        DataType origDt = oDonorBhsd.dataType();
        SDVariable oF = oDonorBhsd.castTo(DataType.FLOAT);
        SDVariable mvF = mvVar.castTo(DataType.FLOAT);

        SDVariable out;
        if (crossHead) {
            SDVariable oG = oF.reshape(batchSize, numKvHeads, numGroups, seqLen, headDim);
            SDVariable oFlat = sd.permute(oG, 0, 2, 3, 1, 4)
                    .reshape(batchSize * numGroups * seqLen, (long) numKvHeads * headDim);
            SDVariable outFlat = sd.linalg().mmul(oFlat, mvF);
            out = sd.permute(
                    outFlat.reshape(batchSize, numGroups, seqLen, numKvHeads, headDim),
                    0, 3, 1, 2, 4)
                    .reshape(batchSize, numQHeads, seqLen, headDim);
        } else {
            SDVariable oH = sd.permute(
                    oF.reshape(batchSize, numKvHeads, numGroups, seqLen, headDim),
                    1, 0, 2, 3, 4)
                    .reshape(numKvHeads, batchSize * numGroups * seqLen, headDim);
            SDVariable prod = sd.linalg().mmul(oH, mvF);
            out = sd.permute(
                    prod.reshape(numKvHeads, batchSize, numGroups, seqLen, headDim),
                    1, 0, 2, 3, 4)
                    .reshape(batchSize, numQHeads, seqLen, headDim);
        }

        if (dynQ != null && dynO != null) {
            SDVariable oh = sd.permute(oF, 1, 0, 2, 3).reshape(numQHeads, batchSize * seqLen, headDim);
            SDVariable res = sd.linalg().mmul(oh, sd.getVariable(p + "dyn_q").castTo(DataType.FLOAT));
            SDVariable delta = sd.linalg().mmul(res, sd.getVariable(p + "dyn_o").castTo(DataType.FLOAT))
                    .reshape(numQHeads, batchSize, seqLen, headDim);
            out = out.add(sd.permute(delta, 1, 0, 2, 3));
        } else if (gatedDyn && dynoW2 != null) {
            SDVariable on = rmsNormLast(sd, oF);
            SDVariable qSrc = qRawBhsd != null ? qRawBhsd.castTo(DataType.FLOAT) : oF;
            SDVariable qn = rmsNormLast(sd, qSrc);
            SDVariable onH = sd.permute(on, 1, 0, 2, 3).reshape(numQHeads, batchSize * seqLen, headDim);
            SDVariable qnH = sd.permute(qn, 1, 0, 2, 3).reshape(numQHeads, batchSize * seqLen, headDim);
            SDVariable g1 = sd.linalg().mmul(onH, sd.getVariable(p + "dyno_w1").castTo(DataType.FLOAT));
            SDVariable gq = sd.linalg().mmul(qnH, sd.getVariable(p + "dyno_wq").castTo(DataType.FLOAT));
            SDVariable delta = sd.linalg().mmul(sd.nn().swish(g1).mul(gq),
                    sd.getVariable(p + "dyno_w2").castTo(DataType.FLOAT))
                    .reshape(numQHeads, batchSize, seqLen, headDim);
            out = out.add(sd.permute(delta, 1, 0, 2, 3));
        }

        return origDt == DataType.FLOAT ? out : out.castTo(origDt);
    }

    /**
     * Eager INDArray query projection {@code Q_past = Q @ M_k^T} for {@code qBhsd [B, H_q, Sq, D]}.
     */
    public INDArray projectQuery(INDArray qBhsd) {
        Preconditions.checkArgument(qBhsd.rank() == 4, "Expected rank-4 [B, H_q, Sq, D], got rank %s", qBhsd.rank());
        long batchSize = qBhsd.size(0);
        long hq = qBhsd.size(1);
        long seqLen = qBhsd.size(2);
        long d = qBhsd.size(3);
        Preconditions.checkArgument(hq == numQHeads && d == headDim,
                "Expected [B, %s, Sq, %s], got %s", numQHeads, headDim, Arrays.toString(qBhsd.shape()));

        DataType origDt = qBhsd.dataType();
        INDArray qF = qBhsd.dataType() == DataType.FLOAT ? qBhsd : qBhsd.castTo(DataType.FLOAT);
        INDArray mkF = mK.dataType() == DataType.FLOAT ? mK : mK.castTo(DataType.FLOAT);

        INDArray qPast;
        if (crossHead) {
            INDArray qG = qF.reshape(batchSize, numKvHeads, numGroups, seqLen, headDim);
            INDArray qFlat = qG.permute(0, 2, 3, 1, 4).dup('c')
                    .reshape(batchSize * numGroups * seqLen, (long) numKvHeads * headDim);
            INDArray outFlat = Nd4j.matmul(qFlat, mkF, false, true, false);
            qPast = outFlat.reshape(batchSize, numGroups, seqLen, numKvHeads, headDim)
                    .permute(0, 3, 1, 2, 4).dup('c')
                    .reshape(batchSize, numQHeads, seqLen, headDim);
        } else {
            INDArray qH = qF.reshape(batchSize, numKvHeads, numGroups, seqLen, headDim)
                    .permute(1, 0, 2, 3, 4).dup('c')
                    .reshape(numKvHeads, batchSize * numGroups * seqLen, headDim);
            INDArray mkT = mkF.permute(0, 2, 1).dup('c');
            INDArray prod = Nd4j.matmul(qH, mkT);
            qPast = prod.reshape(numKvHeads, batchSize, numGroups, seqLen, headDim)
                    .permute(1, 0, 2, 3, 4).dup('c')
                    .reshape(batchSize, numQHeads, seqLen, headDim);
        }

        if (dynQ != null && dynO != null) {
            INDArray qh = qF.permute(1, 0, 2, 3).dup('c').reshape(numQHeads, batchSize * seqLen, headDim);
            INDArray res = Nd4j.matmul(qh, dynQ.castTo(DataType.FLOAT));
            INDArray dq = Nd4j.matmul(res, dynO.castTo(DataType.FLOAT))
                    .reshape(numQHeads, batchSize, seqLen, headDim)
                    .permute(1, 0, 2, 3).dup('c');
            qPast = qPast.add(dq);
        } else if (gatedDyn && dynqW2 != null) {
            INDArray qn = rmsNormLast(qF).permute(1, 0, 2, 3).dup('c')
                    .reshape(numQHeads, batchSize * seqLen, headDim);
            INDArray h1 = Nd4j.matmul(qn, dynqW1.castTo(DataType.FLOAT));
            INDArray h3 = Nd4j.matmul(qn, dynqW3.castTo(DataType.FLOAT));
            INDArray gated = Nd4j.nn().silu(h1).mul(h3);
            INDArray dq = Nd4j.matmul(gated, dynqW2.castTo(DataType.FLOAT))
                    .reshape(numQHeads, batchSize, seqLen, headDim)
                    .permute(1, 0, 2, 3).dup('c');
            qPast = qPast.add(dq);
        }

        return origDt == DataType.FLOAT ? qPast : qPast.castTo(origDt);
    }

    /**
     * Eager INDArray donor output projection {@code O_donor_proj = O_donor @ M_v}.
     */
    public INDArray projectDonorOutput(INDArray oDonorBhsd, INDArray qRawBhsd) {
        Preconditions.checkArgument(oDonorBhsd.rank() == 4,
                "Expected rank-4 [B, H_q, Sq, D], got rank %s", oDonorBhsd.rank());
        long batchSize = oDonorBhsd.size(0);
        long seqLen = oDonorBhsd.size(2);
        DataType origDt = oDonorBhsd.dataType();
        INDArray oF = oDonorBhsd.dataType() == DataType.FLOAT ? oDonorBhsd : oDonorBhsd.castTo(DataType.FLOAT);
        INDArray mvF = mV.dataType() == DataType.FLOAT ? mV : mV.castTo(DataType.FLOAT);

        INDArray out;
        if (crossHead) {
            INDArray oG = oF.reshape(batchSize, numKvHeads, numGroups, seqLen, headDim);
            INDArray oFlat = oG.permute(0, 2, 3, 1, 4).dup('c')
                    .reshape(batchSize * numGroups * seqLen, (long) numKvHeads * headDim);
            INDArray outFlat = Nd4j.matmul(oFlat, mvF);
            out = outFlat.reshape(batchSize, numGroups, seqLen, numKvHeads, headDim)
                    .permute(0, 3, 1, 2, 4).dup('c')
                    .reshape(batchSize, numQHeads, seqLen, headDim);
        } else {
            INDArray oH = oF.reshape(batchSize, numKvHeads, numGroups, seqLen, headDim)
                    .permute(1, 0, 2, 3, 4).dup('c')
                    .reshape(numKvHeads, batchSize * numGroups * seqLen, headDim);
            INDArray prod = Nd4j.matmul(oH, mvF);
            out = prod.reshape(numKvHeads, batchSize, numGroups, seqLen, headDim)
                    .permute(1, 0, 2, 3, 4).dup('c')
                    .reshape(batchSize, numQHeads, seqLen, headDim);
        }

        if (dynQ != null && dynO != null) {
            INDArray oh = oF.permute(1, 0, 2, 3).dup('c').reshape(numQHeads, batchSize * seqLen, headDim);
            INDArray res = Nd4j.matmul(oh, dynQ.castTo(DataType.FLOAT));
            INDArray delta = Nd4j.matmul(res, dynO.castTo(DataType.FLOAT))
                    .reshape(numQHeads, batchSize, seqLen, headDim)
                    .permute(1, 0, 2, 3).dup('c');
            out = out.add(delta);
        } else if (gatedDyn && dynoW2 != null) {
            INDArray on = rmsNormLast(oF).permute(1, 0, 2, 3).dup('c')
                    .reshape(numQHeads, batchSize * seqLen, headDim);
            INDArray qSrc = qRawBhsd != null ? qRawBhsd.castTo(DataType.FLOAT) : oF;
            INDArray qn = rmsNormLast(qSrc).permute(1, 0, 2, 3).dup('c')
                    .reshape(numQHeads, batchSize * seqLen, headDim);
            INDArray g1 = Nd4j.matmul(on, dynoW1.castTo(DataType.FLOAT));
            INDArray gq = Nd4j.matmul(qn, dynoWq.castTo(DataType.FLOAT));
            INDArray delta = Nd4j.matmul(Nd4j.nn().silu(g1).mul(gq), dynoW2.castTo(DataType.FLOAT))
                    .reshape(numQHeads, batchSize, seqLen, headDim)
                    .permute(1, 0, 2, 3).dup('c');
            out = out.add(delta);
        }

        return origDt == DataType.FLOAT ? out : out.castTo(origDt);
    }

    /**
     * Export adapter parameters as contiguous float32 tensors keyed identically to LastKV's
     * {@code lastkv_alphas} format.
     */
    public Map<String, INDArray> exportState(String prefix) {
        String p = (prefix != null && !prefix.isEmpty()) ? prefix + "." : "";
        Map<String, INDArray> out = new LinkedHashMap<>();
        out.put(p + "m_k", mK.castTo(DataType.FLOAT).dup('c'));
        out.put(p + "m_v", mV.castTo(DataType.FLOAT).dup('c'));
        if (dynQ != null) out.put(p + "dyn_q", dynQ.castTo(DataType.FLOAT).dup('c'));
        if (dynO != null) out.put(p + "dyn_o", dynO.castTo(DataType.FLOAT).dup('c'));
        if (dynqW1 != null) out.put(p + "dynq_w1", dynqW1.castTo(DataType.FLOAT).dup('c'));
        if (dynqW3 != null) out.put(p + "dynq_w3", dynqW3.castTo(DataType.FLOAT).dup('c'));
        if (dynqW2 != null) out.put(p + "dynq_w2", dynqW2.castTo(DataType.FLOAT).dup('c'));
        if (dynoW1 != null) out.put(p + "dyno_w1", dynoW1.castTo(DataType.FLOAT).dup('c'));
        if (dynoWq != null) out.put(p + "dyno_wq", dynoWq.castTo(DataType.FLOAT).dup('c'));
        if (dynoW2 != null) out.put(p + "dyno_w2", dynoW2.castTo(DataType.FLOAT).dup('c'));
        return out;
    }

    /**
     * Load adapter parameters exported by {@link #exportState(String)} in-place.
     */
    public void loadExportedState(Map<String, INDArray> state, String prefix) {
        Preconditions.checkNotNull(state, "state map must not be null");
        String p = (prefix != null && !prefix.isEmpty()) ? prefix + "." : "";
        copyIfPresent(state, p + "m_k", mK);
        copyIfPresent(state, p + "m_v", mV);
        copyIfPresent(state, p + "dyn_q", dynQ);
        copyIfPresent(state, p + "dyn_o", dynO);
        copyIfPresent(state, p + "dynq_w1", dynqW1);
        copyIfPresent(state, p + "dynq_w3", dynqW3);
        copyIfPresent(state, p + "dynq_w2", dynqW2);
        copyIfPresent(state, p + "dyno_w1", dynoW1);
        copyIfPresent(state, p + "dyno_wq", dynoWq);
        copyIfPresent(state, p + "dyno_w2", dynoW2);
    }

    private static void copyIfPresent(Map<String, INDArray> state, String key, INDArray target) {
        if (target == null) {
            return;
        }
        INDArray src = state.get(key);
        if (src != null) {
            INDArray casted = src.dataType() == target.dataType() ? src : src.castTo(target.dataType());
            target.assign(casted);
            target.syncToDevice();
        }
    }

    private static SDVariable rmsNormLast(SameDiff sd, SDVariable x) {
        SDVariable meanSq = sd.mean(sd.math().square(x), true, -1);
        return x.mul(sd.math().rsqrt(meanSq.add(RMS_EPS)));
    }

    private static INDArray rmsNormLast(INDArray x) {
        INDArray sq = x.mul(x);
        INDArray meanSq = sq.mean(true, -1);
        INDArray invRms = Nd4j.math().rsqrt(meanSq.add(RMS_EPS));
        return x.mul(invRms);
    }
}
