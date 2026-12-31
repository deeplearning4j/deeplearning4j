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

import lombok.AllArgsConstructor;
import lombok.Getter;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.common.base.Preconditions;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.indexing.NDArrayIndex;
import org.nd4j.linalg.ops.transforms.Transforms;

/**
 * Unified online-softmax Log-Sum-Exp (LSE) merge and multi-zone attention primitives for LastKV.
 *
 * <p>Provides both differentiable SameDiff graph builders ({@link SDVariable}) and eager
 * {@link INDArray} implementations with exact FP32 accumulation, {@code -inf}/NaN empty-row
 * safety guards, GQA head expansion, and both {@link Layout#BHSD} and {@link Layout#BSHD}
 * tensor layouts.</p>
 */
public final class LastKVOps {

    private LastKVOps() {
    }

    /**
     * Attention output tensor layout.
     */
    public enum Layout {
        /** {@code [B, H, Sq, D]} with LSE {@code [B, H, Sq]}. */
        BHSD,
        /** {@code [B, Sq, H, D]} with LSE {@code [B, H, Sq]}. */
        BSHD
    }

    /**
     * Eager pair of attention output and FP32 log-sum-exp.
     */
    @Getter
    @AllArgsConstructor
    public static final class AttentionWithLse {
        private final INDArray output;
        private final INDArray lse;
    }

    /**
     * Differentiable SameDiff pair of attention output and FP32 log-sum-exp.
     */
    @Getter
    @AllArgsConstructor
    public static final class SDAttentionWithLse {
        private final SDVariable output;
        private final SDVariable lse;
    }

    // -------------------------------------------------------------------------
    // Eager INDArray LSE merge (2-way, 3-way, in-place)
    // -------------------------------------------------------------------------

    /**
     * Merge two partial attention outputs {@code (o1 * vScale?, lse1)} and {@code (o2, lse2)}
     * with exact FP32 online-softmax accumulation and {@code -inf}/NaN empty-row guards.
     */
    public static AttentionWithLse mergeLse2Way(
            INDArray o1, INDArray lse1, INDArray o2, INDArray lse2, INDArray vScale, Layout layout) {
        Preconditions.checkNotNull(o1, "o1 must not be null");
        Preconditions.checkNotNull(lse1, "lse1 must not be null");
        Preconditions.checkNotNull(o2, "o2 must not be null");
        Preconditions.checkNotNull(lse2, "lse2 must not be null");
        Preconditions.checkNotNull(layout, "layout must not be null");

        DataType origDt = o1.dataType();
        INDArray l1 = lse1.castTo(DataType.FLOAT);
        INDArray l2 = lse2.castTo(DataType.FLOAT);
        long qLen = layout == Layout.BSHD ? o1.size(1) : o1.size(2);
        INDArray l1Q = (layout == Layout.BSHD && l1.size(2) > qLen)
                ? l1.get(NDArrayIndex.all(), NDArrayIndex.all(), NDArrayIndex.interval(0, qLen))
                : l1;
        INDArray l2Q = (layout == Layout.BSHD && l2.size(2) > qLen)
                ? l2.get(NDArrayIndex.all(), NDArrayIndex.all(), NDArrayIndex.interval(0, qLen))
                : l2;

        INDArray m = Nd4j.base().max(l1Q, l2Q);
        INDArray zerosL = Nd4j.zerosLike(m);
        INDArray onesL = Nd4j.onesLike(m);
        INDArray mFinite = Nd4j.math().isFinite(m);
        INDArray safeM = Nd4j.base().where(m, zerosL, mFinite);

        INDArray f1 = Nd4j.math().isFinite(l1Q);
        INDArray f2 = Nd4j.math().isFinite(l2Q);
        INDArray diff1 = Nd4j.base().where(l1Q.sub(safeM), zerosL, f1);
        INDArray diff2 = Nd4j.base().where(l2Q.sub(safeM), zerosL, f2);
        INDArray w1 = Nd4j.base().where(Transforms.exp(diff1, true), zerosL, f1);
        INDArray w2 = Nd4j.base().where(Transforms.exp(diff2, true), zerosL, f2);

        INDArray denom = w1.add(w2);
        INDArray denomPos = denom.gt(0.0);
        INDArray safeDenom = Nd4j.base().where(denom, onesL, denomPos);
        INDArray a1 = w1.div(safeDenom);
        INDArray a2 = w2.div(safeDenom);

        if (vScale != null) {
            INDArray vs = vScale.castTo(DataType.FLOAT).reshape(1, vScale.length(), 1);
            a1 = a1.mul(vs);
        }

        INDArray negInfL = Nd4j.valueArrayOf(safeM.shape(), Float.NEGATIVE_INFINITY, DataType.FLOAT);
        INDArray lseQ = Nd4j.base().where(safeM.add(Transforms.log(safeDenom, true)), negInfL, denomPos);

        INDArray a1E;
        INDArray a2E;
        INDArray m1;
        INDArray m2;
        INDArray lseOut;
        if (layout == Layout.BSHD) {
            a1E = Nd4j.expandDims(a1.permute(0, 2, 1).dup('c'), -1);
            a2E = Nd4j.expandDims(a2.permute(0, 2, 1).dup('c'), -1);
            m1 = Nd4j.expandDims(w1.gt(0.0).permute(0, 2, 1).dup('c'), -1);
            m2 = Nd4j.expandDims(w2.gt(0.0).permute(0, 2, 1).dup('c'), -1);
            if (l1.size(2) > qLen) {
                lseOut = Nd4j.zerosLike(l1);
                lseOut.get(NDArrayIndex.all(), NDArrayIndex.all(), NDArrayIndex.interval(0, qLen)).assign(lseQ);
            } else {
                lseOut = lseQ;
            }
        } else {
            a1E = Nd4j.expandDims(a1, -1);
            a2E = Nd4j.expandDims(a2, -1);
            m1 = Nd4j.expandDims(w1.gt(0.0), -1);
            m2 = Nd4j.expandDims(w2.gt(0.0), -1);
            lseOut = lseQ;
        }

        INDArray zerosO = Nd4j.zeros(DataType.FLOAT, o1.shape());
        INDArray m1Full = Nd4j.tile(m1, 1, 1, 1, (int) o1.size(3));
        INDArray m2Full = Nd4j.tile(m2, 1, 1, 1, (int) o2.size(3));
        INDArray o1Safe = Nd4j.base().where(o1.castTo(DataType.FLOAT), zerosO, m1Full);
        INDArray o2Safe = Nd4j.base().where(o2.castTo(DataType.FLOAT), zerosO, m2Full);
        INDArray merged = o1Safe.mul(a1E).add(o2Safe.mul(a2E));
        INDArray out = origDt == DataType.FLOAT ? merged : merged.castTo(origDt);
        return new AttentionWithLse(out, lseOut);
    }

    /**
     * In-place variant of {@link #mergeLse2Way} writing into pre-allocated {@code outO} and
     * {@code outLse} buffers (safe even when aliasing {@code o1}/{@code lse1}).
     */
    public static AttentionWithLse mergeLse2WayInPlace(
            INDArray o1,
            INDArray lse1,
            INDArray o2,
            INDArray lse2,
            INDArray vScale,
            Layout layout,
            INDArray outO,
            INDArray outLse) {
        AttentionWithLse res = mergeLse2Way(o1, lse1, o2, lse2, vScale, layout);
        outO.assign(res.getOutput().dataType() == outO.dataType()
                ? res.getOutput()
                : res.getOutput().castTo(outO.dataType()));
        outLse.assign(res.getLse().dataType() == outLse.dataType()
                ? res.getLse()
                : res.getLse().castTo(outLse.dataType()));
        return new AttentionWithLse(outO, outLse);
    }

    /**
     * Merge three partial attention outputs {@code (o1, lse1)}, {@code (o2, lse2)}, {@code (o3, lse3)}.
     */
    public static AttentionWithLse mergeLse3Way(
            INDArray o1, INDArray lse1,
            INDArray o2, INDArray lse2,
            INDArray o3, INDArray lse3,
            Layout layout) {
        Preconditions.checkNotNull(layout, "layout must not be null");
        DataType origDt = o1.dataType();
        INDArray l1 = lse1.castTo(DataType.FLOAT);
        INDArray l2 = lse2.castTo(DataType.FLOAT);
        INDArray l3 = lse3.castTo(DataType.FLOAT);
        long qLen = layout == Layout.BSHD ? o1.size(1) : o1.size(2);
        INDArray l1Q = (layout == Layout.BSHD && l1.size(2) > qLen)
                ? l1.get(NDArrayIndex.all(), NDArrayIndex.all(), NDArrayIndex.interval(0, qLen)) : l1;
        INDArray l2Q = (layout == Layout.BSHD && l2.size(2) > qLen)
                ? l2.get(NDArrayIndex.all(), NDArrayIndex.all(), NDArrayIndex.interval(0, qLen)) : l2;
        INDArray l3Q = (layout == Layout.BSHD && l3.size(2) > qLen)
                ? l3.get(NDArrayIndex.all(), NDArrayIndex.all(), NDArrayIndex.interval(0, qLen)) : l3;

        INDArray m = Nd4j.base().max(Nd4j.base().max(l1Q, l2Q), l3Q);
        INDArray zerosL = Nd4j.zerosLike(m);
        INDArray onesL = Nd4j.onesLike(m);
        INDArray safeM = Nd4j.base().where(m, zerosL, Nd4j.math().isFinite(m));

        INDArray f1 = Nd4j.math().isFinite(l1Q);
        INDArray f2 = Nd4j.math().isFinite(l2Q);
        INDArray f3 = Nd4j.math().isFinite(l3Q);
        INDArray w1 = Nd4j.base().where(Transforms.exp(Nd4j.base().where(l1Q.sub(safeM), zerosL, f1), true), zerosL, f1);
        INDArray w2 = Nd4j.base().where(Transforms.exp(Nd4j.base().where(l2Q.sub(safeM), zerosL, f2), true), zerosL, f2);
        INDArray w3 = Nd4j.base().where(Transforms.exp(Nd4j.base().where(l3Q.sub(safeM), zerosL, f3), true), zerosL, f3);

        INDArray denom = w1.add(w2).add(w3);
        INDArray denomPos = denom.gt(0.0);
        INDArray safeDenom = Nd4j.base().where(denom, onesL, denomPos);
        INDArray a1 = w1.div(safeDenom);
        INDArray a2 = w2.div(safeDenom);
        INDArray a3 = w3.div(safeDenom);

        INDArray negInfL = Nd4j.valueArrayOf(safeM.shape(), Float.NEGATIVE_INFINITY, DataType.FLOAT);
        INDArray lseQ = Nd4j.base().where(safeM.add(Transforms.log(safeDenom, true)), negInfL, denomPos);

        INDArray a1E, a2E, a3E, m1, m2, m3, lseOut;
        if (layout == Layout.BSHD) {
            a1E = Nd4j.expandDims(a1.permute(0, 2, 1).dup('c'), -1);
            a2E = Nd4j.expandDims(a2.permute(0, 2, 1).dup('c'), -1);
            a3E = Nd4j.expandDims(a3.permute(0, 2, 1).dup('c'), -1);
            m1 = Nd4j.expandDims(w1.gt(0.0).permute(0, 2, 1).dup('c'), -1);
            m2 = Nd4j.expandDims(w2.gt(0.0).permute(0, 2, 1).dup('c'), -1);
            m3 = Nd4j.expandDims(w3.gt(0.0).permute(0, 2, 1).dup('c'), -1);
            if (l1.size(2) > qLen) {
                lseOut = Nd4j.zerosLike(l1);
                lseOut.get(NDArrayIndex.all(), NDArrayIndex.all(), NDArrayIndex.interval(0, qLen)).assign(lseQ);
            } else {
                lseOut = lseQ;
            }
        } else {
            a1E = Nd4j.expandDims(a1, -1);
            a2E = Nd4j.expandDims(a2, -1);
            a3E = Nd4j.expandDims(a3, -1);
            m1 = Nd4j.expandDims(w1.gt(0.0), -1);
            m2 = Nd4j.expandDims(w2.gt(0.0), -1);
            m3 = Nd4j.expandDims(w3.gt(0.0), -1);
            lseOut = lseQ;
        }

        int d = (int) o1.size(3);
        INDArray zerosO = Nd4j.zeros(DataType.FLOAT, o1.shape());
        INDArray o1Safe = Nd4j.base().where(o1.castTo(DataType.FLOAT), zerosO, Nd4j.tile(m1, 1, 1, 1, d));
        INDArray o2Safe = Nd4j.base().where(o2.castTo(DataType.FLOAT), zerosO, Nd4j.tile(m2, 1, 1, 1, d));
        INDArray o3Safe = Nd4j.base().where(o3.castTo(DataType.FLOAT), zerosO, Nd4j.tile(m3, 1, 1, 1, d));
        INDArray merged = o1Safe.mul(a1E).add(o2Safe.mul(a2E)).add(o3Safe.mul(a3E));
        INDArray out = origDt == DataType.FLOAT ? merged : merged.castTo(origDt);
        return new AttentionWithLse(out, lseOut);
    }

    // -------------------------------------------------------------------------
    // Eager INDArray GQA SDPA with LSE & Dual-Zone Attention
    // -------------------------------------------------------------------------

    /**
     * Scaled dot-product attention returning {@code (output [B, H_q, Sq, D], lse [B, H_q, Sq] fp32)}.
     * Supports GQA ({@code H_q % H_kv == 0}), causal masking, and boolean or additive masks.
     */
    public static AttentionWithLse sdpaWithLse(
            INDArray qBhsd,
            INDArray kBhsd,
            INDArray vBhsd,
            INDArray attnMask,
            boolean isCausal,
            Double softmaxScale) {
        long batchSize = qBhsd.size(0);
        long hq = qBhsd.size(1);
        long sq = qBhsd.size(2);
        long d = qBhsd.size(3);
        long sk = kBhsd.size(2);
        DataType origDt = qBhsd.dataType();
        double scale = softmaxScale != null ? softmaxScale : (1.0 / Math.sqrt(d));

        INDArray kExp = expandKvHeadsBhsd(hq, kBhsd);
        INDArray vExp = expandKvHeadsBhsd(hq, vBhsd);

        INDArray qF = qBhsd.castTo(DataType.FLOAT);
        INDArray kF = kExp.castTo(DataType.FLOAT);
        INDArray vF = vExp.castTo(DataType.FLOAT);

        INDArray scores = Nd4j.matmul(qF, kF.permute(0, 1, 3, 2).dup('c')).muli(scale);
        if (attnMask != null) {
            INDArray mask4d = expandMaskTo4D(attnMask, batchSize, hq, sq, sk);
            if (attnMask.dataType() == DataType.BOOL) {
                INDArray negInf = Nd4j.valueArrayOf(scores.shape(), Float.NEGATIVE_INFINITY, DataType.FLOAT);
                scores = Nd4j.base().where(scores, negInf, mask4d);
            } else {
                scores = scores.add(mask4d.castTo(DataType.FLOAT));
            }
        } else if (isCausal) {
            INDArray causal = buildCausalMask(sq, sk, sk - sq);
            INDArray causal4d = expandMaskTo4D(causal, batchSize, hq, sq, sk);
            INDArray negInf = Nd4j.valueArrayOf(scores.shape(), Float.NEGATIVE_INFINITY, DataType.FLOAT);
            scores = Nd4j.base().where(scores, negInf, causal4d);
        }

        INDArray lse = logSumExpLastDim(scores);
        INDArray hasValid = Nd4j.math().isFinite(lse);
        INDArray safeLse = Nd4j.base().where(lse, Nd4j.zerosLike(lse), hasValid);
        INDArray shifted = scores.sub(Nd4j.expandDims(safeLse, -1));
        INDArray valid4d = Nd4j.tile(Nd4j.expandDims(hasValid, -1), 1, 1, 1, (int) sk);
        INDArray finiteScores = Nd4j.math().isFinite(scores);
        INDArray activeMask = valid4d.castTo(DataType.FLOAT).mul(finiteScores.castTo(DataType.FLOAT)).gt(0.5);
        INDArray safeShifted = Nd4j.base().where(shifted, Nd4j.zerosLike(shifted), activeMask);
        INDArray probs = Nd4j.base().where(Transforms.exp(safeShifted, true), Nd4j.zerosLike(shifted), activeMask);
        INDArray outF = Nd4j.matmul(probs, vF);
        return new AttentionWithLse(origDt == DataType.FLOAT ? outF : outF.castTo(origDt), lse);
    }

    /**
     * Exact eager 2-zone online-softmax LSE merge combining Own KV and DualSubspace-adapted Donor KV.
     */
    public static INDArray dualZoneCausalAttn(
            INDArray qBhsd,
            INDArray kOwn,
            INDArray vOwn,
            INDArray kDonor,
            INDArray vDonor,
            DualSubspaceAdapter adapter,
            INDArray ownMask,
            INDArray donorMask,
            boolean isCausalOwn) {
        AttentionWithLse own = sdpaWithLse(qBhsd, kOwn, vOwn, ownMask, isCausalOwn && ownMask == null, null);
        if (kDonor == null || vDonor == null || kDonor.size(2) == 0) {
            return own.getOutput();
        }
        INDArray qPast = adapter != null ? adapter.projectQuery(qBhsd) : qBhsd;
        AttentionWithLse don = sdpaWithLse(qPast, kDonor, vDonor, donorMask, false, null);
        INDArray oDon = adapter != null ? adapter.projectDonorOutput(don.getOutput(), qBhsd) : don.getOutput();
        return mergeLse2Way(oDon, don.getLse(), own.getOutput(), own.getLse(), null, Layout.BHSD).getOutput();
    }

    // -------------------------------------------------------------------------
    // Differentiable SameDiff LSE merge & Multi-Zone Attention
    // -------------------------------------------------------------------------

    /**
     * Differentiable SameDiff 2-way online-softmax LSE merge with {@code -inf}/NaN empty-row safety.
     */
    public static SDAttentionWithLse mergeLse2Way(
            SameDiff sd,
            SDVariable o1,
            SDVariable lse1,
            SDVariable o2,
            SDVariable lse2,
            SDVariable vScale,
            Layout layout,
            int headDim) {
        Preconditions.checkNotNull(sd, "SameDiff must not be null");
        Preconditions.checkNotNull(layout, "layout must not be null");
        DataType origDt = o1.dataType();
        SDVariable l1 = lse1.castTo(DataType.FLOAT);
        SDVariable l2 = lse2.castTo(DataType.FLOAT);

        SDVariable m = sd.max(l1, l2);
        SDVariable zerosL = sd.zerosLike(m);
        SDVariable onesL = sd.onesLike(m);
        SDVariable safeM = sd.where(m, zerosL, sd.math().isFinite(m));

        SDVariable f1 = sd.math().isFinite(l1);
        SDVariable f2 = sd.math().isFinite(l2);
        SDVariable diff1 = sd.where(l1.sub(safeM), zerosL, f1);
        SDVariable diff2 = sd.where(l2.sub(safeM), zerosL, f2);
        SDVariable w1 = sd.where(sd.math().exp(diff1), zerosL, f1);
        SDVariable w2 = sd.where(sd.math().exp(diff2), zerosL, f2);

        SDVariable denom = w1.add(w2);
        SDVariable denomPos = denom.gt(0.0);
        SDVariable safeDenom = sd.where(denom, onesL, denomPos);
        SDVariable a1 = w1.div(safeDenom);
        SDVariable a2 = w2.div(safeDenom);

        if (vScale != null) {
            SDVariable vs = vScale.castTo(DataType.FLOAT).reshape(1, -1, 1);
            a1 = a1.mul(vs);
        }

        SDVariable negInfL = sd.stopGradient(onesL.mul(Float.NEGATIVE_INFINITY));
        SDVariable lseOut = sd.where(safeM.add(sd.math().log(safeDenom)), negInfL, denomPos);

        SDVariable a1E;
        SDVariable a2E;
        SDVariable m1;
        SDVariable m2;
        if (layout == Layout.BSHD) {
            a1E = sd.expandDims(sd.permute(a1, 0, 2, 1), -1);
            a2E = sd.expandDims(sd.permute(a2, 0, 2, 1), -1);
            m1 = sd.expandDims(sd.permute(w1.gt(0.0), 0, 2, 1), -1);
            m2 = sd.expandDims(sd.permute(w2.gt(0.0), 0, 2, 1), -1);
        } else {
            a1E = sd.expandDims(a1, -1);
            a2E = sd.expandDims(a2, -1);
            m1 = sd.expandDims(w1.gt(0.0), -1);
            m2 = sd.expandDims(w2.gt(0.0), -1);
        }

        SDVariable zerosO = sd.zerosLike(o1.castTo(DataType.FLOAT));
        SDVariable o1Safe = sd.where(o1.castTo(DataType.FLOAT), zerosO, sd.tile(m1, 1, 1, 1, headDim));
        SDVariable o2Safe = sd.where(o2.castTo(DataType.FLOAT), zerosO, sd.tile(m2, 1, 1, 1, headDim));
        SDVariable merged = o1Safe.mul(a1E).add(o2Safe.mul(a2E));
        return new SDAttentionWithLse(origDt == DataType.FLOAT ? merged : merged.castTo(origDt), lseOut);
    }

    /**
     * Differentiable SameDiff 3-way online-softmax LSE merge.
     */
    public static SDAttentionWithLse mergeLse3Way(
            SameDiff sd,
            SDVariable o1, SDVariable lse1,
            SDVariable o2, SDVariable lse2,
            SDVariable o3, SDVariable lse3,
            Layout layout,
            int headDim) {
        SDAttentionWithLse m12 = mergeLse2Way(sd, o1, lse1, o2, lse2, null, layout, headDim);
        return mergeLse2Way(sd, m12.getOutput(), m12.getLse(), o3, lse3, null, layout, headDim);
    }

    /**
     * Differentiable SameDiff GQA scaled dot-product attention returning {@code (out, lse)}.
     */
    public static SDAttentionWithLse sdpaWithLse(
            SameDiff sd,
            SDVariable qBhsd,
            SDVariable kBhsd,
            SDVariable vBhsd,
            long batchSize,
            int numQHeads,
            int numKvHeads,
            long sq,
            long sk,
            int headDim,
            INDArray attnMask,
            boolean isCausal,
            Double softmaxScale) {
        DataType origDt = qBhsd.dataType();
        double scale = softmaxScale != null ? softmaxScale : (1.0 / Math.sqrt(headDim));

        SDVariable kExp = expandKvHeadsBhsd(sd, kBhsd, batchSize, numQHeads, numKvHeads, sk, headDim);
        SDVariable vExp = expandKvHeadsBhsd(sd, vBhsd, batchSize, numQHeads, numKvHeads, sk, headDim);

        SDVariable qF = qBhsd.castTo(DataType.FLOAT);
        SDVariable kF = kExp.castTo(DataType.FLOAT);
        SDVariable vF = vExp.castTo(DataType.FLOAT);

        SDVariable scores = sd.linalg().mmul(qF, sd.permute(kF, 0, 1, 3, 2)).mul(scale);
        if (attnMask != null) {
            INDArray mask4d = expandMaskTo4D(attnMask, batchSize, numQHeads, sq, sk);
            if (attnMask.dataType() == DataType.BOOL) {
                SDVariable maskVar = sd.constant(mask4d);
                SDVariable negInf = sd.constant(Nd4j.valueArrayOf(
                        new long[]{batchSize, numQHeads, sq, sk}, Float.NEGATIVE_INFINITY, DataType.FLOAT));
                scores = sd.where(scores, negInf, maskVar);
            } else {
                scores = scores.add(sd.constant(mask4d.castTo(DataType.FLOAT)));
            }
        } else if (isCausal) {
            INDArray causal = buildCausalMask(sq, sk, sk - sq);
            SDVariable maskVar = sd.constant(expandMaskTo4D(causal, batchSize, numQHeads, sq, sk));
            SDVariable negInf = sd.constant(Nd4j.valueArrayOf(
                    new long[]{batchSize, numQHeads, sq, sk}, Float.NEGATIVE_INFINITY, DataType.FLOAT));
            scores = sd.where(scores, negInf, maskVar);
        }

        // Numerically stable logsumexp with -inf empty-row safety:
        // Replace -inf with 0 before max/exp on invalid rows, then restore -inf LSE for all-masked rows.
        SDVariable finiteScores = sd.math().isFinite(scores);
        SDVariable anyFinite = sd.sum(finiteScores.castTo(DataType.FLOAT), -1).gt(0.5);
        SDVariable zeros4d = sd.zerosLike(scores);
        SDVariable safeMaxInput = sd.where(scores, sd.constant(Nd4j.valueArrayOf(
                new long[]{batchSize, numQHeads, sq, sk}, -1e30f, DataType.FLOAT)), finiteScores);
        SDVariable rowMax = sd.max(safeMaxInput, true, -1);
        SDVariable safeRowMax = sd.where(rowMax, sd.zerosLike(rowMax), sd.expandDims(anyFinite, -1));
        SDVariable shifted = sd.where(scores.sub(safeRowMax), zeros4d, finiteScores);
        SDVariable expScores = sd.where(sd.math().exp(shifted), zeros4d, finiteScores);
        SDVariable sumExp = sd.sum(expScores, -1);
        SDVariable safeSumExp = sd.where(sumExp, sd.onesLike(sumExp), anyFinite);
        SDVariable negInfLse = sd.stopGradient(sd.onesLike(sumExp).mul(Float.NEGATIVE_INFINITY));
        SDVariable lse = sd.where(sd.squeeze(safeRowMax, -1).add(sd.math().log(safeSumExp)), negInfLse, anyFinite);

        SDVariable probs = expScores.div(sd.expandDims(safeSumExp, -1));
        SDVariable outF = sd.linalg().mmul(probs, vF);
        return new SDAttentionWithLse(origDt == DataType.FLOAT ? outF : outF.castTo(origDt), lse);
    }

    /**
     * Differentiable SameDiff 2-zone causal attention combining own KV and DualSubspace-adapted donor KV.
     */
    public static SDVariable dualZoneCausalAttn(
            SameDiff sd,
            SDVariable qBhsd,
            SDVariable kOwn,
            SDVariable vOwn,
            SDVariable kDonor,
            SDVariable vDonor,
            DualSubspaceAdapter adapter,
            String adapterPrefix,
            long batchSize,
            int numQHeads,
            int numKvHeads,
            long sq,
            long skOwn,
            long skDonor,
            int headDim,
            INDArray ownMask,
            INDArray donorMask,
            boolean isCausalOwn) {
        SDAttentionWithLse own = sdpaWithLse(
                sd, qBhsd, kOwn, vOwn, batchSize, numQHeads, numKvHeads, sq, skOwn, headDim,
                ownMask, isCausalOwn && ownMask == null, null);
        if (kDonor == null || vDonor == null || skDonor == 0) {
            return own.getOutput();
        }
        SDVariable qPast = adapter != null
                ? adapter.projectQuery(sd, adapterPrefix, qBhsd, batchSize, sq)
                : qBhsd;
        SDAttentionWithLse don = sdpaWithLse(
                sd, qPast, kDonor, vDonor, batchSize, numQHeads, numKvHeads, sq, skDonor, headDim,
                donorMask, false, null);
        SDVariable oDon = adapter != null
                ? adapter.projectDonorOutput(sd, adapterPrefix, don.getOutput(), qBhsd, batchSize, sq)
                : don.getOutput();
        return mergeLse2Way(sd, oDon, don.getLse(), own.getOutput(), own.getLse(), null, Layout.BHSD, headDim)
                .getOutput();
    }

    // -------------------------------------------------------------------------
    // Internal helpers
    // -------------------------------------------------------------------------

    static INDArray expandKvHeadsBhsd(long numQHeads, INDArray kvBhsd) {
        long hkv = kvBhsd.size(1);
        if (hkv == numQHeads) {
            return kvBhsd;
        }
        Preconditions.checkArgument(numQHeads % hkv == 0,
                "numQHeads (%s) must be divisible by numKvHeads (%s)", numQHeads, hkv);
        int groups = (int) (numQHeads / hkv);
        return Nd4j.tile(Nd4j.expandDims(kvBhsd, 2), 1, 1, groups, 1, 1)
                .reshape(kvBhsd.size(0), numQHeads, kvBhsd.size(2), kvBhsd.size(3));
    }

    static SDVariable expandKvHeadsBhsd(
            SameDiff sd, SDVariable kvBhsd, long batchSize, int numQHeads, int numKvHeads, long sk, int headDim) {
        if (numKvHeads == numQHeads) {
            return kvBhsd;
        }
        Preconditions.checkArgument(numQHeads % numKvHeads == 0,
                "numQHeads (%s) must be divisible by numKvHeads (%s)", numQHeads, numKvHeads);
        int groups = numQHeads / numKvHeads;
        return sd.tile(sd.expandDims(kvBhsd, 2), 1, 1, groups, 1, 1)
                .reshape(batchSize, numQHeads, sk, headDim);
    }

    public static INDArray buildCausalMask(long sq, long sk, long offset) {
        boolean[][] mask = new boolean[(int) sq][(int) sk];
        for (int i = 0; i < sq; i++) {
            long qPos = i + offset;
            for (int j = 0; j < sk; j++) {
                mask[i][j] = j <= qPos;
            }
        }
        return Nd4j.create(mask);
    }

    private static INDArray expandMaskTo4D(INDArray mask, long b, long h, long sq, long sk) {
        INDArray m = mask;
        while (m.rank() < 4) {
            m = Nd4j.expandDims(m, 0);
        }
        int rb = m.size(0) == 1 ? (int) b : 1;
        int rh = m.size(1) == 1 ? (int) h : 1;
        int rq = m.size(2) == 1 ? (int) sq : 1;
        int rk = m.size(3) == 1 ? (int) sk : 1;
        if (rb > 1 || rh > 1 || rq > 1 || rk > 1) {
            m = Nd4j.tile(m, rb, rh, rq, rk);
        }
        return m;
    }

    static INDArray randnFloat(long seed, long... shape) {
        return Nd4j.randn(Nd4j.getRandomFactory().getNewRandomInstance(seed), shape).castTo(DataType.FLOAT);
    }

    private static INDArray logSumExpLastDim(INDArray scores) {
        INDArray finite = Nd4j.math().isFinite(scores);
        INDArray anyFinite = finite.castTo(DataType.FLOAT).sum(-1).gt(0.5);
        INDArray floor = Nd4j.valueArrayOf(scores.shape(), -1e30f, DataType.FLOAT);
        INDArray safeForMax = Nd4j.base().where(scores, floor, finite);
        INDArray rowMax = safeForMax.max(true, -1);
        INDArray safeMax = Nd4j.base().where(rowMax, Nd4j.zerosLike(rowMax), Nd4j.expandDims(anyFinite, -1));
        INDArray zeros = Nd4j.zerosLike(scores);
        INDArray shifted = Nd4j.base().where(scores.sub(safeMax), zeros, finite);
        INDArray exp = Nd4j.base().where(Transforms.exp(shifted, true), zeros, finite);
        INDArray sumExp = exp.sum(-1);
        INDArray safeSum = Nd4j.base().where(sumExp, Nd4j.onesLike(sumExp), anyFinite);
        INDArray negInf = Nd4j.valueArrayOf(sumExp.shape(), Float.NEGATIVE_INFINITY, DataType.FLOAT);
        INDArray maxSqueezed = safeMax.reshape(sumExp.shape());
        return Nd4j.base().where(maxSqueezed.add(Transforms.log(safeSum, true)), negInf, anyFinite);
    }
}
