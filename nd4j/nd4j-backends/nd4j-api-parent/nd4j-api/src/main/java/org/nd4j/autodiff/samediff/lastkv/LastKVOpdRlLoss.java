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
import lombok.Builder;
import lombok.Data;
import lombok.Getter;
import lombok.NoArgsConstructor;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.common.base.Preconditions;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.indexing.NDArrayIndex;
import org.nd4j.linalg.ops.transforms.Transforms;

import java.io.Serializable;
import java.util.function.Function;

/**
 * Memory-bounded chunked FP32 StableReinforce + Exact {@code (K+1)}-Bucket On-Policy Distillation
 * (OPD) RL loss and zero-extra-VRAM same-weight Full-KV to LastKV OPD-RL step.
 *
 * <p>Extracts compact top-K Full-KV teacher {@code (indices [B, S, K] INT32, logProbs [B, S, K])}
 * in {@code O(chunkTokens * V)} memory, then computes:</p>
 * <ul>
 *   <li>Policy gradient: {@code pg = -(detach(exp(clamp(lp_new - old_lp, -10, 10))) * adv * lp_new)
 *       + betaKlRef * kl_k3}</li>
 *   <li>Exact {@code (K+1)}-bucket forward KL:
 *       {@code sum_{k=1..K} p_t(k) * (lp_t(k) - lp_s(k)) + p_t_rest * (log(p_t_rest) - log(p_s_rest))}</li>
 * </ul>
 */
@Data
@Builder
@NoArgsConstructor
@AllArgsConstructor
public class LastKVOpdRlLoss implements Serializable {
    private static final long serialVersionUID = 1L;

    private static final double MIN_REST_PROB = 1e-12;
    private static final double LOG_RATIO_CLIP = 10.0;

    @Builder.Default
    private int topK = 32;

    @Builder.Default
    private double betaOpd = 0.25;

    @Builder.Default
    private double betaKlRef = 0.0;

    @Builder.Default
    private int chunkTokens = 2048;

    @Builder.Default
    private int ignoreIndex = -100;

    /**
     * Compact Full-KV teacher top-K indices and log-probabilities.
     */
    @Getter
    @AllArgsConstructor
    public static final class TopKTeacherLogProbs {
        /** {@code [B, S, K]} INT32 token indices. */
        private final INDArray indices;
        /** {@code [B, S, K]} FLOAT log-probabilities. */
        private final INDArray logProbs;
    }

    /**
     * Eager OPD-RL loss metrics.
     */
    @Getter
    @AllArgsConstructor
    public static final class EagerOpdResult {
        private final double loss;
        private final double pgLoss;
        private final double opdLoss;
        private final double klK3;
        private final double meanRatio;
    }

    /**
     * Differentiable SameDiff OPD-RL loss outputs.
     */
    @Getter
    @AllArgsConstructor
    public static final class SDOpdResult {
        private final SDVariable loss;
        private final SDVariable pgLoss;
        private final SDVariable opdLoss;
        private final SDVariable klK3;
        private final SDVariable meanRatio;
    }

    /**
     * Extract compact Full-KV teacher top-K {@code (indices [B, S, K] INT32, logProbs [B, S, K] FLOAT)}
     * in {@code O(chunkTokens * V)} memory without materializing {@code [B, S, V]}.
     *
     * @param hiddenStates {@code [B, S, H]}
     * @param lmHeadWeight {@code [V, H]} (PyTorch linear convention)
     * @param lmHeadBias   optional {@code [V]} bias
     */
    public TopKTeacherLogProbs extractTopKTeacherLogProbsChunked(
            INDArray hiddenStates, INDArray lmHeadWeight, INDArray lmHeadBias) {
        Preconditions.checkArgument(hiddenStates.rank() == 3,
                "Expected [B, S, H] hiddenStates, got rank %s", hiddenStates.rank());
        long batchSize = hiddenStates.size(0);
        long seqLen = hiddenStates.size(1);
        long hiddenDim = hiddenStates.size(2);
        long vocabSize = lmHeadWeight.size(0);
        int kEff = (int) Math.min(topK, vocabSize);
        long totalTokens = batchSize * seqLen;

        INDArray hFlat = hiddenStates.castTo(DataType.FLOAT).reshape(totalTokens, hiddenDim);
        INDArray wT = lmHeadWeight.castTo(DataType.FLOAT).transpose();
        INDArray biasF = lmHeadBias != null ? lmHeadBias.castTo(DataType.FLOAT).reshape(1, vocabSize) : null;

        INDArray allIdx = Nd4j.createUninitialized(DataType.INT32, totalTokens, kEff);
        INDArray allLp = Nd4j.createUninitialized(DataType.FLOAT, totalTokens, kEff);

        for (long start = 0; start < totalTokens; start += chunkTokens) {
            long end = Math.min(start + chunkTokens, totalTokens);
            INDArray hChunk = hFlat.get(NDArrayIndex.interval(start, end), NDArrayIndex.all());
            INDArray logits = hChunk.mmul(wT);
            if (biasF != null) {
                logits.addiRowVector(biasF);
            }
            INDArray lse = Nd4j.math().logSumExp(logits, 1).reshape(end - start, 1);
            INDArray[] top = Nd4j.nn().topK(logits, kEff, true);
            INDArray topVals = top[0].castTo(DataType.FLOAT);
            INDArray topIdx = top[1].castTo(DataType.INT32);
            allIdx.get(NDArrayIndex.interval(start, end), NDArrayIndex.all()).assign(topIdx);
            allLp.get(NDArrayIndex.interval(start, end), NDArrayIndex.all()).assign(topVals.sub(lse));
        }

        return new TopKTeacherLogProbs(
                allIdx.reshape(batchSize, seqLen, kEff),
                allLp.reshape(batchSize, seqLen, kEff));
    }

    /**
     * Build a differentiable SameDiff StableReinforce + Exact {@code (K+1)}-Bucket OPD loss graph
     * operating over chunks of size {@code chunkTokens} so peak intermediate logit memory stays
     * bounded to {@code O(chunkTokens * V)}.
     *
     * @param sd            SameDiff graph
     * @param studentHidden {@code [B, S, H]} student hidden states
     * @param lmHeadWeight  {@code [V, H]} LM head weight matrix
     * @param lmHeadBias    optional {@code [V]} bias
     * @param targetIds     {@code [B, S]} target token IDs
     * @param oldLogProbs   {@code [B, S]} rollout log-probabilities
     * @param advantages    {@code [B, S]} token advantages
     * @param teacherTopIdx optional {@code [B, S, K]} INT32 top-K teacher indices
     * @param teacherTopLp  optional {@code [B, S, K]} FLOAT top-K teacher log-probabilities
     * @param batchSize     batch size {@code B}
     * @param seqLen        sequence length {@code S}
     * @param hiddenDim     hidden dimension {@code H}
     * @param vocabSize     vocabulary size {@code V}
     * @param topKDim       {@code K} (ignored if {@code teacherTopIdx == null})
     */
    public SDOpdResult buildChunkedLoss(
            SameDiff sd,
            SDVariable studentHidden,
            SDVariable lmHeadWeight,
            SDVariable lmHeadBias,
            SDVariable targetIds,
            SDVariable oldLogProbs,
            SDVariable advantages,
            SDVariable teacherTopIdx,
            SDVariable teacherTopLp,
            long batchSize,
            long seqLen,
            int hiddenDim,
            int vocabSize,
            int topKDim) {
        long totalTokens = batchSize * seqLen;
        SDVariable hFlat = studentHidden.castTo(DataType.FLOAT).reshape(totalTokens, hiddenDim);
        SDVariable yFlat = targetIds.reshape(totalTokens);
        SDVariable oldFlat = oldLogProbs.castTo(DataType.FLOAT).reshape(totalTokens);
        SDVariable advFlat = advantages.castTo(DataType.FLOAT).reshape(totalTokens);
        SDVariable wT = sd.transpose(lmHeadWeight.castTo(DataType.FLOAT));
        SDVariable bF = lmHeadBias != null ? lmHeadBias.castTo(DataType.FLOAT).reshape(1, vocabSize) : null;

        boolean hasOpd = teacherTopIdx != null && teacherTopLp != null && betaOpd > 0.0 && topKDim > 0;
        SDVariable tiFlat = hasOpd ? teacherTopIdx.reshape(totalTokens, topKDim).castTo(DataType.INT32) : null;
        SDVariable tlFlat = hasOpd ? teacherTopLp.castTo(DataType.FLOAT).reshape(totalTokens, topKDim) : null;

        SDVariable validAll = yFlat.neq(ignoreIndex).castTo(DataType.FLOAT);
        SDVariable validTotal = sd.max(sd.sum(validAll), sd.constant(Nd4j.scalar(DataType.FLOAT, 1.0f)));

        SDVariable pgAccum = null;
        SDVariable opdAccum = null;
        SDVariable klAccum = null;
        SDVariable ratioAccum = null;

        SDVariable zeroScalar = sd.constant(Nd4j.scalar(DataType.FLOAT, 0.0f));
        SDVariable minRestScalar = sd.constant(Nd4j.scalar(DataType.FLOAT, (float) MIN_REST_PROB));

        for (long start = 0; start < totalTokens; start += chunkTokens) {
            int len = (int) Math.min(chunkTokens, totalTokens - start);
            SDVariable hc = sd.slice(hFlat, new int[]{(int) start, 0}, len, hiddenDim);
            SDVariable yc = sd.slice(yFlat, new int[]{(int) start}, len);
            SDVariable oldC = sd.slice(oldFlat, new int[]{(int) start}, len);
            SDVariable advC = sd.slice(advFlat, new int[]{(int) start}, len);

            SDVariable logits = hc.mmul(wT);
            if (bF != null) {
                logits = logits.add(bF);
            }
            SDVariable lse = sd.math().logSumExp(logits, 1); // [len]
            SDVariable validBool = yc.neq(ignoreIndex);
            SDVariable vf = validBool.castTo(DataType.FLOAT);
            SDVariable safeY = sd.where(yc, sd.zerosLike(yc), validBool).castTo(DataType.INT32);

            SDVariable yOneHot = sd.oneHot(safeY, vocabSize).castTo(DataType.FLOAT);
            SDVariable targetLogit = sd.sum(logits.mul(yOneHot), -1);
            SDVariable lpNew = targetLogit.sub(lse);

            SDVariable logRatio = sd.math().clipByValue(lpNew.sub(oldC), -LOG_RATIO_CLIP, LOG_RATIO_CLIP);
            SDVariable ratio = sd.math().exp(logRatio);
            SDVariable klK3 = sd.math().exp(logRatio.neg()).sub(1.0).add(logRatio);
            SDVariable pg = sd.stopGradient(ratio).mul(advC).mul(lpNew).neg();
            if (betaKlRef > 0.0) {
                pg = pg.add(klK3.mul(betaKlRef));
            }

            SDVariable pgSum = sd.sum(pg.mul(vf));
            SDVariable klSum = sd.sum(sd.stopGradient(klK3).mul(vf));
            SDVariable ratSum = sd.sum(sd.stopGradient(ratio).mul(vf));

            SDVariable opdSum;
            if (hasOpd) {
                SDVariable tic = sd.slice(tiFlat, new int[]{(int) start, 0}, len, topKDim);
                SDVariable tlc = sd.slice(tlFlat, new int[]{(int) start, 0}, len, topKDim);
                // Gather student logits at teacher top-K indices via batched gatherNd:
                // row indices [len, K, 1] + col indices [len, K, 1] -> [len, K, 2]
                SDVariable rowIdx = sd.tile(
                        sd.expandDims(sd.range(0.0, (double) len, 1.0, DataType.INT32), 1), 1, topKDim);
                SDVariable gatherIdx = sd.stack(-1, rowIdx, tic);
                SDVariable sTopLogits = sd.gatherNd(logits, gatherIdx); // [len, K]
                SDVariable sTopLp = sTopLogits.sub(sd.expandDims(lse, -1));

                SDVariable pT = sd.math().exp(tlc);
                SDVariable pTRest = sd.max(sd.sum(pT, -1).rsub(1.0), zeroScalar);
                SDVariable lpTRest = sd.math().log(sd.max(pTRest, minRestScalar));

                SDVariable pS = sd.math().exp(sTopLp);
                SDVariable pSRest = sd.max(sd.sum(pS, -1).rsub(1.0), minRestScalar);
                SDVariable lpSRest = sd.math().log(pSRest);

                SDVariable opdTok = sd.sum(pT.mul(tlc.sub(sTopLp)), -1)
                        .add(pTRest.mul(lpTRest.sub(lpSRest)));
                opdSum = sd.sum(sd.max(opdTok, zeroScalar).mul(vf));
            } else {
                opdSum = zeroScalar;
            }

            pgAccum = pgAccum == null ? pgSum : pgAccum.add(pgSum);
            opdAccum = opdAccum == null ? opdSum : opdAccum.add(opdSum);
            klAccum = klAccum == null ? klSum : klAccum.add(klSum);
            ratioAccum = ratioAccum == null ? ratSum : ratioAccum.add(ratSum);
        }

        SDVariable pgLoss = pgAccum.div(validTotal);
        SDVariable opdLoss = opdAccum.div(validTotal);
        SDVariable totalLoss = pgLoss.add(opdLoss.mul(betaOpd));
        SDVariable klMean = klAccum.div(validTotal);
        SDVariable ratioMean = ratioAccum.div(validTotal);

        return new SDOpdResult(
                totalLoss,
                sd.stopGradient(pgLoss),
                sd.stopGradient(opdLoss),
                sd.stopGradient(klMean),
                sd.stopGradient(ratioMean));
    }

    /**
     * Eager chunked FP32 StableReinforce + Exact {@code (K+1)}-Bucket OPD loss evaluation.
     */
    public EagerOpdResult computeChunked(
            INDArray studentHidden,
            INDArray lmHeadWeight,
            INDArray lmHeadBias,
            INDArray targetIds,
            INDArray oldLogProbs,
            INDArray advantages,
            TopKTeacherLogProbs teacherTopK) {
        long batchSize = studentHidden.size(0);
        long seqLen = studentHidden.size(1);
        long hiddenDim = studentHidden.size(2);
        long vocabSize = lmHeadWeight.size(0);
        long totalTokens = batchSize * seqLen;

        INDArray hFlat = studentHidden.castTo(DataType.FLOAT).reshape(totalTokens, hiddenDim);
        INDArray yFlat = targetIds.reshape(totalTokens);
        INDArray oldFlat = oldLogProbs.castTo(DataType.FLOAT).reshape(totalTokens);
        INDArray advFlat = advantages.castTo(DataType.FLOAT).reshape(totalTokens);
        INDArray wT = lmHeadWeight.castTo(DataType.FLOAT).transpose();
        INDArray biasF = lmHeadBias != null ? lmHeadBias.castTo(DataType.FLOAT).reshape(1, vocabSize) : null;

        boolean hasOpd = teacherTopK != null && betaOpd > 0.0;
        int kDim = hasOpd ? (int) teacherTopK.getIndices().size(2) : 0;
        INDArray tiFlat = hasOpd ? teacherTopK.getIndices().reshape(totalTokens, kDim) : null;
        INDArray tlFlat = hasOpd ? teacherTopK.getLogProbs().castTo(DataType.FLOAT).reshape(totalTokens, kDim) : null;

        double pgSum = 0.0;
        double opdSum = 0.0;
        double klSum = 0.0;
        double ratSum = 0.0;
        double validCount = 0.0;

        for (long start = 0; start < totalTokens; start += chunkTokens) {
            long end = Math.min(start + chunkTokens, totalTokens);
            int len = (int) (end - start);
            INDArray hc = hFlat.get(NDArrayIndex.interval(start, end), NDArrayIndex.all());
            INDArray logits = hc.mmul(wT);
            if (biasF != null) {
                logits.addiRowVector(biasF);
            }
            INDArray lse = Nd4j.math().logSumExp(logits, 1);

            for (int i = 0; i < len; i++) {
                int row = (int) (start + i);
                int y = yFlat.getInt(row);
                if (y == ignoreIndex) {
                    continue;
                }
                validCount += 1.0;
                double lseVal = lse.getDouble(i);
                double lpNew = logits.getDouble(i, y) - lseVal;
                double oldVal = oldFlat.getDouble(row);
                double advVal = advFlat.getDouble(row);

                double logRatio = Math.max(-LOG_RATIO_CLIP, Math.min(LOG_RATIO_CLIP, lpNew - oldVal));
                double ratio = Math.exp(logRatio);
                double klK3 = (Math.exp(-logRatio) - 1.0) + logRatio;
                double pg = -(ratio * advVal * lpNew) + (betaKlRef > 0.0 ? betaKlRef * klK3 : 0.0);

                pgSum += pg;
                klSum += klK3;
                ratSum += ratio;

                if (hasOpd) {
                    double ptSum = 0.0;
                    double psSum = 0.0;
                    double topKl = 0.0;
                    for (int k = 0; k < kDim; k++) {
                        int idx = tiFlat.getInt(row, k);
                        double tl = tlFlat.getDouble(row, k);
                        double sl = logits.getDouble(i, idx) - lseVal;
                        double pt = Math.exp(tl);
                        double ps = Math.exp(sl);
                        ptSum += pt;
                        psSum += ps;
                        topKl += pt * (tl - sl);
                    }
                    double ptRest = Math.max(0.0, 1.0 - ptSum);
                    double lpTRest = Math.log(Math.max(ptRest, MIN_REST_PROB));
                    double psRest = Math.max(MIN_REST_PROB, 1.0 - psSum);
                    double lpSRest = Math.log(psRest);
                    double opdTok = Math.max(0.0, topKl + ptRest * (lpTRest - lpSRest));
                    opdSum += opdTok;
                }
            }
        }

        double denom = Math.max(validCount, 1.0);
        double pgLoss = pgSum / denom;
        double opdLoss = opdSum / denom;
        return new EagerOpdResult(
                pgLoss + betaOpd * opdLoss,
                pgLoss,
                opdLoss,
                klSum / denom,
                ratSum / denom);
    }

    /**
     * Zero-extra-VRAM same-weight Full-KV Teacher to LastKV Student OPD-RL step (eager evaluation):
     * runs {@code forwardHiddenFn.apply(true)} to extract compact top-K teacher logprobs, then
     * runs {@code forwardHiddenFn.apply(false)} and computes {@link #computeChunked}.
     */
    public EagerOpdResult sameWeightFullKvToLastKvOpdRlStep(
            Function<Boolean, INDArray> forwardHiddenFn,
            INDArray lmHeadWeight,
            INDArray lmHeadBias,
            INDArray targetIds,
            INDArray oldLogProbs,
            INDArray advantages) {
        INDArray teacherHidden = forwardHiddenFn.apply(Boolean.TRUE);
        TopKTeacherLogProbs topKTeacher = extractTopKTeacherLogProbsChunked(teacherHidden, lmHeadWeight, lmHeadBias);
        INDArray studentHidden = forwardHiddenFn.apply(Boolean.FALSE);
        return computeChunked(
                studentHidden, lmHeadWeight, lmHeadBias, targetIds, oldLogProbs, advantages, topKTeacher);
    }
}
