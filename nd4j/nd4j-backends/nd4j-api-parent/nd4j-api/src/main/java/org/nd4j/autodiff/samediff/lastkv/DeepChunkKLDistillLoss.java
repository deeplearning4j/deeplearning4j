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

import java.io.Serializable;

/**
 * Position-weighted forward KL + optional CE loss emphasizing deep shared-KV chunks.
 *
 * <p>During {@code Full-KV -> 1-KV} post-training distillation, tokens at positions
 * {@code >= 2 * chunkSize} depend directly on the shared donor layer's KV cache. Up-weighting
 * those deep-context positions (default {@code deepChunkWeight = 4.0}) preserves long-horizon
 * coding, agentic, and retrieval accuracy.</p>
 */
@Data
@Builder
@NoArgsConstructor
@AllArgsConstructor
public class DeepChunkKLDistillLoss implements Serializable {
    private static final long serialVersionUID = 1L;

    @Builder.Default
    private double temperature = 1.0;

    @Builder.Default
    private double klWeight = 1.0;

    @Builder.Default
    private double ceWeight = 0.0;

    @Builder.Default
    private int chunkSize = 2048;

    @Builder.Default
    private double deepChunkWeight = 4.0;

    @Builder.Default
    private int ignoreIndex = -100;

    /**
     * Eager scalar breakdown of Deep-Chunk KL + CE distillation loss.
     */
    @Getter
    @AllArgsConstructor
    public static final class EagerResult {
        private final double loss;
        private final double klLoss;
        private final double ceLoss;
    }

    /**
     * Differentiable SameDiff breakdown of Deep-Chunk KL + CE distillation loss.
     */
    @Getter
    @AllArgsConstructor
    public static final class SDResult {
        private final SDVariable loss;
        private final SDVariable klLoss;
        private final SDVariable ceLoss;
    }

    /**
     * Build position weights {@code [B, S]} where positions {@code >= 2 * chunkSize} receive
     * {@code deepChunkWeight} and earlier positions receive {@code 1.0}, zeroed where
     * {@code labels == ignoreIndex}.
     */
    public INDArray buildPositionWeights(long batchSize, long seqLen, INDArray labels, INDArray positions) {
        float[][] w = new float[(int) batchSize][(int) seqLen];
        long threshold = 2L * chunkSize;
        for (int b = 0; b < batchSize; b++) {
            for (int s = 0; s < seqLen; s++) {
                long pos = positions != null ? positions.getLong(b, s) : s;
                float weight = pos >= threshold ? (float) deepChunkWeight : 1.0f;
                if (labels != null && labels.getInt(b, s) == ignoreIndex) {
                    weight = 0.0f;
                }
                w[b][s] = weight;
            }
        }
        return Nd4j.create(w);
    }

    /**
     * Build a differentiable SameDiff Deep-Chunk KL (+ optional CE) loss graph.
     *
     * @param sd            SameDiff graph
     * @param studentLogits {@code [B, S, V]} student logits
     * @param teacherLogits {@code [B, S, V]} teacher logits (detached via {@code stopGradient})
     * @param labels        optional {@code [B, S]} target token IDs
     * @param positions     optional {@code [B, S]} explicit token positions (defaults to {@code 0..S-1})
     * @param batchSize     batch size {@code B}
     * @param seqLen        sequence length {@code S}
     * @param vocabSize     vocabulary size {@code V}
     */
    public SDResult buildLoss(
            SameDiff sd,
            SDVariable studentLogits,
            SDVariable teacherLogits,
            SDVariable labels,
            SDVariable positions,
            long batchSize,
            long seqLen,
            int vocabSize) {
        Preconditions.checkArgument(temperature > 0.0, "temperature must be positive, got %s", temperature);
        Preconditions.checkArgument(chunkSize > 0, "chunkSize must be positive, got %s", chunkSize);

        SDVariable posVar;
        if (positions != null) {
            posVar = positions.castTo(DataType.INT64);
        } else {
            SDVariable seqRange = sd.range(0.0, (double) seqLen, 1.0, DataType.INT64);
            posVar = sd.tile(sd.expandDims(seqRange, 0), (int) batchSize, 1);
        }

        SDVariable deepMask = posVar.gte(2L * chunkSize);
        SDVariable ones = sd.constant(Nd4j.ones(DataType.FLOAT, batchSize, seqLen));
        SDVariable deepW = sd.constant(Nd4j.valueArrayOf(
                new long[]{batchSize, seqLen}, (float) deepChunkWeight, DataType.FLOAT));
        SDVariable posW = sd.where(deepW, ones, deepMask);
        if (labels != null) {
            SDVariable valid = labels.neq(ignoreIndex).castTo(DataType.FLOAT);
            posW = posW.mul(valid);
        }
        SDVariable denom = sd.max(sd.sum(posW), sd.constant(Nd4j.scalar(DataType.FLOAT, 1.0f)));

        SDVariable sF = studentLogits.castTo(DataType.FLOAT);
        SDVariable tF = sd.stopGradient(teacherLogits.castTo(DataType.FLOAT));
        SDVariable sLogP = sd.nn().logSoftmax(sF.div(temperature), -1);
        SDVariable tLogP = sd.nn().logSoftmax(tF.div(temperature), -1);
        SDVariable tProb = sd.math().exp(tLogP);

        SDVariable klTok = sd.sum(tProb.mul(tLogP.sub(sLogP)), -1).mul(temperature * temperature);
        SDVariable klLoss = sd.sum(klTok.mul(posW)).div(denom);

        SDVariable totalLoss = klLoss.mul(klWeight);
        SDVariable ceLoss = sd.constant(Nd4j.scalar(DataType.FLOAT, 0.0f));
        if (ceWeight > 0.0 && labels != null) {
            SDVariable fullLogP = sd.nn().logSoftmax(sF, -1).reshape(batchSize * seqLen, vocabSize);
            SDVariable flatLabels = labels.reshape(batchSize * seqLen);
            SDVariable validMask = flatLabels.neq(ignoreIndex);
            SDVariable safeLabels = sd.where(flatLabels, sd.zerosLike(flatLabels), validMask)
                    .castTo(DataType.INT32);
            SDVariable oneHot = sd.oneHot(safeLabels, vocabSize).castTo(DataType.FLOAT);
            SDVariable ceTok = sd.sum(fullLogP.mul(oneHot), -1).neg().reshape(batchSize, seqLen);
            ceLoss = sd.sum(ceTok.mul(posW)).div(denom);
            totalLoss = totalLoss.add(ceLoss.mul(ceWeight));
        }

        return new SDResult(totalLoss, sd.stopGradient(klLoss), sd.stopGradient(ceLoss));
    }

    /**
     * Eager INDArray evaluation of position-weighted Deep-Chunk KL + optional CE loss.
     */
    public EagerResult compute(
            INDArray studentLogits, INDArray teacherLogits, INDArray labels, INDArray positions) {
        Preconditions.checkArgument(studentLogits.rank() == 3,
                "Expected [B, S, V] studentLogits, got rank %s", studentLogits.rank());
        long batchSize = studentLogits.size(0);
        long seqLen = studentLogits.size(1);
        int vocabSize = (int) studentLogits.size(2);

        INDArray posW = buildPositionWeights(batchSize, seqLen, labels, positions);
        double denom = Math.max(posW.sumNumber().doubleValue(), 1.0);

        INDArray sF = studentLogits.castTo(DataType.FLOAT);
        INDArray tF = teacherLogits.castTo(DataType.FLOAT);
        INDArray sLogP = Nd4j.nn().logSoftmax(sF.div(temperature), -1);
        INDArray tLogP = Nd4j.nn().logSoftmax(tF.div(temperature), -1);
        INDArray tProb = Nd4j.nn().softmax(tF.div(temperature), -1);

        INDArray klTok = tProb.mul(tLogP.sub(sLogP)).sum(-1).muli(temperature * temperature);
        double klLoss = klTok.mul(posW).sumNumber().doubleValue() / denom;

        double ceLoss = 0.0;
        if (ceWeight > 0.0 && labels != null) {
            INDArray fullLogP = Nd4j.nn().logSoftmax(sF, -1);
            double ceWeightedSum = 0.0;
            for (int b = 0; b < batchSize; b++) {
                for (int s = 0; s < seqLen; s++) {
                    int y = labels.getInt(b, s);
                    if (y != ignoreIndex) {
                        double w = posW.getDouble(b, s);
                        ceWeightedSum += (-fullLogP.getDouble(b, s, y)) * w;
                    }
                }
            }
            ceLoss = ceWeightedSum / denom;
        }

        double totalLoss = klWeight * klLoss + ceWeight * ceLoss;
        return new EagerResult(totalLoss, klLoss, ceLoss);
    }
}
