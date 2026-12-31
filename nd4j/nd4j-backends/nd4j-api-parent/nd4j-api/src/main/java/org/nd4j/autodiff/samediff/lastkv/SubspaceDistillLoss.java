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
import lombok.NoArgsConstructor;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.common.base.Preconditions;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;

import java.io.Serializable;
import java.util.List;

/**
 * Combined logit KL-divergence ({@code T^2}-scaled) + optional cross-entropy + optional
 * attention-output MSE loss for LastKV subspace adapter distillation.
 *
 * <p>Designed for training {@link DualSubspaceAdapter}, {@link KeyRegainAdapter}, and
 * {@link ChunkBlendGate} parameters while keeping the base backbone frozen or lightly unfrozen.</p>
 */
@Data
@Builder
@NoArgsConstructor
@AllArgsConstructor
public class SubspaceDistillLoss implements Serializable {
    private static final long serialVersionUID = 1L;

    @Builder.Default
    private double temperature = 1.0;

    @Builder.Default
    private double klWeight = 1.0;

    @Builder.Default
    private double ceWeight = 0.0;

    @Builder.Default
    private double attnMseWeight = 0.0;

    @Builder.Default
    private int ignoreIndex = -100;

    /**
     * Build a differentiable SameDiff scalar loss for subspace distillation.
     *
     * @param sd              SameDiff graph
     * @param studentLogits   student logits {@code [B, S, V]} or {@code [N, V]}
     * @param teacherLogits   teacher logits (detached via {@code stopGradient})
     * @param labels          optional integer labels ({@code [B, S]} or {@code [N]}), may be null
     * @param vocabSize       vocabulary size {@code V} (required when {@code ceWeight > 0 && labels != null})
     * @param studentAttnOuts optional list of student attention outputs
     * @param teacherAttnOuts optional list of teacher attention outputs
     * @return scalar loss variable
     */
    public SDVariable buildLoss(
            SameDiff sd,
            SDVariable studentLogits,
            SDVariable teacherLogits,
            SDVariable labels,
            int vocabSize,
            List<SDVariable> studentAttnOuts,
            List<SDVariable> teacherAttnOuts) {
        Preconditions.checkArgument(temperature > 0.0, "temperature must be positive, got %s", temperature);
        SDVariable sF = studentLogits.castTo(DataType.FLOAT);
        SDVariable tF = sd.stopGradient(teacherLogits.castTo(DataType.FLOAT));

        SDVariable sLogP = sd.nn().logSoftmax(sF.div(temperature), -1);
        SDVariable tLogP = sd.nn().logSoftmax(tF.div(temperature), -1);
        SDVariable tProb = sd.math().exp(tLogP);
        // batchmean over leading dims (sum over vocab, mean over token positions)
        SDVariable klPerToken = sd.sum(tProb.mul(tLogP.sub(sLogP)), -1).mul(temperature * temperature);
        SDVariable klLoss = sd.mean(klPerToken);
        SDVariable loss = klLoss.mul(klWeight);

        if (ceWeight > 0.0 && labels != null) {
            Preconditions.checkArgument(vocabSize > 0, "vocabSize must be positive when ceWeight > 0");
            SDVariable logP = sd.nn().logSoftmax(sF, -1);
            SDVariable flatLogP = logP.reshape(-1, vocabSize);
            SDVariable flatLabels = labels.reshape(-1);
            SDVariable valid = flatLabels.neq(ignoreIndex).castTo(DataType.FLOAT);
            SDVariable safeLabels = sd.where(flatLabels, sd.zerosLike(flatLabels), flatLabels.neq(ignoreIndex))
                    .castTo(DataType.INT32);
            SDVariable oneHot = sd.oneHot(safeLabels, vocabSize).castTo(DataType.FLOAT);
            SDVariable nll = sd.sum(flatLogP.mul(oneHot), -1).neg();
            SDVariable denom = sd.max(sd.sum(valid), sd.constant(Nd4j.scalar(DataType.FLOAT, 1.0f)));
            SDVariable ceLoss = sd.sum(nll.mul(valid)).div(denom);
            loss = loss.add(ceLoss.mul(ceWeight));
        }

        if (attnMseWeight > 0.0 && studentAttnOuts != null && teacherAttnOuts != null && !studentAttnOuts.isEmpty()) {
            int n = Math.min(studentAttnOuts.size(), teacherAttnOuts.size());
            SDVariable mseTotal = null;
            for (int i = 0; i < n; i++) {
                SDVariable sOut = studentAttnOuts.get(i).castTo(DataType.FLOAT);
                SDVariable tOut = sd.stopGradient(teacherAttnOuts.get(i).castTo(DataType.FLOAT));
                SDVariable mse = sd.mean(sd.math().squaredDifference(sOut, tOut));
                mseTotal = mseTotal == null ? mse : mseTotal.add(mse);
            }
            if (mseTotal != null) {
                loss = loss.add(mseTotal.div((double) n).mul(attnMseWeight));
            }
        }

        return loss;
    }

    /**
     * Eager INDArray evaluation of {@link SubspaceDistillLoss}.
     */
    public double compute(
            INDArray studentLogits,
            INDArray teacherLogits,
            INDArray labels,
            List<INDArray> studentAttnOuts,
            List<INDArray> teacherAttnOuts) {
        Preconditions.checkArgument(temperature > 0.0, "temperature must be positive, got %s", temperature);
        INDArray sF = studentLogits.castTo(DataType.FLOAT);
        INDArray tF = teacherLogits.castTo(DataType.FLOAT);

        INDArray sLogP = Nd4j.nn().logSoftmax(sF.div(temperature), -1);
        INDArray tLogP = Nd4j.nn().logSoftmax(tF.div(temperature), -1);
        INDArray tProb = Nd4j.nn().softmax(tF.div(temperature), -1);
        double kl = tProb.mul(tLogP.sub(sLogP)).sum(-1).meanNumber().doubleValue() * (temperature * temperature);
        double total = klWeight * kl;

        if (ceWeight > 0.0 && labels != null) {
            int vocab = (int) sF.size(sF.rank() - 1);
            INDArray logP = Nd4j.nn().logSoftmax(sF, -1).reshape(-1, vocab);
            INDArray flatLabels = labels.reshape(-1);
            int n = (int) flatLabels.length();
            double ceSum = 0.0;
            double validCnt = 0.0;
            for (int i = 0; i < n; i++) {
                int y = flatLabels.getInt(i);
                if (y != ignoreIndex) {
                    ceSum += -logP.getDouble(i, y);
                    validCnt += 1.0;
                }
            }
            total += ceWeight * (ceSum / Math.max(validCnt, 1.0));
        }

        if (attnMseWeight > 0.0 && studentAttnOuts != null && teacherAttnOuts != null && !studentAttnOuts.isEmpty()) {
            int n = Math.min(studentAttnOuts.size(), teacherAttnOuts.size());
            double mseSum = 0.0;
            for (int i = 0; i < n; i++) {
                INDArray diff = studentAttnOuts.get(i).castTo(DataType.FLOAT)
                        .sub(teacherAttnOuts.get(i).castTo(DataType.FLOAT));
                mseSum += diff.mul(diff).meanNumber().doubleValue();
            }
            total += attnMseWeight * (mseSum / n);
        }

        return total;
    }
}
