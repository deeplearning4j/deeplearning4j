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
import lombok.extern.slf4j.Slf4j;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.api.OutAndGrad;
import org.nd4j.common.base.Preconditions;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.indexing.NDArrayIndex;
import org.nd4j.linalg.learning.GradientUpdater;
import org.nd4j.linalg.learning.config.Adam;
import org.nd4j.linalg.learning.config.IUpdater;

import java.io.IOException;
import java.nio.file.Path;
import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * End-to-end LastKV Post-Training Pipeline orchestrating:
 * <ol>
 *   <li><b>Stage 1 — Deep-Chunk Forward KL + CE Distillation</b> ({@code Full-KV Teacher -> 1-KV Student}
 *       on the exact same weights, with optional {@link ProgressiveGateScheduler} annealing).</li>
 *   <li><b>Stage 2 — Zero-Extra-VRAM Same-Weight Full-KV &rarr; 1-KV OPD-RL</b>
 *       ({@link LastKVOpdRlLoss}: chunked FP32 StableReinforce + exact {@code (K+1)}-bucket top-K OPD).</li>
 *   <li><b>Stage 3 — White-Box Nullspace Specialist Merging &amp; Portable Export</b>
 *       ({@link LastKVModelMerger} + {@link LastKVRetrofittedModel#exportCheckpoint(Path)}).</li>
 * </ol>
 */
@Slf4j
public class LastKVPostTrainingPipeline {

    /**
     * Metrics returned by a Stage 1 Deep-Chunk KL + CE distillation step.
     */
    @Data
    @Builder
    @NoArgsConstructor
    @AllArgsConstructor
    public static final class DistillStepMetrics {
        private int step;
        private double loss;
        private double klLoss;
        private double ceLoss;
        private double adapterGradNorm;
        private Double overrideAlpha;
    }

    /**
     * Metrics returned by a Stage 2 Same-Weight Full-KV &rarr; 1-KV OPD-RL step.
     */
    @Data
    @Builder
    @NoArgsConstructor
    @AllArgsConstructor
    public static final class OpdStepMetrics {
        private int step;
        private double loss;
        private double pgLoss;
        private double opdLoss;
        private double klK3;
        private double meanRatio;
        private double adapterGradNorm;
    }

    @Getter
    private final LastKVRetrofittedModel model;
    @Getter
    private final IUpdater updaterConfig;
    @Getter
    private final double maxGradNorm;
    @Getter
    private final ProgressiveGateScheduler gateScheduler;

    private final Map<String, GradientUpdater> updaters = new LinkedHashMap<>();
    private int stepCount = 0;

    public LastKVPostTrainingPipeline(LastKVRetrofittedModel model) {
        this(model, new Adam(2e-3), 1.0, null);
    }

    public LastKVPostTrainingPipeline(
            LastKVRetrofittedModel model,
            IUpdater updaterConfig,
            double maxGradNorm,
            ProgressiveGateScheduler gateScheduler) {
        Preconditions.checkNotNull(model, "model must not be null");
        Preconditions.checkNotNull(updaterConfig, "updaterConfig must not be null");
        this.model = model;
        this.updaterConfig = updaterConfig;
        this.maxGradNorm = maxGradNorm;
        this.gateScheduler = gateScheduler;
    }

    /**
     * Stage 1: Execute one same-weight Full-KV Teacher &rarr; 1-KV Student Deep-Chunk KL (+ optional CE)
     * distillation step with real backpropagation and parameter updates.
     */
    public DistillStepMetrics distillStep(INDArray inputIds, DeepChunkKLDistillLoss distillLoss) {
        Preconditions.checkNotNull(inputIds, "inputIds must not be null");
        Preconditions.checkNotNull(distillLoss, "distillLoss must not be null");
        Preconditions.checkArgument(inputIds.rank() == 2 && inputIds.size(1) >= 2,
                "Expected [B, S>=2] inputIds");

        int curStep = stepCount++;
        Double overrideAlpha = gateScheduler != null
                ? gateScheduler.applyToGates(model.getBlendGates().values(), curStep, null)
                : null;

        long batchSize = inputIds.size(0);
        long seqLen = inputIds.size(1);
        long shiftLen = seqLen - 1;
        int vocabSize = model.getModelSpec().getVocabSize();

        // 1. Frozen Full-KV teacher logits on the EXACT same weights
        INDArray teacherFullLogits = model.forwardLogits(inputIds, true);
        INDArray teacherShiftLogits = teacherFullLogits
                .get(NDArrayIndex.all(), NDArrayIndex.interval(0, shiftLen), NDArrayIndex.all()).dup('c');
        INDArray shiftLabels = inputIds.castTo(DataType.INT32)
                .get(NDArrayIndex.all(), NDArrayIndex.interval(1, seqLen)).dup('c');

        // 2. Differentiable LastKV student forward + Deep-Chunk KL + CE loss graph
        SameDiff sd = SameDiff.create();
        try {
            SDVariable idsPh = sd.placeHolder("input_ids", DataType.INT32, batchSize, seqLen);
            SDVariable teacherPh = sd.placeHolder("teacher_logits", DataType.FLOAT, batchSize, shiftLen, vocabSize);
            SDVariable labelsPh = sd.placeHolder("labels", DataType.INT32, batchSize, shiftLen);

            List<String> trainable = model.registerParametersInGraph(sd);
            SDVariable studentHidden = model.buildForwardHiddenGraph(
                    sd, idsPh, batchSize, seqLen, false, overrideAlpha);
            SDVariable studentLogits = model.buildLmHeadLogits(sd, studentHidden, batchSize, seqLen);
            SDVariable studentShift = sd.slice(
                    studentLogits, new int[]{0, 0, 0}, (int) batchSize, (int) shiftLen, vocabSize);

            DeepChunkKLDistillLoss.SDResult lossOut = distillLoss.buildLoss(
                    sd, studentShift, teacherPh, labelsPh, null, batchSize, shiftLen, vocabSize);

            String lossVar = lossOut.getLoss().name();
            String klVar = lossOut.getKlLoss().name();
            String ceVar = lossOut.getCeLoss().name();
            sd.addLossVariable(lossVar);

            Map<String, INDArray> feed = new LinkedHashMap<>();
            feed.put("input_ids", inputIds.castTo(DataType.INT32));
            feed.put("teacher_logits", teacherShiftLogits);
            feed.put("labels", shiftLabels);

            OutAndGrad oag = sd.calculateGradientsAndOutputs(
                    feed, Arrays.asList(lossVar, klVar, ceVar), trainable);

            double lossVal = oag.getOutputs().get(lossVar).meanNumber().doubleValue();
            double klVal = oag.getOutputs().get(klVar).meanNumber().doubleValue();
            double ceVal = oag.getOutputs().get(ceVar).meanNumber().doubleValue();

            double adapterGradNorm = applyUpdates(sd, trainable, oag.getGradients(), curStep);
            return DistillStepMetrics.builder()
                    .step(curStep)
                    .loss(lossVal)
                    .klLoss(klVal)
                    .ceLoss(ceVal)
                    .adapterGradNorm(adapterGradNorm)
                    .overrideAlpha(overrideAlpha)
                    .build();
        } finally {
            // Release per-step native DSP plan / session resources without closing live model arrays
            sd.clearDynamicShapePlanCache();
        }
    }

    /**
     * Stage 2: Execute one zero-extra-VRAM same-weight Full-KV Teacher &rarr; 1-KV Student OPD-RL step
     * (StableReinforce + exact {@code (K+1)}-bucket top-K OPD) with real backpropagation and updates.
     */
    public OpdStepMetrics opdRlStep(
            INDArray inputIds,
            INDArray oldLogProbs,
            INDArray advantages,
            LastKVOpdRlLoss opdLoss) {
        Preconditions.checkNotNull(inputIds, "inputIds must not be null");
        Preconditions.checkNotNull(oldLogProbs, "oldLogProbs must not be null");
        Preconditions.checkNotNull(advantages, "advantages must not be null");
        Preconditions.checkNotNull(opdLoss, "opdLoss must not be null");
        Preconditions.checkArgument(inputIds.rank() == 2 && inputIds.size(1) >= 2,
                "Expected [B, S>=2] inputIds");

        int curStep = stepCount++;
        long batchSize = inputIds.size(0);
        long seqLen = inputIds.size(1);
        long shiftLen = seqLen - 1;
        int hiddenDim = model.getModelSpec().getHiddenSize();
        int vocabSize = model.getModelSpec().getVocabSize();

        INDArray targetIds = inputIds.castTo(DataType.INT32)
                .get(NDArrayIndex.all(), NDArrayIndex.interval(1, seqLen)).dup('c');

        // 1. Frozen Full-KV teacher hidden states -> compact top-K (indices, logprobs) in O(chunk*V)
        INDArray teacherFullHidden = model.forwardHidden(inputIds, true);
        INDArray teacherShiftHidden = teacherFullHidden
                .get(NDArrayIndex.all(), NDArrayIndex.interval(0, shiftLen), NDArrayIndex.all()).dup('c');
        LastKVOpdRlLoss.TopKTeacherLogProbs topKTeacher = opdLoss.extractTopKTeacherLogProbsChunked(
                teacherShiftHidden, model.getLmHeadWeight(), model.getLmHeadBias());
        int kEff = (int) topKTeacher.getIndices().size(2);

        // 2. Differentiable LastKV student hidden + chunked StableReinforce + OPD loss
        SameDiff sd = SameDiff.create();
        try {
            SDVariable idsPh = sd.placeHolder("input_ids", DataType.INT32, batchSize, seqLen);
            SDVariable targetPh = sd.placeHolder("target_ids", DataType.INT32, batchSize, shiftLen);
            SDVariable oldLpPh = sd.placeHolder("old_logprobs", DataType.FLOAT, batchSize, shiftLen);
            SDVariable advPh = sd.placeHolder("advantages", DataType.FLOAT, batchSize, shiftLen);
            SDVariable tiPh = sd.placeHolder("teacher_top_idx", DataType.INT32, batchSize, shiftLen, kEff);
            SDVariable tlPh = sd.placeHolder("teacher_top_lp", DataType.FLOAT, batchSize, shiftLen, kEff);

            List<String> trainable = model.registerParametersInGraph(sd);
            SDVariable studentHidden = model.buildForwardHiddenGraph(sd, idsPh, batchSize, seqLen, false, null);
            SDVariable studentShiftHidden = sd.slice(
                    studentHidden, new int[]{0, 0, 0}, (int) batchSize, (int) shiftLen, hiddenDim);

            SDVariable lmHeadW = sd.getVariable("lm_head.weight");
            SDVariable lmHeadB = sd.hasVariable("lm_head.bias") ? sd.getVariable("lm_head.bias") : null;

            LastKVOpdRlLoss.SDOpdResult opdOut = opdLoss.buildChunkedLoss(
                    sd, studentShiftHidden, lmHeadW, lmHeadB, targetPh, oldLpPh, advPh,
                    tiPh, tlPh, batchSize, shiftLen, hiddenDim, vocabSize, kEff);

            String lossVar = opdOut.getLoss().name();
            String pgVar = opdOut.getPgLoss().name();
            String opdVar = opdOut.getOpdLoss().name();
            String klVar = opdOut.getKlK3().name();
            String ratVar = opdOut.getMeanRatio().name();
            sd.addLossVariable(lossVar);

            Map<String, INDArray> feed = new LinkedHashMap<>();
            feed.put("input_ids", inputIds.castTo(DataType.INT32));
            feed.put("target_ids", targetIds);
            feed.put("old_logprobs", oldLogProbs.castTo(DataType.FLOAT));
            feed.put("advantages", advantages.castTo(DataType.FLOAT));
            feed.put("teacher_top_idx", topKTeacher.getIndices());
            feed.put("teacher_top_lp", topKTeacher.getLogProbs());

            OutAndGrad oag = sd.calculateGradientsAndOutputs(
                    feed, Arrays.asList(lossVar, pgVar, opdVar, klVar, ratVar), trainable);

            double lossVal = oag.getOutputs().get(lossVar).meanNumber().doubleValue();
            double pgVal = oag.getOutputs().get(pgVar).meanNumber().doubleValue();
            double opdVal = oag.getOutputs().get(opdVar).meanNumber().doubleValue();
            double klVal = oag.getOutputs().get(klVar).meanNumber().doubleValue();
            double ratVal = oag.getOutputs().get(ratVar).meanNumber().doubleValue();

            double adapterGradNorm = applyUpdates(sd, trainable, oag.getGradients(), curStep);
            return OpdStepMetrics.builder()
                    .step(curStep)
                    .loss(lossVal)
                    .pgLoss(pgVal)
                    .opdLoss(opdVal)
                    .klK3(klVal)
                    .meanRatio(ratVal)
                    .adapterGradNorm(adapterGradNorm)
                    .build();
        } finally {
            // Release per-step native DSP plan / session resources without closing live model arrays
            sd.clearDynamicShapePlanCache();
        }
    }

    /**
     * Stage 3: Merge two specialist {@link LastKVRetrofittedModel}s onto a base model using
     * nullspace orthogonal grafting + Polyak bus-EMA and load the merged weights into this model.
     */
    public void mergeSpecialistsFrom(
            LastKVRetrofittedModel base,
            LastKVRetrofittedModel primary,
            LastKVRetrofittedModel secondary,
            int rankK,
            double primaryScale,
            double secondaryScale,
            double busEmaWeight) {
        Map<String, INDArray> merged = LastKVModelMerger.mergeLastKvStateDicts(
                base.getAllParameters(),
                primary.getAllParameters(),
                secondary.getAllParameters(),
                rankK,
                primaryScale,
                secondaryScale,
                busEmaWeight);
        model.loadAllParameters(merged);
    }

    public void exportCheckpoint(Path outDir) throws IOException {
        model.exportCheckpoint(outDir);
    }

    private double applyUpdates(
            SameDiff sd, List<String> trainable, Map<String, INDArray> gradients, int step) {
        double adapterGradSq = 0.0;
        for (String paramName : trainable) {
            INDArray rawGrad = gradients.get(paramName);
            if (rawGrad == null) {
                continue;
            }
            INDArray gradCopy = rawGrad.castTo(DataType.FLOAT).dup('c');
            double norm = gradCopy.norm2Number().doubleValue();
            if (!Double.isFinite(norm)) {
                log.warn("Skipping non-finite gradient for parameter {}", paramName);
                continue;
            }
            if (paramName.startsWith("adapters.") || paramName.startsWith("blend_gates.")) {
                adapterGradSq += norm * norm;
            }
            if (maxGradNorm > 0.0 && norm > maxGradNorm) {
                gradCopy.muli(maxGradNorm / norm);
            }
            INDArray paramArr = sd.getVariable(paramName).getArr();
            GradientUpdater gu = updaters.computeIfAbsent(paramName, k -> {
                long stateSize = updaterConfig.stateSize(paramArr.length());
                INDArray stateView = stateSize > 0
                        ? Nd4j.createUninitialized(DataType.FLOAT, 1, stateSize)
                        : Nd4j.empty(DataType.FLOAT);
                return updaterConfig.instantiate(stateView, true);
            });
            gu.applyUpdater(gradCopy, step, 0);
            if (paramArr.dataType() != DataType.FLOAT) {
                paramArr.subi(gradCopy.castTo(paramArr.dataType()));
            } else {
                paramArr.subi(gradCopy);
            }
            paramArr.syncToDevice();
        }
        return Math.sqrt(adapterGradSq);
    }
}
