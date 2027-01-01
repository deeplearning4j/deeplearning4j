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

package org.nd4j.autodiff.samediff;

import lombok.Getter;
import lombok.extern.slf4j.Slf4j;
import org.nd4j.autodiff.samediff.api.OutAndGrad;
import org.nd4j.autodiff.samediff.config.DistillationConfig;
import org.nd4j.autodiff.samediff.config.DistillationConfig.DistillationType;
import org.nd4j.common.base.Preconditions;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.learning.GradientUpdater;
import org.nd4j.linalg.learning.config.Adam;
import org.nd4j.linalg.learning.config.IUpdater;

import java.util.ArrayList;
import java.util.Collections;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;

/**
 * Knowledge Distillation Trainer for SameDiff models.
 *
 * <p>Orchestrates end-to-end teacher-student distillation with real backpropagation,
 * DSP plan reuse across steps (including dynamic temperature annealing via a scalar
 * placeholder), and device-safe weight updates:</p>
 * <ul>
 *   <li>Standard Hinton-style KD (logit-level KL divergence with {@code T^2} scaling)</li>
 *   <li>Feature-level distillation (intermediate layer MSE matching, with automatic
 *       learned linear projection when student and teacher hidden dimensions differ)</li>
 *   <li>Attention distillation (attention map MSE matching)</li>
 *   <li>Combined weighted distillation loss</li>
 *   <li>Progressive distillation (temperature annealing without DSP plan recompilation)</li>
 *   <li>Online self-distillation with EMA teacher updates</li>
 * </ul>
 *
 * Adam Gibson
 */
@Slf4j
public class DistillationTrainer {

    private static final String KD_TEMP_PLACEHOLDER = "_kd_temperature";
    private static final String KD_TEACHER_LOGITS_PLACEHOLDER = "_kd_teacher_logits";
    private static final String KD_TEACHER_FEAT_PREFIX = "_kd_teacher_feat_";
    private static final String KD_TEACHER_ATTN_PREFIX = "_kd_teacher_attn_";
    private static final String KD_LOSS_VAR = "_kd_total_loss";

    @Getter
    private final SameDiff studentModel;

    @Getter
    private final SameDiff teacherModel;

    @Getter
    private final DistillationConfig config;

    private final IUpdater updaterConfig;

    private boolean trainingInitialized = false;
    private List<String> trainableParams;
    private Map<String, GradientUpdater> updaters;
    private Map<String, INDArray> masterWeights;
    private final Map<String, String> featurePlaceholderByTeacherVar = new LinkedHashMap<>();
    private final Map<String, String> attentionPlaceholderByTeacherVar = new LinkedHashMap<>();
    private final Map<String, String> featureTeacherByStudentVar = new LinkedHashMap<>();
    private final Map<String, String> attentionTeacherByStudentVar = new LinkedHashMap<>();
    private boolean usesLogitKd = false;
    private int totalSteps = 0;
    private int totalEpochs = 0;

    /**
     * Create a distillation trainer using Adam with the {@link DistillationConfig} learning rate.
     *
     * @param studentModel The student model (will be trained)
     * @param teacherModel The teacher model (frozen, used for generating soft targets)
     * @param config       The distillation configuration
     */
    public DistillationTrainer(SameDiff studentModel, SameDiff teacherModel, DistillationConfig config) {
        this(studentModel, teacherModel, config, new Adam(config.getLearningRate()));
    }

    /**
     * Create a distillation trainer with a custom {@link IUpdater}.
     *
     * @param studentModel  The student model (will be trained)
     * @param teacherModel  The teacher model (frozen, used for generating soft targets)
     * @param config        The distillation configuration
     * @param updaterConfig Optimizer configuration applied to student parameters
     */
    public DistillationTrainer(SameDiff studentModel, SameDiff teacherModel,
                               DistillationConfig config, IUpdater updaterConfig) {
        Preconditions.checkNotNull(studentModel, "Student model must not be null");
        Preconditions.checkNotNull(teacherModel, "Teacher model must not be null");
        Preconditions.checkNotNull(config, "Distillation config must not be null");
        Preconditions.checkNotNull(updaterConfig, "Updater config must not be null");

        this.studentModel = studentModel;
        this.teacherModel = teacherModel;
        this.config = config;
        this.updaterConfig = updaterConfig;
    }

    /**
     * Perform a single distillation training step: run frozen teacher forward pass,
     * execute student forward + backward pass through DSP, and update student parameters.
     *
     * @param inputs Input data (will be fed to both teacher and student)
     * @return The total distillation loss for this step
     */
    public double trainStep(Map<String, INDArray> inputs) {
        totalSteps++;

        // 1. Frozen teacher forward pass
        Map<String, INDArray> teacherOutputs = getTeacherOutputs(inputs);

        // 2. Lazily build differentiable KD loss graph inside studentModel on first step
        initTraining(inputs, teacherOutputs);

        // 3. Assemble placeholders (student inputs + detached teacher targets + scalar temperature)
        Map<String, INDArray> placeholders = buildDistillationPlaceholders(inputs, teacherOutputs);

        // 4. Forward + backward pass through DSP (gradFn reuses its native plan across steps)
        OutAndGrad oag = studentModel.calculateGradientsAndOutputs(
                placeholders,
                Collections.singletonList(KD_LOSS_VAR),
                trainableParams
        );

        double lossValue = oag.getOutputs().get(KD_LOSS_VAR).meanNumber().doubleValue();

        // 5. Apply gradient clipping, updater, and device-synced weight updates
        //    (using FP32 master weights for HALF/BFLOAT16 parameters)
        for (String paramName : trainableParams) {
            INDArray rawGrad = oag.getGradients().get(paramName);
            if (rawGrad == null) {
                continue;
            }
            INDArray paramArr = studentModel.getVariable(paramName).getArr();
            if (paramArr == null) {
                continue;
            }
            DataType paramDtype = paramArr.dataType();
            DataType updaterDtype = SameDiff.resolveUpdaterDataType(paramDtype, null);
            INDArray gradCopy = rawGrad.dataType() == updaterDtype ? rawGrad.dup() : rawGrad.castTo(updaterDtype);
            try {
                clipGradientsInPlace(gradCopy);
                GradientUpdater gu = updaters.get(paramName);
                if (gu != null) {
                    gu.applyUpdater(gradCopy, totalSteps, totalEpochs);
                }
                if (updaterDtype != paramDtype) {
                    INDArray master = masterWeights.get(paramName);
                    if (master == null || master.wasClosed()) {
                        master = paramArr.castTo(updaterDtype);
                        masterWeights.put(paramName, master);
                    }
                    master.subi(gradCopy);
                    INDArray narrowed = master.castTo(paramDtype);
                    try {
                        paramArr.assign(narrowed);
                    } finally {
                        if (!narrowed.wasClosed()) {
                            narrowed.close();
                        }
                    }
                } else {
                    paramArr.subi(gradCopy);
                }
                paramArr.syncToDevice();
            } finally {
                if (!gradCopy.wasClosed()) {
                    gradCopy.close();
                }
            }
        }

        return lossValue;
    }

    /**
     * Evaluate the distillation loss on the given inputs without updating student weights.
     *
     * @param inputs Input data for teacher and student
     * @return The current distillation loss
     */
    public double evalLoss(Map<String, INDArray> inputs) {
        Map<String, INDArray> teacherOutputs = getTeacherOutputs(inputs);
        initTraining(inputs, teacherOutputs);
        Map<String, INDArray> placeholders = buildDistillationPlaceholders(inputs, teacherOutputs);
        return studentModel.outputSingle(placeholders, KD_LOSS_VAR).meanNumber().doubleValue();
    }

    /**
     * Lazily construct the differentiable KD loss subgraph inside {@code studentModel},
     * register all trainable student parameters as DSP-mutable, and initialize updaters.
     */
    private void initTraining(Map<String, INDArray> inputs, Map<String, INDArray> teacherOutputs) {
        if (trainingInitialized) {
            return;
        }

        DistillationType type = config.getDistillationType();
        boolean includeLogit = (type == DistillationType.LOGIT_KD || type == DistillationType.COMBINED)
                && config.getStudentLogitVariable() != null
                && config.getTeacherLogitVariable() != null;
        boolean includeFeature = (type == DistillationType.FEATURE_KD || type == DistillationType.COMBINED)
                && config.getFeatureLayerMappings() != null
                && !config.getFeatureLayerMappings().isEmpty();
        boolean includeAttention = (type == DistillationType.ATTENTION_KD || type == DistillationType.COMBINED)
                && config.getAttentionLayerMappings() != null
                && !config.getAttentionLayerMappings().isEmpty();

        Preconditions.checkState(includeLogit || includeFeature || includeAttention,
                "DistillationConfig (%s) has no configured logit, feature, or attention mappings", type);

        // Probe student shapes once when feature mappings exist so we can insert a learned
        // projection matrix whenever student and teacher feature widths differ.
        Map<String, INDArray> studentProbe = Collections.emptyMap();
        if (includeFeature) {
            String[] studentFeatVars = config.getFeatureLayerMappings().keySet().toArray(new String[0]);
            Map<String, INDArray> studentOnlyInputs = filterPlaceholdersForModel(studentModel, inputs);
            studentProbe = studentModel.output(studentOnlyInputs, studentFeatVars);
        }

        // Invalidate any stale grad function and plans before appending KD loss ops
        studentModel.invalidateGradFunction();

        SDVariable totalLoss = null;

        if (includeLogit) {
            usesLogitKd = true;
            SDVariable studentLogits = studentModel.getVariable(config.getStudentLogitVariable());
            Preconditions.checkState(studentLogits != null,
                    "Student logit variable '%s' not found in studentModel", config.getStudentLogitVariable());
            INDArray teacherLogitsSample = teacherOutputs.get(config.getTeacherLogitVariable());
            Preconditions.checkState(teacherLogitsSample != null,
                    "Teacher logit variable '%s' was not produced by teacherModel", config.getTeacherLogitVariable());

            DataType rawDt = studentLogits.dataType() != null && studentLogits.dataType().isFPType()
                    ? studentLogits.dataType() : DataType.FLOAT;
            DataType dt = (rawDt == DataType.HALF || rawDt == DataType.BFLOAT16) ? DataType.FLOAT : rawDt;
            SDVariable studentLogitsFp = studentLogits.dataType() == dt
                    ? studentLogits : studentLogits.castTo("_kd_student_logits_fp", dt);
            long[] teacherPlaceholderShape = dynamicBatchShape(teacherLogitsSample.shape());
            SDVariable teacherLogitsPh = studentModel.placeHolder(KD_TEACHER_LOGITS_PLACEHOLDER, dt, teacherPlaceholderShape);
            SDVariable tempPh = studentModel.placeHolder(KD_TEMP_PLACEHOLDER, dt, 1L);

            SDVariable scaledStudent = studentLogitsFp.div("_kd_scaled_student_logits", tempPh);
            SDVariable scaledTeacher = teacherLogitsPh.div("_kd_scaled_teacher_logits", tempPh);
            SDVariable teacherProbs = studentModel.nn().softmax("_kd_teacher_probs", scaledTeacher, -1);
            SDVariable teacherLogProbs = studentModel.nn().logSoftmax("_kd_teacher_log_probs", scaledTeacher, -1);
            SDVariable studentLogProbs = studentModel.nn().logSoftmax("_kd_student_log_probs", scaledStudent, -1);

            // Hinton KL divergence: T^2 * mean(sum_{-1}(p_T * (log p_T - log p_S)))
            SDVariable klPerToken = teacherProbs.mul("_kd_kl_term", teacherLogProbs.sub("_kd_log_diff", studentLogProbs))
                    .sum("_kd_kl_sum", false, -1);
            SDVariable logitKdLoss = klPerToken.mean("_kd_kl_mean")
                    .mul("_kd_kl_temp_scaled", tempPh.mul("_kd_temp_sq", tempPh));

            double weight = (type == DistillationType.COMBINED) ? config.getLogitLossWeight() : 1.0;
            SDVariable weightedLogit = (weight != 1.0)
                    ? logitKdLoss.mul("_kd_weighted_logit", weight) : logitKdLoss;
            totalLoss = weightedLogit;
        }

        if (includeFeature) {
            SDVariable featureLossSum = null;
            int idx = 0;
            for (Map.Entry<String, String> entry : config.getFeatureLayerMappings().entrySet()) {
                String studentVarName = entry.getKey();
                String teacherVarName = entry.getValue();
                SDVariable studentFeat = studentModel.getVariable(studentVarName);
                Preconditions.checkState(studentFeat != null,
                        "Student feature variable '%s' not found in studentModel", studentVarName);
                INDArray teacherSample = teacherOutputs.get(teacherVarName);
                Preconditions.checkState(teacherSample != null,
                        "Teacher feature variable '%s' was not produced by teacherModel", teacherVarName);

                DataType dt = studentFeat.dataType() != null && studentFeat.dataType().isFPType()
                        ? studentFeat.dataType() : DataType.FLOAT;
                String phName = KD_TEACHER_FEAT_PREFIX + idx;
                featurePlaceholderByTeacherVar.put(teacherVarName, phName);
                featureTeacherByStudentVar.put(studentVarName, teacherVarName);
                SDVariable teacherFeatPh = studentModel.placeHolder(phName, dt, dynamicBatchShape(teacherSample.shape()));

                SDVariable alignedStudent = studentFeat;
                INDArray studentSample = studentProbe.get(studentVarName);
                if (studentSample != null) {
                    long sLast = studentSample.size(studentSample.rank() - 1);
                    long tLast = teacherSample.size(teacherSample.rank() - 1);
                    if (sLast != tLast) {
                        double bound = Math.sqrt(2.0 / sLast);
                        INDArray projInit = Nd4j.randn(dt, sLast, tLast).muli(bound);
                        SDVariable projW = studentModel.var("_kd_feat_proj_" + idx, projInit);
                        alignedStudent = studentModel.mmul("_kd_feat_aligned_" + idx, studentFeat, projW);
                    }
                }

                SDVariable diff = alignedStudent.sub("_kd_feat_diff_" + idx, teacherFeatPh);
                SDVariable mse = diff.mul("_kd_feat_sq_" + idx, diff).mean("_kd_feat_mse_" + idx);
                featureLossSum = (featureLossSum == null) ? mse : featureLossSum.add("_kd_feat_acc_" + idx, mse);
                idx++;
            }

            if (featureLossSum != null) {
                SDVariable featureLoss = (idx > 1)
                        ? featureLossSum.div("_kd_feat_avg", (double) idx) : featureLossSum;
                double weight = (type == DistillationType.COMBINED) ? config.getFeatureLossWeight() : 1.0;
                SDVariable weightedFeat = (weight != 1.0)
                        ? featureLoss.mul("_kd_weighted_feat", weight) : featureLoss;
                totalLoss = (totalLoss == null) ? weightedFeat : totalLoss.add("_kd_add_feat", weightedFeat);
            }
        }

        if (includeAttention) {
            SDVariable attnLossSum = null;
            int idx = 0;
            for (Map.Entry<String, String> entry : config.getAttentionLayerMappings().entrySet()) {
                String studentVarName = entry.getKey();
                String teacherVarName = entry.getValue();
                SDVariable studentAttn = studentModel.getVariable(studentVarName);
                Preconditions.checkState(studentAttn != null,
                        "Student attention variable '%s' not found in studentModel", studentVarName);
                INDArray teacherSample = teacherOutputs.get(teacherVarName);
                Preconditions.checkState(teacherSample != null,
                        "Teacher attention variable '%s' was not produced by teacherModel", teacherVarName);

                DataType dt = studentAttn.dataType() != null && studentAttn.dataType().isFPType()
                        ? studentAttn.dataType() : DataType.FLOAT;
                String phName = KD_TEACHER_ATTN_PREFIX + idx;
                attentionPlaceholderByTeacherVar.put(teacherVarName, phName);
                attentionTeacherByStudentVar.put(studentVarName, teacherVarName);
                SDVariable teacherAttnPh = studentModel.placeHolder(phName, dt, dynamicBatchShape(teacherSample.shape()));

                SDVariable diff = studentAttn.sub("_kd_attn_diff_" + idx, teacherAttnPh);
                SDVariable mse = diff.mul("_kd_attn_sq_" + idx, diff).mean("_kd_attn_mse_" + idx);
                attnLossSum = (attnLossSum == null) ? mse : attnLossSum.add("_kd_attn_acc_" + idx, mse);
                idx++;
            }

            if (attnLossSum != null) {
                SDVariable attnLoss = (idx > 1)
                        ? attnLossSum.div("_kd_attn_avg", (double) idx) : attnLossSum;
                double weight = (type == DistillationType.COMBINED) ? config.getAttentionLossWeight() : 1.0;
                SDVariable weightedAttn = (weight != 1.0)
                        ? attnLoss.mul("_kd_weighted_attn", weight) : attnLoss;
                totalLoss = (totalLoss == null) ? weightedAttn : totalLoss.add("_kd_add_attn", weightedAttn);
            }
        }

        totalLoss.rename(KD_LOSS_VAR);
        studentModel.setLossVariables(KD_LOSS_VAR);

        // Collect trainable student parameters (including any auto-created feature projection weights)
        trainableParams = new ArrayList<>();
        for (SDVariable v : studentModel.variables()) {
            if (v.getVariableType() == VariableType.VARIABLE && v.dataType() != null && v.dataType().isFPType()) {
                trainableParams.add(v.name());
            }
        }

        // Initialize per-parameter updaters (FP32 state + master weights for HALF/BFLOAT16)
        updaters = new LinkedHashMap<>();
        masterWeights = new LinkedHashMap<>();
        for (String paramName : trainableParams) {
            INDArray param = studentModel.getVariable(paramName).getArr();
            if (param == null) {
                continue;
            }
            DataType dt = SameDiff.resolveUpdaterDataType(param.dataType(), null);
            long stateSize = updaterConfig.stateSize(param.length());
            INDArray stateView = stateSize > 0
                    ? Nd4j.createUninitialized(dt, 1, stateSize)
                    : Nd4j.empty(dt);
            updaters.put(paramName, updaterConfig.instantiate(stateView, true));
            if (dt != param.dataType()) {
                masterWeights.put(paramName, param.castTo(dt));
            }
        }

        // Mark student parameters mutable on studentModel (and recursively on gradFn)
        // so DSP plans never constant-fold weights across trainStep() calls.
        studentModel.markDynamicShapePlanInputsMutable(trainableParams);
        studentModel.invalidateAllPlanCaches();

        trainingInitialized = true;
        log.info("Distillation training initialized ({}): {} trainable student parameters, loss={}",
                type, trainableParams.size(), KD_LOSS_VAR);
    }

    private Map<String, INDArray> buildDistillationPlaceholders(Map<String, INDArray> inputs,
                                                                Map<String, INDArray> teacherOutputs) {
        Map<String, INDArray> placeholders = new HashMap<>(filterPlaceholdersForModel(studentModel, inputs));

        if (usesLogitKd) {
            INDArray teacherLogits = teacherOutputs.get(config.getTeacherLogitVariable());
            DataType dt = studentModel.getVariable(KD_TEACHER_LOGITS_PLACEHOLDER).dataType();
            placeholders.put(KD_TEACHER_LOGITS_PLACEHOLDER,
                    teacherLogits.dataType() == dt ? teacherLogits : teacherLogits.castTo(dt));
            double effectiveTemp = config.getEffectiveTemperature(getProgress());
            placeholders.put(KD_TEMP_PLACEHOLDER, Nd4j.createFromArray(new double[]{effectiveTemp}).castTo(dt));
        }

        for (Map.Entry<String, String> entry : featurePlaceholderByTeacherVar.entrySet()) {
            INDArray teacherFeat = teacherOutputs.get(entry.getKey());
            String phName = entry.getValue();
            DataType dt = studentModel.getVariable(phName).dataType();
            placeholders.put(phName, teacherFeat.dataType() == dt ? teacherFeat : teacherFeat.castTo(dt));
        }

        for (Map.Entry<String, String> entry : attentionPlaceholderByTeacherVar.entrySet()) {
            INDArray teacherAttn = teacherOutputs.get(entry.getKey());
            String phName = entry.getValue();
            DataType dt = studentModel.getVariable(phName).dataType();
            placeholders.put(phName, teacherAttn.dataType() == dt ? teacherAttn : teacherAttn.castTo(dt));
        }

        return placeholders;
    }

    private static Map<String, INDArray> filterPlaceholdersForModel(SameDiff model, Map<String, INDArray> inputs) {
        Map<String, INDArray> filtered = new HashMap<>();
        if (inputs == null) {
            return filtered;
        }
        for (Map.Entry<String, INDArray> e : inputs.entrySet()) {
            SDVariable v = model.getVariable(e.getKey());
            if (v != null && v.getVariableType() == VariableType.PLACEHOLDER) {
                filtered.put(e.getKey(), e.getValue());
            }
        }
        return filtered;
    }

    private static long[] dynamicBatchShape(long[] sampleShape) {
        long[] shape = sampleShape.clone();
        if (shape.length >= 1) {
            shape[0] = -1L;
        }
        return shape;
    }

    private void clipGradientsInPlace(INDArray gradients) {
        double maxNorm = config.getMaxGradNorm();
        if (maxNorm > 0) {
            double norm = gradients.norm2Number().doubleValue();
            if (norm > maxNorm) {
                gradients.muli(maxNorm / norm);
            }
        }
    }

    /**
     * Get teacher outputs for the given inputs.
     */
    private Map<String, INDArray> getTeacherOutputs(Map<String, INDArray> inputs) {
        Set<String> teacherVarNames = new LinkedHashSet<>();

        if (config.getTeacherLogitVariable() != null) {
            teacherVarNames.add(config.getTeacherLogitVariable());
        }
        if (config.getFeatureLayerMappings() != null) {
            teacherVarNames.addAll(config.getFeatureLayerMappings().values());
        }
        if (config.getAttentionLayerMappings() != null) {
            teacherVarNames.addAll(config.getAttentionLayerMappings().values());
        }

        if (teacherVarNames.isEmpty()) {
            return Collections.emptyMap();
        }

        Map<String, INDArray> teacherInputs = filterPlaceholdersForModel(teacherModel, inputs);
        return teacherModel.output(teacherInputs, teacherVarNames.toArray(new String[0]));
    }

    /**
     * Get the training progress as a fraction from 0.0 to 1.0.
     */
    private double getProgress() {
        return Math.min(1.0, totalSteps / 10000.0);
    }

    /**
     * Create a self-distillation trainer where the teacher is a snapshot of the student.
     * The teacher is refreshed periodically.
     *
     * @param model  The model (serves as both student and initial teacher)
     * @param config Distillation configuration
     * @return A DistillationTrainer for self-distillation
     */
    public static DistillationTrainer selfDistillation(SameDiff model, DistillationConfig config) {
        SameDiff teacherSnapshot = model.dup();
        return new DistillationTrainer(model, teacherSnapshot, config);
    }

    /**
     * Refresh the teacher model from the current student state (for self-distillation).
     * Uses exponential moving average (EMA) of student weights and keeps the teacher's
     * DSP plan in sync with the mutated device buffers.
     *
     * @param emaDecay EMA decay factor (e.g., 0.999)
     */
    public void refreshTeacherEMA(double emaDecay) {
        List<String> updatedTeacherVars = new ArrayList<>();
        for (SDVariable studentVar : studentModel.variables()) {
            if (studentVar.getVariableType() == VariableType.VARIABLE) {
                SDVariable teacherVar = teacherModel.getVariable(studentVar.name());
                if (teacherVar != null && teacherVar.getArr() != null && studentVar.getArr() != null) {
                    updatedTeacherVars.add(teacherVar.name());
                }
            }
        }
        teacherModel.markDynamicShapePlanInputsMutable(updatedTeacherVars);
        for (String varName : updatedTeacherVars) {
            INDArray teacherArr = teacherModel.getVariable(varName).getArr();
            INDArray studentArr = studentModel.getVariable(varName).getArr();
            teacherArr.muli(emaDecay).addi(studentArr.mul(1.0 - emaDecay));
            teacherArr.syncToDevice();
        }
    }
}
