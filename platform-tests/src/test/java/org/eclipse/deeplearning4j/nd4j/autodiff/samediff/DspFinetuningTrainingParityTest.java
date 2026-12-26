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

package org.eclipse.deeplearning4j.nd4j.autodiff.samediff;

import lombok.extern.slf4j.Slf4j;
import org.bytedeco.javacpp.Pointer;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;
import org.nd4j.autodiff.samediff.DistillationTrainer;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.TrainingConfig;
import org.nd4j.autodiff.samediff.config.DPOConfig;
import org.nd4j.autodiff.samediff.config.DistillationConfig;
import org.nd4j.autodiff.samediff.config.DistillationConfig.DistillationType;
import org.nd4j.autodiff.samediff.config.DoraConfig;
import org.nd4j.autodiff.samediff.config.IA3Config;
import org.nd4j.autodiff.samediff.config.LohaConfig;
import org.nd4j.autodiff.samediff.config.LoraConfig;
import org.nd4j.autodiff.samediff.config.ORPOConfig;
import org.nd4j.autodiff.samediff.config.PeftConfig;
import org.nd4j.autodiff.samediff.config.TaskType;
import org.nd4j.autodiff.samediff.execution.DspHandle;
import org.nd4j.autodiff.samediff.execution.DynamicShapePlanExecutor;
import org.nd4j.autodiff.samediff.execution.GraphExecutionMode;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.autodiff.samediff.peft.PeftModel;
import org.nd4j.autodiff.samediff.rl.DPOTrainer;
import org.nd4j.autodiff.samediff.rl.ORPOTrainer;
import org.nd4j.common.tests.BaseND4JTest;
import org.nd4j.common.tests.tags.NativeTag;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.dataset.MultiDataSet;
import org.nd4j.linalg.dataset.adapter.SingletonMultiDataSetIterator;
import org.nd4j.linalg.dataset.api.iterator.MultiDataSetIterator;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.learning.config.Adam;

import java.util.Arrays;
import java.util.Collections;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.Map;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotEquals;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertNotSame;
import static org.junit.jupiter.api.Assertions.assertSame;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * End-to-end DSP backward-pass parity and plan-management tests for fine-tuning workloads:
 * <ul>
 *   <li>TrainingSession &amp; native DSP plan reuse across repeated {@code fit(iter, 1)} calls
 *       and clean invalidation when wrapping with {@link PeftModel}</li>
 *   <li>PEFT adapters (LoRA, DoRA, LoHa, IA³) on rectangular weights &amp; rank-3 activations:
 *       verifies DSP executed (no silent fallback), plan reused, and parity with non-DSP</li>
 *   <li>{@link DPOTrainer} &amp; {@link ORPOTrainer} multi-step DSP training via
 *       {@code calculateGradientsAndOutputs} (gradFn plan reuse, mutable weight visibility,
 *       device sync, EMA reference updates, and DSP-vs-legacy parity)</li>
 *   <li>{@link DistillationTrainer} real end-to-end backpropagation ({@code LOGIT_KD},
 *       {@code FEATURE_KD} with auto-projection, and {@code COMBINED} with temperature annealing
 *       without DSP plan recompilation)</li>
 *   <li>Variable batch-size fine-tuning hitting {@code preparePlanForTrainingShapes}</li>
 * </ul>
 */
@Slf4j
@NativeTag
@Tag(TagNames.TRAINING)
@Tag(TagNames.SAMEDIFF)
@DisplayName("DSP fine-tuning backward pass & plan management parity")
public class DspFinetuningTrainingParityTest extends BaseND4JTest {

    private static final double LOSS_REL_TOL = 2e-3;
    private static final double LOSS_ABS_TOL = 1e-3;

    private boolean dspWasEnabled;

    @BeforeEach
    public void saveDspFlag() {
        dspWasEnabled = InferenceSession.isDynamicShapePlanEnabled();
        InferenceSession.setDynamicShapePlanEnabled(true);
        Nd4j.getExecutioner().commit();
    }

    @AfterEach
    public void restoreDspFlag() {
        InferenceSession.setDynamicShapePlanEnabled(dspWasEnabled);
        Nd4j.getExecutioner().commit();
    }

    @Test
    @DisplayName("Repeated fit(iter, 1) reuses TrainingSession & native DSP plan and invalidates cleanly on PeftModel wrap")
    public void testRepeatedFitReusesTrainingSessionAndNativeDspPlan() {
        Nd4j.getRandom().setSeed(101);
        SameDiff sd = buildSeqClassifier();
        sd.setGraphExecutionMode(GraphExecutionMode.AUTO);
        INDArray x = buildSeqFeatures(16);
        INDArray y = buildSeqLabels(16);

        MultiDataSetIterator iter = new SingletonMultiDataSetIterator(
                new MultiDataSet(new INDArray[]{x}, new INDArray[]{y}));
        sd.setTrainingConfig(TrainingConfig.builder()
                .updater(new Adam(1e-2))
                .dataSetFeatureMapping("x")
                .dataSetLabelMapping("y")
                .build());

        try {
            // Evaluate once BEFORE training so the parent SameDiff compiles an inference DSP plan.
            double lossBefore = evalLoss(sd, x, y);

            InferenceSession firstSession = null;
            long firstPlanAddr = 0L;
            int prevExecCount = 0;

            for (int e = 0; e < 10; e++) {
                sd.fit(iter, 1);
                iter.reset();

                InferenceSession currentSession = sd.getLastTrainingSession();
                assertNotNull(currentSession, "TrainingSession must be retained after fit()");
                DynamicShapePlanExecutor exec = currentSession.getDynamicShapePlanExecutor();
                assertNotNull(exec, "Training must execute through DSP (no silent fallback) at epoch " + e);
                Pointer handle = exec.getNativePlanHandle();
                assertNotNull(handle, "Native DSP plan handle must exist at epoch " + e);

                int execCount = Nd4j.getNativeOps().getPlanExecuteCount(handle);
                if (e == 0) {
                    firstSession = currentSession;
                    firstPlanAddr = handle.address();
                } else {
                    assertSame(firstSession, currentSession,
                            "Consecutive fit(iter, 1) calls must reuse TrainingSession at epoch " + e);
                    assertEquals(firstPlanAddr, handle.address(),
                            "Consecutive fit(iter, 1) calls must reuse the same native DSP plan handle at epoch " + e);
                    assertTrue(execCount > prevExecCount,
                            "Native DSP plan executeCount must increase across fit() calls ("
                                    + prevExecCount + " -> " + execCount + ")");
                }
                prevExecCount = execCount;
            }

            // Parent SameDiff's inference DSP plan must see updated weights (no stale constant folding)
            // and match a freshly compiled evaluation on the trained weights.
            double lossAfter = evalLoss(sd, x, y);
            assertTrue(lossAfter < lossBefore * 0.75,
                    "Post-fit parent output() must reflect trained weights (before=" + lossBefore
                            + ", after=" + lossAfter + ")");
            SameDiff freshEval = sd.dup();
            try {
                double freshLoss = evalLoss(freshEval, x, y);
                assertWithinTol("parent inference plan vs fresh eval", freshLoss, lossAfter);
            } finally {
                freshEval.close();
            }

            // Wrapping an already-trained model with PeftModel invalidates gradFn & replaces TrainingSession cleanly.
            LoraConfig lora = LoraConfig.builder()
                    .r(4)
                    .loraAlpha(8)
                    .loraDropout(0.0)
                    .targetModules(Arrays.asList("proj_1", "head"))
                    .taskType(TaskType.FEATURE_EXTRACTION)
                    .build();
            PeftModel peft = PeftModel.fromPretrained(sd, lora);
            SameDiff adapted = peft.getModel();
            adapted.setGraphExecutionMode(GraphExecutionMode.AUTO);
            adapted.setTrainingConfig(TrainingConfig.builder()
                    .updater(new Adam(1e-2))
                    .dataSetFeatureMapping("x")
                    .dataSetLabelMapping("y")
                    .build());

            adapted.fit(iter, 1);
            iter.reset();
            InferenceSession peftSession = adapted.getLastTrainingSession();
            assertNotNull(peftSession, "PEFT-wrapped model must create a fresh TrainingSession");
            assertNotSame(firstSession, peftSession, "PEFT wrap must not reuse pre-PEFT TrainingSession");
            DynamicShapePlanExecutor peftExec = peftSession.getDynamicShapePlanExecutor();
            assertNotNull(peftExec, "PEFT training must execute through DSP");
            assertNotNull(peftExec.getNativePlanHandle(), "PEFT training must have a compiled native DSP plan");
        } finally {
            sd.close();
        }
    }

    @ParameterizedTest(name = "peftDspParity[{0}]")
    @ValueSource(strings = {"LORA", "DORA", "LOHA", "IA3"})
    @DisplayName("PEFT adapters (LoRA, DoRA, LoHa, IA3): DSP backward parity with legacy & plan reuse")
    public void testPeftAdapterDspParityAndPlanReuse(String adapterType) {
        INDArray x = buildSeqFeatures(16);
        INDArray y = buildSeqLabels(16);
        int epochs = 12;
        double lr = "IA3".equals(adapterType) ? 4e-2 : 1.5e-2;

        InferenceSession.setDynamicShapePlanEnabled(false);
        Nd4j.getRandom().setSeed(202);
        SameDiff legacyBase = buildSeqClassifier();
        SameDiff legacy = PeftModel.fromPretrained(legacyBase, peftConfigFor(adapterType)).getModel();

        InferenceSession.setDynamicShapePlanEnabled(true);
        Nd4j.getRandom().setSeed(202);
        SameDiff dspBase = buildSeqClassifier();
        SameDiff dsp = PeftModel.fromPretrained(dspBase, peftConfigFor(adapterType)).getModel();
        dsp.setGraphExecutionMode(GraphExecutionMode.AUTO);

        try {
            InferenceSession.setDynamicShapePlanEnabled(false);
            double legacyInit = evalLoss(legacy, x, y);
            INDArray legacyCurve = fitMultiEpoch(legacy, x, y, epochs, lr);
            double legacyEnd = evalLoss(legacy, x, y);

            InferenceSession.setDynamicShapePlanEnabled(true);
            double dspInit = evalLoss(dsp, x, y);
            INDArray dspCurve = fitMultiEpoch(dsp, x, y, epochs, lr);
            double dspEnd = evalLoss(dsp, x, y);

            DynamicShapePlanExecutor exec = dsp.getLastTrainingSession().getDynamicShapePlanExecutor();
            assertNotNull(exec, adapterType + ": PEFT training silently fell back instead of running through DSP");
            Pointer handle = exec.getNativePlanHandle();
            assertNotNull(handle, adapterType + ": missing native DSP plan handle");
            int execCount = Nd4j.getNativeOps().getPlanExecuteCount(handle);
            assertTrue(execCount >= epochs,
                    adapterType + ": expected plan reuse >= " + epochs + " executions, got " + execCount);

            assertWithinTol(adapterType + " init", legacyInit, dspInit);
            assertWithinTol(adapterType + " end", legacyEnd, dspEnd);
            assertTrue(dspEnd < dspInit, adapterType + ": DSP loss must decrease (init=" + dspInit + ", end=" + dspEnd + ")");

            assertEquals(legacyCurve.length(), dspCurve.length());
            for (int i = 0; i < legacyCurve.length(); i++) {
                assertWithinTol(adapterType + " epoch " + i, legacyCurve.getDouble(i), dspCurve.getDouble(i));
            }
        } finally {
            legacy.close();
            dsp.close();
        }
    }

    @Test
    @DisplayName("DPOTrainer: DSP grad plan reuse, mutable weights, EMA ref sync, and legacy parity")
    public void testDpoTrainerDspParityAndGradPlanReuse() {
        Nd4j.getRandom().setSeed(303);
        INDArray chosen = Nd4j.createFromArray(new long[][]{
                {1, 2, 3, 4}, {2, 3, 4, 5}, {3, 4, 5, 6}, {4, 5, 6, 7}
        });
        INDArray rejected = Nd4j.createFromArray(new long[][]{
                {10, 9, 8, 7}, {9, 8, 7, 6}, {8, 7, 6, 5}, {7, 6, 5, 4}
        });
        Map<String, INDArray> batch = new HashMap<>();
        batch.put("chosen", chosen);
        batch.put("rejected", rejected);

        DPOConfig cfg = DPOConfig.builder()
                .beta(0.1)
                .learningRate(1e-2)
                .maxGradNorm(1.0)
                .referenceModelEmaDecay(0.95)
                .inputVariable("input")
                .policyLogitVariable("logits")
                .chosenVariable("chosen")
                .rejectedVariable("rejected")
                .vocabSize(12)
                .build();

        InferenceSession.setDynamicShapePlanEnabled(false);
        Nd4j.getRandom().setSeed(304);
        SameDiff legacyPolicy = buildTokenPolicy(12);
        SameDiff legacyRef = legacyPolicy.dup();
        DPOTrainer legacyTrainer = new DPOTrainer(legacyPolicy, legacyRef, cfg);

        InferenceSession.setDynamicShapePlanEnabled(true);
        Nd4j.getRandom().setSeed(304);
        SameDiff dspPolicy = buildTokenPolicy(12);
        SameDiff dspRef = dspPolicy.dup();
        dspPolicy.setGraphExecutionMode(GraphExecutionMode.AUTO);
        dspRef.setGraphExecutionMode(GraphExecutionMode.AUTO);
        DPOTrainer dspTrainer = new DPOTrainer(dspPolicy, dspRef, cfg);

        try {
            int steps = 8;
            double[] legacyLosses = new double[steps];
            double[] dspLosses = new double[steps];

            InferenceSession.setDynamicShapePlanEnabled(false);
            for (int s = 0; s < steps; s++) {
                legacyLosses[s] = legacyTrainer.trainStep(batch);
            }

            InferenceSession.setDynamicShapePlanEnabled(true);
            long gradPlanAddr = 0L;
            int prevExecCount = 0;
            for (int s = 0; s < steps; s++) {
                dspLosses[s] = dspTrainer.trainStep(batch);
                SameDiff gradFn = dspPolicy.getFunction("grad");
                assertNotNull(gradFn, "DPO grad function must exist after step " + s);
                DspHandle gradDsp = gradFn.dsp();
                Pointer handle = gradDsp.getNativePlanHandle();
                assertNotNull(handle, "DPO grad function must execute through DSP at step " + s);
                int execCount = gradDsp.executeCount();
                if (s == 0) {
                    gradPlanAddr = handle.address();
                } else {
                    assertEquals(gradPlanAddr, handle.address(),
                            "DPO grad DSP plan must be reused without rebuilding at step " + s);
                    assertTrue(execCount > prevExecCount,
                            "DPO grad DSP executeCount must advance (" + prevExecCount + " -> " + execCount + ")");
                }
                prevExecCount = execCount;
            }

            assertTrue(dspLosses[steps - 1] < dspLosses[0],
                    "DPO DSP loss must decrease (" + dspLosses[0] + " -> " + dspLosses[steps - 1] + ")");
            for (int s = 0; s < steps; s++) {
                assertWithinTol("DPO step " + s, legacyLosses[s], dspLosses[s]);
            }
        } finally {
            legacyPolicy.close();
            legacyRef.close();
            dspPolicy.close();
            dspRef.close();
        }
    }

    @Test
    @DisplayName("ORPOTrainer: reference-free DSP grad plan reuse and legacy parity")
    public void testOrpoTrainerDspParityAndGradPlanReuse() {
        Nd4j.getRandom().setSeed(404);
        INDArray chosen = Nd4j.createFromArray(new long[][]{
                {1, 2, 3, 4}, {2, 3, 4, 5}, {3, 4, 5, 6}, {4, 5, 6, 7}
        });
        INDArray rejected = Nd4j.createFromArray(new long[][]{
                {7, 6, 5, 4}, {6, 5, 4, 3}, {5, 4, 3, 2}, {4, 3, 2, 1}
        });
        Map<String, INDArray> batch = new HashMap<>();
        batch.put("chosen", chosen);
        batch.put("rejected", rejected);

        ORPOConfig cfg = ORPOConfig.builder()
                .orpoLambda(0.2)
                .useReferenceModel(false)
                .learningRate(1e-2)
                .maxGradNorm(1.0)
                .inputVariable("input")
                .policyLogitVariable("logits")
                .chosenVariable("chosen")
                .rejectedVariable("rejected")
                .vocabSize(8)
                .build();

        InferenceSession.setDynamicShapePlanEnabled(false);
        Nd4j.getRandom().setSeed(405);
        SameDiff legacyPolicy = buildTokenPolicy(8);
        ORPOTrainer legacyTrainer = new ORPOTrainer(legacyPolicy, cfg);

        InferenceSession.setDynamicShapePlanEnabled(true);
        Nd4j.getRandom().setSeed(405);
        SameDiff dspPolicy = buildTokenPolicy(8);
        dspPolicy.setGraphExecutionMode(GraphExecutionMode.AUTO);
        ORPOTrainer dspTrainer = new ORPOTrainer(dspPolicy, cfg);

        try {
            int steps = 8;
            double[] legacyLosses = new double[steps];
            double[] dspLosses = new double[steps];

            InferenceSession.setDynamicShapePlanEnabled(false);
            for (int s = 0; s < steps; s++) {
                legacyLosses[s] = legacyTrainer.trainStep(batch);
            }

            InferenceSession.setDynamicShapePlanEnabled(true);
            long gradPlanAddr = 0L;
            int prevExecCount = 0;
            for (int s = 0; s < steps; s++) {
                dspLosses[s] = dspTrainer.trainStep(batch);
                DspHandle gradDsp = dspPolicy.getFunction("grad").dsp();
                Pointer handle = gradDsp.getNativePlanHandle();
                assertNotNull(handle, "ORPO grad function must execute through DSP at step " + s);
                int execCount = gradDsp.executeCount();
                if (s == 0) {
                    gradPlanAddr = handle.address();
                } else {
                    assertEquals(gradPlanAddr, handle.address(),
                            "ORPO grad DSP plan must be reused without rebuilding at step " + s);
                    assertTrue(execCount > prevExecCount,
                            "ORPO grad DSP executeCount must advance (" + prevExecCount + " -> " + execCount + ")");
                }
                prevExecCount = execCount;
            }

            assertTrue(dspLosses[steps - 1] < dspLosses[0],
                    "ORPO DSP loss must decrease (" + dspLosses[0] + " -> " + dspLosses[steps - 1] + ")");
            for (int s = 0; s < steps; s++) {
                assertWithinTol("ORPO step " + s, legacyLosses[s], dspLosses[s]);
            }
        } finally {
            legacyPolicy.close();
            dspPolicy.close();
        }
    }

    @ParameterizedTest(name = "distillationDsp[{0}]")
    @ValueSource(strings = {"LOGIT_KD", "FEATURE_KD", "COMBINED"})
    @DisplayName("DistillationTrainer: real DSP backprop, auto-projection, temperature annealing plan reuse, and parity")
    public void testDistillationTrainerEndToEndDspParityAndAnnealingPlanReuse(String mode) {
        Nd4j.getRandom().setSeed(505);
        INDArray x = buildSeqFeatures(16);
        Map<String, INDArray> inputs = Collections.singletonMap("x", x);

        Map<String, String> featMap = new LinkedHashMap<>();
        featMap.put("student_hidden", "teacher_hidden");

        DistillationConfig.DistillationConfigBuilder cfgBuilder = DistillationConfig.builder()
                .distillationType(DistillationType.valueOf(mode))
                .studentLogitVariable("logits")
                .teacherLogitVariable("logits")
                .temperature(3.0)
                .temperatureAnnealing(true)
                .initialTemperature(4.0)
                .finalTemperature(1.0)
                .learningRate(2e-2)
                .maxGradNorm(2.0);
        if (!"LOGIT_KD".equals(mode)) {
            cfgBuilder.featureLayerMappings(featMap);
        }
        DistillationConfig cfg = cfgBuilder.build();

        InferenceSession.setDynamicShapePlanEnabled(false);
        Nd4j.getRandom().setSeed(506);
        SameDiff legacyTeacher = buildDistillModel("teacher_hidden", 24);
        SameDiff legacyStudent = buildDistillModel("student_hidden", 12); // Mismatched hidden dim -> auto projection
        DistillationTrainer legacyTrainer = new DistillationTrainer(legacyStudent, legacyTeacher, cfg);

        InferenceSession.setDynamicShapePlanEnabled(true);
        Nd4j.getRandom().setSeed(506);
        SameDiff dspTeacher = buildDistillModel("teacher_hidden", 24);
        SameDiff dspStudent = buildDistillModel("student_hidden", 12);
        dspTeacher.setGraphExecutionMode(GraphExecutionMode.AUTO);
        dspStudent.setGraphExecutionMode(GraphExecutionMode.AUTO);
        DistillationTrainer dspTrainer = new DistillationTrainer(dspStudent, dspTeacher, cfg);

        try {
            int steps = 10;
            double[] legacyLosses = new double[steps];
            double[] dspLosses = new double[steps];

            InferenceSession.setDynamicShapePlanEnabled(false);
            Nd4j.getRandom().setSeed(507);
            for (int s = 0; s < steps; s++) {
                legacyLosses[s] = legacyTrainer.trainStep(inputs);
            }

            InferenceSession.setDynamicShapePlanEnabled(true);
            Nd4j.getRandom().setSeed(507);
            INDArray wBefore = dspStudent.getVariable("proj_1").getArr().dup();
            long gradPlanAddr = 0L;
            int prevExecCount = 0;
            for (int s = 0; s < steps; s++) {
                dspLosses[s] = dspTrainer.trainStep(inputs);
                DspHandle gradDsp = dspStudent.getFunction("grad").dsp();
                Pointer handle = gradDsp.getNativePlanHandle();
                assertNotNull(handle, mode + ": Distillation gradFn must execute through DSP at step " + s);
                int execCount = gradDsp.executeCount();
                if (s == 0) {
                    gradPlanAddr = handle.address();
                } else {
                    assertEquals(gradPlanAddr, handle.address(),
                            mode + ": temperature annealing must reuse the same DSP grad plan at step " + s);
                    assertTrue(execCount > prevExecCount,
                            mode + ": DSP grad executeCount must advance (" + prevExecCount + " -> " + execCount + ")");
                }
                prevExecCount = execCount;
            }
            double wDelta = dspStudent.getVariable("proj_1").getArr().sub(wBefore).amaxNumber().doubleValue();
            assertNotEquals(0.0, wDelta, mode + ": DistillationTrainer.trainStep() must update student weights");
            assertTrue(dspLosses[steps - 1] < dspLosses[0] * 0.6,
                    mode + ": Distillation loss must decrease substantially ("
                            + dspLosses[0] + " -> " + dspLosses[steps - 1] + ")");

            for (int s = 0; s < steps; s++) {
                assertWithinTol(mode + " step " + s, legacyLosses[s], dspLosses[s]);
            }
        } finally {
            legacyTeacher.close();
            legacyStudent.close();
            dspTeacher.close();
            dspStudent.close();
        }
    }

    @Test
    @DisplayName("Variable batch-size PEFT fine-tuning exercises DSP shape-change reset cleanly")
    public void testVariableBatchSizeFinetuningResetsAndRecoversDspPlan() {
        Nd4j.getRandom().setSeed(606);
        INDArray x8 = buildSeqFeatures(8);
        INDArray y8 = buildSeqLabels(8);
        INDArray x12 = buildSeqFeatures(12);
        INDArray y12 = buildSeqLabels(12);

        LoraConfig lora = LoraConfig.builder()
                .r(4)
                .loraAlpha(8)
                .loraDropout(0.0)
                .targetModules(Arrays.asList("proj_1", "head"))
                .taskType(TaskType.FEATURE_EXTRACTION)
                .build();

        InferenceSession.setDynamicShapePlanEnabled(false);
        Nd4j.getRandom().setSeed(607);
        SameDiff legacy = PeftModel.fromPretrained(buildSeqClassifier(), lora).getModel();

        InferenceSession.setDynamicShapePlanEnabled(true);
        Nd4j.getRandom().setSeed(607);
        SameDiff dsp = PeftModel.fromPretrained(buildSeqClassifier(), lora).getModel();
        dsp.setGraphExecutionMode(GraphExecutionMode.AUTO);

        try {
            TrainingConfig cfg = TrainingConfig.builder()
                    .updater(new Adam(1.5e-2))
                    .dataSetFeatureMapping("x")
                    .dataSetLabelMapping("y")
                    .build();
            legacy.setTrainingConfig(cfg);
            dsp.setTrainingConfig(TrainingConfig.builder()
                    .updater(new Adam(1.5e-2))
                    .dataSetFeatureMapping("x")
                    .dataSetLabelMapping("y")
                    .build());

            MultiDataSetIterator iter8 = new SingletonMultiDataSetIterator(
                    new MultiDataSet(new INDArray[]{x8}, new INDArray[]{y8}));
            MultiDataSetIterator iter12 = new SingletonMultiDataSetIterator(
                    new MultiDataSet(new INDArray[]{x12}, new INDArray[]{y12}));

            InferenceSession.setDynamicShapePlanEnabled(false);
            for (int r = 0; r < 4; r++) {
                legacy.fit(iter8, 1);
                iter8.reset();
                legacy.fit(iter12, 1);
                iter12.reset();
            }
            double legacyEnd = evalLoss(legacy, x12, y12);

            InferenceSession.setDynamicShapePlanEnabled(true);
            double dspInit = evalLoss(dsp, x12, y12);
            for (int r = 0; r < 4; r++) {
                dsp.fit(iter8, 1);
                iter8.reset();
                dsp.fit(iter12, 1);
                iter12.reset();
            }
            double dspEnd = evalLoss(dsp, x12, y12);

            assertTrue(Double.isFinite(dspEnd) && dspEnd < dspInit,
                    "Variable-batch PEFT DSP training must converge cleanly (init=" + dspInit + ", end=" + dspEnd + ")");
            assertWithinTol("variable-batch PEFT end", legacyEnd, dspEnd);
        } finally {
            legacy.close();
            dsp.close();
        }
    }

    private static PeftConfig peftConfigFor(String adapterType) {
        switch (adapterType) {
            case "LORA":
                return LoraConfig.builder()
                        .r(4).loraAlpha(8).loraDropout(0.0)
                        .targetModules(Arrays.asList("proj_1", "head"))
                        .taskType(TaskType.FEATURE_EXTRACTION)
                        .build();
            case "DORA":
                return DoraConfig.builder()
                        .r(4).loraAlpha(8).loraDropout(0.0)
                        .magnitudeInit("pretrained")
                        .targetModules(Arrays.asList("proj_1", "head"))
                        .taskType(TaskType.FEATURE_EXTRACTION)
                        .build();
            case "LOHA":
                return LohaConfig.builder()
                        .dim(4).alpha(8.0)
                        .targetModules(Arrays.asList("proj_1", "head"))
                        .taskType(TaskType.FEATURE_EXTRACTION)
                        .build();
            case "IA3":
                return IA3Config.builder()
                        .targetModules(Arrays.asList("proj_1", "head"))
                        .initToOne(true)
                        .taskType(TaskType.FEATURE_EXTRACTION)
                        .build();
            default:
                throw new IllegalArgumentException("Unknown adapterType: " + adapterType);
        }
    }

    private static SameDiff buildSeqClassifier() {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, -1, 4, 8);
        SDVariable y = sd.placeHolder("y", DataType.FLOAT, -1, 4);
        SDVariable w1 = sd.var("proj_1", Nd4j.randn(DataType.FLOAT, 8, 16).muli(0.2));
        SDVariable b1 = sd.var("bias_1", Nd4j.zeros(DataType.FLOAT, 16));
        SDVariable pooled = sd.nn().gelu(sd.mmul(x, w1).add(b1)).mean(false, 1);
        SDVariable w2 = sd.var("head", Nd4j.randn(DataType.FLOAT, 16, 4).muli(0.2));
        SDVariable logits = sd.mmul(pooled, w2).rename("logits");
        sd.loss().softmaxCrossEntropy("loss", y, logits, null);
        return sd;
    }

    private static SameDiff buildDistillModel(String hiddenName, int hiddenDim) {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, -1, 4, 8);
        SDVariable w1 = sd.var("proj_1", Nd4j.randn(DataType.FLOAT, 8, hiddenDim).muli(0.25));
        SDVariable b1 = sd.var("bias_1", Nd4j.zeros(DataType.FLOAT, hiddenDim));
        SDVariable hidden = sd.nn().gelu(sd.mmul(x, w1).add(b1)).mean(false, 1).rename(hiddenName);
        SDVariable w2 = sd.var("head", Nd4j.randn(DataType.FLOAT, hiddenDim, 4).muli(0.25));
        sd.mmul(hidden, w2).rename("logits");
        return sd;
    }

    private static SameDiff buildTokenPolicy(int vocabSize) {
        SameDiff sd = SameDiff.create();
        SDVariable input = sd.placeHolder("input", DataType.INT64, -1, 4);
        SDVariable emb = sd.var("token_emb", Nd4j.randn(DataType.FLOAT, vocabSize, 12).muli(0.2));
        SDVariable h = sd.gather(emb, input, 0);
        SDVariable w1 = sd.var("ffn_w1", Nd4j.randn(DataType.FLOAT, 12, 12).muli(0.2));
        SDVariable w2 = sd.var("lm_head", Nd4j.randn(DataType.FLOAT, 12, vocabSize).muli(0.2));
        SDVariable act = sd.nn().gelu(sd.mmul(h, w1));
        sd.mmul(act, w2).rename("logits");
        return sd;
    }

    private static INDArray buildSeqFeatures(int n) {
        INDArray x = Nd4j.zeros(DataType.FLOAT, n, 4, 8);
        for (int i = 0; i < n; i++) {
            int cls = i % 4;
            for (int t = 0; t < 4; t++) {
                x.putScalar(new int[]{i, t, cls * 2}, 1.2f);
                x.putScalar(new int[]{i, t, cls * 2 + 1}, -0.8f);
            }
        }
        return x.addi(Nd4j.randn(DataType.FLOAT, n, 4, 8).muli(0.05));
    }

    private static INDArray buildSeqLabels(int n) {
        INDArray y = Nd4j.zeros(DataType.FLOAT, n, 4);
        for (int i = 0; i < n; i++) {
            y.putScalar(new int[]{i, i % 4}, 1.0f);
        }
        return y;
    }

    private static double evalLoss(SameDiff sd, INDArray x, INDArray y) {
        Map<String, INDArray> feed = new HashMap<>();
        feed.put("x", x);
        feed.put("y", y);
        return sd.outputSingle(feed, "loss").getDouble(0);
    }

    private static INDArray fitMultiEpoch(SameDiff sd, INDArray x, INDArray y, int epochs, double lr) {
        MultiDataSetIterator iter = new SingletonMultiDataSetIterator(
                new MultiDataSet(new INDArray[]{x}, new INDArray[]{y}));
        sd.setTrainingConfig(TrainingConfig.builder()
                .updater(new Adam(lr))
                .dataSetFeatureMapping("x")
                .dataSetLabelMapping("y")
                .build());
        return sd.fit(iter, epochs).getLossCurve().getLossValues();
    }

    private static void assertWithinTol(String label, double expected, double actual) {
        assertTrue(Double.isFinite(actual), label + ": DSP loss is not finite: " + actual);
        double absDiff = Math.abs(actual - expected);
        double relDiff = Math.abs(expected) > 1e-8 ? absDiff / Math.abs(expected) : absDiff;
        assertTrue(absDiff <= LOSS_ABS_TOL || relDiff <= LOSS_REL_TOL,
                label + ": DSP (" + actual + ") diverged from legacy (" + expected
                        + "), absDiff=" + absDiff + ", relDiff=" + relDiff);
    }
}
