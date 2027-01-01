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
import org.nd4j.autodiff.samediff.api.OutAndGrad;
import org.nd4j.autodiff.samediff.config.DPOConfig;
import org.nd4j.autodiff.samediff.config.DistillationConfig;
import org.nd4j.autodiff.samediff.config.DistillationConfig.DistillationType;
import org.nd4j.autodiff.samediff.config.DoraConfig;
import org.nd4j.autodiff.samediff.config.IA3Config;
import org.nd4j.autodiff.samediff.config.LohaConfig;
import org.nd4j.autodiff.samediff.config.LoraConfig;
import org.nd4j.autodiff.samediff.config.ORPOConfig;
import org.nd4j.autodiff.samediff.config.PeftConfig;
import org.nd4j.autodiff.samediff.config.RewardModelConfig;
import org.nd4j.autodiff.samediff.config.SimPOConfig;
import org.nd4j.autodiff.samediff.config.TaskType;
import org.nd4j.autodiff.samediff.execution.DspHandle;
import org.nd4j.autodiff.samediff.execution.DynamicShapePlanExecutor;
import org.nd4j.autodiff.samediff.execution.GraphExecutionMode;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.autodiff.samediff.peft.PeftModel;
import org.nd4j.autodiff.samediff.rl.DPOTrainer;
import org.nd4j.autodiff.samediff.rl.ORPOTrainer;
import org.nd4j.autodiff.samediff.rl.RewardModelTrainer;
import org.nd4j.autodiff.samediff.rl.SimPOTrainer;
import org.nd4j.common.tests.BaseND4JTest;
import org.nd4j.common.tests.tags.NativeTag;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.impl.reduce.bp.MeanBp;
import org.nd4j.linalg.api.ops.impl.reduce.bp.Norm2Bp;
import org.nd4j.linalg.api.ops.impl.reduce.bp.SquaredNormBp;
import org.nd4j.linalg.api.ops.impl.reduce.bp.StandardDeviationBp;
import org.nd4j.linalg.api.ops.impl.reduce.bp.SumBp;
import org.nd4j.linalg.api.ops.impl.reduce.bp.VarianceBp;
import org.nd4j.linalg.api.ops.impl.reduce.floating.AMean;
import org.nd4j.linalg.api.ops.impl.reduce.floating.Entropy;
import org.nd4j.linalg.api.ops.impl.reduce.floating.LogEntropy;
import org.nd4j.linalg.api.ops.impl.reduce.floating.Mean;
import org.nd4j.linalg.api.ops.impl.reduce.floating.Norm1;
import org.nd4j.linalg.api.ops.impl.reduce.floating.Norm2;
import org.nd4j.linalg.api.ops.impl.reduce.floating.NormMax;
import org.nd4j.linalg.api.ops.impl.reduce.floating.ShannonEntropy;
import org.nd4j.linalg.api.ops.impl.reduce.floating.SquaredNorm;
import org.nd4j.linalg.api.ops.impl.reduce.same.AMax;
import org.nd4j.linalg.api.ops.impl.reduce.same.AMin;
import org.nd4j.linalg.api.ops.impl.reduce.same.ASum;
import org.nd4j.linalg.api.ops.impl.reduce.same.Max;
import org.nd4j.linalg.api.ops.impl.reduce.same.Min;
import org.nd4j.linalg.api.ops.impl.reduce.same.Prod;
import org.nd4j.linalg.api.ops.impl.reduce.same.Sum;
import org.nd4j.linalg.api.ops.impl.reduce3.Dot;
import org.nd4j.linalg.api.ops.impl.summarystats.StandardDeviation;
import org.nd4j.linalg.api.ops.impl.summarystats.Variance;
import org.nd4j.linalg.api.ops.impl.transforms.custom.CausalConv1d;
import org.nd4j.linalg.api.ops.impl.transforms.custom.FusedRoPE;
import org.nd4j.linalg.api.ops.impl.transforms.custom.GatedDeltaRule;
import org.nd4j.linalg.api.ops.impl.transforms.custom.OnnxMultiHeadAttention;
import org.nd4j.linalg.api.ops.impl.transforms.custom.SkipRmsNorm;
import org.nd4j.linalg.dataset.MultiDataSet;
import org.nd4j.linalg.dataset.adapter.SingletonMultiDataSetIterator;
import org.nd4j.linalg.dataset.api.iterator.MultiDataSetIterator;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.learning.config.Adam;

import java.util.Arrays;
import java.util.Collections;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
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

    @Test
    @DisplayName("HALF-precision PEFT/Adam training uses FP32 master weights (no NaN) and exposes trainingDsp()")
    public void testHalfPrecisionAdamMasterWeightsAndTrainingDspHandle() {
        Nd4j.getRandom().setSeed(707);
        SameDiff base = SameDiff.create();
        SDVariable x = base.placeHolder("x", DataType.HALF, -1, 4, 8);
        SDVariable y = base.placeHolder("y", DataType.FLOAT, -1, 4);
        SDVariable w1 = base.var("proj_1", Nd4j.randn(DataType.HALF, 8, 16).muli(0.2));
        SDVariable w2 = base.var("head", Nd4j.randn(DataType.HALF, 16, 4).muli(0.2));
        SDVariable h = base.nn().gelu(base.mmul(x, w1)).mean(false, 1);
        SDVariable logits = base.mmul(h, w2).castTo(DataType.FLOAT).rename("logits");
        base.loss().softmaxCrossEntropy("loss", y, logits, null);

        LoraConfig lora = LoraConfig.builder()
                .r(4).loraAlpha(8).loraDropout(0.0)
                .targetModules(Arrays.asList("proj_1", "head"))
                .taskType(TaskType.FEATURE_EXTRACTION)
                .build();
        PeftModel peft = PeftModel.fromPretrained(base, lora);
        SameDiff sd = peft.getModel();
        sd.setGraphExecutionMode(GraphExecutionMode.AUTO);

        INDArray xHalf = buildSeqFeatures(12).castTo(DataType.HALF);
        INDArray yFloat = buildSeqLabels(12);
        try {
            // Run an inference output() BEFORE fit() so parent inference session exists too.
            double lossBefore = evalLoss(sd, xHalf, yFloat);
            assertTrue(Double.isFinite(lossBefore), "Initial HALF loss must be finite: " + lossBefore);

            MultiDataSetIterator iter = new SingletonMultiDataSetIterator(
                    new MultiDataSet(new INDArray[]{xHalf}, new INDArray[]{yFloat}));
            sd.setTrainingConfig(TrainingConfig.builder()
                    .updater(new Adam(1e-2))
                    .dataSetFeatureMapping("x")
                    .dataSetLabelMapping("y")
                    .build());

            for (int e = 0; e < 12; e++) {
                sd.fit(iter, 1);
                iter.reset();
            }

            // trainingDsp() must resolve to the training session even though output() ran first
            DspHandle trainHandle = sd.trainingDsp();
            assertTrue(trainHandle.isCompiled(), "sd.trainingDsp().isCompiled() must be true after fit()");
            assertNotNull(trainHandle.getNativePlanHandle(), "sd.trainingDsp().getNativePlanHandle() must be non-null");

            double lossAfter = evalLoss(sd, xHalf, yFloat);
            assertTrue(Double.isFinite(lossAfter) && lossAfter < lossBefore * 0.7,
                    "HALF LoRA Adam training must converge without NaN (before=" + lossBefore
                            + ", after=" + lossAfter + ")");
        } finally {
            sd.close();
            base.close();
        }
    }

    @Test
    @DisplayName("SkipRmsNorm 2-output residual backprop matches explicit Add + RmsNorm")
    public void testSkipRmsNormBackpropParity() {
        Nd4j.getRandom().setSeed(808);
        INDArray xVal = Nd4j.randn(DataType.FLOAT, 2, 4, 8).muli(0.5);
        INDArray skipVal = Nd4j.randn(DataType.FLOAT, 2, 4, 8).muli(0.5);
        INDArray gammaVal = Nd4j.randn(DataType.FLOAT, 8).muli(0.2).addi(1.0);
        INDArray wOutVal = Nd4j.randn(DataType.FLOAT, 8, 4).muli(0.3);

        // Reference: explicit add + rmsNorm with both normalized and residual outputs used in loss
        SameDiff ref = SameDiff.create();
        SDVariable rx = ref.var("x", xVal.dup());
        SDVariable rs = ref.var("skip", skipVal.dup());
        SDVariable rg = ref.var("gamma", gammaVal.dup());
        SDVariable rw = ref.var("w", wOutVal.dup());
        SDVariable rHidden = rs.add(rx);
        SDVariable rNorm = ref.nn().rmsNorm(rHidden, rg, 1e-5);
        SDVariable rLoss = ref.mmul(rNorm, rw).mul(ref.mmul(rNorm, rw)).mean()
                .add(rHidden.mul(rHidden).mean().mul(0.25)).rename("loss");
        ref.addLossVariable(rLoss.name());

        // Fused SkipRmsNorm (2 outputs: normalized + pre-norm hidden)
        SameDiff fused = SameDiff.create();
        SDVariable fx = fused.var("x", xVal.dup());
        SDVariable fs = fused.var("skip", skipVal.dup());
        SDVariable fg = fused.var("gamma", gammaVal.dup());
        SDVariable fw = fused.var("w", wOutVal.dup());
        SDVariable[] skipOut = new SkipRmsNorm(fused, fx, fs, fg, null, 1e-5, 2).outputVariables();
        SDVariable fNorm = skipOut[0];
        SDVariable fHidden = skipOut[1];
        SDVariable fLoss = fused.mmul(fNorm, fw).mul(fused.mmul(fNorm, fw)).mean()
                .add(fHidden.mul(fHidden).mean().mul(0.25)).rename("loss");
        fused.addLossVariable(fLoss.name());

        try {
            List<String> vars = Arrays.asList("x", "skip", "gamma", "w");
            OutAndGrad refOag = ref.calculateGradientsAndOutputs(Collections.emptyMap(), Collections.singletonList("loss"), vars);
            OutAndGrad fusedOag = fused.calculateGradientsAndOutputs(Collections.emptyMap(), Collections.singletonList("loss"), vars);

            assertWithinTol("SkipRmsNorm loss",
                    refOag.getOutputs().get("loss").getDouble(0),
                    fusedOag.getOutputs().get("loss").getDouble(0));
            for (String v : vars) {
                INDArray rgArr = refOag.getGradients().get(v);
                INDArray fgArr = fusedOag.getGradients().get(v);
                assertNotNull(fgArr, "Missing SkipRmsNorm gradient for " + v);
                double maxDiff = rgArr.sub(fgArr).amaxNumber().doubleValue();
                assertTrue(Double.isFinite(maxDiff) && maxDiff < 1e-4,
                        "SkipRmsNorm grad mismatch for " + v + ": maxDiff=" + maxDiff);
            }
        } finally {
            ref.close();
            fused.close();
        }
    }

    @Test
    @DisplayName("FusedRoPE 2-input (dynamic positionOffset) differentiates without arity mismatch")
    public void testFusedRoPEMultiInputDoDiff() {
        Nd4j.getRandom().setSeed(909);
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.var("x", Nd4j.randn(DataType.FLOAT, 2, 4, 2, 8).muli(0.3));
        SDVariable posOffset = sd.placeHolder("position_offset", DataType.INT64);
        SDVariable roped = new FusedRoPE(sd, x, posOffset, FusedRoPE.ROPE_TYPE_STANDARD, 10000.0, 1.0, 0).outputVariable();
        SDVariable loss = roped.mul(roped).mean().rename("loss");
        sd.addLossVariable(loss.name());
        try {
            OutAndGrad oag = sd.calculateGradientsAndOutputs(
                    Collections.singletonMap("position_offset", Nd4j.scalar(DataType.INT64, 0L)),
                    Collections.singletonList("loss"),
                    Collections.singletonList("x"));
            INDArray gx = oag.getGradients().get("x");
            assertNotNull(gx, "FusedRoPE 2-input must produce gradient for x");
            float[] gxVals = gx.toFloatVector();
            float maxAbs = 0f;
            for (float v : gxVals) {
                assertTrue(Float.isFinite(v), "FusedRoPE 2-input gradient must be finite, got " + v);
                maxAbs = Math.max(maxAbs, Math.abs(v));
            }
            assertTrue(maxAbs > 0.0f, "FusedRoPE 2-input gradient must be non-zero");
        } finally {
            sd.close();
        }
    }

    @Test
    @DisplayName("DPO/ORPO/SimPO default config keys + HALF policy logits/weights train without NaN")
    public void testRlPreferenceDefaultsAndHalfPolicyDtype() {
        Nd4j.getRandom().setSeed(1010);
        int vocab = 12;
        INDArray chosen = Nd4j.createFromArray(new long[][]{{1, 2, 3, 4}, {2, 3, 4, 5}});
        INDArray rejected = Nd4j.createFromArray(new long[][]{{5, 6, 7, 8}, {6, 7, 8, 9}});
        Map<String, INDArray> batch = new LinkedHashMap<>();
        batch.put("chosen", chosen);
        batch.put("rejected", rejected);

        // Build HALF-precision policy & reference models
        SameDiff policy = SameDiff.create();
        SDVariable input = policy.placeHolder("input", DataType.INT64, -1, 4);
        SDVariable emb = policy.var("token_emb", Nd4j.randn(DataType.HALF, vocab, 8).muli(0.2));
        SDVariable w = policy.var("lm_head", Nd4j.randn(DataType.HALF, 8, vocab).muli(0.2));
        policy.mmul(policy.gather(emb, input, 0), w).rename("logits");
        SameDiff ref = policy.dup();

        try {
            // DPOConfig with default chosenVariable="chosen" & rejectedVariable="rejected"
            DPOConfig dpoCfg = DPOConfig.builder()
                    .beta(0.1).learningRate(1e-2).maxGradNorm(1.0)
                    .inputVariable("input").policyLogitVariable("logits")
                    .vocabSize(vocab)
                    .build();
            DPOTrainer dpo = new DPOTrainer(policy, ref, dpoCfg);
            double firstLoss = dpo.trainStep(batch);
            double lastLoss = firstLoss;
            for (int s = 0; s < 5; s++) {
                lastLoss = dpo.trainStep(batch);
            }
            assertTrue(Double.isFinite(firstLoss) && Double.isFinite(lastLoss),
                    "HALF DPO losses must be finite (" + firstLoss + " -> " + lastLoss + ")");
            assertTrue(lastLoss < firstLoss,
                    "HALF DPO loss must decrease (" + firstLoss + " -> " + lastLoss + ")");

            // Verify ORPOConfig and SimPOConfig defaults validate cleanly too
            ORPOConfig.builder().inputVariable("input").policyLogitVariable("logits").vocabSize(vocab).build().validate();
            SimPOConfig.builder().inputVariable("input").policyLogitVariable("logits").vocabSize(vocab).build().validate();
        } finally {
            policy.close();
            ref.close();
        }
    }

    @Test
    @DisplayName("Mmul.doDiff skips dead matmul_bp weight gradient when weight is a frozen 2D CONSTANT")
    public void testMmulDoDiffSkipsDeadWeightGradForFrozenConstant() {
        Nd4j.getRandom().setSeed(1111);
        INDArray xArr = Nd4j.randn(DataType.FLOAT, 2, 4, 8).muli(0.3);
        INDArray wArr = Nd4j.randn(DataType.FLOAT, 12, 8).muli(0.3);
        INDArray wArrNT = wArr.transpose().dup('c');

        for (boolean transposeB : new boolean[]{false, true}) {
            INDArray wData = transposeB ? wArr : wArrNT;
            SameDiff frozen = SameDiff.create();
            SameDiff trainable = SameDiff.create();
            try {
                SDVariable fx = frozen.var("x", xArr.dup());
                SDVariable fw = frozen.constant("w", wData.dup());
                SDVariable fout = frozen.mmul(fx, fw, false, transposeB, false);
                SDVariable floss = fout.mul(fout).mean().rename("loss");
                frozen.addLossVariable(floss.name());

                SDVariable tx = trainable.var("x", xArr.dup());
                SDVariable tw = trainable.var("w", wData.dup());
                SDVariable tout = trainable.mmul(tx, tw, false, transposeB, false);
                SDVariable tloss = tout.mul(tout).mean().rename("loss");
                trainable.addLossVariable(tloss.name());

                frozen.createGradFunction("x");
                long frozenBpOps = Arrays.stream(frozen.getFunction("grad").ops())
                        .filter(op -> "matmul_bp".equals(op.opName())).count();
                assertEquals(0L, frozenBpOps,
                        "Frozen 2D CONSTANT weight must emit single matmul instead of matmul_bp (transposeB=" + transposeB + ")");

                INDArray gxFrozen = frozen.calculateGradients(Collections.emptyMap(), "x").get("x");
                INDArray gxTrainable = trainable.calculateGradients(Collections.emptyMap(), "x").get("x");
                double maxDiff = gxFrozen.sub(gxTrainable).amaxNumber().doubleValue();
                assertTrue(Double.isFinite(maxDiff) && maxDiff < 1e-5,
                        "Frozen-weight Mmul.doDiff must match matmul_bp for transposeB=" + transposeB + ": maxDiff=" + maxDiff);
            } finally {
                frozen.close();
                trainable.close();
            }
        }
    }

    @Test
    @DisplayName("CausalConv1d.doDiff matches explicit shifted-tap reference for dX and dW (activation=0 and SiLU)")
    public void testCausalConv1dBackpropParity() {
        Nd4j.getRandom().setSeed(1212);
        int B = 2, L = 6, D = 4, K = 3;
        INDArray xArr = Nd4j.randn(DataType.FLOAT, B, L, D).muli(0.4);
        INDArray wArr = Nd4j.randn(DataType.FLOAT, D, K).muli(0.4);
        INDArray bArr = Nd4j.randn(DataType.FLOAT, D).muli(0.2);

        for (int activation : new int[]{0, 1}) {
            SameDiff fused = SameDiff.create();
            SameDiff ref = SameDiff.create();
            try {
                SDVariable fx = fused.var("x", xArr.dup());
                SDVariable fw = fused.var("w", wArr.dup());
                SDVariable fb = fused.var("b", bArr.dup());
                SDVariable fout = new CausalConv1d(fused, fx, fw, fb, null, null, activation, 0, 1).outputVariables()[0];
                SDVariable floss = fout.mul(fout).mean().rename("loss");
                fused.addLossVariable(floss.name());

                // Explicit shifted-tap reference matching causal_conv1d.cu
                SDVariable rx = ref.var("x", xArr.dup());
                SDVariable rw = ref.var("w", wArr.dup());
                SDVariable rb = ref.var("b", bArr.dup());
                SDVariable sum = null;
                for (int kk = 0; kk < K; kk++) {
                    int wCol = K - 1 - kk;
                    SDVariable tapW = ref.slice(rw, new int[]{0, wCol}, D, 1).reshape(1, 1, D);
                    SDVariable shiftedX;
                    if (kk == 0) {
                        shiftedX = rx;
                    } else {
                        SDVariable zeros = ref.constant(Nd4j.zeros(DataType.FLOAT, B, kk, D));
                        SDVariable prefix = ref.slice(rx, new int[]{0, 0, 0}, B, L - kk, D);
                        shiftedX = ref.concat(1, zeros, prefix);
                    }
                    SDVariable term = shiftedX.mul(tapW);
                    sum = (sum == null) ? term : sum.add(term);
                }
                sum = sum.add(rb);
                SDVariable rout = activation == 1 ? ref.nn.swish(sum) : sum;
                SDVariable rloss = rout.mul(rout).mean().rename("loss");
                ref.addLossVariable(rloss.name());

                Map<String, INDArray> fGrads = fused.calculateGradients(Collections.emptyMap(), "x", "w", "b");
                Map<String, INDArray> rGrads = ref.calculateGradients(Collections.emptyMap(), "x", "w", "b");
                for (String v : Arrays.asList("x", "w", "b")) {
                    double maxDiff = fGrads.get(v).sub(rGrads.get(v)).amaxNumber().doubleValue();
                    assertTrue(Double.isFinite(maxDiff) && maxDiff < 1e-4,
                            "CausalConv1d grad mismatch for " + v + " (activation=" + activation + "): maxDiff=" + maxDiff);
                }
            } finally {
                fused.close();
                ref.close();
            }
        }
    }

    @Test
    @DisplayName("Reference-free SimPO/ORPO/RewardModel builders default useReferenceModel=false and train cleanly")
    public void testReferenceFreeTrainersConstructWithoutReferenceModel() {
        Nd4j.getRandom().setSeed(1313);
        int vocab = 10;
        INDArray chosen = Nd4j.createFromArray(new long[][]{{1, 2, 3, 4}, {2, 3, 4, 5}});
        INDArray rejected = Nd4j.createFromArray(new long[][]{{5, 6, 7, 8}, {6, 7, 8, 9}});
        Map<String, INDArray> batch = new LinkedHashMap<>();
        batch.put("chosen", chosen);
        batch.put("rejected", rejected);

        SameDiff simpoPolicy = SameDiff.create();
        SDVariable sIn = simpoPolicy.placeHolder("input", DataType.INT64, -1, 4);
        SDVariable sEmb = simpoPolicy.var("emb", Nd4j.randn(DataType.FLOAT, vocab, 8).muli(0.2));
        SDVariable sW = simpoPolicy.var("w", Nd4j.randn(DataType.FLOAT, 8, vocab).muli(0.2));
        simpoPolicy.mmul(simpoPolicy.gather(sEmb, sIn, 0), sW).rename("logits");
        SameDiff orpoPolicy = simpoPolicy.dup();

        SameDiff rewardModel = SameDiff.create();
        SDVariable rIn = rewardModel.placeHolder("input", DataType.INT64, -1, 4);
        SDVariable rEmb = rewardModel.var("emb", Nd4j.randn(DataType.FLOAT, vocab, 8).muli(0.2));
        SDVariable rHead = rewardModel.var("head", Nd4j.randn(DataType.FLOAT, 8, 1).muli(0.2));
        rewardModel.squeeze(rewardModel.mmul(rewardModel.gather(rEmb, rIn, 0).mean(1), rHead), 1).rename("reward");

        try {
            SimPOConfig sCfg = SimPOConfig.builder().inputVariable("input").policyLogitVariable("logits").vocabSize(vocab).build();
            ORPOConfig oCfg = ORPOConfig.builder().inputVariable("input").policyLogitVariable("logits").vocabSize(vocab).build();
            RewardModelConfig rCfg = RewardModelConfig.builder().inputVariable("input").rewardOutputVariable("reward").build();
            assertTrue(!sCfg.isUseReferenceModel(), "SimPO must default useReferenceModel=false");
            assertTrue(!oCfg.isUseReferenceModel(), "ORPO must default useReferenceModel=false");
            assertTrue(!rCfg.isUseReferenceModel(), "RewardModel must default useReferenceModel=false");

            double sLoss = new SimPOTrainer(simpoPolicy, sCfg).trainStep(batch);
            double oLoss = new ORPOTrainer(orpoPolicy, oCfg).trainStep(batch);
            double rLoss = new RewardModelTrainer(rewardModel, rCfg).trainStep(batch);
            assertTrue(Double.isFinite(sLoss) && Double.isFinite(oLoss) && Double.isFinite(rLoss),
                    "Reference-free trainer losses must be finite: simpo=" + sLoss + ", orpo=" + oLoss + ", reward=" + rLoss);
        } finally {
            simpoPolicy.close();
            orpoPolicy.close();
            rewardModel.close();
        }
    }

    @Test
    @DisplayName("DSP training omits dead Switch/Merge branch outputs instead of returning untouched scalar dummy")
    public void testControlFlowSwitchUntakenBranchTraining() {
        Nd4j.getRandom().setSeed(1414);
        SameDiff sd = SameDiff.create();
        try {
            SDVariable x = sd.placeHolder("x", DataType.FLOAT, 2, 8);
            SDVariable y = sd.placeHolder("y", DataType.FLOAT, 2, 4);
            SDVariable useAlt = sd.placeHolder("use_alt", DataType.BOOL);
            SDVariable wFalse = sd.var("w_false", Nd4j.randn(DataType.FLOAT, 8, 4).muli(0.2));
            SDVariable wTrue = sd.var("w_true", Nd4j.randn(DataType.FLOAT, 8, 4).muli(0.2));

            SDVariable[] sw = sd.switchOp(x, useAlt);
            SDVariable outFalse = sd.mmul(sw[0], wFalse);
            SDVariable outTrue = sd.mmul(sw[1], wTrue);
            SDVariable merged = sd.merge(outFalse, outTrue).rename("out");
            SDVariable diff = merged.sub(y);
            SDVariable loss = diff.mul(diff).mean().rename("loss");
            sd.addLossVariable(loss.name());

            TrainingConfig tc = TrainingConfig.builder()
                    .updater(new Adam(1e-2))
                    .dataSetFeatureMapping("x", "use_alt")
                    .dataSetLabelMapping("y")
                    .build();
            sd.setTrainingConfig(tc);

            INDArray xArr = Nd4j.randn(DataType.FLOAT, 2, 8);
            INDArray yArr = Nd4j.randn(DataType.FLOAT, 2, 4);
            INDArray falseFlag = Nd4j.scalar(false);
            INDArray wFalseBefore = wFalse.getArr().dup();
            INDArray wTrueBefore = wTrue.getArr().dup();

            Map<String, INDArray> evalFeed = new LinkedHashMap<>();
            evalFeed.put("x", xArr);
            evalFeed.put("use_alt", falseFlag);
            evalFeed.put("y", yArr);
            double lossBefore = sd.outputSingle(evalFeed, "loss").getDouble(0);

            // Train 4 iterations with use_alt=false: w_true is on the untaken Switch arm.
            // Previously, DSP returned the untouched 1-element scalar dummy for w_true-grad,
            // crashing AdamUpdater with reshape_no_copy: Cannot reshape array of 1 elements into [8, 4].
            MultiDataSet ds = new MultiDataSet(new INDArray[]{xArr, falseFlag}, new INDArray[]{yArr});
            for (int ep = 0; ep < 4; ep++) {
                sd.fit(new SingletonMultiDataSetIterator(ds), 1);
            }
            double lossAfter = sd.outputSingle(evalFeed, "loss").getDouble(0);
            assertTrue(Double.isFinite(lossAfter) && lossAfter < lossBefore,
                    "Control-flow training loss must decrease (" + lossBefore + " -> " + lossAfter + ")");

            double falseDelta = wFalse.getArr().sub(wFalseBefore).amaxNumber().doubleValue();
            double trueDelta = wTrue.getArr().sub(wTrueBefore).amaxNumber().doubleValue();
            assertTrue(falseDelta > 1e-4, "Taken branch weight w_false must update: delta=" + falseDelta);
            assertEquals(0.0, trueDelta, 1e-7, "Untaken branch weight w_true must remain unchanged: delta=" + trueDelta);
        } finally {
            sd.close();
        }
    }

    @Test
    @DisplayName("DSP composite replay preserves rank-0 INT64 slice scalars through concat under buffer coloring")
    public void testCompositeReplayRank0ScalarConcatAfterSliceWithBufferColoring() {
        Nd4j.getRandom().setSeed(1515);
        SameDiff sd = SameDiff.create();
        try {
            // Earlier INT64 [1] / scalar ops holding value 4 so warmup buffer coloring can
            // assign their 8-byte INT64 buffers to the downstream rank-0 slice scalars bDim/vDim.
            SDVariable x = sd.placeHolder("x", DataType.FLOAT, 1, 8, 16);
            SDVariable probe = sd.placeHolder("probe", DataType.INT64, 4, 4);
            SDVariable probeShape = sd.shape(probe);
            SDVariable p0 = sd.slice(probeShape, new int[]{0}, 1); // scalar 4
            SDVariable p1 = sd.slice(probeShape, new int[]{1}, 1); // scalar 4
            SDVariable pSum = p0.add(p1).castTo(DataType.FLOAT).reshape(1, 1, 1).mul(0.0f);

            // Downstream dynamic-slice causal-LM head pattern:
            // slice(1D shape, [i], 1) yields a rank-0 INT64 scalar; sDim.sub([1]) yields rank-1 [1];
            // concat(0, bDim, sMinus1, vDim) promotes the two rank-0 scalars via copyDataForAssign.
            SDVariable w = sd.var("w", Nd4j.randn(DataType.FLOAT, 16, 12).muli(0.2));
            SDVariable logits = sd.mmul(x.add(pSum), w).rename("logits"); // [1, 8, 12]
            SDVariable logitsShape = sd.shape(logits);
            SDVariable bDim = sd.slice(logitsShape, new int[]{0}, 1); // scalar 1
            SDVariable sDim = sd.slice(logitsShape, new int[]{1}, 1); // scalar 8
            SDVariable vDim = sd.slice(logitsShape, new int[]{2}, 1); // scalar 12
            SDVariable one = sd.constant(Nd4j.createFromArray(new long[]{1L}));
            SDVariable zero = sd.constant(Nd4j.createFromArray(new long[]{0L}));
            SDVariable sMinus1 = sDim.sub(one); // rank-1 [1] = [7]
            SDVariable beginVec = sd.concat(0, zero, zero, zero);
            SDVariable sizeVec = sd.concat(0, bDim, sMinus1, vDim);
            SDVariable shifted = sd.slice(logits, beginVec, sizeVec);
            SDVariable loss = shifted.mul(shifted).mean().rename("loss");

            INDArray xArr = Nd4j.randn(DataType.FLOAT, 1, 8, 16);
            INDArray probeArr = Nd4j.zeros(DataType.INT64, 4, 4);
            Map<String, INDArray> feed = new LinkedHashMap<>();
            feed.put("x", xArr);
            feed.put("probe", probeArr);

            double refLoss = Double.NaN;
            // Run 6 steps so DSP advances through warmup (1-2), capture (3), and composite replay (4-6).
            for (int step = 1; step <= 6; step++) {
                Map<String, INDArray> out = sd.output(feed, loss.name(), logits.name());
                double val = out.get(loss.name()).getDouble(0);
                assertTrue(Double.isFinite(val) && val > 0.0,
                        "Step " + step + " loss must be finite positive, got " + val);
                if (step == 1) {
                    refLoss = val;
                } else {
                    assertEquals(refLoss, val, 1e-4,
                            "Step " + step + " replay loss must match warmup step 1");
                }
            }
        } finally {
            sd.close();
        }
    }

    @Test
    @DisplayName("OnnxMultiHeadAttention doDiff matches finite differences and trains with GQA + attnBias + empty past KV")
    public void testOnnxMultiHeadAttentionDoDiffGqaAndAttnBias() {
        Nd4j.getRandom().setSeed(1616);
        // 1. Finite-difference gradient verification for GQA (4 Q heads, 2 KV heads, headDim=4) with attnBias
        SameDiff fd = SameDiff.create();
        try {
            int batch = 1, seq = 4, numHeads = 4, numKvHeads = 2, headDim = 4;
            INDArray qInit = Nd4j.randn(DataType.DOUBLE, batch, seq, numHeads * headDim).muli(0.2);
            INDArray kInit = Nd4j.randn(DataType.DOUBLE, batch, seq, numKvHeads * headDim).muli(0.2);
            INDArray vInit = Nd4j.randn(DataType.DOUBLE, batch, seq, numKvHeads * headDim).muli(0.2);
            INDArray biasArr = Nd4j.zeros(DataType.DOUBLE, batch, 1, seq, seq);
            for (int r = 0; r < seq; r++) {
                for (int c = r + 1; c < seq; c++) {
                    biasArr.putScalar(new int[]{0, 0, r, c}, -1e9);
                }
            }
            INDArray target = Nd4j.randn(DataType.DOUBLE, batch, seq, numHeads * headDim).muli(0.2);

            SDVariable qVar = fd.var("q", qInit.dup());
            SDVariable kVar = fd.var("k", kInit.dup());
            SDVariable vVar = fd.var("v", vInit.dup());
            SDVariable biasPh = fd.placeHolder("bias", DataType.DOUBLE, batch, 1, seq, seq);
            SDVariable pastKPh = fd.placeHolder("past_k", DataType.DOUBLE, batch, numKvHeads, -1, headDim);
            SDVariable pastVPh = fd.placeHolder("past_v", DataType.DOUBLE, batch, numKvHeads, -1, headDim);
            SDVariable yPh = fd.placeHolder("y", DataType.DOUBLE, batch, seq, numHeads * headDim);

            SDVariable[] mhaOuts = new OnnxMultiHeadAttention(
                    fd, qVar, kVar, vVar, biasPh, pastKPh, pastVPh, numHeads, 0.0, false, 3).outputVariables();
            SDVariable diff = mhaOuts[0].sub(yPh);
            SDVariable loss = diff.mul(diff).mean().rename("loss");
            fd.addLossVariable(loss.name());

            Map<String, INDArray> feed = new LinkedHashMap<>();
            feed.put("bias", biasArr);
            feed.put("past_k", Nd4j.emptyWithShape(new long[]{batch, numKvHeads, 0, headDim}, DataType.DOUBLE));
            feed.put("past_v", Nd4j.emptyWithShape(new long[]{batch, numKvHeads, 0, headDim}, DataType.DOUBLE));
            feed.put("y", target);

            Map<String, INDArray> grads = fd.calculateGradients(feed, "q", "k", "v");
            double eps = 1e-5;
            for (String name : new String[]{"q", "k", "v"}) {
                INDArray param = fd.getVariable(name).getArr();
                INDArray analytical = grads.get(name);
                assertNotNull(analytical, "Missing gradient for " + name);
                assertArrayEquals(param.shape(), analytical.shape(), "Gradient shape mismatch for " + name);
                long[] pos = new long[]{0, 1, 2};
                double orig = param.getDouble(pos);
                param.putScalar(pos, orig + eps);
                double lPlus = fd.outputSingle(feed, "loss").getDouble(0);
                param.putScalar(pos, orig - eps);
                double lMinus = fd.outputSingle(feed, "loss").getDouble(0);
                param.putScalar(pos, orig);
                double numerical = (lPlus - lMinus) / (2.0 * eps);
                double analVal = analytical.getDouble(pos);
                assertEquals(numerical, analVal, 1e-4,
                        "Finite-diff gradient mismatch for " + name + " at [0,1,2]: num=" + numerical + " anal=" + analVal);
            }
        } finally {
            fd.close();
        }

        // 2. End-to-end 5-step DSP training with LoRA-style projections + OnnxMultiHeadAttention (GQA + causal)
        SameDiff sd = SameDiff.create();
        try {
            int batch = 1, seq = 6, hidden = 16, numHeads = 4, numKvHeads = 2, headDim = 4;
            SDVariable x = sd.placeHolder("x", DataType.FLOAT, batch, seq, hidden);
            SDVariable y = sd.placeHolder("y", DataType.FLOAT, batch, seq, hidden);
            SDVariable wq = sd.var("wq", Nd4j.randn(DataType.FLOAT, hidden, numHeads * headDim).muli(0.2));
            SDVariable wk = sd.var("wk", Nd4j.randn(DataType.FLOAT, hidden, numKvHeads * headDim).muli(0.2));
            SDVariable wv = sd.var("wv", Nd4j.randn(DataType.FLOAT, hidden, numKvHeads * headDim).muli(0.2));
            SDVariable wo = sd.var("wo", Nd4j.randn(DataType.FLOAT, numHeads * headDim, hidden).muli(0.2));

            SDVariable q = sd.mmul(x, wq);
            SDVariable k = sd.mmul(x, wk);
            SDVariable v = sd.mmul(x, wv);
            SDVariable attnOut = new OnnxMultiHeadAttention(
                    sd, q, k, v, null, null, null, numHeads, 0.0, true, 1).outputVariable();
            SDVariable pred = sd.mmul(attnOut, wo);
            SDVariable diff = pred.sub(y);
            SDVariable loss = diff.mul(diff).mean().rename("loss");
            sd.addLossVariable(loss.name());
            sd.setTrainingConfig(TrainingConfig.builder()
                    .updater(new Adam(2e-2))
                    .dataSetFeatureMapping("x")
                    .dataSetLabelMapping("y")
                    .build());

            INDArray xArr = Nd4j.randn(DataType.FLOAT, batch, seq, hidden);
            INDArray yArr = Nd4j.randn(DataType.FLOAT, batch, seq, hidden);
            Map<String, INDArray> evalFeed = new LinkedHashMap<>();
            evalFeed.put("x", xArr);
            evalFeed.put("y", yArr);
            double lossBefore = sd.outputSingle(evalFeed, "loss").getDouble(0);
            MultiDataSet ds = new MultiDataSet(new INDArray[]{xArr}, new INDArray[]{yArr});
            for (int step = 0; step < 5; step++) {
                sd.fit(new SingletonMultiDataSetIterator(ds), 1);
            }
            double lossAfter = sd.outputSingle(evalFeed, "loss").getDouble(0);
            assertTrue(Double.isFinite(lossAfter) && lossAfter < lossBefore,
                    "OnnxMultiHeadAttention DSP training loss must decrease (" + lossBefore + " -> " + lossAfter + ")");
        } finally {
            sd.close();
        }
    }

    @Test
    @DisplayName("GatedDeltaRule doDiff matches finite differences (GQA + non-square Dk/Dv + stateIn/stateOut) and trains under DSP")
    void testGatedDeltaRuleDoDiffFiniteDiffAndGqaTraining() {
        // 1. Finite-difference gradient check for Q, K, V, beta, gate, stateIn with BOTH output & stateOut loss
        SameDiff fd = SameDiff.create();
        try {
            int batch = 1, seq = 4, hQk = 2, hV = 4, dK = 4, dV = 6;
            INDArray qInit = Nd4j.randn(DataType.DOUBLE, batch, seq, hQk, dK).muli(0.3);
            INDArray kInit = Nd4j.randn(DataType.DOUBLE, batch, seq, hQk, dK).muli(0.3);
            INDArray vInit = Nd4j.randn(DataType.DOUBLE, batch, seq, hV, dV).muli(0.3);
            INDArray betaInit = Nd4j.rand(DataType.DOUBLE, batch, seq, hV).muli(0.6).addi(0.1);
            INDArray gateInit = Nd4j.rand(DataType.DOUBLE, batch, seq, hV).muli(-0.5).subi(0.05);
            INDArray s0Init = Nd4j.randn(DataType.DOUBLE, batch, hV, dK, dV).muli(0.2);
            INDArray yOut = Nd4j.randn(DataType.DOUBLE, batch, seq, hV, dV).muli(0.3);
            INDArray yState = Nd4j.randn(DataType.DOUBLE, batch, hV, dK, dV).muli(0.3);

            SDVariable qVar = fd.var("q", qInit.dup());
            SDVariable kVar = fd.var("k", kInit.dup());
            SDVariable vVar = fd.var("v", vInit.dup());
            SDVariable betaVar = fd.var("beta", betaInit.dup());
            SDVariable gateVar = fd.var("gate", gateInit.dup());
            SDVariable s0Var = fd.var("s0", s0Init.dup());
            SDVariable yOutPh = fd.placeHolder("y_out", DataType.DOUBLE, batch, seq, hV, dV);
            SDVariable yStatePh = fd.placeHolder("y_state", DataType.DOUBLE, batch, hV, dK, dV);

            SDVariable[] gdrOuts = new GatedDeltaRule(fd, qVar, kVar, vVar, betaVar, gateVar, s0Var).outputVariables();
            SDVariable dOut = gdrOuts[0].sub(yOutPh);
            SDVariable dState = gdrOuts[1].sub(yStatePh);
            SDVariable loss = dOut.mul(dOut).mean().add(dState.mul(dState).mean().mul(0.5)).rename("loss");
            fd.addLossVariable(loss.name());

            Map<String, INDArray> feed = new LinkedHashMap<>();
            feed.put("y_out", yOut);
            feed.put("y_state", yState);

            String[] names = new String[]{"q", "k", "v", "beta", "gate", "s0"};
            long[][] positions = new long[][]{
                    {0, 2, 1, 2},
                    {0, 1, 0, 3},
                    {0, 2, 3, 4},
                    {0, 2, 1},
                    {0, 1, 2},
                    {0, 2, 1, 3}
            };
            Map<String, INDArray> grads = fd.calculateGradients(feed, names);
            double eps = 1e-5;
            for (int i = 0; i < names.length; i++) {
                String name = names[i];
                INDArray param = fd.getVariable(name).getArr();
                INDArray analytical = grads.get(name);
                assertNotNull(analytical, "Missing gradient for " + name);
                assertArrayEquals(param.shape(), analytical.shape(), "Gradient shape mismatch for " + name);
                long[] pos = positions[i];
                double orig = param.getDouble(pos);
                param.putScalar(pos, orig + eps);
                double lPlus = fd.outputSingle(feed, "loss").getDouble(0);
                param.putScalar(pos, orig - eps);
                double lMinus = fd.outputSingle(feed, "loss").getDouble(0);
                param.putScalar(pos, orig);
                double numerical = (lPlus - lMinus) / (2.0 * eps);
                double analVal = analytical.getDouble(pos);
                assertEquals(numerical, analVal, 1e-4,
                        "Finite-diff gradient mismatch for " + name + ": num=" + numerical + " anal=" + analVal);
            }
        } finally {
            fd.close();
        }

        // 2. End-to-end 5-step DSP training with GQA GatedDeltaRule (no initial state, matching Qwen3.5 forTraining)
        SameDiff sd = SameDiff.create();
        try {
            int batch = 1, seq = 6, hidden = 16, hQk = 2, hV = 4, dHead = 4;
            SDVariable x = sd.placeHolder("x", DataType.FLOAT, batch, seq, hidden);
            SDVariable y = sd.placeHolder("y", DataType.FLOAT, batch, seq, hidden);
            SDVariable wq = sd.var("wq", Nd4j.randn(DataType.FLOAT, hidden, hQk * dHead).muli(0.2));
            SDVariable wk = sd.var("wk", Nd4j.randn(DataType.FLOAT, hidden, hQk * dHead).muli(0.2));
            SDVariable wv = sd.var("wv", Nd4j.randn(DataType.FLOAT, hidden, hV * dHead).muli(0.2));
            SDVariable wb = sd.var("wb", Nd4j.randn(DataType.FLOAT, hidden, hV).muli(0.2));
            SDVariable wg = sd.var("wg", Nd4j.randn(DataType.FLOAT, hidden, hV).muli(0.2));
            SDVariable wo = sd.var("wo", Nd4j.randn(DataType.FLOAT, hV * dHead, hidden).muli(0.2));

            SDVariable q = sd.mmul(x, wq).reshape(batch, seq, hQk, dHead);
            SDVariable k = sd.mmul(x, wk).reshape(batch, seq, hQk, dHead);
            SDVariable v = sd.mmul(x, wv).reshape(batch, seq, hV, dHead);
            SDVariable beta = sd.nn().sigmoid(sd.mmul(x, wb));
            SDVariable gate = sd.nn().softplus(sd.mmul(x, wg)).mul(-0.2);

            SDVariable gdnOut = new GatedDeltaRule(sd, q, k, v, beta, gate).outputVariables()[0]
                    .reshape(batch, seq, hV * dHead);
            SDVariable pred = sd.mmul(gdnOut, wo);
            SDVariable diff = pred.sub(y);
            SDVariable loss = diff.mul(diff).mean().rename("loss");
            sd.addLossVariable(loss.name());
            sd.setTrainingConfig(TrainingConfig.builder()
                    .updater(new Adam(2e-2))
                    .dataSetFeatureMapping("x")
                    .dataSetLabelMapping("y")
                    .build());

            INDArray xArr = Nd4j.randn(DataType.FLOAT, batch, seq, hidden);
            INDArray yArr = Nd4j.randn(DataType.FLOAT, batch, seq, hidden);
            Map<String, INDArray> evalFeed = new LinkedHashMap<>();
            evalFeed.put("x", xArr);
            evalFeed.put("y", yArr);
            double lossBefore = sd.outputSingle(evalFeed, "loss").getDouble(0);
            MultiDataSet ds = new MultiDataSet(new INDArray[]{xArr}, new INDArray[]{yArr});
            for (int step = 0; step < 5; step++) {
                sd.fit(new SingletonMultiDataSetIterator(ds), 1);
            }
            double lossAfter = sd.outputSingle(evalFeed, "loss").getDouble(0);
            assertTrue(Double.isFinite(lossAfter) && lossAfter < lossBefore,
                    "GatedDeltaRule DSP training loss must decrease (" + lossBefore + " -> " + lossAfter + ")");
        } finally {
            sd.close();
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

    @Test
    @DisplayName("Reduce doDiff: keepDims=true/false & LogEntropy broadcast order match finite differences")
    public void testReduceDoDiffKeepDimsAndLogEntropyBroadcastFiniteDiff() {
        Nd4j.getRandom().setSeed(20270101L);
        final long[] shape = new long[]{2, 3, 4};
        final long[] dims = new long[]{1};
        final double eps = 1e-3;

        // Strictly positive, distinct values away from ties/kinks (for Entropy/LogEntropy/AMax/AMin/sign).
        INDArray posX = Nd4j.linspace(0.25, 0.85, 24, DataType.FLOAT).reshape(shape);
        INDArray signedX = Nd4j.create(new float[]{
                -1.7f,  0.4f, -0.9f,  1.2f,
                 0.6f, -1.5f,  1.9f, -0.3f,
                -0.5f,  1.1f, -0.2f,  1.6f,
                 1.4f, -0.8f,  0.3f, -1.8f,
                -1.1f,  0.7f, -1.3f,  0.5f,
                 0.9f, -0.6f,  1.5f, -0.4f
        }, shape);
        INDArray signedY = Nd4j.create(new float[]{
                 0.5f, -0.7f,  1.1f, -0.4f,
                -0.9f,  0.8f, -0.3f,  1.2f,
                 0.6f, -1.0f,  0.4f, -0.8f,
                -0.5f,  1.3f, -0.6f,  0.9f,
                 0.7f, -0.4f,  1.0f, -1.1f,
                -0.8f,  0.3f, -0.9f,  0.6f
        }, shape);

        String[] ops = {"amean", "asum", "amax", "amin", "entropy", "logentropy", "dot"};
        for (String op : ops) {
            for (boolean keepDims : new boolean[]{false, true}) {
                INDArray xData = (op.equals("entropy") || op.equals("logentropy")) ? posX : signedX;
                long[] outShape = keepDims ? new long[]{2, 1, 4} : new long[]{2, 4};
                INDArray wData = Nd4j.linspace(0.3, 1.1, 8, DataType.FLOAT).reshape(outShape);

                SameDiff sd = SameDiff.create();
                SDVariable x = sd.var("x", xData.dup());
                SDVariable y = op.equals("dot") ? sd.var("y", signedY.dup()) : null;
                SDVariable w = sd.constant("w", wData.dup());
                SDVariable out;
                switch (op) {
                    case "amean":
                        out = new AMean(sd, x, dims, keepDims).outputVariable();
                        break;
                    case "asum":
                        out = new ASum(sd, x, dims, keepDims).outputVariable();
                        break;
                    case "amax":
                        out = new AMax(sd, x, dims, keepDims).outputVariable();
                        break;
                    case "amin":
                        out = new AMin(sd, x, dims, keepDims).outputVariable();
                        break;
                    case "entropy":
                        out = new Entropy(sd, x, dims, keepDims).outputVariable();
                        break;
                    case "logentropy":
                        out = new LogEntropy(sd, x, dims, keepDims).outputVariable();
                        break;
                    case "dot": {
                        Dot dotOp = new Dot(sd, x, y, dims);
                        dotOp.setKeepDims(keepDims);
                        out = dotOp.outputVariable();
                        break;
                    }
                    default:
                        throw new IllegalStateException(op);
                }
                SDVariable loss = out.mul(w).sum("loss");
                Map<String, INDArray> grads = sd.calculateGradients(Collections.emptyMap(),
                        op.equals("dot") ? Arrays.asList("x", "y") : Collections.singletonList("x"));
                INDArray analyticDx = grads.get("x").dup();
                assertArrayEquals(shape, analyticDx.shape(), op + " keepDims=" + keepDims + " grad shape");

                // Central finite differences on x
                INDArray flatX = xData.reshape(-1);
                INDArray flatAnalytic = analyticDx.reshape(-1);
                double maxErr = 0.0;
                int worstIdx = -1;
                double worstAna = 0.0;
                double worstNum = 0.0;
                double worstLp = 0.0;
                double worstLm = 0.0;
                for (int i = 0; i < flatX.length(); i++) {
                    INDArray xp = xData.dup();
                    xp.reshape(-1).putScalar(i, flatX.getDouble(i) + eps);
                    INDArray xm = xData.dup();
                    xm.reshape(-1).putScalar(i, flatX.getDouble(i) - eps);
                    double lp = evalSingleScalarLoss(op, xp, signedY, wData, dims, keepDims);
                    double lm = evalSingleScalarLoss(op, xm, signedY, wData, dims, keepDims);
                    double num = (lp - lm) / (2.0 * eps);
                    double ana = flatAnalytic.getDouble(i);
                    double err = Math.abs(ana - num);
                    if (err > maxErr) {
                        maxErr = err;
                        worstIdx = i;
                        worstAna = ana;
                        worstNum = num;
                        worstLp = lp;
                        worstLm = lm;
                    }
                }
                assertTrue(maxErr < 5e-2,
                        op + " keepDims=" + keepDims + " finite-diff mismatch: maxErr=" + maxErr
                                + " at i=" + worstIdx + " ana=" + worstAna + " num=" + worstNum
                                + " lp=" + worstLp + " lm=" + worstLm);
                sd.close();
            }
        }
    }

    private static double evalSingleScalarLoss(String op, INDArray xData, INDArray yData, INDArray wData,
                                               long[] dims, boolean keepDims) {
        SameDiff sd = SameDiff.create();
        try {
            SDVariable x = sd.constant("x", xData.dup());
            SDVariable w = sd.constant("w", wData.dup());
            SDVariable out;
            switch (op) {
                case "amean":
                    out = new AMean(sd, x, dims, keepDims).outputVariable();
                    break;
                case "asum":
                    out = new ASum(sd, x, dims, keepDims).outputVariable();
                    break;
                case "amax":
                    out = new AMax(sd, x, dims, keepDims).outputVariable();
                    break;
                case "amin":
                    out = new AMin(sd, x, dims, keepDims).outputVariable();
                    break;
                case "entropy":
                    out = new Entropy(sd, x, dims, keepDims).outputVariable();
                    break;
                case "logentropy":
                    out = new LogEntropy(sd, x, dims, keepDims).outputVariable();
                    break;
                case "dot": {
                    Dot dotOp = new Dot(sd, x, sd.constant("y", yData.dup()), dims);
                    dotOp.setKeepDims(keepDims);
                    out = dotOp.outputVariable();
                    break;
                }
                default:
                    throw new IllegalStateException(op);
            }
            out.mul(w).sum("loss");
            return sd.outputSingle(Collections.emptyMap(), "loss").getDouble(0);
        } finally {
            sd.close();
        }
    }

    @Test
    @DisplayName("Reduce dynamic SDVariable axes: doDiff parity, 3-axis CONTROL canonicalization, and double-backprop")
    public void testReduceDynamicAxesDoDiffAndDoubleBackprop() {
        final long[] shape = new long[]{2, 3, 4};
        INDArray posX = Nd4j.linspace(0.25, 0.85, 24, DataType.FLOAT).reshape(shape);
        INDArray signedX = Nd4j.create(new float[]{
                -1.7f,  0.4f, -0.9f,  1.2f,
                 0.6f, -1.5f,  1.9f, -0.3f,
                -0.5f,  1.1f, -0.2f,  1.6f,
                 1.4f, -0.8f,  0.3f, -1.8f,
                -1.1f,  0.7f, -1.3f,  0.5f,
                 0.9f, -0.6f,  1.5f, -0.4f
        }, shape);

        // 1) Dynamic SDVariable axes across all BaseReduceOp subclasses: compare against static long[] axes.
        //    Includes BOTH 2-element partial axes [0, 2] AND 3-element full axes [0, 1, 2] (exercises
        //    VulkanSegmentRecorder CONTROL-input non-canonicalization when axes length > 2).
        long[][] axisCases = new long[][]{{0, 2}, {0, 1, 2}};
        String[] dynOps = {
                "mean", "sum", "max", "min", "prod", "norm1", "norm2", "normmax", "sqnorm",
                "var_uncorr", "var_corr", "std_uncorr", "std_corr",
                "amean", "asum", "amax", "amin", "entropy", "logentropy", "shannon"
        };
        for (long[] axesArr : axisCases) {
            for (boolean keepDims : new boolean[]{false, true}) {
                long[] outShape;
                if (axesArr.length == 2) {
                    outShape = keepDims ? new long[]{1, 3, 1} : new long[]{3};
                } else {
                    outShape = keepDims ? new long[]{1, 1, 1} : new long[]{};
                }
                INDArray wData = outShape.length == 0
                        ? Nd4j.scalar(0.75f)
                        : Nd4j.linspace(0.4, 1.2, (int) Nd4j.zeros(outShape).length(), DataType.FLOAT).reshape(outShape);

                for (String op : dynOps) {
                    INDArray xData = (op.equals("entropy") || op.equals("logentropy") || op.equals("shannon"))
                            ? posX : signedX;
                    INDArray staticGrad = evalReduceGrad(op, xData, wData, axesArr, keepDims, false);
                    INDArray dynamicGrad = evalReduceGrad(op, xData, wData, axesArr, keepDims, true);
                    assertArrayEquals(staticGrad.shape(), dynamicGrad.shape(),
                            op + " axes=" + Arrays.toString(axesArr) + " keepDims=" + keepDims + " grad shape");
                    double maxDiff = staticGrad.sub(dynamicGrad).amaxNumber().doubleValue();
                    assertTrue(maxDiff < 1e-4,
                            op + " axes=" + Arrays.toString(axesArr) + " keepDims=" + keepDims
                                    + " dynamic vs static grad mismatch: maxDiff=" + maxDiff);
                }
            }
        }

        // 2) Double-backprop through 3-input dynamic-axes *Bp ops (arity = 3: x, gradO, axes).
        INDArray gOutData = Nd4j.create(new float[]{0.5f, -1.2f, 0.8f}, new long[]{3});
        INDArray uData = Nd4j.linspace(-0.5, 0.9, 24, DataType.FLOAT).reshape(shape);
        String[] bpOps = {"mean_bp", "sum_bp", "norm2_bp", "sqnorm_bp", "var_bp", "std_bp"};
        for (String bp : bpOps) {
            SameDiff sd = SameDiff.create();
            SDVariable x = sd.var("x", signedX.dup());
            SDVariable gOut = sd.var("gOut", gOutData.dup());
            SDVariable axes = sd.constant("axes", Nd4j.createFromArray(0, 2));
            SDVariable u = sd.constant("u", uData.dup());
            SDVariable gradX;
            switch (bp) {
                case "mean_bp":
                    gradX = new MeanBp(sd, x, gOut, false, axes).outputVariable();
                    break;
                case "sum_bp":
                    gradX = new SumBp(sd, x, gOut, false, axes).outputVariable();
                    break;
                case "norm2_bp":
                    gradX = new Norm2Bp(sd, x, gOut, false, axes).outputVariable();
                    break;
                case "sqnorm_bp":
                    gradX = new SquaredNormBp(sd, x, gOut, false, axes).outputVariable();
                    break;
                case "var_bp":
                    gradX = new VarianceBp(sd, x, gOut, false, axes, true).outputVariable();
                    break;
                case "std_bp":
                    gradX = new StandardDeviationBp(sd, x, gOut, false, axes, true).outputVariable();
                    break;
                default:
                    throw new IllegalStateException(bp);
            }
            gradX.mul(u).sum("loss");
            Map<String, INDArray> secondGrads = sd.calculateGradients(Collections.emptyMap(),
                    Arrays.asList("x", "gOut"));
            assertNotNull(secondGrads.get("x"), bp + " second grad x");
            assertNotNull(secondGrads.get("gOut"), bp + " second grad gOut");
            assertArrayEquals(shape, secondGrads.get("x").shape(), bp + " second grad x shape");
            assertArrayEquals(gOutData.shape(), secondGrads.get("gOut").shape(), bp + " second grad gOut shape");
            assertTrue(Double.isFinite(secondGrads.get("gOut").sumNumber().doubleValue()),
                    bp + " second grad gOut must be finite");
            sd.close();
        }

        // 3) Multi-shape reduce_mean_bp scaling invariance (Bug #20 + VulkanSegmentRecorder scalar check):
        //    execute two distinct non-canonical shapes in the same process and verify exact 1/N scaling on both.
        long[][] meanShapes = new long[][]{{1, 4, 16}, {2, 5, 7}};
        for (long[] ms : meanShapes) {
            SameDiff sd = SameDiff.create();
            SDVariable x = sd.var("x", Nd4j.ones(DataType.FLOAT, ms));
            x.mean().rename("loss");
            INDArray dx = sd.calculateGradients(Collections.emptyMap(), Collections.singletonList("x")).get("x");
            double expected = 1.0 / (ms[0] * ms[1] * ms[2]);
            double maxDiff = dx.sub(expected).amaxNumber().doubleValue();
            assertTrue(maxDiff < 1e-5, "reduce_mean_bp shape=" + Arrays.toString(ms)
                    + " expected=" + expected + " maxDiff=" + maxDiff);
            sd.close();
        }
    }

    private static INDArray evalReduceGrad(String op, INDArray xData, INDArray wData, long[] axesArr,
                                           boolean keepDims, boolean dynamicAxes) {
        SameDiff sd = SameDiff.create();
        try {
            SDVariable x = sd.var("x", xData.dup());
            SDVariable w = sd.constant("w", wData.dup());
            SDVariable axesVar = dynamicAxes ? sd.constant("axes", Nd4j.createFromArray(axesArr).castTo(DataType.INT32)) : null;
            SDVariable out;
            switch (op) {
                case "mean":
                    out = dynamicAxes ? new Mean(sd, x, axesVar, keepDims).outputVariable()
                            : new Mean(sd, x, axesArr, keepDims).outputVariable();
                    break;
                case "sum":
                    out = dynamicAxes ? new Sum(sd, x, axesVar, keepDims).outputVariable()
                            : new Sum(sd, x, axesArr, keepDims).outputVariable();
                    break;
                case "max":
                    out = dynamicAxes ? new Max(sd, x, axesVar, keepDims).outputVariable()
                            : new Max(sd, x, axesArr, keepDims).outputVariable();
                    break;
                case "min":
                    out = dynamicAxes ? new Min(sd, x, axesVar, keepDims).outputVariable()
                            : new Min(sd, x, axesArr, keepDims).outputVariable();
                    break;
                case "prod":
                    out = dynamicAxes ? new Prod(sd, x, axesVar, keepDims).outputVariable()
                            : new Prod(sd, x, axesArr, keepDims).outputVariable();
                    break;
                case "norm1":
                    out = dynamicAxes ? new Norm1(sd, x, axesVar, keepDims).outputVariable()
                            : new Norm1(sd, x, axesArr, keepDims).outputVariable();
                    break;
                case "norm2":
                    out = dynamicAxes ? new Norm2(sd, x, axesVar, keepDims).outputVariable()
                            : new Norm2(sd, x, axesArr, keepDims).outputVariable();
                    break;
                case "normmax":
                    out = dynamicAxes ? new NormMax(sd, x, axesVar, keepDims).outputVariable()
                            : new NormMax(sd, x, axesArr, keepDims).outputVariable();
                    break;
                case "sqnorm":
                    out = dynamicAxes ? new SquaredNorm(sd, x, axesVar, keepDims).outputVariable()
                            : new SquaredNorm(sd, x, axesArr, keepDims).outputVariable();
                    break;
                case "var_uncorr":
                    out = dynamicAxes ? new Variance(sd, x, axesVar, keepDims, 0.0, 0.0, false).outputVariable()
                            : new Variance(sd, x, false, keepDims, axesArr).outputVariable();
                    break;
                case "var_corr":
                    out = dynamicAxes ? new Variance(sd, x, axesVar, keepDims, 0.0, 0.0, true).outputVariable()
                            : new Variance(sd, x, true, keepDims, axesArr).outputVariable();
                    break;
                case "std_uncorr":
                    out = dynamicAxes ? new StandardDeviation(sd, x, axesVar, keepDims, 0.0, 0.0, false).outputVariable()
                            : new StandardDeviation(sd, x, false, keepDims, axesArr).outputVariable();
                    break;
                case "std_corr":
                    out = dynamicAxes ? new StandardDeviation(sd, x, axesVar, keepDims, 0.0, 0.0, true).outputVariable()
                            : new StandardDeviation(sd, x, true, keepDims, axesArr).outputVariable();
                    break;
                case "amean":
                    out = dynamicAxes ? new AMean(sd, x, axesVar, keepDims).outputVariable()
                            : new AMean(sd, x, axesArr, keepDims).outputVariable();
                    break;
                case "asum":
                    out = dynamicAxes ? new ASum(sd, x, axesVar, keepDims).outputVariable()
                            : new ASum(sd, x, axesArr, keepDims).outputVariable();
                    break;
                case "amax":
                    out = dynamicAxes ? new AMax(sd, x, axesVar, keepDims).outputVariable()
                            : new AMax(sd, x, axesArr, keepDims).outputVariable();
                    break;
                case "amin":
                    out = dynamicAxes ? new AMin(sd, x, axesVar, keepDims).outputVariable()
                            : new AMin(sd, x, axesArr, keepDims).outputVariable();
                    break;
                case "entropy":
                    out = dynamicAxes ? new Entropy(sd, x, axesVar, keepDims).outputVariable()
                            : new Entropy(sd, x, axesArr, keepDims).outputVariable();
                    break;
                case "logentropy":
                    out = dynamicAxes ? new LogEntropy(sd, x, axesVar, keepDims).outputVariable()
                            : new LogEntropy(sd, x, axesArr, keepDims).outputVariable();
                    break;
                case "shannon":
                    out = dynamicAxes ? new ShannonEntropy(sd, x, axesVar, keepDims).outputVariable()
                            : new ShannonEntropy(sd, x, axesArr, keepDims).outputVariable();
                    break;
                default:
                    throw new IllegalStateException(op);
            }
            out.mul(w).sum("loss");
            return sd.calculateGradients(Collections.emptyMap(), Collections.singletonList("x")).get("x").dup();
        } finally {
            sd.close();
        }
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
