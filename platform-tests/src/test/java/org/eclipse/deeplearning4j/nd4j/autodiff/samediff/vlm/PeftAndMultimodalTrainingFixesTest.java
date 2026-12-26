/* *****************************************************************************
 *
 *
 *
 * This program and the accompanying materials are made available under the
 * terms of the Apache License, Version 2.0 which is available at
 * https://www.apache.org/licenses/LICENSE-2.0.
 *  See the NOTICE file distributed with this work for additional
 *  information regarding copyright ownership.
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
 * WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
 * License for the specific language governing permissions and limitations
 * under the License.
 *
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/

package org.eclipse.deeplearning4j.nd4j.autodiff.samediff.vlm;

import org.eclipse.deeplearning4j.vlm.training.VlmTrainingExample;
import org.eclipse.deeplearning4j.vlm.training.VlmTrainingPipeline;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.TrainingConfig;
import org.nd4j.autodiff.samediff.config.DoraConfig;
import org.nd4j.autodiff.samediff.config.IA3Config;
import org.nd4j.autodiff.samediff.config.LohaConfig;
import org.nd4j.autodiff.samediff.config.LoraConfig;
import org.nd4j.autodiff.samediff.config.TaskType;
import org.nd4j.autodiff.samediff.config.VlmFineTuneConfig;
import org.nd4j.autodiff.samediff.config.VlmGRPOConfig;
import org.nd4j.autodiff.samediff.config.VlmTrainingConfig;
import org.nd4j.autodiff.samediff.peft.PeftModel;
import org.nd4j.autodiff.samediff.rl.RewardFunction;
import org.nd4j.autodiff.samediff.rl.SamplingStrategy;
import org.nd4j.autodiff.samediff.rl.VlmGRPOTrainer;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.BaseNd4jTestWithBackends;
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
import java.util.List;
import java.util.Map;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

@Tag(TagNames.SAMEDIFF)
@DisplayName("PEFT & Multimodal Training Regression Tests")
public class PeftAndMultimodalTrainingFixesTest extends BaseNd4jTestWithBackends {

    @Test
    @DisplayName("VlmTrainingPipeline.train(List<VlmTrainingExample>) executes end-to-end with null image mask slot")
    public void testVlmTrainingPipelineEndToEndWithExamples() {
        Nd4j.getRandom().setSeed(42);
        SameDiff visionEncoder = SameDiff.create();
        SDVariable pixels = visionEncoder.placeHolder("pixel_values", DataType.FLOAT, -1, 4, 8);
        SDVariable vW = visionEncoder.var("vision_encoder/patch_proj",
                Nd4j.randn(DataType.FLOAT, 8, 16).muli(0.1));
        visionEncoder.mmul("vision_features", pixels, vW);

        SameDiff decoder = SameDiff.create();
        SDVariable img = decoder.placeHolder("image_features", DataType.FLOAT, -1, 4, 8);
        SDVariable inputIds = decoder.placeHolder("input_ids", DataType.INT64, -1, -1);
        SDVariable labels = decoder.placeHolder("labels", DataType.INT64, -1, -1);
        SDVariable lossMask = decoder.placeHolder("loss_mask", DataType.FLOAT, -1, -1);

        SDVariable pW = decoder.var("projector/w1", Nd4j.randn(DataType.FLOAT, 8, 16).muli(0.15));
        SDVariable visCtx = decoder.nn().gelu(decoder.mmul(img, pW)).mean(true, 1);
        SDVariable emb = decoder.var("llm/embed", Nd4j.randn(DataType.FLOAT, 128, 16).muli(0.15));
        SDVariable fused = decoder.gather(emb, inputIds, 0).add(visCtx);
        SDVariable qW = decoder.var("llm/q_proj", Nd4j.randn(DataType.FLOAT, 16, 16).muli(0.15));
        SDVariable headW = decoder.var("llm/lm_head", Nd4j.randn(DataType.FLOAT, 16, 128).muli(0.12));
        SDVariable logits = decoder.mmul(fused.add(decoder.nn().gelu(decoder.mmul(fused, qW))), headW);

        SDVariable logProbs = decoder.nn().logSoftmax("log_probs", logits, -1);
        SDVariable oneHot = decoder.oneHot("labels_oh", labels, 128).castTo(DataType.FLOAT);
        SDVariable nll = logProbs.mul(oneHot).sum(-1).neg().mul(lossMask);
        nll.sum().div(lossMask.sum().add(1e-6)).rename("loss");

        LoraConfig lora = LoraConfig.builder()
                .r(4)
                .loraAlpha(8)
                .loraDropout(0.0)
                .targetModules(Collections.singletonList("q_proj"))
                .taskType(TaskType.CAUSAL_LM)
                .build();
        VlmFineTuneConfig vlmCfg = VlmFineTuneConfig.builder()
                .freezeVisionEncoder(true)
                .trainProjector(true)
                .llmLoraConfig(lora)
                .build();
        VlmTrainingConfig trainCfg = VlmTrainingConfig.builder()
                .learningRate(1e-2)
                .minLearningRate(1e-3)
                .warmupRatio(0.1)
                .numEpochs(6)
                .gradientAccumulationSteps(1)
                .computeDataType(DataType.FLOAT)
                .weightDecay(0.0)
                .build();

        VlmTrainingPipeline pipeline = VlmTrainingPipeline.create(visionEncoder, decoder, vlmCfg, trainCfg);
        List<VlmTrainingExample> examples = Arrays.asList(
                VlmTrainingExample.builder()
                        .imageFeatures(Nd4j.randn(DataType.FLOAT, 4, 8))
                        .prompt("Describe chart:")
                        .response(" Rising blue bars across four quarters.")
                        .build(),
                VlmTrainingExample.builder()
                        .imageFeatures(Nd4j.randn(DataType.FLOAT, 4, 8))
                        .prompt("Read table:")
                        .response(" Two columns showing revenue and cost.")
                        .build());

        // Directly invokes VlmTrainingPipeline.train(List<VlmTrainingExample>) — previously crashed
        // on MultiDataSet mask length mismatch and MultiDataSet.setCloseable NPE.
        pipeline.train(examples);

        INDArray loraB = pipeline.getDecoderModel().getVariable("llm_q_proj_lora_B").getArr();
        assertTrue(loraB.amaxNumber().doubleValue() > 1e-6,
                "LoRA B weight must receive non-zero gradient updates during VlmTrainingPipeline.train(examples)");
    }

    @Test
    @DisplayName("VlmGRPOTrainer.trainStep handles 4D [batch, 3, H, W] image_input tensors via slice/putSlice")
    public void testVlmGrpoTrainerStepWith4DImageTensor() {
        Nd4j.getRandom().setSeed(42);
        SameDiff policy = buildMinimalPolicy();
        SameDiff ref = buildMinimalPolicy();

        VlmFineTuneConfig vlmCfg = VlmFineTuneConfig.builder()
                .freezeVisionEncoder(true)
                .trainProjector(true)
                .imageResolution(14)
                .patchSize(7)
                .maxImageTokens(4)
                .build();
        VlmGRPOConfig grpoCfg = VlmGRPOConfig.builder()
                .policyLogitVariable("logits")
                .inputVariable("input")
                .vocabSize(8)
                .groupSize(2)
                .completionsPerImage(2)
                .imageAwareReward(true)
                .learningRate(5e-3)
                .maxNewTokens(8)
                .logits2D(true)
                .vlmConfig(vlmCfg)
                .build();

        SamplingStrategy sampler = new SamplingStrategy() {
            @Override
            public INDArray generate(SameDiff model, INDArray prompts, int maxNewTokens, String logitVariable) {
                return prompts.dup();
            }

            @Override
            public INDArray generateMultiple(SameDiff model, INDArray prompts, int numCompletions,
                                             int maxNewTokens, String logitVariable) {
                long b = prompts.size(0);
                return Nd4j.randn(DataType.FLOAT, b * numCompletions, 8);
            }
        };
        RewardFunction reward = (prompts, completions) -> Nd4j.rand(DataType.FLOAT, (int) completions.size(0));

        VlmGRPOTrainer trainer = new VlmGRPOTrainer(policy, ref, grpoCfg, sampler, reward);

        Map<String, INDArray> inputs = new HashMap<>();
        inputs.put("prompts", Nd4j.randn(DataType.FLOAT, 2, 8));
        inputs.put(grpoCfg.getImageInputVariable(), Nd4j.rand(DataType.FLOAT, 2, 3, 14, 14));

        double loss = trainer.trainStep(inputs);
        assertTrue(Double.isFinite(loss), "VLM-GRPO step with 4D image_input must succeed with finite loss, got: " + loss);
    }

    @Test
    @DisplayName("PeftModel auto-marks adapter variables mutable so pre-fit and post-fit eval sees updated weights")
    public void testPeftLoraPreAndPostFitInferenceSeesUpdatedWeights() {
        Nd4j.getRandom().setSeed(42);
        SameDiff base = buildSequenceClassifier();
        LoraConfig cfg = LoraConfig.builder()
                .r(4)
                .loraAlpha(8)
                .loraDropout(0.0)
                .targetModules(Arrays.asList("proj_1", "head"))
                .taskType(TaskType.FEATURE_EXTRACTION)
                .build();
        PeftModel peft = PeftModel.fromPretrained(base, cfg);
        SameDiff model = peft.getModel();

        INDArray x = buildSeqFeatures(16);
        INDArray y = buildSeqLabels(16);
        // Deliberately do NOT call markDynamicShapePlanInputsMutable manually — PeftModel must do it.
        double lossBefore = evalSeqLoss(model, x, y);
        fitSeq(model, x, y, 25, 1.5e-2);
        double lossAfter = evalSeqLoss(model, x, y);

        assertTrue(lossAfter < lossBefore * 0.5,
                "Post-fit inference must reflect updated LoRA weights (before=" + lossBefore + ", after=" + lossAfter + ")");
    }

    @Test
    @DisplayName("PeftModel DoRA supports rectangular weights and rank-3 sequence activations with identity init")
    public void testPeftDoraRectangularAndRank3Activations() {
        Nd4j.getRandom().setSeed(42);
        SameDiff base = buildSequenceClassifier();
        INDArray x = buildSeqFeatures(16);
        INDArray y = buildSeqLabels(16);
        double baseLoss = evalSeqLoss(base.dup(), x, y);

        DoraConfig cfg = DoraConfig.builder()
                .r(4)
                .loraAlpha(8)
                .loraDropout(0.0)
                .magnitudeInit("pretrained")
                .targetModules(Arrays.asList("proj_1", "head")) // proj_1 is [8, 16] on rank-3; head is [16, 4] on rank-2
                .taskType(TaskType.FEATURE_EXTRACTION)
                .build();
        PeftModel peft = PeftModel.fromPretrained(base, cfg);
        SameDiff model = peft.getModel();

        double initLoss = evalSeqLoss(model, x, y);
        assertEquals(baseLoss, initLoss, 1e-3,
                "DoRA with B=0 and pretrained column-norm magnitude must match base model at init");

        fitSeq(model, x, y, 25, 1.5e-2);
        double endLoss = evalSeqLoss(model, x, y);
        assertTrue(endLoss < initLoss * 0.5,
                "DoRA on rectangular & rank-3 layers must reduce loss (init=" + initLoss + ", end=" + endLoss + ")");
    }

    @Test
    @DisplayName("PeftModel LoHa breaks 0*0 saddle point while preserving zero initial delta")
    public void testPeftLohaConvergesWithoutSaddlePoint() {
        Nd4j.getRandom().setSeed(42);
        SameDiff base = buildSequenceClassifier();
        INDArray x = buildSeqFeatures(16);
        INDArray y = buildSeqLabels(16);
        double baseLoss = evalSeqLoss(base.dup(), x, y);

        LohaConfig cfg = LohaConfig.builder()
                .dim(4)
                .alpha(8.0)
                .targetModules(Arrays.asList("proj_1", "head"))
                .taskType(TaskType.FEATURE_EXTRACTION)
                .build();
        PeftModel peft = PeftModel.fromPretrained(base, cfg);
        SameDiff model = peft.getModel();

        double initLoss = evalSeqLoss(model, x, y);
        assertEquals(baseLoss, initLoss, 1e-4,
                "LoHa with B1=0 must produce exact zero initial delta");

        fitSeq(model, x, y, 25, 1.5e-2);
        double endLoss = evalSeqLoss(model, x, y);
        assertTrue(endLoss < initLoss * 0.5,
                "LoHa must converge cleanly without manual B2 re-init (init=" + initLoss + ", end=" + endLoss + ")");
    }

    @Test
    @DisplayName("PeftModel IA3 wires scaling vectors into the compute graph and trains")
    public void testPeftIA3WiredIntoGraphAndTrains() {
        Nd4j.getRandom().setSeed(42);
        SameDiff base = buildSequenceClassifier();
        INDArray x = buildSeqFeatures(16);
        INDArray y = buildSeqLabels(16);
        double baseLoss = evalSeqLoss(base.dup(), x, y);

        IA3Config cfg = IA3Config.builder()
                .targetModules(Arrays.asList("proj_1", "head"))
                .initToOne(true)
                .taskType(TaskType.FEATURE_EXTRACTION)
                .build();
        PeftModel peft = PeftModel.fromPretrained(base, cfg);
        SameDiff model = peft.getModel();

        double initLoss = evalSeqLoss(model, x, y);
        assertEquals(baseLoss, initLoss, 1e-4,
                "IA3 initialized to ones must match base model at init");

        INDArray baseWeightBefore = model.getVariable("proj_1").getArr().dup();
        fitSeq(model, x, y, 30, 5e-2);
        double endLoss = evalSeqLoss(model, x, y);
        double baseDrift = model.getVariable("proj_1").getArr().sub(baseWeightBefore).amaxNumber().doubleValue();

        assertEquals(0.0, baseDrift, 1e-9, "Base weight must stay frozen during IA3 training");
        assertTrue(endLoss < initLoss * 0.8,
                "IA3 scaling vectors must participate in backprop and reduce loss (init=" + initLoss + ", end=" + endLoss + ")");
    }

    private static SameDiff buildMinimalPolicy() {
        SameDiff sd = SameDiff.create();
        SDVariable in = sd.placeHolder("input", DataType.FLOAT, -1, 8);
        SDVariable vW = sd.var("vision_encoder/patch", Nd4j.randn(DataType.FLOAT, 8, 8).muli(0.1));
        SDVariable pW = sd.var("projector/w1", Nd4j.randn(DataType.FLOAT, 8, 8).muli(0.1));
        SDVariable h = sd.nn().gelu(sd.mmul(sd.mmul(in, vW).add(in), pW));
        SDVariable head = sd.var("llm/out", Nd4j.randn(DataType.FLOAT, 8, 8).muli(0.1));
        sd.mmul(h, head).rename("logits");
        return sd;
    }

    private static SameDiff buildSequenceClassifier() {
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

    private static double evalSeqLoss(SameDiff sd, INDArray x, INDArray y) {
        Map<String, INDArray> feed = new HashMap<>();
        feed.put("x", x);
        feed.put("y", y);
        return sd.outputSingle(feed, "loss").getDouble(0);
    }

    private static void fitSeq(SameDiff sd, INDArray x, INDArray y, int epochs, double lr) {
        MultiDataSetIterator iter = new SingletonMultiDataSetIterator(
                new MultiDataSet(new INDArray[]{x}, new INDArray[]{y}));
        sd.setTrainingConfig(TrainingConfig.builder()
                .updater(new Adam(lr))
                .dataSetFeatureMapping("x")
                .dataSetLabelMapping("y")
                .build());
        for (int e = 0; e < epochs; e++) {
            sd.fit(iter, 1);
            iter.reset();
        }
    }
}
