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
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.TrainingConfig;
import org.nd4j.autodiff.samediff.execution.DynamicShapePlanExecutor;
import org.nd4j.autodiff.samediff.execution.GraphExecutionMode;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.common.tests.tags.NativeTag;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.dataset.DataSet;
import org.nd4j.linalg.dataset.adapter.SingletonDataSetIterator;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.learning.config.Adam;
import org.nd4j.linalg.learning.config.IUpdater;
import org.nd4j.linalg.learning.config.Nesterovs;
import org.nd4j.linalg.learning.config.Sgd;
import org.nd4j.weightinit.impl.XavierInitScheme;
import org.nd4j.weightinit.impl.ZeroInitScheme;

import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.*;
import static org.nd4j.linalg.api.buffer.DataType.FLOAT;

/**
 * Training whose gradient graph replays from captured CUDA graphs (DSP AUTO) must produce the
 * loss curve of training without DSP.
 *
 * <p>An op that reads device data on the host while its graph is captured gets the stale host
 * copy, and the captured graph replays that value on every later step. Found 2026-10-04 in
 * {@code DspOptimizedSlotBySlotTest}, whose gradient graph ran in AUTO: the length-1 bias copy
 * in {@code xw_plus_b}, and the host reads of the weight sum / non-zero weight count in
 * {@code softmax_cross_entropy_loss(_grad)} and {@code mean_sqerr_loss(_grad)}. Training then
 * diverged from the legacy path, and the softmax loss read 0 after the first capture.
 *
 * <p>Both models use the default MEAN_BY_NONZERO_WEIGHT_COUNT reduction; the linear model has a
 * single output, so its bias has length 1.
 */
@Slf4j
@NativeTag
@Tag(TagNames.SAMEDIFF)
@DisplayName("DSP captured training matches legacy training")
public class DspCaptureTrainingParityTest {

    private static final int EPOCHS = 10;
    // Same model, data, weights and updater on both paths: only kernel rounding may differ.
    private static final double LOSS_REL_TOL = 1e-4;

    private boolean dspWasEnabled;

    @BeforeEach
    public void setUp() {
        dspWasEnabled = InferenceSession.isDynamicShapePlanEnabled();
        Nd4j.getExecutioner().commit();
    }

    @AfterEach
    public void tearDown() {
        InferenceSession.setDynamicShapePlanEnabled(dspWasEnabled);
        Nd4j.getExecutioner().commit();
    }

    static Stream<Arguments> cases() {
        return Stream.of("linearMse", "softmaxCe").flatMap(model -> Stream.of(
                Arguments.of(model, "SGD", new Sgd(1e-2)),
                Arguments.of(model, "Adam", new Adam(1e-3)),
                Arguments.of(model, "Nesterovs", new Nesterovs(1e-2, 0.9))));
    }

    @ParameterizedTest(name = "{0}/{1}")
    @MethodSource("cases")
    @Tag(TagNames.TRAINING)
    @DisplayName("Training: captured gradient graph gives the legacy loss curve")
    public void testCapturedTrainingMatchesLegacy(String model, String updaterName, IUpdater updater) {
        String label = model + "/" + updaterName;
        DataSet ds = trainingData(model);

        // Build both before training either, so both start from the same seeded weights.
        InferenceSession.setDynamicShapePlanEnabled(false);
        SameDiff legacy = buildModel(model);
        InferenceSession.setDynamicShapePlanEnabled(true);
        SameDiff dsp = buildModel(model);
        dsp.setGraphExecutionMode(GraphExecutionMode.AUTO);
        try {
            InferenceSession.setDynamicShapePlanEnabled(false);
            INDArray legacyCurve = fit(legacy, updater, ds);

            InferenceSession.setDynamicShapePlanEnabled(true);
            INDArray dspCurve = fit(dsp, updater, ds);
            log.info("[{}] legacy={} dsp={}", label, legacyCurve, dspCurve);

            if (!Nd4j.getEnvironment().isCPU()) {
                // Without a captured segment this test says nothing about capture.
                DynamicShapePlanExecutor executor = dsp.getLastTrainingSession().getDynamicShapePlanExecutor();
                assertNotNull(executor, label + ": training did not run through a DSP plan");
                Pointer plan = executor.getNativePlanHandle();
                assertNotNull(plan, label + ": the training session has no native DSP plan");
                int captured = Nd4j.getNativeOps().getPlanNumCapturedGraphSegments(plan);
                assertTrue(captured >= 1, label + ": the gradient graph captured no segment (" + captured + ")");
            }

            assertEquals(legacyCurve.length(), dspCurve.length(), label + ": loss curve lengths differ");
            for (int i = 0; i < legacyCurve.length(); i++) {
                double legacyLoss = legacyCurve.getDouble(i);
                double dspLoss = dspCurve.getDouble(i);
                assertTrue(Double.isFinite(dspLoss) && dspLoss > 0.0,
                        label + ": DSP loss at epoch " + i + " is " + dspLoss + " (curve " + dspCurve + ")");
                double relDiff = Math.abs(dspLoss - legacyLoss) / Math.abs(legacyLoss);
                assertTrue(relDiff <= LOSS_REL_TOL,
                        label + ": epoch " + i + " legacy=" + legacyLoss + " dsp=" + dspLoss
                                + " relDiff=" + relDiff + " > " + LOSS_REL_TOL);
            }
        } finally {
            legacy.close();
            dsp.close();
        }
    }

    private static INDArray fit(SameDiff sd, IUpdater updater, DataSet ds) {
        sd.setTrainingConfig(new TrainingConfig.Builder()
                .updater(updater)
                .dataSetFeatureMapping("input")
                .dataSetLabelMapping("labels")
                .build());
        return sd.fit(new SingletonDataSetIterator(ds), EPOCHS).getLossCurve().getLossValues();
    }

    private static SameDiff buildModel(String model) {
        Nd4j.getRandom().setSeed(123);
        int nIn = model.equals("linearMse") ? 4 : 8;
        int nOut = model.equals("linearMse") ? 1 : 3;
        SameDiff sd = SameDiff.create();
        SDVariable input = sd.placeHolder("input", FLOAT, -1, nIn);
        SDVariable labels = sd.placeHolder("labels", FLOAT, -1, nOut);
        SDVariable w = sd.var("w", new XavierInitScheme('c', nIn, nOut), FLOAT, nIn, nOut);
        SDVariable b = sd.var("b", new ZeroInitScheme('c'), FLOAT, nOut);
        SDVariable out = sd.nn.linear("out", input, w, b);
        if (model.equals("linearMse")) {
            sd.loss.meanSquaredError("loss", labels, out, null);
        } else {
            sd.loss.softmaxCrossEntropy("loss", labels, out, null);
        }
        return sd;
    }

    private static DataSet trainingData(String model) {
        Nd4j.getRandom().setSeed(623);
        if (model.equals("linearMse")) {
            INDArray features = Nd4j.randn(FLOAT, 8, 4);
            INDArray labels = features.mmul(Nd4j.randn(FLOAT, 4, 1).muli(0.5))
                    .addi(Nd4j.randn(FLOAT, 8, 1).muli(0.1));
            return new DataSet(features, labels);
        }
        INDArray features = Nd4j.randn(FLOAT, 32, 8);
        INDArray labels = Nd4j.zeros(FLOAT, 32, 3);
        for (int i = 0; i < 32; i++) {
            labels.putScalar(i, features.getRow(i).sumNumber().doubleValue() > 0 ? 1 : 0, 1.0f);
        }
        return new DataSet(features, labels);
    }
}
