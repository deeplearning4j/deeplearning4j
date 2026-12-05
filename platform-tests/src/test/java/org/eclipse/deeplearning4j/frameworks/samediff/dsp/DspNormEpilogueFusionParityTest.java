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
 *  *  SPDX-License-Identifier: Apache-2.0
 *  *****************************************************************************
 */
package org.eclipse.deeplearning4j.frameworks.samediff.dsp;

import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.diagnostics.DspDiagnostics;
import org.nd4j.autodiff.samediff.execution.DspPlanAssertions;
import org.nd4j.autodiff.samediff.execution.GraphExecutionMode;
import org.nd4j.autodiff.samediff.execution.PlanPhase;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;

import java.util.HashMap;
import java.util.Map;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * FusionPass pass 5c's {@code NORM_ACTIVATION} candidate: a forward batchnorm's activation
 * recorded as an epilogue offer through the producer-generic epilogue ledger
 * ({@code kernelspec/MatmulEpilogueBinding.h}, {@code EpilogueProducer::NORM}). Unlike
 * {@code EpilogueProducer::CONVOLUTION}/{@code MATMUL}, a NORM offer never carries a bias or
 * residual member (batchnorm's own gamma/beta ARE the chain's affine part --
 * {@code MatmulEpilogueBinding.h}'s own doc comment), so every case here is
 * {@code batchNorm(x, mean, var, gamma, beta, eps) -> activation}, never a bias-add variant.
 *
 * <p>No batchnorm path consumes the offer. A delegation backend is a vendor op list (ADR-0184),
 * so oneDNN, ACL, MIOpen and cuDNN apply no cross-region activation: the batchnorm vendor
 * primitive computes the normalization alone and the activation executes as its own op.
 *
 * <p>Every case matches an independent eager reference, and no case may report
 * {@code EPILOGUE_ELIDED_SKIP}: that diagnostic marks a member a consumer applied.
 */
@Tag("dsp")
@DisplayName("Batchnorm activation epilogue offers (EpilogueProducer::NORM) match the eager "
        + "reference and elide no member, because no batchnorm path consumes an epilogue")
class DspNormEpilogueFusionParityTest {

    private static final int BATCH = 2;
    private static final int CHANNELS = 4;
    private static final int HEIGHT = 5;
    private static final int WIDTH = 6;
    private static final double EPSILON = 1e-5;
    private static final double CLIP_LOW = -0.25;
    private static final double CLIP_HIGH = 0.3;

    private static final int EXECUTIONS = 8;

    enum Activation { NONE, RELU, CLAMP }

    static Stream<Arguments> cases() {
        Stream.Builder<Arguments> cases = Stream.builder();
        for (boolean nchw : new boolean[]{true, false}) {
            for (Activation activation : Activation.values()) {
                cases.add(Arguments.of(nchw ? "NCHW" : "NHWC", activation));
            }
        }
        return cases.build();
    }

    @ParameterizedTest(name = "{0}_{1}")
    @MethodSource("cases")
    void normActivationEpilogueMatchesEagerReference(String layout, Activation activation) {
        final boolean nchw = "NCHW".equals(layout);
        final int axis = nchw ? 1 : 3;
        final String ctx = layout + "/" + activation;
        DspDiagnostics.clear();
        DspDiagnostics.setCategories(DspDiagnostics.FUSION);
        DspDiagnostics.setLevel(DspDiagnostics.LEVEL_FULL);

        long[] inputShape = nchw ? new long[]{BATCH, CHANNELS, HEIGHT, WIDTH}
                : new long[]{BATCH, HEIGHT, WIDTH, CHANNELS};
        // Positive variance (batchnorm's own sqrt(var + eps) domain); mean/gamma/beta otherwise
        // unconstrained.
        INDArray mean = Nd4j.rand(DataType.FLOAT, CHANNELS).subi(0.5);
        INDArray variance = Nd4j.rand(DataType.FLOAT, CHANNELS).addi(0.1);
        INDArray gamma = Nd4j.rand(DataType.FLOAT, CHANNELS).addi(0.5);
        INDArray beta = Nd4j.rand(DataType.FLOAT, CHANNELS).subi(0.5);

        try (SameDiff sd = SameDiff.create()) {
            SDVariable x = sd.placeHolder("x", DataType.FLOAT, inputShape);
            SDVariable m = sd.constant("mean", mean);
            SDVariable v = sd.constant("variance", variance);
            SDVariable g = sd.constant("gamma", gamma);
            SDVariable b = sd.constant("beta", beta);
            SDVariable normed = sd.nn().batchNorm(x, m, v, g, b, EPSILON, axis);
            SDVariable out;
            switch (activation) {
                case RELU:
                    out = sd.nn().relu("out", normed, 0.0);
                    break;
                case CLAMP:
                    out = sd.math().clipByValue("out", normed, CLIP_LOW, CLIP_HIGH);
                    break;
                default:
                    out = normed;
                    break;
            }
            sd.setOutputs(out.name());
            sd.setGraphExecutionMode(GraphExecutionMode.AUTO);

            for (int step = 0; step < EXECUTIONS; step++) {
                INDArray input = Nd4j.rand(DataType.FLOAT, inputShape).subi(0.5);
                Map<String, INDArray> feeds = new HashMap<>();
                feeds.put("x", input);
                INDArray actual = sd.output(feeds, out.name()).get(out.name());
                INDArray expected = eagerReference(input, mean, variance, gamma, beta, axis, activation);
                assertTrue(expected.equalsWithEps(actual, 1e-3),
                        ctx + " step=" + step + " expected=" + expected + " actual=" + actual);
            }
            DspPlanAssertions.assertPhaseReached(sd, PlanPhase.REPLAYING, ctx);

            String report = DspDiagnostics.getJsonReport();

            if (activation == Activation.NONE) {
                // A lone batchnorm, no downstream activation: Pass 5c needs chain length >= 2 and
                // never forms a candidate here.
                assertFalse(report.contains("applied NORM_ACTIVATION epilogue offer")
                                || report.contains("applied NORM_ACTIVATION in-place fusion"),
                        ctx + " formed a NORM_ACTIVATION chain with nothing to fuse: " + report);
                return;
            }

            boolean offered = report.contains("applied NORM_ACTIVATION epilogue offer");
            boolean formed = offered || report.contains("applied NORM_ACTIVATION in-place fusion");
            assertTrue(formed, ctx + " FusionPass never formed the NORM_ACTIVATION chain: " + report);

            // The activation runs as its own op after the batchnorm.
            assertNoElision(ctx, report);
        }
    }

    private static void assertNoElision(String ctx, String report) {
        assertFalse(report.contains("EPILOGUE_ELIDED_SKIP"),
                ctx + " a chain member was elided but no batchnorm path consumes an epilogue offer: "
                        + report);
    }

    private static INDArray eagerReference(INDArray input, INDArray mean, INDArray variance, INDArray gamma,
                                           INDArray beta, int axis, Activation activation) {
        INDArray normed = Nd4j.nn().batchNorm(input, mean, variance, gamma, beta, EPSILON, axis);
        switch (activation) {
            case RELU:
                return Nd4j.nn().relu(normed, 0.0);
            case CLAMP:
                return Nd4j.math().clipByValue(normed, CLIP_LOW, CLIP_HIGH);
            default:
                return normed;
        }
    }
}
