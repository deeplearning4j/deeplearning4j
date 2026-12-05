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

import org.eclipse.deeplearning4j.frameworks.samediff.dsp.DspMatmulEpilogueFusionParityTest.ExtendedActivation;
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
import org.nd4j.linalg.api.ops.impl.layers.convolution.config.Conv2DConfig;
import org.nd4j.linalg.api.ops.impl.layers.convolution.config.Conv3DConfig;
import org.nd4j.linalg.factory.Nd4j;

import java.util.HashMap;
import java.util.Map;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * FusionPass pass 5b's {@code CONVOLUTION_BIAS_ACTIVATION} candidate: a forward convolution's
 * bias add and/or activation recorded as an epilogue offer through the producer-generic epilogue
 * ledger ({@code kernelspec/MatmulEpilogueBinding.h}, {@code EpilogueProducer::CONVOLUTION}). No
 * convolution path consumes the offer: a delegation backend is a vendor op list (ADR-0184), so
 * oneDNN, cuDNN, MIOpen, ACL and MPS apply no cross-region bias or activation, and every chain
 * member executes as its own op. Chain shapes:
 * <ul>
 *   <li>{@link Chain#OWN_BIAS}: {@code conv2d(x, w, b) -> activation}. The bias is the
 *   primitive's own operand, so the offer is the activation alone (member 1).</li>
 *   <li>{@link Chain#BIAS_ADD}: {@code conv2d(x, w) -> biasadd(b, nchw) [-> activation]}, the
 *   matmul-shaped chain (bias member 1, activation member 2).</li>
 *   <li>{@link Chain#TRAILING_ADD}: {@code conv2d(x, w) -> add(b) [-> activation]}. A rank-1
 *   TRAILING add broadcasts along the LAST axis, which is the channel axis only for NHWC; for
 *   NCHW the shapes below make W equal to the channel count so the add is valid but is NOT a
 *   channel bias -- the fusion pass must decline it.</li>
 *   <li>{@link Chain#NO_BIAS}: {@code conv2d(x, w) -> activation}.</li>
 * </ul>
 * Every case must match an independent eager reference, and no case may report
 * {@code EPILOGUE_ELIDED_SKIP}: that diagnostic marks a member a consumer applied, and no
 * convolution path is a consumer.
 */
@Tag("dsp")
@DisplayName("Convolution bias/activation epilogue offers match the eager reference and elide "
        + "no member, because no convolution path consumes an epilogue")
class DspConvolutionEpilogueFusionParityTest {

    private static final int BATCH = 2;
    private static final int IN_CHANNELS = 3;
    private static final int OUT_CHANNELS = 4;
    private static final int HEIGHT = 6;
    // 2x2 VALID kernel: output width 4 == OUT_CHANNELS, so an NCHW rank-1 TRAILING add of a
    // channel-length bias is shape-valid while broadcasting along W, not C.
    private static final int WIDTH = 5;
    private static final int KERNEL = 2;

    private static final int EXECUTIONS = 8;

    enum Chain { OWN_BIAS, BIAS_ADD, TRAILING_ADD, NO_BIAS }

    enum Activation { NONE, RELU, GELU }

    static Stream<Arguments> cases() {
        Stream.Builder<Arguments> cases = Stream.builder();
        for (boolean nchw : new boolean[]{true, false}) {
            for (Chain chain : Chain.values()) {
                for (Activation activation : Activation.values()) {
                    // Without an activation, OWN_BIAS and NO_BIAS have no epilogue member.
                    if (activation == Activation.NONE && (chain == Chain.OWN_BIAS || chain == Chain.NO_BIAS)) continue;
                    cases.add(Arguments.of(nchw ? "NCHW" : "NHWC", chain, activation));
                }
            }
        }
        return cases.build();
    }

    @ParameterizedTest(name = "{0}_{1}_{2}")
    @MethodSource("cases")
    void convolutionEpilogueMatchesEagerReference(String layout, Chain chain, Activation activation) {
        final boolean nchw = "NCHW".equals(layout);
        final String ctx = layout + "/" + chain + "/" + activation;
        DspDiagnostics.clear();
        DspDiagnostics.setCategories(DspDiagnostics.FUSION);
        DspDiagnostics.setLevel(DspDiagnostics.LEVEL_FULL);

        Conv2DConfig config = Conv2DConfig.builder().kH(KERNEL).kW(KERNEL)
                .dataFormat(nchw ? Conv2DConfig.NCHW : Conv2DConfig.NHWC).build();
        long[] inputShape = nchw ? new long[]{BATCH, IN_CHANNELS, HEIGHT, WIDTH}
                : new long[]{BATCH, HEIGHT, WIDTH, IN_CHANNELS};
        INDArray weights = Nd4j.rand(DataType.FLOAT, KERNEL, KERNEL, IN_CHANNELS, OUT_CHANNELS).subi(0.5);
        INDArray bias = Nd4j.rand(DataType.FLOAT, OUT_CHANNELS).subi(0.5);

        try (SameDiff sd = SameDiff.create()) {
            SDVariable x = sd.placeHolder("x", DataType.FLOAT, inputShape);
            SDVariable w = sd.constant("w", weights);
            SDVariable b = sd.constant("b", bias);
            SDVariable produced;
            switch (chain) {
                case OWN_BIAS:
                    produced = sd.cnn().conv2d("conv", x, w, b, config);
                    break;
                case BIAS_ADD:
                    produced = sd.nn().biasAdd("biased", sd.cnn().conv2d("conv", x, w, config), b, nchw);
                    break;
                case TRAILING_ADD:
                    produced = sd.cnn().conv2d("conv", x, w, config).add("biased", b);
                    break;
                default:
                    produced = sd.cnn().conv2d("conv", x, w, config);
                    break;
            }
            SDVariable out;
            switch (activation) {
                case RELU:
                    out = sd.nn().relu("out", produced, 0.0);
                    break;
                case GELU:
                    out = sd.nn().gelu("out", produced);
                    break;
                default:
                    out = produced;
                    break;
            }
            sd.setOutputs(out.name());
            sd.setGraphExecutionMode(GraphExecutionMode.AUTO);

            for (int step = 0; step < EXECUTIONS; step++) {
                INDArray input = Nd4j.rand(DataType.FLOAT, inputShape).subi(0.5);
                Map<String, INDArray> feeds = new HashMap<>();
                feeds.put("x", input);
                INDArray actual = sd.output(feeds, out.name()).get(out.name());
                INDArray expected = eagerReference(input, weights, bias, config, nchw, chain, activation);
                assertTrue(expected.equalsWithEps(actual, 1e-3),
                        ctx + " step=" + step + " expected=" + expected + " actual=" + actual);
            }
            DspPlanAssertions.assertPhaseReached(sd, PlanPhase.REPLAYING, ctx);

            // The JSON report drains the event ring (each event's message); the plan report is
            // only the per-category summary table.
            String report = DspDiagnostics.getJsonReport();
            boolean offered = report.contains("applied CONVOLUTION_BIAS_ACTIVATION epilogue offer");
            boolean formed = offered
                    || report.contains("applied CONVOLUTION_BIAS_ACTIVATION in-place fusion (no fused epilogue)");
            boolean channelBiasChain = chain != Chain.TRAILING_ADD || !nchw;
            if (!channelBiasChain) {
                // An add along W is not a channel bias: never fused as one.
                assertFalse(offered, ctx + " fused a TRAILING add that broadcasts off the channel axis: " + report);
                assertFalse(report.contains("EPILOGUE_ELIDED_SKIP"),
                        ctx + " elided a member of a chain that was never offered: " + report);
                return;
            }
            assertTrue(formed, ctx + " FusionPass never formed the CONVOLUTION_BIAS_ACTIVATION chain: " + report);
            assertNoElision(ctx, report);
        }
    }

    /**
     * No convolution path consumes an epilogue offer, so no chain member is ever elided: each
     * executes as its own op and the eager-reference comparison at every step proves none was
     * dropped or applied twice.
     */
    private static void assertNoElision(String ctx, String report) {
        assertFalse(report.contains("EPILOGUE_ELIDED_SKIP"),
                ctx + " a chain member was elided but no convolution path consumes an epilogue offer: " + report);
    }

    /** Where the central RESIDUAL stage sits in a conv -&gt; biasadd chain. */
    enum ResidualOrder { RESIDUAL_ONLY, RESIDUAL_THEN_SIGMOID, SIGMOID_THEN_RESIDUAL }

    static Stream<Arguments> extendedCases() {
        Stream.Builder<Arguments> cases = Stream.builder();
        for (boolean nchw : new boolean[]{true, false}) {
            for (ExtendedActivation activation : ExtendedActivation.values()) {
                cases.add(Arguments.of(nchw ? "NCHW" : "NHWC", activation));
            }
        }
        return cases.build();
    }

    /**
     * conv2d -&gt; biasadd -&gt; activation for every activation the central ledger classifies beyond
     * relu / sigmoid-gelu (DspMatmulEpilogueFusionParityTest.ExtendedActivation: the family and
     * parameters the offer must carry). Parity at every step; an offer must carry exactly that
     * family; no member is elided.
     */
    @ParameterizedTest(name = "{0}_{1}")
    @MethodSource("extendedCases")
    void extendedActivationEpilogueMatchesEagerReference(String layout, ExtendedActivation activation) {
        final boolean nchw = "NCHW".equals(layout);
        final String ctx = layout + "/BIAS_ADD/" + activation;
        DspDiagnostics.clear();
        DspDiagnostics.setCategories(DspDiagnostics.FUSION);
        DspDiagnostics.setLevel(DspDiagnostics.LEVEL_FULL);

        Conv2DConfig config = Conv2DConfig.builder().kH(KERNEL).kW(KERNEL)
                .dataFormat(nchw ? Conv2DConfig.NCHW : Conv2DConfig.NHWC).build();
        long[] inputShape = inputShape(nchw);
        INDArray weights = Nd4j.rand(DataType.FLOAT, KERNEL, KERNEL, IN_CHANNELS, OUT_CHANNELS).subi(0.5);
        INDArray bias = Nd4j.rand(DataType.FLOAT, OUT_CHANNELS).subi(0.5);

        try (SameDiff sd = SameDiff.create()) {
            SDVariable x = sd.placeHolder("x", DataType.FLOAT, inputShape);
            SDVariable w = sd.constant("w", weights);
            SDVariable b = sd.constant("b", bias);
            SDVariable biased = sd.nn().biasAdd("biased", sd.cnn().conv2d("conv", x, w, config), b, nchw);
            SDVariable out = activation.apply(sd, "out", biased);
            sd.setOutputs(out.name());
            sd.setGraphExecutionMode(GraphExecutionMode.AUTO);

            for (int step = 0; step < EXECUTIONS; step++) {
                INDArray input = Nd4j.rand(DataType.FLOAT, inputShape).subi(0.5).muli(activation.inputScale);
                Map<String, INDArray> feeds = new HashMap<>();
                feeds.put("x", input);
                INDArray actual = sd.output(feeds, out.name()).get(out.name());
                INDArray expected = activation.reference(
                        Nd4j.nn().biasAdd(Nd4j.cnn().conv2d(input, weights, config), bias, nchw));
                assertTrue(expected.equalsWithEps(actual, 1e-3),
                        ctx + " step=" + step + " expected=" + expected + " actual=" + actual);
            }
            DspPlanAssertions.assertPhaseReached(sd, PlanPhase.REPLAYING, ctx);

            String report = DspDiagnostics.getJsonReport();
            boolean offered = report.contains("applied CONVOLUTION_BIAS_ACTIVATION epilogue offer");
            boolean formed = offered
                    || report.contains("applied CONVOLUTION_BIAS_ACTIVATION in-place fusion (no fused epilogue)");
            assertTrue(formed, ctx + " FusionPass never formed the CONVOLUTION_BIAS_ACTIVATION chain: " + report);
            assertNoElision(ctx, report);
            if (!offered) return;
            String family = "BIAS_" + activation.family;
            assertTrue(report.contains("epilogue offer family=" + family + " " + family + "{"),
                    ctx + " the offer does not carry family " + family + ": " + report);
            assertTrue(report.contains(activation.parameterText),
                    ctx + " the offer does not carry " + activation.parameterText + ": " + report);
        }
    }

    static Stream<Arguments> residualCases() {
        Stream.Builder<Arguments> cases = Stream.builder();
        for (boolean nchw : new boolean[]{true, false}) {
            for (ResidualOrder order : ResidualOrder.values()) {
                cases.add(Arguments.of(nchw ? "NCHW" : "NHWC", order));
            }
        }
        return cases.build();
    }

    /**
     * conv2d -&gt; biasadd -&gt; add(residual) [-&gt; sigmoid] and conv2d -&gt; biasadd -&gt; sigmoid -&gt;
     * add(residual): the residual joins the offer as the central RESIDUAL stage in graph order. A
     * residual applied out of order or twice fails the reference comparison, and no member is
     * elided.
     */
    @ParameterizedTest(name = "{0}_{1}")
    @MethodSource("residualCases")
    void residualEpilogueMatchesEagerReference(String layout, ResidualOrder order) {
        final boolean nchw = "NCHW".equals(layout);
        final String ctx = layout + "/" + order;
        DspDiagnostics.clear();
        DspDiagnostics.setCategories(DspDiagnostics.FUSION);
        DspDiagnostics.setLevel(DspDiagnostics.LEVEL_FULL);

        Conv2DConfig config = Conv2DConfig.builder().kH(KERNEL).kW(KERNEL)
                .dataFormat(nchw ? Conv2DConfig.NCHW : Conv2DConfig.NHWC).build();
        long[] inputShape = inputShape(nchw);
        long outH = HEIGHT - KERNEL + 1;
        long outW = WIDTH - KERNEL + 1;
        long[] outputShape = nchw ? new long[]{BATCH, OUT_CHANNELS, outH, outW}
                : new long[]{BATCH, outH, outW, OUT_CHANNELS};
        INDArray weights = Nd4j.rand(DataType.FLOAT, KERNEL, KERNEL, IN_CHANNELS, OUT_CHANNELS).subi(0.5);
        INDArray bias = Nd4j.rand(DataType.FLOAT, OUT_CHANNELS).subi(0.5);

        try (SameDiff sd = SameDiff.create()) {
            SDVariable x = sd.placeHolder("x", DataType.FLOAT, inputShape);
            SDVariable residual = sd.placeHolder("residual", DataType.FLOAT, outputShape);
            SDVariable w = sd.constant("w", weights);
            SDVariable b = sd.constant("b", bias);
            SDVariable biased = sd.nn().biasAdd("biased", sd.cnn().conv2d("conv", x, w, config), b, nchw);
            SDVariable out;
            switch (order) {
                case RESIDUAL_ONLY:
                    out = biased.add("out", residual);
                    break;
                case RESIDUAL_THEN_SIGMOID:
                    out = sd.nn().sigmoid("out", biased.add("withResidual", residual));
                    break;
                default:
                    out = sd.nn().sigmoid("activated", biased).add("out", residual);
                    break;
            }
            sd.setOutputs(out.name());
            sd.setGraphExecutionMode(GraphExecutionMode.AUTO);

            for (int step = 0; step < EXECUTIONS; step++) {
                INDArray input = Nd4j.rand(DataType.FLOAT, inputShape).subi(0.5);
                INDArray residualArr = Nd4j.rand(DataType.FLOAT, outputShape).subi(0.5);
                Map<String, INDArray> feeds = new HashMap<>();
                feeds.put("x", input);
                feeds.put("residual", residualArr);
                INDArray actual = sd.output(feeds, out.name()).get(out.name());
                INDArray linear = Nd4j.nn().biasAdd(Nd4j.cnn().conv2d(input, weights, config), bias, nchw);
                INDArray expected;
                switch (order) {
                    case RESIDUAL_ONLY:
                        expected = linear.add(residualArr);
                        break;
                    case RESIDUAL_THEN_SIGMOID:
                        expected = ExtendedActivation.SIGMOID.reference(linear.add(residualArr));
                        break;
                    default:
                        expected = ExtendedActivation.SIGMOID.reference(linear).addi(residualArr);
                        break;
                }
                assertTrue(expected.equalsWithEps(actual, 1e-3),
                        ctx + " step=" + step + " expected=" + expected + " actual=" + actual);
            }
            DspPlanAssertions.assertPhaseReached(sd, PlanPhase.REPLAYING, ctx);

            String report = DspDiagnostics.getJsonReport();
            boolean offered = report.contains("applied CONVOLUTION_BIAS_ACTIVATION epilogue offer");
            boolean formed = offered
                    || report.contains("applied CONVOLUTION_BIAS_ACTIVATION in-place fusion (no fused epilogue)");
            assertTrue(formed, ctx + " FusionPass never formed the CONVOLUTION_BIAS_ACTIVATION chain: " + report);
            assertNoElision(ctx, report);
            if (!offered) return;
            String family = order == ResidualOrder.RESIDUAL_ONLY ? "BIAS" : "BIAS_SIGMOID";
            String residualText = order == ResidualOrder.SIGMOID_THEN_RESIDUAL
                    ? "residual=AFTER_ACTIVATION" : "residual=BEFORE_ACTIVATION";
            assertTrue(report.contains("epilogue offer family=" + family + " " + family + "{"),
                    ctx + " the offer does not carry family " + family + ": " + report);
            assertTrue(report.contains(residualText), ctx + " the offer does not carry " + residualText + ": "
                    + report);
        }
    }

    private static long[] inputShape(boolean nchw) {
        return nchw ? new long[]{BATCH, IN_CHANNELS, HEIGHT, WIDTH} : new long[]{BATCH, HEIGHT, WIDTH, IN_CHANNELS};
    }

    private static INDArray eagerReference(INDArray input, INDArray weights, INDArray bias, Conv2DConfig config,
                                           boolean nchw, Chain chain, Activation activation) {
        INDArray produced;
        switch (chain) {
            case OWN_BIAS:
                produced = Nd4j.cnn().conv2d(input, weights, bias, config);
                break;
            case BIAS_ADD:
                produced = Nd4j.nn().biasAdd(Nd4j.cnn().conv2d(input, weights, config), bias, nchw);
                break;
            case TRAILING_ADD:
                produced = Nd4j.cnn().conv2d(input, weights, config).add(bias.reshape(1, 1, 1, OUT_CHANNELS));
                break;
            default:
                produced = Nd4j.cnn().conv2d(input, weights, config);
                break;
        }
        switch (activation) {
            case RELU:
                return Nd4j.nn().relu(produced, 0.0);
            case GELU:
                return Nd4j.nn().gelu(produced);
            default:
                return produced;
        }
    }

    // ───────────────────────── depthwise_conv2d / conv3dnew: same CONVOLUTION_BIAS_ACTIVATION
    // candidate (ADR-0159) ─────────────────────────
    //
    // denseConvolutionSlot (FusionPass.cpp) gates pass 5b purely on kernelspec::isDenseConvRow and
    // the row's own convolutionDataInput/convolutionSpatialRank/convolutionChannelsFirst decode --
    // it is not conv2d-specific. These three methods port the conv2d tests above one-for-one onto
    // depthwise_conv2d and conv3dnew: bias+relu (own operand and a separate channel bias_add),
    // bias+clamp (CLIP_BY_VALUE) and a RESIDUAL_ONLY add.

    private static final int DEPTH_MULTIPLIER = 2;
    private static final int DEPTH = 4; // conv3d's extra spatial dim

    enum ConvOp { DEPTHWISE_CONV2D, CONV3D }

    private static long[] opInputShape(ConvOp op, boolean nchw) {
        if (op == ConvOp.CONV3D) {
            return nchw ? new long[]{BATCH, IN_CHANNELS, DEPTH, HEIGHT, WIDTH}
                    : new long[]{BATCH, DEPTH, HEIGHT, WIDTH, IN_CHANNELS};
        }
        return nchw ? new long[]{BATCH, IN_CHANNELS, HEIGHT, WIDTH} : new long[]{BATCH, HEIGHT, WIDTH, IN_CHANNELS};
    }

    private static long[] opOutputShape(ConvOp op, boolean nchw) {
        long outH = HEIGHT - KERNEL + 1;
        long outW = WIDTH - KERNEL + 1;
        int channels = opOutChannels(op);
        if (op == ConvOp.CONV3D) {
            long outD = DEPTH - KERNEL + 1;
            return nchw ? new long[]{BATCH, channels, outD, outH, outW}
                    : new long[]{BATCH, outD, outH, outW, channels};
        }
        return nchw ? new long[]{BATCH, channels, outH, outW} : new long[]{BATCH, outH, outW, channels};
    }

    private static int opOutChannels(ConvOp op) {
        return op == ConvOp.DEPTHWISE_CONV2D ? IN_CHANNELS * DEPTH_MULTIPLIER : OUT_CHANNELS;
    }

    private static INDArray opWeights(ConvOp op) {
        return op == ConvOp.DEPTHWISE_CONV2D
                ? Nd4j.rand(DataType.FLOAT, KERNEL, KERNEL, IN_CHANNELS, DEPTH_MULTIPLIER).subi(0.5)
                : Nd4j.rand(DataType.FLOAT, KERNEL, KERNEL, KERNEL, IN_CHANNELS, OUT_CHANNELS).subi(0.5);
    }

    private static SDVariable opForward(ConvOp op, SameDiff sd, String name, SDVariable x, SDVariable w,
                                        SDVariable b, boolean nchw) {
        if (op == ConvOp.DEPTHWISE_CONV2D) {
            Conv2DConfig config = Conv2DConfig.builder().kH(KERNEL).kW(KERNEL)
                    .dataFormat(nchw ? Conv2DConfig.NCHW : Conv2DConfig.NHWC).build();
            return b == null ? sd.cnn().depthWiseConv2d(name, x, w, config)
                    : sd.cnn().depthWiseConv2d(name, x, w, b, config);
        }
        Conv3DConfig config = Conv3DConfig.builder().kD(KERNEL).kH(KERNEL).kW(KERNEL)
                .dataFormat(nchw ? Conv3DConfig.NCDHW : Conv3DConfig.NDHWC).build();
        return b == null ? sd.cnn().conv3d(name, x, w, config) : sd.cnn().conv3d(name, x, w, b, config);
    }

    private static INDArray opForwardEager(ConvOp op, INDArray input, INDArray weights, INDArray bias,
                                           boolean nchw) {
        if (op == ConvOp.DEPTHWISE_CONV2D) {
            Conv2DConfig config = Conv2DConfig.builder().kH(KERNEL).kW(KERNEL)
                    .dataFormat(nchw ? Conv2DConfig.NCHW : Conv2DConfig.NHWC).build();
            return bias == null ? Nd4j.cnn().depthWiseConv2d(input, weights, config)
                    : Nd4j.cnn().depthWiseConv2d(input, weights, bias, config);
        }
        Conv3DConfig config = Conv3DConfig.builder().kD(KERNEL).kH(KERNEL).kW(KERNEL)
                .dataFormat(nchw ? Conv3DConfig.NCDHW : Conv3DConfig.NDHWC).build();
        return bias == null ? Nd4j.cnn().conv3d(input, weights, config)
                : Nd4j.cnn().conv3d(input, weights, bias, config);
    }

    static Stream<Arguments> opBiasActivationCases() {
        Stream.Builder<Arguments> cases = Stream.builder();
        for (ConvOp op : ConvOp.values()) {
            for (boolean nchw : new boolean[]{true, false}) {
                for (Chain chain : new Chain[]{Chain.OWN_BIAS, Chain.BIAS_ADD}) {
                    for (Activation activation : new Activation[]{Activation.NONE, Activation.RELU}) {
                        if (activation == Activation.NONE && chain == Chain.OWN_BIAS) continue;
                        cases.add(Arguments.of(op, nchw ? "NCHW" : "NHWC", chain, activation));
                    }
                }
            }
        }
        return cases.build();
    }

    /**
     * depthwise_conv2d / conv3dnew port of {@link #convolutionEpilogueMatchesEagerReference}: the
     * row-shape gate in FusionPass.cpp's denseConvolutionSlot (kernelspec::isDenseConvRow) admits
     * any dense-conv row, not just conv2d's, so pass 5b forms the same OWN_BIAS/BIAS_ADD [+RELU]
     * chain for these two ops.
     */
    @ParameterizedTest(name = "{0}_{1}_{2}_{3}")
    @MethodSource("opBiasActivationCases")
    void opBiasActivationEpilogueMatchesEagerReference(ConvOp op, String layout, Chain chain, Activation activation) {
        final boolean nchw = "NCHW".equals(layout);
        final String ctx = op + "/" + layout + "/" + chain + "/" + activation;
        DspDiagnostics.clear();
        DspDiagnostics.setCategories(DspDiagnostics.FUSION);
        DspDiagnostics.setLevel(DspDiagnostics.LEVEL_FULL);

        long[] inputShape = opInputShape(op, nchw);
        INDArray weights = opWeights(op);
        INDArray bias = Nd4j.rand(DataType.FLOAT, opOutChannels(op)).subi(0.5);

        try (SameDiff sd = SameDiff.create()) {
            SDVariable x = sd.placeHolder("x", DataType.FLOAT, inputShape);
            SDVariable w = sd.constant("w", weights);
            SDVariable b = sd.constant("b", bias);
            SDVariable produced;
            switch (chain) {
                case OWN_BIAS:
                    produced = opForward(op, sd, "conv", x, w, b, nchw);
                    break;
                case BIAS_ADD:
                    produced = sd.nn().biasAdd("biased", opForward(op, sd, "conv", x, w, null, nchw), b, nchw);
                    break;
                default:
                    produced = opForward(op, sd, "conv", x, w, null, nchw);
                    break;
            }
            SDVariable out = activation == Activation.RELU ? sd.nn().relu("out", produced, 0.0) : produced;
            sd.setOutputs(out.name());
            sd.setGraphExecutionMode(GraphExecutionMode.AUTO);

            for (int step = 0; step < EXECUTIONS; step++) {
                INDArray input = Nd4j.rand(DataType.FLOAT, inputShape).subi(0.5);
                Map<String, INDArray> feeds = new HashMap<>();
                feeds.put("x", input);
                INDArray actual = sd.output(feeds, out.name()).get(out.name());
                INDArray linear = chain == Chain.OWN_BIAS ? opForwardEager(op, input, weights, bias, nchw)
                        : Nd4j.nn().biasAdd(opForwardEager(op, input, weights, null, nchw), bias, nchw);
                INDArray expected = activation == Activation.RELU ? Nd4j.nn().relu(linear, 0.0) : linear;
                assertTrue(expected.equalsWithEps(actual, 1e-3),
                        ctx + " step=" + step + " expected=" + expected + " actual=" + actual);
            }
            DspPlanAssertions.assertPhaseReached(sd, PlanPhase.REPLAYING, ctx);

            String report = DspDiagnostics.getJsonReport();
            boolean offered = report.contains("applied CONVOLUTION_BIAS_ACTIVATION epilogue offer");
            boolean formed = offered
                    || report.contains("applied CONVOLUTION_BIAS_ACTIVATION in-place fusion (no fused epilogue)");
            assertTrue(formed, ctx + " FusionPass never formed the CONVOLUTION_BIAS_ACTIVATION chain: " + report);
            assertNoElision(ctx, report);
        }
    }

    static Stream<Arguments> opClampCases() {
        Stream.Builder<Arguments> cases = Stream.builder();
        for (ConvOp op : ConvOp.values())
            for (boolean nchw : new boolean[]{true, false}) cases.add(Arguments.of(op, nchw ? "NCHW" : "NHWC"));
        return cases.build();
    }

    /**
     * depthwise_conv2d / conv3dnew -&gt; biasadd -&gt; clipByValue (ExtendedActivation.CLIP_BY_VALUE):
     * the chain forms, no member is elided, and the result equals the eager reference.
     */
    @ParameterizedTest(name = "{0}_{1}")
    @MethodSource("opClampCases")
    void opClampEpilogueMatchesEagerReference(ConvOp op, String layout) {
        final boolean nchw = "NCHW".equals(layout);
        final String ctx = op + "/" + layout + "/CLIP_BY_VALUE";
        DspDiagnostics.clear();
        DspDiagnostics.setCategories(DspDiagnostics.FUSION);
        DspDiagnostics.setLevel(DspDiagnostics.LEVEL_FULL);

        long[] inputShape = opInputShape(op, nchw);
        INDArray weights = opWeights(op);
        INDArray bias = Nd4j.rand(DataType.FLOAT, opOutChannels(op)).subi(0.5);
        ExtendedActivation activation = ExtendedActivation.CLIP_BY_VALUE;

        try (SameDiff sd = SameDiff.create()) {
            SDVariable x = sd.placeHolder("x", DataType.FLOAT, inputShape);
            SDVariable w = sd.constant("w", weights);
            SDVariable b = sd.constant("b", bias);
            SDVariable biased = sd.nn().biasAdd("biased", opForward(op, sd, "conv", x, w, null, nchw), b, nchw);
            SDVariable out = activation.apply(sd, "out", biased);
            sd.setOutputs(out.name());
            sd.setGraphExecutionMode(GraphExecutionMode.AUTO);

            for (int step = 0; step < EXECUTIONS; step++) {
                INDArray input = Nd4j.rand(DataType.FLOAT, inputShape).subi(0.5).muli(activation.inputScale);
                Map<String, INDArray> feeds = new HashMap<>();
                feeds.put("x", input);
                INDArray actual = sd.output(feeds, out.name()).get(out.name());
                INDArray expected = activation.reference(
                        Nd4j.nn().biasAdd(opForwardEager(op, input, weights, null, nchw), bias, nchw));
                assertTrue(expected.equalsWithEps(actual, 1e-3),
                        ctx + " step=" + step + " expected=" + expected + " actual=" + actual);
            }
            DspPlanAssertions.assertPhaseReached(sd, PlanPhase.REPLAYING, ctx);

            String report = DspDiagnostics.getJsonReport();
            boolean offered = report.contains("applied CONVOLUTION_BIAS_ACTIVATION epilogue offer");
            boolean formed = offered
                    || report.contains("applied CONVOLUTION_BIAS_ACTIVATION in-place fusion (no fused epilogue)");
            assertTrue(formed, ctx + " FusionPass never formed the CONVOLUTION_BIAS_ACTIVATION chain: " + report);
            assertNoElision(ctx, report);
        }
    }

    static Stream<Arguments> opResidualCases() {
        Stream.Builder<Arguments> cases = Stream.builder();
        for (ConvOp op : ConvOp.values())
            for (boolean nchw : new boolean[]{true, false}) cases.add(Arguments.of(op, nchw ? "NCHW" : "NHWC"));
        return cases.build();
    }

    /**
     * depthwise_conv2d / conv3dnew -&gt; biasadd -&gt; add(residual), RESIDUAL_ONLY: this file's
     * conv2d residualEpilogueMatchesEagerReference ported onto the two other dense-conv rows.
     */
    @ParameterizedTest(name = "{0}_{1}")
    @MethodSource("opResidualCases")
    void opResidualEpilogueMatchesEagerReference(ConvOp op, String layout) {
        final boolean nchw = "NCHW".equals(layout);
        final String ctx = op + "/" + layout + "/RESIDUAL_ONLY";
        DspDiagnostics.clear();
        DspDiagnostics.setCategories(DspDiagnostics.FUSION);
        DspDiagnostics.setLevel(DspDiagnostics.LEVEL_FULL);

        long[] inputShape = opInputShape(op, nchw);
        INDArray weights = opWeights(op);
        INDArray bias = Nd4j.rand(DataType.FLOAT, opOutChannels(op)).subi(0.5);
        long[] outputShape = opOutputShape(op, nchw);

        try (SameDiff sd = SameDiff.create()) {
            SDVariable x = sd.placeHolder("x", DataType.FLOAT, inputShape);
            SDVariable residual = sd.placeHolder("residual", DataType.FLOAT, outputShape);
            SDVariable w = sd.constant("w", weights);
            SDVariable b = sd.constant("b", bias);
            SDVariable biased = sd.nn().biasAdd("biased", opForward(op, sd, "conv", x, w, null, nchw), b, nchw);
            SDVariable out = biased.add("out", residual);
            sd.setOutputs(out.name());
            sd.setGraphExecutionMode(GraphExecutionMode.AUTO);

            for (int step = 0; step < EXECUTIONS; step++) {
                INDArray input = Nd4j.rand(DataType.FLOAT, inputShape).subi(0.5);
                INDArray residualArr = Nd4j.rand(DataType.FLOAT, outputShape).subi(0.5);
                Map<String, INDArray> feeds = new HashMap<>();
                feeds.put("x", input);
                feeds.put("residual", residualArr);
                INDArray actual = sd.output(feeds, out.name()).get(out.name());
                INDArray linear = Nd4j.nn().biasAdd(opForwardEager(op, input, weights, null, nchw), bias, nchw);
                INDArray expected = linear.add(residualArr);
                assertTrue(expected.equalsWithEps(actual, 1e-3),
                        ctx + " step=" + step + " expected=" + expected + " actual=" + actual);
            }
            DspPlanAssertions.assertPhaseReached(sd, PlanPhase.REPLAYING, ctx);

            String report = DspDiagnostics.getJsonReport();
            boolean offered = report.contains("applied CONVOLUTION_BIAS_ACTIVATION epilogue offer");
            boolean formed = offered
                    || report.contains("applied CONVOLUTION_BIAS_ACTIVATION in-place fusion (no fused epilogue)");
            assertTrue(formed, ctx + " FusionPass never formed the CONVOLUTION_BIAS_ACTIVATION chain: " + report);
            assertNoElision(ctx, report);
        }
    }
}
