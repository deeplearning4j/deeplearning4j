/*
 * SPDX-License-Identifier: Apache-2.0
 */
package org.eclipse.deeplearning4j.nd4j.autodiff.samediff;

import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.diagnostics.DspDiagnostics;
import org.nd4j.autodiff.samediff.execution.DspPlanAssertions;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.common.config.ND4JSystemProperties;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.OpContext;
import org.nd4j.linalg.api.ops.impl.layers.recurrent.SRU;
import org.nd4j.linalg.api.ops.impl.layers.recurrent.weights.SRUWeights;
import org.nd4j.linalg.factory.Nd4j;

import java.util.HashMap;
import java.util.Map;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Central-contract regression for SRU's optional fifth input and runtime cell-state ring. Every
 * supported active lane is pinned and must prove that the op was emitted there; numeric agreement
 * alone is not accepted as evidence because native fallback would also match the oracle.
 */
class SruCentralContractParityTest {

    private static final long SEED = 20261102L;
    private static final long[][] BATCH_TIME_SHAPES = {{2, 3}, {1, 5}};
    private static final LaneUnderTest[] LANES = {
            LaneUnderTest.CPU_MLIR, LaneUnderTest.TRITON, LaneUnderTest.NVRTC,
            LaneUnderTest.PTX, LaneUnderTest.VULKAN
    };

    static Stream<Arguments> sruCentralCases() {
        // 8 exercises the bounded unrolled schedule (3*8*8=192 <= 4096) without triggering an
        // 8-minute giant-unroll Triton cubin compile (3*36*36=3888 -> 8.2MB cubin); 37 is the first
        // feature count above the 4096 term budget (3*37*37=4107 > 4096 uncapped/runtime-loop).
        // 64/65 are the pair the production root cause's log evidence (proc-12110) found hanging on
        // Vulkan's canonicalize pass under the OLD per-dimension cap -- both now route to the
        // O(1)-IR runtime-loop schedule, kept here so this regression stays covered going forward.
        return Stream.of(LANES)
                .flatMap(lane -> Stream.of(DataType.HALF, DataType.BFLOAT16, DataType.FLOAT, DataType.DOUBLE)
                        .flatMap(dtype -> Stream.of(8L, 37L, 64L, 65L)
                                .flatMap(feature -> Stream.of(false, true)
                                        .map(mask -> Arguments.of(lane, dtype, feature, mask)))));
    }

    @ParameterizedTest(name = "{0}-{1}-features={2}-mask={3}")
    @MethodSource("sruCentralCases")
    void testMaskContractAndRuntimeCellStateAcrossReusedShapes(LaneUnderTest lane, DataType dtype, long features,
                                                               boolean useMask) {
        lane.requireRunnable();
        runShapeMatrix(lane, dtype, features, useMask);
    }

    static Stream<Arguments> sruStorageWitnessCases() {
        return Stream.of(DataType.HALF, DataType.BFLOAT16).map(dtype -> Arguments.of(LaneUnderTest.CPU_MLIR, dtype));
    }

    @ParameterizedTest(name = "{0}-{1}-native-bit-exact-single-term-materialization")
    @MethodSource("sruStorageWitnessCases")
    void testSingleTermNarrowStorageBoundariesMatchNativeBits(LaneUnderTest lane, DataType dtype) {
        lane.requireRunnable();
        runExactMaterializationWitness(lane, dtype);
    }

    static Stream<Arguments> sruStorageTypeCases() {
        return Stream.of(
                Arguments.of(LaneUnderTest.CPU_MLIR, DataType.HALF),
                Arguments.of(LaneUnderTest.CPU_MLIR, DataType.BFLOAT16),
                Arguments.of(LaneUnderTest.TRITON, DataType.HALF),
                Arguments.of(LaneUnderTest.TRITON, DataType.BFLOAT16),
                Arguments.of(LaneUnderTest.CPU_MLIR, DataType.DOUBLE));
    }

    @ParameterizedTest(name = "{0}-{1}-mask-rounding-runtime-ring")
    @MethodSource("sruStorageTypeCases")
    void testMaskMaterializationAndRuntimeRingAcrossStorageTypes(LaneUnderTest lane, DataType dtype) {
        lane.requireRunnable();
        runShapeMatrix(lane, dtype, 65, true);
    }

    /** Common provider for every cross-graph materialization entry point: all four SRU storage
     *  dtypes the KernelSpec catalog admits as CENTRAL_TYPED_ADMISSION for the graph lanes. */
    static Stream<Arguments> crossGraphMaterializationDtypeCases() {
        return Stream.of(DataType.FLOAT, DataType.HALF, DataType.BFLOAT16, DataType.DOUBLE)
                .map(dtype -> Arguments.of(dtype));
    }

    @ParameterizedTest(name = "NVRTC-{0}-cross-graph-materialization")
    @MethodSource("crossGraphMaterializationDtypeCases")
    void testNvrtcCrossGraphMaterialization(DataType dtype) {
        runCrossGraphMaterializationMatrix(LaneUnderTest.NVRTC, dtype);
    }

    @ParameterizedTest(name = "PTX-{0}-cross-graph-materialization")
    @MethodSource("crossGraphMaterializationDtypeCases")
    void testPtxCrossGraphMaterialization(DataType dtype) {
        runCrossGraphMaterializationMatrix(LaneUnderTest.PTX, dtype);
    }

    @ParameterizedTest(name = "Triton-{0}-cross-graph-materialization")
    @MethodSource("crossGraphMaterializationDtypeCases")
    void testTritonCrossGraphMaterialization(DataType dtype) {
        runCrossGraphMaterializationMatrix(LaneUnderTest.TRITON, dtype);
    }

    @ParameterizedTest(name = "Vulkan-{0}-cross-graph-materialization")
    @MethodSource("crossGraphMaterializationDtypeCases")
    void testVulkanCrossGraphMaterialization(DataType dtype) {
        runCrossGraphMaterializationMatrix(LaneUnderTest.VULKAN, dtype);
    }

    /** Compiled-origin contract for one cross-graph lane at one storage dtype: the runtime cell
     *  ring must materialize its T-rounded boundaries inside that lane's emitted body across the
     *  reused BATCH_TIME_SHAPES with a nonzero fractional mask (features=65, mask on), and narrow
     *  storages must additionally reproduce the helpers-disabled native bits on the exact
     *  materialization witness. Reuses the same hardware-only lane availability assumption as
     *  every other entry point; no dtype is declined or filtered here. */
    private static void runCrossGraphMaterializationMatrix(LaneUnderTest lane, DataType dtype) {
        lane.requireRunnable();
        runShapeMatrix(lane, dtype, 65, true);
        if (dtype == DataType.HALF || dtype == DataType.BFLOAT16) {
            runExactMaterializationWitness(lane, dtype);
        }
    }

    /**
     * A one-input-feature projection has no reduction-order freedom: every native T materialization
     * is therefore observable as exact output bits, while the nonzero fractional mask, weights,
     * bias, c0 and multiple timesteps exercise each storage-width boundary.
     */
    private static void runExactMaterializationWitness(LaneUnderTest lane, DataType dtype) {
        Nd4j.getRandom().setSeed(SEED + dtype.ordinal());
        boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        Runnable restoreLane = lane.applyEnvironment();
        try (INDArray xArray = input(dtype, new long[]{1, 1, 2}, new double[]{0.7, -0.85});
             INDArray c0Array = input(dtype, new long[]{1, 1}, new double[]{0.27});
             INDArray maskArray = input(dtype, new long[]{1, 1}, new double[]{0.83});
             INDArray weightsArray = input(dtype, new long[]{3, 1}, new double[]{0.71, 0.63, -0.42});
             INDArray biasArray = input(dtype, new long[]{2}, new double[]{0.15, -0.11});
             SameDiff sd = SameDiff.create();
             DspDiagnostics.Scope diagnostics = DspDiagnostics.scope(
                     DspDiagnostics.COMPILE | DspDiagnostics.BACKEND | DspDiagnostics.JIT |
                             DspDiagnostics.FALLBACK | DspDiagnostics.GRAPH_REPLAY)) {
            InferenceSession.setDynamicShapePlanEnabled(true);
            DspDiagnostics.setLevel(Math.max(
                    Nd4j.getNativeOps().dspDiagGetLevel(), DspDiagnostics.LEVEL_DETAILED));
            DspDiagnostics.clear();
            SDVariable x = sd.placeHolder("x", dtype, -1, 1, -1);
            SDVariable c0 = sd.placeHolder("c0", dtype, -1, 1);
            SDVariable mask = sd.placeHolder("mask", dtype, -1, 1);
            SDVariable weightsVariable = sd.var("weights", weightsArray);
            SDVariable biasVariable = sd.var("bias", biasArray);
            SRUWeights weights = SRUWeights.builder().weights(weightsVariable).bias(biasVariable).build();
            SRU op = new SRU(sd, x, c0, mask, weights);
            SDVariable[] outputs = op.outputVariables();
            sd.setGraphExecutionMode(lane.mode);
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);
            Map<String, INDArray> feeds = new HashMap<>();
            feeds.put("x", xArray);
            feeds.put("c0", c0Array);
            feeds.put("mask", maskArray);
            INDArray[] expected = nativeSru(xArray, weightsArray, biasArray, c0Array, maskArray);
            try {
                String context = lane + ":sru-native-bit-witness:" + dtype;
                Map<String, INDArray> actual = lane.executeInLane(sd,
                        () -> sd.output(feeds, outputs[0].name(), outputs[1].name()), context);
                try {
                    KernelCatalogComparison.assertBitExact(context + ": h output differs from the helpers-disabled native bits", expected[0], actual.get(outputs[0].name()));
                    KernelCatalogComparison.assertBitExact(context + ": c output differs from the helpers-disabled native bits", expected[1], actual.get(outputs[1].name()));
                    lane.assertEmittedInLane(sd.dsp(), "sru", DspDiagnostics.getJsonReport(), context);
                } finally {
                    closeOutputs(actual);
                }
            } finally {
                expected[0].close();
                expected[1].close();
            }
        } finally {
            restoreLane.run();
            InferenceSession.setDynamicShapePlanEnabled(previousDsp);
        }
    }

    private static INDArray input(DataType dtype, long[] shape, double[] values) {
        INDArray result = Nd4j.create(dtype, shape);
        for (int i = 0; i < values.length; i++) result.putScalar(i, values[i]);
        return result;
    }

    private static void runShapeMatrix(LaneUnderTest lane, DataType dtype, long features, boolean useMask) {
        Nd4j.getRandom().setSeed(SEED + features + dtype.ordinal() * 101L + (useMask ? 1 : 0));
        boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        Runnable restoreLane = lane.applyEnvironment();
        try (INDArray weightsArray = random(dtype, 3 * features, features, 0.08);
             INDArray biasArray = random(dtype, new long[]{2 * features}, 0.12);
             SameDiff sd = SameDiff.create();
             DspDiagnostics.Scope diagnostics = DspDiagnostics.scope(
                     DspDiagnostics.COMPILE | DspDiagnostics.BACKEND | DspDiagnostics.JIT |
                             DspDiagnostics.FALLBACK | DspDiagnostics.GRAPH_REPLAY)) {
            InferenceSession.setDynamicShapePlanEnabled(true);
            DspDiagnostics.setLevel(Math.max(
                    Nd4j.getNativeOps().dspDiagGetLevel(), DspDiagnostics.LEVEL_DETAILED));

            SDVariable x = sd.placeHolder("x", dtype, -1, features, -1);
            SDVariable c0 = sd.placeHolder("c0", dtype, -1, features);
            SDVariable mask = useMask ? sd.placeHolder("mask", dtype, -1, features) : null;
            SDVariable weightsVariable = sd.var("weights", weightsArray);
            SDVariable biasVariable = sd.var("bias", biasArray);
            SRUWeights weights = SRUWeights.builder().weights(weightsVariable).bias(biasVariable).build();
            SRU op = new SRU(sd, x, c0, mask, weights);
            SDVariable[] outputs = op.outputVariables();
            if (lane != LaneUnderTest.VULKAN) sd.setGraphExecutionMode(lane.mode);
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);

            for (int shapeIndex = 0; shapeIndex < BATCH_TIME_SHAPES.length; shapeIndex++) {
                long batch = BATCH_TIME_SHAPES[shapeIndex][0];
                long time = BATCH_TIME_SHAPES[shapeIndex][1];
                DspDiagnostics.clear();
                try (INDArray xArray = random(dtype, batch, features, time, 0.35);
                     INDArray c0Array = random(dtype, batch, features, 0.4);
                     INDArray maskArray = useMask ? nontrivialMask(dtype, batch, features) : null;
                     INDArray xBefore = xArray.dup();
                     INDArray c0Before = c0Array.dup();
                     INDArray maskBefore = maskArray == null ? null : maskArray.dup()) {
                    INDArray[] expected = nativeSru(xArray, weightsArray, biasArray, c0Array, maskArray);
                    try {
                        Map<String, INDArray> feeds = new HashMap<>();
                        feeds.put("x", xArray);
                        feeds.put("c0", c0Array);
                        if (useMask) feeds.put("mask", maskArray);
                        String context = lane + ":sru:" + dtype + ":features=" + features + ":mask=" + useMask
                                + ":batch=" + batch + ":time=" + time;
                        if (lane == LaneUnderTest.VULKAN) {
                            assertEquals("VULKAN", System.getProperty(ND4JSystemProperties.DSP_GRAPH_EXECUTION_MODE),
                                    context + ": Vulkan capture/replay requires process-wide VULKAN mode");
                            assertEquals(1, sd.getOps().size(),
                                    context + ": Vulkan diagnostic proof is operation-specific only for a one-op graph");
                            assertTrue(sd.getOps().values().iterator().next().getOp() instanceof SRU,
                                    context + ": the sole graph op must be SRU");
                            Map<String, INDArray> captured = sd.output(feeds, outputs[0].name(), outputs[1].name());
                            try {
                                KernelCatalogComparison.assertBitExact(context + " capture output=h", expected[0],
                                        captured.get(outputs[0].name()));
                                KernelCatalogComparison.assertBitExact(context + " capture output=c", expected[1],
                                        captured.get(outputs[1].name()));
                            } finally {
                                closeOutputs(captured);
                            }
                            // Three post-freeze replays satisfy NativeDynamicShapePlan's pointer-stability gate
                            // (postFreezeExecCount >= 2 followed by pointersStableCount >= 2, DspGraphTypes.h:643) so
                            // the plan advances SHAPES_FROZEN -> REPLAYING, while proving bit-exact replay on fresh
                            // runtime values on every step.
                            for (int replayStep = 1; replayStep <= 3; replayStep++) {
                                try (INDArray replayX = xArray.dup();
                                     INDArray replayC0 = c0Array.dup();
                                     INDArray replayMask = maskArray == null ? null : maskArray.dup()) {
                                    replayX.addi(0.125 * replayStep);
                                    replayC0.addi(0.0625 * replayStep);
                                    if (replayMask != null) replayMask.addi(0.125 * replayStep);
                                    Map<String, INDArray> replayFeeds = new HashMap<>();
                                    replayFeeds.put("x", replayX);
                                    replayFeeds.put("c0", replayC0);
                                    if (useMask) replayFeeds.put("mask", replayMask);
                                    INDArray[] replayExpected = nativeSru(replayX, weightsArray, biasArray, replayC0,
                                            replayMask);
                                    try {
                                        Map<String, INDArray> replayed = sd.output(replayFeeds, outputs[0].name(),
                                                outputs[1].name());
                                        try {
                                            KernelCatalogComparison.assertBitExact(
                                                    context + " replay#" + replayStep + " output=h",
                                                    replayExpected[0], replayed.get(outputs[0].name()));
                                            KernelCatalogComparison.assertBitExact(
                                                    context + " replay#" + replayStep + " output=c",
                                                    replayExpected[1], replayed.get(outputs[1].name()));
                                        } finally {
                                            closeOutputs(replayed);
                                        }
                                    } finally {
                                        replayExpected[0].close();
                                        replayExpected[1].close();
                                    }
                                }
                            }
                            DspPlanAssertions.assertSegmentCount(sd, 1, context);
                            DspPlanAssertions.assertOpPresentInPlan(sd, "sru", context);
                            DspPlanAssertions.assertFullyReplaying(sd, context);
                            DspPlanAssertions.assertNoCaptureFailures(sd, context);
                            DspPlanAssertions.assertNoPhaseContractViolations(sd, context);
                            DspPlanAssertions.assertAllSegmentsCompiledWith(sd, "Vulkan", context);
                            DspPlanAssertions.assertNoSlotBySlotFallback(sd, context);
                            DspPlanAssertions.assertNoFallbacks(sd, context);
                            DspPlanAssertions.assertTotalGraphReplaysAtLeast(sd, 1, context);
                        } else {
                            Map<String, INDArray> actual = lane.executeInLane(sd,
                                    () -> sd.output(feeds, outputs[0].name(), outputs[1].name()), context);
                            try {
                                KernelCatalogComparison.assertBitExact(context + " output=h", expected[0],
                                        actual.get(outputs[0].name()));
                                KernelCatalogComparison.assertBitExact(context + " output=c", expected[1],
                                        actual.get(outputs[1].name()));
                            } finally {
                                closeOutputs(actual);
                            }
                        }
                        lane.assertEmittedInLane(sd.dsp(), "sru", DspDiagnostics.getJsonReport(), context);
                        assertUnchanged(xBefore, xArray, context + " mutated x");
                        assertUnchanged(c0Before, c0Array, context + " mutated c0");
                        if (useMask) assertUnchanged(maskBefore, maskArray, context + " mutated mask");
                    } finally {
                        expected[0].close();
                        expected[1].close();
                    }
                }
            }
        } finally {
            restoreLane.run();
            InferenceSession.setDynamicShapePlanEnabled(previousDsp);
        }
    }

    private static INDArray random(DataType dtype, long first, long second, double scale) {
        return random(dtype, new long[]{first, second}, scale);
    }

    private static INDArray random(DataType dtype, long first, long second, long third, double scale) {
        return random(dtype, new long[]{first, second, third}, scale);
    }

    private static INDArray random(DataType dtype, long[] shape, double scale) {
        INDArray result = Nd4j.rand(dtype, shape);
        result.muli(scale).subi(scale / 2.0);
        return result;
    }

    private static INDArray nontrivialMask(DataType dtype, long batch, long features) {
        INDArray mask = Nd4j.create(dtype, batch, features);
        double[] values = {0.0, 0.25, 1.0, 1.5, -0.5, 0.75};
        for (long i = 0; i < batch * features; i++) mask.putScalar(i, values[(int) (i % values.length)]);
        return mask;
    }

    /** Helpers-disabled native forward result; every oracle input is a private copy. */
    private static INDArray[] nativeSru(INDArray x, INDArray weights, INDArray bias, INDArray c0, INDArray mask) {
        INDArray oracleX = x.dup();
        INDArray oracleWeights = weights.dup();
        INDArray oracleBias = bias.dup();
        INDArray oracleC0 = c0.dup();
        INDArray oracleMask = mask == null ? null : mask.dup();
        INDArray h = Nd4j.create(x.dataType(), x.size(0), x.size(1), x.size(2));
        INDArray c = Nd4j.create(x.dataType(), x.size(0), x.size(1), x.size(2));
        SRUWeights sruWeights = SRUWeights.builder().iWeights(oracleWeights).iBias(oracleBias).build();
        SRU op = new SRU(oracleX, oracleC0, oracleMask, sruWeights);
        boolean previousBlas = Nd4j.getEnvironment().isEnableBlas();
        Nd4j.getEnvironment().setEnableBlas(false);
        try (OpContext ctx = Nd4j.getExecutioner().buildContext()) {
            ctx.allowHelpers(false);
            ctx.setInputArrays(op.inputArguments());
            ctx.setOutputArrays(h, c);
            Nd4j.exec(op, ctx);
        } catch (Exception e) {
            h.close();
            c.close();
            throw new RuntimeException("native sru execution/context close failed", e);
        } finally {
            Nd4j.getEnvironment().setEnableBlas(previousBlas);
            oracleX.close();
            oracleWeights.close();
            oracleBias.close();
            oracleC0.close();
            if (oracleMask != null) oracleMask.close();
        }
        return new INDArray[]{h, c};
    }

    private static void closeOutputs(Map<String, INDArray> outputs) {
        for (INDArray output : outputs.values()) output.close();
    }

    private static void assertUnchanged(INDArray before, INDArray after, String context) {
        KernelCatalogComparison.assertBitExact(context, before, after);
    }
}
