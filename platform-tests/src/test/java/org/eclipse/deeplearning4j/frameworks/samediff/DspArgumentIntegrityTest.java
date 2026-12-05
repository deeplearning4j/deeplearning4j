/*
 * SPDX-License-Identifier: Apache-2.0
 * Copyright (c) Contributors to the Eclipse Deeplearning4j project
 */
package org.eclipse.deeplearning4j.frameworks.samediff;

import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.loss.LossReduce;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.diagnostics.DspDiagnostics;
import org.nd4j.autodiff.samediff.execution.DspHandle;
import org.nd4j.autodiff.samediff.execution.DspPlanAssertions;
import org.nd4j.autodiff.samediff.execution.DynamicShapePlan;
import org.nd4j.autodiff.samediff.execution.DynamicShapePlanCompiler;
import org.nd4j.autodiff.samediff.execution.DynamicShapeSlot;
import org.nd4j.autodiff.samediff.execution.ForwardExecutionDAGBuilder;
import org.nd4j.autodiff.samediff.execution.PlanPhase;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.autodiff.samediff.internal.SameDiffOp;
import org.nd4j.autodiff.samediff.serde.FlatBuffersMapper;
import org.nd4j.autodiff.validation.GradCheckUtil;
import org.nd4j.imports.converters.DifferentialFunctionClassHolder;
import org.nd4j.linalg.BaseNd4jTestWithBackends;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.BaseIndexAccumulation;
import org.nd4j.linalg.api.ops.BaseReduceOp;
import org.nd4j.linalg.api.ops.impl.indexaccum.FirstIndex;
import org.nd4j.linalg.api.ops.CustomOp;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.api.ops.impl.loss.bp.BaseLossBp;
import org.nd4j.linalg.api.ops.impl.loss.bp.CosineDistanceLossBp;
import org.nd4j.linalg.api.ops.impl.loss.bp.LogLossBp;
import org.nd4j.linalg.api.ops.impl.reduce.bool.All;
import org.nd4j.linalg.api.ops.impl.reduce.longer.CountNonZero;
import org.nd4j.linalg.api.ops.impl.summarystats.Variance;
import org.nd4j.linalg.api.ops.impl.reduce3.Dot;
import org.nd4j.linalg.indexing.conditions.Conditions;
import org.nd4j.linalg.api.ops.impl.transforms.custom.GgmlQMatMul;
import org.nd4j.linalg.api.ops.random.impl.UniformDistribution;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;

import java.lang.reflect.Field;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

/** Admission contracts must be checked before kernels, not during replay. */
public class DspArgumentIntegrityTest extends BaseNd4jTestWithBackends {
    /**
     * An activation type ggml_qmatmul does not declare: input 0 admits every floating type
     * (ggml_qmatmul.cpp DECLARE_TYPES, ALL_FLOATS), so DOUBLE is a valid activation and an
     * integer type is the one native type admission must reject.
     */
    private static final DataType UNDECLARED_ACTIVATION = DataType.INT32;

    private static Stream<Nd4jBackend> backends() {
        return BACKENDS.stream();
    }

    @BeforeEach
    void enableDsp() {
        InferenceSession.setDynamicShapePlanEnabled(true);
    }

    @ParameterizedTest
    @MethodSource("backends")
    void undeclaredQmatmulDtypeFailsEagerlyAndDuringWarmup(Nd4jBackend backend) {
        try (INDArray activation = Nd4j.ones(UNDECLARED_ACTIVATION, 2, 32);
             INDArray weights = packedWeights();
             INDArray output = Nd4j.zeros(DataType.FLOAT, 2, 2)) {
            DynamicCustomOp eager = DynamicCustomOp.builder("ggml_qmatmul")
                    .addInputs(activation, weights).addOutputs(output)
                    .addIntegerArguments(GgmlQMatMul.GGML_QUANT_Q8_0, 2, 32, GgmlQMatMul.OUTPUT_FLOAT32)
                    .build();
            assertDeclaredDtype(assertThrows(RuntimeException.class, () -> Nd4j.exec(eager)));
        }
        try (SameDiff sd = quantizedGraph(UNDECLARED_ACTIVATION);
             INDArray activation = Nd4j.ones(UNDECLARED_ACTIVATION, 2, 32)) {
            assertDeclaredDtype(assertThrows(RuntimeException.class,
                    () -> sd.outputSingle(Collections.singletonMap("activation", activation), "out")));
        }
    }

    @ParameterizedTest
    @MethodSource("backends")
    void declaredQuantizedActivationDtypesRemainValid(Nd4jBackend backend) {
        for (DataType type : new DataType[]{DataType.FLOAT, DataType.HALF}) {
            try (SameDiff sd = quantizedGraph(type);
                 INDArray activation = Nd4j.ones(type, 2, 32)) {
                INDArray result = sd.outputSingle(Collections.singletonMap("activation", activation), "out");
                assertEquals(DataType.FLOAT, result.dataType());
                assertEquals(32.0, result.getDouble(0, 0), 1e-5);
                sd.setDspShapesFrozen(true);
                result = sd.dsp().replay(Collections.singletonMap("activation", activation)).get("out");
                assertEquals(DataType.FLOAT, result.dataType());
                assertEquals(32.0, result.getDouble(1, 1), 1e-5);
            }
        }
    }

    @ParameterizedTest
    @MethodSource("backends")
    void sameShapeDtypeRebindIsAdmittedAgainBeforeAndAfterFreeze(Nd4jBackend backend) {
        for (boolean freeze : new boolean[]{false, true}) {
            try (SameDiff sd = quantizedGraph(DataType.FLOAT);
                 INDArray valid = Nd4j.ones(DataType.FLOAT, 2, 32);
                 INDArray invalid = Nd4j.ones(UNDECLARED_ACTIVATION, 2, 32)) {
                INDArray result = sd.outputSingle(Collections.singletonMap("activation", valid), "out");
                assertEquals(32.0, result.getDouble(0, 0), 1e-5);
                if (freeze) {
                    sd.setDspShapesFrozen(true);
                    for (int i = 0; i < 5; ++i) {
                        sd.dsp().replay(Collections.singletonMap("activation", valid));
                    }
                    assertTrue(sd.isDspShapesFrozen());
                }
                // Use the public replay binding path: do not let placeholder
                // metadata reject the undeclared type before it reaches native admission.
                assertDeclaredDtype(assertThrows(RuntimeException.class,
                        () -> sd.dsp().replay(Collections.singletonMap("activation", invalid))));
            }
        }
    }

    @ParameterizedTest
    @MethodSource("backends")
    void replayDoesNotRepeatAdmissionOrAddWork(Nd4jBackend backend) {
        try (DspDiagnostics.Scope diagnostics = DspDiagnostics.scope(DspDiagnostics.VERIFY);
             SameDiff sd = SameDiff.create();
             INDArray input = Nd4j.ones(DataType.FLOAT, 2, 3)) {
            SDVariable x = sd.placeHolder("x", DataType.FLOAT, -1, 3);
            SDVariable w = sd.constant("w", Nd4j.ones(DataType.FLOAT, 3, 2));
            x.mmul(w).add(1.0).mul(2.0).add("out", 3.0);
            DspDiagnostics.clear();
            sd.outputSingle(Collections.singletonMap("x", input), "out");
            int admissions = DspDiagnostics.getJsonReport().split("INPUT_ADMISSION_VALIDATED", -1).length - 1;
            int slots = sd.getOrCreateSession().getDynamicShapePlanExecutor().getCurrentPlan().getSlots().length;
            assertEquals(slots, admissions, "every slot, including fused middle members, is admitted exactly once");
            sd.setDspShapesFrozen(true);
            for (int i = 0; i < 12; ++i) sd.dsp().replay(Collections.singletonMap("x", input));
            DspPlanAssertions.assertPhaseExact(sd, PlanPhase.REPLAYING);
            DspHandle handle = sd.dsp();
            int replayed = handle.lastExecSegmentsReplayed();
            int slotBySlot = handle.lastExecSegmentsSlotBySlot();
            int syncs = handle.lastExecStreamSyncCount();
            int graphReplays = DspPlanAssertions.getTotalGraphReplays(sd);
            DspDiagnostics.clear();
            for (int i = 0; i < 3; ++i) {
                INDArray result = handle.replay(Collections.singletonMap("x", input)).get("out");
                assertEquals(11.0, result.getDouble(0, 0), 1e-6);
                DspPlanAssertions.assertPhaseExact(sd, PlanPhase.REPLAYING);
                assertEquals(replayed, handle.lastExecSegmentsReplayed());
                assertEquals(slotBySlot, handle.lastExecSegmentsSlotBySlot());
                assertEquals(syncs, handle.lastExecStreamSyncCount());
                assertEquals(0, handle.lastExecSegmentsWarmup());
                assertEquals(0, handle.lastExecSegmentsCaptured());
                assertEquals(0, handle.lastExecSegmentsFailed());
            }
            assertTrue(DspPlanAssertions.getTotalGraphReplays(sd) >= graphReplays + 3,
                    "sealed artifacts must actually replay on every measured call");
            DspPlanAssertions.assertNoCaptureFailures(sd, "input admission replay stability");
            assertFalse(DspDiagnostics.getJsonReport().contains("INPUT_ADMISSION_"),
                    "a stable replay must not run input admission, even with VERIFY enabled");
        }
    }

    @ParameterizedTest
    @MethodSource("backends")
    void lossClonePreservesJavaFieldsAndNativeArgumentsSeparately(Nd4jBackend backend) {
        for (LossReduce reduce : LossReduce.values()) {
            for (boolean cosine : new boolean[]{false, true}) {
                try (SameDiff source = SameDiff.create(); SameDiff target = SameDiff.create()) {
                    SDVariable p = source.placeHolder("predictions", DataType.DOUBLE, -1, 3);
                    SDVariable w = source.placeHolder("weights", DataType.DOUBLE, -1, 1);
                    SDVariable l = source.placeHolder("labels", DataType.DOUBLE, -1, 3);
                    BaseLossBp original = cosine
                            ? new CosineDistanceLossBp(source, reduce, p, w, l, 1)
                            : new LogLossBp(source, reduce, p, w, l, 0.123);
                    original.outputVariables();
                    BaseLossBp direct = (BaseLossBp) FlatBuffersMapper.cloneViaSerialize(source, original);
                    assertLossState(original, direct, cosine);
                    source.invokeGraphOn(target);
                    BaseLossBp cloned = (BaseLossBp) target.getOps().get(original.getOwnName()).getOp();
                    assertLossState(original, cloned, cosine);
                    List<SDVariable> seeds = new ArrayList<>();
                    for (SDVariable output : cloned.outputVariables()) seeds.add(target.onesLike(output));
                    List<SDVariable> secondOrder = cloned.doDiff(seeds);
                    if (cosine) {
                        // This is the pred*labels reduction constructed by doDiff,
                        // not a pre-existing sum cloned from the original graph.
                        List<BaseReduceOp> rowSums = new ArrayList<>();
                        for (SameDiffOp op : target.getOps().values()) {
                            if (!(op.getOp() instanceof BaseReduceOp) || op.getInputsToOp().isEmpty()) continue;
                            String input = op.getInputsToOp().get(0);
                            String producer = target.getVariables().get(input).getOutputOfOp();
                            SameDiffOp multiply = producer == null ? null : target.getOps().get(producer);
                            if (multiply != null && multiply.getInputsToOp().equals(
                                    Arrays.asList("predictions", "labels"))) {
                                BaseReduceOp sum = (BaseReduceOp) op.getOp();
                                assertArrayEquals(new long[]{1}, sum.dimensionsArr());
                                assertTrue(sum.isKeepDims());
                                rowSums.add(sum);
                            }
                        }
                        assertEquals(1, rowSums.size());
                        Set<String> requested = new LinkedHashSet<>(Arrays.asList(
                                secondOrder.get(0).name(), rowSums.get(0).outputVariable().name()));
                        DynamicShapePlan plan = compile(target, requested);
                        assertSlotArgs(plan, rowSums.get(0).getOwnName(), new long[]{1}, true);
                    }
                }
            }
        }
    }

    @ParameterizedTest
    @MethodSource("backends")
    void reductionRestoreMatrixPreservesAxesKeepDimsAndSlotArgs(Nd4jBackend backend) {
        for (boolean keep : new boolean[]{false, true}) {
            for (long[] axes : new long[][]{{1}, {-1}, {0, 1}, {}}) {
                try (SameDiff source = SameDiff.create(); SameDiff target = SameDiff.create()) {
                    SDVariable x = source.placeHolder("x", DataType.FLOAT, -1, 3);
                    Dot dot = new Dot(source, x, x, axes);
                    dot.setKeepDims(keep);
                    FirstIndex first = new FirstIndex(source, x, Conditions.greaterThan(0), keep, axes);
                    List<SDVariable> outputs = Arrays.asList(
                            x.sum(keep, axes), x.mean(keep, axes), x.max(keep, axes),
                            new CountNonZero(source, x, axes, keep).outputVariable(),
                            new All(source, x.neq(0), axes, keep).outputVariable(),
                            new Variance(source, x, axes, keep, 0.0).outputVariable(),
                            dot.outputVariable(), first.outputVariable());
                    source.invokeGraphOn(target);
                    Set<String> requested = new LinkedHashSet<>();
                    for (SDVariable output : outputs) requested.add(output.name());
                    DynamicShapePlan plan = compile(target, requested);
                    BaseIndexAccumulation directIndex = (BaseIndexAccumulation)
                            FlatBuffersMapper.cloneViaSerialize(source, first);
                    BaseIndexAccumulation restoredIndex = (BaseIndexAccumulation)
                            target.getOps().get(first.getOwnName()).getOp();
                    assertArrayEquals(axes, normalized(directIndex.dimensionsArr()));
                    assertArrayEquals(axes, normalized(restoredIndex.dimensionsArr()));
                    assertEquals(keep, directIndex.isKeepDims());
                    assertEquals(keep, restoredIndex.isKeepDims());
                    assertSlotArgs(plan, first.getOwnName(), axes, keep);
                    for (SameDiffOp op : source.getOps().values()) {
                        if (!(op.getOp() instanceof BaseReduceOp)) continue;
                        BaseReduceOp original = (BaseReduceOp) op.getOp();
                        BaseReduceOp direct = (BaseReduceOp) FlatBuffersMapper.cloneViaSerialize(source, original);
                        BaseReduceOp restored = (BaseReduceOp) target.getOps().get(original.getOwnName()).getOp();
                        assertArrayEquals(axes, normalized(original.dimensionsArr()));
                        assertArrayEquals(axes, normalized(direct.dimensionsArr()));
                        assertArrayEquals(axes, normalized(restored.dimensionsArr()));
                        assertEquals(keep, direct.isKeepDims());
                        assertEquals(keep, restored.isKeepDims());
                        long[] expected = axes;
                        if (original instanceof Variance) {
                            expected = new long[axes.length + 1];
                            expected[0] = ((Variance) original).isBiasCorrected() ? 1 : 0;
                            System.arraycopy(axes, 0, expected, 1, axes.length);
                        }
                        assertSlotArgs(plan, original.getOwnName(), expected, keep);
                    }
                }
            }
        }
    }

    @ParameterizedTest
    @MethodSource("backends")
    void clonedCosineRowSumPublishesTheLiteralAxisToNativeAdmission(Nd4jBackend backend) {
        try (DspDiagnostics.Scope diagnostics = DspDiagnostics.scope(DspDiagnostics.VERIFY);
             SameDiff source = SameDiff.create(); SameDiff target = SameDiff.create();
             INDArray p = Nd4j.ones(DataType.FLOAT, 2, 3);
             INDArray l = Nd4j.ones(DataType.FLOAT, 2, 3).muli(2.0)) {
            SDVariable predictions = source.placeHolder("p", DataType.FLOAT, -1, 3);
            SDVariable labels = source.placeHolder("l", DataType.FLOAT, -1, 3);
            predictions.mul(labels).sum("rowSum", true, 1);
            source.invokeGraphOn(target);
            DspDiagnostics.clear();
            INDArray output = target.outputSingle(Map.of("p", p, "l", l), "rowSum");
            assertArrayEquals(new long[]{2, 1}, output.shape());
            assertEquals(6.0, output.getDouble(0, 0), 1e-6);
            assertTrue(DspDiagnostics.getJsonReport().contains(
                    "INPUT_ADMISSION_VALIDATED: op=reduce_sum inputs=1 iArgs=[1]"));
        }
    }

    @ParameterizedTest
    @MethodSource("backends")
    void zeroInputLegacyGeneratorsHaveACompleteAdmissionContext(Nd4jBackend backend) {
        try (DspDiagnostics.Scope diagnostics = DspDiagnostics.scope(DspDiagnostics.VERIFY);
             SameDiff sd = SameDiff.create()) {
            new UniformDistribution(sd, 0.0, 1.0, DataType.FLOAT, new long[]{2, 3})
                    .outputVariable().rename("out");
            DspDiagnostics.clear();
            INDArray result = sd.outputSingle(Collections.emptyMap(), "out");
            assertEquals(DataType.FLOAT, result.dataType());
            assertArrayEquals(new long[]{2, 3}, result.shape());
            assertTrue(result.minNumber().doubleValue() >= 0.0);
            assertTrue(result.maxNumber().doubleValue() < 1.0);
            String report = DspDiagnostics.getJsonReport();
            assertTrue(report.contains("INPUT_ADMISSION_VALIDATED: op=distribution_uniform inputs=0"));
            assertEquals(1, report.split("INPUT_ADMISSION_VALIDATED", -1).length - 1);
        }
    }

    @ParameterizedTest
    @MethodSource("backends")
    void meanByWeightClonedLossGradientsMatchFiniteDifferences(Nd4jBackend backend) {
        for (boolean cosine : new boolean[]{false, true}) {
            try (SameDiff sd = SameDiff.create()) {
                SDVariable p = sd.var("predictions", Nd4j.createFromArray(
                        new double[][]{{0.3, 0.7, 0.5}, {0.6, 0.2, 0.8}}));
                SDVariable l = sd.var("labels", Nd4j.createFromArray(
                        new double[][]{{0.1, 0.9, 0.4}, {0.7, 0.3, 0.6}}));
                SDVariable w = sd.var("weights", Nd4j.createFromArray(new double[][]{{0.5}, {-0.8}}));
                BaseLossBp op = cosine
                        ? new CosineDistanceLossBp(sd, LossReduce.MEAN_BY_WEIGHT, p, w, l, 1)
                        : new LogLossBp(sd, LossReduce.MEAN_BY_WEIGHT, p, w, l, 1e-7);
                SDVariable[] out = op.outputVariables();
                SDVariable up = sd.var("up", Nd4j.createFromArray(
                        new double[][]{{0.3, 0.2, -0.1}, {0.4, -0.2, 0.5}}));
                SDVariable uw = sd.var("uw", Nd4j.createFromArray(new double[][]{{0.7}, {-0.3}}));
                SDVariable ul = sd.var("ul", Nd4j.createFromArray(
                        new double[][]{{0.25, -0.15, 0.35}, {0.45, 0.1, -0.3}}));
                out[0].mul(up).sum().add(out[1].mul(uw).sum()).add(out[2].mul(ul).sum()).markAsLoss();
                assertTrue(GradCheckUtil.checkGradients(sd, null), op.opName());
            }
        }
    }

    private static DynamicShapePlan compile(SameDiff sd, Set<String> outputs) {
        return DynamicShapePlanCompiler.compile(sd,
                new ForwardExecutionDAGBuilder(sd).buildForwardDAG(outputs), outputs);
    }

    private static void assertSlotArgs(DynamicShapePlan plan, String ownName, long[] expected, boolean keep) {
        assertNotNull(plan);
        for (DynamicShapeSlot slot : plan.getSlots()) {
            if (ownName.equals(slot.getOp().getOwnName())) {
                assertArrayEquals(expected, slot.getIArgs(), ownName);
                assertTrue(slot.getBArgs().length > 0, ownName);
                assertEquals(keep, slot.getBArgs()[0], ownName);
                return;
            }
        }
        throw new AssertionError("No DSP slot for " + ownName);
    }

    private static void assertLossState(BaseLossBp original, BaseLossBp clone, boolean cosine) {
        assertEquals(original.getLossReduce(), clone.getLossReduce());
        assertArrayEquals(((CustomOp) original).iArgs(), ((CustomOp) clone).iArgs());
        assertArrayEquals(((CustomOp) original).tArgs(), ((CustomOp) clone).tArgs());
        String property = cosine ? "dimension" : "epsilon";
        Field field = DifferentialFunctionClassHolder.getInstance().getFieldsForFunction(original).get(property);
        assertNotNull(field);
        assertEquals(original.getValue(field), clone.getValue(field), property);
        assertEquals(cosine ? 1.0 : 0.123, ((Number) clone.getValue(field)).doubleValue(), 0.0);
    }

    private static long[] normalized(long[] axes) {
        return axes == null ? new long[0] : axes;
    }

    private static SameDiff quantizedGraph(DataType inputType) {
        SameDiff sd = SameDiff.create();
        SDVariable activation = sd.placeHolder("activation", inputType, -1, 32);
        SDVariable weights = sd.constant("weights", packedWeights());
        new GgmlQMatMul(sd, activation, weights, GgmlQMatMul.GGML_QUANT_Q8_0,
                2, 32, GgmlQMatMul.OUTPUT_FLOAT32).outputVariable().rename("out");
        return sd;
    }

    private static INDArray packedWeights() {
        byte[] bytes = new byte[68];
        for (int row = 0; row < 2; ++row) {
            bytes[row * 34 + 1] = 0x3c; // little-endian FP16 scale = 1
            Arrays.fill(bytes, row * 34 + 2, (row + 1) * 34, (byte) 1);
        }
        return Nd4j.createFromArray(bytes);
    }

    private static void assertDeclaredDtype(Throwable error) {
        StringBuilder messages = new StringBuilder();
        for (Throwable current = error; current != null; current = current.getCause()) {
            messages.append(current.getMessage()).append('\n');
        }
        String text = messages.toString();
        assertTrue(text.contains("ggml_qmatmul"), text);
        assertTrue(text.contains(UNDECLARED_ACTIVATION.name()), text);
        assertTrue(text.contains("Expected data types"), text);
    }
}
