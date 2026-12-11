/* ******************************************************************************
 * Copyright (c) Eclipse Deeplearning4j contributors.
 * This program and the accompanying materials are made available under the
 * terms of the Apache License, Version 2.0 which is available at
 * https://www.apache.org/licenses/LICENSE-2.0.
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/
package org.eclipse.deeplearning4j.nd4j.autodiff.samediff;

import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.diagnostics.DspDiagnostics;
import org.nd4j.autodiff.samediff.execution.GraphExecutionMode;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.factory.Nd4j;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.function.Supplier;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * Lane parity for {@code reduce_max_bp} and {@code reduce_min_bp} through their rank-free composites
 * ({@code kReduceMaxBpGraph} / {@code kReduceMinBpGraph}, RowGraph.cpp; P5 ruling B): each case runs the op natively with
 * the platform helpers off and through the lane as a single-op DSP graph, and compares gradI bit for bit; the lane
 * must emit the composite. The dims cover none (every axis), negative dims and ranks 1 and 3; gradO arrives squeezed
 * and with keepDims; the inputs hold NaNs and ties and the gradients negative values, -0 and NaN. The axes-input form
 * (a third input), which the composite declines, must still equal native: the call runs natively.
 * {@link ReduceMaxMinBpCompositeRecipeTest} holds the recipe itself to native over every dtype and layout.
 */
class ReduceMaxMinBpCompositeLaneParityTest {
    private static final List<LaneUnderTest> LANES = Arrays.asList(LaneUnderTest.CPU_MLIR, LaneUnderTest.MLX,
            LaneUnderTest.OPENVINO, LaneUnderTest.TRITON, LaneUnderTest.VULKAN, LaneUnderTest.NVRTC,
            LaneUnderTest.PTX);
    private static final DataType[] X_TYPES = {DataType.FLOAT, DataType.HALF, DataType.INT32, DataType.BOOL};
    private static final DataType[] GRAD_I_TYPES = {DataType.FLOAT, DataType.HALF};

    private static List<IsMaxCompositeRecipeTest.DimsCase> dimsCases() {
        final List<IsMaxCompositeRecipeTest.DimsCase> cases = new ArrayList<>();
        final long[] r3 = {2, 3, 4};
        cases.add(new IsMaxCompositeRecipeTest.DimsCase(r3, 0, 2));
        cases.add(new IsMaxCompositeRecipeTest.DimsCase(r3, -1));
        cases.add(new IsMaxCompositeRecipeTest.DimsCase(r3));
        cases.add(new IsMaxCompositeRecipeTest.DimsCase(r3, 1));
        cases.add(new IsMaxCompositeRecipeTest.DimsCase(new long[] {5}, 0));
        return cases;
    }

    static Stream<Arguments> cases() {
        final List<Arguments> cases = new ArrayList<>();
        for (LaneUnderTest lane : LANES)
            for (String op : ReduceMaxMinBpCompositeRecipeTest.OPS)
                for (DataType x : X_TYPES)
                    for (DataType gradI : GRAD_I_TYPES)
                        for (IsMaxCompositeRecipeTest.DimsCase c : dimsCases())
                            for (boolean keepDims : new boolean[] {false, true})
                                cases.add(Arguments.of(lane, op, x, gradI, c, keepDims));
        return cases.stream();
    }

    static Stream<Arguments> axesInputCases() {
        final List<Arguments> cases = new ArrayList<>();
        for (LaneUnderTest lane : LANES)
            for (String op : ReduceMaxMinBpCompositeRecipeTest.OPS) cases.add(Arguments.of(lane, op));
        return cases.stream();
    }

    @ParameterizedTest(name = "{0}/{1}/{2}/gradI {3}/{4}/keepDims {5}")
    @MethodSource("cases")
    void reduceIndexBpMatchesNativeBitForBit(LaneUnderTest lane, String op, DataType xType, DataType gradIType,
                                             IsMaxCompositeRecipeTest.DimsCase c, boolean keepDims) {
        lane.requireRunnable();
        assumeTrue(lane.takes(op, xType), lane + " does not take " + op + " at " + xType + ": "
                + lane.coverageCause(op, xType));
        final IsMaxCompositeRecipeTest.Pattern pattern = IsMaxCompositeRecipeTest.isFloat(xType)
                ? IsMaxCompositeRecipeTest.Pattern.NAN : IsMaxCompositeRecipeTest.Pattern.TIES;
        final INDArray x = IsMaxCompositeRecipeTest.input(
                IsMaxCompositeRecipeTest.values((int) IsMaxCompositeRecipeTest.length(c.shape), pattern), xType, c.shape,
                IsMaxCompositeRecipeTest.Layout.C);
        final long[] gShape = ReduceMaxMinBpCompositeRecipeTest.gradOShape(c.shape, c.dims, keepDims);
        final INDArray g = ReduceMaxMinBpCompositeRecipeTest.gradO(ReduceMaxMinBpCompositeRecipeTest.gradValues(
                (int) IsMaxCompositeRecipeTest.length(gShape), true), gradIType, gShape, IsMaxCompositeRecipeTest.Layout.C);
        final String context = lane + "/" + op + "/" + xType + "/gradI " + gradIType + "/" + c
                + (keepDims ? "/keepDims" : "/squeezed");
        final INDArray expected = ReduceMaxMinBpCompositeRecipeTest.nativeBp(op, x, g, c.dims, gradIType);
        final INDArray actual = runInLane(lane, op, new INDArray[] {x, g}, c.dims, gradIType, context);
        KernelCatalogComparison.assertBitExact(context, expected, actual);
    }

    @ParameterizedTest(name = "{0}/{1}/axes input")
    @MethodSource("axesInputCases")
    void axesInputFormRunsNativelyAndMatches(LaneUnderTest lane, String op) {
        lane.requireRunnable();
        final long[] shape = {2, 3, 4};
        final INDArray x = IsMaxCompositeRecipeTest.input(IsMaxCompositeRecipeTest.values(24,
                IsMaxCompositeRecipeTest.Pattern.NAN), DataType.FLOAT, shape, IsMaxCompositeRecipeTest.Layout.C);
        final INDArray g = ReduceMaxMinBpCompositeRecipeTest.gradO(
                ReduceMaxMinBpCompositeRecipeTest.gradValues(3, true), DataType.FLOAT, new long[] {3},
                IsMaxCompositeRecipeTest.Layout.C);
        final INDArray axes = Nd4j.createFromArray(0L, 2L);
        final String context = lane + "/" + op + "/axes input";
        final boolean previousHelpers = Nd4j.getEnvironment().helpersAllowed();
        Nd4j.getEnvironment().allowHelpers(false);
        final INDArray expected = Nd4j.create(DataType.FLOAT, shape);
        try {
            Nd4j.exec(DynamicCustomOp.builder(op).addInputs(x, g, axes).addOutputs(expected).build());
        } finally {
            Nd4j.getEnvironment().allowHelpers(previousHelpers);
        }
        final INDArray actual = runInLaneUnchecked(lane, op, new INDArray[] {x, g, axes}, new long[0], DataType.FLOAT,
                context);
        KernelCatalogComparison.assertBitExact(context, expected, actual);
    }

    private static INDArray runInLane(LaneUnderTest lane, String op, INDArray[] inputs, long[] dims,
                                      DataType gradIType, String context) {
        return run(lane, op, inputs, dims, gradIType, context, true);
    }

    private static INDArray runInLaneUnchecked(LaneUnderTest lane, String op, INDArray[] inputs, long[] dims,
                                               DataType gradIType, String context) {
        return run(lane, op, inputs, dims, gradIType, context, false);
    }

    /** One single-op DSP graph through {@code lane}; {@code requireEmission} asserts the lane compiled the op. */
    private static INDArray run(LaneUnderTest lane, String op, INDArray[] inputs, long[] dims, DataType gradIType,
                                String context, boolean requireEmission) {
        final List<DataType> outputTypes = Collections.singletonList(gradIType);
        final boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        final int previousLevel = Nd4j.getNativeOps().dspDiagGetLevel();
        final Runnable restoreEnvironment = lane.applyEnvironment();
        try (SameDiff sd = SameDiff.create(); DspDiagnostics.Scope diagnostics = DspDiagnostics.scope(
                DspDiagnostics.COMPILE | DspDiagnostics.BACKEND | DspDiagnostics.JIT | DspDiagnostics.FALLBACK
                        | DspDiagnostics.FUSION | DspDiagnostics.GRAPH_REPLAY)) {
            InferenceSession.setDynamicShapePlanEnabled(true);
            DspDiagnostics.clear();
            DspDiagnostics.setLevel(Math.max(previousLevel, DspDiagnostics.LEVEL_DETAILED));
            final SDVariable[] variables = new SDVariable[inputs.length];
            final Map<String, INDArray> feeds = new LinkedHashMap<>();
            for (int i = 0; i < inputs.length; ++i) {
                variables[i] = sd.placeHolder("in" + i, inputs[i].dataType(), inputs[i].shape());
                feeds.put(variables[i].name(), inputs[i]);
            }
            final DynamicCustomOp graphOp = new DynamicCustomOp(op, sd, variables, false) {
                @Override
                public List<DataType> calculateOutputDataTypes(List<DataType> inputTypes) {
                    return outputTypes;
                }

                @Override
                public int getNumOutputs() {
                    return 1;
                }
            };
            if (dims.length > 0) graphOp.addIArgument(dims);
            final String name = graphOp.outputVariables()[0].name();
            sd.setGraphExecutionMode(requireEmission ? lane.mode : GraphExecutionMode.AUTO);
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);

            final Supplier<INDArray> call = () -> sd.output(feeds, name).get(name).dup();
            if (!requireEmission) {
                return call.get();
            }
            final INDArray actual = lane.executeInLane(sd, call, context);
            lane.assertEmittedInLane(sd.dsp(), op, DspDiagnostics.getJsonReport(), context);
            return actual;
        } finally {
            restoreEnvironment.run();
            InferenceSession.setDynamicShapePlanEnabled(previousDsp);
        }
    }
}
