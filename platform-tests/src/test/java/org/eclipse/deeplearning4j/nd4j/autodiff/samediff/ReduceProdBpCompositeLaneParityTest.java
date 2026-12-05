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
 * Lane parity for {@code reduce_prod_bp} through its rank-free composite ({@code kReduceProdBpGraph}, RowGraph.cpp;
 * ADR-0184 frontier P10): each case runs the op natively with the platform helpers off and through the lane as a
 * single-op DSP graph, and compares every output bit for bit. The lane must emit the composite's row calls (a decline
 * is a defect named by {@code assertEmittedInLane}). The dims cover none (every axis), negative and unsorted dims and
 * ranks 1 to 3; gradO is squeezed (rank below the input's: the graph's anyRankInputs) and keepDims-shaped; the values
 * hold zeros. {@link ReduceProdBpCompositeRecipeTest} holds the recipe itself to native over every dtype and layout.
 */
class ReduceProdBpCompositeLaneParityTest {
    private static final List<LaneUnderTest> LANES = Arrays.asList(LaneUnderTest.CPU_MLIR, LaneUnderTest.MLX,
            LaneUnderTest.OPENVINO, LaneUnderTest.TRITON, LaneUnderTest.VULKAN, LaneUnderTest.NVRTC,
            LaneUnderTest.PTX);
    private static final DataType[] INPUT_TYPES = {DataType.FLOAT, DataType.DOUBLE, DataType.HALF, DataType.INT32};
    private static final DataType[] OUTPUT_TYPES = {DataType.FLOAT, DataType.DOUBLE, DataType.HALF};

    private static List<ReduceProdBpCompositeRecipeTest.DimsCase> dimsCases() {
        final List<ReduceProdBpCompositeRecipeTest.DimsCase> cases = new ArrayList<>();
        final long[] r3 = {2, 3, 4};
        cases.add(new ReduceProdBpCompositeRecipeTest.DimsCase(r3, 0, 2));
        cases.add(new ReduceProdBpCompositeRecipeTest.DimsCase(r3, 2, 0));
        cases.add(new ReduceProdBpCompositeRecipeTest.DimsCase(r3, -1));
        cases.add(new ReduceProdBpCompositeRecipeTest.DimsCase(r3));
        cases.add(new ReduceProdBpCompositeRecipeTest.DimsCase(new long[] {3, 4}, 1));
        cases.add(new ReduceProdBpCompositeRecipeTest.DimsCase(new long[] {5}, 0));
        return cases;
    }

    static Stream<Arguments> cases() {
        final List<Arguments> cases = new ArrayList<>();
        for (LaneUnderTest lane : LANES)
            for (DataType in : INPUT_TYPES)
                for (DataType out : OUTPUT_TYPES)
                    for (ReduceProdBpCompositeRecipeTest.DimsCase c : dimsCases())
                        for (boolean keepDims : new boolean[] {false, true})
                            cases.add(Arguments.of(lane, in, out, c, keepDims));
        return cases.stream();
    }

    @ParameterizedTest(name = "{0}/reduce_prod_bp/{1}->{2}/{3}/keepDims={4}")
    @MethodSource("cases")
    void reduceProdBpMatchesNativeBitForBit(LaneUnderTest lane, DataType inType, DataType outType,
                                            ReduceProdBpCompositeRecipeTest.DimsCase c, boolean keepDims) {
        lane.requireRunnable();
        assumeTrue(lane.takes("reduce_prod_bp", inType),
                lane + " does not take reduce_prod_bp at " + inType + ": " + lane.coverageCause("reduce_prod_bp", inType));
        final INDArray x = ReduceProdBpCompositeRecipeTest.input(
                ReduceProdBpCompositeRecipeTest.values((int) ReduceProdBpCompositeRecipeTest.length(c.shape),
                        ReduceProdBpCompositeRecipeTest.Pattern.ONE_ZERO),
                inType, c.shape, ReduceProdBpCompositeRecipeTest.Layout.C);
        final INDArray g = ReduceProdBpCompositeRecipeTest.gradO(
                ReduceProdBpCompositeRecipeTest.gradOShape(c.shape, c.dims, keepDims), outType);
        final String context = lane + "/reduce_prod_bp/" + inType + "->" + outType + "/" + c + "/keepDims=" + keepDims;
        final INDArray expected = ReduceProdBpCompositeRecipeTest.nativeProdBp(x, g, c.dims, keepDims, outType);

        final List<DataType> outputTypes = Collections.singletonList(outType);
        final boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        final int previousLevel = Nd4j.getNativeOps().dspDiagGetLevel();
        final Runnable restoreEnvironment = lane.applyEnvironment();
        try (SameDiff sd = SameDiff.create(); DspDiagnostics.Scope diagnostics = DspDiagnostics.scope(
                DspDiagnostics.COMPILE | DspDiagnostics.BACKEND | DspDiagnostics.JIT | DspDiagnostics.FALLBACK
                        | DspDiagnostics.FUSION | DspDiagnostics.GRAPH_REPLAY)) {
            InferenceSession.setDynamicShapePlanEnabled(true);
            DspDiagnostics.clear();
            DspDiagnostics.setLevel(Math.max(previousLevel, DspDiagnostics.LEVEL_DETAILED));
            final SDVariable in = sd.placeHolder("in0", x.dataType(), x.shape());
            final SDVariable grad = sd.placeHolder("in1", g.dataType(), g.shape());
            final Map<String, INDArray> feeds = new LinkedHashMap<>();
            feeds.put(in.name(), x);
            feeds.put(grad.name(), g);
            final DynamicCustomOp graphOp = new DynamicCustomOp("reduce_prod_bp", sd, new SDVariable[] {in, grad}, false) {
                @Override
                public List<DataType> calculateOutputDataTypes(List<DataType> inputTypes) {
                    return outputTypes;
                }

                @Override
                public int getNumOutputs() {
                    return 1;
                }
            };
            if (c.dims.length > 0) graphOp.addIArgument(c.dims);
            graphOp.addBArgument(keepDims);
            final String name = graphOp.outputVariables()[0].name();
            sd.setGraphExecutionMode(lane.mode);
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);

            final Supplier<INDArray> run = () -> sd.output(feeds, name).get(name).dup();
            final INDArray actual = lane.executeInLane(sd, run, context);
            KernelCatalogComparison.assertBitExact(context, expected, actual);
            lane.assertEmittedInLane(sd.dsp(), "reduce_prod_bp", DspDiagnostics.getJsonReport(), context);
        } finally {
            restoreEnvironment.run();
            InferenceSession.setDynamicShapePlanEnabled(previousDsp);
        }
    }
}
