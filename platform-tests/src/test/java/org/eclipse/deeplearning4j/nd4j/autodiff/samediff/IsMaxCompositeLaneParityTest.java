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
 * Lane parity for {@code ismax} through its rank-free composite ({@code kIsMaxGraph}, RowGraph.cpp; P5 ruling B):
 * each case runs the op natively with the platform helpers off and through the lane as a single-op DSP graph, and
 * compares every output bit for bit. The lane must emit the composite's row calls (a decline is a defect named by
 * {@code assertEmittedInLane}). The dims cover the whole-array sentinels, negative and unsorted dims, and ranks 1 to
 * 3; the values hold NaNs and ties; the outputs are BOOL, a float and an integer. {@link IsMaxCompositeRecipeTest}
 * holds the recipe itself to native over every dtype and layout.
 */
class IsMaxCompositeLaneParityTest {
    private static final List<LaneUnderTest> LANES = Arrays.asList(LaneUnderTest.CPU_MLIR, LaneUnderTest.MLX,
            LaneUnderTest.OPENVINO, LaneUnderTest.TRITON, LaneUnderTest.VULKAN, LaneUnderTest.NVRTC,
            LaneUnderTest.PTX);
    private static final DataType[] INPUT_TYPES = {DataType.FLOAT, DataType.DOUBLE, DataType.HALF, DataType.INT32,
            DataType.BOOL};
    private static final DataType[] OUTPUT_TYPES = {DataType.BOOL, DataType.FLOAT, DataType.INT32};

    private static List<IsMaxCompositeRecipeTest.DimsCase> dimsCases() {
        final List<IsMaxCompositeRecipeTest.DimsCase> cases = new ArrayList<>();
        final long[] r3 = {2, 3, 4};
        cases.add(new IsMaxCompositeRecipeTest.DimsCase(r3, 0, 2));
        cases.add(new IsMaxCompositeRecipeTest.DimsCase(r3, 2, 0));
        cases.add(new IsMaxCompositeRecipeTest.DimsCase(r3, -1));
        cases.add(new IsMaxCompositeRecipeTest.DimsCase(r3));
        cases.add(new IsMaxCompositeRecipeTest.DimsCase(r3, IsMaxCompositeRecipeTest.INT_MAX));
        cases.add(new IsMaxCompositeRecipeTest.DimsCase(new long[] {3, 4}, 1));
        cases.add(new IsMaxCompositeRecipeTest.DimsCase(new long[] {5}, 0));
        return cases;
    }

    static Stream<Arguments> cases() {
        final List<Arguments> cases = new ArrayList<>();
        for (LaneUnderTest lane : LANES)
            for (DataType in : INPUT_TYPES)
                for (DataType out : OUTPUT_TYPES)
                    for (IsMaxCompositeRecipeTest.DimsCase c : dimsCases()) cases.add(Arguments.of(lane, in, out, c));
        return cases.stream();
    }

    @ParameterizedTest(name = "{0}/ismax/{1}->{2}/{3}")
    @MethodSource("cases")
    void isMaxMatchesNativeBitForBit(LaneUnderTest lane, DataType inType, DataType outType,
                                     IsMaxCompositeRecipeTest.DimsCase c) {
        lane.requireRunnable();
        assumeTrue(lane.takes("ismax", inType),
                lane + " does not take ismax at " + inType + ": " + lane.coverageCause("ismax", inType));
        final IsMaxCompositeRecipeTest.Pattern pattern = IsMaxCompositeRecipeTest.isFloat(inType)
                ? IsMaxCompositeRecipeTest.Pattern.NAN : IsMaxCompositeRecipeTest.Pattern.TIES;
        final INDArray x = IsMaxCompositeRecipeTest.input(
                IsMaxCompositeRecipeTest.values((int) IsMaxCompositeRecipeTest.length(c.shape), pattern), inType, c.shape,
                IsMaxCompositeRecipeTest.Layout.C);
        final String context = lane + "/ismax/" + inType + "->" + outType + "/" + c;
        final INDArray expected = IsMaxCompositeRecipeTest.nativeIsMax(x, c.dims, outType);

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
            final Map<String, INDArray> feeds = new LinkedHashMap<>();
            feeds.put(in.name(), x);
            final DynamicCustomOp graphOp = new DynamicCustomOp("ismax", sd, new SDVariable[] {in}, false) {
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
            // outType reaches the plan through the dtype dArg (ismax.cpp DECLARE_SHAPE_FN reads it);
            // the calculateOutputDataTypes override above only declares the SameDiff variable's type.
            graphOp.addDArgument(outType);
            final String name = graphOp.outputVariables()[0].name();
            sd.setGraphExecutionMode(lane.mode);
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);

            final Supplier<INDArray> run = () -> sd.output(feeds, name).get(name).dup();
            final INDArray actual = lane.executeInLane(sd, run, context);
            KernelCatalogComparison.assertBitExact(context, expected, actual);
            lane.assertEmittedInLane(sd.dsp(), "ismax", DspDiagnostics.getJsonReport(), context);
        } finally {
            restoreEnvironment.run();
            InferenceSession.setDynamicShapePlanEnabled(previousDsp);
        }
    }
}
