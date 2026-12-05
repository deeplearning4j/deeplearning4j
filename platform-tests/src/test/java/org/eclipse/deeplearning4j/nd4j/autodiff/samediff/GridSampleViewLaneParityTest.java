/* ******************************************************************************
 * Copyright (c) Eclipse Deeplearning4j contributors.
 * This program and the accompanying materials are made available under the
 * terms of the Apache License, Version 2.0 which is available at
 * https://www.apache.org/licenses/LICENSE-2.0.
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/
package org.eclipse.deeplearning4j.nd4j.autodiff.samediff;

import org.eclipse.deeplearning4j.nd4j.autodiff.samediff.GridSampleIndexDomainCases.Witness;
import org.eclipse.deeplearning4j.nd4j.autodiff.samediff.SpatialViewOperands.Layout;
import org.eclipse.deeplearning4j.nd4j.autodiff.samediff.SpatialViewOperands.Operand;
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
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.stream.Stream;

import static org.eclipse.deeplearning4j.nd4j.autodiff.samediff.SpatialViewOperands.execNative;
import static org.eclipse.deeplearning4j.nd4j.autodiff.samediff.SpatialViewOperands.gridValues;
import static org.eclipse.deeplearning4j.nd4j.autodiff.samediff.SpatialViewOperands.length;
import static org.eclipse.deeplearning4j.nd4j.autodiff.samediff.SpatialViewOperands.operand;
import static org.eclipse.deeplearning4j.nd4j.autodiff.samediff.SpatialViewOperands.requireLayout;
import static org.eclipse.deeplearning4j.nd4j.autodiff.samediff.SpatialViewOperands.sampleValues;
import static org.eclipse.deeplearning4j.nd4j.autodiff.samediff.SpatialViewOperands.thetaValues;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * Lane parity for affine_grid and grid_sample on views: each case runs the op natively (platform helpers off) on dense
 * copies of the operands, natively on the views, and through every lane of {@link LaneUnderTest} as a single-op DSP
 * graph over the views, and all three agree bit for bit. Before the native helpers addressed their operands through
 * their own strides, native on a view read the wrong elements and disagreed with the lane, which addresses through
 * the operand's strides.
 *
 * <p>Views are fed as placeholders, never through {@code sd.var}: {@code SameDiff.var} compacts a view into a
 * C-contiguous copy, which would make the layout case vacuous; each non-contiguous operand is asserted not
 * C-contiguous before it runs. affine_grid's size is a constant, as its shape depends on the values. Three calls per
 * case cover every mode and every padding once each (3-D runs mode 2 as trilinear, as native does).
 *
 * <p>{@link #gridSampleIndexDomainMatchesNative} runs {@link GridSampleIndexDomainCases}' tap-index witnesses (NaN
 * coordinates, a tap offset past the integers the storage type holds, saturated coordinates) through every lane
 * against native, every mode, padding and alignCorners, on dense operands.
 *
 * <p>A lane the artifact does not build skips naming why; a built lane whose census does not take the row at the
 * dtype skips with the census cause; a built lane that takes it and then declines the call fails
 * ({@code assertEmittedInLane}).
 */
class GridSampleViewLaneParityTest {
    private static final DataType[] FLOATS = {DataType.FLOAT, DataType.DOUBLE, DataType.HALF, DataType.BFLOAT16};

    private static final Layout C = Layout.CONTIGUOUS;
    private static final Layout P = Layout.PERMUTED;
    private static final Layout S = Layout.STRIDED;
    private static final Layout O = Layout.OFFSET;
    private static final Layout M = Layout.CHANNELS_MOVED;

    /** grid_sample (input, grid). */
    private static final Layout[][] GRID_SAMPLE_LAYOUTS = {
            {P, C}, {S, C}, {O, C}, {M, C}, {C, P}, {C, S}, {C, O}, {C, M}, {M, M}, {O, S}};

    /** (mode, padding, alignCorners): each mode and each padding once. */
    private static final long[][] GRID_SAMPLE_CALLS = {{0, 0, 0}, {1, 1, 1}, {2, 2, 0}};

    static Stream<Arguments> gridSampleCases() {
        final List<Arguments> cases = new ArrayList<>();
        for (LaneUnderTest lane : LaneUnderTest.values())
            for (DataType dtype : FLOATS)
                for (int rank : new int[] {4, 5})
                    for (Layout[] layouts : GRID_SAMPLE_LAYOUTS)
                        cases.add(Arguments.of(lane, dtype, rank, layouts[0], layouts[1]));
        return cases.stream();
    }

    static Stream<Arguments> gridSampleIndexDomainCases() {
        final List<Arguments> cases = new ArrayList<>();
        for (LaneUnderTest lane : LaneUnderTest.values())
            for (Object[] call : GridSampleIndexDomainCases.calls())
                cases.add(Arguments.of(lane, call[0], call[1], call[2], call[3], call[4]));
        return cases.stream();
    }

    static Stream<Arguments> affineGridCases() {
        final List<Arguments> cases = new ArrayList<>();
        for (LaneUnderTest lane : LaneUnderTest.values())
            for (DataType dtype : FLOATS)
                for (int spatial : new int[] {2, 3})
                    for (Layout layout : new Layout[] {P, S, O, M}) cases.add(Arguments.of(lane, dtype, spatial, layout));
        return cases.stream();
    }

    @ParameterizedTest(name = "{0}/grid_sample/{1}/rank={2}/input={3}/grid={4}")
    @MethodSource("gridSampleCases")
    void gridSampleViewsMatchNativeBitForBit(LaneUnderTest lane, DataType dtype, int rank, Layout inputLayout,
                                             Layout gridLayout) {
        final String row = "grid_sample";
        assumeLaneTakes(lane, row, dtype);
        final long[] inputShape = rank == 4 ? new long[] {2, 3, 4, 5} : new long[] {2, 3, 3, 4, 5};
        final long[] gridShape = rank == 4 ? new long[] {2, 3, 4, 2} : new long[] {2, 2, 3, 4, 3};
        final long[] outputShape = rank == 4 ? new long[] {2, 3, 3, 4} : new long[] {2, 3, 2, 3, 4};
        final String layouts = lane + "/" + row + "/" + dtype + "/rank=" + rank + "/input=" + inputLayout + "/grid="
                + gridLayout;
        final Operand input = operand(sampleValues(length(inputShape), 0), dtype, inputLayout, inputShape, Double.NaN,
                1, rank - 1);
        final Operand grid = operand(gridValues(length(gridShape), 5), dtype, gridLayout, gridShape, Double.NaN,
                rank - 1, 1);
        requireLayout(input, inputLayout, layouts + " input");
        requireLayout(grid, gridLayout, layouts + " grid");
        for (long[] iArgs : GRID_SAMPLE_CALLS) {
            final String context = layouts + "/mode=" + iArgs[0] + "/padding=" + iArgs[1] + "/align=" + iArgs[2];
            assertLaneMatchesNative(lane, row, new INDArray[] {input.view, grid.view}, false, iArgs, outputShape,
                    context);
        }
    }

    @ParameterizedTest(name = "{0}/grid_sample/index-domain/{1}/{2}/mode={3}/padding={4}/align={5}")
    @MethodSource("gridSampleIndexDomainCases")
    void gridSampleIndexDomainMatchesNative(LaneUnderTest lane, Witness witness, DataType dtype, int mode, int padding,
                                            int align) {
        final String row = "grid_sample";
        assumeLaneTakes(lane, row, dtype);
        final String context = lane + "/" + row + "/index-domain/" + witness + "/" + dtype + "/mode=" + mode
                + "/padding=" + padding + "/align=" + align;
        final INDArray[] inputs = {GridSampleIndexDomainCases.input(witness, dtype),
                GridSampleIndexDomainCases.grid(witness, dtype)};
        assertLaneMatchesNative(lane, row, inputs, false, new long[] {mode, padding, align},
                GridSampleIndexDomainCases.outputShape(witness), context);
    }

    @ParameterizedTest(name = "{0}/affine_grid/{1}/spatial={2}/theta={3}")
    @MethodSource("affineGridCases")
    void affineGridViewsMatchNativeBitForBit(LaneUnderTest lane, DataType dtype, int spatial, Layout thetaLayout) {
        final String row = "affine_grid";
        assumeLaneTakes(lane, row, dtype);
        final long[] thetaShape = {2, spatial, spatial + 1};
        final int[] size = spatial == 2 ? new int[] {2, 1, 3, 5} : new int[] {2, 1, 2, 3, 5};
        final long[] outputShape = spatial == 2 ? new long[] {2, 3, 5, 2} : new long[] {2, 2, 3, 5, 3};
        final String layouts = lane + "/" + row + "/" + dtype + "/spatial=" + spatial + "/theta=" + thetaLayout;
        final Operand theta = operand(thetaValues(length(thetaShape)), dtype, thetaLayout, thetaShape, Double.NaN, 0,
                2);
        requireLayout(theta, thetaLayout, layouts + " theta");
        for (long align = 0; align < 2; ++align)
            assertLaneMatchesNative(lane, row, new INDArray[] {theta.view, Nd4j.createFromArray(size)}, true,
                    new long[] {align}, outputShape, layouts + "/align=" + align);
    }

    // ---- native reference and the lane run -------------------------------------------------------------------------

    private static void assumeLaneTakes(LaneUnderTest lane, String row, DataType dtype) {
        lane.requireRunnable();
        final String refusal = lane.executionRefusal();
        assumeTrue(refusal == null, "lane not built: " + refusal);
        assumeTrue(lane.takes(row, dtype),
                lane + " does not take " + row + " at " + dtype + ": " + lane.coverageCause(row, dtype));
    }

    /**
     * Native on dense copies, native on the views and the lane over placeholder views, bit for bit. With
     * {@code constantSecond} the second input (affine_grid's size, which decides the output shape) is a graph constant.
     */
    static void assertLaneMatchesNative(LaneUnderTest lane, String row, INDArray[] inputs,
                                                boolean constantSecond, long[] iArgs, long[] outputShape,
                                                String context) {
        final DataType dtype = inputs[0].dataType();
        final INDArray[] dense = new INDArray[inputs.length];
        for (int i = 0; i < inputs.length; ++i) dense[i] = inputs[i].dup('c');
        final INDArray expected = Nd4j.create(dtype, outputShape);
        execNative(row, dense, iArgs, expected);
        final INDArray nativeOnViews = Nd4j.create(dtype, outputShape);
        execNative(row, inputs, iArgs, nativeOnViews);
        KernelCatalogComparison.assertBitExact(context + ": native on views vs dense native", expected, nativeOnViews);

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
            for (int i = 0; i < inputs.length; i++) {
                if (constantSecond && i == 1) {
                    variables[i] = sd.constant("in" + i, inputs[i]);
                } else {
                    variables[i] = sd.placeHolder("in" + i, inputs[i].dataType(), inputs[i].shape());
                    feeds.put(variables[i].name(), inputs[i]);
                }
            }
            final List<DataType> outputTypes = List.of(dtype);
            final DynamicCustomOp graphOp = new DynamicCustomOp(row, sd, variables, false) {
                @Override
                public List<DataType> calculateOutputDataTypes(List<DataType> inputTypes) {
                    return outputTypes;
                }

                @Override
                public int getNumOutputs() {
                    return outputTypes.size();
                }
            };
            graphOp.addIArgument(iArgs);
            final String name = graphOp.outputVariables()[0].name();
            sd.setGraphExecutionMode(lane.mode);
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);
            final INDArray actual = lane.executeInLane(sd, () -> sd.output(feeds, name).get(name).dup(), context);
            KernelCatalogComparison.assertBitExact(context + ": lane on views vs dense native", expected, actual);
            lane.assertEmittedInLane(sd.dsp(), row, DspDiagnostics.getJsonReport(), context);
        } finally {
            restoreEnvironment.run();
            InferenceSession.setDynamicShapePlanEnabled(previousDsp);
        }
    }
}
