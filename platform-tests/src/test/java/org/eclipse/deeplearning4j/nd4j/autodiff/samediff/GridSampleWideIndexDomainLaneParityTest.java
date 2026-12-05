/* ******************************************************************************
 * Copyright (c) Eclipse Deeplearning4j contributors.
 * This program and the accompanying materials are made available under the
 * terms of the Apache License, Version 2.0 which is available at
 * https://www.apache.org/licenses/LICENSE-2.0.
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/
package org.eclipse.deeplearning4j.nd4j.autodiff.samediff;

import org.junit.jupiter.api.Test;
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
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * grid_sample's INT64 tap-index domain on every lane (SpatialTransformStageHooks.h gridSampleAxisFitsFloat): an input
 * height of 2^24 - 3 puts every padding mode past the FLOAT32 compute's integers (zeros and border: H + 4 > 2^24;
 * reflection: 2H + 2 > 2^24), so the graph's indices are INT64 nodes at FLOAT storage. Kept in its own class: each
 * case allocates a [1, 1, 2^24 - 3, 2] input.
 *
 * <p>The admission verdict is the census cell of the row's ADR-0194 alternative extent set at that height
 * ({@code grid_sample@alt0}, KernelSpecOpTable.cpp), swept on every lane through the same central admission a plan
 * runs: a lane that takes it must emit and match native bit for bit, a lane that does not skips with the census cause.
 * The cell is the row's default call (zeros padding); every padding mode is in the INT64 domain at this height, so the
 * cell's verdict is the domain's. OpenVINO declines it by name (its CPU plugin executes no Eltwise at an 8-byte element
 * type) while it takes the row's own sample, which is in the float domain.
 *
 * <p>{@link #onePlanServesEveryExtent}: one plan with a dynamic height serves heights 4, 6, 4 and 9 and, on a lane that
 * takes the wide cell, 2^24 - 3, each native's own bits. The plan's segment key carries every extent the artifact bakes
 * (BakedExtentDeclaration::every()), so each new height is its own artifact, a repeated height reuses one, and the wide
 * height is an INT64-domain graph; an artifact served for an extent it was not built for fails here.
 */
class GridSampleWideIndexDomainLaneParityTest {
    private static final String ROW = "grid_sample";
    private static final String WIDE_CELL = "grid_sample@alt0";
    private static final long WIDE_H = (1L << 24) - 3;
    private static final long W = 2;
    private static final long[] PLAN_HEIGHTS = {4, 6, 4, 9};
    /** Grid y coordinates across the axis and past both edges; x stays inside. */
    private static final double[] GRID_Y = {-1.1, -0.5, 0.0, 0.999, 1.0, 1.2};

    static Stream<Arguments> wideCases() {
        final List<Arguments> cases = new ArrayList<>();
        for (LaneUnderTest lane : LaneUnderTest.values())
            for (int padding = 0; padding < 3; ++padding) cases.add(Arguments.of(lane, padding));
        return cases.stream();
    }

    static Stream<Arguments> lanes() {
        final List<Arguments> cases = new ArrayList<>();
        for (LaneUnderTest lane : LaneUnderTest.values()) cases.add(Arguments.of(lane));
        return cases.stream();
    }

    @ParameterizedTest(name = "{0}/grid_sample/wide-index-domain/padding={1}")
    @MethodSource("wideCases")
    void wideIndexDomainMatchesNative(LaneUnderTest lane, int padding) {
        requireLaneBuilt(lane);
        requireWideCell(lane);
        assumeTrue(lane.takes(WIDE_CELL, DataType.FLOAT),
                lane + " does not take " + WIDE_CELL + " at FLOAT: " + lane.coverageCause(WIDE_CELL, DataType.FLOAT));
        final INDArray[] inputs = {input(WIDE_H), grid()};
        GridSampleViewLaneParityTest.assertLaneMatchesNative(lane, ROW, inputs, false, new long[] {0, padding, 0},
                outputShape(), lane + "/" + ROW + "/wide-index-domain/padding=" + padding);
    }

    @Test
    void openVinoDeclinesTheWideIndexDomainByName() {
        final LaneUnderTest lane = LaneUnderTest.OPENVINO;
        requireLaneBuilt(lane);
        assumeTrue(lane.takes(ROW, DataType.FLOAT),
                lane + " does not take " + ROW + " at FLOAT: " + lane.coverageCause(ROW, DataType.FLOAT));
        requireWideCell(lane);
        assertFalse(lane.takes(WIDE_CELL, DataType.FLOAT),
                lane + " takes " + WIDE_CELL + ", whose INT64 index nodes its CPU plugin does not execute");
        final String cause = lane.coverageCause(WIDE_CELL, DataType.FLOAT);
        assertTrue(cause != null && cause.contains("INT64"),
                lane + " declines " + WIDE_CELL + " without naming the INT64 index domain: " + cause);
    }

    @ParameterizedTest(name = "{0}/grid_sample/one plan")
    @MethodSource("lanes")
    void onePlanServesEveryExtent(LaneUnderTest lane) {
        requireLaneBuilt(lane);
        assumeTrue(lane.takes(ROW, DataType.FLOAT),
                lane + " does not take " + ROW + " at FLOAT: " + lane.coverageCause(ROW, DataType.FLOAT));
        final List<Long> heights = new ArrayList<>();
        for (long h : PLAN_HEIGHTS) heights.add(h);
        requireWideCell(lane);
        if (lane.takes(WIDE_CELL, DataType.FLOAT)) heights.add(WIDE_H);
        final long[] iArgs = {0, 2, 0};
        final INDArray grid = grid();
        final boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        final Runnable restoreEnvironment = lane.applyEnvironment();
        try (SameDiff sd = SameDiff.create(); DspDiagnostics.Scope diagnostics = DspDiagnostics.scope(
                DspDiagnostics.COMPILE | DspDiagnostics.BACKEND | DspDiagnostics.JIT | DspDiagnostics.FALLBACK
                        | DspDiagnostics.GRAPH_REPLAY)) {
            InferenceSession.setDynamicShapePlanEnabled(true);
            DspDiagnostics.clear();
            DspDiagnostics.setLevel(DspDiagnostics.LEVEL_DETAILED);
            final SDVariable data = sd.placeHolder("data", DataType.FLOAT, 1, 1, -1, W);
            final SDVariable coordinates = sd.placeHolder("grid", DataType.FLOAT, grid.shape());
            final List<DataType> outputTypes = List.of(DataType.FLOAT);
            final DynamicCustomOp op = new DynamicCustomOp(ROW, sd, new SDVariable[] {data, coordinates}, false) {
                @Override
                public List<DataType> calculateOutputDataTypes(List<DataType> inputTypes) {
                    return outputTypes;
                }

                @Override
                public int getNumOutputs() {
                    return outputTypes.size();
                }
            };
            op.addIArgument(iArgs);
            final String name = op.outputVariables()[0].name();
            sd.setGraphExecutionMode(lane.mode);
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);
            for (long h : heights) {
                final String context = lane + "/" + ROW + "/one plan/H=" + h;
                final INDArray x = input(h);
                final INDArray expected = Nd4j.create(DataType.FLOAT, outputShape());
                execNative(ROW, new INDArray[] {x, grid}, iArgs, expected);
                final Map<String, INDArray> feeds = new LinkedHashMap<>();
                feeds.put("data", x);
                feeds.put("grid", grid);
                final INDArray actual = lane.executeInLane(sd, () -> sd.output(feeds, name).get(name).dup(), context);
                KernelCatalogComparison.assertBitExact(context + ": lane vs native", expected, actual);
            }
            lane.assertEmittedInLane(sd.dsp(), ROW, DspDiagnostics.getJsonReport(), lane + "/" + ROW + "/one plan");
        } finally {
            restoreEnvironment.run();
            InferenceSession.setDynamicShapePlanEnabled(previousDsp);
        }
    }

    /**
     * The wide cell's verdict is this class's subject, so a census that carries no such cell fails here: an unresolved
     * label reads as DECLINE (LaneUnderTest#coverageVerdict), which would skip every lane and pass vacuously.
     */
    private static void requireWideCell(LaneUnderTest lane) {
        assertTrue(lane.hasCoverageCell(WIDE_CELL, DataType.FLOAT),
                lane + ": the coverage census carries no " + WIDE_CELL + " cell at FLOAT (the row's ADR-0194 extent set,"
                        + " KernelSpecOpTable.cpp); the JSON census and KernelSpecContract.coverage must carry the row's"
                        + " alternative cells for this witness to read its verdict");
    }

    private static void requireLaneBuilt(LaneUnderTest lane) {
        lane.requireRunnable();
        final String refusal = lane.executionRefusal();
        assumeTrue(refusal == null, "lane not built: " + refusal);
    }

    /** [1, 1, h, W] FLOAT, distinct values from a fixed seed, allocated at FLOAT only. */
    private static INDArray input(long h) {
        Nd4j.getRandom().setSeed(7919L + h);
        return Nd4j.rand(DataType.FLOAT, 1, 1, h, W).subi(0.5);
    }

    /** [1, 1, |GRID_Y|, 2]: x = 0.25 inside the axis, y across it and past both edges. */
    private static INDArray grid() {
        final double[] flat = new double[GRID_Y.length * 2];
        for (int p = 0; p < GRID_Y.length; ++p) {
            flat[2 * p] = 0.25;
            flat[2 * p + 1] = GRID_Y[p];
        }
        return Nd4j.createFromArray(flat).castTo(DataType.FLOAT).reshape(1, 1, GRID_Y.length, 2);
    }

    private static long[] outputShape() {
        return new long[] {1, 1, 1, GRID_Y.length};
    }
}
