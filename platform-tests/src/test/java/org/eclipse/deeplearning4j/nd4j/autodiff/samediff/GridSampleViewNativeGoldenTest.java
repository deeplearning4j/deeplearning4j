/* ******************************************************************************
 * Copyright (c) Eclipse Deeplearning4j contributors.
 * This program and the accompanying materials are made available under the
 * terms of the Apache License, Version 2.0 which is available at
 * https://www.apache.org/licenses/LICENSE-2.0.
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/
package org.eclipse.deeplearning4j.nd4j.autodiff.samediff;

import org.eclipse.deeplearning4j.nd4j.autodiff.samediff.SpatialViewOperands.Layout;
import org.eclipse.deeplearning4j.nd4j.autodiff.samediff.SpatialViewOperands.Operand;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;

import java.util.ArrayList;
import java.util.List;
import java.util.stream.Stream;

import static org.eclipse.deeplearning4j.nd4j.autodiff.samediff.SpatialViewOperands.assertUntouchedOutside;
import static org.eclipse.deeplearning4j.nd4j.autodiff.samediff.SpatialViewOperands.execNative;
import static org.eclipse.deeplearning4j.nd4j.autodiff.samediff.SpatialViewOperands.gridValues;
import static org.eclipse.deeplearning4j.nd4j.autodiff.samediff.SpatialViewOperands.length;
import static org.eclipse.deeplearning4j.nd4j.autodiff.samediff.SpatialViewOperands.operand;
import static org.eclipse.deeplearning4j.nd4j.autodiff.samediff.SpatialViewOperands.requireLayout;
import static org.eclipse.deeplearning4j.nd4j.autodiff.samediff.SpatialViewOperands.sampleValues;
import static org.eclipse.deeplearning4j.nd4j.autodiff.samediff.SpatialViewOperands.thetaValues;
import static org.junit.jupiter.api.Assertions.assertFalse;

/**
 * Native affine_grid and grid_sample on views agree bit for bit with native on dense copies of the same logical
 * operands. Both helpers (helpers/cpu/affine_grid.cpp, helpers/cuda/affine_grid.cu) address theta, the grid, the input
 * and the output through each operand's own shapeInfo strides, relative to its view-shifted buffer; before that they
 * assumed dense C order and read (and wrote) the wrong elements of any strided, permuted or offset operand.
 *
 * <p>Operands arrive {@code PERMUTED}, {@code STRIDED}, {@code OFFSET} and {@code CHANNELS_MOVED} (NHWC storage seen
 * as NCHW, a component-major grid, a batch-innermost theta), each cut from storage filled with NaN so a read outside
 * the view cannot pass as a neighbour. Caller-provided outputs arrive in the same layouts over storage filled with a
 * sentinel, and every element outside the output view must still hold it. Every mode (bilinear, nearest, bicubic;
 * 3-D maps mode 2 to trilinear as native does), padding (zeros, border, reflection) and alignCorners runs, 2-D and
 * 3-D, in FLOAT, DOUBLE, HALF and BFLOAT16. The arithmetic is unchanged for dense operands, so the comparison has no
 * tolerance.
 */
class GridSampleViewNativeGoldenTest {
    private static final DataType[] FLOATS = {DataType.FLOAT, DataType.DOUBLE, DataType.HALF, DataType.BFLOAT16};
    private static final double OUTPUT_FILL = 4096.0;

    private static final Layout C = Layout.CONTIGUOUS;
    private static final Layout P = Layout.PERMUTED;
    private static final Layout S = Layout.STRIDED;
    private static final Layout O = Layout.OFFSET;
    private static final Layout M = Layout.CHANNELS_MOVED;

    /** grid_sample (input, grid, output): each layout alone on each operand, then mixed. */
    private static final Layout[][] GRID_SAMPLE_LAYOUTS = {
            {P, C, C}, {S, C, C}, {O, C, C}, {M, C, C},
            {C, P, C}, {C, S, C}, {C, O, C}, {C, M, C},
            {C, C, P}, {C, C, S}, {C, C, O}, {C, C, M},
            {M, M, S}, {P, S, O}, {O, O, M}};

    /** affine_grid (theta, output). */
    private static final Layout[][] AFFINE_GRID_LAYOUTS = {
            {P, C}, {S, C}, {O, C}, {M, C},
            {C, P}, {C, S}, {C, O}, {C, M},
            {P, S}, {O, O}, {M, M}};

    static Stream<Arguments> gridSampleCases() {
        final List<Arguments> cases = new ArrayList<>();
        for (int rank : new int[] {4, 5})
            for (DataType dtype : FLOATS)
                for (Layout[] layouts : GRID_SAMPLE_LAYOUTS)
                    cases.add(Arguments.of(rank, dtype, layouts[0], layouts[1], layouts[2]));
        return cases.stream();
    }

    static Stream<Arguments> affineGridCases() {
        final List<Arguments> cases = new ArrayList<>();
        for (int spatial : new int[] {2, 3})
            for (DataType dtype : FLOATS)
                for (Layout[] layouts : AFFINE_GRID_LAYOUTS)
                    cases.add(Arguments.of(spatial, dtype, layouts[0], layouts[1]));
        return cases.stream();
    }

    @ParameterizedTest(name = "grid_sample/rank={0}/{1}/input={2}/grid={3}/output={4}")
    @MethodSource("gridSampleCases")
    void gridSampleViewsMatchDenseNativeBitForBit(int rank, DataType dtype, Layout inputLayout, Layout gridLayout,
                                                  Layout outputLayout) {
        // Non-square extents everywhere, so a swapped axis cannot hide.
        final long[] inputShape = rank == 4 ? new long[] {2, 3, 4, 5} : new long[] {2, 3, 3, 4, 5};
        final long[] gridShape = rank == 4 ? new long[] {2, 3, 4, 2} : new long[] {2, 2, 3, 4, 3};
        final long[] outputShape = rank == 4 ? new long[] {2, 3, 3, 4} : new long[] {2, 3, 2, 3, 4};
        final String layouts = "rank=" + rank + "/" + dtype + "/input=" + inputLayout + "/grid=" + gridLayout
                + "/output=" + outputLayout;

        final Operand input = operand(sampleValues(length(inputShape), 0), dtype, inputLayout, inputShape, Double.NaN,
                1, rank - 1);
        final Operand grid = operand(gridValues(length(gridShape), 5), dtype, gridLayout, gridShape, Double.NaN,
                rank - 1, 1);
        requireLayout(input, inputLayout, layouts + " input");
        requireLayout(grid, gridLayout, layouts + " grid");
        final INDArray denseInput = input.view.dup('c');
        final INDArray denseGrid = grid.view.dup('c');
        // Every logical element was assigned: no sentinel survives inside a view.
        assertFalse(denseInput.isNaN().any(), layouts + ": the input view holds a sentinel");
        assertFalse(denseGrid.isNaN().any(), layouts + ": the grid view holds a sentinel");

        for (int mode = 0; mode < 3; ++mode)
            for (int padding = 0; padding < 3; ++padding)
                for (int align = 0; align < 2; ++align) {
                    final long[] iArgs = {mode, padding, align};
                    final String context = "grid_sample/" + layouts + "/mode=" + mode + "/padding=" + padding
                            + "/align=" + align;
                    final INDArray expected = Nd4j.create(dtype, outputShape);
                    execNative("grid_sample", new INDArray[] {denseInput, denseGrid}, iArgs, expected);
                    assertFalse(expected.isNaN().any(), context + ": the dense reference read a sentinel");

                    final Operand output = operand(null, dtype, outputLayout, outputShape, OUTPUT_FILL, 1, rank - 1);
                    requireLayout(output, outputLayout, context + " output");
                    execNative("grid_sample", new INDArray[] {input.view, grid.view}, iArgs, output.view);
                    KernelCatalogComparison.assertBitExact(context + ": views vs dense native", expected,
                            output.view.dup('c'));
                    assertUntouchedOutside(output, OUTPUT_FILL, context);
                }
    }

    @ParameterizedTest(name = "affine_grid/spatial={0}/{1}/theta={2}/output={3}")
    @MethodSource("affineGridCases")
    void affineGridViewsMatchDenseNativeBitForBit(int spatial, DataType dtype, Layout thetaLayout,
                                                  Layout outputLayout) {
        final long[] thetaShape = {2, spatial, spatial + 1};
        final int[] size = spatial == 2 ? new int[] {2, 1, 3, 5} : new int[] {2, 1, 2, 3, 5};
        final long[] outputShape = spatial == 2 ? new long[] {2, 3, 5, 2} : new long[] {2, 2, 3, 5, 3};
        final int outputRank = outputShape.length;
        final String layouts = "spatial=" + spatial + "/" + dtype + "/theta=" + thetaLayout + "/output="
                + outputLayout;

        // CHANNELS_MOVED theta stores the batch innermost.
        final Operand theta = operand(thetaValues(length(thetaShape)), dtype, thetaLayout, thetaShape, Double.NaN, 0,
                2);
        requireLayout(theta, thetaLayout, layouts + " theta");
        final INDArray denseTheta = theta.view.dup('c');
        assertFalse(denseTheta.isNaN().any(), layouts + ": the theta view holds a sentinel");
        final INDArray sizeArray = Nd4j.createFromArray(size);

        for (int align = 0; align < 2; ++align) {
            final long[] iArgs = {align};
            final String context = "affine_grid/" + layouts + "/align=" + align;
            final INDArray expected = Nd4j.create(dtype, outputShape);
            execNative("affine_grid", new INDArray[] {denseTheta, sizeArray}, iArgs, expected);
            assertFalse(expected.isNaN().any(), context + ": the dense reference read a sentinel");

            // CHANNELS_MOVED output stores the coordinate component at axis 1.
            final Operand output = operand(null, dtype, outputLayout, outputShape, OUTPUT_FILL, outputRank - 1, 1);
            requireLayout(output, outputLayout, context + " output");
            execNative("affine_grid", new INDArray[] {theta.view, sizeArray}, iArgs, output.view);
            KernelCatalogComparison.assertBitExact(context + ": views vs dense native", expected,
                    output.view.dup('c'));
            assertUntouchedOutside(output, OUTPUT_FILL, context);
        }
    }
}
