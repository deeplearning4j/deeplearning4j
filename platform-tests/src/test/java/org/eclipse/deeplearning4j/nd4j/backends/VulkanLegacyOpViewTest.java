/* ******************************************************************************
 * This program and the accompanying materials are made available under the
 * terms of the Apache License, Version 2.0 which is available at
 * https://www.apache.org/licenses/LICENSE-2.0.
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/
package org.eclipse.deeplearning4j.nd4j.backends;

import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.junit.jupiter.api.function.Executable;
import org.junit.jupiter.api.parallel.Isolated;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.buffer.HybridDataBuffer;
import org.nd4j.linalg.api.device.DeviceDescriptor;
import org.nd4j.linalg.api.device.DeviceType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.CustomOp;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.api.ops.Op;
import org.nd4j.linalg.api.ops.executioner.OpExecutioner;
import org.nd4j.linalg.api.ops.impl.reduce.bool.All;
import org.nd4j.linalg.api.ops.impl.reduce.bool.Any;
import org.nd4j.linalg.api.ops.impl.reduce.floating.Mean;
import org.nd4j.linalg.api.ops.impl.reduce.longer.CountNonZero;
import org.nd4j.linalg.api.ops.impl.reduce.longer.MatchCondition;
import org.nd4j.linalg.api.ops.impl.reduce.same.Max;
import org.nd4j.linalg.api.ops.impl.reduce.same.Sum;
import org.nd4j.linalg.api.ops.impl.reduce3.CosineSimilarity;
import org.nd4j.linalg.api.ops.impl.reduce3.EqualsWithEps;
import org.nd4j.linalg.api.ops.impl.reduce3.EuclideanDistance;
import org.nd4j.linalg.api.ops.impl.scalar.ReplaceNans;
import org.nd4j.linalg.api.ops.impl.scalar.ScalarAdd;
import org.nd4j.linalg.api.ops.impl.scalar.comparison.ScalarGreaterThan;
import org.nd4j.linalg.api.ops.impl.scatter.ScatterNd;
import org.nd4j.linalg.api.ops.impl.summarystats.Variance;
import org.nd4j.linalg.api.ops.impl.transforms.any.Assign;
import org.nd4j.linalg.api.ops.impl.transforms.bool.IsNaN;
import org.nd4j.linalg.api.ops.impl.transforms.bool.MatchConditionTransform;
import org.nd4j.linalg.api.ops.impl.transforms.floating.Sqrt;
import org.nd4j.linalg.api.ops.impl.transforms.pairwise.BinaryMinimalRelativeError;
import org.nd4j.linalg.api.ops.impl.transforms.pairwise.BinaryRelativeError;
import org.nd4j.linalg.api.ops.impl.transforms.pairwise.arithmetic.Axpy;
import org.nd4j.linalg.api.ops.impl.transforms.pairwise.bool.And;
import org.nd4j.linalg.api.ops.impl.transforms.pairwise.bool.Or;
import org.nd4j.linalg.api.ops.impl.transforms.pairwise.bool.Xor;
import org.nd4j.linalg.api.ops.impl.transforms.same.Negative;
import org.nd4j.linalg.api.ops.impl.transforms.strict.SetRange;
import org.nd4j.linalg.api.ops.impl.transforms.strict.Sin;
import org.nd4j.linalg.api.ops.random.impl.UniformDistribution;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.indexing.INDArrayIndex;
import org.nd4j.linalg.indexing.conditions.Condition;
import org.nd4j.linalg.indexing.conditions.Conditions;
import org.nd4j.nativeblas.NativeOps;
import org.nd4j.nativeblas.OpaqueNDArray;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.bytedeco.javacpp.Pointer;

import java.time.Duration;
import java.util.ArrayList;
import java.util.List;
import java.util.stream.Stream;
import java.util.function.BiFunction;
import java.util.function.DoubleBinaryOperator;
import java.util.function.DoubleUnaryOperator;
import java.util.function.IntConsumer;
import java.util.function.Supplier;

import static org.junit.jupiter.api.Assertions.*;
import static org.junit.jupiter.api.Assumptions.assumeTrue;
import static org.nd4j.linalg.indexing.NDArrayIndex.all;
import static org.nd4j.linalg.indexing.NDArrayIndex.interval;
import static org.nd4j.linalg.indexing.NDArrayIndex.point;

/**
 * Legacy-family ops on views of Vulkan arrays, held to the contract the CPU and CUDA backends keep: an op reads and
 * writes exactly the elements its operands' views address, whether the host or the device holds a parent's newest
 * values, and every other element of the parent keeps its value. scatter_nd zeroes the output it is given before
 * adding its updates (scatter_nd.cpp), so a view output holds only the scattered values while the rest of its parent
 * is untouched. Covers the scalar, transform, pairwise, reduction,
 * summary-statistics, reduce3, index-reduction, broadcast and random families, a custom op and scatter_nd, with
 * offset, strided and rank-0 views as inputs and outputs and whole arrays as controls. Includes ops whose kernels
 * read extra arguments: Axpy's scale, And/Or/Xor's comparand (both the default zero and an explicit nonzero value),
 * CosineSimilarity's and EqualsWithEps's reduce3 accumulator seeds and (for EqualsWithEps) its epsilon threshold,
 * BinaryMinimalRelativeError's two thresholds, SetRange's bounds, and MatchCondition's {compare, eps, mode} in its
 * transform, pairwise and count-reduction forms across all sixteen modes, each checked against the CPU formula.
 * On this backend the index reductions, the broadcasts and reduce3 without extra arguments are reachable only
 * through NativeOps, so those tests call it directly. Each test runs every case on every device, then fails with
 * the list of failed cases.
 */
@Tag(TagNames.VULKAN)
@Isolated("Changes the native thread device")
public class VulkanLegacyOpViewTest {

    /** Row-driven legacy entry points against an independent CPU reference.
     * Integer-valued inputs are exact in HALF/FLOAT/DOUBLE: this isolates
     * native reduction rounding, ties, traversal order and scalar marshalling.
     */
    static Stream<Arguments> rowDrivenReductionCases() {
        List<Arguments> cases = new ArrayList<>();
        for (DataType dtype : new DataType[]{DataType.FLOAT, DataType.DOUBLE, DataType.HALF}) {
            for (String layout : new String[]{"C", "F", "strided"}) {
                for (int axis : new int[]{-1, 0, 1}) {
                    cases.add(Arguments.of(dtype, layout, axis));
                }
            }
        }
        return cases.stream();
    }

    @ParameterizedTest(name = "row-driven {0} {1} axis={2}")
    @MethodSource("rowDrivenReductionCases")
    void rowDrivenLegacyReductionParity(DataType dtype, String layout, int axis) {
        run(() -> forEachDevice(device -> {
            // Duplicated extremes, duplicated absolute extremes, opposite
            // signs, zero, and positive matches in both rows.
            double[] host = {-4, 3, -4, 2, 3, -1, 2, 1, -2, 1, -2, 0, 5, 5};
            INDArray dense = Nd4j.createFromArray(host).reshape('c', 2, 7).castTo(dtype);
            INDArray x;
            if (layout.equals("strided")) {
                INDArray backing = Nd4j.zeros(dtype, 2, 14);
                for (int r = 0; r < 2; r++) {
                    for (int c = 0; c < 7; c++) {
                        backing.putScalar(new long[]{r, c * 2L}, host[r * 7 + c]);
                    }
                }
                x = backing.get(all(), interval(0, 2, 14));
                assertTrue(x.isView(), "must retain the non-contiguous input");
            } else {
                x = dense.dup(layout.equals("F") ? 'f' : 'c');
            }
            long[] axes = axis < 0 ? new long[0] : new long[]{axis};
            int rows = axis < 0 ? 1 : axis == 0 ? 7 : 2;
            String label = dtype + " " + layout + " axis=" + axis + " device=" + device;
            for (int opNum = 0; opNum < 6; opNum++) {
                // FirstIndex/LastIndex must use the same invocation scalars,
                // with first/last position selection, never an extreme fold.
                for (double threshold : opNum >= 4 ? new double[]{2, 100} : new double[]{2}) {
                    double[] params = opNum < 4 ? null : new double[]{threshold, 0.0, 3.0};
                    INDArray z = axis < 0 ? Nd4j.scalar(DataType.LONG, 0)
                            : Nd4j.create(DataType.LONG, rows);
                    indexReduce(opNum, params, x, z, axes);
                    for (int r = 0; r < rows; r++) {
                        long expected = rowDrivenIndexReference(host, axis, r, opNum, threshold);
                        assertEquals(expected, z.getLong(r), label + " index op=" + opNum
                                + " threshold=" + threshold + " row=" + r);
                    }
                }
            }
            // ASum is REDUCE_SAME:4. AMean/Norm1/Norm2/NormMax/
            // NormFrobenius/SquaredNorm are REDUCE_FLOAT:1,2,3,4,5,7.
            for (int family : new int[]{0, 1}) {
                int[] opsToRun = family == 0 ? new int[]{4} : new int[]{1, 2, 3, 4, 5, 7};
                for (int opNum : opsToRun) {
                    INDArray z = axis < 0 ? Nd4j.scalar(dtype, 0) : Nd4j.create(dtype, rows);
                    rowDrivenValueReduce(family == 0, opNum, x, z, axes);
                    for (int r = 0; r < rows; r++) {
                        double expected = rowDrivenValueReference(host, axis, r, family == 0, opNum);
                        double tolerance = dtype == DataType.HALF ? 0.003 * Math.max(1.0, Math.abs(expected))
                                : dtype == DataType.DOUBLE ? 2e-12 * Math.max(1.0, Math.abs(expected))
                                : 2e-6 * Math.max(1.0, Math.abs(expected));
                        assertEquals(expected, z.getDouble(r), tolerance,
                                label + " family=" + family + " op=" + opNum + " row=" + r);
                    }
                }
            }
        }));
    }

    private static int rowDrivenLength(int axis) {
        return axis < 0 ? 14 : axis == 0 ? 2 : 7;
    }

    private static int rowDrivenOffset(int axis, int row, int k) {
        return axis < 0 ? k : axis == 0 ? k * 7 + row : row * 7 + k;
    }

    private static long rowDrivenIndexReference(double[] data, int axis, int row,
                                                int opNum, double threshold) {
        long selected = -1;
        double best = opNum == 1 || opNum == 3 ? Double.POSITIVE_INFINITY : Double.NEGATIVE_INFINITY;
        for (int k = 0; k < rowDrivenLength(axis); k++) {
            double v = data[rowDrivenOffset(axis, row, k)];
            if (opNum >= 4) {
                if (v > threshold && (selected < 0 || opNum == 5)) selected = k;
            } else {
                double compared = opNum >= 2 ? Math.abs(v) : v;
                boolean better = opNum == 1 || opNum == 3 ? compared < best : compared > best;
                if (better) {
                    best = compared;
                    selected = k;
                }
            }
        }
        return selected;
    }

    private static double rowDrivenValueReference(double[] data, int axis, int row,
                                                   boolean same, int opNum) {
        double absolute = 0.0;
        double squares = 0.0;
        double max = 0.0;
        for (int k = 0; k < rowDrivenLength(axis); k++) {
            double v = data[rowDrivenOffset(axis, row, k)];
            absolute += Math.abs(v);
            squares += v * v;
            max = Math.max(max, Math.abs(v));
        }
        if (same || opNum == 2) return absolute;
        if (opNum == 1) return absolute / rowDrivenLength(axis);
        if (opNum == 4) return max;
        if (opNum == 7) return squares;
        return Math.sqrt(squares);
    }

    private void rowDrivenValueReduce(boolean same, int opNum, INDArray x, INDArray z,
                                      long[] dimensions) {
        ops.clearLastError();
        try (OpaqueNDArray xo = OpaqueNDArray.fromINDArrayUncached(x);
             OpaqueNDArray zo = OpaqueNDArray.fromINDArrayUncached(z)) {
            if (dimensions.length == 0) {
                if (same) ops.execReduceSame(null, opNum, xo, null, zo);
                else ops.execReduceFloat(null, opNum, xo, null, zo);
            } else {
                try (OpaqueNDArray d = OpaqueNDArray.fromINDArrayUncached(Nd4j.createFromArray(dimensions))) {
                    if (same) ops.execReduceSame2(null, opNum, xo, null, zo, d);
                    else ops.execReduceFloat2(null, opNum, xo, null, zo, d);
                }
            }
            assertNoNativeError("row-driven reduction");
        }
    }

    private static final int ROWS = 4;
    private static final int COLUMNS = 8;
    // Legacy op numbers from legacy_ops.h, for the families only NativeOps reaches.
    private static final int BROADCAST_ADD = 0;
    private static final int BROADCAST_BOOL_GREATER_THAN = 1;
    private static final int INDEX_MAX = 0;
    private static final int INDEX_MIN = 1;
    private static final int FIRST_INDEX = 4;
    private static final int LAST_INDEX = 5;
    private static final int REDUCE3_EUCLIDEAN = 1;
    private static final double EXACT = 0;
    private static final double TOLERANCE = 1e-5;
    /** MatchCondition inputs: both signs, zero, a value equal to a comparand, NaN and both infinities. */
    private static final float[] MATCH_VALUES =
            {-4f, -1f, 0f, 2.5f, 3f, Float.NaN, Float.POSITIVE_INFINITY, Float.NEGATIVE_INFINITY};
    private static final Duration TIMEOUT = Duration.ofMinutes(10);

    private static final Grid VALUES = (r, c) -> 1 + COLUMNS * r + c;
    private static final Grid OTHER = (r, c) -> 100 + 3 * (COLUMNS * r + c);
    private static final Grid BACKGROUND = (r, c) -> -1 - COLUMNS * r - c;
    private static final Grid SMALL = (r, c) -> (COLUMNS * r + c) / 16.0 - 1;
    private static final Grid FLAGS = (r, c) -> (r + c) % 2;
    private static final Grid SPARSE = (r, c) -> r == 2 || (r == 1 && c % 3 == 0) ? 0 : 1 + COLUMNS * r + c;
    private static final Grid SPARSE_OTHER = (r, c) -> c % 2 == 1 ? 0 : 2 + r + c;
    // Cycle through 0, 1 and 2 on both operands, so a nonzero comparand (2) matches on each side
    // independently and the And/Or/Xor formulas' `!= comparand` tests see both outcomes.
    private static final Grid COMPARAND_X = (r, c) -> (r + c) % 3;
    private static final Grid COMPARAND_Y = (r, c) -> (r + 2 * c) % 3;
    private static final Grid WITH_NANS = (r, c) -> (r + c) % 3 == 0 ? Double.NaN : 1 + COLUMNS * r + c;
    // Distinct values, so a maximum or minimum has one index.
    private static final Grid SCRAMBLED = (r, c) -> ((COLUMNS * r + c) * 13) % (ROWS * COLUMNS);
    // What the device copy holds under Newest.HOST_OVER_DEVICE.
    private static final Grid STALE = (r, c) -> 1000 + COLUMNS * r + c;

    private static final Selection WHOLE = new Selection("whole matrix", range(0, ROWS, 1), range(0, COLUMNS, 1),
            new long[]{ROWS, COLUMNS}, () -> all(), () -> all());
    private static final Selection CELL = new Selection("cell (3, 7)", new int[]{3}, new int[]{7}, new long[0],
            () -> point(3), () -> point(7));
    // An input view and an output view of the same shape at different offsets.
    private static final Selection[][] VIEW_PAIRS = {
            {new Selection("row 1", new int[]{1}, range(0, COLUMNS, 1), new long[]{COLUMNS},
                    () -> point(1), () -> all()),
             new Selection("row 2", new int[]{2}, range(0, COLUMNS, 1), new long[]{COLUMNS},
                    () -> point(2), () -> all())},
            {new Selection("column 3", range(0, ROWS, 1), new int[]{3}, new long[]{ROWS},
                    () -> all(), () -> point(3)),
             new Selection("column 5", range(0, ROWS, 1), new int[]{5}, new long[]{ROWS},
                    () -> all(), () -> point(5))},
            {new Selection("rows 1-2 x columns 2-5", range(1, 3, 1), range(2, 6, 1), new long[]{2, 4},
                    () -> interval(1, 3), () -> interval(2, 6)),
             new Selection("rows 2-3 x columns 0-3", range(2, 4, 1), range(0, 4, 1), new long[]{2, 4},
                    () -> interval(2, 4), () -> interval(0, 4))},
            {new Selection("even columns", range(0, ROWS, 1), range(0, COLUMNS, 2), new long[]{ROWS, COLUMNS / 2},
                    () -> all(), () -> interval(0, 2, COLUMNS)),
             new Selection("odd columns", range(0, ROWS, 1), range(1, COLUMNS, 2), new long[]{ROWS, COLUMNS / 2},
                    () -> all(), () -> interval(1, 2, COLUMNS))},
    };

    private NativeOps ops;
    private final List<String> failures = new ArrayList<>();
    private int cases;

    /** Cell values of a ROWS x COLUMNS matrix. */
    @FunctionalInterface
    private interface Grid {
        double at(int row, int column);
    }

    /** Where a matrix's newest values are when the op under test runs. */
    private enum Newest {
        /** Written cell by cell on the host after the array was created. */
        HOST,
        /** Written by an op, so only the device copy is current. */
        DEVICE,
        /** Written by an op and then cell by cell on the host, so the device copy is stale. */
        HOST_OVER_DEVICE
    }

    /** Cells of the matrix a view selects, in the view's C order, and the indices that select them. */
    private static final class Selection {
        final String name;
        final int[] rows;
        final int[] columns;
        final long[] shape;
        final Supplier<INDArrayIndex> rowIndex;
        final Supplier<INDArrayIndex> columnIndex;

        Selection(String name, int[] rows, int[] columns, long[] shape, Supplier<INDArrayIndex> rowIndex,
                  Supplier<INDArrayIndex> columnIndex) {
            this.name = name;
            this.rows = rows;
            this.columns = columns;
            this.shape = shape;
            this.rowIndex = rowIndex;
            this.columnIndex = columnIndex;
        }

        /** This selection of {@code matrix}: the matrix itself for the whole matrix, otherwise a view. */
        INDArray of(INDArray matrix) {
            if (this == WHOLE) {
                return matrix;
            }
            // NDArrayIndex instances are stateful, so every view gets new ones.
            INDArray view = matrix.get(rowIndex.get(), columnIndex.get());
            assertTrue(view.isView(), name + " is a view");
            assertArrayEquals(shape, view.shape(), name + " shape");
            return view;
        }

        /** Row {@code row} of the matrix, restricted to this selection's columns. */
        Selection row(int row) {
            return new Selection("row " + row + " of the " + name + " columns", new int[]{row}, columns,
                    new long[]{columns.length}, () -> point(row), columnIndex);
        }

        int length() {
            return rows.length * columns.length;
        }

        int rowOf(int k) {
            return rows[k / columns.length];
        }

        int columnOf(int k) {
            return columns[k % columns.length];
        }

        /** The view position of a matrix cell, or -1 when the view does not include it. */
        int indexOf(int row, int column) {
            for (int k = 0; k < length(); k++) {
                if (rowOf(k) == row && columnOf(k) == column) {
                    return k;
                }
            }
            return -1;
        }
    }

    /** An elementwise op with one input, and what it computes from one input value. */
    private static final class Unary {
        final String name;
        final DataType output;
        final Grid source;
        final BiFunction<INDArray, INDArray, Op> create;
        final DoubleUnaryOperator expected;
        final double tolerance;

        Unary(String name, DataType output, Grid source, BiFunction<INDArray, INDArray, Op> create,
              DoubleUnaryOperator expected, double tolerance) {
            this.name = name;
            this.output = output;
            this.source = source;
            this.create = create;
            this.expected = expected;
            this.tolerance = tolerance;
        }
    }

    @FunctionalInterface
    private interface BinaryOp {
        Op create(INDArray x, INDArray y, INDArray z);
    }

    /** An elementwise op with two inputs, and what it computes from one pair of input values. */
    private static final class Binary {
        final String name;
        final DataType output;
        final Grid x;
        final Grid y;
        final BinaryOp create;
        final DoubleBinaryOperator expected;

        Binary(String name, DataType output, Grid x, Grid y, BinaryOp create, DoubleBinaryOperator expected) {
            this.name = name;
            this.output = output;
            this.x = x;
            this.y = y;
            this.create = create;
            this.expected = expected;
        }
    }

    @FunctionalInterface
    private interface ReductionOp {
        Op create(INDArray x, INDArray y, INDArray z, long[] dimensions);
    }

    @FunctionalInterface
    private interface Reducer {
        double reduce(double[] x, double[] y);
    }

    /** A reduction, and what it computes from the x (and for reduce3 the y) values of one reduced run. */
    private static final class Reduction {
        final String name;
        final DataType output;
        final Grid x;
        final Grid y;
        final ReductionOp create;
        final Reducer expected;
        final double tolerance;

        Reduction(String name, DataType output, Grid x, Grid y, ReductionOp create, Reducer expected,
                  double tolerance) {
            this.name = name;
            this.output = output;
            this.x = x;
            this.y = y;
            this.create = create;
            this.expected = expected;
            this.tolerance = tolerance;
        }
    }

    @BeforeEach
    void setUp() {
        assumeTrue(Nd4j.getExecutioner().type() == OpExecutioner.ExecutionerType.VULKAN, "Needs the Vulkan backend");
        ops = Nd4j.getNativeOps();
        assumeTrue(ops.getAvailableDevices() >= 1, "Needs a Vulkan device");
    }

    @Test
    void elementwiseOpsOnViews() {
        Unary[] unaries = {
                new Unary("ScalarAdd 0.5", DataType.FLOAT, VALUES, (x, z) -> new ScalarAdd(x, null, z, 0.5),
                        v -> v + 0.5, EXACT),
                new Unary("ScalarGreaterThan 12", DataType.BOOL, VALUES, (x, z) -> new ScalarGreaterThan(x, z, 12),
                        v -> v > 12 ? 1 : 0, EXACT),
                new Unary("Negative", DataType.FLOAT, VALUES, (x, z) -> new Negative(x, z), v -> -v, EXACT),
                new Unary("Sqrt", DataType.FLOAT, VALUES, (x, z) -> new Sqrt(x, z), Math::sqrt, TOLERANCE),
                new Unary("Sin", DataType.FLOAT, SMALL, (x, z) -> new Sin(x, z), Math::sin, 1e-3),
                new Unary("IsNaN", DataType.BOOL, WITH_NANS, (x, z) -> new IsNaN(x, z),
                        v -> Double.isNaN(v) ? 1 : 0, EXACT),
                new Unary("Assign", DataType.FLOAT, VALUES, (x, z) -> new Assign(x, z), v -> v, EXACT),
        };
        run(() -> forEachDevice(device -> {
            for (Unary op : unaries) {
                for (Newest newest : Newest.values()) {
                    for (Selection[] pair : pairs()) {
                        Selection in = pair[0];
                        Selection out = pair[1];
                        String name = "device " + device + ", " + op.name + ", " + newest + ": ";
                        if (op.output == DataType.FLOAT) {
                            check(name + in.name + " in place", () -> {
                                INDArray matrix = matrix(DataType.FLOAT, op.source, newest, device);
                                INDArray view = in.of(matrix);
                                exec(op.create.apply(view, view));
                                assertMatrix("matrix", matrix, op.source, DataType.FLOAT, in, expected(op, in),
                                        op.tolerance);
                            });
                        }
                        check(name + in.name + " to " + out.name, () -> {
                            INDArray inputs = matrix(DataType.FLOAT, op.source, newest, device);
                            Grid background = background(op.output);
                            INDArray outputs = matrix(op.output, background, newest, device);
                            exec(op.create.apply(in.of(inputs), out.of(outputs)));
                            assertMatrix("output matrix", outputs, background, op.output, out, expected(op, in),
                                    op.tolerance);
                            assertUnchanged("input matrix", inputs, op.source, DataType.FLOAT);
                        });
                        if (in == WHOLE) {
                            continue;
                        }
                        check(name + "new array to " + out.name, () -> {
                            Grid background = background(op.output);
                            INDArray outputs = matrix(op.output, background, newest, device);
                            exec(op.create.apply(fresh(DataType.FLOAT, in, op.source), out.of(outputs)));
                            assertMatrix("output matrix", outputs, background, op.output, out, expected(op, in),
                                    op.tolerance);
                        });
                        check(name + in.name + " to a new array", () -> {
                            INDArray inputs = matrix(DataType.FLOAT, op.source, newest, device);
                            INDArray result = Nd4j.create(op.output, in.shape);
                            exec(op.create.apply(in.of(inputs), result));
                            assertValues("result", result, expected(op, in), op.tolerance);
                            assertUnchanged("input matrix", inputs, op.source, DataType.FLOAT);
                        });
                    }
                }
            }
        }));
    }

    /**
     * Axpy's kernel reads its scale and And/Or/Xor read their comparand from the op's extra arguments. The
     * "And"/"Or"/"Xor" cases below use the default (zero) comparand; the " 2" cases pass a nonzero comparand
     * explicitly, so the Vulkan lowering's runtime comparison against the comparand (not a hardcoded zero) is
     * exercised, with expected values computed independently here, not through another backend.
     */
    @Test
    void pairwiseOpsOnViews() {
        Binary[] binaries = {
                new Binary("Axpy 2", DataType.FLOAT, VALUES, OTHER, (x, y, z) -> new Axpy(x, y, z, 2.0),
                        (a, b) -> 2 * a + b),
                new Binary("And", DataType.BOOL, SPARSE, SPARSE_OTHER, (x, y, z) -> new And(x, y, z),
                        (a, b) -> a != 0 && b != 0 ? 1 : 0),
                new Binary("And 2", DataType.BOOL, COMPARAND_X, COMPARAND_Y, (x, y, z) -> new And(x, y, z, 2.0),
                        (a, b) -> a != 2 && b != 2 ? 1 : 0),
                new Binary("Or 2", DataType.BOOL, COMPARAND_X, COMPARAND_Y, (x, y, z) -> new Or(x, y, z, 2.0),
                        (a, b) -> a != 2 || b != 2 ? 1 : 0),
                new Binary("Xor 2", DataType.BOOL, COMPARAND_X, COMPARAND_Y, (x, y, z) -> new Xor(x, y, z, 2.0),
                        (a, b) -> (a != 2) != (b != 2) ? 1 : 0),
        };
        run(() -> forEachDevice(device -> {
            for (Binary op : binaries) {
                for (Newest newest : Newest.values()) {
                    for (Selection[] pair : pairs()) {
                        Selection in = pair[0];
                        Selection out = pair[1];
                        String name = "device " + device + ", " + op.name + ", " + newest + ": ";
                        if (op.output == DataType.FLOAT) {
                            check(name + in.name + " and " + out.name + " into the first", () -> {
                                INDArray xs = matrix(DataType.FLOAT, op.x, newest, device);
                                INDArray ys = matrix(DataType.FLOAT, op.y, newest, device);
                                INDArray view = in.of(xs);
                                exec(op.create.create(view, out.of(ys), view));
                                assertMatrix("x matrix", xs, op.x, DataType.FLOAT, in, expected(op, in, out),
                                        EXACT);
                                assertUnchanged("y matrix", ys, op.y, DataType.FLOAT);
                            });
                        }
                        check(name + in.name + " and " + out.name + " to " + out.name, () -> {
                            INDArray xs = matrix(DataType.FLOAT, op.x, newest, device);
                            INDArray ys = matrix(DataType.FLOAT, op.y, newest, device);
                            Grid background = background(op.output);
                            INDArray zs = matrix(op.output, background, newest, device);
                            exec(op.create.create(in.of(xs), out.of(ys), out.of(zs)));
                            assertMatrix("output matrix", zs, background, op.output, out, expected(op, in, out),
                                    EXACT);
                            assertUnchanged("x matrix", xs, op.x, DataType.FLOAT);
                            assertUnchanged("y matrix", ys, op.y, DataType.FLOAT);
                        });
                        if (in == WHOLE) {
                            continue;
                        }
                        check(name + "new arrays to " + out.name, () -> {
                            Grid background = background(op.output);
                            INDArray zs = matrix(op.output, background, newest, device);
                            exec(op.create.create(fresh(DataType.FLOAT, in, op.x), fresh(DataType.FLOAT, out, op.y),
                                    out.of(zs)));
                            assertMatrix("output matrix", zs, background, op.output, out, expected(op, in, out),
                                    EXACT);
                        });
                        check(name + in.name + " and " + out.name + " to a new array", () -> {
                            INDArray xs = matrix(DataType.FLOAT, op.x, newest, device);
                            INDArray ys = matrix(DataType.FLOAT, op.y, newest, device);
                            INDArray result = Nd4j.create(op.output, in.shape);
                            exec(op.create.create(in.of(xs), out.of(ys), result));
                            assertValues("result", result, expected(op, in, out), EXACT);
                        });
                    }
                }
            }
        }));
    }

    /** All three operands are views of one buffer, at three different offsets. */
    @Test
    void axpyBetweenRowsOfOneMatrix() {
        Selection row0 = WHOLE.row(0);
        Selection row1 = WHOLE.row(1);
        Selection row2 = WHOLE.row(2);
        double[] expected = new double[COLUMNS];
        for (int c = 0; c < COLUMNS; c++) {
            expected[c] = 2 * VALUES.at(0, c) + VALUES.at(1, c);
        }
        run(() -> forEachDevice(device -> {
            for (Newest newest : Newest.values()) {
                check("device " + device + ", " + newest, () -> {
                    INDArray matrix = matrix(DataType.FLOAT, VALUES, newest, device);
                    exec(new Axpy(row0.of(matrix), row1.of(matrix), row2.of(matrix), 2.0));
                    assertMatrix("matrix", matrix, VALUES, DataType.FLOAT, row2, expected, EXACT);
                });
            }
        }));
    }

    /**
     * BinaryMinimalRelativeError (pairwise opNum 26, BinaryMinimumAbsoluteRelativeError) is 1 where the relative
     * error exceeds the relative threshold and the absolute difference is at least the absolute threshold, else 0.
     * The pairs straddle both thresholds, so a kernel that drops either threshold or swaps them gets some wrong.
     */
    @Test
    void pairwiseRelativeErrorReadsBothThresholds() {
        float[] xs = {1f, 2f, 5f, 8f, 100f, 0f};
        float[] ys = {1.5f, 2f, 1f, 3f, 105f, 0f};
        float relative = 0.1f;
        float absolute = 0.6f;
        double[] expected = new double[xs.length];
        for (int i = 0; i < xs.length; i++) {
            float difference = Math.abs(xs[i] - ys[i]);
            float error = xs[i] == 0f && ys[i] == 0f ? 0f : difference / (Math.abs(xs[i]) + Math.abs(ys[i]));
            expected[i] = error > relative && !(difference < absolute) ? 1 : 0;
        }
        run(() -> forEachDevice(device -> {
            check("device " + device, () -> {
                INDArray z = Nd4j.create(DataType.FLOAT, xs.length);
                exec(new BinaryMinimalRelativeError(Nd4j.createFromArray(xs), Nd4j.createFromArray(ys), z,
                        relative, absolute));
                assertValues("result", z, expected, EXACT);
            });
        }));
    }

    /**
     * ReplaceNans (scalar opNum 37, as used by standardize and the pow backprop) replaces only NaN elements with the
     * scalar and keeps every other value, including infinities; a plain assign would overwrite them all.
     */
    @Test
    void scalarReplaceNansKeepsNonNanValues() {
        float[] xs = {-4f, Float.NaN, 0f, 2.5f, Float.NaN, Float.POSITIVE_INFINITY};
        double[] expected = {-4, 7, 0, 2.5, 7, Double.POSITIVE_INFINITY};
        run(() -> forEachDevice(device -> {
            check("device " + device, () -> {
                INDArray z = Nd4j.create(DataType.FLOAT, xs.length);
                exec(new ReplaceNans(Nd4j.createFromArray(xs), z, 7));
                assertValues("result", z, expected, EXACT);
            });
        }));
    }

    /**
     * SetRange (opNum 25, TRANSFORM_STRICT) keeps an element inside [min, max] and maps one outside it to
     * {@code floor(x * (max - min)) + min} (ops.h; it is not a clamp). Bounds other than [0, 1], whose out-of-range
     * branch goes through a sigmoid instead, show both bounds reach the kernel.
     */
    @Test
    void transformStrictOpWithNonDefaultParams() {
        run(() -> forEachDevice(device -> {
            check("device " + device, () -> {
                INDArray x = Nd4j.createFromArray(new float[]{-5f, 2f, 7f, 15f});
                INDArray z = Nd4j.create(DataType.FLOAT, 4);
                exec(new SetRange(x, z, 0.0, 10.0));
                assertValues("result", z, new double[]{-50.0, 2.0, 7.0, 150.0}, EXACT);
            });
        }));
    }

    /**
     * MatchConditionTransform with one input is TRANSFORM_BOOL opNum 5 (MatchConditionBool), which reads
     * {compare, eps, mode} from its extra arguments. Every one of the sixteen modes runs over values that include
     * zero, NaN and both infinities, against the CPU formula.
     */
    @Test
    void transformBoolMatchConditionHonoursEveryMode() {
        float eps = 0.1f;
        run(() -> forEachDevice(device -> {
            for (Condition condition : everyConditionMode()) {
                int mode = condition.conditionType().index;
                check("device " + device + ", mode " + mode, () -> {
                    INDArray z = Nd4j.create(DataType.BOOL, MATCH_VALUES.length);
                    exec(new MatchConditionTransform(Nd4j.createFromArray(MATCH_VALUES), z, eps, condition));
                    double[] expected = new double[MATCH_VALUES.length];
                    for (int i = 0; i < expected.length; i++) {
                        expected[i] = matches(MATCH_VALUES[i], (float) condition.getValue(), eps, mode) ? 1 : 0;
                    }
                    assertValues("result", z, expected, EXACT);
                });
            }
        }));
    }

    /**
     * MatchConditionTransform with two inputs is PAIRWISE_BOOL opNum 5 (MatchCondition): y is the comparand and the
     * extra arguments are {eps, mode}.
     */
    @Test
    void pairwiseMatchConditionComparesAgainstSecondOperand() {
        float[] ys = {-4f, 0f, 1f, 2.5f, 2.95f, 1f, 1f, 0f};
        run(() -> forEachDevice(device -> {
            for (Condition condition : everyConditionMode()) {
                int mode = condition.conditionType().index;
                check("device " + device + ", mode " + mode, () -> {
                    INDArray z = Nd4j.create(DataType.BOOL, MATCH_VALUES.length);
                    exec(new MatchConditionTransform(Nd4j.createFromArray(MATCH_VALUES), Nd4j.createFromArray(ys),
                            z, condition));
                    double[] expected = new double[MATCH_VALUES.length];
                    for (int i = 0; i < expected.length; i++) {
                        expected[i] = matches(MATCH_VALUES[i], ys[i], (float) Nd4j.EPS_THRESHOLD, mode) ? 1 : 0;
                    }
                    assertValues("result", z, expected, EXACT);
                });
            }
        }));
    }

    /** The MatchCondition count reduction (REDUCE_LONG opNum 2) counts the elements meeting {compare, eps, mode}. */
    @Test
    void matchConditionCountHonoursEveryMode() {
        float compare = 2.5f;
        float eps = 0.6f;
        run(() -> forEachDevice(device -> {
            for (int mode = 0; mode < 16; mode++) {
                int m = mode;
                check("device " + device + ", mode " + mode, () -> {
                    MatchCondition op = new MatchCondition(Nd4j.createFromArray(MATCH_VALUES), compare, eps, m);
                    exec(op);
                    long expected = 0;
                    for (float value : MATCH_VALUES) {
                        expected += matches(value, compare, eps, m) ? 1 : 0;
                    }
                    assertValues("count", op.getZ(), new double[]{expected}, EXACT);
                });
            }
        }));
    }

    /** One condition for each of the seventeen MatchCondition modes, with finite comparands. */
    private static List<Condition> everyConditionMode() {
        List<Condition> conditions = List.of(Conditions.epsEquals(2.5), Conditions.epsNotEquals(2.5),
                Conditions.lessThan(0), Conditions.greaterThan(2), Conditions.lessThanOrEqual(0),
                Conditions.greaterThanOrEqual(3), Conditions.absLessThan(2), Conditions.absGreaterThan(2),
                Conditions.isInfinite(), Conditions.isNan(), Conditions.exactEquals(3), Conditions.notEquals(3),
                Conditions.absGreaterThanOrEqual(3), Conditions.absLessThanOrEqual(1), Conditions.isFinite(),
                Conditions.notFinite(), Conditions.absEquals(3));
        boolean[] seen = new boolean[17];
        for (Condition condition : conditions) {
            seen[condition.conditionType().index] = true;
        }
        for (int mode = 0; mode < seen.length; mode++) {
            assertTrue(seen[mode], "no condition covers mode " + mode);
        }
        return conditions;
    }

    /** ops.h MatchConditionBool's seventeen modes, computed in float as the FLOAT kernels compute them. */
    private static boolean matches(float d, float compare, float eps, int mode) {
        switch (mode) {
            case 0: return Math.abs(d - compare) <= eps;
            case 1: return Math.abs(d - compare) > eps;
            case 2: return d < compare;
            case 3: return d > compare;
            case 4: return d <= compare;
            case 5: return d >= compare;
            case 6: return Math.abs(d) < compare;
            case 7: return Math.abs(d) > compare;
            case 8: return Float.isInfinite(d);
            case 9: return Float.isNaN(d);
            case 10: return d == compare;
            case 11: return d != compare;
            case 12: return Math.abs(d) >= compare;
            case 13: return Math.abs(d) <= compare;
            case 14: return Float.isFinite(d);
            case 15: return !Float.isFinite(d);
            case 16: return Math.abs(d) == compare;
            default: throw new IllegalArgumentException("mode " + mode);
        }
    }

    /**
     * Reductions, summary statistics and reduce3 of views, into a new scalar or vector and into a rank-0 or row view.
     * reduce3 seeds its accumulators from the op's extra arguments; CosineSimilarity uses the same zero seeds as
     * EuclideanDistance, while the two EqualsWithEps cases pass a tight and a loose epsilon through the op's extra
     * arguments so that the tolerance the kernel actually reads changes the result from "not equal" to "equal"
     * across every VALUES/OTHER pair the grids produce, proving the eps value is genuinely carried through rather
     * than defaulted or dropped.
     */
    @Test
    void reductionsOfViews() {
        Reduction[] reductions = {
                new Reduction("Sum", DataType.FLOAT, VALUES, null, (x, y, z, d) -> new Sum(x, z, d),
                        (x, y) -> sum(x), TOLERANCE),
                new Reduction("Max", DataType.FLOAT, SCRAMBLED, null, (x, y, z, d) -> new Max(x, z, d),
                        (x, y) -> x[indexOf(x, true)], EXACT),
                new Reduction("Mean", DataType.FLOAT, VALUES, null, (x, y, z, d) -> new Mean(x, z, d),
                        (x, y) -> sum(x) / x.length, TOLERANCE),
                new Reduction("Any", DataType.BOOL, SPARSE, null, (x, y, z, d) -> new Any(x, z, d),
                        (x, y) -> nonZero(x) > 0 ? 1 : 0, EXACT),
                new Reduction("All", DataType.BOOL, SPARSE, null, (x, y, z, d) -> new All(x, z, d),
                        (x, y) -> nonZero(x) == x.length ? 1 : 0, EXACT),
                new Reduction("CountNonZero", DataType.LONG, SPARSE, null, (x, y, z, d) -> new CountNonZero(x, z, d),
                        (x, y) -> nonZero(x), EXACT),
                new Reduction("Variance", DataType.FLOAT, VALUES, null, (x, y, z, d) -> new Variance(x, z, true, d),
                        (x, y) -> variance(x), 1e-4),
                new Reduction("EuclideanDistance", DataType.FLOAT, VALUES, OTHER,
                        (x, y, z, d) -> new EuclideanDistance(x, y, z, d), VulkanLegacyOpViewTest::euclidean,
                        TOLERANCE),
                new Reduction("CosineSimilarity", DataType.FLOAT, VALUES, OTHER,
                        (x, y, z, d) -> new CosineSimilarity(x, y, z, d), VulkanLegacyOpViewTest::cosineSimilarity,
                        TOLERANCE),
                // VALUES and OTHER differ by at least 99 and at most 161 in every cell, so eps 1.0 never
                // tolerates the difference (always "not equal") and eps 200.0 always does (always "equal").
                // reduce3 results are floating point (BaseReduce3Op rejects a BOOL z): 1 when equal, else 0.
                new Reduction("EqualsWithEps tight", DataType.FLOAT, VALUES, OTHER,
                        (x, y, z, d) -> new EqualsWithEps(x, y, z, 1.0, d),
                        (x, y) -> allWithinEps(x, y, 1.0) ? 1 : 0, EXACT),
                new Reduction("EqualsWithEps loose", DataType.FLOAT, VALUES, OTHER,
                        (x, y, z, d) -> new EqualsWithEps(x, y, z, 200.0, d),
                        (x, y) -> allWithinEps(x, y, 200.0) ? 1 : 0, EXACT),
        };
        run(() -> forEachDevice(device -> {
            for (Reduction reduction : reductions) {
                for (Newest newest : Newest.values()) {
                    for (Selection[] pair : pairs()) {
                        Selection in = pair[0];
                        Selection yIn = pair[1];
                        for (long[] dimensions : dimensionsOf(in)) {
                            for (boolean intoView : new boolean[]{false, true}) {
                                check("device " + device + ", " + reduction.name + ", " + newest + ": "
                                        + in.name + describe(dimensions, intoView), () -> {
                                    INDArray xs = matrix(DataType.FLOAT, reduction.x, newest, device);
                                    INDArray ys = reduction.y == null ? null
                                            : matrix(DataType.FLOAT, reduction.y, newest, device);
                                    double[] expected = reduce(reduction, in, yIn, dimensions);
                                    INDArray y = ys == null ? null : yIn.of(ys);
                                    if (intoView) {
                                        Selection target = target(dimensions, expected.length);
                                        Grid background = background(reduction.output);
                                        INDArray targets = matrix(reduction.output, background, newest, device);
                                        exec(reduction.create.create(in.of(xs), y, target.of(targets), dimensions));
                                        assertMatrix("target matrix", targets, background, reduction.output, target,
                                                expected, reduction.tolerance);
                                    } else {
                                        INDArray result = newResult(reduction.output, dimensions, expected.length);
                                        exec(reduction.create.create(in.of(xs), y, result, dimensions));
                                        assertValues("result", result, expected, reduction.tolerance);
                                    }
                                    assertUnchanged("x matrix", xs, reduction.x, DataType.FLOAT);
                                });
                            }
                        }
                    }
                }
            }
        }));
    }

    @Test
    void putWhereLeavesTheComparisonOperandAlone() {
        float[] xs = {1f, 5f, 3f, 7f};
        float[] puts = {-1f, -2f, -3f, -4f};
        // Elements greater than 4 take the put value.
        double[] expected = {1, -2, 3, -4};
        run(() -> forEachDevice(device -> {
            check("device " + device + ", array comparand", () -> {
                INDArray comp = Nd4j.createFromArray(4f, 4f, 4f, 4f);
                INDArray result = Nd4j.createFromArray(xs).putWhere(comp, Nd4j.createFromArray(puts),
                        Conditions.greaterThan(0));
                assertValues("result", result, expected, EXACT);
                assertValues("comparand", comp, new double[]{4, 4, 4, 4}, EXACT);
            });
            check("device " + device + ", scalar comparand", () -> {
                INDArray result = Nd4j.createFromArray(xs).putWhere(4, Nd4j.createFromArray(puts),
                        Conditions.greaterThan(0));
                assertValues("result", result, expected, EXACT);
            });
        }));
    }

    @Test
    void binaryRelativeErrorFromSameDiffCarriesItsThreshold() {
        // ops.h BinaryRelativeError reads params[0] as the threshold on every path.
        SameDiff sd = SameDiff.create();
        SDVariable a = sd.var("a", Nd4j.createFromArray(1f, 2f));
        SDVariable b = sd.var("b", Nd4j.createFromArray(1f, 3f));
        assertArrayEquals(new Object[]{0.0}, new BinaryRelativeError(sd, a, b).extraArgs());
        assertArrayEquals(new Object[]{0.0}, new BinaryRelativeError(sd, a, b, false).extraArgs());
        assertArrayEquals(new Object[]{0.0}, new BinaryRelativeError().extraArgs());
    }

    @Test
    void conditionalIndexReductionsOfViewsThroughNativeOps() {
        // MatchConditionBool {compare, eps, mode} over SCRAMBLED (0..31): greater than 20, less than 5 (some runs have
        // none), greater than 1000 (no run has one). null is CPU's no-extraParams case, which matches nothing.
        double[][] conditions = {{20, 1e-5, 3}, {5, 1e-5, 2}, {1000, 1e-5, 3}, null};
        String[] names = {"x > 20", "x < 5", "x > 1000", "no params"};
        run(() -> forEachDevice(device -> {
            for (int opNum : new int[]{FIRST_INDEX, LAST_INDEX}) {
                for (int c = 0; c < conditions.length; c++) {
                    double[] params = conditions[c];
                    String name = (opNum == FIRST_INDEX ? "FirstIndex " : "LastIndex ") + names[c];
                    for (Newest newest : Newest.values()) {
                        for (Selection[] pair : pairs()) {
                            Selection in = pair[0];
                            for (long[] dimensions : dimensionsOf(in)) {
                                for (boolean intoView : new boolean[]{false, true}) {
                                    check("device " + device + ", " + name + ", " + newest + ": " + in.name
                                            + describe(dimensions, intoView), () -> {
                                        INDArray xs = matrix(DataType.FLOAT, SCRAMBLED, newest, device);
                                        double[] expected =
                                                conditionIndexes(opNum == FIRST_INDEX, params, in, dimensions);
                                        if (intoView) {
                                            Selection target = target(dimensions, expected.length);
                                            INDArray targets = matrix(DataType.LONG, BACKGROUND, newest, device);
                                            indexReduce(opNum, params, in.of(xs), target.of(targets), dimensions);
                                            assertMatrix("target matrix", targets, BACKGROUND, DataType.LONG, target,
                                                    expected, EXACT);
                                        } else {
                                            INDArray result = newResult(DataType.LONG, dimensions, expected.length);
                                            indexReduce(opNum, params, in.of(xs), result, dimensions);
                                            assertValues("result", result, expected, EXACT);
                                        }
                                        assertUnchanged("x matrix", xs, SCRAMBLED, DataType.FLOAT);
                                    });
                                }
                            }
                        }
                    }
                }
            }
        }));
    }

    @Test
    void indexReductionsOfViewsThroughNativeOps() {
        run(() -> forEachDevice(device -> {
            for (int opNum : new int[]{INDEX_MAX, INDEX_MIN}) {
                for (Newest newest : Newest.values()) {
                    for (Selection[] pair : pairs()) {
                        Selection in = pair[0];
                        for (long[] dimensions : dimensionsOf(in)) {
                            for (boolean intoView : new boolean[]{false, true}) {
                                check("device " + device + ", " + (opNum == INDEX_MAX ? "IndexMax" : "IndexMin")
                                        + ", " + newest + ": " + in.name + describe(dimensions, intoView), () -> {
                                    INDArray xs = matrix(DataType.FLOAT, SCRAMBLED, newest, device);
                                    double[] expected = indexes(opNum == INDEX_MAX, in, dimensions);
                                    if (intoView) {
                                        Selection target = target(dimensions, expected.length);
                                        INDArray targets = matrix(DataType.LONG, BACKGROUND, newest, device);
                                        indexReduce(opNum, in.of(xs), target.of(targets), dimensions);
                                        assertMatrix("target matrix", targets, BACKGROUND, DataType.LONG, target,
                                                expected, EXACT);
                                    } else {
                                        INDArray result = newResult(DataType.LONG, dimensions, expected.length);
                                        indexReduce(opNum, in.of(xs), result, dimensions);
                                        assertValues("result", result, expected, EXACT);
                                    }
                                    assertUnchanged("x matrix", xs, SCRAMBLED, DataType.FLOAT);
                                });
                            }
                        }
                    }
                }
            }
        }));
    }

    /** reduce3 with no extra arguments, which the Vulkan entries accept, so this isolates the view handling. */
    @Test
    void reduce3OfViewsThroughNativeOps() {
        Reduction euclidean = new Reduction("EuclideanDistance", DataType.FLOAT, VALUES, OTHER, null,
                VulkanLegacyOpViewTest::euclidean, TOLERANCE);
        run(() -> forEachDevice(device -> {
            for (Newest newest : Newest.values()) {
                for (Selection[] pair : pairs()) {
                    Selection in = pair[0];
                    Selection yIn = pair[1];
                    for (long[] dimensions : dimensionsOf(in)) {
                        for (boolean intoView : new boolean[]{false, true}) {
                            check("device " + device + ", " + newest + ": " + in.name + " and " + yIn.name
                                    + describe(dimensions, intoView), () -> {
                                INDArray xs = matrix(DataType.FLOAT, VALUES, newest, device);
                                INDArray ys = matrix(DataType.FLOAT, OTHER, newest, device);
                                double[] expected = reduce(euclidean, in, yIn, dimensions);
                                if (intoView) {
                                    Selection target = target(dimensions, expected.length);
                                    INDArray targets = matrix(DataType.FLOAT, BACKGROUND, newest, device);
                                    reduce3(in.of(xs), yIn.of(ys), target.of(targets), dimensions);
                                    assertMatrix("target matrix", targets, BACKGROUND, DataType.FLOAT, target,
                                            expected, TOLERANCE);
                                } else {
                                    INDArray result = newResult(DataType.FLOAT, dimensions, expected.length);
                                    reduce3(in.of(xs), yIn.of(ys), result, dimensions);
                                    assertValues("result", result, expected, TOLERANCE);
                                }
                                assertUnchanged("x matrix", xs, VALUES, DataType.FLOAT);
                                assertUnchanged("y matrix", ys, OTHER, DataType.FLOAT);
                            });
                        }
                    }
                }
            }
        }));
    }

    /** A row vector broadcast along dimension 1 of a matrix view; the row is a view of another matrix or new. */
    @Test
    void broadcastOnViewsThroughNativeOps() {
        run(() -> forEachDevice(device -> {
            for (boolean bool : new boolean[]{false, true}) {
                DataType output = bool ? DataType.BOOL : DataType.FLOAT;
                Grid yGrid = bool ? SCRAMBLED : OTHER;
                DoubleBinaryOperator f = bool ? (a, b) -> (a > b ? 1 : 0) : Double::sum;
                for (Newest newest : Newest.values()) {
                    for (Selection[] pair : pairs()) {
                        Selection in = pair[0];
                        Selection out = pair[1];
                        if (in.shape.length != 2) {
                            continue;
                        }
                        Selection yRow = in.row(3);
                        double[] expected = new double[in.length()];
                        for (int k = 0; k < expected.length; k++) {
                            double a = stored(DataType.FLOAT, VALUES.at(in.rowOf(k), in.columnOf(k)));
                            double b = stored(DataType.FLOAT, yGrid.at(3, in.columnOf(k)));
                            expected[k] = stored(output, f.applyAsDouble(a, b));
                        }
                        String name = "device " + device + ", " + (bool ? "GreaterThan" : "Add") + ", " + newest
                                + ": " + in.name + " with " + yRow.name;
                        for (boolean freshRow : new boolean[]{false, true}) {
                            check(name + (freshRow ? " (a new array)" : "") + " to " + out.name, () -> {
                                INDArray xs = matrix(DataType.FLOAT, VALUES, newest, device);
                                INDArray ys = matrix(DataType.FLOAT, yGrid, newest, device);
                                Grid background = background(output);
                                INDArray zs = matrix(output, background, newest, device);
                                INDArray y = freshRow ? fresh(DataType.FLOAT, yRow, yGrid) : yRow.of(ys);
                                broadcast(bool, in.of(xs), y, out.of(zs));
                                assertMatrix("output matrix", zs, background, output, out, expected, EXACT);
                                assertUnchanged("x matrix", xs, VALUES, DataType.FLOAT);
                                assertUnchanged("y matrix", ys, yGrid, DataType.FLOAT);
                            });
                        }
                        check(name + " to a new array", () -> {
                            INDArray xs = matrix(DataType.FLOAT, VALUES, newest, device);
                            INDArray ys = matrix(DataType.FLOAT, yGrid, newest, device);
                            INDArray result = Nd4j.create(output, in.shape);
                            broadcast(bool, in.of(xs), yRow.of(ys), result);
                            assertValues("result", result, expected, EXACT);
                        });
                    }
                }
            }
        }));
    }

    @Test
    void uniformRandomIntoViews() {
        run(() -> forEachDevice(device -> {
            for (Newest newest : Newest.values()) {
                for (Selection[] pair : pairs()) {
                    Selection out = pair[1];
                    check("device " + device + ", " + newest + ": " + out.name, () -> {
                        INDArray matrix = matrix(DataType.FLOAT, BACKGROUND, newest, device);
                        Nd4j.getExecutioner().exec(new UniformDistribution(out.of(matrix), 100, 101), Nd4j.getRandom());
                        StringBuilder wrong = new StringBuilder();
                        int count = 0;
                        for (int r = 0; r < ROWS; r++) {
                            for (int c = 0; c < COLUMNS; c++) {
                                double value = matrix.getDouble(r, c);
                                boolean ok = out.indexOf(r, c) >= 0
                                        ? value >= 100 && value < 101
                                        : value == BACKGROUND.at(r, c);
                                if (!ok) {
                                    if (count < 8) {
                                        wrong.append(String.format(" (%d,%d) %s%s;", r, c, value,
                                                out.indexOf(r, c) >= 0 ? ", expected [100, 101)"
                                                        : " outside the view, expected " + BACKGROUND.at(r, c)));
                                    }
                                    count++;
                                }
                            }
                        }
                        if (count > 0) {
                            fail("matrix: " + count + " wrong cells:" + wrong);
                        }
                    });
                }
            }
        }));
    }

    /** The custom-op path, which prepares its inputs and outputs itself. */
    @Test
    void customOpOnViews() {
        Binary add = new Binary("add", DataType.FLOAT, VALUES, OTHER, null, Double::sum);
        run(() -> forEachDevice(device -> {
            for (Newest newest : Newest.values()) {
                for (Selection[] pair : pairs()) {
                    Selection in = pair[0];
                    Selection out = pair[1];
                    String name = "device " + device + ", " + newest + ": ";
                    check(name + in.name + " and " + out.name + " into the first", () -> {
                        INDArray xs = matrix(DataType.FLOAT, VALUES, newest, device);
                        INDArray ys = matrix(DataType.FLOAT, OTHER, newest, device);
                        INDArray view = in.of(xs);
                        add(view, out.of(ys), view);
                        assertMatrix("x matrix", xs, VALUES, DataType.FLOAT, in, expected(add, in, out), EXACT);
                    });
                    check(name + in.name + " and " + out.name + " to " + out.name, () -> {
                        INDArray xs = matrix(DataType.FLOAT, VALUES, newest, device);
                        INDArray ys = matrix(DataType.FLOAT, OTHER, newest, device);
                        INDArray zs = matrix(DataType.FLOAT, BACKGROUND, newest, device);
                        add(in.of(xs), out.of(ys), out.of(zs));
                        assertMatrix("output matrix", zs, BACKGROUND, DataType.FLOAT, out, expected(add, in, out),
                                EXACT);
                        assertUnchanged("x matrix", xs, VALUES, DataType.FLOAT);
                        assertUnchanged("y matrix", ys, OTHER, DataType.FLOAT);
                    });
                    if (in == WHOLE) {
                        continue;
                    }
                    check(name + "new arrays to " + out.name, () -> {
                        INDArray zs = matrix(DataType.FLOAT, BACKGROUND, newest, device);
                        add(fresh(DataType.FLOAT, in, VALUES), fresh(DataType.FLOAT, out, OTHER), out.of(zs));
                        assertMatrix("output matrix", zs, BACKGROUND, DataType.FLOAT, out, expected(add, in, out),
                                EXACT);
                    });
                    check(name + in.name + " and " + out.name + " to a new array", () -> {
                        INDArray xs = matrix(DataType.FLOAT, VALUES, newest, device);
                        INDArray ys = matrix(DataType.FLOAT, OTHER, newest, device);
                        INDArray result = Nd4j.create(DataType.FLOAT, in.shape);
                        add(in.of(xs), out.of(ys), result);
                        assertValues("result", result, expected(add, in, out), EXACT);
                    });
                }
            }
        }));
    }

    /**
     * scatter_nd zeroes the array it is given and adds its updates into it (scatter_nd.cpp's {@code *output = 0}), so
     * a row view ends up holding only the scattered values and every other row of its matrix is untouched.
     */
    @Test
    void scatterNdZeroesAndFillsOnlyTheArrayItIsGiven() {
        Selection row1 = VIEW_PAIRS[0][0];
        double[] scattered = new double[COLUMNS];
        for (int c = 0; c < COLUMNS; c++) {
            scattered[c] = c == 2 ? 10 : c == 5 ? 20 : 0;
        }
        run(() -> forEachDevice(device -> {
            String name = "device " + device + ", ";
            for (Newest newest : Newest.values()) {
                check(name + newest + ": into " + row1.name, () -> {
                    INDArray matrix = matrix(DataType.FLOAT, VALUES, newest, device);
                    scatter(row1.of(matrix));
                    assertMatrix("matrix", matrix, VALUES, DataType.FLOAT, row1, scattered, EXACT);
                });
            }
            check(name + "into a new array", () -> {
                INDArray result = Nd4j.create(DataType.FLOAT, COLUMNS);
                scatter(result);
                assertValues("result", result, scattered, EXACT);
            });
            check(name + "into an output the executioner allocates", () -> {
                // Released blocks holding non-zero values, which the output's allocation may reuse.
                for (int i = 0; i < 8; i++) {
                    INDArray filled = Nd4j.create(DataType.FLOAT, COLUMNS);
                    exec(new ScalarAdd(filled, null, filled, 7.0));
                    filled.close();
                }
                assertValues("result", scatter(null), scattered, EXACT);
            });
        }));
    }

    /** An op writing one row of a matrix whose host copy is newer than its device copy keeps the other host values. */
    @Test
    void writingAViewKeepsNewerHostValuesOutsideIt() {
        Selection row1 = VIEW_PAIRS[0][0];
        double[] expected = new double[COLUMNS];
        for (int c = 0; c < COLUMNS; c++) {
            expected[c] = OTHER.at(1, c);
        }
        run(() -> forEachDevice(device -> check("device " + device, () -> {
            INDArray matrix = matrix(DataType.FLOAT, VALUES, Newest.HOST_OVER_DEVICE, device);
            exec(new Assign(fresh(DataType.FLOAT, row1, OTHER), row1.of(matrix)));
            assertMatrix("matrix", matrix, VALUES, DataType.FLOAT, row1, expected, EXACT);
        })));
    }

    private static void exec(Op op) {
        Nd4j.getExecutioner().exec(op);
    }

    private static void add(INDArray x, INDArray y, INDArray z) {
        Nd4j.getExecutioner().exec((CustomOp) DynamicCustomOp.builder("add").addInputs(x, y).addOutputs(z).build());
    }

    /** scatter_nd of 10 and 20 to positions 2 and 5 of a length-8 vector; {@code output} null lets it allocate one. */
    private static INDArray scatter(INDArray output) {
        ScatterNd op = new ScatterNd();
        op.addInputArgument(Nd4j.createFromArray(new int[][]{{2}, {5}}), Nd4j.createFromArray(10f, 20f),
                Nd4j.createFromArray(COLUMNS));
        if (output != null) {
            op.addOutputArgument(output);
        }
        Nd4j.getExecutioner().exec((CustomOp) op);
        return op.getOutputArgument(0);
    }

    // The native error is read before the opaque arrays close: closing one commits the
    // backend, so the check must not depend on what a commit does to the error state.
    private void indexReduce(int opNum, INDArray x, INDArray z, long[] dimensions) {
        indexReduce(opNum, null, x, z, dimensions);
    }

    // extraParams, when given, is laid out in x's dtype as the executioners allocate it.
    private void indexReduce(int opNum, double[] extraParams, INDArray x, INDArray z, long[] dimensions) {
        ops.clearLastError();
        INDArray params = extraParams == null ? null : Nd4j.createFromArray(extraParams).castTo(x.dataType());
        Pointer paramsPointer = params == null ? null : params.data().addressPointer();
        try (OpaqueNDArray xo = OpaqueNDArray.fromINDArrayUncached(x);
             OpaqueNDArray zo = OpaqueNDArray.fromINDArrayUncached(z)) {
            if (dimensions.length == 0) {
                ops.execIndexReduceScalar(null, opNum, xo, paramsPointer, zo);
                assertNoNativeError("execIndexReduceScalar");
            } else {
                try (OpaqueNDArray d = OpaqueNDArray.fromINDArrayUncached(Nd4j.createFromArray(dimensions))) {
                    ops.execIndexReduce(null, opNum, xo, paramsPointer, zo, d);
                    assertNoNativeError("execIndexReduce");
                }
            }
        }
    }

    private void reduce3(INDArray x, INDArray y, INDArray z, long[] dimensions) {
        ops.clearLastError();
        try (OpaqueNDArray xo = OpaqueNDArray.fromINDArrayUncached(x);
             OpaqueNDArray yo = OpaqueNDArray.fromINDArrayUncached(y);
             OpaqueNDArray zo = OpaqueNDArray.fromINDArrayUncached(z)) {
            if (dimensions.length == 0) {
                ops.execReduce3(null, REDUCE3_EUCLIDEAN, xo, null, yo, zo);
                assertNoNativeError("execReduce3");
            } else {
                try (OpaqueNDArray d = OpaqueNDArray.fromINDArrayUncached(Nd4j.createFromArray(dimensions))) {
                    ops.execReduce3Tad(null, REDUCE3_EUCLIDEAN, xo, null, yo, zo, d);
                    assertNoNativeError("execReduce3Tad");
                }
            }
        }
    }

    /** Broadcasts the row {@code y} along dimension 1 of {@code x}, with no extra pointers or parameters. */
    private void broadcast(boolean bool, INDArray x, INDArray y, INDArray z) {
        ops.clearLastError();
        try (OpaqueNDArray xo = OpaqueNDArray.fromINDArrayUncached(x);
             OpaqueNDArray yo = OpaqueNDArray.fromINDArrayUncached(y);
             OpaqueNDArray zo = OpaqueNDArray.fromINDArrayUncached(z);
             OpaqueNDArray d = OpaqueNDArray.fromINDArrayUncached(Nd4j.createFromArray(1L))) {
            if (bool) {
                ops.execBroadcastBool(null, BROADCAST_BOOL_GREATER_THAN, xo, yo, zo, null, d);
            } else {
                ops.execBroadcast(null, BROADCAST_ADD, xo, yo, zo, null, d);
            }
            assertNoNativeError(bool ? "execBroadcastBool" : "execBroadcast");
        }
    }

    private void assertNoNativeError(String call) {
        int code = ops.lastErrorCode();
        String message = ops.lastErrorMessage();
        ops.clearLastError();
        assertEquals(0, code, () -> call + " failed: " + message);
    }

    /** A ROWS x COLUMNS {@code type} matrix holding {@code grid}, with its newest values where {@code newest} says. */
    private static INDArray matrix(DataType type, Grid grid, Newest newest, int device) {
        INDArray matrix;
        try {
            switch (newest) {
                case HOST:
                    matrix = Nd4j.create(type, ROWS, COLUMNS);
                    write(matrix, grid);
                    break;
                case DEVICE:
                    matrix = Nd4j.create(type, ROWS, COLUMNS);
                    INDArray source = Nd4j.create(type, ROWS, COLUMNS);
                    write(source, grid);
                    exec(new Assign(source, matrix));
                    break;
                case HOST_OVER_DEVICE:
                    matrix = matrix(type, STALE, Newest.DEVICE, device);
                    write(matrix, grid);
                    break;
                default:
                    throw new IllegalArgumentException(newest.toString());
            }
        } catch (RuntimeException e) {
            throw new IllegalStateException("setting up a " + newest + " " + type + " matrix failed: " + e, e);
        }
        assertTrue(matrix.data() instanceof HybridDataBuffer, "Vulkan arrays have hybrid buffers");
        HybridDataBuffer buffer = (HybridDataBuffer) matrix.data();
        boolean onHost = buffer.isValidOn(DeviceDescriptor.cpu());
        boolean onDevice = buffer.isValidOn(DeviceDescriptor.accelerator("vulkan", DeviceType.VULKAN_GPU, device));
        switch (newest) {
            case HOST:
                assertTrue(onHost, "a HOST matrix has a current host copy");
                break;
            case DEVICE:
                assertTrue(onDevice && !onHost, "a DEVICE matrix has only a current device copy");
                break;
            default:
                assertTrue(onHost && !onDevice, "a HOST_OVER_DEVICE matrix has only a current host copy");
                break;
        }
        return matrix;
    }

    private static void write(INDArray matrix, Grid grid) {
        for (int r = 0; r < ROWS; r++) {
            for (int c = 0; c < COLUMNS; c++) {
                matrix.putScalar(r, c, grid.at(r, c));
            }
        }
    }

    /** A new host-written array holding the values {@code selection} picks out of {@code grid}. */
    private static INDArray fresh(DataType type, Selection selection, Grid grid) {
        INDArray array = Nd4j.create(type, selection.shape);
        for (int k = 0; k < selection.length(); k++) {
            double value = grid.at(selection.rowOf(k), selection.columnOf(k));
            if (selection.shape.length == 2) {
                array.putScalar(k / selection.columns.length, k % selection.columns.length, value);
            } else {
                array.putScalar(k, value);
            }
        }
        return array;
    }

    private static INDArray newResult(DataType type, long[] dimensions, int length) {
        return dimensions.length == 0 ? Nd4j.scalar(type, 0) : Nd4j.create(type, length);
    }

    /** Where a reduction into a view of a target matrix writes: cell (3, 7), or the first cells of row 3. */
    private static Selection target(long[] dimensions, int length) {
        if (dimensions.length == 0) {
            return CELL;
        }
        return new Selection("row 3 columns 0-" + (length - 1), new int[]{3}, range(0, length, 1),
                new long[]{length}, () -> point(3), () -> interval(0, length));
    }

    private static Grid background(DataType type) {
        return type == DataType.BOOL ? FLAGS : BACKGROUND;
    }

    private static Selection[][] pairs() {
        Selection[][] pairs = new Selection[VIEW_PAIRS.length + 1][];
        pairs[0] = new Selection[]{WHOLE, WHOLE};
        System.arraycopy(VIEW_PAIRS, 0, pairs, 1, VIEW_PAIRS.length);
        return pairs;
    }

    /** Whole-array reduction for every selection, plus along each dimension for matrices. */
    private static long[][] dimensionsOf(Selection selection) {
        return selection.shape.length == 2
                ? new long[][]{{}, {1}, {0}}
                : new long[][]{{}};
    }

    private static String describe(long[] dimensions, boolean intoView) {
        String along = dimensions.length == 0 ? "" : " along dimension " + dimensions[0];
        return along + (intoView ? " into a view" : " into a new array");
    }

    private static double[] expected(Unary op, Selection in) {
        double[] values = new double[in.length()];
        for (int k = 0; k < values.length; k++) {
            double x = stored(DataType.FLOAT, op.source.at(in.rowOf(k), in.columnOf(k)));
            values[k] = stored(op.output, op.expected.applyAsDouble(x));
        }
        return values;
    }

    private static double[] expected(Binary op, Selection in, Selection yIn) {
        double[] values = new double[in.length()];
        for (int k = 0; k < values.length; k++) {
            double x = stored(DataType.FLOAT, op.x.at(in.rowOf(k), in.columnOf(k)));
            double y = stored(DataType.FLOAT, op.y.at(yIn.rowOf(k), yIn.columnOf(k)));
            values[k] = stored(op.output, op.expected.applyAsDouble(x, y));
        }
        return values;
    }

    /** What {@code reduction} computes for each run of {@code in} that {@code dimensions} reduces, in result order. */
    private static double[] reduce(Reduction reduction, Selection in, Selection yIn, long[] dimensions) {
        int[][] runs = runs(in, dimensions);
        double[] result = new double[runs.length];
        for (int i = 0; i < runs.length; i++) {
            double[] x = new double[runs[i].length];
            double[] y = reduction.y == null ? null : new double[runs[i].length];
            for (int j = 0; j < runs[i].length; j++) {
                int k = runs[i][j];
                x[j] = stored(DataType.FLOAT, reduction.x.at(in.rowOf(k), in.columnOf(k)));
                if (y != null) {
                    y[j] = stored(DataType.FLOAT, reduction.y.at(yIn.rowOf(k), yIn.columnOf(k)));
                }
            }
            result[i] = stored(reduction.output, reduction.expected.reduce(x, y));
        }
        return result;
    }

    /** The position of each run's maximum or minimum of SCRAMBLED within the run. */
    private static double[] indexes(boolean max, Selection in, long[] dimensions) {
        int[][] runs = runs(in, dimensions);
        double[] result = new double[runs.length];
        for (int i = 0; i < runs.length; i++) {
            double[] x = new double[runs[i].length];
            for (int j = 0; j < runs[i].length; j++) {
                x[j] = SCRAMBLED.at(in.rowOf(runs[i][j]), in.columnOf(runs[i][j]));
            }
            result[i] = indexOf(x, max);
        }
        return result;
    }

    /**
     * ops.h FirstIndex/LastIndex over SCRAMBLED: the first or last position in each run where MatchConditionBool
     * {compare, eps, mode} holds, else -1. Without params nothing matches.
     */
    private static double[] conditionIndexes(boolean first, double[] params, Selection in, long[] dimensions) {
        int[][] runs = runs(in, dimensions);
        double[] result = new double[runs.length];
        for (int i = 0; i < runs.length; i++) {
            result[i] = -1;
            for (int j = 0; params != null && j < runs[i].length; j++) {
                float x = (float) SCRAMBLED.at(in.rowOf(runs[i][j]), in.columnOf(runs[i][j]));
                if (matches(x, (float) params[0], (float) params[1], (int) params[2])) {
                    result[i] = j;
                    if (first) {
                        break;
                    }
                }
            }
        }
        return result;
    }

    /** Selection positions of each run a reduction reduces: everything, each row (dimension 1) or each column. */
    private static int[][] runs(Selection in, long[] dimensions) {
        int rows = in.rows.length;
        int columns = in.columns.length;
        if (dimensions.length == 0) {
            return new int[][]{range(0, in.length(), 1)};
        }
        boolean alongColumns = dimensions[0] == 1;
        int[][] runs = new int[alongColumns ? rows : columns][];
        for (int i = 0; i < runs.length; i++) {
            runs[i] = new int[alongColumns ? columns : rows];
            for (int j = 0; j < runs[i].length; j++) {
                runs[i][j] = alongColumns ? i * columns + j : j * columns + i;
            }
        }
        return runs;
    }

    private static double sum(double[] values) {
        double sum = 0;
        for (double value : values) {
            sum += value;
        }
        return sum;
    }

    private static int nonZero(double[] values) {
        int count = 0;
        for (double value : values) {
            if (value != 0) {
                count++;
            }
        }
        return count;
    }

    private static int indexOf(double[] values, boolean max) {
        int best = 0;
        for (int i = 1; i < values.length; i++) {
            if (max ? values[i] > values[best] : values[i] < values[best]) {
                best = i;
            }
        }
        return best;
    }

    private static double variance(double[] values) {
        double mean = sum(values) / values.length;
        double squares = 0;
        for (double value : values) {
            squares += (value - mean) * (value - mean);
        }
        return squares / (values.length - 1);
    }

    private static double euclidean(double[] x, double[] y) {
        double squares = 0;
        for (int i = 0; i < x.length; i++) {
            squares += (x[i] - y[i]) * (x[i] - y[i]);
        }
        return Math.sqrt(squares);
    }

    private static double cosineSimilarity(double[] x, double[] y) {
        double dot = 0, xx = 0, yy = 0;
        for (int i = 0; i < x.length; i++) {
            dot += x[i] * y[i];
            xx += x[i] * x[i];
            yy += y[i] * y[i];
        }
        return dot / (Math.sqrt(xx) * Math.sqrt(yy));
    }

    private static boolean allWithinEps(double[] x, double[] y, double eps) {
        for (int i = 0; i < x.length; i++) {
            if (Math.abs(x[i] - y[i]) > eps) {
                return false;
            }
        }
        return true;
    }

    /** {@code value} as an array of {@code type} stores it. */
    private static double stored(DataType type, double value) {
        switch (type) {
            case BOOL:
                return value != 0 ? 1 : 0;
            case LONG:
                return (long) value;
            case FLOAT:
                return (float) value;
            default:
                throw new IllegalArgumentException(type.toString());
        }
    }

    private static boolean close(double actual, double expected, double tolerance) {
        if (Double.isNaN(actual) || Double.isNaN(expected)) {
            return Double.isNaN(actual) && Double.isNaN(expected);
        }
        if (actual == expected) {
            return true;
        }
        return Math.abs(actual - expected) <= tolerance * Math.max(1, Math.abs(expected));
    }

    /**
     * Every cell of {@code matrix}: those {@code written} selects hold {@code expected}, all others still hold
     * {@code untouched} as a {@code type} matrix stores it.
     */
    private static void assertMatrix(String what, INDArray matrix, Grid untouched, DataType type, Selection written,
                                     double[] expected, double tolerance) {
        StringBuilder wrong = new StringBuilder();
        int count = 0;
        for (int r = 0; r < ROWS; r++) {
            for (int c = 0; c < COLUMNS; c++) {
                int k = written == null ? -1 : written.indexOf(r, c);
                double want = k >= 0 ? expected[k] : stored(type, untouched.at(r, c));
                double got = matrix.getDouble(r, c);
                if (!close(got, want, k >= 0 ? tolerance : EXACT)) {
                    if (count < 8) {
                        wrong.append(String.format(" (%d,%d) %s%s, expected %s;", r, c, got,
                                k >= 0 ? "" : " outside the view", want));
                    }
                    count++;
                }
            }
        }
        if (count > 0) {
            fail(what + ": " + count + " wrong cells:" + wrong);
        }
    }

    private static void assertUnchanged(String what, INDArray matrix, Grid grid, DataType type) {
        assertMatrix(what, matrix, grid, type, null, null, EXACT);
    }

    /** {@code array}'s elements in C order are {@code expected}. */
    private static void assertValues(String what, INDArray array, double[] expected, double tolerance) {
        assertEquals(expected.length, array.length(), what + " length");
        StringBuilder wrong = new StringBuilder();
        int count = 0;
        for (int k = 0; k < expected.length; k++) {
            double got = array.rank() == 0 ? array.getDouble(0)
                    : array.rank() == 1 ? array.getDouble(k)
                    : array.getDouble(k / array.size(1), k % array.size(1));
            if (!close(got, expected[k], tolerance)) {
                if (count < 8) {
                    wrong.append(String.format(" [%d] %s, expected %s;", k, got, expected[k]));
                }
                count++;
            }
        }
        if (count > 0) {
            fail(what + ": " + count + " wrong elements:" + wrong);
        }
    }

    private static int[] range(int start, int end, int step) {
        int[] values = new int[(end - start + step - 1) / step];
        for (int i = 0; i < values.length; i++) {
            values[i] = start + i * step;
        }
        return values;
    }

    /** Runs one case, recording a failure instead of stopping the test. */
    private void check(String name, Executable body) {
        cases++;
        try {
            body.execute();
        } catch (VirtualMachineError e) {
            throw e;
        } catch (Throwable t) {
            clearLastErrorOnEveryDevice();
            String message = String.valueOf(t.getMessage());
            if (message.length() > 400) {
                message = message.substring(0, 400) + "...";
            }
            failures.add(name + ": " + (t instanceof AssertionError ? "" : t.getClass().getSimpleName() + ": ")
                    + message);
        }
    }

    /** Runs {@code body} on one thread under a timeout and leaves device 0 current, then fails with every failed case. */
    private void run(Executable body) {
        assertTimeoutPreemptively(TIMEOUT, () -> {
            try {
                useDevice(0);
                body.execute();
            } finally {
                clearLastErrorOnEveryDevice();
                useDevice(0);
            }
        });
        if (!failures.isEmpty()) {
            fail(failures.size() + " of " + cases + " cases failed:\n" + String.join("\n", failures));
        }
    }

    /** Runs {@code body} once per device with that device current, then makes device 0 current again. */
    private void forEachDevice(IntConsumer body) {
        for (int device = 0; device < ops.getAvailableDevices(); device++) {
            useDevice(device);
            try {
                body.accept(device);
            } finally {
                useDevice(0);
            }
        }
    }

    /** Moves both ND4J's thread affinity and the native current device. */
    private void useDevice(int device) {
        Nd4j.getAffinityManager().setDeviceForCurrentThread(device);
        assertEquals(1, ops.setDevice(device), () -> "setDevice(" + device + "): " + ops.lastErrorMessage());
    }

    private void clearLastErrorOnEveryDevice() {
        int previous = ops.getDevice();
        try {
            for (int device = 0; device < ops.getAvailableDevices(); device++) {
                ops.setDevice(device);
                ops.clearLastError();
            }
        } finally {
            ops.setDevice(previous);
        }
    }
}
