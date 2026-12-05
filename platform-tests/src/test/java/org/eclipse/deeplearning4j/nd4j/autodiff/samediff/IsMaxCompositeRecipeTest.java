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
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.factory.Nd4j;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.TreeSet;
import java.util.stream.Stream;

/**
 * Witness for the ismax composite ({@code kIsMaxGraph}, RowGraph.cpp; P5 ruling B): native {@code ismax} against the
 * graph's own node recipe run through the same native ops its nodes name -- transpose to {@code [K..., R...]}, reshape
 * to {@code [K extents..., prod R]}, {@code argmax} over the last axis (keepDims false), {@code onehot} of depth
 * {@code prod R}, reshape back to the permuted dims, the inverse transpose, and a cast to the output's type -- compared
 * bit for bit.
 *
 * <p>Every ismax output dtype is covered, BOOL and the integers included (the cast of an exact FLOAT32 1/0), over float,
 * integer and BOOL inputs. The dims cover the whole-array sentinels (none, {@code {INT_MAX}}), negative and unsorted
 * and duplicated dims, every axis listed explicitly, and ranks 1 to 4. The values hold NaNs (native's IndexMax takes the
 * first NaN), ties (the earlier element wins), both signed zeros (equal: the earlier wins), and an all {@code -inf}
 * input. Inputs are C-order, F-order and a non-contiguous view, since the graph's transpose reads logical coordinates.
 */
class IsMaxCompositeRecipeTest {
    static final DataType[] INPUT_TYPES = {DataType.FLOAT, DataType.DOUBLE, DataType.HALF, DataType.BFLOAT16,
            DataType.INT8, DataType.INT32, DataType.INT64, DataType.UINT8, DataType.BOOL};
    static final DataType[] OUTPUT_TYPES = {DataType.BOOL, DataType.FLOAT, DataType.DOUBLE, DataType.HALF,
            DataType.BFLOAT16, DataType.INT8, DataType.INT16, DataType.INT32, DataType.INT64, DataType.UINT8};

    /** One shape and the dims ismax receives as iArgs. */
    static final class DimsCase {
        final long[] shape;
        final long[] dims;

        DimsCase(long[] shape, long... dims) {
            this.shape = shape;
            this.dims = dims;
        }

        @Override
        public String toString() {
            return Arrays.toString(shape) + "dims" + Arrays.toString(dims);
        }
    }

    static final long INT_MAX = Integer.MAX_VALUE;

    static List<DimsCase> dimsCases() {
        final List<DimsCase> cases = new ArrayList<>();
        final long[] r3 = {2, 3, 4};
        cases.add(new DimsCase(r3, 0, 2));
        cases.add(new DimsCase(r3, 2, 0));
        cases.add(new DimsCase(r3, -1));
        cases.add(new DimsCase(r3, -1, 0));
        cases.add(new DimsCase(r3));
        cases.add(new DimsCase(r3, INT_MAX));
        cases.add(new DimsCase(r3, 0, 1, 2));
        cases.add(new DimsCase(r3, 1));
        cases.add(new DimsCase(r3, 0, 0));
        cases.add(new DimsCase(r3, -3));
        final long[] r1 = {5};
        cases.add(new DimsCase(r1, 0));
        cases.add(new DimsCase(r1));
        cases.add(new DimsCase(r1, -1));
        final long[] r2 = {3, 4};
        cases.add(new DimsCase(r2, 1));
        cases.add(new DimsCase(r2, -2));
        cases.add(new DimsCase(r2, 0, 1));
        final long[] r4 = {2, 1, 3, 2};
        cases.add(new DimsCase(r4, 1, 3));
        cases.add(new DimsCase(r4, 0, 2, 3));
        return cases;
    }

    enum Pattern { TIES, NAN, SIGNED_ZERO, ALL_NEG_INF }

    static boolean isFloat(DataType type) {
        return type == DataType.FLOAT || type == DataType.DOUBLE || type == DataType.HALF || type == DataType.BFLOAT16;
    }

    /** Deterministic values: repeated values (ties), NaNs at interior positions, a +-0 mix, or all -inf. */
    static double[] values(int length, Pattern pattern) {
        final double[] out = new double[length];
        for (int i = 0; i < length; ++i) {
            switch (pattern) {
                case TIES:
                    out[i] = ((i * 7) % 5) - 2;
                    break;
                case NAN:
                    out[i] = (i % 5 == 2 || i % 7 == 4) ? Double.NaN : ((i * 3) % 4) - 1.5;
                    break;
                case SIGNED_ZERO:
                    out[i] = (i % 3 == 0) ? -0.0 : 0.0;
                    break;
                default:
                    out[i] = Double.NEGATIVE_INFINITY;
                    break;
            }
        }
        return out;
    }

    static long length(long[] shape) {
        long n = 1;
        for (long extent : shape) n *= extent;
        return n;
    }

    enum Layout { C, F, VIEW }

    /** The input in the requested layout: a dense C array, its F-order copy, or a non-contiguous permuted view. */
    static INDArray input(double[] values, DataType type, long[] shape, Layout layout) {
        if (layout == Layout.VIEW) {
            final int rank = shape.length;
            final long[] reversed = new long[rank];
            final long[] reverse = new long[rank];
            for (int i = 0; i < rank; ++i) {
                reversed[i] = shape[rank - 1 - i];
                reverse[i] = rank - 1 - i;
            }
            return Nd4j.createFromArray(values).castTo(type).reshape('c', reversed).permute(reverse);
        }
        final INDArray dense = Nd4j.createFromArray(values).castTo(type).reshape('c', shape);
        return layout == Layout.F ? dense.dup('f') : dense;
    }

    /** Native ismax with the platform helpers off, into an output of {@code outType}. */
    static INDArray nativeIsMax(INDArray x, long[] dims, DataType outType) {
        final boolean previousHelpers = Nd4j.getEnvironment().helpersAllowed();
        Nd4j.getEnvironment().allowHelpers(false);
        try {
            final INDArray z = Nd4j.create(outType, x.shape());
            Nd4j.exec(DynamicCustomOp.builder("ismax").addInputs(x).addOutputs(z).addIntegerArguments(dims).build());
            return z;
        } finally {
            Nd4j.getEnvironment().allowHelpers(previousHelpers);
        }
    }

    /** resolveAxisSet (RowGraph.cpp) for ismax's source: none or {INT_MAX} is every axis, else checkDimensions. */
    static int[] resolveAxes(long[] dims, int rank) {
        final TreeSet<Integer> axes = new TreeSet<>();
        if (dims.length == 0 || (dims.length == 1 && dims[0] == INT_MAX)) {
            for (int a = 0; a < rank; ++a) axes.add(a);
        } else {
            for (long d : dims) axes.add((int) (d < 0 ? d + rank : d));
        }
        final int[] out = new int[axes.size()];
        int i = 0;
        for (int a : axes) out[i++] = a;
        return out;
    }

    static INDArray exec(String op, INDArray input, long[] iArgs, boolean... bArgs) {
        final boolean previousHelpers = Nd4j.getEnvironment().helpersAllowed();
        Nd4j.getEnvironment().allowHelpers(false);
        try {
            final DynamicCustomOp.DynamicCustomOpsBuilder builder =
                    DynamicCustomOp.builder(op).addInputs(input).addIntegerArguments(iArgs);
            if (bArgs.length > 0) builder.addBooleanArguments(bArgs);
            return Nd4j.exec(builder.build())[0];
        } finally {
            Nd4j.getEnvironment().allowHelpers(previousHelpers);
        }
    }

    /** kIsMaxGraph's nodes, in order, through the native ops they name. */
    static INDArray recipe(INDArray x, long[] dims, DataType outType) {
        final int rank = x.rank();
        final long[] shape = x.shape();
        final boolean[] reduced = new boolean[rank];
        for (int a : resolveAxes(dims, rank)) reduced[a] = true;
        final long[] perm = new long[rank];
        int p = 0;
        for (int a = 0; a < rank; ++a) if (!reduced[a]) perm[p++] = a;
        for (int a = 0; a < rank; ++a) if (reduced[a]) perm[p++] = a;
        final long[] inverse = new long[rank];
        for (int i = 0; i < rank; ++i) inverse[(int) perm[i]] = i;
        final long[] permutedDims = new long[rank];
        for (int i = 0; i < rank; ++i) permutedDims[i] = shape[(int) perm[i]];
        final List<Long> flat = new ArrayList<>();
        long depth = 1;
        for (int a = 0; a < rank; ++a) {
            if (reduced[a]) depth *= shape[a];
            else flat.add(shape[a]);
        }
        flat.add(depth);
        final long[] flatDims = new long[flat.size()];
        for (int i = 0; i < flatDims.length; ++i) flatDims[i] = flat.get(i);

        final INDArray moved = exec("transpose", x, perm);
        final INDArray rows = moved.dup('c').reshape('c', flatDims);
        final INDArray winner = exec("argmax", rows, new long[] {-1}, false);
        final INDArray hot = exec("onehot", winner, new long[] {-1, depth});
        final INDArray hotMoved = hot.dup('c').reshape('c', permutedDims);
        final INDArray hotBack = exec("transpose", hotMoved, inverse);
        return hotBack.castTo(outType).dup('c');
    }

    static Stream<Arguments> typeCases() {
        final List<Arguments> cases = new ArrayList<>();
        for (DataType in : INPUT_TYPES)
            for (DataType out : OUTPUT_TYPES) cases.add(Arguments.of(in, out));
        return cases.stream();
    }

    @ParameterizedTest(name = "ismax/{0}->{1}")
    @MethodSource("typeCases")
    void compositeRecipeMatchesNativeIsMax(DataType inType, DataType outType) {
        for (DimsCase c : dimsCases())
            for (Pattern pattern : Pattern.values()) {
                if (!isFloat(inType) && pattern != Pattern.TIES) continue;
                for (Layout layout : Layout.values()) {
                    final INDArray x = input(values((int) length(c.shape), pattern), inType, c.shape, layout);
                    final String context = "ismax/" + inType + "->" + outType + "/" + c + "/" + pattern + "/" + layout;
                    final INDArray expected = nativeIsMax(x, c.dims, outType);
                    KernelCatalogComparison.assertBitExact(context, expected, recipe(x, c.dims, outType));
                }
            }
    }
}
