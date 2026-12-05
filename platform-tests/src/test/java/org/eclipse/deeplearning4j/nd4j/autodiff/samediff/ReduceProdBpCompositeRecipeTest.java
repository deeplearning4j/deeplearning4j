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
 * Witness for the reduce_prod_bp composite ({@code kReduceProdBpGraph}, RowGraph.cpp; ADR-0184 frontier P10 on the P5-B
 * axis set): native {@code reduce_prod_bp} against the graph's own node recipe run through the native ops its nodes
 * name -- a cast of the input to gradI's type, transpose to {@code [K..., R...]}, reshape to {@code [-1, prod R]}, the
 * exclusive forward and reverse {@code cumprod} over the last axis, their {@code multiply}, a cast of gradO reshaped to
 * {@code [-1, 1]}, its {@code multiply}, reshape back to the permuted dims and the inverse transpose -- bit for bit.
 *
 * <p>The dims cover none (every axis), negative and unsorted dims, every axis listed, and ranks 1 to 4; gradO is the
 * squeezed shape (keepDims false) and the keepDims shape. The values hold no zero, one zero per group and two zeros per
 * group (the exclusive scans are exact at a zero, where a quotient would be 0/0). The input is C-order, F-order and a
 * non-contiguous view; the input, gradO and gradI types differ (native converts both to gradI's type).
 */
class ReduceProdBpCompositeRecipeTest {
    static final DataType[] INPUT_TYPES = {DataType.FLOAT, DataType.DOUBLE, DataType.HALF, DataType.BFLOAT16,
            DataType.INT32, DataType.INT64, DataType.BOOL};
    static final DataType[] OUTPUT_TYPES = {DataType.FLOAT, DataType.DOUBLE, DataType.HALF, DataType.BFLOAT16};
    static final DataType[] GRAD_TYPES = {DataType.FLOAT, DataType.DOUBLE, DataType.HALF, DataType.INT32};

    /** One input shape and the dims reduce_prod_bp receives as iArgs. */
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

    static List<DimsCase> dimsCases() {
        final List<DimsCase> cases = new ArrayList<>();
        final long[] r3 = {2, 3, 4};
        cases.add(new DimsCase(r3, 0, 2));
        cases.add(new DimsCase(r3, 2, 0));
        cases.add(new DimsCase(r3, -1));
        cases.add(new DimsCase(r3, -1, 0));
        cases.add(new DimsCase(r3));
        cases.add(new DimsCase(r3, 0, 1, 2));
        cases.add(new DimsCase(r3, 1));
        final long[] r1 = {5};
        cases.add(new DimsCase(r1, 0));
        cases.add(new DimsCase(r1));
        final long[] r2 = {3, 4};
        cases.add(new DimsCase(r2, 1));
        cases.add(new DimsCase(r2, -2));
        final long[] r4 = {2, 1, 3, 2};
        cases.add(new DimsCase(r4, 1, 3));
        cases.add(new DimsCase(r4, 0, 2, 3));
        cases.add(new DimsCase(r4, 0, 2));
        return cases;
    }

    enum Pattern { NO_ZERO, ONE_ZERO, TWO_ZEROS }

    /** Deterministic small values (exact products in every type): no zero, sparse zeros, or dense zeros. */
    static double[] values(int length, Pattern pattern) {
        final double[] out = new double[length];
        for (int i = 0; i < length; ++i) {
            final double v = ((i * 5) % 7) - 3;
            final double nonZero = v == 0 ? 1.5 : v / 2.0;
            switch (pattern) {
                case ONE_ZERO:
                    out[i] = (i % 7 == 3) ? 0.0 : nonZero;
                    break;
                case TWO_ZEROS:
                    out[i] = (i % 3 == 1) ? 0.0 : nonZero;
                    break;
                default:
                    out[i] = nonZero;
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

    /** The reduced axes: none is every axis, else negative += rank; ascending. */
    static boolean[] reducedAxes(long[] dims, int rank) {
        final boolean[] reduced = new boolean[rank];
        if (dims.length == 0) Arrays.fill(reduced, true);
        for (long d : dims) reduced[(int) (d < 0 ? d + rank : d)] = true;
        return reduced;
    }

    /** gradO's shape: the keepDims shape (reduced axes 1), or the squeezed kept extents. */
    static long[] gradOShape(long[] shape, long[] dims, boolean keepDims) {
        final boolean[] reduced = reducedAxes(dims, shape.length);
        final List<Long> out = new ArrayList<>();
        for (int a = 0; a < shape.length; ++a) {
            if (keepDims) out.add(reduced[a] ? 1L : shape[a]);
            else if (!reduced[a]) out.add(shape[a]);
        }
        final long[] result = new long[out.size()];
        for (int i = 0; i < result.length; ++i) result[i] = out.get(i);
        return result;
    }

    static INDArray gradO(long[] shape, DataType type) {
        final int n = (int) length(shape);
        final double[] g = new double[n];
        for (int i = 0; i < n; ++i) g[i] = ((i * 3) % 5) - 2.5;
        // Every axis reduced with keepDims false: native's forward result, and so gradO, is rank 0.
        if (shape.length == 0) return Nd4j.scalar(g[0]).castTo(type);
        return Nd4j.createFromArray(g).castTo(type).reshape('c', shape);
    }

    /** Native reduce_prod_bp with the platform helpers off, into a gradI of {@code outType}. */
    static INDArray nativeProdBp(INDArray x, INDArray g, long[] dims, boolean keepDims, DataType outType) {
        final boolean previousHelpers = Nd4j.getEnvironment().helpersAllowed();
        Nd4j.getEnvironment().allowHelpers(false);
        try {
            final INDArray z = Nd4j.create(outType, x.shape());
            Nd4j.exec(DynamicCustomOp.builder("reduce_prod_bp").addInputs(x, g).addOutputs(z)
                    .addIntegerArguments(dims).addBooleanArguments(keepDims).build());
            return z;
        } finally {
            Nd4j.getEnvironment().allowHelpers(previousHelpers);
        }
    }

    static INDArray exec(String op, long[] iArgs, INDArray... inputs) {
        final boolean previousHelpers = Nd4j.getEnvironment().helpersAllowed();
        Nd4j.getEnvironment().allowHelpers(false);
        try {
            return Nd4j.exec(DynamicCustomOp.builder(op).addInputs(inputs).addIntegerArguments(iArgs).build())[0];
        } finally {
            Nd4j.getEnvironment().allowHelpers(previousHelpers);
        }
    }

    /** kReduceProdBpGraph's nodes, in order, through the native ops they name. */
    static INDArray recipe(INDArray x, INDArray g, long[] dims, DataType outType) {
        final int rank = x.rank();
        final long[] shape = x.shape();
        final boolean[] reduced = reducedAxes(dims, rank);
        final long[] perm = new long[rank];
        int p = 0;
        for (int a = 0; a < rank; ++a) if (!reduced[a]) perm[p++] = a;
        for (int a = 0; a < rank; ++a) if (reduced[a]) perm[p++] = a;
        final long[] inverse = new long[rank];
        for (int i = 0; i < rank; ++i) inverse[(int) perm[i]] = i;
        final long[] permutedDims = new long[rank];
        for (int i = 0; i < rank; ++i) permutedDims[i] = shape[(int) perm[i]];
        long depth = 1;
        for (int a = 0; a < rank; ++a) if (reduced[a]) depth *= shape[a];
        final long rows = length(shape) / depth;

        final INDArray cast = x.castTo(outType);
        final INDArray moved = exec("transpose", perm, cast);
        final INDArray flat = moved.dup('c').reshape('c', rows, depth);
        final INDArray before = exec("cumprod", new long[] {1, 0, 1}, flat);
        final INDArray after = exec("cumprod", new long[] {1, 1, 1}, flat);
        final INDArray others = exec("multiply", new long[0], before, after);
        final INDArray gRows = g.castTo(outType).dup('c').reshape('c', rows, 1);
        final INDArray scaled = exec("multiply", new long[0], others, gRows);
        final INDArray back = scaled.dup('c').reshape('c', permutedDims);
        return exec("transpose", inverse, back).dup('c');
    }

    static Stream<Arguments> typeCases() {
        final List<Arguments> cases = new ArrayList<>();
        for (DataType in : INPUT_TYPES)
            for (DataType out : OUTPUT_TYPES)
                for (DataType grad : GRAD_TYPES) cases.add(Arguments.of(in, grad, out));
        return cases.stream();
    }

    @ParameterizedTest(name = "reduce_prod_bp/{0},{1}->{2}")
    @MethodSource("typeCases")
    void compositeRecipeMatchesNativeReduceProdBp(DataType inType, DataType gradType, DataType outType) {
        for (DimsCase c : dimsCases())
            for (boolean keepDims : new boolean[] {false, true})
                for (Pattern pattern : Pattern.values())
                    for (Layout layout : Layout.values()) {
                        final INDArray x = input(values((int) length(c.shape), pattern), inType, c.shape, layout);
                        // gradO follows the input's layout: an F-order gradO in the squeezed or keepDims shape is
                        // only unit-extent reshaped by native, so its logical order is node 7's.
                        final INDArray gradC = gradO(gradOShape(c.shape, c.dims, keepDims), gradType);
                        final INDArray g = layout == Layout.F && gradC.rank() > 0 ? gradC.dup('f') : gradC;
                        final String context = "reduce_prod_bp/" + inType + "," + gradType + "->" + outType + "/" + c
                                + "/keepDims=" + keepDims + "/" + pattern + "/" + layout;
                        final INDArray expected = nativeProdBp(x, g, c.dims, keepDims, outType);
                        KernelCatalogComparison.assertBitExact(context, expected, recipe(x, g, c.dims, outType));
                    }
    }
}
