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
import java.util.stream.Stream;

/**
 * Witness for the reduce_max_bp / reduce_min_bp composites ({@code kReduceMaxBpGraph} / {@code kReduceMinBpGraph},
 * RowGraph.cpp; P5 ruling B): native {@code reduce_max_bp} / {@code reduce_min_bp} against the graph's own node recipe
 * run through the native ops its nodes name -- transpose to {@code [K..., R...]}, reshape to {@code [-1, P]},
 * {@code argmax} / {@code argmin} over the last axis, {@code onehot} of depth P cast to BOOL, gradO cast to gradI's type
 * and reshaped to {@code [-1, 1]}, {@code Where(onehot, gradO, zeros_as)}, the reshape back and the inverse transpose --
 * compared bit for bit.
 *
 * <p>The inputs hold NaNs (the first NaN wins), ties (the earlier element wins), both signed zeros and an all
 * {@code -inf} input, over float, integer and BOOL types. The gradients hold negative values, {@code -0} and NaN, the
 * values a multiply by the one-hot would get wrong ({@code g * 0} is {@code -0} or NaN where native writes {@code +0}).
 * gradO arrives squeezed (rank {@code r - |R|}, a scalar when every axis is reduced) and with keepDims, of gradI's type,
 * DOUBLE or INT32, and both operands arrive C-order, F-order and as a non-contiguous view.
 */
class ReduceMaxMinBpCompositeRecipeTest {
    static final String[] OPS = {"reduce_max_bp", "reduce_min_bp"};
    static final DataType[] X_TYPES = {DataType.FLOAT, DataType.DOUBLE, DataType.HALF, DataType.BFLOAT16,
            DataType.INT32, DataType.INT64, DataType.BOOL};
    static final DataType[] GRAD_I_TYPES = {DataType.FLOAT, DataType.DOUBLE, DataType.HALF, DataType.BFLOAT16};

    static List<IsMaxCompositeRecipeTest.DimsCase> dimsCases() {
        final List<IsMaxCompositeRecipeTest.DimsCase> cases = new ArrayList<>();
        final long[] r3 = {2, 3, 4};
        cases.add(new IsMaxCompositeRecipeTest.DimsCase(r3, 0, 2));
        cases.add(new IsMaxCompositeRecipeTest.DimsCase(r3, 2, 0));
        cases.add(new IsMaxCompositeRecipeTest.DimsCase(r3, -1));
        cases.add(new IsMaxCompositeRecipeTest.DimsCase(r3, -1, 0));
        cases.add(new IsMaxCompositeRecipeTest.DimsCase(r3));
        cases.add(new IsMaxCompositeRecipeTest.DimsCase(r3, 0, 1, 2));
        cases.add(new IsMaxCompositeRecipeTest.DimsCase(r3, 1));
        cases.add(new IsMaxCompositeRecipeTest.DimsCase(r3, 0, 0));
        final long[] r1 = {5};
        cases.add(new IsMaxCompositeRecipeTest.DimsCase(r1, 0));
        cases.add(new IsMaxCompositeRecipeTest.DimsCase(r1));
        final long[] r2 = {3, 4};
        cases.add(new IsMaxCompositeRecipeTest.DimsCase(r2, 1));
        cases.add(new IsMaxCompositeRecipeTest.DimsCase(r2, -2));
        cases.add(new IsMaxCompositeRecipeTest.DimsCase(new long[] {2, 1, 3, 2}, 1, 3));
        return cases;
    }

    static boolean[] reduced(int rank, long[] dims) {
        final boolean[] out = new boolean[rank];
        if (dims.length == 0) Arrays.fill(out, true);
        for (long d : dims) out[(int) (d < 0 ? d + rank : d)] = true;
        return out;
    }

    /** gradO's shape: the kept axes (squeezed), or every axis with the reduced ones at 1 (keepDims). */
    static long[] gradOShape(long[] shape, long[] dims, boolean keepDims) {
        final boolean[] r = reduced(shape.length, dims);
        final List<Long> out = new ArrayList<>();
        for (int a = 0; a < shape.length; ++a) {
            if (!r[a]) out.add(shape[a]);
            else if (keepDims) out.add(1L);
        }
        final long[] result = new long[out.size()];
        for (int i = 0; i < result.length; ++i) result[i] = out.get(i);
        return result;
    }

    /** Gradient values: a spread of both signs, every 4th a -0 and, when allowed, every 6th a NaN. */
    static double[] gradValues(int length, boolean allowNaN) {
        final double[] out = new double[length];
        for (int i = 0; i < length; ++i) {
            double v = (((i * 5) % 7) - 3) * 0.75;
            if (i % 4 == 1) v = -0.0;
            if (allowNaN && i % 6 == 3) v = Double.NaN;
            out[i] = v;
        }
        return out;
    }

    static INDArray gradO(double[] values, DataType type, long[] shape, IsMaxCompositeRecipeTest.Layout layout) {
        if (shape.length == 0) return Nd4j.scalar(values[0]).castTo(type);
        return IsMaxCompositeRecipeTest.input(values, type, shape, layout);
    }

    /** The op run natively with the platform helpers off, into a gradI of {@code gradIType}. */
    static INDArray nativeBp(String op, INDArray x, INDArray g, long[] dims, DataType gradIType) {
        final boolean previousHelpers = Nd4j.getEnvironment().helpersAllowed();
        Nd4j.getEnvironment().allowHelpers(false);
        try {
            final INDArray gradI = Nd4j.create(gradIType, x.shape());
            Nd4j.exec(DynamicCustomOp.builder(op).addInputs(x, g).addOutputs(gradI).addIntegerArguments(dims).build());
            return gradI;
        } finally {
            Nd4j.getEnvironment().allowHelpers(previousHelpers);
        }
    }

    static INDArray where(INDArray condition, INDArray x, INDArray y) {
        final boolean previousHelpers = Nd4j.getEnvironment().helpersAllowed();
        Nd4j.getEnvironment().allowHelpers(false);
        try {
            return Nd4j.exec(DynamicCustomOp.builder("Where").addInputs(condition, x, y).build())[0];
        } finally {
            Nd4j.getEnvironment().allowHelpers(previousHelpers);
        }
    }

    /** The graph's nodes, in order, through the native ops they name. */
    static INDArray recipe(String op, INDArray x, INDArray g, long[] dims, DataType gradIType) {
        final String indexOp = "reduce_max_bp".equals(op) ? "argmax" : "argmin";
        final int rank = x.rank();
        final long[] shape = x.shape();
        final boolean[] r = reduced(rank, dims);
        final long[] perm = new long[rank];
        int p = 0;
        for (int a = 0; a < rank; ++a) if (!r[a]) perm[p++] = a;
        for (int a = 0; a < rank; ++a) if (r[a]) perm[p++] = a;
        final long[] inverse = new long[rank];
        for (int i = 0; i < rank; ++i) inverse[(int) perm[i]] = i;
        final long[] permutedDims = new long[rank];
        for (int i = 0; i < rank; ++i) permutedDims[i] = shape[(int) perm[i]];
        long depth = 1;
        for (int a = 0; a < rank; ++a) if (r[a]) depth *= shape[a];
        final long tensors = x.length() / depth;

        final INDArray moved = IsMaxCompositeRecipeTest.exec("transpose", x, perm);
        final INDArray rows = moved.dup('c').reshape('c', tensors, depth);
        final INDArray winner = IsMaxCompositeRecipeTest.exec(indexOp, rows, new long[] {-1}, false);
        final INDArray hot = IsMaxCompositeRecipeTest.exec("onehot", winner, new long[] {-1, depth});
        final INDArray picked = hot.castTo(DataType.BOOL);
        final INDArray gRows = g.castTo(gradIType).dup('c').reshape('c', tensors, 1);
        final INDArray zero = IsMaxCompositeRecipeTest.exec("zeros_as", gRows, new long[0]);
        final INDArray scattered = where(picked, gRows, zero);
        final INDArray back = IsMaxCompositeRecipeTest.exec("transpose",
                scattered.dup('c').reshape('c', permutedDims), inverse);
        return back.dup('c');
    }

    static Stream<Arguments> typeCases() {
        final List<Arguments> cases = new ArrayList<>();
        for (String op : OPS)
            for (DataType x : X_TYPES)
                for (DataType gradI : GRAD_I_TYPES)
                    for (DataType gradO : new DataType[] {gradI, DataType.DOUBLE, DataType.INT32}) {
                        if (gradO == DataType.DOUBLE && gradI == DataType.DOUBLE) continue;
                        cases.add(Arguments.of(op, x, gradI, gradO));
                    }
        return cases.stream();
    }

    @ParameterizedTest(name = "{0}/{1}/gradI {2}/gradO {3}")
    @MethodSource("typeCases")
    void compositeRecipeMatchesNative(String op, DataType xType, DataType gradIType, DataType gradOType) {
        for (IsMaxCompositeRecipeTest.DimsCase c : dimsCases())
            for (IsMaxCompositeRecipeTest.Pattern pattern : IsMaxCompositeRecipeTest.Pattern.values()) {
                if (!IsMaxCompositeRecipeTest.isFloat(xType) && pattern != IsMaxCompositeRecipeTest.Pattern.TIES)
                    continue;
                for (IsMaxCompositeRecipeTest.Layout layout : IsMaxCompositeRecipeTest.Layout.values())
                    for (boolean keepDims : new boolean[] {false, true}) {
                        final INDArray x = IsMaxCompositeRecipeTest.input(IsMaxCompositeRecipeTest.values(
                                (int) IsMaxCompositeRecipeTest.length(c.shape), pattern), xType, c.shape, layout);
                        final long[] gShape = gradOShape(c.shape, c.dims, keepDims);
                        final INDArray g = gradO(gradValues((int) IsMaxCompositeRecipeTest.length(gShape),
                                IsMaxCompositeRecipeTest.isFloat(gradOType)), gradOType, gShape, layout);
                        final String context = op + "/" + xType + "/gradI " + gradIType + "/gradO " + gradOType + "/"
                                + c + "/" + pattern + "/" + layout + (keepDims ? "/keepDims" : "/squeezed");
                        final INDArray expected = nativeBp(op, x, g, c.dims, gradIType);
                        KernelCatalogComparison.assertBitExact(context, expected, recipe(op, x, g, c.dims, gradIType));
                    }
            }
    }
}
