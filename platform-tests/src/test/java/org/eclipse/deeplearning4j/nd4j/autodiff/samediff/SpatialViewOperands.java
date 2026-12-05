/* ******************************************************************************
 * Copyright (c) Eclipse Deeplearning4j contributors.
 * This program and the accompanying materials are made available under the
 * terms of the Apache License, Version 2.0 which is available at
 * https://www.apache.org/licenses/LICENSE-2.0.
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/
package org.eclipse.deeplearning4j.nd4j.autodiff.samediff;

import org.nd4j.common.util.ArrayUtil;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.api.ops.OpContext;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.indexing.INDArrayIndex;
import org.nd4j.linalg.indexing.NDArrayIndex;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.function.UnaryOperator;

import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Operand layouts for the affine_grid / grid_sample view witnesses ({@link GridSampleViewNativeGoldenTest},
 * {@link GridSampleViewLaneParityTest}). Every layout carries the same logical shape and values; only the memory
 * behind them differs. A view is cut from backing storage first filled with a sentinel, then its logical elements are
 * assigned, so an element read from outside the view returns the sentinel instead of a plausible neighbour.
 */
final class SpatialViewOperands {
    /**
     * {@code PERMUTED}: the last two axes swapped over a stored transpose. {@code STRIDED}: every other element of the
     * innermost axis. {@code OFFSET}: an interior block (axis 0 from 1, the last two axes from 1 and 2), so the view
     * starts past its buffer's first element and its rows are padded. {@code CHANNELS_MOVED}: one logical axis stored at
     * another position (NHWC storage seen as NCHW for the input, a component-major grid seen as [N, ..., k], a
     * batch-innermost theta).
     */
    enum Layout { CONTIGUOUS, PERMUTED, STRIDED, OFFSET, CHANNELS_MOVED }

    /** A view and the backing storage it was cut from. */
    static final class Operand {
        final INDArray backing;
        final INDArray view;
        private final UnaryOperator<INDArray> cut;

        private Operand(INDArray backing, INDArray view, UnaryOperator<INDArray> cut) {
            this.backing = backing;
            this.view = view;
            this.cut = cut;
        }

        /** The same cut applied to another array of the backing's shape. */
        INDArray cutOf(INDArray storage) {
            return cut.apply(storage);
        }
    }

    private SpatialViewOperands() {
    }

    static long length(long[] shape) {
        long n = 1;
        for (long extent : shape) n *= extent;
        return n;
    }

    /**
     * A view of logical {@code shape} in {@code layout}, cut from storage filled with {@code fill}. When {@code values}
     * is not null the view's elements are assigned it (row-major over the logical shape). For {@code CHANNELS_MOVED} the
     * logical axis {@code movedFrom} is stored at position {@code movedTo}.
     */
    static Operand operand(double[] values, DataType dtype, Layout layout, long[] shape, double fill, int movedFrom,
                           int movedTo) {
        final int rank = shape.length;
        final long[] stored = shape.clone();
        final UnaryOperator<INDArray> cut;
        switch (layout) {
            case CONTIGUOUS:
                cut = a -> a;
                break;
            case PERMUTED: {
                stored[rank - 2] = shape[rank - 1];
                stored[rank - 1] = shape[rank - 2];
                final long[] axes = new long[rank];
                for (int a = 0; a < rank; ++a) axes[a] = a;
                axes[rank - 2] = rank - 1;
                axes[rank - 1] = rank - 2;
                cut = a -> a.permute(axes);
                break;
            }
            case STRIDED: {
                stored[rank - 1] = 2 * shape[rank - 1];
                final long wide = stored[rank - 1];
                // Fresh index objects per cut: an index resolves against the array it is applied to.
                cut = a -> {
                    final INDArrayIndex[] index = new INDArrayIndex[rank];
                    for (int axis = 0; axis < rank - 1; ++axis) index[axis] = NDArrayIndex.all();
                    index[rank - 1] = NDArrayIndex.interval(0L, 2L, wide);
                    return a.get(index);
                };
                break;
            }
            case OFFSET: {
                stored[0] = shape[0] + 1;
                stored[rank - 2] = shape[rank - 2] + 1;
                stored[rank - 1] = shape[rank - 1] + 2;
                final long[] ends = stored.clone();
                cut = a -> {
                    final INDArrayIndex[] index = new INDArrayIndex[rank];
                    for (int axis = 0; axis < rank; ++axis) index[axis] = NDArrayIndex.all();
                    index[0] = NDArrayIndex.interval(1L, ends[0]);
                    index[rank - 2] = NDArrayIndex.interval(1L, ends[rank - 2]);
                    index[rank - 1] = NDArrayIndex.interval(2L, ends[rank - 1]);
                    return a.get(index);
                };
                break;
            }
            case CHANNELS_MOVED: {
                final List<Integer> order = new ArrayList<>();
                for (int a = 0; a < rank; ++a)
                    if (a != movedFrom) order.add(a);
                order.add(movedTo, movedFrom);
                final long[] axes = new long[rank];
                for (int j = 0; j < rank; ++j) {
                    stored[j] = shape[order.get(j)];
                    axes[order.get(j)] = j;
                }
                cut = a -> a.permute(axes);
                break;
            }
            default:
                throw new IllegalStateException("unhandled layout " + layout);
        }
        final INDArray backing = Nd4j.create(dtype, stored).assign(fill);
        final INDArray view = cut.apply(backing);
        if (values != null) view.assign(Nd4j.createFromArray(values).castTo(dtype).reshape(shape));
        return new Operand(backing, view, cut);
    }

    /** A non-contiguous layout must really reach the op non-contiguous, else the case proves nothing about strides. */
    static void requireLayout(Operand operand, Layout layout, String context) {
        if (layout == Layout.CONTIGUOUS) return;
        final INDArray x = operand.view;
        assertFalse(Arrays.equals(x.stride(), ArrayUtil.calcStrides(x.shape())),
                context + ": the " + layout + " operand has C-contiguous strides " + Arrays.toString(x.stride()));
        if (layout == Layout.OFFSET)
            assertTrue(x.offset() > 0, context + ": the OFFSET operand starts at its buffer's first element");
    }

    /** Every backing element outside the view still holds {@code fill}: the op wrote only the elements it names. */
    static void assertUntouchedOutside(Operand operand, double fill, String context) {
        final INDArray copy = operand.backing.dup('c');
        operand.cutOf(copy).assign(fill);
        final INDArray expected = Nd4j.create(copy.dataType(), copy.shape()).assign(fill);
        KernelCatalogComparison.assertBitExact(context + ": an element outside the output view was written", expected,
                copy);
    }

    /** The op run natively with the platform helpers off, writing {@code output} (which may be a view). */
    static void execNative(String op, INDArray[] inputs, long[] iArgs, INDArray output) {
        final DynamicCustomOp call = DynamicCustomOp.builder(op).addInputs(inputs).build();
        call.addIArgument(iArgs);
        try (OpContext ctx = Nd4j.getExecutioner().buildContext()) {
            ctx.allowHelpers(false);
            ctx.setInputArrays(inputs);
            ctx.setOutputArrays(output);
            ctx.setIArguments(iArgs);
            Nd4j.exec(call, ctx);
        } catch (Exception e) {
            throw new IllegalStateException(op + ": native execution failed", e);
        }
    }

    /** Input samples: multiples of 1/8 in [-1.75, 1.75], exact in every float storage type. */
    static double[] sampleValues(long length, int seed) {
        final double[] out = new double[(int) length];
        for (int i = 0; i < out.length; ++i) out[i] = ((i * 37 + seed) % 29 - 14) * 0.125;
        return out;
    }

    /** Grid coordinates: multiples of 1/16 in [-1.25, 1.25], so every padding mode sees points outside [-1, 1]. */
    static double[] gridValues(long length, int seed) {
        final double[] out = new double[(int) length];
        for (int i = 0; i < out.length; ++i) out[i] = ((i * 13 + seed) % 41 - 20) * 0.0625;
        return out;
    }

    /** theta coefficients: multiples of 1/16 in [-0.5625, 0.8125]. */
    static double[] thetaValues(long length) {
        final double[] out = new double[(int) length];
        for (int i = 0; i < out.length; ++i) out[i] = ((i * 7) % 23 - 9) * 0.0625;
        return out;
    }
}
