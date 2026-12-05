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
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.indexing.INDArrayIndex;
import org.nd4j.linalg.indexing.NDArrayIndex;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.function.IntToDoubleFunction;

import static org.junit.jupiter.api.Assertions.assertFalse;

/**
 * deformable_conv2d calls shared by {@link DeformableConv2dNativeGoldenTest} (native against an independent Java
 * emulation of the helpers' formula) and {@link DeformableConv2dLaneParityTest} (every compiled lane against native,
 * bit for bit).
 *
 * <p>The emulation restates helpers/cpu/deformable_conv.cpp and helpers/cuda/deformable_conv.cu as they stood before the
 * shared sample (SpatialSamplingPrimitives.h's sdDeformableBilinearSample) replaced their own bilinearInterpolate*: the
 * position in double, the bounds gate, floor, the fractions narrowed to AccT once, the four corners in order, each
 * term {@code (wy * wx) * sample} folded left to right in AccT, the mask product, then {@code sum + value * weight}
 * over kh, kw, then ic, seeded with the bias, narrowed to T once. AccT is DOUBLE for DOUBLE storage and FLOAT
 * otherwise (simdOps::AggregateType). A float AccT operation is computed in double and rounded to float: for +, - and
 * * of two floats that is the correctly rounded float result (53 >= 2 * 24 + 2 bits).
 */
final class DeformableConv2dCases {
    private DeformableConv2dCases() {
    }

    static final DataType[] FLOATS = {DataType.FLOAT, DataType.DOUBLE, DataType.HALF, DataType.BFLOAT16};

    /** Which optional operands a call wires. MASK_ONLY holds input 3 open with an empty bias, as the Java op does. */
    enum Optional { NONE, BIAS, MASK_ONLY, BIAS_AND_MASK }

    /**
     * The witness calls (each a 1 x 1 or 1 x 2 kernel over one channel, NCHW, no bias):
     * <ul>
     *   <li>GATE_ROUNDING: I = 6 with H = 6 and an infinite corner on row 5. The y offset is -2^-60 (-2^-24 at HALF,
     *       its smallest subnormal): in double 6 - 2^-60 rounds to 6, so native gates the sample to 0, where an exact
     *       sum would sample row 5's infinity; 6 - 2^-24 stays below 6 in double but rounds to 6 in FLOAT.</li>
     *   <li>FLOOR_ROUNDING: I = 5 with the y offset the storage type's largest value below 1 (1 - 2^-24 at FLOAT,
     *       1 - 2^-11 at HALF, 1 - 2^-8 at BFLOAT16, 1 - 2^-53 at DOUBLE): native floors 6 - eps to 5, where a
     *       sum rounded to FLOAT floors 6.</li>
     *   <li>EXACT_SUM_CONTROL: the same call with a y offset of 0.25, whose every position is exact.</li>
     *   <li>CONTRACTION: two taps whose products cancel, so the fold's last {@code sum + value * weight} is 0 in
     *       native's separately rounded arithmetic and the product's rounding error when contracted into one fma.</li>
     * </ul>
     * The double-rounding witnesses run I = oh = 0..7 over H = 8 (a 1 x 1 kernel, no padding) with every y offset
     * equal, over an input whose even rows hold a large value and whose odd rows hold 0, so the fraction of every odd
     * output row multiplies a large corner and any difference in it shows:
     * <ul>
     *   <li>DOUBLE_DROPS_OFFSET: offset 2^-60. I = 0 keeps it (the sum is exact), every I >= 1 rounds it away in
     *       double (ly = 0), where an exact sum would weight the large corner by 2^-60.</li>
     *   <li>TIE_ROUNDS_UP: offset 3 * 2^-53. I = 1 is a tie in double that rounds to the even 1 + 2^-51; I = 2, 3
     *       round up to + 2^-51; I >= 4 round down to the integer.</li>
     *   <li>TIE_ROUNDS_DOWN: offset 2^-53. I = 1 is a tie that rounds to the even 1.0 (ly = 0).</li>
     *   <li>NAN_OFFSET: every y offset NaN. Native's gate does not exclude it, its fraction is NaN, and every output is
     *       NaN.</li>
     *   <li>HUGE_OFFSETS: the y offsets cycle through +inf, -inf, 2^42 + 2^19, -(2^42 + 2^19) and an in-range 0.25:
     *       the infinite and huge ones are outside on their own side (the compiled lanes' 2^42 clamp keeps them there),
     *       the in-range one is the control.</li>
     * </ul>
     * HALF cannot hold an offset below 2^-24, so its double-rounding witnesses hold 0 or 2^-24 and are exact controls;
     * BFLOAT16 holds 2^-60, 3 * 2^-53 and 2^-53 exactly. HALF and BFLOAT16 round 2^42 + 2^19 to 2^42 or overflow it to
     * infinity, outside either way.
     */
    enum Witness {
        GATE_ROUNDING, FLOOR_ROUNDING, EXACT_SUM_CONTROL, CONTRACTION, DOUBLE_DROPS_OFFSET, TIE_ROUNDS_UP,
        TIE_ROUNDS_DOWN, NAN_OFFSET, HUGE_OFFSETS
    }

    /** One call's geometry: the op's 11 iArgs and its extents. */
    static final class Geometry {
        final String name;
        final int batch, inC, outC, h, w, kH, kW, sH, sW, pH, pW, dH, dW, groups, offsetGroups;
        final boolean nchw;

        Geometry(String name, int batch, int inC, int outC, int h, int w, int kH, int kW, int sH, int sW, int pH,
                 int pW, int dH, int dW, int groups, int offsetGroups, boolean nchw) {
            this.name = name;
            this.batch = batch;
            this.inC = inC;
            this.outC = outC;
            this.h = h;
            this.w = w;
            this.kH = kH;
            this.kW = kW;
            this.sH = sH;
            this.sW = sW;
            this.pH = pH;
            this.pW = pW;
            this.dH = dH;
            this.dW = dW;
            this.groups = groups;
            this.offsetGroups = offsetGroups;
            this.nchw = nchw;
        }

        Geometry layout(boolean channelsFirst) {
            return new Geometry(name, batch, inC, outC, h, w, kH, kW, sH, sW, pH, pW, dH, dW, groups, offsetGroups,
                    channelsFirst);
        }

        int oH() {
            return (h + 2 * pH - dH * (kH - 1) - 1) / sH + 1;
        }

        int oW() {
            return (w + 2 * pW - dW * (kW - 1) - 1) / sW + 1;
        }

        int taps() {
            return kH * kW;
        }

        long[] inputShape() {
            return nchw ? new long[] {batch, inC, h, w} : new long[] {batch, h, w, inC};
        }

        long[] weightShape() {
            return new long[] {outC, inC / groups, kH, kW};
        }

        long[] offsetShape() {
            return new long[] {batch, 2L * taps() * offsetGroups, oH(), oW()};
        }

        long[] maskShape() {
            return new long[] {batch, (long) taps() * offsetGroups, oH(), oW()};
        }

        long[] outputShape() {
            return nchw ? new long[] {batch, outC, oH(), oW()} : new long[] {batch, oH(), oW(), outC};
        }

        long[] iArgs() {
            return new long[] {kH, kW, sH, sW, pH, pW, dH, dW, groups, offsetGroups, nchw ? 1 : 0};
        }

        @Override
        public String toString() {
            return name + (nchw ? "/NCHW" : "/NHWC");
        }
    }

    /** Grouped with two offset groups, padded, 3 x 3 (the mixed-type test's geometry). */
    static final Geometry GROUPED = new Geometry("grouped", 2, 4, 4, 6, 7, 3, 3, 1, 1, 1, 1, 1, 1, 2, 2, true);
    /** Ungrouped, three offset groups of one channel, a 2 x 3 kernel, stride (2, 1), padding (0, 2), dilation (2, 1). */
    static final Geometry STRIDED_DILATED =
            new Geometry("strided-dilated", 1, 3, 2, 7, 6, 2, 3, 2, 1, 0, 2, 2, 1, 1, 3, true);
    static final Geometry[] GEOMETRIES = {GROUPED, STRIDED_DILATED};

    /** One call: its operands in the op's input order. bias and mask are null when absent. */
    static final class Call {
        final String name;
        final Geometry geometry;
        final DataType dtype;
        final INDArray input, weights, offsets, bias, mask;

        Call(String name, Geometry geometry, DataType dtype, INDArray input, INDArray weights, INDArray offsets,
             INDArray bias, INDArray mask) {
            this.name = name;
            this.geometry = geometry;
            this.dtype = dtype;
            this.input = input;
            this.weights = weights;
            this.offsets = offsets;
            this.bias = bias;
            this.mask = mask;
        }

        /** input, weights, offsets, then the bias (an empty one when only a mask is wired), then the mask. */
        INDArray[] inputs() {
            final List<INDArray> list = new ArrayList<>(Arrays.asList(input, weights, offsets));
            if (bias != null) list.add(bias);
            else if (mask != null) list.add(Nd4j.empty(dtype));
            if (mask != null) list.add(mask);
            return list.toArray(new INDArray[0]);
        }

        @Override
        public String toString() {
            return name + "/" + geometry + "/" + dtype;
        }
    }

    // ---- operands ------------------------------------------------------------------------------------------------

    static long length(long[] shape) {
        long n = 1;
        for (long extent : shape) n *= extent;
        return n;
    }

    /** Deterministic values: {@code ((i * step) % modulus) * scale + lo}, neighbours differ and fractions are not dyadic. */
    static double[] values(long[] shape, int step, int modulus, double scale, double lo) {
        final double[] v = new double[(int) length(shape)];
        for (int i = 0; i < v.length; i++) v[i] = ((i * (long) step) % modulus) * scale + lo;
        return v;
    }

    /**
     * An operand of logical {@code shape} holding {@code values} at {@code dtype}: C-contiguous, or (strided) the even
     * slices of an axis-0-doubled array whose odd slices hold NaN, so a read that ignores the view's strides shows.
     */
    static INDArray operand(double[] values, DataType dtype, boolean strided, long... shape) {
        final INDArray dense = Nd4j.createFromArray(values).castTo(dtype).reshape(shape);
        if (!strided) return dense;
        final long[] wide = shape.clone();
        wide[0] *= 2;
        final INDArray backing = Nd4j.create(dtype, wide).assign(Double.NaN);
        final INDArrayIndex[] index = new INDArrayIndex[shape.length];
        index[0] = NDArrayIndex.interval(0L, 2L, wide[0]);
        for (int a = 1; a < shape.length; ++a) index[a] = NDArrayIndex.all();
        final INDArray view = backing.get(index);
        view.assign(dense);
        assertFalse(Arrays.equals(view.stride(), ArrayUtil.calcStrides(view.shape())),
                "a strided operand must reach the op with non-C-contiguous strides, got " + Arrays.toString(view.stride()));
        return view;
    }

    /** A general call: inputs in [-2.9, 3.0), weights in [-1.2, 1.3), offsets in [-2, 2) (some samples fall outside). */
    static Call call(Geometry g, DataType dtype, Optional optional, boolean strided) {
        final INDArray x = operand(values(g.inputShape(), 37, 101, 1.0 / 17.0, -2.9), dtype, strided, g.inputShape());
        final INDArray w = operand(values(g.weightShape(), 11, 23, 1.0 / 9.0, -1.2), dtype, strided, g.weightShape());
        final INDArray offsets =
                operand(values(g.offsetShape(), 13, 29, 1.0 / 7.0, -2.0), dtype, strided, g.offsetShape());
        final boolean withBias = optional == Optional.BIAS || optional == Optional.BIAS_AND_MASK;
        final boolean withMask = optional == Optional.MASK_ONLY || optional == Optional.BIAS_AND_MASK;
        final long[] biasShape = {g.outC};
        final INDArray bias = withBias ? operand(values(biasShape, 3, 7, 0.25, -0.5), dtype, strided, biasShape) : null;
        final INDArray mask = withMask ? operand(values(g.maskShape(), 7, 11, 0.1, 0.0), dtype, strided, g.maskShape())
                : null;
        return new Call(optional + (strided ? "/strided" : ""), g, dtype, x, w, offsets, bias, mask);
    }

    /** The witness call {@code witness} at {@code dtype} (see {@link Witness}). */
    static Call witness(Witness witness, DataType dtype) {
        switch (witness) {
            case GATE_ROUNDING: {
                // 1 x 1 kernel, padding 1: oH = 8, I = oh - 1 runs -1..6 over H = 6; oW = 5 over W = 3.
                final Geometry g = new Geometry("gate", 1, 1, 1, 6, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, true);
                final double below = dtype == DataType.HALF ? -Math.scalb(1.0, -24) : -Math.scalb(1.0, -60);
                final double[] input = values(g.inputShape(), 5, 13, 0.375, -2.0);
                input[5 * 3] = Double.POSITIVE_INFINITY;  // row 5, column 0
                return positionCall(witness.name(), g, dtype, input, below);
            }
            case FLOOR_ROUNDING:
            case EXACT_SUM_CONTROL: {
                // 1 x 1 kernel, no padding: I = oh runs 0..7 over H = 8, so I = 5 samples rows 5 and 6.
                final Geometry g = new Geometry("floor", 1, 1, 1, 8, 3, 1, 1, 1, 1, 0, 0, 1, 1, 1, 1, true);
                final double offset = witness == Witness.EXACT_SUM_CONTROL ? 0.25 : 1.0 - largestBelowOneGap(dtype);
                return positionCall(witness.name(), g, dtype, values(g.inputShape(), 5, 13, 0.375, -2.0), offset);
            }
            case CONTRACTION:
                return contraction(dtype);
            case DOUBLE_DROPS_OFFSET:
                return doubleRoundingCall(witness, dtype, i -> Math.scalb(1.0, -60));
            case TIE_ROUNDS_UP:
                return doubleRoundingCall(witness, dtype, i -> 3.0 * Math.scalb(1.0, -53));
            case TIE_ROUNDS_DOWN:
                return doubleRoundingCall(witness, dtype, i -> Math.scalb(1.0, -53));
            case NAN_OFFSET:
                return doubleRoundingCall(witness, dtype, i -> Double.NaN);
            case HUGE_OFFSETS: {
                final double huge = Math.scalb(1.0, 42) + Math.scalb(1.0, 19);
                final double[] cycle = {Double.POSITIVE_INFINITY, Double.NEGATIVE_INFINITY, huge, -huge, 0.25};
                return doubleRoundingCall(witness, dtype, i -> cycle[i % cycle.length]);
            }
            default:
                throw new IllegalStateException("unhandled witness " + witness);
        }
    }

    /**
     * I = oh = 0..7 over H = 8 (a 1 x 1 kernel, no padding), the y offset of output position i (row-major over oH x oW)
     * {@code yOffsetAt(i)}; even input rows hold a large value (1e30, 3e4 at HALF, so the 1.5 weight stays finite) and
     * odd rows 0.
     */
    private static Call doubleRoundingCall(Witness witness, DataType dtype, IntToDoubleFunction yOffsetAt) {
        final Geometry g = new Geometry("double-rounding", 1, 1, 1, 8, 3, 1, 1, 1, 1, 0, 0, 1, 1, 1, 1, true);
        final double large = dtype == DataType.HALF ? 3.0e4 : 1.0e30;
        final double[] input = new double[(int) length(g.inputShape())];
        for (int row = 0; row < g.h; ++row)
            for (int column = 0; column < g.w; ++column)
                input[row * g.w + column] = row % 2 == 0 ? large * (1 + column) / 4.0 : 0.0;
        return positionCall(witness.name(), g, dtype, input, yOffsetAt);
    }

    /** 1 - (the largest value below 1 in {@code dtype}). */
    private static double largestBelowOneGap(DataType dtype) {
        switch (dtype) {
            case DOUBLE:
                return Math.scalb(1.0, -53);
            case FLOAT:
                return Math.scalb(1.0, -24);
            case HALF:
                return Math.scalb(1.0, -11);
            case BFLOAT16:
                return Math.scalb(1.0, -8);
            default:
                throw new IllegalArgumentException("not a float storage type: " + dtype);
        }
    }

    /** A one-channel, one-tap call: every y offset {@code yOffset}, every x offset 0.25, weight 1.5. */
    private static Call positionCall(String name, Geometry g, DataType dtype, double[] input, double yOffset) {
        return positionCall(name, g, dtype, input, i -> yOffset);
    }

    /** A one-channel, one-tap call: y offset {@code yOffsetAt(i)} at output position i, every x offset 0.25, weight 1.5. */
    private static Call positionCall(String name, Geometry g, DataType dtype, double[] input,
                                     IntToDoubleFunction yOffsetAt) {
        final double[] offsets = new double[(int) length(g.offsetShape())];
        final int plane = g.oH() * g.oW();
        for (int i = 0; i < plane; ++i) {
            offsets[i] = yOffsetAt.applyAsDouble(i);
            offsets[plane + i] = 0.25;
        }
        final double[] weight = {1.5};
        return new Call(name, g, dtype, operand(input, dtype, false, g.inputShape()), operand(weight, dtype, false,
                g.weightShape()), operand(offsets, dtype, false, g.offsetShape()), null, null);
    }

    /**
     * Two taps (a 1 x 2 kernel) whose products cancel: tap 0 adds -fl(v * w) and tap 1 adds v * w, so native's
     * separately rounded fold ends at +0 while a contracted one, fma(v, w, -fl(v * w)), ends at the product's rounding
     * error. DOUBLE samples integral positions (value = a = 1 + 3 * 2^-27, whose square is inexact in double). The
     * float accumulator types sample row 1 at y = 1 - 1.0078125 * 2^-16, so value = fl(ly * 1.0234375) holds 22
     * significant bits and its product with w = 262 is inexact in FLOAT, with an error representable in every storage
     * type; row 0 holds 0 and the y = -1.0078125 * 2^-16 sample of oh = 0 is gated to 0.
     */
    private static Call contraction(DataType dtype) {
        final Geometry g = new Geometry("contraction", 1, 1, 1, 2, 2, 1, 2, 1, 1, 0, 0, 1, 1, 1, 1, true);
        final boolean wide = dtype == DataType.DOUBLE;
        final double a = wide ? 1.0 + 3.0 * Math.scalb(1.0, -27) : 1.0234375;
        final double weight = wide ? a : 262.0;
        final double yOffset = wide ? 0.0 : -1.0078125 * Math.scalb(1.0, -16);
        // input [1, 1, 2, 2]: DOUBLE holds a everywhere; the float types hold 0 on row 0 and a on row 1.
        final double[] input = wide ? new double[] {a, a, a, a} : new double[] {0.0, 0.0, a, a};
        // offsets [1, 4, 2, 1]: channels (y, x) of tap 0, then of tap 1.
        final double[] offsets = {yOffset, yOffset, 0.0, 0.0, yOffset, yOffset, 0.0, 0.0};
        final double[] weights = {-weight, weight};
        return new Call("CONTRACTION", g, dtype, operand(input, dtype, false, g.inputShape()),
                operand(weights, dtype, false, g.weightShape()), operand(offsets, dtype, false, g.offsetShape()),
                null, null);
    }

    // ---- native and the emulation ------------------------------------------------------------------------------

    /** The op run natively with the platform helpers off. */
    static INDArray nativeOutput(Call call) {
        final boolean previousHelpers = Nd4j.getEnvironment().helpersAllowed();
        Nd4j.getEnvironment().allowHelpers(false);
        try {
            final DynamicCustomOp op = DynamicCustomOp.builder("deformable_conv2d").addInputs(call.inputs())
                    .addIntegerArguments(call.geometry.iArgs()).build();
            return Nd4j.exec(op)[0].dup('c');
        } finally {
            Nd4j.getEnvironment().allowHelpers(previousHelpers);
        }
    }

    /**
     * The helpers' formula (see the class comment). {@code fused} contracts every product into the add that consumes
     * it, as a compiler with contraction on would; native compiles with contraction off, so {@code fused == false} is
     * native's arithmetic and {@code fused == true} exists only to prove a witness tells the two apart.
     */
    static INDArray emulate(Call call, boolean fused) {
        final Geometry g = call.geometry;
        final boolean wide = call.dtype == DataType.DOUBLE;
        final int oH = g.oH(), oW = g.oW(), taps = g.taps();
        final int cpg = g.inC / g.groups, ocpg = g.outC / g.groups, cpog = g.inC / g.offsetGroups;
        final double[] out = new double[(int) length(g.outputShape())];
        for (int b = 0; b < g.batch; ++b)
            for (int oc = 0; oc < g.outC; ++oc) {
                final int group = oc / ocpg;
                for (int oh = 0; oh < oH; ++oh)
                    for (int ow = 0; ow < oW; ++ow) {
                        double sum = call.bias != null ? acc(wide, call.bias.getDouble(oc)) : 0.0;
                        for (int kh = 0; kh < g.kH; ++kh)
                            for (int kw = 0; kw < g.kW; ++kw)
                                for (int icRel = 0; icRel < cpg; ++icRel) {
                                    final int ic = group * cpg + icRel;
                                    final int tap = (ic / cpog) * taps + kh * g.kW + kw;
                                    final double offsetY = call.offsets.getDouble(b, 2L * tap, oh, ow);
                                    final double offsetX = call.offsets.getDouble(b, 2L * tap + 1, oh, ow);
                                    final double y = (double) (oh * g.sH - g.pH + kh * g.dH) + offsetY;
                                    final double x = (double) (ow * g.sW - g.pW + kw * g.dW) + offsetX;
                                    double value = sample(call, b, ic, y, x, wide, fused);
                                    if (call.mask != null)
                                        value = acc(wide, value * acc(wide, call.mask.getDouble(b, tap, oh, ow)));
                                    final double weight = acc(wide, call.weights.getDouble(oc, icRel, kh, kw));
                                    sum = fused ? fma(wide, value, weight, sum)
                                            : acc(wide, sum + acc(wide, value * weight));
                                }
                        final int index = g.nchw ? ((b * g.outC + oc) * oH + oh) * oW + ow
                                : ((b * oH + oh) * oW + ow) * g.outC + oc;
                        out[index] = sum;
                    }
            }
        return Nd4j.createFromArray(out).reshape(g.outputShape()).castTo(call.dtype);
    }

    /** The bilinear sample: 0 outside [0, H) x [0, W), else the four corners' terms folded left to right. */
    private static double sample(Call call, int b, int ic, double y, double x, boolean wide, boolean fused) {
        final Geometry g = call.geometry;
        if (y < 0 || y >= g.h || x < 0 || x >= g.w) return 0.0;
        final long y0 = (long) Math.floor(y), x0 = (long) Math.floor(x);
        final double ly = acc(wide, y - y0), lx = acc(wide, x - x0);
        final double hy = acc(wide, 1.0 - ly), hx = acc(wide, 1.0 - lx);
        final double[] wy = {hy, ly};
        final double[] wx = {hx, lx};
        double value = 0.0;
        for (int dy = 0; dy < 2; ++dy)
            for (int dx = 0; dx < 2; ++dx) {
                final long py = y0 + dy, px = x0 + dx;
                final boolean inside = py >= 0 && py < g.h && px >= 0 && px < g.w;
                final double sample = inside ? acc(wide, g.nchw ? call.input.getDouble(b, ic, py, px)
                        : call.input.getDouble(b, py, px, ic)) : 0.0;
                final double weight = acc(wide, wy[dy] * wx[dx]);
                if (dy == 0 && dx == 0) value = acc(wide, weight * sample);
                else value = fused ? fma(wide, weight, sample, value) : acc(wide, value + acc(wide, weight * sample));
            }
        return value;
    }

    /** A value held in AccT: itself for DOUBLE, rounded to FLOAT otherwise. */
    private static double acc(boolean wide, double v) {
        return wide ? v : (double) (float) v;
    }

    /** One rounding of a * b + c in AccT. */
    private static double fma(boolean wide, double a, double b, double c) {
        return wide ? Math.fma(a, b, c) : (double) Math.fma((float) a, (float) b, (float) c);
    }

    /** Whether two outputs hold the same bits (every NaN alike, a signed zero unlike its opposite). */
    static boolean sameBits(INDArray a, INDArray b) {
        final double[] x = a.castTo(DataType.DOUBLE).data().asDouble();
        final double[] y = b.castTo(DataType.DOUBLE).data().asDouble();
        if (x.length != y.length) return false;
        for (int i = 0; i < x.length; ++i)
            if (Double.doubleToLongBits(x[i]) != Double.doubleToLongBits(y[i])) return false;
        return true;
    }
}
