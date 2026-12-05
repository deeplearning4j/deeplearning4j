/* ******************************************************************************
 * Copyright (c) Eclipse Deeplearning4j contributors.
 * This program and the accompanying materials are made available under the
 * terms of the Apache License, Version 2.0 which is available at
 * https://www.apache.org/licenses/LICENSE-2.0.
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/
package org.eclipse.deeplearning4j.nd4j.autodiff.samediff;

import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;

import java.math.BigInteger;
import java.util.ArrayList;
import java.util.List;

import static org.eclipse.deeplearning4j.nd4j.autodiff.samediff.GridSampleBilinearNativeGoldenTest.round;
import static org.eclipse.deeplearning4j.nd4j.autodiff.samediff.GridSampleBilinearNativeGoldenTest.unnormalize;
import static org.eclipse.deeplearning4j.nd4j.autodiff.samediff.SpatialViewOperands.sampleValues;

/**
 * grid_sample's tap-index domain: the witnesses and a native-literal emulation of SpatialSamplingPrimitives.h's 2-D
 * samplers (bilinear, nearest, bicubic) that both {@link GridSampleIndexDomainNativeGoldenTest} (native against the
 * emulation) and {@code GridSampleViewLaneParityTest#gridSampleIndexDomainMatchesNative} (every lane against native)
 * run.
 *
 * <p>Native's tap index is an integer: {@code sd_cast<T, LongType>(floor(i))} (round for nearest), which saturates
 * (types/saturating_cast.h: NaN to 0, +-inf and every magnitude past the range to INT64_MAX / INT64_MIN), plus the tap
 * offset d in [-1, 2], resolved by sdResolvePaddedIndex in integer arithmetic (reflection is {@code i % period}, plus
 * the period when negative: the floor modulus). Java's {@code (long)} of a double is that same saturating conversion.
 * The weights are {@code i - T(index)} in T. The witnesses:
 * <ul>
 *   <li>{@link Witness#NAN_COORDINATE}: a NaN coordinate is index 0, an in-range tap carrying a NaN weight, so
 *       bilinear and bicubic are NaN under every padding and nearest reads the element at index 0. A lane that treats
 *       the NaN index as out of range (zeros padding: 0) or carries it into its gather (reflection) is wrong.</li>
 *   <li>{@link Witness#TAP_PAST_FLOAT_INTEGERS_Y} / {@link Witness#TAP_PAST_FLOAT_INTEGERS_X}: a coordinate at or past
 *       2^24 (FLOAT, BFLOAT16) or 2^53 (DOUBLE), an integer whose successor the storage type cannot hold. Native's
 *       tap {@code floor + 1} is exact; formed in the floating type it rounds back onto {@code floor} and reflects to
 *       a different row (column). The coordinate is integral, so that tap's weight is 0, and the row (column) native
 *       reads there holds +inf: native's term is {@code 0 * inf = NaN}, a lane that reads the wrong one is finite.
 *       HALF holds no such coordinate (65504 is its largest finite value) and has no row.</li>
 *   <li>{@link Witness#SATURATED_COORDINATE}: +-inf and +-2^64 (HALF: +-inf only). The index saturates and a tap
 *       offset past INT64_MAX / INT64_MIN was signed overflow (undefined) in native before U2. The expected value is
 *       the U2 contract: the tap index is the exact integer {@code sat(floor(i)) + d}, resolved exactly (zeros: out
 *       of range; border: the clamp; reflection: its floor modulus), which equals native wherever native's
 *       arithmetic did not overflow. The emulation forms it in {@link BigInteger}, independent of how U2 computes
 *       it.</li>
 * </ul>
 *
 * <p>{@code T(index)} for BFLOAT16 is the float of the index rounded to BFLOAT16; native rounds the integer to odd
 * first (round_to_odd.h). The two agree on every index these witnesses produce (each is exact in a float).
 */
final class GridSampleIndexDomainCases {
    static final DataType[] FLOATS = {DataType.FLOAT, DataType.DOUBLE, DataType.HALF, DataType.BFLOAT16};
    static final long N = 1, C = 2, H = 4, W = 5;

    enum Witness {
        NAN_COORDINATE(3),
        TAP_PAST_FLOAT_INTEGERS_Y(1),
        TAP_PAST_FLOAT_INTEGERS_X(1),
        SATURATED_COORDINATE(4);

        final int points;

        Witness(int points) {
            this.points = points;
        }

        boolean appliesTo(DataType dtype) {
            return dtype != DataType.HALF || (this != TAP_PAST_FLOAT_INTEGERS_Y && this != TAP_PAST_FLOAT_INTEGERS_X);
        }
    }

    private GridSampleIndexDomainCases() {
    }

    /** Every (witness, dtype, mode, padding, alignCorners) the witness applies to. */
    static List<Object[]> calls() {
        final List<Object[]> calls = new ArrayList<>();
        for (Witness witness : Witness.values())
            for (DataType dtype : FLOATS) {
                if (!witness.appliesTo(dtype)) continue;
                for (int mode = 0; mode < 3; ++mode)
                    for (int padding = 0; padding < 3; ++padding)
                        for (int align = 0; align < 2; ++align)
                            calls.add(new Object[] {witness, dtype, mode, padding, align});
            }
        return calls;
    }

    static long[] gridShape(Witness witness) {
        return new long[] {N, 1, witness.points, 2};
    }

    static long[] outputShape(Witness witness) {
        return new long[] {N, C, 1, witness.points};
    }

    /** The input: the shared sample values, with +inf on row 1 (Y) or column 1 (X) of the tap-offset witnesses. */
    static INDArray input(Witness witness, DataType dtype) {
        final double[] values = sampleValues(N * C * H * W, 0);
        for (int i = 0; i < values.length; ++i) {
            final long column = i % W, row = (i / W) % H;
            if ((witness == Witness.TAP_PAST_FLOAT_INTEGERS_Y && row == 1)
                    || (witness == Witness.TAP_PAST_FLOAT_INTEGERS_X && column == 1))
                values[i] = Double.POSITIVE_INFINITY;
        }
        return Nd4j.createFromArray(values).castTo(dtype).reshape(N, C, H, W);
    }

    /** The grid: {x, y} per point, every other component an ordinary in-range coordinate. */
    static INDArray grid(Witness witness, DataType dtype) {
        final double nan = Double.NaN, inf = Double.POSITIVE_INFINITY;
        // 2^25 (2^54 at DOUBLE) unnormalizes to 2^26 or 3 * 2^24 (2^55 or 3 * 2^53): integers past 2^24 (2^53).
        final double far = dtype == DataType.DOUBLE ? 0x1p54 : 0x1p25;
        final double saturated = dtype == DataType.HALF ? inf : 0x1p64;
        final double[][] points;
        switch (witness) {
            case NAN_COORDINATE:
                points = new double[][] {{0.25, nan}, {nan, -0.25}, {nan, nan}};
                break;
            case TAP_PAST_FLOAT_INTEGERS_Y:
                points = new double[][] {{0.25, far}};
                break;
            case TAP_PAST_FLOAT_INTEGERS_X:
                points = new double[][] {{far, -0.25}};
                break;
            case SATURATED_COORDINATE:
                points = new double[][] {{0.25, inf}, {0.25, -inf}, {0.25, saturated}, {0.25, -saturated}};
                break;
            default:
                throw new IllegalArgumentException(String.valueOf(witness));
        }
        final double[] flat = new double[points.length * 2];
        for (int p = 0; p < points.length; ++p) {
            flat[2 * p] = points[p][0];
            flat[2 * p + 1] = points[p][1];
        }
        return Nd4j.createFromArray(flat).castTo(dtype).reshape(gridShape(witness));
    }

    // ---- the emulation ------------------------------------------------------------------------------------------

    /** grid_sample (2-D, platform helpers off) on {@code x} and {@code grid}, the U2 contract at saturated indices. */
    static INDArray emulate(INDArray x, INDArray grid, DataType dtype, int mode, int padding, boolean align) {
        final long points = grid.size(2);
        final double[] out = new double[(int) (N * C * points)];
        for (long b = 0; b < N; ++b)
            for (long p = 0; p < points; ++p) {
                final double ix = unnormalize(dtype, grid.getDouble(b, 0, p, 0), W, align);
                final double iy = unnormalize(dtype, grid.getDouble(b, 0, p, 1), H, align);
                for (long c = 0; c < C; ++c) {
                    final double value;
                    if (mode == 1) value = nearest(x, b, c, iy, ix, padding, align);
                    else if (mode == 2) value = bicubic(x, b, c, dtype, iy, ix, padding, align);
                    else value = bilinear(x, b, c, dtype, iy, ix, padding, align);
                    out[(int) ((b * C + c) * points + p)] = value;
                }
            }
        return Nd4j.createFromArray(out).reshape(N, C, 1, points).castTo(dtype);
    }

    /** sdGridSampleBilinear2D: the SKIP tap sum, weights wy * wx held as T. */
    private static double bilinear(INDArray x, long b, long c, DataType dtype, double iy, double ix, int padding,
                                   boolean align) {
        final long y0 = (long) Math.floor(iy), x0 = (long) Math.floor(ix);
        final double wy1 = round(dtype, iy - storageOf(dtype, y0)), wy0 = round(dtype, 1 - wy1);
        final double wx1 = round(dtype, ix - storageOf(dtype, x0)), wx0 = round(dtype, 1 - wx1);
        final double[] wy = {wy0, wy1}, wx = {wx0, wx1};
        double value = 0.0;
        for (int dy = 0; dy < 2; ++dy)
            for (int dx = 0; dx < 2; ++dx) {
                final Long py = resolve(y0, dy, H, padding, align);
                if (py == null) continue;
                final Long px = resolve(x0, dx, W, padding, align);
                if (px == null) continue;
                final double weight = round(dtype, wy[dy] * wx[dx]);
                value = round(dtype, value + round(dtype, weight * x.getDouble(b, c, py, px)));
            }
        return value;
    }

    /** sdGridSampleNearest2D: roundf (half away from zero), one tap, 0 when zeros padding leaves it outside. */
    private static double nearest(INDArray x, long b, long c, double iy, double ix, int padding, boolean align) {
        final Long py = resolve((long) roundHalfAway(iy), 0, H, padding, align);
        if (py == null) return 0.0;
        final Long px = resolve((long) roundHalfAway(ix), 0, W, padding, align);
        if (px == null) return 0.0;
        return x.getDouble(b, c, py, px);
    }

    /** sdGridSampleBicubic2D: 16 taps, Keys weights, every operation a T. */
    private static double bicubic(INDArray x, long b, long c, DataType dtype, double iy, double ix, int padding,
                                  boolean align) {
        final long y0 = (long) Math.floor(iy), x0 = (long) Math.floor(ix);
        final double fy = round(dtype, iy - storageOf(dtype, y0)), fx = round(dtype, ix - storageOf(dtype, x0));
        final double[] wy = new double[4], wx = new double[4];
        for (int k = -1; k <= 2; ++k) {
            wy[k + 1] = keys(dtype, round(dtype, k - fy));
            wx[k + 1] = keys(dtype, round(dtype, k - fx));
        }
        double value = 0.0;
        for (int dy = -1; dy <= 2; ++dy)
            for (int dx = -1; dx <= 2; ++dx) {
                final Long py = resolve(y0, dy, H, padding, align);
                if (py == null) continue;
                final Long px = resolve(x0, dx, W, padding, align);
                if (px == null) continue;
                final double weight = round(dtype, wy[dy + 1] * wx[dx + 1]);
                value = round(dtype, value + round(dtype, weight * x.getDouble(b, c, py, px)));
            }
        return value;
    }

    /** sdKeysCubicWeight<T> (a = -0.5), every operator rounded to T. */
    private static double keys(DataType dtype, double x) {
        final double a = -0.5;
        final double s = x < 0 ? -x : x;
        if (s >= 2) return 0.0;
        if (s >= 1) {
            final double u = round(dtype, round(dtype, a * s) - 5 * a);
            final double v = round(dtype, round(dtype, u * s) + 8 * a);
            return round(dtype, round(dtype, v * s) - 4 * a);
        }
        final double v = round(dtype, round(dtype, (a + 2) * s) - (a + 3));
        return round(dtype, round(dtype, round(dtype, v * s) * s) + 1);
    }

    /** roundf: half away from zero; NaN and +-inf unchanged. */
    private static double roundHalfAway(double v) {
        if (Double.isNaN(v) || Double.isInfinite(v)) return v;
        final double t = v < 0 ? Math.ceil(v) : Math.floor(v);
        return Math.abs(v - t) >= 0.5 ? t + Math.signum(v) : t;
    }

    /** static_cast<T>(index): DOUBLE directly; the narrower types through the float of the index. */
    private static double storageOf(DataType dtype, long index) {
        return dtype == DataType.DOUBLE ? (double) index : round(dtype, (float) index);
    }

    /**
     * sdResolvePaddedIndex on the exact integer {@code base + offset} (the U2 contract): the resolved index, or null
     * for a zeros-padded index outside [0, extent).
     */
    static Long resolve(long base, int offset, long extent, int padding, boolean align) {
        if (extent <= 0) return null;
        if (extent == 1) return 0L;
        final BigInteger index = BigInteger.valueOf(base).add(BigInteger.valueOf(offset));
        final BigInteger bound = BigInteger.valueOf(extent);
        if (padding == 0) return index.signum() < 0 || index.compareTo(bound) >= 0 ? null : index.longValueExact();
        if (padding == 1)
            return index.signum() < 0 ? 0L : (index.compareTo(bound) >= 0 ? extent - 1 : index.longValueExact());
        final long period = align ? 2 * (extent - 1) : 2 * extent;
        long i = index.mod(BigInteger.valueOf(period)).longValueExact();
        if (i >= extent) i = align ? period - i : period - i - 1;
        return i;
    }
}
