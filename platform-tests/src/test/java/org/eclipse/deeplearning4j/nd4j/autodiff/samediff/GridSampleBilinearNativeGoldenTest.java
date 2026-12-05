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
import java.util.List;
import java.util.stream.Stream;

/**
 * Native grid_sample, bilinear mode (helpers/{cpu,cuda}/affine_grid.* calling SpatialSamplingPrimitives.h's
 * sdGridSampleBilinear2D, now the SKIP form of the shared sdBilinearTapSum), against an independent Java emulation of
 * sdGridSampleBilinear2D as it stood before that rewrite, bit for bit: every padding mode (zeros, border, reflection),
 * both alignCorners settings, at FLOAT, DOUBLE, HALF and BFLOAT16.
 *
 * <p>grid_sample computes in its storage type T: every operation of sdGridSampleUnnormalize and of the tap sum yields a
 * T (float16/bfloat16 narrow each result, their cross-type operators with integers included). The emulation computes
 * each operation in double and rounds it to T once, which is T's correctly rounded result for +, -, * and / of T values
 * and small integers (53 >= 2p + 2 for every p <= 24). HALF and BFLOAT16 round to nearest even (float16.h's
 * cpu_float2ihalf_rn / __float2half_rn, bfloat16.h's 0x7fff + lsb bias). The skipped corner of zeros padding
 * contributes nothing and the sum starts at +0.
 */
class GridSampleBilinearNativeGoldenTest {
    private static final DataType[] FLOATS = {DataType.FLOAT, DataType.DOUBLE, DataType.HALF, DataType.BFLOAT16};
    private static final long N = 2, C = 3, H = 4, W = 5, HO = 3, WO = 4;

    static Stream<Arguments> cases() {
        final List<Arguments> cases = new ArrayList<>();
        for (DataType dtype : FLOATS)
            for (int paddingMode = 0; paddingMode < 3; ++paddingMode)
                for (int alignCorners = 0; alignCorners < 2; ++alignCorners)
                    cases.add(Arguments.of(dtype, paddingMode, alignCorners));
        return cases.stream();
    }

    @ParameterizedTest(name = "grid_sample bilinear golden/{0}/padding={1}/alignCorners={2}")
    @MethodSource("cases")
    void nativeMatchesTheBilinearTapSum(DataType dtype, int paddingMode, int alignCorners) {
        // Signed, non-dyadic input values (one -0.0) and grid coordinates in [-1.25, 1.25): taps fall outside the
        // source on both sides, so every padding mode resolves some of them.
        final double[] input = new double[(int) (N * C * H * W)];
        for (int i = 0; i < input.length; ++i) input[i] = i % 17 == 4 ? -0.0 : ((i * 37) % 101) / 23.0 - 2.1;
        final double[] grid = new double[(int) (N * HO * WO * 2)];
        for (int i = 0; i < grid.length; ++i) grid[i] = ((i * 29) % 61) / 24.4 - 1.25;
        final INDArray x = Nd4j.createFromArray(input).castTo(dtype).reshape(N, C, H, W);
        final INDArray g = Nd4j.createFromArray(grid).castTo(dtype).reshape(N, HO, WO, 2);

        final INDArray expected = emulate(x, g, dtype, paddingMode, alignCorners != 0);
        final boolean previousHelpers = Nd4j.getEnvironment().helpersAllowed();
        Nd4j.getEnvironment().allowHelpers(false);
        final INDArray actual;
        try {
            actual = Nd4j.exec(DynamicCustomOp.builder("grid_sample").addInputs(x, g)
                    .addIntegerArguments(0, paddingMode, alignCorners).build())[0].dup('c');
        } finally {
            Nd4j.getEnvironment().allowHelpers(previousHelpers);
        }
        KernelCatalogComparison.assertBitExact(
                "grid_sample bilinear/" + dtype + "/padding=" + paddingMode + "/alignCorners=" + alignCorners,
                expected, actual);
    }

    // ---- the emulation -------------------------------------------------------------------------------------------

    private static INDArray emulate(INDArray x, INDArray grid, DataType dtype, int paddingMode, boolean alignCorners) {
        final double[] out = new double[(int) (N * C * HO * WO)];
        for (int b = 0; b < N; ++b)
            for (int h = 0; h < HO; ++h)
                for (int w = 0; w < WO; ++w) {
                    final double ix = unnormalize(dtype, grid.getDouble(b, h, w, 0), W, alignCorners);
                    final double iy = unnormalize(dtype, grid.getDouble(b, h, w, 1), H, alignCorners);
                    for (int c = 0; c < C; ++c)
                        out[(int) (((b * C + c) * HO + h) * WO + w)] =
                                bilinear(x, b, c, dtype, iy, ix, paddingMode, alignCorners);
                }
        return Nd4j.createFromArray(out).reshape(N, C, HO, WO).castTo(dtype);
    }

    /** sdGridSampleUnnormalize<T>: every step a T. Shared with GridSampleIndexDomainCases. */
    static double unnormalize(DataType dtype, double coord, long extent, boolean alignCorners) {
        if (alignCorners) {
            if (extent <= 1) return 0.0;
            final double sum = round(dtype, coord + 1);
            return round(dtype, round(dtype, sum * (extent - 1)) / 2);
        }
        final double sum = round(dtype, coord + 1);
        final double scaled = round(dtype, sum * extent);
        return round(dtype, round(dtype, scaled - 1) / 2);
    }

    /** sdGridSampleBilinear2D<T> as it stood: weights wy * wx held as T, then value += weight * sample per resolved tap. */
    private static double bilinear(INDArray x, int b, int c, DataType dtype, double iy, double ix, int paddingMode,
                                   boolean alignCorners) {
        final long y0 = (long) Math.floor(iy), x0 = (long) Math.floor(ix);
        final double wy1 = round(dtype, iy - y0), wy0 = round(dtype, 1 - wy1);
        final double wx1 = round(dtype, ix - x0), wx0 = round(dtype, 1 - wx1);
        final double[][] weights = {{round(dtype, wy0 * wx0), round(dtype, wy0 * wx1)},
                {round(dtype, wy1 * wx0), round(dtype, wy1 * wx1)}};
        double value = 0.0;
        for (int dy = 0; dy < 2; ++dy)
            for (int dx = 0; dx < 2; ++dx) {
                final Long py = resolve(y0 + dy, H, paddingMode, alignCorners);
                if (py == null) continue;
                final Long px = resolve(x0 + dx, W, paddingMode, alignCorners);
                if (px == null) continue;
                value = round(dtype, value + round(dtype, weights[dy][dx] * x.getDouble(b, c, py, px)));
            }
        return value;
    }

    /** sdResolvePaddedIndex: the resolved index, or null for a zeros-padded index outside [0, extent). */
    private static Long resolve(long index, long extent, int paddingMode, boolean alignCorners) {
        if (extent <= 0) return null;
        if (extent == 1) return 0L;
        if (paddingMode == 0) return index < 0 || index >= extent ? null : index;
        if (paddingMode == 1) return index < 0 ? 0L : (index >= extent ? extent - 1 : index);
        final long period = alignCorners ? 2 * (extent - 1) : 2 * extent;
        long i = index % period;
        if (i < 0) i += period;
        if (i >= extent) i = alignCorners ? (period - i) : (period - i - 1);
        return i;
    }

    /** One rounding to the storage type T. Shared with GridSampleIndexDomainCases. */
    static double round(DataType dtype, double v) {
        switch (dtype) {
            case DOUBLE:
                return v;
            case FLOAT:
                return (float) v;
            case HALF:
                return roundToHalf(v);
            case BFLOAT16:
                return roundToBfloat16(v);
            default:
                throw new IllegalArgumentException("not a float storage type: " + dtype);
        }
    }

    /** Round to nearest even float16: 10 fraction bits, subnormals below 2^-14, infinity from 65520 up. */
    private static double roundToHalf(double v) {
        if (Double.isNaN(v) || Double.isInfinite(v) || v == 0.0) return v;
        final double magnitude = Math.abs(v);
        if (magnitude >= 65520.0) return Math.copySign(Double.POSITIVE_INFINITY, v);
        final double quantum = Math.scalb(1.0, Math.max(Math.getExponent(magnitude), -14) - 10);
        return Math.copySign(Math.rint(magnitude / quantum) * quantum, v);
    }

    /** bfloat16.h's float conversion: the float, its bits biased by 0x7fff plus the kept LSB, truncated to 16 bits. */
    private static double roundToBfloat16(double v) {
        final float f = (float) v;
        if (Float.isNaN(f)) return f;
        int bits = Float.floatToRawIntBits(f);
        bits += 0x7fff + ((bits >>> 16) & 1);
        return Float.intBitsToFloat(bits & 0xffff0000);
    }
}
