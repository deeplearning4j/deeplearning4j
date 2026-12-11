/*
 *  ******************************************************************************
 *  *
 *  *
 *  * This program and the accompanying materials are made available under the
 *  * terms of the Apache License, Version 2.0 which is available at
 *  * https://www.apache.org/licenses/LICENSE-2.0.
 *  *
 *  *  See the NOTICE file distributed with this work for additional
 *  *  information regarding copyright ownership.
 *  * Unless required by applicable law or agreed to in writing, software
 *  * distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
 *  * WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
 *  * License for the specific language governing permissions and limitations
 *  * under the License.
 *  *
 *  * SPDX-License-Identifier: Apache-2.0
 *  *****************************************************************************
 */
package org.eclipse.deeplearning4j.nd4j.linalg.ops;

import org.junit.jupiter.api.Tag;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.common.tests.tags.NativeTag;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.BaseNd4jTestWithBackends;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.api.ops.impl.reduce.bp.CumProdBp;
import org.nd4j.linalg.api.ops.impl.transforms.custom.CumProd;
import org.nd4j.linalg.api.ops.impl.transforms.custom.CumSum;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;

import static org.junit.jupiter.api.Assertions.assertEquals;

/**
 * {@code cumsum}/{@code cumprod} are implemented by {@code helpers::prefix}
 * (helpers/cpu/prefix.cpp), whose header comment states the contract: an {@code AccT} (for
 * HALF/BFLOAT16, {@code AggregateType<T>} widens this to FLOAT — see
 * accumulation-and-reductions.md) accumulator is carried across the *whole* scan, and is cast to
 * the output element type {@code T} exactly once per store, not re-read back from a narrowed
 * intermediate. That makes "scan the exact running total in double, then cast the whole result to
 * the output type once" (performed below through Nd4j's own, unrelated cast kernel) an independent
 * oracle for the correct behavior: the two code paths (a hand-written double scan plus a generic
 * cast, versus the native templated scan) share no code.
 *
 * <p>The data below is chosen so a plausible bug — rounding the running accumulator down to the
 * narrow element type after every step and resuming from that rounded value, instead of carrying
 * full accumulator precision — gives a different, and divergently wrong, answer. HALF represents
 * every integer up to 2048 (2^11, its mantissa width) exactly but not 2049; BFLOAT16's mantissa is
 * only 8 bits, so its exact-integer boundary is 256 (2^8). A per-step-rounded implementation that
 * starts at the boundary and keeps adding (or multiplying) gets stuck recomputing the same rounded
 * value forever instead of tracking the true, growing total.
 *
 * <p>Every case below also exercises both operand orders of a 2-D scan (axis 1 and the transposed
 * axis 0) and confirms axis -1 normalizes to the same result as axis 1 on a rank-2 input
 * (cumsum.cpp / cumprod.cpp: {@code if (dims[e] < 0) dims[e] += input->rankOf();}), across every
 * exclusive x reverse combination. A trivial control row/column that never approaches the boundary
 * runs alongside the discriminating one in the same array, so a bug localized to the boundary case
 * cannot hide behind an otherwise-passing test.
 *
 * <p>{@code CumSumGradientTest} and {@code DenseOpOutputTest} already cover cumsum/cumsum_bp
 * correctness and axis-tensor/view handling on FLOAT and DOUBLE; this class is the HALF/BFLOAT16,
 * precision-discriminating complement, for both the forward scans and {@code cumsum_bp} with an
 * axis tensor and a negative axis.
 */
@NativeTag
@Tag(TagNames.CUSTOM_FUNCTIONALITY)
public class CumulativeScanLowPrecisionRoundingTest extends BaseNd4jTestWithBackends {

    private static final boolean[] BOOLS = {false, true};

    /** Native cumprod_bp factors dL/dx = prefixExcl(x) * cumprodBpScan(x, g) with one storage
     * rounding per materialized tensor (prefixExcl, sArr, and final product), without dividing by x,
     * so zero inputs yield exact finite derivatives instead of 0/0 NaN.
     * Powers of two keep the scan association exact on both CPU and CUDA.
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void cumprodBpMaterializedStorageBarriers(Nd4jBackend backend) {
        for (DataType dtype : new DataType[]{DataType.HALF, DataType.BFLOAT16, DataType.FLOAT, DataType.DOUBLE}) {
            for (boolean exclusive : BOOLS) for (boolean reverse : BOOLS) {
                for (boolean zeroInput : BOOLS) for (boolean scalarGradient : BOOLS) {
                    double[] xVals = new double[]{1, 2, zeroInput ? 0 : 0.5, 1, 2, 0.5};
                    double[] gVals = scalarGradient
                            ? new double[]{1.0078125, 1.0078125, 1.0078125, 1.0078125, 1.0078125, 1.0078125}
                            : new double[]{1.0078125, 0.50390625, 1.015625, 2.015625, 0.25, 1.5};
                    try (INDArray x = Nd4j.createFromArray(xVals).reshape(1, 6).castTo(dtype);
                         INDArray g = (scalarGradient ? Nd4j.createFromArray(new double[]{1.0078125})
                                 : Nd4j.createFromArray(gVals).reshape(1, 6)).castTo(dtype);
                         INDArray prefixExcl = Nd4j.createUninitialized(dtype, 1, 6);
                         INDArray actual = Nd4j.createUninitialized(dtype, 1, 6)) {
                        Nd4j.exec(new CumProd(x, prefixExcl, true, reverse, 1));
                        double[] xStored = x.castTo(DataType.DOUBLE).ravel().toDoubleVector();
                        double[] gStored = scalarGradient
                                ? new double[]{g.getDouble(0), g.getDouble(0), g.getDouble(0),
                                        g.getDouble(0), g.getDouble(0), g.getDouble(0)}
                                : g.castTo(DataType.DOUBLE).ravel().toDoubleVector();
                        double[] sVals = cumprodBpScanReference(xStored, gStored, exclusive, reverse,
                                dtype != DataType.DOUBLE);
                        try (INDArray sArr = Nd4j.createFromArray(sVals).reshape(1, 6).castTo(dtype);
                             INDArray expected = prefixExcl.mul(sArr)) {
                            Nd4j.exec(new CumProdBp(x, g, actual, exclusive, reverse, 1));
                            String label = dtype + " exclusive=" + exclusive + " reverse=" + reverse
                                    + " zero=" + zeroInput + " scalarGradient=" + scalarGradient;
                            for (int i = 0; i < 6; i++) {
                                double want = expected.getDouble(0, i), got = actual.getDouble(0, i);
                                assertEquals(want, got, 0.0, label + " at " + i);
                            }
                        }
                    }
                }
            }
        }
    }

    /** Exact zero-safe suffix scan of helpers/prefix.h cumprodBpScan, accumulated in float or double. */
    private static double[] cumprodBpScanReference(double[] x, double[] g, boolean exclusive, boolean reverse,
                                                   boolean floatAcc) {
        int n = x.length;
        double[] out = new double[n];
        if (!reverse) {
            double acc = 0.0;
            for (int k = n - 1; k >= 0; k--) {
                if (exclusive) {
                    if (k == n - 1) {
                        acc = 0.0;
                    } else {
                        acc = floatAcc ? (float) ((float) acc * (float) x[k + 1] + (float) g[k + 1])
                                : acc * x[k + 1] + g[k + 1];
                    }
                } else {
                    if (k == n - 1) {
                        acc = floatAcc ? (float) g[k] : g[k];
                    } else {
                        acc = floatAcc ? (float) ((float) acc * (float) x[k + 1] + (float) g[k])
                                : acc * x[k + 1] + g[k];
                    }
                }
                out[k] = acc;
            }
        } else {
            double acc = 0.0;
            for (int k = 0; k < n; k++) {
                if (exclusive) {
                    if (k == 0) {
                        acc = 0.0;
                    } else {
                        acc = floatAcc ? (float) ((float) acc * (float) x[k - 1] + (float) g[k - 1])
                                : acc * x[k - 1] + g[k - 1];
                    }
                } else {
                    if (k == 0) {
                        acc = floatAcc ? (float) g[k] : g[k];
                    } else {
                        acc = floatAcc ? (float) ((float) acc * (float) x[k - 1] + (float) g[k])
                                : acc * x[k - 1] + g[k];
                    }
                }
                out[k] = acc;
            }
        }
        return out;
    }


    // ------------------------------------------------------------------------------------------------ reference

    /** prefix.cpp's exact loop (both the reverse and forward branches), run in double. */
    private static double[] scanReference(double[] x, boolean exclusive, boolean reverse, boolean isSum) {
        int n = x.length;
        double[] out = new double[n];
        double identity = isSum ? 0.0 : 1.0;
        double prevSum = identity;
        double sum = identity;
        if (reverse) {
            for (int e = n - 1; e >= 0; e--) {
                double value = x[e];
                sum = isSum ? sum + value : sum * value;
                if (!exclusive) prevSum = sum;
                out[e] = prevSum;
                prevSum = sum;
            }
        } else {
            for (int e = 0; e < n; e++) {
                double value = x[e];
                sum = isSum ? sum + value : sum * value;
                if (!exclusive) prevSum = sum;
                out[e] = prevSum;
                prevSum = sum;
            }
        }
        return out;
    }

    private static double[][] scanRows(double[][] grid, boolean exclusive, boolean reverse, boolean isSum) {
        double[][] out = new double[grid.length][];
        for (int r = 0; r < grid.length; r++)
            out[r] = scanReference(grid[r], exclusive, reverse, isSum);
        return out;
    }

    private static double[][] scanColumns(double[][] grid, boolean exclusive, boolean reverse, boolean isSum) {
        int rows = grid.length, cols = grid[0].length;
        double[][] out = new double[rows][cols];
        for (int c = 0; c < cols; c++) {
            double[] column = new double[rows];
            for (int r = 0; r < rows; r++) column[r] = grid[r][c];
            double[] scanned = scanReference(column, exclusive, reverse, isSum);
            for (int r = 0; r < rows; r++) out[r][c] = scanned[r];
        }
        return out;
    }

    private static double[][] transpose(double[][] grid) {
        int rows = grid.length, cols = grid[0].length;
        double[][] out = new double[cols][rows];
        for (int r = 0; r < rows; r++)
            for (int c = 0; c < cols; c++)
                out[c][r] = grid[r][c];
        return out;
    }

    /** The single AccT -> T cast prefix.cpp performs once per output element, via Nd4j's own,
     *  unrelated cast kernel: the independent oracle for "rounded exactly once". */
    private static INDArray castOnce(double[][] values, DataType type) {
        return Nd4j.create(values).castTo(type);
    }

    private static INDArray scan(String opName, INDArray x, boolean exclusive, boolean reverse, int axis) {
        return Nd4j.exec(DynamicCustomOp.builder(opName).addInputs(x)
                .addIntegerArguments(exclusive ? 1 : 0, reverse ? 1 : 0, axis).build())[0];
    }

    /** Every exclusive x reverse combination; axis 1 and axis -1 (must normalize to the same
     *  result as axis 1 on a rank-2 input); and axis 0 on the transposed layout. */
    private static void checkForward(String opName, double[][] grid, DataType type, boolean isSum) {
        INDArray base = Nd4j.create(grid).castTo(type);
        double[][] transposed = transpose(grid);
        INDArray baseTransposed = Nd4j.create(transposed).castTo(type);
        for (boolean exclusive : BOOLS) {
            for (boolean reverse : BOOLS) {
                String label = opName + " " + type + " exclusive=" + exclusive + " reverse=" + reverse;

                INDArray expectedAxis1 = castOnce(scanRows(grid, exclusive, reverse, isSum), type);
                assertEquals(expectedAxis1, scan(opName, base, exclusive, reverse, 1), label + " axis=1");
                assertEquals(expectedAxis1, scan(opName, base, exclusive, reverse, -1), label + " axis=-1");

                INDArray expectedAxis0 = castOnce(scanColumns(transposed, exclusive, reverse, isSum), type);
                assertEquals(expectedAxis0, scan(opName, baseTransposed, exclusive, reverse, 0), label + " axis=0");
            }
        }
    }

    // ------------------------------------------------------------------------------------------------ forward

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void cumsumHalfCastsItsAccumulatorOnceAtTheBoundary(Nd4jBackend backend) {
        double[][] grid = {{2048, 1, 1, 1, 1, 1, 1, 1, 1}, {1, 1, 1, 1, 1, 1, 1, 1, 1}};
        checkForward("cumsum", grid, DataType.HALF, true);
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void cumsumBfloat16CastsItsAccumulatorOnceAtTheBoundary(Nd4jBackend backend) {
        double[][] grid = {{256, 1, 1, 1, 1, 1, 1, 1, 1}, {1, 1, 1, 1, 1, 1, 1, 1, 1}};
        checkForward("cumsum", grid, DataType.BFLOAT16, true);
    }

    /** 3 * 683 = 2049, the same HALF-unrepresentable value the additive case lands on, reached by
     *  a product; the trailing *3 keeps a per-step-rounded implementation diverging afterwards. */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void cumprodHalfCastsItsAccumulatorOnceAtTheBoundary(Nd4jBackend backend) {
        double[][] grid = {{3, 683, 3, 1, 1, 1}, {1, 1, 1, 1, 1, 1}};
        checkForward("cumprod", grid, DataType.HALF, false);
    }

    /** 16 * 17 = 272 already needs 9 significant bits, past BFLOAT16's 8-bit mantissa. */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void cumprodBfloat16CastsItsAccumulatorOnceAtTheBoundary(Nd4jBackend backend) {
        double[][] grid = {{16, 17, 3, 1, 1, 1}, {1, 1, 1, 1, 1, 1}};
        checkForward("cumprod", grid, DataType.BFLOAT16, false);
    }

    // ------------------------------------------------------------------------------------------------ cumsum_bp

    /**
     * cumsum_bp's own comment (cumsum.cpp) gives its gradient directly: "the same scan run in the
     * opposite direction with the same exclusivity" — i.e. {@code scanReference} itself, with
     * {@code reverse} flipped, applied to gradOut. Feeding it the same boundary-crossing rows used
     * above exercises the backward scan's accumulator the same way.
     *
     * <p>With the axis given as a tensor holding a negative value, cumsum_bp normalizes it
     * ({@code if (dims[e] < 0) dims[e] += input->rankOf();}) and then calls
     * {@code OUTPUT_VARIABLE(1)->nullify()} on the axis-gradient output: the axis is a discrete
     * argument, so its gradient is zero on every backend (the Vulkan lowering included), and it is
     * asserted to be exactly zero below.
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void cumsumBpWithAxisTensorAndNegativeAxisAtLowPrecision(Nd4jBackend backend) {
        double[][] grid = {{2048, 1, 1, 1, 1, 1, 1, 1, 1}, {1, 1, 1, 1, 1, 1, 1, 1, 1}};
        for (DataType type : new DataType[]{DataType.HALF, DataType.BFLOAT16}) {
            INDArray original = Nd4j.create(grid).castTo(type);
            for (boolean exclusive : BOOLS) {
                for (boolean reverse : BOOLS) {
                    INDArray gradOut = Nd4j.create(grid).castTo(type);
                    INDArray axes = Nd4j.createFromArray(-1).castTo(DataType.INT32);
                    INDArray[] result = Nd4j.exec(DynamicCustomOp.builder("cumsum_bp")
                            .addInputs(original, axes, gradOut)
                            .addIntegerArguments(exclusive ? 1 : 0, reverse ? 1 : 0).build());
                    INDArray gradX = result[0];
                    INDArray gradAxis = result[1];
                    String label = type + " exclusive=" + exclusive + " reverse=" + reverse;

                    INDArray expectedGradX = castOnce(scanRows(grid, exclusive, !reverse, true), type);
                    assertEquals(expectedGradX, gradX, label + " gradX");
                    assertEquals(0.0, gradAxis.getDouble(0), label + " axis gradient (nullify() zero-fills it)");
                }
            }
        }
    }
}
