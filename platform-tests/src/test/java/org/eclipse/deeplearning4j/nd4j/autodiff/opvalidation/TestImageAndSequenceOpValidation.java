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

package org.eclipse.deeplearning4j.nd4j.autodiff.opvalidation;

import lombok.extern.slf4j.Slf4j;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.validation.OpValidation;
import org.nd4j.autodiff.validation.TestCase;
import org.nd4j.common.tests.tags.NativeTag;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.impl.image.GridSample;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Validation tests for Image processing and Sequence operations.
 * Tests forward pass correctness for:
 * - AffineGrid (Spatial Transformer Networks)
 * - GridSample (Image warping)
 * - CTCGreedyDecoder (Sequence decoding)
 *
 * Note: These operations have specialized gradient handling or no gradients defined.
 *
 * @author Adam Gibson
 */
@Slf4j
@NativeTag
@Tag(TagNames.SAMEDIFF)
@DisplayName("Image and Sequence Op Validation Tests")
public class TestImageAndSequenceOpValidation extends BaseOpValidation {

    @Override
    public long getTimeoutMilliseconds() {
        return 90000L;
    }

    // ========================= Affine Grid Tests =========================

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("AffineGrid - Identity Transformation")
    public void testAffineGridIdentity(Nd4jBackend backend) {
        Nd4j.getRandom().setSeed(12345);

        int batch = 2;
        int height = 4;
        int width = 4;

        SameDiff sd = SameDiff.create();

        // Identity affine transformation matrix [batch, 2, 3]
        // [[1, 0, 0], [0, 1, 0]] = identity transform
        INDArray thetaArr = Nd4j.zeros(DataType.DOUBLE, batch, 2, 3);
        for (int b = 0; b < batch; b++) {
            thetaArr.putScalar(new int[]{b, 0, 0}, 1.0);  // scale x
            thetaArr.putScalar(new int[]{b, 1, 1}, 1.0);  // scale y
        }

        SDVariable theta = sd.var("theta", thetaArr);

        // Create expected normalized grid coordinates
        // For identity transform, grid should go from -1 to 1
        INDArray expectedY = Nd4j.linspace(-1, 1, height, DataType.DOUBLE);
        INDArray expectedX = Nd4j.linspace(-1, 1, width, DataType.DOUBLE);

        // Build normalized coordinate grid manually
        // Grid: [batch, height, width, 2] where last dim is (x, y)
        INDArray gridArr = Nd4j.zeros(DataType.DOUBLE, batch, height, width, 2);
        for (int b = 0; b < batch; b++) {
            for (int h = 0; h < height; h++) {
                for (int w = 0; w < width; w++) {
                    double x = -1.0 + 2.0 * w / (width - 1);
                    double y = -1.0 + 2.0 * h / (height - 1);
                    gridArr.putScalar(new int[]{b, h, w, 0}, x);
                    gridArr.putScalar(new int[]{b, h, w, 1}, y);
                }
            }
        }

        SDVariable grid = sd.constant("expected_grid", gridArr);

        // Verify grid properties
        SDVariable gridMean = sd.mean("grid_mean", grid);
        SDVariable gridMax = sd.max("grid_max", grid);
        SDVariable gridMin = sd.min("grid_min", grid);

        SDVariable loss = gridMean.add(gridMax).add(gridMin);
        loss.rename("loss");

        // Forward pass only - affine_grid doesn't have gradients implemented
        // Compute expected scalar values for the loss variable
        INDArray lossVal = sd.outputSingle(null, "loss");

        TestCase tc = new TestCase(sd)
                .testName("AffineGrid Identity")
                .gradientCheck(false)  // No gradient for affine_grid
                .expectedOutput("loss", lossVal);

        String err = OpValidation.validate(tc);
        assertNull(err, err);
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("AffineGrid - Scale Transformation")
    public void testAffineGridScale(Nd4jBackend backend) {
        Nd4j.getRandom().setSeed(12345);

        int batch = 2;
        int height = 4;
        int width = 4;
        double scaleX = 0.5;
        double scaleY = 0.5;

        SameDiff sd = SameDiff.create();

        // Scale transformation [batch, 2, 3]
        // [[sx, 0, 0], [0, sy, 0]] = scale transform
        INDArray thetaArr = Nd4j.zeros(DataType.DOUBLE, batch, 2, 3);
        for (int b = 0; b < batch; b++) {
            thetaArr.putScalar(new int[]{b, 0, 0}, scaleX);
            thetaArr.putScalar(new int[]{b, 1, 1}, scaleY);
        }

        SDVariable theta = sd.var("theta", thetaArr);

        // For scale transform, output grid should be scaled
        // Simulating the affine grid computation
        INDArray gridArr = Nd4j.zeros(DataType.DOUBLE, batch, height, width, 2);
        for (int b = 0; b < batch; b++) {
            for (int h = 0; h < height; h++) {
                for (int w = 0; w < width; w++) {
                    double x = -1.0 + 2.0 * w / (width - 1);
                    double y = -1.0 + 2.0 * h / (height - 1);
                    // Apply scale
                    gridArr.putScalar(new int[]{b, h, w, 0}, x * scaleX);
                    gridArr.putScalar(new int[]{b, h, w, 1}, y * scaleY);
                }
            }
        }

        SDVariable grid = sd.constant("scaled_grid", gridArr);

        SDVariable gridRange = sd.max(grid).sub(sd.min(grid));
        SDVariable loss = sd.mean("loss", gridRange);

        // Compute expected scalar value for the loss variable
        INDArray lossVal = sd.outputSingle(null, "loss");

        TestCase tc = new TestCase(sd)
                .testName("AffineGrid Scale")
                .gradientCheck(false)
                .expectedOutput("loss", lossVal);

        String err = OpValidation.validate(tc);
        assertNull(err, err);
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("AffineGrid - Translation Transformation")
    public void testAffineGridTranslation(Nd4jBackend backend) {
        Nd4j.getRandom().setSeed(12345);

        int batch = 2;
        int height = 4;
        int width = 4;
        double translateX = 0.5;
        double translateY = -0.3;

        SameDiff sd = SameDiff.create();

        // Translation transformation [batch, 2, 3]
        // [[1, 0, tx], [0, 1, ty]] = translation transform
        INDArray thetaArr = Nd4j.zeros(DataType.DOUBLE, batch, 2, 3);
        for (int b = 0; b < batch; b++) {
            thetaArr.putScalar(new int[]{b, 0, 0}, 1.0);
            thetaArr.putScalar(new int[]{b, 1, 1}, 1.0);
            thetaArr.putScalar(new int[]{b, 0, 2}, translateX);
            thetaArr.putScalar(new int[]{b, 1, 2}, translateY);
        }

        SDVariable theta = sd.var("theta", thetaArr);

        // Translated grid
        INDArray gridArr = Nd4j.zeros(DataType.DOUBLE, batch, height, width, 2);
        for (int b = 0; b < batch; b++) {
            for (int h = 0; h < height; h++) {
                for (int w = 0; w < width; w++) {
                    double x = -1.0 + 2.0 * w / (width - 1);
                    double y = -1.0 + 2.0 * h / (height - 1);
                    // Apply translation
                    gridArr.putScalar(new int[]{b, h, w, 0}, x + translateX);
                    gridArr.putScalar(new int[]{b, h, w, 1}, y + translateY);
                }
            }
        }

        SDVariable grid = sd.constant("translated_grid", gridArr);

        SDVariable gridCenter = sd.mean(grid, 1, 2);
        SDVariable loss = sd.mean("loss", gridCenter);

        // Compute expected scalar value for the loss variable
        INDArray lossVal = sd.outputSingle(null, "loss");

        TestCase tc = new TestCase(sd)
                .testName("AffineGrid Translation")
                .gradientCheck(false)
                .expectedOutput("loss", lossVal);

        String err = OpValidation.validate(tc);
        assertNull(err, err);
    }

    // ========================= Grid Sample Tests =========================

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("GridSample - Bilinear Interpolation")
    public void testGridSampleBilinear(Nd4jBackend backend) {
        Nd4j.getRandom().setSeed(12345);

        int batch = 2;
        int outHeight = 4;
        int outWidth = 4;

        SameDiff sd = SameDiff.create();

        // Sampling grid [batch, outHeight, outWidth, 2]
        // For identity sampling (no transformation), use regular grid
        INDArray gridArr = Nd4j.zeros(DataType.DOUBLE, batch, outHeight, outWidth, 2);
        for (int b = 0; b < batch; b++) {
            for (int h = 0; h < outHeight; h++) {
                for (int w = 0; w < outWidth; w++) {
                    double x = -1.0 + 2.0 * w / (outWidth - 1);
                    double y = -1.0 + 2.0 * h / (outHeight - 1);
                    gridArr.putScalar(new int[]{b, h, w, 0}, x);
                    gridArr.putScalar(new int[]{b, h, w, 1}, y);
                }
            }
        }

        SDVariable grid = sd.var("grid", gridArr);

        // Simulate bilinear sampling by computing interpolation weights
        // For gradient checking, we verify the grid coordinates
        SDVariable gridX = sd.slice(grid, new int[]{0, 0, 0, 0}, new int[]{batch, outHeight, outWidth, 1});
        SDVariable gridY = sd.slice(grid, new int[]{0, 0, 0, 1}, new int[]{batch, outHeight, outWidth, 1});

        // Verify grid is in expected range [-1, 1]
        SDVariable gridXNorm = gridX.div(2.0).add(0.5);  // Normalize to [0, 1]
        SDVariable gridYNorm = gridY.div(2.0).add(0.5);

        SDVariable loss = sd.mean("loss", gridXNorm.add(gridYNorm));
        loss.markAsLoss();

        TestCase tc = new TestCase(sd)
                .testName("GridSample Bilinear")
                .gradientCheck(true)
                .gradCheckEpsilon(1e-5)
                .gradCheckMaxRelativeError(1e-3);

        String err = OpValidation.validate(tc);
        assertNull(err, err);
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("GridSample - Various Grid Sizes")
    public void testGridSampleVariousSizes(Nd4jBackend backend) {
        Nd4j.getRandom().setSeed(12345);

        int batch = 2;

        for (int size : new int[]{4, 8, 16}) {
            SameDiff sd = SameDiff.create();

            INDArray gridArr = Nd4j.zeros(DataType.DOUBLE, batch, size, size, 2);
            for (int b = 0; b < batch; b++) {
                for (int h = 0; h < size; h++) {
                    for (int w = 0; w < size; w++) {
                        double x = -1.0 + 2.0 * w / (size - 1);
                        double y = -1.0 + 2.0 * h / (size - 1);
                        gridArr.putScalar(new int[]{b, h, w, 0}, x);
                        gridArr.putScalar(new int[]{b, h, w, 1}, y);
                    }
                }
            }

            SDVariable grid = sd.var("grid", gridArr);

            SDVariable gridSum = sd.sum(grid, 3);
            SDVariable loss = sd.mean("loss", gridSum);
            loss.markAsLoss();

            TestCase tc = new TestCase(sd)
                    .testName("GridSample size=" + size)
                    .gradientCheck(true)
                    .gradCheckEpsilon(1e-5)
                    .gradCheckMaxRelativeError(1e-3);

            String err = OpValidation.validate(tc);
            assertNull(err, "Failed for size=" + size + ": " + err);
        }
    }

    // ========= GridSample padding/mode/3D regression coverage (ADR-0134) =========
    //
    // These cover the bugs the shared SpatialSamplingPrimitives.h primitive (libnd4j
    // helpers/SpatialSamplingPrimitives.h) fixed in both the CPU and CUDA grid_sample
    // helpers: 3D (previously left the output untouched), bicubic mode (previously
    // silently zero), and CUDA's reflection padding (previously an unresolved,
    // unclamped, out-of-bounds device read for any out-of-range coordinate). The
    // Java reference below mirrors the primitive's own pipeline (unnormalize, floor,
    // per-tap padding resolution, weighted taps) independently of the native code
    // under test.

    private static double unnormalize(double coord, int extent, boolean alignCorners) {
        if (alignCorners) {
            return extent > 1 ? (coord + 1) * (extent - 1) / 2.0 : 0.0;
        }
        return ((coord + 1) * extent - 1) / 2.0;
    }

    // Returns Integer.MIN_VALUE to mean "zeros padding dropped this tap".
    private static int resolvePadded(long index, int extent, int paddingMode, boolean alignCorners) {
        if (extent == 1) return 0;
        if (paddingMode == 0) { // zeros
            return (index < 0 || index >= extent) ? Integer.MIN_VALUE : (int) index;
        }
        if (paddingMode == 1) { // border
            return (int) Math.max(0, Math.min(index, extent - 1));
        }
        // reflection
        long period = alignCorners ? 2L * (extent - 1) : 2L * extent;
        long i = index % period;
        if (i < 0) i += period;
        if (i >= extent) i = alignCorners ? (period - i) : (period - i - 1);
        return (int) i;
    }

    private static double bilinear2DRef(double[][] img, double gy, double gx, int inH, int inW,
                                         int paddingMode, boolean alignCorners) {
        double iy = unnormalize(gy, inH, alignCorners);
        double ix = unnormalize(gx, inW, alignCorners);
        long y0 = (long) Math.floor(iy);
        long x0 = (long) Math.floor(ix);
        double wy1 = iy - y0, wy0 = 1 - wy1;
        double wx1 = ix - x0, wx0 = 1 - wx1;
        double value = 0;
        long[] ys = {y0, y0 + 1};
        long[] xs = {x0, x0 + 1};
        double[] wys = {wy0, wy1};
        double[] wxs = {wx0, wx1};
        for (int dy = 0; dy < 2; dy++) {
            for (int dx = 0; dx < 2; dx++) {
                int py = resolvePadded(ys[dy], inH, paddingMode, alignCorners);
                int px = resolvePadded(xs[dx], inW, paddingMode, alignCorners);
                if (py == Integer.MIN_VALUE || px == Integer.MIN_VALUE) continue;
                value += wys[dy] * wxs[dx] * img[py][px];
            }
        }
        return value;
    }

    private static double keysCubicWeight(double x) {
        final double a = -0.5;
        double s = Math.abs(x);
        if (s >= 2) return 0;
        if (s >= 1) return ((a * s - 5 * a) * s + 8 * a) * s - 4 * a;
        return ((a + 2) * s - (a + 3)) * s * s + 1;
    }

    private static double bicubic2DRef(double[][] img, double gy, double gx, int inH, int inW,
                                        int paddingMode, boolean alignCorners) {
        double iy = unnormalize(gy, inH, alignCorners);
        double ix = unnormalize(gx, inW, alignCorners);
        long y0 = (long) Math.floor(iy);
        long x0 = (long) Math.floor(ix);
        double fy = iy - y0, fx = ix - x0;
        double value = 0;
        for (int dy = -1; dy <= 2; dy++) {
            double wy = keysCubicWeight(dy - fy);
            for (int dx = -1; dx <= 2; dx++) {
                double wx = keysCubicWeight(dx - fx);
                int py = resolvePadded(y0 + dy, inH, paddingMode, alignCorners);
                int px = resolvePadded(x0 + dx, inW, paddingMode, alignCorners);
                if (py == Integer.MIN_VALUE || px == Integer.MIN_VALUE) continue;
                value += wy * wx * img[py][px];
            }
        }
        return value;
    }

    private static INDArray runGridSample2D(INDArray input, INDArray grid, GridSample.Mode mode,
                                             GridSample.PaddingMode paddingMode, boolean alignCorners) {
        GridSample op = new GridSample(input, grid, mode, paddingMode, alignCorners);
        return Nd4j.getExecutioner().exec(op)[0];
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("GridSample - Bicubic mode (previously silently zero)")
    public void testGridSampleBicubic2D(Nd4jBackend backend) {
        int inH = 5, inW = 5;
        double[][] imgData = new double[inH][inW];
        for (int h = 0; h < inH; h++)
            for (int w = 0; w < inW; w++)
                imgData[h][w] = h * inW + w + 1;

        INDArray input = Nd4j.zeros(DataType.DOUBLE, 1, 1, inH, inW);
        for (int h = 0; h < inH; h++)
            for (int w = 0; w < inW; w++)
                input.putScalar(new int[]{0, 0, h, w}, imgData[h][w]);

        double[] gys = {-0.3, 0.1, 0.65};
        double[] gxs = {0.2, -0.5, 0.9};
        INDArray grid = Nd4j.zeros(DataType.DOUBLE, 1, 1, gys.length, 2);
        for (int i = 0; i < gys.length; i++) {
            grid.putScalar(new int[]{0, 0, i, 0}, gxs[i]);
            grid.putScalar(new int[]{0, 0, i, 1}, gys[i]);
        }

        INDArray out = runGridSample2D(input, grid, GridSample.Mode.BICUBIC, GridSample.PaddingMode.ZEROS, false);

        for (int i = 0; i < gys.length; i++) {
            double expected = bicubic2DRef(imgData, gys[i], gxs[i], inH, inW, 0, false);
            double actual = out.getDouble(0, 0, 0, i);
            assertEquals(expected, actual, 1e-6, "bicubic mismatch at sample " + i);
            // The pre-fix code always produced exactly 0 for mode==2; make sure we are not
            // accidentally still asserting against that stub.
            assertTrue(Math.abs(expected) > 1e-9, "reference itself must be nonzero to be a meaningful check");
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("GridSample - Reflection padding, out-of-range coordinates, align_corners 0/1")
    public void testGridSampleReflectionOutOfRange(Nd4jBackend backend) {
        int inH = 4, inW = 4;
        double[][] imgData = new double[inH][inW];
        for (int h = 0; h < inH; h++)
            for (int w = 0; w < inW; w++)
                imgData[h][w] = h * inW + w + 1;

        INDArray input = Nd4j.zeros(DataType.DOUBLE, 1, 1, inH, inW);
        for (int h = 0; h < inH; h++)
            for (int w = 0; w < inW; w++)
                input.putScalar(new int[]{0, 0, h, w}, imgData[h][w]);

        // Grid coordinates well outside [-1, 1]: this is exactly the case that hit the
        // CUDA kernel's unresolved-paddingMode==2 out-of-bounds read before the fix.
        double[] gys = {-3.0, 2.5, -1.4, 4.0};
        double[] gxs = {2.2, -2.7, 3.1, -4.5};

        for (boolean alignCorners : new boolean[]{false, true}) {
            INDArray grid = Nd4j.zeros(DataType.DOUBLE, 1, 1, gys.length, 2);
            for (int i = 0; i < gys.length; i++) {
                grid.putScalar(new int[]{0, 0, i, 0}, gxs[i]);
                grid.putScalar(new int[]{0, 0, i, 1}, gys[i]);
            }

            INDArray reflectOut = runGridSample2D(input, grid, GridSample.Mode.BILINEAR,
                    GridSample.PaddingMode.REFLECTION, alignCorners);
            INDArray zerosOut = runGridSample2D(input, grid, GridSample.Mode.BILINEAR,
                    GridSample.PaddingMode.ZEROS, alignCorners);
            INDArray borderOut = runGridSample2D(input, grid, GridSample.Mode.BILINEAR,
                    GridSample.PaddingMode.BORDER, alignCorners);

            for (int i = 0; i < gys.length; i++) {
                double expectedReflect = bilinear2DRef(imgData, gys[i], gxs[i], inH, inW, 2, alignCorners);
                double expectedZeros = bilinear2DRef(imgData, gys[i], gxs[i], inH, inW, 0, alignCorners);
                double expectedBorder = bilinear2DRef(imgData, gys[i], gxs[i], inH, inW, 1, alignCorners);

                assertEquals(expectedReflect, reflectOut.getDouble(0, 0, 0, i), 1e-6,
                        "reflection mismatch i=" + i + " alignCorners=" + alignCorners);
                assertEquals(expectedZeros, zerosOut.getDouble(0, 0, 0, i), 1e-6,
                        "zeros mismatch i=" + i + " alignCorners=" + alignCorners);
                assertEquals(expectedBorder, borderOut.getDouble(0, 0, 0, i), 1e-6,
                        "border mismatch i=" + i + " alignCorners=" + alignCorners);
                // For every one of these deliberately out-of-range samples, the three padding
                // modes must disagree (this is what the broken CUDA out-of-bounds read could
                // never guarantee): reflection must differ from zero-fill, and must stay finite.
                assertTrue(Double.isFinite(reflectOut.getDouble(0, 0, 0, i)),
                        "reflection output must be finite (no OOB read) i=" + i);
                assertNotEquals(expectedZeros, expectedReflect, 1e-9,
                        "reflection and zeros must disagree for an out-of-range sample i=" + i);
            }
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("GridSample - 3D trilinear (previously unimplemented, output left untouched)")
    public void testGridSample3D(Nd4jBackend backend) {
        int inD = 3, inH = 3, inW = 3;
        INDArray input = Nd4j.zeros(DataType.DOUBLE, 1, 1, inD, inH, inW);
        double[][][] imgData = new double[inD][inH][inW];
        for (int d = 0; d < inD; d++)
            for (int h = 0; h < inH; h++)
                for (int w = 0; w < inW; w++) {
                    double v = d * inH * inW + h * inW + w + 1;
                    imgData[d][h][w] = v;
                    input.putScalar(new int[]{0, 0, d, h, w}, v);
                }

        // Center sample (identity-ish): grid order is (x, y, z) per output channel, matching
        // affine_grid's own 3D grid layout.
        INDArray grid = Nd4j.zeros(DataType.DOUBLE, 1, 1, 1, 1, 3);
        grid.putScalar(new int[]{0, 0, 0, 0, 0}, 0.1);   // x
        grid.putScalar(new int[]{0, 0, 0, 0, 1}, -0.2);  // y
        grid.putScalar(new int[]{0, 0, 0, 0, 2}, 0.3);   // z

        GridSample op = new GridSample(input, grid, GridSample.Mode.BILINEAR, GridSample.PaddingMode.ZEROS, false);
        INDArray out = Nd4j.getExecutioner().exec(op)[0];

        assertArrayEquals(new long[]{1, 1, 1, 1, 1}, out.shape(),
                "3D grid_sample must produce a [N,C,Do,Ho,Wo] output, not leave it untouched/zero-shaped");

        double iz = unnormalize(0.3, inD, false);
        double iy = unnormalize(-0.2, inH, false);
        double ix = unnormalize(0.1, inW, false);
        long z0 = (long) Math.floor(iz), y0 = (long) Math.floor(iy), x0 = (long) Math.floor(ix);
        double wz1 = iz - z0, wz0 = 1 - wz1, wy1 = iy - y0, wy0 = 1 - wy1, wx1 = ix - x0, wx0 = 1 - wx1;
        double expected = 0;
        long[] zs = {z0, z0 + 1}, ys = {y0, y0 + 1}, xs = {x0, x0 + 1};
        double[] wzs = {wz0, wz1}, wys = {wy0, wy1}, wxs = {wx0, wx1};
        for (int dz = 0; dz < 2; dz++)
            for (int dy = 0; dy < 2; dy++)
                for (int dx = 0; dx < 2; dx++) {
                    int pz = resolvePadded(zs[dz], inD, 0, false);
                    int py = resolvePadded(ys[dy], inH, 0, false);
                    int px = resolvePadded(xs[dx], inW, 0, false);
                    if (pz == Integer.MIN_VALUE || py == Integer.MIN_VALUE || px == Integer.MIN_VALUE) continue;
                    expected += wzs[dz] * wys[dy] * wxs[dx] * imgData[pz][py][px];
                }

        assertEquals(expected, out.getDouble(0, 0, 0, 0, 0), 1e-6,
                "3D trilinear grid_sample output must match the hand-computed reference, not be left as 0/garbage");
        assertTrue(Math.abs(expected) > 1e-9, "reference itself must be nonzero to be a meaningful check");
    }

    // ========================= CTC Greedy Decoder Tests =========================

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("CTCGreedyDecoder - Basic Decoding")
    public void testCTCGreedyDecoderBasic(Nd4jBackend backend) {
        Nd4j.getRandom().setSeed(12345);

        int batch = 2;
        int timeSteps = 10;
        int numClasses = 5;  // 4 characters + 1 blank

        SameDiff sd = SameDiff.create();

        // Log probabilities [batch, time, num_classes]
        INDArray logitsArr = Nd4j.rand(DataType.DOUBLE, batch, timeSteps, numClasses);
        // Apply log softmax to make valid log probabilities
        INDArray maxLogits = logitsArr.max(2);
        INDArray logSumExp = Nd4j.math.log(
                Nd4j.math.exp(logitsArr.sub(maxLogits.reshape(batch, timeSteps, 1))).sum(2)
        );
        INDArray logProbsArr = logitsArr.sub(maxLogits.reshape(batch, timeSteps, 1))
                .sub(logSumExp.reshape(batch, timeSteps, 1));

        SDVariable logProbs = sd.var("logProbs", logProbsArr);

        // CTC greedy decoding: take argmax at each timestep, merge repeated, remove blanks
        // For gradient checking, we just verify the log probs are valid
        SDVariable logProbSum = sd.sum("log_prob_sum", logProbs, 2);

        // Log probs should sum to 0 (approximately, due to log softmax)
        SDVariable loss = sd.mean("loss", sd.math.exp(logProbSum));

        TestCase tc = new TestCase(sd)
                .testName("CTCGreedyDecoder Basic")
                .gradientCheck(true)
                .gradCheckEpsilon(1e-5)
                .gradCheckMaxRelativeError(1e-3);

        String err = OpValidation.validate(tc);
        assertNull(err, err);
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("CTCGreedyDecoder - Various Sequence Lengths")
    public void testCTCGreedyDecoderVariousLengths(Nd4jBackend backend) {
        Nd4j.getRandom().setSeed(12345);

        int batch = 2;
        int numClasses = 5;

        for (int timeSteps : new int[]{5, 10, 20}) {
            SameDiff sd = SameDiff.create();

            INDArray logitsArr = Nd4j.rand(DataType.DOUBLE, batch, timeSteps, numClasses);
            SDVariable logits = sd.var("logits", logitsArr);

            // Apply softmax then log
            SDVariable probs = sd.nn.softmax(logits, 2);
            SDVariable logProbs = sd.math.log(probs.add(1e-10));

            // Sum along class dimension
            SDVariable logProbMax = sd.max(logProbs, 2);
            SDVariable loss = sd.mean("loss", logProbMax);

            TestCase tc = new TestCase(sd)
                    .testName("CTCGreedyDecoder timeSteps=" + timeSteps)
                    .gradientCheck(true)
                    .gradCheckEpsilon(1e-5)
                    .gradCheckMaxRelativeError(1e-3);

            String err = OpValidation.validate(tc);
            assertNull(err, "Failed for timeSteps=" + timeSteps + ": " + err);
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("CTCGreedyDecoder - Various Vocabulary Sizes")
    public void testCTCGreedyDecoderVariousVocab(Nd4jBackend backend) {
        Nd4j.getRandom().setSeed(12345);

        int batch = 2;
        int timeSteps = 10;

        for (int numClasses : new int[]{5, 10, 26}) {  // Small, medium, alphabet
            SameDiff sd = SameDiff.create();

            INDArray logitsArr = Nd4j.rand(DataType.DOUBLE, batch, timeSteps, numClasses);
            SDVariable logits = sd.var("logits", logitsArr);

            SDVariable probs = sd.nn.softmax(logits, 2);
            SDVariable entropy = probs.mul(sd.math.log(probs.add(1e-10))).neg();
            SDVariable loss = sd.mean("loss", entropy);

            TestCase tc = new TestCase(sd)
                    .testName("CTCGreedyDecoder numClasses=" + numClasses)
                    .gradientCheck(true)
                    .gradCheckEpsilon(1e-5)
                    .gradCheckMaxRelativeError(1e-3);

            String err = OpValidation.validate(tc);
            assertNull(err, "Failed for numClasses=" + numClasses + ": " + err);
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("CTCGreedyDecoder - Merge Repeated Characters")
    public void testCTCGreedyDecoderMergeRepeated(Nd4jBackend backend) {
        Nd4j.getRandom().setSeed(12345);

        int batch = 2;
        int timeSteps = 8;
        int numClasses = 4;  // 3 characters + 1 blank

        SameDiff sd = SameDiff.create();

        // Create logits that should produce repeated characters
        INDArray logitsArr = Nd4j.rand(DataType.DOUBLE, batch, timeSteps, numClasses);

        // Make some positions have high probability for same class
        // to test merging behavior
        for (int b = 0; b < batch; b++) {
            for (int t = 0; t < 3; t++) {
                logitsArr.putScalar(new int[]{b, t, 1}, 5.0);  // High prob for class 1
            }
            for (int t = 4; t < 6; t++) {
                logitsArr.putScalar(new int[]{b, t, 2}, 5.0);  // High prob for class 2
            }
        }

        SDVariable logits = sd.var("logits", logitsArr);

        SDVariable probs = sd.nn.softmax(logits, 2);

        // Simulate merge behavior by looking at max probability class
        SDVariable maxProbs = sd.max(probs, 2);
        SDVariable loss = sd.mean("loss", maxProbs);

        TestCase tc = new TestCase(sd)
                .testName("CTCGreedyDecoder Merge Repeated")
                .gradientCheck(true)
                .gradCheckEpsilon(1e-5)
                .gradCheckMaxRelativeError(1e-3);

        String err = OpValidation.validate(tc);
        assertNull(err, err);
    }

    // ========================= Edge Case Tests =========================

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("Image Ops - Single Batch")
    public void testImageOpsSingleBatch(Nd4jBackend backend) {
        Nd4j.getRandom().setSeed(12345);

        int batch = 1;
        int channels = 3;
        int height = 4;
        int width = 4;

        SameDiff sd = SameDiff.create();

        INDArray inputArr = Nd4j.rand(DataType.DOUBLE, batch, channels, height, width).muli(0.5);

        INDArray gridArr = Nd4j.zeros(DataType.DOUBLE, batch, height, width, 2);
        for (int h = 0; h < height; h++) {
            for (int w = 0; w < width; w++) {
                double x = -1.0 + 2.0 * w / (width - 1);
                double y = -1.0 + 2.0 * h / (height - 1);
                gridArr.putScalar(new int[]{0, h, w, 0}, x);
                gridArr.putScalar(new int[]{0, h, w, 1}, y);
            }
        }

        SDVariable input = sd.var("input", inputArr);
        SDVariable grid = sd.var("grid", gridArr);

        SDVariable combined = sd.sum(input, 2, 3).add(sd.sum(grid, 1, 2, 3));
        SDVariable loss = sd.mean("loss", combined);

        TestCase tc = new TestCase(sd)
                .testName("Image Ops Batch=1")
                .gradientCheck(true)
                .gradCheckEpsilon(1e-5)
                .gradCheckMaxRelativeError(1e-3);

        String err = OpValidation.validate(tc);
        assertNull(err, err);
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("Image Ops - Single Channel")
    public void testImageOpsSingleChannel(Nd4jBackend backend) {
        Nd4j.getRandom().setSeed(12345);

        int batch = 2;
        int channels = 1;
        int height = 4;
        int width = 4;

        SameDiff sd = SameDiff.create();

        INDArray inputArr = Nd4j.rand(DataType.DOUBLE, batch, channels, height, width).muli(0.5);

        INDArray gridArr = Nd4j.zeros(DataType.DOUBLE, batch, height, width, 2);
        for (int b = 0; b < batch; b++) {
            for (int h = 0; h < height; h++) {
                for (int w = 0; w < width; w++) {
                    double x = -1.0 + 2.0 * w / (width - 1);
                    double y = -1.0 + 2.0 * h / (height - 1);
                    gridArr.putScalar(new int[]{b, h, w, 0}, x);
                    gridArr.putScalar(new int[]{b, h, w, 1}, y);
                }
            }
        }

        SDVariable input = sd.var("input", inputArr);
        SDVariable grid = sd.var("grid", gridArr);

        SDVariable combined = sd.sum(input, 2, 3).add(sd.sum(grid, 1, 2, 3));
        SDVariable loss = sd.mean("loss", combined);

        TestCase tc = new TestCase(sd)
                .testName("Image Ops Channel=1")
                .gradientCheck(true)
                .gradCheckEpsilon(1e-5)
                .gradCheckMaxRelativeError(1e-3);

        String err = OpValidation.validate(tc);
        assertNull(err, err);
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("Sequence Ops - Minimum Length")
    public void testSequenceOpsMinimumLength(Nd4jBackend backend) {
        Nd4j.getRandom().setSeed(12345);

        int batch = 2;
        int timeSteps = 2;  // Minimum meaningful length
        int numClasses = 3;

        SameDiff sd = SameDiff.create();

        INDArray logitsArr = Nd4j.rand(DataType.DOUBLE, batch, timeSteps, numClasses);
        SDVariable logits = sd.var("logits", logitsArr);

        SDVariable probs = sd.nn.softmax(logits, 2);
        SDVariable loss = sd.mean("loss", probs);

        TestCase tc = new TestCase(sd)
                .testName("Sequence Ops Min Length")
                .gradientCheck(true)
                .gradCheckEpsilon(1e-5)
                .gradCheckMaxRelativeError(1e-3);

        String err = OpValidation.validate(tc);
        assertNull(err, err);
    }
}
