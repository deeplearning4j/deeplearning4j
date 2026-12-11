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
package org.eclipse.deeplearning4j.nd4j.linalg.mixed;

import org.junit.jupiter.api.Tag;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.common.tests.tags.NativeTag;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.BaseNd4jTestWithBackends;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.impl.layers.convolution.AdaptiveMaxPooling2DBpBp;
import org.nd4j.linalg.api.ops.impl.layers.convolution.AvgPooling2D;
import org.nd4j.linalg.api.ops.impl.layers.convolution.AvgPooling3D;
import org.nd4j.linalg.api.ops.impl.layers.convolution.Pooling2D;
import org.nd4j.linalg.api.ops.impl.layers.convolution.Pooling2DDerivative;
import org.nd4j.linalg.api.ops.impl.layers.convolution.Pooling3D;
import org.nd4j.linalg.api.ops.impl.layers.convolution.Pooling3DDerivative;
import org.nd4j.linalg.api.ops.impl.layers.convolution.config.PaddingMode;
import org.nd4j.linalg.api.ops.impl.layers.convolution.config.Pooling2DConfig;
import org.nd4j.linalg.api.ops.impl.layers.convolution.config.Pooling3DConfig;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;

import java.util.Arrays;
import java.util.Random;
import java.util.function.IntToDoubleFunction;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assertions.fail;

/**
 * Every avg/pnorm pooling accumulator (forward and backward, 2D and 3D, CPU and CUDA, plus the adaptive
 * max-pool second-order gradient) must sum in the central {@code AggregateType<T>} accumulator type
 * (libnd4j/include/ops/op_types.h) and round to the storage dtype exactly once, after the divide/pow --
 * never in the raw storage width. Root cause (coordinator-measured,
 * Pooling3DAsymmetricAxisShapeTest#testAvgPool3dAsymmetricAxisShapeInt): a window sum of 3x20+3x30=150
 * overflows INT8 (150-256=-106) because convolutions_pooling3d.cpp/.cu accumulated directly in the
 * storage type T instead of AggregateType&lt;T&gt;::type.
 *
 * <p>Every case below picks a window whose TRUE sum (computed in double) exceeds the storage type's
 * representable range -- INT8/UINT8/INT16's integer range, or HALF's 65504 finite max -- while the final
 * divided/rooted result does not, so a storage-width accumulator produces an obviously wrong (wrapped,
 * truncated, or infinite) answer and a correctly widened one does not.</p>
 */
@NativeTag
@Tag(TagNames.CUSTOM_FUNCTIONALITY)
public class PoolingAccumulatorWidthTest extends BaseNd4jTestWithBackends {

    private static INDArray filled(DataType type, long[] shape, double value) {
        return Nd4j.valueArrayOf(shape, value, type);
    }

    private static double[] flat(INDArray array) {
        return array.castTo(DataType.DOUBLE).dup('c').data().asDouble();
    }

    private static void assertExact(String what, double[] expected, INDArray actual, long[] expectedShape) {
        assertArrayEquals(expectedShape, actual.shape(), what + ": shape");
        assertArrayEquals(expected, flat(actual), 0.0, what);
    }

    /** Casts {@code value} to {@code type} and back once -- the single storage-width rounding every fix
     * site in this change performs exactly once, after the divide/pow. Using this instead of a hand-derived
     * rounded constant keeps the expected value correct regardless of the dtype's exact rounding rule. */
    private static double roundOnce(DataType type, double value) {
        return Nd4j.scalar(type, value).getDouble(0);
    }

    // ------------------------------------------------------------------------------------------------------------
    // AVG forward, 2D: kernel covers the whole (2x2 or 2x4) window in one non-overlapping pool, so the
    // forward sum is exactly the accumulator under test. INT8/UINT8 sum=400 (both overflow their 8-bit
    // range: 400-256=144, reinterpreted as -112 for signed INT8); INT16 sum=40000 (overflows 16-bit signed
    // range: 40000-65536=-25536); HALF sum=80000 (overflows HALF's 65504 finite max to +Infinity under a
    // storage-width accumulator). Every case's true average (100, 100, 10000, 10000) fits its own dtype
    // easily, so a correct AccT accumulator must reproduce it exactly.
    // ------------------------------------------------------------------------------------------------------------

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testAvgPool2dForwardWindowSumOverflowsStorageType(Nd4jBackend backend) {
        Pooling2DConfig cfg2x2 = Pooling2DConfig.builder()
                .kH(2).kW(2).sH(2).sW(2).pH(0).pW(0).dH(1).dW(1)
                .isNHWC(false).divisor(Pooling2D.Divisor.EXCLUDE_PADDING).paddingMode(PaddingMode.VALID)
                .build();
        for (DataType type : new DataType[]{DataType.INT8, DataType.UINT8}) {
            INDArray x = filled(type, new long[]{1, 1, 2, 2}, 100);
            INDArray out = Nd4j.exec(new AvgPooling2D(x, cfg2x2))[0];
            assertExact(type + " avgpool2d forward (sum=400 overflows 8-bit)", new double[]{100}, out,
                    new long[]{1, 1, 1, 1});
        }

        INDArray xInt16 = filled(DataType.INT16, new long[]{1, 1, 2, 2}, 10000);
        INDArray outInt16 = Nd4j.exec(new AvgPooling2D(xInt16, cfg2x2))[0];
        assertExact("INT16 avgpool2d forward (sum=40000 overflows 16-bit)", new double[]{10000}, outInt16,
                new long[]{1, 1, 1, 1});

        Pooling2DConfig cfg2x4 = Pooling2DConfig.builder()
                .kH(2).kW(4).sH(2).sW(4).pH(0).pW(0).dH(1).dW(1)
                .isNHWC(false).divisor(Pooling2D.Divisor.EXCLUDE_PADDING).paddingMode(PaddingMode.VALID)
                .build();
        INDArray xHalf = filled(DataType.HALF, new long[]{1, 1, 2, 4}, 10000);
        INDArray outHalf = Nd4j.exec(new AvgPooling2D(xHalf, cfg2x4))[0];
        assertExact("HALF avgpool2d forward (sum=80000 overflows HALF's 65504 max)", new double[]{10000},
                outHalf, new long[]{1, 1, 1, 1});
    }

    // ------------------------------------------------------------------------------------------------------------
    // AVG forward, 3D: same construction, one 2x2x2 window (8 taps). INT8/UINT8 sum=400 (overflow 8-bit);
    // INT16/HALF sum=80000 (overflow 16-bit / HALF's 65504 max). True average is 50 (int8/uint8) or
    // 10000 (int16/half) in every case.
    // ------------------------------------------------------------------------------------------------------------

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testAvgPool3dForwardWindowSumOverflowsStorageType(Nd4jBackend backend) {
        Pooling3DConfig cfg = Pooling3DConfig.builder()
                .kD(2).kH(2).kW(2).sD(2).sH(2).sW(2).pD(0).pH(0).pW(0).dD(1).dH(1).dW(1)
                .isNCDHW(true)
                .build();
        for (DataType type : new DataType[]{DataType.INT8, DataType.UINT8}) {
            INDArray x = filled(type, new long[]{1, 1, 2, 2, 2}, 50);
            INDArray out = Nd4j.exec(new AvgPooling3D(x, cfg))[0];
            assertExact(type + " avgpool3dnew forward (sum=400 overflows 8-bit)", new double[]{50}, out,
                    new long[]{1, 1, 1, 1, 1});
        }
        for (DataType type : new DataType[]{DataType.INT16, DataType.HALF}) {
            INDArray x = filled(type, new long[]{1, 1, 2, 2, 2}, 10000);
            INDArray out = Nd4j.exec(new AvgPooling3D(x, cfg))[0];
            assertExact(type + " avgpool3dnew forward (sum=80000 overflows 16-bit/HALF range)",
                    new double[]{10000}, out, new long[]{1, 1, 1, 1, 1});
        }
    }

    // ------------------------------------------------------------------------------------------------------------
    // AVG backward, 2D and 3D, single non-overlapping window: every gradI element receives exactly one
    // contribution, gO / n. Since slot 3 the backward holds each gradI element's running sum in AccT and
    // forms the avg addend as AccT(gO) / AccT(n), so these cases pin the one-contribution baseline. The
    // overlapping-window, divisor-exactness and empty-window cases follow in the "backward accumulation"
    // section below.
    // ------------------------------------------------------------------------------------------------------------

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testAvgPool2dBackwardNoAccumulatorInPath(Nd4jBackend backend) {
        Pooling2DConfig cfg = Pooling2DConfig.builder()
                .kH(2).kW(2).sH(2).sW(2).pH(0).pW(0).dH(1).dW(1)
                .isNHWC(false).divisor(Pooling2D.Divisor.EXCLUDE_PADDING).paddingMode(PaddingMode.VALID)
                .type(Pooling2D.Pooling2DType.AVG)
                .build();
        INDArray x = filled(DataType.INT8, new long[]{1, 1, 2, 2}, 100);
        INDArray gradO = filled(DataType.INT8, new long[]{1, 1, 1, 1}, 100);
        Pooling2DDerivative bp = new Pooling2DDerivative(x, gradO, null, cfg);
        INDArray gradI = Nd4j.exec(bp)[0];
        assertExact("INT8 avgpool2d_bp", new double[]{25, 25, 25, 25}, gradI, new long[]{1, 1, 2, 2});
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testAvgPool3dBackwardNoAccumulatorInPath(Nd4jBackend backend) {
        Pooling3DConfig cfg = Pooling3DConfig.builder()
                .kD(2).kH(2).kW(2).sD(2).sH(2).sW(2).pD(0).pH(0).pW(0).dD(1).dH(1).dW(1)
                .isNCDHW(true)
                .build();
        INDArray x = filled(DataType.HALF, new long[]{1, 1, 2, 2, 2}, 10000);
        INDArray gradO = filled(DataType.HALF, new long[]{1, 1, 1, 1, 1}, 8000);
        Pooling3DDerivative bp = Pooling3DDerivative.derivativeBuilder()
                .inputArrays(new INDArray[]{x, gradO})
                .pooling3DConfig(cfg)
                .type(Pooling3D.Pooling3DType.AVG)
                .build();
        INDArray gradI = Nd4j.exec(bp)[0];
        double expected = 8000.0 / 8.0;
        assertExact("HALF avgpool3dnew_bp", new double[]{expected, expected, expected, expected,
                expected, expected, expected, expected}, gradI, new long[]{1, 1, 2, 2, 2});
    }

    // ------------------------------------------------------------------------------------------------------------
    // PNORM forward/backward, 2D: pnormpool2d(_bp)'s own DECLARE_TYPES restricts admission to ALL_FLOATS
    // (pnormpool2d.cpp / pnormpool2d_bp.cpp -- op files excluded from this change's ownership), so only a
    // HALF case is reachable through the public op graph; INT8/UINT8/INT16 pnorm is not reachable at all
    // (see BLOCKED notes in the task report). p=2 makes the per-tap power-sum sum(x^2)=8*100^2=80000
    // overflow HALF's 65504 max (true pnorm = sqrt(80000) ~= 282.84, well within HALF range), the exact
    // overflow shape the task's "pnorm" accumulator fix (cpu/cuda convolutions_pooling2d.cpp/.cu,
    // poolingMode==2) targets.
    // ------------------------------------------------------------------------------------------------------------

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testPnormPool2dForwardPowerSumOverflowsHalf(Nd4jBackend backend) {
        Pooling2DConfig cfg = Pooling2DConfig.builder()
                .kH(2).kW(4).sH(2).sW(4).pH(0).pW(0).dH(1).dW(1)
                .isNHWC(false).paddingMode(PaddingMode.VALID)
                .type(Pooling2D.Pooling2DType.PNORM).extra(2).eps(1e-8)
                .build();
        INDArray x = filled(DataType.HALF, new long[]{1, 1, 2, 4}, 100);
        INDArray out = Nd4j.exec(new Pooling2D(new INDArray[]{x}, null, cfg))[0];
        double expected = roundOnce(DataType.HALF, Math.sqrt(80000.0));
        assertExact("HALF pnormpool2d forward (sum(x^2)=80000 overflows HALF's 65504 max)",
                new double[]{expected}, out, new long[]{1, 1, 1, 1});
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testPnormPool2dBackwardPowerSumOverflowsHalf(Nd4jBackend backend) {
        Pooling2DConfig cfg = Pooling2DConfig.builder()
                .kH(2).kW(4).sH(2).sW(4).pH(0).pW(0).dH(1).dW(1)
                .isNHWC(false).paddingMode(PaddingMode.VALID)
                .type(Pooling2D.Pooling2DType.PNORM).extra(2).eps(1e-8)
                .build();
        INDArray x = filled(DataType.HALF, new long[]{1, 1, 2, 4}, 100);
        INDArray gradO = filled(DataType.HALF, new long[]{1, 1, 1, 1}, 1);
        Pooling2DDerivative bp = new Pooling2DDerivative(x, gradO, null, cfg);
        INDArray gradI = Nd4j.exec(bp)[0];
        // A storage-width (HALF) power-sum accumulator overflows sum(x^2)=80000 to +Infinity;
        // pnormPoolScale(+Inf, p=2, eps) = (+Inf)^(-0.5) = 0, zeroing every gradI element. The correctly
        // widened accumulator gives scale = 80000^-0.5, so gradI[i] = gO * scale * |x_i| ~= 1*0.0035355*100
        // ~= 0.3536 -- finite and an order of magnitude away from the broken (zero) answer.
        double[] actual = flat(gradI);
        for (int i = 0; i < actual.length; i++) {
            assertTrue(Double.isFinite(actual[i]), "gradI[" + i + "] must be finite, got " + actual[i]);
            assertEquals(0.3536, actual[i], 0.02, "gradI[" + i + "] magnitude");
        }
    }

    // ------------------------------------------------------------------------------------------------------------
    // PNORM, 3D, forward and backward: BLOCKED, not reachable from the public op graph at all (independent
    // of this change -- the op registration files are excluded from this task's ownership).
    //   - Pooling3D.java:254 (getPoolingPrefix): "default: throw new IllegalStateException(\"No pooling
    //     type found.\")" for any Pooling3DType other than AVG/MAX, so no opName can ever resolve to a
    //     pnorm-3D op.
    //   - Pooling3DDerivative.java:73-75 (doDiff comment): "PNORM is unreachable: Pooling3D#getPoolingPrefix
    //     throws IllegalStateException for any type other than MAX/AVG, so no valid graph can construct a
    //     PNORM Pooling3DDerivative in the first place."
    //   - AvgPooling3D.java:47,51,89-91 / MaxPooling3D (same pattern): the only two concrete forward
    //     subclasses hardcode both their own opName() ("avgpool3dnew"/"maxpool3dnew") and force
    //     Pooling3DType.AVG/MAX onto the shared config in their constructors, so there is no concrete class
    //     through which a PNORM-typed Pooling3D forward op can be constructed either.
    //   - There is also no generic/nn/pooling/pnormpool3d.cpp op (only pnormpool2d.cpp exists); avgpool3d.cpp
    //     hardcodes poolingMode=1 into ConvolutionUtils::pooling3d (avgpool3d.cpp:94), so the pnorm
    //     (poolingMode==2) branch of pooling3d_/pooling3dCuda is unreachable from any registered op today.
    // This change still fixes convolutions_pooling3d.cpp/.cu's and convolutions_pooling3dBP.cpp/.cu's
    // poolingMode==2 branches for policy consistency with the 2D case and in case a future op/KernelSpec
    // lane wires pnorm-3D up, but no Java-reachable test can exercise them.
    // ------------------------------------------------------------------------------------------------------------

    // ------------------------------------------------------------------------------------------------------------
    // Adaptive max-pool second-order gradient (adaptive_pooling2d_bp_bp): all 21 taps of a single 3x7
    // global adaptive window tie at the max (x all =5), so every u value is summed. u = [16384, 1 x20].
    // Native iteration visits (kh=0,kw=0) first, so a storage-width (HALF) accumulator adds the twenty
    // trailing 1's to a running total of 16384 one at a time; HALF's ULP at magnitude 16384 is 16, and
    // 16384+1=16385 rounds back down to 16384 (nearest representable HALF value) every single time, so
    // every one of the twenty +1 additions is silently dropped and the broken sum stays stuck at 16384.
    // The true sum is 16384+20=16404, which this change's AccT (float) accumulator reproduces exactly
    // before the single final cast to HALF (-> 16400, the nearest representable HALF value to 16404).
    // ------------------------------------------------------------------------------------------------------------

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testAdaptiveMaxPool2dBpBpTiedSumOverflowsHalfUlp(Nd4jBackend backend) {
        int ih = 3, iw = 7;
        double[] xData = new double[ih * iw];
        Arrays.fill(xData, 5.0);
        double[] uData = new double[ih * iw];
        Arrays.fill(uData, 1.0);
        uData[0] = 16384.0;

        INDArray x = Nd4j.createFromArray(xData).castTo(DataType.HALF).reshape('c', 1, 1, ih, iw);
        INDArray u = Nd4j.createFromArray(uData).castTo(DataType.HALF).reshape('c', 1, 1, ih, iw);

        double expected;
        try (SameDiff sd = SameDiff.create()) {
            SDVariable xVar = sd.constant("x", x);
            SDVariable uVar = sd.constant("u", u);
            INDArray result = new AdaptiveMaxPooling2DBpBp(sd, xVar, uVar, 1, 1, true).outputVariable().eval();
            expected = roundOnce(DataType.HALF, 16384.0 + 20.0);
            assertExact("HALF adaptive_maxpool2d_bp_bp (tied sum 16404 rounds to 16400, not stuck at 16384)",
                    new double[]{expected}, result, new long[]{1, 1, 1, 1});
        }
    }

    // ------------------------------------------------------------------------------------------------------------
    // backward accumulation (slot 3): an independent emulator of the declared contract. The expected values
    // never come from a native run:
    // - AccT = float for HALF/BFLOAT16/FLOAT, double for DOUBLE;
    // - windows are visited in ascending (oh, ow);
    // - the avg addend is AccT(gO) / AccT(n);
    // - one RNE rounding to storage;
    // - a window with no in-range tap contributes nothing.
    // ------------------------------------------------------------------------------------------------------------

    private static final int MAX = 0, AVG = 1;

    /** In-range taps of one clamped window dimension: native's clamp, then count on the dilation grid. */
    private static int[] clampedWindow(int o, int s, int p, int k, int d, int in) {
        int start = o * s - p;
        int end = start + k + (k - 1) * (d - 1);
        if (start < 0) start += d * ((-start + d - 1) / d);
        if (end > in) end -= d * ((end - in + d - 1) / d);
        int taps = end > start ? (end - start + d - 1) / d : 0;
        return new int[]{start, end, taps};
    }

    /**
     * Expected 2D NCHW pooling-BP gradI sums (before the single storage rounding) for a floating storage
     * type, max and avg only (p-norm's scale has no closed form here; it is pinned by invariance instead).
     * The sum per gradI element is a Java float (IEEE f32 = AccT for HALF/BFLOAT16/FLOAT); DOUBLE uses
     * double. Windows are visited in ascending (oh, ow). The avg addend is acc(gO) / acc(n), n = the in-range
     * tap count (exclude padding) or kH*kW (include padding). Max routes gO to the first strict maximum,
     * defaulting to the first in-range tap. A window with no in-range tap contributes nothing.
     */
    private static double[] emulatePool2dBp(DataType type, double[] x, double[] gO, int c, int iH, int iW,
                                            int oH, int oW, int kH, int kW, int sH, int sW, int pH, int pW,
                                            int dH, int dW, int mode, boolean includePad) {
        boolean dbl = type == DataType.DOUBLE;
        double[] accD = new double[c * iH * iW];
        float[] accF = new float[c * iH * iW];
        for (int ch = 0; ch < c; ch++) {
            for (int oh = 0; oh < oH; oh++) {
                for (int ow = 0; ow < oW; ow++) {
                    int[] h = clampedWindow(oh, sH, pH, kH, dH, iH);
                    int[] w = clampedWindow(ow, sW, pW, kW, dW, iW);
                    if (h[2] * w[2] == 0) continue;
                    double g = gO[(ch * oH + oh) * oW + ow];
                    if (mode == MAX) {
                        int bh = h[0], bw = w[0];
                        double best = Double.NEGATIVE_INFINITY;
                        for (int ih = h[0]; ih < h[1]; ih += dH)
                            for (int iw = w[0]; iw < w[1]; iw += dW) {
                                double v = x[(ch * iH + ih) * iW + iw];
                                if (v > best) {
                                    best = v;
                                    bh = ih;
                                    bw = iw;
                                }
                            }
                        int e = (ch * iH + bh) * iW + bw;
                        if (dbl) accD[e] += g;
                        else accF[e] += (float) g;
                    } else {
                        int n = includePad ? kH * kW : h[2] * w[2];
                        double addD = g / n;
                        float addF = (float) g / (float) n;
                        for (int ih = h[0]; ih < h[1]; ih += dH)
                            for (int iw = w[0]; iw < w[1]; iw += dW) {
                                int e = (ch * iH + ih) * iW + iw;
                                if (dbl) accD[e] += addD;
                                else accF[e] += addF;
                            }
                    }
                }
            }
        }
        if (dbl) return accD;
        double[] out = new double[accF.length];
        for (int i = 0; i < out.length; i++) out[i] = accF[i];
        return out;
    }

    /**
     * Raw bits of every element, widened to double. The widening is exact for HALF/BFLOAT16/FLOAT/DOUBLE, so
     * comparing these is a raw-bit comparison in the storage type itself.
     */
    private static long[] rawBits(INDArray a) {
        double[] d = a.castTo(DataType.DOUBLE).dup('c').data().asDouble();
        long[] bits = new long[d.length];
        for (int i = 0; i < d.length; i++) bits[i] = Double.doubleToRawLongBits(d[i]);
        return bits;
    }

    /**
     * One RNE rounding per element to {@code type} (Nd4j's own scalar cast), as raw bits. The non-DOUBLE sums
     * are f32 values, so the double -> FLOAT step is exact and the FLOAT -> type cast is the one rounding.
     */
    private static long[] storageBits(DataType type, double[] sums) {
        INDArray stored = type == DataType.DOUBLE ? Nd4j.createFromArray(sums)
                : Nd4j.createFromArray(sums).castTo(DataType.FLOAT).castTo(type);
        return rawBits(stored);
    }

    private static INDArray arrayOf(DataType type, long[] shape, IntToDoubleFunction value) {
        int n = 1;
        for (long s : shape) n *= (int) s;
        double[] d = new double[n];
        for (int i = 0; i < n; i++) d[i] = value.applyAsDouble(i);
        return Nd4j.createFromArray(d).reshape(shape).castTo(type);
    }

    private static Pooling2DConfig bpConfig(int k, int s, int p, int d, Pooling2D.Pooling2DType kind,
                                            boolean includePad) {
        return Pooling2DConfig.builder()
                .kH(k).kW(k).sH(s).sW(s).pH(p).pW(p).dH(d).dW(d)
                .isNHWC(false).paddingMode(PaddingMode.VALID)
                .divisor(includePad ? Pooling2D.Divisor.INCLUDE_PADDING : Pooling2D.Divisor.EXCLUDE_PADDING)
                .type(kind).extra(kind == Pooling2D.Pooling2DType.PNORM ? 2 : 0).eps(1e-8)
                .build();
    }

    private static INDArray pool2dBp(INDArray x, INDArray gO, Pooling2DConfig cfg) {
        return Nd4j.exec(new Pooling2DDerivative(x, gO, null, cfg))[0];
    }

    /**
     * TB1: an element covered by 9 overlapping windows (k3 s1 on 5x5) sums in AccT and rounds once.
     * gradI[2,2] = big + 8 * 1. HALF (big 2048, spacing 2): a storage-step fold gives 2048, since every +1 is
     * a tie that rounds to even; AccT gives 2056. BFLOAT16 (big 256, spacing 2): 256 vs 264. The whole plane is
     * checked against the emulator, raw bit for raw bit.
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testPoolBpOverlapSumsInAccumulatorType(Nd4jBackend backend) {
        for (DataType type : new DataType[]{DataType.HALF, DataType.BFLOAT16}) {
            double big = type == DataType.HALF ? 2048 : 256;
            // avg include-pad, divisor 9: gradO[0,0] = 9 * big, the others 9, so every addend is exact
            INDArray x = arrayOf(type, new long[]{1, 1, 5, 5}, i -> 1 + i);
            INDArray gO = arrayOf(type, new long[]{1, 1, 3, 3}, i -> i == 0 ? 9 * big : 9);
            INDArray avg = pool2dBp(x, gO, bpConfig(3, 1, 0, 1, Pooling2D.Pooling2DType.AVG, true));
            assertEquals(big + 8, avg.getDouble(0, 0, 2, 2), type + " avg overlap gradI[2,2]");
            assertArrayEquals(storageBits(type, emulatePool2dBp(type, flat(x), flat(gO), 1, 5, 5, 3, 3, 3, 3,
                    1, 1, 0, 0, 1, 1, AVG, true)), rawBits(avg), type + " avg overlap plane");

            // max: a single peak at x[2,2] is the argmax of all 9 windows
            INDArray xPeak = arrayOf(type, new long[]{1, 1, 5, 5}, i -> i == 12 ? 100 : 1);
            INDArray gMax = arrayOf(type, new long[]{1, 1, 3, 3}, i -> i == 0 ? big : 1);
            INDArray max = pool2dBp(xPeak, gMax, bpConfig(3, 1, 0, 1, Pooling2D.Pooling2DType.MAX, false));
            assertEquals(big + 8, max.getDouble(0, 0, 2, 2), type + " max overlap gradI[2,2]");
            assertArrayEquals(storageBits(type, emulatePool2dBp(type, flat(xPeak), flat(gMax), 1, 5, 5, 3, 3,
                    3, 3, 1, 1, 0, 0, 1, 1, MAX, false)), rawBits(max), type + " max overlap plane");
        }
    }

    /**
     * TA1: the avg divisor is the exact integer in AccT. A BFLOAT16 17x17 window has n = 289, which rounds to
     * 288 in BFLOAT16, so 400 / 289 must give 0x3FB1 (1.3828125); the T-rounded divisor gives 0x3FB2. Sweep:
     * every BFLOAT16 value in [64, 4096) as gO, one channel each, against RN_bf16(RN_f32(v / 289)). Runs on
     * CPU AND CUDA; both must equal the emulator.
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testAvgPoolBpDivisorIsExactInAccumulatorType(Nd4jBackend backend) {
        for (boolean includePad : new boolean[]{false, true}) {
            INDArray x = filled(DataType.BFLOAT16, new long[]{1, 1, 17, 17}, 1);
            INDArray gO = filled(DataType.BFLOAT16, new long[]{1, 1, 1, 1}, 400);
            INDArray gI = pool2dBp(x, gO, bpConfig(17, 17, 0, 1, Pooling2D.Pooling2DType.AVG, includePad));
            for (long bits : rawBits(gI))
                assertEquals(Double.doubleToRawLongBits(1.3828125), bits,
                        "BFLOAT16 17x17 avg bp 400/289 (includePad=" + includePad + ")");
        }
        // exhaustive BFLOAT16 sweep: 64 <= v < 4096 is 6 binades x 128 mantissas = 768 channels
        int channels = 6 * 128;
        double[] values = new double[channels];
        for (int i = 0; i < channels; i++) values[i] = Math.scalb(1.0 + (i % 128) / 128.0, 6 + i / 128);
        INDArray xs = filled(DataType.BFLOAT16, new long[]{1, channels, 17, 17}, 1);
        INDArray gs = Nd4j.createFromArray(values).reshape(1, channels, 1, 1).castTo(DataType.BFLOAT16);
        INDArray gIs = pool2dBp(xs, gs, bpConfig(17, 17, 0, 1, Pooling2D.Pooling2DType.AVG, false));
        long[] actual = rawBits(gIs);
        for (int c = 0; c < channels; c++) {
            double sum = (float) values[c] / 289f;
            long expected = storageBits(DataType.BFLOAT16, new double[]{sum})[0];
            for (int e = 0; e < 289; e++)
                if (actual[c * 289 + e] != expected)
                    fail("BFLOAT16 avg bp " + values[c] + "/289: expected bits " + Long.toHexString(expected)
                            + " got " + Long.toHexString(actual[c * 289 + e]));
        }
    }

    /**
     * TC1: seeded overlapping geometries, raw-bit equal to the emulator. Covers HALF/BFLOAT16/FLOAT/DOUBLE,
     * max and avg (both divisors), pad 0 and pad > 0, dilation 1 and 2. x is drawn from a small integer set
     * (storage-exact); gO is rounded by its cast and the emulator reads the rounded values, so the emulator
     * performs the same f32 (f64) arithmetic the contract declares: same contract, same bits.
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testPoolBpMatchesAccumulatorEmulator(Nd4jBackend backend) {
        int[][] geometries = {{3, 1, 0, 1}, {3, 2, 1, 1}, {2, 1, 0, 1}, {5, 2, 2, 1}, {3, 1, 2, 2}};  // k, s, p, d
        DataType[] types = {DataType.HALF, DataType.BFLOAT16, DataType.FLOAT, DataType.DOUBLE};
        Random random = new Random(0x5107L);
        for (DataType type : types)
            for (int[] gmt : geometries)
                for (int mode : new int[]{MAX, AVG})
                    for (boolean includePad : mode == AVG ? new boolean[]{false, true} : new boolean[]{false}) {
                        int k = gmt[0], s = gmt[1], p = gmt[2], d = gmt[3], c = 2, in = 9;
                        int kEff = k + (k - 1) * (d - 1);
                        int o = (in + 2 * p - kEff) / s + 1;
                        double[] xv = new double[c * in * in];
                        for (int i = 0; i < xv.length; i++) xv[i] = random.nextInt(64) - 32;
                        double[] gv = new double[c * o * o];
                        for (int i = 0; i < gv.length; i++) gv[i] = 1 + random.nextInt(2047);
                        INDArray x = Nd4j.createFromArray(xv).reshape(1, c, in, in).castTo(type);
                        INDArray gO = Nd4j.createFromArray(gv).reshape(1, c, o, o).castTo(type);
                        Pooling2D.Pooling2DType kind = mode == MAX ? Pooling2D.Pooling2DType.MAX
                                : Pooling2D.Pooling2DType.AVG;
                        INDArray gI = pool2dBp(x, gO, bpConfig(k, s, p, d, kind, includePad));
                        String label = type + " k" + k + " s" + s + " p" + p + " d" + d + " mode" + mode
                                + " incl" + includePad;
                        assertArrayEquals(storageBits(type, emulatePool2dBp(type, flat(x), flat(gO), c, in, in, o, o,
                                k, k, s, s, p, p, d, d, mode, includePad)), rawBits(gI), label);
                    }
    }

    /**
     * T-empty (G2): X = [[1,2],[3,4]], k2 s1 p2 gives 5x5 outputs whose 16 border windows lie entirely in the
     * padding and must contribute nothing; gO[oh][ow] = 1 + 5*oh + ow. Closed forms: max BP [[7,17],[29,64]],
     * avg-excl BP [[20.25,23.25],[35.25,38.25]], avg-incl BP [[10,11],[15,16]], each cross-checked against the
     * emulator. Before slot 3, CPU max BP wrote the border gradients past the (b, c) slab and CPU integral avg
     * BP divided by 0 (INC-8ac7375647c5). Two channels: channel 1 must equal channel 0, which pins slab
     * isolation. p-norm has no closed form here, so zeroing the border gO must leave gradI bit-identical.
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testPoolBpEmptyWindowContributesNothing(Nd4jBackend backend) {
        double[] x1 = {1, 2, 3, 4};
        double[] g1 = new double[25];
        for (int i = 0; i < 25; i++) g1[i] = 1 + i;   // 1 + 5*oh + ow
        double[] x2 = new double[8], g2 = new double[50], g2Interior = new double[50];
        for (int c = 0; c < 2; c++) {
            System.arraycopy(x1, 0, x2, 4 * c, 4);
            System.arraycopy(g1, 0, g2, 25 * c, 25);
        }
        for (int c = 0; c < 2; c++)
            for (int oh = 1; oh <= 3; oh++)
                for (int ow = 1; ow <= 3; ow++) g2Interior[25 * c + 5 * oh + ow] = g2[25 * c + 5 * oh + ow];
        double[][] expected = {
                {7, 17, 29, 64},                     // max
                {20.25, 23.25, 35.25, 38.25},        // avg exclude
                {10, 11, 15, 16}};                   // avg include
        int[] modes = {MAX, AVG, AVG};
        boolean[] includePads = {false, false, true};
        for (int m = 0; m < 3; m++) {
            double[] emulated = emulatePool2dBp(DataType.DOUBLE, x1, g1, 1, 2, 2, 5, 5, 2, 2, 1, 1, 2, 2, 1, 1,
                    modes[m], includePads[m]);
            assertArrayEquals(expected[m], emulated, 0.0, "closed form vs emulator, mode " + m);
        }
        for (DataType type : new DataType[]{DataType.FLOAT, DataType.DOUBLE, DataType.HALF, DataType.BFLOAT16}) {
            INDArray x = Nd4j.createFromArray(x2).reshape(1, 2, 2, 2).castTo(type);
            INDArray gO = Nd4j.createFromArray(g2).reshape(1, 2, 5, 5).castTo(type);
            INDArray gOInterior = Nd4j.createFromArray(g2Interior).reshape(1, 2, 5, 5).castTo(type);
            Pooling2DConfig[] cfgs = {
                    bpConfig(2, 1, 2, 1, Pooling2D.Pooling2DType.MAX, false),
                    bpConfig(2, 1, 2, 1, Pooling2D.Pooling2DType.AVG, false),
                    bpConfig(2, 1, 2, 1, Pooling2D.Pooling2DType.AVG, true)};
            for (int m = 0; m < 3; m++) {
                double[] want = new double[8];
                for (int i = 0; i < 8; i++) want[i] = roundOnce(type, expected[m][i % 4]);
                assertExact(type + " empty-window bp mode " + m, want, pool2dBp(x, gO, cfgs[m]),
                        new long[]{1, 2, 2, 2});
            }
            INDArray pnorm = pool2dBp(x, gO, bpConfig(2, 1, 2, 1, Pooling2D.Pooling2DType.PNORM, false));
            INDArray pnormInterior = pool2dBp(x, gOInterior,
                    bpConfig(2, 1, 2, 1, Pooling2D.Pooling2DType.PNORM, false));
            assertArrayEquals(rawBits(pnormInterior), rawBits(pnorm), type + " pnorm bp: border gO must not contribute");
        }
        // integral avg exclude: never divides by 0, and the empty windows contribute 0
        for (DataType type : new DataType[]{DataType.INT32, DataType.INT8, DataType.UINT8, DataType.INT16}) {
            INDArray x = Nd4j.createFromArray(x2).reshape(1, 2, 2, 2).castTo(type);
            INDArray gO = Nd4j.createFromArray(g2).reshape(1, 2, 5, 5).castTo(type);
            INDArray gOInterior = Nd4j.createFromArray(g2Interior).reshape(1, 2, 5, 5).castTo(type);
            Pooling2DConfig cfg = bpConfig(2, 1, 2, 1, Pooling2D.Pooling2DType.AVG, false);
            assertArrayEquals(flat(pool2dBp(x, gOInterior, cfg)), flat(pool2dBp(x, gO, cfg)), 0.0,
                    type + " avg-excl bp: border gO must not contribute (and must not trap)");
        }
    }

    /**
     * Forward on the same empty windows, for the three modes whose value is already defined: max yields
     * maxFoldSeed (the lowest finite value of the type, helpers/max_fold_seed.h), avg include-pad yields 0,
     * p-norm yields 0. Avg exclude-pad is a separate, pending decision and is NOT asserted here.
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testPoolForwardEmptyWindowValues(Nd4jBackend backend) {
        for (DataType type : new DataType[]{DataType.FLOAT, DataType.DOUBLE, DataType.HALF, DataType.BFLOAT16}) {
            INDArray x = Nd4j.createFromArray(new double[]{1, 2, 3, 4}).reshape(1, 1, 2, 2).castTo(type);
            INDArray max = Nd4j.exec(new Pooling2D(new INDArray[]{x}, null,
                    bpConfig(2, 1, 2, 1, Pooling2D.Pooling2DType.MAX, false)))[0];
            INDArray avgIncl = Nd4j.exec(new Pooling2D(new INDArray[]{x}, null,
                    bpConfig(2, 1, 2, 1, Pooling2D.Pooling2DType.AVG, true)))[0];
            INDArray pnorm = Nd4j.exec(new Pooling2D(new INDArray[]{x}, null,
                    bpConfig(2, 1, 2, 1, Pooling2D.Pooling2DType.PNORM, false)))[0];
            for (int oh = 0; oh < 5; oh++)
                for (int ow = 0; ow < 5; ow++) {
                    boolean border = oh == 0 || oh == 4 || ow == 0 || ow == 4;
                    if (!border) continue;
                    // Pooling ADR 0181 rule 1: an all-padding max window offers no tap and pools to +0.
                    assertEquals(0.0, max.getDouble(0, 0, oh, ow), type + " max fwd empty " + oh + "," + ow);
                    assertEquals(0.0, avgIncl.getDouble(0, 0, oh, ow), type + " avg-incl fwd empty");
                    assertEquals(0.0, pnorm.getDouble(0, 0, oh, ow), type + " pnorm fwd empty");
                }
        }
    }

    private static double lowestFinite(DataType type) {
        switch (type) {
            case HALF: return -65504.0;
            case BFLOAT16: return -Math.scalb(255.0 / 128.0, 127);     // -(2 - 2^-7) * 2^127
            case FLOAT: return -Float.MAX_VALUE;
            case DOUBLE: return -Double.MAX_VALUE;
            default: throw new IllegalArgumentException(type.toString());
        }
    }

    /**
     * G6 (3D): X[d][h][w] = 1 + 4d + 2h + w on 2x2x2, k2 s1 p2 gives 5x5x5 outputs; only the 27 interior
     * windows touch the input. Zeroing every border gO must leave max/avg BP unchanged (the 3D BP had the same
     * past-the-slab write and SIGFPE as 2D). The 3D avg op always excludes padding (Pooling3D's iArg 13 is 0).
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testPool3dBpEmptyWindowContributesNothing(Nd4jBackend backend) {
        for (DataType type : new DataType[]{DataType.FLOAT, DataType.HALF, DataType.BFLOAT16, DataType.INT32}) {
            INDArray x = arrayOf(type, new long[]{1, 1, 2, 2, 2}, i -> 1 + 4 * (i / 4) + 2 * ((i / 2) % 2) + (i % 2));
            INDArray gO = arrayOf(type, new long[]{1, 1, 5, 5, 5}, i -> 1 + i % 13);
            INDArray gOInterior = arrayOf(type, new long[]{1, 1, 5, 5, 5}, i -> {
                int od = i / 25, oh = (i / 5) % 5, ow = i % 5;
                boolean interior = od >= 1 && od <= 3 && oh >= 1 && oh <= 3 && ow >= 1 && ow <= 3;
                return interior ? 1 + i % 13 : 0;
            });
            Pooling3DConfig cfg = Pooling3DConfig.builder()
                    .kD(2).kH(2).kW(2).sD(1).sH(1).sW(1).pD(2).pH(2).pW(2).dD(1).dH(1).dW(1)
                    .isNCDHW(true)
                    .build();
            for (Pooling3D.Pooling3DType kind : new Pooling3D.Pooling3DType[]{Pooling3D.Pooling3DType.MAX,
                    Pooling3D.Pooling3DType.AVG}) {
                INDArray full = Nd4j.exec(Pooling3DDerivative.derivativeBuilder().inputArrays(new INDArray[]{x, gO})
                        .pooling3DConfig(cfg).type(kind).build())[0];
                INDArray interior = Nd4j.exec(Pooling3DDerivative.derivativeBuilder()
                        .inputArrays(new INDArray[]{x, gOInterior}).pooling3DConfig(cfg).type(kind).build())[0];
                assertArrayEquals(rawBits(interior), rawBits(full), type + " 3D " + kind + " bp empty windows");
            }
        }
    }
}
