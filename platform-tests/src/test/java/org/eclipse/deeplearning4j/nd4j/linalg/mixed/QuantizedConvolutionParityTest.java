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

import org.eclipse.deeplearning4j.nd4j.autodiff.samediff.DspPlanCompilation;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.parallel.Isolated;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.diagnostics.DspDiagnostics;
import org.nd4j.autodiff.samediff.execution.DspHandle;
import org.nd4j.autodiff.samediff.execution.GraphExecutionMode;
import org.nd4j.enums.WeightsFormat;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.CustomOp;
import org.nd4j.linalg.api.ops.impl.layers.convolution.Conv2D;
import org.nd4j.linalg.api.ops.impl.layers.convolution.DeConv2D;
import org.nd4j.linalg.api.ops.impl.layers.convolution.DepthwiseConv2D;
import org.nd4j.linalg.api.ops.impl.layers.convolution.SConv2D;
import org.nd4j.linalg.api.ops.impl.layers.convolution.config.Conv2DConfig;
import org.nd4j.linalg.api.ops.impl.layers.convolution.config.DeConv2DConfig;
import org.nd4j.linalg.api.ops.executioner.OpExecutioner;
import org.nd4j.linalg.api.ops.impl.layers.convolution.config.PaddingMode;
import org.nd4j.linalg.factory.Environment;
import org.nd4j.linalg.factory.Nd4j;

import java.util.Arrays;
import java.util.HashMap;
import java.util.Map;
import java.util.Random;
import java.util.function.Supplier;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assertions.fail;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * Native quantized conv2d / depthwise_conv2d / deconv2d / sconv2d (helpers/convolutions_quantized.h, validated through
 * the central graph/kernelspec/QuantizedConvolutionContract.h): UINT8 or INT8 data x INT8 weights, int32
 * accumulation, the accumulator converted to FLOAT32 once and the optional FLOAT32 bias added -- the s32 -> f32
 * contract oneDNN's int8 primitives implement, now computed by the generic op on every backend. conv2d and
 * depthwise_conv2d share one grouped routine (groups 1 and iC); sconv2d's depthwise stage is the same computation;
 * with pointwise weights its pointwise stage is a FLOAT32 1x1 convolution over that stage's FLOAT32 output.
 *
 * <p>Every case runs with platform helpers disabled, so the result comes from the native CPU or CUDA kernel
 * (whichever backend this run uses), and is compared BIT-EXACTLY against a reference computed here from the very
 * integer values that were stored: products and sums in {@code long}, converted to {@code float} once, then the
 * bias added in {@code float}. Every accumulator in the parity matrix stays far below 2^24, so the conversion is
 * exact; the boundary cases go up to the int32 bound itself, where both sides round the same exact integer.
 *
 * <p>The reference is written in a canonical layout (data NCHW, depthwise weights [kH, kW, iC, mC], deconv weights
 * [kH, kW, oC, iC]); each case stores the operands in its own layout (NCHW/NHWC, wFormat 0/1/2 through the
 * config's weightsFormat, contiguous or strided views) and reads the output back into canonical order. Depthwise
 * accumulates by gathering over the window; the deconv reference scatters every input tap onto the output, an
 * independent formulation of the kernel's gather.
 */
@Isolated("Toggles the process-wide helper switch")
public class QuantizedConvolutionParityTest {

    private static final DataType[] INPUT_TYPES = {DataType.UINT8, DataType.INT8};

    /** Largest |x * w| for the data dtype: UINT8 data spans [0, 255], INT8 data and weights span [-128, 127]. */
    private static long maxAbsProduct(DataType input) {
        return (input == DataType.UINT8 ? 255L : 128L) * 128L;
    }

    /** Terms per output the native op admits: terms * max|x*w| must not exceed INT32_MAX. */
    private static long termBound(DataType input) {
        return Integer.MAX_VALUE / maxAbsProduct(input);
    }

    // ── geometry ─────────────────────────────────────────────────────────────

    /** One call's resolved geometry (SAME padding resolved the way the native op resolves it). */
    private static final class Geometry {
        final long bS, iC, mC, oC, iH, iW, kH, kW, sH, sW, dH, dW;
        /** Padding passed through the config: explicit for VALID, 0 for SAME (the op derives its own). */
        final long configPH, configPW;
        /** Padding the op actually applies. */
        final long pH, pW;
        final long oH, oW;
        final boolean same;

        private Geometry(long bS, long iC, long mC, long oC, long iH, long iW, long kH, long kW, long sH, long sW,
                         long dH, long dW, long configPH, long configPW, long pH, long pW, long oH, long oW,
                         boolean same) {
            this.bS = bS;
            this.iC = iC;
            this.mC = mC;
            this.oC = oC;
            this.iH = iH;
            this.iW = iW;
            this.kH = kH;
            this.kW = kW;
            this.sH = sH;
            this.sW = sW;
            this.dH = dH;
            this.dW = dW;
            this.configPH = configPH;
            this.configPW = configPW;
            this.pH = pH;
            this.pW = pW;
            this.oH = oH;
            this.oW = oW;
            this.same = same;
        }

        /** depthwise_conv2d: TF SAME (out = ceil(in / s), total padding split low-first) or VALID + explicit pad. */
        static Geometry depthwise(long bS, long iC, long mC, long iH, long iW, long kH, long kW, long sH, long sW,
                                  long dH, long dW, long explicitPH, long explicitPW, boolean same) {
            long eKH = (kH - 1) * dH + 1;
            long eKW = (kW - 1) * dW + 1;
            long oH, oW, pH, pW;
            if (same) {
                oH = (iH + sH - 1) / sH;
                oW = (iW + sW - 1) / sW;
                pH = Math.max(0, (oH - 1) * sH + eKH - iH) / 2;
                pW = Math.max(0, (oW - 1) * sW + eKW - iW) / 2;
            } else {
                pH = explicitPH;
                pW = explicitPW;
                oH = (iH + 2 * pH - eKH + sH) / sH;
                oW = (iW + 2 * pW - eKW + sW) / sW;
            }
            return new Geometry(bS, iC, mC, iC * mC, iH, iW, kH, kW, sH, sW, dH, dW, same ? 0 : explicitPH,
                    same ? 0 : explicitPW, pH, pW, oH, oW, same);
        }

        /** conv2d: the depthwise spatial geometry (same output size and padding rule), oC output channels. */
        static Geometry conv(long bS, long iC, long oC, long iH, long iW, long kH, long kW, long sH, long sW,
                             long dH, long dW, long explicitPH, long explicitPW, boolean same) {
            Geometry d = depthwise(bS, iC, 1, iH, iW, kH, kW, sH, sW, dH, dW, explicitPH, explicitPW, same);
            return new Geometry(bS, iC, 1, oC, iH, iW, kH, kW, sH, sW, dH, dW, d.configPH, d.configPW, d.pH, d.pW,
                    d.oH, d.oW, same);
        }

        /** deconv2d: SAME (out = s * in, ConvolutionUtils::calcPaddingDeconv2D) or VALID + explicit padding. */
        static Geometry deconv(long bS, long iC, long oC, long iH, long iW, long kH, long kW, long sH, long sW,
                               long dH, long dW, long explicitPH, long explicitPW, boolean same) {
            long eKH = (kH - 1) * dH + 1;
            long eKW = (kW - 1) * dW + 1;
            long oH, oW, pH, pW;
            if (same) {
                oH = sH * iH;
                oW = sW * iW;
                pH = ((iH - 1) * sH + eKH - oH) / 2;
                pW = ((iW - 1) * sW + eKW - oW) / 2;
            } else {
                pH = explicitPH;
                pW = explicitPW;
                oH = sH * (iH - 1) + eKH - 2 * pH;
                oW = sW * (iW - 1) + eKW - 2 * pW;
            }
            return new Geometry(bS, iC, 1, oC, iH, iW, kH, kW, sH, sW, dH, dW, same ? 0 : explicitPH,
                    same ? 0 : explicitPW, pH, pW, oH, oW, same);
        }

        long[] outputShape(boolean nchw) {
            return outputShape(nchw, oC);
        }

        long[] outputShape(boolean nchw, long channels) {
            return nchw ? new long[]{bS, channels, oH, oW} : new long[]{bS, oH, oW, channels};
        }

        String describe() {
            return "k=" + kH + "x" + kW + " s=" + sH + "x" + sW + " d=" + dH + "x" + dW + " p=" + pH + "x" + pW
                    + (same ? " SAME" : " VALID") + " in=" + iH + "x" + iW + " out=" + oH + "x" + oW;
        }
    }

    private static Conv2DConfig depthwiseConfig(Geometry g, boolean nchw) {
        return depthwiseConfig(g, nchw, 0);
    }

    /** depthwise_conv2d / sconv2d config; wFormat travels as the config's weightsFormat (iArg 10). */
    private static Conv2DConfig depthwiseConfig(Geometry g, boolean nchw, int wFormat) {
        return Conv2DConfig.builder()
                .kH(g.kH).kW(g.kW).sH(g.sH).sW(g.sW).pH(g.configPH).pW(g.configPW).dH(g.dH).dW(g.dW)
                .paddingMode(g.same ? PaddingMode.SAME : PaddingMode.VALID)
                .dataFormat(nchw ? Conv2DConfig.NCHW : Conv2DConfig.NHWC)
                .weightsFormat(WeightsFormat.values()[wFormat])
                .build();
    }

    private static DeConv2DConfig deconvConfig(Geometry g, boolean nchw) {
        return deconvConfig(g, nchw, 0);
    }

    /** deconv2d config; wFormat travels as the config's weightsFormat (iArg 10). */
    private static DeConv2DConfig deconvConfig(Geometry g, boolean nchw, int wFormat) {
        return DeConv2DConfig.builder()
                .kH(g.kH).kW(g.kW).sH(g.sH).sW(g.sW).pH(g.configPH).pW(g.configPW).dH(g.dH).dW(g.dW)
                .isSameMode(g.same)
                .dataFormat(nchw ? DeConv2DConfig.NCHW : DeConv2DConfig.NHWC)
                .weightsFormat(WeightsFormat.values()[wFormat])
                .build();
    }

    // ── operands ─────────────────────────────────────────────────────────────

    private static int[] randomInts(Random rng, DataType dt, long n) {
        int[] values = new int[(int) n];
        for (int i = 0; i < values.length; i++)
            values[i] = dt == DataType.UINT8 ? rng.nextInt(256) : rng.nextInt(256) - 128;
        return values;
    }

    private static int[] filled(long n, int value) {
        int[] values = new int[(int) n];
        Arrays.fill(values, value);
        return values;
    }

    /** {@code values} stored as {@code dt} in C order with {@code shape}; asserts the storage holds them exactly. */
    private static INDArray integerArray(int[] values, DataType dt, long... shape) {
        float[] staged = new float[values.length];
        for (int i = 0; i < staged.length; i++) staged[i] = values[i];
        INDArray stored = Nd4j.create(staged, shape).castTo(dt);
        assertEquals(dt, stored.dataType(), "operand storage dtype");
        assertArrayEquals(staged, stored.castTo(DataType.FLOAT).dup('c').data().asFloat(), 0f,
                dt + " storage did not hold the operand values exactly");
        return stored;
    }

    /** Canonical NCHW data as NCHW, or as a contiguous NHWC copy. */
    private static INDArray inLayout(INDArray canonicalNchw, boolean nchw) {
        return nchw ? canonicalNchw : canonicalNchw.permute(0, 2, 3, 1).dup('c');
    }

    /**
     * Canonical weights (depthwise [kH, kW, iC, mC] / deconv [kH, kW, oC, iC], i.e. wFormat 0) in {@code wFormat}:
     * 1 is [mC, iC, kH, kW] / [iC, oC, kH, kW], 2 is [mC, kH, kW, iC] / [iC, kH, kW, oC] -- the same axis
     * permutation for both ops.
     */
    private static INDArray weightsView(INDArray canonical, int wFormat) {
        switch (wFormat) {
            case 1: return canonical.permute(3, 2, 0, 1);
            case 2: return canonical.permute(3, 0, 1, 2);
            default: return canonical;
        }
    }

    private static float[] biasValues(long oC) {
        float[] bias = new float[(int) oC];
        for (int i = 0; i < bias.length; i++) bias[i] = ((i % 7) - 3) * 0.25f;
        return bias;
    }

    /** sconv2d pointwise weights in {-1, 0, 1}, canonical [kIn, oC] order (wFormat 0 is [1, 1, kIn, oC]). */
    private static float[] pointwiseValues(Random rng, long kIn, long oC) {
        float[] values = new float[(int) (kIn * oC)];
        for (int i = 0; i < values.length; i++) values[i] = rng.nextInt(3) - 1;
        return values;
    }

    /** The output in canonical NCHW C order. */
    private static float[] canonicalOutput(INDArray out, boolean nchw) {
        INDArray logical = nchw ? out : out.permute(0, 3, 1, 2);
        return logical.dup('c').data().asFloat();
    }

    // ── references ───────────────────────────────────────────────────────────

    private static int index4(long a, long b, long c, long d, long nb, long nc, long nd) {
        return (int) (((a * nb + b) * nc + c) * nd + d);
    }

    /** The native contract's dequantization: the exact int32 accumulator to FLOAT32 once, then the FLOAT32 bias. */
    private static float dequantize(long acc, float[] bias, long oc, String what) {
        assertTrue(acc >= Integer.MIN_VALUE && acc <= Integer.MAX_VALUE,
                what + ": reference accumulator " + acc + " leaves int32 -- the case is outside the contract");
        float value = (float) acc;
        return bias == null ? value : value + bias[(int) oc];
    }

    /** depthwise_conv2d: output channel c * mC + m gathers input channel c's window with filter m. */
    private static float[] depthwiseReference(Geometry g, int[] x, int[] w, float[] bias, String what) {
        float[] out = new float[(int) (g.bS * g.oC * g.oH * g.oW)];
        for (long b = 0; b < g.bS; b++)
            for (long c = 0; c < g.iC; c++)
                for (long m = 0; m < g.mC; m++)
                    for (long oh = 0; oh < g.oH; oh++)
                        for (long ow = 0; ow < g.oW; ow++) {
                            long acc = 0;
                            for (long kh = 0; kh < g.kH; kh++) {
                                long ih = oh * g.sH - g.pH + kh * g.dH;
                                if (ih < 0 || ih >= g.iH) continue;
                                for (long kw = 0; kw < g.kW; kw++) {
                                    long iw = ow * g.sW - g.pW + kw * g.dW;
                                    if (iw < 0 || iw >= g.iW) continue;
                                    acc += (long) x[index4(b, c, ih, iw, g.iC, g.iH, g.iW)]
                                            * w[index4(kh, kw, c, m, g.kW, g.iC, g.mC)];
                                }
                            }
                            long oc = c * g.mC + m;
                            out[index4(b, oc, oh, ow, g.oC, g.oH, g.oW)] = dequantize(acc, bias, oc, what);
                        }
        return out;
    }

    /** conv2d: output channel oc gathers every input channel's window with filter [.., .., ic, oc]. */
    private static float[] convReference(Geometry g, int[] x, int[] w, float[] bias, String what) {
        float[] out = new float[(int) (g.bS * g.oC * g.oH * g.oW)];
        for (long b = 0; b < g.bS; b++)
            for (long oc = 0; oc < g.oC; oc++)
                for (long oh = 0; oh < g.oH; oh++)
                    for (long ow = 0; ow < g.oW; ow++) {
                        long acc = 0;
                        for (long ic = 0; ic < g.iC; ic++)
                            for (long kh = 0; kh < g.kH; kh++) {
                                long ih = oh * g.sH - g.pH + kh * g.dH;
                                if (ih < 0 || ih >= g.iH) continue;
                                for (long kw = 0; kw < g.kW; kw++) {
                                    long iw = ow * g.sW - g.pW + kw * g.dW;
                                    if (iw < 0 || iw >= g.iW) continue;
                                    acc += (long) x[index4(b, ic, ih, iw, g.iC, g.iH, g.iW)]
                                            * w[index4(kh, kw, ic, oc, g.kW, g.iC, g.oC)];
                                }
                            }
                        out[index4(b, oc, oh, ow, g.oC, g.oH, g.oW)] = dequantize(acc, bias, oc, what);
                    }
        return out;
    }

    /** deconv2d: every input tap (ih, iw, kh, kw) scatters onto output (ih*sH - pH + kh*dH, iw*sW - pW + kw*dW). */
    private static float[] deconvReference(Geometry g, int[] x, int[] w, float[] bias, String what) {
        long[] acc = new long[(int) (g.bS * g.oC * g.oH * g.oW)];
        for (long b = 0; b < g.bS; b++)
            for (long ic = 0; ic < g.iC; ic++)
                for (long ih = 0; ih < g.iH; ih++)
                    for (long iw = 0; iw < g.iW; iw++) {
                        long xv = x[index4(b, ic, ih, iw, g.iC, g.iH, g.iW)];
                        for (long kh = 0; kh < g.kH; kh++) {
                            long oh = ih * g.sH - g.pH + kh * g.dH;
                            if (oh < 0 || oh >= g.oH) continue;
                            for (long kw = 0; kw < g.kW; kw++) {
                                long ow = iw * g.sW - g.pW + kw * g.dW;
                                if (ow < 0 || ow >= g.oW) continue;
                                for (long oc = 0; oc < g.oC; oc++)
                                    acc[index4(b, oc, oh, ow, g.oC, g.oH, g.oW)] +=
                                            xv * w[index4(kh, kw, oc, ic, g.kW, g.oC, g.iC)];
                            }
                        }
                    }
        float[] out = new float[acc.length];
        for (int i = 0; i < acc.length; i++) {
            long oc = (i / (g.oH * g.oW)) % g.oC;
            out[i] = dequantize(acc[i], bias, oc, what);
        }
        return out;
    }

    /**
     * sconv2d with pointwise weights: the FLOAT32 depthwise stage (no bias) through a 1x1 FLOAT32 convolution plus
     * bias. The depthwise values are exact integers below 2^18 and the pointwise weights are in {-1, 0, 1}, so every
     * partial sum (plus a quarter-step bias) is exact in float and the GEMM's summation order cannot matter.
     */
    private static float[] separableReference(Geometry g, float[] depthwise, float[] pointwise, long oC, float[] bias) {
        long kIn = g.oC;
        float[] out = new float[(int) (g.bS * oC * g.oH * g.oW)];
        for (long b = 0; b < g.bS; b++)
            for (long oc = 0; oc < oC; oc++)
                for (long oh = 0; oh < g.oH; oh++)
                    for (long ow = 0; ow < g.oW; ow++) {
                        double sum = 0;
                        for (long k = 0; k < kIn; k++)
                            sum += (double) depthwise[index4(b, k, oh, ow, kIn, g.oH, g.oW)]
                                    * pointwise[(int) (k * oC + oc)];
                        if (bias != null) sum += bias[(int) oc];
                        out[index4(b, oc, oh, ow, oC, g.oH, g.oW)] = (float) sum;
                    }
        return out;
    }

    // ── execution + assertions ───────────────────────────────────────────────

    /** Runs {@code body} with platform helpers disabled, so the native kernels produce the result. */
    private static <T> T nativeOnly(Supplier<T> body) {
        Environment env = Nd4j.getEnvironment();
        boolean previous = env.helpersAllowed();
        env.allowHelpers(false);
        try {
            return body.get();
        } finally {
            env.allowHelpers(previous);
        }
    }

    private static INDArray[] execNative(CustomOp op) {
        return nativeOnly(() -> Nd4j.exec(op));
    }

    private static void assertBitExact(float[] expected, float[] actual, String what) {
        assertEquals(expected.length, actual.length, what + ": output length");
        for (int i = 0; i < expected.length; i++) {
            if (Float.floatToIntBits(expected[i]) != Float.floatToIntBits(actual[i]))
                fail(what + ": first mismatch at canonical NCHW index " + i + ": expected " + expected[i] + ", got "
                        + actual[i]);
        }
    }

    /** The op must throw, and the messages along the cause chain must carry every fragment. */
    private static void assertThrowsMentioning(Runnable body, String what, String... fragments) {
        Throwable thrown = assertThrows(Throwable.class, body::run, what + ": expected the op to throw");
        StringBuilder messages = new StringBuilder();
        for (Throwable t = thrown; t != null; t = t.getCause()) messages.append(t.getMessage()).append('\n');
        for (String fragment : fragments)
            assertTrue(messages.toString().contains(fragment),
                    what + ": the failure does not mention '" + fragment + "':\n" + messages);
    }

    private static String label(String op, DataType xType, boolean withBias, Geometry g, boolean nchw, int wFormat) {
        return op + " " + xType + " x INT8" + (withBias ? " +bias" : "") + " " + (nchw ? "NCHW" : "NHWC")
                + " wFormat=" + wFormat + " " + g.describe();
    }

    // depthwise: bS=2, iC=3, mC=2 over a 7x6 image, kernel 3x2, stride 2x1, dilation 1x2; VALID pads 1x0.
    private static Geometry depthwiseGeometry(boolean same) {
        return Geometry.depthwise(2, 3, 2, 7, 6, 3, 2, 2, 1, 1, 2, 1, 0, same);
    }

    // deconv: bS=2, iC=3 -> oC=4 from a 4x3 image, kernel 3x2, stride 2x1, dilation 1x2; VALID pads 1x0.
    private static Geometry deconvGeometry(boolean same) {
        return Geometry.deconv(2, 3, 4, 4, 3, 3, 2, 2, 1, 1, 2, 1, 0, same);
    }

    // conv: bS=2, iC=3 -> oC=4 over a 7x6 image, kernel 3x2, stride 2x1, dilation 1x2; VALID pads 1x0.
    private static Geometry convGeometry(boolean same) {
        return Geometry.conv(2, 3, 4, 7, 6, 3, 2, 2, 1, 1, 2, 1, 0, same);
    }

    /**
     * conv2d (groups=1) gather-addressing stress geometry: non-square kernel, stride > 1 AND dilation > 1 on
     * BOTH axes (convGeometry above leaves sW=1/dW=1 trivial), plus explicit non-zero VALID padding on both
     * axes. Exercises every term of ConvolutionGemmTemplates.h's StreamedLeftTileReader gather
     * (schedule.inputAddress) -- and ConvolutionSchedule.h's identical MAC-loop gather -- in the kH and kW
     * dimensions equally, instead of only kH as convGeometry does.
     */
    private static Geometry convGatherGeometry(boolean same) {
        return Geometry.conv(2, 3, 4, 9, 11, 3, 4, 2, 3, 2, 2, 1, 2, same);
    }

    /** conv2d: the grouped quantized routine at groups == 1 (weights canonical [kH, kW, iC, oC]). */
    private static void assertConv(Random rng, DataType xType, boolean withBias, boolean same, boolean nchw,
                                   int wFormat) {
        Geometry g = convGeometry(same);
        String what = label("conv2d", xType, withBias, g, nchw, wFormat);
        int[] x = randomInts(rng, xType, g.bS * g.iC * g.iH * g.iW);
        int[] w = randomInts(rng, DataType.INT8, g.kH * g.kW * g.iC * g.oC);
        float[] b = withBias ? biasValues(g.oC) : null;

        INDArray input = inLayout(integerArray(x, xType, g.bS, g.iC, g.iH, g.iW), nchw);
        INDArray weights = weightsView(integerArray(w, DataType.INT8, g.kH, g.kW, g.iC, g.oC), wFormat).dup('c');
        INDArray bias = b == null ? null : Nd4j.create(b, new long[]{g.oC});
        INDArray out = Nd4j.create(DataType.FLOAT, g.outputShape(nchw));

        execNative(new Conv2D(input, weights, bias, out, depthwiseConfig(g, nchw, wFormat)));
        assertBitExact(convReference(g, x, w, b, what), canonicalOutput(out, nchw), what);
    }

    private static void assertDepthwise(Random rng, DataType xType, boolean withBias, boolean same, boolean nchw,
                                        int wFormat) {
        Geometry g = depthwiseGeometry(same);
        String what = label("depthwise_conv2d", xType, withBias, g, nchw, wFormat);
        int[] x = randomInts(rng, xType, g.bS * g.iC * g.iH * g.iW);
        int[] w = randomInts(rng, DataType.INT8, g.kH * g.kW * g.iC * g.mC);
        float[] b = withBias ? biasValues(g.oC) : null;

        INDArray input = inLayout(integerArray(x, xType, g.bS, g.iC, g.iH, g.iW), nchw);
        INDArray weights = weightsView(integerArray(w, DataType.INT8, g.kH, g.kW, g.iC, g.mC), wFormat).dup('c');
        INDArray bias = b == null ? null : Nd4j.create(b, new long[]{g.oC});
        INDArray out = Nd4j.create(DataType.FLOAT, g.outputShape(nchw));

        execNative(new DepthwiseConv2D(input, weights, bias, out, depthwiseConfig(g, nchw, wFormat)));
        assertBitExact(depthwiseReference(g, x, w, b, what), canonicalOutput(out, nchw), what);
    }

    private static void assertDeconv(Random rng, DataType xType, boolean withBias, boolean same, boolean nchw,
                                     int wFormat) {
        Geometry g = deconvGeometry(same);
        String what = label("deconv2d", xType, withBias, g, nchw, wFormat);
        int[] x = randomInts(rng, xType, g.bS * g.iC * g.iH * g.iW);
        int[] w = randomInts(rng, DataType.INT8, g.kH * g.kW * g.oC * g.iC);
        float[] b = withBias ? biasValues(g.oC) : null;

        INDArray input = inLayout(integerArray(x, xType, g.bS, g.iC, g.iH, g.iW), nchw);
        INDArray weights = weightsView(integerArray(w, DataType.INT8, g.kH, g.kW, g.oC, g.iC), wFormat).dup('c');
        INDArray bias = b == null ? null : Nd4j.create(b, new long[]{g.oC});
        INDArray out = Nd4j.create(DataType.FLOAT, g.outputShape(nchw));

        execNative(new DeConv2D(input, weights, bias, out, deconvConfig(g, nchw, wFormat)));
        assertBitExact(deconvReference(g, x, w, b, what), canonicalOutput(out, nchw), what);
    }

    /**
     * sconv2d: without pointwise weights it is the quantized depthwise stage itself (bias included); with them, the
     * depthwise stage writes FLOAT32 and a FLOAT32 1x1 convolution (pointwise weights in the same wFormat) adds the
     * bias.
     */
    private static void assertSeparable(Random rng, DataType xType, boolean withPointwise, boolean withBias,
                                        boolean same, boolean nchw, int wFormat) {
        Geometry g = depthwiseGeometry(same);
        long oC = withPointwise ? 5 : g.oC;
        String what = label("sconv2d" + (withPointwise ? " +pointwise" : ""), xType, withBias, g, nchw, wFormat);
        int[] x = randomInts(rng, xType, g.bS * g.iC * g.iH * g.iW);
        int[] w = randomInts(rng, DataType.INT8, g.kH * g.kW * g.iC * g.mC);
        float[] pw = withPointwise ? pointwiseValues(rng, g.oC, oC) : null;
        float[] b = withBias ? biasValues(oC) : null;

        INDArray input = inLayout(integerArray(x, xType, g.bS, g.iC, g.iH, g.iW), nchw);
        INDArray weights = weightsView(integerArray(w, DataType.INT8, g.kH, g.kW, g.iC, g.mC), wFormat).dup('c');
        INDArray out = Nd4j.create(DataType.FLOAT, g.outputShape(nchw, oC));
        INDArray[] inputs;
        if (withPointwise) {
            INDArray pointwise = weightsView(Nd4j.create(pw, new long[]{1, 1, g.oC, oC}), wFormat).dup('c');
            inputs = withBias ? new INDArray[]{input, weights, pointwise, Nd4j.create(b, new long[]{oC})}
                    : new INDArray[]{input, weights, pointwise};
        } else {
            inputs = withBias ? new INDArray[]{input, weights, Nd4j.create(b, new long[]{oC})}
                    : new INDArray[]{input, weights};
        }

        execNative(new SConv2D(inputs, new INDArray[]{out}, depthwiseConfig(g, nchw, wFormat)));
        float[] expected = withPointwise
                ? separableReference(g, depthwiseReference(g, x, w, null, what), pw, oC, b)
                : depthwiseReference(g, x, w, b, what);
        assertBitExact(expected, canonicalOutput(out, nchw), what);
    }

    // ── compiled-lane parity (ConvolutionSchedule's CONV_IM2COL_GEMM / DEPTHWISE_IM2COL_GEMM
    //    admission; the groups==1 and groups==iC rows a lane can schedule) ───────────────────

    private static boolean isVulkanBackend() {
        return Nd4j.getExecutioner().type() == OpExecutioner.ExecutionerType.VULKAN;
    }

    private static boolean tritonAvailable() {
        // Triton is multi-backend (CPU builds run with -Dlibnd4j.triton=ON too); coupling this to
        // Nd4j.backends().isCudaAvailable() wrongly skips every Triton row on CPU-only builds.
        // Vulkan exposes its own MLIR/SPIR-V compiler through isTritonAvailable() (NativeOps_dsp_runtime.cpp)
        // and does not build libtriton, so exclude Vulkan here.
        return !isVulkanBackend() && Nd4j.getNativeOps().isTritonAvailable();
    }

    /**
     * Runs {@code x (xType) x w (INT8) + b -> out} (conv2d or depthwise_conv2d, NCHW, wFormat 0) pinned to
     * {@code mode}, and asserts every DSP segment the plan compiled actually ran on {@code laneName}. The first
     * call only warms the plan (slot-by-slot, then compile). The segment lifecycle runs one more post-freeze
     * warm-up before the lane first executes, so the returned output comes from the first call on which every
     * segment ran on its compiled lane (DspPlanCompilation.executeUntilLaneExecuted), not a fixed second call.
     */
    private static INDArray runLane(GraphExecutionMode mode, String laneName, boolean depthwise, Geometry g,
                                     DataType xType, int[] x, int[] w, float[] b) {
        try (SameDiff sd = SameDiff.create()) {
            SDVariable in = sd.placeHolder("x", xType, g.bS, g.iC, g.iH, g.iW);
            SDVariable weight = depthwise ? sd.placeHolder("w", DataType.INT8, g.kH, g.kW, g.iC, g.mC)
                    : sd.placeHolder("w", DataType.INT8, g.kH, g.kW, g.iC, g.oC);
            SDVariable bias = sd.constant("b", Nd4j.create(b, new long[]{g.oC}));
            SDVariable out = depthwise ? sd.cnn().depthWiseConv2d("out", in, weight, bias, depthwiseConfig(g, true))
                    : sd.cnn().conv2d("out", in, weight, bias, depthwiseConfig(g, true));
            sd.setGraphExecutionMode(mode);
            Map<String, INDArray> placeholders = new HashMap<>();
            placeholders.put("x", integerArray(x, xType, g.bS, g.iC, g.iH, g.iW));
            placeholders.put("w", depthwise ? integerArray(w, DataType.INT8, g.kH, g.kW, g.iC, g.mC)
                    : integerArray(w, DataType.INT8, g.kH, g.kW, g.iC, g.oC));
            sd.outputSingle(placeholders, "out");
            DspHandle handle = sd.dsp();
            String op = depthwise ? "depthwise_conv2d" : "conv2d";
            INDArray result = DspPlanCompilation.executeUntilLaneExecuted(handle,
                    () -> sd.outputSingle(placeholders, "out"), op + " lane=" + laneName);
            for (int s = 0; s < handle.numSegments(); s++) {
                String backend = handle.segmentCompiledBackend(s);
                assertTrue(backend != null && backend.contains(laneName),
                        (depthwise ? "depthwise_conv2d" : "conv2d") + " lane=" + laneName + ": segment " + s
                                + " compiled by " + backend + ", expected " + laneName);
            }
            return result;
        }
    }

    private static void assertConvLane(GraphExecutionMode mode, String laneName, Random rng, DataType xType,
                                       boolean same) {
        assertConvLaneGeometry(mode, laneName, rng, xType, convGeometry(same), "conv2d (" + laneName + ")");
    }

    /**
     * conv2d (groups=1) over an explicit geometry, forced onto {@code laneName}. Besides the native integer
     * reference, asserts -- via DSP COMPILE diagnostics -- that admission actually chose the groups=1 GEMM
     * schedule (ConvolutionGemmTemplates.h's admitConvolutionGemm / emitConvolutionGemmSchedule), not a
     * MAC-loop decline. admitConvolutionGemm(lane, tables, schedule) is a pure function of its three
     * arguments (no hidden state), so admitScheduledConvolution's recorded admission-time choice and
     * emitScheduledConvolution's independently re-evaluated {@code gemm} predicate (RowDispatchTemplates.h)
     * are provably the same choice; this assertion is what makes that provable from the Java side, instead
     * of only trusting the C++ comment.
     */
    private static void assertConvLaneGeometry(GraphExecutionMode mode, String laneName, Random rng,
                                                DataType xType, Geometry g, String opLabel) {
        String what = label(opLabel, xType, true, g, true, 0);
        int[] x = randomInts(rng, xType, g.bS * g.iC * g.iH * g.iW);
        int[] w = randomInts(rng, DataType.INT8, g.kH * g.kW * g.iC * g.oC);
        float[] b = biasValues(g.oC);
        DspDiagnostics.clear();
        DspDiagnostics.setCategories(DspDiagnostics.COMPILE);
        DspDiagnostics.setLevel(DspDiagnostics.LEVEL_FULL);
        INDArray result = runLane(mode, laneName, false, g, xType, x, w, b);
        assertEquals(DataType.FLOAT, result.dataType(), what + ": executed dtype");
        assertBitExact(convReference(g, x, w, b, what), canonicalOutput(result, true), what);
        String report = DspDiagnostics.getJsonReport();
        assertTrue(report.contains("convolution groups=1 GEMM admitted"),
                what + ": admission did not choose the groups=1 GEMM schedule -- " + report);
    }

    /**
     * depthwise_conv2d (groups=iC) forced onto {@code laneName}. Besides the native integer reference,
     * asserts -- via DSP COMPILE diagnostics -- that admission chose the MAC loop (ConvolutionSchedule.h's
     * emitConvolutionSchedule), the only schedule depthwise's groups==iC geometry ever admits: its K_g/N_g
     * never form one (M,K)x(K,N) GEMM tile, so admitConvolutionGemm is never even consulted for it
     * (RowDispatchTemplates.h's admitScheduledConvolution guards the GEMM check with {@code s.groups == 1}).
     */
    private static void assertDepthwiseLane(GraphExecutionMode mode, String laneName, Random rng, DataType xType,
                                             boolean same) {
        Geometry g = depthwiseGeometry(same);
        String what = label("depthwise_conv2d (" + laneName + ")", xType, true, g, true, 0);
        int[] x = randomInts(rng, xType, g.bS * g.iC * g.iH * g.iW);
        int[] w = randomInts(rng, DataType.INT8, g.kH * g.kW * g.iC * g.mC);
        float[] b = biasValues(g.oC);
        DspDiagnostics.clear();
        DspDiagnostics.setCategories(DspDiagnostics.COMPILE);
        DspDiagnostics.setLevel(DspDiagnostics.LEVEL_FULL);
        INDArray result = runLane(mode, laneName, true, g, xType, x, w, b);
        assertEquals(DataType.FLOAT, result.dataType(), what + ": executed dtype");
        assertBitExact(depthwiseReference(g, x, w, b, what), canonicalOutput(result, true), what);
        String report = DspDiagnostics.getJsonReport();
        assertTrue(report.contains("MAC loop admitted (depthwise geometry)"),
                what + ": admission did not choose the MAC-loop schedule for depthwise's groups=" + g.iC
                        + " -- " + report);
    }

    /**
     * conv2d (groups=1): the GEMM-admitting row, forced onto the Vulkan lane. INPUT_TYPES includes UINT8, so
     * every iteration here already is a quantized case with a non-zero zero-point: QuantizedConvolutionContract
     * sets zeroPointShift = kQuantizedU8ZeroPoint (128, non-zero) for UINT8 and 0 for INT8, and the random
     * INT8 weights give a non-trivial weightSum, so the UINT8 iterations exercise
     * ConvolutionSchedule.h's shift/correction graphs (x - 128, acc + 128 * weightSum) for real, not against
     * an all-zero or degenerate correction term. convGatherGeometry adds a second case per (xType, same) with
     * non-square kernel, stride > 1 and dilation > 1 on BOTH spatial axes, and explicit non-zero VALID
     * padding on both axes, so the gather address (schedule.inputAddress) is exercised in kH and kW equally.
     */
    @Test
    void conv2dLaneVulkanMatchesIntegerReference() {
        assumeTrue(isVulkanBackend(), "Vulkan: not the active executioner in this JVM");
        Random rng = new Random(0x51A7_0010L);
        for (DataType xType : INPUT_TYPES)
            for (boolean same : new boolean[]{false, true}) {
                assertConvLane(GraphExecutionMode.VULKAN, "Vulkan", rng, xType, same);
                assertConvLaneGeometry(GraphExecutionMode.VULKAN, "Vulkan", rng, xType, convGatherGeometry(same),
                        "conv2d gather-addressing (Vulkan)");
            }
    }

    /**
     * conv2d (groups=1): the GEMM-admitting row, forced onto the Triton lane. See the Vulkan overload above
     * for why INPUT_TYPES' UINT8 iterations already cover a non-zero zero-point, and why
     * convGatherGeometry is added alongside convGeometry.
     */
    @Test
    void conv2dLaneTritonMatchesIntegerReference() {
        assumeTrue(tritonAvailable(), "Triton: not available in this backend/JVM");
        boolean previousAll = Nd4j.getEnvironment().tritonCompileAll();
        Nd4j.getEnvironment().setTritonCompileAll(true);
        try {
            Random rng = new Random(0x51A7_0011L);
            for (DataType xType : INPUT_TYPES)
                for (boolean same : new boolean[]{false, true}) {
                    assertConvLane(GraphExecutionMode.TRITON, "Triton", rng, xType, same);
                    assertConvLaneGeometry(GraphExecutionMode.TRITON, "Triton", rng, xType,
                            convGatherGeometry(same), "conv2d gather-addressing (Triton)");
                }
        } finally {
            Nd4j.getEnvironment().setTritonCompileAll(previousAll);
        }
    }

    /** depthwise_conv2d (groups=iC): the MAC-loop row, forced onto the Vulkan lane. */
    @Test
    void depthwiseConv2dLaneVulkanMatchesIntegerReference() {
        assumeTrue(isVulkanBackend(), "Vulkan: not the active executioner in this JVM");
        Random rng = new Random(0x51A7_0012L);
        for (DataType xType : INPUT_TYPES)
            for (boolean same : new boolean[]{false, true})
                assertDepthwiseLane(GraphExecutionMode.VULKAN, "Vulkan", rng, xType, same);
    }

    /** depthwise_conv2d (groups=iC): the MAC-loop row, forced onto the Triton lane. */
    @Test
    void depthwiseConv2dLaneTritonMatchesIntegerReference() {
        assumeTrue(tritonAvailable(), "Triton: not available in this backend/JVM");
        boolean previousAll = Nd4j.getEnvironment().tritonCompileAll();
        Nd4j.getEnvironment().setTritonCompileAll(true);
        try {
            Random rng = new Random(0x51A7_0013L);
            for (DataType xType : INPUT_TYPES)
                for (boolean same : new boolean[]{false, true})
                    assertDepthwiseLane(GraphExecutionMode.TRITON, "Triton", rng, xType, same);
        } finally {
            Nd4j.getEnvironment().setTritonCompileAll(previousAll);
        }
    }

    // ── tests ────────────────────────────────────────────────────────────────

    /** UINT8/INT8 x INT8, with and without bias, SAME and VALID, NCHW and NHWC. */
    @Test
    void depthwiseConv2dMatchesIntegerReference() {
        Random rng = new Random(0x51A7_0001L);
        for (DataType xType : INPUT_TYPES)
            for (boolean withBias : new boolean[]{false, true})
                for (boolean same : new boolean[]{false, true})
                    for (boolean nchw : new boolean[]{true, false})
                        assertDepthwise(rng, xType, withBias, same, nchw, 0);
    }

    /** conv2d: UINT8/INT8 x INT8, with and without bias, SAME and VALID, NCHW and NHWC. */
    @Test
    void conv2dMatchesIntegerReference() {
        Random rng = new Random(0x51A7_0008L);
        for (DataType xType : INPUT_TYPES)
            for (boolean withBias : new boolean[]{false, true})
                for (boolean same : new boolean[]{false, true})
                    for (boolean nchw : new boolean[]{true, false})
                        assertConv(rng, xType, withBias, same, nchw, 0);
    }

    /** UINT8/INT8 x INT8, with and without bias, SAME and VALID, NCHW and NHWC. */
    @Test
    void deconv2dMatchesIntegerReference() {
        Random rng = new Random(0x51A7_0002L);
        for (DataType xType : INPUT_TYPES)
            for (boolean withBias : new boolean[]{false, true})
                for (boolean same : new boolean[]{false, true})
                    for (boolean nchw : new boolean[]{true, false})
                        assertDeconv(rng, xType, withBias, same, nchw, 0);
    }

    /** sconv2d: UINT8/INT8 x INT8, without and with pointwise weights, with and without bias, SAME/VALID, NCHW/NHWC. */
    @Test
    void sconv2dMatchesIntegerReference() {
        Random rng = new Random(0x51A7_0006L);
        for (DataType xType : INPUT_TYPES)
            for (boolean withPointwise : new boolean[]{false, true})
                for (boolean withBias : new boolean[]{false, true})
                    for (boolean same : new boolean[]{false, true})
                        for (boolean nchw : new boolean[]{true, false})
                            assertSeparable(rng, xType, withPointwise, withBias, same, nchw, 0);
    }

    /** The weight layouts wFormat 1 and 2 (the configs' weightsFormat) address the same filters as wFormat 0. */
    @Test
    void weightFormatsMatchIntegerReference() {
        Random rng = new Random(0x51A7_0003L);
        for (DataType xType : INPUT_TYPES)
            for (int wFormat : new int[]{1, 2})
                for (boolean nchw : new boolean[]{true, false}) {
                    assertDepthwise(rng, xType, true, true, nchw, wFormat);
                    assertConv(rng, xType, true, true, nchw, wFormat);
                    assertDeconv(rng, xType, true, false, nchw, wFormat);
                    assertSeparable(rng, xType, true, true, false, nchw, wFormat);
                }
    }

    /**
     * Strided views for every operand: NHWC data that is a permuted view of NCHW storage, wFormat-1 weights that are
     * a permuted view of wFormat-0 storage, and an NHWC output that is a permuted view of an NCHW buffer. The kernels
     * address each operand through its own strides.
     */
    @Test
    void stridedOperandsMatchIntegerReference() {
        Random rng = new Random(0x51A7_0004L);
        for (DataType xType : INPUT_TYPES) {
            Geometry dg = depthwiseGeometry(false);
            String dWhat = label("depthwise_conv2d (strided views)", xType, true, dg, false, 1);
            int[] dx = randomInts(rng, xType, dg.bS * dg.iC * dg.iH * dg.iW);
            int[] dw = randomInts(rng, DataType.INT8, dg.kH * dg.kW * dg.iC * dg.mC);
            float[] db = biasValues(dg.oC);
            INDArray dOutNchw = Nd4j.create(DataType.FLOAT, dg.outputShape(true));
            execNative(new DepthwiseConv2D(
                    integerArray(dx, xType, dg.bS, dg.iC, dg.iH, dg.iW).permute(0, 2, 3, 1),
                    weightsView(integerArray(dw, DataType.INT8, dg.kH, dg.kW, dg.iC, dg.mC), 1),
                    Nd4j.create(db, new long[]{dg.oC}), dOutNchw.permute(0, 2, 3, 1), depthwiseConfig(dg, false, 1)));
            assertBitExact(depthwiseReference(dg, dx, dw, db, dWhat), dOutNchw.dup('c').data().asFloat(), dWhat);

            Geometry cg = deconvGeometry(true);
            String cWhat = label("deconv2d (strided views)", xType, true, cg, false, 1);
            int[] cx = randomInts(rng, xType, cg.bS * cg.iC * cg.iH * cg.iW);
            int[] cw = randomInts(rng, DataType.INT8, cg.kH * cg.kW * cg.oC * cg.iC);
            float[] cb = biasValues(cg.oC);
            INDArray cOutNchw = Nd4j.create(DataType.FLOAT, cg.outputShape(true));
            execNative(new DeConv2D(
                    integerArray(cx, xType, cg.bS, cg.iC, cg.iH, cg.iW).permute(0, 2, 3, 1),
                    weightsView(integerArray(cw, DataType.INT8, cg.kH, cg.kW, cg.oC, cg.iC), 1),
                    Nd4j.create(cb, new long[]{cg.oC}), cOutNchw.permute(0, 2, 3, 1), deconvConfig(cg, false, 1)));
            assertBitExact(deconvReference(cg, cx, cw, cb, cWhat), cOutNchw.dup('c').data().asFloat(), cWhat);
        }
    }

    /** With no pre-allocated output, the shape functions declare FLOAT32 for the quantized pair. */
    @Test
    void shapeFunctionsDeclareFloat32Output() {
        Random rng = new Random(0x51A7_0005L);
        for (DataType xType : INPUT_TYPES) {
            Geometry dg = depthwiseGeometry(true);
            String dWhat = label("depthwise_conv2d (op-allocated output)", xType, true, dg, true, 0);
            int[] dx = randomInts(rng, xType, dg.bS * dg.iC * dg.iH * dg.iW);
            int[] dw = randomInts(rng, DataType.INT8, dg.kH * dg.kW * dg.iC * dg.mC);
            float[] db = biasValues(dg.oC);
            INDArray[] dOut = execNative(new DepthwiseConv2D(integerArray(dx, xType, dg.bS, dg.iC, dg.iH, dg.iW),
                    integerArray(dw, DataType.INT8, dg.kH, dg.kW, dg.iC, dg.mC), Nd4j.create(db, new long[]{dg.oC}),
                    depthwiseConfig(dg, true)));
            assertEquals(DataType.FLOAT, dOut[0].dataType(), dWhat + ": output dtype");
            assertArrayEquals(dg.outputShape(true), dOut[0].shape(), dWhat + ": output shape");
            assertBitExact(depthwiseReference(dg, dx, dw, db, dWhat), canonicalOutput(dOut[0], true), dWhat);

            Geometry cg = deconvGeometry(false);
            String cWhat = label("deconv2d (op-allocated output)", xType, true, cg, true, 0);
            int[] cx = randomInts(rng, xType, cg.bS * cg.iC * cg.iH * cg.iW);
            int[] cw = randomInts(rng, DataType.INT8, cg.kH * cg.kW * cg.oC * cg.iC);
            float[] cb = biasValues(cg.oC);
            INDArray[] cOut = execNative(new DeConv2D(integerArray(cx, xType, cg.bS, cg.iC, cg.iH, cg.iW),
                    integerArray(cw, DataType.INT8, cg.kH, cg.kW, cg.oC, cg.iC), Nd4j.create(cb, new long[]{cg.oC}),
                    deconvConfig(cg, true)));
            assertEquals(DataType.FLOAT, cOut[0].dataType(), cWhat + ": output dtype");
            assertArrayEquals(cg.outputShape(true), cOut[0].shape(), cWhat + ": output shape");
            assertBitExact(deconvReference(cg, cx, cw, cb, cWhat), canonicalOutput(cOut[0], true), cWhat);

            String sWhat = label("sconv2d (op-allocated output)", xType, true, dg, true, 0);
            int[] sx = randomInts(rng, xType, dg.bS * dg.iC * dg.iH * dg.iW);
            int[] sw = randomInts(rng, DataType.INT8, dg.kH * dg.kW * dg.iC * dg.mC);
            float[] sb = biasValues(dg.oC);
            INDArray[] sOut = execNative(new SConv2D(new INDArray[]{
                    integerArray(sx, xType, dg.bS, dg.iC, dg.iH, dg.iW),
                    integerArray(sw, DataType.INT8, dg.kH, dg.kW, dg.iC, dg.mC), Nd4j.create(sb, new long[]{dg.oC})},
                    null, depthwiseConfig(dg, true)));
            assertEquals(DataType.FLOAT, sOut[0].dataType(), sWhat + ": output dtype");
            assertBitExact(depthwiseReference(dg, sx, sw, sb, sWhat), canonicalOutput(sOut[0], true), sWhat);

            Geometry vg = convGeometry(true);
            String vWhat = label("conv2d (op-allocated output)", xType, true, vg, true, 0);
            int[] vx = randomInts(rng, xType, vg.bS * vg.iC * vg.iH * vg.iW);
            int[] vw = randomInts(rng, DataType.INT8, vg.kH * vg.kW * vg.iC * vg.oC);
            float[] vb = biasValues(vg.oC);
            INDArray[] vOut = execNative(new Conv2D(integerArray(vx, xType, vg.bS, vg.iC, vg.iH, vg.iW),
                    integerArray(vw, DataType.INT8, vg.kH, vg.kW, vg.iC, vg.oC), Nd4j.create(vb, new long[]{vg.oC}),
                    depthwiseConfig(vg, true)));
            assertEquals(DataType.FLOAT, vOut[0].dataType(), vWhat + ": output dtype");
            assertArrayEquals(vg.outputShape(true), vOut[0].shape(), vWhat + ": output shape");
            assertBitExact(convReference(vg, vx, vw, vb, vWhat), canonicalOutput(vOut[0], true), vWhat);
        }
    }

    /**
     * SameDiff with integer placeholders: the Java ops' calculateOutputDataTypes infers FLOAT for the quantized pair
     * (the variable's declared dtype), and executing the graph matches the integer reference.
     */
    @Test
    void sameDiffGraphsInferFloat32AndMatchIntegerReference() {
        Random rng = new Random(0x51A7_0007L);
        for (DataType xType : INPUT_TYPES) {
            Geometry dg = depthwiseGeometry(true);
            int[] dx = randomInts(rng, xType, dg.bS * dg.iC * dg.iH * dg.iW);
            int[] dw = randomInts(rng, DataType.INT8, dg.kH * dg.kW * dg.iC * dg.mC);
            float[] db = biasValues(dg.oC);
            Map<String, INDArray> placeholders = new HashMap<>();
            placeholders.put("x", integerArray(dx, xType, dg.bS, dg.iC, dg.iH, dg.iW));
            placeholders.put("w", integerArray(dw, DataType.INT8, dg.kH, dg.kW, dg.iC, dg.mC));

            SameDiff depthwise = SameDiff.create();
            SDVariable dIn = depthwise.placeHolder("x", xType, dg.bS, dg.iC, dg.iH, dg.iW);
            SDVariable dW = depthwise.placeHolder("w", DataType.INT8, dg.kH, dg.kW, dg.iC, dg.mC);
            SDVariable dB = depthwise.constant("b", Nd4j.create(db, new long[]{dg.oC}));
            SDVariable dOut = depthwise.cnn().depthWiseConv2d("out", dIn, dW, dB, depthwiseConfig(dg, true));
            String dWhat = label("depthwise_conv2d (SameDiff)", xType, true, dg, true, 0);
            assertEquals(DataType.FLOAT, dOut.dataType(), dWhat + ": inferred dtype");
            INDArray dResult = nativeOnly(() -> depthwise.outputSingle(placeholders, "out"));
            assertEquals(DataType.FLOAT, dResult.dataType(), dWhat + ": executed dtype");
            assertBitExact(depthwiseReference(dg, dx, dw, db, dWhat), canonicalOutput(dResult, true), dWhat);

            Geometry cg = deconvGeometry(false);
            int[] cx = randomInts(rng, xType, cg.bS * cg.iC * cg.iH * cg.iW);
            int[] cw = randomInts(rng, DataType.INT8, cg.kH * cg.kW * cg.oC * cg.iC);
            float[] cb = biasValues(cg.oC);
            Map<String, INDArray> deconvPlaceholders = new HashMap<>();
            deconvPlaceholders.put("x", integerArray(cx, xType, cg.bS, cg.iC, cg.iH, cg.iW));
            deconvPlaceholders.put("w", integerArray(cw, DataType.INT8, cg.kH, cg.kW, cg.oC, cg.iC));

            SameDiff deconv = SameDiff.create();
            SDVariable cIn = deconv.placeHolder("x", xType, cg.bS, cg.iC, cg.iH, cg.iW);
            SDVariable cW = deconv.placeHolder("w", DataType.INT8, cg.kH, cg.kW, cg.oC, cg.iC);
            SDVariable cB = deconv.constant("b", Nd4j.create(cb, new long[]{cg.oC}));
            SDVariable cOut = deconv.cnn().deconv2d("out", cIn, cW, cB, deconvConfig(cg, true));
            String cWhat = label("deconv2d (SameDiff)", xType, true, cg, true, 0);
            assertEquals(DataType.FLOAT, cOut.dataType(), cWhat + ": inferred dtype");
            INDArray cResult = nativeOnly(() -> deconv.outputSingle(deconvPlaceholders, "out"));
            assertEquals(DataType.FLOAT, cResult.dataType(), cWhat + ": executed dtype");
            assertBitExact(deconvReference(cg, cx, cw, cb, cWhat), canonicalOutput(cResult, true), cWhat);

            long sepOC = 5;
            int[] sx = randomInts(rng, xType, dg.bS * dg.iC * dg.iH * dg.iW);
            int[] sw = randomInts(rng, DataType.INT8, dg.kH * dg.kW * dg.iC * dg.mC);
            float[] sp = pointwiseValues(rng, dg.oC, sepOC);
            float[] sb = biasValues(sepOC);
            Map<String, INDArray> separablePlaceholders = new HashMap<>();
            separablePlaceholders.put("x", integerArray(sx, xType, dg.bS, dg.iC, dg.iH, dg.iW));
            separablePlaceholders.put("w", integerArray(sw, DataType.INT8, dg.kH, dg.kW, dg.iC, dg.mC));

            SameDiff separable = SameDiff.create();
            SDVariable sIn = separable.placeHolder("x", xType, dg.bS, dg.iC, dg.iH, dg.iW);
            SDVariable sW = separable.placeHolder("w", DataType.INT8, dg.kH, dg.kW, dg.iC, dg.mC);
            SDVariable sP = separable.constant("p", Nd4j.create(sp, new long[]{1, 1, dg.oC, sepOC}));
            SDVariable sB = separable.constant("b", Nd4j.create(sb, new long[]{sepOC}));
            SDVariable sOut = separable.cnn().separableConv2d("out", sIn, sW, sP, sB, depthwiseConfig(dg, true));
            String sWhat = label("sconv2d +pointwise (SameDiff)", xType, true, dg, true, 0);
            assertEquals(DataType.FLOAT, sOut.dataType(), sWhat + ": inferred dtype");
            INDArray sResult = nativeOnly(() -> separable.outputSingle(separablePlaceholders, "out"));
            assertEquals(DataType.FLOAT, sResult.dataType(), sWhat + ": executed dtype");
            assertBitExact(separableReference(dg, depthwiseReference(dg, sx, sw, null, sWhat), sp, sepOC, sb),
                    canonicalOutput(sResult, true), sWhat);

            Geometry vg = convGeometry(true);
            int[] vx = randomInts(rng, xType, vg.bS * vg.iC * vg.iH * vg.iW);
            int[] vw = randomInts(rng, DataType.INT8, vg.kH * vg.kW * vg.iC * vg.oC);
            float[] vb = biasValues(vg.oC);
            Map<String, INDArray> convPlaceholders = new HashMap<>();
            convPlaceholders.put("x", integerArray(vx, xType, vg.bS, vg.iC, vg.iH, vg.iW));
            convPlaceholders.put("w", integerArray(vw, DataType.INT8, vg.kH, vg.kW, vg.iC, vg.oC));

            SameDiff conv = SameDiff.create();
            SDVariable vIn = conv.placeHolder("x", xType, vg.bS, vg.iC, vg.iH, vg.iW);
            SDVariable vW = conv.placeHolder("w", DataType.INT8, vg.kH, vg.kW, vg.iC, vg.oC);
            SDVariable vB = conv.constant("b", Nd4j.create(vb, new long[]{vg.oC}));
            SDVariable vOut = conv.cnn().conv2d("out", vIn, vW, vB, depthwiseConfig(vg, true));
            String vWhat = label("conv2d (SameDiff)", xType, true, vg, true, 0);
            assertEquals(DataType.FLOAT, vOut.dataType(), vWhat + ": inferred dtype");
            INDArray vResult = nativeOnly(() -> conv.outputSingle(convPlaceholders, "out"));
            assertEquals(DataType.FLOAT, vResult.dataType(), vWhat + ": executed dtype");
            assertBitExact(convReference(vg, vx, vw, vb, vWhat), canonicalOutput(vResult, true), vWhat);
        }
    }

    /**
     * The int32 bound is derived from the operand ranges: terms * max|x*w| <= INT32_MAX, max|x*w| = 255*128 for
     * UINT8 data and 128*128 for INT8 data. One term past the bound throws (naming the op, the term count and the
     * bound); exactly at the bound runs, and with every product at its extreme the result is the exact integer.
     * sconv2d's depthwise stage carries the same bound under its own name.
     */
    @Test
    void accumulationBoundIsDerivedFromOperandRanges() {
        for (DataType xType : INPUT_TYPES) {
            long bound = termBound(xType);
            int extremeX = xType == DataType.UINT8 ? 255 : -128;

            // depthwise_conv2d / sconv2d: kH * kW terms per output. k is the smallest square kernel past the bound.
            long k = (long) Math.floor(Math.sqrt((double) bound)) + 1;
            assertTrue(k * k > bound && (k - 1) * (k - 1) <= bound, "kernel side straddles the bound");
            Geometry over = Geometry.depthwise(1, 1, 1, 1, 1, k, k, 1, 1, 1, 1, 0, 0, true);
            DepthwiseConv2D tooMany = new DepthwiseConv2D(integerArray(new int[]{extremeX}, xType, 1, 1, 1, 1),
                    Nd4j.create(DataType.INT8, k, k, 1, 1), null, Nd4j.create(DataType.FLOAT, 1, 1, 1, 1),
                    depthwiseConfig(over, true));
            assertThrowsMentioning(() -> execNative(tooMany), "depthwise_conv2d " + xType + " " + (k * k) + " terms",
                    "depthwise_conv2d", String.valueOf(k * k), String.valueOf(bound), "INT32_MAX");
            SConv2D tooManySeparable = new SConv2D(new INDArray[]{
                    integerArray(new int[]{extremeX}, xType, 1, 1, 1, 1), Nd4j.create(DataType.INT8, k, k, 1, 1)},
                    new INDArray[]{Nd4j.create(DataType.FLOAT, 1, 1, 1, 1)}, depthwiseConfig(over, true));
            assertThrowsMentioning(() -> execNative(tooManySeparable), "sconv2d " + xType + " " + (k * k) + " terms",
                    "sconv2d", String.valueOf(k * k), String.valueOf(bound), "INT32_MAX");

            Geometry atBound = Geometry.depthwise(1, 1, 1, 1, 1, k - 1, k - 1, 1, 1, 1, 1, 0, 0, true);
            String dWhat = label("depthwise_conv2d (" + ((k - 1) * (k - 1)) + " terms)", xType, false, atBound,
                    true, 0);
            int[] dx = {extremeX};
            int[] dw = filled((k - 1) * (k - 1), -128);
            INDArray dOut = Nd4j.create(DataType.FLOAT, 1, 1, 1, 1);
            execNative(new DepthwiseConv2D(integerArray(dx, xType, 1, 1, 1, 1),
                    integerArray(dw, DataType.INT8, k - 1, k - 1, 1, 1), null, dOut, depthwiseConfig(atBound, true)));
            assertBitExact(depthwiseReference(atBound, dx, dw, null, dWhat), canonicalOutput(dOut, true), dWhat);

            // deconv2d: iC * kH * kW terms per output; a 1x1 kernel makes the term count the input channel count.
            Geometry overDeconv = Geometry.deconv(1, bound + 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, false);
            DeConv2D tooManyDeconv = new DeConv2D(Nd4j.create(xType, 1, bound + 1, 1, 1),
                    Nd4j.create(DataType.INT8, 1, 1, 1, bound + 1), null, Nd4j.create(DataType.FLOAT, 1, 1, 1, 1),
                    deconvConfig(overDeconv, true));
            assertThrowsMentioning(() -> execNative(tooManyDeconv), "deconv2d " + xType + " " + (bound + 1) + " terms",
                    "deconv2d", String.valueOf(bound + 1), String.valueOf(bound), "INT32_MAX");

            // Exactly at the bound, every product at its extreme: |sum| = bound * max|x*w| <= INT32_MAX, no wrap.
            Geometry atBoundDeconv = Geometry.deconv(1, bound, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, false);
            String cWhat = label("deconv2d (" + bound + " terms)", xType, false, atBoundDeconv, true, 0);
            int[] cx = filled(bound, extremeX);
            int[] cw = filled(bound, -128);
            INDArray cOut = Nd4j.create(DataType.FLOAT, 1, 1, 1, 1);
            execNative(new DeConv2D(integerArray(cx, xType, 1, bound, 1, 1),
                    integerArray(cw, DataType.INT8, 1, 1, 1, bound), null, cOut, deconvConfig(atBoundDeconv, true)));
            float[] expected = deconvReference(atBoundDeconv, cx, cw, null, cWhat);
            assertEquals((float) (bound * extremeX * -128L), expected[0], cWhat + ": reference sanity");
            assertBitExact(expected, canonicalOutput(cOut, true), cWhat);

            // conv2d: (iC / groups) * kH * kW terms per output, groups == 1; a 1x1 kernel makes it the channel count.
            Geometry overConv = Geometry.conv(1, bound + 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, false);
            Conv2D tooManyConv = new Conv2D(Nd4j.create(xType, 1, bound + 1, 1, 1),
                    Nd4j.create(DataType.INT8, 1, 1, bound + 1, 1), null, Nd4j.create(DataType.FLOAT, 1, 1, 1, 1),
                    depthwiseConfig(overConv, true));
            assertThrowsMentioning(() -> execNative(tooManyConv), "conv2d " + xType + " " + (bound + 1) + " terms",
                    "conv2d", String.valueOf(bound + 1), String.valueOf(bound), "INT32_MAX");

            Geometry atBoundConv = Geometry.conv(1, bound, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, false);
            String vWhat = label("conv2d (" + bound + " terms)", xType, false, atBoundConv, true, 0);
            int[] vx = filled(bound, extremeX);
            int[] vw = filled(bound, -128);
            INDArray vOut = Nd4j.create(DataType.FLOAT, 1, 1, 1, 1);
            execNative(new Conv2D(integerArray(vx, xType, 1, bound, 1, 1),
                    integerArray(vw, DataType.INT8, 1, 1, bound, 1), null, vOut, depthwiseConfig(atBoundConv, true)));
            float[] convExpected = convReference(atBoundConv, vx, vw, null, vWhat);
            assertEquals((float) (bound * extremeX * -128L), convExpected[0], vWhat + ": reference sanity");
            assertBitExact(convExpected, canonicalOutput(vOut, true), vWhat);
        }
    }

    /**
     * A quantized call writes FLOAT32 and adds a FLOAT32 bias; any other output or bias dtype throws. sconv2d with
     * pointwise weights also needs FLOAT32 pointwise weights (its pointwise stage is a FLOAT32 1x1 convolution).
     */
    @Test
    void nonFloat32OutputOrBiasThrows() {
        for (DataType xType : INPUT_TYPES) {
            Geometry dg = depthwiseGeometry(false);
            INDArray dx = Nd4j.create(xType, dg.bS, dg.iC, dg.iH, dg.iW);
            INDArray dw = Nd4j.create(DataType.INT8, dg.kH, dg.kW, dg.iC, dg.mC);
            Geometry cg = deconvGeometry(false);
            INDArray cx = Nd4j.create(xType, cg.bS, cg.iC, cg.iH, cg.iW);
            INDArray cw = Nd4j.create(DataType.INT8, cg.kH, cg.kW, cg.oC, cg.iC);
            Geometry vg = convGeometry(false);
            INDArray vx = Nd4j.create(xType, vg.bS, vg.iC, vg.iH, vg.iW);
            INDArray vw = Nd4j.create(DataType.INT8, vg.kH, vg.kW, vg.iC, vg.oC);

            for (DataType outType : new DataType[]{DataType.DOUBLE, DataType.HALF}) {
                Conv2D conv = new Conv2D(vx, vw, null, Nd4j.create(outType, vg.outputShape(true)),
                        depthwiseConfig(vg, true));
                assertThrowsMentioning(() -> execNative(conv),
                        "conv2d " + xType + " -> " + outType + " output", "conv2d", "FLOAT32");
                DepthwiseConv2D depthwise = new DepthwiseConv2D(dx, dw, null,
                        Nd4j.create(outType, dg.outputShape(true)), depthwiseConfig(dg, true));
                assertThrowsMentioning(() -> execNative(depthwise),
                        "depthwise_conv2d " + xType + " -> " + outType + " output", "depthwise_conv2d", "FLOAT32");
                DeConv2D deconv = new DeConv2D(cx, cw, null, Nd4j.create(outType, cg.outputShape(true)),
                        deconvConfig(cg, true));
                assertThrowsMentioning(() -> execNative(deconv),
                        "deconv2d " + xType + " -> " + outType + " output", "deconv2d", "FLOAT32");
                SConv2D separable = new SConv2D(new INDArray[]{dx, dw},
                        new INDArray[]{Nd4j.create(outType, dg.outputShape(true))}, depthwiseConfig(dg, true));
                assertThrowsMentioning(() -> execNative(separable),
                        "sconv2d " + xType + " -> " + outType + " output", "sconv2d", "FLOAT32");
            }

            DepthwiseConv2D depthwiseDoubleBias = new DepthwiseConv2D(dx, dw,
                    Nd4j.create(DataType.DOUBLE, dg.oC), Nd4j.create(DataType.FLOAT, dg.outputShape(true)),
                    depthwiseConfig(dg, true));
            assertThrowsMentioning(() -> execNative(depthwiseDoubleBias), "depthwise_conv2d " + xType + " DOUBLE bias",
                    "depthwise_conv2d", "FLOAT32 bias");
            DeConv2D deconvDoubleBias = new DeConv2D(cx, cw, Nd4j.create(DataType.DOUBLE, cg.oC),
                    Nd4j.create(DataType.FLOAT, cg.outputShape(true)), deconvConfig(cg, true));
            assertThrowsMentioning(() -> execNative(deconvDoubleBias), "deconv2d " + xType + " DOUBLE bias",
                    "deconv2d", "FLOAT32 bias");
            Conv2D convDoubleBias = new Conv2D(vx, vw, Nd4j.create(DataType.DOUBLE, vg.oC),
                    Nd4j.create(DataType.FLOAT, vg.outputShape(true)), depthwiseConfig(vg, true));
            assertThrowsMentioning(() -> execNative(convDoubleBias), "conv2d " + xType + " DOUBLE bias",
                    "conv2d", "FLOAT32 bias");

            long sepOC = 5;
            SConv2D int8Pointwise = new SConv2D(new INDArray[]{dx, dw, Nd4j.create(DataType.INT8, 1, 1, dg.oC, sepOC)},
                    new INDArray[]{Nd4j.create(DataType.FLOAT, dg.outputShape(true, sepOC))},
                    depthwiseConfig(dg, true));
            assertThrowsMentioning(() -> execNative(int8Pointwise), "sconv2d " + xType + " INT8 pointwise weights",
                    "sconv2d", "pointwise weights", "FLOAT32");
        }
    }
}
