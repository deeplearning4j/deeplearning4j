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

import org.eclipse.deeplearning4j.nd4j.autodiff.samediff.KernelCatalogComparison;
import org.eclipse.deeplearning4j.nd4j.autodiff.samediff.MatmulContractionBound;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.parallel.Isolated;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.factory.Environment;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.ops.transforms.Transforms;
import org.nd4j.nativeblas.NativeOps;
import org.nd4j.nativeblas.NativeOpsHolder;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Collections;
import java.util.List;
import java.util.Map;
import java.util.function.Supplier;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assertions.fail;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * ADR-0159 Section 3a: oneDNN's CONVOLUTION/1 family (conv2d/conv2d_bp, conv3dnew/conv3dnew_bp,
 * depthwise_conv2d/depthwise_conv2d_bp, deconv2d/deconv2d_bp, deconv3d/deconv3d_bp). Every case proves the oneDNN
 * helper actually executed (native op timing records a helper run for the op) and that the result agrees with the
 * generic op body with helpers disabled: within the contraction envelope of ADR-0184 decision 5 (the vendor's
 * summation order is not exposed), and bit-exact for the quantized rows, whose s32 accumulation is exact.
 *
 * <p><b>conv2d.cpp, conv3d.cpp, depthwiseConv2d.cpp, deconv2d.cpp and deconv3d.cpp (and
 * deconv2d_tf.cpp) are deleted.</b> Every case below now exercises onednnConvolution.cpp's derived CONVOLUTION/1
 * rows directly: {@code registerDerivedDelegationHelpers} (DerivedDelegationHelper.cpp) no longer finds a
 * hand-written helper occupying the (descriptorHash, engine) slot for any of these ops, so it registers the
 * derived helper and the census records {@code DERIVED} (asserted in
 * {@code DerivedDelegationHelperParityTest#eagerDelegationCensusStatesDerivedAndHandWrittenRows}). This test
 * still pins the same parity bar as before the deletion: the derived primitive was ported from the exact same
 * numerics the hand files used, so no case here changed when the hand files were removed. The primitive computes
 * the convolution alone: a following bias-add, residual add or activation is a separate op, and
 * {@code DspConvolutionEpilogueFusionParityTest} proves such a chain matches the eager reference with no member
 * elided.
 */
@Isolated("Toggles the process-wide helper switch and op timing")
public class OneDnnConvolutionParityTest {

    private static boolean cpuWithOnednn() {
        return Nd4j.getEnvironment().isCPU()
                && Environment.buildInfoDeclares(Nd4j.getBackend().buildInfo(), "HAVE_ONEDNN");
    }

    private static <T> T withHelpers(boolean helpers, Supplier<T> body) {
        Environment env = Nd4j.getEnvironment();
        boolean previous = env.helpersAllowed();
        env.allowHelpers(helpers);
        try {
            return body.get();
        } finally {
            env.allowHelpers(previous);
        }
    }

    /** Runs {@code body} with native op timing and returns whether a oneDNN-engine helper executed for {@code op}. */
    private static boolean helperRan(String op, Runnable body) {
        return HelperEngineTiming.helperRanOn(op, HelperEngineTiming.ONEDNN, body);
    }

    private static INDArray sequence(long... shape) {
        long n = 1;
        for (long d : shape) n *= d;
        float[] values = new float[(int) n];
        for (int i = 0; i < values.length; i++) values[i] = ((i * 37) % 23) / 8.0f - 1.25f;
        return Nd4j.create(values, shape);
    }

    /**
     * Small-magnitude integers (exact in UINT8/INT8 storage; the s32 accumulators of oneDNN's quantized conv
     * and of the generic op's quantized path, and this method's own float[] staging buffer, all agree
     * bit-for-bit): {@code (i % 4) + offset}, cast to {@code dt}.
     */
    private static INDArray smallInts(DataType dt, float offset, long... shape) {
        long n = 1;
        for (long d : shape) n *= d;
        float[] values = new float[(int) n];
        for (int i = 0; i < values.length; i++) values[i] = (i % 4) + offset;
        return Nd4j.create(values, shape).castTo(dt);
    }

    private static INDArray exec(boolean helpers, String op, INDArray[] inputs, long[] iArgs, long[] outShape) {
        return withHelpers(helpers, () -> {
            INDArray out = Nd4j.create(DataType.FLOAT, outShape);
            DynamicCustomOp.DynamicCustomOpsBuilder builder =
                    DynamicCustomOp.builder(op).addInputs(inputs).addOutputs(out).callInplace(false);
            if (iArgs.length > 0) builder.addIntegerArguments(iArgs);
            Nd4j.exec(builder.build());
            return out.dup();
        });
    }

    private static INDArray[] execMulti(boolean helpers, String op, INDArray[] inputs, long[] iArgs,
                                        long[][] outShapes) {
        return withHelpers(helpers, () -> {
            INDArray[] outs = new INDArray[outShapes.length];
            for (int i = 0; i < outShapes.length; i++) outs[i] = Nd4j.create(DataType.FLOAT, outShapes[i]);
            DynamicCustomOp.DynamicCustomOpsBuilder builder =
                    DynamicCustomOp.builder(op).addInputs(inputs).addOutputs(outs).callInplace(false);
            if (iArgs.length > 0) builder.addIntegerArguments(iArgs);
            Nd4j.exec(builder.build());
            INDArray[] copies = new INDArray[outs.length];
            for (int i = 0; i < outs.length; i++) copies[i] = outs[i].dup();
            return copies;
        });
    }

    private static INDArray absoluteDouble(INDArray arr) {
        return Transforms.abs(arr.castTo(DataType.DOUBLE), true);
    }

    /**
     * {@code sum |x||w| (+ |bias|)} for every output of {@code op} per element: the generic op with helpers off over
     * the absolute operands in DOUBLE, the magnitude the contraction envelope scales.
     */
    private static INDArray[] magnitude(String op, INDArray[] inputs, long[] iArgs, long[][] outShapes) {
        INDArray[] absolute = new INDArray[inputs.length];
        for (int i = 0; i < inputs.length; i++) absolute[i] = absoluteDouble(inputs[i]);
        return withHelpers(false, () -> {
            INDArray[] outs = new INDArray[outShapes.length];
            for (int i = 0; i < outShapes.length; i++) outs[i] = Nd4j.create(DataType.DOUBLE, outShapes[i]);
            DynamicCustomOp.DynamicCustomOpsBuilder builder =
                    DynamicCustomOp.builder(op).addInputs(absolute).addOutputs(outs).callInplace(false);
            if (iArgs.length > 0) builder.addIntegerArguments(iArgs);
            Nd4j.exec(builder.build());
            return outs;
        });
    }

    /**
     * A vendor convolution's summation order is not exposed by the API, so it is held to the contraction envelope
     * ({@link MatmulContractionBound}, ADR-0184 decision 5) rather than to the native fold: {@code taps} bounds the
     * products one output element accumulates and {@code magnitude} is that element's {@code sum |x||w|}. Shape and
     * dtype stay exact and NaN and infinity must agree exactly.
     */
    private static void assertWithinContraction(INDArray expected, INDArray actual, INDArray magnitude, long taps,
                                                String what) {
        assertArrayEquals(expected.shape(), actual.shape(), what + ": shape mismatch");
        assertEquals(expected.dataType(), actual.dataType(), what + ": dtype mismatch");
        MatmulContractionBound.assertWithin(what, expected, actual, MatmulContractionBound.boundFromMagnitude(
                magnitude, taps, MatmulContractionBound.unitRoundoff(expected.dataType())));
    }

    /**
     * Forward: helpers-on must run the oneDNN helper and stay inside the contraction envelope of helpers-off.
     * {@code taps} is the number of products one output element accumulates; a bias input is one more term.
     */
    private static void assertForwardParity(String op, INDArray[] inputs, long[] iArgs, long[] outShape, long taps,
                                            String what) {
        INDArray[] helperOut = new INDArray[1];
        boolean ran = helperRan(op, () -> helperOut[0] = exec(true, op, inputs, iArgs, outShape));
        assertTrue(ran, what + ": the oneDNN helper did not execute");
        INDArray nativeOut = exec(false, op, inputs, iArgs, outShape);
        assertWithinContraction(nativeOut, helperOut[0], magnitude(op, inputs, iArgs, new long[][]{outShape})[0],
                taps + (inputs.length == 3 ? 1 : 0), what);
    }

    /**
     * Values at both ends of the stored range ({@code 255, 0, 254, 1, 253} for UINT8, {@code 127, -128, 1, -1,
     * 126} for INT8, repeating): the products where a 16-bit intermediate saturates and where a halved weight
     * rounds to zero, which {@link #smallInts} never reaches.
     */
    private static INDArray rangeEnds(DataType dt, long... shape) {
        float[] cycle = dt == DataType.UINT8 ? new float[]{255, 0, 254, 1, 253} : new float[]{127, -128, 1, -1, 126};
        long n = 1;
        for (long d : shape) n *= d;
        float[] values = new float[(int) n];
        for (int i = 0; i < values.length; i++) values[i] = cycle[i % cycle.length];
        return Nd4j.create(values, shape).castTo(dt);
    }

    /**
     * A quantized forward (UINT8 or INT8 data x INT8 weights into FLOAT32): helpers-on runs the oneDNN helper if
     * and only if oneDNN's byte product is exact on this CPU ({@link OneDnnIsa#int8ProductExact()}); either way it
     * agrees with helpers-off. Without VNNI the quantized rows are not registered and the generic op's int32
     * accumulation is what runs.
     */
    private static void assertQuantizedForwardParity(String op, INDArray[] inputs, long[] iArgs, long[] outShape,
                                                     String what) {
        INDArray[] helperOut = new INDArray[1];
        boolean ran = helperRan(op, () -> helperOut[0] = exec(true, op, inputs, iArgs, outShape));
        assertEquals(OneDnnIsa.int8ProductExact(), ran, what + ": oneDNN helper " + (ran ? "ran" : "did not run"));
        INDArray nativeOut = exec(false, op, inputs, iArgs, outShape);
        // The s32 accumulation is exact in both paths and converts once to FLOAT32 before the FLOAT32 bias, so no
        // summation order is involved and the two results agree to the bit.
        KernelCatalogComparison.assertBitExact(what, nativeOut, helperOut[0]);
    }

    /**
     * Backward: helpers-on must run the oneDNN helper and every gradient output must stay inside the contraction
     * envelope of helpers-off; {@code taps[i]} is the number of products one element of gradient {@code i}
     * accumulates.
     */
    private static void assertBackwardParity(String op, INDArray[] inputs, long[] iArgs, long[][] outShapes,
                                              String[] names, long[] taps, String what) {
        INDArray[][] helperOut = new INDArray[1][];
        boolean ran = helperRan(op, () -> helperOut[0] = execMulti(true, op, inputs, iArgs, outShapes));
        assertTrue(ran, what + ": the oneDNN helper did not execute");
        INDArray[] nativeOut = execMulti(false, op, inputs, iArgs, outShapes);
        INDArray[] magnitude = magnitude(op, inputs, iArgs, outShapes);
        for (int i = 0; i < outShapes.length; i++)
            assertWithinContraction(nativeOut[i], helperOut[0][i], magnitude[i], taps[i], what + " " + names[i]);
    }

    // ── conv2d / conv2d_bp ──────────────────────────────────────────────────

    private static long[] conv2dWeightShape(int wFormat, long kH, long kW, long iC, long oC) {
        switch (wFormat) {
            case 1: return new long[]{oC, iC, kH, kW};
            case 2: return new long[]{oC, kH, kW, iC};
            default: return new long[]{kH, kW, iC, oC};
        }
    }

    private static long[] conv2dOutShape(boolean nchw, long bS, long oC, long oH, long oW) {
        return nchw ? new long[]{bS, oC, oH, oW} : new long[]{bS, oH, oW, oC};
    }

    private static long[] conv2dInShape(boolean nchw, long bS, long iC, long iH, long iW) {
        return nchw ? new long[]{bS, iC, iH, iW} : new long[]{bS, iH, iW, iC};
    }

    @Test
    void conv2dForwardParity() {
        assumeTrue(cpuWithOnednn());
        final long bS = 2, iC = 2, oC = 4, iH = 8, iW = 8, kH = 3, kW = 3;
        // {nchw, wFormat, hasBias, dilation, same}
        int[][] cases = {{1, 0, 1, 1, 0}, {0, 1, 0, 1, 0}, {1, 2, 1, 1, 0}, {1, 0, 1, 2, 0}, {1, 0, 1, 1, 1}};
        for (int[] c : cases) {
            boolean nchw = c[0] == 1;
            int wFormat = c[1];
            boolean bias = c[2] == 1;
            long dilation = c[3];
            boolean same = c[4] == 1;
            long effK = (kH - 1) * dilation + 1;
            long oH = same ? iH : iH - effK + 1;
            long oW = same ? iW : iW - effK + 1;
            INDArray input = sequence(conv2dInShape(nchw, bS, iC, iH, iW));
            INDArray weights = sequence(conv2dWeightShape(wFormat, kH, kW, iC, oC));
            INDArray[] inputs = bias
                    ? new INDArray[]{input, weights, sequence(oC)}
                    : new INDArray[]{input, weights};
            long[] iArgs = {kH, kW, 1, 1, 0, 0, dilation, dilation, same ? 1 : 0, nchw ? 0 : 1, wFormat};
            String what = "conv2d nchw=" + nchw + " wFormat=" + wFormat + " bias=" + bias + " dilation=" + dilation
                    + " same=" + same;
            assertForwardParity("conv2d", inputs, iArgs, conv2dOutShape(nchw, bS, oC, oH, oW), iC * kH * kW, what);
        }
    }

    @Test
    void conv2dBackwardParity() {
        assumeTrue(cpuWithOnednn());
        final long bS = 2, iC = 2, oC = 4, iH = 8, iW = 8, kH = 3, kW = 3, dilation = 1;
        for (boolean bias : new boolean[]{true, false}) {
            long oH = iH - kH + 1, oW = iW - kW + 1;
            INDArray input = sequence(bS, iC, iH, iW);
            INDArray weights = sequence(conv2dWeightShape(0, kH, kW, iC, oC));
            INDArray gradO = sequence(bS, oC, oH, oW);
            INDArray[] inputs = bias
                    ? new INDArray[]{input, weights, sequence(oC), gradO}
                    : new INDArray[]{input, weights, gradO};
            long[] iArgs = {kH, kW, 1, 1, 0, 0, dilation, dilation, 0, 0, 0};
            long[][] outShapes = bias
                    ? new long[][]{{bS, iC, iH, iW}, {kH, kW, iC, oC}, {oC}}
                    : new long[][]{{bS, iC, iH, iW}, {kH, kW, iC, oC}};
            String[] names = bias ? new String[]{"gradI", "gradW", "gradB"} : new String[]{"gradI", "gradW"};
            long[] taps = bias ? new long[]{oC * kH * kW, bS * oH * oW, bS * oH * oW}
                               : new long[]{oC * kH * kW, bS * oH * oW};
            assertBackwardParity("conv2d_bp", inputs, iArgs, outShapes, names, taps, "conv2d_bp bias=" + bias);
        }
    }

    @Test
    void conv2dQuantizedForwardParity() {
        assumeTrue(cpuWithOnednn());
        // The INT8/UINT8 x INT8 -> FLOAT32 quantized row onednnConvolution.cpp registers for CONV_IM2COL_GEMM,
        // compared against the generic op's own quantized path (helpers/convolutions_quantized.h: int32
        // accumulation, one conversion to FLOAT32, then the FLOAT32 bias), run on the very same integer inputs.
        // Three input channels: the helper's values repeat every four elements, so every channel holds the same
        // plane, and with two channels output channel 0's weights (-1 and 1 at every tap) cancel it to the bias.
        // Each cell runs on small values and on the ends of the stored range.
        final long bS = 2, iC = 3, oC = 2, iH = 6, iW = 6, kH = 3, kW = 3;
        for (DataType xType : new DataType[]{DataType.UINT8, DataType.INT8}) {
            for (boolean bias : new boolean[]{true, false}) {
                for (boolean ends : new boolean[]{false, true}) {
                    INDArray input = ends ? rangeEnds(xType, bS, iC, iH, iW)
                            : smallInts(xType, xType == DataType.UINT8 ? 0f : -2f, bS, iC, iH, iW);
                    INDArray weights = ends ? rangeEnds(DataType.INT8, kH, kW, iC, oC)
                            : smallInts(DataType.INT8, -1f, kH, kW, iC, oC);
                    INDArray[] inputs = bias
                            ? new INDArray[]{input, weights, sequence(oC)}
                            : new INDArray[]{input, weights};
                    long[] iArgs = {kH, kW, 1, 1, 0, 0, 1, 1, 0, 0, 0};
                    String what = "conv2d quantized x=" + xType + " bias=" + bias + (ends ? " range ends" : "");
                    assertQuantizedForwardParity("conv2d", inputs, iArgs,
                            conv2dOutShape(true, bS, oC, iH - kH + 1, iW - kW + 1), what);
                }
            }
        }
    }

    // ── conv3dnew / conv3dnew_bp ─────────────────────────────────────────────

    private static long[] conv3dWeightShape(int wFormat, long k, long iC, long oC) {
        switch (wFormat) {
            case 1: return new long[]{oC, iC, k, k, k};
            case 2: return new long[]{oC, k, k, k, iC};
            default: return new long[]{k, k, k, iC, oC};
        }
    }

    private static long[] conv3dShape(boolean ncdhw, long bS, long c, long d, long h, long w) {
        return ncdhw ? new long[]{bS, c, d, h, w} : new long[]{bS, d, h, w, c};
    }

    @Test
    void conv3dNewForwardParity() {
        assumeTrue(cpuWithOnednn());
        final long bS = 2, iC = 2, oC = 4, iD = 6, k = 3;
        int[][] cases = {{1, 0, 1, 1, 0}, {0, 1, 0, 1, 0}, {1, 0, 1, 1, 1}};
        for (int[] c : cases) {
            boolean ncdhw = c[0] == 1;
            int wFormat = c[1];
            boolean bias = c[2] == 1;
            long dilation = c[3];
            boolean same = c[4] == 1;
            long effK = (k - 1) * dilation + 1;
            long oD = same ? iD : iD - effK + 1;
            INDArray input = sequence(conv3dShape(ncdhw, bS, iC, iD, iD, iD));
            INDArray weights = sequence(conv3dWeightShape(wFormat, k, iC, oC));
            INDArray[] inputs = bias ? new INDArray[]{input, weights, sequence(oC)} : new INDArray[]{input, weights};
            long[] iArgs = {k, k, k, 1, 1, 1, 0, 0, 0, dilation, dilation, dilation, same ? 1 : 0, ncdhw ? 0 : 1,
                    wFormat};
            String what = "conv3dnew ncdhw=" + ncdhw + " wFormat=" + wFormat + " bias=" + bias + " dilation="
                    + dilation + " same=" + same;
            assertForwardParity("conv3dnew", inputs, iArgs, conv3dShape(ncdhw, bS, oC, oD, oD, oD),
                    iC * k * k * k, what);
        }
    }

    @Test
    void conv3dNewBackwardParity() {
        assumeTrue(cpuWithOnednn());
        final long bS = 2, iC = 2, oC = 4, iD = 6, k = 3;
        long oD = iD - k + 1;
        INDArray input = sequence(bS, iC, iD, iD, iD);
        INDArray weights = sequence(conv3dWeightShape(0, k, iC, oC));
        INDArray gradO = sequence(bS, oC, oD, oD, oD);
        INDArray[] inputs = new INDArray[]{input, weights, gradO};
        long[] iArgs = {k, k, k, 1, 1, 1, 0, 0, 0, 1, 1, 1, 0, 0, 0};
        long[][] outShapes = {{bS, iC, iD, iD, iD}, {k, k, k, iC, oC}};
        assertBackwardParity("conv3dnew_bp", inputs, iArgs, outShapes, new String[]{"gradI", "gradW"},
                new long[]{oC * k * k * k, bS * oD * oD * oD}, "conv3dnew_bp");
    }

    // ── depthwise_conv2d / depthwise_conv2d_bp ──────────────────────────────

    private static long[] depthwiseWeightShape(int wFormat, long kH, long kW, long iC, long mC) {
        switch (wFormat) {
            case 1: return new long[]{mC, iC, kH, kW};
            case 2: return new long[]{mC, kH, kW, iC};
            default: return new long[]{kH, kW, iC, mC};
        }
    }

    @Test
    void depthwiseConv2dForwardParity() {
        assumeTrue(cpuWithOnednn());
        final long bS = 2, iC = 2, iH = 8, iW = 8, kH = 3, kW = 3;
        // depthwiseConv2d.cpp's own PLATFORM_CHECK used to read weights->sizeAt(3) for the
        // depth-multiplier regardless of wFormat, which only equals mC for wFormat==0 (wFormat
        // 1/2 instead hold iC/kW at axis 3) -- a bug the ORIGINAL mC=1-only fixture here hid,
        // since sizeAt(3)==1 happens to equal mC==1 by coincidence for every wFormat. The CHECK
        // now reads weights->sizeAt(wFormat==0?3:0) (matching the generic op's own indWmC), so
        // this sweeps both the depth-multiplier axis (mC 1 and 2) and every weight layout to
        // keep the depth-multiplier path the bug hid under test.
        for (long mC : new long[]{1, 2}) {
            long oC = iC * mC;
            for (int wFormat = 0; wFormat <= 2; wFormat++) {
                // {nchw, bias, dilation, same}
                int[][] cases = {{1, 1, 1, 0}, {0, 0, 1, 0}, {1, 1, 1, 1}};
                for (int[] c : cases) {
                    boolean nchw = c[0] == 1;
                    boolean bias = c[1] == 1;
                    long dilation = c[2];
                    boolean same = c[3] == 1;
                    long effK = (kH - 1) * dilation + 1;
                    long oH = same ? iH : iH - effK + 1;
                    long oW = same ? iW : iW - effK + 1;
                    INDArray input = sequence(conv2dInShape(nchw, bS, iC, iH, iW));
                    INDArray weights = sequence(depthwiseWeightShape(wFormat, kH, kW, iC, mC));
                    INDArray[] inputs = bias
                            ? new INDArray[]{input, weights, sequence(oC)}
                            : new INDArray[]{input, weights};
                    long[] iArgs = {kH, kW, 1, 1, 0, 0, dilation, dilation, same ? 1 : 0, nchw ? 0 : 1, wFormat};
                    String what = "depthwise_conv2d mC=" + mC + " nchw=" + nchw + " wFormat=" + wFormat + " bias="
                            + bias + " dilation=" + dilation + " same=" + same;
                    assertForwardParity("depthwise_conv2d", inputs, iArgs, conv2dOutShape(nchw, bS, oC, oH, oW),
                            kH * kW, what);
                }
            }
        }
    }

    @Test
    void depthwiseConv2dBackwardParity() {
        assumeTrue(cpuWithOnednn());
        final long bS = 2, iC = 2, iH = 8, iW = 8, kH = 3, kW = 3;
        long oH = iH - kH + 1, oW = iW - kW + 1;
        // Same mC x wFormat sweep as the forward case above, over the bp CHECK's matching
        // sizeAt(wFormat==0?3:0) fix.
        for (long mC : new long[]{1, 2}) {
            long oC = iC * mC;
            for (int wFormat = 0; wFormat <= 2; wFormat++) {
                INDArray input = sequence(bS, iC, iH, iW);
                INDArray weights = sequence(depthwiseWeightShape(wFormat, kH, kW, iC, mC));
                INDArray gradO = sequence(bS, oC, oH, oW);
                INDArray[] inputs = new INDArray[]{input, weights, gradO};
                long[] iArgs = {kH, kW, 1, 1, 0, 0, 1, 1, 0, 0, wFormat};
                long[][] outShapes = {{bS, iC, iH, iW}, depthwiseWeightShape(wFormat, kH, kW, iC, mC)};
                assertBackwardParity("depthwise_conv2d_bp", inputs, iArgs, outShapes,
                        new String[]{"gradI", "gradW"}, new long[]{mC * kH * kW, bS * oH * oW},
                        "depthwise_conv2d_bp mC=" + mC + " wFormat=" + wFormat);
            }
        }
    }

    @Test
    void depthwiseConv2dQuantizedForwardParity() {
        assumeTrue(cpuWithOnednn());
        // The INT8/UINT8 x INT8 -> FLOAT32 quantized row onednnConvolution.cpp registers for
        // DEPTHWISE_IM2COL_GEMM, compared against the generic op's own quantized path
        // (helpers/convolutions_quantized.h: int32 accumulation, one conversion to FLOAT32, then the
        // FLOAT32 bias -- the same s32 -> f32 contract), run on the very same integer inputs: small values and
        // the ends of the stored range.
        final long bS = 2, iC = 2, mC = 1, oC = iC * mC, iH = 6, iW = 6, kH = 3, kW = 3;
        for (DataType xType : new DataType[]{DataType.UINT8, DataType.INT8}) {
            for (boolean ends : new boolean[]{false, true}) {
                INDArray input = ends ? rangeEnds(xType, bS, iC, iH, iW)
                        : smallInts(xType, xType == DataType.UINT8 ? 0f : -2f, bS, iC, iH, iW);
                INDArray weights = ends ? rangeEnds(DataType.INT8, kH, kW, iC, mC)
                        : smallInts(DataType.INT8, -1f, kH, kW, iC, mC);
                INDArray bias = sequence(oC);
                long[] iArgs = {kH, kW, 1, 1, 0, 0, 1, 1, 0, 0, 0};
                String what = "depthwise_conv2d quantized x=" + xType + (ends ? " range ends" : "");
                assertQuantizedForwardParity("depthwise_conv2d", new INDArray[]{input, weights, bias}, iArgs,
                        conv2dOutShape(true, bS, oC, iH - kH + 1, iW - kW + 1), what);
            }
        }
    }

    // ── deconv2d / deconv2d_bp ───────────────────────────────────────────────

    private static long[] deconv2dWeightShape(int wFormat, long kH, long kW, long iC, long oC) {
        switch (wFormat) {
            case 1: return new long[]{iC, oC, kH, kW};
            case 2: return new long[]{iC, kH, kW, oC};
            default: return new long[]{kH, kW, oC, iC};
        }
    }

    @Test
    void deconv2dForwardParity() {
        assumeTrue(cpuWithOnednn());
        final long bS = 2, iC = 2, oC = 4, iH = 6, iW = 6, kH = 3, kW = 3;
        int[][] cases = {{1, 0, 1, 1, 0}, {0, 1, 0, 1, 0}, {1, 0, 1, 1, 1}};
        for (int[] c : cases) {
            boolean nchw = c[0] == 1;
            int wFormat = c[1];
            boolean bias = c[2] == 1;
            long dilation = c[3];
            boolean same = c[4] == 1;
            long effK = (kH - 1) * dilation + 1;
            long oH = same ? iH : iH + effK - 1;
            long oW = same ? iW : iW + effK - 1;
            INDArray input = sequence(conv2dInShape(nchw, bS, iC, iH, iW));
            INDArray weights = sequence(deconv2dWeightShape(wFormat, kH, kW, iC, oC));
            INDArray[] inputs = bias
                    ? new INDArray[]{input, weights, sequence(oC)}
                    : new INDArray[]{input, weights};
            long[] iArgs = {kH, kW, 1, 1, 0, 0, dilation, dilation, same ? 1 : 0, nchw ? 0 : 1, wFormat};
            String what = "deconv2d nchw=" + nchw + " wFormat=" + wFormat + " bias=" + bias + " dilation=" + dilation
                    + " same=" + same;
            assertForwardParity("deconv2d", inputs, iArgs, conv2dOutShape(nchw, bS, oC, oH, oW), iC * kH * kW, what);
        }
    }

    @Test
    void deconv2dBackwardParity() {
        assumeTrue(cpuWithOnednn());
        final long bS = 2, iC = 2, oC = 4, iH = 6, iW = 6, kH = 3, kW = 3;
        long oH = iH + kH - 1, oW = iW + kW - 1;
        INDArray input = sequence(bS, iC, iH, iW);
        INDArray weights = sequence(deconv2dWeightShape(0, kH, kW, iC, oC));
        INDArray gradO = sequence(bS, oC, oH, oW);
        INDArray[] inputs = new INDArray[]{input, weights, gradO};
        long[] iArgs = {kH, kW, 1, 1, 0, 0, 1, 1, 0, 0, 0};
        long[][] outShapes = {{bS, iC, iH, iW}, {kH, kW, oC, iC}};
        assertBackwardParity("deconv2d_bp", inputs, iArgs, outShapes, new String[]{"gradI", "gradW"},
                new long[]{oC * kH * kW, bS * iH * iW}, "deconv2d_bp");
    }

    @Test
    void deconv2dQuantizedForwardParity() {
        assumeTrue(cpuWithOnednn());
        // The INT8/UINT8 x INT8 -> FLOAT32 quantized row onednnConvolution.cpp registers for
        // DECONV_GEMM_COL2IM, compared against the generic op's own quantized path, as in
        // depthwiseConv2dQuantizedForwardParity above.
        final long bS = 2, iC = 2, oC = 2, iH = 6, iW = 6, kH = 3, kW = 3;
        for (DataType xType : new DataType[]{DataType.UINT8, DataType.INT8}) {
            for (boolean ends : new boolean[]{false, true}) {
                INDArray input = ends ? rangeEnds(xType, bS, iC, iH, iW)
                        : smallInts(xType, xType == DataType.UINT8 ? 0f : -2f, bS, iC, iH, iW);
                INDArray weights = ends ? rangeEnds(DataType.INT8, kH, kW, oC, iC)
                        : smallInts(DataType.INT8, -1f, kH, kW, oC, iC);
                INDArray bias = sequence(oC);
                long[] iArgs = {kH, kW, 1, 1, 0, 0, 1, 1, 0, 0, 0};
                String what = "deconv2d quantized x=" + xType + (ends ? " range ends" : "");
                assertQuantizedForwardParity("deconv2d", new INDArray[]{input, weights, bias}, iArgs,
                        conv2dOutShape(true, bS, oC, iH + kH - 1, iW + kW - 1), what);
            }
        }
    }

    // ── deconv3d / deconv3d_bp ───────────────────────────────────────────────

    private static long[] deconv3dWeightShape(int wFormat, long k, long iC, long oC) {
        switch (wFormat) {
            case 1: return new long[]{iC, oC, k, k, k};
            case 2: return new long[]{iC, k, k, k, oC};
            default: return new long[]{k, k, k, oC, iC};
        }
    }

    @Test
    void deconv3dForwardParity() {
        assumeTrue(cpuWithOnednn());
        final long bS = 2, iC = 2, oC = 4, iD = 4, k = 3;
        int[][] cases = {{1, 0, 1, 1, 0}, {0, 1, 0, 1, 0}, {1, 0, 1, 1, 1}};
        for (int[] c : cases) {
            boolean ncdhw = c[0] == 1;
            int wFormat = c[1];
            boolean bias = c[2] == 1;
            long dilation = c[3];
            boolean same = c[4] == 1;
            long effK = (k - 1) * dilation + 1;
            long oD = same ? iD : iD + effK - 1;
            INDArray input = sequence(conv3dShape(ncdhw, bS, iC, iD, iD, iD));
            INDArray weights = sequence(deconv3dWeightShape(wFormat, k, iC, oC));
            INDArray[] inputs = bias ? new INDArray[]{input, weights, sequence(oC)} : new INDArray[]{input, weights};
            long[] iArgs = {k, k, k, 1, 1, 1, 0, 0, 0, dilation, dilation, dilation, same ? 1 : 0, ncdhw ? 0 : 1,
                    wFormat};
            String what = "deconv3d ncdhw=" + ncdhw + " wFormat=" + wFormat + " bias=" + bias + " dilation="
                    + dilation + " same=" + same;
            assertForwardParity("deconv3d", inputs, iArgs, conv3dShape(ncdhw, bS, oC, oD, oD, oD),
                    iC * k * k * k, what);
        }
    }

    @Test
    void deconv3dBackwardParity() {
        assumeTrue(cpuWithOnednn());
        final long bS = 2, iC = 2, oC = 4, iD = 4, k = 3;
        long oD = iD + k - 1;
        INDArray input = sequence(bS, iC, iD, iD, iD);
        INDArray weights = sequence(deconv3dWeightShape(0, k, iC, oC));
        INDArray gradO = sequence(bS, oC, oD, oD, oD);
        INDArray[] inputs = new INDArray[]{input, weights, gradO};
        long[] iArgs = {k, k, k, 1, 1, 1, 0, 0, 0, 1, 1, 1, 0, 0, 0};
        long[][] outShapes = {{bS, iC, iD, iD, iD}, {k, k, k, oC, iC}};
        assertBackwardParity("deconv3d_bp", inputs, iArgs, outShapes, new String[]{"gradI", "gradW"},
                new long[]{oC * k * k * k, bS * iD * iD * iD}, "deconv3d_bp");
    }

    @Test
    void cachedConvDeconvAndMatmulReflectInPlaceWeightMutation() {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        // Verify weight-hash-verified caches (oneDNN packed weights, ACL NEConvolutionLayer/
        // NEGEMM/NEDepthwiseConvolutionLayer/NEDeconvolutionLayer) never serve stale weights
        // when the caller mutates a weight array in place across repeated calls.

        // 1) 1x1 NCHW conv2d (hits ACL 1x1 NEGEMM fast path & oneDNN packed conv weight cache)
        {
            INDArray x = sequence(1, 8, 1, 16);
            INDArray w = sequence(12, 8, 1, 1);
            INDArray b = sequence(12);
            long[] iArgs = {1, 1, 1, 1, 0, 0, 1, 1, 0, 0, 1};
            INDArray out1 = withHelpers(true, () -> Nd4j.exec(DynamicCustomOp.builder("conv2d")
                    .addInputs(x, w, b).addIntegerArguments(iArgs)
                    .addOutputs(Nd4j.createUninitialized(DataType.FLOAT, 1, 12, 1, 16)).build())[0]);
            INDArray ref1 = withHelpers(false, () -> Nd4j.exec(DynamicCustomOp.builder("conv2d")
                    .addInputs(x, w, b).addIntegerArguments(iArgs)
                    .addOutputs(Nd4j.createUninitialized(DataType.FLOAT, 1, 12, 1, 16)).build())[0]);
            assertTrue(Transforms.abs(out1.sub(ref1)).maxNumber().doubleValue() < 1e-4, "conv2d 1x1 call 1");

            // Second call with identical weights (cache hit)
            INDArray outHit = withHelpers(true, () -> Nd4j.exec(DynamicCustomOp.builder("conv2d")
                    .addInputs(x, w, b).addIntegerArguments(iArgs)
                    .addOutputs(Nd4j.createUninitialized(DataType.FLOAT, 1, 12, 1, 16)).build())[0]);
            assertTrue(Transforms.abs(outHit.sub(ref1)).maxNumber().doubleValue() < 1e-4, "conv2d 1x1 cache hit");

            // Mutate weights in place at the exact same native pointer
            w.addi(0.37f);
            INDArray out2 = withHelpers(true, () -> Nd4j.exec(DynamicCustomOp.builder("conv2d")
                    .addInputs(x, w, b).addIntegerArguments(iArgs)
                    .addOutputs(Nd4j.createUninitialized(DataType.FLOAT, 1, 12, 1, 16)).build())[0]);
            INDArray ref2 = withHelpers(false, () -> Nd4j.exec(DynamicCustomOp.builder("conv2d")
                    .addInputs(x, w, b).addIntegerArguments(iArgs)
                    .addOutputs(Nd4j.createUninitialized(DataType.FLOAT, 1, 12, 1, 16)).build())[0]);
            assertTrue(Transforms.abs(out2.sub(ref2)).maxNumber().doubleValue() < 1e-4, "conv2d 1x1 post-mutation");
            assertTrue(Transforms.abs(out2.sub(out1)).maxNumber().doubleValue() > 1e-2, "conv2d 1x1 must change");
        }

        // 2) 3x3 NCHW conv2d + depthwise_conv2d
        {
            INDArray x = sequence(1, 4, 6, 6);
            INDArray w = sequence(8, 4, 3, 3);
            long[] iArgs = {3, 3, 1, 1, 1, 1, 1, 1, 0, 0, 1};
            INDArray out1 = withHelpers(true, () -> Nd4j.exec(DynamicCustomOp.builder("conv2d")
                    .addInputs(x, w).addIntegerArguments(iArgs)
                    .addOutputs(Nd4j.createUninitialized(DataType.FLOAT, 1, 8, 6, 6)).build())[0]);
            w.addi(-0.29f);
            INDArray out2 = withHelpers(true, () -> Nd4j.exec(DynamicCustomOp.builder("conv2d")
                    .addInputs(x, w).addIntegerArguments(iArgs)
                    .addOutputs(Nd4j.createUninitialized(DataType.FLOAT, 1, 8, 6, 6)).build())[0]);
            INDArray ref2 = withHelpers(false, () -> Nd4j.exec(DynamicCustomOp.builder("conv2d")
                    .addInputs(x, w).addIntegerArguments(iArgs)
                    .addOutputs(Nd4j.createUninitialized(DataType.FLOAT, 1, 8, 6, 6)).build())[0]);
            assertTrue(Transforms.abs(out2.sub(ref2)).maxNumber().doubleValue() < 1e-4, "conv2d 3x3 post-mutation");
            assertTrue(Transforms.abs(out2.sub(out1)).maxNumber().doubleValue() > 1e-2, "conv2d 3x3 must change");
        }

        // 3) 1D NCHW HiFi-GAN deconv2d (kH=1, kW=16, sW=8, pW=4, wFormat=1)
        {
            INDArray x = sequence(1, 8, 1, 10);
            INDArray w = sequence(8, 4, 1, 16);
            INDArray b = sequence(4);
            long[] iArgs = {1, 16, 1, 8, 0, 4, 1, 1, 0, 0, 1};
            long oW = (10 - 1) * 8 + 16 - 2 * 4;
            INDArray out1 = withHelpers(true, () -> Nd4j.exec(DynamicCustomOp.builder("deconv2d")
                    .addInputs(x, w, b).addIntegerArguments(iArgs)
                    .addOutputs(Nd4j.createUninitialized(DataType.FLOAT, 1, 4, 1, oW)).build())[0]);
            INDArray ref1 = withHelpers(false, () -> Nd4j.exec(DynamicCustomOp.builder("deconv2d")
                    .addInputs(x, w, b).addIntegerArguments(iArgs)
                    .addOutputs(Nd4j.createUninitialized(DataType.FLOAT, 1, 4, 1, oW)).build())[0]);
            assertTrue(Transforms.abs(out1.sub(ref1)).maxNumber().doubleValue() < 1e-4, "deconv2d 1D call 1");

            w.addi(0.41f);
            INDArray out2 = withHelpers(true, () -> Nd4j.exec(DynamicCustomOp.builder("deconv2d")
                    .addInputs(x, w, b).addIntegerArguments(iArgs)
                    .addOutputs(Nd4j.createUninitialized(DataType.FLOAT, 1, 4, 1, oW)).build())[0]);
            INDArray ref2 = withHelpers(false, () -> Nd4j.exec(DynamicCustomOp.builder("deconv2d")
                    .addInputs(x, w, b).addIntegerArguments(iArgs)
                    .addOutputs(Nd4j.createUninitialized(DataType.FLOAT, 1, 4, 1, oW)).build())[0]);
            assertTrue(Transforms.abs(out2.sub(ref2)).maxNumber().doubleValue() < 1e-4, "deconv2d 1D post-mutation");
            assertTrue(Transforms.abs(out2.sub(out1)).maxNumber().doubleValue() > 1e-2, "deconv2d 1D must change");
        }

        // 4) 2D matmul (hits oneDNN format_tag::any pre-packed B cache)
        {
            INDArray x = sequence(6, 16);
            INDArray w = sequence(16, 12);
            INDArray out1 = withHelpers(true, () -> Nd4j.exec(DynamicCustomOp.builder("matmul")
                    .addInputs(x, w)
                    .addOutputs(Nd4j.createUninitialized(DataType.FLOAT, 6, 12)).build())[0]);
            INDArray ref1 = withHelpers(false, () -> Nd4j.exec(DynamicCustomOp.builder("matmul")
                    .addInputs(x, w)
                    .addOutputs(Nd4j.createUninitialized(DataType.FLOAT, 6, 12)).build())[0]);
            assertTrue(Transforms.abs(out1.sub(ref1)).maxNumber().doubleValue() < 1e-4, "matmul 2D call 1");

            w.addi(0.53f);
            INDArray out2 = withHelpers(true, () -> Nd4j.exec(DynamicCustomOp.builder("matmul")
                    .addInputs(x, w)
                    .addOutputs(Nd4j.createUninitialized(DataType.FLOAT, 6, 12)).build())[0]);
            INDArray ref2 = withHelpers(false, () -> Nd4j.exec(DynamicCustomOp.builder("matmul")
                    .addInputs(x, w)
                    .addOutputs(Nd4j.createUninitialized(DataType.FLOAT, 6, 12)).build())[0]);
            assertTrue(Transforms.abs(out2.sub(ref2)).maxNumber().doubleValue() < 1e-4, "matmul 2D post-mutation");
            assertTrue(Transforms.abs(out2.sub(out1)).maxNumber().doubleValue() > 1e-2, "matmul 2D must change");
        }
    }

    @Test
    void deconv1dWriteOnlyCol2imMultiTileAndLreluFastPathParity() {
        assumeTrue(cpuWithOnednn());
        // Sweep HiFi-GAN R=2 upsamplers ((16,8,4), (8,4,2), (4,2,1)), R=3 ((12,4,3)), and odd pad (16,8,5),
        // with and without bias, including a multi-tile seam case (> 16 MiB col buffer) where tile seams
        // cross between consecutive GEMM tiles. Compare native write-only col2im (helpers=false) against
        // oneDNN deconvolution (helpers=true).
        long[][] specs = {
                // {bS, iC, oC, iW, kW, sW, pW}
                {2, 8, 6, 17, 16, 8, 4},
                {1, 8, 4, 21, 8, 4, 2},
                {1, 6, 4, 19, 4, 2, 1},
                {1, 4, 4, 15, 12, 4, 3},
                {1, 4, 4, 13, 16, 8, 5},
                // Multi-tile seam crossing: colBytes = 256 * 16 * 1200 * 4 = 19.66 MiB > 16 MiB tile budget
                {1, 16, 256, 1200, 16, 8, 4},
        };
        for (long[] s : specs) {
            long bS = s[0], iC = s[1], oC = s[2], iW = s[3], kW = s[4], sW = s[5], pW = s[6];
            long oW = (iW - 1) * sW + kW - 2 * pW;
            INDArray x = sequence(bS, iC, 1, iW);
            INDArray w = sequence(iC, oC, 1, kW);
            INDArray b = sequence(oC);
            long[] iArgs = {1, kW, 1, sW, 0, pW, 1, 1, 0, 0, 1};
            for (boolean useBias : new boolean[]{false, true}) {
                INDArray[] inputs = useBias ? new INDArray[]{x, w, b} : new INDArray[]{x, w};
                INDArray nativeOut = withHelpers(false, () -> Nd4j.exec(DynamicCustomOp.builder("deconv2d")
                        .addInputs(inputs).addIntegerArguments(iArgs)
                        .addOutputs(Nd4j.createUninitialized(DataType.FLOAT, bS, oC, 1, oW)).build())[0]);
                INDArray onednnOut = withHelpers(true, () -> Nd4j.exec(DynamicCustomOp.builder("deconv2d")
                        .addInputs(inputs).addIntegerArguments(iArgs)
                        .addOutputs(Nd4j.createUninitialized(DataType.FLOAT, bS, oC, 1, oW)).build())[0]);
                double maxDiff = Transforms.abs(nativeOut.sub(onednnOut)).maxNumber().doubleValue();
                assertTrue(maxDiff < 1e-3,
                        "deconv1d write-only col2im mismatch for kW=" + kW + " sW=" + sW + " pW=" + pW
                                + " iW=" + iW + " bias=" + useBias + ": maxDiff=" + maxDiff);
            }
        }

        // Verify lrelu fast F32 path preserves exact IEEE-754 edge cases (NaN, -0.0f, +0.0f, +-Inf)
        // and matches across >64K multi-threaded buffers both out-of-place and in-place.
        float[] edgeVals = {Float.NaN, -0.0f, +0.0f, Float.NEGATIVE_INFINITY, Float.POSITIVE_INFINITY, -3.5f, 2.25f, -1e-7f};
        float alpha = 0.1f;
        int n = 70_000;
        float[] data = new float[n];
        for (int i = 0; i < n; i++) {
            data[i] = i < edgeVals.length ? edgeVals[i] : ((i % 2 == 0 ? 1f : -1f) * (i % 97) * 0.125f);
        }
        INDArray in = Nd4j.createFromArray(data);
        INDArray out = withHelpers(false, () -> Nd4j.exec(DynamicCustomOp.builder("lrelu")
                .addInputs(in).addFloatingPointArguments((double) alpha)
                .addOutputs(Nd4j.createUninitialized(DataType.FLOAT, n)).build())[0]);
        float[] got = out.toFloatVector();
        assertTrue(Float.isNaN(got[0]), "lrelu must preserve NaN");
        assertEquals(Float.floatToRawIntBits(-0.0f), Float.floatToRawIntBits(got[1]), "lrelu must preserve -0.0f");
        assertEquals(Float.floatToRawIntBits(+0.0f), Float.floatToRawIntBits(got[2]), "lrelu must preserve +0.0f");
        assertEquals(Float.NEGATIVE_INFINITY, got[3], "lrelu must preserve -Inf");
        assertEquals(Float.POSITIVE_INFINITY, got[4], "lrelu must preserve +Inf");
        for (int i = 5; i < n; i++) {
            float expected = data[i] < 0.0f ? (alpha * data[i]) : data[i];
            assertEquals(Float.floatToRawIntBits(expected), Float.floatToRawIntBits(got[i]),
                    "lrelu bit-exact mismatch at index " + i);
        }
        // Also verify in-place execution bit-exactness.
        INDArray inPlace = in.dup();
        withHelpers(false, () -> Nd4j.exec(DynamicCustomOp.builder("lrelu")
                .addInputs(inPlace).addFloatingPointArguments((double) alpha)
                .addOutputs(inPlace).build()));
        float[] gotInPlace = inPlace.toFloatVector();
        assertTrue(Float.isNaN(gotInPlace[0]), "lrelu in-place must preserve NaN");
        for (int i = 1; i < n; i++) {
            assertEquals(Float.floatToRawIntBits(got[i]), Float.floatToRawIntBits(gotInPlace[i]),
                    "lrelu in-place bit-exact mismatch at index " + i);
        }

        // Verify LegacyScalarOp fast CPU F32 path (Piper executes ONNX LeakyRelu via LegacyScalarOp::LeakyRELU)
        // plus scalar Add/Sub/Mul/Div across >64K buffers with bit-exact IEEE-754 edge handling.
        try (SameDiff sd = SameDiff.create()) {
            SDVariable vx = sd.placeHolder("x", DataType.FLOAT, n);
            SDVariable vLrelu = sd.nn().leakyRelu("lr", vx, alpha);
            SDVariable vAdd = vx.add("sadd", 1.5);
            SDVariable vSub = vx.sub("ssub", 0.75);
            SDVariable vMul = vx.mul("smul", -2.5);
            SDVariable vDiv = vx.div("sdiv", 4.0);
            Map<String, INDArray> res = withHelpers(false, () -> sd.output(
                    Collections.singletonMap("x", in), "lr", "sadd", "ssub", "smul", "sdiv"));
            float[] lr = res.get("lr").toFloatVector();
            float[] sa = res.get("sadd").toFloatVector();
            float[] ss = res.get("ssub").toFloatVector();
            float[] sm = res.get("smul").toFloatVector();
            float[] sdOut = res.get("sdiv").toFloatVector();
            assertTrue(Float.isNaN(lr[0]), "LegacyScalarOp LeakyRELU must preserve NaN");
            for (int i = 1; i < n; i++) {
                assertEquals(Float.floatToRawIntBits(got[i]), Float.floatToRawIntBits(lr[i]),
                        "LegacyScalarOp LeakyRELU bit-exact mismatch at index " + i);
                assertEquals(Float.floatToRawIntBits(data[i] + 1.5f), Float.floatToRawIntBits(sa[i]),
                        "LegacyScalarOp Add bit-exact mismatch at index " + i);
                assertEquals(Float.floatToRawIntBits(data[i] - 0.75f), Float.floatToRawIntBits(ss[i]),
                        "LegacyScalarOp Subtract bit-exact mismatch at index " + i);
                assertEquals(Float.floatToRawIntBits(data[i] * -2.5f), Float.floatToRawIntBits(sm[i]),
                        "LegacyScalarOp Multiply bit-exact mismatch at index " + i);
                assertEquals(Float.floatToRawIntBits(data[i] / 4.0f), Float.floatToRawIntBits(sdOut[i]),
                        "LegacyScalarOp Divide bit-exact mismatch at index " + i);
            }
        }
    }
}
