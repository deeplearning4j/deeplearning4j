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

import org.junit.jupiter.api.parallel.Isolated;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.execution.GraphExecutionMode;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.api.ops.DynamicCustomOp.DynamicCustomOpsBuilder;
import org.nd4j.linalg.factory.Environment;
import org.nd4j.linalg.factory.Nd4j;

import java.util.ArrayList;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.function.Supplier;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Regression tests for four native convolution/pooling contract defects, each checked on the native op (helpers off),
 * with platform helpers allowed, and through an AUTO-mode SameDiff plan executed repeatedly:
 * <ol>
 *   <li>{@code maxpool3dnew}/{@code avgpool3dnew} shape functions passed the raw same-mode iArg (12) to
 *   {@code calcOutSizePool3D}, so a flag of 2 was sized by the CAUSAL formula while the op body pools it as SAME
 *   ({@code if (isSameMode)}). The flag is a bool: 2 must size and pool exactly like 1.</li>
 *   <li>{@code pnormpool2d_bp} never resolved SAME padding, scattering the gradient through the raw explicit padding
 *   while the forward pass pooled over SAME windows. Checked against an independent Java reference that derives the
 *   SAME padding itself.</li>
 *   <li>{@code deconv2d}/{@code deconv2d_tf} read a non-positive kernel iArg from weight axes 0/1 whatever the weight
 *   format. The kernel must come from the format's own kernel axes: an inferred-kernel call equals the
 *   explicit-kernel call, and every weight format equals format 0 on permuted weights.</li>
 *   <li>{@code deconv2d_tf}'s shape function validated the requested input shape by inverting the deconv size formula,
 *   which rejects valid requests (SAME, stride 2: input heights 5 and 6 both give conv output 3). Both heights must be
 *   accepted and match an independent reference and {@code conv2d_bp}'s input gradient.</li>
 * </ol>
 */
@Isolated("Toggles the process-wide helper switch")
public class ConvolutionShapeAndKernelResolutionRegressionTest {

    private static final int EXECUTIONS = 4;

    // ------------------------------------------------------------------------------------------------------------
    // Shared execution helpers
    // ------------------------------------------------------------------------------------------------------------

    /** One op operand: a placeholder fed per execution, or a graph constant (shape-value operands). */
    private static final class Operand {
        final String name;
        final INDArray value;
        final boolean constant;

        Operand(String name, INDArray value, boolean constant) {
            this.name = name;
            this.value = value;
            this.constant = constant;
        }
    }

    private static Operand placeholder(String name, INDArray value) {
        return new Operand(name, value, false);
    }

    private static Operand constant(String name, INDArray value) {
        return new Operand(name, value, true);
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

    /** Executes the native op eagerly and returns its first output. */
    private static INDArray eager(String opName, long[] iArgs, double[] tArgs, Operand... operands) {
        INDArray[] inputs = new INDArray[operands.length];
        for (int i = 0; i < operands.length; i++) {
            inputs[i] = operands[i].value;
        }
        DynamicCustomOpsBuilder builder = DynamicCustomOp.builder(opName).addInputs(inputs).addIntegerArguments(iArgs);
        if (tArgs.length > 0) {
            Double[] boxed = new Double[tArgs.length];
            for (int i = 0; i < tArgs.length; i++) {
                boxed[i] = tArgs[i];
            }
            builder.addFloatingPointArguments(boxed);
        }
        return Nd4j.exec(builder.build())[0];
    }

    /**
     * Executes the same op through an AUTO-mode SameDiff plan {@link #EXECUTIONS} times and returns the last result.
     * The raw op construction is required because the typed Java wrappers cannot express the iArg values these
     * regressions are about (a pooling same-mode flag of 2, a non-positive kernel iArg).
     */
    private static INDArray planned(String opName, DataType outputType, long[] iArgs, double[] tArgs,
                                    Operand... operands) {
        try (SameDiff sd = SameDiff.create()) {
            SDVariable[] args = new SDVariable[operands.length];
            Map<String, INDArray> feed = new LinkedHashMap<>();
            for (int i = 0; i < operands.length; i++) {
                Operand o = operands[i];
                if (o.constant) {
                    // SameDiff.close() force-closes every array it was given as a constant (it must, to
                    // avoid leaking model-weight memory), so handing it the shared operand directly would
                    // poison that same Java object for every later reuse in the caller's loop -- including
                    // plain eager() calls that never touch this SameDiff instance. Give this graph its own
                    // copy, exactly as SameDiff.constant()'s own doc/precondition requires
                    // ("A closed SameDiff closes the arrays it was given, so give each graph its own array").
                    args[i] = sd.constant(o.name, o.value.dup());
                } else {
                    args[i] = sd.placeHolder(o.name, o.value.dataType(), o.value.shape());
                    feed.put(o.name, o.value);
                }
            }
            DynamicCustomOp op = new DynamicCustomOp(opName, sd, args) {
                @Override
                public List<DataType> calculateOutputDataTypes(List<DataType> dataTypes) {
                    // Every op exercised here has one floating output of the stated type (the native shape
                    // functions' own output-dtype rule for these inputs).
                    return Collections.singletonList(outputType);
                }
            };
            op.addIArgument(iArgs);
            if (tArgs.length > 0) {
                op.addTArgument(tArgs);
            }
            SDVariable y = op.outputVariable();
            sd.setOutputs(y.name());
            sd.setGraphExecutionMode(GraphExecutionMode.AUTO);
            INDArray result = null;
            for (int run = 0; run < EXECUTIONS; run++) {
                result = sd.output(feed, y.name()).get(y.name()).dup();
            }
            return result;
        }
    }

    private static void assertClose(INDArray expected, INDArray actual, double tolerance, String what) {
        assertArrayEquals(expected.shape(), actual.shape(), what + ": shape");
        assertArrayEquals(expected.dup('c').data().asDouble(), actual.dup('c').data().asDouble(), tolerance,
                what + ": values");
    }

    private static long ceilDiv(long a, long b) {
        return (a + b - 1) / b;
    }

    // ------------------------------------------------------------------------------------------------------------
    // 1. maxpool3dnew / avgpool3dnew: same-mode flag 2 is SAME
    // ------------------------------------------------------------------------------------------------------------

    static Stream<Arguments> pool3dCases() {
        List<Arguments> cases = new ArrayList<>();
        for (String op : new String[]{"maxpool3dnew", "avgpool3dnew"}) {
            int[] divisors = "maxpool3dnew".equals(op) ? new int[]{0} : new int[]{0, 1};
            for (int divisor : divisors) {
                for (String geometry : new String[]{"k3s1_in5x5x5", "k3s2_in7x6x5"}) {
                    for (String layout : new String[]{"NCDHW", "NDHWC"}) {
                        cases.add(Arguments.of(op, divisor, geometry, layout));
                    }
                }
            }
        }
        return cases.stream();
    }

    @ParameterizedTest(name = "{0}_div{1}_{2}_{3}")
    @MethodSource("pool3dCases")
    void pool3dSameFlagTwoSizesAndPoolsAsSame(String opName, int divisor, String geometry, String layout) {
        final boolean strided = "k3s2_in7x6x5".equals(geometry);
        final boolean ndhwc = "NDHWC".equals(layout);
        final long k = 3, s = strided ? 2 : 1, batch = 2, channels = 3;
        final long[] spatial = strided ? new long[]{7, 6, 5} : new long[]{5, 5, 5};
        long[] inShape = ndhwc ? new long[]{batch, spatial[0], spatial[1], spatial[2], channels}
                : new long[]{batch, channels, spatial[0], spatial[1], spatial[2]};
        INDArray input = Nd4j.rand(DataType.FLOAT, inShape).subi(0.5);

        long[] sameFlag = pool3dArgs(k, s, 1, divisor, ndhwc);
        long[] flagTwo = pool3dArgs(k, s, 2, divisor, ndhwc);
        String ctx = opName + "/div" + divisor + "/" + geometry + "/" + layout;

        INDArray same = withHelpers(false, () -> eager(opName, sameFlag, new double[0], placeholder("x", input)));
        long[] o = {ceilDiv(spatial[0], s), ceilDiv(spatial[1], s), ceilDiv(spatial[2], s)};
        long[] expectedShape = ndhwc ? new long[]{batch, o[0], o[1], o[2], channels}
                : new long[]{batch, channels, o[0], o[1], o[2]};
        assertArrayEquals(expectedShape, same.shape(), ctx + ": SAME output shape is ceil(in / stride)");

        assertClose(same, withHelpers(false, () -> eager(opName, flagTwo, new double[0], placeholder("x", input))),
                1e-6, ctx + ": native op, flag 2");
        assertClose(same, withHelpers(true, () -> eager(opName, flagTwo, new double[0], placeholder("x", input))),
                1e-5, ctx + ": platform helpers allowed, flag 2");
        assertClose(same, withHelpers(true,
                        () -> planned(opName, DataType.FLOAT, flagTwo, new double[0], placeholder("x", input))),
                1e-5, ctx + ": AUTO plan, flag 2");
        assertClose(same, withHelpers(true,
                        () -> planned(opName, DataType.FLOAT, sameFlag, new double[0], placeholder("x", input))),
                1e-5, ctx + ": AUTO plan, flag 1");
    }

    private static long[] pool3dArgs(long k, long s, long sameMode, long divisor, boolean ndhwc) {
        // kD,kH,kW, sD,sH,sW, pD,pH,pW, dD,dH,dW, isSameMode, extraParam0, (1 = NDHWC, 0 = NCDHW)
        return new long[]{k, k, k, s, s, s, 0, 0, 0, 1, 1, 1, sameMode, divisor, ndhwc ? 1 : 0};
    }

    // ------------------------------------------------------------------------------------------------------------
    // 2. pnormpool2d_bp: SAME padding is resolved for the gradient
    // ------------------------------------------------------------------------------------------------------------

    static Stream<Arguments> pnormCases() {
        List<Arguments> cases = new ArrayList<>();
        for (int p : new int[]{2, 3}) {
            for (String layout : new String[]{"NCHW", "NHWC"}) {
                cases.add(Arguments.of(p, layout));
            }
        }
        return cases.stream();
    }

    @ParameterizedTest(name = "p{0}_{1}")
    @MethodSource("pnormCases")
    void pnormPool2dBpSameGradientMatchesReference(int p, String layout) {
        final boolean nhwc = "NHWC".equals(layout);
        final int batch = 2, channels = 3, iH = 7, iW = 5, k = 3, s = 2;
        final int oH = (int) ceilDiv(iH, s), oW = (int) ceilDiv(iW, s);

        INDArray xNchw = deterministic(new long[]{batch, channels, iH, iW}, 0.3, 0.11);
        INDArray gONchw = deterministic(new long[]{batch, channels, oH, oW}, 0.2, 0.07);
        INDArray x = nhwc ? xNchw.permute(0, 2, 3, 1).dup('c') : xNchw;
        INDArray gO = nhwc ? gONchw.permute(0, 2, 3, 1).dup('c') : gONchw;

        // Explicit padding 0 with SAME: the op must derive the SAME padding itself (pH = pW = 1 here).
        long[] iArgs = {k, k, s, s, 0, 0, 1, 1, 1, p, nhwc ? 1 : 0};
        double[] eps = {1e-8};
        String ctx = "pnorm p=" + p + "/" + layout;

        INDArray[] reference = pnormSameReference(xNchw, gONchw, k, s, p);
        INDArray expectedForward = nhwc ? reference[0].permute(0, 2, 3, 1).dup('c') : reference[0];
        INDArray expectedGrad = nhwc ? reference[1].permute(0, 2, 3, 1).dup('c') : reference[1];

        assertClose(expectedForward,
                withHelpers(false, () -> eager("pnormpool2d", iArgs, new double[0], placeholder("x", x))), 1e-9,
                ctx + ": forward reference (validates the reference's own SAME padding)");
        assertClose(expectedGrad, withHelpers(false,
                        () -> eager("pnormpool2d_bp", iArgs, eps, placeholder("x", x), placeholder("gO", gO))),
                1e-9, ctx + ": native op gradient");
        assertClose(expectedGrad, withHelpers(true,
                        () -> eager("pnormpool2d_bp", iArgs, eps, placeholder("x", x), placeholder("gO", gO))),
                1e-9, ctx + ": platform helpers allowed gradient");
        assertClose(expectedGrad, withHelpers(true,
                        () -> planned("pnormpool2d_bp", DataType.DOUBLE, iArgs, eps, placeholder("x", x),
                                placeholder("gO", gO))),
                1e-9, ctx + ": AUTO plan gradient");
    }

    /** Nonzero, mixed-sign, deterministic DOUBLE values (pnorm's |x|^(p-1)*sgn(x) is well defined away from 0). */
    private static INDArray deterministic(long[] shape, double base, double step) {
        int n = 1;
        for (long d : shape) {
            n *= (int) d;
        }
        double[] data = new double[n];
        for (int i = 0; i < n; i++) {
            data[i] = (base + (i % 7) * step) * (i % 3 == 0 ? -1.0 : 1.0);
        }
        return Nd4j.create(data, shape, 'c');
    }

    /**
     * Independent NCHW pnorm pooling reference (dilation 1) that derives SAME padding on its own:
     * oH = ceil(iH / s), pad = ((oH - 1) * s + k - iH) / 2, windows clipped to the input. Returns
     * {forward, gradient of sum(gO * forward) with respect to the input}.
     */
    private static INDArray[] pnormSameReference(INDArray x, INDArray gO, int k, int s, int p) {
        int bS = (int) x.size(0), c = (int) x.size(1), iH = (int) x.size(2), iW = (int) x.size(3);
        int oH = (int) ceilDiv(iH, s), oW = (int) ceilDiv(iW, s);
        int pH = ((oH - 1) * s + k - iH) / 2, pW = ((oW - 1) * s + k - iW) / 2;
        assertTrue(pH > 0 && pW > 0, "reference geometry must exercise nonzero SAME padding");
        double[] in = x.dup('c').data().asDouble();
        double[] g = gO.dup('c').data().asDouble();
        double[] fwd = new double[bS * c * oH * oW];
        double[] grad = new double[in.length];
        for (int b = 0; b < bS; b++) {
            for (int ch = 0; ch < c; ch++) {
                int inBase = (b * c + ch) * iH * iW;
                int outBase = (b * c + ch) * oH * oW;
                for (int oh = 0; oh < oH; oh++) {
                    for (int ow = 0; ow < oW; ow++) {
                        int h0 = Math.max(0, oh * s - pH), h1 = Math.min(iH, oh * s - pH + k);
                        int w0 = Math.max(0, ow * s - pW), w1 = Math.min(iW, ow * s - pW + k);
                        double sum = 0;
                        for (int h = h0; h < h1; h++) {
                            for (int w = w0; w < w1; w++) {
                                sum += Math.pow(Math.abs(in[inBase + h * iW + w]), p);
                            }
                        }
                        fwd[outBase + oh * oW + ow] = Math.pow(sum, 1.0 / p);
                        double scale = g[outBase + oh * oW + ow] * Math.pow(sum, (1.0 - p) / p);
                        for (int h = h0; h < h1; h++) {
                            for (int w = w0; w < w1; w++) {
                                double v = in[inBase + h * iW + w];
                                grad[inBase + h * iW + w] += scale * Math.pow(Math.abs(v), p - 1) * Math.signum(v);
                            }
                        }
                    }
                }
            }
        }
        return new INDArray[]{Nd4j.create(fwd, new long[]{bS, c, oH, oW}, 'c'),
                Nd4j.create(grad, new long[]{bS, c, iH, iW}, 'c')};
    }

    // ------------------------------------------------------------------------------------------------------------
    // 3. deconv2d / deconv2d_tf: a non-positive kernel iArg is read from the weight format's kernel axes
    // ------------------------------------------------------------------------------------------------------------

    static Stream<Arguments> deconvOps() {
        return Stream.of(Arguments.of("deconv2d"), Arguments.of("deconv2d_tf"));
    }

    @ParameterizedTest(name = "{0}")
    @MethodSource("deconvOps")
    void deconvKernelInferredFromWeightsFollowsWeightFormat(String opName) {
        final boolean tf = "deconv2d_tf".equals(opName);
        // Non-square kernel and distinct channel counts, so reading the wrong axes can never coincide with
        // the true kernel: kH = 3, kW = 2, iC = 4, oC = 5.
        final long kH = 3, kW = 2, sH = 2, sW = 1, iC = 4, oC = 5, batch = 2;

        // Format-0 weights. deconv2d: [kH, kW, oC, iC]; deconv2d_tf (conv2d weights): [kH, kW, iC, oC].
        // Formats 1 and 2 are the same permutation for both ops: [c1, c0, kH, kW] and [c1, kH, kW, c0].
        INDArray w0 = Nd4j.rand(DataType.FLOAT, tf ? new long[]{kH, kW, iC, oC} : new long[]{kH, kW, oC, iC})
                .subi(0.5);
        INDArray[] weights = {w0, w0.permute(3, 2, 0, 1).dup('c'), w0.permute(3, 0, 1, 2).dup('c')};

        final Operand[] fixed;
        if (tf) {
            // conv2d input [2, 4, 7, 6] -> VALID conv output [2, 5, 3, 5] with kernel 3x2, stride 2x1.
            INDArray gradIShape = Nd4j.createFromArray(new int[]{(int) batch, (int) iC, 7, 6});
            INDArray gradO = Nd4j.rand(DataType.FLOAT, batch, oC, 3, 5).subi(0.5);
            fixed = new Operand[]{constant("shape", gradIShape), placeholder("gradO", gradO)};
        } else {
            INDArray input = Nd4j.rand(DataType.FLOAT, batch, iC, 5, 4).subi(0.5);
            INDArray bias = Nd4j.rand(DataType.FLOAT, oC).subi(0.5);
            fixed = new Operand[]{placeholder("x", input), placeholder("bias", bias)};
        }

        INDArray reference = withHelpers(false,
                () -> eager(opName, deconvArgs(kH, kW, sH, sW, 0), new double[0], deconvOperands(fixed,w0)));

        for (int wFormat = 0; wFormat < 3; wFormat++) {
            final int wf = wFormat;
            final INDArray w = weights[wFormat];
            for (boolean inferred : new boolean[]{false, true}) {
                final long[] iArgs = inferred ? deconvArgs(0, 0, sH, sW, wf) : deconvArgs(kH, kW, sH, sW, wf);
                String ctx = opName + "/wFormat" + wf + (inferred ? "/kernel inferred" : "/kernel explicit");
                assertClose(reference, withHelpers(false,
                                () -> eager(opName, iArgs, new double[0], deconvOperands(fixed,w))),
                        1e-5, ctx + ": native op");
                assertClose(reference, withHelpers(true,
                                () -> eager(opName, iArgs, new double[0], deconvOperands(fixed,w))),
                        1e-4, ctx + ": platform helpers allowed");
                if (inferred && wf != 0) {
                    assertClose(reference, withHelpers(true,
                                    () -> planned(opName, DataType.FLOAT, iArgs, new double[0],
                                            deconvOperands(fixed,w))),
                            1e-4, ctx + ": AUTO plan");
                }
            }
        }
    }

    private static long[] deconvArgs(long kH, long kW, long sH, long sW, long wFormat) {
        // kH,kW, sH,sW, pH,pW, dH,dW, isSameMode (VALID), (1 = NHWC, 0 = NCHW), wFormat
        return new long[]{kH, kW, sH, sW, 0, 0, 1, 1, 0, 0, wFormat};
    }

    /**
     * Both ops take the weights as input 1: deconv2d is (input, weights, bias) and deconv2d_tf is
     * (gradIShape, weights, gradO), so {@code fixed} holds operands 0 and 2 in that order.
     */
    private static Operand[] deconvOperands(Operand[] fixed, INDArray weights) {
        return new Operand[]{fixed[0], placeholder("w", weights), fixed[1]};
    }

    // ------------------------------------------------------------------------------------------------------------
    // 4. deconv2d_tf: SAME, stride 2, input heights 5 and 6 both map to conv output height 3
    // ------------------------------------------------------------------------------------------------------------

    static Stream<Arguments> sameStrideTwoHeights() {
        return Stream.of(Arguments.of(5), Arguments.of(6));
    }

    @ParameterizedTest(name = "iH{0}")
    @MethodSource("sameStrideTwoHeights")
    void deconv2dTfSameStrideTwoAcceptsEveryInputHeight(int iH) {
        final int batch = 1, iC = 2, oC = 3, iW = 5, k = 3, s = 2;
        final int oH = (int) ceilDiv(iH, s), oW = (int) ceilDiv(iW, s);
        assertEquals(3, oH, "both input heights must map to SAME conv output height 3");

        INDArray gradIShape = Nd4j.createFromArray(new int[]{batch, iC, iH, iW});
        INDArray w0 = Nd4j.rand(DataType.DOUBLE, k, k, iC, oC).subi(0.5);     // [kH, kW, iC, oC]
        INDArray gradO = Nd4j.rand(DataType.DOUBLE, batch, oC, oH, oW).subi(0.5);
        long[] iArgs = {k, k, s, s, 0, 0, 1, 1, 1, 0, 0};                       // SAME, NCHW, wFormat 0
        Operand[] operands = {constant("shape", gradIShape), placeholder("w", w0), placeholder("gradO", gradO)};
        String ctx = "deconv2d_tf SAME stride 2, iH=" + iH;

        INDArray expected = conv2dInputGradientReference(w0, gradO, iH, iW, s);
        INDArray actual = withHelpers(false, () -> eager("deconv2d_tf", iArgs, new double[0], operands));
        assertArrayEquals(new long[]{batch, iC, iH, iW}, actual.shape(), ctx + ": output is the requested shape");
        assertClose(expected, actual, 1e-9, ctx + ": native op vs independent reference");

        INDArray zerosInput = Nd4j.zeros(DataType.DOUBLE, batch, iC, iH, iW);
        INDArray conv2dBpGradI = withHelpers(false, () -> eager("conv2d_bp", iArgs, new double[0],
                placeholder("x", zerosInput), placeholder("w", w0), placeholder("gradO", gradO)));
        assertClose(conv2dBpGradI, actual, 1e-9, ctx + ": native op vs conv2d_bp input gradient");
        assertClose(expected, withHelpers(false, () -> eager("conv2d_input_bp", iArgs, new double[0], operands)),
                1e-9, ctx + ": conv2d_input_bp (same op, conv2d naming)");

        assertClose(expected, withHelpers(true, () -> eager("deconv2d_tf", iArgs, new double[0], operands)),
                1e-6, ctx + ": platform helpers allowed");
        assertClose(expected, withHelpers(true,
                        () -> planned("deconv2d_tf", DataType.DOUBLE, iArgs, new double[0], operands)),
                1e-6, ctx + ": AUTO plan");
    }

    /**
     * Independent NCHW reference for conv2d's input gradient with SAME padding (dilation 1): total padding
     * max(0, (oH - 1) * s + k - iH), split with the smaller half before; gradI[c, h, w] accumulates
     * gradO[oc, oh, ow] * W[kh, kw, c, oc] for every tap with oh * s - pH + kh == h and ow * s - pW + kw == w.
     */
    private static INDArray conv2dInputGradientReference(INDArray w0, INDArray gradO, int iH, int iW, int s) {
        int k = (int) w0.size(0), iC = (int) w0.size(2), oC = (int) w0.size(3);
        int bS = (int) gradO.size(0), oH = (int) gradO.size(2), oW = (int) gradO.size(3);
        int pH = Math.max(0, (oH - 1) * s + k - iH) / 2, pW = Math.max(0, (oW - 1) * s + k - iW) / 2;
        double[] gradI = new double[bS * iC * iH * iW];
        for (int b = 0; b < bS; b++) {
            for (int c = 0; c < iC; c++) {
                for (int oc = 0; oc < oC; oc++) {
                    for (int oh = 0; oh < oH; oh++) {
                        for (int ow = 0; ow < oW; ow++) {
                            double g = gradO.getDouble(b, oc, oh, ow);
                            for (int kh = 0; kh < k; kh++) {
                                int h = oh * s - pH + kh;
                                if (h < 0 || h >= iH) {
                                    continue;
                                }
                                for (int kw = 0; kw < k; kw++) {
                                    int w = ow * s - pW + kw;
                                    if (w < 0 || w >= iW) {
                                        continue;
                                    }
                                    gradI[((b * iC + c) * iH + h) * iW + w] += g * w0.getDouble(kh, kw, c, oc);
                                }
                            }
                        }
                    }
                }
            }
        }
        return Nd4j.create(gradI, new long[]{bS, iC, iH, iW}, 'c');
    }
}
