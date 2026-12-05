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
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.enums.WeightsFormat;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.api.ops.impl.layers.convolution.Pooling2D.Divisor;
import org.nd4j.linalg.api.ops.impl.layers.convolution.config.Conv2DConfig;
import org.nd4j.linalg.api.ops.impl.layers.convolution.config.DeConv2DConfig;
import org.nd4j.linalg.api.ops.impl.layers.convolution.config.PaddingMode;
import org.nd4j.linalg.api.ops.impl.layers.convolution.config.Pooling2DConfig;
import org.nd4j.linalg.factory.Environment;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.ops.transforms.Transforms;
import org.nd4j.nativeblas.NativeOps;
import org.nd4j.nativeblas.NativeOpsHolder;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.function.Supplier;
import java.util.regex.Matcher;
import java.util.regex.Pattern;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assertions.fail;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * Parity for the MIOpen derived delegation helpers (ADR-0155 Section 9, MIOpen conversion). {@code relu} and
 * {@code relu6} are no longer hand-written {@code PLATFORM_IMPL(..., ENGINE_ZLUDA_AMD)} pairs in
 * {@code platform/miopen/activations.cpp}: each is a {@code DerivedDelegationHelper} registered from the central
 * ELEMENTWISE/1 region (the same region oneDNN's pilot uses, keyed on
 * {@code graph/kernelspec/EpilogueContracts.h}'s {@code classifyActivationDispatch}) and MIOpen's own
 * {@code ProgramApiMapping} table ({@code platform/miopen/activationsDerived.cpp}).
 *
 * <p>{@code sigmoid} and {@code tanh} moved too, as approximate-transcendental entries
 * (no vendor-exact-domain admission -- this host still has no ROCm to measure one). The earlier cut of this class
 * expected no mapping for either; that reasoning is superseded the same way cuDNN's own sigmoid/tanh conversion
 * is: the hand-written {@code PLATFORM_IMPL(sigmoid|tanh, ENGINE_ZLUDA_AMD)} ran MIOpen's LOGISTIC/TANH kernels
 * completely unconditionally, and the derived entry keeps that admission.
 * {@link #miopenSigmoidTanhRunWithinDeclaredBound} encodes the contract (vendor runs, stays within the declared
 * delegation bound, DERIVED census); like the rest of this class none of it is exercised against real MIOpen
 * output on this host.</p>
 *
 * <p>This entire class is gated on {@code HAVE_MIOPEN} (via {@link Environment#buildInfoDeclares}) and is
 * expected to be skipped wholesale on any host built without ROCm/MIOpen -- including the CI/dev host this test
 * was authored on. Every assertion below describes the intended contract; none of it has been exercised against
 * real MIOpen output on this host.</p>
 *
 * <p>Each case runs the op with helpers on and off and checks two things, mirroring
 * {@code DerivedDelegationHelperParityTest}'s oneDNN REDUCE/ELEMENTWISE cases:</p>
 * <ul>
 *     <li>admission: native op timing proves the derived helper ran exactly when the mapping should take the
 *     call -- a FLOAT32/HALF/BFLOAT16 operand, packed, same shape/order -- and never otherwise;</li>
 *     <li>values: the helper matches helpers-off native exactly. {@code relu} (max(0, x)) and {@code relu6}
 *     (clamp(x, 0, 6) through MIOpen's CLIPPEDRELU) are comparison/select operations with no transcendental
 *     approximation, so unlike oneDNN's EXP/MISH/LOG_SIGMOID/GELU_TANH/SILU/GELU_SIGMOID rows this mapping
 *     declares no {@code approximateTranscendental} bit and claims bit-exact parity over the whole admitted
 *     domain -- the SAME claim the replaced hand-written {@code PLATFORM_IMPL(relu|relu6, ENGINE_ZLUDA_AMD)}
 *     made implicitly (it ran unconditionally, with no domain admission and no documented tolerance). {@code sigmoid}/
 *     {@code tanh} DO declare {@code approximateTranscendental} and are covered separately below.</li>
 * </ul>
 */
@Isolated("Toggles the process-wide helper switch and op timing")
public class MiopenDerivedDelegationParityTest {

    /** The device key the central delegation bound is declared under (the census's own device column). */
    private static final String MIOPEN_DELEGATION_DEVICE = "miopen_delegation_eager";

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

    private static boolean miopenCompiledIn() {
        return Environment.buildInfoDeclares(Nd4j.getBackend().buildInfo(), "HAVE_MIOPEN");
    }

    private static INDArray input(DataType type, long[] shape) {
        long length = Arrays.stream(shape).reduce(1, (a, b) -> a * b);
        double[] values = new double[(int) length];
        for (int i = 0; i < values.length; i++) {
            // Spans negative, zero and positive values on both sides of relu6's ceiling (6) so admission and
            // values exercise every branch of max(0, x) and clamp(x, 0, 6).
            values[i] = ((i * 37) % 101) / 7.0 - 7.0;
        }
        return Nd4j.createFromArray(values).reshape(shape).castTo(type);
    }

    private static INDArray activation(String op, boolean helpers, INDArray x) {
        return withHelpers(helpers, () -> {
            DynamicCustomOp.DynamicCustomOpsBuilder builder = DynamicCustomOp.builder(op).addInputs(x);
            if (op.equals("relu6")) builder.addFloatingPointArguments(0.0);
            return Nd4j.exec(builder.build())[0].dup();
        });
    }

    /**
     * Runs {@code body} with native op timing and returns whether a ZLUDA_AMD-engine helper (MIOpen registers on
     * ENGINE_ZLUDA_AMD, miopenOps.cpp) executed for {@code op}.
     */
    private static boolean helperRan(String op, Runnable body) {
        return HelperEngineTiming.helperRanOn(op, HelperEngineTiming.ZLUDA_AMD, body);
    }

    /** Shape, dtype and every element's canonical bits of {@code actual} equal {@code expected}'s. */
    private static void assertBitExact(String what, INDArray expected, INDArray actual) {
        KernelCatalogComparison.assertBitExact(what, expected, actual);
    }

    /** {@code |arr|} as DOUBLE, which holds every storage type exactly: an operand of a contraction's magnitude. */
    private static INDArray absoluteDouble(INDArray arr) {
        return Transforms.abs(arr.castTo(DataType.DOUBLE), true);
    }

    /**
     * ADR-0141's contraction bound for a vendor convolution-family result: {@code actual} agrees with the native
     * {@code expected} within {@code 2 gamma_K M + 4u M}, where {@code k} bounds the products one element accumulates
     * and {@code magnitude} is {@code M = sum|x||w|}, the same native op run over the absolute operands in DOUBLE.
     * Shape and dtype must match exactly.
     */
    private static void assertWithinContraction(String what, DataType type, long k, INDArray magnitude,
                                                INDArray expected, INDArray actual) {
        assertArrayEquals(expected.shape(), actual.shape(), what + ": shape");
        assertEquals(expected.dataType(), actual.dataType(), what + ": dtype");
        MatmulContractionBound.assertWithin(what, expected, actual, MatmulContractionBound.boundFromMagnitude(
                magnitude, k, MatmulContractionBound.unitRoundoff(type)));
    }

    static Stream<Arguments> cases() {
        long[] shape = {4, 5};
        return Stream.of(
                Arguments.of("relu", DataType.FLOAT),
                Arguments.of("relu", DataType.HALF),
                Arguments.of("relu", DataType.BFLOAT16),
                Arguments.of("relu6", DataType.FLOAT),
                Arguments.of("relu6", DataType.HALF),
                Arguments.of("relu6", DataType.BFLOAT16)
        ).map(args -> Arguments.of(args.get()[0], args.get()[1], shape));
    }

    @ParameterizedTest(name = "{0} {1} shape={2}")
    @MethodSource("cases")
    void derivedMiopenElementwiseMatchesNative(String op, DataType type, long[] shape) {
        assumeTrue(miopenCompiledIn(), "this host has no ROCm/MIOpen (HAVE_MIOPEN not declared)");
        INDArray x = input(type, shape);
        String what = op + " " + type + " " + Arrays.toString(shape);

        INDArray nativeOut = activation(op, false, x);
        INDArray[] helperOut = new INDArray[1];
        boolean ran = helperRan(op, () -> helperOut[0] = activation(op, true, x));

        assertTrue(ran, what + ": derived MIOpen ELEMENTWISE helper never ran");
        assertBitExact(what + ": MIOpen ELEMENTWISE is not bit-exact with native", nativeOut, helperOut[0]);
    }

    /**
     * {@code relu}/{@code relu6}/{@code sigmoid}/{@code tanh} all carry a {@code miopen_delegation_eager}
     * mapping as of the ADR-0159 composed-backend revision ({@code kernelspec::registerDelegationBackendProvider},
     * {@code miopenPrimitives.h}/{@code miopenOps.cpp} -- replacing the earlier per-family
     * {@code miopen_elementwise_eager} profile this test used to key against). Registration is unconditional
     * once the mapping table resolves; individual-call admission goes through {@code resolveProgramRegionMapping},
     * never through registration. The census-key assumption here (that {@code registerDelegationBackend} reports through the
     * same {@code COVERAGE_DELEGATION_EAGER} census as {@code registerDerivedDelegationHelpers}) is UNVERIFIED
     * pending the coordinator's DelegationBackend.cpp.
     */
    @Test
    void eagerDelegationCensusStatesDerivedRows() {
        assumeTrue(miopenCompiledIn(), "this host has no ROCm/MIOpen (HAVE_MIOPEN not declared)");
        Map<String, String> states = new HashMap<>();
        Matcher census = Pattern.compile("^COVERAGE_DELEGATION_EAGER (\\S+) (\\S+) (\\S+) (DERIVED|HAND_WRITTEN)$",
                Pattern.MULTILINE).matcher(Nd4j.getNativeOps().kernelSpecDelegationCensusReport());
        while (census.find()) {
            String key = census.group(1) + " " + census.group(3);
            states.putIfAbsent(key, census.group(4));
        }
        for (String op : new String[]{"relu", "relu6", "sigmoid", "tanh"})
            assertEquals("DERIVED", states.get("miopen_delegation_eager " + op), op + ": " + states);
    }

    /**
     * {@code miopenPoolRows}/{@code miopenConvolutionRows}/{@code miopenDepthwiseConvolutionRows}/
     * {@code miopenDeconvolutionRows} (miopenOps.cpp) register conv2d/conv2d_bp, maxpool2d(_bp),
     * avgpool2d(_bp), depthwise_conv2d(_bp) and deconv2d(_bp) as DERIVED rows at FLOAT32/HALF/BFLOAT16/DOUBLE.
     * sconv2d and sconv2d_bp are a depthwise stage chained to a pointwise stage, so MIOpen lists no row
     * for either. This is a row-registration census read, not a real MIOpen call -- it works on this host (no
     * ROCm device, {@code miopenCompiledIn()} already gates the whole class) exactly like
     * {@link #eagerDelegationCensusStatesDerivedRows} above, which is why it carries the SAME gate
     * and no device-availability assumption beyond the HAVE_MIOPEN build flag.
     */
    @Test
    void eagerDelegationCensusStatesDerivedConvPoolRows() {
        assumeTrue(miopenCompiledIn(), "this host has no ROCm/MIOpen (HAVE_MIOPEN not declared)");
        Map<String, String> states = new HashMap<>();
        Matcher census = Pattern.compile("^COVERAGE_DELEGATION_EAGER (\\S+) (\\S+) (\\S+) (DERIVED|HAND_WRITTEN)$",
                Pattern.MULTILINE).matcher(Nd4j.getNativeOps().kernelSpecDelegationCensusReport());
        while (census.find()) {
            String key = census.group(1) + " " + census.group(3);
            states.putIfAbsent(key, census.group(4));
        }
        for (String op : new String[]{"conv2d", "conv2d_bp", "maxpool2d", "maxpool2d_bp", "avgpool2d",
                "avgpool2d_bp", "depthwise_conv2d", "depthwise_conv2d_bp", "deconv2d", "deconv2d_bp"})
            assertEquals("DERIVED", states.get("miopen_delegation_eager " + op), op + ": " + states);
        for (String op : new String[]{"sconv2d", "sconv2d_bp"})
            assertNull(states.get("miopen_delegation_eager " + op),
                    op + " is two MIOpen convolutions, so the census lists no row for it: " + states);
    }

    // ───────────────────────── conv2d / deconv2d / pool / depthwise_conv2d: BFLOAT16 + DOUBLE matrix ──────────
    //
    // F6 (vendor-delegation-r5): every dtype widened this round (BFLOAT16, DOUBLE) needs admission AND
    // numeric-parity coverage against the helpers-disabled native op, mirroring CudnnDerivedDelegationParityTest's
    // SameDiff-config style for the same central ops. A native fallback (helperRan == false) is a test failure.

    private static INDArray miopenInput(DataType type, long[] shape, int salt) {
        long length = Arrays.stream(shape).reduce(1, (a, b) -> a * b);
        double[] values = new double[(int) length];
        for (int i = 0; i < values.length; i++) values[i] = ((i * 53 + salt) % 97) / 11.0 - 4.0;
        return Nd4j.createFromArray(values).reshape(shape).castTo(type);
    }

    static Stream<Arguments> miopenWidenedDtypeCases() {
        return Stream.of(Arguments.of(DataType.BFLOAT16), Arguments.of(DataType.DOUBLE));
    }

    private static INDArray miopenPool2d(boolean helpers, String op, INDArray x) {
        return withHelpers(helpers, () -> {
            SameDiff sd = SameDiff.create();
            SDVariable xVar = sd.constant("x", x);
            Pooling2DConfig config = Pooling2DConfig.builder()
                    .kH(2).kW(2).sH(1).sW(1).pH(0).pW(0).dH(1).dW(1)
                    .isNHWC(false)
                    .divisor(Divisor.EXCLUDE_PADDING)
                    .paddingMode(PaddingMode.VALID)
                    .build();
            SDVariable out = op.equals("maxpool2d") ? sd.cnn().maxPooling2d("out", xVar, config)
                                                     : sd.cnn().avgPooling2d("out", xVar, config);
            return sd.outputSingle(Collections.emptyMap(), "out").dup();
        });
    }

    static Stream<Arguments> miopenPoolDtypeCases() {
        List<Arguments> out = new ArrayList<>();
        for (String op : new String[]{"maxpool2d", "avgpool2d"})
            for (DataType type : new DataType[]{DataType.BFLOAT16, DataType.DOUBLE})
                out.add(Arguments.of(op, type));
        return out.stream();
    }

    @ParameterizedTest(name = "{0} {1} is derived and agrees with native (MIOpen RESAMPLE-equivalent)")
    @MethodSource("miopenPoolDtypeCases")
    void miopenPoolRowsAtWidenedDtypesAreDerivedAndAgree(String op, DataType type) {
        assumeTrue(miopenCompiledIn(), "this host has no ROCm/MIOpen (HAVE_MIOPEN not declared)");
        INDArray x = miopenInput(type, new long[]{1, 2, 5, 6}, 0);
        String what = op + " " + type;

        INDArray nativeOut = miopenPool2d(false, op, x);
        INDArray[] helperOut = new INDArray[1];
        boolean ran = helperRan(op, () -> helperOut[0] = miopenPool2d(true, op, x));
        assertTrue(ran, what + ": the derived MIOpen POOL/1 helper never ran (a native fallback is a test failure)");

        assertBitExact(what, nativeOut, helperOut[0]);

        Map<String, String> states = delegationCensusLocal();
        assertEquals("DERIVED", states.get("miopen_delegation_eager " + op),
                what + ": " + op + " should be DERIVED in the eager-delegation census: " + states);
    }

    private static INDArray miopenConv2dWeights(DataType type, long oC, long iC, long kH, long kW) {
        long length = oC * iC * kH * kW;
        double[] values = new double[(int) length];
        for (int i = 0; i < values.length; i++) values[i] = ((i * 41) % 89) / 23.0 - 1.9;
        return Nd4j.createFromArray(values).reshape(new long[]{oC, iC, kH, kW}).castTo(type);
    }

    /** A null {@code bias} builds the bias-free conv2d; a non-null one binds it as the op's third operand. */
    private static INDArray miopenConv2dRun(boolean helpers, INDArray x, INDArray w, INDArray bias) {
        return withHelpers(helpers, () -> {
            SameDiff sd = SameDiff.create();
            SDVariable xVar = sd.constant("x", x);
            SDVariable wVar = sd.constant("w", w);
            SDVariable bVar = bias == null ? null : sd.constant("b", bias);
            Conv2DConfig config = Conv2DConfig.builder()
                    .kH(w.size(2)).kW(w.size(3)).sH(1).sW(1).pH(0).pW(0).dH(1).dW(1)
                    .paddingMode(PaddingMode.VALID)
                    .dataFormat(Conv2DConfig.NCHW)
                    .weightsFormat(WeightsFormat.OIYX)
                    .build();
            sd.cnn().conv2d("out", xVar, wVar, bVar, config);
            return sd.outputSingle(Collections.emptyMap(), "out").dup();
        });
    }

    @ParameterizedTest(name = "conv2d {0} is derived and agrees with native")
    @MethodSource("miopenWidenedDtypeCases")
    void miopenConv2dForwardAtWidenedDtypesIsDerivedAndAgrees(DataType type) {
        assumeTrue(miopenCompiledIn(), "this host has no ROCm/MIOpen (HAVE_MIOPEN not declared)");
        long bS = 1, iC = 2, iH = 6, iW = 7, oC = 3, kH = 2, kW = 3;
        INDArray x = miopenInput(type, new long[]{bS, iC, iH, iW}, 7);
        INDArray w = miopenConv2dWeights(type, oC, iC, kH, kW);
        String what = "conv2d " + type;

        INDArray nativeOut = miopenConv2dRun(false, x, w, null);
        INDArray[] helperOut = new INDArray[1];
        boolean ran = helperRan("conv2d", () -> helperOut[0] = miopenConv2dRun(true, x, w, null));
        assertTrue(ran, what + ": the derived MIOpen CONVOLUTION/1 helper never ran "
                + "(a native fallback is a test failure)");

        assertWithinContraction(what, type, iC * kH * kW,
                miopenConv2dRun(false, absoluteDouble(x), absoluteDouble(w), null), nativeOut, helperOut[0]);

        Map<String, String> states = delegationCensusLocal();
        assertEquals("DERIVED", states.get("miopen_delegation_eager conv2d"),
                what + ": conv2d should be DERIVED in the eager-delegation census: " + states);
    }

    /**
     * A forward convolution's bias is a second MIOpen operation over the result (miopenConvolutionForwardBias),
     * so {@code MiopenConvolutionPrimitive::capability} declines the biased call before any MIOpen call: no
     * ZLUDA_AMD-engine helper runs and the result is bit-identical to the helpers-off native result.
     */
    @ParameterizedTest(name = "conv2d {0} with a bias operand has no vendor row")
    @MethodSource("miopenWidenedDtypeCases")
    void miopenConv2dForwardWithBiasHasNoVendorRow(DataType type) {
        assumeTrue(miopenCompiledIn(), "this host has no ROCm/MIOpen (HAVE_MIOPEN not declared)");
        long bS = 1, iC = 2, iH = 6, iW = 7, oC = 3, kH = 2, kW = 3;
        INDArray x = miopenInput(type, new long[]{bS, iC, iH, iW}, 7);
        INDArray w = miopenConv2dWeights(type, oC, iC, kH, kW);
        INDArray bias = miopenInput(type, new long[]{oC}, 13);
        String what = "conv2d " + type + " with a bias operand";

        INDArray nativeOut = miopenConv2dRun(false, x, w, bias);
        INDArray[] helperOut = new INDArray[1];
        boolean ran = helperRan("conv2d", () -> helperOut[0] = miopenConv2dRun(true, x, w, bias));
        assertFalse(ran, what + ": a ZLUDA_AMD-engine helper ran a convolution plus a bias add, which is two "
                + "MIOpen operations for one op");
        assertBitExact(what, nativeOut, helperOut[0]);
    }

    private static INDArray miopenDeconv2dWeights(DataType type, long kH, long kW, long oC, long iC) {
        long length = kH * kW * oC * iC;
        double[] values = new double[(int) length];
        for (int i = 0; i < values.length; i++) values[i] = ((i * 47) % 79) / 17.0 - 2.3;
        return Nd4j.createFromArray(values).reshape(new long[]{kH, kW, oC, iC}).castTo(type);
    }

    /** A null {@code bias} builds the bias-free deconv2d; a non-null one binds it as the op's third operand. */
    private static INDArray miopenDeconv2dRun(boolean helpers, INDArray x, INDArray w, INDArray bias) {
        return withHelpers(helpers, () -> {
            SameDiff sd = SameDiff.create();
            SDVariable xVar = sd.constant("x", x);
            SDVariable wVar = sd.constant("w", w);
            SDVariable bVar = bias == null ? null : sd.constant("b", bias);
            DeConv2DConfig config = DeConv2DConfig.builder()
                    .kH(w.size(0)).kW(w.size(1)).sH(1).sW(1).pH(0).pW(0).dH(1).dW(1)
                    .isSameMode(false)
                    .dataFormat(DeConv2DConfig.NCHW)
                    .build();
            sd.cnn().deconv2d("out", xVar, wVar, bVar, config);
            return sd.outputSingle(Collections.emptyMap(), "out").dup();
        });
    }

    @ParameterizedTest(name = "deconv2d {0} is derived and agrees with native")
    @MethodSource("miopenWidenedDtypeCases")
    void miopenDeconv2dForwardAtWidenedDtypesIsDerivedAndAgrees(DataType type) {
        assumeTrue(miopenCompiledIn(), "this host has no ROCm/MIOpen (HAVE_MIOPEN not declared)");
        long bS = 1, iC = 2, oC = 3, iH = 6, iW = 7, kH = 2, kW = 3;
        INDArray x = miopenInput(type, new long[]{bS, iC, iH, iW}, 19);
        INDArray w = miopenDeconv2dWeights(type, kH, kW, oC, iC);
        String what = "deconv2d " + type;

        INDArray nativeOut = miopenDeconv2dRun(false, x, w, null);
        INDArray[] helperOut = new INDArray[1];
        boolean ran = helperRan("deconv2d", () -> helperOut[0] = miopenDeconv2dRun(true, x, w, null));
        assertTrue(ran, what + ": the derived MIOpen DECONV_GEMM_COL2IM forward helper never ran "
                + "(a native fallback is a test failure)");

        assertWithinContraction(what, type, iC * kH * kW,
                miopenDeconv2dRun(false, absoluteDouble(x), absoluteDouble(w), null), nativeOut, helperOut[0]);

        Map<String, String> states = delegationCensusLocal();
        assertEquals("DERIVED", states.get("miopen_delegation_eager deconv2d"),
                what + ": deconv2d should be DERIVED in the eager-delegation census: " + states);
    }

    /**
     * A deconvolution's bias is a broadcast add after the backward-data call, a second operation over the result,
     * so {@code MiopenConvolutionPrimitive::capability} declines the biased call before any MIOpen call: no
     * ZLUDA_AMD-engine helper runs and the result is bit-identical to the helpers-off native result.
     */
    @ParameterizedTest(name = "deconv2d {0} with a bias operand has no vendor row")
    @MethodSource("miopenWidenedDtypeCases")
    void miopenDeconv2dForwardWithBiasHasNoVendorRow(DataType type) {
        assumeTrue(miopenCompiledIn(), "this host has no ROCm/MIOpen (HAVE_MIOPEN not declared)");
        long bS = 1, iC = 2, oC = 3, iH = 6, iW = 7, kH = 2, kW = 3;
        INDArray x = miopenInput(type, new long[]{bS, iC, iH, iW}, 19);
        INDArray w = miopenDeconv2dWeights(type, kH, kW, oC, iC);
        INDArray bias = miopenInput(type, new long[]{oC}, 23);
        String what = "deconv2d " + type + " with a bias operand";

        INDArray nativeOut = miopenDeconv2dRun(false, x, w, bias);
        INDArray[] helperOut = new INDArray[1];
        boolean ran = helperRan("deconv2d", () -> helperOut[0] = miopenDeconv2dRun(true, x, w, bias));
        assertFalse(ran, what + ": a ZLUDA_AMD-engine helper ran a deconvolution plus a bias add, which is two "
                + "MIOpen operations for one op");
        assertBitExact(what, nativeOut, helperOut[0]);
    }

    private static INDArray miopenSconv2dRun(boolean helpers, INDArray x, INDArray depth) {
        return withHelpers(helpers, () -> {
            DynamicCustomOp.DynamicCustomOpsBuilder op = DynamicCustomOp.builder("sconv2d").addInputs(x, depth);
            op.addIntegerArguments(depth.size(0), depth.size(1), 1L, 1L, 0L, 0L, 1L, 1L, 0L, 0L, 0L);
            return Nd4j.exec(op.build())[0].dup();
        });
    }

    private static INDArray miopenDepthwiseConv2dRun(boolean helpers, INDArray x, INDArray depth) {
        return withHelpers(helpers, () -> {
            SameDiff sd = SameDiff.create();
            SDVariable xVar = sd.constant("x", x);
            SDVariable dwVar = sd.constant("dw", depth);
            Conv2DConfig config = Conv2DConfig.builder()
                    .kH(depth.size(0)).kW(depth.size(1)).sH(1).sW(1).pH(0).pW(0).dH(1).dW(1)
                    .paddingMode(PaddingMode.VALID)
                    .dataFormat(Conv2DConfig.NCHW)
                    .build();
            sd.cnn().depthWiseConv2d("out", xVar, dwVar, config);
            return sd.outputSingle(Collections.emptyMap(), "out").dup();
        });
    }

    @ParameterizedTest(name = "depthwise_conv2d {0} is derived and agrees with native")
    @MethodSource("miopenWidenedDtypeCases")
    void miopenDepthwiseConv2dForwardAtWidenedDtypesIsDerivedAndAgrees(DataType type) {
        assumeTrue(miopenCompiledIn(), "this host has no ROCm/MIOpen (HAVE_MIOPEN not declared)");
        long bS = 1, iC = 2, mC = 2, iH = 6, iW = 7, kH = 2, kW = 3;
        INDArray x = miopenInput(type, new long[]{bS, iC, iH, iW}, 29);
        INDArray depth = miopenInput(type, new long[]{kH, kW, iC, mC}, 31);
        String what = "depthwise_conv2d " + type;

        INDArray nativeOut = miopenDepthwiseConv2dRun(false, x, depth);
        INDArray[] helperOut = new INDArray[1];
        boolean ran = helperRan("depthwise_conv2d", () -> helperOut[0] = miopenDepthwiseConv2dRun(true, x, depth));
        assertTrue(ran, what + ": the derived MIOpen DEPTHWISE_IM2COL_GEMM helper never ran "
                + "(a native fallback is a test failure)");

        assertWithinContraction(what, type, kH * kW,
                miopenDepthwiseConv2dRun(false, absoluteDouble(x), absoluteDouble(depth)), nativeOut, helperOut[0]);

        Map<String, String> states = delegationCensusLocal();
        assertEquals("DERIVED", states.get("miopen_delegation_eager depthwise_conv2d"),
                what + ": depthwise_conv2d should be DERIVED in the eager-delegation census: " + states);
    }

    /**
     * sconv2d is a depthwise stage chained to a pointwise stage, and MIOpen lists no sconv2d row: even the
     * depthwise-only call runs the native sconv2d, no ZLUDA_AMD-engine helper claims it, and the census lists no
     * sconv2d row.
     */
    @ParameterizedTest(name = "sconv2d {0} has no vendor row")
    @MethodSource("miopenWidenedDtypeCases")
    void miopenSconv2dHasNoVendorRow(DataType type) {
        assumeTrue(miopenCompiledIn(), "this host has no ROCm/MIOpen (HAVE_MIOPEN not declared)");
        long bS = 1, iC = 2, mC = 2, iH = 6, iW = 7, kH = 2, kW = 3;
        INDArray x = miopenInput(type, new long[]{bS, iC, iH, iW}, 29);
        INDArray depth = miopenInput(type, new long[]{kH, kW, iC, mC}, 31);
        String what = "sconv2d " + type;

        INDArray nativeOut = miopenSconv2dRun(false, x, depth);
        INDArray[] helperOut = new INDArray[1];
        boolean ran = helperRan("sconv2d", () -> helperOut[0] = miopenSconv2dRun(true, x, depth));
        assertFalse(ran, what + ": a ZLUDA_AMD-engine helper ran sconv2d, which is two MIOpen convolutions rather "
                + "than one op");
        assertBitExact(what, nativeOut, helperOut[0]);
        assertNull(delegationCensusLocal().get("miopen_delegation_eager sconv2d"),
                what + ": the census lists a MIOpen sconv2d row");
    }

    /** {@code COVERAGE_DELEGATION_EAGER <device> <engine> <row> <DERIVED|HAND_WRITTEN>} lines, keyed "device row". */
    private static Map<String, String> delegationCensusLocal() {
        Map<String, String> states = new HashMap<>();
        Matcher census = Pattern.compile("^COVERAGE_DELEGATION_EAGER (\\S+) (\\S+) (\\S+) (DERIVED|HAND_WRITTEN)$",
                Pattern.MULTILINE).matcher(Nd4j.getNativeOps().kernelSpecDelegationCensusReport());
        while (census.find()) {
            String key = census.group(1) + " " + census.group(3);
            states.putIfAbsent(key, census.group(4));
        }
        return states;
    }

    // ───────────────────────── elu_bp: cuDNN-parity ACTIVATION_GRADIENT row ───────────────────────────────────
    //
    // miopen.activation_gradient/miopen_elu_bp (miopenOps.cpp) through miopen_bridge::activationBackward: the
    // twin of cuDNN's cudnn_elu_bp. Approximate (device exp, gradO * (y + alpha)), alpha == 1 only.

    private static INDArray eluBp(boolean helpers, INDArray x, INDArray gradO) {
        return withHelpers(helpers, () -> Nd4j.exec(DynamicCustomOp.builder("elu_bp")
                .addInputs(x, gradO).build())[0].dup());
    }

    static Stream<Arguments> eluBpCases() {
        return Stream.of(Arguments.of(DataType.FLOAT), Arguments.of(DataType.HALF), Arguments.of(DataType.BFLOAT16));
    }

    @ParameterizedTest(name = "elu_bp {0} runs and agrees with native")
    @MethodSource("eluBpCases")
    void miopenEluBpRunsAndAgrees(DataType type) {
        assumeTrue(miopenCompiledIn(), "this host has no ROCm/MIOpen (HAVE_MIOPEN not declared)");
        String what = "elu_bp " + type;
        INDArray x = input(type, new long[]{4, 25});
        INDArray gradO = input(type, new long[]{4, 25}).mul(0.5);
        INDArray nativeOut = eluBp(false, x, gradO);

        INDArray[] helperOut = new INDArray[1];
        boolean ran = helperRan("elu_bp", () -> helperOut[0] = eluBp(true, x, gradO));
        assertTrue(ran, what + ": the MIOpen ACTIVATION_GRADIENT row did not run");
        KernelCatalogComparison.assertDelegationMatchesNative(MIOPEN_DELEGATION_DEVICE, "elu_bp", what, nativeOut,
                helperOut[0]);
    }

    // ───────────────────────── sigmoid / tanh: converted ─────────────────────────

    static Stream<Arguments> sigmoidTanhCases() {
        long[] shape = {4, 5};
        return Stream.of(
                Arguments.of("sigmoid", DataType.FLOAT), Arguments.of("sigmoid", DataType.HALF),
                Arguments.of("sigmoid", DataType.BFLOAT16),
                Arguments.of("tanh", DataType.FLOAT), Arguments.of("tanh", DataType.HALF),
                Arguments.of("tanh", DataType.BFLOAT16)
        ).map(args -> Arguments.of(args.get()[0], args.get()[1], shape));
    }

    /** The derived entry must run, stay within its declared bound, and the census must report it DERIVED. */
    @ParameterizedTest(name = "{0} {1} runs within its declared bound")
    @MethodSource("sigmoidTanhCases")
    void miopenSigmoidTanhRunWithinDeclaredBound(String op, DataType type, long[] shape) {
        assumeTrue(miopenCompiledIn(), "this host has no ROCm/MIOpen (HAVE_MIOPEN not declared)");
        INDArray x = input(type, shape);
        String what = op + " " + type;

        INDArray nativeOut = activation(op, false, x);
        INDArray[] helperOut = new INDArray[1];
        boolean ran = helperRan(op, () -> helperOut[0] = activation(op, true, x));
        assertTrue(ran, what + ": the derived MIOpen ELEMENTWISE helper did not run");

        KernelCatalogComparison.assertDelegationMatchesNative(MIOPEN_DELEGATION_DEVICE, op, what, nativeOut,
                helperOut[0]);

        Map<String, String> states = new HashMap<>();
        Matcher census = Pattern.compile("^COVERAGE_DELEGATION_EAGER (\\S+) (\\S+) (\\S+) (DERIVED|HAND_WRITTEN)$",
                Pattern.MULTILINE).matcher(Nd4j.getNativeOps().kernelSpecDelegationCensusReport());
        while (census.find()) states.putIfAbsent(census.group(1) + " " + census.group(3), census.group(4));
        assertEquals("DERIVED", states.get("miopen_delegation_eager " + op), what + ": " + states);
    }

    // ───────────────────────── relu / relu6 (CLIPPEDRELU) at FLOAT32/HALF/BFLOAT16: ADR-0159 composed builder ───
    //
    // relu and relu6 were already DERIVED before the ADR-0159 pass (activationsDerived.cpp's per-family
    // DerivedDelegationHelper); this test is the regression baseline that the move onto the single composed
    // MiopenActivationPrimitive (miopenPrimitives.h/miopenOps.cpp) did not change admission or numerics for
    // either op, now at all three dtypes activationsDerived.cpp's table declared (FLOAT32, HALF, BFLOAT16).

    static Stream<Arguments> reluRelu6Cases() {
        return Stream.of(
                Arguments.of("relu", DataType.FLOAT), Arguments.of("relu", DataType.HALF),
                Arguments.of("relu", DataType.BFLOAT16),
                Arguments.of("relu6", DataType.FLOAT), Arguments.of("relu6", DataType.HALF),
                Arguments.of("relu6", DataType.BFLOAT16));
    }

    @ParameterizedTest(name = "{0} {1} is derived and bit-exact")
    @MethodSource("reluRelu6Cases")
    void miopenReluRelu6IsDerivedAndBitExact(String op, DataType type) {
        assumeTrue(miopenCompiledIn(), "this host has no ROCm/MIOpen (HAVE_MIOPEN not declared)");
        long[] shape = {4, 5};
        double[] values = new double[20];
        for (int i = 0; i < values.length; i++) values[i] = ((i * 37) % 97) / 8.0 - 6.0;
        INDArray x = Nd4j.createFromArray(values).reshape(shape).castTo(type);
        String what = op + " " + type;

        INDArray nativeOut = withHelpers(false, () ->
                Nd4j.exec(DynamicCustomOp.builder(op).addInputs(x).build())[0].dup());
        INDArray helperOut = withHelpers(true, () ->
                Nd4j.exec(DynamicCustomOp.builder(op).addInputs(x).build())[0].dup());

        assertBitExact(what, nativeOut, helperOut);

        Map<String, String> states = new HashMap<>();
        Matcher census = Pattern.compile("^COVERAGE_DELEGATION_EAGER (\\S+) (\\S+) (\\S+) (DERIVED|HAND_WRITTEN)$",
                Pattern.MULTILINE).matcher(Nd4j.getNativeOps().kernelSpecDelegationCensusReport());
        while (census.find()) states.putIfAbsent(census.group(1) + " " + census.group(3), census.group(4));
        assertEquals("DERIVED", states.get("miopen_delegation_eager " + op), what + ": " + states);
    }

    // ───────────────────────── batchnorm_bp / softmax_bp: NORM/1 rows ────────────────────────────────
    //
    // miopenNormRows (miopenOps.cpp) registers SOFTMAX_BP at FLOAT32/HALF/BFLOAT16 storage, pinned to the FLOAT32
    // accumulator -- the fix for the bug miopenNormRows's own comment documents: "A HALF/BFLOAT16 row pinned to its
    // own storage as the accumulator never matched a call." The softmax_bp test proves the HALF and BFLOAT16 rows are
    // actually selected (helperRan true) and not silently declined back to native, which is exactly the failure mode
    // a storage-pinned (instead of FLOAT32) accumulator produces. MIOpen lists no BATCHNORM_BP row: the vendor result
    // alone lacks the op's supplied-mean term, so batchnorm_bp runs its native body.

    private static INDArray positiveInput(DataType type, long[] shape) {
        long length = Arrays.stream(shape).reduce(1, (a, b) -> a * b);
        double[] values = new double[(int) length];
        for (int i = 0; i < values.length; i++) values[i] = 0.25 + ((i * 17) % 11) / 11.0;
        return Nd4j.createFromArray(values).reshape(shape).castTo(type);
    }

    // NCHW, channel axis 1 (the layout a vendor batch-norm row would take), so the only reason the call runs
    // natively is that MIOpen lists no batchnorm_bp row.
    private static INDArray[] batchnormBp(boolean helpers, INDArray x, INDArray mean, INDArray var, INDArray gamma,
                                           INDArray beta, INDArray gradO) {
        return withHelpers(helpers, () -> {
            INDArray dLdIn = x.like();
            INDArray dLdMean = mean.like();
            INDArray dLdVar = var.like();
            INDArray dLdGamma = gamma.like();
            INDArray dLdBeta = beta.like();
            Nd4j.exec(DynamicCustomOp.builder("batchnorm_bp")
                    .addInputs(x, mean, var, gamma, beta, gradO)
                    .addOutputs(dLdIn, dLdMean, dLdVar, dLdGamma, dLdBeta)
                    .addIntegerArguments(1, 1, 1)
                    .addFloatingPointArguments(1e-5)
                    .build());
            return new INDArray[]{dLdIn.dup(), dLdMean.dup(), dLdVar.dup(), dLdGamma.dup(), dLdBeta.dup()};
        });
    }

    static Stream<Arguments> batchnormBpCases() {
        return Stream.of(Arguments.of(DataType.FLOAT), Arguments.of(DataType.HALF), Arguments.of(DataType.BFLOAT16));
    }

    /**
     * MIOpen's batch-norm backward returns the direct input-gradient term and the scale/shift gradients; the op's
     * input gradient also carries the batch-moment terms, so the vendor result alone does not reproduce batchnorm_bp
     * and miopenNormRows lists no row for it. No ZLUDA_AMD-engine
     * helper runs, the five outputs are bit-identical to the helpers-off native outputs, and the
     * census lists no batchnorm_bp row.
     */
    @ParameterizedTest(name = "batchnorm_bp {0} has no MIOpen row")
    @MethodSource("batchnormBpCases")
    void miopenBatchnormBpHasNoVendorRow(DataType type) {
        assumeTrue(miopenCompiledIn(), "this host has no ROCm/MIOpen (HAVE_MIOPEN not declared)");
        String what = "batchnorm_bp " + type;
        long[] shape = {2, 3, 4, 4};
        INDArray x = input(type, shape);
        INDArray mean = positiveInput(type, new long[]{3}).sub(0.5);
        INDArray var = positiveInput(type, new long[]{3});
        INDArray gamma = positiveInput(type, new long[]{3});
        INDArray beta = positiveInput(type, new long[]{3}).sub(0.5);
        INDArray gradO = input(type, shape).mul(0.5);

        INDArray[] nativeOut = batchnormBp(false, x, mean, var, gamma, beta, gradO);
        INDArray[] helperOut = new INDArray[5];
        boolean ran = helperRan("batchnorm_bp", () -> {
            INDArray[] r = batchnormBp(true, x, mean, var, gamma, beta, gradO);
            System.arraycopy(r, 0, helperOut, 0, r.length);
        });
        assertFalse(ran, what + ": a ZLUDA_AMD-engine helper ran batchnorm_bp, whose input gradient the vendor "
                + "result alone does not reproduce");

        for (int o = 0; o < nativeOut.length; o++)
            assertBitExact(what + " output " + o, nativeOut[o], helperOut[o]);
        assertNull(delegationCensusLocal().get("miopen_delegation_eager batchnorm_bp"),
                what + ": the census lists a MIOpen batchnorm_bp row");
    }

    // ───────── batchnorm forward: MIOpen NORM BATCHNORM rows, gamma and beta independent ─────────
    //
    // miopenNormRows registers params 2 (neither), 3 (exactly one of gamma / beta, the call's affine_terms naming
    // which) and 4 (both). Each combination must run on MIOpen (NCHW, channel axis 1, the layout MIOpen takes) and
    // agree with native through the declared delegation figure.

    private static INDArray batchnormForward(boolean helpers, INDArray x, INDArray mean, INDArray var, INDArray gamma,
                                             INDArray beta) {
        return withHelpers(helpers, () -> {
            List<INDArray> inputs = new ArrayList<>(Arrays.asList(x, mean, var));
            if (gamma != null) inputs.add(gamma);
            if (beta != null) inputs.add(beta);
            return Nd4j.exec(DynamicCustomOp.builder("batchnorm")
                    .addInputs(inputs.toArray(new INDArray[0]))
                    .addIntegerArguments(gamma != null ? 1 : 0, beta != null ? 1 : 0, 1)
                    .addFloatingPointArguments(1e-5)
                    .build())[0].dup();
        });
    }

    static Stream<Arguments> batchnormAffineCases() {
        List<Arguments> out = new ArrayList<>();
        for (DataType type : new DataType[]{DataType.FLOAT, DataType.HALF, DataType.BFLOAT16})
            for (boolean applyScale : new boolean[]{true, false})
                for (boolean applyOffset : new boolean[]{true, false})
                    out.add(Arguments.of(type, applyScale, applyOffset));
        return out.stream();
    }

    @ParameterizedTest(name = "batchnorm {0} gamma={1} beta={2} runs on MIOpen")
    @MethodSource("batchnormAffineCases")
    void miopenBatchnormRunsEveryAffineCombination(DataType type, boolean applyScale, boolean applyOffset) {
        assumeTrue(miopenCompiledIn(), "this host has no ROCm/MIOpen (HAVE_MIOPEN not declared)");
        String what = "batchnorm " + type + " gamma=" + applyScale + " beta=" + applyOffset;
        long[] shape = {2, 3, 4, 4};
        INDArray x = input(type, shape);
        INDArray mean = positiveInput(type, new long[]{3}).sub(0.5);
        INDArray var = positiveInput(type, new long[]{3});
        INDArray gamma = applyScale ? positiveInput(type, new long[]{3}) : null;
        INDArray beta = applyOffset ? positiveInput(type, new long[]{3}).sub(0.5) : null;

        INDArray nativeOut = batchnormForward(false, x, mean, var, gamma, beta);
        INDArray[] helperOut = new INDArray[1];
        boolean ran = helperRan("batchnorm", () -> helperOut[0] = batchnormForward(true, x, mean, var, gamma, beta));
        assertTrue(ran, what + ": the MIOpen NORM BATCHNORM row did not run");
        KernelCatalogComparison.assertDelegationMatchesNative(MIOPEN_DELEGATION_DEVICE, "batchnorm", what, nativeOut,
                helperOut[0]);
    }

    private static INDArray softmaxForward(INDArray x, int dim) {
        return Nd4j.exec(DynamicCustomOp.builder("softmax").addInputs(x).addIntegerArguments(dim).build())[0].dup();
    }

    private static INDArray softmaxBp(boolean helpers, INDArray x, INDArray gradO, INDArray s, int dim) {
        return withHelpers(helpers, () -> Nd4j.exec(DynamicCustomOp.builder("softmax_bp")
                .addInputs(x, gradO, s).addIntegerArguments(dim).build())[0].dup());
    }

    static Stream<Arguments> softmaxBpCases() {
        return Stream.of(Arguments.of(DataType.FLOAT), Arguments.of(DataType.HALF), Arguments.of(DataType.BFLOAT16));
    }

    @ParameterizedTest(name = "softmax_bp {0} selects the MIOpen NORM SOFTMAX_BP row and agrees with native")
    @MethodSource("softmaxBpCases")
    void derivedMiopenSoftmaxBpSelectsRowAndMatchesNative(DataType type) {
        assumeTrue(miopenCompiledIn(), "this host has no ROCm/MIOpen (HAVE_MIOPEN not declared)");
        String what = "softmax_bp " + type;
        long[] shape = {4, 5};
        int dim = 1;
        INDArray x = input(type, shape);
        INDArray s = softmaxForward(x, dim);
        INDArray gradO = input(type, shape).mul(0.5);

        INDArray nativeOut = softmaxBp(false, x, gradO, s, dim);
        INDArray[] helperOut = new INDArray[1];
        boolean ran = helperRan("softmax_bp", () -> helperOut[0] = softmaxBp(true, x, gradO, s, dim));
        assertTrue(ran, what + ": the MIOpen NORM SOFTMAX_BP row did not run -- the FLOAT32-accumulator fix "
                + "regressed");

        // The row's dot of gradO and s is the vendor's own summation order: a vendor-ordered contraction held to
        // MatmulContractionBound (gamma_n |s_i| sum|s g|, plus the |s_i g_i| term the dot is subtracted from).
        double[] sv = s.castTo(DataType.DOUBLE).data().asDouble();
        double[] gv = gradO.castTo(DataType.DOUBLE).data().asDouble();
        int rows = (int) shape[0];
        int n = (int) shape[1];
        double[] term = new double[sv.length];
        double[] columnMagnitude = new double[sv.length];
        for (int r = 0; r < rows; r++) {
            double sum = 0.0;
            for (int j = 0; j < n; j++) {
                term[r * n + j] = Math.abs(sv[r * n + j] * gv[r * n + j]);
                sum += term[r * n + j];
            }
            for (int j = 0; j < n; j++) columnMagnitude[r * n + j] = Math.abs(sv[r * n + j]) * sum;
        }
        assertArrayEquals(nativeOut.shape(), helperOut[0].shape(), what + ": shape");
        assertEquals(nativeOut.dataType(), helperOut[0].dataType(), what + ": dtype");
        MatmulContractionBound.assertWithin(what, nativeOut, helperOut[0], MatmulContractionBound.boundFromMagnitude(
                Nd4j.createFromArray(columnMagnitude).reshape('c', shape), n,
                MatmulContractionBound.unitRoundoff(type), Nd4j.createFromArray(term).reshape('c', shape)));
    }

    // ───────── softmax / log_softmax forward: MIOpen rows ─────────
    //
    // miopenNormRows (miopenOps.cpp) lists miopen_softmax / miopen_log_softmax (miopenSoftmaxForward_V2 ACCURATE /
    // LOG), so both run on MIOpen whatever the operand holds. A row with a non-finite logit is where a vendor softmax
    // differs from the central softmax policy (kRowSoftmaxBoundedPolicy): that row is a reported vendor difference,
    // never a decline, and every finite row is held to native through the declared delegation bound.

    private static INDArray softmaxForwardOp(String op, boolean helpers, INDArray x, int dim) {
        return withHelpers(helpers, () -> Nd4j.exec(DynamicCustomOp.builder(op).addInputs(x)
                .addIntegerArguments(dim).build())[0].dup());
    }

    static Stream<Arguments> softmaxExceptionalRowCases() {
        return Stream.of(
                Arguments.of("softmax", DataType.FLOAT, Double.POSITIVE_INFINITY),
                Arguments.of("softmax", DataType.FLOAT, Double.NaN),
                Arguments.of("log_softmax", DataType.FLOAT, Double.POSITIVE_INFINITY),
                Arguments.of("softmax", DataType.HALF, Double.POSITIVE_INFINITY),
                Arguments.of("softmax", DataType.BFLOAT16, Double.POSITIVE_INFINITY));
    }

    @ParameterizedTest(name = "{0} {1} runs on MIOpen with an exceptional value ({2}) in one row")
    @MethodSource("softmaxExceptionalRowCases")
    void miopenSoftmaxForwardRunsOnTheVendorRow(String op, DataType type, double exceptionalValue) {
        assumeTrue(miopenCompiledIn(), "this host has no ROCm/MIOpen (HAVE_MIOPEN not declared)");
        String what = op + " " + type + " exceptional=" + exceptionalValue;
        long[] shape = {4, 5};
        int dim = 1;
        INDArray x = input(type, shape);
        x.putScalar(new long[]{2, 0}, exceptionalValue);

        INDArray nativeOut = softmaxForwardOp(op, false, x, dim);
        INDArray[] helperOut = new INDArray[1];
        boolean ran = helperRan(op, () -> helperOut[0] = softmaxForwardOp(op, true, x, dim));
        assertTrue(ran, what + ": no ZLUDA_AMD-engine helper ran " + op + ", which MIOpen lists a forward row for");

        // Rows 0, 1 and 3 are finite: held to native. Row 2 holds the exceptional logit: a reported vendor difference.
        KernelCatalogComparison.assertDelegationMatchesNative(MIOPEN_DELEGATION_DEVICE, op, what + " finite rows",
                nativeOut.getRows(0, 1, 3), helperOut[0].getRows(0, 1, 3));
        System.out.println(what + " exceptional row: native=" + nativeOut.getRow(2) + " MIOpen=" + helperOut[0].getRow(2));
        assertEquals("DERIVED", delegationCensusLocal().get("miopen_delegation_eager " + op),
                what + ": the census does not list the MIOpen " + op + " row");
    }
}
