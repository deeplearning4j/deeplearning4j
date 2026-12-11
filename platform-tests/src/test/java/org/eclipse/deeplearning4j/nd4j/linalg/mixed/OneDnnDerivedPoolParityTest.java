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
import org.junit.jupiter.api.parallel.Isolated;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.impl.layers.convolution.Pooling2D;
import org.nd4j.linalg.api.ops.impl.layers.convolution.Pooling2D.Divisor;
import org.nd4j.linalg.api.ops.impl.layers.convolution.Pooling2DDerivative;
import org.nd4j.linalg.api.ops.impl.layers.convolution.Pooling3D;
import org.nd4j.linalg.api.ops.impl.layers.convolution.Pooling3DDerivative;
import org.nd4j.linalg.api.ops.impl.layers.convolution.config.PaddingMode;
import org.nd4j.linalg.api.ops.impl.layers.convolution.config.Pooling2DConfig;
import org.nd4j.linalg.api.ops.impl.layers.convolution.config.Pooling3DConfig;
import org.nd4j.linalg.factory.Environment;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.nativeblas.NativeOps;
import org.nd4j.nativeblas.NativeOpsHolder;

import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.Map;
import java.util.function.Supplier;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * Parity for the derived oneDNN POOL/1 helpers (ADR-0155 Section 9): maxpool2d(_bp), maxpool3dnew(_bp),
 * avgpool2d(_bp) and avgpool3dnew(_bp) are no longer hand-written PLATFORM_IMPL/PLATFORM_CHECK -- each is a
 * DerivedDelegationHelper registered from the central POOL/1 region and oneDNN's ProgramApiMapping table
 * (platform/mkldnn/poolDerived.cpp). The executor calls the SAME onednnUtils::poolingONEDNN / poolingBpONEDNN
 * primitive helpers the removed hand-written files called, so correctness here is dominated by whether the new
 * wiring (kernelspec::decodeWindowRegion decoding the resolved call) agrees with the old wiring
 * (onednnConvolutionContract decoding the eager invocation directly) -- both ultimately read the same op iArgs,
 * but through two different central decode paths.
 *
 * <p>Every case runs with {@code Environment.allowHelpers(true)} (derived oneDNN path) and {@code false} (generic
 * CPU path) and checks two things:
 * <ul>
 *     <li>admission: native op timing proves the oneDNN helper ran exactly when the derived POOL/1 mapping should
 *     take the call -- {@code poolMappings()} (onednnOps.cpp) loops {@code kernelspec::oneDnnIsaHalfTypes(
 *     {FLOAT32})}: FLOAT32 unconditionally, BFLOAT16/HALF only where this host's effective CPU ISA
 *     computes them ({@link #isaComputes}). DOUBLE is never registered -- oneDNN's CPU pooling implementation
 *     list (oneDNN-3.8.1/src/cpu/cpu_pooling_list.cpp) has no f64 kernel for pooling_forward or
 *     pooling_backward, so a DOUBLE call always falls back to the generic native op, and this class asserts
 *     that decline instead of an admitted run;</li>
 *     <li>values: helper and native agree bit for bit (ADR-0184 decision 5). Max pooling is order-independent;
 *     average pooling's window sum is a reduction, which has no declared special case, so the helper has to
 *     reproduce native's fold order.</li>
 * </ul>
 */
@Isolated("Toggles the process-wide helper switch and op timing")
public class OneDnnDerivedPoolParityTest {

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

    private static float[] seqFloats(int n, float start, float step) {
        float[] out = new float[n];
        for (int i = 0; i < n; i++) out[i] = start + i * step;
        return out;
    }

    /**
     * INT32/INT8/UINT8: the three widths oneDNN's installed CPU pooling implementation list
     * (cpu_pooling_list.cpp) registers forward kernels for beyond f32/bf16/f16 (f8 is excluded --
     * no KernelSpec pool row declares it, so poolMappings()/poolAdmissionRejection never touch it
     * either).
     */
    private static boolean isNewIntPoolType(DataType type) {
        return type == DataType.INT32 || type == DataType.INT8 || type == DataType.UINT8;
    }

    /**
     * Whether {@code op} at {@code type} must be declined by poolAdmissionRejection
     * (onednnPrimitives.cpp) rather than run through the oneDNN helper. DOUBLE: no f64 pooling
     * kernel exists at all (forward or backward). INT32/INT8/UINT8: MAX_POOL forward is admitted
     * (pure comparison, bit-exact at every width dnnl registers); every other combination at
     * these widths declines -- AVG_POOL forward because dnnl rounds its integer division to
     * nearest-even (cpu::q10n::saturate_and_round) while native truncates toward zero, and every
     * backward op because this build's oneDNN has zero backward kernels for these widths at all.
     */
    private static boolean isPoolDeclined(String op, DataType type) {
        if (type == DataType.DOUBLE) return true;
        boolean backward = op.endsWith("_bp");
        boolean max = op.startsWith("maxpool");
        // Pooling ADR 0181 rule 5: float MAX_POOL / MAX_POOL_BP stay native (oneDNN ignores NaN and seeds lowest()).
        if (max && type.isFPType()) return true;
        if (!isNewIntPoolType(type)) return false;
        // INT32 MAX_POOL forward is declined by poolAdmissionRejection; only INT8/UINT8 MAX_POOL forward is admitted.
        if (type == DataType.INT32) return true;
        return backward || !max;
    }

    /**
     * Whether this host's oneDNN computes the 16-bit {@code type} for pooling: the native answer
     * ({@link OneDnnIsa#computes(DataType, OneDnnIsa.TypeCheck)} under DATA_TYPE, the check oneDNN's eager pooling
     * forward and backward apply and the one poolMappings() registers BFLOAT16/HALF with).
     */
    private static boolean isaComputes(DataType type) {
        return OneDnnIsa.computes(type, OneDnnIsa.TypeCheck.DATA_TYPE);
    }

    // ------------------------------------------------------------------------------------------------------------
    // 2D forward
    // ------------------------------------------------------------------------------------------------------------

    static Stream<Arguments> pool2dForwardCases() {
        List<Arguments> out = new ArrayList<>();
        for (boolean nhwc : new boolean[]{false, true}) {
            for (DataType type : new DataType[]{DataType.FLOAT, DataType.DOUBLE, DataType.HALF, DataType.BFLOAT16}) {
                out.add(Arguments.of("maxpool2d", type, nhwc, null));
            }
            for (Divisor divisor : Divisor.values()) {
                out.add(Arguments.of("avgpool2d", DataType.FLOAT, nhwc, divisor));
            }
            out.add(Arguments.of("avgpool2d", DataType.DOUBLE, nhwc, Divisor.EXCLUDE_PADDING));
            out.add(Arguments.of("avgpool2d", DataType.HALF, nhwc, Divisor.EXCLUDE_PADDING));
            out.add(Arguments.of("avgpool2d", DataType.BFLOAT16, nhwc, Divisor.EXCLUDE_PADDING));
            // INT32/INT8/UINT8: maxpool2d is newly admitted (bit-exact, pure comparison);
            // avgpool2d is newly native-capable (avgpool2d.cpp's DECLARE_TYPES widened) but still
            // declined by oneDNN (rounding mismatch) -- see isPoolDeclined.
            for (DataType type : new DataType[]{DataType.INT32, DataType.INT8, DataType.UINT8}) {
                out.add(Arguments.of("maxpool2d", type, nhwc, null));
                out.add(Arguments.of("avgpool2d", type, nhwc, Divisor.EXCLUDE_PADDING));
            }
        }
        return out.stream();
    }

    private static INDArray pool2d(boolean helpers, String op, INDArray x, boolean nhwc, Divisor divisor,
                                    long kH, long kW, long sH, long sW, long pH, long pW, long dH, long dW) {
        return withHelpers(helpers, () -> {
            SameDiff sd = SameDiff.create();
            SDVariable xVar = sd.constant("x", x);
            Pooling2DConfig config = Pooling2DConfig.builder()
                    .kH(kH).kW(kW).sH(sH).sW(sW).pH(pH).pW(pW).dH(dH).dW(dW)
                    .isNHWC(nhwc)
                    .divisor(divisor == null ? Divisor.EXCLUDE_PADDING : divisor)
                    .paddingMode(PaddingMode.VALID)
                    .build();
            SDVariable out = op.equals("maxpool2d") ? sd.cnn().maxPooling2d("out", xVar, config)
                                                     : sd.cnn().avgPooling2d("out", xVar, config);
            return sd.outputSingle(Collections.emptyMap(), "out").dup();
        });
    }

    @ParameterizedTest(name = "op={0} type={1} isNHWC={2} divisor={3}")
    @MethodSource("pool2dForwardCases")
    void pool2dForwardAdmissionAndParity(String op, DataType type, boolean nhwc, Divisor divisor) {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        // poolMappings() (onednnOps.cpp) loops kernelspec::oneDnnIsaHalfTypes({FLOAT32}): FLOAT32
        // unconditionally, BFLOAT16/HALF only where this host's effective CPU ISA computes them. DOUBLE is
        // never registered (see pool2dForwardCases' DOUBLE branch below).
        if (type == DataType.HALF || type == DataType.BFLOAT16)
            assumeTrue(isaComputes(type), "needs the host ISA that computes " + type + " for oneDNN pooling");

        long bS = 1, iC = 2, iH = 5, iW = 6;
        long kH = 2, kW = 3, sH = 2, sW = 1, pH = 1, pW = 1, dH = 2, dW = 1;

        INDArray x = Nd4j.create(seqFloats((int) (bS * iC * iH * iW), -1f, 0.043f),
                nhwc ? new long[]{bS, iH, iW, iC} : new long[]{bS, iC, iH, iW}).castTo(type);

        INDArray[] box = new INDArray[2];
        boolean ran = helperRan(op, () -> box[0] = pool2d(true, op, x, nhwc, divisor, kH, kW, sH, sW, pH, pW, dH, dW).dup());
        box[1] = pool2d(false, op, x, nhwc, divisor, kH, kW, sH, sW, pH, pW, dH, dW);

        if (isPoolDeclined(op, type)) {
            // DOUBLE: no f64 pooling kernel exists at all. INT32/INT8/UINT8 avgpool2d: dnnl's integer
            // average rounds to nearest-even, native truncates toward zero -- a measured mismatch, not a
            // build failure, so poolAdmissionRejection declines it; an admitted run here would mean the
            // decline regressed. See isPoolDeclined's javadoc.
            assertFalse(ran, "derived oneDNN " + op + " must decline " + type
                    + ", not build a primitive_desc for a combination it cannot match bit-exact with native");
        } else {
            // FLOAT32 is admitted unconditionally; HALF/BFLOAT16 are admitted once the ISA gate above
            // passed; INT32/INT8/UINT8 maxpool2d is admitted unconditionally (pure comparison, exact at
            // every width dnnl registers). A native fallback here (ran == false) is a real coverage
            // regression, not an expected decline.
            assertTrue(ran, "derived oneDNN " + op + " helper should have run for an admitted " + type
                    + " call (a native fallback is a test failure)");
        }
        KernelCatalogComparison.assertBitExact(
                op + " isNHWC=" + nhwc + " type=" + type + " divisor=" + divisor, box[1], box[0]);
    }

    // ------------------------------------------------------------------------------------------------------------
    // 3D forward
    // ------------------------------------------------------------------------------------------------------------

    static Stream<Arguments> pool3dForwardCases() {
        List<Arguments> out = new ArrayList<>();
        out.add(Arguments.of("maxpool3dnew", DataType.FLOAT));
        out.add(Arguments.of("maxpool3dnew", DataType.DOUBLE));
        out.add(Arguments.of("maxpool3dnew", DataType.HALF));
        out.add(Arguments.of("maxpool3dnew", DataType.BFLOAT16));
        out.add(Arguments.of("avgpool3dnew", DataType.FLOAT));
        out.add(Arguments.of("avgpool3dnew", DataType.DOUBLE));
        out.add(Arguments.of("avgpool3dnew", DataType.HALF));
        out.add(Arguments.of("avgpool3dnew", DataType.BFLOAT16));
        // INT32/INT8/UINT8: maxpool3dnew is newly admitted (bit-exact); avgpool3dnew is newly
        // native-capable but still declined by oneDNN -- see isPoolDeclined.
        for (DataType type : new DataType[]{DataType.INT32, DataType.INT8, DataType.UINT8}) {
            out.add(Arguments.of("maxpool3dnew", type));
            out.add(Arguments.of("avgpool3dnew", type));
        }
        return out.stream();
    }

    private static INDArray pool3d(boolean helpers, String op, INDArray x,
                                    long kD, long kH, long kW, long sD, long sH, long sW,
                                    long pD, long pH, long pW, long dD, long dH, long dW) {
        return withHelpers(helpers, () -> {
            SameDiff sd = SameDiff.create();
            SDVariable xVar = sd.constant("x", x);
            Pooling3DConfig config = Pooling3DConfig.builder()
                    .kD(kD).kH(kH).kW(kW).sD(sD).sH(sH).sW(sW).pD(pD).pH(pH).pW(pW).dD(dD).dH(dH).dW(dW)
                    .isNCDHW(true)
                    .build();
            SDVariable out = op.equals("maxpool3dnew") ? sd.cnn().maxPooling3d("out", xVar, config)
                                                        : sd.cnn().avgPooling3d("out", xVar, config);
            return sd.outputSingle(Collections.emptyMap(), "out").dup();
        });
    }

    @ParameterizedTest(name = "op={0} type={1}")
    @MethodSource("pool3dForwardCases")
    void pool3dForwardAdmissionAndParity(String op, DataType type) {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        if (type == DataType.HALF || type == DataType.BFLOAT16)
            assumeTrue(isaComputes(type), "needs the host ISA that computes " + type + " for oneDNN pooling");

        long bS = 1, iC = 2, iD = 4, iH = 5, iW = 6;
        long kD = 2, kH = 2, kW = 3, sD = 1, sH = 2, sW = 1, pD = 0, pH = 1, pW = 1, dD = 1, dH = 1, dW = 1;

        INDArray x = Nd4j.create(seqFloats((int) (bS * iC * iD * iH * iW), -1f, 0.021f),
                new long[]{bS, iC, iD, iH, iW}).castTo(type);

        INDArray[] box = new INDArray[2];
        boolean ran = helperRan(op, () -> box[0] = pool3d(true, op, x, kD, kH, kW, sD, sH, sW, pD, pH, pW, dD, dH, dW).dup());
        box[1] = pool3d(false, op, x, kD, kH, kW, sD, sH, sW, pD, pH, pW, dD, dH, dW);

        if (isPoolDeclined(op, type)) {
            assertFalse(ran, "derived oneDNN " + op + " must decline " + type
                    + ", not build a primitive_desc for a combination it cannot match bit-exact with native");
        } else {
            assertTrue(ran, "derived oneDNN " + op + " helper should have run for an admitted " + type
                    + " call (a native fallback is a test failure)");
        }
        KernelCatalogComparison.assertBitExact(op + " type=" + type, box[1], box[0]);
    }

    // ------------------------------------------------------------------------------------------------------------
    // 2D backward (gradient w.r.t. the pooled input, through SameDiff autodiff -> maxpool2d_bp / avgpool2d_bp)
    // ------------------------------------------------------------------------------------------------------------

    static Stream<Arguments> pool2dBackwardCases() {
        List<Arguments> out = new ArrayList<>();
        for (DataType type : new DataType[]{DataType.FLOAT, DataType.DOUBLE, DataType.HALF, DataType.BFLOAT16,
                DataType.INT32, DataType.INT8, DataType.UINT8}) {
            out.add(Arguments.of("maxpool2d_bp", "maxpool2d", type));
            out.add(Arguments.of("avgpool2d_bp", "avgpool2d", type));
        }
        return out.stream();
    }

    private static INDArray pool2dGrad(boolean helpers, String fwdOp, INDArray x) {
        return withHelpers(helpers, () -> {
            Pooling2DConfig config = Pooling2DConfig.builder()
                    .kH(2).kW(2).sH(1).sW(1).pH(0).pW(0).dH(1).dW(1)
                    .isNHWC(false)
                    .divisor(Divisor.EXCLUDE_PADDING)
                    .paddingMode(PaddingMode.VALID)
                    .type(fwdOp.equals("maxpool2d") ? Pooling2D.Pooling2DType.MAX : Pooling2D.Pooling2DType.AVG)
                    .build();
            if (x.dataType().isIntType()) {
                INDArray gradO = Nd4j.ones(x.dataType(), 1, 2, 3, 3);
                return Nd4j.exec(new Pooling2DDerivative(x, gradO, null, config))[0].dup();
            }
            SameDiff sd = SameDiff.create();
            SDVariable xVar = sd.var("x", x);
            SDVariable out = fwdOp.equals("maxpool2d") ? sd.cnn().maxPooling2d("out", xVar, config)
                                                        : sd.cnn().avgPooling2d("out", xVar, config);
            sd.setLossVariables(sd.sum("loss", sd.math().square(out)).name());
            Map<String, INDArray> grads = sd.calculateGradients(Collections.emptyMap(), "x");
            return grads.get("x").dup();
        });
    }

    @ParameterizedTest(name = "op={0} type={2}")
    @MethodSource("pool2dBackwardCases")
    void pool2dBackwardAdmissionAndParity(String bpOp, String fwdOp, DataType type) {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        if (type == DataType.HALF || type == DataType.BFLOAT16)
            assumeTrue(isaComputes(type), "needs the host ISA that computes " + type + " for oneDNN pooling");

        INDArray x = Nd4j.create(seqFloats(1 * 2 * 4 * 4, -1f, 0.051f), new long[]{1, 2, 4, 4}).castTo(type);

        INDArray[] box = new INDArray[2];
        boolean ran = helperRan(bpOp, () -> box[0] = pool2dGrad(true, fwdOp, x));
        box[1] = pool2dGrad(false, fwdOp, x);

        if (isPoolDeclined(bpOp, type)) {
            // DOUBLE: no f64 kernel at all. INT32/INT8/UINT8: this build's oneDNN has zero backward
            // pooling kernels for these widths regardless of max/avg (ref_pooling_bwd_t::pd_t::init
            // requires f32/bf16/f16) -- see isPoolDeclined's javadoc.
            assertFalse(ran, "derived oneDNN " + bpOp + " must decline " + type
                    + ", not build a backward primitive_desc dnnl's CPU implementation list cannot satisfy");
        } else {
            assertTrue(ran, "derived oneDNN " + bpOp + " helper should have run for an admitted " + type
                    + " call (a native fallback is a test failure)");
        }
        KernelCatalogComparison.assertBitExact(bpOp + " type=" + type, box[1], box[0]);
    }

    // ------------------------------------------------------------------------------------------------------------
    // 3D backward (gradient w.r.t. the pooled input, through SameDiff autodiff -> maxpool3dnew_bp /
    // avgpool3dnew_bp) -- no admission test previously existed at this rank; added alongside the
    // INT32/INT8/UINT8 widening so fwd/bwd x 2D/3D x max/avg is covered for every dtype.
    // ------------------------------------------------------------------------------------------------------------

    static Stream<Arguments> pool3dBackwardCases() {
        List<Arguments> out = new ArrayList<>();
        for (DataType type : new DataType[]{DataType.FLOAT, DataType.DOUBLE, DataType.HALF, DataType.BFLOAT16,
                DataType.INT32, DataType.INT8, DataType.UINT8}) {
            out.add(Arguments.of("maxpool3dnew_bp", "maxpool3dnew", type));
            out.add(Arguments.of("avgpool3dnew_bp", "avgpool3dnew", type));
        }
        return out.stream();
    }

    private static INDArray pool3dGrad(boolean helpers, String fwdOp, INDArray x) {
        return withHelpers(helpers, () -> {
            Pooling3DConfig config = Pooling3DConfig.builder()
                    .kD(1).kH(2).kW(2).sD(1).sH(1).sW(1).pD(0).pH(0).pW(0).dD(1).dH(1).dW(1)
                    .isNCDHW(true)
                    .build();
            if (x.dataType().isIntType()) {
                INDArray gradO = Nd4j.ones(x.dataType(), 1, 2, 2, 3, 3);
                Pooling3D.Pooling3DType kind = fwdOp.equals("maxpool3dnew")
                        ? Pooling3D.Pooling3DType.MAX : Pooling3D.Pooling3DType.AVG;
                return Nd4j.exec(Pooling3DDerivative.derivativeBuilder()
                        .inputArrays(new INDArray[]{x, gradO})
                        .pooling3DConfig(config)
                        .type(kind)
                        .build())[0].dup();
            }
            SameDiff sd = SameDiff.create();
            SDVariable xVar = sd.var("x", x);
            SDVariable out = fwdOp.equals("maxpool3dnew") ? sd.cnn().maxPooling3d("out", xVar, config)
                                                           : sd.cnn().avgPooling3d("out", xVar, config);
            sd.setLossVariables(sd.sum("loss", sd.math().square(out)).name());
            Map<String, INDArray> grads = sd.calculateGradients(Collections.emptyMap(), "x");
            return grads.get("x").dup();
        });
    }

    @ParameterizedTest(name = "op={0} type={2}")
    @MethodSource("pool3dBackwardCases")
    void pool3dBackwardAdmissionAndParity(String bpOp, String fwdOp, DataType type) {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        if (type == DataType.HALF || type == DataType.BFLOAT16)
            assumeTrue(isaComputes(type), "needs the host ISA that computes " + type + " for oneDNN pooling");

        INDArray x = Nd4j.create(seqFloats(1 * 2 * 2 * 4 * 4, -1f, 0.051f), new long[]{1, 2, 2, 4, 4}).castTo(type);

        INDArray[] box = new INDArray[2];
        boolean ran = helperRan(bpOp, () -> box[0] = pool3dGrad(true, fwdOp, x));
        box[1] = pool3dGrad(false, fwdOp, x);

        if (isPoolDeclined(bpOp, type)) {
            assertFalse(ran, "derived oneDNN " + bpOp + " must decline " + type
                    + ", not build a backward primitive_desc dnnl's CPU implementation list cannot satisfy");
        } else {
            assertTrue(ran, "derived oneDNN " + bpOp + " helper should have run for an admitted " + type
                    + " call (a native fallback is a test failure)");
        }
        KernelCatalogComparison.assertBitExact(bpOp + " type=" + type, box[1], box[0]);
    }
}
