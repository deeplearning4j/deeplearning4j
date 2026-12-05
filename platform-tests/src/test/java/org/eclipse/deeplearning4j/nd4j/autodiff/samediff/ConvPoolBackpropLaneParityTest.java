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

package org.eclipse.deeplearning4j.nd4j.autodiff.samediff;

import com.google.gson.JsonElement;
import com.google.gson.JsonObject;
import com.google.gson.JsonParser;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.VariableType;
import org.nd4j.autodiff.samediff.diagnostics.DspDiagnostics;
import org.nd4j.autodiff.samediff.execution.DspHandle;
import org.nd4j.autodiff.samediff.execution.GraphExecutionMode;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.executioner.OpExecutioner;
import org.nd4j.linalg.api.ops.impl.layers.convolution.AdaptiveMaxPooling2DBpBp;
import org.nd4j.linalg.api.ops.impl.layers.convolution.AvgPooling2D;
import org.nd4j.linalg.api.ops.impl.layers.convolution.AvgPooling3D;
import org.nd4j.linalg.api.ops.impl.layers.convolution.Col2Im;
import org.nd4j.linalg.api.ops.impl.layers.convolution.Col2ImBp;
import org.nd4j.linalg.api.ops.impl.layers.convolution.Im2col;
import org.nd4j.linalg.api.ops.impl.layers.convolution.MaxPoolWithArgmax;
import org.nd4j.linalg.api.ops.impl.layers.convolution.Conv1D;
import org.nd4j.linalg.api.ops.impl.layers.convolution.Conv1DDerivative;
import org.nd4j.linalg.api.ops.impl.layers.convolution.Conv2D;
import org.nd4j.linalg.api.ops.impl.layers.convolution.Conv2DDerivative;
import org.nd4j.linalg.api.ops.impl.layers.convolution.Conv3D;
import org.nd4j.linalg.api.ops.impl.layers.convolution.Conv3DDerivative;
import org.nd4j.linalg.api.ops.impl.layers.convolution.DeConv2D;
import org.nd4j.linalg.api.ops.impl.layers.convolution.DeConv2DDerivative;
import org.nd4j.linalg.api.ops.impl.layers.convolution.DepthwiseConv2D;
import org.nd4j.linalg.api.ops.impl.layers.convolution.DepthwiseConv2DBp;
import org.nd4j.linalg.api.ops.impl.layers.convolution.MaxPooling2D;
import org.nd4j.linalg.api.ops.impl.layers.convolution.MaxPooling3D;
import org.nd4j.linalg.api.ops.impl.layers.convolution.Pooling2D;
import org.nd4j.linalg.api.ops.impl.layers.convolution.Pooling2DDerivative;
import org.nd4j.linalg.api.ops.impl.layers.convolution.Pooling3D;
import org.nd4j.linalg.api.ops.impl.layers.convolution.Pooling3DDerivative;
import org.nd4j.linalg.api.ops.impl.layers.convolution.SConv2D;
import org.nd4j.linalg.api.ops.impl.layers.convolution.SConv2DDerivative;
import org.nd4j.linalg.api.ops.impl.layers.convolution.config.Conv1DConfig;
import org.nd4j.linalg.api.ops.impl.layers.convolution.config.Conv2DConfig;
import org.nd4j.linalg.api.ops.impl.layers.convolution.config.Conv3DConfig;
import org.nd4j.linalg.api.ops.impl.layers.convolution.config.DeConv2DConfig;
import org.nd4j.linalg.api.ops.impl.layers.convolution.config.PaddingMode;
import org.nd4j.linalg.api.ops.impl.layers.convolution.config.Pooling2DConfig;
import org.nd4j.linalg.api.ops.impl.layers.convolution.config.Pooling3DConfig;
import org.nd4j.linalg.factory.Environment;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.ops.transforms.Transforms;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Map;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;
import java.util.concurrent.TimeUnit;
import java.util.function.Function;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * Lane parity for the convolution/pooling forward + backprop ops with a central
 * KernelSpec identity: conv1d, conv2d,
 * conv3dnew, deconv2d, depthwise_conv2d, sconv2d, avgpool2d, maxpool2d, and the maxpool3dnew /
 * avgpool3dnew pooling3d family, together with their {@code _bp} counterparts.
 *
 * <p>Every case compares a lane's output, taken from a call the pinned lane provably executed
 * ({@link DspPlanCompilation#executeUntilLaneExecuted}), against a helpers-off, DSP-off native
 * reference. Pooling, im2col and col2im are window/data-movement programs that reproduce native's
 * own scan order, so they compare raw bits ({@link #assertRawBitEqual}). The GEMM-based ops
 * (conv/deconv/depthwise/sconv and their backprops) are ADR-0141 CONTRACT rows -- native's vendor
 * GEMM and a lane's tap loop sum the same products in different valid orders -- so they are held
 * to {@link MatmulContractionBound} ({@link ContractionReference}).
 *
 * <p>Vulkan is exercised whenever that backend is the active executioner (assumption named
 * "Vulkan"). Triton is forced via {@link GraphExecutionMode#TRITON} and every segment is asserted
 * to have been compiled by Triton (assumption named "Triton" when CUDA/Triton is
 * unavailable). Most ops above attempt the real Triton convolution emitter in
 * {@code TritonIRBuilder_module.cpp}'s {@code buildSectionedModule}/{@code dispatchExtraConv}
 * (admitted via {@code kernelspec::ConvolutionContract}); {@code maxpool2d_bp} and {@code
 * maxpool3dnew_bp} specifically are admitted through a dedicated two-pass prepass/gather split --
 * pass 1 scans gradOutput's own grid and records each window's argmax tap into a plan-owned
 * scratch buffer, pass 2 scans gradInput's own grid and gathers -- reproducing native's
 * first-wins/NaN-never-wins tie-break and native's own accumulation order for overlapping windows
 * bit-exactly (see {@code TritonIRModule::poolArgmaxTwoPhase}/{@code poolArgmaxPhases} and
 * {@code emitMaxPoolBackwardArgmaxPrepass}/{@code emitMaxPoolBackward} in
 * {@code TritonConvolutionProgram.cpp}); see the "overlap" sections below. Any op this lane
 * declines is skipped on Triton with an assumption naming the backend and the reason -- a lane
 * absent from a backend is always skipped with an assumption naming the backend, never silently
 * passed.
 *
 * <p>CPU-MLIR has no CONVOLUTION-category consumer at all (confirmed by exhaustive search of
 * {@code libnd4j/include/graph/cpu}: only the MLX and OpenVINO lanes list
 * {@code KernelCategory::CONVOLUTION}, and both bridge straight back to the native op rather than
 * emitting a dedicated kernel; the actual {@code CpuIRBuilder} MLIR lane has no match at all).
 * Every op below is therefore skipped on CPU-MLIR too, reporting that honestly rather than
 * fabricating coverage. Vulkan's coverage of every op here, maxpool3dnew/avgpool3dnew(+bp)
 * included, is the central registry verdict for the op's row ({@link #runVulkanPinned}); see
 * the rank/format/dilation sweep sections below.
 *
 * <p>Padding-mode coverage uses {@link PaddingMode#VALID}, {@link PaddingMode#SAME} and
 * {@link PaddingMode#CAUSAL} where the op exposes them meaningfully (CAUSAL is exercised on
 * conv1d: {@code ConvolutionUtils::calcOutDimConv}/{@code calcPadding2D} in
 * {@code convolutions.h} implement a real causal branch -- {@code pH = (kH-1)*dH} entirely
 * pre-padded -- reached by conv1d forwarding its raw {@code paddingMode} iArg straight into the
 * conv2d delegate it reshapes through). {@code DeConv2DConfig} has no explicit output-adjustment
 * (aH/aW) field, so "deconv output padding" below is exercised via the only output-shape knob the
 * op actually exposes: its explicit {@code pH}/{@code pW} under VALID vs the auto-computed
 * padding under SAME.
 */
class ConvPoolBackpropLaneParityTest {

    // Column program regression: overlap cancellation exposes reversed folds.
    private static Stream<Object[]> columnProgramCases() {
        return Stream.of(DataType.HALF, DataType.BFLOAT16, DataType.FLOAT, DataType.DOUBLE)
                .flatMap(dtype -> Stream.of(false, true).flatMap(reverse -> Stream.of(1, 2)
                .flatMap(dilation -> Stream.of(1, 2).flatMap(stride -> Stream.of(false, true)
                .map(fortran -> new Object[]{dtype, reverse, dilation, stride, fortran})))));
    }

    private static SDVariable[] columnProgramOutputs(SameDiff sd, DataType dtype, boolean reverse,
                                                     int dilation, int stride, boolean fortran) {
        long imageH = 5, imageW = 7, kernelH = 3, kernelW = 2;
        long outH = (imageH + 2 - (kernelH - 1) * dilation - 1) / stride + 1;
        long outW = (imageW + 2 - (kernelW - 1) * dilation - 1) / stride + 1;
        long[] shape = reverse ? new long[]{1, 2, kernelH, kernelW, outH, outW}
                : new long[]{1, 2, imageH, imageW};
        int length = 1;
        for (long extent : shape) length *= extent;
        double large = dtype == DataType.HALF ? 8192.0 : dtype == DataType.DOUBLE
                ? 9007199254740992.0 : 16777216.0;
        double[] values = new double[length];
        for (int i = 0; i < length; ++i) {
            switch (i % 4) {
                case 0: values[i] = large; break;
                case 1: values[i] = 1.0; break;
                case 2: values[i] = -large; break;
                default: values[i] = -0.0;
            }
        }
        INDArray data = Nd4j.createFromArray(values).reshape(shape).castTo(dtype);
        if (fortran) data = data.dup('f');
        SDVariable input = sd.var("column_input", data);
        Conv2DConfig config = Conv2DConfig.builder()
                // Col2Im carries destination image extents in kH / kW.
                .kH(reverse ? imageH : kernelH).kW(reverse ? imageW : kernelW)
                .sH(stride).sW(stride).pH(1).pW(1).dH(dilation).dW(dilation)
                .paddingMode(PaddingMode.VALID).build();
        SDVariable output = reverse ? new Col2Im(sd, input, config).outputVariable()
                : new Im2col(sd, input, config).outputVariable();
        return new SDVariable[]{output};
    }

    @ParameterizedTest(name = "column Vulkan dtype={0}, reverse={1}, dil={2}, stride={3}, F={4}")
    @MethodSource("columnProgramCases")
    void columnProgramVulkanMatchesNative(DataType dtype, boolean reverse, int dilation,
                                          int stride, boolean fortran) {
        assumeTrue(isVulkanBackend(), "Vulkan backend required");
        Function<SameDiff, SDVariable[]> build = sd -> columnProgramOutputs(sd, dtype, reverse,
                dilation, stride, fortran);
        compareAll(nativeEager(build), runVulkanPinned(build, reverse ? "col2im" : "im2col"),
                "central column program Vulkan");
    }

    @ParameterizedTest(name = "column Triton dtype={0}, reverse={1}, dil={2}, stride={3}, F={4}")
    @MethodSource("columnProgramCases")
    void columnProgramTritonMatchesNative(DataType dtype, boolean reverse, int dilation,
                                          int stride, boolean fortran) {
        assumeTrue(tritonAvailable(), "Triton backend required");
        Function<SameDiff, SDVariable[]> build = sd -> columnProgramOutputs(sd, dtype, reverse,
                dilation, stride, fortran);
        compareAll(nativeEager(build), runTriton(build, reverse ? "col2im" : "im2col"),
                "central column program Triton");
    }

    // ---------------------------------------------------------------------- shared dtype axis

    private static Stream<DataType> dtypes() {
        return Stream.of(DataType.DOUBLE, DataType.FLOAT);
    }

    /** Native's maxpool_bp dtype mask (HALF/BFLOAT16/FLOAT/DOUBLE) -- wider than the shared
     *  {@link #dtypes()} axis above, which the other ops in this file do not need widened. */
    private static Stream<DataType> maxpoolBpDtypes() {
        return Stream.of(DataType.HALF, DataType.BFLOAT16, DataType.FLOAT, DataType.DOUBLE);
    }

    // ---------------------------------------------------------------------- deterministic data

    /** Deterministic, all-same-sign filler: avoids RNG while still varying per element. */
    private static INDArray randomish(DataType dtype, long[] shape, float base) {
        long n = 1;
        for (long d : shape) n *= d;
        float[] data = new float[(int) n];
        for (int i = 0; i < n; i++) {
            data[i] = base + i * 0.37f - (i % 3) * 0.11f;
        }
        return Nd4j.createFromArray(data).reshape(shape).castTo(dtype);
    }

    /** Standard VALID-mode output spatial dimension (no padding, dilation-aware). */
    private static long validOutDim(long in, long k, long s, long d) {
        long effK = (k - 1) * d + 1;
        return (in - effK) / s + 1;
    }

    /** Standard SAME-mode output spatial dimension (TF semantics: ceil(in / stride)). */
    private static long sameOutDim(long in, long s) {
        return (in + s - 1) / s;
    }

    /** Transposed-conv (deconv) VALID-mode output spatial dimension. */
    private static long deconvOutDim(long in, long k, long s, long d, long p) {
        long effK = (k - 1) * d + 1;
        return (in - 1) * s - 2 * p + effK;
    }

    // ---------------------------------------------------------------------- lane detection

    private static boolean isVulkanBackend() {
        return Nd4j.getExecutioner().type() == OpExecutioner.ExecutionerType.VULKAN;
    }

    private static boolean tritonAvailable() {
        // Triton is multi-backend (CPU builds run with -Dlibnd4j.triton=ON too); coupling this to
        // Nd4j.backends().isCudaAvailable() wrongly skips every Triton row on CPU-only builds.
        // LaneUnderTest.TRITON owns the gate (isTritonAvailable() plus the live "triton" coverage
        // cells, which the Vulkan backend's alias of that probe does not register) and whether it executes here
        // (LaneUnderTest#executionRefusal: a compiled-in, available catalog backend).
        return LaneUnderTest.TRITON.executable();
    }

    // W2 vendor-window parity: same shared builders as the GPU/native tests.
    private static INDArray[] runOneDnnWindowPinned(Function<SameDiff, SDVariable[]> build) {
        boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        boolean previousHelpers = Nd4j.getEnvironment().helpersAllowed();
        InferenceSession.setDynamicShapePlanEnabled(true);
        Nd4j.getEnvironment().allowHelpers(false);
        try (SameDiff sd = SameDiff.create()) {
            SDVariable[] outs = build.apply(sd);
            sd.setDspNativeAutoCompileEnabled(true);
            sd.setGraphExecutionMode(GraphExecutionMode.ONEDNN);
            INDArray[] result = null;
            for (int replay = 0; replay < 3; ++replay) {
                result = fetch(outs, sd.output(Map.of(), names(outs)));
            }
            int compiledWindows = 0;
            DspHandle handle = sd.dsp();
            for (int s = 0; s < handle.numSegments(); ++s) {
                JsonObject audit = new JsonParser().parse(handle.segmentCompilationAudit(s)).getAsJsonObject();
                assertTrue(audit.get("compiledByBackend").getAsString().contains("OneDNN"), audit.toString());
                for (JsonElement item : audit.getAsJsonArray("operations")) {
                    JsonObject op = item.getAsJsonObject();
                    assertTrue(op.get("wasCompiled").getAsBoolean(), op.toString());
                    assertFalse(op.get("isNativeHandled").getAsBoolean(), op.toString());
                    ++compiledWindows;
                }
            }
            assertTrue(compiledWindows > 0, "Native supply is not oneDNN window compilation");
            return result;
        } finally {
            Nd4j.getEnvironment().allowHelpers(previousHelpers);
            InferenceSession.setDynamicShapePlanEnabled(previousDsp);
        }
    }

    private static void compareOneDnnContraction(Function<SameDiff, SDVariable[]> build) {
        // A vendor convolution chooses its own dot-product tree: ADR-0141's declared contraction bound is the
        // one special case, the same one every other GEMM-based op in this file is held to.
        compareAll(nativeContraction(build), runOneDnnWindowPinned(build), "central oneDNN window contraction");
    }

    @Test
    void oneDnnWindowForwardAndBackpropSharedContracts() {
        assumeTrue(!Nd4j.backends().isCudaAvailable());
        assumeTrue(Environment.buildInfoDeclares(Nd4j.getBackend().buildInfo(), "HAVE_ONEDNN"));
        for (boolean nchw : new boolean[]{true, false}) {
            for (PaddingMode mode : new PaddingMode[]{PaddingMode.VALID, PaddingMode.SAME}) {
                compareOneDnnContraction(sd -> conv2dOutputs(sd, DataType.FLOAT, nchw, mode, 1));
            }
            compareOneDnnContraction(sd -> conv2dBpOutputs(sd, DataType.FLOAT, nchw, 1));
        }
        compareOneDnnContraction(sd -> conv1dOutputs(sd, DataType.FLOAT, true, PaddingMode.VALID, 1));
        compareOneDnnContraction(sd -> conv1dBpOutputs(sd, DataType.FLOAT, true, 1));
        compareOneDnnContraction(sd -> conv3dOutputs(sd, DataType.FLOAT));
        compareOneDnnContraction(sd -> conv3dBpOutputs(sd, DataType.FLOAT));
        compareOneDnnContraction(sd -> depthwiseOutputs(sd, DataType.FLOAT));
        compareOneDnnContraction(sd -> depthwiseBpOutputs(sd, DataType.FLOAT));
        compareOneDnnContraction(sd -> deconv2dOutputs(sd, DataType.FLOAT, false, 0));
        compareOneDnnContraction(sd -> deconv2dBpOutputs(sd, DataType.FLOAT, 0));
        // The floating max-pool forward has no oneDNN row (INC-513fe7ccf87b: a FLOAT32 window keeps its first NaN's own
        // bits and every floating window its earlier tap's zero sign, which the library's MaxPool cannot return over
        // overlapping windows); oneDnnMaxPoolNanPayloadAndSignedZero covers the max rows that exist.
        compareAll(nativeEager(sd -> maxpool2dBpOutputs(sd, DataType.FLOAT)),
                runOneDnnWindowPinned(sd -> maxpool2dBpOutputs(sd, DataType.FLOAT)), "oneDNN max-window gradient NaN/tie");
        // Pooling is not a contraction: there is no legal dot-product tree to choose, so the avg windows are held
        // to raw bits like the max windows above (kWindowPoolAssociationPolicy, ascending taps, one rounding).
        for (Pooling2D.Divisor divisor : new Pooling2D.Divisor[]{Pooling2D.Divisor.INCLUDE_PADDING,
                Pooling2D.Divisor.EXCLUDE_PADDING}) {
            compareAll(nativeEager(sd -> avgpool2dOutputs(sd, DataType.FLOAT, divisor)),
                    runOneDnnWindowPinned(sd -> avgpool2dOutputs(sd, DataType.FLOAT, divisor)),
                    "oneDNN avg-window divisor=" + divisor);
            compareAll(nativeEager(sd -> avgpool2dBpOutputs(sd, DataType.FLOAT, divisor)),
                    runOneDnnWindowPinned(sd -> avgpool2dBpOutputs(sd, DataType.FLOAT, divisor)),
                    "oneDNN avg-window gradient divisor=" + divisor);
        }
        // HALF/BFLOAT16 pool BP: registered on every ISA, because the backward stages its operands to f32 with the
        // framework's own casts and folds in native's ascending f32 order (onednnPrimitives.cpp buildPoolBackward).
        for (DataType dtype : new DataType[]{DataType.HALF, DataType.BFLOAT16}) {
            compareAll(nativeEager(sd -> maxpool2dBpOutputs(sd, dtype)),
                    runOneDnnWindowPinned(sd -> maxpool2dBpOutputs(sd, dtype)), "oneDNN max-window gradient " + dtype);
            for (Pooling2D.Divisor divisor : new Pooling2D.Divisor[]{Pooling2D.Divisor.INCLUDE_PADDING,
                    Pooling2D.Divisor.EXCLUDE_PADDING}) {
                compareAll(nativeEager(sd -> avgpool2dBpOutputs(sd, dtype, divisor)),
                        runOneDnnWindowPinned(sd -> avgpool2dBpOutputs(sd, dtype, divisor)),
                        "oneDNN avg-window gradient " + dtype + " divisor=" + divisor);
            }
        }
        // WindowInvocation.h's describeWindowInvocation left ConvolutionContract::bindings at its
        // all-forward defaults for every pooling row (describeConvolutionContract never writes
        // bindings), so RowDispatch.cpp's "extended_roles" projection published all-(-1) for a _BP
        // row too and WindowRegion::forwardOnly() read it as forward-only -- maxpool2d_bp/
        // avgpool2d_bp above already exercise that fix; maxpool3dnew_bp/avgpool3dnew_bp (same
        // MAX_POOL_BP/AVG_POOL_BP expansions, rank 3) had no oneDNN-pinned coverage at all.
        compareAll(nativeEager(sd -> maxpool3dOverlapBpOutputs(sd, DataType.FLOAT)),
                runOneDnnWindowPinned(sd -> maxpool3dOverlapBpOutputs(sd, DataType.FLOAT)),
                "oneDNN maxpool3dnew_bp overlap/tie/NaN gradient");
        compareAll(nativeEager(sd -> avgpool3dPaddedBpOutputs(sd, DataType.FLOAT)),
                runOneDnnWindowPinned(sd -> avgpool3dPaddedBpOutputs(sd, DataType.FLOAT)),
                "oneDNN avgpool3dnew_bp padded-border gradient");
    }

    // ---------------------------------------------------------------------- execution + compare

    private static String[] names(SDVariable[] vars) {
        String[] n = new String[vars.length];
        for (int i = 0; i < vars.length; i++) n[i] = vars[i].name();
        return n;
    }

    private static INDArray[] fetch(SDVariable[] outs, Map<String, INDArray> out) {
        INDArray[] result = new INDArray[outs.length];
        for (int i = 0; i < outs.length; i++) result[i] = out.get(outs[i].name()).dup();
        return result;
    }

    /** Pure native reference: DSP off, platform helpers off -- the native op body only. */
    private static INDArray[] nativeEager(Function<SameDiff, SDVariable[]> build) {
        boolean dspWasEnabled = InferenceSession.isDynamicShapePlanEnabled();
        Environment env = Nd4j.getEnvironment();
        boolean helpersWereAllowed = env.helpersAllowed();
        InferenceSession.setDynamicShapePlanEnabled(false);
        env.allowHelpers(false);
        try (SameDiff sd = SameDiff.create()) {
            SDVariable[] outs = build.apply(sd);
            Map<String, INDArray> out = sd.output(Map.of(), names(outs));
            return fetch(outs, out);
        } finally {
            env.allowHelpers(helpersWereAllowed);
            InferenceSession.setDynamicShapePlanEnabled(dspWasEnabled);
        }
    }

    /** Forced-Vulkan execution held to the central registry's Vulkan coverage verdict for the
     *  graph's op under test (the producer of its first output) at that output's dtype: an EMIT row
     *  must actually have compiled on Vulkan (same proof idiom as {@link #runTriton}); any other
     *  verdict is held to {@link LaneUnderTest#assertCoverageVerdict} on the plan as VULKAN mode
     *  compiled it. Every Vulkan-labeled row in this file routes through here rather than through
     *  AUTO mode, because AUTO never pins or proves the Vulkan lane -- it would only happen to land
     *  there because Vulkan is the sole backend active in that JVM. */
    private static INDArray[] runVulkanPinned(Function<SameDiff, SDVariable[]> build, String opLabel) {
        try (SameDiff sd = SameDiff.create()) {
            SDVariable[] outs = build.apply(sd);
            sd.setGraphExecutionMode(GraphExecutionMode.VULKAN);
            LaneUnderTest lane = LaneUnderTest.VULKAN;
            String opName = sd.getVariableOutputOp(outs[0].name()).opName();
            DataType probe = outs[0].dataType();
            // The cell of the call the graph makes (a deconv2d_bp / sconv2d_bp with its bias is its own census call).
            String verdict = lane.callVerdict(sd, opName, probe);
            if ("CENTRAL_TYPED_ADMISSION".equals(verdict)) return runPinnedLane(sd, outs, lane, opLabel);
            Map<String, INDArray> out = null;
            for (int run = 0; run < 3; run++) out = sd.output(Map.of(), names(outs));
            lane.assertCoverageVerdict(sd.dsp(), opName, verdict, null, new ArrayList<>(),
                    DspDiagnostics.getJsonReport(), lane.coverageContext(opLabel, opName, probe, verdict));
            return fetch(outs, out);
        }
    }

    /** Forced-Triton execution: the lane must actually have compiled on Triton. */
    private static INDArray[] runTriton(Function<SameDiff, SDVariable[]> build, String opLabel) {
        boolean previousAll = Nd4j.getEnvironment().tritonCompileAll();
        Nd4j.getEnvironment().setTritonCompileAll(true);
        try (SameDiff sd = SameDiff.create()) {
            SDVariable[] outs = build.apply(sd);
            sd.setGraphExecutionMode(GraphExecutionMode.TRITON);
            return runPinnedLane(sd, outs, LaneUnderTest.TRITON, opLabel);
        } finally {
            Nd4j.getEnvironment().setTritonCompileAll(previousAll);
        }
    }

    /** The first call only warms the plan up (slot-by-slot, then compile); the returned
     *  outputs come from a call the pinned lane provably executed, and every segment must be
     *  compiled by that lane ({@link LaneUnderTest#ownsCompiledSegment}). */
    private static INDArray[] runPinnedLane(SameDiff sd, SDVariable[] outs, LaneUnderTest lane, String opLabel) {
        sd.output(Map.of(), names(outs));
        DspHandle handle = sd.dsp();
        DspPlanCompilation.requireCompiled(handle, opLabel + " " + lane + " warmup");
        Map<String, INDArray> out = DspPlanCompilation.executeUntilLaneExecuted(handle,
                () -> sd.output(Map.of(), names(outs)), opLabel + " " + lane);
        for (int i = 0; i < handle.numSegments(); i++) {
            String backend = handle.segmentCompiledBackend(i);
            assertTrue(lane.ownsCompiledSegment(backend),
                    opLabel + ": segment " + i + " compiled by " + backend + ", expected " + lane);
        }
        return fetch(outs, out);
    }

    private static void assertRawBitEqual(INDArray expected, INDArray actual, String ctx) {
        assertArrayEquals(expected.shape(), actual.shape(), ctx + ": shape");
        assertEquals(expected.dataType(), actual.dataType(), ctx + ": dtype");
        if (expected.dataType() == DataType.DOUBLE) {
            double[] e = expected.dup('c').data().asDouble();
            double[] a = actual.dup('c').data().asDouble();
            for (int i = 0; i < e.length; i++) {
                assertEquals(Double.doubleToLongBits(e[i]), Double.doubleToLongBits(a[i]),
                        ctx + ": element " + i + " expected=" + e[i] + " actual=" + a[i]);
            }
        } else {
            float[] e = expected.dup('c').data().asFloat();
            float[] a = actual.dup('c').data().asFloat();
            for (int i = 0; i < e.length; i++) {
                assertEquals(Float.floatToIntBits(e[i]), Float.floatToIntBits(a[i]),
                        ctx + ": element " + i + " expected=" + e[i] + " actual=" + a[i]);
            }
        }
    }

    private static void compareAll(INDArray[] expected, INDArray[] actual, String ctx) {
        assertEquals(expected.length, actual.length, ctx + ": output count");
        for (int i = 0; i < expected.length; i++) {
            assertRawBitEqual(expected[i], actual[i], ctx + " output#" + i);
        }
    }

    /**
     * Native outputs of a GEMM-based op (conv/deconv/depthwise/sconv and their backprops): im2col
     * composed with a K-contraction, ADR-0141's CONTRACT token. Native's vendor GEMM and a lane's
     * own tap loop sum the same products in different valid orders, so these outputs are held to
     * {@link MatmulContractionBound}, not raw bits. {@code magnitudes} is native recomputed with
     * every constant replaced by its absolute value (sum|x||w| per element, plus |bias|);
     * {@code products} is the total constant element count, an upper bound on the products any
     * element accumulates along its chain.
     */
    private static final class ContractionReference {
        final INDArray[] outputs;
        final INDArray[] magnitudes;
        final long products;

        ContractionReference(INDArray[] outputs, INDArray[] magnitudes, long products) {
            this.outputs = outputs;
            this.magnitudes = magnitudes;
            this.products = products;
        }
    }

    private static ContractionReference nativeContraction(Function<SameDiff, SDVariable[]> build) {
        long[] products = {0};
        INDArray[] magnitudes = nativeEager(sd -> {
            SDVariable[] outs = build.apply(sd);
            for (SDVariable v : sd.variables()) {
                if (v.isConstant() || v.getVariableType() == VariableType.VARIABLE) {
                    INDArray value = v.isConstant() ? sd.getConstantArrays().getArray(v.name())
                            : sd.getVariablesArrays().getArray(v.name());
                    products[0] += value.length();
                    sd.setArrayForVariable(v.name(), Transforms.abs(value, true));
                }
            }
            return outs;
        });
        return new ContractionReference(nativeEager(build), magnitudes, products[0]);
    }

    private static void compareAll(ContractionReference expected, INDArray[] actual, String ctx) {
        assertEquals(expected.outputs.length, actual.length, ctx + ": output count");
        for (int i = 0; i < actual.length; i++) {
            INDArray e = expected.outputs[i];
            assertArrayEquals(e.shape(), actual[i].shape(), ctx + " output#" + i + ": shape");
            assertEquals(e.dataType(), actual[i].dataType(), ctx + " output#" + i + ": dtype");
            INDArray bound = MatmulContractionBound.boundFromMagnitude(expected.magnitudes[i], expected.products,
                    MatmulContractionBound.unitRoundoff(e.dataType()));
            MatmulContractionBound.assertWithin(ctx + " output#" + i, e, actual[i], bound);
        }
    }

    // ======================================================================
    // 1. conv1d / conv1d_bp -- NCW/NWC, VALID/SAME/CAUSAL, dilation
    // ======================================================================

    private static final long BS1 = 2, IC1 = 3, IW1 = 9, KW1 = 3, OC1 = 4;

    private static SDVariable[] conv1dOutputs(SameDiff sd, DataType dtype, boolean ncw, PaddingMode mode, long dil) {
        long[] inShape = ncw ? new long[]{BS1, IC1, IW1} : new long[]{BS1, IW1, IC1};
        SDVariable input = sd.constant("input", randomish(dtype, inShape, 1f));
        SDVariable weights = sd.constant("weights", randomish(dtype, new long[]{KW1, IC1, OC1}, 0.2f));
        SDVariable bias = sd.constant("bias", randomish(dtype, new long[]{OC1}, 0.05f));
        Conv1DConfig cfg = Conv1DConfig.builder().k(KW1).s(1).p(0).d(dil)
                .dataFormat(ncw ? Conv1DConfig.NCW : Conv1DConfig.NWC).paddingMode(mode).build();
        return new Conv1D(sd, input, weights, bias, cfg).outputVariables();
    }

    private static SDVariable[] conv1dBpOutputs(SameDiff sd, DataType dtype, boolean ncw, long dil) {
        long[] inShape = ncw ? new long[]{BS1, IC1, IW1} : new long[]{BS1, IW1, IC1};
        long oW = validOutDim(IW1, KW1, 1, dil);
        long[] gradOShape = ncw ? new long[]{BS1, OC1, oW} : new long[]{BS1, oW, OC1};
        SDVariable input = sd.constant("input", randomish(dtype, inShape, 1f));
        SDVariable weights = sd.constant("weights", randomish(dtype, new long[]{KW1, IC1, OC1}, 0.2f));
        SDVariable bias = sd.constant("bias", randomish(dtype, new long[]{OC1}, 0.05f));
        SDVariable gradOut = sd.constant("gradOut", randomish(dtype, gradOShape, 0.5f));
        Conv1DConfig cfg = Conv1DConfig.builder().k(KW1).s(1).p(0).d(dil)
                .dataFormat(ncw ? Conv1DConfig.NCW : Conv1DConfig.NWC).paddingMode(PaddingMode.VALID).build();
        return new Conv1DDerivative(sd, input, weights, bias, gradOut, cfg).outputVariables();
    }

    @ParameterizedTest(name = "conv1d Vulkan {0}")
    @MethodSource("dtypes")
    void conv1dVulkan(DataType dtype) {
        assumeTrue(isVulkanBackend(), "Vulkan backend not active for conv1d");
        for (boolean ncw : new boolean[]{true, false}) {
            for (PaddingMode mode : new PaddingMode[]{PaddingMode.VALID, PaddingMode.SAME, PaddingMode.CAUSAL}) {
                for (long dil : new long[]{1, 2}) {
                    ContractionReference expected = nativeContraction(sd -> conv1dOutputs(sd, dtype, ncw, mode, dil));
                    INDArray[] actual = runVulkanPinned(sd -> conv1dOutputs(sd, dtype, ncw, mode, dil),
                            "conv1d Vulkan dtype=" + dtype + " ncw=" + ncw + " mode=" + mode + " dil=" + dil);
                    compareAll(expected, actual, "conv1d Vulkan dtype=" + dtype + " ncw=" + ncw + " mode=" + mode + " dil=" + dil);
                }
            }
        }
    }

    @ParameterizedTest(name = "conv1d Triton {0}")
    @MethodSource("dtypes")
    void conv1dTriton(DataType dtype) {
        assumeTrue(tritonAvailable(), "Triton: not available in this backend/JVM");
        ContractionReference expected = nativeContraction(sd -> conv1dOutputs(sd, dtype, true, PaddingMode.VALID, 1));
        INDArray[] actual = runTriton(sd -> conv1dOutputs(sd, dtype, true, PaddingMode.VALID, 1), "conv1d");
        compareAll(expected, actual, "conv1d Triton dtype=" + dtype);
    }

    @Test
    void conv1dCpuMlirSkipped() {
        assumeTrue(false, "CPU-MLIR: CONVOLUTION category has no CPU-MLIR consumer yet");
    }

    @ParameterizedTest(name = "conv1d_bp Vulkan {0}")
    @MethodSource("dtypes")
    void conv1dBpVulkan(DataType dtype) {
        assumeTrue(isVulkanBackend(), "Vulkan backend not active for conv1d_bp");
        for (boolean ncw : new boolean[]{true, false}) {
            for (long dil : new long[]{1, 2}) {
                ContractionReference expected = nativeContraction(sd -> conv1dBpOutputs(sd, dtype, ncw, dil));
                INDArray[] actual = runVulkanPinned(sd -> conv1dBpOutputs(sd, dtype, ncw, dil),
                        "conv1d_bp Vulkan dtype=" + dtype + " ncw=" + ncw + " dil=" + dil);
                compareAll(expected, actual, "conv1d_bp Vulkan dtype=" + dtype + " ncw=" + ncw + " dil=" + dil);
            }
        }
    }

    @ParameterizedTest(name = "conv1d_bp Triton {0}")
    @MethodSource("dtypes")
    void conv1dBpTriton(DataType dtype) {
        assumeTrue(tritonAvailable(), "Triton: not available in this backend/JVM");
        ContractionReference expected = nativeContraction(sd -> conv1dBpOutputs(sd, dtype, true, 1));
        INDArray[] actual = runTriton(sd -> conv1dBpOutputs(sd, dtype, true, 1), "conv1d_bp");
        compareAll(expected, actual, "conv1d_bp Triton dtype=" + dtype);
    }

    @Test
    void conv1dBpCpuMlirSkipped() {
        assumeTrue(false, "CPU-MLIR: CONVOLUTION category has no CPU-MLIR consumer yet");
    }

    // ======================================================================
    // 2. conv2d / conv2d_bp -- NCHW/NHWC, VALID/SAME, dilation; the only ops
    //    with a real Triton convolution emitter.
    // ======================================================================

    private static final long BS2 = 2, IC2 = 3, IH2 = 7, IW2 = 7, KH2 = 3, KW2 = 3, OC2 = 4;

    private static SDVariable[] conv2dOutputs(SameDiff sd, DataType dtype, boolean nchw, PaddingMode mode, long dil) {
        long[] inShape = nchw ? new long[]{BS2, IC2, IH2, IW2} : new long[]{BS2, IH2, IW2, IC2};
        SDVariable input = sd.constant("input", randomish(dtype, inShape, 1f));
        SDVariable weights = sd.constant("weights", randomish(dtype, new long[]{KH2, KW2, IC2, OC2}, 0.2f));
        SDVariable bias = sd.constant("bias", randomish(dtype, new long[]{OC2}, 0.05f));
        Conv2DConfig cfg = Conv2DConfig.builder().kH(KH2).kW(KW2).sH(1).sW(1).pH(0).pW(0).dH(dil).dW(dil)
                .paddingMode(mode).dataFormat(nchw ? Conv2DConfig.NCHW : Conv2DConfig.NHWC).build();
        return new Conv2D(sd, input, weights, bias, cfg).outputVariables();
    }

    private static SDVariable[] conv2dBpOutputs(SameDiff sd, DataType dtype, boolean nchw, long dil) {
        long[] inShape = nchw ? new long[]{BS2, IC2, IH2, IW2} : new long[]{BS2, IH2, IW2, IC2};
        long oH = validOutDim(IH2, KH2, 1, dil);
        long oW = validOutDim(IW2, KW2, 1, dil);
        long[] gradOShape = nchw ? new long[]{BS2, OC2, oH, oW} : new long[]{BS2, oH, oW, OC2};
        SDVariable input = sd.constant("input", randomish(dtype, inShape, 1f));
        SDVariable weights = sd.constant("weights", randomish(dtype, new long[]{KH2, KW2, IC2, OC2}, 0.2f));
        SDVariable bias = sd.constant("bias", randomish(dtype, new long[]{OC2}, 0.05f));
        SDVariable gradOut = sd.constant("gradOut", randomish(dtype, gradOShape, 0.5f));
        Conv2DConfig cfg = Conv2DConfig.builder().kH(KH2).kW(KW2).sH(1).sW(1).pH(0).pW(0).dH(dil).dW(dil)
                .paddingMode(PaddingMode.VALID).dataFormat(nchw ? Conv2DConfig.NCHW : Conv2DConfig.NHWC).build();
        return new Conv2DDerivative(sd, new SDVariable[]{input, weights, bias, gradOut}, cfg).outputVariables();
    }

    @ParameterizedTest(name = "conv2d Vulkan {0}")
    @MethodSource("dtypes")
    void conv2dVulkan(DataType dtype) {
        assumeTrue(isVulkanBackend(), "Vulkan backend not active for conv2d");
        for (boolean nchw : new boolean[]{true, false}) {
            for (PaddingMode mode : new PaddingMode[]{PaddingMode.VALID, PaddingMode.SAME}) {
                for (long dil : new long[]{1, 2}) {
                    ContractionReference expected = nativeContraction(sd -> conv2dOutputs(sd, dtype, nchw, mode, dil));
                    INDArray[] actual = runVulkanPinned(sd -> conv2dOutputs(sd, dtype, nchw, mode, dil),
                            "conv2d Vulkan dtype=" + dtype + " nchw=" + nchw + " mode=" + mode + " dil=" + dil);
                    compareAll(expected, actual, "conv2d Vulkan dtype=" + dtype + " nchw=" + nchw + " mode=" + mode + " dil=" + dil);
                }
            }
        }
    }

    @ParameterizedTest(name = "conv2d Triton {0}")
    @MethodSource("dtypes")
    void conv2dTriton(DataType dtype) {
        assumeTrue(tritonAvailable(), "Triton: not available in this backend/JVM");
        ContractionReference expected = nativeContraction(sd -> conv2dOutputs(sd, dtype, true, PaddingMode.VALID, 1));
        INDArray[] actual = runTriton(sd -> conv2dOutputs(sd, dtype, true, PaddingMode.VALID, 1), "conv2d");
        compareAll(expected, actual, "conv2d Triton dtype=" + dtype);
    }

    @Test
    void conv2dCpuMlirSkipped() {
        assumeTrue(false, "CPU-MLIR: CONVOLUTION category has no CPU-MLIR consumer yet");
    }

    @ParameterizedTest(name = "conv2d_bp Vulkan {0}")
    @MethodSource("dtypes")
    void conv2dBpVulkan(DataType dtype) {
        assumeTrue(isVulkanBackend(), "Vulkan backend not active for conv2d_bp");
        for (boolean nchw : new boolean[]{true, false}) {
            for (long dil : new long[]{1, 2}) {
                ContractionReference expected = nativeContraction(sd -> conv2dBpOutputs(sd, dtype, nchw, dil));
                INDArray[] actual = runVulkanPinned(sd -> conv2dBpOutputs(sd, dtype, nchw, dil),
                        "conv2d_bp Vulkan dtype=" + dtype + " nchw=" + nchw + " dil=" + dil);
                compareAll(expected, actual, "conv2d_bp Vulkan dtype=" + dtype + " nchw=" + nchw + " dil=" + dil);
            }
        }
    }

    @ParameterizedTest(name = "conv2d_bp Triton {0}")
    @MethodSource("dtypes")
    void conv2dBpTriton(DataType dtype) {
        assumeTrue(tritonAvailable(), "Triton: not available in this backend/JVM");
        ContractionReference expected = nativeContraction(sd -> conv2dBpOutputs(sd, dtype, true, 1));
        INDArray[] actual = runTriton(sd -> conv2dBpOutputs(sd, dtype, true, 1), "conv2d_bp");
        compareAll(expected, actual, "conv2d_bp Triton dtype=" + dtype);
    }

    @Test
    void conv2dBpCpuMlirSkipped() {
        assumeTrue(false, "CPU-MLIR: CONVOLUTION category has no CPU-MLIR consumer yet");
    }

    // ======================================================================
    // 3. depthwise_conv2d / depthwise_conv2d_bp -- depth multiplier > 1
    // ======================================================================

    private static final long BS3 = 2, IC3 = 3, IH3 = 6, IW3 = 6, KH3 = 3, KW3 = 3, MC3 = 2;

    private static SDVariable[] depthwiseOutputs(SameDiff sd, DataType dtype) {
        SDVariable input = sd.constant("input", randomish(dtype, new long[]{BS3, IC3, IH3, IW3}, 1f));
        SDVariable weights = sd.constant("weights", randomish(dtype, new long[]{KH3, KW3, IC3, MC3}, 0.2f));
        SDVariable bias = sd.constant("bias", randomish(dtype, new long[]{IC3 * MC3}, 0.05f));
        Conv2DConfig cfg = Conv2DConfig.builder().kH(KH3).kW(KW3).sH(1).sW(1).pH(0).pW(0).dH(1).dW(1)
                .paddingMode(PaddingMode.VALID).dataFormat(Conv2DConfig.NCHW).build();
        return new DepthwiseConv2D(sd, input, weights, bias, cfg).outputVariables();
    }

    private static SDVariable[] depthwiseBpOutputs(SameDiff sd, DataType dtype) {
        long oH = validOutDim(IH3, KH3, 1, 1);
        long oW = validOutDim(IW3, KW3, 1, 1);
        SDVariable input = sd.constant("input", randomish(dtype, new long[]{BS3, IC3, IH3, IW3}, 1f));
        SDVariable weights = sd.constant("weights", randomish(dtype, new long[]{KH3, KW3, IC3, MC3}, 0.2f));
        SDVariable bias = sd.constant("bias", randomish(dtype, new long[]{IC3 * MC3}, 0.05f));
        SDVariable gradOut = sd.constant("gradOut", randomish(dtype, new long[]{BS3, IC3 * MC3, oH, oW}, 0.5f));
        Conv2DConfig cfg = Conv2DConfig.builder().kH(KH3).kW(KW3).sH(1).sW(1).pH(0).pW(0).dH(1).dW(1)
                .paddingMode(PaddingMode.VALID).dataFormat(Conv2DConfig.NCHW).build();
        return new DepthwiseConv2DBp(sd, input, weights, bias, gradOut, cfg).outputVariables();
    }

    @ParameterizedTest(name = "depthwise_conv2d Vulkan {0}")
    @MethodSource("dtypes")
    void depthwiseConv2dVulkan(DataType dtype) {
        assumeTrue(isVulkanBackend(), "Vulkan backend not active for depthwise_conv2d");
        ContractionReference expected = nativeContraction(sd -> depthwiseOutputs(sd, dtype));
        INDArray[] actual = runVulkanPinned(sd -> depthwiseOutputs(sd, dtype),
                "depthwise_conv2d Vulkan dtype=" + dtype + " multiplier=" + MC3);
        compareAll(expected, actual, "depthwise_conv2d Vulkan dtype=" + dtype + " multiplier=" + MC3);
    }

    @ParameterizedTest(name = "depthwise_conv2d Triton {0}")
    @MethodSource("dtypes")
    void depthwiseConv2dTriton(DataType dtype) {
        assumeTrue(tritonAvailable(), "Triton: not available in this backend/JVM");
        ContractionReference expected = nativeContraction(sd -> depthwiseOutputs(sd, dtype));
        INDArray[] actual = runTriton(sd -> depthwiseOutputs(sd, dtype), "depthwise_conv2d");
        compareAll(expected, actual, "depthwise_conv2d Triton dtype=" + dtype);
    }

    @Test
    void depthwiseConv2dCpuMlirSkipped() {
        assumeTrue(false, "CPU-MLIR: CONVOLUTION category has no CPU-MLIR consumer yet");
    }

    @ParameterizedTest(name = "depthwise_conv2d_bp Vulkan {0}")
    @MethodSource("dtypes")
    void depthwiseConv2dBpVulkan(DataType dtype) {
        assumeTrue(isVulkanBackend(), "Vulkan backend not active for depthwise_conv2d_bp");
        ContractionReference expected = nativeContraction(sd -> depthwiseBpOutputs(sd, dtype));
        INDArray[] actual = runVulkanPinned(sd -> depthwiseBpOutputs(sd, dtype),
                "depthwise_conv2d_bp Vulkan dtype=" + dtype + " multiplier=" + MC3);
        compareAll(expected, actual, "depthwise_conv2d_bp Vulkan dtype=" + dtype + " multiplier=" + MC3);
    }

    @ParameterizedTest(name = "depthwise_conv2d_bp Triton {0}")
    @MethodSource("dtypes")
    void depthwiseConv2dBpTriton(DataType dtype) {
        assumeTrue(tritonAvailable(), "Triton: not available in this backend/JVM");
        ContractionReference expected = nativeContraction(sd -> depthwiseBpOutputs(sd, dtype));
        INDArray[] actual = runTriton(sd -> depthwiseBpOutputs(sd, dtype), "depthwise_conv2d_bp");
        compareAll(expected, actual, "depthwise_conv2d_bp Triton dtype=" + dtype);
    }

    @Test
    void depthwiseConv2dBpCpuMlirSkipped() {
        assumeTrue(false, "CPU-MLIR: CONVOLUTION category has no CPU-MLIR consumer yet");
    }

    // ======================================================================
    // 4. deconv2d / deconv2d_bp -- "output padding" via explicit pH/pW under
    //    VALID vs the auto-computed padding under SAME (see class javadoc).
    // ======================================================================

    private static final long BS4 = 2, IC4 = 4, IH4 = 4, IW4 = 4, KH4 = 3, KW4 = 3, OC4 = 3;

    private static SDVariable[] deconv2dOutputs(SameDiff sd, DataType dtype, boolean sameMode, long pad) {
        SDVariable input = sd.constant("input", randomish(dtype, new long[]{BS4, IC4, IH4, IW4}, 1f));
        SDVariable weights = sd.constant("weights", randomish(dtype, new long[]{KH4, KW4, OC4, IC4}, 0.2f));
        SDVariable bias = sd.constant("bias", randomish(dtype, new long[]{OC4}, 0.05f));
        DeConv2DConfig cfg = DeConv2DConfig.builder().kH(KH4).kW(KW4).sH(2).sW(2)
                .pH(sameMode ? 0 : pad).pW(sameMode ? 0 : pad).dH(1).dW(1)
                .isSameMode(sameMode).dataFormat(DeConv2DConfig.NCHW).build();
        return new DeConv2D(sd, input, weights, bias, cfg).outputVariables();
    }

    private static SDVariable[] deconv2dBpOutputs(SameDiff sd, DataType dtype, long pad) {
        long oH = deconvOutDim(IH4, KH4, 2, 1, pad);
        long oW = deconvOutDim(IW4, KW4, 2, 1, pad);
        SDVariable input = sd.constant("input", randomish(dtype, new long[]{BS4, IC4, IH4, IW4}, 1f));
        SDVariable weights = sd.constant("weights", randomish(dtype, new long[]{KH4, KW4, OC4, IC4}, 0.2f));
        SDVariable bias = sd.constant("bias", randomish(dtype, new long[]{OC4}, 0.05f));
        SDVariable gradOut = sd.constant("gradOut", randomish(dtype, new long[]{BS4, OC4, oH, oW}, 0.5f));
        DeConv2DConfig cfg = DeConv2DConfig.builder().kH(KH4).kW(KW4).sH(2).sW(2).pH(pad).pW(pad).dH(1).dW(1)
                .isSameMode(false).dataFormat(DeConv2DConfig.NCHW).build();
        return new DeConv2DDerivative(sd, new SDVariable[]{input, weights, bias, gradOut}, cfg).outputVariables();
    }

    @ParameterizedTest(name = "deconv2d Vulkan {0}")
    @MethodSource("dtypes")
    void deconv2dVulkan(DataType dtype) {
        assumeTrue(isVulkanBackend(), "Vulkan backend not active for deconv2d");
        for (boolean sameMode : new boolean[]{false, true}) {
            for (long pad : new long[]{0, 1}) {
                if (sameMode && pad != 0) continue; // SAME ignores explicit pad; avoid duplicate case
                ContractionReference expected = nativeContraction(sd -> deconv2dOutputs(sd, dtype, sameMode, pad));
                INDArray[] actual = runVulkanPinned(sd -> deconv2dOutputs(sd, dtype, sameMode, pad),
                        "deconv2d Vulkan dtype=" + dtype + " sameMode=" + sameMode + " pad=" + pad);
                compareAll(expected, actual, "deconv2d Vulkan dtype=" + dtype + " sameMode=" + sameMode + " pad=" + pad);
            }
        }
    }

    @ParameterizedTest(name = "deconv2d Triton {0}")
    @MethodSource("dtypes")
    void deconv2dTriton(DataType dtype) {
        assumeTrue(tritonAvailable(), "Triton: not available in this backend/JVM");
        // Full sameMode x pad matrix (matches deconv2dVulkan above). deconv2dOutputs always
        // builds a real, non-zero bias, so this also pins "deconv2d forward with bias" down on
        // the Triton lane's bias epilogue in emitConvInputGradGather (TritonConvolutionProgram.cpp),
        // which deconv2d forward reuses as its own gather kernel -- across the full sameMode x pad
        // matrix, not just a single VALID/pad=0 case.
        for (boolean sameMode : new boolean[]{false, true}) {
            for (long pad : new long[]{0, 1}) {
                if (sameMode && pad != 0) continue; // SAME ignores explicit pad; avoid duplicate case
                ContractionReference expected = nativeContraction(sd -> deconv2dOutputs(sd, dtype, sameMode, pad));
                INDArray[] actual = runTriton(sd -> deconv2dOutputs(sd, dtype, sameMode, pad), "deconv2d");
                compareAll(expected, actual, "deconv2d Triton dtype=" + dtype + " sameMode=" + sameMode + " pad=" + pad + " (with bias)");
            }
        }
    }

    @Test
    void deconv2dCpuMlirSkipped() {
        assumeTrue(false, "CPU-MLIR: CONVOLUTION category has no CPU-MLIR consumer yet");
    }

    @ParameterizedTest(name = "deconv2d_bp Vulkan {0}")
    @MethodSource("dtypes")
    void deconv2dBpVulkan(DataType dtype) {
        assumeTrue(isVulkanBackend(), "Vulkan backend not active for deconv2d_bp");
        for (long pad : new long[]{0, 1}) {
            ContractionReference expected = nativeContraction(sd -> deconv2dBpOutputs(sd, dtype, pad));
            INDArray[] actual = runVulkanPinned(sd -> deconv2dBpOutputs(sd, dtype, pad),
                    "deconv2d_bp Vulkan dtype=" + dtype + " pad=" + pad);
            compareAll(expected, actual, "deconv2d_bp Vulkan dtype=" + dtype + " pad=" + pad);
        }
    }

    @ParameterizedTest(name = "deconv2d_bp Triton {0}")
    @MethodSource("dtypes")
    void deconv2dBpTriton(DataType dtype) {
        assumeTrue(tritonAvailable(), "Triton: not available in this backend/JVM");
        // Matches deconv2dBpVulkan's pad matrix; deconv2dBpOutputs's bias is always real/non-zero.
        for (long pad : new long[]{0, 1}) {
            ContractionReference expected = nativeContraction(sd -> deconv2dBpOutputs(sd, dtype, pad));
            INDArray[] actual = runTriton(sd -> deconv2dBpOutputs(sd, dtype, pad), "deconv2d_bp");
            compareAll(expected, actual, "deconv2d_bp Triton dtype=" + dtype + " pad=" + pad + " (with bias)");
        }
    }

    @Test
    void deconv2dBpCpuMlirSkipped() {
        assumeTrue(false, "CPU-MLIR: CONVOLUTION category has no CPU-MLIR consumer yet");
    }

    // ======================================================================
    // 5. maxpool2d / maxpool2d_bp -- tie-producing window + NaN-containing
    //    window (first-occurrence argmax routing; NaN must never win).
    // ======================================================================

    private static final long BS5 = 1, IC5 = 1, IH5 = 4, IW5 = 4, K5 = 2;

    /** 4x4, single channel: row-major values crafted so the top-left 2x2 window has a tie
     *  between two equal maxima, and the bottom-right 2x2 window contains one NaN alongside
     *  ordinary finite values. All other windows have a unique, unambiguous maximum. */
    private static INDArray maxpoolTieNanInput(DataType dtype) {
        float[] data = {
                5f, 5f, 1f, 2f,
                3f, 4f, 2f, 1f,
                1f, 2f, 9f, Float.NaN,
                2f, 1f, 3f, 7f
        };
        return Nd4j.createFromArray(data).reshape(new long[]{BS5, IC5, IH5, IW5}).castTo(dtype);
    }

    private static SDVariable[] maxpool2dOutputs(SameDiff sd, DataType dtype) {
        SDVariable input = sd.constant("input", maxpoolTieNanInput(dtype));
        Pooling2DConfig cfg = Pooling2DConfig.builder().kH(K5).kW(K5).sH(K5).sW(K5).pH(0).pW(0)
                .paddingMode(PaddingMode.VALID).isNHWC(false).build();
        return new MaxPooling2D(sd, input, cfg).outputVariables();
    }

    private static SDVariable[] maxpool2dBpOutputs(SameDiff sd, DataType dtype) {
        long oH = IH5 / K5, oW = IW5 / K5;
        SDVariable input = sd.constant("input", maxpoolTieNanInput(dtype));
        SDVariable gradOut = sd.constant("gradOut", randomish(dtype, new long[]{BS5, IC5, oH, oW}, 0.5f));
        Pooling2DConfig cfg = Pooling2DConfig.builder().kH(K5).kW(K5).sH(K5).sW(K5).pH(0).pW(0)
                .paddingMode(PaddingMode.VALID).isNHWC(false).type(Pooling2D.Pooling2DType.MAX).build();
        return new Pooling2DDerivative(sd, new SDVariable[]{input, gradOut}, cfg).outputVariables();
    }

    @Test
    void maxpool2dVulkan() {
        assumeTrue(isVulkanBackend(), "Vulkan backend not active for maxpool2d");
        for (DataType dtype : new DataType[]{DataType.DOUBLE, DataType.FLOAT}) {
            INDArray[] expected = nativeEager(sd -> maxpool2dOutputs(sd, dtype));
            INDArray[] actual = runVulkanPinned(sd -> maxpool2dOutputs(sd, dtype),
                    "maxpool2d Vulkan dtype=" + dtype + " (tie+NaN window)");
            compareAll(expected, actual, "maxpool2d Vulkan dtype=" + dtype + " (tie+NaN window)");
        }
    }

    @ParameterizedTest(name = "maxpool2d Triton {0}")
    @MethodSource("dtypes")
    void maxpool2dTriton(DataType dtype) {
        assumeTrue(tritonAvailable(), "Triton: not available in this backend/JVM");
        INDArray[] expected = nativeEager(sd -> maxpool2dOutputs(sd, dtype));
        INDArray[] actual = runTriton(sd -> maxpool2dOutputs(sd, dtype), "maxpool2d");
        compareAll(expected, actual, "maxpool2d Triton dtype=" + dtype + " (tie+NaN window)");
    }

    @Test
    void maxpool2dCpuMlirSkipped() {
        assumeTrue(false, "CPU-MLIR: CONVOLUTION category has no CPU-MLIR consumer yet");
    }

    @Test
    void maxpool2dBpVulkan() {
        assumeTrue(isVulkanBackend(), "Vulkan backend not active for maxpool2d_bp");
        for (DataType dtype : new DataType[]{DataType.DOUBLE, DataType.FLOAT}) {
            INDArray[] expected = nativeEager(sd -> maxpool2dBpOutputs(sd, dtype));
            INDArray[] actual = runVulkanPinned(sd -> maxpool2dBpOutputs(sd, dtype),
                    "maxpool2d_bp Vulkan dtype=" + dtype + " (tie+NaN argmax routing)");
            compareAll(expected, actual, "maxpool2d_bp Vulkan dtype=" + dtype + " (tie+NaN argmax routing)");
        }
    }

    @ParameterizedTest(name = "maxpool2d_bp Triton {0}")
    @MethodSource("dtypes")
    void maxpool2dBpTriton(DataType dtype) {
        assumeTrue(tritonAvailable(), "Triton: not available in this backend/JVM");
        INDArray[] expected = nativeEager(sd -> maxpool2dBpOutputs(sd, dtype));
        INDArray[] actual = runTriton(sd -> maxpool2dBpOutputs(sd, dtype), "maxpool2d_bp");
        compareAll(expected, actual, "maxpool2d_bp Triton dtype=" + dtype + " (tie+NaN argmax routing)");
    }

    @Test
    void maxpool2dBpCpuMlirSkipped() {
        assumeTrue(false, "CPU-MLIR: CONVOLUTION category has no CPU-MLIR consumer yet");
    }

    // ======================================================================
    // 5b. maxpool2d_bp -- overlapping windows (stride < kernel), tie, NaN,
    //     -inf, and explicit padding at borders, across HALF/BF16/FLOAT/DOUBLE.
    // ======================================================================

    private static final long BS5B = 1, IC5B = 1, IH5B = 5, IW5B = 5, K5B = 3, S5B = 2, P5B = 1;

    /** 5x5, single channel, kernel=3/stride=2/pad=1 (output windows genuinely overlap: each
     *  interior input element is a candidate for multiple output windows). (0,0) and (1,1) tie
     *  for window (0,0)'s max, and (1,1) is also the unique max of windows (0,1) and (1,0) --
     *  so the backward pass must accumulate gradOutput contributions from at least two distinct
     *  overlapping windows into gradInput[1,1], in native's own accumulation order, for a
     *  bit-exact result. (2,2) carries a NaN alongside an unambiguous finite max (50 at (1,1) in
     *  the same window) so NaN must lose outright. (0,4) carries -Infinity alongside an
     *  unambiguous finite max so -inf must lose outright too. The padding ring (pad=1) means the
     *  corner/edge windows each see a different count of out-of-bounds taps, exercising the
     *  "default to the window's first in-bounds position" rule at the border. */
    private static INDArray maxpoolOverlapInput(DataType dtype) {
        float[] data = {
                50f, 2f, 3f, 4f, Float.NEGATIVE_INFINITY,
                6f, 50f, 8f, 9f, 10f,
                11f, 12f, Float.NaN, 14f, 15f,
                16f, 17f, 18f, 19f, 20f,
                21f, 22f, 23f, 24f, 25f
        };
        return Nd4j.createFromArray(data).reshape(new long[]{BS5B, IC5B, IH5B, IW5B}).castTo(dtype);
    }

    private static SDVariable[] maxpoolOverlapBpOutputs(SameDiff sd, DataType dtype) {
        long oH = (IH5B + 2 * P5B - K5B) / S5B + 1, oW = (IW5B + 2 * P5B - K5B) / S5B + 1;
        SDVariable input = sd.constant("input", maxpoolOverlapInput(dtype));
        SDVariable gradOut = sd.constant("gradOut", randomish(dtype, new long[]{BS5B, IC5B, oH, oW}, 0.5f));
        Pooling2DConfig cfg = Pooling2DConfig.builder().kH(K5B).kW(K5B).sH(S5B).sW(S5B).pH(P5B).pW(P5B)
                .paddingMode(PaddingMode.VALID).isNHWC(false).type(Pooling2D.Pooling2DType.MAX).build();
        return new Pooling2DDerivative(sd, new SDVariable[]{input, gradOut}, cfg).outputVariables();
    }

    @Test
    void maxpool2dBpOverlapVulkan() {
        assumeTrue(isVulkanBackend(), "Vulkan backend not active for maxpool2d_bp (overlap)");
        for (DataType dtype : new DataType[]{DataType.HALF, DataType.BFLOAT16, DataType.FLOAT, DataType.DOUBLE}) {
            INDArray[] expected = nativeEager(sd -> maxpoolOverlapBpOutputs(sd, dtype));
            INDArray[] actual = runVulkanPinned(sd -> maxpoolOverlapBpOutputs(sd, dtype),
                    "maxpool2d_bp Vulkan dtype=" + dtype + " (overlap+tie+NaN+-inf+pad)");
            compareAll(expected, actual, "maxpool2d_bp Vulkan dtype=" + dtype + " (overlap+tie+NaN+-inf+pad)");
        }
    }

    @ParameterizedTest(name = "maxpool2d_bp overlap Triton {0}")
    @MethodSource("maxpoolBpDtypes")
    void maxpool2dBpOverlapTriton(DataType dtype) {
        assumeTrue(tritonAvailable(), "Triton: not available in this backend/JVM");
        INDArray[] expected = nativeEager(sd -> maxpoolOverlapBpOutputs(sd, dtype));
        INDArray[] actual = runTriton(sd -> maxpoolOverlapBpOutputs(sd, dtype), "maxpool2d_bp");
        compareAll(expected, actual, "maxpool2d_bp Triton dtype=" + dtype + " (overlap+tie+NaN+-inf+pad)");
    }

    @Test
    void maxpool2dBpOverlapCpuMlirSkipped() {
        assumeTrue(false, "CPU-MLIR: CONVOLUTION category has no CPU-MLIR consumer yet");
    }

    // ======================================================================
    // 6. avgpool2d / avgpool2d_bp -- include-pad vs exclude-pad divisor under
    //    SAME (border windows are only partially covered by real input).
    // ======================================================================

    private static final long BS6 = 2, IC6 = 2, IH6 = 5, IW6 = 5, K6 = 3, S6 = 2;

    private static SDVariable[] avgpool2dOutputs(SameDiff sd, DataType dtype, Pooling2D.Divisor divisor) {
        SDVariable input = sd.constant("input", randomish(dtype, new long[]{BS6, IC6, IH6, IW6}, 1f));
        Pooling2DConfig cfg = Pooling2DConfig.builder().kH(K6).kW(K6).sH(S6).sW(S6).pH(0).pW(0)
                .paddingMode(PaddingMode.SAME).isNHWC(false).divisor(divisor).build();
        return new AvgPooling2D(sd, input, cfg).outputVariables();
    }

    private static SDVariable[] avgpool2dBpOutputs(SameDiff sd, DataType dtype, Pooling2D.Divisor divisor) {
        long oH = sameOutDim(IH6, S6), oW = sameOutDim(IW6, S6);
        SDVariable input = sd.constant("input", randomish(dtype, new long[]{BS6, IC6, IH6, IW6}, 1f));
        SDVariable gradOut = sd.constant("gradOut", randomish(dtype, new long[]{BS6, IC6, oH, oW}, 0.5f));
        Pooling2DConfig cfg = Pooling2DConfig.builder().kH(K6).kW(K6).sH(S6).sW(S6).pH(0).pW(0)
                .paddingMode(PaddingMode.SAME).isNHWC(false).divisor(divisor).type(Pooling2D.Pooling2DType.AVG).build();
        return new Pooling2DDerivative(sd, new SDVariable[]{input, gradOut}, cfg).outputVariables();
    }

    /** Pool BP over the avg geometry (K6/S6 SAME: overlapping windows) on caller-supplied operands. */
    private static SDVariable[] poolBpGraph(SameDiff sd, SDVariable input, SDVariable gradOut,
                                            Pooling2D.Pooling2DType type) {
        Pooling2DConfig cfg = Pooling2DConfig.builder().kH(K6).kW(K6).sH(S6).sW(S6).pH(0).pW(0)
                .paddingMode(PaddingMode.SAME).isNHWC(false).divisor(Pooling2D.Divisor.EXCLUDE_PADDING)
                .type(type).build();
        return new Pooling2DDerivative(sd, new SDVariable[]{input, gradOut}, cfg).outputVariables();
    }

    /**
     * Pool BP over one 1x7 row with a 1x3 window at stride 1: input w=2 is covered by windows ow=0, 1 and 2,
     * so its gradient is a three-term fold whose association order is observable.
     */
    private static SDVariable[] rowPoolBp(SameDiff sd, DataType dtype, float[] x, float[] gradO,
                                          Pooling2D.Pooling2DType type) {
        SDVariable input = sd.constant("input", Nd4j.createFromArray(x).reshape(1, 1, 1, 7).castTo(dtype));
        SDVariable gradOut = sd.constant("gradOut", Nd4j.createFromArray(gradO).reshape(1, 1, 1, 5).castTo(dtype));
        Pooling2DConfig cfg = Pooling2DConfig.builder().kH(1).kW(3).sH(1).sW(1).pH(0).pW(0).dH(1).dW(1)
                .paddingMode(PaddingMode.VALID).isNHWC(false).divisor(Pooling2D.Divisor.INCLUDE_PADDING)
                .type(type).build();
        return new Pooling2DDerivative(sd, new SDVariable[]{input, gradOut}, cfg).outputVariables();
    }

    /**
     * D-F32 probe: FLOAT32 overlapping max/avg BP through the oneDNN delegation vs native, raw bits. Input w=2
     * receives the three addends {1, 2^-24, 2^-24} (and, reversed, {2^-24, 2^-24, 1}). Native folds in
     * ascending window order: 1 + 2^-24 + 2^-24 stays 1 (each step is a tie that rounds to even), while
     * 2^-24 + 2^-24 + 1 is 1 + 2^-23. A descending fold gives the opposite answer for each case, so either
     * order difference shows. FLOAT32 still runs oneDNN's jit:* backward (descending ow); a red here is the
     * recorded D-F32 defect, never a reason to relax the comparison.
     */
    @Test
    void oneDnnFloat32OverlapBpFoldOrder() {
        assumeTrue(!Nd4j.backends().isCudaAvailable());
        assumeTrue(Environment.buildInfoDeclares(Nd4j.getBackend().buildInfo(), "HAVE_ONEDNN"));
        float tiny = Math.scalb(1.0f, -24);
        float[] peak = {0, 0, 9, 0, 0, 0, 0};
        float[][] maxGrads = {{1.0f, tiny, tiny, 0, 0}, {tiny, tiny, 1.0f, 0, 0}};
        for (float[] g : maxGrads) {
            compareAll(nativeEager(sd -> rowPoolBp(sd, DataType.FLOAT, peak, g, Pooling2D.Pooling2DType.MAX)),
                    runOneDnnWindowPinned(sd -> rowPoolBp(sd, DataType.FLOAT, peak, g, Pooling2D.Pooling2DType.MAX)),
                    "oneDNN F32 max overlap fold order " + Arrays.toString(g));
        }
        // avg include-pad, divisor 3: gO {3, 3*2^-24, 3*2^-24} gives the exact addends {1, 2^-24, 2^-24}
        float[] flatX = {1, 1, 1, 1, 1, 1, 1};
        float[][] avgGrads = {{3.0f, 3 * tiny, 3 * tiny, 0, 0}, {3 * tiny, 3 * tiny, 3.0f, 0, 0}};
        for (float[] g : avgGrads) {
            compareAll(nativeEager(sd -> rowPoolBp(sd, DataType.FLOAT, flatX, g, Pooling2D.Pooling2DType.AVG)),
                    runOneDnnWindowPinned(sd -> rowPoolBp(sd, DataType.FLOAT, flatX, g, Pooling2D.Pooling2DType.AVG)),
                    "oneDNN F32 avg overlap fold order " + Arrays.toString(g));
        }
    }

    /**
     * Subnormal outputs through the oneDNN HALF/BFLOAT16 pool BP. The f32 sum is rounded to storage by the
     * framework's own cast, which keeps subnormals (types/bfloat16.h, types/float16.h). oneDNN's reference f32 ->
     * bf16 reorder would flush them to zero on an ISA without avx512_core / avx2_vnni_2.
     * - BFLOAT16: gO = 3*2^-130 at every window, so input w=2 sums three addends 2^-130 to 3*2^-130, an f32 and
     *   bf16 subnormal.
     * - HALF: gO = 3*2^-24, so w=2 sums to 3*2^-24, a half subnormal.
     * Raw bits vs native, on this host.
     */
    @Test
    void oneDnnHalfBfloat16PoolBpKeepsSubnormals() {
        assumeTrue(!Nd4j.backends().isCudaAvailable());
        assumeTrue(Environment.buildInfoDeclares(Nd4j.getBackend().buildInfo(), "HAVE_ONEDNN"));
        float[] flatX = {1, 1, 1, 1, 1, 1, 1};
        DataType[] types = {DataType.BFLOAT16, DataType.HALF};
        float[] grads = {3 * Math.scalb(1.0f, -130), 3 * Math.scalb(1.0f, -24)};
        for (int t = 0; t < types.length; ++t) {
            DataType dtype = types[t];
            float[] g = new float[5];
            Arrays.fill(g, grads[t]);
            INDArray[] expected = nativeEager(sd -> rowPoolBp(sd, dtype, flatX, g, Pooling2D.Pooling2DType.AVG));
            assertTrue(expected[0].getDouble(0, 0, 0, 2) != 0.0,
                    dtype + ": native must keep the subnormal gradient, got " + expected[0]);
            compareAll(expected,
                    runOneDnnWindowPinned(sd -> rowPoolBp(sd, dtype, flatX, g, Pooling2D.Pooling2DType.AVG)),
                    "oneDNN " + dtype + " avg BP subnormal output");
        }
    }

    /**
     * INC-513fe7ccf87b on the oneDNN window rows for max pooling, raw bits against native:
     * - backward at FLOAT, HALF and BFLOAT16 over windows holding two NaNs of different payload and sign (native
     *   routes the gradient to the FIRST NaN) and +0 / -0 ties in both orders (native keeps the earlier tap), with
     *   overlapping (stride 1) and disjoint (stride 2) windows;
     * - forward at INT8 and UINT8, ties included.
     * The floating forward has no row (over overlapping windows the library cannot return the first NaN's own bits
     * or the earlier tap's zero sign).
     */
    @Test
    void oneDnnMaxPoolNanPayloadAndSignedZero() {
        assumeTrue(!Nd4j.backends().isCudaAvailable());
        assumeTrue(Environment.buildInfoDeclares(Nd4j.getBackend().buildInfo(), "HAVE_ONEDNN"));
        float nanA = Float.intBitsToFloat(0x7fc00123);
        float nanB = Float.intBitsToFloat(0xffc00456);
        float[] floats = {
                1f, nanA, nanB, 2f,
                3f, 0f, -0f, 4f,
                -0f, 0f, 5f, nanB,
                0f, -0f, nanA, -1f};
        for (DataType dtype : new DataType[]{DataType.FLOAT, DataType.HALF, DataType.BFLOAT16}) {
            for (int stride : new int[]{1, 2}) {
                compareAll(nativeEager(sd -> maxPoolBp(sd, floats, dtype, stride)),
                        runOneDnnWindowPinned(sd -> maxPoolBp(sd, floats, dtype, stride)),
                        "oneDNN max-window gradient NaN payload / signed zero " + dtype + " stride=" + stride);
            }
        }
        float[] signedCodes = {-3f, 7f, 7f, 2f, 0f, -128f, 127f, 5f, 5f, 5f, -1f, 9f, 1f, 9f, 9f, 0f};
        float[] unsignedCodes = {3f, 7f, 7f, 2f, 0f, 255f, 128f, 5f, 5f, 5f, 1f, 9f, 1f, 9f, 9f, 0f};
        for (int stride : new int[]{1, 2}) {
            compareAll(nativeEager(sd -> maxPoolForward(sd, signedCodes, DataType.BYTE, stride)),
                    runOneDnnWindowPinned(sd -> maxPoolForward(sd, signedCodes, DataType.BYTE, stride)),
                    "oneDNN max-window INT8 stride=" + stride);
            compareAll(nativeEager(sd -> maxPoolForward(sd, unsignedCodes, DataType.UBYTE, stride)),
                    runOneDnnWindowPinned(sd -> maxPoolForward(sd, unsignedCodes, DataType.UBYTE, stride)),
                    "oneDNN max-window UINT8 stride=" + stride);
        }
    }

    /** A 2x2 VALID max window over a [1, 1, 4, 4] NCHW image at {@code stride}. */
    private static Pooling2DConfig maxPoolConfig(int stride) {
        return Pooling2DConfig.builder().kH(2).kW(2).sH(stride).sW(stride).pH(0).pW(0)
                .paddingMode(PaddingMode.VALID).isNHWC(false).type(Pooling2D.Pooling2DType.MAX).build();
    }

    private static SDVariable[] maxPoolBp(SameDiff sd, float[] data, DataType dtype, int stride) {
        long out = (4 - 2) / stride + 1;
        SDVariable input = sd.constant("input", Nd4j.createFromArray(data).reshape(1, 1, 4, 4).castTo(dtype));
        SDVariable gradOut = sd.constant("gradOut", randomish(dtype, new long[]{1, 1, out, out}, 0.5f));
        return new Pooling2DDerivative(sd, new SDVariable[]{input, gradOut}, maxPoolConfig(stride)).outputVariables();
    }

    private static SDVariable[] maxPoolForward(SameDiff sd, float[] data, DataType dtype, int stride) {
        SDVariable input = sd.constant("input", Nd4j.createFromArray(data).reshape(1, 1, 4, 4).castTo(dtype));
        return new MaxPooling2D(sd, input, maxPoolConfig(stride)).outputVariables();
    }

    /**
     * Two threads run ONE shared oneDNN-pinned plan with different values; every result is raw-bit equal to
     * native's. HALF/BFLOAT16 take the f32 staging path, whose cached artifact owns mutable staging arrays. The
     * artifact cache is per thread (DelegationBackend.h DelegationArtifactCache), so the threads must never see
     * each other's staged operands. FLOAT is the unstaged control.
     */
    @Test
    void oneDnnPoolBpConcurrentSharedPlanRawBits() throws Exception {
        assumeTrue(!Nd4j.backends().isCudaAvailable());
        assumeTrue(Environment.buildInfoDeclares(Nd4j.getBackend().buildInfo(), "HAVE_ONEDNN"));
        final int threads = 2, steps = 25;
        long[] xShape = {BS6, IC6, IH6, IW6};
        long[] gShape = {BS6, IC6, sameOutDim(IH6, S6), sameOutDim(IW6, S6)};
        for (DataType dtype : new DataType[]{DataType.HALF, DataType.BFLOAT16, DataType.FLOAT}) {
            for (Pooling2D.Pooling2DType type : new Pooling2D.Pooling2DType[]{Pooling2D.Pooling2DType.MAX,
                    Pooling2D.Pooling2DType.AVG}) {
                String ctx = "oneDNN pool BP concurrent dtype=" + dtype + " type=" + type;
                // Per-thread operands: same geometry, different values (sign and scale differ, so the max
                // routing targets differ too).
                List<INDArray[]> operands = new ArrayList<>();
                List<INDArray[]> expected = new ArrayList<>();
                for (int t = 0; t < threads; ++t) {
                    float scale = t == 0 ? 1f : -0.75f;
                    INDArray x = randomish(dtype, xShape, 1f).muli(scale);
                    INDArray g = randomish(dtype, gShape, 0.5f).muli(scale * 1.5f);
                    operands.add(new INDArray[]{x, g});
                    expected.add(nativeEager(sd -> poolBpGraph(sd, sd.constant("input", x.dup()),
                            sd.constant("gradOut", g.dup()), type)));
                }
                // The global switches are set once, on this thread, around the whole concurrent phase.
                boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
                boolean previousHelpers = Nd4j.getEnvironment().helpersAllowed();
                InferenceSession.setDynamicShapePlanEnabled(true);
                Nd4j.getEnvironment().allowHelpers(false);
                ExecutorService executor = Executors.newFixedThreadPool(threads);
                try (SameDiff sd = SameDiff.create()) {
                    SDVariable input = sd.placeHolder("input", dtype, xShape);
                    SDVariable gradOut = sd.placeHolder("gradOut", dtype, gShape);
                    SDVariable[] outs = poolBpGraph(sd, input, gradOut, type);
                    sd.setDspNativeAutoCompileEnabled(true);
                    sd.setGraphExecutionMode(GraphExecutionMode.ONEDNN);
                    // Warm the shared plan on this thread so both workers replay the same compiled plan.
                    for (int warm = 0; warm < 3; ++warm) {
                        compareAll(expected.get(0), fetch(outs, sd.output(
                                Map.of("input", operands.get(0)[0], "gradOut", operands.get(0)[1]), names(outs))),
                                ctx + " warmup");
                    }
                    DspHandle handle = sd.dsp();
                    int compiledWindows = 0;
                    for (int s = 0; s < handle.numSegments(); ++s) {
                        JsonObject audit = new JsonParser().parse(handle.segmentCompilationAudit(s)).getAsJsonObject();
                        assertTrue(audit.get("compiledByBackend").getAsString().contains("OneDNN"), ctx + " " + audit);
                        for (JsonElement item : audit.getAsJsonArray("operations")) {
                            JsonObject op = item.getAsJsonObject();
                            assertTrue(op.get("wasCompiled").getAsBoolean(), ctx + " " + op);
                            assertFalse(op.get("isNativeHandled").getAsBoolean(), ctx + " " + op);
                            ++compiledWindows;
                        }
                    }
                    assertTrue(compiledWindows > 0, ctx + ": native supply is not oneDNN window compilation");
                    CountDownLatch start = new CountDownLatch(1);
                    List<Future<List<INDArray[]>>> futures = new ArrayList<>();
                    for (int t = 0; t < threads; ++t) {
                        final INDArray[] mine = operands.get(t);
                        futures.add(executor.submit(() -> {
                            start.await();
                            List<INDArray[]> results = new ArrayList<>();
                            for (int step = 0; step < steps; ++step) {
                                results.add(fetch(outs, sd.output(
                                        Map.of("input", mine[0], "gradOut", mine[1]), names(outs))));
                            }
                            return results;
                        }));
                    }
                    start.countDown();
                    for (int t = 0; t < threads; ++t) {
                        List<INDArray[]> results = futures.get(t).get(120, TimeUnit.SECONDS);
                        for (int step = 0; step < steps; ++step) {
                            compareAll(expected.get(t), results.get(step), ctx + " thread=" + t + " step=" + step);
                        }
                    }
                } finally {
                    executor.shutdownNow();
                    Nd4j.getEnvironment().allowHelpers(previousHelpers);
                    InferenceSession.setDynamicShapePlanEnabled(previousDsp);
                }
            }
        }
    }

    @ParameterizedTest(name = "avgpool2d Vulkan {0}")
    @MethodSource("dtypes")
    void avgpool2dVulkan(DataType dtype) {
        assumeTrue(isVulkanBackend(), "Vulkan backend not active for avgpool2d");
        for (Pooling2D.Divisor divisor : new Pooling2D.Divisor[]{Pooling2D.Divisor.INCLUDE_PADDING, Pooling2D.Divisor.EXCLUDE_PADDING}) {
            INDArray[] expected = nativeEager(sd -> avgpool2dOutputs(sd, dtype, divisor));
            INDArray[] actual = runVulkanPinned(sd -> avgpool2dOutputs(sd, dtype, divisor),
                    "avgpool2d Vulkan dtype=" + dtype + " divisor=" + divisor);
            compareAll(expected, actual, "avgpool2d Vulkan dtype=" + dtype + " divisor=" + divisor);
        }
    }

    @ParameterizedTest(name = "avgpool2d Triton {0}")
    @MethodSource("dtypes")
    void avgpool2dTriton(DataType dtype) {
        assumeTrue(tritonAvailable(), "Triton: not available in this backend/JVM");
        for (Pooling2D.Divisor divisor : new Pooling2D.Divisor[]{Pooling2D.Divisor.INCLUDE_PADDING, Pooling2D.Divisor.EXCLUDE_PADDING}) {
            INDArray[] expected = nativeEager(sd -> avgpool2dOutputs(sd, dtype, divisor));
            INDArray[] actual = runTriton(sd -> avgpool2dOutputs(sd, dtype, divisor), "avgpool2d");
            compareAll(expected, actual, "avgpool2d Triton dtype=" + dtype + " divisor=" + divisor);
        }
    }

    @Test
    void avgpool2dCpuMlirSkipped() {
        assumeTrue(false, "CPU-MLIR: CONVOLUTION category has no CPU-MLIR consumer yet");
    }

    @ParameterizedTest(name = "avgpool2d_bp Vulkan {0}")
    @MethodSource("dtypes")
    void avgpool2dBpVulkan(DataType dtype) {
        assumeTrue(isVulkanBackend(), "Vulkan backend not active for avgpool2d_bp");
        for (Pooling2D.Divisor divisor : new Pooling2D.Divisor[]{Pooling2D.Divisor.INCLUDE_PADDING, Pooling2D.Divisor.EXCLUDE_PADDING}) {
            INDArray[] expected = nativeEager(sd -> avgpool2dBpOutputs(sd, dtype, divisor));
            INDArray[] actual = runVulkanPinned(sd -> avgpool2dBpOutputs(sd, dtype, divisor),
                    "avgpool2d_bp Vulkan dtype=" + dtype + " divisor=" + divisor);
            compareAll(expected, actual, "avgpool2d_bp Vulkan dtype=" + dtype + " divisor=" + divisor);
        }
    }

    @ParameterizedTest(name = "avgpool2d_bp Triton {0}")
    @MethodSource("dtypes")
    void avgpool2dBpTriton(DataType dtype) {
        assumeTrue(tritonAvailable(), "Triton: not available in this backend/JVM");
        for (Pooling2D.Divisor divisor : new Pooling2D.Divisor[]{Pooling2D.Divisor.INCLUDE_PADDING, Pooling2D.Divisor.EXCLUDE_PADDING}) {
            INDArray[] expected = nativeEager(sd -> avgpool2dBpOutputs(sd, dtype, divisor));
            INDArray[] actual = runTriton(sd -> avgpool2dBpOutputs(sd, dtype, divisor), "avgpool2d_bp");
            compareAll(expected, actual, "avgpool2d_bp Triton dtype=" + dtype + " divisor=" + divisor);
        }
    }

    @Test
    void avgpool2dBpCpuMlirSkipped() {
        assumeTrue(false, "CPU-MLIR: CONVOLUTION category has no CPU-MLIR consumer yet");
    }

    // ======================================================================
    // 6b. avgpool2d_bp -- EXCLUDE_PADDING divisor under explicit (VALID-mode)
    //     padding, distinct from section 6's SAME-mode auto-padding.
    // ======================================================================

    private static final long BS6B = 1, IC6B = 1, IH6B = 5, IW6B = 5, K6B = 3, S6B = 2, P6B = 1;

    private static SDVariable[] avgpool2dExplicitPadBpOutputs(SameDiff sd, DataType dtype, Pooling2D.Divisor divisor) {
        long oH = (IH6B + 2 * P6B - K6B) / S6B + 1, oW = (IW6B + 2 * P6B - K6B) / S6B + 1;
        SDVariable input = sd.constant("input", randomish(dtype, new long[]{BS6B, IC6B, IH6B, IW6B}, 1f));
        SDVariable gradOut = sd.constant("gradOut", randomish(dtype, new long[]{BS6B, IC6B, oH, oW}, 0.5f));
        Pooling2DConfig cfg = Pooling2DConfig.builder().kH(K6B).kW(K6B).sH(S6B).sW(S6B).pH(P6B).pW(P6B)
                .paddingMode(PaddingMode.VALID).isNHWC(false).divisor(divisor).type(Pooling2D.Pooling2DType.AVG).build();
        return new Pooling2DDerivative(sd, new SDVariable[]{input, gradOut}, cfg).outputVariables();
    }

    @Test
    void avgpool2dBpExplicitPadVulkan() {
        assumeTrue(isVulkanBackend(), "Vulkan backend not active for avgpool2d_bp (explicit pad)");
        for (DataType dtype : new DataType[]{DataType.DOUBLE, DataType.FLOAT}) {
            for (Pooling2D.Divisor divisor : new Pooling2D.Divisor[]{Pooling2D.Divisor.INCLUDE_PADDING, Pooling2D.Divisor.EXCLUDE_PADDING}) {
                INDArray[] expected = nativeEager(sd -> avgpool2dExplicitPadBpOutputs(sd, dtype, divisor));
                INDArray[] actual = runVulkanPinned(sd -> avgpool2dExplicitPadBpOutputs(sd, dtype, divisor),
                        "avgpool2d_bp Vulkan dtype=" + dtype + " divisor=" + divisor + " (explicit pad)");
                compareAll(expected, actual, "avgpool2d_bp Vulkan dtype=" + dtype + " divisor=" + divisor + " (explicit pad)");
            }
        }
    }

    @ParameterizedTest(name = "avgpool2d_bp explicit-pad Triton {0}")
    @MethodSource("dtypes")
    void avgpool2dBpExplicitPadTriton(DataType dtype) {
        assumeTrue(tritonAvailable(), "Triton: not available in this backend/JVM");
        for (Pooling2D.Divisor divisor : new Pooling2D.Divisor[]{Pooling2D.Divisor.INCLUDE_PADDING, Pooling2D.Divisor.EXCLUDE_PADDING}) {
            INDArray[] expected = nativeEager(sd -> avgpool2dExplicitPadBpOutputs(sd, dtype, divisor));
            INDArray[] actual = runTriton(sd -> avgpool2dExplicitPadBpOutputs(sd, dtype, divisor), "avgpool2d_bp");
            compareAll(expected, actual, "avgpool2d_bp Triton dtype=" + dtype + " divisor=" + divisor + " (explicit pad)");
        }
    }

    @Test
    void avgpool2dBpExplicitPadCpuMlirSkipped() {
        assumeTrue(false, "CPU-MLIR: CONVOLUTION category has no CPU-MLIR consumer yet");
    }

    // ======================================================================
    // 7. conv3dnew / conv3dnew_bp -- smoke parity (NCDHW, VALID)
    // ======================================================================

    private static final long BS7 = 2, IC7 = 2, ID7 = 5, IH7 = 5, IW7 = 5, K7 = 3, OC7 = 3;

    private static SDVariable[] conv3dOutputs(SameDiff sd, DataType dtype) {
        SDVariable input = sd.constant("input", randomish(dtype, new long[]{BS7, IC7, ID7, IH7, IW7}, 1f));
        SDVariable weights = sd.constant("weights", randomish(dtype, new long[]{K7, K7, K7, IC7, OC7}, 0.2f));
        SDVariable bias = sd.constant("bias", randomish(dtype, new long[]{OC7}, 0.05f));
        Conv3DConfig cfg = Conv3DConfig.builder().kD(K7).kH(K7).kW(K7).sD(1).sH(1).sW(1).pD(0).pH(0).pW(0)
                .dD(1).dH(1).dW(1).biasUsed(true).paddingMode(PaddingMode.VALID).dataFormat(Conv3DConfig.NCDHW).build();
        return new Conv3D(sd, new SDVariable[]{input, weights, bias}, cfg).outputVariables();
    }

    private static SDVariable[] conv3dBpOutputs(SameDiff sd, DataType dtype) {
        long oD = validOutDim(ID7, K7, 1, 1), oH = validOutDim(IH7, K7, 1, 1), oW = validOutDim(IW7, K7, 1, 1);
        SDVariable input = sd.constant("input", randomish(dtype, new long[]{BS7, IC7, ID7, IH7, IW7}, 1f));
        SDVariable weights = sd.constant("weights", randomish(dtype, new long[]{K7, K7, K7, IC7, OC7}, 0.2f));
        SDVariable bias = sd.constant("bias", randomish(dtype, new long[]{OC7}, 0.05f));
        SDVariable gradOut = sd.constant("gradOut", randomish(dtype, new long[]{BS7, OC7, oD, oH, oW}, 0.5f));
        Conv3DConfig cfg = Conv3DConfig.builder().kD(K7).kH(K7).kW(K7).sD(1).sH(1).sW(1).pD(0).pH(0).pW(0)
                .dD(1).dH(1).dW(1).biasUsed(true).paddingMode(PaddingMode.VALID).dataFormat(Conv3DConfig.NCDHW).build();
        return new Conv3DDerivative(sd, new SDVariable[]{input, weights, bias, gradOut}, cfg).outputVariables();
    }

    @Test
    void conv3dnewVulkan() {
        assumeTrue(isVulkanBackend(), "Vulkan backend not active for conv3dnew");
        for (DataType dtype : new DataType[]{DataType.DOUBLE, DataType.FLOAT}) {
            ContractionReference expected = nativeContraction(sd -> conv3dOutputs(sd, dtype));
            INDArray[] actual = runVulkanPinned(sd -> conv3dOutputs(sd, dtype), "conv3dnew Vulkan dtype=" + dtype);
            compareAll(expected, actual, "conv3dnew Vulkan dtype=" + dtype);
        }
    }

    @ParameterizedTest(name = "conv3dnew Triton {0}")
    @MethodSource("dtypes")
    void conv3dnewTriton(DataType dtype) {
        assumeTrue(tritonAvailable(), "Triton: not available in this backend/JVM");
        ContractionReference expected = nativeContraction(sd -> conv3dOutputs(sd, dtype));
        INDArray[] actual = runTriton(sd -> conv3dOutputs(sd, dtype), "conv3dnew");
        compareAll(expected, actual, "conv3dnew Triton dtype=" + dtype);
    }

    @Test
    void conv3dnewCpuMlirSkipped() {
        assumeTrue(false, "CPU-MLIR: CONVOLUTION category has no CPU-MLIR consumer yet");
    }

    @Test
    void conv3dnewBpVulkan() {
        assumeTrue(isVulkanBackend(), "Vulkan backend not active for conv3dnew_bp");
        for (DataType dtype : new DataType[]{DataType.DOUBLE, DataType.FLOAT}) {
            ContractionReference expected = nativeContraction(sd -> conv3dBpOutputs(sd, dtype));
            INDArray[] actual = runVulkanPinned(sd -> conv3dBpOutputs(sd, dtype), "conv3dnew_bp Vulkan dtype=" + dtype);
            compareAll(expected, actual, "conv3dnew_bp Vulkan dtype=" + dtype);
        }
    }

    @ParameterizedTest(name = "conv3dnew_bp Triton {0}")
    @MethodSource("dtypes")
    void conv3dnewBpTriton(DataType dtype) {
        assumeTrue(tritonAvailable(), "Triton: not available in this backend/JVM");
        ContractionReference expected = nativeContraction(sd -> conv3dBpOutputs(sd, dtype));
        INDArray[] actual = runTriton(sd -> conv3dBpOutputs(sd, dtype), "conv3dnew_bp");
        compareAll(expected, actual, "conv3dnew_bp Triton dtype=" + dtype);
    }

    @Test
    void conv3dnewBpCpuMlirSkipped() {
        assumeTrue(false, "CPU-MLIR: CONVOLUTION category has no CPU-MLIR consumer yet");
    }

    // ======================================================================
    // 8. sconv2d / sconv2d_bp -- depthwise+pointwise separable, smoke parity
    // ======================================================================

    private static final long BS8 = 2, IC8 = 3, IH8 = 6, IW8 = 6, K8 = 3, MC8 = 2, OC8 = 5;

    private static SDVariable[] sconv2dOutputs(SameDiff sd, DataType dtype) {
        SDVariable input = sd.constant("input", randomish(dtype, new long[]{BS8, IC8, IH8, IW8}, 1f));
        SDVariable weightsDepth = sd.constant("weightsDepth", randomish(dtype, new long[]{K8, K8, IC8, MC8}, 0.2f));
        SDVariable weightsPoint = sd.constant("weightsPoint", randomish(dtype, new long[]{1, 1, IC8 * MC8, OC8}, 0.15f));
        SDVariable bias = sd.constant("bias", randomish(dtype, new long[]{OC8}, 0.05f));
        Conv2DConfig cfg = Conv2DConfig.builder().kH(K8).kW(K8).sH(1).sW(1).pH(0).pW(0).dH(1).dW(1)
                .paddingMode(PaddingMode.VALID).dataFormat(Conv2DConfig.NCHW).build();
        return new SConv2D(sd, new SDVariable[]{input, weightsDepth, weightsPoint, bias}, cfg).outputVariables();
    }

    private static SDVariable[] sconv2dBpOutputs(SameDiff sd, DataType dtype) {
        long oH = validOutDim(IH8, K8, 1, 1), oW = validOutDim(IW8, K8, 1, 1);
        SDVariable input = sd.constant("input", randomish(dtype, new long[]{BS8, IC8, IH8, IW8}, 1f));
        SDVariable gradOut = sd.constant("gradOut", randomish(dtype, new long[]{BS8, OC8, oH, oW}, 0.5f));
        SDVariable weightsDepth = sd.constant("weightsDepth", randomish(dtype, new long[]{K8, K8, IC8, MC8}, 0.2f));
        SDVariable weightsPoint = sd.constant("weightsPoint", randomish(dtype, new long[]{1, 1, IC8 * MC8, OC8}, 0.15f));
        SDVariable bias = sd.constant("bias", randomish(dtype, new long[]{OC8}, 0.05f));
        Conv2DConfig cfg = Conv2DConfig.builder().kH(K8).kW(K8).sH(1).sW(1).pH(0).pW(0).dH(1).dW(1)
                .paddingMode(PaddingMode.VALID).dataFormat(Conv2DConfig.NCHW).build();
        // sconv2d_bp native operand order is [input, gradOut, weightsDepth, weightsPoint, bias]
        // (gradOut immediately follows input, ahead of the weights) -- see sconv2d.cpp CUSTOM_OP_IMPL(sconv2d_bp,...).
        return new SConv2DDerivative(sd, new SDVariable[]{input, gradOut, weightsDepth, weightsPoint, bias}, cfg).outputVariables();
    }

    @Test
    void sconv2dVulkan() {
        assumeTrue(isVulkanBackend(), "Vulkan backend not active for sconv2d");
        for (DataType dtype : new DataType[]{DataType.DOUBLE, DataType.FLOAT}) {
            ContractionReference expected = nativeContraction(sd -> sconv2dOutputs(sd, dtype));
            INDArray[] actual = runVulkanPinned(sd -> sconv2dOutputs(sd, dtype), "sconv2d Vulkan dtype=" + dtype);
            compareAll(expected, actual, "sconv2d Vulkan dtype=" + dtype);
        }
    }

    @ParameterizedTest(name = "sconv2d Triton {0}")
    @MethodSource("dtypes")
    void sconv2dTriton(DataType dtype) {
        assumeTrue(tritonAvailable(), "Triton: not available in this backend/JVM");
        ContractionReference expected = nativeContraction(sd -> sconv2dOutputs(sd, dtype));
        INDArray[] actual = runTriton(sd -> sconv2dOutputs(sd, dtype), "sconv2d");
        compareAll(expected, actual, "sconv2d Triton dtype=" + dtype);
    }

    @Test
    void sconv2dCpuMlirSkipped() {
        assumeTrue(false, "CPU-MLIR: CONVOLUTION category has no CPU-MLIR consumer yet");
    }

    @Test
    void sconv2dBpVulkan() {
        assumeTrue(isVulkanBackend(), "Vulkan backend not active for sconv2d_bp");
        for (DataType dtype : new DataType[]{DataType.DOUBLE, DataType.FLOAT}) {
            ContractionReference expected = nativeContraction(sd -> sconv2dBpOutputs(sd, dtype));
            INDArray[] actual = runVulkanPinned(sd -> sconv2dBpOutputs(sd, dtype), "sconv2d_bp Vulkan dtype=" + dtype);
            compareAll(expected, actual, "sconv2d_bp Vulkan dtype=" + dtype);
        }
    }

    @ParameterizedTest(name = "sconv2d_bp Triton {0}")
    @MethodSource("dtypes")
    void sconv2dBpTriton(DataType dtype) {
        assumeTrue(tritonAvailable(), "Triton: not available in this backend/JVM");
        ContractionReference expected = nativeContraction(sd -> sconv2dBpOutputs(sd, dtype));
        INDArray[] actual = runTriton(sd -> sconv2dBpOutputs(sd, dtype), "sconv2d_bp");
        compareAll(expected, actual, "sconv2d_bp Triton dtype=" + dtype);
    }

    @Test
    void sconv2dBpCpuMlirSkipped() {
        assumeTrue(false, "CPU-MLIR: CONVOLUTION category has no CPU-MLIR consumer yet");
    }

    // ======================================================================
    // 9. pooling3d (maxpool3dnew / avgpool3dnew) + their _bp -- smoke parity
    // ======================================================================

    private static final long BS9 = 2, IC9 = 2, ID9 = 4, IH9 = 4, IW9 = 4, K9 = 2;

    private static SDVariable[] pool3dOutputs(SameDiff sd, DataType dtype, Pooling3D.Pooling3DType type) {
        SDVariable input = sd.constant("input", randomish(dtype, new long[]{BS9, IC9, ID9, IH9, IW9}, 1f));
        Pooling3DConfig cfg = Pooling3DConfig.builder().kD(K9).kH(K9).kW(K9).sD(K9).sH(K9).sW(K9)
                .pD(0).pH(0).pW(0).dD(1).dH(1).dW(1).type(type).isSameMode(false).isNCDHW(true).build();
        return type == Pooling3D.Pooling3DType.MAX
                ? new MaxPooling3D(sd, input, cfg).outputVariables()
                : new AvgPooling3D(sd, input, cfg).outputVariables();
    }

    private static SDVariable[] pool3dBpOutputs(SameDiff sd, DataType dtype, Pooling3D.Pooling3DType type) {
        long oD = ID9 / K9, oH = IH9 / K9, oW = IW9 / K9;
        SDVariable input = sd.constant("input", randomish(dtype, new long[]{BS9, IC9, ID9, IH9, IW9}, 1f));
        SDVariable gradOut = sd.constant("gradOut", randomish(dtype, new long[]{BS9, IC9, oD, oH, oW}, 0.5f));
        Pooling3DConfig cfg = Pooling3DConfig.builder().kD(K9).kH(K9).kW(K9).sD(K9).sH(K9).sW(K9)
                .pD(0).pH(0).pW(0).dD(1).dH(1).dW(1).type(type).isSameMode(false).isNCDHW(true).build();
        return new Pooling3DDerivative(sd, new SDVariable[]{input, gradOut}, null, null, false, cfg, type).outputVariables();
    }

    @Test
    void pooling3dVulkan() {
        assumeTrue(isVulkanBackend(), "Vulkan backend not active for pooling3d");
        for (DataType dtype : new DataType[]{DataType.DOUBLE, DataType.FLOAT}) {
            for (Pooling3D.Pooling3DType type : new Pooling3D.Pooling3DType[]{Pooling3D.Pooling3DType.MAX, Pooling3D.Pooling3DType.AVG}) {
                INDArray[] expected = nativeEager(sd -> pool3dOutputs(sd, dtype, type));
                INDArray[] actual = runVulkanPinned(sd -> pool3dOutputs(sd, dtype, type),
                        "pooling3d Vulkan dtype=" + dtype + " type=" + type);
                compareAll(expected, actual, "pooling3d Vulkan dtype=" + dtype + " type=" + type);
            }
        }
    }

    @ParameterizedTest(name = "pooling3d Triton {0}")
    @MethodSource("dtypes")
    void pooling3dTriton(DataType dtype) {
        assumeTrue(tritonAvailable(), "Triton: not available in this backend/JVM");
        for (Pooling3D.Pooling3DType type : new Pooling3D.Pooling3DType[]{Pooling3D.Pooling3DType.MAX, Pooling3D.Pooling3DType.AVG}) {
            String opName = type == Pooling3D.Pooling3DType.MAX ? "maxpool3dnew" : "avgpool3dnew";
            INDArray[] expected = nativeEager(sd -> pool3dOutputs(sd, dtype, type));
            INDArray[] actual = runTriton(sd -> pool3dOutputs(sd, dtype, type), opName);
            compareAll(expected, actual, "pooling3d Triton dtype=" + dtype + " type=" + type);
        }
    }

    @Test
    void pooling3dCpuMlirSkipped() {
        assumeTrue(false, "CPU-MLIR: CONVOLUTION category has no CPU-MLIR consumer yet");
    }

    @Test
    void pooling3dBpVulkan() {
        assumeTrue(isVulkanBackend(), "Vulkan backend not active for pooling3d_bp");
        for (DataType dtype : new DataType[]{DataType.DOUBLE, DataType.FLOAT}) {
            for (Pooling3D.Pooling3DType type : new Pooling3D.Pooling3DType[]{Pooling3D.Pooling3DType.MAX, Pooling3D.Pooling3DType.AVG}) {
                INDArray[] expected = nativeEager(sd -> pool3dBpOutputs(sd, dtype, type));
                INDArray[] actual = runVulkanPinned(sd -> pool3dBpOutputs(sd, dtype, type),
                        "pooling3d_bp Vulkan dtype=" + dtype + " type=" + type);
                compareAll(expected, actual, "pooling3d_bp Vulkan dtype=" + dtype + " type=" + type);
            }
        }
    }

    @ParameterizedTest(name = "pooling3d_bp Triton {0}")
    @MethodSource("dtypes")
    void pooling3dBpTriton(DataType dtype) {
        assumeTrue(tritonAvailable(), "Triton: not available in this backend/JVM");
        for (Pooling3D.Pooling3DType type : new Pooling3D.Pooling3DType[]{Pooling3D.Pooling3DType.MAX, Pooling3D.Pooling3DType.AVG}) {
            String opName = type == Pooling3D.Pooling3DType.MAX ? "maxpool3dnew_bp" : "avgpool3dnew_bp";
            INDArray[] expected = nativeEager(sd -> pool3dBpOutputs(sd, dtype, type));
            INDArray[] actual = runTriton(sd -> pool3dBpOutputs(sd, dtype, type), opName);
            compareAll(expected, actual, "pooling3d_bp Triton dtype=" + dtype + " type=" + type);
        }
    }

    @Test
    void pooling3dBpCpuMlirSkipped() {
        assumeTrue(false, "CPU-MLIR: CONVOLUTION category has no CPU-MLIR consumer yet");
    }

    // ======================================================================
    // 9b. avgpool3dnew_bp -- exclude-pad divisor at padded borders. Pooling3D
    //     always emits "exclude padding from average count" (Pooling3D.java,
    //     addIArgument(0)); the previous smoke test (section 9) used
    //     stride == kernel with zero padding, where exclude-pad and
    //     include-pad are numerically indistinguishable, so it never
    //     exercised the divisor's border behavior at all.
    // ======================================================================

    private static final long BS9B = 1, IC9B = 1, ID9B = 5, IH9B = 5, IW9B = 5, K9B = 3, S9B = 2, P9B = 1;

    private static SDVariable[] avgpool3dPaddedBpOutputs(SameDiff sd, DataType dtype) {
        long oD = (ID9B + 2 * P9B - K9B) / S9B + 1;
        long oH = (IH9B + 2 * P9B - K9B) / S9B + 1;
        long oW = (IW9B + 2 * P9B - K9B) / S9B + 1;
        SDVariable input = sd.constant("input", randomish(dtype, new long[]{BS9B, IC9B, ID9B, IH9B, IW9B}, 1f));
        SDVariable gradOut = sd.constant("gradOut", randomish(dtype, new long[]{BS9B, IC9B, oD, oH, oW}, 0.5f));
        Pooling3DConfig cfg = Pooling3DConfig.builder().kD(K9B).kH(K9B).kW(K9B).sD(S9B).sH(S9B).sW(S9B)
                .pD(P9B).pH(P9B).pW(P9B).dD(1).dH(1).dW(1).type(Pooling3D.Pooling3DType.AVG)
                .isSameMode(false).isNCDHW(true).build();
        return new Pooling3DDerivative(sd, new SDVariable[]{input, gradOut}, null, null, false, cfg,
                Pooling3D.Pooling3DType.AVG).outputVariables();
    }

    @Test
    void avgpool3dnewBpPaddedVulkan() {
        assumeTrue(isVulkanBackend(), "Vulkan backend not active for avgpool3dnew_bp (padded)");
        for (DataType dtype : new DataType[]{DataType.DOUBLE, DataType.FLOAT}) {
            INDArray[] expected = nativeEager(sd -> avgpool3dPaddedBpOutputs(sd, dtype));
            INDArray[] actual = runVulkanPinned(sd -> avgpool3dPaddedBpOutputs(sd, dtype),
                    "avgpool3dnew_bp Vulkan dtype=" + dtype + " (padded border)");
            compareAll(expected, actual, "avgpool3dnew_bp Vulkan dtype=" + dtype + " (padded border)");
        }
    }

    @ParameterizedTest(name = "avgpool3dnew_bp padded Triton {0}")
    @MethodSource("dtypes")
    void avgpool3dnewBpPaddedTriton(DataType dtype) {
        assumeTrue(tritonAvailable(), "Triton: not available in this backend/JVM");
        INDArray[] expected = nativeEager(sd -> avgpool3dPaddedBpOutputs(sd, dtype));
        INDArray[] actual = runTriton(sd -> avgpool3dPaddedBpOutputs(sd, dtype), "avgpool3dnew_bp");
        compareAll(expected, actual, "avgpool3dnew_bp Triton dtype=" + dtype + " (padded border)");
    }

    @Test
    void avgpool3dnewBpPaddedCpuMlirSkipped() {
        assumeTrue(false, "CPU-MLIR: CONVOLUTION category has no CPU-MLIR consumer yet");
    }

    // ======================================================================
    // 9c. maxpool3dnew_bp -- overlapping windows (stride < kernel), tie, NaN,
    //     -inf, and explicit padding at borders; HALF/BF16/FLOAT/DOUBLE. The
    //     previous pooling3d_bp smoke test (section 9) used stride == kernel,
    //     which has no overlap and never exercised the two-pass argmax-scratch
    //     accumulation this task adds for the rank-3 case.
    // ======================================================================

    private static final long BS9C = 1, IC9C = 1, ID9C = 5, IH9C = 5, IW9C = 5, K9C = 3, S9C = 2, P9C = 1;

    private static int idx9c(long d, long h, long w) {
        return (int) (d * IH9C * IW9C + h * IW9C + w);
    }

    /** 5x5x5, single channel. (0,0,0) and (1,1,1) tie for the max of the window at output
     *  position (0,0,0); (1,1,1) also sits at the shared corner of several overlapping windows
     *  under kernel=3/stride=2/pad=1, so a number of those windows pick it as their unique or
     *  tied winner -- the backward pass must accumulate every one of them into
     *  gradInput[1,1,1], in native's own order, for a bit-exact result. (2,2,3) carries a NaN
     *  and (4,4,0) carries -Infinity, each beside an unambiguous finite max, so neither must
     *  ever win no matter how its bit pattern compares. */
    private static INDArray maxpool3dOverlapInput(DataType dtype) {
        int n = (int) (ID9C * IH9C * IW9C);
        float[] data = new float[n];
        for (int i = 0; i < n; i++) data[i] = i + 1f;
        data[idx9c(0, 0, 0)] = 999f;
        data[idx9c(1, 1, 1)] = 999f;
        data[idx9c(2, 2, 3)] = Float.NaN;
        data[idx9c(4, 4, 0)] = Float.NEGATIVE_INFINITY;
        return Nd4j.createFromArray(data).reshape(new long[]{BS9C, IC9C, ID9C, IH9C, IW9C}).castTo(dtype);
    }

    private static SDVariable[] maxpool3dOverlapBpOutputs(SameDiff sd, DataType dtype) {
        long oD = (ID9C + 2 * P9C - K9C) / S9C + 1;
        long oH = (IH9C + 2 * P9C - K9C) / S9C + 1;
        long oW = (IW9C + 2 * P9C - K9C) / S9C + 1;
        SDVariable input = sd.constant("input", maxpool3dOverlapInput(dtype));
        SDVariable gradOut = sd.constant("gradOut", randomish(dtype, new long[]{BS9C, IC9C, oD, oH, oW}, 0.5f));
        Pooling3DConfig cfg = Pooling3DConfig.builder().kD(K9C).kH(K9C).kW(K9C).sD(S9C).sH(S9C).sW(S9C)
                .pD(P9C).pH(P9C).pW(P9C).dD(1).dH(1).dW(1).type(Pooling3D.Pooling3DType.MAX)
                .isSameMode(false).isNCDHW(true).build();
        return new Pooling3DDerivative(sd, new SDVariable[]{input, gradOut}, null, null, false, cfg,
                Pooling3D.Pooling3DType.MAX).outputVariables();
    }

    @Test
    void maxpool3dnewBpOverlapVulkan() {
        assumeTrue(isVulkanBackend(), "Vulkan backend not active for maxpool3dnew_bp (overlap)");
        for (DataType dtype : new DataType[]{DataType.HALF, DataType.BFLOAT16, DataType.FLOAT, DataType.DOUBLE}) {
            INDArray[] expected = nativeEager(sd -> maxpool3dOverlapBpOutputs(sd, dtype));
            INDArray[] actual = runVulkanPinned(sd -> maxpool3dOverlapBpOutputs(sd, dtype),
                    "maxpool3dnew_bp Vulkan dtype=" + dtype + " (overlap+tie+NaN+-inf+pad)");
            compareAll(expected, actual, "maxpool3dnew_bp Vulkan dtype=" + dtype + " (overlap+tie+NaN+-inf+pad)");
        }
    }

    @ParameterizedTest(name = "maxpool3dnew_bp overlap Triton {0}")
    @MethodSource("maxpoolBpDtypes")
    void maxpool3dnewBpOverlapTriton(DataType dtype) {
        assumeTrue(tritonAvailable(), "Triton: not available in this backend/JVM");
        INDArray[] expected = nativeEager(sd -> maxpool3dOverlapBpOutputs(sd, dtype));
        INDArray[] actual = runTriton(sd -> maxpool3dOverlapBpOutputs(sd, dtype), "maxpool3dnew_bp");
        compareAll(expected, actual, "maxpool3dnew_bp Triton dtype=" + dtype + " (overlap+tie+NaN+-inf+pad)");
    }

    @Test
    void maxpool3dnewBpOverlapCpuMlirSkipped() {
        assumeTrue(false, "CPU-MLIR: CONVOLUTION category has no CPU-MLIR consumer yet");
    }

    // ======================================================================
    // 10. maxpool3dnew/avgpool3dnew(+bp) -- Vulkan rank-5 admission sweep:
    //     data format (NCDHW/NDHWC), dilation (1,2), padding mode (VALID,
    //     SAME), HALF/BF16/FLOAT/DOUBLE, MAX/AVG. Each case is held to the
    //     central registry's Vulkan coverage verdict for its row
    //     (runVulkanPinned): an EMIT row must reach a Vulkan-lowered
    //     kernel on this backend. The section 9
    //     smoke test above only exercises kernel == stride everywhere, no
    //     dilation, channels-first -- this sweep additionally covers
    //     dilation, non-matching kernel/stride, and channels-last.
    //     "Ceil mode" has no corresponding IArg in this op
    //     family (avgpool3d.cpp's INT_ARG layout has no separate ceil flag),
    //     so the padding-mode axis (VALID vs TF-ceil SAME) stands in for it.
    // ======================================================================

    private static final long BS10 = 2, IC10 = 2, ID10 = 6, IH10 = 6, IW10 = 6, K10 = 2;

    private static SDVariable[] pool3dSweepOutputs(SameDiff sd, DataType dtype, Pooling3D.Pooling3DType type,
            boolean ncdhw, long dil, boolean sameMode) {
        long[] inShape = ncdhw ? new long[]{BS10, IC10, ID10, IH10, IW10} : new long[]{BS10, ID10, IH10, IW10, IC10};
        SDVariable input = sd.constant("input", randomish(dtype, inShape, 1f));
        Pooling3DConfig cfg = Pooling3DConfig.builder().kD(K10).kH(K10).kW(K10).sD(K10).sH(K10).sW(K10)
                .pD(0).pH(0).pW(0).dD(dil).dH(dil).dW(dil).type(type)
                .isSameMode(sameMode).isNCDHW(ncdhw).build();
        return type == Pooling3D.Pooling3DType.MAX
                ? new MaxPooling3D(sd, input, cfg).outputVariables()
                : new AvgPooling3D(sd, input, cfg).outputVariables();
    }

    private static long[] pool3dSweepOutShape(boolean ncdhw, long dil, boolean sameMode) {
        long oD = sameMode ? sameOutDim(ID10, K10) : validOutDim(ID10, K10, K10, dil);
        long oH = sameMode ? sameOutDim(IH10, K10) : validOutDim(IH10, K10, K10, dil);
        long oW = sameMode ? sameOutDim(IW10, K10) : validOutDim(IW10, K10, K10, dil);
        return ncdhw ? new long[]{BS10, IC10, oD, oH, oW} : new long[]{BS10, oD, oH, oW, IC10};
    }

    private static SDVariable[] pool3dSweepBpOutputs(SameDiff sd, DataType dtype, Pooling3D.Pooling3DType type,
            boolean ncdhw, long dil, boolean sameMode) {
        long[] inShape = ncdhw ? new long[]{BS10, IC10, ID10, IH10, IW10} : new long[]{BS10, ID10, IH10, IW10, IC10};
        long[] outShape = pool3dSweepOutShape(ncdhw, dil, sameMode);
        SDVariable input = sd.constant("input", randomish(dtype, inShape, 1f));
        SDVariable gradOut = sd.constant("gradOut", randomish(dtype, outShape, 0.5f));
        Pooling3DConfig cfg = Pooling3DConfig.builder().kD(K10).kH(K10).kW(K10).sD(K10).sH(K10).sW(K10)
                .pD(0).pH(0).pW(0).dD(dil).dH(dil).dW(dil).type(type)
                .isSameMode(sameMode).isNCDHW(ncdhw).build();
        return new Pooling3DDerivative(sd, new SDVariable[]{input, gradOut}, null, null, false, cfg, type).outputVariables();
    }

    @Test
    void pool3dSweepVulkan() {
        assumeTrue(isVulkanBackend(), "Vulkan backend not active for maxpool3dnew/avgpool3dnew (rank/format/dilation sweep)");
        for (Pooling3D.Pooling3DType type : new Pooling3D.Pooling3DType[]{Pooling3D.Pooling3DType.MAX, Pooling3D.Pooling3DType.AVG}) {
            for (boolean ncdhw : new boolean[]{true, false}) {
                for (long dil : new long[]{1, 2}) {
                    for (boolean sameMode : new boolean[]{false, true}) {
                        for (DataType dtype : new DataType[]{DataType.HALF, DataType.BFLOAT16, DataType.FLOAT, DataType.DOUBLE}) {
                            INDArray[] expected = nativeEager(sd -> pool3dSweepOutputs(sd, dtype, type, ncdhw, dil, sameMode));
                            INDArray[] actual = runVulkanPinned(sd -> pool3dSweepOutputs(sd, dtype, type, ncdhw, dil, sameMode),
                                    "pool3d sweep Vulkan type=" + type + " ncdhw=" + ncdhw
                                            + " dil=" + dil + " sameMode=" + sameMode + " dtype=" + dtype);
                            compareAll(expected, actual, "pool3d sweep Vulkan type=" + type + " ncdhw=" + ncdhw
                                    + " dil=" + dil + " sameMode=" + sameMode + " dtype=" + dtype);
                        }
                    }
                }
            }
        }
    }

    @ParameterizedTest(name = "pool3d sweep Triton {0}")
    @MethodSource("dtypes")
    void pool3dSweepTriton(DataType dtype) {
        assumeTrue(tritonAvailable(), "Triton: not available in this backend/JVM");
        for (Pooling3D.Pooling3DType type : new Pooling3D.Pooling3DType[]{Pooling3D.Pooling3DType.MAX, Pooling3D.Pooling3DType.AVG}) {
            for (boolean ncdhw : new boolean[]{true, false}) {
                for (long dil : new long[]{1, 2}) {
                    for (boolean sameMode : new boolean[]{false, true}) {
                        String opName = type == Pooling3D.Pooling3DType.MAX ? "maxpool3dnew" : "avgpool3dnew";
                        INDArray[] expected = nativeEager(sd -> pool3dSweepOutputs(sd, dtype, type, ncdhw, dil, sameMode));
                        INDArray[] actual = runTriton(sd -> pool3dSweepOutputs(sd, dtype, type, ncdhw, dil, sameMode), opName);
                        compareAll(expected, actual, "pool3d sweep Triton type=" + type + " ncdhw=" + ncdhw
                                + " dil=" + dil + " sameMode=" + sameMode + " dtype=" + dtype);
                    }
                }
            }
        }
    }

    @Test
    void pool3dSweepCpuMlirSkipped() {
        assumeTrue(false, "CPU-MLIR: CONVOLUTION category has no CPU-MLIR consumer yet");
    }

    @Test
    void pool3dSweepBpVulkan() {
        assumeTrue(isVulkanBackend(), "Vulkan backend not active for maxpool3dnew_bp/avgpool3dnew_bp (rank/format/dilation sweep)");
        for (Pooling3D.Pooling3DType type : new Pooling3D.Pooling3DType[]{Pooling3D.Pooling3DType.MAX, Pooling3D.Pooling3DType.AVG}) {
            for (boolean ncdhw : new boolean[]{true, false}) {
                for (long dil : new long[]{1, 2}) {
                    for (boolean sameMode : new boolean[]{false, true}) {
                        for (DataType dtype : new DataType[]{DataType.HALF, DataType.BFLOAT16, DataType.FLOAT, DataType.DOUBLE}) {
                            INDArray[] expected = nativeEager(sd -> pool3dSweepBpOutputs(sd, dtype, type, ncdhw, dil, sameMode));
                            INDArray[] actual = runVulkanPinned(sd -> pool3dSweepBpOutputs(sd, dtype, type, ncdhw, dil, sameMode),
                                    "pool3d_bp sweep Vulkan type=" + type + " ncdhw=" + ncdhw
                                            + " dil=" + dil + " sameMode=" + sameMode + " dtype=" + dtype);
                            compareAll(expected, actual, "pool3d_bp sweep Vulkan type=" + type + " ncdhw=" + ncdhw
                                    + " dil=" + dil + " sameMode=" + sameMode + " dtype=" + dtype);
                        }
                    }
                }
            }
        }
    }

    @ParameterizedTest(name = "pool3d_bp sweep Triton {0}")
    @MethodSource("dtypes")
    void pool3dSweepBpTriton(DataType dtype) {
        assumeTrue(tritonAvailable(), "Triton: not available in this backend/JVM");
        for (Pooling3D.Pooling3DType type : new Pooling3D.Pooling3DType[]{Pooling3D.Pooling3DType.MAX, Pooling3D.Pooling3DType.AVG}) {
            for (boolean ncdhw : new boolean[]{true, false}) {
                for (long dil : new long[]{1, 2}) {
                    for (boolean sameMode : new boolean[]{false, true}) {
                        String opName = type == Pooling3D.Pooling3DType.MAX ? "maxpool3dnew_bp" : "avgpool3dnew_bp";
                        INDArray[] expected = nativeEager(sd -> pool3dSweepBpOutputs(sd, dtype, type, ncdhw, dil, sameMode));
                        INDArray[] actual = runTriton(sd -> pool3dSweepBpOutputs(sd, dtype, type, ncdhw, dil, sameMode), opName);
                        compareAll(expected, actual, "pool3d_bp sweep Triton type=" + type + " ncdhw=" + ncdhw
                                + " dil=" + dil + " sameMode=" + sameMode + " dtype=" + dtype);
                    }
                }
            }
        }
    }

    @Test
    void pool3dSweepBpCpuMlirSkipped() {
        assumeTrue(false, "CPU-MLIR: CONVOLUTION category has no CPU-MLIR consumer yet");
    }

    // ======================================================================
    // 11. maxpool2d/avgpool2d(+bp) -- Vulkan+Triton sweep over data format
    //     (NCHW/NHWC) and dilation (1,2), VALID/SAME padding mode, across
    //     HALF/BF16/FLOAT/DOUBLE. The 2D counterpart of section 10 above:
    //     sections 5/6 only ever used isNHWC(false) and dH/dW==1, so NHWC
    //     and dilated pooling windows had zero coverage for maxpool2d/
    //     avgpool2d before this task.
    // ======================================================================

    private static final long BS11 = 2, IC11 = 2, IH11 = 6, IW11 = 6, K11 = 2;

    private static SDVariable[] pool2dSweepOutputs(SameDiff sd, DataType dtype, boolean isMax,
            boolean nchw, long dil, boolean sameMode) {
        long[] inShape = nchw ? new long[]{BS11, IC11, IH11, IW11} : new long[]{BS11, IH11, IW11, IC11};
        SDVariable input = sd.constant("input", randomish(dtype, inShape, 1f));
        Pooling2DConfig cfg = Pooling2DConfig.builder().kH(K11).kW(K11).sH(K11).sW(K11).pH(0).pW(0)
                .dH(dil).dW(dil).paddingMode(sameMode ? PaddingMode.SAME : PaddingMode.VALID)
                .isNHWC(!nchw).build();
        return isMax ? new MaxPooling2D(sd, input, cfg).outputVariables()
                     : new AvgPooling2D(sd, input, cfg).outputVariables();
    }

    private static long[] pool2dSweepOutShape(boolean nchw, long dil, boolean sameMode) {
        long oH = sameMode ? sameOutDim(IH11, K11) : validOutDim(IH11, K11, K11, dil);
        long oW = sameMode ? sameOutDim(IW11, K11) : validOutDim(IW11, K11, K11, dil);
        return nchw ? new long[]{BS11, IC11, oH, oW} : new long[]{BS11, oH, oW, IC11};
    }

    private static SDVariable[] pool2dSweepBpOutputs(SameDiff sd, DataType dtype, Pooling2D.Pooling2DType type,
            boolean nchw, long dil, boolean sameMode) {
        long[] inShape = nchw ? new long[]{BS11, IC11, IH11, IW11} : new long[]{BS11, IH11, IW11, IC11};
        long[] outShape = pool2dSweepOutShape(nchw, dil, sameMode);
        SDVariable input = sd.constant("input", randomish(dtype, inShape, 1f));
        SDVariable gradOut = sd.constant("gradOut", randomish(dtype, outShape, 0.5f));
        Pooling2DConfig cfg = Pooling2DConfig.builder().kH(K11).kW(K11).sH(K11).sW(K11).pH(0).pW(0)
                .dH(dil).dW(dil).paddingMode(sameMode ? PaddingMode.SAME : PaddingMode.VALID)
                .isNHWC(!nchw).type(type).build();
        return new Pooling2DDerivative(sd, new SDVariable[]{input, gradOut}, cfg).outputVariables();
    }

    @Test
    void pool2dSweepVulkan() {
        assumeTrue(isVulkanBackend(), "Vulkan backend not active for maxpool2d/avgpool2d (format/dilation sweep)");
        for (boolean isMax : new boolean[]{true, false}) {
            for (boolean nchw : new boolean[]{true, false}) {
                for (long dil : new long[]{1, 2}) {
                    for (boolean sameMode : new boolean[]{false, true}) {
                        for (DataType dtype : new DataType[]{DataType.HALF, DataType.BFLOAT16, DataType.FLOAT, DataType.DOUBLE}) {
                            INDArray[] expected = nativeEager(sd -> pool2dSweepOutputs(sd, dtype, isMax, nchw, dil, sameMode));
                            INDArray[] actual = runVulkanPinned(sd -> pool2dSweepOutputs(sd, dtype, isMax, nchw, dil, sameMode),
                                    "pool2d sweep Vulkan isMax=" + isMax + " nchw=" + nchw
                                            + " dil=" + dil + " sameMode=" + sameMode + " dtype=" + dtype);
                            compareAll(expected, actual, "pool2d sweep Vulkan isMax=" + isMax + " nchw=" + nchw
                                    + " dil=" + dil + " sameMode=" + sameMode + " dtype=" + dtype);
                        }
                    }
                }
            }
        }
    }

    @ParameterizedTest(name = "pool2d sweep Triton {0}")
    @MethodSource("dtypes")
    void pool2dSweepTriton(DataType dtype) {
        assumeTrue(tritonAvailable(), "Triton: not available in this backend/JVM");
        for (boolean isMax : new boolean[]{true, false}) {
            for (boolean nchw : new boolean[]{true, false}) {
                for (long dil : new long[]{1, 2}) {
                    for (boolean sameMode : new boolean[]{false, true}) {
                        String opName = isMax ? "maxpool2d" : "avgpool2d";
                        INDArray[] expected = nativeEager(sd -> pool2dSweepOutputs(sd, dtype, isMax, nchw, dil, sameMode));
                        INDArray[] actual = runTriton(sd -> pool2dSweepOutputs(sd, dtype, isMax, nchw, dil, sameMode), opName);
                        compareAll(expected, actual, "pool2d sweep Triton isMax=" + isMax + " nchw=" + nchw
                                + " dil=" + dil + " sameMode=" + sameMode + " dtype=" + dtype);
                    }
                }
            }
        }
    }

    @Test
    void pool2dSweepCpuMlirSkipped() {
        assumeTrue(false, "CPU-MLIR: CONVOLUTION category has no CPU-MLIR consumer yet");
    }

    @Test
    void pool2dSweepBpVulkan() {
        assumeTrue(isVulkanBackend(), "Vulkan backend not active for maxpool2d_bp/avgpool2d_bp (format/dilation sweep)");
        for (Pooling2D.Pooling2DType type : new Pooling2D.Pooling2DType[]{Pooling2D.Pooling2DType.MAX, Pooling2D.Pooling2DType.AVG}) {
            for (boolean nchw : new boolean[]{true, false}) {
                for (long dil : new long[]{1, 2}) {
                    for (boolean sameMode : new boolean[]{false, true}) {
                        for (DataType dtype : new DataType[]{DataType.HALF, DataType.BFLOAT16, DataType.FLOAT, DataType.DOUBLE}) {
                            INDArray[] expected = nativeEager(sd -> pool2dSweepBpOutputs(sd, dtype, type, nchw, dil, sameMode));
                            INDArray[] actual = runVulkanPinned(sd -> pool2dSweepBpOutputs(sd, dtype, type, nchw, dil, sameMode),
                                    "pool2d_bp sweep Vulkan type=" + type + " nchw=" + nchw
                                            + " dil=" + dil + " sameMode=" + sameMode + " dtype=" + dtype);
                            compareAll(expected, actual, "pool2d_bp sweep Vulkan type=" + type + " nchw=" + nchw
                                    + " dil=" + dil + " sameMode=" + sameMode + " dtype=" + dtype);
                        }
                    }
                }
            }
        }
    }

    @ParameterizedTest(name = "pool2d_bp sweep Triton {0}")
    @MethodSource("dtypes")
    void pool2dSweepBpTriton(DataType dtype) {
        assumeTrue(tritonAvailable(), "Triton: not available in this backend/JVM");
        for (Pooling2D.Pooling2DType type : new Pooling2D.Pooling2DType[]{Pooling2D.Pooling2DType.MAX, Pooling2D.Pooling2DType.AVG}) {
            for (boolean nchw : new boolean[]{true, false}) {
                for (long dil : new long[]{1, 2}) {
                    for (boolean sameMode : new boolean[]{false, true}) {
                        String opName = type == Pooling2D.Pooling2DType.MAX ? "maxpool2d_bp" : "avgpool2d_bp";
                        INDArray[] expected = nativeEager(sd -> pool2dSweepBpOutputs(sd, dtype, type, nchw, dil, sameMode));
                        INDArray[] actual = runTriton(sd -> pool2dSweepBpOutputs(sd, dtype, type, nchw, dil, sameMode), opName);
                        compareAll(expected, actual, "pool2d_bp sweep Triton type=" + type + " nchw=" + nchw
                                + " dil=" + dil + " sameMode=" + sameMode + " dtype=" + dtype);
                    }
                }
            }
        }
    }

    @Test
    void pool2dSweepBpCpuMlirSkipped() {
        assumeTrue(false, "CPU-MLIR: CONVOLUTION category has no CPU-MLIR consumer yet");
    }

    // ======================================================================
    // 12. Large-kernel-volume (7x7 / 5x5x5) overlap accumulation-order
    //     bit-exact cases: conv2d_bp, conv3dnew_bp, deconv2d_bp,
    //     avgpool2d_bp and maxpool3dnew_bp/avgpool3dnew_bp.
    // ======================================================================

    private static final long BS12 = 1, IC12 = 2, IH12 = 15, IW12 = 15, KH12 = 7, KW12 = 7, OC12 = 2, S12 = 3;

    private static SDVariable[] conv2dBpOverlapLargeKernelOutputs(SameDiff sd, DataType dtype) {
        long oH = validOutDim(IH12, KH12, S12, 1), oW = validOutDim(IW12, KW12, S12, 1);
        SDVariable input = sd.constant("input", randomish(dtype, new long[]{BS12, IC12, IH12, IW12}, 1f));
        SDVariable weights = sd.constant("weights", randomish(dtype, new long[]{KH12, KW12, IC12, OC12}, 0.2f));
        SDVariable bias = sd.constant("bias", randomish(dtype, new long[]{OC12}, 0.05f));
        SDVariable gradOut = sd.constant("gradOut", randomish(dtype, new long[]{BS12, OC12, oH, oW}, 0.5f));
        Conv2DConfig cfg = Conv2DConfig.builder().kH(KH12).kW(KW12).sH(S12).sW(S12).pH(0).pW(0).dH(1).dW(1)
                .paddingMode(PaddingMode.VALID).dataFormat(Conv2DConfig.NCHW).build();
        return new Conv2DDerivative(sd, new SDVariable[]{input, weights, bias, gradOut}, cfg).outputVariables();
    }

    @ParameterizedTest(name = "conv2d_bp overlap large-kernel Vulkan {0}")
    @MethodSource("dtypes")
    void conv2dBpOverlapLargeKernelVulkan(DataType dtype) {
        assumeTrue(isVulkanBackend(), "Vulkan backend not active for conv2d_bp (overlap large-kernel)");
        ContractionReference expected = nativeContraction(sd -> conv2dBpOverlapLargeKernelOutputs(sd, dtype));
        INDArray[] actual = runVulkanPinned(sd -> conv2dBpOverlapLargeKernelOutputs(sd, dtype),
                "conv2d_bp Vulkan dtype=" + dtype + " (overlap 7x7/stride3)");
        compareAll(expected, actual, "conv2d_bp Vulkan dtype=" + dtype + " (overlap 7x7/stride3)");
    }

    @ParameterizedTest(name = "conv2d_bp overlap large-kernel Triton {0}")
    @MethodSource("dtypes")
    void conv2dBpOverlapLargeKernelTriton(DataType dtype) {
        assumeTrue(tritonAvailable(), "Triton: not available in this backend/JVM");
        ContractionReference expected = nativeContraction(sd -> conv2dBpOverlapLargeKernelOutputs(sd, dtype));
        INDArray[] actual = runTriton(sd -> conv2dBpOverlapLargeKernelOutputs(sd, dtype), "conv2d_bp");
        compareAll(expected, actual, "conv2d_bp Triton dtype=" + dtype + " (overlap 7x7/stride3)");
    }

    @Test
    void conv2dBpOverlapLargeKernelCpuMlirSkipped() {
        assumeTrue(false, "CPU-MLIR: CONVOLUTION category has no CPU-MLIR consumer yet");
    }

    private static final long BS13 = 1, IC13 = 1, ID13 = 11, IH13 = 11, IW13 = 11, K13 = 5, OC13 = 2, S13 = 2;

    private static SDVariable[] conv3dnewBpOverlapLargeKernelOutputs(SameDiff sd, DataType dtype) {
        long oD = validOutDim(ID13, K13, S13, 1), oH = validOutDim(IH13, K13, S13, 1), oW = validOutDim(IW13, K13, S13, 1);
        SDVariable input = sd.constant("input", randomish(dtype, new long[]{BS13, IC13, ID13, IH13, IW13}, 1f));
        SDVariable weights = sd.constant("weights", randomish(dtype, new long[]{K13, K13, K13, IC13, OC13}, 0.2f));
        SDVariable bias = sd.constant("bias", randomish(dtype, new long[]{OC13}, 0.05f));
        SDVariable gradOut = sd.constant("gradOut", randomish(dtype, new long[]{BS13, OC13, oD, oH, oW}, 0.5f));
        Conv3DConfig cfg = Conv3DConfig.builder().kD(K13).kH(K13).kW(K13).sD(S13).sH(S13).sW(S13).pD(0).pH(0).pW(0)
                .dD(1).dH(1).dW(1).biasUsed(true).paddingMode(PaddingMode.VALID).dataFormat(Conv3DConfig.NCDHW).build();
        return new Conv3DDerivative(sd, new SDVariable[]{input, weights, bias, gradOut}, cfg).outputVariables();
    }

    @ParameterizedTest(name = "conv3dnew_bp overlap large-kernel Vulkan {0}")
    @MethodSource("dtypes")
    void conv3dnewBpOverlapLargeKernelVulkan(DataType dtype) {
        assumeTrue(isVulkanBackend(), "Vulkan backend not active for conv3dnew_bp (overlap large-kernel)");
        ContractionReference expected = nativeContraction(sd -> conv3dnewBpOverlapLargeKernelOutputs(sd, dtype));
        INDArray[] actual = runVulkanPinned(sd -> conv3dnewBpOverlapLargeKernelOutputs(sd, dtype),
                "conv3dnew_bp Vulkan dtype=" + dtype + " (overlap 5x5x5/stride2)");
        compareAll(expected, actual, "conv3dnew_bp Vulkan dtype=" + dtype + " (overlap 5x5x5/stride2)");
    }

    @ParameterizedTest(name = "conv3dnew_bp overlap large-kernel Triton {0}")
    @MethodSource("dtypes")
    void conv3dnewBpOverlapLargeKernelTriton(DataType dtype) {
        assumeTrue(tritonAvailable(), "Triton: not available in this backend/JVM");
        ContractionReference expected = nativeContraction(sd -> conv3dnewBpOverlapLargeKernelOutputs(sd, dtype));
        INDArray[] actual = runTriton(sd -> conv3dnewBpOverlapLargeKernelOutputs(sd, dtype), "conv3dnew_bp");
        compareAll(expected, actual, "conv3dnew_bp Triton dtype=" + dtype + " (overlap 5x5x5/stride2)");
    }

    @Test
    void conv3dnewBpOverlapLargeKernelCpuMlirSkipped() {
        assumeTrue(false, "CPU-MLIR: CONVOLUTION category has no CPU-MLIR consumer yet");
    }

    private static final long BS14 = 1, IC14 = 2, IH14 = 6, IW14 = 6, KH14 = 5, KW14 = 5, OC14 = 2;

    private static SDVariable[] deconv2dBpOverlapLargeKernelOutputs(SameDiff sd, DataType dtype, long pad) {
        long oH = deconvOutDim(IH14, KH14, 2, 1, pad), oW = deconvOutDim(IW14, KW14, 2, 1, pad);
        SDVariable input = sd.constant("input", randomish(dtype, new long[]{BS14, IC14, IH14, IW14}, 1f));
        SDVariable weights = sd.constant("weights", randomish(dtype, new long[]{KH14, KW14, OC14, IC14}, 0.2f));
        SDVariable bias = sd.constant("bias", randomish(dtype, new long[]{OC14}, 0.05f));
        SDVariable gradOut = sd.constant("gradOut", randomish(dtype, new long[]{BS14, OC14, oH, oW}, 0.5f));
        DeConv2DConfig cfg = DeConv2DConfig.builder().kH(KH14).kW(KW14).sH(2).sW(2).pH(pad).pW(pad).dH(1).dW(1)
                .isSameMode(false).dataFormat(DeConv2DConfig.NCHW).build();
        return new DeConv2DDerivative(sd, new SDVariable[]{input, weights, bias, gradOut}, cfg).outputVariables();
    }

    @ParameterizedTest(name = "deconv2d_bp overlap large-kernel Vulkan {0}")
    @MethodSource("dtypes")
    void deconv2dBpOverlapLargeKernelVulkan(DataType dtype) {
        assumeTrue(isVulkanBackend(), "Vulkan backend not active for deconv2d_bp (overlap large-kernel)");
        for (long pad : new long[]{0, 1}) {
            ContractionReference expected = nativeContraction(sd -> deconv2dBpOverlapLargeKernelOutputs(sd, dtype, pad));
            INDArray[] actual = runVulkanPinned(sd -> deconv2dBpOverlapLargeKernelOutputs(sd, dtype, pad),
                    "deconv2d_bp Vulkan dtype=" + dtype + " pad=" + pad + " (overlap 5x5/stride2, with bias)");
            compareAll(expected, actual, "deconv2d_bp Vulkan dtype=" + dtype + " pad=" + pad + " (overlap 5x5/stride2, with bias)");
        }
    }

    @ParameterizedTest(name = "deconv2d_bp overlap large-kernel Triton {0}")
    @MethodSource("dtypes")
    void deconv2dBpOverlapLargeKernelTriton(DataType dtype) {
        assumeTrue(tritonAvailable(), "Triton: not available in this backend/JVM");
        for (long pad : new long[]{0, 1}) {
            ContractionReference expected = nativeContraction(sd -> deconv2dBpOverlapLargeKernelOutputs(sd, dtype, pad));
            INDArray[] actual = runTriton(sd -> deconv2dBpOverlapLargeKernelOutputs(sd, dtype, pad), "deconv2d_bp");
            compareAll(expected, actual, "deconv2d_bp Triton dtype=" + dtype + " pad=" + pad + " (overlap 5x5/stride2, with bias)");
        }
    }

    @Test
    void deconv2dBpOverlapLargeKernelCpuMlirSkipped() {
        assumeTrue(false, "CPU-MLIR: CONVOLUTION category has no CPU-MLIR consumer yet");
    }

    private static final long BS15 = 1, IC15 = 1, IH15 = 17, IW15 = 17, K15 = 7, S15 = 3, P15 = 2;

    private static SDVariable[] avgpool2dBpOverlapLargeKernelOutputs(SameDiff sd, DataType dtype, Pooling2D.Divisor divisor) {
        long oH = (IH15 + 2 * P15 - K15) / S15 + 1, oW = (IW15 + 2 * P15 - K15) / S15 + 1;
        SDVariable input = sd.constant("input", randomish(dtype, new long[]{BS15, IC15, IH15, IW15}, 1f));
        SDVariable gradOut = sd.constant("gradOut", randomish(dtype, new long[]{BS15, IC15, oH, oW}, 0.5f));
        Pooling2DConfig cfg = Pooling2DConfig.builder().kH(K15).kW(K15).sH(S15).sW(S15).pH(P15).pW(P15)
                .paddingMode(PaddingMode.VALID).isNHWC(false).divisor(divisor).type(Pooling2D.Pooling2DType.AVG).build();
        return new Pooling2DDerivative(sd, new SDVariable[]{input, gradOut}, cfg).outputVariables();
    }

    @Test
    void avgpool2dBpOverlapLargeKernelVulkan() {
        assumeTrue(isVulkanBackend(), "Vulkan backend not active for avgpool2d_bp (overlap large-kernel)");
        for (DataType dtype : new DataType[]{DataType.DOUBLE, DataType.FLOAT}) {
            for (Pooling2D.Divisor divisor : new Pooling2D.Divisor[]{Pooling2D.Divisor.INCLUDE_PADDING, Pooling2D.Divisor.EXCLUDE_PADDING}) {
                INDArray[] expected = nativeEager(sd -> avgpool2dBpOverlapLargeKernelOutputs(sd, dtype, divisor));
                INDArray[] actual = runVulkanPinned(sd -> avgpool2dBpOverlapLargeKernelOutputs(sd, dtype, divisor),
                        "avgpool2d_bp Vulkan dtype=" + dtype + " divisor=" + divisor + " (overlap 7x7/stride3/pad2)");
                compareAll(expected, actual, "avgpool2d_bp Vulkan dtype=" + dtype + " divisor=" + divisor + " (overlap 7x7/stride3/pad2)");
            }
        }
    }

    @ParameterizedTest(name = "avgpool2d_bp overlap large-kernel Triton {0}")
    @MethodSource("dtypes")
    void avgpool2dBpOverlapLargeKernelTriton(DataType dtype) {
        assumeTrue(tritonAvailable(), "Triton: not available in this backend/JVM");
        for (Pooling2D.Divisor divisor : new Pooling2D.Divisor[]{Pooling2D.Divisor.INCLUDE_PADDING, Pooling2D.Divisor.EXCLUDE_PADDING}) {
            INDArray[] expected = nativeEager(sd -> avgpool2dBpOverlapLargeKernelOutputs(sd, dtype, divisor));
            INDArray[] actual = runTriton(sd -> avgpool2dBpOverlapLargeKernelOutputs(sd, dtype, divisor), "avgpool2d_bp");
            compareAll(expected, actual, "avgpool2d_bp Triton dtype=" + dtype + " divisor=" + divisor + " (overlap 7x7/stride3/pad2)");
        }
    }

    @Test
    void avgpool2dBpOverlapLargeKernelCpuMlirSkipped() {
        assumeTrue(false, "CPU-MLIR: CONVOLUTION category has no CPU-MLIR consumer yet");
    }

    private static final long BS16 = 1, IC16 = 1, ID16 = 11, IH16 = 11, IW16 = 11, K16 = 5, S16 = 2, P16 = 1;

    private static SDVariable[] pool3dBpOverlapLargeKernelOutputs(SameDiff sd, DataType dtype, Pooling3D.Pooling3DType type) {
        long oD = (ID16 + 2 * P16 - K16) / S16 + 1, oH = (IH16 + 2 * P16 - K16) / S16 + 1, oW = (IW16 + 2 * P16 - K16) / S16 + 1;
        SDVariable input = sd.constant("input", randomish(dtype, new long[]{BS16, IC16, ID16, IH16, IW16}, 1f));
        SDVariable gradOut = sd.constant("gradOut", randomish(dtype, new long[]{BS16, IC16, oD, oH, oW}, 0.5f));
        Pooling3DConfig cfg = Pooling3DConfig.builder().kD(K16).kH(K16).kW(K16).sD(S16).sH(S16).sW(S16)
                .pD(P16).pH(P16).pW(P16).dD(1).dH(1).dW(1).type(type).isSameMode(false).isNCDHW(true).build();
        return new Pooling3DDerivative(sd, new SDVariable[]{input, gradOut}, null, null, false, cfg, type).outputVariables();
    }

    @Test
    void pool3dBpOverlapLargeKernelVulkan() {
        assumeTrue(isVulkanBackend(), "Vulkan backend not active for maxpool3dnew_bp/avgpool3dnew_bp (overlap large-kernel)");
        for (Pooling3D.Pooling3DType type : new Pooling3D.Pooling3DType[]{Pooling3D.Pooling3DType.MAX, Pooling3D.Pooling3DType.AVG}) {
            Stream<DataType> axis = type == Pooling3D.Pooling3DType.MAX
                    ? Stream.of(DataType.HALF, DataType.BFLOAT16, DataType.FLOAT, DataType.DOUBLE)
                    : Stream.of(DataType.FLOAT, DataType.DOUBLE);
            for (DataType dtype : axis.toArray(DataType[]::new)) {
                INDArray[] expected = nativeEager(sd -> pool3dBpOverlapLargeKernelOutputs(sd, dtype, type));
                INDArray[] actual = runVulkanPinned(sd -> pool3dBpOverlapLargeKernelOutputs(sd, dtype, type),
                        "pool3d_bp Vulkan type=" + type + " dtype=" + dtype + " (overlap 5x5x5/stride2/pad1)");
                compareAll(expected, actual, "pool3d_bp Vulkan type=" + type + " dtype=" + dtype + " (overlap 5x5x5/stride2/pad1)");
            }
        }
    }

    @ParameterizedTest(name = "pool3d_bp overlap large-kernel Triton {0}")
    @MethodSource("maxpoolBpDtypes")
    void pool3dBpOverlapLargeKernelTriton(DataType dtype) {
        assumeTrue(tritonAvailable(), "Triton: not available in this backend/JVM");
        for (Pooling3D.Pooling3DType type : new Pooling3D.Pooling3DType[]{Pooling3D.Pooling3DType.MAX, Pooling3D.Pooling3DType.AVG}) {
            if (type == Pooling3D.Pooling3DType.AVG && (dtype == DataType.HALF || dtype == DataType.BFLOAT16)) continue;
            String opName = type == Pooling3D.Pooling3DType.MAX ? "maxpool3dnew_bp" : "avgpool3dnew_bp";
            INDArray[] expected = nativeEager(sd -> pool3dBpOverlapLargeKernelOutputs(sd, dtype, type));
            INDArray[] actual = runTriton(sd -> pool3dBpOverlapLargeKernelOutputs(sd, dtype, type), opName);
            compareAll(expected, actual, "pool3d_bp Triton type=" + type + " dtype=" + dtype + " (overlap 5x5x5/stride2/pad1)");
        }
    }

    @Test
    void pool3dBpOverlapLargeKernelCpuMlirSkipped() {
        assumeTrue(false, "CPU-MLIR: CONVOLUTION category has no CPU-MLIR consumer yet");
    }

    // ======================================================================
    // 13. maxpool2d forward -- NaN/-inf/tie-window running-max fold
    //     (kernelspec::maxPoolFold, ConvolutionTemplates.h), and avgpool2d
    //     forward -- INCLUDE_PADDING vs EXCLUDE_PADDING closed-form divisor
    //     (kernelspec::inBoundsTapCount). Sections 5b/9c already exercise
    //     NaN/-inf/tie for maxpool2d_bp/maxpool3dnew_bp's BACKWARD argmax
    //     prepass; this section is the FORWARD-pass counterpart -- the
    //     running max itself (emitMaxPoolForward / Vulkan's convScanWindow),
    //     which section 11's sweep never probes because randomish() never
    //     produces NaN/-inf or an exact tie between two in-window
    //     candidates. Reuses maxpoolOverlapInput (section 5b) verbatim so
    //     the forward and backward passes are tested against the identical
    //     tie/NaN/-inf layout.
    // ======================================================================

    private static final long K17 = 3, S17 = 2, P17 = 1;

    private static SDVariable[] maxpool2dForwardNanTieOutputs(SameDiff sd, DataType dtype) {
        SDVariable input = sd.constant("input", maxpoolOverlapInput(dtype));
        Pooling2DConfig cfg = Pooling2DConfig.builder().kH(K17).kW(K17).sH(S17).sW(S17).pH(P17).pW(P17)
                .paddingMode(PaddingMode.VALID).isNHWC(false).build();
        return new MaxPooling2D(sd, input, cfg).outputVariables();
    }

    @Test
    void maxpool2dForwardNanTieVulkan() {
        assumeTrue(isVulkanBackend(), "Vulkan backend not active for maxpool2d forward (NaN/tie/-inf)");
        for (DataType dtype : new DataType[]{DataType.HALF, DataType.BFLOAT16, DataType.FLOAT, DataType.DOUBLE}) {
            INDArray[] expected = nativeEager(sd -> maxpool2dForwardNanTieOutputs(sd, dtype));
            INDArray[] actual = runVulkanPinned(sd -> maxpool2dForwardNanTieOutputs(sd, dtype),
                    "maxpool2d forward Vulkan dtype=" + dtype + " (NaN+tie+-inf running max)");
            compareAll(expected, actual, "maxpool2d forward Vulkan dtype=" + dtype + " (NaN+tie+-inf running max)");
        }
    }

    @ParameterizedTest(name = "maxpool2d forward NaN/tie Triton {0}")
    @MethodSource("maxpoolBpDtypes")
    void maxpool2dForwardNanTieTriton(DataType dtype) {
        assumeTrue(tritonAvailable(), "Triton: not available in this backend/JVM");
        INDArray[] expected = nativeEager(sd -> maxpool2dForwardNanTieOutputs(sd, dtype));
        INDArray[] actual = runTriton(sd -> maxpool2dForwardNanTieOutputs(sd, dtype), "maxpool2d");
        compareAll(expected, actual, "maxpool2d forward Triton dtype=" + dtype + " (NaN+tie+-inf running max)");
    }

    @Test
    void maxpool2dForwardNanTieCpuMlirSkipped() {
        assumeTrue(false, "CPU-MLIR: CONVOLUTION category has no CPU-MLIR consumer yet");
    }

    // Window dilation, real view strides and pad-divisor semantics
    // must survive the same central window program on every compiled lane.
    private static SDVariable[] centralWindowViewOutputs(SameDiff sd, DataType dtype,
            boolean nhwc, Pooling2D.Divisor divisor) {
        INDArray array = randomish(dtype, new long[]{1, 2, 7, 5}, 1f).permute(0, 1, 3, 2);
        if (nhwc) array = array.permute(0, 2, 3, 1);
        SDVariable input = sd.constant("input", array);
        Pooling2DConfig cfg = Pooling2DConfig.builder().kH(2).kW(3).sH(2).sW(1)
                .dH(2).dW(2).pH(1).pW(2).paddingMode(PaddingMode.VALID)
                .isNHWC(nhwc).divisor(divisor).type(Pooling2D.Pooling2DType.AVG).build();
        return new AvgPooling2D(sd, input, cfg).outputVariables();
    }

    @ParameterizedTest(name = "central window strided/dilated padding {0}")
    @MethodSource("dtypes")
    void centralWindowViewAndDivisorParity(DataType dtype) {
        assumeTrue(isVulkanBackend() || tritonAvailable(), "a compiled window lane is required");
        for (boolean nhwc : new boolean[]{false, true}) {
            for (Pooling2D.Divisor divisor : new Pooling2D.Divisor[]{
                    Pooling2D.Divisor.INCLUDE_PADDING, Pooling2D.Divisor.EXCLUDE_PADDING}) {
                Function<SameDiff, SDVariable[]> build = sd -> centralWindowViewOutputs(sd, dtype, nhwc, divisor);
                INDArray[] expected = nativeEager(build);
                INDArray[] actual = isVulkanBackend()
                        ? runVulkanPinned(build, "central window " + dtype + " NHWC=" + nhwc + " " + divisor)
                        : runTriton(build, "avgpool2d");
                compareAll(expected, actual, "central window " + dtype + " NHWC=" + nhwc + " " + divisor);
            }
        }
    }

    private static final long BS18 = 1, IC18 = 1, IH18 = 5, IW18 = 5, K18 = 3, S18 = 2, P18 = 1;

    private static SDVariable[] avgpool2dForwardPaddingOutputs(SameDiff sd, DataType dtype, Pooling2D.Divisor divisor) {
        SDVariable input = sd.constant("input", randomish(dtype, new long[]{BS18, IC18, IH18, IW18}, 1f));
        Pooling2DConfig cfg = Pooling2DConfig.builder().kH(K18).kW(K18).sH(S18).sW(S18).pH(P18).pW(P18)
                .paddingMode(PaddingMode.VALID).isNHWC(false).divisor(divisor).type(Pooling2D.Pooling2DType.AVG).build();
        return new AvgPooling2D(sd, input, cfg).outputVariables();
    }

    @Test
    void avgpool2dForwardPaddingVulkan() {
        assumeTrue(isVulkanBackend(), "Vulkan backend not active for avgpool2d forward (include/exclude padding)");
        for (DataType dtype : new DataType[]{DataType.DOUBLE, DataType.FLOAT}) {
            for (Pooling2D.Divisor divisor : new Pooling2D.Divisor[]{Pooling2D.Divisor.INCLUDE_PADDING, Pooling2D.Divisor.EXCLUDE_PADDING}) {
                INDArray[] expected = nativeEager(sd -> avgpool2dForwardPaddingOutputs(sd, dtype, divisor));
                INDArray[] actual = runVulkanPinned(sd -> avgpool2dForwardPaddingOutputs(sd, dtype, divisor),
                        "avgpool2d forward Vulkan dtype=" + dtype + " divisor=" + divisor + " (explicit pad)");
                compareAll(expected, actual, "avgpool2d forward Vulkan dtype=" + dtype + " divisor=" + divisor + " (explicit pad)");
            }
        }
    }

    @ParameterizedTest(name = "avgpool2d forward padding Triton {0}")
    @MethodSource("dtypes")
    void avgpool2dForwardPaddingTriton(DataType dtype) {
        assumeTrue(tritonAvailable(), "Triton: not available in this backend/JVM");
        for (Pooling2D.Divisor divisor : new Pooling2D.Divisor[]{Pooling2D.Divisor.INCLUDE_PADDING, Pooling2D.Divisor.EXCLUDE_PADDING}) {
            INDArray[] expected = nativeEager(sd -> avgpool2dForwardPaddingOutputs(sd, dtype, divisor));
            INDArray[] actual = runTriton(sd -> avgpool2dForwardPaddingOutputs(sd, dtype, divisor), "avgpool2d");
            compareAll(expected, actual, "avgpool2d forward Triton dtype=" + dtype + " divisor=" + divisor + " (explicit pad)");
        }
    }

    @Test
    void avgpool2dForwardPaddingCpuMlirSkipped() {
        assumeTrue(false, "CPU-MLIR: CONVOLUTION category has no CPU-MLIR consumer yet");
    }

    // ======================================================================
    // 19. max_pool_with_argmax -- forward pooled value + argmax index dual
    //     output, same tie/NaN window fixture as maxpool2d (first-occurrence
    //     argmax routing; NaN must never win).
    // ======================================================================

    private static SDVariable[] maxPoolWithArgmaxOutputs(SameDiff sd, DataType dtype) {
        SDVariable input = sd.constant("input", maxpoolTieNanInput(dtype));
        Pooling2DConfig cfg = Pooling2DConfig.builder().kH(K5).kW(K5).sH(K5).sW(K5).pH(0).pW(0)
                .paddingMode(PaddingMode.VALID).isNHWC(false).build();
        return new MaxPoolWithArgmax(sd, input, cfg).outputVariables();
    }

    @Test
    void maxPoolWithArgmaxVulkan() {
        assumeTrue(isVulkanBackend(), "Vulkan backend not active for max_pool_with_argmax");
        for (DataType dtype : new DataType[]{DataType.DOUBLE, DataType.FLOAT}) {
            INDArray[] expected = nativeEager(sd -> maxPoolWithArgmaxOutputs(sd, dtype));
            INDArray[] actual = runVulkanPinned(sd -> maxPoolWithArgmaxOutputs(sd, dtype),
                    "max_pool_with_argmax Vulkan dtype=" + dtype + " (tie+NaN window)");
            compareAll(expected, actual, "max_pool_with_argmax Vulkan dtype=" + dtype + " (tie+NaN window)");
        }
    }

    @ParameterizedTest(name = "max_pool_with_argmax Triton {0}")
    @MethodSource("dtypes")
    void maxPoolWithArgmaxTriton(DataType dtype) {
        assumeTrue(tritonAvailable(), "Triton: not available in this backend/JVM");
        INDArray[] expected = nativeEager(sd -> maxPoolWithArgmaxOutputs(sd, dtype));
        INDArray[] actual = runTriton(sd -> maxPoolWithArgmaxOutputs(sd, dtype), "max_pool_with_argmax");
        compareAll(expected, actual, "max_pool_with_argmax Triton dtype=" + dtype + " (tie+NaN window)");
    }

    @Test
    void maxPoolWithArgmaxCpuMlirSkipped() {
        assumeTrue(false, "CPU-MLIR: CONVOLUTION category has no CPU-MLIR consumer yet");
    }

    // ======================================================================
    // 20. col2im_bp -- col2im's adjoint: columns (read only for its own kH/kW,
    //     sizeAt(2)/sizeAt(3)) and gradAtImage (4D, shaped like col2im's own
    //     output) produce dL/dcolumns via im2col(gradAtImage, ...) (col2im.cpp
    //     CUSTOM_OP_IMPL(col2im_bp)).
    // ======================================================================

    private static final long BS20 = 1, IC20 = 2, IH20 = 5, IW20 = 7, KH20 = 3, KW20 = 2, S20 = 1, P20 = 1;
    private static final long OH20 = (IH20 + 2 * P20 - (KH20 - 1) - 1) / S20 + 1;
    private static final long OW20 = (IW20 + 2 * P20 - (KW20 - 1) - 1) / S20 + 1;

    private static SDVariable[] col2imBpOutputs(SameDiff sd, DataType dtype) {
        SDVariable columns = sd.constant("columns",
                randomish(dtype, new long[]{BS20, IC20, KH20, KW20, OH20, OW20}, 1f));
        SDVariable gradAtImage = sd.constant("gradAtImage",
                randomish(dtype, new long[]{BS20, IC20, IH20, IW20}, 0.5f));
        Conv2DConfig config = Conv2DConfig.builder()
                .kH(KH20).kW(KW20).sH(S20).sW(S20).pH(P20).pW(P20).dH(1).dW(1)
                .paddingMode(PaddingMode.VALID).build();
        return new SDVariable[]{new Col2ImBp(sd, columns, gradAtImage, config).outputVariable()};
    }

    @Test
    void col2imBpVulkan() {
        assumeTrue(isVulkanBackend(), "Vulkan backend not active for col2im_bp");
        for (DataType dtype : new DataType[]{DataType.DOUBLE, DataType.FLOAT}) {
            INDArray[] expected = nativeEager(sd -> col2imBpOutputs(sd, dtype));
            INDArray[] actual = runVulkanPinned(sd -> col2imBpOutputs(sd, dtype), "col2im_bp Vulkan dtype=" + dtype);
            compareAll(expected, actual, "col2im_bp Vulkan dtype=" + dtype);
        }
    }

    @ParameterizedTest(name = "col2im_bp Triton {0}")
    @MethodSource("dtypes")
    void col2imBpTriton(DataType dtype) {
        assumeTrue(tritonAvailable(), "Triton: not available in this backend/JVM");
        INDArray[] expected = nativeEager(sd -> col2imBpOutputs(sd, dtype));
        INDArray[] actual = runTriton(sd -> col2imBpOutputs(sd, dtype), "col2im_bp");
        compareAll(expected, actual, "col2im_bp Triton dtype=" + dtype);
    }

    @Test
    void col2imBpCpuMlirSkipped() {
        assumeTrue(false, "CPU-MLIR: CONVOLUTION category has no CPU-MLIR consumer yet");
    }

    // ======================================================================
    // 21. adaptive_maxpool2d_bp_bp -- second-order gradient of
    //     adaptive_maxpool2d_bp w.r.t. its own gradOut (u). Every 2x2 window
    //     below has a genuine two-way tie in x, so a correct lane must sum u
    //     at both tied taps (adaptive_pooling2d_bp_bp.cpp's own two-pass
    //     value-equality gather), never pick a single first-wins tap the way
    //     maxpool2d_bp's own gradient gather does.
    // ======================================================================

    private static final long BS21 = 1, IC21 = 1, IH21 = 4, IW21 = 4, OH21 = 2, OW21 = 2;

    private static INDArray adaptiveBpBpXInput(DataType dtype) {
        float[] data = {
                5f, 5f, 1f, 2f,
                3f, 4f, 2f, 1f,
                1f, 2f, 9f, 9f,
                2f, 1f, 3f, 7f
        };
        return Nd4j.createFromArray(data).reshape(new long[]{BS21, IC21, IH21, IW21}).castTo(dtype);
    }

    private static INDArray adaptiveBpBpUInput(DataType dtype) {
        float[] data = {
                10f, 20f, 30f, 40f,
                50f, 60f, 70f, 80f,
                90f, 100f, 110f, 120f,
                130f, 140f, 150f, 160f
        };
        return Nd4j.createFromArray(data).reshape(new long[]{BS21, IC21, IH21, IW21}).castTo(dtype);
    }

    private static SDVariable[] adaptiveMaxPool2dBpBpOutputs(SameDiff sd, DataType dtype) {
        SDVariable x = sd.constant("x", adaptiveBpBpXInput(dtype));
        SDVariable u = sd.constant("u", adaptiveBpBpUInput(dtype));
        return new SDVariable[]{new AdaptiveMaxPooling2DBpBp(sd, x, u, (int) OH21, (int) OW21, true).outputVariable()};
    }

    @Test
    void adaptiveMaxPool2dBpBpVulkan() {
        assumeTrue(isVulkanBackend(), "Vulkan backend not active for adaptive_maxpool2d_bp_bp");
        for (DataType dtype : new DataType[]{DataType.DOUBLE, DataType.FLOAT}) {
            INDArray[] expected = nativeEager(sd -> adaptiveMaxPool2dBpBpOutputs(sd, dtype));
            INDArray[] actual = runVulkanPinned(sd -> adaptiveMaxPool2dBpBpOutputs(sd, dtype),
                    "adaptive_maxpool2d_bp_bp Vulkan dtype=" + dtype + " (all-windows-tied)");
            compareAll(expected, actual, "adaptive_maxpool2d_bp_bp Vulkan dtype=" + dtype + " (all-windows-tied)");
        }
    }

    @ParameterizedTest(name = "adaptive_maxpool2d_bp_bp Triton {0}")
    @MethodSource("dtypes")
    void adaptiveMaxPool2dBpBpTriton(DataType dtype) {
        assumeTrue(tritonAvailable(), "Triton: not available in this backend/JVM");
        INDArray[] expected = nativeEager(sd -> adaptiveMaxPool2dBpBpOutputs(sd, dtype));
        INDArray[] actual = runTriton(sd -> adaptiveMaxPool2dBpBpOutputs(sd, dtype), "adaptive_maxpool2d_bp_bp");
        compareAll(expected, actual, "adaptive_maxpool2d_bp_bp Triton dtype=" + dtype + " (all-windows-tied)");
    }

    @Test
    void adaptiveMaxPool2dBpBpCpuMlirSkipped() {
        assumeTrue(false, "CPU-MLIR: CONVOLUTION category has no CPU-MLIR consumer yet");
    }
}
