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
 *  *
 *  *  Unless required by applicable law or agreed to in writing, software
 *  *  distributed under the License is distributed on an "AS IS" BASIS,
 *  *  WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 *  *  See the License for the specific language governing permissions and
 *  *  limitations under the License.
 *  *
 *  *  SPDX-License-Identifier: Apache-2.0
 *  *****************************************************************************
 */

package org.eclipse.deeplearning4j.nd4j.autodiff.samediff;

import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.diagnostics.DspDiagnostics;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.enums.WeightsFormat;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.api.ops.OpContext;
import org.nd4j.linalg.api.ops.impl.layers.convolution.Conv1D;
import org.nd4j.linalg.api.ops.impl.layers.convolution.Conv2D;
import org.nd4j.linalg.api.ops.impl.layers.convolution.Conv3D;
import org.nd4j.linalg.api.ops.impl.layers.convolution.config.Conv1DConfig;
import org.nd4j.linalg.api.ops.impl.layers.convolution.config.Conv2DConfig;
import org.nd4j.linalg.api.ops.impl.layers.convolution.config.Conv3DConfig;
import org.nd4j.linalg.api.ops.impl.layers.convolution.config.PaddingMode;
import org.nd4j.linalg.factory.Nd4j;

import java.util.HashMap;
import java.util.Map;
import java.util.stream.Stream;


/**
 * Central GEMM convolution carrier regression (ConvolutionGemmTemplates.h
 * emitConvolutionGemmSchedule): conv1d / conv2d / conv3dnew over FLOAT, HALF, BFLOAT16, DOUBLE.
 *
 * <p>Every case pins TWO contracts at once:
 * <ol>
 *   <li><b>Compiled origin</b> on the CPU_MLIR lane via its {@link RanInLaneStrategy#AUTO_MODE_TAGGED_AUDIT}
 *       proof ({@link LaneUnderTest#executeInLane} + {@link LaneUnderTest#assertEmittedInLane}), so a native
 *       fallback cannot pass silently -- the same doctrine SruCentralContractParityTest pins for SRU.</li>
 *   <li><b>Numerics against a helpers-disabled native oracle</b> (private copies executed through an
 *       {@link OpContext} with {@code allowHelpers(false)}, the exact idiom
 *       SruCentralContractParityTest#nativeSru uses), never vendor/oneDNN helper output.</li>
 * </ol>
 *
 * <p>Dtype scope is the float carrier packet only: FLOAT/HALF/BFLOAT16 currently DECLINE on cpu_mlir
 * before the physical-carrier producer fix (TEMPLATE:CONVOLUTION, recorded cpu_mlir conv1d F32/F16/BF16,
 * conv2d F32/F16/BF16, conv3dnew F32/F16/BF16 cells) and are expected to fail compiled-origin (and run
 * native for numerics) until that fix lands; DOUBLE keeps its existing central admission (CpuKernelExprMetadata
 * keeps DOUBLE contractions on SERIAL_FMA) and must stay numerically green today. The production declared
 * integer/quantized signature sets are intentionally NOT asserted here; the catalog gate checks those
 * source authorities.
 *
 * <p>No case is filtered by dtype or op: a lane/backend that cannot run a case must fail or skip through
 * {@link LaneUnderTest#available()}'s existing hardware gate only -- never a silent return or an
 * admission-only pass.
 */
class ConvCarrierContractRegressionTest {

    private static final long SEED = 20261103L;
    private static final String X = "x";
    private static final String W = "w";
    private static final String B = "b";

    /** conv1d / conv2d / conv3dnew x FLOAT / HALF / BFLOAT16 / DOUBLE = 12 explicit cases. */
    static Stream<Arguments> convCarrierCases() {
        return Stream.of("conv1d", "conv2d", "conv3dnew")
                .flatMap(op -> Stream.of(DataType.FLOAT, DataType.HALF, DataType.BFLOAT16, DataType.DOUBLE)
                        .map(dtype -> Arguments.of(op, dtype)));
    }

    @ParameterizedTest(name = "{0}-{1}-cpuMlirCarrierCompiledOriginAndParity")
    @MethodSource("convCarrierCases")
    void testCpuMlirCarrierCompiledOriginAndParity(String op, DataType dtype) {
        LaneUnderTest lane = LaneUnderTest.CPU_MLIR;
        assumeLaneAvailable(lane);
        Nd4j.getRandom().setSeed(SEED + op.hashCode() + 31L * dtype.ordinal());

        CaseSpec spec = CaseSpec.of(op, dtype);
        // Array lifetime owns the graph's lifetime: x/w/b (and their unchanged-input snapshots)
        // close AFTER the SameDiff instance below, the same ownership the SRU fixture relies on
        // when it hands the originals to sd.var and asserts them unchanged after execution
        // (SruCentralContractParityTest passes weightsArray/biasArray to sd.var and closes them
        // in the caller-owned try-with-resources).
        try (INDArray x = spec.x();
             INDArray w = spec.w();
             INDArray b = spec.bias();
             INDArray xBefore = x.dup();
             INDArray wBefore = w.dup();
             INDArray bBefore = b.dup()) {
            INDArray expected = nativeConvOracle(op, x, w, b, spec);
            try {
                boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
                try (DspDiagnostics.Scope diagnostics = DspDiagnostics.scope(
                        DspDiagnostics.COMPILE | DspDiagnostics.BACKEND | DspDiagnostics.JIT |
                                DspDiagnostics.FALLBACK | DspDiagnostics.GRAPH_REPLAY);
                     SameDiff sd = SameDiff.create()) {
                    InferenceSession.setDynamicShapePlanEnabled(true);
                    DspDiagnostics.clear();
                    SDVariable xVar = sd.placeHolder(X, dtype, spec.xShape);
                    SDVariable wVar = sd.var(W, w);
                    SDVariable bVar = sd.var(B, b);
                    spec.build(sd, xVar, wVar, bVar);

                    Map<String, INDArray> feeds = new HashMap<>();
                    feeds.put(X, x);
                    String context = "cpu_mlir:" + op + ":" + dtype;
                    // sd.output returns a Map; this graph has exactly one output, so use the
                    // dedicated single-output overload that returns the INDArray directly
                    // (SameDiff.outputSingle(Map, String)).
                    INDArray actual = lane.executeInLane(sd, () -> sd.outputSingle(feeds, spec.outputName()),
                            context);
                    try {
                        DynamicCustomOp convSpec = buildConvOp(op, x, w, b, spec);
                        KernelCatalogComparison.assertEngineConvolutionContractionBound(
                                lane, op, convSpec.iArgs(), convSpec.bArgs(), dtype, context + " output",
                                new INDArray[]{x, w, b}, expected, actual, 0);
                        lane.assertEmittedInLane(sd.dsp(), spec.opNameUnderTest(), DspDiagnostics.getJsonReport(),
                                context);
                    } finally {
                        actual.close();
                    }
                    // Before any graph-scoped resource closes (SRU precedent: inputs asserted
                    // unchanged inside the same scope that executed,
                    // SruCentralContractParityTest.java:306-308).
                    assertUnchanged(xBefore, x, context + " mutated x");
                    assertUnchanged(wBefore, w, context + " mutated w");
                    assertUnchanged(bBefore, b, context + " mutated b");
                } finally {
                    InferenceSession.setDynamicShapePlanEnabled(previousDsp);
                }
            } finally {
                expected.close();
            }
        }
    }

    private static void assumeLaneAvailable(LaneUnderTest lane) {
        // Hardware-availability gate ONLY (the fixture has no other skip path); a lane that cannot
        // run must skip with LaneUnderTest's own explanation, never pass silently.
        lane.requireRunnable();
    }

    // Case geometry: one small, non-trivial layout/stride/dilation/bias
    // configuration per op; shapes are independent of every other fixture.
    private static final class CaseSpec {
        final String op;
        final DataType dtype;
        final boolean biasUsed = true;

        final long[] xShape;
        final long[] wShape;
        final long[] bShape;

        final long k1, kH, kW, kD;
        final long s1, sH, sW, sD;
        final long p1, pH, pW, pD;
        final long d1, dH, dW, dD;
        final boolean ncw = true;   // Conv1DConfig.NCW
        final boolean nchw = true;  // Conv2DConfig.NCHW
        final boolean ncdhw = false; // Conv3DConfig.NDHWC exercises the layout axis

        private CaseSpec(String op, DataType dtype) {
            this.op = op;
            this.dtype = dtype;
            switch (op) {
                case "conv1d":
                    // NCW input (1, 4, 9), kernel 3, stride 2, dilation 2, zero padding, bias(4)
                    xShape = new long[]{1, 4, 9};
                    wShape = new long[]{3, 4, 4};
                    bShape = new long[]{4};
                    k1 = 3; s1 = 2; p1 = 0; d1 = 2;
                    kH = kW = kD = sH = sW = sD = pH = pW = pD = dH = dW = dD = 0;
                    break;
                case "conv2d":
                    // NCHW input (1, 3, 8, 7), kernel (2,3), stride (2,1), dilation (1,2), pad (1,0), bias(4)
                    xShape = new long[]{1, 3, 8, 7};
                    wShape = new long[]{4, 3, 2, 3};
                    bShape = new long[]{4};
                    kH = 2; kW = 3; sH = 2; sW = 1; pH = 1; pW = 0; dH = 1; dW = 2;
                    k1 = kD = s1 = sD = p1 = pD = d1 = dD = 0;
                    break;
                case "conv3dnew":
                    // NDHWC input (1, 4, 4, 4, 3), kernel (2,2,2), stride (1,2,1), dilation (1,1,1), pad (1,0,0), bias(3)
                    xShape = new long[]{1, 4, 4, 4, 3};
                    wShape = new long[]{2, 2, 2, 3, 3};
                    bShape = new long[]{3};
                    kD = 2; kH = 2; kW = 2; sD = 1; sH = 2; sW = 1; pD = 1; pH = 0; pW = 0;
                    dD = 1; dH = 1; dW = 1;
                    k1 = s1 = p1 = d1 = 0;
                    break;
                default:
                    throw new IllegalArgumentException("unknown op " + op);
            }
        }

        static CaseSpec of(String op, DataType dtype) {
            return new CaseSpec(op, dtype);
        }

        String outputName() {
            return op + "_out";
        }

        String opNameUnderTest() {
            return op;
        }

        INDArray x() {
            INDArray array = Nd4j.create(dtype, xShape);
            for (long i = 0; i < array.length(); i++) {
                array.putScalar(i, ((i * 37) % 19) / 9.0 - 1.0);
            }
            return array;
        }

        INDArray w() {
            INDArray array = Nd4j.create(dtype, wShape);
            for (long i = 0; i < array.length(); i++) {
                array.putScalar(i, ((i * 23) % 11) / 5.0 - 1.0);
            }
            return array;
        }

        INDArray bias() {
            INDArray array = Nd4j.create(dtype, bShape);
            for (long i = 0; i < array.length(); i++) {
                array.putScalar(i, ((i * 13) % 7) / 7.0 - 0.5);
            }
            return array;
        }

        void build(SameDiff sd, SDVariable xVar, SDVariable wVar, SDVariable bVar) {
            switch (op) {
                case "conv1d":
                    sd.cnn().conv1d(outputName(), xVar, wVar, bVar, Conv1DConfig.builder()
                            .k(k1).s(s1).p(p1).d(d1)
                            .paddingMode(PaddingMode.VALID)
                            .dataFormat(ncw ? Conv1DConfig.NCW : Conv1DConfig.NWC)
                            .build());
                    break;
                case "conv2d":
                    sd.cnn().conv2d(outputName(), xVar, wVar, bVar, Conv2DConfig.builder()
                            .kH(kH).kW(kW).sH(sH).sW(sW).pH(pH).pW(pW).dH(dH).dW(dW)
                            .paddingMode(PaddingMode.VALID)
                            .dataFormat(nchw ? Conv2DConfig.NCHW : Conv2DConfig.NHWC)
                            .weightsFormat(WeightsFormat.OIYX)
                            .build());
                    break;
                case "conv3dnew":
                    sd.cnn().conv3d(outputName(), xVar, wVar, bVar, Conv3DConfig.builder()
                            .kD(kD).kH(kH).kW(kW).sD(sD).sH(sH).sW(sW).pD(pD).pH(pH).pW(pW)
                            .dD(dD).dH(dH).dW(dW)
                            .biasUsed(biasUsed)
                            .paddingMode(PaddingMode.VALID)
                            .dataFormat(ncdhw ? Conv3DConfig.NCDHW : Conv3DConfig.NDHWC)
                            .build());
                    break;
                default:
                    throw new IllegalArgumentException("unknown op " + op);
            }
        }
    }

    // ------------------------------------------------------------------
    // Helpers-disabled native oracle (private copies; the exact idiom
    // SruCentralContractParityTest#nativeSru uses for SRU).
    // ------------------------------------------------------------------

    private static DynamicCustomOp buildConvOp(String op, INDArray x, INDArray w, INDArray b, CaseSpec spec) {
        if ("conv1d".equals(op)) {
            return new Conv1D(x, w, b, Conv1DConfig.builder()
                    .k(spec.k1).s(spec.s1).p(spec.p1).d(spec.d1)
                    .paddingMode(PaddingMode.VALID)
                    .dataFormat(spec.ncw ? Conv1DConfig.NCW : Conv1DConfig.NWC)
                    .build());
        } else if ("conv2d".equals(op)) {
            return new Conv2D(x, w, b, Conv2DConfig.builder()
                    .kH(spec.kH).kW(spec.kW).sH(spec.sH).sW(spec.sW).pH(spec.pH).pW(spec.pW)
                    .dH(spec.dH).dW(spec.dW)
                    .paddingMode(PaddingMode.VALID)
                    .dataFormat(spec.nchw ? Conv2DConfig.NCHW : Conv2DConfig.NHWC)
                    .weightsFormat(WeightsFormat.OIYX)
                    .build());
        } else {
            return new Conv3D(x, w, b, Conv3DConfig.builder()
                    .kD(spec.kD).kH(spec.kH).kW(spec.kW).sD(spec.sD).sH(spec.sH).sW(spec.sW)
                    .pD(spec.pD).pH(spec.pH).pW(spec.pW)
                    .dD(spec.dD).dH(spec.dH).dW(spec.dW)
                    .biasUsed(spec.biasUsed)
                    .paddingMode(PaddingMode.VALID)
                    .dataFormat(spec.ncdhw ? Conv3DConfig.NCDHW : Conv3DConfig.NDHWC)
                    .build());
        }
    }

    private static INDArray nativeConvOracle(String op, INDArray x, INDArray w, INDArray b, CaseSpec spec) {
        INDArray oracleX = x.dup();
        INDArray oracleW = w.dup();
        INDArray oracleB = b.dup();
        INDArray output = createLikeOutput(op, oracleX, oracleW, spec);
        try (OpContext ctx = Nd4j.getExecutioner().buildContext()) {
            ctx.allowHelpers(false);
            DynamicCustomOp conv = buildConvOp(op, oracleX, oracleW, oracleB, spec);
            ctx.setInputArrays(conv.inputArguments());
            ctx.setIArguments(conv.iArgs());
            ctx.setBArguments(conv.bArgs());
            ctx.setTArguments(conv.tArgs());
            ctx.setOutputArrays(output);
            Nd4j.exec(conv, ctx);
        } catch (Exception e) {
            output.close();
            throw new RuntimeException("native " + op + " execution/context close failed", e);
        } finally {
            oracleX.close();
            oracleW.close();
            oracleB.close();
        }
        return output;
    }

    private static INDArray createLikeOutput(String op, INDArray x, INDArray w, CaseSpec spec) {
        long[] out;
        if ("conv1d".equals(op)) {
            long n = x.size(0), c = spec.wShape[spec.wShape.length - 1];
            long lIn = x.size(2);
            long effK = spec.d1 * (spec.k1 - 1) + 1;
            long lOut = (lIn + 2 * spec.p1 - effK) / spec.s1 + 1;
            out = new long[]{n, c, lOut};
        } else if ("conv2d".equals(op)) {
            long n = x.size(0);
            long c = spec.wShape[0];
            long hIn = x.size(2), wIn = x.size(3);
            long effH = spec.dH * (spec.kH - 1) + 1;
            long effW = spec.dW * (spec.kW - 1) + 1;
            long hOut = (hIn + 2 * spec.pH - effH) / spec.sH + 1;
            long wOut = (wIn + 2 * spec.pW - effW) / spec.sW + 1;
            out = new long[]{n, c, hOut, wOut};
        } else {
            long n = x.size(0);
            long c = spec.wShape[spec.wShape.length - 1];
            long dIn = x.size(1), hIn = x.size(2), wIn = x.size(3);
            long effD = spec.dD * (spec.kD - 1) + 1;
            long effH = spec.dH * (spec.kH - 1) + 1;
            long effW = spec.dW * (spec.kW - 1) + 1;
            long dOut = (dIn + 2 * spec.pD - effD) / spec.sD + 1;
            long hOut = (hIn + 2 * spec.pH - effH) / spec.sH + 1;
            long wOut = (wIn + 2 * spec.pW - effW) / spec.sW + 1;
            out = new long[]{n, dOut, hOut, wOut, c};
        }
        return Nd4j.create(x.dataType(), out);
    }

    // ------------------------------------------------------------------
    // Assertions: the lane's output is native's own bits (ADR-0184, decision 5). The
    // convolution's streamed contraction folds in native's order, so no bound applies.
    // ------------------------------------------------------------------

    private static void assertUnchanged(INDArray before, INDArray after, String context) {
        KernelCatalogComparison.assertBitExact(context, before, after);
    }
}
