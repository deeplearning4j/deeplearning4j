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

import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.diagnostics.DspDiagnostics;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.impl.layers.convolution.Conv1D;
import org.nd4j.linalg.api.ops.impl.layers.convolution.Conv2D;
import org.nd4j.linalg.api.ops.impl.layers.convolution.Conv3D;
import org.nd4j.linalg.api.ops.impl.layers.convolution.config.Conv1DConfig;
import org.nd4j.linalg.api.ops.impl.layers.convolution.config.Conv2DConfig;
import org.nd4j.linalg.api.ops.impl.layers.convolution.config.Conv3DConfig;
import org.nd4j.linalg.api.ops.impl.layers.convolution.config.PaddingMode;
import org.nd4j.linalg.factory.Environment;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.autodiff.samediff.internal.InferenceSession;

import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.function.Function;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertNotEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Lane parity for the groups==1 convolution GEMM path (conv1d, conv2d, conv3dnew) over the
 * shared central CONTRACT rule factored by this round's F1/F2 fix ({@code
 * kernelspec::contractExpandsFor}/{@code contractOrderFor}, {@code
 * RowDispatchTemplates.h}'s {@code convolutionGemmContractOrder}), and the F3 fix widening
 * {@code ConvolutionSchedule.cpp}'s admitted dtype combinations to integer input + exact-match
 * float weights/output.
 *
 * <p>Every case follows {@code ConvPoolBackpropLaneParityTest}'s established contract: a
 * helpers-off, DSP-off native reference ({@link #nativeEager}) vs. a lane this harness provably
 * pinned execution to ({@link LaneUnderTest#assertCoverageContract}), held to {@link
 * KernelCatalogComparison#assertConvolutionContractionBound(String, long[], boolean[],
 * DataType, String, INDArray[], INDArray, INDArray, int)} -- native's vendor GEMM and a lane's tap
 * loop sum the same products in a different valid order, so raw-bit equality is not the right
 * bar; the GEMM contraction bound is.
 *
 * <p>Every case first asserts the KernelSpec catalog verdict for the row is NOT a decline
 * (failing with the catalog's own decline reason when it is), then runs the forced lane and
 * proves the op actually executed there, then checks the contraction bound -- {@link
 * LaneUnderTest#assertCoverageContract} performs the second and third steps in one call once the
 * first has passed.
 *
 * <p><b>conv-gemm-rank2 update:</b> {@code ConvolutionGemmTemplates.h}'s {@code
 * emitConvolutionGemmSchedule} now presents its gathered input/weight tiles as genuine rank-2
 * {@code [M,tile]}/{@code [N,tile]} tiles (M: every output axis but the channel one, folded; N:
 * the channel axis alone), and {@code RowDispatchTemplates.h}'s {@code
 * convolutionGemmContractOrder} no longer forces {@code expand=true} by rank -- EMIT vs EXPAND
 * comes only from the SAME central rule plain MATMUL rows use. The {@code conv1dCase}/{@code
 * conv2dCase} cases above (NCW/NCHW, batch > 1 -- {@code conv3dnewCase}'s own batch is already 1,
 * so it was already on the CHANNEL_FIRST_TRANSPOSED reshape route) are case (c) rows (a real axis
 * before the channel axis AND a real axis after it, simultaneously): no RESHAPE-only presentation
 * exists for them, and no positional lane has a working whole-tile un-permute to fall back to
 * either (conv-gemm-rank2-r4), so they still decline the GEMM and run the MAC loop, exactly as
 * before conv-gemm-rank2 -- {@code laneParity} (not {@code laneParityGemm}) covers them here
 * because they predate the EMIT-assertion machinery, but they still prove numerical correctness
 * through the MAC loop. The dedicated case (c) cases below ({@code *GemmBatch2*}/{@code
 * *GemmBatch3*}/{@code *QuantizedGemmBatch2*}) are what carries the staged-GEMM EMIT assertion for
 * this shape class.
 *
 * <p><b>conv-gemm-rank2-r2 update (F1):</b> {@code ConvolutionGemmTemplates.h} now resolves one of
 * TWO orientations per row ({@code ConvolutionGemmOrientation}, {@code convolutionGemmTilingOf}):
 * CHANNEL_LAST (every axis after the channel axis has extent 1 -- NHWC/NDHWC; the {@code
 * *NhwcGemm*}/{@code *NdhwcGemm*} cases below) presents input=left/weight=right, result {@code
 * [M,N]}; CHANNEL_FIRST_TRANSPOSED (every axis before the channel axis has extent 1 -- NCHW/NCDHW
 * with batch==1; the {@code *NchwGemm*}/{@code *NcdhwGemm*} cases below) presents
 * weight=left/input=right (the SAME {@code tokenContract} right-operand transpose convention),
 * result {@code [N,M]}. Both reshape into the row's own output shape without a permute. Every
 * {@code *Gemm*} case below additionally asserts, on {@link LaneUnderTest#TRITON}/{@link
 * LaneUnderTest#VULKAN}, that the row's CONTRACT was actually EMITted (not EXPANDed) via the
 * existing DSP diagnostics ring ({@code org.nd4j.autodiff.samediff.diagnostics.DspDiagnostics},
 * {@code laneParityGemm} below) -- a test that cannot tell EMIT from EXPAND does not prove the
 * rank-2 presentation is reachable.
 *
 * <p><b>conv-gemm-rank2-r4 update (F1/F2):</b> a row where NEITHER orientation's axis-run is
 * all-1 ("case (c)": NCHW/NCDHW with batch > 1 -- the common ONNX/PyTorch-import default) has NO
 * RESHAPE-only presentation, and no inversion transfers from {@code RowDispatchTemplates.h}'s
 * whole-matmul {@code WHOLE} branch ({@code wholeMatmulOutputScales} + {@code bindStream} +
 * {@code e.offset} + {@code e.take}) either: that idiom lives inside {@code if constexpr
 * (LaneWholeSpace<Lane>::value)} and is compiled only for the wholeSpace (MLX) lane, whose own
 * CONTRACT/TAKE emitters do the real position-keyed gather. Triton's generic {@code TAKE} handler
 * ({@code tokenTake}) does no indexing of its own -- a bound stream loader that ignores the
 * requested position (as a conv-local copy of this idiom would have to be, since there is no
 * whole-tile result to index into generically) performs no inversion at all; Vulkan's matrix-unit
 * CONTRACT ({@code vulkanTensorContract}) is hard-restricted to a single-output-position tile, so
 * there is never a whole-{@code [M,N]} GEMM result on Vulkan to re-index either. {@code
 * convolutionGemmOrientationRejection} therefore declines case (c) with a named, shape-structural
 * reason -- the SAME MAC-loop fallback every groups!=1 row already uses -- and {@code
 * componentOutputScales} ({@code ConvolutionGemmTemplates.h}) stays shared by matmul's {@code
 * wholeMatmulOutputScales} alone; conv no longer has an output-scales function of its own. The
 * {@code *GemmBatch2*}/{@code *GemmBatch3*}/{@code *QuantizedGemmBatch2*} cases below are case
 * (c): batch=2 and batch=3 for both {@code conv2d} (NCHW) and {@code conv3dnew} (NCDHW), the
 * {@code K >= 2*kMaxContractTile} + tail case, the VALID/no-bias corner, and one u8xi8 quantized
 * case, every one of them through {@code laneParityGemm}'s EMIT assertion on TRITON/VULKAN --
 * proving case (c) runs the staged two-part GEMM (CONTRACT into scratch, then the epilogue),
 * rather than a silent MAC-loop pass.
 */
class ConvGemmLaneParityTest {

    private static final LaneUnderTest[] GEMM_LANES =
            {LaneUnderTest.NVRTC, LaneUnderTest.PTX, LaneUnderTest.TRITON, LaneUnderTest.VULKAN};
    private static final DataType[] FLOAT_DTYPES =
            {DataType.FLOAT, DataType.HALF, DataType.BFLOAT16, DataType.DOUBLE};

    private static Stream<Arguments> conv1dCases() {
        return laneDtype();
    }

    private static Stream<Arguments> conv2dCases() {
        return laneDtype();
    }

    private static Stream<Arguments> conv3dnewCases() {
        return laneDtype();
    }

    private static Stream<Arguments> laneDtype() {
        List<Arguments> cases = new ArrayList<>();
        for (LaneUnderTest lane : GEMM_LANES) {
            for (DataType dtype : FLOAT_DTYPES) {
                cases.add(Arguments.of(lane, dtype));
            }
        }
        return cases.stream();
    }

    private static Stream<Arguments> conv3dnewIntInputCases() {
        List<Arguments> cases = new ArrayList<>();
        for (LaneUnderTest lane : GEMM_LANES) {
            cases.add(Arguments.of(lane));
        }
        return cases.stream();
    }

    // ------------------------------------------------------------------ conv1d (NCW)

    private static final long BS1 = 2, IC1 = 2, IW1 = 6, KW1 = 2, OC1 = 3;

    private static ConvCase conv1dCase(SameDiff sd, DataType dtype) {
        INDArray inputArr = randomish(dtype, new long[]{BS1, IC1, IW1}, 1f);
        INDArray weightsArr = randomish(dtype, new long[]{KW1, IC1, OC1}, 0.2f);
        INDArray biasArr = randomish(dtype, new long[]{OC1}, 0.05f);
        SDVariable input = sd.constant("input", inputArr);
        SDVariable weights = sd.constant("weights", weightsArr);
        SDVariable bias = sd.constant("bias", biasArr);
        Conv1DConfig cfg = Conv1DConfig.builder().k(KW1).s(1).p(0).d(1)
                .dataFormat(Conv1DConfig.NCW).paddingMode(PaddingMode.VALID).build();
        Conv1D op = new Conv1D(sd, input, weights, bias, cfg);
        return new ConvCase(op.opName(), op.outputVariables(), op.iArgs(), op.bArgs(),
                new INDArray[]{inputArr, weightsArr, biasArr});
    }

    @ParameterizedTest(name = "conv1d lane={0} dtype={1}")
    @MethodSource("conv1dCases")
    void conv1dLaneParity(LaneUnderTest lane, DataType dtype) {
        laneParity(lane, dtype, sd -> conv1dCase(sd, dtype), "conv1d");
    }

    // ------------------------------------------------------------------ conv2d (NCHW)

    private static final long BS2 = 2, IC2 = 2, IH2 = 5, IW2 = 5, KH2 = 2, KW2 = 2, OC2 = 3;

    private static ConvCase conv2dCase(SameDiff sd, DataType dtype) {
        INDArray inputArr = randomish(dtype, new long[]{BS2, IC2, IH2, IW2}, 1f);
        INDArray weightsArr = randomish(dtype, new long[]{KH2, KW2, IC2, OC2}, 0.2f);
        INDArray biasArr = randomish(dtype, new long[]{OC2}, 0.05f);
        SDVariable input = sd.constant("input", inputArr);
        SDVariable weights = sd.constant("weights", weightsArr);
        SDVariable bias = sd.constant("bias", biasArr);
        Conv2DConfig cfg = Conv2DConfig.builder().kH(KH2).kW(KW2).sH(1).sW(1).pH(0).pW(0).dH(1).dW(1)
                .paddingMode(PaddingMode.VALID).dataFormat(Conv2DConfig.NCHW).build();
        Conv2D op = new Conv2D(sd, input, weights, bias, cfg);
        return new ConvCase(op.opName(), op.outputVariables(), op.iArgs(), op.bArgs(),
                new INDArray[]{inputArr, weightsArr, biasArr});
    }

    @ParameterizedTest(name = "conv2d lane={0} dtype={1}")
    @MethodSource("conv2dCases")
    void conv2dLaneParity(LaneUnderTest lane, DataType dtype) {
        laneParity(lane, dtype, sd -> conv2dCase(sd, dtype), "conv2d");
    }

    // ------------------------------------------------------------------ conv3dnew (NCDHW)

    private static final long BS3 = 1, IC3 = 2, ID3 = 4, IH3 = 4, IW3 = 4, K3 = 2, OC3 = 3;

    private static ConvCase conv3dnewCase(SameDiff sd, DataType dtype) {
        INDArray inputArr = randomish(dtype, new long[]{BS3, IC3, ID3, IH3, IW3}, 1f);
        INDArray weightsArr = randomish(dtype, new long[]{K3, K3, K3, IC3, OC3}, 0.2f);
        INDArray biasArr = randomish(dtype, new long[]{OC3}, 0.05f);
        SDVariable input = sd.constant("input", inputArr);
        SDVariable weights = sd.constant("weights", weightsArr);
        SDVariable bias = sd.constant("bias", biasArr);
        Conv3DConfig cfg = Conv3DConfig.builder().kD(K3).kH(K3).kW(K3).sD(1).sH(1).sW(1).pD(0).pH(0).pW(0)
                .dD(1).dH(1).dW(1).biasUsed(true).paddingMode(PaddingMode.VALID).dataFormat(Conv3DConfig.NCDHW)
                .build();
        Conv3D op = new Conv3D(sd, new SDVariable[]{input, weights, bias}, cfg);
        return new ConvCase(op.opName(), op.outputVariables(), op.iArgs(), op.bArgs(),
                new INDArray[]{inputArr, weightsArr, biasArr});
    }

    @ParameterizedTest(name = "conv3dnew lane={0} dtype={1}")
    @MethodSource("conv3dnewCases")
    void conv3dnewLaneParity(LaneUnderTest lane, DataType dtype) {
        laneParity(lane, dtype, sd -> conv3dnewCase(sd, dtype), "conv3dnew");
    }

    /**
     * F3: conv3dnew's native CUSTOM_OP_IMPL calls {@code MmulHelper::tensorDot}/{@code mmul}
     * (ADR-0127 mixed-storage GEMM), not a same-dtype-only template, so an INT32 input with
     * exact-match FLOAT32 weights/bias/output is native-legal (conv3d.cpp's DECLARE_TYPES admits
     * ANY input, ALL_FLOATS weights/bias/output). conv1d/conv2d are deliberately excluded: their
     * default CPU kernel (convolutions_conv2d.cpp's {@code BUILD_SINGLE_SELECTOR_TWICE(..,
     * SD_FLOAT_TYPES)}) throws for non-float input before DSP or any lane is ever reached, so even
     * this test's own native-reference call would throw, not merely assert-fail.
     */
    private static ConvCase conv3dnewIntInputCase(SameDiff sd) {
        INDArray inputArr = randomishInt(new long[]{BS3, IC3, ID3, IH3, IW3});
        INDArray weightsArr = randomish(DataType.FLOAT, new long[]{K3, K3, K3, IC3, OC3}, 0.2f);
        INDArray biasArr = randomish(DataType.FLOAT, new long[]{OC3}, 0.05f);
        SDVariable input = sd.constant("input", inputArr);
        SDVariable weights = sd.constant("weights", weightsArr);
        SDVariable bias = sd.constant("bias", biasArr);
        Conv3DConfig cfg = Conv3DConfig.builder().kD(K3).kH(K3).kW(K3).sD(1).sH(1).sW(1).pD(0).pH(0).pW(0)
                .dD(1).dH(1).dW(1).biasUsed(true).paddingMode(PaddingMode.VALID).dataFormat(Conv3DConfig.NCDHW)
                .build();
        Conv3D op = new Conv3D(sd, new SDVariable[]{input, weights, bias}, cfg);
        return new ConvCase(op.opName(), op.outputVariables(), op.iArgs(), op.bArgs(),
                new INDArray[]{inputArr, weightsArr, biasArr});
    }

    @ParameterizedTest(name = "conv3dnew int-input lane={0}")
    @MethodSource("conv3dnewIntInputCases")
    void conv3dnewIntInputLaneParity(LaneUnderTest lane) {
        laneParity(lane, DataType.FLOAT, ConvGemmLaneParityTest::conv3dnewIntInputCase, "conv3dnew(int-input)");
    }

    // ------------------------------------------------------------------ conv2d (NHWC) -- rank-2
    // GEMM presentation (conv-gemm-rank2), CHANNEL_LAST orientation: the channel axis is `shape`'s
    // own last axis here, one of the two layouts convolutionGemmOrientationRejection
    // (ConvolutionGemmTemplates.h) admits the rank-2 [M,K]x[K,N] CONTRACT for. K = IC4 * KH4 * KW4
    // = 14 * 5 * 1 = 70: >=
    // 2*LaneTableTraits::kMaxContractTile (64) and not a multiple of 32, so a lane whose CONTRACT
    // EMITs runs >=2 full K-rounds plus a tail round through emitConvolutionGemmSchedule's new
    // leftTileReader/weightReader. stride=2, dilation=2, SAME padding, with bias.

    private static final long BS4 = 2, IC4 = 14, IH4 = 18, IW4 = 4, KH4 = 5, KW4 = 1, OC4 = 4;

    private static ConvCase conv2dNhwcGemmCase(SameDiff sd, DataType dtype) {
        INDArray inputArr = randomish(dtype, new long[]{BS4, IH4, IW4, IC4}, 1f);
        INDArray weightsArr = randomish(dtype, new long[]{KH4, KW4, IC4, OC4}, 0.2f);
        INDArray biasArr = randomish(dtype, new long[]{OC4}, 0.05f);
        SDVariable input = sd.constant("input", inputArr);
        SDVariable weights = sd.constant("weights", weightsArr);
        SDVariable bias = sd.constant("bias", biasArr);
        Conv2DConfig cfg = Conv2DConfig.builder().kH(KH4).kW(KW4).sH(2).sW(1).pH(0).pW(0).dH(2).dW(1)
                .paddingMode(PaddingMode.SAME).dataFormat(Conv2DConfig.NHWC).build();
        Conv2D op = new Conv2D(sd, input, weights, bias, cfg);
        return new ConvCase(op.opName(), op.outputVariables(), op.iArgs(), op.bArgs(),
                new INDArray[]{inputArr, weightsArr, biasArr});
    }

    @ParameterizedTest(name = "conv2d NHWC GEMM lane={0} dtype={1}")
    @MethodSource("conv2dCases")
    void conv2dNhwcGemmLaneParity(LaneUnderTest lane, DataType dtype) {
        laneParityGemm(lane, dtype, sd -> conv2dNhwcGemmCase(sd, dtype), "conv2d(NHWC,GEMM)");
    }

    // ------------------------------------------------------------------ conv2d (NCHW) -- rank-2
    // GEMM presentation under CHANNEL_FIRST_TRANSPOSED (conv-gemm-rank2-r2, F1): batch==1 lets the
    // ONE axis before the channel axis (shape[0], for NCHW) collapse to a no-op unsqueeze, so the
    // [N,M] CONTRACT result reshapes directly into [1,C,H,W] without a permute. Same K = IC4*KH4*
    // KW4 = 70 (>= 2*kMaxContractTile, not a multiple of 32), stride=2, dilation=2, SAME, with bias
    // as the NHWC GEMM case above -- swapped layout and batch=1 (vs. BS4=2) is the ONLY difference.

    private static final long BS4N = 1;

    private static ConvCase conv2dNchwGemmCase(SameDiff sd, DataType dtype) {
        INDArray inputArr = randomish(dtype, new long[]{BS4N, IC4, IH4, IW4}, 1f);
        INDArray weightsArr = randomish(dtype, new long[]{KH4, KW4, IC4, OC4}, 0.2f);
        INDArray biasArr = randomish(dtype, new long[]{OC4}, 0.05f);
        SDVariable input = sd.constant("input", inputArr);
        SDVariable weights = sd.constant("weights", weightsArr);
        SDVariable bias = sd.constant("bias", biasArr);
        Conv2DConfig cfg = Conv2DConfig.builder().kH(KH4).kW(KW4).sH(2).sW(1).pH(0).pW(0).dH(2).dW(1)
                .paddingMode(PaddingMode.SAME).dataFormat(Conv2DConfig.NCHW).build();
        Conv2D op = new Conv2D(sd, input, weights, bias, cfg);
        return new ConvCase(op.opName(), op.outputVariables(), op.iArgs(), op.bArgs(),
                new INDArray[]{inputArr, weightsArr, biasArr});
    }

    @ParameterizedTest(name = "conv2d NCHW GEMM lane={0} dtype={1}")
    @MethodSource("conv2dCases")
    void conv2dNchwGemmLaneParity(LaneUnderTest lane, DataType dtype) {
        laneParityGemm(lane, dtype, sd -> conv2dNchwGemmCase(sd, dtype), "conv2d(NCHW,GEMM)");
    }

    // A ResNet-stage-1 sized NCHW conv (batch 1, 64->64 channels, 56x56, 3x3, SAME): M = 3136 output
    // positions, N = 64, K = 576. The cases above stay below a few hundred outputs; this one proves the
    // GEMM presentation compiles and matches native at a real layer size on every positional lane.
    private static final long ICR = 64, IHR = 56, IWR = 56, KR = 3, OCR = 64;

    private static ConvCase conv2dNchwGemmRealisticCase(SameDiff sd) {
        INDArray inputArr = bounded(new long[]{1, ICR, IHR, IWR}, 1f);
        INDArray weightsArr = bounded(new long[]{KR, KR, ICR, OCR}, 0.05f);
        INDArray biasArr = bounded(new long[]{OCR}, 0.1f);
        SDVariable input = sd.constant("input", inputArr);
        SDVariable weights = sd.constant("weights", weightsArr);
        SDVariable bias = sd.constant("bias", biasArr);
        Conv2DConfig cfg = Conv2DConfig.builder().kH(KR).kW(KR).sH(1).sW(1).pH(0).pW(0).dH(1).dW(1)
                .paddingMode(PaddingMode.SAME).dataFormat(Conv2DConfig.NCHW).build();
        Conv2D op = new Conv2D(sd, input, weights, bias, cfg);
        return new ConvCase(op.opName(), op.outputVariables(), op.iArgs(), op.bArgs(),
                new INDArray[]{inputArr, weightsArr, biasArr});
    }

    @ParameterizedTest(name = "conv2d NCHW GEMM 64x56x56 3x3 lane={0}")
    @MethodSource("gemmLaneOnly")
    void conv2dNchwGemmRealisticSizeLaneParity(LaneUnderTest lane) {
        laneParityGemm(lane, DataType.FLOAT, ConvGemmLaneParityTest::conv2dNchwGemmRealisticCase,
                "conv2d(NCHW,GEMM,64x56x56)");
    }

    /** Same NHWC layout, the opposite corner of the padding/bias axes: VALID, no bias, unit
     *  stride/dilation, a small K that is itself a multiple of the resolved tile (K=8) -- the
     *  full-round-only case the K=70 case above does not cover. */
    private static final long BS5 = 2, IC5 = 2, IH5 = 5, IW5 = 5, KH5 = 2, KW5 = 2, OC5 = 3;

    private static ConvCase conv2dNhwcGemmValidNoBiasCase(SameDiff sd, DataType dtype) {
        INDArray inputArr = randomish(dtype, new long[]{BS5, IH5, IW5, IC5}, 1f);
        INDArray weightsArr = randomish(dtype, new long[]{KH5, KW5, IC5, OC5}, 0.2f);
        SDVariable input = sd.constant("input", inputArr);
        SDVariable weights = sd.constant("weights", weightsArr);
        Conv2DConfig cfg = Conv2DConfig.builder().kH(KH5).kW(KW5).sH(1).sW(1).pH(0).pW(0).dH(1).dW(1)
                .paddingMode(PaddingMode.VALID).dataFormat(Conv2DConfig.NHWC).build();
        Conv2D op = new Conv2D(sd, input, weights, null, cfg);
        return new ConvCase(op.opName(), op.outputVariables(), op.iArgs(), op.bArgs(),
                new INDArray[]{inputArr, weightsArr});
    }

    @ParameterizedTest(name = "conv2d NHWC GEMM VALID/no-bias lane={0} dtype={1}")
    @MethodSource("conv2dCases")
    void conv2dNhwcGemmValidNoBiasLaneParity(LaneUnderTest lane, DataType dtype) {
        laneParityGemm(lane, dtype, sd -> conv2dNhwcGemmValidNoBiasCase(sd, dtype), "conv2d(NHWC,GEMM,VALID,noBias)");
    }

    /** NCHW twin of {@link #conv2dNhwcGemmValidNoBiasCase}, batch=1 (vs. BS5=2) for
     *  CHANNEL_FIRST_TRANSPOSED: VALID, no bias, unit stride/dilation, K=8 (a multiple of the
     *  resolved tile) -- the full-round-only case the K=70 case above does not cover. */
    private static final long BS5N = 1;

    private static ConvCase conv2dNchwGemmValidNoBiasCase(SameDiff sd, DataType dtype) {
        INDArray inputArr = randomish(dtype, new long[]{BS5N, IC5, IH5, IW5}, 1f);
        INDArray weightsArr = randomish(dtype, new long[]{KH5, KW5, IC5, OC5}, 0.2f);
        SDVariable input = sd.constant("input", inputArr);
        SDVariable weights = sd.constant("weights", weightsArr);
        Conv2DConfig cfg = Conv2DConfig.builder().kH(KH5).kW(KW5).sH(1).sW(1).pH(0).pW(0).dH(1).dW(1)
                .paddingMode(PaddingMode.VALID).dataFormat(Conv2DConfig.NCHW).build();
        Conv2D op = new Conv2D(sd, input, weights, null, cfg);
        return new ConvCase(op.opName(), op.outputVariables(), op.iArgs(), op.bArgs(),
                new INDArray[]{inputArr, weightsArr});
    }

    @ParameterizedTest(name = "conv2d NCHW GEMM VALID/no-bias lane={0} dtype={1}")
    @MethodSource("conv2dCases")
    void conv2dNchwGemmValidNoBiasLaneParity(LaneUnderTest lane, DataType dtype) {
        laneParityGemm(lane, dtype, sd -> conv2dNchwGemmValidNoBiasCase(sd, dtype), "conv2d(NCHW,GEMM,VALID,noBias)");
    }

    // ------------------------------------------------------------------ conv3dnew (NDHWC) -- the
    // same rank-2 presentation over a 5D output; K = IC6 * KD6*KH6*KW6 = 14 * 5 = 70, the same
    // >= 2*kMaxContractTile / non-multiple-of-32 K the NHWC case above exercises.

    private static final long BS6 = 1, IC6 = 14, ID6 = 10, IH6 = 4, IW6 = 4, KD6 = 5, KH6 = 1, KW6 = 1, OC6 = 3;

    private static ConvCase conv3dnewNdhwcGemmCase(SameDiff sd, DataType dtype) {
        INDArray inputArr = randomish(dtype, new long[]{BS6, ID6, IH6, IW6, IC6}, 1f);
        INDArray weightsArr = randomish(dtype, new long[]{KD6, KH6, KW6, IC6, OC6}, 0.2f);
        INDArray biasArr = randomish(dtype, new long[]{OC6}, 0.05f);
        SDVariable input = sd.constant("input", inputArr);
        SDVariable weights = sd.constant("weights", weightsArr);
        SDVariable bias = sd.constant("bias", biasArr);
        Conv3DConfig cfg = Conv3DConfig.builder().kD(KD6).kH(KH6).kW(KW6).sD(2).sH(1).sW(1).pD(0).pH(0).pW(0)
                .dD(2).dH(1).dW(1).biasUsed(true).paddingMode(PaddingMode.SAME).dataFormat(Conv3DConfig.NDHWC)
                .build();
        Conv3D op = new Conv3D(sd, new SDVariable[]{input, weights, bias}, cfg);
        return new ConvCase(op.opName(), op.outputVariables(), op.iArgs(), op.bArgs(),
                new INDArray[]{inputArr, weightsArr, biasArr});
    }

    @ParameterizedTest(name = "conv3dnew NDHWC GEMM lane={0} dtype={1}")
    @MethodSource("conv3dnewCases")
    void conv3dnewNdhwcGemmLaneParity(LaneUnderTest lane, DataType dtype) {
        laneParityGemm(lane, dtype, sd -> conv3dnewNdhwcGemmCase(sd, dtype), "conv3dnew(NDHWC,GEMM)");
    }

    // ------------------------------------------------------------------ conv3dnew (NCDHW) --
    // CHANNEL_FIRST_TRANSPOSED twin of the NDHWC case above. BS6 is already 1, so no new batch
    // constant is needed -- only the layout and the input's own axis order change.

    private static ConvCase conv3dnewNcdhwGemmCase(SameDiff sd, DataType dtype) {
        INDArray inputArr = randomish(dtype, new long[]{BS6, IC6, ID6, IH6, IW6}, 1f);
        INDArray weightsArr = randomish(dtype, new long[]{KD6, KH6, KW6, IC6, OC6}, 0.2f);
        INDArray biasArr = randomish(dtype, new long[]{OC6}, 0.05f);
        SDVariable input = sd.constant("input", inputArr);
        SDVariable weights = sd.constant("weights", weightsArr);
        SDVariable bias = sd.constant("bias", biasArr);
        Conv3DConfig cfg = Conv3DConfig.builder().kD(KD6).kH(KH6).kW(KW6).sD(2).sH(1).sW(1).pD(0).pH(0).pW(0)
                .dD(2).dH(1).dW(1).biasUsed(true).paddingMode(PaddingMode.SAME).dataFormat(Conv3DConfig.NCDHW)
                .build();
        Conv3D op = new Conv3D(sd, new SDVariable[]{input, weights, bias}, cfg);
        return new ConvCase(op.opName(), op.outputVariables(), op.iArgs(), op.bArgs(),
                new INDArray[]{inputArr, weightsArr, biasArr});
    }

    @ParameterizedTest(name = "conv3dnew NCDHW GEMM lane={0} dtype={1}")
    @MethodSource("conv3dnewCases")
    void conv3dnewNcdhwGemmLaneParity(LaneUnderTest lane, DataType dtype) {
        laneParityGemm(lane, dtype, sd -> conv3dnewNcdhwGemmCase(sd, dtype), "conv3dnew(NCDHW,GEMM)");
    }

    /** NDHWC, VALID, no bias, unit stride/dilation -- the opposite padding/bias corner for the
     *  3D GEMM row. */
    private static ConvCase conv3dnewNdhwcGemmValidNoBiasCase(SameDiff sd, DataType dtype) {
        INDArray inputArr = randomish(dtype, new long[]{BS3, ID3, IH3, IW3, IC3}, 1f);
        INDArray weightsArr = randomish(dtype, new long[]{K3, K3, K3, IC3, OC3}, 0.2f);
        SDVariable input = sd.constant("input", inputArr);
        SDVariable weights = sd.constant("weights", weightsArr);
        Conv3DConfig cfg = Conv3DConfig.builder().kD(K3).kH(K3).kW(K3).sD(1).sH(1).sW(1).pD(0).pH(0).pW(0)
                .dD(1).dH(1).dW(1).biasUsed(false).paddingMode(PaddingMode.VALID).dataFormat(Conv3DConfig.NDHWC)
                .build();
        Conv3D op = new Conv3D(sd, new SDVariable[]{input, weights}, cfg);
        return new ConvCase(op.opName(), op.outputVariables(), op.iArgs(), op.bArgs(),
                new INDArray[]{inputArr, weightsArr});
    }

    @ParameterizedTest(name = "conv3dnew NDHWC GEMM VALID/no-bias lane={0} dtype={1}")
    @MethodSource("conv3dnewCases")
    void conv3dnewNdhwcGemmValidNoBiasLaneParity(LaneUnderTest lane, DataType dtype) {
        laneParityGemm(lane, dtype, sd -> conv3dnewNdhwcGemmValidNoBiasCase(sd, dtype),
                "conv3dnew(NDHWC,GEMM,VALID,noBias)");
    }

    /** NCDHW twin of {@link #conv3dnewNdhwcGemmValidNoBiasCase}: VALID, no bias, unit
     *  stride/dilation. BS3 is already 1, so CHANNEL_FIRST_TRANSPOSED applies unchanged. */
    private static ConvCase conv3dnewNcdhwGemmValidNoBiasCase(SameDiff sd, DataType dtype) {
        INDArray inputArr = randomish(dtype, new long[]{BS3, IC3, ID3, IH3, IW3}, 1f);
        INDArray weightsArr = randomish(dtype, new long[]{K3, K3, K3, IC3, OC3}, 0.2f);
        SDVariable input = sd.constant("input", inputArr);
        SDVariable weights = sd.constant("weights", weightsArr);
        Conv3DConfig cfg = Conv3DConfig.builder().kD(K3).kH(K3).kW(K3).sD(1).sH(1).sW(1).pD(0).pH(0).pW(0)
                .dD(1).dH(1).dW(1).biasUsed(false).paddingMode(PaddingMode.VALID).dataFormat(Conv3DConfig.NCDHW)
                .build();
        Conv3D op = new Conv3D(sd, new SDVariable[]{input, weights}, cfg);
        return new ConvCase(op.opName(), op.outputVariables(), op.iArgs(), op.bArgs(),
                new INDArray[]{inputArr, weightsArr});
    }

    @ParameterizedTest(name = "conv3dnew NCDHW GEMM VALID/no-bias lane={0} dtype={1}")
    @MethodSource("conv3dnewCases")
    void conv3dnewNcdhwGemmValidNoBiasLaneParity(LaneUnderTest lane, DataType dtype) {
        laneParityGemm(lane, dtype, sd -> conv3dnewNcdhwGemmValidNoBiasCase(sd, dtype),
                "conv3dnew(NCDHW,GEMM,VALID,noBias)");
    }

    // ------------------------------------------------------------------ quantized pair (u8 x i8),
    // NHWC so the GEMM presentation admits it the same way as the float cases above.

    private static final long BS7 = 2, IC7 = 8, IH7 = 6, IW7 = 6, KH7 = 3, KW7 = 3, OC7 = 4;

    private static ConvCase conv2dNhwcQuantizedGemmCase(SameDiff sd) {
        INDArray inputArr = randomishU8(new long[]{BS7, IH7, IW7, IC7});
        INDArray weightsArr = randomishI8(new long[]{KH7, KW7, IC7, OC7});
        SDVariable input = sd.constant("input", inputArr);
        SDVariable weights = sd.constant("weights", weightsArr);
        Conv2DConfig cfg = Conv2DConfig.builder().kH(KH7).kW(KW7).sH(1).sW(1).pH(0).pW(0).dH(1).dW(1)
                .paddingMode(PaddingMode.VALID).dataFormat(Conv2DConfig.NHWC).build();
        Conv2D op = new Conv2D(sd, input, weights, null, cfg);
        return new ConvCase(op.opName(), op.outputVariables(), op.iArgs(), op.bArgs(),
                new INDArray[]{inputArr, weightsArr});
    }

    private static Stream<Arguments> gemmLaneOnly() {
        List<Arguments> cases = new ArrayList<>();
        for (LaneUnderTest lane : GEMM_LANES) cases.add(Arguments.of(lane));
        return cases.stream();
    }

    @ParameterizedTest(name = "conv2d NHWC GEMM quantized(u8xi8) lane={0}")
    @MethodSource("gemmLaneOnly")
    void conv2dNhwcQuantizedGemmLaneParity(LaneUnderTest lane) {
        laneParityGemm(lane, DataType.UINT8, ConvGemmLaneParityTest::conv2dNhwcQuantizedGemmCase,
                "conv2d(NHWC,GEMM,u8xi8)", quantizedGemmEmits(lane));
    }

    /**
     * Whether the shifted u8 x i8 GEMM (INT8 x INT8 -> INT32) EMITs on {@code lane}, read from the
     * catalog's own {@code COVERAGE_TENSOR_OP} report ({@link LaneUnderTest#tensorOpEmitsCovering})
     * rather than a hand list here: Triton's {@code TensorLaneTable} lists INT8 among the dtypes its
     * {@code covers(CONTRACT, ...)} declares for {@code tt.dot} (i8 -&gt; i32); Vulkan's cooperative-
     * matrix CONTRACT covers only HALF/BF16/F32, so its integer GEMM EXPANDs through the central
     * ordered program instead.
     */
    private static boolean quantizedGemmEmits(LaneUnderTest lane) {
        return lane.tensorOpEmitsCovering("CONTRACT", DataType.BYTE);
    }

    /** NCHW twin of {@link #conv2dNhwcQuantizedGemmCase}: batch=1 (vs. BS7=2) for
     *  CHANNEL_FIRST_TRANSPOSED, exercising the Sigma-w pre-stage/zero-point correction under the
     *  weight-as-left orientation (ConvolutionGemmTemplates.h:302-316,:461 -- both read/write only
     *  in `shape` domain, unaffected by orientation; this case is the proof, not just the claim). */
    private static final long BS7N = 1;

    private static ConvCase conv2dNchwQuantizedGemmCase(SameDiff sd) {
        INDArray inputArr = randomishU8(new long[]{BS7N, IC7, IH7, IW7});
        INDArray weightsArr = randomishI8(new long[]{KH7, KW7, IC7, OC7});
        SDVariable input = sd.constant("input", inputArr);
        SDVariable weights = sd.constant("weights", weightsArr);
        Conv2DConfig cfg = Conv2DConfig.builder().kH(KH7).kW(KW7).sH(1).sW(1).pH(0).pW(0).dH(1).dW(1)
                .paddingMode(PaddingMode.VALID).dataFormat(Conv2DConfig.NCHW).build();
        Conv2D op = new Conv2D(sd, input, weights, null, cfg);
        return new ConvCase(op.opName(), op.outputVariables(), op.iArgs(), op.bArgs(),
                new INDArray[]{inputArr, weightsArr});
    }

    @ParameterizedTest(name = "conv2d NCHW GEMM quantized(u8xi8) lane={0}")
    @MethodSource("gemmLaneOnly")
    void conv2dNchwQuantizedGemmLaneParity(LaneUnderTest lane) {
        laneParityGemm(lane, DataType.UINT8, ConvGemmLaneParityTest::conv2dNchwQuantizedGemmCase,
                "conv2d(NCHW,GEMM,u8xi8)", quantizedGemmEmits(lane));
    }

    // ------------------------------------------------------------------ conv-gemm-rank2-r4: case
    // (c) rows (NCHW/NCDHW, batch > 1 -- a real axis before AND after the channel axis
    // simultaneously, so NEITHER CHANNEL_LAST's nor CHANNEL_FIRST_TRANSPOSED's reshape-free test
    // holds). RowDispatchStages.cpp's dispatchStages stages these as a two-part program: the
    // CONTRACT part stores the [N, M] product into scratch at each element's real output offset
    // and the epilogue part reads it back at its own position (ConvolutionGemmTemplates.h's
    // convolutionGemmStagedAddressingOf). These cases prove the GEMM is admitted and EMITted (via
    // laneParityGemm, not a silent MAC-loop pass) and numerically correct, covering batch=2 and batch=3,
    // the K >= 2*kMaxContractTile(64) + tail case, the VALID/no-bias corner, and one u8xi8
    // quantized case.

    /** NCHW, batch=2 (reuses BS4/IC4/IH4/IW4/KH4/KW4/OC4 from the NHWC GEMM case above -- same
     *  K = IC4*KH4*KW4 = 70 >= 2*kMaxContractTile, not a multiple of 32, stride=2, dilation=2,
     *  SAME, with bias), vs. the existing {@link #conv2dNchwGemmCase} (BS4N=1): batch=2 means a
     *  real axis (B) now precedes the channel axis AND a real axis (H or W) follows it, so this
     *  is case (c) -- the staged two-part GEMM, its EMIT asserted below. */
    private static ConvCase conv2dNchwGemmBatch2Case(SameDiff sd, DataType dtype) {
        INDArray inputArr = randomish(dtype, new long[]{BS4, IC4, IH4, IW4}, 1f);
        INDArray weightsArr = randomish(dtype, new long[]{KH4, KW4, IC4, OC4}, 0.2f);
        INDArray biasArr = randomish(dtype, new long[]{OC4}, 0.05f);
        SDVariable input = sd.constant("input", inputArr);
        SDVariable weights = sd.constant("weights", weightsArr);
        SDVariable bias = sd.constant("bias", biasArr);
        Conv2DConfig cfg = Conv2DConfig.builder().kH(KH4).kW(KW4).sH(2).sW(1).pH(0).pW(0).dH(2).dW(1)
                .paddingMode(PaddingMode.SAME).dataFormat(Conv2DConfig.NCHW).build();
        Conv2D op = new Conv2D(sd, input, weights, bias, cfg);
        return new ConvCase(op.opName(), op.outputVariables(), op.iArgs(), op.bArgs(),
                new INDArray[]{inputArr, weightsArr, biasArr});
    }

    @ParameterizedTest(name = "conv2d NCHW GEMM batch=2 (case c) lane={0} dtype={1}")
    @MethodSource("conv2dCases")
    void conv2dNchwGemmBatch2LaneParity(LaneUnderTest lane, DataType dtype) {
        laneParityGemm(lane, dtype, sd -> conv2dNchwGemmBatch2Case(sd, dtype), "conv2d(NCHW,GEMM,batch=2,caseC)");
    }

    /** NCHW, batch=3, VALID, no bias, unit stride/dilation (reuses IC5/IH5/IW5/KH5/KW5/OC5 --
     *  K=8, a tile multiple -- from the NHWC VALID/no-bias case above): the VALID/no-bias corner
     *  of case (c). */
    private static final long BS_BATCH3 = 3;

    private static ConvCase conv2dNchwGemmBatch3ValidNoBiasCase(SameDiff sd, DataType dtype) {
        INDArray inputArr = randomish(dtype, new long[]{BS_BATCH3, IC5, IH5, IW5}, 1f);
        INDArray weightsArr = randomish(dtype, new long[]{KH5, KW5, IC5, OC5}, 0.2f);
        SDVariable input = sd.constant("input", inputArr);
        SDVariable weights = sd.constant("weights", weightsArr);
        Conv2DConfig cfg = Conv2DConfig.builder().kH(KH5).kW(KW5).sH(1).sW(1).pH(0).pW(0).dH(1).dW(1)
                .paddingMode(PaddingMode.VALID).dataFormat(Conv2DConfig.NCHW).build();
        Conv2D op = new Conv2D(sd, input, weights, null, cfg);
        return new ConvCase(op.opName(), op.outputVariables(), op.iArgs(), op.bArgs(),
                new INDArray[]{inputArr, weightsArr});
    }

    @ParameterizedTest(name = "conv2d NCHW GEMM batch=3 VALID/no-bias (case c) lane={0} dtype={1}")
    @MethodSource("conv2dCases")
    void conv2dNchwGemmBatch3ValidNoBiasLaneParity(LaneUnderTest lane, DataType dtype) {
        laneParityGemm(lane, dtype, sd -> conv2dNchwGemmBatch3ValidNoBiasCase(sd, dtype),
                "conv2d(NCHW,GEMM,batch=3,VALID,noBias,caseC)");
    }

    /** NCDHW, batch=2 (reuses IC6/ID6/IH6/IW6/KD6/KH6/KW6/OC6 -- K=70 >= 2*kMaxContractTile,
     *  stride=2, dilation=2, SAME, with bias -- from the NDHWC GEMM case above, whose own
     *  BS6=1): case (c) for the 5D row. */
    private static final long BS6_BATCH2 = 2;

    private static ConvCase conv3dnewNcdhwGemmBatch2Case(SameDiff sd, DataType dtype) {
        INDArray inputArr = randomish(dtype, new long[]{BS6_BATCH2, IC6, ID6, IH6, IW6}, 1f);
        INDArray weightsArr = randomish(dtype, new long[]{KD6, KH6, KW6, IC6, OC6}, 0.2f);
        INDArray biasArr = randomish(dtype, new long[]{OC6}, 0.05f);
        SDVariable input = sd.constant("input", inputArr);
        SDVariable weights = sd.constant("weights", weightsArr);
        SDVariable bias = sd.constant("bias", biasArr);
        Conv3DConfig cfg = Conv3DConfig.builder().kD(KD6).kH(KH6).kW(KW6).sD(2).sH(1).sW(1).pD(0).pH(0).pW(0)
                .dD(2).dH(1).dW(1).biasUsed(true).paddingMode(PaddingMode.SAME).dataFormat(Conv3DConfig.NCDHW)
                .build();
        Conv3D op = new Conv3D(sd, new SDVariable[]{input, weights, bias}, cfg);
        return new ConvCase(op.opName(), op.outputVariables(), op.iArgs(), op.bArgs(),
                new INDArray[]{inputArr, weightsArr, biasArr});
    }

    @ParameterizedTest(name = "conv3dnew NCDHW GEMM batch=2 (case c) lane={0} dtype={1}")
    @MethodSource("conv3dnewCases")
    void conv3dnewNcdhwGemmBatch2LaneParity(LaneUnderTest lane, DataType dtype) {
        laneParityGemm(lane, dtype, sd -> conv3dnewNcdhwGemmBatch2Case(sd, dtype),
                "conv3dnew(NCDHW,GEMM,batch=2,caseC)");
    }

    /** NCDHW, batch=3, VALID, no bias, unit stride/dilation (reuses IC3/ID3/IH3/IW3/K3/OC3 --
     *  whose own BS3=1): the VALID/no-bias corner of case (c) for the 5D row. */
    private static final long BS3_BATCH3 = 3;

    private static ConvCase conv3dnewNcdhwGemmBatch3ValidNoBiasCase(SameDiff sd, DataType dtype) {
        INDArray inputArr = randomish(dtype, new long[]{BS3_BATCH3, IC3, ID3, IH3, IW3}, 1f);
        INDArray weightsArr = randomish(dtype, new long[]{K3, K3, K3, IC3, OC3}, 0.2f);
        SDVariable input = sd.constant("input", inputArr);
        SDVariable weights = sd.constant("weights", weightsArr);
        Conv3DConfig cfg = Conv3DConfig.builder().kD(K3).kH(K3).kW(K3).sD(1).sH(1).sW(1).pD(0).pH(0).pW(0)
                .dD(1).dH(1).dW(1).biasUsed(false).paddingMode(PaddingMode.VALID).dataFormat(Conv3DConfig.NCDHW)
                .build();
        Conv3D op = new Conv3D(sd, new SDVariable[]{input, weights}, cfg);
        return new ConvCase(op.opName(), op.outputVariables(), op.iArgs(), op.bArgs(),
                new INDArray[]{inputArr, weightsArr});
    }

    @ParameterizedTest(name = "conv3dnew NCDHW GEMM batch=3 VALID/no-bias (case c) lane={0} dtype={1}")
    @MethodSource("conv3dnewCases")
    void conv3dnewNcdhwGemmBatch3ValidNoBiasLaneParity(LaneUnderTest lane, DataType dtype) {
        laneParityGemm(lane, dtype, sd -> conv3dnewNcdhwGemmBatch3ValidNoBiasCase(sd, dtype),
                "conv3dnew(NCDHW,GEMM,batch=3,VALID,noBias,caseC)");
    }

    /** NCHW, batch=2 (BS7, reused from the NHWC quantized case above), u8xi8: case (c) under the
     *  quantized Sigma-w/zero-point-correction epilogue (ConvolutionGemmTemplates.h's Sigma-w
     *  pre-stage and correction epilogue) -- the staged GEMM like the float case (c) rows above,
     *  with the quantized epilogue running in the epilogue part over the scratch it reads back. */
    private static ConvCase conv2dNchwQuantizedGemmBatch2Case(SameDiff sd) {
        INDArray inputArr = randomishU8(new long[]{BS7, IC7, IH7, IW7});
        INDArray weightsArr = randomishI8(new long[]{KH7, KW7, IC7, OC7});
        SDVariable input = sd.constant("input", inputArr);
        SDVariable weights = sd.constant("weights", weightsArr);
        Conv2DConfig cfg = Conv2DConfig.builder().kH(KH7).kW(KW7).sH(1).sW(1).pH(0).pW(0).dH(1).dW(1)
                .paddingMode(PaddingMode.VALID).dataFormat(Conv2DConfig.NCHW).build();
        Conv2D op = new Conv2D(sd, input, weights, null, cfg);
        return new ConvCase(op.opName(), op.outputVariables(), op.iArgs(), op.bArgs(),
                new INDArray[]{inputArr, weightsArr});
    }

    @ParameterizedTest(name = "conv2d NCHW GEMM batch=2 quantized(u8xi8) (case c) lane={0}")
    @MethodSource("gemmLaneOnly")
    void conv2dNchwQuantizedGemmBatch2LaneParity(LaneUnderTest lane) {
        laneParityGemm(lane, DataType.UINT8, ConvGemmLaneParityTest::conv2dNchwQuantizedGemmBatch2Case,
                "conv2d(NCHW,GEMM,batch=2,u8xi8,caseC)", quantizedGemmEmits(lane));
    }

    private static INDArray randomishU8(long[] shape) {
        long n = 1;
        for (long d : shape) n *= d;
        int[] data = new int[(int) n];
        for (int i = 0; i < n; i++) data[i] = i % 200;
        return Nd4j.createFromArray(data).reshape(shape).castTo(DataType.UINT8);
    }

    private static INDArray randomishI8(long[] shape) {
        long n = 1;
        for (long d : shape) n *= d;
        int[] data = new int[(int) n];
        for (int i = 0; i < n; i++) data[i] = (i % 20) - 10;
        return Nd4j.createFromArray(data).reshape(shape).castTo(DataType.INT8);
    }

    // ------------------------------------------------------------------ shared machinery

    private static final class ConvCase {
        final String opName;
        final SDVariable[] outs;
        final long[] iArgs;
        final boolean[] bArgs;
        final INDArray[] rawInputs;

        ConvCase(String opName, SDVariable[] outs, long[] iArgs, boolean[] bArgs, INDArray[] rawInputs) {
            this.opName = opName;
            this.outs = outs;
            this.iArgs = iArgs;
            this.bArgs = bArgs;
            this.rawInputs = rawInputs;
        }
    }

    private static void laneParity(LaneUnderTest lane, DataType probeDtype, Function<SameDiff, ConvCase> build,
                                    String label) {
        lane.requireRunnable();
        String context = label + " " + lane + " " + probeDtype;
        INDArray[] expected = nativeEager(build);
        // The lane's own process-wide environment (LaneUnderTest#applyEnvironment): Triton's section
        // router leaves a CONVOLUTION section native ordered unless the category is opted in, so
        // without it the convolution never reaches the emitter this test asserts on.
        Runnable restoreEnvironment = lane.applyEnvironment();
        try (SameDiff sd = SameDiff.create()) {
            ConvCase c = build.apply(sd);
            sd.setGraphExecutionMode(lane.mode);
            String verdict = lane.callVerdict(sd, c.opName, probeDtype);
            assertNotEquals("DECLINE", verdict,
                    context + ": KernelSpec catalog declined " + c.opName + " (verdict=" + verdict + "): "
                            + lane.callCause(sd, c.opName, probeDtype));
            // Pinned before the plan's first, compiling call -- the contract's own -- for an admitted cell.
            try (LaneUnderTest.LanePin pin = lane.pinBeforeFirstCompile(sd, context)) {
                lane.assertCoverageContract(sd, c.opName, probeDtype,
                        () -> sd.output(Map.of(), names(c.outs)),
                        out -> KernelCatalogComparison.assertEngineConvolutionContractionBound(
                                lane.coverageEngineName, c.opName, c.iArgs, c.bArgs,
                                probeDtype, context, c.rawInputs, expected[0], fetch(c.outs, out)[0], 0),
                        context);
            }
        } finally {
            restoreEnvironment.run();
        }
    }

    /**
     * {@link #laneParity}, plus (F2) a check that the row's groups==1 GEMM CONTRACT was actually
     * EMITted on {@link LaneUnderTest#TRITON}/{@link LaneUnderTest#VULKAN} -- the two lanes whose
     * tensor table marks CONTRACT EMIT (design doc Sec. 3) -- whenever that lane's CONTRACT covers
     * {@code probeDtype} ({@link LaneUnderTest#tensorOpEmitsCovering}), and EXPANDed when it does
     * not, rather than merely admitted via the EXPAND branch or declined to the MAC loop. {@code admitScheduledConvolution}'s own DSP_DIAG
     * (RowDispatchTemplates.h, category COMPILE) records {@code "... GEMM admitted (EMIT)"} /
     * {@code "(EXPAND)"} / {@code "GEMM declined, MAC loop admitted instead"} once per admission;
     * {@link DspDiagnostics#scope} enables just the COMPILE category for this call only (the ring
     * records at any level, so {@link DspDiagnostics#LEVEL_FULL} is never needed here), and {@link
     * DspDiagnostics#getJsonReport()} drains it afterward. NVRTC/PTX (SIMT, EXPAND-only) are not
     * asserted on either way -- an EXPAND admission is equally legal, just not what this check is
     * for.
     */
    private static void laneParityGemm(LaneUnderTest lane, DataType probeDtype, Function<SameDiff, ConvCase> build,
                                        String label) {
        laneParityGemm(lane, probeDtype, build, label, lane.tensorOpEmitsCovering("CONTRACT", probeDtype));
    }

    /**
     * {@link #laneParityGemm} with the CONTRACT mode the lane's table implies: {@code expectEmit}
     * true asserts every admission EMITs, false that every admission EXPANDs (a lane whose
     * CONTRACT lists no tuple for the GEMM's types runs the central ordered expansion instead).
     */
    private static void laneParityGemm(LaneUnderTest lane, DataType probeDtype, Function<SameDiff, ConvCase> build,
                                        String label, boolean expectEmit) {
        if (lane != LaneUnderTest.TRITON && lane != LaneUnderTest.VULKAN) {
            laneParity(lane, probeDtype, build, label);
            return;
        }
        try (DspDiagnostics.Scope scope = DspDiagnostics.scope(DspDiagnostics.COMPILE)) {
            DspDiagnostics.clear();
            laneParity(lane, probeDtype, build, label);
            String report = DspDiagnostics.getJsonReport();
            String expected = expectEmit ? "GEMM admitted (EMIT)" : "GEMM admitted (EXPAND)";
            String unexpected = expectEmit ? "GEMM admitted (EXPAND)" : "GEMM admitted (EMIT)";
            assertTrue(report.contains(expected) && !report.contains(unexpected),
                    label + " " + lane + ": expected the groups=1 convolution GEMM CONTRACT to be "
                            + (expectEmit ? "EMITted (tt.dot / vulkanTensorContract)" : "EXPANDed")
                            + " at every admission, not " + (expectEmit ? "EXPANDed" : "EMITted")
                            + " or declined to the MAC loop -- diagnostics ring: " + report);
        }
    }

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
    private static INDArray[] nativeEager(Function<SameDiff, ConvCase> build) {
        boolean dspWasEnabled = InferenceSession.isDynamicShapePlanEnabled();
        Environment env = Nd4j.getEnvironment();
        boolean helpersWereAllowed = env.helpersAllowed();
        InferenceSession.setDynamicShapePlanEnabled(false);
        env.allowHelpers(false);
        try (SameDiff sd = SameDiff.create()) {
            ConvCase c = build.apply(sd);
            Map<String, INDArray> out = sd.output(Map.of(), names(c.outs));
            return fetch(c.outs, out);
        } finally {
            env.allowHelpers(helpersWereAllowed);
            InferenceSession.setDynamicShapePlanEnabled(dspWasEnabled);
        }
    }

    private static INDArray randomish(DataType dtype, long[] shape, float base) {
        long n = 1;
        for (long d : shape) n *= d;
        float[] data = new float[(int) n];
        for (int i = 0; i < n; i++) {
            data[i] = base + i * 0.37f - (i % 3) * 0.11f;
        }
        return Nd4j.createFromArray(data).reshape(shape).castTo(dtype);
    }

    /** FLOAT values in [-scale, scale): unlike {@link #randomish}, stays bounded at layer-sized shapes. */
    private static INDArray bounded(long[] shape, float scale) {
        long n = 1;
        for (long d : shape) n *= d;
        float[] data = new float[(int) n];
        for (int i = 0; i < n; i++) {
            data[i] = scale * ((i * 37L % 101) / 50.5f - 1f);
        }
        return Nd4j.createFromArray(data).reshape(shape);
    }

    /** A varying small-magnitude INT32 fill -- the F3 integer-input operand. */
    private static INDArray randomishInt(long[] shape) {
        long n = 1;
        for (long d : shape) n *= d;
        int[] data = new int[(int) n];
        for (int i = 0; i < n; i++) {
            data[i] = (i % 5) - 2;
        }
        return Nd4j.createFromArray(data).reshape(shape).castTo(DataType.INT32);
    }
}
