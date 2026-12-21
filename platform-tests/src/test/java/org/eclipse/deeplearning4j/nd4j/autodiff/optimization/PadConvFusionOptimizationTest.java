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

package org.eclipse.deeplearning4j.nd4j.autodiff.optimization;

import org.junit.jupiter.api.Assumptions;
import org.junit.jupiter.api.Test;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.internal.SameDiffOp;
import org.nd4j.autodiff.samediff.internal.Variable;
import org.nd4j.autodiff.samediff.optimize.GraphOptimizer;
import org.nd4j.autodiff.samediff.optimize.OptimizerSet;
import org.nd4j.autodiff.samediff.optimize.optimizations.PadConvFusionOptimizations;
import org.nd4j.enums.PadMode;
import org.nd4j.enums.WeightsFormat;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.impl.layers.convolution.Conv1D;
import org.nd4j.linalg.api.ops.impl.layers.convolution.DeConv2D;
import org.nd4j.linalg.api.ops.impl.layers.convolution.config.Conv1DConfig;
import org.nd4j.linalg.api.ops.impl.layers.convolution.config.Conv2DConfig;
import org.nd4j.linalg.api.ops.impl.layers.convolution.config.DeConv2DConfig;
import org.nd4j.linalg.api.ops.impl.layers.convolution.config.PaddingMode;
import org.nd4j.linalg.api.ops.impl.transforms.Pad;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.samediff.frameworkimport.onnx.importer.OnnxFrameworkImporter;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Arrays;
import java.util.Collections;
import java.util.List;
import java.util.Map;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Unit and numerical parity tests for {@link PadConvFusionOptimizations}.
 */
public class PadConvFusionOptimizationTest {

    @Test
    void testFoldSymmetricZeroPadIntoConv1D() {
        Nd4j.getRandom().setSeed(12345L);
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, 1, 8, 32);
        INDArray wArr = Nd4j.randn(DataType.FLOAT, 16, 8, 3);
        INDArray bArr = Nd4j.randn(DataType.FLOAT, 16);
        SDVariable w = sd.constant("w", wArr);
        SDVariable b = sd.constant("b", bArr);
        SDVariable pads = sd.constant("pads", Nd4j.createFromArray(new long[][]{{0, 0}, {0, 0}, {3, 3}}));

        SDVariable padded = sd.nn().pad("padded", x, pads, PadMode.CONSTANT, 0.0);
        Conv1DConfig cfg = Conv1DConfig.builder()
                .k(3)
                .s(1)
                .p(0)
                .d(3)
                .dataFormat(Conv1DConfig.NCW)
                .weightsFormat(WeightsFormat.OIYX)
                .paddingMode(PaddingMode.VALID)
                .build();
        SDVariable out = sd.cnn().conv1d("out", padded, w, b, cfg);

        INDArray input = Nd4j.randn(DataType.FLOAT, 1, 8, 32);
        INDArray expected = sd.outputSingle(Map.of("x", input), out.name());

        List<OptimizerSet> passes = Collections.singletonList(new PadConvFusionOptimizations());
        SameDiff optimized = GraphOptimizer.optimize(sd, Collections.singletonList(out.name()), passes);

        assertFalse(optimized.getOps().values().stream().anyMatch(op -> "pad".equals(op.getOp().opName())),
                "Symmetric zero pad before VALID Conv1D must be folded");
        Conv1D fusedConv = (Conv1D) optimized.getOps().values().stream()
                .filter(op -> op.getOp() instanceof Conv1D)
                .findFirst()
                .orElseThrow()
                .getOp();
        assertEquals(3L, fusedConv.iArgs()[2], "Folded Conv1D pW must equal padBefore");

        INDArray actual = optimized.outputSingle(Map.of("x", input), out.name());
        assertEquals(expected, actual);
    }

    @Test
    void testFoldSymmetricZeroPadIntoConv2D() {
        Nd4j.getRandom().setSeed(54321L);
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, 1, 4, 10, 12);
        SDVariable w = sd.constant("w", Nd4j.randn(DataType.FLOAT, 6, 4, 3, 3));
        SDVariable b = sd.constant("b", Nd4j.randn(DataType.FLOAT, 6));
        SDVariable pads = sd.constant("pads", Nd4j.createFromArray(new long[][]{{0, 0}, {0, 0}, {1, 1}, {2, 2}}));

        SDVariable padded = sd.nn().pad("padded", x, pads, PadMode.CONSTANT, 0.0);
        Conv2DConfig cfg = Conv2DConfig.builder()
                .kH(3).kW(3)
                .sH(1).sW(1)
                .pH(0).pW(0)
                .dH(1).dW(1)
                .dataFormat(Conv2DConfig.NCHW)
                .weightsFormat(WeightsFormat.OIYX)
                .paddingMode(PaddingMode.VALID)
                .build();
        SDVariable out = sd.cnn().conv2d("out", padded, w, b, cfg);

        INDArray input = Nd4j.randn(DataType.FLOAT, 1, 4, 10, 12);
        INDArray expected = sd.outputSingle(Map.of("x", input), out.name());

        List<OptimizerSet> passes = Collections.singletonList(new PadConvFusionOptimizations());
        SameDiff optimized = GraphOptimizer.optimize(sd, Collections.singletonList(out.name()), passes);

        assertFalse(optimized.getOps().values().stream().anyMatch(op -> "pad".equals(op.getOp().opName())),
                "Symmetric zero pad before VALID Conv2D must be folded");

        INDArray actual = optimized.outputSingle(Map.of("x", input), out.name());
        assertEquals(expected, actual);
    }

    @Test
    void testDoNotFoldAsymmetricOrNonZeroPad() {
        Nd4j.getRandom().setSeed(777L);
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, 1, 4, 16);
        SDVariable w = sd.constant("w", Nd4j.randn(DataType.FLOAT, 4, 4, 3));
        SDVariable padsAsym = sd.constant("padsAsym", Nd4j.createFromArray(new long[][]{{0, 0}, {0, 0}, {1, 2}}));
        SDVariable paddedAsym = sd.nn().pad("paddedAsym", x, padsAsym, PadMode.CONSTANT, 0.0);
        Conv1DConfig cfg = Conv1DConfig.builder()
                .k(3).s(1).p(0).d(1)
                .dataFormat(Conv1DConfig.NCW)
                .weightsFormat(WeightsFormat.OIYX)
                .paddingMode(PaddingMode.VALID)
                .build();
        SDVariable outAsym = sd.cnn().conv1d("outAsym", paddedAsym, w, cfg);

        SDVariable padsSym = sd.constant("padsSym", Nd4j.createFromArray(new long[][]{{0, 0}, {0, 0}, {1, 1}}));
        SDVariable paddedNonZero = sd.nn().pad("paddedNonZero", x, padsSym, PadMode.CONSTANT, 1.0);
        SDVariable outNonZero = sd.cnn().conv1d("outNonZero", paddedNonZero, w, cfg);

        INDArray input = Nd4j.randn(DataType.FLOAT, 1, 4, 16);
        INDArray expectedAsym = sd.outputSingle(Map.of("x", input), outAsym.name());
        INDArray expectedNonZero = sd.outputSingle(Map.of("x", input), outNonZero.name());

        List<OptimizerSet> passes = Collections.singletonList(new PadConvFusionOptimizations());
        SameDiff optimized = GraphOptimizer.optimize(sd, List.of(outAsym.name(), outNonZero.name()), passes);

        long padCount = optimized.getOps().values().stream().filter(op -> "pad".equals(op.getOp().opName())).count();
        assertEquals(2L, padCount, "Asymmetric and non-zero constant pads must NOT be folded");
        assertTrue(expectedAsym.equalsWithEps(optimized.outputSingle(Map.of("x", input), outAsym.name()), 1e-6));
        assertTrue(expectedNonZero.equalsWithEps(optimized.outputSingle(Map.of("x", input), outNonZero.name()), 1e-6));
    }

    @Test
    void testFuseBiasIntoDeConv2D1dLiftedAnd2d() {
        Nd4j.getRandom().setSeed(2026L);
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, 1, 16, 1, 13);
        // YXIO weights: [kH=1, kW=16, oC=8, iC=16]
        SDVariable w = sd.constant("w", Nd4j.randn(DataType.FLOAT, 1, 16, 8, 16).muli(0.1f));
        SDVariable b = sd.constant("b", Nd4j.randn(DataType.FLOAT, 8).muli(0.25f));
        DeConv2DConfig cfg = DeConv2DConfig.builder()
                .kH(1).kW(16).sH(1).sW(8).pH(0).pW(4).dH(1).dW(1)
                .isSameMode(false)
                .dataFormat("NCHW")
                .build();
        SDVariable deconv = sd.cnn().deconv2d("deconv", x, w, cfg);
        SDVariable sq = sd.squeeze("sq", deconv, 2);
        SDVariable bReshaped = sd.reshape("bReshaped", b, 1, -1, 1);
        SDVariable added = sd.math().add("added", sq, bReshaped);
        SDVariable out = sd.nn().leakyRelu("out", added, 0.1);

        INDArray input = Nd4j.randn(DataType.FLOAT, 1, 16, 1, 13);
        INDArray expected = sd.outputSingle(Map.of("x", input), out.name());

        List<OptimizerSet> passes = Collections.singletonList(new PadConvFusionOptimizations());
        SameDiff optimized = GraphOptimizer.optimize(sd, Collections.singletonList(out.name()), passes);

        assertFalse(optimized.getOps().values().stream().anyMatch(op -> "add".equals(op.getOp().opName())),
                "Trailing bias add after deconv2d+squeeze must be fused into deconv2d");
        assertFalse(optimized.getOps().values().stream().anyMatch(op -> "reshape".equals(op.getOp().opName())),
                "Dead bias reshape must be removed after deconv2d bias fusion");
        long deconvWithBias = optimized.getOps().values().stream()
                .filter(op -> op.getOp() instanceof DeConv2D && op.getInputsToOp().size() == 3)
                .count();
        assertEquals(1L, deconvWithBias, "DeConv2D must receive the 1D bias as its 3rd input");

        INDArray actual = optimized.outputSingle(Map.of("x", input), out.name());
        assertTrue(expected.equalsWithEps(actual, 1e-5),
                "Fused deconv2d+bias output must match unfused deconv2d+squeeze+add");
    }

    @Test
    void testDynamicConv1dAndDeconv2dEdgeWidthsAndSameModeParity() {
        Nd4j.getRandom().setSeed(6060L);
        // Exercise Wave 6 4-pixel tiled conv1d across tail/edge/interior widths (1..129) and SAME mode,
        // and 4-pixel same-phase stride-aligned deconv2d across sW=2,8 (VALID and SAME) with and without bias.
        int[] convWidths = {1, 2, 3, 4, 5, 7, 13, 64, 129};
        INDArray wConv = Nd4j.randn(DataType.FLOAT, 7, 12, 8).muli(0.1f);
        INDArray bConv = Nd4j.randn(DataType.FLOAT, 8).muli(0.2f);
        for (int w : convWidths) {
            INDArray x = Nd4j.randn(DataType.FLOAT, 2, 12, w);
            for (PaddingMode mode : new PaddingMode[]{PaddingMode.VALID, PaddingMode.SAME}) {
                SameDiff sd = SameDiff.create();
                SDVariable xVar = sd.placeHolder("x", DataType.FLOAT, 2, 12, w);
                SDVariable wVar = sd.constant("w", wConv.dup());
                SDVariable bVar = sd.constant("b", bConv.dup());
                Conv1DConfig cfg = Conv1DConfig.builder()
                        .k(7).s(1).p(mode == PaddingMode.VALID ? 9 : 0).d(3)
                        .dataFormat(Conv1DConfig.NCW)
                        .weightsFormat(WeightsFormat.YXIO)
                        .paddingMode(mode)
                        .build();
                SDVariable yVar = sd.cnn().conv1d("y", xVar, wVar, bVar, cfg);
                INDArray y = sd.outputSingle(Map.of("x", x), yVar.name());
                assertEquals(2L, y.size(0));
                assertEquals(8L, y.size(1));
                assertEquals((long) w, y.size(2));
                assertFalse(y.isNaN().any(), "conv1d output must not contain NaN for w=" + w + " mode=" + mode);
                int pad = mode == PaddingMode.VALID ? 9 : Math.max(0, (w - 1) + (7 - 1) * 3 + 1 - w) / 2;
                int[] sampleWs = w <= 4 ? new int[]{0, w - 1} : new int[]{0, 1, 3, 4, w / 2, w - 2, w - 1};
                for (int ow : sampleWs) {
                    float acc = 0.0f;
                    for (int kw = 0; kw < 7; kw++) {
                        int iw = ow - pad + kw * 3;
                        if (iw >= 0 && iw < w) {
                            for (int ic = 0; ic < 12; ic++) {
                                acc += x.getFloat(0, ic, iw) * wConv.getFloat(kw, ic, 3);
                            }
                        }
                    }
                    acc += bConv.getFloat(3);
                    assertEquals(acc, y.getFloat(0, 3, ow), 1e-4f,
                            "conv1d mismatch at w=" + w + " mode=" + mode + " ow=" + ow);
                }
            }
        }

        // Exercise Wave 6 1D-lifted deconv2d (kW=16, sW=8, pW=4 and kW=4, sW=2, pW=1) across widths 1..17
        int[][] deconvConfigs = {
                {16, 8, 4},
                {4, 2, 1}
        };
        int[] deconvInWidths = {1, 2, 3, 5, 17};
        for (int[] dc : deconvConfigs) {
            int kW = dc[0];
            int sW = dc[1];
            int pW = dc[2];
            INDArray wDeconv = Nd4j.randn(DataType.FLOAT, 1, kW, 6, 10).muli(0.1f);
            INDArray bDeconv = Nd4j.randn(DataType.FLOAT, 6).muli(0.2f);
            for (int iw : deconvInWidths) {
                INDArray x = Nd4j.randn(DataType.FLOAT, 2, 10, 1, iw);
                for (boolean same : new boolean[]{false, true}) {
                    SameDiff sd = SameDiff.create();
                    SDVariable xVar = sd.placeHolder("x", DataType.FLOAT, 2, 10, 1, iw);
                    SDVariable wVar = sd.constant("w", wDeconv.dup());
                    SDVariable bVar = sd.constant("b", bDeconv.dup());
                    DeConv2DConfig cfg = DeConv2DConfig.builder()
                            .kH(1).kW(kW).sH(1).sW(sW).pH(0).pW(same ? 0 : pW).dH(1).dW(1)
                            .isSameMode(same)
                            .dataFormat("NCHW")
                            .build();
                    SDVariable yVar = sd.cnn().deconv2d("y", xVar, wVar, bVar, cfg);
                    INDArray y = sd.outputSingle(Map.of("x", x), yVar.name());
                    int oW = (int) y.size(3);
                    assertEquals(2L, y.size(0));
                    assertEquals(6L, y.size(1));
                    assertEquals(1L, y.size(2));
                    assertFalse(y.isNaN().any(), "deconv2d output must not contain NaN");
                    int pad = same ? ((iw - 1) * sW + kW - oW) / 2 : pW;
                    int[] sampleWs;
                    if (oW <= 64) {
                        sampleWs = new int[oW];
                        for (int idx = 0; idx < oW; idx++) {
                            sampleWs[idx] = idx;
                        }
                    } else {
                        sampleWs = new int[]{0, 1, sW - 1, sW, oW / 2, oW - 2, oW - 1};
                    }
                    for (int ow : sampleWs) {
                        if (ow < 0 || ow >= oW) {
                            continue;
                        }
                        float acc = 0.0f;
                        for (int kw = kW - 1; kw >= 0; kw--) {
                            int num = ow + pad - kw;
                            if (num >= 0 && (num % sW) == 0) {
                                int inPos = num / sW;
                                if (inPos < iw) {
                                    float tap = 0.0f;
                                    for (int xc = 0; xc < 10; xc++) {
                                        tap += x.getFloat(0, xc, 0, inPos) * wDeconv.getFloat(0, kw, 2, xc);
                                    }
                                    acc += tap;
                                }
                            }
                        }
                        acc += bDeconv.getFloat(2);
                        assertEquals(acc, y.getFloat(0, 2, 0, ow), 1e-4f,
                                "deconv2d mismatch kW=" + kW + " sW=" + sW + " iw=" + iw + " same=" + same + " ow=" + ow);
                    }
                }
            }
        }
    }

    @Test
    void testRealPiperGraphOptimizerPadConvDiagnostics() {
        String dirProp = System.getProperty("piper.model.dir", "");
        Assumptions.assumeTrue(!dirProp.isBlank(), "Set -Dpiper.model.dir to run real Piper GraphOptimizer probe");
        Path modelPath = Path.of(dirProp, System.getProperty("piper.model.name", "en_US-lessac-medium.onnx"));
        Assumptions.assumeTrue(Files.isRegularFile(modelPath), "Missing " + modelPath);

        OnnxFrameworkImporter importer = new OnnxFrameworkImporter();
        try (SameDiff sd = importer.runImport(modelPath.toAbsolutePath().toString(), Collections.emptyMap(), false, false)) {
            int opsBefore = sd.getOps().size();
            int padBefore = 0;
            int padToConvBefore = 0;
            for (SameDiffOp op : sd.getOps().values()) {
                if (op.getOp() instanceof Pad) {
                    padBefore++;
                    String outName = op.getOutputsOfOp().get(0);
                    Variable outVar = sd.getVariables().get(outName);
                    List<String> consumers = outVar != null ? outVar.getInputsForOp() : null;
                    if (consumers != null && consumers.size() == 1) {
                        SameDiffOp cOp = sd.getOps().get(consumers.get(0));
                        if (cOp != null && cOp.getOp() instanceof Conv1D) {
                            padToConvBefore++;
                            if (padToConvBefore <= 5) {
                                String padsIn = op.getInputsToOp().get(1);
                                SDVariable padsVar = sd.getVariable(padsIn);
                                Variable padsV = sd.getVariables().get(padsIn);
                                String padsProd = padsV != null ? padsV.getOutputOfOp() : null;
                                SameDiffOp padsProdOp = padsProd != null ? sd.getOps().get(padsProd) : null;
                                Pad padOpFn = (Pad) op.getOp();
                                Conv1D convOpFn = (Conv1D) cOp.getOp();
                                System.out.printf("PIPER_PAD_CONV[%d] pad=%s padIArgs=%s padTArgs=%s padsVar=%s(type=%s,prod=%s) conv=%s convIArgs=%s%n",
                                        padToConvBefore, op.getName(),
                                        Arrays.toString(padOpFn.iArgs()),
                                        Arrays.toString(padOpFn.tArgs()),
                                        padsIn,
                                        padsVar != null ? padsVar.getVariableType() : null,
                                        padsProdOp != null ? padsProdOp.getOp().opName() : "none",
                                        cOp.getName(),
                                        Arrays.toString(convOpFn.iArgs()));
                            }
                        }
                    }
                }
            }
            System.out.printf("PIPER_OPT_BEFORE ops=%d pad=%d padToConv1d=%d outputs=%s%n",
                    opsBefore, padBefore, padToConvBefore, sd.outputs());
            try (SameDiff opt = GraphOptimizer.optimize(sd, sd.outputs())) {
                int opsAfter = opt.getOps().size();
                long padAfter = opt.getOps().values().stream().filter(o -> o.getOp() instanceof Pad).count();
                long fusedLnAfter = opt.getOps().values().stream()
                        .filter(o -> "fused_layer_norm".equals(o.getOp().opName()))
                        .count();
                System.out.printf("PIPER_OPT_AFTER sameInstance=%b ops=%d->%d pad=%d->%d fusedLayerNorm=%d%n",
                        opt == sd, opsBefore, opsAfter, padBefore, padAfter, fusedLnAfter);
                assertTrue(opsAfter < opsBefore, "GraphOptimizer must reduce Piper op count");
                assertTrue(padAfter < padBefore, "GraphOptimizer must fold Piper FFN Pad->Conv1D ops");
                assertTrue(fusedLnAfter >= 36, "GraphOptimizer must fuse all 36 Piper LayerNorm blocks");
            }
        }
    }

    @Test
    void testFuseVariableBiasIntoDeConv2D1dLiftedAndNwcPermutedPointwiseConv1dParity() {
        Nd4j.getRandom().setSeed(2027L);
        // 1. Verify FuseBiasIntoDeConv2D fuses ONNX-style VariableType.VARIABLE weights & [1, C, 1] bias.
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, 1, 16, 1, 13);
        SDVariable w = sd.var("w", Nd4j.randn(DataType.FLOAT, 1, 16, 8, 16).muli(0.1f));
        SDVariable b = sd.var("b", Nd4j.randn(DataType.FLOAT, 1, 8, 1).muli(0.25f));
        DeConv2DConfig cfg = DeConv2DConfig.builder()
                .kH(1).kW(16).sH(1).sW(8).pH(0).pW(4).dH(1).dW(1)
                .isSameMode(false)
                .dataFormat("NCHW")
                .build();
        SDVariable deconv = sd.cnn().deconv2d("deconv", x, w, cfg);
        SDVariable sq = sd.squeeze("sq", deconv, 2);
        SDVariable added = sd.math().add("added", sq, b);
        SDVariable out = sd.nn().leakyRelu("out", added, 0.1);

        INDArray input = Nd4j.randn(DataType.FLOAT, 1, 16, 1, 13);
        INDArray expected = sd.outputSingle(Map.of("x", input), out.name());

        List<OptimizerSet> passes = Collections.singletonList(new PadConvFusionOptimizations());
        SameDiff optimized = GraphOptimizer.optimize(sd, Collections.singletonList(out.name()), passes);

        assertFalse(optimized.getOps().values().stream().anyMatch(op -> "add".equals(op.getOp().opName())),
                "Trailing VARIABLE [1, C, 1] bias add after deconv2d+squeeze must be fused into deconv2d");
        long deconvWithBias = optimized.getOps().values().stream()
                .filter(op -> op.getOp() instanceof DeConv2D && op.getInputsToOp().size() == 3)
                .count();
        assertEquals(1L, deconvWithBias, "DeConv2D must receive the 1D bias as its 3rd input");
        INDArray actual = optimized.outputSingle(Map.of("x", input), out.name());
        assertTrue(expected.equalsWithEps(actual, 1e-5),
                "Fused VARIABLE deconv2d+bias output must match unfused deconv2d+squeeze+add");

        // 2. Verify zero-copy NWC-permuted [B, W, C] -> permute(0, 2, 1) -> [B, C, W] k=1 Conv1D matches dense NCW.
        INDArray xNwc = Nd4j.randn(DataType.FLOAT, 2, 256, 192).muli(0.2f);
        INDArray xPermView = xNwc.permute(0, 2, 1);
        INDArray xDenseNcw = xPermView.dup('c');
        INDArray wPw = Nd4j.randn(DataType.FLOAT, 192, 192, 1).muli(0.1f);
        INDArray bPw = Nd4j.randn(DataType.FLOAT, 192).muli(0.05f);
        Conv1DConfig pwCfg = Conv1DConfig.builder()
                .k(1).s(1).p(0).d(1)
                .dataFormat(Conv1DConfig.NCW)
                .weightsFormat(WeightsFormat.OIYX)
                .paddingMode(PaddingMode.VALID)
                .build();
        SameDiff pwSd = SameDiff.create();
        SDVariable px = pwSd.placeHolder("x", DataType.FLOAT, 2, 192, 256);
        SDVariable pw = pwSd.constant("w", wPw);
        SDVariable pb = pwSd.constant("b", bPw);
        SDVariable py = pwSd.cnn().conv1d("y", px, pw, pb, pwCfg);
        INDArray outDense = pwSd.outputSingle(Map.of("x", xDenseNcw), py.name());
        INDArray outPerm = pwSd.outputSingle(Map.of("x", xPermView), py.name());
        assertTrue(outDense.equalsWithEps(outPerm, 1e-4),
                "Zero-copy NWC-permuted k=1 Conv1D must match dense NCW Conv1D");
    }
}
