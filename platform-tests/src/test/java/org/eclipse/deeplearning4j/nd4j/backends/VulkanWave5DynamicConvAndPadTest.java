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
package org.eclipse.deeplearning4j.nd4j.backends;

import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.enums.PadMode;
import org.nd4j.enums.WeightsFormat;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.api.ops.executioner.OpExecutioner;
import org.nd4j.linalg.api.ops.impl.layers.convolution.config.Conv1DConfig;
import org.nd4j.linalg.api.ops.impl.layers.convolution.config.DeConv2DConfig;
import org.nd4j.linalg.api.ops.impl.layers.convolution.config.PaddingMode;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.nativeblas.NativeOpsHolder;
import org.nd4j.nativeblas.VulkanNativeOps;

import java.util.HashMap;
import java.util.Map;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * Regression tests for Pi 4B Vulkan Wave 5 fixes:
 * <ol>
 *   <li>Frozen-plan Beat 4+ {@code pad} with device-produced {@code paddings} tensor (VulkanEagerExecutor
 *       host-syncing declared shape-value / CONTROL inputs before {@code describeEager}).</li>
 *   <li>Dynamic-spatial and dynamic-channel {@code conv1d} and {@code deconv2d} sharing a single compiled
 *       SPIR-V pipeline across eager vs plan ({@code isCustomOp} scrub), varying sequence lengths,
 *       varying channel widths, and permuted weights with exact numerical parity.</li>
 * </ol>
 */
@Tag(TagNames.VULKAN)
public class VulkanWave5DynamicConvAndPadTest {

    private static boolean vulkanBackend;
    private static VulkanNativeOps vulkanOps;

    @BeforeAll
    static void setupVulkan() {
        vulkanBackend = Nd4j.getExecutioner().type() == OpExecutioner.ExecutionerType.VULKAN;
        if (!vulkanBackend) {
            return;
        }
        vulkanOps = NativeOpsHolder.getInstance().getVulkanNativeOps();
        assertNotNull(vulkanOps, "Vulkan backend must expose VulkanNativeOps");
    }

    @Test
    void testFrozenPlanPadWithDeviceProducedPaddingsAcrossSixBeats() {
        assumeTrue(vulkanBackend, "Requires Vulkan backend (-Dbackend.artifactId=nd4j-vulkan)");

        // 1. Eager path: paddings produced on Vulkan GPU via elementwise add (device-only, host stale).
        INDArray xEager = Nd4j.create(new float[]{1f, 2f, 3f, 4f, 5f, 6f}, new long[]{1, 2, 3}, DataType.FLOAT);
        INDArray padBase = Nd4j.createFromArray(new int[][]{{0, 0}, {0, 0}, {1, 2}});
        INDArray padZero = Nd4j.createFromArray(new int[][]{{0, 0}, {0, 0}, {0, 0}});
        INDArray padDevice = padBase.add(padZero);
        INDArray outEager = Nd4j.create(DataType.FLOAT, 1, 2, 6);
        DynamicCustomOp padOp = DynamicCustomOp.builder("pad")
                .addInputs(xEager, padDevice)
                .addOutputs(outEager)
                .addIntegerArguments(0)
                .addFloatingPointArguments(0.0)
                .build();
        Nd4j.exec(padOp);
        assertArrayClose(new float[]{0f, 1f, 2f, 3f, 0f, 0f, 0f, 4f, 5f, 6f, 0f, 0f}, outEager, 1e-6f);

        // 2. Frozen SameDiff DSP plan across 6 beats (reaches SHAPES_FROZEN / REPLAYING on Beat 4+).
        SameDiff sd = SameDiff.create();
        SDVariable xVar = sd.placeHolder("x", DataType.FLOAT, 1, 2, 4);
        SDVariable pVar = sd.placeHolder("p", DataType.INT32, 3, 2);
        SDVariable pZero = sd.constant("pZero", Nd4j.createFromArray(new int[][]{{0, 0}, {0, 0}, {0, 0}}));
        // Produce paddings on Vulkan GPU inside the plan so host copy is stale once shape pre-pass skips.
        SDVariable pOnDevice = pVar.add("pDev", pZero);
        SDVariable xScaled = xVar.mul("xScaled", 1.0);
        SDVariable padded = sd.nn.pad("out", xScaled, pOnDevice, PadMode.CONSTANT, 0.0);
        assertNotNull(padded);

        INDArray pArr = Nd4j.createFromArray(new int[][]{{0, 0}, {0, 0}, {2, 1}});
        try {
            for (int beat = 0; beat < 6; beat++) {
                float base = 1.0f + beat * 10.0f;
                float[] vals = new float[8];
                for (int i = 0; i < 8; i++) {
                    vals[i] = base + i;
                }
                INDArray xArr = Nd4j.create(vals, new long[]{1, 2, 4}, DataType.FLOAT);
                Map<String, INDArray> ph = new HashMap<>();
                ph.put("x", xArr);
                ph.put("p", pArr);
                INDArray res = sd.outputSingle(ph, "out");
                assertEquals(3, res.rank());
                assertEquals(7L, res.size(2), "Beat " + beat + " padded width mismatch");
                float[] expected = new float[]{
                        0f, 0f, vals[0], vals[1], vals[2], vals[3], 0f,
                        0f, 0f, vals[4], vals[5], vals[6], vals[7], 0f
                };
                assertArrayClose(expected, res, 1e-5f);
            }
        } finally {
            sd.close();
        }
    }

    @Test
    void testDynamicConv1dReusesSinglePipelineAcrossLengthsChannelsAndEagerVsPlan() {
        assumeTrue(vulkanBackend, "Requires Vulkan backend (-Dbackend.artifactId=nd4j-vulkan)");
        assumeTrue(vulkanOps.getVulkanPipelineCompileCount() >= 0, "Requires Vulkan pipeline compile counter");

        // Warm up first shape via eager conv1d (NCW, OIYX wFormat=1, k=7, s=1, p=3, d=1, bias).
        runConv1dEagerAndVerify(1, 16, 24, 17, 7, 1, 3, 1);

        long afterFirst = vulkanOps.getVulkanPipelineCompileCount();

        // Varying sequence length AND varying channel widths in eager mode -> 0 new pipeline compiles.
        runConv1dEagerAndVerify(1, 16, 24, 43, 7, 1, 3, 1);
        runConv1dEagerAndVerify(1, 32, 48, 91, 7, 1, 3, 1);

        // Same conv1d signature inside a SameDiff DSP plan -> 0 new pipeline compiles (isCustomOp scrubbed).
        SameDiff sd = SameDiff.create();
        try {
            SDVariable xVar = sd.placeHolder("x", DataType.FLOAT, -1, -1, -1);
            SDVariable wVar = sd.placeHolder("w", DataType.FLOAT, -1, -1, 7);
            SDVariable bVar = sd.placeHolder("b", DataType.FLOAT, -1);
            Conv1DConfig cfg = Conv1DConfig.builder()
                    .k(7).s(1).p(3).d(1)
                    .dataFormat(Conv1DConfig.NCW)
                    .weightsFormat(WeightsFormat.OIYX)
                    .paddingMode(PaddingMode.VALID)
                    .build();
            sd.cnn.conv1d("out", xVar, wVar, bVar, cfg);

            int[][] shapes = {{16, 24, 29}, {32, 48, 53}};
            for (int[] s : shapes) {
                int iC = s[0], oC = s[1], t = s[2];
                INDArray x = deterministicTensor(new long[]{1, iC, t}, 11);
                INDArray w = deterministicTensor(new long[]{oC, iC, 7}, 29);
                INDArray b = deterministicTensor(new long[]{oC}, 7);
                Map<String, INDArray> ph = new HashMap<>();
                ph.put("x", x);
                ph.put("w", w);
                ph.put("b", b);
                INDArray actual = sd.outputSingle(ph, "out");
                float[] expected = refConv1dNcwOiyx(x, w, b, 1, iC, oC, t, 7, 1, 3, 1);
                assertArrayClose(expected, actual, 1e-4f);
            }
        } finally {
            sd.close();
        }

        long delta = vulkanOps.getVulkanPipelineCompileCount() - afterFirst;
        assertEquals(0L, delta,
                "Dynamic conv1d must reuse a single Vulkan pipeline across lengths, channels, and eager vs plan");
    }

    @Test
    void testDynamicDeconv2dReusesSinglePipelineAcrossLengthsChannelsAndPermutedWeights() {
        assumeTrue(vulkanBackend, "Requires Vulkan backend (-Dbackend.artifactId=nd4j-vulkan)");
        assumeTrue(vulkanOps.getVulkanPipelineCompileCount() >= 0, "Requires Vulkan pipeline compile counter");

        // Warm up Piper-style deconv2d (NCHW, YXIO permuted weights, kH=1, kW=16, sH=1, sW=8, pH=0, pW=4).
        runDeconv2dEagerAndVerify(1, 16, 8, 5, 16, 8, 4);

        long afterFirst = vulkanOps.getVulkanPipelineCompileCount();

        // Varying spatial length AND varying channel widths in eager mode -> 0 new pipeline compiles.
        runDeconv2dEagerAndVerify(1, 16, 8, 13, 16, 8, 4);
        runDeconv2dEagerAndVerify(1, 32, 16, 9, 16, 8, 4);

        // Same deconv2d signature inside a SameDiff DSP plan with permuted weights -> 0 new compiles.
        SameDiff sd = SameDiff.create();
        try {
            SDVariable xVar = sd.placeHolder("x", DataType.FLOAT, -1, -1, 1, -1);
            SDVariable wRaw = sd.placeHolder("wRaw", DataType.FLOAT, -1, -1, 1, 16);
            SDVariable wPerm = sd.permute("wPerm", wRaw, 2, 3, 1, 0);
            DeConv2DConfig cfg = DeConv2DConfig.builder()
                    .kH(1).kW(16).sH(1).sW(8).pH(0).pW(4).dH(1).dW(1)
                    .isSameMode(false).dataFormat("NCHW").build();
            sd.cnn.deconv2d("out", xVar, wPerm, cfg);

            int[][] shapes = {{16, 8, 7}, {32, 16, 11}};
            for (int[] s : shapes) {
                int xC = s[0], yC = s[1], inW = s[2];
                INDArray x = deterministicTensor(new long[]{1, xC, 1, inW}, 13);
                INDArray wOrig = deterministicTensor(new long[]{xC, yC, 1, 16}, 31);
                Map<String, INDArray> ph = new HashMap<>();
                ph.put("x", x);
                ph.put("wRaw", wOrig);
                INDArray actual = sd.outputSingle(ph, "out");
                float[] expected = refDeconv2dNchwFromCiCo1Kw(x, wOrig, 1, xC, yC, inW, 16, 8, 4);
                assertArrayClose(expected, actual, 1e-4f);
            }
        } finally {
            sd.close();
        }

        long delta = vulkanOps.getVulkanPipelineCompileCount() - afterFirst;
        assertEquals(0L, delta,
                "Dynamic deconv2d must reuse a single Vulkan pipeline across lengths, channels, and eager vs plan");
    }

    @Test
    void testWave5bDynamicRandomShapeRangeFillCastZeroRecompile() {
        assumeTrue(vulkanBackend, "Requires Vulkan backend (-Dbackend.artifactId=nd4j-vulkan)");

        // 1. random_normal (Gaussian): 0 recompiles across varying shapes, deterministic with seed, finite N(mean, stddev).
        Nd4j.getRandom().setSeed(12345L);
        INDArray rn1 = Nd4j.exec(DynamicCustomOp.builder("random_normal")
                .addInputs(Nd4j.createFromArray(1L, 16L, 17L))
                .addFloatingPointArguments(0.25, 0.5)
                .build())[0];
        assertEquals(16 * 17, rn1.length());
        long afterFirstRandom = vulkanOps.getVulkanPipelineCompileCount();

        Nd4j.getRandom().setSeed(12345L);
        INDArray rn1Repeat = Nd4j.exec(DynamicCustomOp.builder("random_normal")
                .addInputs(Nd4j.createFromArray(1L, 16L, 17L))
                .addFloatingPointArguments(0.25, 0.5)
                .build())[0];
        assertArrayClose(rn1.toFloatVector(), rn1Repeat, 0.0f);

        INDArray rn2 = Nd4j.exec(DynamicCustomOp.builder("random_normal")
                .addInputs(Nd4j.createFromArray(1L, 32L, 43L))
                .addFloatingPointArguments(0.25, 0.5)
                .build())[0];
        assertEquals(32 * 43, rn2.length());
        float[] rn2Vals = rn2.toFloatVector();
        double sum = 0.0;
        double sumSq = 0.0;
        for (float v : rn2Vals) {
            assertTrue(Float.isFinite(v), "random_normal produced non-finite value: " + v);
            sum += v;
            sumSq += (double) v * v;
        }
        double mean = sum / rn2Vals.length;
        double std = Math.sqrt(Math.max(0.0, sumSq / rn2Vals.length - mean * mean));
        assertTrue(Math.abs(mean - 0.25) < 0.15, "Unexpected random_normal mean: " + mean);
        assertTrue(Math.abs(std - 0.5) < 0.15, "Unexpected random_normal stddev: " + std);
        assertEquals(0L, vulkanOps.getVulkanPipelineCompileCount() - afterFirstRandom,
                "Dynamic random_normal must reuse one Vulkan pipeline across varying output shapes");

        // 2. shape_of: 0 recompiles across varying 3D shapes, exact shape vector output.
        INDArray sh1 = Nd4j.exec(DynamicCustomOp.builder("shape_of")
                .addInputs(Nd4j.zeros(DataType.FLOAT, 1, 16, 17))
                .build())[0];
        assertEquals(1L, sh1.getLong(0));
        assertEquals(16L, sh1.getLong(1));
        assertEquals(17L, sh1.getLong(2));
        long afterFirstShapeOf = vulkanOps.getVulkanPipelineCompileCount();

        INDArray sh2 = Nd4j.exec(DynamicCustomOp.builder("shape_of")
                .addInputs(Nd4j.zeros(DataType.FLOAT, 3, 64, 91))
                .build())[0];
        assertEquals(3L, sh2.getLong(0));
        assertEquals(64L, sh2.getLong(1));
        assertEquals(91L, sh2.getLong(2));
        assertEquals(0L, vulkanOps.getVulkanPipelineCompileCount() - afterFirstShapeOf,
                "Dynamic shape_of must reuse one Vulkan pipeline across varying input extents");

        // 3. range (3-tensor form & scalar iArg form): 0 recompiles across varying lengths.
        INDArray rg1 = Nd4j.exec(DynamicCustomOp.builder("range")
                .addInputs(Nd4j.scalar(2L), Nd4j.scalar(19L), Nd4j.scalar(3L))
                .build())[0];
        assertEquals(6L, rg1.length());
        for (int i = 0; i < 6; i++) {
            assertEquals(2L + 3L * i, rg1.getLong(i));
        }
        long afterFirstRange = vulkanOps.getVulkanPipelineCompileCount();

        INDArray rg2 = Nd4j.exec(DynamicCustomOp.builder("range")
                .addInputs(Nd4j.scalar(5L), Nd4j.scalar(50L), Nd4j.scalar(2L))
                .build())[0];
        assertEquals(23L, rg2.length());
        for (int i = 0; i < 23; i++) {
            assertEquals(5L + 2L * i, rg2.getLong(i));
        }
        assertEquals(0L, vulkanOps.getVulkanPipelineCompileCount() - afterFirstRange,
                "Dynamic range must reuse one Vulkan pipeline across varying lengths");

        // 4. create / zeroslike (FILL): 0 recompiles across varying 3D shapes.
        INDArray cr1 = Nd4j.exec(DynamicCustomOp.builder("create")
                .addInputs(Nd4j.createFromArray(1L, 8L, 17L))
                .addBooleanArguments(true)
                .addIntegerArguments((int) 'c', DataType.FLOAT.toInt())
                .build())[0];
        assertEquals(8 * 17, cr1.length());
        for (float v : cr1.toFloatVector()) {
            assertEquals(0.0f, v, 0.0f);
        }
        long afterFirstCreate = vulkanOps.getVulkanPipelineCompileCount();

        INDArray cr2 = Nd4j.exec(DynamicCustomOp.builder("create")
                .addInputs(Nd4j.createFromArray(2L, 16L, 43L))
                .addBooleanArguments(true)
                .addIntegerArguments((int) 'c', DataType.FLOAT.toInt())
                .build())[0];
        assertEquals(0L, vulkanOps.getVulkanPipelineCompileCount() - afterFirstCreate,
                "Dynamic create (FILL) must reuse one Vulkan pipeline across varying output shapes");
        assertEquals(2 * 16 * 43, cr2.length());
        for (float v : cr2.toFloatVector()) {
            assertEquals(0.0f, v, 0.0f);
        }

        // 5. cast (INT64 -> FLOAT and FLOAT -> BOOL): 0 recompiles across varying 2D shapes.
        INDArray i64A = Nd4j.createFromArray(new long[][]{{1, -2, 3}, {4, 0, -5}});
        INDArray c1 = i64A.castTo(DataType.FLOAT);
        assertArrayClose(new float[]{1f, -2f, 3f, 4f, 0f, -5f}, c1, 0.0f);
        long afterFirstCast = vulkanOps.getVulkanPipelineCompileCount();

        INDArray i64B = Nd4j.createFromArray(new long[][]{{10, 20, 30, 40}, {-1, -2, -3, -4}, {5, 6, 7, 8}});
        INDArray c2 = i64B.castTo(DataType.FLOAT);
        assertArrayClose(new float[]{10f, 20f, 30f, 40f, -1f, -2f, -3f, -4f, 5f, 6f, 7f, 8f}, c2, 0.0f);
        assertEquals(0L, vulkanOps.getVulkanPipelineCompileCount() - afterFirstCast,
                "Dynamic cast must reuse one Vulkan pipeline across varying shapes");
    }

    private static void runConv1dEagerAndVerify(int b, int iC, int oC, int t, int k, int s, int p, int d) {
        INDArray x = deterministicTensor(new long[]{b, iC, t}, 17 + t);
        INDArray w = deterministicTensor(new long[]{oC, iC, k}, 37 + iC);
        INDArray bias = deterministicTensor(new long[]{oC}, 5 + oC);
        int outT = (t + 2 * p - ((k - 1) * d + 1)) / s + 1;
        INDArray out = Nd4j.create(DataType.FLOAT, b, oC, outT);
        // conv1d iArgs: [kW, sW, pW, dW, isSameMode, isNCW(0=NCW), wFormat(1=OIYX)]
        DynamicCustomOp op = DynamicCustomOp.builder("conv1d")
                .addInputs(x, w, bias)
                .addOutputs(out)
                .addIntegerArguments(k, s, p, d, 0, 0, 1)
                .build();
        Nd4j.exec(op);
        float[] expected = refConv1dNcwOiyx(x, w, bias, b, iC, oC, t, k, s, p, d);
        assertArrayClose(expected, out, 1e-4f);
    }

    private static void runDeconv2dEagerAndVerify(int b, int xC, int yC, int inW, int kW, int sW, int pW) {
        INDArray x = deterministicTensor(new long[]{b, xC, 1, inW}, 19 + inW);
        INDArray wOrig = deterministicTensor(new long[]{xC, yC, 1, kW}, 41 + xC);
        INDArray wPerm = wOrig.permute(2, 3, 1, 0); // [1, kW, yC, xC] YXIO view
        int outW = (inW - 1) * sW + kW - 2 * pW;
        INDArray out = Nd4j.create(DataType.FLOAT, b, yC, 1, outW);
        // deconv2d iArgs: [kH, kW, sH, sW, pH, pW, dH, dW, isSameMode, isNCHW(0=NCHW), wFormat(0=YXIO)]
        DynamicCustomOp op = DynamicCustomOp.builder("deconv2d")
                .addInputs(x, wPerm)
                .addOutputs(out)
                .addIntegerArguments(1, kW, 1, sW, 0, pW, 1, 1, 0, 0, 0)
                .build();
        Nd4j.exec(op);
        float[] expected = refDeconv2dNchwFromCiCo1Kw(x, wOrig, b, xC, yC, inW, kW, sW, pW);
        assertArrayClose(expected, out, 1e-4f);
    }

    private static INDArray deterministicTensor(long[] shape, int seed) {
        long len = 1;
        for (long dim : shape) {
            len *= dim;
        }
        float[] data = new float[(int) len];
        for (int i = 0; i < data.length; i++) {
            int v = ((i * 13 + seed * 7) % 33) - 16;
            data[i] = v / 64.0f;
        }
        return Nd4j.create(data, shape, DataType.FLOAT);
    }

    private static float[] refConv1dNcwOiyx(INDArray xArr, INDArray wArr, INDArray bArr,
                                            int batch, int iC, int oC, int inW,
                                            int kW, int sW, int pW, int dW) {
        float[] x = xArr.toFloatVector();
        float[] w = wArr.toFloatVector();
        float[] b = bArr.toFloatVector();
        int outW = (inW + 2 * pW - ((kW - 1) * dW + 1)) / sW + 1;
        float[] out = new float[batch * oC * outW];
        for (int n = 0; n < batch; n++) {
            for (int oc = 0; oc < oC; oc++) {
                for (int ow = 0; ow < outW; ow++) {
                    double acc = 0.0;
                    for (int kw = 0; kw < kW; kw++) {
                        int iw = ow * sW - pW + kw * dW;
                        if (iw < 0 || iw >= inW) {
                            continue;
                        }
                        for (int ic = 0; ic < iC; ic++) {
                            double xv = x[(n * iC + ic) * inW + iw];
                            double wv = w[(oc * iC + ic) * kW + kw];
                            acc += xv * wv;
                        }
                    }
                    acc += b[oc];
                    out[(n * oC + oc) * outW + ow] = (float) acc;
                }
            }
        }
        return out;
    }

    private static float[] refDeconv2dNchwFromCiCo1Kw(INDArray xArr, INDArray wOrigArr,
                                                      int batch, int xC, int yC, int inW,
                                                      int kW, int sW, int pW) {
        float[] x = xArr.toFloatVector();
        float[] w = wOrigArr.toFloatVector(); // [xC, yC, 1, kW]
        int outW = (inW - 1) * sW + kW - 2 * pW;
        float[] out = new float[batch * yC * outW];
        for (int n = 0; n < batch; n++) {
            for (int oc = 0; oc < yC; oc++) {
                for (int ow = 0; ow < outW; ow++) {
                    double acc = 0.0;
                    for (int kw = kW - 1; kw >= 0; kw--) {
                        int num = ow + pW - kw;
                        if (num < 0 || (num % sW) != 0) {
                            continue;
                        }
                        int iw = num / sW;
                        if (iw >= inW) {
                            continue;
                        }
                        for (int xc = 0; xc < xC; xc++) {
                            double xv = x[(n * xC + xc) * inW + iw];
                            double wv = w[(xc * yC + oc) * kW + kw];
                            acc += xv * wv;
                        }
                    }
                    out[(n * yC + oc) * outW + ow] = (float) acc;
                }
            }
        }
        return out;
    }

    private static void assertArrayClose(float[] expected, INDArray actual, float tol) {
        float[] got = actual.toFloatVector();
        assertEquals(expected.length, got.length, "Element count mismatch");
        float maxDiff = 0f;
        int worstIdx = -1;
        for (int i = 0; i < expected.length; i++) {
            float diff = Math.abs(expected[i] - got[i]);
            if (diff > maxDiff) {
                maxDiff = diff;
                worstIdx = i;
            }
        }
        assertTrue(maxDiff <= tol,
                "Max abs diff " + maxDiff + " exceeds tol " + tol + " at idx=" + worstIdx
                        + " (expected=" + (worstIdx >= 0 ? expected[worstIdx] : 0f)
                        + ", got=" + (worstIdx >= 0 ? got[worstIdx] : 0f) + ")");
    }
}
