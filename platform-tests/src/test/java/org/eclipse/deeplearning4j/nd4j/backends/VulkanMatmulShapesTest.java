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

import lombok.extern.slf4j.Slf4j;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.execution.DspPlanAssertions;
import org.nd4j.common.config.ND4JSystemProperties;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.api.blas.params.MMulTranspose;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.device.DeviceType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.impl.reduce.Mmul;
import org.nd4j.linalg.api.ops.impl.reduce.MmulBp;
import org.nd4j.linalg.api.ops.impl.transforms.custom.FusedGemmSwiglu;
import org.nd4j.linalg.api.ops.impl.transforms.custom.FusedRmsNormSwiGLU;
import org.nd4j.linalg.api.ops.impl.transforms.custom.RmsNormLinear;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.indexing.NDArrayIndex;
import org.nd4j.nativeblas.MultiBackendNativeOpsHolder;
import org.nd4j.nativeblas.NativeOps;
import org.nd4j.nativeblas.NativeOpsHolder;

import java.util.ArrayList;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.function.IntFunction;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Shape coverage for the block-structured Vulkan matmul kernels (the CUDA
 * shapes: a workgroup per output row block with K split across invocations
 * and a workgroup tree reduction for GEMV / decode, shared-memory
 * TILE_M x TILE_N x TILE_K tiles with a per-invocation micro tile for GEMM,
 * f32 accumulation for f16 / bf16).
 *
 * <p>Every case is a one-op SameDiff graph compiled into a DSP plan that must
 * run as exactly one Vulkan compute dispatch, replayed with changing input data,
 * with no slot-by-slot or fallback execution. References are pure Java and
 * accumulate in double. Input values are k/64 with |k| <= 32, which are exact
 * in f32, f16 and bf16, so the reference sees exactly the stored operands and
 * the tolerances only cover accumulation order and output rounding.</p>
 *
 * <p>Run from platform-tests (needs a Vulkan device and HAVE_MLIR=1):</p>
 * <pre>
 *   /home/agibsonccc/dev-apps/mvn/bin/mvn -Ptest-vulkan -Dnd4j.dsp.graphExecutionMode=VULKAN -Dtest=VulkanMatmulShapesTest test
 * </pre>
 */
@Slf4j
@Tag(TagNames.VULKAN)
@DisplayName("Vulkan block GEMV / tiled GEMM: shapes, layouts, dtypes and decode throughput")
public class VulkanMatmulShapesTest {

    private static final String VULKAN_BINDINGS_CLASS =
            "org.nd4j.linalg.vulkan.bindings.Nd4jVulkan";
    private static final String OUTPUT = "out";
    /** Step 0 captures; every later step replays the captured dispatch with new data. */
    private static final int STEPS = 6;

    private static final float F32_ABS = 2.0e-3f;
    private static final float F32_REL = 2.0e-4f;
    private static final float F16_ABS = 2.0e-3f;
    private static final float F16_REL = 2.0e-3f;
    private static final float BF16_ABS = 2.0e-2f;
    private static final float BF16_REL = 1.0e-2f;

    private static NativeOps nativeOps;
    private static int selectedDeviceId;
    private static String selectedDeviceName;

    @BeforeAll
    static void setupVulkan() {
        assertNotNull(Nd4j.getBackend(),
                "The Vulkan test profile did not initialize an ND4J backend");
        NativeOps activeOps = NativeOpsHolder.getInstance().getDeviceNativeOps();
        assertNotNull(activeOps, "The Vulkan test profile did not initialize NativeOps");
        assertEquals(VULKAN_BINDINGS_CLASS, activeOps.getClass().getName(),
                "VulkanMatmulShapesTest must run through the Vulkan backend (-Ptest-vulkan)");
        nativeOps = MultiBackendNativeOpsHolder.getInstance()
                .getOpsForDeviceType(DeviceType.VULKAN_GPU);
        assertSame(activeOps, nativeOps,
                "NativeOpsHolder and the multi-backend registry must share one Vulkan binding");

        VulkanTestDevices.Selection selection = VulkanTestDevices.select(nativeOps);
        assertNotNull(selection, "VulkanMatmulShapesTest requires an enumerated Vulkan device");
        selectedDeviceId = selection.deviceId();
        selectedDeviceName = selection.deviceName();
        selection.activate();
        assertEquals("VULKAN",
                System.getProperty(ND4JSystemProperties.DSP_GRAPH_EXECUTION_MODE),
                "Run with -Dnd4j.dsp.graphExecutionMode=VULKAN");
        log.info("VulkanMatmulShapesTest selected device[{}]='{}'",
                selectedDeviceId, selectedDeviceName);
    }

    // ── GEMV (decode) ───────────────────────────────────────────────────────

    @Test
    @DisplayName("matmul M=1 GEMV: K and N up to 4096, including non-multiples of every tile")
    void decodeGemvShapes() {
        final long[][] kn = {
                {4096, 4096}, {4095, 4093}, {4096, 1}, {1, 4096},
                {17, 4093}, {4093, 17}, {896, 4864}, {2049, 2047}};
        for (long[] shape : kn) {
            final int k = (int) shape[0];
            final int n = (int) shape[1];
            runMatmul("gemv 1x" + k + "x" + n, DataType.FLOAT,
                    new long[]{1, k}, new long[]{k, n}, false, false, false, 1.0,
                    F32_ABS, F32_REL);
        }
    }

    @Test
    @DisplayName("matmul GEMV against a transposed [N, K] weight (K-fastest lanes), f32 and bf16")
    void decodeGemvTransposedWeight() {
        runMatmul("gemv 1x4096 * (4093x4096)^T f32", DataType.FLOAT,
                new long[]{1, 4096}, new long[]{4093, 4096}, false, true, false, 1.0,
                F32_ABS, F32_REL);
        runMatmul("gemv 1x4096 * (4095x4096)^T bf16", DataType.BFLOAT16,
                new long[]{1, 4096}, new long[]{4095, 4096}, false, true, false, 1.0,
                BF16_ABS, BF16_REL);
        runMatmul("gemv 1x2048 * 2048x4093 f16", DataType.HALF,
                new long[]{1, 2048}, new long[]{2048, 4093}, false, false, false, 1.0,
                F16_ABS, F16_REL);
    }

    @Test
    @DisplayName("matmul multi-vector GEMV (2..8 rows) with alpha, and a transposed result")
    void multiVectorGemv() {
        for (int rows = 2; rows <= 8; rows += 3) {
            runMatmul("gemv " + rows + "x1000x777 alpha=0.5", DataType.FLOAT,
                    new long[]{rows, 1000}, new long[]{1000, 777}, false, false, false, 0.5,
                    F32_ABS, F32_REL);
        }
        runMatmul("gemv (1000x5)^T x 1000x777 transZ", DataType.FLOAT,
                new long[]{1000, 5}, new long[]{1000, 777}, true, false, true, 1.0,
                F32_ABS, F32_REL);
    }

    @Test
    @DisplayName("matmul vector forms: [K]x[K,N], [M,K]x[K] (outputs along M) and the dot product")
    void vectorForms() {
        runMatmul("vector x matrix [4093]x[4093,1027]", DataType.FLOAT,
                new long[]{4093}, new long[]{4093, 1027}, false, false, false, 1.0,
                F32_ABS, F32_REL);
        runMatmul("matrix x vector [3001,1027]x[1027] f32", DataType.FLOAT,
                new long[]{3001, 1027}, new long[]{1027}, false, false, false, 1.0,
                F32_ABS, F32_REL);
        runMatmul("matrix x vector [3001,1027]x[1027] f16", DataType.HALF,
                new long[]{3001, 1027}, new long[]{1027}, false, false, false, 1.0,
                F16_ABS, F16_REL);
        runMatmul("dot [999]x[999]", DataType.FLOAT,
                new long[]{999}, new long[]{999}, false, false, false, 1.0,
                F32_ABS, F32_REL);
    }

    // ── tiled GEMM ──────────────────────────────────────────────────────────

    @Test
    @DisplayName("matmul odd GEMM 37x53x29: all eight transX/transY/transZ combinations")
    void oddGemmEveryTranspose() {
        final int m = 37;
        final int n = 29;
        final int k = 53;
        for (int bits = 0; bits < 8; bits++) {
            final boolean tA = (bits & 1) != 0;
            final boolean tB = (bits & 2) != 0;
            final boolean tC = (bits & 4) != 0;
            runMatmul("gemm 37x53x29 tA=" + tA + " tB=" + tB + " tC=" + tC,
                    DataType.FLOAT,
                    tA ? new long[]{k, m} : new long[]{m, k},
                    tB ? new long[]{n, k} : new long[]{k, n},
                    tA, tB, tC, 1.0, F32_ABS, F32_REL);
        }
    }

    @Test
    @DisplayName("matmul GEMM f16 / bf16 with f32 accumulation, prefill-sized and odd")
    void halfAndBfloatGemm() {
        runMatmul("gemm f16 65x130x97", DataType.HALF,
                new long[]{65, 130}, new long[]{130, 97}, false, false, false, 1.0,
                F16_ABS, F16_REL);
        runMatmul("gemm bf16 65x130x97 transposed", DataType.BFLOAT16,
                new long[]{130, 65}, new long[]{97, 130}, true, true, false, 1.0,
                BF16_ABS, BF16_REL);
        runMatmul("gemm bf16 128x2048x512", DataType.BFLOAT16,
                new long[]{128, 2048}, new long[]{2048, 512}, false, false, false, 1.0,
                BF16_ABS, BF16_REL);
        runMatmul("gemm f32 256x1024x1024 alpha=0.25", DataType.FLOAT,
                new long[]{256, 1024}, new long[]{1024, 1024}, false, false, false, 0.25,
                F32_ABS, F32_REL);
    }

    @Test
    @DisplayName("matmul batched and ONNX-broadcast GEMM on either side")
    void batchedAndBroadcastGemm() {
        runMatmul("batched [4,33,70]x[4,70,41]", DataType.FLOAT,
                new long[]{4, 33, 70}, new long[]{4, 70, 41}, false, false, false, 1.0,
                F32_ABS, F32_REL);
        runMatmul("batched rank-4 [2,3,9,16]x[2,3,16,11]", DataType.FLOAT,
                new long[]{2, 3, 9, 16}, new long[]{2, 3, 16, 11}, false, false, false, 1.0,
                F32_ABS, F32_REL);
        runMatmul("broadcast rhs [3,4,33,70]x[70,41]", DataType.FLOAT,
                new long[]{3, 4, 33, 70}, new long[]{70, 41}, false, false, false, 1.0,
                F32_ABS, F32_REL);
        runMatmul("broadcast lhs [17,70]x[6,70,41]", DataType.FLOAT,
                new long[]{17, 70}, new long[]{6, 70, 41}, false, false, false, 1.0,
                F32_ABS, F32_REL);
        // Equal-rank operands need equal batch extents (CPU matmul.cpp has no
        // size-1 batch broadcast between same-rank operands).
        runMatmul("batched transposed [4,70,33]^T x [4,41,70]^T", DataType.FLOAT,
                new long[]{4, 70, 33}, new long[]{4, 41, 70}, true, true, false, 1.0,
                F32_ABS, F32_REL);
        runMatmul("batched decode [8,1,2048]x[8,2048,128] bf16", DataType.BFLOAT16,
                new long[]{8, 1, 2048}, new long[]{8, 2048, 128}, false, false, false, 1.0,
                BF16_ABS, BF16_REL);
    }

    @Test
    @DisplayName("matmul F-order, strided and offset views read through their own strides")
    void fortranOrderAndViews() {
        final long[] aShape = {65, 130};
        final long[] bShape = {130, 97};
        // F-order A times a strided (stride-2 columns) view B.
        runMatmulLayouts("gemm F-order A x strided-view B f32", DataType.FLOAT,
                aShape, bShape, Layout.FORTRAN, Layout.STRIDED, F32_ABS, F32_REL);
        // Offset (row-sliced) view A times F-order B, bf16.
        runMatmulLayouts("gemm offset-view A x F-order B bf16", DataType.BFLOAT16,
                aShape, bShape, Layout.OFFSET, Layout.FORTRAN, BF16_ABS, BF16_REL);
        // Decode GEMV against an F-order weight (unit stride along K).
        runMatmulLayouts("gemv 1x2048 x F-order 2048x4093", DataType.FLOAT,
                new long[]{1, 2048}, new long[]{2048, 4093}, Layout.DENSE_C, Layout.FORTRAN,
                F32_ABS, F32_REL);
        // Decode GEMV from an offset activation view.
        runMatmulLayouts("gemv offset-view 1x4095 x 4095x1000", DataType.FLOAT,
                new long[]{1, 4095}, new long[]{4095, 1000}, Layout.OFFSET, Layout.DENSE_C,
                F32_ABS, F32_REL);
    }

    // ── matmul_bp ───────────────────────────────────────────────────────────

    @Test
    @DisplayName("matmul_bp: dX and dY are two block GEMMs in one dispatch, every transpose")
    void matmulBackward() {
        final int i = 33;
        final int k = 47;
        final int j = 29;
        for (int bits = 0; bits < 8; bits++) {
            final boolean tX = (bits & 1) != 0;
            final boolean tY = (bits & 2) != 0;
            final boolean tZ = (bits & 4) != 0;
            final double alpha = bits == 5 ? 0.75 : 1.0;
            final long[] xShape = tX ? new long[]{k, i} : new long[]{i, k};
            final long[] yShape = tY ? new long[]{j, k} : new long[]{k, j};
            final long[] eShape = tZ ? new long[]{j, i} : new long[]{i, j};
            final List<InputSpec> inputs = List.of(
                    new InputSpec("x", DataType.FLOAT, xShape, step -> values(step, 1, xShape)),
                    new InputSpec("y", DataType.FLOAT, yShape, step -> values(step, 2, yShape)),
                    new InputSpec("e", DataType.FLOAT, eShape, step -> values(step, 3, eShape)));
            final List<OutputSpec> outputs = List.of(
                    new OutputSpec(DataType.FLOAT, xShape, step -> matmulBpOracle(
                            values(step, 1, xShape), values(step, 2, yShape),
                            values(step, 3, eShape), i, k, j, tX, tY, tZ, alpha)[0],
                            F32_ABS, F32_REL),
                    new OutputSpec(DataType.FLOAT, yShape, step -> matmulBpOracle(
                            values(step, 1, xShape), values(step, 2, yShape),
                            values(step, 3, eShape), i, k, j, tX, tY, tZ, alpha)[1],
                            F32_ABS, F32_REL));
            runCase("matmul_bp tX=" + tX + " tY=" + tY + " tZ=" + tZ + " alpha=" + alpha,
                    "matmul_bp", inputs,
                    (sd, v) -> {
                        MMulTranspose mt = new MMulTranspose(tX, tY, tZ);
                        MmulBp op = alpha == 1.0
                                ? new MmulBp(sd, v.get("x"), v.get("y"), v.get("e"), mt)
                                : new MmulBp(sd, v.get("x"), v.get("y"), v.get("e"), mt, alpha);
                        return op.outputVariables();
                    },
                    outputs, STEPS);
        }
    }

    // ── fused projection recipes ────────────────────────────────────────────

    @Test
    @DisplayName("rms_norm_linear: decode GEMV, prefill GEMM, rank 3 and rank 4, f32 and bf16")
    void rmsNormLinear() {
        runRmsNormLinear("rms_norm_linear decode [1,2048]x[2048,4093]", DataType.FLOAT,
                new long[]{1, 2048}, 4093, F32_ABS, 1.0e-3f);
        runRmsNormLinear("rms_norm_linear decode bf16 [1,2048]x[2048,8192]", DataType.BFLOAT16,
                new long[]{1, 2048}, 8192, BF16_ABS, BF16_REL);
        runRmsNormLinear("rms_norm_linear prefill [96,512]x[512,300]", DataType.FLOAT,
                new long[]{96, 512}, 300, F32_ABS, 1.0e-3f);
        runRmsNormLinear("rms_norm_linear rank-3 [2,5,256]x[256,300]", DataType.FLOAT,
                new long[]{2, 5, 256}, 300, F32_ABS, 1.0e-3f);
        runRmsNormLinear("rms_norm_linear rank-4 [2,3,5,256]x[256,300]", DataType.FLOAT,
                new long[]{2, 3, 5, 256}, 300, F32_ABS, 1.0e-3f);
    }

    @Test
    @DisplayName("fused_gemm_swiglu: gate and up share one pass; decode, prefill, rank 3, f16")
    void fusedGemmSwiglu() {
        runFusedSwiglu("fused_gemm_swiglu decode [1,896]x[896,4864]", DataType.FLOAT,
                false, new long[]{1, 896}, 4864, F32_ABS, 1.0e-3f);
        runFusedSwiglu("fused_gemm_swiglu decode [3,896]x[896,4864]", DataType.FLOAT,
                false, new long[]{3, 896}, 4864, F32_ABS, 1.0e-3f);
        runFusedSwiglu("fused_gemm_swiglu prefill f16 [64,512]x[512,1376]", DataType.HALF,
                false, new long[]{64, 512}, 1376, 5.0e-3f, 5.0e-3f);
        runFusedSwiglu("fused_gemm_swiglu rank-3 [2,7,896]x[896,1000]", DataType.FLOAT,
                false, new long[]{2, 7, 896}, 1000, F32_ABS, 1.0e-3f);
    }

    @Test
    @DisplayName("fused_rms_norm_swiglu: RMS norm folded into the shared gate/up block GEMM")
    void fusedRmsNormSwiglu() {
        runFusedSwiglu("fused_rms_norm_swiglu decode [1,1,1024]x[1024,2816]", DataType.FLOAT,
                true, new long[]{1, 1, 1024}, 2816, F32_ABS, 1.0e-3f);
        runFusedSwiglu("fused_rms_norm_swiglu prefill [2,40,512]x[512,1376]", DataType.FLOAT,
                true, new long[]{2, 40, 512}, 1376, F32_ABS, 1.0e-3f);
        runFusedSwiglu("fused_rms_norm_swiglu bf16 [1,3,1024]x[1024,1000]", DataType.BFLOAT16,
                true, new long[]{1, 3, 1024}, 1000, BF16_ABS, 2.0e-2f);
    }

    // ── decode throughput ───────────────────────────────────────────────────

    @Test
    @DisplayName("perf: decode GEMV 1x2048 @ 2048x8192 replay throughput (prints GB/s, no floor)")
    void decodeGemvThroughput() {
        for (DataType dataType : new DataType[]{DataType.FLOAT, DataType.BFLOAT16}) {
            final long[] aShape = {1, 2048};
            final long[] bShape = {2048, 8192};
            nativeOps.setDevice(selectedDeviceId);
            SameDiff sd = SameDiff.create();
            try {
                SDVariable a = sd.placeHolder("a", dataType, aShape);
                SDVariable b = sd.placeHolder("b", dataType, bShape);
                SDVariable out = sd.mmul(a, b);
                sd.updateVariableNameAndReference(out, OUTPUT);
                sd.getSessions().clear();
                sd.setDspAutoCompileEnabled(true);
                sd.setDspNativeAutoCompileEnabled(true);
                sd.setDspFallbackToAutoIfTritonUnavailable(false);
                sd.compileDynamicShapePlan(OUTPUT).assignDevices(Collections.singletonMap(
                        Nd4j.getAffinityManager().getDeviceForCurrentThread(), 1L));

                float[] aValues = values(0, 1, aShape);
                float[] bValues = values(0, 2, bShape);
                Map<String, INDArray> inputs = new LinkedHashMap<>();
                inputs.put("a", Nd4j.create(aValues, aShape, dataType));
                inputs.put("b", Nd4j.create(bValues, bShape, dataType));

                INDArray first = null;
                for (int warm = 0; warm < 10; warm++) {
                    first = sd.output(inputs, OUTPUT).get(OUTPUT);
                }
                assertNotNull(first, "perf: no output");
                float[] expected = matmulOracle(aValues, aShape, bValues, bShape,
                        false, false, false, 1.0);
                boolean bf16 = dataType == DataType.BFLOAT16;
                assertClose(expected, first.dup('c').toFloatVector(),
                        bf16 ? BF16_ABS : F32_ABS, bf16 ? BF16_REL : F32_REL,
                        "perf GEMV " + dataType + " numerical result");
                DspPlanAssertions.assertFullyReplaying(sd, "perf GEMV " + dataType);
                DspPlanAssertions.assertNoSlotBySlotFallback(sd, "perf GEMV " + dataType);

                final int iterations = 200;
                long start = System.nanoTime();
                for (int iteration = 0; iteration < iterations; iteration++) {
                    sd.output(inputs, OUTPUT);
                }
                long elapsed = System.nanoTime() - start;
                double secondsPerCall = elapsed / 1.0e9 / iterations;
                long bytes = (aShape[1] + aShape[1] * bShape[1] + bShape[1])
                        * (long) dataType.width();
                double gbPerSecond = bytes / secondsPerCall / 1.0e9;
                String line = String.format(Locale.ROOT,
                        "VulkanMatmulShapesTest perf: %s 1x2048 @ 2048x8192 on '%s': "
                                + "%.1f us/call, %.2f GB/s (bytes moved %d; includes "
                                + "SameDiff output() host overhead)",
                        dataType, selectedDeviceName, secondsPerCall * 1.0e6,
                        gbPerSecond, bytes);
                log.info(line);
                System.out.println(line);
            } finally {
                sd.close();
            }
        }
    }

    // ── case builders ───────────────────────────────────────────────────────

    private enum Layout { DENSE_C, FORTRAN, STRIDED, OFFSET }

    private void runMatmul(String label, DataType dataType, long[] aShape, long[] bShape,
                           boolean tA, boolean tB, boolean tC, double alpha,
                           float abs, float rel) {
        final List<InputSpec> inputs = List.of(
                new InputSpec("a", dataType, aShape, step -> values(step, 1, aShape)),
                new InputSpec("b", dataType, bShape, step -> values(step, 2, bShape)));
        final long[] outShape = matmulOutputShape(aShape, bShape, tA, tB, tC);
        runCase(label, "matmul", inputs,
                (sd, v) -> {
                    assertTrue(alpha == 1.0 || !tC,
                            label + ": the alpha constructor carries no transZ");
                    return new SDVariable[]{alpha == 1.0
                            ? sd.mmul(v.get("a"), v.get("b"), tA, tB, tC)
                            : new Mmul(sd, v.get("a"), v.get("b"), alpha, 0.0, tA, tB)
                                    .outputVariable()};
                },
                List.of(new OutputSpec(dataType, outShape, step -> matmulOracle(
                        values(step, 1, aShape), aShape, values(step, 2, bShape), bShape,
                        tA, tB, tC, alpha), abs, rel)),
                STEPS);
    }

    private void runMatmulLayouts(String label, DataType dataType, long[] aShape, long[] bShape,
                                  Layout aLayout, Layout bLayout, float abs, float rel) {
        final List<InputSpec> inputs = List.of(
                new InputSpec("a", dataType, aShape,
                        step -> laidOut(values(step, 1, aShape), aShape, dataType, aLayout)),
                new InputSpec("b", dataType, bShape,
                        step -> laidOut(values(step, 2, bShape), bShape, dataType, bLayout)));
        runCase(label, "matmul", inputs,
                (sd, v) -> new SDVariable[]{sd.mmul(v.get("a"), v.get("b"))},
                List.of(new OutputSpec(dataType,
                        matmulOutputShape(aShape, bShape, false, false, false),
                        step -> matmulOracle(values(step, 1, aShape), aShape,
                                values(step, 2, bShape), bShape, false, false, false, 1.0),
                        abs, rel)),
                STEPS);
    }

    private void runRmsNormLinear(String label, DataType dataType, long[] xShape, int projected,
                                  float abs, float rel) {
        final int hidden = (int) xShape[xShape.length - 1];
        final long[] gShape = {hidden};
        final long[] wShape = {hidden, projected};
        final long[] outShape = xShape.clone();
        outShape[outShape.length - 1] = projected;
        final double eps = 1.0e-6;
        final List<InputSpec> inputs = List.of(
                new InputSpec("x", dataType, xShape, step -> values(step, 1, xShape)),
                new InputSpec("g", dataType, gShape, step -> values(step, 4, gShape)),
                new InputSpec("w", dataType, wShape, step -> values(step, 2, wShape)));
        runCase(label, "rms_norm_linear", inputs,
                (sd, v) -> new SDVariable[]{new RmsNormLinear(
                        sd, v.get("x"), v.get("g"), v.get("w"), eps).outputVariable()},
                List.of(new OutputSpec(dataType, outShape, step -> fusedOracle(
                        values(step, 1, xShape), hidden, values(step, 4, gShape),
                        new float[][]{values(step, 2, wShape)}, projected, eps),
                        abs, rel)),
                STEPS);
    }

    private void runFusedSwiglu(String label, DataType dataType, boolean normed, long[] xShape,
                                int projected, float abs, float rel) {
        final int hidden = (int) xShape[xShape.length - 1];
        final long[] gShape = {hidden};
        final long[] wShape = {hidden, projected};
        final long[] outShape = xShape.clone();
        outShape[outShape.length - 1] = projected;
        final double eps = 1.0e-5;
        final List<InputSpec> inputs = new ArrayList<>();
        inputs.add(new InputSpec("x", dataType, xShape, step -> values(step, 1, xShape)));
        if (normed) {
            inputs.add(new InputSpec("g", dataType, gShape, step -> values(step, 4, gShape)));
        }
        inputs.add(new InputSpec("wg", dataType, wShape, step -> values(step, 2, wShape)));
        inputs.add(new InputSpec("wu", dataType, wShape, step -> values(step, 3, wShape)));
        runCase(label, normed ? "fused_rms_norm_swiglu" : "fused_gemm_swiglu", inputs,
                (sd, v) -> new SDVariable[]{normed
                        ? new FusedRmsNormSwiGLU(sd, v.get("x"), v.get("g"), v.get("wg"),
                                v.get("wu"), eps).outputVariable()
                        : new FusedGemmSwiglu(sd, v.get("x"), v.get("wg"), v.get("wu"))
                                .outputVariable()},
                List.of(new OutputSpec(dataType, outShape, step -> fusedOracle(
                        values(step, 1, xShape), hidden,
                        normed ? values(step, 4, gShape) : null,
                        new float[][]{values(step, 2, wShape), values(step, 3, wShape)},
                        projected, eps), abs, rel)),
                STEPS);
    }

    // ── strict one-dispatch runner ──────────────────────────────────────────

    private void runCase(String label, String canonicalOpName, List<InputSpec> inputSpecs,
                         GraphBuilder graphBuilder, List<OutputSpec> outputSpecs, int steps) {
        assertEquals(1, nativeOps.setDevice(selectedDeviceId),
                label + ": setDevice must succeed");
        nativeOps.dspDiagClear();
        // Every category, so assertNoFallbacks observes rather than hides fallbacks.
        nativeOps.dspDiagSetCategories(-1);
        nativeOps.dspDiagSetLevel(2);

        SameDiff sameDiff = SameDiff.create();
        String diagnosticJson;
        try {
            Map<String, SDVariable> variables = new LinkedHashMap<>();
            Map<String, INDArray> inputs = new LinkedHashMap<>();
            for (InputSpec spec : inputSpecs) {
                variables.put(spec.name, sameDiff.placeHolder(spec.name, spec.dataType, spec.shape));
                inputs.put(spec.name, spec.arrayAt(0));
            }
            SDVariable[] outputs = graphBuilder.build(sameDiff, variables);
            assertEquals(outputSpecs.size(), outputs.length, label + ": graph output count");
            String[] outputNames = new String[outputs.length];
            for (int o = 0; o < outputs.length; o++) {
                outputNames[o] = OUTPUT + o;
                sameDiff.updateVariableNameAndReference(outputs[o], outputNames[o]);
            }
            sameDiff.getSessions().clear();
            sameDiff.setDspAutoCompileEnabled(true);
            sameDiff.setDspNativeAutoCompileEnabled(true);
            sameDiff.setDspFallbackToAutoIfTritonUnavailable(false);
            sameDiff.compileDynamicShapePlan(outputNames).assignDevices(Collections.singletonMap(
                    Nd4j.getAffinityManager().getDeviceForCurrentThread(), 1L));

            for (int step = 0; step < steps; step++) {
                if (step > 0) {
                    for (InputSpec spec : inputSpecs) {
                        // assign keeps the step-0 array (and its layout / view) bound.
                        inputs.get(spec.name).assign(spec.arrayAt(step));
                    }
                }
                Map<String, INDArray> results = sameDiff.output(inputs, outputNames);
                for (int o = 0; o < outputNames.length; o++) {
                    OutputSpec expected = outputSpecs.get(o);
                    INDArray result = results.get(outputNames[o]);
                    assertNotNull(result, label + ": no output[" + o + "] at step " + step);
                    assertEquals(expected.dataType, result.dataType(),
                            label + ": output[" + o + "] dtype at step " + step);
                    if (expected.shape != null) {
                        assertArrayEquals(expected.shape, result.shape(),
                                label + ": output[" + o + "] shape at step " + step);
                    }
                    assertClose(expected.oracle.apply(step), result.dup('c').toFloatVector(),
                            expected.absoluteTolerance, expected.relativeTolerance,
                            label + " output[" + o + "] at step " + step);
                }
            }

            assertEquals(1, sameDiff.dsp().numSegments(),
                    label + ": a one-op graph must compile as exactly one segment");
            DspPlanAssertions.assertOpCompiled(sameDiff, canonicalOpName, label);
            DspPlanAssertions.assertFullyReplaying(sameDiff, label);
            assertTrue(DspPlanAssertions.getTotalGraphReplays(sameDiff) > 0,
                    label + ": no graph replay was recorded");
            DspPlanAssertions.assertAllSegmentsCompiledWith(sameDiff, "vulkan-native", label);
            DspPlanAssertions.assertNoSlotBySlotFallback(sameDiff, label);
            DspPlanAssertions.assertNoFallbacks(sameDiff, label);
            diagnosticJson = nativeOps.dspDiagGetJsonReport();
        } finally {
            sameDiff.close();
        }

        assertNotNull(diagnosticJson, label + ": Vulkan diagnostic report is null");
        assertTrue(diagnosticJson.contains("vulkan_backend CAPTURE_DONE"),
                () -> label + ": no real Vulkan capture event:\n" + diagnosticJson);
        assertTrue(diagnosticJson.contains("vulkan_backend REPLAY_DONE"),
                () -> label + ": no real Vulkan replay event:\n" + diagnosticJson);
        assertEquals(1L, jsonLongMetric(diagnosticJson, "num_dispatches"),
                () -> label + ": the matmul must be exactly one compute dispatch:\n"
                        + diagnosticJson);
        assertTrue(jsonLongMetric(diagnosticJson, "replay_count") > 0,
                () -> label + ": replay_count must be positive:\n" + diagnosticJson);
        assertEquals(selectedDeviceName, jsonStringMetric(diagnosticJson, "device_name"),
                label + ": replay ran on a different Vulkan device");
        if (Boolean.getBoolean("nd4j.vulkan.test.requireHardware")) {
            String lower = selectedDeviceName.toLowerCase(Locale.ROOT);
            assertFalse(lower.contains("lavapipe") || lower.contains("llvmpipe"),
                    label + ": strict hardware mode selected a software device");
        }
        log.info("{}: PASS ({} steps, one dispatch)", label, steps);
    }

    // ── inputs ──────────────────────────────────────────────────────────────

    /**
     * Logical (C-order) operand values k/64, |k| <= 32: exact in f32, f16 and
     * bf16. {@code operand} decorrelates the operands of one case.
     */
    private static float[] values(int step, int operand, long[] shape) {
        long length = 1;
        for (long d : shape) length *= d;
        float[] out = new float[(int) length];
        long seed = step * 7919L + operand * 104729L;
        for (int i = 0; i < out.length; i++) {
            long mix = i * 1103L + seed + (i >>> 5) * 13L + (i % 7) * 389L;
            out[i] = (int) (Math.floorMod(mix, 65L) - 32L) / 64.0f;
        }
        return out;
    }

    private static INDArray laidOut(float[] logical, long[] shape, DataType dataType,
                                    Layout layout) {
        INDArray dense = Nd4j.create(logical, shape, dataType);
        switch (layout) {
            case DENSE_C:
                return dense;
            case FORTRAN: {
                INDArray f = Nd4j.createUninitialized(dataType, shape, 'f');
                f.assign(dense);
                assertEquals('f', f.ordering(), "F-order operand ordering");
                return f;
            }
            case STRIDED: {
                long[] storageShape = shape.clone();
                storageShape[shape.length - 1] *= 2;
                INDArray storage = Nd4j.zeros(dataType, storageShape);
                INDArray view = storage.get(NDArrayIndex.all(),
                        NDArrayIndex.interval(0, 2, storageShape[shape.length - 1]));
                view.assign(dense);
                assertTrue(view.isView(), "strided operand must stay a view");
                assertEquals(2L, view.stride(shape.length - 1), "strided operand inner stride");
                return view;
            }
            case OFFSET: {
                long[] storageShape = shape.clone();
                storageShape[0] += 5;
                INDArray storage = Nd4j.zeros(dataType, storageShape);
                INDArray view = storage.get(
                        NDArrayIndex.interval(5, storageShape[0]), NDArrayIndex.all());
                view.assign(dense);
                assertTrue(view.isView(), "offset operand must stay a view");
                assertTrue(view.offset() > 0, "offset operand must have a non-zero offset");
                return view;
            }
            default:
                throw new IllegalArgumentException("layout " + layout);
        }
    }

    // ── pure-Java references (double accumulation) ──────────────────────────

    private static long[] matmulOutputShape(long[] aShape, long[] bShape,
                                            boolean tA, boolean tB, boolean tC) {
        if (aShape.length == 1 && bShape.length == 1) return null;
        if (aShape.length == 1) return new long[]{tB ? bShape[0] : bShape[1]};
        if (bShape.length == 1) return new long[]{tA ? aShape[1] : aShape[0]};
        long m = tA ? aShape[aShape.length - 1] : aShape[aShape.length - 2];
        long n = tB ? bShape[bShape.length - 2] : bShape[bShape.length - 1];
        long[] batch = broadcastBatch(aShape, bShape);
        long[] out = new long[batch.length + 2];
        System.arraycopy(batch, 0, out, 0, batch.length);
        out[batch.length] = tC ? n : m;
        out[batch.length + 1] = tC ? m : n;
        return out;
    }

    private static long[] broadcastBatch(long[] aShape, long[] bShape) {
        int aBatch = aShape.length - 2;
        int bBatch = bShape.length - 2;
        int rank = Math.max(aBatch, bBatch);
        long[] out = new long[rank];
        for (int d = 0; d < rank; d++) {
            int ad = d - (rank - aBatch);
            int bd = d - (rank - bBatch);
            long as = ad >= 0 ? aShape[ad] : 1;
            long bs = bd >= 0 ? bShape[bd] : 1;
            assertTrue(as == bs || as == 1 || bs == 1, "batch dims must broadcast");
            out[d] = Math.max(as, bs);
        }
        return out;
    }

    /** C = alpha * op(A) op(B) (stored transposed when tC), ONNX batch broadcast. */
    private static float[] matmulOracle(float[] a, long[] aShape, float[] b, long[] bShape,
                                        boolean tA, boolean tB, boolean tC, double alpha) {
        if (aShape.length == 1 && bShape.length == 1) {
            double sum = 0;
            for (int i = 0; i < a.length; i++) sum += (double) a[i] * b[i];
            return new float[]{(float) (alpha * sum)};
        }
        if (aShape.length == 1) {
            int k = (int) aShape[0];
            int n = (int) (tB ? bShape[0] : bShape[1]);
            float[] out = new float[n];
            for (int j = 0; j < n; j++) {
                double sum = 0;
                for (int p = 0; p < k; p++) {
                    sum += (double) a[p] * (tB ? b[j * k + p] : b[p * n + j]);
                }
                out[j] = (float) (alpha * sum);
            }
            return out;
        }
        if (bShape.length == 1) {
            int m = (int) (tA ? aShape[1] : aShape[0]);
            int k = (int) bShape[0];
            float[] out = new float[m];
            for (int i = 0; i < m; i++) {
                double sum = 0;
                for (int p = 0; p < k; p++) {
                    sum += (tA ? a[p * m + i] : a[i * k + p]) * (double) b[p];
                }
                out[i] = (float) (alpha * sum);
            }
            return out;
        }
        int aRows = (int) aShape[aShape.length - 2];
        int aCols = (int) aShape[aShape.length - 1];
        int bRows = (int) bShape[bShape.length - 2];
        int bCols = (int) bShape[bShape.length - 1];
        int m = tA ? aCols : aRows;
        int k = tA ? aRows : aCols;
        int n = tB ? bRows : bCols;
        assertEquals(k, tB ? bCols : bRows, "inner dimensions must agree");
        long[] batch = broadcastBatch(aShape, bShape);
        long batchCount = 1;
        for (long d : batch) batchCount *= d;
        float[] out = new float[(int) (batchCount * m * n)];
        int[] index = new int[batch.length];
        for (long flat = 0; flat < batchCount; flat++) {
            long rem = flat;
            for (int d = batch.length - 1; d >= 0; d--) {
                index[d] = (int) (rem % batch[d]);
                rem /= batch[d];
            }
            long aBase = matrixBase(index, aShape) * aRows * aCols;
            long bBase = matrixBase(index, bShape) * bRows * bCols;
            long cBase = flat * m * n;
            for (int i = 0; i < m; i++) {
                for (int j = 0; j < n; j++) {
                    double sum = 0;
                    for (int p = 0; p < k; p++) {
                        float av = tA ? a[(int) (aBase + (long) p * aCols + i)]
                                : a[(int) (aBase + (long) i * aCols + p)];
                        float bv = tB ? b[(int) (bBase + (long) j * bCols + p)]
                                : b[(int) (bBase + (long) p * bCols + j)];
                        sum += (double) av * bv;
                    }
                    long at = tC ? (long) j * m + i : (long) i * n + j;
                    out[(int) (cBase + at)] = (float) (alpha * sum);
                }
            }
        }
        return out;
    }

    /** Flat matrix index of an operand for a broadcast output batch index. */
    private static long matrixBase(int[] outBatchIndex, long[] shape) {
        int operandBatch = shape.length - 2;
        int shift = outBatchIndex.length - operandBatch;
        long flat = 0;
        for (int d = 0; d < operandBatch; d++) {
            long size = shape[d];
            long idx = size == 1 ? 0 : outBatchIndex[d + shift];
            flat = flat * size + idx;
        }
        return flat;
    }

    /**
     * matmul_bp: G = tZ ? eps^T : eps ([I, J]); dL/d op(x) = alpha * G op(y)^T,
     * dL/d op(y) = alpha * op(x)^T G, each stored through its own transpose.
     */
    private static float[][] matmulBpOracle(float[] x, float[] y, float[] e, int iDim, int kDim,
                                            int jDim, boolean tX, boolean tY, boolean tZ,
                                            double alpha) {
        float[] dx = new float[iDim * kDim];
        float[] dy = new float[kDim * jDim];
        for (int i = 0; i < iDim; i++) {
            for (int k = 0; k < kDim; k++) {
                double sum = 0;
                for (int j = 0; j < jDim; j++) {
                    double g = tZ ? e[j * iDim + i] : e[i * jDim + j];
                    double opY = tY ? y[j * kDim + k] : y[k * jDim + j];
                    sum += g * opY;
                }
                int at = tX ? k * iDim + i : i * kDim + k;
                dx[at] = (float) (alpha * sum);
            }
        }
        for (int k = 0; k < kDim; k++) {
            for (int j = 0; j < jDim; j++) {
                double sum = 0;
                for (int i = 0; i < iDim; i++) {
                    double opX = tX ? x[k * iDim + i] : x[i * kDim + k];
                    double g = tZ ? e[j * iDim + i] : e[i * jDim + j];
                    sum += opX * g;
                }
                int at = tY ? j * kDim + k : k * jDim + j;
                dy[at] = (float) (alpha * sum);
            }
        }
        return new float[][]{dx, dy};
    }

    /**
     * rms_norm_linear (one weight, gamma), fused_gemm_swiglu (two weights, no
     * gamma) and fused_rms_norm_swiglu (two weights, gamma) over x[rows.., H]:
     * n = gamma ? x * gamma / sqrt(mean(x^2) + eps) : x, then n W or
     * silu(n Wg) * (n Wu).
     */
    private static float[] fusedOracle(float[] x, int hidden, float[] gamma, float[][] weights,
                                       int projected, double eps) {
        int rows = x.length / hidden;
        float[] out = new float[rows * projected];
        double[] n = new double[hidden];
        for (int r = 0; r < rows; r++) {
            double scale = 1.0;
            if (gamma != null) {
                double sumSquares = 0;
                for (int h = 0; h < hidden; h++) {
                    double v = x[r * hidden + h];
                    sumSquares += v * v;
                }
                scale = 1.0 / Math.sqrt(sumSquares / hidden + eps);
            }
            for (int h = 0; h < hidden; h++) {
                n[h] = x[r * hidden + h] * scale * (gamma != null ? gamma[h] : 1.0);
            }
            for (int c = 0; c < projected; c++) {
                double first = 0;
                double second = 0;
                for (int h = 0; h < hidden; h++) {
                    first += n[h] * weights[0][h * projected + c];
                    if (weights.length == 2) second += n[h] * weights[1][h * projected + c];
                }
                double value = weights.length == 2
                        ? first / (1.0 + Math.exp(-first)) * second
                        : first;
                out[r * projected + c] = (float) value;
            }
        }
        return out;
    }

    // ── assertions / diagnostics ────────────────────────────────────────────

    private static void assertClose(float[] expected, float[] actual, float abs, float rel,
                                    String context) {
        assertNotNull(actual, context + ": actual output is null");
        assertEquals(expected.length, actual.length, context + ": output length");
        for (int i = 0; i < expected.length; i++) {
            float difference = Math.abs(expected[i] - actual[i]);
            float allowed = abs + rel * Math.abs(expected[i]);
            if (!(difference <= allowed)) {
                fail(context + ": element[" + i + "] expected=" + expected[i]
                        + " actual=" + actual[i] + " difference=" + difference
                        + " allowed=" + allowed);
            }
        }
    }

    private static long jsonLongMetric(String json, String key) {
        Matcher matcher = Pattern.compile(
                "\"" + Pattern.quote(key) + "\"\\s*:\\s*([0-9]+)").matcher(json);
        assertTrue(matcher.find(), () -> "Missing Vulkan diagnostic metric '" + key + "':\n" + json);
        return Long.parseLong(matcher.group(1));
    }

    private static String jsonStringMetric(String json, String key) {
        Matcher matcher = Pattern.compile(
                "\"" + Pattern.quote(key) + "\"\\s*:\\s*\"([^\"]+)\"").matcher(json);
        assertTrue(matcher.find(), () -> "Missing Vulkan diagnostic metric '" + key + "':\n" + json);
        return matcher.group(1);
    }

    @FunctionalInterface
    private interface GraphBuilder {
        SDVariable[] build(SameDiff sameDiff, Map<String, SDVariable> variables);
    }

    private static final class InputSpec {
        private final String name;
        private final DataType dataType;
        private final long[] shape;
        private final IntFunction<INDArray> arrays;

        private InputSpec(String name, DataType dataType, long[] shape,
                          IntFunction<Object> source) {
            this.name = name;
            this.dataType = dataType;
            this.shape = shape;
            this.arrays = step -> {
                Object produced = source.apply(step);
                return produced instanceof INDArray
                        ? (INDArray) produced
                        : Nd4j.create((float[]) produced, shape, dataType);
            };
        }

        private INDArray arrayAt(int step) {
            INDArray result = arrays.apply(step);
            assertEquals(dataType, result.dataType(), name + ": generated input dtype");
            assertArrayEquals(shape, result.shape(), name + ": generated input shape");
            return result;
        }
    }

    private static final class OutputSpec {
        private final DataType dataType;
        private final long[] shape;
        private final IntFunction<float[]> oracle;
        private final float absoluteTolerance;
        private final float relativeTolerance;

        private OutputSpec(DataType dataType, long[] shape, IntFunction<float[]> oracle,
                           float absoluteTolerance, float relativeTolerance) {
            this.dataType = dataType;
            this.shape = shape;
            this.oracle = oracle;
            this.absoluteTolerance = absoluteTolerance;
            this.relativeTolerance = relativeTolerance;
        }
    }
}
