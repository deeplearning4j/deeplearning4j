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

package org.eclipse.deeplearning4j.ggml.architecture;

import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.EnumSource;
import org.nd4j.autodiff.functions.DifferentialFunction;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.execution.GraphExecutionMode;
import org.nd4j.autodiff.samediff.optimize.GraphOptimizer;
import org.nd4j.ggml.architecture.Gemma4Architecture;
import org.nd4j.ggml.architecture.MuseGlimmerArchitecture;
import org.nd4j.ggml.architecture.QuantizedLinear;
import org.nd4j.ggml.convert.ConversionOptions;
import org.nd4j.ggml.format.GGMLMetadata;
import org.nd4j.linalg.api.blas.params.MMulTranspose;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.impl.reduce.Mmul;
import org.nd4j.linalg.api.ops.impl.transforms.custom.GeluAndMul;
import org.nd4j.linalg.api.ops.impl.transforms.custom.SkipRmsNorm;
import org.nd4j.linalg.api.ops.impl.transforms.custom.SwishMul;
import org.nd4j.linalg.api.ops.impl.transforms.dtype.Cast;
import org.nd4j.linalg.api.ops.impl.transforms.strict.PreciseGELU;
import org.nd4j.linalg.factory.Nd4j;

import java.util.LinkedHashMap;
import java.util.Map;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Systemic regression gate preventing dense HALF/BFLOAT16 models from falling off Tensor Cores
 * onto scalar {@link Mmul.Arithmetic#SERIAL_FMA} unless MTP speculative decoding or explicit
 * strict-reproducibility mode is requested.
 */
class DenseLinearTensorCoreContractTest {

    @ParameterizedTest
    @EnumSource(value = DataType.class, names = {"HALF", "BFLOAT16"})
    @DisplayName("QuantizedLinear defaults to LEGACY Tensor-Core matmul for non-MTP dense models and enables SERIAL_FMA for MTP")
    void quantizedLinearGatesSerialFmaToMtpAndExplicitOptIn(DataType dtype) {
        String prev = System.getProperty(QuantizedLinear.SERIAL_FMA_PROPERTY);
        try {
            System.clearProperty(QuantizedLinear.SERIAL_FMA_PROPERTY);

            // 1. Standard non-MTP dense model -> MUST emit LEGACY (Tensor Cores), never SERIAL_FMA.
            SameDiff nonMtp = SameDiff.create();
            SDVariable x1 = nonMtp.placeHolder("x", dtype, 1, 8, 64);
            Map<String, INDArray> denseWeights = new LinkedHashMap<>();
            INDArray wArr = Nd4j.randn(dtype, 128, 64).muli(0.05f);
            denseWeights.put("blk.0.attn_q.weight", wArr);
            SDVariable w1 = nonMtp.var("blk.0.attn_q.weight", wArr);
            SDVariable outSame = QuantizedLinear.matMul(nonMtp, "q_same", x1, w1, denseWeights, "blk.0.attn_q.weight", dtype);
            SDVariable outFloat = QuantizedLinear.matMulFloatOutput(nonMtp, "q_float", x1, w1, denseWeights, "blk.0.attn_q.weight", dtype);
            assertEquals(dtype, outSame.dataType());
            assertEquals(DataType.FLOAT, outFloat.dataType());
            assertNoSerialFmaOps(nonMtp, "non-MTP dense " + dtype);

            // 2. Model carrying bundled MTP weights -> enables SERIAL_FMA for bit-exact W=1 == W>1 verify.
            SameDiff withMtp = SameDiff.create();
            SDVariable x2 = withMtp.placeHolder("x", dtype, 1, 8, 64);
            Map<String, INDArray> mtpWeights = new LinkedHashMap<>(denseWeights);
            mtpWeights.put("mtp.0.norm.weight", Nd4j.ones(dtype, 64));
            SDVariable w2 = withMtp.var("blk.0.attn_q.weight", wArr);
            QuantizedLinear.matMul(withMtp, "q_mtp", x2, w2, mtpWeights, "blk.0.attn_q.weight", dtype);
            assertTrue(countSerialFmaOps(withMtp) > 0, "MTP-bearing model must retain SERIAL_FMA contract");

            // 3. Explicit opt-in via system property enables SERIAL_FMA even without MTP weights.
            System.setProperty(QuantizedLinear.SERIAL_FMA_PROPERTY, "true");
            SameDiff optedIn = SameDiff.create();
            SDVariable x3 = optedIn.placeHolder("x", dtype, 1, 8, 64);
            SDVariable w3 = optedIn.var("blk.0.attn_q.weight", wArr);
            QuantizedLinear.matMul(optedIn, "q_opt", x3, w3, denseWeights, "blk.0.attn_q.weight", dtype);
            assertTrue(countSerialFmaOps(optedIn) > 0, "nd4j.matmul.serialFma=true must enable SERIAL_FMA");
        } finally {
            if (prev == null) {
                System.clearProperty(QuantizedLinear.SERIAL_FMA_PROPERTY);
            } else {
                System.setProperty(QuantizedLinear.SERIAL_FMA_PROPERTY, prev);
            }
        }
    }

    @Test
    @DisplayName("MuseGlimmerArchitecture and Gemma4Architecture dense BF16 graphs emit zero SERIAL_FMA ops")
    void denseArchitecturesEmitZeroSerialFmaOps() {
        String prev = System.getProperty(QuantizedLinear.SERIAL_FMA_PROPERTY);
        try {
            System.clearProperty(QuantizedLinear.SERIAL_FMA_PROPERTY);
            SameDiff muse = buildTinyMuseGlimmer(DataType.BFLOAT16);
            assertNoSerialFmaOps(muse, "MuseGlimmerArchitecture BF16");
            assertTrue(countLegacyMatmulOps(muse) > 0, "MuseGlimmerArchitecture must emit LEGACY matmuls");

            SameDiff gemma4 = buildTinyGemma4(DataType.BFLOAT16);
            assertNoSerialFmaOps(gemma4, "Gemma4Architecture BF16");
            assertTrue(countLegacyMatmulOps(gemma4) > 0, "Gemma4Architecture must emit LEGACY matmuls");
        } finally {
            if (prev == null) {
                System.clearProperty(QuantizedLinear.SERIAL_FMA_PROPERTY);
            } else {
                System.setProperty(QuantizedLinear.SERIAL_FMA_PROPERTY, prev);
            }
        }
    }

    @ParameterizedTest
    @EnumSource(value = DataType.class, names = {"HALF", "BFLOAT16"})
    @DisplayName("LEGACY low-precision matmul (same-dtype and explicit FLOAT output) matches FP32 reference for M=1 and M=64")
    void legacyLowPrecisionMatmulMatchesReference(DataType dtype) {
        int[] mSizes = {1, 64};
        int k = 128;
        int n = 256;
        for (int m : mSizes) {
            try (INDArray x = Nd4j.randn(dtype, m, k).muli(0.2f);
                 INDArray w = Nd4j.randn(dtype, n, k).muli(0.2f);
                 INDArray xF32 = x.castTo(DataType.FLOAT);
                 INDArray wF32 = w.castTo(DataType.FLOAT);
                 INDArray expected = xF32.mmul(wF32.transpose())) {

                MMulTranspose transB = MMulTranspose.builder().transposeB(true).build();

                // Same-dtype output (BF16/HALF -> BF16/HALF, FP32-accumulated)
                SameDiff sdSame = SameDiff.create();
                SDVariable vx1 = sdSame.placeHolder("x", dtype, m, k);
                SDVariable vw1 = sdSame.var("w", w);
                new Mmul(sdSame, vx1, vw1, transB, Mmul.Arithmetic.LEGACY).outputVariable().rename("out");
                try (INDArray outSame = sdSame.outputSingle(Map.of("x", x), "out");
                     INDArray outSameF32 = outSame.castTo(DataType.FLOAT)) {
                    assertEquals(dtype, outSame.dataType());
                    double maxErr = maxAbsDiff(expected, outSameF32);
                    double tol = dtype == DataType.BFLOAT16 ? 0.05 : 0.02;
                    assertTrue(maxErr < tol, dtype + " M=" + m + " same-dtype maxErr=" + maxErr);
                }

                // Explicit FLOAT output (BF16/HALF -> FLOAT via typeBfloatFloat / typeHalfFloat)
                SameDiff sdFloat = SameDiff.create();
                SDVariable vx2 = sdFloat.placeHolder("x", dtype, m, k);
                SDVariable vw2 = sdFloat.var("w", w);
                new Mmul(sdFloat, vx2, vw2, transB, Mmul.Arithmetic.LEGACY, DataType.FLOAT)
                        .outputVariable().rename("out");
                try (INDArray outFloat = sdFloat.outputSingle(Map.of("x", x), "out")) {
                    assertEquals(DataType.FLOAT, outFloat.dataType());
                    double maxErr = maxAbsDiff(expected, outFloat);
                    double tol = dtype == DataType.BFLOAT16 ? 0.03 : 0.01;
                    assertTrue(maxErr < tol, dtype + " M=" + m + " float-out maxErr=" + maxErr);
                }
            }
        }
    }

    @Test
    @DisplayName("M=1 row-vector dense GEMV fast path (N>=2048, K=5376/6656) matches FP32 reference across HALF & BFLOAT16")
    void denseRowVecGemv128Parity() {
        MMulTranspose transB = MMulTranspose.builder().transposeB(true).build();
        int[][] shapes = {{4096, 5376}, {4096, 6656}, {32768, 512}};
        for (int[] nk : shapes) {
            int n = nk[0];
            int k = nk[1];
            for (DataType dtype : new DataType[]{DataType.HALF, DataType.BFLOAT16}) {
                try (INDArray x = Nd4j.randn(dtype, 1, k).muli(0.05f);
                     INDArray w = Nd4j.randn(dtype, n, k).muli(0.05f);
                     INDArray expected = x.castTo(DataType.FLOAT).mmul(w.castTo(DataType.FLOAT).transpose())) {
                    // Same-dtype output (HALF->HALF / BFLOAT16->BFLOAT16)
                    try (SameDiff sdSame = SameDiff.create()) {
                        SDVariable vx = sdSame.placeHolder("x", dtype, 1, k);
                        SDVariable vw = sdSame.var("w", w.dup());
                        new Mmul(sdSame, vx, vw, transB, Mmul.Arithmetic.LEGACY)
                                .outputVariable().rename("out");
                        try (INDArray out = sdSame.outputSingle(Map.of("x", x), "out");
                             INDArray outF32 = out.castTo(DataType.FLOAT)) {
                            assertEquals(dtype, out.dataType());
                            double maxErr = maxAbsDiff(expected, outF32);
                            double tol = dtype == DataType.BFLOAT16 ? 0.05 : 0.015;
                            assertTrue(maxErr < tol, dtype + " N=" + n + " K=" + k + " same-out maxErr=" + maxErr);
                        }
                    }
                    // FLOAT output (lm_head: HALF->FLOAT / BFLOAT16->FLOAT)
                    try (SameDiff sdFloat = SameDiff.create()) {
                        SDVariable vx = sdFloat.placeHolder("x", dtype, 1, k);
                        SDVariable vw = sdFloat.var("w", w.dup());
                        new Mmul(sdFloat, vx, vw, transB, Mmul.Arithmetic.LEGACY, DataType.FLOAT)
                                .outputVariable().rename("out");
                        try (INDArray out = sdFloat.outputSingle(Map.of("x", x), "out")) {
                            assertEquals(DataType.FLOAT, out.dataType());
                            double maxErr = maxAbsDiff(expected, out);
                            double tol = dtype == DataType.BFLOAT16 ? 0.05 : 0.015;
                            assertTrue(maxErr < tol, dtype + " N=" + n + " K=" + k + " float-out maxErr=" + maxErr);
                        }
                    }
                }
            }
        }
    }

    @Test
    @DisplayName("CUDA SM80+ BF16 prefill [2048, 6656] x [19968, 6656]^T runs on Tensor Cores (>=3x faster than SERIAL_FMA)")
    void cudaBf16PrefillTensorCoreSpeedupGate() {
        if (!Nd4j.getBackend().getClass().getSimpleName().toLowerCase().contains("jcublas")) {
            return; // CUDA-only throughput gate
        }
        int m = 2048;
        int k = 6656;
        int n = 19968;
        boolean prevTf32 = Nd4j.getEnvironment().cublasTf32Enabled();
        Nd4j.getEnvironment().setCublasTf32Enabled(true);
        try (INDArray x = Nd4j.randn(DataType.BFLOAT16, 1, m, k).muli(0.02f);
             INDArray w = Nd4j.randn(DataType.BFLOAT16, n, k).muli(0.02f)) {
            MMulTranspose transB = MMulTranspose.builder().transposeB(true).build();

            double legacySameMs = benchDspMatmul(x, w, transB, Mmul.Arithmetic.LEGACY, null);
            double legacyFloatMs = benchDspMatmul(x, w, transB, Mmul.Arithmetic.LEGACY, DataType.FLOAT);
            double serialMs = benchDspMatmul(x, w, transB, Mmul.Arithmetic.SERIAL_FMA, DataType.FLOAT);

            double speedupSame = serialMs / Math.max(0.001, legacySameMs);
            double speedupFloat = serialMs / Math.max(0.001, legacyFloatMs);
            System.out.printf(
                    "[DenseLinearTensorCoreContractTest] BF16 [2048x6656]x[19968x6656]^T: "
                            + "LEGACY(BF16)=%.2fms (%.2fx), LEGACY(FP32)=%.2fms (%.2fx), SERIAL_FMA=%.2fms%n",
                    legacySameMs, speedupSame, legacyFloatMs, speedupFloat, serialMs);

            assertTrue(speedupSame >= 3.0,
                    String.format("Expected LEGACY BF16->BF16 Tensor Core prefill >=3x faster than SERIAL_FMA, got %.2fx (%.2fms vs %.2fms)",
                            speedupSame, legacySameMs, serialMs));
            assertTrue(speedupFloat >= 3.0,
                    String.format("Expected LEGACY BF16->FP32 Tensor Core prefill >=3x faster than SERIAL_FMA, got %.2fx (%.2fms vs %.2fms)",
                            speedupFloat, legacyFloatMs, serialMs));
        } finally {
            Nd4j.getEnvironment().setCublasTf32Enabled(prevTf32);
        }
    }

    @Test
    @DisplayName("CUDA SM80+ BF16 row-major (transB=false) prefill [2048, 6656] x [6656, 19968] bypasses slow CUTLASS SM80 tile and hits cuBLAS Tensor Cores")
    void cudaBf16RowMajorNoTransBTensorCoreSpeedupGate() {
        if (!Nd4j.getBackend().getClass().getSimpleName().toLowerCase().contains("jcublas")) {
            return; // CUDA-only throughput gate
        }
        int m = 2048;
        int k = 6656;
        int n = 19968;
        boolean prevTf32 = Nd4j.getEnvironment().cublasTf32Enabled();
        Nd4j.getEnvironment().setCublasTf32Enabled(true);
        try (INDArray x = Nd4j.randn(DataType.BFLOAT16, 1, m, k).muli(0.02f);
             INDArray wRowMajor = Nd4j.randn(DataType.BFLOAT16, k, n).muli(0.02f);
             INDArray wTrans = Nd4j.randn(DataType.BFLOAT16, n, k).muli(0.02f)) {
            MMulTranspose noTrans = MMulTranspose.builder().transposeB(false).build();
            MMulTranspose transB = MMulTranspose.builder().transposeB(true).build();

            double rowMajorMs = benchDspMatmul(x, wRowMajor, noTrans, Mmul.Arithmetic.LEGACY, null);
            double transBMs = benchDspMatmul(x, wTrans, transB, Mmul.Arithmetic.LEGACY, null);
            double serialMs = benchDspMatmul(x, wTrans, transB, Mmul.Arithmetic.SERIAL_FMA, DataType.FLOAT);

            double speedup = serialMs / Math.max(0.001, rowMajorMs);
            System.out.printf(
                    "[DenseLinearTensorCoreContractTest] BF16 row-major (transB=false) [2048x6656]x[6656x19968]: "
                            + "rowMajor=%.2fms (%.2fx vs SERIAL_FMA=%.2fms), transB=%.2fms%n",
                    rowMajorMs, speedup, serialMs, transBMs);

            assertTrue(speedup >= 3.0,
                    String.format("Expected row-major LEGACY BF16->BF16 Tensor Core prefill >=3x faster than SERIAL_FMA (must not regress into slow CUTLASS GemmBF16), got %.2fx (%.2fms vs %.2fms)",
                            speedup, rowMajorMs, serialMs));
        } finally {
            Nd4j.getEnvironment().setCublasTf32Enabled(prevTf32);
        }
    }

    @Test
    @DisplayName("GraphOptimizer horizontally fuses ALL Muse-Glimmer layers (Q+K+V+gate and ffn_gate+up) with K-contiguous transB=true, SkipRmsNorm, and SwishMul")
    void museGlimmerGraphOptimizerFusesAllLayersHorizontallyAndSkipRmsNorm() {
        SameDiff sd = buildTinyMuseGlimmer(DataType.BFLOAT16);
        int rawMatmuls = countLegacyMatmulOps(sd);
        assertEquals(18, rawMatmuls, "2-layer raw Muse-Glimmer should have 2*8 + 2 = 18 matmuls before optimization");

        SameDiff opt = GraphOptimizer.optimize(sd);
        assertNoSerialFmaOps(opt, "Optimized Muse-Glimmer BFLOAT16");

        int optMatmuls = 0;
        int transBMatmuls = 0;
        int skipRmsNorms = 0;
        int swishMuls = 0;
        int casts = 0;
        for (DifferentialFunction fn : opt.ops()) {
            if (fn instanceof Mmul) {
                Mmul m = (Mmul) fn;
                optMatmuls++;
                if (m.numIArguments() > 1 && m.getIArgument(1) > 0) {
                    transBMatmuls++;
                }
            } else if (fn instanceof SkipRmsNorm) {
                skipRmsNorms++;
            } else if (fn instanceof SwishMul) {
                swishMuls++;
            } else if (fn instanceof Cast) {
                casts++;
            }
        }
        // Per layer: 4 matmuls (fused Q+K+V+attn_gate, attn_output, fused ffn_gate+ffn_up, ffn_down) + 2 logits = 10
        assertEquals(10, optMatmuls,
                "Expected ALL 2 layers' Q+K+V+attn_gate and ffn_gate+ffn_up to horizontally fuse (18 -> 10 matmuls)");
        assertEquals(10, transBMatmuls,
                "All fused and unfused dense Muse-Glimmer matmuls must stay K-contiguous (transposeB=true)");
        assertEquals(4, skipRmsNorms,
                "Expected all 4 residual add + rms_norm pairs in 2-layer Muse-Glimmer to fuse into SkipRmsNorm");
        assertEquals(2, swishMuls,
                "Expected 2 fused SwishMul ops (1 per layer)");
        assertTrue(casts <= 4,
                "Expected minimal BF16<->FP32 Cast ops after removing outer norm/SwiGLU/gate casts, found " + casts);

        // Verify optimized fused graph executes cleanly and matches unoptimized logits
        Map<String, INDArray> feed = new LinkedHashMap<>();
        feed.put("input_ids", Nd4j.createFromArray(new long[][]{{1L, 5L, 12L, 3L}}));
        feed.put("position_offset", Nd4j.scalar(DataType.INT64, 0L));
        feed.put("cache_position", Nd4j.scalar(DataType.INT64, 0L));
        feed.put("actual_sequence_length", Nd4j.scalar(DataType.INT64, 4L));
        feed.put("_causal_mask", Nd4j.zeros(DataType.FLOAT, 1, 1, 4, 4));
        for (int l = 0; l < 2; l++) {
            feed.put("past_key_values." + l + ".key", Nd4j.zeros(DataType.BFLOAT16, 1, 0, 2, 16));
            feed.put("past_key_values." + l + ".value", Nd4j.zeros(DataType.BFLOAT16, 1, 0, 2, 16));
        }
        try (INDArray rawLogits = sd.outputSingle(feed, "lm_logits_last");
             INDArray optLogits = opt.outputSingle(feed, "lm_logits_last")) {
            double diff = maxAbsDiff(rawLogits.castTo(DataType.FLOAT), optLogits.castTo(DataType.FLOAT));
            assertTrue(diff < 5e-2,
                    "Optimized fused Muse-Glimmer logits diverged from unoptimized graph: maxAbsDiff=" + diff);
        } finally {
            feed.values().forEach(INDArray::close);
        }
    }

    @Test
    @DisplayName("GraphOptimizer fuses Gemma-4 cast(precise_gelu(ffn_gate_f32), HALF)*ffn_up into GeluAndMul with exact logit parity")
    void gemma4GraphOptimizerFusesGeGluAndMatchesLogits() {
        SameDiff sd = buildTinyGemma4(DataType.HALF);
        SameDiff opt = GraphOptimizer.optimize(sd);
        int geluAndMuls = 0;
        int preciseGelus = 0;
        for (DifferentialFunction fn : opt.ops()) {
            if (fn instanceof GeluAndMul) geluAndMuls++;
            if (fn instanceof PreciseGELU) preciseGelus++;
        }
        assertEquals(2, geluAndMuls, "Expected both Gemma-4 layers' GeGLU to fuse into GeluAndMul");
        assertEquals(0, preciseGelus, "Expected 0 unfused PreciseGELU ops remaining after GeGLU fusion");

        Map<String, INDArray> feed = new LinkedHashMap<>();
        feed.put("input_ids", Nd4j.createFromArray(new long[][]{{1L, 5L, 12L, 3L}}));
        feed.put("position_offset", Nd4j.scalar(DataType.INT64, 0L));
        feed.put("cache_position", Nd4j.scalar(DataType.INT64, 0L));
        feed.put("actual_sequence_length", Nd4j.scalar(DataType.INT64, 4L));
        feed.put("_causal_mask", Nd4j.zeros(DataType.FLOAT, 1, 1, 4, 4));
        for (int l = 0; l < 2; l++) {
            feed.put("past_key_values." + l + ".key", Nd4j.zeros(DataType.HALF, 1, 0, 2, 16));
            feed.put("past_key_values." + l + ".value", Nd4j.zeros(DataType.HALF, 1, 0, 2, 16));
        }
        try (INDArray rawLogits = sd.outputSingle(feed, "lm_logits_last");
             INDArray optLogits = opt.outputSingle(feed, "lm_logits_last")) {
            double diff = maxAbsDiff(rawLogits.castTo(DataType.FLOAT), optLogits.castTo(DataType.FLOAT));
            assertTrue(diff < 2e-2,
                    "Optimized GeGLU-fused Gemma-4 logits diverged from unoptimized graph: maxAbsDiff=" + diff);
        } finally {
            feed.values().forEach(INDArray::close);
        }
    }

    @Test
    @DisplayName("GraphOptimizer.optimizeInPlace fuses GeGLU on packed ggml_qmatmul Gemma-4 (FFN + PLE) without touching packed weights")
    void gemma4PackedGgmlOptimizeInPlaceFusesGeGluAndPreservesPackedWeights() {
        SameDiff ref = buildTinyPackedGemma4(DataType.HALF, 12345L);
        SameDiff opt = buildTinyPackedGemma4(DataType.HALF, 12345L);

        int packedBefore = countOpsByName(opt, "ggml_qmatmul");
        assertTrue(packedBefore > 0, "Expected packed ggml_qmatmul ops in packed Gemma-4 graph");
        org.nd4j.linalg.api.buffer.DataBuffer gateWeightBufBefore =
                opt.getVariablesArrays().getArray("blk.0.ffn_gate.weight").data();

        SameDiff returned = GraphOptimizer.optimizeInPlace(opt, opt.outputs());
        assertTrue(returned == opt, "optimizeInPlace must mutate packed graph in place without dup()");

        int geluAndMuls = 0;
        int preciseGelus = 0;
        for (DifferentialFunction fn : opt.ops()) {
            if (fn instanceof GeluAndMul) geluAndMuls++;
            if (fn instanceof PreciseGELU) preciseGelus++;
        }
        assertEquals(4, geluAndMuls,
                "Expected all 4 GeGLU chains (2 FFN + 2 PLE) in packed Gemma-4 to fuse into GeluAndMul");
        assertEquals(0, preciseGelus,
                "Expected 0 unfused PreciseGELU ops remaining in packed Gemma-4 after optimizeInPlace");
        assertEquals(packedBefore, countOpsByName(opt, "ggml_qmatmul"),
                "Packed-safe activation fusion must preserve every ggml_qmatmul op untouched");
        assertTrue(gateWeightBufBefore == opt.getVariablesArrays().getArray("blk.0.ffn_gate.weight").data(),
                "Packed-safe optimizeInPlace must preserve packed weight DataBuffer identity");

        Map<String, INDArray> feed = new LinkedHashMap<>();
        feed.put("input_ids", Nd4j.createFromArray(new long[][]{{1L, 5L, 12L, 3L}}));
        feed.put("position_offset", Nd4j.scalar(DataType.INT64, 0L));
        feed.put("cache_position", Nd4j.scalar(DataType.INT64, 0L));
        feed.put("actual_sequence_length", Nd4j.scalar(DataType.INT64, 4L));
        feed.put("_causal_mask", Nd4j.zeros(DataType.FLOAT, 1, 1, 4, 4));
        for (int l = 0; l < 2; l++) {
            feed.put("past_key_values." + l + ".key", Nd4j.zeros(DataType.HALF, 1, 0, 2, 16));
            feed.put("past_key_values." + l + ".value", Nd4j.zeros(DataType.HALF, 1, 0, 2, 16));
        }
        try (INDArray rawLogits = ref.outputSingle(feed, "lm_logits_last");
             INDArray optLogits = opt.outputSingle(feed, "lm_logits_last")) {
            double diff = maxAbsDiff(rawLogits.castTo(DataType.FLOAT), optLogits.castTo(DataType.FLOAT));
            assertTrue(diff < 2e-2,
                    "Packed GeGLU-fused Gemma-4 logits diverged from unoptimized packed graph: maxAbsDiff=" + diff);
        } finally {
            feed.values().forEach(INDArray::close);
            ref.close();
            opt.close();
        }
    }

    private static int countOpsByName(SameDiff sd, String opName) {
        int count = 0;
        for (DifferentialFunction fn : sd.ops()) {
            if (opName.equals(fn.opName())) count++;
        }
        return count;
    }

    private static void putPackedQ8_0(Map<String, INDArray> w, String key, int n, int k, java.util.Random rng) {
        int blocksPerRow = k / 32;
        byte[] packed = new byte[n * blocksPerRow * 34];
        short scaleFp16 = (short) 0x211F; // ~0.01f in IEEE-754 half
        for (int row = 0; row < n; row++) {
            for (int b = 0; b < blocksPerRow; b++) {
                int off = (row * blocksPerRow + b) * 34;
                packed[off] = (byte) (scaleFp16 & 0xFF);
                packed[off + 1] = (byte) ((scaleFp16 >>> 8) & 0xFF);
                for (int i = 0; i < 32; i++) {
                    packed[off + 2 + i] = (byte) (rng.nextInt(17) - 8);
                }
            }
        }
        w.put(key, Nd4j.create(packed, new long[]{packed.length}, DataType.BYTE));
        w.put(key + ".__q__", Nd4j.createFromArray(new long[]{4L, n, k}));
    }

    private static SameDiff buildTinyPackedGemma4(DataType dtype, long seed) {
        int hidden = 64, intermediate = 128, ple = 32, heads = 4, kvHeads = 2, headDim = 16, vocab = 64;
        Nd4j.getRandom().setSeed(seed);
        java.util.Random rng = new java.util.Random(seed);
        Map<String, INDArray> w = new LinkedHashMap<>();
        w.put("token_embd.weight", Nd4j.randn(dtype, vocab, hidden).muli(0.05f));
        w.put("output_norm.weight", Nd4j.ones(DataType.FLOAT, hidden));
        w.put("rope_freqs.weight", Nd4j.ones(DataType.FLOAT, headDim / 2));
        w.put("per_layer_token_embd.weight", Nd4j.randn(dtype, vocab, 2 * ple).muli(0.05f));
        w.put("per_layer_model_proj.weight", Nd4j.randn(dtype, 2 * ple, hidden).muli(0.05f));
        w.put("per_layer_proj_norm.weight", Nd4j.ones(DataType.FLOAT, ple));
        for (int l = 0; l < 2; l++) {
            String p = "blk." + l + ".";
            w.put(p + "attn_norm.weight", Nd4j.ones(DataType.FLOAT, hidden));
            w.put(p + "post_attention_norm.weight", Nd4j.ones(DataType.FLOAT, hidden));
            w.put(p + "ffn_norm.weight", Nd4j.ones(DataType.FLOAT, hidden));
            w.put(p + "post_ffw_norm.weight", Nd4j.ones(DataType.FLOAT, hidden));
            w.put(p + "post_norm.weight", Nd4j.ones(DataType.FLOAT, hidden));
            w.put(p + "attn_q_norm.weight", Nd4j.ones(DataType.FLOAT, headDim));
            w.put(p + "attn_k_norm.weight", Nd4j.ones(DataType.FLOAT, headDim));
            putPackedQ8_0(w, p + "attn_q.weight", heads * headDim, hidden, rng);
            putPackedQ8_0(w, p + "attn_k.weight", kvHeads * headDim, hidden, rng);
            putPackedQ8_0(w, p + "attn_v.weight", kvHeads * headDim, hidden, rng);
            putPackedQ8_0(w, p + "attn_output.weight", hidden, heads * headDim, rng);
            putPackedQ8_0(w, p + "ffn_gate.weight", intermediate, hidden, rng);
            putPackedQ8_0(w, p + "ffn_up.weight", intermediate, hidden, rng);
            putPackedQ8_0(w, p + "ffn_down.weight", hidden, intermediate, rng);
            putPackedQ8_0(w, p + "inp_gate.weight", ple, hidden, rng);
            putPackedQ8_0(w, p + "proj.weight", hidden, ple, rng);
            w.put(p + "layer_output_scale.weight", Nd4j.ones(DataType.FLOAT, 1));
        }
        Map<String, Object> raw = new LinkedHashMap<>();
        raw.put("gemma4.attention.key_length_swa", headDim);
        raw.put("gemma4.attention.key_length", headDim);
        raw.put("gemma4.attention.value_length_swa", headDim);
        raw.put("gemma4.attention.value_length", headDim);
        raw.put("gemma4.rope.dimension_count_swa", headDim);
        raw.put("gemma4.rope.dimension_count", headDim);
        raw.put("gemma4.attention.sliding_window", 4);
        raw.put("gemma4.embedding_length_per_layer_input", ple);
        raw.put("gemma4.attention.layer_norm_rms_epsilon", 1e-6f);
        raw.put("gemma4.rope.freq_base_swa", 10_000.0f);
        raw.put("gemma4.rope.freq_base", 1_000_000.0f);
        raw.put("gemma4.attention.sliding_window_pattern", new boolean[]{true, false});
        raw.put("gemma4.attention.head_count", new int[]{heads, heads});
        raw.put("gemma4.attention.head_count_kv", new int[]{kvHeads, kvHeads});
        raw.put("gemma4.feed_forward_length", new int[]{intermediate, intermediate});
        GGMLMetadata meta = GGMLMetadata.builder()
                .architecture("gemma4")
                .numLayers(2).hiddenSize(hidden).intermediateSize(intermediate)
                .numAttentionHeads(heads).numKVHeads(kvHeads)
                .attentionKeyLength(headDim).attentionValueLength(headDim)
                .vocabSize(vocab).contextLength(64).layerNormEpsilon(1e-6f).ropeFreqBase(10_000.0f)
                .rawMetadata(raw).build();
        ConversionOptions opts = ConversionOptions.forInference();
        opts.setTargetDataType(dtype);
        return new Gemma4Architecture().buildGraph(meta, w, opts);
    }

    private static double benchDspMatmul(INDArray x, INDArray w, MMulTranspose transB,
                                         Mmul.Arithmetic arithmetic, DataType explicitOut) {
        SameDiff sd = SameDiff.create();
        SDVariable vx = sd.placeHolder("x", x.dataType(), x.shape());
        SDVariable vw = sd.var("w", w);
        if (explicitOut != null) {
            new Mmul(sd, vx, vw, transB, arithmetic, explicitOut).outputVariable().rename("out");
        } else {
            new Mmul(sd, vx, vw, transB, arithmetic).outputVariable().rename("out");
        }
        sd.setGraphExecutionMode(GraphExecutionMode.AUTO);
        Map<String, INDArray> feed = Map.of("x", x);
        // Warmup
        for (int i = 0; i < 3; i++) {
            try (INDArray o = sd.outputSingle(feed, "out")) {
                Nd4j.getExecutioner().commit();
            }
        }
        int iters = 5;
        long t0 = System.nanoTime();
        for (int i = 0; i < iters; i++) {
            try (INDArray o = sd.outputSingle(feed, "out")) {
                Nd4j.getExecutioner().commit();
            }
        }
        return (System.nanoTime() - t0) / (iters * 1_000_000.0);
    }

    private static double maxAbsDiff(INDArray a, INDArray b) {
        float[] af = a.data().asFloat();
        float[] bf = b.data().asFloat();
        double max = 0.0;
        for (int i = 0; i < af.length; i++) {
            max = Math.max(max, Math.abs(af[i] - bf[i]));
        }
        return max;
    }

    private static void assertNoSerialFmaOps(SameDiff sd, String label) {
        int serial = countSerialFmaOps(sd);
        assertEquals(0, serial, label + " emitted " + serial + " SERIAL_FMA matmuls (blocks Tensor Cores!)");
    }

    private static int countSerialFmaOps(SameDiff sd) {
        int count = 0;
        for (DifferentialFunction fn : sd.ops()) {
            if (fn instanceof Mmul && ((Mmul) fn).arithmetic() == Mmul.Arithmetic.SERIAL_FMA) {
                count++;
            }
        }
        return count;
    }

    private static int countLegacyMatmulOps(SameDiff sd) {
        int count = 0;
        for (DifferentialFunction fn : sd.ops()) {
            if (fn instanceof Mmul && ((Mmul) fn).arithmetic() == Mmul.Arithmetic.LEGACY) {
                count++;
            }
        }
        return count;
    }

    private static SameDiff buildTinyMuseGlimmer(DataType dtype) {
        int hidden = 64, intermediate = 128, heads = 4, kvHeads = 2, headDim = 16, vocab = 64;
        Map<String, INDArray> w = new LinkedHashMap<>();
        w.put("token_embd.weight", Nd4j.randn(dtype, vocab, hidden).muli(0.05f));
        w.put("output.weight", Nd4j.randn(dtype, vocab, hidden).muli(0.05f));
        w.put("output_norm.weight", Nd4j.ones(DataType.FLOAT, hidden));
        for (int l = 0; l < 2; l++) {
            String p = "blk." + l + ".";
            w.put(p + "attn_norm.weight", Nd4j.ones(DataType.FLOAT, hidden));
            w.put(p + "post_attention_norm.weight", Nd4j.ones(DataType.FLOAT, hidden));
            w.put(p + "ffn_norm.weight", Nd4j.ones(DataType.FLOAT, hidden));
            w.put(p + "post_ffw_norm.weight", Nd4j.ones(DataType.FLOAT, hidden));
            w.put(p + "attn_q.weight", Nd4j.randn(dtype, heads * headDim, hidden).muli(0.05f));
            w.put(p + "attn_k.weight", Nd4j.randn(dtype, kvHeads * headDim, hidden).muli(0.05f));
            w.put(p + "attn_v.weight", Nd4j.randn(dtype, kvHeads * headDim, hidden).muli(0.05f));
            w.put(p + "attn_gate.weight", Nd4j.randn(dtype, heads * headDim, hidden).muli(0.05f));
            w.put(p + "attn_output.weight", Nd4j.randn(dtype, hidden, heads * headDim).muli(0.05f));
            w.put(p + "ffn_gate.weight", Nd4j.randn(dtype, intermediate, hidden).muli(0.05f));
            w.put(p + "ffn_up.weight", Nd4j.randn(dtype, intermediate, hidden).muli(0.05f));
            w.put(p + "ffn_down.weight", Nd4j.randn(dtype, hidden, intermediate).muli(0.05f));
        }
        Map<String, Object> raw = new LinkedHashMap<>();
        raw.put("muse-glimmer.attention.sliding_window", 4);
        raw.put("muse-glimmer.attention.sliding_window_pattern", new boolean[]{true, false});
        GGMLMetadata meta = GGMLMetadata.builder()
                .architecture("muse-glimmer")
                .numLayers(2).hiddenSize(hidden).intermediateSize(intermediate)
                .numAttentionHeads(heads).numKVHeads(kvHeads)
                .attentionKeyLength(headDim).attentionValueLength(headDim)
                .vocabSize(vocab).contextLength(64).layerNormEpsilon(1e-5f).ropeFreqBase(500_000.0f)
                .rawMetadata(raw).build();
        ConversionOptions opts = ConversionOptions.forInference();
        opts.setTargetDataType(dtype);
        return new MuseGlimmerArchitecture().buildGraph(meta, w, opts);
    }

    private static SameDiff buildTinyGemma4(DataType dtype) {
        int hidden = 64, intermediate = 128, heads = 4, kvHeads = 2, headDim = 16, vocab = 64;
        Map<String, INDArray> w = new LinkedHashMap<>();
        w.put("token_embd.weight", Nd4j.randn(dtype, vocab, hidden).muli(0.05f));
        w.put("output_norm.weight", Nd4j.ones(DataType.FLOAT, hidden));
        w.put("rope_freqs.weight", Nd4j.ones(DataType.FLOAT, headDim / 2));
        for (int l = 0; l < 2; l++) {
            String p = "blk." + l + ".";
            w.put(p + "attn_norm.weight", Nd4j.ones(DataType.FLOAT, hidden));
            w.put(p + "post_attention_norm.weight", Nd4j.ones(DataType.FLOAT, hidden));
            w.put(p + "ffn_norm.weight", Nd4j.ones(DataType.FLOAT, hidden));
            w.put(p + "post_ffw_norm.weight", Nd4j.ones(DataType.FLOAT, hidden));
            w.put(p + "attn_q_norm.weight", Nd4j.ones(DataType.FLOAT, headDim));
            w.put(p + "attn_k_norm.weight", Nd4j.ones(DataType.FLOAT, headDim));
            w.put(p + "attn_q.weight", Nd4j.randn(dtype, heads * headDim, hidden).muli(0.05f));
            w.put(p + "attn_k.weight", Nd4j.randn(dtype, kvHeads * headDim, hidden).muli(0.05f));
            w.put(p + "attn_v.weight", Nd4j.randn(dtype, kvHeads * headDim, hidden).muli(0.05f));
            w.put(p + "attn_output.weight", Nd4j.randn(dtype, hidden, heads * headDim).muli(0.05f));
            w.put(p + "ffn_gate.weight", Nd4j.randn(dtype, intermediate, hidden).muli(0.05f));
            w.put(p + "ffn_up.weight", Nd4j.randn(dtype, intermediate, hidden).muli(0.05f));
            w.put(p + "ffn_down.weight", Nd4j.randn(dtype, hidden, intermediate).muli(0.05f));
            w.put(p + "layer_output_scale.weight", Nd4j.ones(DataType.FLOAT, 1));
        }
        Map<String, Object> raw = new LinkedHashMap<>();
        raw.put("gemma4.attention.key_length_swa", headDim);
        raw.put("gemma4.attention.key_length", headDim);
        raw.put("gemma4.attention.value_length_swa", headDim);
        raw.put("gemma4.attention.value_length", headDim);
        raw.put("gemma4.rope.dimension_count_swa", headDim);
        raw.put("gemma4.rope.dimension_count", headDim);
        raw.put("gemma4.attention.sliding_window", 4);
        raw.put("gemma4.embedding_length_per_layer_input", 0);
        raw.put("gemma4.attention.layer_norm_rms_epsilon", 1e-6f);
        raw.put("gemma4.rope.freq_base_swa", 10_000.0f);
        raw.put("gemma4.rope.freq_base", 1_000_000.0f);
        raw.put("gemma4.attention.sliding_window_pattern", new boolean[]{true, false});
        raw.put("gemma4.attention.head_count", new int[]{heads, heads});
        raw.put("gemma4.attention.head_count_kv", new int[]{kvHeads, kvHeads});
        raw.put("gemma4.feed_forward_length", new int[]{intermediate, intermediate});
        GGMLMetadata meta = GGMLMetadata.builder()
                .architecture("gemma4")
                .numLayers(2).hiddenSize(hidden).intermediateSize(intermediate)
                .numAttentionHeads(heads).numKVHeads(kvHeads)
                .attentionKeyLength(headDim).attentionValueLength(headDim)
                .vocabSize(vocab).contextLength(64).layerNormEpsilon(1e-6f).ropeFreqBase(10_000.0f)
                .rawMetadata(raw).build();
        ConversionOptions opts = ConversionOptions.forInference();
        opts.setTargetDataType(dtype);
        return new Gemma4Architecture().buildGraph(meta, w, opts);
    }
}
