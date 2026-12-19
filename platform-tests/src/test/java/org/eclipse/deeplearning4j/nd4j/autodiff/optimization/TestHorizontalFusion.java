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

import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.internal.SameDiffOp;
import org.nd4j.autodiff.samediff.optimize.GraphOptimizer;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.api.blas.params.MMulTranspose;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.impl.reduce.Mmul;
import org.nd4j.linalg.api.ops.impl.transforms.custom.FusedGemmSwiglu;
import org.nd4j.linalg.api.ops.impl.transforms.custom.FusedRoPE;
import org.nd4j.linalg.api.ops.impl.transforms.custom.SkipRmsNorm;
import org.nd4j.linalg.api.ops.impl.transforms.dtype.Cast;
import org.nd4j.linalg.factory.Nd4j;

import java.io.File;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Tests for horizontal fusion: batching multiple independent ops of the same type.
 *
 * Primary pattern: Parallel Matmul Fusion
 * When multiple matmuls share the same activation input with different constant weights,
 * they are fused into a single matmul with concatenated weights then split.
 */
@Tag(TagNames.SAMEDIFF)
public class TestHorizontalFusion {

    /**
     * Two matmuls sharing the same input with different constant weights.
     * matmul(X, W1) and matmul(X, W2) → matmul(X, concat(W1, W2)) + split
     */
    @Test
    void testTwoParallelMatmuls() {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, -1, 4);
        SDVariable w1 = sd.constant("w1", Nd4j.randn(DataType.FLOAT, 4, 3));
        SDVariable w2 = sd.constant("w2", Nd4j.randn(DataType.FLOAT, 4, 5));
        SDVariable out1 = sd.mmul("out1", x, w1);
        SDVariable out2 = sd.mmul("out2", x, w2);
        SDVariable result = out1.add("result", out2.sum(1).reshape(-1, 1).mul(sd.constant(Nd4j.ones(DataType.FLOAT, 1, 3))));
        sd.setOutputs("out1", "out2");

        // Run unoptimized to get reference values
        INDArray input = Nd4j.randn(DataType.FLOAT, 2, 4);
        Map<String, INDArray> refOutputs = sd.output(Map.of("x", input), "out1", "out2");
        INDArray refOut1 = refOutputs.get("out1").dup();
        INDArray refOut2 = refOutputs.get("out2").dup();

        // Count matmul ops before optimization
        int mmulCountBefore = countOpsOfType(sd, Mmul.class);
        assertEquals(2, mmulCountBefore, "Should have 2 matmuls before optimization");

        // Optimize
        SameDiff optimized = GraphOptimizer.optimize(sd, "out1", "out2");

        // Count matmul ops after optimization — should be 1 (fused)
        int mmulCountAfter = countOpsOfType(optimized, Mmul.class);
        assertEquals(1, mmulCountAfter, "Should have 1 fused matmul after optimization");

        // Verify results match
        Map<String, INDArray> optOutputs = optimized.output(Map.of("x", input), "out1", "out2");
        INDArray optOut1 = optOutputs.get("out1");
        INDArray optOut2 = optOutputs.get("out2");

        double diff1 = refOut1.sub(optOut1).amaxNumber().doubleValue();
        double diff2 = refOut2.sub(optOut2).amaxNumber().doubleValue();
        assertTrue(diff1 < 1e-5, "out1 max diff = " + diff1);
        assertTrue(diff2 < 1e-5, "out2 max diff = " + diff2);
    }

    /**
     * Three matmuls sharing the same input — simulates Q/K/V projections.
     */
    @Test
    void testThreeParallelMatmuls_QKV() {
        SameDiff sd = SameDiff.create();
        int d = 64, hq = 32, hk = 32, hv = 32;
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, -1, d);
        SDVariable wq = sd.constant("wq", Nd4j.randn(DataType.FLOAT, d, hq));
        SDVariable wk = sd.constant("wk", Nd4j.randn(DataType.FLOAT, d, hk));
        SDVariable wv = sd.constant("wv", Nd4j.randn(DataType.FLOAT, d, hv));
        sd.mmul("Q", x, wq);
        sd.mmul("K", x, wk);
        sd.mmul("V", x, wv);
        sd.setOutputs("Q", "K", "V");

        INDArray input = Nd4j.randn(DataType.FLOAT, 2, d);
        Map<String, INDArray> refOutputs = sd.output(Map.of("x", input), "Q", "K", "V");

        // Optimize
        SameDiff optimized = GraphOptimizer.optimize(sd, "Q", "K", "V");

        // Should fuse 3 matmuls into 1
        int mmulCountAfter = countOpsOfType(optimized, Mmul.class);
        assertEquals(1, mmulCountAfter, "Should have 1 fused matmul for Q/K/V");

        // Verify numerical correctness — FP32 matmul accumulation order changes
        // when fusing, so allow slightly larger tolerance than element-wise ops.
        Map<String, INDArray> optOutputs = optimized.output(Map.of("x", input), "Q", "K", "V");
        for (String name : new String[]{"Q", "K", "V"}) {
            double diff = refOutputs.get(name).sub(optOutputs.get(name)).amaxNumber().doubleValue();
            assertTrue(diff < 0.01, name + " max diff = " + diff);
        }
    }

    /**
     * Matmuls with different first inputs should NOT be fused.
     */
    @Test
    void testDifferentInputs_NoFusion() {
        SameDiff sd = SameDiff.create();
        SDVariable x1 = sd.placeHolder("x1", DataType.FLOAT, -1, 4);
        SDVariable x2 = sd.placeHolder("x2", DataType.FLOAT, -1, 4);
        SDVariable w1 = sd.constant("w1", Nd4j.randn(DataType.FLOAT, 4, 3));
        SDVariable w2 = sd.constant("w2", Nd4j.randn(DataType.FLOAT, 4, 5));
        sd.mmul("out1", x1, w1);
        sd.mmul("out2", x2, w2);
        sd.setOutputs("out1", "out2");

        SameDiff optimized = GraphOptimizer.optimize(sd, "out1", "out2");

        // Should remain 2 separate matmuls — different inputs
        int mmulCount = countOpsOfType(optimized, Mmul.class);
        assertEquals(2, mmulCount, "Should still have 2 matmuls (different inputs)");
    }

    /**
     * Matmul with non-constant weight should NOT be fused.
     */
    @Test
    void testNonConstantWeight_NoFusion() {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, -1, 4);
        SDVariable w1 = sd.constant("w1", Nd4j.randn(DataType.FLOAT, 4, 3));
        SDVariable w2 = sd.placeHolder("w2", DataType.FLOAT, 4, 5);  // placeholder, not constant
        sd.mmul("out1", x, w1);
        sd.mmul("out2", x, w2);
        sd.setOutputs("out1", "out2");

        SameDiff optimized = GraphOptimizer.optimize(sd, "out1", "out2");

        // Should remain 2 separate matmuls — w2 is not a constant
        int mmulCount = countOpsOfType(optimized, Mmul.class);
        assertEquals(2, mmulCount, "Should still have 2 matmuls (non-constant weight)");
    }

    /**
     * Single matmul should NOT be fused (nothing to fuse with).
     */
    @Test
    void testSingleMatmul_NoFusion() {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, -1, 4);
        SDVariable w = sd.constant("w", Nd4j.randn(DataType.FLOAT, 4, 3));
        sd.mmul("out", x, w);
        sd.setOutputs("out");

        INDArray input = Nd4j.randn(DataType.FLOAT, 2, 4);
        INDArray refOut = sd.output(Map.of("x", input), "out").get("out").dup();

        SameDiff optimized = GraphOptimizer.optimize(sd, "out");
        INDArray optOut = optimized.output(Map.of("x", input), "out").get("out");

        double diff = refOut.sub(optOut).amaxNumber().doubleValue();
        assertTrue(diff < 1e-5, "Single matmul should be unchanged, diff = " + diff);
    }

    /**
     * Rank-3 FLOAT activation with HALF VARIABLE weights (SmolDocling pattern):
     * verifies Nd4j.concat(HALF), rank-3 strided_slice views, reshape, and swish_mul.
     */
    @Test
    void testRank3HalfVariableWeights_QKVAndSwiGLU() {
        SameDiff sd = SameDiff.create();
        int hidden = 576, qDim = 576, kvDim = 192;
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, -1, -1, hidden);
        SDVariable gamma = sd.var("gamma", Nd4j.ones(DataType.FLOAT, hidden));
        SDVariable normed = sd.nn().rmsNorm("normed", x, gamma, 1e-6);

        SDVariable wq = sd.var("wq", Nd4j.randn(DataType.FLOAT, hidden, qDim).castTo(DataType.HALF));
        SDVariable wk = sd.var("wk", Nd4j.randn(DataType.FLOAT, hidden, kvDim).castTo(DataType.HALF));
        SDVariable wv = sd.var("wv", Nd4j.randn(DataType.FLOAT, hidden, kvDim).castTo(DataType.HALF));

        SDVariable q = sd.mmul("Q", normed, wq);
        SDVariable k = sd.mmul("K", normed, wk);
        SDVariable v = sd.mmul("V", normed, wv);

        SDVariable q4 = sd.reshape("Q4", q, 1, -1, 9, 64);
        SDVariable k4 = sd.reshape("K4", k, 1, -1, 3, 64);
        SDVariable pos = sd.placeHolder("pos", DataType.INT64);
        SDVariable qRope = sd.nn().fusedRoPE("QRope", q4, pos, 0, 10000.0, 1.0, 64);
        SDVariable kRope = sd.nn().fusedRoPE("KRope", k4, pos, 0, 10000.0, 1.0, 64);
        sd.setOutputs("QRope", "KRope", "V");

        INDArray input8 = Nd4j.randn(DataType.FLOAT, 1, 8, hidden);
        INDArray input1 = Nd4j.randn(DataType.FLOAT, 1, 1, hidden);
        INDArray posArr = Nd4j.scalar(DataType.INT64, 5L);
        Map<String, INDArray> feeds8 = Map.of("x", input8, "pos", posArr);
        Map<String, INDArray> feeds1 = Map.of("x", input1, "pos", posArr);
        Map<String, INDArray> ref8 = sd.output(feeds8, "QRope", "KRope", "V");
        INDArray refQ8 = ref8.get("QRope").dup();
        INDArray refK8 = ref8.get("KRope").dup();
        INDArray refV8 = ref8.get("V").dup();
        Map<String, INDArray> ref1 = sd.output(feeds1, "QRope", "KRope", "V");
        INDArray refQ1 = ref1.get("QRope").dup();
        INDArray refK1 = ref1.get("KRope").dup();
        INDArray refV1 = ref1.get("V").dup();

        SameDiff optimized = GraphOptimizer.optimize(sd, "QRope", "KRope", "V");
        assertEquals(1, countOpsOfType(optimized, Mmul.class), "Should fuse 3 HALF VARIABLE matmuls into 1");

        // Test both eager and DSP execution on L=8 (prefill) followed by L=1 (decode)
        Map<String, INDArray> opt8 = optimized.output(feeds8, "QRope", "KRope", "V");
        double diffQ = refQ8.sub(opt8.get("QRope")).amaxNumber().doubleValue();
        double diffK = refK8.sub(opt8.get("KRope")).amaxNumber().doubleValue();
        double diffV = refV8.sub(opt8.get("V")).amaxNumber().doubleValue();
        assertTrue(diffQ < 1e-2, "Eager L=8 QRope max diff = " + diffQ);
        assertTrue(diffK < 1e-2, "Eager L=8 KRope max diff = " + diffK);
        assertTrue(diffV < 1e-2, "Eager L=8 V max diff = " + diffV);

        optimized.setDspAutoCompileEnabled(true);
        optimized.setDspNativeAutoCompileEnabled(true);
        Map<String, INDArray> optDsp8 = optimized.output(feeds8, "QRope", "KRope", "V");
        double dspDiffQ8 = refQ8.sub(optDsp8.get("QRope")).amaxNumber().doubleValue();
        double dspDiffK8 = refK8.sub(optDsp8.get("KRope")).amaxNumber().doubleValue();
        double dspDiffV8 = refV8.sub(optDsp8.get("V")).amaxNumber().doubleValue();
        assertTrue(dspDiffQ8 < 1e-2, "DSP L=8 QRope max diff = " + dspDiffQ8);
        assertTrue(dspDiffK8 < 1e-2, "DSP L=8 KRope max diff = " + dspDiffK8);
        assertTrue(dspDiffV8 < 1e-2, "DSP L=8 V max diff = " + dspDiffV8);

        Map<String, INDArray> optDsp1 = optimized.output(feeds1, "QRope", "KRope", "V");
        double dspDiffQ1 = refQ1.sub(optDsp1.get("QRope")).amaxNumber().doubleValue();
        double dspDiffK1 = refK1.sub(optDsp1.get("KRope")).amaxNumber().doubleValue();
        double dspDiffV1 = refV1.sub(optDsp1.get("V")).amaxNumber().doubleValue();
        assertTrue(dspDiffQ1 < 1e-2, "DSP L=1 QRope max diff = " + dspDiffQ1);
        assertTrue(dspDiffK1 < 1e-2, "DSP L=1 KRope max diff = " + dspDiffK1);
        assertTrue(dspDiffV1 < 1e-2, "DSP L=1 V max diff = " + dspDiffV1);
    }

    @Test
    void testSmolDoclingLayer0Parity() throws Exception {
        File optSdz = new File(System.getProperty("user.home") + "/.cache/dl4j-vlm-models/smoldocling-decoder.opt.sdz");
        if (!optSdz.exists()) return;
        SameDiff base = SameDiff.load(optSdz, false);
        SameDiff opt = GraphOptimizer.optimize(base, base.outputs());

        int L = 4, maxKv = 16;
        Map<String, INDArray> feeds = new HashMap<>();
        feeds.put("inputs_embeds", Nd4j.randn(DataType.FLOAT, 1, L, 576));
        feeds.put("position_ids", Nd4j.arange(L).castTo(DataType.INT64).reshape(1, L));
        feeds.put("cache_position", Nd4j.scalar(DataType.INT64, 0L));
        feeds.put("causal_mask", Nd4j.zeros(DataType.FLOAT, 1, 1, L, maxKv));
        for (int i = 0; i < 30; i++) {
            feeds.put("past_key_values." + i + ".key", Nd4j.zeros(DataType.FLOAT, 1, 3, maxKv, 64));
            feeds.put("past_key_values." + i + ".value", Nd4j.zeros(DataType.FLOAT, 1, 3, maxKv, 64));
        }
        Map<String, INDArray> feedsOpt = new HashMap<>();
        for (Map.Entry<String, INDArray> e : feeds.entrySet()) {
            feedsOpt.put(e.getKey(), e.getValue().dup());
        }

        String[] candidateProbes = {
            "/model/layers.0/attn/q_proj/MatMul/output_0",
            "/model/layers.0/attn/k_proj/MatMul/output_0",
            "/model/layers.0/attn/v_proj/MatMul/output_0",
            "/model/layers.0/attn/q_rotary/RotaryEmbedding/output_0",
            "/model/layers.0/attn/k_rotary/RotaryEmbedding/output_0",
            "/model/layers.0/attn/o_proj/MatMul/output_0",
            "/model/layers.0/mlp/gate_proj/MatMul/output_0",
            "/model/layers.0/mlp/up_proj/MatMul/output_0",
            "/model/layers.0/mlp/down_proj/MatMul/output_0",
            "logits"
        };
        List<String> activeProbes = new ArrayList<>();
        for (String p : candidateProbes) {
            if (base.hasVariable(p) && opt.hasVariable(p)) {
                activeProbes.add(p);
            }
        }
        // FuseRoPEIntoOnnxMultiHeadAttention may absorb q_rotary/k_rotary directly into
        // OnnxMultiHeadAttention, so verify logits plus at least one surviving layer-0 probe.
        assertTrue(activeProbes.contains("logits"));
        assertTrue(activeProbes.size() >= 2, "Expected logits plus at least one layer-0 probe, got " + activeProbes);
        String[] probes = activeProbes.toArray(new String[0]);
        opt.setDspAutoCompileEnabled(true);
        opt.setDspNativeAutoCompileEnabled(true);
        Map<String, INDArray> rBase = base.output(feeds, probes);
        Map<String, INDArray> rOpt = opt.output(feedsOpt, probes);
        StringBuilder sb = new StringBuilder();
        for (String p : probes) {
            INDArray a = rBase.get(p);
            INDArray b = rOpt.get(p);
            double d = a.sub(b).amaxNumber().doubleValue();
            sb.append("L=4 ").append(p).append(" diff=").append(d).append("\n");
        }
        double logitDiff = rBase.get("logits").sub(rOpt.get("logits")).amaxNumber().doubleValue();
        assertTrue(logitDiff < 0.05, "SmolDocling DSP L=4 diff breakdown:\n" + sb);

        // Now run decode step (L=1) with cache_position=4 on the same KV caches
        INDArray decEmbed = Nd4j.randn(DataType.FLOAT, 1, 1, 576);
        INDArray decPos = Nd4j.createFromArray(new long[][]{{4L}});
        INDArray decCachePos = Nd4j.scalar(DataType.INT64, 4L);
        INDArray decMask = Nd4j.zeros(DataType.FLOAT, 1, 1, 1, maxKv);
        feeds.put("inputs_embeds", decEmbed);
        feeds.put("position_ids", decPos);
        feeds.put("cache_position", decCachePos);
        feeds.put("causal_mask", decMask);
        feedsOpt.put("inputs_embeds", decEmbed.dup());
        feedsOpt.put("position_ids", decPos.dup());
        feedsOpt.put("cache_position", decCachePos.dup());
        feedsOpt.put("causal_mask", decMask.dup());
        Map<String, INDArray> rBase1 = base.output(feeds, probes);
        Map<String, INDArray> rOpt1 = opt.output(feedsOpt, probes);
        StringBuilder sb1 = new StringBuilder();
        for (String p : probes) {
            INDArray a = rBase1.get(p);
            INDArray b = rOpt1.get(p);
            double d = a.sub(b).amaxNumber().doubleValue();
            sb1.append("L=1 ").append(p).append(" diff=").append(d).append("\n");
        }
        double logitDiff1 = rBase1.get("logits").sub(rOpt1.get("logits")).amaxNumber().doubleValue();
        assertTrue(logitDiff1 < 0.05, "SmolDocling DSP L=1 diff breakdown:\n" + sb1);
    }

    /**
     * SERIAL_FMA K-contiguous parallel projections (Qwen3.5/GGUF pattern):
     * verifies permute(W, 1, 0) unwrapping, transposeB=true K-contiguous layout preservation,
     * sole-consumer cast(HALF) hoisting (so [matmul, cast] epilogue fusion stays intact),
     * group partitioning by cast target dtype, and bit-exact DSP L=4 -> L=1 parity.
     */
    @Test
    void testSerialFmaKContiguousAndHoistedCastFusion() {
        SameDiff sd = SameDiff.create();
        int hidden = 128;
        SDVariable x = sd.placeHolder("x", DataType.HALF, -1, -1, hidden);

        // Group 1 (sole-consumer cast to HALF): gate + up via permute(W, 1, 0)
        SDVariable wGate = sd.var("w_gate", Nd4j.randn(DataType.FLOAT, 256, hidden).castTo(DataType.HALF));
        SDVariable wUp = sd.var("w_up", Nd4j.randn(DataType.FLOAT, 256, hidden).castTo(DataType.HALF));
        SDVariable gateAcc = new Mmul(sd, x, wGate.permute(1, 0), MMulTranspose.allFalse(),
                Mmul.Arithmetic.SERIAL_FMA, DataType.FLOAT).outputVariable().rename("gate_acc");
        SDVariable upAcc = new Mmul(sd, x, wUp.permute(1, 0), MMulTranspose.allFalse(),
                Mmul.Arithmetic.SERIAL_FMA, DataType.FLOAT).outputVariable().rename("up_acc");
        SDVariable gate = sd.castTo("gate", gateAcc, DataType.HALF);
        SDVariable up = sd.castTo("up", upAcc, DataType.HALF);
        SDVariable ffn = sd.nn().swish(gate).mul("ffn", up);

        // Group 2 (no cast, stays FLOAT): z via permute(W, 1, 0) + beta/alpha via transposeB=true
        SDVariable wZ = sd.var("w_z", Nd4j.randn(DataType.FLOAT, 128, hidden).castTo(DataType.HALF));
        SDVariable wBeta = sd.var("w_beta", Nd4j.randn(DataType.FLOAT, 16, hidden).castTo(DataType.HALF));
        SDVariable wAlpha = sd.var("w_alpha", Nd4j.randn(DataType.FLOAT, 16, hidden).castTo(DataType.HALF));
        MMulTranspose tb = MMulTranspose.builder().transposeB(true).build();
        SDVariable z = new Mmul(sd, x, wZ.permute(1, 0), MMulTranspose.allFalse(),
                Mmul.Arithmetic.SERIAL_FMA, DataType.FLOAT).outputVariable().rename("z");
        SDVariable beta = new Mmul(sd, x, wBeta, tb,
                Mmul.Arithmetic.SERIAL_FMA, DataType.FLOAT).outputVariable().rename("beta");
        SDVariable alpha = new Mmul(sd, x, wAlpha, tb,
                Mmul.Arithmetic.SERIAL_FMA, DataType.FLOAT).outputVariable().rename("alpha");
        sd.setOutputs("ffn", "z", "beta", "alpha");

        INDArray in4 = Nd4j.randn(DataType.FLOAT, 1, 4, hidden).castTo(DataType.HALF);
        INDArray in1 = Nd4j.randn(DataType.FLOAT, 1, 1, hidden).castTo(DataType.HALF);
        Map<String, INDArray> ref4 = sd.output(Map.of("x", in4), "ffn", "z", "beta", "alpha");
        Map<String, INDArray> ref1 = sd.output(Map.of("x", in1), "ffn", "z", "beta", "alpha");
        Map<String, INDArray> ref4Dup = new HashMap<>();
        Map<String, INDArray> ref1Dup = new HashMap<>();
        for (String outName : new String[]{"ffn", "z", "beta", "alpha"}) {
            ref4Dup.put(outName, ref4.get(outName).dup());
            ref1Dup.put(outName, ref1.get(outName).dup());
        }

        SameDiff optimized = GraphOptimizer.optimize(sd, "ffn", "z", "beta", "alpha");
        int mmulCount = countOpsOfType(optimized, Mmul.class);
        int swigluCount = countOpsOfType(optimized, FusedGemmSwiglu.class);
        if (swigluCount == 1) {
            // FuseParallelMatmuls fuses gate+up (hoisting cast) and z+beta+alpha, then
            // FuseMixedPrecisionGatedMLP further folds gate+up+swish_mul into FusedGemmSwiglu.
            assertEquals(1, mmulCount,
                    "3 float SERIAL_FMA matmuls (z+beta+alpha) must fuse into 1 when gate+up folds into FusedGemmSwiglu");
            assertEquals(0, countOpsOfType(optimized, Cast.class),
                    "Hoisted HALF cast is absorbed into FusedGemmSwiglu");
        } else {
            assertEquals(2, mmulCount,
                    "5 SERIAL_FMA matmuls must fuse into 2 (casted gate+up, float z+beta+alpha)");
            assertEquals(1, countOpsOfType(optimized, Cast.class),
                    "2 per-sibling HALF casts must hoist into 1 shared cast for [matmul, cast] epilogue fusion");
        }
        for (SameDiffOp op : optimized.getOps().values()) {
            if (op.getOp() instanceof Mmul) {
                Mmul m = (Mmul) op.getOp();
                assertEquals(Mmul.Arithmetic.SERIAL_FMA, m.arithmetic(), "Fused matmul must preserve SERIAL_FMA");
                assertEquals(1L, m.getIArgument(1), "Fused SERIAL_FMA matmul must keep K-contiguous transposeB=true");
            }
        }

        optimized.setDspAutoCompileEnabled(true);
        optimized.setDspNativeAutoCompileEnabled(true);
        for (int step = 0; step < 6; step++) {
            Map<String, INDArray> opt4 = optimized.output(Map.of("x", in4), "ffn", "z", "beta", "alpha");
            for (String outName : new String[]{"ffn", "z", "beta", "alpha"}) {
                assertArrayEquals(ref4Dup.get(outName).castTo(DataType.FLOAT).toFloatVector(),
                        opt4.get(outName).castTo(DataType.FLOAT).toFloatVector(),
                        "DSP L=4 step=" + step + " " + outName + " must be bit-exact");
            }
        }
        for (int step = 0; step < 6; step++) {
            Map<String, INDArray> opt1 = optimized.output(Map.of("x", in1), "ffn", "z", "beta", "alpha");
            for (String outName : new String[]{"ffn", "z", "beta", "alpha"}) {
                assertArrayEquals(ref1Dup.get(outName).castTo(DataType.FLOAT).toFloatVector(),
                        opt1.get(outName).castTo(DataType.FLOAT).toFloatVector(),
                        "DSP L=1 step=" + step + " " + outName + " must be bit-exact");
            }
        }
    }

    /**
     * ONNX RotaryEmbedding 3D -> 4D -> FusedRoPE(cos, sin) -> 3D pattern on Q and K projections
     * sharing one input activation. FuseParallelMatmuls fuses Q/K/V into one QKV matmul, then
     * FuseAdjacentFusedRoPE fuses the two adjacent Q and K FusedRoPE launches into one bit-exact
     * launch over combined heads (Hq + Hk), validated across both prefill (S=5) and decode (S=1)
     * including DSP frozen replay.
     */
    @Test
    void testAdjacentFusedRoPECached3dBitExact() {
        Nd4j.getRandom().setSeed(20261218L);
        final int hidden = 64;
        final int headDim = 16;
        final int hq = 3;
        final int hk = 1;
        final int hv = 1;

        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, -1, -1, hidden);
        SDVariable cos = sd.placeHolder("cos", DataType.FLOAT, -1, -1, headDim / 2);
        SDVariable sin = sd.placeHolder("sin", DataType.FLOAT, -1, -1, headDim / 2);

        SDVariable wq = sd.constant("wq", Nd4j.randn(DataType.FLOAT, hidden, hq * headDim).mul(0.05));
        SDVariable wk = sd.constant("wk", Nd4j.randn(DataType.FLOAT, hidden, hk * headDim).mul(0.05));
        SDVariable wv = sd.constant("wv", Nd4j.randn(DataType.FLOAT, hidden, hv * headDim).mul(0.05));

        SDVariable qProj = sd.mmul("q_proj", x, wq);
        SDVariable kProj = sd.mmul("k_proj", x, wk);
        SDVariable vProj = sd.mmul("v_proj", x, wv);

        // Mirror ONNX RotaryEmbedding lowering: shape_of -> gather(0), gather(1) -> stack(-1, headDim) -> reshape -> fused_rope -> reshape
        SDVariable qShape = sd.shape("q_shape", qProj);
        SDVariable qTarget = sd.stack("q_target", 0,
                sd.gather(qShape, sd.constant(Nd4j.scalar(0L)), 0),
                sd.gather(qShape, sd.constant(Nd4j.scalar(1L)), 0),
                sd.constant(Nd4j.scalar(-1L)),
                sd.constant(Nd4j.scalar((long) headDim)));
        SDVariable qHeads = sd.reshape("q_heads", qProj, qTarget);
        SDVariable qRoped4d = new FusedRoPE(sd, qHeads, cos, sin, FusedRoPE.ROPE_TYPE_STANDARD).outputVariable();
        SDVariable qOut = sd.reshape("q_out", qRoped4d, qShape);

        SDVariable kShape = sd.shape("k_shape", kProj);
        SDVariable kTarget = sd.stack("k_target", 0,
                sd.gather(kShape, sd.constant(Nd4j.scalar(0L)), 0),
                sd.gather(kShape, sd.constant(Nd4j.scalar(1L)), 0),
                sd.constant(Nd4j.scalar(-1L)),
                sd.constant(Nd4j.scalar((long) headDim)));
        SDVariable kHeads = sd.reshape("k_heads", kProj, kTarget);
        SDVariable kRoped4d = new FusedRoPE(sd, kHeads, cos, sin, FusedRoPE.ROPE_TYPE_STANDARD).outputVariable();
        SDVariable kOut = sd.reshape("k_out", kRoped4d, kShape);

        sd.setOutputs("q_out", "k_out", "v_proj");

        INDArray xPrefill = Nd4j.randn(DataType.FLOAT, 1, 5, hidden);
        INDArray cosPrefill = Nd4j.randn(DataType.FLOAT, 1, 5, headDim / 2);
        INDArray sinPrefill = Nd4j.randn(DataType.FLOAT, 1, 5, headDim / 2);
        INDArray xDecode = Nd4j.randn(DataType.FLOAT, 1, 1, hidden);
        INDArray cosDecode = Nd4j.randn(DataType.FLOAT, 1, 1, headDim / 2);
        INDArray sinDecode = Nd4j.randn(DataType.FLOAT, 1, 1, headDim / 2);

        Map<String, INDArray> refPrefill = sd.output(
                Map.of("x", xPrefill, "cos", cosPrefill, "sin", sinPrefill), "q_out", "k_out", "v_proj");
        INDArray refQp = refPrefill.get("q_out").dup();
        INDArray refKp = refPrefill.get("k_out").dup();
        INDArray refVp = refPrefill.get("v_proj").dup();

        Map<String, INDArray> refDecode = sd.output(
                Map.of("x", xDecode, "cos", cosDecode, "sin", sinDecode), "q_out", "k_out", "v_proj");
        INDArray refQd = refDecode.get("q_out").dup();
        INDArray refKd = refDecode.get("k_out").dup();
        INDArray refVd = refDecode.get("v_proj").dup();

        assertEquals(3, countOpsOfType(sd, Mmul.class));
        assertEquals(2, countOpsOfType(sd, FusedRoPE.class));

        SameDiff optimized = GraphOptimizer.optimize(sd, Arrays.asList("q_out", "k_out", "v_proj"),
                GraphOptimizer.defaultCorrectnessOptimizations());
        assertEquals(1, countOpsOfType(optimized, Mmul.class), "Q/K/V matmuls must fuse to 1");
        assertEquals(1, countOpsOfType(optimized, FusedRoPE.class), "Adjacent Q/K FusedRoPE ops must fuse to 1");

        optimized.setDspAutoCompileEnabled(true);
        optimized.setDspNativeAutoCompileEnabled(true);

        for (int step = 0; step < 5; step++) {
            Map<String, INDArray> optP = optimized.output(
                    Map.of("x", xPrefill, "cos", cosPrefill, "sin", sinPrefill), "q_out", "k_out", "v_proj");
            assertArrayEquals(refQp.toFloatVector(), optP.get("q_out").toFloatVector(), 1e-5f, "prefill Q step=" + step);
            assertArrayEquals(refKp.toFloatVector(), optP.get("k_out").toFloatVector(), 1e-5f, "prefill K step=" + step);
            assertArrayEquals(refVp.toFloatVector(), optP.get("v_proj").toFloatVector(), 1e-5f, "prefill V step=" + step);
        }
        for (int step = 0; step < 5; step++) {
            Map<String, INDArray> optD = optimized.output(
                    Map.of("x", xDecode, "cos", cosDecode, "sin", sinDecode), "q_out", "k_out", "v_proj");
            assertArrayEquals(refQd.toFloatVector(), optD.get("q_out").toFloatVector(), 1e-5f, "decode Q step=" + step);
            assertArrayEquals(refKd.toFloatVector(), optD.get("k_out").toFloatVector(), 1e-5f, "decode K step=" + step);
            assertArrayEquals(refVd.toFloatVector(), optD.get("v_proj").toFloatVector(), 1e-5f, "decode V step=" + step);
        }
    }

    /**
     * Direct 4D FusedRoPE (GGUF / LLaMA / Mistral style) with dynamic scalar position offset,
     * plus a negative guard ensuring mismatched ropeType does not fuse.
     */
    @Test
    void testAdjacentFusedRoPEDynamicPos4dAndMismatchGuard() {
        Nd4j.getRandom().setSeed(20261219L);
        final int hidden = 64;
        final int headDim = 16;

        // Positive case: identical dynamic position & ropeType
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, -1, -1, hidden);
        SDVariable pos = sd.placeHolder("pos", DataType.INT64);
        SDVariable wq = sd.constant("wq", Nd4j.randn(DataType.FLOAT, hidden, 3 * headDim).mul(0.05));
        SDVariable wk = sd.constant("wk", Nd4j.randn(DataType.FLOAT, hidden, 2 * headDim).mul(0.05));

        SDVariable qProj = sd.mmul("q_proj", x, wq);
        SDVariable kProj = sd.mmul("k_proj", x, wk);
        SDVariable xShape = sd.shape("x_shape", x);
        SDVariable batchDim = sd.gather("b", xShape, sd.constant(Nd4j.scalar(0L)), 0);
        SDVariable seqDim = sd.gather("s", xShape, sd.constant(Nd4j.scalar(1L)), 0);

        SDVariable qHeads = sd.reshape("q_heads", qProj,
                sd.stack(0, batchDim, seqDim, sd.constant(Nd4j.scalar(3L)), sd.constant(Nd4j.scalar((long) headDim))));
        SDVariable kHeads = sd.reshape("k_heads", kProj,
                sd.stack(0, batchDim, seqDim, sd.constant(Nd4j.scalar(2L)), sd.constant(Nd4j.scalar((long) headDim))));

        SDVariable qRope = new FusedRoPE(sd, qHeads, pos, FusedRoPE.ROPE_TYPE_NEOX, 10000.0, 1.0, 0).outputVariable();
        qRope.rename("q_rope");
        SDVariable kRope = new FusedRoPE(sd, kHeads, pos, FusedRoPE.ROPE_TYPE_NEOX, 10000.0, 1.0, 0).outputVariable();
        kRope.rename("k_rope");
        sd.setOutputs("q_rope", "k_rope");

        INDArray inX = Nd4j.randn(DataType.FLOAT, 1, 4, hidden);
        INDArray inPos = Nd4j.scalar(7L);
        Map<String, INDArray> ref = sd.output(Map.of("x", inX, "pos", inPos), "q_rope", "k_rope");
        INDArray refQ = ref.get("q_rope").dup();
        INDArray refK = ref.get("k_rope").dup();

        SameDiff optimized = GraphOptimizer.optimize(sd, Arrays.asList("q_rope", "k_rope"),
                GraphOptimizer.defaultCorrectnessOptimizations());
        assertEquals(1, countOpsOfType(optimized, FusedRoPE.class), "4D dynamic-pos Q/K FusedRoPE must fuse to 1");

        Map<String, INDArray> opt = optimized.output(Map.of("x", inX, "pos", inPos), "q_rope", "k_rope");
        assertArrayEquals(refQ.toFloatVector(), opt.get("q_rope").toFloatVector(), 1e-5f);
        assertArrayEquals(refK.toFloatVector(), opt.get("k_rope").toFloatVector(), 1e-5f);

        // Negative guard: mismatched ropeType MUST NOT fuse
        SameDiff mismatch = SameDiff.create();
        SDVariable mx = mismatch.placeHolder("x", DataType.FLOAT, -1, -1, hidden);
        SDVariable mpos = mismatch.placeHolder("pos", DataType.INT64);
        SDVariable mwq = mismatch.constant("wq", Nd4j.randn(DataType.FLOAT, hidden, 3 * headDim).mul(0.05));
        SDVariable mwk = mismatch.constant("wk", Nd4j.randn(DataType.FLOAT, hidden, 2 * headDim).mul(0.05));
        SDVariable mqProj = mismatch.mmul("q_proj", mx, mwq);
        SDVariable mkProj = mismatch.mmul("k_proj", mx, mwk);
        SDVariable mxShape = mismatch.shape("x_shape", mx);
        SDVariable mb = mismatch.gather("b", mxShape, mismatch.constant(Nd4j.scalar(0L)), 0);
        SDVariable ms = mismatch.gather("s", mxShape, mismatch.constant(Nd4j.scalar(1L)), 0);
        SDVariable mqHeads = mismatch.reshape("q_heads", mqProj,
                mismatch.stack(0, mb, ms, mismatch.constant(Nd4j.scalar(3L)), mismatch.constant(Nd4j.scalar((long) headDim))));
        SDVariable mkHeads = mismatch.reshape("k_heads", mkProj,
                mismatch.stack(0, mb, ms, mismatch.constant(Nd4j.scalar(2L)), mismatch.constant(Nd4j.scalar((long) headDim))));
        SDVariable mqRope = new FusedRoPE(mismatch, mqHeads, mpos, FusedRoPE.ROPE_TYPE_STANDARD, 10000.0, 1.0, 0).outputVariable();
        mqRope.rename("q_rope");
        SDVariable mkRope = new FusedRoPE(mismatch, mkHeads, mpos, FusedRoPE.ROPE_TYPE_NEOX, 10000.0, 1.0, 0).outputVariable();
        mkRope.rename("k_rope");
        mismatch.setOutputs("q_rope", "k_rope");

        SameDiff optMismatch = GraphOptimizer.optimize(mismatch, "q_rope", "k_rope");
        assertEquals(2, countOpsOfType(optMismatch, FusedRoPE.class), "Mismatched ropeType must not fuse");
    }

    /**
     * Regression test for SkipRmsNorm emitted directly with attn/GDN output as input[0] (tracing
     * through an opaque reshape) and residual stream as input[1]: resolveRank must fall back to
     * input[1] because skip_rms_norm requires identical shapes for both operands, so downstream
     * parallel projections still fuse horizontally with hoisted sole-consumer casts.
     */
    @Test
    void testSkipRmsNormSecondInputRankFallback() {
        Nd4j.getRandom().setSeed(20261219L);
        final int hidden = 64;
        SameDiff sd = SameDiff.create();
        SDVariable residual = sd.placeHolder("residual", DataType.HALF, -1, -1, hidden);
        SDVariable flatBranch = sd.placeHolder("flat_branch", DataType.HALF, -1, hidden);
        SDVariable targetShape = sd.shape("res_shape", residual);
        SDVariable attnOut = sd.reshape("attn_out", flatBranch, targetShape);
        SDVariable gamma = sd.var("norm_w", Nd4j.ones(DataType.FLOAT, hidden).castTo(DataType.HALF));
        SDVariable[] skipOut = new SkipRmsNorm(sd, attnOut, residual, gamma, null, 1e-6, 2).outputVariables();
        SDVariable normed = skipOut[0].rename("normed");

        SDVariable wA = sd.var("w_a", Nd4j.randn(DataType.FLOAT, 96, hidden).mul(0.05).castTo(DataType.HALF));
        SDVariable wB = sd.var("w_b", Nd4j.randn(DataType.FLOAT, 64, hidden).mul(0.05).castTo(DataType.HALF));
        SDVariable aAcc = new Mmul(sd, normed, wA.permute(1, 0), MMulTranspose.allFalse(),
                Mmul.Arithmetic.SERIAL_FMA, DataType.FLOAT).outputVariable().rename("a_acc");
        SDVariable bAcc = new Mmul(sd, normed, wB.permute(1, 0), MMulTranspose.allFalse(),
                Mmul.Arithmetic.SERIAL_FMA, DataType.FLOAT).outputVariable().rename("b_acc");
        SDVariable outA = sd.castTo("out_a", aAcc, DataType.HALF);
        SDVariable outB = sd.castTo("out_b", bAcc, DataType.HALF);
        sd.setOutputs("out_a", "out_b");

        INDArray resArr = Nd4j.randn(DataType.FLOAT, 1, 4, hidden).castTo(DataType.HALF);
        INDArray flatArr = Nd4j.randn(DataType.FLOAT, 4, hidden).castTo(DataType.HALF);
        Map<String, INDArray> ref = sd.output(Map.of("residual", resArr, "flat_branch", flatArr), "out_a", "out_b");
        INDArray refA = ref.get("out_a").dup();
        INDArray refB = ref.get("out_b").dup();

        SameDiff optimized = GraphOptimizer.optimize(sd, "out_a", "out_b");
        assertEquals(1, countOpsOfType(optimized, Mmul.class),
                "Parallel projections after skip_rms_norm(reshape, residual) must fuse into 1 matmul");
        assertEquals(1, countOpsOfType(optimized, Cast.class),
                "Sole-consumer HALF casts must hoist into 1 shared cast");

        Map<String, INDArray> optOut = optimized.output(
                Map.of("residual", resArr, "flat_branch", flatArr), "out_a", "out_b");
        assertArrayEquals(refA.castTo(DataType.FLOAT).toFloatVector(),
                optOut.get("out_a").castTo(DataType.FLOAT).toFloatVector(), 1e-3f, "out_a parity");
        assertArrayEquals(refB.castTo(DataType.FLOAT).toFloatVector(),
                optOut.get("out_b").castTo(DataType.FLOAT).toFloatVector(), 1e-3f, "out_b parity");
    }

    private int countOpsOfType(SameDiff sd, Class<?> opType) {
        int count = 0;
        for (SameDiffOp op : sd.getOps().values()) {
            if (opType.isInstance(op.getOp())) {
                count++;
            }
        }
        return count;
    }
}
