/* SPDX-License-Identifier: Apache-2.0 */
package org.eclipse.deeplearning4j.ggml.architecture;

import org.eclipse.deeplearning4j.llm.generation.DecoderInputBuilder;
import org.eclipse.deeplearning4j.safetensors.architecture.Qwen4SafeTensorsBuilder;
import org.eclipse.deeplearning4j.safetensors.architecture.SafeTensorsArchitecture;
import org.eclipse.deeplearning4j.safetensors.architecture.SafeTensorsArchitectureRegistry;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.optimize.GraphOptimizer;
import org.nd4j.autodiff.samediff.serde.SDZSerializer;
import org.nd4j.ggml.architecture.Qwen4Architecture;
import org.nd4j.ggml.convert.ConversionOptions;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.impl.transforms.custom.MlxAffineLinear;
import org.nd4j.linalg.api.ops.impl.transforms.custom.ModelOptFp8Linear;
import org.nd4j.linalg.api.ops.impl.transforms.custom.ModelOptNvfp4Linear;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.indexing.NDArrayIndex;
import org.nd4j.linalg.ops.transforms.Transforms;

import java.util.Arrays;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Random;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertInstanceOf;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertTrue;

@DisplayName("MLX Affine Quantized Linear Op & Qwen4 MLX-4bit SafeTensors Parity")
public class TestMlxAffineLinear {

    @BeforeEach
    void seed() {
        Nd4j.getRandom().setSeed(42);
    }

    private static final class MlxQuantized {
        private final INDArray wPacked;
        private final INDArray scales;
        private final INDArray biases;
        private final INDArray denseRefFp32;

        private MlxQuantized(INDArray wPacked, INDArray scales, INDArray biases, INDArray denseRefFp32) {
            this.wPacked = wPacked;
            this.scales = scales;
            this.biases = biases;
            this.denseRefFp32 = denseRefFp32;
        }

        private INDArray wPacked() { return wPacked; }
        private INDArray scales() { return scales; }
        private INDArray biases() { return biases; }
        private INDArray denseRefFp32() { return denseRefFp32; }
    }

    /**
     * Quantize a 2D [N, K] or 3D [E, N, K] float matrix using MLX's exact affine bit-stream layout
     * ({@code q = round((w - min) / scale)} packed little-endian LSB-first into {@code UINT32}).
     */
    private static MlxQuantized quantizeMlxAffine(INDArray srcFp32, int groupSize, int bits, DataType paramDtype) {
        int rank = srcFp32.rank();
        long outer = rank == 2 ? srcFp32.size(0) : srcFp32.size(0) * srcFp32.size(1);
        int k = (int) srcFp32.size(rank - 1);
        int numGroups = k / groupSize;
        int packedK = (k * bits) / 32;
        int qMax = (1 << bits) - 1;

        float[] src = srcFp32.castTo(DataType.FLOAT).dup('c').data().asFloat();
        int[] packed = new int[(int) (outer * packedK)];
        float[] scales = new float[(int) (outer * numGroups)];
        float[] biases = new float[(int) (outer * numGroups)];
        float[] deq = new float[(int) (outer * k)];

        for (int r = 0; r < outer; r++) {
            int srcRow = r * k;
            int packRow = r * packedK;
            int sbRow = r * numGroups;
            for (int g = 0; g < numGroups; g++) {
                int kBase = g * groupSize;
                float minV = Float.POSITIVE_INFINITY;
                float maxV = Float.NEGATIVE_INFINITY;
                for (int j = 0; j < groupSize; j++) {
                    float v = src[srcRow + kBase + j];
                    if (v < minV) minV = v;
                    if (v > maxV) maxV = v;
                }
                float span = maxV - minV;
                float sc = span > 1e-7f ? span / qMax : 1e-4f;
                float bi = minV;
                // Round scale/bias through paramDtype so reference matches exact stored params
                float scStored = castScalar(sc, paramDtype);
                float biStored = castScalar(bi, paramDtype);
                scales[sbRow + g] = scStored;
                biases[sbRow + g] = biStored;
                for (int j = 0; j < groupSize; j++) {
                    int col = kBase + j;
                    int q = Math.round((src[srcRow + col] - biStored) / (scStored == 0f ? 1e-4f : scStored));
                    q = Math.max(0, Math.min(qMax, q));
                    int bitPos = col * bits;
                    int wordIdx = bitPos >>> 5;
                    int bitOff = bitPos & 31;
                    packed[packRow + wordIdx] |= (q << bitOff);
                    if (bitOff + bits > 32) {
                        packed[packRow + wordIdx + 1] |= (q >>> (32 - bitOff));
                    }
                    deq[srcRow + col] = q * scStored + biStored;
                }
            }
        }

        long[] wShape = rank == 2 ? new long[]{srcFp32.size(0), packedK}
                : new long[]{srcFp32.size(0), srcFp32.size(1), packedK};
        long[] sbShape = rank == 2 ? new long[]{srcFp32.size(0), numGroups}
                : new long[]{srcFp32.size(0), srcFp32.size(1), numGroups};
        long[] dShape = srcFp32.shape();

        INDArray wArr = Nd4j.createUninitialized(DataType.UINT32, wShape, 'c');
        new org.bytedeco.javacpp.IntPointer(wArr.data().pointer()).capacity(packed.length).put(packed);
        Nd4j.getAffinityManager().tagLocation(wArr, org.nd4j.linalg.api.concurrency.AffinityManager.Location.HOST);
        INDArray sArr = Nd4j.create(scales, sbShape, 'c').castTo(paramDtype);
        INDArray bArr = Nd4j.create(biases, sbShape, 'c').castTo(paramDtype);
        INDArray refArr = Nd4j.create(deq, dShape, 'c');
        return new MlxQuantized(wArr, sArr, bArr, refArr);
    }

    private static float castScalar(float v, DataType dt) {
        if (dt == DataType.FLOAT || dt == DataType.DOUBLE) {
            return v;
        }
        INDArray a = Nd4j.scalar(DataType.FLOAT, v).castTo(dt);
        try {
            return a.getFloat(0);
        } finally {
            a.close();
        }
    }

    private static INDArray randMatrix(Random rng, long... shape) {
        long len = 1;
        for (long d : shape) len *= d;
        float[] data = new float[(int) len];
        for (int i = 0; i < data.length; i++) {
            data[i] = (rng.nextFloat() * 2f - 1f) * 0.25f;
        }
        return Nd4j.create(data, shape, 'c');
    }

    private static void assertClose(INDArray expected, INDArray actual, float absTol, String msg) {
        assertArrayEquals(expected.shape(), actual.shape(), msg + " shape mismatch");
        float[] e = expected.castTo(DataType.FLOAT).dup('c').data().asFloat();
        float[] a = actual.castTo(DataType.FLOAT).dup('c').data().asFloat();
        float maxDiff = 0f;
        for (int i = 0; i < e.length; i++) {
            assertTrue(Float.isFinite(a[i]), msg + " non-finite at " + i + ": " + a[i]);
            float diff = Math.abs(e[i] - a[i]);
            if (diff > maxDiff) maxDiff = diff;
        }
        assertTrue(maxDiff <= absTol, msg + " maxDiff=" + maxDiff + " > tol=" + absTol);
    }

    @Test
    @DisplayName("mlx_affine_linear matches reference across all bits {2,3,4,5,6,8} and groupSizes {32,64,128}")
    void testMlxAffineLinearAllBitWidthsAndGroupSizes() {
        Random rng = new Random(1234);
        int[] allBits = {2, 3, 4, 5, 6, 8};
        int[] allGroups = {32, 64, 128};

        for (int groupSize : allGroups) {
            int k = groupSize * 2;
            int n = 19;
            int m = 5;
            INDArray x = randMatrix(rng, m, k);
            INDArray denseW = randMatrix(rng, n, k);
            for (int bits : allBits) {
                MlxQuantized q = quantizeMlxAffine(denseW, groupSize, bits, DataType.FLOAT);
                INDArray expected = x.mmul(q.denseRefFp32().transpose());
                INDArray[] out = Nd4j.exec(new MlxAffineLinear(x, q.wPacked(), q.scales(), q.biases(),
                        groupSize, bits, false));
                assertEquals(DataType.FLOAT, out[0].dataType());
                assertClose(expected, out[0], 1e-4f, "bits=" + bits + " gs=" + groupSize);
            }
        }
    }

    @Test
    @DisplayName("mlx_affine_linear supports FP16, BF16, DOUBLE, mixed scales/biases, floatOutput, and rank 1/2/3")
    void testMlxAffineLinearDtypesMixedScalesAndRanks() {
        Random rng = new Random(5678);
        int groupSize = 64;
        int k = 128;
        int n = 24;
        INDArray denseW = randMatrix(rng, n, k);

        // Mixed: FLOAT activations + BFLOAT16 scales/biases (Qwen4 HC pattern), 4-bit & 5-bit
        for (int bits : new int[]{4, 5, 8}) {
            MlxQuantized qBf16 = quantizeMlxAffine(denseW, groupSize, bits, DataType.BFLOAT16);
            INDArray x3d = randMatrix(rng, 2, 3, k);
            INDArray expected = x3d.reshape(6, k).mmul(qBf16.denseRefFp32().transpose()).reshape(2, 3, n);

            INDArray[] outFp32 = Nd4j.exec(new MlxAffineLinear(
                    x3d, qBf16.wPacked(), qBf16.scales(), qBf16.biases(), groupSize, bits, true));
            assertEquals(DataType.FLOAT, outFp32[0].dataType());
            assertClose(expected, outFp32[0], 2e-4f, "mixed FLOAT/BF16 3D bits=" + bits);

            // BF16 activation with floatOutput=false and floatOutput=true
            INDArray xBf16 = x3d.castTo(DataType.BFLOAT16);
            INDArray expectedBf16In = xBf16.castTo(DataType.FLOAT).reshape(6, k)
                    .mmul(qBf16.denseRefFp32().transpose()).reshape(2, 3, n);
            INDArray[] outBf16 = Nd4j.exec(new MlxAffineLinear(
                    xBf16, qBf16.wPacked(), qBf16.scales(), qBf16.biases(), groupSize, bits, false));
            assertEquals(DataType.BFLOAT16, outBf16[0].dataType());
            assertClose(expectedBf16In, outBf16[0], 5e-2f, "BF16 bits=" + bits);

            INDArray[] outBf16Float = Nd4j.exec(new MlxAffineLinear(
                    xBf16, qBf16.wPacked(), qBf16.scales(), qBf16.biases(), groupSize, bits, true));
            assertEquals(DataType.FLOAT, outBf16Float[0].dataType());
            assertClose(expectedBf16In, outBf16Float[0], 2e-4f, "BF16 floatOut bits=" + bits);
        }

        // HALF + rank 1 + DOUBLE
        MlxQuantized qHalf = quantizeMlxAffine(denseW, groupSize, 4, DataType.HALF);
        INDArray x1d = randMatrix(rng, k).castTo(DataType.HALF);
        INDArray exp1d = x1d.castTo(DataType.FLOAT).reshape(1, k)
                .mmul(qHalf.denseRefFp32().transpose()).reshape(n);
        INDArray[] out1d = Nd4j.exec(new MlxAffineLinear(
                x1d, qHalf.wPacked(), qHalf.scales(), qHalf.biases(), groupSize, 4, false));
        assertEquals(DataType.HALF, out1d[0].dataType());
        assertClose(exp1d, out1d[0], 2e-2f, "HALF rank-1");

        MlxQuantized qDouble = quantizeMlxAffine(denseW, groupSize, 4, DataType.DOUBLE);
        INDArray xDouble = randMatrix(rng, 3, k).castTo(DataType.DOUBLE);
        INDArray expDouble = xDouble.mmul(qDouble.denseRefFp32().castTo(DataType.DOUBLE).transpose());
        INDArray[] outDouble = Nd4j.exec(new MlxAffineLinear(
                xDouble, qDouble.wPacked(), qDouble.scales(), qDouble.biases(), groupSize, 4, false));
        assertEquals(DataType.DOUBLE, outDouble[0].dataType());
        assertClose(expDouble, outDouble[0], 1e-6f, "DOUBLE 4-bit");
    }

    @Test
    @DisplayName("mlx_affine_linear handles F-order, offset subviews, and K=0 empty reduction")
    void testMlxAffineLinearViewsAndEmptyK() {
        Random rng = new Random(9101);
        int groupSize = 32;
        int k = 64;
        int n = 12;
        INDArray xFull = randMatrix(rng, 6, k + 8);
        INDArray xView = xFull.get(NDArrayIndex.interval(1, 5), NDArrayIndex.interval(4, 4 + k)); // non-contiguous view
        INDArray wSrc = randMatrix(rng, n, k);
        MlxQuantized q = quantizeMlxAffine(wSrc, groupSize, 5, DataType.FLOAT);

        // F-order copies of w, scales, biases
        INDArray wF = q.wPacked().dup('f');
        INDArray sF = q.scales().dup('f');
        INDArray bF = q.biases().dup('f');

        INDArray expected = xView.dup('c').mmul(q.denseRefFp32().transpose());
        INDArray[] out = Nd4j.exec(new MlxAffineLinear(xView, wF, sF, bF, groupSize, 5, false));
        assertClose(expected, out[0], 1e-4f, "view + F-order 5-bit");

        // K = 0 empty reduction -> zero-filled output [2, 4]
        INDArray xEmpty = Nd4j.create(DataType.FLOAT, 2, 0);
        INDArray wEmpty = Nd4j.create(DataType.UINT32, 4, 0);
        INDArray sEmpty = Nd4j.create(DataType.FLOAT, 4, 0);
        INDArray bEmpty = Nd4j.create(DataType.FLOAT, 4, 0);
        INDArray[] outEmpty = Nd4j.exec(new MlxAffineLinear(xEmpty, wEmpty, sEmpty, bEmpty, 32, 4, false));
        assertArrayEquals(new long[]{2, 4}, outEmpty[0].shape());
        assertEquals(0.0, Transforms.abs(outEmpty[0]).sumNumber().doubleValue(), 0.0);
    }

    @Test
    @DisplayName("Qwen4SafeTensorsBuilder loads MLX-4bit checkpoint (language_model.model., switch_mlp 4/5-bit, PLE shards) with exact parity")
    void testQwen4Mlx4BitMoeSafeTensorsEndToEndParity() throws Exception {
        Random rng = new Random(2026);
        int D = 64, hc = 2, hcD = hc * D, lo = 32, moeInter = 64, sharedInter = 64, numExperts = 3;
        int groupSize = 32;

        Map<String, Object> textCfg = new HashMap<>();
        textCfg.put("model_type", "qwen4_moe_text");
        textCfg.put("dtype", "float32");
        textCfg.put("num_hidden_layers", 2);
        textCfg.put("hidden_size", D);
        textCfg.put("num_attention_heads", 4);
        textCfg.put("num_key_value_heads", 2);
        textCfg.put("head_dim", 32);
        textCfg.put("vocab_size", 64);
        textCfg.put("max_position_embeddings", 64);
        textCfg.put("rms_norm_eps", 1e-6);
        textCfg.put("layer_types", List.of("linear_attention", "full_attention"));
        textCfg.put("hc_count", hc);
        textCfg.put("hc_lowrank", lo);
        textCfg.put("linear_num_key_heads", 2);
        textCfg.put("linear_num_value_heads", 4);
        textCfg.put("linear_key_head_dim", 16);
        textCfg.put("linear_value_head_dim", 16);
        textCfg.put("output_gate_type", "sigmoid");
        textCfg.put("indexer_n_heads", 2);
        textCfg.put("indexer_kv_heads", 1);
        textCfg.put("indexer_head_dim", 16);
        textCfg.put("indexer_budget", 8);
        textCfg.put("indexer_compress_ratio", 2);
        textCfg.put("num_experts", numExperts);
        textCfg.put("num_experts_per_tok", 2);
        textCfg.put("moe_intermediate_size", moeInter);
        textCfg.put("shared_expert_intermediate_size", sharedInter);
        textCfg.put("ple_layer_ids", List.of(1)); // 1-indexed -> layer 0
        textCfg.put("ple_embed_dim", 64);
        textCfg.put("ple_conv_kernel_size", 4);
        textCfg.put("ngram_size", 3);
        textCfg.put("heads_per_ngram", 2); // totalHeads = 4, headDim = 16? Wait: use headDim=32, ple_embed_dim=128
        textCfg.put("ple_embed_dim", 128);
        textCfg.put("eos_token_id", 0);
        textCfg.put("rope_parameters", Map.of(
                "rope_theta", 10_000_000.0,
                "partial_rotary_factor", 0.5,
                "mrope_section", List.of(4, 2, 2)
        ));

        Map<String, Object> rootCfg = new HashMap<>();
        rootCfg.put("architectures", List.of("Qwen4MoeForConditionalGeneration"));
        rootCfg.put("model_type", "qwen4_moe");
        rootCfg.put("text_config", textCfg);
        rootCfg.put("quantization", Map.of("group_size", groupSize, "bits", 4, "mode", "affine"));

        SafeTensorsArchitecture arch = SafeTensorsArchitectureRegistry.detect(rootCfg);
        assertInstanceOf(Qwen4SafeTensorsBuilder.class, arch);
        assertFalse(arch.shouldLoadTensor("vision_tower.blocks.0.attn.qkv.weight", rootCfg),
                "MLX vision_tower weights must be skipped");
        assertTrue(arch.shouldLoadTensor("language_model.model.embed_tokens.weight", rootCfg));

        Map<String, INDArray> mlxHf = new LinkedHashMap<>();
        Map<String, INDArray> denseHf = new LinkedHashMap<>();
        String p = "language_model.model.";

        // Helper to insert MLX-affine quantized tensor into mlxHf and its exact dequantized FP32 counterpart into denseHf
        java.util.function.BiConsumer<String, MlxQuantized> putPair = (base, q) -> {
            mlxHf.put(base + ".weight", q.wPacked());
            mlxHf.put(base + ".scales", q.scales());
            mlxHf.put(base + ".biases", q.biases());
            denseHf.put(base + ".weight", q.denseRefFp32());
        };
        java.util.function.BiConsumer<String, INDArray> putRaw = (key, arr) -> {
            mlxHf.put(key, arr.dup());
            denseHf.put(key, arr.dup());
        };

        putPair.accept(p + "embed_tokens", quantizeMlxAffine(randMatrix(rng, 64, D), groupSize, 8, DataType.FLOAT));
        putPair.accept("language_model.lm_head", quantizeMlxAffine(randMatrix(rng, 64, D), groupSize, 8, DataType.FLOAT));
        putRaw.accept(p + "hyper_connection_mixer.hc_norm.weight", Nd4j.zeros(DataType.FLOAT, hcD));
        putPair.accept(p + "hyper_connection_mixer.input_mix_weight_down",
                quantizeMlxAffine(randMatrix(rng, lo, hcD), groupSize, 8, DataType.FLOAT));
        putPair.accept(p + "hyper_connection_mixer.input_mix_weight_up",
                quantizeMlxAffine(randMatrix(rng, hcD, lo), groupSize, 8, DataType.FLOAT));

        // Sharded affine PLE table using MLX plural `ngram_embedding.shards.<p>` layout (2 shards of 16x32)
        putPair.accept(p + "layers.0.ple.ple_embedding.ngram_embedding.shards.0",
                quantizeMlxAffine(randMatrix(rng, 16, 32), groupSize, 4, DataType.FLOAT));
        putPair.accept(p + "layers.0.ple.ple_embedding.ngram_embedding.shards.1",
                quantizeMlxAffine(randMatrix(rng, 16, 32), groupSize, 4, DataType.FLOAT));
        putPair.accept(p + "layers.0.ple.key_proj",
                quantizeMlxAffine(randMatrix(rng, hcD, 128), groupSize, 8, DataType.FLOAT));
        putPair.accept(p + "layers.0.ple.value_proj",
                quantizeMlxAffine(randMatrix(rng, D, 128), groupSize, 8, DataType.FLOAT));
        putRaw.accept(p + "layers.0.ple.norm_key.weight", Nd4j.zeros(DataType.FLOAT, hcD));
        putRaw.accept(p + "layers.0.ple.norm_query.weight", Nd4j.zeros(DataType.FLOAT, hcD));
        putRaw.accept(p + "layers.0.ple.norm_conv.weight", Nd4j.zeros(DataType.FLOAT, hcD));
        putRaw.accept(p + "layers.0.ple.conv1d.weight", randMatrix(rng, hcD, 1, 4));

        for (int i = 0; i < 2; i++) {
            String lp = p + "layers." + i + ".";
            putRaw.accept(lp + "attn_hyper_connection.hc_norm.weight", Nd4j.zeros(DataType.FLOAT, hcD));
            putPair.accept(lp + "attn_hyper_connection.input_mix_weight_down",
                    quantizeMlxAffine(randMatrix(rng, lo, hcD), groupSize, 8, DataType.FLOAT));
            putPair.accept(lp + "attn_hyper_connection.input_mix_weight_up",
                    quantizeMlxAffine(randMatrix(rng, hcD, lo), groupSize, 8, DataType.FLOAT));
            putPair.accept(lp + "attn_hyper_connection.block_inject_weight",
                    quantizeMlxAffine(randMatrix(rng, hc, hcD), groupSize, 8, DataType.FLOAT));
            putRaw.accept(lp + "mlp_hyper_connection.hc_norm.weight", Nd4j.zeros(DataType.FLOAT, hcD));
            putPair.accept(lp + "mlp_hyper_connection.input_mix_weight_down",
                    quantizeMlxAffine(randMatrix(rng, lo, hcD), groupSize, 8, DataType.FLOAT));
            putPair.accept(lp + "mlp_hyper_connection.input_mix_weight_up",
                    quantizeMlxAffine(randMatrix(rng, hcD, lo), groupSize, 8, DataType.FLOAT));
            putPair.accept(lp + "mlp_hyper_connection.block_inject_weight",
                    quantizeMlxAffine(randMatrix(rng, hc, hcD), groupSize, 8, DataType.FLOAT));

            // Routed MoE with MLX switch_mlp (4-bit gate/up, 5-bit down — exact Unsloth Qwen4-35B-A3B-MLX-4bit recipe!)
            putRaw.accept(lp + "mlp.gate.weight", randMatrix(rng, numExperts, D));
            putPair.accept(lp + "mlp.switch_mlp.gate_proj",
                    quantizeMlxAffine(randMatrix(rng, numExperts, moeInter, D), groupSize, 4, DataType.FLOAT));
            putPair.accept(lp + "mlp.switch_mlp.up_proj",
                    quantizeMlxAffine(randMatrix(rng, numExperts, moeInter, D), groupSize, 4, DataType.FLOAT));
            putPair.accept(lp + "mlp.switch_mlp.down_proj",
                    quantizeMlxAffine(randMatrix(rng, numExperts, D, moeInter), groupSize, 5, DataType.FLOAT));

            // Shared expert (8-bit affine)
            putPair.accept(lp + "mlp.shared_expert.gate_proj",
                    quantizeMlxAffine(randMatrix(rng, sharedInter, D), groupSize, 8, DataType.FLOAT));
            putPair.accept(lp + "mlp.shared_expert.up_proj",
                    quantizeMlxAffine(randMatrix(rng, sharedInter, D), groupSize, 8, DataType.FLOAT));
            putPair.accept(lp + "mlp.shared_expert.down_proj",
                    quantizeMlxAffine(randMatrix(rng, D, sharedInter), groupSize, 8, DataType.FLOAT));
            putPair.accept(lp + "mlp.shared_expert_gate",
                    quantizeMlxAffine(randMatrix(rng, 1, D), groupSize, 8, DataType.FLOAT));
        }

        // Layer 0: GDN linear attention (8-bit affine projections)
        String l0 = p + "layers.0.linear_attn.";
        int qkDim = 2 * 16, vDim = 4 * 16, qkvDim = 2 * qkDim + vDim;
        putPair.accept(l0 + "in_proj_qkv", quantizeMlxAffine(randMatrix(rng, qkvDim, D), groupSize, 8, DataType.FLOAT));
        putPair.accept(l0 + "in_proj_z", quantizeMlxAffine(randMatrix(rng, vDim, D), groupSize, 8, DataType.FLOAT));
        putPair.accept(l0 + "in_proj_b", quantizeMlxAffine(randMatrix(rng, 4, D), groupSize, 8, DataType.FLOAT));
        putPair.accept(l0 + "in_proj_a", quantizeMlxAffine(randMatrix(rng, 4, D), groupSize, 8, DataType.FLOAT));
        putPair.accept(l0 + "out_proj", quantizeMlxAffine(randMatrix(rng, D, vDim), groupSize, 8, DataType.FLOAT));
        putRaw.accept(l0 + "conv1d.weight", randMatrix(rng, qkvDim, 1, 4));
        putRaw.accept(l0 + "A_log", Nd4j.zeros(DataType.FLOAT, 4));
        putRaw.accept(l0 + "dt_bias", Nd4j.zeros(DataType.FLOAT, 4));
        putRaw.accept(l0 + "norm.weight", Nd4j.ones(DataType.FLOAT, 16));

        // Layer 1: Full / QSA attention with affine fused index_qk_proj (split along N!)
        String l1 = p + "layers.1.self_attn.";
        putPair.accept(l1 + "q_proj", quantizeMlxAffine(randMatrix(rng, 2 * 4 * 32, D), groupSize, 8, DataType.FLOAT));
        putPair.accept(l1 + "k_proj", quantizeMlxAffine(randMatrix(rng, 2 * 32, D), groupSize, 8, DataType.FLOAT));
        putPair.accept(l1 + "v_proj", quantizeMlxAffine(randMatrix(rng, 2 * 32, D), groupSize, 8, DataType.FLOAT));
        putPair.accept(l1 + "o_proj", quantizeMlxAffine(randMatrix(rng, D, 4 * 32), groupSize, 8, DataType.FLOAT));
        putRaw.accept(l1 + "q_norm.weight", Nd4j.zeros(DataType.FLOAT, 32));
        putRaw.accept(l1 + "k_norm.weight", Nd4j.zeros(DataType.FLOAT, 32));
        putPair.accept(l1 + "indexer.index_qk_proj",
                quantizeMlxAffine(randMatrix(rng, 3 * 16, D), groupSize, 4, DataType.FLOAT));
        putRaw.accept(l1 + "indexer.q_layernorm.weight", Nd4j.zeros(DataType.FLOAT, 16));
        putRaw.accept(l1 + "indexer.k_layernorm.weight", Nd4j.zeros(DataType.FLOAT, 16));

        Qwen4SafeTensorsBuilder builder = new Qwen4SafeTensorsBuilder();
        ConversionOptions opts = ConversionOptions.forInference();
        opts.setTargetDataType(DataType.FLOAT);
        SameDiff sdMlx = builder.buildGraph(mlxHf, rootCfg, opts);
        SameDiff sdDense = builder.buildGraph(denseHf, rootCfg, opts);
        assertNotNull(sdMlx);
        assertNotNull(sdDense);

        // Verify graph kept linear & MoE expert weights natively packed UINT32 via MlxAffineLinear!
        long mlxOpCount = Arrays.stream(sdMlx.ops())
                .filter(op -> "mlx_affine_linear".equals(op.opName()))
                .count();
        assertTrue(mlxOpCount >= 30, "Expected packed mlx_affine_linear ops across trunk + MoE, got " + mlxOpCount);
        SDVariable expert0Gate = sdMlx.getVariable("model.layers.0.mlp.experts.0.gate_proj.weight");
        assertNotNull(expert0Gate);
        assertEquals(DataType.UINT32, expert0Gate.dataType(),
                "MoE switch_mlp expert weights must stay packed UINT32, not expanded to dense float");

        Map<String, INDArray> feed = new HashMap<>();
        feed.put("input_ids", Nd4j.createFromArray(new long[][]{{1, 2, 3, 4}}));
        feed.put("position_offset", Nd4j.scalar(DataType.INT64, 0L));
        feed.put("cache_position", Nd4j.scalar(DataType.INT64, 0L));
        feed.put("actual_sequence_length", Nd4j.scalar(DataType.INT64, 4L));
        feed.put("_causal_mask", DecoderInputBuilder.buildInGraphCausalMask(4, 4, DataType.FLOAT));
        feed.put(Qwen4Architecture.PLE_NGRAM_IDS_INPUT, Nd4j.zeros(DataType.INT64, 1, 4, 4));
        feed.put("past_gdn_state.0", Nd4j.zeros(DataType.FLOAT, 1, 4, 16, 16));
        feed.put("past_conv_state.0", Nd4j.zeros(DataType.FLOAT, 1, qkvDim, 3));
        feed.put(Qwen4Architecture.PLE_CONV_STATE_PREFIX + 0, Nd4j.zeros(DataType.FLOAT, 1, hcD, 9));
        feed.put("past_key_values.1.key", Nd4j.zeros(DataType.FLOAT, 1, 4, 2, 32));
        feed.put("past_key_values.1.value", Nd4j.zeros(DataType.FLOAT, 1, 4, 2, 32));
        feed.put(Qwen4Architecture.QSA_K_CACHE_PREFIX + 1, Nd4j.zeros(DataType.FLOAT, 1, 4, 16));

        INDArray mlxLogits = sdMlx.outputSingle(feed, "lm_logits_last");
        INDArray denseLogits = sdDense.outputSingle(feed, "lm_logits_last");
        assertArrayEquals(new long[]{1, 1, 64}, mlxLogits.shape());
        assertClose(denseLogits, mlxLogits, 1e-3f, "Qwen4 MLX-4bit MoE end-to-end logits parity");

        // Packed MLX graphs must be guarded by GraphOptimizer (no dup() round-trip) and
        // validate cleanly via lightweight SDZSerializer.validateArchive().
        assertEquals(1, new MlxAffineLinear().getNumOutputs());
        assertEquals(1, new ModelOptFp8Linear().getNumOutputs());
        assertEquals(1, new ModelOptNvfp4Linear().getNumOutputs());
        SameDiff optimized = GraphOptimizer.optimize(sdMlx, sdMlx.outputs());
        assertTrue(optimized == sdMlx,
                "GraphOptimizer must return mlx_affine_linear graph unoptimized without dup()");

        java.nio.file.Path tmpSdz = java.nio.file.Files.createTempFile("qwen4-mlx-validate-", ".sdz");
        try {
            SDZSerializer.save(sdMlx, tmpSdz.toFile(), false, Map.of("source_format", "safetensors"));
            int validatedOps = SDZSerializer.validateArchive(tmpSdz.toFile());
            assertEquals(sdMlx.ops().length, validatedOps,
                    "SDZSerializer.validateArchive must match saved graph op count");
        } finally {
            java.nio.file.Files.deleteIfExists(tmpSdz);
        }

        // Owned build with releaseConsumedWeights=true must close superseded 3D MoE stacks & raw
        // quantized embeddings while preserving exact logits parity.
        INDArray rawEmbed = mlxHf.get(p + "embed_tokens.weight");
        INDArray rawExpertGateStack = mlxHf.get(p + "layers.0.mlp.switch_mlp.gate_proj.weight");
        ConversionOptions ownedOpts = ConversionOptions.forInference();
        ownedOpts.setTargetDataType(DataType.FLOAT);
        ownedOpts.setReleaseConsumedWeights(true);
        SameDiff sdOwned = builder.buildGraph(mlxHf, rootCfg, ownedOpts);
        try {
            assertTrue(rawEmbed.wasClosed(), "Raw MLX embed_tokens must be closed when releaseConsumedWeights=true");
            assertTrue(rawExpertGateStack.wasClosed(),
                    "Raw 3D MoE gate stack must be closed after per-expert slicing when releaseConsumedWeights=true");
            INDArray ownedLogits = sdOwned.outputSingle(feed, "lm_logits_last");
            assertClose(denseLogits, ownedLogits, 1e-3f, "Qwen4 MLX-4bit MoE owned-weights logits parity");
        } finally {
            sdOwned.close();
        }
    }
}
