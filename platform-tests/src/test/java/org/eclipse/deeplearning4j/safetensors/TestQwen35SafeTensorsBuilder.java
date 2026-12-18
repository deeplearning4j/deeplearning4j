/* SPDX-License-Identifier: Apache-2.0 */
package org.eclipse.deeplearning4j.safetensors;

import org.eclipse.deeplearning4j.llm.generation.DecoderInputBuilder;
import org.eclipse.deeplearning4j.safetensors.architecture.Qwen35SafeTensorsBuilder;
import org.eclipse.deeplearning4j.safetensors.architecture.SafeTensorsArchitecture;
import org.eclipse.deeplearning4j.safetensors.architecture.SafeTensorsArchitectureRegistry;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.optimize.GraphOptimizer;
import org.nd4j.autodiff.samediff.serde.SDZSerializer;
import org.nd4j.ggml.convert.ConversionOptions;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;

import java.nio.file.Files;
import java.nio.file.Path;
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
import static org.junit.jupiter.api.Assertions.assertSame;
import static org.junit.jupiter.api.Assertions.assertTrue;

@DisplayName("Qwen3.5 SafeTensors Builder (compressed-tensors NVFP4+FP8 & ModelOpt Parity)")
public class TestQwen35SafeTensorsBuilder {

    private static INDArray randMatrix(Random rng, long... shape) {
        long len = 1;
        for (long d : shape) len *= d;
        float[] data = new float[(int) len];
        for (int i = 0; i < data.length; i++) {
            data[i] = (rng.nextFloat() * 2f - 1f) * 0.25f;
        }
        return Nd4j.create(data, shape, 'c');
    }

    private static final class Fp8ChannelQuant {
        final INDArray weightFp8;
        final INDArray scaleCol;
        final INDArray dequantRef;

        Fp8ChannelQuant(INDArray weightFp8, INDArray scaleCol, INDArray dequantRef) {
            this.weightFp8 = weightFp8;
            this.scaleCol = scaleCol;
            this.dequantRef = dequantRef;
        }
    }

    private static Fp8ChannelQuant quantizePerChannelFp8(INDArray denseFp32) {
        long n = denseFp32.size(0);
        long k = denseFp32.size(1);
        float[] src = denseFp32.castTo(DataType.FLOAT).dup('c').data().asFloat();
        float[] scales = new float[(int) n];
        float[] scaled = new float[(int) (n * k)];
        for (int r = 0; r < n; r++) {
            float amax = 1e-6f;
            int base = (int) (r * k);
            for (int c = 0; c < k; c++) {
                amax = Math.max(amax, Math.abs(src[base + c]));
            }
            float sc = amax / 448.0f;
            scales[r] = sc;
            for (int c = 0; c < k; c++) {
                scaled[base + c] = src[base + c] / sc;
            }
        }
        INDArray wFp8 = Nd4j.create(scaled, new long[]{n, k}, 'c').castTo(DataType.FLOAT8);
        INDArray sCol = Nd4j.create(scales, new long[]{n, 1}, 'c');
        INDArray ref = wFp8.castTo(DataType.FLOAT).mul(sCol);
        return new Fp8ChannelQuant(wFp8, sCol, ref);
    }

    private static INDArray dequantizeNvfp4Ref(ModelOptNvfp4Quantizer.Quantized q, long n, long k) {
        double[] mag = {0, 0.5, 1, 1.5, 2, 3, 4, 6};
        byte[] packed = new byte[(int) (n * (k / 2))];
        new org.bytedeco.javacpp.BytePointer(q.packed.data().pointer()).capacity(packed.length).get(packed);
        float[] bScales = q.blockScales.castTo(DataType.FLOAT).dup('c').data().asFloat();
        float gScale = q.globalScale.getFloat(0);
        float[] out = new float[(int) (n * k)];
        int blocksPerRow = (int) (k / 16);
        for (int r = 0; r < n; r++) {
            for (int c = 0; c < k; c++) {
                int byteVal = packed[(int) (r * (k / 2) + (c / 2))] & 0xFF;
                int code = (c & 1) == 0 ? (byteVal & 0x0F) : ((byteVal >>> 4) & 0x0F);
                double val = (code >= 8 ? -1.0 : 1.0) * mag[code & 7];
                float bs = bScales[r * blocksPerRow + (c / 16)];
                out[(int) (r * k + c)] = (float) (val * bs * gScale);
            }
        }
        return Nd4j.create(out, new long[]{n, k}, 'c');
    }

    private static void assertClose(INDArray expected, INDArray actual, float absTol, String msg) {
        assertArrayEquals(expected.shape(), actual.shape(), msg + " shape mismatch");
        float[] e = expected.castTo(DataType.FLOAT).dup('c').data().asFloat();
        float[] a = actual.castTo(DataType.FLOAT).dup('c').data().asFloat();
        float maxDiff = 0f;
        for (int i = 0; i < e.length; i++) {
            assertTrue(Float.isFinite(a[i]), msg + " non-finite at " + i + ": " + a[i]);
            maxDiff = Math.max(maxDiff, Math.abs(e[i] - a[i]));
        }
        assertTrue(maxDiff <= absTol, msg + " maxDiff=" + maxDiff + " > tol=" + absTol);
    }

    @Test
    @DisplayName("Qwen3_5ForConditionalGeneration compressed-tensors NVFP4 + per-channel FP8 matches dense reference")
    void testQwen35CompressedTensorsNvfp4AndPerChannelFp8Parity() throws Exception {
        Random rng = new Random(20261218);
        int vocab = 64;
        int d = 64;
        int inter = 96;
        int heads = 4;
        int kvHeads = 2;
        int headDim = 32;
        int gdnKeyHeads = 2;
        int gdnValHeads = 4;
        int gdnHeadDim = 16;
        int convKernel = 4;
        int qkvDim = 2 * gdnKeyHeads * gdnHeadDim + gdnValHeads * gdnHeadDim;
        int vDim = gdnValHeads * gdnHeadDim;

        Map<String, Object> ropeParams = new LinkedHashMap<>();
        ropeParams.put("rope_type", "default");
        ropeParams.put("rope_theta", 10_000_000.0);
        ropeParams.put("partial_rotary_factor", 0.25);

        Map<String, Object> textCfg = new LinkedHashMap<>();
        textCfg.put("model_type", "qwen3_5_text");
        textCfg.put("dtype", "bfloat16");
        textCfg.put("vocab_size", vocab);
        textCfg.put("hidden_size", d);
        textCfg.put("intermediate_size", inter);
        textCfg.put("num_hidden_layers", 2);
        textCfg.put("num_attention_heads", heads);
        textCfg.put("num_key_value_heads", kvHeads);
        textCfg.put("head_dim", headDim);
        textCfg.put("max_position_embeddings", 2048);
        textCfg.put("rms_norm_eps", 1e-6);
        textCfg.put("full_attention_interval", 2);
        textCfg.put("layer_types", List.of("linear_attention", "full_attention"));
        textCfg.put("linear_num_key_heads", gdnKeyHeads);
        textCfg.put("linear_num_value_heads", gdnValHeads);
        textCfg.put("linear_key_head_dim", gdnHeadDim);
        textCfg.put("linear_value_head_dim", gdnHeadDim);
        textCfg.put("linear_conv_kernel_dim", convKernel);
        textCfg.put("rope_parameters", ropeParams);
        textCfg.put("mtp_num_hidden_layers", 0);

        Map<String, Object> rootCfg = new LinkedHashMap<>();
        rootCfg.put("model_type", "qwen3_5");
        rootCfg.put("architectures", List.of("Qwen3_5ForConditionalGeneration"));
        rootCfg.put("text_config", textCfg);

        SafeTensorsArchitecture arch = SafeTensorsArchitectureRegistry.detect(rootCfg);
        assertInstanceOf(Qwen35SafeTensorsBuilder.class, arch);
        assertFalse(arch.shouldLoadTensor("model.visual.blocks.0.attn.qkv.weight", rootCfg));
        assertFalse(arch.shouldLoadTensor("model.language_model.layers.0.mlp.gate_proj.input_global_scale", rootCfg));
        assertFalse(arch.shouldLoadTensor("model.language_model.layers.1.self_attn.k_scale", rootCfg));
        assertTrue(arch.shouldLoadTensor("model.language_model.layers.0.mlp.gate_proj.weight_packed", rootCfg));

        Map<String, INDArray> quantHf = new LinkedHashMap<>();
        Map<String, INDArray> denseHf = new LinkedHashMap<>();
        String p = "model.language_model.";

        java.util.function.BiConsumer<String, INDArray> putRaw = (key, arr) -> {
            quantHf.put(key, arr.dup());
            denseHf.put(key, arr.dup());
        };
        java.util.function.BiConsumer<String, INDArray> putCtNvfp4 = (base, denseW) -> {
            ModelOptNvfp4Quantizer.Quantized q = ModelOptNvfp4Quantizer.quantize(denseW);
            quantHf.put(base + ".weight_packed", q.packed);
            quantHf.put(base + ".weight_scale", q.blockScales);
            // compressed-tensors stores weight_global_scale as a DIVISOR (1 / scale)!
            quantHf.put(base + ".weight_global_scale", Nd4j.scalar(DataType.FLOAT, 1.0f / q.globalScale.getFloat(0)));
            denseHf.put(base + ".weight", dequantizeNvfp4Ref(q, denseW.size(0), denseW.size(1)));
        };
        java.util.function.BiConsumer<String, INDArray> putCtFp8 = (base, denseW) -> {
            Fp8ChannelQuant q = quantizePerChannelFp8(denseW);
            quantHf.put(base + ".weight", q.weightFp8);
            quantHf.put(base + ".weight_scale", q.scaleCol);
            denseHf.put(base + ".weight", q.dequantRef);
        };

        putRaw.accept(p + "embed_tokens.weight", randMatrix(rng, vocab, d));
        putCtFp8.accept("lm_head", randMatrix(rng, vocab, d));
        putRaw.accept(p + "norm.weight", Nd4j.zeros(DataType.FLOAT, d));

        // Layer 0: GDN linear attention (FP8 channel projections) + compressed-tensors NVFP4 MLP
        String l0 = p + "layers.0.";
        putRaw.accept(l0 + "input_layernorm.weight", Nd4j.zeros(DataType.FLOAT, d));
        putRaw.accept(l0 + "post_attention_layernorm.weight", Nd4j.zeros(DataType.FLOAT, d));
        putCtFp8.accept(l0 + "linear_attn.in_proj_qkv", randMatrix(rng, qkvDim, d));
        putCtFp8.accept(l0 + "linear_attn.in_proj_z", randMatrix(rng, vDim, d));
        putCtFp8.accept(l0 + "linear_attn.out_proj", randMatrix(rng, d, vDim));
        putRaw.accept(l0 + "linear_attn.in_proj_a.weight", randMatrix(rng, gdnValHeads, d));
        putRaw.accept(l0 + "linear_attn.in_proj_b.weight", randMatrix(rng, gdnValHeads, d));
        putRaw.accept(l0 + "linear_attn.conv1d.weight", randMatrix(rng, qkvDim, 1, convKernel));
        putRaw.accept(l0 + "linear_attn.A_log", Nd4j.zeros(DataType.FLOAT, gdnValHeads));
        putRaw.accept(l0 + "linear_attn.dt_bias", Nd4j.zeros(DataType.FLOAT, gdnValHeads));
        putRaw.accept(l0 + "linear_attn.norm.weight", Nd4j.ones(DataType.FLOAT, gdnHeadDim));
        putCtNvfp4.accept(l0 + "mlp.gate_proj", randMatrix(rng, inter, d));
        putCtNvfp4.accept(l0 + "mlp.up_proj", randMatrix(rng, inter, d));
        putCtNvfp4.accept(l0 + "mlp.down_proj", randMatrix(rng, d, inter));

        // Layer 1: Full attention (FP8 channel projections) + compressed-tensors NVFP4 MLP
        String l1 = p + "layers.1.";
        putRaw.accept(l1 + "input_layernorm.weight", Nd4j.zeros(DataType.FLOAT, d));
        putRaw.accept(l1 + "post_attention_layernorm.weight", Nd4j.zeros(DataType.FLOAT, d));
        putCtFp8.accept(l1 + "self_attn.q_proj", randMatrix(rng, 2 * heads * headDim, d));
        putCtFp8.accept(l1 + "self_attn.k_proj", randMatrix(rng, kvHeads * headDim, d));
        putCtFp8.accept(l1 + "self_attn.v_proj", randMatrix(rng, kvHeads * headDim, d));
        putCtFp8.accept(l1 + "self_attn.o_proj", randMatrix(rng, d, heads * headDim));
        putRaw.accept(l1 + "self_attn.q_norm.weight", Nd4j.zeros(DataType.FLOAT, headDim));
        putRaw.accept(l1 + "self_attn.k_norm.weight", Nd4j.zeros(DataType.FLOAT, headDim));
        putCtNvfp4.accept(l1 + "mlp.gate_proj", randMatrix(rng, inter, d));
        putCtNvfp4.accept(l1 + "mlp.up_proj", randMatrix(rng, inter, d));
        putCtNvfp4.accept(l1 + "mlp.down_proj", randMatrix(rng, d, inter));

        Qwen35SafeTensorsBuilder builder = new Qwen35SafeTensorsBuilder();
        ConversionOptions opts = ConversionOptions.forInference();
        opts.setTargetDataType(DataType.FLOAT);
        SameDiff sdQuant = builder.buildGraph(quantHf, rootCfg, opts);
        SameDiff sdDense = builder.buildGraph(denseHf, rootCfg, opts);
        try {
            assertNotNull(sdQuant);
            assertNotNull(sdDense);
            long nvfp4Ops = Arrays.stream(sdQuant.ops())
                    .filter(op -> "modelopt_nvfp4_linear".equals(op.opName()))
                    .count();
            assertEquals(6, nvfp4Ops, "Expected 6 native modelopt_nvfp4_linear ops across 2 MLP layers");

            // GraphOptimizer must guard modelopt_nvfp4_linear graphs (no dup() round-trip).
            assertSame(sdQuant, GraphOptimizer.optimize(sdQuant, sdQuant.outputs()));

            // Save + lightweight validateArchive must succeed and match op count.
            Path tmpSdz = Files.createTempFile("qwen35-nvfp4-validate-", ".sdz");
            try {
                SDZSerializer.save(sdQuant, tmpSdz.toFile(), false, Map.of("source_format", "safetensors"));
                assertEquals(sdQuant.ops().length, SDZSerializer.validateArchive(tmpSdz.toFile()));
            } finally {
                Files.deleteIfExists(tmpSdz);
            }

            java.util.function.Supplier<Map<String, INDArray>> makeFeed = () -> {
                Map<String, INDArray> feed = new HashMap<>();
                feed.put("input_ids", Nd4j.createFromArray(new long[][]{{1, 2, 3, 4}}));
                feed.put("position_offset", Nd4j.scalar(DataType.INT64, 0L));
                feed.put("cache_position", Nd4j.scalar(DataType.INT64, 0L));
                feed.put("actual_sequence_length", Nd4j.scalar(DataType.INT64, 4L));
                feed.put("_causal_mask", DecoderInputBuilder.buildInGraphCausalMask(4, 4, DataType.FLOAT));
                feed.put("past_gdn_state.0", Nd4j.zeros(DataType.FLOAT, 1, gdnValHeads, gdnHeadDim, gdnHeadDim));
                feed.put("past_conv_state.0", Nd4j.zeros(DataType.FLOAT, 1, qkvDim, convKernel - 1));
                feed.put("past_key_values.1.key", Nd4j.zeros(DataType.FLOAT, 1, 4, kvHeads, headDim));
                feed.put("past_key_values.1.value", Nd4j.zeros(DataType.FLOAT, 1, 4, kvHeads, headDim));
                if (sdQuant.hasVariable("recurrent_state_commit")) {
                    feed.put("recurrent_state_commit", Nd4j.scalar(DataType.INT64, 4L));
                }
                return feed;
            };

            INDArray quantLogits = sdQuant.outputSingle(makeFeed.get(), "lm_logits_last");
            INDArray denseLogits = sdDense.outputSingle(makeFeed.get(), "lm_logits_last");
            assertArrayEquals(new long[]{1, 1, vocab}, quantLogits.shape());
            assertClose(denseLogits, quantLogits, 1e-3f,
                    "Qwen3.5 compressed-tensors NVFP4 + per-channel FP8 logits parity");
        } finally {
            sdQuant.close();
            sdDense.close();
        }
    }
}
