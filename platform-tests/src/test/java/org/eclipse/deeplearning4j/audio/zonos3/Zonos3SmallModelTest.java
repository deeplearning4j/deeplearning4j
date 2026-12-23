/*
 *  ******************************************************************************
 *  *
 *  * This program and the accompanying materials are made available under the
 *  * terms of the Apache License, Version 2.0 which is available at
 *  * https://www.apache.org/licenses/LICENSE-2.0.
 *  *
 *  * See the NOTICE file distributed with this work for additional
 *  * information regarding copyright ownership.
 *  * SPDX-License-Identifier: Apache-2.0
 *  ******************************************************************************
 */

package org.eclipse.deeplearning4j.audio.zonos3;

import org.eclipse.deeplearning4j.audio.transcription.SpeechTranscriberLoader;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.LinkedHashMap;
import java.util.Map;

import static org.junit.jupiter.api.Assertions.*;

/**
 * End-to-end synthetic SafeTensors tests for {@code Zyphra/ZONOS3-Small} components:
 * {@link Zonos3Config}, {@link Zonos3Lm} (GDN + Full Attention + Block-AttnRes +
 * Latent-MoE on both Q8 and NVFP4 safetensors), and {@link SpeechTranscriberLoader}.
 */
public class Zonos3SmallModelTest {

    @Test
    public void testZonos3ConfigScheduleAndDefaults() {
        Zonos3Config cfg = Zonos3Config.builder().build();
        assertEquals(48, cfg.getNLayers());
        assertEquals(2560, cfg.getDim());
        assertEquals(640, cfg.getRoutedDim());
        assertEquals(2560, cfg.getExpertHidden());
        assertEquals(5120, cfg.getFfnHidden());
        assertEquals(12, cfg.getNumBlocks());
        assertEquals(97, cfg.getNumQueries());

        // gdn3_global1: layers 0,1,2 are GDN; layer 3 is Full Attention
        assertTrue(cfg.isGdn(0));
        assertTrue(cfg.isGdn(1));
        assertTrue(cfg.isGdn(2));
        assertFalse(cfg.isGdn(3));
        assertTrue(cfg.isGdn(4));
        assertFalse(cfg.isGdn(47));

        // Layer 0 is dense; layers 1..47 are Latent-MoE
        assertFalse(cfg.isMoe(0));
        assertTrue(cfg.isMoe(1));
        assertTrue(cfg.isMoe(47));

        // AttnRes block schedule (4 layers per block)
        assertTrue(cfg.startsBlock(0));
        assertFalse(cfg.startsBlock(1));
        assertTrue(cfg.startsBlock(4));
        assertEquals(0, cfg.bankBeforeAttn(0));
        assertEquals(1, cfg.bankBeforeFfn(0));
        assertEquals(1, cfg.bankBeforeAttn(1));
        assertEquals(1, cfg.bankBeforeAttn(4));
    }

    @Test
    public void testZonos3LmMicroForwardPassQ8AndNvfp4(@TempDir Path tempDir) throws Exception {
        // Build a 4-layer micro ZONOS3 model (3 GDN + 1 Full Attention, layer 0 dense, layers 1-3 Latent-MoE)
        Zonos3Config cfg = Zonos3Config.builder()
                .nLayers(4)
                .dim(32)
                .headDim(8)
                .nHeads(4)
                .nKvHeads(2)
                .ffnDimMultiplier(2.0)
                .multipleOf(16)
                .moeFfnDimMultiplier(1.0)
                .moeMultipleOf(16)
                .maxSeqLen(64)
                .nCodebooks(10)
                .codebookSize(16)
                .eoaId(16)
                .audioPadId(17)
                .textVocab(32)
                .blockAttnResBlockSize(8) // 4 layers per block -> 1 block
                .moeRouterTopK(2)
                .moeNumExperts(4)
                .moeAlpha(0.5) // routed_dim = 16 (multiple of 16 for NVFP4!)
                .moeStartFromLayer(1)
                .lossSoftcap(15.0f)
                .gdnInnerDim(16) // 2 QK heads x 8
                .gdnHeadDim(8)
                .gdnVHeads(4)    // 4 V heads x 8 = 32
                .gdnConvKernel(4)
                .build();

        // 1. Test Q8 precision
        Path q8Dir = tempDir.resolve("zonos3-micro-q8");
        Files.createDirectories(q8Dir);
        writeDenseWeights(q8Dir.resolve("lm_dense.safetensors"), cfg);
        writeQ8Experts(q8Dir.resolve("lm_experts_q8.safetensors"), cfg);
        assertEquals("zonos3", SpeechTranscriberLoader.detectArchitecture(q8Dir));

        try (Zonos3Lm lm = Zonos3Lm.load(q8Dir, cfg)) {
            assertEquals(Zonos3Lm.Precision.Q8, lm.getPrecision());
            verifyLmSession(lm, cfg);
        }

        // 2. Test NVFP4 precision
        Path nvfp4Dir = tempDir.resolve("zonos3-micro-nvfp4");
        Files.createDirectories(nvfp4Dir);
        writeDenseWeights(nvfp4Dir.resolve("lm_dense.safetensors"), cfg);
        writeNvfp4Experts(nvfp4Dir.resolve("lm_experts_nvfp4.safetensors"), cfg);
        assertEquals("zonos3", SpeechTranscriberLoader.detectArchitecture(nvfp4Dir));

        try (Zonos3Lm lm = Zonos3Lm.load(nvfp4Dir, cfg)) {
            assertEquals(Zonos3Lm.Precision.NVFP4, lm.getPrecision());
            verifyLmSession(lm, cfg);
        }
    }

    private static void verifyLmSession(Zonos3Lm lm, Zonos3Config cfg) throws IOException {
        Zonos3Lm.SessionState session = lm.newSession(16);
        int[] row0 = new int[cfg.getNCodebooks() + 1];
        for (int c = 0; c < cfg.getNCodebooks(); c++) row0[c] = cfg.getAudioPadId();
        row0[cfg.getNCodebooks()] = 5;

        float[] h0 = lm.stepRow(session, row0, null);
        assertEquals(cfg.getDim(), h0.length);
        for (float v : h0) assertTrue(Float.isFinite(v), "Hidden state h0 must be finite");

        // Second step using a refcomp override embedding (ASR path)
        float[] override = new float[cfg.getDim()];
        for (int i = 0; i < override.length; i++) override[i] = 0.1f * ((i % 5) - 2);
        float[] h1 = lm.stepRow(session, row0, override);
        assertEquals(cfg.getDim(), h1.length);
        for (float v : h1) assertTrue(Float.isFinite(v), "Hidden state h1 must be finite");

        // Verify softcapped text & 10-codebook audio logits
        float[] textLogits = lm.computeTextLogits(h1);
        assertEquals(cfg.getTextVocab(), textLogits.length);
        for (float l : textLogits) {
            assertTrue(Float.isFinite(l));
            assertTrue(Math.abs(l) <= cfg.getLossSoftcap() + 1e-4f, "Text logit must respect softcap");
        }

        float[][] audioLogits = lm.computeAudioLogits(h1);
        assertEquals(cfg.getNCodebooks(), audioLogits.length);
        assertEquals(cfg.getAudioVocab(), audioLogits[0].length);
        for (float[] cb : audioLogits) {
            for (float l : cb) {
                assertTrue(Float.isFinite(l));
                assertTrue(Math.abs(l) <= cfg.getLossSoftcap() + 1e-4f, "Audio logit must respect softcap");
            }
        }
    }

    @Test
    public void testZonos3MixNormPostGainRstdAndTopPEoaSampling() {
        // 1. Verify mixNorm writes the post-gain RMS factor (not pre-gain) into rstdOut[0]
        float[] partial = {1.0f, 1.0f, 1.0f, 1.0f};
        float[][] bank = new float[1][4];
        float[][] bankLogits = new float[1][1];
        float[] queries = {1.0f, 0.0f, 0.0f, 0.0f};
        float[] gain = {4.0f, 4.0f, 4.0f, 4.0f};
        float[] rstdOut = new float[1];
        float[] out = Zonos3Lm.mixNorm(partial, bank, bankLogits, queries, 0, 0, gain, 1e-5f, rstdOut);
        assertEquals(4.0f, out[0], 1e-3f);
        // Pre-gain rmsInv(partial) == 1.0; post-gain rmsInv(out) == 0.25!
        assertEquals(0.25f, rstdOut[0], 1e-3f);

        // 2. Verify top-P nucleus sampling selects EOA at the last index (4096) when it dominates
        int eoaId = 4096;
        float[] logits = new float[4098];
        java.util.Arrays.fill(logits, -10.0f);
        logits[eoaId] = 10.0f;
        java.util.Random rng = new java.util.Random(7L);
        for (int i = 0; i < 10; i++) {
            int sampled = Zonos3SmallModel.sampleCodebook(logits, true, eoaId, 4096, 0.75f, 80, 0.69f, 2.4f, null, rng);
            assertEquals(eoaId, sampled, "EOA token at last index must not be truncated by top-P");
        }

        // 3. Verify repetition penalty (2.4) suppresses recently repeated codebook-0 token
        float[] repLogits = new float[4098];
        java.util.Arrays.fill(repLogits, -10.0f);
        repLogits[478] = 6.0f;
        repLogits[100] = 4.0f;
        int[] recent = new int[]{478, 478, -1};
        int penalizedPick = Zonos3SmallModel.sampleCodebook(repLogits, false, eoaId, 4096, 0.0f, 80, 0.69f, 2.4f, recent, rng);
        assertEquals(100, penalizedPick, "Repetition penalty 2.4 must reduce 478 logit (6.0/2.4=2.5) below 100 (4.0)");

        // 4. Verify WaveEncoder temporal merge matches PyTorch view(-1, M, C).transpose(1, 2).reshape(-1, M*C)
        try (org.nd4j.linalg.api.ndarray.INDArray toks = org.nd4j.linalg.factory.Nd4j.create(
                new float[]{1, 2, 3, 4, 5, 6}, new long[]{2, 3}, org.nd4j.linalg.api.buffer.DataType.FLOAT);
             org.nd4j.linalg.api.ndarray.INDArray merged = Zonos3WaveEncoder.mergeTemporalTokens(toks, 2)) {
            assertArrayEquals(new long[]{1, 6}, merged.shape());
            // Expected channel-major: [t0_c0, t1_c0, t0_c1, t1_c1, t0_c2, t1_c2] = [1, 4, 2, 5, 3, 6]
            assertArrayEquals(new float[]{1, 4, 2, 5, 3, 6}, merged.data().asFloat(), 1e-5f);
        }

        // 5. Verify Zac1AudioCodec.patchUp2 produces identical C-order [C/2, T*2] even when input is F-order!
        // Input [C=4, T=2]: rows [10,11], [20,21], [30,31], [40,41] -> [outC=2, 2, T=2] -> permute(0,2,1) -> [2, 4]
        // Expected: ch0=[10,20,11,21], ch1=[30,40,31,41]
        try (org.nd4j.linalg.api.ndarray.INDArray tc = org.nd4j.linalg.factory.Nd4j.create(
                new float[]{10, 20, 30, 40, 11, 21, 31, 41}, new long[]{2, 4}, org.nd4j.linalg.api.buffer.DataType.FLOAT);
             org.nd4j.linalg.api.ndarray.INDArray fOrderCT = tc.transpose().dup();
             org.nd4j.linalg.api.ndarray.INDArray up = Zac1AudioCodec.patchUp2(fOrderCT)) {
            assertArrayEquals(new long[]{2, 4}, up.shape());
            assertEquals('c', up.ordering());
            assertArrayEquals(new float[]{10, 20, 11, 21, 30, 40, 31, 41}, Zac1AudioCodec.toRowMajorFloatArray(up), 1e-5f);
        }
    }

    @Test
    public void testZonos3LmDistinctEmbeddingRows(@TempDir Path tempDir) throws Exception {
        Zonos3Config cfg = Zonos3Config.builder()
                .nLayers(2)
                .dim(16)
                .headDim(8)
                .nHeads(2)
                .nKvHeads(1)
                .ffnDimMultiplier(2.0)
                .multipleOf(16)
                .moeFfnDimMultiplier(1.0)
                .moeMultipleOf(16)
                .maxSeqLen(32)
                .nCodebooks(10)
                .codebookSize(16)
                .eoaId(16)
                .audioPadId(17)
                .textVocab(32)
                .blockAttnResBlockSize(4)
                .moeRouterTopK(2)
                .moeNumExperts(4)
                .moeAlpha(1.0)
                .moeStartFromLayer(1)
                .gdnInnerDim(8)
                .gdnHeadDim(8)
                .gdnVHeads(2)
                .gdnConvKernel(4)
                .build();

        Path dir = tempDir.resolve("distinct_emb");
        Files.createDirectories(dir);
        writeDenseWeightsWithDistinctTextRows(dir.resolve("lm_dense.safetensors"), cfg);
        writeNvfp4Experts(dir.resolve("lm_experts_nvfp4.safetensors"), cfg);

        try (Zonos3Lm lm = Zonos3Lm.load(dir, cfg)) {
            int[] rowA = new int[11];
            java.util.Arrays.fill(rowA, 0, 10, cfg.getAudioPadId());
            rowA[10] = 1;
            int[] rowB = new int[11];
            java.util.Arrays.fill(rowB, 0, 10, cfg.getAudioPadId());
            rowB[10] = 15;

            float[] hA = lm.stepRow(lm.newSession(8), rowA, null);
            float[] hB = lm.stepRow(lm.newSession(8), rowB, null);
            float maxDiff = 0.0f;
            for (int i = 0; i < hA.length; i++) {
                maxDiff = Math.max(maxDiff, Math.abs(hA[i] - hB[i]));
            }
            assertTrue(maxDiff > 1e-3f, "Distinct text tokens must index distinct embedding rows (maxDiff=" + maxDiff + ")");
        }
    }

    private static void writeDenseWeightsWithDistinctTextRows(Path file, Zonos3Config cfg) throws IOException {
        Map<String, TensorBlob> blobs = new LinkedHashMap<>();
        int dim = cfg.getDim();
        int av = cfg.getAudioVocab();
        int tv = cfg.getTextVocab();
        int nCb = cfg.getNCodebooks();

        blobs.put("emb.audio0", f32Tensor(new long[]{av, dim}, 0.0f));
        blobs.put("emb.audio1", f32Tensor(new long[]{av, dim}, 0.0f));
        // Distinct per-row patterns in emb.text so row 1 != row 15
        ByteBuffer embBuf = ByteBuffer.allocate((tv + 1) * dim * 4).order(ByteOrder.LITTLE_ENDIAN);
        for (int r = 0; r <= tv; r++) {
            for (int c = 0; c < dim; c++) {
                embBuf.putFloat((float) Math.sin((r + 1) * 0.7 + c * 0.3));
            }
        }
        blobs.put("emb.text", new TensorBlob("F32", new long[]{tv + 1, dim}, embBuf.array()));
        blobs.put("out_norm", f32Tensor(new long[]{dim}, 1.0f));
        blobs.put("head.text", f32Tensor(new long[]{tv, dim}, 0.05f));
        blobs.put("head.audio", f32Tensor(new long[]{nCb * av, dim}, 0.05f));
        blobs.put("queries", f32Tensor(new long[]{cfg.getNumQueries(), dim}, 0.05f));

        for (int l = 0; l < cfg.getNLayers(); l++) {
            String p = "l" + l + ".";
            blobs.put(p + "attn_norm", f32Tensor(new long[]{dim}, 1.0f));
            blobs.put(p + "ffn_norm", f32Tensor(new long[]{dim}, 1.0f));
            if (cfg.isGdn(l)) {
                int gdnIn = cfg.getGdnConvDim() + cfg.getGdnValueDim() + 2 * cfg.getGdnVHeads();
                blobs.put(p + "gdn_in", f32Tensor(new long[]{gdnIn, dim}, 0.03f));
                blobs.put(p + "wo", f32Tensor(new long[]{dim, cfg.getGdnValueDim()}, 0.03f));
                blobs.put(p + "conv", f32Tensor(new long[]{cfg.getGdnConvDim(), cfg.getGdnConvKernel()}, 0.1f));
                blobs.put(p + "A_log", f32Tensor(new long[]{cfg.getGdnVHeads()}, -1.0f));
                blobs.put(p + "dt_bias", f32Tensor(new long[]{cfg.getGdnVHeads()}, 0.1f));
                blobs.put(p + "out_weight", f32Tensor(new long[]{cfg.getGdnHeadDim()}, 1.0f));
            } else {
                int attnIn = (cfg.getNHeads() + 2 * cfg.getNKvHeads()) * cfg.getHeadDim() + cfg.getNHeads();
                blobs.put(p + "attn_in", f32Tensor(new long[]{attnIn, dim}, 0.03f));
                blobs.put(p + "wo", f32Tensor(new long[]{dim, cfg.getNHeads() * cfg.getHeadDim()}, 0.03f));
                blobs.put(p + "temp_abs", f32Tensor(new long[]{cfg.getNHeads()}, 1.0f));
            }
            if (cfg.isMoe(l)) {
                blobs.put(p + "ffn_in", f32Tensor(new long[]{cfg.getRoutedDim() + cfg.getMoeNumExperts(), dim}, 0.03f));
                blobs.put(p + "latent_up", f32Tensor(new long[]{dim, cfg.getRoutedDim()}, 0.03f));
                blobs.put(p + "router_bias", f32Tensor(new long[]{cfg.getMoeNumExperts()}, 0.0f));
            } else {
                blobs.put(p + "ffn_in", f32Tensor(new long[]{2 * cfg.getFfnHidden(), dim}, 0.03f));
                blobs.put(p + "ffn_out", f32Tensor(new long[]{dim, cfg.getFfnHidden()}, 0.03f));
            }
        }
        writeSafeTensors(file, blobs);
    }

    private static void writeDenseWeights(Path file, Zonos3Config cfg) throws IOException {
        Map<String, TensorBlob> blobs = new LinkedHashMap<>();
        int dim = cfg.getDim();
        int av = cfg.getAudioVocab();
        int tv = cfg.getTextVocab();
        int nCb = cfg.getNCodebooks();

        blobs.put("emb.audio0", f32Tensor(new long[]{av, dim}, 0.05f));
        blobs.put("emb.audio1", f32Tensor(new long[]{av, dim}, 0.05f));
        blobs.put("emb.text", f32Tensor(new long[]{tv + 1, dim}, 0.05f));
        blobs.put("out_norm", f32Tensor(new long[]{dim}, 1.0f));
        blobs.put("head.text", f32Tensor(new long[]{tv, dim}, 0.05f));
        blobs.put("head.audio", f32Tensor(new long[]{nCb * av, dim}, 0.05f));
        blobs.put("queries", f32Tensor(new long[]{cfg.getNumQueries(), dim}, 0.05f));

        for (int l = 0; l < cfg.getNLayers(); l++) {
            String p = "l" + l + ".";
            blobs.put(p + "attn_norm", f32Tensor(new long[]{dim}, 1.0f));
            blobs.put(p + "ffn_norm", f32Tensor(new long[]{dim}, 1.0f));
            if (cfg.isGdn(l)) {
                int gdnIn = cfg.getGdnConvDim() + cfg.getGdnValueDim() + 2 * cfg.getGdnVHeads();
                blobs.put(p + "gdn_in", f32Tensor(new long[]{gdnIn, dim}, 0.03f));
                blobs.put(p + "wo", f32Tensor(new long[]{dim, cfg.getGdnValueDim()}, 0.03f));
                blobs.put(p + "conv", f32Tensor(new long[]{cfg.getGdnConvDim(), cfg.getGdnConvKernel()}, 0.1f));
                blobs.put(p + "A_log", f32Tensor(new long[]{cfg.getGdnVHeads()}, -1.0f));
                blobs.put(p + "dt_bias", f32Tensor(new long[]{cfg.getGdnVHeads()}, 0.1f));
                blobs.put(p + "out_weight", f32Tensor(new long[]{cfg.getGdnHeadDim()}, 1.0f));
            } else {
                int attnIn = (cfg.getNHeads() + 2 * cfg.getNKvHeads()) * cfg.getHeadDim() + cfg.getNHeads();
                blobs.put(p + "attn_in", f32Tensor(new long[]{attnIn, dim}, 0.03f));
                blobs.put(p + "wo", f32Tensor(new long[]{dim, cfg.getNHeads() * cfg.getHeadDim()}, 0.03f));
                blobs.put(p + "temp_abs", f32Tensor(new long[]{cfg.getNHeads()}, 1.0f));
            }
            if (cfg.isMoe(l)) {
                blobs.put(p + "ffn_in", f32Tensor(new long[]{cfg.getRoutedDim() + cfg.getMoeNumExperts(), dim}, 0.03f));
                blobs.put(p + "latent_up", f32Tensor(new long[]{dim, cfg.getRoutedDim()}, 0.03f));
                blobs.put(p + "router_bias", f32Tensor(new long[]{cfg.getMoeNumExperts()}, 0.0f));
            } else {
                blobs.put(p + "ffn_in", f32Tensor(new long[]{2 * cfg.getFfnHidden(), dim}, 0.03f));
                blobs.put(p + "ffn_out", f32Tensor(new long[]{dim, cfg.getFfnHidden()}, 0.03f));
            }
        }
        writeSafeTensors(file, blobs);
    }

    private static void writeQ8Experts(Path file, Zonos3Config cfg) throws IOException {
        Map<String, TensorBlob> blobs = new LinkedHashMap<>();
        int E = cfg.getMoeNumExperts();
        int H = cfg.getExpertHidden();
        int L = cfg.getRoutedDim();
        for (int l = 0; l < cfg.getNLayers(); l++) {
            if (!cfg.isMoe(l)) continue;
            String p = "l" + l + ".";
            blobs.put(p + "w13.q", i8Tensor(new long[]{E, 2 * H, L}, (byte) 4));
            blobs.put(p + "w13.s", f32Tensor(new long[]{E, 2 * H}, 0.01f));
            blobs.put(p + "w2.q", i8Tensor(new long[]{E, L, H}, (byte) 4));
            blobs.put(p + "w2.s", f32Tensor(new long[]{E, L}, 0.01f));
        }
        writeSafeTensors(file, blobs);
    }

    private static void writeNvfp4Experts(Path file, Zonos3Config cfg) throws IOException {
        Map<String, TensorBlob> blobs = new LinkedHashMap<>();
        int E = cfg.getMoeNumExperts();
        int H = cfg.getExpertHidden();
        int L = cfg.getRoutedDim();
        for (int l = 0; l < cfg.getNLayers(); l++) {
            if (!cfg.isMoe(l)) continue;
            String p = "l" + l + ".";
            // Packed E2M1 code 0x22 = (1.0, 1.0), FP8 E4M3 0x38 = 1.0
            blobs.put(p + "w13.packed", u8Tensor(new long[]{E, 2 * H, L / 2}, (byte) 0x22));
            blobs.put(p + "w13.block_scale", u8Tensor(new long[]{E, 2 * H, L / 16}, (byte) 0x38));
            blobs.put(p + "w13.global_scale", f32Tensor(new long[]{E}, 0.02f));
            blobs.put(p + "w2.packed", u8Tensor(new long[]{E, L, H / 2}, (byte) 0x22));
            blobs.put(p + "w2.block_scale", u8Tensor(new long[]{E, L, H / 16}, (byte) 0x38));
            blobs.put(p + "w2.global_scale", f32Tensor(new long[]{E}, 0.02f));
        }
        writeSafeTensors(file, blobs);
    }

    private static final class TensorBlob {
        final String dtype;
        final long[] shape;
        final byte[] bytes;

        TensorBlob(String dtype, long[] shape, byte[] bytes) {
            this.dtype = dtype;
            this.shape = shape;
            this.bytes = bytes;
        }
    }

    private static TensorBlob f32Tensor(long[] shape, float val) {
        long count = 1;
        for (long d : shape) count *= d;
        ByteBuffer bb = ByteBuffer.allocate((int) (count * 4)).order(ByteOrder.LITTLE_ENDIAN);
        for (int i = 0; i < count; i++) bb.putFloat(val);
        return new TensorBlob("F32", shape, bb.array());
    }

    private static TensorBlob i8Tensor(long[] shape, byte val) {
        long count = 1;
        for (long d : shape) count *= d;
        byte[] b = new byte[(int) count];
        java.util.Arrays.fill(b, val);
        return new TensorBlob("I8", shape, b);
    }

    private static TensorBlob u8Tensor(long[] shape, byte val) {
        long count = 1;
        for (long d : shape) count *= d;
        byte[] b = new byte[(int) count];
        java.util.Arrays.fill(b, val);
        return new TensorBlob("U8", shape, b);
    }

    private static void writeSafeTensors(Path file, Map<String, TensorBlob> tensors) throws IOException {
        StringBuilder header = new StringBuilder("{");
        ByteArrayOutputStream data = new ByteArrayOutputStream();
        long offset = 0;
        boolean first = true;
        for (Map.Entry<String, TensorBlob> e : tensors.entrySet()) {
            if (!first) header.append(',');
            first = false;
            TensorBlob t = e.getValue();
            long end = offset + t.bytes.length;
            header.append('"').append(e.getKey()).append("\":{\"dtype\":\"").append(t.dtype)
                    .append("\",\"shape\":[");
            for (int i = 0; i < t.shape.length; i++) {
                if (i > 0) header.append(',');
                header.append(t.shape[i]);
            }
            header.append("],\"data_offsets\":[").append(offset).append(',').append(end).append("]}");
            data.write(t.bytes);
            offset = end;
        }
        header.append('}');
        byte[] headerBytes = header.toString().getBytes(StandardCharsets.UTF_8);
        ByteBuffer lenBuf = ByteBuffer.allocate(8).order(ByteOrder.LITTLE_ENDIAN).putLong(headerBytes.length);

        ByteArrayOutputStream out = new ByteArrayOutputStream(8 + headerBytes.length + data.size());
        out.write(lenBuf.array());
        out.write(headerBytes);
        out.write(data.toByteArray());
        Files.write(file, out.toByteArray());
    }
}
