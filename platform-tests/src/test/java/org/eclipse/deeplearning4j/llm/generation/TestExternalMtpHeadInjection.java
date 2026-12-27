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

package org.eclipse.deeplearning4j.llm.generation;

import com.google.gson.Gson;
import org.eclipse.deeplearning4j.llm.generation.sampling.SamplingConfig;
import org.eclipse.deeplearning4j.llm.tokenizer.Encoding;
import org.eclipse.deeplearning4j.llm.tokenizer.Tokenizer;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.ggml.architecture.ArchitectureConfig;
import org.nd4j.ggml.architecture.LLaMAArchitecture;
import org.nd4j.ggml.convert.ConversionOptions;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;

import java.io.IOException;
import java.io.RandomAccessFile;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * End-to-end GPU parity tests for Round 154 External Sidecar MTP / EAGLE-1/2 / EAGLE-3 Head Injection.
 *
 * <p>Verifies that a plain base decoder built WITHOUT any bundled MTP branch or
 * {@code target_hidden_states} output can attach an external SafeTensors sidecar head
 * (NextN, EAGLE-1/2, or EAGLE-3 with 3-layer {@code fc} and compressed {@code d2t} vocabulary)
 * at pipeline creation time, execute native CUDA {@code AutoregressiveDecode} speculative
 * verification, and match the scalar greedy base model bit-for-bit.</p>
 */
@DisplayName("Round 154: External Sidecar MTP / EAGLE-1/2 / EAGLE-3 Head Injection GPU Parity")
public class TestExternalMtpHeadInjection {

    private static final int D = 32;
    private static final int INTER = 64;
    private static final int HEADS = 4;
    private static final int KV_HEADS = 2;
    private static final int HEAD_DIM = 8;
    private static final int VOCAB = 32;
    private static final int MAX_KV = 48;

    @BeforeEach
    void resetSeedAndFp32() {
        Nd4j.getRandom().setSeed(154L);
        Nd4j.getEnvironment().setCublasTf32Enabled(false);
    }

    @Test
    @DisplayName("External SafeTensors NextN head injected onto plain LLaMA base model matches greedy reference bit-for-bit")
    void testExternalSafeTensorsNextNHeadGpuParity(@TempDir Path tempDir) throws IOException {
        Map<String, INDArray> baseWeights = buildBaseLlamaWeights(3);
        SameDiff sdRef = buildBaseLlama(baseWeights, 3);
        SameDiff sdExt = buildBaseLlama(dupMap(baseWeights), 3);

        assertFalse(sdExt.hasVariable("mtp_logits"), "Plain base model must not have bundled mtp_logits");
        assertFalse(sdExt.hasVariable("target_hidden_states"), "Plain base model must not have target_hidden_states");

        // Write external SafeTensors NextN sidecar head (omitting embed_tokens and lm_head so base weights are reused)
        Path headDir = tempDir.resolve("external-nextn-head");
        Files.createDirectories(headDir);
        Map<String, Object> headCfg = new LinkedHashMap<>();
        headCfg.put("model_type", "mtp");
        headCfg.put("hidden_size", D);
        headCfg.put("intermediate_size", INTER);
        headCfg.put("num_attention_heads", HEADS);
        headCfg.put("num_key_value_heads", KV_HEADS);
        headCfg.put("head_dim", HEAD_DIM);
        headCfg.put("rms_norm_eps", 1e-6);
        headCfg.put("rope_theta", 10000.0);
        Files.writeString(headDir.resolve("config.json"), new Gson().toJson(headCfg), StandardCharsets.UTF_8);

        Map<String, INDArray> headTensors = new LinkedHashMap<>();
        headTensors.put("mtp.enorm.weight", Nd4j.ones(DataType.FLOAT, D));
        headTensors.put("mtp.hnorm.weight", Nd4j.ones(DataType.FLOAT, D));
        headTensors.put("mtp.eh_proj.weight", rand(D, 2 * D));
        headTensors.put("mtp.input_layernorm.weight", Nd4j.ones(DataType.FLOAT, D));
        headTensors.put("mtp.self_attn.q_proj.weight", rand(HEADS * HEAD_DIM, D));
        headTensors.put("mtp.self_attn.k_proj.weight", rand(KV_HEADS * HEAD_DIM, D));
        headTensors.put("mtp.self_attn.v_proj.weight", rand(KV_HEADS * HEAD_DIM, D));
        headTensors.put("mtp.self_attn.o_proj.weight", rand(D, HEADS * HEAD_DIM));
        headTensors.put("mtp.post_attention_layernorm.weight", Nd4j.ones(DataType.FLOAT, D));
        headTensors.put("mtp.mlp.gate_proj.weight", rand(INTER, D));
        headTensors.put("mtp.mlp.up_proj.weight", rand(INTER, D));
        headTensors.put("mtp.mlp.down_proj.weight", rand(D, INTER));
        writeSafeTensors(headDir.resolve("model.safetensors"), headTensors);

        Tokenizer tok = syntheticTokenizer();
        int[] refTokens = runScalarReference(sdRef, tok, 12);

        sdExt.setDspNativeAutoCompileEnabled(true);
        GenerationPipelineConfig extCfg = GenerationPipelineConfig.builder()
                .decoder(sdExt)
                .tokenizer(tok)
                .samplingConfig(SamplingConfig.greedy())
                .maxKvCacheLength(MAX_KV)
                .maxNewTokens(12)
                .mtpHeadPath(headDir.toString())
                .speculativeDrafter(SpeculativeDrafter.MTP_AUTO)
                .maxSpeculativeTokens(3)
                .graphOptimizerEnabled(false)
                .dspEnabled(true)
                .build();

        try (GenerationPipeline pipeline = GenerationPipeline.create(extCfg)) {
            GenerationResult res = pipeline.generate("hi", 12);
            Map<String, Object> diag = pipeline.getDecodingDiagnostics();
            assertEquals(Boolean.TRUE, diag.get("bundledMtpActive"), "External NextN must activate MTP: " + diag);
            assertEquals("EXTERNAL", diag.get("mtpHeadSource"), "Expected EXTERNAL mtpHeadSource: " + diag);
            assertEquals("NEXTN", diag.get("mtpHeadFormat"), "Expected NEXTN mtpHeadFormat: " + diag);
            assertTrue(((Number) diag.get("speculativeSteps")).longValue() > 0, "Expected speculative steps > 0: " + diag);
            assertTrue(((Number) diag.get("lastDecodeTokensPerSecond")).doubleValue() > 0.0, "Expected native decode: " + diag);
            assertArrayEquals(refTokens, res.getTokenIds(),
                    "External NextN speculative tokens must match plain scalar base model bit-for-bit");
        }
    }

    @Test
    @DisplayName("External SafeTensors EAGLE-3 head (3-layer fc + 2D qkv + compressed d2t vocab) matches greedy reference bit-for-bit")
    void testExternalSafeTensorsEagle3WithD2tAnd3LayerFcGpuParity(@TempDir Path tempDir) throws IOException {
        Map<String, INDArray> baseWeights = buildBaseLlamaWeights(4);
        SameDiff sdRef = buildBaseLlama(baseWeights, 4);
        SameDiff sdExt = buildBaseLlama(dupMap(baseWeights), 4);

        Path eagleDir = tempDir.resolve("external-eagle3-head");
        Files.createDirectories(eagleDir);
        int draftVocab = 16;
        Map<String, Object> headCfg = new LinkedHashMap<>();
        headCfg.put("architectures", List.of("LlamaForCausalLMEagle3"));
        headCfg.put("model_type", "eagle3");
        headCfg.put("hidden_size", D);
        headCfg.put("intermediate_size", INTER);
        headCfg.put("num_attention_heads", HEADS);
        headCfg.put("num_key_value_heads", KV_HEADS);
        headCfg.put("head_dim", HEAD_DIM);
        headCfg.put("draft_vocab_size", draftVocab);
        headCfg.put("vocab_size", VOCAB);
        headCfg.put("rms_norm_eps", 1e-6);
        headCfg.put("rope_theta", 10000.0);
        Files.writeString(eagleDir.resolve("config.json"), new Gson().toJson(headCfg), StandardCharsets.UTF_8);

        // d2t[d] = offset so target_id = d + d2t[d] maps draft [0..15] -> even target tokens [0,2,4,...,30]
        long[] d2tOffsets = new long[draftVocab];
        for (int d = 0; d < draftVocab; d++) {
            d2tOffsets[d] = d; // d + d = 2*d in [0..30]
        }

        Map<String, INDArray> eagleTensors = new LinkedHashMap<>();
        eagleTensors.put("fc.weight", rand(D, 3 * D));
        eagleTensors.put("midlayer.hidden_norm.weight", Nd4j.ones(DataType.FLOAT, D));
        eagleTensors.put("midlayer.input_layernorm.weight", Nd4j.ones(DataType.FLOAT, D));
        eagleTensors.put("midlayer.self_attn.q_proj.weight", rand(HEADS * HEAD_DIM, 2 * D));
        eagleTensors.put("midlayer.self_attn.k_proj.weight", rand(KV_HEADS * HEAD_DIM, 2 * D));
        eagleTensors.put("midlayer.self_attn.v_proj.weight", rand(KV_HEADS * HEAD_DIM, 2 * D));
        eagleTensors.put("midlayer.self_attn.o_proj.weight", rand(D, HEADS * HEAD_DIM));
        eagleTensors.put("midlayer.post_attention_layernorm.weight", Nd4j.ones(DataType.FLOAT, D));
        eagleTensors.put("midlayer.mlp.gate_proj.weight", rand(INTER, D));
        eagleTensors.put("midlayer.mlp.up_proj.weight", rand(INTER, D));
        eagleTensors.put("midlayer.mlp.down_proj.weight", rand(D, INTER));
        eagleTensors.put("norm.weight", Nd4j.ones(DataType.FLOAT, D));
        eagleTensors.put("lm_head.weight", rand(draftVocab, D));
        eagleTensors.put("d2t", Nd4j.createFromArray(d2tOffsets));
        writeSafeTensors(eagleDir.resolve("model.safetensors"), eagleTensors);

        Tokenizer tok = syntheticTokenizer();
        int[] refTokens = runScalarReference(sdRef, tok, 12);

        sdExt.setDspNativeAutoCompileEnabled(true);
        GenerationPipelineConfig extCfg = GenerationPipelineConfig.builder()
                .decoder(sdExt)
                .tokenizer(tok)
                .samplingConfig(SamplingConfig.greedy())
                .maxKvCacheLength(MAX_KV)
                .maxNewTokens(12)
                .mtpHeadPath(eagleDir.toString())
                .speculativeDrafter(SpeculativeDrafter.MTP_AUTO)
                .maxSpeculativeTokens(3)
                .graphOptimizerEnabled(false)
                .dspEnabled(true)
                .build();

        try (GenerationPipeline pipeline = GenerationPipeline.create(extCfg)) {
            GenerationResult res = pipeline.generate("hi", 12);
            Map<String, Object> diag = pipeline.getDecodingDiagnostics();
            assertEquals(Boolean.TRUE, diag.get("bundledMtpActive"), "External EAGLE-3 must activate MTP: " + diag);
            assertEquals("EXTERNAL", diag.get("mtpHeadSource"), "Expected EXTERNAL mtpHeadSource: " + diag);
            assertEquals("EAGLE3", diag.get("mtpHeadFormat"), "Expected EAGLE3 mtpHeadFormat: " + diag);
            assertTrue(((Number) diag.get("speculativeSteps")).longValue() > 0, "Expected speculative steps > 0: " + diag);
            assertTrue(((Number) diag.get("lastDecodeTokensPerSecond")).doubleValue() > 0.0, "Expected native decode: " + diag);
            assertArrayEquals(refTokens, res.getTokenIds(),
                    "External EAGLE-3 speculative tokens must match plain scalar base model bit-for-bit");
        }
    }

    private static int[] runScalarReference(SameDiff sdRef, Tokenizer tok, int numTokens) throws IOException {
        sdRef.setDspNativeAutoCompileEnabled(true);
        GenerationPipelineConfig refCfg = GenerationPipelineConfig.builder()
                .decoder(sdRef)
                .tokenizer(tok)
                .samplingConfig(SamplingConfig.greedy())
                .maxKvCacheLength(MAX_KV)
                .maxNewTokens(numTokens)
                .maxSpeculativeTokens(0)
                .graphOptimizerEnabled(false)
                .dspEnabled(true)
                .build();
        try (GenerationPipeline refPipe = GenerationPipeline.create(refCfg)) {
            int[] tokens = refPipe.generate("hi", numTokens).getTokenIds();
            assertEquals(numTokens, tokens.length, "Scalar reference must generate all " + numTokens + " tokens");
            return tokens;
        }
    }

    private static SameDiff buildBaseLlama(Map<String, INDArray> weights, int numLayers) {
        ArchitectureConfig cfg = ArchitectureConfig.builder()
                .numLayers(numLayers)
                .numMtpLayers(0)
                .hiddenSize(D)
                .intermediateSize(INTER)
                .numAttentionHeads(HEADS)
                .numKVHeads(KV_HEADS)
                .headDim(HEAD_DIM)
                .vocabSize(VOCAB)
                .contextLength(MAX_KV)
                .layerNormEpsilon(1e-6f)
                .useRotaryEmbeddings(true)
                .ropeFreqBase(10000.0f)
                .ropeDimensionCount(HEAD_DIM)
                .build();
        ConversionOptions opts = ConversionOptions.builder().targetDataType(DataType.FLOAT).build();
        return new LLaMAArchitecture().buildGraph(SameDiff.create(), cfg, weights, opts);
    }

    private static Map<String, INDArray> buildBaseLlamaWeights(int numLayers) {
        Map<String, INDArray> w = new LinkedHashMap<>();
        w.put("token_embd.weight", rand(VOCAB, D));
        w.put("output_norm.weight", Nd4j.ones(DataType.FLOAT, D));
        INDArray lmHead = rand(VOCAB, D);
        lmHead.putRow(31, Nd4j.zeros(DataType.FLOAT, D)); // keep EOS=31 suppressed
        w.put("output.weight", lmHead);
        for (int i = 0; i < numLayers; i++) {
            String blk = "blk." + i + ".";
            w.put(blk + "attn_norm.weight", Nd4j.ones(DataType.FLOAT, D));
            w.put(blk + "attn_q.weight", rand(HEADS * HEAD_DIM, D));
            w.put(blk + "attn_k.weight", rand(KV_HEADS * HEAD_DIM, D));
            w.put(blk + "attn_v.weight", rand(KV_HEADS * HEAD_DIM, D));
            w.put(blk + "attn_output.weight", rand(D, HEADS * HEAD_DIM));
            w.put(blk + "ffn_norm.weight", Nd4j.ones(DataType.FLOAT, D));
            w.put(blk + "ffn_gate.weight", rand(INTER, D));
            w.put(blk + "ffn_up.weight", rand(INTER, D));
            w.put(blk + "ffn_down.weight", rand(D, INTER));
        }
        return w;
    }

    private static Map<String, INDArray> dupMap(Map<String, INDArray> src) {
        Map<String, INDArray> out = new LinkedHashMap<>();
        for (Map.Entry<String, INDArray> e : src.entrySet()) {
            out.put(e.getKey(), e.getValue().dup('c'));
        }
        return out;
    }

    private static INDArray rand(long... shape) {
        return Nd4j.randn(DataType.FLOAT, shape).muli(0.15f);
    }

    private static Tokenizer syntheticTokenizer() {
        Map<String, Integer> vocabMap = new HashMap<>();
        for (int i = 0; i < VOCAB; i++) vocabMap.put("t" + i, i);
        return new Tokenizer() {
            @Override
            public Encoding encode(String text, boolean addSpecialTokens) {
                return Encoding.builder()
                        .ids(new int[]{1, 4, 9, 6})
                        .tokens(new String[]{"t1", "t4", "t9", "t6"})
                        .attentionMask(new int[]{1, 1, 1, 1})
                        .build();
            }
            @Override
            public List<Encoding> encodeBatch(List<String> texts, boolean addSpecialTokens) {
                List<Encoding> out = new ArrayList<>();
                for (String t : texts) out.add(encode(t, addSpecialTokens));
                return out;
            }
            @Override public String decode(int[] ids, boolean skipSpecialTokens) { return Arrays.toString(ids); }
            @Override
            public List<String> decodeBatch(List<int[]> idsBatch, boolean skipSpecialTokens) {
                List<String> out = new ArrayList<>();
                for (int[] ids : idsBatch) out.add(decode(ids, skipSpecialTokens));
                return out;
            }
            @Override public int getVocabSize() { return VOCAB; }
            @Override public Integer getTokenId(String token) { return vocabMap.get(token); }
            @Override public String getToken(int id) { return (id >= 0 && id < VOCAB) ? ("t" + id) : null; }
            @Override public Map<String, Integer> getVocab() { return vocabMap; }
            @Override public int getPadTokenId() { return 0; }
            @Override public int getBosTokenId() { return 1; }
            @Override public int getEosTokenId() { return 31; }
            @Override public int getUnkTokenId() { return 0; }
            @Override public boolean isValid() { return true; }
            @Override public void close() {}
        };
    }

    private static void writeSafeTensors(Path file, Map<String, INDArray> tensors) throws IOException {
        Map<String, Object> header = new LinkedHashMap<>();
        List<byte[]> payloads = new ArrayList<>();
        long offset = 0L;
        for (Map.Entry<String, INDArray> e : tensors.entrySet()) {
            INDArray arr = e.getValue().dup('c');
            byte[] bytes;
            String dtypeStr;
            if (arr.dataType() == DataType.INT64) {
                long[] vals = arr.data().asLong();
                ByteBuffer bb = ByteBuffer.allocate(vals.length * 8).order(ByteOrder.LITTLE_ENDIAN);
                for (long v : vals) bb.putLong(v);
                bytes = bb.array();
                dtypeStr = "I64";
            } else {
                float[] vals = arr.castTo(DataType.FLOAT).data().asFloat();
                ByteBuffer bb = ByteBuffer.allocate(vals.length * 4).order(ByteOrder.LITTLE_ENDIAN);
                for (float v : vals) bb.putFloat(v);
                bytes = bb.array();
                dtypeStr = "F32";
            }
            Map<String, Object> entry = new LinkedHashMap<>();
            entry.put("dtype", dtypeStr);
            long[] shape = arr.shape();
            List<Long> shapeList = new ArrayList<>();
            for (long s : shape) shapeList.add(s);
            entry.put("shape", shapeList);
            entry.put("data_offsets", List.of(offset, offset + bytes.length));
            header.put(e.getKey(), entry);
            payloads.add(bytes);
            offset += bytes.length;
        }
        byte[] headerBytes = new Gson().toJson(header).getBytes(StandardCharsets.UTF_8);
        try (RandomAccessFile raf = new RandomAccessFile(file.toFile(), "rw")) {
            raf.setLength(0);
            ByteBuffer lenBuf = ByteBuffer.allocate(8).order(ByteOrder.LITTLE_ENDIAN);
            lenBuf.putLong(headerBytes.length);
            raf.write(lenBuf.array());
            raf.write(headerBytes);
            for (byte[] payload : payloads) {
                raf.write(payload);
            }
        }
    }
}
