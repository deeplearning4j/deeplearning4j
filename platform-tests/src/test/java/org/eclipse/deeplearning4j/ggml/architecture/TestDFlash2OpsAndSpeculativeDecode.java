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

import org.eclipse.deeplearning4j.llm.generation.GenerationPipeline;
import org.eclipse.deeplearning4j.llm.generation.GenerationPipelineConfig;
import org.eclipse.deeplearning4j.llm.generation.GenerationResult;
import org.eclipse.deeplearning4j.llm.generation.SpeculativeDrafter;
import org.eclipse.deeplearning4j.llm.generation.sampling.SamplingConfig;
import org.eclipse.deeplearning4j.llm.tokenizer.Encoding;
import org.eclipse.deeplearning4j.llm.tokenizer.Tokenizer;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;
import org.nd4j.autodiff.samediff.ExternalMtpHeadProvider.InjectionResult;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.ggml.architecture.ArchitectureConfig;
import org.nd4j.ggml.convert.ConversionOptions;
import org.nd4j.ggml.architecture.DFlash2GraphBuilder;
import org.nd4j.ggml.architecture.LLaMAArchitecture;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.impl.transforms.custom.DFlashCandidateSelect;
import org.nd4j.linalg.api.ops.impl.transforms.custom.DFlashGroupedConv;
import org.nd4j.linalg.factory.Nd4j;

import java.util.Arrays;
import java.util.Collections;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Random;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Round 181 tests for DFlash2 parallel block-diffusion speculative decoding:
 * <ul>
 *   <li>{@link DFlashGroupedConv} exact parity against FP32 reference (FLOAT and BFLOAT16).</li>
 *   <li>{@link DFlashCandidateSelect} exact parity against brute-force top-K + rank-R lattice walk
 *       for both small vocab and full Qwen4 vocab ({@code V=248320, E=7, K=16, R=256}).</li>
 *   <li>End-to-end {@link DFlash2GraphBuilder#inject} + {@link org.nd4j.autodiff.samediff.optimize.GraphOptimizer}
 *       + {@link GenerationPipeline} greedy decode parity ({@code DFLASH2 == NONE_K0} bit-identical).</li>
 * </ul>
 */
@DisplayName("Round 181: DFlash2 Grouped Conv, Candidate Selector, and Native Speculative Decode")
class TestDFlash2OpsAndSpeculativeDecode {

    @Test
    @DisplayName("DFlashGroupedConv matches FP32 reference across block boundaries (FP32 & BF16)")
    void testDFlashGroupedConvParity() {
        for (DataType dt : new DataType[]{DataType.FLOAT, DataType.BFLOAT16}) {
            int B = 2, S = 16, D = 128, blockSize = 8, groupSize = 16, taps = 2;
            int G = D / groupSize;
            Random rng = new Random(18101L + dt.ordinal());
            float[] xHost = new float[B * S * D];
            float[] dHost = new float[B * S * taps * G];
            float[] bHost = new float[taps * D];
            for (int i = 0; i < xHost.length; i++) xHost[i] = (rng.nextFloat() - 0.5f) * 2.0f;
            for (int i = 0; i < dHost.length; i++) dHost[i] = (rng.nextFloat() - 0.5f) * 0.4f;
            for (int t = 0; t < taps; t++) {
                for (int d = 0; d < D; d++) {
                    bHost[t * D + d] = (t == 0 ? 1.0f : 0.0f) + (rng.nextFloat() - 0.5f) * 0.2f;
                }
            }

            INDArray x = Nd4j.create(xHost, new long[]{B, S, D}, DataType.FLOAT).castTo(dt);
            INDArray delta = Nd4j.create(dHost, new long[]{B, S, taps, G}, DataType.FLOAT).castTo(dt);
            INDArray base = Nd4j.create(bHost, new long[]{taps, D}, DataType.FLOAT).castTo(dt);

            // Round-trip quantized inputs for exact BF16 reference comparison
            float[] xRef = x.castTo(DataType.FLOAT).data().asFloat();
            float[] dRef = delta.castTo(DataType.FLOAT).data().asFloat();
            float[] bRef = base.castTo(DataType.FLOAT).data().asFloat();

            INDArray out = Nd4j.exec(new DFlashGroupedConv(x, delta, base, blockSize, groupSize, taps))[0];
            assertEquals(dt, out.dataType());
            assertArrayEquals(new long[]{B, S, D}, out.shape());
            float[] actual = out.castTo(DataType.FLOAT).data().asFloat();

            double maxErr = 0.0;
            for (int b = 0; b < B; b++) {
                for (int s = 0; s < S; s++) {
                    int posInBlock = s % blockSize;
                    int maxTap = Math.min(taps - 1, posInBlock);
                    for (int d = 0; d < D; d++) {
                        int g = d / groupSize;
                        float acc = 0.0f;
                        for (int t = 0; t <= maxTap; t++) {
                            float w = bRef[t * D + d] + dRef[(((b * S + s) * taps + t) * G) + g];
                            acc += w * xRef[(b * S + (s - t)) * D + d];
                        }
                        double err = Math.abs(actual[(b * S + s) * D + d] - acc);
                        if (err > maxErr) maxErr = err;
                    }
                }
            }
            double tol = dt == DataType.FLOAT ? 1e-5 : 2e-2;
            assertTrue(maxErr <= tol, "DFlashGroupedConv(" + dt + ") maxErr=" + maxErr + " > tol=" + tol);

            x.close();
            delta.close();
            base.close();
            out.close();
        }
    }

    @Test
    @DisplayName("DFlashCandidateSelect matches brute-force top-K + rank-R lattice walk on small and 248K vocab")
    void testDFlashCandidateSelectExactParity() {
        runCandidateSelectParity(2, 7, 256, 16, 32, 1.0, 0.0, DataType.FLOAT);
        runCandidateSelectParity(1, 7, 256, 16, 32, 0.75, 15.0, DataType.BFLOAT16);
        // Full Qwen4-35B-A3B DFlash2 dimensions: V=248320, E=7, K=16, R=256!
        runCandidateSelectParity(1, 7, 248320, 16, 256, 1.0, 0.0, DataType.BFLOAT16);
    }

    private static void runCandidateSelectParity(
            int B, int E, int V, int K, int R, double outMul, double softcap, DataType cbDtype) {
        Random rng = new Random(18102L + V + K);
        float[] logitsHost = new float[B * E * V];
        for (int i = 0; i < logitsHost.length; i++) {
            logitsHost[i] = (rng.nextFloat() - 0.5f) * 8.0f;
        }
        // Inject sharp distinct peaks per slot so top-K ordering has no floating-point ties
        int[][] injectedIds = new int[B * E][K];
        for (int be = 0; be < B * E; be++) {
            for (int k = 0; k < K; k++) {
                int tok = (be * 7919 + k * 104729 + 17) % V;
                injectedIds[be][k] = tok;
                logitsHost[be * V + tok] = 10.0f + (K - k) * 0.65f + (rng.nextFloat() * 0.05f);
            }
        }
        float[] projHost = new float[B * E * R];
        for (int i = 0; i < projHost.length; i++) projHost[i] = (rng.nextFloat() - 0.5f) * 0.3f;
        float[] predHost = new float[V * R];
        float[] succHost = new float[V * R];
        for (int i = 0; i < predHost.length; i++) {
            predHost[i] = (rng.nextFloat() - 0.5f) * 0.25f;
            succHost[i] = (rng.nextFloat() - 0.5f) * 0.25f;
        }
        long[] anchorHost = new long[B];
        for (int b = 0; b < B; b++) anchorHost[b] = (b * 131 + 42) % V;

        INDArray logits = Nd4j.create(logitsHost, new long[]{B, E, V}, DataType.FLOAT);
        INDArray proj = Nd4j.create(projHost, new long[]{B, E, R}, DataType.FLOAT).castTo(cbDtype);
        INDArray predCb = Nd4j.create(predHost, new long[]{V, R}, DataType.FLOAT).castTo(cbDtype);
        INDArray succCb = Nd4j.create(succHost, new long[]{V, R}, DataType.FLOAT).castTo(cbDtype);
        INDArray anchor = Nd4j.createFromArray(anchorHost);

        INDArray out = Nd4j.exec(new DFlashCandidateSelect(
                logits, proj, predCb, succCb, anchor, K, outMul, softcap))[0];
        assertEquals(DataType.INT64, out.dataType());
        assertArrayEquals(new long[]{B, E}, out.shape());
        long[] actual = out.data().asLong();

        // Brute-force reference on host using exact round-tripped BF16/FP32 values
        float[] projRef = proj.castTo(DataType.FLOAT).data().asFloat();
        float[] predRef = predCb.castTo(DataType.FLOAT).data().asFloat();
        float[] succRef = succCb.castTo(DataType.FLOAT).data().asFloat();
        long[] expected = new long[B * E];
        for (int b = 0; b < B; b++) {
            long prevTok = anchorHost[b];
            for (int e = 0; e < E; e++) {
                int row = b * E + e;
                // Find top-K unary candidates
                float[] topVal = new float[K];
                int[] topIdx = new int[K];
                Arrays.fill(topVal, Float.NEGATIVE_INFINITY);
                Arrays.fill(topIdx, -1);
                int rowOff = row * V;
                for (int v = 0; v < V; v++) {
                    float val = logitsHost[rowOff + v];
                    if (outMul != 1.0) val *= (float) outMul;
                    if (softcap > 0.0) val = (float) (softcap * Math.tanh(val / softcap));
                    int minPos = 0;
                    for (int k = 1; k < K; k++) {
                        if (topVal[k] < topVal[minPos]
                                || (topVal[k] == topVal[minPos] && topIdx[k] > topIdx[minPos])) {
                            minPos = k;
                        }
                    }
                    if (val > topVal[minPos] || (val == topVal[minPos] && v < topIdx[minPos])) {
                        topVal[minPos] = val;
                        topIdx[minPos] = v;
                    }
                }
                // Greedy transition lattice walk
                float bestScore = Float.NEGATIVE_INFINITY;
                int bestTok = topIdx[0];
                int predOff = (int) prevTok * R;
                int projOff = row * R;
                for (int k = 0; k < K; k++) {
                    int cand = topIdx[k];
                    int succOff = cand * R;
                    float dot = 0.0f;
                    for (int r = 0; r < R; r++) {
                        dot += predRef[predOff + r] * projRef[projOff + r] * succRef[succOff + r];
                    }
                    float total = topVal[k] + dot;
                    if (total > bestScore || (total == bestScore && cand < bestTok)) {
                        bestScore = total;
                        bestTok = cand;
                    }
                }
                expected[row] = bestTok;
                prevTok = bestTok;
            }
        }
        assertArrayEquals(expected, actual,
                "DFlashCandidateSelect exact mismatch for V=" + V + " cbDtype=" + cbDtype);

        logits.close();
        proj.close();
        predCb.close();
        succCb.close();
        anchor.close();
        out.close();
    }

    @Test
    @DisplayName("End-to-end DFlash2GraphBuilder + GraphOptimizer + GenerationPipeline matches NONE_K0 greedy bit-for-bit")
    void testEndToEndDFlash2SpeculativeDecodeMatchesGreedy() throws Exception {
        int vocab = 64;
        int hidden = 64;
        int inter = 128;
        int numLayers = 4;
        int numHeads = 4;
        int numKvHeads = 2;
        int headDim = 16;
        int maxKv = 64;
        int blockSize = 8;
        int maskTokenId = 62;
        int numGen = 20;

        ArchitectureConfig targetCfg = ArchitectureConfig.builder()
                .architectureName("llama")
                .numLayers(numLayers)
                .hiddenSize(hidden)
                .intermediateSize(inter)
                .numAttentionHeads(numHeads)
                .numKVHeads(numKvHeads)
                .vocabSize(vocab)
                .contextLength(maxKv)
                .layerNormEpsilon(1e-6f)
                .ropeFreqBase(10_000_000f)
                .ropeDimensionCount(headDim)
                .ropeType(2)
                .build();

        Map<String, INDArray> targetWeights1 = buildSyntheticLlamaWeights(targetCfg, 18103L, DataType.BFLOAT16);
        Map<String, INDArray> targetWeights2 = buildSyntheticLlamaWeights(targetCfg, 18103L, DataType.BFLOAT16);

        SameDiff sdRef = new LLaMAArchitecture().buildGraph(targetCfg, targetWeights1, ConversionOptions.forInference());
        SameDiff sdDflash = new LLaMAArchitecture().buildGraph(targetCfg, targetWeights2, ConversionOptions.forInference());

        // Inject a 2-layer DFlash2 drafter with attention_conv, mlp_conv, and rank-32 candidate_selector
        Map<String, INDArray> dflashWeights = buildSyntheticDFlash2Weights(
                hidden, inter, 2, numHeads, numKvHeads, headDim, vocab, 2, 16, 32, 2, 18104L, DataType.BFLOAT16);
        Map<String, Object> dflashCfg = new LinkedHashMap<>();
        dflashCfg.put("architectures", Collections.singletonList("DFlash2DraftModel"));
        dflashCfg.put("hidden_size", hidden);
        dflashCfg.put("num_hidden_layers", 2);
        dflashCfg.put("num_attention_heads", numHeads);
        dflashCfg.put("num_key_value_heads", numKvHeads);
        dflashCfg.put("head_dim", headDim);
        dflashCfg.put("rms_norm_eps", 1e-6);
        dflashCfg.put("use_gemma_norm", false);
        dflashCfg.put("use_sliding_window", true);
        dflashCfg.put("sliding_window", 32);
        dflashCfg.put("rope_theta", 10_000_000.0);
        dflashCfg.put("rope_is_neox_style", true);
        dflashCfg.put("block_size", blockSize);
        Map<String, Object> dc = new LinkedHashMap<>();
        dc.put("block_size", blockSize);
        dc.put("target_layer_ids", Arrays.asList(1, 3));
        dc.put("mask_token_id", maskTokenId);
        dc.put("conv_kernel_size", 2);
        dc.put("conv_group_size", 16);
        dc.put("selector_rank", 32);
        dc.put("selector_top_k", 16);
        dc.put("output_multiplier", 1.0);
        dflashCfg.put("dflash_config", dc);

        InjectionResult inj = DFlash2GraphBuilder.inject(sdDflash, dflashWeights, dflashCfg);
        assertEquals(DFlash2GraphBuilder.FORMAT_DFLASH2, inj.getFormat());
        assertEquals(2, inj.getPredictorLayers());

        Tokenizer tok = new FixedSyntheticTokenizer(new int[]{1, 5, 9, 12, 3, 7}, 63);

        GenerationPipelineConfig refCfg = GenerationPipelineConfig.builder()
                .decoder(sdRef)
                .tokenizer(tok)
                .samplingConfig(SamplingConfig.greedy())
                .maxKvCacheLength(maxKv)
                .maxNewTokens(numGen)
                .maxSpeculativeTokens(0)
                .graphOptimizerEnabled(true)
                .dspEnabled(true)
                .build();

        GenerationPipelineConfig dfCfg = GenerationPipelineConfig.builder()
                .decoder(sdDflash)
                .tokenizer(tok)
                .samplingConfig(SamplingConfig.greedy())
                .maxKvCacheLength(maxKv)
                .maxNewTokens(numGen)
                .speculativeDrafter(SpeculativeDrafter.MTP_AUTO)
                .maxSpeculativeTokens(blockSize - 1)
                .graphOptimizerEnabled(true)
                .dspEnabled(true)
                .build();

        int[] expectedTokens;
        try (GenerationPipeline refPipe = GenerationPipeline.create(refCfg)) {
            GenerationResult refRes = refPipe.generate("hello", numGen);
            expectedTokens = refRes.getTokenIds();
            assertEquals(numGen, expectedTokens.length, "Reference greedy decode must emit all requested tokens");
        }

        try (GenerationPipeline dfPipe = GenerationPipeline.create(dfCfg)) {
            assertTrue(dfPipe.hasBundledMtpPredictor(), "DFlash2 must report bundledMtpActive=true");
            GenerationResult dfRes = dfPipe.generate("hello", numGen);
            Map<String, Object> diag = dfPipe.getDecodingDiagnostics();
            assertEquals("DFLASH2", diag.get("mtpHeadFormat"), "Diagnostics must report mtpHeadFormat=DFLASH2: " + diag);
            long specSteps = ((Number) diag.getOrDefault("speculativeSteps", 0L)).longValue();
            assertTrue(specSteps > 0, "DFlash2 must execute native speculative verification steps: " + diag);
            assertArrayEquals(expectedTokens, dfRes.getTokenIds(),
                    "DFlash2 speculative greedy output must be 100% bit-identical to NONE_K0 greedy reference!");
        }
    }

    private static Map<String, INDArray> buildSyntheticLlamaWeights(ArchitectureConfig cfg, long seed, DataType dt) {
        Random rng = new Random(seed);
        Map<String, INDArray> w = new LinkedHashMap<>();
        int D = cfg.getHiddenSize();
        int I = cfg.getIntermediateSize();
        int V = cfg.getVocabSize();
        int qDim = cfg.getNumAttentionHeads() * cfg.getHeadDimension();
        int kvDim = cfg.getNumKVHeads() * cfg.getHeadDimension();
        w.put("token_embd.weight", randArr(rng, new long[]{V, D}, 0.25f, dt));
        w.put("output_norm.weight", Nd4j.ones(dt, D));
        INDArray lmHead = randArr(rng, new long[]{V, D}, 0.25f, dt);
        lmHead.getRow(V - 1).assign(0.0);
        w.put("output.weight", lmHead);
        for (int l = 0; l < cfg.getNumLayers(); l++) {
            String p = "blk." + l + ".";
            w.put(p + "attn_norm.weight", Nd4j.ones(dt, D));
            w.put(p + "attn_q.weight", randArr(rng, new long[]{qDim, D}, 0.12f, dt));
            w.put(p + "attn_k.weight", randArr(rng, new long[]{kvDim, D}, 0.12f, dt));
            w.put(p + "attn_v.weight", randArr(rng, new long[]{kvDim, D}, 0.12f, dt));
            w.put(p + "attn_output.weight", randArr(rng, new long[]{D, qDim}, 0.12f, dt));
            w.put(p + "ffn_norm.weight", Nd4j.ones(dt, D));
            w.put(p + "ffn_gate.weight", randArr(rng, new long[]{I, D}, 0.12f, dt));
            w.put(p + "ffn_up.weight", randArr(rng, new long[]{I, D}, 0.12f, dt));
            w.put(p + "ffn_down.weight", randArr(rng, new long[]{D, I}, 0.12f, dt));
        }
        return w;
    }

    private static Map<String, INDArray> buildSyntheticDFlash2Weights(
            int D, int I, int numLayers, int numHeads, int numKvHeads, int headDim,
            int vocab, int convTaps, int convGroupSize, int rank, int numTaps, long seed, DataType dt) {
        Random rng = new Random(seed);
        Map<String, INDArray> w = new LinkedHashMap<>();
        int numGroups = D / convGroupSize;
        int qDim = numHeads * headDim;
        int kvDim = numKvHeads * headDim;
        w.put("fc.weight", randArr(rng, new long[]{D, (long) numTaps * D}, 0.12f, dt));
        w.put("hidden_norm.weight", Nd4j.ones(dt, D));
        w.put("norm.weight", Nd4j.ones(dt, D));
        w.put("candidate_selector.hidden_projection.weight", randArr(rng, new long[]{rank, D}, 0.15f, dt));
        w.put("candidate_selector.predecessor_codebook", randArr(rng, new long[]{vocab, rank}, 0.15f, dt));
        w.put("candidate_selector.successor_codebook", randArr(rng, new long[]{vocab, rank}, 0.15f, dt));
        for (int l = 0; l < numLayers; l++) {
            String p = "layers." + l + ".";
            w.put(p + "input_layernorm.weight", Nd4j.ones(dt, D));
            w.put(p + "post_attention_layernorm.weight", Nd4j.ones(dt, D));
            w.put(p + "attention_conv.base_kernel", identityBaseKernel(convTaps, D, dt));
            w.put(p + "attention_conv.kernel_projection.weight",
                    randArr(rng, new long[]{2L * convTaps * numGroups, D}, 0.05f, dt));
            w.put(p + "self_attn.q_proj.weight", randArr(rng, new long[]{qDim, D}, 0.12f, dt));
            w.put(p + "self_attn.k_proj.weight", randArr(rng, new long[]{kvDim, D}, 0.12f, dt));
            w.put(p + "self_attn.v_proj.weight", randArr(rng, new long[]{kvDim, D}, 0.12f, dt));
            w.put(p + "self_attn.o_proj.weight", randArr(rng, new long[]{D, qDim}, 0.12f, dt));
            w.put(p + "self_attn.q_norm.weight", Nd4j.ones(dt, headDim));
            w.put(p + "self_attn.k_norm.weight", Nd4j.ones(dt, headDim));
            w.put(p + "mlp_conv.base_kernel", identityBaseKernel(convTaps, D, dt));
            w.put(p + "mlp_conv.kernel_projection.weight",
                    randArr(rng, new long[]{2L * convTaps * numGroups, D}, 0.05f, dt));
            w.put(p + "mlp.gate_proj.weight", randArr(rng, new long[]{I, D}, 0.12f, dt));
            w.put(p + "mlp.up_proj.weight", randArr(rng, new long[]{I, D}, 0.12f, dt));
            w.put(p + "mlp.down_proj.weight", randArr(rng, new long[]{D, I}, 0.12f, dt));
        }
        return w;
    }

    private static INDArray identityBaseKernel(int taps, int D, DataType dt) {
        float[] data = new float[2 * taps * D];
        for (int side = 0; side < 2; side++) {
            for (int d = 0; d < D; d++) {
                data[side * taps * D + d] = 1.0f;
            }
        }
        return Nd4j.create(data, new long[]{2, taps, D}, DataType.FLOAT).castTo(dt);
    }

    private static INDArray randArr(Random rng, long[] shape, float scale, DataType dt) {
        long len = 1;
        for (long s : shape) len *= s;
        float[] data = new float[(int) len];
        for (int i = 0; i < data.length; i++) {
            data[i] = (rng.nextFloat() - 0.5f) * 2.0f * scale;
        }
        return Nd4j.create(data, shape, DataType.FLOAT).castTo(dt);
    }

    private static final class FixedSyntheticTokenizer implements Tokenizer {
        private final int[] prompt;
        private final int eos;
        private final Map<String, Integer> vocabMap = new HashMap<>();

        FixedSyntheticTokenizer(int[] prompt, int eos) {
            this.prompt = prompt;
            this.eos = eos;
            for (int i = 0; i <= eos; i++) vocabMap.put("t" + i, i);
        }

        @Override
        public Encoding encode(String text, boolean addSpecialTokens) {
            String[] toks = new String[prompt.length];
            int[] mask = new int[prompt.length];
            for (int i = 0; i < prompt.length; i++) {
                toks[i] = "t" + prompt[i];
                mask[i] = 1;
            }
            return Encoding.builder().ids(prompt.clone()).tokens(toks).attentionMask(mask).build();
        }

        @Override
        public List<Encoding> encodeBatch(List<String> texts, boolean addSpecialTokens) {
            List<Encoding> out = new java.util.ArrayList<>();
            for (String t : texts) out.add(encode(t, addSpecialTokens));
            return out;
        }

        @Override public String decode(int[] ids, boolean skipSpecialTokens) { return Arrays.toString(ids); }

        @Override
        public List<String> decodeBatch(List<int[]> idsBatch, boolean skipSpecialTokens) {
            List<String> out = new java.util.ArrayList<>();
            for (int[] ids : idsBatch) out.add(decode(ids, skipSpecialTokens));
            return out;
        }

        @Override public int getVocabSize() { return eos + 1; }
        @Override public Integer getTokenId(String token) { return vocabMap.get(token); }
        @Override public String getToken(int id) { return (id >= 0 && id <= eos) ? ("t" + id) : null; }
        @Override public Map<String, Integer> getVocab() { return vocabMap; }
        @Override public int getPadTokenId() { return 0; }
        @Override public int getBosTokenId() { return 1; }
        @Override public int getEosTokenId() { return eos; }
        @Override public int getUnkTokenId() { return 0; }
        @Override public boolean isValid() { return true; }
        @Override public void close() {}
    }
}
