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

import com.google.gson.Gson;
import org.eclipse.deeplearning4j.llm.generation.DecoderInputBuilder;
import org.eclipse.deeplearning4j.llm.generation.GenerationPipeline;
import org.eclipse.deeplearning4j.llm.generation.ModelIOConfig;
import org.eclipse.deeplearning4j.llm.template.FamilyChatOptions;
import org.eclipse.deeplearning4j.llm.template.FamilyChatTemplates;
import org.eclipse.deeplearning4j.llm.template.FamilyMessage;
import org.eclipse.deeplearning4j.pipeline.PipelineLoader;
import org.eclipse.deeplearning4j.safetensors.SafeTensorsDtype;
import org.eclipse.deeplearning4j.safetensors.SafeTensorsPipelineLoader;
import org.eclipse.deeplearning4j.safetensors.architecture.Qwen4SafeTensorsBuilder;
import org.eclipse.deeplearning4j.safetensors.architecture.SafeTensorsArchitecture;
import org.eclipse.deeplearning4j.safetensors.architecture.SafeTensorsArchitectureRegistry;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.optimize.GraphOptimizer;
import org.nd4j.autodiff.samediff.serde.SDZSerializer;
import org.nd4j.ggml.architecture.ArchitectureConfig;
import org.nd4j.ggml.architecture.ArchitectureRegistry;
import org.nd4j.ggml.architecture.ModelArchitecture;
import org.nd4j.ggml.architecture.QuantizedLinear;
import org.nd4j.ggml.architecture.Qwen4Architecture;
import org.nd4j.ggml.architecture.Qwen4PleHasher;
import org.nd4j.ggml.convert.ConversionOptions;
import org.nd4j.ggml.format.GGMLDataType;
import org.nd4j.ggml.format.GGMLMetadata;
import org.nd4j.ggml.quantization.QuantizerFactory;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.api.ops.impl.transforms.custom.CausalConv1d;
import org.nd4j.linalg.api.ops.impl.transforms.custom.CausalConv1dWithPrefix;
import org.nd4j.linalg.api.ops.impl.transforms.custom.FusedMRoPE;
import org.nd4j.linalg.api.ops.impl.transforms.custom.GGMLDequantize;
import org.nd4j.linalg.api.ops.impl.transforms.custom.GroupedRmsNorm;
import org.nd4j.linalg.api.ops.impl.transforms.custom.HcCombine;
import org.nd4j.linalg.api.ops.impl.transforms.custom.HcGatedMean;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.indexing.NDArrayIndex;

import java.io.File;
import java.io.IOException;
import java.io.RandomAccessFile;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.channels.FileChannel;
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
import static org.junit.jupiter.api.Assertions.assertInstanceOf;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * End-to-end tests for Qwen4 operations, architecture, SafeTensors/FP8 import, packed INT4 weights,
 * PLE hashing, and chat template rendering.
 */
@DisplayName("Qwen4 Ops, Architecture, FP8, SafeTensors, and Chat Template")
public class TestQwen4OpsAndArchitecture {

    @BeforeEach
    void seed() {
        Nd4j.getRandom().setSeed(42);
        // GenerationPipeline.create() defaults to BenchmarkConfig.optimal(), which enables global cuBLAS TF32
        // on CUDA backends; reset to strict FP32 before each test so strict 1e-4 FP32 matmul parity tests
        // are independent of JUnit method execution order.
        Nd4j.getEnvironment().setCublasTf32Enabled(false);
    }

    @Test
    @DisplayName("Dilated causal_conv1d and causal_conv1d_with_prefix (K=4, dilation=3): reference + streaming parity")
    void testDilatedCausalConv1dPrefillAndDecode() {
        int batch = 2;
        int channels = 16;
        int seqLen = 10;
        int kernel = 4;
        int dilation = 3;
        int stateLen = (kernel - 1) * dilation; // 9

        INDArray x = Nd4j.randn(DataType.FLOAT, batch, seqLen, channels).muli(0.3f);
        INDArray w = Nd4j.randn(DataType.FLOAT, channels, kernel).muli(0.25f);
        INDArray b = Nd4j.randn(DataType.FLOAT, channels).muli(0.1f);
        INDArray initState = Nd4j.randn(DataType.FLOAT, batch, channels, stateLen).muli(0.2f);

        // Reference math: out[n, t, d] = silu(b[d] + sum_{k=0..K-1} w[d, k] * src[t - (K-1-k)*dilation])
        INDArray expectedOut = Nd4j.zeros(DataType.FLOAT, batch, seqLen, channels);
        INDArray expectedState = Nd4j.zeros(DataType.FLOAT, batch, channels, stateLen);
        INDArray expectedPrefix = Nd4j.zeros(DataType.FLOAT, seqLen, batch, channels, stateLen);

        for (int n = 0; n < batch; n++) {
            for (int d = 0; d < channels; d++) {
                float biasVal = b.getFloat(d);
                for (int t = 0; t < seqLen; t++) {
                    float acc = biasVal;
                    for (int k = 0; k < kernel; k++) {
                        int kk = kernel - 1 - k;
                        int srcT = t - kk * dilation;
                        float xVal = srcT >= 0
                                ? x.getFloat(n, srcT, d)
                                : initState.getFloat(n, d, stateLen + srcT);
                        acc += xVal * w.getFloat(d, k);
                    }
                    float silu = (float) (acc / (1.0 + Math.exp(-acc)));
                    expectedOut.putScalar(new int[]{n, t, d}, silu);

                    // Prefix checkpoint after step t (effective length t+1)
                    for (int s = 0; s < stateLen; s++) {
                        int srcT = (t + 1) - stateLen + s;
                        float val = srcT >= 0
                                ? x.getFloat(n, srcT, d)
                                : initState.getFloat(n, d, stateLen + srcT);
                        expectedPrefix.putScalar(new int[]{t, n, d, s}, val);
                    }
                }
                for (int s = 0; s < stateLen; s++) {
                    int srcT = seqLen - stateLen + s;
                    float val = srcT >= 0
                            ? x.getFloat(n, srcT, d)
                            : initState.getFloat(n, d, stateLen + srcT);
                    expectedState.putScalar(new int[]{n, d, s}, val);
                }
            }
        }

        // 1. Single-shot CausalConv1dWithPrefix
        SameDiff sdPrefix = SameDiff.create();
        SDVariable xVar = sdPrefix.placeHolder("x", DataType.FLOAT, -1, -1, channels);
        SDVariable wVar = sdPrefix.constant("w", w);
        SDVariable bVar = sdPrefix.constant("b", b);
        SDVariable sVar = sdPrefix.placeHolder("state", DataType.FLOAT, -1, channels, stateLen);
        SDVariable lenVar = sdPrefix.placeHolder("actual_len", DataType.INT64);
        SDVariable[] prefixOuts = new CausalConv1dWithPrefix(
                sdPrefix, xVar, wVar, bVar, sVar, lenVar, 1, 0, dilation).outputVariables();
        sdPrefix.updateVariableNameAndReference(prefixOuts[0], "y");
        sdPrefix.updateVariableNameAndReference(prefixOuts[1], "state_out");
        sdPrefix.updateVariableNameAndReference(prefixOuts[2], "prefix_out");
        Map<String, INDArray> res = sdPrefix.output(
                Map.of("x", x, "state", initState, "actual_len", Nd4j.scalar(DataType.INT64, (long) seqLen)),
                "y", "state_out", "prefix_out");

        assertArrayEquals(new long[]{batch, seqLen, channels}, res.get("y").shape());
        assertArrayEquals(new long[]{batch, channels, stateLen}, res.get("state_out").shape());
        assertArrayEquals(new long[]{seqLen, batch, channels, stateLen}, res.get("prefix_out").shape());
        assertClose(expectedOut, res.get("y"), 1e-4f, "dilated causal_conv1d_with_prefix y");
        assertClose(expectedState, res.get("state_out"), 1e-5f, "dilated causal_conv1d_with_prefix state_out");
        assertClose(expectedPrefix, res.get("prefix_out"), 1e-5f, "dilated causal_conv1d_with_prefix prefix_out");

        // 2. Chunked prefill + step-by-step decode using CausalConv1d must match single-shot exactly
        SameDiff sdStream = SameDiff.create();
        SDVariable sx = sdStream.placeHolder("x", DataType.FLOAT, -1, -1, channels);
        SDVariable sw = sdStream.constant("w", w);
        SDVariable sb = sdStream.constant("b", b);
        SDVariable ss = sdStream.placeHolder("state", DataType.FLOAT, -1, channels, stateLen);
        SDVariable[] streamOuts = new CausalConv1d(
                sdStream, sx, sw, sb, ss, null, 1, 0, dilation).outputVariables();
        sdStream.updateVariableNameAndReference(streamOuts[0], "y");
        sdStream.updateVariableNameAndReference(streamOuts[1], "state_out");

        int[] chunks = new int[]{4, 1, 1, 1, 3};
        INDArray curState = initState.dup();
        int offset = 0;
        for (int chunk : chunks) {
            INDArray xChunk = x.get(NDArrayIndex.all(), NDArrayIndex.interval(offset, offset + chunk), NDArrayIndex.all()).dup();
            Map<String, INDArray> step = sdStream.output(Map.of("x", xChunk, "state", curState), "y", "state_out");
            INDArray expectedChunk = expectedOut.get(
                    NDArrayIndex.all(), NDArrayIndex.interval(offset, offset + chunk), NDArrayIndex.all());
            assertClose(expectedChunk, step.get("y"), 1e-4f, "streaming chunk at offset " + offset);
            curState = step.get("state_out");
            offset += chunk;
        }
        assertClose(expectedState, curState, 1e-5f, "final streaming conv state");
    }

    @Test
    @DisplayName("Partial interleaved M-RoPE (head_dim=256 and 128, sections=[11,11,10], rotary_dim=64)")
    void testPartialInterleavedMRoPE() {
        for (int headDim : new int[]{256, 128}) {
            int batch = 1;
            int seqLen = 5;
            int numHeads = 4;
            int secT = 11;
            int secH = 11;
            int secW = 10;
            int halfRot = secT + secH + secW; // 32
            int rotaryDim = halfRot * 2;      // 64
            double base = 10_000_000.0;

            INDArray x = Nd4j.randn(DataType.FLOAT, batch, seqLen, numHeads, headDim);
            INDArray posT = Nd4j.createFromArray(new long[][]{{0, 1, 2, 3, 4}});
            INDArray posH = Nd4j.createFromArray(new long[][]{{0, 0, 1, 2, 3}});
            INDArray posW = Nd4j.createFromArray(new long[][]{{0, 1, 1, 0, 2}});

            SameDiff sd = SameDiff.create();
            SDVariable xVar = sd.placeHolder("x", DataType.FLOAT, -1, -1, numHeads, headDim);
            SDVariable ptVar = sd.placeHolder("pt", DataType.INT64, -1, -1);
            SDVariable phVar = sd.placeHolder("ph", DataType.INT64, -1, -1);
            SDVariable pwVar = sd.placeHolder("pw", DataType.INT64, -1, -1);
            SDVariable outVar = new FusedMRoPE(sd, xVar, ptVar, phVar, pwVar,
                    secT, secH, secW, true, base).outputVariable();
            sd.updateVariableNameAndReference(outVar, "out");
            INDArray actual = sd.outputSingle(Map.of("x", x, "pt", posT, "ph", posH, "pw", posW), "out");

            // Reference calculation
            INDArray expected = x.dup();
            int hBound = secH * 3;
            int wBound = secW * 3;
            for (int b = 0; b < batch; b++) {
                for (int s = 0; s < seqLen; s++) {
                    long pt = posT.getLong(b, s);
                    long ph = posH.getLong(b, s);
                    long pw = posW.getLong(b, s);
                    for (int h = 0; h < numHeads; h++) {
                        for (int p = 0; p < halfRot; p++) {
                            long pVal;
                            if (p % 3 == 1 && p < hBound) {
                                pVal = ph;
                            } else if (p % 3 == 2 && p < wBound) {
                                pVal = pw;
                            } else {
                                pVal = pt;
                            }
                            double angle = pVal / Math.pow(base, (2.0 * p) / (double) rotaryDim);
                            float cos = (float) Math.cos(angle);
                            float sin = (float) Math.sin(angle);
                            float x1 = x.getFloat(b, s, h, p);
                            float x2 = x.getFloat(b, s, h, p + halfRot);
                            expected.putScalar(new int[]{b, s, h, p}, x1 * cos - x2 * sin);
                            expected.putScalar(new int[]{b, s, h, p + halfRot}, x2 * cos + x1 * sin);
                        }
                        // Unrotated pass-through tail [rotaryDim..headDim) must remain untouched
                        for (int d = rotaryDim; d < headDim; d++) {
                            assertEquals(x.getFloat(b, s, h, d), actual.getFloat(b, s, h, d), 0.0f,
                                    "Unrotated tail channel " + d + " modified for headDim=" + headDim);
                        }
                    }
                }
            }
            assertClose(expected, actual, 1e-4f, "partial interleaved M-RoPE headDim=" + headDim);
        }
    }

    @Test
    @DisplayName("Block-wise FP8 QuantizedLinear supports divisible [128, 128] and non-divisible blocks")
    void testBlockWiseFp8QuantizedLinear() {
        // Case 1: divisible [128, 128]
        verifyBlockFp8Matmul(2, 3, 256, 256, 128, 128);
        // Case 2: non-divisible [4, 4] over [10, 14]
        verifyBlockFp8Matmul(1, 2, 10, 14, 4, 4);
    }

    private void verifyBlockFp8Matmul(int batch, int seq, int n, int k, int blockN, int blockK) {
        int nb = (n + blockN - 1) / blockN;
        int kb = (k + blockK - 1) / blockK;

        INDArray x = Nd4j.randn(DataType.FLOAT, batch, seq, k).muli(0.25f);
        INDArray wFp8 = Nd4j.randn(DataType.FLOAT, n, k).muli(2.0f).castTo(DataType.FLOAT8);
        INDArray scaleInv = Nd4j.rand(DataType.FLOAT, nb, kb).addi(0.1f);

        // Reference dequantization
        INDArray wFloat = wFp8.castTo(DataType.FLOAT);
        INDArray wRef = Nd4j.zeros(DataType.FLOAT, n, k);
        for (int i = 0; i < n; i++) {
            for (int j = 0; j < k; j++) {
                wRef.putScalar(new int[]{i, j}, wFloat.getFloat(i, j) * scaleInv.getFloat(i / blockN, j / blockK));
            }
        }
        INDArray expected = x.reshape(batch * seq, k).mmul(wRef.transpose()).reshape(batch, seq, n);

        Map<String, INDArray> weights = new HashMap<>();
        weights.put("blk.0.test.weight", wFp8);
        weights.put("blk.0.test.weight" + QuantizedLinear.FP8_BLOCK_SCALE, scaleInv);
        weights.put("blk.0.test.weight" + QuantizedLinear.FP8_BLOCK_SIZE, Nd4j.createFromArray(new long[]{blockN, blockK}));

        SameDiff sd = SameDiff.create();
        SDVariable xVar = sd.placeHolder("x", DataType.FLOAT, -1, -1, k);
        SDVariable wVar = sd.var("test.weight", wFp8);
        QuantizedLinear.matMul(sd, "out", xVar, wVar, weights, "blk.0.test.weight", DataType.FLOAT);
        INDArray actual = sd.outputSingle(Map.of("x", x), "out");

        assertClose(expected, actual, 1e-4f, "block FP8 matmul [" + n + "," + k + "] block=[" + blockN + "," + blockK + "]");
    }

    @Test
    @DisplayName("Qwen4PleHasher: deterministic SplitMix64 multipliers, prime vocabs, EOS cut, streaming parity")
    void testQwen4PleHasherParity() {
        ArchitectureConfig cfg = ArchitectureConfig.builder()
                .vocabSize(248320)
                .pleNgramSize(3)
                .pleHeadsPerNgram(8)
                .pleEosTokenId(248044)
                .build();
        Qwen4PleHasher hasher = Qwen4PleHasher.fromConfig(cfg, 1000L, Qwen4PleHasher.DEFAULT_SEED, 0);
        assertEquals(16, hasher.getTotalHeads());
        assertEquals(3, hasher.getMultipliers().length);
        for (long m : hasher.getMultipliers()) {
            assertTrue(m > 0 && (m & 1L) == 1L, "Multiplier must be positive odd: " + m);
        }
        for (long v : hasher.getHeadVocabSizes()) {
            assertTrue(Qwen4PleHasher.isPrime(v) && v >= 1000L, "Head vocab size must be prime >= base: " + v);
        }

        // Test EOS reset: token 248044 at position 2 should NOT cut its own context,
        // but token at position 3 sees EOS as its immediate predecessor (cut=true -> [t3, eos, eos]).
        long[][] tokens = new long[][]{{10, 20, 248044, 30, 40, 50}};
        INDArray singleShot = hasher.computeHashIds(tokens, null, false);
        assertArrayEquals(new long[]{1, 6, 16}, singleShot.shape());

        // Compare position 3 against a fresh sequence starting at [30] (whose predecessors are all EOS)
        INDArray fresh30 = hasher.computeHashIds(new long[][]{{30}}, null, false);
        for (int h = 0; h < 16; h++) {
            assertEquals(fresh30.getLong(0, 0, h), singleShot.getLong(0, 3, h),
                    "Post-EOS token must match start-of-sequence hash at head " + h);
        }

        // Streaming chunked prefill (2) + decode (1, 1, 1, 1) must match single-shot bit-for-bit
        long[][] history = new long[1][];
        INDArray part1 = hasher.computeHashIds(new long[][]{{10, 20}}, history, true);
        for (int t = 0; t < 2; t++) {
            for (int h = 0; h < 16; h++) {
                assertEquals(singleShot.getLong(0, t, h), part1.getLong(0, t, h));
            }
        }
        for (int t = 2; t < 6; t++) {
            INDArray step = hasher.computeHashIds(new long[][]{{tokens[0][t]}}, history, true);
            for (int h = 0; h < 16; h++) {
                assertEquals(singleShot.getLong(0, t, h), step.getLong(0, 0, h),
                        "Streaming PLE hash mismatch at pos=" + t + " head=" + h);
            }
        }
    }

    @Test
    @DisplayName("Qwen4Architecture: registry, MoE + HC + GDN(sigmoid) + QSA + PLE + MTP, and Dense prefill+decode")
    void testQwen4ArchitectureDenseAndMoeAndMtp() {
        // Verify registry detection for all variants
        for (String name : new String[]{"qwen4exp", "qwen4", "qwen4_moe", "qwen4_exp"}) {
            GGMLMetadata meta = GGMLMetadata.builder().architecture(name).build();
            ModelArchitecture detected = ArchitectureRegistry.detectArchitecture(meta);
            assertInstanceOf(Qwen4Architecture.class, detected, "Variant " + name);
        }

        // 1. Synthetic Qwen4 MoE (2 layers: layer 0 = GDN + PLE, layer 1 = QSA + MoE, plus 1 MTP layer)
        int hidden = 32;
        int hc = 2;
        int hcLowRank = 16;
        int vocab = 64;
        int numHeads = 4;
        int numKvHeads = 2;
        int headDim = 16;
        int rotaryDim = 8;
        int idxHeads = 2;
        int idxDim = 16;
        int compressRatio = 2;
        int budget = 4; // topKBlocks = 2 -> with maxKvLen=8 (4 blocks), QSA actively prunes blocks!
        int gdnKeyHeads = 2;
        int gdnValHeads = 4;
        int gdnHeadDim = 8;
        int gdnConvK = 4;
        int pleNgramSize = 3;
        int pleHeadsPerNgram = 2; // totalHeads = 4
        int pleHeadDim = 8;
        int pleEmbedDim = 32;
        int pleConvK = 4;
        int pleTableRows = 128;
        int numExperts = 4;
        int numExpertsPerTok = 2;
        int moeInter = 16;
        int sharedInter = 16;

        ArchitectureConfig moeCfg = ArchitectureConfig.builder()
                .numLayers(2)
                .numMtpLayers(1)
                .hiddenSize(hidden)
                .intermediateSize(moeInter)
                .numAttentionHeads(numHeads)
                .numKVHeads(numKvHeads)
                .headDim(headDim)
                .vocabSize(vocab)
                .contextLength(64)
                .layerNormEpsilon(1e-6f)
                .ropeFreqBase(10_000_000.0f)
                .ropeDimensionCount(rotaryDim)
                .ropeType(1)
                .useRmsNorm(true)
                .useSwiGLU(true)
                .useRotaryEmbeddings(true)
                .decoderOnly(true)
                .layerTypes(List.of("linear_attention", "full_attention"))
                .ssmGroupCount(gdnKeyHeads)
                .gdnOutputGateType("sigmoid")
                .hyperConnectionCount(hc)
                .hyperConnectionLowRank(hcLowRank)
                .indexerNumHeads(idxHeads)
                .indexerKvHeads(1)
                .indexerHeadDim(idxDim)
                .indexerBudget(budget)
                .indexerCompressRatio(compressRatio)
                .pleLayerIds(List.of(0))
                .pleEmbedDim(pleEmbedDim)
                .pleConvKernelSize(pleConvK)
                .pleNgramSize(pleNgramSize)
                .pleHeadsPerNgram(pleHeadsPerNgram)
                .pleEosTokenId(0)
                .pleLayerMultipliers(List.of(3L, 5L, 7L))
                .pleHeadOffsets(List.of(0L, 32L, 64L, 96L))
                .pleHeadVocabSizes(List.of(31L, 31L, 31L, 31L))
                .numExperts(numExperts)
                .numExpertsPerToken(numExpertsPerTok)
                .expertFeedForwardLength(moeInter)
                .sharedIntermediateSize(sharedInter)
                .expertWeightsNorm(true)
                .expertGatingFunc(ArchitectureConfig.EXPERT_GATING_SOFTMAX)
                .build();

        Map<String, INDArray> weights = buildSyntheticQwen4Weights(
                moeCfg, gdnKeyHeads, gdnValHeads, gdnHeadDim, gdnConvK, pleTableRows, pleHeadDim, true);

        Qwen4Architecture arch = new Qwen4Architecture();
        SameDiff sd = arch.buildGraph(moeCfg, weights, ConversionOptions.forInference());

        // Verify recurrent state auto-discovery (GDN + GDN conv + PLE dilated conv!)
        ModelIOConfig io = ModelIOConfig.discover(sd);
        List<ModelIOConfig.RecurrentStatePair> pairs = ModelIOConfig.findRecurrentStatePairs(sd, io);
        assertEquals(3, pairs.size(), "Expected GDN state, GDN conv state, and PLE dilated conv state: " + pairs);
        long[] pleStateShape = GenerationPipeline.deriveRecurrentStateShape(sd, Qwen4Architecture.PLE_CONV_STATE_PREFIX + 0);
        assertArrayEquals(new long[]{1, (long) hc * hidden, (long) (pleConvK - 1) * pleNgramSize}, pleStateShape,
                "PLE dilated conv state must be [1, hc*D, (K-1)*dilation]");

        // Prefill S=6 into maxKvLen=8 buffer (4 blocks of size 2 > topKBlocks=2 -> exercises active QSA pruning)
        int prefillLen = 6;
        int maxKvLen = 8;
        INDArray promptIds = Nd4j.createFromArray(new long[][]{{1, 5, 12, 3, 7, 9}});
        Qwen4PleHasher hasher = Qwen4PleHasher.fromConfig(moeCfg);
        long[][] pleHist = new long[1][];
        INDArray pleIds = hasher.computeHashIds(promptIds, pleHist, true);

        Map<String, INDArray> feed = new HashMap<>();
        feed.put("input_ids", promptIds);
        feed.put("position_offset", Nd4j.scalar(DataType.INT64, 0L));
        feed.put("cache_position", Nd4j.scalar(DataType.INT64, 0L));
        feed.put("actual_sequence_length", Nd4j.scalar(DataType.INT64, (long) prefillLen));
        feed.put("_causal_mask", DecoderInputBuilder.buildInGraphCausalMask(prefillLen, maxKvLen, DataType.FLOAT));
        feed.put(Qwen4Architecture.PLE_NGRAM_IDS_INPUT, pleIds);
        feed.put("past_gdn_state.0", Nd4j.zeros(DataType.FLOAT, 1, gdnValHeads, gdnHeadDim, gdnHeadDim));
        feed.put("past_conv_state.0", Nd4j.zeros(DataType.FLOAT, 1, 2 * gdnKeyHeads * gdnHeadDim + gdnValHeads * gdnHeadDim, gdnConvK - 1));
        feed.put(Qwen4Architecture.PLE_CONV_STATE_PREFIX + 0, Nd4j.zeros(DataType.FLOAT, 1, hc * hidden, (pleConvK - 1) * pleNgramSize));
        feed.put("past_key_values.1.key", Nd4j.zeros(DataType.FLOAT, 1, maxKvLen, numKvHeads, headDim));
        feed.put("past_key_values.1.value", Nd4j.zeros(DataType.FLOAT, 1, maxKvLen, numKvHeads, headDim));
        feed.put(Qwen4Architecture.QSA_K_CACHE_PREFIX + 1, Nd4j.zeros(DataType.FLOAT, 1, maxKvLen, idxDim));

        Map<String, INDArray> prefillOut = sd.output(feed,
                "lm_logits", "lm_logits_last", "target_hidden_states",
                "gdn_state_out_0", "conv_state_out_0", Qwen4Architecture.PLE_CONV_STATE_OUT_PREFIX + 0,
                Qwen4Architecture.QSA_K_CACHE_OUT_PREFIX + 1);

        assertArrayEquals(new long[]{1, prefillLen, vocab}, prefillOut.get("lm_logits").shape());
        assertArrayEquals(new long[]{1, 1, vocab}, prefillOut.get("lm_logits_last").shape());
        assertArrayEquals(new long[]{1, prefillLen, hc * hidden}, prefillOut.get("target_hidden_states").shape());
        assertAllFinite(prefillOut.get("lm_logits"), "Qwen4 MoE prefill lm_logits");
        assertAllFinite(prefillOut.get("target_hidden_states"), "Qwen4 MoE target_hidden_states");

        // Run a single decode step (pos=6) carrying all recurrent + QSA + KV states
        INDArray nextTok = Nd4j.createFromArray(new long[][]{{11}});
        Map<String, INDArray> decodeFeed = new HashMap<>();
        decodeFeed.put("input_ids", nextTok);
        decodeFeed.put("position_offset", Nd4j.scalar(DataType.INT64, (long) prefillLen));
        decodeFeed.put("cache_position", Nd4j.scalar(DataType.INT64, (long) prefillLen));
        decodeFeed.put("actual_sequence_length", Nd4j.scalar(DataType.INT64, 1L));
        decodeFeed.put("_causal_mask", DecoderInputBuilder.buildInGraphDecodeMask(prefillLen, maxKvLen, DataType.FLOAT));
        decodeFeed.put(Qwen4Architecture.PLE_NGRAM_IDS_INPUT, hasher.computeHashIds(nextTok, pleHist, true));
        decodeFeed.put("past_gdn_state.0", prefillOut.get("gdn_state_out_0"));
        decodeFeed.put("past_conv_state.0", prefillOut.get("conv_state_out_0"));
        decodeFeed.put(Qwen4Architecture.PLE_CONV_STATE_PREFIX + 0, prefillOut.get(Qwen4Architecture.PLE_CONV_STATE_OUT_PREFIX + 0));
        decodeFeed.put("past_key_values.1.key", feed.get("past_key_values.1.key"));
        decodeFeed.put("past_key_values.1.value", feed.get("past_key_values.1.value"));
        decodeFeed.put(Qwen4Architecture.QSA_K_CACHE_PREFIX + 1, prefillOut.get(Qwen4Architecture.QSA_K_CACHE_OUT_PREFIX + 1));

        INDArray decodeLogits = sd.outputSingle(decodeFeed, "lm_logits_last");
        assertArrayEquals(new long[]{1, 1, vocab}, decodeLogits.shape());
        assertAllFinite(decodeLogits, "Qwen4 MoE decode logits");

        // Execute bundled NextN MTP predictor branch
        Map<String, INDArray> mtpFeed = new HashMap<>();
        mtpFeed.put("mtp_input_ids", nextTok);
        mtpFeed.put("mtp_target_hidden_states",
                prefillOut.get("target_hidden_states").get(NDArrayIndex.all(), NDArrayIndex.interval(prefillLen - 1, prefillLen), NDArrayIndex.all()).dup());
        mtpFeed.put("mtp_position_offset", Nd4j.scalar(DataType.INT64, (long) prefillLen));
        mtpFeed.put("mtp_cache_position", Nd4j.scalar(DataType.INT64, 0L));
        mtpFeed.put("mtp_causal_mask", DecoderInputBuilder.buildInGraphDecodeMask(0, maxKvLen, DataType.FLOAT));
        mtpFeed.put("mtp_past_key_values.0.key", Nd4j.zeros(DataType.FLOAT, 1, maxKvLen, numKvHeads, headDim));
        mtpFeed.put("mtp_past_key_values.0.value", Nd4j.zeros(DataType.FLOAT, 1, maxKvLen, numKvHeads, headDim));
        mtpFeed.put("mtp_past_qsa_k_cache", Nd4j.zeros(DataType.FLOAT, 1, maxKvLen, idxDim));
        Map<String, INDArray> mtpOut = sd.output(mtpFeed,
                "mtp_logits", "mtp_hidden_states", "mtp_key_states", "mtp_value_states");
        assertArrayEquals(new long[]{1, 1, vocab}, mtpOut.get("mtp_logits").shape());
        assertArrayEquals(new long[]{1, 1, hc * hidden}, mtpOut.get("mtp_hidden_states").shape());
        assertAllFinite(mtpOut.get("mtp_logits"), "Qwen4 MTP logits");

        // 2. Synthetic Qwen4 Dense (no MoE, no PLE, no MTP)
        ArchitectureConfig denseCfg = ArchitectureConfig.builder()
                .numLayers(2)
                .numMtpLayers(0)
                .hiddenSize(hidden)
                .intermediateSize(48)
                .numAttentionHeads(numHeads)
                .numKVHeads(numKvHeads)
                .headDim(headDim)
                .vocabSize(vocab)
                .contextLength(64)
                .layerNormEpsilon(1e-6f)
                .ropeFreqBase(10_000_000.0f)
                .ropeDimensionCount(rotaryDim)
                .ropeType(1)
                .useRmsNorm(true)
                .useSwiGLU(true)
                .useRotaryEmbeddings(true)
                .decoderOnly(true)
                .layerTypes(List.of("linear_attention", "full_attention"))
                .ssmGroupCount(gdnKeyHeads)
                .gdnOutputGateType("sigmoid")
                .hyperConnectionCount(hc)
                .hyperConnectionLowRank(hcLowRank)
                .indexerNumHeads(idxHeads)
                .indexerKvHeads(1)
                .indexerHeadDim(idxDim)
                .indexerBudget(budget)
                .indexerCompressRatio(compressRatio)
                .build();
        Map<String, INDArray> denseWeights = buildSyntheticQwen4Weights(
                denseCfg, gdnKeyHeads, gdnValHeads, gdnHeadDim, gdnConvK, 0, 0, false);
        SameDiff sdDense = arch.buildGraph(denseCfg, denseWeights, ConversionOptions.forInference());
        Map<String, INDArray> denseFeed = new HashMap<>();
        denseFeed.put("input_ids", promptIds);
        denseFeed.put("position_offset", Nd4j.scalar(DataType.INT64, 0L));
        denseFeed.put("cache_position", Nd4j.scalar(DataType.INT64, 0L));
        denseFeed.put("actual_sequence_length", Nd4j.scalar(DataType.INT64, (long) prefillLen));
        denseFeed.put("_causal_mask", DecoderInputBuilder.buildInGraphCausalMask(prefillLen, maxKvLen, DataType.FLOAT));
        denseFeed.put("past_gdn_state.0", Nd4j.zeros(DataType.FLOAT, 1, gdnValHeads, gdnHeadDim, gdnHeadDim));
        denseFeed.put("past_conv_state.0", Nd4j.zeros(DataType.FLOAT, 1, 2 * gdnKeyHeads * gdnHeadDim + gdnValHeads * gdnHeadDim, gdnConvK - 1));
        denseFeed.put("past_key_values.1.key", Nd4j.zeros(DataType.FLOAT, 1, maxKvLen, numKvHeads, headDim));
        denseFeed.put("past_key_values.1.value", Nd4j.zeros(DataType.FLOAT, 1, maxKvLen, numKvHeads, headDim));
        denseFeed.put(Qwen4Architecture.QSA_K_CACHE_PREFIX + 1, Nd4j.zeros(DataType.FLOAT, 1, maxKvLen, idxDim));
        INDArray denseLogits = sdDense.outputSingle(denseFeed, "lm_logits_last");
        assertArrayEquals(new long[]{1, 1, vocab}, denseLogits.shape());
        assertAllFinite(denseLogits, "Qwen4 Dense logits");
    }

    @Test
    @DisplayName("Qwen4Architecture accepts runtime-packed INT4 (Q8_0/Q4_K BYTE + .__q__) linear weights everywhere")
    void testQwen4PackedInt4Weights() {
        // Use widths divisible by 256 so every 2D linear is Q4_K-packable
        int hidden = 256;
        int hc = 2;
        int hcLowRank = 256;
        int vocab = 64;
        int numHeads = 4;
        int numKvHeads = 2;
        int headDim = 64;
        int idxHeads = 2;
        int idxDim = 64;
        int gdnKeyHeads = 4;
        int gdnValHeads = 4;
        int gdnHeadDim = 64;

        ArchitectureConfig cfg = ArchitectureConfig.builder()
                .numLayers(2)
                .hiddenSize(hidden)
                .intermediateSize(256)
                .numAttentionHeads(numHeads)
                .numKVHeads(numKvHeads)
                .headDim(headDim)
                .vocabSize(vocab)
                .contextLength(32)
                .layerNormEpsilon(1e-6f)
                .ropeFreqBase(10_000_000.0f)
                .ropeDimensionCount(16)
                .ropeType(1)
                .layerTypes(List.of("linear_attention", "full_attention"))
                .ssmGroupCount(gdnKeyHeads)
                .gdnOutputGateType("sigmoid")
                .hyperConnectionCount(hc)
                .hyperConnectionLowRank(hcLowRank)
                .indexerNumHeads(idxHeads)
                .indexerKvHeads(1)
                .indexerHeadDim(idxDim)
                .indexerBudget(16)
                .indexerCompressRatio(4)
                .pleLayerIds(List.of(0))
                .pleEmbedDim(256)
                .pleConvKernelSize(4)
                .pleNgramSize(3)
                .pleHeadsPerNgram(2)
                .pleEosTokenId(0)
                .pleLayerMultipliers(List.of(3L, 5L, 7L))
                .pleHeadOffsets(List.of(0L, 16L, 32L, 48L))
                .pleHeadVocabSizes(List.of(13L, 13L, 13L, 13L))
                .build();

        Map<String, INDArray> dense = buildSyntheticQwen4Weights(
                cfg, gdnKeyHeads, gdnValHeads, gdnHeadDim, 4, 64, 64, false);
        Map<String, INDArray> packed = new LinkedHashMap<>();
        int packedCount = 0;
        for (Map.Entry<String, INDArray> e : dense.entrySet()) {
            String k = e.getKey();
            INDArray v = e.getValue();
            if (k.endsWith(".weight") && v.rank() == 2
                    && !k.contains("embd") && !k.contains("norm") && !k.contains("conv1d")
                    && v.size(1) % 256 == 0) {
                byte[] qBytes = QuantizerFactory.quantize(v, GGMLDataType.GGML_TYPE_Q4_K);
                packed.put(k, Nd4j.createFromArray(qBytes));
                packed.put(k + ".__q__", Nd4j.createFromArray(
                        (long) GGMLDataType.GGML_TYPE_Q4_K.toGgmlQuantType(), v.size(0), v.size(1)));
                packedCount++;
            } else {
                packed.put(k, v);
            }
        }
        assertTrue(packedCount >= 18, "Expected >= 18 packed 2D linear weights in Qwen4, got " + packedCount);

        SameDiff sd = new Qwen4Architecture().buildGraph(cfg, packed, ConversionOptions.forInference());
        long qMatmulOps = Arrays.stream(sd.ops()).filter(op -> "ggml_qmatmul".equals(op.opName())).count();
        assertTrue(qMatmulOps >= 18, "Every packed 2D linear must lower to ggml_qmatmul, got " + qMatmulOps);
    }

    @Test
    @DisplayName("Qwen4 Packed PLE Table: dynamic 2-iArg ggml_dequantize matches static decode across prefill (S=4) and decode (S=1)")
    void testQwen4PackedPleGatherDynamicDequantize() {
        final int numRows = 64;
        final int headDim = 128; // 4 blocks of 32 elems (IQ4_NL / Q4_0: 18 bytes/block -> 72 bytes/row)
        final int rowBytes = (headDim / 32) * 18;
        final int totalHeads = 4;

        // Deterministic synthetic IQ4_NL packed bytes with valid non-NaN FP16 block scales (0x3800 = 0.5f).
        byte[] rawBytes = new byte[numRows * rowBytes];
        for (int r = 0; r < numRows; r++) {
            for (int b = 0; b < headDim / 32; b++) {
                int base = r * rowBytes + b * 18;
                rawBytes[base] = 0x00;
                rawBytes[base + 1] = 0x38; // FP16 0.5
                for (int j = 0; j < 16; j++) {
                    rawBytes[base + 2 + j] = (byte) ((r * 7 + b * 3 + j) & 0xFF);
                }
            }
        }
        INDArray packedFlat = Nd4j.create(DataType.UINT8, new long[]{(long) numRows * rowBytes}, 'c');
        for (int i = 0; i < rawBytes.length; i++) {
            packedFlat.putScalar(i, rawBytes[i] & 0xFF);
        }
        INDArray packedTable = packedFlat.reshape('c', numRows, rowBytes).dup('c');

        // Reference: static 1D dequantize of entire table -> [numRows, headDim] BFLOAT16
        INDArray denseRef = Nd4j.exec(new GGMLDequantize(packedFlat, GGMLDequantize.QUANT_IQ4_NL, DataType.BFLOAT16,
                new long[]{numRows, headDim}))[0];

        // Dynamic SameDiff graph: gather([numRows, rowBytes] UINT8, ids[B, S, H], 0) -> ggml_dequantize(2 iArgs)
        SameDiff sd = SameDiff.create();
        SDVariable ids = sd.placeHolder("ids", DataType.INT64, -1, -1, totalHeads);
        SDVariable tableVar = sd.var("ple_table", packedTable);
        SDVariable gatheredRaw = sd.gather("ple_raw", tableVar, ids, 0);
        SDVariable decoded = new GGMLDequantize(sd, gatheredRaw, GGMLDequantize.QUANT_IQ4_NL, DataType.BFLOAT16)
                .outputVariable();
        String outName = decoded.name();

        for (int seq : new int[]{4, 1}) {
            long[] idxData = new long[seq * totalHeads];
            for (int i = 0; i < idxData.length; i++) {
                idxData[i] = (i * 11 + seq) % numRows;
            }
            INDArray idsArr = Nd4j.createFromArray(idxData).reshape('c', 1, seq, totalHeads);
            Map<String, INDArray> out = sd.output(Map.of("ids", idsArr), outName);
            INDArray actual = out.get(outName);
            assertArrayEquals(new long[]{1, seq, totalHeads, headDim}, actual.shape(),
                    "Dynamic 2-iArg ggml_dequantize shape mismatch for seq=" + seq);
            assertEquals(DataType.BFLOAT16, actual.dataType());

            INDArray expected = Nd4j.exec(DynamicCustomOp.builder("gather")
                    .addInputs(denseRef, idsArr)
                    .addIntegerArguments(0)
                    .build())[0];
            assertArrayEquals(expected.castTo(DataType.FLOAT).data().asFloat(),
                    actual.castTo(DataType.FLOAT).data().asFloat(), 0.0f,
                    "Dynamic gather+ggml_dequantize must match static dense gather bit-for-bit for seq=" + seq);
        }
    }

    @Test
    @DisplayName("Qwen4 GGUF: fused ssm_beta_alpha.weight + attn_qkv_gate.weight + embedded PLE constants + QSA recurrent discovery")
    void testQwen4GgufFusedBetaAlphaAndPerHeadPle() {
        int D = 16;
        int hc = 2;
        int hcD = hc * D;
        int lo = 8;
        int H = 2, Hkv = 1, headDim = 8;
        int gdnKeyHeads = 1, gdnValHeads = 2, gdnHeadDim = 8, gdnConvK = 4;
        int idxH = 2, idxD = 8;
        int pleNgramSize = 3, pleHeadsPerNgram = 2;
        int totalPleHeads = (pleNgramSize - 1) * pleHeadsPerNgram; // 4
        int pleHeadDim = 8;
        int pleEmbedDim = totalPleHeads * pleHeadDim; // 32
        int vocab = 32;

        ArchitectureConfig cfg = ArchitectureConfig.builder()
                .numLayers(2)
                .numMtpLayers(0)
                .hiddenSize(D)
                .intermediateSize(16)
                .numAttentionHeads(H)
                .numKVHeads(Hkv)
                .headDim(headDim)
                .vocabSize(vocab)
                .contextLength(32)
                .layerNormEpsilon(1e-6f)
                .useRotaryEmbeddings(true)
                .ropeFreqBase(10000.0f)
                .ropeDimensionCount(8)
                .layerTypes(List.of("linear_attention", "full_attention"))
                .ssmGroupCount(gdnKeyHeads)
                .gdnOutputGateType("sigmoid")
                .hyperConnectionCount(hc)
                .hyperConnectionLowRank(lo)
                .indexerNumHeads(idxH)
                .indexerKvHeads(1)
                .indexerHeadDim(idxD)
                .indexerBudget(8)
                .indexerCompressRatio(2)
                .pleLayerIds(List.of(1))
                .pleEmbedDim(pleEmbedDim)
                .pleConvKernelSize(4)
                .pleNgramSize(pleNgramSize)
                .pleHeadsPerNgram(pleHeadsPerNgram)
                .pleEosTokenId(0)
                .build();

        Map<String, INDArray> w = new LinkedHashMap<>();
        w.put("token_embd.weight", rand(vocab, D));
        w.put("output_hc_norm.weight", Nd4j.ones(DataType.FLOAT, hcD));
        w.put("output_hc_down.weight", rand(lo, hcD));
        w.put("output_hc_up.weight", rand(hcD, lo));
        w.put("output.weight", rand(vocab, D));
        w.put("per_layer_token_embd.weight", rand(64, pleHeadDim));

        for (int i = 0; i < 2; i++) {
            String blk = "blk." + i + ".";
            w.put(blk + "hc_attn_norm.weight", Nd4j.ones(DataType.FLOAT, hcD));
            w.put(blk + "hc_attn_down_inject.weight", rand(lo + hc, hcD));
            w.put(blk + "hc_attn_up.weight", rand(hcD, lo));
            w.put(blk + "hc_ffn_norm.weight", Nd4j.ones(DataType.FLOAT, hcD));
            w.put(blk + "hc_ffn_down_inject.weight", rand(lo + hc, hcD));
            w.put(blk + "hc_ffn_up.weight", rand(hcD, lo));
            w.put(blk + "ffn_gate.weight", rand(16, D));
            w.put(blk + "ffn_up.weight", rand(16, D));
            w.put(blk + "ffn_down.weight", rand(D, 16));
            if (i == 0) {
                int qkDim = gdnKeyHeads * gdnHeadDim;
                int vDim = gdnValHeads * gdnHeadDim;
                int qkvDim = 2 * qkDim + vDim;
                w.put(blk + "attn_qkv_gate.weight", rand(qkvDim + vDim, D));
                w.put(blk + "ssm_conv1d.weight", rand(qkvDim, gdnConvK));
                w.put(blk + "ssm_a", Nd4j.valueArrayOf(new long[]{gdnValHeads}, -0.5f, DataType.FLOAT));
                // GGUF fused ssm_beta_alpha.weight ([2 * n_v, hidden]) — must load & run single matmul
                w.put(blk + "ssm_beta_alpha.weight", rand(2 * gdnValHeads, D));
                w.put(blk + "ssm_dt.bias", Nd4j.zeros(DataType.FLOAT, gdnValHeads));
                w.put(blk + "ssm_norm.weight", Nd4j.ones(DataType.FLOAT, gdnHeadDim));
                w.put(blk + "ssm_out.weight", rand(D, vDim));
            } else {
                w.put(blk + "ple_key.weight", rand(hcD, pleEmbedDim));
                w.put(blk + "ple_value.weight", rand(D, pleEmbedDim));
                w.put(blk + "ple_norm_key.weight", Nd4j.ones(DataType.FLOAT, hcD));
                w.put(blk + "ple_norm_query.weight", Nd4j.ones(DataType.FLOAT, hcD));
                w.put(blk + "ple_norm_conv.weight", Nd4j.ones(DataType.FLOAT, hcD));
                w.put(blk + "ple_conv1d.weight", rand(hcD, 4));
                w.put(blk + "attn_q.weight", rand(2 * H * headDim, D));
                w.put(blk + "attn_k.weight", rand(Hkv * headDim, D));
                w.put(blk + "attn_v.weight", rand(Hkv * headDim, D));
                w.put(blk + "attn_output.weight", rand(D, H * headDim));
                w.put(blk + "attn_q_norm.weight", Nd4j.ones(DataType.FLOAT, headDim));
                w.put(blk + "attn_k_norm.weight", Nd4j.ones(DataType.FLOAT, headDim));
                w.put(blk + "indexer.q_proj.weight", rand(idxH * idxD, D));
                w.put(blk + "indexer.k_proj.weight", rand(idxD, D));
                w.put(blk + "indexer.q_norm.weight", Nd4j.ones(DataType.FLOAT, idxD));
                w.put(blk + "indexer.k_norm.weight", Nd4j.ones(DataType.FLOAT, idxD));
            }
        }

        Qwen4Architecture arch = new Qwen4Architecture();
        ConversionOptions opts = ConversionOptions.builder().targetDataType(DataType.FLOAT).build();
        SameDiff sd = arch.buildGraph(SameDiff.create(), cfg, w, opts);

        assertTrue(sd.hasVariable("qwen4_ple_meta"), "Graph must embed qwen4_ple_meta constant");
        assertTrue(sd.hasVariable("qwen4_ple_multipliers"), "Graph must embed qwen4_ple_multipliers constant");
        assertTrue(sd.hasVariable("qwen4_ple_head_offsets"), "Graph must embed qwen4_ple_head_offsets constant");
        assertTrue(sd.hasVariable("qwen4_ple_head_vocab_sizes"), "Graph must embed qwen4_ple_head_vocab_sizes constant");

        org.eclipse.deeplearning4j.llm.generation.ModelIOConfig ioCfg =
                org.eclipse.deeplearning4j.llm.generation.ModelIOConfig.discover(sd);
        List<org.eclipse.deeplearning4j.llm.generation.ModelIOConfig.RecurrentStatePair> pairs =
                org.eclipse.deeplearning4j.llm.generation.ModelIOConfig.findRecurrentStatePairs(sd, ioCfg);
        assertTrue(pairs.stream().anyMatch(p -> "past_ple_conv_state.1".equals(p.inputName)),
                "ModelIOConfig must discover past_ple_conv_state.1 recurrent pair, got: " + pairs);
        List<org.eclipse.deeplearning4j.llm.generation.ModelIOConfig.RecurrentStatePair> qsaPairs =
                org.eclipse.deeplearning4j.llm.generation.ModelIOConfig.findQsaKeyCachePairs(sd);
        assertTrue(qsaPairs.stream().anyMatch(p -> "past_qsa_k_cache.1".equals(p.inputName)
                        && "qsa_k_cache_out_1".equals(p.outputName) && p.isQsaKeyCache()),
                "ModelIOConfig.findQsaKeyCachePairs must discover past_qsa_k_cache.1 -> qsa_k_cache_out_1, got: " + qsaPairs);

        INDArray inputIds = Nd4j.createFromArray(new long[][]{{1, 5, 11, 2}});
        Map<String, INDArray> scoringInputs =
                org.eclipse.deeplearning4j.llm.generation.DecoderInputBuilder.buildScoringInputMap(
                        sd, inputIds, D);
        assertTrue(scoringInputs.containsKey(Qwen4Architecture.PLE_NGRAM_IDS_INPUT),
                "buildScoringInputMap must populate ple_ngram_ids");
        assertTrue(scoringInputs.containsKey("past_qsa_k_cache.1"),
                "buildScoringInputMap must populate past_qsa_k_cache.1");
        // Clamp scoring ple_ngram_ids to the small synthetic 64-row table
        scoringInputs.put(Qwen4Architecture.PLE_NGRAM_IDS_INPUT,
                Nd4j.zeros(DataType.INT64, 1, 4, totalPleHeads));

        Map<String, INDArray> out = sd.output(scoringInputs, "lm_logits_last", "qsa_k_cache_out_1");
        INDArray logits = out.get("lm_logits_last");
        assertNotNull(logits);
        assertArrayEquals(new long[]{1, 1, vocab}, logits.shape());
        assertArrayEquals(new long[]{1, 4, idxD}, out.get("qsa_k_cache_out_1").shape());
        assertFalse(logits.isNaN().any(), "Qwen4 fused ssm_beta_alpha.weight forward must produce finite logits");
    }

    @Test
    @DisplayName("Round 121: MoeIndexedFfn GGML-packed SwiGLU (Q8_0) and GGML MXFP4 (quant=23) decode + grouped prefill parity")
    void testMoeIndexedFfnGgmlSwiGluAndMxfp4Parity() {
        final int E = 6, D = 64, H = 32, K = 2;
        final int q8Quant = org.nd4j.linalg.api.ops.impl.transforms.custom.GGMLDequantize.QUANT_Q8_0; // 4, 34 bytes / 32 elems
        final int mxfp4Quant = 23; // GGML_TYPE_MXFP4: 17 bytes / 32 elems
        java.util.Random rng = new java.util.Random(121L);

        // Build exact Q8_0 packed bytes [E, H, D/32*34] and dequantized dense reference via Q8_0Dequantizer
        org.nd4j.ggml.quantization.Q8_0Dequantizer q8Deq = new org.nd4j.ggml.quantization.Q8_0Dequantizer();
        int gateUpRowBytes = (D / 32) * 34;
        int downRowBytes = (H / 32) * 34;
        byte[] gatePacked = new byte[E * H * gateUpRowBytes];
        byte[] upPacked = new byte[E * H * gateUpRowBytes];
        byte[] downPacked = new byte[E * D * downRowBytes];
        fillValidQ8_0Blocks(rng, gatePacked);
        fillValidQ8_0Blocks(rng, upPacked);
        fillValidQ8_0Blocks(rng, downPacked);

        INDArray wGateU8 = unsignedByteArray(gatePacked, E, H, gateUpRowBytes);
        INDArray wUpU8 = unsignedByteArray(upPacked, E, H, gateUpRowBytes);
        INDArray wDownU8 = unsignedByteArray(downPacked, E, D, downRowBytes);
        INDArray wGateF = Nd4j.createFromArray(q8Deq.dequantize(gatePacked, (long) E * H * D)).reshape('c', E, H, D);
        INDArray wUpF = Nd4j.createFromArray(q8Deq.dequantize(upPacked, (long) E * H * D)).reshape('c', E, H, D);
        INDArray wDownF = Nd4j.createFromArray(q8Deq.dequantize(downPacked, (long) E * D * H)).reshape('c', E, D, H);

        // Build exact GGML MXFP4 packed bytes [E, H, D/32*17] and dense reference via MXFP4Dequantizer
        org.nd4j.ggml.quantization.MXFP4Dequantizer mxfp4Deq = new org.nd4j.ggml.quantization.MXFP4Dequantizer();
        int mxfp4UpRowBytes = (D / 32) * 17;
        int mxfp4DnRowBytes = (H / 32) * 17;
        byte[] mxUpPacked = new byte[E * H * mxfp4UpRowBytes];
        byte[] mxDnPacked = new byte[E * D * mxfp4DnRowBytes];
        fillValidMxfp4Blocks(rng, mxUpPacked);
        fillValidMxfp4Blocks(rng, mxDnPacked);

        INDArray mxUpU8 = unsignedByteArray(mxUpPacked, E, H, mxfp4UpRowBytes);
        INDArray mxDnU8 = unsignedByteArray(mxDnPacked, E, D, mxfp4DnRowBytes);
        INDArray mxUpF = Nd4j.createFromArray(mxfp4Deq.dequantize(mxUpPacked, (long) E * H * D)).reshape('c', E, H, D);
        INDArray mxDnF = Nd4j.createFromArray(mxfp4Deq.dequantize(mxDnPacked, (long) E * D * H)).reshape('c', E, D, H);

        for (int T : new int[]{1, 24}) { // T=1 decode kernel, T=24 (>16) grouped prefill kernel
            INDArray x = Nd4j.rand(DataType.FLOAT, 1, T, D).sub(0.5f).mul(0.5f);
            int[] idxFlat = new int[T * K];
            float[] wgtFlat = new float[T * K];
            for (int t = 0; t < T; t++) {
                int e0 = t % E;
                int e1 = (t + 2) % E;
                idxFlat[t * K] = e0;
                idxFlat[t * K + 1] = e1;
                wgtFlat[t * K] = 0.65f;
                wgtFlat[t * K + 1] = 0.35f;
            }
            INDArray topkIdx = Nd4j.createFromArray(idxFlat).reshape('c', 1, T, K);
            INDArray topkWgt = Nd4j.createFromArray(wgtFlat).reshape('c', 1, T, K);

            // 1. 6-input SwiGLU: GGML Q8_0 packed vs dense float SwiGLU
            INDArray outSwiDense = Nd4j.exec(new org.nd4j.linalg.api.ops.impl.transforms.custom.MoeIndexedFfn(
                    x, wGateF, wUpF, wDownF, topkIdx, topkWgt, false, -1, -1, -1))[0];
            INDArray outSwiPacked = Nd4j.exec(new org.nd4j.linalg.api.ops.impl.transforms.custom.MoeIndexedFfn(
                    x, wGateU8, wUpU8, wDownU8, topkIdx, topkWgt, false, q8Quant, q8Quant, q8Quant))[0];
            double swiMaxDiff = org.nd4j.linalg.ops.transforms.Transforms.abs(outSwiDense.sub(outSwiPacked)).maxNumber().doubleValue();
            assertFalse(outSwiPacked.isNaN().any(), "Packed SwiGLU produced NaN for T=" + T);
            assertTrue(swiMaxDiff < 2e-3, "GGML Q8_0 SwiGLU maxDiff=" + swiMaxDiff + " for T=" + T);

            // 2. 5-input 1-proj ClampedSquaredReLU: GGML MXFP4 (quant=23) vs dense MXFP4Dequantizer reference
            INDArray outMxDense = Nd4j.exec(new org.nd4j.linalg.api.ops.impl.transforms.custom.MoeIndexedFfn(
                    x, mxUpF, mxDnF, topkIdx, topkWgt, null, null,
                    org.nd4j.linalg.api.ops.impl.transforms.custom.MoeIndexedFfn.ACT_CLAMPED_SQUARED_RELU, 16.0f, false))[0];
            INDArray outMxPacked = Nd4j.exec(org.nd4j.linalg.api.ops.impl.transforms.custom.MoeIndexedFfn.ggmlPacked(
                    x, mxUpU8, mxDnU8, topkIdx, topkWgt,
                    org.nd4j.linalg.api.ops.impl.transforms.custom.MoeIndexedFfn.ACT_CLAMPED_SQUARED_RELU, 16.0f, false,
                    mxfp4Quant, mxfp4Quant))[0];
            double mxMaxDiff = org.nd4j.linalg.ops.transforms.Transforms.abs(outMxDense.sub(outMxPacked)).maxNumber().doubleValue();
            assertFalse(outMxPacked.isNaN().any(), "Packed GGML MXFP4 produced NaN for T=" + T);
            assertTrue(mxMaxDiff < 2e-3, "GGML MXFP4 maxDiff=" + mxMaxDiff + " for T=" + T);
        }
    }

    @Test
    @DisplayName("Round 124: Inline 256-elem GGML MoE FFN decoders (Q4_K/Q5_K/Q6_K/IQ3_XXS/IQ3_S/IQ4_XS) decode+prefill (TILE_T=16/8) + 512E/256E parallel MoeTopk parity")
    void testRound124InlineGgmlSuperBlockDecodersAndLargeExpertTopk() {
        final int E = 4, D = 256, H = 256, K = 2;
        java.util.Random rng = new java.util.Random(124L);

        // {quantType, blockBytes, halfOffset0, halfOffset1 (-1 if none)}
        int[][] formats = new int[][]{
                {8,  144, 0,   2},   // Q4_K
                {9,  176, 0,   2},   // Q5_K
                {10, 210, 208, -1},  // Q6_K
                {14, 98,  0,   -1},  // IQ3_XXS
                {17, 110, 0,   -1},  // IQ3_S
                {19, 136, 0,   -1},  // IQ4_XS
        };

        for (int[] fmt : formats) {
            int qType = fmt[0];
            int bpb = fmt[1];
            int hOff0 = fmt[2];
            int hOff1 = fmt[3];

            byte[] gatePacked = makeFiniteSuperBlocks(rng, E * H, bpb, hOff0, hOff1);
            byte[] upPacked   = makeFiniteSuperBlocks(rng, E * H, bpb, hOff0, hOff1);
            byte[] downPacked = makeFiniteSuperBlocks(rng, E * D, bpb, hOff0, hOff1);

            INDArray wGateU8 = unsignedByteArray(gatePacked, E, H, bpb);
            INDArray wUpU8   = unsignedByteArray(upPacked,   E, H, bpb);
            INDArray wDownU8 = unsignedByteArray(downPacked, E, D, bpb);

            INDArray wGateF = Nd4j.exec(new org.nd4j.linalg.api.ops.impl.transforms.custom.GGMLDequantize(
                    wGateU8.reshape('c', (long) E * H * bpb), qType, DataType.FLOAT, new long[]{E, H, D}))[0];
            INDArray wUpF = Nd4j.exec(new org.nd4j.linalg.api.ops.impl.transforms.custom.GGMLDequantize(
                    wUpU8.reshape('c', (long) E * H * bpb), qType, DataType.FLOAT, new long[]{E, H, D}))[0];
            INDArray wDownF = Nd4j.exec(new org.nd4j.linalg.api.ops.impl.transforms.custom.GGMLDequantize(
                    wDownU8.reshape('c', (long) E * D * bpb), qType, DataType.FLOAT, new long[]{E, D, H}))[0];

            // T=1 (decode), T=5 (Round 157 compact unique-expert grouped decode M=2..16),
            // T=40 (>16: exercises multiple TILE_T=16 and TILE_T=8 tiles + partial tail!)
            for (int T : new int[]{1, 5, 40}) {
                INDArray x = Nd4j.rand(DataType.FLOAT, 1, T, D).sub(0.5f).mul(0.25f);
                int[] idxFlat = new int[T * K];
                float[] wgtFlat = new float[T * K];
                for (int t = 0; t < T; t++) {
                    // For T=5, force heavy cross-token expert sharing (multiple tokens hitting expert 0 & 1)
                    idxFlat[t * K]     = (T == 5) ? (t % 2) : (t % E);
                    idxFlat[t * K + 1] = (T == 5) ? ((t % 3) + 1) % E : ((t + 1) % E);
                    wgtFlat[t * K]     = 0.6f;
                    wgtFlat[t * K + 1] = 0.4f;
                }
                INDArray topkIdx = Nd4j.createFromArray(idxFlat).reshape('c', 1, T, K);
                INDArray topkWgt = Nd4j.createFromArray(wgtFlat).reshape('c', 1, T, K);

                // A. SwiGLU 6-input (Qwen4 path, TILE_T=8 on compact-grouped & prefill)
                INDArray swiDense = Nd4j.exec(new org.nd4j.linalg.api.ops.impl.transforms.custom.MoeIndexedFfn(
                        x, wGateF, wUpF, wDownF, topkIdx, topkWgt, false, -1, -1, -1))[0];
                INDArray swiPacked = Nd4j.exec(new org.nd4j.linalg.api.ops.impl.transforms.custom.MoeIndexedFfn(
                        x, wGateU8, wUpU8, wDownU8, topkIdx, topkWgt, false, qType, qType, qType))[0];
                double swiDiff = org.nd4j.linalg.ops.transforms.Transforms.abs(swiDense.sub(swiPacked)).maxNumber().doubleValue();
                assertFalse(swiPacked.isNaN().any(), "SwiGLU NaN for quant=" + qType + " T=" + T);
                assertTrue(swiDiff < 5e-3, "SwiGLU quant=" + qType + " T=" + T + " maxDiff=" + swiDiff);

                // A2. Round 157: BF16 activation/output parity for compact unique-expert grouped T=5
                // Compare against T=1 BF16 decode per token (independent code path, exact same BF16 inputs/outputs)
                // AND against dense FP32 reference within BF16 relative precision (7-bit mantissa ~0.78%).
                if (T == 5) {
                    INDArray xBf16 = x.castTo(DataType.BFLOAT16);
                    INDArray swiBf16 = Nd4j.exec(new org.nd4j.linalg.api.ops.impl.transforms.custom.MoeIndexedFfn(
                            xBf16, wGateU8, wUpU8, wDownU8, topkIdx, topkWgt, false, qType, qType, qType))[0];
                    assertEquals(DataType.BFLOAT16, swiBf16.dataType());
                    INDArray swiBf16F = swiBf16.castTo(DataType.FLOAT);
                    assertFalse(swiBf16F.isNaN().any(), "BF16 SwiGLU NaN for quant=" + qType);
                    double refMax = Math.max(1.0, org.nd4j.linalg.ops.transforms.Transforms.abs(swiDense).maxNumber().doubleValue());
                    double bf16DenseDiff = org.nd4j.linalg.ops.transforms.Transforms.abs(
                            swiDense.sub(swiBf16F)).maxNumber().doubleValue();
                    assertTrue(bf16DenseDiff <= Math.max(2e-2, 2.5e-2 * refMax),
                            "BF16 SwiGLU vs FP32 dense quant=" + qType + " T=5 maxDiff=" + bf16DenseDiff + " refMax=" + refMax);
                    // Exact per-token parity against T=1 BF16 decode kernel
                    for (int t = 0; t < T; t++) {
                        INDArray xt = xBf16.get(org.nd4j.linalg.indexing.NDArrayIndex.all(),
                                org.nd4j.linalg.indexing.NDArrayIndex.interval(t, t + 1),
                                org.nd4j.linalg.indexing.NDArrayIndex.all()).dup('c');
                        INDArray it = topkIdx.get(org.nd4j.linalg.indexing.NDArrayIndex.all(),
                                org.nd4j.linalg.indexing.NDArrayIndex.interval(t, t + 1),
                                org.nd4j.linalg.indexing.NDArrayIndex.all()).dup('c');
                        INDArray wt = topkWgt.get(org.nd4j.linalg.indexing.NDArrayIndex.all(),
                                org.nd4j.linalg.indexing.NDArrayIndex.interval(t, t + 1),
                                org.nd4j.linalg.indexing.NDArrayIndex.all()).dup('c');
                        INDArray refTok = Nd4j.exec(new org.nd4j.linalg.api.ops.impl.transforms.custom.MoeIndexedFfn(
                                xt, wGateU8, wUpU8, wDownU8, it, wt, false, qType, qType, qType))[0].castTo(DataType.FLOAT);
                        INDArray gotTok = swiBf16F.get(org.nd4j.linalg.indexing.NDArrayIndex.all(),
                                org.nd4j.linalg.indexing.NDArrayIndex.interval(t, t + 1),
                                org.nd4j.linalg.indexing.NDArrayIndex.all());
                        double tokMax = Math.max(1.0, org.nd4j.linalg.ops.transforms.Transforms.abs(refTok).maxNumber().doubleValue());
                        double tokDiff = org.nd4j.linalg.ops.transforms.Transforms.abs(refTok.sub(gotTok)).maxNumber().doubleValue();
                        assertTrue(tokDiff <= Math.max(1e-2, 1e-2 * tokMax),
                                "BF16 T=5 compact-grouped vs T=1 decode quant=" + qType + " tok=" + t
                                        + " maxDiff=" + tokDiff + " tokMax=" + tokMax);
                    }
                }

                // B. 1-proj ClampedSquaredReLU (NemoChonk path, TILE_T=16 on prefill)
                INDArray r2Dense = Nd4j.exec(new org.nd4j.linalg.api.ops.impl.transforms.custom.MoeIndexedFfn(
                        x, wUpF, wDownF, topkIdx, topkWgt, null, null,
                        org.nd4j.linalg.api.ops.impl.transforms.custom.MoeIndexedFfn.ACT_CLAMPED_SQUARED_RELU, 16.0f, false))[0];
                INDArray r2Packed = Nd4j.exec(org.nd4j.linalg.api.ops.impl.transforms.custom.MoeIndexedFfn.ggmlPacked(
                        x, wUpU8, wDownU8, topkIdx, topkWgt,
                        org.nd4j.linalg.api.ops.impl.transforms.custom.MoeIndexedFfn.ACT_CLAMPED_SQUARED_RELU, 16.0f, false,
                        qType, qType))[0];
                double r2Diff = org.nd4j.linalg.ops.transforms.Transforms.abs(r2Dense.sub(r2Packed)).maxNumber().doubleValue();
                assertFalse(r2Packed.isNaN().any(), "ClampedRelu2 NaN for quant=" + qType + " T=" + T);
                assertTrue(r2Diff < 5e-3, "ClampedRelu2 quant=" + qType + " T=" + T + " maxDiff=" + r2Diff);
            }
        }

        // C. Parallel MoeTopkSigmoid (512 experts, topK=10, NemoChonk scale + tie-breaking!)
        int nSigE = 512, kSig = 10;
        float[] sigLogits = new float[2 * nSigE];
        float[] sigBias = new float[nSigE];
        for (int e = 0; e < nSigE; e++) {
            sigBias[e] = (float) ((rng.nextDouble() - 0.5) * 0.1);
            sigLogits[e] = (float) ((rng.nextDouble() - 0.5) * 4.0);
            sigLogits[nSigE + e] = 0.25f; // exact tie across all 512 experts!
        }
        // Zero bias for tie token? Use bias=0 on token 1 by testing bias=null and bias!=null:
        INDArray logitsSig = Nd4j.createFromArray(sigLogits).reshape('c', 2, nSigE);
        INDArray biasSig = Nd4j.createFromArray(sigBias).reshape('c', nSigE);
        INDArray[] sigOut = Nd4j.exec(new org.nd4j.linalg.api.ops.impl.transforms.custom.MoeTopkSigmoid(
                logitsSig, biasSig, kSig, true, 1, 3.16f, 1e-6f));
        float[] gpuScores = sigOut[0].data().asFloat();
        int[] gpuIdx = sigOut[1].data().asInt();
        for (int t = 0; t < 2; t++) {
            double[] probs = new double[nSigE];
            double[] sels = new double[nSigE];
            Integer[] order = new Integer[nSigE];
            for (int e = 0; e < nSigE; e++) {
                probs[e] = 1.0 / (1.0 + Math.exp(-sigLogits[t * nSigE + e]));
                sels[e] = probs[e] + sigBias[e];
                order[e] = e;
            }
            java.util.Arrays.sort(order, (a, b) -> {
                int cmp = Double.compare(sels[b], sels[a]);
                return cmp != 0 ? cmp : Integer.compare(a, b);
            });
            double sum = 1e-6;
            for (int k = 0; k < kSig; k++) sum += probs[order[k]];
            for (int k = 0; k < kSig; k++) {
                assertEquals(order[k].intValue(), gpuIdx[t * kSig + k], "MoeTopkSigmoid idx mismatch tok=" + t + " k=" + k);
                double expected = (probs[order[k]] / sum) * 3.16;
                assertEquals(expected, gpuScores[t * kSig + k], 1e-4, "MoeTopkSigmoid score mismatch tok=" + t + " k=" + k);
            }
        }

        // D. Parallel MoeTopkSigmoid exact tie-breaking + >512 expert SMEM-fallback path (600 experts, topK=8)
        int nBigE = 600, kBig = 8;
        float[] bigLogits = new float[2 * nBigE];
        for (int e = 0; e < nBigE; e++) {
            bigLogits[e] = (float) ((rng.nextDouble() - 0.5) * 6.0);
            bigLogits[nBigE + e] = 1.0f; // exact tie -> must pick 0,1,2,3,4,5,6,7!
        }
        INDArray logitsBig = Nd4j.createFromArray(bigLogits).reshape('c', 2, nBigE);
        INDArray[] bigOut = Nd4j.exec(new org.nd4j.linalg.api.ops.impl.transforms.custom.MoeTopkSigmoid(
                logitsBig, null, kBig, true, 0, 1.0f, 0.0f));
        float[] bigScores = bigOut[0].data().asFloat();
        int[] bigIdx = bigOut[1].data().asInt();
        for (int k = 0; k < kBig; k++) {
            assertEquals(k, bigIdx[kBig + k], "MoeTopkSigmoid >512E tie-break must pick lowest indices");
            assertEquals(1.0 / kBig, bigScores[kBig + k], 1e-4, "MoeTopkSigmoid >512E renormalized tie score");
        }
        // Also verify token 0 matches exact CPU reference
        Integer[] bigOrder = new Integer[nBigE];
        double[] bigProbs = new double[nBigE];
        for (int e = 0; e < nBigE; e++) {
            bigProbs[e] = 1.0 / (1.0 + Math.exp(-bigLogits[e]));
            bigOrder[e] = e;
        }
        java.util.Arrays.sort(bigOrder, (a, b) -> {
            int cmp = Double.compare(bigProbs[b], bigProbs[a]);
            return cmp != 0 ? cmp : Integer.compare(a, b);
        });
        double bigSum = 0.0;
        for (int k = 0; k < kBig; k++) bigSum += bigProbs[bigOrder[k]];
        for (int k = 0; k < kBig; k++) {
            assertEquals(bigOrder[k].intValue(), bigIdx[k], "MoeTopkSigmoid >512E tok0 idx mismatch k=" + k);
            assertEquals(bigProbs[bigOrder[k]] / bigSum, bigScores[k], 1e-4, "MoeTopkSigmoid >512E tok0 score mismatch k=" + k);
        }
    }

    @Test
    @DisplayName("Round 126: sm_80+ BF16 Tensor Core grouped MoE prefill (all 8 GGML formats + Dense) + topKSmallRowsCuda exact NaN/tie parity")
    void testRound126Bf16TensorCoreMoePrefillAndSmallTopK() {
        final int E = 4, D = 256, H = 256, K = 2, T = 40; // T=40 -> 80 slots across 4E (avg 20/E >= 4), spans BM=32 + partial tail 8!
        java.util.Random rng = new java.util.Random(126L);

        INDArray xF32 = Nd4j.rand(DataType.FLOAT, 1, T, D).sub(0.5f).mul(0.25f);
        INDArray xBf16 = xF32.castTo(DataType.BFLOAT16);
        int[] idxFlat = new int[T * K];
        float[] wgtFlat = new float[T * K];
        for (int t = 0; t < T; t++) {
            idxFlat[t * K]     = t % E;
            idxFlat[t * K + 1] = (t + 1) % E;
            wgtFlat[t * K]     = 0.6f;
            wgtFlat[t * K + 1] = 0.4f;
        }
        INDArray topkIdx = Nd4j.createFromArray(idxFlat).reshape('c', 1, T, K);
        INDArray topkWgt = Nd4j.createFromArray(wgtFlat).reshape('c', 1, T, K);

        // 1. All 6 super-block formats (Q4_K, Q5_K, Q6_K, IQ3_XXS, IQ3_S, IQ4_XS) on BF16 Tensor Core prefill
        int[][] formats = new int[][]{
                {8,  144, 0,   2},
                {9,  176, 0,   2},
                {10, 210, 208, -1},
                {14, 98,  0,   -1},
                {17, 110, 0,   -1},
                {19, 136, 0,   -1},
        };
        for (int[] fmt : formats) {
            int qType = fmt[0], bpb = fmt[1], hOff0 = fmt[2], hOff1 = fmt[3];
            INDArray wGateU8 = unsignedByteArray(makeFiniteSuperBlocks(rng, E * H, bpb, hOff0, hOff1), E, H, bpb);
            INDArray wUpU8   = unsignedByteArray(makeFiniteSuperBlocks(rng, E * H, bpb, hOff0, hOff1), E, H, bpb);
            INDArray wDownU8 = unsignedByteArray(makeFiniteSuperBlocks(rng, E * D, bpb, hOff0, hOff1), E, D, bpb);

            INDArray wGateF = Nd4j.exec(new org.nd4j.linalg.api.ops.impl.transforms.custom.GGMLDequantize(
                    wGateU8.reshape('c', (long) E * H * bpb), qType, DataType.FLOAT, new long[]{E, H, D}))[0];
            INDArray wUpF = Nd4j.exec(new org.nd4j.linalg.api.ops.impl.transforms.custom.GGMLDequantize(
                    wUpU8.reshape('c', (long) E * H * bpb), qType, DataType.FLOAT, new long[]{E, H, D}))[0];
            INDArray wDownF = Nd4j.exec(new org.nd4j.linalg.api.ops.impl.transforms.custom.GGMLDequantize(
                    wDownU8.reshape('c', (long) E * D * bpb), qType, DataType.FLOAT, new long[]{E, D, H}))[0];

            // Reference: FP32 scalar prefill (xF32 -> non-TC path); swiTc output is BFLOAT16 (1 ULP = 0.78%!)
            INDArray swiRef = Nd4j.exec(new org.nd4j.linalg.api.ops.impl.transforms.custom.MoeIndexedFfn(
                    xF32, wGateF, wUpF, wDownF, topkIdx, topkWgt, false, -1, -1, -1))[0];
            INDArray swiTc = Nd4j.exec(new org.nd4j.linalg.api.ops.impl.transforms.custom.MoeIndexedFfn(
                    xBf16, wGateU8, wUpU8, wDownU8, topkIdx, topkWgt, false, qType, qType, qType))[0];
            double swiMaxAbs = org.nd4j.linalg.ops.transforms.Transforms.abs(
                    swiRef.sub(swiTc.castTo(DataType.FLOAT))).maxNumber().doubleValue();
            double swiRefMax = Math.max(1.0, org.nd4j.linalg.ops.transforms.Transforms.abs(swiRef).maxNumber().doubleValue());
            double swiRel = swiMaxAbs / swiRefMax;
            assertFalse(swiTc.isNaN().any(), "BF16 TC SwiGLU NaN quant=" + qType);
            assertTrue(swiRel < 2.5e-2, "BF16 TC SwiGLU quant=" + qType + " maxAbs=" + swiMaxAbs + " refMax=" + swiRefMax + " rel=" + swiRel);

            INDArray r2Ref = Nd4j.exec(new org.nd4j.linalg.api.ops.impl.transforms.custom.MoeIndexedFfn(
                    xF32, wUpF, wDownF, topkIdx, topkWgt, null, null,
                    org.nd4j.linalg.api.ops.impl.transforms.custom.MoeIndexedFfn.ACT_CLAMPED_SQUARED_RELU, 16.0f, false))[0];
            INDArray r2Tc = Nd4j.exec(org.nd4j.linalg.api.ops.impl.transforms.custom.MoeIndexedFfn.ggmlPacked(
                    xBf16, wUpU8, wDownU8, topkIdx, topkWgt,
                    org.nd4j.linalg.api.ops.impl.transforms.custom.MoeIndexedFfn.ACT_CLAMPED_SQUARED_RELU, 16.0f, false,
                    qType, qType))[0];
            double r2MaxAbs = org.nd4j.linalg.ops.transforms.Transforms.abs(
                    r2Ref.sub(r2Tc.castTo(DataType.FLOAT))).maxNumber().doubleValue();
            double r2RefMax = Math.max(1.0, org.nd4j.linalg.ops.transforms.Transforms.abs(r2Ref).maxNumber().doubleValue());
            double r2Rel = r2MaxAbs / r2RefMax;
            assertFalse(r2Tc.isNaN().any(), "BF16 TC ClampedRelu2 NaN quant=" + qType);
            assertTrue(r2Rel < 2.5e-2, "BF16 TC ClampedRelu2 quant=" + qType + " maxAbs=" + r2MaxAbs + " refMax=" + r2RefMax + " rel=" + r2Rel);
        }

        // 2. MXFP4 (quant=23) + Dense BF16 (-1) on non-multiple-of-32 N-tail (H=48, D=64)
        final int Dn = 64, Hn = 48, Hq = 64;
        INDArray xSmallF = Nd4j.rand(DataType.FLOAT, 1, T, Dn).sub(0.5f).mul(0.25f);
        INDArray xSmallBf = xSmallF.castTo(DataType.BFLOAT16);
        org.nd4j.ggml.quantization.MXFP4Dequantizer mxDeq = new org.nd4j.ggml.quantization.MXFP4Dequantizer();
        byte[] mxUpQ = new byte[E * Hq * (Dn / 32) * 17];
        byte[] mxDnQ = new byte[E * Dn * (Hq / 32) * 17];
        fillValidMxfp4Blocks(rng, mxUpQ);
        fillValidMxfp4Blocks(rng, mxDnQ);
        INDArray mxUpU8 = unsignedByteArray(mxUpQ, E, Hq, (Dn / 32) * 17);
        INDArray mxDnU8 = unsignedByteArray(mxDnQ, E, Dn, (Hq / 32) * 17);
        INDArray mxUpF = Nd4j.createFromArray(mxDeq.dequantize(mxUpQ, (long) E * Hq * Dn)).reshape('c', E, Hq, Dn);
        INDArray mxDnF = Nd4j.createFromArray(mxDeq.dequantize(mxDnQ, (long) E * Dn * Hq)).reshape('c', E, Dn, Hq);
        INDArray mxRef = Nd4j.exec(new org.nd4j.linalg.api.ops.impl.transforms.custom.MoeIndexedFfn(
                xSmallF, mxUpF, mxDnF, topkIdx, topkWgt, null, null,
                org.nd4j.linalg.api.ops.impl.transforms.custom.MoeIndexedFfn.ACT_CLAMPED_SQUARED_RELU, 16.0f, false))[0];
        INDArray mxTc = Nd4j.exec(org.nd4j.linalg.api.ops.impl.transforms.custom.MoeIndexedFfn.ggmlPacked(
                xSmallBf, mxUpU8, mxDnU8, topkIdx, topkWgt,
                org.nd4j.linalg.api.ops.impl.transforms.custom.MoeIndexedFfn.ACT_CLAMPED_SQUARED_RELU, 16.0f, false,
                23, 23))[0];
        double mxMaxAbs = org.nd4j.linalg.ops.transforms.Transforms.abs(
                mxRef.sub(mxTc.castTo(DataType.FLOAT))).maxNumber().doubleValue();
        double mxRefMax = Math.max(1.0, org.nd4j.linalg.ops.transforms.Transforms.abs(mxRef).maxNumber().doubleValue());
        double mxRel = mxMaxAbs / mxRefMax;
        assertTrue(mxRel < 2.5e-2, "BF16 TC MXFP4 maxAbs=" + mxMaxAbs + " refMax=" + mxRefMax + " rel=" + mxRel);

        // Dense BF16 with non-32-aligned Hn=48 (tests partial BN=32 N-tail!)
        INDArray dUpF = Nd4j.rand(DataType.FLOAT, E, Hn, Dn).sub(0.5f).mul(0.25f);
        INDArray dDnF = Nd4j.rand(DataType.FLOAT, E, Dn, Hn).sub(0.5f).mul(0.25f);
        INDArray dRef = Nd4j.exec(new org.nd4j.linalg.api.ops.impl.transforms.custom.MoeIndexedFfn(
                xSmallF, dUpF, dDnF, topkIdx, topkWgt, null, null,
                org.nd4j.linalg.api.ops.impl.transforms.custom.MoeIndexedFfn.ACT_CLAMPED_SQUARED_RELU, 16.0f, false))[0];
        INDArray dTc = Nd4j.exec(new org.nd4j.linalg.api.ops.impl.transforms.custom.MoeIndexedFfn(
                xSmallBf, dUpF.castTo(DataType.BFLOAT16), dDnF.castTo(DataType.BFLOAT16), topkIdx, topkWgt, null, null,
                org.nd4j.linalg.api.ops.impl.transforms.custom.MoeIndexedFfn.ACT_CLAMPED_SQUARED_RELU, 16.0f, false))[0];
        double dMaxAbs = org.nd4j.linalg.ops.transforms.Transforms.abs(
                dRef.sub(dTc.castTo(DataType.FLOAT))).maxNumber().doubleValue();
        double dRefMax = Math.max(1.0, org.nd4j.linalg.ops.transforms.Transforms.abs(dRef).maxNumber().doubleValue());
        double dRel = dMaxAbs / dRefMax;
        assertTrue(dRel < 2.5e-2, "BF16 TC Dense H=48 tail maxAbs=" + dMaxAbs + " refMax=" + dRefMax + " rel=" + dRel);

        // 3. Round 126 topKSmallRowsCuda (tadLength <= 512, k <= 32, sorted=true) exact NaN / -0 / tie parity
        int rows = 3, width = 256, kTop = 8;
        float[] tkData = new float[rows * width];
        for (int i = 0; i < width; i++) {
            tkData[i] = (float) ((rng.nextDouble() - 0.5) * 10.0);
            tkData[width + i] = 0.0f; // row 1: all zeros + ties + -0.0f + NaN + +Inf
            tkData[2 * width + i] = (float) (i % 7); // row 2: heavy ties
        }
        tkData[width + 17] = -0.0f;
        tkData[width + 42] = Float.POSITIVE_INFINITY;
        tkData[width + 99] = Float.NaN;
        tkData[width + 5] = Float.NaN; // lower index NaN must rank BEFORE index 99!
        tkData[width + 200] = Float.NEGATIVE_INFINITY;
        INDArray tkIn = Nd4j.createFromArray(tkData).reshape('c', rows, width);
        INDArray[] tkOut = Nd4j.exec(new org.nd4j.linalg.api.ops.impl.transforms.custom.TopK(tkIn, kTop, true));
        float[] tkVals = tkOut[0].data().asFloat();
        int[] tkIdx = tkOut[1].castTo(DataType.INT32).data().asInt();
        // Row 1 contract: idx 5 (NaN), idx 99 (NaN), idx 42 (+Inf), then 0,1,2,3,4 (lowest indices of 0.0f)
        assertEquals(5, tkIdx[kTop + 0], "topKSmallRowsCuda NaN lowest-idx #0");
        assertEquals(99, tkIdx[kTop + 1], "topKSmallRowsCuda NaN lowest-idx #1");
        assertEquals(42, tkIdx[kTop + 2], "topKSmallRowsCuda +Inf #2");
        assertTrue(Float.isNaN(tkVals[kTop + 0]) && Float.isNaN(tkVals[kTop + 1]));
        assertEquals(Float.POSITIVE_INFINITY, tkVals[kTop + 2]);
        for (int j = 0; j < 5; j++) {
            assertEquals(j, tkIdx[kTop + 3 + j], "topKSmallRowsCuda zero tie-break #" + j);
        }
        // Row 0 & Row 2 exact match vs Java sort
        for (int r : new int[]{0, 2}) {
            Integer[] ord = new Integer[width];
            for (int i = 0; i < width; i++) ord[i] = i;
            final int rr = r;
            java.util.Arrays.sort(ord, (a, b) -> {
                int c = Float.compare(tkData[rr * width + b], tkData[rr * width + a]);
                return c != 0 ? c : Integer.compare(a, b);
            });
            for (int j = 0; j < kTop; j++) {
                assertEquals(ord[j].intValue(), tkIdx[r * kTop + j], "topKSmallRowsCuda idx row=" + r + " k=" + j);
                assertEquals(tkData[r * width + ord[j]], tkVals[r * kTop + j], 0.0f, "topKSmallRowsCuda val row=" + r + " k=" + j);
            }
        }
    }

    @Test
    @DisplayName("Round 127+127b: Multi-block fusedRoPE + simpleReduceSmallTad Mean + topKSharedBitonicRowsCuda (sorted/unsorted + ties) + dense-view wide_stream parity")
    void testRound127FusedRoPEMultiBlockSmallTadMeanBitonicTopKAndDenseViewWideStream() {
        java.util.Random rng = new java.util.Random(127L);

        // 1. Multi-block fused_rope ([1, 128, 4, 64], rotaryDim=32, posOffset=7 -> exercises multi-block launchFusedRoPE!)
        int B = 1, S = 128, H = 4, D = 64, rotDim = 32;
        long posOff = 7L;
        float[] xRopeArr = new float[B * S * H * D];
        for (int i = 0; i < xRopeArr.length; i++) xRopeArr[i] = (float) ((rng.nextDouble() - 0.5) * 2.0);
        int halfRot = rotDim / 2;
        INDArray xRope = Nd4j.createFromArray(xRopeArr).reshape('c', B, S, H, D);
        INDArray posScalar = Nd4j.scalar(DataType.INT64, posOff);
        INDArray ropeOut = Nd4j.createUninitialized(DataType.FLOAT, new long[]{B, S, H, D}, 'c');
        Nd4j.exec(DynamicCustomOp.builder("fused_rope")
                .addInputs(xRope, posScalar)
                .addOutputs(ropeOut)
                .addIntegerArguments(0, 0, rotDim) // ropeType=0 (split-half), posOffset=0 (device scalar used), rotaryDims=32
                .addFloatingPointArguments(10000.0, 1.0)
                .build());
        float[] ropeGot = ropeOut.data().asFloat();
        float maxRopeErr = 0.0f;
        for (int s = 0; s < S; s++) {
            for (int h = 0; h < H; h++) {
                int base = (s * H + h) * D;
                for (int r = 0; r < halfRot; r++) {
                    double theta = (s + posOff) * Math.pow(10000.0, -2.0 * r / rotDim);
                    float c = (float) Math.cos(theta);
                    float sn = (float) Math.sin(theta);
                    float x0 = xRopeArr[base + r];
                    float x1 = xRopeArr[base + r + halfRot];
                    float e0 = x0 * c - x1 * sn;
                    float e1 = x0 * sn + x1 * c;
                    maxRopeErr = Math.max(maxRopeErr, Math.abs(ropeGot[base + r] - e0));
                    maxRopeErr = Math.max(maxRopeErr, Math.abs(ropeGot[base + r + halfRot] - e1));
                }
                for (int r = rotDim; r < D; r++) {
                    maxRopeErr = Math.max(maxRopeErr, Math.abs(ropeGot[base + r] - xRopeArr[base + r]));
                }
            }
        }
        assertTrue(maxRopeErr < 1e-5f, "Multi-block fused_rope maxErr=" + maxRopeErr);

        // 2. simpleReduceSmallTad: Mean along axis 2 of [1, 64, 16, 128] (8192 TADs of len 16, inner stride 128)
        int rS = 64, rG = 16, rD = 128;
        float[] mData = new float[rS * rG * rD];
        for (int i = 0; i < mData.length; i++) mData[i] = (float) ((rng.nextDouble() - 0.5) * 4.0);
        INDArray mIn = Nd4j.createFromArray(mData).reshape('c', 1, rS, rG, rD);
        INDArray mOut = mIn.mean(2);
        assertArrayEquals(new long[]{1, rS, rD}, mOut.shape());
        float[] mGot = mOut.data().asFloat();
        float maxMeanErr = 0.0f;
        for (int s = 0; s < rS; s++) {
            for (int d = 0; d < rD; d++) {
                double acc = 0.0;
                for (int g = 0; g < rG; g++) acc += mData[(s * rG + g) * rD + d];
                float exp = (float) (acc / rG);
                maxMeanErr = Math.max(maxMeanErr, Math.abs(mGot[s * rD + d] - exp));
            }
        }
        assertTrue(maxMeanErr < 1e-5f, "simpleReduceSmallTad Mean axis-2 maxErr=" + maxMeanErr);

        // 3. topKSharedBitonicRowsCuda + Round 160 topKRadixF32UnsortedCuda (N=3072 k=512 exact Qwen4 QSA + N=10000 streaming)
        for (int[] cfg : new int[][]{{512, 128}, {300, 64}, {3072, 512}, {10000, 512}}) {
            int width = cfg[0], kTop = cfg[1], rows = 4;
            float[] tkData = new float[rows * width];
            for (int i = 0; i < width; i++) {
                tkData[i] = (float) ((rng.nextDouble() - 0.5) * 20.0);
                tkData[width + i] = (float) (i % 9); // heavy ties across threshold!
                tkData[2 * width + i] = (i == 17) ? -0.0f : 0.0f; // all-zero ties + -0.0f
                tkData[3 * width + i] = (float) (width - i) * 0.01f;
            }
            tkData[2 * width + 5] = Float.NaN;
            tkData[2 * width + 201] = Float.NaN;
            tkData[2 * width + 42] = Float.POSITIVE_INFINITY;
            INDArray tkIn = Nd4j.createFromArray(tkData).reshape('c', rows, width);

            for (boolean sorted : new boolean[]{true, false}) {
                INDArray[] out = Nd4j.exec(new org.nd4j.linalg.api.ops.impl.transforms.custom.TopK(tkIn, kTop, sorted));
                float[] gotV = out[0].data().asFloat();
                int[] gotI = out[1].castTo(DataType.INT32).data().asInt();
                for (int r = 0; r < rows; r++) {
                    Integer[] ord = new Integer[width];
                    for (int i = 0; i < width; i++) ord[i] = i;
                    final int rr = r;
                    java.util.Arrays.sort(ord, (a, b) -> {
                        float va = tkData[rr * width + a], vb = tkData[rr * width + b];
                        boolean na = Float.isNaN(va), nb = Float.isNaN(vb);
                        if (na != nb) return na ? -1 : 1;
                        if (na) return Integer.compare(a, b);
                        if (va == 0.0f && vb == 0.0f) {
                            return Integer.compare(a, b);
                        }
                        int c = Float.compare(vb, va);
                        return c != 0 ? c : Integer.compare(a, b);
                    });
                    Integer[] expIdx = java.util.Arrays.copyOf(ord, kTop);
                    if (!sorted) {
                        java.util.Arrays.sort(expIdx); // unsorted TopK preserves ascending original-index order
                    }
                    for (int j = 0; j < kTop; j++) {
                        int gi = gotI[r * kTop + j];
                        int ei = expIdx[j];
                        assertEquals(ei, gi, "topKSharedBitonic idx N=" + width + " k=" + kTop + " sorted=" + sorted + " row=" + r + " j=" + j);
                        float ev = tkData[r * width + ei];
                        float gv = gotV[r * kTop + j];
                        if (Float.isNaN(ev)) {
                            assertTrue(Float.isNaN(gv), "Expected NaN at row=" + r + " j=" + j);
                        } else {
                            assertEquals(ev, gv, 0.0f, "topKSharedBitonic val N=" + width + " k=" + kTop + " sorted=" + sorted + " row=" + r + " j=" + j);
                        }
                    }
                }
            }
        }

        // 4. Round 127b: wide_stream_read_rms_norm & wide_stream_mix_write on an offset dense C-contiguous view (isView()==true, offset>0)
        int wsT = 4, wsS = 3, wsH = 64;
        INDArray backing = Nd4j.randn(DataType.FLOAT, 2, wsT, wsS, wsH);
        INDArray viewSlice = backing.get(NDArrayIndex.interval(1, 2), NDArrayIndex.all(), NDArrayIndex.all(), NDArrayIndex.all());
        assertTrue(viewSlice.isView(), "slice must be a view with non-zero offset");
        INDArray contigCopy = viewSlice.dup('c');
        INDArray rw = Nd4j.randn(DataType.FLOAT, wsS);
        INDArray nw = Nd4j.ones(DataType.FLOAT, wsH);
        INDArray mw = Nd4j.randn(DataType.FLOAT, wsS, wsS);
        INDArray ww = Nd4j.randn(DataType.FLOAT, wsS);
        INDArray upd = Nd4j.randn(DataType.FLOAT, 1, wsT, wsH);

        INDArray outView = Nd4j.createUninitialized(DataType.FLOAT, new long[]{1, wsT, wsH}, 'c');
        INDArray outCopy = Nd4j.createUninitialized(DataType.FLOAT, new long[]{1, wsT, wsH}, 'c');
        Nd4j.exec(DynamicCustomOp.builder("wide_stream_read_rms_norm").addInputs(viewSlice, rw, nw).addOutputs(outView).addFloatingPointArguments(1e-5).build());
        Nd4j.exec(DynamicCustomOp.builder("wide_stream_read_rms_norm").addInputs(contigCopy, rw, nw).addOutputs(outCopy).addFloatingPointArguments(1e-5).build());
        double wsReadDiff = org.nd4j.linalg.ops.transforms.Transforms.abs(outView.sub(outCopy)).maxNumber().doubleValue();
        assertEquals(0.0, wsReadDiff, 1e-6, "wide_stream_read_rms_norm offset dense-view parity");

        INDArray mixView = Nd4j.createUninitialized(DataType.FLOAT, new long[]{1, wsT, wsS, wsH}, 'c');
        INDArray mixCopy = Nd4j.createUninitialized(DataType.FLOAT, new long[]{1, wsT, wsS, wsH}, 'c');
        Nd4j.exec(DynamicCustomOp.builder("wide_stream_mix_write").addInputs(viewSlice, mw, ww, upd).addOutputs(mixView).build());
        Nd4j.exec(DynamicCustomOp.builder("wide_stream_mix_write").addInputs(contigCopy, mw, ww, upd).addOutputs(mixCopy).build());
        double wsMixDiff = org.nd4j.linalg.ops.transforms.Transforms.abs(mixView.sub(mixCopy)).maxNumber().doubleValue();
        assertEquals(0.0, wsMixDiff, 1e-6, "wide_stream_mix_write offset dense-view parity");
    }

    @Test
    @DisplayName("Round 128: gatherCudaDenseWarpKernel (8-warp/block, zero-SMEM) parity for axis=0 & axis=1, INT32/INT64, FP32/BF16, out-of-range zero-fill")
    void testRound128GatherDenseWarpParity() {
        java.util.Random rng = new java.util.Random(128L);

        // 1. Qwen4 QSA K-cache shape: [1, 16, 128] gathered along axis=1 with 256 INT32 & INT64 indices (incl. OOB -1 and 16)
        int S = 16, D = 128, N = 256;
        float[] src = new float[S * D];
        for (int i = 0; i < src.length; i++) src[i] = (float) ((rng.nextDouble() - 0.5) * 4.0);
        INDArray x3d = Nd4j.createFromArray(src).reshape('c', 1, S, D);
        int[] idxInt = new int[N];
        long[] idxLong = new long[N];
        for (int i = 0; i < N; i++) {
            int v = (i == 7) ? -1 : (i == 199 ? S : rng.nextInt(S));
            idxInt[i] = v;
            idxLong[i] = v;
        }
        for (INDArray idxArr : new INDArray[]{Nd4j.createFromArray(idxInt), Nd4j.createFromArray(idxLong)}) {
            INDArray out = Nd4j.createUninitialized(DataType.FLOAT, new long[]{1, N, D}, 'c');
            Nd4j.exec(DynamicCustomOp.builder("gather")
                    .addInputs(x3d, idxArr)
                    .addOutputs(out)
                    .addIntegerArguments(1)
                    .addBooleanArguments(false) // checkIndices=false for ADR-0128 out-of-range zero-fill
                    .build());
            float[] got = out.data().asFloat();
            for (int i = 0; i < N; i++) {
                int gi = idxInt[i];
                for (int d = 0; d < D; d++) {
                    float exp = (gi >= 0 && gi < S) ? src[gi * D + d] : 0.0f;
                    assertEquals(exp, got[i * D + d], 0.0f, "gather axis=1 idxType=" + idxArr.dataType() + " i=" + i + " d=" + d);
                }
            }
        }

        // 2. Axis=0 BF16 table [64, 130] (non-16-byte-multiple rowLen -> exercises uint4 tail) with 2D indices [4, 32]
        int V = 64, D2 = 130;
        INDArray tblBf16 = Nd4j.randn(DataType.FLOAT, V, D2).castTo(DataType.BFLOAT16);
        float[] tblF = tblBf16.castTo(DataType.FLOAT).data().asFloat();
        long[] idx2dRaw = new long[128];
        for (int i = 0; i < 128; i++) idx2dRaw[i] = rng.nextInt(V);
        INDArray idx2d = Nd4j.createFromArray(idx2dRaw).reshape('c', 4, 32);
        INDArray outBf16 = Nd4j.createUninitialized(DataType.BFLOAT16, new long[]{4, 32, D2}, 'c');
        Nd4j.exec(DynamicCustomOp.builder("gather")
                .addInputs(tblBf16, idx2d)
                .addOutputs(outBf16)
                .addIntegerArguments(0)
                .build());
        float[] gotBf16 = outBf16.castTo(DataType.FLOAT).data().asFloat();
        for (int i = 0; i < 128; i++) {
            int gi = (int) idx2dRaw[i];
            for (int d = 0; d < D2; d++) {
                assertEquals(tblF[gi * D2 + d], gotBf16[i * D2 + d], 0.0f, "gather axis=0 BF16 tail i=" + i + " d=" + d);
            }
        }
    }

    @Test
    @DisplayName("Round 130: emitCudaSmallReduceMeanPtx (256-row/block direct PTX) bit-exact parity for standalone reduce_mean & fused [reduce_mean, cast]")
    void testRound130SmallReduceMeanAndFusedCastDirectPtxBitExactParity() {
        org.junit.jupiter.api.Assumptions.assumeTrue(
                Nd4j.backends().isCudaAvailable() && Nd4j.getNativeOps().isTritonAvailable(),
                "Requires CUDA + Triton");
        boolean dspBefore = org.nd4j.autodiff.samediff.internal.InferenceSession.isDynamicShapePlanEnabled();
        String dspPropBefore = System.getProperty(org.nd4j.common.config.ND4JSystemProperties.DYNAMIC_SHAPE_PLAN_ENABLED);
        org.nd4j.linalg.factory.Environment env = Nd4j.getEnvironment();
        boolean compileAllBefore = env.tritonCompileAll();
        boolean alwaysCompileBefore = env.tritonAlwaysCompile();
        String includeBefore = env.tritonIncludeTypes();
        try {
            System.setProperty(org.nd4j.common.config.ND4JSystemProperties.DYNAMIC_SHAPE_PLAN_ENABLED, "true");
            org.nd4j.autodiff.samediff.internal.InferenceSession.setDynamicShapePlanEnabled(true);
            java.util.Random rng = new java.util.Random(130L);

            Object[][] cases = new Object[][]{
                    // label, shape, axis, keepDims, inDtype, castDtype (null = standalone reduce_mean)
                    {"qwen4_hc_fused_bf16", new long[]{1, 32, 4, 512}, 2L, false, DataType.FLOAT, DataType.BFLOAT16},
                    {"qwen4_hc_fused_fp16", new long[]{1, 16, 4, 256}, 2L, false, DataType.FLOAT, DataType.HALF},
                    {"qwen4_qsa_kpool_nonpow2_blocks", new long[]{1, 37, 4, 128}, 2L, false, DataType.FLOAT, null},
                    {"nonpow2_cols6_last_axis_keepdims", new long[]{1, 16, 32, 6}, 3L, true, DataType.FLOAT, null},
                    {"loop_cols20_bf16_inout", new long[]{1, 8, 20, 64}, 2L, false, DataType.BFLOAT16, null},
            };

            for (Object[] tc : cases) {
                String label = (String) tc[0];
                long[] shape = (long[]) tc[1];
                long axis = (Long) tc[2];
                boolean keepDims = (Boolean) tc[3];
                DataType inDt = (DataType) tc[4];
                DataType castDt = (DataType) tc[5];

                long total = 1;
                for (long d : shape) total *= d;
                float[] raw = new float[(int) total];
                for (int i = 0; i < raw.length; i++) raw[i] = (float) ((rng.nextDouble() - 0.5) * 4.0);
                INDArray xArr = Nd4j.createFromArray(raw).reshape('c', shape);
                if (inDt != DataType.FLOAT) {
                    INDArray castX = xArr.castTo(inDt);
                    xArr.close();
                    xArr = castX;
                }

                java.util.function.Supplier<SameDiff> factory = () -> {
                    SameDiff sd = SameDiff.create();
                    SDVariable x = sd.placeHolder("x", inDt, shape);
                    SDVariable m = x.mean(castDt == null ? "out" : "mean_tmp", keepDims, axis);
                    if (castDt != null) {
                        sd.castTo("out", m, castDt);
                    }
                    return sd;
                };

                Map<String, INDArray> ph = java.util.Collections.singletonMap("x", xArr);
                float[] ref;
                try (SameDiff nativeSd = factory.get()) {
                    nativeSd.setGraphExecutionMode(org.nd4j.autodiff.samediff.execution.GraphExecutionMode.SLOT_BY_SLOT);
                    INDArray r = nativeSd.output(ph, "out").get("out").castTo(DataType.FLOAT).dup();
                    ref = r.data().asFloat();
                    r.close();
                }

                env.setTritonCompileAll(true);
                env.setTritonAlwaysCompile(true);
                env.setTritonIncludeTypes("REDUCTION,ELEMENTWISE");
                try (SameDiff tritonSd = factory.get()) {
                    tritonSd.setGraphExecutionMode(org.nd4j.autodiff.samediff.execution.GraphExecutionMode.TRITON);
                    for (int step = 0; step < 3; step++) {
                        INDArray a = tritonSd.output(ph, "out").get("out").castTo(DataType.FLOAT).dup();
                        float[] act = a.data().asFloat();
                        a.close();
                        assertEquals(ref.length, act.length, label + " len mismatch");
                        for (int i = 0; i < ref.length; i++) {
                            assertEquals(Float.floatToRawIntBits(ref[i]), Float.floatToRawIntBits(act[i]),
                                    label + " step=" + step + " idx=" + i + " expected=" + ref[i] + " actual=" + act[i]);
                        }
                    }
                } finally {
                    xArr.close();
                }
            }
        } finally {
            env.setTritonCompileAll(compileAllBefore);
            env.setTritonAlwaysCompile(alwaysCompileBefore);
            env.setTritonIncludeTypes(includeBefore);
            org.nd4j.autodiff.samediff.internal.InferenceSession.setDynamicShapePlanEnabled(dspBefore);
            if (dspPropBefore == null) {
                System.clearProperty(org.nd4j.common.config.ND4JSystemProperties.DYNAMIC_SHAPE_PLAN_ENABLED);
            } else {
                System.setProperty(org.nd4j.common.config.ND4JSystemProperties.DYNAMIC_SHAPE_PLAN_ENABLED, dspPropBefore);
            }
        }
    }

    @Test
    @DisplayName("Round 140: Multi-M-tile (140/78/48/14 tok/expert) sB weight reuse + vec Q4_K/Q5_K/Q6_K MoE TC + strided 4B<->2B Assign parity")
    void testRound140MultiMTileMoePrefillAndStridedCastAssignParity() {
        final int E = 4, D = 256, H = 256, K = 2, T = 140;
        java.util.Random rng = new java.util.Random(140L);

        INDArray xF32 = Nd4j.rand(DataType.FLOAT, 1, T, D).sub(0.5f).mul(0.25f);
        INDArray xBf16 = xF32.castTo(DataType.BFLOAT16);
        int[] idxFlat = new int[T * K];
        float[] wgtFlat = new float[T * K];
        for (int t = 0; t < T; t++) {
            idxFlat[t * K] = 0; // Expert 0: 140 slots (4-tile 128 + halfM 12; SwiGLU 64 + 64 + 12)
            idxFlat[t * K + 1] = (t < 78) ? 1 : (t < 126 ? 2 : 3); // E1=78 (has3=false), E2=48 (2-tile), E3=14 (halfM)
            wgtFlat[t * K] = 0.65f;
            wgtFlat[t * K + 1] = 0.35f;
        }
        INDArray topkIdx = Nd4j.createFromArray(idxFlat).reshape('c', 1, T, K);
        INDArray topkWgt = Nd4j.createFromArray(wgtFlat).reshape('c', 1, T, K);

        // Vectorized Q4_K (8), Q5_K (9), Q6_K (10) + IQ3_S (17) across both SwiGLU (2-M-tile snake) and ClampedReLU^2 (4-M-tile)
        int[][] formats = new int[][]{
                {8,  144, 0,   2},
                {9,  176, 0,   2},
                {10, 210, 208, -1},
                {17, 110, 0,   -1},
        };
        for (int[] fmt : formats) {
            int qType = fmt[0], bpb = fmt[1], hOff0 = fmt[2], hOff1 = fmt[3];
            INDArray wGateU8 = unsignedByteArray(makeFiniteSuperBlocks(rng, E * H, bpb, hOff0, hOff1), E, H, bpb);
            INDArray wUpU8   = unsignedByteArray(makeFiniteSuperBlocks(rng, E * H, bpb, hOff0, hOff1), E, H, bpb);
            INDArray wDownU8 = unsignedByteArray(makeFiniteSuperBlocks(rng, E * D, bpb, hOff0, hOff1), E, D, bpb);

            INDArray wGateF = Nd4j.exec(new org.nd4j.linalg.api.ops.impl.transforms.custom.GGMLDequantize(
                    wGateU8.reshape('c', (long) E * H * bpb), qType, DataType.FLOAT, new long[]{E, H, D}))[0];
            INDArray wUpF = Nd4j.exec(new org.nd4j.linalg.api.ops.impl.transforms.custom.GGMLDequantize(
                    wUpU8.reshape('c', (long) E * H * bpb), qType, DataType.FLOAT, new long[]{E, H, D}))[0];
            INDArray wDownF = Nd4j.exec(new org.nd4j.linalg.api.ops.impl.transforms.custom.GGMLDequantize(
                    wDownU8.reshape('c', (long) E * D * bpb), qType, DataType.FLOAT, new long[]{E, D, H}))[0];

            INDArray swiRef = Nd4j.exec(new org.nd4j.linalg.api.ops.impl.transforms.custom.MoeIndexedFfn(
                    xF32, wGateF, wUpF, wDownF, topkIdx, topkWgt, false, -1, -1, -1))[0];
            INDArray swiTc = Nd4j.exec(new org.nd4j.linalg.api.ops.impl.transforms.custom.MoeIndexedFfn(
                    xBf16, wGateU8, wUpU8, wDownU8, topkIdx, topkWgt, false, qType, qType, qType))[0];
            double swiMaxAbs = org.nd4j.linalg.ops.transforms.Transforms.abs(
                    swiRef.sub(swiTc.castTo(DataType.FLOAT))).maxNumber().doubleValue();
            double swiRefMax = Math.max(1.0, org.nd4j.linalg.ops.transforms.Transforms.abs(swiRef).maxNumber().doubleValue());
            assertFalse(swiTc.isNaN().any(), "Round 140 SwiGLU NaN quant=" + qType);
            assertTrue(swiMaxAbs / swiRefMax < 2.5e-2,
                    "Round 140 SwiGLU multi-M-tile quant=" + qType + " rel=" + (swiMaxAbs / swiRefMax));

            INDArray r2Ref = Nd4j.exec(new org.nd4j.linalg.api.ops.impl.transforms.custom.MoeIndexedFfn(
                    xF32, wUpF, wDownF, topkIdx, topkWgt, null, null,
                    org.nd4j.linalg.api.ops.impl.transforms.custom.MoeIndexedFfn.ACT_CLAMPED_SQUARED_RELU, 16.0f, false))[0];
            INDArray r2Tc = Nd4j.exec(org.nd4j.linalg.api.ops.impl.transforms.custom.MoeIndexedFfn.ggmlPacked(
                    xBf16, wUpU8, wDownU8, topkIdx, topkWgt,
                    org.nd4j.linalg.api.ops.impl.transforms.custom.MoeIndexedFfn.ACT_CLAMPED_SQUARED_RELU, 16.0f, false,
                    qType, qType))[0];
            double r2MaxAbs = org.nd4j.linalg.ops.transforms.Transforms.abs(
                    r2Ref.sub(r2Tc.castTo(DataType.FLOAT))).maxNumber().doubleValue();
            double r2RefMax = Math.max(1.0, org.nd4j.linalg.ops.transforms.Transforms.abs(r2Ref).maxNumber().doubleValue());
            assertFalse(r2Tc.isNaN().any(), "Round 140 ClampedRelu2 NaN quant=" + qType);
            assertTrue(r2MaxAbs / r2RefMax < 2.5e-2,
                    "Round 140 ClampedRelu2 4-M-tile quant=" + qType + " rel=" + (r2MaxAbs / r2RefMax));
        }

        // Strided 4B->2B (FP32->BF16) and 2B->4B (BF16->FP32) Assign views + small-tensor Assign grid clamp
        INDArray f32Back = Nd4j.randn(DataType.FLOAT, 6, 32, 64);
        INDArray f32View = f32Back.get(NDArrayIndex.all(), NDArrayIndex.interval(4, 20), NDArrayIndex.all());
        INDArray bf16OutBack = Nd4j.zeros(DataType.BFLOAT16, 6, 32, 64);
        INDArray bf16OutView = bf16OutBack.get(NDArrayIndex.all(), NDArrayIndex.interval(8, 24), NDArrayIndex.all());
        bf16OutView.assign(f32View);
        INDArray bf16Ref = f32View.dup('c').castTo(DataType.BFLOAT16);
        assertEquals(0.0, org.nd4j.linalg.ops.transforms.Transforms.abs(
                bf16OutView.dup('c').castTo(DataType.FLOAT).sub(bf16Ref.castTo(DataType.FLOAT))).maxNumber().doubleValue(), 0.0,
                "strided 4B->2B FP32->BF16 Assign view parity");

        INDArray f32OutBack = Nd4j.zeros(DataType.FLOAT, 6, 32, 64);
        INDArray f32OutView = f32OutBack.get(NDArrayIndex.all(), NDArrayIndex.interval(12, 28), NDArrayIndex.all());
        f32OutView.assign(bf16OutView);
        assertEquals(0.0, org.nd4j.linalg.ops.transforms.Transforms.abs(
                f32OutView.dup('c').sub(bf16Ref.castTo(DataType.FLOAT))).maxNumber().doubleValue(), 0.0,
                "strided 2B->4B BF16->FP32 Assign view parity");

        INDArray tinyF = Nd4j.randn(DataType.FLOAT, 4, 16);
        INDArray tinyBf = Nd4j.createUninitialized(DataType.BFLOAT16, new long[]{4, 16}, 'c');
        tinyBf.assign(tinyF);
        assertEquals(0.0, org.nd4j.linalg.ops.transforms.Transforms.abs(
                tinyBf.castTo(DataType.FLOAT).sub(tinyF.castTo(DataType.BFLOAT16).castTo(DataType.FLOAT))).maxNumber().doubleValue(), 0.0,
                "small-tensor Assign grid clamp parity");
    }

    @Test
    @DisplayName("Round 150: Q3_K/Q2_K/IQ4_XS LDG.128 warp-staged WarpKernel (BM=1 & BM=3) and SplitKKernel (K=2560) parity")
    void testRound150Q3KQ2KIQ4XSWarpAndSplitKParity() {
        java.util.Random rng = new java.util.Random(150L);
        int[][] formats = new int[][]{
                {6,  84,  80,  82},  // Q2_K
                {7,  110, 108, -1},  // Q3_K
                {19, 136, 0,   -1},  // IQ4_XS
        };
        // Shapes covering all 3 Round 150 paths + 4-block/2-block chunks + tail remainders:
        //  1) M=1, N=32,   K=2560 (numBlocks=10 >= 8, N<=2048 -> SplitKKernel + tail)
        //  2) M=1, N=2056, K=1280 (numBlocks=5,  N>2048  -> WarpKernel<BM=1> 4-blk/2-blk + tail)
        //  3) M=3, N=32,   K=1280 (numBlocks=5,  M=3     -> WarpKernel<BM=3>)
        int[][] shapes = new int[][]{
                {1, 32,   2560},
                {1, 2056, 1280},
                {3, 32,   1280},
        };
        DataType[] actTypes = new DataType[]{DataType.FLOAT, DataType.BFLOAT16};

        for (int[] fmt : formats) {
            int qType = fmt[0], bpb = fmt[1], hOff0 = fmt[2], hOff1 = fmt[3];
            for (int[] sh : shapes) {
                int M = sh[0], N = sh[1], K = sh[2];
                int nBlocks = N * (K / 256);
                byte[] packed = makeFiniteSuperBlocks(rng, nBlocks, bpb, hOff0, hOff1);
                try (INDArray packedArr = Nd4j.createFromArray(packed);
                     INDArray wF32 = Nd4j.exec(new org.nd4j.linalg.api.ops.impl.transforms.custom.GGMLDequantize(
                             packedArr, qType, DataType.FLOAT, new long[]{N, K}))[0];
                     INDArray xF32 = Nd4j.rand(DataType.FLOAT, M, K).sub(0.5f).mul(0.5f)) {
                    for (DataType actDt : actTypes) {
                        INDArray xIn = (actDt == DataType.FLOAT) ? xF32 : xF32.castTo(actDt);
                        INDArray xRef = (actDt == DataType.FLOAT) ? xF32 : xIn.castTo(DataType.FLOAT);
                        INDArray ref = xRef.mmul(wF32.transpose());
                        INDArray got = org.nd4j.linalg.api.ops.impl.transforms.custom.GgmlQMatMul.exec(
                                xIn, packedArr, qType, N, K,
                                org.nd4j.linalg.api.ops.impl.transforms.custom.GGMLDequantize.outputCode(actDt));
                        INDArray gotF = (actDt == DataType.FLOAT) ? got : got.castTo(DataType.FLOAT);
                        double maxAbs = org.nd4j.linalg.ops.transforms.Transforms.abs(ref.sub(gotF)).maxNumber().doubleValue();
                        double refMax = Math.max(1.0, org.nd4j.linalg.ops.transforms.Transforms.abs(ref).maxNumber().doubleValue());
                        double tol = (actDt == DataType.FLOAT) ? 1e-4 : 1.5e-2;
                        assertFalse(gotF.isNaN().any(), "Round 150 NaN qType=" + qType + " M=" + M + " N=" + N + " K=" + K + " dt=" + actDt);
                        assertTrue(maxAbs / refMax < tol,
                                "Round 150 parity qType=" + qType + " M=" + M + " N=" + N + " K=" + K + " dt=" + actDt
                                        + " maxAbs=" + maxAbs + " refMax=" + refMax + " rel=" + (maxAbs / refMax));
                        if (gotF != got) gotF.close();
                        got.close();
                        ref.close();
                        if (xRef != xF32) xRef.close();
                        if (xIn != xF32) xIn.close();
                    }
                }
            }
        }
    }

    @Test
    @DisplayName("Round 152: Native C++ AutoregressiveDecode PLE n-gram hashing (64-bit multipliers) matches Java PLE decode bit-for-bit including multi-turn continueGeneration")
    void testRound152NativePleAutoregressiveDecodeParity() throws IOException {
        Nd4j.getRandom().setSeed(152L);
        int D = 16;
        int hc = 2;
        int hcD = hc * D;
        int lo = 8;
        int H = 2, Hkv = 1, headDim = 8;
        int gdnKeyHeads = 1, gdnValHeads = 2, gdnHeadDim = 8, gdnConvK = 4;
        int idxH = 2, idxD = 8;
        int pleNgramSize = 3, pleHeadsPerNgram = 2;
        int totalPleHeads = (pleNgramSize - 1) * pleHeadsPerNgram; // 4
        int pleHeadDim = 8;
        int pleEmbedDim = totalPleHeads * pleHeadDim; // 32
        int vocab = 32;
        int maxKv = 48;

        // Include >53-bit 64-bit multipliers to prove PLEN iArgs trailer preserves exact int64 arithmetic.
        ArchitectureConfig cfg = ArchitectureConfig.builder()
                .numLayers(2)
                .numMtpLayers(0)
                .hiddenSize(D)
                .intermediateSize(16)
                .numAttentionHeads(H)
                .numKVHeads(Hkv)
                .headDim(headDim)
                .vocabSize(vocab)
                .contextLength(maxKv)
                .layerNormEpsilon(1e-6f)
                .useRotaryEmbeddings(true)
                .ropeFreqBase(10000.0f)
                .ropeDimensionCount(8)
                .layerTypes(List.of("linear_attention", "full_attention"))
                .ssmGroupCount(gdnKeyHeads)
                .gdnOutputGateType("sigmoid")
                .hyperConnectionCount(hc)
                .hyperConnectionLowRank(lo)
                .indexerNumHeads(idxH)
                .indexerKvHeads(1)
                .indexerHeadDim(idxD)
                .indexerBudget(8)
                .indexerCompressRatio(2)
                .pleLayerIds(List.of(1))
                .pleEmbedDim(pleEmbedDim)
                .pleConvKernelSize(4)
                .pleNgramSize(pleNgramSize)
                .pleHeadsPerNgram(pleHeadsPerNgram)
                .pleEosTokenId(2)
                .pleLayerMultipliers(List.of(1000000007L, 0x2545F4914F6CDD1DL, 0x517CC1B727220A95L))
                .pleHeadOffsets(List.of(0L, 16L, 32L, 48L))
                .pleHeadVocabSizes(List.of(13L, 13L, 13L, 13L))
                .build();

        Map<String, INDArray> baseWeights = new LinkedHashMap<>();
        baseWeights.put("token_embd.weight", rand(vocab, D));
        baseWeights.put("output_hc_norm.weight", Nd4j.ones(DataType.FLOAT, hcD));
        baseWeights.put("output_hc_down.weight", rand(lo, hcD));
        baseWeights.put("output_hc_up.weight", rand(hcD, lo));
        INDArray lmHead = rand(vocab, D);
        // Zero row 31 (EOS) so logit[31] == 0.0 and greedy decoding exercises all 10 decode steps.
        lmHead.putRow(31, Nd4j.zeros(DataType.FLOAT, D));
        baseWeights.put("output.weight", lmHead);
        // Amplify PLE embeddings so any 1-row hash mismatch directly perturbs argmax token selection.
        baseWeights.put("per_layer_token_embd.weight", rand(64, pleHeadDim).mul(4.0f));

        for (int i = 0; i < 2; i++) {
            String blk = "blk." + i + ".";
            baseWeights.put(blk + "hc_attn_norm.weight", Nd4j.ones(DataType.FLOAT, hcD));
            baseWeights.put(blk + "hc_attn_down_inject.weight", rand(lo + hc, hcD));
            baseWeights.put(blk + "hc_attn_up.weight", rand(hcD, lo));
            baseWeights.put(blk + "hc_ffn_norm.weight", Nd4j.ones(DataType.FLOAT, hcD));
            baseWeights.put(blk + "hc_ffn_down_inject.weight", rand(lo + hc, hcD));
            baseWeights.put(blk + "hc_ffn_up.weight", rand(hcD, lo));
            baseWeights.put(blk + "ffn_gate.weight", rand(16, D));
            baseWeights.put(blk + "ffn_up.weight", rand(16, D));
            baseWeights.put(blk + "ffn_down.weight", rand(D, 16));
            if (i == 0) {
                int qkDim = gdnKeyHeads * gdnHeadDim;
                int vDim = gdnValHeads * gdnHeadDim;
                int qkvDim = 2 * qkDim + vDim;
                baseWeights.put(blk + "attn_qkv_gate.weight", rand(qkvDim + vDim, D));
                baseWeights.put(blk + "ssm_conv1d.weight", rand(qkvDim, gdnConvK));
                baseWeights.put(blk + "ssm_a", Nd4j.valueArrayOf(new long[]{gdnValHeads}, -0.5f, DataType.FLOAT));
                baseWeights.put(blk + "ssm_beta_alpha.weight", rand(2 * gdnValHeads, D));
                baseWeights.put(blk + "ssm_dt.bias", Nd4j.zeros(DataType.FLOAT, gdnValHeads));
                baseWeights.put(blk + "ssm_norm.weight", Nd4j.ones(DataType.FLOAT, gdnHeadDim));
                baseWeights.put(blk + "ssm_out.weight", rand(D, vDim));
            } else {
                baseWeights.put(blk + "ple_key.weight", rand(hcD, pleEmbedDim));
                baseWeights.put(blk + "ple_value.weight", rand(D, pleEmbedDim).mul(2.0f));
                baseWeights.put(blk + "ple_norm_key.weight", Nd4j.ones(DataType.FLOAT, hcD));
                baseWeights.put(blk + "ple_norm_query.weight", Nd4j.ones(DataType.FLOAT, hcD));
                baseWeights.put(blk + "ple_norm_conv.weight", Nd4j.ones(DataType.FLOAT, hcD));
                baseWeights.put(blk + "ple_conv1d.weight", rand(hcD, 4));
                baseWeights.put(blk + "attn_q.weight", rand(2 * H * headDim, D));
                baseWeights.put(blk + "attn_k.weight", rand(Hkv * headDim, D));
                baseWeights.put(blk + "attn_v.weight", rand(Hkv * headDim, D));
                baseWeights.put(blk + "attn_output.weight", rand(D, H * headDim));
                baseWeights.put(blk + "attn_q_norm.weight", Nd4j.ones(DataType.FLOAT, headDim));
                baseWeights.put(blk + "attn_k_norm.weight", Nd4j.ones(DataType.FLOAT, headDim));
                baseWeights.put(blk + "indexer.q_proj.weight", rand(idxH * idxD, D));
                baseWeights.put(blk + "indexer.k_proj.weight", rand(idxD, D));
                baseWeights.put(blk + "indexer.q_norm.weight", Nd4j.ones(DataType.FLOAT, idxD));
                baseWeights.put(blk + "indexer.k_norm.weight", Nd4j.ones(DataType.FLOAT, idxD));
            }
        }

        Map<String, INDArray> nativeWeights = new LinkedHashMap<>();
        Map<String, INDArray> refWeights = new LinkedHashMap<>();
        for (Map.Entry<String, INDArray> e : baseWeights.entrySet()) {
            nativeWeights.put(e.getKey(), e.getValue().dup('c'));
            refWeights.put(e.getKey(), e.getValue().dup('c'));
        }

        ConversionOptions convOpts = ConversionOptions.builder().targetDataType(DataType.FLOAT).build();
        Qwen4Architecture arch = new Qwen4Architecture();
        SameDiff sdNative = arch.buildGraph(SameDiff.create(), cfg, nativeWeights, convOpts);
        SameDiff sdRef = arch.buildGraph(SameDiff.create(), cfg, refWeights, convOpts);

        Map<String, Integer> vocabMap = new HashMap<>();
        for (int i = 0; i < vocab; i++) vocabMap.put("t" + i, i);

        // Minimal tokenizer with EOS=31 (suppressed in lmHead) so all 10 greedy steps always execute.
        org.eclipse.deeplearning4j.llm.tokenizer.Tokenizer tok = new org.eclipse.deeplearning4j.llm.tokenizer.Tokenizer() {
            @Override
            public org.eclipse.deeplearning4j.llm.tokenizer.Encoding encode(String text, boolean addSpecialTokens) {
                return org.eclipse.deeplearning4j.llm.tokenizer.Encoding.builder()
                        .ids(new int[]{1, 5, 11, 7})
                        .tokens(new String[]{"t1", "t5", "t11", "t7"})
                        .attentionMask(new int[]{1, 1, 1, 1})
                        .build();
            }

            @Override
            public List<org.eclipse.deeplearning4j.llm.tokenizer.Encoding> encodeBatch(List<String> texts, boolean addSpecialTokens) {
                List<org.eclipse.deeplearning4j.llm.tokenizer.Encoding> out = new ArrayList<>();
                for (String t : texts) out.add(encode(t, addSpecialTokens));
                return out;
            }

            @Override
            public String decode(int[] ids, boolean skipSpecialTokens) {
                return Arrays.toString(ids);
            }

            @Override
            public List<String> decodeBatch(List<int[]> idsBatch, boolean skipSpecialTokens) {
                List<String> out = new ArrayList<>();
                for (int[] ids : idsBatch) out.add(decode(ids, skipSpecialTokens));
                return out;
            }

            @Override public int getVocabSize() { return vocab; }
            @Override public Integer getTokenId(String token) { return vocabMap.get(token); }
            @Override public String getToken(int id) { return (id >= 0 && id < vocab) ? ("t" + id) : null; }
            @Override public Map<String, Integer> getVocab() { return vocabMap; }
            @Override public int getPadTokenId() { return 0; }
            @Override public int getBosTokenId() { return 1; }
            @Override public int getEosTokenId() { return 31; }
            @Override public int getUnkTokenId() { return 0; }
            @Override public boolean isValid() { return true; }
            @Override public void close() {}
        };

        org.eclipse.deeplearning4j.llm.generation.sampling.SamplingConfig greedy =
                org.eclipse.deeplearning4j.llm.generation.sampling.SamplingConfig.greedy();

        // 0. Independent Java eager reference using Qwen4PleHasher + step-by-step sdRef.output(...)
        int[] promptArr = new int[]{1, 5, 11, 7};
        int prefillLen = promptArr.length;
        int numSteps = 10;
        int[] refTokens = new int[numSteps];
        Qwen4PleHasher refHasher = Qwen4PleHasher.fromConfig(cfg);
        long[][] refPleHist = new long[1][];
        INDArray refPromptIds = Nd4j.createFromArray(new long[][]{{1, 5, 11, 7}});
        INDArray refKvK = Nd4j.zeros(DataType.FLOAT, 1, maxKv, Hkv, headDim);
        INDArray refKvV = Nd4j.zeros(DataType.FLOAT, 1, maxKv, Hkv, headDim);
        Map<String, INDArray> refPrefillFeed = new HashMap<>();
        refPrefillFeed.put("input_ids", refPromptIds);
        refPrefillFeed.put("position_offset", Nd4j.scalar(DataType.INT64, 0L));
        refPrefillFeed.put("cache_position", Nd4j.scalar(DataType.INT64, 0L));
        refPrefillFeed.put("actual_sequence_length", Nd4j.scalar(DataType.INT64, (long) prefillLen));
        refPrefillFeed.put("_causal_mask", DecoderInputBuilder.buildInGraphCausalMask(prefillLen, maxKv, DataType.FLOAT));
        refPrefillFeed.put(Qwen4Architecture.PLE_NGRAM_IDS_INPUT, refHasher.computeHashIds(refPromptIds, refPleHist, true));
        refPrefillFeed.put("past_gdn_state.0", Nd4j.zeros(DataType.FLOAT, 1, gdnValHeads, gdnHeadDim, gdnHeadDim));
        refPrefillFeed.put("past_conv_state.0", Nd4j.zeros(DataType.FLOAT, 1, 2 * gdnKeyHeads * gdnHeadDim + gdnValHeads * gdnHeadDim, gdnConvK - 1));
        refPrefillFeed.put(Qwen4Architecture.PLE_CONV_STATE_PREFIX + 1, Nd4j.zeros(DataType.FLOAT, 1, hcD, 3 * pleNgramSize));
        refPrefillFeed.put("past_key_values.1.key", refKvK);
        refPrefillFeed.put("past_key_values.1.value", refKvV);
        refPrefillFeed.put(Qwen4Architecture.QSA_K_CACHE_PREFIX + 1, Nd4j.zeros(DataType.FLOAT, 1, maxKv, idxD));

        Map<String, INDArray> refOut = sdRef.output(refPrefillFeed,
                "lm_logits", "gdn_state_out_0", "conv_state_out_0",
                Qwen4Architecture.PLE_CONV_STATE_OUT_PREFIX + 1, Qwen4Architecture.QSA_K_CACHE_OUT_PREFIX + 1);
        INDArray lastPreLogits = refOut.get("lm_logits").get(NDArrayIndex.point(0), NDArrayIndex.point(prefillLen - 1), NDArrayIndex.all());
        refTokens[0] = lastPreLogits.argMax(0).getInt(0);
        INDArray curGdn = refOut.get("gdn_state_out_0");
        INDArray curConv = refOut.get("conv_state_out_0");
        INDArray curPleConv = refOut.get(Qwen4Architecture.PLE_CONV_STATE_OUT_PREFIX + 1);
        INDArray curQsaK = refOut.get(Qwen4Architecture.QSA_K_CACHE_OUT_PREFIX + 1);

        for (int step = 1; step < numSteps; step++) {
            int pos = prefillLen + step - 1;
            INDArray tokArr = Nd4j.createFromArray(new long[][]{{refTokens[step - 1]}});
            Map<String, INDArray> stepFeed = new HashMap<>();
            stepFeed.put("input_ids", tokArr);
            stepFeed.put("position_offset", Nd4j.scalar(DataType.INT64, (long) pos));
            stepFeed.put("cache_position", Nd4j.scalar(DataType.INT64, (long) pos));
            stepFeed.put("actual_sequence_length", Nd4j.scalar(DataType.INT64, 1L));
            stepFeed.put("_causal_mask", DecoderInputBuilder.buildInGraphDecodeMask(pos, maxKv, DataType.FLOAT));
            stepFeed.put(Qwen4Architecture.PLE_NGRAM_IDS_INPUT, refHasher.computeHashIds(tokArr, refPleHist, true));
            stepFeed.put("past_gdn_state.0", curGdn);
            stepFeed.put("past_conv_state.0", curConv);
            stepFeed.put(Qwen4Architecture.PLE_CONV_STATE_PREFIX + 1, curPleConv);
            stepFeed.put("past_key_values.1.key", refKvK);
            stepFeed.put("past_key_values.1.value", refKvV);
            stepFeed.put(Qwen4Architecture.QSA_K_CACHE_PREFIX + 1, curQsaK);

            Map<String, INDArray> stepOut = sdRef.output(stepFeed,
                    "lm_logits", "gdn_state_out_0", "conv_state_out_0",
                    Qwen4Architecture.PLE_CONV_STATE_OUT_PREFIX + 1, Qwen4Architecture.QSA_K_CACHE_OUT_PREFIX + 1);
            refTokens[step] = stepOut.get("lm_logits").get(NDArrayIndex.point(0), NDArrayIndex.point(0), NDArrayIndex.all())
                    .argMax(0).getInt(0);
            curGdn = stepOut.get("gdn_state_out_0");
            curConv = stepOut.get("conv_state_out_0");
            curPleConv = stepOut.get(Qwen4Architecture.PLE_CONV_STATE_OUT_PREFIX + 1);
            curQsaK = stepOut.get(Qwen4Architecture.QSA_K_CACHE_OUT_PREFIX + 1);
        }
        for (int t = 0; t < numSteps; t++) {
            assertTrue(refTokens[t] != 31, "Synthetic greedy test unexpectedly emitted EOS=31 at step " + t);
        }

        // Enable native DSP plan compilation on sdNative so GenerationPipeline executes native AutoregressiveDecode
        sdNative.setDspNativeAutoCompileEnabled(true);
        org.eclipse.deeplearning4j.llm.generation.GenerationPipelineConfig nativeCfg =
                org.eclipse.deeplearning4j.llm.generation.GenerationPipelineConfig.builder()
                        .decoder(sdNative)
                        .tokenizer(tok)
                        .samplingConfig(greedy)
                        .maxKvCacheLength(maxKv)
                        .maxNewTokens(numSteps)
                        .graphOptimizerEnabled(false)
                        .dspEnabled(true)
                        .build();

        try (GenerationPipeline nativePipeline = GenerationPipeline.create(nativeCfg)) {
            // 1. One-shot native C++ AutoregressiveDecode with PLEN trailer
            org.eclipse.deeplearning4j.llm.generation.GenerationResult oneShot = nativePipeline.generate("hi", numSteps);
            double nativeTps = ((Number) nativePipeline.getDecodingDiagnostics().get("lastDecodeTokensPerSecond")).doubleValue();
            assertTrue(nativeTps > 0.0,
                    "Round 152 native PLE decode must execute inside native C++ AutoregressiveDecode (lastDecodeTokensPerSecond="
                            + nativeTps + ")");
            assertArrayEquals(refTokens, oneShot.getTokenIds(),
                    "Round 152 native C++ PLE AutoregressiveDecode tokens must match Java Qwen4PleHasher reference bit-for-bit");

            // 2. Multi-turn continuation (5 + 5 tokens) verifying plePrevTokens history carry-over
            try (GenerationPipeline.GenerationSession session = nativePipeline.startSession("hi", 24)) {
                org.eclipse.deeplearning4j.llm.generation.GenerationResult part1 = session.generate(5);
                org.eclipse.deeplearning4j.llm.generation.GenerationResult part2 = session.continueGeneration(5);
                int[] combined = new int[part1.getTokenIds().length + part2.getTokenIds().length];
                System.arraycopy(part1.getTokenIds(), 0, combined, 0, part1.getTokenIds().length);
                System.arraycopy(part2.getTokenIds(), 0, combined, part1.getTokenIds().length, part2.getTokenIds().length);
                assertArrayEquals(refTokens, combined,
                        "Round 152 multi-turn continueGeneration PLE tokens must match reference bit-for-bit");
            }
        }
    }

    @Test
    @DisplayName("Round 153: Qwen4 bundled QSA+PLE MTP speculative decode matches scalar reference bit-for-bit on GPU")
    void testRound153Qwen4BundledQsaPleMtpSpeculativeParity() throws IOException {
        Nd4j.getRandom().setSeed(153L);
        int hc = 2, D = 16, hcD = hc * D, lo = 8;
        int H = 2, Hkv = 1, headDim = 8;
        int vocab = 32, maxKv = 32;
        int gdnKeyHeads = 2, gdnValHeads = 2, gdnHeadDim = 8, gdnConvK = 3;
        int idxH = 2, idxD = 8;
        int pleNgramSize = 3, pleHeadsPerNgram = 2, pleHeadDim = 4, pleEmbedDim = 16;

        ArchitectureConfig cfg = ArchitectureConfig.builder()
                .numLayers(2)
                .numMtpLayers(1)
                .exportRecurrentStatePrefixes(true)
                .hiddenSize(D)
                .intermediateSize(16)
                .numAttentionHeads(H)
                .numKVHeads(Hkv)
                .headDim(headDim)
                .vocabSize(vocab)
                .contextLength(maxKv)
                .layerNormEpsilon(1e-6f)
                .useRotaryEmbeddings(true)
                .ropeFreqBase(10000.0f)
                .ropeDimensionCount(headDim)
                .layerTypes(List.of("linear_attention", "full_attention"))
                .ssmGroupCount(gdnKeyHeads)
                .gdnOutputGateType("sigmoid")
                .hyperConnectionCount(hc)
                .hyperConnectionLowRank(lo)
                .indexerNumHeads(idxH)
                .indexerKvHeads(1)
                .indexerHeadDim(idxD)
                .indexerBudget(4)
                .indexerCompressRatio(2)
                .pleLayerIds(List.of(1))
                .pleEmbedDim(pleEmbedDim)
                .pleConvKernelSize(4)
                .pleNgramSize(pleNgramSize)
                .pleHeadsPerNgram(pleHeadsPerNgram)
                .pleEosTokenId(2)
                .pleLayerMultipliers(List.of(1000000007L, 0x2545F4914F6CDD1DL, 0x517CC1B727220A95L))
                .pleHeadOffsets(List.of(0L, 16L, 32L, 48L))
                .pleHeadVocabSizes(List.of(13L, 13L, 13L, 13L))
                .build();

        Map<String, INDArray> baseWeights = buildSyntheticQwen4Weights(
                cfg, gdnKeyHeads, gdnValHeads, gdnHeadDim, gdnConvK, 64, pleHeadDim, true);
        // Zero row 31 (EOS) so logit[31] == 0.0 and greedy decoding exercises all 12 steps.
        baseWeights.get("output.weight").putRow(31, Nd4j.zeros(DataType.FLOAT, D));
        // Amplify PLE embeddings + value proj so any 1-row PLE window/history mismatch flips tokens.
        baseWeights.get("per_layer_token_embd.weight").muli(4.0f);
        baseWeights.get("blk.1.ple_value.weight").muli(2.0f);

        Map<String, INDArray> nativeWeights = new LinkedHashMap<>();
        Map<String, INDArray> refWeights = new LinkedHashMap<>();
        for (Map.Entry<String, INDArray> e : baseWeights.entrySet()) {
            nativeWeights.put(e.getKey(), e.getValue().dup('c'));
            refWeights.put(e.getKey(), e.getValue().dup('c'));
        }

        ConversionOptions convOpts = ConversionOptions.builder().targetDataType(DataType.FLOAT).build();
        Qwen4Architecture arch = new Qwen4Architecture();
        SameDiff sdNative = arch.buildGraph(SameDiff.create(), cfg, nativeWeights, convOpts);
        SameDiff sdRef = arch.buildGraph(SameDiff.create(), cfg, refWeights, convOpts);

        assertTrue(sdNative.hasVariable("mtp_logits"), "Qwen4 MTP graph must export mtp_logits");
        assertTrue(sdNative.hasVariable("mtp_past_qsa_k_cache"),
                "Qwen4 MTP graph must include mtp_past_qsa_k_cache");
        assertTrue(sdNative.hasVariable("qsa_k_raw_2"),
                "Qwen4 MTP graph must export qsa_k_raw_2 for pre-attention QSA cache scatter");

        Map<String, Integer> vocabMap = new HashMap<>();
        for (int i = 0; i < vocab; i++) vocabMap.put("t" + i, i);
        org.eclipse.deeplearning4j.llm.tokenizer.Tokenizer tok = new org.eclipse.deeplearning4j.llm.tokenizer.Tokenizer() {
            @Override
            public org.eclipse.deeplearning4j.llm.tokenizer.Encoding encode(String text, boolean addSpecialTokens) {
                return org.eclipse.deeplearning4j.llm.tokenizer.Encoding.builder()
                        .ids(new int[]{1, 5, 11, 7})
                        .tokens(new String[]{"t1", "t5", "t11", "t7"})
                        .attentionMask(new int[]{1, 1, 1, 1})
                        .build();
            }
            @Override
            public List<org.eclipse.deeplearning4j.llm.tokenizer.Encoding> encodeBatch(List<String> texts, boolean addSpecialTokens) {
                List<org.eclipse.deeplearning4j.llm.tokenizer.Encoding> out = new ArrayList<>();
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
            @Override public int getVocabSize() { return vocab; }
            @Override public Integer getTokenId(String token) { return vocabMap.get(token); }
            @Override public String getToken(int id) { return (id >= 0 && id < vocab) ? ("t" + id) : null; }
            @Override public Map<String, Integer> getVocab() { return vocabMap; }
            @Override public int getPadTokenId() { return 0; }
            @Override public int getBosTokenId() { return 1; }
            @Override public int getEosTokenId() { return 31; }
            @Override public int getUnkTokenId() { return 0; }
            @Override public boolean isValid() { return true; }
            @Override public void close() {}
        };

        // 0. Independent Java scalar greedy reference using Qwen4PleHasher + sdRef.output(...)
        int[] promptArr = new int[]{1, 5, 11, 7};
        int prefillLen = promptArr.length;
        int numSteps = 12;
        int[] refTokens = new int[numSteps];
        Qwen4PleHasher refHasher = Qwen4PleHasher.fromConfig(cfg);
        long[][] refPleHist = new long[1][];
        INDArray refPromptIds = Nd4j.createFromArray(new long[][]{{1, 5, 11, 7}});
        INDArray refKvK = Nd4j.zeros(DataType.FLOAT, 1, maxKv, Hkv, headDim);
        INDArray refKvV = Nd4j.zeros(DataType.FLOAT, 1, maxKv, Hkv, headDim);
        Map<String, INDArray> refPrefillFeed = new HashMap<>();
        refPrefillFeed.put("input_ids", refPromptIds);
        refPrefillFeed.put("position_offset", Nd4j.scalar(DataType.INT64, 0L));
        refPrefillFeed.put("cache_position", Nd4j.scalar(DataType.INT64, 0L));
        refPrefillFeed.put("actual_sequence_length", Nd4j.scalar(DataType.INT64, (long) prefillLen));
        refPrefillFeed.put("_causal_mask", DecoderInputBuilder.buildInGraphCausalMask(prefillLen, maxKv, DataType.FLOAT));
        refPrefillFeed.put(Qwen4Architecture.PLE_NGRAM_IDS_INPUT, refHasher.computeHashIds(refPromptIds, refPleHist, true));
        refPrefillFeed.put("past_gdn_state.0", Nd4j.zeros(DataType.FLOAT, 1, gdnValHeads, gdnHeadDim, gdnHeadDim));
        refPrefillFeed.put("past_conv_state.0", Nd4j.zeros(DataType.FLOAT, 1, 2 * gdnKeyHeads * gdnHeadDim + gdnValHeads * gdnHeadDim, gdnConvK - 1));
        refPrefillFeed.put(Qwen4Architecture.PLE_CONV_STATE_PREFIX + 1, Nd4j.zeros(DataType.FLOAT, 1, hcD, 3 * pleNgramSize));
        refPrefillFeed.put("past_key_values.1.key", refKvK);
        refPrefillFeed.put("past_key_values.1.value", refKvV);
        refPrefillFeed.put(Qwen4Architecture.QSA_K_CACHE_PREFIX + 1, Nd4j.zeros(DataType.FLOAT, 1, maxKv, idxD));

        Map<String, INDArray> refOut = sdRef.output(refPrefillFeed,
                "lm_logits", "gdn_state_out_0", "conv_state_out_0",
                Qwen4Architecture.PLE_CONV_STATE_OUT_PREFIX + 1, Qwen4Architecture.QSA_K_CACHE_OUT_PREFIX + 1);
        refTokens[0] = refOut.get("lm_logits").get(NDArrayIndex.point(0), NDArrayIndex.point(prefillLen - 1), NDArrayIndex.all())
                .argMax(0).getInt(0);
        INDArray curGdn = refOut.get("gdn_state_out_0");
        INDArray curConv = refOut.get("conv_state_out_0");
        INDArray curPleConv = refOut.get(Qwen4Architecture.PLE_CONV_STATE_OUT_PREFIX + 1);
        INDArray curQsaK = refOut.get(Qwen4Architecture.QSA_K_CACHE_OUT_PREFIX + 1);

        for (int step = 1; step < numSteps; step++) {
            int pos = prefillLen + step - 1;
            INDArray tokArr = Nd4j.createFromArray(new long[][]{{refTokens[step - 1]}});
            Map<String, INDArray> stepFeed = new HashMap<>();
            stepFeed.put("input_ids", tokArr);
            stepFeed.put("position_offset", Nd4j.scalar(DataType.INT64, (long) pos));
            stepFeed.put("cache_position", Nd4j.scalar(DataType.INT64, (long) pos));
            stepFeed.put("actual_sequence_length", Nd4j.scalar(DataType.INT64, 1L));
            stepFeed.put("_causal_mask", DecoderInputBuilder.buildInGraphDecodeMask(pos, maxKv, DataType.FLOAT));
            stepFeed.put(Qwen4Architecture.PLE_NGRAM_IDS_INPUT, refHasher.computeHashIds(tokArr, refPleHist, true));
            stepFeed.put("past_gdn_state.0", curGdn);
            stepFeed.put("past_conv_state.0", curConv);
            stepFeed.put(Qwen4Architecture.PLE_CONV_STATE_PREFIX + 1, curPleConv);
            stepFeed.put("past_key_values.1.key", refKvK);
            stepFeed.put("past_key_values.1.value", refKvV);
            stepFeed.put(Qwen4Architecture.QSA_K_CACHE_PREFIX + 1, curQsaK);

            Map<String, INDArray> stepOut = sdRef.output(stepFeed,
                    "lm_logits", "gdn_state_out_0", "conv_state_out_0",
                    Qwen4Architecture.PLE_CONV_STATE_OUT_PREFIX + 1, Qwen4Architecture.QSA_K_CACHE_OUT_PREFIX + 1);
            refTokens[step] = stepOut.get("lm_logits").get(NDArrayIndex.point(0), NDArrayIndex.point(0), NDArrayIndex.all())
                    .argMax(0).getInt(0);
            curGdn = stepOut.get("gdn_state_out_0");
            curConv = stepOut.get("conv_state_out_0");
            curPleConv = stepOut.get(Qwen4Architecture.PLE_CONV_STATE_OUT_PREFIX + 1);
            curQsaK = stepOut.get(Qwen4Architecture.QSA_K_CACHE_OUT_PREFIX + 1);
        }
        for (int t = 0; t < numSteps; t++) {
            assertTrue(refTokens[t] != 31, "Synthetic greedy test unexpectedly emitted EOS=31 at step " + t);
        }

        // 1. Native speculative MTP_AUTO decode on Qwen4 (GDN + QSA + PLE + bundled MTP QSA head)
        sdNative.setDspNativeAutoCompileEnabled(true);
        org.eclipse.deeplearning4j.llm.generation.GenerationPipelineConfig mtpCfg =
                org.eclipse.deeplearning4j.llm.generation.GenerationPipelineConfig.builder()
                        .decoder(sdNative)
                        .tokenizer(tok)
                        .samplingConfig(org.eclipse.deeplearning4j.llm.generation.sampling.SamplingConfig.greedy())
                        .maxKvCacheLength(maxKv)
                        .maxNewTokens(numSteps)
                        .speculativeDrafter(org.eclipse.deeplearning4j.llm.generation.SpeculativeDrafter.MTP_AUTO)
                        .maxSpeculativeTokens(3)
                        .graphOptimizerEnabled(false)
                        .dspEnabled(true)
                        .build();

        try (GenerationPipeline mtpPipeline = GenerationPipeline.create(mtpCfg)) {
            org.eclipse.deeplearning4j.llm.generation.GenerationResult oneShot = mtpPipeline.generate("hi", numSteps);
            Map<String, Object> diag = mtpPipeline.getDecodingDiagnostics();
            assertEquals(Boolean.TRUE, diag.get("bundledMtpActive"),
                    "Round 153 Qwen4 bundled QSA+PLE MTP must activate bundledMtpActive: " + diag);
            long specSteps = ((Number) diag.getOrDefault("speculativeSteps", 0L)).longValue();
            assertTrue(specSteps > 0,
                    "Round 153 Qwen4 bundled QSA+PLE MTP must execute speculative verification steps: " + diag);
            double nativeTps = ((Number) diag.get("lastDecodeTokensPerSecond")).doubleValue();
            assertTrue(nativeTps > 0.0,
                    "Round 153 Qwen4 bundled MTP must run in native AutoregressiveDecode: " + diag);
            assertArrayEquals(refTokens, oneShot.getTokenIds(),
                    "Round 153 Qwen4 bundled QSA+PLE MTP speculative tokens must match scalar reference bit-for-bit");

            // 2. Multi-turn continuation (6 + 6 tokens) verifying PLE + MTP QSA cache carry-over
            try (GenerationPipeline.GenerationSession session = mtpPipeline.startSession("hi", maxKv)) {
                org.eclipse.deeplearning4j.llm.generation.GenerationResult part1 = session.generate(6);
                org.eclipse.deeplearning4j.llm.generation.GenerationResult part2 = session.continueGeneration(6);
                int[] combined = new int[part1.getTokenIds().length + part2.getTokenIds().length];
                System.arraycopy(part1.getTokenIds(), 0, combined, 0, part1.getTokenIds().length);
                System.arraycopy(part2.getTokenIds(), 0, combined, part1.getTokenIds().length, part2.getTokenIds().length);
                assertArrayEquals(refTokens, combined,
                        "Round 153 multi-turn continueGeneration Qwen4 bundled MTP tokens must match reference bit-for-bit");
            }
        }
    }

    @Test
    @DisplayName("Round 154b: Qwen4 Q8_0 quantized MTP eh_proj (new rank-3 builder + legacy rank-4 .sdz compat rewrite) matches scalar bit-for-bit on GPU")
    void testRound154bQwen4QuantizedMtpEhProjAndLegacyRank4CompatParity() throws IOException {
        Nd4j.getRandom().setSeed(1542L);
        int hc = 2, D = 32, lo = 16;
        int H = 2, Hkv = 1, headDim = 16;
        int vocab = 32, maxKv = 32;
        int gdnKeyHeads = 2, gdnValHeads = 2, gdnHeadDim = 16, gdnConvK = 3;
        int idxH = 2, idxD = 16;
        int pleNgramSize = 3, pleHeadsPerNgram = 2, pleHeadDim = 4, pleEmbedDim = 16;

        ArchitectureConfig cfg = ArchitectureConfig.builder()
                .numLayers(2)
                .numMtpLayers(1)
                .exportRecurrentStatePrefixes(true)
                .hiddenSize(D)
                .intermediateSize(32)
                .numAttentionHeads(H)
                .numKVHeads(Hkv)
                .headDim(headDim)
                .vocabSize(vocab)
                .contextLength(maxKv)
                .layerNormEpsilon(1e-6f)
                .useRotaryEmbeddings(true)
                .ropeFreqBase(10000.0f)
                .ropeDimensionCount(headDim)
                .layerTypes(List.of("linear_attention", "full_attention"))
                .ssmGroupCount(gdnKeyHeads)
                .gdnOutputGateType("sigmoid")
                .hyperConnectionCount(hc)
                .hyperConnectionLowRank(lo)
                .indexerNumHeads(idxH)
                .indexerKvHeads(1)
                .indexerHeadDim(idxD)
                .indexerBudget(4)
                .indexerCompressRatio(2)
                .pleLayerIds(List.of(1))
                .pleEmbedDim(pleEmbedDim)
                .pleConvKernelSize(4)
                .pleNgramSize(pleNgramSize)
                .pleHeadsPerNgram(pleHeadsPerNgram)
                .pleEosTokenId(2)
                .pleLayerMultipliers(List.of(1000000007L, 0x2545F4914F6CDD1DL, 0x517CC1B727220A95L))
                .pleHeadOffsets(List.of(0L, 16L, 32L, 48L))
                .pleHeadVocabSizes(List.of(13L, 13L, 13L, 13L))
                .build();

        Map<String, INDArray> rawWeights = buildSyntheticQwen4Weights(
                cfg, gdnKeyHeads, gdnValHeads, gdnHeadDim, gdnConvK, 64, pleHeadDim, true);
        rawWeights.get("output.weight").putRow(31, Nd4j.zeros(DataType.FLOAT, D));
        // Quantize blk.2.nextn.eh_proj.weight as Q8_0 so Qwen4Architecture emits ggml_qmatmul for MTP eh_proj
        String ehKey = "blk.2.nextn.eh_proj.weight";
        INDArray ehWeight = rawWeights.get(ehKey);
        byte[] q8Bytes = QuantizerFactory.quantize(ehWeight, GGMLDataType.GGML_TYPE_Q8_0);
        rawWeights.put(ehKey, Nd4j.createFromArray(q8Bytes));
        rawWeights.put(ehKey + ".__q__", Nd4j.createFromArray(
                (long) GGMLDataType.GGML_TYPE_Q8_0.toGgmlQuantType(), ehWeight.size(0), ehWeight.size(1)));

        Map<String, INDArray> refWeights = new LinkedHashMap<>();
        Map<String, INDArray> newWeights = new LinkedHashMap<>();
        Map<String, INDArray> legacyWeights = new LinkedHashMap<>();
        for (Map.Entry<String, INDArray> e : rawWeights.entrySet()) {
            refWeights.put(e.getKey(), e.getValue().dup('c'));
            newWeights.put(e.getKey(), e.getValue().dup('c'));
            legacyWeights.put(e.getKey(), e.getValue().dup('c'));
        }

        ConversionOptions convOpts = ConversionOptions.builder().targetDataType(DataType.FLOAT).build();
        Qwen4Architecture arch = new Qwen4Architecture();
        SameDiff sdRef = arch.buildGraph(SameDiff.create(), cfg, refWeights, convOpts);
        SameDiff sdNew = arch.buildGraph(SameDiff.create(), cfg, newWeights, convOpts);
        SameDiff sdLegacy = arch.buildGraph(SameDiff.create(), cfg, legacyWeights, convOpts);

        assertTrue(sdNew.hasVariable("mtp_eh_proj_3d"), "New Qwen4Architecture must emit rank-3 mtp_eh_proj_3d");

        // Mutate sdLegacy to reproduce pre-Round-154b .sdz files where mtp_eh_proj_4d ran ggml_qmatmul directly on rank-4 mtp_eh_concat
        sdLegacy.renameVariable("mtp_eh_proj_3d", "mtp_eh_proj_4d");
        org.nd4j.autodiff.samediff.internal.Variable legacyProjVar = sdLegacy.getVariables().get("mtp_eh_proj_4d");
        org.nd4j.autodiff.samediff.internal.SameDiffOp legacyProjOp = sdLegacy.getOps().get(legacyProjVar.getOutputOfOp());
        List<String> legacyInputs = new ArrayList<>(legacyProjOp.getInputsToOp());
        String old3dInput = legacyInputs.get(0);
        legacyInputs.set(0, "mtp_eh_concat");
        legacyProjOp.setInputsToOp(legacyInputs);
        sdLegacy.getVariables().get(old3dInput).getInputsForOp().remove(legacyProjOp.getName());
        sdLegacy.getVariables().get("mtp_eh_concat").getInputsForOp().add(legacyProjOp.getName());

        Map<String, Integer> vocabMap = new HashMap<>();
        for (int i = 0; i < vocab; i++) vocabMap.put("t" + i, i);
        org.eclipse.deeplearning4j.llm.tokenizer.Tokenizer tok = new org.eclipse.deeplearning4j.llm.tokenizer.Tokenizer() {
            @Override
            public org.eclipse.deeplearning4j.llm.tokenizer.Encoding encode(String text, boolean addSpecialTokens) {
                return org.eclipse.deeplearning4j.llm.tokenizer.Encoding.builder()
                        .ids(new int[]{1, 5, 11, 7})
                        .tokens(new String[]{"t1", "t5", "t11", "t7"})
                        .attentionMask(new int[]{1, 1, 1, 1})
                        .build();
            }
            @Override
            public List<org.eclipse.deeplearning4j.llm.tokenizer.Encoding> encodeBatch(List<String> texts, boolean addSpecialTokens) {
                List<org.eclipse.deeplearning4j.llm.tokenizer.Encoding> out = new ArrayList<>();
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
            @Override public int getVocabSize() { return vocab; }
            @Override public Integer getTokenId(String token) { return vocabMap.get(token); }
            @Override public String getToken(int id) { return (id >= 0 && id < vocab) ? ("t" + id) : null; }
            @Override public Map<String, Integer> getVocab() { return vocabMap; }
            @Override public int getPadTokenId() { return 0; }
            @Override public int getBosTokenId() { return 1; }
            @Override public int getEosTokenId() { return 31; }
            @Override public int getUnkTokenId() { return 0; }
            @Override public boolean isValid() { return true; }
            @Override public void close() {}
        };

        int numSteps = 10;
        int[] refTokens;
        sdRef.setDspNativeAutoCompileEnabled(true);
        org.eclipse.deeplearning4j.llm.generation.GenerationPipelineConfig refCfg =
                org.eclipse.deeplearning4j.llm.generation.GenerationPipelineConfig.builder()
                .decoder(sdRef).tokenizer(tok)
                .samplingConfig(org.eclipse.deeplearning4j.llm.generation.sampling.SamplingConfig.greedy())
                .maxPrefillLength(16).maxKvCacheLength(maxKv).maxNewTokens(numSteps)
                .maxSpeculativeTokens(0)
                .graphOptimizerEnabled(true)
                .dspEnabled(true).build();
        try (GenerationPipeline refPipeline = GenerationPipeline.create(refCfg)) {
            refTokens = refPipeline.generate("hi", numSteps).getTokenIds();
        }

        // 1. Newly imported rank-3 quantized Qwen4 MTP
        sdNew.setDspNativeAutoCompileEnabled(true);
        org.eclipse.deeplearning4j.llm.generation.GenerationPipelineConfig newCfg =
                org.eclipse.deeplearning4j.llm.generation.GenerationPipelineConfig.builder()
                .decoder(sdNew).tokenizer(tok)
                .samplingConfig(org.eclipse.deeplearning4j.llm.generation.sampling.SamplingConfig.greedy())
                .maxPrefillLength(16).maxKvCacheLength(maxKv).maxNewTokens(numSteps)
                .speculativeDrafter(org.eclipse.deeplearning4j.llm.generation.SpeculativeDrafter.MTP_AUTO)
                .maxSpeculativeTokens(3)
                .graphOptimizerEnabled(true)
                .dspEnabled(true).build();
        try (GenerationPipeline pNew = GenerationPipeline.create(newCfg)) {
            int[] newTokens = pNew.generate("hi", numSteps).getTokenIds();
            Map<String, Object> diag = pNew.getDecodingDiagnostics();
            assertEquals(Boolean.TRUE, diag.get("bundledMtpActive"), "New Q8_0 Qwen4 MTP must activate: " + diag);
            assertArrayEquals(refTokens, newTokens, "New Q8_0 rank-3 Qwen4 MTP must match scalar bit-for-bit");
        }

        // 2. Legacy pre-Round-154b rank-4 mtp_eh_proj_4d .sdz auto-repaired by GenerationPipeline
        sdLegacy.setDspNativeAutoCompileEnabled(true);
        org.eclipse.deeplearning4j.llm.generation.GenerationPipelineConfig legacyCfg =
                org.eclipse.deeplearning4j.llm.generation.GenerationPipelineConfig.builder()
                .decoder(sdLegacy).tokenizer(tok)
                .samplingConfig(org.eclipse.deeplearning4j.llm.generation.sampling.SamplingConfig.greedy())
                .maxPrefillLength(16).maxKvCacheLength(maxKv).maxNewTokens(numSteps)
                .speculativeDrafter(org.eclipse.deeplearning4j.llm.generation.SpeculativeDrafter.MTP_AUTO)
                .maxSpeculativeTokens(3)
                .graphOptimizerEnabled(true)
                .dspEnabled(true).build();
        try (GenerationPipeline pLegacy = GenerationPipeline.create(legacyCfg)) {
            int[] legacyTokens = pLegacy.generate("hi", numSteps).getTokenIds();
            Map<String, Object> diag = pLegacy.getDecodingDiagnostics();
            assertEquals(Boolean.TRUE, diag.get("bundledMtpActive"), "Repaired legacy Q8_0 Qwen4 MTP must activate: " + diag);
            assertArrayEquals(refTokens, legacyTokens, "Repaired legacy rank-4 Q8_0 Qwen4 MTP must match scalar bit-for-bit");
        }
    }

    @Test
    @DisplayName("Round 162: 2-warp/row split-K Down MoE (dIn<=1024, hExp>=2048) + LDG.128 MXFP4/IQ3_S/IQ3_XXS parity")
    void testRound162Split2WarpDownMxfp4Iq3Parity() {
        // Exact NemoChonk latent-MoE geometry (dIn=768 <= 1024, hExp=4096 >= 2048, T=1) triggering
        // splitDown2 (moeIndexedDownExtDecodeKernelT<Q, 2>) and LDG.128 MXFP4 decode!
        final int E = 4, D = 768, H = 4096, K = 3, T = 1;
        java.util.Random rng = new java.util.Random(162L);

        INDArray x = Nd4j.rand(DataType.FLOAT, 1, T, D).sub(0.5f).mul(0.25f);
        INDArray topkIdx = Nd4j.createFromArray(new int[]{0, 2, 3}).reshape('c', 1, T, K);
        INDArray topkWgt = Nd4j.createFromArray(new float[]{0.5f, 0.3f, 0.2f}).reshape('c', 1, T, K);

        // 1. MXFP4 (quant=23) Up + Down (both LDG.128 + splitDown2)
        org.nd4j.ggml.quantization.MXFP4Dequantizer mxfp4Deq = new org.nd4j.ggml.quantization.MXFP4Dequantizer();
        int mxUpRowBytes = (D / 32) * 17;
        int mxDnRowBytes = (H / 32) * 17;
        byte[] mxUpPacked = new byte[E * H * mxUpRowBytes];
        byte[] mxDnPacked = new byte[E * D * mxDnRowBytes];
        fillValidMxfp4Blocks(rng, mxUpPacked);
        fillValidMxfp4Blocks(rng, mxDnPacked);
        INDArray mxUpU8 = unsignedByteArray(mxUpPacked, E, H, mxUpRowBytes);
        INDArray mxDnU8 = unsignedByteArray(mxDnPacked, E, D, mxDnRowBytes);
        INDArray mxUpF = Nd4j.createFromArray(mxfp4Deq.dequantize(mxUpPacked, (long) E * H * D)).reshape('c', E, H, D);
        INDArray mxDnF = Nd4j.createFromArray(mxfp4Deq.dequantize(mxDnPacked, (long) E * D * H)).reshape('c', E, D, H);

        INDArray mxDense = Nd4j.exec(new org.nd4j.linalg.api.ops.impl.transforms.custom.MoeIndexedFfn(
                x, mxUpF, mxDnF, topkIdx, topkWgt, null, null,
                org.nd4j.linalg.api.ops.impl.transforms.custom.MoeIndexedFfn.ACT_CLAMPED_SQUARED_RELU, 16.0f, false))[0];
        INDArray mxPacked = Nd4j.exec(org.nd4j.linalg.api.ops.impl.transforms.custom.MoeIndexedFfn.ggmlPacked(
                x, mxUpU8, mxDnU8, topkIdx, topkWgt,
                org.nd4j.linalg.api.ops.impl.transforms.custom.MoeIndexedFfn.ACT_CLAMPED_SQUARED_RELU, 16.0f, false,
                23, 23))[0];
        double mxDiff = org.nd4j.linalg.ops.transforms.Transforms.abs(mxDense.sub(mxPacked)).maxNumber().doubleValue();
        double mxRefMax = Math.max(1.0, org.nd4j.linalg.ops.transforms.Transforms.abs(mxDense).maxNumber().doubleValue());
        assertFalse(mxPacked.isNaN().any(), "Round 162 MXFP4 splitDown2 NaN");
        assertTrue(mxDiff <= 2e-3 * mxRefMax, "Round 162 MXFP4 splitDown2 maxDiff=" + mxDiff + " refMax=" + mxRefMax);

        // 2. Mixed MXFP4 Up (23) + IQ3_S (17) & IQ3_XXS (14) Down (exact NemoChonk layers!)
        int[][] downFmts = new int[][]{
                {17, 110}, // IQ3_S
                {14, 98},  // IQ3_XXS
        };
        for (int[] fmt : downFmts) {
            int dnQ = fmt[0];
            int bpb = fmt[1];
            int dnBlocksPerRow = H / 256;
            byte[] dnPacked = makeFiniteSuperBlocks(rng, E * D * dnBlocksPerRow, bpb, 0, -1);
            INDArray dnU8 = unsignedByteArray(dnPacked, E, D, dnBlocksPerRow * bpb);
            INDArray dnF = Nd4j.exec(new org.nd4j.linalg.api.ops.impl.transforms.custom.GGMLDequantize(
                    dnU8.reshape('c', (long) E * D * dnBlocksPerRow * bpb), dnQ, DataType.FLOAT, new long[]{E, D, H}))[0];

            INDArray dense = Nd4j.exec(new org.nd4j.linalg.api.ops.impl.transforms.custom.MoeIndexedFfn(
                    x, mxUpF, dnF, topkIdx, topkWgt, null, null,
                    org.nd4j.linalg.api.ops.impl.transforms.custom.MoeIndexedFfn.ACT_CLAMPED_SQUARED_RELU, 16.0f, false))[0];
            INDArray packed = Nd4j.exec(org.nd4j.linalg.api.ops.impl.transforms.custom.MoeIndexedFfn.ggmlPacked(
                    x, mxUpU8, dnU8, topkIdx, topkWgt,
                    org.nd4j.linalg.api.ops.impl.transforms.custom.MoeIndexedFfn.ACT_CLAMPED_SQUARED_RELU, 16.0f, false,
                    23, dnQ))[0];
            double diff = org.nd4j.linalg.ops.transforms.Transforms.abs(dense.sub(packed)).maxNumber().doubleValue();
            double refMax = Math.max(1.0, org.nd4j.linalg.ops.transforms.Transforms.abs(dense).maxNumber().doubleValue());
            assertFalse(packed.isNaN().any(), "Round 162 splitDown2 NaN for downQuant=" + dnQ);
            assertTrue(diff <= 2e-3 * refMax, "Round 162 splitDown2 downQuant=" + dnQ + " maxDiff=" + diff + " refMax=" + refMax);
        }
    }

    private static byte[] makeFiniteSuperBlocks(java.util.Random rng, int nBlocks, int bpb, int hOff0, int hOff1) {
        byte[] buf = new byte[nBlocks * bpb];
        rng.nextBytes(buf);
        for (int b = 0; b < nBlocks; b++) {
            int off = b * bpb;
            // Small positive finite FP16 (~0.0039 = 0x1800) so products stay well-conditioned
            buf[off + hOff0] = 0x00;
            buf[off + hOff0 + 1] = 0x18;
            if (hOff1 >= 0) {
                buf[off + hOff1] = 0x00;
                buf[off + hOff1 + 1] = 0x18;
            }
        }
        return buf;
    }

    private static INDArray unsignedByteArray(byte[] raw, long... shape) {
        INDArray arr = Nd4j.createUninitialized(DataType.UINT8, shape, 'c');
        for (int i = 0; i < raw.length; i++) {
            arr.data().put(i, raw[i] & 0xFF);
        }
        return arr;
    }

    private static void fillValidQ8_0Blocks(java.util.Random rng, byte[] buf) {
        int nBlocks = buf.length / 34;
        for (int b = 0; b < nBlocks; b++) {
            int off = b * 34;
            // FP16 scale ~ 0.005 (0x1D1E is small positive fp16 ~0.005)
            buf[off] = (byte) 0x1E;
            buf[off + 1] = (byte) 0x1D;
            for (int j = 0; j < 32; j++) {
                buf[off + 2 + j] = (byte) (rng.nextInt(121) - 60);
            }
        }
    }

    private static void fillValidMxfp4Blocks(java.util.Random rng, byte[] buf) {
        int nBlocks = buf.length / 17;
        for (int b = 0; b < nBlocks; b++) {
            int off = b * 17;
            buf[off] = (byte) (122 + rng.nextInt(4)); // UE8M0 small scale ~2^-5 .. 2^-2
            for (int j = 0; j < 16; j++) {
                buf[off + 1 + j] = (byte) rng.nextInt(256);
            }
        }
    }

    @Test
    @DisplayName("Qwen4SafeTensorsBuilder: config detection, HF->GGUF weight translation, FP8 block scales, forward pass")
    void testQwen4SafeTensorsBuilderAndFp8() {
        Map<String, Object> textCfg = new HashMap<>();
        textCfg.put("model_type", "qwen4_text");
        textCfg.put("num_hidden_layers", 2);
        textCfg.put("hidden_size", 32);
        textCfg.put("intermediate_size", 32);
        textCfg.put("num_attention_heads", 4);
        textCfg.put("num_key_value_heads", 2);
        textCfg.put("head_dim", 16);
        textCfg.put("vocab_size", 64);
        textCfg.put("max_position_embeddings", 64);
        textCfg.put("rms_norm_eps", 1e-6);
        textCfg.put("layer_types", List.of("linear_attention", "full_attention"));
        textCfg.put("hc_count", 2);
        textCfg.put("hc_lowrank", 16);
        textCfg.put("linear_num_key_heads", 2);
        textCfg.put("output_gate_type", "sigmoid");
        textCfg.put("indexer_n_heads", 2);
        textCfg.put("indexer_kv_heads", 1);
        textCfg.put("indexer_head_dim", 16);
        textCfg.put("indexer_budget", 8);
        textCfg.put("indexer_compress_ratio", 2);
        textCfg.put("ple_layer_ids", List.of(1)); // 1-indexed -> 0-indexed layer 0!
        textCfg.put("ple_embed_dim", 32);
        textCfg.put("ple_conv_kernel_size", 4);
        textCfg.put("ngram_size", 3);
        textCfg.put("heads_per_ngram", 2);
        textCfg.put("eos_token_id", 0);
        textCfg.put("rope_parameters", Map.of(
                "rope_theta", 10_000_000.0,
                "partial_rotary_factor", 0.5,
                "mrope_section", List.of(2, 1, 1)
        ));

        Map<String, Object> rootCfg = new HashMap<>();
        rootCfg.put("architectures", List.of("Qwen4ForConditionalGeneration"));
        rootCfg.put("model_type", "qwen4");
        rootCfg.put("text_config", textCfg);
        rootCfg.put("quantization_config", Map.of("quant_method", "fp8", "weight_block_size", List.of(16, 16)));

        SafeTensorsArchitecture detected = SafeTensorsArchitectureRegistry.detect(rootCfg);
        assertInstanceOf(Qwen4SafeTensorsBuilder.class, detected);

        ArchitectureConfig parsed = Qwen4SafeTensorsBuilder.parseArchitectureConfig(rootCfg);
        assertEquals(List.of(0), parsed.getPleLayerIds(), "1-indexed HF ple_layer_ids=[1] must map to [0]");
        assertEquals("sigmoid", parsed.getGdnOutputGateType());
        assertEquals(8, parsed.getRopeDimensionCount());
        assertTrue(parsed.isExportRecurrentStatePrefixes(),
                "Round 182: Qwen4SafeTensorsBuilder must honor ModelArchitecture.recurrentStatePrefixesRequested()");
        assertTrue(parsed.isInPlaceRecurrentStateCommit(),
                "Round 182: Qwen4SafeTensorsBuilder must honor ModelArchitecture.inPlaceRecurrentStateCommitRequested()");

        // Populate HF SafeTensors weights including FP8 weight_scale_inv and sharded PLE embedding
        Map<String, INDArray> hf = new LinkedHashMap<>();
        String p = "model.language_model.";
        int D = 32, hc = 2, hcD = hc * D, lo = 16;
        hf.put(p + "embed_tokens.weight", rand(64, D));
        hf.put("lm_head.weight", rand(64, D));
        hf.put(p + "hyper_connection_mixer.norm.weight", Nd4j.zeros(DataType.FLOAT, hcD));
        hf.put(p + "hyper_connection_mixer.down.weight", rand(lo, hcD));
        hf.put(p + "hyper_connection_mixer.up.weight", rand(hcD, lo));

        // Sharded PLE table (2 shards of 32x8 = 64x8)
        hf.put(p + "layers.0.ple.ple_embedding.ngram_embedding_parts.0.weight", rand(32, 8));
        hf.put(p + "layers.0.ple.ple_embedding.ngram_embedding_parts.1.weight", rand(32, 8));
        hf.put(p + "layers.0.ple.key_proj.weight", rand(hcD, 32));
        hf.put(p + "layers.0.ple.value_proj.weight", rand(D, 32));
        hf.put(p + "layers.0.ple.key_norm.weight", Nd4j.zeros(DataType.FLOAT, hcD));
        hf.put(p + "layers.0.ple.query_norm.weight", Nd4j.zeros(DataType.FLOAT, hcD));
        hf.put(p + "layers.0.ple.conv_norm.weight", Nd4j.zeros(DataType.FLOAT, hcD));
        hf.put(p + "layers.0.ple.conv.weight", rand(hcD, 1, 4));

        // Layer 0 (GDN) + Layer 1 (QSA) with FP8 block-quantized dense MLP weights
        for (int i = 0; i < 2; i++) {
            String lp = p + "layers." + i + ".";
            hf.put(lp + "attn_hyper_connection.norm.weight", Nd4j.zeros(DataType.FLOAT, hcD));
            hf.put(lp + "attn_hyper_connection.down.weight", rand(lo, hcD));
            hf.put(lp + "attn_hyper_connection.up.weight", rand(hcD, lo));
            hf.put(lp + "attn_hyper_connection.block_inject_weight.weight", rand(hc, hcD));
            hf.put(lp + "mlp_hyper_connection.norm.weight", Nd4j.zeros(DataType.FLOAT, hcD));
            hf.put(lp + "mlp_hyper_connection.down.weight", rand(lo, hcD));
            hf.put(lp + "mlp_hyper_connection.up.weight", rand(hcD, lo));
            hf.put(lp + "mlp_hyper_connection.block_inject_weight.weight", rand(hc, hcD));

            // FP8 [16, 16] block-quantized MLP
            for (String proj : new String[]{"gate_proj", "up_proj", "down_proj"}) {
                hf.put(lp + "mlp." + proj + ".weight", rand(D, D).castTo(DataType.FLOAT8));
                hf.put(lp + "mlp." + proj + ".weight_scale_inv", Nd4j.ones(DataType.FLOAT, D / 16, D / 16).muli(0.5f));
            }
        }
        // Layer 0 GDN
        String l0 = p + "layers.0.linear_attn.";
        int qkDim = 2 * 8, vDim = 4 * 8, qkvDim = 2 * qkDim + vDim;
        hf.put(l0 + "in_proj_qkv.weight", rand(qkvDim, D));
        hf.put(l0 + "in_proj_z.weight", rand(vDim, D));
        hf.put(l0 + "in_proj_b.weight", rand(4, D));
        hf.put(l0 + "in_proj_a.weight", rand(4, D));
        hf.put(l0 + "conv1d.weight", rand(qkvDim, 1, 4));
        hf.put(l0 + "A_log", Nd4j.zeros(DataType.FLOAT, 4));
        hf.put(l0 + "dt_bias", Nd4j.zeros(DataType.FLOAT, 4));
        hf.put(l0 + "norm.weight", Nd4j.ones(DataType.FLOAT, 8));
        hf.put(l0 + "out_proj.weight", rand(D, vDim));

        // Layer 1 QSA (with fused index_qk_proj in FP8!)
        String l1 = p + "layers.1.self_attn.";
        hf.put(l1 + "q_proj.weight", rand(2 * 4 * 16, D));
        hf.put(l1 + "k_proj.weight", rand(2 * 16, D));
        hf.put(l1 + "v_proj.weight", rand(2 * 16, D));
        hf.put(l1 + "o_proj.weight", rand(D, 4 * 16));
        hf.put(l1 + "q_norm.weight", Nd4j.zeros(DataType.FLOAT, 16));
        hf.put(l1 + "k_norm.weight", Nd4j.zeros(DataType.FLOAT, 16));
        hf.put(l1 + "indexer.index_qk_proj.weight", rand(3 * 16, D).castTo(DataType.FLOAT8));
        hf.put(l1 + "indexer.index_qk_proj.weight_scale_inv", Nd4j.ones(DataType.FLOAT, 3, 2).muli(0.25f));
        hf.put(l1 + "indexer.q_layernorm.weight", Nd4j.zeros(DataType.FLOAT, 16));
        hf.put(l1 + "indexer.k_layernorm.weight", Nd4j.zeros(DataType.FLOAT, 16));

        SameDiff sd = detected.buildGraph(hf, rootCfg);
        assertNotNull(sd);

        Map<String, INDArray> feed = new HashMap<>();
        feed.put("input_ids", Nd4j.createFromArray(new long[][]{{1, 2, 3, 4}}));
        feed.put("position_offset", Nd4j.scalar(DataType.INT64, 0L));
        feed.put("cache_position", Nd4j.scalar(DataType.INT64, 0L));
        feed.put("actual_sequence_length", Nd4j.scalar(DataType.INT64, 4L));
        feed.put("_causal_mask", DecoderInputBuilder.buildInGraphCausalMask(4, 4, DataType.FLOAT));
        feed.put(Qwen4Architecture.PLE_NGRAM_IDS_INPUT, Nd4j.zeros(DataType.INT64, 1, 4, 4));
        feed.put("past_gdn_state.0", Nd4j.zeros(DataType.FLOAT, 1, 4, 8, 8));
        feed.put("past_conv_state.0", Nd4j.zeros(DataType.FLOAT, 1, qkvDim, 3));
        feed.put(Qwen4Architecture.PLE_CONV_STATE_PREFIX + 0, Nd4j.zeros(DataType.FLOAT, 1, hcD, 9));
        feed.put("past_key_values.1.key", Nd4j.zeros(DataType.FLOAT, 1, 4, 2, 16));
        feed.put("past_key_values.1.value", Nd4j.zeros(DataType.FLOAT, 1, 4, 2, 16));
        feed.put(Qwen4Architecture.QSA_K_CACHE_PREFIX + 1, Nd4j.zeros(DataType.FLOAT, 1, 4, 16));
        if (sd.hasVariable(org.nd4j.ggml.architecture.ModelArchitecture.RECURRENT_STATE_COMMIT_NAME)) {
            feed.put(org.nd4j.ggml.architecture.ModelArchitecture.RECURRENT_STATE_COMMIT_NAME, Nd4j.scalar(DataType.INT32, 0));
        }

        INDArray logits = sd.outputSingle(feed, "lm_logits_last");
        assertArrayEquals(new long[]{1, 1, 64}, logits.shape());
        assertAllFinite(logits, "Qwen4 SafeTensors FP8 logits");
    }

    @Test
    @DisplayName("Qwen4 chat template matches official encoding_qwen4.py protocol")
    void testQwen4ChatTemplate() {
        List<FamilyMessage> msgs = List.of(
                FamilyMessage.developer("Be concise."),
                FamilyMessage.user("2+2?"),
                FamilyMessage.assistantThinking("4", "2 plus 2 is 4"),
                FamilyMessage.toolResult("call_1", "{\"ok\":true}"),
                FamilyMessage.user("Now 3+3?")
        );

        // High effort + preserve_thinking=true
        FamilyChatOptions highOpts = FamilyChatOptions.builder()
                .qwenReasoningEffort(FamilyChatOptions.QwenReasoningEffort.HIGH)
                .preserveThinking(true)
                .enableThinking(true)
                .addGenerationPrompt(true)
                .build();
        String renderedHigh = FamilyChatTemplates.qwen4().apply(msgs, highOpts);
        assertEquals(
                "<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n"
                        + "<|im_start|>system\nBe concise.<|im_end|>\n"
                        + "<|im_start|>user\n2+2?<|im_end|>\n"
                        + "<|im_start|>assistant\n<think>2 plus 2 is 4</think>4<|im_end|>\n"
                        + "<|im_start|>tool\n{\"ok\":true}\n<|im_end|>\n"
                        + "<|im_start|>user\nNow 3+3?<|im_end|>\n"
                        + "<|im_start|>assistant\n<think>",
                renderedHigh);

        // Off effort + preserve_thinking=false clears earlier reasoning and closes <think></think>
        FamilyChatOptions offOpts = FamilyChatOptions.builder()
                .enableThinking(false)
                .preserveThinking(false)
                .addGenerationPrompt(true)
                .build();
        String renderedOff = FamilyChatTemplates.qwen4().apply(msgs, offOpts);
        assertEquals(
                "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n"
                        + "<|im_start|>system\nBe concise.<|im_end|>\n"
                        + "<|im_start|>user\n2+2?<|im_end|>\n"
                        + "<|im_start|>assistant\n<think></think>4<|im_end|>\n"
                        + "<|im_start|>tool\n{\"ok\":true}\n<|im_end|>\n"
                        + "<|im_start|>user\nNow 3+3?<|im_end|>\n"
                        + "<|im_start|>assistant\n<think></think>",
                renderedOff);
    }

    // ========================================================================
    // Helpers
    // ========================================================================

    private static Map<String, INDArray> buildSyntheticQwen4Weights(
            ArchitectureConfig cfg, int gdnKeyHeads, int gdnValHeads, int gdnHeadDim, int gdnConvK,
            int pleTableRows, int pleHeadDim, boolean includeMtp) {
        Map<String, INDArray> w = new LinkedHashMap<>();
        int D = cfg.getHiddenSize();
        int hc = cfg.getHyperConnectionCount();
        int hcD = hc * D;
        int lo = cfg.getHyperConnectionLowRank();
        int H = cfg.getNumAttentionHeads();
        int Hkv = cfg.getNumKVHeads();
        int headDim = cfg.getHeadDimension();
        int idxH = cfg.getIndexerNumHeads();
        int idxD = cfg.getIndexerHeadDim();

        w.put("token_embd.weight", rand(cfg.getVocabSize(), D));
        w.put("output.weight", rand(cfg.getVocabSize(), D));
        w.put("output_hc_norm.weight", Nd4j.ones(DataType.FLOAT, hcD));
        w.put("output_hc_down.weight", rand(lo, hcD));
        w.put("output_hc_up.weight", rand(hcD, lo));

        if (cfg.getPleLayerIds() != null && !cfg.getPleLayerIds().isEmpty()) {
            w.put("per_layer_token_embd.weight", rand(pleTableRows, pleHeadDim));
        }

        int totalLayers = cfg.getNumLayers() + (includeMtp ? cfg.getNumMtpLayers() : 0);
        for (int i = 0; i < totalLayers; i++) {
            String blk = "blk." + i + ".";
            boolean isMtp = i >= cfg.getNumLayers();
            boolean isLinear = !isMtp && i < cfg.getLayerTypes().size()
                    && "linear_attention".equals(cfg.getLayerTypes().get(i));

            // HC weights (test both split and merged down_inject!)
            w.put(blk + "hc_attn_norm.weight", Nd4j.ones(DataType.FLOAT, hcD));
            if (i % 2 == 0) {
                w.put(blk + "hc_attn_down.weight", rand(lo, hcD));
                w.put(blk + "hc_attn_inject.weight", rand(hc, hcD));
            } else {
                w.put(blk + "hc_attn_down_inject.weight", rand(lo + hc, hcD));
            }
            w.put(blk + "hc_attn_up.weight", rand(hcD, lo));

            w.put(blk + "hc_ffn_norm.weight", Nd4j.ones(DataType.FLOAT, hcD));
            w.put(blk + "hc_ffn_down.weight", rand(lo, hcD));
            w.put(blk + "hc_ffn_inject.weight", rand(hc, hcD));
            w.put(blk + "hc_ffn_up.weight", rand(hcD, lo));

            if (cfg.getPleLayerIds() != null && cfg.getPleLayerIds().contains(i)) {
                w.put(blk + "ple_key.weight", rand(hcD, cfg.getPleEmbedDim()));
                w.put(blk + "ple_value.weight", rand(D, cfg.getPleEmbedDim()));
                w.put(blk + "ple_norm_key.weight", Nd4j.ones(DataType.FLOAT, hcD));
                w.put(blk + "ple_norm_query.weight", Nd4j.ones(DataType.FLOAT, hcD));
                w.put(blk + "ple_norm_conv.weight", Nd4j.ones(DataType.FLOAT, hcD));
                w.put(blk + "ple_conv1d.weight", rand(hcD, cfg.getPleConvKernelSize()));
            }

            if (isLinear) {
                int qkDim = gdnKeyHeads * gdnHeadDim;
                int vDim = gdnValHeads * gdnHeadDim;
                int qkvDim = 2 * qkDim + vDim;
                w.put(blk + "attn_qkv.weight", rand(qkvDim, D));
                w.put(blk + "attn_gate.weight", rand(vDim, D));
                w.put(blk + "ssm_conv1d.weight", rand(qkvDim, gdnConvK));
                w.put(blk + "ssm_a", Nd4j.valueArrayOf(new long[]{gdnValHeads}, -0.5f, DataType.FLOAT));
                w.put(blk + "ssm_beta.weight", rand(gdnValHeads, D));
                w.put(blk + "ssm_alpha.weight", rand(gdnValHeads, D));
                w.put(blk + "ssm_dt.bias", Nd4j.zeros(DataType.FLOAT, gdnValHeads));
                w.put(blk + "ssm_norm.weight", Nd4j.ones(DataType.FLOAT, gdnHeadDim));
                w.put(blk + "ssm_out.weight", rand(D, vDim));
            } else {
                w.put(blk + "attn_q.weight", rand(2 * H * headDim, D));
                w.put(blk + "attn_k.weight", rand(Hkv * headDim, D));
                w.put(blk + "attn_v.weight", rand(Hkv * headDim, D));
                w.put(blk + "attn_output.weight", rand(D, H * headDim));
                w.put(blk + "attn_q_norm.weight", Nd4j.ones(DataType.FLOAT, headDim));
                w.put(blk + "attn_k_norm.weight", Nd4j.ones(DataType.FLOAT, headDim));
                if (idxH > 0) {
                    w.put(blk + "indexer.q_proj.weight", rand(idxH * idxD, D));
                    w.put(blk + "indexer.k_proj.weight", rand(idxD, D));
                    w.put(blk + "indexer.q_norm.weight", Nd4j.ones(DataType.FLOAT, idxD));
                    w.put(blk + "indexer.k_norm.weight", Nd4j.ones(DataType.FLOAT, idxD));
                }
            }

            if (cfg.getNumExperts() > 0) {
                int E = cfg.getNumExperts();
                int expInter = cfg.getExpertFeedForwardLength();
                int shInter = cfg.getSharedIntermediateSize();
                w.put(blk + "ffn_gate_inp.weight", rand(E, D));
                w.put(blk + "ffn_gate_exps.weight", rand(E, expInter, D));
                w.put(blk + "ffn_up_exps.weight", rand(E, expInter, D));
                w.put(blk + "ffn_down_exps.weight", rand(E, D, expInter));
                w.put(blk + "ffn_gate_shexp.weight", rand(shInter, D));
                w.put(blk + "ffn_up_shexp.weight", rand(shInter, D));
                w.put(blk + "ffn_down_shexp.weight", rand(D, shInter));
                w.put(blk + "ffn_gate_inp_shexp.weight", rand(1, D));
            } else {
                int inter = cfg.getIntermediateSize();
                w.put(blk + "ffn_gate.weight", rand(inter, D));
                w.put(blk + "ffn_up.weight", rand(inter, D));
                w.put(blk + "ffn_down.weight", rand(D, inter));
            }

            if (isMtp) {
                String np = blk + "nextn.";
                w.put(np + "enorm.weight", Nd4j.ones(DataType.FLOAT, D));
                w.put(np + "hnorm.weight", Nd4j.ones(DataType.FLOAT, hcD));
                w.put(np + "eh_proj.weight", rand(D, 2 * D));
                w.put(np + "hc_head_norm.weight", Nd4j.ones(DataType.FLOAT, hcD));
                w.put(np + "hc_head_down.weight", rand(lo, hcD));
                w.put(np + "hc_head_up.weight", rand(hcD, lo));
            }
        }
        return w;
    }

    @Test
    @DisplayName("SafeTensorsPipelineLoader loads sharded Qwen4Exp (unsloth/Qwen3.8-Flash-Next layout) from any shard and stages to SDZ")
    public void testQwen4ShardedSafeTensorsPipelineLoaderAndSdzStaging(@TempDir Path tempDir) throws IOException {
        int hc = 2;
        int D = 32;
        int hcD = hc * D;
        int lo = 16;
        int H = 2;
        int Hkv = 1;
        int headDim = 16;
        int vocab = 48;
        int idxH = 2;
        int idxD = 8;
        int pleHeads = 4;
        int pleHeadDim = 8;
        int pleEmbedDim = pleHeads * pleHeadDim;
        int numExperts = 4;
        int moeInter = 16;
        int sharedInter = 16;
        int gdnKeyHeads = 2;
        int gdnValHeads = 4;
        int gdnHeadDim = 8;
        int gdnQkDim = gdnKeyHeads * gdnHeadDim;
        int gdnVDim = gdnValHeads * gdnHeadDim;
        int gdnQkvDim = 2 * gdnQkDim + gdnVDim;

        // Exact unsloth/Qwen3.8-Flash-Next config.json structure (shrunk dimensions)
        Map<String, Object> ropeParams = new LinkedHashMap<>();
        ropeParams.put("mrope_interleaved", true);
        ropeParams.put("mrope_section", Arrays.asList(1, 1, 1));
        ropeParams.put("partial_rotary_factor", 0.375);
        ropeParams.put("rope_theta", 10_000_000.0);

        Map<String, Object> textCfg = new LinkedHashMap<>();
        textCfg.put("model_type", "qwen4_exp_text");
        textCfg.put("dtype", "bfloat16");
        textCfg.put("num_hidden_layers", 2);
        textCfg.put("hidden_size", D);
        textCfg.put("num_attention_heads", H);
        textCfg.put("num_key_value_heads", Hkv);
        textCfg.put("head_dim", headDim);
        textCfg.put("vocab_size", vocab);
        textCfg.put("max_position_embeddings", 256);
        textCfg.put("rms_norm_eps", 1e-6);
        textCfg.put("layer_types", Arrays.asList("linear_attention", "full_attention"));
        textCfg.put("full_attention_interval", 2);
        textCfg.put("hc_count", hc);
        textCfg.put("hc_lowrank", lo);
        textCfg.put("linear_num_key_heads", gdnKeyHeads);
        textCfg.put("linear_num_value_heads", gdnValHeads);
        textCfg.put("linear_key_head_dim", gdnHeadDim);
        textCfg.put("linear_value_head_dim", gdnHeadDim);
        textCfg.put("linear_conv_kernel_dim", 4);
        textCfg.put("output_gate_type", "sigmoid");
        textCfg.put("indexer_n_heads", idxH);
        textCfg.put("indexer_kv_heads", 1);
        textCfg.put("indexer_head_dim", idxD);
        textCfg.put("indexer_budget", 8);
        textCfg.put("indexer_compress_ratio", 2);
        textCfg.put("ple_layer_ids", List.of(2)); // 1-indexed -> layer 1
        textCfg.put("ple_embed_dim", pleEmbedDim);
        textCfg.put("ple_conv_kernel_size", 4);
        textCfg.put("ngram_size", 3);
        textCfg.put("heads_per_ngram", 2);
        textCfg.put("eos_token_id", 248044);
        textCfg.put("num_experts", numExperts);
        textCfg.put("num_experts_per_tok", 2);
        textCfg.put("moe_intermediate_size", moeInter);
        textCfg.put("shared_expert_intermediate_size", sharedInter);
        textCfg.put("mtp_num_hidden_layers", 1);
        textCfg.put("rope_parameters", ropeParams);

        Map<String, Object> rootCfg = new LinkedHashMap<>();
        rootCfg.put("architectures", List.of("Qwen4ExpForConditionalGeneration"));
        rootCfg.put("model_type", "qwen4_exp");
        rootCfg.put("image_token_id", 248056);
        rootCfg.put("text_config", textCfg);

        Gson gson = new Gson();
        Files.writeString(tempDir.resolve("config.json"), gson.toJson(rootCfg), StandardCharsets.UTF_8);

        // Split weights across 3 shards just like unsloth/Qwen3.8-Flash-Next (lm_head alone in last shard)
        Map<String, INDArray> shard1 = new LinkedHashMap<>();
        Map<String, INDArray> shard2 = new LinkedHashMap<>();
        Map<String, INDArray> shard3 = new LinkedHashMap<>();

        String lm = "model.language_model.";
        // Unused vision tensor in shard 1 (must be skipped by shouldLoadTensor)
        shard1.put("model.visual.patch_embed.proj.weight", randBf16(16, 3, 2, 4, 4));
        shard1.put(lm + "embed_tokens.weight", randBf16(vocab, D));
        shard1.put(lm + "hyper_connection_mixer.hc_norm.weight", Nd4j.zeros(DataType.BFLOAT16, hcD));
        shard1.put(lm + "hyper_connection_mixer.input_mix_weight_down.weight", randBf16(lo, hcD));
        shard1.put(lm + "hyper_connection_mixer.input_mix_weight_up.weight", randBf16(hcD, lo));

        // Layer 0 (linear_attention + MoE + HC) in shard 1
        String l0 = lm + "layers.0.";
        putHfHc(shard1, l0, hc, hcD, lo);
        shard1.put(l0 + "linear_attn.in_proj_qkv.weight", randBf16(gdnQkvDim, D));
        shard1.put(l0 + "linear_attn.in_proj_z.weight", randBf16(gdnVDim, D));
        shard1.put(l0 + "linear_attn.in_proj_b.weight", randBf16(gdnValHeads, D));
        shard1.put(l0 + "linear_attn.in_proj_a.weight", randBf16(gdnValHeads, D));
        shard1.put(l0 + "linear_attn.out_proj.weight", randBf16(D, gdnVDim));
        shard1.put(l0 + "linear_attn.conv1d.weight", randBf16(gdnQkvDim, 1, 4));
        shard1.put(l0 + "linear_attn.A_log", Nd4j.zeros(DataType.BFLOAT16, gdnValHeads));
        shard1.put(l0 + "linear_attn.dt_bias", Nd4j.zeros(DataType.BFLOAT16, gdnValHeads));
        shard1.put(l0 + "linear_attn.norm.weight", Nd4j.ones(DataType.BFLOAT16, gdnHeadDim));
        putHfMoe(shard1, l0, D, numExperts, moeInter, sharedInter);

        // Layer 1 (PLE + full_attention + QSA indexer + MoE + HC) + MTP in shard 2
        String l1 = lm + "layers.1.";
        putHfHc(shard2, l1, hc, hcD, lo);
        shard2.put(l1 + "ple.key_proj.weight", randBf16(hcD, pleEmbedDim));
        shard2.put(l1 + "ple.value_proj.weight", randBf16(D, pleEmbedDim));
        shard2.put(l1 + "ple.norm_key.weight", Nd4j.zeros(DataType.BFLOAT16, hcD));
        shard2.put(l1 + "ple.norm_query.weight", Nd4j.zeros(DataType.BFLOAT16, hcD));
        shard2.put(l1 + "ple.norm_conv.weight", Nd4j.zeros(DataType.BFLOAT16, hcD));
        shard2.put(l1 + "ple.conv1d.weight", randBf16(hcD, 1, 4));
        shard2.put(l1 + "ple.ple_embedding.ngram_embedding.shard_0.weight", randBf16(16, pleHeadDim));
        shard2.put(l1 + "ple.ple_embedding.ngram_embedding.shard_1.weight", randBf16(16, pleHeadDim));
        shard2.put(l1 + "ple.ple_embedding.layer_multipliers", Nd4j.createFromArray(new long[]{3L, 5L, 7L}));
        shard2.put(l1 + "ple.ple_embedding.ngram_heads_offsets", Nd4j.createFromArray(new long[]{0L, 8L, 16L, 24L}));
        shard2.put(l1 + "ple.ple_embedding.ngram_heads_vocab_sizes", Nd4j.createFromArray(new long[]{8L, 8L, 8L, 8L}));
        putHfFullQsaAttn(shard2, l1, D, H, Hkv, headDim, idxH, idxD);
        putHfMoe(shard2, l1, D, numExperts, moeInter, sharedInter);

        // Official HF mtp.* layout in shard 2
        shard2.put("mtp.pre_fc_norm_embedding.weight", Nd4j.zeros(DataType.BFLOAT16, D));
        shard2.put("mtp.pre_fc_norm_hidden.weight", Nd4j.zeros(DataType.BFLOAT16, hcD));
        shard2.put("mtp.fc_embedding.weight", randBf16(D, D));
        shard2.put("mtp.fc_hidden.weight", randBf16(D, D));
        shard2.put("mtp.hyper_connection_mixer.hc_norm.weight", Nd4j.zeros(DataType.BFLOAT16, hcD));
        shard2.put("mtp.hyper_connection_mixer.input_mix_weight_down.weight", randBf16(lo, hcD));
        shard2.put("mtp.hyper_connection_mixer.input_mix_weight_up.weight", randBf16(hcD, lo));
        String mtp0 = "mtp.layers.0.";
        putHfHc(shard2, mtp0, hc, hcD, lo);
        putHfFullQsaAttn(shard2, mtp0, D, H, Hkv, headDim, idxH, idxD);
        putHfMoe(shard2, mtp0, D, numExperts, moeInter, sharedInter);

        // Last shard holds only lm_head.weight (matching model-00131-of-00131.safetensors!)
        shard3.put("lm_head.weight", randBf16(vocab, D));

        File f1 = tempDir.resolve("model-00001-of-00003.safetensors").toFile();
        File f2 = tempDir.resolve("model-00002-of-00003.safetensors").toFile();
        File f3 = tempDir.resolve("model-00003-of-00003.safetensors").toFile();
        writeSafeTensorsFile(f1, shard1);
        writeSafeTensorsFile(f2, shard2);
        writeSafeTensorsFile(f3, shard3);

        Map<String, String> weightMap = new LinkedHashMap<>();
        for (String k : shard1.keySet()) weightMap.put(k, f1.getName());
        for (String k : shard2.keySet()) weightMap.put(k, f2.getName());
        for (String k : shard3.keySet()) weightMap.put(k, f3.getName());
        Map<String, Object> indexJson = new LinkedHashMap<>();
        indexJson.put("weight_map", weightMap);
        Files.writeString(tempDir.resolve("model.safetensors.index.json"), gson.toJson(indexJson), StandardCharsets.UTF_8);

        // Replicate exact StagedConvertMain call passing ONLY the last shard file
        SafeTensorsPipelineLoader loader = new SafeTensorsPipelineLoader();
        PipelineLoader.LoadConfig loadConfig = PipelineLoader.LoadConfig.builder()
                .dataType("bf16")
                .build();
        SameDiff graph = loader.loadModel(f3, loadConfig);
        assertNotNull(graph);
        assertTrue(graph.ops() != null && graph.ops().length > 0,
                "SafeTensorsPipelineLoader must build executable Qwen4 graph, got 0 ops");
        assertTrue(graph.outputs().contains("lm_logits_last"), "Missing lm_logits_last output");
        assertTrue(graph.outputs().contains("mtp_logits"), "Missing mtp_logits output");

        // Replicate exact StagedConvertMain optimize -> SDZ save -> reload validation
        SameDiff optimized = GraphOptimizer.optimize(graph, graph.outputs());
        int optimizedOps = optimized.ops() == null ? 0 : optimized.ops().length;
        assertTrue(optimizedOps > 0, "Optimized graph must have ops");

        File sdzFile = tempDir.resolve("qwen4-staged.sdz").toFile();
        SDZSerializer.save(optimized, sdzFile, false, Map.of("source_format", "safetensors"));
        SameDiff reloaded = SDZSerializer.load(sdzFile, false);
        int reloadedOps = reloaded == null || reloaded.ops() == null ? 0 : reloaded.ops().length;
        assertEquals(optimizedOps, reloadedOps, "Reloaded SDZ op count must match optimized graph");

        // Execute reloaded SDZ forward pass (trunk + PLE + QSA + GDN + MoE)
        int B = 1, S = 4, kvLen = 8;
        Map<String, INDArray> ph = new HashMap<>();
        ph.put("input_ids", Nd4j.createFromArray(new long[][]{{1, 5, 9, 12}}));
        ph.put("position_offset", Nd4j.scalar(DataType.INT64, 0L));
        ph.put("cache_position", Nd4j.scalar(DataType.INT64, 0L));
        ph.put("actual_sequence_length", Nd4j.scalar(DataType.INT64, (long) S));
        ph.put("_causal_mask", Nd4j.zeros(DataType.FLOAT, B, 1, S, kvLen));
        ph.put("past_gdn_state.0", Nd4j.zeros(DataType.FLOAT, B, gdnValHeads, gdnHeadDim, gdnHeadDim));
        ph.put("past_conv_state.0", Nd4j.zeros(DataType.BFLOAT16, B, gdnQkvDim, 3));
        ph.put("past_key_values.1.key", Nd4j.zeros(DataType.BFLOAT16, B, kvLen, Hkv, headDim));
        ph.put("past_key_values.1.value", Nd4j.zeros(DataType.BFLOAT16, B, kvLen, Hkv, headDim));
        ph.put("past_qsa_k_cache.1", Nd4j.zeros(DataType.BFLOAT16, B, kvLen, idxD));
        ph.put("past_ple_conv_state.1", Nd4j.zeros(DataType.BFLOAT16, B, hcD, 9));
        ph.put("ple_ngram_ids", Nd4j.createFromArray(new long[][][]{{{0, 8, 16, 24}, {1, 9, 17, 25}, {2, 10, 18, 26}, {3, 11, 19, 27}}}));
        if (reloaded.hasVariable(org.nd4j.ggml.architecture.ModelArchitecture.RECURRENT_STATE_COMMIT_NAME)) {
            ph.put(org.nd4j.ggml.architecture.ModelArchitecture.RECURRENT_STATE_COMMIT_NAME, Nd4j.scalar(DataType.INT32, 0));
        }

        Map<String, INDArray> out = reloaded.output(ph, "lm_logits_last", "target_hidden_states");
        assertAllFinite(out.get("lm_logits_last"), "reloaded sharded Qwen4Exp lm_logits_last");
        assertAllFinite(out.get("target_hidden_states"), "reloaded sharded Qwen4Exp target_hidden_states");
    }

    @Test
    @DisplayName("Round 160: BF16 packed-u32 dsp_s0_qsa_k_update_pool_rms_norm (D=64, C=4, kvLen=16) DSP REPLAYING parity")
    void testRound160Bf16QsaPackedPoolRmsNormParity() {
        final int B = 1, kvLen = 16, sq = 4, C = 4, D = 64, nBlocks = kvLen / C;
        final float eps = 1e-6f;
        SameDiff sd = SameDiff.create();
        SDVariable kRaw = sd.placeHolder("k_raw", DataType.BFLOAT16, B, sq, D);
        SDVariable qsaCache = sd.placeHolder("past_qsa_k_cache", DataType.BFLOAT16, B, kvLen, D);
        SDVariable cachePos = sd.placeHolder("cache_position", DataType.INT64);
        SDVariable gamma = sd.var("k_norm_w", Nd4j.randn(DataType.FLOAT, D).muli(0.25f).addi(1.0f));

        SDVariable zero64 = sd.constant(Nd4j.scalar(DataType.INT64, 0L));
        SDVariable one64 = sd.constant(Nd4j.scalar(DataType.INT64, 1L));
        SDVariable cConst = sd.constant(Nd4j.scalar(DataType.INT64, (long) C));
        SDVariable dConst = sd.constant(Nd4j.scalar(DataType.INT64, (long) D));
        SDVariable batchSize = sd.sizeAt(kRaw, 0);
        SDVariable seqLen = sd.sizeAt(kRaw, 1);
        SDVariable kvLenV = sd.sizeAt(qsaCache, 1);

        SDVariable kvRange = sd.range(zero64, kvLenV, one64, DataType.INT64);
        SDVariable relPos = kvRange.sub(cachePos);
        SDVariable isNew = sd.math.and(kvRange.gte(cachePos), kvRange.lt(cachePos.add(seqLen)));
        SDVariable maxRel = sd.math.max(seqLen.sub(one64), zero64);
        SDVariable clampedRel = sd.math.min(sd.math.max(relPos, zero64), maxRel);
        SDVariable gathered = sd.gather("qsa_k_gathered_0", kRaw, clampedRel, 1);
        SDVariable isNew3d = sd.reshape("qsa_k_isnew_0", isNew, sd.stack(0, one64, kvLenV, one64));
        SDVariable fullKRaw = sd.where("qsa_k_cache_out_0", gathered, qsaCache, isNew3d);

        SDVariable nBlocksV = sd.math.floorDiv(kvLenV.add(cConst.sub(one64)), cConst);
        SDVariable paddedLen = nBlocksV.mul(cConst);
        SDVariable zerosTail = sd.fill(sd.stack(0, batchSize, cConst, dConst), DataType.BFLOAT16, 0.0);
        SDVariable kPaddedFull = sd.concat("qsa_k_pad_cat_0", 1, fullKRaw, zerosTail);
        SDVariable kPadded = sd.slice("qsa_k_pad_slice_0", kPaddedFull,
                sd.stack(0, zero64, zero64, zero64),
                sd.stack(0, batchSize, paddedLen, dConst));
        SDVariable kBlocks = sd.reshape("qsa_k_blocks_0", kPadded, sd.stack(0, batchSize, nBlocksV, cConst, dConst));
        SDVariable kBlocksF = kBlocks.castTo("qsa_k_blocks_f_0", DataType.FLOAT);
        SDVariable kMean = kBlocksF.mean("qsa_k_mean_0", false, 2);
        SDVariable kPool4d = sd.reshape("qsa_k_pool_4d_0", kMean, sd.stack(0, batchSize, nBlocksV, one64, dConst));
        sd.nn().rmsNorm("qsa_k_norm_0", kPool4d, gamma, eps);

        INDArray cacheIn = Nd4j.randn(DataType.FLOAT, B, kvLen, D).muli(0.5f).castTo(DataType.BFLOAT16);
        INDArray kRawIn = Nd4j.randn(DataType.FLOAT, B, sq, D).muli(0.5f).castTo(DataType.BFLOAT16);
        long posVal = 5L; // crosses block boundary [4..7] and [8..11]!
        Map<String, INDArray> ph = new HashMap<>();
        ph.put("k_raw", kRawIn);
        ph.put("past_qsa_k_cache", cacheIn);
        ph.put("cache_position", Nd4j.scalar(DataType.INT64, posVal));

        // Run 6 iterations so DSP transitions through SHAPES_FROZEN -> REPLAYING (CUDA graph capture + replay)
        Map<String, INDArray> lastOut = null;
        for (int iter = 0; iter < 6; iter++) {
            lastOut = sd.output(ph, "qsa_k_cache_out_0", "qsa_k_norm_0");
        }
        float[] gotCache = lastOut.get("qsa_k_cache_out_0").castTo(DataType.FLOAT).data().asFloat();
        float[] gotNorm = lastOut.get("qsa_k_norm_0").castTo(DataType.FLOAT).data().asFloat();
        float[] refCacheIn = cacheIn.castTo(DataType.FLOAT).data().asFloat();
        float[] refKRaw = kRawIn.castTo(DataType.FLOAT).data().asFloat();
        float[] refGamma = gamma.getArr().data().asFloat();

        float[] expCache = new float[kvLen * D];
        for (int p = 0; p < kvLen; p++) {
            boolean upd = (p >= posVal && p < posVal + sq);
            for (int d = 0; d < D; d++) {
                expCache[p * D + d] = upd ? refKRaw[(int) (p - posVal) * D + d] : refCacheIn[p * D + d];
                assertEquals(expCache[p * D + d], gotCache[p * D + d], 0.0f,
                        "BF16 qsa_k_cache_out bit-exact mismatch at pos=" + p + " d=" + d);
            }
        }
        double maxNormErr = 0.0;
        for (int blk = 0; blk < nBlocks; blk++) {
            float[] m = new float[D];
            float sqSum = 0.0f;
            for (int d = 0; d < D; d++) {
                float s = 0.0f;
                for (int r = 0; r < C; r++) s += expCache[(blk * C + r) * D + d];
                m[d] = s / (float) C;
                sqSum += m[d] * m[d];
            }
            float inv = 1.0f / (float) Math.sqrt(sqSum / (float) D + eps);
            for (int d = 0; d < D; d++) {
                float exp = m[d] * inv * refGamma[d];
                maxNormErr = Math.max(maxNormErr, Math.abs(gotNorm[blk * D + d] - exp));
            }
        }
        assertTrue(maxNormErr < 1e-5, "BF16 packed-u32 qsa_k_norm maxErr=" + maxNormErr);
    }

    @Test
    @DisplayName("Round 174: Fused qsa_block_indexer matches unfused reference (Qwen4 H=4/D=128/C=4, short-circuit, RoPE NEOX/NORM, fallback, in-place)")
    public void testRound174QsaBlockIndexerParityAndInPlaceCache() {
        Nd4j.getRandom().setSeed(174174L);
        final float negLarge = -1e9f;
        final float ropeFreqBase = 10000000.0f;
        final float normEps = 1e-6f;

        // Case 1: Qwen4 exact geometry (H=4, D=128, C=4, rotaryDim=64, ropeType=0 NEOX, hasKNorm=1)
        // active scoring (posOff=40, Tq=14 -> nVis=10..13 > topKBlocks=6) AND unfinished tail!
        verifyQsaBlockIndexerCase(1, 14, 4, 128, 80, 40, 40, 6, 4, 0, 64, 1, negLarge, ropeFreqBase, normEps, false);
        // Case 2: Same Qwen4 geometry with inPlaceCache=1 (bounded write [0 .. cachePos + Tq))
        verifyQsaBlockIndexerCase(1, 14, 4, 128, 80, 40, 40, 6, 4, 0, 64, 1, negLarge, ropeFreqBase, normEps, true);
        // Case 3: Exact short-circuit (nVis <= topKBlocks: posOff=0, Tq=12, topKBlocks=8 -> nVis=0..3 <= 8)
        verifyQsaBlockIndexerCase(1, 12, 4, 128, 64, 0, 0, 8, 4, 0, 64, 1, negLarge, ropeFreqBase, normEps, false);
        // Case 4: General fallback geometry (H=2, D=32, C=3, ropeType=1 NORM, hasKNorm=0, non-multiple Tk=50)
        verifyQsaBlockIndexerCase(1, 9, 2, 32, 50, 27, 27, 4, 3, 1, 16, 0, negLarge, 10000.0f, normEps, false);
        // Case 5 (Round 175 Split-KV QSA): Qwen4 MTP verify (Tq=4, Tk=600 -> nBlocks=150 >= 64, active scoring + tail, inPlace=true)
        verifyQsaBlockIndexerCase(1, 4, 4, 128, 600, 514, 514, 64, 4, 0, 64, 1, negLarge, ropeFreqBase, normEps, true);
        // Case 6 (Round 175 Split-KV QSA): Qwen4 single-token decode (Tq=1, Tk=600 -> nBlocks=150 >= 64, inPlace=false)
        verifyQsaBlockIndexerCase(1, 1, 4, 128, 600, 517, 517, 64, 4, 0, 64, 1, negLarge, ropeFreqBase, normEps, false);
        // Case 7 (Round 175 Split-KV QSA): Exact short-circuit under Split-KV path (nBlocks=150 >= 64, nVis=5..6 <= 64)
        verifyQsaBlockIndexerCase(1, 4, 4, 128, 600, 20, 20, 64, 4, 0, 64, 1, negLarge, ropeFreqBase, normEps, true);
        // Case 8 (Round 175 Split-KV QSA): Generic fallback geometry under Split-KV path (H=2, D=32, C=3, nBlocks=80 >= 64)
        verifyQsaBlockIndexerCase(1, 4, 2, 32, 240, 210, 210, 32, 3, 1, 16, 0, negLarge, 10000.0f, normEps, false);
    }

    private static void verifyQsaBlockIndexerCase(
            int B, int Tq, int Hidx, int Didx, int Tk, long cachePosVal, long posOffVal,
            int topKBlocks, int C, int ropeType, int rotaryDim, int hasKNorm,
            float negLarge, float ropeFreqBase, float normEps, boolean inPlace) {
        final float scale = (float) (1.0 / Math.sqrt((double) Didx));
        INDArray qIdx = Nd4j.randn(DataType.FLOAT, B, Tq, Hidx, Didx).muli(0.4f).castTo(DataType.BFLOAT16);
        INDArray kRaw = Nd4j.randn(DataType.FLOAT, B, Tq, Didx).muli(0.4f).castTo(DataType.BFLOAT16);
        INDArray kNormW = hasKNorm != 0
                ? Nd4j.randn(DataType.FLOAT, Didx).muli(0.2f).addi(1.0f)
                : Nd4j.ones(DataType.FLOAT, 1);
        INDArray pastK = Nd4j.randn(DataType.FLOAT, B, Tk, Didx).muli(0.4f).castTo(DataType.BFLOAT16);
        INDArray causalMask = Nd4j.zeros(DataType.FLOAT, B, 1, Tq, Tk);
        for (int b = 0; b < B; b++) {
            for (int q = 0; q < Tq; q++) {
                long qPos = posOffVal + q;
                for (int kv = 0; kv < Tk; kv++) {
                    if (kv > qPos) {
                        causalMask.putScalar(new long[]{b, 0, q, kv}, negLarge);
                    }
                }
            }
        }
        INDArray cachePos = Nd4j.scalar(DataType.INT64, cachePosVal);
        INDArray posOff = Nd4j.scalar(DataType.INT64, posOffVal);

        // Reference computation in FP32 matching unfused Qwen4Architecture.buildQsaSparseMask
        float[] refPast = pastK.castTo(DataType.FLOAT).data().asFloat();
        float[] refKRaw = kRaw.castTo(DataType.FLOAT).data().asFloat();
        float[] refQ = qIdx.castTo(DataType.FLOAT).data().asFloat();
        float[] refKNorm = kNormW.data().asFloat();
        float[] refMask = causalMask.data().asFloat();

        float[] fullK = new float[B * Tk * Didx];
        for (int b = 0; b < B; b++) {
            for (int k = 0; k < Tk; k++) {
                boolean isNew = (k >= cachePosVal && k < cachePosVal + Tq);
                for (int d = 0; d < Didx; d++) {
                    fullK[(b * Tk + k) * Didx + d] = isNew
                            ? refKRaw[(int) ((b * Tq + (k - cachePosVal)) * Didx + d)]
                            : refPast[(b * Tk + k) * Didx + d];
                }
            }
        }
        int nBlocks = (Tk + C - 1) / C;
        int kEff = Math.min(nBlocks, topKBlocks);
        float[] kPooled = new float[B * nBlocks * Didx];
        int halfRot = (ropeType >= 0 && rotaryDim > 0) ? Math.min(rotaryDim, Didx) / 2 : 0;
        for (int b = 0; b < B; b++) {
            for (int blk = 0; blk < nBlocks; blk++) {
                float[] m = new float[Didx];
                float sq = 0.0f;
                for (int d = 0; d < Didx; d++) {
                    float acc = 0.0f;
                    for (int c = 0; c < C; c++) {
                        int kIdx = blk * C + c;
                        if (kIdx < Tk) acc += fullK[(b * Tk + kIdx) * Didx + d];
                    }
                    m[d] = acc / (float) C;
                    sq += m[d] * m[d];
                }
                if (hasKNorm != 0) {
                    float inv = 1.0f / (float) Math.sqrt(sq / (float) Didx + normEps);
                    for (int d = 0; d < Didx; d++) m[d] = m[d] * inv * refKNorm[d];
                }
                float[] rot = m.clone();
                for (int p = 0; p < halfRot; p++) {
                    int first = (ropeType == 1) ? (2 * p) : p;
                    int second = (ropeType == 1) ? (2 * p + 1) : (p + halfRot);
                    double invFreq = (double) C / Math.pow((double) ropeFreqBase, (2.0 * p) / (double) rotaryDim);
                    float theta = (float) ((double) blk * invFreq);
                    float cs = (float) Math.cos(theta), sn = (float) Math.sin(theta);
                    rot[first] = m[first] * cs - m[second] * sn;
                    rot[second] = m[first] * sn + m[second] * cs;
                }
                System.arraycopy(rot, 0, kPooled, (b * nBlocks + blk) * Didx, Didx);
            }
        }
        float[] expMask = new float[B * Tq * Tk];
        for (int b = 0; b < B; b++) {
            for (int q = 0; q < Tq; q++) {
                long qPos = posOffVal + q;
                int nVis = qPos >= 0 ? (int) Math.min(nBlocks, (qPos + 1) / C) : 0;
                float[] scores = new float[nBlocks];
                for (int blk = 0; blk < nBlocks; blk++) {
                    if (blk >= nVis) {
                        scores[blk] = negLarge;
                    } else {
                        float s = 0.0f;
                        for (int h = 0; h < Hidx; h++) {
                            float dot = 0.0f;
                            int qOff = ((b * Tq + q) * Hidx + h) * Didx;
                            int kOff = (b * nBlocks + blk) * Didx;
                            for (int d = 0; d < Didx; d++) dot += refQ[qOff + d] * kPooled[kOff + d];
                            if (dot > 0.0f) s += dot;
                        }
                        scores[blk] = s * scale;
                    }
                }
                float[] sorted = scores.clone();
                java.util.Arrays.sort(sorted);
                float thresh = sorted[nBlocks - kEff];
                for (int kv = 0; kv < Tk; kv++) {
                    int blk = kv / C;
                    boolean sel = blk < nVis && scores[blk] >= thresh;
                    long tailStart = ((qPos + 1) / C) * C;
                    boolean tail = kv >= tailStart && kv <= qPos;
                    boolean keep = sel || tail;
                    expMask[(b * Tq + q) * Tk + kv] = keep ? refMask[(b * Tq + q) * Tk + kv] : negLarge;
                }
            }
        }

        INDArray pastInput = pastK.dup();
        INDArray[] outs = Nd4j.exec(new org.nd4j.linalg.api.ops.impl.transforms.custom.QsaBlockIndexer(
                qIdx, kRaw, kNormW, pastInput, causalMask, cachePos, posOff,
                topKBlocks, inPlace ? 1 : 0, C, ropeType, rotaryDim, hasKNorm,
                scale, negLarge, ropeFreqBase, normEps));

        // 1. Verify K-cache update (bit-exact)
        float[] gotK = (inPlace ? pastInput : outs[0]).castTo(DataType.FLOAT).data().asFloat();
        for (int i = 0; i < fullK.length; i++) {
            assertEquals(fullK[i], gotK[i], 0.0f,
                    "qsa_block_indexer cache mismatch (inPlace=" + inPlace + ") at idx=" + i);
        }
        // 2. Verify effective mask (exact within [0 .. checkEnd))
        float[] gotMask = outs[1].data().asFloat();
        int checkEnd = inPlace ? (int) Math.min(Tk, cachePosVal + Tq) : Tk;
        int mismatches = 0;
        for (int b = 0; b < B; b++) {
            for (int q = 0; q < Tq; q++) {
                for (int kv = 0; kv < checkEnd; kv++) {
                    int idx = (b * Tq + q) * Tk + kv;
                    if (Math.abs(gotMask[idx] - expMask[idx]) > 1e-3f) {
                        mismatches++;
                    }
                }
            }
        }
        assertEquals(0, mismatches,
                "qsa_block_indexer mask mismatches (H=" + Hidx + ",D=" + Didx + ",C=" + C + ",inPlace=" + inPlace + ")");
    }

    private static INDArray randBf16(long... shape) {
        return Nd4j.randn(DataType.FLOAT, shape).muli(0.05f).castTo(DataType.BFLOAT16);
    }

    private static void putHfHc(Map<String, INDArray> m, String prefix, int hc, int hcD, int lo) {
        m.put(prefix + "attn_hyper_connection.hc_norm.weight", Nd4j.zeros(DataType.BFLOAT16, hcD));
        m.put(prefix + "attn_hyper_connection.input_mix_weight_down.weight", randBf16(lo, hcD));
        m.put(prefix + "attn_hyper_connection.input_mix_weight_up.weight", randBf16(hcD, lo));
        m.put(prefix + "attn_hyper_connection.block_inject_weight.weight", randBf16(hc, hcD));
        m.put(prefix + "mlp_hyper_connection.hc_norm.weight", Nd4j.zeros(DataType.BFLOAT16, hcD));
        m.put(prefix + "mlp_hyper_connection.input_mix_weight_down.weight", randBf16(lo, hcD));
        m.put(prefix + "mlp_hyper_connection.input_mix_weight_up.weight", randBf16(hcD, lo));
        m.put(prefix + "mlp_hyper_connection.block_inject_weight.weight", randBf16(hc, hcD));
    }

    private static void putHfFullQsaAttn(Map<String, INDArray> m, String prefix,
                                         int D, int H, int Hkv, int headDim, int idxH, int idxD) {
        m.put(prefix + "self_attn.q_proj.weight", randBf16(2 * H * headDim, D));
        m.put(prefix + "self_attn.k_proj.weight", randBf16(Hkv * headDim, D));
        m.put(prefix + "self_attn.v_proj.weight", randBf16(Hkv * headDim, D));
        m.put(prefix + "self_attn.o_proj.weight", randBf16(D, H * headDim));
        m.put(prefix + "self_attn.q_norm.weight", Nd4j.zeros(DataType.BFLOAT16, headDim));
        m.put(prefix + "self_attn.k_norm.weight", Nd4j.zeros(DataType.BFLOAT16, headDim));
        m.put(prefix + "self_attn.indexer.index_qk_proj.weight", randBf16((idxH + 1) * idxD, D));
        m.put(prefix + "self_attn.indexer.q_layernorm.weight", Nd4j.zeros(DataType.BFLOAT16, idxD));
        m.put(prefix + "self_attn.indexer.k_layernorm.weight", Nd4j.zeros(DataType.BFLOAT16, idxD));
    }

    private static void putHfMoe(Map<String, INDArray> m, String prefix,
                                 int D, int numExperts, int moeInter, int sharedInter) {
        m.put(prefix + "mlp.gate.weight", randBf16(numExperts, D));
        m.put(prefix + "mlp.experts.gate_up_proj", randBf16(numExperts, 2 * moeInter, D));
        m.put(prefix + "mlp.experts.down_proj", randBf16(numExperts, D, moeInter));
        m.put(prefix + "mlp.shared_expert.gate_proj.weight", randBf16(sharedInter, D));
        m.put(prefix + "mlp.shared_expert.up_proj.weight", randBf16(sharedInter, D));
        m.put(prefix + "mlp.shared_expert.down_proj.weight", randBf16(D, sharedInter));
        m.put(prefix + "mlp.shared_expert_gate.weight", randBf16(1, D));
    }

    private static void writeSafeTensorsFile(File file, Map<String, INDArray> tensors) throws IOException {
        StringBuilder headerJson = new StringBuilder("{");
        long dataOffset = 0;
        List<Map.Entry<String, INDArray>> entries = new ArrayList<>(tensors.entrySet());
        for (int i = 0; i < entries.size(); i++) {
            Map.Entry<String, INDArray> entry = entries.get(i);
            INDArray arr = entry.getValue();
            long dataLength = arr.length() * arr.dataType().width();
            String dtype = SafeTensorsDtype.fromNd4jType(arr.dataType()).name();
            headerJson.append("\"").append(entry.getKey()).append("\":{")
                    .append("\"dtype\":\"").append(dtype).append("\",")
                    .append("\"shape\":[");
            long[] shape = arr.shape();
            for (int j = 0; j < shape.length; j++) {
                headerJson.append(shape[j]);
                if (j < shape.length - 1) headerJson.append(",");
            }
            headerJson.append("],\"data_offsets\":[").append(dataOffset).append(",")
                    .append(dataOffset + dataLength).append("]}");
            if (i < entries.size() - 1) headerJson.append(",");
            dataOffset += dataLength;
        }
        headerJson.append("}");
        byte[] headerBytes = headerJson.toString().getBytes(StandardCharsets.UTF_8);
        try (RandomAccessFile raf = new RandomAccessFile(file, "rw");
             FileChannel channel = raf.getChannel()) {
            ByteBuffer sizeBuf = ByteBuffer.allocate(8).order(ByteOrder.LITTLE_ENDIAN);
            sizeBuf.putLong(headerBytes.length);
            sizeBuf.flip();
            channel.write(sizeBuf);
            channel.write(ByteBuffer.wrap(headerBytes));
            for (INDArray arr : tensors.values()) {
                ByteBuffer dataBuf = arr.data().asNio();
                dataBuf.order(ByteOrder.LITTLE_ENDIAN);
                channel.write(dataBuf);
            }
        }
    }

    private static INDArray rand(long... shape) {
        return Nd4j.randn(DataType.FLOAT, shape).muli(0.05f);
    }

    private static void assertAllFinite(INDArray arr, String label) {
        INDArray f = arr.castTo(DataType.FLOAT);
        float[] data = f.data().asFloat();
        boolean anyNonZero = false;
        for (int i = 0; i < data.length; i++) {
            assertFalse(Float.isNaN(data[i]), label + " has NaN at index " + i);
            assertFalse(Float.isInfinite(data[i]), label + " has Inf at index " + i);
            if (Math.abs(data[i]) > 1e-12f) {
                anyNonZero = true;
            }
        }
        assertTrue(anyNonZero, label + " should not be all zeros");
    }

    private static void assertClose(INDArray expected, INDArray actual, float tol, String label) {
        assertArrayEquals(expected.shape(), actual.shape(), label + " shape mismatch");
        float[] e = expected.castTo(DataType.FLOAT).ravel().toFloatVector();
        float[] a = actual.castTo(DataType.FLOAT).ravel().toFloatVector();
        float maxDiff = 0f;
        int worstIdx = -1;
        for (int i = 0; i < e.length; i++) {
            float d = Math.abs(e[i] - a[i]);
            if (d > maxDiff) {
                maxDiff = d;
                worstIdx = i;
            }
        }
        assertTrue(maxDiff <= tol, label + " maxDiff=" + maxDiff + " > tol=" + tol
                + (worstIdx >= 0 ? " at idx " + worstIdx + " (expected=" + e[worstIdx] + ", actual=" + a[worstIdx] + ")" : ""));
    }

    @Test
    @DisplayName("Round 170: Fused grouped_rms_norm, hc_gated_mean, hc_combine FP32 + BF16 + fallback parity")
    void testRound170FusedHyperConnectionsParity() {
        double eps = 1e-6;
        int[][] shapes = new int[][] {
                {2, 5, 4, 2048}, // exact Qwen4-35B-A3B vec8 hot path (hc=4, D=2048)
                {1, 1, 4, 2048}, // single-token decode vec8 path
                {2, 3, 3, 19}    // non-multiple-of-8 generic fallback path
        };

        for (int[] cfg : shapes) {
            int B = cfg[0], S = cfg[1], hc = cfg[2], D = cfg[3];
            int hcD = hc * D;
            String tag = "B=" + B + ",S=" + S + ",hc=" + hc + ",D=" + D;

            INDArray xF32 = Nd4j.randn(DataType.FLOAT, B, S, hcD).muli(0.7f);
            INDArray wF32 = Nd4j.randn(DataType.FLOAT, hcD).muli(0.5f).addi(1.0f);
            INDArray gateF32 = Nd4j.randn(DataType.FLOAT, B, S, hcD).muli(1.2f);
            INDArray blkF32 = Nd4j.randn(DataType.FLOAT, B, S, D).muli(0.6f);
            INDArray injF32 = Nd4j.randn(DataType.FLOAT, B, S, hc).muli(1.1f);

            // Reference math in FP32
            float[] xArr = xF32.data().asFloat();
            float[] wArr = wF32.data().asFloat();
            float[] gArr = gateF32.data().asFloat();
            float[] blkArr = blkF32.data().asFloat();
            float[] injArr = injF32.data().asFloat();

            int tokens = B * S;
            float[] refNorm = new float[tokens * hcD];
            float[] refMean = new float[tokens * D];
            float[] refCombInj = new float[tokens * hcD];
            float[] refCombNoInj = new float[tokens * hcD];

            for (int t = 0; t < tokens; t++) {
                for (int s = 0; s < hc; s++) {
                    int base = (t * hc + s) * D;
                    double sumSq = 0.0;
                    for (int d = 0; d < D; d++) {
                        float v = xArr[base + d];
                        sumSq += (double) v * (double) v;
                    }
                    float invRms = (float) (1.0 / Math.sqrt(sumSq / D + eps));
                    for (int d = 0; d < D; d++) {
                        refNorm[base + d] = xArr[base + d] * invRms * wArr[s * D + d];
                    }
                }
                for (int d = 0; d < D; d++) {
                    float acc = 0.0f;
                    for (int s = 0; s < hc; s++) {
                        int off = (t * hc + s) * D + d;
                        float sig = (float) (1.0 / (1.0 + Math.exp(-gArr[off])));
                        acc += refNorm[off] * sig;
                    }
                    refMean[t * D + d] = acc / hc;
                }
                for (int s = 0; s < hc; s++) {
                    float wInj = (float) (2.0 / (1.0 + Math.exp(-injArr[t * hc + s])));
                    for (int d = 0; d < D; d++) {
                        int off = (t * hc + s) * D + d;
                        float bv = blkArr[t * D + d];
                        refCombInj[off] = xArr[off] + wInj * bv;
                        refCombNoInj[off] = xArr[off] + bv;
                    }
                }
            }

            INDArray expNorm = Nd4j.create(refNorm, new long[]{B, S, hcD}, DataType.FLOAT);
            INDArray expMean = Nd4j.create(refMean, new long[]{B, S, D}, DataType.FLOAT);
            INDArray expCombInj = Nd4j.create(refCombInj, new long[]{B, S, hcD}, DataType.FLOAT);
            INDArray expCombNoInj = Nd4j.create(refCombNoInj, new long[]{B, S, hcD}, DataType.FLOAT);

            // 1. FP32 exact parity
            INDArray actNormF32 = Nd4j.exec(new GroupedRmsNorm(xF32, wF32, hc, eps, DataType.FLOAT))[0];
            assertEquals(DataType.FLOAT, actNormF32.dataType());
            assertClose(expNorm, actNormF32, 1e-4f, "grouped_rms_norm F32 " + tag);

            INDArray actMeanF32 = Nd4j.exec(new HcGatedMean(actNormF32, gateF32, hc, DataType.FLOAT))[0];
            assertEquals(DataType.FLOAT, actMeanF32.dataType());
            assertClose(expMean, actMeanF32, 1e-4f, "hc_gated_mean F32 " + tag);

            INDArray actCombInjF32 = Nd4j.exec(new HcCombine(xF32, blkF32, injF32, hc, DataType.FLOAT))[0];
            assertEquals(DataType.FLOAT, actCombInjF32.dataType());
            assertClose(expCombInj, actCombInjF32, 1e-4f, "hc_combine(inj) F32 " + tag);

            INDArray actCombNoInjF32 = Nd4j.exec(new HcCombine(xF32, blkF32, null, hc, DataType.FLOAT))[0];
            assertEquals(DataType.FLOAT, actCombNoInjF32.dataType());
            assertClose(expCombNoInj, actCombNoInjF32, 1e-4f, "hc_combine(no-inj) F32 " + tag);

            // 2. BF16 live Qwen4 path parity (compare against BF16-quantized reference inputs; at |v|~9 one BF16 ULP is 0.0625)
            INDArray xBf16 = xF32.castTo(DataType.BFLOAT16);
            INDArray wBf16 = wF32.castTo(DataType.BFLOAT16);
            INDArray blkBf16 = blkF32.castTo(DataType.BFLOAT16);

            INDArray actNormBf16 = Nd4j.exec(new GroupedRmsNorm(xBf16, wF32, hc, eps, DataType.BFLOAT16))[0];
            assertEquals(DataType.BFLOAT16, actNormBf16.dataType());
            assertClose(expNorm, actNormBf16, 0.12f, "grouped_rms_norm BF16(wF32) " + tag);

            INDArray actNormBf16ToF32 = Nd4j.exec(new GroupedRmsNorm(xBf16, wBf16, hc, eps, DataType.FLOAT))[0];
            assertEquals(DataType.FLOAT, actNormBf16ToF32.dataType());
            assertClose(expNorm, actNormBf16ToF32, 0.12f, "grouped_rms_norm BF16->F32 " + tag);

            INDArray actMeanBf16 = Nd4j.exec(new HcGatedMean(actNormBf16, gateF32, hc, DataType.BFLOAT16))[0];
            assertEquals(DataType.BFLOAT16, actMeanBf16.dataType());
            assertClose(expMean, actMeanBf16, 0.08f, "hc_gated_mean BF16xF32->BF16 " + tag);

            INDArray actCombInjBf16 = Nd4j.exec(new HcCombine(xBf16, blkBf16, injF32, hc, DataType.BFLOAT16))[0];
            assertEquals(DataType.BFLOAT16, actCombInjBf16.dataType());
            assertClose(expCombInj, actCombInjBf16, 0.08f, "hc_combine(inj) BF16 " + tag);

            INDArray actCombNoInjBf16 = Nd4j.exec(new HcCombine(xBf16, blkBf16, null, hc, DataType.BFLOAT16))[0];
            assertEquals(DataType.BFLOAT16, actCombNoInjBf16.dataType());
            assertClose(expCombNoInj, actCombNoInjBf16, 0.08f, "hc_combine(no-inj) BF16 " + tag);
        }
    }

    private static float decodeE4M3FnJava(byte b) {
        int u = b & 0xFF;
        int sign = (u >>> 7) & 1;
        int exp = (u >>> 3) & 0xF;
        int mant = u & 0x7;
        if (exp == 0) {
            float mag = mant * (1.0f / 512.0f);
            return sign != 0 ? -mag : mag;
        }
        if (exp == 15 && mant == 7) {
            return 0.0f;
        }
        int bits = (sign << 31) | ((exp + 120) << 23) | (mant << 20);
        return Float.intBitsToFloat(bits);
    }

    @Test
    @DisplayName("Round 178: Split-Scale NVFP4 moe_indexed_ffn (Generic, FastDecode, Verify T=8, BF16 TC Prefill T=40/150) exact parity vs FP32 reference")
    void testRound178SplitScaleNvfp4MoeFastDecodeVerifyAndTcPrefillParity() {
        final float[] kE2M1 = {
                0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
                -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
        };
        // Valid finite positive E4M3FN block scales in [0.0625, 2.0]
        final byte[] validScales = {0x20, 0x24, 0x28, 0x2C, 0x30, 0x34, 0x38, 0x3C, 0x40};
        java.util.Random rng = new java.util.Random(178L);

        // Cases: {T, D, H, E, K, isBf16}
        int[][] cases = {
                {1,   64,  48, 4, 2, 0}, // Generic fallback (non-32-aligned H=48)
                {1,  256, 256, 6, 3, 1}, // FastDecode BF16 (half-warp Down + SMEM GateUp)
                {5,  256, 256, 2, 2, 1}, // Round 182: Grouped Verify BF16 tileM=8 (cnt=5 single tile)
                {6,  256, 256, 2, 2, 0}, // Round 182: Grouped Verify FP32 tileM=4 (cnt=6 -> 4+2 split)
                {8,  256, 256, 2, 2, 1}, // Round 182: Grouped Verify BF16 tileM=8 (cnt=8 full single tile)
                {8,  256, 256, 4, 2, 1}, // Grouped Verify BF16 (DFlash2 T=8 colliding experts)
                {12, 256, 256, 2, 2, 1}, // Round 182: Grouped Verify BF16 tileM=8 (cnt=12 -> 8+4 split)
                {40, 256, 256, 4, 2, 1}, // BF16 TC Prefill (nSub=1..2)
                {150, 256, 256, 4, 2, 0}, // BF16 TC Prefill (multi-subtile nSub>2 + FP32 I/O)
        };

        for (int[] c : cases) {
            int T = c[0], D = c[1], H = c[2], E = c[3], K = c[4];
            boolean bf16 = c[5] == 1;
            String tag = "T=" + T + ",D=" + D + ",H=" + H + ",E=" + E + ",K=" + K + ",bf16=" + bf16;

            float[] xRaw = new float[T * D];
            for (int i = 0; i < xRaw.length; i++) xRaw[i] = (rng.nextFloat() - 0.5f) * 0.4f;
            INDArray xF32 = Nd4j.createFromArray(xRaw).reshape('c', 1, T, D);
            INDArray xIn = bf16 ? xF32.castTo(DataType.BFLOAT16) : xF32;
            float[] xRef = (bf16 ? xIn.castTo(DataType.FLOAT) : xF32).data().asFloat();

            byte[] wUpBytes = new byte[E * 2 * H * (D / 2)];
            byte[] sUpBytes = new byte[E * 2 * H * (D / 16)];
            float[] gUpVals = new float[E * 2];
            byte[] wDnBytes = new byte[E * D * (H / 2)];
            byte[] sDnBytes = new byte[E * D * (H / 16)];
            float[] gDnVals = new float[E];
            rng.nextBytes(wUpBytes);
            rng.nextBytes(wDnBytes);
            for (int i = 0; i < sUpBytes.length; i++) sUpBytes[i] = validScales[rng.nextInt(validScales.length)];
            for (int i = 0; i < sDnBytes.length; i++) sDnBytes[i] = validScales[rng.nextInt(validScales.length)];
            for (int e = 0; e < E; e++) {
                gUpVals[e * 2] = 0.05f + 0.05f * (e + 1);
                gUpVals[e * 2 + 1] = 0.04f + 0.03f * (e + 1);
                gDnVals[e] = 0.03f + 0.02f * (e + 1);
            }

            int[] idxRaw = new int[T * K];
            float[] wgtRaw = new float[T * K];
            for (int t = 0; t < T; t++) {
                idxRaw[t * K] = (T >= 40) ? 0 : (t % E); // Force heavy expert-0 collisions on T=40/150
                for (int k = 1; k < K; k++) {
                    idxRaw[t * K + k] = (idxRaw[t * K] + k) % E;
                }
                for (int k = 0; k < K; k++) {
                    wgtRaw[t * K + k] = 1.0f / K;
                }
            }

            // Reference FP32 SwiGLU NVFP4 computation
            float[] refOut = new float[T * D];
            for (int t = 0; t < T; t++) {
                for (int k = 0; k < K; k++) {
                    int e = idxRaw[t * K + k];
                    float rw = wgtRaw[t * K + k];
                    float[] inter = new float[H];
                    for (int h = 0; h < H; h++) {
                        float gAcc = 0f, uAcc = 0f;
                        int gRowOff = (e * 2 * H + h) * (D / 2);
                        int gScOff = (e * 2 * H + h) * (D / 16);
                        int uRowOff = (e * 2 * H + H + h) * (D / 2);
                        int uScOff = (e * 2 * H + H + h) * (D / 16);
                        for (int b = 0; b < D / 16; b++) {
                            float sg = decodeE4M3FnJava(sUpBytes[gScOff + b]);
                            float su = decodeE4M3FnJava(sUpBytes[uScOff + b]);
                            float gs = 0f, us = 0f;
                            for (int j = 0; j < 8; j++) {
                                float x0 = xRef[t * D + b * 16 + j * 2];
                                float x1 = xRef[t * D + b * 16 + j * 2 + 1];
                                int pg = wUpBytes[gRowOff + b * 8 + j] & 0xFF;
                                int pu = wUpBytes[uRowOff + b * 8 + j] & 0xFF;
                                gs += x0 * kE2M1[pg & 0xF] + x1 * kE2M1[(pg >>> 4) & 0xF];
                                us += x0 * kE2M1[pu & 0xF] + x1 * kE2M1[(pu >>> 4) & 0xF];
                            }
                            gAcc += gs * sg;
                            uAcc += us * su;
                        }
                        float gv = gAcc * gUpVals[e * 2];
                        float uv = uAcc * gUpVals[e * 2 + 1];
                        inter[h] = (float) (gv / (1.0 + Math.exp(-gv))) * uv;
                    }
                    for (int d = 0; d < D; d++) {
                        float dAcc = 0f;
                        int dRowOff = (e * D + d) * (H / 2);
                        int dScOff = (e * D + d) * (H / 16);
                        for (int b = 0; b < H / 16; b++) {
                            float sd = decodeE4M3FnJava(sDnBytes[dScOff + b]);
                            float ds = 0f;
                            for (int j = 0; j < 8; j++) {
                                int pd = wDnBytes[dRowOff + b * 8 + j] & 0xFF;
                                ds += inter[b * 16 + j * 2] * kE2M1[pd & 0xF]
                                        + inter[b * 16 + j * 2 + 1] * kE2M1[(pd >>> 4) & 0xF];
                            }
                            dAcc += ds * sd;
                        }
                        refOut[t * D + d] += rw * gDnVals[e] * dAcc;
                    }
                }
            }

            INDArray wUpArr = unsignedByteArray(wUpBytes, E, 2 * H, D / 2);
            INDArray sUpArr = unsignedByteArray(sUpBytes, E, 2 * H, D / 16);
            INDArray gUpArr = Nd4j.createFromArray(gUpVals).reshape('c', E, 2);
            INDArray wDnArr = unsignedByteArray(wDnBytes, E, D, H / 2);
            INDArray sDnArr = unsignedByteArray(sDnBytes, E, D, H / 16);
            INDArray gDnArr = Nd4j.createFromArray(gDnVals);
            INDArray topkIdx = Nd4j.createFromArray(idxRaw).reshape('c', 1, T, K);
            INDArray topkWgt = Nd4j.createFromArray(wgtRaw).reshape('c', 1, T, K);

            INDArray out = Nd4j.exec(org.nd4j.linalg.api.ops.impl.transforms.custom.MoeIndexedFfn.nvfp4(
                    xIn, wUpArr, wDnArr, topkIdx, topkWgt, sUpArr, sDnArr, gUpArr, gDnArr,
                    org.nd4j.linalg.api.ops.impl.transforms.custom.MoeIndexedFfn.ACT_SWIGLU, 0.0f, false))[0];
            assertFalse(out.isNaN().any(), "Round 178 NVFP4 NaN for " + tag);
            float[] act = (out.dataType() == DataType.FLOAT ? out : out.castTo(DataType.FLOAT)).data().asFloat();
            double maxAbs = 0.0, refMax = 1.0;
            for (int i = 0; i < refOut.length; i++) {
                maxAbs = Math.max(maxAbs, Math.abs(refOut[i] - act[i]));
                refMax = Math.max(refMax, Math.abs(refOut[i]));
            }
            double tol = (T > 16 || bf16) ? 2.5e-2 : 5e-4;
            assertTrue(maxAbs / refMax < tol,
                    "Round 178 NVFP4 parity failed for " + tag + " maxAbs=" + maxAbs + " refMax=" + refMax + " rel=" + (maxAbs / refMax));
        }
    }

    @Test
    @DisplayName("Round 178b: FLOAT8 PLE table shard assign + gather (T=1 TAD & T=8 DenseWarp) + cast BF16 + scale exact parity")
    void testRound178Float8PleGatherAndScaleParity() {
        final byte[] validFp8 = {0x00, 0x20, 0x28, 0x30, 0x38, 0x40, (byte) 0xA8, (byte) 0xB8, (byte) 0xC0};
        java.util.Random rng = new java.util.Random(1782L);
        int shardRows = 64, cols = 128, totalRows = shardRows * 2;
        byte[] raw0 = new byte[shardRows * cols];
        byte[] raw1 = new byte[shardRows * cols];
        for (int i = 0; i < raw0.length; i++) raw0[i] = validFp8[rng.nextInt(validFp8.length)];
        for (int i = 0; i < raw1.length; i++) raw1[i] = validFp8[rng.nextInt(validFp8.length)];

        INDArray s0 = Nd4j.createUninitialized(DataType.FLOAT8, new long[]{shardRows, cols}, 'c');
        INDArray s1 = Nd4j.createUninitialized(DataType.FLOAT8, new long[]{shardRows, cols}, 'c');
        new org.bytedeco.javacpp.BytePointer(s0.data().pointer()).capacity(raw0.length).put(raw0);
        new org.bytedeco.javacpp.BytePointer(s1.data().pointer()).capacity(raw1.length).put(raw1);
        Nd4j.getAffinityManager().tagLocation(s0, org.nd4j.linalg.api.concurrency.AffinityManager.Location.HOST);
        Nd4j.getAffinityManager().tagLocation(s1, org.nd4j.linalg.api.concurrency.AffinityManager.Location.HOST);

        // Exercises exact Qwen4SafeTensorsBuilder shard assembly into combined FLOAT8 table
        INDArray combined = Nd4j.createUninitialized(DataType.FLOAT8, new long[]{totalRows, cols}, 'c');
        combined.get(org.nd4j.linalg.indexing.NDArrayIndex.interval(0, shardRows),
                org.nd4j.linalg.indexing.NDArrayIndex.all()).assign(s0);
        combined.get(org.nd4j.linalg.indexing.NDArrayIndex.interval(shardRows, totalRows),
                org.nd4j.linalg.indexing.NDArrayIndex.all()).assign(s1);

        double pleScale = 0.015625;
        for (int T : new int[]{1, 8}) {
            int heads = 16;
            long[] idxArr = new long[T * heads];
            for (int i = 0; i < idxArr.length; i++) idxArr[i] = rng.nextInt(totalRows);
            INDArray idx = Nd4j.createFromArray(idxArr).reshape('c', 1, T, heads);

            SameDiff sd = SameDiff.create();
            SDVariable tblVar = sd.var("ple_tbl", combined);
            SDVariable idxVar = sd.placeHolder("idx", DataType.INT64, 1, T, heads);
            SDVariable gathered = sd.gather("gathered", tblVar, idxVar, 0);
            SDVariable cast = sd.castTo("cast", gathered, DataType.BFLOAT16);
            cast.mul("scaled", pleScale);

            INDArray out = sd.output(java.util.Collections.singletonMap("idx", idx), "scaled").get("scaled");
            assertEquals(DataType.BFLOAT16, out.dataType());
            float[] act = out.castTo(DataType.FLOAT).data().asFloat();
            for (int i = 0; i < idxArr.length; i++) {
                int r = (int) idxArr[i];
                byte[] src = r < shardRows ? raw0 : raw1;
                int localR = r < shardRows ? r : (r - shardRows);
                for (int c = 0; c < cols; c++) {
                    float exp = (float) (decodeE4M3FnJava(src[localR * cols + c]) * pleScale);
                    assertEquals(exp, act[i * cols + c], Math.max(1e-4f, Math.abs(exp) * 1.5e-2f),
                            "FLOAT8 PLE gather parity T=" + T + " i=" + i + " c=" + c);
                }
            }
        }
    }

    @Test
    @DisplayName("Round 178d: Split-scale NVFP4 moe_indexed_ffn with >1MB FLOAT8 scales survives GraphOptimizer + SDZ save/load + DSP CUDA")
    void testRound178dSplitScaleNvfp4Float8SdzRoundTripAndOptimizer() throws Exception {
        // Use >1MB FLOAT8 scale tensors so SDZSerializer takes the appended-shard path (exact Qwen4-35B-A3B-NVFP4 path).
        int E = 32, D = 512, H = 512, T = 4, K = 4; // sUp: [32, 1024, 32] = 1,048,576 bytes (1 MB!)
        byte[] wUpBytes = new byte[E * 2 * H * (D / 2)];
        byte[] sUpBytes = new byte[E * 2 * H * (D / 16)];
        byte[] wDnBytes = new byte[E * D * (H / 2)];
        byte[] sDnBytes = new byte[E * D * (H / 16)];
        java.util.Arrays.fill(wUpBytes, (byte) 0x22); // E2M1 1.0 + 1.0
        java.util.Arrays.fill(sUpBytes, (byte) 0x38); // E4M3 1.0
        java.util.Arrays.fill(wDnBytes, (byte) 0x22);
        java.util.Arrays.fill(sDnBytes, (byte) 0x38);

        INDArray wUp = unsignedByteArray(wUpBytes, E, 2 * H, D / 2);
        INDArray wDn = unsignedByteArray(wDnBytes, E, D, H / 2);
        INDArray sUp = Nd4j.createUninitialized(DataType.FLOAT8, new long[]{E, 2 * H, D / 16}, 'c');
        INDArray sDn = Nd4j.createUninitialized(DataType.FLOAT8, new long[]{E, D, H / 16}, 'c');
        new org.bytedeco.javacpp.BytePointer(sUp.data().pointer()).capacity(sUpBytes.length).put(sUpBytes);
        new org.bytedeco.javacpp.BytePointer(sDn.data().pointer()).capacity(sDnBytes.length).put(sDnBytes);
        Nd4j.getAffinityManager().tagLocation(sUp, org.nd4j.linalg.api.concurrency.AffinityManager.Location.HOST);
        Nd4j.getAffinityManager().tagLocation(sDn, org.nd4j.linalg.api.concurrency.AffinityManager.Location.HOST);
        INDArray gUp = Nd4j.ones(DataType.FLOAT, E, 2).muli(0.01f);
        INDArray gDn = Nd4j.ones(DataType.FLOAT, E).muli(0.01f);

        SameDiff sd = SameDiff.create();
        SDVariable xVar = sd.placeHolder("x", DataType.BFLOAT16, 1, T, D);
        SDVariable idxVar = sd.placeHolder("idx", DataType.INT64, 1, T, K);
        SDVariable wgtVar = sd.placeHolder("wgt", DataType.FLOAT, 1, T, K);
        SDVariable outVar = org.nd4j.linalg.api.ops.impl.transforms.custom.MoeIndexedFfn.nvfp4(
                sd, xVar,
                sd.var("model.layers.0.mlp.gate_up_exps.weight", wUp),
                sd.var("model.layers.0.mlp.down_exps.weight", wDn),
                idxVar, wgtVar,
                sd.var("model.layers.0.mlp.gate_up_exps.weight_scale", sUp),
                sd.var("model.layers.0.mlp.down_exps.weight_scale", sDn),
                sd.var("model.layers.0.mlp.gate_up_exps.weight_scale_2", gUp),
                sd.var("model.layers.0.mlp.down_exps.weight_scale_2", gDn),
                org.nd4j.linalg.api.ops.impl.transforms.custom.MoeIndexedFfn.ACT_SWIGLU, 0.0f, false).outputVariable();
        outVar = sd.updateVariableNameAndReference(outVar, "moe_out");
        sd.setOutputs(java.util.Collections.singletonList("moe_out"));

        // Stage 1: GraphOptimizer.optimizeInPlace (like StagedConvertMain)
        SameDiff opt = org.nd4j.autodiff.samediff.optimize.GraphOptimizer.optimizeInPlace(
                sd, java.util.Collections.singletonList("moe_out"));
        assertEquals(DataType.FLOAT8, opt.getArrForVarName("model.layers.0.mlp.gate_up_exps.weight_scale").dataType(),
                "After StagedConvert GraphOptimizer, weight_scale must stay FLOAT8");

        java.nio.file.Path tmpDir = java.nio.file.Files.createTempDirectory("r178d_nvfp4_sdz_");
        java.io.File sdzFile = tmpDir.resolve("test_nvfp4.sdz").toFile();
        try {
            org.nd4j.autodiff.samediff.serde.SDZSerializer.save(opt, sdzFile, false, java.util.Collections.emptyMap());
            opt.close();

            // Stage 2: SDZSerializer.load (like model-serving) + second GraphOptimizer.optimizeInPlace (like GenerationPipeline)
            try (SameDiff loaded = org.nd4j.autodiff.samediff.serde.SDZSerializer.load(sdzFile, false)) {
                INDArray loadedScale = loaded.getArrForVarName("model.layers.0.mlp.gate_up_exps.weight_scale");
                assertNotNull(loadedScale, "loaded weight_scale");
                assertEquals(DataType.FLOAT8, loadedScale.dataType(),
                        "After SDZSerializer.load, weight_scale must be FLOAT8, got " + loadedScale.dataType());
                INDArray loadedDnScale = loaded.getArrForVarName("model.layers.0.mlp.down_exps.weight_scale");
                assertEquals(DataType.FLOAT8, loadedDnScale.dataType(),
                        "After SDZSerializer.load, down weight_scale must be FLOAT8, got " + loadedDnScale.dataType());

                SameDiff loadedOpt = org.nd4j.autodiff.samediff.optimize.GraphOptimizer.optimizeInPlace(
                        loaded, java.util.Collections.singletonList("moe_out"));
                assertEquals(DataType.FLOAT8,
                        loadedOpt.getArrForVarName("model.layers.0.mlp.gate_up_exps.weight_scale").dataType(),
                        "After second GraphOptimizer.optimizeInPlace, weight_scale must stay FLOAT8");

                INDArray xIn = Nd4j.ones(DataType.BFLOAT16, 1, T, D).muli(0.25f);
                long[] idxData = new long[T * K];
                float[] wgtData = new float[T * K];
                for (int t = 0; t < T; t++) {
                    for (int k = 0; k < K; k++) {
                        idxData[t * K + k] = (t + k) % E;
                        wgtData[t * K + k] = 1.0f / K;
                    }
                }
                java.util.Map<String, INDArray> ph = new java.util.HashMap<>();
                ph.put("x", xIn);
                ph.put("idx", Nd4j.createFromArray(idxData).reshape('c', 1, T, K));
                ph.put("wgt", Nd4j.createFromArray(wgtData).reshape('c', 1, T, K));
                INDArray out = loadedOpt.output(ph, "moe_out").get("moe_out");
                assertNotNull(out);
                assertFalse(out.isNaN().any(), "SDZ round-trip NVFP4 MoE output must not be NaN");
                assertTrue(out.castTo(DataType.FLOAT).amaxNumber().doubleValue() > 0.0,
                        "SDZ round-trip NVFP4 MoE output must be positive");
            }
        } finally {
            sdzFile.delete();
            java.nio.file.Files.deleteIfExists(tmpDir);
        }
    }

    @Test
    @DisplayName("Round 178e: GraphOptimizer preserves unreferenced qwen4_ple_* runtime metadata constants on dense graphs")
    void testRound178eGraphOptimizerPreservesQwen4PleMetadataConstants() {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, 1, 4);
        SDVariable y = x.add("y", 1.0);
        sd.setOutputs(java.util.Collections.singletonList("y"));

        sd.constant("qwen4_ple_meta", Nd4j.createFromArray(new long[]{3L, 8L, 248044L}));
        sd.constant("qwen4_ple_multipliers", Nd4j.createFromArray(new long[]{23703573157769L, 20109073645365L, 8052911324071L}));
        sd.constant("qwen4_ple_head_offsets", Nd4j.createFromArray(new long[]{0L, 10000019L}));
        sd.constant("qwen4_ple_head_vocab_sizes", Nd4j.createFromArray(new long[]{10000019L, 10000079L}));
        sd.constant("truly_unused_const", Nd4j.createFromArray(new long[]{42L}));

        SameDiff opt = org.nd4j.autodiff.samediff.optimize.GraphOptimizer.optimizeInPlace(
                sd, java.util.Collections.singletonList("y"));
        try {
            assertTrue(opt.hasVariable("qwen4_ple_meta"), "qwen4_ple_meta must survive RemoveUnusedConstants");
            assertTrue(opt.hasVariable("qwen4_ple_multipliers"), "qwen4_ple_multipliers must survive RemoveUnusedConstants");
            assertTrue(opt.hasVariable("qwen4_ple_head_offsets"), "qwen4_ple_head_offsets must survive RemoveUnusedConstants");
            assertTrue(opt.hasVariable("qwen4_ple_head_vocab_sizes"), "qwen4_ple_head_vocab_sizes must survive RemoveUnusedConstants");
            assertEquals(248044L, opt.getArrForVarName("qwen4_ple_meta").getLong(2));
            assertEquals(23703573157769L, opt.getArrForVarName("qwen4_ple_multipliers").getLong(0));
            assertFalse(opt.hasVariable("truly_unused_const"), "non-metadata unused constants should still be pruned");
        } finally {
            opt.close();
        }
    }

    @Test
    @DisplayName("Round 179A: Packed-safe GraphOptimizer materializes [K,N] layout for dense SERIAL_FMA BF16 weights on hybrid NVFP4+BF16 graphs")
    void testRound179PackedSafeSerialMatmulLayoutOptimizations() {
        int E = 4, D = 64, H = 64, N = 128, T = 2, K = 2;
        byte[] wUpBytes = new byte[E * 2 * H * (D / 2)];
        byte[] sUpBytes = new byte[E * 2 * H * (D / 16)];
        byte[] wDnBytes = new byte[E * D * (H / 2)];
        byte[] sDnBytes = new byte[E * D * (H / 16)];
        java.util.Arrays.fill(wUpBytes, (byte) 0x22);
        java.util.Arrays.fill(sUpBytes, (byte) 0x38);
        java.util.Arrays.fill(wDnBytes, (byte) 0x22);
        java.util.Arrays.fill(sDnBytes, (byte) 0x38);

        INDArray wUp = unsignedByteArray(wUpBytes, E, 2 * H, D / 2);
        INDArray wDn = unsignedByteArray(wDnBytes, E, D, H / 2);
        INDArray sUp = Nd4j.createUninitialized(DataType.FLOAT8, new long[]{E, 2 * H, D / 16}, 'c');
        INDArray sDn = Nd4j.createUninitialized(DataType.FLOAT8, new long[]{E, D, H / 16}, 'c');
        new org.bytedeco.javacpp.BytePointer(sUp.data().pointer()).capacity(sUpBytes.length).put(sUpBytes);
        new org.bytedeco.javacpp.BytePointer(sDn.data().pointer()).capacity(sDnBytes.length).put(sDnBytes);
        Nd4j.getAffinityManager().tagLocation(sUp, org.nd4j.linalg.api.concurrency.AffinityManager.Location.HOST);
        Nd4j.getAffinityManager().tagLocation(sDn, org.nd4j.linalg.api.concurrency.AffinityManager.Location.HOST);

        INDArray denseW = Nd4j.linspace(DataType.FLOAT, -0.5, 0.5, (long) N * D).reshape('c', N, D).castTo(DataType.BFLOAT16);

        SameDiff sd = SameDiff.create();
        SDVariable xVar = sd.placeHolder("x", DataType.BFLOAT16, 1, T, D);
        SDVariable idxVar = sd.placeHolder("idx", DataType.INT64, 1, T, K);
        SDVariable wgtVar = sd.placeHolder("wgt", DataType.FLOAT, 1, T, K);
        SDVariable moeOut = org.nd4j.linalg.api.ops.impl.transforms.custom.MoeIndexedFfn.nvfp4(
                sd, xVar,
                sd.var("moe_w_up", wUp), sd.var("moe_w_dn", wDn),
                idxVar, wgtVar,
                sd.var("moe_s_up", sUp), sd.var("moe_s_dn", sDn),
                sd.var("moe_g_up", Nd4j.ones(DataType.FLOAT, E, 2).muli(0.01f)),
                sd.var("moe_g_dn", Nd4j.ones(DataType.FLOAT, E).muli(0.01f)),
                org.nd4j.linalg.api.ops.impl.transforms.custom.MoeIndexedFfn.ACT_SWIGLU, 0.0f, false).outputVariable();
        SDVariable denseVar = sd.var("dense_bf16_w", denseW);
        SDVariable proj = new org.nd4j.linalg.api.ops.impl.reduce.Mmul(
                sd, moeOut, denseVar.permute(1, 0),
                org.nd4j.linalg.api.blas.params.MMulTranspose.allFalse(),
                org.nd4j.linalg.api.ops.impl.reduce.Mmul.Arithmetic.SERIAL_FMA,
                DataType.FLOAT).outputVariable().rename("proj_out");
        sd.setOutputs(java.util.Collections.singletonList("proj_out"));

        INDArray xIn = Nd4j.ones(DataType.BFLOAT16, 1, T, D).muli(0.25f);
        INDArray idxIn = Nd4j.createFromArray(new long[]{0, 1, 2, 3}).reshape('c', 1, T, K);
        INDArray wgtIn = Nd4j.ones(DataType.FLOAT, 1, T, K).muli(0.5f);
        java.util.Map<String, INDArray> ph = new java.util.HashMap<>();
        ph.put("x", xIn);
        ph.put("idx", idxIn);
        ph.put("wgt", wgtIn);
        INDArray ref = sd.output(ph, "proj_out").get("proj_out").dup();

        SameDiff opt = org.nd4j.autodiff.samediff.optimize.GraphOptimizer.optimizeInPlace(
                sd, java.util.Collections.singletonList("proj_out"));
        try {
            assertEquals(DataType.FLOAT8, opt.getArrForVarName("moe_s_up").dataType(),
                    "Packed NVFP4 scale must stay FLOAT8");
            String backend = Nd4j.getExecutioner().getEnvironmentInformation().getProperty("backend");
            if ("CUDA".equalsIgnoreCase(backend)) {
                assertArrayEquals(new long[]{D, N}, opt.getArrForVarName("dense_bf16_w").shape(),
                        "SerialMatmulLayoutOptimizations must materialize [K,N] layout on CUDA hybrid NVFP4+BF16 graph");
            }
            INDArray act = opt.output(ph, "proj_out").get("proj_out");
            assertArrayEquals(ref.shape(), act.shape());
            float[] rData = ref.data().asFloat();
            float[] aData = act.data().asFloat();
            for (int i = 0; i < rData.length; i++) {
                assertEquals(rData[i], aData[i], 0.0f, "Bit-exact SERIAL_FMA parity mismatch at " + i);
            }
        } finally {
            opt.close();
        }
    }

    @Test
    @DisplayName("Round 180: Hybrid ModelOpt/NVFP4+MTP models default dense BF16 projections to LEGACY Tensor Cores while pure dense BF16+MTP retains SERIAL_FMA")
    void testRound180HybridModelOptMtpDefaultsToTensorCoreLegacy() {
        String savedProp = System.getProperty(org.nd4j.ggml.architecture.QuantizedLinear.SERIAL_FMA_PROPERTY);
        try {
            System.clearProperty(org.nd4j.ggml.architecture.QuantizedLinear.SERIAL_FMA_PROPERTY);

            // 1. Hybrid NVFP4 + MTP weights (RadixArk Qwen4-NVFP4 / NemoChonk-NVFP4-Spark pattern) -> LEGACY TC!
            java.util.Map<String, INDArray> hybridWeights = new java.util.LinkedHashMap<>();
            hybridWeights.put("model.layers.0.mlp.gate_up_exps.weight_scale", Nd4j.ones(DataType.UINT8, 4, 4));
            hybridWeights.put("mtp.layers.0.self_attn.q_proj.weight", Nd4j.ones(DataType.BFLOAT16, 16, 16));
            INDArray wDense = Nd4j.ones(DataType.BFLOAT16, 32, 16);
            hybridWeights.put("dense.weight", wDense);
            SameDiff sdHybrid = SameDiff.create();
            SDVariable xH = sdHybrid.placeHolder("x", DataType.BFLOAT16, 1, 4, 16);
            SDVariable wH = sdHybrid.constant("dense.weight", wDense);
            SDVariable outH = org.nd4j.ggml.architecture.QuantizedLinear.matMul(
                    sdHybrid, "h_out", xH, wH, hybridWeights, "dense.weight", DataType.BFLOAT16);
            org.nd4j.autodiff.functions.DifferentialFunction fnH = sdHybrid.getVariableOutputOp(outH.name());
            assertTrue(fnH instanceof org.nd4j.linalg.api.ops.impl.reduce.Mmul,
                    "Expected Mmul op for hybrid dense BF16 projection, got " + fnH);
            assertEquals(org.nd4j.linalg.api.ops.impl.reduce.Mmul.Arithmetic.LEGACY,
                    ((org.nd4j.linalg.api.ops.impl.reduce.Mmul) fnH).arithmetic(),
                    "Hybrid ModelOpt/NVFP4+MTP dense BF16 projections must default to LEGACY Tensor Cores");
            sdHybrid.close();

            // 2. Pure dense BF16 + MTP weights -> retains SERIAL_FMA
            INDArray wDense2 = Nd4j.ones(DataType.BFLOAT16, 32, 16);
            java.util.Map<String, INDArray> denseWeights = new java.util.LinkedHashMap<>();
            denseWeights.put("mtp.layers.0.self_attn.q_proj.weight", Nd4j.ones(DataType.BFLOAT16, 16, 16));
            denseWeights.put("dense.weight", wDense2);
            SameDiff sdDense = SameDiff.create();
            SDVariable xD = sdDense.placeHolder("x", DataType.BFLOAT16, 1, 4, 16);
            SDVariable wD = sdDense.constant("dense.weight", wDense2);
            SDVariable outD = org.nd4j.ggml.architecture.QuantizedLinear.matMul(
                    sdDense, "d_out", xD, wD, denseWeights, "dense.weight", DataType.BFLOAT16);
            org.nd4j.autodiff.functions.DifferentialFunction fnD = sdDense.getVariableOutputOp(outD.name());
            org.nd4j.autodiff.functions.DifferentialFunction mmulFnD =
                    (fnD instanceof org.nd4j.linalg.api.ops.impl.reduce.Mmul)
                            ? fnD
                            : sdDense.getVariableOutputOp(fnD.arg(0).name());
            assertTrue(mmulFnD instanceof org.nd4j.linalg.api.ops.impl.reduce.Mmul,
                    "Expected Mmul op for pure dense BF16+MTP, got " + mmulFnD);
            assertEquals(org.nd4j.linalg.api.ops.impl.reduce.Mmul.Arithmetic.SERIAL_FMA,
                    ((org.nd4j.linalg.api.ops.impl.reduce.Mmul) mmulFnD).arithmetic(),
                    "Pure dense BF16+MTP models must retain SERIAL_FMA default");
            sdDense.close();
        } finally {
            if (savedProp != null) {
                System.setProperty(org.nd4j.ggml.architecture.QuantizedLinear.SERIAL_FMA_PROPERTY, savedProp);
            } else {
                System.clearProperty(org.nd4j.ggml.architecture.QuantizedLinear.SERIAL_FMA_PROPERTY);
            }
        }
    }

    @Test
    @DisplayName("Round 182: Qwen4 GDN+PLE+QSA + DFlash2 with explicit SELECT prefix-capture (MTP_PREFIX_TRAILER_MARKER after DFL2) is 100% bit-identical to NONE_K0")
    void testRound182Qwen4RecurrentDflash2WithPrefixSelectZeroReruns() throws Exception {
        Nd4j.getRandom().setSeed(1820L);
        int hc = 2, D = 16, hcD = hc * D, lo = 8;
        int H = 2, Hkv = 1, headDim = 8;
        int vocab = 32, maxKv = 48;
        int gdnKeyHeads = 2, gdnValHeads = 2, gdnHeadDim = 8, gdnConvK = 3;
        int idxH = 2, idxD = 8;
        int pleNgramSize = 3, pleHeadsPerNgram = 2, pleHeadDim = 4, pleEmbedDim = 16;
        int blockSize = 8, maskTokenId = 30, numGen = 16;

        ArchitectureConfig cfg = ArchitectureConfig.builder()
                .numLayers(2)
                .numMtpLayers(0)
                .exportRecurrentStatePrefixes(true)
                .inPlaceRecurrentStateCommit(true)
                .hiddenSize(D)
                .intermediateSize(16)
                .numAttentionHeads(H)
                .numKVHeads(Hkv)
                .headDim(headDim)
                .vocabSize(vocab)
                .contextLength(maxKv)
                .layerNormEpsilon(1e-6f)
                .useRotaryEmbeddings(true)
                .ropeFreqBase(10000.0f)
                .ropeDimensionCount(headDim)
                .layerTypes(List.of("linear_attention", "full_attention"))
                .ssmGroupCount(gdnKeyHeads)
                .gdnOutputGateType("sigmoid")
                .hyperConnectionCount(hc)
                .hyperConnectionLowRank(lo)
                .indexerNumHeads(idxH)
                .indexerKvHeads(1)
                .indexerHeadDim(idxD)
                .indexerBudget(4)
                .indexerCompressRatio(2)
                .pleLayerIds(List.of(1))
                .pleEmbedDim(pleEmbedDim)
                .pleConvKernelSize(4)
                .pleNgramSize(pleNgramSize)
                .pleHeadsPerNgram(pleHeadsPerNgram)
                .pleEosTokenId(2)
                .pleLayerMultipliers(List.of(1000000007L, 0x2545F4914F6CDD1DL, 0x517CC1B727220A95L))
                .pleHeadOffsets(List.of(0L, 16L, 32L, 48L))
                .pleHeadVocabSizes(List.of(13L, 13L, 13L, 13L))
                .build();

        Map<String, INDArray> baseWeights = buildSyntheticQwen4Weights(
                cfg, gdnKeyHeads, gdnValHeads, gdnHeadDim, gdnConvK, 64, pleHeadDim, false);
        baseWeights.get("output.weight").putRow(31, Nd4j.zeros(DataType.FLOAT, D));

        Map<String, INDArray> refWeights = new LinkedHashMap<>();
        Map<String, INDArray> dfWeights = new LinkedHashMap<>();
        for (Map.Entry<String, INDArray> e : baseWeights.entrySet()) {
            refWeights.put(e.getKey(), e.getValue().dup('c'));
            dfWeights.put(e.getKey(), e.getValue().dup('c'));
        }

        ConversionOptions convOpts = ConversionOptions.builder().targetDataType(DataType.FLOAT).build();
        Qwen4Architecture arch = new Qwen4Architecture();
        SameDiff sdRef = arch.buildGraph(SameDiff.create(), cfg, refWeights, convOpts);
        SameDiff sdDf = arch.buildGraph(SameDiff.create(), cfg, dfWeights, convOpts);

        // Attach synthetic 1-layer DFlash2 drafter tapping layer 0 -> model.layers.1.hc_attn_mixed
        java.util.Random rng = new java.util.Random(1821L);
        int convTaps = 2, convGroupSize = 8, numGroups = D / convGroupSize, rank = 8;
        Map<String, INDArray> dflashW = new LinkedHashMap<>();
        dflashW.put("fc.weight", Nd4j.randn(DataType.FLOAT, D, D).muli(0.12f));
        dflashW.put("hidden_norm.weight", Nd4j.ones(DataType.FLOAT, D));
        dflashW.put("norm.weight", Nd4j.ones(DataType.FLOAT, D));
        dflashW.put("candidate_selector.hidden_projection.weight", Nd4j.randn(DataType.FLOAT, rank, D).muli(0.12f));
        dflashW.put("candidate_selector.predecessor_codebook", Nd4j.randn(DataType.FLOAT, vocab, rank).muli(0.12f));
        dflashW.put("candidate_selector.successor_codebook", Nd4j.randn(DataType.FLOAT, vocab, rank).muli(0.12f));
        float[] baseKernel = new float[2 * convTaps * D];
        for (int side = 0; side < 2; side++) {
            for (int d = 0; d < D; d++) baseKernel[side * convTaps * D + d] = 1.0f;
        }
        String lp = "layers.0.";
        dflashW.put(lp + "input_layernorm.weight", Nd4j.ones(DataType.FLOAT, D));
        dflashW.put(lp + "post_attention_layernorm.weight", Nd4j.ones(DataType.FLOAT, D));
        dflashW.put(lp + "attention_conv.base_kernel", Nd4j.create(baseKernel, new long[]{2, convTaps, D}, DataType.FLOAT));
        dflashW.put(lp + "attention_conv.kernel_projection.weight", Nd4j.randn(DataType.FLOAT, 2L * convTaps * numGroups, D).muli(0.05f));
        dflashW.put(lp + "self_attn.q_proj.weight", Nd4j.randn(DataType.FLOAT, (long) H * headDim, D).muli(0.12f));
        dflashW.put(lp + "self_attn.k_proj.weight", Nd4j.randn(DataType.FLOAT, (long) Hkv * headDim, D).muli(0.12f));
        dflashW.put(lp + "self_attn.v_proj.weight", Nd4j.randn(DataType.FLOAT, (long) Hkv * headDim, D).muli(0.12f));
        dflashW.put(lp + "self_attn.o_proj.weight", Nd4j.randn(DataType.FLOAT, D, (long) H * headDim).muli(0.12f));
        dflashW.put(lp + "self_attn.q_norm.weight", Nd4j.ones(DataType.FLOAT, headDim));
        dflashW.put(lp + "self_attn.k_norm.weight", Nd4j.ones(DataType.FLOAT, headDim));
        dflashW.put(lp + "mlp_conv.base_kernel", Nd4j.create(baseKernel, new long[]{2, convTaps, D}, DataType.FLOAT));
        dflashW.put(lp + "mlp_conv.kernel_projection.weight", Nd4j.randn(DataType.FLOAT, 2L * convTaps * numGroups, D).muli(0.05f));
        dflashW.put(lp + "mlp.gate_proj.weight", Nd4j.randn(DataType.FLOAT, 16, D).muli(0.12f));
        dflashW.put(lp + "mlp.up_proj.weight", Nd4j.randn(DataType.FLOAT, 16, D).muli(0.12f));
        dflashW.put(lp + "mlp.down_proj.weight", Nd4j.randn(DataType.FLOAT, D, 16).muli(0.12f));

        Map<String, Object> dflashCfg = new LinkedHashMap<>();
        dflashCfg.put("hidden_size", D);
        dflashCfg.put("num_hidden_layers", 1);
        dflashCfg.put("num_attention_heads", H);
        dflashCfg.put("num_key_value_heads", Hkv);
        dflashCfg.put("head_dim", headDim);
        dflashCfg.put("rms_norm_eps", 1e-6);
        dflashCfg.put("rope_theta", 10000.0);
        dflashCfg.put("rope_is_neox_style", true);
        dflashCfg.put("use_sliding_window", true);
        dflashCfg.put("sliding_window", 32);
        Map<String, Object> dc = new LinkedHashMap<>();
        dc.put("block_size", blockSize);
        dc.put("mask_token_id", maskTokenId);
        dc.put("conv_kernel_size", convTaps);
        dc.put("conv_group_size", convGroupSize);
        dc.put("selector_top_k", 4);
        dc.put("target_layer_ids", java.util.Collections.singletonList(0));
        dflashCfg.put("dflash_config", dc);

        org.nd4j.ggml.architecture.DFlash2GraphBuilder.inject(sdDf, dflashW, dflashCfg);
        assertTrue(sdDf.hasVariable("gdn_state_prefix_0"), "Qwen4 graph must export gdn_state_prefix_0");
        assertTrue(sdDf.hasVariable("conv_state_prefix_0"), "Qwen4 graph must export conv_state_prefix_0");
        assertTrue(sdDf.hasVariable("ple_conv_state_prefix_1"), "Qwen4 graph must export ple_conv_state_prefix_1");

        Map<String, Integer> vocabMap = new HashMap<>();
        for (int i = 0; i < vocab; i++) vocabMap.put("t" + i, i);
        org.eclipse.deeplearning4j.llm.tokenizer.Tokenizer tok = new org.eclipse.deeplearning4j.llm.tokenizer.Tokenizer() {
            @Override
            public org.eclipse.deeplearning4j.llm.tokenizer.Encoding encode(String text, boolean addSpecialTokens) {
                return org.eclipse.deeplearning4j.llm.tokenizer.Encoding.builder()
                        .ids(new int[]{1, 5, 11, 7})
                        .tokens(new String[]{"t1", "t5", "t11", "t7"})
                        .attentionMask(new int[]{1, 1, 1, 1})
                        .build();
            }
            @Override
            public List<org.eclipse.deeplearning4j.llm.tokenizer.Encoding> encodeBatch(List<String> texts, boolean addSpecialTokens) {
                List<org.eclipse.deeplearning4j.llm.tokenizer.Encoding> out = new ArrayList<>();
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
            @Override public int getVocabSize() { return vocab; }
            @Override public Integer getTokenId(String token) { return vocabMap.get(token); }
            @Override public String getToken(int id) { return (id >= 0 && id < vocab) ? ("t" + id) : null; }
            @Override public Map<String, Integer> getVocab() { return vocabMap; }
            @Override public int getPadTokenId() { return 0; }
            @Override public int getBosTokenId() { return 1; }
            @Override public int getEosTokenId() { return 31; }
            @Override public int getUnkTokenId() { return 0; }
            @Override public boolean isValid() { return true; }
            @Override public void close() {}
        };

        int[] expectedTokens;
        sdRef.setDspNativeAutoCompileEnabled(true);
        org.eclipse.deeplearning4j.llm.generation.GenerationPipelineConfig refCfg =
                org.eclipse.deeplearning4j.llm.generation.GenerationPipelineConfig.builder()
                        .decoder(sdRef)
                        .tokenizer(tok)
                        .samplingConfig(org.eclipse.deeplearning4j.llm.generation.sampling.SamplingConfig.greedy())
                        .maxKvCacheLength(maxKv)
                        .maxNewTokens(numGen)
                        .maxSpeculativeTokens(0)
                        .graphOptimizerEnabled(false)
                        .dspEnabled(true)
                        .build();
        try (GenerationPipeline refPipe = GenerationPipeline.create(refCfg)) {
            expectedTokens = refPipe.generate("hi", numGen).getTokenIds();
        }
        assertEquals(numGen, expectedTokens.length, "Expected full greedy reference sequence");

        String savedPrefixProp = System.getProperty("nd4j.mtp.prefixSelect");
        try {
            // Explicit fail-closed SELECT mode: both Java attachPrefixSelect and C++ DFL2+MTP_PREFIX_TRAILER_MARKER must succeed!
            System.setProperty("nd4j.mtp.prefixSelect", "select");
            sdDf.setDspNativeAutoCompileEnabled(true);
            org.eclipse.deeplearning4j.llm.generation.GenerationPipelineConfig dfCfg =
                    org.eclipse.deeplearning4j.llm.generation.GenerationPipelineConfig.builder()
                            .decoder(sdDf)
                            .tokenizer(tok)
                            .samplingConfig(org.eclipse.deeplearning4j.llm.generation.sampling.SamplingConfig.greedy())
                            .maxKvCacheLength(maxKv)
                            .maxNewTokens(numGen)
                            .speculativeDrafter(org.eclipse.deeplearning4j.llm.generation.SpeculativeDrafter.MTP_AUTO)
                            .maxSpeculativeTokens(blockSize - 1)
                            .graphOptimizerEnabled(false)
                            .dspEnabled(true)
                            .build();
            try (GenerationPipeline dfPipe = GenerationPipeline.create(dfCfg)) {
                org.eclipse.deeplearning4j.llm.generation.GenerationResult dfRes = dfPipe.generate("hi", numGen);
                Map<String, Object> diag = dfPipe.getDecodingDiagnostics();
                assertEquals("DFLASH2", diag.get("mtpHeadFormat"), "Expected mtpHeadFormat=DFLASH2: " + diag);
                long specSteps = ((Number) diag.getOrDefault("speculativeSteps", 0L)).longValue();
                assertTrue(specSteps > 0, "Expected speculativeSteps > 0: " + diag);
                assertArrayEquals(expectedTokens, dfRes.getTokenIds(),
                        "Round 182 Qwen4 GDN+PLE+QSA+DFlash2 SELECT greedy decode must be 100% bit-identical to NONE_K0!");
            }
        } finally {
            if (savedPrefixProp != null) {
                System.setProperty("nd4j.mtp.prefixSelect", savedPrefixProp);
            } else {
                System.clearProperty("nd4j.mtp.prefixSelect");
            }
        }
    }

    /**
     * Executes dot_product_attention_v2 through a 1-op SameDiff+DSP graph requesting ONLY output[0]
     * (so DSP elides dead scores/logits to ARRAY_EMPTY, hitting CUDA fusedGQADecodeCuda /
     * fusedGQAPrefillMmaKernel / fusedGQAPrefillQuantisedMmaKernel — identical to production Qwen4).
     */
    private static INDArray execDpaV2OutputOnly(INDArray q, INDArray vCur, INDArray kCur,
                                                INDArray kCache, INDArray vCache, INDArray cachePos,
                                                INDArray biasOrBlocks, boolean causal, int sparseBlockSize) {
        SameDiff sd = SameDiff.create();
        sd.setDspNativeAutoCompileEnabled(true);
        SDVariable qV = sd.placeHolder("q", q.dataType(), q.shape());
        SDVariable vV = sd.placeHolder("v", vCur.dataType(), vCur.shape());
        SDVariable kV = sd.placeHolder("k", kCur.dataType(), kCur.shape());
        SDVariable kcV = sd.placeHolder("kc", kCache.dataType(), kCache.shape());
        SDVariable vcV = sd.placeHolder("vc", vCache.dataType(), vCache.shape());
        SDVariable cpV = sd.placeHolder("cp", cachePos.dataType(), cachePos.shape());
        SDVariable bV = sd.placeHolder("b", biasOrBlocks.dataType(), biasOrBlocks.shape());
        org.nd4j.linalg.api.ops.impl.transforms.custom.DotProductAttentionV2 dpa =
                new org.nd4j.linalg.api.ops.impl.transforms.custom.DotProductAttentionV2(
                        sd, qV, vV, kV, null, null, kcV, vcV, cpV, bV, 0.0, 0.0, causal, false);
        if (sparseBlockSize > 0) {
            dpa.setSparseBlockSize(sparseBlockSize);
        }
        SDVariable outV = dpa.outputVariables()[0];
        Map<String, INDArray> feed = new LinkedHashMap<>();
        feed.put("q", q);
        feed.put("v", vCur);
        feed.put("k", kCur);
        feed.put("kc", kCache);
        feed.put("vc", vCache);
        feed.put("cp", cachePos);
        feed.put("b", biasOrBlocks);
        try {
            INDArray res = sd.outputSingle(feed, outV.name()).dup('c');
            return res;
        } finally {
            sd.close();
        }
    }

    @Test
    @DisplayName("Round 185: Compact QSA INT32 block list + BF16 MMA scorer + BF16/INT8 KV prefill & decode parity")
    void testRound185CompactQsaBlockListParityPrefillAndDecodeBf16AndInt8Kv() {
        final int B = 1, Hidx = 4, Didx = 128, C = 4, topK = 16, Tk = 256;
        final int numQHeads = 8, numKvHeads = 2, headDim = 128;
        final float scale = (float) (1.0 / Math.sqrt(Didx));
        final float maskFill = -1.0e9f;
        java.util.Random rng = new java.util.Random(185L);

        // Prepare shared KV caches & indexer K cache with deterministic values
        float[] pastQsaF = new float[B * Tk * Didx];
        for (int i = 0; i < pastQsaF.length; i++) pastQsaF[i] = (float) ((rng.nextDouble() - 0.5) * 0.4);
        float[] kNormF = new float[Didx];
        for (int i = 0; i < Didx; i++) kNormF[i] = 0.8f + 0.4f * rng.nextFloat();

        float[] fullKF = new float[B * Tk * numKvHeads * headDim];
        float[] fullVF = new float[B * Tk * numKvHeads * headDim];
        for (int i = 0; i < fullKF.length; i++) {
            fullKF[i] = (float) ((rng.nextDouble() - 0.5) * 0.5);
            fullVF[i] = (float) ((rng.nextDouble() - 0.5) * 0.5);
        }

        int[][] cases = new int[][]{
                {64, 128}, // prefill MMA (BF16 Tensor Core scorer + MMA prefill bitmap!)
                {8, 200},  // speculative verify / decode (split scorer + O(topK*C) sparse decode!)
                {1, 210},  // single-token decode
                {16, 0},   // short-prefix dense sentinel (-2)
        };

        for (int[] tc : cases) {
            int Tq = tc[0];
            int posOff = tc[1];
            float[] qIdxF = new float[B * Tq * Hidx * Didx];
            float[] kRawF = new float[B * Tq * Didx];
            float[] qAttnF = new float[B * Tq * numQHeads * headDim];
            for (int i = 0; i < qIdxF.length; i++) qIdxF[i] = (float) ((rng.nextDouble() - 0.5) * 0.5);
            for (int i = 0; i < kRawF.length; i++) kRawF[i] = (float) ((rng.nextDouble() - 0.5) * 0.4);
            for (int i = 0; i < qAttnF.length; i++) qAttnF[i] = (float) ((rng.nextDouble() - 0.5) * 0.5);

            // Build dense causal mask [B, 1, Tq, Tk] for reference dense QSA path
            float[] causalF = new float[B * 1 * Tq * Tk];
            for (int q = 0; q < Tq; q++) {
                int qPos = posOff + q;
                for (int kv = 0; kv < Tk; kv++) {
                    causalF[q * Tk + kv] = (kv <= qPos) ? 0.0f : maskFill;
                }
            }

            try (INDArray qIdx = Nd4j.createFromArray(qIdxF).reshape('c', B, Tq, Hidx, Didx).castTo(DataType.BFLOAT16);
                 INDArray kRaw = Nd4j.createFromArray(kRawF).reshape('c', B, Tq, Didx).castTo(DataType.BFLOAT16);
                 INDArray kNorm = Nd4j.createFromArray(kNormF).reshape('c', Didx).castTo(DataType.BFLOAT16);
                 INDArray pastDense = Nd4j.createFromArray(pastQsaF).reshape('c', B, Tk, Didx).castTo(DataType.BFLOAT16);
                 INDArray pastCompact = pastDense.dup('c');
                 INDArray causalMask = Nd4j.createFromArray(causalF).reshape('c', B, 1, Tq, Tk);
                 INDArray emptyMask = Nd4j.empty(DataType.FLOAT);
                 INDArray cachePos = Nd4j.scalar(DataType.INT64, (long) posOff);
                 INDArray posOffArr = Nd4j.scalar(DataType.INT64, (long) posOff)) {

                INDArray[] denseOuts = Nd4j.exec(new org.nd4j.linalg.api.ops.impl.transforms.custom.QsaBlockIndexer(
                        qIdx, kRaw, kNorm, pastDense, causalMask, cachePos, posOffArr,
                        topK, 1, C, 0, 64, 1, 0, scale, maskFill, 10000.0f, 1e-6f));
                INDArray[] compactOuts = Nd4j.exec(new org.nd4j.linalg.api.ops.impl.transforms.custom.QsaBlockIndexer(
                        qIdx, kRaw, kNorm, pastCompact, emptyMask, cachePos, posOffArr,
                        topK, 1, C, 0, 64, 1, 1, scale, maskFill, 10000.0f, 1e-6f));
                INDArray denseMask = denseOuts[1];
                INDArray compactBlocks = compactOuts[1];
                try {
                    assertEquals(DataType.INT32, compactBlocks.dataType(), "Compact QSA output must be INT32");
                    assertArrayEquals(new long[]{B, Tq, topK}, compactBlocks.shape(), "Compact QSA shape");
                    // Verify strictly ascending indices or -2 sentinel AND block-set agreement vs dense QSA
                    int[] blkData = compactBlocks.dup('c').data().asInt();
                    float[] denseMaskData = denseMask.dup('c').data().asFloat();
                    float[] denseFromCompactData = new float[B * 1 * Tq * Tk];
                    Arrays.fill(denseFromCompactData, maskFill);
                    int totalSelected = 0;
                    int matchedSelected = 0;
                    for (int q = 0; q < Tq; q++) {
                        int first = blkData[q * topK];
                        int qPos = posOff + q;
                        int nVis = Math.min(Tk / C, (qPos + 1) / C);
                        if (nVis <= topK) {
                            assertEquals(-2, first, "Short prefix must emit -2 sentinel for Tq=" + Tq + " q=" + q);
                            for (int kv = 0; kv <= qPos && kv < Tk; kv++) {
                                denseFromCompactData[q * Tk + kv] = 0.0f;
                            }
                        } else {
                            int prev = -1;
                            for (int j = 0; j < topK; j++) {
                                int b = blkData[q * topK + j];
                                assertTrue(b > prev && b < nVis,
                                        "Compact blocks must be strictly ascending in [0, nVis): prev=" + prev + " b=" + b + " nVis=" + nVis);
                                prev = b;
                                totalSelected++;
                                if (denseMaskData[q * Tk + b * C] > -1e8f) {
                                    matchedSelected++;
                                }
                                for (int t = b * C; t < (b + 1) * C && t < Tk; t++) {
                                    denseFromCompactData[q * Tk + t] = 0.0f;
                                }
                            }
                            int tailStart = nVis * C;
                            for (int t = tailStart; t <= qPos && t < Tk; t++) {
                                denseFromCompactData[q * Tk + t] = 0.0f;
                            }
                        }
                    }
                    if (totalSelected > 0) {
                        double overlap = (double) matchedSelected / totalSelected;
                        assertTrue(overlap >= 0.95,
                                "Round 185 QSA compact vs dense block overlap too low for Tq=" + Tq
                                        + ": " + matchedSelected + "/" + totalSelected + " (" + overlap + ")");
                    }

                    // Compare DotProductAttentionV2 on BF16 KV cache using the exact same selected blocks
                    // (isolates FlashAttention compact-bitmap kernel exactness from 1-ULP BF16 MMA scorer ties).
                    try (INDArray qAttn = Nd4j.createFromArray(qAttnF).reshape('c', B, Tq, numQHeads, headDim).castTo(DataType.BFLOAT16);
                         INDArray denseMaskExact = Nd4j.createFromArray(denseFromCompactData).reshape('c', B, 1, Tq, Tk);
                         INDArray kCache1 = Nd4j.createFromArray(fullKF).reshape('c', B, Tk, numKvHeads, headDim).castTo(DataType.BFLOAT16);
                         INDArray vCache1 = Nd4j.createFromArray(fullVF).reshape('c', B, Tk, numKvHeads, headDim).castTo(DataType.BFLOAT16);
                         INDArray kCache2 = kCache1.dup('c');
                         INDArray vCache2 = vCache1.dup('c');
                         INDArray kCur = kCache1.get(org.nd4j.linalg.indexing.NDArrayIndex.all(),
                                 org.nd4j.linalg.indexing.NDArrayIndex.interval(posOff, posOff + Tq),
                                 org.nd4j.linalg.indexing.NDArrayIndex.all(),
                                 org.nd4j.linalg.indexing.NDArrayIndex.all()).dup('c');
                         INDArray vCur = vCache1.get(org.nd4j.linalg.indexing.NDArrayIndex.all(),
                                 org.nd4j.linalg.indexing.NDArrayIndex.interval(posOff, posOff + Tq),
                                 org.nd4j.linalg.indexing.NDArrayIndex.all(),
                                 org.nd4j.linalg.indexing.NDArrayIndex.all()).dup('c')) {

                        // Dense BF16 KV reference (output-only via DSP -> real CUDA fusedGQAPrefillMmaKernel / fusedGQADecodeKernel!)
                        INDArray outDenseBf16 = execDpaV2OutputOnly(
                                qAttn, vCur, kCur, kCache1, vCache1, cachePos, denseMaskExact, false, 0);
                        INDArray outCompactBf16 = execDpaV2OutputOnly(
                                qAttn, vCur, kCur, kCache2, vCache2, cachePos, compactBlocks, true, C);
                        try {
                            assertClose(outDenseBf16, outCompactBf16, 2e-2f,
                                    "Round 185 BF16 KV compact vs dense QSA Tq=" + Tq + " posOff=" + posOff);
                        } finally {
                            outDenseBf16.close();
                            outCompactBf16.close();
                        }

                        // Now INT8 row-inline KV cache parity (prefill MMA + decode!)
                        INDArray[] kqOut = Nd4j.exec(new org.nd4j.linalg.api.ops.impl.transforms.custom.KVCacheQuantize(
                                kCache1, org.nd4j.linalg.api.ops.impl.transforms.custom.KVCacheQuantize.FORMAT_INT8, true));
                        INDArray[] vqOut = Nd4j.exec(new org.nd4j.linalg.api.ops.impl.transforms.custom.KVCacheQuantize(
                                vCache1, org.nd4j.linalg.api.ops.impl.transforms.custom.KVCacheQuantize.FORMAT_INT8, true));
                        INDArray kInt8_1 = kqOut[0];
                        INDArray vInt8_1 = vqOut[0];
                        if (kqOut.length > 1 && kqOut[1] != null) kqOut[1].close();
                        if (vqOut.length > 1 && vqOut[1] != null) vqOut[1].close();
                        INDArray kInt8_2 = kInt8_1.dup('c');
                        INDArray vInt8_2 = vInt8_1.dup('c');
                        try {
                            INDArray outDenseInt8 = execDpaV2OutputOnly(
                                    qAttn, vCur, kCur, kInt8_1, vInt8_1, cachePos, denseMaskExact, false, 0);
                            INDArray outCompactInt8 = execDpaV2OutputOnly(
                                    qAttn, vCur, kCur, kInt8_2, vInt8_2, cachePos, compactBlocks, true, C);
                            try {
                                assertClose(outDenseInt8, outCompactInt8, 2e-2f,
                                        "Round 185 INT8 KV compact vs dense QSA Tq=" + Tq + " posOff=" + posOff);
                            } finally {
                                outDenseInt8.close();
                                outCompactInt8.close();
                            }
                        } finally {
                            kInt8_1.close();
                            vInt8_1.close();
                            kInt8_2.close();
                            vInt8_2.close();
                        }
                    }
                } finally {
                    for (INDArray a : denseOuts) if (a != null && !a.wasClosed()) a.close();
                    for (INDArray a : compactOuts) if (a != null && !a.wasClosed()) a.close();
                }
            }
        }

        // Also exercise Qwen4's exact D=256 WARPS=8 (Tq=256, 100.9 KB SMEM opt-in) path for BOTH BF16 KV and INT8 KV!
        final int d256 = 256, tq256 = 256, tk512 = 512, pos256 = 256, c4 = 4, k16 = 16;
        float[] q256F = new float[B * tq256 * numQHeads * d256];
        float[] k512F = new float[B * tk512 * numKvHeads * d256];
        float[] v512F = new float[B * tk512 * numKvHeads * d256];
        for (int i = 0; i < q256F.length; i++) q256F[i] = (float) ((rng.nextDouble() - 0.5) * 0.4);
        for (int i = 0; i < k512F.length; i++) {
            k512F[i] = (float) ((rng.nextDouble() - 0.5) * 0.4);
            v512F[i] = (float) ((rng.nextDouble() - 0.5) * 0.4);
        }
        int[] blocks256 = new int[B * tq256 * k16];
        float[] denseMask256 = new float[B * 1 * tq256 * tk512];
        Arrays.fill(denseMask256, maskFill);
        for (int q = 0; q < tq256; q++) {
            int qPos = pos256 + q;
            int nVis = (qPos + 1) / c4;
            int tailStart = nVis * c4;
            for (int j = 0; j < k16; j++) {
                int blk = (j * nVis) / k16;
                blocks256[q * k16 + j] = blk;
                for (int t = blk * c4; t < (blk + 1) * c4; t++) {
                    denseMask256[q * tk512 + t] = 0.0f;
                }
            }
            for (int t = tailStart; t <= qPos; t++) {
                denseMask256[q * tk512 + t] = 0.0f;
            }
        }
        try (INDArray q256 = Nd4j.createFromArray(q256F).reshape('c', B, tq256, numQHeads, d256).castTo(DataType.BFLOAT16);
             INDArray kCacheD256_1 = Nd4j.createFromArray(k512F).reshape('c', B, tk512, numKvHeads, d256).castTo(DataType.BFLOAT16);
             INDArray vCacheD256_1 = Nd4j.createFromArray(v512F).reshape('c', B, tk512, numKvHeads, d256).castTo(DataType.BFLOAT16);
             INDArray kCacheD256_2 = kCacheD256_1.dup('c');
             INDArray vCacheD256_2 = vCacheD256_1.dup('c');
             INDArray kCur256 = kCacheD256_1.get(org.nd4j.linalg.indexing.NDArrayIndex.all(),
                     org.nd4j.linalg.indexing.NDArrayIndex.interval(pos256, pos256 + tq256),
                     org.nd4j.linalg.indexing.NDArrayIndex.all(),
                     org.nd4j.linalg.indexing.NDArrayIndex.all()).dup('c');
             INDArray vCur256 = vCacheD256_1.get(org.nd4j.linalg.indexing.NDArrayIndex.all(),
                     org.nd4j.linalg.indexing.NDArrayIndex.interval(pos256, pos256 + tq256),
                     org.nd4j.linalg.indexing.NDArrayIndex.all(),
                     org.nd4j.linalg.indexing.NDArrayIndex.all()).dup('c');
             INDArray cPos256 = Nd4j.scalar(DataType.INT64, (long) pos256);
             INDArray dm256 = Nd4j.createFromArray(denseMask256).reshape('c', B, 1, tq256, tk512);
             INDArray cb256 = Nd4j.createFromArray(blocks256).reshape('c', B, tq256, k16)) {
            INDArray outDense256 = execDpaV2OutputOnly(
                    q256, vCur256, kCur256, kCacheD256_1, vCacheD256_1, cPos256, dm256, false, 0);
            INDArray outCompact256 = execDpaV2OutputOnly(
                    q256, vCur256, kCur256, kCacheD256_2, vCacheD256_2, cPos256, cb256, true, c4);
            try {
                assertClose(outDense256, outCompact256, 2e-2f, "Round 185 D=256 WARPS=8 BF16 KV compact vs dense");
            } finally {
                outDense256.close();
                outCompact256.close();
            }

            INDArray[] kq256 = Nd4j.exec(new org.nd4j.linalg.api.ops.impl.transforms.custom.KVCacheQuantize(
                    kCacheD256_1, org.nd4j.linalg.api.ops.impl.transforms.custom.KVCacheQuantize.FORMAT_INT8, true));
            INDArray[] vq256 = Nd4j.exec(new org.nd4j.linalg.api.ops.impl.transforms.custom.KVCacheQuantize(
                    vCacheD256_1, org.nd4j.linalg.api.ops.impl.transforms.custom.KVCacheQuantize.FORMAT_INT8, true));
            INDArray ki256_1 = kq256[0], vi256_1 = vq256[0];
            if (kq256.length > 1 && kq256[1] != null) kq256[1].close();
            if (vq256.length > 1 && vq256[1] != null) vq256[1].close();
            INDArray ki256_2 = ki256_1.dup('c'), vi256_2 = vi256_1.dup('c');
            try {
                INDArray outDenseI256 = execDpaV2OutputOnly(
                        q256, vCur256, kCur256, ki256_1, vi256_1, cPos256, dm256, false, 0);
                INDArray outCompactI256 = execDpaV2OutputOnly(
                        q256, vCur256, kCur256, ki256_2, vi256_2, cPos256, cb256, true, c4);
                try {
                    assertClose(outDenseI256, outCompactI256, 2e-2f, "Round 185 D=256 WARPS=8 INT8 KV compact vs dense");
                } finally {
                    outDenseI256.close();
                    outCompactI256.close();
                }
            } finally {
                ki256_1.close(); vi256_1.close(); ki256_2.close(); vi256_2.close();
            }
        }
    }

    @Test
    @DisplayName("Round 186: ggmlQMatMulQ8_0WarpKernel SMEM-act + double-buffered weight parity for N=256 & N=4096 (BM=1,2,4,8,9)")
    void testRound186Q8_0WarpKernelBm8Parity() {
        final int K = 2048;
        final int numBlocks = K / 32;
        final float scale = 1.0f / 128.0f;
        final short scaleHalf = 0x2000;
        // Test BOTH N=256 (SplitK path) and N=4096 (>2048, exercises ggmlQMatMulQ8_0WarpKernel BM=1..8!)
        for (int N : new int[]{256, 4096}) {
            java.util.Random rng = new java.util.Random(186L + N);
            byte[] q8Bytes = new byte[N * numBlocks * 34];
            float[] wF32 = new float[N * K];
            for (int n = 0; n < N; n++) {
                for (int b = 0; b < numBlocks; b++) {
                    int off = (n * numBlocks + b) * 34;
                    q8Bytes[off] = (byte) (scaleHalf & 0xFF);
                    q8Bytes[off + 1] = (byte) ((scaleHalf >>> 8) & 0xFF);
                    for (int i = 0; i < 32; i++) {
                        byte qv = (byte) (rng.nextInt(121) - 60);
                        q8Bytes[off + 2 + i] = qv;
                        wF32[n * K + b * 32 + i] = qv * scale;
                    }
                }
            }

            try (INDArray wQ8 = Nd4j.create(DataType.INT8, q8Bytes.length);
                 INDArray wDequant = Nd4j.createFromArray(wF32).reshape('c', N, K)) {
                wQ8.data().asNio().put(q8Bytes);
                Nd4j.getAffinityManager().tagLocation(wQ8, org.nd4j.linalg.api.concurrency.AffinityManager.Location.HOST);
                int[] ms = new int[]{1, 2, 4, 8, 9};
                for (int M : ms) {
                    float[] xF32 = new float[M * K];
                    for (int i = 0; i < xF32.length; i++) xF32[i] = (float) ((rng.nextDouble() - 0.5) * 0.6);
                    try (INDArray xBf16 = Nd4j.createFromArray(xF32).reshape('c', M, K).castTo(DataType.BFLOAT16);
                         INDArray xF32Cast = xBf16.castTo(DataType.FLOAT);
                         INDArray ref = xF32Cast.mmul(wDequant.transpose())) {
                        org.nd4j.linalg.api.ops.impl.transforms.custom.GgmlQMatMul q8Op =
                                new org.nd4j.linalg.api.ops.impl.transforms.custom.GgmlQMatMul();
                        q8Op.addInputArgument(xBf16, wQ8);
                        q8Op.addIArgument(
                                org.nd4j.linalg.api.ops.impl.transforms.custom.GgmlQMatMul.GGML_QUANT_Q8_0,
                                N, K,
                                org.nd4j.linalg.api.ops.impl.transforms.custom.GGMLDequantize.outputCode(DataType.BFLOAT16));
                        INDArray act = Nd4j.exec(q8Op)[0];
                        try {
                            assertClose(ref, act, 4e-2f, "Round 186 Q8_0 BF16 parity N=" + N + " M=" + M);
                            // Tight BM=8 vs BM=1 exactness check on row 0 and last row (prevents greedy argmax drift!)
                            if (M == 8 && N == 4096) {
                                for (int rowIdx : new int[]{0, 3, 7}) {
                                    try (INDArray xRow = xBf16.getRow(rowIdx, true).dup('c')) {
                                        org.nd4j.linalg.api.ops.impl.transforms.custom.GgmlQMatMul op1 =
                                                new org.nd4j.linalg.api.ops.impl.transforms.custom.GgmlQMatMul();
                                        op1.addInputArgument(xRow, wQ8);
                                        op1.addIArgument(
                                                org.nd4j.linalg.api.ops.impl.transforms.custom.GgmlQMatMul.GGML_QUANT_Q8_0,
                                                N, K,
                                                org.nd4j.linalg.api.ops.impl.transforms.custom.GGMLDequantize.outputCode(DataType.BFLOAT16));
                                        INDArray act1 = Nd4j.exec(op1)[0];
                                        try (INDArray act8Row = act.getRow(rowIdx, true).dup('c')) {
                                            assertClose(act1, act8Row, 1e-5f,
                                                    "Round 186 Q8_0 BM=8 vs BM=1 bit-exact parity N=4096 row=" + rowIdx);
                                        } finally {
                                            act1.close();
                                        }
                                    }
                                }
                            }
                        } finally {
                            act.close();
                        }
                    }
                }
            }
        }
    }

    @Test
    @DisplayName("Round 185b: MultiQ MMA compact QSA sparse decode parity (seqQ=1,4,8, D=256, dense + sparse + boundary straddle)")
    void testRound185bMultiQMmaCompactSparseParity() {
        final int B = 1, numQHeads = 16, numKvHeads = 2, D = 256, seqKV = 512, C = 32, topK = 4;
        final double scale = 1.0 / Math.sqrt(D);
        java.util.Random rng = new java.util.Random(1852L);
        float[] kCacheArr = new float[B * seqKV * numKvHeads * D];
        float[] vCacheArr = new float[B * seqKV * numKvHeads * D];
        for (int i = 0; i < kCacheArr.length; i++) {
            kCacheArr[i] = (float) ((rng.nextDouble() - 0.5) * 0.4);
            vCacheArr[i] = (float) ((rng.nextDouble() - 0.5) * 0.4);
        }

        // Test 3 regimes:
        //   pos=96  (all dense -2),
        //   pos=320 (all sparse topK=4 blocks out of 10),
        //   pos=126 (seqQ=8 straddles block boundary: q=0..1 have 4 blocks => dense -2, q=2..7 have 4 complete blocks + tail or 5 blocks => sparse!)
        int[][] configs = new int[][]{
                {1, 96}, {4, 96}, {8, 96},
                {1, 320}, {4, 320}, {8, 320},
                {8, 126}
        };
        for (int[] cfg : configs) {
            final int seqQ = cfg[0];
            final int cachePosVal = cfg[1];
            float[] qArr = new float[B * seqQ * numQHeads * D];
            float[] kCurArr = new float[B * seqQ * numKvHeads * D];
            float[] vCurArr = new float[B * seqQ * numKvHeads * D];
            for (int i = 0; i < qArr.length; i++) qArr[i] = (float) ((rng.nextDouble() - 0.5) * 0.5);
            for (int i = 0; i < kCurArr.length; i++) {
                kCurArr[i] = (float) ((rng.nextDouble() - 0.5) * 0.4);
                vCurArr[i] = (float) ((rng.nextDouble() - 0.5) * 0.4);
            }

            // Build exact compact INT32 [B, seqQ, topK] + matching dense FLOAT32 [B, 1, seqQ, seqKV] reference mask
            int[] compactIdx = new int[B * seqQ * topK];
            float[] denseMask = new float[B * seqQ * seqKV];
            java.util.Arrays.fill(denseMask, -1e9f);
            for (int q = 0; q < seqQ; q++) {
                int qPos = cachePosVal + q;
                int tailBlk = (qPos + 1) / C;
                int tailStart = tailBlk * C;
                if (tailBlk <= topK) {
                    compactIdx[q * topK] = -2;
                    for (int k = 1; k < topK; k++) compactIdx[q * topK + k] = -1;
                    for (int t = 0; t <= qPos; t++) denseMask[q * seqKV + t] = 0.0f;
                } else {
                    // Pick topK distinct ascending blocks < tailBlk (varying slightly per q)
                    int[] picked = new int[topK];
                    picked[0] = 0;
                    picked[1] = Math.min(tailBlk - 1, 1 + (q % 2));
                    picked[2] = Math.min(tailBlk - 1, tailBlk / 2);
                    picked[3] = tailBlk - 1;
                    java.util.Arrays.sort(picked);
                    // Deduplicate into strictly ascending list padded with -1
                    int write = 0;
                    for (int k = 0; k < topK; k++) {
                        if (write == 0 || picked[k] != compactIdx[q * topK + write - 1]) {
                            compactIdx[q * topK + write++] = picked[k];
                        }
                    }
                    while (write < topK) compactIdx[q * topK + write++] = -1;
                    for (int k = 0; k < topK; k++) {
                        int blk = compactIdx[q * topK + k];
                        if (blk >= 0) {
                            for (int t = blk * C; t < (blk + 1) * C && t <= qPos; t++) {
                                denseMask[q * seqKV + t] = 0.0f;
                            }
                        }
                    }
                    for (int t = tailStart; t <= qPos; t++) denseMask[q * seqKV + t] = 0.0f;
                }
            }

            try (INDArray q = Nd4j.createFromArray(qArr).reshape('c', B, seqQ, numQHeads, D).castTo(DataType.BFLOAT16);
                 INDArray kCur = Nd4j.createFromArray(kCurArr).reshape('c', B, seqQ, numKvHeads, D).castTo(DataType.BFLOAT16);
                 INDArray vCur = Nd4j.createFromArray(vCurArr).reshape('c', B, seqQ, numKvHeads, D).castTo(DataType.BFLOAT16);
                 INDArray kCacheCompact = Nd4j.createFromArray(kCacheArr).reshape('c', B, seqKV, numKvHeads, D).castTo(DataType.BFLOAT16);
                 INDArray vCacheCompact = Nd4j.createFromArray(vCacheArr).reshape('c', B, seqKV, numKvHeads, D).castTo(DataType.BFLOAT16);
                 INDArray kCacheDense = kCacheCompact.dup('c');
                 INDArray vCacheDense = vCacheCompact.dup('c');
                 INDArray cachePos = Nd4j.scalar(DataType.INT64, (long) cachePosVal);
                 INDArray emptyMask = Nd4j.empty(DataType.FLOAT);
                 INDArray spIdx = Nd4j.createFromArray(compactIdx).reshape('c', B, seqQ, topK);
                 INDArray dMask = Nd4j.createFromArray(denseMask).reshape('c', B, 1, seqQ, seqKV)) {

                // Run dense reference (output-only DSP graph -> CUDA fusedGQADecodeCuda)
                INDArray refOut = execDpaV2OutputOnly(q, vCur, kCur, kCacheDense, vCacheDense, cachePos, dMask, true, 0);

                // Run compact QSA MultiQ MMA path (output-only DSP graph -> CUDA fusedGQADecodeMultiQMmaSplitKernel)
                INDArray spOut = execDpaV2OutputOnly(q, vCur, kCur, kCacheCompact, vCacheCompact, cachePos, spIdx, true, C);
                try {
                    assertClose(refOut, spOut, 3e-2f,
                            "Round 185b MultiQ MMA compact sparse parity seqQ=" + seqQ + " pos=" + cachePosVal);
                    // Also verify direct Nd4j.exec (with scores/logits -> CUDA runHostRows host-position copy)
                    if (seqQ == 8 && cachePosVal == 320) {
                        try (INDArray kCacheScores = Nd4j.createFromArray(kCacheArr).reshape('c', B, seqKV, numKvHeads, D).castTo(DataType.BFLOAT16);
                             INDArray vCacheScores = Nd4j.createFromArray(vCacheArr).reshape('c', B, seqKV, numKvHeads, D).castTo(DataType.BFLOAT16)) {
                            org.nd4j.linalg.api.ops.DynamicCustomOp spScoresOp = org.nd4j.linalg.api.ops.DynamicCustomOp.builder("dot_product_attention_v2")
                                    .addInputs(q, vCur, kCur, emptyMask, emptyMask, kCacheScores, vCacheScores, cachePos, spIdx)
                                    .addFloatingPointArguments(scale, 0.0)
                                    .addBooleanArguments(false, false, true)
                                    .addIntegerArguments(0, 0, 0, C)
                                    .build();
                            INDArray[] spScoresOuts = Nd4j.exec(spScoresOp);
                            try {
                                assertClose(refOut, spScoresOuts[0], 3e-2f,
                                        "Round 185b compact sparse with-scores host fallback parity seqQ=8 pos=320");
                            } finally {
                                for (INDArray a : spScoresOuts) {
                                    if (a != null) a.close();
                                }
                            }
                        }
                    }
                } finally {
                    refOut.close();
                    spOut.close();
                }
            }
        }
    }
}
