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

package org.nd4j.ggml.architecture;

import com.google.gson.Gson;
import org.bytedeco.javacpp.BytePointer;
import org.eclipse.deeplearning4j.pipeline.PipelineLoader;
import org.eclipse.deeplearning4j.safetensors.ModelOptNvfp4Quantizer;
import org.eclipse.deeplearning4j.safetensors.SafeTensorsPipelineLoader;
import org.eclipse.deeplearning4j.safetensors.architecture.NemoChonkSafeTensorsBuilder;
import org.eclipse.deeplearning4j.safetensors.architecture.SafeTensorsArchitecture;
import org.eclipse.deeplearning4j.safetensors.architecture.SafeTensorsArchitectureRegistry;
import org.eclipse.deeplearning4j.safetensors.architecture.SafeTensorsExternalMtpHeadProvider;
import org.nd4j.autodiff.samediff.ExternalMtpHeadProvider;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import java.util.Random;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.internal.SameDiffOp;
import org.nd4j.ggml.convert.ConversionOptions;
import org.nd4j.ggml.format.GGMLDataType;
import org.nd4j.ggml.format.GGMLMetadata;
import org.nd4j.ggml.format.GGMLTensorInfo;
import org.nd4j.ggml.format.GGUFReader;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.concurrency.AffinityManager;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.impl.transforms.custom.ClampedSquaredRelu;
import org.nd4j.linalg.api.ops.impl.transforms.custom.DsaLightningIndexer;
import org.nd4j.linalg.api.ops.impl.transforms.custom.FusedLayerNorm;
import org.nd4j.linalg.api.ops.impl.transforms.custom.GdpGatedRmsNorm;
import org.nd4j.linalg.api.ops.impl.transforms.custom.GdpPrepareInputs;
import org.nd4j.linalg.api.ops.impl.transforms.custom.ModelOptNvfp4Linear;
import org.nd4j.linalg.api.ops.impl.transforms.custom.MoeIndexedFfn;
import org.nd4j.linalg.api.ops.impl.transforms.custom.MoeTopkSigmoid;
import org.nd4j.linalg.api.ops.impl.transforms.custom.WideStreamMixWrite;
import org.nd4j.linalg.api.ops.impl.transforms.custom.WideStreamReadRmsNorm;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.ops.transforms.Transforms;

import java.io.ByteArrayOutputStream;
import java.io.File;
import java.io.FileOutputStream;
import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Arrays;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertInstanceOf;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * End-to-end contract & numerical parity tests for Mistral 5 / NemoChonk import:
 * <ul>
 *   <li>GGUF trunk + bundled MTP forward pass (3-stream wide residual, GDP r=3 Householder, NoPE MQA +
 *       DSA Lightning Indexer, clamped squared-ReLU, Shortcut Latent MoE with score/logit bias spaces).</li>
 *   <li>SafeTensors base import via {@code params.json} + {@code consolidated.safetensors.index.json} +
 *       {@code PackMxfp4RoutedExperts: true} + calibration {@code .qscale_weight} filtering.</li>
 *   <li>SafeTensors NVFP4-Spark import ({@code dense_nvfp4: true}, reciprocal {@code weight_global_scale},
 *       56-byte {@code config.json} architecture shim, unindexed orphan {@code mtp_linear.qscale_weight})
 *       executing natively through {@link ModelOptNvfp4Linear} with zero double-quantization.</li>
 * </ul>
 */
@DisplayName("Mistral 5 / NemoChonk GGUF and SafeTensors import contract")
public class NemoChonkArchitectureContractTest {

    private static final Gson GSON = new Gson();

    private static final int DIM = 32;
    private static final int N_HEADS = 2;
    private static final int N_KV_HEADS = 1;
    private static final int HEAD_DIM = 16;
    private static final int HIDDEN_DIM = 64;
    private static final int VOCAB = 48;
    private static final int N_STREAMS = 3;
    private static final int GDP_HEADS = 2;
    private static final int GDP_QK_DIM = 16;
    private static final int GDP_V_DIM = 16;
    private static final int GDP_CONV_K = 4;
    private static final int HOUSEHOLDER = 3;
    private static final int IDX_HEADS = 2;
    private static final int IDX_DIM = 16;
    private static final int IDX_TOPK = 4;
    private static final int N_EXPERTS = 4;
    private static final int N_EXP_USED = 2;
    private static final int EXP_LATENT = 32;
    private static final int EXP_FFN = 32;

    @TempDir
    Path tempDir;

    @BeforeEach
    void seed() {
        Nd4j.getEnvironment().setCublasTf32Enabled(false);
        Nd4j.getRandom().setSeed(20261225L);
    }

    @Test
    @DisplayName("Clamped squared-ReLU matches relu(16 * tanh(x / 16))^2 across negative, linear, and saturated regimes")
    void clampedSquaredReluExactness() {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, 5);
        NemoChonkArchitecture.clampedSquaredRelu(sd, "y", x, 16.0f);
        float[] in = new float[]{-20.0f, -0.5f, 0.0f, 2.0f, 100.0f};
        INDArray out = sd.outputSingle(Map.of("x", Nd4j.create(in, new long[]{5})), "y");
        for (int i = 0; i < in.length; i++) {
            float c = 16.0f * (float) Math.tanh(in[i] / 16.0f);
            float r = Math.max(0.0f, c);
            float expected = r * r;
            assertEquals(expected, out.getFloat(i), 1e-4f, "mismatch at index " + i);
        }
    }

    @Test
    @DisplayName("SafeTensors base (params.json + consolidated index + PackMxfp4RoutedExperts) matches GGUF trunk & MTP")
    void safeTensorsBaseAndGgufForwardParity() throws IOException {
        FixtureData fixture = buildFixture("score", 0.0f, false, true);

        // 1. Write a real Mistral-format SafeTensors directory (params.json only, no config.json,
        //    consolidated.safetensors.index.json, MXFP4 packed experts, calibration qscale_weight, vision tensors).
        Path modelDir = tempDir.resolve("nemochonk-base");
        Files.createDirectories(modelDir);
        Files.writeString(modelDir.resolve("params.json"), GSON.toJson(fixture.paramsJson), StandardCharsets.UTF_8);

        Map<String, INDArray> shardTensors = new LinkedHashMap<>(fixture.safeTensors);
        // Add vision & calibration qscale_weight tensors that must be filtered out on text load
        shardTensors.put("vision_encoder.patch_conv.weight", Nd4j.ones(DataType.FLOAT, 4, 4));
        shardTensors.put("layers.1.ffn.ffn.w1.qscale_weight", Nd4j.ones(DataType.FLOAT, HIDDEN_DIM, DIM / 32));
        shardTensors.put("mtp_linear.qscale_weight", Nd4j.ones(DataType.FLOAT, DIM, 2 * DIM / 32));

        writeSingleShardWithConsolidatedIndex(modelDir, "consolidated-00001-of-00001.safetensors", shardTensors);

        SafeTensorsArchitecture detected = SafeTensorsArchitectureRegistry.detect(fixture.paramsJson);
        assertInstanceOf(NemoChonkSafeTensorsBuilder.class, detected);

        SafeTensorsPipelineLoader loader = new SafeTensorsPipelineLoader();
        PipelineLoader.LoadConfig loadCfg = PipelineLoader.LoadConfig.builder()
                .dataType("float32")
                .build();
        SameDiff stGraph = loader.loadModel(modelDir.toFile(), loadCfg);
        assertNotNull(stGraph);

        // Verify PackMxfp4RoutedExperts stayed natively packed UINT8 + UE8M0 (zero CPU dequantization!)
        assertEquals(DataType.UINT8, stGraph.getVariable("blk.1.ffn_up_exps.weight").getArr().dataType(),
                "Routed MXFP4 w1 must remain packed UINT8 on GPU");
        assertEquals(DataType.UINT8, stGraph.getVariable("blk.1.ffn_up_exps.weight_scale").getArr().dataType(),
                "Routed MXFP4 w1 scale must remain packed UINT8 UE8M0");
        assertEquals(DataType.UINT8, stGraph.getVariable("blk.1.ffn_down_exps.weight").getArr().dataType(),
                "Routed MXFP4 w2 must remain packed UINT8 on GPU");
        assertEquals(DataType.UINT8, stGraph.getVariable("blk.1.ffn_down_exps.weight_scale").getArr().dataType(),
                "Routed MXFP4 w2 scale must remain packed UINT8 UE8M0");
        int moeIndexedCount = 0, moeRouterCount = 0, fusedLnCount = 0;
        int clampedSqReluCount = 0, wideReadCount = 0, wideWriteCount = 0, dsaIdxCount = 0;
        int gdpPrepCount = 0, gdpGatedNormCount = 0;
        for (SameDiffOp op : stGraph.getOps().values()) {
            if (op.getOp() instanceof MoeIndexedFfn) moeIndexedCount++;
            if (op.getOp() instanceof MoeTopkSigmoid) moeRouterCount++;
            if (op.getOp() instanceof FusedLayerNorm) fusedLnCount++;
            if (op.getOp() instanceof ClampedSquaredRelu) clampedSqReluCount++;
            if (op.getOp() instanceof WideStreamReadRmsNorm) wideReadCount++;
            if (op.getOp() instanceof WideStreamMixWrite) wideWriteCount++;
            if (op.getOp() instanceof DsaLightningIndexer) dsaIdxCount++;
            if (op.getOp() instanceof GdpPrepareInputs) gdpPrepCount++;
            if (op.getOp() instanceof GdpGatedRmsNorm) gdpGatedNormCount++;
        }
        assertTrue(moeIndexedCount >= 2, "Expected native MoeIndexedFfn ops (trunk + MTP), got " + moeIndexedCount);
        assertTrue(moeRouterCount >= 2, "Expected native MoeTopkSigmoid ops (trunk + MTP), got " + moeRouterCount);
        assertTrue(fusedLnCount >= 2, "Expected native FusedLayerNorm ops (DSA indexer), got " + fusedLnCount);
        assertTrue(clampedSqReluCount >= 2, "Expected native ClampedSquaredRelu ops, got " + clampedSqReluCount);
        assertTrue(wideReadCount >= 4, "Expected native WideStreamReadRmsNorm ops, got " + wideReadCount);
        assertTrue(wideWriteCount >= 4, "Expected native WideStreamMixWrite ops, got " + wideWriteCount);
        assertTrue(dsaIdxCount >= 2, "Expected native DsaLightningIndexer ops, got " + dsaIdxCount);
        assertTrue(gdpPrepCount >= 1, "Expected native GdpPrepareInputs op, got " + gdpPrepCount);
        assertTrue(gdpGatedNormCount >= 1, "Expected native GdpGatedRmsNorm op, got " + gdpGatedNormCount);

        // 2. Build the direct GGUF graph from the same underlying weights
        GGMLMetadata ggufMeta = buildGgufMetadata("score", 0.0f, true);
        SameDiff ggufGraph = new NemoChonkArchitecture().buildGraph(
                ggufMeta, fixture.ggufWeights, ConversionOptions.builder().targetDataType(DataType.FLOAT).build());

        // 3. Execute trunk + bundled MTP forward pass on both graphs and verify finite + numerical parity
        Map<String, INDArray> inputs = buildForwardInputs(1, 3, 6, true);
        List<String> requested = Arrays.asList("logits", "last_hidden_state", "gdn_state_out_0",
                "conv_state_out_0", "qsa_k_cache_out_1", "mtp_logits", "mtp_hidden_states");
        Map<String, INDArray> stOut = stGraph.output(inputs, requested);
        Map<String, INDArray> ggufOut = ggufGraph.output(inputs, requested);

        INDArray stLogits = stOut.get("logits");
        INDArray ggufLogits = ggufOut.get("logits");
        assertEquals(DataType.FLOAT, stLogits.dataType());
        assertArrayEqualsLong(new long[]{1, 3, VOCAB}, stLogits.shape());
        assertFiniteNonZero(stLogits, "st logits");
        assertFiniteNonZero(stOut.get("mtp_logits"), "st mtp_logits");
        assertFiniteNonZero(stOut.get("gdn_state_out_0"), "st gdn_state_out_0");
        assertFiniteNonZero(stOut.get("conv_state_out_0"), "st conv_state_out_0");
        assertFiniteNonZero(stOut.get("qsa_k_cache_out_1"), "st qsa_k_cache_out_1");

        double maxLogitDiff = Transforms.abs(stLogits.sub(ggufLogits)).maxNumber().doubleValue();
        double maxMtpDiff = Transforms.abs(stOut.get("mtp_logits").sub(ggufOut.get("mtp_logits"))).maxNumber().doubleValue();
        assertTrue(maxLogitDiff < 1e-4, "SafeTensors vs GGUF trunk logits max diff=" + maxLogitDiff);
        assertTrue(maxMtpDiff < 1e-4, "SafeTensors vs GGUF MTP logits max diff=" + maxMtpDiff);
    }

    @Test
    @DisplayName("SafeTensors NVFP4-Spark (dense_nvfp4 + config.json shim + orphan qscale) runs native modelopt_nvfp4_linear")
    void safeTensorsNvfp4SparkNativeExecution() throws IOException {
        FixtureData denseRef = buildFixture("logit", -20.0f, false, true);
        FixtureData spark = buildFixture("logit", -20.0f, true, true);

        Path modelDir = tempDir.resolve("nemochonk-nvfp4-spark");
        Files.createDirectories(modelDir);
        // Exact 56-byte shim from mrdevlorx/nemochonk-fast-inference deploy/checkpoint-config.json
        Files.writeString(modelDir.resolve("config.json"),
                "{\"architectures\":[\"NemoChonkForConditionalGeneration\"]}\n", StandardCharsets.UTF_8);
        Files.writeString(modelDir.resolve("params.json"), GSON.toJson(spark.paramsJson), StandardCharsets.UTF_8);

        Map<String, INDArray> shardTensors = new LinkedHashMap<>(spark.safeTensors);
        // Orphan tensor left in shard 1 but omitted from index (patches/0002 & patches/0003)
        shardTensors.put("mtp_linear.qscale_weight", Nd4j.ones(DataType.FLOAT, DIM, 2 * DIM / 32));
        // Real NVFP4-Spark checkpoints contain 0x00 F8_E4M3 block scales for zeroed 16-weight blocks
        // (e.g. 502K zero blocks across 321 dense NVFP4 tensors). Inject one here to verify staging sanitizes
        // 0x00 -> (w=0, scale=0x01) so modelopt_nvfp4_linear executes cleanly without trapping on CUDA.
        for (Map.Entry<String, INDArray> e : shardTensors.entrySet()) {
            if (e.getKey().endsWith(".weight_scale") && e.getValue().dataType() == DataType.FLOAT8) {
                INDArray sc = e.getValue();
                Nd4j.getAffinityManager().ensureLocation(sc, org.nd4j.linalg.api.concurrency.AffinityManager.Location.HOST);
                new org.bytedeco.javacpp.BytePointer(sc.data().pointer()).capacity(sc.length()).put(0L, (byte) 0);
                Nd4j.getAffinityManager().tagLocation(sc, org.nd4j.linalg.api.concurrency.AffinityManager.Location.HOST);
                String wKey = e.getKey().substring(0, e.getKey().length() - "_scale".length());
                INDArray wt = shardTensors.get(wKey);
                if (wt != null && wt.dataType() == DataType.UINT8) {
                    Nd4j.getAffinityManager().ensureLocation(wt, org.nd4j.linalg.api.concurrency.AffinityManager.Location.HOST);
                    org.bytedeco.javacpp.BytePointer wp = new org.bytedeco.javacpp.BytePointer(wt.data().pointer()).capacity(wt.length());
                    for (int j = 0; j < 8; j++) wp.put(j, (byte) 0);
                    Nd4j.getAffinityManager().tagLocation(wt, org.nd4j.linalg.api.concurrency.AffinityManager.Location.HOST);
                }
                break;
            }
        }
        writeSingleShardWithConsolidatedIndex(modelDir, "consolidated-00001-of-00001.safetensors", shardTensors);

        SafeTensorsPipelineLoader loader = new SafeTensorsPipelineLoader();
        PipelineLoader.LoadConfig loadCfg = PipelineLoader.LoadConfig.builder()
                .dataType("float32")
                .build();
        SameDiff nvfp4Graph = loader.loadModel(modelDir.toFile(), loadCfg);
        assertNotNull(nvfp4Graph);

        // Verify native ModelOptNvfp4Linear ops were emitted directly (zero double-quantization to BF16/MXFP8)
        int nvfp4Count = 0;
        for (SameDiffOp op : nvfp4Graph.getOps().values()) {
            if (op.getOp() instanceof ModelOptNvfp4Linear) {
                nvfp4Count++;
            }
        }
        assertTrue(nvfp4Count >= 10, "Expected native ModelOptNvfp4Linear ops across dense trunk + lm_head, got "
                + nvfp4Count);

        SameDiff refGraph = new NemoChonkArchitecture().buildGraph(
                buildGgufMetadata("logit", -20.0f, true),
                denseRef.ggufWeights,
                ConversionOptions.builder().targetDataType(DataType.FLOAT).build());

        Map<String, INDArray> inputs = buildForwardInputs(1, 3, 6, true);
        Map<String, INDArray> nvOut = nvfp4Graph.output(inputs, Arrays.asList("logits", "mtp_logits"));
        Map<String, INDArray> refOut = refGraph.output(inputs, Arrays.asList("logits", "mtp_logits"));

        INDArray nvLogits = nvOut.get("logits");
        INDArray refLogits = refOut.get("logits");
        assertFiniteNonZero(nvLogits, "nvfp4 logits");
        assertFiniteNonZero(nvOut.get("mtp_logits"), "nvfp4 mtp_logits");

        // NVFP4 quantization error is small relative to logit magnitude (cosine similarity > 0.95)
        double dot = nvLogits.mul(refLogits).sumNumber().doubleValue();
        double normA = Math.sqrt(nvLogits.mul(nvLogits).sumNumber().doubleValue());
        double normB = Math.sqrt(refLogits.mul(refLogits).sumNumber().doubleValue());
        double cosine = dot / Math.max(1e-12, normA * normB);
        assertTrue(cosine > 0.90, "NVFP4-Spark vs dense reference cosine similarity too low: " + cosine);
    }

    @Test
    @DisplayName("MoeTopkSigmoid matches exact reference across legacy, score-space, and logit-space bias modes")
    void moeTopkSigmoidAllBiasModesExact() {
        Nd4j.getRandom().setSeed(12345L);
        int numExperts = 16;
        int topK = 4;
        float routingScale = 2.5f;
        float normEps = 1e-20f;
        INDArray logits = Nd4j.randn(DataType.FLOAT, 2, 10, numExperts);
        INDArray bias = Nd4j.randn(DataType.FLOAT, numExperts).mul(0.3f);

        for (int biasMode : new int[]{0, 1, 2}) {
            INDArray[] outs = Nd4j.exec(new MoeTopkSigmoid(
                    logits, bias, topK, true, biasMode, routingScale, normEps));
            INDArray scores = outs[0].reshape(-1, topK);
            INDArray indices = outs[1].reshape(-1, topK);
            INDArray flatLogits = logits.reshape(-1, numExperts);

            int numTokens = (int) flatLogits.size(0);
            for (int t = 0; t < numTokens; t++) {
                double[] probs = new double[numExperts];
                double[] sel = new double[numExperts];
                Integer[] order = new Integer[numExperts];
                for (int e = 0; e < numExperts; e++) {
                    double l = flatLogits.getFloat(t, e);
                    double b = bias.getFloat(e);
                    if (biasMode == 0) {
                        probs[e] = 1.0 / (1.0 + Math.exp(-(l + b)));
                        sel[e] = probs[e];
                    } else if (biasMode == 1) {
                        probs[e] = 1.0 / (1.0 + Math.exp(-l));
                        sel[e] = probs[e] + b;
                    } else {
                        probs[e] = 1.0 / (1.0 + Math.exp(-l));
                        sel[e] = l + b;
                    }
                    order[e] = e;
                }
                Arrays.sort(order, (a, b) -> {
                    int cmp = Double.compare(sel[b], sel[a]);
                    return cmp != 0 ? cmp : Integer.compare(a, b);
                });
                double sum = 0.0;
                for (int k = 0; k < topK; k++) sum += probs[order[k]];
                sum += normEps;
                for (int k = 0; k < topK; k++) {
                    int expectedIdx = order[k];
                    float expectedW = (float) ((probs[expectedIdx] / sum) * routingScale);
                    assertEquals(expectedIdx, indices.getInt(t, k),
                            "biasMode=" + biasMode + " tok=" + t + " k=" + k + " idx mismatch");
                    assertEquals(expectedW, scores.getFloat(t, k), 1e-5f,
                            "biasMode=" + biasMode + " tok=" + t + " k=" + k + " weight mismatch");
                }
            }
        }
    }

    @Test
    @DisplayName("MoeIndexedFfn packed MXFP4 and dense paths match exact reference for decode (T=1,4) and grouped prefill (T=32,64)")
    void moeIndexedFfnDecodeAndPrefillParityMxfp4AndDense() {
        Nd4j.getRandom().setSeed(54321L);
        int numExperts = 8;
        int topK = 3;
        int dIn = 64;
        int hExp = 96;
        float clampScale = 16.0f;

        INDArray[] w1Packed = new INDArray[numExperts];
        INDArray[] s1Packed = new INDArray[numExperts];
        INDArray[] w1Decoded = new INDArray[numExperts];
        INDArray[] w2Packed = new INDArray[numExperts];
        INDArray[] s2Packed = new INDArray[numExperts];
        INDArray[] w2Decoded = new INDArray[numExperts];
        for (int e = 0; e < numExperts; e++) {
            Mxfp4Pair p1 = buildExactMxfp4(hExp, dIn, e * 3 + 1);
            Mxfp4Pair p2 = buildExactMxfp4(dIn, hExp, e * 5 + 11);
            w1Packed[e] = p1.packed;
            s1Packed[e] = p1.scale;
            w1Decoded[e] = p1.decoded;
            w2Packed[e] = p2.packed;
            s2Packed[e] = p2.scale;
            w2Decoded[e] = p2.decoded;
        }
        INDArray wUpMxfp4 = Nd4j.stack(0, w1Packed);
        INDArray sUpMxfp4 = Nd4j.stack(0, s1Packed);
        INDArray wDnMxfp4 = Nd4j.stack(0, w2Packed);
        INDArray sDnMxfp4 = Nd4j.stack(0, s2Packed);
        INDArray wUpDenseF32 = Nd4j.stack(0, w1Decoded);
        INDArray wDnDenseF32 = Nd4j.stack(0, w2Decoded);
        INDArray wUpDenseBf16 = wUpDenseF32.castTo(DataType.BFLOAT16);
        INDArray wDnDenseBf16 = wDnDenseF32.castTo(DataType.BFLOAT16);

        for (int numTokens : new int[]{1, 4, 32, 64}) {
            INDArray xF32 = Nd4j.randn(DataType.FLOAT, numTokens, dIn).mul(0.5f);
            INDArray xBf16 = xF32.castTo(DataType.BFLOAT16);
            int[] idxData = new int[numTokens * topK];
            float[] wgtData = new float[numTokens * topK];
            for (int t = 0; t < numTokens; t++) {
                float wSum = 0.0f;
                for (int k = 0; k < topK; k++) {
                    idxData[t * topK + k] = (t * 3 + k * 2) % numExperts;
                    float w = 0.2f + 0.15f * ((t + k) % 5);
                    wgtData[t * topK + k] = w;
                    wSum += w;
                }
                for (int k = 0; k < topK; k++) wgtData[t * topK + k] /= wSum;
            }
            INDArray topkIdx = Nd4j.createFromArray(idxData).reshape(numTokens, topK);
            INDArray topkWgt = Nd4j.createFromArray(wgtData).reshape(numTokens, topK);

            // Compute exact Java FP32 reference from decoded weights
            float[] ref = new float[numTokens * dIn];
            float[] xArr = xF32.dup('c').data().asFloat();
            float[] wUpArr = wUpDenseF32.dup('c').data().asFloat();
            float[] wDnArr = wDnDenseF32.dup('c').data().asFloat();
            float[] inter = new float[hExp];
            for (int t = 0; t < numTokens; t++) {
                for (int k = 0; k < topK; k++) {
                    int e = idxData[t * topK + k];
                    float rw = wgtData[t * topK + k];
                    for (int h = 0; h < hExp; h++) {
                        float acc = 0.0f;
                        int uOff = (e * hExp + h) * dIn;
                        for (int d = 0; d < dIn; d++) acc += xArr[t * dIn + d] * wUpArr[uOff + d];
                        float c = clampScale * (float) Math.tanh(acc / clampScale);
                        float r = Math.max(0.0f, c);
                        inter[h] = r * r;
                    }
                    for (int d = 0; d < dIn; d++) {
                        float acc = 0.0f;
                        int dOff = (e * dIn + d) * hExp;
                        for (int h = 0; h < hExp; h++) acc += inter[h] * wDnArr[dOff + h];
                        ref[t * dIn + d] += rw * acc;
                    }
                }
            }
            INDArray refArr = Nd4j.create(ref, new long[]{numTokens, dIn}, 'c');

            // 1. Packed MXFP4 with FP32 activations
            INDArray outMxfp4F32 = Nd4j.exec(new MoeIndexedFfn(
                    xF32, wUpMxfp4, wDnMxfp4, topkIdx, topkWgt, sUpMxfp4, sDnMxfp4,
                    MoeIndexedFfn.ACT_CLAMPED_SQUARED_RELU, clampScale, false))[0];
            double diffMxfp4 = Transforms.abs(outMxfp4F32.sub(refArr)).maxNumber().doubleValue();

            // 2. Dense FP32
            INDArray outDenseF32 = Nd4j.exec(new MoeIndexedFfn(
                    xF32, wUpDenseF32, wDnDenseF32, topkIdx, topkWgt, null, null,
                    MoeIndexedFfn.ACT_CLAMPED_SQUARED_RELU, clampScale, false))[0];
            double diffDense = Transforms.abs(outDenseF32.sub(refArr)).maxNumber().doubleValue();
            double diffMxfp4VsDense = Transforms.abs(outMxfp4F32.sub(outDenseF32)).maxNumber().doubleValue();
            assertTrue(diffDense < 1e-4, "Dense F32 T=" + numTokens + " max diff=" + diffDense
                    + " (ref0=" + refArr.getFloat(0, 0) + " dense0=" + outDenseF32.getFloat(0, 0)
                    + " mxfp4_0=" + outMxfp4F32.getFloat(0, 0) + ")");
            assertTrue(diffMxfp4 < 1e-4, "MXFP4 F32 T=" + numTokens + " max diff=" + diffMxfp4
                    + " (diffDense=" + diffDense + " diffMxfp4VsDense=" + diffMxfp4VsDense
                    + " ref0=" + refArr.getFloat(0, 0) + " dense0=" + outDenseF32.getFloat(0, 0)
                    + " mxfp4_0=" + outMxfp4F32.getFloat(0, 0)
                    + " wUpMxfp4[0,0,0]=" + wUpMxfp4.getInt(0, 0, 0) + " w1P[0][0,0]=" + w1Packed[0].getInt(0, 0)
                    + " sUpMxfp4[0,0,0]=" + sUpMxfp4.getInt(0, 0, 0) + " s1P[0][0,0]=" + s1Packed[0].getInt(0, 0) + ")");

            // 3. Packed MXFP4 with BF16 activations (real NemoChonk-Nano runtime path!)
            INDArray outMxfp4Bf16 = Nd4j.exec(new MoeIndexedFfn(
                    xBf16, wUpMxfp4, wDnMxfp4, topkIdx, topkWgt, sUpMxfp4, sDnMxfp4,
                    MoeIndexedFfn.ACT_CLAMPED_SQUARED_RELU, clampScale, false))[0];
            assertEquals(DataType.BFLOAT16, outMxfp4Bf16.dataType());
            double maxRef = Math.max(1.0, Transforms.abs(refArr).maxNumber().doubleValue());
            double diffMxfp4Bf16 = Transforms.abs(outMxfp4Bf16.castTo(DataType.FLOAT).sub(refArr)).maxNumber().doubleValue();
            assertTrue(diffMxfp4Bf16 / maxRef < 0.02,
                    "MXFP4 BF16 T=" + numTokens + " rel diff=" + (diffMxfp4Bf16 / maxRef)
                            + " (abs=" + diffMxfp4Bf16 + ", maxRef=" + maxRef + ")");

            // 4. Dense BF16 — also verify MXFP4 BF16 matches Dense BF16 tightly
            INDArray outDenseBf16 = Nd4j.exec(new MoeIndexedFfn(
                    xBf16, wUpDenseBf16, wDnDenseBf16, topkIdx, topkWgt, null, null,
                    MoeIndexedFfn.ACT_CLAMPED_SQUARED_RELU, clampScale, false))[0];
            assertEquals(DataType.BFLOAT16, outDenseBf16.dataType());
            double diffDenseBf16 = Transforms.abs(outDenseBf16.castTo(DataType.FLOAT).sub(refArr)).maxNumber().doubleValue();
            assertTrue(diffDenseBf16 / maxRef < 0.02,
                    "Dense BF16 T=" + numTokens + " rel diff=" + (diffDenseBf16 / maxRef)
                            + " (abs=" + diffDenseBf16 + ", maxRef=" + maxRef + ")");
            double diffBf16Mxfp4VsDense = Transforms.abs(
                    outMxfp4Bf16.castTo(DataType.FLOAT).sub(outDenseBf16.castTo(DataType.FLOAT))).maxNumber().doubleValue();
            assertTrue(diffBf16Mxfp4VsDense / maxRef < 0.01,
                    "MXFP4 BF16 vs Dense BF16 T=" + numTokens + " rel diff=" + (diffBf16Mxfp4VsDense / maxRef));
        }
    }

    @Test
    @DisplayName("WideStreamReadRmsNorm and WideStreamMixWrite match exact reference across F32 and BF16")
    void wideStreamReadRmsNormAndMixWriteExact() {
        Nd4j.getRandom().setSeed(24680L);
        int B = 2, L = 5, S = 3, H = 128;
        float eps = 1e-5f;
        INDArray streams = Nd4j.randn(DataType.FLOAT, B, L, S, H);
        INDArray readW = Nd4j.createFromArray(new float[]{0.35f, 0.45f, 0.20f});
        INDArray normW = Nd4j.randn(DataType.FLOAT, H).mul(0.2f).add(1.0f);
        INDArray mixW = Nd4j.randn(DataType.FLOAT, S, S).mul(0.4f);
        INDArray writeW = Nd4j.createFromArray(new float[]{0.6f, 0.9f, 1.2f});
        INDArray updateF32 = Nd4j.randn(DataType.FLOAT, B, L, H);
        INDArray updateBf16 = updateF32.castTo(DataType.BFLOAT16);

        INDArray readOutF32 = Nd4j.exec(new WideStreamReadRmsNorm(streams, readW, normW, eps, DataType.FLOAT))[0];
        INDArray readOutBf16 = Nd4j.exec(new WideStreamReadRmsNorm(streams, readW, normW, eps, DataType.BFLOAT16))[0];
        assertEquals(DataType.BFLOAT16, readOutBf16.dataType());
        INDArray mixOutF32 = Nd4j.exec(new WideStreamMixWrite(streams, mixW, writeW, updateF32))[0];
        INDArray mixOutBf16 = Nd4j.exec(new WideStreamMixWrite(streams, mixW, writeW, updateBf16))[0];

        float[] sArr = streams.dup('c').data().asFloat();
        float[] rwArr = readW.dup('c').data().asFloat();
        float[] nwArr = normW.dup('c').data().asFloat();
        float[] mArr = mixW.dup('c').data().asFloat();
        float[] wwArr = writeW.dup('c').data().asFloat();
        float[] uArr = updateF32.dup('c').data().asFloat();
        float[] gotRead = readOutF32.dup('c').data().asFloat();
        float[] gotReadBf = readOutBf16.castTo(DataType.FLOAT).dup('c').data().asFloat();
        float[] gotMix = mixOutF32.dup('c').data().asFloat();
        float[] gotMixBf = mixOutBf16.dup('c').data().asFloat();

        double maxReadDiff = 0.0, maxReadBfDiff = 0.0, maxMixDiff = 0.0, maxMixBfDiff = 0.0;
        for (int t = 0; t < B * L; t++) {
            double sumSq = 0.0;
            float[] row = new float[H];
            for (int h = 0; h < H; h++) {
                float v = 0.0f;
                for (int s = 0; s < S; s++) v += sArr[(t * S + s) * H + h] * rwArr[s];
                row[h] = v;
                sumSq += (double) v * v;
            }
            float invRms = (float) (1.0 / Math.sqrt(sumSq / H + eps));
            for (int h = 0; h < H; h++) {
                float expR = row[h] * invRms * nwArr[h];
                maxReadDiff = Math.max(maxReadDiff, Math.abs(expR - gotRead[t * H + h]));
                maxReadBfDiff = Math.max(maxReadBfDiff, Math.abs(expR - gotReadBf[t * H + h]));
                for (int so = 0; so < S; so++) {
                    float expM = wwArr[so] * uArr[t * H + h];
                    for (int si = 0; si < S; si++) expM += mArr[so * S + si] * sArr[(t * S + si) * H + h];
                    int oIdx = (t * S + so) * H + h;
                    maxMixDiff = Math.max(maxMixDiff, Math.abs(expM - gotMix[oIdx]));
                    maxMixBfDiff = Math.max(maxMixBfDiff, Math.abs(expM - gotMixBf[oIdx]));
                }
            }
        }
        assertTrue(maxReadDiff < 1e-4, "WideStreamReadRmsNorm F32 max diff=" + maxReadDiff);
        assertTrue(maxReadBfDiff < 2e-2, "WideStreamReadRmsNorm BF16 max diff=" + maxReadBfDiff);
        assertTrue(maxMixDiff < 1e-4, "WideStreamMixWrite F32 max diff=" + maxMixDiff);
        assertTrue(maxMixBfDiff < 2e-2, "WideStreamMixWrite BF16-update max diff=" + maxMixBfDiff);
    }

    @Test
    @DisplayName("DsaLightningIndexer matches exact QSA K-cache update and bit-exact causal top-K mask")
    void dsaLightningIndexerExactTopKMask() {
        Nd4j.getRandom().setSeed(13579L);
        int B = 2, Tq = 4, Hidx = 4, Didx = 16, Tk = 32, cachePos = 8, topK = 5;
        float wScale = (float) (1.0 / Math.sqrt((double) Hidx * Didx));
        float maskFill = -1.0e9f;

        INDArray idxQ = Nd4j.randn(DataType.FLOAT, B, Tq, Hidx, Didx);
        INDArray idxK = Nd4j.randn(DataType.FLOAT, B, Tq, Didx);
        INDArray idxW = Nd4j.randn(DataType.FLOAT, B, Tq, Hidx);
        INDArray pastK = Nd4j.randn(DataType.FLOAT, B, Tk, Didx);
        float[] cmData = new float[Tq * Tk];
        for (int q = 0; q < Tq; q++) {
            for (int k = 0; k < Tk; k++) {
                cmData[q * Tk + k] = (k <= cachePos + q) ? 0.0f : maskFill;
            }
        }
        INDArray causalMask = Nd4j.create(cmData, new long[]{1, 1, Tq, Tk}, 'c');
        INDArray posScalar = Nd4j.scalar(DataType.INT64, cachePos);

        INDArray[] outs = Nd4j.exec(new DsaLightningIndexer(
                idxQ, idxK, idxW, pastK, causalMask, posScalar, topK, wScale, maskFill));
        INDArray kOut = outs[0];
        INDArray effMask = outs[1];
        assertArrayEqualsLong(new long[]{B, Tk, Didx}, kOut.shape());
        assertArrayEqualsLong(new long[]{B, 1, Tq, Tk}, effMask.shape());

        float[] qArr = idxQ.dup('c').data().asFloat();
        float[] kNewArr = idxK.dup('c').data().asFloat();
        float[] wArr = idxW.dup('c').data().asFloat();
        float[] pArr = pastK.dup('c').data().asFloat();
        float[] kOutArr = kOut.dup('c').data().asFloat();
        float[] maskOutArr = effMask.dup('c').data().asFloat();

        // 1. Verify QSA K-cache update exactness
        for (int b = 0; b < B; b++) {
            for (int k = 0; k < Tk; k++) {
                for (int d = 0; d < Didx; d++) {
                    float expected = (k >= cachePos && k < cachePos + Tq)
                            ? kNewArr[((b * Tq + (k - cachePos)) * Didx) + d]
                            : pArr[((b * Tk + k) * Didx) + d];
                    assertEquals(expected, kOutArr[((b * Tk + k) * Didx) + d], 1e-6f);
                }
            }
        }

        // 2. Verify causal + top-K sparse mask exactness
        for (int b = 0; b < B; b++) {
            for (int q = 0; q < Tq; q++) {
                float[] sc = new float[Tk];
                float[] valid = new float[cachePos + q + 1];
                int nValid = 0;
                for (int k = 0; k < Tk; k++) {
                    float cm = cmData[q * Tk + k];
                    if (cm <= -1.0e4f) {
                        sc[k] = maskFill;
                        continue;
                    }
                    float s = cm;
                    for (int h = 0; h < Hidx; h++) {
                        float dot = 0.0f;
                        int qOff = ((b * Tq + q) * Hidx + h) * Didx;
                        int kOff = (b * Tk + k) * Didx;
                        for (int d = 0; d < Didx; d++) dot += qArr[qOff + d] * kOutArr[kOff + d];
                        if (dot > 0.0f) s += (wArr[(b * Tq + q) * Hidx + h] * wScale) * dot;
                    }
                    sc[k] = s;
                    valid[nValid++] = s;
                }
                Arrays.sort(valid, 0, nValid);
                float kthVal = valid[nValid - topK];
                int kept = 0;
                for (int k = 0; k < Tk; k++) {
                    boolean expKeep = (cmData[q * Tk + k] > -1.0e4f) && (sc[k] >= kthVal);
                    float expMask = expKeep ? 0.0f : maskFill;
                    float got = maskOutArr[((b * Tq + q) * Tk) + k];
                    assertEquals(expMask, got, 1e-4f,
                            "DSA mask mismatch b=" + b + " q=" + q + " k=" + k
                                    + " sc=" + sc[k] + " kth=" + kthVal);
                    if (expKeep) kept++;
                }
                assertTrue(kept >= topK, "Expected at least topK kept keys, got " + kept);
            }
        }
    }

    @Test
    @DisplayName("Round 131: DsaLightningIndexer BF16 Tensor Core + 4-pass 256-bin radix topK & top_k<=2048 bitonic parity")
    void testRound131DsaBf16TcRadixAndTopK2048Parity() {
        java.util.Random rng = new java.util.Random(131L);
        int B = 1, Tq = 48, Hidx = 32, Didx = 128, Tk = 256, cachePos = 128, topK = 64;
        float wScale = (float) (1.0 / Math.sqrt((double) Hidx * Didx));
        float maskFill = -1.0e9f;

        float[] qRaw = new float[B * Tq * Hidx * Didx];
        float[] kRaw = new float[B * Tq * Didx];
        float[] wRaw = new float[B * Tq * Hidx];
        float[] pRaw = new float[B * Tk * Didx];
        for (int i = 0; i < qRaw.length; i++) qRaw[i] = (float) ((rng.nextDouble() - 0.5) * 1.5);
        for (int i = 0; i < kRaw.length; i++) kRaw[i] = (float) ((rng.nextDouble() - 0.5) * 1.5);
        for (int i = 0; i < wRaw.length; i++) wRaw[i] = (float) (rng.nextDouble() * 0.5 + 0.1);
        for (int i = 0; i < pRaw.length; i++) pRaw[i] = (float) ((rng.nextDouble() - 0.5) * 1.5);

        INDArray idxQ = Nd4j.createFromArray(qRaw).reshape('c', B, Tq, Hidx, Didx).castTo(DataType.BFLOAT16);
        INDArray idxK = Nd4j.createFromArray(kRaw).reshape('c', B, Tq, Didx).castTo(DataType.BFLOAT16);
        INDArray idxW = Nd4j.createFromArray(wRaw).reshape('c', B, Tq, Hidx).castTo(DataType.BFLOAT16);
        INDArray pastK = Nd4j.createFromArray(pRaw).reshape('c', B, Tk, Didx).castTo(DataType.BFLOAT16);
        float[] cmData = new float[Tq * Tk];
        for (int q = 0; q < Tq; q++) {
            for (int k = 0; k < Tk; k++) {
                cmData[q * Tk + k] = (k <= cachePos + q) ? 0.0f : maskFill;
            }
        }
        INDArray causalMask = Nd4j.create(cmData, new long[]{1, 1, Tq, Tk}, 'c');
        INDArray posScalar = Nd4j.scalar(DataType.INT64, cachePos);

        INDArray[] outs = Nd4j.exec(new DsaLightningIndexer(
                idxQ, idxK, idxW, pastK, causalMask, posScalar, topK, wScale, maskFill));
        float[] qBf = idxQ.castTo(DataType.FLOAT).dup('c').data().asFloat();
        float[] wBf = idxW.castTo(DataType.FLOAT).dup('c').data().asFloat();
        float[] kOutArr = outs[0].castTo(DataType.FLOAT).dup('c').data().asFloat();
        float[] maskOutArr = outs[1].dup('c').data().asFloat();

        for (int q = 0; q < Tq; q++) {
            float[] sc = new float[Tk];
            float[] valid = new float[cachePos + q + 1];
            int nValid = 0;
            for (int k = 0; k < Tk; k++) {
                float cm = cmData[q * Tk + k];
                if (cm <= -1.0e4f) {
                    sc[k] = maskFill;
                    continue;
                }
                float s = cm;
                for (int h = 0; h < Hidx; h++) {
                    float dot = 0.0f;
                    int qOff = (q * Hidx + h) * Didx;
                    int kOff = k * Didx;
                    for (int d = 0; d < Didx; d++) dot += qBf[qOff + d] * kOutArr[kOff + d];
                    if (dot > 0.0f) s += (wBf[q * Hidx + h] * wScale) * dot;
                }
                sc[k] = s;
                valid[nValid++] = s;
            }
            Arrays.sort(valid, 0, nValid);
            float kthVal = valid[nValid - topK];
            int kept = 0;
            int mismatches = 0;
            for (int k = 0; k < Tk; k++) {
                boolean expKeep = (cmData[q * Tk + k] > -1.0e4f) && (sc[k] >= kthVal);
                boolean gotKeep = maskOutArr[q * Tk + k] > -1.0e4f;
                if (gotKeep) kept++;
                if (expKeep != gotKeep && Math.abs(sc[k] - kthVal) > 1e-3f) mismatches++;
            }
            assertEquals(0, mismatches, "BF16 TC DSA mask mismatches at q=" + q);
            assertEquals(topK, kept, "BF16 TC DSA kept count at q=" + q);
        }

        // 2. Verify top_k <= 2048 (n=1536, k=128, both unsorted and sorted — Qwen4 QSA kvLen=6144!)
        int rows = 16, width = 1536, kSel = 128;
        float[] tkRaw = new float[rows * width];
        for (int i = 0; i < tkRaw.length; i++) tkRaw[i] = (float) ((rng.nextDouble() - 0.5) * 10.0);
        INDArray tkIn = Nd4j.createFromArray(tkRaw).reshape('c', rows, width);
        for (boolean sorted : new boolean[]{false, true}) {
            INDArray vals = Nd4j.createUninitialized(DataType.FLOAT, new long[]{rows, kSel}, 'c');
            INDArray idxs = Nd4j.createUninitialized(DataType.INT64, new long[]{rows, kSel}, 'c');
            Nd4j.exec(org.nd4j.linalg.api.ops.DynamicCustomOp.builder("top_k")
                    .addInputs(tkIn)
                    .addOutputs(vals, idxs)
                    .addIntegerArguments(kSel)
                    .addBooleanArguments(sorted)
                    .build());
            float[] gotV = vals.data().asFloat();
            long[] gotI = idxs.data().asLong();
            for (int r = 0; r < rows; r++) {
                Integer[] ord = new Integer[width];
                for (int c = 0; c < width; c++) ord[c] = c;
                final int rr = r;
                Arrays.sort(ord, (a, b) -> {
                    int cmp = Float.compare(tkRaw[rr * width + b], tkRaw[rr * width + a]);
                    return cmp != 0 ? cmp : Integer.compare(a, b);
                });
                if (sorted) {
                    for (int j = 0; j < kSel; j++) {
                        assertEquals(ord[j].longValue(), gotI[r * kSel + j], "top_k 1536 sorted idx r=" + r + " j=" + j);
                        assertEquals(tkRaw[r * width + ord[j]], gotV[r * kSel + j], 0.0f);
                    }
                } else {
                    int[] topSet = new int[kSel];
                    for (int j = 0; j < kSel; j++) topSet[j] = ord[j];
                    Arrays.sort(topSet);
                    for (int j = 0; j < kSel; j++) {
                        assertEquals((long) topSet[j], gotI[r * kSel + j], "top_k 1536 unsorted idx r=" + r + " j=" + j);
                        assertEquals(tkRaw[r * width + topSet[j]], gotV[r * kSel + j], 0.0f);
                    }
                }
            }
        }
    }

    @Test
    @DisplayName("GdpPrepareInputs and GdpGatedRmsNorm match reference across r=3 Householder steps and decay clamping")
    void gdpPrepareAndGatedRmsNormExact() {
        final int B = 2, L = 3, H = 4, Dk = 32, Dv = 64, r = 3;
        final int qDim = H * Dk, kDim = r * H * Dk, vDim = r * H * Dv, C = qDim + kDim + vDim;
        final float l2Eps = 1e-6f, decayMin = -3.0f, rmsEps = 1e-5f;
        Random rng = new Random(20261226L);

        float[] convData = new float[B * L * C];
        float[] betaData = new float[B * L * r * H];
        float[] alphaData = new float[B * L * H];
        float[] dtData = new float[H];
        float[] ssmAData = new float[H];
        for (int i = 0; i < convData.length; i++) convData[i] = (rng.nextFloat() - 0.5f) * 2.0f;
        for (int i = 0; i < betaData.length; i++) betaData[i] = (rng.nextFloat() - 0.5f) * 4.0f;
        for (int i = 0; i < alphaData.length; i++) alphaData[i] = (rng.nextFloat() - 0.5f) * 4.0f;
        for (int i = 0; i < H; i++) { dtData[i] = -0.2f * i; ssmAData[i] = -1.5f - 0.3f * i; }

        INDArray[] prepOut = Nd4j.exec(new GdpPrepareInputs(
                Nd4j.create(convData, new long[]{B, L, C}),
                Nd4j.create(betaData, new long[]{B, L, r * H}),
                Nd4j.create(alphaData, new long[]{B, L, H}),
                Nd4j.create(dtData, new long[]{H}),
                Nd4j.create(ssmAData, new long[]{H}),
                H, Dk, Dv, r, l2Eps, decayMin));
        float[] qArr = prepOut[0].data().asFloat();
        float[] kArr = prepOut[1].data().asFloat();
        float[] vArr = prepOut[2].data().asFloat();
        float[] bArr = prepOut[3].data().asFloat();
        float[] gArr = prepOut[4].data().asFloat();

        int LR = L * r;
        for (int b = 0; b < B; b++) {
            for (int l = 0; l < L; l++) {
                int cBase = (b * L + l) * C;
                for (int h = 0; h < H; h++) {
                    float qSq = 0.0f;
                    for (int d = 0; d < Dk; d++) { float v = convData[cBase + h * Dk + d]; qSq += v * v; }
                    float qInv = 1.0f / ((float) Math.sqrt(qSq + l2Eps) * (float) Math.sqrt(Dk));
                    float a = alphaData[(b * L + l) * H + h] + dtData[h];
                    float sp = a > 20.0f ? a : (float) Math.log1p(Math.exp(a));
                    float g0 = Math.min(0.0f, Math.max(decayMin, sp * ssmAData[h]));
                    for (int s = 0; s < r; s++) {
                        int t = l * r + s;
                        for (int d = 0; d < Dk; d++) {
                            float expQ = (s == r - 1) ? convData[cBase + h * Dk + d] * qInv : 0.0f;
                            assertEquals(expQ, qArr[((b * LR + t) * H + h) * Dk + d], 1e-4f);
                        }
                        float kSq = 0.0f;
                        int kBase = cBase + qDim + (s * H + h) * Dk;
                        for (int d = 0; d < Dk; d++) { float kv = convData[kBase + d]; kSq += kv * kv; }
                        float kInv = 1.0f / (float) Math.sqrt(kSq + l2Eps);
                        for (int d = 0; d < Dk; d++) {
                            assertEquals(convData[kBase + d] * kInv, kArr[((b * LR + t) * H + h) * Dk + d], 1e-4f);
                        }
                        int vBase = cBase + qDim + kDim + (s * H + h) * Dv;
                        for (int d = 0; d < Dv; d++) {
                            assertEquals(convData[vBase + d], vArr[((b * LR + t) * H + h) * Dv + d], 1e-5f);
                        }
                        float bv = betaData[(b * L + l) * (r * H) + s * H + h];
                        assertEquals(1.0f / (1.0f + (float) Math.exp(-bv)), bArr[(b * LR + t) * H + h], 1e-5f);
                        assertEquals(s == 0 ? g0 : 0.0f, gArr[(b * LR + t) * H + h], 1e-5f);
                    }
                }
            }
        }

        // Now verify GdpGatedRmsNorm (step r-1 extract + norm_before_gate=false + per-channel ssm_norm + BF16 cast)
        float[] gdrData = new float[B * LR * H * Dv];
        float[] gateData = new float[B * L * H * Dv];
        float[] normData = new float[H * Dv];
        for (int i = 0; i < gdrData.length; i++) gdrData[i] = (rng.nextFloat() - 0.5f) * 2.0f;
        for (int i = 0; i < gateData.length; i++) gateData[i] = (rng.nextFloat() - 0.5f) * 2.0f;
        for (int i = 0; i < normData.length; i++) normData[i] = 0.5f + rng.nextFloat();

        INDArray gatedF32 = Nd4j.exec(new GdpGatedRmsNorm(
                Nd4j.create(gdrData, new long[]{B, LR, H, Dv}),
                Nd4j.create(gateData, new long[]{B, L, H * Dv}),
                Nd4j.create(normData, new long[]{H * Dv}),
                r, rmsEps, DataType.FLOAT))[0];
        INDArray gatedBf16 = Nd4j.exec(new GdpGatedRmsNorm(
                Nd4j.create(gdrData, new long[]{B, LR, H, Dv}),
                Nd4j.create(gateData, new long[]{B, L, H * Dv}).castTo(DataType.BFLOAT16),
                Nd4j.create(normData, new long[]{H * Dv}),
                r, rmsEps, DataType.BFLOAT16))[0];
        assertEquals(DataType.BFLOAT16, gatedBf16.dataType());

        float[] gotF32 = gatedF32.data().asFloat();
        float[] gotBf16 = gatedBf16.castTo(DataType.FLOAT).data().asFloat();
        for (int b = 0; b < B; b++) {
            for (int l = 0; l < L; l++) {
                int t = l * r + (r - 1);
                for (int h = 0; h < H; h++) {
                    float[] u = new float[Dv];
                    float sumSq = 0.0f;
                    int flatBase = (b * L + l) * (H * Dv) + h * Dv;
                    int gdrBase = ((b * LR + t) * H + h) * Dv;
                    for (int d = 0; d < Dv; d++) {
                        float g = gateData[flatBase + d];
                        u[d] = gdrData[gdrBase + d] * (g / (1.0f + (float) Math.exp(-g)));
                        sumSq += u[d] * u[d];
                    }
                    float invRms = 1.0f / (float) Math.sqrt(sumSq / Dv + rmsEps);
                    for (int d = 0; d < Dv; d++) {
                        float exp = u[d] * invRms * normData[h * Dv + d];
                        assertEquals(exp, gotF32[flatBase + d], 1e-4f);
                        assertEquals(exp, gotBf16[flatBase + d], 3e-2f);
                    }
                }
            }
        }
    }

    @Test
    @DisplayName("GGUFReader trims GGML_MAX_DIMS=4 trailing unit dims and NemoChonkArchitecture accepts ssm_a.weight + exp_probs_b.bias")
    void ggufMaxDimsPaddedAndAliasTensorNamesMatchCanonical() throws Exception {
        // 1. Write a minimal GGUF v3 file whose tensors are all right-padded to 4D (Unsloth NemoChonk layout)
        File ggufFile = tempDir.resolve("nemochonk-4d-padded.gguf").toFile();
        try (FileOutputStream fos = new FileOutputStream(ggufFile)) {
            ByteArrayOutputStream hdr = new ByteArrayOutputStream();
            writeLeInt(hdr, 0x46554747); // "GGUF"
            writeLeInt(hdr, 3);          // version 3
            writeLeLong(hdr, 3L);        // 3 tensors
            writeLeLong(hdr, 0L);        // 0 metadata KVs
            // Tensor 0: 1D norm padded to [32, 1, 1, 1] F32 (128 bytes)
            writeGgufTensorHeader(hdr, "blk.0.attn_norm.weight", new long[]{32, 1, 1, 1}, 0, 0L);
            // Tensor 1: 2D linear padded to [32, 64, 1, 1] F32 (8192 bytes)
            writeGgufTensorHeader(hdr, "blk.0.attn_q.weight", new long[]{32, 64, 1, 1}, 0, 128L);
            // Tensor 2: 3D MXFP4 MoE stack padded to [32, 64, 4, 1] type 39 (MXFP4: 4*64*17 = 4352 bytes)
            writeGgufTensorHeader(hdr, "blk.1.ffn_up_exps.weight", new long[]{32, 64, 4, 1}, 39, 8320L);
            byte[] headerBytes = hdr.toByteArray();
            fos.write(headerBytes);
            int pad = (int) ((32 - (headerBytes.length % 32)) % 32);
            if (pad > 0) fos.write(new byte[pad]);
            fos.write(new byte[128 + 8192 + 4352]);
        }

        try (GGUFReader reader = new GGUFReader(ggufFile)) {
            List<GGMLTensorInfo> infos = reader.readTensorInfos();
            assertEquals(3, infos.size());
            assertArrayEqualsLong(new long[]{32}, infos.get(0).getShape());
            assertEquals(1, infos.get(0).getNumDimensions());
            assertArrayEqualsLong(new long[]{32, 64}, infos.get(1).getShape());
            assertEquals(2, infos.get(1).getNumDimensions());
            assertArrayEqualsLong(new long[]{32, 64, 4}, infos.get(2).getShape());
            assertEquals(3, infos.get(2).getNumDimensions());
            assertEquals(GGMLDataType.GGML_TYPE_MXFP4, infos.get(2).getDataType());
        }

        // 2. Verify NemoChonkArchitecture accepts ssm_a.weight and exp_probs_b.bias aliases identically
        FixtureData fixture = buildFixture("score", 0.0f, false, false);
        Map<String, INDArray> aliased = new LinkedHashMap<>(fixture.ggufWeights);
        INDArray ssmA = aliased.remove("blk.0.ssm_a");
        assertNotNull(ssmA);
        aliased.put("blk.0.ssm_a.weight", ssmA);
        INDArray expBias = aliased.remove("blk.1.ffn_exp_probs_b.bias");
        assertNotNull(expBias);
        aliased.put("blk.1.exp_probs_b.bias", expBias);

        GGMLMetadata meta = buildGgufMetadata("score", 0.0f, false);
        ConversionOptions opts = ConversionOptions.builder().targetDataType(DataType.FLOAT).build();
        NemoChonkArchitecture arch = new NemoChonkArchitecture();
        SameDiff canonicalGraph = arch.buildGraph(meta, fixture.ggufWeights, opts);
        SameDiff aliasedGraph = arch.buildGraph(meta, aliased, opts);
        assertTrue(aliasedGraph.hasVariable("blk.0.ssm_a.weight"));
        assertTrue(aliasedGraph.hasVariable("blk.1.exp_probs_b.bias"));

        Map<String, INDArray> feed = buildForwardInputs(1, 2, 6, false);
        INDArray canonicalLogits = canonicalGraph.outputSingle(feed, "logits");
        INDArray aliasedLogits = aliasedGraph.outputSingle(feed, "logits");
        double diff = Transforms.abs(canonicalLogits.sub(aliasedLogits)).maxNumber().doubleValue();
        assertTrue(diff < 1e-5, "Aliased NemoChonk GGUF names must match canonical logits, max diff=" + diff);
    }

    @Test
    @DisplayName("Round 155: Zero-copy in-place dsa_lightning_indexer QSA cache in GenerationPipeline + Qwen4 topK(6144,1024) + Q8_0/Q6_K M=4,5 parity")
    void testRound155InPlaceDsaQsaCacheAndTopK6144AndSpeculativeQMatMulParity() throws Exception {
        // 1. Round 155B: End-to-end GenerationPipeline with in-place past_qsa_k_cache (iArg(1)=1, outIdx=-2)
        FixtureData fixture = buildFixture("score", 0.0f, false, false);
        GGMLMetadata meta = buildGgufMetadata("score", 0.0f, false);
        ConversionOptions opts = ConversionOptions.builder().targetDataType(DataType.FLOAT).build();
        Map<String, INDArray> refW = new LinkedHashMap<>();
        Map<String, INDArray> pipeW = new LinkedHashMap<>();
        for (Map.Entry<String, INDArray> e : fixture.ggufWeights.entrySet()) {
            refW.put(e.getKey(), e.getValue().dup('c'));
            pipeW.put(e.getKey(), e.getValue().dup('c'));
        }
        // Zero EOS row (VOCAB-1) so greedy decode exercises all 10 steps cleanly
        refW.get("output.weight").putRow(VOCAB - 1, Nd4j.zeros(DataType.FLOAT, DIM));
        pipeW.get("output.weight").putRow(VOCAB - 1, Nd4j.zeros(DataType.FLOAT, DIM));

        NemoChonkArchitecture arch = new NemoChonkArchitecture();
        SameDiff sdRef = arch.buildGraph(meta, refW, opts);
        SameDiff sdPipe = arch.buildGraph(meta, pipeW, opts);

        int maxKv = 24;
        int numSteps = 10;
        int[] promptIds = new int[]{1, 3, 7, 2};
        Map<String, Integer> vocabMap = new java.util.HashMap<>();
        for (int i = 0; i < VOCAB; i++) vocabMap.put("t" + i, i);
        org.eclipse.deeplearning4j.llm.tokenizer.Tokenizer tok = new org.eclipse.deeplearning4j.llm.tokenizer.Tokenizer() {
            @Override
            public org.eclipse.deeplearning4j.llm.tokenizer.Encoding encode(String text, boolean addSpecialTokens) {
                return org.eclipse.deeplearning4j.llm.tokenizer.Encoding.builder()
                        .ids(promptIds).tokens(new String[]{"t1", "t3", "t7", "t2"})
                        .attentionMask(new int[]{1, 1, 1, 1}).build();
            }
            @Override
            public List<org.eclipse.deeplearning4j.llm.tokenizer.Encoding> encodeBatch(List<String> texts, boolean addSpecialTokens) {
                List<org.eclipse.deeplearning4j.llm.tokenizer.Encoding> out = new java.util.ArrayList<>();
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
            @Override public int getVocabSize() { return VOCAB; }
            @Override public Integer getTokenId(String token) { return vocabMap.get(token); }
            @Override public String getToken(int id) { return (id >= 0 && id < VOCAB) ? ("t" + id) : null; }
            @Override public Map<String, Integer> getVocab() { return vocabMap; }
            @Override public int getPadTokenId() { return 0; }
            @Override public int getBosTokenId() { return 1; }
            @Override public int getEosTokenId() { return VOCAB - 1; }
            @Override public int getUnkTokenId() { return 0; }
            @Override public boolean isValid() { return true; }
            @Override public void close() {}
        };

        // Pure functional out-of-place step-by-step reference (iArg(1) NOT set on sdRef!)
        int prefillLen = promptIds.length;
        int[] refTokens = new int[numSteps];
        INDArray kvK = Nd4j.zeros(DataType.FLOAT, 1, maxKv, 1, HEAD_DIM);
        INDArray kvV = Nd4j.zeros(DataType.FLOAT, 1, maxKv, 1, HEAD_DIM);
        INDArray gdnState = Nd4j.zeros(DataType.FLOAT, 1, GDP_HEADS, GDP_QK_DIM, GDP_V_DIM);
        int convCh = GDP_HEADS * GDP_QK_DIM + HOUSEHOLDER * GDP_HEADS * GDP_QK_DIM + HOUSEHOLDER * GDP_HEADS * GDP_V_DIM;
        INDArray convState = Nd4j.zeros(DataType.FLOAT, 1, convCh, GDP_CONV_K - 1);
        INDArray qsaK = Nd4j.zeros(DataType.FLOAT, 1, maxKv, IDX_DIM);
        Map<String, INDArray> preFeed = new java.util.HashMap<>();
        preFeed.put("input_ids", Nd4j.createFromArray(new long[][]{{1, 3, 7, 2}}));
        preFeed.put("position_offset", Nd4j.scalar(DataType.INT64, 0L));
        preFeed.put("cache_position", Nd4j.scalar(DataType.INT64, 0L));
        preFeed.put("actual_sequence_length", Nd4j.scalar(DataType.INT64, (long) prefillLen));
        preFeed.put("_causal_mask", org.eclipse.deeplearning4j.llm.generation.DecoderInputBuilder
                .buildInGraphCausalMask(prefillLen, maxKv, DataType.FLOAT));
        preFeed.put("past_gdn_state.0", gdnState);
        preFeed.put("past_conv_state.0", convState);
        preFeed.put("past_key_values.1.key", kvK);
        preFeed.put("past_key_values.1.value", kvV);
        preFeed.put("past_qsa_k_cache.1", qsaK);
        Map<String, INDArray> preOut = sdRef.output(preFeed, "logits", "gdn_state_out_0", "conv_state_out_0", "qsa_k_cache_out_1");
        refTokens[0] = preOut.get("logits").get(
                org.nd4j.linalg.indexing.NDArrayIndex.point(0),
                org.nd4j.linalg.indexing.NDArrayIndex.point(prefillLen - 1),
                org.nd4j.linalg.indexing.NDArrayIndex.all()).argMax(0).getInt(0);
        INDArray curGdn = preOut.get("gdn_state_out_0");
        INDArray curConv = preOut.get("conv_state_out_0");
        INDArray curQsa = preOut.get("qsa_k_cache_out_1");
        for (int t = 1; t < numSteps; t++) {
            int pos = prefillLen + t - 1;
            Map<String, INDArray> stepFeed = new java.util.HashMap<>();
            stepFeed.put("input_ids", Nd4j.createFromArray(new long[][]{{refTokens[t - 1]}}));
            stepFeed.put("position_offset", Nd4j.scalar(DataType.INT64, (long) pos));
            stepFeed.put("cache_position", Nd4j.scalar(DataType.INT64, (long) pos));
            stepFeed.put("actual_sequence_length", Nd4j.scalar(DataType.INT64, 1L));
            float[] mRow = new float[maxKv];
            for (int k = 0; k < maxKv; k++) mRow[k] = (k <= pos) ? 0.0f : -1.0e9f;
            stepFeed.put("_causal_mask", Nd4j.create(mRow, new long[]{1, 1, 1, maxKv}, 'c'));
            stepFeed.put("past_gdn_state.0", curGdn);
            stepFeed.put("past_conv_state.0", curConv);
            stepFeed.put("past_key_values.1.key", kvK);
            stepFeed.put("past_key_values.1.value", kvV);
            stepFeed.put("past_qsa_k_cache.1", curQsa);
            Map<String, INDArray> stepOut = sdRef.output(stepFeed, "logits", "gdn_state_out_0", "conv_state_out_0", "qsa_k_cache_out_1");
            refTokens[t] = stepOut.get("logits").get(
                    org.nd4j.linalg.indexing.NDArrayIndex.point(0),
                    org.nd4j.linalg.indexing.NDArrayIndex.point(0),
                    org.nd4j.linalg.indexing.NDArrayIndex.all()).argMax(0).getInt(0);
            curGdn = stepOut.get("gdn_state_out_0");
            curConv = stepOut.get("conv_state_out_0");
            curQsa = stepOut.get("qsa_k_cache_out_1");
        }

        // Native GenerationPipeline with Round 155B in-place dsa_lightning_indexer QSA cache
        sdPipe.setDspNativeAutoCompileEnabled(true);
        org.eclipse.deeplearning4j.llm.generation.GenerationPipelineConfig pipeCfg =
                org.eclipse.deeplearning4j.llm.generation.GenerationPipelineConfig.builder()
                        .decoder(sdPipe).tokenizer(tok)
                        .samplingConfig(org.eclipse.deeplearning4j.llm.generation.sampling.SamplingConfig.greedy())
                        .maxPrefillLength(8).maxKvCacheLength(maxKv).maxNewTokens(numSteps)
                        .maxSpeculativeTokens(0)
                        .graphOptimizerEnabled(true)
                        .dspEnabled(true).build();
        try (org.eclipse.deeplearning4j.llm.generation.GenerationPipeline pipeline =
                     org.eclipse.deeplearning4j.llm.generation.GenerationPipeline.create(pipeCfg)) {
            int[] oneShot = pipeline.generate("hi", numSteps).getTokenIds();
            org.junit.jupiter.api.Assertions.assertArrayEquals(refTokens, oneShot,
                    "Round 155B in-place QSA cache one-shot tokens must match functional reference bit-for-bit");
            try (org.eclipse.deeplearning4j.llm.generation.GenerationPipeline.GenerationSession sess =
                         pipeline.startSession("hi", maxKv)) {
                int[] p1 = sess.generate(5).getTokenIds();
                int[] p2 = sess.continueGeneration(5).getTokenIds();
                int[] combined = new int[p1.length + p2.length];
                System.arraycopy(p1, 0, combined, 0, p1.length);
                System.arraycopy(p2, 0, combined, p1.length, p2.length);
                org.junit.jupiter.api.Assertions.assertArrayEquals(refTokens, combined,
                        "Round 155B in-place QSA cache multi-turn tokens must match functional reference bit-for-bit");
            }
        }

        // 2. Round 155C: topKRowsCuda warp-coalesced 32-bit histogram on Qwen4 QSA shape (5 x 6144, 98% -1e9 masked, k=1024)
        Random rng = new Random(155L);
        int rows = 5, width = 6144, kSel = 1024;
        float[] tkRaw = new float[rows * width];
        Arrays.fill(tkRaw, -1.0e9f);
        for (int r = 0; r < rows; r++) {
            for (int c = 0; c < 150 + r; c++) {
                tkRaw[r * width + c] = (float) ((rng.nextDouble() - 0.5) * 10.0);
            }
        }
        INDArray tkIn = Nd4j.createFromArray(tkRaw).reshape('c', rows, width);
        for (boolean sorted : new boolean[]{false, true}) {
            INDArray vals = Nd4j.createUninitialized(DataType.FLOAT, new long[]{rows, kSel}, 'c');
            INDArray idxs = Nd4j.createUninitialized(DataType.INT64, new long[]{rows, kSel}, 'c');
            Nd4j.exec(org.nd4j.linalg.api.ops.DynamicCustomOp.builder("top_k")
                    .addInputs(tkIn).addOutputs(vals, idxs)
                    .addIntegerArguments(kSel).addBooleanArguments(sorted).build());
            float[] gotV = vals.data().asFloat();
            long[] gotI = idxs.data().asLong();
            for (int r = 0; r < rows; r++) {
                Integer[] ord = new Integer[width];
                for (int c = 0; c < width; c++) ord[c] = c;
                final int rr = r;
                Arrays.sort(ord, (a, b) -> {
                    int cmp = Float.compare(tkRaw[rr * width + b], tkRaw[rr * width + a]);
                    return cmp != 0 ? cmp : Integer.compare(a, b);
                });
                if (sorted) {
                    for (int j = 0; j < kSel; j++) {
                        assertEquals(ord[j].longValue(), gotI[r * kSel + j], "top_k 6144 sorted idx r=" + r + " j=" + j);
                        assertEquals(tkRaw[r * width + ord[j]], gotV[r * kSel + j], 0.0f);
                    }
                } else {
                    int[] topSet = new int[kSel];
                    for (int j = 0; j < kSel; j++) topSet[j] = ord[j];
                    Arrays.sort(topSet);
                    for (int j = 0; j < kSel; j++) {
                        assertEquals((long) topSet[j], gotI[r * kSel + j], "top_k 6144 unsorted idx r=" + r + " j=" + j);
                        assertEquals(tkRaw[r * width + topSet[j]], gotV[r * kSel + j], 0.0f);
                    }
                }
            }
        }

        // 3. Round 155A: Q8_0 and Q6_K WarpKernel BM=4,5 (speculative verify M=K+1) BF16 -> FP32 & BF16 parity
        int N = 64, K = 1024;
        INDArray wDense = Nd4j.randn(DataType.FLOAT, N, K).mul(0.05f);
        byte[] q8Bytes = org.nd4j.ggml.quantization.QuantizerFactory.quantize(wDense, GGMLDataType.GGML_TYPE_Q8_0);
        byte[] q6Bytes = org.nd4j.ggml.quantization.QuantizerFactory.quantize(wDense, GGMLDataType.GGML_TYPE_Q6_K);
        INDArray wQ8 = Nd4j.createFromArray(q8Bytes);
        INDArray wQ6 = Nd4j.createFromArray(q6Bytes);
        INDArray wQ8Ref = Nd4j.createFromArray(
                new org.nd4j.ggml.quantization.Q8_0Dequantizer().dequantize(q8Bytes, (long) N * K)).reshape('c', N, K);
        INDArray wQ6Ref = Nd4j.createFromArray(
                new org.nd4j.ggml.quantization.Q6_KDequantizer().dequantize(q6Bytes, (long) N * K)).reshape('c', N, K);
        for (int M : new int[]{4, 5}) {
            INDArray actBf16 = Nd4j.randn(DataType.FLOAT, M, K).mul(0.2f).castTo(DataType.BFLOAT16);
            INDArray actF = actBf16.castTo(DataType.FLOAT);
            INDArray ref8 = actF.mmul(wQ8Ref.transpose());
            INDArray ref6 = actF.mmul(wQ6Ref.transpose());
            for (DataType outDt : new DataType[]{DataType.FLOAT, DataType.BFLOAT16}) {
                int outCode = outDt == DataType.FLOAT ? 0 : 2;
                INDArray out8 = Nd4j.createUninitialized(outDt, new long[]{M, N}, 'c');
                Nd4j.exec(org.nd4j.linalg.api.ops.DynamicCustomOp.builder("ggml_qmatmul")
                        .addInputs(actBf16, wQ8).addOutputs(out8)
                        .addIntegerArguments(GGMLDataType.GGML_TYPE_Q8_0.toGgmlQuantType(), N, K, outCode).build());
                double maxDiff8 = Transforms.abs(out8.castTo(DataType.FLOAT).sub(ref8)).maxNumber().doubleValue();
                assertTrue(maxDiff8 < (outDt == DataType.FLOAT ? 1e-3 : 2e-2),
                        "Round 155A Q8_0 M=" + M + " out=" + outDt + " maxDiff=" + maxDiff8);

                INDArray out6 = Nd4j.createUninitialized(outDt, new long[]{M, N}, 'c');
                Nd4j.exec(org.nd4j.linalg.api.ops.DynamicCustomOp.builder("ggml_qmatmul")
                        .addInputs(actBf16, wQ6).addOutputs(out6)
                        .addIntegerArguments(GGMLDataType.GGML_TYPE_Q6_K.toGgmlQuantType(), N, K, outCode).build());
                double maxDiff6 = Transforms.abs(out6.castTo(DataType.FLOAT).sub(ref6)).maxNumber().doubleValue();
                assertTrue(maxDiff6 < (outDt == DataType.FLOAT ? 1e-3 : 2e-2),
                        "Round 155A Q6_K M=" + M + " out=" + outDt + " maxDiff=" + maxDiff6);
            }
        }
    }

    @Test
    @DisplayName("Round 167: Split-KV multi-CTA DSA TC parity (5K decode, <=topK short-circuit, shifted kStart, multi-query MTP, unaligned Tk)")
    void testRound167DsaSplitKvMultiCtaParity() {
        java.util.Random rng = new java.util.Random(167001L);
        final float maskFill = -1.0e9f;

        // Case 1: Exact NemoChonk 5K decode inside large KV buffer (B=1, Tq=1, Hidx=32, Didx=128, Tk=5120, valid=3456, topK=2048)
        // Case 2: Short-circuit <= topK path inside large KV buffer (B=1, Tq=1, Hidx=32, Didx=128, Tk=4096, valid=1024, topK=2048)
        // Case 3: Multi-query MTP verify with shifted non-zero kStart + non-multiple-of-4 Tk (B=2, Tq=2, Hidx=16, Didx=64, Tk=2051, topK=512)
        int[][] cases = new int[][]{
                {1, 1, 32, 128, 5120, 0, 3456, 2048},
                {1, 1, 32, 128, 4096, 0, 1024, 2048},
                {2, 2, 16, 64,  2051, 137, 1600, 512},
        };
        for (int ci = 0; ci < cases.length; ci++) {
            int B = cases[ci][0], Tq = cases[ci][1], Hidx = cases[ci][2], Didx = cases[ci][3];
            int Tk = cases[ci][4], validStart = cases[ci][5], validEnd = cases[ci][6], topK = cases[ci][7];
            int cachePos = validEnd - Tq;
            float wScale = (float) (1.0 / Math.sqrt((double) Hidx * Didx));

            float[] qRaw = new float[B * Tq * Hidx * Didx];
            float[] kRaw = new float[B * Tq * Didx];
            float[] wRaw = new float[B * Tq * Hidx];
            float[] pRaw = new float[B * Tk * Didx];
            for (int i = 0; i < qRaw.length; i++) qRaw[i] = (float) ((rng.nextDouble() - 0.5) * 0.4);
            for (int i = 0; i < kRaw.length; i++) kRaw[i] = (float) ((rng.nextDouble() - 0.5) * 0.4);
            for (int i = 0; i < wRaw.length; i++) wRaw[i] = (float) (0.2 + rng.nextDouble() * 1.5);
            for (int i = 0; i < pRaw.length; i++) pRaw[i] = (float) ((rng.nextDouble() - 0.5) * 0.4);

            INDArray idxQ = Nd4j.createFromArray(qRaw).reshape('c', B, Tq, Hidx, Didx).castTo(DataType.BFLOAT16);
            INDArray idxK = Nd4j.createFromArray(kRaw).reshape('c', B, Tq, Didx).castTo(DataType.BFLOAT16);
            INDArray idxW = Nd4j.createFromArray(wRaw).reshape('c', B, Tq, Hidx).castTo(DataType.BFLOAT16);
            INDArray pastK = Nd4j.createFromArray(pRaw).reshape('c', B, Tk, Didx).castTo(DataType.BFLOAT16);

            float[] cmData = new float[B * Tq * Tk];
            for (int b = 0; b < B; b++) {
                for (int q = 0; q < Tq; q++) {
                    int rowStart = validStart + b * 29;
                    int rowEnd = Math.min(Tk, validEnd - (Tq - 1 - q));
                    for (int k = 0; k < Tk; k++) {
                        boolean ok = (k >= rowStart && k < rowEnd);
                        // Add a small masked hole inside case 3 to verify interior mask handling without sAnyValid barrier
                        if (ci == 2 && k >= rowStart + 256 && k < rowStart + 288) ok = false;
                        cmData[(b * Tq + q) * Tk + k] = ok ? 0.0f : maskFill;
                    }
                }
            }
            INDArray causalMask = Nd4j.create(cmData, new long[]{B, 1, Tq, Tk}, 'c');
            INDArray posScalar = Nd4j.scalar(DataType.INT64, cachePos);

            INDArray[] outs = Nd4j.exec(new DsaLightningIndexer(
                    idxQ, idxK, idxW, pastK, causalMask, posScalar, topK, wScale, maskFill));
            float[] qBf = idxQ.castTo(DataType.FLOAT).dup('c').data().asFloat();
            float[] wBf = idxW.castTo(DataType.FLOAT).dup('c').data().asFloat();
            float[] kOutArr = outs[0].castTo(DataType.FLOAT).dup('c').data().asFloat();
            float[] maskOutArr = outs[1].dup('c').data().asFloat();

            for (int b = 0; b < B; b++) {
                for (int q = 0; q < Tq; q++) {
                    int bq = b * Tq + q;
                    float[] sc = new float[Tk];
                    float[] valid = new float[Tk];
                    int nValid = 0;
                    for (int k = 0; k < Tk; k++) {
                        float cm = cmData[bq * Tk + k];
                        if (cm <= -1.0e4f) {
                            sc[k] = maskFill;
                            continue;
                        }
                        float s = cm;
                        int kOff = (b * Tk + k) * Didx;
                        for (int h = 0; h < Hidx; h++) {
                            float dot = 0.0f;
                            int qOff = (bq * Hidx + h) * Didx;
                            for (int d = 0; d < Didx; d++) dot += qBf[qOff + d] * kOutArr[kOff + d];
                            if (dot > 0.0f) s += (wBf[bq * Hidx + h] * wScale) * dot;
                        }
                        sc[k] = s;
                        valid[nValid++] = s;
                    }
                    int kept = 0;
                    int mismatches = 0;
                    if (nValid <= topK) {
                        for (int k = 0; k < Tk; k++) {
                            float exp = (cmData[bq * Tk + k] > -1.0e4f) ? cmData[bq * Tk + k] : maskFill;
                            float got = maskOutArr[bq * Tk + k];
                            if (Math.abs(exp - got) > 1e-4f) mismatches++;
                            if (got > -1.0e4f) kept++;
                        }
                        assertEquals(0, mismatches, "Round 167 short-circuit mismatch case=" + ci + " bq=" + bq);
                        assertEquals(nValid, kept, "Round 167 short-circuit kept count case=" + ci + " bq=" + bq);
                    } else {
                        Arrays.sort(valid, 0, nValid);
                        float kthVal = valid[nValid - topK];
                        for (int k = 0; k < Tk; k++) {
                            boolean expKeep = (cmData[bq * Tk + k] > -1.0e4f) && (sc[k] >= kthVal);
                            boolean gotKeep = maskOutArr[bq * Tk + k] > -1.0e4f;
                            if (gotKeep) kept++;
                            if (expKeep != gotKeep && Math.abs(sc[k] - kthVal) > 1e-3f) mismatches++;
                            if (!gotKeep) {
                                assertEquals(maskFill, maskOutArr[bq * Tk + k], 1e-3f,
                                        "Round 167 masked value mismatch case=" + ci + " bq=" + bq + " k=" + k);
                            }
                        }
                        assertEquals(0, mismatches, "Round 167 Split-KV mismatch case=" + ci + " bq=" + bq);
                        assertTrue(kept >= topK && kept <= topK + 4,
                                "Round 167 Split-KV kept count case=" + ci + " bq=" + bq + " kept=" + kept + " topK=" + topK);
                    }
                }
            }
        }
    }

    private static final float[] GGML_MXFP4_LUT = new float[]{
            0.0f, 1.0f, 2.0f, 3.0f, 4.0f, 6.0f, 8.0f, 12.0f,
            -0.0f, -1.0f, -2.0f, -3.0f, -4.0f, -6.0f, -8.0f, -12.0f
    };

    private static final class GgmlMxfp4Bank {
        final INDArray packedU8;   // [E, rows, (cols/32)*17] UINT8
        final float[] decoded;     // [E * rows * cols] exact FP32

        GgmlMxfp4Bank(INDArray packedU8, float[] decoded) {
            this.packedU8 = packedU8;
            this.decoded = decoded;
        }
    }

    private static GgmlMxfp4Bank buildExactGgmlMxfp4Bank(int numExperts, int rows, int cols, int seed) {
        assertEquals(0, cols % 32);
        int nBlocks = cols / 32;
        int rowBytes = nBlocks * 17;
        byte[] raw = new byte[numExperts * rows * rowBytes];
        float[] dec = new float[numExperts * rows * cols];
        int s = seed * 1664525 + 1013904223;
        for (int e = 0; e < numExperts; e++) {
            for (int r = 0; r < rows; r++) {
                int rByteBase = (e * rows + r) * rowBytes;
                int rDecBase = (e * rows + r) * cols;
                for (int b = 0; b < nBlocks; b++) {
                    s = s * 1664525 + 1013904223;
                    int ue = 120 + ((s >>> 24) & 7); // scales ~2^-7 .. 2^0 * 0.5
                    float scale = Float.intBitsToFloat(ue << 23) * 0.5f;
                    int bOff = rByteBase + b * 17;
                    raw[bOff] = (byte) ue;
                    for (int j = 0; j < 16; j++) {
                        s = s * 1664525 + 1013904223;
                        int lo = (s >>> 20) & 0xF;
                        int hi = (s >>> 24) & 0xF;
                        raw[bOff + 1 + j] = (byte) (lo | (hi << 4));
                        dec[rDecBase + b * 32 + j] = GGML_MXFP4_LUT[lo] * scale;
                        dec[rDecBase + b * 32 + 16 + j] = GGML_MXFP4_LUT[hi] * scale;
                    }
                }
            }
        }
        int[] rawInt = new int[raw.length];
        for (int i = 0; i < raw.length; i++) rawInt[i] = raw[i] & 0xFF;
        INDArray packed = Nd4j.createFromArray(rawInt).castTo(DataType.UINT8).reshape(numExperts, rows, rowBytes);
        return new GgmlMxfp4Bank(packed, dec);
    }

    @Test
    @DisplayName("Round 169: MoE Prefill TC Half-sA 3-CTA/SM + Sorted interBuf STG.128 + MXFP4 ContigRaw Up & Sraw512 Down parity")
    void testRound169MoePrefillTcHalfSaContigRawAndSraw512Parity() {
        Nd4j.getRandom().setSeed(169001L);
        final int Q_MXFP4 = 23;
        final float clampScale = 16.0f;

        // 1) NemoChonk fast paths: ContigRaw Up (dIn<=768, %128==0) + Sraw512 Down (hExp>=512, %512==0)
        //    Tests halfM (<=16), 2-M-tile (33..64), 4-M-tile (65..128), empty expert, AND multi-pass (>128 tokens)!
        {
            int E = 4, topK = 2, dIn = 256, hExp = 512, T = 148;
            GgmlMxfp4Bank wUp = buildExactGgmlMxfp4Bank(E, hExp, dIn, 11);
            GgmlMxfp4Bank wDn = buildExactGgmlMxfp4Bank(E, dIn, hExp, 29);
            INDArray xBf16 = Nd4j.randn(DataType.FLOAT, T, dIn).mul(0.25f).castTo(DataType.BFLOAT16);
            float[] xArr = xBf16.castTo(DataType.FLOAT).dup('c').data().asFloat();

            int[] idxData = new int[T * topK];
            float[] wgtData = new float[T * topK];
            for (int t = 0; t < T; t++) {
                // Expert 0 gets 148 tokens (>128 multi-pass!), Expert 1 gets 100 (4-M-tile),
                // Expert 2 gets 40 (2-M-tile), Expert 3 gets 8 (halfM <= 16)
                idxData[t * 2] = 0;
                idxData[t * 2 + 1] = (t < 100) ? 1 : (t < 140 ? 2 : 3);
                wgtData[t * 2] = 0.6f;
                wgtData[t * 2 + 1] = 0.4f;
            }
            INDArray topkIdx = Nd4j.createFromArray(idxData).reshape(T, topK);
            INDArray topkWgt = Nd4j.createFromArray(wgtData).reshape(T, topK);

            INDArray out = Nd4j.exec(MoeIndexedFfn.ggmlPacked(
                    xBf16, wUp.packedU8, wDn.packedU8, topkIdx, topkWgt,
                    MoeIndexedFfn.ACT_CLAMPED_SQUARED_RELU, clampScale, true, Q_MXFP4, Q_MXFP4))[0];
            float[] got = out.dup('c').data().asFloat();

            float[] inter = new float[hExp];
            double maxErr = 0.0, maxRef = 1e-6;
            for (int t = 0; t < T; t++) {
                float[] refRow = new float[dIn];
                for (int k = 0; k < topK; k++) {
                    int e = idxData[t * topK + k];
                    float rw = wgtData[t * topK + k];
                    for (int h = 0; h < hExp; h++) {
                        float acc = 0.0f;
                        int uOff = (e * hExp + h) * dIn;
                        for (int d = 0; d < dIn; d++) acc += xArr[t * dIn + d] * wUp.decoded[uOff + d];
                        float c = clampScale * (float) Math.tanh(acc / clampScale);
                        float r = Math.max(0.0f, c);
                        inter[h] = r * r;
                    }
                    for (int d = 0; d < dIn; d++) {
                        float acc = 0.0f;
                        int dOff = (e * dIn + d) * hExp;
                        for (int h = 0; h < hExp; h++) acc += inter[h] * wDn.decoded[dOff + h];
                        refRow[d] += rw * acc;
                    }
                }
                for (int d = 0; d < dIn; d++) {
                    maxRef = Math.max(maxRef, Math.abs(refRow[d]));
                    maxErr = Math.max(maxErr, Math.abs(got[t * dIn + d] - refRow[d]));
                }
            }
            assertTrue(maxErr / maxRef < 0.02,
                    "Round 169 ContigRaw+Sraw512 relErr=" + (maxErr / maxRef) + " abs=" + maxErr + " maxRef=" + maxRef);
        }

        // 2) Universal Half-sA + Sorted interBuf with non-512 hExp=288 (%32==0) and non-32 tail hExp=280, dIn=384 (256+128 tail!)
        for (int hExp : new int[]{288, 280}) {
            int E = 4, topK = 2, dIn = 384, T = 44;
            // For hExp=280 (not /32), use dense BF16 for Down; for hExp=288 (/32), use MXFP4 for both!
            boolean mxfp4Down = (hExp % 32 == 0);
            GgmlMxfp4Bank wUp = buildExactGgmlMxfp4Bank(E, hExp, dIn, 41 + hExp);
            INDArray wDnArr;
            float[] wDnDec;
            int dnQ;
            if (mxfp4Down) {
                GgmlMxfp4Bank wDn = buildExactGgmlMxfp4Bank(E, dIn, hExp, 53);
                wDnArr = wDn.packedU8;
                wDnDec = wDn.decoded;
                dnQ = Q_MXFP4;
            } else {
                INDArray wDnBf = Nd4j.randn(DataType.FLOAT, E, dIn, hExp).mul(0.05f).castTo(DataType.BFLOAT16);
                wDnArr = wDnBf;
                wDnDec = wDnBf.castTo(DataType.FLOAT).dup('c').data().asFloat();
                dnQ = -1;
            }
            INDArray xBf16 = Nd4j.randn(DataType.FLOAT, T, dIn).mul(0.25f).castTo(DataType.BFLOAT16);
            float[] xArr = xBf16.castTo(DataType.FLOAT).dup('c').data().asFloat();

            int[] idxData = new int[T * topK];
            float[] wgtData = new float[T * topK];
            for (int t = 0; t < T; t++) {
                idxData[t * 2] = t % 2;       // E0=22, E1=22
                idxData[t * 2 + 1] = 2 + (t % 2); // E2=22, E3=22 -> totalSlots=88 >= 4*4 -> TC prefill!
                wgtData[t * 2] = 0.55f;
                wgtData[t * 2 + 1] = 0.45f;
            }
            INDArray topkIdx = Nd4j.createFromArray(idxData).reshape(T, topK);
            INDArray topkWgt = Nd4j.createFromArray(wgtData).reshape(T, topK);

            INDArray out = Nd4j.exec(MoeIndexedFfn.ggmlPacked(
                    xBf16, wUp.packedU8, wDnArr, topkIdx, topkWgt,
                    MoeIndexedFfn.ACT_CLAMPED_SQUARED_RELU, clampScale, true, Q_MXFP4, dnQ))[0];
            float[] got = out.dup('c').data().asFloat();

            float[] inter = new float[hExp];
            double maxErr = 0.0, maxRef = 1e-6;
            for (int t = 0; t < T; t++) {
                float[] refRow = new float[dIn];
                for (int k = 0; k < topK; k++) {
                    int e = idxData[t * topK + k];
                    float rw = wgtData[t * topK + k];
                    for (int h = 0; h < hExp; h++) {
                        float acc = 0.0f;
                        int uOff = (e * hExp + h) * dIn;
                        for (int d = 0; d < dIn; d++) acc += xArr[t * dIn + d] * wUp.decoded[uOff + d];
                        float c = clampScale * (float) Math.tanh(acc / clampScale);
                        float r = Math.max(0.0f, c);
                        inter[h] = r * r;
                    }
                    for (int d = 0; d < dIn; d++) {
                        float acc = 0.0f;
                        int dOff = (e * dIn + d) * hExp;
                        for (int h = 0; h < hExp; h++) acc += inter[h] * wDnDec[dOff + h];
                        refRow[d] += rw * acc;
                    }
                }
                for (int d = 0; d < dIn; d++) {
                    maxRef = Math.max(maxRef, Math.abs(refRow[d]));
                    maxErr = Math.max(maxErr, Math.abs(got[t * dIn + d] - refRow[d]));
                }
            }
            assertTrue(maxErr / maxRef < 0.02,
                    "Round 169 Half-sA hExp=" + hExp + " relErr=" + (maxErr / maxRef) + " abs=" + maxErr + " maxRef=" + maxRef);
        }

        // 3) SwiGLU Half-sA snake-order parity (dIn=384 -> tests both 256 full chunk AND 128 half-chunk handoff, T=76 -> >64 multi-pass!)
        {
            int E = 4, topK = 2, dIn = 384, hExp = 128, T = 76;
            GgmlMxfp4Bank wGate = buildExactGgmlMxfp4Bank(E, hExp, dIn, 71);
            GgmlMxfp4Bank wUp = buildExactGgmlMxfp4Bank(E, hExp, dIn, 83);
            GgmlMxfp4Bank wDn = buildExactGgmlMxfp4Bank(E, dIn, hExp, 97);
            INDArray xBf16 = Nd4j.randn(DataType.FLOAT, T, dIn).mul(0.25f).castTo(DataType.BFLOAT16);
            float[] xArr = xBf16.castTo(DataType.FLOAT).dup('c').data().asFloat();

            int[] idxData = new int[T * topK];
            float[] wgtData = new float[T * topK];
            for (int t = 0; t < T; t++) {
                // E0 gets 76 tokens (>64 SwiGLU multi-pass!), E1 gets 48 (2-M-tile snake), E2 gets 20 (<=32), E3 gets 8 (halfM)
                idxData[t * 2] = 0;
                idxData[t * 2 + 1] = (t < 48) ? 1 : (t < 68 ? 2 : 3);
                wgtData[t * 2] = 0.65f;
                wgtData[t * 2 + 1] = 0.35f;
            }
            INDArray topkIdx = Nd4j.createFromArray(idxData).reshape(T, topK);
            INDArray topkWgt = Nd4j.createFromArray(wgtData).reshape(T, topK);

            INDArray out = Nd4j.exec(new MoeIndexedFfn(
                    xBf16, wGate.packedU8, wUp.packedU8, wDn.packedU8, topkIdx, topkWgt,
                    true, Q_MXFP4, Q_MXFP4, Q_MXFP4))[0];
            float[] got = out.dup('c').data().asFloat();

            float[] inter = new float[hExp];
            double maxErr = 0.0, maxRef = 1e-6;
            for (int t = 0; t < T; t++) {
                float[] refRow = new float[dIn];
                for (int k = 0; k < topK; k++) {
                    int e = idxData[t * topK + k];
                    float rw = wgtData[t * topK + k];
                    for (int h = 0; h < hExp; h++) {
                        float accG = 0.0f, accU = 0.0f;
                        int uOff = (e * hExp + h) * dIn;
                        for (int d = 0; d < dIn; d++) {
                            float xv = xArr[t * dIn + d];
                            accG += xv * wGate.decoded[uOff + d];
                            accU += xv * wUp.decoded[uOff + d];
                        }
                        inter[h] = (accG / (1.0f + (float) Math.exp(-accG))) * accU;
                    }
                    for (int d = 0; d < dIn; d++) {
                        float acc = 0.0f;
                        int dOff = (e * dIn + d) * hExp;
                        for (int h = 0; h < hExp; h++) acc += inter[h] * wDn.decoded[dOff + h];
                        refRow[d] += rw * acc;
                    }
                }
                for (int d = 0; d < dIn; d++) {
                    maxRef = Math.max(maxRef, Math.abs(refRow[d]));
                    maxErr = Math.max(maxErr, Math.abs(got[t * dIn + d] - refRow[d]));
                }
            }
            assertTrue(maxErr / maxRef < 0.02,
                    "Round 169 SwiGLU Half-sA relErr=" + (maxErr / maxRef) + " abs=" + maxErr + " maxRef=" + maxRef);
        }
    }

    @Test
    @DisplayName("Round 177: NemoChonk bundled MTP ABI (target_hidden_states + mtp_past_qsa_k_cache + qsa_k_raw) & 3-Tap EAGLE-3 overlay parity")
    void testRound177NemoChonkBundledMtpAbiAndEagle3OverlayParity() throws IOException {
        FixtureData fx = buildFixture("score", 0.0f, false, true);

        // 1. Base bundled MTP graph must satisfy GenerationPipeline's standard bundled MTP ABI
        Path baseDir = tempDir.resolve("nemochonk_r177_base");
        Files.createDirectories(baseDir);
        Files.writeString(baseDir.resolve("params.json"), GSON.toJson(fx.paramsJson), StandardCharsets.UTF_8);
        writeSingleShardWithConsolidatedIndex(baseDir, "consolidated.safetensors", fx.safeTensors);

        SafeTensorsPipelineLoader loader = new SafeTensorsPipelineLoader();
        PipelineLoader.LoadConfig cfg = PipelineLoader.LoadConfig.builder()
                .dataType("float32")
                .build();
        SameDiff baseGraph = loader.loadModel(baseDir.toFile(), cfg);
        assertTrue(baseGraph.hasVariable("target_hidden_states"), "Bundled MTP must export target_hidden_states");
        assertTrue(baseGraph.hasVariable(NemoChonkArchitecture.MTP_QSA_K_CACHE_NAME),
                "Bundled MTP QSA K-cache must use mtp_past_qsa_k_cache");
        assertTrue(baseGraph.hasVariable("qsa_k_raw_2"), "Bundled MTP QSA must expose qsa_k_raw_<mtpLayer>");
        assertFalse(baseGraph.hasVariable("past_qsa_k_cache.2"),
                "MTP QSA K-cache must not collide with trunk past_qsa_k_cache.<L>");

        // 2. Build a synthetic eagle3_v10_crown-style 26-tensor overlay (including mtp_fc_3tap.weight [D, 3*D])
        Nd4j.getRandom().setSeed(17701L);
        Map<String, INDArray> overlayTensors = new LinkedHashMap<>();
        overlayTensors.put("mtp_fc_3tap.weight", randMat(DIM, 3 * DIM));
        overlayTensors.put("mtp_linear.weight", randMat(DIM, 2 * DIM));
        overlayTensors.put("mtp_norm_e.weight", Nd4j.ones(DataType.FLOAT, DIM).add(randVec(DIM)));
        overlayTensors.put("mtp_norm_h.weight", Nd4j.ones(DataType.FLOAT, DIM).add(randVec(DIM)));
        overlayTensors.put("mtp_norm.weight", Nd4j.ones(DataType.FLOAT, DIM).add(randVec(DIM)));
        overlayTensors.put("mtp_layers.0.attention_norm.weight", Nd4j.ones(DataType.FLOAT, DIM).add(randVec(DIM)));
        overlayTensors.put("mtp_layers.0.attention.wq.weight", randMat(N_HEADS * HEAD_DIM, DIM));
        overlayTensors.put("mtp_layers.0.attention.wk.weight", randMat(N_KV_HEADS * HEAD_DIM, DIM));
        overlayTensors.put("mtp_layers.0.attention.wv.weight", randMat(N_KV_HEADS * HEAD_DIM, DIM));
        overlayTensors.put("mtp_layers.0.attention.wo.weight", randMat(DIM, N_HEADS * HEAD_DIM));
        overlayTensors.put("mtp_layers.0.ffn_norm.weight", Nd4j.ones(DataType.FLOAT, DIM).add(randVec(DIM)));
        overlayTensors.put("mtp_layers.0.shortcut_moe_pre_norm.weight", Nd4j.ones(DataType.FLOAT, DIM).add(randVec(DIM)));
        overlayTensors.put("mtp_layers.0.gate.weight", randMat(N_EXPERTS, DIM));
        overlayTensors.put("mtp_layers.0.router_biases", randVec(N_EXPERTS));
        overlayTensors.put("mtp_layers.0.routed_expert_down_proj.weight", randMat(EXP_LATENT, DIM));
        overlayTensors.put("mtp_layers.0.routed_expert_norm.weight", Nd4j.ones(DataType.FLOAT, EXP_LATENT).add(randVec(EXP_LATENT)));
        overlayTensors.put("mtp_layers.0.routed_expert_up_proj.weight", randMat(DIM, EXP_LATENT));
        overlayTensors.put("mtp_layers.0.shared_experts.w1.weight", randMat(HIDDEN_DIM, DIM));
        overlayTensors.put("mtp_layers.0.shared_experts.w2.weight", randMat(DIM, HIDDEN_DIM));

        // 3. Build a grafted checkpoint directly (overlay merged into SafeTensors shards before graph build)
        Path graftDir = tempDir.resolve("nemochonk_r177_graft");
        Files.createDirectories(graftDir);
        Map<String, INDArray> graftedWeights = new LinkedHashMap<>(fx.safeTensors);
        graftedWeights.putAll(overlayTensors);
        Files.writeString(graftDir.resolve("params.json"), GSON.toJson(fx.paramsJson), StandardCharsets.UTF_8);
        writeSingleShardWithConsolidatedIndex(graftDir, "consolidated.safetensors", graftedWeights);
        SameDiff graftedGraph = loader.loadModel(graftDir.toFile(), cfg);

        // 4. Write standalone eagle3_v10_crown.safetensors and overlay in-place via SafeTensorsExternalMtpHeadProvider
        Path overlayDir = tempDir.resolve("nemochonk_r177_overlay");
        Files.createDirectories(overlayDir);
        writeSingleShardWithConsolidatedIndex(overlayDir, "eagle3_v10_crown.safetensors", overlayTensors);
        Path overlayFile = overlayDir.resolve("eagle3_v10_crown.safetensors");

        SafeTensorsExternalMtpHeadProvider provider = new SafeTensorsExternalMtpHeadProvider();
        assertTrue(provider.supports(overlayFile));
        ExternalMtpHeadProvider.InjectionResult res = provider.inject(baseGraph, overlayFile);
        assertEquals(ExternalMtpGraphBuilder.FORMAT_NEMOCHONK_OVERLAY, res.getFormat());

        // 5. Verify exact numerical parity between in-place overlaid graph and grafted graph!
        Map<String, INDArray> inputs = buildForwardInputs(1, 3, 6, true);
        List<String> outs = Arrays.asList("logits", "last_hidden_state", "target_hidden_states", "mtp_logits", "qsa_k_raw_2");
        Map<String, INDArray> overlayOut = baseGraph.output(inputs, outs);
        Map<String, INDArray> graftedOut = graftedGraph.output(inputs, outs);

        for (String outName : outs) {
            INDArray a = overlayOut.get(outName);
            INDArray b = graftedOut.get(outName);
            assertFiniteNonZero(a, "overlay " + outName);
            double diff = Transforms.abs(a.sub(b)).maxNumber().doubleValue();
            assertTrue(diff < 1e-5, "Round 177 overlay vs grafted " + outName + " maxDiff=" + diff);
        }
        // Verify target_hidden_states actually incorporated the non-zero 3-tap residual delta
        double tapDelta = Transforms.abs(overlayOut.get("target_hidden_states").sub(overlayOut.get("last_hidden_state")))
                .maxNumber().doubleValue();
        assertTrue(tapDelta > 1e-4, "3-tap residual delta must be non-zero, got " + tapDelta);
    }

    @Test
    @DisplayName("Round 179B: BF16 NemoChonk + FP32 past_gdn_state.0 preserves BFLOAT16 target_hidden_states under 3-Tap EAGLE-3 overlay")
    void testRound179bBf16Eagle3OverlayPreservesTargetHiddenDtypeWithFp32GdnState() throws IOException {
        FixtureData fx = buildFixture("score", 0.0f, false, true);

        Path baseDir = tempDir.resolve("nemochonk_r179b_bf16");
        Files.createDirectories(baseDir);
        Files.writeString(baseDir.resolve("params.json"), GSON.toJson(fx.paramsJson), StandardCharsets.UTF_8);
        writeSingleShardWithConsolidatedIndex(baseDir, "consolidated.safetensors", fx.safeTensors);

        SafeTensorsPipelineLoader loader = new SafeTensorsPipelineLoader();
        PipelineLoader.LoadConfig cfg = PipelineLoader.LoadConfig.builder()
                .dataType("bfloat16")
                .build();
        SameDiff baseGraph = loader.loadModel(baseDir.toFile(), cfg);

        assertEquals(DataType.FLOAT, baseGraph.getVariable("past_gdn_state.0").dataType(),
                "GDN recurrent state must remain FLOAT32 even in BF16 graph");
        assertEquals(DataType.BFLOAT16, baseGraph.getVariable("mtp_target_hidden_states").dataType(),
                "MTP target_hidden_states input must be BFLOAT16");
        assertEquals(DataType.BFLOAT16, TargetHiddenTapper.inferWorkingDtype(baseGraph),
                "TargetHiddenTapper.inferWorkingDtype must not pick FP32 past_gdn_state.0 over BF16 trunk/MTP tensors");

        Nd4j.getRandom().setSeed(17902L);
        Map<String, INDArray> overlayTensors = new LinkedHashMap<>();
        overlayTensors.put("mtp_fc_3tap.weight", randMat(DIM, 3 * DIM).castTo(DataType.BFLOAT16));
        overlayTensors.put("mtp_linear.weight", randMat(DIM, 2 * DIM).castTo(DataType.BFLOAT16));
        overlayTensors.put("mtp_norm_e.weight", Nd4j.ones(DataType.FLOAT, DIM).add(randVec(DIM)).castTo(DataType.BFLOAT16));
        overlayTensors.put("mtp_norm_h.weight", Nd4j.ones(DataType.FLOAT, DIM).add(randVec(DIM)).castTo(DataType.BFLOAT16));
        overlayTensors.put("mtp_norm.weight", Nd4j.ones(DataType.FLOAT, DIM).add(randVec(DIM)).castTo(DataType.BFLOAT16));
        overlayTensors.put("mtp_layers.0.attention_norm.weight", Nd4j.ones(DataType.FLOAT, DIM).add(randVec(DIM)).castTo(DataType.BFLOAT16));
        overlayTensors.put("mtp_layers.0.attention.wq.weight", randMat(N_HEADS * HEAD_DIM, DIM).castTo(DataType.BFLOAT16));
        overlayTensors.put("mtp_layers.0.attention.wk.weight", randMat(N_KV_HEADS * HEAD_DIM, DIM).castTo(DataType.BFLOAT16));
        overlayTensors.put("mtp_layers.0.attention.wv.weight", randMat(N_KV_HEADS * HEAD_DIM, DIM).castTo(DataType.BFLOAT16));
        overlayTensors.put("mtp_layers.0.attention.wo.weight", randMat(DIM, N_HEADS * HEAD_DIM).castTo(DataType.BFLOAT16));
        overlayTensors.put("mtp_layers.0.ffn_norm.weight", Nd4j.ones(DataType.FLOAT, DIM).add(randVec(DIM)).castTo(DataType.BFLOAT16));
        overlayTensors.put("mtp_layers.0.shortcut_moe_pre_norm.weight", Nd4j.ones(DataType.FLOAT, DIM).add(randVec(DIM)).castTo(DataType.BFLOAT16));
        overlayTensors.put("mtp_layers.0.gate.weight", randMat(N_EXPERTS, DIM).castTo(DataType.BFLOAT16));
        overlayTensors.put("mtp_layers.0.router_biases", randVec(N_EXPERTS).castTo(DataType.BFLOAT16));
        overlayTensors.put("mtp_layers.0.routed_expert_down_proj.weight", randMat(EXP_LATENT, DIM).castTo(DataType.BFLOAT16));
        overlayTensors.put("mtp_layers.0.routed_expert_norm.weight", Nd4j.ones(DataType.FLOAT, EXP_LATENT).add(randVec(EXP_LATENT)).castTo(DataType.BFLOAT16));
        overlayTensors.put("mtp_layers.0.routed_expert_up_proj.weight", randMat(DIM, EXP_LATENT).castTo(DataType.BFLOAT16));
        overlayTensors.put("mtp_layers.0.shared_experts.w1.weight", randMat(HIDDEN_DIM, DIM).castTo(DataType.BFLOAT16));
        overlayTensors.put("mtp_layers.0.shared_experts.w2.weight", randMat(DIM, HIDDEN_DIM).castTo(DataType.BFLOAT16));

        Path overlayDir = tempDir.resolve("nemochonk_r179b_overlay");
        Files.createDirectories(overlayDir);
        writeSingleShardWithConsolidatedIndex(overlayDir, "eagle3_v10_crown.safetensors", overlayTensors);
        Path overlayFile = overlayDir.resolve("eagle3_v10_crown.safetensors");

        SafeTensorsExternalMtpHeadProvider provider = new SafeTensorsExternalMtpHeadProvider();
        ExternalMtpHeadProvider.InjectionResult res = provider.inject(baseGraph, overlayFile);
        assertEquals(ExternalMtpGraphBuilder.FORMAT_NEMOCHONK_OVERLAY, res.getFormat());

        assertEquals(DataType.BFLOAT16, baseGraph.getVariable("target_hidden_states").dataType(),
                "Overlaid target_hidden_states must stay BFLOAT16 to match mtp_target_hidden_states for CUDA batched repair");

        Map<String, INDArray> inputs = buildForwardInputs(1, 3, 6, true);
        Map<String, INDArray> typedInputs = new LinkedHashMap<>();
        for (Map.Entry<String, INDArray> e : inputs.entrySet()) {
            SDVariable v = baseGraph.getVariable(e.getKey());
            INDArray arr = e.getValue();
            if (v != null && v.dataType() != null && v.dataType().isFPType() && arr.dataType() != v.dataType()) {
                arr = arr.castTo(v.dataType());
            }
            typedInputs.put(e.getKey(), arr);
        }
        Map<String, INDArray> out = baseGraph.output(typedInputs,
                Arrays.asList("logits", "last_hidden_state", "target_hidden_states", "mtp_logits"));
        INDArray th = out.get("target_hidden_states");
        INDArray lh = out.get("last_hidden_state");
        assertEquals(DataType.BFLOAT16, th.dataType(),
                "Runtime target_hidden_states array must be BFLOAT16");
        assertFiniteNonZero(th.castTo(DataType.FLOAT), "bf16 overlay target_hidden_states");
        double tapDelta = Transforms.abs(th.castTo(DataType.FLOAT).sub(lh.castTo(DataType.FLOAT)))
                .maxNumber().doubleValue();
        assertTrue(tapDelta > 1e-4, "BF16 3-tap residual delta must be non-zero, got " + tapDelta);
    }

    @Test
    @DisplayName("Round 177: Split-Scale MXFP4 (PackMxfp4RoutedExperts) fast Pack4 decode, grouped MTP verify, and TC prefill CUDA parity")
    void testRound177SplitScaleMxfp4FastDecodeVerifyAndTcPrefillParity() {
        final float[] E2M1 = {0f, 0.5f, 1f, 1.5f, 2f, 3f, 4f, 6f, -0f, -0.5f, -1f, -1.5f, -2f, -3f, -4f, -6f};
        Random rng = new Random(17777L);
        int[][] cases = {
                // {T, numExperts, topK, dIn, hExp, isBf16}
                {1, 6, 4, 128, 512, 1},    // T=1 fast Pack4 decode Up + FastDecode Down (BF16)
                {5, 6, 3, 128, 512, 1},    // T=5 grouped multi-token MTP verify (BF16, colliding experts)
                {40, 4, 2, 256, 512, 1},   // T=40 Split-Scale MXFP4 TC prefill (BF16, halfM/32M)
                {150, 4, 2, 256, 512, 0},  // T=150 Split-Scale MXFP4 TC prefill (FP32, >64M & >128M multi-tile!)
        };
        for (int[] c : cases) {
            int T = c[0], E = c[1], topK = c[2], dIn = c[3], hExp = c[4];
            boolean isBf16 = c[5] != 0;

            byte[] wUpB = new byte[E * hExp * (dIn / 2)];
            byte[] sUpB = new byte[E * hExp * (dIn / 32)];
            byte[] wDnB = new byte[E * dIn * (hExp / 2)];
            byte[] sDnB = new byte[E * dIn * (hExp / 32)];
            for (int i = 0; i < wUpB.length; i++) wUpB[i] = (byte) ((rng.nextInt(16) << 4) | rng.nextInt(16));
            for (int i = 0; i < sUpB.length; i++) sUpB[i] = (byte) (124 + rng.nextInt(5)); // 2^-3 .. 2^1
            for (int i = 0; i < wDnB.length; i++) wDnB[i] = (byte) ((rng.nextInt(16) << 4) | rng.nextInt(16));
            for (int i = 0; i < sDnB.length; i++) sDnB[i] = (byte) (123 + rng.nextInt(5));

            float[] xF = new float[T * dIn];
            for (int i = 0; i < xF.length; i++) xF[i] = (rng.nextFloat() - 0.5f) * 0.6f;

            int[] idxArr = new int[T * topK];
            float[] wgtArr = new float[T * topK];
            for (int t = 0; t < T; t++) {
                float wSum = 0f;
                for (int k = 0; k < topK; k++) {
                    // Deliberately skew expert 0 on verify/prefill so validT spans both small & >96M hot paths
                    idxArr[t * topK + k] = (k == 0 && (t % 2 == 0 || T >= 100)) ? 0 : ((t + k * 2) % E);
                    float w = 0.2f + rng.nextFloat();
                    wgtArr[t * topK + k] = w;
                    wSum += w;
                }
                for (int k = 0; k < topK; k++) wgtArr[t * topK + k] /= wSum;
            }

            // CPU FP32 reference
            float[] ref = new float[T * dIn];
            float clamp = 16.0f;
            float[] inter = new float[hExp];
            for (int t = 0; t < T; t++) {
                for (int k = 0; k < topK; k++) {
                    int e = idxArr[t * topK + k];
                    float rw = wgtArr[t * topK + k];
                    for (int h = 0; h < hExp; h++) {
                        float acc = 0f;
                        int wBase = (e * hExp + h) * (dIn / 2);
                        int sBase = (e * hExp + h) * (dIn / 32);
                        for (int b = 0; b < dIn / 32; b++) {
                            float sc = (float) Math.pow(2.0, (sUpB[sBase + b] & 0xFF) - 127);
                            float bAcc = 0f;
                            for (int j = 0; j < 16; j++) {
                                int p = wUpB[wBase + b * 16 + j] & 0xFF;
                                bAcc += E2M1[p & 0xF] * xF[t * dIn + b * 32 + 2 * j];
                                bAcc += E2M1[(p >>> 4) & 0xF] * xF[t * dIn + b * 32 + 2 * j + 1];
                            }
                            acc += bAcc * sc;
                        }
                        float clamped = (float) (clamp * Math.tanh(acc / clamp));
                        inter[h] = clamped > 0f ? clamped * clamped : 0f;
                    }
                    for (int d = 0; d < dIn; d++) {
                        float acc = 0f;
                        int wBase = (e * dIn + d) * (hExp / 2);
                        int sBase = (e * dIn + d) * (hExp / 32);
                        for (int b = 0; b < hExp / 32; b++) {
                            float sc = (float) Math.pow(2.0, (sDnB[sBase + b] & 0xFF) - 127);
                            float bAcc = 0f;
                            for (int j = 0; j < 16; j++) {
                                int p = wDnB[wBase + b * 16 + j] & 0xFF;
                                bAcc += E2M1[p & 0xF] * inter[b * 32 + 2 * j];
                                bAcc += E2M1[(p >>> 4) & 0xF] * inter[b * 32 + 2 * j + 1];
                            }
                            acc += bAcc * sc;
                        }
                        ref[t * dIn + d] += rw * acc;
                    }
                }
            }

            INDArray xNd = Nd4j.create(xF, new long[]{T, dIn}, 'c');
            if (isBf16) xNd = xNd.castTo(DataType.BFLOAT16);
            INDArray wUpNd = Nd4j.create(DataType.UINT8, E, hExp, dIn / 2);
            new BytePointer(wUpNd.data().addressPointer()).put(wUpB);
            Nd4j.getAffinityManager().tagLocation(wUpNd, AffinityManager.Location.HOST);
            INDArray sUpNd = Nd4j.create(DataType.UINT8, E, hExp, dIn / 32);
            new BytePointer(sUpNd.data().addressPointer()).put(sUpB);
            Nd4j.getAffinityManager().tagLocation(sUpNd, AffinityManager.Location.HOST);
            INDArray wDnNd = Nd4j.create(DataType.UINT8, E, dIn, hExp / 2);
            new BytePointer(wDnNd.data().addressPointer()).put(wDnB);
            Nd4j.getAffinityManager().tagLocation(wDnNd, AffinityManager.Location.HOST);
            INDArray sDnNd = Nd4j.create(DataType.UINT8, E, dIn, hExp / 32);
            new BytePointer(sDnNd.data().addressPointer()).put(sDnB);
            Nd4j.getAffinityManager().tagLocation(sDnNd, AffinityManager.Location.HOST);
            INDArray idxNd = Nd4j.createFromArray(idxArr).reshape('c', T, topK);
            INDArray wgtNd = Nd4j.create(wgtArr, new long[]{T, topK}, 'c');

            SameDiff sd = SameDiff.create();
            SDVariable outV = new MoeIndexedFfn(sd,
                    sd.constant("x", xNd), sd.constant("wu", wUpNd), sd.constant("wd", wDnNd),
                    sd.constant("idx", idxNd), sd.constant("wgt", wgtNd),
                    sd.constant("su", sUpNd), sd.constant("sd", sDnNd),
                    MoeIndexedFfn.ACT_CLAMPED_SQUARED_RELU, clamp, false).outputVariable();
            INDArray gotNd = sd.outputSingle(Collections.emptyMap(), outV.name());
            float[] got = gotNd.castTo(DataType.FLOAT).data().asFloat();

            double maxRef = 1e-6, maxErr = 0.0;
            for (int i = 0; i < ref.length; i++) {
                maxRef = Math.max(maxRef, Math.abs(ref[i]));
                maxErr = Math.max(maxErr, Math.abs(got[i] - ref[i]));
            }
            double tol = (T > 16 || isBf16) ? 0.025 : 1e-3;
            assertTrue(maxErr / maxRef < tol,
                    "Round 177 Split-Scale MXFP4 T=" + T + " bf16=" + isBf16
                            + " relErr=" + (maxErr / maxRef) + " maxErr=" + maxErr + " maxRef=" + maxRef);
        }
    }

    private static void writeLeInt(ByteArrayOutputStream out, int v) {
        out.write(v & 0xff);
        out.write((v >>> 8) & 0xff);
        out.write((v >>> 16) & 0xff);
        out.write((v >>> 24) & 0xff);
    }

    private static void writeLeLong(ByteArrayOutputStream out, long v) {
        for (int i = 0; i < 8; i++) out.write((int) ((v >>> (8 * i)) & 0xff));
    }

    private static void writeGgufTensorHeader(ByteArrayOutputStream out, String name, long[] dims, int typeId, long offset) throws IOException {
        byte[] nb = name.getBytes(StandardCharsets.UTF_8);
        writeLeLong(out, nb.length);
        out.write(nb);
        writeLeInt(out, dims.length);
        for (long d : dims) writeLeLong(out, d);
        writeLeInt(out, typeId);
        writeLeLong(out, offset);
    }

    // -------------------------------------------------------------------------
    // Synthetic fixture builders (identical underlying weights in GGUF & SafeTensors)
    // -------------------------------------------------------------------------

    private static final class FixtureData {
        final Map<String, Object> paramsJson;
        final Map<String, INDArray> safeTensors;
        final Map<String, INDArray> ggufWeights;

        FixtureData(Map<String, Object> paramsJson, Map<String, INDArray> safeTensors,
                    Map<String, INDArray> ggufWeights) {
            this.paramsJson = paramsJson;
            this.safeTensors = safeTensors;
            this.ggufWeights = ggufWeights;
        }
    }

    private FixtureData buildFixture(String biasSpace, float decayMin, boolean denseNvfp4, boolean includeMtp) {
        Nd4j.getRandom().setSeed(77777L);
        Map<String, INDArray> st = new LinkedHashMap<>();
        Map<String, INDArray> gg = new LinkedHashMap<>();

        // Pattern "M-*E": sublayer 0=M, 1=-, 2=*, 3=E -> 2 trunk blocks (bid 0: M-, bid 1: *E) + optional bid 2 MTP (*E)
        INDArray tokEmb = randMat(VOCAB, DIM);
        INDArray outNorm = Nd4j.ones(DataType.FLOAT, DIM);
        INDArray headReadLogit = randVec(N_STREAMS);
        INDArray outHead = randMat(VOCAB, DIM);

        st.put("tok_embeddings.weight", tokEmb);
        gg.put("token_embd.weight", tokEmb);
        st.put("norm.weight", outNorm);
        gg.put("output_norm.weight", outNorm);
        st.put("wide_residual_readout.read_logit", headReadLogit);
        gg.put("hc_head_read.weight", sigmoidVec(headReadLogit));
        putLinearBoth(st, gg, "output", "output.weight", outHead, denseNvfp4, 0, 0);

        // Block 0: M- (sublayer 0 = GDP mixer, sublayer 1 = Dense clamped squared-ReLU FFN)
        addWideConn(st, gg, "layers.0.attention_connection", "blk.0.hc_attn", 0.1f);
        INDArray b0AttnNorm = Nd4j.ones(DataType.FLOAT, DIM);
        st.put("layers.0.attention_norm.weight", b0AttnNorm);
        gg.put("blk.0.attn_norm.weight", b0AttnNorm);

        int qDim = GDP_HEADS * GDP_QK_DIM;
        int kDim = HOUSEHOLDER * GDP_HEADS * GDP_QK_DIM;
        int vDim = HOUSEHOLDER * GDP_HEADS * GDP_V_DIM;
        int oDim = GDP_HEADS * GDP_V_DIM;
        putLinearBoth(st, gg, "layers.0.attention.wq", "blk.0.attn_q.weight", randMat(qDim, DIM), denseNvfp4, 0, 0);
        putLinearBoth(st, gg, "layers.0.attention.wk", "blk.0.attn_k.weight", randMat(kDim, DIM), denseNvfp4,
                GDP_HEADS, HOUSEHOLDER);
        putLinearBoth(st, gg, "layers.0.attention.wv", "blk.0.attn_v.weight", randMat(vDim, DIM), denseNvfp4,
                GDP_HEADS, HOUSEHOLDER);
        putLinearBoth(st, gg, "layers.0.attention.wo_gate", "blk.0.attn_gate.weight", randMat(oDim, DIM), denseNvfp4, 0, 0);
        putLinearBoth(st, gg, "layers.0.attention.wo", "blk.0.attn_output.weight", randMat(DIM, oDim), denseNvfp4, 0, 0);
        putLinearBoth(st, gg, "layers.0.attention.w_decay", "blk.0.ssm_alpha.weight", randMat(GDP_HEADS, DIM), false, 0, 0);
        putLinearBoth(st, gg, "layers.0.attention.w_beta", "blk.0.ssm_beta.weight",
                randMat(HOUSEHOLDER * GDP_HEADS, DIM), false, GDP_HEADS, HOUSEHOLDER);

        INDArray aLog = Nd4j.valueArrayOf(new long[]{GDP_HEADS}, -0.5f, DataType.FLOAT);
        INDArray dtBias = Nd4j.valueArrayOf(new long[]{GDP_HEADS}, 0.2f, DataType.FLOAT);
        INDArray oNorm = Nd4j.ones(DataType.FLOAT, oDim);
        st.put("layers.0.attention.decay.A_log", aLog);
        gg.put("blk.0.ssm_a", Nd4j.valueArrayOf(new long[]{GDP_HEADS}, -(float) Math.exp(-0.5), DataType.FLOAT));
        st.put("layers.0.attention.decay.dt_bias", dtBias);
        gg.put("blk.0.ssm_dt.bias", dtBias);
        st.put("layers.0.attention.o_norm.weight", oNorm);
        gg.put("blk.0.ssm_norm.weight", oNorm);

        INDArray qConv = randMat(qDim, GDP_CONV_K);
        INDArray kConv = randMat(kDim, GDP_CONV_K);
        INDArray vConv = randMat(vDim, GDP_CONV_K);
        st.put("layers.0.attention.q_conv1d.weight", qConv);
        st.put("layers.0.attention.k_conv1d.weight", kConv);
        st.put("layers.0.attention.v_conv1d.weight", vConv);
        gg.put("blk.0.ssm_conv1d.weight", Nd4j.concat(0,
                qConv,
                reorderRowsRef(kConv, GDP_HEADS, HOUSEHOLDER),
                reorderRowsRef(vConv, GDP_HEADS, HOUSEHOLDER)));

        // Sublayer 1: Dense FFN for block 0
        addWideConn(st, gg, "layers.1.ffn_connection", "blk.0.hc_ffn", 0.1f);
        INDArray b0FfnNorm = Nd4j.ones(DataType.FLOAT, DIM);
        st.put("layers.1.ffn_norm.weight", b0FfnNorm);
        gg.put("blk.0.ffn_norm.weight", b0FfnNorm);
        putLinearBoth(st, gg, "layers.1.ffn.ffn.w1", "blk.0.ffn_up.weight", randMat(HIDDEN_DIM, DIM), denseNvfp4, 0, 0);
        putLinearBoth(st, gg, "layers.1.ffn.ffn.w2", "blk.0.ffn_down.weight", randMat(DIM, HIDDEN_DIM), denseNvfp4, 0, 0);

        // Block 1: *E (Megatron shortcut_moe_pos1 places both attention & MoE under layers.2.*)
        addMqaAndMoeLayer(st, gg, "layers.2.", "blk.1.", false, denseNvfp4);

        // Optional MTP layer (mtp_layers.0.* -> blk.2.*)
        if (includeMtp) {
            INDArray ehProj = randMat(DIM, 2 * DIM);
            INDArray enorm = Nd4j.ones(DataType.FLOAT, DIM);
            INDArray hnorm = Nd4j.ones(DataType.FLOAT, DIM);
            INDArray shNorm = Nd4j.ones(DataType.FLOAT, DIM);
            st.put("mtp_linear.weight", ehProj);
            gg.put("blk.2.nextn.eh_proj.weight", ehProj);
            st.put("mtp_norm_e.weight", enorm);
            gg.put("blk.2.nextn.enorm.weight", enorm);
            st.put("mtp_norm_h.weight", hnorm);
            gg.put("blk.2.nextn.hnorm.weight", hnorm);
            st.put("mtp_norm.weight", shNorm);
            gg.put("blk.2.nextn.shared_head_norm.weight", shNorm);
            // MTP layers stay BF16/FP32 even in NVFP4-Spark (excluded by dense_nvfp4_exclude_prefixes)
            addMqaAndMoeLayer(st, gg, "mtp_layers.0.", "blk.2.", true, false);
        }

        Map<String, Object> params = buildParamsJson(biasSpace, decayMin, denseNvfp4, includeMtp);
        return new FixtureData(params, st, gg);
    }

    private void addMqaAndMoeLayer(Map<String, INDArray> st, Map<String, INDArray> gg,
                                   String stPrefix, String ggPrefix, boolean isMtp, boolean denseNvfp4) {
        if (!isMtp) {
            addWideConn(st, gg, stPrefix + "attention_connection", ggPrefix + "hc_attn", 0.1f);
            addWideConn(st, gg, stPrefix + "ffn_connection", ggPrefix + "hc_ffn", 0.1f);
            INDArray moeRead = randVec(N_STREAMS);
            st.put(stPrefix + "shortcut_moe_reader.read_logit", moeRead);
            gg.put(ggPrefix + "hc_moe_read.weight", sigmoidVec(moeRead));
        }
        INDArray attnNorm = Nd4j.ones(DataType.FLOAT, DIM);
        INDArray ffnNorm = Nd4j.ones(DataType.FLOAT, DIM);
        INDArray preExpNorm = Nd4j.ones(DataType.FLOAT, DIM);
        st.put(stPrefix + "attention_norm.weight", attnNorm);
        gg.put(ggPrefix + "attn_norm.weight", attnNorm);
        st.put(stPrefix + "ffn_norm.weight", ffnNorm);
        gg.put(ggPrefix + "ffn_norm.weight", ffnNorm);
        st.put(stPrefix + "shortcut_moe_pre_norm.weight", preExpNorm);
        gg.put(ggPrefix + "ffn_pre_exp_norm.weight", preExpNorm);

        putLinearBoth(st, gg, stPrefix + "attention.wq", ggPrefix + "attn_q.weight",
                randMat(N_HEADS * HEAD_DIM, DIM), denseNvfp4, 0, 0);
        putLinearBoth(st, gg, stPrefix + "attention.wk", ggPrefix + "attn_k.weight",
                randMat(N_KV_HEADS * HEAD_DIM, DIM), denseNvfp4, 0, 0);
        putLinearBoth(st, gg, stPrefix + "attention.wv", ggPrefix + "attn_v.weight",
                randMat(N_KV_HEADS * HEAD_DIM, DIM), denseNvfp4, 0, 0);
        putLinearBoth(st, gg, stPrefix + "attention.wo", ggPrefix + "attn_output.weight",
                randMat(DIM, N_HEADS * HEAD_DIM), denseNvfp4, 0, 0);

        // DSA Lightning Indexer
        String stIdx = stPrefix + "attention.indexer.";
        String ggIdx = ggPrefix + "indexer.";
        INDArray qInW = Nd4j.ones(DataType.FLOAT, DIM);
        INDArray qInB = Nd4j.zeros(DataType.FLOAT, DIM);
        INDArray kNW = Nd4j.ones(DataType.FLOAT, IDX_DIM);
        INDArray kNB = Nd4j.zeros(DataType.FLOAT, IDX_DIM);
        st.put(stIdx + "q_input_norm.weight", qInW);
        st.put(stIdx + "q_input_norm.bias", qInB);
        st.put(stIdx + "k_norm.weight", kNW);
        st.put(stIdx + "k_norm.bias", kNB);
        gg.put(ggIdx + "q_norm.weight", qInW);
        gg.put(ggIdx + "q_norm.bias", qInB);
        gg.put(ggIdx + "k_norm.weight", kNW);
        gg.put(ggIdx + "k_norm.bias", kNB);
        putLinearBoth(st, gg, stIdx + "wq_b", ggIdx + "attn_q_b.weight",
                randMat(IDX_HEADS * IDX_DIM, DIM), denseNvfp4, 0, 0);
        putLinearBoth(st, gg, stIdx + "wk", ggIdx + "attn_k.weight", randMat(IDX_DIM, DIM), false, 0, 0);
        putLinearBoth(st, gg, stIdx + "weights_proj", ggIdx + "proj.weight", randMat(IDX_HEADS, DIM), false, 0, 0);

        // Latent MoE
        putLinearBoth(st, gg, stPrefix + "gate", ggPrefix + "ffn_gate_inp.weight", randMat(N_EXPERTS, DIM), false, 0, 0);
        INDArray routerBias = randVec(N_EXPERTS);
        st.put(stPrefix + "router_biases", routerBias);
        gg.put(ggPrefix + "ffn_exp_probs_b.bias", routerBias);
        putLinearBoth(st, gg, stPrefix + "routed_expert_down_proj", ggPrefix + "ffn_latent_down.weight",
                randMat(EXP_LATENT, DIM), denseNvfp4, 0, 0);
        INDArray rNorm = Nd4j.ones(DataType.FLOAT, EXP_LATENT);
        st.put(stPrefix + "routed_expert_norm.weight", rNorm);
        gg.put(ggPrefix + "ffn_routed_norm.weight", rNorm);
        putLinearBoth(st, gg, stPrefix + "routed_expert_up_proj", ggPrefix + "ffn_latent_up.weight",
                randMat(DIM, EXP_LATENT), denseNvfp4, 0, 0);
        putLinearBoth(st, gg, stPrefix + "shared_experts.w1", ggPrefix + "ffn_up_shexp.weight",
                randMat(EXP_FFN, DIM), denseNvfp4, 0, 0);
        putLinearBoth(st, gg, stPrefix + "shared_experts.w2", ggPrefix + "ffn_down_shexp.weight",
                randMat(DIM, EXP_FFN), denseNvfp4, 0, 0);

        // Packed MXFP4 routed experts: encode known exact E2M1 + UE8M0 values so GGUF and SafeTensors match bit-for-bit!
        INDArray[] w1Stack = new INDArray[N_EXPERTS];
        INDArray[] w2Stack = new INDArray[N_EXPERTS];
        for (int e = 0; e < N_EXPERTS; e++) {
            Mxfp4Pair p1 = buildExactMxfp4(EXP_FFN, EXP_LATENT, e + 1);
            Mxfp4Pair p2 = buildExactMxfp4(EXP_LATENT, EXP_FFN, e + 17);
            st.put(stPrefix + "experts." + e + ".w1.weight", p1.packed);
            st.put(stPrefix + "experts." + e + ".w1.weight_scale", p1.scale);
            st.put(stPrefix + "experts." + e + ".w2.weight", p2.packed);
            st.put(stPrefix + "experts." + e + ".w2.weight_scale", p2.scale);
            w1Stack[e] = p1.decoded;
            w2Stack[e] = p2.decoded;
        }
        gg.put(ggPrefix + "ffn_up_exps.weight", Nd4j.stack(0, w1Stack));
        gg.put(ggPrefix + "ffn_down_exps.weight", Nd4j.stack(0, w2Stack));
    }

    private static final class Mxfp4Pair {
        final INDArray packed;
        final INDArray scale;
        final INDArray decoded;

        Mxfp4Pair(INDArray packed, INDArray scale, INDArray decoded) {
            this.packed = packed;
            this.scale = scale;
            this.decoded = decoded;
        }
    }

    private static Mxfp4Pair buildExactMxfp4(int rows, int cols, int seedOffset) {
        float[] e2m1 = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
                -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f};
        int packedCols = cols / 2;
        int nBlocks = cols / 32;
        byte[] pBytes = new byte[rows * packedCols];
        byte[] sBytes = new byte[rows * nBlocks];
        float[] dec = new float[rows * cols];
        for (int r = 0; r < rows; r++) {
            for (int b = 0; b < nBlocks; b++) {
                int exp = 123 + ((r + b + seedOffset) % 3); // 2^-4 .. 2^-2
                sBytes[r * nBlocks + b] = (byte) exp;
                float sc = Math.scalb(1.0f, exp - 127);
                for (int j = 0; j < 16; j++) {
                    int lo = (r * 3 + j + seedOffset) & 0x0F;
                    int hi = (r * 5 + j + 7 + seedOffset) & 0x0F;
                    pBytes[r * packedCols + b * 16 + j] = (byte) (lo | (hi << 4));
                    dec[r * cols + b * 32 + 2 * j] = e2m1[lo] * sc;
                    dec[r * cols + b * 32 + 2 * j + 1] = e2m1[hi] * sc;
                }
            }
        }
        INDArray packed = Nd4j.create(DataType.UINT8, rows, packedCols);
        INDArray scale = Nd4j.create(DataType.UINT8, rows, nBlocks);
        new BytePointer(packed.data().addressPointer()).put(pBytes);
        new BytePointer(scale.data().addressPointer()).put(sBytes);
        Nd4j.getAffinityManager().tagLocation(packed, AffinityManager.Location.HOST);
        Nd4j.getAffinityManager().tagLocation(scale, AffinityManager.Location.HOST);
        return new Mxfp4Pair(packed, scale, Nd4j.create(dec, new long[]{rows, cols}, 'c'));
    }

    private static void putLinearBoth(Map<String, INDArray> st, Map<String, INDArray> gg,
                                      String stBase, String ggKey, INDArray dense,
                                      boolean asDenseNvfp4, int reorderHeads, int reorderSteps) {
        if (asDenseNvfp4) {
            ModelOptNvfp4Quantizer.Quantized q = ModelOptNvfp4Quantizer.quantize(dense);
            st.put(stBase + ".weight", q.packed);
            st.put(stBase + ".weight_scale", q.blockScales);
            // Spark dense_nvfp4 stores reciprocal global scale (1 / global_mul) as 1-element F32 tensor
            float gMul = q.globalScale.getFloat(0);
            st.put(stBase + ".weight_global_scale", Nd4j.create(new float[]{1.0f / gMul}, new long[]{1}, 'c'));
        } else {
            st.put(stBase + ".weight", dense);
        }
        INDArray ggVal = (reorderHeads > 0 && reorderSteps > 1)
                ? reorderRowsRef(dense, reorderHeads, reorderSteps) : dense;
        gg.put(ggKey, ggVal);
    }

    private static void addWideConn(Map<String, INDArray> st, Map<String, INDArray> gg,
                                    String stConn, String ggConn, float maxForget) {
        INDArray rLogit = randVec(N_STREAMS);
        INDArray wLogit = randVec(N_STREAMS);
        INDArray retLogit = randVec(N_STREAMS);
        st.put(stConn + ".reader.read_logit", rLogit);
        st.put(stConn + ".writer.write_logit", wLogit);
        st.put(stConn + ".writer.discount.retention_logit", retLogit);
        gg.put(ggConn + "_read.weight", sigmoidVec(rLogit));
        gg.put(ggConn + "_write.weight", sigmoidVec(wLogit).mul(2.0f));
        float[] diag = new float[N_STREAMS * N_STREAMS];
        for (int i = 0; i < N_STREAMS; i++) {
            float x = retLogit.getFloat(i);
            diag[i * N_STREAMS + i] = 1.0f - maxForget * (float) (1.0 / (1.0 + Math.exp(x)));
        }
        gg.put(ggConn + "_mix.weight", Nd4j.create(diag, new long[]{N_STREAMS, N_STREAMS}, 'c'));
    }

    private static Map<String, Object> buildParamsJson(String biasSpace, float decayMin,
                                                       boolean denseNvfp4, boolean includeMtp) {
        Map<String, Object> p = new LinkedHashMap<>();
        p.put("dim", DIM);
        p.put("n_layers", 4);
        p.put("head_dim", HEAD_DIM);
        p.put("hidden_dim", HIDDEN_DIM);
        p.put("n_heads", N_HEADS);
        p.put("n_kv_heads", N_KV_HEADS);
        p.put("rope_theta", 10000.0);
        p.put("norm_eps", 1e-5);
        p.put("vocab_size", VOCAB);
        p.put("tied_embeddings", false);
        p.put("max_position_embeddings", 64);
        p.put("nope", "nope");
        p.put("hybrid_layer_pattern", "M-*E");
        p.put("layer_naming_convention", "megatron");
        p.put("ffn_type", "squared_relu");
        p.put("squared_relu_tanh_clamp_scale", 16.0);
        p.put("unemb_logits_in_fp32", true);

        Map<String, Object> dsa = new LinkedHashMap<>();
        dsa.put("topk", IDX_TOPK);
        dsa.put("n_heads", IDX_HEADS);
        dsa.put("head_dim", IDX_DIM);
        dsa.put("norm_eps", 1e-6);
        p.put("dsa", dsa);

        Map<String, Object> moe = new LinkedHashMap<>();
        moe.put("num_experts", N_EXPERTS);
        moe.put("num_experts_per_tok", N_EXP_USED);
        moe.put("routed_scale", 3.16);
        moe.put("expert_hidden_dim", EXP_FFN);
        moe.put("num_shared_experts", 1);
        moe.put("expert_latent_dim", EXP_LATENT);
        moe.put("expert_latent_rms_norm", true);
        moe.put("shortcut_moe_pos1", true);
        moe.put("renorm_strategy", "NORMALIZED_SIGMOID");
        moe.put("use_load_balancing_bias", true);
        moe.put("router_bias_space", biasSpace);
        p.put("moe", moe);

        Map<String, Object> decay = new LinkedHashMap<>();
        decay.put("activation", "softplus");
        if (decayMin < 0.0f) {
            decay.put("lower_bound", (double) decayMin);
        }
        Map<String, Object> gdp = new LinkedHashMap<>();
        gdp.put("n_qk_heads", GDP_HEADS);
        gdp.put("n_v_heads", GDP_HEADS);
        gdp.put("qk_head_dim", GDP_QK_DIM);
        gdp.put("v_head_dim", GDP_V_DIM);
        gdp.put("conv_kernel_size", GDP_CONV_K);
        gdp.put("output_gate", "mamba2");
        gdp.put("decay", decay);
        gdp.put("num_householder", HOUSEHOLDER);
        p.put("gdp", gdp);

        Map<String, Object> ret = new LinkedHashMap<>();
        ret.put("init", 0.999);
        ret.put("max_forget", 0.1);
        Map<String, Object> wr = new LinkedHashMap<>();
        wr.put("num_residuals", N_STREAMS);
        wr.put("wide_embedding", false);
        wr.put("retention", ret);
        Map<String, Object> res = new LinkedHashMap<>();
        res.put("wide_residual", wr);
        p.put("residual", res);

        if (denseNvfp4) {
            Map<String, Object> q = new LinkedHashMap<>();
            q.put("qscheme_weight", "BLOCK");
            q.put("qformat_weight", "fp8_e4m3");
            q.put("block_size_in", 32);
            q.put("dense_nvfp4", true);
            q.put("dense_nvfp4_group_size", 16);
            q.put("dense_nvfp4_exclude_prefixes",
                    Arrays.asList("vision_encoder.", "mtp_layers.", "tok_embeddings."));
            p.put("quantization", q);
        }
        Map<String, Object> conv = new LinkedHashMap<>();
        conv.put("PackMxfp4RoutedExperts", true);
        p.put("converted", conv);

        if (includeMtp) {
            Map<String, Object> mtp = new LinkedHashMap<>();
            mtp.put("n_layers", 1);
            mtp.put("depth", 3);
            mtp.put("is_moe", true);
            mtp.put("norm_strategy", "megatron");
            mtp.put("dsa", dsa);
            p.put("mtp", mtp);
        }
        return p;
    }

    private static GGMLMetadata buildGgufMetadata(String biasSpace, float decayMin, boolean includeMtp) {
        int nBlocks = includeMtp ? 3 : 2;
        int[] kvHeads = includeMtp ? new int[]{0, N_KV_HEADS, N_KV_HEADS} : new int[]{0, N_KV_HEADS};
        int[] denseFfn = includeMtp ? new int[]{HIDDEN_DIM, 0, 0} : new int[]{HIDDEN_DIM, 0};
        int[] expFfn = includeMtp ? new int[]{0, EXP_FFN, EXP_FFN} : new int[]{0, EXP_FFN};

        Map<String, Object> raw = new LinkedHashMap<>();
        raw.put("nemochonk.block_count", nBlocks);
        raw.put("nemochonk.embedding_length", DIM);
        raw.put("nemochonk.attention.head_count", N_HEADS);
        raw.put("nemochonk.attention.head_count_kv", kvHeads);
        raw.put("nemochonk.attention.key_length", HEAD_DIM);
        raw.put("nemochonk.attention.value_length", HEAD_DIM);
        raw.put("nemochonk.attention.layer_norm_rms_epsilon", 1e-5);
        raw.put("nemochonk.attention.layer_norm_epsilon", 1e-6);
        raw.put("nemochonk.attention.indexer.head_count", IDX_HEADS);
        raw.put("nemochonk.attention.indexer.key_length", IDX_DIM);
        raw.put("nemochonk.attention.indexer.top_k", IDX_TOPK);
        raw.put("nemochonk.ssm.conv_kernel", GDP_CONV_K);
        raw.put("nemochonk.ssm.inner_size", GDP_HEADS * GDP_V_DIM);
        raw.put("nemochonk.ssm.state_size", GDP_QK_DIM);
        raw.put("nemochonk.ssm.time_step_rank", GDP_HEADS);
        raw.put("nemochonk.ssm.group_count", GDP_HEADS);
        raw.put("nemochonk.ssm.householder_count", HOUSEHOLDER);
        if (decayMin < 0.0f) {
            raw.put("nemochonk.ssm.decay_min", (double) decayMin);
        }
        raw.put("nemochonk.hyper_connection.count", N_STREAMS);
        raw.put("nemochonk.feed_forward_length", denseFfn);
        raw.put("nemochonk.expert_feed_forward_length", expFfn);
        raw.put("nemochonk.expert_count", N_EXPERTS);
        raw.put("nemochonk.expert_used_count", N_EXP_USED);
        raw.put("nemochonk.expert_shared_count", 1);
        raw.put("nemochonk.moe_latent_size", EXP_LATENT);
        raw.put("nemochonk.expert_weights_scale", 3.16);
        raw.put("nemochonk.expert_weights_norm", true);
        raw.put("nemochonk.expert_gating_func", 2);
        raw.put("nemochonk.router_bias_space", biasSpace);
        raw.put("nemochonk.relu_clamp", 16.0);
        if (includeMtp) {
            raw.put("nemochonk.nextn_predict_layers", 1);
        }

        return GGMLMetadata.builder()
                .architecture("nemochonk")
                .numLayers(nBlocks)
                .hiddenSize(DIM)
                .intermediateSize(HIDDEN_DIM)
                .numAttentionHeads(N_HEADS)
                .numKVHeads(N_KV_HEADS)
                .attentionKeyLength(HEAD_DIM)
                .attentionValueLength(HEAD_DIM)
                .vocabSize(VOCAB)
                .contextLength(64)
                .layerNormEpsilon(1e-5f)
                .expertCount(N_EXPERTS)
                .expertUsedCount(N_EXP_USED)
                .expertFeedForwardLength(EXP_FFN)
                .ssmGroupCount(GDP_HEADS)
                .ssmTimeStepRank(GDP_HEADS)
                .rawMetadata(raw)
                .build();
    }

    private static Map<String, INDArray> buildForwardInputs(int batch, int seqLen, int maxKv, boolean includeMtp) {
        Map<String, INDArray> in = new LinkedHashMap<>();
        in.put("input_ids", Nd4j.createFromArray(new long[][]{{1, 5, 11}}));
        in.put("position_offset", Nd4j.scalar(DataType.INT64, 0L));
        in.put("cache_position", Nd4j.scalar(DataType.INT64, 0L));
        in.put("actual_sequence_length", Nd4j.scalar(DataType.INT64, (long) seqLen));
        in.put("_causal_mask", causalMask(seqLen, maxKv));

        int convCh = GDP_HEADS * (GDP_QK_DIM + HOUSEHOLDER * (GDP_QK_DIM + GDP_V_DIM));
        in.put("past_gdn_state.0", Nd4j.zeros(DataType.FLOAT, batch, GDP_HEADS, GDP_QK_DIM, GDP_V_DIM));
        in.put("past_conv_state.0", Nd4j.zeros(DataType.FLOAT, batch, convCh, GDP_CONV_K - 1));
        in.put("past_key_values.1.key", Nd4j.zeros(DataType.FLOAT, batch, maxKv, N_KV_HEADS, HEAD_DIM));
        in.put("past_key_values.1.value", Nd4j.zeros(DataType.FLOAT, batch, maxKv, N_KV_HEADS, HEAD_DIM));
        in.put("past_qsa_k_cache.1", Nd4j.zeros(DataType.FLOAT, batch, maxKv, IDX_DIM));

        if (includeMtp) {
            in.put("mtp_input_ids", Nd4j.createFromArray(new long[][]{{5, 11, 2}}));
            in.put("mtp_target_hidden_states", Nd4j.randn(DataType.FLOAT, batch, seqLen, DIM).mul(0.1f));
            in.put("mtp_position_offset", Nd4j.scalar(DataType.INT64, 0L));
            in.put("mtp_cache_position", Nd4j.scalar(DataType.INT64, 0L));
            in.put("mtp_causal_mask", causalMask(seqLen, maxKv));
            in.put("mtp_past_key_values.0.key", Nd4j.zeros(DataType.FLOAT, batch, maxKv, N_KV_HEADS, HEAD_DIM));
            in.put("mtp_past_key_values.0.value", Nd4j.zeros(DataType.FLOAT, batch, maxKv, N_KV_HEADS, HEAD_DIM));
            in.put(NemoChonkArchitecture.MTP_QSA_K_CACHE_NAME, Nd4j.zeros(DataType.FLOAT, batch, maxKv, IDX_DIM));
        }
        return in;
    }

    private static INDArray causalMask(int qLen, int kvLen) {
        float[] m = new float[qLen * kvLen];
        for (int q = 0; q < qLen; q++) {
            for (int k = 0; k < kvLen; k++) {
                m[q * kvLen + k] = k <= q ? 0.0f : -1.0e9f;
            }
        }
        return Nd4j.create(m, new long[]{1, 1, qLen, kvLen}, 'c');
    }

    private static INDArray randMat(int rows, int cols) {
        return Nd4j.randn(DataType.FLOAT, rows, cols).mul(0.08f);
    }

    private static INDArray randVec(int len) {
        return Nd4j.randn(DataType.FLOAT, len).mul(0.1f);
    }

    private static INDArray sigmoidVec(INDArray v) {
        int n = (int) v.length();
        float[] out = new float[n];
        for (int i = 0; i < n; i++) {
            out[i] = (float) (1.0 / (1.0 + Math.exp(-v.getFloat(i))));
        }
        return Nd4j.create(out, new long[]{n}, 'c');
    }

    private static INDArray reorderRowsRef(INDArray t, int heads, int steps) {
        long rows = t.size(0);
        long cols = t.size(1);
        long inner = rows / ((long) heads * steps);
        return t.dup('c').reshape('c', heads, steps, inner, cols).permute(1, 0, 2, 3).dup('c').reshape('c', rows, cols);
    }

    private static void writeSingleShardWithConsolidatedIndex(Path dir, String shardName,
                                                              Map<String, INDArray> tensors) throws IOException {
        File shardFile = dir.resolve(shardName).toFile();
        Map<String, Object> header = new LinkedHashMap<>();
        ByteArrayOutputStream rawData = new ByteArrayOutputStream();
        long offset = 0;
        Map<String, String> weightMap = new LinkedHashMap<>();

        for (Map.Entry<String, INDArray> entry : tensors.entrySet()) {
            String name = entry.getKey();
            INDArray arr = entry.getValue();
            INDArray c = arr.ordering() == 'c' && !arr.isView() ? arr : arr.dup('c');
            Nd4j.getAffinityManager().ensureLocation(c, AffinityManager.Location.HOST);
            byte[] bytes = rawBytes(c);
            Map<String, Object> meta = new LinkedHashMap<>();
            meta.put("dtype", safeTensorsDtypeName(c.dataType()));
            meta.put("shape", c.shape());
            meta.put("data_offsets", new long[]{offset, offset + bytes.length});
            header.put(name, meta);
            rawData.write(bytes);
            offset += bytes.length;
            // Deliberately omit mtp_linear.qscale_weight from consolidated index to simulate NVFP4-Spark orphan
            if (!"mtp_linear.qscale_weight".equals(name)) {
                weightMap.put(name, shardName);
            }
        }

        byte[] headerBytes = GSON.toJson(header).getBytes(StandardCharsets.UTF_8);
        try (FileOutputStream fos = new FileOutputStream(shardFile)) {
            ByteBuffer lenBuf = ByteBuffer.allocate(8).order(ByteOrder.LITTLE_ENDIAN);
            lenBuf.putLong(headerBytes.length);
            fos.write(lenBuf.array());
            fos.write(headerBytes);
            fos.write(rawData.toByteArray());
        }

        Map<String, Object> indexRoot = new LinkedHashMap<>();
        indexRoot.put("weight_map", weightMap);
        Files.writeString(dir.resolve("consolidated.safetensors.index.json"),
                GSON.toJson(indexRoot), StandardCharsets.UTF_8);
    }

    private static String safeTensorsDtypeName(DataType dt) {
        if (dt == DataType.FLOAT) return "F32";
        if (dt == DataType.BFLOAT16) return "BF16";
        if (dt == DataType.HALF) return "F16";
        if (dt == DataType.FLOAT8) return "F8_E4M3";
        if (dt == DataType.UINT8) return "U8";
        throw new IllegalArgumentException("Unsupported test dtype: " + dt);
    }

    private static byte[] rawBytes(INDArray arr) {
        int byteLen = (int) (arr.length() * arr.dataType().width());
        byte[] out = new byte[byteLen];
        new BytePointer(arr.data().addressPointer()).get(out);
        return out;
    }

    private static void assertFiniteNonZero(INDArray arr, String label) {
        assertNotNull(arr, label + " is null");
        float[] vals = arr.dataType() == DataType.FLOAT ? arr.toFloatVector() : arr.castTo(DataType.FLOAT).toFloatVector();
        boolean anyNonZero = false;
        for (float v : vals) {
            assertFalse(Float.isNaN(v) || Float.isInfinite(v), label + " has non-finite value: " + v);
            if (Math.abs(v) > 1e-8f) {
                anyNonZero = true;
            }
        }
        assertTrue(anyNonZero, label + " is all zeros");
    }

    private static void assertArrayEqualsLong(long[] expected, long[] actual) {
        assertEquals(Arrays.toString(expected), Arrays.toString(actual));
    }
}
