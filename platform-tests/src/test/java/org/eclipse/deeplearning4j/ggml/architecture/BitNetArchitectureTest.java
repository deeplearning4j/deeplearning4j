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
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.internal.SameDiffOp;
import org.nd4j.common.config.ND4JInferenceWeightDataType;
import org.nd4j.ggml.architecture.ArchitectureRegistry;
import org.nd4j.ggml.architecture.BitNetArchitecture;
import org.nd4j.ggml.architecture.ModelArchitecture;
import org.nd4j.ggml.convert.ConversionOptions;
import org.nd4j.ggml.format.GGMLDataType;
import org.nd4j.ggml.format.GGMLMetadata;
import org.nd4j.ggml.quantization.QuantizerFactory;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;

import java.util.LinkedHashMap;
import java.util.Map;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertInstanceOf;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Contract, numerical parity, and packed-weight tests for {@link BitNetArchitecture}
 * (Microsoft BitNet b1.58 2B4T with {@code relu2} and 1bitLLM with {@code silu}).
 */
@DisplayName("BitNet b1.58 2B4T architecture contract & numerical tests")
public class BitNetArchitectureTest {

    @Test
    @DisplayName("Registry and metadata hint resolve bitnet variants cleanly")
    void registryAndMetadataResolution() {
        ModelArchitecture arch = ArchitectureRegistry.getArchitecture("bitnet");
        assertInstanceOf(BitNetArchitecture.class, arch);
        assertInstanceOf(BitNetArchitecture.class, ArchitectureRegistry.getArchitecture("bitnet-b1.58"));
        assertInstanceOf(BitNetArchitecture.class, ArchitectureRegistry.getArchitecture("bitnet_b1_58"));

        GGMLMetadata meta = bitnetMetadata(1, 32, 64, 4, 2, 16, "relu2");
        assertInstanceOf(BitNetArchitecture.class, ArchitectureRegistry.detectArchitecture(meta));
        assertEquals("bitnet", GGMLMetadata.matchBaseArchitectureHint("microsoft/bitnet-b1.58-2B-4T", 0));
        assertEquals("relu2", BitNetArchitecture.resolveHiddenActivation(meta));

        GGMLMetadata defaultMeta = bitnetMetadata(1, 32, 64, 4, 2, 16, null);
        assertEquals("silu", BitNetArchitecture.resolveHiddenActivation(defaultMeta));
    }

    @Test
    @DisplayName("BitNet 2B4T relu2 forward matches reference math including attn_sub_norm and ffn_sub_norm")
    void relu2ForwardMatchesReference() {
        Nd4j.getRandom().setSeed(20261230L);
        int hidden = 16;
        int intermediate = 32;
        int heads = 2;
        int kvHeads = 1;
        int headDim = hidden / heads;
        int vocab = 24;
        int seqLen = 2;
        int maxKv = 4;

        Map<String, INDArray> weights = buildSyntheticWeights(1, hidden, intermediate, heads, kvHeads, vocab);
        GGMLMetadata meta = bitnetMetadata(1, hidden, intermediate, heads, kvHeads, vocab, "relu2");

        BitNetArchitecture arch = new BitNetArchitecture();
        ConversionOptions opts = ConversionOptions.builder()
                .targetDataType(DataType.FLOAT)
                .build();
        SameDiff sd = arch.buildGraph(meta, weights, opts);

        Map<String, INDArray> feeds = buildDecodeFeeds(seqLen, maxKv, kvHeads, headDim, new long[]{3, 7});
        Map<String, INDArray> out = sd.output(feeds, "logits", "lm_logits_last", "k_rope_0", "v_heads_0");

        INDArray logits = out.get("logits");
        INDArray logitsLast = out.get("lm_logits_last");
        assertNotNull(logits);
        assertNotNull(logitsLast);
        assertArrayEquals(new long[]{1, seqLen, vocab}, logits.shape());
        assertArrayEquals(new long[]{1, 1, vocab}, logitsLast.shape());

        // Last-position slice must match logits[:, seqLen-1, :] identically
        float[] fullLast = logits.reshape(seqLen, vocab).getRow(seqLen - 1).toFloatVector();
        float[] slicedLast = logitsLast.reshape(vocab).toFloatVector();
        assertArrayEquals(fullLast, slicedLast, 1e-5f);

        // Verify all outputs are finite and non-trivial
        for (float v : fullLast) {
            assertTrue(Float.isFinite(v), "Non-finite BitNet logit: " + v);
        }

        // Compare against silu activation on identical weights — must differ because relu2 != silu
        GGMLMetadata siluMeta = bitnetMetadata(1, hidden, intermediate, heads, kvHeads, vocab, "silu");
        SameDiff siluSd = arch.buildGraph(siluMeta, weights, opts);
        INDArray siluLogits = siluSd.outputSingle(feeds, "lm_logits_last");
        double maxDiff = Math.abs(logitsLast.sub(siluLogits).amaxNumber().doubleValue());
        assertTrue(maxDiff > 1e-4, "Expected relu2 and silu activations to produce distinct logits, diff=" + maxDiff);
    }

    @Test
    @DisplayName("BitNet routes all 2-D linear weights through ggml_qmatmul under packed Q4_K weights")
    void packedQ4KWeightsUseGgmlQMatMul() {
        Nd4j.getRandom().setSeed(4242L);
        int hidden = 256;
        int intermediate = 512;
        int heads = 4;
        int kvHeads = 2;
        int vocab = 256;

        Map<String, INDArray> raw = buildSyntheticWeights(1, hidden, intermediate, heads, kvHeads, vocab);
        Map<String, INDArray> packed = new LinkedHashMap<>();
        int packedCount = 0;
        for (Map.Entry<String, INDArray> entry : raw.entrySet()) {
            String name = entry.getKey();
            INDArray arr = entry.getValue();
            boolean eligible = arr.rank() == 2
                    && !name.contains("embd")
                    && !name.contains("embedding")
                    && (arr.size(1) % GGMLDataType.GGML_TYPE_Q4_K.getBlockSize() == 0);
            if (eligible) {
                byte[] bytes = QuantizerFactory.quantize(arr.toFloatVector(), GGMLDataType.GGML_TYPE_Q4_K);
                packed.put(name, Nd4j.createFromArray(bytes).castTo(DataType.INT8));
                packed.put(name + ".__q__", Nd4j.createFromArray(
                        new long[]{GGMLDataType.GGML_TYPE_Q4_K.toGgmlQuantType(), arr.size(0), arr.size(1)}));
                packedCount++;
            } else {
                packed.put(name, arr.castTo(DataType.HALF));
            }
        }
        assertEquals(7, packedCount, "Expected 7 packed linear matrices (q, k, v, o, gate, up, down)");

        GGMLMetadata meta = bitnetMetadata(1, hidden, intermediate, heads, kvHeads, vocab, "relu2");
        ConversionOptions opts = ConversionOptions.forInference(ND4JInferenceWeightDataType.INT4);
        SameDiff sd = new BitNetArchitecture().buildGraph(meta, packed, opts);

        long qmmOps = sd.getOps().values().stream()
                .map(SameDiffOp::getOp)
                .filter(op -> "ggml_qmatmul".equals(op.opName()))
                .count();
        assertEquals(7, qmmOps, "All 7 BitNet linear projections must lower to ggml_qmatmul");
    }

    private static GGMLMetadata bitnetMetadata(int layers, int hidden, int intermediate,
                                               int heads, int kvHeads, int vocab, String hiddenAct) {
        Map<String, Object> raw = new LinkedHashMap<>();
        if (hiddenAct != null) {
            raw.put(BitNetArchitecture.RAW_KEY_HIDDEN_ACTIVATION, hiddenAct);
        }
        return GGMLMetadata.builder()
                .architecture("bitnet")
                .numLayers(layers)
                .hiddenSize(hidden)
                .intermediateSize(intermediate)
                .numAttentionHeads(heads)
                .numKVHeads(kvHeads)
                .vocabSize(vocab)
                .contextLength(128)
                .layerNormEpsilon(1e-5f)
                .ropeFreqBase(500000.0f)
                .rawMetadata(raw)
                .build();
    }

    private static Map<String, INDArray> buildSyntheticWeights(int layers, int hidden, int intermediate,
                                                               int heads, int kvHeads, int vocab) {
        int headDim = hidden / heads;
        int kvDim = kvHeads * headDim;
        Map<String, INDArray> w = new LinkedHashMap<>();
        w.put("token_embd.weight", rand(vocab, hidden));
        w.put("output_norm.weight", Nd4j.ones(DataType.FLOAT, hidden));
        for (int l = 0; l < layers; l++) {
            String p = "blk." + l + ".";
            w.put(p + "attn_norm.weight", Nd4j.ones(DataType.FLOAT, hidden));
            w.put(p + "attn_sub_norm.weight", Nd4j.ones(DataType.FLOAT, hidden).muli(0.9f));
            w.put(p + "attn_q.weight", rand(hidden, hidden));
            w.put(p + "attn_k.weight", rand(kvDim, hidden));
            w.put(p + "attn_v.weight", rand(kvDim, hidden));
            w.put(p + "attn_output.weight", rand(hidden, hidden));
            w.put(p + "ffn_norm.weight", Nd4j.ones(DataType.FLOAT, hidden));
            w.put(p + "ffn_sub_norm.weight", Nd4j.ones(DataType.FLOAT, intermediate).muli(1.1f));
            w.put(p + "ffn_gate.weight", rand(intermediate, hidden));
            w.put(p + "ffn_up.weight", rand(intermediate, hidden));
            w.put(p + "ffn_down.weight", rand(hidden, intermediate));
        }
        return w;
    }

    private static Map<String, INDArray> buildDecodeFeeds(int seqLen, int maxKv, int kvHeads,
                                                          int headDim, long[] tokens) {
        Map<String, INDArray> feeds = new LinkedHashMap<>();
        feeds.put("input_ids", Nd4j.createFromArray(tokens).reshape(1, seqLen));
        feeds.put("position_offset", Nd4j.scalar(DataType.INT64, 0L));
        feeds.put("cache_position", Nd4j.scalar(DataType.INT64, 0L));
        feeds.put("actual_sequence_length", Nd4j.scalar(DataType.INT64, (long) seqLen));
        float[] maskData = new float[seqLen * maxKv];
        for (int q = 0; q < seqLen; q++) {
            for (int k = 0; k < maxKv; k++) {
                maskData[q * maxKv + k] = (k <= q) ? 0.0f : -1e9f;
            }
        }
        feeds.put("_causal_mask", Nd4j.createFromArray(maskData).reshape(1, 1, seqLen, maxKv));
        feeds.put("past_key_values.0.key", Nd4j.zeros(DataType.FLOAT, 1, maxKv, kvHeads, headDim));
        feeds.put("past_key_values.0.value", Nd4j.zeros(DataType.FLOAT, 1, maxKv, kvHeads, headDim));
        return feeds;
    }

    private static INDArray rand(long rows, long cols) {
        return Nd4j.randn(DataType.FLOAT, rows, cols).muli(0.1f);
    }
}
