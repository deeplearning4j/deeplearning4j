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

import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.Test;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.ops.transforms.Transforms;

import java.util.LinkedHashMap;
import java.util.Map;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Numerical parity test verifying that {@link DeepSeek2Architecture} unabsorbed Flash-MLA prefill
 * ({@code -Dnd4j.deepseek2.unabsorbedPrefill=true}, head width {@code Dn + Dr}) matches absorbed MLA
 * prefill (head width {@code R + Dr}) to floating-point precision while exposing identical compact
 * latent KV cache tensors ({@code k_rope_0}, {@code v_heads_0}) for downstream absorbed decode.
 */
public class DeepSeek2UnabsorbedPrefillParityTest {

    @AfterEach
    void clearProperty() {
        System.clearProperty(DeepSeek2Architecture.UNABSORBED_PREFILL_SYS_PROP);
    }

    @Test
    public void unabsorbedPrefillMatchesAbsorbedPrefillAndEmitsIdenticalLatentCache() {
        final int batch = 1;
        final int seqLen = 6;
        final int hidden = 32;
        final int heads = 4;
        final int qLora = 16;
        final int kvLora = 24;   // R = 24 (larger than Dn = 8 so absorbed width R+Dr=32 > unabsorbed Dn+Dr=16)
        final int nopeDims = 8;  // Dn = 8
        final int ropeDims = 8;  // Dr = 8 -> queryWidth = 16, cacheWidth = 32
        final int valueDims = 8; // Dv = 8

        ArchitectureConfig config = ArchitectureConfig.builder()
                .numLayers(1)
                .hiddenSize(hidden)
                .numAttentionHeads(heads)
                .numKVHeads(1)
                .queryLoraRank(qLora)
                .kvLoraRank(kvLora)
                .keyLengthMla(nopeDims + ropeDims)
                .valueLengthMla(valueDims)
                .ropeDimensionCount(ropeDims)
                .ropeFreqBase(10000.0f)
                .layerNormEpsilon(1e-5f)
                .build();

        Nd4j.getRandom().setSeed(20261230L);
        Map<String, INDArray> weights = new LinkedHashMap<>();
        weights.put("blk.0.attn_q_a.weight", Nd4j.randn(DataType.FLOAT, qLora, hidden).mul(0.15f));
        weights.put("blk.0.attn_q_a_norm.weight", Nd4j.ones(DataType.FLOAT, qLora));
        weights.put("blk.0.attn_q_b.weight", Nd4j.randn(DataType.FLOAT, heads * (nopeDims + ropeDims), qLora).mul(0.15f));
        weights.put("blk.0.attn_kv_a_mqa.weight", Nd4j.randn(DataType.FLOAT, kvLora + ropeDims, hidden).mul(0.15f));
        weights.put("blk.0.attn_kv_a_norm.weight", Nd4j.ones(DataType.FLOAT, kvLora));
        weights.put("blk.0.attn_k_b.weight", Nd4j.randn(DataType.FLOAT, heads, kvLora, nopeDims).mul(0.15f));
        weights.put("blk.0.attn_v_b.weight", Nd4j.randn(DataType.FLOAT, heads, valueDims, kvLora).mul(0.15f));
        weights.put("blk.0.attn_output.weight", Nd4j.randn(DataType.FLOAT, hidden, heads * valueDims).mul(0.15f));

        INDArray x = Nd4j.randn(DataType.FLOAT, batch, seqLen, hidden).mul(0.25f);
        INDArray posOffset = Nd4j.scalar(DataType.INT64, 0L);
        INDArray causalMask = buildCausalMask(seqLen);

        DeepSeek2Architecture arch = new DeepSeek2Architecture();

        // 1. Absorbed reference graph
        System.setProperty(DeepSeek2Architecture.UNABSORBED_PREFILL_SYS_PROP, "false");
        SameDiff sdAbs = SameDiff.create();
        SDVariable xAbs = sdAbs.placeHolder("x", DataType.FLOAT, batch, seqLen, hidden);
        SDVariable posAbs = sdAbs.placeHolder("pos", DataType.INT64);
        SDVariable maskAbs = sdAbs.placeHolder("mask", DataType.FLOAT, 1, 1, seqLen, seqLen);
        SDVariable outAbsVar = arch.buildAttention(sdAbs, xAbs, 0, "default", config, cloneWeights(weights),
                DataType.FLOAT, posAbs, null, null, maskAbs, null, null, null, null);
        Map<String, INDArray> feedAbs = Map.of("x", x, "pos", posOffset, "mask", causalMask);
        Map<String, INDArray> resAbs = sdAbs.output(feedAbs, outAbsVar.name(), "k_rope_0", "v_heads_0");

        // 2. Unabsorbed Flash-MLA prefill graph
        System.setProperty(DeepSeek2Architecture.UNABSORBED_PREFILL_SYS_PROP, "true");
        SameDiff sdUnabs = SameDiff.create();
        SDVariable xUnabs = sdUnabs.placeHolder("x", DataType.FLOAT, batch, seqLen, hidden);
        SDVariable posUnabs = sdUnabs.placeHolder("pos", DataType.INT64);
        SDVariable maskUnabs = sdUnabs.placeHolder("mask", DataType.FLOAT, 1, 1, seqLen, seqLen);
        SDVariable outUnabsVar = arch.buildAttention(sdUnabs, xUnabs, 0, "default", config, cloneWeights(weights),
                DataType.FLOAT, posUnabs, null, null, maskUnabs, null, null, null, null);
        assertTrue(sdUnabs.hasVariable("q_unabs_0"), "Unabsorbed path must emit q_unabs_0 at width Dn+Dr");
        assertTrue(sdUnabs.hasVariable("k_unabs_0"), "Unabsorbed path must emit k_unabs_0 at width Dn+Dr");
        Map<String, INDArray> feedUnabs = Map.of("x", x, "pos", posOffset, "mask", causalMask);
        Map<String, INDArray> resUnabs = sdUnabs.output(feedUnabs, outUnabsVar.name(), "k_rope_0", "v_heads_0");

        INDArray outAbs = resAbs.get(outAbsVar.name());
        INDArray outUnabs = resUnabs.get(outUnabsVar.name());
        assertNotNull(outAbs);
        assertNotNull(outUnabs);
        assertArrayEquals(outAbs.shape(), outUnabs.shape());

        double maxDiff = Transforms.abs(outAbs.sub(outUnabs)).maxNumber().doubleValue();
        assertTrue(maxDiff < 1e-4, "Unabsorbed vs absorbed MLA prefill maxDiff=" + maxDiff);

        // Compact latent KV cache rows must be identical for absorbed decode handoff
        double kDiff = Transforms.abs(resAbs.get("k_rope_0").sub(resUnabs.get("k_rope_0"))).maxNumber().doubleValue();
        double vDiff = Transforms.abs(resAbs.get("v_heads_0").sub(resUnabs.get("v_heads_0"))).maxNumber().doubleValue();
        assertEquals(0.0, kDiff, 1e-6, "Compact latent k_rope_0 must match absorbed path");
        assertEquals(0.0, vDiff, 1e-6, "Compact latent v_heads_0 must match absorbed path");
    }

    private static INDArray buildCausalMask(int seqLen) {
        INDArray mask = Nd4j.zeros(DataType.FLOAT, 1, 1, seqLen, seqLen);
        for (int i = 0; i < seqLen; i++) {
            for (int j = i + 1; j < seqLen; j++) {
                mask.putScalar(new long[]{0, 0, i, j}, -1.0e9f);
            }
        }
        return mask;
    }

    private static Map<String, INDArray> cloneWeights(Map<String, INDArray> src) {
        Map<String, INDArray> copy = new LinkedHashMap<>();
        for (Map.Entry<String, INDArray> e : src.entrySet()) {
            copy.put(e.getKey(), e.getValue().dup());
        }
        return copy;
    }
}
