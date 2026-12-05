/*
 *  ******************************************************************************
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

import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertSame;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Decoder inputs for tests that drive an imported decoder directly through the in-graph KV
 * contract ({@link ModelIOConfig#isOnnxMhaInPlaceKvCache}: ONNX MHA over fixed caches the graph
 * writes at {@code cache_position}), built the way GenerationPipeline's native generation builds
 * them. Such a decoder has no {@code present.*} outputs. Tests that assembled the older
 * external-KV inputs themselves failed with "missing external input 'causal_mask'" once the
 * decoder moved to this contract.
 */
public final class InGraphKvDecoderInputs {

    private InGraphKvDecoderInputs() {
    }

    /**
     * Zeroed caches in the decoder's fixed [batch, heads, maxKvLen, headDim] layout, one per KV
     * input, as GenerationPipeline allocates them.
     */
    public static Map<String, INDArray> kvBuffers(SameDiff decoder, long maxKvLen) {
        assertTrue(ModelIOConfig.isOnnxMhaInPlaceKvCache(decoder),
                "these caches follow the in-graph ONNX MHA cache contract");
        ModelIOConfig.KVCacheNames kvNames = ModelIOConfig.findKVCacheInputNames(decoder);
        List<String> names = new ArrayList<>(kvNames.keyNames);
        names.addAll(kvNames.valueNames);
        Map<String, INDArray> buffers = new LinkedHashMap<>();
        for (String name : names) {
            SDVariable placeholder = decoder.getVariable(name);
            long[] declared = placeholder.getShape();
            assertTrue(declared != null && declared.length == 4 && declared[1] > 0 && declared[3] > 0,
                    "in-graph KV input must declare BHSD heads/dim: " + name + " " + Arrays.toString(declared));
            buffers.put(name, Nd4j.zeros(placeholder.dataType(),
                    declared[0] > 0 ? declared[0] : 1, declared[1], maxKvLen, declared[3]));
        }
        assertFalse(buffers.isEmpty(), "decoder declares no KV cache inputs");
        return buffers;
    }

    /**
     * Decoder inputs for one call. A prefill (more than one token, from cache position 0) goes
     * through DecoderInputBuilder with its causal mask, which has the external-concat width,
     * replaced by the bias over the caches' maxKvLen positions. A decode step (one token) gets the
     * pipeline's decode arrays: causal and attention masks over maxKvLen that show positions
     * 0..cachePos, position_ids and cache_position at cachePos. The caches are passed through, not
     * copied. The caller owns the returned arrays except the caches and {@code embeddings}, which
     * it passed in.
     */
    public static Map<String, INDArray> stepInputs(SameDiff decoder, long hiddenSize, INDArray embeddings,
                                                   long cachePos, Map<String, INDArray> kvBuffers) {
        assertTrue(ModelIOConfig.isOnnxMhaInPlaceKvCache(decoder),
                "these inputs follow the in-graph ONNX MHA cache contract");
        ModelIOConfig io = ModelIOConfig.discover(decoder);
        long seqLen = embeddings.size(1);
        long maxKvLen = kvBuffers.values().iterator().next().size(2);
        Map<String, INDArray> inputs;
        if (seqLen > 1) {
            assertEquals(0, cachePos, "an in-graph KV prefill starts at cache position 0");
            INDArray inputIds = Nd4j.zeros(DataType.INT64, 1, seqLen);
            inputs = DecoderInputBuilder.buildDecoderInputMap(io, decoder.inputs(),
                    decoder, embeddings, inputIds, 0, seqLen, kvBuffers, maxKvLen, 0,
                    true, hiddenSize, null, true, null, null, seqLen);
            boolean idsUsed = false;
            for (INDArray value : inputs.values()) {
                idsUsed |= value == inputIds;
            }
            if (!idsUsed) {
                inputIds.close();
            }
            String causalName = io.getCausalMaskName();
            INDArray builderMask = inputs.put(causalName, GenerationPipeline.buildPaddedPrefillCausalMask(
                    (int) seqLen, (int) seqLen, maxKvLen, decoder.getVariable(causalName).dataType()));
            if (builderMask != null && !builderMask.wasClosed()) {
                builderMask.close();
            }
        } else {
            long[] attention = new long[(int) maxKvLen];
            for (int i = 0; i <= cachePos; i++) {
                attention[i] = 1;
            }
            inputs = new LinkedHashMap<>();
            for (String name : decoder.inputs()) {
                if (io.isInputEmbeddings(name)) inputs.put(name, embeddings);
                else if (io.isInputIds(name)) inputs.put(name, Nd4j.zeros(DataType.INT64, 1, 1));
                else if (io.isCausalMask(name)) {
                    inputs.put(name, decodeCausalMask(cachePos, maxKvLen, decoder.getVariable(name).dataType()));
                }
                else if (io.isAttentionMask(name)) inputs.put(name, Nd4j.createFromArray(new long[][]{attention}));
                else if (io.isPositionIds(name)) inputs.put(name, Nd4j.createFromArray(new long[][]{{cachePos}}));
                else if (io.isCachePosition(name)) {
                    inputs.put(name, Nd4j.scalar(decoder.getVariable(name).dataType(), cachePos));
                }
                else if (kvBuffers.containsKey(name)) inputs.put(name, kvBuffers.get(name));
            }
        }
        List<String> missing = new ArrayList<>(decoder.inputs());
        missing.removeAll(inputs.keySet());
        assertTrue(missing.isEmpty(), "in-graph KV inputs not built for: " + missing);
        // A copy would take the call's in-place K/V writes and leave the caller's caches stale
        for (Map.Entry<String, INDArray> kv : kvBuffers.entrySet()) {
            assertSame(kv.getValue(), inputs.get(kv.getKey()), "KV cache not passed through: " + kv.getKey());
        }
        return inputs;
    }

    /**
     * One decode row at cachePos, the pipeline's decode causal mask: the cached positions and the
     * new token are visible, the rest of the maxKvLen caches is masked.
     */
    public static INDArray decodeCausalMask(long cachePos, long maxKvLen, DataType dtype) {
        float[] row = new float[(int) maxKvLen];
        for (int k = (int) cachePos + 1; k < maxKvLen; k++) {
            row[k] = ModelIOConfig.MASK_FILL;
        }
        INDArray mask = Nd4j.createFromArray(row).reshape(1, 1, 1, maxKvLen);
        if (dtype == DataType.FLOAT) {
            return mask;
        }
        INDArray cast = mask.castTo(dtype);
        mask.close();
        return cast;
    }
}
