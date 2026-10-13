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
import java.util.Objects;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertSame;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Decoder inputs for the in-place ONNX MHA KV contract ({@link ModelIOConfig#isOnnxMhaInPlaceKvCache}),
 * built the way GenerationPipeline builds them. Such a decoder has no {@code present.*} outputs: each
 * call writes its K/V into the fixed-capacity {@code past_key_values.*} buffers at {@code cache_position}.
 */
final class InPlaceKvTestInputs {

    private InPlaceKvTestInputs() {
    }

    /** Zeroed fixed-capacity BHSD buffers for every past_key_values.* input, as GenerationPipeline allocates them. */
    static Map<String, INDArray> allocateKvBuffers(SameDiff sd, long capacity) {
        Map<String, INDArray> buffers = new LinkedHashMap<>();
        for (String name : sd.inputs()) {
            if (!name.startsWith("past_key_values.")) continue;
            SDVariable placeholder = sd.getVariable(name);
            long[] declared = placeholder.getShape();
            assertTrue(declared != null && declared.length == 4 && declared[1] > 0 && declared[3] > 0,
                    "in-place KV input must declare BHSD heads/dim: " + name + " " + Arrays.toString(declared));
            buffers.put(name, Nd4j.zeros(placeholder.dataType(),
                    declared[0] > 0 ? declared[0] : 1, declared[1], capacity, declared[3]));
        }
        assertFalse(buffers.isEmpty(), "decoder declares no past_key_values.* inputs");
        return buffers;
    }

    /**
     * Inputs for one decoder call: a prefill (seqLen > 1, from cache position 0) goes through
     * DecoderInputBuilder with its causal mask swapped for the fixed-capacity padded one; a decode
     * step (seqLen == 1) gets the pipeline's first-call decode arrays. {@code kvBuffers} are passed
     * through, not copied.
     */
    static Map<String, INDArray> buildInputs(SameDiff sd, INDArray embeds, long pos,
                                             Map<String, INDArray> kvBuffers, long hiddenSize) {
        ModelIOConfig ioConfig = ModelIOConfig.discover(sd);
        long capacity = kvBuffers.values().iterator().next().size(2);
        long seqLen = embeds.size(1);
        Map<String, INDArray> inputs;
        if (seqLen > 1) {
            assertEquals(0, pos, "in-place prefill starts at cache position 0");
            inputs = DecoderInputBuilder.buildDecoderInputMap(ioConfig, sd.inputs(), sd,
                    embeds, null, 0, seqLen, kvBuffers, capacity, 0, true, hiddenSize, null, true);
            inputs.values().removeIf(Objects::isNull);
            String causalName = ioConfig.getCausalMaskName();
            INDArray concatWidthMask = inputs.put(causalName, GenerationPipeline.buildPaddedPrefillCausalMask(
                    (int) seqLen, (int) seqLen, capacity, sd.getVariable(causalName).dataType()));
            if (concatWidthMask != null && !concatWidthMask.wasClosed()) concatWidthMask.close();
        } else {
            float[] causal = new float[(int) capacity];
            long[] attention = new long[(int) capacity];
            for (int i = 0; i < capacity; i++) {
                causal[i] = i <= pos ? 0.0f : ModelIOConfig.MASK_FILL;
                attention[i] = i <= pos ? 1 : 0;
            }
            inputs = new LinkedHashMap<>();
            for (String name : sd.inputs()) {
                if (ioConfig.isInputEmbeddings(name)) inputs.put(name, embeds);
                else if (ioConfig.isCausalMask(name)) inputs.put(name, Nd4j.create(causal, new long[]{1, 1, 1, capacity}, 'c'));
                else if (ioConfig.isAttentionMask(name)) inputs.put(name, Nd4j.createFromArray(new long[][]{attention}));
                else if (ioConfig.isPositionIds(name)) inputs.put(name, Nd4j.createFromArray(new long[][]{{pos}}));
                else if (ioConfig.isCachePosition(name)) inputs.put(name, Nd4j.scalar(DataType.INT64, pos));
                else if (kvBuffers.containsKey(name)) inputs.put(name, kvBuffers.get(name));
            }
        }
        List<String> missing = new ArrayList<>(sd.inputs());
        missing.removeAll(inputs.keySet());
        assertTrue(missing.isEmpty(), "in-place inputs not built for: " + missing);
        // A copy would take the call's in-place K/V writes and leave the caller's buffers stale
        for (Map.Entry<String, INDArray> kv : kvBuffers.entrySet()) {
            assertSame(kv.getValue(), inputs.get(kv.getKey()), "KV buffer not passed through: " + kv.getKey());
        }
        return inputs;
    }
}
