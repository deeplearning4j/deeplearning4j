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

import org.junit.jupiter.api.Tag;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.common.tests.tags.NativeTag;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.BaseNd4jTestWithBackends;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ops.impl.transforms.custom.DotProductAttentionV2;
import org.nd4j.linalg.api.ops.impl.transforms.custom.KVCacheQuantize;
import org.nd4j.linalg.factory.Nd4jBackend;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

/**
 * The KV quantization format a {@link GenerationPipeline} is configured with reaches the decoder's attention ops:
 * the INT8-typed caches hold INT8, FP8 E4M3, FP8 E5M2 or packed INT4 codes, and the op that writes each new row and
 * reads the history decodes the format that {@code kv_cache_quantize} quantized them with. The pipeline neither
 * maps an FP8 or INT4 format to INT8 nor rejects it; a code no reader decodes is rejected.
 */
@NativeTag
@Tag(TagNames.CUSTOM_FUNCTIONALITY)
public class TestKvQuantFormatWiring extends BaseNd4jTestWithBackends {

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void configuredFormatsReachTheKvCacheAttentionOps(Nd4jBackend backend) {
        SameDiff decoder = SameDiff.create();
        SDVariable position = decoder.placeHolder("cache_position", DataType.LONG);
        DotProductAttentionV2 layer0 = (DotProductAttentionV2) cachedAttention(decoder, "layer0", position).getCreator();
        DotProductAttentionV2 layer1 = (DotProductAttentionV2) cachedAttention(decoder, "layer1", position).getCreator();
        SDVariable prefillQuery = decoder.placeHolder("prefill_q", DataType.FLOAT, 1, 4, 2, 8);
        SDVariable prefillKey = decoder.placeHolder("prefill_k", DataType.FLOAT, 1, 4, 1, 8);
        SDVariable prefillValue = decoder.placeHolder("prefill_v", DataType.FLOAT, 1, 4, 1, 8);
        DotProductAttentionV2 withoutCache = (DotProductAttentionV2) decoder.nn().dotProductAttentionV2("without_cache",
                prefillQuery, prefillValue, prefillKey, null, null, null, null, null, null, 1.0, 0.0, true, false)
                .getCreator();
        // The bundled MTP predictor's attention: the same cache layout over a FLOAT cache
        // (mtp_past_key_values.*, which the pipeline leaves in float for the predictor's own executor).
        // dot_product_attention_v2 rejects a quantised format over a float cache, so it is never stamped.
        SDVariable mtpPosition = decoder.placeHolder("mtp_cache_position", DataType.LONG);
        DotProductAttentionV2 floatCache = (DotProductAttentionV2) cachedAttention(decoder, "mtp", mtpPosition,
                DataType.FLOAT, 8).getCreator();

        // Configured INT8 (1) is native INT8: nothing is added to the ops, as before the format existed.
        assertEquals(2, GenerationPipeline.applyKvQuantFormat(decoder, GenerationPipeline.mapConfiguredKvQuantFormat(1)),
                "the two INT8-cache attention ops are updated, the cache-less and float-cache ones are not");
        for (DotProductAttentionV2 op : new DotProductAttentionV2[]{layer0, layer1, withoutCache, floatCache}) {
            assertEquals(KVCacheQuantize.FORMAT_INT8, op.getKvQuantFormat());
            assertEquals(0, op.iArgs().length, "an INT8 op carries no format argument");
        }

        // Configured FP8_E4M3 (2) is native 1, FP8_E5M2 (3) native 2: they reach every KV-cache op as I_ARG(1).
        assertEquals(2, GenerationPipeline.applyKvQuantFormat(decoder, GenerationPipeline.mapConfiguredKvQuantFormat(2)));
        for (DotProductAttentionV2 op : new DotProductAttentionV2[]{layer0, layer1}) {
            assertEquals(KVCacheQuantize.FORMAT_FP8_E4M3, op.getKvQuantFormat());
            assertArrayEquals(new long[]{0, KVCacheQuantize.FORMAT_FP8_E4M3}, op.iArgs());
        }
        assertEquals(0, withoutCache.iArgs().length, "an attention op without a KV cache stores nothing quantized");
        assertEquals(KVCacheQuantize.FORMAT_INT8, floatCache.getKvQuantFormat(), "a float KV cache is not quantized");
        assertEquals(0, floatCache.iArgs().length, "a float KV cache carries no format argument");

        assertEquals(2, GenerationPipeline.applyKvQuantFormat(decoder, GenerationPipeline.mapConfiguredKvQuantFormat(3)));
        for (DotProductAttentionV2 op : new DotProductAttentionV2[]{layer0, layer1}) {
            assertEquals(KVCacheQuantize.FORMAT_FP8_E5M2, op.getKvQuantFormat());
            assertArrayEquals(new long[]{0, KVCacheQuantize.FORMAT_FP8_E5M2}, op.iArgs());
        }

        // INT4 (configured 4) is native 3: packed nibbles in the same INT8-typed rows, which the readers decode, so
        // it reaches every KV-cache op like the FP8 formats, and the cache-less and float-cache ops are still not
        // stamped.
        assertEquals(KVCacheQuantize.FORMAT_INT4, GenerationPipeline.mapConfiguredKvQuantFormat(4));
        assertEquals(2, GenerationPipeline.applyKvQuantFormat(decoder, GenerationPipeline.mapConfiguredKvQuantFormat(4)));
        for (DotProductAttentionV2 op : new DotProductAttentionV2[]{layer0, layer1}) {
            assertEquals(KVCacheQuantize.FORMAT_INT4, op.getKvQuantFormat());
            assertArrayEquals(new long[]{0, KVCacheQuantize.FORMAT_INT4}, op.iArgs());
        }
        assertEquals(0, withoutCache.iArgs().length, "an attention op without a KV cache stores nothing quantized");
        assertEquals(KVCacheQuantize.FORMAT_INT8, floatCache.getKvQuantFormat(), "a float KV cache is not quantized");
        assertEquals(0, floatCache.iArgs().length, "a float KV cache carries no format argument");

        // A code no reader decodes is still rejected, and the ops keep their format: native 4 is past INT4, and the
        // configured values only run 1..4.
        assertThrows(IllegalArgumentException.class, () -> GenerationPipeline.applyKvQuantFormat(decoder, 4));
        assertThrows(IllegalArgumentException.class, () -> GenerationPipeline.applyKvQuantFormat(decoder, -1));
        assertThrows(IllegalArgumentException.class, () -> GenerationPipeline.mapConfiguredKvQuantFormat(5));
        assertEquals(KVCacheQuantize.FORMAT_INT4, layer0.getKvQuantFormat());
        assertArrayEquals(new long[]{0, KVCacheQuantize.FORMAT_INT4}, layer0.iArgs());

        // close() puts the shared decoder back: INT8 again (the argument slot stays, now naming INT8).
        assertEquals(2, GenerationPipeline.applyKvQuantFormat(decoder, KVCacheQuantize.FORMAT_INT8));
        for (DotProductAttentionV2 op : new DotProductAttentionV2[]{layer0, layer1}) {
            assertEquals(KVCacheQuantize.FORMAT_INT8, op.getKvQuantFormat());
            assertArrayEquals(new long[]{0, KVCacheQuantize.FORMAT_INT8}, op.iArgs());
        }
        assertEquals(0, floatCache.iArgs().length, "the float-cache op is never stamped");
    }

    /** One decode-step attention of the layer over INT8-typed row-inline caches (headDim + 4 for the row scale). */
    private static SDVariable cachedAttention(SameDiff sd, String name, SDVariable position) {
        return cachedAttention(sd, name, position, DataType.INT8, 12);
    }

    /** One decode-step attention of the layer: query, current K/V rows, key/value caches, cache position. */
    private static SDVariable cachedAttention(SameDiff sd, String name, SDVariable position, DataType cacheType,
                                              long cacheRowWidth) {
        SDVariable query = sd.placeHolder(name + "_q", DataType.FLOAT, 1, 1, 2, 8);
        SDVariable key = sd.placeHolder(name + "_k", DataType.FLOAT, 1, 1, 1, 8);
        SDVariable value = sd.placeHolder(name + "_v", DataType.FLOAT, 1, 1, 1, 8);
        SDVariable keyCache = sd.placeHolder(name + "_key_cache", cacheType, 1, 4, 1, cacheRowWidth);
        SDVariable valueCache = sd.placeHolder(name + "_value_cache", cacheType, 1, 4, 1, cacheRowWidth);
        return sd.nn().dotProductAttentionV2(name, query, value, key, null, null, keyCache, valueCache, position, null,
                1.0, 0.0, false, false);
    }
}
