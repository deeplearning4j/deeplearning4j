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
package org.eclipse.deeplearning4j.frameworkimport.frameworkimport.onnx;

import org.junit.jupiter.api.Named;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.executioner.OpExecutioner;
import org.nd4j.linalg.api.ops.impl.transforms.custom.OnnxMultiHeadAttention;
import org.nd4j.linalg.factory.Nd4j;

import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.Random;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Pins the exact output bits of the direct GQA decode kernel (fusedGQADecodeKernel on CUDA,
 * cpuDecode4D_ on the host) that onnx_multi_head_attention reaches for in-place KV decode and
 * prefill rows, past-K/V concat decode, additive bias, and both launch geometries (128 threads
 * when seqKV < 64, else 256). Speculative decoding needs a decode step and a multi-row verify
 * step to agree bit for bit, so kernel optimizations must keep the association order: the CUDA
 * hashes below were recorded from the kernel before its shared-memory staging rewrite.
 */
@Tag(TagNames.ONNX)
public class OnnxGqaDecodeKernelBitsTest {

    /** Output-bit hashes of the CUDA kernel, keyed by case name. */
    private static final Map<String, String> CUDA_GOLDEN = new HashMap<>();

    static {
        CUDA_GOLDEN.put("decodeInPlace_float", "19f2c844a1e7f920");
        CUDA_GOLDEN.put("decodeInPlaceBias_float", "49d44be524f0d639");
        CUDA_GOLDEN.put("rowsInPlace_float", "b5077cd6fba8ea54");
        CUDA_GOLDEN.put("decodeConcat_float", "a195e891931a8361");
        CUDA_GOLDEN.put("decodeSmall_float", "62557caac1fb5daf");
        CUDA_GOLDEN.put("decodeHeadDim128_float", "a67b4ebad4b9f6d9");
        CUDA_GOLDEN.put("decodeInPlace_half", "ac0a0327ec306ed4");
        CUDA_GOLDEN.put("decodeInPlaceBias_half", "5b0637bd3427c335");
        CUDA_GOLDEN.put("rowsInPlace_half", "568089e17e584d0e");
        CUDA_GOLDEN.put("decodeConcat_half", "26535322a12b9779");
        CUDA_GOLDEN.put("decodeSmall_half", "1614729b723bde22");
        CUDA_GOLDEN.put("decodeHeadDim128_half", "5a3b56bfb4b93fc0");
        CUDA_GOLDEN.put("decodeInPlace_bfloat16", "a4873e7e8e8f5443");
        CUDA_GOLDEN.put("decodeInPlaceBias_bfloat16", "4128114e42a3410a");
        CUDA_GOLDEN.put("rowsInPlace_bfloat16", "46f880ecaf8a6d48");
        CUDA_GOLDEN.put("decodeConcat_bfloat16", "408abe987adb76da");
        CUDA_GOLDEN.put("decodeSmall_bfloat16", "539e5ce3f2a8d518");
        CUDA_GOLDEN.put("decodeHeadDim128_bfloat16", "e8fa0990dd37f3ed");
    }

    private static final class Case {
        final int numHeads;
        final int numKvHeads;
        final int headDim;
        final int seqQ;
        /** In-place: cache capacity. Concat: past length. */
        final int kvRows;
        /** In-place cache_position, or -1 for the past-K/V concat form. */
        final int position;
        final boolean bias;
        final DataType dataType;

        Case(int numHeads, int numKvHeads, int headDim, int seqQ, int kvRows, int position, boolean bias,
             DataType dataType) {
            this.numHeads = numHeads;
            this.numKvHeads = numKvHeads;
            this.headDim = headDim;
            this.seqQ = seqQ;
            this.kvRows = kvRows;
            this.position = position;
            this.bias = bias;
            this.dataType = dataType;
        }
    }

    static Stream<Arguments> cases() {
        List<Arguments> cases = new ArrayList<>();
        for (DataType dataType : new DataType[] {DataType.FLOAT, DataType.HALF, DataType.BFLOAT16}) {
            String t = dataType.name().toLowerCase();
            // SmolDocling geometry: 9 query heads over 3 KV heads, headDim 64, a partial last tile.
            cases.add(named("decodeInPlace_" + t, new Case(9, 3, 64, 1, 1536, 1142, false, dataType)));
            cases.add(named("decodeInPlaceBias_" + t, new Case(9, 3, 64, 1, 1536, 1142, true, dataType)));
            cases.add(named("rowsInPlace_" + t, new Case(9, 3, 64, 5, 1024, 300, false, dataType)));
            cases.add(named("decodeConcat_" + t, new Case(9, 3, 64, 1, 777, -1, false, dataType)));
            // seqKV < 64 and headDim < 128 selects the 128-thread launch.
            cases.add(named("decodeSmall_" + t, new Case(9, 3, 64, 1, 32, 5, false, dataType)));
            cases.add(named("decodeHeadDim128_" + t, new Case(8, 2, 128, 1, 1024, 600, false, dataType)));
        }
        return cases.stream();
    }

    private static Arguments named(String name, Case c) {
        return Arguments.of(Named.of(name, name), c);
    }

    @ParameterizedTest(name = "{0}")
    @MethodSource("cases")
    public void testOutputBits(String name, Case c) {
        INDArray first = run(c);
        INDArray second = run(c);
        String hash = bitsHash(first);
        System.out.println("GQA_BITS " + name + " " + hash);
        assertEquals(hash, bitsHash(second), name + ": two identical calls produced different bits");
        for (float v : first.castTo(DataType.FLOAT).dup().data().asFloat()) {
            assertTrue(Float.isFinite(v), name + ": non-finite output");
        }
        if (Nd4j.getExecutioner().type() == OpExecutioner.ExecutionerType.CUDA) {
            String golden = CUDA_GOLDEN.get(name);
            assertNotNull(golden, name + ": no recorded CUDA hash; observed " + hash);
            assertEquals(golden, hash, name + ": CUDA output bits changed");
        }
    }

    private static INDArray run(Case c) {
        Random random = new Random(0x5EED_0000L + c.headDim * 31L + c.seqQ * 7L + c.kvRows + c.position);
        int hidden = c.numHeads * c.headDim;
        int kvHidden = c.numKvHeads * c.headDim;
        INDArray query = gaussian(random, c.dataType, 1, c.seqQ, hidden);
        INDArray key = gaussian(random, c.dataType, 1, c.seqQ, kvHidden);
        INDArray value = gaussian(random, c.dataType, 1, c.seqQ, kvHidden);
        INDArray pastKey = gaussian(random, c.dataType, 1, c.numKvHeads, c.kvRows, c.headDim);
        INDArray pastValue = gaussian(random, c.dataType, 1, c.numKvHeads, c.kvRows, c.headDim);
        int seqKV = c.position >= 0 ? c.kvRows : c.kvRows + c.seqQ;
        INDArray bias = c.bias ? gaussian(random, c.dataType, 1, 1, c.seqQ, seqKV) : null;
        OnnxMultiHeadAttention op;
        if (c.position >= 0) {
            INDArray cachePosition = Nd4j.createFromArray(new long[] {c.position});
            op = new OnnxMultiHeadAttention(query, key, value, bias, pastKey, pastValue, cachePosition,
                    c.numHeads, 0.0, true);
        } else {
            op = new OnnxMultiHeadAttention(query, key, value, bias, pastKey, pastValue, c.numHeads, 0.0, true);
        }
        INDArray[] outputs = Nd4j.exec(op);
        assertArrayEquals(new long[] {1, c.seqQ, hidden}, outputs[0].shape(), "attention output shape");
        assertEquals(c.dataType, outputs[0].dataType(), "attention output dtype");
        return outputs[0];
    }

    private static INDArray gaussian(Random random, DataType dataType, long... shape) {
        long length = 1;
        for (long s : shape) {
            length *= s;
        }
        float[] values = new float[(int) length];
        for (int i = 0; i < values.length; i++) {
            values[i] = (float) random.nextGaussian();
        }
        return Nd4j.createFromArray(values).reshape(shape).castTo(dataType);
    }

    /** FNV-1a over the raw bits; HALF and BFLOAT16 widen to FLOAT exactly. */
    private static String bitsHash(INDArray output) {
        float[] values = output.castTo(DataType.FLOAT).dup().data().asFloat();
        long hash = 0xcbf29ce484222325L;
        for (float v : values) {
            int bits = Float.floatToRawIntBits(v);
            for (int shift = 0; shift < 32; shift += 8) {
                hash ^= (bits >>> shift) & 0xFF;
                hash *= 0x100000001b3L;
            }
        }
        return String.format("%016x", hash);
    }
}
