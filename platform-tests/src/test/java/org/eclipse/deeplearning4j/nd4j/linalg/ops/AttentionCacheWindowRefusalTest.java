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

package org.eclipse.deeplearning4j.nd4j.linalg.ops;

import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.impl.transforms.custom.OnnxMultiHeadAttention;
import org.nd4j.linalg.factory.Nd4j;

import java.util.ArrayList;
import java.util.List;
import java.util.stream.Stream;

import static org.eclipse.deeplearning4j.nd4j.linalg.ops.KvWindowAdmissionTest.expectedRefusal;
import static org.eclipse.deeplearning4j.nd4j.linalg.ops.DeviceBackendGate.requireRecordingBackend;
import static org.eclipse.deeplearning4j.nd4j.linalg.ops.KvWindowAdmissionTest.refusalMessage;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * The attention side of the whole-window rule (helpers/AttentionCacheWindow.h): an in-place onnx_multi_head_attention
 * call whose window [cache_position, cache_position + rows) does not fit the cache attends NO key.
 *
 * <p>The in-place writer refuses the same window first (kvInPlaceWrite, KvWindowAdmissionTest), so the refusal the
 * caller sees names the writer and both caches stay untouched. On CPU the writer throws before attention runs. On
 * CUDA the op returns, the refusal surfaces at the next op, and the attention kernel, which reads the same
 * device-resident position, refuses too: every output row is a zero-mass row, so the output is all zeros. Before
 * this rule the kernels fell back to the whole cache (or a window clamped at its end) and attended rows the writer
 * never wrote, a non-zero output computed from stale cache rows.
 */
public class AttentionCacheWindowRefusalTest {

    private static final int BATCH = 1;
    private static final int NUM_HEADS = 4;
    private static final int NUM_KV_HEADS = 2;
    private static final int HEAD_DIM = 8;
    private static final int VALUE_DIM = 6;
    private static final int MAX_SEQ = 6;

    /** The refused windows: rows past the end by one, rows before the start, no rows past the end. */
    enum Straddle {
        ROWS_PAST_END(2), ROWS_BEFORE_START(2), EMPTY_PAST_END(0);

        final int rows;

        Straddle(int rows) {
            this.rows = rows;
        }

        long position() {
            switch (this) {
                case ROWS_PAST_END: return MAX_SEQ - rows + 1;
                case ROWS_BEFORE_START: return -1;
                default: return MAX_SEQ + 1;
            }
        }
    }

    static Stream<Arguments> cases() {
        List<Arguments> cases = new ArrayList<>();
        for (Straddle straddle : Straddle.values())
            for (boolean causal : new boolean[] {false, true})
                cases.add(Arguments.of(straddle, causal));
        return cases.stream();
    }

    @ParameterizedTest(name = "{0} causal={1}")
    @MethodSource("cases")
    void aRefusedWindowAttendsNoKey(Straddle straddle, boolean causal) {
        requireRecordingBackend("the backend records (CUDA) or throws (CPU) kernel status refusals");
        final boolean cpu = Nd4j.getEnvironment().isCPU();
        final int rows = straddle.rows;
        final int seqQ = Math.max(1, rows);
        final long position = straddle.position();

        final INDArray query = values(0.25, BATCH, seqQ, NUM_HEADS * HEAD_DIM);
        final INDArray key = rows > 0 ? values(0.5, BATCH, rows, NUM_KV_HEADS * HEAD_DIM)
                : Nd4j.create(DataType.FLOAT, BATCH, 0, NUM_KV_HEADS * HEAD_DIM);
        final INDArray value = rows > 0 ? values(0.75, BATCH, rows, NUM_KV_HEADS * VALUE_DIM)
                : Nd4j.create(DataType.FLOAT, BATCH, 0, NUM_KV_HEADS * VALUE_DIM);
        final INDArray keyCache = values(1.25, BATCH, NUM_KV_HEADS, MAX_SEQ, HEAD_DIM);
        final INDArray valueCache = values(1.5, BATCH, NUM_KV_HEADS, MAX_SEQ, VALUE_DIM);
        final INDArray keyCacheBefore = keyCache.dup();
        final INDArray valueCacheBefore = valueCache.dup();
        final String context = straddle + " causal=" + causal + " cache_position=" + position + "/" + MAX_SEQ
                + " rows=" + rows;

        // On device backends, produce cache_position on the device (not host-actual) so the kernel
        // records the refusal in KernelStatusRecord instead of failing synchronously on the host.
        final INDArray cachePosition = cpu
                ? Nd4j.createFromArray(new long[] {position})
                : Nd4j.createFromArray(new long[] {position - 1L}).addi(1L);
        final INDArray[][] outputs = new INDArray[1][];
        String message = refusalMessage(context, cpu, () -> outputs[0] = Nd4j.exec(new OnnxMultiHeadAttention(
                query, key, value, null, keyCache, valueCache, cachePosition,
                NUM_HEADS, 0.0, causal)));

        String expected = expectedRefusal("kvInPlaceWrite", position, MAX_SEQ - rows);
        assertTrue(message.contains(expected), context + ": expected \"" + expected + "\" in \"" + message + "\"");
        assertEquals(keyCacheBefore, keyCache, context + ": a refused window writes nothing into the key cache");
        assertEquals(valueCacheBefore, valueCache, context + ": a refused window writes nothing into the value cache");

        if (!cpu) {
            assertNotNull(outputs[0], context + ": the device op returns; its refusal surfaces at the next op");
            INDArray output = outputs[0][0];
            assertEquals(0.0, output.amaxNumber().doubleValue(), 0.0,
                    context + ": a refused window attends no key, so every output row is zero (got " + output + ")");
        }
    }

    /** Distinct non-zero values, so attending any cache row gives a non-zero output. */
    private static INDArray values(double start, long... shape) {
        long length = 1;
        for (long dim : shape) length *= dim;
        return Nd4j.linspace(DataType.FLOAT, start, 0.125, length).reshape(shape);
    }
}
