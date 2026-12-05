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
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.OpContext;
import org.nd4j.linalg.api.ops.impl.transforms.custom.OnnxMultiHeadAttention;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.fail;

/**
 * DeclarableOp::validateDataTypes checks each input against its OWN position's admitted types, also after an absent
 * (null) optional input. A fastpath call whose optional input is never set (an OpContext filled per index) holds a
 * null at that position; the fastpath loop used to skip the null without counting it, so every later input was checked
 * against the previous position's set.
 *
 * <p>Witness: onnx_multi_head_attention in its in-place KV form with attn_bias (input 3, optional) absent. Inputs 4 and
 * 5 (past_key, past_value: ALL_FLOATS) and 6 (cache_position: ALL_INTS) follow the gap. Before the fix the INT64
 * cache_position was checked against input 5's ALL_FLOATS and refused ("for input: 5 DataType: [INT64]"). The same
 * call made through the op class, whose absent attn_bias is a placeholder rather than a gap, is the reference: the gap
 * form must produce the same output, present_key/present_value and in-place cache writes, bit for bit.
 */
public class ValidateDataTypesNullGapTest {

    private static final int BATCH = 1;
    private static final int NUM_HEADS = 2;
    private static final int NUM_KV_HEADS = 1;
    private static final int HEAD_DIM = 4;
    private static final int MAX_SEQ = 4;
    private static final int POSITION = 2;

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void aLaterInputIsCheckedAgainstItsOwnPositionAfterANullGap(Nd4jBackend backend) {
        INDArray query = Nd4j.linspace(DataType.FLOAT, -1.0, 0.125, NUM_HEADS * HEAD_DIM)
                .reshape('c', BATCH, 1, NUM_HEADS * HEAD_DIM);
        INDArray key = Nd4j.linspace(DataType.FLOAT, 0.5, -0.25, NUM_KV_HEADS * HEAD_DIM)
                .reshape('c', BATCH, 1, NUM_KV_HEADS * HEAD_DIM);
        INDArray value = Nd4j.linspace(DataType.FLOAT, -0.75, 0.375, NUM_KV_HEADS * HEAD_DIM)
                .reshape('c', BATCH, 1, NUM_KV_HEADS * HEAD_DIM);
        INDArray cache = Nd4j.linspace(DataType.FLOAT, 0.25, 0.0625, BATCH * NUM_KV_HEADS * MAX_SEQ * HEAD_DIM)
                .reshape('c', BATCH, NUM_KV_HEADS, MAX_SEQ, HEAD_DIM);
        INDArray cachePosition = Nd4j.createFromArray(new long[] {POSITION});

        // The reference: the op class's own wiring of an absent attn_bias.
        INDArray referenceKeyCache = cache.dup();
        INDArray referenceValueCache = cache.dup();
        OnnxMultiHeadAttention op = new OnnxMultiHeadAttention(query, key, value, null, referenceKeyCache,
                referenceValueCache, cachePosition, NUM_HEADS, 0.0, true);
        INDArray[] reference = Nd4j.exec(op);

        // The same call with input 3 never set: the native fastpath holds a null there.
        INDArray gapKeyCache = cache.dup();
        INDArray gapValueCache = cache.dup();
        INDArray[] gapOutputs = new INDArray[reference.length];
        for (int i = 0; i < reference.length; i++)
            gapOutputs[i] = Nd4j.create(reference[i].dataType(), reference[i].shape());
        try (OpContext context = Nd4j.getExecutioner().buildContext()) {
            context.setInputArray(0, query);
            context.setInputArray(1, key);
            context.setInputArray(2, value);
            context.setInputArray(4, gapKeyCache);
            context.setInputArray(5, gapValueCache);
            context.setInputArray(6, cachePosition);
            for (int i = 0; i < gapOutputs.length; i++) context.setOutputArray(i, gapOutputs[i]);
            context.setIArguments(op.iArgs());
            context.setTArguments(op.tArgs());
            context.setBArguments(op.bArgs());
            Nd4j.exec(op, context);
        } catch (RuntimeException e) {
            fail("the call with an absent attn_bias (input 3) was refused: " + e.getMessage(), e);
        } catch (Exception e) {
            fail("closing the call's context failed: " + e.getMessage(), e);
        }

        for (int i = 0; i < reference.length; i++) {
            assertEquals(reference[i].dataType(), gapOutputs[i].dataType(), "output " + i + " dtype");
            assertArrayEquals(reference[i].shape(), gapOutputs[i].shape(), "output " + i + " shape");
            assertArrayEquals(reference[i].dup('c').data().asFloat(), gapOutputs[i].dup('c').data().asFloat(), 0.0f,
                    "output " + i + " values");
        }
        assertArrayEquals(referenceKeyCache.dup('c').data().asFloat(), gapKeyCache.dup('c').data().asFloat(), 0.0f,
                "the key cache written in place at cache_position");
        assertArrayEquals(referenceValueCache.dup('c').data().asFloat(), gapValueCache.dup('c').data().asFloat(), 0.0f,
                "the value cache written in place at cache_position");
    }
}
