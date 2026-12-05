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

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;

/**
 * onnx_multi_head_attention with mixed operand dtypes computes in ONE dtype, the ADR-0166 join of Q, K, V and the
 * present pasts, and never narrows an operand to another's dtype. The output and present_key/present_value take that
 * dtype (the native shape function and Java's calculateOutputDataTypes agree), and only the output store converts.
 *
 * <p>The reference is composed here in DOUBLE from the operands' stored values (concat mode over past ++ current,
 * scale * q . k, the right-aligned causal mask, a max-shifted softmax, the probability-weighted sum of v; query head h
 * reads KV head h / (numHeads / numKvHeads)). Widening a stored value is exact, so a computation in the join sees
 * exactly these values and lands within the join's tolerance. Before the fix the body cast K, V and the pasts down to
 * the query's dtype: with HALF queries over FLOAT keys every key was rounded to HALF, an error of about 2^-11
 * relative, far beyond FLOAT's tolerance; and a HALF/BFLOAT16 mix (equal width) or a wider past kept the narrower
 * dtype as the output's.
 */
public class OnnxMhaMixedDtypeWideningTest {

    private static final int BATCH = 2;
    private static final int NUM_HEADS = 4;
    private static final int NUM_KV_HEADS = 2;
    private static final int HEAD_DIM = 8;
    private static final int VALUE_DIM = 6;
    private static final int PAST_SEQ = 3;

    /** One operand dtype combination and the join it must compute in. */
    private static final class Mix {
        final DataType query;
        final DataType key;
        final DataType value;
        final DataType past;  // null: no past
        final DataType join;

        Mix(DataType query, DataType key, DataType value, DataType past, DataType join) {
            this.query = query;
            this.key = key;
            this.value = value;
            this.past = past;
            this.join = join;
        }

        @Override
        public String toString() {
            return "Q=" + query + " K=" + key + " V=" + value + " past=" + (past == null ? "none" : past)
                    + " -> " + join;
        }
    }

    private static final Mix[] MIXES = {
            new Mix(DataType.HALF, DataType.FLOAT, DataType.FLOAT, null, DataType.FLOAT),
            new Mix(DataType.BFLOAT16, DataType.FLOAT, DataType.FLOAT, null, DataType.FLOAT),
            new Mix(DataType.HALF, DataType.HALF, DataType.FLOAT, null, DataType.FLOAT),
            // HALF and BFLOAT16 hold neither one another's range nor precision: the join is FLOAT.
            new Mix(DataType.HALF, DataType.BFLOAT16, DataType.BFLOAT16, null, DataType.FLOAT),
            new Mix(DataType.FLOAT, DataType.DOUBLE, DataType.DOUBLE, null, DataType.DOUBLE),
            // A past wider than Q/K/V joins too.
            new Mix(DataType.HALF, DataType.HALF, DataType.HALF, DataType.FLOAT, DataType.FLOAT),
            new Mix(DataType.BFLOAT16, DataType.FLOAT, DataType.FLOAT, DataType.BFLOAT16, DataType.FLOAT),
            new Mix(DataType.HALF, DataType.FLOAT, DataType.FLOAT, DataType.HALF, DataType.FLOAT),
    };

    static Stream<Arguments> cases() {
        List<Arguments> cases = new ArrayList<>();
        for (Mix mix : MIXES)
            for (int seqQ : new int[] {1, 3})
                for (boolean causal : new boolean[] {false, true})
                    cases.add(Arguments.of(mix, seqQ, causal));
        return cases.stream();
    }

    @ParameterizedTest(name = "{0} seqQ={1} causal={2}")
    @MethodSource("cases")
    void mixedOperandsComputeInTheirJoin(Mix mix, int seqQ, boolean causal) {
        INDArray query = values(mix.query, 11, BATCH, seqQ, NUM_HEADS * HEAD_DIM);
        INDArray key = values(mix.key, 13, BATCH, seqQ, NUM_KV_HEADS * HEAD_DIM);
        INDArray value = values(mix.value, 17, BATCH, seqQ, NUM_KV_HEADS * VALUE_DIM);
        INDArray pastKey = mix.past == null ? null : values(mix.past, 23, BATCH, NUM_KV_HEADS, PAST_SEQ, HEAD_DIM);
        INDArray pastValue = mix.past == null ? null
                : values(mix.past, 37, BATCH, NUM_KV_HEADS, PAST_SEQ, VALUE_DIM);
        int pastSeq = mix.past == null ? 0 : PAST_SEQ;
        String context = mix + " seqQ=" + seqQ + " causal=" + causal;

        OnnxMultiHeadAttention op = new OnnxMultiHeadAttention(query, key, value, null, pastKey, pastValue,
                NUM_HEADS, 0.0, causal);
        List<DataType> inputTypes = new ArrayList<>();
        for (INDArray input : op.inputArguments()) inputTypes.add(input.dataType());
        for (DataType declared : op.calculateOutputDataTypes(inputTypes))
            assertEquals(mix.join, declared, context + ": Java's declared output dtype is the join");

        INDArray[] outputs = Nd4j.exec(op);
        INDArray output = outputs[0];
        assertEquals(mix.join, output.dataType(), context + ": output dtype is the join");
        assertArrayEquals(new long[] {BATCH, seqQ, NUM_HEADS * VALUE_DIM}, output.shape(), context + ": output shape");

        double[] expected = reference(query, key, value, pastKey, pastValue, pastSeq, seqQ, causal);
        double[] actual = output.castTo(DataType.DOUBLE).dup('c').data().asDouble();
        double ulp = unitRoundoff(mix.join);
        for (int i = 0; i < expected.length; i++) {
            // The join's own rounding: one store plus the accumulator's exp and dot-product rounding. Keys or values
            // rounded to a narrower operand's dtype are off by that dtype's unit roundoff, far outside it.
            double tolerance = 64 * ulp * (1.0 + Math.abs(expected[i]));
            assertEquals(expected[i], actual[i], tolerance, context + ": output element " + i);
        }

        // present_key/present_value are past ++ current in the join: widening is exact, so the values are exact.
        assertEquals(mix.join, outputs[1].dataType(), context + ": present_key dtype is the join");
        assertEquals(mix.join, outputs[2].dataType(), context + ": present_value dtype is the join");
        assertArrayEquals(present(pastKey, key, pastSeq, seqQ, HEAD_DIM),
                outputs[1].castTo(DataType.DOUBLE).dup('c').data().asDouble(), context + ": present_key values");
        assertArrayEquals(present(pastValue, value, pastSeq, seqQ, VALUE_DIM),
                outputs[2].castTo(DataType.DOUBLE).dup('c').data().asDouble(), context + ": present_value values");
    }

    /** Concat-mode attention over past ++ current in DOUBLE, query row qi right-aligned at max(total - seqQ, 0) + qi. */
    private static double[] reference(INDArray query, INDArray key, INDArray value, INDArray pastKey,
                                      INDArray pastValue, int pastSeq, int seqQ, boolean causal) {
        double[] q = query.castTo(DataType.DOUBLE).dup('c').data().asDouble();
        double[] k = present(pastKey, key, pastSeq, seqQ, HEAD_DIM);
        double[] v = present(pastValue, value, pastSeq, seqQ, VALUE_DIM);
        int total = pastSeq + seqQ;
        double scale = 1.0 / Math.sqrt(HEAD_DIM);
        int headsPerKvHead = NUM_HEADS / NUM_KV_HEADS;
        int causalOffset = Math.max(total - seqQ, 0);
        double[] out = new double[BATCH * seqQ * NUM_HEADS * VALUE_DIM];
        for (int n = 0; n < BATCH; n++) {
            for (int h = 0; h < NUM_HEADS; h++) {
                int kvHead = h / headsPerKvHead;
                for (int qi = 0; qi < seqQ; qi++) {
                    double[] logits = new double[total];
                    double max = Double.NEGATIVE_INFINITY;
                    for (int t = 0; t < total; t++) {
                        if (causal && t > qi + causalOffset) {
                            logits[t] = Double.NEGATIVE_INFINITY;
                            continue;
                        }
                        double dot = 0.0;
                        for (int d = 0; d < HEAD_DIM; d++) {
                            dot += q[((n * seqQ + qi) * NUM_HEADS + h) * HEAD_DIM + d]
                                    * k[((n * NUM_KV_HEADS + kvHead) * total + t) * HEAD_DIM + d];
                        }
                        logits[t] = dot * scale;
                        max = Math.max(max, logits[t]);
                    }
                    double[] weights = new double[total];
                    double sum = 0.0;
                    for (int t = 0; t < total; t++) {
                        weights[t] = logits[t] == Double.NEGATIVE_INFINITY ? 0.0 : Math.exp(logits[t] - max);
                        sum += weights[t];
                    }
                    double inverseMass = sum > 0.0 ? 1.0 / sum : 0.0;
                    for (int e = 0; e < VALUE_DIM; e++) {
                        double acc = 0.0;
                        for (int t = 0; t < total; t++) {
                            acc += weights[t] * v[((n * NUM_KV_HEADS + kvHead) * total + t) * VALUE_DIM + e];
                        }
                        out[((n * seqQ + qi) * NUM_HEADS + h) * VALUE_DIM + e] = acc * inverseMass;
                    }
                }
            }
        }
        return out;
    }

    /**
     * past ([batch, kvHeads, pastSeq, width], null when pastSeq = 0) ++ current ([batch, rows, kvHeads * width]) as
     * [batch, kvHeads, pastSeq + rows, width] in DOUBLE, from the stored values.
     */
    private static double[] present(INDArray past, INDArray current, int pastSeq, int rows, int width) {
        double[] p = past == null ? null : past.castTo(DataType.DOUBLE).dup('c').data().asDouble();
        double[] c = current.castTo(DataType.DOUBLE).dup('c').data().asDouble();
        int total = pastSeq + rows;
        double[] out = new double[BATCH * NUM_KV_HEADS * total * width];
        for (int n = 0; n < BATCH; n++)
            for (int head = 0; head < NUM_KV_HEADS; head++)
                for (int t = 0; t < total; t++)
                    for (int d = 0; d < width; d++)
                        out[((n * NUM_KV_HEADS + head) * total + t) * width + d] = t < pastSeq
                                ? p[((n * NUM_KV_HEADS + head) * pastSeq + t) * width + d]
                                : c[((n * rows + (t - pastSeq)) * NUM_KV_HEADS + head) * width + d];
        return out;
    }

    /** Deterministic values in [-1, 1), stored in {@code type}. */
    private static INDArray values(DataType type, int seed, long... shape) {
        long length = 1;
        for (long extent : shape) length *= extent;
        double[] values = new double[(int) length];
        for (int i = 0; i < values.length; i++) values[i] = ((i * (long) seed + 7) % 97) / 48.5 - 1.0;
        return Nd4j.createFromArray(values).castTo(type).reshape('c', shape);
    }

    /** The dtype's unit roundoff: half its machine epsilon. */
    private static double unitRoundoff(DataType type) {
        switch (type) {
            case DOUBLE: return 0x1p-53;
            case FLOAT: return 0x1p-24;
            case HALF: return 0x1p-11;
            case BFLOAT16: return 0x1p-8;
            default: throw new IllegalArgumentException("no unit roundoff for " + type);
        }
    }
}
