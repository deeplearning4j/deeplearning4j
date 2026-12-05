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
import java.util.Arrays;
import java.util.List;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * onnx_multi_head_attention with an empty current key/value and a non-empty past (concat mode): the call adds no
 * key-value pair, so the output is attention over the past alone and present_key/present_value are the past.
 *
 * <p>The reference is composed here in DOUBLE from the operands' stored values: logits = scale * q . k + bias, the
 * causal mask right-aligned (query row qi sees key k when k &lt;= qi + max(pastSeq - seqQ, 0), FlashAttentionHelper's
 * rule), a max-shifted softmax, then the probability-weighted sum of v. Query head h reads KV head
 * h / (numHeads / numKvHeads). The softmax follows the kernels' shared rule (OnlineSoftmaxTemplates.h): a -inf logit
 * weighs exactly 0, a row that sees no key outputs zeros (softmaxInverseMass), and a NaN logit makes its row NaN.
 *
 * <p>Optional inputs share one absent rule: empty or rank 0. A rank &gt;= 1 bias of one element is present and
 * broadcast to every logit, so a -inf one masks every key (zero output) and a NaN one propagates; the old rule
 * dropped any bias of one element or fewer and returned finite attention.
 *
 * <p>Two geometries: GQA (4 query heads over 2 KV heads) with a value width different from the head width, so a past
 * read with the wrong head or width is visible; and a real past of one element ([1,1,1,1], headDim 1), which the old
 * "one element or fewer is a placeholder" rule dropped.
 *
 * <p>Before the fix the op zeroed the output, and the shape function marked present_key/present_value empty.
 */
public class OnnxMhaEmptyCurrentKvTest {

    /** One case geometry. */
    private static final class Geometry {
        final String name;
        final int batch;
        final int numHeads;
        final int numKvHeads;
        final int headDim;
        final int valueDim;
        final int pastSeq;

        Geometry(String name, int batch, int numHeads, int numKvHeads, int headDim, int valueDim, int pastSeq) {
            this.name = name;
            this.batch = batch;
            this.numHeads = numHeads;
            this.numKvHeads = numKvHeads;
            this.headDim = headDim;
            this.valueDim = valueDim;
            this.pastSeq = pastSeq;
        }

        @Override
        public String toString() {
            return name;
        }
    }

    private static final Geometry GQA = new Geometry("gqa", 2, 4, 2, 8, 6, 5);
    private static final Geometry ONE_ELEMENT_PAST = new Geometry("one-element-past", 1, 2, 1, 1, 1, 1);
    private static final Geometry[] GEOMETRIES = {GQA, ONE_ELEMENT_PAST};
    private static final DataType[] TYPES = {DataType.DOUBLE, DataType.FLOAT, DataType.HALF, DataType.BFLOAT16};

    static Stream<Arguments> cases() {
        List<Arguments> cases = new ArrayList<>();
        for (Geometry geometry : GEOMETRIES)
            for (DataType type : TYPES)
                for (int seqQ : new int[] {1, 3})
                    for (boolean causal : new boolean[] {false, true})
                        for (boolean withBias : new boolean[] {false, true})
                            cases.add(Arguments.of(geometry, type, seqQ, causal, withBias));
        return cases.stream();
    }

    static Stream<Arguments> oneElementBiasCases() {
        List<Arguments> cases = new ArrayList<>();
        for (Geometry geometry : GEOMETRIES)
            for (DataType type : TYPES)
                for (int seqQ : new int[] {1, 3})
                    for (boolean causal : new boolean[] {false, true})
                        for (long[] biasShape : new long[][] {{1, 1, 1, 1}, {1}})
                            for (double biasValue : new double[] {Double.NEGATIVE_INFINITY, Double.NaN, 0.75})
                                cases.add(Arguments.of(geometry, type, seqQ, causal, biasShape, biasValue));
        return cases.stream();
    }

    static Stream<Arguments> geometryCases() {
        List<Arguments> cases = new ArrayList<>();
        for (Geometry geometry : GEOMETRIES)
            for (DataType type : TYPES)
                for (int seqQ : new int[] {1, 3})
                    for (boolean causal : new boolean[] {false, true})
                        cases.add(Arguments.of(geometry, type, seqQ, causal));
        return cases.stream();
    }

    @ParameterizedTest(name = "{0} {1} seqQ={2} causal={3} bias={4}")
    @MethodSource("cases")
    void attendsOverThePastAndPresentIsThePast(Geometry g, DataType type, int seqQ, boolean causal, boolean withBias) {
        INDArray query = values(type, 11, g.batch, seqQ, g.numHeads * g.headDim);
        INDArray pastKey = values(type, 23, g.batch, g.numKvHeads, g.pastSeq, g.headDim);
        INDArray pastValue = values(type, 37, g.batch, g.numKvHeads, g.pastSeq, g.valueDim);
        INDArray bias = withBias ? values(DataType.FLOAT, 41, g.batch, g.numHeads, seqQ, g.pastSeq) : null;
        String context = g + " " + type + " seqQ=" + seqQ + " causal=" + causal + " bias=" + withBias;
        assertAttendsOverThePast(g, type, seqQ, causal, query, pastKey, pastValue, bias, bias, context);
    }

    /**
     * A rank &gt;= 1 bias of one element is present: it is broadcast to every logit. A -inf one masks every key, so
     * every row outputs zeros; a NaN one makes the output NaN; a finite one is applied (softmax cancels it only up
     * to rounding). Before the fix the op dropped it and returned the unbiased attention.
     */
    @ParameterizedTest(name = "{0} {1} seqQ={2} causal={3} biasShape={4} bias={5}")
    @MethodSource("oneElementBiasCases")
    void aOneElementBiasIsPresentAndBroadcast(Geometry g, DataType type, int seqQ, boolean causal, long[] biasShape,
                                              double biasValue) {
        INDArray query = values(type, 11, g.batch, seqQ, g.numHeads * g.headDim);
        INDArray pastKey = values(type, 23, g.batch, g.numKvHeads, g.pastSeq, g.headDim);
        INDArray pastValue = values(type, 37, g.batch, g.numKvHeads, g.pastSeq, g.valueDim);
        INDArray bias = Nd4j.valueArrayOf(biasShape, biasValue, DataType.FLOAT);
        INDArray broadcastBias =
                Nd4j.valueArrayOf(new long[] {g.batch, g.numHeads, seqQ, g.pastSeq}, biasValue, DataType.DOUBLE);
        String context = g + " " + type + " seqQ=" + seqQ + " causal=" + causal + " biasShape="
                + Arrays.toString(biasShape) + " bias=" + biasValue;
        assertAttendsOverThePast(g, type, seqQ, causal, query, pastKey, pastValue, bias, broadcastBias, context);
    }

    /** A rank-0 bias is the INDArray constructor's "no bias" placeholder: absent, even when it holds -inf. */
    @ParameterizedTest(name = "{0} {1} seqQ={2} causal={3}")
    @MethodSource("geometryCases")
    void aRankZeroBiasIsAbsent(Geometry g, DataType type, int seqQ, boolean causal) {
        INDArray query = values(type, 11, g.batch, seqQ, g.numHeads * g.headDim);
        INDArray pastKey = values(type, 23, g.batch, g.numKvHeads, g.pastSeq, g.headDim);
        INDArray pastValue = values(type, 37, g.batch, g.numKvHeads, g.pastSeq, g.valueDim);
        INDArray bias = Nd4j.scalar(Float.NEGATIVE_INFINITY);
        assertEquals(0, bias.rank(), "the placeholder bias must be rank 0");
        String context = g + " " + type + " seqQ=" + seqQ + " causal=" + causal + " rank-0 bias";
        assertAttendsOverThePast(g, type, seqQ, causal, query, pastKey, pastValue, bias, null, context);
    }

    /**
     * Runs the op with an empty current K/V and checks the output against the composed reference over the past
     * (with {@code referenceBias}, [batch, heads, seqQ, pastSeq] or null) and that present_key/present_value are the
     * past.
     */
    private static void assertAttendsOverThePast(Geometry g, DataType type, int seqQ, boolean causal, INDArray query,
                                                 INDArray pastKey, INDArray pastValue, INDArray bias,
                                                 INDArray referenceBias, String context) {
        INDArray emptyKey = Nd4j.create(type, g.batch, 0, g.numKvHeads * g.headDim);
        INDArray emptyValue = Nd4j.create(type, g.batch, 0, g.numKvHeads * g.valueDim);
        assertTrue(emptyKey.isEmpty() && emptyValue.isEmpty(), "the current K/V must be empty");

        INDArray[] outputs = Nd4j.exec(new OnnxMultiHeadAttention(query, emptyKey, emptyValue, bias, pastKey,
                pastValue, g.numHeads, 0.0, causal, 3));
        assertEquals(3, outputs.length, context + ": output count");

        INDArray output = outputs[0];
        assertEquals(type, output.dataType(), context + ": output dtype");
        assertArrayEquals(new long[] {g.batch, seqQ, g.numHeads * g.valueDim}, output.shape(),
                context + ": output shape");
        double[] expected = reference(g, query, pastKey, pastValue, referenceBias, seqQ, causal);
        double[] actual = output.castTo(DataType.DOUBLE).dup('c').data().asDouble();
        double ulp = unitRoundoff(type);
        for (int i = 0; i < expected.length; i++) {
            if (Double.isNaN(expected[i])) {
                assertTrue(Double.isNaN(actual[i]), context + ": output element " + i + " must be NaN, was "
                        + actual[i]);
                continue;
            }
            // The reference rounded once to the storage type, plus the accumulator's exp and dot-product
            // rounding. The zero output this replaces is off by the full attention value, far outside it.
            double tolerance = 64 * ulp * (1.0 + Math.abs(expected[i]));
            assertEquals(expected[i], actual[i], tolerance, context + ": output element " + i);
        }

        assertArrayEquals(pastKey.shape(), outputs[1].shape(), context + ": present_key shape is the past's");
        assertArrayEquals(pastValue.shape(), outputs[2].shape(), context + ": present_value shape is the past's");
        assertEquals(pastKey, outputs[1], context + ": present_key is the past key");
        assertEquals(pastValue, outputs[2], context + ": present_value is the past value");
    }

    /**
     * Attention of every query row over the past alone, in DOUBLE, from the operands' stored values. {@code bias} is
     * [batch, heads, seqQ, pastSeq] or null.
     */
    private static double[] reference(Geometry g, INDArray query, INDArray pastKey, INDArray pastValue, INDArray bias,
                                      int seqQ, boolean causal) {
        double[] q = query.castTo(DataType.DOUBLE).dup('c').data().asDouble();
        double[] k = pastKey.castTo(DataType.DOUBLE).dup('c').data().asDouble();
        double[] v = pastValue.castTo(DataType.DOUBLE).dup('c').data().asDouble();
        double[] b = bias == null ? null : bias.castTo(DataType.DOUBLE).dup('c').data().asDouble();
        double scale = 1.0 / Math.sqrt(g.headDim);
        int headsPerKvHead = g.numHeads / g.numKvHeads;
        int causalOffset = Math.max(g.pastSeq - seqQ, 0);
        double[] out = new double[g.batch * seqQ * g.numHeads * g.valueDim];
        for (int n = 0; n < g.batch; n++) {
            for (int h = 0; h < g.numHeads; h++) {
                int kvHead = h / headsPerKvHead;
                for (int qi = 0; qi < seqQ; qi++) {
                    double[] logits = new double[g.pastSeq];
                    double max = Double.NEGATIVE_INFINITY;
                    for (int key = 0; key < g.pastSeq; key++) {
                        if (causal && key > qi + causalOffset) {
                            logits[key] = Double.NEGATIVE_INFINITY;
                            continue;
                        }
                        double dot = 0.0;
                        for (int d = 0; d < g.headDim; d++) {
                            dot += q[((n * seqQ + qi) * g.numHeads + h) * g.headDim + d]
                                    * k[((n * g.numKvHeads + kvHead) * g.pastSeq + key) * g.headDim + d];
                        }
                        logits[key] = dot * scale
                                + (b == null ? 0.0 : b[((n * g.numHeads + h) * seqQ + qi) * g.pastSeq + key]);
                        max = Math.max(max, logits[key]);
                    }
                    // A -inf logit weighs exactly 0; a NaN logit makes max, and so every weight, NaN.
                    double[] weights = new double[g.pastSeq];
                    double sum = 0.0;
                    for (int key = 0; key < g.pastSeq; key++) {
                        weights[key] = logits[key] == Double.NEGATIVE_INFINITY ? 0.0 : Math.exp(logits[key] - max);
                        sum += weights[key];
                    }
                    // softmaxInverseMass: a row with no mass (every key masked) outputs zeros. A NaN mass gives
                    // 0 here too, and the NaN weights still carry NaN into every output.
                    double inverseMass = sum > 0.0 ? 1.0 / sum : 0.0;
                    for (int e = 0; e < g.valueDim; e++) {
                        double acc = 0.0;
                        for (int key = 0; key < g.pastSeq; key++) {
                            acc += weights[key] * v[((n * g.numKvHeads + kvHead) * g.pastSeq + key) * g.valueDim + e];
                        }
                        out[((n * seqQ + qi) * g.numHeads + h) * g.valueDim + e] = acc * inverseMass;
                    }
                }
            }
        }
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

    /** The storage type's unit roundoff: half its machine epsilon. */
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
