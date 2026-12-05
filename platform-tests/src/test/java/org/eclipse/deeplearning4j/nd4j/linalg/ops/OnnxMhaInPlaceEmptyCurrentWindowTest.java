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
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * onnx_multi_head_attention in in-place cache mode (cache_position wired) is concat mode over the past
 * {@code cache[:, :, :cache_position]} for every call: the same keys, the same right-aligned query rows and the causal
 * flag applied exactly as concat mode applies it. Concat mode over past ++ current attends keys [0, total) with query
 * row qi at max(total - seqQ, 0) + qi, seeing key k when k &lt;= that position under the causal flag.
 * <ul>
 *   <li>An empty current key/value is a window without rows: the call writes nothing and attends the cache prefix
 *   [0, pos) only (total = pos). The rows at and past pos hold stale values the call must never read.</li>
 *   <li>A current window of seqQ rows is written into the caches at [pos, pos + seqQ) and attended as past ++ current
 *   (total = pos + seqQ, so query row qi sits at pos + qi). With the causal flag off every row sees every one of
 *   those keys; the op used to force a causal cap in in-place mode, which made a multi-row non-causal call differ
 *   from concat mode.</li>
 * </ul>
 *
 * <p>The reference is composed here in DOUBLE from the operands' stored values (scale * q . k, the right-aligned
 * causal mask, a max-shifted softmax, the probability-weighted sum of v; query head h reads KV head
 * h / (numHeads / numKvHeads)), with the kernels' shared softmax rule (OnlineSoftmaxTemplates.h): a row that sees no
 * key outputs zeros. pos = 0 with an empty window is an empty prefix, so every row is such a row.
 *
 * <p>The model-level counterpart is {@code org.eclipse.deeplearning4j.llm.generation.TestNativeDecodeLoopRegression}, whose
 * in-place decode loop drives SmolDocling as rewritten by {@code SmolDoclingExternalKvToInPlacePatch} (causal flag 0,
 * the padded-prefill causal_mask carrying k &lt;= q).
 */
public class OnnxMhaInPlaceEmptyCurrentWindowTest {

    /** One case geometry; the cache holds {@code maxSeq} rows. */
    private static final class Geometry {
        final String name;
        final int batch;
        final int numHeads;
        final int numKvHeads;
        final int headDim;
        final int valueDim;
        final int maxSeq;

        Geometry(String name, int batch, int numHeads, int numKvHeads, int headDim, int valueDim, int maxSeq) {
            this.name = name;
            this.batch = batch;
            this.numHeads = numHeads;
            this.numKvHeads = numKvHeads;
            this.headDim = headDim;
            this.valueDim = valueDim;
            this.maxSeq = maxSeq;
        }

        @Override
        public String toString() {
            return name;
        }
    }

    /** Where cache_position falls for an empty window: an empty prefix, inside the cache, or a full cache. */
    enum CachePosition {
        ZERO, INSIDE, FULL;

        int in(Geometry g) {
            switch (this) {
                case ZERO: return 0;
                case INSIDE: return g.maxSeq - 2;
                default: return g.maxSeq;
            }
        }
    }

    /** Where a window of rows is written: at the start of the cache, or ending at its last row. */
    enum WindowPosition {
        START, END;

        int in(Geometry g, int rows) {
            return this == START ? 0 : g.maxSeq - rows;
        }
    }

    /** Grouped heads (4 query heads over 2 KV heads) with a value width different from the head width. */
    private static final Geometry GQA = new Geometry("gqa", 2, 4, 2, 8, 6, 7);
    /** One KV head of width 1 behind two query heads, a four-row cache. */
    private static final Geometry NARROW = new Geometry("narrow", 1, 2, 1, 1, 1, 4);
    private static final Geometry[] GEOMETRIES = {GQA, NARROW};
    private static final DataType[] TYPES = {DataType.DOUBLE, DataType.FLOAT, DataType.HALF, DataType.BFLOAT16};

    static Stream<Arguments> emptyWindowCases() {
        List<Arguments> cases = new ArrayList<>();
        for (Geometry geometry : GEOMETRIES)
            for (DataType type : TYPES)
                for (int seqQ : new int[] {1, 3})
                    for (boolean causal : new boolean[] {false, true})
                        for (CachePosition position : CachePosition.values())
                            cases.add(Arguments.of(geometry, type, seqQ, causal, position));
        return cases.stream();
    }

    static Stream<Arguments> windowWithRowsCases() {
        List<Arguments> cases = new ArrayList<>();
        for (Geometry geometry : GEOMETRIES)
            for (DataType type : TYPES)
                for (int seqQ : new int[] {1, 3})
                    for (boolean causal : new boolean[] {false, true})
                        for (WindowPosition position : WindowPosition.values())
                            cases.add(Arguments.of(geometry, type, seqQ, causal, position));
        return cases.stream();
    }

    @ParameterizedTest(name = "{0} {1} seqQ={2} causal={3} position={4}")
    @MethodSource("emptyWindowCases")
    void anEmptyCurrentWindowAttendsTheCachePrefix(Geometry g, DataType type, int seqQ, boolean causal,
                                                   CachePosition position) {
        int pos = position.in(g);
        INDArray query = values(type, 11, g.batch, seqQ, g.numHeads * g.headDim);
        INDArray keyCache = values(type, 23, g.batch, g.numKvHeads, g.maxSeq, g.headDim);
        INDArray valueCache = values(type, 37, g.batch, g.numKvHeads, g.maxSeq, g.valueDim);
        INDArray keyCacheBefore = keyCache.dup();
        INDArray valueCacheBefore = valueCache.dup();
        INDArray emptyKey = Nd4j.create(type, g.batch, 0, g.numKvHeads * g.headDim);
        INDArray emptyValue = Nd4j.create(type, g.batch, 0, g.numKvHeads * g.valueDim);
        assertTrue(emptyKey.isEmpty() && emptyValue.isEmpty(), "the current K/V must be empty");

        INDArray[] outputs = Nd4j.exec(new OnnxMultiHeadAttention(query, emptyKey, emptyValue, null, keyCache,
                valueCache, Nd4j.createFromArray(new long[] {pos}), g.numHeads, 0.0, causal));
        String context = g + " " + type + " seqQ=" + seqQ + " causal=" + causal + " cache_position=" + pos + "/"
                + g.maxSeq + " empty window";

        double[] expected = reference(g, query, keyCacheBefore, valueCacheBefore, null, null, pos, 0, seqQ, causal);
        assertOutput(g, type, seqQ, expected, outputs[0], context);
        assertEquals(keyCacheBefore, keyCache, context + ": a window without rows writes nothing into the key cache");
        assertEquals(valueCacheBefore, valueCache,
                context + ": a window without rows writes nothing into the value cache");
    }

    @ParameterizedTest(name = "{0} {1} seqQ={2} causal={3} position={4}")
    @MethodSource("windowWithRowsCases")
    void aWindowWithRowsTakesTheCausalFlagAsConcatModeDoes(Geometry g, DataType type, int seqQ, boolean causal,
                                                           WindowPosition position) {
        int pos = position.in(g, seqQ);
        INDArray query = values(type, 11, g.batch, seqQ, g.numHeads * g.headDim);
        INDArray key = values(type, 13, g.batch, seqQ, g.numKvHeads * g.headDim);
        INDArray value = values(type, 17, g.batch, seqQ, g.numKvHeads * g.valueDim);
        INDArray keyCache = values(type, 23, g.batch, g.numKvHeads, g.maxSeq, g.headDim);
        INDArray valueCache = values(type, 37, g.batch, g.numKvHeads, g.maxSeq, g.valueDim);
        INDArray keyCacheBefore = keyCache.dup();
        INDArray valueCacheBefore = valueCache.dup();

        INDArray[] outputs = Nd4j.exec(new OnnxMultiHeadAttention(query, key, value, null, keyCache, valueCache,
                Nd4j.createFromArray(new long[] {pos}), g.numHeads, 0.0, causal));
        String context = g + " " + type + " seqQ=" + seqQ + " causal=" + causal + " cache_position=" + pos + "/"
                + g.maxSeq + " window of " + seqQ + " rows";

        double[] expected = reference(g, query, keyCacheBefore, valueCacheBefore, key, value, pos, seqQ, seqQ, causal);
        assertOutput(g, type, seqQ, expected, outputs[0], context);
        assertArrayEquals(writtenCache(keyCacheBefore, key, g, g.headDim, pos, seqQ),
                keyCache.castTo(DataType.DOUBLE).dup('c').data().asDouble(),
                context + ": the key cache holds the current rows at [pos, pos + seqQ) and nothing else changed");
        assertArrayEquals(writtenCache(valueCacheBefore, value, g, g.valueDim, pos, seqQ),
                valueCache.castTo(DataType.DOUBLE).dup('c').data().asDouble(),
                context + ": the value cache holds the current rows at [pos, pos + seqQ) and nothing else changed");
    }

    private static void assertOutput(Geometry g, DataType type, int seqQ, double[] expected, INDArray output,
                                     String context) {
        assertEquals(type, output.dataType(), context + ": output dtype");
        assertArrayEquals(new long[] {g.batch, seqQ, g.numHeads * g.valueDim}, output.shape(),
                context + ": output shape");
        double[] actual = output.castTo(DataType.DOUBLE).dup('c').data().asDouble();
        double ulp = unitRoundoff(type);
        for (int i = 0; i < expected.length; i++) {
            // The reference rounded once to the storage type, plus the accumulator's exp and dot-product rounding.
            // Attending stale rows, dropping keys to a causal cap the flag did not ask for, or zeroing the output
            // is off by a whole attention value.
            double tolerance = 64 * ulp * (1.0 + Math.abs(expected[i]));
            assertEquals(expected[i], actual[i], tolerance, context + ": output element " + i);
        }
    }

    /**
     * Concat-mode attention in DOUBLE from the operands' stored values over past ++ current: the past is
     * {@code cache[:, :, :pos]} ([batch, kvHeads, maxSeq, width]) and the current rows are {@code current}
     * ([batch, rows, kvHeads * width], null when rows = 0). Query row qi sits at max(pos + rows - seqQ, 0) + qi and,
     * when causal, sees the keys up to that position; a row with no key outputs zeros.
     */
    private static double[] reference(Geometry g, INDArray query, INDArray keyCache, INDArray valueCache,
                                      INDArray currentKey, INDArray currentValue, int pos, int rows, int seqQ,
                                      boolean causal) {
        double[] q = query.castTo(DataType.DOUBLE).dup('c').data().asDouble();
        double[] kc = keyCache.castTo(DataType.DOUBLE).dup('c').data().asDouble();
        double[] vc = valueCache.castTo(DataType.DOUBLE).dup('c').data().asDouble();
        double[] kw = rows > 0 ? currentKey.castTo(DataType.DOUBLE).dup('c').data().asDouble() : null;
        double[] vw = rows > 0 ? currentValue.castTo(DataType.DOUBLE).dup('c').data().asDouble() : null;
        int total = pos + rows;
        double scale = 1.0 / Math.sqrt(g.headDim);
        int headsPerKvHead = g.numHeads / g.numKvHeads;
        int causalOffset = Math.max(total - seqQ, 0);
        double[] out = new double[g.batch * seqQ * g.numHeads * g.valueDim];
        for (int n = 0; n < g.batch; n++) {
            for (int h = 0; h < g.numHeads; h++) {
                int kvHead = h / headsPerKvHead;
                for (int qi = 0; qi < seqQ; qi++) {
                    double[] logits = new double[total];
                    double max = Double.NEGATIVE_INFINITY;
                    for (int key = 0; key < total; key++) {
                        if (causal && key > qi + causalOffset) {
                            logits[key] = Double.NEGATIVE_INFINITY;
                            continue;
                        }
                        double dot = 0.0;
                        for (int d = 0; d < g.headDim; d++) {
                            dot += q[((n * seqQ + qi) * g.numHeads + h) * g.headDim + d]
                                    * keyAt(g, kc, kw, g.headDim, pos, rows, n, kvHead, key, d);
                        }
                        logits[key] = dot * scale;
                        max = Math.max(max, logits[key]);
                    }
                    double[] weights = new double[total];
                    double sum = 0.0;
                    for (int key = 0; key < total; key++) {
                        weights[key] = logits[key] == Double.NEGATIVE_INFINITY ? 0.0 : Math.exp(logits[key] - max);
                        sum += weights[key];
                    }
                    // softmaxInverseMass: a row with no mass (no key) outputs zeros.
                    double inverseMass = sum > 0.0 ? 1.0 / sum : 0.0;
                    for (int e = 0; e < g.valueDim; e++) {
                        double acc = 0.0;
                        for (int key = 0; key < total; key++) {
                            acc += weights[key] * keyAt(g, vc, vw, g.valueDim, pos, rows, n, kvHead, key, e);
                        }
                        out[((n * seqQ + qi) * g.numHeads + h) * g.valueDim + e] = acc * inverseMass;
                    }
                }
            }
        }
        return out;
    }

    /** Element {@code d} of key/value row {@code key} of past ++ current for (batch n, KV head kvHead). */
    private static double keyAt(Geometry g, double[] cache, double[] current, int width, int pos, int rows, int n,
                                int kvHead, int key, int d) {
        if (key < pos) return cache[((n * g.numKvHeads + kvHead) * g.maxSeq + key) * width + d];
        return current[((n * rows + (key - pos)) * g.numKvHeads + kvHead) * width + d];
    }

    /** {@code before} ([batch, kvHeads, maxSeq, width]) with the current rows written at [pos, pos + rows). */
    private static double[] writtenCache(INDArray before, INDArray current, Geometry g, int width, int pos,
                                         int rows) {
        double[] cache = before.castTo(DataType.DOUBLE).dup('c').data().asDouble();
        double[] window = current.castTo(DataType.DOUBLE).dup('c').data().asDouble();
        for (int n = 0; n < g.batch; n++)
            for (int head = 0; head < g.numKvHeads; head++)
                for (int row = 0; row < rows; row++)
                    for (int d = 0; d < width; d++)
                        cache[((n * g.numKvHeads + head) * g.maxSeq + pos + row) * width + d] =
                                window[((n * rows + row) * g.numKvHeads + head) * width + d];
        return cache;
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
