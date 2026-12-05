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

import org.eclipse.deeplearning4j.nd4j.linalg.ops.Fp8QuantizeContractTest.Fp8Ref;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.common.tests.tags.NativeTag;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.BaseNd4jTestWithBackends;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.api.ops.impl.transforms.custom.DotProductAttentionV2;
import org.nd4j.linalg.api.ops.impl.transforms.custom.KVCacheDequantize;
import org.nd4j.linalg.api.ops.impl.transforms.custom.KVCacheQuantize;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;
import org.nd4j.linalg.indexing.NDArrayIndex;

import java.util.Arrays;
import java.util.Random;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assertions.fail;

/**
 * The quantised KV cache of {@code dot_product_attention_v2} holds INT8, FP8 E4M3, FP8 E5M2 or packed INT4 codes in
 * INT8-typed storage, and every reader and the writer of it decodes all four: the single-token fused decode (CPU and
 * CUDA), its value-masked route ({@code FlashAttentionHelper::forwardMaskedQuantised}), the training-dropout re-sum of
 * that route (over the value cache dequantized in the format of the cache) and the in-place quantising write. The
 * format is {@code I_ARG(1)} of the op (absent means INT8, so a graph built before the format existed
 * decodes as before); an unsupported format is an error, never a silent INT8 decode.
 *
 * <p>Each case quantises a float K/V history with {@code kv_cache_quantize} in the format under test, in both cache
 * layouts (row-inline scales, separate FLOAT32 scale arrays) and either as contiguous tensors or as permuted views
 * (non-canonical strides), then decodes one token (row {@code POS} comes from the current K/V window, not from the
 * cache) and compares with a Java reference that reads the very same codes and scales, decodes them as
 * {@code decode(code) * scale} in FLOAT32 and runs the same attention arithmetic in the same order.</p>
 *
 * <p>INT4 packs two codes per byte (element {@code 2j} in the low and {@code 2j + 1} in the high nibble of byte
 * {@code j}, each holding its code + 8) in COMPACT rows of {@code ceil(headDim / 2)} code bytes, with nothing after
 * them but the FLOAT32 scale of a row-inline row (an INT4 row is {@code ceil(headDim / 2) + 4} bytes there, half as
 * wide as INT8's {@code headDim + 4}; an odd row's last byte holds code 0, nibble 8, in its high half), so its cases
 * run at an even and at an odd head dimension. Its reference is the output of {@code kv_cache_dequantize} on a
 * separate-scale quantization of the same history, and the codes and scales of the layout under test have to equal
 * that quantization's bit for bit. The rows the writer stores equal what {@code kv_cache_quantize} produces for the
 * current token; the cache row it writes is filled with garbage first, so a nibble or a scale byte the writer leaves
 * alone is caught. A code cache with a strided last dimension (separate scales only, since a row-inline row has a unit
 * stride) checks that the nibbles are addressed through the strides.</p>
 *
 * <p>A call may carry a window of {@code W >= 1} current K/V rows ({@code [batch, W, kvHeads, headDim]}: the single
 * token of a decode step is W = 1, a speculative verify window is K + 1), which the writer quantizes in place at cache
 * positions {@code cachePosition .. cachePosition + W - 1} and which {@code W} query rows attend together with the
 * cached history: query row {@code qi} reads its own window row from the float window and every other row (history
 * and the other window rows) from the quantised cache, with the causal mask of the window when the op asks for it. The
 * window cases below run W = 1, 2 and 5 over all four formats, both layouts, the views, an even and an odd head
 * dimension, the fused route and the value-masked route, and compare with the {@code kv_cache_dequantize} of a
 * separate-scale {@code kv_cache_quantize} of the history and of the window (logits bit for bit), with the {@code W}
 * chained single-token calls (a verify window is exactly the chain of the tokens it verifies) and with
 * {@code kv_cache_quantize} for the rows the writer stores.</p>
 *
 * <p>What is compared bit for bit:</p>
 * <ul>
 *   <li>the pre-softmax logits on arbitrary data: the dot product runs ascending over the head dimension in FLOAT32
 *       on both backends (the CPU build contracts no FMA, CUDA is built with {@code --fmad=false}) with the same
 *       per-element decode, so the reference reproduces them exactly (the scale of INT8 rows is folded after the dot,
 *       as the INT8 readers always did);</li>
 *   <li>the attention output and weights where the softmax is exact whatever the exp implementation: uniform weights
 *       over a power-of-two number of rows (all logits 0), and one-hot weights (the other logits sit thousands below
 *       the largest, so their weights underflow to 0). The data is exact by construction: a row's largest magnitude is
 *       the format's maximum times a power of two, so its native scale is that power of two and every element is a
 *       code value times it, and every sum is exact in FLOAT32 (checked first by the test itself);</li>
 *   <li>the rows the writer stores for the current token, and that it leaves every other row alone.</li>
 * </ul>
 * <p>The softmax weights and output on arbitrary data are only close, not identical: CUDA runs an online softmax
 * with {@code __expf} where the CPU runs two passes with {@code expf}.</p>
 */
@NativeTag
@Tag(TagNames.CUSTOM_FUNCTIONALITY)
public class Fp8KvAttentionReaderTest extends BaseNd4jTestWithBackends {

    /** Batch. */
    private static final int B = 2;
    /** Query heads; every KV head serves two of them. */
    private static final int QH = 4;
    private static final int KVH = 2;
    private static final int HD = 8;
    /** Rows of the cache. */
    private static final int S = 8;
    /** The decoded token: row POS is read from the current K/V window and written to the cache; rows below it are read from the cache. */
    private static final int POS = S - 1;
    /** One-hot queries: large enough that every other logit is thousands below the keyed one. */
    private static final float ONE_HOT = 4096.0f;

    private static final KvFormat INT8 = new KvFormat("INT8", KVCacheQuantize.FORMAT_INT8, null, 127.0f);
    private static final KvFormat E4M3 = new KvFormat("E4M3", KVCacheQuantize.FORMAT_FP8_E4M3,
            new Fp8Ref("E4M3", 0, 1, false, 4, 3, 7, 448.0f, 0x7E), 448.0f);
    private static final KvFormat E5M2 = new KvFormat("E5M2", KVCacheQuantize.FORMAT_FP8_E5M2,
            new Fp8Ref("E5M2", 1, 2, true, 5, 2, 15, 57344.0f, 0x7B), 57344.0f);
    /** Two codes per byte; the last byte of an odd row holds a single element. */
    private static final KvFormat INT4 = new KvFormat("INT4", KVCacheQuantize.FORMAT_INT4, null, 7.0f);
    private static final KvFormat[] FORMATS = {INT8, E4M3, E5M2, INT4};
    /** Head dimensions of the INT4 cases: HD (even) and an odd one. The other formats run at HD only. */
    private static final int[] INT4_HEAD_DIMS = {HD, 7};

    public static Stream<Arguments> backendFormatLayoutAndView() {
        return configs().flatMap(backend -> Arrays.stream(FORMATS)
                .flatMap(format -> Arrays.stream(format.headDims()).boxed()
                        .flatMap(hd -> Stream.of(true, false)
                                .flatMap(rowInline -> Arrays.stream(View.values())
                                        .filter(view -> view.supports(format, rowInline))
                                        .map(view -> Arguments.of(backend.get()[0], format, hd, rowInline, view))))));
    }

    public static Stream<Arguments> backendFormatAndLayout() {
        return configs().flatMap(backend -> Arrays.stream(FORMATS)
                .flatMap(format -> Arrays.stream(format.headDims()).boxed()
                        .flatMap(hd -> Stream.of(true, false)
                                .map(rowInline -> Arguments.of(backend.get()[0], format, hd, rowInline)))));
    }

    /** The head dimensions of INT4, whose row layout depends on their parity. */
    public static Stream<Arguments> backendAndInt4HeadDim() {
        return configs().flatMap(backend -> Arrays.stream(INT4.headDims()).boxed()
                .map(hd -> Arguments.of(backend.get()[0], hd)));
    }

    /** Window lengths of the multi-row cases: one decode token, a two-row window and the five-row window of K = 4. */
    private static final int[] WINDOWS = {1, 2, 5};
    /** Head dimensions of the multi-row cases, for every format: HD (even) and an odd one. */
    private static final int[] WINDOW_HEAD_DIMS = {HD, 7};

    /** Every format at an even and an odd head dimension, every window length, both layouts and every view. */
    public static Stream<Arguments> backendFormatWindowLayoutAndView() {
        return configs().flatMap(backend -> Arrays.stream(FORMATS)
                .flatMap(format -> Arrays.stream(WINDOW_HEAD_DIMS).boxed()
                        .flatMap(hd -> Arrays.stream(WINDOWS).boxed()
                                .flatMap(window -> Stream.of(true, false)
                                        .flatMap(rowInline -> Arrays.stream(View.values())
                                                .filter(view -> view.supports(format, rowInline))
                                                .map(view -> Arguments.of(backend.get()[0], format, hd, window,
                                                        rowInline, view)))))));
    }

    /** {@link #backendFormatWindowLayoutAndView()} without the views (the caches as kv_cache_quantize wrote them). */
    public static Stream<Arguments> backendFormatWindowAndLayout() {
        return configs().flatMap(backend -> Arrays.stream(FORMATS)
                .flatMap(format -> Arrays.stream(WINDOW_HEAD_DIMS).boxed()
                        .flatMap(hd -> Arrays.stream(WINDOWS).boxed()
                                .flatMap(window -> Stream.of(true, false)
                                        .map(rowInline -> Arguments.of(backend.get()[0], format, hd, window,
                                                rowInline))))));
    }

    // ------------------------------------------------------------------------------------------------------------
    // The readers and the writer
    // ------------------------------------------------------------------------------------------------------------

    /**
     * All logits are 0 (the query is zero), so the weights are exactly 1/8 and the output is the mean of the eight
     * value rows: every value element of every row (seven cache rows decoded, one window row) reaches the output
     * through the decode of the format, with the scales of its row.
     */
    @ParameterizedTest
    @MethodSource("backendFormatLayoutAndView")
    public void uniformWeightsDecodeEveryValueElement(Nd4jBackend backend, KvFormat format, int hd,
                                                      boolean rowInline, View view) {
        Fixture fixture = uniformFixture(format, hd);
        String context = describe(backend, format, hd, rowInline, view, "uniform weights");
        assertUniformResult(context, fixture, run(fixture, rowInline, view, false, formatArgument(format)));
    }

    /**
     * Every query head keys one row by a one-hot query against keys whose selector element is plus the row's unit for
     * that row and minus it for the others: the weights are exactly one-hot, so the output is exactly that row of the
     * values (decoded from the cache, or the window row), and the logits are exactly the products of the decoded keys.
     */
    @ParameterizedTest
    @MethodSource("backendFormatLayoutAndView")
    public void oneHotWeightsPickTheKeyedRow(Nd4jBackend backend, KvFormat format, int hd, boolean rowInline,
                                             View view) {
        Fixture fixture = oneHotFixture(format, hd);
        String context = describe(backend, format, hd, rowInline, view, "one-hot weights");
        assertOneHotResult(context, fixture, run(fixture, rowInline, view, false, formatArgument(format)));
    }

    /** Arbitrary data and scales: the logits equal the reference bit for bit, the softmax and output are close. */
    @ParameterizedTest
    @MethodSource("backendFormatLayoutAndView")
    public void logitsOfArbitraryDataMatchTheReferenceBitForBit(Nd4jBackend backend, KvFormat format, int hd,
                                                                boolean rowInline, View view) {
        Fixture fixture = generalFixture(format, hd);
        String context = describe(backend, format, hd, rowInline, view, "arbitrary data");
        Run run = run(fixture, rowInline, view, false, formatArgument(format));

        float[] logits = referenceLogits(fixture, run.keyBefore);
        assertFloatsIdentical(context + " logits", logits, floats(run.outputs[2]));
        assertSoftmaxClose(context, fixture, run, logits);
        assertCachesAfterTheCall(context, fixture, run);
    }

    /**
     * A value mask routes the decode through {@code FlashAttentionHelper::forwardMaskedQuantised} (the fused quantised
     * read for the logits, the dequantize of the value cache with the same format for the dropout re-sum). A mask that
     * keeps every key changes nothing, so the results are those of the unmasked route.
     */
    @ParameterizedTest
    @MethodSource("backendFormatAndLayout")
    public void valueMaskedRouteDecodesTheSameCodes(Nd4jBackend backend, KvFormat format, int hd, boolean rowInline) {
        Fixture uniform = uniformFixture(format, hd);
        String uniformContext = describe(backend, format, hd, rowInline, View.CONTIGUOUS,
                "value mask, uniform weights");
        assertUniformResult(uniformContext, uniform,
                run(uniform, rowInline, View.CONTIGUOUS, true, formatArgument(format)));

        Fixture oneHot = oneHotFixture(format, hd);
        String oneHotContext = describe(backend, format, hd, rowInline, View.CONTIGUOUS,
                "value mask, one-hot weights");
        assertOneHotResult(oneHotContext, oneHot,
                run(oneHot, rowInline, View.CONTIGUOUS, true, formatArgument(format)));

        if (format.packed) {
            // INT4 also on arbitrary data (arbitrary scales and nibbles): the masked route's logits are the unmasked
            // reader's, bit for bit, and the caches are written the same way.
            Fixture general = generalFixture(format, hd);
            String generalContext = describe(backend, format, hd, rowInline, View.CONTIGUOUS,
                    "value mask, arbitrary data");
            Run run = run(general, rowInline, View.CONTIGUOUS, true, formatArgument(format));
            float[] logits = referenceLogits(general, run.keyBefore);
            assertFloatsIdentical(generalContext + " logits", logits, floats(run.outputs[2]));
            assertSoftmaxClose(generalContext, general, run, logits);
            assertCachesAfterTheCall(generalContext, general, run);
        }
    }

    /**
     * Training dropout runs the decode through the masked quantised route too, whose re-sum multiplies the dropped
     * weights with the value cache dequantized in the format of the cache (a row-inline row has its scale read in
     * place; row {@code POS} comes from the current window). The logits are the fused reader's, bit for bit; a weight
     * is dropped (exactly 0) or the softmax weight scaled by 1 / (1 - p), and the output is the sum of the returned
     * weights over the decoded value rows.
     */
    @ParameterizedTest
    @MethodSource("backendFormatAndLayout")
    public void trainingDropoutResumsOverTheDecodedValueRows(Nd4jBackend backend, KvFormat format, int hd,
                                                             boolean rowInline) {
        Fixture fixture = generalFixture(format, hd);
        String context = describe(backend, format, hd, rowInline, View.CONTIGUOUS, "training dropout");
        double dropout = 0.5;
        Run run = run(fixture, rowInline, View.CONTIGUOUS, false, formatArgument(format), dropout, true);
        assertEquals(4, run.outputs.length, context + ": output, weights, logits and keep mask");

        float[] logits = referenceLogits(fixture, run.keyBefore);
        assertFloatsIdentical(context + " logits", logits, floats(run.outputs[2]));
        float[] actualWeights = floats(run.outputs[1]);
        float[] actualOutput = floats(run.outputs[0]);
        int dropped = 0;
        for (int b = 0; b < B; b++) {
            for (int qHead = 0; qHead < QH; qHead++) {
                int h = qHead / (QH / KVH);
                int base = (b * QH + qHead) * S;
                double maximum = Double.NEGATIVE_INFINITY;
                for (int s = 0; s < S; s++) {
                    maximum = Math.max(maximum, logits[base + s]);
                }
                double[] softmax = new double[S];
                double sum = 0.0;
                for (int s = 0; s < S; s++) {
                    softmax[s] = Math.exp(logits[base + s] - maximum);
                    sum += softmax[s];
                }
                for (int s = 0; s < S; s++) {
                    if (actualWeights[base + s] == 0.0f) {
                        dropped++;
                    } else {
                        assertEquals(softmax[s] / sum / (1.0 - dropout), actualWeights[base + s], 2.0e-5,
                                context + ": kept weight of head " + qHead + " batch " + b + " row " + s);
                    }
                }
                for (int d = 0; d < hd; d++) {
                    double expected = 0.0;
                    double magnitude = 0.0;
                    for (int s = 0; s < S; s++) {
                        double term = actualWeights[base + s]
                                * (double) valueElement(fixture, run.valueBefore, b, s, h, d);
                        expected += term;
                        magnitude += Math.abs(term);
                    }
                    assertEquals(expected, actualOutput[(b * QH + qHead) * hd + d], 2.0e-5 * magnitude + 1.0e-6,
                            context + ": output of head " + qHead + " batch " + b + " column " + d);
                }
            }
        }
        // Each of the B * QH * S weights is dropped with probability 1/2: all dropped or all kept is a 2^-63 event.
        if (dropped == 0 || dropped == B * QH * S) {
            fail(context + ": dropout dropped " + dropped + " of " + B * QH * S + " weights");
        }
        assertCachesAfterTheCall(context, fixture, run);
    }

    /**
     * The INT4 row layout the readers and the writer share: a row is COMPACT, its {@code ceil(headDim / 2)} code bytes
     * hold the nibbles of the element pairs (element 2j low, 2j + 1 high, each code + 8; the missing last element of an
     * odd row is code 0, nibble 8) and nothing pads them; a row-inline row is those bytes and the FLOAT32 scale that
     * follows them, {@code ceil(headDim / 2) + 4} bytes (half an INT8 row's code bytes). The separate-scale
     * quantization has the same bytes and scales, and {@code kv_cache_dequantize} of it (told the row length, which
     * the packed width does not determine) is {@code (nibble - 8) * scale} per element.
     */
    @ParameterizedTest
    @MethodSource("backendAndInt4HeadDim")
    public void int4RowsAreCompactNibblesThenTheScale(Nd4jBackend backend, int hd) {
        Fixture fixture = generalFixture(INT4, hd);
        INDArray history = tensor(fixture.keyHistory, B, S, KVH, hd);
        INDArray inline = Nd4j.exec(new KVCacheQuantize(history, KVCacheQuantize.FORMAT_INT4, true))[0];
        INDArray[] separate = Nd4j.exec(new KVCacheQuantize(history, KVCacheQuantize.FORMAT_INT4));
        String context = describe(backend, INT4, hd, true, View.CONTIGUOUS, "INT4 row layout");
        int packedLength = (hd + 1) / 2;
        assertEquals(packedLength, fixture.codeBytes, context + ": the fixture's code bytes are the compact row");
        assertArrayEquals(new long[]{B, S, KVH, packedLength + 4}, inline.shape(), context + ": row-inline shape");
        assertArrayEquals(new long[]{B, S, KVH, packedLength}, separate[0].shape(), context + ": separate-scale shape");
        assertArrayEquals(new long[]{B, S, KVH}, separate[1].shape(), context + ": scale shape");

        int width = packedLength + 4;
        int[] raw = bytes(inline);
        for (int row = 0; row < B * S * KVH; row++) {
            if (hd % 2 == 1) {
                assertEquals(8, raw[row * width + packedLength - 1] >> 4,
                        context + ": row " + row + " holds code 0 for the element an odd row lacks");
            }
        }

        QuantisedCache inlineRows = parse(inline, null, hd);
        QuantisedCache separateRows = parse(separate[0], separate[1], hd);
        assertArrayEquals(separateRows.codes, inlineRows.codes, context + ": the layouts hold the same bytes");
        assertFloatsIdentical(context + " scales", separateRows.scales, inlineRows.scales);

        float[] dequantized = floats(Nd4j.exec(new KVCacheDequantize(separate[0], separate[1],
                KVCacheQuantize.FORMAT_INT4, hd))[0]);
        float[] expected = new float[dequantized.length];
        for (int row = 0; row < B * S * KVH; row++) {
            for (int d = 0; d < hd; d++) {
                int nibble = (separateRows.codes[row * packedLength + (d >> 1)] >> ((d & 1) * 4)) & 0x0F;
                expected[row * hd + d] = (float) (nibble - 8) * separateRows.scales[row];
            }
        }
        assertFloatsIdentical(context + " kv_cache_dequantize", expected, dequantized);
        // Without the row length the dequantize cannot tell hd = 2k - 1 from 2k and is refused, never guessed.
        assertThrows(IllegalArgumentException.class,
                () -> new KVCacheDequantize(separate[0], separate[1], KVCacheQuantize.FORMAT_INT4));
    }

    // ------------------------------------------------------------------------------------------------------------
    // The format argument
    // ------------------------------------------------------------------------------------------------------------

    /**
     * Graphs built before the format existed carry no integer argument, or the legacy Java constructor's single
     * {@code kvCachePosition}: both decode as INT8, exactly like the explicit INT8 format. The legacy argument is the
     * decoded position (7 here), which would be an unsupported format if it were read as one.
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void int8WithoutAFormatArgumentIsUnchanged(Nd4jBackend backend) {
        for (boolean rowInline : new boolean[]{true, false}) {
            Fixture fixture = uniformFixture(INT8, HD);
            String layout = describe(backend, INT8, HD, rowInline, View.CONTIGUOUS, "INT8 without a format argument");
            Run explicit = run(fixture, rowInline, View.CONTIGUOUS, false, formatArgument(INT8));
            assertUniformResult(layout + " (explicit INT8)", fixture, explicit);
            for (int[] arguments : new int[][]{null, {POS}}) {
                Run implicit = run(fixture, rowInline, View.CONTIGUOUS, false, arguments);
                String context = layout + " (integer arguments " + Arrays.toString(arguments) + ")";
                assertUniformResult(context, fixture, implicit);
                for (int output = 0; output < 3; output++) {
                    assertFloatsIdentical(context + " output " + output, floats(explicit.outputs[output]),
                            floats(implicit.outputs[output]));
                }
            }
        }
    }

    /** A format past INT4, a negative or an unknown value: an error, not an INT8 decode of the caches. */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void unsupportedFormatsThrow(Nd4jBackend backend) {
        Fixture fixture = uniformFixture(E4M3, HD);
        for (boolean rowInline : new boolean[]{true, false}) {
            for (int unsupported : new int[]{KVCacheQuantize.FORMAT_INT4 + 1, 7, -1}) {
                final boolean inline = rowInline;
                final int format = unsupported;
                assertThrows(RuntimeException.class,
                        () -> run(fixture, inline, View.CONTIGUOUS, false, new int[]{0, format}),
                        describe(backend, E4M3, HD, rowInline, View.CONTIGUOUS, "KV quantization format " + unsupported));
            }
        }
    }

    /** The format (FP8 or INT4) names how INT8-typed caches are coded: over float caches it is an error. */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void fp8FormatOverFloatCachesThrows(Nd4jBackend backend) {
        Fixture fixture = uniformFixture(E4M3, HD);
        INDArray empty = Nd4j.empty(DataType.FLOAT);
        for (int format : new int[]{KVCacheQuantize.FORMAT_FP8_E4M3, KVCacheQuantize.FORMAT_INT4}) {
            DynamicCustomOp op = DynamicCustomOp.builder("dot_product_attention_v2")
                    .addInputs(tensor(fixture.query, B, 1, QH, HD), tensor(fixture.valueCurrent, B, 1, KVH, HD),
                            tensor(fixture.keyCurrent, B, 1, KVH, HD), empty, empty,
                            tensor(fixture.keyHistory, B, S, KVH, HD), tensor(fixture.valueHistory, B, S, KVH, HD),
                            Nd4j.scalar((long) POS).castTo(DataType.INT64), empty)
                    .addFloatingPointArguments(fixture.scale, 0.0)
                    .addBooleanArguments(false, false, true)
                    .addIntegerArguments(0, format)
                    .build();
            assertThrows(RuntimeException.class, () -> Nd4j.exec(op),
                    backend.getClass().getSimpleName() + ": KV quantization format " + format + " over FLOAT caches");
        }
    }

    /**
     * The format is a 64-bit integer argument, checked at that width: a value past the int range names no format even
     * when its low 32 bits do. 2^32 and Long.MIN_VALUE narrow to INT8, which FLOAT caches accept, so narrowing first
     * would run the float path instead of throwing; 2^32 + 1, 2^32 + 2 and 2^32 + 3 narrow to the FP8 and INT4 formats.
     * The Java op does not wrap them either: configuring it from such an argument fails.
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void formatsPastTheIntRangeThrow(Nd4jBackend backend) {
        Fixture fixture = uniformFixture(E4M3, HD);
        INDArray empty = Nd4j.empty(DataType.FLOAT);
        for (long wide : new long[]{1L << 32, (1L << 32) + 1, (1L << 32) + 2, (1L << 32) + 3, Integer.MAX_VALUE + 1L,
                Long.MIN_VALUE, Long.MAX_VALUE}) {
            DynamicCustomOp op = DynamicCustomOp.builder("dot_product_attention_v2")
                    .addInputs(tensor(fixture.query, B, 1, QH, HD), tensor(fixture.valueCurrent, B, 1, KVH, HD),
                            tensor(fixture.keyCurrent, B, 1, KVH, HD), empty, empty,
                            tensor(fixture.keyHistory, B, S, KVH, HD), tensor(fixture.valueHistory, B, S, KVH, HD),
                            Nd4j.scalar((long) POS).castTo(DataType.INT64), empty)
                    .addFloatingPointArguments(fixture.scale, 0.0)
                    .addBooleanArguments(false, false, true)
                    .addIntegerArguments(0L, wide)
                    .build();
            assertThrows(RuntimeException.class, () -> Nd4j.exec(op),
                    backend.getClass().getSimpleName() + ": the 64-bit KV quantization format " + wide);

            DotProductAttentionV2 restored = new DotProductAttentionV2();
            restored.addIArgument(0L, wide);
            assertThrows(ArithmeticException.class, restored::configureFromArguments,
                    backend.getClass().getSimpleName() + ": configuring from the 64-bit KV quantization format " + wide);
        }
    }

    /** The Java op carries the format as its second integer argument and leaves INT8 graphs untouched. */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void formatTravelsAsTheSecondIntegerArgument(Nd4jBackend backend) {
        SameDiff sd = SameDiff.create();
        SDVariable query = sd.placeHolder("query", DataType.FLOAT, 1, 1, 2, HD);
        SDVariable key = sd.placeHolder("key", DataType.FLOAT, 1, 1, 1, HD);
        SDVariable value = sd.placeHolder("value", DataType.FLOAT, 1, 1, 1, HD);
        SDVariable keyCache = sd.placeHolder("keyCache", DataType.INT8, 1, S, 1, HD + 4);
        SDVariable valueCache = sd.placeHolder("valueCache", DataType.INT8, 1, S, 1, HD + 4);
        SDVariable position = sd.placeHolder("position", DataType.LONG);
        DotProductAttentionV2 op = new DotProductAttentionV2(sd, query, value, key, null, null, keyCache, valueCache,
                position, null, 1.0, 0.0, false, false);

        assertEquals(KVCacheQuantize.FORMAT_INT8, op.getKvQuantFormat());
        assertEquals(0, op.iArgs().length, "an INT8 op adds no integer argument");
        op.setKvQuantFormat(KVCacheQuantize.FORMAT_INT8);
        assertEquals(0, op.iArgs().length, "naming INT8 on an op that never left it adds none either");

        op.setKvQuantFormat(KVCacheQuantize.FORMAT_FP8_E4M3);
        assertArrayEquals(new long[]{0, KVCacheQuantize.FORMAT_FP8_E4M3}, op.iArgs(),
                "I_ARG(0) is the legacy kvCachePosition slot, I_ARG(1) the format");
        op.setKvQuantFormat(KVCacheQuantize.FORMAT_FP8_E5M2);
        assertArrayEquals(new long[]{0, KVCacheQuantize.FORMAT_FP8_E5M2}, op.iArgs());
        assertEquals(KVCacheQuantize.FORMAT_FP8_E5M2, op.getKvQuantFormat());
        op.setKvQuantFormat(KVCacheQuantize.FORMAT_INT8);
        assertArrayEquals(new long[]{0, KVCacheQuantize.FORMAT_INT8}, op.iArgs(), "an op that left INT8 can return");

        op.setKvQuantFormat(KVCacheQuantize.FORMAT_INT4);
        assertArrayEquals(new long[]{0, KVCacheQuantize.FORMAT_INT4}, op.iArgs(), "INT4 (packed nibbles) is accepted");
        assertEquals(KVCacheQuantize.FORMAT_INT4, op.getKvQuantFormat());
        op.setKvQuantFormat(KVCacheQuantize.FORMAT_INT8);
        assertArrayEquals(new long[]{0, KVCacheQuantize.FORMAT_INT8}, op.iArgs(), "an op that left INT4 can return");

        assertThrows(IllegalArgumentException.class, () -> op.setKvQuantFormat(KVCacheQuantize.FORMAT_INT4 + 1));
        assertThrows(IllegalArgumentException.class, () -> op.setKvQuantFormat(-1));
        assertThrows(IllegalArgumentException.class, () -> op.setKvQuantFormat(7));
        assertEquals(KVCacheQuantize.FORMAT_INT8, op.getKvQuantFormat(), "a rejected format leaves the op as it was");

        DotProductAttentionV2 restored = new DotProductAttentionV2();
        restored.addIArgument(0, KVCacheQuantize.FORMAT_FP8_E4M3);
        restored.configureFromArguments();
        assertEquals(KVCacheQuantize.FORMAT_FP8_E4M3, restored.getKvQuantFormat(),
                "the format is read back from the integer arguments (deserialized graphs)");
        DotProductAttentionV2 restoredInt4 = new DotProductAttentionV2();
        restoredInt4.addIArgument(0, KVCacheQuantize.FORMAT_INT4);
        restoredInt4.configureFromArguments();
        assertEquals(KVCacheQuantize.FORMAT_INT4, restoredInt4.getKvQuantFormat(),
                "an INT4 graph is read back from the integer arguments too");
    }

    // ------------------------------------------------------------------------------------------------------------
    // Multi-row windows: W >= 1 current rows, quantised in place at cachePosition .. cachePosition + W - 1
    // ------------------------------------------------------------------------------------------------------------

    /**
     * A zero query makes every logit 0, so a non-causal window sees all {@code n = cachePosition + W} written rows with
     * weight exactly {@code 1 / n} (n is a power of two), and the output of every query row is the mean of the value
     * rows: the history decoded from the cache and the window rows the writer stored (which for this data decode to
     * exactly the float window rows). Every value element of every row reaches the output through the decode of the
     * format with the scale of its row, in the fused route and in the value-masked route, and the rows the writer
     * stored are those of {@code kv_cache_quantize}.
     */
    @ParameterizedTest
    @MethodSource("backendFormatWindowLayoutAndView")
    public void windowUniformWeightsDecodeEveryRow(Nd4jBackend backend, KvFormat format, int hd, int window,
                                                   boolean rowInline, View view) {
        WindowFixture f = windowUniformFixture(format, hd, window);
        for (int rows : new int[]{S, S / 2}) {
            if (rows < window) {
                continue;
            }
            int cachePos = rows - window;
            for (boolean valueMask : new boolean[]{false, true}) {
                String context = describeWindow(backend, format, hd, window, rowInline, view,
                        "uniform weights, " + rows + " written rows" + (valueMask ? ", value mask" : ""));
                WindowRun run = runWindow(f, cachePos, false, rowInline, view, valueMask, 0.0, false);
                assertWindowUniformResult(context, f, cachePos, run);
            }
        }
    }

    /**
     * Arbitrary data and scales, a Gaussian query per window row: the logits of every query row equal the reference
     * bit for bit (a dot over the row as {@code kv_cache_dequantize} decodes it, INT8's scale folded after the dot as
     * its readers do; the query row's own window row from the float window, every other row of the history and the
     * window from the quantised cache), the softmax weights and output are close, a row past the attended prefix has no
     * weight, and the caches hold exactly the rows {@code kv_cache_quantize} produces for the window and are otherwise
     * unchanged. Causal and non-causal windows, a window that ends the cache, one that leaves an unwritten row after
     * it and one that OVERRUNS the cache by a row (trailing = -1: cachePos + window = S + 1), which the writer refuses
     * whole: no row is written and the refusal names the writer (assertOverrunRefused), the fused route and the
     * value-masked route.
     */
    @ParameterizedTest
    @MethodSource("backendFormatWindowLayoutAndView")
    public void windowLogitsMatchTheDequantizeReferenceBitForBit(Nd4jBackend backend, KvFormat format, int hd,
                                                                 int window, boolean rowInline, View view) {
        WindowFixture f = windowGeneralFixture(format, hd, window);
        for (boolean causal : new boolean[]{true, false}) {
            for (int trailing : new int[]{-1, 0, 1}) {
                for (boolean valueMask : new boolean[]{false, true}) {
                    int cachePos = S - window - trailing;
                    String context = describeWindow(backend, format, hd, window, rowInline, view,
                            "arbitrary data, " + (causal ? "causal" : "non-causal") + ", cache position " + cachePos
                                    + (valueMask ? ", value mask" : ""));
                    if (trailing < 0) {
                        assertOverrunRefused(context, f, cachePos, causal, rowInline, view, valueMask, null);
                        continue;
                    }
                    WindowRun run = runWindow(f, cachePos, causal, rowInline, view, valueMask, 0.0, false);
                    float[] logits = windowLogits(f, cachePos, causal);
                    assertFloatsIdenticalWhereKnown(context + " logits", logits, run.outputs[2]);
                    assertWindowSoftmaxClose(context, f, cachePos, causal, logits, run);
                    assertWindowCaches(context, f, cachePos, run);
                }
            }
        }
    }

    /**
     * The additive attention bias of a window call, on every cache format: a call with a KV cache takes it at input
     * 8, and each visible row's score is {@code (Q.K) * scale + bias} (kv_cache_quantize.cpp:867-870), the logits
     * output holds that score and the softmax runs over it. The bias is {@code [1, 1, W, S]} (a row per query row:
     * query row {@code qi} reads bias row {@code qi}) or {@code [1, 1, 1, S]} (one row shared by all of them), and
     * carries a large negative value on every row past the written prefix, as a caller masks the unwritten cache. The
     * caches must still be exactly what the window writes. The expected logits are the unbiased reference plus the
     * bias, so a reader that dropped the bias, applied it to the wrong query row, or applied it before the scale
     * fails the comparison.
     */
    @ParameterizedTest
    @MethodSource("backendFormatWindowLayoutAndView")
    public void windowLogitsWithAnAdditiveBiasMatchTheReference(Nd4jBackend backend, KvFormat format, int hd,
                                                                int window, boolean rowInline, View view) {
        WindowFixture f = windowGeneralFixture(format, hd, window);
        for (boolean causal : new boolean[]{true, false}) {
            for (int trailing : new int[]{-1, 0, 1}) {
                for (int biasQueryRows : new int[]{window, 1}) {
                    int cachePos = S - window - trailing;
                    int writtenRows = Math.min(cachePos + window, S);
                    float[] bias = new float[biasQueryRows * S];
                    for (int row = 0; row < biasQueryRows; row++) {
                        for (int s = 0; s < S; s++) {
                            bias[row * S + s] = s < writtenRows ? 0.25f * ((row * 7 + s * 3) % 9 - 4) : -1.0e9f;
                        }
                    }
                    String context = describeWindow(backend, format, hd, window, rowInline, view,
                            "arbitrary data, " + (causal ? "causal" : "non-causal") + ", cache position " + cachePos
                                    + ", bias [1, 1, " + biasQueryRows + ", " + S + "]");
                    INDArray biasInput = tensor(bias, 1, 1, biasQueryRows, S);
                    if (trailing < 0) {
                        // The overrunning window is refused whole, the bias notwithstanding.
                        assertOverrunRefused(context, f, cachePos, causal, rowInline, view, false, biasInput);
                        continue;
                    }
                    WindowRun run = runWindow(f, cachePos, causal, rowInline, view, false, 0.0, false, biasInput);
                    float[] logits = windowLogits(f, cachePos, causal, bias, biasQueryRows);
                    assertFloatsIdenticalWhereKnown(context + " logits", logits, run.outputs[2]);
                    assertWindowSoftmaxClose(context, f, cachePos, causal, logits, run);
                    assertWindowCaches(context, f, cachePos, run);
                }
            }
        }
    }

    /**
     * A query of another row count than the window ({@code seqQ != W}; dot_product_attention_v2.cpp requires only that
     * the key and value windows agree) follows native's own-row rule exactly (kv_cache_quantize.cpp:824-827): query row
     * {@code qi} sits at cache row {@code cachePos + qi}, reads its OWN window row from the float window only when
     * {@code qi < W}, and attends the written prefix {@code [0, min(cachePos + W, S))} (capped at its own position
     * + 1 when causal); every other row, the other window rows included, comes from the quantised cache. One query row
     * over a window of W rows and W + 3 query rows over it are both pinned, so a reader that took the own-row
     * substitution for a row with no window row, or read the window rows only up to seqQ, fails.
     */
    @ParameterizedTest
    @MethodSource("backendFormatWindowLayoutAndView")
    public void aQueryOfAnotherRowCountThanTheWindowFollowsTheOwnRowRule(Nd4jBackend backend, KvFormat format, int hd,
                                                                        int window, boolean rowInline, View view) {
        WindowFixture general = windowGeneralFixture(format, hd, window);
        for (int queryRows : new int[]{1, 3, window + 3}) {
            if (queryRows == window) {
                continue;
            }
            WindowFixture f = withQueryRows(general, queryRows);
            for (boolean causal : new boolean[]{true, false}) {
                for (int trailing : new int[]{0, 1}) {
                    int cachePos = S - window - trailing;
                    String context = describeWindow(backend, format, hd, window, rowInline, view,
                            "seqQ " + queryRows + " over a window of " + window + ", "
                                    + (causal ? "causal" : "non-causal") + ", cache position " + cachePos);
                    WindowRun run = runWindow(f, cachePos, causal, rowInline, view, false, 0.0, false);
                    float[] logits = windowLogits(f, cachePos, causal);
                    assertFloatsIdenticalWhereKnown(context + " logits", logits, run.outputs[2]);
                    assertWindowSoftmaxClose(context, f, cachePos, causal, logits, run);
                    assertWindowCaches(context, f, cachePos, run);
                }
            }
        }
    }

    /**
     * A causal window is the chain of the tokens it verifies: the W-row call returns, for every query row, bit for bit
     * what the single-token call of that row returns once the calls of the rows before it have written theirs, and it
     * leaves the caches holding the same bytes. A speculative verify window and the greedy decode of the same tokens
     * therefore read the same quantised cache the same way.
     */
    @ParameterizedTest
    @MethodSource("backendFormatWindowLayoutAndView")
    public void causalWindowEqualsChainedSingleTokenDecode(Nd4jBackend backend, KvFormat format, int hd, int window,
                                                           boolean rowInline, View view) {
        WindowFixture f = windowGeneralFixture(format, hd, window);
        for (int trailing : new int[]{0, 1}) {
            for (boolean valueMask : new boolean[]{false, true}) {
                int cachePos = S - window - trailing;
                String context = describeWindow(backend, format, hd, window, rowInline, view,
                        "causal window against " + window + " chained single-token calls, cache position " + cachePos
                                + (valueMask ? ", value mask" : ""));
                WindowRun windowRun = runWindow(f, cachePos, true, rowInline, view, valueMask, 0.0, false);
                WindowRun chained = runChained(f, cachePos, rowInline, view, valueMask);
                assertFloatsIdentical(context + " attention output", chained.outputs[0], windowRun.outputs[0]);
                assertFloatsIdentical(context + " weights", chained.outputs[1], windowRun.outputs[1]);
                assertFloatsIdenticalWhereKnown(context + " logits",
                        visibleOnly(chained.outputs[2], window, cachePos, true), windowRun.outputs[2]);
                assertSameCaches(context, windowRun, chained);
                // ... and both are what the references say they are, so the equality is not two copies of one error.
                float[] logits = windowLogits(f, cachePos, true);
                assertFloatsIdenticalWhereKnown(context + " logits against the reference", logits, windowRun.outputs[2]);
                assertWindowSoftmaxClose(context, f, cachePos, true, logits, windowRun);
                assertWindowCaches(context, f, cachePos, windowRun);
                assertWindowCaches(context + " (chained)", f, cachePos, chained);
            }
        }
    }

    /**
     * Training dropout runs a window through the masked quantised route too: the weights of the fused call, dropped,
     * then re-summed over the value rows (a query row's own window row from the float window, every other row
     * dequantised in the format of the cache). The logits are the fused reader's bit for bit, a weight is dropped
     * (exactly 0) or the softmax weight scaled by 1 / (1 - p), nothing past a row's attended prefix has weight, and the
     * output is the sum of the returned weights over those value rows.
     */
    @ParameterizedTest
    @MethodSource("backendFormatWindowAndLayout")
    public void windowTrainingDropoutResumsOverTheDecodedRows(Nd4jBackend backend, KvFormat format, int hd, int window,
                                                              boolean rowInline) {
        WindowFixture f = windowGeneralFixture(format, hd, window);
        double dropout = 0.5;
        for (boolean causal : new boolean[]{true, false}) {
            int cachePos = S - window;
            String context = describeWindow(backend, format, hd, window, rowInline, View.CONTIGUOUS,
                    "training dropout, " + (causal ? "causal" : "non-causal"));
            WindowRun run = runWindow(f, cachePos, causal, rowInline, View.CONTIGUOUS, false, dropout, true);
            assertEquals(4, run.outputs.length, context + ": output, weights, logits and keep mask");

            float[] logits = windowLogits(f, cachePos, causal);
            assertFloatsIdenticalWhereKnown(context + " logits", logits, run.outputs[2]);
            float[] weights = run.outputs[1];
            float[] output = run.outputs[0];
            int dropped = 0;
            int attended = 0;
            for (int b = 0; b < B; b++) {
                for (int qHead = 0; qHead < QH; qHead++) {
                    int h = qHead / (QH / KVH);
                    for (int qi = 0; qi < window; qi++) {
                        int visible = visibleRows(cachePos, window, qi, causal);
                        int base = ((b * QH + qHead) * window + qi) * S;
                        double maximum = Double.NEGATIVE_INFINITY;
                        for (int s = 0; s < visible; s++) {
                            maximum = Math.max(maximum, logits[base + s]);
                        }
                        double[] softmax = new double[visible];
                        double sum = 0.0;
                        for (int s = 0; s < visible; s++) {
                            softmax[s] = Math.exp(logits[base + s] - maximum);
                            sum += softmax[s];
                        }
                        for (int s = 0; s < visible; s++) {
                            attended++;
                            if (weights[base + s] == 0.0f) {
                                dropped++;
                            } else {
                                assertEquals(softmax[s] / sum / (1.0 - dropout), weights[base + s], 2.0e-5,
                                        context + ": kept weight of head " + qHead + " batch " + b + " query row " + qi
                                                + " row " + s);
                            }
                        }
                        for (int s = visible; s < S; s++) {
                            assertEquals(0.0f, weights[base + s], 0.0f, context + ": weight of head " + qHead
                                    + " batch " + b + " query row " + qi + " past its attended prefix, row " + s);
                        }
                        for (int d = 0; d < hd; d++) {
                            double expected = 0.0;
                            double magnitude = 0.0;
                            for (int s = 0; s < visible; s++) {
                                double term = weights[base + s]
                                        * (double) windowValueElement(f, cachePos, b, qi, s, h, d);
                                expected += term;
                                magnitude += Math.abs(term);
                            }
                            assertEquals(expected, output[((b * window + qi) * QH + qHead) * hd + d],
                                    2.0e-5 * magnitude + 1.0e-6, context + ": output of head " + qHead + " batch " + b
                                            + " query row " + qi + " column " + d);
                        }
                    }
                }
            }
            // Each attended weight is dropped with probability 1/2: all dropped or all kept is a 2^-(B * QH) event or rarer.
            if (dropped == 0 || dropped == attended) {
                fail(context + ": dropout dropped " + dropped + " of " + attended + " attended weights");
            }
            assertWindowCaches(context, f, cachePos, run);
        }
    }

    // ------------------------------------------------------------------------------------------------------------
    // Expected results
    // ------------------------------------------------------------------------------------------------------------

    private static void assertUniformResult(String context, Fixture f, Run run) {
        float[] expectedOutput = new float[B * QH * f.hd];
        for (int b = 0; b < B; b++) {
            for (int qHead = 0; qHead < QH; qHead++) {
                int h = qHead / (QH / KVH);
                for (int d = 0; d < f.hd; d++) {
                    float sum = 0.0f;
                    double exact = 0.0;
                    for (int s = 0; s < S; s++) {
                        float element = valueElement(f, run.valueBefore, b, s, h, d);
                        sum += element;
                        exact += element;
                    }
                    assertEquals((float) exact, sum, 0.0f, context + ": the values of head " + h + " column " + d
                            + " of batch " + b + " have to sum exactly in FLOAT32 for the comparison to be exact");
                    expectedOutput[(b * QH + qHead) * f.hd + d] = sum * (1.0f / S);
                }
            }
        }
        assertFloatsIdentical(context + " output", expectedOutput, floats(run.outputs[0]));
        assertFloatsIdentical(context + " weights", filled(B * QH * S, 1.0f / S), floats(run.outputs[1]));
        assertFloatsIdentical(context + " logits", filled(B * QH * S, 0.0f), floats(run.outputs[2]));
        assertCachesAfterTheCall(context, f, run);
    }

    private static void assertOneHotResult(String context, Fixture f, Run run) {
        float[] expectedOutput = new float[B * QH * f.hd];
        float[] expectedWeights = new float[B * QH * S];
        for (int b = 0; b < B; b++) {
            for (int qHead = 0; qHead < QH; qHead++) {
                int h = qHead / (QH / KVH);
                int target = targetRow(b, qHead);
                expectedWeights[(b * QH + qHead) * S + target] = 1.0f;
                for (int d = 0; d < f.hd; d++) {
                    expectedOutput[(b * QH + qHead) * f.hd + d] = valueElement(f, run.valueBefore, b, target, h, d);
                }
            }
        }
        assertFloatsIdentical(context + " output", expectedOutput, floats(run.outputs[0]));
        // A weight is exactly 1 or 0; the tolerance only forgives a softmax that clamps its exp argument.
        assertFloatsWithin(context + " weights", expectedWeights, floats(run.outputs[1]), 1.0e-30f);
        assertFloatsIdentical(context + " logits", referenceLogits(f, run.keyBefore), floats(run.outputs[2]));
        assertCachesAfterTheCall(context, f, run);
    }

    /** Weights and output of arbitrary data against a double-precision softmax of the reference logits. */
    private static void assertSoftmaxClose(String context, Fixture f, Run run, float[] logits) {
        float[] actualWeights = floats(run.outputs[1]);
        float[] actualOutput = floats(run.outputs[0]);
        for (int b = 0; b < B; b++) {
            for (int qHead = 0; qHead < QH; qHead++) {
                int h = qHead / (QH / KVH);
                int base = (b * QH + qHead) * S;
                double maximum = Double.NEGATIVE_INFINITY;
                for (int s = 0; s < S; s++) {
                    maximum = Math.max(maximum, logits[base + s]);
                }
                double[] weights = new double[S];
                double sum = 0.0;
                for (int s = 0; s < S; s++) {
                    weights[s] = Math.exp(logits[base + s] - maximum);
                    sum += weights[s];
                }
                for (int s = 0; s < S; s++) {
                    weights[s] /= sum;
                    assertEquals(weights[s], actualWeights[base + s], 1.0e-5,
                            context + ": weight of head " + qHead + " batch " + b + " row " + s);
                }
                for (int d = 0; d < f.hd; d++) {
                    double expected = 0.0;
                    double magnitude = 0.0;
                    for (int s = 0; s < S; s++) {
                        double element = valueElement(f, run.valueBefore, b, s, h, d);
                        expected += weights[s] * element;
                        magnitude += weights[s] * Math.abs(element);
                    }
                    assertEquals(expected, actualOutput[(b * QH + qHead) * f.hd + d], 2.0e-5 * magnitude + 1.0e-6,
                            context + ": output of head " + qHead + " batch " + b + " column " + d);
                }
            }
        }
    }

    /**
     * The logits the readers compute: {@code (Q.K) * scale}, the dot product ascending over the head dimension in
     * FLOAT32. A cache row of an FP8 format is decoded element by element ({@code decode(code) * rowScale}); an INT4
     * row is dotted over the floats {@code kv_cache_dequantize} produces for it (the same per-element product); an
     * INT8 row is dotted as its integer codes and scaled once afterwards. Row {@code POS} is the current window.
     */
    private static float[] referenceLogits(Fixture f, QuantisedCache keys) {
        float[] logits = new float[B * QH * S];
        float scale = (float) f.scale;
        for (int b = 0; b < B; b++) {
            for (int qHead = 0; qHead < QH; qHead++) {
                int h = qHead / (QH / KVH);
                int queryBase = (b * QH + qHead) * f.hd;
                for (int s = 0; s < S; s++) {
                    float dot = 0.0f;
                    if (s == POS) {
                        for (int d = 0; d < f.hd; d++) {
                            dot += f.query[queryBase + d] * f.keyCurrent[(b * KVH + h) * f.hd + d];
                        }
                    } else {
                        int row = (b * S + s) * KVH + h;
                        float rowScale = keys.scales[row];
                        if (keys.dequantized != null) {
                            for (int d = 0; d < f.hd; d++) {
                                dot += f.query[queryBase + d] * keys.dequantized[row * f.hd + d];
                            }
                        } else if (f.format.fp8 != null) {
                            for (int d = 0; d < f.hd; d++) {
                                dot += f.query[queryBase + d] * f.format.dequantize(keys.codes[row * f.hd + d], rowScale);
                            }
                        } else {
                            for (int d = 0; d < f.hd; d++) {
                                dot += f.query[queryBase + d] * f.format.decode(keys.codes[row * f.hd + d]);
                            }
                            dot *= rowScale;
                        }
                    }
                    logits[(b * QH + qHead) * S + s] = dot * scale;
                }
            }
        }
        return logits;
    }

    /** One element of a value row as the output sees it: the cache row decoded with its scale, or the window row. */
    private static float valueElement(Fixture f, QuantisedCache values, int b, int s, int h, int d) {
        if (s == POS) {
            return f.valueCurrent[(b * KVH + h) * f.hd + d];
        }
        int row = (b * S + s) * KVH + h;
        return values.dequantized != null ? values.dequantized[row * f.hd + d]
                : f.format.dequantize(values.codes[row * f.hd + d], values.scales[row]);
    }

    /**
     * The writer: rows below {@code POS} are exactly what they were; row {@code POS} holds the codes and scale of the
     * current K/V row (FP8 rows for any data, INT8 rows for the exact data, where every rounding step is exact). An
     * INT4 row has the bytes and the scale {@code kv_cache_quantize} produces for the current row, for any data (and
     * the Java formula's for the exact data): the writer stores the whole row, the nibbles and the zero fill alike.
     */
    private static void assertCachesAfterTheCall(String context, Fixture f, Run run) {
        assertCacheRows(context + " key cache", f, f.keyCurrent, run.keyBefore,
                parse(run.keyCache, run.keyScales, f.hd));
        assertCacheRows(context + " value cache", f, f.valueCurrent, run.valueBefore,
                parse(run.valueCache, run.valueScales, f.hd));
    }

    private static void assertCacheRows(String context, Fixture f, float[] current, QuantisedCache before,
                                        QuantisedCache after) {
        QuantisedCache quantizedCurrent = f.format.packed ? quantizeCurrent(f, current) : null;
        for (int b = 0; b < B; b++) {
            for (int s = 0; s < S; s++) {
                for (int h = 0; h < KVH; h++) {
                    int row = (b * S + s) * KVH + h;
                    String where = context + " row " + s + " of head " + h + " batch " + b;
                    int[] actualCodes = Arrays.copyOfRange(after.codes, row * f.codeBytes, (row + 1) * f.codeBytes);
                    if (s != POS) {
                        assertArrayEquals(Arrays.copyOfRange(before.codes, row * f.codeBytes, (row + 1) * f.codeBytes),
                                actualCodes, where + " is not written");
                        assertEquals(Float.floatToRawIntBits(before.scales[row]),
                                Float.floatToRawIntBits(after.scales[row]), where + " scale is not written");
                    } else {
                        if (quantizedCurrent != null) {
                            int source = b * KVH + h;
                            assertArrayEquals(Arrays.copyOfRange(quantizedCurrent.codes, source * f.codeBytes,
                                            (source + 1) * f.codeBytes), actualCodes,
                                    where + " holds the bytes kv_cache_quantize produces for the current token");
                            assertEquals(Float.floatToRawIntBits(quantizedCurrent.scales[source]),
                                    Float.floatToRawIntBits(after.scales[row]),
                                    where + " holds the scale kv_cache_quantize produces for the current token");
                        }
                        if (f.format.fp8 != null || f.exactData) {
                            WrittenRow expected = writtenRow(f.format, Arrays.copyOfRange(current,
                                    (b * KVH + h) * f.hd, (b * KVH + h + 1) * f.hd));
                            assertArrayEquals(expected.codes, actualCodes,
                                    where + " holds the codes of the current token");
                            assertEquals(Float.floatToRawIntBits(expected.scale),
                                    Float.floatToRawIntBits(after.scales[row]),
                                    where + " holds the scale of the current token");
                        }
                    }
                }
            }
        }
    }

    /** kv_cache_quantize (separate scales) of the [B, 1, KVH, hd] current rows: the rows the INT4 writer has to store. */
    private static QuantisedCache quantizeCurrent(Fixture f, float[] current) {
        INDArray[] quantized = Nd4j.exec(new KVCacheQuantize(tensor(current, B, 1, KVH, f.hd), f.format.kvFormat));
        return new QuantisedCache(bytes(quantized[0]), floats(quantized[1]));
    }

    /** The row the writer stores for one K/V row of the current token. */
    private static WrittenRow writtenRow(KvFormat format, float[] source) {
        // The code bytes of the row: one per element, or INT4's compact ceil(elements / 2) packed bytes.
        int[] codes = new int[format.packed ? (source.length + 1) / 2 : source.length];
        if (format.fp8 != null) {
            float scale = format.fp8.scaleOf(source, 0, source.length);
            for (int d = 0; d < source.length; d++) {
                codes[d] = format.fp8.encode(source[d] / scale);
            }
            return new WrittenRow(codes, scale);
        }
        if (format.packed) {
            // INT4: scale = absmax / 7 (1 for an all-zero row); an element's code is its value times the inverse of
            // that scale, clamped to [-7, 7] and rounded half to even. Element 2j (low nibble) and 2j + 1 (high
            // nibble, code 0 past the end of an odd row) share byte j, each as code + 8; the row is those bytes only.
            float absoluteMaximum = 0.0f;
            for (float element : source) {
                absoluteMaximum = Math.max(absoluteMaximum, Math.abs(element));
            }
            float scale = absoluteMaximum / 7.0f;
            if (scale == 0.0f) {
                scale = 1.0f;
            }
            float inverse = 1.0f / scale;
            for (int j = 0; j < (source.length + 1) / 2; j++) {
                int even = int4Code(source[2 * j], inverse);
                int odd = 2 * j + 1 < source.length ? int4Code(source[2 * j + 1], inverse) : 0;
                codes[j] = ((even + 8) & 0x0F) | (((odd + 8) & 0x0F) << 4);
            }
            return new WrittenRow(codes, scale);
        }
        float absoluteMaximum = 0.0f;
        for (float element : source) {
            absoluteMaximum = Math.max(absoluteMaximum, Math.abs(element));
        }
        float scale = absoluteMaximum / 127.0f;
        if (scale == 0.0f) {
            scale = 1.0f;
        }
        float inverse = 1.0f / scale;
        for (int d = 0; d < source.length; d++) {
            float scaled = Math.max(-127.0f, Math.min(127.0f, source[d] * inverse));
            codes[d] = ((int) Math.rint(scaled)) & 0xFF;
        }
        return new WrittenRow(codes, scale);
    }

    /** The INT4 code of an element: its value times the inverse scale, clamped to [-7, 7] and rounded half to even. */
    private static int int4Code(float element, float inverse) {
        return (int) Math.rint(Math.max(-7.0f, Math.min(7.0f, element * inverse)));
    }

    // ------------------------------------------------------------------------------------------------------------
    // Fixtures
    // ------------------------------------------------------------------------------------------------------------

    /** Zero query (all logits 0), exact K/V rows of every exponent; the history's row POS is a stale zero row. */
    private static Fixture uniformFixture(KvFormat format, int hd) {
        Random random = new Random(1000L + format.kvFormat);
        float[] keyHistory = new float[B * S * KVH * hd];
        float[] valueHistory = new float[B * S * KVH * hd];
        float[] keyCurrent = new float[B * KVH * hd];
        float[] valueCurrent = new float[B * KVH * hd];
        for (int b = 0; b < B; b++) {
            for (int h = 0; h < KVH; h++) {
                for (int s = 0; s < POS; s++) {
                    fillExactRow(random, format, hd, exponentOf(b, s, h), pivotOf(hd, b, s, h, 0), keyHistory,
                            rowOffset(hd, b, s, h), true);
                    fillExactRow(random, format, hd, exponentOf(b, s + 1, h + 1), pivotOf(hd, b, s + 2, h, 0),
                            valueHistory, rowOffset(hd, b, s, h), true);
                }
                fillExactRow(random, format, hd, exponentOf(b, POS, h), pivotOf(hd, b, POS, h, 0), keyCurrent,
                        currentOffset(hd, b, h), true);
                fillExactRow(random, format, hd, exponentOf(b, POS + 1, h + 1), pivotOf(hd, b, POS + 2, h, 0),
                        valueCurrent, currentOffset(hd, b, h), true);
            }
        }
        return new Fixture(format, hd, new float[B * QH * hd], keyHistory, valueHistory, keyCurrent, valueCurrent,
                1.0, true);
    }

    /**
     * Query head {@code 2h + g} (g = 0 or 1, so the two heads of a KV head differ) has {@code ONE_HOT} in dimension g;
     * the keys of KV head h hold, in dimension g, plus the row's unit in row {@code targetRow} of that query head and
     * minus it in every other row. Values are exact and never zero, so a one-hot weight returns its value row exactly.
     */
    private static Fixture oneHotFixture(KvFormat format, int hd) {
        Random random = new Random(2000L + format.kvFormat);
        float[] keyHistory = new float[B * S * KVH * hd];
        float[] valueHistory = new float[B * S * KVH * hd];
        float[] keyCurrent = new float[B * KVH * hd];
        float[] valueCurrent = new float[B * KVH * hd];
        for (int b = 0; b < B; b++) {
            for (int h = 0; h < KVH; h++) {
                for (int s = 0; s <= POS; s++) {
                    int exponent = exponentOf(b, s, h);
                    float unit = (float) Math.scalb(1.0, exponent);
                    float[] keys = s == POS ? keyCurrent : keyHistory;
                    float[] values = s == POS ? valueCurrent : valueHistory;
                    int offset = s == POS ? currentOffset(hd, b, h) : rowOffset(hd, b, s, h);
                    fillExactRow(random, format, hd, exponent, pivotOf(hd, b, s, h, 2), keys, offset, false);
                    for (int g = 0; g < 2; g++) {
                        keys[offset + g] = (s == targetRow(b, h * 2 + g) ? 1.0f : -1.0f) * unit;
                    }
                    fillExactRow(random, format, hd, exponentOf(b, s + 1, h + 1), pivotOf(hd, b, s + 2, h, 0), values,
                            offset, false);
                }
            }
        }
        float[] query = new float[B * QH * hd];
        for (int b = 0; b < B; b++) {
            for (int qHead = 0; qHead < QH; qHead++) {
                query[(b * QH + qHead) * hd + qHead % 2] = ONE_HOT;
            }
        }
        return new Fixture(format, hd, query, keyHistory, valueHistory, keyCurrent, valueCurrent, 1.0, true);
    }

    /** Gaussian rows of assorted magnitudes (so scales are arbitrary FLOAT32 values), a Gaussian query, 1/sqrt(hd). */
    private static Fixture generalFixture(KvFormat format, int hd) {
        Random random = new Random(3000L + format.kvFormat);
        float[] magnitudes = {0.37f, 1.0f, 3.5f, 0.013f, 12.0f, 0.9f};
        float[] keyHistory = new float[B * S * KVH * hd];
        float[] valueHistory = new float[B * S * KVH * hd];
        float[] keyCurrent = new float[B * KVH * hd];
        float[] valueCurrent = new float[B * KVH * hd];
        for (int b = 0; b < B; b++) {
            for (int h = 0; h < KVH; h++) {
                for (int s = 0; s < POS; s++) {
                    for (int d = 0; d < hd; d++) {
                        keyHistory[rowOffset(hd, b, s, h) + d] = (float) random.nextGaussian()
                                * magnitudes[(b + s + h) % magnitudes.length];
                        valueHistory[rowOffset(hd, b, s, h) + d] = (float) random.nextGaussian()
                                * magnitudes[(b + 2 * s + h + 1) % magnitudes.length];
                    }
                }
                for (int d = 0; d < hd; d++) {
                    keyCurrent[currentOffset(hd, b, h) + d] = (float) random.nextGaussian();
                    valueCurrent[currentOffset(hd, b, h) + d] = (float) random.nextGaussian();
                }
            }
        }
        float[] query = new float[B * QH * hd];
        for (int i = 0; i < query.length; i++) {
            query[i] = (float) random.nextGaussian();
        }
        return new Fixture(format, hd, query, keyHistory, valueHistory, keyCurrent, valueCurrent,
                1.0 / Math.sqrt(hd), false);
    }

    /** The row {@code qHead} of batch {@code b} keys in the one-hot fixture; both window and cache rows occur. */
    private static int targetRow(int b, int qHead) {
        return (3 * b + 5 * qHead + 2) % S;
    }

    /** A row's power-of-two exponent: -1..2, a different one for neighbouring rows. */
    private static int exponentOf(int b, int s, int h) {
        return ((b * 5 + s * 3 + h * 7) % 4) - 1;
    }

    /** The dimension of a row that holds its largest magnitude, never one of the first {@code first} dimensions. */
    private static int pivotOf(int hd, int b, int s, int h, int first) {
        return first + ((b + 2 * s + 3 * h) % (hd - first));
    }

    private static int rowOffset(int hd, int b, int s, int h) {
        return ((b * S + s) * KVH + h) * hd;
    }

    private static int currentOffset(int hd, int b, int h) {
        return (b * KVH + h) * hd;
    }

    /**
     * A row whose quantization is exact: its largest magnitude (at {@code pivot}) is the format's maximum times
     * 2^exponent, so the native scale is exactly 2^exponent, and every other element is a code value of the format
     * times 2^exponent, which quantizes to its code without rounding. The values stay small, so sums of eight rows
     * stay exact in FLOAT32.
     */
    private static void fillExactRow(Random random, KvFormat format, int hd, int exponent, int pivot, float[] target,
                                     int offset, boolean allowZero) {
        float unit = (float) Math.scalb(1.0, exponent);
        for (int d = 0; d < hd; d++) {
            target[offset + d] = format.exactValue(random, allowZero) * unit;
        }
        target[offset + pivot] = (random.nextBoolean() ? -format.codeMax : format.codeMax) * unit;
    }

    // ------------------------------------------------------------------------------------------------------------
    // Execution
    // ------------------------------------------------------------------------------------------------------------

    /** The integer arguments of the op for a format: I_ARG(0) is the legacy kvCachePosition slot, I_ARG(1) the format. */
    private static int[] formatArgument(KvFormat format) {
        return new int[]{0, format.kvFormat};
    }

    /**
     * Quantizes the float history into caches of the layout, hands them to the op as the view (as quantized, as
     * permuted views, or with a strided last dimension), runs one decode step of {@code dot_product_attention_v2} at
     * {@code POS} (which writes the current K/V row into the caches) and returns the outputs together with the caches
     * as the op left them and as it received them. The INT4 row {@code POS} holds garbage when the op receives it.
     *
     * @param integerArguments the integer arguments of the op; null or empty for none
     */
    private static Run run(Fixture f, boolean rowInline, View view, boolean valueMask, int[] integerArguments) {
        return run(f, rowInline, view, valueMask, integerArguments, 0.0, false);
    }

    /**
     * {@link #run(Fixture, boolean, View, boolean, int[])} with a dropout (drop) probability and the training flag of
     * the op: with {@code training} and a probability above 0 the op returns a fourth output, the keep mask.
     */
    private static Run run(Fixture f, boolean rowInline, View view, boolean valueMask, int[] integerArguments,
                           double dropout, boolean training) {
        INDArray[] keyQuantized = quantize(tensor(f.keyHistory, B, S, KVH, f.hd), f.format, rowInline);
        INDArray[] valueQuantized = quantize(tensor(f.valueHistory, B, S, KVH, f.hd), f.format, rowInline);
        QuantisedCache keyBefore = withReference(parse(keyQuantized[0], keyQuantized[1], f.hd), f, f.keyHistory);
        QuantisedCache valueBefore = withReference(parse(valueQuantized[0], valueQuantized[1], f.hd), f,
                f.valueHistory);
        if (f.format.packed) {
            poisonRow(keyQuantized);
            poisonRow(valueQuantized);
        }
        INDArray keyCache = view.codes(keyQuantized[0]);
        INDArray valueCache = view.codes(valueQuantized[0]);
        INDArray keyScales = view.scales(keyQuantized[1]);
        INDArray valueScales = view.scales(valueQuantized[1]);

        INDArray empty = Nd4j.empty(DataType.FLOAT);
        INDArray mask = valueMask ? Nd4j.ones(DataType.FLOAT, B, S) : empty;
        INDArray position = Nd4j.scalar((long) POS).castTo(DataType.INT64);
        INDArray query = tensor(f.query, B, 1, QH, f.hd);
        INDArray keyCurrent = tensor(f.keyCurrent, B, 1, KVH, f.hd);
        INDArray valueCurrent = tensor(f.valueCurrent, B, 1, KVH, f.hd);
        DynamicCustomOp.DynamicCustomOpsBuilder builder = DynamicCustomOp.builder("dot_product_attention_v2");
        if (keyScales != null) {
            builder.addInputs(query, valueCurrent, keyCurrent, empty, mask, keyCache, valueCache, position, empty,
                    keyScales, valueScales);
        } else {
            builder.addInputs(query, valueCurrent, keyCurrent, empty, mask, keyCache, valueCache, position, empty);
        }
        builder.addFloatingPointArguments(f.scale, dropout);
        builder.addBooleanArguments(false, training, true);
        if (integerArguments != null && integerArguments.length > 0) {
            builder.addIntegerArguments(integerArguments);
        }
        INDArray[] outputs = Nd4j.exec(builder.build());
        Nd4j.getExecutioner().commit();
        return new Run(outputs, keyCache, valueCache, keyScales, valueScales, keyBefore, valueBefore);
    }

    /**
     * An INT4 cache with its reference: the floats {@code kv_cache_dequantize} produces for a separate-scale
     * quantization of the same history, which the codes and scales of the layout under test have to equal bit for bit.
     * The other formats are decoded by the Java reference from their codes alone.
     */
    private static QuantisedCache withReference(QuantisedCache layout, Fixture f, float[] history) {
        if (!f.format.packed) {
            return layout;
        }
        INDArray[] separate = Nd4j.exec(new KVCacheQuantize(tensor(history, B, S, KVH, f.hd), f.format.kvFormat));
        QuantisedCache expected = parse(separate[0], separate[1], f.hd);
        assertArrayEquals(expected.codes, layout.codes,
                f.format + " headDim " + f.hd + ": the layout's bytes equal the separate-scale quantization's");
        assertFloatsIdentical(f.format + " headDim " + f.hd + ": the layout's scales equal the separate-scale "
                + "quantization's", expected.scales, layout.scales);
        float[] dequantized = floats(Nd4j.exec(new KVCacheDequantize(separate[0], separate[1],
                f.format.kvFormat, f.hd))[0]);
        return new QuantisedCache(layout.codes, layout.scales, dequantized);
    }

    /**
     * Fills row {@code POS} of an INT4 cache (every byte of the row, the inline scale included, and the entry of a
     * separate scale array) with garbage, so a nibble, a fill byte or a scale the writer does not store is caught. The
     * op never reads that row from the cache: the current K/V window stands in for it.
     */
    private static void poisonRow(INDArray[] quantized) {
        quantized[0].get(NDArrayIndex.all(), NDArrayIndex.point(POS), NDArrayIndex.all(), NDArrayIndex.all())
                .assign(-1);
        if (quantized[1] != null) {
            quantized[1].get(NDArrayIndex.all(), NDArrayIndex.point(POS), NDArrayIndex.all()).assign(Float.NaN);
        }
    }

    /** kv_cache_quantize of [B, S, KVH, hd] floats: {codes, scales}, the scales null for the row-inline layout. */
    private static INDArray[] quantize(INDArray values, KvFormat format, boolean rowInline) {
        if (rowInline) {
            return new INDArray[]{Nd4j.exec(new KVCacheQuantize(values, format.kvFormat, true))[0], null};
        }
        INDArray[] output = Nd4j.exec(new KVCacheQuantize(values, format.kvFormat));
        return new INDArray[]{output[0], output[1]};
    }

    /** A copy of the tensor as a permuted view of a [B, KVH, S, ...] array: the same logical content, other strides. */
    private static INDArray permutedCopy(INDArray logical) {
        long[] shape = logical.shape();
        INDArray view;
        if (shape.length == 4) {
            view = Nd4j.create(logical.dataType(), shape[0], shape[2], shape[1], shape[3]).permute(0, 2, 1, 3);
        } else {
            view = Nd4j.create(logical.dataType(), shape[0], shape[2], shape[1]).permute(0, 2, 1);
        }
        view.assign(logical);
        return view;
    }

    /**
     * A copy of the tensor whose last dimension is strided: a view of a [last, d0, d1, ...] array with the leading
     * dimension moved to the end, so the elements of one row are a whole tensor apart.
     */
    private static INDArray stridedLastDimensionCopy(INDArray logical) {
        long[] shape = logical.shape();
        int rank = shape.length;
        long[] base = new long[rank];
        base[0] = shape[rank - 1];
        System.arraycopy(shape, 0, base, 1, rank - 1);
        long[] moveLastToEnd = new long[rank];
        for (int i = 0; i < rank - 1; i++) {
            moveLastToEnd[i] = i + 1;
        }
        moveLastToEnd[rank - 1] = 0;
        INDArray view = Nd4j.create(logical.dataType(), base).permute(moveLastToEnd);
        view.assign(logical);
        return view;
    }

    // ------------------------------------------------------------------------------------------------------------
    // Multi-row windows: fixtures, execution, references
    // ------------------------------------------------------------------------------------------------------------

    private static String describeWindow(Nd4jBackend backend, KvFormat format, int hd, int window, boolean rowInline,
                                         View view, String what) {
        return describe(backend, format, hd, rowInline, view, "window of " + window + " row(s), " + what);
    }

    /**
     * A zero query (every logit 0), exact K/V rows of every exponent for the history and for the window, so that every
     * quantization step is exact and every sum of up to eight rows is exact in FLOAT32 (the rows past the written
     * prefix are stale rows the call has to ignore).
     */
    private static WindowFixture windowUniformFixture(KvFormat format, int hd, int window) {
        Random random = new Random(4000L + 31L * format.kvFormat + 7L * window + hd);
        float[] keyHistory = new float[B * S * KVH * hd];
        float[] valueHistory = new float[B * S * KVH * hd];
        float[] keyWindow = new float[B * window * KVH * hd];
        float[] valueWindow = new float[B * window * KVH * hd];
        for (int b = 0; b < B; b++) {
            for (int h = 0; h < KVH; h++) {
                for (int s = 0; s < S; s++) {
                    fillExactRow(random, format, hd, exponentOf(b, s, h), pivotOf(hd, b, s, h, 0), keyHistory,
                            rowOffset(hd, b, s, h), true);
                    fillExactRow(random, format, hd, exponentOf(b, s + 1, h + 1), pivotOf(hd, b, s + 2, h, 0),
                            valueHistory, rowOffset(hd, b, s, h), true);
                }
                for (int w = 0; w < window; w++) {
                    int offset = ((b * window + w) * KVH + h) * hd;
                    fillExactRow(random, format, hd, exponentOf(b, S + w, h), pivotOf(hd, b, S + w, h, 0), keyWindow,
                            offset, true);
                    fillExactRow(random, format, hd, exponentOf(b, S + w + 1, h + 1), pivotOf(hd, b, S + w + 2, h, 0),
                            valueWindow, offset, true);
                }
            }
        }
        return new WindowFixture(format, hd, window, new float[B * window * QH * hd], keyHistory, valueHistory,
                keyWindow, valueWindow, 1.0, true);
    }

    /**
     * Gaussian rows of assorted magnitudes for the history and for the window (so every scale is an arbitrary FLOAT32
     * value and the quantization of a window row differs from its float row), a Gaussian query per window row,
     * 1/sqrt(hd).
     */
    private static WindowFixture windowGeneralFixture(KvFormat format, int hd, int window) {
        Random random = new Random(5000L + 101L * format.kvFormat + 13L * window + hd);
        float[] magnitudes = {0.37f, 1.0f, 3.5f, 0.013f, 12.0f, 0.9f};
        float[] keyHistory = new float[B * S * KVH * hd];
        float[] valueHistory = new float[B * S * KVH * hd];
        float[] keyWindow = new float[B * window * KVH * hd];
        float[] valueWindow = new float[B * window * KVH * hd];
        for (int b = 0; b < B; b++) {
            for (int h = 0; h < KVH; h++) {
                for (int s = 0; s < S; s++) {
                    for (int d = 0; d < hd; d++) {
                        keyHistory[rowOffset(hd, b, s, h) + d] = (float) random.nextGaussian()
                                * magnitudes[(b + s + h) % magnitudes.length];
                        valueHistory[rowOffset(hd, b, s, h) + d] = (float) random.nextGaussian()
                                * magnitudes[(b + 2 * s + h + 1) % magnitudes.length];
                    }
                }
                for (int w = 0; w < window; w++) {
                    int offset = ((b * window + w) * KVH + h) * hd;
                    for (int d = 0; d < hd; d++) {
                        keyWindow[offset + d] = (float) random.nextGaussian()
                                * magnitudes[(b + 2 * w + h + 2) % magnitudes.length];
                        valueWindow[offset + d] = (float) random.nextGaussian()
                                * magnitudes[(b + w + 2 * h + 3) % magnitudes.length];
                    }
                }
            }
        }
        float[] query = new float[B * window * QH * hd];
        for (int i = 0; i < query.length; i++) {
            query[i] = (float) random.nextGaussian();
        }
        return new WindowFixture(format, hd, window, query, keyHistory, valueHistory, keyWindow, valueWindow,
                1.0 / Math.sqrt(hd), false);
    }

    /**
     * The same history and window as {@code base} with {@code queryRows} Gaussian query rows per batch (the op takes
     * any seqQ). The key and value windows keep their {@code window} rows: query row qi has a window row of its own
     * only when qi &lt; window.
     */
    private static WindowFixture withQueryRows(WindowFixture base, int queryRows) {
        Random random = new Random(9000L + 101L * base.format.kvFormat + 13L * base.window + base.hd + 7L * queryRows);
        float[] query = new float[B * queryRows * QH * base.hd];
        for (int i = 0; i < query.length; i++) {
            query[i] = (float) random.nextGaussian();
        }
        return new WindowFixture(base.format, base.hd, base.window, queryRows, query, base.keyHistory,
                base.valueHistory, base.keyWindow, base.valueWindow, base.scale, base.exactData);
    }

    /**
     * The reference of {@code [B, seq, KVH, hd]} float rows: {@code kv_cache_quantize} with separate scales, parsed.
     * INT4 rows carry the floats {@code kv_cache_dequantize} produces for them (the reference its readers are
     * compared against); for the other formats {@code kv_cache_dequantize} is checked against the Java decode of the
     * codes, which is the reference the readers of those formats are compared against.
     */
    private static QuantisedCache quantisedReference(KvFormat format, int hd, float[] rows, int seq) {
        INDArray[] separate = Nd4j.exec(new KVCacheQuantize(tensor(rows, B, seq, KVH, hd), format.kvFormat));
        QuantisedCache parsed = parse(separate[0], separate[1], hd);
        float[] dequantized = floats(Nd4j.exec(new KVCacheDequantize(separate[0], separate[1], format.kvFormat, hd))[0]);
        if (format.packed) {
            return new QuantisedCache(parsed.codes, parsed.scales, dequantized);
        }
        float[] decoded = new float[dequantized.length];
        for (int row = 0; row < parsed.scales.length; row++) {
            for (int d = 0; d < hd; d++) {
                decoded[row * hd + d] = format.dequantize(parsed.codes[row * hd + d], parsed.scales[row]);
            }
        }
        assertFloatsIdentical(format + " headDim " + hd + ": kv_cache_dequantize is decode(code) * scale", decoded,
                dequantized);
        return parsed;
    }

    /**
     * The caches of one window call: the float history quantized into the layout and handed over as the view, with
     * every row from {@code cachePos} on (the rows of the window and the unwritten rows after it) filled with garbage:
     * a code byte of -1 and a NaN scale (an inline scale included), so a row the call reads before it has written it,
     * a byte or a scale it leaves out of a row it writes, and a row past the window it touches are all caught.
     */
    private static WindowCaches windowCaches(WindowFixture f, int cachePos, boolean rowInline, View view) {
        INDArray[] keyQuantized = quantize(tensor(f.keyHistory, B, S, KVH, f.hd), f.format, rowInline);
        INDArray[] valueQuantized = quantize(tensor(f.valueHistory, B, S, KVH, f.hd), f.format, rowInline);
        String layout = f.format + " headDim " + f.hd + (rowInline ? " row-inline" : " separate-scale");
        assertSameRows(layout + " key history: the layout holds the bytes and scales of the separate-scale "
                + "quantization", f.keyHistoryQ, parse(keyQuantized[0], keyQuantized[1], f.hd));
        assertSameRows(layout + " value history: the layout holds the bytes and scales of the separate-scale "
                + "quantization", f.valueHistoryQ, parse(valueQuantized[0], valueQuantized[1], f.hd));
        poisonRowsFrom(keyQuantized, cachePos);
        poisonRowsFrom(valueQuantized, cachePos);
        QuantisedCache keyBefore = parse(keyQuantized[0], keyQuantized[1], f.hd);
        QuantisedCache valueBefore = parse(valueQuantized[0], valueQuantized[1], f.hd);
        return new WindowCaches(view.codes(keyQuantized[0]), view.codes(valueQuantized[0]),
                view.scales(keyQuantized[1]), view.scales(valueQuantized[1]), keyBefore, valueBefore, f.hd);
    }

    /** Fills rows {@code firstRow ..} of every batch and head of a quantised cache with garbage (see windowCaches). */
    private static void poisonRowsFrom(INDArray[] quantized, int firstRow) {
        // A window starting at the end of the cache (a refused overrun) leaves no row to poison.
        if (firstRow >= S) return;
        quantized[0].get(NDArrayIndex.all(), NDArrayIndex.interval(firstRow, S), NDArrayIndex.all(),
                NDArrayIndex.all()).assign(-1);
        if (quantized[1] != null) {
            quantized[1].get(NDArrayIndex.all(), NDArrayIndex.interval(firstRow, S), NDArrayIndex.all())
                    .assign(Float.NaN);
        }
    }

    /**
     * A window that overruns the cache by a row (cachePos + window = S + 1) is refused whole: no row of it is written,
     * so both caches keep every code byte and scale bit, and the refusal names the quantised writer of the format. CPU
     * throws at the call; CUDA records the refusal and the next op surfaces it (KvWindowAdmissionTest has the matrix of
     * every writer). The Vulkan device record lands with the compiled-lane statuses.
     */
    private static void assertOverrunRefused(String context, WindowFixture f, int cachePos, boolean causal,
                                             boolean rowInline, View view, boolean valueMask, INDArray bias) {
        // Only a backend that neither refuses at the call (CPU) nor records (CUDA, ZLUDA) returns here: the Vulkan and
        // Level Zero device records land with the compiled-lane statuses (F-b4b), so there is no refusal to assert yet.
        if (!DeviceBackendGate.recordingBackend()) return;
        WindowCaches caches = windowCaches(f, cachePos, rowInline, view);
        String format = f.format.kvFormat == KVCacheQuantize.FORMAT_INT4 ? "INT4"
                : f.format.kvFormat == KVCacheQuantize.FORMAT_INT8 ? "INT8" : "FP8";
        String expected = KvWindowAdmissionTest.expectedRefusal("kvInPlaceWriteQuantisedBSHD (" + format + ")",
                cachePos, S - f.window);
        String surfaced = KvWindowAdmissionTest.refusalMessage(context, Nd4j.getEnvironment().isCPU(),
                () -> execWindow(f, caches, cachePos, 0, f.window, causal, valueMask, 0.0, false, bias));
        assertTrue(surfaced.contains(expected),
                context + ": the overrunning window must be refused naming its writer; expected \"" + expected
                        + "\" in \"" + surfaced + "\"");
        WindowRun after = caches.finish(new float[0][]);
        assertSameRows(context + " refused overrun: key cache untouched", after.keyBefore, after.keyAfter);
        assertSameRows(context + " refused overrun: value cache untouched", after.valueBefore, after.valueAfter);
    }

    /** One window call at {@code cachePos} over fresh caches of the layout and view. */
    private static WindowRun runWindow(WindowFixture f, int cachePos, boolean causal, boolean rowInline, View view,
                                       boolean valueMask, double dropout, boolean training) {
        return runWindow(f, cachePos, causal, rowInline, view, valueMask, dropout, training, null);
    }

    /** {@link #runWindow} with an additive attention bias ({@code null}: none). */
    private static WindowRun runWindow(WindowFixture f, int cachePos, boolean causal, boolean rowInline, View view,
                                       boolean valueMask, double dropout, boolean training, INDArray bias) {
        WindowCaches caches = windowCaches(f, cachePos, rowInline, view);
        float[][] outputs = execWindow(f, caches, cachePos, 0, f.window, causal, valueMask, dropout, training, bias);
        return caches.finish(outputs);
    }

    /**
     * The window as {@code window} single-token calls over one set of caches: call w decodes window row w at cache
     * position {@code cachePos + w}, after the calls of the rows before it have written theirs, and its results are
     * assembled into the layout of the window call's outputs. It is what a greedy decode of the same tokens does.
     */
    private static WindowRun runChained(WindowFixture f, int cachePos, boolean rowInline, View view,
                                        boolean valueMask) {
        WindowCaches caches = windowCaches(f, cachePos, rowInline, view);
        float[] output = new float[B * f.window * QH * f.hd];
        float[] weights = new float[B * QH * f.window * S];
        float[] logits = new float[B * QH * f.window * S];
        for (int w = 0; w < f.window; w++) {
            float[][] step = execWindow(f, caches, cachePos, w, 1, false, valueMask, 0.0, false);
            assertEquals(3, step.length, "a single-token call returns the output, the weights and the logits");
            for (int b = 0; b < B; b++) {
                System.arraycopy(step[0], b * QH * f.hd, output, (b * f.window + w) * QH * f.hd, QH * f.hd);
                for (int qHead = 0; qHead < QH; qHead++) {
                    int source = (b * QH + qHead) * S;
                    int target = ((b * QH + qHead) * f.window + w) * S;
                    System.arraycopy(step[1], source, weights, target, S);
                    System.arraycopy(step[2], source, logits, target, S);
                }
            }
        }
        return caches.finish(new float[][]{output, weights, logits});
    }

    /**
     * One {@code dot_product_attention_v2} call over the window rows {@code firstRow .. firstRow + rows - 1}, at the
     * device-side cache position {@code cachePos + firstRow}, quantizing those rows into the caches in place.
     * Returns the outputs as logical row-major floats: the attention output {@code [B, rows, QH, hd]}, the weights and
     * the logits {@code [B, QH, rows, S]} and, with training dropout, the keep mask.
     */
    private static float[][] execWindow(WindowFixture f, WindowCaches caches, int cachePos, int firstRow, int rows,
                                        boolean causal, boolean valueMask, double dropout, boolean training) {
        return execWindow(f, caches, cachePos, firstRow, rows, causal, valueMask, dropout, training, null);
    }

    /**
     * {@link #execWindow} with an additive attention bias, which a call with a KV cache takes at input 8
     * (dot_product_attention_v2.cpp), broadcast to {@code [B, QH, rows, S]}; {@code null} passes none.
     */
    private static float[][] execWindow(WindowFixture f, WindowCaches caches, int cachePos, int firstRow, int rows,
                                        boolean causal, boolean valueMask, double dropout, boolean training,
                                        INDArray bias) {
        INDArray empty = Nd4j.empty(DataType.FLOAT);
        INDArray biasInput = bias == null ? empty : bias;
        INDArray mask = valueMask ? Nd4j.ones(DataType.FLOAT, B, S) : empty;
        INDArray position = Nd4j.scalar((long) (cachePos + firstRow)).castTo(DataType.INT64);
        // The full-window call (rows == window) carries the fixture's own query rows, which are the window's unless
        // a case pins another count; a single-token call (the chained form) slices its one query row.
        int queryRowsInCall = rows == f.window ? f.queryRows : rows;
        INDArray query = tensor(sliceRows(f.query, QH * f.hd, f.queryRows, firstRow, queryRowsInCall), B,
                queryRowsInCall, QH, f.hd);
        INDArray keyWindow = tensor(sliceRows(f.keyWindow, KVH * f.hd, f.window, firstRow, rows), B, rows, KVH, f.hd);
        INDArray valueWindow = tensor(sliceRows(f.valueWindow, KVH * f.hd, f.window, firstRow, rows), B, rows, KVH,
                f.hd);
        DynamicCustomOp.DynamicCustomOpsBuilder builder = DynamicCustomOp.builder("dot_product_attention_v2");
        if (caches.keyScales != null) {
            builder.addInputs(query, valueWindow, keyWindow, empty, mask, caches.keyCache, caches.valueCache,
                    position, biasInput, caches.keyScales, caches.valueScales);
        } else {
            builder.addInputs(query, valueWindow, keyWindow, empty, mask, caches.keyCache, caches.valueCache,
                    position, biasInput);
        }
        builder.addFloatingPointArguments(f.scale, dropout);
        builder.addBooleanArguments(causal, training, true);
        builder.addIntegerArguments(formatArgument(f.format));
        INDArray[] outputs = Nd4j.exec(builder.build());
        Nd4j.getExecutioner().commit();
        float[][] result = new float[outputs.length][];
        for (int i = 0; i < outputs.length; i++) {
            result[i] = floats(outputs[i]);
        }
        return result;
    }

    /** Rows {@code firstRow .. firstRow + rows - 1} of every batch of a {@code [B][perBatchRows][width]} array. */
    private static float[] sliceRows(float[] source, int width, int perBatchRows, int firstRow, int rows) {
        float[] slice = new float[B * rows * width];
        for (int b = 0; b < B; b++) {
            System.arraycopy(source, (b * perBatchRows + firstRow) * width, slice, b * rows * width, rows * width);
        }
        return slice;
    }

    /**
     * The cache rows query row {@code qi} of a window at {@code cachePos} attends: with the causal mask the rows up to
     * its own, otherwise every row written so far (the history and the whole window). The writer admits only a window
     * that fits the cache (cachePos + window <= S), so the written prefix ends at cachePos + window; the clamp to S
     * mirrors the reader's own (kv_cache_quantize.cpp:806).
     */
    private static int visibleRows(int cachePos, int window, int qi, boolean causal) {
        final int written = Math.min(cachePos + window, S);
        return causal ? Math.min(cachePos + qi + 1, written) : written;
    }

    /**
     * The dot product of query row {@code qi} (batch {@code b}, at {@code queryBase}) with key row {@code s} as the
     * readers form it, ascending over the head dimension in FLOAT32: over the row of the float window when {@code s} is
     * the query row's own row, otherwise over the decode of the quantised cache row (the history, or the window row
     * the call wrote). An FP8 or INT4 row is dotted over its decoded elements, an INT8 row over its integer codes
     * and scaled once afterwards.
     */
    private static float windowKeyDot(WindowFixture f, int cachePos, int b, int qi, int s, int h, int queryBase) {
        float dot = 0.0f;
        // Only a query row that has a window row of its own (qi < window) reads it from the float window.
        if (qi < f.window && s == cachePos + qi) {
            int keyBase = ((b * f.window + qi) * KVH + h) * f.hd;
            for (int d = 0; d < f.hd; d++) {
                dot += f.query[queryBase + d] * f.keyWindow[keyBase + d];
            }
            return dot;
        }
        QuantisedCache keys;
        int row;
        if (s < cachePos) {
            keys = f.keyHistoryQ;
            row = (b * S + s) * KVH + h;
        } else {
            keys = f.keyWindowQ;
            row = (b * f.window + (s - cachePos)) * KVH + h;
        }
        float rowScale = keys.scales[row];
        if (keys.dequantized != null) {
            for (int d = 0; d < f.hd; d++) {
                dot += f.query[queryBase + d] * keys.dequantized[row * f.hd + d];
            }
        } else if (f.format.fp8 != null) {
            for (int d = 0; d < f.hd; d++) {
                dot += f.query[queryBase + d] * f.format.dequantize(keys.codes[row * f.hd + d], rowScale);
            }
        } else {
            for (int d = 0; d < f.hd; d++) {
                dot += f.query[queryBase + d] * f.format.decode(keys.codes[row * f.hd + d]);
            }
            dot *= rowScale;
        }
        return dot;
    }

    /**
     * The logits {@code [B, QH, W, S]} of a window call, {@code (Q.K) * scale}; NaN for the rows past a query row's
     * attended prefix, which the call leaves unspecified (its readers write the mask sentinel there).
     */
    private static float[] windowLogits(WindowFixture f, int cachePos, boolean causal) {
        float[] logits = new float[B * QH * f.queryRows * S];
        Arrays.fill(logits, Float.NaN);
        float scale = (float) f.scale;
        for (int b = 0; b < B; b++) {
            for (int qHead = 0; qHead < QH; qHead++) {
                int h = qHead / (QH / KVH);
                for (int qi = 0; qi < f.queryRows; qi++) {
                    int queryBase = ((b * f.queryRows + qi) * QH + qHead) * f.hd;
                    int visible = visibleRows(cachePos, f.window, qi, causal);
                    for (int s = 0; s < visible; s++) {
                        logits[((b * QH + qHead) * f.queryRows + qi) * S + s] =
                                windowKeyDot(f, cachePos, b, qi, s, h, queryBase) * scale;
                    }
                }
            }
        }
        return logits;
    }

    /**
     * {@link #windowLogits(WindowFixture, int, boolean)} with an additive attention bias: the score of a visible row
     * is {@code (Q.K) * scale + bias} (kv_cache_quantize.cpp:867-870, and the logits output holds that score). The
     * bias is {@code [1, 1, biasQueryRows, S]} row-major: query row {@code qi} reads bias row {@code qi} when the
     * bias has a row per query row and the one shared row when it has one.
     */
    private static float[] windowLogits(WindowFixture f, int cachePos, boolean causal, float[] bias,
                                        int biasQueryRows) {
        float[] logits = windowLogits(f, cachePos, causal);
        for (int b = 0; b < B; b++) {
            for (int qHead = 0; qHead < QH; qHead++) {
                for (int qi = 0; qi < f.queryRows; qi++) {
                    int visible = visibleRows(cachePos, f.window, qi, causal);
                    int base = ((b * QH + qHead) * f.queryRows + qi) * S;
                    int biasBase = (biasQueryRows == 1 ? 0 : qi) * S;
                    for (int s = 0; s < visible; s++) {
                        logits[base + s] = logits[base + s] + bias[biasBase + s];
                    }
                }
            }
        }
        return logits;
    }

    /** One element of the decoded cache row {@code row} (INT4: as {@code kv_cache_dequantize} produced it). */
    private static float decodedElement(WindowFixture f, QuantisedCache rows, int row, int d) {
        return rows.dequantized != null ? rows.dequantized[row * f.hd + d]
                : f.format.dequantize(rows.codes[row * f.hd + d], rows.scales[row]);
    }

    /**
     * One element of the value row {@code s} as query row {@code qi} of batch {@code b} sees it: its own window row
     * from the float window, every other row (the history and the other rows of the window) decoded from the cache.
     */
    private static float windowValueElement(WindowFixture f, int cachePos, int b, int qi, int s, int h, int d) {
        // Only a query row that has a window row of its own (qi < window) reads it from the float window
        // (kv_cache_quantize.cpp:827, ownRow = qi < currentSeq ? currentStart + qi : -1).
        if (qi < f.window && s == cachePos + qi) {
            return f.valueWindow[((b * f.window + qi) * KVH + h) * f.hd + d];
        }
        return s < cachePos ? decodedElement(f, f.valueHistoryQ, (b * S + s) * KVH + h, d)
                : decodedElement(f, f.valueWindowQ, (b * f.window + (s - cachePos)) * KVH + h, d);
    }

    /** The logits of a window call with the entries past every query row's attended prefix unknown (NaN). */
    private static float[] visibleOnly(float[] logits, int window, int cachePos, boolean causal) {
        float[] known = logits.clone();
        for (int b = 0; b < B; b++) {
            for (int qHead = 0; qHead < QH; qHead++) {
                for (int qi = 0; qi < window; qi++) {
                    int base = ((b * QH + qHead) * window + qi) * S;
                    for (int s = visibleRows(cachePos, window, qi, causal); s < S; s++) {
                        known[base + s] = Float.NaN;
                    }
                }
            }
        }
        return known;
    }

    // ------------------------------------------------------------------------------------------------------------
    // Multi-row windows: expected results
    // ------------------------------------------------------------------------------------------------------------

    /**
     * Zero query, non-causal: every query row attends the {@code n = cachePos + W} written rows with weight exactly
     * {@code 1 / n}, so its output is the mean of those value rows (summed exactly, scaled by the exact {@code 1 / n}),
     * the weights past them are 0 and the logits of the written rows are 0.
     */
    private static void assertWindowUniformResult(String context, WindowFixture f, int cachePos, WindowRun run) {
        int rows = cachePos + f.window;
        float[] expectedOutput = new float[B * f.window * QH * f.hd];
        float[] expectedWeights = new float[B * QH * f.window * S];
        float[] expectedLogits = new float[B * QH * f.window * S];
        Arrays.fill(expectedLogits, Float.NaN);
        for (int b = 0; b < B; b++) {
            for (int qHead = 0; qHead < QH; qHead++) {
                int h = qHead / (QH / KVH);
                for (int qi = 0; qi < f.window; qi++) {
                    for (int d = 0; d < f.hd; d++) {
                        float sum = 0.0f;
                        double exact = 0.0;
                        for (int s = 0; s < rows; s++) {
                            float element = windowValueElement(f, cachePos, b, qi, s, h, d);
                            sum += element;
                            exact += element;
                        }
                        assertEquals((float) exact, sum, 0.0f, context + ": the values of head " + h + " column " + d
                                + " of batch " + b + " have to sum exactly in FLOAT32 for the comparison to be exact");
                        expectedOutput[((b * f.window + qi) * QH + qHead) * f.hd + d] = sum * (1.0f / rows);
                    }
                    int base = ((b * QH + qHead) * f.window + qi) * S;
                    for (int s = 0; s < S; s++) {
                        expectedWeights[base + s] = s < rows ? 1.0f / rows : 0.0f;
                        if (s < rows) {
                            expectedLogits[base + s] = 0.0f;
                        }
                    }
                }
            }
        }
        assertFloatsIdentical(context + " output", expectedOutput, run.outputs[0]);
        assertFloatsIdentical(context + " weights", expectedWeights, run.outputs[1]);
        assertFloatsIdenticalWhereKnown(context + " logits", expectedLogits, run.outputs[2]);
        assertWindowCaches(context, f, cachePos, run);
    }

    /**
     * Weights and output of arbitrary data against a double-precision softmax of the reference logits, over each query
     * row's attended prefix; nothing past it has weight.
     */
    private static void assertWindowSoftmaxClose(String context, WindowFixture f, int cachePos, boolean causal,
                                                 float[] logits, WindowRun run) {
        float[] actualWeights = run.outputs[1];
        float[] actualOutput = run.outputs[0];
        for (int b = 0; b < B; b++) {
            for (int qHead = 0; qHead < QH; qHead++) {
                int h = qHead / (QH / KVH);
                for (int qi = 0; qi < f.queryRows; qi++) {
                    int visible = visibleRows(cachePos, f.window, qi, causal);
                    int base = ((b * QH + qHead) * f.queryRows + qi) * S;
                    double maximum = Double.NEGATIVE_INFINITY;
                    for (int s = 0; s < visible; s++) {
                        maximum = Math.max(maximum, logits[base + s]);
                    }
                    double[] weights = new double[visible];
                    double sum = 0.0;
                    for (int s = 0; s < visible; s++) {
                        weights[s] = Math.exp(logits[base + s] - maximum);
                        sum += weights[s];
                    }
                    for (int s = 0; s < visible; s++) {
                        weights[s] /= sum;
                        assertEquals(weights[s], actualWeights[base + s], 1.0e-5,
                                context + ": weight of head " + qHead + " batch " + b + " query row " + qi + " row " + s);
                    }
                    for (int s = visible; s < S; s++) {
                        assertEquals(0.0f, actualWeights[base + s], 0.0f, context + ": weight of head " + qHead
                                + " batch " + b + " query row " + qi + " past its attended prefix, row " + s);
                    }
                    for (int d = 0; d < f.hd; d++) {
                        double expected = 0.0;
                        double magnitude = 0.0;
                        for (int s = 0; s < visible; s++) {
                            double element = windowValueElement(f, cachePos, b, qi, s, h, d);
                            expected += weights[s] * element;
                            magnitude += weights[s] * Math.abs(element);
                        }
                        assertEquals(expected, actualOutput[((b * f.queryRows + qi) * QH + qHead) * f.hd + d],
                                2.0e-5 * magnitude + 1.0e-6, context + ": output of head " + qHead + " batch " + b
                                        + " query row " + qi + " column " + d);
                    }
                }
            }
        }
    }

    /**
     * The writer, for both caches: the rows below {@code cachePos} and past the window are exactly as the call received
     * them (the garbage of the unwritten rows included), and row {@code cachePos + w} holds the code bytes and the
     * scale {@code kv_cache_quantize} produces for window row {@code w} (and the Java formula's, for FP8 rows of any
     * data and for exact data of every format).
     */
    private static void assertWindowCaches(String context, WindowFixture f, int cachePos, WindowRun run) {
        assertWindowCacheRows(context + " key cache", f, f.keyWindow, f.keyWindowQ, cachePos, run.keyBefore,
                run.keyAfter);
        assertWindowCacheRows(context + " value cache", f, f.valueWindow, f.valueWindowQ, cachePos, run.valueBefore,
                run.valueAfter);
    }

    private static void assertWindowCacheRows(String context, WindowFixture f, float[] window,
                                              QuantisedCache quantizedWindow, int cachePos, QuantisedCache before,
                                              QuantisedCache after) {
        int rowBytes = f.codeBytes;
        for (int b = 0; b < B; b++) {
            for (int s = 0; s < S; s++) {
                for (int h = 0; h < KVH; h++) {
                    int row = (b * S + s) * KVH + h;
                    String where = context + " row " + s + " of head " + h + " batch " + b;
                    int[] actualCodes = Arrays.copyOfRange(after.codes, row * rowBytes, (row + 1) * rowBytes);
                    if (s < cachePos || s >= cachePos + f.window) {
                        assertArrayEquals(Arrays.copyOfRange(before.codes, row * rowBytes, (row + 1) * rowBytes),
                                actualCodes, where + " is not written");
                        assertEquals(Float.floatToRawIntBits(before.scales[row]),
                                Float.floatToRawIntBits(after.scales[row]), where + " scale is not written");
                        continue;
                    }
                    int w = s - cachePos;
                    int source = (b * f.window + w) * KVH + h;
                    assertArrayEquals(Arrays.copyOfRange(quantizedWindow.codes, source * rowBytes,
                                    (source + 1) * rowBytes), actualCodes,
                            where + " holds the bytes kv_cache_quantize produces for window row " + w);
                    assertEquals(Float.floatToRawIntBits(quantizedWindow.scales[source]),
                            Float.floatToRawIntBits(after.scales[row]),
                            where + " holds the scale kv_cache_quantize produces for window row " + w);
                    if (f.format.fp8 != null || f.exactData) {
                        WrittenRow expected = writtenRow(f.format,
                                Arrays.copyOfRange(window, source * f.hd, (source + 1) * f.hd));
                        assertArrayEquals(expected.codes, actualCodes, where + " holds the codes of window row " + w);
                        assertEquals(Float.floatToRawIntBits(expected.scale),
                                Float.floatToRawIntBits(after.scales[row]),
                                where + " holds the scale of window row " + w);
                    }
                }
            }
        }
    }

    /** Two runs left the caches holding the same bytes and the same scale bits, garbage rows included. */
    private static void assertSameCaches(String context, WindowRun expected, WindowRun actual) {
        assertSameRows(context + " key cache", expected.keyAfter, actual.keyAfter);
        assertSameRows(context + " value cache", expected.valueAfter, actual.valueAfter);
    }

    /** The same code bytes and the same scale bits (a NaN scale compares by its bits). */
    private static void assertSameRows(String context, QuantisedCache expected, QuantisedCache actual) {
        assertArrayEquals(expected.codes, actual.codes, context + ": code bytes");
        assertEquals(expected.scales.length, actual.scales.length, context + ": number of scales");
        for (int i = 0; i < expected.scales.length; i++) {
            assertEquals(Float.floatToRawIntBits(expected.scales[i]), Float.floatToRawIntBits(actual.scales[i]),
                    context + ": scale of row " + i);
        }
    }

    /** {@link #assertFloatsIdentical} over the entries {@code expected} knows; NaN marks an entry the call leaves open. */
    private static void assertFloatsIdenticalWhereKnown(String context, float[] expected, float[] actual) {
        assertEquals(expected.length, actual.length, context + ": number of values");
        for (int i = 0; i < expected.length; i++) {
            if (Float.isNaN(expected[i])) {
                continue;
            }
            boolean same = expected[i] == 0.0f ? actual[i] == 0.0f
                    : Float.floatToRawIntBits(expected[i]) == Float.floatToRawIntBits(actual[i]);
            if (!same) {
                fail(String.format("%s: element %d expected %s (0x%08X), got %s (0x%08X)", context, i, expected[i],
                        Float.floatToRawIntBits(expected[i]), actual[i], Float.floatToRawIntBits(actual[i])));
            }
        }
    }

    // ------------------------------------------------------------------------------------------------------------
    // Data and helpers
    // ------------------------------------------------------------------------------------------------------------

    private static INDArray tensor(float[] values, long... shape) {
        return Nd4j.createFromArray(values).reshape(shape);
    }

    /**
     * The code bytes (unsigned) and FLOAT32 scale of every [batch, row, head] of a quantised cache
     * ({@code [B, rows, KVH, width]}: the S rows of a cache, or the W rows of a window), row-major. A row's
     * code bytes are its width, less the four scale bytes of a row-inline row: {@code hd} for INT8 and FP8, the compact
     * {@code ceil(hd / 2)} for INT4.
     */
    private static QuantisedCache parse(INDArray codes, INDArray scales, int hd) {
        int width = (int) codes.size(3);
        int[] raw = bytes(codes);
        int rows = raw.length / width;
        int codeBytes = scales == null ? width - 4 : width;
        if (codeBytes != hd && codeBytes != (hd + 1) / 2) {
            fail("a quantised row of " + hd + " elements has " + hd + " or " + (hd + 1) / 2 + " code bytes, the cache has "
                    + codeBytes);
        }
        int[] values = new int[rows * codeBytes];
        float[] rowScales = new float[rows];
        float[] separate = scales == null ? null : floats(scales);
        for (int row = 0; row < rows; row++) {
            System.arraycopy(raw, row * width, values, row * codeBytes, codeBytes);
            if (separate != null) {
                rowScales[row] = separate[row];
            } else {
                int base = row * width + codeBytes;
                rowScales[row] = Float.intBitsToFloat(raw[base] | raw[base + 1] << 8 | raw[base + 2] << 16
                        | raw[base + 3] << 24);
            }
        }
        return new QuantisedCache(values, rowScales);
    }

    /** Row-major logical FLOAT values, whatever the array's dtype, order, strides or offset. */
    private static float[] floats(INDArray array) {
        return array.castTo(DataType.FLOAT).dup('c').data().asFloat();
    }

    /** Row-major logical bytes of an INT8 array, as unsigned values 0..255. */
    private static int[] bytes(INDArray array) {
        int[] values = array.castTo(DataType.INT).dup('c').data().asInt();
        for (int i = 0; i < values.length; i++) {
            values[i] &= 0xFF;
        }
        return values;
    }

    private static float[] filled(int length, float value) {
        float[] values = new float[length];
        Arrays.fill(values, value);
        return values;
    }

    private static String describe(Nd4jBackend backend, KvFormat format, int hd, boolean rowInline, View view,
                                   String what) {
        return backend.getClass().getSimpleName() + " " + format + " headDim " + hd
                + (rowInline ? " row-inline" : " separate-scales") + " " + view + " " + what;
    }

    /** Bit for bit, except that a zero of either sign equals a zero of the other (a sum of zeros has no defined sign). */
    private static void assertFloatsIdentical(String context, float[] expected, float[] actual) {
        assertEquals(expected.length, actual.length, context + ": number of values");
        for (int i = 0; i < expected.length; i++) {
            boolean same = expected[i] == 0.0f ? actual[i] == 0.0f
                    : Float.floatToRawIntBits(expected[i]) == Float.floatToRawIntBits(actual[i]);
            if (!same) {
                fail(String.format("%s: element %d expected %s (0x%08X), got %s (0x%08X)", context, i, expected[i],
                        Float.floatToRawIntBits(expected[i]), actual[i], Float.floatToRawIntBits(actual[i])));
            }
        }
    }

    private static void assertFloatsWithin(String context, float[] expected, float[] actual, float tolerance) {
        assertEquals(expected.length, actual.length, context + ": number of values");
        for (int i = 0; i < expected.length; i++) {
            if (!(Math.abs(expected[i] - actual[i]) <= tolerance)) {
                fail(String.format("%s: element %d expected %s, got %s", context, i, expected[i], actual[i]));
            }
        }
    }

    /** One code format of the quantised KV cache and the Java decode of its codes. */
    static final class KvFormat {
        private static final float[] EXACT_FP8_MAGNITUDES = {0.5f, 0.75f, 1.0f, 1.25f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
                8.0f, 12.0f};

        final String name;
        /** The {@code KVCacheQuantize.FORMAT_*} id, the native {@code KVQuantFormat}. */
        final int kvFormat;
        /** The reference of the FP8 format; null for INT8 and INT4. */
        final Fp8Ref fp8;
        /** The code value of a row's absolute maximum: 127 for INT8, 7 for INT4, the format maximum for FP8. */
        final float codeMax;
        /** Whether two codes share a byte (INT4): the reference is then the output of {@code kv_cache_dequantize}. */
        final boolean packed;

        KvFormat(String name, int kvFormat, Fp8Ref fp8, float codeMax) {
            this.name = name;
            this.kvFormat = kvFormat;
            this.fp8 = fp8;
            this.codeMax = codeMax;
            this.packed = kvFormat == KVCacheQuantize.FORMAT_INT4;
        }

        /** The head dimensions the format is tested at: INT4 at an even and an odd one, the others at HD. */
        int[] headDims() {
            return packed ? INT4_HEAD_DIMS : new int[]{HD};
        }

        /** The value of a code (an unsigned byte), exact in FLOAT32. Not defined for INT4, whose codes share bytes. */
        float decode(int code) {
            if (packed) {
                throw new IllegalStateException("INT4 codes share bytes: the reference reads kv_cache_dequantize");
            }
            return fp8 == null ? (float) (byte) code : (float) fp8.value(code);
        }

        /** {@code decode(code) * scale}, the one FLOAT32 product of the FP8 readers per element. */
        float dequantize(int code, float scale) {
            return decode(code) * scale;
        }

        /** A value every code of the format represents exactly (1.5 is 1.5 times 2^0 in E5M2 too), small enough to sum exactly. */
        float exactValue(Random random, boolean allowZero) {
            if (allowZero && random.nextInt(8) == 0) {
                return 0.0f;
            }
            float magnitude = packed ? 1 + random.nextInt(7)
                    : fp8 == null ? 1 + random.nextInt(100)
                    : EXACT_FP8_MAGNITUDES[random.nextInt(EXACT_FP8_MAGNITUDES.length)];
            return random.nextBoolean() ? magnitude : -magnitude;
        }

        @Override
        public String toString() {
            return name;
        }
    }

    /** One decode step in logical row-major order: float history (row POS stale), current token, query, scale. */
    private static final class Fixture {
        final KvFormat format;
        /** The head dimension: HD, or an odd one for INT4. */
        final int hd;
        /** The code bytes of one row of {@code hd} elements: hd, or INT4's compact ceil(hd / 2). */
        final int codeBytes;
        /** [B][QH][hd] */
        final float[] query;
        /** [B][S][KVH][hd]: what is quantized into the caches before the step. */
        final float[] keyHistory;
        final float[] valueHistory;
        /** [B][KVH][hd]: the token being decoded, the current K/V window. */
        final float[] keyCurrent;
        final float[] valueCurrent;
        final double scale;
        /** Whether every rounding step on the data is exact (see the class comment). */
        final boolean exactData;

        Fixture(KvFormat format, int hd, float[] query, float[] keyHistory, float[] valueHistory, float[] keyCurrent,
                float[] valueCurrent, double scale, boolean exactData) {
            this.format = format;
            this.hd = hd;
            this.codeBytes = (int) KVCacheQuantize.rowCodeBytes(format.kvFormat, hd);
            this.query = query;
            this.keyHistory = keyHistory;
            this.valueHistory = valueHistory;
            this.keyCurrent = keyCurrent;
            this.valueCurrent = valueCurrent;
            this.scale = scale;
            this.exactData = exactData;
        }
    }

    /**
     * The code bytes of every row (hd per row; for INT4 the compact ceil(hd / 2) nibble bytes) and one FLOAT32 scale
     * per row of a quantised cache, in logical order [B][S][KVH].
     */
    private static final class QuantisedCache {
        final int[] codes;
        final float[] scales;
        /** The floats {@code kv_cache_dequantize} produces for every element, [B][S][KVH][hd]; INT4 only, else null. */
        final float[] dequantized;

        QuantisedCache(int[] codes, float[] scales) {
            this(codes, scales, null);
        }

        QuantisedCache(int[] codes, float[] scales, float[] dequantized) {
            this.codes = codes;
            this.scales = scales;
            this.dequantized = dequantized;
        }
    }

    /** How the quantised caches are handed to the op. */
    enum View {
        /** The tensors as kv_cache_quantize wrote them. */
        CONTIGUOUS("contiguous"),
        /** Permuted views of a [B, KVH, S, ...] array: the same content, other strides, a unit last-dimension stride. */
        PERMUTED("permuted"),
        /**
         * Code caches with a strided last dimension, so the byte of a code is reached through the stride (a row-inline
         * row has a unit stride, so this is for separate scales only, and for INT4, whose nibble pairs are addressed
         * through it).
         */
        STRIDED_LAST_DIMENSION("strided last dimension");

        private final String label;

        View(String label) {
            this.label = label;
        }

        boolean supports(KvFormat format, boolean rowInline) {
            return this != STRIDED_LAST_DIMENSION || (format.packed && !rowInline);
        }

        INDArray codes(INDArray quantized) {
            switch (this) {
                case PERMUTED:
                    return permutedCopy(quantized);
                case STRIDED_LAST_DIMENSION:
                    return stridedLastDimensionCopy(quantized);
                default:
                    return quantized;
            }
        }

        INDArray scales(INDArray quantizedScales) {
            return quantizedScales != null && this == PERMUTED ? permutedCopy(quantizedScales) : quantizedScales;
        }

        @Override
        public String toString() {
            return label;
        }
    }

    private static final class WrittenRow {
        final int[] codes;
        final float scale;

        WrittenRow(int[] codes, float scale) {
            this.codes = codes;
            this.scale = scale;
        }
    }

    /** The result of one step: outputs [attention output, weights, logits] and the caches before and after it. */
    private static final class Run {
        final INDArray[] outputs;
        /** The caches as handed to the op, which wrote the current row into them. */
        final INDArray keyCache;
        final INDArray valueCache;
        final INDArray keyScales;
        final INDArray valueScales;
        /** The caches as quantized from the history, before the step. */
        final QuantisedCache keyBefore;
        final QuantisedCache valueBefore;

        Run(INDArray[] outputs, INDArray keyCache, INDArray valueCache, INDArray keyScales, INDArray valueScales,
            QuantisedCache keyBefore, QuantisedCache valueBefore) {
            this.outputs = outputs;
            this.keyCache = keyCache;
            this.valueCache = valueCache;
            this.keyScales = keyScales;
            this.valueScales = valueScales;
            this.keyBefore = keyBefore;
            this.valueBefore = valueBefore;
        }
    }

    /**
     * One multi-row call in logical row-major order: the float history (rows from the cache position on are stale
     * rows the call must not read), the window of {@code window} current K/V rows, a query row per window row and the
     * quantised references of the history and of the window ({@code kv_cache_quantize} of each, which is what the
     * cache holds for the history and what the writer has to store for the window).
     */
    private static final class WindowFixture {
        final KvFormat format;
        final int hd;
        /** The code bytes of one row of {@code hd} elements: hd, or INT4's compact ceil(hd / 2). */
        final int codeBytes;
        final int window;
        /**
         * The query rows of the call: the window's own row count unless a case pins another (the op accepts any
         * seqQ: dot_product_attention_v2.cpp requires only that the key and value windows agree). Query row qi has a
         * window row of its own only when qi &lt; window.
         */
        final int queryRows;
        /** [B][queryRows][QH][hd] */
        final float[] query;
        /** [B][S][KVH][hd] */
        final float[] keyHistory;
        final float[] valueHistory;
        /** [B][window][KVH][hd]: the current K/V rows. */
        final float[] keyWindow;
        final float[] valueWindow;
        final double scale;
        /** Whether every rounding step on the data is exact (see the class comment). */
        final boolean exactData;
        /** kv_cache_quantize of the history ([B][S][KVH] rows) and of the window ([B][window][KVH] rows). */
        final QuantisedCache keyHistoryQ;
        final QuantisedCache valueHistoryQ;
        final QuantisedCache keyWindowQ;
        final QuantisedCache valueWindowQ;

        WindowFixture(KvFormat format, int hd, int window, float[] query, float[] keyHistory, float[] valueHistory,
                      float[] keyWindow, float[] valueWindow, double scale, boolean exactData) {
            this(format, hd, window, window, query, keyHistory, valueHistory, keyWindow, valueWindow, scale,
                    exactData);
        }

        WindowFixture(KvFormat format, int hd, int window, int queryRows, float[] query, float[] keyHistory,
                      float[] valueHistory, float[] keyWindow, float[] valueWindow, double scale,
                      boolean exactData) {
            this.format = format;
            this.hd = hd;
            this.codeBytes = (int) KVCacheQuantize.rowCodeBytes(format.kvFormat, hd);
            this.window = window;
            this.queryRows = queryRows;
            this.query = query;
            this.keyHistory = keyHistory;
            this.valueHistory = valueHistory;
            this.keyWindow = keyWindow;
            this.valueWindow = valueWindow;
            this.scale = scale;
            this.exactData = exactData;
            this.keyHistoryQ = quantisedReference(format, hd, keyHistory, S);
            this.valueHistoryQ = quantisedReference(format, hd, valueHistory, S);
            this.keyWindowQ = quantisedReference(format, hd, keyWindow, window);
            this.valueWindowQ = quantisedReference(format, hd, valueWindow, window);
        }
    }

    /** The caches of one window call as the op receives them (views of the layout under test) and as parsed then. */
    private static final class WindowCaches {
        final INDArray keyCache;
        final INDArray valueCache;
        final INDArray keyScales;
        final INDArray valueScales;
        /** Parsed before the call: the history below the cache position, garbage from it on. */
        final QuantisedCache keyBefore;
        final QuantisedCache valueBefore;
        final int hd;

        WindowCaches(INDArray keyCache, INDArray valueCache, INDArray keyScales, INDArray valueScales,
                     QuantisedCache keyBefore, QuantisedCache valueBefore, int hd) {
            this.keyCache = keyCache;
            this.valueCache = valueCache;
            this.keyScales = keyScales;
            this.valueScales = valueScales;
            this.keyBefore = keyBefore;
            this.valueBefore = valueBefore;
            this.hd = hd;
        }

        /** The result of the calls made over these caches: the outputs and the caches as the calls left them. */
        WindowRun finish(float[][] outputs) {
            return new WindowRun(outputs, keyBefore, valueBefore, parse(keyCache, keyScales, hd),
                    parse(valueCache, valueScales, hd));
        }
    }

    /** The outputs of a window call (or of the chain of single-token calls) and the caches before and after it. */
    private static final class WindowRun {
        /** Logical row-major floats: attention output, weights, logits (and the keep mask under dropout). */
        final float[][] outputs;
        final QuantisedCache keyBefore;
        final QuantisedCache valueBefore;
        final QuantisedCache keyAfter;
        final QuantisedCache valueAfter;

        WindowRun(float[][] outputs, QuantisedCache keyBefore, QuantisedCache valueBefore, QuantisedCache keyAfter,
                  QuantisedCache valueAfter) {
            this.outputs = outputs;
            this.keyBefore = keyBefore;
            this.valueBefore = valueBefore;
            this.keyAfter = keyAfter;
            this.valueAfter = valueAfter;
        }
    }
}
