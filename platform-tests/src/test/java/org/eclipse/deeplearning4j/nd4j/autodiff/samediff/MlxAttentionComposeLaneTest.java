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
package org.eclipse.deeplearning4j.nd4j.autodiff.samediff;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.function.Function;
import java.util.function.Supplier;
import java.util.stream.Stream;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Named;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.diagnostics.DspDiagnostics;
import org.nd4j.autodiff.samediff.execution.DspHandle;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.indexing.NDArrayIndex;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assertions.fail;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * Attention on a whole-tensor lane is composed centrally from the lane's own primitives
 * (AttentionWholeTemplates.h's {@code attention_whole}, reached through AttentionStageHooks.h's
 * {@code admitFamilyStage}/{@code emitFamilyStage}), driven by the one AttentionContract -- never a vendor fused
 * scaled-dot-product-attention mapping. This holds the seven attention rows (the six that share the one
 * AttentionContract, and the projected {@code multi_head_dot_product_attention}) to that: each is run through the MLX
 * KernelExpr lane on its CPU-class profile (forced {@code GraphExecutionMode.MLX}, so a call the lane refuses fails
 * closed with its own named refusal instead of passing through a native fallback) and compared with native's fused
 * host kernel run eagerly with helpers off.
 *
 * <p>The contract is ADR-0141's: the two results agree except where the two sides legitimately differ -- the
 * summation order of the two contractions ({@code QK^T}, {@code PV}) and of the softmax's own sum, and the
 * evaluation of {@code exp} when the lane evaluates it with the target's own library. Both are stated once, centrally:
 * the contractions by {@link MatmulContractionBound#attentionBound} (built over {@link
 * MatmulContractionBound#boundFromMagnitude}) and the {@code exp} by the lane's declared {@link TranscendentalUlp}
 * share ({@code CONTRACT_ROW_VENDOR_ULP}); no epsilon is stated here. A present KV buffer's {@code present_key} /
 * {@code present_value} outputs are pure data movement and are compared bit for bit.
 *
 * <p>Covered: causal and non-causal, grouped-query (and multi-query) heads, an additive logits bias (also one wider
 * than the key extent, of which only the leading key columns apply), a sliding window, an independent value width, an
 * automatic scale, key extents that are not powers of two (3, 5, 6, 7, 9, 10, 11, 13: a lane that folds a key axis in
 * halves has to pad them), and the KV-cache shapes a whole-tensor lane can hold -- decode ({@code seqQ == 1} against a
 * long key extent, and against a split past/current buffer) and prefill. Two rows reach past the shared contract:
 * <ul>
 *   <li>{@code multi_head_dot_product_attention} reads raw channel-first operands through the per-head projections
 *       Wq / Wk / Wv and the output projection Wo, each a CONTRACT in native's own order and storage type, around
 *       the channel-first attention. Its operands are dyadic (multiples of 1/8, weights of 1/16), so each input
 *       projection is exact in every dtype and every summation order: the projected Q/K/V are the same bits on both
 *       sides, the attention is held to {@link MatmulContractionBound#attentionBound} over them, and only the Wo
 *       contraction adds a bound of its own ({@code outputProjectionBound}).</li>
 *   <li>{@code dot_product_attention_v2}'s in-place KV cache write ({@code kvInPlaceWrite}) writes an input operand.
 *       The lane writes it through the framework's own written-input mechanism (the lane's {@code storeInputTensor}
 *       and {@code loadOutputTensor}), not through a tensor op of its own. Every run starts from a private copy of
 *       the call's initial caches, restored before each call, so what is left behind is the write of the call the
 *       lane itself executed; it is held bit for bit to what the call's contract says the cache holds: the rows
 *       below the position untouched, the window rows at the position exact, the rows past the window as they were.</li>
 * </ul>
 *
 * <p>The MLX lane's CONTRACT is FLOAT32 on every MLX device (HALF and BFLOAT16 contract through widening) and DOUBLE
 * on MLX's CPU backend only (cblas_dgemm; a GPU backend holds DOUBLE as its soft binary64 pattern): a dtype whose
 * census cell is not an admission is skipped here and held by the census instead.
 */
@Tag("dsp")
class MlxAttentionComposeLaneTest {

    private static final LaneUnderTest LANE = LaneUnderTest.MLX;
    private static final int BATCH = 2;
    private static final DataType[] DTYPES = {DataType.FLOAT, DataType.HALF, DataType.BFLOAT16};
    /** An additive bias on a key the call must not read: -2^13 is exact in every dtype here, and its softmax weight
     *  is exactly zero (the exponential underflows) on both sides. */
    private static final double CACHE_MASK = -8192.0;

    private boolean previousHelpers;
    private boolean previousDsp;

    @BeforeEach
    void setUp() {
        previousHelpers = Nd4j.getEnvironment().helpersAllowed();
        previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        Nd4j.getEnvironment().allowHelpers(false);
    }

    @AfterEach
    void tearDown() {
        Nd4j.getEnvironment().allowHelpers(previousHelpers);
        InferenceSession.setDynamicShapePlanEnabled(previousDsp);
    }

    // ---- the cases ---------------------------------------------------------------------------------------

    /** One attention call: its graph, its feeds and the per-element bound of its primary output. */
    private static final class Call {
        final String row;
        final DataType dtype;
        final String label;
        final Map<String, INDArray> feeds = new LinkedHashMap<>();
        /**
         * The feeds the call writes in place (a KV cache), each with the content the call's contract says it holds
         * once the call has run. {@link #feeds} holds their content before the call and is never itself a run's
         * operand ({@link #runFeeds}).
         */
        final Map<String, INDArray> writtenFeeds = new LinkedHashMap<>();
        /** Builds the call into a fresh graph and returns its output names, primary output first. */
        Function<SameDiff, String[]> graph;
        /** Output 0's per-element bound, in output 0's own layout. Every other output is compared bit for bit. */
        Supplier<INDArray> bound;

        Call(String row, DataType dtype, String label) {
            this.row = row;
            this.dtype = dtype;
            this.label = label;
        }

        String context() {
            return LANE + "/" + row + "/" + label + "/" + dtype;
        }

        /** One run's feeds: the call's own, except that every feed the call writes in place is a private copy. */
        Map<String, INDArray> runFeeds() {
            final Map<String, INDArray> run = new LinkedHashMap<>(feeds);
            for (String name : writtenFeeds.keySet()) run.put(name, feeds.get(name).dup('c'));
            return run;
        }

        /** Puts every in-place written feed of {@code run} back to its content before the call. */
        void restore(Map<String, INDArray> run) {
            for (String name : writtenFeeds.keySet()) run.get(name).assign(feeds.get(name));
        }
    }

    /** One execution: its outputs (primary first) and the content every in-place written feed was left with. */
    private static final class Run {
        final List<INDArray> outputs = new ArrayList<>();
        final Map<String, INDArray> written = new LinkedHashMap<>();

        static Run of(Call call, String[] names, Map<String, INDArray> outputs, Map<String, INDArray> feeds) {
            final Run run = new Run();
            for (String name : names) run.outputs.add(outputs.get(name).dup('c'));
            for (String name : call.writtenFeeds.keySet()) run.written.put(name, feeds.get(name).dup('c'));
            return run;
        }
    }

    private interface Spec {
        Call build(DataType dtype);
    }

    private static Arguments argumentsOf(String row, String label, Spec spec, DataType dtype) {
        return Arguments.of(Named.of(row + "/" + label, spec), dtype);
    }

    private static Spec bshdSpec(String row, String label, int heads, int kvHeads, int rows, int keys, int dim,
                                 int valueDim, boolean causal, double scale) {
        return dtype -> bshdCall(row, dtype, label, heads, kvHeads, rows, keys, dim, valueDim, causal, scale, 0);
    }

    /** flash_attention and grouped_query_attention: causal and not, grouped and multi-query heads, decode, an
     *  independent value width, an automatic scale. */
    static Stream<Arguments> flashAndGroupedQueryCases() {
        final List<Arguments> cases = new ArrayList<>();
        for (String row : Arrays.asList("flash_attention", "grouped_query_attention")) {
            for (DataType dtype : DTYPES) {
                cases.add(argumentsOf(row, "mha-prefill-causal",
                        bshdSpec(row, "mha-prefill-causal", 2, 2, 5, 5, 8, 8, true, 0.5), dtype));
                cases.add(argumentsOf(row, "gqa-prefill-causal",
                        bshdSpec(row, "gqa-prefill-causal", 4, 2, 5, 5, 8, 8, true, 0.5), dtype));
                cases.add(argumentsOf(row, "gqa-cross-noncausal-valueDim",
                        bshdSpec(row, "gqa-cross-noncausal-valueDim", 4, 2, 3, 6, 8, 4, false, 0.5), dtype));
                cases.add(argumentsOf(row, "mqa-decode-seqQ1",
                        bshdSpec(row, "mqa-decode-seqQ1", 4, 1, 1, 6, 8, 8, true, 0.5), dtype));
                cases.add(argumentsOf(row, "gqa-decode-seqQ1-autoscale",
                        bshdSpec(row, "gqa-decode-seqQ1-autoscale", 4, 2, 1, 7, 8, 8, true, 0.0), dtype));
                // Key extents that are not powers of two: a fold that halves the key axis pads each of them.
                cases.add(argumentsOf(row, "mha-prefill-causal-keys9",
                        bshdSpec(row, "mha-prefill-causal-keys9", 2, 2, 9, 9, 8, 8, true, 0.5), dtype));
                cases.add(argumentsOf(row, "gqa-cross-noncausal-keys11-valueDim",
                        bshdSpec(row, "gqa-cross-noncausal-keys11-valueDim", 4, 2, 3, 11, 8, 4, false, 0.5), dtype));
                cases.add(argumentsOf(row, "gqa-cross-noncausal-keys3",
                        bshdSpec(row, "gqa-cross-noncausal-keys3", 4, 2, 2, 3, 8, 8, false, 0.5), dtype));
                cases.add(argumentsOf(row, "mqa-decode-seqQ1-keys13",
                        bshdSpec(row, "mqa-decode-seqQ1-keys13", 4, 1, 1, 13, 8, 8, true, 0.5), dtype));
            }
        }
        return cases.stream();
    }

    @ParameterizedTest(name = "{0}/{1}")
    @MethodSource("flashAndGroupedQueryCases")
    void flashAndGroupedQueryAttentionMatchNative(Spec spec, DataType dtype) {
        assertMatchesNative(spec.build(dtype));
    }

    /** sliding_window_attention: a window over a prefill, grouped heads, and a decode row against the window. */
    static Stream<Arguments> slidingWindowCases() {
        final List<Arguments> cases = new ArrayList<>();
        final String row = "sliding_window_attention";
        for (DataType dtype : DTYPES) {
            cases.add(argumentsOf(row, "window3-prefill", dtype2 -> bshdCall(row, dtype2, "window3-prefill", 2, 2, 6, 6,
                    8, 8, true, 0.5, 3), dtype));
            cases.add(argumentsOf(row, "window3-gqa-prefill", dtype2 -> bshdCall(row, dtype2, "window3-gqa-prefill", 4, 2,
                    6, 6, 8, 8, true, 0.5, 3), dtype));
            cases.add(argumentsOf(row, "window4-decode-seqQ1", dtype2 -> bshdCall(row, dtype2, "window4-decode-seqQ1", 4, 2,
                    1, 6, 8, 8, true, 0.5, 4), dtype));
            // Key extents that are not powers of two.
            cases.add(argumentsOf(row, "window5-prefill-keys9", dtype2 -> bshdCall(row, dtype2, "window5-prefill-keys9", 2,
                    2, 9, 9, 8, 8, true, 0.5, 5), dtype));
            cases.add(argumentsOf(row, "window4-gqa-decode-keys11", dtype2 -> bshdCall(row, dtype2,
                    "window4-gqa-decode-keys11", 4, 2, 1, 11, 8, 8, true, 0.5, 4), dtype));
        }
        return cases.stream();
    }

    @ParameterizedTest(name = "{0}/{1}")
    @MethodSource("slidingWindowCases")
    void slidingWindowAttentionMatchesNative(Spec spec, DataType dtype) {
        assertMatchesNative(spec.build(dtype));
    }

    /** dot_product_attention_v2: causal, grouped heads, an additive logits bias, and a decode row. */
    static Stream<Arguments> dotProductAttentionV2Cases() {
        final List<Arguments> cases = new ArrayList<>();
        final String row = "dot_product_attention_v2";
        for (DataType dtype : DTYPES) {
            cases.add(argumentsOf(row, "causal-prefill",
                    d -> v2Call(d, "causal-prefill", 2, 2, 5, 5, 8, 8, true, false), dtype));
            cases.add(argumentsOf(row, "gqa-causal",
                    d -> v2Call(d, "gqa-causal", 4, 2, 5, 5, 8, 8, true, false), dtype));
            cases.add(argumentsOf(row, "noncausal-bias",
                    d -> v2Call(d, "noncausal-bias", 2, 2, 3, 5, 8, 8, false, true), dtype));
            cases.add(argumentsOf(row, "gqa-causal-bias",
                    d -> v2Call(d, "gqa-causal-bias", 4, 2, 5, 5, 8, 8, true, true), dtype));
            cases.add(argumentsOf(row, "decode-seqQ1",
                    d -> v2Call(d, "decode-seqQ1", 4, 2, 1, 6, 8, 8, true, false), dtype));
            cases.add(argumentsOf(row, "decode-seqQ1-bias",
                    d -> v2Call(d, "decode-seqQ1-bias", 4, 2, 1, 6, 8, 4, false, true), dtype));
            // Key extents that are not powers of two.
            cases.add(argumentsOf(row, "gqa-causal-keys9",
                    d -> v2Call(d, "gqa-causal-keys9", 4, 2, 9, 9, 8, 8, true, false), dtype));
            cases.add(argumentsOf(row, "noncausal-bias-keys11",
                    d -> v2Call(d, "noncausal-bias-keys11", 2, 2, 3, 11, 8, 8, false, true), dtype));
            cases.add(argumentsOf(row, "decode-seqQ1-bias-keys13",
                    d -> v2Call(d, "decode-seqQ1-bias-keys13", 4, 2, 1, 13, 8, 4, false, true), dtype));
        }
        return cases.stream();
    }

    @ParameterizedTest(name = "{0}/{1}")
    @MethodSource("dotProductAttentionV2Cases")
    void dotProductAttentionV2MatchesNative(Spec spec, DataType dtype) {
        assertMatchesNative(spec.build(dtype));
    }

    /** dot_product_attention: the channel-first [B, (H,) features, timesteps] layout, rank 3 and rank 4. */
    static Stream<Arguments> dotProductAttentionCases() {
        final List<Arguments> cases = new ArrayList<>();
        final String row = "dot_product_attention";
        for (DataType dtype : DTYPES) {
            cases.add(argumentsOf(row, "rank3", d -> legacyCall(d, "rank3", 3, 5), dtype));
            cases.add(argumentsOf(row, "rank4", d -> legacyCall(d, "rank4", 4, 5), dtype));
            // Key extents that are not powers of two.
            cases.add(argumentsOf(row, "rank3-keys9", d -> legacyCall(d, "rank3-keys9", 3, 9), dtype));
            cases.add(argumentsOf(row, "rank4-keys7", d -> legacyCall(d, "rank4-keys7", 4, 7), dtype));
        }
        return cases.stream();
    }

    @ParameterizedTest(name = "{0}/{1}")
    @MethodSource("dotProductAttentionCases")
    void dotProductAttentionMatchesNative(Spec spec, DataType dtype) {
        assertMatchesNative(spec.build(dtype));
    }

    /** onnx_multi_head_attention: prefill, and decode against a split past/current KV buffer (the present K/V
     *  outputs are the concatenation, compared bit for bit). */
    static Stream<Arguments> onnxMultiHeadAttentionCases() {
        final List<Arguments> cases = new ArrayList<>();
        final String row = "onnx_multi_head_attention";
        for (DataType dtype : DTYPES) {
            cases.add(argumentsOf(row, "prefill-causal",
                    d -> onnxCall(d, "prefill-causal", 4, 4, 5, 5, 0, 4, 4, true), dtype));
            cases.add(argumentsOf(row, "prefill-noncausal-gqa",
                    d -> onnxCall(d, "prefill-noncausal-gqa", 4, 2, 3, 5, 0, 4, 4, false), dtype));
            cases.add(argumentsOf(row, "decode-seqQ1-past5",
                    d -> onnxCall(d, "decode-seqQ1-past5", 4, 2, 1, 1, 5, 4, 4, true), dtype));
            cases.add(argumentsOf(row, "chunk-seqQ2-past3-valueDim",
                    d -> onnxCall(d, "chunk-seqQ2-past3-valueDim", 4, 2, 2, 2, 3, 4, 2, true), dtype));
            // Key extents that are not powers of two (9, and 6 + 1 and 7 + 3 against a past buffer).
            cases.add(argumentsOf(row, "prefill-noncausal-keys9",
                    d -> onnxCall(d, "prefill-noncausal-keys9", 4, 2, 3, 9, 0, 4, 4, false), dtype));
            cases.add(argumentsOf(row, "decode-seqQ1-past6",
                    d -> onnxCall(d, "decode-seqQ1-past6", 4, 2, 1, 1, 6, 4, 4, true), dtype));
            cases.add(argumentsOf(row, "chunk-seqQ3-past7-keys10",
                    d -> onnxCall(d, "chunk-seqQ3-past7-keys10", 4, 2, 3, 3, 7, 4, 4, true), dtype));
        }
        return cases.stream();
    }

    @ParameterizedTest(name = "{0}/{1}")
    @MethodSource("onnxMultiHeadAttentionCases")
    void onnxMultiHeadAttentionMatchesNative(Spec spec, DataType dtype) {
        assertMatchesNative(spec.build(dtype));
    }

    /**
     * multi_head_dot_product_attention: raw channel-first Q/K/V through the per-head Wq / Wk / Wv and the output Wo,
     * the three input widths independent of one another, a value width of its own, an output width that is not
     * {@code heads * valueDim}, one case per head count (a single head, three heads), a decode row, and key extents
     * that are not powers of two (3, 5, 9).
     */
    static Stream<Arguments> projectedMultiHeadCases() {
        final List<Arguments> cases = new ArrayList<>();
        final String row = "multi_head_dot_product_attention";
        for (DataType dtype : DTYPES) {
            // heads, features, valueDim, nInQ, nInK, nInV, outputs, rows, keys
            cases.add(argumentsOf(row, "h2-F4-Dv3-O5-Sq3-Sk5",
                    d -> projectedCall(d, "h2-F4-Dv3-O5-Sq3-Sk5", 2, 4, 3, 6, 5, 7, 5, 3, 5), dtype));
            cases.add(argumentsOf(row, "h3-F2-Dv4-O6-Sq1-Sk9",
                    d -> projectedCall(d, "h3-F2-Dv4-O6-Sq1-Sk9", 3, 2, 4, 5, 6, 4, 6, 1, 9), dtype));
            cases.add(argumentsOf(row, "h1-F4-Dv2-O3-Sq5-Sk3",
                    d -> projectedCall(d, "h1-F4-Dv2-O3-Sq5-Sk3", 1, 4, 2, 3, 7, 5, 3, 5, 3), dtype));
        }
        return cases.stream();
    }

    @ParameterizedTest(name = "{0}/{1}")
    @MethodSource("projectedMultiHeadCases")
    void projectedMultiHeadAttentionMatchesNative(Spec spec, DataType dtype) {
        assertMatchesNative(spec.build(dtype));
    }

    /**
     * dot_product_attention_v2 with an attention bias wider than the key extent. A GGUF prefill sizes its bias for the
     * whole cache and passes it at input 8 beside empty cache placeholders; native applies the leading key columns
     * and never reads the rest, so the lane takes the same column prefix (the columns past it hold values that would
     * move every softmax row if they were read).
     */
    static Stream<Arguments> wideBiasCases() {
        final List<Arguments> cases = new ArrayList<>();
        final String row = "dot_product_attention_v2";
        for (DataType dtype : DTYPES) {
            // heads, kvHeads, rows, keys, extra bias columns, valueDim, causal
            cases.add(argumentsOf(row, "bias-wider-by3-noncausal",
                    d -> v2WideBiasCall(d, "bias-wider-by3-noncausal", 2, 2, 3, 5, 3, 8, false), dtype));
            cases.add(argumentsOf(row, "gqa-bias-wider-by4-causal-keys9",
                    d -> v2WideBiasCall(d, "gqa-bias-wider-by4-causal-keys9", 4, 2, 9, 9, 4, 8, true), dtype));
            cases.add(argumentsOf(row, "decode-bias-wider-by5-keys6-valueDim",
                    d -> v2WideBiasCall(d, "decode-bias-wider-by5-keys6-valueDim", 4, 2, 1, 6, 5, 4, false), dtype));
        }
        return cases.stream();
    }

    @ParameterizedTest(name = "{0}/{1}")
    @MethodSource("wideBiasCases")
    void dotProductAttentionV2WideBiasMatchesNative(Spec spec, DataType dtype) {
        assertMatchesNative(spec.build(dtype));
    }

    /**
     * dot_product_attention_v2's in-place KV cache write ({@code kvInPlaceWriteBSHD}): the call's current K/V window
     * lands at cache rows {@code [position, position + window)}, and the call attends over the cache. The caches are
     * input operands the call writes, so each case holds the cache the lane left behind bit for bit to what the
     * call's contract says it holds, on top of the attended output: decode and multi-row windows, causal decode and
     * non-causal windows under a bias that masks the rows past the window, a position of zero (no history), a window
     * that fills the cache's tail (no row past it), and cache lengths that are not powers of two (5, 6, 7).
     */
    static Stream<Arguments> cacheWriteCases() {
        final List<Arguments> cases = new ArrayList<>();
        final String row = "dot_product_attention_v2";
        for (DataType dtype : DTYPES) {
            // heads, kvHeads, window, cacheRows, position, causal, withBias
            cases.add(argumentsOf(row, "decode-causal-pos5-cache7",
                    d -> v2CacheWriteCall(d, "decode-causal-pos5-cache7", 4, 2, 1, 7, 5, true, false), dtype));
            cases.add(argumentsOf(row, "mqa-decode-causal-pos0-cache7",
                    d -> v2CacheWriteCall(d, "mqa-decode-causal-pos0-cache7", 4, 1, 1, 7, 0, true, false), dtype));
            cases.add(argumentsOf(row, "decode-bias-pos3-cache6",
                    d -> v2CacheWriteCall(d, "decode-bias-pos3-cache6", 4, 2, 1, 6, 3, false, true), dtype));
            cases.add(argumentsOf(row, "gqa-window3-bias-pos2-cache7",
                    d -> v2CacheWriteCall(d, "gqa-window3-bias-pos2-cache7", 4, 2, 3, 7, 2, false, true), dtype));
            cases.add(argumentsOf(row, "window3-bias-pos4-cache7-fills-the-tail",
                    d -> v2CacheWriteCall(d, "window3-bias-pos4-cache7-fills-the-tail", 2, 2, 3, 7, 4, false, true),
                    dtype));
            cases.add(argumentsOf(row, "mqa-window2-bias-pos1-cache5",
                    d -> v2CacheWriteCall(d, "mqa-window2-bias-pos1-cache5", 2, 1, 2, 5, 1, false, true), dtype));
        }
        return cases.stream();
    }

    @ParameterizedTest(name = "{0}/{1}")
    @MethodSource("cacheWriteCases")
    void dotProductAttentionV2InPlaceCacheWriteMatchesNative(Spec spec, DataType dtype) {
        assertMatchesNative(spec.build(dtype));
    }

    // ---- the call builders -------------------------------------------------------------------------------

    private static Call bshdCall(String row, DataType dtype, String label, int heads, int kvHeads, int rows, int keys,
                                 int dim, int valueDim, boolean causal, double scale, int window) {
        final Call call = new Call(row, dtype, label);
        final INDArray q = fill(dtype, 1, 1.0, BATCH, rows, heads, dim);
        final INDArray k = fill(dtype, 2, 1.0, BATCH, keys, kvHeads, dim);
        final INDArray v = fill(dtype, 3, 1.0, BATCH, keys, kvHeads, valueDim);
        call.feeds.put("q", q);
        call.feeds.put("k", k);
        call.feeds.put("v", v);
        call.graph = sd -> {
            final SDVariable queries = sd.placeHolder("q", dtype, q.shape());
            final SDVariable keyVariable = sd.placeHolder("k", dtype, k.shape());
            final SDVariable values = sd.placeHolder("v", dtype, v.shape());
            switch (row) {
                case "flash_attention":
                    sd.nn.flashAttention("out", queries, keyVariable, values, scale, causal, heads, kvHeads);
                    break;
                case "grouped_query_attention":
                    sd.nn.groupedQueryAttention("out", queries, keyVariable, values, scale, causal, heads, kvHeads);
                    break;
                case "sliding_window_attention":
                    sd.nn.slidingWindowAttention("out", queries, keyVariable, values, window, heads, kvHeads, scale);
                    break;
                default:
                    throw new IllegalArgumentException("not a BSHD attention row: " + row);
            }
            return new String[] {"out"};
        };
        final double applied = scale > 0.0 ? scale : 1.0 / Math.sqrt(dim);
        call.bound = () -> MatmulContractionBound.attentionBound(headMajor(q), headMajor(k), headMajor(v), null, applied,
                MatmulContractionBound.unitRoundoff(dtype), declaredExpUlp(row, dtype)).permute(0, 2, 1, 3).dup('c');
        return call;
    }

    private static Call v2Call(DataType dtype, String label, int heads, int kvHeads, int rows, int keys, int dim,
                               int valueDim, boolean causal, boolean withBias) {
        final String row = "dot_product_attention_v2";
        final Call call = new Call(row, dtype, label);
        final double scale = 0.5;
        final INDArray q = fill(dtype, 1, 1.0, BATCH, rows, heads, dim);
        final INDArray k = fill(dtype, 2, 1.0, BATCH, keys, kvHeads, dim);
        final INDArray v = fill(dtype, 3, 1.0, BATCH, keys, kvHeads, valueDim);
        final INDArray bias = withBias ? fill(dtype, 7, 0.5, BATCH, heads, rows, keys) : null;
        call.feeds.put("q", q);
        call.feeds.put("k", k);
        call.feeds.put("v", v);
        if (bias != null) call.feeds.put("bias", bias);
        call.graph = sd -> {
            final SDVariable queries = sd.placeHolder("q", dtype, q.shape());
            final SDVariable keyVariable = sd.placeHolder("k", dtype, k.shape());
            final SDVariable values = sd.placeHolder("v", dtype, v.shape());
            final SDVariable biasVariable = bias == null ? null : sd.placeHolder("bias", dtype, bias.shape());
            // queries, values, keys, queryMask, valueMask, keyCache, valueCache, cachePosition, attentionBias
            sd.nn.dotProductAttentionV2("out", queries, values, keyVariable, null, null, null, null, null, biasVariable,
                    scale, 0.0, causal, false);
            return new String[] {"out"};
        };
        call.bound = () -> MatmulContractionBound.attentionBound(headMajor(q), headMajor(k), headMajor(v),
                bias == null ? null : bias.castTo(DataType.DOUBLE), scale, MatmulContractionBound.unitRoundoff(dtype),
                declaredExpUlp(row, dtype)).permute(0, 2, 1, 3).dup('c');
        return call;
    }

    /** The channel-first row: Q [B, (H,) F, Tq], K [B, (H,) F, Tk], V [B, (H,) Fv, Tk], normalization on. */
    private static Call legacyCall(DataType dtype, String label, int rank, int keys) {
        final String row = "dot_product_attention";
        final Call call = new Call(row, dtype, label);
        final int heads = rank == 4 ? 2 : 1;
        final int features = 8;
        final int valueFeatures = 4;
        final int rows = 3;
        final INDArray q = rank == 4 ? fill(dtype, 1, 1.0, BATCH, heads, features, rows)
                : fill(dtype, 1, 1.0, BATCH, features, rows);
        final INDArray k = rank == 4 ? fill(dtype, 2, 1.0, BATCH, heads, features, keys)
                : fill(dtype, 2, 1.0, BATCH, features, keys);
        final INDArray v = rank == 4 ? fill(dtype, 3, 1.0, BATCH, heads, valueFeatures, keys)
                : fill(dtype, 3, 1.0, BATCH, valueFeatures, keys);
        call.feeds.put("q", q);
        call.feeds.put("k", k);
        call.feeds.put("v", v);
        call.graph = sd -> {
            final SDVariable[] inputs = {sd.placeHolder("q", dtype, q.shape()), sd.placeHolder("k", dtype, k.shape()),
                    sd.placeHolder("v", dtype, v.shape())};
            final DynamicCustomOp op = genericOp(row, sd, inputs, dtype, 1);
            // iArgs: normalization (scale by 1 / sqrt(features)), outputWeights (none).
            op.addIArgument(new long[] {1, 0});
            return new String[] {op.outputVariables()[0].name()};
        };
        final double scale = 1.0 / Math.sqrt(features);
        call.bound = () -> {
            // Channel-first -> [B, H, T, F] (a rank-3 operand is one head).
            final INDArray qc = channelFirstHeadMajor(q, rank, BATCH, heads, rows, features);
            final INDArray kc = channelFirstHeadMajor(k, rank, BATCH, heads, keys, features);
            final INDArray vc = channelFirstHeadMajor(v, rank, BATCH, heads, keys, valueFeatures);
            final INDArray tolerance = MatmulContractionBound.attentionBound(qc, kc, vc, null, scale,
                    MatmulContractionBound.unitRoundoff(dtype), declaredExpUlp(row, dtype));
            return rank == 4 ? tolerance.permute(0, 1, 3, 2).dup('c')
                    : tolerance.reshape('c', BATCH, rows, valueFeatures).permute(0, 2, 1).dup('c');
        };
        return call;
    }

    /**
     * onnx_multi_head_attention: Q [B, Tq, H D], K [B, Tk, Hkv D], V [B, Tk, Hkv Dv]; with a past buffer the inputs
     * continue with a placeholder bias, past K [B, Hkv, P, D] and past V [B, Hkv, P, Dv]. Outputs: the attended
     * values, then present K and present V (past followed by the current rows).
     */
    private static Call onnxCall(DataType dtype, String label, int heads, int kvHeads, int rows, int keys, int past,
                                 int dim, int valueDim, boolean causal) {
        final String row = "onnx_multi_head_attention";
        final Call call = new Call(row, dtype, label);
        final double scale = 0.5;
        final INDArray q = fill(dtype, 1, 1.0, BATCH, rows, (long) heads * dim);
        final INDArray k = fill(dtype, 2, 1.0, BATCH, keys, (long) kvHeads * dim);
        final INDArray v = fill(dtype, 3, 1.0, BATCH, keys, (long) kvHeads * valueDim);
        final INDArray pastKey = past > 0 ? fill(dtype, 4, 1.0, BATCH, kvHeads, past, dim) : null;
        final INDArray pastValue = past > 0 ? fill(dtype, 5, 1.0, BATCH, kvHeads, past, valueDim) : null;
        call.feeds.put("q", q);
        call.feeds.put("k", k);
        call.feeds.put("v", v);
        if (past > 0) {
            call.feeds.put("pastKey", pastKey);
            call.feeds.put("pastValue", pastValue);
        }
        call.graph = sd -> {
            final List<SDVariable> inputs = new ArrayList<>();
            inputs.add(sd.placeHolder("q", dtype, q.shape()));
            inputs.add(sd.placeHolder("k", dtype, k.shape()));
            inputs.add(sd.placeHolder("v", dtype, v.shape()));
            if (past > 0) {
                // A scalar is native's own "no bias" placeholder; the past buffers follow at inputs 4 and 5.
                inputs.add(sd.constant("noBias", Nd4j.scalar(dtype, 0.0)));
                inputs.add(sd.placeHolder("pastKey", dtype, pastKey.shape()));
                inputs.add(sd.placeHolder("pastValue", dtype, pastValue.shape()));
            }
            final DynamicCustomOp op = genericOp(row, sd, inputs.toArray(new SDVariable[0]), dtype, 3);
            op.addIArgument(new long[] {heads, causal ? 1 : 0});
            op.addTArgument(new double[] {scale});
            final SDVariable[] outputs = op.outputVariables();
            return new String[] {outputs[0].name(), outputs[1].name(), outputs[2].name()};
        };
        call.bound = () -> {
            final INDArray qc = headMajor(q.reshape('c', BATCH, rows, heads, dim));
            INDArray kc = headMajor(k.reshape('c', BATCH, keys, kvHeads, dim));
            INDArray vc = headMajor(v.reshape('c', BATCH, keys, kvHeads, valueDim));
            if (past > 0) {
                kc = Nd4j.concat(2, pastKey.castTo(DataType.DOUBLE).dup('c'), kc);
                vc = Nd4j.concat(2, pastValue.castTo(DataType.DOUBLE).dup('c'), vc);
            }
            final INDArray tolerance = MatmulContractionBound.attentionBound(qc, kc, vc, null, scale,
                    MatmulContractionBound.unitRoundoff(dtype), declaredExpUlp(row, dtype));
            return tolerance.permute(0, 2, 1, 3).dup('c').reshape('c', BATCH, rows, (long) heads * valueDim);
        };
        return call;
    }

    /**
     * multi_head_dot_product_attention: raw Q [B, nInQ, Sq], K [B, nInK, Sk], V [B, nInV, Sk], the per-head
     * projections Wq / Wk [H, F, nIn] and Wv [H, Dv, nInV], and the output projection Wo [H Dv, O]; the result is
     * [B, O, Sq]. Native projects each operand to [B, H, F | Dv, S], attends channel-first (scaled by 1 / sqrt(F)),
     * moves the result to [B, Sq, H Dv] and contracts it with Wo. The operands are dyadic ({@link #dyadic}), so
     * every input projection is exact in every dtype and order: the attention sees the same Q/K/V on both sides and
     * is held to {@link MatmulContractionBound#attentionBound} over them, and only the Wo contraction carries a bound
     * of its own ({@link #outputProjectionBound}).
     */
    private static Call projectedCall(DataType dtype, String label, int heads, int features, int valueDim, int nInQ,
                                      int nInK, int nInV, int outputs, int rows, int keys) {
        final String row = "multi_head_dot_product_attention";
        final Call call = new Call(row, dtype, label);
        final INDArray q = dyadic(dtype, 1, 8, 8, BATCH, nInQ, rows);
        final INDArray k = dyadic(dtype, 2, 8, 8, BATCH, nInK, keys);
        final INDArray v = dyadic(dtype, 3, 8, 8, BATCH, nInV, keys);
        final INDArray wq = dyadic(dtype, 4, 16, 4, heads, features, nInQ);
        final INDArray wk = dyadic(dtype, 5, 16, 4, heads, features, nInK);
        final INDArray wv = dyadic(dtype, 6, 16, 4, heads, valueDim, nInV);
        final INDArray wo = dyadic(dtype, 7, 16, 4, (long) heads * valueDim, outputs);
        call.feeds.put("q", q);
        call.feeds.put("k", k);
        call.feeds.put("v", v);
        call.feeds.put("wq", wq);
        call.feeds.put("wk", wk);
        call.feeds.put("wv", wv);
        call.feeds.put("wo", wo);
        call.graph = sd -> {
            final SDVariable queries = sd.placeHolder("q", dtype, q.shape());
            final SDVariable keyVariable = sd.placeHolder("k", dtype, k.shape());
            final SDVariable values = sd.placeHolder("v", dtype, v.shape());
            final SDVariable queryWeights = sd.placeHolder("wq", dtype, wq.shape());
            final SDVariable keyWeights = sd.placeHolder("wk", dtype, wk.shape());
            final SDVariable valueWeights = sd.placeHolder("wv", dtype, wv.shape());
            final SDVariable outputWeights = sd.placeHolder("wo", dtype, wo.shape());
            // queries, keys, values, Wq, Wk, Wv, Wo, mask (none), scaled (normalization on).
            sd.nn.multiHeadDotProductAttention("out", queries, keyVariable, values, queryWeights, keyWeights,
                    valueWeights, outputWeights, null, true);
            return new String[] {"out"};
        };
        final double scale = 1.0 / Math.sqrt(features);
        call.bound = () -> {
            final double roundoff = MatmulContractionBound.unitRoundoff(dtype);
            // The exact projections, as [B, H, S, F | Dv].
            final INDArray query = project(q, wq).permute(0, 1, 3, 2).dup('c');
            final INDArray key = project(k, wk).permute(0, 1, 3, 2).dup('c');
            final INDArray value = project(v, wv).permute(0, 1, 3, 2).dup('c');
            final INDArray attended = MatmulContractionBound.attentionBound(query, key, value, null, scale, roundoff,
                    declaredExpUlp(row, dtype));
            return outputProjectionBound(attended, value, wo, roundoff);
        };
        return call;
    }

    /**
     * dot_product_attention_v2 with an attention bias {@code extraColumns} wider than the key extent, at input 8
     * beside empty cache placeholders (no cache position, so nothing is written): native applies the bias's leading
     * {@code keys} columns and never reads the rest, which hold a large value here so that a read of them is seen.
     */
    private static Call v2WideBiasCall(DataType dtype, String label, int heads, int kvHeads, int rows, int keys,
                                       int extraColumns, int valueDim, boolean causal) {
        final String row = "dot_product_attention_v2";
        final Call call = new Call(row, dtype, label);
        final double scale = 0.5;
        final int dim = 8;
        final INDArray q = fill(dtype, 1, 1.0, BATCH, rows, heads, dim);
        final INDArray k = fill(dtype, 2, 1.0, BATCH, keys, kvHeads, dim);
        final INDArray v = fill(dtype, 3, 1.0, BATCH, keys, kvHeads, valueDim);
        final INDArray bias = fill(dtype, 7, 0.5, BATCH, heads, rows, keys + extraColumns);
        bias.get(NDArrayIndex.all(), NDArrayIndex.all(), NDArrayIndex.all(),
                NDArrayIndex.interval(keys, keys + extraColumns)).assign(4.0);
        call.feeds.put("q", q);
        call.feeds.put("k", k);
        call.feeds.put("v", v);
        call.feeds.put("bias", bias);
        call.graph = sd -> {
            final SDVariable queries = sd.placeHolder("q", dtype, q.shape());
            final SDVariable keyVariable = sd.placeHolder("k", dtype, k.shape());
            final SDVariable values = sd.placeHolder("v", dtype, v.shape());
            final SDVariable biasVariable = sd.placeHolder("bias", dtype, bias.shape());
            // An empty key cache is what puts the bias at input 8 (queries, values, keys, queryMask, valueMask,
            // keyCache, valueCache, cachePosition, attentionBias): the layout a GGUF prefill gives it.
            final SDVariable emptyCache = sd.constant(Nd4j.empty(dtype));
            sd.nn.dotProductAttentionV2("out", queries, values, keyVariable, null, null, emptyCache, null, null,
                    biasVariable, scale, 0.0, causal, false);
            return new String[] {"out"};
        };
        call.bound = () -> MatmulContractionBound.attentionBound(headMajor(q), headMajor(k), headMajor(v),
                bias.get(NDArrayIndex.all(), NDArrayIndex.all(), NDArrayIndex.all(), NDArrayIndex.interval(0, keys))
                        .castTo(DataType.DOUBLE).dup('c'),
                scale, MatmulContractionBound.unitRoundoff(dtype), declaredExpUlp(row, dtype))
                .permute(0, 2, 1, 3).dup('c');
        return call;
    }

    /**
     * dot_product_attention_v2 over a KV cache it writes in place: the {@code window} current K/V rows land at cache
     * rows {@code [position, position + window)} and every query row attends over the cache, whose rows from
     * {@code position + window} on are stale and never read. The cache is {@code [B, cacheRows, kvHeads, D]}, the
     * position one INT64 scalar. A non-causal call carries a bias of its own that masks the rows past the window (the
     * contract's own admission: native's causal mask is per row, so only a decode row is causal), and the bound counts
     * every cache row as a key, which only widens it.
     */
    private static Call v2CacheWriteCall(DataType dtype, String label, int heads, int kvHeads, int window,
                                         int cacheRows, int position, boolean causal, boolean withBias) {
        final String row = "dot_product_attention_v2";
        final Call call = new Call(row, dtype, label);
        final double scale = 0.5;
        final int dim = 8;
        final int written = Math.min(position + window, cacheRows);
        final INDArray q = fill(dtype, 1, 1.0, BATCH, window, heads, dim);
        final INDArray keyWindow = fill(dtype, 2, 1.0, BATCH, window, kvHeads, dim);
        final INDArray valueWindow = fill(dtype, 3, 1.0, BATCH, window, kvHeads, dim);
        // The caches before the call: history below the position, and from the position on rows the window replaces
        // or the call never reads.
        final INDArray keyCache = fill(dtype, 4, 1.0, BATCH, cacheRows, kvHeads, dim);
        final INDArray valueCache = fill(dtype, 5, 1.0, BATCH, cacheRows, kvHeads, dim);
        final INDArray bias = withBias ? fill(dtype, 7, 0.5, BATCH, heads, window, cacheRows) : null;
        if (bias != null && written < cacheRows)
            bias.get(NDArrayIndex.all(), NDArrayIndex.all(), NDArrayIndex.all(), NDArrayIndex.interval(written, cacheRows))
                    .assign(CACHE_MASK);
        call.feeds.put("q", q);
        call.feeds.put("k", keyWindow);
        call.feeds.put("v", valueWindow);
        call.feeds.put("keyCache", keyCache);
        call.feeds.put("valueCache", valueCache);
        call.feeds.put("position", Nd4j.scalar((long) position));
        if (bias != null) call.feeds.put("bias", bias);
        final INDArray keyAfter = withWindow(keyCache, keyWindow, position);
        final INDArray valueAfter = withWindow(valueCache, valueWindow, position);
        call.writtenFeeds.put("keyCache", keyAfter);
        call.writtenFeeds.put("valueCache", valueAfter);
        call.graph = sd -> {
            final SDVariable queries = sd.placeHolder("q", dtype, q.shape());
            final SDVariable keys = sd.placeHolder("k", dtype, keyWindow.shape());
            final SDVariable values = sd.placeHolder("v", dtype, valueWindow.shape());
            final SDVariable keyCacheVariable = sd.placeHolder("keyCache", dtype, keyCache.shape());
            final SDVariable valueCacheVariable = sd.placeHolder("valueCache", dtype, valueCache.shape());
            final SDVariable positionVariable = sd.placeHolder("position", DataType.INT64);
            final SDVariable biasVariable = bias == null ? null : sd.placeHolder("bias", dtype, bias.shape());
            // queries, values, keys, queryMask, valueMask, keyCache, valueCache, cachePosition, attentionBias
            sd.nn.dotProductAttentionV2("out", queries, values, keys, null, null, keyCacheVariable, valueCacheVariable,
                    positionVariable, biasVariable, scale, 0.0, causal, false);
            return new String[] {"out"};
        };
        call.bound = () -> {
            INDArray boundBias = null;
            if (bias != null) {
                // The masked columns are the keys the call never reads; the bound counts them as ordinary keys.
                boundBias = bias.castTo(DataType.DOUBLE).dup('c');
                if (written < cacheRows)
                    boundBias.get(NDArrayIndex.all(), NDArrayIndex.all(), NDArrayIndex.all(),
                            NDArrayIndex.interval(written, cacheRows)).assign(0.0);
            }
            return MatmulContractionBound.attentionBound(headMajor(q), headMajor(keyAfter), headMajor(valueAfter),
                    boundBias, scale, MatmulContractionBound.unitRoundoff(dtype), declaredExpUlp(row, dtype))
                    .permute(0, 2, 1, 3).dup('c');
        };
        return call;
    }

    private static DynamicCustomOp genericOp(String row, SameDiff sd, SDVariable[] inputs, DataType dtype,
                                             int outputCount) {
        return new DynamicCustomOp(row, sd, inputs, false) {
            // Variable-arity descriptors declare no count.
            @Override
            public int getNumOutputs() {
                return outputCount;
            }

            @Override
            public List<DataType> calculateOutputDataTypes(List<DataType> inputTypes) {
                return Collections.nCopies(outputCount, dtype);
            }
        };
    }

    // ---- the comparison ----------------------------------------------------------------------------------

    private static void assertMatchesNative(Call call) {
        LANE.requireRunnable();
        final String context = call.context();
        final String verdict = LANE.coverageVerdict(call.row, call.dtype);
        if (call.dtype == DataType.FLOAT) {
            // The lane's held type: its census cell for the row must be an admission, not a supply or a decline.
            assertEquals("CENTRAL_TYPED_ADMISSION", verdict,
                    context + ": the MLX census cell for " + call.row + " at FLOAT");
        } else {
            assumeTrue("CENTRAL_TYPED_ADMISSION".equals(verdict),
                    context + ": the MLX census cell is " + verdict + " (held by the census, not run here)");
        }
        final Run expected = runNative(call);
        final Run actual = runLane(call, context);
        assertEquals(expected.outputs.size(), actual.outputs.size(), context + ": output count");
        for (int i = 0; i < expected.outputs.size(); i++) {
            final INDArray want = expected.outputs.get(i);
            final INDArray got = actual.outputs.get(i);
            final String where = context + "/output=" + i;
            assertEquals(want.dataType(), got.dataType(), where + ": dtype");
            assertArrayEquals(want.shape(), got.shape(), where + ": shape");
            if (i == 0) {
                final INDArray bound = call.bound.get();
                assertArrayEquals(want.shape(), bound.shape(), where + ": the bound's layout");
                MatmulContractionBound.assertWithin(where, want, got, bound);
            } else {
                assertBitExact(where, want, got);
            }
        }
        // A feed the call writes in place is data movement: the content the call's contract states, on both sides.
        for (Map.Entry<String, INDArray> written : call.writtenFeeds.entrySet()) {
            final String where = context + "/written=" + written.getKey();
            for (Map.Entry<String, Run> side : Map.of("native", expected, "lane", actual).entrySet()) {
                final INDArray left = side.getValue().written.get(written.getKey());
                assertEquals(written.getValue().dataType(), left.dataType(), where + "/" + side.getKey() + ": dtype");
                assertArrayEquals(written.getValue().shape(), left.shape(), where + "/" + side.getKey() + ": shape");
                assertBitExact(where + "/" + side.getKey(), written.getValue(), left);
            }
        }
    }

    /** Native's fused host kernel, eagerly, helpers off. */
    private static Run runNative(Call call) {
        Nd4j.getEnvironment().allowHelpers(false);
        final boolean dsp = InferenceSession.isDynamicShapePlanEnabled();
        InferenceSession.setDynamicShapePlanEnabled(false);
        try (SameDiff sd = SameDiff.create()) {
            final String[] names = call.graph.apply(sd);
            final Map<String, INDArray> feeds = call.runFeeds();
            final Map<String, INDArray> outputs = sd.output(feeds, names);
            return Run.of(call, names, outputs, feeds);
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(dsp);
        }
    }

    /** The same graph through the forced MLX lane, settled until the lane itself has executed it. */
    private static Run runLane(Call call, String context) {
        Nd4j.getEnvironment().allowHelpers(false);
        final boolean dsp = InferenceSession.isDynamicShapePlanEnabled();
        InferenceSession.setDynamicShapePlanEnabled(true);
        try (SameDiff sd = SameDiff.create();
             DspDiagnostics.Scope diagnostics = DspDiagnostics.scope(
                     DspDiagnostics.COMPILE | DspDiagnostics.BACKEND | DspDiagnostics.JIT | DspDiagnostics.FALLBACK)) {
            DspDiagnostics.clear();
            final String[] names = call.graph.apply(sd);
            final Map<String, INDArray> feeds = call.runFeeds();
            sd.setGraphExecutionMode(LANE.mode);
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);
            // The first call compiles the plan. The lane is forced, so a call it refuses throws its own named refusal.
            sd.output(feeds, names);
            final DspHandle handle = sd.dsp();
            // Every settling call starts from the call's initial caches: what is left behind is then the write of the
            // call the lane itself executed, never of a warm-up that ran the op natively.
            final Map<String, INDArray> settled = DspPlanCompilation.executeUntilLaneExecuted(handle,
                    () -> call.restore(feeds), () -> sd.output(feeds, names), context);
            LANE.assertEmittedInLane(handle, call.row, DspDiagnostics.getJsonReport(), context);
            boolean owned = false;
            for (int segment = 0; segment < handle.numSegments(); segment++)
                owned |= LANE.ownsCompiledSegment(handle.segmentCompiledBackend(segment));
            assertTrue(owned, context + ": no segment was compiled by the MLX backend");
            return Run.of(call, names, settled, feeds);
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(dsp);
        }
    }

    /** Every element widened to DOUBLE (exact for every float storage) and compared by raw bits. */
    private static void assertBitExact(String where, INDArray expected, INDArray actual) {
        final double[] e = expected.castTo(DataType.DOUBLE).dup('c').data().asDouble();
        final double[] a = actual.castTo(DataType.DOUBLE).dup('c').data().asDouble();
        assertEquals(e.length, a.length, where + ": element count");
        for (int i = 0; i < e.length; i++) {
            if (Double.doubleToLongBits(e[i]) != Double.doubleToLongBits(a[i]))
                fail(String.format("%s: element %d differs: expected=%.20g actual=%.20g (this content is pure data movement)",
                        where, i, e[i], a[i]));
        }
    }

    // ---- data and layout helpers -------------------------------------------------------------------------

    /** Deterministic values of the given amplitude, stored in {@code dtype}. */
    private static INDArray fill(DataType dtype, int seed, double amplitude, long... shape) {
        long count = 1;
        for (long extent : shape) count *= extent;
        final double[] values = new double[(int) count];
        for (int i = 0; i < values.length; i++) values[i] = Math.sin(0.71 * i + 0.37 * seed) * amplitude;
        return Nd4j.createFromArray(values).reshape('c', shape).castTo(dtype);
    }

    /**
     * Deterministic multiples of {@code 1 / denominator} whose numerators lie in {@code [-maxNumerator, maxNumerator]},
     * stored in {@code dtype}. Activations on a grid of 1/8 (numerators up to 8) and weights on a grid of 1/16
     * (numerators up to 4) multiply to multiples of 1/128 with numerators of at most 32, so a sum of at most seven
     * such products is an integer under 256 over 128: every product and every partial sum of a projection over them is
     * exactly representable in HALF and BFLOAT16 (eight significant bits suffice), and the contraction returns the
     * same bits in any summation order and at any accumulation precision.
     */
    private static INDArray dyadic(DataType dtype, int seed, int denominator, int maxNumerator, long... shape) {
        long count = 1;
        for (long extent : shape) count *= extent;
        final double[] values = new double[(int) count];
        final int span = 2 * maxNumerator + 1;
        for (int i = 0; i < values.length; i++)
            values[i] = (Math.floorMod(5 * i + 3 * seed + i / 7, span) - maxNumerator) / (double) denominator;
        return Nd4j.createFromArray(values).reshape('c', shape).castTo(dtype);
    }

    /** {@code w [H, F, nIn]} applied to {@code x [B, nIn, S]}, exactly in DOUBLE: {@code [B, H, F, S]}. */
    private static INDArray project(INDArray x, INDArray w) {
        final int batch = (int) x.size(0);
        final int inputs = (int) x.size(1);
        final int steps = (int) x.size(2);
        final int heads = (int) w.size(0);
        final int features = (int) w.size(1);
        final double[] operand = x.castTo(DataType.DOUBLE).dup('c').data().asDouble();
        final double[] weights = w.castTo(DataType.DOUBLE).dup('c').data().asDouble();
        final double[] projected = new double[batch * heads * features * steps];
        for (int b = 0; b < batch; b++)
            for (int h = 0; h < heads; h++)
                for (int f = 0; f < features; f++)
                    for (int s = 0; s < steps; s++) {
                        double sum = 0.0;
                        for (int n = 0; n < inputs; n++)
                            sum += weights[(h * features + f) * inputs + n] * operand[(b * inputs + n) * steps + s];
                        projected[((b * heads + h) * features + f) * steps + s] = sum;
                    }
        return Nd4j.createFromArray(projected).reshape('c', batch, heads, features, steps);
    }

    /**
     * The per-element bound of multi_head_dot_product_attention's result {@code [B, O, Sq]} given the attended values'
     * own bound ({@code attention}, {@code [B, H, Sq, Dv]}: {@link MatmulContractionBound#attentionBound}, between the
     * lane's attended values and native's) and the projected values they average ({@code value}, {@code [B, H, Sk, Dv]}).
     * Native contracts the attended values {@code a [B, Sq, H Dv]} with {@code Wo [H Dv, O]}, and so does the lane, each
     * in its own order from its own attended values, so the two results differ by
     * <ul>
     *   <li>the attended values' own difference carried through Wo: {@code sum_m |Wo[m, o]| attention[m]}, and</li>
     *   <li>the contraction's own bound ({@link MatmulContractionBound#boundFromMagnitude}, {@code K = H Dv}) over the
     *       magnitude {@code sum_m |Wo[m, o]| (max_j |value[j, m]| + attention[m])}: an attended value is a convex
     *       combination of its head's values, so it never exceeds their largest magnitude by more than the bound.</li>
     * </ul>
     */
    private static INDArray outputProjectionBound(INDArray attention, INDArray value, INDArray wo,
                                                  double unitRoundoff) {
        final int batch = (int) attention.size(0);
        final int heads = (int) attention.size(1);
        final int rows = (int) attention.size(2);
        final int valueDim = (int) attention.size(3);
        final int keys = (int) value.size(2);
        final int outputs = (int) wo.size(1);
        final double[] deviation = attention.castTo(DataType.DOUBLE).dup('c').data().asDouble();
        final double[] values = value.castTo(DataType.DOUBLE).dup('c').data().asDouble();
        final double[] weights = wo.castTo(DataType.DOUBLE).dup('c').data().asDouble();
        final double[] largest = new double[batch * heads * valueDim];
        for (int b = 0; b < batch; b++)
            for (int h = 0; h < heads; h++)
                for (int d = 0; d < valueDim; d++) {
                    double peak = 0.0;
                    for (int j = 0; j < keys; j++)
                        peak = Math.max(peak, Math.abs(values[((b * heads + h) * keys + j) * valueDim + d]));
                    largest[(b * heads + h) * valueDim + d] = peak;
                }
        final double[] carried = new double[batch * outputs * rows];
        final double[] magnitude = new double[batch * outputs * rows];
        for (int b = 0; b < batch; b++)
            for (int o = 0; o < outputs; o++)
                for (int i = 0; i < rows; i++) {
                    double carry = 0.0;
                    double size = 0.0;
                    for (int h = 0; h < heads; h++)
                        for (int d = 0; d < valueDim; d++) {
                            final double weight = Math.abs(weights[(h * valueDim + d) * outputs + o]);
                            final double moved = deviation[((b * heads + h) * rows + i) * valueDim + d];
                            carry += weight * moved;
                            size += weight * (largest[(b * heads + h) * valueDim + d] + moved);
                        }
                    carried[(b * outputs + o) * rows + i] = carry;
                    magnitude[(b * outputs + o) * rows + i] = size;
                }
        final double[] contraction = MatmulContractionBound.boundFromMagnitude(Nd4j.createFromArray(magnitude),
                (long) heads * valueDim, unitRoundoff).dup('c').data().asDouble();
        final double[] bound = new double[carried.length];
        for (int at = 0; at < bound.length; at++) bound[at] = carried[at] + contraction[at];
        return Nd4j.createFromArray(bound).reshape('c', batch, outputs, rows);
    }

    /** A copy of the cache {@code [B, C, H, D]} with the window {@code [B, W, H, D]} written at rows
     *  {@code [position, position + W)}. */
    private static INDArray withWindow(INDArray cache, INDArray window, int position) {
        final INDArray written = cache.dup('c');
        written.get(NDArrayIndex.all(), NDArrayIndex.interval(position, position + (int) window.size(1)),
                NDArrayIndex.all(), NDArrayIndex.all()).assign(window);
        return written;
    }

    /** {@code [B, T, H, D]} to {@code [B, H, T, D]} as DOUBLE, c-ordered. */
    private static INDArray headMajor(INDArray bshd) {
        return bshd.castTo(DataType.DOUBLE).permute(0, 2, 1, 3).dup('c');
    }

    /** A channel-first operand ({@code [B, F, T]} or {@code [B, H, F, T]}) as {@code [B, H, T, F]}, DOUBLE, c-ordered. */
    private static INDArray channelFirstHeadMajor(INDArray operand, int rank, int batch, int heads, int steps,
                                                  int features) {
        final INDArray wide = operand.castTo(DataType.DOUBLE);
        return rank == 4 ? wide.permute(0, 1, 3, 2).dup('c')
                : wide.permute(0, 2, 1).dup('c').reshape('c', batch, 1, steps, features);
    }

    /**
     * The lane's declared deviation of its own {@code exp} from native's for {@code row}, in ULP of {@code dtype}
     * (TranscendentalUlpBounds.h, read from the catalog inventory like every other parity comparison): {@code 0}
     * when the lane declares none -- its {@code exp} is native's.
     */
    private static double declaredExpUlp(String row, DataType dtype) {
        final TranscendentalUlp.RowBound share =
                TranscendentalUlp.rowBound(row, LANE.coverageEngineName, dtype, catalogInventory());
        return share == null ? 0.0 : share.ulp;
    }

    // The inventory is a fact of the compiled artifact, the same for every case: read once per JVM.
    private static volatile String catalogInventory;

    private static String catalogInventory() {
        String inventory = catalogInventory;
        if (inventory == null) {
            inventory = Nd4j.getNativeOps().kernelSpecCatalogInventoryReport();
            assertTrue(inventory != null && !inventory.isEmpty() && !inventory.startsWith("CATALOG_INVENTORY_ERROR"),
                    "kernelSpecCatalogInventoryReport() returned nothing usable: " + inventory);
            catalogInventory = inventory;
        }
        return inventory;
    }
}
