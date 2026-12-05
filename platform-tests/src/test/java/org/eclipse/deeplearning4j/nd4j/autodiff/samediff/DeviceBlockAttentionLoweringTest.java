/* SPDX-License-Identifier: Apache-2.0 */
package org.eclipse.deeplearning4j.nd4j.autodiff.samediff;

import org.eclipse.deeplearning4j.nd4j.backends.VulkanTestDevices;
import org.junit.jupiter.api.Named;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.diagnostics.DspDiagnostics;
import org.nd4j.autodiff.samediff.execution.DspPlanAssertions;
import org.nd4j.autodiff.samediff.execution.PlanPhase;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.impl.transforms.custom.DotProductAttentionV2;
import org.nd4j.linalg.api.ops.impl.transforms.custom.OnnxMultiHeadAttention;
import org.nd4j.linalg.api.ops.impl.transforms.custom.SlidingWindowAttention;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.nativeblas.NativeOps;
import org.nd4j.nativeblas.NativeOpsHolder;

import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.function.Function;
import java.util.regex.Matcher;
import java.util.regex.Pattern;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assertions.fail;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * The device-block (cooperative, non-HOST_CHUNKS) ATTENTION lowering through KernelSpec
 * (AttentionStageHooks.h emitDeviceBlockRows): ONE streamed KV walk carrying max, mass and the
 * headDim P@V accumulators together, finalized per feature (KernelTemplates.h
 * runStreamedPassSlots / foldFinishSlots).
 *
 * <p>Every case runs the attention under the DSP plan and asserts both the path and the values:
 * the lane must plan the device-block fold ({@code ATTENTION_DEVICE_BLOCK planned},
 * AttentionStageHooks.cpp familyStages) and its output must match a pure-Java double-precision
 * oracle. On Triton CUDA it must also match the native op (the same graph with the DSP off), and
 * the fold's price against native fused attention (GraphBackendCostModel) must be recorded; CUDA
 * admission is preserved, the price is measurement only (ADR-0136 F.8).</p>
 *
 * <p>A split past/current KV buffer (ONNX past K/V) is the same fold over the same key positions:
 * every {@link SplitCase} must plan the device-block fold and match the oracle over the joined keys.
 * On Triton CUDA its recorded price states both segment reads of the emitted fold and the
 * concatenation native runs ahead of its fused kernel. A declined shape (a dot_product_attention_v2
 * cache write) must never plan the device-block fold, and still match.</p>
 */
class DeviceBlockAttentionLoweringTest {
    private static final String VULKAN_BINDINGS_CLASS = "org.nd4j.linalg.vulkan.bindings.Nd4jVulkan";
    private static final String PLANNED = "ATTENTION_DEVICE_BLOCK planned";
    private static final String DECLINED = "ATTENTION_DEVICE_BLOCK declined";
    /** The numbers of one {@code ATTENTION_DEVICE_BLOCK priced} line (AttentionStageHooks.cpp). */
    private static final Pattern PRICED = Pattern.compile("emittedBytes=(\\d+) nativeBytes=(\\d+) walks=(\\d+) lanes=(\\d+)");
    /** Compile, warm-up, capture and replay of one feed. */
    private static final int STEPS = 4;

    enum Bias {
        NONE,
        /** Random additive bias [B, H, Sq, Sk]. */
        RANDOM,
        /** -inf over the first keys of every row, and every key of query row 0 (fully masked). */
        NEG_INF_PREFIX
    }

    /** One attention shape. window > 0 builds sliding_window_attention (always causal). */
    static final class Case {
        final String name;
        final DataType type;
        final int batch, seqQ, seqK, heads, kvHeads, headDim, window;
        final boolean causal;
        final double scale;
        final Bias bias;

        Case(String name, DataType type, int batch, int seqQ, int seqK, int heads, int kvHeads, int headDim,
             boolean causal, int window, double scale, Bias bias) {
            this.name = name;
            this.type = type;
            this.batch = batch;
            this.seqQ = seqQ;
            this.seqK = seqK;
            this.heads = heads;
            this.kvHeads = kvHeads;
            this.headDim = headDim;
            this.causal = window > 0 || causal;
            this.window = window;
            this.scale = scale;
            this.bias = bias;
        }

        @Override
        public String toString() {
            return name;
        }
    }

    static Stream<Arguments> admittedCases() {
        List<Case> cases = new ArrayList<>();
        // Decode (seqQ = 1); seqK deliberately not a multiple of any lane width.
        cases.add(new Case("decode GQA causal f32 Sk=37", DataType.FLOAT, 2, 1, 37, 8, 2, 64, true, 0, 0.125, Bias.NONE));
        cases.add(new Case("decode MHA non-causal f16 Sk=300 D=128", DataType.HALF, 1, 1, 300, 4, 4, 128, false, 0,
                1.0 / Math.sqrt(128), Bias.NONE));
        cases.add(new Case("decode GQA bias bf16 Sk=70", DataType.BFLOAT16, 1, 1, 70, 4, 1, 64, false, 0, 0.37,
                Bias.RANDOM));
        cases.add(new Case("decode GQA causal f32 D=256 Sk=129", DataType.FLOAT, 1, 1, 129, 4, 2, 256, true, 0,
                1.0 / 16, Bias.NONE));
        // Prefill (seqQ > 1), right-aligned causal rows when Sq < Sk.
        cases.add(new Case("prefill GQA causal f32 Sq=Sk=9", DataType.FLOAT, 1, 9, 9, 4, 2, 32, true, 0, 0.2,
                Bias.NONE));
        cases.add(new Case("prefill GQA causal f16 Sq=5 Sk=41", DataType.HALF, 2, 5, 41, 4, 2, 64, true, 0, 0.125,
                Bias.NONE));
        cases.add(new Case("prefill non-causal bias f32 Sq=6 Sk=19 D=48", DataType.FLOAT, 1, 6, 19, 2, 2, 48, false, 0,
                0.3, Bias.RANDOM));
        cases.add(new Case("prefill non-causal bf16 Sq=3 Sk=50", DataType.BFLOAT16, 1, 3, 50, 2, 1, 32, false, 0, 0.5,
                Bias.NONE));
        // Sliding window: rows 0..window-2 start before key 0 (position - window < 0, the signed compare).
        cases.add(new Case("sliding window=5 early rows f32 Sq=Sk=12", DataType.FLOAT, 1, 12, 12, 4, 2, 32, true, 5,
                0.25, Bias.NONE));
        cases.add(new Case("sliding window=8 f16 Sq=Sk=33", DataType.HALF, 1, 33, 33, 4, 2, 64, true, 8, 0.125,
                Bias.NONE));
        cases.add(new Case("sliding window=40 > every position bf16 Sq=Sk=17", DataType.BFLOAT16, 1, 17, 17, 2, 2, 32,
                true, 40, 0.25, Bias.NONE));
        // Regression for the masked-key fold: a -inf key must weigh zero, and a fully masked row
        // gives zeros, not the mean of V.
        cases.add(new Case("-inf bias prefix + fully masked row f32 Sq=4 Sk=40", DataType.FLOAT, 1, 4, 40, 2, 2, 32,
                false, 0, 0.25, Bias.NEG_INF_PREFIX));
        cases.add(new Case("-inf bias prefix decode f16 Sk=45", DataType.HALF, 1, 1, 45, 2, 1, 64, false, 0, 0.25,
                Bias.NEG_INF_PREFIX));
        return cases.stream().map(c -> Arguments.of(Named.of(c.name, c)));
    }

    @ParameterizedTest(name = "{0}")
    @MethodSource("admittedCases")
    void deviceBlockMatchesReference(Case c) {
        Lane lane = lane();
        Map<String, INDArray> feed = feed(c);
        try {
            Function<SameDiff, SDVariable> declare = sd -> declare(sd, c);
            Run planned = execute(true, declare, feed, c.type);
            assertTrue(planned.report.contains(PLANNED),
                    c + ": the " + lane + " lane must plan the device-block attention fold\n" + planned.report);
            assertFalse(planned.report.contains(DECLINED),
                    c + ": the " + lane + " lane declined the device-block attention fold\n" + planned.report);
            double[] expected = oracle(c, feed);
            for (int s = 0; s < STEPS; s++)
                assertClose(c + " step " + s + " vs oracle", c.type, expected, planned.outputs.get(s));
            if (lane == Lane.TRITON_CUDA) {
                // CUDA admission is preserved; the fold's price against native is recorded only.
                assertTrue(planned.report.contains("ATTENTION_DEVICE_BLOCK priced"),
                        c + ": the emitted fold's price against native must be recorded\n" + planned.report);
                Run nativeRun = execute(false, declare, feed, c.type);
                double[] reference = toDouble(nativeRun.outputs.get(0));
                for (int s = 0; s < STEPS; s++)
                    assertClose(c + " step " + s + " vs native", c.type, reference, planned.outputs.get(s));
            }
        } finally {
            feed.values().forEach(INDArray::close);
        }
    }

    /**
     * One ONNX attention call whose keys and values are split into a past cache [B, kvHeads, past, D] and
     * the current window [B, window, kvHeads * D] (the query is the window too): one device-block fold over
     * the {@code past + window} key positions. {@code past == 0} is the plain single-buffer row.
     */
    static final class SplitCase {
        final String name;
        final DataType type;
        final int batch, window, past, heads, kvHeads, headDim;
        final boolean causal;
        final double scale;

        SplitCase(String name, DataType type, int batch, int window, int past, int heads, int kvHeads, int headDim,
                  boolean causal, double scale) {
            this.name = name;
            this.type = type;
            this.batch = batch;
            this.window = window;
            this.past = past;
            this.heads = heads;
            this.kvHeads = kvHeads;
            this.headDim = headDim;
            this.causal = causal;
            this.scale = scale;
        }

        @Override
        public String toString() {
            return name;
        }
    }

    static Stream<Arguments> splitKvCases() {
        List<SplitCase> cases = new ArrayList<>();
        // No past cache (past length 0): the plain row beside the split rows.
        cases.add(new SplitCase("no past decode GQA f32", DataType.FLOAT, 1, 1, 0, 4, 2, 64, true, 0.125));
        // Decode (window 1) against a past of 1, an odd length, and caches longer than one 256-key tile.
        cases.add(new SplitCase("decode past=1 MHA f32", DataType.FLOAT, 1, 1, 1, 4, 4, 32, true, 0.125));
        cases.add(new SplitCase("decode past=7 GQA f32", DataType.FLOAT, 2, 1, 7, 8, 2, 64, true, 0.125));
        cases.add(new SplitCase("decode past=255 MQA non-causal f16 (the keys end on the tile edge)", DataType.HALF, 1,
                1, 255, 4, 1, 64, false, 0.125));
        cases.add(new SplitCase("decode past=256 GQA causal bf16 (the seam is the tile edge)", DataType.BFLOAT16, 1, 1,
                256, 4, 2, 64, true, 0.125));
        cases.add(new SplitCase("decode past=300 MHA causal f16 D=128", DataType.HALF, 1, 1, 300, 4, 4, 128, true,
                1.0 / Math.sqrt(128)));
        cases.add(new SplitCase("decode past=1000 GQA causal f32 (four key tiles)", DataType.FLOAT, 1, 1, 1000, 8, 2,
                64, true, 0.125));
        // A window > 1: a prefill chunk against the cache, right-aligned causal rows.
        cases.add(new SplitCase("window=5 past=7 GQA causal f32", DataType.FLOAT, 1, 5, 7, 4, 2, 32, true, 0.2));
        cases.add(new SplitCase("window=4 past=254 GQA causal f16 (the tile edge inside the window)", DataType.HALF, 2,
                4, 254, 4, 2, 64, true, 0.125));
        cases.add(new SplitCase("window=3 past=256 MQA non-causal bf16", DataType.BFLOAT16, 1, 3, 256, 2, 1, 32, false,
                0.5));
        cases.add(new SplitCase("window=2 past=1 MHA non-causal f32", DataType.FLOAT, 1, 2, 1, 2, 2, 48, false, 0.3));
        return cases.stream().map(c -> Arguments.of(Named.of(c.name, c)));
    }

    /**
     * A split past/current KV buffer is the same device-block fold as the single buffer: the lane plans it
     * ({@code ATTENTION_DEVICE_BLOCK planned}, never declined), matches the double-precision oracle over the
     * joined keys and, on Triton CUDA, native's own concatenate-then-attend kernel.
     */
    @ParameterizedTest(name = "{0}")
    @MethodSource("splitKvCases")
    void splitPastCurrentKvPlansDeviceBlock(SplitCase c) {
        Lane lane = lane();
        Map<String, INDArray> feed = splitFeed(c);
        try {
            Function<SameDiff, SDVariable> declare = sd -> declareSplit(sd, c, feed);
            Run planned = execute(true, declare, feed, c.type);
            assertTrue(planned.report.contains(PLANNED),
                    c + ": the " + lane + " lane must plan the device-block attention fold\n" + planned.report);
            assertFalse(planned.report.contains(DECLINED),
                    c + ": the " + lane + " lane declined the device-block attention fold\n" + planned.report);
            double[] expected = splitOracle(c, feed);
            for (int s = 0; s < STEPS; s++)
                assertClose(c + " step " + s + " vs oracle", c.type, expected, planned.outputs.get(s));
            if (lane == Lane.TRITON_CUDA) {
                assertSplitPrice(c, planned.report);
                Run nativeRun = execute(false, declare, feed, c.type);
                double[] reference = toDouble(nativeRun.outputs.get(0));
                for (int s = 0; s < STEPS; s++)
                    assertClose(c + " step " + s + " vs native", c.type, reference, planned.outputs.get(s));
            }
        } finally {
            feed.values().forEach(INDArray::close);
        }
    }

    /**
     * The price recorded for a split row states what each side moves: the emitted fold reads every K and V
     * element from both segments (twice the single-buffer reads), native concatenates the two segments into
     * one K and one V before its fused kernel. The expected bytes follow GraphBackendCostModel's documented
     * traffic model from the case's shape and the {@code walks} / {@code lanes} the line itself reports.
     */
    private static void assertSplitPrice(SplitCase c, String report) {
        Matcher price = PRICED.matcher(report);
        assertTrue(price.find(), c + ": the emitted fold's price against native must be recorded\n" + report);
        do {
            long[] expected = expectedPrice(c, Long.parseLong(price.group(3)), Long.parseLong(price.group(4)));
            assertEquals(expected[0], Long.parseLong(price.group(1)), c + ": emitted bytes of the recorded price");
            assertEquals(expected[1], Long.parseLong(price.group(2)), c + ": native bytes of the recorded price");
        } while (price.find());
    }

    /** {emitted, native} bytes for {@code c}: one program per (batch, query row, query head), {@code walks} KV walks. */
    private static long[] expectedPrice(SplitCase c, long walks, long lanes) {
        final double elementBytes = c.type == DataType.FLOAT ? 4 : 2;
        final long seqK = (long) c.past + c.window;
        final boolean split = c.past > 0;
        final double D = c.headDim;
        // Emitted: every key padded to a whole lane chunk; the K row per key and the query row per chunk on
        // each walk, V once, the output row once. A split key sequence reads each K and V element twice.
        final long chunks = (seqK + lanes - 1) / lanes;
        final double padded = (double) chunks * lanes;
        final double kvReads = split ? 2.0 : 1.0;
        final double perRow = walks * (kvReads * padded * D + chunks * D) + kvReads * padded * D + D;
        final double emitted = (double) c.batch * c.window * c.heads * perRow * elementBytes;
        // Native: the per-row GQA kernel (decode, grouped heads) reads each row's visible K/V once; the tiled
        // flash kernel (ungrouped multi-row queries) reads K/V once per 64-row query tile. The K and V
        // concatenation of a split key sequence is read and written once per (batch, KV head).
        double elements = 0;
        if (c.window <= 1 || c.heads > c.kvHeads) {
            for (int row = 0; row < c.window; row++) elements += 2.0 * visibleKeys(c, seqK, row) * D + 2.0 * D;
        } else {
            for (int first = 0; first < c.window; first += 64)
                elements += 2.0 * visibleKeys(c, seqK, Math.min(c.window, first + 64) - 1) * D;
            elements += 2.0 * D * c.window;
        }
        elements *= (double) c.batch * c.heads;
        if (split) elements += 4.0 * c.batch * c.kvHeads * seqK * D;
        return new long[] {(long) emitted, (long) (elements * elementBytes)};
    }

    /** The keys native loads for query row {@code row}: the right-aligned causal end, or every key. */
    private static long visibleKeys(SplitCase c, long seqK, int row) {
        return c.causal ? Math.min(seqK, row + (long) c.past + 1) : seqK;
    }

    private static SDVariable declareSplit(SameDiff sd, SplitCase c, Map<String, INDArray> feed) {
        SDVariable pastKey = c.past > 0 ? placeholder(sd, "past_k", feed) : null;
        SDVariable pastValue = c.past > 0 ? placeholder(sd, "past_v", feed) : null;
        return new OnnxMultiHeadAttention(sd, placeholder(sd, "q", feed), placeholder(sd, "k", feed),
                placeholder(sd, "v", feed), null, pastKey, pastValue, c.heads, c.scale, c.causal).outputVariables()[0];
    }

    private static Map<String, INDArray> splitFeed(SplitCase c) {
        Nd4j.getRandom().setSeed(20261030L + c.name.hashCode());
        Map<String, INDArray> feed = new HashMap<>();
        feed.put("q", randn(c.type, c.batch, c.window, (long) c.heads * c.headDim));
        feed.put("k", randn(c.type, c.batch, c.window, (long) c.kvHeads * c.headDim));
        feed.put("v", randn(c.type, c.batch, c.window, (long) c.kvHeads * c.headDim));
        if (c.past > 0) {
            feed.put("past_k", randn(c.type, c.batch, c.kvHeads, c.past, c.headDim));
            feed.put("past_v", randn(c.type, c.batch, c.kvHeads, c.past, c.headDim));
        }
        return feed;
    }

    /** The double-precision oracle over the keys {@code [past cache | current window]} as one BSHD buffer. */
    private static double[] splitOracle(SplitCase c, Map<String, INDArray> feed) {
        Map<String, INDArray> joined = new HashMap<>();
        joined.put("q", feed.get("q"));
        joined.put("k", joinedKeys(c, feed, "past_k", "k"));
        joined.put("v", joinedKeys(c, feed, "past_v", "v"));
        Case flat = new Case(c.name, c.type, c.batch, c.window, c.past + c.window, c.heads, c.kvHeads, c.headDim,
                c.causal, 0, c.scale, Bias.NONE);
        try {
            return oracle(flat, joined);
        } finally {
            joined.get("k").close();
            joined.get("v").close();
        }
    }

    /** The past cache [B, kvH, past, F] then the current rows [B, window, kvH * F] as BSHD [B, past + window, kvH, F]. */
    private static INDArray joinedKeys(SplitCase c, Map<String, INDArray> feed, String pastName, String currentName) {
        long features = feed.get(currentName).size(2) / c.kvHeads;
        INDArray currentRows = feed.get(currentName).castTo(DataType.FLOAT)
                .reshape('c', c.batch, c.window, c.kvHeads, features).dup('c');
        if (c.past == 0) return currentRows;
        try (INDArray current = currentRows;
             INDArray pastRows = feed.get(pastName).castTo(DataType.FLOAT).permute(0, 2, 1, 3).dup('c')) {
            return Nd4j.concat(1, pastRows, current);
        }
    }

    /** dot_product_attention_v2 writing its KV cache: native forwardMasked on CUDA, device fold on Vulkan. */
    @Test
    void cacheWriteNeverPlansDeviceBlock() {
        Lane lane = lane();
        final int heads = 2, headDim = 32, capacity = 16;
        Map<String, INDArray> feed = new HashMap<>();
        Nd4j.getRandom().setSeed(20261031L);
        feed.put("q", Nd4j.randn(DataType.FLOAT, 1, 1, heads, headDim));
        feed.put("k", Nd4j.randn(DataType.FLOAT, 1, 1, heads, headDim));
        feed.put("v", Nd4j.randn(DataType.FLOAT, 1, 1, heads, headDim));
        feed.put("keys", Nd4j.zeros(DataType.FLOAT, 1, capacity, heads, headDim));
        feed.put("values", Nd4j.zeros(DataType.FLOAT, 1, capacity, heads, headDim));
        feed.put("position", Nd4j.scalar(DataType.LONG, 3L));
        try {
            Run planned = execute(true, sd -> new DotProductAttentionV2(sd, placeholder(sd, "q", feed),
                    placeholder(sd, "v", feed), placeholder(sd, "k", feed), null, null,
                    placeholder(sd, "keys", feed), placeholder(sd, "values", feed), placeholder(sd, "position", feed),
                    null, 0.25, 0.0, true, false).outputVariables()[0], feed, DataType.FLOAT);
            if (lane == Lane.TRITON_CUDA) {
                assertDeclinedWith(planned.report, "forwardMasked");
            } else {
                // Vulkan has no native CUDA forwardMasked; it lowers in-place KV-cache attention directly
                // through the device-block fold.
                assertTrue(planned.report.contains(PLANNED),
                        "Vulkan lane must plan the device-block fold for in-place KV-cache attention\n" + planned.report);
                assertFalse(planned.report.contains(DECLINED),
                        "Vulkan lane declined the device-block fold for in-place KV-cache attention\n" + planned.report);
            }
        } finally {
            feed.values().forEach(INDArray::close);
        }
    }

    // ── execution ───────────────────────────────────────────────────────────

    enum Lane { TRITON_CUDA, VULKAN }

    /** The device lane this JVM's backend runs ATTENTION on; skips a host-only backend. */
    private static Lane lane() {
        NativeOps ops = NativeOpsHolder.getInstance().getDeviceNativeOps();
        if (VULKAN_BINDINGS_CLASS.equals(ops.getClass().getName())) {
            VulkanTestDevices.Selection selection = VulkanTestDevices.select(ops);
            assumeTrue(selection != null, "No Vulkan device enumerates");
            selection.activate();
            return Lane.VULKAN;
        }
        assumeTrue(Nd4j.backends().isCudaAvailable(), "The device-block attention fold runs on CUDA or Vulkan lanes");
        assumeTrue(ops.isTritonAvailable(), "Requires Triton");
        // The serving profile: attention reaches the Triton lane.
        Nd4j.getEnvironment().applyOptimalLLMConfig();
        Nd4j.getEnvironment().setCublasTf32Enabled(false);
        return Lane.TRITON_CUDA;
    }

    private static final class Run {
        final List<INDArray> outputs = new ArrayList<>();
        String report = "";
    }

    private static Run execute(boolean dsp, Function<SameDiff, SDVariable> declare, Map<String, INDArray> feed,
                               DataType type) {
        boolean enabled = InferenceSession.isDynamicShapePlanEnabled();
        Run run = new Run();
        DspDiagnostics.clear();
        try (DspDiagnostics.Scope compile = DspDiagnostics.scope(DspDiagnostics.COMPILE);
             SameDiff sd = SameDiff.create()) {
            InferenceSession.setDynamicShapePlanEnabled(dsp);
            SDVariable out = declare.apply(sd);
            for (int s = 0; s < STEPS; s++) {
                INDArray result = sd.output(feed, out.name()).get(out.name());
                run.outputs.add(result.castTo(DataType.FLOAT).dup('c'));
            }
            if (dsp) {
                DspPlanAssertions.assertPhaseReached(sd, PlanPhase.SHAPES_FROZEN,
                        "the DSP plan must run the attention graph, not the session fallback");
                run.report = DspDiagnostics.getJsonReport();
            }
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(enabled);
            DspDiagnostics.clear();
        }
        return run;
    }

    private static SDVariable placeholder(SameDiff sd, String name, Map<String, INDArray> feed) {
        INDArray value = feed.get(name);
        return sd.placeHolder(name, value.dataType(), value.shape());
    }

    private static SDVariable declare(SameDiff sd, Case c) {
        SDVariable q = sd.placeHolder("q", c.type, c.batch, c.seqQ, c.heads, c.headDim);
        SDVariable k = sd.placeHolder("k", c.type, c.batch, c.seqK, c.kvHeads, c.headDim);
        SDVariable v = sd.placeHolder("v", c.type, c.batch, c.seqK, c.kvHeads, c.headDim);
        if (c.window > 0)
            return new SlidingWindowAttention(sd, q, k, v, c.window, c.heads, c.kvHeads, c.scale).outputVariables()[0];
        SDVariable bias = c.bias == Bias.NONE ? null
                : sd.placeHolder("bias", c.type, c.batch, c.heads, c.seqQ, c.seqK);
        return new DotProductAttentionV2(sd, q, v, k, null, null, null, null, null, bias, c.scale, 0.0, c.causal,
                false).outputVariables()[0];
    }

    private static Map<String, INDArray> feed(Case c) {
        Nd4j.getRandom().setSeed(20261030L + c.name.hashCode());
        Map<String, INDArray> feed = new HashMap<>();
        feed.put("q", randn(c.type, c.batch, c.seqQ, c.heads, c.headDim));
        feed.put("k", randn(c.type, c.batch, c.seqK, c.kvHeads, c.headDim));
        feed.put("v", randn(c.type, c.batch, c.seqK, c.kvHeads, c.headDim));
        if (c.bias == Bias.RANDOM) feed.put("bias", randn(c.type, c.batch, c.heads, c.seqQ, c.seqK));
        if (c.bias == Bias.NEG_INF_PREFIX) {
            float[] bias = new float[c.batch * c.heads * c.seqQ * c.seqK];
            int prefix = Math.max(1, c.seqK / 4);
            for (int row = 0; row < c.batch * c.heads * c.seqQ; row++) {
                boolean fullyMasked = c.seqQ > 1 && row % c.seqQ == 0;
                for (int j = 0; j < c.seqK; j++)
                    bias[row * c.seqK + j] = fullyMasked || j < prefix ? Float.NEGATIVE_INFINITY : 0.01f * (j % 7);
            }
            feed.put("bias", storage(Nd4j.create(bias, new long[] {c.batch, c.heads, c.seqQ, c.seqK}), c.type));
        }
        return feed;
    }

    private static INDArray randn(DataType type, long... shape) {
        return storage(Nd4j.randn(DataType.FLOAT, shape), type);
    }

    /** `values` in `type`; castTo may hand back its receiver, so the FLOAT source is closed only after a real cast. */
    private static INDArray storage(INDArray values, DataType type) {
        if (type == DataType.FLOAT) return values;
        try (INDArray source = values) {
            return source.castTo(type).dup('c');
        }
    }

    // ── oracle and comparison ───────────────────────────────────────────────

    /**
     * Softmax attention over BSHD in double from the storage-rounded inputs: right-aligned causal
     * rows, the native window band (key in (position - window, position]), additive bias, a
     * -inf logit weighing zero, and a row that sees no key giving zeros.
     */
    private static double[] oracle(Case c, Map<String, INDArray> feed) {
        float[] q = feed.get("q").castTo(DataType.FLOAT).data().asFloat();
        float[] k = feed.get("k").castTo(DataType.FLOAT).data().asFloat();
        float[] v = feed.get("v").castTo(DataType.FLOAT).data().asFloat();
        float[] bias = feed.containsKey("bias") ? feed.get("bias").castTo(DataType.FLOAT).data().asFloat() : null;
        int group = c.heads / c.kvHeads, D = c.headDim;
        double[] out = new double[c.batch * c.seqQ * c.heads * D];
        double[] logits = new double[c.seqK];
        for (int b = 0; b < c.batch; b++)
            for (int i = 0; i < c.seqQ; i++)
                for (int h = 0; h < c.heads; h++) {
                    int kvh = h / group;
                    long position = i + Math.max(c.seqK - c.seqQ, 0);
                    double max = Double.NEGATIVE_INFINITY;
                    for (int j = 0; j < c.seqK; j++) {
                        boolean visible = (!c.causal || j <= position) && (c.window <= 0 || j > position - c.window);
                        double dot = 0;
                        for (int d = 0; d < D; d++)
                            dot += q[((b * c.seqQ + i) * c.heads + h) * D + d]
                                    * (double) k[((b * c.seqK + j) * c.kvHeads + kvh) * D + d];
                        double logit = dot * c.scale;
                        if (bias != null) logit += bias[((b * c.heads + h) * c.seqQ + i) * c.seqK + j];
                        logits[j] = visible ? logit : Double.NEGATIVE_INFINITY;
                        max = Math.max(max, logits[j]);
                    }
                    int base = ((b * c.seqQ + i) * c.heads + h) * D;
                    if (max == Double.NEGATIVE_INFINITY) continue;  // sees no key: zeros
                    double mass = 0;
                    for (int j = 0; j < c.seqK; j++) mass += Math.exp(logits[j] - max);
                    for (int j = 0; j < c.seqK; j++) {
                        double w = Math.exp(logits[j] - max) / mass;
                        if (w == 0) continue;
                        for (int d = 0; d < D; d++) out[base + d] += w * v[((b * c.seqK + j) * c.kvHeads + kvh) * D + d];
                    }
                }
        return out;
    }

    private static double absTolerance(DataType type) {
        return type == DataType.FLOAT ? 1e-4 : type == DataType.HALF ? 1e-2 : 6e-2;
    }

    private static double relTolerance(DataType type) {
        return type == DataType.FLOAT ? 1e-4 : type == DataType.HALF ? 1e-2 : 3e-2;
    }

    private static void assertClose(String what, DataType type, double[] expected, INDArray actual) {
        float[] a = actual.data().asFloat();
        if (a.length != expected.length) fail(what + ": length " + a.length + " != " + expected.length);
        for (int i = 0; i < a.length; i++) {
            double tolerance = absTolerance(type) + relTolerance(type) * Math.abs(expected[i]);
            if (!(Math.abs(a[i] - expected[i]) <= tolerance))
                fail(what + ": element " + i + " expected " + expected[i] + " actual " + a[i]);
        }
    }

    private static double[] toDouble(INDArray values) {
        float[] f = values.data().asFloat();
        double[] d = new double[f.length];
        for (int i = 0; i < f.length; i++) d[i] = f[i];
        return d;
    }

    private static void assertDeclinedWith(String report, String reason) {
        assertFalse(report.contains(PLANNED), "a declined attention shape planned the device-block fold\n" + report);
        if (report.contains(DECLINED))
            assertTrue(report.contains(reason), "the device-block decline must cite '" + reason + "'\n" + report);
    }
}
