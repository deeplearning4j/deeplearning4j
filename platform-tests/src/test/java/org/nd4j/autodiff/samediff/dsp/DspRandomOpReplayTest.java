/*
 *  ******************************************************************************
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
package org.nd4j.autodiff.samediff.dsp;

import com.google.gson.JsonArray;
import com.google.gson.JsonElement;
import com.google.gson.JsonObject;
import com.google.gson.JsonParser;
import lombok.extern.slf4j.Slf4j;
import org.eclipse.deeplearning4j.nd4j.autodiff.samediff.DspPlanCompilation;
import org.eclipse.deeplearning4j.tests.extensions.DiagnosticsProperties;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.execution.DspPlanAssertions;
import org.nd4j.autodiff.samediff.execution.GraphExecutionMode;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.common.config.ND4JSystemProperties;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.api.ops.impl.transforms.custom.DotProductAttentionV2;
import org.nd4j.linalg.factory.Nd4j;

import java.util.Arrays;
import java.util.Collections;
import java.util.List;
import java.util.LinkedHashMap;
import java.util.Map;
import java.util.Locale;
import java.util.function.Supplier;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Random (OP_TRAIT_STATEFUL) ops inside a compiled DSP plan, on whichever backend runs the suite
 * (CPU, CUDA, Vulkan).
 *
 * <p>Contract: a compiled plan draws from, and advances, the framework generator
 * ({@code Nd4j.getRandom()}) exactly as eager execution does. The executor binds every slot
 * context to that generator before each execution ({@code NativeOps.setPlanRandomGenerator}), so
 * for the same {@code setSeed(s)} the plan reproduces the eager stream, consecutive executions draw
 * fresh samples, and a reseed reproduces the stream again.</p>
 *
 * <p>On CUDA the random op is captured into a CUDA graph: the generator owns a device-resident
 * (root, node) state that the kernels read in place and a captured advance kernel moves forward by
 * the same amount {@code rewindH()} moves the host state, so every replay draws fresh samples and
 * a host reseed reaches the next replay through a stream-ordered device write. This test asserts
 * the random slot really is inside a captured, replaying segment. Vulkan replay stages the plan's
 * generator words per replay and copies the advanced state back to the framework generator after
 * the execution; CPU executes the slot against the bound generator directly.</p>
 *
 * <p>dot_product_attention_v2 training dropout draws its keep mask from the same generator, so the
 * same contract holds for its masks.</p>
 */
@Slf4j
@DisplayName("DSP random op replay")
@Tag("dsp")
public class DspRandomOpReplayTest {

    private static final int N = 65536;
    private static final int WARMUP_STEPS = 12;
    private static final long SEED = 20261010L;

    /** Six standard errors of the sample mean of N(0, 1) draws. */
    private static final double MEAN_BOUND = 6.0 / Math.sqrt(N);
    /** Standard error of the sample std of N(0, 1) is ~1/sqrt(2N) (0.0028 here); 0.02 is ~7 SE. */
    private static final double STD_BOUND = 0.02;

    private static final int BATCH = 2;
    private static final int SEQ_Q = 16;
    private static final int SEQ_KV = 32;
    private static final int HEADS = 4;
    private static final int DIM = 8;
    private static final double P = 0.3;

    private SameDiff sd;
    private SameDiff eager;
    private DiagnosticsProperties diagnosticsProperties;

    @BeforeEach
    void setUp() {
        // Defaults only; tearDown clears only what this set, so an operator's value survives (INC-c5fa1c56be30).
        diagnosticsProperties = DiagnosticsProperties.defaults()
                .ifAbsent(ND4JSystemProperties.DSP_DIAGNOSTICS, "ALL")
                .ifAbsent(ND4JSystemProperties.DSP_DIAGNOSTICS_LEVEL, "summary");
    }

    @AfterEach
    void tearDown() {
        if (sd != null) {
            sd.close();
            sd = null;
        }
        if (eager != null) {
            eager.close();
            eager = null;
        }
        if (diagnosticsProperties != null) {
            diagnosticsProperties.close();
            diagnosticsProperties = null;
        }
        InferenceSession.setDynamicShapePlanEnabled(true);
    }

    /**
     * out = (((x * 2 + 1) * 0.5 + noise) * 4 - 2) / 4, which equals noise for x = 0.
     * The deterministic chains before and after the random op are capturable.
     */
    private static SameDiff buildNoiseGraph() {
        SameDiff g = SameDiff.create();
        SDVariable x = g.placeHolder("x", DataType.FLOAT, 1, N);
        SDVariable pre = x.mul("pre0", 2.0).add("pre1", 1.0).mul("pre2", 0.5);
        SDVariable noise = g.random().normal("noise", 0.0, 1.0, DataType.FLOAT, 1, N);
        SDVariable noisy = pre.add("noisy", noise);
        noisy.mul("post0", 4.0).sub("post1", 2.0).div("out", 4.0);
        return g;
    }

    private static Map<String, INDArray> noisePlaceholders() {
        Map<String, INDArray> ph = new LinkedHashMap<>();
        ph.put("x", Nd4j.zeros(DataType.FLOAT, 1, N));
        return ph;
    }

    private static boolean cuda() {
        return Nd4j.backends().isCudaAvailable();
    }

    private static boolean vulkan() {
        return DspPlanCompilation.backendName().toLowerCase(Locale.ROOT).contains("vulkan");
    }

    private static void enableDsp(SameDiff g) {
        g.setDspAutoCompileEnabled(true);
        g.setDspNativeAutoCompileEnabled(true);
        g.setGraphExecutionMode(cuda() ? GraphExecutionMode.CUDA_GRAPHS : GraphExecutionMode.AUTO);
        InferenceSession.setDynamicShapePlanEnabled(true);
    }

    @Test
    @DisplayName("Consecutive replays of a plan with a random op draw fresh samples")
    void testConsecutiveReplaysDrawFreshSamples() {
        boolean cuda = cuda();
        sd = buildNoiseGraph();
        enableDsp(sd);
        Map<String, INDArray> ph = noisePlaceholders();

        for (int i = 0; i < WARMUP_STEPS; i++) {
            sd.output(ph, "out");
        }
        DspPlanCompilation.requireCompiled(sd.dsp(), "random-op plan warm-up");

        int replaysBefore = DspPlanAssertions.getTotalGraphReplays(sd);
        int randomSegment = -1;
        int segmentReplaysBefore = 0;
        if (cuda || vulkan()) {
            assertTrue(DspPlanAssertions.getCapturedGraphSegmentCount(sd) >= 1,
                    "CUDA_GRAPHS warm-up must capture the plan. " + DspPlanAssertions.snapshotPlanState(sd));
            assertTrue(replaysBefore > 0,
                    "CUDA_GRAPHS warm-up never reached graph replay, so this test would not exercise "
                            + "a captured plan. " + DspPlanAssertions.snapshotPlanState(sd));
            randomSegment = assertRandomSlotCaptured(sd);
            segmentReplaysBefore = DspPlanAssertions.getSegmentReplayCount(sd, randomSegment);
        }

        float[] first = sd.output(ph, "out").get("out").dup().data().asFloat();
        float[] second = sd.output(ph, "out").get("out").dup().data().asFloat();

        if (cuda || vulkan()) {
            int replaysAfter = DspPlanAssertions.getTotalGraphReplays(sd);
            assertTrue(replaysAfter > replaysBefore,
                    "The two sampled steps must run through graph replay: replays before="
                            + replaysBefore + " after=" + replaysAfter + ". "
                            + DspPlanAssertions.snapshotPlanState(sd));
            int segmentReplaysAfter = DspPlanAssertions.getSegmentReplayCount(sd, randomSegment);
            assertTrue(segmentReplaysAfter >= segmentReplaysBefore + 2,
                    "Both sampled steps must replay the captured segment holding the random op (seg "
                            + randomSegment + "): replays before=" + segmentReplaysBefore + " after="
                            + segmentReplaysAfter + ". " + DspPlanAssertions.snapshotPlanState(sd));
        }

        assertEquals(N, first.length);
        assertEquals(N, second.length);

        int identical = countIdentical(first, second);
        // Two independent continuous draws coincide only by float rounding accident.
        assertTrue(identical < N / 100,
                "Consecutive steps reproduced the same samples (" + identical + "/" + N
                        + " identical): the random op's generator state did not advance between replays. "
                        + DspPlanAssertions.snapshotPlanState(sd));

        double[] s1 = meanAndStd(first);
        double[] s2 = meanAndStd(second);
        log.info("[RANDOM-REPLAY] backend={} step1 mean={} std={} step2 mean={} std={} identical={}",
                DspPlanCompilation.backendName(), s1[0], s1[1], s2[0], s2[1], identical);

        assertEquals(0.0, s1[0], MEAN_BOUND, "step 1 sample mean");
        assertEquals(0.0, s2[0], MEAN_BOUND, "step 2 sample mean");
        assertEquals(1.0, s1[1], STD_BOUND, "step 1 sample std");
        assertEquals(1.0, s2[1], STD_BOUND, "step 2 sample std");
        assertEquals(s1[0], s2[0], 2 * MEAN_BOUND, "sample means of the two steps");
        assertEquals(s1[1], s2[1], 2 * STD_BOUND, "sample stds of the two steps");
    }

    @Test
    @DisplayName("A reseed between replays reproduces the eager stream for that seed")
    void testReseedBetweenReplaysReproducesEagerStream() {
        boolean cuda = cuda();
        sd = buildNoiseGraph();
        enableDsp(sd);
        Map<String, INDArray> ph = noisePlaceholders();

        for (int i = 0; i < WARMUP_STEPS; i++) {
            sd.output(ph, "out", "noise");
        }
        DspPlanCompilation.requireCompiled(sd.dsp(), "random-op plan warm-up (reseed)");
        int randomSegment = -1;
        int segmentReplaysBefore = 0;
        if (cuda || vulkan()) {
            randomSegment = assertRandomSlotCaptured(sd);
            segmentReplaysBefore = DspPlanAssertions.getSegmentReplayCount(sd, randomSegment);
        }

        Nd4j.getRandom().setSeed(SEED);
        float[] planStep1 = noiseStep(sd, ph);
        float[] planStep2 = noiseStep(sd, ph);
        Nd4j.getRandom().setSeed(SEED);
        float[] reseedStep1 = noiseStep(sd, ph);
        float[] reseedStep2 = noiseStep(sd, ph);

        if (cuda || vulkan()) {
            int segmentReplaysAfter = DspPlanAssertions.getSegmentReplayCount(sd, randomSegment);
            assertTrue(segmentReplaysAfter >= segmentReplaysBefore + 4,
                    "All four seeded steps must replay the captured segment holding the random op (seg "
                            + randomSegment + "): replays before=" + segmentReplaysBefore + " after="
                            + segmentReplaysAfter + ". " + DspPlanAssertions.snapshotPlanState(sd));
        }

        assertTrue(countIdentical(planStep1, planStep2) < N / 100,
                "Consecutive seeded plan executions drew the same samples on "
                        + DspPlanCompilation.backendName() + ". " + DspPlanAssertions.snapshotPlanState(sd));
        assertArrayEquals(planStep1, reseedStep1,
                "setSeed(" + SEED + ") between replays must reproduce the first seeded execution on "
                        + DspPlanCompilation.backendName());
        assertArrayEquals(planStep2, reseedStep2,
                "the execution after a reseed must advance exactly like the one after the first seed on "
                        + DspPlanCompilation.backendName());

        float[][] eagerSteps = eagerSteps(DspRandomOpReplayTest::buildNoiseGraph, ph, "noise", 2);
        assertArrayEquals(eagerSteps[0], planStep1,
                "compiled-plan samples for setSeed(" + SEED + ") must equal the eager stream on "
                        + DspPlanCompilation.backendName());
        assertArrayEquals(eagerSteps[1], planStep2,
                "the second compiled-plan execution must equal the second eager execution on "
                        + DspPlanCompilation.backendName());
    }

    @Test
    @DisplayName("dot_product_attention_v2 training dropout follows the framework generator")
    void testAttentionDropoutMatchesEagerStream() {
        // Under -Ptest-vulkan, pom.xml sets -Dnd4j.dsp.graphExecutionMode=VULKAN; clear it while
        // testing AUTO mode so centrally declined training dropout runs on VulkanEagerExecutor.
        String prevMode = System.getProperty(ND4JSystemProperties.DSP_GRAPH_EXECUTION_MODE);
        if (!cuda()) System.clearProperty(ND4JSystemProperties.DSP_GRAPH_EXECUTION_MODE);
        try {
        String[] names = new String[3];
        Supplier<SameDiff> builder = () -> buildAttentionGraph(names);
        sd = builder.get();
        enableDsp(sd);
        String maskName = names[2];
        Map<String, INDArray> ph = attentionPlaceholders();

        for (int i = 0; i < WARMUP_STEPS; i++) {
            sd.output(ph, names[0], names[1], maskName);
        }
        DspPlanCompilation.requireCompiled(sd.dsp(), "dot_product_attention_v2 training dropout");

        Nd4j.getRandom().setSeed(SEED);
        float[] mask1 = checkedMask(sd.output(ph, names[0], names[1], maskName), names, "seeded step 1");
        float[] mask2 = checkedMask(sd.output(ph, names[0], names[1], maskName), names, "seeded step 2");
        Nd4j.getRandom().setSeed(SEED);
        float[] reseed1 = checkedMask(sd.output(ph, names[0], names[1], maskName), names, "reseeded step 1");
        float[] reseed2 = checkedMask(sd.output(ph, names[0], names[1], maskName), names, "reseeded step 2");

        assertFalse(Arrays.equals(mask1, mask2),
                "consecutive seeded executions repeated the dropout keep mask on "
                        + DspPlanCompilation.backendName());
        assertArrayEquals(mask1, reseed1,
                "setSeed(" + SEED + ") must reproduce the first dropout keep mask on "
                        + DspPlanCompilation.backendName());
        assertArrayEquals(mask2, reseed2,
                "the execution after a reseed must reproduce the second dropout keep mask on "
                        + DspPlanCompilation.backendName());

        float[][] eagerMasks = eagerSteps(builder, ph, names[2], 2);
        assertArrayEquals(eagerMasks[0], mask1,
                "compiled-plan dropout keep mask for setSeed(" + SEED + ") must equal the eager mask on "
                        + DspPlanCompilation.backendName());
        assertArrayEquals(eagerMasks[1], mask2,
                "the second compiled-plan keep mask must equal the second eager mask on "
                        + DspPlanCompilation.backendName());
        } finally {
            if (prevMode != null) System.setProperty(ND4JSystemProperties.DSP_GRAPH_EXECUTION_MODE, prevMode);
            else System.clearProperty(ND4JSystemProperties.DSP_GRAPH_EXECUTION_MODE);
        }
    }

    @Test
    @DisplayName("set_seed inside the graph changes the subsequent stream, not a temporary RNG copy")
    void testSetSeedInsideGraph() {
        sd = SameDiff.create();
        SDVariable seed = sd.placeHolder("seed", DataType.LONG);
        DynamicCustomOp reseed = new DynamicCustomOp("set_seed", sd, new SDVariable[]{seed}) {
            @Override
            public List<DataType> calculateOutputDataTypes(List<DataType> inputDataTypes) {
                return Collections.singletonList(DataType.FLOAT);
            }
        };
        SDVariable seedOut = reseed.outputVariable();
        // A real data dependency orders the draw after set_seed in both native and
        // eager graphs. Its shape is invariant even when the runtime seed changes.
        SDVariable drawShape = seedOut.sub(seed.castTo(DataType.FLOAT)).add(N)
                .castTo(DataType.LONG).reshape(1);
        DynamicCustomOp normal = new DynamicCustomOp("random_normal", sd, new SDVariable[]{drawShape}) {
            @Override
            public List<DataType> calculateOutputDataTypes(List<DataType> inputDataTypes) {
                return Collections.singletonList(DataType.FLOAT);
            }
        };
        normal.addTArgument(0.0, 1.0);
        SDVariable noise = normal.outputVariable().rename("noise");
        noise.mul("out", 1.0);
        enableDsp(sd);
        Map<String, INDArray> ph = new LinkedHashMap<>();
        ph.put("seed", Nd4j.scalar(DataType.LONG, SEED));
        // A different framework seed: the in-graph set_seed alone must determine the stream.
        Nd4j.getRandom().setSeed(SEED + 99);
        for (int i = 0; i < WARMUP_STEPS; i++) noiseStep(sd, ph);
        DspPlanCompilation.requireCompiled(sd.dsp(), "set_seed graph");
        float[] first = noiseStep(sd, ph);
        float[] repeated = noiseStep(sd, ph);
        ph.put("seed", Nd4j.scalar(DataType.LONG, SEED + 1));
        float[] changed = noiseStep(sd, ph);
        ph.put("seed", Nd4j.scalar(DataType.LONG, SEED));
        float[] restored = noiseStep(sd, ph);
        assertArrayEquals(first, repeated, "the graph reseeds before every draw");
        assertFalse(Arrays.equals(first, changed), "a changed in-graph seed must change the stream");
        assertArrayEquals(first, restored, "restoring the in-graph seed must restore the stream");
        // set_seed seeds both states as Nd4j.getRandom().setSeed does (ADR 0126).
        Nd4j.getRandom().setSeed(SEED);
        float[] expected = Nd4j.randn(DataType.FLOAT, 1, N).dup().data().asFloat();
        assertArrayEquals(expected, first, "in-graph set_seed must match the eager root/node stream");
    }

    @Test
    @DisplayName("Replay followed by eager deterministic and random ops adds no RNG host wait")
    void testEagerAfterReplayDoesNotReadRngBack() {
        sd = buildNoiseGraph();
        enableDsp(sd);
        Map<String, INDArray> ph = noisePlaceholders();
        for (int i = 0; i < WARMUP_STEPS; i++) sd.output(ph, "out", "noise");
        DspPlanCompilation.requireCompiled(sd.dsp(), "eager-after-replay");
        if (cuda() || vulkan()) assertRandomSlotCaptured(sd);
        Nd4j.getRandom().setSeed(SEED);
        sd.output(ph, "out", "noise");
        String before = cuda() ? captureStats(sd) : "";
        // Keep tensor host reads outside the counter window. Exercise both custom and legacy RNG paths.
        INDArray deterministic = ph.get("x").add(1.0).mul(2.0);
        INDArray legacyDraw = Nd4j.randn(DataType.FLOAT, 1, N);
        INDArray customDraw = Nd4j.createUninitialized(DataType.FLOAT, 1, N);
        Nd4j.exec(DynamicCustomOp.builder("random_normal")
                .addInputs(Nd4j.createFromArray(1L, (long) N)).addOutputs(customDraw)
                .addFloatingPointArguments(0.0, 1.0).build());
        if (cuda()) {
            String after = captureStats(sd);
            assertEquals(counter(before, "hostWaits"), counter(after, "hostWaits"), after);
            assertEquals(counter(before, "rngHostSyncs"), counter(after, "rngHostSyncs"), after);
        }
        assertEquals(2.0, deterministic.meanNumber().doubleValue(), 0.0);
        float[] actualLegacy = flat(legacyDraw);
        float[] actualCustom = flat(customDraw);
        Nd4j.getRandom().setSeed(SEED);
        Nd4j.randn(DataType.FLOAT, 1, N); // the draw already consumed by the plan
        assertArrayEquals(flat(Nd4j.randn(DataType.FLOAT, 1, N)), actualLegacy,
                "eager legacy RNG must continue the replay stream");
        assertArrayEquals(flat(Nd4j.randn(DataType.FLOAT, 1, N)), actualCustom,
                "eager custom RNG must continue that same stream");
    }

    private static String captureStats(SameDiff g) {
        return Nd4j.getNativeOps().getPlanCaptureStats(DspPlanAssertions.getPlanHandleForQuery(g));
    }

    private static long counter(String stats, String key) {
        String prefix = key + "=";
        for (String field : stats.split("\\|")) {
            if (field.startsWith(prefix)) return Long.parseLong(field.substring(prefix.length()));
        }
        throw new AssertionError("missing " + key + " in capture stats: " + stats);
    }

    /** One plan execution's "noise" samples (both outputs requested, matching the warm-up). */
    private static float[] noiseStep(SameDiff g, Map<String, INDArray> ph) {
        return g.output(ph, "out", "noise").get("noise").dup().data().asFloat();
    }

    /**
     * {@code steps} consecutive eager executions of a fresh graph from {@code setSeed(SEED)},
     * returning {@code output} per step. DSP is disabled for this graph only for the duration.
     */
    private float[][] eagerSteps(Supplier<SameDiff> builder, Map<String, INDArray> ph, String output, int steps) {
        eager = builder.get();
        eager.setDspAutoCompileEnabled(false);
        eager.setDspNativeAutoCompileEnabled(false);
        InferenceSession.setDynamicShapePlanEnabled(false);
        try {
            float[][] result = new float[steps][];
            Nd4j.getRandom().setSeed(SEED);
            for (int i = 0; i < steps; i++) {
                INDArray value = eager.output(ph, output).get(output);
                assertNotNull(value, "eager output " + output);
                result[i] = flat(value);
            }
            return result;
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(true);
        }
    }

    /**
     * Find the plan segment holding the random op, and require it to be captured: capturable,
     * holding a replay handle, not failed. Returns its index.
     */
    private static int assertRandomSlotCaptured(SameDiff g) {
        String json = Nd4j.getNativeOps().getPlanSegmentsSummaryJson(DspPlanAssertions.getPlanHandleForQuery(g));
        JsonArray segments = new JsonParser().parse(json).getAsJsonArray();
        for (JsonElement element : segments) {
            JsonObject segment = element.getAsJsonObject();
            JsonObject ops = segment.getAsJsonObject("ops");
            if (ops == null) {
                continue;
            }
            boolean holdsRandomOp = false;
            for (Map.Entry<String, JsonElement> op : ops.entrySet()) {
                holdsRandomOp |= isRandomOpName(op.getKey());
            }
            if (!holdsRandomOp) {
                continue;
            }
            int index = segment.get("index").getAsInt();
            String context = "segment " + index + " " + segment + "\n" + DspPlanAssertions.snapshotPlanState(g);
            assertTrue(segment.get("isCapturable").getAsBoolean(),
                    "the random op's segment must be capturable on CUDA (device-resident generator state): " + context);
            assertTrue(segment.get("hasReplayHandle").getAsBoolean(),
                    "the random op's segment must hold a captured replay handle: " + context);
            assertFalse(segment.get("compilationFailed").getAsBoolean(),
                    "the random op's segment must not have failed compilation/capture: " + context);
            assertFalse(DspPlanAssertions.isSegmentCaptureFailed(g, index),
                    "the random op's segment capture failed: " + context);
            return index;
        }
        throw new AssertionError("no plan segment contains the random op: " + json + "\n"
                + DspPlanAssertions.snapshotPlanState(g));
    }

    private static boolean isRandomOpName(String opName) {
        String name = opName.toLowerCase(Locale.ROOT);
        return name.contains("gaussian") || name.contains("normal") || name.startsWith("random");
    }

    private static SameDiff buildAttentionGraph(String[] names) {
        SameDiff g = SameDiff.create();
        SDVariable q = g.placeHolder("q", DataType.FLOAT, BATCH, SEQ_Q, HEADS, DIM);
        SDVariable k = g.placeHolder("k", DataType.FLOAT, BATCH, SEQ_KV, HEADS, DIM);
        SDVariable v = g.placeHolder("v", DataType.FLOAT, BATCH, SEQ_KV, HEADS, DIM);
        SDVariable[] outs = new DotProductAttentionV2(g, q, v, k, null, null, null, null, null, null,
                0.0, P, false, true).outputVariables();
        assertEquals(4, outs.length, "p > 0 declares the keep mask as output 3");
        names[0] = outs[0].name();
        names[1] = outs[1].name();
        names[2] = outs[3].name();
        return g;
    }

    private static Map<String, INDArray> attentionPlaceholders() {
        Nd4j.getRandom().setSeed(SEED + 1);
        Map<String, INDArray> ph = new LinkedHashMap<>();
        ph.put("q", Nd4j.randn(DataType.FLOAT, BATCH, SEQ_Q, HEADS, DIM).muli(0.5));
        ph.put("k", Nd4j.randn(DataType.FLOAT, BATCH, SEQ_KV, HEADS, DIM).muli(0.5));
        ph.put("v", Nd4j.randn(DataType.FLOAT, BATCH, SEQ_KV, HEADS, DIM).muli(0.5));
        return ph;
    }

    /**
     * The execution's keep mask: binary, [batch, heads, seqQ, seqKV], keeping 1 - p of the weights
     * (4096 draws: one standard deviation is 0.007), with every dropped weight exactly 0.
     */
    private static float[] checkedMask(Map<String, INDArray> results, String[] names, String label) {
        INDArray weights = results.get(names[1]);
        INDArray mask = results.get(names[2]);
        assertNotNull(mask, label + ": keep mask output");
        assertNotNull(weights, label + ": weights output");
        assertArrayEquals(new long[]{BATCH, HEADS, SEQ_Q, SEQ_KV}, mask.shape(), label + ": keep mask shape");
        float[] keep = flat(mask);
        float[] w = flat(weights);
        long kept = 0;
        for (int i = 0; i < keep.length; i++) {
            assertTrue(keep[i] == 0.0f || keep[i] == 1.0f, label + ": keep mask must be binary, got " + keep[i]);
            if (keep[i] == 0.0f) {
                assertEquals(0.0f, w[i], 0.0f, label + ": dropped weight at " + i + " must be 0");
            } else {
                kept++;
            }
        }
        assertEquals(1.0 - P, kept / (double) keep.length, 0.04, label + ": kept fraction");
        return keep;
    }

    private static float[] flat(INDArray array) {
        return array.castTo(DataType.FLOAT).dup('c').data().asFloat();
    }

    private static int countIdentical(float[] a, float[] b) {
        int identical = 0;
        for (int i = 0; i < a.length; i++) {
            if (a[i] == b[i]) {
                identical++;
            }
        }
        return identical;
    }

    private static double[] meanAndStd(float[] values) {
        double sum = 0.0;
        for (float v : values) {
            assertTrue(Float.isFinite(v), "non-finite sample " + v);
            sum += v;
        }
        double mean = sum / values.length;
        double sq = 0.0;
        for (float v : values) {
            double d = v - mean;
            sq += d * d;
        }
        return new double[]{mean, Math.sqrt(sq / (values.length - 1))};
    }
}
