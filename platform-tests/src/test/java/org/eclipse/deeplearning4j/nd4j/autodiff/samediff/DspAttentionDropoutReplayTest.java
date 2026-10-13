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

import com.google.gson.JsonElement;
import com.google.gson.JsonObject;
import com.google.gson.JsonParser;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.execution.DspHandle;
import org.nd4j.autodiff.samediff.execution.DspPlanAssertions;
import org.nd4j.autodiff.samediff.execution.GraphExecutionMode;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.impl.transforms.custom.DotProductAttentionV2;
import org.nd4j.linalg.factory.Nd4j;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * dot_product_attention_v2 dropout inside a compiled native plan, on whichever backend runs the
 * suite (CPU, CUDA, Vulkan).
 *
 * <p>Training-mode dropout (p &gt; 0, training) draws the keep mask from the slot's
 * RandomGenerator and advances it by rewindH(batch * heads * seqQ * seqKV). The op is
 * OP_TRAIT_STATEFUL exactly for those arguments (OpDescriptor::setRandomStateArgumentGate), so a
 * plan must never freeze the draw: CUDA captures a device seed read and stream advance,
 * Vulkan replay stages and advances the generator words per replay, and CPU
 * functional replay re-executes the op. Consecutive replays therefore draw different masks, each
 * keeping a fraction 1 - p. Inference with the same p consumes no random numbers: the gate
 * clears the trait, the slot stays capturable, and every replay is bit-identical with an
 * all-ones mask.
 */
@Tag(TagNames.FULL_CI)
@DisplayName("dot_product_attention_v2 dropout across compiled-plan replays")
public class DspAttentionDropoutReplayTest {

    private static final int BATCH = 2;
    private static final int SEQ_Q = 16;
    private static final int SEQ_KV = 32;
    private static final int HEADS = 4;
    private static final int DIM = 8;
    private static final double P = 0.3;
    /** Replays after the warm-up: enough to pass the plan's shape-freeze and capture transitions. */
    private static final int REPLAYS = 6;

    private SameDiff sd;

    @AfterEach
    void tearDown() {
        if (sd != null) {
            sd.close();
            sd = null;
        }
    }

    @Test
    @DisplayName("Training dropout: consecutive replays draw different masks at keep rate 1 - p")
    public void testTrainingReplaysDrawFreshMasks() {
        Graph graph = build(true);
        Map<String, INDArray> placeholders = placeholders();

        Map<String, INDArray> warmup = warmup(graph, placeholders);
        DspHandle handle = sd.dsp();
        DspPlanCompilation.requireCompiled(handle, "dot_product_attention_v2 training dropout");
        int attentionSegment = requireAttentionCaptured();
        int replaysBefore = attentionSegment < 0 ? 0 : DspPlanAssertions.getSegmentReplayCount(sd, attentionSegment);
        String statsBefore = cuda() ? captureStats() : "";

        List<float[]> masks = new ArrayList<>();
        masks.add(checkedMask(warmup, graph, "warm-up"));
        for (int r = 0; r < REPLAYS; r++) {
            Map<String, INDArray> replayed = handle.replay(placeholders);
            masks.add(checkedMask(replayed, graph, "replay " + r));
        }
        if (attentionSegment >= 0) {
            assertTrue(DspPlanAssertions.getSegmentReplayCount(sd, attentionSegment) >= replaysBefore + REPLAYS,
                    "every measured dropout execution must replay its captured segment");
        }
        if (cuda()) {
            String statsAfter = captureStats();
            assertEquals(counter(statsBefore, "hostWaits"), counter(statsAfter, "hostWaits"), statsAfter);
            assertEquals(counter(statsBefore, "rngHostSyncs"), counter(statsAfter, "rngHostSyncs"), statsAfter);
        }
        for (int i = 1; i < masks.size(); i++) {
            assertFalse(Arrays.equals(masks.get(i - 1), masks.get(i)),
                    "execution " + i + " repeated the keep mask of execution " + (i - 1)
                            + " on " + DspPlanCompilation.backendName()
                            + ": the plan froze the dropout draw instead of advancing the generator");
        }
    }

    @Test
    @DisplayName("Inference with p > 0: replays are identical and the mask is all ones")
    public void testInferenceReplaysAreDeterministic() {
        Graph graph = build(false);
        Map<String, INDArray> placeholders = placeholders();

        Map<String, INDArray> warmup = warmup(graph, placeholders);
        DspHandle handle = sd.dsp();
        DspPlanCompilation.requireCompiled(handle, "dot_product_attention_v2 inference with p > 0");
        requireAttentionCaptured();
        long nodeBefore = Nd4j.getRandom().nodeState();

        INDArray expectedOut = warmup.get(graph.outputName).dup();
        INDArray expectedWeights = warmup.get(graph.weightsName).dup();
        assertAllOnes(warmup.get(graph.maskName), "warm-up");
        for (int r = 0; r < REPLAYS; r++) {
            Map<String, INDArray> replayed = handle.replay(placeholders);
            assertAllOnes(replayed.get(graph.maskName), "replay " + r);
            assertArrayEquals(flat(expectedOut), flat(replayed.get(graph.outputName)),
                    "inference replay " + r + " output must be bit-identical");
            assertArrayEquals(flat(expectedWeights), flat(replayed.get(graph.weightsName)),
                    "inference replay " + r + " weights must be bit-identical");
        }
        assertEquals(nodeBefore, Nd4j.getRandom().nodeState(), "inference must not consume RNG state");
    }

    @Test
    @DisplayName("Captured dropout reseeds reproducibly and eager dropout continues without a host wait")
    public void testReseedAndEagerParity() {
        Graph graph = build(true);
        Map<String, INDArray> ph = placeholders();
        warmup(graph, ph);
        DspPlanCompilation.requireCompiled(sd.dsp(), "dropout reseed/eager parity");
        requireAttentionCaptured();
        long seed = 20261010L;
        Nd4j.getRandom().setSeed(seed);
        float[] first = checkedMask(sd.output(ph, graph.outputName, graph.weightsName, graph.maskName), graph, "first");
        float[] second = checkedMask(sd.output(ph, graph.outputName, graph.weightsName, graph.maskName), graph, "second");
        Nd4j.getRandom().setSeed(seed);
        assertArrayEquals(first, checkedMask(sd.output(ph, graph.outputName, graph.weightsName, graph.maskName), graph,
                "reseed first"));
        assertArrayEquals(second, checkedMask(sd.output(ph, graph.outputName, graph.weightsName, graph.maskName), graph,
                "reseed second"));
        String before = cuda() ? captureStats() : "";
        INDArray[] continued = eagerDropout(ph);
        if (cuda()) {
            String after = captureStats();
            assertEquals(counter(before, "hostWaits"), counter(after, "hostWaits"), after);
            assertEquals(counter(before, "rngHostSyncs"), counter(after, "rngHostSyncs"), after);
        }
        float[] third = flat(continued[3]);
        Nd4j.getRandom().setSeed(seed);
        assertArrayEquals(first, flat(eagerDropout(ph)[3]), "first captured mask must equal eager");
        assertArrayEquals(second, flat(eagerDropout(ph)[3]), "second captured mask must equal eager");
        assertArrayEquals(third, flat(eagerDropout(ph)[3]), "eager dropout must continue the captured stream");
    }

    private static INDArray[] eagerDropout(Map<String, INDArray> ph) {
        return Nd4j.exec(new DotProductAttentionV2(ph.get("q"), ph.get("v"), ph.get("k"), null, null,
                0.0, P, false, true));
    }

    private static boolean cuda() {
        return Nd4j.backends().isCudaAvailable();
    }

    private Map<String, INDArray> warmup(Graph graph, Map<String, INDArray> ph) {
        Map<String, INDArray> last = null;
        for (int i = 0; i < 12; i++) last = sd.output(ph, graph.outputName, graph.weightsName, graph.maskName);
        return last;
    }

    /** CUDA/Vulkan must replay the segment that actually contains attention, not an unrelated island. */
    private int requireAttentionCaptured() {
        if (!cuda() && !DspPlanCompilation.backendName().toLowerCase(java.util.Locale.ROOT).contains("vulkan"))
            return -1; // CPU's compiled plan executes the stateful slot live.
        String json = Nd4j.getNativeOps().getPlanSegmentsSummaryJson(DspPlanAssertions.getPlanHandleForQuery(sd));
        for (JsonElement element : new JsonParser().parse(json).getAsJsonArray()) {
            JsonObject segment = element.getAsJsonObject();
            JsonObject ops = segment.getAsJsonObject("ops");
            if (ops == null || !ops.has("dot_product_attention_v2")) continue;
            assertTrue(segment.get("isCapturable").getAsBoolean(), segment.toString());
            assertTrue(segment.get("hasReplayHandle").getAsBoolean(), segment.toString());
            assertFalse(segment.get("compilationFailed").getAsBoolean(), segment.toString());
            int index = segment.get("index").getAsInt();
            assertTrue(DspPlanAssertions.getSegmentReplayCount(sd, index) > 0,
                    "attention warm-up must reach real device replay: " + segment);
            return index;
        }
        throw new AssertionError("attention segment not found: " + json);
    }

    private String captureStats() {
        return Nd4j.getNativeOps().getPlanCaptureStats(DspPlanAssertions.getPlanHandleForQuery(sd));
    }

    private static long counter(String stats, String key) {
        String prefix = key + "=";
        for (String field : stats.split("\\|"))
            if (field.startsWith(prefix)) return Long.parseLong(field.substring(prefix.length()));
        throw new AssertionError("missing " + key + " in capture stats: " + stats);
    }

    private static final class Graph {
        String outputName;
        String weightsName;
        String maskName;
    }

    private Graph build(boolean training) {
        sd = SameDiff.create();
        sd.setDspAutoCompileEnabled(true);
        sd.setDspNativeAutoCompileEnabled(true);
        sd.setGraphExecutionMode(cuda() ? GraphExecutionMode.CUDA_GRAPHS : GraphExecutionMode.AUTO);
        SDVariable q = sd.placeHolder("q", DataType.FLOAT, BATCH, SEQ_Q, HEADS, DIM);
        SDVariable k = sd.placeHolder("k", DataType.FLOAT, BATCH, SEQ_KV, HEADS, DIM);
        SDVariable v = sd.placeHolder("v", DataType.FLOAT, BATCH, SEQ_KV, HEADS, DIM);
        SDVariable[] outs = new DotProductAttentionV2(sd, q, v, k, null, null, null, null, null, null,
                0.0, P, false, training).outputVariables();
        assertEquals(4, outs.length, "p > 0 declares the keep mask as output 3");
        Graph graph = new Graph();
        graph.outputName = outs[0].name();
        graph.weightsName = outs[1].name();
        graph.maskName = outs[3].name();
        return graph;
    }

    private static Map<String, INDArray> placeholders() {
        Nd4j.getRandom().setSeed(20261010L);
        Map<String, INDArray> placeholders = new LinkedHashMap<>();
        placeholders.put("q", Nd4j.randn(DataType.FLOAT, BATCH, SEQ_Q, HEADS, DIM).muli(0.5));
        placeholders.put("k", Nd4j.randn(DataType.FLOAT, BATCH, SEQ_KV, HEADS, DIM).muli(0.5));
        placeholders.put("v", Nd4j.randn(DataType.FLOAT, BATCH, SEQ_KV, HEADS, DIM).muli(0.5));
        return placeholders;
    }

    /**
     * The execution's keep mask: binary, [batch, heads, seqQ, seqKV], keeping 1 - p of the weights
     * (4096 draws: one standard deviation is 0.007), with every dropped weight exactly 0.
     */
    private static float[] checkedMask(Map<String, INDArray> results, Graph graph, String label) {
        INDArray mask = results.get(graph.maskName);
        INDArray weights = results.get(graph.weightsName);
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

    private static void assertAllOnes(INDArray mask, String label) {
        assertNotNull(mask, label + ": keep mask output");
        for (float value : flat(mask)) {
            assertEquals(1.0f, value, 0.0f, label + ": inference keep mask must be all ones");
        }
    }

    private static float[] flat(INDArray array) {
        return array.castTo(DataType.FLOAT).dup('c').data().asFloat();
    }
}
