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
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.execution.DspPlanAssertions;
import org.nd4j.autodiff.samediff.execution.GraphExecutionMode;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.impl.transforms.custom.GatedDeltaRule;
import org.nd4j.linalg.factory.Nd4j;

import java.util.Arrays;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.Map;
import java.util.Random;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * gated_delta_rule's in-place commit form inside a compiled native plan, on whichever backend
 * runs the suite (CPU, CUDA, Vulkan).
 *
 * <p>With iArg 0 == 1 and a nonzero INT32 flag input the op writes its final recurrent state into
 * its state input (OpDescriptor::addInputWrites behind setInputWritesArgumentGate). The op is
 * stateful through that tensor, never through the context generator, so:
 * <ul>
 *   <li>every execution and replay publishes the written state to the caller's array;</li>
 *   <li>the plan never freezes the op's outputs, even when none of its inputs is a placeholder,
 *       because the next call reads the state this one wrote;</li>
 *   <li>the plan consumes no random state (the framework generator never moves, CUDA never reads
 *       generator state back to the host);</li>
 *   <li>Java never constant-folds it (the descriptor keeps OP_TRAIT_STATEFUL).</li>
 * </ul>
 * With flag 0 the same graph only reads the state. Each test runs under AUTO, and on CUDA also
 * under CUDA_GRAPHS, where the committing segment must reach device replay without a host wait.</p>
 */
@Tag(TagNames.FULL_CI)
@DisplayName("gated_delta_rule in-place commit across compiled-plan replays")
public class DspGatedDeltaRuleCommitReplayTest {

    private static final int H = 2;
    private static final int DK = 16;
    private static final int DV = 16;
    /** Executions per test: enough to pass the plan's warm-up, shape-freeze and capture transitions. */
    private static final int STEPS = 16;
    /** Executions before the measured window whose host-wait and generator counters must not move. */
    private static final int WARMUP = 8;

    private SameDiff sd;

    @AfterEach
    void tearDown() {
        if (sd != null) {
            sd.close();
            sd = null;
        }
    }

    static Stream<GraphExecutionMode> modes() {
        return cuda() ? Stream.of(GraphExecutionMode.AUTO, GraphExecutionMode.CUDA_GRAPHS)
                : Stream.of(GraphExecutionMode.AUTO);
    }

    @Test
    @DisplayName("The descriptor keeps OP_TRAIT_STATEFUL, so Java never constant-folds a state commit")
    public void testCommitOpIsNeverConstantFolded() {
        assertTrue(OpTraits.has("gated_delta_rule", OpTraits.STATEFUL));
        assertTrue(OpTraits.has("gated_delta_rule_with_prefix", OpTraits.STATEFUL));
    }

    @ParameterizedTest(name = "{0}")
    @MethodSource("modes")
    @DisplayName("Decode form: the placeholder state is committed in place every execution, as eager")
    public void testPlaceholderStateCommitsLikeEager(GraphExecutionMode mode) {
        Random rng = new Random(20261014L);
        sd = newSameDiff(mode);
        SDVariable[] outs = decodeGraph();
        String out = outs[0].name();

        INDArray state = random(rng, 1f, 1, H, DK, DV);
        INDArray reference = state.dup();
        INDArray len = Nd4j.scalar(DataType.INT64, 1L);
        INDArray flag = Nd4j.scalar(DataType.INT, 1);
        long root = Nd4j.getRandom().rootState();
        long node = Nd4j.getRandom().nodeState();
        String statsBefore = null;
        for (int step = 0; step < STEPS; step++) {
            if (step == WARMUP) statsBefore = captureStats();
            Map<String, INDArray> ph = stepInputs(rng);
            INDArray expected = Nd4j.exec(new GatedDeltaRule(ph.get("q"), ph.get("k"), ph.get("v"), ph.get("beta"),
                    ph.get("gate"), reference, len, flag))[0];
            ph.put("state", state);
            ph.put("len", len);
            ph.put("flag", flag);
            INDArray actual = sd.output(ph, out).get(out);
            assertClose(expected, actual, mode + " step " + step + " activation");
            assertClose(reference, state, mode + " step " + step + " committed state");
        }
        assertEquals(root, Nd4j.getRandom().rootState(), "committing state must not consume random state");
        assertEquals(node, Nd4j.getRandom().nodeState(), "committing state must not consume random state");
        DspPlanCompilation.requireCompiled(sd.dsp(), "gated_delta_rule commit decode form " + mode);
        requireCommitSegmentReplayed(mode, statsBefore);
    }

    @ParameterizedTest(name = "{0}")
    @MethodSource("modes")
    @DisplayName("Flag 0: the state input is only read and every execution matches the flagless op")
    public void testFlagZeroOnlyReadsState(GraphExecutionMode mode) {
        Random rng = new Random(20261016L);
        sd = newSameDiff(mode);
        SDVariable[] outs = decodeGraph();
        String out = outs[0].name();
        String stateOut = outs[1].name();

        INDArray state = random(rng, 1f, 1, H, DK, DV);
        INDArray original = state.dup();
        INDArray len = Nd4j.scalar(DataType.INT64, 1L);
        Map<String, INDArray> ph = stepInputs(rng);
        INDArray[] expected = Nd4j.exec(new GatedDeltaRule(ph.get("q"), ph.get("k"), ph.get("v"), ph.get("beta"),
                ph.get("gate"), original.dup(), len));
        ph.put("state", state);
        ph.put("len", len);
        ph.put("flag", Nd4j.scalar(DataType.INT, 0));
        long node = Nd4j.getRandom().nodeState();
        for (int step = 0; step < STEPS; step++) {
            Map<String, INDArray> results = sd.output(ph, out, stateOut);
            assertClose(expected[0], results.get(out), mode + " step " + step + " activation");
            assertClose(expected[1], results.get(stateOut), mode + " step " + step + " stateOut");
            assertArrayEquals(flat(original), flat(state), mode + " step " + step + ": flag 0 must not write the state");
        }
        assertEquals(node, Nd4j.getRandom().nodeState(), "reading state must not consume random state");
        DspPlanCompilation.requireCompiled(sd.dsp(), "gated_delta_rule commit flag 0 " + mode);
    }

    @ParameterizedTest(name = "{0}")
    @MethodSource("modes")
    @DisplayName("Constant inputs: the committing slot stays live and its state variable advances")
    public void testConstantInputsNeverFreezeTheCommittingSlot(GraphExecutionMode mode) {
        Random rng = new Random(20261015L);
        sd = newSameDiff(mode);
        Map<String, INDArray> fixed = stepInputs(rng);
        INDArray initial = random(rng, 1f, 1, H, DK, DV);
        INDArray flag = Nd4j.scalar(DataType.INT, 1);
        // Every gated_delta_rule input is a constant or a variable; only the add reads a
        // placeholder. Flag at input 6 (no actualLen): the first guarded write group.
        SDVariable state = sd.var("state", initial.dup());
        SDVariable activation = new GatedDeltaRule(sd, sd.constant("q", fixed.get("q")), sd.constant("k", fixed.get("k")),
                sd.constant("v", fixed.get("v")), sd.constant("beta", fixed.get("beta")),
                sd.constant("gate", fixed.get("gate")), state, null, sd.constant("flag", flag)).outputVariables()[0];
        SDVariable y = activation.add("y", sd.placeHolder("x", DataType.FLOAT, 1, 1, H, DV));

        INDArray reference = initial.dup();
        INDArray x = Nd4j.zeros(DataType.FLOAT, 1, 1, H, DV);
        long node = Nd4j.getRandom().nodeState();
        float[] previous = null;
        for (int step = 0; step < STEPS; step++) {
            INDArray expected = Nd4j.exec(new GatedDeltaRule(fixed.get("q"), fixed.get("k"), fixed.get("v"),
                    fixed.get("beta"), fixed.get("gate"), reference, null, flag))[0];
            INDArray actual = sd.output(Collections.singletonMap("x", x), y.name()).get(y.name());
            assertClose(expected, actual, mode + " step " + step + " activation");
            assertClose(reference, sd.getArrForVarName(state.name()), mode + " step " + step + " committed state variable");
            float[] current = flat(actual);
            if (previous != null) {
                assertFalse(Arrays.equals(previous, current), mode + " step " + step
                        + " repeated the previous activation: the plan froze the committing slot");
            }
            previous = current;
        }
        assertEquals(node, Nd4j.getRandom().nodeState(), "committing state must not consume random state");
        DspPlanCompilation.requireCompiled(sd.dsp(), "gated_delta_rule commit with constant inputs " + mode);
    }

    private static boolean cuda() {
        return Nd4j.backends().isCudaAvailable();
    }

    private static SameDiff newSameDiff(GraphExecutionMode mode) {
        SameDiff created = SameDiff.create();
        created.setDspAutoCompileEnabled(true);
        created.setDspNativeAutoCompileEnabled(true);
        created.setGraphExecutionMode(mode);
        return created;
    }

    /** Decode form: stateIn, actualLen and the flag (input 7), every input a placeholder. */
    private SDVariable[] decodeGraph() {
        SDVariable q = sd.placeHolder("q", DataType.FLOAT, 1, 1, H, DK);
        SDVariable k = sd.placeHolder("k", DataType.FLOAT, 1, 1, H, DK);
        SDVariable v = sd.placeHolder("v", DataType.FLOAT, 1, 1, H, DV);
        SDVariable beta = sd.placeHolder("beta", DataType.FLOAT, 1, 1, H);
        SDVariable gate = sd.placeHolder("gate", DataType.FLOAT, 1, 1, H);
        SDVariable state = sd.placeHolder("state", DataType.FLOAT, 1, H, DK, DV);
        SDVariable len = sd.placeHolder("len", DataType.INT64);
        SDVariable flag = sd.placeHolder("flag", DataType.INT);
        return new GatedDeltaRule(sd, q, k, v, beta, gate, state, len, flag).outputVariables();
    }

    private static Map<String, INDArray> stepInputs(Random rng) {
        Map<String, INDArray> inputs = new LinkedHashMap<>();
        inputs.put("q", random(rng, 1f, 1, 1, H, DK));
        inputs.put("k", random(rng, 0.2f, 1, 1, H, DK));
        inputs.put("v", random(rng, 4f, 1, 1, H, DV));
        float[] beta = new float[H];
        for (int i = 0; i < H; i++) beta[i] = rng.nextFloat();
        inputs.put("beta", Nd4j.create(beta, new long[]{1, 1, H}, 'c'));
        inputs.put("gate", random(rng, 0.1f, 1, 1, H).subi(0.2));
        return inputs;
    }

    /**
     * On CUDA the segment holding the committing op must replay (strictly under CUDA_GRAPHS; under
     * AUTO whenever the native resolver gave it a replay handle), so replay publication of the
     * written state is what the per-step comparisons checked. The measured window must not add a
     * plan host wait or a process-wide generator read-back.
     */
    private void requireCommitSegmentReplayed(GraphExecutionMode mode, String statsBefore) {
        if (!cuda()) return;
        String statsAfter = captureStats();
        assertEquals(counter(statsBefore, "rngHostSyncs"), counter(statsAfter, "rngHostSyncs"), statsAfter);
        String json = Nd4j.getNativeOps().getPlanSegmentsSummaryJson(DspPlanAssertions.getPlanHandleForQuery(sd));
        for (JsonElement element : new JsonParser().parse(json).getAsJsonArray()) {
            JsonObject segment = element.getAsJsonObject();
            JsonObject ops = segment.getAsJsonObject("ops");
            if (ops == null || !ops.has("gated_delta_rule")) continue;
            assertFalse(segment.get("compilationFailed").getAsBoolean(), segment.toString());
            boolean replayed = segment.get("hasReplayHandle").getAsBoolean();
            if (mode == GraphExecutionMode.CUDA_GRAPHS) {
                assertTrue(segment.get("isCapturable").getAsBoolean(), segment.toString());
                assertTrue(replayed, segment.toString());
                assertEquals(counter(statsBefore, "hostWaits"), counter(statsAfter, "hostWaits"), statsAfter);
            }
            if (replayed) {
                int index = segment.get("index").getAsInt();
                assertTrue(DspPlanAssertions.getSegmentReplayCount(sd, index) > 0,
                        "the committing segment must reach device replay: " + segment);
            }
            return;
        }
        throw new AssertionError("gated_delta_rule segment not found: " + json);
    }

    private String captureStats() {
        return cuda() ? Nd4j.getNativeOps().getPlanCaptureStats(DspPlanAssertions.getPlanHandleForQuery(sd)) : "";
    }

    private static long counter(String stats, String key) {
        String prefix = key + "=";
        for (String field : stats.split("\\|"))
            if (field.startsWith(prefix)) return Long.parseLong(field.substring(prefix.length()));
        throw new AssertionError("missing " + key + " in capture stats: " + stats);
    }

    private static INDArray random(Random rng, float scale, long... shape) {
        long n = 1;
        for (long d : shape) n *= d;
        float[] values = new float[(int) n];
        for (int i = 0; i < values.length; i++) values[i] = (rng.nextFloat() * 2f - 1f) * scale;
        return Nd4j.create(values, shape, 'c');
    }

    private static void assertClose(INDArray expected, INDArray actual, String message) {
        assertArrayEquals(expected.shape(), actual.shape(), message + " shape");
        float[] e = flat(expected);
        float[] a = flat(actual);
        for (int i = 0; i < e.length; i++) {
            assertEquals(e[i], a[i], 1e-5f + 1e-4f * Math.abs(e[i]),
                    message + " at " + i + ": expected " + e[i] + " got " + a[i]);
        }
    }

    private static float[] flat(INDArray array) {
        return array.castTo(DataType.FLOAT).dup('c').data().asFloat();
    }
}
