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
package org.eclipse.deeplearning4j.nd4j.backends;

import lombok.extern.slf4j.Slf4j;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.execution.DynamicShapePlanExecutor;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.device.DeviceType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.impl.transforms.custom.AutoregressiveDecode;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.nativeblas.MultiBackendNativeOpsHolder;
import org.nd4j.nativeblas.NativeOps;
import org.nd4j.nativeblas.NativeOpsHolder;

import java.util.ArrayList;
import java.util.Collections;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertSame;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Per-decode-step submission structure of the Vulkan DSP, borrowed from the CUDA replay design:
 * a decode step enqueues every segment replay, its parameter uploads and the sampler stages on one
 * in-order queue, and the host blocks exactly once per step, at the sampled-token readback.
 *
 * <p>Vulkan realizes that as one {@code vkQueueSubmit} per step (every submission of the step
 * joins the device's deferred batch, flushed by the readback's wait) and one host wait per step.
 * The counters come from {@code getPlanCaptureStats} ({@code vkQueueSubmits=}, {@code hostWaits=},
 * {@code deferredFlushes=}, {@code deferredEntries=}, {@code replayBarriers=}), summed over the
 * devices the plan's replay handles run on. They are cumulative per device, so the per-step cost
 * is measured as the difference between a long and a short decode session on the same plan: the
 * fixed per-session cost (decode setup, final output transfers) cancels.</p>
 *
 * <p>Run:</p>
 * <pre>
 *   cd /home/agibsonccc/Documents/GitHub/deeplearning4j/platform-tests
 *   /home/agibsonccc/dev-apps/mvn/bin/mvn test -Ptest-vulkan \
 *     -Dtest=VulkanReplaySubmitStructureTest 2&gt;&amp;1 | tee /tmp/vulkan-replay-submit-structure.log
 * </pre>
 */
@Slf4j
@Tag(TagNames.VULKAN)
@DisplayName("Vulkan DSP: one queue submit and one host wait per decode step")
public class VulkanReplaySubmitStructureTest {

    private static final int BASE_TARGET_POSITION = 1;
    private static final int CACHE = 16;
    private static final int PROMPT_TOKEN = 1;
    private static final int VOCAB = 1009;
    private static final int SHORT_STEPS = 4;
    private static final int LONG_STEPS = 12;

    private static NativeOps nativeOps;

    @BeforeAll
    static void setup() {
        assertNotNull(Nd4j.getBackend(), "The Vulkan test profile did not initialize an ND4J backend");
        NativeOps activeOps = NativeOpsHolder.getInstance().getDeviceNativeOps();
        assertNotNull(activeOps, "The Vulkan test profile did not initialize NativeOps");
        nativeOps = MultiBackendNativeOpsHolder.getInstance().getOpsForDeviceType(DeviceType.VULKAN_GPU);
        assertNotNull(nativeOps, "No Vulkan NativeOps binding is registered; this suite must run on the Vulkan backend");
        assertSame(activeOps, nativeOps,
                "NativeOpsHolder and the multi-backend registry must share one Vulkan binding");
    }

    @Test
    @DisplayName("decode step = 1 vkQueueSubmit + 1 host wait, independent of the step count")
    void decodeStepIsOneSubmitAndOneHostWait() {
        float[] logits = new float[VOCAB];
        for (int v = 0; v < VOCAB; v++) logits[v] = -8f + (v * 37 % 49) / 8f;
        logits[17] = 3f;
        logits[600] = 2.5f;
        logits[VOCAB - 1] = 2f;

        try (DecodePlan plan = new DecodePlan(logits)) {
            // Warm-up session: captures every segment and compiles the sampler pipelines, so the
            // measured sessions below are steady-state replays only.
            runDecode(plan, LONG_STEPS);

            Map<String, Long> before = stats(plan);
            assertTrue(before.containsKey("vkQueueSubmits") && before.containsKey("hostWaits"),
                    "getPlanCaptureStats does not expose the Vulkan submission counters: " + raw(plan));
            assertTrue(before.getOrDefault("submitDevices", 0L) >= 1,
                    "the plan has no replay handle on any Vulkan device after warm-up: " + raw(plan));
            assertTrue(before.getOrDefault("capturedSegments", 0L) >= 1,
                    "the plan captured no segment, so no replay is measured: " + raw(plan));

            int shortCompletedSteps = runDecode(plan, SHORT_STEPS);
            Map<String, Long> afterShort = stats(plan);
            int longCompletedSteps = runDecode(plan, LONG_STEPS);
            Map<String, Long> afterLong = stats(plan);

            // Keep the complete session interval: reset/setup, execution, result
            // reads, and fixture/result retirement all remain in native counters.
            // Do not prime with commit() or narrow the snapshots to exec-only.
            Map<String, Long> shortCost = delta(before, afterShort);
            Map<String, Long> longCost = delta(afterShort, afterLong);
            int extraSteps = longCompletedSteps - shortCompletedSteps;
            assertTrue(extraSteps > 0, "long session completed no extra steps");
            long submitsPerStepTotal = longCost.get("vkQueueSubmits") - shortCost.get("vkQueueSubmits");
            long waitsPerStepTotal = longCost.get("hostWaits") - shortCost.get("hostWaits");
            long flushesPerStepTotal = longCost.get("deferredFlushes") - shortCost.get("deferredFlushes");
            long entriesPerStepTotal = longCost.get("deferredEntries") - shortCost.get("deferredEntries");
            long barriersPerStepTotal = longCost.get("replayBarriers") - shortCost.get("replayBarriers");

            String report = "segments=" + afterLong.get("capturedSegments")
                    + " short(" + shortCompletedSteps + " completed steps)=" + shortCost
                    + " long(" + longCompletedSteps + " completed steps)=" + longCost
                    + " raw=" + raw(plan);
            log.info("[VulkanReplaySubmitStructure] {} -> per step: submits={} waits={} flushes={} "
                            + "batchedSubmissions={} replayBarriers={}",
                    report, submitsPerStepTotal / (double) extraSteps,
                    waitsPerStepTotal / (double) extraSteps, flushesPerStepTotal / (double) extraSteps,
                    entriesPerStepTotal / (double) extraSteps, barriersPerStepTotal / (double) extraSteps);

            assertEquals(extraSteps, waitsPerStepTotal,
                    "every decode step must block the host exactly once (the token readback): " + report);
            assertEquals(extraSteps, submitsPerStepTotal,
                    "every decode step must reach the queue as exactly one vkQueueSubmit: " + report);
            assertEquals(extraSteps, flushesPerStepTotal,
                    "every decode step must be one deferred-batch flush: " + report);
            assertTrue(entriesPerStepTotal >= 2L * extraSteps,
                    "a decode step must batch at least the plan replay and the sampler into its one "
                            + "submit: " + report);
        }
    }

    // =====================================================================================
    // Harness
    // =====================================================================================

    private static int runDecode(DecodePlan plan, int steps) {
        assertTrue(BASE_TARGET_POSITION + steps < CACHE, "fixture: decode would overrun the mask");
        plan.resetInputs();
        try (INDArray embeddings = Nd4j.zeros(DataType.FLOAT, 1, 1, 1);
             INDArray table = Nd4j.ones(DataType.FLOAT, 2, 1);
             INDArray positions = Nd4j.valueArrayOf(new long[]{1, 1}, BASE_TARGET_POSITION, DataType.INT64)) {
            AutoregressiveDecode op = new AutoregressiveDecode(
                    embeddings, table, plan.input("ids"), plan.input("mask"), positions,
                    null, plan.executor.getNativePlanHandle(), plan.executor.getCachedOpContext(),
                    plan.executor.getCurrentPlan().getExternalInputKeys().length, plan.outputs.size(),
                    -1, -1, plan.ext("mask"), -1, plan.ext("ids"), plan.out("logits"),
                    -1, plan.ext("position"), plan.ext("cache_position"),
                    new int[0], new int[0], new int[0], new int[0], new int[0], new int[0],
                    steps, -1, 0, BASE_TARGET_POSITION,
                    0.9, 40, 0.9, 1.0, Collections.<Integer>emptySet());
            // minNewTokens == steps and no stop ids: the session always runs exactly `steps` steps.
            op.withSamplingPolicy(0.0, 0.0, 0.0, steps, 0, 1234L);
            INDArray[] result = Nd4j.getExecutioner().exec(op);
            try {
                int completedSteps = (int) result[1].getLong(0);
                assertEquals(steps, completedSteps, "decode session length");
                for (int s = 0; s < steps; s++) {
                    long token = result[0].getLong(s);
                    assertTrue(token >= 0 && token < VOCAB, "step " + s + ": token out of range " + token);
                }
                return completedSteps;
            } finally {
                for (INDArray a : result) {
                    if (a != null && a.closeable()) a.close();
                }
            }
        }
    }

    private static String raw(DecodePlan plan) {
        return nativeOps.getPlanCaptureStats(plan.executor.getNativePlanHandle());
    }

    /** {@code key=value} pairs of getPlanCaptureStats with integral values. */
    private static Map<String, Long> stats(DecodePlan plan) {
        String text = raw(plan);
        assertNotNull(text, "getPlanCaptureStats returned null");
        Map<String, Long> values = new HashMap<>();
        for (String token : text.trim().split("\\s+")) {
            int eq = token.indexOf('=');
            if (eq <= 0) continue;
            try {
                values.put(token.substring(0, eq), Long.parseLong(token.substring(eq + 1)));
            } catch (NumberFormatException nonIntegral) {
                // totalCaptureMs is fractional and not a submission counter.
            }
        }
        return values;
    }

    private static Map<String, Long> delta(Map<String, Long> from, Map<String, Long> to) {
        Map<String, Long> d = new LinkedHashMap<>();
        for (String key : new String[]{"vkQueueSubmits", "hostWaits", "deferredFlushes",
                "deferredEntries", "replayBarriers"}) {
            assertTrue(from.containsKey(key) && to.containsKey(key), "missing counter " + key);
            d.put(key, to.get(key) - from.get(key));
        }
        return d;
    }

    /**
     * W=1 scalar decode target: echo outputs keep every decode input in the plan's external-input
     * list, and the logits row is COMPUTED ({@code ids * 0 + constant}) so the in-place sampler
     * stages never write into the graph constant.
     */
    private static final class DecodePlan implements AutoCloseable {
        private final SameDiff graph = SameDiff.create();
        private final Map<String, INDArray> inputs = new LinkedHashMap<>();
        private final Map<String, INDArray> initial = new LinkedHashMap<>();
        private final List<String> outputs = new ArrayList<>();
        private final DynamicShapePlanExecutor executor;

        private DecodePlan(float[] logitsRow) {
            int vocab = logitsRow.length;
            SDVariable ids = placeholder("ids", Nd4j.valueArrayOf(new long[]{1, 1}, PROMPT_TOKEN, DataType.INT64));
            output(ids.add("ids_echo", 1));
            INDArray mask = Nd4j.valueArrayOf(new long[]{1, 1, 1, CACHE}, -Float.MAX_VALUE, DataType.FLOAT);
            for (int k = 0; k < BASE_TARGET_POSITION; k++) mask.putScalar(new long[]{0, 0, 0, k}, 0);
            output(placeholder("mask", mask).add("mask_echo", 1));
            output(placeholder("position", Nd4j.valueArrayOf(new long[]{1}, BASE_TARGET_POSITION, DataType.INT64))
                    .add("position_echo", 1));
            output(placeholder("cache_position", Nd4j.valueArrayOf(new long[]{1}, BASE_TARGET_POSITION, DataType.INT64))
                    .add("cache_echo", 1));
            output(placeholder("actual_length", Nd4j.ones(DataType.INT64, 1)).add("len_echo", 1));
            SDVariable zero = ids.castTo(DataType.FLOAT).mul(0).reshape(1, 1, 1);
            SDVariable raw = zero.add(graph.constant(Nd4j.create(logitsRow.clone(), new long[]{1, 1, vocab})));
            SDVariable scaled = raw.mul(1.0).add(0.0);
            output(graph.reshape("logits", scaled, 1, 1, vocab));
            graph.setDspAutoCompileEnabled(true);
            graph.setDspNativeAutoCompileEnabled(true);
            for (int i = 0; i < 8; i++) graph.output(inputs, outputs.toArray(new String[0]));
            executor = graph.getOrCreateSession().getDynamicShapePlanExecutor();
            assertNotNull(executor);
            assertNotNull(executor.getNativePlanHandle());
            assertFalse(executor.getNativePlanHandle().isNull());
        }

        private SDVariable placeholder(String name, INDArray value) {
            inputs.put(name, value);
            initial.put(name, value.dup());
            return graph.placeHolder(name, value.dataType(), value.shape());
        }

        /** The decode loop mutates ids/mask/positions in place; restore them before every session. */
        private void resetInputs() {
            for (Map.Entry<String, INDArray> e : initial.entrySet()) inputs.get(e.getKey()).assign(e.getValue());
        }

        private void output(SDVariable value) { outputs.add(value.name()); }
        private INDArray input(String name) { return inputs.get(name); }
        private int ext(String name) {
            int index = executor.findExternalInputIndex(name);
            assertTrue(index >= 0, "missing input " + name);
            return index;
        }
        private int out(String name) {
            int index = executor.findOutputIndex(name);
            assertTrue(index >= 0, "missing output " + name);
            return index;
        }
        @Override public void close() { graph.close(); }
    }
}
