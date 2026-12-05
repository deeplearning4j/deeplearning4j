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
import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import java.util.Arrays;
import org.bytedeco.javacpp.Pointer;
import org.bytedeco.javacpp.BytePointer;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.execution.DynamicShapePlan;
import org.nd4j.autodiff.samediff.execution.DynamicShapePlanExecutor;
import org.nd4j.autodiff.samediff.execution.DynamicShapeSlot;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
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
import static org.junit.jupiter.api.Assumptions.assumeTrue;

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
    private static final int EAGER_REPEATS = 200;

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
            // Warm-up sessions: capture every segment and compile the sampler pipelines, and build
            // the state that is created once per result shape (the token output's shape buffer)
            // for BOTH measured lengths, so the measured sessions below are steady-state replays
            // only. A length first seen inside a measured session pays that one-time cost there,
            // and the fixed per-session cost no longer cancels.
            runDecode(plan, SHORT_STEPS);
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


    @Test
    @DisplayName("device uploads/copies/fills and allocation retirement never block the host")
    void deviceTransfersAndRetirementDoNotWaitForHost() {
        final int bytes = 4099; // odd-size transport must preserve every byte
        final int device = nativeOps.getDevice();
        try (DecodePlan plan = new DecodePlan(new float[]{1, 2, 3});
             BytePointer source = new BytePointer(bytes);
             BytePointer result = new BytePointer(bytes)) {
            Pointer input = nativeOps.mallocDevice(bytes, device, 0);
            Pointer output = nativeOps.mallocDevice(bytes, device, 0);
            assertNotNull(input);
            assertNotNull(output);
            assertFalse(input.isNull());
            assertFalse(output.isNull());
            try {
                Map<String, Long> initialStats = stats(plan);
                assertTrue(initialStats.getOrDefault("submitDevices", 0L) >= 1,
                        "counter fixture has no Vulkan device: " + raw(plan));
                assertTrue(initialStats.getOrDefault("capturedSegments", 0L) >= 1,
                        "counter fixture has no captured segment: " + raw(plan));
                long before = initialStats.get("hostWaits");
                for (int step = 0; step < 16; step++) {
                    for (int i = 0; i < bytes; i++) source.put(i, (byte) (i * 37 + step));
                    assertEquals(1, nativeOps.memcpySync(input, source, bytes, 1, null));
                    assertEquals(1, nativeOps.memcpySync(output, input, bytes, 3, null));
                    // Neither a source overwrite nor its retirement may race the queued reader.
                    assertEquals(1, nativeOps.memsetSync(input, 0x17, bytes, 0, null));
                }
                assertEquals(1, nativeOps.freeDevice(input, device));
                input = null;
                long after = stats(plan).get("hostWaits");
                assertEquals(0L, after - before,
                        "H2D/D2D/fill/free introduced a host wait before the explicit readback: " + raw(plan));
                assertEquals(1, nativeOps.memcpySync(result, output, bytes, 2, null));
                for (int i = 0; i < bytes; i++) {
                    assertEquals((byte) (i * 37 + 15), result.get(i), "transport byte " + i);
                }
            } finally {
                if (input != null) assertEquals(1, nativeOps.freeDevice(input, device));
                assertEquals(1, nativeOps.freeDevice(output, device));
            }
        }
    }

    @Test
    @DisplayName("shape/TAD metadata publication and eager device work never wait for host completion")
    void metadataAndEagerDeviceWorkDoNotWaitForHost() {
        try (DecodePlan plan = new DecodePlan(new float[]{1, 2, 3})) {
            assertTrue(stats(plan).getOrDefault("submitDevices", 0L) >= 1,
                    "counter fixture has no Vulkan replay handle");
            // Every synchronisation request past the last one counts as a host wait, whether or not
            // it blocks, so the repeats cover many allocation and release interleavings rather than
            // a timing window. Closing an array or an op context is not a host read: the native
            // release is ordered behind the queued work, so it belongs in the window.
            long before = stats(plan).get("hostWaits");
            for (int i = 0; i < EAGER_REPEATS; i++) {
                try (INDArray left = Nd4j.create(DataType.FLOAT, 29, 37);
                     INDArray right = Nd4j.create(DataType.FLOAT, 29, 37)) {
                    left.assign(2.0);
                    right.assign(3.0);
                    left.add(right).close();
                }
            }
            assertEquals(0L, stats(plan).get("hostWaits") - before,
                    "eager ops or their releases blocked " + EAGER_REPEATS + " repeats with no host read: "
                            + raw(plan));

            before = stats(plan).get("hostWaits");
            try (INDArray left = Nd4j.create(DataType.FLOAT, 29, 37);
                 INDArray right = Nd4j.create(DataType.FLOAT, 29, 37)) {
                left.assign(2.0);
                right.assign(3.0);
                try (INDArray sum = left.add(right)) {
                    long after = stats(plan).get("hostWaits");
                    assertEquals(0L, after - before,
                            "metadata upload/eager op blocked before the explicit host read: " + raw(plan));
                    assertEquals(5.0f, sum.getFloat(0), 0.0f);
                }
            }
        }
    }

    @Test
    @DisplayName("peer/non-peer transport preserves WAR and lifetimes without per-chunk host waits")
    void crossDeviceTransportAndSourceReuseDoNotWaitForHost() {
        assumeTrue(nativeOps.getAvailableDevices() >= 2, "requires two real Vulkan devices");
        final int caller = nativeOps.getDevice();
        final int peer = caller == 0 ? 1 : 0;
        final int bytes = (24 << 20) + 3; // four chunks: wraps both bounded staging slots
        try (DecodePlan callerStats = new DecodePlan(new float[]{1, 2, 3});
             BytePointer result = new BytePointer(bytes)) {
            assertEquals(1, nativeOps.setDevice(peer));
            try (DecodePlan peerStats = new DecodePlan(new float[]{1, 2, 3})) {
                assertEquals(1, nativeOps.setDevice(caller));
                Pointer source = nativeOps.mallocDevice(bytes, caller, 0);
                Pointer target = nativeOps.mallocDevice(bytes, peer, 0);
                assertNotNull(source);
                assertNotNull(target);
                assertFalse(source.isNull());
                assertFalse(target.isNull());
                try {
                    assertTrue(stats(callerStats).getOrDefault("submitDevices", 0L) >= 1,
                            "caller counter fixture has no Vulkan replay handle");
                    assertTrue(stats(peerStats).getOrDefault("submitDevices", 0L) >= 1,
                            "peer counter fixture has no Vulkan replay handle");
                    long before = stats(callerStats).get("hostWaits") + stats(peerStats).get("hostWaits");
                    assertEquals(1, nativeOps.memsetSync(source, 0x29, bytes, 0, null));
                    assertEquals(1, nativeOps.memcpyAsync(target, source, bytes, 3, null));
                    assertEquals(1, nativeOps.memsetSync(source, 0x17, bytes, 0, null));
                    assertEquals(1, nativeOps.memcpyAsync(source, target, bytes, 3, null));
                    assertEquals(1, nativeOps.freeDevice(target, peer));
                    target = null;
                    long after = stats(callerStats).get("hostWaits") + stats(peerStats).get("hostWaits");
                    assertEquals(0L, after - before,
                            "cross-device staging/source reuse/retirement blocked the host");
                    assertEquals(1, nativeOps.memcpySync(result, source, bytes, 2, null));
                    byte[] actual = new byte[bytes];
                    byte[] expected = new byte[bytes];
                    result.get(actual);
                    Arrays.fill(expected, (byte) 0x29);
                    assertArrayEquals(expected, actual, "cross-device transport changed bytes");
                } finally {
                    if (target != null) assertEquals(1, nativeOps.freeDevice(target, peer));
                    assertEquals(1, nativeOps.freeDevice(source, caller));
                }
            } finally {
                assertEquals(1, nativeOps.setDevice(caller));
            }
        }
    }

    /**
     * The execution's deferred window belongs to the plan's own device. A segment placed on another
     * device binds that device for its run, and must batch there the same way: its replay and
     * uploads join the bound device's deferred batch instead of each taking a fence and a
     * {@code vkQueueSubmit} of its own. The peer device's counters are read through a fixture plan
     * that lives only on the peer, so the caller device's batch cannot satisfy the assertions.
     */
    @Test
    @DisplayName("a segment placed on a second device batches its submissions on that device")
    void segmentOnSecondDeviceJoinsThatDevicesDeferredBatch() {
        assumeTrue(nativeOps.getAvailableDevices() >= 2, "requires two real Vulkan devices");
        final int caller = nativeOps.getDevice();
        final int peer = caller == 0 ? 1 : 0;
        final int m = 4, k = 8, n = 4;
        final int warmups = 8;
        final int replays = 8;
        boolean originalDsp = InferenceSession.isDynamicShapePlanEnabled();
        assertEquals(1, nativeOps.setDevice(peer));
        try (DecodePlan peerStats = new DecodePlan(new float[]{1, 2, 3});
             SameDiff sd = SameDiff.create()) {
            assertEquals(1, nativeOps.setDevice(caller));
            InferenceSession.setDynamicShapePlanEnabled(true);
            assertTrue(stats(peerStats).getOrDefault("submitDevices", 0L) >= 1,
                    "peer counter fixture has no Vulkan replay handle: " + raw(peerStats));

            float[] weights = new float[k * n];
            for (int i = 0; i < weights.length; i++) weights[i] = (i % (n + 1) == 0) ? 1.0f : 0.0f;
            SDVariable a = sd.placeHolder("a", DataType.FLOAT, m, k);
            SDVariable b = sd.var("b", Nd4j.create(weights, new long[]{k, n}));
            SDVariable bias = sd.var("bias", Nd4j.valueArrayOf(new long[]{m, n}, 0.5f, DataType.FLOAT));
            SDVariable first = sd.mmul("first", a, b);
            SDVariable scaled = first.add("scaled", bias);
            scaled.add("out", 1.0);

            // "first"/"scaled" run on the peer; "out" runs on the caller's device.
            DynamicShapePlan plan = sd.compileDynamicShapePlan("out");
            plan.assignDevices(Map.of(caller, 1L, peer, 1L));
            for (DynamicShapeSlot slot : plan.getSlots()) {
                List<String> produced = Arrays.asList(slot.getOutputVarNames());
                slot.setTargetDeviceId(produced.contains("first") || produced.contains("scaled") ? peer : caller);
            }
            sd.compileNativeDynamicShapePlan("out");

            Map<String, Long> before = null;
            for (int iteration = 0; iteration < warmups + replays; iteration++) {
                // Warm-up iterations capture both segments; only steady replays are measured.
                if (iteration == warmups) before = stats(peerStats);
                float[] input = new float[m * k];
                for (int i = 0; i < input.length; i++) input[i] = iteration * 10f + i * 0.5f;
                Map<String, INDArray> inputs = new LinkedHashMap<>();
                inputs.put("a", Nd4j.create(input, new long[]{m, k}));
                INDArray actual = sd.output(inputs, "out").get("out");
                assertNotNull(actual, "split plan returned no output at iteration " + iteration);
                float[] values = actual.toFloatVector();
                assertEquals(m * n, values.length, "split plan output length at iteration " + iteration);
                for (int row = 0; row < m; row++) {
                    for (int col = 0; col < n; col++) {
                        float expected = 1.5f;
                        for (int inner = 0; inner < k; inner++) {
                            expected += input[row * k + inner] * weights[inner * n + col];
                        }
                        assertEquals(expected, values[row * n + col], 1e-4f,
                                "split plan output [" + row + "," + col + "] at iteration " + iteration);
                    }
                }
            }
            Map<String, Long> cost = delta(before, stats(peerStats));
            log.info("[VulkanReplaySubmitStructure] peer device {} over {} split-plan replays: {}",
                    peer, replays, cost);
            assertTrue(cost.get("deferredEntries") > 0,
                    "no submission of the segment placed on device " + peer + " joined that device's "
                            + "deferred batch: every one took its own fence and vkQueueSubmit: " + cost);
            assertTrue(cost.get("deferredFlushes") > 0,
                    "device " + peer + " never flushed a deferred batch for its segment: " + cost);
            assertTrue(cost.get("deferredFlushes") <= cost.get("vkQueueSubmits"),
                    "every deferred batch of device " + peer + " must reach its queue: " + cost);
        } finally {
            assertEquals(1, nativeOps.setDevice(caller));
            InferenceSession.setDynamicShapePlanEnabled(originalDsp);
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
