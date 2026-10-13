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
import org.nd4j.autodiff.samediff.execution.DspHandle;
import org.nd4j.autodiff.samediff.execution.DspPlanAssertions;
import org.nd4j.autodiff.samediff.execution.DynamicShapePlan;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.device.DeviceType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.nativeblas.MultiBackendNativeOpsHolder;
import org.nd4j.nativeblas.NativeOps;
import org.nd4j.nativeblas.NativeOpsHolder;

import java.util.Arrays;
import java.util.Collections;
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
 * Proves that a multi-slot Vulkan {@code DynamicShapePlan} can be split across two
 * real Vulkan devices (no single-device pin) and still produce correct results,
 * exercising {@code NativeDynamicShapePlan::platformMigrateSegmentInputs} /
 * {@code platformCleanupMigratedInputs} for all three input kinds that used to throw
 * ("caller affinity replication is required" / "internal segment peer migration is
 * unsupported") whenever the two devices were not a peer-capable pair. Below, "device 0"
 * is the caller's device (the {@link VulkanTestDevices} selection) and "device 1" is the
 * first other enumerated device:
 *
 * <ol>
 *   <li>an internal segment output ("scaled") produced on device 1 and consumed by a
 *       segment targeting device 0;</li>
 *   <li>read-only external inputs ("a" a placeholder, "b" a constant) that live on
 *       device 0 (the caller's device) and are consumed by a segment targeting
 *       device 1;</li>
 *   <li>a writable external variable ("state", marked with
 *       {@link DspHandle#markVariable(String)} after the first execution, as a
 *       training caller marks optimizer-updated weights) that also lives on
 *       device 0 and is consumed by the device-1 segment.</li>
 * </ol>
 *
 * A second placement reverses the split: the producers run on the caller's device 0
 * and "out" on device 1, so the internal input moves 0 to 1 and the requested output
 * returns from device 1 to the caller's device. Both placements run until the plan
 * replays, covering the frozen fast path split across devices as well.
 *
 * The test does not special-case peer vs. non-peer device pairs: the native
 * migration dispatch ({@code vulkanCopyAcrossDevices}) picks direct
 * (peer) vs. through-host copy based on
 * {@code VulkanExecutionStream::canReadDirectly} internally, so a single
 * cross-device pair exercises whichever relationship devices 0 and 1 actually have
 * on the machine running the test. On hardware where they are not peers this is the
 * minimum required non-peer case; on hardware where they are peers, the same test
 * still validates the (shorter) peer path.
 *
 * Modeled after {@code VulkanKernelEmitterStrictReplayTest} (Vulkan binding reached
 * through the backend-neutral {@link NativeOps} interface) and
 * {@code DspMultiGpuShardingTest} (explicit
 * {@code plan.assignDevices(...)} + per-slot {@code setTargetDeviceId(...)} to force
 * a real multi-device split instead of the single-device pin used by
 * {@code VulkanReplayEquivalenceTest}/{@code VulkanKernelEmitterStrictReplayTest}).
 *
 * Reference values are computed with plain Java arithmetic (no ND4J/Vulkan call at
 * all), the same "manual CPU oracle" convention already used by
 * {@code VulkanReplayEquivalenceTest} for its more intricate eager cases, so the
 * check does not depend on the correctness of any other ND4J execution path.
 */
@Slf4j
@Tag(TagNames.VULKAN)
@DisplayName("Vulkan DSP cross-device (non-peer-capable) segment input migration")
public class VulkanMultiDeviceMigrationTest {

    private static final String VULKAN_BINDINGS_CLASS = "org.nd4j.linalg.vulkan.bindings.Nd4jVulkan";

    private static NativeOps nativeOps;
    private static int deviceCount;
    /** The caller's device: the {@link VulkanTestDevices} selection. */
    private static int callerDevice = -1;
    /** The non-owning device: the first enumerated device other than {@link #callerDevice}. */
    private static int peerDevice = -1;

    @BeforeAll
    static void setup() {
        assertNotNull(Nd4j.getBackend(), "The Vulkan test profile did not initialize an ND4J backend");
        NativeOps activeOps = NativeOpsHolder.getInstance().getDeviceNativeOps();
        assertNotNull(activeOps, "The Vulkan test profile did not initialize NativeOps");
        assertEquals(VULKAN_BINDINGS_CLASS, activeOps.getClass().getName(),
                "The cross-device migration test must run through the Vulkan backend");
        nativeOps = MultiBackendNativeOpsHolder.getInstance().getOpsForDeviceType(DeviceType.VULKAN_GPU);
        assertSame(activeOps, nativeOps,
                "NativeOpsHolder and the multi-backend registry must share one Vulkan binding");

        deviceCount = nativeOps.getAvailableDevices();
        for (int deviceId : VulkanTestDevices.deviceIds(nativeOps)) {
            log.info("Vulkan device[{}]: '{}'", deviceId, nativeOps.getDeviceName(deviceId));
        }
        VulkanTestDevices.Selection selection = VulkanTestDevices.select(nativeOps);
        if (selection != null) {
            callerDevice = selection.deviceId();
            for (int deviceId : VulkanTestDevices.deviceIds(nativeOps)) {
                if (deviceId != callerDevice) {
                    peerDevice = deviceId;
                    break;
                }
            }
        }
        log.info("Cross-device pair: caller device {}, non-owning device {}", callerDevice, peerDevice);
    }

    private static void setDevice(int deviceId) {
        assertEquals(1, nativeOps.setDevice(deviceId), "setDevice(" + deviceId + ") failed");
    }

    private static void requireTwoVulkanDevices() {
        assumeTrue(deviceCount >= 2,
                "requires at least two Vulkan devices; getAvailableDevices()=" + deviceCount);
        assertTrue(callerDevice >= 0 && peerDevice >= 0 && callerDevice != peerDevice,
                "two distinct Vulkan devices must be selected; caller=" + callerDevice + " peer=" + peerDevice);
    }

    /**
     * Pure-Java reference for {@code ((a @ b) + state) + 1.0}, matching the graph
     * built below. No ND4J/Vulkan call is involved so this does not share any
     * failure mode with the code under test.
     */
    private static float[] referenceOutput(float[] a, float[] b, float[] state, int m, int k, int n) {
        float[] out = new float[m * n];
        for (int row = 0; row < m; row++) {
            for (int col = 0; col < n; col++) {
                float sum = 0f;
                for (int inner = 0; inner < k; inner++) {
                    sum += a[row * k + inner] * b[inner * n + col];
                }
                out[row * n + col] = sum + state[row * n + col] + 1.0f;
            }
        }
        return out;
    }

    private static void assertWithinTolerance(float[] expected, float[] actual, float tol, String msg) {
        assertEquals(expected.length, actual.length, msg + ": length mismatch");
        for (int i = 0; i < expected.length; i++) {
            final int idx = i;
            float diff = Math.abs(expected[i] - actual[i]);
            assertTrue(diff <= tol,
                    () -> msg + ": index " + idx + " expected=" + expected[idx] + " actual=" + actual[idx]
                            + " diff=" + Math.abs(expected[idx] - actual[idx]));
        }
    }

    @Test
    @DisplayName("Multi-slot plan split across two Vulkan devices migrates internal, read-only and writable external inputs")
    void testCrossDeviceSegmentInputMigration() {
        runSplitPlan(true);
    }

    @Test
    @DisplayName("Requested output produced on a second Vulkan device returns to the caller's device")
    void testCrossDeviceRequestedOutputReturn() {
        runSplitPlan(false);
    }

    /**
     * Runs {@code out = ((a @ b) + state) + 1.0} with "first"/"scaled" on the producer
     * device (the non-owning peer device when {@code producerOnPeer}, otherwise the
     * caller's device) and "out" on the other device, called from the caller's device.
     * Enough iterations run for the plan to capture and replay, so the frozen fast
     * path also runs split across both devices.
     */
    private void runSplitPlan(boolean producerOnPeer) {
        requireTwoVulkanDevices();
        final int producerDevice = producerOnPeer ? peerDevice : callerDevice;
        final int consumerDevice = producerOnPeer ? callerDevice : peerDevice;

        final int m = 4, k = 8, n = 4;
        final int iterations = 8;
        boolean originalDsp = InferenceSession.isDynamicShapePlanEnabled();
        SameDiff sd = null;
        try {
            InferenceSession.setDynamicShapePlanEnabled(true);
            setDevice(callerDevice);

            sd = SameDiff.create();
            SDVariable a = sd.placeHolder("a", DataType.FLOAT, m, k);
            // "b" is a weight: fixed for the plan's lifetime. Giving a variable a new
            // array (setArray) is a weight rebind, which correctly invalidates every
            // capture, so a plan rebound each step never replays. "state" keeps its
            // array and is updated in place, as a training step updates a weight.
            float[] bData = new float[k * n];
            for (int i = 0; i < bData.length; i++) bData[i] = (i % (n + 1) == 0) ? 1.0f : 0.0f;
            SDVariable b = sd.var("b", Nd4j.create(bData, new long[]{k, n}));
            SDVariable state = sd.var("state", Nd4j.zeros(DataType.FLOAT, m, n));
            INDArray stateArray = state.getArr();

            SDVariable first = sd.mmul("first", a, b);
            SDVariable scaled = first.add("scaled", state);
            scaled.add("out", 1.0);

            DynamicShapePlan plan = sd.compileDynamicShapePlan("out");
            plan.assignDevices(Map.of(callerDevice, 1L, peerDevice, 1L));
            for (var slot : plan.getSlots()) {
                boolean producerSlot = Arrays.asList(slot.getOutputVarNames()).contains("first")
                        || Arrays.asList(slot.getOutputVarNames()).contains("scaled");
                slot.setTargetDeviceId(producerSlot ? producerDevice : consumerDevice);
            }
            sd.compileNativeDynamicShapePlan("out");

            for (var slot : plan.getSlots()) {
                int target = slot.getTargetDeviceId();
                boolean consumesA = Arrays.asList(slot.getInputVarNames()).contains("a");
                boolean consumesB = Arrays.asList(slot.getInputVarNames()).contains("b");
                boolean consumesState = Arrays.asList(slot.getInputVarNames()).contains("state");
                boolean consumesScaled = Arrays.asList(slot.getInputVarNames()).contains("scaled");
                if (consumesA || consumesB || consumesState) {
                    assertEquals(producerDevice, target, "mmul/add segment must target device " + producerDevice);
                }
                if (consumesScaled) {
                    assertEquals(consumerDevice, target, "final add segment must target device " + consumerDevice);
                }
            }

            // Iteration 0 runs with "state" as a read-only external (the native compiler
            // marks only placeholders and KV-cache operands variable). The native handle
            // exists once the plan has executed, so "state" is then marked variable the
            // way a training caller marks optimizer-updated weights, and later iterations
            // take the writable-variable path: a replica plus write-back when "state" is
            // consumed on the peer device, the caller's own buffer when consumed on the
            // caller's device.
            for (int iteration = 0; iteration < iterations; iteration++) {
                if (iteration == 1) {
                    DspHandle handle = sd.dsp();
                    handle.markVariable("state");
                    assertTrue(handle.cachedVariableExtIndices().contains(handle.extInputIndex("state")),
                            "markVariable must classify 'state' as a writable external variable");
                }
                float[] aData = new float[m * k];
                float[] stateData = new float[m * n];
                for (int i = 0; i < aData.length; i++) aData[i] = iteration * 10f + i * 0.5f;
                for (int i = 0; i < stateData.length; i++) stateData[i] = iteration * 3f - i * 0.25f;

                INDArray aInput = Nd4j.create(aData, new long[]{m, k});
                stateArray.assign(Nd4j.create(stateData, new long[]{m, n}));

                Map<String, INDArray> inputs = new LinkedHashMap<>();
                inputs.put("a", aInput);
                INDArray actual = sd.output(inputs, "out").get("out");
                assertNotNull(actual, "Vulkan cross-device DSP plan returned no output at iteration " + iteration);

                float[] expected = referenceOutput(aData, bData, stateData, m, k, n);
                assertWithinTolerance(expected, actual.toFloatVector(), 1e-4f,
                        "Vulkan cross-device migration output mismatch at iteration " + iteration);

                // The consuming op ("add") never writes into its "state" operand, so
                // write-back-at-cleanup should be a content-preserving no-op: the
                // caller's own array must come back unmodified either way. This proves
                // the writable-variable replica write-back does not corrupt the
                // caller's buffer. See testWritableVariableMigrationIsFreshAndNonCorrupting()
                // below for the same non-corruption proof using "add_inplace" — an
                // allowsInplace()-flagged op — plus the migration-freshness half (the
                // non-owning device must see each iteration's new "state"/delta, not a
                // stale capture). Neither test can prove a true mutate-in-place
                // round trip for "state": no Vulkan-admitted op has a write-back
                // contract for an external buffer today (see that test's javadoc).
                assertWithinTolerance(stateData, stateArray.toFloatVector(), 1e-6f,
                        "writable external variable write-back corrupted the caller's buffer at iteration "
                                + iteration);
            }

            log.info("Split plan (producer device {}): {}", producerDevice, DspPlanAssertions.snapshotPlanState(sd));
            DspPlanAssertions.assertNoSlotBySlotFallback(sd,
                    "cross-device Vulkan migration must not silently fall back to slot-by-slot execution");
            DspPlanAssertions.assertTotalGraphReplaysAtLeast(sd, 1,
                    "a plan split across two Vulkan devices must reach replay");
        } finally {
            if (sd != null) sd.close();
            InferenceSession.setDynamicShapePlanEnabled(originalDsp);
        }
    }

    /**
     * Proves migration freshness and non-corruption for a writable external
     * variable read by an {@code allowsInplace()} op on a non-owning device —
     * deliberately NOT that the op's mutation writes back into the caller's
     * buffer, which is not a contract DSP makes for this op.
     *
     * <p>{@code add_inplace} is documented ({@code libnd4j/include/ops/declarable/
     * headers/llm.h}) as "Output 0 may alias input 0" — a MAY, not a MUST. Its
     * {@code OUTPUT_VARIABLE(0)} is resolved through the ordinary DSP output
     * allocation path ({@code NativeDynamicShapePlan_slotexec.cpp}, "Step 3"),
     * which only aliases an op's output to one of its inputs when the DSP
     * compiler's chain-fusion pass set {@code isInPlaceFused()} — restricted to
     * {@code OP_TRAIT_UNARY_ELEMENTWISE} ops fed by another slot's INTERNAL
     * output. {@code add_inplace} is binary and externally-sourced here, so it
     * never qualifies: DSP always gives it a freshly allocated output buffer,
     * and that is correct, not a bug. Making DSP alias ANY
     * {@code allowsInplace()} op's output to an external writable variable
     * would be unsound: {@code OpDescriptor::_allowsInplace} defaults to
     * {@code true}, so almost every op (plain {@code add}, {@code multiply},
     * {@code cast}, ...) would silently start overwriting the caller's buffer —
     * including optimizer-marked weights and DPA KV-cache variables a later op
     * still needs to read unmodified.
     *
     * <p>The only ops DSP actually guarantees write into an external buffer are
     * {@code dot_product_attention_v2} (cache_position key/value caches, inputs
     * 5/6) and {@code onnx_multi_head_attention} (past_key/past_value, inputs
     * 4/5) — see {@code libnd4j/include/graph/impl/NativePlanCompiler.cpp}
     * (~L987-1013). Both are hard-coded by op name because their native kernels
     * take those buffers as genuine mutable INPUT pointers and write into them
     * directly inside the kernel, not through {@code OUTPUT_VARIABLE(0)}/
     * {@code getZ()} aliasing.
     *
     * <p><b>Update:</b> {@code dot_product_attention_v2} now has a real Vulkan
     * kernel-emitter/lowering entry for its decode-only, non-GQA, mask/bias/
     * dropout-free KV-cache-write contract —
     * {@code VulkanKernelRecipe::DOT_PRODUCT_ATTENTION_V2_DECODE}, registered in
     * {@code VulkanKernelEmitterCatalog.cpp}, admitted in
     * {@code VulkanSegmentRecorder.cpp}'s {@code opIsRecordableTyped}, and lowered
     * in {@code VulkanOpLowerings.cpp}'s {@code StructuredComputeToSpirv}. It
     * writes the new key/value rows into the caller's {@code keyCache}/
     * {@code valueCache} buffers at {@code cache_position} in place on-device,
     * the same write-into-an-INPUT-pointer contract as the CPU/CUDA kernel.
     * {@code onnx_multi_head_attention} still has no Vulkan entry. See
     * {@link #testDotProductAttentionV2CacheWritebackAcrossDevices()} below for
     * the Vulkan, cross-device analogue of {@code DspAttentionCacheWritebackTest}
     * (CUDA/CPU-scoped) — a true mutate-in-place round trip for an externally
     * owned KV cache, replayed across iterations on the non-owning device.</p>
     *
     * <p>What this test proves instead, and what IS guaranteed today: (1) each
     * replay migrates the CURRENT caller-supplied value of "state" — not a
     * stale/frozen one — to the non-owning device, so {@code out} reflects
     * whatever the caller set "state" to just before the call, both before and
     * after {@code markVariable} switches it onto the writable-replica path;
     * and (2) running an {@code allowsInplace()}-flagged op with no write-back
     * contract over that migrated replica never corrupts the caller's own
     * buffer. (2) is the regression guard for the hazard above: if DSP ever
     * starts aliasing {@code add_inplace}'s output to an external writable
     * variable without the narrow, contract-driven gating that real
     * cache-writing ops require, this test's "state unchanged" assertion
     * fails.</p>
     */
    @Test
    @DisplayName("A non-owning device migrates a writable external variable's current value every replay, and an allowsInplace() op with no write-back contract (add_inplace) never corrupts the caller's buffer")
    void testWritableVariableMigrationIsFreshAndNonCorrupting() {
        requireTwoVulkanDevices();

        final int m = 4, k = 8, n = 4;
        final int computeDevice = peerDevice; // "state" lives on the caller's device — this is the non-owning device
        final int iterations = 8;
        boolean originalDsp = InferenceSession.isDynamicShapePlanEnabled();
        SameDiff sd = null;
        try {
            InferenceSession.setDynamicShapePlanEnabled(true);
            setDevice(callerDevice);

            sd = SameDiff.create();
            SDVariable a = sd.placeHolder("a", DataType.FLOAT, m, k);
            SDVariable delta = sd.placeHolder("delta", DataType.FLOAT, m, n);
            // "b" is a weight: created once. Giving a variable a new array (setArray)
            // is a weight rebind (protected_external_rebind) which correctly
            // invalidates every capture, so a plan rebound each step never replays.
            float[] bData = new float[k * n];
            for (int i = 0; i < bData.length; i++) bData[i] = (i % (n + 1) == 0) ? 1.0f : 0.0f;
            SDVariable b = sd.var("b", Nd4j.create(bData, new long[]{k, n}));
            SDVariable state = sd.var("state", Nd4j.zeros(DataType.FLOAT, m, n));
            INDArray stateArray = state.getArr();

            SDVariable first = sd.mmul("first", a, b);
            // add_inplace(accumulator=state, input=delta): used here purely as an
            // ordinary compute op whose first input happens to be a writable
            // external variable. Its OpDescriptor is INPLACEABLE, but per llm.h its
            // output only MAY alias input 0 — DSP is not required to, and today does
            // not, write its result back into "state". See the class javadoc above.
            SDVariable mutated = new NamedDynamicOp("add_inplace", sd, state, delta).outputVariable();
            SDVariable scaled = first.add("scaled", mutated);
            scaled.add("out", 1.0);

            DynamicShapePlan plan = sd.compileDynamicShapePlan("out");
            plan.assignDevices(Map.of(callerDevice, 1L, peerDevice, 1L));
            // The whole computation (including add_inplace's read of "state") runs
            // on the peer device, which does not own "state" — this is the scenario
            // migrateWritableExternalVariable/platformCleanupMigratedInputs exist for.
            for (var slot : plan.getSlots()) {
                slot.setTargetDeviceId(computeDevice);
            }
            sd.compileNativeDynamicShapePlan("out");
            for (var slot : plan.getSlots()) {
                assertEquals(computeDevice, slot.getTargetDeviceId(),
                        "the entire graph, including the 'state' read, must target device " + computeDevice);
            }

            for (int iteration = 0; iteration < iterations; iteration++) {
                if (iteration == 1) {
                    DspHandle handle = sd.dsp();
                    handle.markVariable("state");
                    assertTrue(handle.cachedVariableExtIndices().contains(handle.extInputIndex("state")),
                            "markVariable must classify 'state' as a writable external variable");
                }

                float[] aData = new float[m * k];
                float[] deltaData = new float[m * n];
                // The caller — not DSP — drives "state" forward each iteration, the
                // way a training loop applies an optimizer step to a weight. This is
                // the freshness contract under test: a non-owning device must see
                // THIS value on THIS call, not whatever it captured on a previous one.
                float[] stateData = new float[m * n];
                for (int i = 0; i < aData.length; i++) aData[i] = iteration * 10f + i * 0.5f;
                for (int i = 0; i < deltaData.length; i++) deltaData[i] = (iteration + 1) * 2f - i * 0.1f;
                for (int i = 0; i < stateData.length; i++) stateData[i] = iteration * 3f - i * 0.25f;
                stateArray.assign(Nd4j.create(stateData, new long[]{m, n}));

                float[] mutatedState = new float[m * n];
                for (int i = 0; i < mutatedState.length; i++) mutatedState[i] = stateData[i] + deltaData[i];

                INDArray aInput = Nd4j.create(aData, new long[]{m, k});
                INDArray deltaInput = Nd4j.create(deltaData, new long[]{m, n});

                Map<String, INDArray> inputs = new LinkedHashMap<>();
                inputs.put("a", aInput);
                inputs.put("delta", deltaInput);
                INDArray actual = sd.output(inputs, "out").get("out");
                assertNotNull(actual, "Vulkan cross-device writable-variable plan returned no output at iteration "
                        + iteration);

                float[] expected = referenceOutput(aData, bData, mutatedState, m, k, n);
                assertWithinTolerance(expected, actual.toFloatVector(), 1e-4f,
                        "non-owning device did not use the caller's current 'state' value at iteration " + iteration);

                // add_inplace has no write-back contract: the caller's own "state"
                // buffer must come back exactly as the caller set it, whether "state"
                // is still read-only (iteration 0) or has been marked a writable
                // variable (iteration >= 1).
                assertWithinTolerance(stateData, stateArray.toFloatVector(), 1e-6f,
                        "an op with no write-back contract (add_inplace) must never corrupt the caller's "
                                + "'state' buffer at iteration " + iteration);
            }

            log.info("Writable-variable migration-freshness plan (device {}): {}", computeDevice,
                    DspPlanAssertions.snapshotPlanState(sd));
            DspPlanAssertions.assertNoSlotBySlotFallback(sd,
                    "cross-device Vulkan writable-variable migration must not silently fall back to slot-by-slot execution");
            DspPlanAssertions.assertTotalGraphReplaysAtLeast(sd, 1,
                    "a plan with a cross-device writable-variable read must reach replay");
        } finally {
            if (sd != null) sd.close();
            InferenceSession.setDynamicShapePlanEnabled(originalDsp);
        }
    }

    /**
     * Proves a true mutate-in-place write-back for an externally owned KV cache
     * on Vulkan: {@code dot_product_attention_v2}'s decode-only, KV-cache-write
     * contract ({@code VulkanKernelRecipe::DOT_PRODUCT_ATTENTION_V2_DECODE}) runs
     * entirely on a device that does NOT own the "keys"/"values" cache buffers,
     * and each replay's new key/value row must land in the caller's own
     * device-0 buffers at {@code cache_position} — exactly there, and nowhere
     * else — with the attention output matching a pure-Java reference.
     *
     * <p>The query is the all-zero vector used by
     * {@code DspAttentionCacheWritebackTest#checkRetainedCaches} for the same
     * op: with {@code Q=0}, {@code Q . K^T} is {@code 0} for every cache row
     * regardless of that row's content or of {@code scale}, so softmax degener-
     * ates to an exactly uniform distribution over the attended rows. The
     * decode contract is CUDA's: with a rank-4 [B, Sq, Hkv, D] producer window
     * the fused decode ({@code FlashAttentionHelper.cpp} routes it to
     * {@code fusedGQADecodeCuda}) attends only the written cache prefix
     * {@code [0, min(cache_position + windowSteps, cap))}
     * ({@code fusedGQADecodeKernel}'s {@code writtenKV} in
     * {@code helpers/cuda/FlashAttentionHelper.cu}); rows past it are unwritten
     * or stale and never attended. Vulkan's {@code DOT_PRODUCT_ATTENTION_V2_DECODE}
     * direct-window path uses the same bound. So the reference output is a
     * plain average of value rows {@code [0, pos + 1)} — after wrap-around, the
     * rows past {@code pos} written by earlier iterations are excluded — which
     * lets this test check the real write-then-read device kernel without
     * depending on the numerical behavior of its max-subtract softmax
     * reduction.</p>
     *
     * <p>qMask/vMask/attentionBias are passed as {@code null}: per
     * {@code DotProductAttentionV2.buildInputs}, an absent optional input in
     * the KV-cache path is wired as {@code sd.constant(Nd4j.empty(queries.
     * dataType()))} — an empty, float-family placeholder — which is exactly
     * what {@code DOT_PRODUCT_ATTENTION_V2_DECODE}'s admission requires those
     * slots to be. dropout is {@code 0.0} (required) and useCausalMask/training
     * are {@code false} (don't-care for this contract).</p>
     */
    @Test
    @DisplayName("dot_product_attention_v2 KV-cache write-back lands in the caller's buffer on a non-owning Vulkan device across replays")
    void testDotProductAttentionV2CacheWritebackAcrossDevices() {
        requireTwoVulkanDevices();

        final int cacheMaxSeqLen = 4;
        final int headDim = 2;
        final int computeDevice = peerDevice; // caches live on the caller's device; attention runs on the non-owning device
        final int iterations = 8;
        boolean originalDsp = InferenceSession.isDynamicShapePlanEnabled();
        SameDiff sd = null;
        try {
            InferenceSession.setDynamicShapePlanEnabled(true);
            setDevice(callerDevice);

            sd = SameDiff.create();
            try (INDArray keyCacheBuffer = Nd4j.zeros(DataType.FLOAT, 1, cacheMaxSeqLen, 1, headDim);
                 INDArray valueCacheBuffer = Nd4j.zeros(DataType.FLOAT, 1, cacheMaxSeqLen, 1, headDim)) {

                assertEquals(callerDevice, nativeOps.dbDeviceId(keyCacheBuffer.data().opaqueBuffer()),
                        "initial key cache device");
                assertEquals(callerDevice, nativeOps.dbDeviceId(valueCacheBuffer.data().opaqueBuffer()),
                        "initial value cache device");

                SDVariable q = sd.placeHolder("q", DataType.FLOAT, 1, 1, 1, headDim);
                SDVariable k = sd.placeHolder("k", DataType.FLOAT, 1, 1, 1, headDim);
                SDVariable v = sd.placeHolder("v", DataType.FLOAT, 1, 1, 1, headDim);
                SDVariable keys = sd.placeHolder("keys", DataType.FLOAT, 1, cacheMaxSeqLen, 1, headDim);
                SDVariable values = sd.placeHolder("values", DataType.FLOAT, 1, cacheMaxSeqLen, 1, headDim);
                SDVariable position = sd.placeHolder("position", DataType.LONG);

                sd.nn.dotProductAttentionV2("out", q, v, k, null, null, keys, values, position, null,
                        1.0, 0.0, false, false);

                DynamicShapePlan plan = sd.compileDynamicShapePlan("out");
                plan.assignDevices(Map.of(callerDevice, 1L, peerDevice, 1L));
                for (var slot : plan.getSlots()) {
                    slot.setTargetDeviceId(computeDevice);
                }
                sd.compileNativeDynamicShapePlan("out");
                for (var slot : plan.getSlots()) {
                    assertEquals(computeDevice, slot.getTargetDeviceId(),
                            "the entire decode graph must target the non-owning device " + computeDevice);
                }

                float[] expectedK = new float[cacheMaxSeqLen * headDim];
                float[] expectedV = new float[cacheMaxSeqLen * headDim];

                for (int iteration = 0; iteration < iterations; iteration++) {
                    int pos = iteration % cacheMaxSeqLen;
                    for (int d = 0; d < headDim; d++) {
                        expectedK[pos * headDim + d] = iteration + 1 + d;
                        expectedV[pos * headDim + d] = 2 * iteration + 1 + d;
                    }

                    try (INDArray query = Nd4j.zeros(DataType.FLOAT, 1, 1, 1, headDim);
                         INDArray newKey = Nd4j.createFromArray((float) iteration + 1, (float) iteration + 2)
                                 .reshape(1, 1, 1, headDim);
                         INDArray newValue = Nd4j.createFromArray((float) (2 * iteration + 1), (float) (2 * iteration + 2))
                                 .reshape(1, 1, 1, headDim);
                         INDArray cachePosition = Nd4j.scalar(DataType.LONG, pos)) {

                        Map<String, INDArray> feeds = new LinkedHashMap<>();
                        feeds.put("q", query);
                        feeds.put("k", newKey);
                        feeds.put("v", newValue);
                        feeds.put("keys", keyCacheBuffer);
                        feeds.put("values", valueCacheBuffer);
                        feeds.put("position", cachePosition);

                        INDArray actual = sd.output(feeds, "out").get("out");
                        try {
                            assertNotNull(actual, "no output at iteration " + iteration);

                            // Cache mutated exactly at cache_position, untouched elsewhere.
                            assertWithinTolerance(expectedK, keyCacheBuffer.toFloatVector(), 0f,
                                    "key cache write-back mismatch at iteration " + iteration);
                            assertWithinTolerance(expectedV, valueCacheBuffer.toFloatVector(), 0f,
                                    "value cache write-back mismatch at iteration " + iteration);

                            // Written-prefix contract (CUDA fusedGQADecodeKernel writtenKV):
                            // keys [0, min(pos + 1, cap)) are attended, whatever later rows
                            // still hold from earlier wrap-around iterations.
                            int attended = Math.min(pos + 1, cacheMaxSeqLen);
                            float[] expectedOut = new float[headDim];
                            for (int row = 0; row < attended; row++) {
                                for (int d = 0; d < headDim; d++) {
                                    expectedOut[d] += expectedV[row * headDim + d] / attended;
                                }
                            }
                            assertWithinTolerance(expectedOut, actual.toFloatVector(), 1e-2f,
                                    "attention output mismatch at iteration " + iteration);

                            assertEquals(callerDevice, nativeOps.dbDeviceId(keyCacheBuffer.data().opaqueBuffer()),
                                    "key cache must remain the caller's own device-" + callerDevice + " buffer");
                            assertEquals(callerDevice, nativeOps.dbDeviceId(valueCacheBuffer.data().opaqueBuffer()),
                                    "value cache must remain the caller's own device-" + callerDevice + " buffer");

                            // Mirrors DspAttentionCacheWritebackTest#checkRetainedCaches's
                            // external-input-variable classification proof: the native
                            // compiler recognizes keyCache/valueCache as KV-cache operands
                            // and marks them variable automatically, without an explicit
                            // markVariable() call.
                            var executor = sd.getOrCreateSession().getDynamicShapePlanExecutor();
                            for (String name : new String[]{"keys", "values"}) {
                                int index = Arrays.asList(executor.getCurrentPlan().getExternalInputKeys())
                                        .indexOf(name);
                                assertTrue(nativeOps.getPlanIsExternalInputVariable(
                                        executor.getNativePlanHandle(), index),
                                        name + " must be classified as a writable external variable");
                                assertFalse(nativeOps.getPlanIsExternalInputPlaceholder(
                                        executor.getNativePlanHandle(), index),
                                        name + " must not be classified as a placeholder");
                                INDArray caller = name.equals("keys") ? keyCacheBuffer : valueCacheBuffer;
                                assertSame(caller, executor.getExternalInputsSnapshot()[index],
                                        "Java must preserve caller state for " + name);
                            }
                        } finally {
                            actual.close();
                        }
                    }
                }

                log.info("dot_product_attention_v2 Vulkan cache write-back plan (device {}): {}", computeDevice,
                        DspPlanAssertions.snapshotPlanState(sd));
                DspPlanAssertions.assertNoSlotBySlotFallback(sd,
                        "cross-device Vulkan attention cache write-back must not silently fall back to slot-by-slot execution");
                DspPlanAssertions.assertTotalGraphReplaysAtLeast(sd, 1,
                        "the attention cache write-back plan must reach replay");
            }
        } finally {
            if (sd != null) sd.close();
            InferenceSession.setDynamicShapePlanEnabled(originalDsp);
        }
    }

    /**
     * Test-only graph wrapper for registered native ops that do not yet have a
     * generated Java facade (mirrors the identically named helper in
     * {@code VulkanKernelEmitterStrictReplayTest}). Shape inference and execution
     * still come from the canonical registered descriptor identified by
     * {@code opName}.
     */
    private static final class NamedDynamicOp extends DynamicCustomOp {
        private NamedDynamicOp(String opName, SameDiff sameDiff, SDVariable... inputs) {
            super(opName);
            setSameDiff(sameDiff);
            setInstanceId();
            sameDiff.addArgsFor(inputs, this);
        }

        @Override
        public List<DataType> calculateOutputDataTypes(List<DataType> inputDataTypes) {
            return Collections.singletonList(inputDataTypes.get(0));
        }

        @Override
        public int getNumOutputs() {
            return 1;
        }
    }
}
