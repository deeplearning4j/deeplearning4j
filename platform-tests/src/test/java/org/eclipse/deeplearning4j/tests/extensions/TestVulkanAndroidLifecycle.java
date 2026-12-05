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

package org.eclipse.deeplearning4j.tests.extensions;

import lombok.extern.slf4j.Slf4j;
import org.bytedeco.javacpp.BytePointer;
import org.bytedeco.javacpp.Pointer;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.Timeout;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.execution.DspPlanAssertions;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.device.DeviceType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.DeviceLifecycle;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.nativeblas.MultiBackendNativeOpsHolder;
import org.nd4j.nativeblas.NativeOps;
import org.nd4j.nativeblas.VulkanNativeOps;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotEquals;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assertions.fail;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * Vulkan backend suspend/resume and device-loss lifecycle (Android onPause/onResume).
 *
 * <p>Drives the real lifecycle API ({@link DeviceLifecycle}, backed by the native
 * {@code vulkanSuspend}/{@code vulkanResume}/{@code vulkanIsDeviceLost}/
 * {@code vulkanInjectDeviceLost} exports of legacy/vulkan/NativeOpsVulkan.h) and checks it
 * only through public, observable APIs: decoded tokens, array contents, DSP plan state
 * ({@code SameDiff.dsp().isCompiled()}, the session map) and the native lifecycle counters
 * ({@link DeviceLifecycle.Stats}, per-device retire-list depth). Every enumerated device is
 * exercised; nothing is hardcoded to device 0.</p>
 *
 * <p>Run with:
 * <pre>
 *   cd /home/agibsonccc/Documents/GitHub/deeplearning4j/platform-tests
 *   /home/agibsonccc/dev-apps/mvn/bin/mvn test -Ptest-vulkan \
 *     -Dtest=TestVulkanAndroidLifecycle 2>&1 | tee /tmp/vulkan-lifecycle-test.log
 * </pre>
 */
@Slf4j
@Tag(TagNames.VULKAN)
@DisplayName("Vulkan Android Device-Lost/Pause-Resume Lifecycle")
public class TestVulkanAndroidLifecycle {

    /** Vocabulary size of the toy decoder. */
    private static final int VOCAB = 16;
    /** Hidden width of the toy decoder. */
    private static final int HIDDEN = 32;
    private static final int START_TOKEN = 3;
    private static final int DECODE_STEPS = 12;
    private static final String INPUT = "x";
    private static final String LOGITS = "logits";

    /*
     * The replay graph is VulkanMatmulShapesTest's proven GEMV case "gemv 1x17x4093": one f32
     * matmul of two placeholders, compiled with the same DSP settings and driven with the same
     * step inputs. That test asserts it compiles as one "Vulkan" segment that records
     * ("vulkan_backend CAPTURE_DONE") and replays. Through the catalog's VulkanGraphBackend
     * (graph/vulkan/VulkanGraphBackend.cpp) the first execution is the warmup, compilation
     * records the segment's VulkanReplayHandle (GraphReplayFactory::create(VULKAN), registered
     * in VulkanReplayHandle's live set until the plan is destroyed), and the plan advances its
     * graph-replay counter only for an execution of that sealed replay handle. So a positive
     * DspPlanAssertions.getTotalGraphReplays() on a Vulkan plan proves a live replay
     * handle exists.
     */
    private static final long[] REPLAY_A_SHAPE = {1, 17};
    private static final long[] REPLAY_B_SHAPE = {17, 4093};
    private static final int REPLAY_STEPS = 6;
    private static final String REPLAY_A = "a";
    private static final String REPLAY_B = "b";
    private static final String REPLAY_OUTPUT = "replayOut";

    private static NativeOps nativeOps;
    private static VulkanNativeOps vulkanOps;
    private static DeviceLifecycle lifecycle;
    private static int deviceCount;

    @BeforeAll
    static void initVulkan() {
        try {
            MultiBackendNativeOpsHolder holder = MultiBackendNativeOpsHolder.getInstance();
            if (holder.isBackendAvailable(DeviceType.VULKAN_GPU)) {
                nativeOps = holder.getOpsForDeviceType(DeviceType.VULKAN_GPU);
                vulkanOps = VulkanNativeOps.of(nativeOps);
                deviceCount = nativeOps.getAvailableDevices();
                lifecycle = DeviceLifecycle.forNativeOps(nativeOps);
            }
        } catch (RuntimeException e) {
            log.warn("TestVulkanAndroidLifecycle: Vulkan bindings unavailable: {} {}",
                    e.getClass().getSimpleName(), e.getMessage());
            nativeOps = null;
            vulkanOps = null;
            lifecycle = null;
            deviceCount = 0;
        }
        log.info("TestVulkanAndroidLifecycle: deviceCount={}", deviceCount);
    }

    /** A failed assertion must never leave the backend suspended or lost for the next test. */
    @AfterEach
    void restoreBackend() {
        if (lifecycle != null && (lifecycle.isSuspended() || lifecycle.anyDeviceLost())) {
            lifecycle.resume();
        }
    }

    // ── tests ────────────────────────────────────────────────────────────────

    /**
     * A deterministic SameDiff decode loop produces the same token sequence whether it runs
     * uninterrupted or is paused (suspend) and resumed halfway. The weights, the in-flight
     * token and the graph object all survive the suspend; only compiled plans are rebuilt.
     */
    @Test
    @Timeout(600)
    @DisplayName("Pause-Resume Cycle Preserves Token Equality")
    public void testPauseResumeTokenEquality() {
        requireVulkanDevices();
        for (int device = 0; device < deviceCount; device++) {
            selectDevice(device);
            SameDiff decoder = buildDecoder();
            try {
                prepareNativePlan(decoder, device);
                int[] reference = decode(decoder, START_TOKEN, 0, DECODE_STEPS);
                assertTokensInRange(reference, "device " + device + " reference");
                assertTrue(decoder.dsp().isCompiled(),
                        "device " + device + ": the reference decode must run through a native DSP plan");
                float[] weightsBeforeHost = decoder.getVariable("w1").getArr().toFloatVector();

                int half = DECODE_STEPS / 2;
                int[] firstHalf = decode(decoder, START_TOKEN, 0, half);
                long generationBefore = lifecycle.stats().getContextGeneration();

                lifecycle.suspend();
                assertTrue(lifecycle.isSuspended(), "device " + device + ": suspend must take effect");
                assertTrue(lifecycle.stats().getContextGeneration() > generationBefore,
                        "device " + device + ": suspend must tear the device contexts down");
                lifecycle.resume();
                assertFalse(lifecycle.isSuspended(), "device " + device + ": resume must take effect");

                selectDevice(device);
                ensureNativePlan(decoder, device);
                int[] secondHalf = decode(decoder, firstHalf[half - 1], half, DECODE_STEPS - half);

                int[] resumed = concat(firstHalf, secondHalf);
                assertArrayEquals(reference, resumed, "device " + device
                        + ": tokens after pause/resume differ from the uninterrupted decode\n reference="
                        + Arrays.toString(reference) + "\n resumed=  " + Arrays.toString(resumed));
                assertTrue(decoder.dsp().isCompiled(),
                        "device " + device + ": the resumed decode must recompile a native DSP plan");
                assertArrayEquals(weightsBeforeHost, decoder.getVariable("w1").getArr().toFloatVector(), 0.0f,
                        "device " + device + ": weights must survive the suspend bit-exactly");
            } finally {
                decoder.close();
            }
        }
    }

    /**
     * Suspend drops every compiled DSP plan (sessions closed, replay handles released) and
     * the next execution after resume compiles a fresh plan that computes the same values.
     */
    @Test
    @Timeout(600)
    @DisplayName("DSP Plan Cache Cleared on Suspend")
    public void testDspPlanCacheCleared() {
        requireVulkanDevices();
        for (int device = 0; device < deviceCount; device++) {
            String label = "device " + device;
            selectDevice(device);
            SameDiff graph = buildReplayGraph();
            try {
                prepareReplayPlan(graph, device);
                float[][] before = runReplaySteps(graph);
                assertReplayingOnVulkan(graph, label);
                assertFalse(graph.getSessions().isEmpty(), label + ": the replay graph must own a session");
                DeviceLifecycle.Stats compiled = lifecycle.stats();
                assertTrue(compiled.getPlanCacheOwners() >= 1,
                        label + ": the graph must be registered as a native plan cache owner");
                assertTrue(compiled.getLiveReplayHandles() > 0,
                        label + ": the replaying Vulkan plan must hold a live replay handle: " + compiled);

                lifecycle.suspend();
                DeviceLifecycle.Stats suspended = lifecycle.stats();
                assertTrue(graph.getSessions().isEmpty(),
                        label + ": suspend must close every session of the graph");
                assertTrue(suspended.getLiveReplayHandles() < compiled.getLiveReplayHandles(),
                        label + ": suspend must destroy the plan's replay handles: before=" + compiled
                                + " after=" + suspended);
                assertEquals(0L, suspended.getLiveAllocations(),
                        label + ": no pool allocation may stay live across a suspend: " + suspended);

                lifecycle.resume();
                selectDevice(device);
                assertFalse(graph.dsp().isCompiled(),
                        label + ": no plan may survive the suspend into the resumed backend");

                prepareReplayPlan(graph, device);
                float[][] after = runReplaySteps(graph);
                assertReplayingOnVulkan(graph, label + " after resume");
                assertTrue(lifecycle.stats().getLiveReplayHandles() > 0,
                        label + ": the recompiled plan must record a new replay handle");
                for (int step = 0; step < REPLAY_STEPS; step++) {
                    assertArrayEquals(before[step], after[step], 0.0f,
                            label + ": the recompiled plan must compute the same output at step " + step);
                }
            } finally {
                graph.close();
            }
        }
    }

    /**
     * A suspend that a buffer still pinned by a compiled plan aborts names the pinned buffer and
     * the plan pinning it, and leaves the backend usable. The raw native suspend is used on
     * purpose: {@link DeviceLifecycle#suspend()} clears every plan cache first, so it never
     * reaches a pinned buffer. Warmup freezes a plan's output buffers (phaseWarmup ->
     * replacePlanFrozenRefsForCurrentState), so a replaying plan always pins its output.
     */
    @Test
    @Timeout(600)
    @DisplayName("Suspend Aborted by a Pinned Buffer Names the Buffer and Plan")
    public void testPinnedBufferAbortNamesBufferAndPlan() {
        requireVulkanDevices();
        for (int device = 0; device < deviceCount; device++) {
            String label = "device " + device;
            selectDevice(device);
            SameDiff graph = buildReplayGraph();
            try {
                prepareReplayPlan(graph, device);
                float[][] reference = runReplaySteps(graph);
                assertReplayingOnVulkan(graph, label);

                nativeOps.clearLastError();
                int status = vulkanOps.vulkanSuspend();
                String error = nativeOps.lastErrorMessage();
                nativeOps.clearLastError();
                assertNotEquals(0, status,
                        label + ": a suspend while a compiled plan pins device memory must abort");
                assertFalse(lifecycle.isSuspended(), label + ": the aborted suspend must leave the backend usable");
                assertNotNull(error, label + ": the aborted suspend must record a native error");
                assertTrue(error.contains("pinned by a frozen dynamic-shape plan"),
                        label + ": the error must say why the suspend aborted: " + error);
                assertTrue(error.contains("DataBuffer@"), label + ": the error must name the pinned buffer: " + error);
                assertTrue(error.contains("NativeDynamicShapePlan@"),
                        label + ": the error must name the plan pinning the buffer: " + error);

                // Nothing was torn down: the plan keeps replaying the same values.
                selectDevice(device);
                float[][] again = runReplaySteps(graph);
                for (int step = 0; step < REPLAY_STEPS; step++) {
                    assertArrayEquals(reference[step], again[step], 0.0f,
                            label + ": the backend must stay usable after the aborted suspend (step " + step + ")");
                }

                // The lifecycle API releases the pins first and suspends cleanly.
                lifecycle.suspend();
                assertTrue(lifecycle.isSuspended(), label + ": DeviceLifecycle.suspend() must succeed");
                lifecycle.resume();
            } finally {
                graph.close();
            }
        }
    }

    /**
     * Pool frees are keyed by allocation identity (address plus generation): a free issued by
     * the stale owner of an allocation invalidated by a suspend can never release a newer
     * allocation, and no post-resume allocation ever overlaps an outstanding invalidated one.
     * The address-reuse case is forced deterministically by presenting the live allocation's
     * address with the invalidated allocation's identity, which is exactly what a stale owner
     * whose old address was reused would send.
     */
    @Test
    @Timeout(300)
    @DisplayName("Stale Free After Suspend Cannot Release a Reused Address")
    public void testStaleFreeCannotReleaseReusedAddress() {
        requireVulkanDevices();
        final long size = 4096;
        // mallocDevice reserves 8 guard bytes past the requested size.
        final long span = size + 8;
        for (int device = 0; device < deviceCount; device++) {
            String label = "device " + device;
            selectDevice(device);
            Pointer a = nativeOps.mallocDevice(size, device, 0);
            assertTrue(a != null && a.address() != 0L,
                    label + ": mallocDevice(A) failed: " + nativeOps.lastErrorMessage());
            long addressA = a.address();
            long generationA = vulkanOps.vulkanGetAllocationGeneration(a);
            assertTrue(generationA > 0, label + ": a live pool allocation must carry a generation");

            lifecycle.suspend();
            DeviceLifecycle.Stats suspended = lifecycle.stats();
            assertEquals(0L, suspended.getLiveAllocations(),
                    label + ": no pool allocation may stay live across a suspend: " + suspended);
            assertEquals(generationA, vulkanOps.vulkanGetAllocationGeneration(a),
                    label + ": the invalidated allocation must keep its identity until its owner frees it");
            lifecycle.resume();
            selectDevice(device);

            Pointer b = nativeOps.mallocDevice(size, device, 0);
            assertTrue(b != null && b.address() != 0L,
                    label + ": mallocDevice(B) failed: " + nativeOps.lastErrorMessage());
            long generationB = vulkanOps.vulkanGetAllocationGeneration(b);
            try {
                assertTrue(generationB > generationA,
                        label + ": a newer allocation must carry a newer generation: A=" + generationA
                                + " B=" + generationB);
                long addressB = b.address();
                assertTrue(addressB + span <= addressA || addressA + span <= addressB,
                        label + ": a post-resume allocation must never overlap an outstanding invalidated "
                                + "allocation: A=0x" + Long.toHexString(addressA) + " B=0x"
                                + Long.toHexString(addressB) + " span=" + span);

                byte[] pattern = new byte[(int) size];
                for (int i = 0; i < pattern.length; i++) {
                    pattern[i] = (byte) (i * 31 + 7 + device);
                }
                try (BytePointer host = new BytePointer(pattern);
                     BytePointer readBack = new BytePointer(size)) {
                    assertEquals(1, nativeOps.memcpySync(b, host, size, 1, null),
                            label + ": host-to-device copy into B failed: " + nativeOps.lastErrorMessage());

                    // The stale owner of A frees B's address with A's identity.
                    long staleBefore = vulkanOps.vulkanGetStaleGenerationFreeCount();
                    assertEquals(1, vulkanOps.vulkanFreeDeviceGeneration(b, generationA),
                            label + ": a stale-identity free must complete as a no-op");
                    assertTrue(vulkanOps.vulkanGetStaleGenerationFreeCount() > staleBefore,
                            label + ": the stale-identity free must be counted as stale");
                    assertEquals(generationB, vulkanOps.vulkanGetAllocationGeneration(b),
                            label + ": B must still be live after the stale free");

                    // The stale owner's legitimate free of A consumes A's invalidated identity.
                    assertEquals(1, vulkanOps.vulkanFreeDeviceGeneration(a, generationA),
                            label + ": freeing the invalidated allocation must succeed");
                    assertNotEquals(generationA, vulkanOps.vulkanGetAllocationGeneration(a),
                            label + ": the invalidated identity must be consumed by its owner's free");

                    // A second free of A is a counted no-op, never a release of whatever is there now.
                    long staleAfterA = vulkanOps.vulkanGetStaleGenerationFreeCount();
                    assertEquals(1, vulkanOps.vulkanFreeDeviceGeneration(a, generationA),
                            label + ": a repeated free must complete as a no-op");
                    assertTrue(vulkanOps.vulkanGetStaleGenerationFreeCount() > staleAfterA,
                            label + ": the repeated free must be counted as stale");

                    assertEquals(1, nativeOps.memcpySync(readBack, b, size, 2, null),
                            label + ": device-to-host copy from B failed: " + nativeOps.lastErrorMessage());
                    byte[] actual = new byte[(int) size];
                    readBack.get(actual);
                    assertArrayEquals(pattern, actual,
                            label + ": the stale frees must neither release nor corrupt B");
                }
                log.info("{}: identity frees ok (tombstoneCollisions={}, quarantined={}, staleFrees={})",
                        label, vulkanOps.vulkanGetTombstoneCollisionCount(),
                        vulkanOps.vulkanGetQuarantinedAllocationCount(),
                        vulkanOps.vulkanGetStaleGenerationFreeCount());
            } finally {
                assertEquals(1, vulkanOps.vulkanFreeDeviceGeneration(b, generationB),
                        label + ": freeing B with its own identity must succeed: " + nativeOps.lastErrorMessage());
            }
        }
    }

    /**
     * An injected VK_ERROR_DEVICE_LOST hard-fails later work on that device with a clear
     * exception, never touches the other devices, and only an explicit resume recovers.
     * Arrays whose host copy is valid survive the loss; an array whose only valid copy was
     * on the lost device is reported LOST on every read, never silently zeroed.
     */
    @Test
    @Timeout(600)
    @DisplayName("Device Loss Detection")
    public void testDeviceLossDetection() {
        requireVulkanDevices();
        for (int device = 0; device < deviceCount; device++) {
            String label = "device " + device;
            for (int other = 0; other < deviceCount; other++) {
                assertFalse(lifecycle.isDeviceLost(other), label + ": device " + other
                        + " must not start lost");
            }
            selectDevice(device);
            float[] source = ramp(64, 0.25f);
            float[] plusOne = new float[source.length];
            for (int i = 0; i < source.length; i++) plusOne[i] = source[i] + 1.0f;

            INDArray hostKept = Nd4j.createFromArray(source).add(1.0f);
            assertArrayEquals(plusOne, hostKept.toFloatVector(), 0.0f, label + ": baseline add");
            INDArray input = Nd4j.createFromArray(source);
            // Computed on the device and never read: its only valid copy may be device-resident.
            INDArray deviceResult = input.add(1.0f);
            long generationBefore = lifecycle.stats().getContextGeneration();

            lifecycle.injectDeviceLost(device);
            assertTrue(lifecycle.isDeviceLost(device), label + ": the injected loss must be reported");
            for (int other = 0; other < deviceCount; other++) {
                if (other != device) {
                    assertFalse(lifecycle.isDeviceLost(other),
                            label + ": a loss on device " + device + " must not mark device " + other + " lost");
                }
            }

            expectLostFailure(label + ": new work on the lost device",
                    () -> input.add(2.0f).toFloatVector());
            // Still lost: nothing but an explicit resume recovers.
            assertTrue(lifecycle.isDeviceLost(device), label + ": a loss must persist until resume");
            assertFalse(lifecycle.isSuspended(), label + ": a loss alone must not suspend the backend");

            lifecycle.resume();
            assertFalse(lifecycle.isDeviceLost(device), label + ": resume must recover the lost device");
            assertTrue(lifecycle.stats().getContextGeneration() > generationBefore,
                    label + ": recovery must rebuild the device contexts");

            selectDevice(device);
            assertArrayEquals(plusOne, hostKept.toFloatVector(), 0.0f,
                    label + ": an array with a valid host copy must survive the loss");
            assertArrayEquals(source, input.toFloatVector(), 0.0f,
                    label + ": a host-created input must survive the loss");

            // The device-only result is either still exact (its host copy was current) or
            // reported LOST on every read. A silently zeroed or stale read fails here.
            boolean lost = readsExactlyOrReportsLost(deviceResult, plusOne, label + ": device-computed result");
            if (lost) {
                assertTrue(lifecycle.stats().getLostDataBuffers() > 0,
                        label + ": a LOST array must be counted by the lost-buffer statistic");
                assertTrue(readsExactlyOrReportsLost(deviceResult, plusOne, label + ": second read"),
                        label + ": a LOST array must stay LOST, never turn readable");
            }

            INDArray fresh = Nd4j.createFromArray(source).add(1.0f);
            assertArrayEquals(plusOne, fresh.toFloatVector(), 0.0f,
                    label + ": the recovered device must run new work correctly");

            SameDiff decoder = buildDecoder();
            try {
                prepareNativePlan(decoder, device);
                int[] tokens = decode(decoder, START_TOKEN, 0, DECODE_STEPS);
                assertTokensInRange(tokens, label + " post-recovery decode");
                assertTrue(decoder.dsp().isCompiled(),
                        label + ": a native DSP plan must compile on the recovered device");
            } finally {
                decoder.close();
            }
        }
    }

    /**
     * Repeated suspend/resume cycles keep decoding correctly on every device and leak
     * nothing: no pool allocation stays live across a suspend, the retire lists are empty,
     * replay handles and invalidated allocations do not grow from cycle to cycle, and no
     * buffer is reported lost.
     */
    @Test
    @Timeout(900)
    @DisplayName("Multiple Pause-Resume Cycles")
    public void testMultiplePauseResumeCycles() {
        requireVulkanDevices();
        final int cycles = 4;
        final int stepsPerCycle = DECODE_STEPS / cycles;

        List<SameDiff> decoders = new ArrayList<>();
        int[][] references = new int[deviceCount][];
        try {
            for (int device = 0; device < deviceCount; device++) {
                selectDevice(device);
                SameDiff decoder = buildDecoder();
                decoders.add(decoder);
                prepareNativePlan(decoder, device);
                references[device] = decode(decoder, START_TOKEN, 0, DECODE_STEPS);
                assertTokensInRange(references[device], "device " + device + " reference");
            }

            long lostBaseline = lifecycle.stats().getLostDataBuffers();
            int[][] produced = new int[deviceCount][DECODE_STEPS];
            int[] lastToken = new int[deviceCount];
            Arrays.fill(lastToken, START_TOKEN);
            long previousGeneration = lifecycle.stats().getContextGeneration();
            int firstCycleReplayHandles = -1;
            long secondCycleInvalidated = -1;

            for (int cycle = 0; cycle < cycles; cycle++) {
                String label = "cycle " + cycle;
                for (int device = 0; device < deviceCount; device++) {
                    selectDevice(device);
                    SameDiff decoder = decoders.get(device);
                    ensureNativePlan(decoder, device);
                    int position = cycle * stepsPerCycle;
                    int[] segment = decode(decoder, lastToken[device], position, stepsPerCycle);
                    System.arraycopy(segment, 0, produced[device], position, stepsPerCycle);
                    lastToken[device] = segment[stepsPerCycle - 1];
                }

                lifecycle.suspend();
                DeviceLifecycle.Stats suspended = lifecycle.stats();
                log.info("{}: suspended stats {}", label, suspended);
                assertTrue(suspended.getContextGeneration() > previousGeneration,
                        label + ": every suspend must tear the contexts down");
                previousGeneration = suspended.getContextGeneration();
                assertEquals(0L, suspended.getLiveAllocations(),
                        label + ": no pool allocation may stay live across a suspend: " + suspended);
                // Lost buffers of an earlier test may be collected meanwhile; none may be added.
                assertTrue(suspended.getLostDataBuffers() <= lostBaseline,
                        label + ": a suspend without a device loss must lose no buffer: baseline="
                                + lostBaseline + " now=" + suspended.getLostDataBuffers());
                for (int device = 0; device < deviceCount; device++) {
                    assertEquals(0, vulkanOps.vulkanGetRetireListPendingCount(device),
                            label + ": device " + device + " retire list must be drained by suspend");
                }
                if (cycle == 0) {
                    firstCycleReplayHandles = suspended.getLiveReplayHandles();
                } else {
                    assertTrue(suspended.getLiveReplayHandles() <= firstCycleReplayHandles,
                            label + ": replay handles leak across cycles: first=" + firstCycleReplayHandles
                                    + " now=" + suspended.getLiveReplayHandles());
                }
                // Cycle 0 still holds tombstones of caches filled before the test; from
                // cycle 1 on the cache set is steady, so the count may only shrink as
                // their owners release them.
                if (cycle == 1) {
                    secondCycleInvalidated = suspended.getInvalidatedAllocations();
                } else if (cycle > 1) {
                    assertTrue(suspended.getInvalidatedAllocations() <= secondCycleInvalidated,
                            label + ": invalidated allocations grow across cycles: cycle1="
                                    + secondCycleInvalidated + " now=" + suspended.getInvalidatedAllocations());
                }

                lifecycle.resume();
                assertFalse(lifecycle.isSuspended(), label + ": resume must take effect");
            }

            for (int device = 0; device < deviceCount; device++) {
                assertArrayEquals(references[device], produced[device], "device " + device
                        + ": tokens decoded across " + cycles + " pause/resume cycles differ\n reference="
                        + Arrays.toString(references[device]) + "\n cycled=   "
                        + Arrays.toString(produced[device]));
            }
        } finally {
            for (SameDiff decoder : decoders) {
                decoder.close();
            }
        }
    }

    // ── helpers ──────────────────────────────────────────────────────────────

    private static void requireVulkanDevices() {
        assumeTrue(nativeOps != null && lifecycle != null,
                "Vulkan NativeOps binding not available — run with -Ptest-vulkan.");
        assumeTrue(deviceCount > 0, "No Vulkan devices enumerated.");
        assertTrue(Nd4j.getNDArrayFactory().getClass().getName().contains(".vulkan."),
                "The test-vulkan profile must select the Vulkan NDArray factory, got "
                        + Nd4j.getNDArrayFactory().getClass().getName());
    }

    private static void selectDevice(int deviceId) {
        assertEquals(1, nativeOps.setDevice(deviceId), "setDevice(" + deviceId + ") must succeed: "
                + nativeOps.lastErrorMessage());
        Nd4j.getAffinityManager().setDeviceForCurrentThread(deviceId);
    }

    /**
     * A two-layer toy decoder: logits = tanh(x · W1) · W2 with fixed, host-generated weights.
     * The input row is the one-hot current token plus a small position signal, so successive
     * steps differ even when a token repeats.
     */
    private static SameDiff buildDecoder() {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder(INPUT, DataType.FLOAT, 1, VOCAB);
        SDVariable w1 = sd.var("w1", Nd4j.createFromArray(weights(VOCAB, HIDDEN, 0.37f, 1.13f)));
        SDVariable w2 = sd.var("w2", Nd4j.createFromArray(weights(HIDDEN, VOCAB, 0.71f, 0.29f)));
        SDVariable hidden = sd.math().tanh(x.mmul(w1));
        SDVariable logits = hidden.mmul(w2);
        sd.updateVariableNameAndReference(logits, LOGITS);
        return sd;
    }

    /** Native DSP plan on {@code device}, compiled lazily by the next output() call. */
    private static void prepareNativePlan(SameDiff sd, int device) {
        sd.setDspAutoCompileEnabled(true);
        sd.setDspNativeAutoCompileEnabled(true);
        sd.compileDynamicShapePlan(LOGITS).assignDevices(Collections.singletonMap(device, 1L));
    }

    /** {@code out = a x b} over two f32 placeholders: VulkanMatmulShapesTest's GEMV replay case. */
    private static SameDiff buildReplayGraph() {
        SameDiff sd = SameDiff.create();
        SDVariable a = sd.placeHolder(REPLAY_A, DataType.FLOAT, REPLAY_A_SHAPE);
        SDVariable b = sd.placeHolder(REPLAY_B, DataType.FLOAT, REPLAY_B_SHAPE);
        SDVariable out = sd.mmul(a, b);
        sd.updateVariableNameAndReference(out, REPLAY_OUTPUT);
        return sd;
    }

    /** The DSP settings of VulkanMatmulShapesTest.runCase, on {@code device}. */
    private static void prepareReplayPlan(SameDiff sd, int device) {
        sd.getSessions().clear();
        sd.setDspAutoCompileEnabled(true);
        sd.setDspNativeAutoCompileEnabled(true);
        sd.setDspFallbackToAutoIfTritonUnavailable(false);
        sd.compileDynamicShapePlan(REPLAY_OUTPUT).assignDevices(Collections.singletonMap(device, 1L));
    }

    /**
     * VulkanMatmulShapesTest.runCase's step loop: the step-0 input arrays stay bound and each
     * later step assigns new values into them. Returns the output of every step.
     */
    private static float[][] runReplaySteps(SameDiff sd) {
        Map<String, INDArray> inputs = new HashMap<>();
        inputs.put(REPLAY_A, Nd4j.create(replayValues(0, 1, REPLAY_A_SHAPE), REPLAY_A_SHAPE, DataType.FLOAT));
        inputs.put(REPLAY_B, Nd4j.create(replayValues(0, 2, REPLAY_B_SHAPE), REPLAY_B_SHAPE, DataType.FLOAT));
        float[][] outputs = new float[REPLAY_STEPS][];
        for (int step = 0; step < REPLAY_STEPS; step++) {
            if (step > 0) {
                inputs.get(REPLAY_A).assign(
                        Nd4j.create(replayValues(step, 1, REPLAY_A_SHAPE), REPLAY_A_SHAPE, DataType.FLOAT));
                inputs.get(REPLAY_B).assign(
                        Nd4j.create(replayValues(step, 2, REPLAY_B_SHAPE), REPLAY_B_SHAPE, DataType.FLOAT));
            }
            INDArray out = sd.output(inputs, REPLAY_OUTPUT).get(REPLAY_OUTPUT);
            assertNotNull(out, "the replay graph produced no output at step " + step);
            outputs[step] = out.dup('c').toFloatVector();
        }
        return outputs;
    }

    /** VulkanMatmulShapesTest.values: k/64 with |k| <= 32, exact in f32. */
    private static float[] replayValues(int step, int operand, long[] shape) {
        long length = 1;
        for (long d : shape) length *= d;
        float[] out = new float[(int) length];
        long seed = step * 7919L + operand * 104729L;
        for (int i = 0; i < out.length; i++) {
            long mix = i * 1103L + seed + (i >>> 5) * 13L + (i % 7) * 389L;
            out[i] = (int) (Math.floorMod(mix, 65L) - 32L) / 64.0f;
        }
        return out;
    }

    /**
     * The plan compiled as Vulkan segments and replayed recorded Vulkan command buffers,
     * which only a live VulkanReplayHandle does (see the REPLAY_* constants).
     */
    private static void assertReplayingOnVulkan(SameDiff sd, String label) {
        assertTrue(sd.dsp().isCompiled(), label + ": a native DSP plan must be compiled");
        DspPlanAssertions.assertAllSegmentsCompiledWith(sd, "Vulkan", label);
        assertTrue(DspPlanAssertions.getTotalGraphReplays(sd) > 0,
                label + ": the plan must replay a recorded Vulkan command buffer");
    }

    /** Re-prepare the plan only when none is compiled (after a suspend dropped it). */
    private static void ensureNativePlan(SameDiff sd, int device) {
        if (!sd.dsp().isCompiled()) {
            prepareNativePlan(sd, device);
        }
    }

    private static float[] logits(SameDiff sd, int token, int position) {
        Map<String, INDArray> placeholders = new HashMap<>();
        placeholders.put(INPUT, Nd4j.createFromArray(new float[][]{inputRow(token, position)}));
        INDArray out = sd.output(placeholders, LOGITS).get(LOGITS);
        assertNotNull(out, "decoder produced no logits");
        return out.toFloatVector();
    }

    /** Greedy decode: each step's argmax token feeds the next step. */
    private static int[] decode(SameDiff sd, int startToken, int startPosition, int steps) {
        int[] tokens = new int[steps];
        int token = startToken;
        for (int step = 0; step < steps; step++) {
            token = argmax(logits(sd, token, startPosition + step));
            tokens[step] = token;
        }
        return tokens;
    }

    private static float[] inputRow(int token, int position) {
        float[] row = new float[VOCAB];
        for (int i = 0; i < VOCAB; i++) {
            row[i] = 0.05f * (float) Math.sin(0.5 * position + 0.3 * i);
        }
        row[token] += 1.0f;
        return row;
    }

    private static float[][] weights(int rows, int cols, float a, float b) {
        float[][] w = new float[rows][cols];
        for (int r = 0; r < rows; r++) {
            for (int c = 0; c < cols; c++) {
                w[r][c] = (float) Math.sin(a * (r + 1) + b * (c + 1) + 0.01 * r * c);
            }
        }
        return w;
    }

    private static float[] ramp(int length, float step) {
        float[] values = new float[length];
        for (int i = 0; i < length; i++) values[i] = i * step - 3.0f;
        return values;
    }

    private static int argmax(float[] values) {
        int best = 0;
        for (int i = 1; i < values.length; i++) {
            if (values[i] > values[best]) best = i;
        }
        return best;
    }

    private static int[] concat(int[] first, int[] second) {
        int[] out = Arrays.copyOf(first, first.length + second.length);
        System.arraycopy(second, 0, out, first.length, second.length);
        return out;
    }

    private static void assertTokensInRange(int[] tokens, String label) {
        for (int token : tokens) {
            assertTrue(token >= 0 && token < VOCAB, label + ": token out of range: " + Arrays.toString(tokens));
        }
    }

    /**
     * Work that must hard-fail with an exception naming the device loss. The native check
     * (array/vulkan/DataBuffer.cpp throwIfDeviceLost / throwIfContentsLost, NDArray
     * waitForVulkanDevice) throws with "(VK_ERROR_DEVICE_LOST)" in its text; throwException
     * records it in the calling thread's error reference (the one lastErrorMessage() reads) and
     * the Java side carries it into the exception: OpaqueDataBuffer's allocation failure
     * ("Allocation failed: [...]"), VulkanExecutioner.checkNativeError ("Vulkan native error
     * ..."), or JavaCPP's std::exception translation for direct binding calls such as
     * dbSyncToPrimary.
     */
    private static void expectLostFailure(String label, Runnable work) {
        try {
            work.run();
        } catch (Throwable t) {
            assertTrue(mentionsLoss(t), label + " failed, but not with a device-loss error: " + describe(t));
            return;
        }
        fail(label + " must hard-fail after a device loss, but it succeeded");
    }

    /**
     * Reads {@code array}: returns false when it reads back exactly {@code expected}, true when
     * the read failed with a LOST error. Any other outcome (wrong values, other errors) fails.
     */
    private static boolean readsExactlyOrReportsLost(INDArray array, float[] expected, String label) {
        float[] actual;
        try {
            actual = array.toFloatVector();
        } catch (Throwable t) {
            assertTrue(mentionsLoss(t), label + ": the read failed, but not with a LOST error: " + describe(t));
            return true;
        }
        assertArrayEquals(expected, actual, 0.0f,
                label + ": an array readable after a device loss must hold its exact values");
        return false;
    }

    /** Whether the exception chain itself carries the native VK_ERROR_DEVICE_LOST text. */
    private static boolean mentionsLoss(Throwable t) {
        for (Throwable cause = t; cause != null; cause = cause.getCause()) {
            String message = cause.getMessage();
            if (message != null && message.contains("VK_ERROR_DEVICE_LOST")) return true;
            if (cause.getCause() == cause) break;
        }
        return false;
    }

    private static String describe(Throwable t) {
        StringBuilder sb = new StringBuilder();
        for (Throwable cause = t; cause != null; cause = cause.getCause()) {
            sb.append("\n  ").append(cause.getClass().getName()).append(": ").append(cause.getMessage());
            if (cause.getCause() == cause) break;
        }
        sb.append("\n  native: ").append(nativeOps.lastErrorMessage());
        return sb.toString();
    }
}
