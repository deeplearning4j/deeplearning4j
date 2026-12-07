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

package org.eclipse.deeplearning4j.nd4j.linalg.api.buffer;

import lombok.extern.slf4j.Slf4j;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.linalg.BaseNd4jTestWithBackends;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.device.DeviceDescriptor;
import org.nd4j.linalg.api.device.DeviceMemoryManager;
import org.nd4j.linalg.api.device.DeviceType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.executioner.OpExecutioner;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;
import org.nd4j.nativeblas.NativeOps;
import org.nd4j.nativeblas.NativeOpsHolder;

import java.util.Map;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * Lightweight (MB-scale) multi-GPU failover and automatic GPU shifting tests for both
 * CUDA and Vulkan backends.
 *
 * <p>Uses {@link SimulatedMultiGpuMemoryScope} (backed by native per-device
 * {@code Environment.setDeviceLimit} caps and pinned-host limits) so OOM handlers,
 * Step-2 cross-GPU failover, Step-3 pinned-host fallback, hard OOM, and DSP automatic
 * device placement/shifting are all verified with a few megabytes of allocations instead
 * of saturating gigabytes of GPU VRAM.</p>
 */
@Slf4j
@DisplayName("Small-Budget Multi-GPU Failover and Automatic Shifting Tests (CUDA + Vulkan)")
public class SmallBudgetMultiGpuFailoverAndShiftTest extends BaseNd4jTestWithBackends {

    private static final long MIB = 1024L * 1024L;

    @Override
    public char ordering() {
        return 'c';
    }

    private static boolean isGpuAcceleratorBackend() {
        OpExecutioner.ExecutionerType type = Nd4j.getExecutioner().type();
        return type == OpExecutioner.ExecutionerType.CUDA
                || type == OpExecutioner.ExecutionerType.VULKAN;
    }

    private static int gpuDeviceCount() {
        if (!isGpuAcceleratorBackend()) {
            return 0;
        }
        return NativeOpsHolder.getInstance().getDeviceNativeOps().getAvailableDevices();
    }

    /**
     * Capping GPU 0 to a tiny headroom (4 MiB) while leaving GPU 1 uncapped must let a 2 MiB
     * array stay on GPU 0 and fail over a 4 MiB array via Step 2 (cross-GPU / host-resident
     * without charging Step-3 pinned-host bytes), while keeping computation exact.
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testSmallCapTriggersStep2FailoverWithoutPinnedCharge(Nd4jBackend backend) {
        assumeTrue(gpuDeviceCount() >= 2, "Requires at least 2 CUDA or Vulkan GPUs");

        INDArray smallOnDev0 = null;
        INDArray overflowed = null;
        INDArray doubled = null;
        try (SimulatedMultiGpuMemoryScope sim = SimulatedMultiGpuMemoryScope.capture()) {
            sim.selectDevice(0);
            sim.capDeviceHeadroom(0, 4L * MIB);
            sim.capDevice(1, 0L); // uncapped alternate GPU

            long pinnedBefore = sim.currentPinnedHostUsed();
            long counter0Before = sim.currentDeviceCounter(0);

            // 2 MiB fits inside GPU 0's 4 MiB headroom
            smallOnDev0 = Nd4j.ones(DataType.FLOAT, 512, 1024); // 2 MiB
            long counter0AfterSmall = sim.currentDeviceCounter(0);
            assertTrue(counter0AfterSmall >= counter0Before + 2L * MIB,
                    "2 MiB allocation within cap should be charged to GPU 0 (before="
                            + counter0Before + ", after=" + counter0AfterSmall + ")");

            // 4 MiB exceeds remaining ~2 MiB headroom on GPU 0 -> Step 2 failover
            overflowed = Nd4j.valueArrayOf(new long[]{1024, 1024}, 3.0f, DataType.FLOAT); // 4 MiB
            long pinnedAfterStep2 = sim.currentPinnedHostUsed();
            assertEquals(pinnedBefore, pinnedAfterStep2,
                    "Step 2 failover with an uncapped alternate GPU must not charge Step 3 pinned-host bytes");

            // Overflowed buffer must remain fully usable by backend ops
            doubled = overflowed.add(2.0f);
            assertEquals(5.0f, doubled.getFloat(0, 0), 1e-4f);
            assertEquals(5.0f, doubled.getFloat(1023, 1023), 1e-4f);
        } finally {
            if (doubled != null) doubled.close();
            if (overflowed != null) overflowed.close();
            if (smallOnDev0 != null) smallOnDev0.close();
        }
    }

    /**
     * Capping BOTH GPU 0 and GPU 1 to 1 MiB headroom (without any device-exclusion workaround)
     * must skip capped GPU 1 in Step 2, route a 4 MiB allocation to Step 3 pinned-host memory,
     * and throw a clean OOM when pinned-host headroom is also capped below 4 MiB.
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testAllGpusCappedAdvancesToStep3PinnedHostAndHardOom(Nd4jBackend backend) {
        assumeTrue(gpuDeviceCount() >= 2, "Requires at least 2 CUDA or Vulkan GPUs");
        NativeOps ops = NativeOpsHolder.getInstance().getDeviceNativeOps();

        INDArray pinnedOverflow = null;
        INDArray verified = null;
        try (SimulatedMultiGpuMemoryScope sim = SimulatedMultiGpuMemoryScope.capture()) {
            sim.selectDevice(0);
            int count = gpuDeviceCount();
            for (int d = 0; d < count; d++) {
                sim.capDeviceHeadroom(d, 1L * MIB);
            }
            sim.setPinnedHostLimit(0L); // unlimited pinned host for Step 3 verification

            long pinnedBefore = sim.currentPinnedHostUsed();

            // 4 MiB exceeds every GPU's 1 MiB cap -> Step 2 skips all capped GPUs -> Step 3 pinned host
            pinnedOverflow = Nd4j.valueArrayOf(new long[]{1024, 1024}, 4.5f, DataType.FLOAT);
            long pinnedAfter = sim.currentPinnedHostUsed();
            assertTrue(pinnedAfter >= pinnedBefore + 4L * MIB,
                    "With every GPU capped below 4 MiB, allocation must advance past Step 2 to Step 3 pinned host "
                            + "(pinnedBefore=" + pinnedBefore + ", pinnedAfter=" + pinnedAfter + ")");

            // Verify pinned-host buffer computes accurately
            verified = pinnedOverflow.mul(2.0f);
            assertEquals(9.0f, verified.getFloat(0, 0), 1e-4f);
            assertEquals(9.0f, verified.getFloat(1023, 1023), 1e-4f);

            // Now also cap Step 3 pinned-host headroom to 1 MiB -> next 4 MiB allocation must throw OOM
            sim.capPinnedHostHeadroom(1L * MIB);
            assertThrows(Throwable.class, () -> {
                try (INDArray shouldFail = Nd4j.ones(DataType.FLOAT, 1024, 1024)) {
                    assertNotNull(shouldFail);
                }
            }, "Exceeding every GPU cap AND the pinned-host limit must throw out-of-memory");
            ops.clearLastError();
        } finally {
            if (verified != null) verified.close();
            if (pinnedOverflow != null) pinnedOverflow.close();
            ops.clearLastError();
        }

        // After scope teardown restores limits, normal allocation must succeed cleanly
        try (INDArray recovered = Nd4j.ones(DataType.FLOAT, 256, 256)) {
            assertEquals(1.0f, recovered.getFloat(0, 0), 1e-4f);
        }
    }

    /**
     * A lightweight SameDiff DSP graph (~12 MiB of intermediates) with GPU 0 capped at 4 MiB
     * headroom and GPU 1 uncapped must execute cleanly and match the uncapped reference output,
     * exercising small-cap placement and automatic GPU shifting on both CUDA and Vulkan.
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testDspSmallCapShiftsExecutionAndMatchesReference(Nd4jBackend backend) {
        assumeTrue(gpuDeviceCount() >= 2, "Requires at least 2 CUDA or Vulkan GPUs");

        int rows = 512;
        int cols = 1024; // 2 MiB per FP32 tensor
        INDArray xData = Nd4j.rand(DataType.FLOAT, rows, cols);
        INDArray wData = Nd4j.rand(DataType.FLOAT, cols, cols);
        INDArray refOutput = null;

        try {
            // Uncapped single-GPU reference
            try (SameDiff ref = buildChainGraph(xData, wData)) {
                refOutput = ref.outputAll(null).get("out").dup();
            }

            // Cap GPU 0 to 4 MiB headroom (smaller than the graph's ~12 MiB working set) while GPU 1 is uncapped
            try (SimulatedMultiGpuMemoryScope sim = SimulatedMultiGpuMemoryScope.capture();
                 SameDiff sd = buildChainGraph(xData, wData)) {
                sim.selectDevice(0);
                sim.capDeviceHeadroom(0, 4L * MIB);
                sim.capDevice(1, 0L);

                sd.setDspAutoCompileEnabled(true);
                Map<String, INDArray> outputs = sd.outputAll(null);
                INDArray actual = outputs.get("out");
                assertNotNull(actual);
                assertTrue(actual.equalsWithEps(refOutput, 1e-3),
                        "Small-cap DSP execution must match uncapped reference (maxDiff="
                                + refOutput.sub(actual).amaxNumber().doubleValue() + ")");
            }
        } finally {
            if (refOutput != null) refOutput.close();
            wData.close();
            xData.close();
        }
    }

    /**
     * Verify {@link DeviceMemoryManager} cap-subtraction under simulation mode and symmetric
     * {@code recordSimulatedDeallocation}.
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testDeviceMemoryManagerSimulationAndCapAccounting(Nd4jBackend backend) {
        DeviceMemoryManager mgr = DeviceMemoryManager.getInstance();
        DeviceDescriptor dev = mgr.getDefaultDevice();
        assertNotNull(dev, "Default device must be registered");
        int simId = dev.getDeviceType() == DeviceType.CPU
                ? DeviceMemoryManager.CPU_DEVICE_ID
                : dev.getDeviceIndex();
        long prevCap = mgr.getMemoryCap(dev);
        long baseAlloc = mgr.getAllocatedMemory(dev);
        boolean allocatedRecorded = false;
        try {
            // Regime 1: cap-bounded (cap headroom 16 MiB < simulated free 32 MiB)
            mgr.setMemoryCap(dev, baseAlloc + 16L * MIB);
            mgr.setMemorySimulationEnabled(true);
            mgr.setSimulatedFreeMemory(simId, 32L * MIB);

            assertEquals(16L * MIB, mgr.getAvailableMemory(dev),
                    "Cap headroom (16 MiB) must bound simulated free memory (32 MiB)");

            mgr.recordAllocation(dev, 6L * MIB);
            allocatedRecorded = true;
            assertEquals(10L * MIB, mgr.getAvailableMemory(dev),
                    "Allocated bytes must be subtracted from cap even when simulation is enabled");

            mgr.recordDeallocation(dev, 6L * MIB);
            allocatedRecorded = false;
            assertEquals(16L * MIB, mgr.getAvailableMemory(dev),
                    "recordDeallocation must restore cap headroom cleanly under simulation");

            // Regime 2: simulated-free-bounded (cap headroom 32 MiB > simulated free 16 MiB)
            mgr.setMemoryCap(dev, baseAlloc + 32L * MIB);
            mgr.setSimulatedFreeMemory(simId, 16L * MIB);
            assertEquals(16L * MIB, mgr.getAvailableMemory(dev));

            mgr.recordSimulatedAllocation(simId, 9L * MIB);
            assertEquals(7L * MIB, mgr.getAvailableMemory(dev),
                    "Remaining simulated free (7 MiB) must bound remaining cap (23 MiB)");

            mgr.recordSimulatedDeallocation(simId, 5L * MIB);
            assertEquals(12L * MIB, mgr.getAvailableMemory(dev),
                    "recordSimulatedDeallocation must restore simulated free memory cleanly");

            mgr.recordSimulatedDeallocation(simId, 100L * MIB);
            assertEquals(16L * MIB, mgr.getAvailableMemory(dev),
                    "recordSimulatedDeallocation must clamp simulated allocated bytes at 0");
        } finally {
            if (allocatedRecorded) {
                mgr.recordDeallocation(dev, 6L * MIB);
            }
            mgr.clearAllMemorySimulation();
            mgr.setMemoryCap(dev, prevCap);
        }
    }

    private static SameDiff buildChainGraph(INDArray xData, INDArray wData) {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.var("x", xData.dup());
        SDVariable w = sd.var("w", wData.dup());
        SDVariable h1 = sd.nn.relu("h1", sd.mmul("m1", x, w), 0.0);
        SDVariable h2 = sd.math.add("h2", h1, x);
        SDVariable h3 = sd.nn.relu("h3", sd.mmul("m2", h2, w), 0.0);
        sd.math.add("out", h3, h2);
        return sd;
    }
}
