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

import lombok.extern.slf4j.Slf4j;
import org.bytedeco.javacpp.Pointer;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.parallel.Isolated;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.execution.DevicePlacementPlanner;
import org.nd4j.autodiff.samediff.execution.DynamicShapePlan;
import org.nd4j.autodiff.samediff.execution.DynamicShapeSlot;
import org.nd4j.common.tests.BaseND4JTest;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.concurrency.AffinityManager;
import org.nd4j.linalg.api.device.DeviceDescriptor;
import org.nd4j.linalg.api.device.DeviceMemoryManager;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.exception.DeviceOutOfMemoryException;
import org.nd4j.linalg.factory.Environment;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.nativeblas.NativeOps;
import org.nd4j.nativeblas.OpaqueDataBuffer;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * Automatic DSP device placement anchors a plan on the device that holds that plan's own weights,
 * never on the device with the most process-wide allocated bytes.
 *
 * <p>Those bytes count every other graph's memory: a graph dropped without close() whose plan sat
 * on another device made that device the "resident" anchor of the next model, and the next model's
 * plan was placed wholesale on it even though all of its weights were elsewhere
 * (Dsp700BgeWarmupReproTest: the [32 x 512] bge plan landed on the 8 GB card and spilled to host
 * memory while its weights and 23 GB of free memory sat on the 24 GB card).</p>
 */
@Slf4j
@Tag("cuda-only")
@Isolated("Allocates on more than one CUDA device and reads process-wide device counters")
public class DspWeightResidentPlacementTest extends BaseND4JTest {
    private static final long MiB = 1024L * 1024;

    @Override
    public DataType getDataType() {
        return DataType.FLOAT;
    }

    @Test
    void planAnchorsOnItsWeightsDeviceNotOnTheMostAllocatedDevice() {
        assumeTrue(Nd4j.getNativeOps().getAvailableDevices() >= 2, "requires two devices");
        DeviceMemoryManager devices = DeviceMemoryManager.getInstance();
        Environment env = Nd4j.getEnvironment();

        OpaqueDataBuffer foreign = null;
        try (SameDiff sd = SameDiff.create()) {
            INDArray w = Nd4j.rand(DataType.FLOAT, 512, 512).subi(0.5);
            int weightDevice = Nd4j.getAffinityManager().getDeviceForArray(w);
            int otherDevice = (weightDevice + 1) % Nd4j.getNativeOps().getAvailableDevices();
            SDVariable x = sd.placeHolder("x", DataType.FLOAT, -1, 512);
            x.mmul(sd.var("w", w)).add(1.0).mul("out", 2.0);

            // Memory that belongs to no graph of this plan, on another device, larger than
            // everything charged to the weight's device.
            long deficit = env.getDeviceCounter(weightDevice) - env.getDeviceCounter(otherDevice);
            long foreignBytes = Math.max(0L, deficit) + 64 * MiB;
            devices.switchDevice(otherDevice, "DspWeightResidentPlacementTest", "foreign allocation");
            // Device-only (allocateBoth=false): charged to the device at allocation.
            foreign = OpaqueDataBuffer.allocateDataBuffer(foreignBytes / 4, DataType.FLOAT, false);
            devices.switchDevice(weightDevice, "DspWeightResidentPlacementTest", "compile next to the weight");
            assertTrue(env.getDeviceCounter(otherDevice) > env.getDeviceCounter(weightDevice),
                    "precondition: device " + otherDevice + " must carry more process-wide allocated bytes ("
                            + env.getDeviceCounter(otherDevice) / MiB + " MiB) than the weight's device "
                            + weightDevice + " (" + env.getDeviceCounter(weightDevice) / MiB + " MiB)");

            DynamicShapePlan plan = sd.compileDynamicShapePlan("out");
            // The automatic placement path production runs on every compile.
            plan.assignDevices();
            log.info("weight on device {}, foreign {} MiB on device {}: {}", weightDevice, foreignBytes / MiB,
                    otherDevice, plan.getDeviceAssignmentSummary());
            DynamicShapeSlot[] slots = plan.getSlots();
            for (int s = 0; s < slots.length; s++) {
                assertEquals(weightDevice, slots[s].getTargetDeviceId(),
                        "slot " + s + " (" + slots[s].getOpName() + ") must stay on the device holding the plan's "
                                + "weights, not move to the device with the most allocated bytes: "
                                + plan.getDeviceAssignmentSummary());
            }
        } finally {
            if (foreign != null) foreign.closeBuffer();
        }
    }

    /**
     * A graph whose plan ran on another device than its weights gives the weights' device back all
     * of their memory on close().
     *
     * <p>Dsp700BgeWarmupReproTest's pressure run is this sequence on a full model: the weights sat
     * on device 0, ballast left device 0 almost no free memory, so the plan was placed on device 1.
     * The variable holder keeps one copy of each weight per device, and running on device 1 made a
     * device 1 copy; close() released only the copy of the device the closing thread was on (device
     * 1), so device 0 kept the original weights' 207 MB charged for the rest of the process.</p>
     */
    @Test
    void closingAGraphWhosePlanRanOnAnotherDeviceReleasesTheWeightsDevice() {
        runGraphAndAssertWeightsReleased(true);
    }

    /** Control: the same graph with its plan on the weights' device. */
    @Test
    void closingAGraphWhosePlanRanOnTheWeightsDeviceReleasesIt() {
        runGraphAndAssertWeightsReleased(false);
    }

    private void runGraphAndAssertWeightsReleased(boolean splitPlan) {
        int devices = Nd4j.getNativeOps().getAvailableDevices();
        assumeTrue(devices >= 2, "requires two devices");
        AffinityManager affinity = Nd4j.getAffinityManager();
        Environment env = Nd4j.getEnvironment();
        long[] baseline = new long[devices];
        for (int d = 0; d < devices; d++) baseline[d] = env.getDeviceCounter(d);
        log.info("[TRACKED baseline]{}", trackedState(devices));

        int weightDevice = -1;
        long weightBytes;
        List<INDArray> weights = new ArrayList<>();
        try (SameDiff sd = SameDiff.create()) {
            // 256 MiB of weights: more than the weights' device has left once the ballast below
            // fills it (the pool's soft limit floors free memory near 200 MiB), so the plan's
            // known footprint does not fit there, as bge's 207 MB did not fit its 87 MB.
            SDVariable h = sd.placeHolder("x", DataType.FLOAT, -1, 4096);
            for (int i = 0; i < 4; i++) {
                INDArray w = Nd4j.rand(DataType.FLOAT, 4096, 4096).subi(0.5).divi(64.0);
                int device = affinity.getDeviceForArray(w);
                if (weightDevice < 0) weightDevice = device;
                assertEquals(weightDevice, device, "precondition: all weights live on device " + weightDevice);
                weights.add(w);
                h = h.mmul(sd.var("w" + i, w)).add(1.0);
            }
            h.mul("out", 2.0);
            int planDevice = (weightDevice + 1) % devices;
            weightBytes = env.getDeviceCounter(weightDevice) - baseline[weightDevice];
            assertTrue(weightBytes >= 256 * MiB, "precondition: device " + weightDevice
                    + " is charged for the weights: " + weightBytes / MiB + " MiB");

            Map<String, INDArray> feed = new HashMap<>();
            feed.put("x", Nd4j.rand(DataType.FLOAT, 64, 4096));
            // Device-only ballast fills the weights' device, as the pressure run's did: placement
            // finds no room there and puts the plan on the other device, and allocations that do
            // not fit fail over through the memory pool.
            NativeOps nativeOps = Nd4j.getNativeOps();
            List<OpaqueDataBuffer> ballast = new ArrayList<>();
            try {
                if (splitPlan) {
                    DeviceMemoryManager.getInstance().switchDevice(weightDevice,
                            "DspWeightResidentPlacementTest", "ballast on the weights' device");
                }
                // Fill the device up to what it will hold (its cap, or its memory): stop at the first
                // chunk that is not charged to it, i.e. that failed over. Driver free memory cannot
                // tell, since a chunk served from memory the pool already reserved leaves it unchanged.
                long chunk = 256 * MiB;
                while (splitPlan) {
                    long charged = env.getDeviceCounter(weightDevice);
                    ballast.add(OpaqueDataBuffer.allocateDataBuffer(chunk / 4, DataType.FLOAT, false));
                    if (env.getDeviceCounter(weightDevice) - charged < chunk) break;  // the chunk failed over
                }
                log.info("device {} free after {} ballast chunks: {} MiB", weightDevice, ballast.size(),
                        nativeOps.getDeviceFreeMemory(weightDevice) / MiB);
                log.info("[TRACKED ballast]{}", trackedState(devices));
                for (int i = 0; i < 2; i++) {
                    Map<String, INDArray> out = sd.output(feed, "out");
                    try {
                        assertTrue(Double.isFinite(out.get("out").meanNumber().doubleValue()));
                    } finally {
                        out.values().forEach(INDArray::close);
                    }
                }
            } finally {
                for (OpaqueDataBuffer b : ballast) b.closeBuffer();
            }
            log.info("[TRACKED ballast released]{}", trackedState(devices));
            DynamicShapePlan plan = sd.getOrCreateSession().getDynamicShapePlanExecutor().getCurrentPlan();
            assertTrue(plan != null, "precondition: the graph ran through a DSP plan");
            boolean onPlanDevice = false;
            for (DynamicShapeSlot slot : plan.getSlots()) {
                onPlanDevice |= slot.getTargetDeviceId() == planDevice;
            }
            log.info("weights {} MiB on device {}; placement {}", weightBytes / MiB, weightDevice,
                    plan.getDeviceAssignmentSummary());
            assertEquals(splitPlan, onPlanDevice, "precondition: the plan " + (splitPlan ? "ran" : "did not run")
                    + " on device " + planDevice + ": " + plan.getDeviceAssignmentSummary());
            feed.values().forEach(INDArray::close);
        }
        // The variable holder keeps a copy per device; close() must release every one of them,
        // including the loaded arrays on the weights' device when the graph is closed from another.
        for (int i = 0; i < weights.size(); i++) {
            assertTrue(weights.get(i).wasClosed(), "close() must release loaded weight w" + i
                    + " on device " + weightDevice);
        }
        log.info("[TRACKED graph closed]{}", trackedState(devices));
        long leaked = env.getDeviceCounter(weightDevice) - baseline[weightDevice];
        assertTrue(leaked < MiB, "close() must release the weights' " + weightBytes / MiB + " MiB on device "
                + weightDevice + "; still charged: " + leaked / MiB + " MiB");
    }

    /**
     * A plan whose activations do not fit under its device's cap is sharded onto the other device
     * before anything is allocated, and computes the same result.
     *
     * <p>Placement at compile time knows no activation size. The first execution's shape pre-pass
     * does; the plan must then move the slots that would push the weights' device past its cap to
     * a device with room, peer or not, instead of allocating past the cap or spilling to host while
     * another device has room.</p>
     */
    @Test
    void planLargerThanItsDeviceCapIsShardedOntoAnotherDevice() {
        int devices = Nd4j.getNativeOps().getAvailableDevices();
        assumeTrue(devices >= 2, "requires two devices");
        DeviceMemoryManager manager = DeviceMemoryManager.getInstance();
        Environment env = Nd4j.getEnvironment();

        try (SameDiff sd = SameDiff.create()) {
            List<INDArray> weights = new ArrayList<>();
            SDVariable h = sd.placeHolder("x", DataType.FLOAT, -1, 2048);
            for (int i = 0; i < 4; i++) {
                INDArray w = Nd4j.rand(DataType.FLOAT, 2048, 2048).subi(0.5).divi(32.0);
                weights.add(w);
                h = h.mmul(sd.var("w" + i, w)).add(1.0);
            }
            h.mul("out", 2.0);
            int weightDevice = Nd4j.getAffinityManager().getDeviceForArray(weights.get(0));
            int otherDevice = (weightDevice + 1) % devices;

            // 256 MiB input; every layer produces another 256 MiB activation. The single-device
            // oracle is computed only after the graph ran: its eager intermediates would otherwise
            // be charged to the device when the cap below is derived, and freed by the deallocator
            // at an arbitrary point before the plan's placement reads the device -- leaving the cap
            // gigabytes above "room for one activation".
            INDArray x = Nd4j.rand(DataType.FLOAT, 32768, 2048).subi(0.5);

            DeviceDescriptor capped = manager.getRegisteredDevice(weightDevice);
            assertTrue(capped != null, "precondition: device " + weightDevice + " is registered");
            long previousCap = manager.getMemoryCap(capped);
            long previousLimit = env.getDeviceLimit(weightDevice);
            // The one configurable cap is the limit native allocation enforces.
            assertEquals(previousCap, previousLimit, "DeviceMemoryManager's cap must be the native device limit");

            // Room for one activation on the weights' device. The compile-time placement knows only the
            // 64 MiB of weights, which fit, so it puts the whole plan next to them; two live 256 MiB
            // activations do not fit, so the move below is the first execution's capacity placement.
            long cap = env.getDeviceCounter(weightDevice) + 256 * MiB;
            env.setDeviceLimit(weightDevice, cap);
            try {
                Map<String, INDArray> feed = new HashMap<>();
                feed.put("x", x);
                Map<String, INDArray> out = sd.output(feed, "out");
                try {
                    INDArray expected = x;
                    for (INDArray w : weights) {
                        INDArray next = expected.mmul(w).addi(1.0);
                        if (expected != x) expected.close();
                        expected = next;
                    }
                    expected.muli(2.0);
                    try {
                        assertTrue(out.get("out").equalsWithEps(expected, 1e-2),
                                "the sharded plan must compute the single-device result");
                    } finally {
                        expected.close();
                    }
                } finally {
                    out.values().forEach(INDArray::close);
                }

                Pointer handle = sd.getOrCreateSession().getDynamicShapePlanExecutor().getNativePlanHandle();
                assertTrue(handle != null && !handle.isNull(), "precondition: the graph ran through a native DSP plan");
                DynamicShapeSlot[] javaSlots = sd.getOrCreateSession().getDynamicShapePlanExecutor()
                        .getCurrentPlan().getSlots();
                NativeOps nativeOps = Nd4j.getNativeOps();
                int[] perDevice = new int[devices];
                int movedOff = 0;
                for (int s = 0; s < javaSlots.length; s++) {
                    int device = nativeOps.getPlanSlotTargetDevice(handle, s);
                    if (device >= 0 && device < devices) perDevice[device]++;
                    if (javaSlots[s].getTargetDeviceId() == weightDevice && device == otherDevice) movedOff++;
                }
                log.info("cap {} MiB on device {}; slots per device {}; moved off by capacity placement {}",
                        cap / MiB, weightDevice, Arrays.toString(perDevice), movedOff);
                assertTrue(movedOff > 0, "slots that do not fit under device " + weightDevice + "'s "
                        + cap / MiB + " MiB cap must move to device " + otherDevice + "; per device: "
                        + Arrays.toString(perDevice));
            } finally {
                env.setDeviceLimit(weightDevice, previousLimit);
            }

            // DeviceMemoryManager writes its cap through to the native limit.
            manager.setMemoryCap(capped, cap);
            try {
                assertEquals(cap, env.getDeviceLimit(weightDevice), "a DeviceMemoryManager cap is the native limit");
            } finally {
                manager.setMemoryCap(capped, previousCap);
            }
        }
    }

    /**
     * A plan the caller pinned to a device is never moved. When the pinned device cannot hold it
     * under its cap, the first execution fails as out of memory, before anything is allocated,
     * with a message naming the device, the step that does not fit and the device's cap.
     */
    @Test
    void pinnedPlanLargerThanItsDeviceCapThrowsOutOfMemory() {
        int devices = Nd4j.getNativeOps().getAvailableDevices();
        assumeTrue(devices >= 1, "requires a device");
        Environment env = Nd4j.getEnvironment();

        try (SameDiff sd = SameDiff.create()) {
            SDVariable h = sd.placeHolder("x", DataType.FLOAT, -1, 2048);
            INDArray firstWeight = null;
            for (int i = 0; i < 4; i++) {
                INDArray w = Nd4j.rand(DataType.FLOAT, 2048, 2048).subi(0.5).divi(32.0);
                if (firstWeight == null) firstWeight = w;
                h = h.mmul(sd.var("w" + i, w)).add(1.0);
            }
            h.mul("out", 2.0);
            int pinnedDevice = Nd4j.getAffinityManager().getDeviceForArray(firstWeight);

            Map<String, Integer> placement = new HashMap<>();
            for (SDVariable v : sd.variables()) placement.put(v.name(), pinnedDevice);
            sd.setCustomDevicePlacement(placement);
            sd.setPlacementStrategy(DevicePlacementPlanner.PlacementStrategy.CUSTOM);

            // 256 MiB input; every layer produces another 256 MiB activation. The pinned device has
            // room for one: the automatic placement would move the rest, a pinned one must not.
            INDArray x = Nd4j.rand(DataType.FLOAT, 32768, 2048).subi(0.5);
            long previousLimit = env.getDeviceLimit(pinnedDevice);
            long cap = env.getDeviceCounter(pinnedDevice) + 256 * MiB;
            env.setDeviceLimit(pinnedDevice, cap);
            long chargedBefore = env.getDeviceCounter(pinnedDevice);
            try {
                Map<String, INDArray> feed = new HashMap<>();
                feed.put("x", x);
                // The typed out-of-memory error reaches the caller as it is: no executor-fault wrapper around it.
                DeviceOutOfMemoryException failure = assertThrows(DeviceOutOfMemoryException.class,
                        () -> sd.output(feed, "out"),
                        "a pinned plan that does not fit its device must fail as out of memory");
                String message = failure.getMessage();
                log.info("pinned out-of-memory report: {}", message);
                assertTrue(message.contains("Out of memory: cannot allocate the pinned device placement on device "
                                + pinnedDevice),
                        "the error must say the pinned placement cannot be allocated on device "
                                + pinnedDevice + "; was: " + message);
                assertTrue(message.contains("memory cap"), "the error must report the device's cap; was: " + message);
                assertTrue(message.contains("nothing was moved"),
                        "the error must say the pinned slots were not moved; was: " + message);
                assertTrue(env.getDeviceCounter(pinnedDevice) - chargedBefore < 256 * MiB,
                        "the capacity check must fail before the plan allocates its activations on device "
                                + pinnedDevice);
            } finally {
                env.setDeviceLimit(pinnedDevice, previousLimit);
            }
        }
    }

    /** DeviceMemoryManager's per-device allocation tally, cap and pool-aware free memory. */
    private static String trackedState(int devices) {
        DeviceMemoryManager manager = DeviceMemoryManager.getInstance();
        StringBuilder line = new StringBuilder();
        for (int d = 0; d < devices; d++) {
            DeviceDescriptor device = manager.getRegisteredDevice(d);
            line.append(String.format(" dev%d{tracked=%dMiB cap=%dMiB poolAwareFree=%dMiB counter=%dMiB}", d,
                    device == null ? -1 : manager.getAllocatedMemory(device) / MiB,
                    device == null ? -1 : manager.getMemoryCap(device) / MiB,
                    manager.getPoolAwareFreeMemory(d) / MiB,
                    Nd4j.getEnvironment().getDeviceCounter(d) / MiB));
        }
        return line.toString();
    }
}
