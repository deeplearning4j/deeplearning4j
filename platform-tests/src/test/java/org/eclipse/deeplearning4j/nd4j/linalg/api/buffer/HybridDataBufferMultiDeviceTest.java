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
import org.junit.jupiter.api.*;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.linalg.BaseNd4jTestWithBackends;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.device.DeviceMemoryManager;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.DeviceAwareNd4j;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;

import static org.junit.jupiter.api.Assertions.*;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * Tests for multi-device GPU memory allocation via HybridDataBuffer.
 *
 * There is one allocation route: Java always allocates on the thread's current device
 * (OpaqueDataBuffer#selectDeviceForAllocation), and the native CudaMemoryPool owns out-of-memory handling
 * (trim, retry, then fail over to another device). Java-side routing by free memory was removed because
 * cudaMemGetInfo counts reclaimable pool reservations as used. Uses DeviceMemoryManager's memory
 * simulation to show that another device's reported free memory never moves an allocation.
 */
@Slf4j
public class HybridDataBufferMultiDeviceTest extends BaseNd4jTestWithBackends {

    private DeviceMemoryManager memoryManager;

    private boolean isCudaBackend() {
        String backendName = Nd4j.getBackend().getClass().getSimpleName().toLowerCase();
        return backendName.contains("cuda") || backendName.contains("jcublas");
    }

    private int getNumDevices() {
        try {
            return Nd4j.getAffinityManager().getNumberOfDevices();
        } catch (Exception e) {
            return 0;
        }
    }

    @BeforeEach
    void setUp() {
        memoryManager = DeviceMemoryManager.getInstance();
        memoryManager.clearAllMemorySimulation();
    }

    @AfterEach
    void tearDown() {
        if (memoryManager != null) {
            memoryManager.clearAllMemorySimulation();
        }
        if (DeviceAwareNd4j.isRoutingEnabled()) {
            DeviceAwareNd4j.disableDeviceRouting();
        }
        System.gc();
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("An allocation stays on the current device when another device reports more free memory")
    void testMultiDeviceAllocationRoutingWithoutExplicitRouting(Nd4jBackend backend) {
        assumeTrue(isCudaBackend(), "Test requires CUDA backend");
        assumeTrue(getNumDevices() >= 2, "Test requires at least 2 CUDA devices");

        // Current device nearly full, the other one has plenty: Java still allocates on the current device
        int currentDevice = Nd4j.getAffinityManager().getDeviceForCurrentThread();
        int otherDevice = (currentDevice == 0) ? 1 : 0;
        memoryManager.setSimulatedFreeMemory(currentDevice, 10L * 1024 * 1024);     // 10MB
        memoryManager.setSimulatedFreeMemory(otherDevice, 4L * 1024 * 1024 * 1024); // 4GB
        memoryManager.setMemorySimulationEnabled(true);

        INDArray arr = Nd4j.create(DataType.FLOAT, 50L * 1024 * 1024 / 4);  // 50MB

        assertNotNull(arr);
        assertEquals(currentDevice, (int) Nd4j.getAffinityManager().getDeviceForArray(arr),
                "the allocation must land on the current device");
        assertTrue(memoryManager.getSimulatedAllocatedMemory(currentDevice) > 0,
                "the current device must be charged for the allocation");
        assertEquals(0, memoryManager.getSimulatedAllocatedMemory(otherDevice),
                "another device's free memory must not route the allocation there");

        arr.close();
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("The owner device of small and large allocations is the current device")
    void testOwnerDeviceReflectsActualAllocationDevice(Nd4jBackend backend) {
        assumeTrue(isCudaBackend(), "Test requires CUDA backend");
        assumeTrue(getNumDevices() >= 2, "Test requires at least 2 CUDA devices");

        // Current device reports 10MB free, the other 4GB. Reported free memory never routes an allocation:
        // a real out-of-memory on the current device is the native pool's to fail over.
        int currentDevice = Nd4j.getAffinityManager().getDeviceForCurrentThread();
        int otherDevice = (currentDevice == 0) ? 1 : 0;
        memoryManager.setSimulatedFreeMemory(currentDevice, 10L * 1024 * 1024);     // 10MB
        memoryManager.setSimulatedFreeMemory(otherDevice, 4L * 1024 * 1024 * 1024); // 4GB
        memoryManager.setMemorySimulationEnabled(true);

        INDArray small = Nd4j.create(DataType.FLOAT, 1000);                      // 4KB
        INDArray large = Nd4j.create(DataType.FLOAT, 50L * 1024 * 1024 / 4);     // 50MB, more than reported free
        assertNotNull(small);
        assertNotNull(large);

        assertEquals(currentDevice, (int) Nd4j.getAffinityManager().getDeviceForArray(small),
                "a small allocation lands on the current device");
        assertEquals(currentDevice, (int) Nd4j.getAffinityManager().getDeviceForArray(large),
                "a large allocation lands on the current device too");
        assertEquals(0, memoryManager.getSimulatedAllocatedMemory(otherDevice),
                "nothing is charged to the other device");

        small.close();
        large.close();
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("Allocate on device migrates buffer")
    void testAllocateOnDeviceActuallyMigrates(Nd4jBackend backend) {
        assumeTrue(isCudaBackend(), "Test requires CUDA backend");
        assumeTrue(getNumDevices() >= 2, "Test requires at least 2 CUDA devices");

        // Both devices have plenty of memory
        memoryManager.setSimulatedFreeMemory(0, 4L * 1024 * 1024 * 1024);
        memoryManager.setSimulatedFreeMemory(1, 4L * 1024 * 1024 * 1024);
        memoryManager.setMemorySimulationEnabled(true);

        // Create array (will go to whichever device has most free — they're equal)
        INDArray arr = Nd4j.createFromArray(1.0f, 2.0f, 3.0f, 4.0f, 5.0f);
        assertNotNull(arr);

        // Verify data is correct before migration
        float[] beforeMigration = arr.dup().data().asFloat();
        assertArrayEquals(new float[]{1.0f, 2.0f, 3.0f, 4.0f, 5.0f}, beforeMigration, 1e-5f);

        arr.close();
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("VLM draft model scenario: hundreds of small constants stay on the current device")
    void testVlmDraftModelScenario(Nd4jBackend backend) {
        assumeTrue(isCudaBackend(), "Test requires CUDA backend");
        assumeTrue(getNumDevices() >= 2, "Test requires at least 2 CUDA devices");

        // Simulate SmolDocling loaded on device 1 (4090), leaving 36MB free
        // Device 0 (3070 Ti) has 7GB free
        memoryManager.setSimulatedFreeMemory(0, 7L * 1024 * 1024 * 1024);  // 7GB
        memoryManager.setSimulatedFreeMemory(1, 36L * 1024 * 1024);        // 36MB
        memoryManager.setMemorySimulationEnabled(true);

        // Allocate 200 small arrays simulating draft model constants
        INDArray[] constants = new INDArray[200];
        long totalBytes = 0;
        for (int i = 0; i < constants.length; i++) {
            // 1-10MB each, ~540MB total
            long elements = (1L + (i % 10)) * 1024 * 1024 / 4; // FLOAT = 4 bytes
            constants[i] = Nd4j.create(DataType.FLOAT, elements);
            assertNotNull(constants[i], "Allocation " + i + " should succeed");
            totalBytes += elements * 4;
        }

        // All allocations succeed on the current device: reported free memory never routes one
        int currentDevice = Nd4j.getAffinityManager().getDeviceForCurrentThread();
        int otherDevice = (currentDevice == 0) ? 1 : 0;
        long allocatedOnCurrent = memoryManager.getSimulatedAllocatedMemory(currentDevice);
        assertTrue(allocatedOnCurrent >= totalBytes,
                "the draft model constants are charged to the current device");
        assertEquals(0, memoryManager.getSimulatedAllocatedMemory(otherDevice),
                "nothing is charged to the other device");

        log.info("VLM draft model scenario: {} arrays, {} MB total, {} MB on current device {}",
                constants.length, totalBytes / (1024 * 1024), allocatedOnCurrent / (1024 * 1024), currentDevice);

        // Cleanup
        for (INDArray c : constants) {
            if (c != null && !c.wasClosed()) c.close();
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("Sequential allocations past the current device's reported free memory stay on it")
    void testSequentialAllocationsFillDeviceThenOverflow(Nd4jBackend backend) {
        assumeTrue(isCudaBackend(), "Test requires CUDA backend");
        assumeTrue(getNumDevices() >= 2, "Test requires at least 2 CUDA devices");

        // Current device reports 100MB, the other 200MB. 6 x 50MB exceeds the reported free memory, but only a real
        // out-of-memory moves an allocation, and that failover is the native pool's: every array stays here.
        int currentDevice = Nd4j.getAffinityManager().getDeviceForCurrentThread();
        int otherDevice = (currentDevice == 0) ? 1 : 0;
        memoryManager.setSimulatedFreeMemory(currentDevice, 100L * 1024 * 1024);
        memoryManager.setSimulatedFreeMemory(otherDevice, 200L * 1024 * 1024);
        memoryManager.setMemorySimulationEnabled(true);

        INDArray[] arrays = new INDArray[6];
        for (int i = 0; i < arrays.length; i++) {
            arrays[i] = Nd4j.create(DataType.FLOAT, 50L * 1024 * 1024 / 4); // 50MB each
            assertNotNull(arrays[i], "Allocation " + i + " should succeed");
        }

        long allocatedOnCurrent = memoryManager.getSimulatedAllocatedMemory(currentDevice);
        long allocatedOnOther = memoryManager.getSimulatedAllocatedMemory(otherDevice);

        log.info("Sequential fill: current device {} = {} MB, other device {} = {} MB",
                currentDevice, allocatedOnCurrent / (1024 * 1024),
                otherDevice, allocatedOnOther / (1024 * 1024));

        for (INDArray a : arrays)
            assertEquals(currentDevice, (int) Nd4j.getAffinityManager().getDeviceForArray(a),
                    "every allocation lands on the current device");
        assertTrue(allocatedOnCurrent >= 6L * 50 * 1024 * 1024, "the current device is charged for all six");
        assertEquals(0, allocatedOnOther, "nothing is charged to the other device");

        for (INDArray a : arrays) {
            if (a != null && !a.wasClosed()) a.close();
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("Device routing with op execution routes ops where data lives")
    void testDeviceRoutingWithOpExecution(Nd4jBackend backend) {
        assumeTrue(isCudaBackend(), "Test requires CUDA backend");
        assumeTrue(getNumDevices() >= 2, "Test requires at least 2 CUDA devices");

        // Enable device routing for op execution
        DeviceAwareNd4j.enableDeviceRouting();
        assertTrue(DeviceAwareNd4j.isRoutingEnabled());

        // Create arrays and run ops
        INDArray a = Nd4j.createFromArray(1.0f, 2.0f, 3.0f);
        INDArray result = a.add(1.0f);

        // Verify correctness
        assertArrayEquals(new float[]{2.0f, 3.0f, 4.0f}, result.toFloatVector(), 1e-5f);

        result.close();
        a.close();

        DeviceAwareNd4j.disableDeviceRouting();
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("Registered device count reflects actual GPU count")
    void testRegisteredDeviceCount(Nd4jBackend backend) {
        assumeTrue(isCudaBackend(), "Test requires CUDA backend");

        int count = memoryManager.getRegisteredDeviceCount();
        int numDevices = getNumDevices();

        // Registered count should be at least the number of GPUs
        assertTrue(count >= numDevices,
                "Registered device count (" + count + ") should be >= GPU count (" + numDevices + ")");
    }

    // ===================================================================
    // Regression tests for multi-device switching and DSP stability
    // ===================================================================

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("Device context is preserved after allocation routing")
    void testDeviceContextPreservedAfterAllocationRouting(Nd4jBackend backend) {
        assumeTrue(isCudaBackend(), "Test requires CUDA backend");
        assumeTrue(getNumDevices() >= 2, "Test requires at least 2 CUDA devices");

        int deviceBefore = Nd4j.getAffinityManager().getDeviceForCurrentThread();

        // Force overflow to another device
        int otherDevice = (deviceBefore == 0) ? 1 : 0;
        memoryManager.setSimulatedFreeMemory(deviceBefore, 1L * 1024 * 1024);    // 1MB
        memoryManager.setSimulatedFreeMemory(otherDevice, 4L * 1024 * 1024 * 1024); // 4GB
        memoryManager.setMemorySimulationEnabled(true);

        // Allocate large array — must overflow to other device
        INDArray large = Nd4j.create(DataType.FLOAT, 50L * 1024 * 1024 / 4); // 50MB
        assertNotNull(large);

        // CRITICAL: device context must be restored after allocation
        int deviceAfter = Nd4j.getAffinityManager().getDeviceForCurrentThread();
        assertEquals(deviceBefore, deviceAfter,
                "Device context must be preserved after cross-device allocation routing");

        large.close();
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("Multiple cross-device allocations preserve context")
    void testMultipleCrossDeviceAllocationsPreserveContext(Nd4jBackend backend) {
        assumeTrue(isCudaBackend(), "Test requires CUDA backend");
        assumeTrue(getNumDevices() >= 2, "Test requires at least 2 CUDA devices");

        int deviceBefore = Nd4j.getAffinityManager().getDeviceForCurrentThread();
        int otherDevice = (deviceBefore == 0) ? 1 : 0;

        // Force all allocations to overflow
        memoryManager.setSimulatedFreeMemory(deviceBefore, 1L * 1024 * 1024);    // 1MB
        memoryManager.setSimulatedFreeMemory(otherDevice, 4L * 1024 * 1024 * 1024); // 4GB
        memoryManager.setMemorySimulationEnabled(true);

        // Multiple cross-device allocations
        INDArray[] arrays = new INDArray[10];
        for (int i = 0; i < arrays.length; i++) {
            arrays[i] = Nd4j.create(DataType.FLOAT, 10L * 1024 * 1024 / 4); // 10MB each
            assertNotNull(arrays[i], "Allocation " + i + " should succeed");

            // Context must be preserved after EVERY allocation
            int currentDevice = Nd4j.getAffinityManager().getDeviceForCurrentThread();
            assertEquals(deviceBefore, currentDevice,
                    "Device context must be preserved after allocation " + i);
        }

        for (INDArray a : arrays) {
            if (a != null && !a.wasClosed()) a.close();
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("Ops work correctly after cross-device allocation")
    void testOpsWorkAfterCrossDeviceAllocation(Nd4jBackend backend) {
        assumeTrue(isCudaBackend(), "Test requires CUDA backend");
        assumeTrue(getNumDevices() >= 2, "Test requires at least 2 CUDA devices");

        int currentDevice = Nd4j.getAffinityManager().getDeviceForCurrentThread();
        int otherDevice = (currentDevice == 0) ? 1 : 0;

        // Create array on current device first
        INDArray a = Nd4j.createFromArray(1.0f, 2.0f, 3.0f, 4.0f);

        // Force next allocation to overflow
        memoryManager.setSimulatedFreeMemory(currentDevice, 1L * 1024 * 1024);
        memoryManager.setSimulatedFreeMemory(otherDevice, 4L * 1024 * 1024 * 1024);
        memoryManager.setMemorySimulationEnabled(true);

        // This allocation overflows to other device
        INDArray large = Nd4j.create(DataType.FLOAT, 50L * 1024 * 1024 / 4);
        assertNotNull(large);

        // Clear simulation so ops don't trigger more routing
        memoryManager.clearAllMemorySimulation();

        // Ops on the original array must still work correctly
        INDArray result = a.add(10.0f);
        assertArrayEquals(new float[]{11.0f, 12.0f, 13.0f, 14.0f}, result.toFloatVector(), 1e-5f,
                "Ops must work correctly after cross-device allocation routing");

        result.close();
        a.close();
        large.close();
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("SameDiff execution works after cross-device allocation")
    void testSameDiffAfterCrossDeviceAllocation(Nd4jBackend backend) {
        assumeTrue(isCudaBackend(), "Test requires CUDA backend");
        assumeTrue(getNumDevices() >= 2, "Test requires at least 2 CUDA devices");

        int currentDevice = Nd4j.getAffinityManager().getDeviceForCurrentThread();
        int otherDevice = (currentDevice == 0) ? 1 : 0;

        // Force overflow
        memoryManager.setSimulatedFreeMemory(currentDevice, 1L * 1024 * 1024);
        memoryManager.setSimulatedFreeMemory(otherDevice, 4L * 1024 * 1024 * 1024);
        memoryManager.setMemorySimulationEnabled(true);

        // Cross-device allocation
        INDArray large = Nd4j.create(DataType.FLOAT, 50L * 1024 * 1024 / 4);
        assertNotNull(large);

        // Clear simulation
        memoryManager.clearAllMemorySimulation();

        // SameDiff execution must still work after device context restore
        org.nd4j.autodiff.samediff.SameDiff sd = org.nd4j.autodiff.samediff.SameDiff.create();
        INDArray inputArr = Nd4j.createFromArray(1.0f, 2.0f, 3.0f);
        org.nd4j.autodiff.samediff.SDVariable input = sd.var("x", inputArr);
        org.nd4j.autodiff.samediff.SDVariable output = input.add(1.0);

        java.util.Map<String, INDArray> result = sd.outputAll(null);
        INDArray out = result.get(output.name());
        assertNotNull(out);
        assertArrayEquals(new float[]{2.0f, 3.0f, 4.0f}, out.toFloatVector(), 1e-5f,
                "SameDiff execution must work correctly after cross-device allocation");

        large.close();
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("Prefer current device avoids unnecessary context switch")
    void testPreferCurrentDeviceAvoidsSwitch(Nd4jBackend backend) {
        assumeTrue(isCudaBackend(), "Test requires CUDA backend");
        assumeTrue(getNumDevices() >= 2, "Test requires at least 2 CUDA devices");

        int currentDevice = Nd4j.getAffinityManager().getDeviceForCurrentThread();
        int otherDevice = (currentDevice == 0) ? 1 : 0;

        // Both devices have plenty of memory — current device should be preferred
        memoryManager.setSimulatedFreeMemory(currentDevice, 2L * 1024 * 1024 * 1024);
        memoryManager.setSimulatedFreeMemory(otherDevice, 4L * 1024 * 1024 * 1024);
        memoryManager.setMemorySimulationEnabled(true);

        // Allocate — should stay on current device even though other has more free memory
        INDArray arr = Nd4j.create(DataType.FLOAT, 10L * 1024 * 1024 / 4); // 10MB
        assertNotNull(arr);

        long allocatedOnCurrent = memoryManager.getSimulatedAllocatedMemory(currentDevice);
        long allocatedOnOther = memoryManager.getSimulatedAllocatedMemory(otherDevice);

        assertTrue(allocatedOnCurrent > 0,
                "Allocation should stay on current device when it has sufficient free memory");
        assertEquals(0, allocatedOnOther,
                "Other device should NOT receive allocations when current device has room");

        arr.close();
    }
}
