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

package org.eclipse.deeplearning4j.nd4j.linalg.framework.device;

import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.nd4j.linalg.api.device.DeviceMemoryManager;
import org.nd4j.linalg.api.device.DeviceType;
import org.nd4j.linalg.api.device.StubDeviceDescriptor;

import java.util.Arrays;
import java.util.List;
import java.util.Map;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Regression test: {@code selectBestGpu()}/{@code selectBestGpuForAllocation()} must derive the
 * device list and free memory from the same authority {@code getMemoryStats()}/{@code
 * canAllocate()} use (the registered device set, which {@code configureStubTopology()}
 * populates), not from a separate native device-count query. Under a stub topology the two
 * paths must agree on which device has the most available memory.
 */
public class DeviceMemoryManagerSelectBestGpuStubTopologyTest {

    private DeviceMemoryManager memMgr;

    @BeforeEach
    void setUp() {
        memMgr = DeviceMemoryManager.getInstance();
    }

    @AfterEach
    void tearDown() {
        memMgr.clearStubTopology();
    }

    @Test
    void selectBestGpuPicksStubDeviceWithMostSimulatedFreeMemory() {
        StubDeviceDescriptor gpu0 = StubDeviceDescriptor.builder(DeviceType.CUDA_GPU, 0)
                .totalMemory(24L * 1024 * 1024 * 1024)
                .availableMemory(2L * 1024 * 1024 * 1024)
                .build();
        StubDeviceDescriptor gpu1 = StubDeviceDescriptor.builder(DeviceType.CUDA_GPU, 1)
                .totalMemory(24L * 1024 * 1024 * 1024)
                .availableMemory(16L * 1024 * 1024 * 1024)
                .build();
        StubDeviceDescriptor gpu2 = StubDeviceDescriptor.builder(DeviceType.CUDA_GPU, 2)
                .totalMemory(24L * 1024 * 1024 * 1024)
                .availableMemory(8L * 1024 * 1024 * 1024)
                .build();
        List<StubDeviceDescriptor> stubs = Arrays.asList(gpu0, gpu1, gpu2);
        memMgr.configureStubTopology(stubs);

        // Ground truth from the same authority getMemoryStats()/canAllocate() use.
        Map<String, DeviceMemoryManager.DeviceMemoryStats> stats = memMgr.getMemoryStats();
        assertEquals(16L * 1024 * 1024 * 1024, stats.get(gpu1.getDeviceId()).available);
        assertTrue(memMgr.canAllocate(gpu1, 15L * 1024 * 1024 * 1024));
        assertFalse(memMgr.canAllocate(gpu0, 15L * 1024 * 1024 * 1024));
        assertFalse(memMgr.canAllocate(gpu2, 15L * 1024 * 1024 * 1024));

        int best = memMgr.selectBestGpu();
        assertEquals(1, best,
                "selectBestGpu() must pick the stub device (index 1) with the most simulated free memory, "
                        + "consistent with getMemoryStats()/canAllocate()");

        int bestForAllocation = memMgr.selectBestGpuForAllocation(15L * 1024 * 1024 * 1024, null);
        assertEquals(1, bestForAllocation,
                "selectBestGpuForAllocation() must pick the stub device satisfying the request with the most "
                        + "free memory, consistent with getMemoryStats()/canAllocate()");
    }

    @Test
    void selectBestGpuForAllocationReturnsNoDeviceAvailableWhenNoStubFits() {
        StubDeviceDescriptor gpu0 = StubDeviceDescriptor.builder(DeviceType.CUDA_GPU, 0)
                .totalMemory(8L * 1024 * 1024 * 1024)
                .availableMemory(1L * 1024 * 1024 * 1024)
                .build();
        StubDeviceDescriptor gpu1 = StubDeviceDescriptor.builder(DeviceType.CUDA_GPU, 1)
                .totalMemory(8L * 1024 * 1024 * 1024)
                .availableMemory(2L * 1024 * 1024 * 1024)
                .build();
        memMgr.configureStubTopology(Arrays.asList(gpu0, gpu1));

        assertFalse(memMgr.canAllocate(gpu0, 4L * 1024 * 1024 * 1024));
        assertFalse(memMgr.canAllocate(gpu1, 4L * 1024 * 1024 * 1024));

        int result = memMgr.selectBestGpuForAllocation(4L * 1024 * 1024 * 1024, null);
        assertEquals(DeviceMemoryManager.NO_DEVICE_AVAILABLE, result);
    }
}
