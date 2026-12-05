/*
 *  ******************************************************************************
 *  *
 *  * This program and the accompanying materials are made available under the
 *  * terms of the Apache License, Version 2.0 which is available at
 *  * https://www.apache.org/licenses/LICENSE-2.0.
 *  *
 *  * See the NOTICE file distributed with this work for additional
 *  * information regarding copyright ownership.
 *  * Unless required by applicable law or agreed to in writing, software
 *  * distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
 *  * WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
 *  * License for the specific language governing permissions and limitations
 *  * under the License.
 *  *
 *  * SPDX-License-Identifier: Apache-2.0
 *  ******************************************************************************
 */
package org.eclipse.deeplearning4j.nd4j.linalg.api;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.parallel.Isolated;
import org.nd4j.linalg.api.concurrency.AffinityManager;
import org.nd4j.linalg.api.device.CudaDeviceDescriptor;
import org.nd4j.linalg.api.device.DeviceDescriptor;
import org.nd4j.linalg.api.device.DeviceMemoryManager;
import org.nd4j.linalg.api.device.StubDeviceDescriptor;
import org.nd4j.linalg.api.device.DeviceType;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.nativeblas.NativeOps;
import org.nd4j.nativeblas.NativeOpsHolder;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertInstanceOf;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/** Verifies that live CUDA affinity descriptors report native physical properties, not synthetic estimates. */
@Isolated("Checks physical device metadata independently of simulated topology tests")
class DeviceDescriptorPhysicalPropertiesTest {

    @Test
    void currentCudaDescriptorReflectsNativeDeviceProperties() {
        assumeTrue("cuda".equalsIgnoreCase(Nd4j.getBackend().getBackendId()),
                "physical NVIDIA compute capability is only asserted for the CUDA backend");
        assumeTrue(DeviceMemoryManager.getInstance().getRegisteredDevices().stream()
                        .noneMatch(StubDeviceDescriptor.class::isInstance),
                "physical device metadata cannot be asserted while a stub topology is active");

        AffinityManager affinityManager = Nd4j.getAffinityManager();
        int deviceId = affinityManager.getDeviceForCurrentThread();
        NativeOps nativeOps = NativeOpsHolder.getInstance().getDeviceNativeOps();
        assertTrue(deviceId >= 0);
        assertTrue(deviceId < nativeOps.getAvailableDevices());

        DeviceDescriptor descriptor = affinityManager.getDeviceDescriptor(deviceId);
        CudaDeviceDescriptor cuda = assertInstanceOf(CudaDeviceDescriptor.class, descriptor);
        int major = nativeOps.getDeviceMajor(deviceId);
        int minor = nativeOps.getDeviceMinor(deviceId);

        assertEquals(DeviceType.CUDA_GPU, descriptor.getDeviceType());
        assertEquals(deviceId, descriptor.getDeviceIndex());
        assertEquals(nativeOps.getDeviceName(deviceId), descriptor.getDeviceName());
        assertEquals(major, cuda.getMajorVersion());
        assertEquals(minor, cuda.getMinorVersion());
        assertEquals(major + minor / 10.0, descriptor.getComputeCapability(), 1e-12);
        assertEquals(nativeOps.getDeviceTotalMemory(deviceId), descriptor.getTotalMemory());
        assertTrue(descriptor.getAvailableMemory() >= 0);
        assertTrue(descriptor.getAvailableMemory() <= descriptor.getTotalMemory());
    }
}
