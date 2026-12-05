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
package org.eclipse.deeplearning4j.nd4j.linalg.ops;

import org.junit.jupiter.api.Tag;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.common.tests.tags.NativeTag;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.BaseNd4jTestWithBackends;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.device.DeviceDescriptor;
import org.nd4j.linalg.api.device.DeviceMemoryManager;
import org.nd4j.linalg.api.device.DeviceType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.executioner.DeviceAwareOpExecutioner;
import org.nd4j.linalg.api.ops.executioner.OpExecutioner;
import org.nd4j.linalg.factory.BackendRegistry;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;

import java.util.List;
import java.util.stream.Collectors;

import static org.eclipse.deeplearning4j.nd4j.linalg.ops.DeviceBackendGate.backendId;
import static org.eclipse.deeplearning4j.nd4j.linalg.ops.DeviceBackendGate.requireCudaAbi;
import static org.eclipse.deeplearning4j.nd4j.linalg.ops.DeviceBackendGate.zludaBatch;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotNull;

/**
 * A CUDA-ABI backend registers one device descriptor of its own kind per device it runs on, and the device layer
 * attributes and routes by them.
 *
 * <p>The backend registry collects devices from Nd4jBackend.discoverDevices(); DeviceMemoryManager seeds its devices
 * and its default device from the registry. With no registered GPU, the allocation path
 * (OpaqueDataBuffer.selectDeviceForAllocation) falls back to the CPU default and books every device allocation to
 * {@code native:cpu:0}, and CudaExecutioner.selectTargetDevice routes every op of a multi-GPU host to device 0. CUDA
 * registers {@code ("cuda", CUDA_GPU, i)}; ZLUDA (the CUDA ABI over AMD) must register {@code ("zluda", ROCM_GPU, i)},
 * the identity its AffinityManager already reports for an allocation.</p>
 *
 * <p>Runs on a CUDA or ZLUDA batch (fails there without a device); skipped on the others.</p>
 */
@NativeTag
@Tag(TagNames.CUSTOM_FUNCTIONALITY)
public class CudaAbiDeviceRegistrationTest extends BaseNd4jTestWithBackends {

    @ParameterizedTest
    @MethodSource("configs")
    public void everyDeviceIsRegisteredAsItsBackendsKindAndOwnsItsAllocations(Nd4jBackend backend) {
        requireCudaAbi("CUDA-ABI device registration");
        final String id = backendId();
        final DeviceType kind = zludaBatch() ? DeviceType.ROCM_GPU : DeviceType.CUDA_GPU;
        final int devices = Nd4j.getAffinityManager().getNumberOfDevices();
        final String context = id + " batch, " + devices + " device(s), expected kind " + kind;

        // The registry lists one descriptor of the backend's kind and id per device.
        final List<DeviceDescriptor> registered = BackendRegistry.getInstance().getDevices(kind).stream()
                .filter(device -> id.equals(device.getBackendId()))
                .collect(Collectors.toList());
        assertEquals(devices, registered.size(), context + ": registered descriptors "
                + BackendRegistry.getInstance().getAllDevices().stream().map(DeviceDescriptor::getDeviceId)
                .collect(Collectors.toList()));

        final DeviceMemoryManager memoryManager = DeviceMemoryManager.getInstance();
        for (int device = 0; device < devices; device++) {
            final DeviceDescriptor descriptor = memoryManager.getRegisteredDevice(device);
            assertNotNull(descriptor, context + ": DeviceMemoryManager has no registered GPU " + device);
            assertEquals(kind, descriptor.getDeviceType(), context + ": device " + device + " kind");
            assertEquals(id, descriptor.getBackendId(), context + ": device " + device + " backend");
            // CudaExecutioner.selectTargetDevice's preferred-device step: data on device i runs on device i.
            final DeviceDescriptor selected = memoryManager.selectDeviceForAllocation(1L, descriptor);
            assertEquals(descriptor.getDeviceId(), selected.getDeviceId(),
                    context + ": the preferred-device selection for device " + device);
        }

        // The default allocation device is a device of this backend, not the host.
        final DeviceDescriptor defaultDevice = memoryManager.selectDeviceForAllocation(1L);
        assertEquals(kind, defaultDevice.getDeviceType(),
                context + ": default allocation device " + defaultDevice.getDeviceId());

        // A device allocation is attributed to the device it was made on.
        final int current = Nd4j.getAffinityManager().getDeviceForCurrentThread();
        final INDArray array = Nd4j.create(DataType.FLOAT, 16);
        try {
            final DeviceDescriptor owner = array.data().opaqueBuffer().allocationDevice();
            assertNotNull(owner, context + ": the allocation has no owning device");
            assertEquals(kind, owner.getDeviceType(), context + ": the allocation is booked to " + owner.getDeviceId());
            assertEquals(current, owner.getDeviceIndex(), context + ": the allocation's device index");
        } finally {
            array.close();
        }
    }

    /**
     * One identity: the affinity manager reports the same GPU type the backend's descriptors carry, so the
     * DeviceAwareOpExecutioner registers its primary under that type and a lookup for any of the backend's
     * devices hits it directly. On ZLUDA a hardwired CUDA_GPU primary key missed every ROCM_GPU descriptor and
     * only the miss fallback (which returns the same delegate) hid it. CUDA is the control.
     */
    @ParameterizedTest
    @MethodSource("configs")
    public void affinityTypeMatchesTheDescriptorsAndThePrimaryLookupHits(Nd4jBackend backend) {
        requireCudaAbi("CUDA-ABI device identity");
        final DeviceType kind = zludaBatch() ? DeviceType.ROCM_GPU : DeviceType.CUDA_GPU;
        final int devices = Nd4j.getAffinityManager().getNumberOfDevices();
        final String context = backendId() + " batch, " + devices + " device(s), expected kind " + kind;

        // A private wrapper around the live executioner: same type detection as production, its own counter.
        final DeviceAwareOpExecutioner router = new DeviceAwareOpExecutioner(Nd4j.getExecutioner());
        assertEquals(kind, router.getPrimaryDeviceType(), context + ": primary executioner key");

        final DeviceMemoryManager memoryManager = DeviceMemoryManager.getInstance();
        for (int device = 0; device < devices; device++) {
            assertEquals(kind, Nd4j.getAffinityManager().getDeviceType(device),
                    context + ": affinity type of device " + device);
            final DeviceDescriptor descriptor = memoryManager.getRegisteredDevice(device);
            assertNotNull(descriptor, context + ": DeviceMemoryManager has no registered GPU " + device);
            assertEquals(Nd4j.getAffinityManager().getDeviceType(device), descriptor.getDeviceType(),
                    context + ": affinity type vs descriptor type of device " + device);
            router.getExecutionerForDevice(descriptor);
        }
        assertEquals(0L, router.getExecutionerLookupMissCount(),
                context + ": executioner lookups for the backend's own devices fell back past the primary key");
    }
}
