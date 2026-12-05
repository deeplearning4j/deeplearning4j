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
import org.nd4j.linalg.api.device.DeviceDescriptor;
import org.nd4j.linalg.api.device.DeviceMemoryManager;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.device.DeviceType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;
import org.nd4j.nativeblas.MultiBackendNativeOpsHolder;
import org.nd4j.nativeblas.NativeOps;
import org.nd4j.nativeblas.NativeOpsHolder;

import static org.eclipse.deeplearning4j.nd4j.linalg.ops.DeviceBackendGate.backendId;
import static org.eclipse.deeplearning4j.nd4j.linalg.ops.DeviceBackendGate.requireCudaAbi;
import static org.eclipse.deeplearning4j.nd4j.linalg.ops.DeviceBackendGate.zludaBatch;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertSame;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * A CUDA-ABI backend's device memory is answered by that backend's own binding, under the backend's own binding key.
 *
 * <p>The multi-backend holder keyed ZLUDA's binding (the shared Nd4jCuda) as CUDA_GPU while ZLUDA's devices are
 * ROCM_GPU, and named a nonexistent Nd4jZluda under ROCM_GPU: the binding lookup for a ZLUDA device threw and
 * DeviceMemoryManager.getActualFreeMemory swallowed it into the descriptor's estimate. Companion of
 * CudaAbiDeviceRegistrationTest (same gate): runs on a CUDA or ZLUDA batch (fails there without a device), CUDA is
 * the control.</p>
 */
@NativeTag
@Tag(TagNames.CUSTOM_FUNCTIONALITY)
public class CudaAbiDeviceMemoryQueryTest extends BaseNd4jTestWithBackends {

    @ParameterizedTest
    @MethodSource("configs")
    public void everyDeviceIsAnsweredByItsOwnBindingUnderTheBackendsKey(Nd4jBackend backend) {
        requireCudaAbi("CUDA-ABI device memory query");
        final DeviceType kind = zludaBatch() ? DeviceType.ROCM_GPU : DeviceType.CUDA_GPU;
        final int devices = Nd4j.getAffinityManager().getNumberOfDevices();
        final String context = backendId() + " batch, " + devices + " device(s), expected binding key " + kind;

        final MultiBackendNativeOpsHolder holder = MultiBackendNativeOpsHolder.getInstance();
        final NativeOps active = NativeOpsHolder.getInstance().getDeviceNativeOps();
        assertTrue(holder.isBackendAvailable(kind),
                context + ": the holder has no binding under " + kind + "; loaded " + holder.getAvailableBackendTypes());
        assertSame(active, holder.getOpsForDeviceType(kind),
                context + ": the binding under " + kind + " is not the active backend's");

        final DeviceMemoryManager memoryManager = DeviceMemoryManager.getInstance();
        for (int device = 0; device < devices; device++) {
            final DeviceDescriptor descriptor = memoryManager.getRegisteredDevice(kind, device);
            assertNotNull(descriptor, context + ": no registered " + kind + " device " + device);
            assertSame(active, holder.getOpsForDevice(descriptor),
                    context + ": device " + device + " (" + descriptor.getDeviceId() + ") is answered by another binding");
            final long free = memoryManager.getActualFreeMemory(descriptor);
            assertTrue(free > 0, context + ": device " + device + " reports " + free + " bytes free");
        }
    }

    /**
     * INDArray.getDevice() names the device the array's buffer lives on. dbDeviceId answers the CUDA ordinal (0 is
     * device 0), and getDevice() read it as host-shifted: device 0 reported the CPU and device k reported cuda(k-1).
     */
    @ParameterizedTest
    @MethodSource("configs")
    public void anArrayReportsTheDeviceItsBufferLivesOn(Nd4jBackend backend) {
        requireCudaAbi("INDArray device identity");
        final int current = Nd4j.getAffinityManager().getDeviceForCurrentThread();
        final DeviceDescriptor expected = Nd4j.getAffinityManager().getDeviceDescriptor(current);
        final INDArray array = Nd4j.create(DataType.FLOAT, 4, 4).addi(1.0f);
        final int bufferDevice = array.data().opaqueBuffer().deviceId();
        final String context = backendId() + " batch, thread device " + current + ", buffer deviceId " + bufferDevice;
        assertEquals(current, bufferDevice, context + ": the buffer is not on the thread's device");
        assertEquals(expected, array.getDevice(), context + ": getDevice() names another device");
        assertTrue(array.getDevice().getDeviceType().isGpu(), context + ": getDevice() reports " + array.getDevice());
    }
}
