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

package org.nd4j.jita.concurrency;

import org.nd4j.linalg.api.device.BaseDeviceDescriptor;
import org.nd4j.linalg.api.device.DeviceDescriptor;
import org.nd4j.linalg.api.device.DeviceType;
import org.nd4j.nativeblas.NativeOps;

import java.util.ArrayList;
import java.util.List;

/**
 * A GPU of the ZLUDA backend: the CUDA ABI over AMD hardware, identified as {@code ("zluda", ROCM_GPU, index)}.
 * ZLUDA's ABI major/minor fields are not NVIDIA SM capability, so the compute metadata is unknown (0); total memory
 * is the device's, free memory is queried live.
 *
 * <p>One class serves both places that describe a ZLUDA device, so they agree on the device id
 * ({@code zluda:rocm:<index>}): the descriptors JZludaBackend.discoverDevices() registers with the backend registry
 * (and through it DeviceMemoryManager), and the physical descriptor CudaAffinityManager.getDeviceDescriptor()
 * resolves for an allocation.</p>
 */
public final class ZludaDeviceDescriptor extends BaseDeviceDescriptor {

    /** The backend id ZLUDA reports (JZludaBackend.getBackendId()). */
    public static final String BACKEND_ID = "zluda";

    private final long totalMemory;
    private final NativeOps nativeOps;

    ZludaDeviceDescriptor(int deviceId, String deviceName, boolean defaultDevice, long totalMemory,
                          NativeOps nativeOps) {
        super(BACKEND_ID, DeviceType.ROCM_GPU, deviceId, deviceName, defaultDevice);
        this.totalMemory = totalMemory;
        this.nativeOps = nativeOps;
    }

    /**
     * Every device {@code nativeOps} (ZLUDA's own NativeOps) reports, in index order. The default device is the one
     * with the most total memory, by the same rule as CudaAffinityManager.
     *
     * @throws IllegalStateException when the runtime returns incomplete properties for a device
     */
    public static List<DeviceDescriptor> discover(NativeOps nativeOps) {
        final int count = nativeOps.getAvailableDevices();
        final int defaultDevice = CudaAffinityManager.defaultDeviceIndex(nativeOps, count);
        final List<DeviceDescriptor> devices = new ArrayList<>(count);
        for (int device = 0; device < count; device++) {
            devices.add(of(nativeOps, device, device == defaultDevice));
        }
        return devices;
    }

    /** The descriptor of {@code deviceId}, read from {@code nativeOps}. */
    static ZludaDeviceDescriptor of(NativeOps nativeOps, int deviceId, boolean defaultDevice) {
        final String deviceName = nativeOps.getDeviceName(deviceId);
        final long totalMemory = nativeOps.getDeviceTotalMemory(deviceId);
        if (deviceName == null || deviceName.trim().isEmpty() || totalMemory <= 0) {
            throw new IllegalStateException("ZLUDA returned incomplete physical properties for GPU " + deviceId
                    + ": name=" + deviceName + ", totalMemory=" + totalMemory);
        }
        return new ZludaDeviceDescriptor(deviceId, deviceName, defaultDevice, totalMemory, nativeOps);
    }

    @Override
    public long getTotalMemory() {
        return totalMemory;
    }

    @Override
    public long getAvailableMemory() {
        return Math.max(0L, nativeOps.getDeviceFreeMemory(deviceIndex));
    }

    @Override
    public long getMemoryBandwidth() {
        return 0;
    }

    @Override
    public double getComputeCapability() {
        return 0;
    }

    @Override
    public int getComputeUnits() {
        return 0;
    }

    @Override
    public long getEstimatedFlops() {
        return 0;
    }
}
