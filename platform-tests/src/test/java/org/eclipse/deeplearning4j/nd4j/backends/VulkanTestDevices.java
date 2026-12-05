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

import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.device.DeviceType;
import org.nd4j.nativeblas.MultiBackendNativeOpsHolder;
import org.nd4j.nativeblas.NativeOps;
import org.nd4j.nativeblas.VulkanNativeOps;

import java.util.regex.Pattern;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.fail;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * Shared Vulkan device selection for platform tests.
 *
 * <p>The device under test is the first enumerated device whose name matches the optional
 * {@value #DEVICE_NAME_REGEX_PROPERTY} system property, or the first enumerated device when the
 * property is unset. A regex that matches no device is a test failure, never a silent fallback.
 * Tests about per-device behaviour iterate {@link #deviceIds(NativeOps)} instead.</p>
 *
 * <p>Data-type capability gates ({@link #assumeFp64(NativeOps, int)}, {@link #assumeFp16(NativeOps, int)} and
 * their boolean forms) read the features the backend actually enabled on the device's logical device through
 * {@code vulkanIsFp64Supported}, {@code vulkanIsInt64Supported} and {@code vulkanIsFp16Supported}. A probe result
 * of 0 is the honest hardware-capability answer (the device cannot run that dtype), so the case is skipped; a
 * result of -1 is a probe failure (invalid id, no device context) and fails the test with the native error -
 * it is never reported as "unsupported". Never infer a capability from whether an op happened to succeed.</p>
 */
public final class VulkanTestDevices {

    /** System property holding a regex matched (find) against Vulkan device names. */
    public static final String DEVICE_NAME_REGEX_PROPERTY = "nd4j.vulkan.test.deviceNameRegex";

    private VulkanTestDevices() {
    }

    /** A selected Vulkan device on a specific NativeOps instance. */
    public static final class Selection {
        private final NativeOps nativeOps;
        private final int deviceId;
        private final String deviceName;
        private final int deviceCount;

        private Selection(NativeOps nativeOps, int deviceId, String deviceName, int deviceCount) {
            this.nativeOps = nativeOps;
            this.deviceId = deviceId;
            this.deviceName = deviceName;
            this.deviceCount = deviceCount;
        }

        public NativeOps nativeOps() {
            return nativeOps;
        }

        public int deviceId() {
            return deviceId;
        }

        public String deviceName() {
            return deviceName;
        }

        public int deviceCount() {
            return deviceCount;
        }

        /** Make the selected device current on the calling thread; fails with the native error. */
        public int activate() {
            int result = nativeOps.setDevice(deviceId);
            assertEquals(1, result, () -> "setDevice(" + deviceId + ") must select Vulkan device '"
                    + deviceName + "': " + nativeOps.lastErrorMessage());
            return deviceId;
        }

        @Override
        public String toString() {
            return "Vulkan device[" + deviceId + "]='" + deviceName + "' (of " + deviceCount + ")";
        }
    }

    /**
     * The Vulkan NativeOps registered in the multi-backend registry, or {@code null} when the
     * Vulkan backend is not loaded in this JVM.
     */
    public static NativeOps vulkanOps() {
        MultiBackendNativeOpsHolder holder = MultiBackendNativeOpsHolder.getInstance();
        return holder.isBackendAvailable(DeviceType.VULKAN_GPU)
                ? holder.getOpsForDeviceType(DeviceType.VULKAN_GPU)
                : null;
    }

    /** {@link #select(NativeOps)} on {@link #vulkanOps()}; {@code null} when Vulkan is not loaded. */
    public static Selection select() {
        NativeOps ops = vulkanOps();
        return ops == null ? null : select(ops);
    }

    /**
     * Select the device under test on {@code nativeOps}. Returns {@code null} when no Vulkan
     * device enumerates; fails when {@value #DEVICE_NAME_REGEX_PROPERTY} matches no device.
     * Does not change the calling thread's current device: call {@link Selection#activate()}.
     */
    public static Selection select(NativeOps nativeOps) {
        assertNotNull(nativeOps, "Vulkan NativeOps must be initialized before selecting a device");
        int count = nativeOps.getAvailableDevices();
        if (count <= 0) {
            return null;
        }
        String requestedRegex = System.getProperty(DEVICE_NAME_REGEX_PROPERTY, "").trim();
        Pattern requested = requestedRegex.isEmpty() ? null : Pattern.compile(requestedRegex);
        for (int deviceId = 0; deviceId < count; deviceId++) {
            String name = nativeOps.getDeviceName(deviceId);
            if (requested == null || (name != null && requested.matcher(name).find())) {
                return new Selection(nativeOps, deviceId, name, count);
            }
        }
        return fail("No Vulkan device matched " + DEVICE_NAME_REGEX_PROPERTY + "=" + requestedRegex);
    }

    /** Every enumerated Vulkan device id, for tests about per-device behaviour. */
    public static int[] deviceIds(NativeOps nativeOps) {
        assertNotNull(nativeOps, "Vulkan NativeOps must be initialized before enumerating devices");
        int count = Math.max(0, nativeOps.getAvailableDevices());
        int[] ids = new int[count];
        for (int i = 0; i < count; i++) {
            ids[i] = i;
        }
        return ids;
    }

    // ── Data-type capability gates ───────────────────────────────────────────────────────────────────────────

    /** True when {@code dataType} needs fp64 compute on Vulkan (shaderFloat64 and shaderInt64): DOUBLE. */
    public static boolean requiresFp64(DataType dataType) {
        return dataType == DataType.DOUBLE;
    }

    /**
     * Whether {@code deviceId}'s logical device has both shaderFloat64 and shaderInt64 enabled, which DOUBLE
     * compute needs. Fails the test when either probe returns -1 (probe failure, never "unsupported").
     */
    public static boolean isFp64Enabled(NativeOps nativeOps, int deviceId) {
        assertNotNull(nativeOps, "Vulkan NativeOps must be initialized before probing device features");
        VulkanNativeOps vulkanOps = VulkanNativeOps.of(nativeOps);
        boolean fp64 = probe(nativeOps, deviceId, "vulkanIsFp64Supported", vulkanOps.vulkanIsFp64Supported(deviceId));
        boolean int64 = probe(nativeOps, deviceId, "vulkanIsInt64Supported",
                vulkanOps.vulkanIsInt64Supported(deviceId));
        return fp64 && int64;
    }

    /** {@link #isFp64Enabled(NativeOps, int)} on the selected device. */
    public static boolean isFp64Enabled(Selection selection) {
        assertNotNull(selection, "A Vulkan device must be selected before probing device features");
        return isFp64Enabled(selection.nativeOps(), selection.deviceId());
    }

    /**
     * Skip the calling case unless {@code deviceId} enables shaderFloat64 and shaderInt64 on its logical device.
     * A 0 from either probe is the hardware-capability skip; a -1 fails the test with the native error.
     */
    public static void assumeFp64(NativeOps nativeOps, int deviceId) {
        assertNotNull(nativeOps, "Vulkan NativeOps must be initialized before probing device features");
        VulkanNativeOps vulkanOps = VulkanNativeOps.of(nativeOps);
        boolean fp64 = probe(nativeOps, deviceId, "vulkanIsFp64Supported", vulkanOps.vulkanIsFp64Supported(deviceId));
        boolean int64 = probe(nativeOps, deviceId, "vulkanIsInt64Supported",
                vulkanOps.vulkanIsInt64Supported(deviceId));
        assumeTrue(fp64 && int64, () -> describe(nativeOps, deviceId) + " does not enable "
                + (fp64 ? "" : "shaderFloat64") + (!fp64 && !int64 ? "/" : "") + (int64 ? "" : "shaderInt64")
                + " on its logical device: DOUBLE compute is unavailable on this hardware");
    }

    /** {@link #assumeFp64(NativeOps, int)} on the selected device. */
    public static void assumeFp64(Selection selection) {
        assertNotNull(selection, "A Vulkan device must be selected before probing device features");
        assumeFp64(selection.nativeOps(), selection.deviceId());
    }

    /** {@link #assumeFp64(NativeOps, int)} when {@link #requiresFp64(DataType) dataType needs fp64}; no-op otherwise. */
    public static void assumeFp64For(NativeOps nativeOps, int deviceId, DataType dataType) {
        if (requiresFp64(dataType)) {
            assumeFp64(nativeOps, deviceId);
        }
    }

    /** {@link #assumeFp64For(NativeOps, int, DataType)} on the selected device. */
    public static void assumeFp64For(Selection selection, DataType dataType) {
        assertNotNull(selection, "A Vulkan device must be selected before probing device features");
        assumeFp64For(selection.nativeOps(), selection.deviceId(), dataType);
    }

    /**
     * Whether {@code deviceId}'s logical device has fp16 compute enabled (shaderFloat16 and
     * storageBuffer16BitAccess). Fails the test when the probe returns -1.
     */
    public static boolean isFp16Enabled(NativeOps nativeOps, int deviceId) {
        assertNotNull(nativeOps, "Vulkan NativeOps must be initialized before probing device features");
        return probe(nativeOps, deviceId, "vulkanIsFp16Supported", VulkanNativeOps.of(nativeOps).vulkanIsFp16Supported(deviceId));
    }

    /** Skip the calling case unless {@code deviceId} enables fp16 compute; a probe failure (-1) fails the test. */
    public static void assumeFp16(NativeOps nativeOps, int deviceId) {
        assumeTrue(isFp16Enabled(nativeOps, deviceId), () -> describe(nativeOps, deviceId)
                + " does not enable shaderFloat16/storageBuffer16BitAccess on its logical device:"
                + " fp16 compute is unavailable on this hardware");
    }

    /** {@link #assumeFp16(NativeOps, int)} on the selected device. */
    public static void assumeFp16(Selection selection) {
        assertNotNull(selection, "A Vulkan device must be selected before probing device features");
        assumeFp16(selection.nativeOps(), selection.deviceId());
    }

    /** 1 is enabled, 0 is not enabled; -1 (or anything else) is a probe failure and fails the test. */
    private static boolean probe(NativeOps nativeOps, int deviceId, String probeName, int result) {
        if (result == 1) {
            return true;
        }
        if (result == 0) {
            return false;
        }
        // Read the native error before describe() makes another native call.
        String error = nativeOps.lastErrorMessage();
        return fail(probeName + "(" + deviceId + ") probe failed on " + describe(nativeOps, deviceId)
                + " (returned " + result + "): " + error);
    }

    private static String describe(NativeOps nativeOps, int deviceId) {
        String name = nativeOps.getDeviceName(deviceId);
        return "Vulkan device[" + deviceId + "]" + (name == null ? "" : "='" + name + "'");
    }
}
