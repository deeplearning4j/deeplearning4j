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

import lombok.extern.slf4j.Slf4j;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.environment.Nd4jEnvironment;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.CustomOp;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.api.ops.executioner.DefaultOpExecutioner;
import org.nd4j.linalg.api.ops.executioner.OpExecutioner;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;
import org.nd4j.nativeblas.NativeOps;
import org.nd4j.nativeblas.NativeOpsHolder;
import org.nd4j.nativeblas.VulkanNativeOps;

import java.util.Properties;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertDoesNotThrow;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Smoke tests for the Vulkan compute backend wiring. See ADR 0110 (Vulkan Backend).
 *
 * Selected by {@code -Ptest-vulkan} (group vulkan), which puts nd4j-vulkan on the classpath.
 * These tests validate:
 *
 * 1. classpath + SPI registration of the Vulkan backend, and that canRun() equals
 *    (Vulkan device count >= 1) without throwing on device-less hosts,
 * 2. that the packaged backend bindings resolve the runtime Vulkan loader (libvulkan.so.1)
 *    in-process — on GPU-less CI hosts, mesa-vulkan-drivers (lavapipe) provides a software ICD,
 * 3. the nd4j-vulkan.properties contract that gates canRun(),
 * 4. that the Vulkan executioner owns eager device dispatch.
 *
 * The backend is reached through ServiceLoader discovery and the abstract {@link Nd4jBackend}
 * API, so this class compiles without the nd4j-vulkan dependency on the classpath.
 */
@Slf4j
@Tag(TagNames.VULKAN)
@Tag(TagNames.BACKEND_DISCOVERY)
@DisplayName("Vulkan compute backend wiring smoke tests")
public class VulkanBackendSmokeTest {

    private static final String VULKAN_BACKEND_CLASS = "org.nd4j.linalg.vulkan.VulkanBackend";
    private static final String VULKAN_BINDINGS_CLASS = "org.nd4j.linalg.vulkan.bindings.Nd4jVulkan";
    private static final String VULKAN_EXECUTIONER_CLASS = "org.nd4j.linalg.vulkan.ops.executioner.VulkanExecutioner";
    private static final String MISSING_HINT = "run from platform-tests with -Ptest-vulkan "
            + "(and install it first: mvn install -DskipTests -Pvulkan -pl :nd4j-vulkan-preset,:nd4j-vulkan)";

    @Test
    @DisplayName("nd4j-vulkan is on the classpath and SPI-registered")
    public void vulkanBackendOnClasspathAndRegistered() {
        // ServiceLoader discovery proves both classpath presence and SPI registration
        Nd4jBackend backend = RegisteredBackends.require(VULKAN_BACKEND_CLASS, MISSING_HINT);

        // Probing the backend must not throw even without a Vulkan device
        boolean canRun = assertDoesNotThrow(backend::canRun, "VulkanBackend.canRun() must not throw");
        int priority = backend.getPriority();
        log.info("VulkanBackend.canRun() = {}, priority = {}", canRun, priority);

        // canRun() adds a CUDA-parity device gate: true iff >=1 Vulkan device enumerates.
        // Compute the same expectation independently, from a fresh packaged binding, so the
        // contract holds on GPU boxes AND ICD-less CI hosts.
        boolean expectRunnable;
        try {
            NativeOps nativeOps = backend.createNativeOps();
            expectRunnable = nativeOps.getAvailableDevices() >= 1;
        } catch (Throwable t) {
            log.info("Bindings failed to load natives ({}); expecting canRun()==false", t.toString());
            expectRunnable = false;
        }
        assertEquals(expectRunnable, canRun,
                "VulkanBackend.canRun() must equal (device count >= 1) when bindings + "
                        + "native.ops wiring are present — no silent degradation either direction");
    }

    @Test
    @DisplayName("Vulkan runtime loader resolves through the packaged backend bindings")
    public void vulkanLoaderLoads() {
        Nd4jBackend backend = RegisteredBackends.require(VULKAN_BACKEND_CLASS, MISSING_HINT);
        assertDoesNotThrow(() -> {
            NativeOps nativeOps = backend.createNativeOps();
            assertEquals(VULKAN_BINDINGS_CLASS, nativeOps.getClass().getName(),
                    "nd4j-vulkan must package the generated Nd4jVulkan binding");
            int deviceCount = nativeOps.getAvailableDevices();
            log.info("Vulkan runtime loader resolved through backend bindings; {} device(s) enumerated",
                    deviceCount);
        }, "Failed to initialize the packaged Vulkan bindings and runtime loader");
    }

    @Test
    @DisplayName("nd4j-vulkan.properties contract gates canRun()")
    public void vulkanPropertiesContract() {
        Nd4jBackend backend = RegisteredBackends.require(VULKAN_BACKEND_CLASS, MISSING_HINT);
        Properties props = backend.loadConfiguration();

        assertEquals("VULKAN_GPU", props.getProperty("device.type"),
                "device.type must be the named VULKAN_GPU DeviceType enum token — a generic GPU value collides with "
                        + "CUDA detection in Nd4j initialization");
        assertNotNull(props.getProperty("real.class.double"), "real.class.double is required by Nd4j init");
        assertEquals("c", props.getProperty("ndarray.order"), "ndarray.order is required by Nd4j init");
        assertEquals(VULKAN_EXECUTIONER_CLASS,
                props.getProperty("opexec"), "Vulkan must use its own device executioner");
        assertNull(props.getProperty("blaslapackdelegator"),
                "Vulkan must not configure a host BLAS/LAPACK execution service");
        for (String key : new String[]{"real.class.double", "affinitymanager", "memorymanager",
                "workspacemanager", "databufferfactory", "ndarrayfactory.class",
                "constantsprovider", "opexec", "random", "blas.ops"}) {
            String implementation = props.getProperty(key);
            assertNotNull(implementation, key + " must be configured");
            assertFalse(implementation.contains("cpu.nativecpu"),
                    key + " must not delegate to the CPU backend: " + implementation);
        }

        // native.ops must name the packaged Nd4jVulkan binding — without it canRun() can never
        // become true and the backend can never be selected over CPU.
        assertEquals(VULKAN_BINDINGS_CLASS, props.getProperty(Nd4jBackend.NATIVE_OPS_PROPERTY),
                "native.ops must name the Nd4jVulkan bindings class in nd4j-vulkan.properties");
    }

    @Test
    @DisplayName("Vulkan executioner owns eager device dispatch without CPU inheritance")
    public void vulkanExecutionerIsDeviceOnly() {
        Nd4jBackend backend = RegisteredBackends.require(VULKAN_BACKEND_CLASS, MISSING_HINT);
        OpExecutioner executioner = backend.createExecutioner();
        assertNotNull(executioner, "VulkanBackend must create an executioner");
        assertEquals(OpExecutioner.ExecutionerType.VULKAN, executioner.type(),
                "Vulkan must not report CPU or CUDA executioner identity");
        assertEquals(VULKAN_EXECUTIONER_CLASS, executioner.getClass().getName());

        assertTrue(executioner instanceof DefaultOpExecutioner,
                "VulkanExecutioner must extend the backend-neutral executioner boundary");
        // Only the CPU NativeOpExecutioner publishes the host OpenMP thread count; a Vulkan
        // executioner that inherited the CPU executioner would report it.
        Properties environment = executioner.getEnvironmentInformation();
        assertEquals("Vulkan", environment.get(Nd4jEnvironment.BACKEND_KEY));
        assertFalse(environment.containsKey(Nd4jEnvironment.OMP_THREADS_KEY),
                "VulkanExecutioner must not inherit the CPU NativeOpExecutioner control plane");

        // Eager custom-op dispatch: one op call through the Vulkan executioner is exactly one
        // Vulkan eager descriptor pass on this thread, and produces the right values.
        assertEquals(VULKAN_BACKEND_CLASS, Nd4j.getBackend().getClass().getName(),
                "Vulkan (highest backend priority) must be the primary Nd4j backend when it can run");
        INDArray left = Nd4j.createFromArray(1.0f, 2.0f, 3.0f);
        INDArray right = Nd4j.createFromArray(4.0f, 5.0f, 6.0f);
        INDArray output = Nd4j.createUninitialized(DataType.FLOAT, 3);
        CustomOp op = DynamicCustomOp.builder("add")
                .addInputs(left, right)
                .addOutputs(output)
                .build();

        VulkanNativeOps vulkanOps = NativeOpsHolder.getInstance().getVulkanNativeOps();
        long before = vulkanOps.vulkanGetEagerReplayCount();
        executioner.exec(op);
        float[] actual = output.toFloatVector();
        long after = vulkanOps.vulkanGetEagerReplayCount();

        assertEquals(1, after - before,
                "VulkanExecutioner.exec(CustomOp) must run exactly one Vulkan eager descriptor pass");
        assertArrayEquals(new float[]{5.0f, 7.0f, 9.0f}, actual, 1e-5f,
                "Vulkan eager custom op produced wrong values");
    }

}
