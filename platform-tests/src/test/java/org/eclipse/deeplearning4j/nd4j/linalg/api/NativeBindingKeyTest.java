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
package org.eclipse.deeplearning4j.nd4j.linalg.api;

import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.nd4j.common.config.ND4JClassLoading;
import org.nd4j.linalg.api.device.DeviceType;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;
import org.nd4j.nativeblas.MultiBackendNativeOpsHolder;
import org.nd4j.nativeblas.NativeOps;

import java.util.ArrayList;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

import static org.junit.jupiter.api.Assertions.assertDoesNotThrow;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Every compiled-in Nd4jBackend owns its NativeOps binding key, and the multi-backend registry holds exactly the
 * bindings those backends own.
 *
 * <p>The registry was a static list keyed by device type that named bindings no backend packages
 * ({@code org.nd4j.linalg.jzluda.bindings.Nd4jZluda} under ROCM_GPU) and keyed ZLUDA's real binding (the shared
 * {@code Nd4jCuda}) as CUDA_GPU, so a ZLUDA device's binding lookup threw and its free-memory query fell back to
 * the descriptor's estimate. CPU-runnable: it reads each backend's configuration and loads each binding class
 * without initializing it.</p>
 */
@Tag("multi-backend")
@DisplayName("Every compiled-in backend owns one resolvable NativeOps binding key")
public class NativeBindingKeyTest {

    @Test
    void everyCompiledInBackendOwnsOneResolvableBindingAndTheRegistryHoldsOnlyThose() {
        Map<DeviceType, String> owned = new LinkedHashMap<>();
        Map<DeviceType, String> owners = new HashMap<>();
        int backends = 0;
        for (Nd4jBackend backend : ND4JClassLoading.loadService(Nd4jBackend.class)) {
            backends++;
            String name = backend.getClass().getName();
            DeviceType key = backend.nativeBindingKey();
            String binding = backend.nativeBindingClassName();
            if (key == null) {
                assertNull(binding, name + " packages the binding " + binding + " but declares no binding key");
                continue;
            }
            assertNotNull(binding, name + " declares the binding key " + key + " but packages no native.ops binding");
            Class<?> bindingClass = assertDoesNotThrow(
                    () -> Class.forName(binding, false, backend.getClass().getClassLoader()),
                    name + "'s binding " + binding + " (key " + key + ") is not on the classpath");
            assertTrue(NativeOps.class.isAssignableFrom(bindingClass),
                    name + "'s binding " + binding + " does not implement NativeOps");
            String previous = owners.put(key, name);
            assertNull(previous, previous + " and " + name + " both claim the binding key " + key);
            owned.put(key, binding);
        }
        assertTrue(backends > 0, "no Nd4jBackend is on the classpath");
        assertEquals(owned, MultiBackendNativeOpsHolder.registeredBindingClasses(),
                "the multi-backend holder must register exactly the bindings the compiled-in backends own "
                        + "(binding key -> binding class)");
    }

    /**
     * The holder prefers bindings in Nd4j's own backend order: Nd4jBackend.load() stably sorts the ServiceLoader
     * backends by getPriority(), high first, and takes the first that runs. The holder's static list ranked TPU
     * (110) above CUDA (100) while JTpuBackend's priority is BACKEND_PRIORITY_CPU + 1.
     */
    @Test
    void theHolderPrefersBindingsInNd4jsBackendPriorityOrder() {
        List<Nd4jBackend> backends = new ArrayList<>();
        for (Nd4jBackend backend : ND4JClassLoading.loadService(Nd4jBackend.class)) {
            backends.add(backend);
        }
        // Nd4jBackend.load()'s order: the same comparator over the same discovery order.
        backends.sort((o1, o2) -> Integer.compare(o2.getPriority(), o1.getPriority()));
        List<DeviceType> nd4jOrder = new ArrayList<>();
        for (Nd4jBackend backend : backends) {
            if (backend.nativeBindingKey() != null) {
                nd4jOrder.add(backend.nativeBindingKey());
            }
        }
        assertEquals(nd4jOrder, MultiBackendNativeOpsHolder.bindingKeysByPriority(),
                "the holder's binding preference must be Nd4j's backend priority order");

        MultiBackendNativeOpsHolder holder = MultiBackendNativeOpsHolder.getInstance();
        if (MultiBackendNativeOpsHolder.isMultiBackendEnabled() && !holder.getAvailableBackendTypes().isEmpty()) {
            assertEquals(Nd4j.getBackend().nativeBindingKey(), holder.getPrimaryBackendType(),
                    "the holder's primary binding must be the active backend's (" + Nd4j.getBackend().getClass().getName()
                            + "); loaded " + holder.getAvailableBackendTypes());
        }
    }
}
