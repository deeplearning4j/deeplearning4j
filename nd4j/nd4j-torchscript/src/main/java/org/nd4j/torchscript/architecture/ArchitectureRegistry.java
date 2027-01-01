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

package org.nd4j.torchscript.architecture;

import lombok.extern.slf4j.Slf4j;
import org.nd4j.torchscript.format.TorchScriptMetadata;

import java.util.ArrayList;
import java.util.Collections;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.CopyOnWriteArrayList;

/**
 * Registry for vision model architectures.
 * Provides thread-safe architecture lookup and auto-detection.
 */
@Slf4j
public class ArchitectureRegistry {

    private static final Map<String, VisionArchitecture> ARCHITECTURES = new ConcurrentHashMap<>();
    private static final CopyOnWriteArrayList<VisionArchitecture> ORDERED_ARCHITECTURES = new CopyOnWriteArrayList<>();

    static {
        register(new ResNetArchitecture());
        register(new VGGArchitecture());
        register(new EfficientNetArchitecture());
        register(new GenericCNNArchitecture()); // Fallback, lowest priority
    }

    private ArchitectureRegistry() {
        // Utility class
    }

    /**
     * Register a new architecture.
     *
     * @param architecture the architecture to register
     */
    public static synchronized void register(VisionArchitecture architecture) {
        ARCHITECTURES.put(architecture.getName().toLowerCase(), architecture);

        for (String variant : architecture.getSupportedVariants()) {
            ARCHITECTURES.put(variant.toLowerCase(), architecture);
        }

        if (!ORDERED_ARCHITECTURES.contains(architecture)) {
            List<VisionArchitecture> updated = new ArrayList<>(ORDERED_ARCHITECTURES);
            updated.add(architecture);
            updated.sort((a, b) -> Integer.compare(b.getPriority(), a.getPriority()));
            ORDERED_ARCHITECTURES.clear();
            ORDERED_ARCHITECTURES.addAll(updated);
        }

        log.debug("Registered architecture: {} with variants: {}",
                architecture.getName(), architecture.getSupportedVariants());
    }

    /**
     * Get an architecture by name.
     *
     * @param name the architecture name or variant
     * @return the architecture or null if not found
     */
    public static VisionArchitecture getArchitecture(String name) {
        if (name == null) {
            return null;
        }
        return ARCHITECTURES.get(name.toLowerCase());
    }

    /**
     * Detect the architecture for a model based on its metadata.
     *
     * @param metadata the model metadata
     * @return detected architecture or GenericCNNArchitecture as fallback
     */
    public static VisionArchitecture detectArchitecture(TorchScriptMetadata metadata) {
        String arch = metadata.getArchitecture();
        if (arch != null && !arch.equals("unknown")) {
            VisionArchitecture found = getArchitecture(arch);
            if (found != null) {
                log.debug("Found architecture from metadata: {}", arch);
                return found;
            }
        }

        for (VisionArchitecture architecture : ORDERED_ARCHITECTURES) {
            if (architecture.canHandle(metadata)) {
                log.debug("Detected architecture: {}", architecture.getName());
                return architecture;
            }
        }

        log.debug("Using generic CNN architecture as fallback");
        return getArchitecture("generic_cnn");
    }

    /**
     * Check if an architecture is registered.
     *
     * @param name the architecture name
     * @return true if registered
     */
    public static boolean hasArchitecture(String name) {
        return name != null && ARCHITECTURES.containsKey(name.toLowerCase());
    }

    /**
     * Get all registered architecture names.
     *
     * @return set of architecture names
     */
    public static Set<String> getRegisteredArchitectures() {
        Set<String> names = new HashSet<>();
        for (VisionArchitecture arch : ORDERED_ARCHITECTURES) {
            names.add(arch.getName());
        }
        return names;
    }

    /**
     * Get all registered architectures in priority order.
     *
     * @return list of architectures
     */
    public static List<VisionArchitecture> getAllArchitectures() {
        return Collections.unmodifiableList(new ArrayList<>(ORDERED_ARCHITECTURES));
    }
}
