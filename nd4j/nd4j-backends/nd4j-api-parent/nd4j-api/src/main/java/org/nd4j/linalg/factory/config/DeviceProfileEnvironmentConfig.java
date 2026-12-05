/*
 *  ******************************************************************************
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
package org.nd4j.linalg.factory.config;

import org.nd4j.common.config.ND4JEnvironmentVars;
import org.nd4j.common.config.ND4JSystemProperties;
import org.nd4j.linalg.factory.DeviceProfileOverride;

/**
 * The device-profile override (ADR 0189): makes the lanes lower for a device that has <em>less</em> than the hardware
 * under them.
 *
 * <p>A device limit is legalized exactly in the lowering (ADR 0184): soft FP64 on a device without {@code shaderFloat64},
 * word-pair INT64, packed 8- and 16-bit storage, FP8 widen / narrow. Those paths run only on a device that really lacks
 * the feature, so on a capable host they were never executed against native. The override removes capabilities from the
 * profile every lane sees, so the capable device runs the exact legalizing path and the result is compared with native
 * on the same machine.</p>
 *
 * <p>Value grammar: {@code engine=item[,item...][;engine=item...]}. An engine is a lane engine name
 * ({@code vulkan}, {@code cpu_mlir}, ... as reported by the {@code DEVICE_PROFILE_OVERRIDE} line of the kernel-spec
 * catalog report) or {@code *}. An item is {@code -CAP} (remove the capability from every registered device of the
 * engine: FP16, BF16, FP8, FP64, INT64, INT8, STORAGE16, SUBGROUP, ATOMICS, MATRIX_UNIT, STORAGE8, INT8_DOT),
 * {@code +CAP} (assert that every registered device of the engine already has the capability) or the name of a canonical
 * device profile of the engine ({@code vulkan:mali}: remove whatever the hardware has and that profile lacks).</p>
 *
 * <p>The override only ever <em>removes</em>. A device cannot be made more capable than it is, so an assertion or a
 * canonical profile that needs a capability a registered device lacks, an unknown engine, an unknown capability and an
 * unknown profile name are all rejected when the override is set, and again when a device registers later. The
 * {@code -CAP} items need no hardware and may be set before a backend registered its devices; the {@code +CAP} items and
 * the canonical profile names are checked against the registered hardware and are therefore rejected for an engine that
 * has no registered device yet.</p>
 *
 * <p>The override is process-wide, not thread-local: admission and compiled plans are shared, so a graph that runs on
 * another thread while an override is set sees it. Every plan, segment, pipeline, disk and Triton cache key is derived
 * from the effective profile, so changing the override never reuses an artifact built for a different one and returning
 * to an earlier override finds its artifacts again. Nothing is cleared.</p>
 *
 * <p>Resolved like the other environment options: the {@code nd4j.environment.deviceProfileOverride} system property
 * ({@link ND4JSystemProperties#ENV_DEVICE_PROFILE_OVERRIDE}) wins over the {@code ND4J_DEVICE_PROFILE_OVERRIDE}
 * environment variable ({@link ND4JEnvironmentVars#ND4J_DEVICE_PROFILE_OVERRIDE}). The environment variable is read
 * when the native environment is created, before any device registered, so it can carry {@code -CAP} items only; the
 * property is applied once the backend is initialized. A test sets the override for one block with
 * {@link DeviceProfileOverride#scope(String)}.</p>
 *
 * <p>Unlike the optional backend-specific options, the defaults here <em>throw</em>: a backend whose generated binding
 * does not carry the native {@code system/config/DeviceProfileConfig.h} must not look as though an override took effect,
 * because a parity test that ran on the unrestricted device would pass for the wrong reason.</p>
 */
public interface DeviceProfileEnvironmentConfig {

    /**
     * The override in force as normalized text (engines sorted, items in capability order, duplicates merged), empty
     * when none is set. The text {@link #setDeviceProfileOverride(String)} returns and the native cache keys carry.
     *
     * @throws UnsupportedOperationException when the loaded native binding has no device-profile override
     */
    default String deviceProfileOverride() {
        throw new UnsupportedOperationException(
                "this backend's native binding does not expose the device-profile override; rebuild the preset and "
                        + "backend so the binding is regenerated from system/config/DeviceProfileConfig.h (ADR 0189)");
    }

    /**
     * Replaces the process-wide device-profile override and returns the previous one, normalized, so a caller restores
     * it by passing the returned text back. An empty string removes the override.
     *
     * <p>Throws, and leaves the previous override in force, for an unknown engine, capability or profile name, a
     * malformed item, a {@code +CAP} or canonical profile that needs a capability a registered device of the engine
     * lacks, and a {@code +CAP} or canonical profile for an engine with no registered device.</p>
     *
     * @param spec {@code engine=item[,item...][;engine=item...]}, or empty to remove the override
     * @return the previous override as normalized text, empty when none was set
     * @throws UnsupportedOperationException when the loaded native binding has no device-profile override
     * @throws RuntimeException              when the native side rejects the spec
     */
    default String setDeviceProfileOverride(String spec) {
        throw new UnsupportedOperationException(
                "this backend's native binding does not expose the device-profile override; rebuild the preset and "
                        + "backend so the binding is regenerated from system/config/DeviceProfileConfig.h (ADR 0189)");
    }
}
