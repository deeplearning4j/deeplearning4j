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

/**
 * PJRT plugin selection for the StableHLO lane (ADR 0072).
 *
 * <p>The StableHLO lane executes through one runtime-loaded PJRT plugin per process. Two
 * targets exist, and they are distinguished only by <em>which plugin is loaded</em>; the lane,
 * the lowering, the admission rules and the replay machinery are the same for both:</p>
 * <ul>
 *   <li><b>TPU</b> (default, nothing configured): the plugin is discovered from
 *       {@code PJRT_PLUGIN_LIBRARY_PATH}, {@code TPU_LIBRARY_PATH} or {@code libtpu.so}, and the
 *       client must report a TPU platform.</li>
 *   <li><b>PJRT CPU oracle</b> (a CPU plugin path is configured here): the named PJRT CPU
 *       plugin is loaded instead, the client must report the {@code cpu} platform, and the same
 *       TPU capability profile still decides which kernels are admitted, so the oracle executes
 *       exactly the programs a TPU would be given. It exists so the lowered StableHLO can be
 *       compiled and executed on hardware-free machines and compared against the native
 *       reference; it is an execution target, not a new lane.</li>
 * </ul>
 *
 * <p>The option is resolved with the same contract as the other environment options: the
 * {@code nd4j.environment.pjrtCpuPlugin} system property
 * ({@link ND4JSystemProperties#ENV_PJRT_CPU_PLUGIN}) wins over the
 * {@code ND4J_PJRT_CPU_PLUGIN} environment variable
 * ({@link ND4JEnvironmentVars#ND4J_PJRT_CPU_PLUGIN}). The TPU backend
 * ({@code nd4j-tpu}) delegates to the native {@code sd::config::PjrtConfig} and applies the
 * property before the PJRT client is created. A configured path that cannot be loaded makes the
 * oracle <em>unavailable</em> with the loader's diagnostic; it never falls back to a TPU plugin or
 * to another target.</p>
 *
 * <p>All methods have defaults so backends without a PJRT client need not implement them: the
 * getter reports "no plugin selected" and the setter is inert, like the other backend-specific
 * options. A caller that must know a selection took effect reads it back with
 * {@link #pjrtCpuPlugin()}, as the TPU backend does before it creates the PJRT client.</p>
 */
public interface PjrtEnvironmentConfig {

    /**
     * The configured PJRT CPU plugin: a shared-object file, a directory that contains one of the
     * well-known CPU plugin file names ({@code pjrt_c_api_cpu_plugin.so},
     * {@code libpjrt_c_api_cpu_dynamic.so}, {@code libpjrt_c_api_cpu_plugin.so}), or a bare
     * shared-object name resolved by the dynamic loader. Empty when no CPU plugin is selected,
     * which is the TPU target.
     */
    default String pjrtCpuPlugin() { return ""; }

    /**
     * Selects the PJRT CPU plugin that makes the PJRT CPU client the StableHLO execution target.
     * One PJRT client exists per process, so this must be applied before the PJRT runtime is
     * first initialised (a JVM-start {@code -Dnd4j.environment.pjrtCpuPlugin=...} does that);
     * changing it afterwards does not replace the already-created client. An empty string clears
     * the selection.
     *
     * <p>Inert on a backend that has no PJRT client (the PJRT CPU oracle target exists only on the
     * PJRT/TPU backend, nd4j-tpu): {@link #pjrtCpuPlugin()} keeps reporting no plugin there.</p>
     *
     * @param path plugin file, directory containing a well-known plugin file name, or bare
     *             shared-object name; empty to clear
     */
    default void setPjrtCpuPlugin(String path) {}

    /**
     * Which PJRT target this process is on, or why it has none: the verdict the native PJRT client manager reached
     * on its last initialization attempt, in the words it uses for its own availability checks, e.g.
     * {@code PJRT CPU oracle (plugin '/opt/pjrt/pjrt_c_api_cpu_plugin.so', platform 'cpu', 1 device(s), TPU
     * capability profile)}, {@code TPU (platform 'tpu', 4 device(s))}, or the loader / PJRT diagnostic that made the
     * target unavailable. Empty before the PJRT runtime has been initialized, and on backends without a PJRT client.
     * Read-only: the native manager is the only writer, so a caller sees what the availability predicates decided.
     */
    default String pjrtTargetStatus() { return ""; }
}
