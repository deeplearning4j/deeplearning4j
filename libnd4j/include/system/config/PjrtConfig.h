/* ******************************************************************************
 *
 * This program and the accompanying materials are made available under the
 * terms of the Apache License, Version 2.0 which is available at
 * https://www.apache.org/licenses/LICENSE-2.0.
 *
 *  See the NOTICE file distributed with this work for additional
 *  information regarding copyright ownership.
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
 * WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
 * License for the specific language governing permissions and limitations
 * under the License.
 *
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/

#ifndef LIBND4J_PJRT_CONFIG_H
#define LIBND4J_PJRT_CONFIG_H

#include <system/common.h>

#include <mutex>
#include <string>

namespace sd {
namespace config {

/**
 * PJRT plugin selection for the StableHLO (TPU) artifact (ADR 0072, "PJRT CPU oracle").
 *
 * The TPU artifact never links a PJRT plugin: PjrtClientManager dlopens one at runtime and the plugin's
 * client is the execution target. Two targets exist:
 *
 *   - the TPU target (no option set): the plugin is discovered from PJRT_PLUGIN_LIBRARY_PATH,
 *     TPU_LIBRARY_PATH, ... and libtpu.so, and the client must report a TPU platform;
 *   - the PJRT CPU oracle target (cpuPlugin() non-empty): exactly that plugin is loaded -- no other
 *     plugin is probed, nothing falls back to libtpu -- and its client must report the "cpu" platform.
 *     The same lowered StableHLO module is compiled and executed by the CPU client, with the TPU
 *     capability profile (kernelspec::applyStableHloCapabilities) deciding admission exactly as on a
 *     TPU. The oracle is an execution target of the one StableHLO lane, never a lane of its own.
 *
 * This class stays free of PJRT API dependencies: it holds the path only. Resolution, loading and the
 * honest availability verdict belong to graph::PjrtClientManager, which reads the value once, when it
 * first initializes. Set the option before the first call that touches the device (Java applies
 * nd4j.environment.pjrtCpuPlugin at TPU backend init, before native device initialization).
 */
class SD_LIB_EXPORT PjrtConfig {
 private:
  // Absolute or relative path of the PJRT CPU plugin shared library, or of a directory holding one of
  // the known CPU plugin file names. Empty selects the TPU target.
  std::string _cpuPlugin;
  // The verdict graph::PjrtClientManager reached on its last initialization attempt (see targetStatus()).
  std::string _targetStatus;
  mutable std::mutex _mutex;

 public:
  PjrtConfig();

  /** The configured PJRT CPU plugin path; empty when the oracle target is not selected. */
  std::string cpuPlugin() const;

  /**
   * Select (non-empty) or deselect (empty) the PJRT CPU oracle target. Surrounding ASCII whitespace
   * is dropped, so a path captured from a shell command line selects the file, not a name that
   * does not exist.
   */
  void setCpuPlugin(const std::string& path);

  /**
   * Initialize from the ND4J_PJRT_CPU_PLUGIN environment variable. An unset or empty variable leaves
   * the value as it is, so a value applied programmatically before this runs is kept.
   */
  void initFromEnvironment();

  /**
   * Which PJRT target this process is on, or why it has none: the verdict PjrtClientManager reached on its
   * last initialization attempt, in the words PjrtClientManager::describeTarget uses ("PJRT CPU oracle
   * (plugin '...', platform 'cpu', 1 device(s), TPU capability profile)", "TPU (platform 'tpu', 4
   * device(s))", or the loader / PJRT diagnostic that made the target unavailable). Empty until the PJRT
   * runtime has been initialized once. Observability for Java diagnostics and tests, like the Vulkan cache
   * counters: the manager is the only writer, so a consumer reads exactly what the availability
   * predicates decided.
   */
  std::string targetStatus() const;
  void setTargetStatus(const std::string& status);
};

}  // namespace config
}  // namespace sd

#endif  // LIBND4J_PJRT_CONFIG_H
