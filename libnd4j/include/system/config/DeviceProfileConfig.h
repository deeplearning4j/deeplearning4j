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

#ifndef LIBND4J_DEVICE_PROFILE_CONFIG_H
#define LIBND4J_DEVICE_PROFILE_CONFIG_H

#include <system/common.h>

#include <string>

namespace sd {
namespace config {

/**
 * The device-profile override (ADR-0189, graph/kernelspec/DeviceProfileOverride.h): the capabilities removed from
 * the device every lane sees, so a lane that legalizes a device limit in its lowering (the soft binary64, the
 * 64-bit word pairs, the packed 8- and 16-bit storage, the FP8 widen / narrow) runs that legalization on a device
 * that has the capability natively and the result is compared with native on the same machine.
 *
 * This class holds NO state: the override is one process-wide value owned by graph/kernelspec, because the registry
 * every lane reads its device from lives there. The class is the Environment-facing surface (env.deviceProfile()),
 * so C++ and Java callers reach it the way they reach every other option, and the environment variable
 * ND4J_DEVICE_PROFILE_OVERRIDE is read the way every other one is.
 *
 * Spec grammar ("vulkan=-FP64,-INT64;levelzero=-FP64", "*=-FP8", "vulkan=vulkan:mali"), validation and what each
 * removal does to a profile: DeviceProfileOverride.h. An override can only REMOVE capabilities; one that would add a
 * capability a device lacks, an unknown engine, capability or profile name, or a malformed spec is rejected with an
 * exception and the previous override stays in force.
 */
class SD_LIB_EXPORT DeviceProfileConfig {
 public:
  DeviceProfileConfig();

  /** The override in force as normalized text (engines sorted, items in capability order); empty when none. */
  std::string overrideSpec() const;

  /**
   * Replaces the override with `spec` (empty removes it) and returns the PREVIOUS normalized spec, what a caller
   * passes back to restore it. Throws when the spec is rejected; the previous override then stays in force.
   */
  std::string setOverrideSpec(const std::string& spec);

  /**
   * Applies the ND4J_DEVICE_PROFILE_OVERRIDE environment variable, and always reports the (possibly empty) value so
   * the dispatch epoch starts from "no override" rather than "never reported". Throws on a rejected value: a process
   * whose environment names an override that cannot hold must not run as if it had been applied. Only capability
   * removals can be checked this early (no backend has registered a device yet); a canonical profile or a '+CAP'
   * assertion is rejected here with that reason, and is set from the API after the backend initialized.
   */
  void initFromEnvironment();
};

}  // namespace config
}  // namespace sd

#endif  // LIBND4J_DEVICE_PROFILE_CONFIG_H
