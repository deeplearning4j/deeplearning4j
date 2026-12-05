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

#include <graph/kernelspec/DeviceProfileOverride.h>
#include <system/config/DeviceProfileConfig.h>
#include <system/config/EnvHelper.h>

namespace sd {
namespace config {

DeviceProfileConfig::DeviceProfileConfig() {
  // No state: the override is owned by graph/kernelspec (DeviceProfileOverride.h).
}

std::string DeviceProfileConfig::overrideSpec() const { return kernelspec::deviceProfileOverrideSpec(); }

std::string DeviceProfileConfig::setOverrideSpec(const std::string& spec) {
  return kernelspec::setDeviceProfileOverride(spec);
}

void DeviceProfileConfig::initFromEnvironment() {
  (void)kernelspec::setDeviceProfileOverride(readStringEnv("ND4J_DEVICE_PROFILE_OVERRIDE"));
}

}  // namespace config
}  // namespace sd
