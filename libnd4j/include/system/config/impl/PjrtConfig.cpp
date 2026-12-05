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

#include <system/config/EnvHelper.h>
#include <system/config/PjrtConfig.h>

#include <cctype>

namespace sd {
namespace config {

namespace {

std::string trimAscii(const std::string& value) {
  size_t first = 0;
  size_t last = value.size();
  while (first < last && std::isspace(static_cast<unsigned char>(value[first]))) ++first;
  while (last > first && std::isspace(static_cast<unsigned char>(value[last - 1]))) --last;
  return value.substr(first, last - first);
}

}  // namespace

PjrtConfig::PjrtConfig() {
  // Defaults set via member initializers.
}

std::string PjrtConfig::cpuPlugin() const {
  std::lock_guard<std::mutex> lock(_mutex);
  return _cpuPlugin;
}

void PjrtConfig::setCpuPlugin(const std::string& path) {
  const std::string trimmed = trimAscii(path);
  std::lock_guard<std::mutex> lock(_mutex);
  _cpuPlugin = trimmed;
}

std::string PjrtConfig::targetStatus() const {
  std::lock_guard<std::mutex> lock(_mutex);
  return _targetStatus;
}

void PjrtConfig::setTargetStatus(const std::string& status) {
  std::lock_guard<std::mutex> lock(_mutex);
  _targetStatus = status;
}

void PjrtConfig::initFromEnvironment() {
  const std::string value = trimAscii(readStringEnv("ND4J_PJRT_CPU_PLUGIN"));
  if (!value.empty()) setCpuPlugin(value);
}

}  // namespace config
}  // namespace sd
