/* ******************************************************************************
 *
 * This program and the accompanying materials are made available under the
 * terms of the Apache License, Version 2.0 which is available at
 * https://www.apache.org/licenses/LICENSE-2.0.
 *
 * See the NOTICE file distributed with this work for additional information
 * regarding copyright ownership.
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
 * WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 *
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/

#ifndef LIBND4J_EXECUTION_VULKAN_VULKANDEVICESCOPE_H
#define LIBND4J_EXECUTION_VULKAN_VULKANDEVICESCOPE_H

#include <config.h>

#if defined(SD_VULKAN)

#include <execution/AffinityManager.h>
#include <system/common.h>

#include <string>

namespace sd {

/**
 * RAII selection of the calling thread's current Vulkan device.
 *
 * Selects deviceId through AffinityManager (the same thread-current device that
 * Vulkan DataBuffer and LaunchContext construction read) and restores the
 * previous device when the scope ends. Used wherever device-resident temporaries
 * must be created on the exact device of an existing buffer rather than on the
 * thread's current device.
 *
 * The modelparallel DeviceContextGuard works in the global multi-engine index
 * space and silently ignores selection failures, so it is not a substitute.
 * This scope throws on an invalid device and never throws while restoring.
 *
 * operation must be a string literal (or otherwise outlive the scope); it only
 * labels error messages.
 */
class VulkanDeviceScope {
 public:
  VulkanDeviceScope(int deviceId, const char* operation)
      : operation_(operation == nullptr ? "Vulkan operation" : operation),
        previousDeviceId_(AffinityManager::currentDeviceId()),
        changed_(previousDeviceId_ != deviceId) {
    if (deviceId < 0) {
      std::string message(operation_);
      message += " requires a physical Vulkan device";
      THROW_EXCEPTION(message.c_str());
    }
    if (changed_) {
      AffinityManager::setCurrentDevice(deviceId);
    }
  }

  ~VulkanDeviceScope() noexcept {
    if (!changed_) {
      return;
    }
    try {
      AffinityManager::setCurrentDevice(previousDeviceId_);
    } catch (...) {
      // Destructors must not throw while unwinding. The device-scoped work has
      // already completed or failed; record the restoration failure instead.
      try {
        std::string message(operation_);
        message += ": restoring the previous Vulkan device failed";
        safeSetErrorContext(1, message.c_str());
      } catch (...) {
        safeSetErrorContext(1, "Vulkan device scope: restoring the previous device failed");
      }
    }
  }

  VulkanDeviceScope(const VulkanDeviceScope&) = delete;
  VulkanDeviceScope& operator=(const VulkanDeviceScope&) = delete;

  int previousDeviceId() const { return previousDeviceId_; }

 private:
  const char* operation_;
  int previousDeviceId_;
  bool changed_;
};

}  // namespace sd

#endif  // SD_VULKAN

#endif  // LIBND4J_EXECUTION_VULKAN_VULKANDEVICESCOPE_H
