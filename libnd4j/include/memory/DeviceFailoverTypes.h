/* ******************************************************************************
 *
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

//
// Backend-neutral types of the device-memory failover policy (out-of-memory
// handling shared by every device backend's memory pool). The policy itself
// lives in memory/DeviceFailoverPolicy.h; this header carries only the types a
// pool's public interface needs, so it stays light to include.
//

#ifndef LIBND4J_DEVICE_FAILOVER_TYPES_H
#define LIBND4J_DEVICE_FAILOVER_TYPES_H

#include <system/common.h>

#include <cstddef>
#include <functional>
#include <mutex>
#include <unordered_set>

namespace sd {
namespace memory {

/**
 * Memory pressure event information
 */
struct SD_LIB_EXPORT MemoryPressureEvent {
  int requestedDeviceId;           // Device where allocation was requested
  size_t requestedSize;            // Size of allocation that failed
  size_t availableMemory;          // Available memory on requested device
  int alternativeDeviceId;         // Alternative device that has memory (-1 if none)
  bool isPeerAccessible;           // Whether alternative device is peer-accessible
  enum class Action {
    FAIL,           // Fail the allocation
    FAILOVER,       // Failover to alternative device (if peer)
    USE_PINNED_HOST // Use pinned host memory
  } recommendedAction;
};

/**
 * Callback type for memory pressure events
 * Return true to allow the allocation to proceed, false to fail
 */
using MemoryPressureCallback = std::function<bool(const MemoryPressureEvent& event)>;

// Minimum free memory a device must retain after a failover allocation lands on
// it. Below this floor a device cannot service its own library workspaces,
// module loads and driver scratch, and its consumers cascade into failures
// (CUDA: 'cuBLAS handle creation failed [3]').
static constexpr size_t kFailoverFloorMinBytes = 512ULL * 1024 * 1024;

// One other device admitted as a failover target: its free memory and whether
// the requesting device's kernels can read its memory directly (peer).
struct FailoverCandidate {
  int id;
  size_t freeMem;
  bool isPeer;
};

/**
 * Devices a pool's failover must never place memory on (subprocess memory
 * isolation: e.g. the staging process excludes the embedding subprocess's
 * device so it never displaces that process's resident pages).
 */
class FailoverDeviceExclusions {
 public:
  void add(int deviceId) {
    std::lock_guard<std::mutex> lock(mutex_);
    devices_.insert(deviceId);
  }

  void remove(int deviceId) {
    std::lock_guard<std::mutex> lock(mutex_);
    devices_.erase(deviceId);
  }

  void clear() {
    std::lock_guard<std::mutex> lock(mutex_);
    devices_.clear();
  }

  bool contains(int deviceId) const {
    std::lock_guard<std::mutex> lock(mutex_);
    return devices_.count(deviceId) > 0;
  }

 private:
  std::unordered_set<int> devices_;
  mutable std::mutex mutex_;
};

}  // namespace memory
}  // namespace sd

#endif  // LIBND4J_DEVICE_FAILOVER_TYPES_H
