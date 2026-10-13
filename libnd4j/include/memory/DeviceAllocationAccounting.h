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
// Backend-neutral MemoryCounter policy for owned device (special) allocations.
// Every accelerator DataBuffer admits, charges and discharges through these
// helpers; only the pool that actually allocates stays per backend.
//

#ifndef LIBND4J_DEVICEALLOCATIONACCOUNTING_H
#define LIBND4J_DEVICEALLOCATIONACCOUNTING_H

#include <graph/DspDiagnostics.h>
#include <memory/MemoryCounter.h>
#include <system/common.h>

#include <cstdint>
#include <string>

namespace sd {
namespace memory {

// An owned special allocation is charged its logical length (never the pool's
// padded or reserved size) against its device and the DEVICE group.
inline void chargeDeviceAllocation(int deviceId, LongType bytes) {
  if (bytes <= 0) return;
  if (deviceId < 0) {
    THROW_EXCEPTION("DataBuffer: cannot charge a device allocation without a device identity");
  }
  auto& counter = MemoryCounter::getInstance();
  counter.countIn(deviceId, bytes);
  counter.countIn(MemoryType::DEVICE, bytes);
}

inline void dischargeDeviceAllocation(int deviceId, LongType bytes) {
  if (bytes <= 0 || deviceId < 0) return;
  auto& counter = MemoryCounter::getInstance();
  counter.countOut(deviceId, bytes);
  counter.countOut(MemoryType::DEVICE, bytes);
}

// Admit `bytes` against deviceId's limit BEFORE allocating. MemoryCounter charges
// live logical buffers, not pool reservations, so reusable pool blocks never
// discount the cap. Refusal throws before any state change. poolStats(used,
// reserved) is consulted only to explain a refusal.
template <typename PoolStats>
inline void admitDeviceAllocation(const void* buffer, int deviceId, LongType bytes,
                                  bool specialIsNull, PoolStats&& poolStats) {
  auto& counter = MemoryCounter::getInstance();
  if (bytes <= 0 || counter.validateDevice(deviceId, bytes)) return;

  const LongType deviceLimit = counter.deviceLimit(deviceId);
  const LongType deviceAllocated = counter.allocatedDevice(deviceId);
  uint64_t poolUsed = 0;
  uint64_t poolReserved = 0;
  poolStats(poolUsed, poolReserved);
  const uint64_t poolFreeReserved = poolReserved > poolUsed ? poolReserved - poolUsed : 0;
  DSP_DIAG(MEMORY,
           "ALLOC_REFUSED: db=%p bytes=%lld dev=%d counterFree=%lldMB "
           "poolFreeReserved=%lluMB shortfall=%lldMB",
           buffer, (long long)bytes, deviceId,
           (long long)(deviceLimit - deviceAllocated) / (1024 * 1024),
           (unsigned long long)(poolFreeReserved / (1024 * 1024)),
           (long long)(bytes - (deviceLimit - deviceAllocated)) / (1024 * 1024));
  std::string errorMessage = "DataBuffer::allocateSpecial: Requested amount exceeds device limits";
  errorMessage += " DeviceId: ";
  errorMessage += std::to_string(deviceId);
  errorMessage += " Device limit: ";
  errorMessage += std::to_string(deviceLimit);
  errorMessage += " Device allocated: ";
  errorMessage += std::to_string(deviceAllocated);
  errorMessage += " Requested amount: ";
  errorMessage += std::to_string(bytes);
  errorMessage += " Special buffer is nullptr : ";
  errorMessage += std::to_string(specialIsNull);
  THROW_EXCEPTION(errorMessage.c_str());
}

}  // namespace memory
}  // namespace sd

#endif  // LIBND4J_DEVICEALLOCATIONACCOUNTING_H
