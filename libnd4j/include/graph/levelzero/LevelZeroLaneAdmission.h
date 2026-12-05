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

// Which Level Zero devices the DSP replay lane executes on (ADR-0160), and the one place their profiles enter the
// kernelspec::DeviceProfile registry.
//
// The lane's central admission (kernelspec::admitOnRegisteredLane) and its slot describer read a device's
// capabilities from the registry by (engine, ordinal), as every other engine's do (registerDeviceProfile /
// findDeviceProfile, DeviceProfile.h). A Level Zero device is therefore measured and registered before the lane is
// asked to run. levelZeroLaneAdmission() measures each device the first driver lists: the canonical tier its queries
// meet and the SPIR-V target its compiler accepts (LevelZeroKernelProducer::measureTargetProfile, the measurement a
// replay handle binds as its receipt), plus the compute queue group its command queue is created on. A device that
// passes all three is registered at its index in the driver's list, which is the DSP device id the lane addresses
// (LevelZeroReplayHandle selects devices[deviceId]).
//
// The lane is executable (ReplayCapabilityMatrix::levelZero.recorderAvailable) exactly when the device the calling
// thread addresses (AffinityManager::currentDeviceId(), the ordinal the recorder reads the registry with) is
// admitted: this build compiles the MLIR producer, a Level Zero GPU driver and device exist, the device meets a
// canonical tier, accepts a SPIR-V version this build can target, and has a compute queue group. Every one of those
// is read from the device, and a host that fails one reports which in the verdict's reason.
//
// The verdict is a function of the hardware and of the device-profile override (kernelspec/DeviceProfileOverride.h):
// an override that removes a capability moves the tier a device is classified into, and the registry entry and the
// receipt a handle binds must name the same tier. The verdict is therefore resolved once per override spec, and the
// tiers are registered again when the spec changes (a registration replaces the one at its ordinal).

#ifndef LIBND4J_LEVELZERO_LANE_ADMISSION_H
#define LIBND4J_LEVELZERO_LANE_ADMISSION_H

#include <system/common.h>

#ifdef HAVE_LEVELZERO

#include <level_zero/ze_api.h>

#include <cstdint>
#include <string>
#include <vector>

namespace sd {
namespace graph {

// The first Level Zero driver and every device it lists, in the driver's own order. That order is the device id the
// lane indexes with (LevelZeroReplayHandle) and the ordinal an admitted device registers under.
struct LevelZeroDeviceList {
  ze_driver_handle_t driver = nullptr;
  std::vector<ze_device_handle_t> devices;
};

// Initializes the GPU drivers and fills `list` with the first driver and its devices. Empty when `list` is set;
// otherwise why no device is listed, named with its ze_result_t where a call failed: "zeInit failed (ze_result_t=..)",
// "zeDriverGet failed (ze_result_t=..)", "zeDriverGet found no Level Zero driver", "zeDeviceGet failed
// (ze_result_t=..)" or "zeDeviceGet found no device on the first driver". The one enumeration the replay handle, the
// lane admission and the device-profile report share, so they list the same devices in the same order.
std::string enumerateLevelZeroDevices(LevelZeroDeviceList* list);

// The ordinal of the first command queue group of `device` that supports compute and has at least one queue: the group
// a replay handle creates its command queue on (a fixed ordinal is not an executable-queue guarantee). Empty when
// `ordinal` is set; otherwise "levelzero_compute_queue_group_properties_unavailable" (the group properties could not
// be read) or "levelzero_compute_queue_group_not_found" (no group computes).
std::string levelZeroComputeQueueGroup(ze_device_handle_t device, int32_t* ordinal);

// What the lane admission found on this host.
struct LevelZeroLaneAdmission {
  // Devices the first driver lists; 0 when none is listed.
  int devices = 0;
  // The ordinals (driver-list indexes, ascending) whose profile is registered and whose receipt a handle can bind.
  std::vector<int> admittedOrdinals;
  // Empty when every listed device is admitted. Otherwise why the host lists no device (enumerateLevelZeroDevices) or,
  // per declined device, "device <ordinal>: <why>" joined by "; ".
  std::string reason;

  // Whether the device at `ordinal` is admitted: a handle on it can record and replay.
  bool admits(int ordinal) const;
};

// Measures every device of the first driver, registers the admitted ones in the DeviceProfile registry, and returns
// the verdict. Resolved once per device-profile override spec and cached; a call under an unchanged spec measures
// nothing. Thread-safe.
LevelZeroLaneAdmission levelZeroLaneAdmission();

// Whether the replay lane can execute on the device the calling thread addresses: the value
// GraphReplayFactory::capabilities() reports as levelZero.recorderAvailable.
bool levelZeroLaneAvailable();

}  // namespace graph
}  // namespace sd

#endif  // HAVE_LEVELZERO

#endif  // LIBND4J_LEVELZERO_LANE_ADMISSION_H
