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

// Level Zero lane admission (ADR-0160): see LevelZeroLaneAdmission.h. Compiled only under HAVE_LEVELZERO, the same
// gate as LevelZeroReplayHandle.cpp, so only the Level Zero chip carries it.

#include <config.h>
#include <system/common.h>

#ifdef HAVE_LEVELZERO

#include <graph/levelzero/LevelZeroLaneAdmission.h>

#include <execution/AffinityManager.h>
#include <graph/DspDiagnostics.h>
#include <graph/kernelspec/DeviceProfile.h>
#include <graph/kernelspec/DeviceProfileOverride.h>
#include <graph/kernelspec/KernelExprEmitter.h>
#include <graph/levelzero/LevelZeroKernelProducer.h>

#include <algorithm>
#include <cstdio>
#include <exception>
#include <mutex>
#include <string>
#include <vector>

namespace sd {
namespace graph {

namespace {

// "<call> failed (ze_result_t=0x<hex>)": the spelling every Level Zero failure of the device report uses.
std::string zeFailure(const char* call, ze_result_t result) {
  char code[32];
  std::snprintf(code, sizeof(code), "0x%x", static_cast<unsigned>(result));
  return std::string(call) + " failed (ze_result_t=" + code + ")";
}

}  // namespace

std::string enumerateLevelZeroDevices(LevelZeroDeviceList* list) {
  list->driver = nullptr;
  list->devices.clear();

  const ze_result_t initResult = zeInit(ZE_INIT_FLAG_GPU_ONLY);
  if (initResult != ZE_RESULT_SUCCESS) return zeFailure("zeInit", initResult);

  // The first driver: the one every replay handle of the lane addresses.
  uint32_t driverCount = 1;
  ze_driver_handle_t driver = nullptr;
  const ze_result_t driverResult = zeDriverGet(&driverCount, &driver);
  if (driverResult != ZE_RESULT_SUCCESS) return zeFailure("zeDriverGet", driverResult);
  if (driverCount == 0 || driver == nullptr) return "zeDriverGet found no Level Zero driver";

  uint32_t deviceCount = 0;
  ze_result_t deviceResult = zeDeviceGet(driver, &deviceCount, nullptr);
  if (deviceResult != ZE_RESULT_SUCCESS) return zeFailure("zeDeviceGet", deviceResult);
  if (deviceCount == 0) return "zeDeviceGet found no device on the first driver";

  std::vector<ze_device_handle_t> devices(deviceCount);
  deviceResult = zeDeviceGet(driver, &deviceCount, devices.data());
  if (deviceResult != ZE_RESULT_SUCCESS) return zeFailure("zeDeviceGet", deviceResult);
  devices.resize(deviceCount);

  list->driver = driver;
  list->devices = devices;
  return "";
}

std::string levelZeroComputeQueueGroup(ze_device_handle_t device, int32_t* ordinal) {
  uint32_t queueGroupCount = 0;
  if (zeDeviceGetCommandQueueGroupProperties(device, &queueGroupCount, nullptr) != ZE_RESULT_SUCCESS ||
      queueGroupCount == 0) {
    return "levelzero_compute_queue_group_properties_unavailable";
  }
  std::vector<ze_command_queue_group_properties_t> queueGroups(queueGroupCount);
  for (ze_command_queue_group_properties_t& group : queueGroups) {
    group.stype = ZE_STRUCTURE_TYPE_COMMAND_QUEUE_GROUP_PROPERTIES;
    group.pNext = nullptr;
  }
  if (zeDeviceGetCommandQueueGroupProperties(device, &queueGroupCount, queueGroups.data()) != ZE_RESULT_SUCCESS ||
      queueGroupCount == 0 || queueGroupCount > queueGroups.size()) {
    return "levelzero_compute_queue_group_properties_unavailable";
  }
  for (uint32_t group = 0; group < queueGroupCount; ++group) {
    if ((queueGroups[group].flags & ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COMPUTE) != 0 &&
        queueGroups[group].numQueues > 0) {
      *ordinal = static_cast<int32_t>(group);
      return "";
    }
  }
  return "levelzero_compute_queue_group_not_found";
}

bool LevelZeroLaneAdmission::admits(int ordinal) const {
  return std::find(admittedOrdinals.begin(), admittedOrdinals.end(), ordinal) != admittedOrdinals.end();
}

namespace {

// The verdict held for one device-profile override spec.
struct AdmissionState {
  std::mutex mutex;
  bool resolved = false;
  // The normalized override spec (kernelspec::deviceProfileOverrideSpec) the verdict was resolved under.
  std::string spec;
  LevelZeroLaneAdmission verdict;
};

AdmissionState& admissionState() {
  static AdmissionState state;
  return state;
}

// Measures the device at `ordinal` and registers its profile. Empty when the device is admitted; otherwise why it is
// not.
std::string admitDevice(ze_device_handle_t device, int ordinal) {
#if defined(HAVE_MLIR) && HAVE_MLIR
  // The measurement a replay handle binds as its receipt, read on the same device: the canonical tier the device's
  // queries meet (under the device-profile override in force) and the SPIR-V target its compiler accepts. A device
  // that meets no tier, accepts no SPIR-V, or accepts a version this build's MLIR cannot target has no producer.
  kernelspec::DeviceProfile admitted;
  kernelspec::SpirvTargetProfile target;
  const std::string unmeasured = LevelZeroKernelProducer::measureTargetProfile(device, &admitted, &target);
  if (!unmeasured.empty()) return unmeasured;

  // The group the replay handle creates its command queue on; a device without one cannot run a command list.
  int32_t queueGroupOrdinal = -1;
  const std::string noQueueGroup = levelZeroComputeQueueGroup(device, &queueGroupOrdinal);
  if (!noQueueGroup.empty()) return noQueueGroup;

  // The registry holds one profile per (engine, ordinal), and the lane reads it by the DSP device id, which indexes
  // the driver's device list. A registration the device-profile override cannot hold on is refused by the registry.
  admitted.ordinal = ordinal;
  try {
    if (!kernelspec::registerDeviceProfile(kernelspec::kEngineLevelZero, admitted))
      return "levelzero_device_profile_not_registered";
  } catch (const std::exception& refused) {
    return std::string("levelzero_device_profile_refused: ") + refused.what();
  }
  return "";
#else
  (void)device;
  (void)ordinal;
  return "levelzero_mlir_not_compiled: this build has no MLIR, so no SPIR-V producer can compile a stage";
#endif
}

// The verdict under the override in force, resolved when none is held for that spec. The caller holds state.mutex.
const LevelZeroLaneAdmission& resolvedAdmission(AdmissionState& state) {
  const std::string spec = kernelspec::deviceProfileOverrideSpec();
  if (state.resolved && state.spec == spec) return state.verdict;

  LevelZeroLaneAdmission verdict;
  LevelZeroDeviceList listed;
  const std::string unlisted = enumerateLevelZeroDevices(&listed);
  if (!unlisted.empty()) {
    verdict.reason = unlisted;
  } else {
    verdict.devices = static_cast<int>(listed.devices.size());
    for (int ordinal = 0; ordinal < verdict.devices; ++ordinal) {
      const std::string declined = admitDevice(listed.devices[static_cast<size_t>(ordinal)], ordinal);
      if (declined.empty()) {
        verdict.admittedOrdinals.push_back(ordinal);
        continue;
      }
      if (!verdict.reason.empty()) verdict.reason += "; ";
      verdict.reason += "device " + std::to_string(ordinal) + ": " + declined;
    }
  }
  DSP_DIAG(BACKEND, "levelZeroLaneAdmission: override='%s' devices=%d admitted=%zu%s%s", spec.c_str(),
           verdict.devices, verdict.admittedOrdinals.size(), verdict.reason.empty() ? "" : " reason=",
           verdict.reason.c_str());

  state.verdict = verdict;
  state.spec = spec;
  state.resolved = true;
  return state.verdict;
}

}  // namespace

LevelZeroLaneAdmission levelZeroLaneAdmission() {
  AdmissionState& state = admissionState();
  std::lock_guard<std::mutex> lock(state.mutex);
  return resolvedAdmission(state);
}

bool levelZeroLaneAvailable() {
  // The ordinal the recorder reads the registry with (NativeDynamicShapePlan's Level Zero lane records on the device
  // the calling thread is bound to).
  const int ordinal = AffinityManager::currentDeviceId();
  AdmissionState& state = admissionState();
  std::lock_guard<std::mutex> lock(state.mutex);
  return resolvedAdmission(state).admits(ordinal);
}

}  // namespace graph
}  // namespace sd

#endif  // HAVE_LEVELZERO
