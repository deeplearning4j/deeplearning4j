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

#include <graph/levelzero/TritonLevelZeroDevice.h>

#include <config.h>

#if defined(HAVE_LEVELZERO) && HAVE_TRITON

#include <execution/AffinityManager.h>
#include <graph/DspDiagnostics.h>
#include <graph/gpu/TritonCudaDriverDispatch.h>
#include <graph/gpu/TritonTargetDispatch.h>
#include <graph/levelzero/LevelZeroDeviceProfile.h>
#include <graph/levelzero/LevelZeroDeviceRuntime.h>

#include <cstdio>
#include <string>

namespace sd {
namespace graph {

// --- TritonCudaDriverDispatch.h's device queries on the Level Zero chip -------------------------------------------

int tritonGetDeviceCount() { return LevelZeroDeviceRuntime::getInstance().deviceCount(); }

// The chip runs the CPU tree, whose one device is AffinityManager's ordinal: the device a plan (and so the Level Zero
// replay lane, GraphReplayFactory) is bound to. It names a Level Zero GPU only when the runtime lists one there.
int tritonGetCurrentDevice() {
  const int device = AffinityManager::currentDeviceId();
  return device >= 0 && device < tritonGetDeviceCount() ? device : -1;
}

int tritonGetDeviceProperties(int device, char* name, int nameLen, int* smMajor, int* smMinor) {
  // No SM version exists on a Level Zero device: the Intel lowering keys on measured facts
  // (TritonTargetDispatch::intelDeviceFacts), never on a version number.
  if (smMajor != nullptr) *smMajor = 0;
  if (smMinor != nullptr) *smMinor = 0;
  const LevelZeroDeviceHandles* handles = nullptr;
  const std::string unlisted = LevelZeroDeviceRuntime::getInstance().device(device, &handles);
  if (!unlisted.empty()) {
    DSP_DIAG(BACKEND, "tritonGetDeviceProperties: levelzero device %d: %s", device, unlisted.c_str());
    return -1;
  }
  if (name != nullptr && nameLen > 0) std::snprintf(name, static_cast<size_t>(nameLen), "%s", handles->deviceProps.name);
  return 0;
}

// --- The measured Intel Triton device profile ---------------------------------------------------------------------

std::string applyTritonLevelZeroDeviceFacts(int ordinal, kernelspec::DeviceProfile* profile) {
  const LevelZeroDeviceHandles* handles = nullptr;
  const std::string unlisted = LevelZeroDeviceRuntime::getInstance().device(ordinal, &handles);
  if (!unlisted.empty()) return unlisted;
  if (handles->deviceProps.type != ZE_DEVICE_TYPE_GPU) {
    return "levelzero device " + std::to_string(ordinal) + " is not ZE_DEVICE_TYPE_GPU (device_type=" +
           std::to_string(static_cast<int>(handles->deviceProps.type)) + ")";
  }
  TritonIntelDeviceFacts facts;
  const std::string unmeasured = TritonTargetDispatch::intelDeviceFacts(ordinal, &facts);
  if (!unmeasured.empty()) return unmeasured;

  // The float atomics the device reports (ze_float_atomic_ext_properties_t, chained on the module properties).
  ze_float_atomic_ext_properties_t floatAtomics = {};
  floatAtomics.stype = ZE_STRUCTURE_TYPE_FLOAT_ATOMIC_EXT_PROPERTIES;
  ze_device_module_properties_t moduleProps = {};
  moduleProps.stype = ZE_STRUCTURE_TYPE_DEVICE_MODULE_PROPERTIES;
  moduleProps.pNext = &floatAtomics;
  const ze_result_t moduleResult = zeDeviceGetModuleProperties(handles->device, &moduleProps);
  if (moduleResult != ZE_RESULT_SUCCESS) {
    char code[16];
    std::snprintf(code, sizeof(code), "0x%x", static_cast<unsigned>(moduleResult));
    return std::string("zeDeviceGetModuleProperties(ze_float_atomic_ext_properties_t) failed (ze_result_t=") + code +
           ")";
  }

  const kernelspec::LevelZeroReportedFacts reported = levelZeroReportedFacts(handles->computeProps, moduleProps);
  char id[48];
  std::snprintf(id, sizeof(id), "xpu:%08x:%08x", handles->deviceProps.vendorId, handles->deviceProps.deviceId);
  profile->deviceId = id;
  profile->acceleratorName = std::string(handles->deviceProps.name);
  // The float atomics the device reports, then the ONE fact definition the canonical Intel Triton samples share
  // (kernelspec::applyTritonIntelDeviceFacts, DeviceClassFacts.h).
  kernelspec::LevelZeroFloatAtomics reportedFloatAtomics;
  reportedFloatAtomics.fp16GlobalAdd = (floatAtomics.fp16Flags & ZE_DEVICE_FP_ATOMIC_EXT_FLAG_GLOBAL_ADD) != 0;
  reportedFloatAtomics.fp32GlobalAdd = (floatAtomics.fp32Flags & ZE_DEVICE_FP_ATOMIC_EXT_FLAG_GLOBAL_ADD) != 0;
  reportedFloatAtomics.fp64GlobalAdd = (floatAtomics.fp64Flags & ZE_DEVICE_FP_ATOMIC_EXT_FLAG_GLOBAL_ADD) != 0;
  kernelspec::applyTritonIntelDeviceFacts(*profile, reported, reportedFloatAtomics, facts.threadsPerWarp);
  return "";
}

}  // namespace graph
}  // namespace sd

#endif  // HAVE_LEVELZERO && HAVE_TRITON
