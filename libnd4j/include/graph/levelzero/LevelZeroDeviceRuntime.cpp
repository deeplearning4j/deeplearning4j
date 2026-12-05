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

#include <graph/levelzero/LevelZeroDeviceRuntime.h>

#ifdef HAVE_LEVELZERO

#include <graph/levelzero/LevelZeroLaneAdmission.h>

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <utility>
#include <vector>

namespace sd {
namespace graph {

namespace {

// "<call> failed (ze_result_t=0x<hex>)", the spelling the rest of the lane uses.
std::string zeCallFailure(const char* call, ze_result_t result) {
  char code[32];
  std::snprintf(code, sizeof(code), "0x%x", static_cast<unsigned>(result));
  return std::string(call) + " failed (ze_result_t=" + code + ")";
}

bool rangesOverlap(const void* aBase, size_t aBytes, const void* bBase, size_t bBytes) {
  const auto a = reinterpret_cast<uintptr_t>(aBase);
  const auto b = reinterpret_cast<uintptr_t>(bBase);
  return a < b + bBytes && b < a + aBytes;
}

}  // namespace

LevelZeroDeviceRuntime& LevelZeroDeviceRuntime::getInstance() {
  // Leaked on purpose: lanes may release modules and allocations from static destructors, after which a destroyed
  // context would turn every release into a use-after-free. The driver reclaims the context at process exit.
  static LevelZeroDeviceRuntime* instance = new LevelZeroDeviceRuntime();
  return *instance;
}

LevelZeroDeviceRuntime::~LevelZeroDeviceRuntime() = default;

std::string LevelZeroDeviceRuntime::initializeLocked() {
  if (initialized_) return initFailure_;
  initialized_ = true;
  LevelZeroDeviceList list;
  initFailure_ = enumerateLevelZeroDevices(&list);
  if (!initFailure_.empty()) return initFailure_;
  ze_context_desc_t contextDesc = {};
  contextDesc.stype = ZE_STRUCTURE_TYPE_CONTEXT_DESC;
  ze_context_handle_t context = nullptr;
  const ze_result_t contextResult = zeContextCreate(list.driver, &contextDesc, &context);
  if (contextResult != ZE_RESULT_SUCCESS || context == nullptr) {
    initFailure_ = zeCallFailure("zeContextCreate", contextResult);
    return initFailure_;
  }
  driver_ = list.driver;
  context_ = context;
  devices_ = list.devices;
  handles_.assign(devices_.size(), LevelZeroDeviceHandles{});
  measured_.assign(devices_.size(), false);
  return "";
}

int LevelZeroDeviceRuntime::deviceCount() {
  std::lock_guard<std::mutex> lock(mutex_);
  if (!initializeLocked().empty()) return 0;
  return static_cast<int>(devices_.size());
}

std::string LevelZeroDeviceRuntime::device(int ordinal, const LevelZeroDeviceHandles** out) {
  std::lock_guard<std::mutex> lock(mutex_);
  const std::string failure = initializeLocked();
  if (!failure.empty()) return failure;
  if (ordinal < 0 || static_cast<size_t>(ordinal) >= devices_.size()) {
    return "levelzero device ordinal " + std::to_string(ordinal) + " is out of range (the driver lists " +
           std::to_string(devices_.size()) + ")";
  }
  const size_t index = static_cast<size_t>(ordinal);
  if (!measured_[index]) {
    LevelZeroDeviceHandles handles;
    handles.driver = driver_;
    handles.context = context_;
    handles.device = devices_[index];
    handles.deviceProps.stype = ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES;
    ze_result_t result = zeDeviceGetProperties(handles.device, &handles.deviceProps);
    if (result != ZE_RESULT_SUCCESS) return zeCallFailure("zeDeviceGetProperties", result);
    handles.computeProps.stype = ZE_STRUCTURE_TYPE_DEVICE_COMPUTE_PROPERTIES;
    result = zeDeviceGetComputeProperties(handles.device, &handles.computeProps);
    if (result != ZE_RESULT_SUCCESS) return zeCallFailure("zeDeviceGetComputeProperties", result);
    handles.moduleProps.stype = ZE_STRUCTURE_TYPE_DEVICE_MODULE_PROPERTIES;
    result = zeDeviceGetModuleProperties(handles.device, &handles.moduleProps);
    if (result != ZE_RESULT_SUCCESS) return zeCallFailure("zeDeviceGetModuleProperties", result);
    int32_t queueOrdinal = 0;
    const std::string queueFailure = levelZeroComputeQueueGroup(handles.device, &queueOrdinal);
    if (!queueFailure.empty()) return queueFailure;
    handles.computeQueueOrdinal = static_cast<uint32_t>(queueOrdinal);
    handles_[index] = handles;
    measured_[index] = true;
  }
  *out = &handles_[index];
  return "";
}

// ─── LevelZeroBufferMirrors ─────────────────────────────────────────────────

LevelZeroBufferMirrors::LevelZeroBufferMirrors(int deviceOrdinal) : deviceOrdinal_(deviceOrdinal) {}

LevelZeroBufferMirrors::~LevelZeroBufferMirrors() { clear(); }

void LevelZeroBufferMirrors::clear() {
  if (entries_.empty()) return;
  const LevelZeroDeviceHandles* handles = nullptr;
  // The context outlives every lane (LevelZeroDeviceRuntime is never destroyed), so a mirror allocated on it can
  // always be freed there.
  if (LevelZeroDeviceRuntime::getInstance().device(deviceOrdinal_, &handles).empty()) {
    for (const Entry& entry : entries_) {
      if (entry.device != nullptr) zeMemFree(handles->context, entry.device);
      if (entry.staging != nullptr) zeMemFree(handles->context, entry.staging);
    }
  }
  entries_.clear();
}

std::string LevelZeroBufferMirrors::find(const void* host, size_t bytes, Access access, void** device) const {
  const bool reads = access != Access::WRITE;
  const bool writes = access != Access::READ;
  for (const Entry& entry : entries_) {
    if (entry.host == host && entry.bytes == bytes) {
      if ((reads && !entry.read) || (writes && !entry.write)) {
        return "levelzero_mirror_access_not_recorded: the " + std::to_string(bytes) +
               "-byte host range is not staged in the direction the operand now needs";
      }
      *device = entry.device;
      return "";
    }
  }
  return "levelzero_mirror_not_recorded: the " + std::to_string(bytes) +
         "-byte host range was not mirrored when the submission was recorded";
}

std::string LevelZeroBufferMirrors::mirror(const void* host, size_t bytes, Access access, void** device) {
  if (host == nullptr) return "levelzero_mirror_null_host_buffer";
  if (bytes == 0) return "levelzero_mirror_empty_host_buffer";
  const bool reads = access != Access::WRITE;
  const bool writes = access != Access::READ;
  for (Entry& entry : entries_) {
    if (entry.host == host && entry.bytes == bytes) {
      entry.read = entry.read || reads;
      entry.write = entry.write || writes;
      *device = entry.device;
      return "";
    }
    if (rangesOverlap(entry.host, entry.bytes, host, bytes)) {
      return "levelzero_mirror_overlapping_host_ranges: " + std::to_string(bytes) +
             " bytes overlap an already mirrored " + std::to_string(entry.bytes) + "-byte range";
    }
  }
  const LevelZeroDeviceHandles* handles = nullptr;
  const std::string failure = LevelZeroDeviceRuntime::getInstance().device(deviceOrdinal_, &handles);
  if (!failure.empty()) return failure;
  ze_device_mem_alloc_desc_t deviceDesc = {};
  deviceDesc.stype = ZE_STRUCTURE_TYPE_DEVICE_MEM_ALLOC_DESC;
  void* deviceCopy = nullptr;
  ze_result_t result = zeMemAllocDevice(handles->context, &deviceDesc, bytes, 64, handles->device, &deviceCopy);
  if (result != ZE_RESULT_SUCCESS || deviceCopy == nullptr) return zeCallFailure("zeMemAllocDevice", result);
  ze_host_mem_alloc_desc_t hostDesc = {};
  hostDesc.stype = ZE_STRUCTURE_TYPE_HOST_MEM_ALLOC_DESC;
  void* staging = nullptr;
  result = zeMemAllocHost(handles->context, &hostDesc, bytes, 64, &staging);
  if (result != ZE_RESULT_SUCCESS || staging == nullptr) {
    zeMemFree(handles->context, deviceCopy);
    return zeCallFailure("zeMemAllocHost", result);
  }
  Entry entry;
  entry.host = const_cast<void*>(host);
  entry.bytes = bytes;
  entry.staging = staging;
  entry.device = deviceCopy;
  entry.read = reads;
  entry.write = writes;
  entries_.push_back(entry);
  *device = deviceCopy;
  return "";
}

void LevelZeroBufferMirrors::beginRetarget() {
  for (Entry& entry : entries_) entry.retargeted = false;
}

std::string LevelZeroBufferMirrors::retarget(void* device, const void* host, size_t bytes, Access access) {
  if (host == nullptr) return "levelzero_mirror_null_host_buffer";
  const bool reads = access != Access::WRITE;
  const bool writes = access != Access::READ;
  for (Entry& entry : entries_) {
    if (entry.device != device) continue;
    if (entry.bytes != bytes) {
      return "levelzero_mirror_size_changed: the operand's host buffer is now " + std::to_string(bytes) +
             " bytes, its device copy " + std::to_string(entry.bytes);
    }
    if ((reads && !entry.read) || (writes && !entry.write)) {
      return "levelzero_mirror_access_not_recorded: the " + std::to_string(bytes) +
             "-byte range is not staged in the direction the operand now needs";
    }
    if (entry.retargeted && entry.host != host) {
      return "levelzero_mirror_operands_diverged: operands recorded on one " + std::to_string(bytes) +
             "-byte host buffer now resolve to different buffers";
    }
    entry.host = const_cast<void*>(host);
    entry.retargeted = true;
    return "";
  }
  return "levelzero_mirror_not_recorded: no device copy recorded for the operand's " + std::to_string(bytes) +
         "-byte host buffer";
}

std::string LevelZeroBufferMirrors::endRetarget() const {
  std::vector<std::pair<uintptr_t, size_t>> ranges;
  ranges.reserve(entries_.size());
  for (const Entry& entry : entries_) ranges.emplace_back(reinterpret_cast<uintptr_t>(entry.host), entry.bytes);
  std::sort(ranges.begin(), ranges.end());
  for (size_t i = 1; i < ranges.size(); ++i) {
    if (ranges[i - 1].first + ranges[i - 1].second > ranges[i].first) {
      return "levelzero_mirror_overlapping_host_ranges: after the refresh a " + std::to_string(ranges[i].second) +
             "-byte host buffer overlaps a " + std::to_string(ranges[i - 1].second) + "-byte mirrored one";
    }
  }
  return "";
}

void LevelZeroBufferMirrors::stageIn() const {
  for (const Entry& entry : entries_) {
    if (entry.read) std::memcpy(entry.staging, entry.host, entry.bytes);
  }
}

void LevelZeroBufferMirrors::stageOut() const {
  for (const Entry& entry : entries_) {
    if (entry.write) std::memcpy(entry.host, entry.staging, entry.bytes);
  }
}

std::string LevelZeroBufferMirrors::appendUploads(ze_command_list_handle_t list) const {
  bool any = false;
  for (const Entry& entry : entries_) {
    if (!entry.read) continue;
    const ze_result_t result =
        zeCommandListAppendMemoryCopy(list, entry.device, entry.staging, entry.bytes, nullptr, 0, nullptr);
    if (result != ZE_RESULT_SUCCESS) return zeCallFailure("zeCommandListAppendMemoryCopy(staging->device)", result);
    any = true;
  }
  if (any) {
    const ze_result_t result = zeCommandListAppendBarrier(list, nullptr, 0, nullptr);
    if (result != ZE_RESULT_SUCCESS) return zeCallFailure("zeCommandListAppendBarrier(after uploads)", result);
  }
  return "";
}

std::string LevelZeroBufferMirrors::appendDownloads(ze_command_list_handle_t list) const {
  bool any = false;
  for (const Entry& entry : entries_) {
    if (entry.write) {
      any = true;
      break;
    }
  }
  if (!any) return "";
  ze_result_t result = zeCommandListAppendBarrier(list, nullptr, 0, nullptr);
  if (result != ZE_RESULT_SUCCESS) return zeCallFailure("zeCommandListAppendBarrier(before downloads)", result);
  for (const Entry& entry : entries_) {
    if (!entry.write) continue;
    result = zeCommandListAppendMemoryCopy(list, entry.staging, entry.device, entry.bytes, nullptr, 0, nullptr);
    if (result != ZE_RESULT_SUCCESS) return zeCallFailure("zeCommandListAppendMemoryCopy(device->staging)", result);
  }
  return "";
}

}  // namespace graph
}  // namespace sd

#endif  // HAVE_LEVELZERO
