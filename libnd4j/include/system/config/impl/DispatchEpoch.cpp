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

#include <system/config/DispatchEpoch.h>

#include <cstdio>
#include <cstring>

namespace sd {
namespace config {

namespace {

constexpr uint64_t kFnvOffsetBasis = 0xcbf29ce484222325ULL;
constexpr uint64_t kFnvPrime = 0x100000001b3ULL;

// The components of each input, in canonical order. The order is part of the persisted fingerprint:
// reordering or renaming an entry changes every fingerprint, which is the intended effect of changing
// what an input is made of. Each owner reports the component it owns:
//   ROUTING_POLICY       RoutingPolicy::setText / clear                       (one component per level)
//   NUMERICS_PERMISSION  CoreConfig, DspConfig, TritonConfig setters
//   HELPER_CONFIG        CoreConfig setters
//   COMPILE_SCOPE        TritonConfig setters
//   DEVICE_PROFILE       kernelspec::setDeviceProfileOverride (DeviceProfileOverride.cpp)
const char* const kRoutingPolicyComponents[] = {"eagerHelper", "dspGraphLane", "dspLaneRoute"};
const char* const kNumericsComponents[] = {"cublasTf32", "dspFp16Compute", "tritonTf32"};
const char* const kHelperConfigComponents[] = {"allowHelpers",       "useOneDnn", "useMps", "useAccelerate",
                                               "disabledEngineMask", "enginePriority"};
const char* const kCompileScopeComponents[] = {"tritonCompileAll", "tritonIncludeTypes", "tritonGraphCapture"};
const char* const kDeviceProfileComponents[] = {"override"};

int componentCount(DispatchInput input) {
  switch (input) {
    case DispatchInput::ROUTING_POLICY: return static_cast<int>(sizeof(kRoutingPolicyComponents) / sizeof(char*));
    case DispatchInput::NUMERICS_PERMISSION: return static_cast<int>(sizeof(kNumericsComponents) / sizeof(char*));
    case DispatchInput::HELPER_CONFIG: return static_cast<int>(sizeof(kHelperConfigComponents) / sizeof(char*));
    case DispatchInput::COMPILE_SCOPE: return static_cast<int>(sizeof(kCompileScopeComponents) / sizeof(char*));
    case DispatchInput::DEVICE_PROFILE: return static_cast<int>(sizeof(kDeviceProfileComponents) / sizeof(char*));
    case DispatchInput::COUNT_: return 0;
  }
  return 0;
}

const char* componentName(DispatchInput input, int index) {
  switch (input) {
    case DispatchInput::ROUTING_POLICY: return kRoutingPolicyComponents[index];
    case DispatchInput::NUMERICS_PERMISSION: return kNumericsComponents[index];
    case DispatchInput::HELPER_CONFIG: return kHelperConfigComponents[index];
    case DispatchInput::COMPILE_SCOPE: return kCompileScopeComponents[index];
    case DispatchInput::DEVICE_PROFILE: return kDeviceProfileComponents[index];
    case DispatchInput::COUNT_: return "";
  }
  return "";
}

uint64_t fnvStep(uint64_t hash, unsigned char byte) { return (hash ^ byte) * kFnvPrime; }

// Feeds a 64-bit value as eight little-endian bytes, so the result does not depend on host byte order.
uint64_t fnvFeed64(uint64_t hash, uint64_t value) {
  for (int shift = 0; shift < 64; shift += 8) hash = fnvStep(hash, static_cast<unsigned char>((value >> shift) & 0xffu));
  return hash;
}

}  // namespace

const char* dispatchInputName(DispatchInput input) {
  switch (input) {
    case DispatchInput::ROUTING_POLICY: return "ROUTING_POLICY";
    case DispatchInput::NUMERICS_PERMISSION: return "NUMERICS_PERMISSION";
    case DispatchInput::HELPER_CONFIG: return "HELPER_CONFIG";
    case DispatchInput::COMPILE_SCOPE: return "COMPILE_SCOPE";
    case DispatchInput::DEVICE_PROFILE: return "DEVICE_PROFILE";
    case DispatchInput::COUNT_: return "COUNT_";
  }
  return "?";
}

uint64_t dispatchValueHash(const std::string& canonicalText) {
  uint64_t hash = kFnvOffsetBasis;
  for (const char c : canonicalText) hash = fnvStep(hash, static_cast<unsigned char>(c));
  return hash;
}

DispatchEpoch& DispatchEpoch::getInstance() {
  static DispatchEpoch instance;
  return instance;
}

DispatchEpoch::DispatchEpoch() {
  // Every component starts as "?" (not yet reported); each owner replaces its own at initialization. The
  // canonical text of an input therefore always lists every component, in the same order.
  for (int i = 0; i < kInputCount; ++i) {
    const DispatchInput input = static_cast<DispatchInput>(i);
    const int count = componentCount(input);
    for (int c = 0; c < count && c < kMaxComponents; ++c) _componentValue[i][c] = "?";
    std::string text;
    for (int c = 0; c < count && c < kMaxComponents; ++c) {
      text += componentName(input, c);
      text += "=";
      text += std::to_string(_componentValue[i][c].size());
      text += ":";
      text += _componentValue[i][c];
      text += ";";
    }
    _canonicalText[i] = text;
    _inputHash[i].store(dispatchValueHash(text), std::memory_order_relaxed);
  }
  recomputeFingerprintLocked();
}

void DispatchEpoch::recomputeFingerprintLocked() {
  uint64_t hash = kFnvOffsetBasis;
  for (int i = 0; i < kInputCount; ++i) hash = fnvFeed64(hash, _inputHash[i].load(std::memory_order_relaxed));
  _fingerprint.store(hash, std::memory_order_release);
}

void DispatchEpoch::storeInputHashLocked(int index, uint64_t valueHash) {
  if (_inputHash[index].load(std::memory_order_relaxed) == valueHash) return;
  _inputHash[index].store(valueHash, std::memory_order_relaxed);
  recomputeFingerprintLocked();
  _generation.fetch_add(1, std::memory_order_acq_rel);
}

void DispatchEpoch::report(DispatchInput input, uint64_t valueHash) {
  const int index = static_cast<int>(input);
  if (index < 0 || index >= kInputCount) return;
  std::lock_guard<std::mutex> lock(_mutex);
  storeInputHashLocked(index, valueHash);
}

void DispatchEpoch::reportComponent(DispatchInput input, const char* component, const std::string& canonicalValue) {
  const int index = static_cast<int>(input);
  const int count = componentCount(input);
  int slot = -1;
  for (int c = 0; c < count && c < kMaxComponents; ++c) {
    if (std::strcmp(componentName(input, c), component) == 0) {
      slot = c;
      break;
    }
  }
  if (slot < 0) {
    const std::string message = std::string("DispatchEpoch: input ") + dispatchInputName(input) +
                                " declares no component '" + component + "'";
    THROW_EXCEPTION(message.c_str());
  }

  std::lock_guard<std::mutex> lock(_mutex);
  if (_componentValue[index][slot] == canonicalValue) return;
  _componentValue[index][slot] = canonicalValue;
  std::string text;
  for (int c = 0; c < count && c < kMaxComponents; ++c) {
    text += componentName(input, c);
    text += "=";
    text += std::to_string(_componentValue[index][c].size());
    text += ":";
    text += _componentValue[index][c];
    text += ";";
  }
  _canonicalText[index] = text;
  storeInputHashLocked(index, dispatchValueHash(text));
}

uint64_t DispatchEpoch::inputHash(DispatchInput input) const {
  const int index = static_cast<int>(input);
  if (index < 0 || index >= kInputCount) return 0;
  return _inputHash[index].load(std::memory_order_acquire);
}

std::string DispatchEpoch::canonicalText(DispatchInput input) const {
  const int index = static_cast<int>(input);
  if (index < 0 || index >= kInputCount) return std::string();
  std::lock_guard<std::mutex> lock(_mutex);
  return _canonicalText[index];
}

std::string DispatchEpoch::describe() const {
  std::string out;
  for (int i = 0; i < kInputCount; ++i) {
    char hex[17];
    std::snprintf(hex, sizeof(hex), "%016llx",
                  static_cast<unsigned long long>(_inputHash[i].load(std::memory_order_acquire)));
    out += dispatchInputName(static_cast<DispatchInput>(i));
    out += "=";
    out += hex;
    out += ";";
  }
  return out;
}

}  // namespace config
}  // namespace sd
