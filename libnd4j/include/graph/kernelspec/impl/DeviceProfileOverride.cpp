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

// The device-profile override (DeviceProfileOverride.h, ADR-0189).

#include <graph/kernelspec/DeviceClassFacts.h>
#include <graph/kernelspec/DeviceProfileOverride.h>
#include <graph/kernelspec/KernelExprEmitter.h>
#include <system/config/DispatchEpoch.h>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <mutex>
#include <sstream>

namespace sd {
namespace kernelspec {

namespace {

// Every lane engine name (KernelExprEmitter.h). A spec is validated against this fixed vocabulary, not against the
// lanes registered so far: the JVM-start environment variable names an engine before its registrar has run.
const char* const kKnownEngines[] = {kEngineStableHlo, kEngineVulkan,   kEngineTriton,    kEngineMlx,
                                     kEngineOpenVino,  kEngineOneDnnGraph, kEngineNvrtc, kEnginePtx,
                                     kEngineCpuMlir,   kEngineNnapi,    kEngineAcl,       kEngineHexagon,
                                     kEngineLevelZero};

// The engine key of an entry that applies to every engine.
constexpr const char* kAllEngines = "*";

std::string trimAscii(const std::string& value) {
  size_t first = 0;
  size_t last = value.size();
  while (first < last && std::isspace(static_cast<unsigned char>(value[first]))) ++first;
  while (last > first && std::isspace(static_cast<unsigned char>(value[last - 1]))) --last;
  return value.substr(first, last - first);
}

std::string upperAscii(std::string value) {
  for (char& c : value) c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
  return value;
}

std::string lowerAscii(std::string value) {
  for (char& c : value) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  return value;
}

// Raises the rejection of a spec or of a device the override cannot hold on. Never returns.
void rejectOverride(const std::string& message) {
  const std::string full = "device profile override: " + message;
  THROW_EXCEPTION(full.c_str());
}

bool knownEngine(const std::string& engine) {
  for (const char* name : kKnownEngines)
    if (engine == name) return true;
  return false;
}

std::string knownEngineList() {
  std::string list;
  for (const char* name : kKnownEngines) list += (list.empty() ? "" : ", ") + std::string(name);
  return list;
}

bool parseCapability(const std::string& token, DeviceCapability& capability) {
  const std::string wanted = upperAscii(token);
  for (int c = 0; c < kDeviceCapabilityCount; ++c) {
    const auto candidate = static_cast<DeviceCapability>(c);
    if (wanted == deviceCapabilityName(candidate)) {
      capability = candidate;
      return true;
    }
  }
  return false;
}

std::string knownCapabilityList() {
  std::string list;
  for (int c = 0; c < kDeviceCapabilityCount; ++c)
    list += (list.empty() ? "" : ", ") + std::string(deviceCapabilityName(static_cast<DeviceCapability>(c)));
  return list;
}

// The capabilities `profile` has (DeviceProfile::has: the native fact, never a legalization).
DeviceCapabilityMask capabilityMaskOf(const DeviceProfile& profile) {
  DeviceCapabilityMask mask = 0;
  for (int c = 0; c < kDeviceCapabilityCount; ++c) {
    const auto capability = static_cast<DeviceCapability>(c);
    if (profile.has(capability)) mask |= deviceCapabilityBit(capability);
  }
  return mask;
}

// The names in `mask`, in capability order, joined with `separator`; empty for an empty mask.
std::string capabilityNames(DeviceCapabilityMask mask, const char* separator) {
  std::string names;
  for (int c = 0; c < kDeviceCapabilityCount; ++c) {
    const auto capability = static_cast<DeviceCapability>(c);
    if ((mask & deviceCapabilityBit(capability)) == 0) continue;
    if (!names.empty()) names += separator;
    names += deviceCapabilityName(capability);
  }
  return names;
}

// One entry of the spec: what the override says about one engine ("*": every engine).
struct EngineRule {
  std::string engine;                  // a kEngine* name, or kAllEngines
  DeviceCapabilityMask removes = 0;    // the '-CAP' items
  DeviceCapabilityMask asserts = 0;    // the '+CAP' items
  std::vector<std::string> profiles;   // the canonical device ids named, sorted
  DeviceCapabilityMask effective = 0;  // removes, plus what the named profiles remove from the registered devices
};

struct OverrideState {
  std::mutex mutex;
  std::string spec;               // normalized
  std::vector<EngineRule> rules;  // sorted by engine; kAllEngines sorts first
  std::atomic<bool> active{false};
};

OverrideState& overrideState() {
  static OverrideState state;
  return state;
}

EngineRule& ruleFor(std::vector<EngineRule>& rules, const std::string& engine) {
  for (EngineRule& rule : rules)
    if (rule.engine == engine) return rule;
  rules.emplace_back();
  rules.back().engine = engine;
  return rules.back();
}

std::string canonicalProfileList(const std::vector<DeviceProfile>& canonical) {
  std::string list;
  for (const DeviceProfile& profile : canonical) list += (list.empty() ? "" : ", ") + profile.deviceId;
  return list.empty() ? "none" : list;
}

void parseItem(const std::string& engine, const std::string& rawItem, EngineRule& rule) {
  const std::string item = trimAscii(rawItem);
  if (item.empty()) rejectOverride("engine '" + engine + "' has an empty item");
  if (item[0] == '-' || item[0] == '+') {
    const std::string name = trimAscii(item.substr(1));
    DeviceCapability capability = DeviceCapability::FP16;
    if (!parseCapability(name, capability))
      rejectOverride("unknown capability '" + name + "' in '" + item + "' (known: " + knownCapabilityList() + ")");
    (item[0] == '-' ? rule.removes : rule.asserts) |= deviceCapabilityBit(capability);
    return;
  }
  if (engine == kAllEngines)
    rejectOverride("'*' takes capability items only; the canonical profile '" + item + "' belongs to one engine");
  const std::vector<DeviceProfile> canonical = canonicalDeviceProfiles(engine);
  const std::string wanted = lowerAscii(item);
  for (const DeviceProfile& profile : canonical) {
    if (lowerAscii(profile.deviceId) != wanted) continue;
    if (std::find(rule.profiles.begin(), rule.profiles.end(), profile.deviceId) == rule.profiles.end())
      rule.profiles.push_back(profile.deviceId);
    return;
  }
  rejectOverride("engine '" + engine + "' has no canonical device profile named '" + item + "' (known: " +
                 canonicalProfileList(canonical) + ")");
}

// The spec as rules, merged per engine and normalized (sorted, duplicates dropped). Looks at no hardware.
std::vector<EngineRule> parseSpec(const std::string& spec) {
  std::vector<EngineRule> rules;
  const std::string text = trimAscii(spec);
  if (text.empty()) return rules;
  size_t begin = 0;
  while (true) {
    const size_t end = text.find(';', begin);
    const std::string entry =
        trimAscii(text.substr(begin, end == std::string::npos ? std::string::npos : end - begin));
    const size_t equals = entry.find('=');
    if (entry.empty() || equals == std::string::npos)
      rejectOverride("'" + entry + "' is not '<engine>=<item>[,<item>...]'");
    const std::string engine = lowerAscii(trimAscii(entry.substr(0, equals)));
    if (engine != kAllEngines && !knownEngine(engine))
      rejectOverride("unknown engine '" + engine + "' (known: " + knownEngineList() + ", or '*')");
    EngineRule& rule = ruleFor(rules, engine);
    const std::string items = entry.substr(equals + 1);
    size_t itemBegin = 0;
    while (true) {
      const size_t comma = items.find(',', itemBegin);
      parseItem(engine, items.substr(itemBegin, comma == std::string::npos ? std::string::npos : comma - itemBegin),
                rule);
      if (comma == std::string::npos) break;
      itemBegin = comma + 1;
    }
    if (end == std::string::npos) break;
    begin = end + 1;
  }
  std::sort(rules.begin(), rules.end(), [](const EngineRule& a, const EngineRule& b) { return a.engine < b.engine; });
  for (EngineRule& rule : rules) std::sort(rule.profiles.begin(), rule.profiles.end());
  return rules;
}

// "-FP64,-INT64,+STORAGE16,vulkan:mali": the items of one rule in capability order, removals first.
std::string itemsText(const EngineRule& rule) {
  std::string text;
  const auto append = [&text](const std::string& item) {
    if (!text.empty()) text += ',';
    text += item;
  };
  for (int c = 0; c < kDeviceCapabilityCount; ++c) {
    const auto capability = static_cast<DeviceCapability>(c);
    if ((rule.removes & deviceCapabilityBit(capability)) != 0) append(std::string("-") + deviceCapabilityName(capability));
  }
  for (int c = 0; c < kDeviceCapabilityCount; ++c) {
    const auto capability = static_cast<DeviceCapability>(c);
    if ((rule.asserts & deviceCapabilityBit(capability)) != 0) append(std::string("+") + deviceCapabilityName(capability));
  }
  for (const std::string& profile : rule.profiles) append(profile);
  return text;
}

std::string normalizedText(const std::vector<EngineRule>& rules) {
  std::string text;
  for (const EngineRule& rule : rules) {
    if (!text.empty()) text += ';';
    text += rule.engine + "=" + itemsText(rule);
  }
  return text;
}

// The registered hardware an entry applies to: its engine's devices, or every known engine's for '*'.
std::vector<DeviceProfile> hardwareOf(const std::string& engine) {
  if (engine != kAllEngines) return registeredHardwareDeviceProfiles(engine);
  std::vector<DeviceProfile> devices;
  for (const char* name : kKnownEngines) {
    const std::vector<DeviceProfile> engineDevices = registeredHardwareDeviceProfiles(name);
    devices.insert(devices.end(), engineDevices.begin(), engineDevices.end());
  }
  return devices;
}

const DeviceProfile* canonicalNamed(const std::vector<DeviceProfile>& canonical, const std::string& name) {
  for (const DeviceProfile& profile : canonical)
    if (profile.deviceId == name) return &profile;
  return nullptr;
}

// Empty when `rule` can hold on `device`: every capability it asserts is one the device has, and no canonical profile
// it names claims one the device lacks. No capability can be added.
std::string ruleRejects(const EngineRule& rule, const DeviceProfile& device) {
  const DeviceCapabilityMask held = capabilityMaskOf(device);
  const std::string where = "device " + (device.deviceId.empty() ? device.engine : device.deviceId);
  const DeviceCapabilityMask missing = rule.asserts & ~held;
  if (missing != 0)
    return "it asserts " + capabilityNames(missing, ",") + ", which " + where +
           " lacks (no capability can be added)";
  if (rule.profiles.empty()) return "";
  const std::vector<DeviceProfile> canonical = canonicalDeviceProfiles(rule.engine);
  for (const std::string& name : rule.profiles) {
    const DeviceProfile* profile = canonicalNamed(canonical, name);
    if (profile == nullptr) return "the canonical profile '" + name + "' is not one of the engine's samples";
    const DeviceCapabilityMask claimed = capabilityMaskOf(*profile) & ~held;
    if (claimed != 0)
      return "the canonical profile '" + name + "' claims " + capabilityNames(claimed, ",") + ", which " + where +
             " lacks (no capability can be added)";
  }
  return "";
}

// Throws when an assertion or a canonical profile of `rules` cannot be checked against, or does not hold on, the
// registered hardware. A pure removal needs no hardware and always holds.
void checkAgainstHardware(const std::vector<EngineRule>& rules) {
  for (const EngineRule& rule : rules) {
    if (rule.asserts == 0 && rule.profiles.empty()) continue;
    const std::string entry = rule.engine + "=" + itemsText(rule);
    const std::vector<DeviceProfile> devices = hardwareOf(rule.engine);
    if (devices.empty())
      rejectOverride("'" + entry + "' cannot be checked against hardware: no device is registered for " +
                     (rule.engine == kAllEngines ? std::string("any engine") : "engine '" + rule.engine + "'") +
                     " (a '-CAP' item needs none)");
    for (const DeviceProfile& device : devices) {
      const std::string reason = ruleRejects(rule, device);
      if (!reason.empty()) rejectOverride("'" + entry + "': " + reason);
    }
  }
}

// Fills each rule's `effective`: its removals, plus for every canonical profile it names what the profile lacks of each
// registered device's capabilities. The union over the devices is applied to all of them, so each ends as its own
// capabilities intersected with the profile's.
void resolveEffective(std::vector<EngineRule>& rules) {
  for (EngineRule& rule : rules) {
    rule.effective = rule.removes;
    if (rule.profiles.empty()) continue;
    const std::vector<DeviceProfile> canonical = canonicalDeviceProfiles(rule.engine);
    for (const DeviceProfile& device : registeredHardwareDeviceProfiles(rule.engine)) {
      const DeviceCapabilityMask held = capabilityMaskOf(device);
      for (const std::string& name : rule.profiles) {
        const DeviceProfile* profile = canonicalNamed(canonical, name);
        if (profile != nullptr) rule.effective |= held & ~capabilityMaskOf(*profile);
      }
    }
  }
}

// The DispatchEpoch component: the normalized spec and what each rule resolved to, so a device that registers after
// the spec was set (and changes what a canonical profile removes) moves the fingerprint too.
void reportToEpoch(const std::string& spec, const std::vector<EngineRule>& rules) {
  std::ostringstream text;
  if (!spec.empty()) {
    text << spec << '|';
    for (const EngineRule& rule : rules) text << rule.engine << ':' << std::hex << rule.effective << ';';
  }
  config::DispatchEpoch::getInstance().reportComponent(config::DispatchInput::DEVICE_PROFILE, "override", text.str());
}

// The capabilities the override removes from `engine`'s devices: its own rule and the '*' rule.
DeviceCapabilityMask removedMaskOf(const std::string& engine) {
  OverrideState& state = overrideState();
  if (!state.active.load(std::memory_order_acquire)) return 0;
  std::lock_guard<std::mutex> lock(state.mutex);
  DeviceCapabilityMask mask = 0;
  for (const EngineRule& rule : state.rules)
    if (rule.engine == kAllEngines || rule.engine == engine) mask |= rule.effective;
  return mask;
}

// `list` without `excluded`; an empty list ("every type") is first expanded to every element type but `excluded`, so
// the result lists what a device without the capability really holds.
void withoutTypes(std::vector<DataType>& list, const std::vector<DataType>& excluded) {
  if (list.empty()) {
    list = storageTypesWithout(excluded);
    return;
  }
  list.erase(std::remove_if(list.begin(), list.end(),
                            [&excluded](DataType type) {
                              return std::find(excluded.begin(), excluded.end(), type) != excluded.end();
                            }),
             list.end());
}

// The profile of a device that lacks `capability`: the flag cleared, and the types the capability carries taken out of
// the lists. The lists follow the same facts a live device's own profile builder applies (vulkanDeviceProfile,
// spirvStorageTypesOf): a type the engine legalizes is held again through the legalization, never from the list.
void removeCapability(DeviceProfile& profile, DeviceCapability capability) {
  switch (capability) {
    case DeviceCapability::FP16:
      profile.fp16 = false;
      withoutTypes(profile.storageTypes, {DataType::HALF});
      break;
    case DeviceCapability::BF16:
      profile.bf16 = false;
      break;
    case DeviceCapability::FP8:
      profile.fp8 = false;
      withoutTypes(profile.storageTypes, {DataType::FLOAT8, DataType::FLOAT8_E5M2});
      break;
    case DeviceCapability::FP64:
      profile.fp64 = false;
      withoutTypes(profile.storageTypes, {DataType::DOUBLE});
      withoutTypes(profile.computeTypes, {DataType::DOUBLE});
      break;
    case DeviceCapability::INT64:
      profile.int64 = false;
      withoutTypes(profile.storageTypes, {DataType::INT64, DataType::UINT64});
      withoutTypes(profile.computeTypes, {DataType::INT64, DataType::UINT64});
      break;
    case DeviceCapability::INT8:
      profile.int8 = false;
      // Vulkan lowers BOOL/INT8/UINT8 compute via VulkanNarrowIntegerPass when shaderInt8 is absent,
      // so removing INT8 disables the hardware capability without dropping compute admission on Vulkan.
      if (profile.engine != kEngineVulkan) {
        withoutTypes(profile.computeTypes, {DataType::BOOL, DataType::INT8, DataType::UINT8});
      }
      break;
    case DeviceCapability::STORAGE16:
      profile.storage16 = false;
      withoutTypes(profile.storageTypes, {DataType::HALF, DataType::BFLOAT16, DataType::INT16, DataType::UINT16});
      break;
    case DeviceCapability::SUBGROUP:
      profile.subgroups = false;
      profile.subgroupSize = 0;
      break;
    case DeviceCapability::ATOMICS:
      profile.atomics = false;
      break;
    case DeviceCapability::MATRIX_UNIT:
      profile.matrixUnitTypes.clear();
      break;
    case DeviceCapability::STORAGE8:
      profile.storage8 = false;
      withoutTypes(profile.storageTypes, {DataType::BOOL, DataType::INT8, DataType::UINT8, DataType::FLOAT8,
                                          DataType::FLOAT8_E5M2});
      break;
    case DeviceCapability::INT8_DOT:
      profile.int8Dot = false;
      break;
  }
}

}  // namespace

std::string setDeviceProfileOverride(const std::string& spec) {
  std::vector<EngineRule> rules = parseSpec(spec);
  const std::string normalized = normalizedText(rules);
  OverrideState& state = overrideState();
  std::lock_guard<std::mutex> lock(state.mutex);
  // Everything that can throw runs before the state changes, so a rejected spec leaves the previous override in force.
  checkAgainstHardware(rules);
  resolveEffective(rules);
  const std::string previous = state.spec;
  state.rules = rules;
  state.spec = normalized;
  state.active.store(!state.rules.empty(), std::memory_order_release);
  reportToEpoch(state.spec, state.rules);
  return previous;
}

std::string deviceProfileOverrideSpec() {
  OverrideState& state = overrideState();
  std::lock_guard<std::mutex> lock(state.mutex);
  return state.spec;
}

bool deviceProfileOverrideActive() { return overrideState().active.load(std::memory_order_acquire); }

bool deviceProfileOverrideRemoves(const std::string& engine, DeviceCapability capability) {
  return (removedMaskOf(engine) & deviceCapabilityBit(capability)) != 0;
}

std::string deviceProfileOverrideKey(const std::string& engine) {
  return capabilityNames(removedMaskOf(engine), ",");
}

DeviceProfile restrictDeviceProfile(const DeviceProfile& hardware) {
  if (!deviceProfileOverrideActive() || hardware.unrestricted()) return hardware;
  // Only what the device really has can be removed: a removal it already lacks changes nothing, so the profile (and
  // every key built from it) stays the hardware's.
  const DeviceCapabilityMask removed = removedMaskOf(hardware.engine) & capabilityMaskOf(hardware);
  if (removed == 0) return hardware;
  DeviceProfile restricted = hardware;
  for (int c = 0; c < kDeviceCapabilityCount; ++c) {
    const auto capability = static_cast<DeviceCapability>(c);
    if ((removed & deviceCapabilityBit(capability)) != 0) removeCapability(restricted, capability);
  }
  restricted.acceleratorName += " [override " + capabilityNames(removed, ",") + "]";
  return restricted;
}

std::string deviceProfileOverrideRejects(const DeviceProfile& hardware) {
  OverrideState& state = overrideState();
  if (!state.active.load(std::memory_order_acquire)) return "";
  std::lock_guard<std::mutex> lock(state.mutex);
  for (const EngineRule& rule : state.rules) {
    if (rule.engine != kAllEngines && rule.engine != hardware.engine) continue;
    const std::string reason = ruleRejects(rule, hardware);
    if (!reason.empty())
      return "device profile override '" + rule.engine + "=" + itemsText(rule) + "' cannot hold on the device being registered: " + reason;
  }
  return "";
}

void refreshDeviceProfileOverride() {
  OverrideState& state = overrideState();
  if (!state.active.load(std::memory_order_acquire)) return;
  std::lock_guard<std::mutex> lock(state.mutex);
  resolveEffective(state.rules);
  reportToEpoch(state.spec, state.rules);
}

std::string formatDeviceProfileOverrideReport() {
  OverrideState& state = overrideState();
  std::vector<EngineRule> rules;
  {
    std::lock_guard<std::mutex> lock(state.mutex);
    rules = state.rules;
  }
  if (rules.empty()) return "DEVICE_PROFILE_OVERRIDE engine=* requested=none effective=hardware removed=[]\n";

  // The engines the override names, and for a '*' entry every engine that has a device.
  std::vector<std::string> engines;
  bool all = false;
  for (const EngineRule& rule : rules) {
    if (rule.engine == kAllEngines) {
      all = true;
    } else {
      engines.push_back(rule.engine);
    }
  }
  if (all) {
    for (const char* name : kKnownEngines)
      if (!registeredHardwareDeviceProfiles(name).empty()) engines.push_back(name);
  }
  std::sort(engines.begin(), engines.end());
  engines.erase(std::unique(engines.begin(), engines.end()), engines.end());

  std::ostringstream out;
  if (engines.empty()) {
    EngineRule merged;
    for (const EngineRule& rule : rules) {
      merged.removes |= rule.removes;
      merged.asserts |= rule.asserts;
    }
    out << "DEVICE_PROFILE_OVERRIDE engine=* device=none requested=" << itemsText(merged)
        << " effective=none removed=[] reason=no-device-registered\n";
    return out.str();
  }
  for (const std::string& engine : engines) {
    EngineRule merged;
    merged.engine = engine;
    for (const EngineRule& rule : rules) {
      if (rule.engine != kAllEngines && rule.engine != engine) continue;
      merged.removes |= rule.removes;
      merged.asserts |= rule.asserts;
      for (const std::string& profile : rule.profiles) merged.profiles.push_back(profile);
    }
    const std::string requested = itemsText(merged);
    const std::vector<DeviceProfile> devices = registeredHardwareDeviceProfiles(engine);
    if (devices.empty()) {
      out << "DEVICE_PROFILE_OVERRIDE engine=" << engine << " device=none requested=" << requested
          << " effective=none removed=[] reason=no-device-registered\n";
      continue;
    }
    for (const DeviceProfile& hardware : devices) {
      const DeviceCapabilityMask held = capabilityMaskOf(hardware);
      const DeviceCapabilityMask effective = capabilityMaskOf(restrictDeviceProfile(hardware));
      const std::string effectiveNames = capabilityNames(effective, ",");
      out << "DEVICE_PROFILE_OVERRIDE engine=" << engine << " device=" << hardware.deviceId << " requested=" << requested
          << " effective=" << (effectiveNames.empty() ? "none" : effectiveNames) << " removed=["
          << capabilityNames(held & ~effective, ",") << "]\n";
    }
  }
  return out.str();
}

}  // namespace kernelspec
}  // namespace sd
