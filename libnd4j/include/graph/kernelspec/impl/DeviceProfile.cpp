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

#include <array/DataTypeUtils.h>
#include <execution/AffinityManager.h>
#include <graph/kernelspec/DeviceClassFacts.h>
#include <graph/kernelspec/DeviceProfile.h>
#include <graph/kernelspec/DeviceProfileOverride.h>
#include <graph/kernelspec/ElementTypeTable.h>
#include <graph/kernelspec/KernelExprEmitter.h>
#include <graph/kernelspec/KernelTuningRegistry.h>
#include <graph/kernelspec/OneDnnElements.h>
#include <graph/kernelspec/VendorDeviceApis.h>

#include <algorithm>
#include <mutex>
#include <sstream>

#ifdef SD_CUDA
// requestCudaDynamicSharedMemory sets a per-function attribute, which only the
// driver API exposes (cuFuncSetAttribute on the CUfunction a JIT/Triton module load returns).
#include <cuda.h>
#include <cuda_runtime.h>
#endif

namespace sd {
namespace kernelspec {

const char* deviceCapabilityName(DeviceCapability capability) {
  switch (capability) {
    case DeviceCapability::FP16: return "FP16";
    case DeviceCapability::BF16: return "BF16";
    case DeviceCapability::FP8: return "FP8";
    case DeviceCapability::FP64: return "FP64";
    case DeviceCapability::INT64: return "INT64";
    case DeviceCapability::INT8: return "INT8";
    case DeviceCapability::STORAGE16: return "STORAGE16";
    case DeviceCapability::SUBGROUP: return "SUBGROUP";
    case DeviceCapability::ATOMICS: return "ATOMICS";
    case DeviceCapability::MATRIX_UNIT: return "MATRIX_UNIT";
    case DeviceCapability::STORAGE8: return "STORAGE8";
    case DeviceCapability::INT8_DOT: return "INT8_DOT";
  }
  return "UNKNOWN";
}

const char* typeLegalizationName(TypeLegalization legalization) {
  switch (legalization) {
    case TypeLegalization::FP64_SOFT_EXACT: return "FP64_SOFT_EXACT";
    case TypeLegalization::INT64_WORD_PAIR: return "INT64_WORD_PAIR";
    case TypeLegalization::STORAGE8_PACKED: return "STORAGE8_PACKED";
    case TypeLegalization::STORAGE16_PACKED: return "STORAGE16_PACKED";
    case TypeLegalization::FP8_WIDEN_NARROW: return "FP8_WIDEN_NARROW";
    case TypeLegalization::FP16_WIDEN_NARROW: return "FP16_WIDEN_NARROW";
  }
  return "UNKNOWN";
}

namespace {

// The legalizations each engine's lowering declared at its lane's registration (ADR-0184). A
// declaration is a promise that admission == build: every statement the lane admits because of it is
// lowered by the code the lane's registration names, never declined later. Function-local storage, so
// no static-init order across TUs can drop it.
struct EngineTypeLegalizationRegistry {
  std::mutex mutex;
  std::vector<std::pair<std::string, TypeLegalizationMask>> entries;
};

EngineTypeLegalizationRegistry& engineTypeLegalizationRegistry() {
  static EngineTypeLegalizationRegistry registry;
  return registry;
}

}  // namespace

bool registerEngineTypeLegalizations(const std::string& engine, TypeLegalizationMask legalizations) {
  EngineTypeLegalizationRegistry& registry = engineTypeLegalizationRegistry();
  std::lock_guard<std::mutex> lock(registry.mutex);
  for (auto& entry : registry.entries) {
    if (entry.first != engine) continue;
    entry.second |= legalizations;
    return true;
  }
  registry.entries.emplace_back(engine, legalizations);
  return true;
}

TypeLegalizationMask engineTypeLegalizations(const std::string& engine) {
  EngineTypeLegalizationRegistry& registry = engineTypeLegalizationRegistry();
  std::lock_guard<std::mutex> lock(registry.mutex);
  for (const auto& entry : registry.entries)
    if (entry.first == engine) return entry.second;
  return 0;
}

bool typeLegalizationOfCapability(DeviceCapability capability, TypeLegalization& legalization) {
  switch (capability) {
    case DeviceCapability::FP64: legalization = TypeLegalization::FP64_SOFT_EXACT; return true;
    case DeviceCapability::INT64: legalization = TypeLegalization::INT64_WORD_PAIR; return true;
    case DeviceCapability::STORAGE8: legalization = TypeLegalization::STORAGE8_PACKED; return true;
    case DeviceCapability::STORAGE16: legalization = TypeLegalization::STORAGE16_PACKED; return true;
    case DeviceCapability::FP8: legalization = TypeLegalization::FP8_WIDEN_NARROW; return true;
    default: return false;
  }
}

namespace {

bool containsType(const std::vector<DataType>& types, DataType type) {
  return std::find(types.begin(), types.end(), type) != types.end();
}

// Whether `device`'s engine legalizes holding `type` as STORAGE it lacks natively: the type the
// legalization carries as its 64-bit IEEE pattern word (DOUBLE), keeps as word pairs (a 64-bit
// integer) or packs into 32-bit words (an 8- or 16-bit type, FP8 bytes). FP8 needs both its byte
// storage and the FP8 conversions (native or legalized). HALF is carried as its UINT16 code
// (FP16_WIDEN_NARROW), which rides whatever 16-bit integer storage the device holds.
bool legalizedStorage(const DeviceProfile& device, DataType type) {
  switch (type) {
    case DataType::DOUBLE: return device.legalizes(TypeLegalization::FP64_SOFT_EXACT);
    case DataType::HALF: return device.legalizes(TypeLegalization::FP16_WIDEN_NARROW);
    case DataType::INT64:
    case DataType::UINT64: return device.legalizes(TypeLegalization::INT64_WORD_PAIR);
    case DataType::BOOL:
    case DataType::INT8:
    case DataType::UINT8: return device.legalizes(TypeLegalization::STORAGE8_PACKED);
    case DataType::INT16:
    case DataType::UINT16:
    case DataType::BFLOAT16: return device.legalizes(TypeLegalization::STORAGE16_PACKED);
    case DataType::FLOAT8:
    case DataType::FLOAT8_E5M2:
      return device.hasOrLegalizes(DeviceCapability::STORAGE8) && device.hasOrLegalizes(DeviceCapability::FP8) &&
             (device.legalizes(TypeLegalization::STORAGE8_PACKED) || device.legalizes(TypeLegalization::FP8_WIDEN_NARROW));
    default: return false;
  }
}

// Whether `device`'s engine legalizes COMPUTING in `type`: DOUBLE exactly from integer operations
// on its pattern word, a 64-bit integer on word pairs.
bool legalizedCompute(const DeviceProfile& device, DataType type) {
  switch (type) {
    case DataType::DOUBLE: return device.legalizes(TypeLegalization::FP64_SOFT_EXACT);
    case DataType::INT64:
    case DataType::UINT64: return device.legalizes(TypeLegalization::INT64_WORD_PAIR);
    default: return false;
  }
}

void appendTypes(std::ostringstream& key, const char* label, const std::vector<DataType>& types) {
  key << label << "=[";
  for (size_t i = 0; i < types.size(); ++i) key << (i > 0 ? "," : "") << static_cast<int>(types[i]);
  key << "];";
}

}  // namespace

bool DeviceProfile::has(DeviceCapability capability) const {
  switch (capability) {
    case DeviceCapability::FP16: return fp16;
    case DeviceCapability::BF16: return bf16;
    case DeviceCapability::FP8: return fp8;
    case DeviceCapability::FP64: return fp64;
    case DeviceCapability::INT64: return int64;
    case DeviceCapability::INT8: return int8;
    case DeviceCapability::STORAGE16: return storage16;
    case DeviceCapability::SUBGROUP: return subgroups;
    case DeviceCapability::ATOMICS: return atomics;
    case DeviceCapability::MATRIX_UNIT: return unrestricted() || !matrixUnitTypes.empty();
    // Fail closed for a named profile; an unnamed one withholds nothing.
    case DeviceCapability::STORAGE8: return unrestricted() || storage8;
    case DeviceCapability::INT8_DOT: return unrestricted() || int8Dot;
  }
  return false;
}

bool DeviceProfile::legalizes(TypeLegalization legalization) const {
  // An unrestricted profile withholds nothing, so it has nothing to legalize; a device that has the
  // native capability needs no legalization of it.
  if (unrestricted()) return false;
  if ((engineTypeLegalizations(engine) & typeLegalizationBit(legalization)) == 0) return false;
  switch (legalization) {
    // The soft binary64's pattern words are 64-bit integers: the device has them or its engine pairs them.
    case TypeLegalization::FP64_SOFT_EXACT:
      return !has(DeviceCapability::FP64) && (has(DeviceCapability::INT64) || legalizes(TypeLegalization::INT64_WORD_PAIR));
    case TypeLegalization::INT64_WORD_PAIR: return !has(DeviceCapability::INT64);
    case TypeLegalization::STORAGE8_PACKED: return !has(DeviceCapability::STORAGE8);
    case TypeLegalization::STORAGE16_PACKED: return !has(DeviceCapability::STORAGE16);
    case TypeLegalization::FP8_WIDEN_NARROW: return !has(DeviceCapability::FP8);
    // A HALF value is its UINT16 code: the device has no native HALF storage (the list its profile builder
    // derived from the hardware; an empty list holds every type), and holds the 16-bit integer storage the
    // code rides (a native 16-bit integer, or the engine's packed words), so the lowering converts
    // HALF <-> FLOAT32 on the code. The storage list is the one fact for "native HALF" -- a builder's own
    // capability combination (Vulkan: shaderFloat16 && storageBuffer16BitAccess) stays its business.
    case TypeLegalization::FP16_WIDEN_NARROW:
      return !storageTypes.empty() && !containsType(storageTypes, DataType::HALF) && holdsStorage(DataType::UINT16);
  }
  return false;
}

bool DeviceProfile::hasOrLegalizes(DeviceCapability capability) const {
  if (has(capability)) return true;
  TypeLegalization legalization;
  return typeLegalizationOfCapability(capability, legalization) && legalizes(legalization);
}

bool DeviceProfile::holdsStorage(DataType type) const {
  return storageTypes.empty() || containsType(storageTypes, type) || legalizedStorage(*this, type);
}

bool DeviceProfile::computesIn(DataType type) const {
  return computeTypes.empty() || containsType(computeTypes, type) || legalizedCompute(*this, type);
}

std::string DeviceProfile::lacks(DeviceCapabilityMask mask) const {
  for (int c = 0; c < kDeviceCapabilityCount; ++c) {
    const auto capability = static_cast<DeviceCapability>(c);
    if ((mask & deviceCapabilityBit(capability)) == 0 || hasOrLegalizes(capability)) continue;
    return "device " + (deviceId.empty() ? engine : deviceId) + " lacks " + deviceCapabilityName(capability);
  }
  return "";
}

std::string DeviceProfile::unmetClaim(const DeviceProfile& measured) const {
  for (int c = 0; c < kDeviceCapabilityCount; ++c) {
    const auto capability = static_cast<DeviceCapability>(c);
    if (capability == DeviceCapability::MATRIX_UNIT) continue;  // per type below
    if (has(capability) && !measured.has(capability))
      return std::string("the profile claims ") + deviceCapabilityName(capability) + "; the device lacks it";
  }
  for (DataType type : matrixUnitTypes)
    if (!containsType(measured.matrixUnitTypes, type))
      return "the profile claims a matrix unit for " + DataTypeUtils::asString(type) +
             "; the device's matrix unit takes none";
  if (atomics) {
    if (atomicTypes.empty() && !measured.atomicTypes.empty())
      return "the profile claims atomics on every type; the device has them on a subset only";
    for (DataType type : atomicTypes)
      if (!measured.atomicTypes.empty() && !containsType(measured.atomicTypes, type))
        return "the profile claims atomics on " + DataTypeUtils::asString(type) + "; the device lacks them";
  }
  if (fusedWorkingSetBytes > 0 && fusedWorkingSetBytes > measured.fusedWorkingSetBytes)
    return "the profile's fused working set is " + std::to_string(fusedWorkingSetBytes) +
           " B; the device holds " + std::to_string(measured.fusedWorkingSetBytes) + " B";
  // A positive numeric limit is a lower bound the device must meet (0 states none): workgroup memory, the
  // invocations one workgroup may hold, the subgroup width a fold is built for, the dispatch-grid ceiling. A
  // capability tier (Level Zero's) that claims more than the device's queries report is unmet, so a device
  // is classified by what it reports meeting, never by its identity.
  if (subgroupSize > 0 && measured.subgroupSize < subgroupSize)
    return "the profile claims a " + std::to_string(subgroupSize) + "-wide subgroup; the device's widest is " +
           std::to_string(measured.subgroupSize);
  if (maxWorkgroupSize > 0 && measured.maxWorkgroupSize < maxWorkgroupSize)
    return "the profile claims " + std::to_string(maxWorkgroupSize) + " invocations per workgroup; the device allows " +
           std::to_string(measured.maxWorkgroupSize);
  if (sharedMemoryBytes > 0 && measured.sharedMemoryBytes < sharedMemoryBytes)
    return "the profile claims " + std::to_string(sharedMemoryBytes) + " B of workgroup memory; the device holds " +
           std::to_string(measured.sharedMemoryBytes) + " B";
  if (maxGroupCountX > 0 && measured.maxGroupCountX < maxGroupCountX)
    return "the profile claims a dispatch grid of " + std::to_string(maxGroupCountX) +
           " workgroups in X; the device allows " + std::to_string(measured.maxGroupCountX);
  // The float environment is a lower bound too. A fact the profile states as kept is a claim the device must keep:
  // the profile's programs are admitted and compiled for it, so a device that flushes or folds what the profile
  // keeps would compute what native does not.
  const FloatEnvironment& claimed = floatEnvironment;
  const FloatEnvironment& held = measured.floatEnvironment;
  const struct {
    bool claimed;
    bool held;
    const char* fact;
  } floatFacts[] = {
      {claimed.arithmeticPreservesSubnormals, held.arithmeticPreservesSubnormals, "subnormal arithmetic"},
      {claimed.comparisonsPreserveSubnormals, held.comparisonsPreserveSubnormals, "subnormal comparisons"},
      {claimed.conversionsPreserveSubnormals, held.conversionsPreserveSubnormals,
       "subnormal FLOAT32 <-> DOUBLE / FP8 conversions"},
      {claimed.halfConversionsPreserveSubnormals, held.halfConversionsPreserveSubnormals,
       "subnormal HALF <-> FLOAT32 conversions"},
      {claimed.bfloat16ConversionsPreserveSubnormals, held.bfloat16ConversionsPreserveSubnormals,
       "subnormal BFLOAT16 <-> FLOAT32 conversions"},
      {claimed.preservesSignedZero, held.preservesSignedZero, "signed zeros"},
      {claimed.preservesInfNan, held.preservesInfNan, "infinities and NaNs"},
  };
  for (const auto& fact : floatFacts)
    if (fact.claimed && !fact.held)
      return std::string("the profile claims it keeps ") + fact.fact + "; the device does not";
  return "";
}

static bool sameProfileKeyFields_(const DeviceProfile& a, const DeviceProfile& b) {
  if (a.fp16 != b.fp16 || a.bf16 != b.bf16 || a.fp8 != b.fp8 || a.fp64 != b.fp64 ||
      a.int64 != b.int64 || a.int8 != b.int8 || a.storage16 != b.storage16 ||
      a.storage8 != b.storage8 || a.int8Dot != b.int8Dot || a.subgroups != b.subgroups ||
      a.atomics != b.atomics || a.hostMemory != b.hostMemory ||
      a.subgroupSize != b.subgroupSize || a.maxWorkgroupSize != b.maxWorkgroupSize ||
      a.sharedMemoryBytes != b.sharedMemoryBytes ||
      a.fusedWorkingSetBytes != b.fusedWorkingSetBytes ||
      a.registerFileBytes != b.registerFileBytes ||
      a.positionsPerProgram != b.positionsPerProgram ||
      a.mapExtentsFromShapeTable != b.mapExtentsFromShapeTable) {
    return false;
  }
  if (a.floatEnvironment.arithmeticPreservesSubnormals != b.floatEnvironment.arithmeticPreservesSubnormals ||
      a.floatEnvironment.comparisonsPreserveSubnormals != b.floatEnvironment.comparisonsPreserveSubnormals ||
      a.floatEnvironment.conversionsPreserveSubnormals != b.floatEnvironment.conversionsPreserveSubnormals ||
      a.floatEnvironment.halfConversionsPreserveSubnormals != b.floatEnvironment.halfConversionsPreserveSubnormals ||
      a.floatEnvironment.bfloat16ConversionsPreserveSubnormals != b.floatEnvironment.bfloat16ConversionsPreserveSubnormals ||
      a.floatEnvironment.preservesSignedZero != b.floatEnvironment.preservesSignedZero ||
      a.floatEnvironment.preservesInfNan != b.floatEnvironment.preservesInfNan) {
    return false;
  }
  if (a.engine != b.engine || a.deviceId != b.deviceId || a.acceleratorName != b.acceleratorName ||
      a.storageTypes != b.storageTypes || a.computeTypes != b.computeTypes ||
      a.matrixUnitTypes != b.matrixUnitTypes || a.atomicTypes != b.atomicTypes ||
      a.quantizedFormats != b.quantizedFormats || a.apis.size() != b.apis.size()) {
    return false;
  }
  for (size_t i = 0; i < a.apis.size(); ++i) {
    if (a.apis[i].name != b.apis[i].name || a.apis[i].revision != b.apis[i].revision) return false;
  }
  return true;
}

std::string DeviceProfile::profileKey() const {
  // Thread-local 4-entry MRU cache avoids rebuilding the ~500B ostringstream + locale lock
  // on every RowDispatchRange / EmissionIdentity / EmissionProbe call for the active device.
  struct ProfileKeyCacheEntry {
    bool valid = false;
    DeviceProfile profile;
    std::string key;
  };
  static thread_local ProfileKeyCacheEntry tlCache[4];
  static thread_local size_t tlNext = 0;
  for (size_t i = 0; i < 4; ++i) {
    if (tlCache[i].valid && sameProfileKeyFields_(tlCache[i].profile, *this)) {
      return tlCache[i].key;
    }
  }
  // kCapabilityAbi's serialized capability contract (DeviceProfile.h): the
  // members below, in its order. Exporter and runtime read only this text.
  std::ostringstream key;
  key << kCapabilityAbi << ";engine=" << engine << ";device=" << deviceId << ";accel=" << acceleratorName << ";";
  appendTypes(key, "storage", storageTypes);
  appendTypes(key, "compute", computeTypes);
  key << "caps=" << fp16 << bf16 << fp8 << fp64 << int64 << int8 << storage16 << storage8 << int8Dot << subgroups << atomics << hostMemory << ";";
  key << "float=" << floatEnvironment.arithmeticPreservesSubnormals << floatEnvironment.comparisonsPreserveSubnormals
      << floatEnvironment.conversionsPreserveSubnormals << floatEnvironment.halfConversionsPreserveSubnormals
      << floatEnvironment.bfloat16ConversionsPreserveSubnormals << floatEnvironment.preservesSignedZero
      << floatEnvironment.preservesInfNan << ";";
  key << "subgroup=" << subgroupSize << ";workgroup=" << maxWorkgroupSize << ";shared=" << sharedMemoryBytes
      << ";workingSet=" << fusedWorkingSetBytes << ";registers=" << registerFileBytes << ";";
  // Only a profile that sets it (the host CPU Triton target) carries it, so
  // every other device's key is unchanged.
  if (positionsPerProgram > 0) key << "positions=" << positionsPerProgram << ";";
  // Only a profile that sets it (CPU_MLIR's) carries it, so every other device's key keeps its members (capab-v6).
  if (mapExtentsFromShapeTable) key << "mapExtents=1;";
  appendTypes(key, "matrix", matrixUnitTypes);
  appendTypes(key, "atomic", atomicTypes);
  key << "quant=[";
  for (size_t i = 0; i < quantizedFormats.size(); ++i)
    key << (i > 0 ? "," : "") << quantFormatName(quantizedFormats[i]);
  key << "];apis=[";
  for (const auto& api : apis) key << api.name.size() << ':' << api.name << ':' << api.revision << ';';
  key << ']';
  std::string result = key.str();
  ProfileKeyCacheEntry& slot = tlCache[tlNext & 3u];
  ++tlNext;
  slot.valid = true;
  slot.profile = *this;
  slot.key = result;
  return result;
}

RouteVerdict deviceTypeRejection(const DeviceProfile& device, DataType compute, DataType storage,
                                 const char* laneName) {
  const std::string lane = laneName != nullptr ? laneName : "lane";
  // A capability the device lacks natively but its engine's lowering legalizes (DeviceProfile::legalizes,
  // TypeLegalization) is not a decline: the lowering converts (DOUBLE exactly from integer operations, 64-bit
  // integers on word pairs, 8- / 16-bit storage packed into 32-bit words). Only a capability no legalization
  // stands in for declines.
  const auto named = [&](DataType type, const char* role, DeviceCapability capability) -> RouteVerdict {
    if (device.hasOrLegalizes(capability)) return RouteVerdict();
    return RouteVerdict::decline(RouteCause::DEVICE_LIMIT,
                                 lane + " cannot hold " + DataTypeUtils::asString(type) + " " + role + ": " +
                                     device.lacks(deviceCapabilityBit(capability)))
        .withCapability(static_cast<int>(capability));
  };
  // FP64 and INT64 are ARITHMETIC (DeviceProfile.h): they gate what a stage COMPUTES in. Whether the
  // device HOLDS a 64-bit storage type is its storageTypes list (DeviceProfile::holdsStorage), which
  // operandDeviceRejection asks after the walk, so a native-region supply, which the walk takes ahead
  // of any device list, is not refused here. A storage WIDTH's own capability follows below.
  if (compute == DataType::DOUBLE) {
    const RouteVerdict reason = named(compute, "compute", DeviceCapability::FP64);
    if (!reason.empty()) return reason;
  } else if (compute == DataType::INT64 || compute == DataType::UINT64) {
    const RouteVerdict reason = named(compute, "compute", DeviceCapability::INT64);
    if (!reason.empty()) return reason;
  }
  if (elementTypeInfo(storage).storageBits == 8)
    return named(storage, "storage", DeviceCapability::STORAGE8);
  if (elementTypeInfo(storage).storageBits == 16) {
    // A HALF element is read as an f16 value, which no integer packing carries as such: the device's own
    // 16-bit storage holds it, or the engine's lowering carries it as its UINT16 code (FP16_WIDEN_NARROW:
    // widened to FLOAT32 and narrowed back by the central compositions, never a narrower float), which rides
    // the 16-bit integer storage the device holds natively or its engine packs. A legalized HALF needs no
    // STORAGE16 bit of its own: the legalization established that its code's storage is held.
    if (storage == DataType::HALF) {
      if (device.legalizes(TypeLegalization::FP16_WIDEN_NARROW)) return RouteVerdict();
      if (!device.has(DeviceCapability::STORAGE16))
        return RouteVerdict::decline(RouteCause::DEVICE_LIMIT,
                                     lane + " cannot hold HALF storage: device " +
                                         (device.deviceId.empty() ? device.engine : device.deviceId) + " lacks " +
                                         deviceCapabilityName(DeviceCapability::STORAGE16) +
                                         " natively, and it has no FP16_WIDEN_NARROW legalization to carry the f16"
                                         " element as its UINT16 code (its engine registers none, or the device holds"
                                         " no 16-bit integer storage to carry the code)")
            .withCapability(static_cast<int>(DeviceCapability::STORAGE16));
    }
    return named(storage, "storage", DeviceCapability::STORAGE16);
  }
  return "";
}

std::string floatConversionRejection(const DeviceProfile& device, DataType from, DataType to, const char* laneName) {
  if (from == to || !DataTypeUtils::isR(from)) return "";
  const FloatEnvironment& environment = device.floatEnvironment;
  const std::string named = std::string(laneName != nullptr ? laneName : "lane") + " device " +
                            (device.deviceId.empty() ? device.engine : device.deviceId);
  const std::string pair = DataTypeUtils::asString(from) + " -> " + DataTypeUtils::asString(to);
  // A float source's NaN / infinity decides the result of every conversion
  // from it (canonical NaN, saturation to 0 / min / max).
  if (!environment.preservesInfNan)
    return named + " may assume no infinity or NaN, so its " + pair +
           " conversion cannot keep native's result for one";
  if (!DataTypeUtils::isR(to)) return "";
  // The conversion's legs through FLOAT32 (FloatEnvironment's conversion facts).
  for (DataType side : {from, to}) {
    if (environment.conversionLegPreserves(side)) continue;
    return named + " flushes subnormals in its " + DataTypeUtils::asString(side) + " <-> FLOAT32 conversions, so its " +
           pair + " conversion cannot keep a subnormal operand or result native's conversion keeps";
  }
  return "";
}

std::string floatEnvironmentRejection(const DeviceProfile& device, DataType compute, DataType storage,
                                      const char* laneName) {
  if (compute == DataType::UNKNOWN || storage == DataType::UNKNOWN) return "";
  std::string reason = floatConversionRejection(device, storage, compute, laneName);
  if (reason.empty()) reason = floatConversionRejection(device, compute, storage, laneName);
  return reason;
}

std::string floatEnvironmentNumericProperties(const DeviceProfile& device, DataType compute) {
  if (!DataTypeUtils::isR(compute)) return "";
  const FloatEnvironment& environment = device.floatEnvironment;
  std::string properties;
  const auto add = [&properties](const std::string& property) {
    if (!properties.empty()) properties += "; ";
    properties += property;
  };
  if (!environment.arithmeticPreservesSubnormals)
    add("arithmetic flushes subnormals to zero (each operation's operands and result within the smallest " +
        DataTypeUtils::asString(compute) + " normal of native's)");
  if (!environment.preservesSignedZero) add("signed zero may become +0 (results equal native's under IEEE ==)");
  if (!environment.comparisonsPreserveSubnormals) add("comparisons decided on bit patterns (device comparisons flush)");
  return properties;
}

bool activeDeviceComparisonsFlush() {
  const DeviceProfile* device = activeAdmissionDevice();
  // A runtime that may assume no NaN folds an unordered comparison as surely
  // as a flushing one drops a subnormal: both decide on bit patterns.
  return device != nullptr &&
         (!device->floatEnvironment.comparisonsPreserveSubnormals || !device->floatEnvironment.preservesInfNan);
}

bool DeviceProfile::hasApi(const std::string& name, int revision) const {
  if (name.empty() || revision <= 0) return false;
  for (const auto& api : apis) if (api.name == name && api.revision == revision) return true;
  return false;
}

bool DeviceProfile::readsQuantFormat(QuantFormat format) const {
  if (format == QuantFormat::NONE) return true;
  return std::find(quantizedFormats.begin(), quantizedFormats.end(), format) != quantizedFormats.end();
}

// See DeviceProfile.h: the ONE sm -> capability derivation the Triton
// NVIDIA-target case and the NVRTC/PTX jitDeviceProfile both call, so the
// two GPU JIT lanes can never register disagreeing profiles for the same
// device. Thresholds (LLVM NVPTX / NVIDIA architecture whitepapers):
//   fp16   arithmetic: sm_53+ (Tegra X1 half2).
//   bf16   arithmetic: sm_80+ (Ampere).
//   fp8    arithmetic: sm_89+ (Ada / Hopper 4th-gen Tensor Core).
//   matrix-unit HALF:     sm_70+ (Volta 1st-gen Tensor Core).
//   matrix-unit INT8:     sm_75+ (Turing 2nd-gen Tensor Core IMMA).
//   matrix-unit BFLOAT16: sm_80+ (Ampere 3rd-gen Tensor Core).
//   matrix-unit FLOAT8:   sm_89+ (Ada / Hopper 4th-gen Tensor Core).
//   device atomics: FLOAT32/DOUBLE/INT32/INT64/UINT32/UINT64 on every
//   CUDA-capable sm; atomicAdd(half*) from sm_70+ (Volta).
void applyCudaSmCapabilities(int smMajor, int smMinor, DeviceProfile& profile) {
  const int sm = smMajor * 10 + smMinor;
  profile.deviceId = "cuda:sm_" + std::to_string(sm);
  profile.fp16 = sm >= 53;
  profile.bf16 = sm >= 80;
  profile.fp8 = sm >= 89;
  profile.fp64 = true;
  profile.int64 = true;
  profile.int8 = true;
  profile.storage16 = true;
  // 8-bit global loads / stores on every sm; __dp4a (4 x 8-bit dot into
  // int32) from sm_61 (Pascal GP10x).
  profile.storage8 = true;
  profile.int8Dot = sm >= 61;
  profile.subgroups = true;
  profile.atomics = true;
  profile.matrixUnitTypes.clear();
  if (sm >= 70) profile.matrixUnitTypes.push_back(DataType::HALF);
  if (sm >= 75) profile.matrixUnitTypes.push_back(DataType::INT8);
  if (sm >= 80) profile.matrixUnitTypes.push_back(DataType::BFLOAT16);
  if (sm >= 89) profile.matrixUnitTypes.push_back(DataType::FLOAT8);
  profile.atomicTypes = {DataType::FLOAT32, DataType::DOUBLE, DataType::INT32, DataType::INT64,
                         DataType::UINT32, DataType::UINT64};
  if (sm >= 70) profile.atomicTypes.push_back(DataType::HALF);
}

// Triton lowers an int8 tl.dot to IMMA (mma.sync s8) from sm_80; below that it
// has no integer dot path, whatever __dp4a the sm offers a hand-written kernel.
bool tritonCudaInt8Dot(int smMajor, int smMinor) { return smMajor * 10 + smMinor >= 80; }

#ifdef SD_CUDA
void applyCudaSharedMemoryBudget(int ordinal, DeviceProfile& profile) {
  int value = 0;
  cudaError_t status = cudaDeviceGetAttribute(&value, cudaDevAttrMaxSharedMemoryPerBlockOptin, ordinal);
  if (status == cudaSuccess && value > 0) {
    profile.sharedMemoryBytes = value;
    return;
  }
  if (status != cudaSuccess) cudaGetLastError();
  status = cudaDeviceGetAttribute(&value, cudaDevAttrMaxSharedMemoryPerBlock, ordinal);
  if (status == cudaSuccess && value > 0) {
    profile.sharedMemoryBytes = value;
  } else if (status != cudaSuccess) {
    cudaGetLastError();
  }
}

bool requestCudaDynamicSharedMemory(void* cuFunction, LongType requestedBytes, int ordinal, std::string* reason) {
  // CUDA's static per-block default: every launch may use up to this much shared
  // memory without opting in to the device's larger ceiling.
  constexpr LongType kStaticSharedMemoryDefault = 49152;
  if (cuFunction == nullptr || requestedBytes <= kStaticSharedMemoryDefault) return true;

  int maxSharedOptIn = 0;
  cudaError_t optInErr = cudaDeviceGetAttribute(&maxSharedOptIn, cudaDevAttrMaxSharedMemoryPerBlockOptin, ordinal);
  if (optInErr != cudaSuccess || maxSharedOptIn <= 0) {
    cudaGetLastError();
    if (reason != nullptr)
      *reason = "requestCudaDynamicSharedMemory: failed to query the opt-in shared memory ceiling on device " +
                std::to_string(ordinal);
    return false;
  }
  if (requestedBytes > static_cast<LongType>(maxSharedOptIn)) {
    if (reason != nullptr)
      *reason = "requestCudaDynamicSharedMemory: requested " + std::to_string(requestedBytes) +
                " bytes exceeds device " + std::to_string(ordinal) + "'s opt-in ceiling of " +
                std::to_string(maxSharedOptIn) + " bytes";
    return false;
  }

  CUresult attrRes = cuFuncSetAttribute(static_cast<CUfunction>(cuFunction),
                                        CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                                        static_cast<int>(requestedBytes));
  if (attrRes != CUDA_SUCCESS) {
    const char* errStr = nullptr;
    cuGetErrorString(attrRes, &errStr);
    if (reason != nullptr)
      *reason = std::string("requestCudaDynamicSharedMemory: cuFuncSetAttribute(MAX_DYNAMIC_SHARED_SIZE_BYTES=") +
                std::to_string(requestedBytes) + ") failed: " + (errStr != nullptr ? errStr : "unknown");
    return false;
  }
  return true;
}
#else
void applyCudaSharedMemoryBudget(int /*ordinal*/, DeviceProfile& /*profile*/) {}

bool requestCudaDynamicSharedMemory(void* /*cuFunction*/, LongType requestedBytes, int /*ordinal*/,
                                    std::string* reason) {
  // No opt-in mechanism exists outside a CUDA build: anything within the static
  // default is trivially fine, anything above it cannot be granted here.
  constexpr LongType kStaticSharedMemoryDefault = 49152;
  if (requestedBytes <= kStaticSharedMemoryDefault) return true;
  if (reason != nullptr) *reason = "requestCudaDynamicSharedMemory: not a CUDA build";
  return false;
}
#endif  // SD_CUDA

// See DeviceProfile.h: the ONE TPU capability derivation PjrtClientManager's
// live registration and canonicalProfiles' "tpu:v4"/"tpu:v5e" offline
// samples both call. TPU MXU precision is bf16/fp32/half-input matmul with
// no native fp64, subgroup collective or device atomic. These are the device's
// HARDWARE facts: the DOUBLE and FP8 types it lacks are legalized by the lane's
// lowering (the StableHLO lane's registerEngineTypeLegalizations,
// StableHloKernelExprEmitter.cpp: DOUBLE computed exactly by the central
// SoftFloat64 over ui64 pattern words and crossing the program boundary as the
// same 64 bits, FP8 held as its byte and converted by the central
// compositions), so neither declines.
void applyStableHloCapabilities(DeviceProfile& profile) {
  profile.fp64 = false;
  profile.fp16 = true;
  profile.bf16 = true;
  profile.fp8 = false;
  profile.int64 = true;
  profile.int8 = true;
  profile.storage16 = true;
  // INT8 / UINT8 tensors are held (storageTypes below); StableHLO names no
  // packed integer dot this lane emits, and the MXU types below are float.
  profile.storage8 = true;
  profile.int8Dot = false;
  profile.subgroups = false;
  profile.atomics = false;
  profile.storageTypes = {DataType::BOOL, DataType::INT8, DataType::INT16, DataType::INT32, DataType::INT64,
                          DataType::UINT8, DataType::UINT16, DataType::UINT32, DataType::UINT64,
                          DataType::HALF, DataType::FLOAT32, DataType::BFLOAT16};
  profile.computeTypes = profile.storageTypes;
  profile.matrixUnitTypes = {DataType::HALF, DataType::BFLOAT16, DataType::FLOAT32};
  // "stablehlo" names the dialect text StableHloKernelExprEmitter.cpp emits (not a probed SDK
  // revision the way OpenVINO's opset is -- StableHLO's own version is pinned by this build, the
  // same text grammar every other op in that file already emits). Revision 1 identifies the
  // stablehlo.sort region-comparator form stableHloOrderApiMappings (Track B, ORDER/1 TRANSLATE
  // route) emits; bump it only alongside a real grammar/attribute-spelling change. Both the live
  // PjrtClientManager registration and the offline canonicalProfiles samples share this one list.
  profile.apis = {{"stablehlo", 1}};
}

const char* quantFormatName(QuantFormat format) {
  switch (format) {
    case QuantFormat::NONE: return "NONE";
    case QuantFormat::GGML_Q4_0: return "Q4_0";
    case QuantFormat::GGML_Q4_1: return "Q4_1";
    case QuantFormat::GGML_Q5_0: return "Q5_0";
    case QuantFormat::GGML_Q5_1: return "Q5_1";
    case QuantFormat::GGML_Q8_0: return "Q8_0";
    case QuantFormat::GGML_Q8_1: return "Q8_1";
    case QuantFormat::GGML_Q2_K: return "Q2_K";
    case QuantFormat::GGML_Q3_K: return "Q3_K";
    case QuantFormat::GGML_Q4_K: return "Q4_K";
    case QuantFormat::GGML_Q5_K: return "Q5_K";
    case QuantFormat::GGML_Q6_K: return "Q6_K";
    case QuantFormat::GGML_Q8_K: return "Q8_K";
    case QuantFormat::GGML_IQ2_XXS: return "IQ2_XXS";
    case QuantFormat::GGML_IQ2_XS: return "IQ2_XS";
    case QuantFormat::GGML_IQ3_XXS: return "IQ3_XXS";
    case QuantFormat::GGML_IQ1_S: return "IQ1_S";
    case QuantFormat::GGML_IQ4_NL: return "IQ4_NL";
    case QuantFormat::GGML_IQ3_S: return "IQ3_S";
    case QuantFormat::GGML_IQ2_S: return "IQ2_S";
    case QuantFormat::GGML_IQ4_XS: return "IQ4_XS";
    case QuantFormat::GGML_IQ1_M: return "IQ1_M";
    case QuantFormat::GGML_TQ1_0: return "TQ1_0";
    case QuantFormat::GGML_TQ2_0: return "TQ2_0";
    case QuantFormat::AFFINE_ASYMM_U8: return "ASYMM_U8";
    case QuantFormat::AFFINE_SYMM_I8: return "SYMM_I8";
  }
  return "UNKNOWN";
}

QuantFormat quantFormatOfGgml(LongType ggmlQuantType) {
  // GgmlQuantType (helpers/ggml_dequantize.h) is 0 .. GGML_QUANT_TQ2_0 (22).
  constexpr LongType kLastGgml = static_cast<LongType>(QuantFormat::GGML_TQ2_0) - 1;
  if (ggmlQuantType < 0 || ggmlQuantType > kLastGgml) return QuantFormat::NONE;
  return static_cast<QuantFormat>(ggmlQuantType + 1);
}

namespace {

thread_local const DeviceProfile* tlAdmissionDevice = nullptr;

struct DeviceProfileRegistry {
  std::mutex mutex;
  std::vector<DeviceProfile> profiles;
};

DeviceProfileRegistry& deviceProfileRegistry() {
  static DeviceProfileRegistry registry;
  return registry;
}

DeviceProfile cudaSample(const char* arch, int sm) {
  DeviceProfile p;
  // The ONE sm -> capability derivation (DeviceProfile.h's
  // applyCudaSmCapabilities), the same one the live Triton and NVRTC/PTX
  // registration paths call -- this coverage sample no longer keeps its
  // own, previously-narrower copy (it omitted the INT8 matrix-unit type
  // Turing (sm_75)+ actually has).
  applyCudaSmCapabilities(sm / 10, sm % 10, p);
  p.engine = kEngineTriton;
  p.deviceId = std::string("cuda:") + arch;
  p.acceleratorName = std::string("NVIDIA ") + arch;
  p.subgroupSize = 32;
  p.maxWorkgroupSize = 1024;
  p.sharedMemoryBytes = sm >= 86 ? 101376 : (sm >= 80 ? 166912 : 65536);
  return p;
}

// An AMD gfx device as Triton targets it: the ONE architecture fact definition the live HIP device applies
// (applyTritonAmdDeviceFacts, DeviceClassFacts.h), never a second hand-written copy. The workgroup limit is the one
// measured quantity the live device queries; 1024 is every gfx9 / gfx11 part's.
DeviceProfile hipSample(const char* arch) {
  DeviceProfile p;
  p.acceleratorName = std::string("AMD ") + arch;
  p.maxWorkgroupSize = 1024;
  applyTritonAmdDeviceFacts(p, arch);
  return p;
}

// A host CPU: every type, no subgroups or shared memory; `matrixTypes` are
// the types its vector / matrix extension multiplies natively.
DeviceProfile hostSample(const char* id, const char* name, std::vector<DataType> matrixTypes, bool bf16) {
  DeviceProfile p;
  p.deviceId = id;
  p.acceleratorName = name;
  p.bf16 = bf16;
  p.subgroups = false;
  // Byte loads / stores always; no host lane emits a packed int8 dot
  // (VNNI / SDOT) today.
  p.storage8 = true;
  p.int8Dot = false;
  p.matrixUnitTypes = std::move(matrixTypes);
  return p;
}

// A host CPU as `lane` runs on it: the one fact function the registered device applies
// (DeviceClassFacts.h), with the sample's constants for the two ISA facts a registered device
// probes (`isa`).
DeviceProfile hostCpuSample(const char* id, const char* name, HostCpuLane lane, const HostCpuIsa& isa) {
  DeviceProfile p;
  p.deviceId = id;
  p.acceleratorName = name;
  applyHostCpuDeviceFacts(p, lane, isa);
  return p;
}

// An ARM Compute Library device: the one fact function the registered device applies, with the
// sample's constants for the three ISA facts the linked runtime reports (HALF arithmetic and the
// int8 kernels on every sample, BFLOAT16 as `bf16`).
DeviceProfile aclNeonSample(const char* id, const char* name, bool bf16) {
  DeviceProfile p;
  p.deviceId = id;
  p.acceleratorName = name;
  applyAclNeonDeviceFacts(p, AclNeonIsa{true, bf16, true});
  return p;
}

DeviceProfile vulkanSample(const char* id, const char* name, int subgroup, int workgroup, LongType shared,
                           bool fp64, bool int64, std::vector<DataType> atomics) {
  DeviceProfile p;
  p.deviceId = id;
  p.acceleratorName = name;
  p.bf16 = false;
  // FP64 is the hardware binary64 fact (shaderFloat64), the same fact the live builder reports
  // (vulkanDeviceProfile, VulkanDeviceContext.cpp: profile.fp64 = caps.fp64). A sample without it still computes
  // DOUBLE exactly -- the engine's FP64_SOFT_EXACT legalization (VulkanOpLowerings.cpp) stands in, and
  // spirvStorageTypesOf keeps the type in the storage list through hasOrLegalizes -- so the census shows the
  // legalization exactly where the hardware lacks it, and nowhere else.
  p.fp64 = fp64;
  p.int64 = int64;
  // A sample claims neither 8-bit fact; a live device sets both from its
  // queried features (VulkanDeviceContext).
  p.storage8 = false;
  p.int8Dot = false;
  p.subgroupSize = subgroup;
  p.maxWorkgroupSize = workgroup;
  p.sharedMemoryBytes = shared;
  p.atomicTypes = std::move(atomics);
  return p;
}

// The ONE arch -> capability fact table (DeviceProfile.h). Ascending arch.
const HexagonArchCapability kHexagonArchCapabilities[] = {
    {68, /*fp16=*/true}, {69, /*fp16=*/true}, {73, /*fp16=*/true}, {75, /*fp16=*/true}, {79, /*fp16=*/true},
};
constexpr int kHexagonArchCapabilityCount =
    static_cast<int>(sizeof(kHexagonArchCapabilities) / sizeof(kHexagonArchCapabilities[0]));

// The canonical sample devices offline coverage reports each engine
// against. Every engine has at least one; an engine missing here reports
// "no device profile" in the census (coverageDeviceProfiles), never a
// synthesized one.
std::vector<DeviceProfile> canonicalProfiles(const std::string& engine) {
  std::vector<DeviceProfile> profiles;
  if (engine == kEngineTriton) {
    // gfx950 and gfx1250 sweep the widest AMD claims (163840 / 327680 bytes of LDS, f64 atomics, fp8), so every claim
    // the live HIP device can make has a sample that exercises it.
    profiles = {cudaSample("sm_75", 75), cudaSample("sm_86", 86), cudaSample("sm_89", 89), hipSample("gfx90a"),
                hipSample("gfx1100"),          hipSample("gfx950"),     hipSample("gfx1250")};
    // Triton's own int8 dot fact replaces the CUDA derivation's dp4a one.
    profiles[0].int8Dot = tritonCudaInt8Dot(7, 5);
    profiles[1].int8Dot = tritonCudaInt8Dot(8, 6);
    profiles[2].int8Dot = tritonCudaInt8Dot(8, 9);
    // The Intel target ("xpu:", tritonTargetOf): one sample per Level Zero capability tier, built by the ONE fact
    // function the measured Intel device applies (applyTritonIntelDeviceFacts) over the facts the tier guarantees
    // (levelZeroClassFacts), so the census sweeps the Intel emission on every artifact without the device. The tier
    // offers subgroup width 32, which is the width the Intel lowering annotates when offered
    // (TritonIntelDeviceFacts::fromReported). No float atomic is claimed: the extension is not a tier guarantee.
    static const std::string kLevelZeroIdPrefix = "levelzero:";
    for (int tier = 0; tier < kLevelZeroGpuClassCount; ++tier) {
      const auto gpuClass = static_cast<LevelZeroGpuClass>(tier);
      for (int floatTier = 0; floatTier < kLevelZeroFloatTierCount; ++floatTier) {
        const auto floats = static_cast<LevelZeroFloatTier>(floatTier);
        const std::string tierId = levelZeroClassDeviceId(gpuClass, floats);
        const LevelZeroReportedFacts reported = levelZeroClassFacts(gpuClass, floats);
        DeviceProfile p;
        p.deviceId = "xpu:" + (tierId.compare(0, kLevelZeroIdPrefix.size(), kLevelZeroIdPrefix) == 0
                                   ? tierId.substr(kLevelZeroIdPrefix.size())
                                   : tierId);
        p.acceleratorName = std::string(levelZeroClassName(gpuClass, floats)) + " through Triton";
        applyTritonIntelDeviceFacts(p, reported, LevelZeroFloatAtomics{}, reported.subgroupSize);
        profiles.push_back(p);
      }
    }
  } else if (engine == kEngineNvrtc || engine == kEnginePtx) {
    profiles = {cudaSample("sm_75", 75), cudaSample("sm_80", 80), cudaSample("sm_86", 86), cudaSample("sm_89", 89),
                cudaSample("sm_90", 90)};
  } else if (engine == kEngineVulkan) {
    // The hardware facts each class of part reports: desktop GPUs carry shaderFloat64 and shaderInt64; the
    // mobile and portability-subset parts (Arm Mali, Qualcomm Adreno, Metal through MoltenVK) carry neither.
    profiles = {vulkanSample("vulkan:desktop", "Vulkan desktop GPU", 32, 1024, 49152, /*fp64=*/true, /*int64=*/true,
                             {DataType::FLOAT32, DataType::INT32, DataType::UINT32, DataType::INT64, DataType::UINT64}),
                vulkanSample("vulkan:mali", "Arm Mali (Vulkan)", 16, 512, 32768, /*fp64=*/false, /*int64=*/false,
                             {DataType::INT32, DataType::UINT32}),
                vulkanSample("vulkan:adreno", "Qualcomm Adreno (Vulkan)", 64, 1024, 32768, /*fp64=*/false,
                             /*int64=*/false, {DataType::INT32, DataType::UINT32}),
                // Apple Silicon through MoltenVK: a VK_KHR_portability_subset
                // implementation (VulkanDeviceContext.cpp's caps_.portabilitySubset).
                // Metal has no 64-bit float or integer ALU: fp64 and int64 are false like the
                // other mobile-class samples, and DOUBLE runs in the exact soft binary64
                // (the engine's FP64_SOFT_EXACT legalization). The Metal simdgroup width is 32 (vs Mali's 16 and
                // Adreno's 64) and the per-threadgroup memory budget matches the same
                // mobile-class 32 KiB the other two claim.
                vulkanSample("vulkan:moltenvk", "Apple Silicon (MoltenVK)", 32, 1024, 32768, /*fp64=*/false,
                             /*int64=*/false, {DataType::INT32, DataType::UINT32})};
    // A Vulkan 1.3 desktop device: shaderIntegerDotProduct is a required 1.3
    // feature, and every desktop vendor exposes storageBuffer8BitAccess. The
    // mobile samples claim neither.
    profiles[0].storage8 = true;
    profiles[0].int8Dot = true;
    // The storage list follows the same facts as a live Vulkan device's (vulkanDeviceProfile,
    // VulkanDeviceContext.cpp): DOUBLE where the device computes it exactly -- hardware fp64, or the
    // FP64_SOFT_EXACT legalization through hasOrLegalizes -- and INT64/UINT64 everywhere -- natively
    // with int64, as exact (low, high) 32-bit word pairs without it (TypeLegalization::INT64_WORD_PAIR,
    // the engine's own legalization). The mobile samples' fp64 = false, int64 = false and
    // storage8 = false stay the hardware facts; the engine's table (engineTypeLegalizations) names what
    // the lowering does for them. The engine is set first because the legalization is the engine's.
    for (DeviceProfile& p : profiles) {
      p.engine = engine;
      p.storageTypes = spirvStorageTypesOf(p);
    }
  } else if (engine == kEngineNnapi) {
    // Both samples apply the one fact function the registered device applies
    // (applyNnapiDeviceFacts, DeviceClassFacts.h); the Edge TPU is the device the Q4_K
    // CONV_2D path targets.
    DeviceProfile edgeTpu;
    edgeTpu.deviceId = "nnapi:google-edgetpu";
    edgeTpu.acceleratorName = "Google Edge TPU";
    applyNnapiDeviceFacts(edgeTpu, true);
    DeviceProfile gpu;
    gpu.deviceId = "nnapi:gpu";
    gpu.acceleratorName = "NNAPI GPU";
    applyNnapiDeviceFacts(gpu, false);
    // Neither sample states an NNAPI feature level, so neither lists
    // "android.nnapi": the registered device lists it only from the level its
    // device enumerates (nnapiDeviceApis, VendorDeviceApis.h), and a sample
    // does not invent that level.
    profiles = {edgeTpu, gpu};
  } else if (engine == kEngineCpuMlir) {
    // The registered host device applies the same fact function (CpuIRBuilder::hostDeviceProfile);
    // the lane has no matrix unit, whatever the ISA's vector extension multiplies.
    const HostCpuLane lane = HostCpuLane::CPU_MLIR;
    profiles = {hostCpuSample("cpu:x86-64-avx2", "x86-64 AVX2", lane, HostCpuIsa{true, false}),
                hostCpuSample("cpu:x86-64-avx512", "x86-64 AVX-512", lane, HostCpuIsa{true, true}),
                hostCpuSample("cpu:aarch64-neon", "AArch64 NEON", lane, HostCpuIsa{true, false}),
                hostCpuSample("cpu:aarch64-sve", "AArch64 SVE", lane, HostCpuIsa{true, true})};
  } else if (engine == kEngineAcl) {
    DeviceProfile neon = aclNeonSample("acl:neon", "Arm Compute Library NEON", false);
    DeviceProfile neonSve2 = aclNeonSample("acl:neon-sve2", "Arm Compute Library NEON+SVE2", true);
    // The registered ACL device lists its APIs from the runtime it links
    // (buildAclDeviceProfile, AclGraphBackend.cpp); the samples list what that
    // function answers for the release the lane targets, so a mapped call
    // resolves on a sample exactly where it does on a v25.04 device.
    neon.apis = aclDeviceApis(kAclTargetRuntime.major, kAclTargetRuntime.minor);
    neonSve2.apis = aclDeviceApis(kAclTargetRuntime.major, kAclTargetRuntime.minor);
    profiles = {neon, neonSve2};
  } else if (engine == kEngineOneDnnGraph) {
    // The registered device (buildOneDnnGraphDeviceProfile, OneDnnGraphBackend.cpp) applies the
    // same fact function, which also carries its storage / compute type sets: the SDK-free
    // oneDnnGraphStorageTypes() (OneDnnElements.h), so this canonicalProfiles() runs without
    // libnd4j's oneDNN backend compiled in.

    // The sample host: AVX512_CORE without AVX512_CORE_FP16 (and without AVX2_VNNI_2), so
    // oneDnnIsaComputes(type, DATA_TYPE) admits BFLOAT16, not HALF.
    constexpr HostCpuIsa kOneDnnSampleIsa = {/*fp16=*/false, /*bf16=*/true};
    DeviceProfile cpu =
        hostCpuSample("onednn:x86-cpu", "oneDNN Graph x86 CPU", HostCpuLane::ONEDNN_GRAPH, kOneDnnSampleIsa);
    // The registered device lists the same APIs (oneDnnGraphDeviceApis,
    // VendorDeviceApis.h), so a mapped call resolves on this sample where it
    // resolves on that device.
    cpu.apis = oneDnnGraphDeviceApis();
    profiles = {cpu};
  } else if (engine == kEngineOpenVino) {
    // The CPU sample applies the fact function the registered CPU device applies
    // (buildOpenVinoCpuDeviceProfile, OpenVinoGraphBackend.cpp), claiming HALF and BFLOAT16
    // arithmetic where that device probes the machine for each.
    DeviceProfile cpu =
        hostCpuSample("openvino:CPU", "OpenVINO CPU", HostCpuLane::OPENVINO, HostCpuIsa{true, true});
    DeviceProfile gpu = hostSample("openvino:GPU", "OpenVINO GPU", {DataType::HALF, DataType::FLOAT32}, false);
    gpu.fp64 = false;
    // The sample's own flags say its plugin has no FP64 (the NPU: no INT64 either) arithmetic; its
    // storage list withholds the same types, which holdsStorage reads after the walk.
    gpu.storageTypes = storageTypesWithout({DataType::DOUBLE});
    DeviceProfile npu = hostSample("openvino:NPU", "OpenVINO NPU", {DataType::HALF, DataType::INT8}, false);
    npu.fp64 = false;
    npu.int64 = false;
    npu.computeTypes = {DataType::HALF, DataType::FLOAT32, DataType::INT8, DataType::INT32};
    npu.storageTypes = storageTypesWithout({DataType::DOUBLE, DataType::INT64, DataType::UINT64});
    // The registered device enumerates the linked SDK's opsets at run time
    // (openVinoAvailableApis); these samples are built where no OpenVINO is
    // linked and list the opsets of the pinned release (openVinoPinnedDeviceApis,
    // VendorDeviceApis.h). The list is the SDK's, not the device's, so every
    // sample carries it.
    cpu.apis = openVinoPinnedDeviceApis();
    gpu.apis = openVinoPinnedDeviceApis();
    npu.apis = openVinoPinnedDeviceApis();
    profiles = {cpu, gpu, npu};
  } else if (engine == kEngineMlx) {
    // Each sample applies the fact function the registered MLX device of its backend applies
    // (applyMlxDeviceFacts, DeviceClassFacts.h; buildMlxDeviceProfile, MlxGraphBackend.cpp): the
    // Metal path's facts, including its float environment, MLX's CUDA backend's, and the CPU backend's.
    // Every backend MLX ships is sampled, so the census states the lane's admission on each of them from
    // any artifact, as Triton's samples state its CUDA and HIP admission.
    DeviceProfile apple;
    apple.deviceId = "mlx:apple-m";
    apple.acceleratorName = "Apple M-series (MLX)";
    applyMlxDeviceFacts(apple, MlxBackendKind::METAL);
    DeviceProfile cuda;
    cuda.deviceId = "mlx:cuda";
    cuda.acceleratorName = "MLX (CUDA backend)";
    applyMlxDeviceFacts(cuda, MlxBackendKind::CUDA);
    DeviceProfile cpu;
    cpu.deviceId = "mlx:cpu";
    cpu.acceleratorName = "MLX (CPU backend)";
    applyMlxDeviceFacts(cpu, MlxBackendKind::CPU);
    // The registered MLX device lists the same API (mlxDeviceApis, VendorDeviceApis.h).
    apple.apis = mlxDeviceApis();
    cuda.apis = mlxDeviceApis();
    cpu.apis = mlxDeviceApis();
    profiles = {apple, cuda, cpu};
  } else if (engine == kEngineStableHlo) {
    // Both samples call the ONE TPU capability derivation PjrtClientManager's
    // live registration uses (DeviceProfile.h's applyStableHloCapabilities).
    // PJRT names no per-generation precision/MXU-type fact (its kind string
    // and attribute list identify the chip, not its precision list), so the
    // live path applies the identical capability set to every enumerated TPU
    // device, with no per-generation branching -- these two samples
    // previously claimed narrower, DIFFERENT per-version matrix-unit/
    // compute-type sets (v4 missing HALF, v5e missing FLOAT32/HALF but
    // claiming INT8) that the live code has never actually produced. If a
    // per-generation fact source appears, the live registration and these
    // samples must switch to it together.
    DeviceProfile v4;
    v4.deviceId = "tpu:v4";
    v4.acceleratorName = "Google TPU v4";
    applyStableHloCapabilities(v4);
    DeviceProfile v5e;
    v5e.deviceId = "tpu:v5e";
    v5e.acceleratorName = "Google TPU v5e";
    applyStableHloCapabilities(v5e);
    profiles = {v4, v5e};
  } else if (engine == kEngineHexagon) {
    // One sample per HVX architecture ("hexagon:v<arch>", the id HexagonGraphBackend
    // measures), every member derived from the ONE fact table above; the
    // measured-device path in HexagonGraphBackend::measureHexagonDevice names
    // these same entries. No sample claims a matrix unit: no public Qualcomm
    // table lists HMX operand types. One fused kernel's working set lives in
    // TCM: HexagonGraphBackend::TCM_CAPACITY, the backend's bound when the
    // runtime reports no capacity.
    for (const HexagonArchCapability& capability : kHexagonArchCapabilities) {
      const int arch = capability.archVersion;
      const std::string id = "hexagon:v" + std::to_string(arch);
      const std::string name = "Qualcomm Hexagon v" + std::to_string(arch) + " HVX";
      DeviceProfile p = hostSample(id.c_str(), name.c_str(), {}, capability.bf16Of(arch));
      p.fp16 = capability.fp16;
      p.fp8 = capability.fp8Of(arch);
      p.fp64 = true;
      p.int64 = true;
      p.int8 = true;
      p.storage16 = true;
      p.atomics = true;
      p.atomicTypes = {DataType::INT32, DataType::UINT32, DataType::INT64, DataType::UINT64};
      p.fusedWorkingSetBytes = 256 * 1024;
      profiles.push_back(p);
    }
  } else if (engine == kEngineLevelZero) {
    // One sample per Intel GPU capability tier (DeviceClassFacts.h's LevelZeroGpuClass), ascending: each is the ONE
    // fact function a measured device applies (applyLevelZeroDeviceFacts, graph/levelzero/LevelZeroDeviceProfile.cpp)
    // over the facts the tier guarantees (levelZeroClassFacts), so a sample and a live device are built by one
    // definition. A live device is classified into the highest tier whose claims it reports meeting (unmetClaim),
    // never by its PCI identity, and fp64 is the HARDWARE fact: the tiers without it compute DOUBLE exactly through
    // the lane's FP64_SOFT_EXACT legalization. The engine is set first because the storage list is
    // legalization-aware, and the legalization is the engine's. Each class lists its flushing tier before its native
    // one (LevelZeroFloatTier): the flushing tier claims less, so a device that preserves subnormals lands in the
    // native tier, and one that flushes on any width lands in the flushing tier of its class instead of being refused.
    // Its kernels run the shared subnormal legalizations (ADR-0191 phase 7).
    for (int tier = 0; tier < kLevelZeroGpuClassCount; ++tier) {
      const auto gpuClass = static_cast<LevelZeroGpuClass>(tier);
      for (int floatTier = 0; floatTier < kLevelZeroFloatTierCount; ++floatTier) {
        const auto floats = static_cast<LevelZeroFloatTier>(floatTier);
        DeviceProfile p;
        p.engine = engine;
        p.deviceId = levelZeroClassDeviceId(gpuClass, floats);
        p.acceleratorName = levelZeroClassName(gpuClass, floats);
        applyLevelZeroDeviceFacts(p, levelZeroClassFacts(gpuClass, floats));
        profiles.push_back(p);
      }
    }
  }
  for (DeviceProfile& p : profiles) p.engine = engine;
  return profiles;
}

}  // namespace

const DeviceProfile* activeAdmissionDevice() { return tlAdmissionDevice; }

const HexagonArchCapability* hexagonArchCapability(int archVersion) {
  for (const HexagonArchCapability& capability : kHexagonArchCapabilities)
    if (capability.archVersion == archVersion) return &capability;
  return nullptr;
}

int nearestCanonicalHexagonArch(int archVersion) {
  const HexagonArchCapability* nearest = nullptr;
  for (const HexagonArchCapability& capability : kHexagonArchCapabilities)
    if (capability.archVersion <= archVersion &&
        (nearest == nullptr || capability.archVersion > nearest->archVersion))
      nearest = &capability;
  return nearest == nullptr ? 0 : nearest->archVersion;
}

AdmissionDeviceScope::AdmissionDeviceScope(const DeviceProfile& device) : previous_(tlAdmissionDevice) {
  tlAdmissionDevice = &device;
}

AdmissionDeviceScope::~AdmissionDeviceScope() { tlAdmissionDevice = previous_; }

std::string admissionDeviceLacks(DeviceCapabilityMask mask) {
  const DeviceProfile* device = activeAdmissionDevice();
  if (device == nullptr || mask == 0) return "";
  return device->lacks(mask);
}

int admissionDeviceLacksCapability(DeviceCapabilityMask mask) {
  const DeviceProfile* device = activeAdmissionDevice();
  if (device == nullptr || mask == 0) return -1;
  // The same scan DeviceProfile::lacks runs: the first capability of `mask`
  // the device neither has nor legalizes is the one its text names.
  for (int c = 0; c < kDeviceCapabilityCount; ++c) {
    const auto capability = static_cast<DeviceCapability>(c);
    if ((mask & deviceCapabilityBit(capability)) == 0 || device->hasOrLegalizes(capability)) continue;
    return c;
  }
  return -1;
}

bool registerDeviceProfile(const std::string& engine, const DeviceProfile& profile) {
  DeviceProfile entry = profile;
  entry.engine = engine;
  if (entry.ordinal < 0) {
    const std::string message = "registerDeviceProfile: " + engine + " profile " + entry.deviceId +
                                " names no device ordinal; admission finds a slot's device by ordinal";
    THROW_EXCEPTION(message.c_str());
  }
  // A device-profile override that asserts a capability this device lacks, or names a canonical profile that claims
  // one, cannot hold on it: it is rejected here, before the device is stored (DeviceProfileOverride.h).
  const std::string overrideRejects = deviceProfileOverrideRejects(entry);
  if (!overrideRejects.empty()) THROW_EXCEPTION(overrideRejects.c_str());
  {
    DeviceProfileRegistry& registry = deviceProfileRegistry();
    std::lock_guard<std::mutex> lock(registry.mutex);
    // One profile per (engine, ordinal): a re-enumeration replaces the device's
    // previous description rather than adding a second one.
    bool replaced = false;
    for (DeviceProfile& existing : registry.profiles) {
      if (existing.engine != engine || existing.ordinal != entry.ordinal) continue;
      existing = entry;
      replaced = true;
      break;
    }
    if (!replaced) registry.profiles.push_back(entry);
  }
  // The canonical profiles an override names resolve against the registered devices, so a new device changes what
  // they remove. Never taken while the registry lock is held (the override takes it itself).
  refreshDeviceProfileOverride();
  return true;
}

std::vector<DeviceProfile> registeredHardwareDeviceProfiles(const std::string& engine) {
  DeviceProfileRegistry& registry = deviceProfileRegistry();
  std::lock_guard<std::mutex> lock(registry.mutex);
  std::vector<DeviceProfile> result;
  for (const DeviceProfile& profile : registry.profiles)
    if (profile.engine == engine) result.push_back(profile);
  return result;
}

std::vector<DeviceProfile> canonicalDeviceProfiles(const std::string& engine) { return canonicalProfiles(engine); }

namespace {

DeviceProfile applyKernelTuningsToDeviceProfile(DeviceProfile profile) {
  if (!hasActiveKernelTunings() || profile.unrestricted()) return profile;
  KernelTuningQuery q;
  q.backend = profile.engine;
  q.deviceName = !profile.acceleratorName.empty() ? profile.acceleratorName : profile.deviceId;
  q.deviceId = profile.deviceId;
  q.subgroupSize = profile.subgroupSize;
  const ResolvedKernelTuning resolved = resolveKernelTuning(q);
  if (!resolved.matched) return profile;
  const auto& cfg = resolved.config;
  if (cfg.maxWorkgroupSize > 0) {
    const int capped = static_cast<int>(cfg.maxWorkgroupSize);
    profile.maxWorkgroupSize =
        profile.maxWorkgroupSize > 0 ? std::min(profile.maxWorkgroupSize, capped) : capped;
  }
  if (cfg.preferredWorkgroupSize > 0 && profile.engine == "vulkan") {
    const int capped = static_cast<int>(cfg.preferredWorkgroupSize);
    profile.maxWorkgroupSize =
        profile.maxWorkgroupSize > 0 ? std::min(profile.maxWorkgroupSize, capped) : capped;
  }
  if (cfg.positionsPerProgram > 0) {
    profile.positionsPerProgram = static_cast<LongType>(cfg.positionsPerProgram);
  }
  if (cfg.maxFusedOps > 0) {
    profile.maxFusedOps =
        profile.maxFusedOps > 0 ? std::min(profile.maxFusedOps, cfg.maxFusedOps) : cfg.maxFusedOps;
  }
  return profile;
}

}  // namespace

std::vector<DeviceProfile> registeredDeviceProfiles(const std::string& engine) {
  // The registry holds what the hardware is; every consumer (admission, a lane's slot device, the coverage census)
  // reads it here, through the device-profile override, so the one place that restricts a profile is the one place
  // that reads the registry (DeviceProfileOverride.h).
  std::vector<DeviceProfile> result = registeredHardwareDeviceProfiles(engine);
  for (DeviceProfile& profile : result) profile = applyKernelTuningsToDeviceProfile(restrictDeviceProfile(profile));
  return result;
}

std::string findDeviceProfile(const std::string& engine, int ordinal, DeviceProfile& out) {
  const int device = ordinal >= 0 ? ordinal : AffinityManager::currentDeviceId();
  bool found = false;
  DeviceProfile matched;
  {
    DeviceProfileRegistry& registry = deviceProfileRegistry();
    std::lock_guard<std::mutex> lock(registry.mutex);
    for (const DeviceProfile& profile : registry.profiles) {
      if (profile.engine == engine && profile.ordinal == device) {
        matched = profile;
        found = true;
        break;
      }
    }
  }
  if (found) {
    out = applyKernelTuningsToDeviceProfile(restrictDeviceProfile(matched));
    return "";
  }
  return "no DeviceProfile registered for " + engine + " device " + std::to_string(device);
}

std::vector<DeviceProfile> coverageDeviceProfiles(const std::string& engine) {
  std::vector<DeviceProfile> profiles = canonicalProfiles(engine);
  for (const DeviceProfile& registered : registeredDeviceProfiles(engine)) {
    const std::string key = registered.profileKey();
    bool known = false;
    for (const DeviceProfile& p : profiles) known = known || p.profileKey() == key;
    if (!known) profiles.push_back(registered);
  }
  return profiles;
}

}  // namespace kernelspec
}  // namespace sd
