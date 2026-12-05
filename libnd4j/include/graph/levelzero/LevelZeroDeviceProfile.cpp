/* ******************************************************************************
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/
// measureLevelZeroDevice / levelZeroDeviceProfile (ADR-0160). Compiled only
// under HAVE_LEVELZERO, same gate as LevelZeroReplayHandle.cpp/
// LevelZeroLaneTables.cpp; excluded from Vulkan builds by the same
// _non_vulkan_graph_sources rule (graph/levelzero is never in the Vulkan
// source list).

#include <system/common.h>

#ifdef HAVE_LEVELZERO

#include <graph/levelzero/LevelZeroDeviceProfile.h>

#include <graph/kernelspec/ArtifactIdentity.h>
#include <graph/kernelspec/DeviceClassFacts.h>
#include <graph/kernelspec/DeviceProfileOverride.h>
#include <graph/kernelspec/KernelExprEmitter.h>

#include <algorithm>
#include <cstdio>
#include <vector>

namespace sd {
namespace graph {

namespace {

// "levelzero:<vendorId>:<deviceId>", both PCI-configuration-space ids
// (ze_device_properties_t::vendorId/deviceId, little-endian per the API
// doc), lower-case hex -- the same "<engine>:<vendor>:<device>[:...]"
// shape VulkanDeviceContext.cpp's deviceId construction uses, so a
// profileKey() comparison across engines stays visually consistent. Not a
// product/SKU name: Level Zero has no single queryable "architecture
// family" string the way Hexagon's archVersion or Vulkan's driver name do,
// so this identifies the exact PCI device instead of guessing a family.
std::string levelZeroDeviceId(const ze_device_properties_t& props) {
  char buf[48];
  std::snprintf(buf, sizeof(buf), "levelzero:%08x:%08x", props.vendorId, props.deviceId);
  return std::string(buf);
}

}  // namespace

kernelspec::LevelZeroReportedFacts levelZeroReportedFacts(const ze_device_compute_properties_t& computeProps,
                                                          const ze_device_module_properties_t& moduleProps) {
  kernelspec::LevelZeroReportedFacts facts;
  // ze_device_module_properties_t::fp16flags/fp32flags/fp64flags are each 0
  // (module flag not set) or a combination of ze_device_fp_flag_t; the
  // MODULE_FLAG_FP16/FP64 bits on `flags` gate whether fp16flags/fp64flags
  // are even meaningful (per the struct's own doc comment: "returns 0 (if
  // ...FLAG_FP16 is not set) or a combination of ze_device_fp_flag_t"), so
  // the module-level flag, not a non-zero fp*flags value, is the presence
  // test this reads.
  facts.fp16 = (moduleProps.flags & ZE_DEVICE_MODULE_FLAG_FP16) != 0;
  facts.fp64 = (moduleProps.flags & ZE_DEVICE_MODULE_FLAG_FP64) != 0;
  // DP4A: four-component 8-bit dot product and accumulate -- exactly
  // DeviceCapability::INT8_DOT's "packed 8-bit integer dot product into an
  // int32 accumulator" contract (DeviceProfile.h), not a guess at the
  // mapping.
  facts.int8Dot = (moduleProps.flags & ZE_DEVICE_MODULE_FLAG_DP4A) != 0;
  // MODULE_FLAG_INT64_ATOMICS adds the 64-bit integer atomic widths to the 32-bit ones core to the environment; it
  // says nothing about 64-bit integer arithmetic, which the Kernel environment's Int64 capability holds on every
  // device (applyLevelZeroDeviceFacts).
  facts.int64Atomics = (moduleProps.flags & ZE_DEVICE_MODULE_FLAG_INT64_ATOMICS) != 0;
  // The float environment of each width the device computes in hardware (applyLevelZeroDeviceFacts). fp16flags and
  // fp64flags are meaningful only under their module flag, as the presence test above reads them.
  facts.fp32Denorms = (moduleProps.fp32flags & ZE_DEVICE_FP_FLAG_DENORM) != 0;
  facts.fp32InfNan = (moduleProps.fp32flags & ZE_DEVICE_FP_FLAG_INF_NAN) != 0;
  if (facts.fp16) {
    facts.fp16Denorms = (moduleProps.fp16flags & ZE_DEVICE_FP_FLAG_DENORM) != 0;
    facts.fp16InfNan = (moduleProps.fp16flags & ZE_DEVICE_FP_FLAG_INF_NAN) != 0;
  }
  if (facts.fp64) {
    facts.fp64Denorms = (moduleProps.fp64flags & ZE_DEVICE_FP_FLAG_DENORM) != 0;
    facts.fp64InfNan = (moduleProps.fp64flags & ZE_DEVICE_FP_FLAG_INF_NAN) != 0;
  }
  // The widest subgroup size the device reports: the width a cooperative fold is built for (an attention key tile
  // folds across that many invocations), and the tier floors compare against (levelZeroClassFacts). The first
  // entry is the narrowest on every driver that lists them ascending, so it is not read.
  uint32_t widest = 0;
  const uint32_t reported = std::min<uint32_t>(computeProps.numSubGroupSizes, ZE_SUBGROUPSIZE_COUNT);
  for (uint32_t i = 0; i < reported; ++i) widest = std::max(widest, computeProps.subGroupSizes[i]);
  facts.subgroupSize = static_cast<int>(widest);
  facts.maxWorkgroupSize = static_cast<int>(computeProps.maxTotalGroupSize);
  // Dispatch-grid-X ceiling: DeviceProfile.h's maxGroupCountX doc names this
  // exact field as its Level Zero source, the same way VulkanDeviceContext.cpp's
  // vulkanDeviceProfile wires caps.maxComputeWorkGroupCount[0] into it. 0 (the
  // DeviceProfile default) would otherwise fall back to the SPIR-V SIMT lane's
  // spec-minimum constant (kernelspec::spirvDeviceScheduleLimits) instead of
  // this device's real ceiling.
  facts.maxGroupCountX = static_cast<LongType>(computeProps.maxGroupCountX);
  facts.sharedMemoryBytes = static_cast<LongType>(computeProps.maxSharedLocalMemory);
  return facts;
}

kernelspec::DeviceProfile deviceProfileFromLevelZeroProperties(const ze_device_properties_t& deviceProps,
                                                               const ze_device_compute_properties_t& computeProps,
                                                               const ze_device_module_properties_t& moduleProps) {
  kernelspec::DeviceProfile device_profile;
  // The engine is set first: the storage list applyLevelZeroDeviceFacts derives reads the engine's type
  // legalizations (the lane's FP64_SOFT_EXACT).
  device_profile.engine = kernelspec::kEngineLevelZero;
  device_profile.ordinal = 0;
  device_profile.deviceId = levelZeroDeviceId(deviceProps);
  device_profile.acceleratorName = std::string(deviceProps.name);
  // Every capability the profile states -- the flags' decoding above, the Kernel environment's base capabilities, the
  // storage list, the float environment -- is the ONE fact function a canonical tier is built by too
  // (kernelspec::applyLevelZeroDeviceFacts), so a measured device and the sample of its tier cannot drift apart.
  // bf16, fp8, a matrix unit and a quantized format are claimed by no module flag, so none is invented here.
  kernelspec::applyLevelZeroDeviceFacts(device_profile, levelZeroReportedFacts(computeProps, moduleProps));
  return device_profile;
}

std::string measureLevelZeroDevice(ze_device_handle_t device, kernelspec::DeviceProfile* profile) {
  if (device == nullptr) return "measureLevelZeroDevice: no ze_device_handle_t given";

  ze_device_properties_t deviceProps{};
  deviceProps.stype = ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES;
  ze_result_t result = zeDeviceGetProperties(device, &deviceProps);
  if (result != ZE_RESULT_SUCCESS) {
    char buf[64];
    std::snprintf(buf, sizeof(buf), "zeDeviceGetProperties failed (ze_result_t=0x%x)",
                  static_cast<unsigned>(result));
    return std::string(buf);
  }
  if (deviceProps.type != ZE_DEVICE_TYPE_GPU) {
    // FPGA/NPU/CPU Level Zero devices exist in principle (ze_device_type_t);
    // this producer's shared SPIR-V lane (SpirvExprLane/SpirvSimtPrimitives)
    // targets a GPU-shaped compute grid (workgroups, subgroups). Declining
    // here is a scope statement, not a guess about a non-GPU device's real
    // capabilities.
    return "levelzero device is not ZE_DEVICE_TYPE_GPU (device_type=" +
           std::to_string(static_cast<int>(deviceProps.type)) +
           "); this producer targets GPU-shaped Level Zero devices only";
  }

  ze_device_compute_properties_t computeProps{};
  computeProps.stype = ZE_STRUCTURE_TYPE_DEVICE_COMPUTE_PROPERTIES;
  result = zeDeviceGetComputeProperties(device, &computeProps);
  if (result != ZE_RESULT_SUCCESS) {
    char buf[64];
    std::snprintf(buf, sizeof(buf), "zeDeviceGetComputeProperties failed (ze_result_t=0x%x)",
                  static_cast<unsigned>(result));
    return std::string(buf);
  }

  ze_device_module_properties_t moduleProps{};
  moduleProps.stype = ZE_STRUCTURE_TYPE_DEVICE_MODULE_PROPERTIES;
  result = zeDeviceGetModuleProperties(device, &moduleProps);
  if (result != ZE_RESULT_SUCCESS) {
    char buf[64];
    std::snprintf(buf, sizeof(buf), "zeDeviceGetModuleProperties failed (ze_result_t=0x%x)",
                  static_cast<unsigned>(result));
    return std::string(buf);
  }

  // Every property->DeviceProfile field derivation (deviceId, fp16/fp64/
  // int8Dot/atomics decoding, subgroupSize/maxWorkgroupSize/
  // sharedMemoryBytes) lives in deviceProfileFromLevelZeroProperties, the
  // pure half of this function: no second, hand-duplicated derivation here,
  // and a test calls that pure function directly with a stub property set
  // with no Level Zero driver/device needed.
  *profile = deviceProfileFromLevelZeroProperties(deviceProps, computeProps, moduleProps);
  return "";
}

std::string levelZeroCanonicalProfile(const kernelspec::DeviceProfile& measured, kernelspec::DeviceProfile* profile) {
  // The canonical tiers, ascending (canonicalProfiles' order): per hardware class its flushing tier, then its native
  // tier, which claims every fact the flushing one does plus DENORM. The device lands in the highest tier whose
  // claims its queries report meeting, so a device that preserves subnormals keeps its native tier and one that
  // flushes lands in its class's flushing tier. A tier is a set of lower bounds, never a device identity: a later
  // generation that reports at least a tier's facts classifies into it, and a device that reports less than the
  // lowest tier is not described by any canonical profile.
  const std::vector<kernelspec::DeviceProfile> tiers = kernelspec::artifactExportProfiles(kernelspec::kEngineLevelZero);
  if (tiers.empty()) return measured.deviceId + " has no canonical levelzero device profile: the engine lists none";
  for (size_t i = tiers.size(); i-- > 0;) {
    if (!tiers[i].unmetClaim(measured).empty()) continue;
    *profile = tiers[i];
    return "";
  }
  return measured.deviceId + " does not meet the lowest canonical levelzero tier " + tiers.front().deviceId + ": " +
         tiers.front().unmetClaim(measured);
}

std::string levelZeroDeviceProfile(ze_device_handle_t device, kernelspec::DeviceProfile* profile) {
  kernelspec::DeviceProfile measured;
  const std::string unmeasured = measureLevelZeroDevice(device, &measured);
  if (!unmeasured.empty()) return unmeasured;
  // The device as the lanes must see it under the device-profile override (kernelspec/DeviceProfileOverride.h), BEFORE
  // the tier classification: the device lands in the highest tier whose claims survive the removal (-FP64 on a device
  // with binary64 lands on a tier without it, so the lowering's FP64_SOFT_EXACT runs on real hardware). A removal no
  // tier can absorb is the named refusal below, never a tier that claims what the override took away.
  return levelZeroCanonicalProfile(kernelspec::restrictDeviceProfile(measured), profile);
}

}  // namespace graph
}  // namespace sd

#endif  // HAVE_LEVELZERO
