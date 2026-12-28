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

#include <config.h>
#include <system/common.h>

#if defined(HAVE_VULKAN) && HAVE_VULKAN

// VK_KHR_portability_subset (the MoltenVK / non-conformant-ICD device
// extension this TU enables below) is gated behind this macro in the
// upstream Vulkan-Headers even though it is a registered KHR extension, so
// it must be defined before the first <vulkan/vulkan.h> this translation
// unit reaches (VulkanDeviceContext.h's own include, immediately below).
#ifndef VK_ENABLE_BETA_EXTENSIONS
#define VK_ENABLE_BETA_EXTENSIONS 1
#endif

#include <graph/vulkan/VulkanDeviceContext.h>
#include <graph/kernelspec/KernelExprEmitter.h>
#include <graph/vulkan/VulkanMemoryPool.h>
#include <graph/vulkan/VulkanSpirvDiskCache.h>
#include <graph/vulkan/VulkanPipelineCache.h>
#include <graph/DspDiagnostics.h>
#include <graph/DspHashUtils.h>
#include <system/config/VulkanConfig.h>
#include <helpers/logger.h>

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <limits>
#include <sstream>
#include <vector>

namespace sd {
namespace graph {

// ── Static registry ────────────────────────────────────────────────────────

std::mutex VulkanDeviceContext::contextsMtx_;
std::vector<std::unique_ptr<VulkanDeviceContext>> VulkanDeviceContext::contexts_;
std::atomic<uint64_t> VulkanDeviceContext::generation_{0};
std::atomic<bool> VulkanDeviceContext::suspended_{false};

namespace {
constexpr int kMaxTrackedIdleDevices = 64;
std::atomic<uint64_t> g_lastIdleQueueOrder[kMaxTrackedIdleDevices]{};
std::atomic<bool> g_deferredPendingByDevice[kMaxTrackedIdleDevices]{};

struct DeferredFlushStamp {
  std::atomic<uint64_t> seq{0};
  uint64_t subValue = 0;
  uint64_t queueOrder = 0;
};
DeferredFlushStamp g_lastDeferredFlush[kMaxTrackedIdleDevices]{};

inline void resetTrackedIdleQueueOrder(int deviceId) {
  if (deviceId >= 0 && deviceId < kMaxTrackedIdleDevices) {
    g_lastIdleQueueOrder[deviceId].store(0, std::memory_order_release);
    g_deferredPendingByDevice[deviceId].store(false, std::memory_order_release);
    auto& st = g_lastDeferredFlush[deviceId];
    const uint64_t s = st.seq.load(std::memory_order_relaxed);
    st.seq.store(s + 1ULL, std::memory_order_release);
    st.subValue = 0;
    st.queueOrder = 0;
    st.seq.store(s + 2ULL, std::memory_order_release);
  }
}

// Called while holding computeQueueMtx_ right after a deferred batch vkQueueSubmit succeeds.
inline void recordDeferredFlushStamp(int deviceId, uint64_t subValue, uint64_t queueOrder) {
  if (deviceId < 0 || deviceId >= kMaxTrackedIdleDevices || subValue == 0) return;
  auto& st = g_lastDeferredFlush[deviceId];
  const uint64_t s = st.seq.load(std::memory_order_relaxed);
  st.seq.store(s + 1ULL, std::memory_order_release);
  st.subValue = subValue;
  st.queueOrder = queueOrder;
  st.seq.store(s + 2ULL, std::memory_order_release);
}

inline void advanceTrackedIdleQueueOrder(int deviceId, uint64_t completedOrder) {
  if (deviceId < 0 || deviceId >= kMaxTrackedIdleDevices || completedOrder == 0) return;
  uint64_t cur = g_lastIdleQueueOrder[deviceId].load(std::memory_order_relaxed);
  while (completedOrder > cur &&
         !g_lastIdleQueueOrder[deviceId].compare_exchange_weak(
             cur, completedOrder, std::memory_order_acq_rel, std::memory_order_relaxed)) {
  }
}

inline void noteCompletedSubmissionValue(int deviceId, uint64_t completedSubVal) {
  if (deviceId < 0 || deviceId >= kMaxTrackedIdleDevices || completedSubVal == 0) return;
  const auto& st = g_lastDeferredFlush[deviceId];
  for (int tries = 0; tries < 4; ++tries) {
    const uint64_t s1 = st.seq.load(std::memory_order_acquire);
    if ((s1 & 1ULL) != 0ULL) continue;
    const uint64_t subVal = st.subValue;
    const uint64_t qOrder = st.queueOrder;
    std::atomic_thread_fence(std::memory_order_acquire);
    if (st.seq.load(std::memory_order_relaxed) == s1) {
      if (subVal != 0 && completedSubVal >= subVal) {
        advanceTrackedIdleQueueOrder(deviceId, qOrder);
      }
      return;
    }
  }
}
}  // namespace
std::atomic<uint64_t> VulkanDeviceContext::processHostWaitCount_{0};
std::atomic<uint64_t> VulkanDeviceContext::processTeardownHostWaitCount_{0};
std::mutex VulkanDeviceContext::releasersMtx_;
std::vector<void (*)()> VulkanDeviceContext::releasers_;

// ── Device profile ─────────────────────────────────────────────────────────

namespace {

std::atomic<bool> g_anyFailedVulkanSubmission{false};

std::string vulkanHexWord(uint32_t value) {
  std::ostringstream text;
  text << std::hex << value;
  return text.str();
}

// The device as the central dispatcher sees it, from the features enabled on
// the logical device (caps). Storage: f32 and 32-bit integers are core; f16
// natively needs shaderFloat16 + storageBuffer16BitAccess, and a device without
// that holds HALF exactly as its UINT16 code (TypeLegalization::FP16_WIDEN_NARROW:
// the shared f16 software lowering in VulkanPipelineCache widens and narrows it
// by the central compositions, bit for bit native's float16), carried by the
// device's own 16-bit integer storage or packed two to a word; bf16 and 16-bit
// integers the i16 storage ABI (storageBuffer16BitAccess + shaderInt16); f64 always (hardware
// with shaderFloat64, else VulkanSoftFloat64Pass); 64-bit integers shaderInt64;
// BOOL, 8-bit integers and float8 bytes storageBuffer8BitAccess. Compute: f32
// (16-bit floats compute in f32), f64 always (exact: hardware or soft-float),
// and each integer width the device has arithmetic for (BOOL computes as an
// 8-bit integer).
kernelspec::DeviceProfile vulkanDeviceProfile(int deviceId, const VkPhysicalDeviceProperties& identity,
                                              const VulkanDeviceCaps& caps) {
  using sd::DataType;
  kernelspec::DeviceProfile profile;
  profile.engine = kernelspec::kEngineVulkan;
  profile.deviceId = "vulkan:" + vulkanHexWord(identity.vendorID) + ":" + vulkanHexWord(identity.deviceID) + ":" +
                     vulkanHexWord(identity.driverVersion);
  profile.acceleratorName = identity.deviceName;
  profile.ordinal = deviceId;

  profile.storageTypes = {DataType::FLOAT32, DataType::INT32, DataType::UINT32};
  // Every Vulkan device computes FLOAT32/HALF/BFLOAT16 (f32 ALU), INT32/UINT32 natively, and BOOL/INT8/UINT8/INT16/
  // UINT16 either natively (when shaderInt8 / shaderInt16 is enabled) or via VulkanNarrowIntegerPass in
  // VulkanSoftFloat64.cpp (exact masked/sign-extended i32 arithmetic over MemRefToSPIRV packed 32-bit word storage),
  // so devices like Raspberry Pi 4B Broadcom V3D 4.2 (storage8=yes, storage16=yes, int8=no, int16=no) admit BOOL and
  // narrow integer ops without narrowing. profile.int8 below still reports the honest hardware shaderInt8 fact.
  profile.computeTypes = {DataType::FLOAT32, DataType::HALF,  DataType::BFLOAT16, DataType::BOOL,  DataType::INT8,
                          DataType::UINT8,   DataType::INT16, DataType::UINT16,   DataType::INT32, DataType::UINT32};
  if (vulkanNativeHalfStorage(caps)) profile.storageTypes.push_back(DataType::HALF);
  if (caps.storage16 && caps.int16) {
    profile.storageTypes.insert(profile.storageTypes.end(), {DataType::BFLOAT16, DataType::INT16, DataType::UINT16});
  }
  // DOUBLE is held and computed EXACTLY on every Vulkan device: by hardware binary64 with shaderFloat64, otherwise by
  // the lane's own compiler, which inserts VulkanSoftFloat64Pass (IEEE binary64 on integer words, ADR-0178 Phase 4a,
  // exactly when !caps.fp64) and, below it, MLIR's wide-integer emulation of the i64 words when the device also has
  // no shaderInt64 (alloc/load/store of a DOUBLE buffer become memref<..xvector<2xi32>> accesses of the same bytes).
  // A hardware-f64 device lists DOUBLE natively; a soft-f64 device holds it through the FP64_SOFT_EXACT
  // legalization (VulkanOpLowerings.cpp) -- holdsStorage/computesIn answer it via legalizedStorage/legalizedCompute,
  // the one policy every lane reads (ADR-0184). Without shaderFloat64 the lists carry no DOUBLE, so a consumer
  // scanning them for hardware widths reads the hardware fact.
  if (caps.fp64) {
    profile.storageTypes.push_back(DataType::DOUBLE);
    profile.computeTypes.push_back(DataType::DOUBLE);
  }
  if (caps.int64) {
    profile.storageTypes.insert(profile.storageTypes.end(), {DataType::INT64, DataType::UINT64});
    profile.computeTypes.insert(profile.computeTypes.end(), {DataType::INT64, DataType::UINT64});
  }
  if (caps.storage8) {
    profile.storageTypes.insert(profile.storageTypes.end(), {DataType::BOOL, DataType::INT8, DataType::UINT8,
                                                             DataType::FLOAT8, DataType::FLOAT8_E5M2});
  }

  profile.fp16 = caps.fp16;
  // BFLOAT16 and FLOAT8 are storage-only on Vulkan (no native ALU op; both
  // compute by promoting to f32, same as HALF/BFLOAT16 in computeTypes
  // above), but the summary flag must still report the same admission the
  // storageTypes list above already grants -- a caller gating on this flag
  // (e.g. VulkanOpLowerings.cpp's descriptor encode/decode round trip) must
  // see the same capability a storageTypes scan would. Mirror the exact
  // conditions that added BFLOAT16 / FLOAT8 to storageTypes above.
  profile.bf16 = caps.storage16 && caps.int16;
  profile.fp8 = caps.storage8;
  // FP64 is the hardware binary64 fact (caps.fp64, as Level Zero reports admitted.fp64): "computes DOUBLE exactly
  // on this device" is hasOrLegalizes(FP64) -- hardware here, or the FP64_SOFT_EXACT legalization
  // (VulkanOpLowerings.cpp) whose VulkanSoftFloat64Pass keeps every value exact. deviceTypeRejection answers through
  // hasOrLegalizes either way; the profile's float-environment facts below already treat the F64 width by caps.fp64.
  profile.fp64 = caps.fp64;
  profile.int64 = caps.int64;
  profile.int8 = caps.int8;
  // The 16-bit storage ABI a shader can USE (vulkanUsable16BitStorage: storageBuffer16BitAccess with a 16-bit type to
  // load into). The lowering's SPIR-V target declares StorageBuffer16BitAccess by the same predicate
  // (VulkanPipelineCache.cpp), so a device with the bare feature bit packs its 16-bit storage two to a word like one
  // without it, and STORAGE16_PACKED / FP16_WIDEN_NARROW answer from what the shader can really do.
  profile.storage16 = vulkanUsable16BitStorage(caps);
  // Both from the features enabled on the logical device; false otherwise.
  profile.storage8 = caps.storage8;
  profile.int8Dot = caps.int8Dot;
  // The device's IEEE float environment (kernelspec::FloatEnvironment,
  // DeviceProfile.h), as the device's own facts. VulkanPipelineCache declares
  // the DenormPreserve / SignedZeroInfNanPreserve execution modes for every
  // float width a shader uses whenever the device reports support for that
  // width (VkPhysicalDeviceFloatControlsProperties, folded into
  // caps.denormPreserveMask / signedZeroInfNanPreserveMask: bit 0/1/2 =
  // 16/32/64-bit), so a supporting width runs with native's preservation and
  // an unsupported one with the driver default, which may flush subnormals
  // and may assume no NaN, infinity or signed zero (Vulkan spec, "Precision
  // and Operation of SPIR-V Instructions"). Both masks are 0 without
  // VK_KHR_shader_float_controls / Vulkan 1.2.
  //
  // Widths a program reaches: float COMPUTE is f32, or f64 (VulkanLaneTypeState:
  // 16-bit formats are storage-only). Only the widths the device's OWN float
  // instructions execute enter the facts below: f32, and f64 with shaderFloat64.
  // Without shaderFloat64, f64 is VulkanSoftFloat64Pass's integer arithmetic,
  // which has no float controls to depend on (it never flushes a subnormal, and
  // every infinity, NaN and signed zero is exact), so the F64 width is
  // preserving by construction and constrains nothing. Each conversion
  // leg (FloatEnvironment's per-format facts) is registered from what that
  // leg actually executes (VulkanOpLowerings.cpp's convertFloat):
  //  - HALF <-> FLOAT32 is OpFConvert, under the 16- and 32-bit float
  //    controls; a 16-bit width that may assume no NaN / infinity / signed
  //    zero cannot carry one across the leg either, so the leg is preserved
  //    only with DenormPreserve on both widths and SignedZeroInfNanPreserve on
  //    the 16-bit one.
  //  - BFLOAT16 <-> FLOAT32 executes no float instruction: BFLOAT16 has no
  //    SPIR-V float type, BFloat16StoragePass stores it as i16, and MLIR's
  //    bf16 expansion (arith::populateExpandBFloat16Patterns) turns extf into a
  //    16-bit shift and truncf into an integer round-to-nearest-even on the f32
  //    bit pattern. Its one float operation is the NaN test (cmpf une x, x),
  //    which a flushing comparison still answers correctly (a subnormal is
  //    never NaN) and which preservesInfNan governs. The leg keeps every
  //    subnormal on every device.
  //  - FLOAT32 <-> DOUBLE (and the FP8 formats) runs under the compute widths'
  //    float controls.
  // The other facts are the AND over the compute widths.
  //
  // The central walk supplies exactness where a fact is false: comparisons
  // and truth tests are decided on bit patterns (KernelExprEmitter.h's
  // emitPredicateOnBits over VulkanExprLane::exprConversionLane), arithmetic
  // subnormals are kept by VulkanSubnormalArithmeticPass (ADR-0177), signed-
  // zero loss is admitted as a declared numeric property with the op-level
  // exceptions floatEnvironmentNodeRejection declines, and
  // conversions between float formats decline on a conversion-flushing device.
  // A width without SignedZeroInfNanPreserve may fold an unordered compare, so
  // its comparisons are not IEEE-exact either (FloatEnvironment::
  // preservesInfNan's contract).
  constexpr uint8_t kF16 = 1u, kF32 = 2u, kF64 = 4u;
  const auto preserved = [](uint8_t mask, uint8_t widths) { return (mask & widths) == widths; };
  const uint8_t effectiveDenorm = static_cast<uint8_t>(caps.denormPreserveMask | caps.hardwareDenormPreserveMask);
  const uint8_t computeWidths = static_cast<uint8_t>(kF32 | (caps.fp64 ? kF64 : 0u));
  const bool computeDenorms = preserved(effectiveDenorm, computeWidths);
  const bool computeInfNan = preserved(caps.signedZeroInfNanPreserveMask, computeWidths);
  // ADR-0177 (amendment): VulkanSubnormalArithmeticPass (VulkanPipelineCache.cpp) rewrites every scalar
  // add/sub/mul/div/fma/sqrt/rsqrt whose operands or result can be subnormal, at each width whose
  // effective denorm preservation bit is clear. So the lowered arithmetic keeps subnormals on every device:
  // the hardware keeps them where driver float controls or live hardware probing proves preservation, and
  // the pass keeps them where the hardware flushes. GLSL.std.450 transcendentals are not covered. Their
  // subnormal cells stay DEFECT until ADR-0179's composed leaves replace them.
  profile.floatEnvironment.arithmeticPreservesSubnormals = true;
  profile.floatEnvironment.comparisonsPreserveSubnormals = computeDenorms && computeInfNan;
  // FLOAT32 <-> DOUBLE: the f32 <-> f64 legalization
  // (graph/kernelspec/impl/MlirFloatWiden.cpp), inserted by VulkanPipelineCache
  // whenever binary32 denorms are not preserved (effective mask bit 0x2 clear), rewrites
  // both lossy classes bit-exactly at the arith level -- a zero/subnormal f32
  // operand of the widen and a zero/subnormal f32 result of the narrow
  // (integer round-to-nearest-even, MlirSubnormalNarrow.h) -- so the leg is
  // exact wherever that pass runs, as the half leg below is. The FP8 legs under
  // this fact are integer compositions (ConversionCompositions.h) whose only
  // float conversions are these f32 <-> f64 ones. The gate mirrors the
  // pipeline's exactly: where bit 0x2 is set but a compute width is not
  // preserved, the pass does not run and the raw fact stands.
  // Without shaderFloat64 the leg is VulkanSoftFloat64Pass's bit-level extf / truncf: exact on every device.
  const bool f32F64LegLegalized = (effectiveDenorm & kF32) == 0 || !caps.fp64;
  profile.floatEnvironment.conversionsPreserveSubnormals = computeDenorms || f32F64LegLegalized;
  profile.floatEnvironment.halfConversionsPreserveSubnormals =
      preserved(effectiveDenorm, static_cast<uint8_t>(kF16 | kF32)) &&
      preserved(caps.signedZeroInfNanPreserveMask, kF16);
  const bool halfLegNativeExact =
      preserved(effectiveDenorm, static_cast<uint8_t>(kF16 | kF32)) &&
      preserved(caps.signedZeroInfNanPreserveMask, kF16);
  if (!halfLegNativeExact) {
    profile.floatEnvironment.halfConversionsPreserveSubnormals = true;
  }
  profile.floatEnvironment.bfloat16ConversionsPreserveSubnormals = true;
  profile.floatEnvironment.preservesSignedZero = computeInfNan;
  profile.floatEnvironment.preservesInfNan = computeInfNan;
  // A subgroup size alone does not make collectives usable: Vulkan 1.1 only
  // guarantees BASIC in compute. The lane's collectives are reductions
  // (ARITHMETIC) and the SPIR-V bit mover's shuffles (SHUFFLE), so the
  // capability requires those operations in the compute stage.
  constexpr uint32_t kRequiredSubgroupOps =
      VK_SUBGROUP_FEATURE_BASIC_BIT | VK_SUBGROUP_FEATURE_ARITHMETIC_BIT | VK_SUBGROUP_FEATURE_SHUFFLE_BIT;
  profile.subgroups = caps.subgroupSize > 0 &&
                      (caps.subgroupSupportedStages & VK_SHADER_STAGE_COMPUTE_BIT) != 0 &&
                      (caps.subgroupSupportedOperations & kRequiredSubgroupOps) == kRequiredSubgroupOps;
  // Core Vulkan storage-buffer atomics are 32-bit integer.
  profile.atomics = true;
  profile.atomicTypes = {DataType::INT32, DataType::UINT32};
  profile.subgroupSize = static_cast<int>(caps.subgroupSize);
  uint32_t workgroup = caps.maxComputeWorkGroupInvocations;
  if (caps.maxComputeWorkGroupSizeX != 0 && (workgroup == 0 || caps.maxComputeWorkGroupSizeX < workgroup))
    workgroup = caps.maxComputeWorkGroupSizeX;
  profile.maxWorkgroupSize = static_cast<int>(workgroup);
  profile.sharedMemoryBytes = static_cast<LongType>(caps.maxComputeSharedMemorySize);
  // VkPhysicalDeviceLimits.maxComputeWorkGroupCount[0]: the device's own
  // dispatch-grid-X ceiling, queried above into caps (0 = not yet queried,
  // same convention as the other caps/profile fields). Read by
  // kernelspec::spirvDeviceScheduleLimits (StageSchedule.h), which falls
  // back to the Vulkan 1.0 spec-guaranteed minimum (65535) only when this
  // is 0 -- a real device almost always reports the identical 65535, but a
  // future device (or a non-Vulkan SPIR-V flavor's DeviceProfile) that
  // reports something smaller is now honored instead of silently assuming
  // the spec minimum always holds.
  profile.maxGroupCountX = static_cast<LongType>(caps.maxComputeWorkGroupCount[0]);
  // ADR-0194: SpirvSimtLane reads stageRowCount, argumentExtent and argumentStride from the
  // SHAPE_TABLE, and VulkanSegmentRecorder canonicalizes runtime extents into one cache entry
  // across varying dynamic dimensions (e.g. TTS sequence/frame lengths).
  profile.mapExtentsFromShapeTable = true;
  return profile;
}

}  // namespace

// ── getContext ─────────────────────────────────────────────────────────────

VulkanDeviceContext* VulkanDeviceContext::getContext(int deviceId) {
  VulkanDeviceManager& mgr = VulkanDeviceManager::getInstance();
  if (!mgr.isInitialized() || deviceId < 0 || deviceId >= mgr.deviceCount())
    return nullptr;

  std::lock_guard<std::mutex> lk(contextsMtx_);
  // Suspended (vulkanSuspend, or a device loss torn down by it): no context
  // is handed out or re-created until vulkanResume().
  if (suspended_.load(std::memory_order_acquire)) return nullptr;
  size_t idx = static_cast<size_t>(deviceId);
  if (idx >= contexts_.size()) contexts_.resize(idx + 1);
  if (!contexts_[idx]) {
    auto ctx = std::unique_ptr<VulkanDeviceContext>(new VulkanDeviceContext(deviceId));
    if (!ctx->initialize()) {
      sd_printf("VulkanDeviceContext: failed to initialize context for device %d\n", deviceId);
      return nullptr;
    }
    contexts_[idx] = std::move(ctx);
  }
  return contexts_[idx].get();
}

VulkanDeviceContext* VulkanDeviceContext::existingContext(int deviceId) {
  if (deviceId < 0) return nullptr;
  std::lock_guard<std::mutex> lk(contextsMtx_);
  const size_t idx = static_cast<size_t>(deviceId);
  return idx < contexts_.size() ? contexts_[idx].get() : nullptr;
}

void VulkanDeviceContext::setSuspended(bool suspended) {
  std::lock_guard<std::mutex> lk(contextsMtx_);
  suspended_.store(suspended, std::memory_order_release);
}

bool VulkanDeviceContext::isSuspended() {
  return suspended_.load(std::memory_order_acquire);
}

// ── destroyAll ─────────────────────────────────────────────────────────────

uint64_t VulkanDeviceContext::generation() {
  return generation_.load(std::memory_order_acquire);
}

void VulkanDeviceContext::addResidentCacheReleaser(void (*releaser)()) {
  if (releaser == nullptr) return;
  std::lock_guard<std::mutex> lk(releasersMtx_);
  if (std::find(releasers_.begin(), releasers_.end(), releaser) == releasers_.end()) {
    releasers_.push_back(releaser);
  }
}

void VulkanDeviceContext::releaseResidentCaches() {
  // Copied out so a releaser may itself touch contexts or register again.
  std::vector<void (*)()> releasers;
  {
    std::lock_guard<std::mutex> lk(releasersMtx_);
    releasers = releasers_;
  }
  for (auto* releaser : releasers) releaser();
}

void VulkanDeviceContext::destroyAll() {
  VulkanTeardownWaitScope teardownScope;
  // Cached device-resident arrays go first, through the still-live contexts.
  releaseResidentCaches();
  std::lock_guard<std::mutex> lk(contextsMtx_);
  // Every context created from here on belongs to a new generation.
  generation_.fetch_add(1, std::memory_order_acq_rel);
  // Destroy in reverse order.
  for (auto it = contexts_.rbegin(); it != contexts_.rend(); ++it) {
    if (*it) {
      (*it)->destroy();
      it->reset();
    }
  }
  contexts_.clear();
}

bool VulkanDeviceContext::hasLiveContexts() {
  std::lock_guard<std::mutex> lk(contextsMtx_);
  return std::any_of(contexts_.begin(), contexts_.end(),
                     [](const auto& context) {
                       return context != nullptr;
                     });
}

// ── Constructor / Destructor ───────────────────────────────────────────────

VulkanDeviceContext::VulkanDeviceContext(int deviceId) : deviceId_(deviceId) {}

VulkanDeviceContext::~VulkanDeviceContext() {
  destroy();
}

// ── selectExtensions ───────────────────────────────────────────────────────

std::vector<const char*> VulkanDeviceContext::selectExtensions(
    const std::vector<VkExtensionProperties>& available)
{
  auto has = [&](const char* name) -> bool {
    for (auto& ext : available)
      if (strcmp(ext.extensionName, name) == 0) return true;
    return false;
  };

  std::vector<const char*> exts;
  const uint32_t apiVer = caps_.apiVersion;
  const bool features2Available =
      VulkanDeviceManager::getInstance().physicalDeviceFeatures2Fn() !=
      nullptr;

  // StorageBuffer storage class is core in Vulkan 1.1. Vulkan 1.0 devices
  // require the promoted KHR extension used by the SPIR-V target environment.
  if (apiVer < VK_API_VERSION_1_1 &&
      has(VK_KHR_STORAGE_BUFFER_STORAGE_CLASS_EXTENSION_NAME)) {
    exts.push_back(VK_KHR_STORAGE_BUFFER_STORAGE_CLASS_EXTENSION_NAME);
  }

  // 16-bit storage is core in Vulkan 1.1 and extension-backed in Vulkan 1.0.
  if (apiVer < VK_API_VERSION_1_1 && features2Available &&
      has(VK_KHR_16BIT_STORAGE_EXTENSION_NAME)) {
    exts.push_back(VK_KHR_16BIT_STORAGE_EXTENSION_NAME);
  }

#ifdef VK_KHR_8BIT_STORAGE_EXTENSION_NAME
  // 8-bit storage is core in Vulkan 1.2 and extension-backed before that.
  if (apiVer < VK_API_VERSION_1_2 && features2Available &&
      has(VK_KHR_8BIT_STORAGE_EXTENSION_NAME)) {
    exts.push_back(VK_KHR_8BIT_STORAGE_EXTENSION_NAME);
  }
#endif

#ifdef VK_KHR_SHADER_FLOAT_CONTROLS_EXTENSION_NAME
  if (apiVer < VK_API_VERSION_1_2 && features2Available &&
      has(VK_KHR_SHADER_FLOAT_CONTROLS_EXTENSION_NAME))
    exts.push_back(VK_KHR_SHADER_FLOAT_CONTROLS_EXTENSION_NAME);
#endif

#ifdef VK_KHR_SHADER_INTEGER_DOT_PRODUCT_EXTENSION_NAME
  // Integer dot product (packed 8-bit into int32) is core in Vulkan 1.3 and
  // extension-backed before that. VK_MAKE_VERSION: headers carrying the KHR
  // extension may predate VK_API_VERSION_1_3.
  if (apiVer < VK_MAKE_VERSION(1, 3, 0) && features2Available &&
      has(VK_KHR_SHADER_INTEGER_DOT_PRODUCT_EXTENSION_NAME))
    exts.push_back(VK_KHR_SHADER_INTEGER_DOT_PRODUCT_EXTENSION_NAME);
#endif

  // KHR buffer addresses also require device_group on genuine Vulkan 1.0.
  // A promoted dependency is supplied by core on 1.1+; otherwise enable its
  // advertised extension before selecting/querying the dependent feature.
  const bool addressDependencies = apiVer >= VK_API_VERSION_1_1 ||
      (VulkanDeviceManager::getInstance().hasDeviceGroupCreation() &&
       has(VK_KHR_DEVICE_GROUP_EXTENSION_NAME));
  if (apiVer < VK_API_VERSION_1_2 && features2Available && addressDependencies &&
      has(VK_KHR_BUFFER_DEVICE_ADDRESS_EXTENSION_NAME)) {
    if (apiVer < VK_API_VERSION_1_1) exts.push_back(VK_KHR_DEVICE_GROUP_EXTENSION_NAME);
    exts.push_back(VK_KHR_BUFFER_DEVICE_ADDRESS_EXTENSION_NAME);
  }

  // Timeline semaphores: core in Vulkan 1.2+; extension in 1.0/1.1.
  if (apiVer < VK_API_VERSION_1_2 && features2Available &&
      has(VK_KHR_TIMELINE_SEMAPHORE_EXTENSION_NAME)) {
    exts.push_back(VK_KHR_TIMELINE_SEMAPHORE_EXTENSION_NAME);
    caps_.timelineSem = true;
  }

  // Memory budget properties require a working Features2/Properties2 path.
  if (features2Available && has(VK_EXT_MEMORY_BUDGET_EXTENSION_NAME)) {
    exts.push_back(VK_EXT_MEMORY_BUDGET_EXTENSION_NAME);
    caps_.memoryBudget = true;
  }

  // External memory host (zero-copy staging).
  if (has(VK_EXT_EXTERNAL_MEMORY_HOST_EXTENSION_NAME)) {
    exts.push_back(VK_EXT_EXTERNAL_MEMORY_HOST_EXTENSION_NAME);
    caps_.extMemHost = true;
  }

#if !defined(_WIN32)
  // Cross-device copies use one Vulkan-native primitive: opaque-FD external
  // memory plus an opaque-FD semaphore.  The pair is enabled atomically so no
  // caller can mistake a partial capability for peer-copy support. Vulkan 1.0
  // requires instance-level capability extensions that are not universally
  // available (notably on Android), so that path remains explicitly unsupported.
  if (apiVer >= VK_API_VERSION_1_1 &&
      has(VK_KHR_EXTERNAL_MEMORY_FD_EXTENSION_NAME) &&
      has(VK_KHR_EXTERNAL_SEMAPHORE_FD_EXTENSION_NAME)) {
    exts.push_back(VK_KHR_EXTERNAL_MEMORY_FD_EXTENSION_NAME);
    exts.push_back(VK_KHR_EXTERNAL_SEMAPHORE_FD_EXTENSION_NAME);
    caps_.externalMemoryFd = true;
    caps_.externalSemaphoreFd = true;
  }
#endif

  // fp16/int8 — extension in 1.0/1.1, core in 1.2.
  if (apiVer < VK_API_VERSION_1_2 && features2Available &&
      has(VK_KHR_SHADER_FLOAT16_INT8_EXTENSION_NAME)) {
    exts.push_back(VK_KHR_SHADER_FLOAT16_INT8_EXTENSION_NAME);
  }

#ifdef VK_KHR_PORTABILITY_SUBSET_EXTENSION_NAME
  // Spec requirement (VUID-VkDeviceCreateInfo-pProperties-04451): a device
  // that advertises VK_KHR_portability_subset -- a non-conformant ICD, in
  // practice MoltenVK on Apple Silicon -- MUST have it in
  // ppEnabledExtensionNames. This is not optional like the capability
  // extensions above.
  if (has(VK_KHR_PORTABILITY_SUBSET_EXTENSION_NAME)) {
    exts.push_back(VK_KHR_PORTABILITY_SUBSET_EXTENSION_NAME);
  }
#endif

  return exts;
}

// ── Queue family selection ─────────────────────────────────────────────────

uint32_t VulkanDeviceContext::findComputeQueueFamily() const {
  uint32_t count = 0;
  vkGetPhysicalDeviceQueueFamilyProperties(physicalDevice_, &count, nullptr);
  std::vector<VkQueueFamilyProperties> props(count);
  vkGetPhysicalDeviceQueueFamilyProperties(physicalDevice_, &count, props.data());

  for (uint32_t i = 0; i < count; ++i) {
    if (props[i].queueCount > 0 &&
        (props[i].queueFlags & VK_QUEUE_COMPUTE_BIT) != 0) {
      return i;
    }
  }
  return UINT32_MAX;
}

uint32_t VulkanDeviceContext::findTransferQueueFamily(uint32_t computeFamily) const {
  uint32_t count = 0;
  vkGetPhysicalDeviceQueueFamilyProperties(physicalDevice_, &count, nullptr);
  std::vector<VkQueueFamilyProperties> props(count);
  vkGetPhysicalDeviceQueueFamilyProperties(physicalDevice_, &count, props.data());

  // Prefer a family that has TRANSFER but NOT COMPUTE (dedicated transfer engine).
  for (uint32_t i = 0; i < count; ++i) {
    if (i == computeFamily || props[i].queueCount == 0) continue;
    if ((props[i].queueFlags & VK_QUEUE_TRANSFER_BIT) &&
        !(props[i].queueFlags & VK_QUEUE_COMPUTE_BIT))
      return i;
  }
  // Use any other non-empty transfer family when no dedicated engine exists.
  for (uint32_t i = 0; i < count; ++i) {
    if (i != computeFamily && props[i].queueCount > 0 &&
        (props[i].queueFlags & VK_QUEUE_TRANSFER_BIT))
      return i;
  }
  return UINT32_MAX;  // will use compute queue for transfers
}

void VulkanDeviceContext::probeHardwareDenormPreservation() {
  caps_.hardwareDenormPreserveMask = 0;
  caps_.hardwareDenormPreserveOps = 0;
#if defined(HAVE_MLIR) && HAVE_MLIR
  if (device_ == VK_NULL_HANDLE || computeQueue_ == VK_NULL_HANDLE || descriptorPool_ == VK_NULL_HANDLE) return;

  constexpr uint8_t kF16 = 1u, kF32 = 2u, kF64 = 4u;
  constexpr uint32_t kF32BasicArith = 1u << 0;
  constexpr uint32_t kF32Cmp        = 1u << 1;
  constexpr uint32_t kF32Fma        = 1u << 2;
  constexpr uint32_t kF32Sqrt       = 1u << 3;
  constexpr uint32_t kF32MinMax     = 1u << 4;
  constexpr uint32_t kF32Round      = 1u << 5;
  constexpr uint32_t kF16F32Conv    = 1u << 6;
  constexpr uint32_t kF32AllArith   = 0x003Fu;
  constexpr uint32_t kF64BasicArith = 1u << 8;
  constexpr uint32_t kF64Cmp        = 1u << 9;
  constexpr uint32_t kF64Fma        = 1u << 10;
  constexpr uint32_t kF64Sqrt       = 1u << 11;
  constexpr uint32_t kF64MinMax     = 1u << 12;
  constexpr uint32_t kF64Round      = 1u << 13;
  constexpr uint32_t kF32F64Conv    = 1u << 14;
  constexpr uint32_t kF64AllArith   = 0x3F00u;

  const bool needF32 = (caps_.denormPreserveMask & kF32) == 0;
  const bool needF64 = caps_.fp64 && caps_.int64 && (caps_.denormPreserveMask & kF64) == 0;
  if (!needF32 && !needF64) return;

  // Helper: execute a 1-thread probe MLIR module with two host-visible storage
  // buffers (binding 0 = input, binding 1 = output), lowering with all
  // hardwareDenormPreserve* bits set so the probe tests raw hardware behavior
  // without VulkanSubnormalArithmeticPass or conversion-legalization passes.
  auto runProbe = [&](const char* label, const std::string& mlirSource, const void* inBytes, size_t byteSize,
                      void* outBytes) -> bool {
    VulkanDeviceCaps probeCaps = caps_;
    probeCaps.hardwareDenormPreserveMask = 0x7u;
    probeCaps.hardwareDenormPreserveOps = 0xFFFFu;
    VulkanSpirvModule spirv = vulkanLowerMlirToSpirv(mlirSource, /*pushConstantBytes=*/0, probeCaps);
    if (spirv.empty() || spirv.descriptorBindings.size() != 2) {
      sd_printf("VulkanDeviceContext: device=%d denorm probe(%s) lower failed (words=%zu bindings=%zu pass=%s reason=%s)\n",
                deviceId_, label, spirv.bytecode.size(), spirv.descriptorBindings.size(),
                spirv.failedPass.c_str(),
                spirv.failureReason.empty() ? vulkanCompileFailureReason().c_str() : spirv.failureReason.c_str());
      return false;
    }

    VkPhysicalDeviceMemoryProperties memProps{};
    vkGetPhysicalDeviceMemoryProperties(physicalDevice_, &memProps);
    auto findHostMemType = [&](uint32_t typeBits) -> uint32_t {
      const VkMemoryPropertyFlags want = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
      for (uint32_t i = 0; i < memProps.memoryTypeCount; ++i) {
        if ((typeBits & (1u << i)) != 0 && (memProps.memoryTypes[i].propertyFlags & want) == want) return i;
      }
      return UINT32_MAX;
    };

    VkBuffer inBuf = VK_NULL_HANDLE, outBuf = VK_NULL_HANDLE;
    VkDeviceMemory inMem = VK_NULL_HANDLE, outMem = VK_NULL_HANDLE;
    VkShaderModule shader = VK_NULL_HANDLE;
    VkDescriptorSetLayout dsLayout = VK_NULL_HANDLE;
    VkPipelineLayout pipeLayout = VK_NULL_HANDLE;
    VkPipeline pipeline = VK_NULL_HANDLE;
    VkDescriptorSet ds = VK_NULL_HANDLE;
    VkCommandPool cmdPool = VK_NULL_HANDLE;
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    VkFence fence = VK_NULL_HANDLE;

    auto cleanup = [&]() {
      if (fence != VK_NULL_HANDLE) vkDestroyFence(device_, fence, nullptr);
      if (cmd != VK_NULL_HANDLE && cmdPool != VK_NULL_HANDLE) vkFreeCommandBuffers(device_, cmdPool, 1, &cmd);
      if (cmdPool != VK_NULL_HANDLE) vkDestroyCommandPool(device_, cmdPool, nullptr);
      if (ds != VK_NULL_HANDLE) {
        std::lock_guard<std::mutex> lk(descriptorPoolMtx_);
        vkFreeDescriptorSets(device_, descriptorPool_, 1, &ds);
      }
      if (pipeline != VK_NULL_HANDLE) vkDestroyPipeline(device_, pipeline, nullptr);
      if (pipeLayout != VK_NULL_HANDLE) vkDestroyPipelineLayout(device_, pipeLayout, nullptr);
      if (dsLayout != VK_NULL_HANDLE) vkDestroyDescriptorSetLayout(device_, dsLayout, nullptr);
      if (shader != VK_NULL_HANDLE) vkDestroyShaderModule(device_, shader, nullptr);
      if (inBuf != VK_NULL_HANDLE) vkDestroyBuffer(device_, inBuf, nullptr);
      if (outBuf != VK_NULL_HANDLE) vkDestroyBuffer(device_, outBuf, nullptr);
      if (inMem != VK_NULL_HANDLE) vkFreeMemory(device_, inMem, nullptr);
      if (outMem != VK_NULL_HANDLE) vkFreeMemory(device_, outMem, nullptr);
    };

    auto makeBuffer = [&](VkBuffer& buf, VkDeviceMemory& mem) -> bool {
      VkBufferCreateInfo bCI{};
      bCI.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
      bCI.size = byteSize;
      bCI.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
      bCI.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
      if (vkCreateBuffer(device_, &bCI, nullptr, &buf) != VK_SUCCESS) return false;
      VkMemoryRequirements req{};
      vkGetBufferMemoryRequirements(device_, buf, &req);
      const uint32_t memType = findHostMemType(req.memoryTypeBits);
      if (memType == UINT32_MAX) return false;
      VkMemoryAllocateInfo aInfo{};
      aInfo.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
      aInfo.allocationSize = req.size;
      aInfo.memoryTypeIndex = memType;
      if (vkAllocateMemory(device_, &aInfo, nullptr, &mem) != VK_SUCCESS) return false;
      return vkBindBufferMemory(device_, buf, mem, 0) == VK_SUCCESS;
    };

    std::string entryName = "main";
    if (spirv.bytecode.size() >= 5 && spirv.bytecode[0] == 0x07230203u) {
      size_t pos = 5;
      while (pos < spirv.bytecode.size()) {
        const uint32_t word0 = spirv.bytecode[pos];
        const uint32_t count = word0 >> 16;
        const uint32_t op = word0 & 0xFFFFu;
        if (count == 0 || pos + count > spirv.bytecode.size()) break;
        if (op == 15u && count >= 4u) {  // SpvOpEntryPoint
          const char* raw = reinterpret_cast<const char*>(&spirv.bytecode[pos + 3]);
          const size_t maxBytes = static_cast<size_t>(count - 3u) * sizeof(uint32_t);
          size_t len = 0;
          while (len < maxBytes && raw[len] != '\0') ++len;
          if (len > 0) entryName.assign(raw, len);
          break;
        }
        pos += count;
      }
    }

    auto failVk = [&](const char* stage, VkResult res) -> bool {
      sd_printf("VulkanDeviceContext: device=%d denorm probe(%s) failed at %s (res=%d entry=%s)\n",
                deviceId_, label, stage, static_cast<int>(res), entryName.c_str());
      cleanup();
      return false;
    };

    if (!makeBuffer(inBuf, inMem) || !makeBuffer(outBuf, outMem)) {
      return failVk("makeBuffer", VK_ERROR_OUT_OF_DEVICE_MEMORY);
    }

    void* mapped = nullptr;
    VkResult vkRes = vkMapMemory(device_, inMem, 0, byteSize, 0, &mapped);
    if (vkRes != VK_SUCCESS) return failVk("vkMapMemory(in)", vkRes);
    std::memcpy(mapped, inBytes, byteSize);
    vkUnmapMemory(device_, inMem);

    vkRes = vkMapMemory(device_, outMem, 0, byteSize, 0, &mapped);
    if (vkRes != VK_SUCCESS) return failVk("vkMapMemory(out-init)", vkRes);
    std::memset(mapped, 0, byteSize);
    vkUnmapMemory(device_, outMem);

    VkShaderModuleCreateInfo smCI{};
    smCI.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    smCI.codeSize = spirv.bytecode.size() * sizeof(uint32_t);
    smCI.pCode = spirv.bytecode.data();
    vkRes = vkCreateShaderModule(device_, &smCI, nullptr, &shader);
    if (vkRes != VK_SUCCESS) return failVk("vkCreateShaderModule", vkRes);

    VkDescriptorSetLayoutBinding bindings[2]{};
    for (int i = 0; i < 2; ++i) {
      bindings[i].binding = spirv.descriptorBindings[static_cast<size_t>(i)];
      bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
      bindings[i].descriptorCount = 1;
      bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }
    VkDescriptorSetLayoutCreateInfo dslCI{};
    dslCI.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    dslCI.bindingCount = 2;
    dslCI.pBindings = bindings;
    vkRes = vkCreateDescriptorSetLayout(device_, &dslCI, nullptr, &dsLayout);
    if (vkRes != VK_SUCCESS) return failVk("vkCreateDescriptorSetLayout", vkRes);

    VkPipelineLayoutCreateInfo plCI{};
    plCI.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    plCI.setLayoutCount = 1;
    plCI.pSetLayouts = &dsLayout;
    vkRes = vkCreatePipelineLayout(device_, &plCI, nullptr, &pipeLayout);
    if (vkRes != VK_SUCCESS) return failVk("vkCreatePipelineLayout", vkRes);

    VkComputePipelineCreateInfo cpCI{};
    cpCI.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    cpCI.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cpCI.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    cpCI.stage.module = shader;
    cpCI.stage.pName = entryName.c_str();
    cpCI.layout = pipeLayout;
    vkRes = vkCreateComputePipelines(device_, pipelineCache_, 1, &cpCI, nullptr, &pipeline);
    if (vkRes != VK_SUCCESS) return failVk("vkCreateComputePipelines", vkRes);

    {
      std::lock_guard<std::mutex> lk(descriptorPoolMtx_);
      VkDescriptorSetAllocateInfo dsaInfo{};
      dsaInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
      dsaInfo.descriptorPool = descriptorPool_;
      dsaInfo.descriptorSetCount = 1;
      dsaInfo.pSetLayouts = &dsLayout;
      vkRes = vkAllocateDescriptorSets(device_, &dsaInfo, &ds);
      if (vkRes != VK_SUCCESS) return failVk("vkAllocateDescriptorSets", vkRes);
    }

    VkDescriptorBufferInfo bufInfos[2]{};
    bufInfos[0].buffer = inBuf;
    bufInfos[0].offset = 0;
    bufInfos[0].range = byteSize;
    bufInfos[1].buffer = outBuf;
    bufInfos[1].offset = 0;
    bufInfos[1].range = byteSize;
    VkWriteDescriptorSet writes[2]{};
    for (int i = 0; i < 2; ++i) {
      writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
      writes[i].dstSet = ds;
      writes[i].dstBinding = spirv.descriptorBindings[static_cast<size_t>(i)];
      writes[i].descriptorCount = 1;
      writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
      writes[i].pBufferInfo = &bufInfos[i];
    }
    vkUpdateDescriptorSets(device_, 2, writes, 0, nullptr);

    VkCommandPoolCreateInfo poolCI{};
    poolCI.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    poolCI.queueFamilyIndex = caps_.computeQueueFamily;
    poolCI.flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT;
    vkRes = vkCreateCommandPool(device_, &poolCI, nullptr, &cmdPool);
    if (vkRes != VK_SUCCESS) return failVk("vkCreateCommandPool", vkRes);
    VkCommandBufferAllocateInfo cbaInfo{};
    cbaInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    cbaInfo.commandPool = cmdPool;
    cbaInfo.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cbaInfo.commandBufferCount = 1;
    vkRes = vkAllocateCommandBuffers(device_, &cbaInfo, &cmd);
    if (vkRes != VK_SUCCESS) return failVk("vkAllocateCommandBuffers", vkRes);

    VkCommandBufferBeginInfo beginInfo{};
    beginInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    beginInfo.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vkRes = vkBeginCommandBuffer(cmd, &beginInfo);
    if (vkRes != VK_SUCCESS) return failVk("vkBeginCommandBuffer", vkRes);
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeLayout, 0, 1, &ds, 0, nullptr);
    vkCmdDispatch(cmd, 1, 1, 1);
    VkMemoryBarrier memBar{};
    memBar.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    memBar.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    memBar.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &memBar, 0,
                         nullptr, 0, nullptr);
    vkRes = vkEndCommandBuffer(cmd);
    if (vkRes != VK_SUCCESS) return failVk("vkEndCommandBuffer", vkRes);

    VkFenceCreateInfo fenceCI{};
    fenceCI.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    vkRes = vkCreateFence(device_, &fenceCI, nullptr, &fence);
    if (vkRes != VK_SUCCESS) return failVk("vkCreateFence", vkRes);
    VkSubmitInfo submit{};
    submit.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    submit.commandBufferCount = 1;
    submit.pCommandBuffers = &cmd;
    {
      std::lock_guard<std::mutex> lk(computeQueueMtx_);
      vkRes = vkQueueSubmit(computeQueue_, 1, &submit, fence);
      if (vkRes != VK_SUCCESS) return failVk("vkQueueSubmit", vkRes);
    }
    vkRes = vkWaitForFences(device_, 1, &fence, VK_TRUE, 5000000000ULL);
    if (vkRes != VK_SUCCESS) return failVk("vkWaitForFences", vkRes);

    vkRes = vkMapMemory(device_, outMem, 0, byteSize, 0, &mapped);
    if (vkRes != VK_SUCCESS) return failVk("vkMapMemory(out)", vkRes);
    std::memcpy(outBytes, mapped, byteSize);
    vkUnmapMemory(device_, outMem);
    cleanup();
    return true;
  };

  if (needF32) {
    const bool testHalfConv = caps_.fp16 && caps_.storage16 && caps_.int16 &&
                              (caps_.signedZeroInfNanPreserveMask & kF16) != 0;
    // IMPORTANT: Keep the f32 arithmetic probe strictly free of f16 operations.
    // On NVIDIA Vulkan drivers where shaderDenormPreserveFloat16=true and
    // shaderDenormPreserveFloat32=false, emitting OpExecutionMode DenormPreserve 16
    // on a shader can disable f32 FTZ in that shader while pure-f32 shaders still
    // flush f32 subnormals to zero. Probing f16 <-> f32 conversions in a separate
    // shader ensures both probes match the exact execution modes of real shaders.
    const std::string f32Mlir = R"mlir(
module {
  func.func @main(%in: memref<32xi32>, %out: memref<32xi32>) {
    %c1 = arith.constant 1 : index
    gpu.launch blocks(%bx, %by, %bz) in (%gx = %c1, %gy = %c1, %gz = %c1)
               threads(%tx, %ty, %tz) in (%lx = %c1, %ly = %c1, %lz = %c1) {
      %i0 = arith.constant 0 : index
      %i1 = arith.constant 1 : index
      %i2 = arith.constant 2 : index
      %i3 = arith.constant 3 : index
      %i4 = arith.constant 4 : index
      %i5 = arith.constant 5 : index
      %i6 = arith.constant 6 : index
      %i7 = arith.constant 7 : index
      %i8 = arith.constant 8 : index
      %i9 = arith.constant 9 : index
      %i10 = arith.constant 10 : index
      %i11 = arith.constant 11 : index
      %i12 = arith.constant 12 : index
      %i13 = arith.constant 13 : index
      %i14 = arith.constant 14 : index
      %i15 = arith.constant 15 : index
      %i16 = arith.constant 16 : index
      %i17 = arith.constant 17 : index
      %i18 = arith.constant 18 : index
      %i19 = arith.constant 19 : index
      %w0 = memref.load %in[%i0] : memref<32xi32>
      %w1 = memref.load %in[%i1] : memref<32xi32>
      %w2 = memref.load %in[%i2] : memref<32xi32>
      %w3 = memref.load %in[%i3] : memref<32xi32>
      %w4 = memref.load %in[%i4] : memref<32xi32>
      %w5 = memref.load %in[%i5] : memref<32xi32>
      %w6 = memref.load %in[%i6] : memref<32xi32>
      %w7 = memref.load %in[%i7] : memref<32xi32>
      %w8 = memref.load %in[%i8] : memref<32xi32>
      %min_sub = arith.bitcast %w0 : i32 to f32
      %min_norm = arith.bitcast %w1 : i32 to f32
      %max_sub = arith.bitcast %w2 : i32 to f32
      %two = arith.bitcast %w3 : i32 to f32
      %half = arith.bitcast %w4 : i32 to f32
      %two_sub = arith.bitcast %w5 : i32 to f32
      %zero = arith.bitcast %w6 : i32 to f32
      %neg_sub = arith.bitcast %w7 : i32 to f32
      %scale23 = arith.bitcast %w8 : i32 to f32
      %r0 = arith.addf %min_sub, %min_sub : f32
      %r1 = arith.subf %min_norm, %max_sub : f32
      %r2 = arith.mulf %min_sub, %two : f32
      %r3 = arith.mulf %min_norm, %half : f32
      %r4 = arith.mulf %min_sub, %scale23 : f32
      %r5 = arith.divf %min_norm, %two : f32
      %r6 = arith.divf %two_sub, %two : f32
      %r7 = arith.divf %min_sub, %min_sub : f32
      %r8 = arith.addf %min_sub, %neg_sub : f32
      %c1_i32 = arith.constant 1 : i32
      %c0_i32 = arith.constant 0 : i32
      %cmp0 = arith.cmpf ogt, %min_sub, %zero : f32
      %cmp1 = arith.cmpf olt, %neg_sub, %zero : f32
      %cmp2 = arith.cmpf une, %min_sub, %zero : f32
      %cmp3 = arith.cmpf olt, %min_sub, %two_sub : f32
      %r9 = arith.select %cmp0, %c1_i32, %c0_i32 : i32
      %r10 = arith.select %cmp1, %c1_i32, %c0_i32 : i32
      %r11 = arith.select %cmp2, %c1_i32, %c0_i32 : i32
      %r12 = arith.select %cmp3, %c1_i32, %c0_i32 : i32
      %r13 = math.fma %min_norm, %half, %min_sub : f32
      %r14 = math.sqrt %two_sub : f32
      %r15 = arith.maxnumf %min_sub, %zero : f32
      %r16 = arith.minnumf %neg_sub, %zero : f32
      %r17 = math.floor %neg_sub : f32
      %r18 = math.ceil %min_sub : f32
      %r19 = math.trunc %neg_sub : f32
      %r30 = math.roundeven %neg_sub : f32
      %i30 = arith.constant 30 : index
      %o0 = arith.bitcast %r0 : f32 to i32
      %o1 = arith.bitcast %r1 : f32 to i32
      %o2 = arith.bitcast %r2 : f32 to i32
      %o3 = arith.bitcast %r3 : f32 to i32
      %o4 = arith.bitcast %r4 : f32 to i32
      %o5 = arith.bitcast %r5 : f32 to i32
      %o6 = arith.bitcast %r6 : f32 to i32
      %o7 = arith.bitcast %r7 : f32 to i32
      %o8 = arith.bitcast %r8 : f32 to i32
      %o13 = arith.bitcast %r13 : f32 to i32
      %o14 = arith.bitcast %r14 : f32 to i32
      %o15 = arith.bitcast %r15 : f32 to i32
      %o16 = arith.bitcast %r16 : f32 to i32
      %o17 = arith.bitcast %r17 : f32 to i32
      %o18 = arith.bitcast %r18 : f32 to i32
      %o19 = arith.bitcast %r19 : f32 to i32
      %o30 = arith.bitcast %r30 : f32 to i32
      memref.store %o0, %out[%i0] : memref<32xi32>
      memref.store %o1, %out[%i1] : memref<32xi32>
      memref.store %o2, %out[%i2] : memref<32xi32>
      memref.store %o3, %out[%i3] : memref<32xi32>
      memref.store %o4, %out[%i4] : memref<32xi32>
      memref.store %o5, %out[%i5] : memref<32xi32>
      memref.store %o6, %out[%i6] : memref<32xi32>
      memref.store %o7, %out[%i7] : memref<32xi32>
      memref.store %o8, %out[%i8] : memref<32xi32>
      memref.store %r9, %out[%i9] : memref<32xi32>
      memref.store %r10, %out[%i10] : memref<32xi32>
      memref.store %r11, %out[%i11] : memref<32xi32>
      memref.store %r12, %out[%i12] : memref<32xi32>
      memref.store %o13, %out[%i13] : memref<32xi32>
      memref.store %o14, %out[%i14] : memref<32xi32>
      memref.store %o15, %out[%i15] : memref<32xi32>
      memref.store %o16, %out[%i16] : memref<32xi32>
      memref.store %o17, %out[%i17] : memref<32xi32>
      memref.store %o18, %out[%i18] : memref<32xi32>
      memref.store %o19, %out[%i19] : memref<32xi32>
      memref.store %o30, %out[%i30] : memref<32xi32>
      gpu.terminator
    }
    return
  }
}
)mlir";

    uint32_t in32[32] = {};
    uint32_t out32[32] = {};
    in32[0] = 0x00000001u;   // min_sub_f32 (2^-149)
    in32[1] = 0x00800000u;   // min_norm_f32 (2^-126)
    in32[2] = 0x007FFFFFu;   // max_sub_f32
    in32[3] = 0x40000000u;   // 2.0f
    in32[4] = 0x3F000000u;   // 0.5f
    in32[5] = 0x00000002u;   // 2^-148
    in32[6] = 0x00000000u;   // +0.0f
    in32[7] = 0x80000001u;   // -min_sub_f32
    in32[8] = 0x4B000000u;   // 2^23

    bool basicOk = false, cmpOk = false, fmaOk = false, sqrtOk = false;
    bool minMaxOk = false, roundOk = false, halfOk = false;
    if (runProbe("f32", f32Mlir, in32, sizeof(in32), out32)) {
      basicOk =
          out32[0] == 0x00000002u && out32[1] == 0x00000001u && out32[2] == 0x00000002u &&
          out32[3] == 0x00400000u && out32[4] == 0x00800000u && out32[5] == 0x00400000u &&
          out32[6] == 0x00000001u && out32[7] == 0x3F800000u && out32[8] == 0x00000000u;
      cmpOk =
          (caps_.signedZeroInfNanPreserveMask & kF32) != 0 &&
          out32[9] == 1u && out32[10] == 1u && out32[11] == 1u && out32[12] == 1u;
      fmaOk = out32[13] == 0x00400001u;
      sqrtOk = out32[14] == 0x1A800000u;
      minMaxOk = out32[15] == 0x00000001u && out32[16] == 0x80000001u;
      roundOk =
          out32[17] == 0xBF800000u && out32[18] == 0x3F800000u && out32[19] == 0x80000000u &&
          out32[30] == 0x80000000u;
    }

    if (testHalfConv) {
      const std::string f16ConvMlir = R"mlir(
module {
  func.func @main(%in: memref<16xi32>, %out: memref<16xi32>) {
    %c1 = arith.constant 1 : index
    gpu.launch blocks(%bx, %by, %bz) in (%gx = %c1, %gy = %c1, %gz = %c1)
               threads(%tx, %ty, %tz) in (%lx = %c1, %ly = %c1, %lz = %c1) {
      %i0 = arith.constant 0 : index
      %i1 = arith.constant 1 : index
      %i2 = arith.constant 2 : index
      %i3 = arith.constant 3 : index
      %i4 = arith.constant 4 : index
      %i5 = arith.constant 5 : index
      %i6 = arith.constant 6 : index
      %i7 = arith.constant 7 : index
      %i8 = arith.constant 8 : index
      %i9 = arith.constant 9 : index
      %w0 = memref.load %in[%i0] : memref<16xi32>
      %w1 = memref.load %in[%i1] : memref<16xi32>
      %w2 = memref.load %in[%i2] : memref<16xi32>
      %w3 = memref.load %in[%i3] : memref<16xi32>
      %w4 = memref.load %in[%i4] : memref<16xi32>
      %w5 = memref.load %in[%i5] : memref<16xi32>
      %w6 = memref.load %in[%i6] : memref<16xi32>
      %w7 = memref.load %in[%i7] : memref<16xi32>
      %w8 = memref.load %in[%i8] : memref<16xi32>
      %w9 = memref.load %in[%i9] : memref<16xi32>
      %h0_i16 = arith.trunci %w0 : i32 to i16
      %h0 = arith.bitcast %h0_i16 : i16 to f16
      %hw0 = arith.extf %h0 : f16 to f32
      %o0 = arith.bitcast %hw0 : f32 to i32
      %h1_i16 = arith.trunci %w1 : i32 to i16
      %h1 = arith.bitcast %h1_i16 : i16 to f16
      %hw1 = arith.extf %h1 : f16 to f32
      %o1 = arith.bitcast %hw1 : f32 to i32
      %h2_i16 = arith.trunci %w2 : i32 to i16
      %h2 = arith.bitcast %h2_i16 : i16 to f16
      %hw2 = arith.extf %h2 : f16 to f32
      %o2 = arith.bitcast %hw2 : f32 to i32
      %h3_i16 = arith.trunci %w3 : i32 to i16
      %h3 = arith.bitcast %h3_i16 : i16 to f16
      %hw3 = arith.extf %h3 : f16 to f32
      %o3 = arith.bitcast %hw3 : f32 to i32
      %f0 = arith.bitcast %w4 : i32 to f32
      %hn0 = arith.truncf %f0 : f32 to f16
      %hn0_i16 = arith.bitcast %hn0 : f16 to i16
      %o4 = arith.extui %hn0_i16 : i16 to i32
      %f1 = arith.bitcast %w5 : i32 to f32
      %hn1 = arith.truncf %f1 : f32 to f16
      %hn1_i16 = arith.bitcast %hn1 : f16 to i16
      %o5 = arith.extui %hn1_i16 : i16 to i32
      %f2 = arith.bitcast %w6 : i32 to f32
      %hn2 = arith.truncf %f2 : f32 to f16
      %hn2_i16 = arith.bitcast %hn2 : f16 to i16
      %o6 = arith.extui %hn2_i16 : i16 to i32
      %f3 = arith.bitcast %w7 : i32 to f32
      %hn3 = arith.truncf %f3 : f32 to f16
      %hn3_i16 = arith.bitcast %hn3 : f16 to i16
      %o7 = arith.extui %hn3_i16 : i16 to i32
      %f4 = arith.bitcast %w8 : i32 to f32
      %hn4 = arith.truncf %f4 : f32 to f16
      %hn4_i16 = arith.bitcast %hn4 : f16 to i16
      %o8 = arith.extui %hn4_i16 : i16 to i32
      %f5 = arith.bitcast %w9 : i32 to f32
      %hn5 = arith.truncf %f5 : f32 to f16
      %hn5_i16 = arith.bitcast %hn5 : f16 to i16
      %o9 = arith.extui %hn5_i16 : i16 to i32
      memref.store %o0, %out[%i0] : memref<16xi32>
      memref.store %o1, %out[%i1] : memref<16xi32>
      memref.store %o2, %out[%i2] : memref<16xi32>
      memref.store %o3, %out[%i3] : memref<16xi32>
      memref.store %o4, %out[%i4] : memref<16xi32>
      memref.store %o5, %out[%i5] : memref<16xi32>
      memref.store %o6, %out[%i6] : memref<16xi32>
      memref.store %o7, %out[%i7] : memref<16xi32>
      memref.store %o8, %out[%i8] : memref<16xi32>
      memref.store %o9, %out[%i9] : memref<16xi32>
      gpu.terminator
    }
    return
  }
}
)mlir";
      uint32_t in16[16] = {};
      uint32_t out16[16] = {};
      in16[0] = 0x00000001u;  // f16 +min_sub (2^-24)
      in16[1] = 0x00008001u;  // f16 -min_sub
      in16[2] = 0x000003FFu;  // f16 max_sub
      in16[3] = 0x0000FC00u;  // f16 -inf
      in16[4] = 0x33800000u;  // f32 +2^-24
      in16[5] = 0xB3800000u;  // f32 -2^-24
      in16[6] = 0x33000000u;  // f32 0.5 * 2^-24 (RNE -> 0)
      in16[7] = 0x33400000u;  // f32 0.75 * 2^-24 (RNE -> 1)
      in16[8] = 0x33C00000u;  // f32 1.5 * 2^-24 (RNE -> 2)
      in16[9] = 0x7F800000u;  // f32 +inf
      if (runProbe("f16conv", f16ConvMlir, in16, sizeof(in16), out16)) {
        halfOk =
            out16[0] == 0x33800000u && out16[1] == 0xB3800000u && out16[2] == 0x387FC000u &&
            out16[3] == 0xFF800000u && out16[4] == 0x0001u && out16[5] == 0x8001u &&
            out16[6] == 0x0000u && out16[7] == 0x0001u && out16[8] == 0x0002u &&
            out16[9] == 0x7C00u;
      }
    }

    if (basicOk) caps_.hardwareDenormPreserveOps |= kF32BasicArith;
    if (cmpOk) caps_.hardwareDenormPreserveOps |= kF32Cmp;
    if (fmaOk) caps_.hardwareDenormPreserveOps |= kF32Fma;
    if (sqrtOk) caps_.hardwareDenormPreserveOps |= kF32Sqrt;
    if (minMaxOk) caps_.hardwareDenormPreserveOps |= kF32MinMax;
    if (roundOk) caps_.hardwareDenormPreserveOps |= kF32Round;
    if (halfOk) caps_.hardwareDenormPreserveOps |= kF16F32Conv;
    if ((caps_.hardwareDenormPreserveOps & kF32AllArith) == kF32AllArith && (!testHalfConv || halfOk)) {
      caps_.hardwareDenormPreserveMask |= kF32;
      if (testHalfConv && (caps_.denormPreserveMask & kF16) == 0) {
        caps_.hardwareDenormPreserveMask |= kF16;
      }
    }
    sd_printf("VulkanDeviceContext: device=%d denorm probe(f32): basic=%d cmp=%d fma=%d sqrt=%d minmax=%d round=%d halfConv=%d\n",
              deviceId_, basicOk ? 1 : 0, cmpOk ? 1 : 0, fmaOk ? 1 : 0, sqrtOk ? 1 : 0,
              minMaxOk ? 1 : 0, roundOk ? 1 : 0, halfOk ? 1 : 0);
  }

  if (needF64) {
    const std::string f64Mlir = R"mlir(
module {
  func.func @main(%in: memref<16xi64>, %out: memref<16xi64>) {
    %c1 = arith.constant 1 : index
    gpu.launch blocks(%bx, %by, %bz) in (%gx = %c1, %gy = %c1, %gz = %c1)
               threads(%tx, %ty, %tz) in (%lx = %c1, %ly = %c1, %lz = %c1) {
      %i0 = arith.constant 0 : index
      %i1 = arith.constant 1 : index
      %i2 = arith.constant 2 : index
      %i3 = arith.constant 3 : index
      %i4 = arith.constant 4 : index
      %i5 = arith.constant 5 : index
      %i6 = arith.constant 6 : index
      %i7 = arith.constant 7 : index
      %i8 = arith.constant 8 : index
      %i9 = arith.constant 9 : index
      %i10 = arith.constant 10 : index
      %i11 = arith.constant 11 : index
      %i12 = arith.constant 12 : index
      %i13 = arith.constant 13 : index
      %i14 = arith.constant 14 : index
      %w0 = memref.load %in[%i0] : memref<16xi64>
      %w1 = memref.load %in[%i1] : memref<16xi64>
      %w2 = memref.load %in[%i2] : memref<16xi64>
      %w3 = memref.load %in[%i3] : memref<16xi64>
      %w4 = memref.load %in[%i4] : memref<16xi64>
      %w5 = memref.load %in[%i5] : memref<16xi64>
      %w6 = memref.load %in[%i6] : memref<16xi64>
      %w7 = memref.load %in[%i7] : memref<16xi64>
      %w8 = memref.load %in[%i8] : memref<16xi64>
      %w9 = memref.load %in[%i9] : memref<16xi64>
      %min_sub = arith.bitcast %w0 : i64 to f64
      %min_norm = arith.bitcast %w1 : i64 to f64
      %max_sub = arith.bitcast %w2 : i64 to f64
      %two = arith.bitcast %w3 : i64 to f64
      %half = arith.bitcast %w4 : i64 to f64
      %zero = arith.bitcast %w5 : i64 to f64
      %neg_sub = arith.bitcast %w6 : i64 to f64
      %four_sub = arith.bitcast %w7 : i64 to f64
      %f64_f32_min_sub = arith.bitcast %w8 : i64 to f64
      %r0 = arith.addf %min_sub, %min_sub : f64
      %r1 = arith.subf %min_norm, %max_sub : f64
      %r2 = arith.mulf %min_norm, %half : f64
      %r3 = arith.divf %min_norm, %two : f64
      %r4 = arith.divf %min_sub, %min_sub : f64
      %c1_i64 = arith.constant 1 : i64
      %c0_i64 = arith.constant 0 : i64
      %cmp0 = arith.cmpf ogt, %min_sub, %zero : f64
      %cmp1 = arith.cmpf olt, %neg_sub, %zero : f64
      %r5 = arith.select %cmp0, %c1_i64, %c0_i64 : i64
      %r6 = arith.select %cmp1, %c1_i64, %c0_i64 : i64
      %r7 = math.fma %min_norm, %half, %min_sub : f64
      %r8 = math.sqrt %four_sub : f64
      %r9 = arith.maxnumf %min_sub, %zero : f64
      %r10 = arith.minnumf %neg_sub, %zero : f64
      %r11 = math.floor %neg_sub : f64
      %r12 = math.ceil %min_sub : f64
      %r15 = math.roundeven %neg_sub : f64
      %i15 = arith.constant 15 : index
      %w9_32 = arith.trunci %w9 : i64 to i32
      %f32_sub = arith.bitcast %w9_32 : i32 to f32
      %r13 = arith.extf %f32_sub : f32 to f64
      %r14_f32 = arith.truncf %f64_f32_min_sub : f64 to f32
      %r14_i32 = arith.bitcast %r14_f32 : f32 to i32
      %r14 = arith.extui %r14_i32 : i32 to i64
      %o0 = arith.bitcast %r0 : f64 to i64
      %o1 = arith.bitcast %r1 : f64 to i64
      %o2 = arith.bitcast %r2 : f64 to i64
      %o3 = arith.bitcast %r3 : f64 to i64
      %o4 = arith.bitcast %r4 : f64 to i64
      %o7 = arith.bitcast %r7 : f64 to i64
      %o8 = arith.bitcast %r8 : f64 to i64
      %o9 = arith.bitcast %r9 : f64 to i64
      %o10 = arith.bitcast %r10 : f64 to i64
      %o11 = arith.bitcast %r11 : f64 to i64
      %o12 = arith.bitcast %r12 : f64 to i64
      %o13 = arith.bitcast %r13 : f64 to i64
      %o15 = arith.bitcast %r15 : f64 to i64
      memref.store %o0, %out[%i0] : memref<16xi64>
      memref.store %o1, %out[%i1] : memref<16xi64>
      memref.store %o2, %out[%i2] : memref<16xi64>
      memref.store %o3, %out[%i3] : memref<16xi64>
      memref.store %o4, %out[%i4] : memref<16xi64>
      memref.store %r5, %out[%i5] : memref<16xi64>
      memref.store %r6, %out[%i6] : memref<16xi64>
      memref.store %o7, %out[%i7] : memref<16xi64>
      memref.store %o8, %out[%i8] : memref<16xi64>
      memref.store %o9, %out[%i9] : memref<16xi64>
      memref.store %o10, %out[%i10] : memref<16xi64>
      memref.store %o11, %out[%i11] : memref<16xi64>
      memref.store %o12, %out[%i12] : memref<16xi64>
      memref.store %o13, %out[%i13] : memref<16xi64>
      memref.store %r14, %out[%i14] : memref<16xi64>
      memref.store %o15, %out[%i15] : memref<16xi64>
      gpu.terminator
    }
    return
  }
}
)mlir";
    uint64_t in64[16] = {};
    uint64_t out64[16] = {};
    in64[0] = 0x0000000000000001ULL;  // min_sub_f64
    in64[1] = 0x0010000000000000ULL;  // min_norm_f64
    in64[2] = 0x000FFFFFFFFFFFFFULL;  // max_sub_f64
    in64[3] = 0x4000000000000000ULL;  // 2.0
    in64[4] = 0x3FE0000000000000ULL;  // 0.5
    in64[5] = 0x0000000000000000ULL;  // 0.0
    in64[6] = 0x8000000000000001ULL;  // -min_sub_f64
    in64[7] = 0x0000000000000004ULL;  // 2^-1072
    in64[8] = 0x36A0000000000000ULL;  // 2^-149 in f64
    in64[9] = 0x0000000000000001ULL;  // min_sub_f32 bits
    if (runProbe("f64", f64Mlir, in64, sizeof(in64), out64)) {
      const bool basicOk =
          out64[0] == 0x0000000000000002ULL && out64[1] == 0x0000000000000001ULL &&
          out64[2] == 0x0008000000000000ULL && out64[3] == 0x0008000000000000ULL &&
          out64[4] == 0x3FF0000000000000ULL;
      const bool cmpOk =
          (caps_.signedZeroInfNanPreserveMask & kF64) != 0 &&
          out64[5] == 1ULL && out64[6] == 1ULL;
      const bool fmaOk = out64[7] == 0x0008000000000001ULL;
      const bool sqrtOk = out64[8] == 0x1E70000000000000ULL;
      const bool minMaxOk =
          out64[9] == 0x0000000000000001ULL && out64[10] == 0x8000000000000001ULL;
      const bool roundOk =
          out64[11] == 0xBFF0000000000000ULL && out64[12] == 0x3FF0000000000000ULL &&
          out64[15] == 0x8000000000000000ULL;
      const bool convOk =
          out64[13] == 0x36A0000000000000ULL && out64[14] == 0x00000001ULL;
      if (basicOk) caps_.hardwareDenormPreserveOps |= kF64BasicArith;
      if (cmpOk) caps_.hardwareDenormPreserveOps |= kF64Cmp;
      if (fmaOk) caps_.hardwareDenormPreserveOps |= kF64Fma;
      if (sqrtOk) caps_.hardwareDenormPreserveOps |= kF64Sqrt;
      if (minMaxOk) caps_.hardwareDenormPreserveOps |= kF64MinMax;
      if (roundOk) caps_.hardwareDenormPreserveOps |= kF64Round;
      if (convOk) caps_.hardwareDenormPreserveOps |= kF32F64Conv;
      if ((caps_.hardwareDenormPreserveOps & kF64AllArith) == kF64AllArith && convOk) {
        caps_.hardwareDenormPreserveMask |= kF64;
      }
      sd_printf("VulkanDeviceContext: device=%d denorm probe(f64): basic=%d cmp=%d fma=%d sqrt=%d minmax=%d round=%d f32f64Conv=%d\n",
                deviceId_, basicOk ? 1 : 0, cmpOk ? 1 : 0, fmaOk ? 1 : 0, sqrtOk ? 1 : 0,
                minMaxOk ? 1 : 0, roundOk ? 1 : 0, convOk ? 1 : 0);
    }
  }

  sd_printf("VulkanDeviceContext: device=%d hardware denorm probe: driverMask=0x%x probedMask=0x%x probedOps=0x%x effectiveMask=0x%x\n",
            deviceId_, static_cast<unsigned>(caps_.denormPreserveMask),
            static_cast<unsigned>(caps_.hardwareDenormPreserveMask),
            static_cast<unsigned>(caps_.hardwareDenormPreserveOps),
            static_cast<unsigned>(caps_.denormPreserveMask | caps_.hardwareDenormPreserveMask));
#endif
}

// ── initialize ─────────────────────────────────────────────────────────────

bool VulkanDeviceContext::initialize() {
  resetTrackedIdleQueueOrder(deviceId_);
  VulkanDeviceManager& mgr = VulkanDeviceManager::getInstance();
  physicalDevice_ = mgr.getPhysicalDevice(deviceId_);
  if (physicalDevice_ == VK_NULL_HANDLE) return false;

  const VulkanDeviceInfo* deviceInfo = mgr.getDeviceInfo(deviceId_);
  if (deviceInfo == nullptr || deviceInfo->apiVersionRaw == 0) return false;

  // Core feature availability is bounded by both the loader/instance API and
  // the selected physical device API (important on Android and older ICDs).
  uint32_t apiVer = std::min(mgr.negotiatedApiVersion(), deviceInfo->apiVersionRaw);
  caps_.apiVersion = apiVer;

  // ── Enumerate device extensions ─────────────────────────────────────
  std::vector<VkExtensionProperties> availExts;
  VkResult extensionResult = VK_SUCCESS;
  do {
    uint32_t extCount = 0;
    extensionResult = vkEnumerateDeviceExtensionProperties(
        physicalDevice_, nullptr, &extCount, nullptr);
    if (extensionResult != VK_SUCCESS) {
      sd_printf("VulkanDeviceContext: device-extension count failed "
                "device=%d res=%d\n",
                deviceId_, static_cast<int>(extensionResult));
      return false;
    }
    availExts.resize(extCount);
    extensionResult = vkEnumerateDeviceExtensionProperties(
        physicalDevice_, nullptr, &extCount,
        availExts.empty() ? nullptr : availExts.data());
    availExts.resize(extCount);
  } while (extensionResult == VK_INCOMPLETE);
  if (extensionResult != VK_SUCCESS) {
    sd_printf("VulkanDeviceContext: device-extension enumeration failed "
              "device=%d res=%d\n",
              deviceId_, static_cast<int>(extensionResult));
    return false;
  }

  if (apiVer < VK_API_VERSION_1_1) {
    const bool hasStorageBufferStorageClass = std::any_of(
        availExts.begin(), availExts.end(), [](const VkExtensionProperties& ext) {
          return strcmp(
                     ext.extensionName,
                     VK_KHR_STORAGE_BUFFER_STORAGE_CLASS_EXTENSION_NAME) == 0;
        });
    if (!hasStorageBufferStorageClass) {
      sd_printf("VulkanDeviceContext: Vulkan 1.0 device %d lacks required "
                "VK_KHR_storage_buffer_storage_class\n", deviceId_);
      return false;
    }
  }

  std::vector<const char*> enabledExts = selectExtensions(availExts);
  auto extensionEnabled = [&](const char* name) {
    return std::any_of(enabledExts.begin(), enabledExts.end(),
                       [&](const char* enabled) {
                         return strcmp(enabled, name) == 0;
                       });
  };

#ifdef VK_KHR_PORTABILITY_SUBSET_EXTENSION_NAME
  // selectExtensions() above already made enabling this mandatory whenever
  // the ICD advertises it (VUID-VkDeviceCreateInfo-pProperties-04451). None
  // of VkPhysicalDevicePortabilitySubsetFeaturesKHR's restricted features
  // (sampler/image-view/tessellation/event/vertex-stride functionality --
  // see the caps_.portabilitySubset doc comment in VulkanDeviceContext.h)
  // are ever requested or used by this compute-only kernel lane, so no
  // VkDeviceCreateInfo pNext entry is needed for them; this flag only
  // records that the device is a non-conformant implementation for
  // diagnostics and the device-class coverage samples (DeviceProfile.cpp's
  // "vulkan:moltenvk").
  caps_.portabilitySubset = extensionEnabled(VK_KHR_PORTABILITY_SUBSET_EXTENSION_NAME);
#endif

  // Promoted feature structures may only be placed in the pNext chain when
  // provided by the negotiated core version or its enabled device extension.
  const bool hasStorage16FeatureStruct =
      apiVer >= VK_API_VERSION_1_1 ||
      extensionEnabled(VK_KHR_16BIT_STORAGE_EXTENSION_NAME);
  const bool hasFloat16Int8FeatureStruct =
      apiVer >= VK_API_VERSION_1_2 ||
      extensionEnabled(VK_KHR_SHADER_FLOAT16_INT8_EXTENSION_NAME);
#ifdef VK_KHR_8BIT_STORAGE_EXTENSION_NAME
  const bool hasStorage8FeatureStruct =
      apiVer >= VK_API_VERSION_1_2 ||
      extensionEnabled(VK_KHR_8BIT_STORAGE_EXTENSION_NAME);
#else
  const bool hasStorage8FeatureStruct = false;
#endif
#ifdef VK_KHR_SHADER_INTEGER_DOT_PRODUCT_EXTENSION_NAME
  const bool hasIntegerDotFeatureStruct =
      apiVer >= VK_MAKE_VERSION(1, 3, 0) ||
      extensionEnabled(VK_KHR_SHADER_INTEGER_DOT_PRODUCT_EXTENSION_NAME);
#else
  const bool hasIntegerDotFeatureStruct = false;
#endif
  const auto getPhysicalDeviceFeatures2 =
      mgr.physicalDeviceFeatures2Fn();

  // Android's API-24 Vulkan stub does not export Vulkan 1.1 entry points as
  // link-time symbols. Resolve instance commands through the loader so one
  // backend binary remains compatible with API 24 while using 1.1 features
  // when the device and loader actually provide them.
  auto getPhysicalDeviceProperties2 =
      reinterpret_cast<PFN_vkGetPhysicalDeviceProperties2>(
          vkGetInstanceProcAddr(mgr.getInstance_(),
                                "vkGetPhysicalDeviceProperties2"));
  if (getPhysicalDeviceProperties2 == nullptr)
    getPhysicalDeviceProperties2 = reinterpret_cast<PFN_vkGetPhysicalDeviceProperties2>(
        vkGetInstanceProcAddr(mgr.getInstance_(), "vkGetPhysicalDeviceProperties2KHR"));
  const auto getPhysicalDeviceExternalBufferProperties =
      reinterpret_cast<PFN_vkGetPhysicalDeviceExternalBufferProperties>(
          vkGetInstanceProcAddr(
              mgr.getInstance_(),
              "vkGetPhysicalDeviceExternalBufferProperties"));
  const auto getPhysicalDeviceExternalSemaphoreProperties =
      reinterpret_cast<PFN_vkGetPhysicalDeviceExternalSemaphoreProperties>(
          vkGetInstanceProcAddr(
              mgr.getInstance_(),
              "vkGetPhysicalDeviceExternalSemaphoreProperties"));

#ifdef VK_KHR_SHADER_FLOAT_CONTROLS_EXTENSION_NAME
  if (getPhysicalDeviceProperties2 != nullptr &&
      (apiVer >= VK_API_VERSION_1_2 || extensionEnabled(VK_KHR_SHADER_FLOAT_CONTROLS_EXTENSION_NAME))) {
    VkPhysicalDeviceFloatControlsProperties controls{};
    controls.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FLOAT_CONTROLS_PROPERTIES;
    VkPhysicalDeviceProperties2 properties{};
    properties.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
    properties.pNext = &controls;
    getPhysicalDeviceProperties2(physicalDevice_, &properties);
    caps_.denormPreserveMask =
        (controls.shaderDenormPreserveFloat16 ? 1u : 0u) |
        (controls.shaderDenormPreserveFloat32 ? 2u : 0u) |
        (controls.shaderDenormPreserveFloat64 ? 4u : 0u);
    caps_.signedZeroInfNanPreserveMask =
        (controls.shaderSignedZeroInfNanPreserveFloat16 ? 1u : 0u) |
        (controls.shaderSignedZeroInfNanPreserveFloat32 ? 2u : 0u) |
        (controls.shaderSignedZeroInfNanPreserveFloat64 ? 4u : 0u);
  }
#endif

  // ── Find queue families ─────────────────────────────────────────────
  caps_.computeQueueFamily  = findComputeQueueFamily();
  caps_.transferQueueFamily = findTransferQueueFamily(caps_.computeQueueFamily);

  if (caps_.computeQueueFamily == UINT32_MAX) {
    sd_printf("VulkanDeviceContext: device %d has no compute queue family\n", deviceId_);
    return false;
  }

  // ── Query device features ────────────────────────────────────────────
  // Chain feature structs.  Use value-based MLIR guard.
  VkPhysicalDeviceFeatures2 features2 = {};
  features2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;

  VkPhysicalDevice16BitStorageFeatures storage16Features = {};
  storage16Features.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES;

#ifdef VK_KHR_8BIT_STORAGE_EXTENSION_NAME
  VkPhysicalDevice8BitStorageFeatures storage8Features = {};
  storage8Features.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_8BIT_STORAGE_FEATURES;
#endif

  VkPhysicalDeviceShaderFloat16Int8Features fp16int8Features = {};
  fp16int8Features.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES;

#ifdef VK_KHR_SHADER_INTEGER_DOT_PRODUCT_EXTENSION_NAME
  VkPhysicalDeviceShaderIntegerDotProductFeaturesKHR integerDotFeatures = {};
  integerDotFeatures.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_FEATURES_KHR;
#endif

  VkPhysicalDeviceTimelineSemaphoreFeatures timelineFeatures = {};
  timelineFeatures.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_FEATURES;

  const bool queryBufferAddress = apiVer >= VK_API_VERSION_1_2 ||
      extensionEnabled(VK_KHR_BUFFER_DEVICE_ADDRESS_EXTENSION_NAME);
  VkPhysicalDeviceBufferDeviceAddressFeatures addressFeatures{};
  addressFeatures.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES;

  // Query the complete feature chain that may be enabled on this logical
  // device. A physical-device feature is not a backend capability until it is
  // also present in the VkDeviceCreateInfo chain below.
  const bool queryTimeline =
      apiVer >= VK_API_VERSION_1_2 || caps_.timelineSem;
  if (getPhysicalDeviceFeatures2 != nullptr) {
    void** queryTail = &features2.pNext;
    if (hasStorage16FeatureStruct) {
      *queryTail = &storage16Features;
      queryTail = &storage16Features.pNext;
    }
#ifdef VK_KHR_8BIT_STORAGE_EXTENSION_NAME
    if (hasStorage8FeatureStruct) {
      *queryTail = &storage8Features;
      queryTail = &storage8Features.pNext;
    }
#endif
    if (hasFloat16Int8FeatureStruct) {
      *queryTail = &fp16int8Features;
      queryTail = &fp16int8Features.pNext;
    }
    if (queryTimeline) {
      *queryTail = &timelineFeatures;
      queryTail = &timelineFeatures.pNext;
    }
#ifdef VK_KHR_SHADER_INTEGER_DOT_PRODUCT_EXTENSION_NAME
    if (hasIntegerDotFeatureStruct) {
      *queryTail = &integerDotFeatures;
      queryTail = &integerDotFeatures.pNext;
    }
#endif
    if (queryBufferAddress) *queryTail = &addressFeatures;

    getPhysicalDeviceFeatures2(physicalDevice_, &features2);
    caps_.fp16 = hasFloat16Int8FeatureStruct &&
                 fp16int8Features.shaderFloat16 == VK_TRUE;
    caps_.fp64 = features2.features.shaderFloat64 == VK_TRUE;
    caps_.int64 = features2.features.shaderInt64 == VK_TRUE;
    caps_.bufferDeviceAddress = queryBufferAddress && addressFeatures.bufferDeviceAddress == VK_TRUE;
    caps_.int16 = features2.features.shaderInt16 == VK_TRUE;
    caps_.int8 = hasFloat16Int8FeatureStruct &&
                 fp16int8Features.shaderInt8 == VK_TRUE;
    caps_.storage16 = hasStorage16FeatureStruct &&
                      storage16Features.storageBuffer16BitAccess == VK_TRUE;
#ifdef VK_KHR_8BIT_STORAGE_EXTENSION_NAME
    caps_.storage8 = hasStorage8FeatureStruct &&
                     storage8Features.storageBuffer8BitAccess == VK_TRUE;
#endif
#ifdef VK_KHR_SHADER_INTEGER_DOT_PRODUCT_EXTENSION_NAME
    caps_.int8Dot = hasIntegerDotFeatureStruct &&
                    integerDotFeatures.shaderIntegerDotProduct == VK_TRUE;
#endif
    if (queryTimeline) {
      caps_.timelineSem = timelineFeatures.timelineSemaphore == VK_TRUE;
    }
  } else {
    // Vulkan 1.0 without KHR_get_physical_device_properties2 still exposes
    // all core 1.0 features through the legacy query.
    VkPhysicalDeviceFeatures coreFeatures = {};
    vkGetPhysicalDeviceFeatures(physicalDevice_, &coreFeatures);
    caps_.fp64 = coreFeatures.shaderFloat64 == VK_TRUE;
    caps_.int64 = coreFeatures.shaderInt64 == VK_TRUE;
    caps_.int16 = coreFeatures.shaderInt16 == VK_TRUE;
  }

  // The feature mask drops shaderFloat64 before the logical device is created:
  // the device is then created without the feature, every f64 gate (storage
  // admission, f64 compute, SPIR-V and pipeline cache keys) sees it absent,
  // and the backend behaves as on a device that lacks it.
  if (caps_.fp64 && sd::config::VulkanConfig::getInstance().disableShaderFloat64()) {
    caps_.fp64 = false;
    DSP_DIAG(BACKEND, "VulkanDeviceContext: device %d created without shaderFloat64 (feature mask)", deviceId_);
  }

  // Same mask for shaderInt64 (vulkanIsInt64Supported, the 64-bit storage/
  // compute/indexing gate): a device that enables it is forced to run the
  // int64-absent code paths a Mali/Adreno/MoltenVK-class device takes
  // natively, so that class of device gets real test coverage without the
  // hardware.
  if (caps_.int64 && sd::config::VulkanConfig::getInstance().disableShaderInt64()) {
    caps_.int64 = false;
    DSP_DIAG(BACKEND, "VulkanDeviceContext: device %d created without shaderInt64 (feature mask)", deviceId_);
  }

  // Verify that the enabled opaque-FD extension pair supports the exact
  // buffer/semaphore handle types used by peer copies. Extension presence alone
  // is not a capability guarantee.
  if (caps_.externalMemoryFd && caps_.externalSemaphoreFd &&
      getPhysicalDeviceExternalBufferProperties != nullptr &&
      getPhysicalDeviceExternalSemaphoreProperties != nullptr) {
    VkPhysicalDeviceExternalBufferInfo bufferInfo = {};
    bufferInfo.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_BUFFER_INFO;
    bufferInfo.flags = 0;
    bufferInfo.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                       VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                       VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    if (caps_.bufferDeviceAddress) bufferInfo.usage |= VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
    bufferInfo.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT;

    VkExternalBufferProperties bufferProperties = {};
    bufferProperties.sType = VK_STRUCTURE_TYPE_EXTERNAL_BUFFER_PROPERTIES;
    getPhysicalDeviceExternalBufferProperties(
        physicalDevice_, &bufferInfo, &bufferProperties);

    VkPhysicalDeviceExternalSemaphoreInfo semaphoreInfo = {};
    semaphoreInfo.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_SEMAPHORE_INFO;
    semaphoreInfo.handleType =
        VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_FD_BIT;

    VkExternalSemaphoreProperties semaphoreProperties = {};
    semaphoreProperties.sType =
        VK_STRUCTURE_TYPE_EXTERNAL_SEMAPHORE_PROPERTIES;
    getPhysicalDeviceExternalSemaphoreProperties(
        physicalDevice_, &semaphoreInfo, &semaphoreProperties);

    const VkExternalMemoryFeatureFlags memoryFeatures =
        bufferProperties.externalMemoryProperties.externalMemoryFeatures;
    const VkExternalSemaphoreFeatureFlags semaphoreFeatures =
        semaphoreProperties.externalSemaphoreFeatures;
    const bool memoryUsable =
        (memoryFeatures & VK_EXTERNAL_MEMORY_FEATURE_EXPORTABLE_BIT) != 0 &&
        (memoryFeatures & VK_EXTERNAL_MEMORY_FEATURE_IMPORTABLE_BIT) != 0 &&
        (bufferProperties.externalMemoryProperties.compatibleHandleTypes &
         VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT) != 0;
    const bool semaphoreUsable =
        (semaphoreFeatures & VK_EXTERNAL_SEMAPHORE_FEATURE_EXPORTABLE_BIT) != 0 &&
        (semaphoreFeatures & VK_EXTERNAL_SEMAPHORE_FEATURE_IMPORTABLE_BIT) != 0 &&
        (semaphoreProperties.compatibleHandleTypes &
         VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_FD_BIT) != 0;
    if (!memoryUsable || !semaphoreUsable) {
      caps_.externalMemoryFd = false;
      caps_.externalSemaphoreFd = false;
    } else {
      caps_.externalMemoryDedicatedOnly =
          (memoryFeatures &
           VK_EXTERNAL_MEMORY_FEATURE_DEDICATED_ONLY_BIT) != 0;
    }
  } else if (caps_.externalMemoryFd && caps_.externalSemaphoreFd) {
    // The driver advertised peer-copy extensions but its loader did not expose
    // the corresponding capability queries. Treat the optional feature as
    // unavailable rather than making context initialization unsafe.
    caps_.externalMemoryFd = false;
    caps_.externalSemaphoreFd = false;
  }

  // Query subgroup size (Vulkan 1.1+) and, in the same call, the compute
  // dispatch grid limit (VkPhysicalDeviceLimits.maxComputeWorkGroupCount) so
  // bounded-grid kernels (e.g. the token-sampler row sweep) can admission-
  // reject an oversized vocabulary instead of silently truncating it.
  if (apiVer >= VK_API_VERSION_1_1 &&
      getPhysicalDeviceProperties2 != nullptr) {
    VkPhysicalDeviceSubgroupProperties sgProps = {};
    sgProps.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES;
    VkPhysicalDeviceProperties2 props2 = {};
    props2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
    props2.pNext = &sgProps;
    getPhysicalDeviceProperties2(physicalDevice_, &props2);
    caps_.subgroupSize = sgProps.subgroupSize;
    caps_.subgroupSupportedOperations = static_cast<uint32_t>(sgProps.supportedOperations);
    caps_.subgroupSupportedStages = static_cast<uint32_t>(sgProps.supportedStages);
    caps_.maxComputeWorkGroupCount[0] = props2.properties.limits.maxComputeWorkGroupCount[0];
    caps_.maxComputeWorkGroupCount[1] = props2.properties.limits.maxComputeWorkGroupCount[1];
    caps_.maxComputeWorkGroupCount[2] = props2.properties.limits.maxComputeWorkGroupCount[2];
    caps_.maxComputeWorkGroupInvocations =
        props2.properties.limits.maxComputeWorkGroupInvocations;
    caps_.maxComputeWorkGroupSizeX =
        props2.properties.limits.maxComputeWorkGroupSize[0];
    caps_.maxComputeSharedMemorySize =
        props2.properties.limits.maxComputeSharedMemorySize;
    caps_.maxPerStageDescriptorStorageBuffers =
        props2.properties.limits.maxPerStageDescriptorStorageBuffers;
    caps_.maxDescriptorSetStorageBuffers =
        props2.properties.limits.maxDescriptorSetStorageBuffers;
    caps_.maxStorageBufferRange = props2.properties.limits.maxStorageBufferRange;
    caps_.minStorageBufferOffsetAlignment = props2.properties.limits.minStorageBufferOffsetAlignment;
    caps_.maxPushConstantsSize = props2.properties.limits.maxPushConstantsSize;
  } else {
    // Pre-1.1 device or loader without Properties2: fall back to the
    // unconditionally available core query (same struct member, no
    // extension dependency) rather than leaving the limit at the
    // "unknown" sentinel.
    VkPhysicalDeviceProperties coreProps = {};
    vkGetPhysicalDeviceProperties(physicalDevice_, &coreProps);
    caps_.maxComputeWorkGroupCount[0] = coreProps.limits.maxComputeWorkGroupCount[0];
    caps_.maxComputeWorkGroupCount[1] = coreProps.limits.maxComputeWorkGroupCount[1];
    caps_.maxComputeWorkGroupCount[2] = coreProps.limits.maxComputeWorkGroupCount[2];
    caps_.maxComputeWorkGroupInvocations =
        coreProps.limits.maxComputeWorkGroupInvocations;
    caps_.maxComputeWorkGroupSizeX = coreProps.limits.maxComputeWorkGroupSize[0];
    caps_.maxComputeSharedMemorySize = coreProps.limits.maxComputeSharedMemorySize;
    caps_.maxPerStageDescriptorStorageBuffers =
        coreProps.limits.maxPerStageDescriptorStorageBuffers;
    caps_.maxDescriptorSetStorageBuffers =
        coreProps.limits.maxDescriptorSetStorageBuffers;
    caps_.maxStorageBufferRange = coreProps.limits.maxStorageBufferRange;
    caps_.minStorageBufferOffsetAlignment = coreProps.limits.minStorageBufferOffsetAlignment;
    caps_.maxPushConstantsSize = coreProps.limits.maxPushConstantsSize;
  }

#ifdef VK_KHR_maintenance4
  // Maintenance4 properties are queried only when the negotiated core API or
  // the advertised extension provides them. Older devices retain the documented
  // zero (not reported), rather than inventing a maximum buffer size.
  const bool reportsMaintenance4 =
      apiVer >= VK_MAKE_VERSION(1, 3, 0) ||
      std::any_of(availExts.begin(), availExts.end(), [](const VkExtensionProperties& ext) {
        return strcmp(ext.extensionName, VK_KHR_MAINTENANCE_4_EXTENSION_NAME) == 0;
      });
  if (reportsMaintenance4 && getPhysicalDeviceProperties2 != nullptr) {
    VkPhysicalDeviceMaintenance4PropertiesKHR maintenance4{};
    maintenance4.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_4_PROPERTIES_KHR;
    VkPhysicalDeviceProperties2 properties{};
    properties.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
    properties.pNext = &maintenance4;
    getPhysicalDeviceProperties2(physicalDevice_, &properties);
    caps_.maxBufferSize = maintenance4.maxBufferSize;
  }
#endif

  // Memory model: fixed per physical device, so classify it once here and let
  // every replay handle read caps().uma instead of re-querying.
  {
    VkPhysicalDeviceProperties typeProps = {};
    vkGetPhysicalDeviceProperties(physicalDevice_, &typeProps);
    VkPhysicalDeviceMemoryProperties memProps = {};
    vkGetPhysicalDeviceMemoryProperties(physicalDevice_, &memProps);
    caps_.uma = vulkanDeviceIsUma(typeProps.deviceType, memProps);
  }

  // These flags are exactly the features enabled in VkDeviceCreateInfo below
  // (supported AND legal for the negotiated core/extension path); a failed
  // vkCreateDevice discards the context, so caps never outlive a mismatch.
  sd_printf("VulkanDeviceContext: device=%d fp16=%s storage16=%s storage8=%s fp64=%s int64=%s int8=%s int16=%s timeline=%s externalPeer=%s subgroup=%u\n",
            deviceId_,
            caps_.fp16 ? "yes" : "no",
            caps_.storage16 ? "yes" : "no",
            caps_.storage8 ? "yes" : "no",
            caps_.fp64 ? "yes" : "no",
            caps_.int64 ? "yes" : "no",
            caps_.int8 ? "yes" : "no",
            caps_.int16 ? "yes" : "no",
            caps_.timelineSem ? "yes" : "no",
            (caps_.externalMemoryFd && caps_.externalSemaphoreFd) ? "yes" : "no",
            caps_.subgroupSize);

  // ── Build VkDeviceCreateInfo ─────────────────────────────────────────
  float priority = 1.0f;
  std::vector<VkDeviceQueueCreateInfo> queueInfos;

  VkDeviceQueueCreateInfo computeQI = {};
  computeQI.sType            = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
  computeQI.queueFamilyIndex = caps_.computeQueueFamily;
  computeQI.queueCount       = 1;
  computeQI.pQueuePriorities = &priority;
  queueInfos.push_back(computeQI);

  if (caps_.transferQueueFamily != UINT32_MAX &&
      caps_.transferQueueFamily != caps_.computeQueueFamily) {
    VkDeviceQueueCreateInfo transferQI = {};
    transferQI.sType            = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    transferQI.queueFamilyIndex = caps_.transferQueueFamily;
    transferQI.queueCount       = 1;
    transferQI.pQueuePriorities = &priority;
    queueInfos.push_back(transferQI);
  }

  // Feature enablement structs for the logical device.
  VkPhysicalDeviceFeatures2 enableFeatures2 = {};
  enableFeatures2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
  enableFeatures2.features.shaderFloat64 = caps_.fp64 ? VK_TRUE : VK_FALSE;
  enableFeatures2.features.shaderInt64 = caps_.int64 ? VK_TRUE : VK_FALSE;
  enableFeatures2.features.shaderInt16 = caps_.int16 ? VK_TRUE : VK_FALSE;

  VkPhysicalDevice16BitStorageFeatures enableStorage16 = {};
  enableStorage16.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES;
  enableStorage16.storageBuffer16BitAccess = caps_.storage16 ? VK_TRUE : VK_FALSE;

#ifdef VK_KHR_8BIT_STORAGE_EXTENSION_NAME
  VkPhysicalDevice8BitStorageFeatures enableStorage8 = {};
  enableStorage8.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_8BIT_STORAGE_FEATURES;
  enableStorage8.storageBuffer8BitAccess = caps_.storage8 ? VK_TRUE : VK_FALSE;
#endif

  VkPhysicalDeviceShaderFloat16Int8Features enableFp16 = {};
  enableFp16.sType          = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES;
  enableFp16.shaderFloat16  = caps_.fp16 ? VK_TRUE : VK_FALSE;
  enableFp16.shaderInt8     = caps_.int8 ? VK_TRUE : VK_FALSE;

  VkPhysicalDeviceTimelineSemaphoreFeatures enableTimeline = {};
  enableTimeline.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_FEATURES;
  enableTimeline.timelineSemaphore = caps_.timelineSem ? VK_TRUE : VK_FALSE;

#ifdef VK_KHR_SHADER_INTEGER_DOT_PRODUCT_EXTENSION_NAME
  VkPhysicalDeviceShaderIntegerDotProductFeaturesKHR enableIntegerDot = {};
  enableIntegerDot.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_FEATURES_KHR;
  enableIntegerDot.shaderIntegerDotProduct = caps_.int8Dot ? VK_TRUE : VK_FALSE;
#endif

  VkPhysicalDeviceBufferDeviceAddressFeatures enableAddress{};
  enableAddress.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES;
  enableAddress.bufferDeviceAddress = caps_.bufferDeviceAddress ? VK_TRUE : VK_FALSE;

  VkDeviceCreateInfo devCI = {};
  devCI.sType                   = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
  devCI.queueCreateInfoCount    = static_cast<uint32_t>(queueInfos.size());
  devCI.pQueueCreateInfos       = queueInfos.data();
  devCI.enabledExtensionCount   = static_cast<uint32_t>(enabledExts.size());
  devCI.ppEnabledExtensionNames = enabledExts.empty() ? nullptr : enabledExts.data();
  devCI.enabledLayerCount       = 0;

  // Enable exactly the features reported through VulkanDeviceCaps, using
  // only feature structures legal for the negotiated core/extension path.
  VkPhysicalDeviceFeatures enableCoreFeatures = {};
  enableCoreFeatures.shaderFloat64 = caps_.fp64 ? VK_TRUE : VK_FALSE;
  enableCoreFeatures.shaderInt64 = caps_.int64 ? VK_TRUE : VK_FALSE;
  enableCoreFeatures.shaderInt16 = caps_.int16 ? VK_TRUE : VK_FALSE;
  if (getPhysicalDeviceFeatures2 != nullptr) {
    devCI.pNext = &enableFeatures2;
    void** enableTail = &enableFeatures2.pNext;
    if (hasStorage16FeatureStruct) {
      *enableTail = &enableStorage16;
      enableTail = &enableStorage16.pNext;
    }
#ifdef VK_KHR_8BIT_STORAGE_EXTENSION_NAME
    if (hasStorage8FeatureStruct) {
      *enableTail = &enableStorage8;
      enableTail = &enableStorage8.pNext;
    }
#endif
    if (hasFloat16Int8FeatureStruct) {
      *enableTail = &enableFp16;
      enableTail = &enableFp16.pNext;
    }
    if (caps_.timelineSem) {
      *enableTail = &enableTimeline;
      enableTail = &enableTimeline.pNext;
    }
#ifdef VK_KHR_SHADER_INTEGER_DOT_PRODUCT_EXTENSION_NAME
    if (hasIntegerDotFeatureStruct) {
      *enableTail = &enableIntegerDot;
      enableTail = &enableIntegerDot.pNext;
    }
#endif
    if (caps_.bufferDeviceAddress) *enableTail = &enableAddress;
  } else {
    devCI.pEnabledFeatures = &enableCoreFeatures;
  }

  VkResult res = vkCreateDevice(physicalDevice_, &devCI, nullptr, &device_);
  if (res != VK_SUCCESS) {
    sd_printf("VulkanDeviceContext: vkCreateDevice failed device=%d res=%d\n",
              deviceId_, static_cast<int>(res));
    return false;
  }

  if (caps_.bufferDeviceAddress) {
    bufferDeviceAddressFn_ = reinterpret_cast<PFN_vkGetBufferDeviceAddress>(
        vkGetDeviceProcAddr(device_, apiVer >= VK_API_VERSION_1_2
                                       ? "vkGetBufferDeviceAddress" : "vkGetBufferDeviceAddressKHR"));
    if (bufferDeviceAddressFn_ == nullptr) {
      sd_printf("VulkanDeviceContext: device %d enabled buffer addresses but has no address entry point\n", deviceId_);
      return false;
    }
    // Verify that vkGetBufferDeviceAddress reflects the VkBindBufferMemory offset
    // for suballocated buffers. Drivers that return the VkDeviceMemory base without
    // adding memoryOffset (e.g. Mesa 22.1.x lavapipe) corrupt every suballocated BDA
    // read/write; disable BDA so dispatch cleanly uses storage buffer descriptors.
    VkBufferCreateInfo probeCI = {};
    probeCI.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    probeCI.size = 64;
    probeCI.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
    probeCI.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    VkBuffer probeBuf0 = VK_NULL_HANDLE;
    VkBuffer probeBuf1 = VK_NULL_HANDLE;
    VkDeviceMemory probeMem = VK_NULL_HANDLE;
    bool bdaSuballocOk = false;
    if (vkCreateBuffer(device_, &probeCI, nullptr, &probeBuf0) == VK_SUCCESS &&
        vkCreateBuffer(device_, &probeCI, nullptr, &probeBuf1) == VK_SUCCESS) {
      VkMemoryRequirements req = {};
      vkGetBufferMemoryRequirements(device_, probeBuf0, &req);
      const VkDeviceSize align = std::max<VkDeviceSize>(
          256, std::max<VkDeviceSize>(req.alignment, caps_.minStorageBufferOffsetAlignment));
      const VkDeviceSize offset1 = ((req.size + align - 1) / align) * align;
      const VkDeviceSize totalSize = offset1 + req.size;
      VkPhysicalDeviceMemoryProperties memProps = {};
      vkGetPhysicalDeviceMemoryProperties(physicalDevice_, &memProps);
      uint32_t memTypeIndex = UINT32_MAX;
      for (uint32_t i = 0; i < memProps.memoryTypeCount; ++i) {
        if ((req.memoryTypeBits & (1u << i)) != 0 &&
            (memProps.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) != 0) {
          memTypeIndex = i;
          break;
        }
      }
      if (memTypeIndex == UINT32_MAX) {
        for (uint32_t i = 0; i < memProps.memoryTypeCount; ++i) {
          if ((req.memoryTypeBits & (1u << i)) != 0) {
            memTypeIndex = i;
            break;
          }
        }
      }
      if (memTypeIndex != UINT32_MAX) {
        VkMemoryAllocateFlagsInfo flagsInfo = {};
        flagsInfo.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO;
        flagsInfo.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
        VkMemoryAllocateInfo allocInfo = {};
        allocInfo.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        allocInfo.pNext = &flagsInfo;
        allocInfo.allocationSize = totalSize;
        allocInfo.memoryTypeIndex = memTypeIndex;
        if (vkAllocateMemory(device_, &allocInfo, nullptr, &probeMem) == VK_SUCCESS &&
            vkBindBufferMemory(device_, probeBuf0, probeMem, 0) == VK_SUCCESS &&
            vkBindBufferMemory(device_, probeBuf1, probeMem, offset1) == VK_SUCCESS) {
          VkBufferDeviceAddressInfo addrInfo0 = {};
          addrInfo0.sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO;
          addrInfo0.buffer = probeBuf0;
          VkBufferDeviceAddressInfo addrInfo1 = {};
          addrInfo1.sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO;
          addrInfo1.buffer = probeBuf1;
          const VkDeviceAddress addr0 = bufferDeviceAddressFn_(device_, &addrInfo0);
          const VkDeviceAddress addr1 = bufferDeviceAddressFn_(device_, &addrInfo1);
          if (addr0 != 0 && addr1 == addr0 + offset1) {
            bdaSuballocOk = true;
          } else {
            sd_printf(
                "VulkanDeviceContext: device %d vkGetBufferDeviceAddress ignores suballocation offset "
                "(addr0=0x%llx addr1=0x%llx expectedOffset=%llu); disabling bufferDeviceAddress\n",
                deviceId_, static_cast<unsigned long long>(addr0), static_cast<unsigned long long>(addr1),
                static_cast<unsigned long long>(offset1));
          }
        }
      }
    }
    if (probeBuf1 != VK_NULL_HANDLE) vkDestroyBuffer(device_, probeBuf1, nullptr);
    if (probeBuf0 != VK_NULL_HANDLE) vkDestroyBuffer(device_, probeBuf0, nullptr);
    if (probeMem != VK_NULL_HANDLE) vkFreeMemory(device_, probeMem, nullptr);
    if (!bdaSuballocOk) {
      caps_.bufferDeviceAddress = false;
      bufferDeviceAddressFn_ = nullptr;
    }
  }

  // Resolve timeline entry points through the exact capability enabled above.
  // Vulkan 1.1 extension devices (common on older AMD drivers and Android)
  // expose only the KHR-suffixed symbols; Vulkan 1.2+ exposes the core symbols.
  if (caps_.timelineSem) {
    const bool coreTimeline = apiVer >= VK_API_VERSION_1_2;
    signalSemaphoreFn_ = reinterpret_cast<PFN_vkSignalSemaphore>(
        vkGetDeviceProcAddr(device_,
                            coreTimeline ? "vkSignalSemaphore"
                                         : "vkSignalSemaphoreKHR"));
    waitSemaphoresFn_ = reinterpret_cast<PFN_vkWaitSemaphores>(
        vkGetDeviceProcAddr(device_,
                            coreTimeline ? "vkWaitSemaphores"
                                         : "vkWaitSemaphoresKHR"));
    getSemaphoreCounterValueFn_ =
        reinterpret_cast<PFN_vkGetSemaphoreCounterValue>(
            vkGetDeviceProcAddr(
                device_, coreTimeline ? "vkGetSemaphoreCounterValue"
                                      : "vkGetSemaphoreCounterValueKHR"));
    if (signalSemaphoreFn_ == nullptr || waitSemaphoresFn_ == nullptr ||
        getSemaphoreCounterValueFn_ == nullptr) {
      sd_printf("VulkanDeviceContext: device %d advertises timeline semaphores "
                "but the negotiated %s entry points are unavailable\n",
                deviceId_, coreTimeline ? "Vulkan 1.2 core"
                                        : "VK_KHR_timeline_semaphore");
      return false;
    }
  }

  if (caps_.externalMemoryFd && caps_.externalSemaphoreFd) {
    getMemoryFdFn_ = reinterpret_cast<PFN_vkGetMemoryFdKHR>(
        vkGetDeviceProcAddr(device_, "vkGetMemoryFdKHR"));
    getMemoryFdPropertiesFn_ =
        reinterpret_cast<PFN_vkGetMemoryFdPropertiesKHR>(
            vkGetDeviceProcAddr(device_, "vkGetMemoryFdPropertiesKHR"));
    getSemaphoreFdFn_ = reinterpret_cast<PFN_vkGetSemaphoreFdKHR>(
        vkGetDeviceProcAddr(device_, "vkGetSemaphoreFdKHR"));
    importSemaphoreFdFn_ =
        reinterpret_cast<PFN_vkImportSemaphoreFdKHR>(
            vkGetDeviceProcAddr(device_, "vkImportSemaphoreFdKHR"));
    if (getMemoryFdFn_ == nullptr || getMemoryFdPropertiesFn_ == nullptr ||
        getSemaphoreFdFn_ == nullptr || importSemaphoreFdFn_ == nullptr) {
      sd_printf("VulkanDeviceContext: device %d enabled external FD sharing "
                "but one or more device entry points are unavailable; "
                "cross-device copy is disabled\n",
                deviceId_);
      caps_.externalMemoryFd = false;
      caps_.externalSemaphoreFd = false;
      getMemoryFdFn_ = nullptr;
      getMemoryFdPropertiesFn_ = nullptr;
      getSemaphoreFdFn_ = nullptr;
      importSemaphoreFdFn_ = nullptr;
    }
  }

  // ── Get queues ────────────────────────────────────────────────────────
  vkGetDeviceQueue(device_, caps_.computeQueueFamily, 0, &computeQueue_);
  if (caps_.transferQueueFamily != UINT32_MAX &&
      caps_.transferQueueFamily != caps_.computeQueueFamily) {
    vkGetDeviceQueue(device_, caps_.transferQueueFamily, 0, &transferQueue_);
  }

  // ── Create descriptor pool arena ──────────────────────────────────────
  {
    std::vector<VkDescriptorPoolSize> poolSizes = {
      { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1024 },
      { VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 256  },
    };
    VkDescriptorPoolCreateInfo dpCI = {};
    dpCI.sType         = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    dpCI.maxSets       = 512;
    dpCI.poolSizeCount = static_cast<uint32_t>(poolSizes.size());
    dpCI.pPoolSizes    = poolSizes.data();
    dpCI.flags         = VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT;
    if (vkCreateDescriptorPool(device_, &dpCI, nullptr, &descriptorPool_) != VK_SUCCESS) {
      sd_printf("VulkanDeviceContext: vkCreateDescriptorPool failed device=%d\n", deviceId_);
      // Non-fatal: descriptorPool_ stays VK_NULL_HANDLE, and
      // allocateDescriptorSets()/freeDescriptorSets() both reject a null
      // pool with VK_ERROR_INITIALIZATION_FAILED.
    }
  }

  // ── Create pipeline cache ─────────────────────────────────────────────
  {
    // In-memory only: persistence is per pipeline (Tier-2 pipeline binaries,
    // VulkanPipelineCache::createComputePipeline, ADR 0115). This cache serves
    // pipeline creation when those binaries are off.
    VkPipelineCacheCreateInfo pcCI = {};
    pcCI.sType = VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO;
    if (vkCreatePipelineCache(device_, &pcCI, nullptr, &pipelineCache_) != VK_SUCCESS) {
      pipelineCache_ = VK_NULL_HANDLE;
      sd_printf("VulkanDeviceContext: vkCreatePipelineCache failed device=%d\n", deviceId_);
    }
  }

  // Empirically probe raw-hardware subnormal preservation for any hardware float
  // width whose driver-declared shaderDenormPreserve bit is clear, before
  // constructing shaderPipelineCache_ so lowered shaders see the probed mask.
  probeHardwareDenormPreservation();

  // Native eager kernels and offline bundle dispatch share one shader
  // pipeline cache for the lifetime of this logical device. MLIR compilation
  // is optional; precompiled SPIR-V loading remains available on mobile.
  shaderPipelineCache_ =
      std::make_unique<VulkanPipelineCache>(device_, physicalDevice_, caps_,
                                            deviceId_, pipelineCache_);

  // ── Create timeline semaphore (ordering spine) ────────────────────────
  if (caps_.timelineSem) {
    VkSemaphoreTypeCreateInfo semTypeCI = {};
    semTypeCI.sType         = VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO;
    semTypeCI.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
    semTypeCI.initialValue  = 0;

    VkSemaphoreCreateInfo semCI = {};
    semCI.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
    semCI.pNext = &semTypeCI;

    VkResult timelineResult =
        vkCreateSemaphore(device_, &semCI, nullptr, &timelineSemaphore_);
    if (timelineResult != VK_SUCCESS) {
      sd_printf("VulkanDeviceContext: vkCreateSemaphore (timeline) failed "
                "device=%d res=%d\n",
                deviceId_, static_cast<int>(timelineResult));
      return false;
    }
    sd_printf("VulkanDeviceContext: timeline semaphore created device=%d\n",
              deviceId_);

    // Queue-signalled timeline for deferred step batches (CUDA in-order
    // stream analog): one counter per device proves completion of every batch
    // through a value without a per-submission fence.
    VkResult submissionResult =
        vkCreateSemaphore(device_, &semCI, nullptr, &submissionTimeline_);
    if (submissionResult != VK_SUCCESS) {
      sd_printf("VulkanDeviceContext: vkCreateSemaphore (submission timeline) "
                "failed device=%d res=%d\n",
                deviceId_, static_cast<int>(submissionResult));
      return false;
    }
  }

  // The device the central dispatcher admits this context's slots against
  // (kernelspec/DeviceProfile.h): the capabilities just enabled, as a value.
  {
    VkPhysicalDeviceProperties identity = {};
    vkGetPhysicalDeviceProperties(physicalDevice_, &identity);
    profile_ = vulkanDeviceProfile(deviceId_, identity, caps_);
    kernelspec::registerDeviceProfile(kernelspec::kEngineVulkan, profile_);
  }

  sd_printf("VulkanDeviceContext: initialized device=%d extCount=%zu transferQueue=%s timeline=%s\n",
            deviceId_,
            enabledExts.size(),
            transferQueue_ != VK_NULL_HANDLE ? "dedicated" : "compute-shared",
            timelineSemaphore_ != VK_NULL_HANDLE ? "yes" : "no");
  return true;
}

// ── destroy ────────────────────────────────────────────────────────────────

extern void vulkanPipelineCacheBeginShutdown(VulkanPipelineCache* cache);
extern bool vulkanPipelineCacheTeardownTimedOut(int deviceId);
extern void vulkanPipelineCacheClearTeardownTimedOut(int deviceId);
extern void vulkanSegmentRecorderDrainDescriptorPools(VkDevice dev);

void VulkanDeviceContext::destroy() {
  if (device_ == VK_NULL_HANDLE) return;
  // Attribute the whole release path, including cache/retirement callbacks,
  // not only the final device-idle wait. Nested teardown scopes count once.
  VulkanTeardownWaitScope teardownScope;

  // Signal shaderPipelineCache_ shutting-down BEFORE draining the queue so any
  // concurrent acquire() aborts immediately at its next checkpoint instead of
  // starting a new multi-second MLIR/driver compile during SIGTERM shutdown.
  vulkanPipelineCacheClearTeardownTimedOut(deviceId_);
  if (shaderPipelineCache_) {
    vulkanPipelineCacheBeginShutdown(shaderPipelineCache_.get());
  }

  // A still-pending deferred batch holds work that was logically enqueued:
  // put it on the queue so the idle wait below covers it.
  (void)flushDeferredSubmission();

  {
    // The counted device-idle wait makes context destruction safe.
    noteHostWait();
    std::lock_guard<std::mutex> queueLock(computeQueueMtx_);
    VkResult idleResult = vkDeviceWaitIdle(device_);
    if (idleResult != VK_SUCCESS) {
      sd_printf("VulkanDeviceContext::destroy: vkDeviceWaitIdle failed "
                "device=%d res=%d\n",
                deviceId_, static_cast<int>(idleResult));
    }
  }
  resetTrackedIdleQueueOrder(deviceId_);

  // Free all per-thread command pools.
  {
    std::lock_guard<std::mutex> lk(cmdPoolMtx_);
    for (auto& [tid, pool] : cmdPools_) {
      if (pool != VK_NULL_HANDLE) vkDestroyCommandPool(device_, pool, nullptr);
    }
    cmdPools_.clear();
  }

  {
    std::lock_guard<std::mutex> fenceLock(unresolvedFenceMtx_);
    for (VkFence fence : unresolvedFences_) {
      if (fence != VK_NULL_HANDLE) vkDestroyFence(device_, fence, nullptr);
    }
    unresolvedFences_.clear();
  }

  // Drain any pooled VulkanSegmentRecorder descriptor pools for this VkDevice.
  vulkanSegmentRecorderDrainDescriptorPools(device_);

  shaderPipelineCache_.reset();

  // If ~VulkanPipelineCache() timed out waiting for a live thread stuck inside
  // MLIR lowering or vkCreateComputePipelines(), skip vkDestroyPipelineCache /
  // vkDestroyDevice so we do not destroy the logical device out from under the
  // compiling thread during process shutdown.
  if (vulkanPipelineCacheTeardownTimedOut(deviceId_)) {
    sd_printf("VulkanDeviceContext::destroy: skipping vkDestroyDevice for device=%d "
              "because shader pipeline cache shutdown drain timed out.\n",
              deviceId_);
    timelineSemaphore_ = VK_NULL_HANDLE;
    submissionTimeline_ = VK_NULL_HANDLE;
    pipelineCache_ = VK_NULL_HANDLE;
    {
      std::lock_guard<std::mutex> descriptorLock(descriptorPoolMtx_);
      descriptorPool_ = VK_NULL_HANDLE;
    }
    device_ = VK_NULL_HANDLE;
    signalSemaphoreFn_ = nullptr;
    waitSemaphoresFn_ = nullptr;
    getSemaphoreCounterValueFn_ = nullptr;
    return;
  }

  if (timelineSemaphore_ != VK_NULL_HANDLE) {
    vkDestroySemaphore(device_, timelineSemaphore_, nullptr);
    timelineSemaphore_ = VK_NULL_HANDLE;
  }
  if (submissionTimeline_ != VK_NULL_HANDLE) {
    vkDestroySemaphore(device_, submissionTimeline_, nullptr);
    submissionTimeline_ = VK_NULL_HANDLE;
  }
  if (pipelineCache_ != VK_NULL_HANDLE) {
    vkDestroyPipelineCache(device_, pipelineCache_, nullptr);
    pipelineCache_ = VK_NULL_HANDLE;
  }
  {
    std::lock_guard<std::mutex> descriptorLock(descriptorPoolMtx_);
    if (descriptorPool_ != VK_NULL_HANDLE) {
      vkDestroyDescriptorPool(device_, descriptorPool_, nullptr);
      descriptorPool_ = VK_NULL_HANDLE;
    }
  }

  vkDestroyDevice(device_, nullptr);
  device_ = VK_NULL_HANDLE;
  signalSemaphoreFn_ = nullptr;
  waitSemaphoresFn_ = nullptr;
  getSemaphoreCounterValueFn_ = nullptr;
  getMemoryFdFn_ = nullptr;
  getMemoryFdPropertiesFn_ = nullptr;
  getSemaphoreFdFn_ = nullptr;
  importSemaphoreFdFn_ = nullptr;
}

extern void vulkanEagerFlushBatchesForDevice(int deviceId);
extern void vulkanFlushTransferBatchesForDevice(int deviceId);

namespace {
std::atomic<int> g_totalDeferredDepth{0};

struct DeferredDepthTls {
  int depthDev0 = 0;
  std::unordered_map<int, int> extra;

  ~DeferredDepthTls() {
    int total = depthDev0;
    for (const auto& kv : extra) {
      if (kv.second > 0) total += kv.second;
    }
    if (total > 0) {
      g_totalDeferredDepth.fetch_sub(total, std::memory_order_relaxed);
    }
  }
};

thread_local DeferredDepthTls g_deferredDepthTls;

inline void incrementDeferredDepthTls(int deviceId) {
  if (deviceId == 0) {
    ++g_deferredDepthTls.depthDev0;
  } else {
    ++g_deferredDepthTls.extra[deviceId];
  }
  g_totalDeferredDepth.fetch_add(1, std::memory_order_relaxed);
}

inline void decrementDeferredDepthTls(int deviceId) {
  if (deviceId == 0) {
    if (g_deferredDepthTls.depthDev0 > 0) {
      --g_deferredDepthTls.depthDev0;
      g_totalDeferredDepth.fetch_sub(1, std::memory_order_relaxed);
    }
    return;
  }
  auto it = g_deferredDepthTls.extra.find(deviceId);
  if (it != g_deferredDepthTls.extra.end() && it->second > 0) {
    --it->second;
    g_totalDeferredDepth.fetch_sub(1, std::memory_order_relaxed);
  }
}

inline void clearDeferredDepthTls(int deviceId) {
  if (deviceId == 0) {
    const int prev = g_deferredDepthTls.depthDev0;
    if (prev > 0) {
      g_deferredDepthTls.depthDev0 = 0;
      g_totalDeferredDepth.fetch_sub(prev, std::memory_order_relaxed);
    }
    return;
  }
  auto it = g_deferredDepthTls.extra.find(deviceId);
  if (it != g_deferredDepthTls.extra.end() && it->second > 0) {
    const int prev = it->second;
    it->second = 0;
    g_totalDeferredDepth.fetch_sub(prev, std::memory_order_relaxed);
  }
}
}  // namespace

bool vulkanDeviceDeferredActiveOnThisThread(int deviceId) {
  if (g_totalDeferredDepth.load(std::memory_order_relaxed) == 0) return false;
  if (deviceId == 0) return g_deferredDepthTls.depthDev0 > 0;
  auto it = g_deferredDepthTls.extra.find(deviceId);
  return it != g_deferredDepthTls.extra.end() && it->second > 0;
}

bool vulkanDeviceComputeKnownIdle(int deviceId, uint64_t latestOrder) {
  return deviceId >= 0 && deviceId < kMaxTrackedIdleDevices &&
         latestOrder == g_lastIdleQueueOrder[deviceId].load(std::memory_order_acquire);
}

void vulkanDeviceNoteQueueOrderCompleted(int deviceId, uint64_t completedOrder) {
  advanceTrackedIdleQueueOrder(deviceId, completedOrder);
}

bool vulkanDeviceHasDeferredPending(int deviceId) {
  return deviceId >= 0 && deviceId < kMaxTrackedIdleDevices &&
         g_deferredPendingByDevice[deviceId].load(std::memory_order_acquire);
}

// ── Canonical queue synchronization ────────────────────────────────────────

VkResult VulkanDeviceContext::submitCompute(
    uint32_t submitCount, const VkSubmitInfo* submitInfos, VkFence fence,
    uint64_t* queueOrder) {
  if (computeQueue_ == VK_NULL_HANDLE || submitCount == 0 ||
      submitInfos == nullptr) {
    return VK_ERROR_INITIALIZATION_FAILED;
  }
  // A lost device (driver-reported or injected) accepts no further work.
  if (isLost()) return VK_ERROR_DEVICE_LOST;
  vulkanFlushTransferBatchesForDevice(deviceId_);
  vulkanEagerFlushBatchesForDevice(deviceId_);
  vulkanFlushTransferBatchesForDevice(deviceId_);
  for (;;) {
    if (deferredPending_.load(std::memory_order_acquire)) {
      // Work deferred earlier was logically enqueued first: it must reach the
      // queue before this submission (queue order is the stream order).
      std::lock_guard<std::mutex> deferredLock(deferredMtx_);
      const VkResult flushed = flushDeferredLocked();
      if (flushed != VK_SUCCESS) return flushed;
      std::lock_guard<std::mutex> queueLock(computeQueueMtx_);
      const uint64_t ticket =
          queueOrderTicket_.fetch_add(1, std::memory_order_acq_rel) + 1;
      if (queueOrder != nullptr) *queueOrder = ticket;
      queueSubmitCount_.fetch_add(1, std::memory_order_relaxed);
      return vkQueueSubmit(computeQueue_, submitCount, submitInfos, fence);
    }
    std::lock_guard<std::mutex> queueLock(computeQueueMtx_);
    // deferSubmission publishes deferredPending_ under this lock: re-check so
    // a batch entry that already holds an earlier ticket is flushed first.
    if (deferredPending_.load(std::memory_order_acquire)) continue;
    const uint64_t ticket =
        queueOrderTicket_.fetch_add(1, std::memory_order_acq_rel) + 1;
    if (queueOrder != nullptr) *queueOrder = ticket;
    queueSubmitCount_.fetch_add(1, std::memory_order_relaxed);
    return vkQueueSubmit(computeQueue_, submitCount, submitInfos, fence);
  }
}

VkResult VulkanDeviceContext::waitComputeIdle() {
  if (computeQueue_ == VK_NULL_HANDLE) {
    return VK_ERROR_INITIALIZATION_FAILED;
  }
  if (isLost()) return VK_ERROR_DEVICE_LOST;
  // "Idle" must include deferred work the queue has not seen yet.
  const VkResult flushed = flushDeferredSubmission();
  if (flushed != VK_SUCCESS) return flushed;
  std::lock_guard<std::mutex> queueLock(computeQueueMtx_);
  const uint64_t latest = queueOrderTicket_.load(std::memory_order_acquire);
  if (deviceId_ >= 0 && deviceId_ < kMaxTrackedIdleDevices &&
      !deferredPending_.load(std::memory_order_acquire) &&
      latest == g_lastIdleQueueOrder[deviceId_].load(std::memory_order_acquire)) {
    return VK_SUCCESS;
  }
  noteHostWait();
  const VkResult result = vkQueueWaitIdle(computeQueue_);
  if (result == VK_SUCCESS && deviceId_ >= 0 && deviceId_ < kMaxTrackedIdleDevices &&
      !deferredPending_.load(std::memory_order_acquire)) {
    g_lastIdleQueueOrder[deviceId_].store(latest, std::memory_order_release);
  }
  return result;
}

VkResult VulkanDeviceContext::waitDeviceIdleForTeardown() {
  if (device_ == VK_NULL_HANDLE) return VK_ERROR_INITIALIZATION_FAILED;
  // Deferred entries must reach the queue first or "idle" proves nothing; a
  // lost context drops them (recorded as failed submissions) instead.
  (void)flushDeferredSubmission();
  // A counted, teardown-attributed host wait (suspend's per-device drain).
  VulkanTeardownWaitScope teardownScope;
  noteHostWait();
  std::lock_guard<std::mutex> queueLock(computeQueueMtx_);
  const VkResult result = vkDeviceWaitIdle(device_);
  if (result == VK_ERROR_DEVICE_LOST) markLost();
  return result;
}

// ── Deferred step submission ───────────────────────────────────────────────

bool VulkanDeviceContext::beginDeferredSubmission() {
  if (submissionTimeline_ == VK_NULL_HANDLE || computeQueue_ == VK_NULL_HANDLE ||
      isLost()) {
    return false;
  }
  const std::thread::id self = std::this_thread::get_id();
  std::lock_guard<std::mutex> deferredLock(deferredMtx_);
  if (deferredDepth_ == 0) {
    deferredOwner_ = self;
    deferredDepth_ = 1;
    deferredWindowActive_.store(true, std::memory_order_release);
    incrementDeferredDepthTls(deviceId_);
    return true;
  }
  if (deferredOwner_ != self) return false;
  ++deferredDepth_;
  incrementDeferredDepthTls(deviceId_);
  return true;
}

bool VulkanDeviceContext::rejectNextDeferredSubmitForTesting(VkResult result) {
  std::lock_guard<std::mutex> deferredLock(deferredMtx_);
  if (deferredDepth_ <= 0 || deferredOwner_ != std::this_thread::get_id() || isLost()) return false;
  // This seam models a rejected submission on a healthy device. Device-loss
  // tests use the existing markLost contract, not this reversible failure.
  if (result != VK_SUCCESS && result != VK_ERROR_OUT_OF_HOST_MEMORY &&
      result != VK_ERROR_OUT_OF_DEVICE_MEMORY) return false;
  deferredSubmitTestFailure_ = result;
  return true;
}

VkResult VulkanDeviceContext::endDeferredSubmission() {
  const std::thread::id self = std::this_thread::get_id();
  bool willClose = false;
  {
    std::lock_guard<std::mutex> deferredLock(deferredMtx_);
    if (deferredDepth_ <= 0 || deferredOwner_ != self) return VK_SUCCESS;
    if (deferredDepth_ > 1) {
      --deferredDepth_;
      decrementDeferredDepthTls(deviceId_);
      return VK_SUCCESS;
    }
    willClose = true;
  }
  if (willClose) {
    vulkanFlushTransferBatchesForDevice(deviceId_);
    vulkanEagerFlushBatchesForDevice(deviceId_);
    vulkanFlushTransferBatchesForDevice(deviceId_);
  }
  std::lock_guard<std::mutex> deferredLock(deferredMtx_);
  if (deferredDepth_ <= 0 || deferredOwner_ != self) return VK_SUCCESS;
  if (--deferredDepth_ > 0) {
    decrementDeferredDepthTls(deviceId_);
    return VK_SUCCESS;
  }
  clearDeferredDepthTls(deviceId_);
  deferredOwner_ = std::thread::id();
  deferredWindowActive_.store(false, std::memory_order_release);
  const VkResult result = flushDeferredLocked();
  deferredSubmitTestFailure_ = VK_SUCCESS;
  return result;
}

bool VulkanDeviceContext::deferSubmission(VkCommandBuffer commandBuffer,
                                          uint64_t& value, uint64_t* queueOrder) {
  if (!deferredWindowActive_.load(std::memory_order_acquire)) return false;
  const std::thread::id self = std::this_thread::get_id();
  std::lock_guard<std::mutex> deferredLock(deferredMtx_);
  if (deferredDepth_ <= 0 || deferredOwner_ != self || isLost()) return false;
  if (!deferredBatchOpen_) {
    deferredBatchValue_ = ++lastSubmissionValue_;
    deferredBatchOpen_ = true;
  }
  if (commandBuffer != VK_NULL_HANDLE) {
    deferredCommandBuffers_.push_back(commandBuffer);
  }
  value = deferredBatchValue_;
  deferredEntryCount_.fetch_add(1, std::memory_order_relaxed);
  {
    // Ticket and pending flag together under the queue lock: any direct
    // submission that takes a later ticket sees the flag and flushes this
    // batch ahead of itself, so ticket order stays queue order.
    std::lock_guard<std::mutex> queueLock(computeQueueMtx_);
    const uint64_t ticket =
        queueOrderTicket_.fetch_add(1, std::memory_order_acq_rel) + 1;
    if (queueOrder != nullptr) *queueOrder = ticket;
    deferredPending_.store(true, std::memory_order_release);
    if (deviceId_ >= 0 && deviceId_ < kMaxTrackedIdleDevices) {
      g_deferredPendingByDevice[deviceId_].store(true, std::memory_order_release);
    }
  }
  return true;
}

VkResult VulkanDeviceContext::flushDeferredLocked() {
  if (!deferredBatchOpen_) return VK_SUCCESS;
  const uint64_t value = deferredBatchValue_;

  VkTimelineSemaphoreSubmitInfo timelineInfo = {};
  timelineInfo.sType = VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO;
  timelineInfo.signalSemaphoreValueCount = 1;
  timelineInfo.pSignalSemaphoreValues = &value;

  // One VkSubmitInfo, command buffers in enqueue order: Vulkan executes them
  // in submission order and pipeline barriers recorded in a later buffer
  // cover writes from earlier ones, exactly like kernels on one CUDA stream.
  VkSubmitInfo submitInfo = {};
  submitInfo.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
  submitInfo.pNext = &timelineInfo;
  submitInfo.commandBufferCount =
      static_cast<uint32_t>(deferredCommandBuffers_.size());
  submitInfo.pCommandBuffers =
      deferredCommandBuffers_.empty() ? nullptr : deferredCommandBuffers_.data();
  submitInfo.signalSemaphoreCount = 1;
  submitInfo.pSignalSemaphores = &submissionTimeline_;

  VkResult result = VK_SUCCESS;
  {
    std::lock_guard<std::mutex> queueLock(computeQueueMtx_);
    if (isLost()) {
      // Same outcome as the driver rejecting the batch after a real loss.
      result = VK_ERROR_DEVICE_LOST;
    } else if (deferredSubmitTestFailure_ != VK_SUCCESS) {
      // Exactly the driver's queue-rejection path: commands never reach the
      // queue and the original batch value is recorded failed below. Cleanup
      // still retires resources, but cannot attest execution or device loss.
      result = deferredSubmitTestFailure_;
    } else {
      queueSubmitCount_.fetch_add(1, std::memory_order_relaxed);
      result = vkQueueSubmit(computeQueue_, 1, &submitInfo, VK_NULL_HANDLE);
      if (result == VK_SUCCESS) {
        recordDeferredFlushStamp(
            deviceId_, value, queueOrderTicket_.load(std::memory_order_relaxed));
      }
    }
  }
  deferredSubmitTestFailure_ = VK_SUCCESS;
  deferredFlushCount_.fetch_add(1, std::memory_order_relaxed);
  DSP_DIAG(GRAPH_REPLAY,
           "vulkan_backend STEP_SUBMIT device=%d value=%llu command_buffers=%zu result=%d",
           deviceId_, static_cast<unsigned long long>(value),
           deferredCommandBuffers_.size(), static_cast<int>(result));
  deferredCommandBuffers_.clear();
  deferredBatchOpen_ = false;
  if (result != VK_SUCCESS) {
    // The batch never reached the queue: its value must not be reported
    // complete when a later batch advances the counter past it.
    failedSubmissionValues_.push_back(value);
    g_anyFailedVulkanSubmission.store(true, std::memory_order_release);
    deferredPending_.store(false, std::memory_order_release);
    if (deviceId_ >= 0 && deviceId_ < kMaxTrackedIdleDevices) {
      g_deferredPendingByDevice[deviceId_].store(false, std::memory_order_release);
    }
    sd_printf("VulkanDeviceContext: deferred batch submit failed device=%d "
              "value=%llu res=%d\n",
              deviceId_, static_cast<unsigned long long>(value),
              static_cast<int>(result));
    if (result == VK_ERROR_DEVICE_LOST) markLost();
  } else {
    deferredPending_.store(false, std::memory_order_release);
    if (deviceId_ >= 0 && deviceId_ < kMaxTrackedIdleDevices) {
      g_deferredPendingByDevice[deviceId_].store(false, std::memory_order_release);
    }
  }
  return result;
}

VkResult VulkanDeviceContext::flushDeferredSubmission() {
  vulkanFlushTransferBatchesForDevice(deviceId_);
  vulkanEagerFlushBatchesForDevice(deviceId_);
  vulkanFlushTransferBatchesForDevice(deviceId_);
  if (!deferredPending_.load(std::memory_order_acquire)) return VK_SUCCESS;
  std::lock_guard<std::mutex> deferredLock(deferredMtx_);
  return flushDeferredLocked();
}

VulkanDeviceContext::SubmissionStatus VulkanDeviceContext::submissionStatus(
    uint64_t value) {
  if (value == 0) return SubmissionStatus::COMPLETE;
  const bool hasFailed = g_anyFailedVulkanSubmission.load(std::memory_order_acquire);
  if (!hasFailed && value <= completedSubmissionValue_.load(std::memory_order_acquire)) {
    return SubmissionStatus::COMPLETE;
  }
  if (hasFailed || deferredPending_.load(std::memory_order_acquire)) {
    std::lock_guard<std::mutex> deferredLock(deferredMtx_);
    if (deferredBatchOpen_ && value == deferredBatchValue_) {
      return SubmissionStatus::PENDING;
    }
    if (!failedSubmissionValues_.empty() &&
        std::find(failedSubmissionValues_.begin(), failedSubmissionValues_.end(),
                  value) != failedSubmissionValues_.end()) {
      return SubmissionStatus::FAILED;
    }
  }
  if (value <= completedSubmissionValue_.load(std::memory_order_acquire)) {
    return SubmissionStatus::COMPLETE;
  }
  if (getSemaphoreCounterValueFn_ == nullptr || submissionTimeline_ == VK_NULL_HANDLE) {
    return SubmissionStatus::FAILED;
  }
  uint64_t counter = 0;
  const VkResult result =
      getSemaphoreCounterValueFn_(device_, submissionTimeline_, &counter);
  if (result != VK_SUCCESS) {
    if (result == VK_ERROR_DEVICE_LOST) markLost();
    return SubmissionStatus::FAILED;
  }
  uint64_t observed = completedSubmissionValue_.load(std::memory_order_relaxed);
  if (counter > observed) {
    while (counter > observed &&
           !completedSubmissionValue_.compare_exchange_weak(
               observed, counter, std::memory_order_acq_rel)) {
    }
    noteCompletedSubmissionValue(deviceId_, std::max(counter, observed));
  }
  return counter >= value ? SubmissionStatus::COMPLETE : SubmissionStatus::PENDING;
}

VkResult VulkanDeviceContext::waitSubmission(uint64_t value) {
  if (value == 0) return VK_SUCCESS;
  const bool hasFailed = g_anyFailedVulkanSubmission.load(std::memory_order_acquire);
  if (!hasFailed && value <= completedSubmissionValue_.load(std::memory_order_acquire)) {
    return VK_SUCCESS;
  }
  // Not counted here. The only caller is VulkanExecutionStream::waitPending,
  // and the stream counts one host wait per synchronization request
  // (VulkanExecutionStream::noteHostWaitRequest) whether or not this call is
  // reached: when the GPU finishes a submission before the host asks, the
  // stream's own poll or status query resolves it and this function never
  // runs, which dropped host waits from a decode window at random
  // (VulkanReplaySubmitStructureTest#decodeStepIsOneSubmitAndOneHostWait).
  if (hasFailed || deferredPending_.load(std::memory_order_acquire)) {
    std::lock_guard<std::mutex> deferredLock(deferredMtx_);
    if (deferredBatchOpen_ && value == deferredBatchValue_) {
      // The host consumes this batch's results: it goes to the queue now.
      const VkResult flushed = flushDeferredLocked();
      if (flushed != VK_SUCCESS) return flushed;
    }
    if (!failedSubmissionValues_.empty() &&
        std::find(failedSubmissionValues_.begin(), failedSubmissionValues_.end(),
                  value) != failedSubmissionValues_.end()) {
      return VK_ERROR_UNKNOWN;
    }
  }
  if (value <= completedSubmissionValue_.load(std::memory_order_acquire)) {
    return VK_SUCCESS;
  }
  if (waitSemaphoresFn_ == nullptr || submissionTimeline_ == VK_NULL_HANDLE) {
    return VK_ERROR_INITIALIZATION_FAILED;
  }
  VkSemaphoreWaitInfo waitInfo = {};
  waitInfo.sType = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO;
  waitInfo.semaphoreCount = 1;
  waitInfo.pSemaphores = &submissionTimeline_;
  waitInfo.pValues = &value;
  const VkResult result =
      waitSemaphoresFn_(device_, &waitInfo, std::numeric_limits<uint64_t>::max());
  if (result != VK_SUCCESS) {
    if (result == VK_ERROR_DEVICE_LOST) markLost();
    return result;
  }
  uint64_t observed = completedSubmissionValue_.load(std::memory_order_relaxed);
  while (value > observed &&
         !completedSubmissionValue_.compare_exchange_weak(
             observed, value, std::memory_order_acq_rel)) {
  }
  noteCompletedSubmissionValue(deviceId_, std::max(value, observed));
  return VK_SUCCESS;
}

VkResult VulkanDeviceContext::allocateDescriptorSets(
    const VkDescriptorSetAllocateInfo* allocateInfo,
    VkDescriptorSet* descriptorSets) {
  if (device_ == VK_NULL_HANDLE || descriptorPool_ == VK_NULL_HANDLE ||
      allocateInfo == nullptr || descriptorSets == nullptr ||
      allocateInfo->descriptorPool != descriptorPool_) {
    return VK_ERROR_INITIALIZATION_FAILED;
  }

  std::lock_guard<std::mutex> descriptorLock(descriptorPoolMtx_);
  return vkAllocateDescriptorSets(device_, allocateInfo, descriptorSets);
}

VkResult VulkanDeviceContext::freeDescriptorSets(
    uint32_t descriptorSetCount, const VkDescriptorSet* descriptorSets) {
  if (device_ == VK_NULL_HANDLE || descriptorPool_ == VK_NULL_HANDLE ||
      descriptorSetCount == 0 || descriptorSets == nullptr) {
    return VK_ERROR_INITIALIZATION_FAILED;
  }

  std::lock_guard<std::mutex> descriptorLock(descriptorPoolMtx_);
  return vkFreeDescriptorSets(device_, descriptorPool_, descriptorSetCount,
                              descriptorSets);
}

// ── Per-thread command pools ───────────────────────────────────────────────

VkCommandPool VulkanDeviceContext::getThreadCommandPool() {
  std::thread::id tid = std::this_thread::get_id();
  {
    std::lock_guard<std::mutex> lk(cmdPoolMtx_);
    auto it = cmdPools_.find(tid);
    if (it != cmdPools_.end()) return it->second;
  }
  // Create a new pool for this thread.
  VkCommandPoolCreateInfo cpCI = {};
  cpCI.sType            = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
  cpCI.queueFamilyIndex = caps_.computeQueueFamily;
  cpCI.flags            = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;

  VkCommandPool pool = VK_NULL_HANDLE;
  if (vkCreateCommandPool(device_, &cpCI, nullptr, &pool) != VK_SUCCESS) {
    sd_printf("VulkanDeviceContext::getThreadCommandPool: vkCreateCommandPool failed device=%d\n",
              deviceId_);
    return VK_NULL_HANDLE;
  }
  {
    std::lock_guard<std::mutex> lk(cmdPoolMtx_);
    cmdPools_[tid] = pool;
  }
  return pool;
}

void VulkanDeviceContext::releaseThreadCommandPool() {
  std::thread::id tid = std::this_thread::get_id();
  VkCommandPool pool = VK_NULL_HANDLE;
  {
    std::lock_guard<std::mutex> lk(cmdPoolMtx_);
    auto it = cmdPools_.find(tid);
    if (it == cmdPools_.end()) return;
    pool = it->second;
    cmdPools_.erase(it);
  }
  if (pool != VK_NULL_HANDLE) vkDestroyCommandPool(device_, pool, nullptr);
}

// ── Timeline semaphore ops ─────────────────────────────────────────────────

void VulkanDeviceContext::signalTimeline(uint64_t value) {
  if (timelineSemaphore_ == VK_NULL_HANDLE || signalSemaphoreFn_ == nullptr)
    return;

  std::lock_guard<std::mutex> signalLock(timelineSignalMtx_);
  uint64_t currentValue = 0;
  if (getSemaphoreCounterValueFn_ != nullptr &&
      getSemaphoreCounterValueFn_(device_, timelineSemaphore_,
                                  &currentValue) == VK_SUCCESS &&
      currentValue >= value) {
    return;
  }

  VkSemaphoreSignalInfo signalInfo = {};
  signalInfo.sType     = VK_STRUCTURE_TYPE_SEMAPHORE_SIGNAL_INFO;
  signalInfo.semaphore = timelineSemaphore_;
  signalInfo.value     = value;

  VkResult res = signalSemaphoreFn_(device_, &signalInfo);
  if (res != VK_SUCCESS) {
    sd_printf("VulkanDeviceContext::signalTimeline: signal failed device=%d val=%llu res=%d\n",
              deviceId_, (unsigned long long)value, static_cast<int>(res));
    if (res == VK_ERROR_DEVICE_LOST) markLost();
  }
}

bool VulkanDeviceContext::waitTimeline(uint64_t value, uint64_t timeoutNs) {
  if (timelineSemaphore_ == VK_NULL_HANDLE || waitSemaphoresFn_ == nullptr)
    return false;

  VkSemaphoreWaitInfo waitInfo = {};
  waitInfo.sType          = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO;
  waitInfo.semaphoreCount = 1;
  waitInfo.pSemaphores    = &timelineSemaphore_;
  waitInfo.pValues        = &value;

  // A zero-timeout query is polling, not a host wait.
  if (timeoutNs != 0) noteHostWait();
  VkResult res = waitSemaphoresFn_(device_, &waitInfo, timeoutNs);
  if (res == VK_SUCCESS) return true;
  if (res == VK_TIMEOUT) return false;
  sd_printf("VulkanDeviceContext::waitTimeline: wait failed device=%d val=%llu res=%d\n",
            deviceId_, (unsigned long long)value, static_cast<int>(res));
  if (res == VK_ERROR_DEVICE_LOST) markLost();
  return false;
}

uint64_t VulkanDeviceContext::queryTimeline() const {
  if (timelineSemaphore_ == VK_NULL_HANDLE ||
      getSemaphoreCounterValueFn_ == nullptr)
    return 0;
  uint64_t value = 0;
  VkResult res =
      getSemaphoreCounterValueFn_(device_, timelineSemaphore_, &value);
  if (res != VK_SUCCESS) {
    sd_printf("VulkanDeviceContext::queryTimeline: query failed device=%d res=%d\n",
              deviceId_, static_cast<int>(res));
    return 0;
  }
  return value;
}

// ── submitAndSweep ─────────────────────────────────────────────────────────

void VulkanDeviceContext::submitAndSweep(VkSubmitInfo submitInfo, uint64_t timelineValue) {
  if (lost_.load(std::memory_order_acquire)) {
    sd_printf("VulkanDeviceContext::submitAndSweep: device %d is lost, rejecting submit\n", deviceId_);
    return;
  }

  // Create a binary fence to signal submission completion.
  VkFenceCreateInfo fCI = {};
  fCI.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
  VkFence fence = VK_NULL_HANDLE;
  VkResult res = vkCreateFence(device_, &fCI, nullptr, &fence);
  if (res != VK_SUCCESS) {
    sd_printf("VulkanDeviceContext::submitAndSweep: vkCreateFence failed "
              "device=%d res=%d\n",
              deviceId_, static_cast<int>(res));
    if (res == VK_ERROR_DEVICE_LOST) markLost();
    return;
  }

  res = submitCompute(1, &submitInfo, fence);
  if (res != VK_SUCCESS) {
    sd_printf("VulkanDeviceContext::submitAndSweep: vkQueueSubmit failed device=%d res=%d\n",
              deviceId_, static_cast<int>(res));
    if (res == VK_ERROR_DEVICE_LOST) markLost();
    if (fence != VK_NULL_HANDLE) vkDestroyFence(device_, fence, nullptr);
    return;
  }

  // This method is synchronous by contract: never advance the retirement
  // timeline until the submitted work is known to have completed.
  noteHostWait();
  VkResult waitResult =
      vkWaitForFences(device_, 1, &fence, VK_TRUE, UINT64_MAX);
  if (waitResult != VK_SUCCESS) {
    sd_printf("VulkanDeviceContext::submitAndSweep: vkWaitForFences failed "
              "device=%d res=%d\n",
              deviceId_, static_cast<int>(waitResult));
    markLost();
    {
      std::lock_guard<std::mutex> fenceLock(unresolvedFenceMtx_);
      unresolvedFences_.push_back(fence);
    }
    return;
  }
  vkDestroyFence(device_, fence, nullptr);

  // Signal the timeline semaphore (host-side: tells the pool this epoch passed).
  if (timelineSemaphore_ != VK_NULL_HANDLE) {
    signalTimeline(timelineValue);
  }

  // Sweep the memory pool for this device.
  uint64_t completedTimeline = timelineSemaphore_ != VK_NULL_HANDLE
                               ? queryTimeline()
                               : timelineValue;
  VulkanMemoryPool::getInstance().sweep(deviceId_, completedTimeline);

  DSP_DIAG(MEMORY,
    "VulkanDeviceContext::submitAndSweep device=%d timeline=%llu swept",
    deviceId_, (unsigned long long)completedTimeline);
}

}  // namespace graph
}  // namespace sd

#endif  // HAVE_VULKAN
