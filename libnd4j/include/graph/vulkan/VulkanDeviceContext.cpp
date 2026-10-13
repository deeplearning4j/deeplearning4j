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

#include <system/common.h>

#if defined(HAVE_VULKAN) && HAVE_VULKAN

#include <graph/vulkan/VulkanDeviceContext.h>
#include <graph/vulkan/VulkanMemoryPool.h>
#include <graph/vulkan/VulkanSpirvDiskCache.h>
#include <graph/vulkan/VulkanPipelineCache.h>
#include <graph/DspDiagnostics.h>
#include <graph/DspHashUtils.h>
#include <system/config/VulkanConfig.h>
#include <helpers/logger.h>

#include <algorithm>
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
std::atomic<uint64_t> VulkanDeviceContext::processHostWaitCount_{0};
std::atomic<uint64_t> VulkanDeviceContext::processTeardownHostWaitCount_{0};
std::mutex VulkanDeviceContext::releasersMtx_;
std::vector<void (*)()> VulkanDeviceContext::releasers_;

// ── Tier-2 pipeline-cache blob persistence helpers (ADR 0115) ──────────────

namespace {

// Spec-defined VK_PIPELINE_CACHE_HEADER_VERSION_ONE prefix of the blob:
// four uint32 fields + the 16-byte pipelineCacheUUID = 32 bytes.
struct PipelineCacheBlobHeader {
  uint32_t headerSize;
  uint32_t headerVersion;
  uint32_t vendorID;
  uint32_t deviceID;
  uint8_t pipelineCacheUUID[VK_UUID_SIZE];
};

// One blob per physical device: vendorID/deviceID/driverVersion/UUID are all
// in the filename hash, so a driver update orphans the old blob instead of
// feeding a stale one back to the driver. Blobs are never shared across
// devices (the JitSegmentCacheKey deviceId lesson, enforced by construction).
std::string pipelineCacheBlobPath(VkPhysicalDevice physicalDevice) {
  VkPhysicalDeviceProperties props{};
  vkGetPhysicalDeviceProperties(physicalDevice, &props);

  static constexpr const char* VULKAN_PIPELINE_BLOB_ABI = "vulkan-driver-pipeline-cache-v1";
  uint64_t hash = dsp::FNV1A64_OFFSET_BASIS;
  dsp::fnv1aMix(hash, VULKAN_PIPELINE_BLOB_ABI, std::strlen(VULKAN_PIPELINE_BLOB_ABI));
  dsp::fnv1aMix(hash, &props.vendorID, sizeof(props.vendorID));
  dsp::fnv1aMix(hash, &props.deviceID, sizeof(props.deviceID));
  dsp::fnv1aMix(hash, &props.driverVersion, sizeof(props.driverVersion));
  dsp::fnv1aMix(hash, props.pipelineCacheUUID, VK_UUID_SIZE);

  std::ostringstream name;
  name << "vkpc_" << std::hex << std::setw(16) << std::setfill('0') << hash << ".bin";

  const std::string dir = VulkanSpirvDiskCache::configuredOrDefaultDir(
      sd::config::VulkanConfig::getInstance().pipelineCacheDir(), "pipeline_cache");
  return dir + "/" + name.str();
}

// Validate the header against the current device before trusting
// pInitialData. The spec obliges drivers to tolerate invalid blobs, but do
// not rely on that (Android driver quality).
bool pipelineCacheBlobMatchesDevice(const std::vector<char>& blob,
                                    VkPhysicalDevice physicalDevice) {
  if (blob.size() < sizeof(PipelineCacheBlobHeader)) return false;
  PipelineCacheBlobHeader header{};
  std::memcpy(&header, blob.data(), sizeof(header));
  if (header.headerSize < sizeof(PipelineCacheBlobHeader)) return false;
  if (header.headerVersion != VK_PIPELINE_CACHE_HEADER_VERSION_ONE) return false;
  VkPhysicalDeviceProperties props{};
  vkGetPhysicalDeviceProperties(physicalDevice, &props);
  if (header.vendorID != props.vendorID || header.deviceID != props.deviceID) return false;
  return std::memcmp(header.pipelineCacheUUID, props.pipelineCacheUUID, VK_UUID_SIZE) == 0;
}

std::vector<char> readPipelineCacheBlob(VkPhysicalDevice physicalDevice) {
  auto& cfg = sd::config::VulkanConfig::getInstance();
  const std::string path = pipelineCacheBlobPath(physicalDevice);
  std::ifstream in(path, std::ios::binary);
  if (!in.good()) return {};
  std::vector<char> blob((std::istreambuf_iterator<char>(in)),
                         std::istreambuf_iterator<char>());
  const int64_t maxBytes = cfg.pipelineCacheMaxBytes();
  if (maxBytes > 0 && static_cast<int64_t>(blob.size()) > maxBytes) {
    // Growth control: VkPipelineCache has no eviction API — an over-budget
    // blob is dropped and the cache regenerates from scratch.
    DSP_DIAG(BACKEND,
             "VulkanDeviceContext: pipeline-cache blob %s exceeds budget (%zu > %lld) — starting fresh",
             path.c_str(), blob.size(), static_cast<long long>(maxBytes));
    return {};
  }
  if (!pipelineCacheBlobMatchesDevice(blob, physicalDevice)) {
    DSP_DIAG(BACKEND, "VulkanDeviceContext: pipeline-cache blob %s rejected (header/device mismatch)",
             path.c_str());
    return {};
  }
  return blob;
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

// ── initialize ─────────────────────────────────────────────────────────────

bool VulkanDeviceContext::initialize() {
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
  const auto getPhysicalDeviceFeatures2 =
      mgr.physicalDeviceFeatures2Fn();

  // Android's API-24 Vulkan stub does not export Vulkan 1.1 entry points as
  // link-time symbols. Resolve instance commands through the loader so one
  // backend binary remains compatible with API 24 while using 1.1 features
  // when the device and loader actually provide them.
  const auto getPhysicalDeviceProperties2 =
      reinterpret_cast<PFN_vkGetPhysicalDeviceProperties2>(
          vkGetInstanceProcAddr(mgr.getInstance_(),
                                "vkGetPhysicalDeviceProperties2"));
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
      // Non-fatal for now; pool will be null.
    }
  }

  // ── Create pipeline cache ─────────────────────────────────────────────
  {
    VkPipelineCacheCreateInfo pcCI = {};
    pcCI.sType = VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO;
    // Tier-2 (ADR 0115): seed from the persisted per-device blob so the
    // driver skips SPIR-V→ISA recompilation for previously seen shaders.
    std::vector<char> blob;
    if (sd::config::VulkanConfig::getInstance().pipelineCacheEnabled()) {
      blob = readPipelineCacheBlob(physicalDevice_);
      if (!blob.empty()) {
        pcCI.initialDataSize = blob.size();
        pcCI.pInitialData = blob.data();
      }
    }
    VkResult pcRes = vkCreatePipelineCache(device_, &pcCI, nullptr, &pipelineCache_);
    if (pcRes != VK_SUCCESS && !blob.empty()) {
      // Retry once without initial data — never let a stale blob keep the
      // device from getting a pipeline cache at all.
      pipelineCache_ = VK_NULL_HANDLE;
      pcCI.initialDataSize = 0;
      pcCI.pInitialData = nullptr;
      blob.clear();
      pcRes = vkCreatePipelineCache(device_, &pcCI, nullptr, &pipelineCache_);
    }
    if (pcRes != VK_SUCCESS) {
      sd_printf("VulkanDeviceContext: vkCreatePipelineCache failed device=%d\n", deviceId_);
    } else if (!blob.empty()) {
      lastSavedPipelineCacheBytes_ = blob.size();
      sd::config::VulkanConfig::getInstance().incrementPipelineBlobLoads();
      DSP_DIAG(BACKEND, "VulkanDeviceContext: pipeline-cache blob loaded (%zu bytes) device=%d",
               blob.size(), deviceId_);
    }
  }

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

  sd_printf("VulkanDeviceContext: initialized device=%d extCount=%zu transferQueue=%s timeline=%s\n",
            deviceId_,
            enabledExts.size(),
            transferQueue_ != VK_NULL_HANDLE ? "dedicated" : "compute-shared",
            timelineSemaphore_ != VK_NULL_HANDLE ? "yes" : "no");
  return true;
}

// ── destroy ────────────────────────────────────────────────────────────────

void VulkanDeviceContext::destroy() {
  if (device_ == VK_NULL_HANDLE) return;
  // Attribute the whole release path, including cache/retirement callbacks,
  // not only the final device-idle wait. Nested teardown scopes count once.
  VulkanTeardownWaitScope teardownScope;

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

  shaderPipelineCache_.reset();

  if (timelineSemaphore_ != VK_NULL_HANDLE) {
    vkDestroySemaphore(device_, timelineSemaphore_, nullptr);
    timelineSemaphore_ = VK_NULL_HANDLE;
  }
  if (submissionTimeline_ != VK_NULL_HANDLE) {
    vkDestroySemaphore(device_, submissionTimeline_, nullptr);
    submissionTimeline_ = VK_NULL_HANDLE;
  }
  if (pipelineCache_ != VK_NULL_HANDLE) {
    // Tier-2 (ADR 0115): persist the accumulated driver blob before the
    // handle goes away. The device is idle (vkDeviceWaitIdle above).
    savePipelineCacheBlob();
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

// ── Tier-2 pipeline-cache blob persistence (ADR 0115) ──────────────────────

bool VulkanDeviceContext::savePipelineCacheBlob() {
  auto& cfg = sd::config::VulkanConfig::getInstance();
  if (!cfg.pipelineCacheEnabled()) return false;
  if (device_ == VK_NULL_HANDLE || pipelineCache_ == VK_NULL_HANDLE) return false;
  if (isLost()) return false;

  std::lock_guard<std::mutex> lk(pipelineCacheBlobMtx_);

  size_t dataSize = 0;
  if (vkGetPipelineCacheData(device_, pipelineCache_, &dataSize, nullptr) != VK_SUCCESS ||
      dataSize == 0) {
    return false;
  }
  // Flush heuristic (ADR 0115): an unchanged size since the last write means
  // no new pipelines were compiled — skip the disk write on hot paths.
  if (dataSize == lastSavedPipelineCacheBytes_) return true;

  const int64_t maxBytes = cfg.pipelineCacheMaxBytes();
  if (maxBytes > 0 && static_cast<int64_t>(dataSize) > maxBytes) {
    DSP_DIAG(BACKEND,
             "VulkanDeviceContext: pipeline-cache blob (%zu bytes) exceeds budget (%lld) — not saved",
             dataSize, static_cast<long long>(maxBytes));
    return false;
  }

  std::vector<char> data(dataSize);
  if (vkGetPipelineCacheData(device_, pipelineCache_, &dataSize, data.data()) != VK_SUCCESS) {
    // The cache can grow between the size query and the data query
    // (VK_INCOMPLETE) — skip this flush; the next one picks it up.
    return false;
  }
  data.resize(dataSize);

  const std::string path = pipelineCacheBlobPath(physicalDevice_);
  const size_t slash = path.find_last_of('/');
  const std::string dir = (slash == std::string::npos) ? std::string(".") : path.substr(0, slash);
  if (!VulkanSpirvDiskCache::ensureDir(dir)) return false;
  if (!VulkanSpirvDiskCache::atomicWrite(path, data.data(), data.size())) return false;

  lastSavedPipelineCacheBytes_ = data.size();
  cfg.incrementPipelineBlobSaves();
  DSP_DIAG(BACKEND, "VulkanDeviceContext: pipeline-cache blob saved (%zu bytes) device=%d",
           data.size(), deviceId_);
  return true;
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
  noteHostWait();
  std::lock_guard<std::mutex> queueLock(computeQueueMtx_);
  return vkQueueWaitIdle(computeQueue_);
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
    return true;
  }
  if (deferredOwner_ != self) return false;
  ++deferredDepth_;
  return true;
}

VkResult VulkanDeviceContext::endDeferredSubmission() {
  const std::thread::id self = std::this_thread::get_id();
  std::lock_guard<std::mutex> deferredLock(deferredMtx_);
  if (deferredDepth_ <= 0 || deferredOwner_ != self) return VK_SUCCESS;
  if (--deferredDepth_ > 0) return VK_SUCCESS;
  deferredOwner_ = std::thread::id();
  deferredWindowActive_.store(false, std::memory_order_release);
  return flushDeferredLocked();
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
    } else {
      queueSubmitCount_.fetch_add(1, std::memory_order_relaxed);
      result = vkQueueSubmit(computeQueue_, 1, &submitInfo, VK_NULL_HANDLE);
    }
  }
  deferredFlushCount_.fetch_add(1, std::memory_order_relaxed);
  DSP_DIAG(GRAPH_REPLAY,
           "vulkan_backend STEP_SUBMIT device=%d value=%llu command_buffers=%zu result=%d",
           deviceId_, static_cast<unsigned long long>(value),
           deferredCommandBuffers_.size(), static_cast<int>(result));
  deferredCommandBuffers_.clear();
  deferredBatchOpen_ = false;
  deferredPending_.store(false, std::memory_order_release);
  if (result != VK_SUCCESS) {
    // The batch never reached the queue: its value must not be reported
    // complete when a later batch advances the counter past it.
    failedSubmissionValues_.push_back(value);
    sd_printf("VulkanDeviceContext: deferred batch submit failed device=%d "
              "value=%llu res=%d\n",
              deviceId_, static_cast<unsigned long long>(value),
              static_cast<int>(result));
    if (result == VK_ERROR_DEVICE_LOST) markLost();
  }
  return result;
}

VkResult VulkanDeviceContext::flushDeferredSubmission() {
  if (!deferredPending_.load(std::memory_order_acquire)) return VK_SUCCESS;
  std::lock_guard<std::mutex> deferredLock(deferredMtx_);
  return flushDeferredLocked();
}

VulkanDeviceContext::SubmissionStatus VulkanDeviceContext::submissionStatus(
    uint64_t value) {
  if (value == 0) return SubmissionStatus::COMPLETE;
  {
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
  while (counter > observed &&
         !completedSubmissionValue_.compare_exchange_weak(
             observed, counter, std::memory_order_acq_rel)) {
  }
  return counter >= value ? SubmissionStatus::COMPLETE : SubmissionStatus::PENDING;
}

VkResult VulkanDeviceContext::waitSubmission(uint64_t value) {
  if (value == 0) return VK_SUCCESS;
  {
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
  noteHostWait();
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
