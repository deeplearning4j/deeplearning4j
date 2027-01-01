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

#include <graph/vulkan/VulkanSegmentRecorder.h>

#if defined(HAVE_VULKAN) && HAVE_VULKAN

#include <array/DataBuffer.h>
#include <array/DataTypeUtils.h>
#include <array/NDArray.h>
#include <execution/KernelStatusRecord.h>
#include <execution/vulkan/VulkanExecutionStream.h>
#include <execution/vulkan/VulkanLaunchContext.h>
#include <graph/DspDiagnostics.h>
#include <graph/DspSegmentOutputUtils.h>
#include <graph/GraphBackendCommon.h>
#include <graph/RandomGenerator.h>
#include <graph/kernelspec/CensusProbeScope.h>
#include <graph/kernelspec/CompactionTemplates.h>
#include <graph/kernelspec/ConstantGenerationContract.h>
#include <graph/kernelspec/ElidedOutputs.h>
#include <graph/kernelspec/EmissionEvidence.h>
#include <graph/kernelspec/IndexMovement.h>
#include <graph/kernelspec/IndexWidth.h>
#include <graph/dispatch/IndexMovementSlot.h>
#include <graph/kernelspec/KernelExprEmitter.h>
#include <graph/kernelspec/KernelTuningRegistry.h>
#include <graph/dispatch/KernelLaneCoverage.h>
#include <graph/dispatch/LaneSegmentAdmission.h>
#include <graph/dispatch/RuntimeOracleReplay.h>
#include <helpers/ContentDigest.h>
#include <graph/kernelspec/LayoutContract.h>
#include <graph/dispatch/LayoutContractSlot.h>
#include <graph/kernelspec/RowDispatch.h>
#include <graph/kernelspec/SpirvRowDispatchLowering.h>
#include <graph/dispatch/RuntimeStateStaging.h>
#include <graph/vulkan/VulkanDeviceContext.h>
#include <graph/vulkan/VulkanMemoryPool.h>
#include <graph/vulkan/VulkanLaneMetadata.h>
#include <graph/vulkan/VulkanOpLowerings.h>
#include <graph/vulkan/VulkanPipelineCache.h>
#include <graph/vulkan/VulkanReplayHandle.h>
#include <graph/vulkan/VulkanRowSchedule.h>
#include <helpers/shape.h>
#include <system/common.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <exception>
#include <limits>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace sd {
namespace graph {

SD_LIB_HIDDEN kernelspec::SlotDescriptor vulkanCarrierDescriptorFromDispatch(
    const kernelspec::SlotDescriptor& slot,
    const kernelspec::RowDispatch& dispatched);

SD_LIB_HIDDEN bool planVulkanDynamicLstm(const kernelspec::RowDispatch& d,
                                         const kernelspec::KernelStages& stages,
                                         size_t stageIndex,
                                         const kernelspec::DeviceProfile& device,
                                         int64_t& outGridX,
                                         int64_t& outBlockSize,
                                         bool& outParallelDirs);

SD_LIB_HIDDEN bool planVulkanDynamicLstmPrecompute(const kernelspec::RowDispatch& d,
                                                   const kernelspec::KernelStages& stages,
                                                   size_t stageIndex,
                                                   const kernelspec::DeviceProfile& device,
                                                   int64_t& outWxProjElems,
                                                   int64_t& outWhTransElems,
                                                   int64_t& outWxGridX,
                                                   int64_t& outWhGridX,
                                                   int64_t& outRecurGridX,
                                                   int64_t& outRecurBlockSize,
                                                   int64_t& outWhArgIdx);

SD_LIB_HIDDEN bool planVulkanDynamicLstmStepRecur(const kernelspec::RowDispatch& d,
                                                  const kernelspec::KernelStages& stages,
                                                  size_t stageIndex,
                                                  const kernelspec::DeviceProfile& device,
                                                  int64_t& outStepGridX,
                                                  int64_t& outStateElems,
                                                  int64_t& outSeqLen);

SD_LIB_HIDDEN bool planVulkanFusedStft(const kernelspec::RowDispatch& d,
                                       const kernelspec::DeviceProfile& device,
                                       int32_t outParams[12],
                                       int64_t& outGridX,
                                       int64_t& outBlockSize);

SD_LIB_HIDDEN bool planVulkanTiledGemm(const kernelspec::RowDispatch& d,
                                       const kernelspec::KernelStages& stages,
                                       size_t stageIndex,
                                       const kernelspec::DeviceProfile& device,
                                       int64_t& outGridX,
                                       int64_t& outBlockSize);

SD_LIB_HIDDEN bool planVulkanTiledGemmRange(const std::vector<kernelspec::RowDispatch>& members,
                                            const kernelspec::DispatchRangePlan& rangePlan,
                                            const kernelspec::KernelStages& matmulStages,
                                            const kernelspec::DeviceProfile& device,
                                            int64_t& outGridX,
                                            int64_t& outBlockSize);

SD_LIB_HIDDEN bool planVulkanDynamicConvGrid(const kernelspec::RowDispatch& d,
                                             const kernelspec::KernelStages& stages,
                                             size_t stageIndex,
                                             const kernelspec::DeviceProfile& device,
                                             int64_t& outGridX,
                                             int64_t& outBlockSize);

SD_LIB_HIDDEN bool planVulkanDynamicConv1dWPack(const kernelspec::RowDispatch& d,
                                                const kernelspec::KernelStages& stages,
                                                size_t stageIndex,
                                                const kernelspec::DeviceProfile& device,
                                                bool persistentPrepack,
                                                int64_t& outWPackElems,
                                                int64_t& outWPackGridX,
                                                int64_t& outConvGridX);

SD_LIB_HIDDEN bool planVulkanDynamicReduce(const kernelspec::RowDispatch& d,
                                           const kernelspec::KernelStages& stages,
                                           size_t stageIndex,
                                           const kernelspec::DeviceProfile& device,
                                           int64_t& outGridX,
                                           int64_t& outBlockSize);

SD_LIB_HIDDEN bool planVulkanDynamicReduceRange(const std::vector<kernelspec::RowDispatch>& members,
                                                const kernelspec::DispatchRangePlan& rangePlan,
                                                const kernelspec::KernelStages& reduceStages,
                                                const kernelspec::DeviceProfile& device,
                                                int64_t& outGridX,
                                                int64_t& outBlockSize);

SD_LIB_HIDDEN bool planVulkanDynamicNorm(const kernelspec::RowDispatch& d,
                                         const kernelspec::KernelStages& stages,
                                         size_t stageIndex,
                                         const kernelspec::DeviceProfile& device,
                                         int64_t& outGridX,
                                         int64_t& outBlockSize);

SD_LIB_HIDDEN bool planVulkanDynamicPureMap(const kernelspec::RowDispatch& d,
                                            const kernelspec::KernelStages& stages,
                                            size_t stageIndex,
                                            const kernelspec::DeviceProfile& device,
                                            int64_t& outGridX,
                                            int64_t& outBlockSize);

SD_LIB_HIDDEN bool planVulkanDynamicPureMapRange(const std::vector<kernelspec::RowDispatch>& members,
                                                 const kernelspec::DispatchRangePlan& rangePlan,
                                                 const kernelspec::KernelStages& stages,
                                                 const kernelspec::DeviceProfile& device,
                                                 int64_t& outGridX,
                                                 int64_t& outBlockSize);

namespace {
thread_local std::string tlsVulkanProfileLabelOverride_;
thread_local bool tlsVulkanRecorderLastOpUsedGenerator_ = false;
thread_local const kernelspec::SlotDescriptor* tlsPrecomputedDescribedPtr_ = nullptr;
thread_local const kernelspec::RowDispatch* tlsPrecomputedDispatchPtr_ = nullptr;

struct CachedCanonicalRangeCandidate {
  bool valid = false;
  std::vector<kernelspec::RowDispatch> dispatches;
  kernelspec::DispatchRangePlan plan;
  kernelspec::KernelStages stages;
  bool tiledGemmRangeChecked = false;
  bool tiledGemmRangeOk = false;
  bool reduceRangeChecked = false;
  bool reduceRangeOk = false;
};

#if defined(__ANDROID__)
constexpr size_t kMaxCanonicalRangeCandidateCacheEntries = 256u;
#else
constexpr size_t kMaxCanonicalRangeCandidateCacheEntries = 2048u;
#endif

struct CanonicalRangeCandidateCache {
  std::mutex mutex;
  uint64_t oracleStamp = 0;
  std::unordered_map<std::string, std::shared_ptr<CachedCanonicalRangeCandidate>> entries;
};

CanonicalRangeCandidateCache& canonicalRangeCandidateCache() {
  static auto* cache = new CanonicalRangeCandidateCache();
  return *cache;
}

constexpr size_t kMaxRecycledDescriptorPoolsPerDevice = 64u;

}  // namespace

struct VulkanSharedScratchEntry {
  VkDevice logicalDevice = VK_NULL_HANDLE;
  int deviceId = -1;
  void* specialToken = nullptr;
  uint64_t generation = 0;
  VkBuffer buffer = VK_NULL_HANDLE;
  VkDeviceSize capacityBytes = 0;

  ~VulkanSharedScratchEntry() {
    if (specialToken == nullptr) return;
    if (!VulkanDeviceManager::getInstance().isInitialized()) return;
    VulkanMemoryPool& pool = VulkanMemoryPool::getInstance();
    if (generation != 0) {
      pool.freeImmediateIfGeneration(specialToken, generation);
    } else {
      pool.freeImmediate(specialToken);
    }
  }
};

namespace {

constexpr VkDeviceSize kSharedScratchMinBytes = 64ull << 10;     // 64 KiB
constexpr VkDeviceSize kSharedScratchRoundStep = 4ull << 20;     // 4 MiB

struct SharedScratchPoolState {
  std::mutex mutex;
  std::unordered_map<VkDevice, std::vector<std::shared_ptr<VulkanSharedScratchEntry>>> slotsByDevice;
};

SharedScratchPoolState& sharedScratchPool() {
  static auto* state = new SharedScratchPoolState();
  return *state;
}

struct DescriptorPoolCacheState {
  std::mutex mutex;
  std::unordered_map<VkDevice, std::vector<VkDescriptorPool>> freePools;
  std::unordered_set<VkDescriptorPool> standardChunkPools;
};

DescriptorPoolCacheState& descriptorPoolCache() {
  static auto* state = new DescriptorPoolCacheState();
  return *state;
}

VkDescriptorPool popRecycledDescriptorPool(VkDevice dev) {
  auto& cache = descriptorPoolCache();
  std::lock_guard<std::mutex> lock(cache.mutex);
  auto it = cache.freePools.find(dev);
  if (it == cache.freePools.end() || it->second.empty()) return VK_NULL_HANDLE;
  VkDescriptorPool pool = it->second.back();
  it->second.pop_back();
  return pool;
}

void registerStandardDescriptorPool(VkDescriptorPool pool) {
  auto& cache = descriptorPoolCache();
  std::lock_guard<std::mutex> lock(cache.mutex);
  cache.standardChunkPools.insert(pool);
}

bool recycleOrDestroyDescriptorPool(VkDevice dev, VkDescriptorPool pool) {
  if (pool == VK_NULL_HANDLE) return true;
  bool isStandard = false;
  {
    auto& cache = descriptorPoolCache();
    std::lock_guard<std::mutex> lock(cache.mutex);
    isStandard = cache.standardChunkPools.find(pool) != cache.standardChunkPools.end();
  }
  if (isStandard && vkResetDescriptorPool(dev, pool, 0u) == VK_SUCCESS) {
    auto& cache = descriptorPoolCache();
    std::lock_guard<std::mutex> lock(cache.mutex);
    auto& vec = cache.freePools[dev];
    if (vec.size() < kMaxRecycledDescriptorPoolsPerDevice) {
      vec.push_back(pool);
      return true;
    }
    cache.standardChunkPools.erase(pool);
  } else if (isStandard) {
    auto& cache = descriptorPoolCache();
    std::lock_guard<std::mutex> lock(cache.mutex);
    cache.standardChunkPools.erase(pool);
  }
  vkDestroyDescriptorPool(dev, pool, nullptr);
  return false;
}

struct CachedCanonicalCandidate {
  kernelspec::RowDispatch dispatch;
  kernelspec::KernelStages stages;
  bool stagesComputed = false;
};

#if defined(__ANDROID__)
constexpr size_t kMaxCanonicalCandidateCacheEntries = 512u;
#else
constexpr size_t kMaxCanonicalCandidateCacheEntries = 4096u;
#endif

struct CanonicalCandidateCache {
  std::mutex mutex;
  uint64_t oracleStamp = 0;
  std::unordered_map<std::string, std::shared_ptr<const CachedCanonicalCandidate>> entries;
};

CanonicalCandidateCache& canonicalCandidateCache() {
  static auto* cache = new CanonicalCandidateCache();
  return *cache;
}

#if defined(__ANDROID__)
constexpr size_t kMaxCanonicalCarrierMlirEntries = 512u;
#else
constexpr size_t kMaxCanonicalCarrierMlirEntries = 4096u;
#endif

struct CanonicalCarrierMlirCache {
  std::mutex mutex;
  uint64_t oracleStamp = 0;
  std::unordered_map<std::string, std::shared_ptr<const std::string>> entries;
};

CanonicalCarrierMlirCache& canonicalCarrierMlirCache() {
  static auto* cache = new CanonicalCarrierMlirCache();
  return *cache;
}

std::atomic<uint64_t> gCompileCachesTrimEpoch{1};
std::atomic<uint64_t> gDynamicTemplateCacheVersion{1};

std::shared_ptr<const std::string> cachedCanonicalCarrierMlir(const std::vector<std::string>& carrierTypes,
                                                              const std::string& carrierEncodedSlot,
                                                              size_t stageIndex) {
  const uint64_t stamp = kernelspec::emissionOracleStamp();
  const uint64_t trimEpoch = gCompileCachesTrimEpoch.load(std::memory_order_acquire);
  struct TlsCarrierMlirCache {
    uint64_t oracleStamp = 0;
    uint64_t trimEpoch = 0;
    std::string keyBuf;
    std::unordered_map<std::string, std::shared_ptr<const std::string>> entries;
  };
  thread_local TlsCarrierMlirCache tlsCache;
  if (tlsCache.oracleStamp != stamp || tlsCache.trimEpoch != trimEpoch) {
    tlsCache.entries.clear();
    tlsCache.oracleStamp = stamp;
    tlsCache.trimEpoch = trimEpoch;
  }
  std::string& key = tlsCache.keyBuf;
  key.clear();
  key.reserve(carrierEncodedSlot.size() + carrierTypes.size() * 24u + 16u);
  key.append(std::to_string(stageIndex));
  key.push_back('|');
  for (const auto& t : carrierTypes) {
    key.append(t);
    key.push_back(';');
  }
  key.push_back('|');
  key.append(carrierEncodedSlot);

  auto tlsIt = tlsCache.entries.find(key);
  if (tlsIt != tlsCache.entries.end()) {
    return tlsIt->second;
  }

  auto& cache = canonicalCarrierMlirCache();
  {
    std::lock_guard<std::mutex> lock(cache.mutex);
    if (cache.oracleStamp != stamp) {
      cache.entries.clear();
      cache.oracleStamp = stamp;
    } else {
      auto it = cache.entries.find(key);
      if (it != cache.entries.end()) {
        if (tlsCache.entries.size() >= kMaxCanonicalCarrierMlirEntries) tlsCache.entries.clear();
        tlsCache.entries.emplace(key, it->second);
        return it->second;
      }
    }
  }
  auto built = std::make_shared<std::string>(
      kernelspec::spirvRowDispatchCarrier(carrierTypes, carrierEncodedSlot, stageIndex));
  if (!built->empty()) {
    {
      std::lock_guard<std::mutex> lock(cache.mutex);
      if (cache.oracleStamp == stamp) {
        if (cache.entries.size() >= kMaxCanonicalCarrierMlirEntries) cache.entries.clear();
        cache.entries.emplace(key, built);
      }
    }
    if (tlsCache.entries.size() >= kMaxCanonicalCarrierMlirEntries) tlsCache.entries.clear();
    tlsCache.entries.emplace(key, built);
  }
  return built;
}

// Cache the immutable (describedDispatch, carried, dispatch, stages, kernel)
// bundle of VulkanSegmentRecorder::recordOp keyed by exact encoded SlotDescriptor
// + compilation policy + oracleStamp. Eliminates redundant dispatchSlot /
// vulkanCarrierDescriptorFromDispatch / dispatchStages / dispatchKernelOf work
// (and deep struct copies) across identical dynamic-shape ops in Piper flow /
// HiFi-GAN blocks and Kokoro/Piper rerecords.
// Shape-invariant cache keyed by encoded carried SlotDescriptor + compilation
// policy + oracleStamp. When runtime extents change (new sentence length in
// Piper/Kokoro), recordOpDispatchCache misses on `described`, but `carried` is
// identical — reusing (dispatch, stages, kernel) skips dispatchSlot(carried),
// admitOnRegisteredLane, dispatchStages, and dispatchKernelOf completely.
// Wave 123: Fast zero-locale binary key for internal in-memory VulkanSegmentRecorder
// dispatch caches (replaces ValueTextWriter text formatting on hot recordOp() lookups).
// Covers every field serialized by ValueTextWriter::slot() plus compilation policy.
void appendSlotDescriptorBinaryKey(std::string& out, const kernelspec::SlotDescriptor& slot,
                                   bool scrubDynamicExtents) {
  auto appendBytes = [&](const void* ptr, size_t n) {
    out.append(static_cast<const char*>(ptr), n);
  };
  auto appendPod = [&](auto v) {
    appendBytes(&v, sizeof(v));
  };
  auto appendStr = [&](const std::string& s) {
    const uint32_t len = static_cast<uint32_t>(s.size());
    appendPod(len);
    if (len > 0) out.append(s.data(), len);
  };
  auto appendTypes = [&](const std::vector<DataType>& ts) {
    const uint32_t n = static_cast<uint32_t>(ts.size());
    appendPod(n);
    for (DataType t : ts) appendPod(static_cast<int32_t>(t));
  };
  auto appendDouble = [&](double v) {
    uint64_t bits = 0;
    std::memcpy(&bits, &v, sizeof(bits));
    appendPod(bits);
  };

  if (out.capacity() < out.size() + 512u) out.reserve(out.size() + 512u);
  appendPod(static_cast<int64_t>(slot.opHash));
  appendPod(static_cast<int32_t>(slot.legacyFamily));
  appendPod(static_cast<int32_t>(slot.legacyOpNum));
  appendStr(slot.opName);
  appendStr(slot.resolvedRow != nullptr ? slot.resolvedRow->name : std::string());

  auto appendOperands = [&](const std::vector<kernelspec::SlotOperand>& ops) {
    const uint32_t n = static_cast<uint32_t>(ops.size());
    appendPod(n);
    for (const auto& op : ops) {
      appendPod(static_cast<int32_t>(op.role));
      appendPod(static_cast<int32_t>(op.type));
      appendPod(static_cast<int32_t>(op.liveType));
      appendPod(static_cast<int32_t>(op.inputRole));
      const uint32_t rank = static_cast<uint32_t>(op.shape.size());
      appendPod(rank);
      if (scrubDynamicExtents) {
        for (LongType ext : op.shape) appendPod(static_cast<uint8_t>(ext > 1 ? 2u : static_cast<uint8_t>(ext)));
      } else {
        for (LongType ext : op.shape) appendPod(static_cast<int64_t>(ext));
        const uint32_t srank = static_cast<uint32_t>(op.strides.size());
        appendPod(srank);
        for (LongType st : op.strides) appendPod(static_cast<int64_t>(st));
      }
      appendPod(static_cast<uint8_t>(op.order));
      appendPod(static_cast<int32_t>(op.quantFormat));
      const uint8_t boolBits =
          (op.flaggedEmpty ? 1u : 0u) | (op.valuesKnown ? 2u : 0u) | (op.valuesKeyed ? 4u : 0u) |
          (op.valuesPending ? 8u : 0u) | (op.keyedRangeKnown ? 16u : 0u);
      appendPod(boolBits);
      if (op.keyedRangeKnown) {
        appendDouble(op.keyedMin);
        appendDouble(op.keyedMax);
      }
      const uint32_t vcnt = static_cast<uint32_t>(op.values.size());
      appendPod(vcnt);
      for (double v : op.values) appendDouble(v);
      appendPod(static_cast<int64_t>(scrubDynamicExtents ? kernelspec::SlotOperand::kUnwiredOperand : op.id));
    }
  };
  appendOperands(slot.inputs);
  appendOperands(slot.outputs);

  if (!scrubDynamicExtents) {
    appendPod(static_cast<uint32_t>(slot.optionalOutputs.size()));
    if (!slot.optionalOutputs.empty()) appendBytes(slot.optionalOutputs.data(), slot.optionalOutputs.size());
    appendPod(static_cast<uint32_t>(slot.sameInputViews.size()));
    for (const auto& views : slot.sameInputViews) {
      appendPod(static_cast<int32_t>(views.first));
      appendPod(static_cast<int32_t>(views.second));
    }
  }
  appendPod(static_cast<uint32_t>(slot.iArgs.size()));
  for (LongType v : slot.iArgs) appendPod(static_cast<int64_t>(v));
  appendPod(static_cast<uint32_t>(slot.tArgs.size()));
  for (double v : slot.tArgs) appendDouble(v);
  appendPod(static_cast<uint32_t>(slot.bArgs.size()));
  if (!slot.bArgs.empty()) appendBytes(slot.bArgs.data(), slot.bArgs.size());
  appendTypes(slot.dArgs);
  appendPod(static_cast<uint32_t>(slot.sArgs.size()));
  for (const std::string& s : slot.sArgs) appendStr(s);

  const auto& f = slot.flags;
  if (scrubDynamicExtents) {
    appendPod(static_cast<uint8_t>(f.outputShapeDependsOnInputValues ? 1u : 0u));
    appendPod(static_cast<int32_t>(f.priorOutputInputs));
    appendPod(static_cast<int32_t>(f.structuralIArgCount));
    appendPod(static_cast<int32_t>(f.ltEpilogueType));
    appendPod(static_cast<int32_t>(f.ltEpilogue.producer));
    appendPod(static_cast<int32_t>(f.ltEpilogue.bias));
    appendPod(static_cast<int32_t>(f.ltEpilogue.activation));
    appendPod(static_cast<int32_t>(f.ltEpilogue.residual));
  } else {
    const uint8_t fbits =
        (f.outputShapeDependsOnInputValues ? 1u : 0u) | (f.needsIntLongSync ? 2u : 0u) |
        (f.isCustomOp ? 4u : 0u) | (f.inPlaceFused ? 8u : 0u) | (f.isDynamicShape ? 16u : 0u);
    appendPod(fbits);
    appendPod(static_cast<int32_t>(f.inPlaceFusedInputIdx));
    appendPod(static_cast<int32_t>(f.priorOutputInputs));
    appendPod(static_cast<int32_t>(f.ltEpilogueType));
    appendPod(static_cast<int32_t>(f.ltEpilogueBiasSourceIdx));
    appendPod(static_cast<int32_t>(f.structuralIArgCount));
    appendPod(static_cast<int32_t>(f.ltEpilogueResidualSourceIdx));
    appendPod(static_cast<int32_t>(f.ltEpilogueMember));
    const auto& e = f.ltEpilogue;
    appendPod(static_cast<int32_t>(e.producer));
    appendPod(static_cast<int32_t>(e.bias));
    appendPod(static_cast<int32_t>(e.activation));
    appendPod(static_cast<int32_t>(e.residual));
    appendPod(static_cast<int32_t>(e.clampNan));
    appendPod(static_cast<uint8_t>(e.hasBetaTerm ? 1u : 0u));
    appendPod(static_cast<int32_t>(e.numerics));
    appendPod(static_cast<int32_t>(e.activationNumerics));
    appendPod(static_cast<int32_t>(e.residualNumerics));
    appendPod(static_cast<int32_t>(e.pickHazards));
    appendPod(static_cast<int32_t>(e.pickNanWinner));
    appendPod(static_cast<int32_t>(e.pickTieWinner));
    appendDouble(e.alpha);
    appendDouble(e.betaTerm);
    appendDouble(e.activationScale);
    appendDouble(e.activationAlpha);
    appendDouble(e.clampLow);
    appendDouble(e.clampHigh);
    appendDouble(e.clampLowCompare);
    appendDouble(e.clampHighCompare);
    appendPod(static_cast<int32_t>(e.activationPending));
    appendPod(static_cast<int32_t>(e.activationPendingSlot));
    appendPod(static_cast<int32_t>(e.residualPendingSlot));
    appendPod(static_cast<int32_t>(e.residualPendingOperand));
    const auto& c = slot.fusedChain;
    const uint8_t cbits = (c.isFusedChainHead ? 1u : 0u) | (c.fusedChainHasClip ? 2u : 0u) |
                          (c.isFusedChainTail ? 4u : 0u);
    appendPod(cbits);
    appendPod(static_cast<int32_t>(c.fusedChainLength));
    if (cbits != 0 || c.fusedChainLength != 0) {
      for (int m = 0; m < graph::MAX_FUSED_CHAIN; ++m) {
        appendPod(static_cast<int32_t>(c.fusedChainOpCodes[m]));
        appendPod(static_cast<int32_t>(c.fusedChainSlots[m]));
        appendPod(static_cast<int32_t>(c.fusedChainSecondaryInputSources[m]));
        appendPod(static_cast<int32_t>(c.fusedChainSecondaryPolicy[m]));
        appendDouble(c.fusedChainSecondaryConstant[m]);
      }
      appendDouble(c.fusedChainClipMin);
      appendDouble(c.fusedChainClipMax);
    }
  }
  appendPod(static_cast<int64_t>(slot.opTraits));

  // DeviceProfile (thread-local memoized binary encoding, 4-entry cache).
  const auto& dev = slot.device;
  struct CachedDevBin {
    bool valid = false;
    bool scrubbedOrdinal = false;
    kernelspec::DeviceProfile profile;
    std::string encoded;
  };
  thread_local CachedDevBin devCache[4];
  thread_local size_t devNext = 0;
  auto devEqual = [](const kernelspec::DeviceProfile& a, const kernelspec::DeviceProfile& b, bool ignoreOrd) {
    return a.engine == b.engine && a.deviceId == b.deviceId && a.acceleratorName == b.acceleratorName &&
           (ignoreOrd || a.ordinal == b.ordinal) &&
           a.fp16 == b.fp16 && a.bf16 == b.bf16 && a.fp8 == b.fp8 && a.fp64 == b.fp64 &&
           a.int64 == b.int64 && a.int8 == b.int8 && a.storage16 == b.storage16 && a.storage8 == b.storage8 &&
           a.int8Dot == b.int8Dot && a.subgroups == b.subgroups && a.atomics == b.atomics &&
           a.hostMemory == b.hostMemory && a.mapExtentsFromShapeTable == b.mapExtentsFromShapeTable &&
           a.subgroupSize == b.subgroupSize && a.maxWorkgroupSize == b.maxWorkgroupSize &&
           a.maxGroupCountX == b.maxGroupCountX && a.sharedMemoryBytes == b.sharedMemoryBytes &&
           a.fusedWorkingSetBytes == b.fusedWorkingSetBytes && a.registerFileBytes == b.registerFileBytes &&
           a.maxScanTileWidth == b.maxScanTileWidth &&
           a.floatEnvironment.arithmeticPreservesSubnormals == b.floatEnvironment.arithmeticPreservesSubnormals &&
           a.floatEnvironment.comparisonsPreserveSubnormals == b.floatEnvironment.comparisonsPreserveSubnormals &&
           a.floatEnvironment.conversionsPreserveSubnormals == b.floatEnvironment.conversionsPreserveSubnormals &&
           a.floatEnvironment.halfConversionsPreserveSubnormals == b.floatEnvironment.halfConversionsPreserveSubnormals &&
           a.floatEnvironment.bfloat16ConversionsPreserveSubnormals == b.floatEnvironment.bfloat16ConversionsPreserveSubnormals &&
           a.floatEnvironment.preservesSignedZero == b.floatEnvironment.preservesSignedZero &&
           a.floatEnvironment.preservesInfNan == b.floatEnvironment.preservesInfNan &&
           a.storageTypes == b.storageTypes && a.computeTypes == b.computeTypes &&
           a.matrixUnitTypes == b.matrixUnitTypes && a.atomicTypes == b.atomicTypes &&
           a.quantizedFormats == b.quantizedFormats && a.apis.size() == b.apis.size();
  };
  bool devHit = false;
  for (size_t i = 0; i < 4; ++i) {
    if (devCache[i].valid && devCache[i].scrubbedOrdinal == scrubDynamicExtents &&
        devEqual(devCache[i].profile, dev, scrubDynamicExtents)) {
      bool apisMatch = true;
      for (size_t k = 0; k < dev.apis.size(); ++k) {
        if (devCache[i].profile.apis[k].name != dev.apis[k].name ||
            devCache[i].profile.apis[k].revision != dev.apis[k].revision) {
          apisMatch = false;
          break;
        }
      }
      if (apisMatch) {
        out.append(devCache[i].encoded);
        devHit = true;
        break;
      }
    }
  }
  if (!devHit) {
    const size_t startPos = out.size();
    appendStr(dev.engine);
    appendStr(dev.deviceId);
    appendStr(dev.acceleratorName);
    appendPod(static_cast<int32_t>(scrubDynamicExtents ? -1 : dev.ordinal));
    appendTypes(dev.storageTypes);
    appendTypes(dev.computeTypes);
    const uint32_t capBits =
        (dev.fp16 ? 1u : 0u) | (dev.bf16 ? 2u : 0u) | (dev.fp8 ? 4u : 0u) | (dev.fp64 ? 8u : 0u) |
        (dev.int64 ? 16u : 0u) | (dev.int8 ? 32u : 0u) | (dev.storage16 ? 64u : 0u) | (dev.storage8 ? 128u : 0u) |
        (dev.int8Dot ? 256u : 0u) | (dev.subgroups ? 512u : 0u) | (dev.atomics ? 1024u : 0u) |
        (dev.hostMemory ? 2048u : 0u) | (dev.mapExtentsFromShapeTable ? 4096u : 0u);
    appendPod(capBits);
    const auto& fl = dev.floatEnvironment;
    const uint8_t flBits =
        (fl.arithmeticPreservesSubnormals ? 1u : 0u) | (fl.comparisonsPreserveSubnormals ? 2u : 0u) |
        (fl.conversionsPreserveSubnormals ? 4u : 0u) | (fl.halfConversionsPreserveSubnormals ? 8u : 0u) |
        (fl.bfloat16ConversionsPreserveSubnormals ? 16u : 0u) | (fl.preservesSignedZero ? 32u : 0u) |
        (fl.preservesInfNan ? 64u : 0u);
    appendPod(flBits);
    appendPod(static_cast<int32_t>(dev.subgroupSize));
    appendPod(static_cast<int32_t>(dev.maxWorkgroupSize));
    appendPod(static_cast<int32_t>(dev.maxGroupCountX));
    appendPod(static_cast<int64_t>(dev.sharedMemoryBytes));
    appendPod(static_cast<int64_t>(dev.fusedWorkingSetBytes));
    appendPod(static_cast<int64_t>(dev.registerFileBytes));
    appendPod(static_cast<int32_t>(dev.maxScanTileWidth));
    appendTypes(dev.matrixUnitTypes);
    appendTypes(dev.atomicTypes);
    appendPod(static_cast<uint32_t>(dev.quantizedFormats.size()));
    for (auto qf : dev.quantizedFormats) appendPod(static_cast<int32_t>(qf));
    appendPod(static_cast<uint32_t>(dev.apis.size()));
    for (const auto& api : dev.apis) {
      appendStr(api.name);
      appendPod(static_cast<int32_t>(api.revision));
    }
    CachedDevBin& dst = devCache[devNext++ & 3u];
    dst.profile = dev;
    dst.scrubbedOrdinal = scrubDynamicExtents;
    dst.encoded.assign(out.data() + startPos, out.size() - startPos);
    dst.valid = true;
  }
  appendStr(slot.rejection);
  appendPod(static_cast<uint8_t>(slot.compilation.runtimeCompilationAllowed ? 1u : 0u));
  appendStr(slot.compilation.runtimeArtifactDirectory);
  appendStr(slot.compilation.artifactOutputDirectory);
  if (kernelspec::hasActiveKernelTunings()) {
    appendStr(kernelspec::kernelTuningsDigest());
  }
}

bool rowMayHaveHostRuntimeGuard(const kernelspec::KernelSpec* row) {
  if (row == nullptr) return true;
  if (row->category == kernelspec::KernelCategory::DATA_MOVEMENT &&
      row->sourceCoordKind == kernelspec::SourceCoordKind::INDIRECT &&
      row->indexMovement.indexOperand >= 0 &&
      !row->indexMovement.zeroFillOutOfRange && !row->indexMovement.clampOutOfRange &&
      !row->indexMovement.tadIArgs) {
    return true;
  }
  if (row->kvCacheExpansion != kernelspec::KvCacheExpansion::NONE) return true;
  if (row->layoutExpansion == kernelspec::LayoutExpansion::BAND_MASK) return true;
  const std::string& n = row->name;
  if (n == "onnx_multi_head_attention" || n == "dot_product_attention_v2" ||
      n == "polygamma" || n == "invert_permutation" || n == "confusion_matrix" ||
      n == "compat_sparse_to_dense" || n == "modelopt_fp8_linear" || n == "modelopt_nvfp4_linear" ||
      n == "matmul" || n == "gru" || n == "gru_bp" || n == "reverse_sequence") {
    return true;
  }
  return false;
}

bool isDenseNarrowDynamicTemplateOperand(const kernelspec::SlotOperand& op,
                                         bool allowStridedPositiveSlice,
                                         bool allowScalar,
                                         LongType& outTotalRows) {
  if ((op.shape.empty() && !allowScalar) || (op.order != 'c' && op.shape.size() > 1u) || op.flaggedEmpty ||
      op.quantFormat != kernelspec::QuantFormat::NONE ||
      op.valuesKeyed || op.valuesPending || op.keyedRangeKnown ||
      op.values.size() > 64u ||
      ((!op.values.empty() || op.valuesKnown) && op.inputRole != sd::ops::InputRole::DATA) ||
      op.strides.size() != op.shape.size()) {
    return false;
  }
  if (op.shape.empty()) {
    outTotalRows = 1;
    return true;
  }
  LongType running = 1;
  LongType maxOffset = 0;
  for (size_t d = op.shape.size(); d-- > 0;) {
    const LongType ext = op.shape[d];
    if (ext <= 0) return false;
    const LongType st = op.strides[d];
    if (ext > 1) {
      if (allowStridedPositiveSlice) {
        if (st <= 0) return false;
        if (d + 1 == op.shape.size() && st != 1) return false;
        if (st < running) return false;
        const LongType span = ext - 1;
        if (st > (static_cast<LongType>(std::numeric_limits<int32_t>::max()) - maxOffset) / span) return false;
        maxOffset += span * st;
      } else {
        if (st != running) return false;
      }
    }
    if (ext > 0 && running > static_cast<LongType>(std::numeric_limits<int32_t>::max()) / ext) return false;
    running *= ext;
  }
  outTotalRows = running;
  return running > 0;
}

bool canUseDynamicExtentTemplate(const kernelspec::SlotDescriptor& described, LongType& outTotalRows) {
  if (described.resolvedRow != nullptr || !described.rejection.empty() ||
      described.opName == "fused_elementwise_chain" ||
      !described.sameInputViews.empty() || !described.sArgs.empty() ||
      described.outputs.size() != 1u) {
    return false;
  }
  for (uint8_t opt : described.optionalOutputs) {
    if (opt != 0) return false;
  }
  const bool allowStridedInput =
      (described.opName == "conv1d" || described.opName == "deconv2d" || described.iArgs.empty());
  LongType dummy = 0;
  for (const auto& inp : described.inputs) {
    if (!isDenseNarrowDynamicTemplateOperand(inp, allowStridedInput, /*allowScalar=*/described.iArgs.empty(), dummy)) {
      return false;
    }
  }
  return isDenseNarrowDynamicTemplateOperand(
      described.outputs[0], /*allowStridedPositiveSlice=*/false, /*allowScalar=*/false, outTotalRows);
}

void normalizeSizeOneStridesC(kernelspec::SlotOperand& op) {
  const size_t rank = op.shape.size();
  if (rank == 0 || op.strides.size() != rank) return;
  for (size_t i = rank; i-- > 0;) {
    if (op.shape[i] == 1) {
      op.strides[i] = (i + 1 == rank) ? 1 : op.strides[i + 1] * op.shape[i + 1];
    }
  }
}

void applyCanonicalizedCarrierTypes(const std::vector<std::string>& types,
                                    const std::vector<uint8_t>& canonicalizableArg,
                                    bool canonicalizeScratchArg,
                                    std::vector<std::string>& outTypes) {
  outTypes = types;
  for (size_t a = 0; a < outTypes.size() && a < canonicalizableArg.size(); ++a) {
    if (canonicalizableArg[a] == 0) continue;
    const size_t xPos = outTypes[a].find('x');
    if (xPos != std::string::npos) {
      outTypes[a] = "2" + outTypes[a].substr(xPos);
    }
  }
  if (canonicalizeScratchArg && outTypes.size() >= 2u) {
    const size_t scratchArgIdx = outTypes.size() - 2u;
    const size_t xPos = outTypes[scratchArgIdx].find('x');
    if (xPos != std::string::npos) {
      outTypes[scratchArgIdx] = "2" + outTypes[scratchArgIdx].substr(xPos);
    }
  }
}

struct CachedCanonicalStage {
  size_t stageIndex = 0;
  bool allBackingNarrow = false;
  bool eligible = false;
  bool canonicalizeScratchArg = false;
  kernelspec::SlotDescriptor slot;
  std::string encodedSlot;
};

struct CachedCarriedDispatch {
  kernelspec::RowDispatch dispatch;
  kernelspec::KernelStages stages;
  kernelspec::DispatchKernel kernel;
  mutable std::mutex canonicalMutex;
  mutable std::vector<CachedCanonicalStage> canonicalStages;
};

#if defined(__ANDROID__)
constexpr size_t kMaxCarriedDispatchCacheEntries = 512u;
#else
constexpr size_t kMaxCarriedDispatchCacheEntries = 4096u;
#endif

struct CarriedDispatchCache {
  std::mutex mutex;
  uint64_t oracleStamp = 0;
  std::unordered_map<std::string, std::shared_ptr<const CachedCarriedDispatch>> entries;
};

CarriedDispatchCache& carriedDispatchCache() {
  static auto* cache = new CarriedDispatchCache();
  return *cache;
}

struct CachedDynamicExtentTemplate {
  kernelspec::RowDispatch describedDispatch;
  kernelspec::SlotDescriptor carried;
  kernelspec::RowDispatch dispatch;
  kernelspec::KernelStages stages;
  kernelspec::DispatchKernel kernel;
  bool hasCanonical = false;
  int convTileTier = -1;
  kernelspec::SlotDescriptor canonicalSlot;
  std::string canonicalEncodedSlot;
};

struct DynamicExtentTemplateCache {
  std::mutex mutex;
  uint64_t oracleStamp = 0;
  std::unordered_map<std::string, std::vector<std::shared_ptr<const CachedDynamicExtentTemplate>>> entries;
};

DynamicExtentTemplateCache& dynamicExtentTemplateCache() {
  static auto* cache = new DynamicExtentTemplateCache();
  return *cache;
}

bool computeConvCanonicalTileTier(const kernelspec::ConvolutionContract& c,
                                  const kernelspec::DeviceProfile& device,
                                  const kernelspec::SlotDescriptor& slot,
                                  bool hasDeconv1dRuntimeSP,
                                  int& outTier) {
  outTier = -1;
  if (!c.supported() || !c.bindings.supported() || c.temporalHistory || c.activation != 0 ||
      c.padMode != kernelspec::ConvPadMode::VALID || slot.outputs.empty()) {
    return false;
  }
  const int spatial = static_cast<int>(c.rank);
  const size_t rank = static_cast<size_t>(2 + spatial);
  if (c.bindings.data < 0 || static_cast<size_t>(c.bindings.data) >= slot.inputs.size() ||
      c.bindings.weights < 0 || static_cast<size_t>(c.bindings.weights) >= slot.inputs.size() ||
      c.wFormat < 0 || c.wFormat > 2) {
    return false;
  }
  const auto& xOp = slot.inputs[static_cast<size_t>(c.bindings.data)];
  const auto& wOp = slot.inputs[static_cast<size_t>(c.bindings.weights)];
  const auto& yOp = slot.outputs[0];
  if (xOp.shape.size() != rank || wOp.shape.size() != rank || yOp.shape.size() != rank) return false;
  const bool narrowSubgroupGpu =
      (device.subgroupSize > 0 && device.subgroupSize <= 16) ||
      (!device.subgroups && device.subgroupSize == 0);
  const size_t cAxis = c.isNCHW ? 1u : (rank - 1u);
  const size_t spAxis0 = c.isNCHW ? 2u : 1u;
  const LongType origBatch = yOp.shape[0];
  const LongType origYChannels = yOp.shape[cAxis];
  int tunedConvTileTier = -1;
  if (kernelspec::hasActiveKernelTunings()) {
    kernelspec::KernelTuningQuery tq;
    tq.backend = "vulkan";
    tq.deviceName = device.acceleratorName;
    tq.deviceId = device.deviceId;
    tq.subgroupSize = device.subgroupSize;
    tq.opName = slot.opName;
    tq.category = "CONVOLUTION";
    tq.dtype = DataTypeUtils::asString(xOp.type);
    tq.rows = origYChannels;
    tq.cols = (spatial == 1) ? yOp.shape[spAxis0] : yOp.shape[spAxis0 + 1];
    tq.numel = origBatch * origYChannels * tq.cols;
    const kernelspec::ResolvedKernelTuning tuned = kernelspec::resolveKernelTuning(tq);
    if (tuned.matched && tuned.config.convTileTier >= 0) {
      tunedConvTileTier = tuned.config.convTileTier;
    }
  }
  if (c.expansion == kernelspec::ConvolutionExpansion::CONV_IM2COL_GEMM &&
      spatial == 1 && c.stride[0] >= 1) {
    if (!narrowSubgroupGpu && tunedConvTileTier >= 0) {
      outTier = std::min(3, tunedConvTileTier);
      return true;
    }
    const LongType origOutW = yOp.shape[spAxis0];
    const bool useBigConv1dTile =
        !narrowSubgroupGpu && origBatch > 0 && origYChannels >= 64 && origOutW >= 64 &&
        origBatch * ((origYChannels + 63) / 64) * ((origOutW + 63) / 64) >= 96;
    const LongType tiles32x64 =
        (origBatch > 0 && origYChannels >= 32 && origOutW >= 64)
            ? (origBatch * ((origYChannels + 31) / 32) * ((origOutW + 63) / 64))
            : 0;
    const bool useWideMidConv1dTile =
        !useBigConv1dTile && !narrowSubgroupGpu &&
        ((tiles32x64 >= 96 && tiles32x64 <= 128) || tiles32x64 >= 224);
    const bool useMid32Conv1dTile =
        !useBigConv1dTile && !useWideMidConv1dTile && !narrowSubgroupGpu &&
        origBatch > 0 && origYChannels >= 32 && origOutW >= 32 &&
        origBatch * ((origYChannels + 31) / 32) * ((origOutW + 31) / 32) >= 96;
    outTier = useBigConv1dTile ? 3 : (useWideMidConv1dTile ? 2 : (useMid32Conv1dTile ? 1 : 0));
    return true;
  }
  if (c.expansion == kernelspec::ConvolutionExpansion::DECONV_GEMM_COL2IM &&
      spatial == 2 && c.kernel[0] == 1 && c.stride[0] == 1 && c.dilation[0] == 1 &&
      c.padBefore[0] == 0 && c.dilation[1] == 1 && (hasDeconv1dRuntimeSP || c.stride[1] > 1) &&
      c.padBefore[1] >= 0 && c.stride[1] >= 1) {
    const LongType origOutH = yOp.shape[spAxis0];
    const LongType origOutW2 = yOp.shape[spAxis0 + 1];
    const LongType origSW = c.stride[1];
    const LongType origQCount = (origOutW2 > 0 && origSW > 0) ? ((origOutW2 + origSW - 1) / origSW) : 0;
    const LongType deconvTiles64 =
        (origBatch > 0 && origOutH > 0 && origSW > 0 && origYChannels >= 64 && origQCount >= 64)
            ? (origBatch * origOutH * origSW * ((origYChannels + 63) / 64) * ((origQCount + 63) / 64))
            : 0;
    if (!narrowSubgroupGpu && tunedConvTileTier >= 0) {
      outTier = (tunedConvTileTier >= 1) ? 1 : 0;
      return true;
    }
    outTier = (!narrowSubgroupGpu && deconvTiles64 >= 128) ? 1 : 0;
    return true;
  }
  return false;
}

bool matchConvDynamicTemplate(const CachedDynamicExtentTemplate& tmpl,
                              const kernelspec::SlotDescriptor& described) {
  const auto& dd = tmpl.describedDispatch;
  if (dd.kind != kernelspec::RowProgramKind::CONVOLUTION) return false;
  const kernelspec::ConvolutionContract& c = dd.convolution;
  const kernelspec::ConvolutionBindings& b = c.bindings;
  const int spatial = static_cast<int>(c.rank);
  const size_t rank = static_cast<size_t>(2 + spatial);
  if (b.data < 0 || static_cast<size_t>(b.data) >= described.inputs.size() ||
      b.weights < 0 || static_cast<size_t>(b.weights) >= described.inputs.size() ||
      described.outputs.size() != 1u) {
    return false;
  }
  const auto& xOp = described.inputs[static_cast<size_t>(b.data)];
  const auto& wOp = described.inputs[static_cast<size_t>(b.weights)];
  const auto& yOp = described.outputs[0];
  if (xOp.shape.size() != rank || wOp.shape.size() != rank || yOp.shape.size() != rank) return false;
  if (xOp.shape[0] != yOp.shape[0]) return false;
  const size_t cAxis = c.isNCHW ? 1u : (rank - 1u);
  const size_t spAxis0 = c.isNCHW ? 2u : 1u;
  size_t wTapAxis[2] = {0, 0};
  size_t wInAxis = 0, wOutAxis = 0;
  if (c.wFormat == 0) {
    for (int dim = 0; dim < spatial; ++dim) wTapAxis[dim] = static_cast<size_t>(dim);
    wInAxis = static_cast<size_t>(spatial);
    wOutAxis = static_cast<size_t>(spatial + 1);
  } else if (c.wFormat == 1) {
    wOutAxis = 0;
    wInAxis = 1;
    for (int dim = 0; dim < spatial; ++dim) wTapAxis[dim] = static_cast<size_t>(2 + dim);
  } else {
    wOutAxis = 0;
    for (int dim = 0; dim < spatial; ++dim) wTapAxis[dim] = static_cast<size_t>(1 + dim);
    wInAxis = static_cast<size_t>(spatial + 1);
  }
  const bool isDeconv = c.expansion == kernelspec::ConvolutionExpansion::DECONV_GEMM_COL2IM;
  if (isDeconv) {
    if (wOp.shape[wOutAxis] != xOp.shape[cAxis] || wOp.shape[wInAxis] != yOp.shape[cAxis]) return false;
  } else {
    if (wOp.shape[wInAxis] != xOp.shape[cAxis] || wOp.shape[wOutAxis] != yOp.shape[cAxis]) return false;
  }
  for (int dim = 0; dim < spatial; ++dim) {
    if (wOp.shape[wTapAxis[dim]] != c.kernel[dim]) return false;
  }
  if (c.hasBias) {
    if (b.bias < 0 || static_cast<size_t>(b.bias) >= described.inputs.size()) return false;
    const auto& biasOp = described.inputs[static_cast<size_t>(b.bias)];
    if (biasOp.shape.size() != 1u || biasOp.shape[0] != yOp.shape[cAxis]) return false;
  }
  if (!isDeconv) {
    const LongType effK = (c.kernel[0] - 1) * c.dilation[0] + 1;
    const LongType num = xOp.shape[spAxis0] + c.padBefore[0] + c.padAfter[0] - effK;
    if (num < 0 || num / c.stride[0] + 1 != yOp.shape[spAxis0]) return false;
  } else {
    if (xOp.shape[spAxis0] != yOp.shape[spAxis0]) return false;
    const LongType expectedOutW = (xOp.shape[spAxis0 + 1] - 1) * c.stride[1] + c.kernel[1] - 2 * c.padBefore[1];
    if (expectedOutW != yOp.shape[spAxis0 + 1]) return false;
  }
  const bool hasDeconv1dRuntimeSP =
      isDeconv && spatial == 2 && dd.shapeTableIArgs.size() == 2u &&
      dd.shapeTableIArgs[0] == 3 && dd.shapeTableIArgs[1] == 5;
  int liveTier = -1;
  if (!computeConvCanonicalTileTier(c, described.device, described, hasDeconv1dRuntimeSP, liveTier)) {
    return false;
  }
  return liveTier == tmpl.convTileTier;
}

struct CachedRecordOpDispatch {
  kernelspec::RowDispatch describedDispatch;
  kernelspec::SlotDescriptor carried;
  kernelspec::RowDispatch dispatch;
  std::shared_ptr<const CachedCarriedDispatch> carriedRef;
  bool hasStagesAndKernel = false;
  kernelspec::KernelStages stages;
  kernelspec::DispatchKernel kernel;
  bool hasDynamicCanonical = false;
  kernelspec::SlotDescriptor dynamicCanonicalSlot;
  std::string dynamicCanonicalEncodedSlot;
};

#if defined(__ANDROID__)
constexpr size_t kMaxRecordOpDispatchCacheEntries = 512u;
#else
constexpr size_t kMaxRecordOpDispatchCacheEntries = 4096u;
#endif

struct RecordOpDispatchCache {
  std::mutex mutex;
  uint64_t oracleStamp = 0;
  std::unordered_map<std::string, std::shared_ptr<const CachedRecordOpDispatch>> entries;
};

RecordOpDispatchCache& recordOpDispatchCache() {
  static auto* cache = new RecordOpDispatchCache();
  return *cache;
}

// Per-active-recorder thread-local fast index for O(1) DataBuffer->binding lookup,
// shared zero-offset operand offset table, and suballocated 64 KiB eager staged
// arena (Wave 126: replaces per-op VulkanMemoryPool::allocate + vkCmdUpdateBuffer
// + vkCmdPipelineBarrier + wavefront flush with O(1) slice append + 1 batched
// upload in prepareReplayInputs).
// NOTE: A VulkanSegmentRecorder may be constructed on thread A and destroyed on
// thread B (e.g. GC/finalizer retiring a stream fence). Both the constructor and
// destructor clear matching entries, and firstBindingBuffer / buffer+generation
// guard against cross-thread pointer-reuse (ABA) even if a stale TLS entry survives.
struct RecorderFastState {
  const VulkanSegmentRecorder* recorder = nullptr;
  size_t indexedBindings = 0;
  const DataBuffer* firstBindingBuffer = nullptr;
  std::unordered_map<const DataBuffer*, size_t> bindingIndexByBuffer;
  int zeroOffsetStagedIndex = -1;
  VkBuffer zeroOffsetBuffer = VK_NULL_HANDLE;
  uint64_t zeroOffsetGeneration = 0;
  size_t eagerArenaOwnerIndex = SIZE_MAX;
  VkBuffer eagerArenaBuffer = VK_NULL_HANDLE;
  uint64_t eagerArenaGeneration = 0;
  VkDeviceSize eagerArenaCapacity = 0;
  VkDeviceSize eagerArenaCursor = 0;
};

thread_local RecorderFastState tlsRecorderFastState;
thread_local bool tlsAllowEagerStagedArena = true;

struct ScopedDisableEagerStagedArena {
  bool prev;
  explicit ScopedDisableEagerStagedArena(bool disable) : prev(tlsAllowEagerStagedArena) {
    if (disable) tlsAllowEagerStagedArena = false;
  }
  ~ScopedDisableEagerStagedArena() { tlsAllowEagerStagedArena = prev; }
};

template <typename BindingT>
inline bool isEagerArenaSlice(const BindingT* op) {
  return op != nullptr && op->dataBuffer == nullptr && op->specialToken == nullptr && !op->ownsAllocation;
}

template <typename BindingT>
inline VkDeviceSize operandSliceByteOffset(const BindingT* op) {
  return isEagerArenaSlice(op) ? op->exactLenBytes : 0u;
}

void resetRecorderFastState(const VulkanSegmentRecorder* rec) {
  tlsRecorderFastState.recorder = rec;
  tlsRecorderFastState.indexedBindings = 0;
  tlsRecorderFastState.firstBindingBuffer = nullptr;
  tlsRecorderFastState.bindingIndexByBuffer.clear();
  tlsRecorderFastState.zeroOffsetStagedIndex = -1;
  tlsRecorderFastState.zeroOffsetBuffer = VK_NULL_HANDLE;
  tlsRecorderFastState.zeroOffsetGeneration = 0;
  tlsRecorderFastState.eagerArenaOwnerIndex = SIZE_MAX;
  tlsRecorderFastState.eagerArenaBuffer = VK_NULL_HANDLE;
  tlsRecorderFastState.eagerArenaGeneration = 0;
  tlsRecorderFastState.eagerArenaCapacity = 0;
  tlsRecorderFastState.eagerArenaCursor = 0;
}

void clearRecorderFastStateIfMatch(const VulkanSegmentRecorder* rec) {
  if (tlsRecorderFastState.recorder == rec) {
    resetRecorderFastState(nullptr);
  }
}

// Wave 103: Persistent coherent weight pre-pack state per VulkanSegmentRecorder.
// Constant/external weights for conv1d:w_pack and lstmLayer:wh_pack are packed once
// out-of-band in prepareReplayInputs() via stream->enqueueCommands() and coherently
// invalidated whenever DataBuffer identity, Vulkan allocation/generation, write tick,
// live rebind/upload, or staged shape/offset tables change.
struct VulkanPrepackDispatch {
  size_t weightBindingIndex = SIZE_MAX;
  VkPipeline pipeline = VK_NULL_HANDLE;
  VkPipelineLayout pipelineLayout = VK_NULL_HANDLE;
  VkDescriptorSet descriptorSet = VK_NULL_HANDLE;
  uint32_t groupCountX = 1;
  uint32_t groupCountY = 1;
  uint32_t groupCountZ = 1;
  bool packedValid = false;
  const DataBuffer* packedDataBuffer = nullptr;
  void* packedSpecialToken = nullptr;
  uint64_t packedGeneration = 0;
  LongType packedWriteTick = -1;
};

struct VulkanRecorderPrepackState {
  std::vector<VulkanPrepackDispatch> items;
  size_t persistentBytes = 0;
};

std::mutex& prepackStateMutex() {
  static std::mutex m;
  return m;
}

std::unordered_map<const VulkanSegmentRecorder*, VulkanRecorderPrepackState>& prepackStates() {
  static std::unordered_map<const VulkanSegmentRecorder*, VulkanRecorderPrepackState> states;
  return states;
}

std::atomic<size_t> gActivePrepackRecorders{0};
thread_local VulkanPrepackDispatch* tlsPrepackCaptureTarget_ = nullptr;

void clearPrepackStateForRecorder(const VulkanSegmentRecorder* rec) {
  std::lock_guard<std::mutex> lock(prepackStateMutex());
  auto& states = prepackStates();
  const size_t erased = states.erase(rec);
  if (erased > 0) {
    gActivePrepackRecorders.store(states.size(), std::memory_order_release);
  }
}

size_t getPrepackPersistentBytes(const VulkanSegmentRecorder* rec) {
  std::lock_guard<std::mutex> lock(prepackStateMutex());
  auto& states = prepackStates();
  auto it = states.find(rec);
  return (it != states.end()) ? it->second.persistentBytes : 0u;
}

void registerPrepackDispatch(const VulkanSegmentRecorder* rec,
                             const VulkanPrepackDispatch& item,
                             size_t addedBytes) {
  std::lock_guard<std::mutex> lock(prepackStateMutex());
  auto& states = prepackStates();
  auto& st = states[rec];
  st.items.push_back(item);
  st.persistentBytes += addedBytes;
  gActivePrepackRecorders.store(states.size(), std::memory_order_release);
}

// Wave 124: Device-scoped coherent persistent weight pre-pack cache for eager mode
// (conv1d:w_pack / deconv2d:w_pack). Keyed on (device, stream, DataBuffer, specialToken,
// generation, writeTick, weight geometry/strides, wFormat, isDeconv, bytes) so frozen
// model weights in dynamic-shape eager segments (e.g. Piper Vocoder seg=[3599-3945])
// pack ONCE across sentences and skip w_pack + unlock conv1d:packed for kW=1 / small-oW.
struct EagerWPackKey {
  VkDevice logicalDevice = VK_NULL_HANDLE;
  const VulkanExecutionStream* stream = nullptr;
  const DataBuffer* dataBuffer = nullptr;
  void* specialToken = nullptr;
  uint64_t generation = 0;
  LongType writeTick = -1;
  uint8_t isDeconv = 0;
  int32_t wFormat = 0;
  int32_t wType = 0;
  int64_t oC = 0;
  int64_t iC = 0;
  int64_t kW = 0;
  int64_t wStrides[4] = {0, 0, 0, 0};
  VkDeviceSize wPackBytes = 0;

  bool operator==(const EagerWPackKey& o) const {
    return logicalDevice == o.logicalDevice && stream == o.stream &&
           dataBuffer == o.dataBuffer && specialToken == o.specialToken &&
           generation == o.generation && writeTick == o.writeTick &&
           isDeconv == o.isDeconv && wFormat == o.wFormat && wType == o.wType &&
           oC == o.oC && iC == o.iC && kW == o.kW &&
           wStrides[0] == o.wStrides[0] && wStrides[1] == o.wStrides[1] &&
           wStrides[2] == o.wStrides[2] && wStrides[3] == o.wStrides[3] &&
           wPackBytes == o.wPackBytes;
  }
};

struct EagerWPackEntry {
  EagerWPackKey key;
  std::shared_ptr<VulkanSharedScratchEntry> scratch;
  const VulkanSegmentRecorder* pendingRecorder = nullptr;
  bool committed = false;
  uint64_t lastUsedSeq = 0;
};

struct EagerWPackCacheState {
  std::mutex mutex;
  std::unordered_map<VkDevice, std::vector<EagerWPackEntry>> byDevice;
  uint64_t seq = 0;
};

EagerWPackCacheState& eagerWPackCache() {
  static auto* cache = new EagerWPackCacheState();
  return *cache;
}

std::atomic<size_t> gPendingEagerWPackCount{0};

void commitPendingEagerWPackForRecorder(const VulkanSegmentRecorder* rec) {
  if (rec == nullptr || gPendingEagerWPackCount.load(std::memory_order_acquire) == 0) return;
  auto& cache = eagerWPackCache();
  std::lock_guard<std::mutex> lock(cache.mutex);
  size_t remainingPending = 0;
  for (auto& kv : cache.byDevice) {
    for (auto& e : kv.second) {
      if (e.pendingRecorder == rec) {
        e.pendingRecorder = nullptr;
        e.committed = true;
      } else if (e.pendingRecorder != nullptr) {
        ++remainingPending;
      }
    }
  }
  gPendingEagerWPackCount.store(remainingPending, std::memory_order_release);
}

void abortPendingEagerWPackForRecorder(const VulkanSegmentRecorder* rec) {
  if (rec == nullptr || gPendingEagerWPackCount.load(std::memory_order_acquire) == 0) return;
  std::vector<std::shared_ptr<VulkanSharedScratchEntry>> retired;
  {
    auto& cache = eagerWPackCache();
    std::lock_guard<std::mutex> lock(cache.mutex);
    size_t remainingPending = 0;
    for (auto& kv : cache.byDevice) {
      auto& vec = kv.second;
      for (size_t i = 0; i < vec.size();) {
        if (vec[i].pendingRecorder == rec) {
          retired.push_back(std::move(vec[i].scratch));
          vec[i] = std::move(vec.back());
          vec.pop_back();
        } else {
          if (vec[i].pendingRecorder != nullptr) ++remainingPending;
          ++i;
        }
      }
    }
    gPendingEagerWPackCount.store(remainingPending, std::memory_order_release);
  }
  retired.clear();
}

void drainEagerWPackForDevice(VkDevice dev) {
  if (dev == VK_NULL_HANDLE) return;
  std::vector<std::shared_ptr<VulkanSharedScratchEntry>> retired;
  {
    auto& cache = eagerWPackCache();
    std::lock_guard<std::mutex> lock(cache.mutex);
    auto it = cache.byDevice.find(dev);
    if (it != cache.byDevice.end()) {
      retired.reserve(it->second.size());
      for (auto& e : it->second) {
        retired.push_back(std::move(e.scratch));
      }
      cache.byDevice.erase(it);
    }
    size_t remainingPending = 0;
    for (const auto& kv : cache.byDevice) {
      for (const auto& e : kv.second) {
        if (e.pendingRecorder != nullptr) ++remainingPending;
      }
    }
    gPendingEagerWPackCount.store(remainingPending, std::memory_order_release);
  }
  retired.clear();
}

struct RecorderPhaseTimingStats {
  const VulkanSegmentRecorder* recorder = nullptr;
  int ops = 0;
  double dispatchUs = 0.0;
  double bindUs = 0.0;
  double canonUs = 0.0;
  double stageUs = 0.0;
  double evUs = 0.0;
};

thread_local RecorderPhaseTimingStats tlsRecorderTimingStats;

// Optional per-dispatch read mask parallel to declaredDispatchWrites_. When
// set (e.g. for multi-micro-stage LSTM precompute kernels whose carrier
// signature carries outputs/scratch untouched by earlier stages), operands
// marked neither write nor read are omitted from hazard tracking so
// independent stages (wx_proj / wh_pack) and parallel directions overlap.
thread_local const std::vector<uint8_t>* tlsDeclaredDispatchReads_ = nullptr;

// Dependency-aware wavefront scheduler for multi-slot Vulkan segment captures
// (Wave 45A). Buffers dispatches with their exact (VkBuffer, start, end) read
// and write ranges, computes ALAP dependency levels over the RAW+WAW+WAR DAG,
// and emits level-by-level through VulkanHazardTracker so independent branches
// (e.g. Kokoro forward+backward BiLSTM recur, HiFi-GAN 3-branch MRF ResBlocks,
// ALBERT Q/K/V) execute concurrently on separate SMs with minimal barriers.
struct DeferredVulkanDispatch {
  VkPipeline pipeline = VK_NULL_HANDLE;
  VkPipelineLayout pipelineLayout = VK_NULL_HANDLE;
  VkDescriptorSet descriptorSet = VK_NULL_HANDLE;
  uint32_t groupCountX = 0;
  uint32_t groupCountY = 0;
  uint32_t groupCountZ = 0;
  std::vector<VulkanHazardTracker::Range> reads;
  std::vector<VulkanHazardTracker::Range> writes;
  std::string profileLabel;
  bool hasProfileLabel = false;
};

struct VulkanWavefrontState {
  const VulkanSegmentRecorder* recorder = nullptr;
  VulkanReplayHandle* handle = nullptr;
  VulkanHazardTracker* tracker = nullptr;
  uint64_t* hazardEpoch = nullptr;
  std::vector<DeferredVulkanDispatch> queue;
  std::string pendingLabel;
  bool hasPendingLabel = false;
};

constexpr size_t kMaxVulkanWavefrontWindow = 512u;
thread_local VulkanWavefrontState tlsVulkanWavefront;

template <typename BindingT>
void extractOperandsHazardRanges(
    const std::vector<BindingT*>& operands,
    const std::vector<uint8_t>* declaredWrites,
    const std::vector<uint8_t>* declaredReads,
    const std::vector<std::pair<VkDeviceSize, VkDeviceSize>>* declaredRanges,
    std::vector<VulkanHazardTracker::Range>& reads,
    std::vector<VulkanHazardTracker::Range>& writes) {
  const bool exactWrites = declaredWrites != nullptr && declaredWrites->size() == operands.size();
  const bool exactReads = declaredReads != nullptr && declaredReads->size() == operands.size();
  const bool hasRanges = declaredRanges != nullptr && declaredRanges->size() == operands.size();
  reads.clear();
  writes.clear();
  reads.reserve(operands.size());
  writes.reserve(operands.size());
  for (size_t i = 0; i < operands.size(); ++i) {
    const auto* operand = operands[i];
    if (operand == nullptr || operand->buffer == VK_NULL_HANDLE) continue;
    const uint64_t bufHandle = reinterpret_cast<uint64_t>(operand->buffer);
    const VkDeviceSize baseOff = operandSliceByteOffset(operand);
    VkDeviceSize start = baseOff;
    VkDeviceSize end = baseOff + (operand->bytes > 0u ? operand->bytes : 1u);
    if (hasRanges) {
      const auto& r = (*declaredRanges)[i];
      if (r.second > r.first) {
        start = baseOff + r.first;
        end = baseOff + r.second;
      }
    }
    const VulkanHazardTracker::Range range{bufHandle, static_cast<uint64_t>(start), static_cast<uint64_t>(end)};
    const bool isWrite = exactWrites ? (*declaredWrites)[i] != 0 : true;
    if (isWrite) {
      writes.push_back(range);
    } else if (!exactReads || (*declaredReads)[i] != 0) {
      reads.push_back(range);
    }
  }
}

void flushTlsVulkanWavefrontQueue() {
  auto& wf = tlsVulkanWavefront;
  if (wf.queue.empty()) return;
  if (wf.handle == nullptr || wf.tracker == nullptr || wf.hazardEpoch == nullptr) {
    wf.queue.clear();
    return;
  }
  if (*wf.hazardEpoch != wf.handle->captureEpoch()) {
    *wf.hazardEpoch = wf.handle->captureEpoch();
    wf.tracker->clear();
  }
  auto emitOne = [&](const DeferredVulkanDispatch& d) {
    const VulkanHazardTracker::BarrierKind barrier = wf.tracker->checkAndRecord(d.reads, d.writes);
    if (barrier == VulkanHazardTracker::BarrierKind::MEMORY) {
      wf.handle->recordComputeBarrier();
    } else if (barrier == VulkanHazardTracker::BarrierKind::EXECUTION) {
      wf.handle->recordHazardBarrier(nullptr, 0, false);
    }
    if (d.hasProfileLabel) {
      wf.handle->setNextDispatchLabel(d.profileLabel);
    }
    wf.handle->recordDispatch(d.pipeline, d.pipelineLayout, d.descriptorSet,
                              d.groupCountX, d.groupCountY, d.groupCountZ, nullptr, 0u);
  };

  const size_t n = wf.queue.size();
  if (n == 1u) {
    emitOne(wf.queue[0]);
    wf.queue.clear();
    return;
  }

  auto overlapsAny = [](const std::vector<VulkanHazardTracker::Range>& xs,
                        const std::vector<VulkanHazardTracker::Range>& ys) -> bool {
    for (const auto& x : xs) {
      if (x.buffer == 0 || x.start >= x.end) continue;
      for (const auto& y : ys) {
        if (y.buffer == 0 || y.start >= y.end) continue;
        if (x.overlaps(y)) return true;
      }
    }
    return false;
  };
  auto conflicts = [&](const DeferredVulkanDispatch& a, const DeferredVulkanDispatch& b) -> bool {
    return overlapsAny(a.writes, b.reads) ||
           overlapsAny(a.writes, b.writes) ||
           overlapsAny(a.reads, b.writes);
  };

  std::vector<int> asap(n, 0);
  std::vector<std::vector<size_t>> succ(n);
  int maxLevel = 0;
  for (size_t i = 1; i < n; ++i) {
    for (size_t j = 0; j < i; ++j) {
      if (conflicts(wf.queue[j], wf.queue[i])) {
        succ[j].push_back(i);
        if (asap[j] + 1 > asap[i]) asap[i] = asap[j] + 1;
      }
    }
    if (asap[i] > maxLevel) maxLevel = asap[i];
  }

  // Fast exit for a pure serial chain where every dispatch depends on the previous one.
  if (static_cast<size_t>(maxLevel + 1) >= n) {
    for (size_t i = 0; i < n; ++i) emitOne(wf.queue[i]);
    wf.queue.clear();
    return;
  }

  // ALAP leveling pulls parallel branches into lockstep before shared consumers
  // or segment sinks (e.g. forward+backward BiLSTM recur, 3-branch MRF ResBlocks).
  std::vector<int> alap(n, maxLevel);
  for (size_t j = n; j-- > 0;) {
    for (size_t i : succ[j]) {
      if (alap[i] - 1 < alap[j]) alap[j] = alap[i] - 1;
    }
  }

  std::vector<size_t> order(n);
  for (size_t i = 0; i < n; ++i) order[i] = i;
  std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
    if (alap[a] != alap[b]) return alap[a] < alap[b];
    // Within each level, place dispatches that depend on an earlier level first
    // so one barrier synchronizes the level transition before fresh roots join.
    const int depA = asap[a] > 0 ? 0 : 1;
    const int depB = asap[b] > 0 ? 0 : 1;
    if (depA != depB) return depA < depB;
    return a < b;
  });

  for (size_t idx : order) {
    emitOne(wf.queue[idx]);
  }
  wf.queue.clear();
}

void flushRecorderTimingStatsIfMatch(const VulkanSegmentRecorder* rec) {
  if (tlsRecorderTimingStats.recorder != rec) return;
  if (tlsRecorderTimingStats.ops > 0 && DSP_DIAG_ENABLED(TIMING)) {
    const double n = static_cast<double>(tlsRecorderTimingStats.ops);
    const double total = tlsRecorderTimingStats.dispatchUs + tlsRecorderTimingStats.bindUs +
                         tlsRecorderTimingStats.canonUs + tlsRecorderTimingStats.stageUs +
                         tlsRecorderTimingStats.evUs;
    DSP_DIAG(TIMING,
             "VULKAN_RECORDER_TIMING ops=%d total_ms=%.3f avg_us=%.1f "
             "(dispatch=%.1f bind=%.1f canon=%.1f stage=%.1f ev=%.1f)",
             tlsRecorderTimingStats.ops, total / 1000.0, total / n,
             tlsRecorderTimingStats.dispatchUs / n, tlsRecorderTimingStats.bindUs / n,
             tlsRecorderTimingStats.canonUs / n, tlsRecorderTimingStats.stageUs / n,
             tlsRecorderTimingStats.evUs / n);
  }
  tlsRecorderTimingStats = RecorderPhaseTimingStats{};
}

// Host-side mirror of SHAPE_METADATA (shape_of / rank / size / size_at) outputs
// recorded inside reusable Vulkan graph segments. A recorded Vulkan segment's
// shapes are fixed for the lifetime of its command buffer (any shape drift
// invalidates and re-records the segment), so the exact metadata bytes produced
// by a SHAPE_METADATA op are invariant across replays. Restoring those bytes
// into the output DataBuffer's primary buffer and calling readPrimary() in
// markReplayOutputs() keeps BOTH special and primary actual, preventing
// downstream shape-control consumers from calling dspSynchronizeStream() + D2H
// readback just to recover host-known shape metadata.
struct MirroredShapeMetadataBinding {
  size_t bindingIndex = 0;
  std::vector<uint8_t> bytes;
};

std::mutex g_mirroredShapeMetadataMtx;
std::unordered_map<const VulkanSegmentRecorder*, std::vector<MirroredShapeMetadataBinding>>
    g_mirroredShapeMetadataByRecorder;
std::atomic<size_t> g_mirroredShapeMetadataCount{0};

void clearMirroredShapeMetadataForRecorder(const VulkanSegmentRecorder* rec) {
  if (rec == nullptr || g_mirroredShapeMetadataCount.load(std::memory_order_acquire) == 0) return;
  std::lock_guard<std::mutex> lock(g_mirroredShapeMetadataMtx);
  if (g_mirroredShapeMetadataByRecorder.erase(rec) > 0) {
    g_mirroredShapeMetadataCount.fetch_sub(1, std::memory_order_release);
  }
}

void eraseMirroredShapeMetadataForBinding(const VulkanSegmentRecorder* rec, size_t bindingIndex) {
  if (rec == nullptr || g_mirroredShapeMetadataCount.load(std::memory_order_acquire) == 0) return;
  std::lock_guard<std::mutex> lock(g_mirroredShapeMetadataMtx);
  auto it = g_mirroredShapeMetadataByRecorder.find(rec);
  if (it == g_mirroredShapeMetadataByRecorder.end()) return;
  auto& vec = it->second;
  vec.erase(std::remove_if(vec.begin(), vec.end(),
                           [bindingIndex](const MirroredShapeMetadataBinding& entry) {
                             return entry.bindingIndex == bindingIndex;
                           }),
            vec.end());
  if (vec.empty()) {
    g_mirroredShapeMetadataByRecorder.erase(it);
    g_mirroredShapeMetadataCount.fetch_sub(1, std::memory_order_release);
  }
}

void recordMirroredShapeMetadata(const VulkanSegmentRecorder* rec, size_t bindingIndex,
                                 const kernelspec::RowDispatch& dispatch, NDArray* out) {
  if (rec == nullptr || out == nullptr ||
      dispatch.kind != kernelspec::RowProgramKind::SHAPE_METADATA ||
      !dispatch.shapeMetadata.ok()) {
    return;
  }
  if (out->isEmpty() || out->isView() || out->offset() != 0 ||
      !kernelspec::layoutCoversDataBuffer(out)) {
    return;
  }
  const auto& sm = dispatch.shapeMetadata;
  if (out->dataType() != sm.outputType) return;
  const bool isVector = sm.kind == kernelspec::ConstantGenIotaKind::SHAPE_OF;
  const size_t count = isVector ? sm.shapeValues.size() : size_t{1};
  if (static_cast<LongType>(count) != out->lengthOf() || count == 0) return;
  const size_t elemBytes = DataTypeUtils::sizeOf(sm.outputType);
  if (elemBytes == 0) return;
  DataBuffer* db = out->dataBuffer();
  if (db == nullptr || db->isClosed() || static_cast<size_t>(db->getLenInBytes()) < count * elemBytes) {
    return;
  }

  std::vector<uint8_t> bytes(count * elemBytes);
  auto valAt = [&](size_t idx) -> LongType {
    return isVector ? sm.shapeValues[idx] : sm.scalarValue;
  };
  auto writeTyped = [&](auto* typedDst) {
    using T = std::remove_pointer_t<decltype(typedDst)>;
    for (size_t i = 0; i < count; ++i) {
      typedDst[i] = static_cast<T>(valAt(i));
    }
  };
  switch (sm.outputType) {
    case DataType::INT64:   writeTyped(reinterpret_cast<LongType*>(bytes.data())); break;
    case DataType::INT32:   writeTyped(reinterpret_cast<int32_t*>(bytes.data())); break;
    case DataType::INT16:   writeTyped(reinterpret_cast<int16_t*>(bytes.data())); break;
    case DataType::INT8:    writeTyped(reinterpret_cast<int8_t*>(bytes.data())); break;
    case DataType::UINT64:  writeTyped(reinterpret_cast<uint64_t*>(bytes.data())); break;
    case DataType::UINT32:  writeTyped(reinterpret_cast<uint32_t*>(bytes.data())); break;
    case DataType::UINT16:  writeTyped(reinterpret_cast<uint16_t*>(bytes.data())); break;
    case DataType::UINT8:   writeTyped(reinterpret_cast<uint8_t*>(bytes.data())); break;
    case DataType::FLOAT32: writeTyped(reinterpret_cast<float*>(bytes.data())); break;
    case DataType::DOUBLE:  writeTyped(reinterpret_cast<double*>(bytes.data())); break;
    default: return;
  }

  std::lock_guard<std::mutex> lock(g_mirroredShapeMetadataMtx);
  auto& vec = g_mirroredShapeMetadataByRecorder[rec];
  if (vec.empty()) {
    g_mirroredShapeMetadataCount.fetch_add(1, std::memory_order_release);
  }
  for (auto& existing : vec) {
    if (existing.bindingIndex == bindingIndex) {
      existing.bytes = std::move(bytes);
      return;
    }
  }
  vec.push_back(MirroredShapeMetadataBinding{bindingIndex, std::move(bytes)});
}
}  // namespace

SD_LIB_HIDDEN bool vulkanRecorderLastOpUsedGenerator() {
  return tlsVulkanRecorderLastOpUsedGenerator_;
}

void vulkanSegmentRecorderDrainDescriptorPools(VkDevice dev) {
  if (dev == VK_NULL_HANDLE) return;
  std::vector<VkDescriptorPool> toDestroy;
  {
    auto& cache = descriptorPoolCache();
    std::lock_guard<std::mutex> lock(cache.mutex);
    auto it = cache.freePools.find(dev);
    if (it != cache.freePools.end()) {
      toDestroy = std::move(it->second);
      cache.freePools.erase(it);
    }
    for (VkDescriptorPool pool : toDestroy) {
      cache.standardChunkPools.erase(pool);
    }
  }
  for (VkDescriptorPool pool : toDestroy) {
    if (pool != VK_NULL_HANDLE) vkDestroyDescriptorPool(dev, pool, nullptr);
  }
  std::vector<std::shared_ptr<VulkanSharedScratchEntry>> retiredScratch;
  {
    auto& scratchCache = sharedScratchPool();
    std::lock_guard<std::mutex> lock(scratchCache.mutex);
    auto it = scratchCache.slotsByDevice.find(dev);
    if (it != scratchCache.slotsByDevice.end()) {
      retiredScratch = std::move(it->second);
      scratchCache.slotsByDevice.erase(it);
    }
  }
  retiredScratch.clear();
  drainEagerWPackForDevice(dev);
}

SD_LIB_HIDDEN void vulkanSegmentRecorderTrimCompileCaches() {
  {
    auto& cache = canonicalRangeCandidateCache();
    std::lock_guard<std::mutex> lock(cache.mutex);
    cache.entries.clear();
  }
  {
    auto& cache = canonicalCandidateCache();
    std::lock_guard<std::mutex> lock(cache.mutex);
    cache.entries.clear();
  }
  {
    auto& cache = canonicalCarrierMlirCache();
    std::lock_guard<std::mutex> lock(cache.mutex);
    cache.entries.clear();
  }
  {
    auto& cache = carriedDispatchCache();
    std::lock_guard<std::mutex> lock(cache.mutex);
    cache.entries.clear();
  }
  {
    auto& cache = recordOpDispatchCache();
    std::lock_guard<std::mutex> lock(cache.mutex);
    cache.entries.clear();
  }
  {
    auto& cache = dynamicExtentTemplateCache();
    std::lock_guard<std::mutex> lock(cache.mutex);
    cache.entries.clear();
  }
  gCompileCachesTrimEpoch.fetch_add(1, std::memory_order_release);
  gDynamicTemplateCacheVersion.fetch_add(1, std::memory_order_release);
}

// Wave 16C: per-recorder thread-local evidence deduplication (mirrors
// TritonCpuGraphBackend.cpp:2113) so repeated ops/ranges inside one segment
// skip redundant ~20 KB RowDispatch copies and global-mutex evidence inserts.
namespace {
struct RecorderEvidenceDedupState {
  const VulkanSegmentRecorder* recorder = nullptr;
  std::unordered_map<std::string, uint8_t> seenStages;
  std::string keyBuf;
};
thread_local RecorderEvidenceDedupState tlsEvidenceDedup;

constexpr uint8_t kEvSeenCompiled = 1u << 0;
constexpr uint8_t kEvSeenCacheReused = 1u << 1;
constexpr uint8_t kEvSeenExecuted = 1u << 2;
constexpr uint8_t kEvAllStages = kEvSeenCompiled | kEvSeenCacheReused | kEvSeenExecuted;
constexpr size_t kMaxPublishedEvidenceEntries = 8192u;

struct GlobalPublishedEvidenceState {
  std::mutex mutex;
  std::unordered_map<std::string, uint8_t> stagesByKey;
};

GlobalPublishedEvidenceState& globalPublishedEvidence() {
  static auto* state = new GlobalPublishedEvidenceState();
  return *state;
}

thread_local std::unordered_set<std::string> tlsFullyPublishedEvidence;

void clearEvidenceDedupIfMatch(const VulkanSegmentRecorder* rec) {
  if (tlsEvidenceDedup.recorder == rec) {
    tlsEvidenceDedup.recorder = nullptr;
    tlsEvidenceDedup.seenStages.clear();
  }
}

void buildEvidenceDedupKey(const kernelspec::RowDispatch& dispatch,
                           const std::string& artifact,
                           std::string& key) {
  key.clear();
  auto pushPod = [&](const auto& v) {
    key.append(reinterpret_cast<const char*>(&v), sizeof(v));
  };
  const kernelspec::KernelSpec* spec = dispatch.programSpec != nullptr ? dispatch.programSpec : dispatch.row;
  const uintptr_t specAddr = reinterpret_cast<uintptr_t>(spec);
  pushPod(specAddr);
  pushPod(dispatch.compute);
  const bool legacySlot =
      dispatch.slot.legacyFamily != graph::LEGACY_NOT_SET && dispatch.slot.legacyOpNum >= 0;
  pushPod(legacySlot);
  if (legacySlot) {
    pushPod(dispatch.slot.legacyFamily);
    pushPod(dispatch.slot.legacyOpNum);
  } else {
    pushPod(dispatch.slot.opHash);
  }
  const uint32_t nIn = static_cast<uint32_t>(dispatch.slot.inputs.size());
  const uint32_t nOut = static_cast<uint32_t>(dispatch.slot.outputs.size());
  pushPod(nIn);
  for (const auto& inp : dispatch.slot.inputs) {
    const DataType liveDt = kernelspec::operandLiveType(inp);
    pushPod(liveDt);
  }
  pushPod(nOut);
  for (const auto& outp : dispatch.slot.outputs) {
    const DataType liveDt = kernelspec::operandLiveType(outp);
    pushPod(liveDt);
  }
  const uint32_t artLen = static_cast<uint32_t>(artifact.size());
  pushPod(artLen);
  key.append(artifact);
}

uint8_t globalPublishedEvidenceBits(const std::string& key) {
  if (tlsFullyPublishedEvidence.find(key) != tlsFullyPublishedEvidence.end()) {
    return kEvAllStages;
  }
  auto& state = globalPublishedEvidence();
  std::lock_guard<std::mutex> lock(state.mutex);
  auto it = state.stagesByKey.find(key);
  if (it == state.stagesByKey.end()) return 0u;
  if ((it->second & kEvAllStages) == kEvAllStages) {
    if (tlsFullyPublishedEvidence.size() >= kMaxPublishedEvidenceEntries) {
      tlsFullyPublishedEvidence.clear();
    }
    tlsFullyPublishedEvidence.insert(key);
  }
  return it->second;
}

void markGlobalPublishedEvidenceBits(const std::string& key, uint8_t bits) {
  if (kernelspec::kernelSpecCensusProbeActive()) return;
  auto& state = globalPublishedEvidence();
  std::lock_guard<std::mutex> lock(state.mutex);
  if (state.stagesByKey.size() >= kMaxPublishedEvidenceEntries &&
      state.stagesByKey.find(key) == state.stagesByKey.end()) {
    state.stagesByKey.clear();
  }
  uint8_t& stored = state.stagesByKey[key];
  stored |= bits;
  if ((stored & kEvAllStages) == kEvAllStages) {
    if (tlsFullyPublishedEvidence.size() >= kMaxPublishedEvidenceEntries) {
      tlsFullyPublishedEvidence.clear();
    }
    tlsFullyPublishedEvidence.insert(key);
  }
}

uint8_t& recorderEvidenceStageBits(const VulkanSegmentRecorder* rec,
                                   const kernelspec::RowDispatch& dispatch,
                                   const std::string& artifact) {
  if (tlsEvidenceDedup.recorder != rec) {
    tlsEvidenceDedup.recorder = rec;
    tlsEvidenceDedup.seenStages.clear();
    tlsEvidenceDedup.seenStages.reserve(64);
  }
  std::string& key = tlsEvidenceDedup.keyBuf;
  buildEvidenceDedupKey(dispatch, artifact, key);
  return tlsEvidenceDedup.seenStages[key];
}
}  // namespace

// Immutable artifact metadata shared by the recorder and original-submission
// callbacks. A discarded callback only drops a lease; no pending latch can
// suppress evidence for the next real successful attempt.
struct VulkanSegmentRecorder::EvidencePublication {
  std::atomic<size_t> references{1};  // recorder's owning reference
  std::atomic<bool> published{false};
  const std::vector<ProgramEvidence> programs;

  explicit EvidencePublication(std::vector<ProgramEvidence>&& source) : programs(std::move(source)) {}
  void retain() { references.fetch_add(1, std::memory_order_relaxed); }
  void release() {
    if (references.fetch_sub(1, std::memory_order_acq_rel) == 1) delete this;
  }
  void complete() {
    if (published.exchange(true, std::memory_order_acq_rel)) return;
    std::string key;
    for (const auto& evidence : programs) {
      kernelspec::recordCentralLaneEvidence(kernelspec::kEngineVulkan, evidence.dispatch,
          kernelspec::CentralLaneEvidenceStage::EXECUTED, evidence.artifact);
      if (!kernelspec::kernelSpecCensusProbeActive()) {
        buildEvidenceDedupKey(evidence.dispatch, evidence.artifact, key);
        markGlobalPublishedEvidenceBits(key, kEvSeenExecuted);
      }
    }
  }
};

struct VulkanSegmentRecorder::EvidenceCompletion {
  EvidencePublication* publication;
  explicit EvidenceCompletion(EvidencePublication* source) : publication(source) { publication->retain(); }
  EvidenceCompletion(const EvidenceCompletion& other) : publication(other.publication) {
    if (publication != nullptr) publication->retain();
  }
  EvidenceCompletion(EvidenceCompletion&& other) noexcept : publication(other.publication) {
    other.publication = nullptr;
  }
  ~EvidenceCompletion() { if (publication != nullptr) publication->release(); }
  void operator()() const { publication->complete(); }
};

// ─────────────────────────────────────────────────────────────────────────────
//  Constructor / Destructor
// ─────────────────────────────────────────────────────────────────────────────

VulkanSegmentRecorder::VulkanSegmentRecorder(
    VulkanReplayHandle* handle, GraphCompilationPolicy compilationPolicy)
    : handle_(handle), compilationPolicy_(std::move(compilationPolicy)) {
  // Clear any stale thread-local or side-table state left by a previous recorder
  // at this exact heap address that was destroyed on another thread (e.g. finalizer
  // retiring a completed stream fence).
  clearMirroredShapeMetadataForRecorder(this);
  flushRecorderTimingStatsIfMatch(this);
  clearEvidenceDedupIfMatch(this);
  clearRecorderFastStateIfMatch(this);
  clearPrepackStateForRecorder(this);
  abortPendingEagerWPackForRecorder(this);
  if (tlsVulkanWavefront.recorder == this) {
    tlsVulkanWavefront = VulkanWavefrontState{};
  }
  VulkanMemoryPool& pool = VulkanMemoryPool::getInstance();
  validatedClearEpoch_ = pool.registryClearEpoch();
  validatedBandEpochs_.resize(VulkanMemoryPool::kGenerationBandCount);
  for (size_t b = 0; b < VulkanMemoryPool::kGenerationBandCount; ++b) {
    validatedBandEpochs_[b] = pool.generationBandEpoch(b);
  }
}

namespace {
std::atomic<bool> vulkanPreferBufferAddresses{false};
}

void VulkanSegmentRecorder::setBufferAddressPreference(bool enabled) {
  vulkanPreferBufferAddresses.store(enabled, std::memory_order_relaxed);
}

bool VulkanSegmentRecorder::bufferAddressPreference() {
  return vulkanPreferBufferAddresses.load(std::memory_order_relaxed);
}

VulkanSegmentRecorder::~VulkanSegmentRecorder() {
  clearMirroredShapeMetadataForRecorder(this);
  flushRecorderTimingStatsIfMatch(this);
  clearEvidenceDedupIfMatch(this);
  clearRecorderFastStateIfMatch(this);
  clearPrepackStateForRecorder(this);
  abortPendingEagerWPackForRecorder(this);
  if (tlsVulkanWavefront.recorder == this) {
    tlsVulkanWavefront = VulkanWavefrontState{};
  }
  if (evidencePublication_ != nullptr) evidencePublication_->release();
  if (handle_ == nullptr) return;
  VkDevice dev = handle_->getDevice();
  if (dev == VK_NULL_HANDLE) return;

  // The owning replay fence covers every dispatch that can reference these
  // recorder-local descriptors and buffers.
  if (handle_->waitForReplayIdle() != VK_SUCCESS) return;

  // Return standard chunk descriptor pools to the per-device pool (resetting
  // all allocated sets in ~100ns) and destroy any non-standard pools directly.
  descriptorSetCache_.clear();
  activeDescriptorPool_ = VK_NULL_HANDLE;
  activeDescriptorPoolSetsRemaining_ = 0u;
  activeDescriptorPoolDescriptorsRemaining_ = 0u;
  for (VkDescriptorPool pool : descriptorPools_) {
    if (pool != VK_NULL_HANDLE) (void)recycleOrDestroyDescriptorPool(dev, pool);
  }
  descriptorPools_.clear();

  // Staged buffers (runtime state, address tables) and stage scratch are
  // recorder-owned. The replay fence above proves no recorded dispatch can
  // still reference them, so reclaim them immediately. Use
  // freeImmediateIfGeneration (with their recorded generation) instead of
  // freeImmediate so destruction inside VulkanExecutionStream::completeAndDestroy
  // cleanup callbacks (which hold stream->mutex_) never re-enters
  // vulkanEagerFlushBatchesReferencing() and inverts lock order against an
  // in-flight eager batch waiting on stream->mutex_.
  VulkanMemoryPool& memoryPool = VulkanMemoryPool::getInstance();
  auto reclaimRecorderPrivate = [&memoryPool](const OperandBinding& binding) {
    if (binding.specialToken == nullptr) return;
    if (binding.generation != 0) {
      memoryPool.freeImmediateIfGeneration(binding.specialToken, binding.generation);
    } else {
      memoryPool.freeImmediate(binding.specialToken);
    }
  };
  for (auto& staged : stagedBuffers_) {
    reclaimRecorderPrivate(staged.operand);
  }
  stagedBuffers_.clear();
  runtimeConsumers_.clear();
  rangeShapeTables_.clear();
  for (auto& binding : scratchBindings_) {
    if (binding.ownsAllocation) {
      reclaimRecorderPrivate(binding);
    }
  }
  scratchBindings_.clear();
  sharedScratchRefs_.clear();
  if (placeholderBinding_.specialToken != nullptr) {
    reclaimRecorderPrivate(placeholderBinding_);
    placeholderBinding_ = OperandBinding{};
  }

  // NDArray operand VkBuffers belong to VulkanMemoryPool/DataBuffer. Descriptor
  // sets only borrow them, exactly like a CUDA graph borrows stable pointers.
  bindings_.clear();
  refreshableBindings_.clear();
  refreshableBindingsBuiltSize_ = 0;
  poolValidationCached_ = false;
  offsetTablesDirty_ = true;
  allStagedClean_ = false;
  validatedBands_.clear();
  validatedBandEpochs_.clear();
}

// ─────────────────────────────────────────────────────────────────────────────
//  Internal helpers
// ─────────────────────────────────────────────────────────────────────────────

namespace {

/// A flat, fully-static view of the WHOLE backing DataBuffer allocation: never
/// this array's own shape, strides or offset(). Those are addressed manually
/// inside the kernel (VulkanOpLowerings' loadTensor/storeTensor), from this
/// operand's own compile-time shape/strides plus its runtime (never baked)
/// element offset, read from the stage's trailing offsets table. Baking a
/// view's offset into the MemRef type here forced a brand-new SPIR-V pipeline
/// every time that offset moved -- e.g. a KV-cache slice advancing one
/// position per decode step -- even though neither its shape nor its strides
/// changed; this flat form is identical for every view of one DataBuffer
/// regardless of offset, so the compiled pipeline is reused across all of
/// them (ADR-0141 "Runtime operand offsets").
std::string mlirMemrefBody(NDArray* array, const std::string& elementType) {
  if (array == nullptr || array->dataBuffer() == nullptr || array->sizeOfT() <= 0) return "";
  const sd::LongType backingElements = array->dataBuffer()->getLenInBytes() / array->sizeOfT();
  if (backingElements <= 0) return "";
  return std::to_string(backingElements) + "x" + elementType;
}

std::string describeOperand(NDArray* array) {
  if (array == nullptr) return "null";
  std::string text = std::string("dtype=") +
                     DataTypeUtils::asString(array->dataType()) + " shape=[";
  for (int d = 0; d < array->rankOf(); ++d) {
    if (d != 0) text += ",";
    text += std::to_string(array->sizeAt(d));
  }
  text += "]";
  if (array->isEmpty()) text += " empty";
  return text;
}

}  // namespace

// ─────────────────────────────────────────────────────────────────────────────
//  placeholderBinding — storage for empty operands
// ─────────────────────────────────────────────────────────────────────────────

VulkanSegmentRecorder::OperandBinding*
VulkanSegmentRecorder::placeholderBinding() {
  if (placeholderBinding_.specialToken != nullptr) return &placeholderBinding_;
  if (handle_ == nullptr) {
    lastRecordFailureReason_ = "no replay handle";
    return nullptr;
  }
  // 16 bytes covers any rank-0 placeholder element (up to a 64-bit or
  // vec4 word) the MemRef ABI can declare.
  constexpr VkDeviceSize kPlaceholderBytes = 16;
  VulkanMemoryPool& pool = VulkanMemoryPool::getInstance();
  void* token = nullptr;
  try {
    token = pool.allocate(handle_->getDeviceId(), kPlaceholderBytes);
  } catch (const std::exception& error) {
    safeSetErrorContext(1, error.what());
    lastRecordFailureReason_ =
        std::string("empty-operand placeholder allocation failed: ") +
        error.what();
    return nullptr;
  }
  VulkanAllocRecord record;
  if (token == nullptr || !pool.queryRecord(token, record) ||
      record.buffer == VK_NULL_HANDLE ||
      record.logicalDevice != handle_->getDevice() ||
      record.deviceId != handle_->getDeviceId() ||
      record.logicalSize < kPlaceholderBytes) {
    if (token != nullptr) pool.freeImmediate(token);
    lastRecordFailureReason_ =
        "empty-operand placeholder buffer is incompatible with replay device " +
        std::to_string(handle_->getDeviceId());
    return nullptr;
  }
  placeholderBinding_.specialToken = token;
  placeholderBinding_.generation = record.generation;
  placeholderBinding_.buffer = record.buffer;
  placeholderBinding_.bytes = record.bufferSize;
  placeholderBinding_.exactLenBytes = kPlaceholderBytes;
  // Never read by a kernel and never written; no host value to stage.
  placeholderBinding_.readBeforeWrite = false;
  placeholderBinding_.writtenBySegment = false;
  return &placeholderBinding_;
}

// ─────────────────────────────────────────────────────────────────────────────
//  statusRecordBinding — the device's kernel status record
// ─────────────────────────────────────────────────────────────────────────────

VulkanSegmentRecorder::OperandBinding*
VulkanSegmentRecorder::statusRecordBinding() {
  if (statusRecordBinding_.specialToken != nullptr) return &statusRecordBinding_;
  if (handle_ == nullptr) {
    lastRecordFailureReason_ = "no replay handle";
    return nullptr;
  }
  constexpr VkDeviceSize kRecordBytes = sizeof(int32_t) * KERNEL_STATUS_WORDS;
  void* token = nullptr;
  try {
    token = vulkanKernelStatusWords(handle_->getDeviceId());
  } catch (const std::exception& error) {
    lastRecordFailureReason_ = std::string("kernel status record allocation failed: ") + error.what();
    return nullptr;
  }
  VulkanAllocRecord record;
  if (token == nullptr || !VulkanMemoryPool::getInstance().queryRecord(token, record) ||
      record.buffer == VK_NULL_HANDLE || record.logicalDevice != handle_->getDevice() ||
      record.deviceId != handle_->getDeviceId() || record.logicalSize < kRecordBytes) {
    lastRecordFailureReason_ = "the kernel status record is incompatible with replay device " +
                               std::to_string(handle_->getDeviceId());
    return nullptr;
  }
  statusRecordBinding_.specialToken = token;
  statusRecordBinding_.generation = record.generation;
  statusRecordBinding_.buffer = record.buffer;
  statusRecordBinding_.bytes = record.bufferSize;
  statusRecordBinding_.exactLenBytes = kRecordBytes;
  // The record's words live on the device only: no host value is staged and none is read back through a binding.
  statusRecordBinding_.readBeforeWrite = false;
  statusRecordBinding_.writtenBySegment = false;
  return &statusRecordBinding_;
}

// ─────────────────────────────────────────────────────────────────────────────
//  allocateBinding — borrow the DataBuffer's pool-owned Vulkan storage buffer
// ─────────────────────────────────────────────────────────────────────────────

bool VulkanSegmentRecorder::allocateBinding(NDArray* arr, bool readBeforeWrite,
                                             OperandBinding& binding) {
  if (handle_ == nullptr || arr == nullptr || arr->dataBuffer() == nullptr) {
    lastRecordFailureReason_ =
        handle_ == nullptr ? "no replay handle"
                           : (arr == nullptr ? "null operand array"
                                             : "operand has no DataBuffer");
    return false;
  }

  DataBuffer* dataBuffer = arr->dataBuffer();
  const sd::LongType len = dataBuffer->getLenInBytes();
  if (len <= 0) {
    // Empty arrays never reach here: recordOp() binds the placeholder for
    // them. A non-empty array over a zero-byte buffer is
    // a broken DataBuffer, not an empty tensor.
    lastRecordFailureReason_ =
        "DataBuffer has zero bytes but the array has " +
        std::to_string(static_cast<long long>(arr->lengthOf())) +
        " elements (" + describeOperand(arr) + ")";
    return false;
  }

  try {
    if (readBeforeWrite) {
      // Capture the exact value an eager CUDA/device op would see. Graph
      // execution suppresses implicit syncs, so force the normal DataBuffer H2D
      // path only when the host side is newer.
      if (!dataBuffer->isSpecialActual()) {
        dataBuffer->syncToSpecial(/*forceSync=*/true);
      } else {
        dataBuffer->allocateSpecial();
      }
    } else {
      // Output-only values need device storage but no host materialization.
      dataBuffer->allocateSpecial();
    }
  } catch (const std::exception& error) {
    safeSetErrorContext(1, error.what());
    lastRecordFailureReason_ =
        std::string("DataBuffer device allocation/sync failed: ") + error.what();
    return false;
  }

  void* specialToken = dataBuffer->special();
  VulkanAllocRecord record;
  VulkanMemoryPool& pool = VulkanMemoryPool::getInstance();
  const VkDeviceSize requiredBytes = static_cast<VkDeviceSize>(len);
  if (specialToken == nullptr || !pool.queryRecord(specialToken, record) ||
      record.buffer == VK_NULL_HANDLE ||
      record.logicalDevice != handle_->getDevice() ||
      record.deviceId != handle_->getDeviceId() ||
      record.logicalSize < requiredBytes) {
    lastRecordFailureReason_ =
        "DataBuffer special allocation is not a compatible Vulkan storage "
        "buffer (replayDevice=" + std::to_string(handle_->getDeviceId()) +
        " bufferDevice=" + std::to_string(dataBuffer->deviceId()) +
        " bytes=" + std::to_string(requiredBytes) +
        (specialToken == nullptr ? " special=null" : "") + ")";
    return false;
  }

  if (readBeforeWrite && !dataBuffer->isSpecialActual()) {
    lastRecordFailureReason_ = "input DataBuffer has no actual device value";
    return false;
  }

  binding.dataBuffer = dataBuffer;
  binding.specialToken = specialToken;
  binding.generation = record.generation;
  binding.buffer = record.buffer;
  // CUDA kernels receive the backing allocation's base pointer, so strided
  // views can address their full backing span. Vulkan descriptors must expose
  // that same allocation extent explicitly instead of truncating the range to
  // the view's logical DataBuffer length. The extent is the word-padded
  // VkBuffer: i8/i16 storage is addressed through its containing 32-bit word,
  // so a 1- or 2-byte range would drop every store as out of bounds.
  binding.bytes = record.bufferSize;
  binding.exactLenBytes = requiredBytes;
  binding.readBeforeWrite = readBeforeWrite;
  binding.writtenBySegment = false;
  return true;
}

int VulkanSegmentRecorder::allocateScratchBuffer(VkDeviceSize bytes,
                                                 bool readBeforeWrite) {
  if (handle_ == nullptr) {
    lastRecordFailureReason_ = "no replay handle";
    return -1;
  }
  if (bytes == 0) {
    lastRecordFailureReason_ = "zero-byte scratch buffer requested";
    return -1;
  }
  scratchBindings_.emplace_back();
  const size_t newIndex = scratchBindings_.size() - 1;
  OperandBinding& binding = scratchBindings_[newIndex];

  VulkanMemoryPool& pool = VulkanMemoryPool::getInstance();
  try {
    binding.specialToken = pool.allocate(handle_->getDeviceId(), bytes);
  } catch (const std::exception& error) {
    safeSetErrorContext(1, error.what());
    scratchBindings_.pop_back();
    lastRecordFailureReason_ =
        std::string("scratch buffer allocation failed: ") + error.what();
    return -1;
  }

  VulkanAllocRecord record;
  // Re-fetch the binding reference: the try block above cannot reallocate
  // the vector, but re-deriving it from newIndex here (rather than reusing
  // `binding` across the allocate() call) keeps this function robust if
  // that ever changes.
  OperandBinding& resolved = scratchBindings_[newIndex];
  if (resolved.specialToken == nullptr || !pool.queryRecord(resolved.specialToken, record) ||
      record.buffer == VK_NULL_HANDLE ||
      record.logicalDevice != handle_->getDevice() ||
      record.deviceId != handle_->getDeviceId() ||
      record.logicalSize < bytes) {
    if (resolved.specialToken != nullptr) pool.freeImmediate(resolved.specialToken);
    scratchBindings_.pop_back();
    lastRecordFailureReason_ =
        "scratch buffer is incompatible with replay device " +
        std::to_string(handle_->getDeviceId());
    return -1;
  }

  resolved.generation = record.generation;
  resolved.buffer = record.buffer;
  resolved.bytes = bytes;
  resolved.exactLenBytes = bytes;
  resolved.readBeforeWrite = readBeforeWrite;
  resolved.writtenBySegment = !readBeforeWrite;
  resolved.ownsAllocation = true;
  return static_cast<int>(newIndex);
}

int VulkanSegmentRecorder::allocateReusableScratchBuffer(size_t slotIndex,
                                                         VkDeviceSize bytes,
                                                         bool readBeforeWrite) {
  if (bytes < kSharedScratchMinBytes) {
    return allocateScratchBuffer(bytes, readBeforeWrite);
  }
  if (handle_ == nullptr) {
    lastRecordFailureReason_ = "no replay handle";
    return -1;
  }
  const VkDevice dev = handle_->getDevice();
  const int deviceId = handle_->getDeviceId();
  if (dev == VK_NULL_HANDLE || deviceId < 0) {
    return allocateScratchBuffer(bytes, readBeforeWrite);
  }

  VulkanMemoryPool& pool = VulkanMemoryPool::getInstance();
  auto entryMatches = [&](const std::shared_ptr<VulkanSharedScratchEntry>& entry,
                          VulkanAllocRecord& outRecord) -> bool {
    if (!entry || entry->specialToken == nullptr || entry->logicalDevice != dev ||
        entry->deviceId != deviceId || entry->capacityBytes < bytes) {
      return false;
    }
    return pool.queryRecord(entry->specialToken, outRecord) &&
           outRecord.generation == entry->generation &&
           outRecord.buffer == entry->buffer &&
           outRecord.buffer != VK_NULL_HANDLE &&
           outRecord.logicalDevice == dev &&
           outRecord.deviceId == deviceId &&
           outRecord.logicalSize >= bytes;
  };

  std::shared_ptr<VulkanSharedScratchEntry> chosen;
  VulkanAllocRecord chosenRecord{};
  {
    auto& scratchCache = sharedScratchPool();
    std::lock_guard<std::mutex> lock(scratchCache.mutex);
    auto& slots = scratchCache.slotsByDevice[dev];
    if (slotIndex < slots.size() && entryMatches(slots[slotIndex], chosenRecord)) {
      chosen = slots[slotIndex];
    }
  }

  if (!chosen) {
    VkDeviceSize allocBytes = bytes;
    if (allocBytes >= kSharedScratchRoundStep) {
      const VkDeviceSize rem = allocBytes % kSharedScratchRoundStep;
      if (rem != 0 && allocBytes <= std::numeric_limits<VkDeviceSize>::max() - (kSharedScratchRoundStep - rem)) {
        allocBytes += (kSharedScratchRoundStep - rem);
      }
      const auto* caps = handle_->getDeviceCaps();
      if (caps != nullptr && caps->maxStorageBufferRange != 0 && allocBytes > caps->maxStorageBufferRange) {
        allocBytes = bytes;
      }
    }

    void* token = nullptr;
    try {
      token = pool.allocate(deviceId, allocBytes);
    } catch (const std::exception& error) {
      safeSetErrorContext(1, error.what());
      lastRecordFailureReason_ =
          std::string("shared scratch buffer allocation failed: ") + error.what();
      return -1;
    }
    VulkanAllocRecord freshRecord{};
    if (token == nullptr || !pool.queryRecord(token, freshRecord) ||
        freshRecord.buffer == VK_NULL_HANDLE ||
        freshRecord.logicalDevice != dev ||
        freshRecord.deviceId != deviceId ||
        freshRecord.logicalSize < bytes) {
      if (token != nullptr) pool.freeImmediate(token);
      lastRecordFailureReason_ =
          "shared scratch buffer is incompatible with replay device " + std::to_string(deviceId);
      return -1;
    }

    auto fresh = std::make_shared<VulkanSharedScratchEntry>();
    fresh->logicalDevice = dev;
    fresh->deviceId = deviceId;
    fresh->specialToken = token;
    fresh->generation = freshRecord.generation;
    fresh->buffer = freshRecord.buffer;
    fresh->capacityBytes = freshRecord.logicalSize;

    std::shared_ptr<VulkanSharedScratchEntry> displaced;
    {
      auto& scratchCache = sharedScratchPool();
      std::lock_guard<std::mutex> lock(scratchCache.mutex);
      auto& slots = scratchCache.slotsByDevice[dev];
      if (slotIndex >= slots.size()) slots.resize(slotIndex + 1);
      if (entryMatches(slots[slotIndex], chosenRecord)) {
        chosen = slots[slotIndex];
        displaced = std::move(fresh);
      } else {
        displaced = std::move(slots[slotIndex]);
        slots[slotIndex] = fresh;
        chosen = std::move(fresh);
        chosenRecord = freshRecord;
      }
    }
    // `displaced` drops outside the cache lock; if any live recorder still
    // references it via sharedScratchRefs_, it stays alive until that recorder
    // resets after waitForReplayIdle().
    displaced.reset();
  }

  scratchBindings_.emplace_back();
  const size_t newIndex = scratchBindings_.size() - 1;
  OperandBinding& resolved = scratchBindings_[newIndex];
  resolved.specialToken = chosen->specialToken;
  resolved.generation = chosen->generation;
  resolved.buffer = chosen->buffer;
  resolved.bytes = bytes;
  resolved.exactLenBytes = bytes;
  resolved.readBeforeWrite = readBeforeWrite;
  resolved.writtenBySegment = !readBeforeWrite;
  resolved.ownsAllocation = false;
  sharedScratchRefs_.push_back(std::move(chosen));
  return static_cast<int>(newIndex);
}

bool VulkanSegmentRecorder::scratchBindingAt(size_t scratchIndex, void*& outDeviceToken, size_t& outBytes) const {
  if (scratchIndex >= scratchBindings_.size()) return false;
  const OperandBinding& binding = scratchBindings_[scratchIndex];
  outDeviceToken = binding.specialToken;
  outBytes = static_cast<size_t>(binding.bytes);
  return true;
}

// ─────────────────────────────────────────────────────────────────────────────
//  Carrier stage dispatch
// ─────────────────────────────────────────────────────────────────────────────

namespace {

// Contiguous row-major memref body for a recorder-owned buffer (a stage's
// scratch, a runtime-state operand: a fresh VulkanMemoryPool allocation,
// never aliased or offset), e.g. "4xi32". Unlike mlirMemrefBody(NDArray*, ...)
// above, no strided<[...]>/offset suffix is needed because these buffers are
// never views.
std::string mlirContiguousMemrefBody(const std::vector<LongType>& shape,
                                     const std::string& elementType) {
  std::string type;
  type.reserve(shape.size() * 6 + elementType.size() + 4);
  for (LongType dim : shape) {
    type += std::to_string(static_cast<long long>(dim));
    type.push_back('x');
  }
  type += elementType;
  return type;
}

// The memref type of an operand bound to the 16-byte placeholder (placeholderBinding): as
// many `type` elements as the placeholder holds, so the declared block never exceeds the
// bound range.
std::string placeholderMemrefBody(DataType type, const std::string& element) {
  const LongType width = DataTypeUtils::sizeOfElement(type);
  const LongType elements = width > 0 && width < 16 ? 16 / width : 1;
  return mlirContiguousMemrefBody({elements}, element);
}

// Whether the dispatch's program reads any element of tensor input `input`.
// A non-layout position-program kind reads exactly the operands its shared
// position program names: the TAKE reads, the index controls, the body
// controls, and an operand fill. rank/size/size_at/shape_of's SHAPE_METADATA
// program is a literal and names none: native size_at.cpp reads only its
// input's shape. LAYOUT is excluded, and so is every other kind: their
// operands also travel by byte copy or a mapped region, which a position
// program does not describe, so they count as read.
bool dispatchReadsInputElements(const kernelspec::RowDispatch& dispatch, int input) {
  switch (dispatch.kind) {
    case kernelspec::RowProgramKind::SHAPE_METADATA:
    case kernelspec::RowProgramKind::FILL:
    case kernelspec::RowProgramKind::BROADCAST_SHAPE:
    case kernelspec::RowProgramKind::REDUCTION_SHAPE:
    case kernelspec::RowProgramKind::DTYPE_LIMIT:
    case kernelspec::RowProgramKind::EYE:
      return false;
    case kernelspec::RowProgramKind::SCALAR_FILL:
      return input == dispatch.scalarFill.tensorValueInput;
    case kernelspec::RowProgramKind::LAYOUT: {
      if (!dispatch.layout.supported()) return true;
      const int src = input;
      return std::find(dispatch.layout.dataSrcs.begin(), dispatch.layout.dataSrcs.end(), src) !=
             dispatch.layout.dataSrcs.end();
    }
    default:
      break;
  }
  if (!kernelspec::hasPositionProgram(dispatch.kind) || dispatch.kind == kernelspec::RowProgramKind::LAYOUT)
    return true;
  for (size_t o = 0; o < dispatch.slot.outputs.size(); ++o) {
    const kernelspec::PositionProgram p = kernelspec::positionProgramOf(dispatch, o);
    if (!p.supported()) return true;
    for (const auto& read : p.reads)
      if (read.input == input) return true;
    for (const auto& control : p.controls)
      if (control.first == input) return true;
    for (const auto& control : p.bodyControls)
      if (control.input == input) return true;
    if (p.fill.kind == kernelspec::LayoutFill::Kind::OPERAND && p.fill.input == input) return true;
  }
  return false;
}

bool sameRowExtents(const std::vector<kernelspec::KernelStageExtent>& a,
                    const std::vector<kernelspec::KernelStageExtent>& b) {
  if (a.size() != b.size()) return false;
  for (size_t i = 0; i < a.size(); ++i) {
    if (a[i].argument != b[i].argument || a[i].axis != b[i].axis) return false;
  }
  return true;
}

void canonicalizeRuntimeExtentOperand(kernelspec::SlotOperand& operand) {
  const size_t rank = operand.shape.size();
  std::vector<uint8_t> zeroStride(rank, 0);
  if (operand.strides.size() == rank) {
    for (size_t d = 0; d < rank; ++d) {
      if (operand.strides[d] == 0) zeroStride[d] = 1;
    }
  }
  for (size_t d = 0; d < rank; ++d) {
    if (operand.shape[d] > 1) operand.shape[d] = 2;
  }
  operand.strides.assign(rank, 1);
  if (rank > 0) {
    if (operand.order == 'f') {
      LongType stride = 1;
      for (size_t d = 0; d < rank; ++d) {
        operand.strides[d] = zeroStride[d] ? 0 : stride;
        stride *= operand.shape[d] > 0 ? operand.shape[d] : 1;
      }
    } else {
      LongType stride = 1;
      for (size_t idx = rank; idx-- > 0;) {
        operand.strides[idx] = zeroStride[idx] ? 0 : stride;
        stride *= operand.shape[idx] > 0 ? operand.shape[idx] : 1;
      }
    }
  }
}

// ADR-0194: when a single-slot stage reads all operand extents, strides, and its
// own row count from a NARROW (INT32) SHAPE_TABLE, its compiled SPIR-V depends
// only on op class, dtypes, ranks, broadcast structure, and index-width class --
// never on concrete extent values or backing-buffer lengths (VulkanPhysicalRuntimeBuffersPass
// lowers every 1D storage memref to OpTypeRuntimeArray). Canonicalizing the
// carrier descriptor and memref lengths here keeps one VulkanPipelineCache /
// SPIR-V disk-cache entry across all runtime extents while live admission,
// guards, SHAPE_TABLE bytes, and launch grid remain exact.
bool canonicalizeRuntimeExtentsCarrier(
    const kernelspec::SlotDescriptor& carried,
    const kernelspec::RowDispatch& dispatch,
    const kernelspec::DispatchKernel& kernel,
    const kernelspec::KernelStages& stages,
    size_t stageIndex,
    const kernelspec::LaneTableTraits& traits,
    const std::vector<std::string>& types,
    const std::vector<uint8_t>& canonicalizableArg,
    bool allBackingNarrow,
    kernelspec::SlotDescriptor& outSlot,
    std::vector<std::string>& outTypes,
    std::string* outEncodedSlot = nullptr) {
  if (!allBackingNarrow || stageIndex >= stages.stages.size()) return false;
  const kernelspec::KernelStage& stage = stages.stages[stageIndex];
  int64_t lstmGridX = 0;
  int64_t lstmBlockSize = 0;
  bool lstmParallelDirs = false;
  const bool eligibleLstm =
      !(dispatch.kind == kernelspec::RowProgramKind::DENSE_RECURRENCE &&
        dispatch.denseRecurrence.seqLenIsConstantSource) &&
      planVulkanDynamicLstm(dispatch, stages, stageIndex, dispatch.slot.device,
                            lstmGridX, lstmBlockSize, lstmParallelDirs);
  int64_t redGridX = 0;
  int64_t redBlockSize = 0;
  const bool eligibleReduce =
      dispatch.kind == kernelspec::RowProgramKind::REDUCE &&
      planVulkanDynamicReduce(dispatch, stages, stageIndex, dispatch.slot.device, redGridX, redBlockSize);
  int64_t normGridX = 0;
  int64_t normBlockSize = 0;
  const bool eligibleNorm =
      dispatch.kind == kernelspec::RowProgramKind::NORM &&
      planVulkanDynamicNorm(dispatch, stages, stageIndex, dispatch.slot.device, normGridX, normBlockSize);
  if (!eligibleLstm && !eligibleReduce && !eligibleNorm && (stage.rowExtents.empty() || !stage.scratch.empty())) {
    return false;
  }
  if ((eligibleReduce || eligibleNorm) && !stage.scratch.empty()) return false;
  if (kernel.shapeTableInput < 0 ||
      static_cast<size_t>(kernel.shapeTableInput) >= kernel.inputs.size()) {
    return false;
  }
  if (kernel.inputs[static_cast<size_t>(kernel.shapeTableInput)].type != DataType::INT32) {
    return false;
  }
  const bool eligibleConv =
      dispatch.kind == kernelspec::RowProgramKind::CONVOLUTION &&
      dispatch.convolution.supported() && dispatch.convolution.bindings.supported() &&
      !dispatch.convolution.temporalHistory && dispatch.convolution.activation == 0 &&
      (dispatch.convolution.expansion == kernelspec::ConvolutionExpansion::CONV_IM2COL_GEMM ||
       dispatch.convolution.expansion == kernelspec::ConvolutionExpansion::DEPTHWISE_IM2COL_GEMM ||
       dispatch.convolution.expansion == kernelspec::ConvolutionExpansion::DECONV_GEMM_COL2IM) &&
      (dispatch.convolution.rank == kernelspec::ConvSpatialRank::RANK_1D ||
       dispatch.convolution.rank == kernelspec::ConvSpatialRank::RANK_2D);
  const bool eligibleRandomGaussian =
      dispatch.kind == kernelspec::RowProgramKind::RANDOM_GENERATION &&
      dispatch.randomGeneration.ok() &&
      dispatch.randomGeneration.kind == kernelspec::ConstantGenRngKind::GAUSSIAN &&
      !(dispatch.row != nullptr && dispatch.row->identity == kernelspec::KernelIdentityKind::LEGACY &&
        !dispatch.slot.inputs.empty() &&
        DataTypeUtils::isR(kernelspec::operandLiveType(dispatch.slot.inputs[0]))) &&
      dispatch.slot.inputs.size() <= 1 &&
      dispatch.slot.tArgs.size() >= 2 &&
      dispatch.slot.outputs.size() == 1;
  const bool eligibleShapeOf =
      dispatch.kind == kernelspec::RowProgramKind::SHAPE_METADATA &&
      dispatch.shapeMetadata.ok() &&
      dispatch.shapeMetadata.kind == kernelspec::ConstantGenIotaKind::SHAPE_OF &&
      !dispatch.slot.inputs.empty() && dispatch.slot.outputs.size() == 1;
  const bool eligibleRange =
      dispatch.kind == kernelspec::RowProgramKind::ARITHMETIC_SEQUENCE &&
      dispatch.arithmeticSequence.ok() && dispatch.slot.outputs.size() == 1;
  const bool eligibleFill =
      (dispatch.kind == kernelspec::RowProgramKind::FILL ||
       dispatch.kind == kernelspec::RowProgramKind::SCALAR_FILL) &&
      dispatch.slot.outputs.size() == 1;
  const bool eligibleCast =
      dispatch.kind == kernelspec::RowProgramKind::CAST &&
      dispatch.castPairs.size() == 1 && dispatch.slot.outputs.size() == 1;
  const bool eligiblePad =
      dispatch.kind == kernelspec::RowProgramKind::LAYOUT &&
      dispatch.layout.supported() &&
      dispatch.layout.expansion == kernelspec::LayoutExpansion::PAD &&
      dispatch.layout.boundary == kernelspec::LayoutBoundaryRule::CONSTANT &&
      dispatch.layout.padValueInput < 0 &&
      dispatch.slot.inputs.size() >= 2 && dispatch.slot.outputs.size() == 1;
  const bool eligibleSplit =
      dispatch.kind == kernelspec::RowProgramKind::LAYOUT &&
      dispatch.layout.supported() &&
      (dispatch.layout.expansion == kernelspec::LayoutExpansion::SPLIT_V ||
       dispatch.layout.expansion == kernelspec::LayoutExpansion::SPLIT) &&
      !dispatch.slot.inputs.empty() && !dispatch.slot.outputs.empty();
  const bool eligibleBroadcast =
      dispatch.kind == kernelspec::RowProgramKind::LAYOUT &&
      dispatch.layout.supported() &&
      dispatch.layout.expansion == kernelspec::LayoutExpansion::BROADCAST &&
      dispatch.layout.fillValueSrc >= 0 &&
      dispatch.slot.outputs.size() == 1 && !dispatch.slot.outputs[0].shape.empty();
  const bool eligibleGather =
      dispatch.kind == kernelspec::RowProgramKind::MAP &&
      dispatch.row != nullptr &&
      dispatch.row->indexMovement.countIArg < 0 &&
      dispatch.row->indexMovement.indexDepth == 0 &&
      !dispatch.row->indexMovement.stackedDataInputs &&
      dispatch.map.admitted() &&
      dispatch.map.indexRead.present &&
      !dispatch.map.indexRead.allZero &&
      dispatch.map.indexRead.tableStreams.size() == 1 &&
      dispatch.map.indexRead.idStream >= 0 &&
      dispatch.map.indexRead.idScales.size() == 1 &&
      dispatch.slot.outputs.size() == 1 && !dispatch.slot.outputs[0].shape.empty();
  const bool eligibleMatmul =
      dispatch.kind == kernelspec::RowProgramKind::MATMUL &&
      dispatch.slot.opName == "matmul" && dispatch.matmulParts.empty() &&
      dispatch.matmulAddressing.supported() && dispatch.matmulProgram.passes.empty() &&
      !dispatch.matmulProgram.hasLeftPrologue() &&
      dispatch.matmulAddressing.rightInputs.size() == 1 &&
      dispatch.matmulAddressing.paramInputs.empty() &&
      dispatch.matmulAddressing.outputScratch < 0 &&
      dispatch.matmul.alpha == 1.0 && dispatch.matmul.beta == 0.0 &&
      dispatch.matmulProgram.epilogue.nodes().size() <= 1 &&
      dispatch.slot.outputs.size() == 1;
  const bool eligibleXwPlusB =
      dispatch.kind == kernelspec::RowProgramKind::MATMUL &&
      dispatch.slot.opName == "xw_plus_b" && dispatch.matmulParts.empty() &&
      dispatch.matmulAddressing.supported() && dispatch.matmulProgram.passes.empty() &&
      !dispatch.matmulProgram.hasLeftPrologue() &&
      dispatch.matmulAddressing.rightInputs.size() == 1 &&
      dispatch.matmulAddressing.paramInputs.size() <= 1 &&
      dispatch.matmulAddressing.outputScratch < 0 &&
      dispatch.matmul.alpha == 1.0 && dispatch.matmul.beta == 0.0 &&
      dispatch.slot.outputs.size() == 1 &&
      dispatch.slot.outputs[0].shape.size() == 2 &&
      dispatch.matmulAddressing.batch == 1;
  const bool eligibleKind =
      dispatch.kind == kernelspec::RowProgramKind::SCATTER_INDEX ||
      (dispatch.kind == kernelspec::RowProgramKind::MAP && dispatch.mapReadsShapeTableExtents) ||
      eligibleConv || eligibleRandomGaussian || eligibleShapeOf || eligibleRange || eligibleFill || eligibleCast ||
      eligiblePad || eligibleSplit || eligibleBroadcast || eligibleGather || eligibleMatmul || eligibleXwPlusB ||
      eligibleLstm || eligibleReduce || eligibleNorm;
  if (!eligibleKind) return false;

  auto canonicalizeDenseAllAxes = [](kernelspec::SlotOperand& op, LongType firstAxisValue = 2) {
    const size_t r = op.shape.size();
    op.shape.assign(r, 2);
    if (r > 0) op.shape[0] = firstAxisValue;
    op.order = 'c';
    op.strides.assign(r, 1);
    LongType stride = 1;
    for (size_t d = r; d-- > 0;) {
      op.strides[d] = stride;
      stride *= op.shape[d] > 0 ? op.shape[d] : 1;
    }
  };

  kernelspec::SlotDescriptor candidate = carried;
  if (eligibleShapeOf) {
    canonicalizeDenseAllAxes(candidate.inputs[0]);
    candidate.inputs[0].values.clear();
    candidate.inputs[0].valuesKnown = false;
    candidate.inputs[0].valuesKeyed = false;
    candidate.outputs[0].order = 'c';
    candidate.outputs[0].strides = {1};
  } else if (eligibleRange) {
    canonicalizeDenseAllAxes(candidate.outputs[0]);
    for (kernelspec::SlotOperand& input : candidate.inputs) {
      input.values.clear();
      input.valuesKnown = false;
      input.valuesKeyed = false;
    }
    // Scalar iArgs/tArgs form: limit only sizes output.shape[0] and is never read by
    // the kernel (start + i * delta), so normalize limit to 0 in the cache key.
    if (candidate.inputs.empty()) {
      if (candidate.iArgs.size() == 1) candidate.iArgs[0] = 0;
      else if (candidate.iArgs.size() >= 2) candidate.iArgs[1] = 0;
      else if (candidate.tArgs.size() == 1) candidate.tArgs[0] = 0.0;
      else if (candidate.tArgs.size() >= 2) candidate.tArgs[1] = 0.0;
    }
  } else if (eligibleRandomGaussian) {
    canonicalizeDenseAllAxes(candidate.outputs[0]);
    for (kernelspec::SlotOperand& input : candidate.inputs) {
      canonicalizeDenseAllAxes(input);
      input.values.clear();
      input.valuesKnown = false;
      input.valuesKeyed = false;
    }
  } else if (eligibleFill) {
    const int scalarSrc =
        dispatch.kind == kernelspec::RowProgramKind::SCALAR_FILL ? dispatch.scalarFill.tensorValueInput : -1;
    canonicalizeDenseAllAxes(candidate.outputs[0]);
    for (size_t i = 0; i < candidate.inputs.size(); ++i) {
      if (static_cast<int>(i) == scalarSrc) continue;
      canonicalizeDenseAllAxes(candidate.inputs[i]);
      candidate.inputs[i].values.clear();
      candidate.inputs[i].valuesKnown = false;
      candidate.inputs[i].valuesKeyed = false;
    }
  } else if (eligibleCast) {
    const int srcIdx = dispatch.castPairs[0].source;
    if (srcIdx < 0 || static_cast<size_t>(srcIdx) >= candidate.inputs.size()) return false;
    const size_t xRank = candidate.inputs[static_cast<size_t>(srcIdx)].shape.size();
    const size_t yRank = candidate.outputs[0].shape.size();
    const size_t maxRank = std::max(xRank, yRank);
    if (xRank == 0 || yRank == 0 || maxRank > 20) return false;
    const LongType xFirst = static_cast<LongType>(2) << (maxRank - xRank);
    const LongType yFirst = static_cast<LongType>(2) << (maxRank - yRank);
    canonicalizeDenseAllAxes(candidate.inputs[static_cast<size_t>(srcIdx)], xFirst);
    canonicalizeDenseAllAxes(candidate.outputs[0], yFirst);
    for (kernelspec::SlotOperand& input : candidate.inputs) {
      if (!input.valuesKeyed && input.inputRole == ::sd::ops::InputRole::DATA) {
        input.values.clear();
      }
    }
  } else if (eligiblePad) {
    const size_t rank = candidate.outputs[0].shape.size();
    if (candidate.inputs.size() < 2 || candidate.inputs[0].shape.size() != rank ||
        dispatch.layout.padAxes.size() != rank ||
        candidate.inputs[1].values.size() != 2 * rank) {
      return false;
    }
    canonicalizeDenseAllAxes(candidate.inputs[0]);
    candidate.outputs[0].shape.resize(rank);
    for (size_t a = 0; a < rank; ++a) {
      const LongType before = dispatch.layout.padAxes[a].before;
      candidate.inputs[1].values[2 * a] = static_cast<double>(before);
      candidate.inputs[1].values[2 * a + 1] = 0.0;
      candidate.outputs[0].shape[a] = 2 + before;
    }
    candidate.outputs[0].order = 'c';
    candidate.outputs[0].strides.assign(rank, 1);
    LongType stride = 1;
    for (size_t d = rank; d-- > 0;) {
      candidate.outputs[0].strides[d] = stride;
      stride *= candidate.outputs[0].shape[d] > 0 ? candidate.outputs[0].shape[d] : 1;
    }
    candidate.inputs[0].values.clear();
    candidate.inputs[0].valuesKnown = false;
    candidate.inputs[0].valuesKeyed = false;
  } else if (eligibleSplit) {
    const int axis = dispatch.layout.axis;
    const int dataIdx = !dispatch.layout.dataSrcs.empty() ? dispatch.layout.dataSrcs[0] : -1;
    const size_t numOut = candidate.outputs.size();
    if (dataIdx < 0 || static_cast<size_t>(dataIdx) >= candidate.inputs.size() || numOut == 0) return false;
    kernelspec::SlotOperand& dataOp = candidate.inputs[static_cast<size_t>(dataIdx)];
    const size_t rank = dataOp.shape.size();
    if (axis < 0 || static_cast<size_t>(axis) >= rank) return false;
    canonicalizeDenseAllAxes(dataOp);
    dataOp.shape[static_cast<size_t>(axis)] = static_cast<LongType>(2 * numOut);
    dataOp.strides.assign(rank, 1);
    LongType stride = 1;
    for (size_t d = rank; d-- > 0;) {
      dataOp.strides[d] = stride;
      stride *= dataOp.shape[d] > 0 ? dataOp.shape[d] : 1;
    }
    dataOp.values.clear();
    dataOp.valuesKnown = false;
    dataOp.valuesKeyed = false;
    if (dispatch.layout.expansion == kernelspec::LayoutExpansion::SPLIT_V && candidate.inputs.size() >= 2) {
      candidate.inputs[1].values.clear();
      candidate.inputs[1].valuesKnown = false;
      candidate.inputs[1].valuesKeyed = false;
    }
    for (kernelspec::SlotOperand& outOp : candidate.outputs) {
      canonicalizeDenseAllAxes(outOp);
    }
  } else if (eligibleXwPlusB) {
    const kernelspec::MatmulAddressing& a = dispatch.matmulAddressing;
    const int leftIdx = a.leftInput;
    const int rightIdx = a.rightInputs[0];
    if (leftIdx < 0 || static_cast<size_t>(leftIdx) >= candidate.inputs.size() ||
        rightIdx < 0 || static_cast<size_t>(rightIdx) >= candidate.inputs.size() ||
        a.left.size() != 2 || a.rights[0].size() != 2 || a.output.size() != 2) {
      return false;
    }
    int aM = -1, aK = -1, bK = -1, bN = -1, cM = -1, cN = -1;
    for (int i = 0; i < 2; ++i) {
      if (a.left[i].component == kernelspec::MatmulDim::M) aM = i;
      else if (a.left[i].component == kernelspec::MatmulDim::K) aK = i;
      if (a.rights[0][i].component == kernelspec::MatmulDim::K) bK = i;
      else if (a.rights[0][i].component == kernelspec::MatmulDim::N) bN = i;
      if (a.output[i].component == kernelspec::MatmulDim::M) cM = i;
      else if (a.output[i].component == kernelspec::MatmulDim::N) cN = i;
    }
    if (aM < 0 || aK < 0 || bK < 0 || bN < 0 || cM < 0 || cN < 0) return false;
    const bool narrowSubgroup =
        (dispatch.slot.device.subgroupSize > 0 && dispatch.slot.device.subgroupSize <= 16) ||
        (!dispatch.slot.device.subgroups && dispatch.slot.device.subgroupSize == 0);
    const bool wideOk =
        !narrowSubgroup && (dispatch.slot.device.maxWorkgroupSize == 0 || dispatch.slot.device.maxWorkgroupSize >= 256);
    LongType cMVal = 16, cKVal = 16, cNVal = 16;
    if (wideOk) {
      cKVal = (a.k >= 64) ? 64 : 32;
      if (a.m >= 32 && a.n >= 32 && ((a.m + 31) / 32) * ((a.n + 31) / 32) >= 96) {
        cMVal = 128;
        cNVal = 768;
        cKVal = 32;
      } else if (a.n >= 64 && ((a.m + 15) / 16) * ((a.n + 63) / 64) >= 96) {
        cMVal = 16;
        cNVal = 6144;
        cKVal = 32;
      } else if (a.n >= 32 && ((a.m + 15) / 16) * ((a.n + 31) / 32) >= 96) {
        cMVal = 16;
        cNVal = 3072;
        cKVal = 32;
      } else if (((a.m + 15) / 16) * ((a.n + 15) / 16) >= 96) {
        cMVal = 16;
        cNVal = 1536;
      } else if (a.n >= 16) {
        cMVal = 16;
        cNVal = 64;
      } else {
        cMVal = 16;
        cKVal = 16;
        cNVal = 8;
      }
    }
    auto setDense = [](kernelspec::SlotOperand& op, std::vector<LongType> shape) {
      op.shape = std::move(shape);
      op.order = 'c';
      op.strides.assign(op.shape.size(), 1);
      LongType stride = 1;
      for (size_t d = op.shape.size(); d-- > 0;) {
        op.strides[d] = stride;
        stride *= op.shape[d] > 0 ? op.shape[d] : 1;
      }
    };
    std::vector<LongType> xShape(2), wShape(2), yShape(2);
    xShape[aM] = cMVal;
    xShape[aK] = cKVal;
    wShape[bK] = cKVal;
    wShape[bN] = cNVal;
    yShape[cM] = cMVal;
    yShape[cN] = cNVal;
    setDense(candidate.inputs[static_cast<size_t>(leftIdx)], std::move(xShape));
    setDense(candidate.inputs[static_cast<size_t>(rightIdx)], std::move(wShape));
    setDense(candidate.outputs[0], std::move(yShape));
    if (a.paramInputs.size() == 1) {
      const int biasIdx = a.paramInputs[0];
      if (biasIdx < 0 || static_cast<size_t>(biasIdx) >= candidate.inputs.size()) return false;
      setDense(candidate.inputs[static_cast<size_t>(biasIdx)], {cNVal});
    }
    for (kernelspec::SlotOperand& input : candidate.inputs) {
      if (!input.valuesKeyed && input.inputRole == ::sd::ops::InputRole::DATA) {
        input.values.clear();
      }
    }
  } else if (eligibleMatmul) {
    const int leftIdx = dispatch.matmulAddressing.leftInput;
    const int rightIdx = dispatch.matmulAddressing.rightInputs[0];
    if (leftIdx < 0 || static_cast<size_t>(leftIdx) >= candidate.inputs.size() ||
        rightIdx < 0 || static_cast<size_t>(rightIdx) >= candidate.inputs.size()) {
      return false;
    }
    // Wave 119 v2: Preserve last-2-axis transposed stride orientation (e.g. permute(0,1,3,2)
    // attention Q/V views with strides [..., 1, T]) so VulkanTiledGemm emits unit-stride coalesced
    // aTransposed / bTransposed cooperative tile loads instead of stride-T uncoalesced loads.
    auto canonicalizeMatmulInput = [&](kernelspec::SlotOperand& op) {
      const size_t r = op.shape.size();
      const bool lastTwoTransposed =
          (r >= 2 && op.strides.size() == r && op.strides[r - 2] == 1 && op.strides[r - 1] > 1);
      canonicalizeDenseAllAxes(op);
      if (lastTwoTransposed) {
        op.strides[r - 2] = 1;
        op.strides[r - 1] = 2;
      }
    };
    canonicalizeMatmulInput(candidate.inputs[static_cast<size_t>(leftIdx)]);
    canonicalizeMatmulInput(candidate.inputs[static_cast<size_t>(rightIdx)]);
    canonicalizeDenseAllAxes(candidate.outputs[0]);
    for (kernelspec::SlotOperand& input : candidate.inputs) {
      if (!input.valuesKeyed && input.inputRole == ::sd::ops::InputRole::DATA) {
        input.values.clear();
      }
    }
  } else if (eligibleLstm) {
    const kernelspec::DenseRecurrenceContract& c = dispatch.denseRecurrence;
    const int xIdx = kernelspec::dispatchInputOf(dispatch, c.xSrc);
    const int wxIdx = kernelspec::dispatchInputOf(dispatch, c.wxSrc);
    const int whIdx = kernelspec::dispatchInputOf(dispatch, c.whSrc);
    const int bIdx = kernelspec::dispatchInputOf(dispatch, c.bSrc);
    const int wpIdx = kernelspec::dispatchInputOf(dispatch, c.wpSrc);
    const int hIIdx = kernelspec::dispatchInputOf(dispatch, c.hISrc);
    const int cIIdx = kernelspec::dispatchInputOf(dispatch, c.cISrc);
    const int slIdx = kernelspec::dispatchInputOf(dispatch, c.seqLenMaskSrc);
    const int hSeqIdx = kernelspec::dispatchOutputOf(dispatch, c.outSlot);
    const int hLastIdx = c.hasLastH ? kernelspec::dispatchOutputOf(dispatch, c.lastHSlot) : -1;
    const int cLastIdx = c.hasLastC ? kernelspec::dispatchOutputOf(dispatch, c.lastCSlot) : -1;
    const bool bidirectional = c.direction != kernelspec::DenseRecurrenceDirection::FORWARD &&
                               c.direction != kernelspec::DenseRecurrenceDirection::BACKWARD;
    const bool hasScratch = !stage.scratch.empty();
    const LongType cT = 2;
    const LongType cB = 2;
    const LongType cIn = hasScratch ? 16 : 2;
    const LongType cH = hasScratch ? 16 : 2;
    auto setDenseShape = [](kernelspec::SlotOperand& op, const std::vector<LongType>& shape) {
      op.shape = shape;
      op.order = 'c';
      const size_t r = shape.size();
      op.strides.assign(r, 1);
      LongType stride = 1;
      for (size_t d = r; d-- > 0;) {
        op.strides[d] = stride;
        stride *= shape[d] > 0 ? shape[d] : 1;
      }
      op.values.clear();
      op.valuesKnown = false;
      op.valuesKeyed = false;
    };
    auto seqShape = [&](LongType feat) -> std::vector<LongType> {
      if (c.dataFormat == kernelspec::DenseRecurrenceDataFormat::NTS) return {cB, cT, feat};
      if (c.dataFormat == kernelspec::DenseRecurrenceDataFormat::NST) return {cB, feat, cT};
      return {cT, cB, feat};
    };
    auto stateShape = [&]() -> std::vector<LongType> {
      return bidirectional ? std::vector<LongType>{2, cB, cH} : std::vector<LongType>{cB, cH};
    };
    setDenseShape(candidate.inputs[static_cast<size_t>(xIdx)], seqShape(cIn));
    setDenseShape(candidate.inputs[static_cast<size_t>(wxIdx)],
                  bidirectional ? std::vector<LongType>{2, cIn, 4 * cH} : std::vector<LongType>{cIn, 4 * cH});
    setDenseShape(candidate.inputs[static_cast<size_t>(whIdx)],
                  bidirectional ? std::vector<LongType>{2, cH, 4 * cH} : std::vector<LongType>{cH, 4 * cH});
    if (bIdx >= 0) {
      setDenseShape(candidate.inputs[static_cast<size_t>(bIdx)],
                    bidirectional ? std::vector<LongType>{2, 4 * cH} : std::vector<LongType>{4 * cH});
    }
    if (wpIdx >= 0) {
      setDenseShape(candidate.inputs[static_cast<size_t>(wpIdx)],
                    bidirectional ? std::vector<LongType>{2, 3 * cH} : std::vector<LongType>{3 * cH});
    }
    if (hIIdx >= 0) {
      setDenseShape(candidate.inputs[static_cast<size_t>(hIIdx)], stateShape());
    }
    if (cIIdx >= 0) {
      setDenseShape(candidate.inputs[static_cast<size_t>(cIIdx)], stateShape());
    }
    if (slIdx >= 0) {
      setDenseShape(candidate.inputs[static_cast<size_t>(slIdx)], {cB});
    }
    if (hSeqIdx >= 0) {
      if (c.direction == kernelspec::DenseRecurrenceDirection::BIDIRECTIONAL_EXTRA_DIM) {
        setDenseShape(candidate.outputs[static_cast<size_t>(hSeqIdx)], {cT, 2, cB, cH});
      } else if (c.direction == kernelspec::DenseRecurrenceDirection::BIDIRECTIONAL_CONCAT) {
        setDenseShape(candidate.outputs[static_cast<size_t>(hSeqIdx)], seqShape(2 * cH));
      } else {
        setDenseShape(candidate.outputs[static_cast<size_t>(hSeqIdx)], seqShape(cH));
      }
    }
    if (hLastIdx >= 0) {
      setDenseShape(candidate.outputs[static_cast<size_t>(hLastIdx)], stateShape());
    }
    if (cLastIdx >= 0) {
      setDenseShape(candidate.outputs[static_cast<size_t>(cLastIdx)], stateShape());
    }
  } else if (eligibleNorm) {
    const kernelspec::NormContract& c = dispatch.norm;
    const int xIdx = kernelspec::dispatchInputOf(dispatch, c.dataSrc);
    const int outIdx = kernelspec::dispatchOutputOf(dispatch, c.outSlot);
    if (xIdx < 0 || static_cast<size_t>(xIdx) >= candidate.inputs.size() ||
        outIdx < 0 || static_cast<size_t>(outIdx) >= candidate.outputs.size()) {
      return false;
    }
    const bool isSkip = dispatch.row != nullptr && dispatch.row->normExpansion == kernelspec::NormExpansion::SKIP_RMS_NORM;
    canonicalizeDenseAllAxes(candidate.inputs[static_cast<size_t>(xIdx)]);
    candidate.inputs[static_cast<size_t>(xIdx)].values.clear();
    candidate.inputs[static_cast<size_t>(xIdx)].valuesKnown = false;
    candidate.inputs[static_cast<size_t>(xIdx)].valuesKeyed = false;
    canonicalizeDenseAllAxes(candidate.outputs[static_cast<size_t>(outIdx)]);
    if (isSkip) {
      const int skipIdx = kernelspec::dispatchInputOf(dispatch, c.params[0].src);
      if (skipIdx < 0 || static_cast<size_t>(skipIdx) >= candidate.inputs.size()) return false;
      canonicalizeDenseAllAxes(candidate.inputs[static_cast<size_t>(skipIdx)]);
      candidate.inputs[static_cast<size_t>(skipIdx)].values.clear();
      candidate.inputs[static_cast<size_t>(skipIdx)].valuesKnown = false;
      candidate.inputs[static_cast<size_t>(skipIdx)].valuesKeyed = false;
      if (c.hiddenSlot >= 0) {
        const int hIdx = kernelspec::dispatchOutputOf(dispatch, c.hiddenSlot);
        if (hIdx < 0 || static_cast<size_t>(hIdx) >= candidate.outputs.size()) return false;
        canonicalizeDenseAllAxes(candidate.outputs[static_cast<size_t>(hIdx)]);
      }
    }
    const size_t firstVecParam = isSkip ? 1u : 0u;
    for (size_t p = firstVecParam; p < c.params.size(); ++p) {
      const int pIdx = kernelspec::dispatchInputOf(dispatch, c.params[p].src);
      if (pIdx < 0 || static_cast<size_t>(pIdx) >= candidate.inputs.size()) return false;
      auto& pOp = candidate.inputs[static_cast<size_t>(pIdx)];
      const size_t pRank = pOp.shape.size();
      pOp.shape.assign(pRank, 1);
      if (pRank > 0) pOp.shape.back() = 2;
      pOp.order = 'c';
      pOp.strides.assign(pRank, 1);
      pOp.values.clear();
      pOp.valuesKnown = false;
      pOp.valuesKeyed = false;
    }
  } else if (eligibleBroadcast) {
    const int dataIdx = kernelspec::dispatchInputOf(dispatch, dispatch.layout.fillValueSrc);
    if (dataIdx < 0 || static_cast<size_t>(dataIdx) >= candidate.inputs.size()) return false;
    if (!candidate.inputs[static_cast<size_t>(dataIdx)].shape.empty()) {
      canonicalizeDenseAllAxes(candidate.inputs[static_cast<size_t>(dataIdx)]);
    } else {
      candidate.inputs[static_cast<size_t>(dataIdx)].order = 'c';
      candidate.inputs[static_cast<size_t>(dataIdx)].strides.clear();
    }
    candidate.inputs[static_cast<size_t>(dataIdx)].values.clear();
    candidate.inputs[static_cast<size_t>(dataIdx)].valuesKnown = false;
    candidate.inputs[static_cast<size_t>(dataIdx)].valuesKeyed = false;
    canonicalizeDenseAllAxes(candidate.outputs[0]);
    for (size_t i = 0; i < candidate.inputs.size(); ++i) {
      if (static_cast<int>(i) == dataIdx) continue;
      candidate.inputs[i].values.clear();
      candidate.inputs[i].valuesKnown = false;
      candidate.inputs[i].valuesKeyed = false;
    }
  } else if (eligibleGather) {
    const int tableIdx = dispatch.map.indexRead.tableStreams[0];
    const int idIdx = dispatch.map.indexRead.idStream;
    if (tableIdx < 0 || static_cast<size_t>(tableIdx) >= candidate.inputs.size() ||
        idIdx < 0 || static_cast<size_t>(idIdx) >= candidate.inputs.size()) {
      return false;
    }
    canonicalizeDenseAllAxes(candidate.inputs[static_cast<size_t>(tableIdx)]);
    candidate.inputs[static_cast<size_t>(tableIdx)].values.clear();
    candidate.inputs[static_cast<size_t>(tableIdx)].valuesKnown = false;
    candidate.inputs[static_cast<size_t>(tableIdx)].valuesKeyed = false;
    if (!candidate.inputs[static_cast<size_t>(idIdx)].shape.empty()) {
      canonicalizeDenseAllAxes(candidate.inputs[static_cast<size_t>(idIdx)]);
    } else {
      candidate.inputs[static_cast<size_t>(idIdx)].order = 'c';
      candidate.inputs[static_cast<size_t>(idIdx)].strides.clear();
    }
    candidate.inputs[static_cast<size_t>(idIdx)].values.clear();
    candidate.inputs[static_cast<size_t>(idIdx)].valuesKnown = false;
    candidate.inputs[static_cast<size_t>(idIdx)].valuesKeyed = false;
    canonicalizeDenseAllAxes(candidate.outputs[0]);
  } else if (eligibleReduce) {
    const kernelspec::ReduceContract& c = dispatch.reduceOutputs[0];
    const size_t xRank = candidate.inputs[0].shape.size();
    if (xRank == 0 || xRank > 20) return false;
    std::vector<uint8_t> isReduced(xRank, 0);
    for (int ax : c.axes) {
      if (ax < 0 || static_cast<size_t>(ax) >= xRank) return false;
      isReduced[static_cast<size_t>(ax)] = 1;
    }
    canonicalizeDenseAllAxes(candidate.inputs[0]);
    if (!candidate.inputs[0].valuesKeyed && candidate.inputs[0].inputRole == ::sd::ops::InputRole::DATA) {
      candidate.inputs[0].values.clear();
    }
    kernelspec::SlotOperand& yOp = candidate.outputs[0];
    if (c.keepDims && yOp.shape.size() == xRank) {
      for (size_t a = 0; a < xRank; ++a) {
        yOp.shape[a] = isReduced[a] ? 1 : 2;
      }
      yOp.order = 'c';
      yOp.strides.assign(xRank, 1);
      LongType stride = 1;
      for (size_t d = xRank; d-- > 0;) {
        yOp.strides[d] = stride;
        stride *= yOp.shape[d] > 0 ? yOp.shape[d] : 1;
      }
    } else if (c.axes.size() == xRank && yOp.shape.size() == 1 && yOp.shape[0] == 1) {
      yOp.order = 'c';
      yOp.strides = {1};
    } else if (!yOp.shape.empty()) {
      canonicalizeDenseAllAxes(yOp);
    } else {
      yOp.order = 'c';
      yOp.strides.clear();
    }
  } else if (eligibleConv) {
    const kernelspec::ConvolutionContract& c = dispatch.convolution;
    const kernelspec::ConvolutionBindings& b = c.bindings;
    const int spatial = static_cast<int>(c.rank);
    const size_t rank = static_cast<size_t>(2 + spatial);
    const bool isDeconv = c.expansion == kernelspec::ConvolutionExpansion::DECONV_GEMM_COL2IM;
    const bool isDepthwise = c.expansion == kernelspec::ConvolutionExpansion::DEPTHWISE_IM2COL_GEMM;
    if (b.data < 0 || static_cast<size_t>(b.data) >= candidate.inputs.size() ||
        b.weights < 0 || static_cast<size_t>(b.weights) >= candidate.inputs.size() ||
        c.wFormat < 0 || c.wFormat > 2 || candidate.outputs.empty()) {
      return false;
    }
    kernelspec::SlotOperand& xOp = candidate.inputs[static_cast<size_t>(b.data)];
    kernelspec::SlotOperand& wOp = candidate.inputs[static_cast<size_t>(b.weights)];
    kernelspec::SlotOperand& yOp = candidate.outputs[0];
    if (xOp.shape.size() != rank || wOp.shape.size() != rank || yOp.shape.size() != rank) return false;

    auto recomputeStrides = [](kernelspec::SlotOperand& op) {
      const size_t r = op.shape.size();
      std::vector<uint8_t> zeroStride(r, 0);
      if (op.strides.size() == r) {
        for (size_t d = 0; d < r; ++d) {
          if (op.strides[d] == 0) zeroStride[d] = 1;
        }
      }
      op.strides.assign(r, 1);
      if (r > 0) {
        if (op.order == 'f') {
          LongType stride = 1;
          for (size_t d = 0; d < r; ++d) {
            op.strides[d] = zeroStride[d] ? 0 : stride;
            stride *= op.shape[d] > 0 ? op.shape[d] : 1;
          }
        } else {
          LongType stride = 1;
          for (size_t d = r; d-- > 0;) {
            op.strides[d] = zeroStride[d] ? 0 : stride;
            stride *= op.shape[d] > 0 ? op.shape[d] : 1;
          }
        }
      }
    };

    // Canonicalize batch (axis 0), spatial axes, channel widths, layout order,
    // and (when shapeTableIArgs carries [stride, pad, dilation]) kernel widths,
    // strides, paddings, and dilations: VulkanDynamicConvToSpirv reads all of
    // these from SHAPE_TABLE, so one compiled SPIR-V binary serves every conv1d
    // or deconv2d layer across all kernel/dilation/padding/channel/length shapes.
    const size_t cAxis = c.isNCHW ? 1u : (rank - 1u);
    size_t wTapAxis[2] = {0, 0};
    size_t wInAxis = 0;
    size_t wOutAxis = 0;
    if (c.wFormat == 0) {
      for (int dim = 0; dim < spatial; ++dim) wTapAxis[dim] = static_cast<size_t>(dim);
      wInAxis = static_cast<size_t>(spatial);
      wOutAxis = static_cast<size_t>(spatial + 1);
    } else if (c.wFormat == 1) {
      wOutAxis = 0;
      wInAxis = 1;
      for (int dim = 0; dim < spatial; ++dim) wTapAxis[dim] = static_cast<size_t>(2 + dim);
    } else {
      wOutAxis = 0;
      for (int dim = 0; dim < spatial; ++dim) wTapAxis[dim] = static_cast<size_t>(1 + dim);
      wInAxis = static_cast<size_t>(spatial + 1);
    }
    const bool hasForwardRuntimePadDil =
        !isDeconv && dispatch.shapeTableIArgs.size() == static_cast<size_t>(2 * spatial) &&
        candidate.iArgs.size() >= static_cast<size_t>(4 * spatial + 1);
    const bool hasDeconv1dRuntimeSP =
        isDeconv && spatial == 2 && dispatch.shapeTableIArgs.size() == 2u &&
        dispatch.shapeTableIArgs[0] == 3 && dispatch.shapeTableIArgs[1] == 5 &&
        candidate.iArgs.size() >= 9u;
    const LongType origBatch = yOp.shape[0];
    const LongType origXChannels = xOp.shape[cAxis];
    const LongType origYChannels = yOp.shape[cAxis];
    const bool canonicalizeChannels = !isDepthwise || (origXChannels > 0 && origXChannels == origYChannels);
    const bool narrowSubgroupGpu =
        (dispatch.slot.device.subgroupSize > 0 && dispatch.slot.device.subgroupSize <= 16) ||
        (!dispatch.slot.device.subgroups && dispatch.slot.device.subgroupSize == 0);
    const size_t spAxis0 = c.isNCHW ? 2u : 1u;
    const LongType origOutW = yOp.shape[spAxis0];
    // Wave 26A-3 / Wave 47 / Wave 56 / Wave 61 / Wave 77: Split 1D forward non-depthwise conv on
    // desktop GPUs into four standalone SPIR-V binaries with zero register contamination:
    //   1) big-tile (64x64x16, 4x4=16 acc/thread, totalTiles64 >= 96)
    //   2) wide-mid-tile (32x64x16, 2x4=8 acc/thread, totalTiles32x64 >= 96; hits Kokoro vocoder
    //      Stage 1 oC=256/oW=1260 [80->160 tiles] and Piper HiFi-GAN Stage 4 oC=32/oW=25000+)
    //   3) mid32-tile (32x32x16, 2x2=4 acc/thread, totalTiles32 >= 96)
    //   4) small/narrow-tile (16x64x16 for oC<32 + 32x16x16 [totalTiles32x16>=96] + double-buf 16x16x16;
    //      saturates all 128 SMs on Kokoro decoder oC=1024/oW=63, oC=512/oW=126, oC=256/oW=126 & Piper oC=192)
    bool useBigConv1dTile =
        !narrowSubgroupGpu && !isDeconv && !isDepthwise && spatial == 1 && c.stride[0] >= 1 &&
        canonicalizeChannels && origBatch > 0 && origYChannels >= 64 && origOutW >= 64 &&
        origBatch * ((origYChannels + 63) / 64) * ((origOutW + 63) / 64) >= 96;
    const LongType tiles32x64 =
        (origBatch > 0 && origYChannels >= 32 && origOutW >= 64)
            ? (origBatch * ((origYChannels + 31) / 32) * ((origOutW + 63) / 64))
            : 0;
    // Wave 87: Avoid the 1.01-1.74 wave-tail deadzone (129..223 tiles on 128-SM GPUs, e.g. Kokoro
    // vocoder oC=256/oW=1260 and oC=512/oW=630 with 160 tiles = 128 + 32 idle-tail): route those
    // to 32x32x16 (320 tiles -> 25% less bottleneck-SM work & 2x higher occupancy) while keeping
    // 32x64x16 for full single-wave (96..128) and >=2-wave (>=224, e.g. Piper oC=32/oW=25000+) shapes.
    bool useWideMidConv1dTile =
        !useBigConv1dTile && !narrowSubgroupGpu && !isDeconv && !isDepthwise && spatial == 1 && c.stride[0] >= 1 &&
        canonicalizeChannels && ((tiles32x64 >= 96 && tiles32x64 <= 128) || tiles32x64 >= 224);
    bool useMid32Conv1dTile =
        !useBigConv1dTile && !useWideMidConv1dTile && !narrowSubgroupGpu && !isDeconv && !isDepthwise &&
        spatial == 1 && c.stride[0] >= 1 && canonicalizeChannels && origBatch > 0 && origYChannels >= 32 &&
        origOutW >= 32 && origBatch * ((origYChannels + 31) / 32) * ((origOutW + 31) / 32) >= 96;
    // Wave 94: Standalone 64x64x16 (4x4=16 outputs/thread, LDS.128, 17.4 KB double-buf smem) SPIR-V
    // binary for wide 1D-lifted deconv2d upsampling (Kokoro deconv2d #2/#3 & Piper large stages).
    const bool is1DLiftedDeconv =
        isDeconv && spatial == 2 && c.padMode == kernelspec::ConvPadMode::VALID &&
        c.kernel[0] == 1 && c.stride[0] == 1 && c.dilation[0] == 1 && c.padBefore[0] == 0 &&
        c.dilation[1] == 1 && (hasDeconv1dRuntimeSP || c.stride[1] > 1) && c.padBefore[1] >= 0;
    const LongType origOutH = spatial == 2 ? yOp.shape[spAxis0] : 0;
    const LongType origOutW2 = spatial == 2 ? yOp.shape[spAxis0 + 1] : 0;
    const LongType origSW = spatial == 2 ? c.stride[1] : 0;
    const LongType origQCount = (origOutW2 > 0 && origSW > 0) ? ((origOutW2 + origSW - 1) / origSW) : 0;
    const LongType deconvTiles64 =
        (is1DLiftedDeconv && origBatch > 0 && origOutH > 0 && origSW > 0 && origYChannels >= 64 && origQCount >= 64)
            ? (origBatch * origOutH * origSW * ((origYChannels + 63) / 64) * ((origQCount + 63) / 64))
            : 0;
    bool useBigDeconv1dTile =
        !narrowSubgroupGpu && is1DLiftedDeconv && canonicalizeChannels && deconvTiles64 >= 128;
    if (!narrowSubgroupGpu && canonicalizeChannels && kernelspec::hasActiveKernelTunings()) {
      kernelspec::KernelTuningQuery tq;
      tq.backend = "vulkan";
      tq.deviceName = candidate.device.acceleratorName;
      tq.deviceId = candidate.device.deviceId;
      tq.subgroupSize = candidate.device.subgroupSize;
      tq.opName = candidate.opName;
      tq.category = "CONVOLUTION";
      tq.dtype = DataTypeUtils::asString(xOp.type);
      tq.rows = origYChannels;
      tq.cols = (spatial == 1) ? origOutW : origOutW2;
      tq.numel = origBatch * origYChannels * tq.cols;
      const kernelspec::ResolvedKernelTuning tuned = kernelspec::resolveKernelTuning(tq);
      if (tuned.matched && tuned.config.convTileTier >= 0) {
        if (!isDeconv && !isDepthwise && spatial == 1 && c.stride[0] >= 1) {
          useBigConv1dTile = (tuned.config.convTileTier >= 3);
          useWideMidConv1dTile = (tuned.config.convTileTier == 2);
          useMid32Conv1dTile = (tuned.config.convTileTier == 1);
        } else if (is1DLiftedDeconv) {
          useBigDeconv1dTile = (tuned.config.convTileTier >= 1);
        }
      }
    }
    const LongType canonOutC =
        (useBigConv1dTile || useBigDeconv1dTile) ? 64 : ((useWideMidConv1dTile || useMid32Conv1dTile) ? 32 : 2);

    xOp.shape[0] = 2;
    yOp.shape[0] = 2;
    if (canonicalizeChannels) {
      xOp.shape[cAxis] = 2;
      yOp.shape[cAxis] = canonOutC;
      if (isDeconv) {
        wOp.shape[wInAxis] = canonOutC;
        if (!isDepthwise) {
          wOp.shape[wOutAxis] = 2;
        }
      } else {
        wOp.shape[wInAxis] = 2;
        if (!isDepthwise) {
          wOp.shape[wOutAxis] = canonOutC;
        }
      }
      if (b.bias >= 0 && static_cast<size_t>(b.bias) < candidate.inputs.size()) {
        kernelspec::SlotOperand& biasOp = candidate.inputs[static_cast<size_t>(b.bias)];
        if (biasOp.shape.size() == 1 && biasOp.shape[0] == origYChannels) {
          biasOp.shape[0] = canonOutC;
          biasOp.order = 'c';
          recomputeStrides(biasOp);
        }
      }
    }
    for (int dim = 0; dim < spatial; ++dim) {
      const size_t axis = static_cast<size_t>(c.isNCHW ? (2 + dim) : (1 + dim));
      LongType usedK = c.kernel[dim];
      LongType usedS = c.stride[dim];
      LongType usedPBefore = c.padBefore[dim];
      LongType usedPAfter = c.padAfter[dim];
      LongType usedD = c.dilation[dim];
      if (hasForwardRuntimePadDil) {
        usedK = (c.kernel[dim] == 1) ? 1 : 2;
        usedD = 1;
        wOp.shape[wTapAxis[dim]] = usedK;
        if (candidate.iArgs[static_cast<size_t>(dim)] > 0) {
          candidate.iArgs[static_cast<size_t>(dim)] = usedK;
        }
        if (c.padMode == kernelspec::ConvPadMode::VALID) {
          usedPBefore = (c.padBefore[dim] > 0) ? 1 : 0;
          usedPAfter = usedPBefore;
          candidate.iArgs[static_cast<size_t>(2 * spatial + dim)] = usedPBefore;
        } else if (candidate.iArgs[static_cast<size_t>(2 * spatial + dim)] > 0) {
          candidate.iArgs[static_cast<size_t>(2 * spatial + dim)] = 1;
        }
        candidate.iArgs[static_cast<size_t>(3 * spatial + dim)] = usedD;
      } else if (hasDeconv1dRuntimeSP && dim == 1) {
        usedK = (c.kernel[1] == 1) ? 1 : 2;
        usedS = 1;
        usedPBefore = (c.padBefore[1] > 0) ? 1 : 0;
        usedPAfter = usedPBefore;
        wOp.shape[wTapAxis[1]] = usedK;
        if (candidate.iArgs[1] > 0) {
          candidate.iArgs[1] = usedK;
        }
        candidate.iArgs[3] = usedS;
        candidate.iArgs[5] = usedPBefore;
      }
      const LongType effK = (usedK - 1) * usedD + 1;
      const LongType targetOut = ((useBigConv1dTile || useWideMidConv1dTile) && dim == 0)
                                     ? 4096
                                     : ((useMid32Conv1dTile && dim == 0) ? 1536 : 2);
      LongType canonIn = 2;
      LongType canonOut = targetOut;
      if (!isDeconv) {
        if (c.padMode == kernelspec::ConvPadMode::SAME) {
          canonOut = targetOut;
          canonIn = targetOut * usedS;
        } else {
          const LongType totalPad = usedPBefore + usedPAfter;
          const LongType neededIn = (targetOut - 1) * usedS + effK - totalPad;
          canonIn = neededIn > 2 ? neededIn : 2;
          const LongType num = canonIn + totalPad - effK;
          if (num < 0) return false;
          canonOut = num / usedS + 1;
          if (canonOut < 1) return false;
        }
      } else {
        if (c.padMode == kernelspec::ConvPadMode::SAME) {
          canonIn = (useBigDeconv1dTile && dim == 1) ? 4096 : 2;
          canonOut = canonIn * usedS;
        } else {
          canonIn = ((useBigDeconv1dTile && dim == 1) ? 4096 : 2) + 2 * usedPBefore;
          const LongType neededOut = (canonIn - 1) * usedS + effK - 2 * usedPBefore;
          canonOut = neededOut > 2 ? neededOut : 2;
        }
      }
      xOp.shape[axis] = canonIn;
      yOp.shape[axis] = canonOut;
    }
    xOp.order = 'c';
    wOp.order = 'c';
    yOp.order = 'c';
    recomputeStrides(xOp);
    recomputeStrides(wOp);
    recomputeStrides(yOp);
    for (kernelspec::SlotOperand& input : candidate.inputs) {
      if (!input.valuesKeyed && input.inputRole == ::sd::ops::InputRole::DATA) {
        input.values.clear();
      }
    }
  } else {
    for (kernelspec::SlotOperand& input : candidate.inputs) {
      if (dispatch.kind == kernelspec::RowProgramKind::SCATTER_INDEX) {
        canonicalizeRuntimeExtentOperand(input);
        input.values.clear();
        input.valuesKeyed = false;
      } else if (!input.valuesKeyed && input.inputRole == ::sd::ops::InputRole::DATA) {
        canonicalizeRuntimeExtentOperand(input);
        input.values.clear();
      }
    }
    for (kernelspec::SlotOperand& output : candidate.outputs) {
      canonicalizeRuntimeExtentOperand(output);
    }
  }

  // Self-verify that the canonicalized carrier reproduces the exact same
  // dispatch kind, types, runtime-state ABI (including SHAPE_TABLE width/size),
  // and stage schedule/rowExtents before substituting it into the cache key.
  // Cache (checkDispatch, checkStages) by (vulkanEncodeSlotDescriptor(candidate), oracleStamp)
  // so repeated dynamic-extent ops skip redundant dispatchSlot + dispatchStages + re-encoding.
  std::string encodedCandidate = vulkanEncodeSlotDescriptor(candidate);
  const uint64_t currentOracleStamp = kernelspec::emissionOracleStamp();
  std::shared_ptr<const CachedCanonicalCandidate> cachedEntry;
  {
    auto& cache = canonicalCandidateCache();
    std::lock_guard<std::mutex> lock(cache.mutex);
    if (cache.oracleStamp != currentOracleStamp) {
      cache.entries.clear();
      cache.oracleStamp = currentOracleStamp;
    } else {
      auto it = cache.entries.find(encodedCandidate);
      if (it != cache.entries.end()) cachedEntry = it->second;
    }
  }
  if (!cachedEntry) {
    auto fresh = std::make_shared<CachedCanonicalCandidate>();
    fresh->dispatch = kernelspec::dispatchSlot(candidate);
    if (fresh->dispatch.hasProgram()) {
      fresh->stages = kernelspec::dispatchStages(fresh->dispatch, traits);
      fresh->stagesComputed = true;
    }
    cachedEntry = fresh;
    auto& cache = canonicalCandidateCache();
    std::lock_guard<std::mutex> lock(cache.mutex);
    if (cache.oracleStamp == currentOracleStamp) {
      if (cache.entries.size() >= kMaxCanonicalCandidateCacheEntries) cache.entries.clear();
      cache.entries.emplace(encodedCandidate, cachedEntry);
    }
  }
  const kernelspec::RowDispatch& checkDispatch = cachedEntry->dispatch;
  if (!checkDispatch.hasProgram() || checkDispatch.kind != dispatch.kind ||
      checkDispatch.compute != dispatch.compute || checkDispatch.storage != dispatch.storage ||
      checkDispatch.runtimeState.size() != dispatch.runtimeState.size()) {
    return false;
  }
  if (eligibleConv) {
    const kernelspec::ConvolutionContract& origC = dispatch.convolution;
    const kernelspec::ConvolutionContract& checkC = checkDispatch.convolution;
    if (!checkC.supported() || checkC.expansion != origC.expansion || checkC.rank != origC.rank ||
        checkC.isNCHW != origC.isNCHW || checkC.wFormat != origC.wFormat || checkC.padMode != origC.padMode ||
        checkDispatch.shapeTableIArgs != dispatch.shapeTableIArgs) {
      return false;
    }
    const int spatialRank = static_cast<int>(origC.rank);
    const bool isDeconv = origC.expansion == kernelspec::ConvolutionExpansion::DECONV_GEMM_COL2IM;
    const bool hasForwardRuntimePadDil =
        !isDeconv && dispatch.shapeTableIArgs.size() == static_cast<size_t>(2 * spatialRank);
    const bool hasDeconv1dRuntimeSP =
        isDeconv && spatialRank == 2 && dispatch.shapeTableIArgs.size() == 2u &&
        dispatch.shapeTableIArgs[0] == 3 && dispatch.shapeTableIArgs[1] == 5;
    for (int dim = 0; dim < spatialRank; ++dim) {
      if (hasForwardRuntimePadDil) {
        if ((checkC.kernel[dim] == 1) != (origC.kernel[dim] == 1) ||
            checkC.stride[dim] != origC.stride[dim] ||
            (origC.padMode == kernelspec::ConvPadMode::VALID &&
             ((checkC.padBefore[dim] > 0) != (origC.padBefore[dim] > 0)))) {
          return false;
        }
      } else if (hasDeconv1dRuntimeSP && dim == 1) {
        if ((checkC.kernel[1] == 1) != (origC.kernel[1] == 1) ||
            checkC.dilation[1] != origC.dilation[1] ||
            checkC.stride[1] < 1 ||
            ((checkC.padBefore[1] > 0) != (origC.padBefore[1] > 0))) {
          return false;
        }
      } else {
        if (checkC.kernel[dim] != origC.kernel[dim] || checkC.stride[dim] != origC.stride[dim] ||
            checkC.dilation[dim] != origC.dilation[dim] ||
            (origC.padMode != kernelspec::ConvPadMode::SAME && checkC.padBefore[dim] != origC.padBefore[dim])) {
          return false;
        }
      }
    }
    const kernelspec::ConvolutionSchedule origSched = kernelspec::dispatchConvolutionSchedule(dispatch, 0);
    const kernelspec::ConvolutionSchedule checkSched = kernelspec::dispatchConvolutionSchedule(checkDispatch, 0);
    if (!origSched.ok() || !checkSched.ok() || origSched.quantized || checkSched.quantized ||
        checkSched.stageType() != origSched.stageType()) {
      return false;
    }
  }
  if (eligibleRandomGaussian) {
    if (!checkDispatch.randomGeneration.ok() ||
        checkDispatch.randomGeneration.kind != dispatch.randomGeneration.kind ||
        checkDispatch.slot.tArgs != dispatch.slot.tArgs) {
      return false;
    }
  }
  if (eligibleShapeOf) {
    if (!checkDispatch.shapeMetadata.ok() ||
        checkDispatch.shapeMetadata.kind != dispatch.shapeMetadata.kind) {
      return false;
    }
  }
  if (eligibleRange) {
    if (!checkDispatch.arithmeticSequence.ok() ||
        checkDispatch.arithmeticSequence.integerValued != dispatch.arithmeticSequence.integerValued ||
        checkDispatch.arithmeticSequence.startFromTensorInput != dispatch.arithmeticSequence.startFromTensorInput ||
        checkDispatch.arithmeticSequence.deltaFromTensorInput != dispatch.arithmeticSequence.deltaFromTensorInput ||
        checkDispatch.arithmeticSequence.start != dispatch.arithmeticSequence.start ||
        checkDispatch.arithmeticSequence.delta != dispatch.arithmeticSequence.delta ||
        checkDispatch.arithmeticSequence.integerStart != dispatch.arithmeticSequence.integerStart ||
        checkDispatch.arithmeticSequence.integerDelta != dispatch.arithmeticSequence.integerDelta) {
      return false;
    }
  }
  if (eligibleFill) {
    if (dispatch.kind == kernelspec::RowProgramKind::FILL &&
        checkDispatch.fill.fillValue != dispatch.fill.fillValue) {
      return false;
    }
    if (dispatch.kind == kernelspec::RowProgramKind::SCALAR_FILL &&
        (checkDispatch.scalarFill.tensorValueInput != dispatch.scalarFill.tensorValueInput ||
         checkDispatch.scalarFill.integerValued != dispatch.scalarFill.integerValued ||
         checkDispatch.scalarFill.integerValue != dispatch.scalarFill.integerValue ||
         checkDispatch.scalarFill.value != dispatch.scalarFill.value)) {
      return false;
    }
  }
  if (eligibleCast) {
    if (checkDispatch.castPairs.size() != 1 ||
        checkDispatch.castPairs[0].source != dispatch.castPairs[0].source ||
        checkDispatch.castPairs[0].program.step != dispatch.castPairs[0].program.step ||
        checkDispatch.castPairs[0].program.from != dispatch.castPairs[0].program.from ||
        checkDispatch.castPairs[0].program.to != dispatch.castPairs[0].program.to) {
      return false;
    }
  }
  if (eligiblePad) {
    if (!checkDispatch.layout.supported() ||
        checkDispatch.layout.expansion != kernelspec::LayoutExpansion::PAD ||
        checkDispatch.layout.boundary != kernelspec::LayoutBoundaryRule::CONSTANT ||
        checkDispatch.layout.padValueInput >= 0 ||
        checkDispatch.layout.padConstant != dispatch.layout.padConstant ||
        checkDispatch.layout.padAxes.size() != dispatch.layout.padAxes.size()) {
      return false;
    }
    for (size_t a = 0; a < dispatch.layout.padAxes.size(); ++a) {
      if (checkDispatch.layout.padAxes[a].before != dispatch.layout.padAxes[a].before) {
        return false;
      }
    }
  }
  if (eligibleSplit) {
    if (!checkDispatch.layout.supported() ||
        checkDispatch.layout.expansion != dispatch.layout.expansion ||
        checkDispatch.layout.axis != dispatch.layout.axis ||
        checkDispatch.layout.dataSrcs != dispatch.layout.dataSrcs ||
        checkDispatch.slot.outputs.size() != dispatch.slot.outputs.size()) {
      return false;
    }
  }
  if (eligibleXwPlusB) {
    const kernelspec::MatmulAddressing& origA = dispatch.matmulAddressing;
    const kernelspec::MatmulAddressing& checkA = checkDispatch.matmulAddressing;
    if (!checkA.supported() || checkDispatch.matmul.kind != dispatch.matmul.kind ||
        checkA.leftInput != origA.leftInput || checkA.rightInputs != origA.rightInputs ||
        checkA.paramInputs != origA.paramInputs ||
        checkA.left.size() != 2 || origA.left.size() != 2 ||
        checkA.rights.size() != 1 || checkA.rights[0].size() != 2 ||
        checkA.output.size() != 2) {
      return false;
    }
    for (size_t i = 0; i < 2; ++i) {
      if (checkA.left[i].component != origA.left[i].component ||
          checkA.rights[0][i].component != origA.rights[0][i].component ||
          checkA.output[i].component != origA.output[i].component) {
        return false;
      }
    }
  }
  if (eligibleMatmul) {
    const kernelspec::MatmulAddressing& origA = dispatch.matmulAddressing;
    const kernelspec::MatmulAddressing& checkA = checkDispatch.matmulAddressing;
    if (!checkA.supported() || checkDispatch.matmul.kind != dispatch.matmul.kind ||
        checkA.leftInput != origA.leftInput || checkA.rightInputs != origA.rightInputs ||
        checkA.left.size() != origA.left.size() || checkA.rights.size() != origA.rights.size() ||
        checkA.rights[0].size() != origA.rights[0].size() || checkA.output.size() != origA.output.size()) {
      return false;
    }
    const size_t mRank = origA.left.size();
    auto isSimpleBatchAxis = [](const kernelspec::MatmulDim& dim) {
      return dim.component == kernelspec::MatmulDim::BATCH ||
             (dim.component == kernelspec::MatmulDim::ZERO && dim.at == 0);
    };
    for (size_t i = 0; i < mRank; ++i) {
      if (i + 2 < mRank) {
        if (!isSimpleBatchAxis(origA.left[i]) || checkA.left[i].component != kernelspec::MatmulDim::BATCH ||
            !isSimpleBatchAxis(origA.rights[0][i]) || checkA.rights[0][i].component != kernelspec::MatmulDim::BATCH ||
            !isSimpleBatchAxis(origA.output[i]) || checkA.output[i].component != kernelspec::MatmulDim::BATCH) {
          return false;
        }
      } else {
        if (checkA.left[i].component != origA.left[i].component ||
            checkA.rights[0][i].component != origA.rights[0][i].component ||
            checkA.output[i].component != origA.output[i].component) {
          return false;
        }
      }
    }
  }
  if (eligibleLstm) {
    const kernelspec::DenseRecurrenceContract& origC = dispatch.denseRecurrence;
    const kernelspec::DenseRecurrenceContract& checkC = checkDispatch.denseRecurrence;
    if (!checkC.supported() || !checkC.program.ok() ||
        checkC.program.kind != origC.program.kind ||
        checkC.direction != origC.direction || checkC.dataFormat != origC.dataFormat ||
        checkC.gateAct != origC.gateAct || checkC.cellAct != origC.cellAct || checkC.outAct != origC.outAct ||
        checkC.gateAlpha != origC.gateAlpha || checkC.gateBeta != origC.gateBeta ||
        checkC.cellAlpha != origC.cellAlpha || checkC.cellBeta != origC.cellBeta ||
        checkC.outAlpha != origC.outAlpha || checkC.outBeta != origC.outBeta ||
        checkC.clipValue != origC.clipValue ||
        checkC.program.hasPeephole != origC.program.hasPeephole ||
        checkC.program.hasCellClip != origC.program.hasCellClip ||
        checkC.program.outputType != origC.program.outputType ||
        checkC.xSrc != origC.xSrc || checkC.wxSrc != origC.wxSrc || checkC.whSrc != origC.whSrc ||
        checkC.bSrc != origC.bSrc || checkC.wpSrc != origC.wpSrc ||
        checkC.hISrc != origC.hISrc || checkC.cISrc != origC.cISrc ||
        checkC.seqLenMaskSrc != origC.seqLenMaskSrc ||
        checkC.seqLenIsConstantSource != origC.seqLenIsConstantSource ||
        checkC.outSlot != origC.outSlot || checkC.hasLastH != origC.hasLastH ||
        checkC.lastHSlot != origC.lastHSlot || checkC.hasLastC != origC.hasLastC ||
        checkC.lastCSlot != origC.lastCSlot) {
      return false;
    }
  }
  if (eligibleNorm) {
    if (!checkDispatch.norm.supported() ||
        checkDispatch.row == nullptr || dispatch.row == nullptr ||
        checkDispatch.row->normExpansion != dispatch.row->normExpansion ||
        checkDispatch.norm.axes != dispatch.norm.axes ||
        checkDispatch.norm.params.size() != dispatch.norm.params.size() ||
        checkDispatch.norm.hiddenSlot != dispatch.norm.hiddenSlot ||
        checkDispatch.norm.scalars != dispatch.norm.scalars) {
      return false;
    }
  }
  if (eligibleBroadcast) {
    if (!checkDispatch.layout.supported() ||
        checkDispatch.layout.expansion != kernelspec::LayoutExpansion::BROADCAST ||
        checkDispatch.layout.fillValueSrc != dispatch.layout.fillValueSrc) {
      return false;
    }
  }
  if (eligibleGather) {
    if (!checkDispatch.map.admitted() || !checkDispatch.map.indexRead.present ||
        checkDispatch.map.indexRead.allZero ||
        checkDispatch.map.indexRead.tableStreams != dispatch.map.indexRead.tableStreams ||
        checkDispatch.map.indexRead.idStream != dispatch.map.indexRead.idStream ||
        checkDispatch.map.indexRead.clamp != dispatch.map.indexRead.clamp ||
        checkDispatch.map.indexRead.statusCode != dispatch.map.indexRead.statusCode) {
      return false;
    }
  }
  if (eligibleReduce) {
    if (checkDispatch.reduceOutputs.size() != 1 || !checkDispatch.reduceOutputs[0].supported() ||
        checkDispatch.reduceOutputs[0].identity ||
        checkDispatch.reduceOutputs[0].axes != dispatch.reduceOutputs[0].axes ||
        checkDispatch.reduceOutputs[0].keepDims != dispatch.reduceOutputs[0].keepDims ||
        checkDispatch.reduceOutputs[0].dataSrcs != dispatch.reduceOutputs[0].dataSrcs ||
        checkDispatch.row == nullptr || dispatch.row == nullptr ||
        checkDispatch.row->name != dispatch.row->name ||
        checkDispatch.row->legacyFamily != dispatch.row->legacyFamily ||
        checkDispatch.row->legacyOpNum != dispatch.row->legacyOpNum) {
      return false;
    }
  }
  if (dispatch.kind == kernelspec::RowProgramKind::MAP && dispatch.mapReadsShapeTableExtents) {
    if (!checkDispatch.map.admitted() || !checkDispatch.mapReadsShapeTableExtents ||
        checkDispatch.map.invocation.spec != dispatch.map.invocation.spec ||
        checkDispatch.map.invocation.scalars != dispatch.map.invocation.scalars) {
      return false;
    }
  }
  for (size_t r = 0; r < dispatch.runtimeState.size(); ++r) {
    if (checkDispatch.runtimeState[r].type != dispatch.runtimeState[r].type ||
        checkDispatch.runtimeState[r].shape != dispatch.runtimeState[r].shape) {
      return false;
    }
  }
  const kernelspec::KernelStages& checkStages = cachedEntry->stages;
  if (!cachedEntry->stagesComputed || !checkStages.ok() || checkStages.stages.size() != stages.stages.size()) return false;
  const kernelspec::KernelStage& checkStage = checkStages.stages[stageIndex];
  const bool scratchMatches = eligibleLstm
      ? (checkStage.scratch.size() == stage.scratch.size())
      : checkStage.scratch.empty();
  const bool lanesMatch = eligibleNorm || (checkStage.lanes == stage.lanes);
  if (!lanesMatch || !scratchMatches ||
      !sameRowExtents(checkStage.rowExtents, stage.rowExtents)) {
    return false;
  }

  outTypes = types;
  for (size_t a = 0; a < outTypes.size() && a < canonicalizableArg.size(); ++a) {
    if (canonicalizableArg[a] == 0) continue;
    const size_t xPos = outTypes[a].find('x');
    if (xPos != std::string::npos) {
      outTypes[a] = "2" + outTypes[a].substr(xPos);
    }
  }
  if (eligibleLstm && !stage.scratch.empty() && outTypes.size() >= 2u) {
    const size_t scratchArgIdx = outTypes.size() - 2u;
    const size_t xPos = outTypes[scratchArgIdx].find('x');
    if (xPos != std::string::npos) {
      outTypes[scratchArgIdx] = "2" + outTypes[scratchArgIdx].substr(xPos);
    }
  }
  outSlot = std::move(candidate);
  if (outEncodedSlot != nullptr) *outEncodedSlot = std::move(encodedCandidate);
  return true;
}

// ADR-0194 range carrier canonicalization: when every member of a fused range is a
// positions MAP reading its extents and strides from the range's NARROW (INT32)
// SHAPE_TABLE, canonicalizing all member shapes/strides and memref lengths collapses
// varying runtime extents (e.g. dynamic TTS frame lengths) into one VulkanPipelineCache
// and SPIR-V disk-cache entry while live SHAPE_TABLE bytes and launch grid stay exact.
bool canonicalizeRuntimeExtentsRangeCarrier(
    const std::vector<kernelspec::SlotDescriptor>& carriedMembers,
    const std::vector<kernelspec::RowDispatch>& carriedDispatches,
    const std::vector<LongType>& carriedOutputs,
    const kernelspec::DispatchRangePlan& plan,
    const kernelspec::KernelStages& stages,
    size_t stageIndex,
    const kernelspec::LaneTableTraits& traits,
    const std::vector<std::string>& types,
    const std::vector<uint8_t>& canonicalizableArg,
    bool allBackingNarrow,
    std::vector<kernelspec::SlotDescriptor>& outMembers,
    std::vector<std::string>& outTypes) {
  if (!allBackingNarrow || stageIndex >= stages.stages.size()) return false;
  const kernelspec::KernelStage& stage = stages.stages[stageIndex];
  if (!stage.scratch.empty()) return false;
  if (plan.kernel.shapeTableInput < 0 ||
      static_cast<size_t>(plan.kernel.shapeTableInput) >= plan.kernel.inputs.size()) {
    return false;
  }
  if (plan.kernel.inputs[static_cast<size_t>(plan.kernel.shapeTableInput)].type != DataType::INT32) {
    return false;
  }
  if (carriedMembers.size() != carriedDispatches.size() || carriedMembers.size() < 2) return false;
  bool allMap = true;
  for (const kernelspec::RowDispatch& member : carriedDispatches) {
    if (member.kind != kernelspec::RowProgramKind::MAP || !member.mapReadsShapeTableExtents) {
      allMap = false;
      break;
    }
  }
  const bool eligibleXwPlusBRange =
      !allMap && carriedDispatches.size() == 2 &&
      carriedDispatches[0].kind == kernelspec::RowProgramKind::MATMUL &&
      carriedDispatches[0].slot.opName == "xw_plus_b" &&
      carriedDispatches[0].matmulParts.empty() &&
      carriedDispatches[0].matmulAddressing.supported() &&
      carriedDispatches[0].matmulAddressing.batch == 1 &&
      carriedDispatches[0].slot.outputs.size() == 1 &&
      carriedDispatches[0].slot.outputs[0].shape.size() == 2 &&
      (carriedDispatches[1].kind == kernelspec::RowProgramKind::MAP ||
       carriedDispatches[1].kind == kernelspec::RowProgramKind::CAST);
  bool eligibleReduceRange = false;
  if (!allMap && !eligibleXwPlusBRange && stageIndex == 0 &&
      carriedDispatches.size() >= 2 && carriedDispatches.size() <= 4 &&
      carriedDispatches[0].kind == kernelspec::RowProgramKind::REDUCE) {
    const kernelspec::KernelStages rStages = kernelspec::dispatchStages(carriedDispatches[0], traits);
    int64_t liveRedGridX = 0, liveRedBlockSize = 0;
    eligibleReduceRange = planVulkanDynamicReduceRange(
        carriedDispatches, plan, rStages, carriedDispatches[0].slot.device, liveRedGridX, liveRedBlockSize);
  }
  if (!eligibleReduceRange && stage.rowExtents.empty()) return false;
  if (!allMap && !eligibleXwPlusBRange && !eligibleReduceRange) return false;

  std::vector<kernelspec::SlotDescriptor> candidateMembers = carriedMembers;
  if (allMap) {
    for (kernelspec::SlotDescriptor& member : candidateMembers) {
      for (kernelspec::SlotOperand& input : member.inputs) {
        if (!input.valuesKeyed && input.inputRole == ::sd::ops::InputRole::DATA) {
          canonicalizeRuntimeExtentOperand(input);
          input.values.clear();
        }
      }
      for (kernelspec::SlotOperand& output : member.outputs) {
        canonicalizeRuntimeExtentOperand(output);
      }
    }
  } else if (eligibleReduceRange) {
    const kernelspec::RowDispatch& r0 = carriedDispatches[0];
    const kernelspec::ReduceContract& rc = r0.reduceOutputs[0];
    const size_t xRank = candidateMembers[0].inputs[0].shape.size();
    if (xRank == 0 || candidateMembers[0].outputs.size() != 1) return false;
    std::vector<uint8_t> isReduced(xRank, 0);
    for (int ax : rc.axes) {
      if (ax < 0 || static_cast<size_t>(ax) >= xRank) return false;
      isReduced[static_cast<size_t>(ax)] = 1;
    }
    auto setDense = [](kernelspec::SlotOperand& op, std::vector<LongType> shape) {
      op.shape = std::move(shape);
      op.order = 'c';
      op.strides.assign(op.shape.size(), 1);
      LongType stride = 1;
      for (size_t d = op.shape.size(); d-- > 0;) {
        op.strides[d] = stride;
        stride *= op.shape[d] > 0 ? op.shape[d] : 1;
      }
    };
    setDense(candidateMembers[0].inputs[0], std::vector<LongType>(xRank, 2));
    if (!candidateMembers[0].inputs[0].valuesKeyed &&
        candidateMembers[0].inputs[0].inputRole == ::sd::ops::InputRole::DATA) {
      candidateMembers[0].inputs[0].values.clear();
    }
    std::vector<LongType> yShape;
    const size_t yRank = candidateMembers[0].outputs[0].shape.size();
    if (rc.keepDims && yRank == xRank) {
      yShape.resize(xRank);
      for (size_t a = 0; a < xRank; ++a) yShape[a] = isReduced[a] ? 1 : 2;
    } else if (rc.axes.size() == xRank && yRank == 1 && candidateMembers[0].outputs[0].shape[0] == 1) {
      yShape = {1};
    } else {
      yShape.assign(yRank, 2);
    }
    setDense(candidateMembers[0].outputs[0], yShape);
    for (size_t m = 1; m < candidateMembers.size(); ++m) {
      if (candidateMembers[m].outputs.size() != 1) return false;
      const LongType prevOutId = candidateMembers[m - 1].outputs[0].id;
      setDense(candidateMembers[m].outputs[0], yShape);
      for (kernelspec::SlotOperand& input : candidateMembers[m].inputs) {
        if (input.id == prevOutId) {
          setDense(input, yShape);
        } else if (input.elements() == 1) {
          // Keep scalar shape ([] or [1] or [1,1,...]) verbatim.
          setDense(input, input.shape);
        } else {
          const size_t eRank = input.shape.size();
          if (eRank > yRank) return false;
          const size_t lead = yRank - eRank;
          std::vector<LongType> eShape(eRank);
          for (size_t ea = 0; ea < eRank; ++ea) {
            eShape[ea] = (input.shape[ea] == 1) ? 1 : yShape[lead + ea];
          }
          setDense(input, std::move(eShape));
        }
        if (!input.valuesKeyed && input.inputRole == ::sd::ops::InputRole::DATA) {
          input.values.clear();
        }
      }
    }
  } else {
    const kernelspec::RowDispatch& mm = carriedDispatches[0];
    const kernelspec::KernelStages mmStages = kernelspec::dispatchStages(mm, traits);
    int64_t liveGemmGridX = 0, liveGemmBlockSize = 0;
    if (!planVulkanTiledGemmRange(carriedDispatches, plan, mmStages, mm.slot.device,
                                  liveGemmGridX, liveGemmBlockSize)) {
      return false;
    }
    const kernelspec::MatmulAddressing& a = mm.matmulAddressing;
    const int leftIdx = a.leftInput;
    const int rightIdx = a.rightInputs[0];
    if (leftIdx < 0 || static_cast<size_t>(leftIdx) >= candidateMembers[0].inputs.size() ||
        rightIdx < 0 || static_cast<size_t>(rightIdx) >= candidateMembers[0].inputs.size() ||
        a.left.size() != 2 || a.rights[0].size() != 2 || a.output.size() != 2) {
      return false;
    }
    int aM = -1, aK = -1, bK = -1, bN = -1, cM = -1, cN = -1;
    for (int i = 0; i < 2; ++i) {
      if (a.left[i].component == kernelspec::MatmulDim::M) aM = i;
      else if (a.left[i].component == kernelspec::MatmulDim::K) aK = i;
      if (a.rights[0][i].component == kernelspec::MatmulDim::K) bK = i;
      else if (a.rights[0][i].component == kernelspec::MatmulDim::N) bN = i;
      if (a.output[i].component == kernelspec::MatmulDim::M) cM = i;
      else if (a.output[i].component == kernelspec::MatmulDim::N) cN = i;
    }
    if (aM < 0 || aK < 0 || bK < 0 || bN < 0 || cM < 0 || cN < 0) return false;
    const bool narrowSubgroup =
        (mm.slot.device.subgroupSize > 0 && mm.slot.device.subgroupSize <= 16) ||
        (!mm.slot.device.subgroups && mm.slot.device.subgroupSize == 0);
    const bool wideOk =
        !narrowSubgroup && (mm.slot.device.maxWorkgroupSize == 0 || mm.slot.device.maxWorkgroupSize >= 256);
    LongType cMVal = 16, cKVal = 16, cNVal = 16;
    if (wideOk) {
      cKVal = (a.k >= 64) ? 64 : 32;
      if (a.m >= 32 && a.n >= 32 && ((a.m + 31) / 32) * ((a.n + 31) / 32) >= 96) {
        cMVal = 128;
        cNVal = 768;
        cKVal = 32;
      } else if (a.n >= 64 && ((a.m + 15) / 16) * ((a.n + 63) / 64) >= 96) {
        cMVal = 16;
        cNVal = 6144;
        cKVal = 32;
      } else if (a.n >= 32 && ((a.m + 15) / 16) * ((a.n + 31) / 32) >= 96) {
        cMVal = 16;
        cNVal = 3072;
        cKVal = 32;
      } else if (((a.m + 15) / 16) * ((a.n + 15) / 16) >= 96) {
        cMVal = 16;
        cNVal = 1536;
      } else if (a.n >= 16) {
        cMVal = 16;
        cNVal = 64;
      } else {
        cMVal = 16;
        cKVal = 16;
        cNVal = 8;
      }
    }
    auto setDense = [](kernelspec::SlotOperand& op, std::vector<LongType> shape) {
      op.shape = std::move(shape);
      op.order = 'c';
      op.strides.assign(op.shape.size(), 1);
      LongType stride = 1;
      for (size_t d = op.shape.size(); d-- > 0;) {
        op.strides[d] = stride;
        stride *= op.shape[d] > 0 ? op.shape[d] : 1;
      }
    };
    std::vector<LongType> xShape(2), wShape(2), yShape(2);
    xShape[aM] = cMVal;
    xShape[aK] = cKVal;
    wShape[bK] = cKVal;
    wShape[bN] = cNVal;
    yShape[cM] = cMVal;
    yShape[cN] = cNVal;
    setDense(candidateMembers[0].inputs[static_cast<size_t>(leftIdx)], std::move(xShape));
    setDense(candidateMembers[0].inputs[static_cast<size_t>(rightIdx)], std::move(wShape));
    setDense(candidateMembers[0].outputs[0], yShape);
    if (a.paramInputs.size() == 1) {
      const int biasIdx = a.paramInputs[0];
      if (biasIdx < 0 || static_cast<size_t>(biasIdx) >= candidateMembers[0].inputs.size()) return false;
      setDense(candidateMembers[0].inputs[static_cast<size_t>(biasIdx)], {cNVal});
    }
    for (kernelspec::SlotOperand& input : candidateMembers[0].inputs) {
      if (!input.valuesKeyed && input.inputRole == ::sd::ops::InputRole::DATA) {
        input.values.clear();
      }
    }
    // Canonicalize member 1 (epilogue) preserving internal-edge shape and broadcast-1 axes.
    if (candidateMembers[1].outputs.size() != 1 || candidateMembers[1].outputs[0].shape.size() != 2) return false;
    setDense(candidateMembers[1].outputs[0], yShape);
    const LongType mmOutId = candidateMembers[0].outputs[0].id;
    for (kernelspec::SlotOperand& input : candidateMembers[1].inputs) {
      if (input.id == mmOutId) {
        setDense(input, yShape);
      } else {
        const size_t er = input.shape.size();
        if (er > 2) return false;
        std::vector<LongType> eShape(er);
        if (er == 2) {
          eShape[cM] = (input.shape[cM] == 1) ? 1 : cMVal;
          eShape[cN] = (input.shape[cN] == 1) ? 1 : cNVal;
        } else if (er == 1) {
          eShape[0] = (input.shape[0] == 1) ? 1 : cNVal;
        }
        setDense(input, std::move(eShape));
      }
      if (!input.valuesKeyed && input.inputRole == ::sd::ops::InputRole::DATA) {
        input.values.clear();
      }
    }
  }

  std::string rangeCacheKey;
  rangeCacheKey.reserve(candidateMembers.size() * 256u + carriedOutputs.size() * 8u + 16u);
  for (size_t m = 0; m < candidateMembers.size(); ++m) {
    if (m > 0) rangeCacheKey.push_back('|');
    rangeCacheKey += vulkanEncodeSlotDescriptor(candidateMembers[m]);
  }
  rangeCacheKey += "#";
  for (LongType outId : carriedOutputs) {
    rangeCacheKey += std::to_string(static_cast<long long>(outId));
    rangeCacheKey.push_back(',');
  }
  const uint64_t currentOracleStamp = kernelspec::emissionOracleStamp();
  std::shared_ptr<CachedCanonicalRangeCandidate> cachedRange;
  {
    auto& cache = canonicalRangeCandidateCache();
    std::lock_guard<std::mutex> lock(cache.mutex);
    if (cache.oracleStamp != currentOracleStamp) {
      cache.entries.clear();
      cache.oracleStamp = currentOracleStamp;
    } else {
      auto it = cache.entries.find(rangeCacheKey);
      if (it != cache.entries.end()) cachedRange = it->second;
    }
  }
  if (!cachedRange) {
    auto fresh = std::make_shared<CachedCanonicalRangeCandidate>();
    fresh->dispatches.reserve(candidateMembers.size());
    bool allPrograms = true;
    for (size_t m = 0; m < candidateMembers.size(); ++m) {
      kernelspec::RowDispatch check = kernelspec::dispatchSlot(candidateMembers[m]);
      if (!check.hasProgram()) {
        allPrograms = false;
        break;
      }
      fresh->dispatches.push_back(std::move(check));
    }
    if (allPrograms) {
      fresh->plan = kernelspec::planDispatchRange(fresh->dispatches, carriedOutputs);
      if (fresh->plan.ok()) {
        fresh->stages = kernelspec::dispatchRangeStages(fresh->dispatches, fresh->plan, traits);
        fresh->valid = fresh->stages.ok();
      }
    }
    if (fresh->valid && eligibleXwPlusBRange) {
      const kernelspec::KernelStages checkMmStages = kernelspec::dispatchStages(fresh->dispatches[0], traits);
      int64_t checkGemmGridX = 0, checkGemmBlockSize = 0;
      fresh->tiledGemmRangeChecked = true;
      fresh->tiledGemmRangeOk = planVulkanTiledGemmRange(
          fresh->dispatches, fresh->plan, checkMmStages, fresh->dispatches[0].slot.device,
          checkGemmGridX, checkGemmBlockSize);
    }
    if (fresh->valid && eligibleReduceRange) {
      const kernelspec::KernelStages checkRStages = kernelspec::dispatchStages(fresh->dispatches[0], traits);
      int64_t checkRedGridX = 0, checkRedBlockSize = 0;
      fresh->reduceRangeChecked = true;
      fresh->reduceRangeOk = planVulkanDynamicReduceRange(
          fresh->dispatches, fresh->plan, checkRStages, fresh->dispatches[0].slot.device,
          checkRedGridX, checkRedBlockSize);
    }
    cachedRange = fresh;
    auto& cache = canonicalRangeCandidateCache();
    std::lock_guard<std::mutex> lock(cache.mutex);
    if (cache.oracleStamp == currentOracleStamp) {
      if (cache.entries.size() >= kMaxCanonicalRangeCandidateCacheEntries) cache.entries.clear();
      cache.entries.emplace(std::move(rangeCacheKey), cachedRange);
    }
  }
  if (!cachedRange->valid || cachedRange->dispatches.size() != carriedDispatches.size()) return false;
  const auto& checkDispatches = cachedRange->dispatches;
  for (size_t m = 0; m < checkDispatches.size(); ++m) {
    const kernelspec::RowDispatch& check = checkDispatches[m];
    if (!check.hasProgram() || check.kind != carriedDispatches[m].kind ||
        check.compute != carriedDispatches[m].compute || check.storage != carriedDispatches[m].storage ||
        check.mapReadsShapeTableExtents != carriedDispatches[m].mapReadsShapeTableExtents ||
        check.runtimeState.size() != carriedDispatches[m].runtimeState.size()) {
      return false;
    }
    if (carriedDispatches[m].kind == kernelspec::RowProgramKind::MAP &&
        carriedDispatches[m].mapReadsShapeTableExtents) {
      if (!check.map.admitted() ||
          check.map.invocation.spec != carriedDispatches[m].map.invocation.spec ||
          check.map.invocation.scalars != carriedDispatches[m].map.invocation.scalars) {
        return false;
      }
    }
    for (size_t r = 0; r < check.runtimeState.size(); ++r) {
      if (check.runtimeState[r].type != carriedDispatches[m].runtimeState[r].type ||
          check.runtimeState[r].shape != carriedDispatches[m].runtimeState[r].shape) {
        return false;
      }
    }
  }
  const kernelspec::DispatchRangePlan& checkPlan = cachedRange->plan;
  if (!checkPlan.ok() || checkPlan.kernel.inputs.size() != plan.kernel.inputs.size() ||
      checkPlan.kernel.outputs.size() != plan.kernel.outputs.size() ||
      checkPlan.kernel.shapeTableInput != plan.kernel.shapeTableInput) {
    return false;
  }
  if (checkPlan.kernel.shapeTableInput < 0 ||
      checkPlan.kernel.inputs[static_cast<size_t>(checkPlan.kernel.shapeTableInput)].type != DataType::INT32 ||
      checkPlan.kernel.inputs[static_cast<size_t>(checkPlan.kernel.shapeTableInput)].shape !=
          plan.kernel.inputs[static_cast<size_t>(plan.kernel.shapeTableInput)].shape) {
    return false;
  }
  const kernelspec::KernelStages& checkStages = cachedRange->stages;
  if (!checkStages.ok() || checkStages.stages.size() != stages.stages.size()) return false;
  const kernelspec::KernelStage& checkStage = checkStages.stages[stageIndex];
  if (checkStage.lanes != stage.lanes || !checkStage.scratch.empty() ||
      !sameRowExtents(checkStage.rowExtents, stage.rowExtents)) {
    return false;
  }
  if (eligibleXwPlusBRange) {
    if (cachedRange->tiledGemmRangeChecked) {
      if (!cachedRange->tiledGemmRangeOk) return false;
    } else {
      const kernelspec::KernelStages checkMmStages = kernelspec::dispatchStages(checkDispatches[0], traits);
      int64_t checkGemmGridX = 0, checkGemmBlockSize = 0;
      if (!planVulkanTiledGemmRange(checkDispatches, checkPlan, checkMmStages, checkDispatches[0].slot.device,
                                    checkGemmGridX, checkGemmBlockSize)) {
        return false;
      }
    }
  }
  if (eligibleReduceRange) {
    if (checkDispatches[0].reduceOutputs.size() != 1 || !checkDispatches[0].reduceOutputs[0].supported() ||
        checkDispatches[0].reduceOutputs[0].axes != carriedDispatches[0].reduceOutputs[0].axes ||
        checkDispatches[0].reduceOutputs[0].keepDims != carriedDispatches[0].reduceOutputs[0].keepDims ||
        checkDispatches[0].row == nullptr || carriedDispatches[0].row == nullptr ||
        checkDispatches[0].row->name != carriedDispatches[0].row->name) {
      return false;
    }
    if (cachedRange->reduceRangeChecked) {
      if (!cachedRange->reduceRangeOk) return false;
    } else {
      const kernelspec::KernelStages checkRStages = kernelspec::dispatchStages(checkDispatches[0], traits);
      int64_t checkRedGridX = 0, checkRedBlockSize = 0;
      if (!planVulkanDynamicReduceRange(checkDispatches, checkPlan, checkRStages, checkDispatches[0].slot.device,
                                        checkRedGridX, checkRedBlockSize)) {
        return false;
      }
    }
  }

  outTypes = types;
  for (size_t a = 0; a < outTypes.size() && a < canonicalizableArg.size(); ++a) {
    if (canonicalizableArg[a] == 0) continue;
    const size_t xPos = outTypes[a].find('x');
    if (xPos != std::string::npos) {
      outTypes[a] = "2" + outTypes[a].substr(xPos);
    }
  }
  outMembers = std::move(candidateMembers);
  return true;
}

}  // namespace

bool VulkanSegmentRecorder::recordCarrierStageDispatch(
    const std::string& label, const std::string& pipelineKey,
    const std::string& mlir, uint32_t groupX, uint32_t groupY,
    const std::vector<OperandBinding*>& operands, uint32_t groupZ,
    VulkanResolvedPipeline* successfulPipeline) {
  if (mlir.empty()) {
    lastRecordFailureReason_ = label + ": MLIR emission failed";
    return false;
  }

  if (handle_->getPipelineCache() == nullptr) {
    lastRecordFailureReason_ = "null pipeline cache on replay handle";
    return false;
  }
  // Descriptors while they fit; physical buffer addresses when the operands
  // exceed the device's per-dispatch storage-buffer limit or one operand
  // exceeds its storage-buffer range (or when addressing is preferred).
  bool addresses = bufferAddressPreference();
  if (const VulkanDeviceCaps* caps = handle_->getDeviceCaps()) {
    const uint32_t limit = vulkanMaxStorageBuffersPerDispatch(*caps);
    addresses = addresses || (limit != 0 && operands.size() > limit);
    for (const OperandBinding* operand : operands) {
      if (operand != nullptr && caps->maxStorageBufferRange != 0 && operand->bytes > caps->maxStorageBufferRange)
        addresses = true;
    }
  }
  std::string effectiveMlirStorage;
  const std::string& effectiveMlir = addresses ? (effectiveMlirStorage = VulkanPipelineCache::withBufferAddresses(mlir)) : mlir;
  if (effectiveMlir.empty()) { lastRecordFailureReason_ = label + ": invalid buffer-address module"; return false; }
  // Resolved and pinned by the handle for as long as its recorded command
  // buffer can replay this dispatch (residency LRU never evicts it). The
  // carrier takes no push constants.
  VulkanResolvedPipeline resolved;
  if (!handle_->acquirePipeline(pipelineKey, effectiveMlir, compilationPolicy_,
                                0u, resolved)) {
    const std::string& cause = VulkanPipelineCache::lastCompileFailureReason();
    lastRecordFailureReason_ =
        label + ": pipeline compilation failed: " +
        (cause.empty() ? std::string("no diagnostic") : cause);
    return false;
  }

  VkPipeline pipeline = resolved.pipeline;
  VkPipelineLayout pipelineLayout = resolved.layout;
  VkDescriptorSetLayout descSetLayout = resolved.descSetLayout;
  const std::vector<uint32_t>& descriptorBindings = resolved.descriptorBindings;
  if (pipelineLayout == VK_NULL_HANDLE || descSetLayout == VK_NULL_HANDLE ||
      descriptorBindings.empty()) {
    lastRecordFailureReason_ = label + ": invalid compiled descriptor ABI";
    return false;
  }

  for (OperandBinding* binding : operands) {
    if (binding == nullptr) {
      lastRecordFailureReason_ = label + ": null operand binding";
      return false;
    }
  }

  std::vector<OperandBinding*> capturedOperands;
  capturedOperands.reserve(descriptorBindings.size());
  for (uint32_t binding : descriptorBindings) {
    if (binding >= operands.size()) {
      lastRecordFailureReason_ =
          label + ": descriptor binding " + std::to_string(binding) +
          " outside function signature (signatureOperands=" +
          std::to_string(operands.size()) + ")";
      return false;
    }
    capturedOperands.push_back(operands[binding]);
  }

  // A caller may declare writes in carrier-signature order. Outlining can
  // remove unused arguments, so project the declaration through the same
  // descriptor map as the bindings, rather than conservatively treating
  // read-only inputs (including runtime-state words) as writes.
  const auto* signatureWrites = declaredDispatchWrites_;
  const auto* signatureReads = tlsDeclaredDispatchReads_;
  const auto* signatureRanges = declaredDispatchRanges_;
  std::vector<uint8_t> capturedWrites;
  std::vector<uint8_t> capturedReads;
  std::vector<std::pair<VkDeviceSize, VkDeviceSize>> capturedRanges;
  if (signatureWrites != nullptr) {
    if (signatureWrites->size() != operands.size()) {
      lastRecordFailureReason_ = label + ": write declaration does not match the carrier signature";
      return false;
    }
    for (uint32_t binding : descriptorBindings) capturedWrites.push_back((*signatureWrites)[binding]);
    declaredDispatchWrites_ = &capturedWrites;
  }
  if (signatureReads != nullptr && signatureReads->size() == operands.size()) {
    for (uint32_t binding : descriptorBindings) capturedReads.push_back((*signatureReads)[binding]);
    tlsDeclaredDispatchReads_ = &capturedReads;
  }
  if (signatureRanges != nullptr && signatureRanges->size() == operands.size()) {
    for (uint32_t binding : descriptorBindings) capturedRanges.push_back((*signatureRanges)[binding]);
    declaredDispatchRanges_ = &capturedRanges;
  }
  if (handle_ != nullptr && DSP_DIAG_ENABLED(TIMING) && tlsPrepackCaptureTarget_ == nullptr) {
    const std::string lbl = tlsVulkanProfileLabelOverride_.empty() ? pipelineKey
                                                                   : tlsVulkanProfileLabelOverride_;
    if (tlsVulkanWavefront.recorder == this) {
      tlsVulkanWavefront.pendingLabel = lbl;
      tlsVulkanWavefront.hasPendingLabel = true;
    } else {
      handle_->setNextDispatchLabel(lbl);
    }
  }
  tlsVulkanProfileLabelOverride_.clear();
  const bool recorded = recordDispatch(pipeline, pipelineLayout, descSetLayout, descriptorBindings,
                                      capturedOperands, groupX, groupY, groupZ, resolved.bufferAddresses);
  declaredDispatchWrites_ = signatureWrites;
  tlsDeclaredDispatchReads_ = signatureReads;
  declaredDispatchRanges_ = signatureRanges;
  if (!recorded) {
    const std::string cause = lastRecordFailureReason_;
    lastRecordFailureReason_ = label + ": recordDispatch failed: " + cause;
    return false;
  }
  if (successfulPipeline != nullptr) *successfulPipeline = std::move(resolved);
  return true;
}

extern bool vulkanIsEagerCaptureHint();

int VulkanSegmentRecorder::allocateStagedBuffer(std::vector<uint8_t> bytes) {
  if (handle_ == nullptr) {
    lastRecordFailureReason_ = "no replay handle";
    return -1;
  }
  if (bytes.empty()) {
    lastRecordFailureReason_ = "zero-byte staged buffer requested";
    return -1;
  }
  const VkDeviceSize size = static_cast<VkDeviceSize>(bytes.size());
  // Wave 126: Suballocated 64 KiB eager staged arena. In single-use eager capture
  // batches, pack small immutable payloads (SHAPE_TABLE, BOUND_WORDS, offsetTable,
  // stftParams, bufferAddresses) into a single 64 KiB slab uploaded ONCE in
  // prepareReplayInputs() (1 memcpy on UMA / 1 vkCmdUpdateBuffer + 1 barrier on
  // discrete GPUs), eliminating per-op VulkanMemoryPool::allocate/queryRecord/
  // freeImmediate, per-op TRANSFER->COMPUTE pipeline barriers, and per-op
  // wavefront queue flushes.
  constexpr VkDeviceSize kEagerArenaSlabBytes = 65536u;
  constexpr VkDeviceSize kEagerArenaMaxSliceBytes = 16384u;
  if (vulkanIsEagerCaptureHint() && tlsAllowEagerStagedArena &&
      size <= kEagerArenaMaxSliceBytes &&
      handle_->getState() == ReplayState::CAPTURING &&
      handle_->getCommandBuffer() != VK_NULL_HANDLE) {
    const auto* caps = handle_->getDeviceCaps();
    const VkDeviceSize align =
        (caps != nullptr && caps->minStorageBufferOffsetAlignment > 0u)
            ? std::max<VkDeviceSize>(4u, caps->minStorageBufferOffsetAlignment)
            : 256u;
    const VkDeviceSize paddedSize = (size + 3u) & ~static_cast<VkDeviceSize>(3u);
    const VkDeviceSize step = ((paddedSize + align - 1u) / align) * align;
    if (step <= kEagerArenaSlabBytes) {
      if (tlsRecorderFastState.recorder != this ||
          tlsRecorderFastState.indexedBindings > bindings_.size() ||
          (tlsRecorderFastState.indexedBindings > 0 &&
           bindings_[0].dataBuffer != tlsRecorderFastState.firstBindingBuffer)) {
        resetRecorderFastState(this);
      }
      const bool hasValidSlab =
          tlsRecorderFastState.eagerArenaOwnerIndex < stagedBuffers_.size() &&
          tlsRecorderFastState.eagerArenaBuffer != VK_NULL_HANDLE &&
          stagedBuffers_[tlsRecorderFastState.eagerArenaOwnerIndex].operand.buffer ==
              tlsRecorderFastState.eagerArenaBuffer &&
          stagedBuffers_[tlsRecorderFastState.eagerArenaOwnerIndex].operand.generation ==
              tlsRecorderFastState.eagerArenaGeneration &&
          stagedBuffers_[tlsRecorderFastState.eagerArenaOwnerIndex].operand.ownsAllocation &&
          stagedBuffers_[tlsRecorderFastState.eagerArenaOwnerIndex].operand.specialToken != nullptr &&
          tlsRecorderFastState.eagerArenaCursor + step <= tlsRecorderFastState.eagerArenaCapacity;
      if (!hasValidSlab) {
        VulkanMemoryPool& pool = VulkanMemoryPool::getInstance();
        void* slabToken = nullptr;
        try {
          slabToken = pool.allocate(handle_->getDeviceId(), kEagerArenaSlabBytes);
        } catch (const std::exception& error) {
          safeSetErrorContext(1, error.what());
          lastRecordFailureReason_ = std::string("staged arena allocation failed: ") + error.what();
          return -1;
        }
        VulkanAllocRecord slabRecord;
        if (slabToken == nullptr || !pool.queryRecord(slabToken, slabRecord) ||
            slabRecord.buffer == VK_NULL_HANDLE ||
            slabRecord.logicalDevice != handle_->getDevice() ||
            slabRecord.deviceId != handle_->getDeviceId() ||
            slabRecord.logicalSize < kEagerArenaSlabBytes) {
          if (slabToken != nullptr) pool.freeImmediate(slabToken);
          lastRecordFailureReason_ =
              "staged arena is incompatible with replay device " + std::to_string(handle_->getDeviceId());
          return -1;
        }
        stagedBuffers_.emplace_back();
        StagedBuffer& owner = stagedBuffers_.back();
        owner.operand.specialToken = slabToken;
        owner.operand.generation = slabRecord.generation;
        owner.operand.buffer = slabRecord.buffer;
        owner.operand.bytes = kEagerArenaSlabBytes;
        owner.operand.exactLenBytes = kEagerArenaSlabBytes;
        owner.operand.ownsAllocation = true;
        owner.operand.readBeforeWrite = true;
        owner.operand.writtenBySegment = false;
        owner.bytes.reserve(static_cast<size_t>(kEagerArenaSlabBytes));
        owner.uploaded = false;
        owner.dirty = true;
        tlsRecorderFastState.eagerArenaOwnerIndex = stagedBuffers_.size() - 1u;
        tlsRecorderFastState.eagerArenaBuffer = slabRecord.buffer;
        tlsRecorderFastState.eagerArenaGeneration = slabRecord.generation;
        tlsRecorderFastState.eagerArenaCapacity = kEagerArenaSlabBytes;
        tlsRecorderFastState.eagerArenaCursor = 0u;
      }
      const size_t ownerIdx = tlsRecorderFastState.eagerArenaOwnerIndex;
      const VkDeviceSize sliceOffset = tlsRecorderFastState.eagerArenaCursor;
      StagedBuffer& owner = stagedBuffers_[ownerIdx];
      owner.bytes.resize(static_cast<size_t>(sliceOffset + step), 0u);
      std::memcpy(owner.bytes.data() + sliceOffset, bytes.data(), bytes.size());
      owner.dirty = true;
      tlsRecorderFastState.eagerArenaCursor = sliceOffset + step;

      stagedBuffers_.emplace_back();
      StagedBuffer& slice = stagedBuffers_.back();
      slice.operand.dataBuffer = nullptr;
      slice.operand.specialToken = nullptr;
      slice.operand.ownsAllocation = false;
      slice.operand.buffer = tlsRecorderFastState.eagerArenaBuffer;
      slice.operand.generation = tlsRecorderFastState.eagerArenaGeneration;
      slice.operand.bytes = paddedSize;
      slice.operand.exactLenBytes = sliceOffset;
      slice.operand.readBeforeWrite = true;
      slice.operand.writtenBySegment = false;
      slice.uploadedGeneration = tlsRecorderFastState.eagerArenaGeneration;
      slice.uploaded = true;
      slice.dirty = false;
      return static_cast<int>(stagedBuffers_.size() - 1u);
    }
  }
  VulkanMemoryPool& pool = VulkanMemoryPool::getInstance();
  void* token = nullptr;
  try {
    token = pool.allocate(handle_->getDeviceId(), size);
  } catch (const std::exception& error) {
    safeSetErrorContext(1, error.what());
    lastRecordFailureReason_ = std::string("staged buffer allocation failed: ") + error.what();
    return -1;
  }
  VulkanAllocRecord record;
  if (token == nullptr || !pool.queryRecord(token, record) || record.buffer == VK_NULL_HANDLE ||
      record.logicalDevice != handle_->getDevice() || record.deviceId != handle_->getDeviceId() ||
      record.logicalSize < size) {
    if (token != nullptr) pool.freeImmediate(token);
    lastRecordFailureReason_ =
        "staged buffer is incompatible with replay device " + std::to_string(handle_->getDeviceId());
    return -1;
  }
  stagedBuffers_.emplace_back();
  StagedBuffer& staged = stagedBuffers_.back();
  staged.operand.specialToken = token;
  staged.operand.generation = record.generation;
  staged.operand.buffer = record.buffer;
  staged.operand.bytes = size;
  staged.operand.exactLenBytes = size;
  // Read by the recorded dispatches, never written by them; for reusable DSP
  // segments the host stages bytes before every replay (prepareReplayInputs).
  // For single-use eager recordings, stage inline right now: direct memcpy on
  // UMA (Pi 4B V3D) or vkCmdUpdateBuffer inside the active compute command
  // buffer on discrete GPUs (eliminating 2 extra copyHostToDeviceAsync submits
  // per eager op for offsetTable + shapeTable).
  staged.operand.readBeforeWrite = true;
  staged.operand.writtenBySegment = false;
  staged.bytes = std::move(bytes);
  if (vulkanIsEagerCaptureHint()) {
    // Prefer GPU-side vkCmdUpdateBuffer + TRANSFER_WRITE->SHADER_READ barrier
    // for small 4-byte-aligned staged payloads (TOKEN_PARAMS, STEP_SEED,
    // BOUND_WORDS, SHAPE_TABLE, offsetTable) on BOTH UMA and discrete devices.
    // Recording inline into the active compute command buffer adds zero submits
    // and zero staging allocations, and avoids ARM Mali Android UMA coherency /
    // recycled-buffer L2-cache hazards with raw CPU memcpy into mapped memory.
    if (size <= 65536u && (size & 3u) == 0u &&
        handle_->getState() == ReplayState::CAPTURING &&
        handle_->getCommandBuffer() != VK_NULL_HANDLE) {
      if (tlsVulkanWavefront.recorder == this) flushTlsVulkanWavefrontQueue();
      VkCommandBuffer cmd = handle_->getCommandBuffer();
      vkCmdUpdateBuffer(cmd, record.buffer, 0, size, staged.bytes.data());
      VkBufferMemoryBarrier barrier = {};
      barrier.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
      barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
      barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
      barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
      barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
      barrier.buffer = record.buffer;
      barrier.offset = 0;
      barrier.size = size;
      vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                           0, 0, nullptr, 1, &barrier, 0, nullptr);
      staged.uploadedBytes = staged.bytes;
      staged.uploadedGeneration = record.generation;
      staged.uploaded = true;
      staged.dirty = false;
    } else if (record.hostVisible && record.mappedPtr != nullptr &&
               (record.memoryPropertyFlags & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) != 0 &&
               pool.isHostAddressable(token)) {
      std::memcpy(token, staged.bytes.data(), static_cast<size_t>(size));
      staged.uploadedBytes = staged.bytes;
      staged.uploadedGeneration = record.generation;
      staged.uploaded = true;
      staged.dirty = false;
    }
  }
  return static_cast<int>(stagedBuffers_.size() - 1);
}

bool VulkanSegmentRecorder::allOutputsEmpty(NDArray** outputs, int numOut) {
  if (outputs == nullptr || numOut <= 0) return false;
  for (int o = 0; o < numOut; ++o) {
    if (outputs[o] == nullptr || outputs[o]->lengthOf() != 0) return false;
  }
  return true;
}

// ─────────────────────────────────────────────────────────────────────────────
//  recordDispatch — allocate descriptor set, write buffers, cmd dispatch
// ─────────────────────────────────────────────────────────────────────────────

bool VulkanSegmentRecorder::recordDispatch(
    VkPipeline pipeline,
    VkPipelineLayout pipelineLayout,
    VkDescriptorSetLayout descSetLayout,
    const std::vector<uint32_t>& descriptorBindings,
    const std::vector<OperandBinding*>& operands,
    uint32_t groupCountX,
    uint32_t groupCountY,
    uint32_t groupCountZ,
    bool bufferAddresses) {
  if (descriptorBindings.size() != operands.size() ||
      operands.size() > std::numeric_limits<uint32_t>::max()) {
    lastRecordFailureReason_ =
        "descriptor ABI/operand mismatch (bindings=" +
        std::to_string(descriptorBindings.size()) +
        " operands=" + std::to_string(operands.size()) + ")";
    return false;
  }

  VkDevice dev = handle_->getDevice();

  std::vector<OperandBinding*> addressOperands;
  std::vector<uint32_t> addressBindings{0u};
  if (bufferAddresses) {
    auto* context = VulkanDeviceContext::getContext(handle_->getDeviceId());
    if (context == nullptr || !context->caps().bufferDeviceAddress ||
        operands.size() > std::numeric_limits<size_t>::max() / (2 * sizeof(uint32_t))) {
      lastRecordFailureReason_ = "buffer-address binding is unavailable or too large";
      return false;
    }
    const VkDeviceSize tableBytes = operands.size() * 2 * sizeof(uint32_t);
    if (context->caps().maxStorageBufferRange != 0 && tableBytes > context->caps().maxStorageBufferRange) {
      lastRecordFailureReason_ = "buffer-address table itself exceeds the storage-buffer range";
      return false;
    }
    // One (lo, hi) 32-bit word pair per operand, little-endian.
    std::vector<uint8_t> table(static_cast<size_t>(tableBytes));
    for (size_t i = 0; i < operands.size(); ++i) {
      const VkDeviceAddress baseAddress = operands[i] != nullptr ? context->bufferAddress(operands[i]->buffer) : 0;
      if (baseAddress == 0) { lastRecordFailureReason_ = "operand has no bound GPU buffer address"; return false; }
      const VkDeviceAddress address = baseAddress + operandSliceByteOffset(operands[i]);
      const uint32_t words[2] = {static_cast<uint32_t>(address), static_cast<uint32_t>(address >> 32)};
      std::memcpy(table.data() + i * sizeof(words), words, sizeof(words));
    }
    const int index = allocateStagedBuffer(std::move(table));
    if (index < 0) return false;
    addressOperands.push_back(&stagedBuffers_[static_cast<size_t>(index)].operand);
  }
  const auto& deviceOperands = bufferAddresses ? addressOperands : operands;
  const auto& deviceBindings = bufferAddresses ? addressBindings : descriptorBindings;
  for (auto* operand : deviceOperands) {
    const auto* caps = handle_->getDeviceCaps();
    if (operand == nullptr || operand->buffer == VK_NULL_HANDLE || operand->bytes == 0 ||
        (caps != nullptr && caps->maxStorageBufferRange != 0 && operand->bytes > caps->maxStorageBufferRange)) {
      lastRecordFailureReason_ = "invalid or oversized logical storage-buffer descriptor";
      return false;
    }
  }

  // In single-use eager capture batches, every op binds unique input/output
  // buffers, so descriptorSetCache_ lookup/insert always misses and churns heap
  // allocations; allocate and update directly with stack arrays when <= 16 bindings.
  VkDescriptorSet ds = VK_NULL_HANDLE;
  const bool useDescriptorCache = !vulkanIsEagerCaptureHint();
  DescriptorSetCacheKey cacheKey;
  if (useDescriptorCache) {
    cacheKey.layout = descSetLayout;
    cacheKey.parts.resize(deviceOperands.size());
    for (size_t i = 0; i < deviceOperands.size(); ++i) {
      const VkDeviceSize paddedRange =
          (deviceOperands[i]->bytes + 3u) & ~static_cast<VkDeviceSize>(3u);
      cacheKey.parts[i] = DescriptorBindingPart{
          deviceBindings[i], deviceOperands[i]->buffer, deviceOperands[i]->generation,
          operandSliceByteOffset(deviceOperands[i]), paddedRange};
    }
    auto cacheIt = descriptorSetCache_.find(cacheKey);
    if (cacheIt != descriptorSetCache_.end()) {
      ds = cacheIt->second;
      ++descriptorCacheHits_;
    }
  }
  if (ds == VK_NULL_HANDLE) {
    ++descriptorCacheMisses_;
    ds = allocateDescriptorSetFromChunks(dev, descSetLayout, static_cast<uint32_t>(deviceOperands.size()));
    if (ds == VK_NULL_HANDLE) {
      return false;
    }

    if (!deviceOperands.empty()) {
      constexpr size_t kStackDescriptorBindings = 16u;
      VkDescriptorBufferInfo stackInfos[kStackDescriptorBindings];
      VkWriteDescriptorSet stackWrites[kStackDescriptorBindings];
      std::vector<VkDescriptorBufferInfo> heapInfos;
      std::vector<VkWriteDescriptorSet> heapWrites;
      VkDescriptorBufferInfo* bufInfos = stackInfos;
      VkWriteDescriptorSet* writes = stackWrites;
      if (deviceOperands.size() > kStackDescriptorBindings) {
        heapInfos.resize(deviceOperands.size());
        heapWrites.resize(deviceOperands.size());
        bufInfos = heapInfos.data();
        writes = heapWrites.data();
      }
      for (size_t i = 0; i < deviceOperands.size(); ++i) {
        const VkDeviceSize paddedRange =
            (deviceOperands[i]->bytes + 3u) & ~static_cast<VkDeviceSize>(3u);
        bufInfos[i].buffer = deviceOperands[i]->buffer;
        bufInfos[i].offset = operandSliceByteOffset(deviceOperands[i]);
        bufInfos[i].range = paddedRange;

        writes[i] = {};
        writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[i].dstSet = ds;
        writes[i].dstBinding = deviceBindings[i];
        writes[i].dstArrayElement = 0;
        writes[i].descriptorCount = 1;
        writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        writes[i].pBufferInfo = &bufInfos[i];
      }
      vkUpdateDescriptorSets(dev, static_cast<uint32_t>(deviceOperands.size()),
                             writes, 0, nullptr);
    }

    if (useDescriptorCache && descriptorSetCache_.size() < kMaxCachedDescriptorSets) {
      descriptorSetCache_.emplace(std::move(cacheKey), ds);
    }
  }

  // Wave 103: When capturing an out-of-band persistent weight pre-pack dispatch, record its
  // compiled pipeline + descriptor set without emitting into the main segment command buffer.
  if (tlsPrepackCaptureTarget_ != nullptr) {
    tlsPrepackCaptureTarget_->pipeline = pipeline;
    tlsPrepackCaptureTarget_->pipelineLayout = pipelineLayout;
    tlsPrepackCaptureTarget_->descriptorSet = ds;
    tlsPrepackCaptureTarget_->groupCountX = groupCountX;
    tlsPrepackCaptureTarget_->groupCountY = groupCountY;
    tlsPrepackCaptureTarget_->groupCountZ = groupCountZ;
    return true;
  }

  // Dependency-aware byte-range ordering against earlier dispatches in this
  // command buffer (the explicit form of CUDA's in-order stream semantics).
  auto recordOrDefer = [&](const std::vector<OperandBinding*>& trackedOperands) {
    if (tlsVulkanWavefront.recorder == this) {
      tlsVulkanWavefront.handle = handle_;
      tlsVulkanWavefront.tracker = &hazardTracker_;
      tlsVulkanWavefront.hazardEpoch = &hazardEpoch_;
      DeferredVulkanDispatch d;
      d.pipeline = pipeline;
      d.pipelineLayout = pipelineLayout;
      d.descriptorSet = ds;
      d.groupCountX = groupCountX;
      d.groupCountY = groupCountY;
      d.groupCountZ = groupCountZ;
      extractOperandsHazardRanges(trackedOperands, declaredDispatchWrites_, tlsDeclaredDispatchReads_,
                                  declaredDispatchRanges_, d.reads, d.writes);
      if (tlsVulkanWavefront.hasPendingLabel) {
        d.profileLabel = std::move(tlsVulkanWavefront.pendingLabel);
        d.hasProfileLabel = true;
        tlsVulkanWavefront.pendingLabel.clear();
        tlsVulkanWavefront.hasPendingLabel = false;
      }
      tlsVulkanWavefront.queue.push_back(std::move(d));
      if (tlsVulkanWavefront.queue.size() >= kMaxVulkanWavefrontWindow) {
        flushTlsVulkanWavefrontQueue();
      }
      return;
    }
    recordHazardBarriers(trackedOperands);
    handle_->recordDispatch(pipeline, pipelineLayout, ds, groupCountX, groupCountY, groupCountZ, nullptr, 0u);
  };

  if (bufferAddresses) {
    auto tracked = operands;
    tracked.push_back(addressOperands.front());
    auto* savedWrites = declaredDispatchWrites_;
    auto* savedReads = tlsDeclaredDispatchReads_;
    auto* savedRanges = declaredDispatchRanges_;
    std::vector<uint8_t> writes;
    if (savedWrites != nullptr && savedWrites->size() == operands.size()) writes = *savedWrites;
    else writes.assign(operands.size(), 1u);
    writes.push_back(0u);  // The address table is read-only.
    std::vector<uint8_t> readsMask;
    if (savedReads != nullptr && savedReads->size() == operands.size()) {
      readsMask = *savedReads;
      readsMask.push_back(1u);  // The address table is read.
      tlsDeclaredDispatchReads_ = &readsMask;
    }
    std::vector<std::pair<VkDeviceSize, VkDeviceSize>> ranges;
    if (savedRanges != nullptr && savedRanges->size() == operands.size()) {
      ranges = *savedRanges;
      ranges.emplace_back(0u, addressOperands.front()->bytes);
      declaredDispatchRanges_ = &ranges;
    }
    declaredDispatchWrites_ = &writes;
    recordOrDefer(tracked);
    declaredDispatchWrites_ = savedWrites;
    tlsDeclaredDispatchReads_ = savedReads;
    declaredDispatchRanges_ = savedRanges;
  } else {
    recordOrDefer(operands);
  }

  // No unconditional barrier here: the next dispatch emits exactly the
  // dependency its operands need (recordHazardBarriers), and endCapture's
  // trailing barrier publishes this buffer's writes to later queue work.
  return true;
}

VkDescriptorSet VulkanSegmentRecorder::allocateDescriptorSetFromChunks(
    VkDevice dev, VkDescriptorSetLayout descSetLayout, uint32_t descriptorCount) {
  // Empty shader interfaces require a pool with poolSizeCount == 0 (Vulkan
  // forbids descriptorCount == 0 in VkDescriptorPoolSize); handle them via a
  // tiny dedicated pool when no chunk can serve a 0-descriptor allocation, or
  // allocate from the active chunk pool when it has room.
  if (descriptorCount == 0u) {
    VkDescriptorPoolCreateInfo poolInfo = {};
    poolInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    poolInfo.maxSets = 1u;
    poolInfo.poolSizeCount = 0u;
    poolInfo.pPoolSizes = nullptr;
    VkDescriptorPool emptyPool = VK_NULL_HANDLE;
    const VkResult poolResult = vkCreateDescriptorPool(dev, &poolInfo, nullptr, &emptyPool);
    if (poolResult != VK_SUCCESS) {
      lastRecordFailureReason_ = "vkCreateDescriptorPool failed (result=" +
                                 std::to_string(static_cast<int>(poolResult)) + ")";
      return VK_NULL_HANDLE;
    }
    VkDescriptorSetAllocateInfo dsAllocInfo = {};
    dsAllocInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    dsAllocInfo.descriptorPool = emptyPool;
    dsAllocInfo.descriptorSetCount = 1u;
    dsAllocInfo.pSetLayouts = &descSetLayout;
    VkDescriptorSet ds = VK_NULL_HANDLE;
    const VkResult setResult = vkAllocateDescriptorSets(dev, &dsAllocInfo, &ds);
    if (setResult != VK_SUCCESS) {
      lastRecordFailureReason_ = "vkAllocateDescriptorSets failed (result=" +
                                 std::to_string(static_cast<int>(setResult)) + ")";
      vkDestroyDescriptorPool(dev, emptyPool, nullptr);
      return VK_NULL_HANDLE;
    }
    descriptorPools_.push_back(emptyPool);
    return ds;
  }

  if (activeDescriptorPool_ == VK_NULL_HANDLE ||
      activeDescriptorPoolSetsRemaining_ == 0u ||
      activeDescriptorPoolDescriptorsRemaining_ < descriptorCount) {
    const uint32_t chunkSets = kDescriptorPoolChunkSets;
    const uint32_t chunkDescriptors =
        (descriptorCount > kDescriptorPoolChunkDescriptors) ? descriptorCount : kDescriptorPoolChunkDescriptors;
    const bool standardChunk = (chunkDescriptors == kDescriptorPoolChunkDescriptors);

    VkDescriptorPool newPool = standardChunk ? popRecycledDescriptorPool(dev) : VK_NULL_HANDLE;
    if (newPool == VK_NULL_HANDLE) {
      VkDescriptorPoolSize poolSize = {};
      poolSize.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
      poolSize.descriptorCount = chunkDescriptors;

      VkDescriptorPoolCreateInfo poolInfo = {};
      poolInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
      poolInfo.maxSets = chunkSets;
      poolInfo.poolSizeCount = 1u;
      poolInfo.pPoolSizes = &poolSize;

      const VkResult poolResult = vkCreateDescriptorPool(dev, &poolInfo, nullptr, &newPool);
      if (poolResult != VK_SUCCESS) {
        lastRecordFailureReason_ = "vkCreateDescriptorPool failed (result=" +
                                   std::to_string(static_cast<int>(poolResult)) + ")";
        return VK_NULL_HANDLE;
      }
      if (standardChunk) registerStandardDescriptorPool(newPool);
    }
    descriptorPools_.push_back(newPool);
    activeDescriptorPool_ = newPool;
    activeDescriptorPoolSetsRemaining_ = chunkSets;
    activeDescriptorPoolDescriptorsRemaining_ = chunkDescriptors;
  }

  VkDescriptorSetAllocateInfo dsAllocInfo = {};
  dsAllocInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
  dsAllocInfo.descriptorPool = activeDescriptorPool_;
  dsAllocInfo.descriptorSetCount = 1u;
  dsAllocInfo.pSetLayouts = &descSetLayout;

  VkDescriptorSet ds = VK_NULL_HANDLE;
  const VkResult setResult = vkAllocateDescriptorSets(dev, &dsAllocInfo, &ds);
  if (setResult != VK_SUCCESS) {
    lastRecordFailureReason_ = "vkAllocateDescriptorSets failed (result=" +
                               std::to_string(static_cast<int>(setResult)) + ")";
    return VK_NULL_HANDLE;
  }
  --activeDescriptorPoolSetsRemaining_;
  activeDescriptorPoolDescriptorsRemaining_ -= descriptorCount;
  return ds;
}

void VulkanSegmentRecorder::recordHazardBarriers(
    const std::vector<OperandBinding*>& operands) {
  // A new capture starts with no dispatch in flight inside the command buffer
  // (the handle's leading barrier orders it after earlier queue work).
  if (hazardEpoch_ != handle_->captureEpoch()) {
    hazardEpoch_ = handle_->captureEpoch();
    hazardTracker_.clear();
  }
  std::vector<VulkanHazardTracker::Range> reads;
  std::vector<VulkanHazardTracker::Range> writes;
  extractOperandsHazardRanges(operands, declaredDispatchWrites_, tlsDeclaredDispatchReads_,
                              declaredDispatchRanges_, reads, writes);

  const VulkanHazardTracker::BarrierKind barrier = hazardTracker_.checkAndRecord(reads, writes);
  if (barrier == VulkanHazardTracker::BarrierKind::MEMORY) {
    handle_->recordComputeBarrier();
  } else if (barrier == VulkanHazardTracker::BarrierKind::EXECUTION) {
    handle_->recordHazardBarrier(nullptr, 0, false);
  }
}

// ─────────────────────────────────────────────────────────────────────────────
//  recordOp -- one slot, one dispatch per stage of its RowDispatch
// ─────────────────────────────────────────────────────────────────────────────

SD_LIB_HIDDEN void setVulkanPrecomputedRecordOpDispatch(
    const kernelspec::SlotDescriptor* described,
    const kernelspec::RowDispatch* dispatch) {
  tlsPrecomputedDescribedPtr_ = described;
  tlsPrecomputedDispatchPtr_ = dispatch;
}

SD_LIB_HIDDEN void beginVulkanWavefrontCapture(const VulkanSegmentRecorder* recorder) {
  tlsVulkanWavefront = VulkanWavefrontState{};
  tlsVulkanWavefront.recorder = recorder;
}

SD_LIB_HIDDEN void flushVulkanWavefrontCapture(const VulkanSegmentRecorder* recorder) {
  if (tlsVulkanWavefront.recorder == recorder) {
    flushTlsVulkanWavefrontQueue();
  }
}

SD_LIB_HIDDEN void endVulkanWavefrontCapture(const VulkanSegmentRecorder* recorder) {
  if (tlsVulkanWavefront.recorder == recorder) {
    tlsVulkanWavefront = VulkanWavefrontState{};
  }
}

bool VulkanSegmentRecorder::recordOp(const kernelspec::SlotDescriptor& described, const NativeSlot& slot,
                                     NDArray** inputs, int numIn, NDArray** outputs, int numOut,
                                     RandomGenerator* randomState, const HostGuardArrays* hostGuards,
                                     int runtimeSlotIndex) {
  lastRecordFailureReason_.clear();
  lastRecordArtifact_.clear();
  lastHostGuardFailure_.clear();
  lastRecordAdmissionRejected_ = false;
  const std::string& opName = described.opName;
  // Every failure exit records "<op>: <cause>" so eager and plan callers
  // report the exact cause.
  const auto fail = [&](const std::string& cause) {
    const std::string identity =
        described.legacyOpNum >= 0
            ? "legacyFamily=" + std::to_string(described.legacyFamily) + " opNum=" + std::to_string(described.legacyOpNum)
            : "descriptorHash=" + std::to_string(static_cast<long long>(described.opHash));
    lastRecordFailureReason_ = "op '" + opName + "' (" + identity + "): " + cause;
    DSP_DIAG(GRAPH_REPLAY, "VulkanSegmentRecorder: recordOp failed: %s", lastRecordFailureReason_.c_str());
    return false;
  };
  // An admission answer: Vulkan's tables do not translate the program.
  const auto reject = [&](const std::string& cause) {
    lastRecordAdmissionRejected_ = true;
    return fail(cause);
  };
  if (handle_ == nullptr) return fail("no replay handle");
  if (numIn < 0 || numOut < 0 || (numIn > 0 && inputs == nullptr) || (numOut > 0 && outputs == nullptr))
    return fail("the operand arrays do not match the operand counts");
  if (described.inputs.size() != static_cast<size_t>(numIn) || described.outputs.size() != static_cast<size_t>(numOut))
    return fail("the descriptor describes " + std::to_string(described.inputs.size()) + " inputs and " +
                std::to_string(described.outputs.size()) + " outputs; the call binds " + std::to_string(numIn) +
                " and " + std::to_string(numOut));

  tlsVulkanRecorderLastOpUsedGenerator_ = false;
  const bool timingDiag = DSP_DIAG_ENABLED(TIMING);
  using RecClock = std::chrono::steady_clock;
  const auto tRecStart = timingDiag ? RecClock::now() : RecClock::time_point{};
  // The carrier's descriptor is the one dispatched here and in the lowering
  // pass, so the recorder and the pass decide on identical values.
  // Compute dispatchSlot(described) once and reuse it for vulkanCarrierDescriptor,
  // RuntimeConsumer, ProgramEvidence, and (when carried preserves all dispatch
  // inputs) `dispatch` itself instead of running dispatchSlot 4-5 times.
  bool canCacheRecordDispatch =
      described.resolvedRow == nullptr && described.rejection.empty() &&
      described.opName != "fused_elementwise_chain";
  if (canCacheRecordDispatch) {
    size_t totalValues = 0;
    for (const auto& opIn : described.inputs) {
      totalValues += opIn.values.size();
      if (totalValues > 64u) {
        canCacheRecordDispatch = false;
        break;
      }
    }
  }
  thread_local std::string tlsDispatchKeyBuf;
  std::string& dispatchCacheKey = tlsDispatchKeyBuf;
  dispatchCacheKey.clear();
  uint64_t dispatchOracleStamp = kernelspec::emissionOracleStamp();
  const uint64_t dispatchTrimEpoch = gCompileCachesTrimEpoch.load(std::memory_order_acquire);
  struct TlsRecordDispatchCache {
    uint64_t oracleStamp = 0;
    uint64_t trimEpoch = 0;
    std::unordered_map<std::string, std::shared_ptr<const CachedRecordOpDispatch>> entries;
  };
  thread_local TlsRecordDispatchCache tlsRecDispatchCache;
  if (tlsRecDispatchCache.oracleStamp != dispatchOracleStamp ||
      tlsRecDispatchCache.trimEpoch != dispatchTrimEpoch) {
    tlsRecDispatchCache.entries.clear();
    tlsRecDispatchCache.oracleStamp = dispatchOracleStamp;
    tlsRecDispatchCache.trimEpoch = dispatchTrimEpoch;
  }
  std::shared_ptr<const CachedRecordOpDispatch> cachedRecordDispatch;
  if (canCacheRecordDispatch) {
    appendSlotDescriptorBinaryKey(dispatchCacheKey, described, /*scrubDynamicExtents=*/false);
    auto tlsIt = tlsRecDispatchCache.entries.find(dispatchCacheKey);
    if (tlsIt != tlsRecDispatchCache.entries.end()) {
      cachedRecordDispatch = tlsIt->second;
    } else {
      auto& dCache = recordOpDispatchCache();
      std::lock_guard<std::mutex> lock(dCache.mutex);
      if (dCache.oracleStamp != dispatchOracleStamp) {
        dCache.entries.clear();
        dCache.oracleStamp = dispatchOracleStamp;
      } else {
        auto it = dCache.entries.find(dispatchCacheKey);
        if (it != dCache.entries.end()) {
          cachedRecordDispatch = it->second;
          if (tlsRecDispatchCache.entries.size() >= kMaxRecordOpDispatchCacheEntries) tlsRecDispatchCache.entries.clear();
          tlsRecDispatchCache.entries.emplace(dispatchCacheKey, cachedRecordDispatch);
        }
      }
    }
  }
  std::shared_ptr<CachedRecordOpDispatch> freshRecordDispatch;
  bool canCacheCarried = false;
  std::string carriedCacheKey;
  bool canUseDynTemplate = false;
  LongType dynTemplateOutRows = 0;
  thread_local std::string tlsDynTemplateKeyBuf;
  std::string& dynTemplateKey = tlsDynTemplateKeyBuf;
  dynTemplateKey.clear();
  if (!cachedRecordDispatch && canCacheRecordDispatch && !kernelspec::kernelSpecCensusProbeActive() &&
      canUseDynamicExtentTemplate(described, dynTemplateOutRows)) {
    canUseDynTemplate = true;
    appendSlotDescriptorBinaryKey(dynTemplateKey, described, /*scrubDynamicExtents=*/true);
    std::shared_ptr<const CachedDynamicExtentTemplate> tmpl;
    struct TlsDynTemplateCache {
      uint64_t oracleStamp = 0;
      uint64_t version = 0;
      std::unordered_map<std::string, std::vector<std::shared_ptr<const CachedDynamicExtentTemplate>>> entries;
    };
    thread_local TlsDynTemplateCache tlsDynCache;
    const uint64_t dynVer = gDynamicTemplateCacheVersion.load(std::memory_order_acquire);
    if (tlsDynCache.oracleStamp != dispatchOracleStamp || tlsDynCache.version != dynVer) {
      tlsDynCache.entries.clear();
      tlsDynCache.oracleStamp = dispatchOracleStamp;
      tlsDynCache.version = dynVer;
    }
    auto matchBucket = [&](const std::vector<std::shared_ptr<const CachedDynamicExtentTemplate>>& bucket) {
      for (const auto& cand : bucket) {
        if (!cand) continue;
        if (cand->describedDispatch.kind == kernelspec::RowProgramKind::CONVOLUTION) {
          if (matchConvDynamicTemplate(*cand, described)) {
            tmpl = cand;
            break;
          }
        } else {
          tmpl = cand;
          break;
        }
      }
    };
    auto tlsIt = tlsDynCache.entries.find(dynTemplateKey);
    if (tlsIt != tlsDynCache.entries.end()) {
      matchBucket(tlsIt->second);
    } else {
      auto& tCache = dynamicExtentTemplateCache();
      std::lock_guard<std::mutex> lock(tCache.mutex);
      if (tCache.oracleStamp != dispatchOracleStamp) {
        tCache.entries.clear();
        tCache.oracleStamp = dispatchOracleStamp;
      } else {
        auto it = tCache.entries.find(dynTemplateKey);
        if (it != tCache.entries.end()) {
          if (tlsDynCache.entries.size() >= kMaxCarriedDispatchCacheEntries) tlsDynCache.entries.clear();
          tlsDynCache.entries.emplace(dynTemplateKey, it->second);
          matchBucket(it->second);
        }
      }
    }
    if (tmpl) {
      freshRecordDispatch = std::make_shared<CachedRecordOpDispatch>();
      CachedRecordOpDispatch& dst = *freshRecordDispatch;
      dst.describedDispatch = tmpl->describedDispatch;
      dst.describedDispatch.slot = described;
      if (dst.describedDispatch.kind == kernelspec::RowProgramKind::MAP) {
        dst.describedDispatch.map.space = described.outputs[0].shape;
      }
      dst.carried = tmpl->carried;
      for (size_t i = 0; i < described.inputs.size(); ++i) {
        dst.carried.inputs[i].shape = described.inputs[i].shape;
        dst.carried.inputs[i].strides = described.inputs[i].strides;
        normalizeSizeOneStridesC(dst.carried.inputs[i]);
      }
      dst.carried.outputs[0].shape = described.outputs[0].shape;
      dst.carried.outputs[0].strides = described.outputs[0].strides;
      normalizeSizeOneStridesC(dst.carried.outputs[0]);
      dst.dispatch = tmpl->dispatch;
      dst.dispatch.slot = dst.carried;
      if (dst.dispatch.kind == kernelspec::RowProgramKind::MAP) {
        dst.dispatch.map.space = dst.carried.outputs[0].shape;
      }
      dst.stages = tmpl->stages;
      if (!dst.stages.stages[0].space.empty()) {
        dst.stages.stages[0].space = described.outputs[0].shape;
      }
      dst.stages.stages[0].rows = dynTemplateOutRows;
      dst.kernel = tmpl->kernel;
      for (size_t i = 0; i < described.inputs.size(); ++i) {
        dst.kernel.inputs[i].shape = dst.carried.inputs[i].shape;
        dst.kernel.inputs[i].strides = dst.carried.inputs[i].strides;
      }
      dst.kernel.outputs[0].shape = dst.carried.outputs[0].shape;
      dst.kernel.outputs[0].strides = dst.carried.outputs[0].strides;
      dst.hasStagesAndKernel = true;
      dst.hasDynamicCanonical = tmpl->hasCanonical;
      if (tmpl->hasCanonical) {
        dst.dynamicCanonicalEncodedSlot = tmpl->canonicalEncodedSlot;
      }
    }
  }
  if (!cachedRecordDispatch && !freshRecordDispatch) {
    freshRecordDispatch = std::make_shared<CachedRecordOpDispatch>();
    if (tlsPrecomputedDescribedPtr_ == &described && tlsPrecomputedDispatchPtr_ != nullptr) {
      freshRecordDispatch->describedDispatch = *tlsPrecomputedDispatchPtr_;
    } else {
      freshRecordDispatch->describedDispatch = kernelspec::dispatchSlot(described);
    }
    freshRecordDispatch->carried =
        vulkanCarrierDescriptorFromDispatch(described, freshRecordDispatch->describedDispatch);
    const auto& dd = freshRecordDispatch->describedDispatch;
    const auto& cd = freshRecordDispatch->carried;
    canCacheCarried =
        cd.resolvedRow == nullptr && cd.rejection.empty() &&
        cd.opName != "fused_elementwise_chain";
    if (canCacheCarried) {
      size_t totalCarriedValues = 0;
      for (const auto& opIn : cd.inputs) {
        totalCarriedValues += opIn.values.size();
        if (totalCarriedValues > 64u) {
          canCacheCarried = false;
          break;
        }
      }
    }
    if (canCacheCarried) {
      appendSlotDescriptorBinaryKey(carriedCacheKey, cd, /*scrubDynamicExtents=*/false);
      auto& cCache = carriedDispatchCache();
      std::lock_guard<std::mutex> lock(cCache.mutex);
      if (cCache.oracleStamp != dispatchOracleStamp) {
        cCache.entries.clear();
        cCache.oracleStamp = dispatchOracleStamp;
      } else {
        auto it = cCache.entries.find(carriedCacheKey);
        if (it != cCache.entries.end()) {
          freshRecordDispatch->carriedRef = it->second;
          freshRecordDispatch->hasStagesAndKernel = true;
        }
      }
    }
    if (!freshRecordDispatch->carriedRef) {
      const bool carriedPreservesDispatch = [&]() -> bool {
        if (!dd.hasProgram()) return false;
        if (cd.opName == "fused_elementwise_chain") return false;
        if (cd.bArgs != described.bArgs || cd.dArgs != described.dArgs ||
            cd.sameInputViews != described.sameInputViews) {
          return false;
        }
        if (cd.iArgs != described.iArgs) {
          // Non-temporal CONVOLUTION with SHAPE_TABLE only scrubs runtime size/pad/dilation iArgs
          // to their narrow/wide class (0 stays 0, >=1 becomes 1); admission, stages, kernel, and
          // runtimeState layout are invariant, avoiding a redundant 2nd dispatchSlot(cd) call.
          bool hasShapeTable = false;
          if (dd.kind == kernelspec::RowProgramKind::CONVOLUTION &&
              dd.convolution.supported() && !dd.convolution.temporalHistory &&
              cd.iArgs.size() == described.iArgs.size()) {
            for (size_t s = 0; s < dd.runtimeState.size(); ++s) {
              if (kernelspec::runtimeStateContent(dd, s) == kernelspec::RuntimeStateContent::SHAPE_TABLE) {
                hasShapeTable = true;
                break;
              }
            }
          }
          if (!hasShapeTable) return false;
        }
        if (cd.tArgs != described.tArgs) {
          // MAP with BOUND_WORDS only scrubs runtime scalar tArgs to {0.0, 1.0, ...}; live values
          // flow through runtimeStateBytes(describedDispatch), so dispatch metadata is invariant.
          bool hasBoundWords = false;
          if (dd.kind == kernelspec::RowProgramKind::MAP &&
              cd.tArgs.size() == described.tArgs.size()) {
            for (size_t s = 0; s < dd.runtimeState.size(); ++s) {
              if (kernelspec::runtimeStateContent(dd, s) == kernelspec::RuntimeStateContent::BOUND_WORDS) {
                hasBoundWords = true;
                break;
              }
            }
          }
          if (!hasBoundWords) return false;
        }
        if (cd.inputs.size() != described.inputs.size() ||
            cd.outputs.size() != described.outputs.size()) {
          return false;
        }
        if (cd.optionalOutputs != described.optionalOutputs) {
          if (!cd.optionalOutputs.empty() ||
              !std::all_of(described.optionalOutputs.begin(), described.optionalOutputs.end(),
                           [](uint8_t v) { return v == 0; })) {
            return false;
          }
        }
        auto stridesMatchEffective = [](const kernelspec::SlotOperand& a,
                                        const kernelspec::SlotOperand& b) -> bool {
          if (a.strides.size() != b.strides.size()) return false;
          const size_t rank = a.shape.size();
          if (a.strides.size() != rank) return a.strides == b.strides;
          for (size_t d = 0; d < rank; ++d) {
            if (a.shape[d] > 1 && a.strides[d] != b.strides[d]) return false;
          }
          return true;
        };
        for (size_t i = 0; i < described.inputs.size(); ++i) {
          const auto& a = described.inputs[i];
          const auto& b = cd.inputs[i];
          if (a.type != b.type || a.order != b.order ||
              a.inputRole != b.inputRole || a.valuesKeyed != b.valuesKeyed ||
              a.shape != b.shape || !stridesMatchEffective(a, b)) {
            return false;
          }
          if (!(!a.valuesKeyed && a.inputRole == ::sd::ops::InputRole::DATA) && a.values != b.values) {
            return false;
          }
        }
        for (size_t o = 0; o < described.outputs.size(); ++o) {
          const auto& a = described.outputs[o];
          const auto& b = cd.outputs[o];
          if (a.type != b.type || a.order != b.order || a.shape != b.shape || !stridesMatchEffective(a, b)) {
            return false;
          }
        }
        return true;
      }();
      freshRecordDispatch->dispatch = carriedPreservesDispatch ? dd : kernelspec::dispatchSlot(cd);
      if (carriedPreservesDispatch) {
        freshRecordDispatch->dispatch.slot = cd;
      }
    }
  }
  const CachedRecordOpDispatch& activeRecordDispatch =
      cachedRecordDispatch ? *cachedRecordDispatch : *freshRecordDispatch;
  const kernelspec::RowDispatch& describedDispatch = activeRecordDispatch.describedDispatch;
  const kernelspec::SlotDescriptor& carried = activeRecordDispatch.carried;
  const kernelspec::RowDispatch& dispatch =
      activeRecordDispatch.carriedRef ? activeRecordDispatch.carriedRef->dispatch : activeRecordDispatch.dispatch;
  // A pure storage transport (layoutRawBytes rows: bitcast, linear_copy) is
  // resolved to explicit DataBuffer bytes by its shared contract
  // (LayoutStorageAction::BUFFER_BYTES, describeLayoutBufferCopy). It is a
  // command-buffer transfer, not a kernel stage (RowProgramKind::
  // INDEPENDENT_COPY: "no ExprGraph, fold or value conversion runs in a pure
  // storage transport"), so it never enters stage admission and bypasses
  // kernel dispatch entirely, exactly like the alias no-op below.
  if (dispatch.kind == kernelspec::RowProgramKind::LAYOUT &&
      dispatch.layout.storageAction == kernelspec::LayoutStorageAction::BUFFER_BYTES) {
    if (numIn < 1) return fail("a raw byte copy has no source input to copy from");
    if (numOut < 1) return fail("a raw byte copy has no output to copy into");
    if (inputs[0] == nullptr) return fail("the raw byte copy's source input is null");
    if (outputs[0] == nullptr) return fail("the raw byte copy's output is null");
    // describeLayoutContract states the row's storage action before it decides,
    // so a declined contract still reads BUFFER_BYTES with an empty copy. That
    // is no description of this call, never a copy that spans no bytes: an
    // undescribed transport records nothing and its output would silently keep
    // whatever it held. describeLayoutFamily declines the whole dispatch with
    // the contract's own reason, so the dispatch -- not layout.supported() --
    // is the verdict: an equal-width bitcast described into its CAST form
    // (describeBitcastElementwise) keeps its described contract while
    // markUndescribed stamps a "layout does not describe this slot" reason on
    // it because the dispatch's kind is CAST.
    if (!dispatch.hasProgram())
      return reject("the raw byte copy's layout contract declined: " + dispatch.nativeReason);
    if (dispatch.layout.bufferCopy.noOp || dispatch.layout.bufferCopy.bytes <= 0) {
      // The contract's copy spans no bytes (bitcast of an empty tensor, or
      // same-DataBuffer transport): no work, like the native body that also
      // returns before touching either DataBuffer.
      DSP_DIAG(GRAPH_REPLAY, "VulkanSegmentRecorder::recordOp opName=%s: raw byte copy contract spans no bytes, recorded as a no-op",
               opName.c_str());
      ++deliberateNoOps_;
      return true;
    }
    const LongType copyBytes = dispatch.layout.bufferCopy.bytes;
    const bool preservesDestination = dispatch.layout.bufferCopy.preservesDestination;
    // Byte-wide DataBuffer identity: element offsets and dtypes are the
    // contract's, not the copy's. When the copy writes only a prefix of the
    // output's buffer, bytes beyond it stay live -- they must be on the device
    // before the copy, which a read-before-write staging provides.
    OperandBinding* srcBinding = nullptr;
    OperandBinding* dstBinding = nullptr;
    for (auto& existing : bindings_)
      if (srcBinding == nullptr && existing.dataBuffer == inputs[0]->dataBuffer()) srcBinding = &existing;
      else if (dstBinding == nullptr && existing.dataBuffer == outputs[0]->dataBuffer()) dstBinding = &existing;
    if (srcBinding == nullptr) {
      bindings_.emplace_back();
      srcBinding = &bindings_.back();
      if (!allocateBinding(inputs[0], /*readBeforeWrite=*/true, *srcBinding)) {
        const std::string cause = lastRecordFailureReason_;
        bindings_.pop_back();
        return fail("binding the raw byte copy's source failed: " + cause);
      }
      if (slot.wiring.inputSourceIndices != nullptr && slot.wiring.numInputs > 0) {
        const int source = slot.wiring.inputSourceIndices[0];
        if (source < 0) srcBinding->externalInputIndex = -(source + 1);
        else srcBinding->internalSourceSlotIndex = source;
      }
    }
    if (dstBinding == nullptr) {
      bindings_.emplace_back();
      dstBinding = &bindings_.back();
      if (!allocateBinding(outputs[0], preservesDestination, *dstBinding)) {
        const std::string cause = lastRecordFailureReason_;
        bindings_.pop_back();
        return fail("binding the raw byte copy's output failed: " + cause);
      }
      if (slot.wiring.outputSlotIndices != nullptr && slot.wiring.numOutputs > 0)
        dstBinding->internalSourceSlotIndex = slot.wiring.outputSlotIndices[0];
    } else if (preservesDestination && !dstBinding->writtenBySegment) {
      // Bytes beyond a short raw copy originate outside this command buffer.
      dstBinding->readBeforeWrite = true;
    }
    if (tlsVulkanWavefront.recorder == this) flushTlsVulkanWavefrontQueue();
    if (!handle_->recordBufferCopy(srcBinding->buffer, dstBinding->buffer, static_cast<VkDeviceSize>(copyBytes)))
      return fail("recording the raw layout copy failed");
    dstBinding->writtenBySegment = true;
    DSP_DIAG(GRAPH_REPLAY, "VulkanSegmentRecorder::recordOp opName=%s: recorded a %lld-byte raw DataBuffer copy",
             opName.c_str(), static_cast<long long>(copyBytes));
    return true;
  }
  // Contiguous leading-axis CONCAT/STACK fast path: when every axis before
  // `dispatch.layout.axis` has extent 1 and the output plus every non-empty
  // data operand are dense C-order with matching dtype and zero offset, each
  // operand maps to one contiguous byte slice of the output DataBuffer.
  // Recording hardware DMA vkCmdCopyBuffer regions avoids compiling an N-input
  // shader (which hits Vulkan descriptor limits and O(N^2) MLIR canonicalizer
  // blowup on large-fanin concats such as 20,000-input concat).
  if (dispatch.kind == kernelspec::RowProgramKind::LAYOUT && dispatch.hasProgram() &&
      (dispatch.layout.expansion == kernelspec::LayoutExpansion::CONCAT ||
       dispatch.layout.expansion == kernelspec::LayoutExpansion::STACK) &&
      numOut == 1 && outputs[0] != nullptr && !outputs[0]->isEmpty() && outputs[0]->dataBuffer() != nullptr &&
      outputs[0]->offset() >= 0 && !outputs[0]->isS() &&
      dispatch.layout.inputType == dispatch.layout.outputType &&
      dispatch.layout.outputType == outputs[0]->dataType() &&
      !dispatch.layout.dataSrcs.empty()) {
    auto isDenseContiguousC = [](NDArray* arr) -> bool {
      if (arr == nullptr || arr->isEmpty()) return false;
      const int r = arr->rankOf();
      sd::LongType expected = 1;
      for (int d = r - 1; d >= 0; --d) {
        const sd::LongType sz = arr->sizeAt(d);
        if (sz != 1 && arr->strideAt(d) != expected) return false;
        expected *= sz;
      }
      return true;
    };
    const int outRank = outputs[0]->rankOf();
    const int concatAxis = dispatch.layout.axis;
    bool leadingUnit = (concatAxis >= 0 && concatAxis <= outRank);
    for (int d = 0; leadingUnit && d < concatAxis; ++d) {
      if (outputs[0]->sizeAt(d) != 1) leadingUnit = false;
    }
    const sd::LongType elemBytes = DataTypeUtils::sizeOf(outputs[0]->dataType());
    const sd::LongType outOffsetBytes = outputs[0]->offset() * elemBytes;
    const sd::LongType outTotalBytes = outputs[0]->lengthOf() * elemBytes;
    bool canDmaConcat = leadingUnit && elemBytes > 0 && outOffsetBytes >= 0 && outTotalBytes > 0 &&
                        isDenseContiguousC(outputs[0]) &&
                        outOffsetBytes + outTotalBytes <= outputs[0]->dataBuffer()->getLenInBytes();
    std::vector<int> srcInputIndices;
    if (canDmaConcat) {
      srcInputIndices.reserve(dispatch.layout.dataSrcs.size());
      sd::LongType sumBytes = 0;
      for (int inIdx : dispatch.layout.dataSrcs) {
        if (inIdx < 0 || inIdx >= numIn) {
          canDmaConcat = false;
          break;
        }
        NDArray* srcArr = inputs[inIdx];
        if (srcArr == nullptr) {
          canDmaConcat = false;
          break;
        }
        if (srcArr->isEmpty() || srcArr->lengthOf() == 0) continue;
        if (srcArr->dataBuffer() == nullptr || srcArr->dataBuffer() == outputs[0]->dataBuffer() ||
            srcArr->dataType() != outputs[0]->dataType() || srcArr->offset() < 0 || !isDenseContiguousC(srcArr)) {
          canDmaConcat = false;
          break;
        }
        const sd::LongType srcOffsetBytes = srcArr->offset() * elemBytes;
        const sd::LongType srcBytes = srcArr->lengthOf() * elemBytes;
        if (srcBytes <= 0 || srcOffsetBytes < 0 || srcOffsetBytes + srcBytes > srcArr->dataBuffer()->getLenInBytes()) {
          canDmaConcat = false;
          break;
        }
        sumBytes += srcBytes;
        srcInputIndices.push_back(inIdx);
      }
      if (sumBytes != outTotalBytes || srcInputIndices.empty()) canDmaConcat = false;
    }
    if (canDmaConcat) {
      std::unordered_map<const DataBuffer*, size_t> dbToBinding;
      dbToBinding.reserve(bindings_.size() + srcInputIndices.size() + 1);
      for (size_t bi = 0; bi < bindings_.size(); ++bi) {
        if (bindings_[bi].dataBuffer != nullptr) dbToBinding.emplace(bindings_[bi].dataBuffer, bi);
      }

      const bool preservesDst = outOffsetBytes > 0 || outTotalBytes < outputs[0]->dataBuffer()->getLenInBytes();
      size_t dstIdx = 0;
      auto dstIt = dbToBinding.find(outputs[0]->dataBuffer());
      if (dstIt != dbToBinding.end()) {
        dstIdx = dstIt->second;
        if (preservesDst && !bindings_[dstIdx].writtenBySegment) bindings_[dstIdx].readBeforeWrite = true;
      } else {
        dstIdx = bindings_.size();
        bindings_.emplace_back();
        if (!allocateBinding(outputs[0], preservesDst, bindings_[dstIdx])) {
          const std::string cause = lastRecordFailureReason_;
          bindings_.pop_back();
          return fail("binding DMA concat output failed: " + cause);
        }
        if (slot.wiring.outputSlotIndices != nullptr && slot.wiring.numOutputs > 0)
          bindings_[dstIdx].internalSourceSlotIndex = slot.wiring.outputSlotIndices[0];
        dbToBinding.emplace(outputs[0]->dataBuffer(), dstIdx);
      }

      std::vector<VkBuffer> srcBuffers;
      std::vector<VkDeviceSize> srcOffsets;
      std::vector<VkDeviceSize> dstOffsets;
      std::vector<VkDeviceSize> copySizes;
      srcBuffers.reserve(srcInputIndices.size());
      srcOffsets.reserve(srcInputIndices.size());
      dstOffsets.reserve(srcInputIndices.size());
      copySizes.reserve(srcInputIndices.size());

      VkDeviceSize curDstOffset = static_cast<VkDeviceSize>(outOffsetBytes);
      for (int inIdx : srcInputIndices) {
        NDArray* srcArr = inputs[inIdx];
        size_t srcIdx = 0;
        auto srcIt = dbToBinding.find(srcArr->dataBuffer());
        if (srcIt != dbToBinding.end()) {
          srcIdx = srcIt->second;
          if (!bindings_[srcIdx].writtenBySegment) bindings_[srcIdx].readBeforeWrite = true;
        } else {
          srcIdx = bindings_.size();
          bindings_.emplace_back();
          if (!allocateBinding(srcArr, /*readBeforeWrite=*/true, bindings_[srcIdx])) {
            const std::string cause = lastRecordFailureReason_;
            bindings_.pop_back();
            return fail("binding DMA concat source failed: " + cause);
          }
          if (slot.wiring.inputSourceIndices != nullptr && inIdx < slot.wiring.numInputs) {
            const int source = slot.wiring.inputSourceIndices[inIdx];
            if (source < 0) bindings_[srcIdx].externalInputIndex = -(source + 1);
            else bindings_[srcIdx].internalSourceSlotIndex = source;
          }
          dbToBinding.emplace(srcArr->dataBuffer(), srcIdx);
        }
        const VkDeviceSize bytes = static_cast<VkDeviceSize>(srcArr->lengthOf() * elemBytes);
        srcBuffers.push_back(bindings_[srcIdx].buffer);
        srcOffsets.push_back(static_cast<VkDeviceSize>(srcArr->offset() * elemBytes));
        dstOffsets.push_back(curDstOffset);
        copySizes.push_back(bytes);
        curDstOffset += bytes;
      }

      if (tlsVulkanWavefront.recorder == this) flushTlsVulkanWavefrontQueue();
      if (!handle_->recordBufferCopyRegions(srcBuffers.data(), srcOffsets.data(), dstOffsets.data(),
                                            copySizes.data(), srcBuffers.size(), bindings_[dstIdx].buffer)) {
        return fail("recording DMA concat copy regions failed");
      }
      bindings_[dstIdx].writtenBySegment = true;
      DSP_DIAG(GRAPH_REPLAY,
               "VulkanSegmentRecorder::recordOp opName=%s: recorded %zu DMA concat copy regions (%lld bytes)",
               opName.c_str(), srcBuffers.size(), static_cast<long long>(outTotalBytes));
      return true;
    }
  }
  if (!dispatch.hasProgram()) return reject("no primitive program: " + dispatch.nativeReason);
  int32_t stftParams[12] = {};
  int64_t stftGridX = 0;
  int64_t stftBlockSize = 0;
  const bool fusedStft =
      planVulkanFusedStft(dispatch, carried.device, stftParams, stftGridX, stftBlockSize);
  const bool useCachedStagesAndKernel =
      !fusedStft &&
      ((cachedRecordDispatch != nullptr &&
        (cachedRecordDispatch->hasStagesAndKernel || cachedRecordDispatch->carriedRef != nullptr)) ||
       (freshRecordDispatch != nullptr &&
        (freshRecordDispatch->hasStagesAndKernel || freshRecordDispatch->carriedRef != nullptr)));
  // The admission tables every Vulkan build registers, MLIR or not.
  // Entries in recordOpDispatchCache and carriedDispatchCache are populated only
  // after admitOnRegisteredLane(kEngineVulkan, dispatch) succeeded under the same
  // emissionOracleStamp(), so a cache hit is already admitted.
  if (!useCachedStagesAndKernel) {
    ensureVulkanKernelLaneMetadata();
    const std::string admission = kernelspec::admitOnRegisteredLane(kernelspec::kEngineVulkan, dispatch).text();
    if (!admission.empty()) return reject(admission);
  }
  kernelspec::RegisteredLaneTables tables;
  if (!kernelspec::findLaneTables(kernelspec::kEngineVulkan, tables) || tables.traits == nullptr)
    return fail("no Vulkan lane tables are registered");
  kernelspec::KernelStages localStages;
  kernelspec::DispatchKernel localKernel;
  if (!useCachedStagesAndKernel) {
    if (!fusedStft) {
      localStages = kernelspec::dispatchStages(dispatch, tables.traits(tables.accessor));
      if (!localStages.ok()) return reject(localStages.rejection);
    }
    localKernel = kernelspec::dispatchKernelOf(dispatch);
    if (!fusedStft && freshRecordDispatch != nullptr) {
      if (canCacheCarried) {
        auto freshCarried = std::make_shared<CachedCarriedDispatch>();
        freshCarried->dispatch = freshRecordDispatch->dispatch;
        freshCarried->stages = std::move(localStages);
        freshCarried->kernel = std::move(localKernel);
        {
          auto& cCache = carriedDispatchCache();
          std::lock_guard<std::mutex> lock(cCache.mutex);
          if (cCache.oracleStamp == dispatchOracleStamp) {
            if (cCache.entries.size() >= kMaxCarriedDispatchCacheEntries) cCache.entries.clear();
            cCache.entries.emplace(carriedCacheKey, freshCarried);
          }
        }
        freshRecordDispatch->carriedRef = std::move(freshCarried);
        freshRecordDispatch->hasStagesAndKernel = true;
      } else if (canCacheRecordDispatch) {
        freshRecordDispatch->stages = std::move(localStages);
        freshRecordDispatch->kernel = std::move(localKernel);
        freshRecordDispatch->hasStagesAndKernel = true;
      }
      if (canCacheRecordDispatch) {
        {
          auto& dCache = recordOpDispatchCache();
          std::lock_guard<std::mutex> lock(dCache.mutex);
          if (dCache.oracleStamp == dispatchOracleStamp) {
            if (dCache.entries.size() >= kMaxRecordOpDispatchCacheEntries) dCache.entries.clear();
            dCache.entries.emplace(dispatchCacheKey, freshRecordDispatch);
          }
        }
        if (tlsRecDispatchCache.entries.size() >= kMaxRecordOpDispatchCacheEntries) tlsRecDispatchCache.entries.clear();
        tlsRecDispatchCache.entries.emplace(dispatchCacheKey, freshRecordDispatch);
      }
    }
  } else if (canCacheRecordDispatch && !cachedRecordDispatch && freshRecordDispatch != nullptr && !fusedStft) {
    {
      auto& dCache = recordOpDispatchCache();
      std::lock_guard<std::mutex> lock(dCache.mutex);
      if (dCache.oracleStamp == dispatchOracleStamp) {
        if (dCache.entries.size() >= kMaxRecordOpDispatchCacheEntries) dCache.entries.clear();
        dCache.entries.emplace(dispatchCacheKey, freshRecordDispatch);
      }
    }
    if (tlsRecDispatchCache.entries.size() >= kMaxRecordOpDispatchCacheEntries) tlsRecDispatchCache.entries.clear();
    tlsRecDispatchCache.entries.emplace(dispatchCacheKey, freshRecordDispatch);
  }
  const kernelspec::KernelStages& stages =
      activeRecordDispatch.carriedRef
          ? activeRecordDispatch.carriedRef->stages
          : (activeRecordDispatch.hasStagesAndKernel ? activeRecordDispatch.stages : localStages);
  const kernelspec::DispatchKernel& kernel =
      activeRecordDispatch.carriedRef
          ? activeRecordDispatch.carriedRef->kernel
          : (activeRecordDispatch.hasStagesAndKernel ? activeRecordDispatch.kernel : localKernel);
  const size_t stateCount = dispatch.runtimeState.size();
  // The kernel status record (DispatchKernel::statusRecordInput) follows the runtime state.
  const size_t recordCount = kernel.statusRecordInput >= 0 ? 1 : 0;
  if (kernel.inputs.size() != static_cast<size_t>(numIn) + stateCount + recordCount ||
      kernel.outputs.size() != static_cast<size_t>(numOut) ||
      (recordCount != 0 && static_cast<size_t>(kernel.statusRecordInput) != static_cast<size_t>(numIn) + stateCount))
    return fail("the dispatch's kernel takes " + std::to_string(kernel.inputs.size()) + " inputs and " +
                std::to_string(kernel.outputs.size()) + " outputs; the slot binds " + std::to_string(numIn) +
                " tensor inputs, " + std::to_string(stateCount) + " runtime-state operands, " +
                std::to_string(recordCount) + " kernel status records and " + std::to_string(numOut) + " outputs");
  bool hasGenerator = false;
  for (size_t s = 0; s < stateCount; ++s)
    hasGenerator = hasGenerator || kernelspec::runtimeStateContent(dispatch, s) == kernelspec::RuntimeStateContent::GENERATOR;
  tlsVulkanRecorderLastOpUsedGenerator_ = hasGenerator;
  if (hasGenerator && randomState == nullptr)
    return fail("the dispatch declares GENERATOR content but no actual RandomGenerator was passed");

  // ADR-0145 runtime operand guards (checkIndices index operands, segment ids,
  // a KV writer's cache position, a layout program's tensor bounds). A plan
  // validates every call's frozen-constant and external-input operands itself,
  // ahead of the first capture and every replay
  // (NativeDynamicShapePlan::checkExternalInputRuntimeGuardsForReplay), and
  // describeSlot declines a device-produced index operand for every lane. A
  // caller without that plan check (eager execution) passes the arrays the
  // slot's sources resolve through, and the same per-slot check runs over its
  // single-invocation plan: a host-actual violation is refused before
  // recording, so a rejected call never runs. A device-resident operand is not
  // read on the host (no sync); the call records and the consuming kernel's
  // device record holds the operand.
  if (hostGuards != nullptr && rowMayHaveHostRuntimeGuard(dispatch.row)) {
    const kernelspec::HostGuardVerdict verdict = kernelspec::checkSlotRuntimeGuardsOnHost(
        &slot, 0, 1, hostGuards->outputSlots, hostGuards->numOutputSlots, hostGuards->externalInputs,
        hostGuards->numExternalInputs);
    if (verdict.violated()) {
      lastHostGuardFailure_ = verdict.message;
      return fail(verdict.message);
    }
    if (verdict.deviceResident()) {
      DSP_DIAG(EXECUTE, "VULKAN_RECORD_GUARD: slot %s guard left to the device record: %s",
               slot.ident.opName.c_str(), verdict.message.c_str());
    }
  }

  if (dispatch.layout.storageAction == kernelspec::LayoutStorageAction::MUTATE_INPUT_DESCRIPTOR)
    return fail("input descriptor mutation requires plan-owned reshape publication");
  if (dispatch.layout.viewResult && numIn > 0 && numOut == 1 && inputs[0] != nullptr && outputs[0] != nullptr &&
      inputs[0]->dataBuffer() == outputs[0]->dataBuffer()) {
    // The plan's shape publication already installed the alias: record no
    // kernel, exactly like the native view body.
    ++deliberateNoOps_;
    return true;
  }
  // Empty executions record no work (callers accept a deliberate
  // zero-dispatch no-op). A drawing slot included: an empty output draws
  // nothing and leaves the generator as it was (ADR-0126). Slot stream
  // transports were already answered above, so logical emptiness applies to
  // every kind that still reaches the stage pipeline here.
  if (allOutputsEmpty(outputs, numOut)) {
    ++deliberateNoOps_;
    DSP_DIAG(GRAPH_REPLAY, "VulkanSegmentRecorder::recordOp opName=%s: every output is empty, recorded as a no-op",
             opName.c_str());
    return true;
  }

  // ── Operand bindings ──────────────────────────────────────────────────────
  // A graph value retains one VkBuffer across producer and consumer
  // dispatches, just as CUDA graph capture retains one device pointer: intern
  // by DataBuffer identity. bindings_ is a deque, so the pointers collected
  // below stay stable both while this slot is assembled and across every
  // later recordOp() call (`arguments`, threaded into every stage's operand
  // list, retains them for the life of the recorder); no upfront reserve is
  // needed or possible.
  //
  // NOTE: this interning is for descriptor/VkBuffer reuse ONLY. Two different
  // op ARGUMENTS that view the SAME DataBuffer at DIFFERENT offsets (Q/K/V
  // slices of one fused projection buffer; a KV-cache read at offset 0 plus a
  // write at row t in the same stage) legitimately share one OperandBinding*
  // here, but must NOT share one offset -- argumentOffsetSources below tracks
  // each argument's own offset independently (ADR-0141 "Runtime operand
  // offsets").
  const auto tAfterDispatch = timingDiag ? RecClock::now() : RecClock::time_point{};
  auto findBinding = [&](NDArray* array) -> OperandBinding* {
    if (array == nullptr || array->dataBuffer() == nullptr) return nullptr;
    if (tlsRecorderFastState.recorder != this || tlsRecorderFastState.indexedBindings > bindings_.size() ||
        (tlsRecorderFastState.indexedBindings > 0 &&
         bindings_[0].dataBuffer != tlsRecorderFastState.firstBindingBuffer)) {
      resetRecorderFastState(this);
    }
    while (tlsRecorderFastState.indexedBindings < bindings_.size()) {
      const size_t idx = tlsRecorderFastState.indexedBindings++;
      if (idx == 0) tlsRecorderFastState.firstBindingBuffer = bindings_[0].dataBuffer;
      if (bindings_[idx].dataBuffer != nullptr) {
        tlsRecorderFastState.bindingIndexByBuffer.emplace(bindings_[idx].dataBuffer, idx);
      }
    }
    auto it = tlsRecorderFastState.bindingIndexByBuffer.find(array->dataBuffer());
    return it != tlsRecorderFastState.bindingIndexByBuffer.end() ? &bindings_[it->second] : nullptr;
  };
  const auto elementOf = [&](sd::DataType type) { return std::string(vulkanStorageElementType(type)); };

  // Kernel arguments in DispatchKernel order: tensor inputs, RUNTIME_STATE
  // operands, outputs; every stage then appends its scratch.
  std::vector<OperandBinding*> arguments;
  std::vector<std::string> argumentTypes;
  std::vector<uint8_t> argumentWrites;
  std::vector<uint8_t> argumentCanonicalizable;
  bool allBackingNarrow = true;
  arguments.reserve(kernel.inputs.size() + kernel.outputs.size());
  argumentCanonicalizable.reserve(kernel.inputs.size() + kernel.outputs.size());
  // Parallel to `arguments`: each argument's OWN offset re-resolution tag
  // and record-time offset. Kept separate from the shared, per-DataBuffer
  // OperandBinding above (see OperandOffsetSource in the header) so two
  // arguments that share one OperandBinding never clobber each other's
  // offset, and an output argument is re-resolved just like an input.
  std::vector<OperandOffsetSource> argumentOffsetSources;
  argumentOffsetSources.reserve(kernel.inputs.size() + kernel.outputs.size());

  // Identify inputs written in place (batched kv_scatter pairs, kv_scatter_dynamic
  // static/position operands, dot_product_attention_v2 GGUF caches) so barriers
  // and markReplayOutputs()->writeSpecial() cover them as well as declared outputs.
  std::vector<uint8_t> writtenInputOrdinals(static_cast<size_t>(numIn), 0);
  if (slot.ident.op != nullptr && slot.ident.op->getOpDescriptor() != nullptr) {
    const auto* descriptor = slot.ident.op->getOpDescriptor();
    if (descriptor->getInputWriteGroups().empty()) {
      if (descriptor->hasInPlaceWrittenInputs()) {
        for (int wi = 0; wi < numIn; ++wi) {
          if (descriptor->writesInputInPlace(wi, numIn) && inputs[wi] != nullptr && !inputs[wi]->isEmpty()) {
            writtenInputOrdinals[static_cast<size_t>(wi)] = 1;
          }
        }
      }
    } else if (descriptor->inputWritesEnabled(slot.args.iArgs, slot.args.numIArgs)) {
      for (const auto& group : descriptor->getInputWriteGroups()) {
        bool active = true;
        for (const auto& required : group.requiredInputs) {
          NDArray* reqArr = (required.first >= 0 && required.first < numIn) ? inputs[required.first] : nullptr;
          if (reqArr == nullptr || reqArr->isEmpty() || reqArr->lengthOf() == 0 ||
              reqArr->rankOf() < required.second) {
            active = false;
            break;
          }
        }
        if (!active) continue;
        if (group.typeInput >= 0) {
          NDArray* typeArr = (group.typeInput < numIn) ? inputs[group.typeInput] : nullptr;
          if (typeArr == nullptr || typeArr->dataType() != group.requiredType) continue;
        }
        for (int wi : group.indices) {
          if (wi >= 0 && wi < numIn && inputs[wi] != nullptr && !inputs[wi]->isEmpty()) {
            writtenInputOrdinals[static_cast<size_t>(wi)] = 1;
          }
        }
      }
    }
  }

  for (int i = 0; i < numIn; ++i) {
    NDArray* array = inputs[i];
    const bool inputWritten = writtenInputOrdinals[static_cast<size_t>(i)] != 0;
    // The memref element type is the KERNEL operand's: a storage-view operand
    // reads the live array's bytes as an equal-width integer, so the shader
    // loads and stores raw bits (no numeric conversion), exactly as the
    // admission probe emitted it.
    const kernelspec::SlotOperand& inputOperand = kernel.inputs[static_cast<size_t>(i)];
    const std::string element = elementOf(inputOperand.type);
    if (!inputWritten && (!dispatchReadsInputElements(dispatch, i) || (array == nullptr && inputOperand.empty()))) {
      if (array != nullptr && !kernelspec::operandBindsLive(inputOperand, array->dataType()))
        return fail("input " + std::to_string(i) + " is " + DataTypeUtils::asString(array->dataType()) +
                    " but the kernel operand is " + DataTypeUtils::asString(inputOperand.type));
      // The program reads no element of this operand. size_at, for example,
      // reads only its source's shape, which the compiled literal already
      // holds. Its storage need not exist: the shape prepass materializes
      // such a producer over a payload-less placeholder, optional OpContext
      // gaps (e.g. absent attn_bias) pass nullptr, and metadata donors such as
      // UTF8 strings have no Vulkan storage element type at all. Bind the
      // placeholder (using i32 when the donor has no Vulkan storage type), so
      // the declared block never exceeds the bound range and no unread value
      // is staged to the device.
      const DataType phType = element.empty() ? DataType::INT32 : inputOperand.type;
      const std::string phElement = element.empty() ? std::string("i32") : element;
      argumentTypes.push_back(placeholderMemrefBody(phType, phElement));
      argumentWrites.push_back(0);
      argumentCanonicalizable.push_back(0);
      OperandBinding* placeholder = placeholderBinding();
      if (placeholder == nullptr) return fail("binding unread input " + std::to_string(i) + " failed: " +
                                              lastRecordFailureReason_);
      arguments.push_back(placeholder);
      argumentOffsetSources.push_back(OperandOffsetSource{});
      continue;
    }
    if (array == nullptr) return fail("input " + std::to_string(i) + " is null");
    if (!kernelspec::operandBindsLive(inputOperand, array->dataType()))
      return fail("input " + std::to_string(i) + " is " + DataTypeUtils::asString(array->dataType()) +
                  " but the kernel operand is " + DataTypeUtils::asString(inputOperand.type));
    if (element.empty()) return reject("Vulkan stores no " + DataTypeUtils::asString(inputOperand.type) + " (input " +
                                       std::to_string(i) + ")");
    argumentWrites.push_back(inputWritten ? 1 : 0);
    if (array->lengthOf() == 0) {
      // An empty operand has no elements to read (CUDA passes its null device
      // pointer and the kernel's loops run zero times over it): bind the
      // placeholder so the descriptor ABI stays complete, typed as the
      // placeholder -- an empty array has no backing storage to type the
      // memref from (mlirMemrefBody answers empty for it).
      argumentTypes.push_back(placeholderMemrefBody(inputOperand.type, element));
      argumentCanonicalizable.push_back(0);
      OperandBinding* placeholder = placeholderBinding();
      if (placeholder == nullptr) return fail("binding empty input " + std::to_string(i) + " failed: " +
                                              lastRecordFailureReason_);
      arguments.push_back(placeholder);
      argumentOffsetSources.push_back(OperandOffsetSource{});
      continue;
    }
    argumentTypes.push_back(mlirMemrefBody(array, element));
    argumentCanonicalizable.push_back(1);
    if (array->dataBuffer() != nullptr && array->sizeOfT() > 0) {
      const sd::LongType backing = array->dataBuffer()->getLenInBytes() / array->sizeOfT();
      if (kernelspec::stridedLayoutNeeds64BitIndex({backing}, {1}, 0)) allBackingNarrow = false;
    } else {
      allBackingNarrow = false;
    }
    OperandBinding* binding = findBinding(array);
    if (binding == nullptr) {
      bindings_.emplace_back();
      binding = &bindings_.back();
      if (!allocateBinding(array, /*readBeforeWrite=*/true, *binding)) {
        const std::string cause = lastRecordFailureReason_;
        bindings_.pop_back();
        return fail("binding input " + std::to_string(i) + " failed: " + cause);
      }
      // Tag the binding's plan origin so refreshExternalInputBindings() can
      // re-resolve its DataBuffer from the CURRENT arrays on every replay
      // ("-(source+1) == external index"; >= 0 a producer slot's output). An
      // eager slot allocates no inputSourceIndices: its bindings stay untagged,
      // which is correct because an eager recording is never replayed across
      // calls. This tag is for DataBuffer-identity (ABA) re-resolution only;
      // the OFFSET tag below is computed independently per argument.
      if (slot.wiring.inputSourceIndices != nullptr && i < slot.wiring.numInputs) {
        const int source = slot.wiring.inputSourceIndices[i];
        if (source < 0)
          binding->externalInputIndex = -(source + 1);
        else
          binding->internalSourceSlotIndex = source;
      }
    } else if (!binding->writtenBySegment) {
      // This value originates outside the recorded command buffer.
      binding->readBeforeWrite = true;
    }
    if (inputWritten) binding->writtenBySegment = true;
    arguments.push_back(binding);
    // This ARGUMENT's own offset source: computed from `i` and this array
    // alone, never from the (possibly shared) `binding`, so
    // a second input view of the same DataBuffer at a different offset gets
    // its own correct tag and offset instead of clobbering the first.
    OperandOffsetSource offsetSource;
    if (slot.wiring.inputSourceIndices != nullptr && i < slot.wiring.numInputs) {
      const int source = slot.wiring.inputSourceIndices[i];
      if (source < 0)
        offsetSource.externalInputIndex = -(source + 1);
      else
        offsetSource.internalSourceSlotIndex = source;
    }
    offsetSource.currentElementOffset = array->offset();
    argumentOffsetSources.push_back(offsetSource);
  }

  // Indexed runtime operands: recorder-owned stable storage, refreshed from
  // live invocation IArgs or an actual declared GENERATOR before every replay.
  // Scalar operands have no generator; only generator consumers advance state.
  RuntimeConsumer consumer;
  bool trackRuntimeConsumer = false;
  if (stateCount > 0) {
    const bool eagerInlineCandidate =
        vulkanIsEagerCaptureHint() && !hasGenerator && runtimeSlotIndex < 0;
    ScopedDisableEagerStagedArena arenaGuard(!eagerInlineCandidate);
    std::vector<size_t> allocatedStateIndices;
    allocatedStateIndices.reserve(stateCount);
    bool allInlineUploaded = eagerInlineCandidate;
    for (size_t s = 0; s < stateCount; ++s) {
      const kernelspec::SlotOperand& state = dispatch.runtimeState[s];
      const std::string element = elementOf(state.type);
      if (element.empty()) return reject("Vulkan stores no " + DataTypeUtils::asString(state.type) +
                                         " (runtime-state operand " + std::to_string(s) + ")");
      std::vector<uint8_t> bytes =
          kernelspec::runtimeStateBytes(describedDispatch, s, hasGenerator ? randomState : nullptr,
                                        described.iArgs, described.tArgs);
      const size_t expected = static_cast<size_t>(state.elements()) * DataTypeUtils::sizeOfElement(state.type);
      if (bytes.empty() || bytes.size() != expected)
        return fail("runtime-state operand " + std::to_string(s) + " holds " + std::to_string(bytes.size()) +
                    " bytes; its shape takes " + std::to_string(expected));
      const int index = allocateStagedBuffer(std::move(bytes));
      if (index < 0) return fail("runtime-state buffer allocation failed: " + lastRecordFailureReason_);
      const size_t stagedIdx = static_cast<size_t>(index);
      allocatedStateIndices.push_back(stagedIdx);
      if (allInlineUploaded && (!stagedBuffers_[stagedIdx].uploaded || stagedBuffers_[stagedIdx].dirty)) {
        allInlineUploaded = false;
      }
      arguments.push_back(&stagedBuffers_[stagedIdx].operand);
      // Recorder-owned dense storage: always addressed from element 0.
      argumentOffsetSources.push_back(OperandOffsetSource{});
      argumentTypes.push_back(mlirContiguousMemrefBody(state.shape, element));
      argumentWrites.push_back(0);
      argumentCanonicalizable.push_back(0);
    }
    if (!allInlineUploaded) {
      consumer.dispatch = describedDispatch;
      consumer.hasGenerator = hasGenerator;
      consumer.generator = hasGenerator ? randomState : nullptr;
      consumer.liveIArgs = described.iArgs;
      consumer.liveTArgs = described.tArgs;
      consumer.slotIndex = runtimeSlotIndex;
      consumer.stagedBuffers = std::move(allocatedStateIndices);
      trackRuntimeConsumer = true;
    }
  }

  // The device's kernel status record, after the runtime state (DispatchKernel::statusRecordInput): the record's
  // own dense words, addressed from element 0, written by the dispatch's recordKernelStatus claim.
  if (recordCount != 0) {
    const std::string element = elementOf(DataType::INT32);
    if (element.empty()) return reject("Vulkan stores no INT32 (kernel status record)");
    OperandBinding* record = statusRecordBinding();
    if (record == nullptr) return fail("binding the kernel status record failed: " + lastRecordFailureReason_);
    arguments.push_back(record);
    argumentOffsetSources.push_back(OperandOffsetSource{});
    argumentTypes.push_back(mlirContiguousMemrefBody({static_cast<LongType>(KERNEL_STATUS_WORDS)}, element));
    argumentWrites.push_back(1);
    argumentCanonicalizable.push_back(0);
  }

  for (int k = 0; k < numOut; ++k) {
    NDArray* array = outputs[k];
    if (array == nullptr) return fail("output " + std::to_string(k) + " is null");
    // Typed from the kernel operand, like the inputs (storage-view operands
    // store raw bits into the live array).
    const kernelspec::SlotOperand& outputOperand = kernel.outputs[static_cast<size_t>(k)];
    if (!kernelspec::operandBindsLive(outputOperand, array->dataType()))
      return fail("output " + std::to_string(k) + " is " + DataTypeUtils::asString(array->dataType()) +
                  " but the kernel operand is " + DataTypeUtils::asString(outputOperand.type));
    const std::string element = elementOf(outputOperand.type);
    if (element.empty()) return reject("Vulkan stores no " + DataTypeUtils::asString(outputOperand.type) +
                                       " (output " + std::to_string(k) + ")");
    if (kernelspec::slotOutputElided(described, static_cast<size_t>(k))) {
      // An output the plan elided (ADR-0141, kernelspec::slotOutputElided: the slot's
      // optionalOutputMask and its operand shapes, the authority the native slot executor reads).
      // Its array is the executor's payload-less placeholder -- asserted, never assumed -- and the
      // program never stores to it. Bind the placeholder, typed as the placeholder.
      kernelspec::requireElidedOutputAgreement(true, array, "Vulkan segment recorder", k);
      argumentTypes.push_back(placeholderMemrefBody(outputOperand.type, element));
      argumentWrites.push_back(0);
      argumentCanonicalizable.push_back(0);
      OperandBinding* placeholder = placeholderBinding();
      if (placeholder == nullptr) return fail("binding elided output " + std::to_string(k) + " failed: " +
                                              lastRecordFailureReason_);
      arguments.push_back(placeholder);
      argumentOffsetSources.push_back(OperandOffsetSource{});
      continue;
    }
    if (array->lengthOf() == 0) {
      // Nothing is written to an empty output: bind the placeholder, typed as
      // the placeholder (an empty array has no backing storage to type from).
      argumentTypes.push_back(placeholderMemrefBody(outputOperand.type, element));
      argumentWrites.push_back(0);
      argumentCanonicalizable.push_back(0);
      OperandBinding* placeholder = placeholderBinding();
      if (placeholder == nullptr) return fail("binding empty output " + std::to_string(k) + " failed: " +
                                              lastRecordFailureReason_);
      arguments.push_back(placeholder);
      argumentOffsetSources.push_back(OperandOffsetSource{});
      continue;
    }
    argumentTypes.push_back(mlirMemrefBody(array, element));
    argumentWrites.push_back(1);
    argumentCanonicalizable.push_back(1);
    if (array->dataBuffer() != nullptr && array->sizeOfT() > 0) {
      const sd::LongType backing = array->dataBuffer()->getLenInBytes() / array->sizeOfT();
      if (kernelspec::stridedLayoutNeeds64BitIndex({backing}, {1}, 0)) allBackingNarrow = false;
    } else {
      allBackingNarrow = false;
    }
    // The program stores inside the output's own shape. A view that does not
    // cover its DataBuffer keeps the bytes outside it, so their current value
    // must reach the device before the dispatch.
    const bool preserveBacking = !kernelspec::layoutCoversDataBuffer(array);
    OperandBinding* binding = findBinding(array);
    if (binding == nullptr) {
      bindings_.emplace_back();
      binding = &bindings_.back();
      if (!allocateBinding(array, preserveBacking, *binding)) {
        const std::string cause = lastRecordFailureReason_;
        bindings_.pop_back();
        return fail("binding output " + std::to_string(k) + " failed: " + cause);
      }
      if (slot.wiring.outputSlotIndices != nullptr && k < slot.wiring.numOutputs &&
          slot.wiring.outputSlotIndices[k] >= 0) {
        binding->internalSourceSlotIndex = slot.wiring.outputSlotIndices[k];
      }
    } else if (preserveBacking && !binding->writtenBySegment) {
      // Prior backing bytes originate outside the recorded command buffer.
      binding->readBeforeWrite = true;
    }
    binding->writtenBySegment = true;
    arguments.push_back(binding);
    // An output's offset is re-resolved through its OWN flat output slot
    // (outputSlots_[] is what refreshExternalInputBindings() receives as
    // internalSlotOutputs), so a view output that moves between replays --
    // a KV-cache write at row t -- is addressed at its current row, not at
    // the one it held when this op was recorded.
    OperandOffsetSource offsetSource;
    if (slot.wiring.outputSlotIndices != nullptr && k < slot.wiring.numOutputs)
      offsetSource.internalSourceSlotIndex = slot.wiring.outputSlotIndices[k];
    offsetSource.currentElementOffset = array->offset();
    argumentOffsetSources.push_back(offsetSource);
  }
  if (argumentOffsetSources.size() != arguments.size())
    return fail("operand offset sources (" + std::to_string(argumentOffsetSources.size()) +
                ") do not match the kernel arguments (" + std::to_string(arguments.size()) + ")");

  // ── Operand element-offset table ────────────────────────────────────────
  // One little-endian i64 per tensor argument above (inputs, then
  // RUNTIME_STATE, then outputs -- exactly `arguments`' current order),
  // staged into a recorder-owned buffer instead of being baked into the
  // compiled MLIR/SPIR-V (mlirMemrefBody() above always emits a flat, offset-
  // free type now). VulkanOpLowerings' loadTensor/storeTensor add this
  // table's value into their own address computation. prepareReplayInputs()
  // refreshes it from each argument's own OperandOffsetSource before every
  // replay, so a KV-cache slice whose offset moves every decode step is never
  // a reason to recompile.
  const std::string offsetTableType = mlirContiguousMemrefBody({static_cast<LongType>(arguments.size())}, "i64");
  bool allZeroOffsets = true;
  for (size_t a = 0; a < argumentOffsetSources.size(); ++a) {
    if (argumentOffsetSources[a].currentElementOffset != 0) {
      allZeroOffsets = false;
      break;
    }
  }
  int offsetTableIndex = -1;
  constexpr size_t kSharedZeroOffsetSlots = 32u;
  if (vulkanIsEagerCaptureHint() && allZeroOffsets && arguments.size() <= kSharedZeroOffsetSlots) {
    if (tlsRecorderFastState.recorder != this || tlsRecorderFastState.indexedBindings > bindings_.size() ||
        (tlsRecorderFastState.indexedBindings > 0 &&
         bindings_[0].dataBuffer != tlsRecorderFastState.firstBindingBuffer)) {
      resetRecorderFastState(this);
    }
    if (tlsRecorderFastState.zeroOffsetStagedIndex < 0 ||
        static_cast<size_t>(tlsRecorderFastState.zeroOffsetStagedIndex) >= stagedBuffers_.size() ||
        tlsRecorderFastState.zeroOffsetBuffer == VK_NULL_HANDLE ||
        stagedBuffers_[static_cast<size_t>(tlsRecorderFastState.zeroOffsetStagedIndex)].operand.buffer !=
            tlsRecorderFastState.zeroOffsetBuffer ||
        stagedBuffers_[static_cast<size_t>(tlsRecorderFastState.zeroOffsetStagedIndex)].operand.generation !=
            tlsRecorderFastState.zeroOffsetGeneration) {
      std::vector<uint8_t> sharedZeroBytes(kSharedZeroOffsetSlots * sizeof(int64_t), 0);
      tlsRecorderFastState.zeroOffsetStagedIndex = allocateStagedBuffer(std::move(sharedZeroBytes));
      if (tlsRecorderFastState.zeroOffsetStagedIndex >= 0 &&
          static_cast<size_t>(tlsRecorderFastState.zeroOffsetStagedIndex) < stagedBuffers_.size()) {
        const auto& zOp = stagedBuffers_[static_cast<size_t>(tlsRecorderFastState.zeroOffsetStagedIndex)].operand;
        tlsRecorderFastState.zeroOffsetBuffer = zOp.buffer;
        tlsRecorderFastState.zeroOffsetGeneration = zOp.generation;
      } else {
        tlsRecorderFastState.zeroOffsetBuffer = VK_NULL_HANDLE;
        tlsRecorderFastState.zeroOffsetGeneration = 0;
      }
    }
    offsetTableIndex = tlsRecorderFastState.zeroOffsetStagedIndex;
    if (offsetTableIndex < 0) return fail("operand element-offset table allocation failed: " + lastRecordFailureReason_);
  } else {
    std::vector<uint8_t> offsetTableBytes(arguments.size() * sizeof(int64_t), 0);
    if (!allZeroOffsets) {
      for (size_t a = 0; a < argumentOffsetSources.size(); ++a) {
        const int64_t value = static_cast<int64_t>(argumentOffsetSources[a].currentElementOffset);
        std::memcpy(offsetTableBytes.data() + a * sizeof(int64_t), &value, sizeof(int64_t));
      }
    }
    offsetTableIndex = allocateStagedBuffer(std::move(offsetTableBytes));
    if (offsetTableIndex < 0) return fail("operand element-offset table allocation failed: " + lastRecordFailureReason_);
    if (!vulkanIsEagerCaptureHint()) {
      OperandOffsetTable offsetTable;
      offsetTable.stagedBufferIndex = static_cast<size_t>(offsetTableIndex);
      offsetTable.sources = std::move(argumentOffsetSources);
      offsetTables_.push_back(std::move(offsetTable));
    }
  }

  int stftParamsStagedIndex = -1;
  if (fusedStft) {
    std::vector<uint8_t> paramBytes(sizeof(stftParams), 0);
    std::memcpy(paramBytes.data(), stftParams, sizeof(stftParams));
    stftParamsStagedIndex = allocateStagedBuffer(std::move(paramBytes));
    if (stftParamsStagedIndex < 0) {
      return fail("stft parameter table allocation failed: " + lastRecordFailureReason_);
    }
  }

  VulkanDirectGgmlQmatmulPlan ggmlCollapsedPlan;
  const bool collapsedGgmlQmatmul =
      !fusedStft && dispatch.kind == kernelspec::RowProgramKind::ROW_GRAPH &&
      dispatch.slot.opName == "ggml_qmatmul" &&
      planVulkanDirectGgmlQmatmulCollapsed(dispatch, stages, carried.device, /*isRangeProducer=*/false,
                                           ggmlCollapsedPlan);

  // Stage scratch: recorder-owned device intermediates the stages exchange,
  // allocated once for the program. Fused single-dispatch STFT and collapsed
  // direct-dequant ggml_qmatmul need zero ROW_GRAPH intermediate scratch buffers.
  const bool skipAllScratch = fusedStft || collapsedGgmlQmatmul;
  std::vector<int> scratchIndices(skipAllScratch ? 0 : stages.scratch.size(), -1);
  std::vector<std::string> scratchTypes(skipAllScratch ? 0 : stages.scratch.size());
  if (!skipAllScratch) {
    scratchBindings_.reserve(scratchBindings_.size() + stages.scratch.size());
    for (size_t b = 0; b < stages.scratch.size(); ++b) {
      const kernelspec::KernelScratch& scratch = stages.scratch[b];
      const std::string element = elementOf(scratch.type);
      if (element.empty() || scratch.elements < 0)
        return reject("Vulkan stores no " + DataTypeUtils::asString(scratch.type) + " scratch of " +
                      std::to_string(scratch.elements) + " elements");
      scratchTypes[b] = mlirContiguousMemrefBody({scratch.elements}, element);
      if (scratch.elements == 0) continue;
      const VkDeviceSize bytes =
          static_cast<VkDeviceSize>(scratch.elements) * static_cast<VkDeviceSize>(DataTypeUtils::sizeOfElement(scratch.type));
      const bool keepPrivateForCompaction =
          dispatch.compaction.kind != kernelspec::KernelSpec::CompactionKind::NONE;
      scratchIndices[b] = keepPrivateForCompaction
          ? allocateScratchBuffer(bytes, /*readBeforeWrite=*/false)
          : allocateReusableScratchBuffer(b, bytes, /*readBeforeWrite=*/false);
      if (scratchIndices[b] < 0) return fail("scratch " + std::to_string(b) + " allocation failed: " +
                                             lastRecordFailureReason_);
    }
  }

  // ADR-0144/G1: a compaction dispatch's true-count scratch element
  // (kernelspec::compactionTotalScratch) addresses directly into
  // scratchIndices[] above, the same way Triton's/NVRTC's/PTX's compile-time
  // recording does into their own scratch vectors -- this op is never fused
  // (compaction admission requires a single-member dispatch), so no
  // scratchBase offset applies. VulkanCompactionCountReader
  // (VulkanGraphBackend.cpp) reads this back post-replay through
  // compactionTotalScratchForSlot().
  if (!fusedStft && dispatch.compaction.kind != kernelspec::KernelSpec::CompactionKind::NONE) {
    const kernelspec::CompactionTotalScratch total = kernelspec::compactionTotalScratch(dispatch.compaction);
    if (total.valid && total.buffer >= 0 && static_cast<size_t>(total.buffer) < scratchIndices.size() &&
        scratchIndices[static_cast<size_t>(total.buffer)] >= 0) {
      const size_t byteOffset = static_cast<size_t>(total.element) *
                                DataTypeUtils::sizeOfElement(stages.scratch[static_cast<size_t>(total.buffer)].type);
      compactionTotalScratchBySlot_[runtimeSlotIndex] =
          std::make_pair(scratchIndices[static_cast<size_t>(total.buffer)], byteOffset);
    }
  }

  // ── One dispatch per launch-order entry ───────────────────────────────────
  // kernelspec::stageLaunchOrder expands every KernelStages::loops range
  // `trips` times (LaneTableTraits::stageLoops). A repeated stage re-records
  // its dispatch against the same pipeline (cached by module text) and the
  // same scratch bindings, so round r reads what round r-1 wrote.
  const kernelspec::DeviceProfile& device = carried.device;
  // Each stage this loop lowers fresh files its primitive record (kernelspec::rememberEmittedStage); a stage reused
  // from a cache tier emits nothing. With the scope open the last stage's lowering leaves the witness to the publish
  // after the loop, which knows every stage's tier (EmissionEvidence.h).
  kernelspec::LaneEmittedWitnessScope witnessScope;
  std::vector<std::string> stageTiers((fusedStft || collapsedGgmlQmatmul) ? 1 : stages.stages.size());
  bool reusedAnyStage = false;
  std::vector<size_t> launchOrder;
  if (fusedStft || collapsedGgmlQmatmul) {
    launchOrder = {0};
  } else {
    const std::string launchFailure = kernelspec::stageLaunchOrder(stages, launchOrder);
    if (!launchFailure.empty()) return fail(launchFailure);
  }
  VulkanCausalConv1dPlan causalConvPlan;
  const bool fusedCausalConv = !fusedStft && !collapsedGgmlQmatmul &&
                               planVulkanCausalConv1d(dispatch, stages, device, causalConvPlan);
  if (fusedCausalConv) {
    launchOrder = {0};
    stageTiers.assign(1, std::string());
  }
  std::vector<uint8_t> stageDigested((fusedStft || collapsedGgmlQmatmul) ? 1 : stages.stages.size(), 0);
  // Memoize per-unique-stage compiled pipeline and projected bindings across
  // launchOrder so repeated ROW_GRAPH loop stages (e.g. skipgram/cbow) encode
  // the carrier and acquire the pipeline once per unique stage instead of once
  // per unrolled loop trip.
  struct PreparedStage {
    bool ready = false;
    VulkanResolvedPipeline resolved;
    std::vector<OperandBinding*> capturedOperands;
    std::vector<uint8_t> capturedWrites;
    uint32_t groupX = 1;
    std::string pipelineKey;
    std::string label;
  };
  const auto tAfterBind = timingDiag ? RecClock::now() : RecClock::time_point{};
  double opCanonUs = 0.0;
  double opStageUs = 0.0;
  std::vector<PreparedStage> preparedStages((fusedStft || collapsedGgmlQmatmul) ? 1 : stages.stages.size());
  ContentDigest programArtifact;
  size_t programArtifactParts = 0;
  std::string singleArtifactId;
  auto addProgramArtifactPart = [&](const std::string& id) {
    if (programArtifactParts == 0) {
      singleArtifactId = id;
      programArtifactParts = 1;
      return;
    }
    if (programArtifactParts == 1) {
      const std::string first = std::to_string(singleArtifactId.size()) + ":" + singleArtifactId;
      programArtifact.update(first.data(), first.size());
    }
    const std::string part = std::to_string(id.size()) + ":" + id;
    programArtifact.update(part.data(), part.size());
    ++programArtifactParts;
  };
  bool reusedEveryStage = true;
  bool recordedAnyStage = false;
  for (size_t entry = 0; entry < launchOrder.size(); ++entry) {
    const size_t s = launchOrder[entry];
    if (fusedStft && s == 0) {
      std::vector<OperandBinding*> stftOperands = arguments;
      stftOperands.push_back(&stagedBuffers_[static_cast<size_t>(stftParamsStagedIndex)].operand);
      stftOperands.push_back(&stagedBuffers_[static_cast<size_t>(offsetTableIndex)].operand);
      std::vector<uint8_t> stftWrites = argumentWrites;
      stftWrites.push_back(0);
      stftWrites.push_back(0);

      kernelspec::SlotDescriptor stftCarrier = carried;
      const size_t nIn = stftCarrier.inputs.size();
      const LongType canonFrame = nIn > 2 ? 16 : 256;
      const bool onesided = stftCarrier.iArgs.empty() ? true : (stftCarrier.iArgs[0] != 0);
      const LongType canonBins = onesided ? (canonFrame / 2 + 1) : canonFrame;
      stftCarrier.inputs[0].shape = {1, canonFrame};
      stftCarrier.inputs[0].strides = {canonFrame, 1};
      stftCarrier.inputs[0].order = 'c';
      stftCarrier.inputs[1].shape = {1};
      stftCarrier.inputs[1].strides = {1};
      stftCarrier.inputs[1].order = 'c';
      if (nIn > 2) {
        stftCarrier.inputs[2].shape = {canonFrame};
        stftCarrier.inputs[2].strides = {1};
        stftCarrier.inputs[2].order = 'c';
      }
      if (nIn > 3) {
        stftCarrier.inputs[3].shape = {1};
        stftCarrier.inputs[3].strides = {1};
        stftCarrier.inputs[3].order = 'c';
      }
      for (auto& inp : stftCarrier.inputs) {
        inp.valuesKnown = false;
        inp.values.clear();
        inp.keyedRangeKnown = false;
        inp.keyedMin = 0;
        inp.keyedMax = 0;
      }
      stftCarrier.outputs[0].shape = {1, 1, canonBins, 2};
      stftCarrier.outputs[0].strides = {canonBins * 2, canonBins * 2, 2, 1};
      stftCarrier.outputs[0].order = 'c';

      std::vector<std::string> stftCarrierTypes;
      stftCarrierTypes.reserve(stftOperands.size());
      for (const auto& inp : dispatch.slot.inputs) {
        stftCarrierTypes.push_back(mlirContiguousMemrefBody({1}, elementOf(inp.type)));
      }
      for (const auto& out : dispatch.slot.outputs) {
        stftCarrierTypes.push_back(mlirContiguousMemrefBody({1}, elementOf(out.type)));
      }
      stftCarrierTypes.push_back(mlirContiguousMemrefBody({12}, "i32"));
      stftCarrierTypes.push_back(offsetTableType);

      const std::string stftEncoded = vulkanEncodeSlotDescriptor(stftCarrier);
      const std::string stftMod = kernelspec::spirvRowDispatchCarrier(stftCarrierTypes, stftEncoded, 1000);
      if (stftMod.empty()) return fail("stft fused kernel has empty carrier");
      const auto tStage0 = timingDiag ? RecClock::now() : RecClock::time_point{};
      declaredDispatchWrites_ = &stftWrites;
      VulkanResolvedPipeline compiled;
      const bool ok = recordCarrierStageDispatch(
          "stage 0 stft_fused", "rowdispatch:stft:fused", stftMod,
          static_cast<uint32_t>(stftGridX), 1u, stftOperands, 1u, &compiled);
      declaredDispatchWrites_ = nullptr;
      if (timingDiag) {
        opStageUs += std::chrono::duration<double, std::micro>(RecClock::now() - tStage0).count();
      }
      if (!ok) return fail(lastRecordFailureReason_);
      if (compiled.artifactIdentity.empty()) return fail("successful pipeline has no device artifact identity");
      addProgramArtifactPart(compiled.artifactIdentity);
      stageDigested[0] = 1;
      stageTiers[0] = compiled.cacheTier;
      reusedAnyStage = reusedAnyStage || compiled.cacheReused;
      reusedEveryStage = reusedEveryStage && compiled.cacheReused;
      recordedAnyStage = true;
      continue;
    }
    if (collapsedGgmlQmatmul) {
      std::vector<OperandBinding*> ggmlOperands = arguments;
      ggmlOperands.push_back(&stagedBuffers_[static_cast<size_t>(offsetTableIndex)].operand);
      std::vector<std::string> ggmlTypes = argumentTypes;
      ggmlTypes.push_back(offsetTableType);
      std::vector<uint8_t> ggmlWrites = argumentWrites;
      ggmlWrites.push_back(0);
      if (ggmlCollapsedPlan.quantType == 8 && (ggmlCollapsedPlan.k % 4) == 0 &&
          dispatch.slot.inputs.size() >= 2 && ggmlOperands.size() >= 2) {
        OperandOffsetTable* activeOffsetTable =
            (!vulkanIsEagerCaptureHint() && !offsetTables_.empty()) ? &offsetTables_.back() : nullptr;
        auto curOff = [&](size_t idx) -> LongType {
          if (activeOffsetTable != nullptr) {
            return idx < activeOffsetTable->sources.size() ? activeOffsetTable->sources[idx].currentElementOffset : -1;
          }
          return idx < argumentOffsetSources.size() ? argumentOffsetSources[idx].currentElementOffset : -1;
        };
        auto tryRetypeGgmlArg = [&](size_t idx, int64_t alignElems, VkDeviceSize vecBytes, const char* vecElemStr) {
          OperandBinding* op = ggmlOperands[idx];
          const LongType off = curOff(idx);
          if (op == nullptr || op->bytes < vecBytes || (op->bytes % vecBytes) != 0 ||
              (op->exactLenBytes % vecBytes) != 0 || off < 0 || (off % alignElems) != 0) {
            return false;
          }
          ggmlTypes[idx] = mlirContiguousMemrefBody({static_cast<LongType>(op->bytes / vecBytes)}, vecElemStr);
          if (activeOffsetTable != nullptr && idx < activeOffsetTable->sources.size()) {
            activeOffsetTable->sources[idx].requiredOffsetAlign =
                std::max<uint8_t>(activeOffsetTable->sources[idx].requiredOffsetAlign,
                                  static_cast<uint8_t>(alignElems));
          }
          return true;
        };
        // Retype aligned Q4_K weights (i8 -> vector<2xi32> on 16-lane Mali subgroups for
        // 1 contiguous 128B warp burst, or i32 on 32-lane GPUs), and activations (f16/f32
        // -> vector<4x...>) for 4x fewer activation LSU loads.
        const bool preferVec2I32 = (carried.device.subgroups && carried.device.subgroupSize == 16);
        const bool retypedW = (preferVec2I32 && tryRetypeGgmlArg(1, 8, 8, "vector<2xi32>")) ||
                              tryRetypeGgmlArg(1, 4, 4, "i32");
        if (retypedW) {
          const DataType actDt = dispatch.slot.inputs[0].type;
          if (actDt == DataType::HALF && carried.device.fp16 && carried.device.storage16) {
            tryRetypeGgmlArg(0, 4, 8, "vector<4xf16>");
          } else if (actDt == DataType::FLOAT32) {
            tryRetypeGgmlArg(0, 4, 16, "vector<4xf32>");
          }
        }
      }
      const std::string ggmlMod =
          vulkanRowDispatchCarrier(ggmlTypes, carried, kVulkanGgmlQmatmulCollapsedStageCode);
      if (ggmlMod.empty()) return fail("collapsed ggml_qmatmul kernel has empty carrier");
      const auto tStage0 = timingDiag ? RecClock::now() : RecClock::time_point{};
      declaredDispatchWrites_ = &ggmlWrites;
      VulkanResolvedPipeline compiled;
      const bool ok = recordCarrierStageDispatch(
          "stage 0 ggml_qmatmul_direct", "rowdispatch:ggml_qmatmul:direct", ggmlMod,
          static_cast<uint32_t>(ggmlCollapsedPlan.gridX), 1u, ggmlOperands, 1u, &compiled);
      declaredDispatchWrites_ = nullptr;
      if (timingDiag) {
        opStageUs += std::chrono::duration<double, std::micro>(RecClock::now() - tStage0).count();
      }
      if (!ok) return fail(lastRecordFailureReason_);
      if (compiled.artifactIdentity.empty()) return fail("successful pipeline has no device artifact identity");
      addProgramArtifactPart(compiled.artifactIdentity);
      stageDigested[0] = 1;
      stageTiers[0] = compiled.cacheTier;
      reusedAnyStage = reusedAnyStage || compiled.cacheReused;
      reusedEveryStage = reusedEveryStage && compiled.cacheReused;
      recordedAnyStage = true;
      continue;
    }
    const kernelspec::KernelStage& stage = stages.stages[s];
    // A stage of no rows writes no element (an empty output of a multi-output program) and opens no kernel
    // (SpirvSimtLane::beginKernel), so it records no dispatch: the lane's own emission probe skips it and the JIT
    // launch loop does (JitGraphBackendCommon.cu).
    if (stage.rows == 0) {
      stageTiers[s] = "no launch: the stage has 0 rows";
      continue;
    }
    if (preparedStages[s].ready) {
      const PreparedStage& p = preparedStages[s];
      const auto* savedWrites = declaredDispatchWrites_;
      declaredDispatchWrites_ = &p.capturedWrites;
      if (handle_ != nullptr && DSP_DIAG_ENABLED(TIMING)) {
        const std::string lbl = tlsVulkanProfileLabelOverride_.empty() ? p.pipelineKey
                                                                       : tlsVulkanProfileLabelOverride_;
        if (tlsVulkanWavefront.recorder == this) {
          tlsVulkanWavefront.pendingLabel = lbl;
          tlsVulkanWavefront.hasPendingLabel = true;
        } else {
          handle_->setNextDispatchLabel(lbl);
        }
      }
      tlsVulkanProfileLabelOverride_.clear();
      const bool recorded = recordDispatch(p.resolved.pipeline, p.resolved.layout, p.resolved.descSetLayout,
                                           p.resolved.descriptorBindings, p.capturedOperands, p.groupX, 1u, 1u,
                                           p.resolved.bufferAddresses);
      declaredDispatchWrites_ = savedWrites;
      if (!recorded) return fail(p.label + ": recordDispatch failed: " + lastRecordFailureReason_);
      recordedAnyStage = true;
      continue;
    }
    std::vector<OperandBinding*> operands = arguments;
    std::vector<std::string> types = argumentTypes;
    std::vector<uint8_t> writes = argumentWrites;
    for (int buffer : stage.scratch) {
      if (buffer < 0 || static_cast<size_t>(buffer) >= stages.scratch.size())
        return fail("stage " + std::to_string(s) + " binds scratch " + std::to_string(buffer) + " of " +
                    std::to_string(stages.scratch.size()));
      const int index = scratchIndices[static_cast<size_t>(buffer)];
      OperandBinding* scratch = index >= 0 ? &scratchBindings_[static_cast<size_t>(index)] : placeholderBinding();
      if (scratch == nullptr) return fail("binding empty scratch failed: " + lastRecordFailureReason_);
      operands.push_back(scratch);
      types.push_back(scratchTypes[static_cast<size_t>(buffer)]);
      writes.push_back(index >= 0 ? 1 : 0);
    }
    // Trailing element-offset table (see above): the LAST argument of every
    // stage, after that stage's own scratch, so VulkanOpLowerings'
    // bindArguments() can always find it at arguments_.back() regardless of
    // how much scratch a given stage binds.
    operands.push_back(&stagedBuffers_[static_cast<size_t>(offsetTableIndex)].operand);
    types.push_back(offsetTableType);
    writes.push_back(0);
    kernelspec::SlotDescriptor carrierSlot;
    std::vector<std::string> carrierTypes;
    std::string carrierEncodedSlotStorage;
    const std::string* carrierEncodedSlotPtr = &carrierEncodedSlotStorage;
    const auto tCanon0 = timingDiag ? RecClock::now() : RecClock::time_point{};
    bool useCanonicalCarrier = false;
    bool hitCanonicalCache = false;
    if (s == 0 && allBackingNarrow && activeRecordDispatch.hasDynamicCanonical) {
      useCanonicalCarrier = true;
      carrierEncodedSlotPtr = &activeRecordDispatch.dynamicCanonicalEncodedSlot;
      applyCanonicalizedCarrierTypes(types, argumentCanonicalizable, /*canonicalizeScratchArg=*/false, carrierTypes);
      hitCanonicalCache = true;
    } else if (activeRecordDispatch.carriedRef != nullptr) {
      const auto& cref = *activeRecordDispatch.carriedRef;
      std::lock_guard<std::mutex> cl(cref.canonicalMutex);
      for (const auto& ce : cref.canonicalStages) {
        if (ce.stageIndex == s && ce.allBackingNarrow == allBackingNarrow) {
          useCanonicalCarrier = ce.eligible;
          if (ce.eligible) {
            carrierEncodedSlotStorage = ce.encodedSlot;
            applyCanonicalizedCarrierTypes(types, argumentCanonicalizable, ce.canonicalizeScratchArg, carrierTypes);
          }
          hitCanonicalCache = true;
          break;
        }
      }
    }
    if (!hitCanonicalCache) {
      useCanonicalCarrier = canonicalizeRuntimeExtentsCarrier(
          carried, dispatch, kernel, stages, s, tables.traits(tables.accessor), types,
          argumentCanonicalizable, allBackingNarrow, carrierSlot, carrierTypes, &carrierEncodedSlotStorage);
      if (activeRecordDispatch.carriedRef != nullptr) {
        const auto& cref = *activeRecordDispatch.carriedRef;
        CachedCanonicalStage ce;
        ce.stageIndex = s;
        ce.allBackingNarrow = allBackingNarrow;
        ce.eligible = useCanonicalCarrier;
        ce.canonicalizeScratchArg =
            useCanonicalCarrier && dispatch.kind == kernelspec::RowProgramKind::DENSE_RECURRENCE &&
            !stage.scratch.empty();
        if (useCanonicalCarrier) {
          ce.encodedSlot = carrierEncodedSlotStorage;
        }
        std::lock_guard<std::mutex> cl(cref.canonicalMutex);
        bool exists = false;
        for (const auto& prev : cref.canonicalStages) {
          if (prev.stageIndex == s && prev.allBackingNarrow == allBackingNarrow) {
            exists = true;
            break;
          }
        }
        if (!exists && cref.canonicalStages.size() < 8u) {
          cref.canonicalStages.push_back(std::move(ce));
        }
      }
      int storeConvTileTier = -1;
      const bool storeConvOk =
          describedDispatch.kind == kernelspec::RowProgramKind::CONVOLUTION &&
          computeConvCanonicalTileTier(
              describedDispatch.convolution, described.device, described,
              describedDispatch.convolution.expansion == kernelspec::ConvolutionExpansion::DECONV_GEMM_COL2IM &&
                  describedDispatch.shapeTableIArgs.size() == 2u &&
                  describedDispatch.shapeTableIArgs[0] == 3 &&
                  describedDispatch.shapeTableIArgs[1] == 5,
              storeConvTileTier);
      const bool storeKindOk =
          ((describedDispatch.kind == kernelspec::RowProgramKind::MAP &&
            describedDispatch.shapeTableIArgs.empty() &&
            describedDispatch.mapReadsShapeTableExtents && describedDispatch.map.admitted() &&
            !describedDispatch.map.indexRead.present && describedDispatch.map.outputs.size() == 1u) ||
           (describedDispatch.kind == kernelspec::RowProgramKind::FILL &&
            describedDispatch.shapeTableIArgs.empty() &&
            describedDispatch.fill.ok() && describedDispatch.fill.hasDefinedValue) ||
           (describedDispatch.kind == kernelspec::RowProgramKind::CAST &&
            describedDispatch.shapeTableIArgs.empty() &&
            describedDispatch.castPairs.size() == 1u) ||
           storeConvOk);
      if (s == 0 && allBackingNarrow && useCanonicalCarrier && canUseDynTemplate &&
          !dynTemplateKey.empty() && !activeRecordDispatch.hasDynamicCanonical &&
          describedDispatch.hasProgram() && describedDispatch.kernelStatusCode == 0 &&
          describedDispatch.randomDrawCount == 0 && describedDispatch.shiftedReads.empty() &&
          describedDispatch.integralScalarSources.empty() &&
          stages.stages.size() == 1u && stages.stages[0].lanes == 0 && stages.stages[0].scratch.empty() &&
          !stages.stages[0].rowExtents.empty() && kernel.shapeTableInput >= 0 &&
          kernel.statusRecordInput < 0 && kernel.outputs.size() == 1u &&
          kernel.inputs.size() == described.inputs.size() + describedDispatch.runtimeState.size() &&
          storeKindOk) {
        bool stateOk = true;
        for (size_t rs = 0; rs < describedDispatch.runtimeState.size(); ++rs) {
          const auto rc = kernelspec::runtimeStateContent(describedDispatch, rs);
          if (rc != kernelspec::RuntimeStateContent::SHAPE_TABLE &&
              rc != kernelspec::RuntimeStateContent::BOUND_WORDS) {
            stateOk = false;
            break;
          }
        }
        if (stateOk) {
          auto tmpl = std::make_shared<CachedDynamicExtentTemplate>();
          tmpl->describedDispatch = describedDispatch;
          tmpl->carried = carried;
          tmpl->dispatch = dispatch;
          tmpl->stages = stages;
          tmpl->kernel = kernel;
          tmpl->hasCanonical = true;
          tmpl->convTileTier = storeConvTileTier;
          tmpl->canonicalEncodedSlot = carrierEncodedSlotStorage;
          auto& tCache = dynamicExtentTemplateCache();
          std::lock_guard<std::mutex> lock(tCache.mutex);
          if (tCache.oracleStamp == dispatchOracleStamp) {
            if (tCache.entries.size() >= kMaxCarriedDispatchCacheEntries) tCache.entries.clear();
            auto& bucket = tCache.entries[dynTemplateKey];
            bool dup = false;
            for (const auto& existing : bucket) {
              if (existing && existing->convTileTier == storeConvTileTier) {
                dup = true;
                break;
              }
            }
            if (!dup && bucket.size() < 4u) {
              bucket.push_back(std::move(tmpl));
              gDynamicTemplateCacheVersion.fetch_add(1, std::memory_order_release);
            }
          }
        }
      }
    }
    const std::string& carrierEncodedSlot = *carrierEncodedSlotPtr;
    const auto tCanon1 = timingDiag ? RecClock::now() : RecClock::time_point{};
    if (timingDiag) {
      opCanonUs += std::chrono::duration<double, std::micro>(tCanon1 - tCanon0).count();
    }

    // Wave 11C + Wave 103: 3-micro-stage dynamic lstmLayer (16x16x32 tiled X@Wx GEMM across all SMs,
    // persistent coherent Wh pre-pack when Wh is an external/frozen weight, then unit-stride coalesced
    // Wh-only recurrence).
    int64_t lstmWxElems = 0, lstmWhElems = 0, lstmWxGridX = 0, lstmWhGridX = 0;
    int64_t lstmRecurGridX = 0, lstmRecurBlockSize = 0, lstmWhArgIdx = -1;
    if (s == 0 && !fusedCausalConv && launchOrder.size() == 1 &&
        planVulkanDynamicLstmPrecompute(dispatch, stages, s, device,
                                        lstmWxElems, lstmWhElems, lstmWxGridX, lstmWhGridX,
                                        lstmRecurGridX, lstmRecurBlockSize, lstmWhArgIdx)) {
      int64_t lstmStepGridX = 0, lstmStateElems = 0, lstmStepSeqLen = 0;
      const bool useStepRecur =
          !vulkanIsEagerCaptureHint() &&
          planVulkanDynamicLstmStepRecur(dispatch, stages, s, device,
                                         lstmStepGridX, lstmStateElems, lstmStepSeqLen);
      scratchBindings_.reserve(scratchBindings_.size() + (useStepRecur ? 3u : 2u));
      const int wxProjIdx = allocateScratchBuffer(
          static_cast<VkDeviceSize>(lstmWxElems) * sizeof(float), /*readBeforeWrite=*/false);
      if (wxProjIdx < 0) return fail("lstm wxProj scratch allocation failed: " + lastRecordFailureReason_);
      const int whTransIdx = allocateScratchBuffer(
          static_cast<VkDeviceSize>(lstmWhElems) * sizeof(float), /*readBeforeWrite=*/false);
      if (whTransIdx < 0) return fail("lstm whTrans scratch allocation failed: " + lastRecordFailureReason_);
      int stepStateIdx = -1;
      std::vector<int> stepStagedIndices;
      if (useStepRecur) {
        stepStateIdx = allocateScratchBuffer(
            static_cast<VkDeviceSize>(lstmStateElems) * sizeof(float), /*readBeforeWrite=*/false);
        if (stepStateIdx < 0) return fail("lstm stepState scratch allocation failed: " + lastRecordFailureReason_);
        stepStagedIndices.reserve(static_cast<size_t>(lstmStepSeqLen));
        for (int64_t stepT = 0; stepT < lstmStepSeqLen; ++stepT) {
          std::vector<uint8_t> stepBytes(sizeof(int32_t), 0);
          const int32_t tVal = static_cast<int32_t>(stepT);
          std::memcpy(stepBytes.data(), &tVal, sizeof(int32_t));
          const int idx = allocateStagedBuffer(std::move(stepBytes));
          if (idx < 0) return fail("lstm step index staged buffer allocation failed: " + lastRecordFailureReason_);
          stepStagedIndices.push_back(idx);
        }
      }

      size_t whBindingIndex = SIZE_MAX;
      if (!vulkanIsEagerCaptureHint() && lstmWhArgIdx >= 0 &&
          static_cast<size_t>(lstmWhArgIdx) < arguments.size()) {
        const OperandBinding* whOp = arguments[static_cast<size_t>(lstmWhArgIdx)];
        if (whOp != nullptr && !whOp->writtenBySegment && whOp->dataBuffer != nullptr) {
          for (size_t bi = 0; bi < bindings_.size(); ++bi) {
            if (&bindings_[bi] == whOp) {
              whBindingIndex = bi;
              break;
            }
          }
        }
      }
      const bool persistWhPack = (whBindingIndex != SIZE_MAX);

      std::vector<OperandBinding*> extOperands = operands;
      for (size_t si = 0; si < stage.scratch.size(); ++si) {
        const int idx = scratchIndices[static_cast<size_t>(stage.scratch[si])];
        if (idx >= 0) extOperands[arguments.size() + si] = &scratchBindings_[static_cast<size_t>(idx)];
      }
      // Refresh offsetOp after stagedBuffers_ allocations above so the pointer cannot be invalidated.
      OperandBinding* offsetOp = &stagedBuffers_[static_cast<size_t>(offsetTableIndex)].operand;
      std::vector<std::string> extTypes = types;
      std::vector<std::string> extCarrierTypes = carrierTypes;
      extOperands.pop_back();
      extOperands.push_back(&scratchBindings_[static_cast<size_t>(wxProjIdx)]);
      extOperands.push_back(&scratchBindings_[static_cast<size_t>(whTransIdx)]);
      extOperands.push_back(offsetOp);

      const std::string offType = extTypes.back();
      extTypes.pop_back();
      extTypes.push_back(mlirContiguousMemrefBody({lstmWxElems}, "f32"));
      extTypes.push_back(mlirContiguousMemrefBody({lstmWhElems}, "f32"));
      extTypes.push_back(offType);

      if (useCanonicalCarrier && !extCarrierTypes.empty()) {
        const std::string cOffType = extCarrierTypes.back();
        extCarrierTypes.pop_back();
        extCarrierTypes.push_back(mlirContiguousMemrefBody({1}, "f32"));
        extCarrierTypes.push_back(mlirContiguousMemrefBody({1}, "f32"));
        extCarrierTypes.push_back(cOffType);
      }

      const size_t wxArgIdx = extOperands.size() - 3;
      const size_t whArgIdx = extOperands.size() - 2;
      const size_t offArgIdx = extOperands.size() - 1;
      std::vector<uint8_t> wxWrites(extOperands.size(), 0);
      wxWrites[wxArgIdx] = 1;
      std::vector<uint8_t> whWrites(extOperands.size(), 0);
      whWrites[whArgIdx] = 1;
      std::vector<uint8_t> recurWrites = writes;
      const uint8_t offW = recurWrites.back();
      recurWrites.pop_back();
      recurWrites.push_back(0);
      recurWrites.push_back(0);
      recurWrites.push_back(offW);

      // Exact per-micro-stage read masks: wx_proj (stage 100) and wh_pack
      // (stage 101) only read input operands + offsetTable and write their own
      // scratch buffer; they never touch outputs, stage scratch, or each
      // other's scratch buffer, allowing full overlap across stages and
      // parallel BiLSTM directions.
      std::vector<uint8_t> wxReads(extOperands.size(), 0);
      std::vector<uint8_t> whReads(extOperands.size(), 0);
      std::vector<uint8_t> recurReads(extOperands.size(), 0);
      for (size_t i = 0; i < arguments.size(); ++i) {
        if (argumentWrites[i] == 0) {
          wxReads[i] = 1;
          whReads[i] = 1;
          recurReads[i] = 1;
        }
      }
      wxReads[offArgIdx] = 1;
      whReads[offArgIdx] = 1;
      recurReads[wxArgIdx] = 1;
      recurReads[whArgIdx] = 1;
      recurReads[offArgIdx] = 1;

      struct LstmMicroStage {
        size_t stageCode;
        const char* suffix;
        int64_t gridX;
        std::vector<uint8_t>* writeMask;
        std::vector<uint8_t>* readMask;
        bool captureAsPrepack;
      };
      const LstmMicroStage preStages[3] = {
          {100u, "wx_proj", lstmWxGridX, &wxWrites, &wxReads, false},
          {101u, "wh_pack", lstmWhGridX, &whWrites, &whReads, persistWhPack},
          {102u, "recur", lstmRecurGridX, &recurWrites, &recurReads, false},
      };
      const size_t numDirectStages = useStepRecur ? 2u : 3u;
      for (size_t mi = 0; mi < numDirectStages; ++mi) {
        const LstmMicroStage& ms = preStages[mi];
        std::shared_ptr<const std::string> msModPtr;
        std::string msModStorage;
        if (useCanonicalCarrier) {
          msModPtr = cachedCanonicalCarrierMlir(extCarrierTypes, carrierEncodedSlot, ms.stageCode);
        } else {
          msModStorage = vulkanRowDispatchCarrier(extTypes, carried, ms.stageCode);
        }
        const std::string& msMod = useCanonicalCarrier ? *msModPtr : msModStorage;
        if (msMod.empty()) return fail("lstm micro-stage " + std::string(ms.suffix) + " has empty carrier");
        const std::string msLabel = std::string("stage 0 ") + ms.suffix;
        const std::string msKey = "rowdispatch:" + kernel.name + ":" + ms.suffix;
        declaredDispatchWrites_ = ms.writeMask;
        tlsDeclaredDispatchReads_ = ms.readMask;
        VulkanPrepackDispatch prepackItem;
        if (ms.captureAsPrepack) {
          prepackItem.weightBindingIndex = whBindingIndex;
          tlsPrepackCaptureTarget_ = &prepackItem;
        }
        VulkanResolvedPipeline compiled;
        const bool ok = recordCarrierStageDispatch(
            msLabel, msKey, msMod, static_cast<uint32_t>(ms.gridX), 1u, extOperands, 1u, &compiled);
        tlsPrepackCaptureTarget_ = nullptr;
        declaredDispatchWrites_ = nullptr;
        tlsDeclaredDispatchReads_ = nullptr;
        if (!ok) return fail(lastRecordFailureReason_);
        if (ms.captureAsPrepack) {
          registerPrepackDispatch(this, prepackItem, 0u);
        }
        if (compiled.artifactIdentity.empty()) return fail("successful pipeline has no device artifact identity");
        addProgramArtifactPart(compiled.artifactIdentity);
        stageTiers[s] = compiled.cacheTier;
        reusedAnyStage = reusedAnyStage || compiled.cacheReused;
        reusedEveryStage = reusedEveryStage && compiled.cacheReused;
      }
      if (useStepRecur) {
        std::vector<OperandBinding*> stepOperands = extOperands;
        stepOperands.pop_back();
        stepOperands.push_back(&scratchBindings_[static_cast<size_t>(stepStateIdx)]);
        stepOperands.push_back(&stagedBuffers_[static_cast<size_t>(stepStagedIndices[0])].operand);
        stepOperands.push_back(offsetOp);

        std::vector<std::string> stepTypes = extTypes;
        stepTypes.pop_back();
        stepTypes.push_back(mlirContiguousMemrefBody({lstmStateElems}, "f32"));
        stepTypes.push_back(mlirContiguousMemrefBody({1}, "i32"));
        stepTypes.push_back(offType);

        std::vector<std::string> stepCarrierTypes = extCarrierTypes;
        if (useCanonicalCarrier && !stepCarrierTypes.empty()) {
          const std::string cOffType = stepCarrierTypes.back();
          stepCarrierTypes.pop_back();
          stepCarrierTypes.push_back(mlirContiguousMemrefBody({1}, "f32"));
          stepCarrierTypes.push_back(mlirContiguousMemrefBody({1}, "i32"));
          stepCarrierTypes.push_back(cOffType);
        }

        const size_t stepIdxArgIdx = stepOperands.size() - 2;
        const size_t stepOffArgIdx = stepOperands.size() - 1;
        std::vector<uint8_t> stepWrites = recurWrites;
        stepWrites.pop_back();
        stepWrites.push_back(1);
        stepWrites.push_back(0);
        stepWrites.push_back(offW);
        std::vector<uint8_t> stepReads = recurReads;
        stepReads.pop_back();
        stepReads.push_back(1);
        stepReads.push_back(1);
        stepReads.push_back(1);
        stepReads[stepOffArgIdx] = 1;

        std::shared_ptr<const std::string> stepModPtr;
        std::string stepModStorage;
        if (useCanonicalCarrier) {
          stepModPtr = cachedCanonicalCarrierMlir(stepCarrierTypes, carrierEncodedSlot, 103u);
        } else {
          stepModStorage = vulkanRowDispatchCarrier(stepTypes, carried, 103u);
        }
        const std::string& stepMod = useCanonicalCarrier ? *stepModPtr : stepModStorage;
        if (stepMod.empty()) return fail("lstm micro-stage recur_step has empty carrier");
        const std::string stepLabel = "stage 0 recur_step";
        const std::string stepKey = "rowdispatch:" + kernel.name + ":recur_step";

        for (int64_t stepT = 0; stepT < lstmStepSeqLen; ++stepT) {
          stepOperands[stepIdxArgIdx] = &stagedBuffers_[static_cast<size_t>(stepStagedIndices[static_cast<size_t>(stepT)])].operand;
          declaredDispatchWrites_ = &stepWrites;
          tlsDeclaredDispatchReads_ = &stepReads;
          VulkanResolvedPipeline compiled;
          const bool ok = recordCarrierStageDispatch(
              stepLabel, stepKey, stepMod, static_cast<uint32_t>(lstmStepGridX), 1u, stepOperands, 1u, &compiled);
          declaredDispatchWrites_ = nullptr;
          tlsDeclaredDispatchReads_ = nullptr;
          if (!ok) return fail(lastRecordFailureReason_);
          if (compiled.artifactIdentity.empty()) return fail("successful pipeline has no device artifact identity");
          if (stepT == 0) {
            addProgramArtifactPart(compiled.artifactIdentity);
          }
          stageTiers[s] = compiled.cacheTier;
          reusedAnyStage = reusedAnyStage || compiled.cacheReused;
          reusedEveryStage = reusedEveryStage && compiled.cacheReused;
        }
      }
      stageDigested[s] = 1;
      recordedAnyStage = true;
      continue;
    }

    // Wave 102 + Wave 103: 2-micro-stage dynamic conv1d weight pack (32x32/256T desktop, 16x16/64T V3D
    // bank-conflict-free transpose of ONNX [oC, iC, kW] weights -> contiguous [kW, iC, oC] f32 scratch,
    // then 100% unit-stride coalesced conv1d:packed). When W is an external/frozen weight within the
    // per-recorder persistent budget, w_pack runs once out-of-band in prepareReplayInputs() (0.000 ms
    // steady-state replay cost, unlocking small-oW decoder/flow layers too); otherwise falls back to
    // inline w_pack on L2-hot reusable scratch gated by oW reuse ratio.
    int64_t convWPackElems = 0, convWPackGridX = 0, convPackedGridX = 0;
    if (s == 0 && !fusedCausalConv && launchOrder.size() == 1 &&
        describedDispatch.kind == kernelspec::RowProgramKind::CONVOLUTION) {
      const size_t wArgIdx = static_cast<size_t>(describedDispatch.convolution.bindings.weights);
      const bool isEagerCapture = vulkanIsEagerCaptureHint();
      size_t wBindingIndex = SIZE_MAX;
      const OperandBinding* wOp = (wArgIdx < arguments.size()) ? arguments[wArgIdx] : nullptr;
      if (!isEagerCapture && wOp != nullptr && !wOp->writtenBySegment && wOp->dataBuffer != nullptr) {
        for (size_t bi = 0; bi < bindings_.size(); ++bi) {
          if (&bindings_[bi] == wOp) {
            wBindingIndex = bi;
            break;
          }
        }
      }
      const bool narrowSubgroupDev =
          (device.subgroupSize > 0 && device.subgroupSize <= 16) ||
          (!device.subgroups && device.subgroupSize == 0);
      const size_t maxPersistentPrepackBytes =
          narrowSubgroupDev ? (48ULL << 20) : (256ULL << 20);
      const size_t curPersistentBytes = (wBindingIndex != SIZE_MAX) ? getPrepackPersistentBytes(this) : 0u;
      bool usePersistentWPack = false;
      bool useEagerCachedWPack = false;
      bool skipWPackStage = false;
      bool admitConvWPack = false;
      std::shared_ptr<VulkanSharedScratchEntry> eagerWPackScratch;
      EagerWPackKey eagerWPackKey{};
      if (wBindingIndex != SIZE_MAX &&
          planVulkanDynamicConv1dWPack(describedDispatch, stages, s, device, /*persistentPrepack=*/true,
                                       convWPackElems, convWPackGridX, convPackedGridX)) {
        const size_t needBytes = static_cast<size_t>(convWPackElems) * sizeof(float);
        if (curPersistentBytes + needBytes <= maxPersistentPrepackBytes) {
          usePersistentWPack = true;
          admitConvWPack = true;
        }
      }
      if (!admitConvWPack && isEagerCapture && wOp != nullptr && !wOp->writtenBySegment &&
          wOp->dataBuffer != nullptr && wOp->specialToken != nullptr && wOp->generation != 0 &&
          wArgIdx < argumentOffsetSources.size() &&
          argumentOffsetSources[wArgIdx].currentElementOffset == 0 &&
          handle_->getDevice() != VK_NULL_HANDLE &&
          planVulkanDynamicConv1dWPack(describedDispatch, stages, s, device, /*persistentPrepack=*/true,
                                       convWPackElems, convWPackGridX, convPackedGridX)) {
        const VkDeviceSize needBytes = static_cast<VkDeviceSize>(convWPackElems) * sizeof(float);
        const VkDeviceSize maxSingleBytes = narrowSubgroupDev ? (16ULL << 20) : (64ULL << 20);
        const kernelspec::ConvolutionContract& cc = describedDispatch.convolution;
        const bool isDeconvOp = cc.expansion == kernelspec::ConvolutionExpansion::DECONV_GEMM_COL2IM;
        const size_t cAxis = cc.isNCHW ? 1u : (isDeconvOp ? 3u : 2u);
        const auto& xSlotOp = describedDispatch.slot.inputs[static_cast<size_t>(cc.bindings.data)];
        const auto& wSlotOp = describedDispatch.slot.inputs[wArgIdx];
        const auto& ySlotOp = describedDispatch.slot.outputs[0];
        if (needBytes > 0 && needBytes <= maxSingleBytes && wSlotOp.strides.size() <= 4u &&
            xSlotOp.shape.size() > cAxis && ySlotOp.shape.size() > cAxis) {
          VulkanExecutionStream* curStream = VulkanExecutionStream::currentOrDefault(handle_->getDeviceId());
          if (curStream != nullptr) {
            eagerWPackKey.logicalDevice = handle_->getDevice();
            eagerWPackKey.stream = curStream;
            eagerWPackKey.dataBuffer = wOp->dataBuffer;
            eagerWPackKey.specialToken = wOp->specialToken;
            eagerWPackKey.generation = wOp->generation;
            eagerWPackKey.writeTick = wOp->dataBuffer->lastWriteTick();
            eagerWPackKey.isDeconv = isDeconvOp ? 1u : 0u;
            eagerWPackKey.wFormat = cc.wFormat;
            eagerWPackKey.wType = static_cast<int32_t>(wSlotOp.type);
            eagerWPackKey.oC = ySlotOp.shape[cAxis];
            eagerWPackKey.iC = xSlotOp.shape[cAxis];
            eagerWPackKey.kW = isDeconvOp ? cc.kernel[1] : cc.kernel[0];
            for (size_t d = 0; d < wSlotOp.strides.size(); ++d) {
              eagerWPackKey.wStrides[d] = wSlotOp.strides[d];
            }
            eagerWPackKey.wPackBytes = needBytes;

            VulkanMemoryPool& pool = VulkanMemoryPool::getInstance();
            const VkDevice dev = handle_->getDevice();
            const int deviceId = handle_->getDeviceId();
            {
              auto& cache = eagerWPackCache();
              std::lock_guard<std::mutex> lock(cache.mutex);
              auto it = cache.byDevice.find(dev);
              if (it != cache.byDevice.end()) {
                for (auto& entry : it->second) {
                  if ((entry.committed || entry.pendingRecorder == this) &&
                      entry.key == eagerWPackKey && entry.scratch) {
                    VulkanAllocRecord rec{};
                    if (pool.queryRecord(entry.scratch->specialToken, rec) &&
                        rec.generation == entry.scratch->generation &&
                        rec.buffer == entry.scratch->buffer &&
                        rec.buffer != VK_NULL_HANDLE &&
                        rec.logicalDevice == dev &&
                        rec.deviceId == deviceId &&
                        rec.logicalSize >= needBytes) {
                      entry.lastUsedSeq = ++cache.seq;
                      eagerWPackScratch = entry.scratch;
                      skipWPackStage = true;
                      useEagerCachedWPack = true;
                      admitConvWPack = true;
                      break;
                    }
                  }
                }
              }
            }
            if (!admitConvWPack) {
              // Miss: prune dead source weights, enforce per-device LRU byte budget, and allocate persistent entry.
              const VkDeviceSize maxTotalBytes = narrowSubgroupDev ? (48ULL << 20) : (192ULL << 20);
              std::vector<std::shared_ptr<VulkanSharedScratchEntry>> evicted;
              {
                auto& cache = eagerWPackCache();
                std::lock_guard<std::mutex> lock(cache.mutex);
                auto& vec = cache.byDevice[dev];
                VkDeviceSize totalBytes = 0;
                for (size_t i = 0; i < vec.size();) {
                  VulkanAllocRecord srcRec{};
                  const bool srcAlive =
                      vec[i].key.specialToken != nullptr &&
                      pool.queryRecord(vec[i].key.specialToken, srcRec) &&
                      srcRec.generation == vec[i].key.generation &&
                      srcRec.logicalDevice == dev;
                  if (!srcAlive && vec[i].pendingRecorder == nullptr) {
                    evicted.push_back(std::move(vec[i].scratch));
                    vec[i] = std::move(vec.back());
                    vec.pop_back();
                  } else {
                    totalBytes += vec[i].key.wPackBytes;
                    ++i;
                  }
                }
                while (totalBytes + needBytes > maxTotalBytes) {
                  size_t victim = SIZE_MAX;
                  uint64_t oldestSeq = UINT64_MAX;
                  for (size_t i = 0; i < vec.size(); ++i) {
                    if (vec[i].committed && vec[i].pendingRecorder == nullptr &&
                        vec[i].lastUsedSeq < oldestSeq) {
                      oldestSeq = vec[i].lastUsedSeq;
                      victim = i;
                    }
                  }
                  if (victim == SIZE_MAX) break;
                  totalBytes -= vec[victim].key.wPackBytes;
                  evicted.push_back(std::move(vec[victim].scratch));
                  vec[victim] = std::move(vec.back());
                  vec.pop_back();
                }
              }
              evicted.clear();

              void* token = nullptr;
              try {
                token = pool.allocate(deviceId, needBytes);
              } catch (const std::exception&) {
                token = nullptr;
              }
              VulkanAllocRecord freshRec{};
              if (token != nullptr && pool.queryRecord(token, freshRec) &&
                  freshRec.buffer != VK_NULL_HANDLE &&
                  freshRec.logicalDevice == dev &&
                  freshRec.deviceId == deviceId &&
                  freshRec.logicalSize >= needBytes) {
                auto fresh = std::make_shared<VulkanSharedScratchEntry>();
                fresh->logicalDevice = dev;
                fresh->deviceId = deviceId;
                fresh->specialToken = token;
                fresh->generation = freshRec.generation;
                fresh->buffer = freshRec.buffer;
                fresh->capacityBytes = freshRec.logicalSize;
                eagerWPackScratch = fresh;
                {
                  auto& cache = eagerWPackCache();
                  std::lock_guard<std::mutex> lock(cache.mutex);
                  EagerWPackEntry ne;
                  ne.key = eagerWPackKey;
                  ne.scratch = std::move(fresh);
                  ne.pendingRecorder = this;
                  ne.committed = false;
                  ne.lastUsedSeq = ++cache.seq;
                  cache.byDevice[dev].push_back(std::move(ne));
                  gPendingEagerWPackCount.fetch_add(1, std::memory_order_release);
                }
                useEagerCachedWPack = true;
                admitConvWPack = true;
              } else if (token != nullptr) {
                pool.freeImmediate(token);
              }
            }
          }
        }
      }
      if (!admitConvWPack &&
          planVulkanDynamicConv1dWPack(describedDispatch, stages, s, device, /*persistentPrepack=*/false,
                                       convWPackElems, convWPackGridX, convPackedGridX)) {
        admitConvWPack = true;
      }
      if (admitConvWPack) {
        scratchBindings_.reserve(scratchBindings_.size() + 1);
        const VkDeviceSize wPackBytes = static_cast<VkDeviceSize>(convWPackElems) * sizeof(float);
        int wPackIdx = -1;
        if (useEagerCachedWPack && eagerWPackScratch) {
          scratchBindings_.emplace_back();
          wPackIdx = static_cast<int>(scratchBindings_.size() - 1);
          OperandBinding& resolved = scratchBindings_[static_cast<size_t>(wPackIdx)];
          resolved.specialToken = eagerWPackScratch->specialToken;
          resolved.generation = eagerWPackScratch->generation;
          resolved.buffer = eagerWPackScratch->buffer;
          resolved.bytes = wPackBytes;
          resolved.exactLenBytes = wPackBytes;
          resolved.readBeforeWrite = skipWPackStage;
          resolved.writtenBySegment = !skipWPackStage;
          resolved.ownsAllocation = false;
          sharedScratchRefs_.push_back(std::move(eagerWPackScratch));
        } else {
          wPackIdx = usePersistentWPack
              ? allocateScratchBuffer(wPackBytes, /*readBeforeWrite=*/false)
              : allocateReusableScratchBuffer(/*slotIndex=*/0, wPackBytes, /*readBeforeWrite=*/false);
        }
        if (wPackIdx < 0) return fail("conv1d wPack scratch allocation failed: " + lastRecordFailureReason_);

        std::vector<OperandBinding*> extOperands = operands;
        std::vector<std::string> extTypes = types;
        std::vector<std::string> extCarrierTypes = carrierTypes;
        OperandBinding* offOp = extOperands.back();
        extOperands.pop_back();
        extOperands.push_back(&scratchBindings_[static_cast<size_t>(wPackIdx)]);
        extOperands.push_back(offOp);

        const std::string offType = extTypes.back();
        extTypes.pop_back();
        extTypes.push_back(mlirContiguousMemrefBody({convWPackElems}, "f32"));
        extTypes.push_back(offType);

        if (useCanonicalCarrier && !extCarrierTypes.empty()) {
          const std::string cOffType = extCarrierTypes.back();
          extCarrierTypes.pop_back();
          extCarrierTypes.push_back(mlirContiguousMemrefBody({1}, "f32"));
          extCarrierTypes.push_back(cOffType);
        }

        const size_t wPackArgIdx = extOperands.size() - 2;
        const size_t offArgIdx = extOperands.size() - 1;
        const size_t stArgIdx = static_cast<size_t>(kernel.shapeTableInput);

        std::vector<uint8_t> wPackWrites(extOperands.size(), 0);
        wPackWrites[wPackArgIdx] = 1;
        std::vector<uint8_t> wPackReads(extOperands.size(), 0);
        wPackReads[wArgIdx] = 1;
        wPackReads[stArgIdx] = 1;
        wPackReads[offArgIdx] = 1;

        std::vector<uint8_t> convWrites = writes;
        const uint8_t offW = convWrites.back();
        convWrites.pop_back();
        convWrites.push_back(0);
        convWrites.push_back(offW);

        std::vector<uint8_t> convReads(extOperands.size(), 0);
        for (size_t i = 0; i < arguments.size(); ++i) {
          if (argumentWrites[i] == 0 && i != wArgIdx) {
            convReads[i] = 1;
          }
        }
        convReads[wPackArgIdx] = 1;
        convReads[offArgIdx] = 1;

        struct ConvMicroStage {
          size_t stageCode;
          const char* suffix;
          int64_t gridX;
          std::vector<uint8_t>* writeMask;
          std::vector<uint8_t>* readMask;
          bool captureAsPrepack;
        };
        const ConvMicroStage microStages[2] = {
            {100u, "w_pack", convWPackGridX, &wPackWrites, &wPackReads, usePersistentWPack},
            {101u, "packed", convPackedGridX, &convWrites, &convReads, false},
        };
        const size_t firstMicroStage = skipWPackStage ? 1u : 0u;
        for (size_t msi = firstMicroStage; msi < 2u; ++msi) {
          const ConvMicroStage& ms = microStages[msi];
          std::shared_ptr<const std::string> msModPtr;
          std::string msModStorage;
          if (useCanonicalCarrier) {
            msModPtr = cachedCanonicalCarrierMlir(extCarrierTypes, carrierEncodedSlot, ms.stageCode);
          } else {
            msModStorage = vulkanRowDispatchCarrier(extTypes, carried, ms.stageCode);
          }
          const std::string& msMod = useCanonicalCarrier ? *msModPtr : msModStorage;
          if (msMod.empty()) return fail("conv1d micro-stage " + std::string(ms.suffix) + " has empty carrier");
          const std::string msLabel = std::string("stage 0 ") + ms.suffix;
          const std::string msKey = "rowdispatch:" + kernel.name + ":" + ms.suffix;
          declaredDispatchWrites_ = ms.writeMask;
          tlsDeclaredDispatchReads_ = ms.readMask;
          VulkanPrepackDispatch prepackItem;
          if (ms.captureAsPrepack) {
            prepackItem.weightBindingIndex = wBindingIndex;
            tlsPrepackCaptureTarget_ = &prepackItem;
          }
          VulkanResolvedPipeline compiled;
          const auto tStage0 = timingDiag ? RecClock::now() : RecClock::time_point{};
          const bool ok = recordCarrierStageDispatch(
              msLabel, msKey, msMod, static_cast<uint32_t>(ms.gridX), 1u, extOperands, 1u, &compiled);
          if (timingDiag) {
            opStageUs += std::chrono::duration<double, std::micro>(RecClock::now() - tStage0).count();
          }
          tlsPrepackCaptureTarget_ = nullptr;
          declaredDispatchWrites_ = nullptr;
          tlsDeclaredDispatchReads_ = nullptr;
          if (!ok) return fail(lastRecordFailureReason_);
          if (ms.captureAsPrepack) {
            registerPrepackDispatch(this, prepackItem, static_cast<size_t>(wPackBytes));
          }
          if (compiled.artifactIdentity.empty()) return fail("successful pipeline has no device artifact identity");
          addProgramArtifactPart(compiled.artifactIdentity);
          stageTiers[s] = compiled.cacheTier;
          reusedAnyStage = reusedAnyStage || compiled.cacheReused;
          reusedEveryStage = reusedEveryStage && compiled.cacheReused;
        }
        stageDigested[s] = 1;
        recordedAnyStage = true;
        continue;
      }
    }

    VulkanRowSchedule schedule = vulkanStageSchedule(stage.rows, stage.lanes, device, !stage.rowExtents.empty());
    VulkanCoalescedMatmulPlan coalescedPlan;
    VulkanGatedDeltaRulePlan gdrPlan;
    VulkanFusedRopePlan ropePlan;
    int64_t tiledGemmGridX = 0;
    int64_t tiledGemmBlockSize = 0;
    const bool hasCoalescedMatmul = planVulkanCoalescedMatmul(dispatch, stages, s, device, coalescedPlan);
    if (hasCoalescedMatmul && coalescedPlan.kContiguous && coalescedPlan.kLanes > 1 &&
        (coalescedPlan.rowsPerSg == 1 || coalescedPlan.rowsPerSg == 2 || coalescedPlan.rowsPerSg == 4) &&
        coalescedPlan.aStrideK == 1 && coalescedPlan.bStrideK == 1 &&
        (dispatch.matmulAddressing.k % (4 * coalescedPlan.kLanes)) == 0 &&
        (coalescedPlan.bStrideN % 4) == 0 && (coalescedPlan.aStrideM % 4) == 0 &&
        dispatch.matmulAddressing.leftInput >= 0 && !dispatch.matmulAddressing.rightInputs.empty() &&
        dispatch.matmulAddressing.rightInputs[0] >= 0) {
      const size_t aIdx = static_cast<size_t>(dispatch.matmulAddressing.leftInput);
      const size_t bIdx = static_cast<size_t>(dispatch.matmulAddressing.rightInputs[0]);
      if (aIdx != bIdx && aIdx < dispatch.slot.inputs.size() && bIdx < dispatch.slot.inputs.size() &&
          aIdx < operands.size() && bIdx < operands.size()) {
        OperandOffsetTable* activeOffsetTable =
            (!vulkanIsEagerCaptureHint() && !offsetTables_.empty()) ? &offsetTables_.back() : nullptr;
        auto curOff = [&](size_t idx) -> LongType {
          if (activeOffsetTable != nullptr) {
            return idx < activeOffsetTable->sources.size() ? activeOffsetTable->sources[idx].currentElementOffset : -1;
          }
          return idx < argumentOffsetSources.size() ? argumentOffsetSources[idx].currentElementOffset : -1;
        };
        const DataType aDt = dispatch.slot.inputs[aIdx].type;
        const DataType bDt = dispatch.slot.inputs[bIdx].type;
        auto canRetype = [&](size_t idx, int64_t alignElems, VkDeviceSize vecBytes) -> bool {
          OperandBinding* op = operands[idx];
          const LongType off = curOff(idx);
          return op != nullptr && op->bytes >= vecBytes && (op->bytes % vecBytes) == 0 &&
                 (op->exactLenBytes % vecBytes) == 0 && off >= 0 && (off % alignElems) == 0;
        };
        auto applyRetype = [&](size_t idx, uint8_t alignElems, VkDeviceSize vecBytes, const char* vecElemStr) {
          OperandBinding* op = operands[idx];
          types[idx] = mlirContiguousMemrefBody({static_cast<LongType>(op->bytes / vecBytes)}, vecElemStr);
          if (useCanonicalCarrier && idx < carrierTypes.size()) {
            carrierTypes[idx] = mlirContiguousMemrefBody({1}, vecElemStr);
          }
          if (activeOffsetTable != nullptr && idx < activeOffsetTable->sources.size()) {
            activeOffsetTable->sources[idx].requiredOffsetAlign =
                std::max<uint8_t>(activeOffsetTable->sources[idx].requiredOffsetAlign, alignElems);
          }
        };
        const bool tryI32x4 =
            aDt == DataType::HALF && bDt == DataType::HALF && device.fp16 && device.storage16 &&
            (dispatch.matmulAddressing.k % (8 * coalescedPlan.kLanes)) == 0 &&
            (coalescedPlan.bStrideN % 8) == 0 && (coalescedPlan.aStrideM % 8) == 0 &&
            canRetype(aIdx, 8, 16) && canRetype(bIdx, 8, 16);
        if (tryI32x4) {
          applyRetype(aIdx, 8u, 16, "vector<4xi32>");
          applyRetype(bIdx, 8u, 16, "vector<4xi32>");
        } else if (coalescedPlan.rowsPerSg == 1) {
          auto tryRetypeMatmulVec4 = [&](size_t idx, DataType dt) {
            const char* vecElemStr = nullptr;
            VkDeviceSize vecBytes = 0;
            if (dt == DataType::HALF && device.fp16 && device.storage16) {
              vecElemStr = "vector<4xf16>";
              vecBytes = 8;
            } else if (dt == DataType::FLOAT32) {
              vecElemStr = "vector<4xf32>";
              vecBytes = 16;
            } else {
              return;
            }
            if (!canRetype(idx, 4, vecBytes)) return;
            applyRetype(idx, 4u, vecBytes, vecElemStr);
          };
          tryRetypeMatmulVec4(aIdx, aDt);
          tryRetypeMatmulVec4(bIdx, bDt);
        }
      }
    }

    std::shared_ptr<const std::string> canonicalModulePtr;
    std::string canonicalModuleStorage;
    if (useCanonicalCarrier) {
      canonicalModulePtr = cachedCanonicalCarrierMlir(carrierTypes, carrierEncodedSlot, s);
    } else {
      canonicalModuleStorage = vulkanRowDispatchCarrier(types, carried, s);
    }
    const std::string& module = useCanonicalCarrier ? *canonicalModulePtr : canonicalModuleStorage;
    if (module.empty()) return fail("stage " + std::to_string(s) + " has an argument with no memref type");
    if (hasCoalescedMatmul) {
      schedule.gridX = coalescedPlan.gridX;
      schedule.blockSize = coalescedPlan.blockSize;
    } else if (planVulkanTiledGemm(describedDispatch, stages, s, device, tiledGemmGridX, tiledGemmBlockSize)) {
      schedule.gridX = tiledGemmGridX;
      schedule.blockSize = tiledGemmBlockSize;
    } else if (planVulkanGatedDeltaRule(dispatch, stages, s, device, gdrPlan)) {
      schedule.gridX = gdrPlan.gridX;
      schedule.blockSize = gdrPlan.blockSize;
    } else if (fusedCausalConv && s == 0) {
      schedule.gridX = causalConvPlan.gridX;
      schedule.blockSize = causalConvPlan.blockSize;
    } else if (planVulkanFusedRope(dispatch, stages, s, device, ropePlan)) {
      schedule.gridX = ropePlan.gridX;
      schedule.blockSize = ropePlan.blockSize;
    } else {
      int64_t lstmGridX = 0;
      int64_t lstmBlockSize = 0;
      bool lstmParallelDirs = false;
      int64_t convGridX = 0;
      int64_t convBlockSize = 0;
      int64_t reduceGridX = 0;
      int64_t reduceBlockSize = 0;
      int64_t normGridX = 0;
      int64_t normBlockSize = 0;
      if (planVulkanDynamicLstm(dispatch, stages, s, device, lstmGridX, lstmBlockSize, lstmParallelDirs)) {
        schedule.gridX = lstmGridX;
        schedule.blockSize = lstmBlockSize;
      } else if (planVulkanDynamicConvGrid(describedDispatch, stages, s, device, convGridX, convBlockSize)) {
        schedule.gridX = convGridX;
        schedule.blockSize = convBlockSize;
      } else if (planVulkanDynamicReduce(describedDispatch, stages, s, device, reduceGridX, reduceBlockSize)) {
        schedule.gridX = reduceGridX;
        schedule.blockSize = reduceBlockSize;
      } else if (planVulkanStaticRmsNorm(dispatch, stages, s, device, normGridX, normBlockSize)) {
        schedule.gridX = normGridX;
        schedule.blockSize = normBlockSize;
      } else if (planVulkanDynamicNorm(describedDispatch, stages, s, device, normGridX, normBlockSize)) {
        schedule.gridX = normGridX;
        schedule.blockSize = normBlockSize;
      } else if (planVulkanDynamicPureMap(describedDispatch, stages, s, device, normGridX, normBlockSize)) {
        schedule.gridX = normGridX;
        schedule.blockSize = normBlockSize;
      } else if (isVulkanDirectGgmlQmatmulElidedDequantStage(dispatch, stages, s)) {
        schedule.gridX = 1;
        schedule.blockSize = 1;
      }
    }
    if (stage.rows < 1 || schedule.gridX < 1 || schedule.gridX > static_cast<int64_t>(UINT32_MAX))
      return fail("stage " + std::to_string(s) + " has no launchable grid (" + std::to_string(stage.rows) + " rows)");
    const std::string label = "stage " + std::to_string(s) + " of " + std::to_string(stages.stages.size());
    const std::string pipelineKey = "rowdispatch:" + kernel.name + ":" + std::to_string(s);
    declaredDispatchWrites_ = &writes;
    VulkanResolvedPipeline compiled;
    const auto tStage0 = timingDiag ? RecClock::now() : RecClock::time_point{};
    const bool recorded =
        recordCarrierStageDispatch(label, pipelineKey, module,
                                   static_cast<uint32_t>(schedule.gridX), 1u, operands, 1u, &compiled);
    if (timingDiag) {
      opStageUs += std::chrono::duration<double, std::micro>(RecClock::now() - tStage0).count();
    }
    declaredDispatchWrites_ = nullptr;
    if (!recorded) return fail(lastRecordFailureReason_);
    if (compiled.artifactIdentity.empty()) return fail("successful pipeline has no device artifact identity");
    // Ordered, length-delimited identities of EVERY successfully compiled
    // stage, each stage once (a repeated stage's trip count is launch data,
    // not a different compilation): no partial program can masquerade as a
    // full-op compilation.
    if (stageDigested[s] == 0) {
      stageDigested[s] = 1;
      stageTiers[s] = compiled.cacheTier;
      reusedAnyStage = reusedAnyStage || compiled.cacheReused;
      addProgramArtifactPart(compiled.artifactIdentity);
    }
    reusedEveryStage = reusedEveryStage && compiled.cacheReused;
    recordedAnyStage = true;
    PreparedStage& prepared = preparedStages[s];
    prepared.capturedOperands.reserve(compiled.descriptorBindings.size());
    prepared.capturedWrites.reserve(compiled.descriptorBindings.size());
    for (uint32_t binding : compiled.descriptorBindings) {
      prepared.capturedOperands.push_back(operands[binding]);
      prepared.capturedWrites.push_back(writes[binding]);
    }
    prepared.groupX = static_cast<uint32_t>(schedule.gridX);
    prepared.pipelineKey = pipelineKey;
    prepared.label = label;
    prepared.resolved = std::move(compiled);
    prepared.ready = true;
  }
  const auto tEv0 = timingDiag ? RecClock::now() : RecClock::time_point{};
  if (fusedStft || !stages.stages.empty()) {
    std::string artifact;
    if (programArtifactParts == 1) {
      thread_local std::unordered_map<std::string, std::string> tlsSingleProgramArtifact;
      auto it = tlsSingleProgramArtifact.find(singleArtifactId);
      if (it != tlsSingleProgramArtifact.end()) {
        artifact = it->second;
      } else {
        const std::string part = std::to_string(singleArtifactId.size()) + ":" + singleArtifactId;
        programArtifact.update(part.data(), part.size());
        artifact = "vulkan-program:" + programArtifact.hexDigest();
        if (tlsSingleProgramArtifact.size() >= 1024u) tlsSingleProgramArtifact.clear();
        tlsSingleProgramArtifact.emplace(singleArtifactId, artifact);
      }
    } else {
      artifact = "vulkan-program:" + programArtifact.hexDigest();
    }
    lastRecordArtifact_ = artifact;
    std::string& evKey = tlsEvidenceDedup.keyBuf;
    buildEvidenceDedupKey(describedDispatch, artifact, evKey);
    const uint8_t globalBits =
        kernelspec::kernelSpecCensusProbeActive() ? 0u : globalPublishedEvidenceBits(evKey);
    const uint8_t wantBits = kEvSeenCompiled | kEvSeenExecuted |
                             ((reusedEveryStage && recordedAnyStage) ? kEvSeenCacheReused : 0u);
    if ((globalBits & wantBits) != wantBits) {
      uint8_t& seenBits = recorderEvidenceStageBits(this, describedDispatch, artifact);
      if ((seenBits & kEvSeenCompiled) == 0 && (globalBits & kEvSeenCompiled) == 0) {
        seenBits |= kEvSeenCompiled;
        kernelspec::recordCentralLaneEvidence(kernelspec::kEngineVulkan, describedDispatch,
            kernelspec::CentralLaneEvidenceStage::COMPILED, artifact);
        markGlobalPublishedEvidenceBits(evKey, kEvSeenCompiled);
      }
      if ((seenBits & kEvSeenExecuted) == 0 && (globalBits & kEvSeenExecuted) == 0) {
        seenBits |= kEvSeenExecuted;
        ProgramEvidence evidence;
        evidence.dispatch = describedDispatch;
        evidence.artifact = artifact;
        programEvidence_.push_back(std::move(evidence));
      }
      // A program whose every stage is empty compiled nothing, so it reused nothing.
      if (reusedEveryStage && recordedAnyStage &&
          (seenBits & kEvSeenCacheReused) == 0 && (globalBits & kEvSeenCacheReused) == 0) {
        seenBits |= kEvSeenCacheReused;
        kernelspec::recordCentralLaneEvidence(kernelspec::kEngineVulkan, describedDispatch,
            kernelspec::CentralLaneEvidenceStage::CACHE_REUSED, artifact);
        markGlobalPublishedEvidenceBits(evKey, kEvSeenCacheReused);
      }
    }
  }
  // The dispatch's witness: the union of its stages' slots, or an UNWITNESSED line per stage reused from a tier
  // whose emission this process never ran.
  if (fusedStft || !stages.stages.empty())
    kernelspec::logEmittedWitness(kernelspec::kEngineVulkan, dispatch, kernelspec::kEmittedDispatchProgram,
                                  stageTiers.size(), stageTiers, reusedAnyStage);
  if (trackRuntimeConsumer) {
    if (consumer.hasGenerator) hasRuntimeGenerators_ = true;
    runtimeConsumers_.push_back(std::move(consumer));
  }
  if (!vulkanIsEagerCaptureHint()) {
    // Any non-SHAPE_METADATA output write invalidates an earlier mirrored
    // metadata entry on the same binding; a SHAPE_METADATA op records its
    // exact invariant host bytes for markReplayOutputs().
    auto findBindingIndex = [&](const DataBuffer* db) -> size_t {
      if (db == nullptr) return bindings_.size();
      for (size_t bi = bindings_.size(); bi-- > 0;) {
        if (bindings_[bi].dataBuffer == db) return bi;
      }
      return bindings_.size();
    };
    if (dispatch.kind == kernelspec::RowProgramKind::SHAPE_METADATA && numOut == 1 &&
        outputs[0] != nullptr && outputs[0]->dataBuffer() != nullptr) {
      const size_t bi = findBindingIndex(outputs[0]->dataBuffer());
      if (bi < bindings_.size()) {
        recordMirroredShapeMetadata(this, bi, dispatch, outputs[0]);
      }
    } else if (g_mirroredShapeMetadataCount.load(std::memory_order_acquire) > 0) {
      for (int k = 0; k < numOut; ++k) {
        if (outputs[k] == nullptr || outputs[k]->dataBuffer() == nullptr) continue;
        const size_t bi = findBindingIndex(outputs[k]->dataBuffer());
        if (bi < bindings_.size()) eraseMirroredShapeMetadataForBinding(this, bi);
      }
    }
  }
  if (timingDiag) {
    const auto tEv1 = RecClock::now();
    if (tlsRecorderTimingStats.recorder != this) {
      flushRecorderTimingStatsIfMatch(tlsRecorderTimingStats.recorder);
      tlsRecorderTimingStats.recorder = this;
    }
    ++tlsRecorderTimingStats.ops;
    tlsRecorderTimingStats.dispatchUs +=
        std::chrono::duration<double, std::micro>(tAfterDispatch - tRecStart).count();
    tlsRecorderTimingStats.bindUs +=
        std::chrono::duration<double, std::micro>(tAfterBind - tAfterDispatch).count();
    tlsRecorderTimingStats.canonUs += opCanonUs;
    tlsRecorderTimingStats.stageUs += opStageUs;
    tlsRecorderTimingStats.evUs +=
        std::chrono::duration<double, std::micro>(tEv1 - tEv0).count();
  }

  DSP_DIAG(GRAPH_REPLAY, "VulkanSegmentRecorder: recorded opName=%s program=%s stages=%d arguments=%d",
           opName.c_str(), kernelspec::rowProgramKindName(dispatch.kind), static_cast<int>(stageTiers.size()),
           static_cast<int>(arguments.size()));
  return true;
}

bool VulkanSegmentRecorder::recordRange(const LaneSegmentAdmission& admission,
                                        NativeSlot* slots, int startSlot, int endSlot, int totalSlots,
                                        NDArray** externalInputs, int numExternalInputs,
                                        NDArray** outputSlots, int totalOutputSlots,
                                        RandomGenerator* randomState) {
  // A range member's runtime state is never a draw (planDispatchRange keeps a
  // stateful draw in its own dispatch), so no range consumer reads a generator.
  (void)randomState;
  lastRecordFailureReason_.clear();
  lastRecordArtifact_.clear();
  lastHostGuardFailure_.clear();
  lastRecordAdmissionRejected_ = false;
  const std::string label = "range [" + std::to_string(startSlot) + "," + std::to_string(endSlot) + "]";
  const auto fail = [&](const std::string& cause) {
    lastRecordFailureReason_ = label + ": " + cause;
    DSP_DIAG(GRAPH_REPLAY, "VulkanSegmentRecorder: recordRange failed: %s", lastRecordFailureReason_.c_str());
    return false;
  };
  const auto reject = [&](const std::string& cause) {
    lastRecordAdmissionRejected_ = true;
    return fail(cause);
  };
  if (handle_ == nullptr) return fail("no replay handle");
  if (!admission.admitted()) return reject(admission.rejection);
  const std::vector<kernelspec::RowDispatch>& members = admission.members;
  if (members.size() < 2) return fail("recordRange requires at least two members; use recordOp for a single slot");
  if (slots == nullptr || startSlot < 0 || endSlot < startSlot) return fail("invalid slot range");

  // kernelspec::planDispatchRange keeps a stateful draw in its own dispatch;
  // every member's SHAPE_TABLE words ride in one unified range SHAPE_TABLE
  // argument (ADR-0194 R1, kRangeShapeTable), and a member's other
  // RUNTIME_STATE operands are range arguments staged below per member.
  // Member m is plan slot startSlot + m, whose live IArgs its words resolve from.
  bool readsRuntimeState = false;
  for (const kernelspec::RowDispatch& member : members)
    readsRuntimeState = readsRuntimeState || !member.runtimeState.empty();
  if (readsRuntimeState && static_cast<int>(members.size()) != endSlot - startSlot + 1)
    return fail("a range reading runtime state holds " + std::to_string(members.size()) +
                " members for slots [" + std::to_string(startSlot) + "," + std::to_string(endSlot) + "]");
  // A storage-action member is not a compute stage (recordOp answers it with a
  // transfer copy or a plan-publication guard). A member whose contract
  // resolves to either can never ride a fused range program; declining here
  // names the actual cause so the range resolver splits at this slot and its
  // recordOp-derived byte copy (or publication guard) records separately.
  for (size_t m = 0; m < members.size(); ++m) {
    const kernelspec::RowDispatch& member = members[m];
    if (member.kind == kernelspec::RowProgramKind::LAYOUT &&
        member.layout.storageAction == kernelspec::LayoutStorageAction::BUFFER_BYTES)
      return reject("fused range member " + std::to_string(m) + " ('" + member.slot.opName +
                    "') resolves to a raw DataBuffer byte copy: a storage transport is not a stage of a "
                    "fused range, so the range must split here and its copy records through recordOp");
    if (member.kind == kernelspec::RowProgramKind::LAYOUT &&
        member.layout.storageAction == kernelspec::LayoutStorageAction::MUTATE_INPUT_DESCRIPTOR)
      return reject("fused range member " + std::to_string(m) + " ('" + member.slot.opName +
                    "') mutates an input descriptor: reshape publication is plan-owned and cannot ride "
                    "a fused range, so the range must split here and record the member through recordOp");
  }

  kernelspec::RegisteredLaneTables tables;
  if (!kernelspec::findLaneTables(kernelspec::kEngineVulkan, tables) || tables.traits == nullptr)
    return fail("no Vulkan lane tables are registered");
  const kernelspec::DispatchRangePlan plan = kernelspec::planDispatchRange(members, admission.published);
  if (!plan.ok()) return reject(plan.rejection);
  const kernelspec::KernelStages stages = kernelspec::dispatchRangeStages(members, plan, tables.traits(tables.accessor));
  if (!stages.ok()) return reject(stages.rejection);

  // ── The kernel's operand boundary ────────────────────────────────────────
  // The range kernel takes the plan's own operands: plan.kernel.inputs, then
  // plan.kernel.outputs (planDispatchRange numbers every member source and
  // store against exactly these two lists). Each names its plan value by
  // SlotOperand::id, the numbering ArgMapping::sourceIndex uses: an external
  // input (< 0, -(id + 1)) or a flat output index. The carrier binds that
  // list in that order, so its arguments are the kernel's by construction: a
  // value produced and consumed only inside the range is in neither list, and
  // a published output a later member also reads is in both. The CPU
  // fused-kernel argument order (buildArgMappings, GraphBackendCommon.h) is a
  // different kernel's boundary and is not consulted here.
  std::vector<ArgMapping> mappings;
  mappings.reserve(plan.kernel.inputs.size() + plan.kernel.outputs.size());
  // Parallel to `mappings`: the kernel operand each argument binds, which
  // types its memref (a storage-view operand reads the live array as an
  // equal-width integer).
  std::vector<const kernelspec::SlotOperand*> mappingOperands;
  mappingOperands.reserve(mappings.capacity());
  for (const kernelspec::SlotOperand& input : plan.kernel.inputs) {
    mappings.push_back({static_cast<int>(input.id), false});
    mappingOperands.push_back(&input);
  }
  for (const kernelspec::SlotOperand& output : plan.kernel.outputs) {
    mappings.push_back({static_cast<int>(output.id), true});
    mappingOperands.push_back(&output);
  }
  if (mappings.empty()) return fail("range has no externally visible arguments");

  const auto elementOf = [&](sd::DataType type) { return std::string(vulkanStorageElementType(type)); };
  const auto findBinding = [&](NDArray* array) -> OperandBinding* {
    if (array == nullptr || array->dataBuffer() == nullptr) return nullptr;
    for (auto& existing : bindings_)
      if (existing.dataBuffer == array->dataBuffer()) return &existing;
    return nullptr;
  };

  std::vector<OperandBinding*> arguments;
  std::vector<std::string> argumentTypes;
  std::vector<uint8_t> argumentWrites;
  std::vector<uint8_t> argumentCanonicalizable;
  std::vector<OperandOffsetSource> argumentOffsetSources;
  bool allBackingNarrow = true;
  arguments.reserve(mappings.size());
  argumentTypes.reserve(mappings.size());
  argumentWrites.reserve(mappings.size());
  argumentCanonicalizable.reserve(mappings.size());
  argumentOffsetSources.reserve(mappings.size());
  // One RuntimeConsumer per member whose non-SHAPE_TABLE RUNTIME_STATE the
  // range reads (slotIndex < 0: the member reads none), and any unified range
  // SHAPE_TABLE (ADR-0194 R1), registered once recording succeeds.
  std::vector<RuntimeConsumer> rangeConsumers(members.size());
  std::vector<RangeShapeTableConsumer> rangeTableConsumers;
  size_t runtimeArgument = 0;
  std::unordered_set<NDArray*> writtenRangeInputs;
  for (int s = startSlot; s <= endSlot && s < totalSlots; ++s) {
    dsp::forEachOpWrittenInput(slots[s], externalInputs, numExternalInputs, outputSlots, totalOutputSlots,
                               [&](int, int, NDArray* arr) { writtenRangeInputs.insert(arr); });
  }

  for (size_t mappingAt = 0; mappingAt < mappings.size(); ++mappingAt) {
    const ArgMapping& mapping = mappings[mappingAt];
    const kernelspec::SlotOperand& mappingOperand = *mappingOperands[mappingAt];
    if (!mapping.isOutput && mappingOperand.role == kernelspec::OperandRole::RUNTIME_STATE) {
      // A range RUNTIME_STATE argument: either the unified range SHAPE_TABLE
      // (kRangeShapeTable, ADR-0194 R1) or a per-member (member, state) source,
      // staged into recorder-owned stable storage exactly as recordOp() does.
      if (runtimeArgument >= plan.kernel.runtimeStateSources.size())
        return fail("range runtime-state argument " + std::to_string(runtimeArgument) + " names no source");
      const kernelspec::DispatchKernel::RuntimeStateSource& source = plan.kernel.runtimeStateSources[runtimeArgument++];
      if (source.rangeShapeTable()) {
        const std::string element = elementOf(mappingOperand.type);
        if (element.empty())
          return reject("Vulkan stores no " + DataTypeUtils::asString(mappingOperand.type) +
                        " (range SHAPE_TABLE operand)");
        std::vector<std::vector<LongType>> memberIArgs(members.size());
        for (size_t m = 0; m < members.size(); ++m)
          memberIArgs[m] = slots[startSlot + static_cast<int>(m)].args.runtimeIArgs();
        std::vector<uint8_t> bytes = kernelspec::rangeShapeTableBytes(members, plan.kernel, memberIArgs);
        const size_t expected =
            static_cast<size_t>(mappingOperand.elements()) * DataTypeUtils::sizeOfElement(mappingOperand.type);
        if (bytes.empty() || bytes.size() != expected)
          return fail("range SHAPE_TABLE holds " + std::to_string(bytes.size()) +
                      " bytes; its shape takes " + std::to_string(expected));
        const int index = allocateStagedBuffer(std::move(bytes));
        if (index < 0) return fail("range SHAPE_TABLE buffer allocation failed: " + lastRecordFailureReason_);
        RangeShapeTableConsumer table;
        table.members = members;
        table.kernel = plan.kernel;
        table.startSlot = startSlot;
        table.memberIArgs = std::move(memberIArgs);
        table.stagedBufferIndex = static_cast<size_t>(index);
        rangeTableConsumers.push_back(std::move(table));
        arguments.push_back(&stagedBuffers_[static_cast<size_t>(index)].operand);
        // Recorder-owned dense storage: always addressed from element 0.
        argumentOffsetSources.push_back(OperandOffsetSource{});
        argumentTypes.push_back(mlirContiguousMemrefBody(mappingOperand.shape, element));
        argumentWrites.push_back(0);
        argumentCanonicalizable.push_back(0);
        continue;
      }
      if (source.member < 0 || static_cast<size_t>(source.member) >= members.size() || source.state < 0 ||
          static_cast<size_t>(source.state) >= members[static_cast<size_t>(source.member)].runtimeState.size())
        return fail("a range runtime-state source names no operand of the range");
      const size_t member = static_cast<size_t>(source.member);
      RuntimeConsumer& consumer = rangeConsumers[member];
      if (consumer.slotIndex < 0) {
        consumer.dispatch = members[member];
        consumer.hasGenerator = kernelspec::runtimeStateMemberNeedsGenerator(members[member]);
        if (consumer.hasGenerator)
          return reject("range member " + std::to_string(member) + " reads generator state, which needs its own dispatch");
        consumer.generator = nullptr;
        consumer.slotIndex = startSlot + static_cast<int>(member);
        consumer.liveIArgs = slots[consumer.slotIndex].args.runtimeIArgs();
        consumer.liveTArgs = slots[consumer.slotIndex].args.runtimeTArgs();
      }
      if (!consumer.stateIndices.empty() && static_cast<size_t>(source.state) <= consumer.stateIndices.back())
        return fail("range member " + std::to_string(member) + "'s runtime-state operands are bound out of order");
      const kernelspec::SlotOperand& state = members[member].runtimeState[static_cast<size_t>(source.state)];
      const std::string element = elementOf(state.type);
      if (element.empty()) return reject("Vulkan stores no " + DataTypeUtils::asString(state.type) +
                                         " (range member " + std::to_string(member) + " runtime-state operand " +
                                         std::to_string(source.state) + ")");
      std::vector<uint8_t> bytes = kernelspec::runtimeStateBytes(consumer.dispatch, static_cast<size_t>(source.state),
                                                                 nullptr, consumer.liveIArgs, consumer.liveTArgs);
      const size_t expected = static_cast<size_t>(state.elements()) * DataTypeUtils::sizeOfElement(state.type);
      if (bytes.empty() || bytes.size() != expected)
        return fail("range member " + std::to_string(member) + " runtime-state operand " +
                    std::to_string(source.state) + " holds " + std::to_string(bytes.size()) +
                    " bytes; its shape takes " + std::to_string(expected));
      const int index = allocateStagedBuffer(std::move(bytes));
      if (index < 0) return fail("runtime-state buffer allocation failed: " + lastRecordFailureReason_);
      consumer.stagedBuffers.push_back(static_cast<size_t>(index));
      consumer.stateIndices.push_back(static_cast<size_t>(source.state));
      arguments.push_back(&stagedBuffers_[static_cast<size_t>(index)].operand);
      // Recorder-owned dense storage: always addressed from element 0.
      argumentOffsetSources.push_back(OperandOffsetSource{});
      argumentTypes.push_back(mlirContiguousMemrefBody(state.shape, element));
      argumentWrites.push_back(0);
      argumentCanonicalizable.push_back(0);
      continue;
    }
    NDArray* array = nullptr;
    if (mapping.sourceIndex < 0) {
      const int extIdx = -(mapping.sourceIndex + 1);
      if (externalInputs == nullptr || extIdx < 0 || extIdx >= numExternalInputs)
        return fail("range argument resolves to external input " + std::to_string(extIdx) + " out of range");
      array = externalInputs[extIdx];
    } else {
      if (outputSlots == nullptr || mapping.sourceIndex >= totalOutputSlots)
        return fail("range argument resolves to output slot " + std::to_string(mapping.sourceIndex) + " out of range");
      array = outputSlots[mapping.sourceIndex];
    }
    if (array == nullptr) return fail("range argument resolves to a null array");
    if (!kernelspec::operandBindsLive(mappingOperand, array->dataType()))
      return fail("range argument sourceIndex=" + std::to_string(mapping.sourceIndex) + " is " +
                  DataTypeUtils::asString(array->dataType()) + " but the kernel operand is " +
                  DataTypeUtils::asString(mappingOperand.type));
    const std::string element = elementOf(mappingOperand.type);
    if (element.empty()) return reject("Vulkan stores no " + DataTypeUtils::asString(mappingOperand.type) +
                                       " (range argument sourceIndex=" + std::to_string(mapping.sourceIndex) + ")");
    // An empty argument binds the placeholder below, so it is typed as the
    // placeholder: an empty array has no backing storage to type from.
    const bool argWritten = mapping.isOutput || writtenRangeInputs.count(array) != 0;
    argumentTypes.push_back(array->lengthOf() == 0 ? placeholderMemrefBody(mappingOperand.type, element)
                                                   : mlirMemrefBody(array, element));
    argumentWrites.push_back(argWritten ? 1 : 0);
    argumentCanonicalizable.push_back(array->lengthOf() == 0 ? 0 : 1);
    if (array->lengthOf() != 0) {
      if (array->dataBuffer() != nullptr && array->sizeOfT() > 0) {
        const sd::LongType backing = array->dataBuffer()->getLenInBytes() / array->sizeOfT();
        if (kernelspec::stridedLayoutNeeds64BitIndex({backing}, {1}, 0)) allBackingNarrow = false;
      } else {
        allBackingNarrow = false;
      }
    }

    OperandOffsetSource offsetSource;
    if (mapping.sourceIndex < 0) offsetSource.externalInputIndex = -(mapping.sourceIndex + 1);
    else offsetSource.internalSourceSlotIndex = mapping.sourceIndex;
    offsetSource.currentElementOffset = array->offset();

    if (array->lengthOf() == 0) {
      OperandBinding* placeholder = placeholderBinding();
      if (placeholder == nullptr) return fail("binding empty range argument failed: " + lastRecordFailureReason_);
      arguments.push_back(placeholder);
      argumentWrites.back() = 0;
      argumentOffsetSources.push_back(offsetSource);
      continue;
    }
    const bool preserveBacking = mapping.isOutput && !kernelspec::layoutCoversDataBuffer(array);
    OperandBinding* binding = findBinding(array);
    if (binding == nullptr) {
      bindings_.emplace_back();
      binding = &bindings_.back();
      if (!allocateBinding(array, mapping.isOutput ? preserveBacking : true, *binding)) {
        const std::string cause = lastRecordFailureReason_;
        bindings_.pop_back();
        return fail("binding range argument failed: " + cause);
      }
      if (mapping.sourceIndex < 0) binding->externalInputIndex = -(mapping.sourceIndex + 1);
      else binding->internalSourceSlotIndex = mapping.sourceIndex;
    } else if (mapping.isOutput) {
      if (preserveBacking && !binding->writtenBySegment) binding->readBeforeWrite = true;
    } else if (!binding->writtenBySegment) {
      binding->readBeforeWrite = true;
    }
    if (argWritten) {
      binding->writtenBySegment = true;
      if (g_mirroredShapeMetadataCount.load(std::memory_order_acquire) > 0 && binding->dataBuffer != nullptr) {
        for (size_t bi = bindings_.size(); bi-- > 0;) {
          if (&bindings_[bi] == binding) {
            eraseMirroredShapeMetadataForBinding(this, bi);
            break;
          }
        }
      }
    }
    arguments.push_back(binding);
    argumentOffsetSources.push_back(offsetSource);
  }
  if (argumentOffsetSources.size() != arguments.size())
    return fail("operand offset sources (" + std::to_string(argumentOffsetSources.size()) +
                ") do not match the kernel arguments (" + std::to_string(arguments.size()) + ")");
  if (runtimeArgument != plan.kernel.runtimeStateSources.size())
    return fail("the range kernel names " + std::to_string(plan.kernel.runtimeStateSources.size()) +
                " runtime-state sources; " + std::to_string(runtimeArgument) + " were bound");
  const bool hasRangeTable = !rangeTableConsumers.empty();
  for (size_t m = 0; m < rangeConsumers.size(); ++m) {
    if (rangeConsumers[m].slotIndex < 0) continue;
    size_t expectedStates = 0;
    for (size_t s = 0; s < rangeConsumers[m].dispatch.runtimeState.size(); ++s) {
      if (hasRangeTable &&
          kernelspec::runtimeStateContent(rangeConsumers[m].dispatch, s) == kernelspec::RuntimeStateContent::SHAPE_TABLE)
        continue;
      ++expectedStates;
    }
    if (rangeConsumers[m].stagedBuffers.size() != expectedStates)
      return fail("range member " + std::to_string(m) + " binds " +
                  std::to_string(rangeConsumers[m].stagedBuffers.size()) + " of its " +
                  std::to_string(expectedStates) + " non-table runtime-state operands");
  }

  // ── Operand element-offset table ────────────────────────────────────────
  // Same trailing per-argument table recordOp() appends (see its comment
  // above): one little-endian i64 per argument above, in `arguments` order.
  const std::string offsetTableType = mlirContiguousMemrefBody({static_cast<LongType>(arguments.size())}, "i64");
  std::vector<uint8_t> offsetTableBytes(arguments.size() * sizeof(int64_t), 0);
  for (size_t a = 0; a < argumentOffsetSources.size(); ++a) {
    const int64_t value = static_cast<int64_t>(argumentOffsetSources[a].currentElementOffset);
    std::memcpy(offsetTableBytes.data() + a * sizeof(int64_t), &value, sizeof(int64_t));
  }
  const int offsetTableIndex = allocateStagedBuffer(std::move(offsetTableBytes));
  if (offsetTableIndex < 0) return fail("operand element-offset table allocation failed: " + lastRecordFailureReason_);
  OperandOffsetTable offsetTable;
  offsetTable.stagedBufferIndex = static_cast<size_t>(offsetTableIndex);
  offsetTable.sources = std::move(argumentOffsetSources);
  offsetTables_.push_back(std::move(offsetTable));

  VulkanDirectGgmlQmatmulPlan ggmlRangePlan;
  const bool collapsedGgmlRange =
      !members.empty() && plan.producer == 0 &&
      members[0].kind == kernelspec::RowProgramKind::ROW_GRAPH &&
      members[0].slot.opName == "ggml_qmatmul" &&
      planVulkanDirectGgmlQmatmulCollapsed(members[0], stages, members.front().slot.device,
                                           /*isRangeProducer=*/true, ggmlRangePlan);
  const bool fusedGgmlRange =
      collapsedGgmlRange && canFuseVulkanDirectGgmlRangeEpilogue(members, plan, stages, ggmlRangePlan);
  if (fusedGgmlRange) {
    ggmlRangePlan.fusedRangeEpilogue = true;
  }
  std::vector<uint8_t> scratchNeeded(stages.scratch.size(), collapsedGgmlRange ? 0u : 1u);
  if (collapsedGgmlRange && !fusedGgmlRange) {
    if (ggmlRangePlan.rangeOutScratchOrd >= 0 &&
        static_cast<size_t>(ggmlRangePlan.rangeOutScratchOrd) < scratchNeeded.size()) {
      scratchNeeded[static_cast<size_t>(ggmlRangePlan.rangeOutScratchOrd)] = 1u;
    }
    for (int buf : stages.stages.back().scratch) {
      if (buf >= 0 && static_cast<size_t>(buf) < scratchNeeded.size()) {
        scratchNeeded[static_cast<size_t>(buf)] = 1u;
      }
    }
  }

  // Stage scratch: recorder-owned device intermediates the range's stages
  // exchange (both intra-stage scratch and the materialized intra-range
  // producer/consumer values planDispatchRange() decided stay off the
  // argument list above), allocated once for the program.
  std::vector<int> scratchIndices(stages.scratch.size(), -1);
  std::vector<std::string> scratchTypes(stages.scratch.size());
  scratchBindings_.reserve(scratchBindings_.size() + stages.scratch.size());
  for (size_t b = 0; b < stages.scratch.size(); ++b) {
    const kernelspec::KernelScratch& scratch = stages.scratch[b];
    const std::string element = elementOf(scratch.type);
    if (element.empty() || scratch.elements < 0)
      return reject("Vulkan stores no " + DataTypeUtils::asString(scratch.type) + " scratch of " +
                    std::to_string(scratch.elements) + " elements");
    scratchTypes[b] = mlirContiguousMemrefBody({scratch.elements}, element);
    if (scratch.elements == 0 || !scratchNeeded[b]) continue;
    const VkDeviceSize bytes =
        static_cast<VkDeviceSize>(scratch.elements) * static_cast<VkDeviceSize>(DataTypeUtils::sizeOfElement(scratch.type));
    scratchIndices[b] = allocateReusableScratchBuffer(b, bytes, /*readBeforeWrite=*/false);
    if (scratchIndices[b] < 0) return fail("scratch " + std::to_string(b) + " allocation failed: " +
                                           lastRecordFailureReason_);
  }

  // The carrier-normalized range (vulkanCarrierRange): each member's carrier
  // descriptor in range order, with the plan wiring that joins them kept
  // (canonically renumbered) and the published ids renumbered alike, so
  // RowDispatchRangeToSpirv re-plans exactly the range admitted above.
  std::vector<kernelspec::SlotDescriptor> carriedMembers;
  std::vector<LongType> carriedOutputs;
  vulkanCarrierRange(members, admission.published, carriedMembers, carriedOutputs);
  // The members the lowering pass re-plans, and files each stage's primitive record under.
  std::vector<kernelspec::RowDispatch> carriedDispatches;
  carriedDispatches.reserve(carriedMembers.size());
  for (const kernelspec::SlotDescriptor& carried : carriedMembers)
    carriedDispatches.push_back(kernelspec::dispatchSlot(carried));
  {
    const kernelspec::DispatchRangePlan carriedPlan = kernelspec::planDispatchRange(carriedDispatches, carriedOutputs);
    if (!carriedPlan.ok()) return fail("the carrier-normalized range does not re-plan: " + carriedPlan.rejection);
    if (carriedPlan.kernel.inputs.size() != plan.kernel.inputs.size() ||
        carriedPlan.kernel.outputs.size() != plan.kernel.outputs.size())
      return fail("the carrier-normalized range plans a different kernel boundary than the admitted range");
  }
  const kernelspec::DeviceProfile& device = members.front().slot.device;

  // ── One dispatch per RANGE launch-order entry (never one per member) ──────
  // A range whose producer repeats a stage range runs that producer alone
  // (dispatchRangeStages), and its rounds expand exactly as recordOp's do.
  // The witness is published after the loop, as recordOp's is.
  kernelspec::LaneEmittedWitnessScope witnessScope;
  std::vector<std::string> stageTiers(stages.stages.size());
  bool reusedAnyStage = false;
  std::vector<size_t> launchOrder;
  const std::string launchFailure = kernelspec::stageLaunchOrder(stages, launchOrder);
  if (!launchFailure.empty()) return fail(launchFailure);
  if (collapsedGgmlRange) {
    const size_t epilogueStage = stages.stages.size() - 1;
    for (size_t si = 0; si < stages.stages.size(); ++si) {
      if (si == ggmlRangePlan.matmulStageIdx) continue;
      if (fusedGgmlRange && si == epilogueStage) {
        stageTiers[si] = "no launch: fused into direct ggml_qmatmul";
      } else if (si != epilogueStage) {
        stageTiers[si] = "no launch: collapsed into direct ggml_qmatmul";
      }
    }
    launchOrder = fusedGgmlRange
                      ? std::vector<size_t>{ggmlRangePlan.matmulStageIdx}
                      : std::vector<size_t>{ggmlRangePlan.matmulStageIdx, epilogueStage};
  }
  std::vector<uint8_t> stageDigested(stages.stages.size(), 0);
  ContentDigest programArtifact;
  bool reusedEveryStage = true;
  bool recordedAnyStage = false;
  for (size_t entry = 0; entry < launchOrder.size(); ++entry) {
    const size_t s = launchOrder[entry];
    const kernelspec::KernelStage& stage = stages.stages[s];
    // A stage of no rows writes no element (an empty output of a fused range) and opens no kernel
    // (SpirvSimtLane::beginKernel), so it records no dispatch — mirror recordOp's skip.
    if (stage.rows == 0) {
      stageTiers[s] = "no launch: the stage has 0 rows";
      continue;
    }
    if (collapsedGgmlRange && s == ggmlRangePlan.matmulStageIdx) {
      std::vector<OperandBinding*> operands = arguments;
      std::vector<std::string> types = argumentTypes;
      std::vector<uint8_t> writes = argumentWrites;
      if (ggmlRangePlan.quantType == 8 && (ggmlRangePlan.k % 4) == 0 &&
          !plan.inputs.empty() && plan.inputs[0].size() >= 2 &&
          members[0].slot.inputs.size() >= 2) {
        const int aArgIdx = plan.inputs[0][0].argument;
        const int wArgIdx = plan.inputs[0][1].argument;
        auto isExclusiveToMember0 = [&](int argIdx) -> bool {
          if (argIdx < 0 || static_cast<size_t>(argIdx) >= operands.size()) return false;
          for (size_t mi = 1; mi < plan.inputs.size(); ++mi) {
            for (const auto& inp : plan.inputs[mi]) {
              if (inp.argument == argIdx) return false;
            }
          }
          return true;
        };
        OperandOffsetTable* activeRangeOffsetTable = !offsetTables_.empty() ? &offsetTables_.back() : nullptr;
        auto tryRetypeRangeGgmlArg = [&](int argIdx, int64_t alignElems, VkDeviceSize vecBytes,
                                         const char* vecElemStr) -> bool {
          if (!isExclusiveToMember0(argIdx)) return false;
          const size_t idx = static_cast<size_t>(argIdx);
          OperandBinding* op = operands[idx];
          const LongType off = (activeRangeOffsetTable != nullptr && idx < activeRangeOffsetTable->sources.size())
                                   ? activeRangeOffsetTable->sources[idx].currentElementOffset
                                   : -1;
          if (op == nullptr || op->bytes < vecBytes || (op->bytes % vecBytes) != 0 ||
              (op->exactLenBytes % vecBytes) != 0 || off < 0 || (off % alignElems) != 0) {
            return false;
          }
          types[idx] = mlirContiguousMemrefBody({static_cast<LongType>(op->bytes / vecBytes)}, vecElemStr);
          if (activeRangeOffsetTable != nullptr && idx < activeRangeOffsetTable->sources.size()) {
            activeRangeOffsetTable->sources[idx].requiredOffsetAlign =
                std::max<uint8_t>(activeRangeOffsetTable->sources[idx].requiredOffsetAlign,
                                  static_cast<uint8_t>(alignElems));
          }
          return true;
        };
        const auto& rangeDev = members.front().slot.device;
        const bool preferVec2I32 = (rangeDev.subgroups && rangeDev.subgroupSize == 16);
        const bool retypedW = aArgIdx != wArgIdx &&
                              ((preferVec2I32 && tryRetypeRangeGgmlArg(wArgIdx, 8, 8, "vector<2xi32>")) ||
                               tryRetypeRangeGgmlArg(wArgIdx, 4, 4, "i32"));
        if (retypedW) {
          const DataType actDt = members[0].slot.inputs[0].type;
          if (actDt == DataType::HALF && rangeDev.fp16 && rangeDev.storage16) {
            tryRetypeRangeGgmlArg(aArgIdx, 4, 8, "vector<4xf16>");
          } else if (actDt == DataType::FLOAT32) {
            tryRetypeRangeGgmlArg(aArgIdx, 4, 16, "vector<4xf32>");
          }
        }
      }
      if (!fusedGgmlRange) {
        const int outBuf = ggmlRangePlan.rangeOutScratchOrd;
        if (outBuf < 0 || static_cast<size_t>(outBuf) >= stages.scratch.size()) {
          return fail("collapsed ggml_qmatmul range output scratch out of bounds");
        }
        const int outIdx = scratchIndices[static_cast<size_t>(outBuf)];
        OperandBinding* outScratch = outIdx >= 0 ? &scratchBindings_[static_cast<size_t>(outIdx)] : placeholderBinding();
        if (outScratch == nullptr) return fail("binding collapsed ggml_qmatmul range scratch failed: " + lastRecordFailureReason_);
        operands.push_back(outScratch);
        types.push_back(scratchTypes[static_cast<size_t>(outBuf)]);
        writes.push_back(outIdx >= 0 ? 1 : 0);
      }
      operands.push_back(&stagedBuffers_[static_cast<size_t>(offsetTableIndex)].operand);
      types.push_back(offsetTableType);
      writes.push_back(0);
      const size_t stageCode =
          fusedGgmlRange ? kVulkanGgmlQmatmulFusedRangeStageCode : kVulkanGgmlQmatmulCollapsedStageCode;
      const std::string module = vulkanRowDispatchRangeCarrier(
          types, carriedMembers, carriedOutputs, stageCode);
      if (module.empty()) return fail("collapsed ggml_qmatmul range stage has empty carrier");
      const std::string stageLabel =
          "stage " + std::to_string(s) + (fusedGgmlRange ? " ggml_qmatmul_fused (" : " ggml_qmatmul_direct (") +
          label + ")";
      declaredDispatchWrites_ = &writes;
      VulkanResolvedPipeline compiled;
      if (DSP_DIAG_ENABLED(TIMING)) {
        std::string sig = "range:";
        for (size_t mi = 0; mi < members.size(); ++mi) {
          if (mi > 0) sig += "+";
          if (mi == 4) {
            sig += "...(" + std::to_string(members.size()) + ")";
            break;
          }
          sig += members[mi].slot.opName;
        }
        sig += (fusedGgmlRange ? ":fused#" : ":direct#") + std::to_string(startSlot) + "-" + std::to_string(endSlot);
        tlsVulkanProfileLabelOverride_ = std::move(sig);
      }
      const bool recorded = recordCarrierStageDispatch(
          stageLabel,
          "rowdispatchrange:" + std::to_string(startSlot) + "-" + std::to_string(endSlot) + ":" +
              std::to_string(stageCode),
          module, static_cast<uint32_t>(ggmlRangePlan.gridX), 1u, operands, 1u, &compiled);
      tlsVulkanProfileLabelOverride_.clear();
      declaredDispatchWrites_ = nullptr;
      if (!recorded) return fail(lastRecordFailureReason_);
      if (compiled.artifactIdentity.empty()) return fail("successful pipeline has no device artifact identity");
      if (stageDigested[s] == 0) {
        stageDigested[s] = 1;
        stageTiers[s] = compiled.cacheTier;
        reusedAnyStage = reusedAnyStage || compiled.cacheReused;
        const std::string part = std::to_string(compiled.artifactIdentity.size()) + ":" + compiled.artifactIdentity;
        programArtifact.update(part.data(), part.size());
      }
      reusedEveryStage = reusedEveryStage && compiled.cacheReused;
      recordedAnyStage = true;
      continue;
    }
    std::vector<OperandBinding*> operands = arguments;
    std::vector<std::string> types = argumentTypes;
    std::vector<uint8_t> writes = argumentWrites;
    for (int buffer : stage.scratch) {
      if (buffer < 0 || static_cast<size_t>(buffer) >= stages.scratch.size())
        return fail("stage " + std::to_string(s) + " binds scratch " + std::to_string(buffer) + " of " +
                    std::to_string(stages.scratch.size()));
      const int index = scratchIndices[static_cast<size_t>(buffer)];
      OperandBinding* scratch = index >= 0 ? &scratchBindings_[static_cast<size_t>(index)] : placeholderBinding();
      if (scratch == nullptr) return fail("binding empty scratch failed: " + lastRecordFailureReason_);
      operands.push_back(scratch);
      types.push_back(scratchTypes[static_cast<size_t>(buffer)]);
      writes.push_back(index >= 0 ? 1 : 0);
    }
    operands.push_back(&stagedBuffers_[static_cast<size_t>(offsetTableIndex)].operand);
    types.push_back(offsetTableType);
    writes.push_back(0);
    std::vector<kernelspec::SlotDescriptor> carrierMembers;
    std::vector<std::string> carrierTypes;
    const bool useCanonicalRange = canonicalizeRuntimeExtentsRangeCarrier(
        carriedMembers, carriedDispatches, carriedOutputs, plan, stages, s,
        tables.traits(tables.accessor), types, argumentCanonicalizable, allBackingNarrow,
        carrierMembers, carrierTypes);
    const std::string module = useCanonicalRange
        ? vulkanRowDispatchRangeCarrier(carrierTypes, carrierMembers, carriedOutputs, s)
        : vulkanRowDispatchRangeCarrier(types, carriedMembers, carriedOutputs, s);
    if (module.empty()) return fail("stage " + std::to_string(s) + " has an argument with no memref type");
    const VulkanRowSchedule schedule = vulkanStageSchedule(stage.rows, stage.lanes, device, !stage.rowExtents.empty());
    int64_t dispatchGridX = schedule.gridX;
    if (s == 0 && members.size() == 2 && members[0].kind == kernelspec::RowProgramKind::MATMUL &&
        (members[0].slot.opName == "matmul" || members[0].slot.opName == "xw_plus_b")) {
      const kernelspec::KernelStages mStages = kernelspec::dispatchStages(members[0], tables.traits(tables.accessor));
      VulkanCoalescedMatmulPlan coalescedPlan;
      int64_t tiledGemmGridX = 0;
      int64_t tiledGemmBlockSize = 0;
      if (members[0].slot.opName == "matmul" &&
          planVulkanCoalescedMatmulRange(members, plan, mStages, device, coalescedPlan)) {
        dispatchGridX = coalescedPlan.gridX;
      } else if (planVulkanTiledGemmRange(members, plan, mStages, device, tiledGemmGridX, tiledGemmBlockSize)) {
        dispatchGridX = tiledGemmGridX;
      }
    } else if (s == 0 && members.size() >= 2 && members.size() <= 4 &&
               members[0].kind == kernelspec::RowProgramKind::REDUCE) {
      const kernelspec::KernelStages rStages = kernelspec::dispatchStages(members[0], tables.traits(tables.accessor));
      int64_t reduceGridX = 0;
      int64_t reduceBlockSize = 0;
      if (planVulkanDynamicReduceRange(members, plan, rStages, device, reduceGridX, reduceBlockSize)) {
        dispatchGridX = reduceGridX;
      }
    } else if (s == 0 && plan.producer < 0) {
      int64_t mapGridX = 0;
      int64_t mapBlockSize = 0;
      if (planVulkanDynamicPureMapRange(members, plan, stages, device, mapGridX, mapBlockSize)) {
        dispatchGridX = mapGridX;
      }
    } else if (!members.empty() && plan.producer == 0 && s + 1 < stages.stages.size() &&
               isVulkanDirectGgmlQmatmulElidedDequantStage(members[0], stages, s)) {
      dispatchGridX = 1;
    }
    if (stage.rows < 1 || dispatchGridX < 1 || dispatchGridX > static_cast<int64_t>(UINT32_MAX))
      return fail("stage " + std::to_string(s) + " has no launchable grid (" + std::to_string(stage.rows) + " rows)");
    const std::string stageLabel = "stage " + std::to_string(s) + " of " + std::to_string(stages.stages.size()) +
                                   " (" + label + ")";
    declaredDispatchWrites_ = &writes;
    VulkanResolvedPipeline compiled;
    if (DSP_DIAG_ENABLED(TIMING)) {
      std::string sig = "range:";
      for (size_t mi = 0; mi < members.size(); ++mi) {
        if (mi > 0) sig += "+";
        if (mi == 4) {
          sig += "...(" + std::to_string(members.size()) + ")";
          break;
        }
        sig += members[mi].slot.opName;
      }
      sig += ":" + std::to_string(s) + "#" + std::to_string(startSlot) + "-" + std::to_string(endSlot);
      tlsVulkanProfileLabelOverride_ = std::move(sig);
    }
    const bool recorded =
        recordCarrierStageDispatch(stageLabel, "rowdispatchrange:" + std::to_string(startSlot) + "-" +
                                   std::to_string(endSlot) + ":" + std::to_string(s), module,
                                   static_cast<uint32_t>(dispatchGridX), 1u, operands, 1u, &compiled);
    tlsVulkanProfileLabelOverride_.clear();
    declaredDispatchWrites_ = nullptr;
    if (!recorded) return fail(lastRecordFailureReason_);
    if (compiled.artifactIdentity.empty()) return fail("successful pipeline has no device artifact identity");
    if (stageDigested[s] == 0) {
      stageDigested[s] = 1;
      stageTiers[s] = compiled.cacheTier;
      reusedAnyStage = reusedAnyStage || compiled.cacheReused;
      const std::string part = std::to_string(compiled.artifactIdentity.size()) + ":" + compiled.artifactIdentity;
      programArtifact.update(part.data(), part.size());
    }
    reusedEveryStage = reusedEveryStage && compiled.cacheReused;
    recordedAnyStage = true;
  }
  if (!stages.stages.empty()) {
    const std::string artifact = "vulkan-program:" + programArtifact.hexDigest();
    lastRecordArtifact_ = artifact;
    for (const kernelspec::RowDispatch& member : members) {
      uint8_t& seenBits = recorderEvidenceStageBits(this, member, artifact);
      if ((seenBits & kEvSeenCompiled) == 0) {
        seenBits |= kEvSeenCompiled;
        kernelspec::recordCentralLaneEvidence(kernelspec::kEngineVulkan, member,
            kernelspec::CentralLaneEvidenceStage::COMPILED, artifact);
        ProgramEvidence evidence;
        evidence.dispatch = member;
        evidence.artifact = artifact;
        programEvidence_.push_back(std::move(evidence));
      }
      // A program whose every stage is empty compiled nothing, so it reused nothing.
      if (reusedEveryStage && recordedAnyStage && (seenBits & kEvSeenCacheReused) == 0) {
        seenBits |= kEvSeenCacheReused;
        kernelspec::recordCentralLaneEvidence(kernelspec::kEngineVulkan, member,
            kernelspec::CentralLaneEvidenceStage::CACHE_REUSED, artifact);
      }
    }
  }
  // Each member's witness: the union of the range kernel's stage slots under that member, or UNWITNESSED lines.
  if (!stages.stages.empty() && DSP_DIAG_ENABLED(COMPILE)) {
    const std::string program = kernelspec::emittedRangeProgram(kernelspec::kEngineVulkan, carriedDispatches);
    for (const kernelspec::RowDispatch& member : carriedDispatches)
      kernelspec::logEmittedWitness(kernelspec::kEngineVulkan, member, program, stages.stages.size(), stageTiers,
                                    reusedAnyStage);
  }
  for (RuntimeConsumer& consumer : rangeConsumers) {
    if (consumer.slotIndex >= 0) {
      if (consumer.hasGenerator) hasRuntimeGenerators_ = true;
      runtimeConsumers_.push_back(std::move(consumer));
    }
  }
  for (RangeShapeTableConsumer& table : rangeTableConsumers)
    rangeShapeTables_.push_back(std::move(table));

  DSP_DIAG(GRAPH_REPLAY, "VulkanSegmentRecorder: recorded %s members=%d stages=%d arguments=%d",
           label.c_str(), static_cast<int>(members.size()), static_cast<int>(stages.stages.size()),
           static_cast<int>(arguments.size()));
  return true;
}

// ─────────────────────────────────────────────────────────────────────────────
//  Device actuality around replay
// ─────────────────────────────────────────────────────────────────────────────

void VulkanSegmentRecorder::refreshExternalInputBindings(
    NDArray** externalInputs, int numExternalInputs,
    NDArray** internalSlotOutputs, int numInternalSlotOutputs) {
  const bool haveExternals = externalInputs != nullptr && numExternalInputs > 0;
  const bool haveInternals =
      internalSlotOutputs != nullptr && numInternalSlotOutputs > 0;
  if (haveExternals || haveInternals) {
    if (refreshableBindingsBuiltSize_ != bindings_.size() ||
        refreshOffsetCount_ != offsetTables_.size()) {
      refreshableBindings_.clear();
      uniqueExtRefs_.clear();
      uniqueIntRefs_.clear();
      std::unordered_map<int, size_t> seenExt;
      std::unordered_map<int, size_t> seenInt;
      for (auto& binding : bindings_) {
        if (binding.externalInputIndex >= 0 || binding.internalSourceSlotIndex >= 0) {
          refreshableBindings_.push_back(&binding);
          if (binding.externalInputIndex >= 0) {
            if (seenExt.emplace(binding.externalInputIndex, uniqueExtRefs_.size()).second) {
              uniqueExtRefs_.push_back({binding.externalInputIndex, nullptr, nullptr, 0, false});
            }
          } else if (binding.internalSourceSlotIndex >= 0) {
            if (seenInt.emplace(binding.internalSourceSlotIndex, uniqueIntRefs_.size()).second) {
              uniqueIntRefs_.push_back({binding.internalSourceSlotIndex, nullptr, nullptr, 0, false});
            }
          }
        }
      }
      for (const OperandOffsetTable& table : offsetTables_) {
        for (const OperandOffsetSource& source : table.sources) {
          if (source.externalInputIndex >= 0) {
            auto [it, inserted] =
                seenExt.emplace(source.externalInputIndex, uniqueExtRefs_.size());
            if (inserted) {
              uniqueExtRefs_.push_back({source.externalInputIndex, nullptr, nullptr, 0, true});
            } else {
              uniqueExtRefs_[it->second].tracksOffset = true;
            }
          } else if (source.internalSourceSlotIndex >= 0) {
            auto [it, inserted] =
                seenInt.emplace(source.internalSourceSlotIndex, uniqueIntRefs_.size());
            if (inserted) {
              uniqueIntRefs_.push_back({source.internalSourceSlotIndex, nullptr, nullptr, 0, true});
            } else {
              uniqueIntRefs_[it->second].tracksOffset = true;
            }
          }
        }
      }
      refreshableBindingsBuiltSize_ = bindings_.size();
      refreshOffsetCount_ = offsetTables_.size();
      refreshSnapValid_ = false;
    }

    if (refreshSnapValid_ &&
        snapHaveExt_ == haveExternals && snapNumExt_ == numExternalInputs &&
        snapHaveInt_ == haveInternals && snapNumInt_ == numInternalSlotOutputs) {
      bool allUnchanged = true;
      if (haveExternals) {
        for (const RefreshRefSnap& ref : uniqueExtRefs_) {
          if (ref.index >= numExternalInputs) continue;
          NDArray* arr = externalInputs[ref.index];
          if (arr != ref.arr ||
              (arr != nullptr &&
               (arr->dataBuffer() != ref.db ||
                (ref.tracksOffset && arr->offset() != ref.offset)))) {
            allUnchanged = false;
            break;
          }
        }
      }
      if (allUnchanged && haveInternals) {
        for (const RefreshRefSnap& ref : uniqueIntRefs_) {
          if (ref.index >= numInternalSlotOutputs) continue;
          NDArray* arr = internalSlotOutputs[ref.index];
          if (arr != ref.arr ||
              (arr != nullptr &&
               (arr->dataBuffer() != ref.db ||
                (ref.tracksOffset && arr->offset() != ref.offset)))) {
            allUnchanged = false;
            break;
          }
        }
      }
      if (allUnchanged) {
        return;
      }
    }

    for (OperandBinding* bindingPtr : refreshableBindings_) {
      auto& binding = *bindingPtr;
      NDArray* currentExt = nullptr;
      if (haveExternals && binding.externalInputIndex >= 0 &&
          binding.externalInputIndex < numExternalInputs) {
        currentExt = externalInputs[binding.externalInputIndex];
      } else if (haveInternals && binding.internalSourceSlotIndex >= 0 &&
                 binding.internalSourceSlotIndex < numInternalSlotOutputs) {
        currentExt = internalSlotOutputs[binding.internalSourceSlotIndex];
      } else {
        continue;
      }
      if (currentExt == nullptr) continue;
      DataBuffer* currentBuf = currentExt->dataBuffer();
      if (currentBuf == nullptr || currentBuf == binding.dataBuffer) continue;
      DSP_DIAG(GRAPH_REPLAY,
               "VulkanSegmentRecorder: refreshed %s binding idx=%d oldDb=%p newDb=%p",
               binding.externalInputIndex >= 0 ? "external input"
                                               : "internal producer-slot",
               binding.externalInputIndex >= 0 ? binding.externalInputIndex
                                               : binding.internalSourceSlotIndex,
               (void*)binding.dataBuffer, (void*)currentBuf);
      binding.dataBuffer = currentBuf;
      // Do NOT clear poolValidationCached_ here: poolValidationCached_ certifies
      // that every captured specialToken/generation in VulkanMemoryPool is still
      // live. The updated binding.dataBuffer is checked per-binding in
      // prepareReplayInputs() (special() == specialToken && exactLenBytes), so a
      // drifted external input still routes through tryRebindDriftedInput without
      // forcing 4,000+ mutex-locked pool.queryRecord() checks across static weights.
    }
    // A view's element offset can move every replay while its DataBuffer
    // stays the same (a KV-cache slice advancing one row per decode step).
    // Offsets are per ARGUMENT, not per interned binding: two arguments that
    // view one DataBuffer at different offsets each resolve their own.
    for (OperandOffsetTable& table : offsetTables_) {
      bool tableChanged = false;
      for (OperandOffsetSource& source : table.sources) {
        NDArray* current = nullptr;
        if (haveExternals && source.externalInputIndex >= 0 && source.externalInputIndex < numExternalInputs)
          current = externalInputs[source.externalInputIndex];
        else if (haveInternals && source.internalSourceSlotIndex >= 0 &&
                 source.internalSourceSlotIndex < numInternalSlotOutputs)
          current = internalSlotOutputs[source.internalSourceSlotIndex];
        if (current != nullptr) {
          const LongType off = current->offset();
          if (off != source.currentElementOffset) {
            source.currentElementOffset = off;
            tableChanged = true;
          }
        }
      }
      if (tableChanged) {
        offsetTablesDirty_ = true;
        allStagedClean_ = false;
        if (table.stagedBufferIndex < stagedBuffers_.size()) {
          stagedBuffers_[table.stagedBufferIndex].dirty = true;
        }
      }
    }

    // Record the deduplicated snapshot for the next steady-state replay.
    if (haveExternals) {
      for (RefreshRefSnap& ref : uniqueExtRefs_) {
        if (ref.index < numExternalInputs) {
          NDArray* arr = externalInputs[ref.index];
          ref.arr = arr;
          ref.db = arr != nullptr ? arr->dataBuffer() : nullptr;
          ref.offset = (arr != nullptr && ref.tracksOffset) ? arr->offset() : 0;
        } else {
          ref.arr = nullptr;
          ref.db = nullptr;
          ref.offset = 0;
        }
      }
    }
    if (haveInternals) {
      for (RefreshRefSnap& ref : uniqueIntRefs_) {
        if (ref.index < numInternalSlotOutputs) {
          NDArray* arr = internalSlotOutputs[ref.index];
          ref.arr = arr;
          ref.db = arr != nullptr ? arr->dataBuffer() : nullptr;
          ref.offset = (arr != nullptr && ref.tracksOffset) ? arr->offset() : 0;
        } else {
          ref.arr = nullptr;
          ref.db = nullptr;
          ref.offset = 0;
        }
      }
    }
    snapHaveExt_ = haveExternals;
    snapNumExt_ = numExternalInputs;
    snapHaveInt_ = haveInternals;
    snapNumInt_ = numInternalSlotOutputs;
    refreshSnapValid_ = true;
  }
}

std::string VulkanSegmentRecorder::bindingStaleReason(
    const OperandBinding& binding) const {
  if (binding.dataBuffer == nullptr) {
    return "dataBuffer is null";
  }
  if (binding.dataBuffer->special() != binding.specialToken) {
    return "DataBuffer::special() no longer matches the captured device "
           "token (buffer was rebound/reallocated since capture)";
  }
  VulkanAllocRecord record;
  VulkanMemoryPool& pool = VulkanMemoryPool::getInstance();
  if (!pool.queryRecord(binding.specialToken, record)) {
    return "pool has no record for the captured device token (allocation "
           "was freed and untracked since capture)";
  }
  if (record.buffer != binding.buffer) {
    return "pool record's VkBuffer handle differs from the one captured "
           "(reallocated under the same token with a new handle)";
  }
  if (record.generation != binding.generation) {
    // The token AND the VkBuffer handle both still compare equal to what was
    // captured, yet this is a different allocation than the one this binding
    // was recorded against: the token is a raw VA reservation and the handle
    // is driver-managed, and both are independently reusable once freed (ABA).
    // Without this check, the stale-but-coincidentally-matching binding would
    // fall through to a forced syncToSpecial()/allocateSpecial() later in
    // prepareReplayInputs, which throws "invalid Vulkan allocation identity"
    // from inside the allocator instead of being caught here and routed
    // through the existing, correct tryRebindDriftedInput() recovery path.
    return "pool record's allocation generation differs from the one "
           "captured (token/handle were reused by a different allocation "
           "since capture)";
  }
  if (record.logicalDevice != handle_->getDevice() ||
      record.deviceId != handle_->getDeviceId()) {
    return "pool record now resolves to a different Vulkan device than "
           "captured";
  }
  if (record.bufferSize < binding.bytes) {
    return "pool record's VkBuffer is now smaller than the captured "
           "binding size";
  }
  return std::string();
}

bool VulkanSegmentRecorder::reuseUnchangedRuntimeState(const void* slotsPtr,
                                                       uint64_t runtimeValueGen) {
  if (!runtimeStateFastReady_ || hasRuntimeGenerators_ || !allStagedClean_ ||
      slotsPtr == nullptr || runtimeValueGen == 0 ||
      lastRuntimeSlotsPtr_ != slotsPtr || lastRuntimeValueGen_ != runtimeValueGen) {
    return false;
  }
  runtimeStateFastReused_ = true;
  return true;
}

void VulkanSegmentRecorder::noteRuntimeStateSource(const void* slotsPtr,
                                                   uint64_t runtimeValueGen) {
  lastRuntimeSlotsPtr_ = slotsPtr;
  lastRuntimeValueGen_ = runtimeValueGen;
}

bool VulkanSegmentRecorder::refreshRuntimeStateBindings(const RuntimeStateResolver& resolve) {
  lastPrepareReplayInputsNeedsRecapture_ = false;
  lastPrepareReplayInputsFailureReason_.clear();
  runtimeStateFastReady_ = false;
  runtimeStateFastReused_ = false;
  lastRuntimeSlotsPtr_ = nullptr;
  lastRuntimeValueGen_ = 0;
  // Invalidate first: a failed partial refresh must never permit replay with
  // a mixture of this invocation's values and another owner's values.
  const auto invalidate = [&]() {
    for (auto& consumer : runtimeConsumers_) {
      consumer.valuesCurrent = false;
      consumer.valuesUnchanged = false;
      consumer.generator = nullptr;
    }
    for (auto& table : rangeShapeTables_) {
      table.valuesCurrent = false;
      table.valuesUnchanged = false;
    }
    return false;
  };
  invalidate();
  auto iArgsMatch = [](const RuntimeStateValues& values, const std::vector<LongType>& cached) -> bool {
    if (values.numIArgsView >= 0) {
      const size_t n = static_cast<size_t>(values.numIArgsView);
      if (cached.size() != n) return false;
      return n == 0 || std::memcmp(cached.data(), values.iArgsView, n * sizeof(LongType)) == 0;
    }
    return values.iArgs == cached;
  };
  auto tArgsMatch = [](const RuntimeStateValues& values, const std::vector<double>& cached) -> bool {
    if (values.numTArgsView >= 0) {
      const size_t n = static_cast<size_t>(values.numTArgsView);
      if (cached.size() != n) return false;
      for (size_t i = 0; i < n; ++i) {
        if (!(values.tArgsView[i] == cached[i])) return false;
      }
      return true;
    }
    return values.tArgs == cached;
  };
  auto tArgsEmpty = [](const RuntimeStateValues& values) -> bool {
    return values.numTArgsView >= 0 ? (values.numTArgsView == 0) : values.tArgs.empty();
  };
  auto materializeValues = [](RuntimeStateValues& values) {
    if (values.numIArgsView >= 0) {
      values.iArgs.assign(values.iArgsView, values.iArgsView + values.numIArgsView);
      values.numIArgsView = -1;
      values.iArgsView = nullptr;
    }
    if (values.numTArgsView >= 0) {
      values.tArgs.assign(values.tArgsView, values.tArgsView + values.numTArgsView);
      values.numTArgsView = -1;
      values.tArgsView = nullptr;
    }
  };
  for (auto& consumer : runtimeConsumers_) {
    RuntimeStateValues values;
    if (consumer.slotIndex < 0 || !resolve || !resolve(consumer.slotIndex, consumer.hasGenerator, values) ||
        (consumer.hasGenerator && values.generator == nullptr)) {
      lastPrepareReplayInputsFailureReason_ =
          "no live runtime-state values for recorded slot " + std::to_string(consumer.slotIndex);
      return invalidate();
    }
    if (!consumer.hasGenerator && consumer.everBound &&
        iArgsMatch(values, consumer.liveIArgs) && tArgsMatch(values, consumer.liveTArgs)) {
      consumer.valuesUnchanged = true;
      consumer.generator = nullptr;
      continue;
    }
    materializeValues(values);
    const std::string changed = kernelspec::runtimeStateBindingRejection(consumer.dispatch, values.iArgs, values.tArgs);
    if (!changed.empty()) {
      lastPrepareReplayInputsFailureReason_ = changed;
      // A source-class/policy change needs its own centrally canonicalized
      // artifact and descriptor ABI, never a reinterpretation of this one.
      lastPrepareReplayInputsNeedsRecapture_ = true;
      return invalidate();
    }
    consumer.liveIArgs = std::move(values.iArgs);
    consumer.liveTArgs = std::move(values.tArgs);
    consumer.generator = consumer.hasGenerator ? values.generator : nullptr;
    consumer.everBound = true;
    consumer.valuesUnchanged = false;
    for (size_t idx : consumer.stagedBuffers) {
      if (idx < stagedBuffers_.size()) {
        stagedBuffers_[idx].dirty = true;
        allStagedClean_ = false;
      }
    }
  }
  for (auto& table : rangeShapeTables_) {
    if (table.startSlot < 0 || !resolve) {
      lastPrepareReplayInputsFailureReason_ = "no live runtime-state values for recorded range shape table";
      return invalidate();
    }
    const bool canCheckUnchanged = table.everBound && table.memberIArgs.size() == table.members.size();
    bool allMembersUnchanged = canCheckUnchanged;
    if (!canCheckUnchanged) table.memberIArgs.resize(table.members.size());
    for (size_t m = 0; m < table.members.size(); ++m) {
      if (table.members[m].runtimeState.empty()) {
        table.memberIArgs[m].clear();
        continue;
      }
      const int slotIndex = table.startSlot + static_cast<int>(m);
      RuntimeStateValues values;
      if (!resolve(slotIndex, /*needsGenerator=*/false, values)) {
        lastPrepareReplayInputsFailureReason_ =
            "no live runtime-state values for recorded range member slot " + std::to_string(slotIndex);
        return invalidate();
      }
      if (allMembersUnchanged && tArgsEmpty(values) && iArgsMatch(values, table.memberIArgs[m])) {
        continue;
      }
      allMembersUnchanged = false;
      materializeValues(values);
      const std::string changed =
          kernelspec::runtimeStateBindingRejection(table.members[m], values.iArgs, values.tArgs);
      if (!changed.empty()) {
        lastPrepareReplayInputsFailureReason_ = changed;
        lastPrepareReplayInputsNeedsRecapture_ = true;
        return invalidate();
      }
      table.memberIArgs[m] = std::move(values.iArgs);
    }
    table.everBound = true;
    table.valuesUnchanged = allMembersUnchanged;
    if (!allMembersUnchanged && table.stagedBufferIndex < stagedBuffers_.size()) {
      stagedBuffers_[table.stagedBufferIndex].dirty = true;
      allStagedClean_ = false;
    }
  }
  bool anyGen = false;
  for (auto& consumer : runtimeConsumers_) {
    if (consumer.hasGenerator) anyGen = true;
    consumer.valuesCurrent = true;
  }
  hasRuntimeGenerators_ = anyGen;
  for (auto& table : rangeShapeTables_) table.valuesCurrent = true;
  return true;
}

bool VulkanSegmentRecorder::prepareReplayInputs(VulkanExecutionStream* stream) {
  const bool runtimeReusedThisReplay = runtimeStateFastReused_;
  runtimeStateFastReused_ = false;
  lastPrepareReplayInputsFailureReason_.clear();
  lastPrepareReplayInputsNeedsRecapture_ = false;
  lastPrepareReboundCopyBytes_.clear();
  if (handle_ == nullptr || stream == nullptr || !stream->isActive() ||
      stream->deviceId() != handle_->getDeviceId()) {
    lastPrepareReplayInputsFailureReason_ =
        "replay requires the captured exact-device execution stream";
    DSP_DIAG(GRAPH_REPLAY, "VulkanSegmentRecorder: replay requires the captured exact-device "
             "execution stream");
    return false;
  }

  if (!runtimeReusedThisReplay) {
    for (auto& consumer : runtimeConsumers_) consumer.replayPending = false;
  }

  VulkanMemoryPool& pool = VulkanMemoryPool::getInstance();

  // Check if the generation bands covering all previously validated captured
  // bindings & staged buffers are untouched since our last full validation pass.
  // Also track per-band intactness so a free/quarantine in one band (e.g. from a
  // dynamic segment in the same plan) only re-validates bindings in that band
  // instead of locking VulkanMemoryPool::queryRecord() for every static binding.
  bool poolBandsIntact = false;
  bool hasPerBandIntact = false;
  bool bandIntact[VulkanMemoryPool::kGenerationBandCount] = {};
  const bool clearEpochUnchanged = (pool.registryClearEpoch() == validatedClearEpoch_);
  if (poolValidationCached_ && clearEpochUnchanged) {
    poolBandsIntact = true;
    hasPerBandIntact = true;
    for (size_t i = 0; i < validatedBands_.size(); ++i) {
      const size_t band = validatedBands_[i];
      const bool ok = (pool.generationBandEpoch(band) == validatedBandEpochs_[i]);
      bandIntact[band] = ok;
      if (!ok) poolBandsIntact = false;
    }
  }
  // On the very first replay after capture (!poolValidationCached_), every
  // captured OperandBinding in bindings_ was just resolved via pool.queryRecord
  // during recording. If no covered binding band has seen a free/quarantine/clear
  // since the recorder's constructor snapshot, bindings_ can take the zero-lock
  // fast path immediately while stagedBuffers_ still perform their initial upload.
  bool captureBandsIntact = false;
  if (!poolValidationCached_ && validatedBands_.empty() &&
      validatedBandEpochs_.size() == VulkanMemoryPool::kGenerationBandCount &&
      clearEpochUnchanged) {
    captureBandsIntact = true;
    hasPerBandIntact = true;
    for (size_t b = 0; b < VulkanMemoryPool::kGenerationBandCount; ++b) {
      bandIntact[b] = (pool.generationBandEpoch(b) == validatedBandEpochs_[b]);
    }
    for (const auto& binding : bindings_) {
      if (binding.generation == 0 || !bandIntact[VulkanMemoryPool::generationBand(binding.generation)]) {
        captureBandsIntact = false;
        break;
      }
    }
  }
  const uint64_t passStartClearEpoch = poolBandsIntact ? validatedClearEpoch_ : pool.registryClearEpoch();
  uint64_t passStartBandEpochs[VulkanMemoryPool::kGenerationBandCount];
  if (!poolBandsIntact) {
    for (size_t b = 0; b < VulkanMemoryPool::kGenerationBandCount; ++b) {
      passStartBandEpochs[b] = pool.generationBandEpoch(b);
    }
  }
  bool allBindingsFastEligible = true;

  // ── Live rebind for a drifted frozen external input ─────────────────────
  // Mirrors NativeDynamicShapePlan_cudagraph.cu's refreshCapturedManagedAddress
  // (CUDA graph replay): a caller legitimately rebinding a frozen external
  // input or view base (e.g. associateArrayWithVariable on the Java side) is
  // NOT a staleness bug. CUDA does not patch its captured graph's kernel
  // node args when this happens -- it refreshes the bytes at the address
  // baked into the graph from the new live source via an async copy, leaving
  // the capture itself untouched. Mirror that here: copy fresh bytes from the
  // caller's new live buffer into the SAME VkBuffer this segment's recorded
  // command buffer already reads via its descriptor set (binding.buffer /
  // binding.specialToken). No descriptor rewrite, no re-record.
  //
  // Returns true when the rebind-by-copy succeeded and this binding is now
  // safe to replay against. Returns false (and records the precise reason)
  // when it is not: either the captured destination is truly gone with no
  // successor to refresh onto, the caller's replacement is not a valid
  // Vulkan allocation, or the shape/size genuinely changed since capture --
  // sets lastPrepareReplayInputsNeedsRecapture_ in that last case so the
  // caller invalidates this segment's captures and re-records instead of
  // treating it as an unrecoverable error.
  auto tryRebindDriftedInput = [&](OperandBinding& binding,
                                   const std::string& reason) -> bool {
    if (binding.writtenBySegment) {
      // A refresh-by-copy only moves bytes INTO the captured buffer. The
      // segment also writes this operand (an in-place state update), and that
      // write would land in the captured buffer instead of the caller's live
      // one, so the command buffer must be re-recorded against the live buffer.
      lastPrepareReplayInputsNeedsRecapture_ = true;
      lastPrepareReplayInputsFailureReason_ =
          "in-place written input moved before replay: " + reason +
          " -- needs segment recapture";
      return false;
    }
    // A caller's replacement array that was never previously touched by any
    // device op (e.g. a brand-new host-built NDArray handed straight to
    // sd.output(), such as a test that constructs a fresh input every call)
    // has no special()/device allocation yet, or has one that predates this
    // run and was never registered. CUDA graph replay's equivalent path
    // (refreshCapturedManagedAddress) never hits this because CUDA's
    // tickHostWrite()/lazy allocator always materializes a device pointer
    // the first time any op reads the array, well before replay sees it.
    // Vulkan's staging path (ensureAndSyncStagingBuffers) does the same for
    // the common contiguous case, but deliberately skips staging -- and so
    // skips that forced materialization -- for inputs whose layout fails
    // strideDescendingCAscendingF (e.g. an array with a stride-0 unit
    // dimension, which reads as "non-contiguous" even though it is): those
    // are bound directly to the caller's raw buffer instead, on the
    // assumption that its device allocation already exists and is address-
    // stable. That assumption does not hold for a freshly constructed
    // caller array. Force the allocation/sync here -- mirroring CUDA's
    // tickHostWrite/syncToSpecial guarantee -- before concluding there is no
    // valid successor to rebind onto.
    if (!binding.dataBuffer->isSpecialActual()) {
      binding.dataBuffer->syncToSpecial(/*forceSync=*/true);
    }
    void* newToken = binding.dataBuffer->special();
    // Resolve the caller's replacement FIRST. Whether the old captured
    // buffer is still alive only matters once we know a valid successor
    // actually exists to recover onto -- if there is no usable replacement
    // at all, nothing can be done regardless of the old buffer's state, and
    // this is the one case that must remain a hard, unrecoverable failure.
    if (newToken == nullptr) {
      lastPrepareReplayInputsFailureReason_ =
          "frozen input device binding changed before replay: " + reason +
          " (the caller supplied no replacement buffer at all -- no "
          "successor to rebind onto)";
      DSP_DIAG(GRAPH_REPLAY, "VulkanSegmentRecorder: %s",
                lastPrepareReplayInputsFailureReason_.c_str());
      return false;
    }
    VulkanAllocRecord newRecord;
    bool newTracked =
        pool.queryRecord(newToken, newRecord) &&
        newRecord.logicalDevice == handle_->getDevice() &&
        newRecord.deviceId == handle_->getDeviceId();
    if (!newTracked) {
      // Still not tracked even after the sync-on-demand above: the first
      // attempt may have been a no-op because isSpecialActual() already
      // (wrongly, for a never-allocated buffer) reported true, or the
      // buffer was allocated on a different logical device. Force a real
      // allocation pass once more and re-check before giving up -- this
      // matches allocateSpecial() being idempotent/cheap when a valid
      // allocation already exists.
      binding.dataBuffer->allocateSpecial();
      binding.dataBuffer->syncToSpecial(/*forceSync=*/true);
      newToken = binding.dataBuffer->special();
      newTracked = newToken != nullptr &&
          pool.queryRecord(newToken, newRecord) &&
          newRecord.logicalDevice == handle_->getDevice() &&
          newRecord.deviceId == handle_->getDeviceId();
    }
    if (!newTracked) {
      lastPrepareReplayInputsFailureReason_ =
          "frozen input device binding changed before replay: " + reason +
          " (the caller's replacement buffer is not a valid Vulkan "
          "allocation on the captured device -- no successor to rebind "
          "onto)";
      DSP_DIAG(GRAPH_REPLAY, "VulkanSegmentRecorder: %s",
                lastPrepareReplayInputsFailureReason_.c_str());
      return false;
    }

    // A valid successor exists. Now check whether the buffer this segment's
    // recorded command buffer is actually bound to (via its descriptor set)
    // still exists.
    VulkanAllocRecord oldRecord;
    const bool oldStillTracked =
        pool.queryRecord(binding.specialToken, oldRecord) &&
        oldRecord.buffer == binding.buffer &&
        oldRecord.generation == binding.generation &&
        oldRecord.logicalDevice == handle_->getDevice() &&
        oldRecord.deviceId == handle_->getDeviceId() &&
        oldRecord.bufferSize >= binding.bytes;
    if (!oldStillTracked) {
      // The captured VkBuffer itself was destroyed (freed/reallocated under
      // us), not merely re-pointed to new bytes. We cannot refresh bytes
      // into a destroyed buffer, and the segment's already-recorded command
      // buffer still references that destroyed handle via its descriptor
      // set, so replaying it verbatim is unsafe regardless of this binding.
      // Unlike the "no successor" case above, a valid live replacement DOES
      // exist here -- so this is recoverable, just not via a byte copy: fall
      // back to a full segment recapture, which will rebuild the command
      // buffer (and its descriptor set) against the caller's current live
      // buffer.
      lastPrepareReplayInputsNeedsRecapture_ = true;
      lastPrepareReplayInputsFailureReason_ =
          "frozen input's captured Vulkan buffer was destroyed before "
          "replay: " + reason +
          " (a valid successor buffer exists, but the destroyed buffer is "
          "still referenced by this segment's recorded command buffer -- "
          "needs segment recapture)";
      DSP_DIAG(GRAPH_REPLAY, "VulkanSegmentRecorder: %s",
                lastPrepareReplayInputsFailureReason_.c_str());
      return false;
    }
    const VkDeviceSize currentLenBytes =
        static_cast<VkDeviceSize>(binding.dataBuffer->getLenInBytes());
    if (currentLenBytes != binding.exactLenBytes ||
        newRecord.bufferSize < currentLenBytes) {
      // Genuine shape/size change: the recorded command buffer's pipeline
      // and indexing were built for the OLD length. A byte copy cannot fix
      // this -- the segment must be invalidated and re-recorded instead.
      lastPrepareReplayInputsNeedsRecapture_ = true;
      lastPrepareReplayInputsFailureReason_ =
          "frozen input size changed before replay: " + reason +
          " (capturedLenBytes=" + std::to_string(binding.exactLenBytes) +
          " liveLenBytes=" + std::to_string(currentLenBytes) +
          " -- needs segment recapture)";
      DSP_DIAG(GRAPH_REPLAY, "VulkanSegmentRecorder: %s",
                lastPrepareReplayInputsFailureReason_.c_str());
      return false;
    }
    if (!binding.dataBuffer->isSpecialActual()) {
      binding.dataBuffer->syncToSpecial(/*forceSync=*/true);
    }
    if (!pool.copyDeviceToDeviceAsync(binding.specialToken, newToken,
                                      binding.exactLenBytes, stream)) {
      lastPrepareReplayInputsFailureReason_ =
          "frozen input device binding changed before replay: " + reason +
          " (live rebind copy into the captured Vulkan buffer failed)";
      DSP_DIAG(GRAPH_REPLAY, "VulkanSegmentRecorder: %s",
                lastPrepareReplayInputsFailureReason_.c_str());
      return false;
    }
    lastPrepareReboundCopyBytes_.push_back(
        static_cast<uint64_t>(binding.exactLenBytes));
    DSP_DIAG(GRAPH_REPLAY,
             "VulkanSegmentRecorder: rebound frozen input -- refreshed "
             "captured buffer from drifted live binding (%s)",
             reason.c_str());
    return true;
  };

  std::vector<size_t> refreshedBindingIndices;
  for (size_t bi = 0; bi < bindings_.size(); ++bi) {
    auto& binding = bindings_[bi];
    // Zero-lock steady-state fast path: when this binding's generation band is
    // intact since last validation and this DataBuffer still points to the exact
    // captured specialToken with device-current data, pool.queryRecord() is
    // mathematically guaranteed to return the identical live record.
    const bool bindingBandOk =
        poolBandsIntact || captureBandsIntact ||
        (hasPerBandIntact && binding.generation != 0 &&
         bandIntact[VulkanMemoryPool::generationBand(binding.generation)]);
    if (bindingBandOk && binding.dataBuffer != nullptr &&
        binding.dataBuffer->special() == binding.specialToken &&
        binding.dataBuffer->getLenInBytes() == binding.exactLenBytes &&
        binding.dataBuffer->isSpecialActual()) {
      // isSpecialActual() is already true (_writeSpecial > _writePrimary ||
      // _readSpecial > _writePrimary); skipping readSpecial() here avoids
      // ~1,500 out-of-line atomic increments per replay on static weights and
      // device-current internal bindings.
      continue;
    }
    const char* role = binding.readBeforeWrite ? "input" : "output";
    try {
      std::string reason = bindingStaleReason(binding);
      if (!reason.empty()) {
        if (binding.readBeforeWrite && tryRebindDriftedInput(binding, reason)) {
          refreshedBindingIndices.push_back(bi);
          continue;
        }
        // A write-only output whose live slot buffer was replaced/reallocated
        // (e.g. a dynamic-shape segment or compaction op like Where whose output
        // slot resized between sentences) still has a valid live Vulkan buffer on
        // this device, but the recorded command buffer's descriptor sets still
        // reference the old VkBuffer handle. Signal recapture so the caller cleanly
        // re-records the segment against the live output buffer; fail closed if
        // no valid live Vulkan allocation exists.
        if (!binding.readBeforeWrite && binding.writtenBySegment && binding.dataBuffer != nullptr) {
          void* newToken = binding.dataBuffer->special();
          VulkanAllocRecord newRecord;
          bool newTracked =
              newToken != nullptr &&
              pool.queryRecord(newToken, newRecord) &&
              newRecord.logicalDevice == handle_->getDevice() &&
              newRecord.deviceId == handle_->getDeviceId();
          if (!newTracked) {
            binding.dataBuffer->allocateSpecial();
            newToken = binding.dataBuffer->special();
            newTracked =
                newToken != nullptr &&
                pool.queryRecord(newToken, newRecord) &&
                newRecord.logicalDevice == handle_->getDevice() &&
                newRecord.deviceId == handle_->getDeviceId();
          }
          if (newTracked) {
            lastPrepareReplayInputsNeedsRecapture_ = true;
            lastPrepareReplayInputsFailureReason_ =
                "frozen output device binding moved before replay: " + reason +
                " -- needs segment recapture";
            DSP_DIAG(GRAPH_REPLAY, "VulkanSegmentRecorder: %s",
                     lastPrepareReplayInputsFailureReason_.c_str());
            return false;
          }
        }
        if (lastPrepareReplayInputsFailureReason_.empty()) {
          lastPrepareReplayInputsFailureReason_ =
              std::string("frozen ") + role + " device binding changed before "
              "replay: " + reason;
          DSP_DIAG(GRAPH_REPLAY, "VulkanSegmentRecorder: frozen %s device binding changed "
                   "before replay: %s",
                   role, reason.c_str());
        }
        return false;
      }

      // CUDA uploads every operand before a launch, outputs included. An
      // output may be a view or may be written only in part, so a newer host
      // value must reach the device first; otherwise the next device-to-host
      // copy discards the host elements outside the written region.
      // Like CUDA's cudaMemcpyAsync on the launch stream, the upload is
      // enqueued on the replay stream ahead of the recorded dispatches (the
      // replay's leading barrier orders it) -- no host wait per operand.
      bool uploaded = false;
      if (!binding.dataBuffer->isSpecialActual()) {
        uploaded = true;
        void* hostBytes = binding.dataBuffer->primary();
        const VkDeviceSize hostLen =
            static_cast<VkDeviceSize>(binding.dataBuffer->getLenInBytes());
        if (hostBytes != nullptr && hostLen > 0 &&
            binding.dataBuffer->special() == binding.specialToken) {
          if (!pool.copyHostToDeviceAsync(binding.specialToken, hostBytes,
                                          hostLen, stream)) {
            lastPrepareReplayInputsFailureReason_ =
                std::string(role) + " host-to-device upload on the replay stream failed";
            DSP_DIAG(GRAPH_REPLAY, "VulkanSegmentRecorder: %s",
                      lastPrepareReplayInputsFailureReason_.c_str());
            return false;
          }
          binding.dataBuffer->readSpecial();
        } else {
          binding.dataBuffer->syncToSpecial(/*forceSync=*/true);
        }
      }
      if (uploaded) {
        reason = bindingStaleReason(binding);
        if (!reason.empty() ||
            (binding.readBeforeWrite &&
             !binding.dataBuffer->isSpecialActual())) {
          lastPrepareReplayInputsFailureReason_ =
              std::string(role) + " could not be synchronized to its captured "
              "Vulkan buffer" + (reason.empty() ? "" : (": " + reason));
          DSP_DIAG(GRAPH_REPLAY, "VulkanSegmentRecorder: %s could not be synchronized to "
                   "its captured Vulkan buffer%s%s",
                   role, reason.empty() ? "" : ": ", reason.c_str());
          return false;
        }
        refreshedBindingIndices.push_back(bi);
      }
      if (binding.readBeforeWrite) binding.dataBuffer->readSpecial();
    } catch (const std::exception& error) {
      safeSetErrorContext(1, error.what());
      lastPrepareReplayInputsFailureReason_ =
          std::string(role) + " device synchronization failed: " + error.what();
      DSP_DIAG(GRAPH_REPLAY, "VulkanSegmentRecorder: %s device synchronization failed: %s",
               role, error.what());
      return false;
    }
  }

  // Recorder-owned staged buffers (RUNTIME_STATE words, buffer-address
  // tables) that only this handle's command buffer reads. Host-visible
  // coherent memory is written in place once the previous replay finished
  // (UMA: no transfer at all; the submission that follows makes the host
  // write visible). VulkanMemoryPool maps device memory only on UMA devices,
  // so a discrete GPU always takes the staged path: the bytes are
  // snapshotted into a staging copy enqueued on the replay stream, which
  // joins the step submission and is ordered ahead of the dispatches by the
  // replay's leading barrier.
  auto uploadReplayBytes = [&](const OperandBinding& operand,
                               const VulkanAllocRecord& record,
                               const void* bytes, size_t count) -> bool {
    if (record.hostVisible && record.mappedPtr != nullptr &&
        (record.memoryPropertyFlags & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) != 0 &&
        pool.isHostAddressable(operand.specialToken) &&
        handle_->isReplayComplete()) {
      std::memcpy(operand.specialToken, bytes, count);
      return true;
    }
    return pool.copyHostToDeviceAsync(operand.specialToken, bytes,
                                      static_cast<VkDeviceSize>(count), stream);
  };
  auto uploadStaged = [&](StagedBuffer& staged) -> bool {
    if (poolBandsIntact && staged.uploaded && !staged.dirty) {
      return true;
    }
    const bool sameBytes = staged.uploaded &&
                           staged.uploadedBytes.size() == staged.bytes.size() &&
                           (staged.bytes.empty() ||
                            std::memcmp(staged.uploadedBytes.data(), staged.bytes.data(), staged.bytes.size()) == 0);
    if (poolBandsIntact && sameBytes) {
      staged.dirty = false;
      return true;
    }
    VulkanAllocRecord record;
    if (staged.operand.specialToken == nullptr ||
        !pool.queryRecord(staged.operand.specialToken, record) ||
        record.buffer != staged.operand.buffer ||
        record.logicalDevice != handle_->getDevice() ||
        record.deviceId != handle_->getDeviceId() ||
        record.logicalSize < staged.bytes.size()) {
      lastPrepareReplayInputsFailureReason_ = "captured recorder-owned staged buffer changed before replay";
      DSP_DIAG(GRAPH_REPLAY, "VulkanSegmentRecorder: %s", lastPrepareReplayInputsFailureReason_.c_str());
      return false;
    }
    // CUDA refreshes its argument table only when argTableGeneration moved;
    // the buffer is read-only to the recorded stages, so unchanged bytes in
    // the same allocation are already resident.
    if (sameBytes && staged.uploadedGeneration == record.generation) {
      staged.dirty = false;
      return true;
    }
    if (!uploadReplayBytes(staged.operand, record, staged.bytes.data(), staged.bytes.size())) {
      lastPrepareReplayInputsFailureReason_ = "staged buffer upload on the replay stream failed";
      DSP_DIAG(GRAPH_REPLAY, "VulkanSegmentRecorder: %s", lastPrepareReplayInputsFailureReason_.c_str());
      return false;
    }
    staged.uploadedBytes = staged.bytes;
    staged.uploadedGeneration = record.generation;
    staged.uploaded = true;
    staged.dirty = false;
    return true;
  };
  auto clearRuntimePending = [&]() {
    for (auto& consumer : runtimeConsumers_) consumer.replayPending = false;
    pendingStaging_ = kernelspec::RuntimeStateStaging();
  };

  // GENERATOR operands see an ordered copy advanced exactly as preceding
  // native consumers leave it. Scalars are materialized from current IArgs
  // with nullptr state: no lease, fake generator, draw or advancement. The
  // shared kernelspec::RuntimeStateStaging policy (RuntimeStateStaging.h)
  // owns both payloads; no op is special-cased. The staged copies are kept
  // in pendingStaging_ until markReplayOutputs() commits them after a
  // successful enqueue (device upload below is this lane's own glue).
  if (!runtimeReusedThisReplay) {
  pendingStaging_ = kernelspec::RuntimeStateStaging();
  kernelspec::RuntimeStateStaging& staging = pendingStaging_;
  for (RuntimeConsumer& consumer : runtimeConsumers_) {
    const bool indexed = !consumer.stateIndices.empty();
    const size_t expectedCount = indexed ? consumer.stateIndices.size() : consumer.dispatch.runtimeState.size();
    if ((consumer.hasGenerator && consumer.generator == nullptr) || !consumer.valuesCurrent ||
        consumer.stagedBuffers.size() != expectedCount) {
      lastPrepareReplayInputsFailureReason_ = "captured runtime-state binding changed before replay";
      DSP_DIAG(GRAPH_REPLAY, "VulkanSegmentRecorder: %s", lastPrepareReplayInputsFailureReason_.c_str());
      clearRuntimePending();
      return false;
    }
    if (!consumer.hasGenerator && consumer.valuesUnchanged) {
      bool allClean = true;
      for (size_t idx : consumer.stagedBuffers) {
        if (idx >= stagedBuffers_.size() || !stagedBuffers_[idx].uploaded || stagedBuffers_[idx].dirty) {
          allClean = false;
          break;
        }
      }
      if (allClean) {
        if (consumer.slotIndex >= 0) consumer.valuesCurrent = false;
        consumer.replayPending = true;
        continue;
      }
    }
    const auto operandBytes = staging.bind(consumer.dispatch, consumer.generator, consumer.liveIArgs, consumer.liveTArgs);
    for (size_t i = 0; i < consumer.stagedBuffers.size(); ++i) {
      const size_t s = indexed ? consumer.stateIndices[i] : i;
      if (s >= operandBytes.size()) {
        lastPrepareReplayInputsFailureReason_ =
            "runtime-state operand " + std::to_string(s) + " is out of range for captured dispatch";
        DSP_DIAG(GRAPH_REPLAY, "VulkanSegmentRecorder: %s", lastPrepareReplayInputsFailureReason_.c_str());
        clearRuntimePending();
        return false;
      }
      StagedBuffer& buffer = stagedBuffers_[consumer.stagedBuffers[i]];
      if (operandBytes[s].size() != buffer.bytes.size()) {
        lastPrepareReplayInputsFailureReason_ = "runtime-state operand " + std::to_string(s) + " now holds " +
                                                std::to_string(operandBytes[s].size()) + " bytes; the capture bound " +
                                                std::to_string(buffer.bytes.size());
        DSP_DIAG(GRAPH_REPLAY, "VulkanSegmentRecorder: %s", lastPrepareReplayInputsFailureReason_.c_str());
        clearRuntimePending();
        return false;
      }
      if (buffer.bytes != operandBytes[s]) {
        buffer.bytes = operandBytes[s];
        buffer.dirty = true;
        allStagedClean_ = false;
      }
    }
    // Every plan replay must explicitly resolve its current owner/values,
    // even when device pointers and the uploaded byte cache remain stable.
    if (consumer.slotIndex >= 0) consumer.valuesCurrent = false;
    consumer.replayPending = true;
  }

  // ADR-0194 R1: unified range SHAPE_TABLE staged buffers, rebuilt from each
  // member's live invocation IArgs before the generic staged-buffer upload loop.
  for (RangeShapeTableConsumer& table : rangeShapeTables_) {
    if (!table.valuesCurrent || table.stagedBufferIndex >= stagedBuffers_.size()) {
      lastPrepareReplayInputsFailureReason_ = "captured range shape-table binding changed before replay";
      DSP_DIAG(GRAPH_REPLAY, "VulkanSegmentRecorder: %s", lastPrepareReplayInputsFailureReason_.c_str());
      clearRuntimePending();
      return false;
    }
    StagedBuffer& buffer = stagedBuffers_[table.stagedBufferIndex];
    if (table.valuesUnchanged && buffer.uploaded && !buffer.dirty) {
      if (table.startSlot >= 0) table.valuesCurrent = false;
      continue;
    }
    std::vector<uint8_t> bytes = kernelspec::rangeShapeTableBytes(table.members, table.kernel, table.memberIArgs);
    if (bytes.size() != buffer.bytes.size()) {
      lastPrepareReplayInputsFailureReason_ = "range shape table now holds " + std::to_string(bytes.size()) +
                                              " bytes; the capture bound " + std::to_string(buffer.bytes.size());
      DSP_DIAG(GRAPH_REPLAY, "VulkanSegmentRecorder: %s", lastPrepareReplayInputsFailureReason_.c_str());
      clearRuntimePending();
      return false;
    }
    if (buffer.bytes != bytes) {
      buffer.bytes = std::move(bytes);
      buffer.dirty = true;
      allStagedClean_ = false;
    }
    if (table.startSlot >= 0) table.valuesCurrent = false;
  }
  }  // if (!runtimeReusedThisReplay)

  // Every recorded dispatch's trailing element-offset table: rebuild its
  // staged bytes in-place (zero per-token heap allocations) from each
  // argument's CURRENT element offset (already re-resolved by
  // refreshExternalInputBindings(), called by the owner before this).
  if (offsetTablesDirty_) {
    for (OperandOffsetTable& table : offsetTables_) {
      StagedBuffer& staged = stagedBuffers_[table.stagedBufferIndex];
      std::vector<uint8_t>& bytes = staged.bytes;
      const size_t needed = table.sources.size() * sizeof(int64_t);
      if (bytes.size() == needed) {
        bool changed = false;
        for (size_t i = 0; i < table.sources.size(); ++i) {
          int64_t prev = 0;
          std::memcpy(&prev, bytes.data() + i * sizeof(int64_t), sizeof(int64_t));
          const int64_t cur = static_cast<int64_t>(table.sources[i].currentElementOffset);
          if (table.sources[i].requiredOffsetAlign > 1 &&
              (cur < 0 || (cur % static_cast<int64_t>(table.sources[i].requiredOffsetAlign)) != 0)) {
            lastPrepareReplayInputsFailureReason_ =
                "operand element offset broke vectorized alignment requirement";
            DSP_DIAG(GRAPH_REPLAY, "VulkanSegmentRecorder: %s",
                     lastPrepareReplayInputsFailureReason_.c_str());
            clearRuntimePending();
            return false;
          }
          if (prev != cur) {
            std::memcpy(bytes.data() + i * sizeof(int64_t), &cur, sizeof(int64_t));
            changed = true;
          }
        }
        if (changed) {
          staged.dirty = true;
          allStagedClean_ = false;
        }
      } else {
        bytes.resize(needed);
        for (size_t i = 0; i < table.sources.size(); ++i) {
          const int64_t value = static_cast<int64_t>(table.sources[i].currentElementOffset);
          if (table.sources[i].requiredOffsetAlign > 1 &&
              (value < 0 || (value % static_cast<int64_t>(table.sources[i].requiredOffsetAlign)) != 0)) {
            lastPrepareReplayInputsFailureReason_ =
                "operand element offset broke vectorized alignment requirement";
            DSP_DIAG(GRAPH_REPLAY, "VulkanSegmentRecorder: %s",
                     lastPrepareReplayInputsFailureReason_.c_str());
            clearRuntimePending();
            return false;
          }
          std::memcpy(bytes.data() + i * sizeof(int64_t), &value, sizeof(int64_t));
        }
        staged.dirty = true;
        allStagedClean_ = false;
      }
    }
    offsetTablesDirty_ = false;
  }

  bool anyStagedUploaded = false;
  if (!poolBandsIntact || !allStagedClean_) {
    struct PendingInlineUpdate {
      StagedBuffer* staged = nullptr;
      VkBuffer buffer = VK_NULL_HANDLE;
      VkDeviceSize dstOffset = 0;
      VkDeviceSize size = 0;
      uint64_t generation = 0;
    };
    std::vector<PendingInlineUpdate> pendingInline;
    pendingInline.reserve(stagedBuffers_.size());
    for (StagedBuffer& staged : stagedBuffers_) {
      if (isEagerArenaSlice(&staged.operand)) {
        continue;
      }
      const bool stagedBandOk =
          poolBandsIntact ||
          (poolValidationCached_ && hasPerBandIntact && staged.uploaded &&
           staged.uploadedGeneration != 0 &&
           bandIntact[VulkanMemoryPool::generationBand(staged.uploadedGeneration)]);
      if (stagedBandOk && staged.uploaded && !staged.dirty) {
        continue;
      }
      const bool sameBytes = staged.uploaded &&
                             staged.uploadedBytes.size() == staged.bytes.size() &&
                             (staged.bytes.empty() ||
                              std::memcmp(staged.uploadedBytes.data(), staged.bytes.data(), staged.bytes.size()) == 0);
      if (stagedBandOk && sameBytes) {
        staged.dirty = false;
        continue;
      }
      VulkanAllocRecord record;
      if (staged.operand.specialToken == nullptr ||
          !pool.queryRecord(staged.operand.specialToken, record) ||
          record.buffer != staged.operand.buffer ||
          record.logicalDevice != handle_->getDevice() ||
          record.deviceId != handle_->getDeviceId() ||
          record.logicalSize < staged.bytes.size()) {
        lastPrepareReplayInputsFailureReason_ = "captured recorder-owned staged buffer changed before replay";
        DSP_DIAG(GRAPH_REPLAY, "VulkanSegmentRecorder: %s", lastPrepareReplayInputsFailureReason_.c_str());
        clearRuntimePending();
        return false;
      }
      if (sameBytes && staged.uploadedGeneration == record.generation) {
        staged.dirty = false;
        continue;
      }
      const VkDeviceSize byteSize = static_cast<VkDeviceSize>(staged.bytes.size());
#if defined(__ANDROID__)
      const bool preferInlineUpdate = byteSize > 0 && byteSize <= 65536u && (byteSize & 3u) == 0u;
#else
      const bool preferInlineUpdate = false;
#endif
      if (!preferInlineUpdate && record.hostVisible && record.mappedPtr != nullptr &&
          (record.memoryPropertyFlags & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) != 0 &&
          pool.isHostAddressable(staged.operand.specialToken) &&
          handle_->isReplayComplete()) {
        std::memcpy(staged.operand.specialToken, staged.bytes.data(), static_cast<size_t>(byteSize));
        staged.uploadedBytes = staged.bytes;
        staged.uploadedGeneration = record.generation;
        staged.uploaded = true;
        staged.dirty = false;
        anyStagedUploaded = true;
      } else if (byteSize > 0 && byteSize <= 65536u && (byteSize & 3u) == 0u) {
        pendingInline.push_back({&staged, record.buffer, 0, byteSize, record.generation});
      } else {
        if (!uploadReplayBytes(staged.operand, record, staged.bytes.data(), staged.bytes.size())) {
          lastPrepareReplayInputsFailureReason_ = "staged buffer upload on the replay stream failed";
          DSP_DIAG(GRAPH_REPLAY, "VulkanSegmentRecorder: %s", lastPrepareReplayInputsFailureReason_.c_str());
          clearRuntimePending();
          return false;
        }
        staged.uploadedBytes = staged.bytes;
        staged.uploadedGeneration = record.generation;
        staged.uploaded = true;
        staged.dirty = false;
        anyStagedUploaded = true;
      }
    }
    if (!pendingInline.empty()) {
      anyStagedUploaded = true;
      const uint64_t seq = stream->enqueueCommands([&](VkCommandBuffer cmd) -> bool {
        VkMemoryBarrier preBarrier = {};
        preBarrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        preBarrier.srcAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT |
                                   VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
        preBarrier.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        vkCmdPipelineBarrier(
            cmd,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
            VK_PIPELINE_STAGE_TRANSFER_BIT,
            0, 1, &preBarrier, 0, nullptr, 0, nullptr);
        for (const PendingInlineUpdate& u : pendingInline) {
          vkCmdUpdateBuffer(cmd, u.buffer, u.dstOffset, u.size, u.staged->bytes.data());
        }
        VkMemoryBarrier postBarrier = {};
        postBarrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        postBarrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        postBarrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT |
                                    VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
        vkCmdPipelineBarrier(
            cmd,
            VK_PIPELINE_STAGE_TRANSFER_BIT,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
            0, 1, &postBarrier, 0, nullptr, 0, nullptr);
        return true;
      });
      if (seq == 0) {
        lastPrepareReplayInputsFailureReason_ = "batched staged buffer upload on the replay stream failed";
        DSP_DIAG(GRAPH_REPLAY, "VulkanSegmentRecorder: %s", lastPrepareReplayInputsFailureReason_.c_str());
        clearRuntimePending();
        return false;
      }
      for (const PendingInlineUpdate& u : pendingInline) {
        u.staged->uploadedBytes = u.staged->bytes;
        u.staged->uploadedGeneration = u.generation;
        u.staged->uploaded = true;
        u.staged->dirty = false;
      }
    }
    allStagedClean_ = true;
  }

  if (!poolBandsIntact && allBindingsFastEligible) {
    bool bandPresent[VulkanMemoryPool::kGenerationBandCount] = {};
    for (const auto& binding : bindings_) {
      bandPresent[VulkanMemoryPool::generationBand(binding.generation)] = true;
    }
    for (const auto& staged : stagedBuffers_) {
      bandPresent[VulkanMemoryPool::generationBand(staged.uploadedGeneration)] = true;
    }
    validatedBands_.clear();
    validatedBandEpochs_.clear();
    for (size_t b = 0; b < VulkanMemoryPool::kGenerationBandCount; ++b) {
      if (bandPresent[b]) {
        validatedBands_.push_back(b);
        validatedBandEpochs_.push_back(passStartBandEpochs[b]);
      }
    }
    validatedClearEpoch_ = passStartClearEpoch;
    poolValidationCached_ = true;
  }

  // Wave 103: Run persistent weight pre-pack dispatches (conv1d:w_pack / lstmLayer:wh_pack)
  // ONLY on first replay or when any source weight DataBuffer/allocation/writeTick or staged
  // shape/offset table changed. Steady-state replays take the zero-dispatch fast path.
  if (gActivePrepackRecorders.load(std::memory_order_acquire) > 0) {
    struct PrepackSubmitItem {
      size_t itemIndex = 0;
      VkPipeline pipeline = VK_NULL_HANDLE;
      VkPipelineLayout pipelineLayout = VK_NULL_HANDLE;
      VkDescriptorSet descriptorSet = VK_NULL_HANDLE;
      uint32_t groupCountX = 1;
      uint32_t groupCountY = 1;
      uint32_t groupCountZ = 1;
      const DataBuffer* dataBuffer = nullptr;
      void* specialToken = nullptr;
      uint64_t generation = 0;
      LongType writeTick = -1;
    };
    std::vector<PrepackSubmitItem> toSubmit;
    {
      std::lock_guard<std::mutex> lock(prepackStateMutex());
      auto& states = prepackStates();
      auto it = states.find(this);
      if (it != states.end()) {
        const auto& items = it->second.items;
        for (size_t idx = 0; idx < items.size(); ++idx) {
          const VulkanPrepackDispatch& item = items[idx];
          if (item.weightBindingIndex >= bindings_.size()) continue;
          const OperandBinding& wb = bindings_[item.weightBindingIndex];
          if (wb.dataBuffer == nullptr) continue;
          bool wbRefreshed = false;
          for (size_t rbi : refreshedBindingIndices) {
            if (rbi == item.weightBindingIndex) {
              wbRefreshed = true;
              break;
            }
          }
          const LongType curWriteTick = wb.dataBuffer->lastWriteTick();
          const bool needPack =
              !item.packedValid || wbRefreshed || anyStagedUploaded ||
              wb.dataBuffer != item.packedDataBuffer ||
              wb.specialToken != item.packedSpecialToken ||
              wb.generation != item.packedGeneration ||
              curWriteTick != item.packedWriteTick;
          if (needPack) {
            toSubmit.push_back({idx, item.pipeline, item.pipelineLayout, item.descriptorSet,
                                item.groupCountX, item.groupCountY, item.groupCountZ,
                                wb.dataBuffer, wb.specialToken, wb.generation, curWriteTick});
          }
        }
      }
    }
    if (!toSubmit.empty()) {
      const uint64_t seq = stream->enqueueCommands([&](VkCommandBuffer cmd) -> bool {
        VkMemoryBarrier preBarrier = {};
        preBarrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        preBarrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
        preBarrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
        vkCmdPipelineBarrier(
            cmd,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            0, 1, &preBarrier, 0, nullptr, 0, nullptr);
        for (const PrepackSubmitItem& sub : toSubmit) {
          vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, sub.pipeline);
          vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, sub.pipelineLayout,
                                  0, 1, &sub.descriptorSet, 0, nullptr);
          vkCmdDispatch(cmd, sub.groupCountX, sub.groupCountY, sub.groupCountZ);
        }
        VkMemoryBarrier postBarrier = {};
        postBarrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        postBarrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        postBarrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
        vkCmdPipelineBarrier(
            cmd,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            0, 1, &postBarrier, 0, nullptr, 0, nullptr);
        return true;
      });
      if (seq == 0) {
        lastPrepareReplayInputsFailureReason_ = "persistent weight prepack submission failed";
        DSP_DIAG(GRAPH_REPLAY, "VulkanSegmentRecorder: %s", lastPrepareReplayInputsFailureReason_.c_str());
        clearRuntimePending();
        return false;
      }
      std::lock_guard<std::mutex> lock(prepackStateMutex());
      auto& states = prepackStates();
      auto it = states.find(this);
      if (it != states.end()) {
        auto& items = it->second.items;
        for (const PrepackSubmitItem& sub : toSubmit) {
          if (sub.itemIndex < items.size()) {
            VulkanPrepackDispatch& item = items[sub.itemIndex];
            item.packedValid = true;
            item.packedDataBuffer = sub.dataBuffer;
            item.packedSpecialToken = sub.specialToken;
            item.packedGeneration = sub.generation;
            item.packedWriteTick = sub.writeTick;
          }
        }
      }
    }
  }

  if (!hasRuntimeGenerators_ && allStagedClean_ && poolValidationCached_ &&
      lastRuntimeSlotsPtr_ != nullptr && lastRuntimeValueGen_ != 0) {
    runtimeStateFastReady_ = true;
  }

  return true;
}

std::function<void()> VulkanSegmentRecorder::replaySuccessCallback() {
  if (evidencePublication_ == nullptr) {
    if (programEvidence_.empty()) return {};
    evidencePublication_ = new EvidencePublication(std::move(programEvidence_));
    programEvidence_.clear();
  }
  if (evidencePublication_->published.load(std::memory_order_acquire)) return {};
  // Every attempt until a proven success has its own original-submission
  // callback. Rejection/discard only destroys this lease. Overlapping attempts
  // remain eligible, and the first real success publishes exactly once.
  // Once published, the atomic fast path allocates/copies nothing per token.
  return EvidenceCompletion(evidencePublication_);
}

void VulkanSegmentRecorder::markReplayOutputs() {
  commitPendingEagerWPackForRecorder(this);
  if (writtenBindingsBuiltSize_ != bindings_.size()) {
    writtenBindings_.clear();
    for (auto& binding : bindings_) {
      if (binding.writtenBySegment) writtenBindings_.push_back(&binding);
    }
    writtenBindingsBuiltSize_ = bindings_.size();
  }
  for (OperandBinding* bindingPtr : writtenBindings_) {
    if (bindingPtr->dataBuffer != nullptr) {
      bindingPtr->dataBuffer->writeSpecial();
    }
  }
  if (!vulkanIsEagerCaptureHint() && g_mirroredShapeMetadataCount.load(std::memory_order_acquire) > 0) {
    std::vector<MirroredShapeMetadataBinding> mirroredEntries;
    {
      std::lock_guard<std::mutex> lock(g_mirroredShapeMetadataMtx);
      auto it = g_mirroredShapeMetadataByRecorder.find(this);
      if (it != g_mirroredShapeMetadataByRecorder.end()) {
        mirroredEntries = it->second;
      }
    }
    for (const auto& entry : mirroredEntries) {
      if (entry.bindingIndex >= bindings_.size()) continue;
      auto& binding = bindings_[entry.bindingIndex];
      if (!binding.writtenBySegment || binding.dataBuffer == nullptr) continue;
      DataBuffer* db = binding.dataBuffer;
      if (db->isClosed() || !db->isSpecialActual() ||
          static_cast<size_t>(db->getLenInBytes()) < entry.bytes.size()) {
        continue;
      }
      if (db->primary() == nullptr) {
        db->allocatePrimary();
      }
      void* dst = db->primary();
      if (dst == nullptr) continue;
      if (std::memcmp(dst, entry.bytes.data(), entry.bytes.size()) != 0) {
        std::memcpy(dst, entry.bytes.data(), entry.bytes.size());
      }
      db->readPrimary();
    }
  }

  // Publish the generator copies prepareReplayInputs() staged and advanced in
  // record order, after successful enqueue. This mirrors CUDA's
  // successful-launch lifecycle; resetting the staging makes a duplicate
  // post-replay fixup publish nothing.
  if (hasRuntimeGenerators_) {
    pendingStaging_.commit();
    pendingStaging_ = kernelspec::RuntimeStateStaging();
    for (RuntimeConsumer& consumer : runtimeConsumers_) {
      if (!consumer.replayPending) continue;
      consumer.generator = nullptr;
      consumer.replayPending = false;
    }
  }
}

// ADR-0145: there is no per-replay device status-word readback
// (stream->synchronize()). checkIndices guards and layout tensor-bound guards
// are validated host-side at record time and on every refresh
// (refreshExternalInputBindings).

}  // namespace graph
}  // namespace sd

#endif  // defined(HAVE_VULKAN) && HAVE_VULKAN
