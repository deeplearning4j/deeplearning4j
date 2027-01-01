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

#include <graph/webgpu/WebPlanExporter.h>

#if defined(HAVE_VULKAN) && HAVE_VULKAN && defined(HAVE_MLIR) && HAVE_MLIR

#include <array/DataTypeUtils.h>
#include <graph/DspBufferColorMap.h>
#include <graph/GraphBackend.h>
#include <graph/PlanDefinition.h>
#include <graph/generated/graph_generated.h>
#include <graph/dispatch/LaneSegmentAdmission.h>
#include <graph/dispatch/RowDispatchSlot.h>
#include <graph/dispatch/RuntimeStateStaging.h>
#include <graph/kernelspec/DeviceProfile.h>
#include <graph/kernelspec/ElementTypeTable.h>
#include <graph/kernelspec/RowDispatch.h>
#include <graph/kernelspec/RuntimeShapeTable.h>
#include <graph/kernelspec/StageSchedule.h>
#include <graph/vulkan/VulkanLaneMetadata.h>
#include <graph/vulkan/VulkanOpLowerings.h>
#include <graph/vulkan/VulkanRowSchedule.h>

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <unordered_map>
#include <unordered_set>

namespace sd {
namespace graph {

// Forward declarations of specialized stage grid planners defined in VulkanOpLowerings.cpp
// (exact same planners that VulkanSegmentRecorder calls so exported WebGPU workgroups match
// the emitted shader's workgroup mapping 100%).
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

uint64_t alignUp(uint64_t value, uint64_t align) {
  if (align <= 1) return value;
  return (value + align - 1) & ~(align - 1);
}

uint64_t fnv1a64(const void* data, size_t len) {
  const auto* bytes = static_cast<const uint8_t*>(data);
  uint64_t hash = 14695981039346656037ULL;
  for (size_t i = 0; i < len; ++i) {
    hash ^= static_cast<uint64_t>(bytes[i]);
    hash *= 1099511628211ULL;
  }
  return hash;
}

std::string hex64(uint64_t v) {
  std::ostringstream os;
  os << std::hex << std::setfill('0') << std::setw(16) << v;
  return os.str();
}

WebDType toWebDType(DataType dt) {
  switch (dt) {
    case DataType::BOOL: return WebDType::BOOL;
    case DataType::HALF: return WebDType::FLOAT16;
    case DataType::BFLOAT16: return WebDType::BFLOAT16;
    case DataType::FLOAT32: return WebDType::FLOAT32;
    case DataType::DOUBLE: return WebDType::DOUBLE;
    case DataType::INT8: return WebDType::INT8;
    case DataType::INT16: return WebDType::INT16;
    case DataType::INT32: return WebDType::INT32;
    case DataType::INT64: return WebDType::INT64;
    case DataType::UINT8: return WebDType::UINT8;
    case DataType::UINT16: return WebDType::UINT16;
    case DataType::UINT32: return WebDType::UINT32;
    case DataType::UINT64: return WebDType::UINT64;
    case DataType::FLOAT8: return WebDType::FLOAT8;
    case DataType::FLOAT8_E5M2: return WebDType::FLOAT8_E5M2;
    default: return WebDType::UNKNOWN;
  }
}

WebShaderBindingKind toPlanBindingKind(WebGpuBindingKind k) {
  switch (k) {
    case WebGpuBindingKind::STORAGE_READ_ONLY: return WebShaderBindingKind::STORAGE_READ_ONLY;
    case WebGpuBindingKind::STORAGE_READ_WRITE: return WebShaderBindingKind::STORAGE_READ_WRITE;
    case WebGpuBindingKind::UNIFORM: return WebShaderBindingKind::UNIFORM;
  }
  return WebShaderBindingKind::STORAGE_READ_WRITE;
}

kernelspec::DeviceProfile buildWebGpuDeviceProfile(const WebGpuDeviceCaps& caps) {
  kernelspec::DeviceProfile device;
  device.engine = kernelspec::kEngineVulkan;
  device.deviceId = caps.shaderF16 ? "webgpu:core-f16" : "webgpu:core";
  device.acceleratorName = "WebGPU";
  device.ordinal = -1;

  device.storageTypes = {DataType::FLOAT32, DataType::INT32, DataType::UINT32};
  if (caps.shaderF16) {
    device.storageTypes.push_back(DataType::HALF);
  }
  device.computeTypes = {DataType::FLOAT32, DataType::HALF,  DataType::BFLOAT16, DataType::BOOL,  DataType::INT8,
                         DataType::UINT8,   DataType::INT16, DataType::UINT16,   DataType::INT32, DataType::UINT32};

  device.fp16 = caps.shaderF16;
  device.bf16 = false;
  device.fp8 = false;
  device.fp64 = false;
  device.int64 = false;
  device.int8 = false;
  device.storage16 = caps.shaderF16;
  device.storage8 = false;
  device.int8Dot = false;
  device.subgroups = caps.subgroups;
  device.atomics = true;
  device.hostMemory = false;
  device.maxWorkgroupSize = static_cast<int>(caps.maxComputeInvocationsPerWorkgroup);
  device.maxGroupCountX = static_cast<LongType>(caps.maxComputeWorkgroupsPerDimension);
  // W3C WebGPU core guarantees >= 16 KiB of workgroup storage on every compliant adapter
  // (maxComputeWorkgroupStorageSize >= 16384).
  device.sharedMemoryBytes = 16384;
  // Logical fold width for SIMT stage planning (e.g. attention workgroup fold tree);
  // SPIR-V subgroup shuffle emission stays gated on device.subgroups == true.
  device.subgroupSize = static_cast<int>(caps.subgroupSize > 0 ? caps.subgroupSize : 32u);
  return device;
}

const char* webGpuStorageElementSpelling(DataType type) {
  if (type == DataType::FLOAT8 || type == DataType::FLOAT8_E5M2) return "i8";
  return kernelspec::mlirElementSpelling(type, /*asStorage=*/true);
}

bool appendMemrefType(std::vector<std::string>& types, DataType type, int64_t elements,
                      std::string& failure) {
  const char* elem = webGpuStorageElementSpelling(type);
  if (elem == nullptr || *elem == '\0') {
    failure = "WebGPU SPIR-V has no storage element for " + DataTypeUtils::asString(type);
    return false;
  }
  types.emplace_back(std::to_string(std::max<int64_t>(elements, 1)) + "x" + elem);
  return true;
}

bool writeBinaryFile(const std::filesystem::path& path, const void* data, size_t size,
                     std::string& errorOut) {
  std::error_code ec;
  std::filesystem::create_directories(path.parent_path(), ec);
  if (ec) {
    errorOut = "failed to create directory '" + path.parent_path().string() + "': " + ec.message();
    return false;
  }
  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  if (!out.is_open()) {
    errorOut = "failed to open output file '" + path.string() + "'";
    return false;
  }
  if (size > 0) {
    out.write(reinterpret_cast<const char*>(data), static_cast<std::streamsize>(size));
  }
  if (!out.good()) {
    errorOut = "failed while writing '" + path.string() + "'";
    return false;
  }
  return true;
}

uint16_t rdLe16(const uint8_t* p) {
  return static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8);
}

uint32_t rdLe32(const uint8_t* p) {
  return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
         (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
}

uint64_t rdLe64(const uint8_t* p) {
  return static_cast<uint64_t>(rdLe32(p)) | (static_cast<uint64_t>(rdLe32(p + 4)) << 32);
}

int64_t rdBe64(const uint8_t* p) {
  return (static_cast<int64_t>(p[0]) << 56) | (static_cast<int64_t>(p[1]) << 48) |
         (static_cast<int64_t>(p[2]) << 40) | (static_cast<int64_t>(p[3]) << 32) |
         (static_cast<int64_t>(p[4]) << 24) | (static_cast<int64_t>(p[5]) << 16) |
         (static_cast<int64_t>(p[6]) << 8) | static_cast<int64_t>(p[7]);
}

// Scan a source `.sdz` (ZIP64) archive's STORED `.sdnb` entries and index every
// little-endian dense appended weight tensor so `plan.bin` can reference its exact
// byte range inside the `.sdnb` shard (`WebWeightStorage::SDZ_ENTRY_RANGE`) with zero duplication.
void indexSdzWeightRanges(const std::string& sdzPath,
                          std::unordered_map<std::string, WebSdzWeightRef>& out) {
  if (sdzPath.empty()) return;
  std::ifstream in(sdzPath, std::ios::binary | std::ios::ate);
  if (!in.is_open()) return;
  const std::streamoff fileEnd = in.tellg();
  if (fileEnd < 22) return;
  const uint64_t fileSize = static_cast<uint64_t>(fileEnd);

  const uint64_t tailLen = std::min<uint64_t>(fileSize, 65535u + 22u);
  const uint64_t tailStart = fileSize - tailLen;
  std::vector<uint8_t> tail(static_cast<size_t>(tailLen));
  in.seekg(static_cast<std::streamoff>(tailStart), std::ios::beg);
  in.read(reinterpret_cast<char*>(tail.data()), static_cast<std::streamsize>(tailLen));
  if (!in.good()) return;

  size_t eocdRel = std::string::npos;
  for (size_t i = tail.size() - 22 + 1; i > 0;) {
    --i;
    if (rdLe32(tail.data() + i) == 0x06054b50u) {
      eocdRel = i;
      break;
    }
  }
  if (eocdRel == std::string::npos) return;

  uint64_t numEntries = rdLe16(tail.data() + eocdRel + 10);
  uint64_t cdSize = rdLe32(tail.data() + eocdRel + 12);
  uint64_t cdOffset = rdLe32(tail.data() + eocdRel + 16);

  if (eocdRel >= 20 && rdLe32(tail.data() + eocdRel - 20) == 0x07064b50u) {
    const uint64_t eocd64Off = rdLe64(tail.data() + eocdRel - 12);
    if (eocd64Off + 56 <= fileSize) {
      uint8_t eocd64[56];
      in.seekg(static_cast<std::streamoff>(eocd64Off), std::ios::beg);
      in.read(reinterpret_cast<char*>(eocd64), 56);
      if (in.good() && rdLe32(eocd64) == 0x06064b50u) {
        numEntries = rdLe64(eocd64 + 32);
        cdSize = rdLe64(eocd64 + 40);
        cdOffset = rdLe64(eocd64 + 48);
      }
    }
  }
  if (cdOffset + cdSize > fileSize) return;

  std::vector<uint8_t> cd(static_cast<size_t>(cdSize));
  in.seekg(static_cast<std::streamoff>(cdOffset), std::ios::beg);
  in.read(reinterpret_cast<char*>(cd.data()), static_cast<std::streamsize>(cdSize));
  if (!in.good()) return;

  size_t pos = 0;
  for (uint64_t idx = 0; idx < numEntries && pos + 46 <= cd.size(); ++idx) {
    if (rdLe32(cd.data() + pos) != 0x02014b50u) break;
    const uint16_t method = rdLe16(cd.data() + pos + 10);
    const uint32_t rawComp = rdLe32(cd.data() + pos + 20);
    const uint32_t rawUncomp = rdLe32(cd.data() + pos + 24);
    const uint16_t nameLen = rdLe16(cd.data() + pos + 28);
    const uint16_t extraLen = rdLe16(cd.data() + pos + 30);
    const uint16_t commentLen = rdLe16(cd.data() + pos + 32);
    const uint32_t rawLocalOff = rdLe32(cd.data() + pos + 42);
    const size_t nextPos = pos + 46 + nameLen + extraLen + commentLen;
    if (nextPos > cd.size()) break;

    const std::string entryName(reinterpret_cast<const char*>(cd.data() + pos + 46), nameLen);
    uint64_t compSize = rawComp;
    uint64_t uncompSize = rawUncomp;
    uint64_t localOff = rawLocalOff;
    if (rawComp == 0xFFFFFFFFu || rawUncomp == 0xFFFFFFFFu || rawLocalOff == 0xFFFFFFFFu) {
      size_t ex = pos + 46 + nameLen;
      const size_t exEnd = ex + extraLen;
      while (ex + 4 <= exEnd) {
        const uint16_t fid = rdLe16(cd.data() + ex);
        const uint16_t fsz = rdLe16(cd.data() + ex + 2);
        ex += 4;
        if (ex + fsz > exEnd) break;
        if (fid == 0x0001u) {
          size_t p = ex;
          if (rawUncomp == 0xFFFFFFFFu && p + 8 <= ex + fsz) { uncompSize = rdLe64(cd.data() + p); p += 8; }
          if (rawComp == 0xFFFFFFFFu && p + 8 <= ex + fsz) { compSize = rdLe64(cd.data() + p); p += 8; }
          if (rawLocalOff == 0xFFFFFFFFu && p + 8 <= ex + fsz) { localOff = rdLe64(cd.data() + p); p += 8; }
          break;
        }
        ex += fsz;
      }
    }
    pos = nextPos;

    // Only STORED entries support zero-copy byte-range streaming.
    if (method != 0 || uncompSize < 36 || localOff + 30 > fileSize) continue;
    uint8_t localHdr[30];
    in.seekg(static_cast<std::streamoff>(localOff), std::ios::beg);
    in.read(reinterpret_cast<char*>(localHdr), 30);
    if (!in.good() || rdLe32(localHdr) != 0x04034b50u) continue;
    const uint64_t dataOff = localOff + 30u + rdLe16(localHdr + 26) + rdLe16(localHdr + 28);
    if (dataOff + uncompSize > fileSize) continue;

    // Read 32-byte SDNB header.
    uint8_t sdnbHdr[32];
    in.seekg(static_cast<std::streamoff>(dataOff), std::ios::beg);
    in.read(reinterpret_cast<char*>(sdnbHdr), 32);
    if (!in.good() || std::memcmp(sdnbHdr, "SDNB", 4) != 0) continue;

    const int64_t manifestOff = rdBe64(sdnbHdr + 8);
    const int64_t metadataOff = rdBe64(sdnbHdr + 24);
    if (metadataOff < 32 || manifestOff <= metadataOff ||
        static_cast<uint64_t>(manifestOff) > uncompSize) {
      continue;
    }

    // Read ONLY the small FlatGraph metadata section (skipping gigabytes of appended weights).
    // FlatBuffers size-prefixed or root-offset layout sits at [metadataOff .. appendedDataBase].
    // Cap metadata read at min(manifestOff - metadataOff, 64 MiB) — appended weights live at the end.
    const uint64_t metaRegion = static_cast<uint64_t>(manifestOff - metadataOff);
    const uint64_t metaReadLen = std::min<uint64_t>(metaRegion, 64ull * 1024ull * 1024ull);
    std::vector<uint8_t> metaBuf(static_cast<size_t>(metaReadLen));
    in.seekg(static_cast<std::streamoff>(dataOff + static_cast<uint64_t>(metadataOff)), std::ios::beg);
    in.read(reinterpret_cast<char*>(metaBuf.data()), static_cast<std::streamsize>(metaReadLen));
    if (!in.good()) continue;

    flatbuffers::Verifier verifier(metaBuf.data(), metaBuf.size());
    if (!verifier.VerifyBuffer<::graph::FlatGraph>(nullptr)) continue;
    const auto* fg = ::graph::GetFlatGraph(metaBuf.data());
    if (fg == nullptr || fg->variables() == nullptr) continue;

    uint64_t maxAppendedExtent = 0;
    for (unsigned int vi = 0; vi < fg->variables()->size(); ++vi) {
      const auto* v = fg->variables()->Get(vi);
      const auto* fa = (v != nullptr) ? v->ndarray() : nullptr;
      if (fa == nullptr || fa->appendedDataLength() <= 0 || fa->appendedDataOffset() < 0) continue;
      maxAppendedExtent = std::max<uint64_t>(
          maxAppendedExtent,
          static_cast<uint64_t>(fa->appendedDataOffset()) + static_cast<uint64_t>(fa->appendedDataLength()));
    }
    if (maxAppendedExtent == 0 || maxAppendedExtent > static_cast<uint64_t>(manifestOff)) continue;
    const uint64_t appendedDataBase = static_cast<uint64_t>(manifestOff) - maxAppendedExtent;
    if (appendedDataBase < static_cast<uint64_t>(metadataOff)) continue;

    for (unsigned int vi = 0; vi < fg->variables()->size(); ++vi) {
      const auto* v = fg->variables()->Get(vi);
      if (v == nullptr || v->name() == nullptr) continue;
      const auto* fa = v->ndarray();
      if (fa == nullptr || fa->appendedDataLength() <= 0 || fa->appendedDataOffset() < 0) continue;
      // Only reference raw bytes directly when stored little-endian (matching WebGPU).
      if (fa->byteOrder() != ::graph::ByteOrder_LE) continue;
      const std::string varName = v->name()->str();
      if (out.find(varName) != out.end()) continue;
      WebSdzWeightRef ref;
      ref.sdzEntryName = entryName;
      ref.sdzEntryOffset = appendedDataBase + static_cast<uint64_t>(fa->appendedDataOffset());
      ref.byteLength = static_cast<uint64_t>(fa->appendedDataLength());
      out.emplace(varName, std::move(ref));
    }
  }
}

}  // namespace

WebPlanExportResult exportWebPlan(const NativeDynamicShapePlan* plan,
                                  NDArray** externalInputs, int numExternalInputs,
                                  NDArray** outputSlots, int totalOutputSlots,
                                  const WebPlanExportOptions& options) {
  WebPlanExportResult result;
  auto fail = [&](const std::string& msg) {
    result.ok = false;
    result.errorMessage = msg;
    return result;
  };

  if (plan == nullptr) return fail("exportWebPlan: plan is null");
  const PlanDefinition* def = plan->getPlanDefinition();
  if (def == nullptr) return fail("exportWebPlan: plan has no PlanDefinition");
  const NativeSlot* slots = plan->getSlots();
  const int numSlots = def->numSlots();
  if (slots == nullptr && numSlots > 0) return fail("exportWebPlan: plan slots are null");
  if (options.outputDirectory.empty()) return fail("exportWebPlan: outputDirectory is empty");

  ensureVulkanKernelLaneMetadata();
  kernelspec::RegisteredLaneTables tables;
  if (!kernelspec::findLaneTables(kernelspec::kEngineVulkan, tables) || tables.traits == nullptr) {
    return fail("exportWebPlan: Vulkan/SPIR-V KernelSpec lane tables are not registered");
  }

  const kernelspec::DeviceProfile device = buildWebGpuDeviceProfile(options.caps);
  const kernelspec::LaneTableTraits laneTraits = tables.traits(tables.accessor);
  const uint64_t slabLimit = std::max<uint64_t>(options.caps.maxStorageBufferBindingSize, 4096u);
  const uint64_t offsetAlign = std::max<uint64_t>(options.caps.minStorageBufferOffsetAlignment, 256u);

  WebPlan webPlan;
  if (options.caps.shaderF16) {
    webPlan.flags |= static_cast<uint32_t>(WebPlanFlag::REQUIRES_SHADER_F16);
  }
  if (options.caps.subgroups) {
    webPlan.flags |= static_cast<uint32_t>(WebPlanFlag::REQUIRES_SUBGROUPS);
  }

  std::unordered_set<int> requestedOutputs;
  const int* reqOutIndices = def->requestedOutputSlotIndices();
  for (int i = 0; i < def->numRequestedOutputs(); ++i) {
    if (reqOutIndices != nullptr) requestedOutputs.insert(reqOutIndices[i]);
  }

  // Track mapping from external input ordinal & output slot ordinal to (bufferId, byteOffset, byteSize).
  struct BufferSlice {
    uint32_t bufferId = 0;
    uint64_t offset = 0;
    uint64_t size = 0;
  };
  std::vector<BufferSlice> extSlices(static_cast<size_t>(std::max(0, numExternalInputs)));
  std::vector<BufferSlice> slotSlices(static_cast<size_t>(std::max(0, totalOutputSlots)));

  std::unordered_map<std::string, WebSdzWeightRef> effectiveWeightRefs = options.sdzWeightRefs;
  if (!options.sourceSdzPath.empty()) {
    indexSdzWeightRanges(options.sourceSdzPath, effectiveWeightRefs);
  }

  // Active WeightSlab packer: packs constant/variable weights at 256-byte alignment into slabs <= slabLimit.
  uint32_t currentWeightSlabId = kSdwpNoBinding;
  uint64_t currentWeightSlabCursor = 0;

  auto allocWeightSlice = [&](uint64_t byteLen, const std::string& weightName, DataType dt,
                              NDArray* arr) -> BufferSlice {
    const uint64_t paddedLen = alignUp(std::max<uint64_t>(byteLen, 4u), 4u);
    if (currentWeightSlabId == kSdwpNoBinding ||
        alignUp(currentWeightSlabCursor, offsetAlign) + paddedLen > slabLimit) {
      WebBufferDesc slab;
      slab.id = static_cast<uint32_t>(webPlan.buffers.size());
      slab.kind = WebBufferKind::WEIGHT_SLAB;
      slab.dtype = WebDType::UINT8;
      slab.colorId = kSdwpNoColor;
      slab.byteSize = 0;
      slab.name = "weights_slab_" + std::to_string(slab.id);
      currentWeightSlabId = slab.id;
      currentWeightSlabCursor = 0;
      webPlan.buffers.push_back(std::move(slab));
    }
    const uint64_t alignedOff = alignUp(currentWeightSlabCursor, offsetAlign);
    currentWeightSlabCursor = alignedOff + paddedLen;
    webPlan.buffers[currentWeightSlabId].byteSize = currentWeightSlabCursor;

    WebWeightDesc w;
    w.targetBufferId = currentWeightSlabId;
    w.targetOffset = alignedOff;
    w.byteLength = byteLen;
    w.dtype = toWebDType(dt);
    w.name = weightName;

    auto refIt = effectiveWeightRefs.find(weightName);
    if (refIt != effectiveWeightRefs.end() && refIt->second.byteLength == byteLen) {
      w.storageKind = WebWeightStorage::SDZ_ENTRY_RANGE;
      w.sdzEntryName = refIt->second.sdzEntryName;
      w.sdzEntryOffset = refIt->second.sdzEntryOffset;
    } else {
      w.storageKind = WebWeightStorage::INLINE_BYTES;
      if (arr != nullptr && byteLen > 0 && arr->dataBuffer() != nullptr) {
        arr->syncToHost();
        if (arr->dataBuffer()->primary() != nullptr) {
          const auto* ptr = static_cast<const uint8_t*>(arr->dataBuffer()->primary()) +
                            static_cast<size_t>(arr->offset()) * DataTypeUtils::sizeOf(dt);
          w.inlineBytes.assign(ptr, ptr + byteLen);
        }
      }
    }
    webPlan.weights.push_back(std::move(w));
    return BufferSlice{currentWeightSlabId, alignedOff, paddedLen};
  };

  auto allocInlineConstSlice = [&](const std::vector<uint8_t>& bytes, const std::string& constName,
                                   DataType dt) -> BufferSlice {
    const uint64_t byteLen = static_cast<uint64_t>(bytes.size());
    const uint64_t paddedLen = alignUp(std::max<uint64_t>(byteLen, 4u), 4u);
    if (currentWeightSlabId == kSdwpNoBinding ||
        alignUp(currentWeightSlabCursor, offsetAlign) + paddedLen > slabLimit) {
      WebBufferDesc slab;
      slab.id = static_cast<uint32_t>(webPlan.buffers.size());
      slab.kind = WebBufferKind::WEIGHT_SLAB;
      slab.dtype = WebDType::UINT8;
      slab.colorId = kSdwpNoColor;
      slab.byteSize = 0;
      slab.name = "weights_slab_" + std::to_string(slab.id);
      currentWeightSlabId = slab.id;
      currentWeightSlabCursor = 0;
      webPlan.buffers.push_back(std::move(slab));
    }
    const uint64_t alignedOff = alignUp(currentWeightSlabCursor, offsetAlign);
    currentWeightSlabCursor = alignedOff + paddedLen;
    webPlan.buffers[currentWeightSlabId].byteSize = currentWeightSlabCursor;

    WebWeightDesc w;
    w.targetBufferId = currentWeightSlabId;
    w.targetOffset = alignedOff;
    w.byteLength = byteLen;
    w.dtype = toWebDType(dt);
    w.name = constName;
    w.storageKind = WebWeightStorage::INLINE_BYTES;
    w.inlineBytes = bytes;
    webPlan.weights.push_back(std::move(w));
    return BufferSlice{currentWeightSlabId, alignedOff, paddedLen};
  };

  // Shared zero-filled trailing offset tables (keyed by number of i64 entries) and kernel status buffer.
  std::unordered_map<size_t, BufferSlice> zeroOffsetTableCache;
  auto getZeroOffsetTableSlice = [&](size_t numArgs) -> BufferSlice {
    const size_t count = std::max<size_t>(numArgs, 1u);
    auto it = zeroOffsetTableCache.find(count);
    if (it != zeroOffsetTableCache.end()) return it->second;
    std::vector<uint8_t> zeros(count * sizeof(int64_t), 0u);
    BufferSlice sl = allocInlineConstSlice(zeros, "offset_table_" + std::to_string(count), DataType::INT64);
    zeroOffsetTableCache.emplace(count, sl);
    return sl;
  };

  BufferSlice sharedStatusSlice{kSdwpNoBinding, 0, 0};
  auto getStatusRecordSlice = [&]() -> BufferSlice {
    if (sharedStatusSlice.bufferId != kSdwpNoBinding) return sharedStatusSlice;
    const uint64_t bytes =
        alignUp(static_cast<uint64_t>(KERNEL_STATUS_WORDS) * sizeof(int32_t), 4u);
    WebBufferDesc buf;
    buf.id = static_cast<uint32_t>(webPlan.buffers.size());
    buf.kind = WebBufferKind::INTERMEDIATE_ARENA;
    buf.dtype = WebDType::INT32;
    buf.colorId = kSdwpNoColor;
    buf.byteSize = bytes;
    buf.name = "kernel_status_record";
    sharedStatusSlice = BufferSlice{buf.id, 0, bytes};
    webPlan.buffers.push_back(std::move(buf));
    return sharedStatusSlice;
  };

  // 1. Register external inputs (public placeholders -> ExternalInput; model parameters/constants -> WeightSlab).
  const auto& extNames = def->externalInputNames();
  const auto& extIsVar = def->externalInputIsVariable();
  std::unordered_set<int> publicInputSet(options.publicInputIndices.begin(), options.publicInputIndices.end());
  const bool hasExplicitPublicInputs = !publicInputSet.empty();
  for (int i = 0; i < numExternalInputs; ++i) {
    NDArray* arr = externalInputs != nullptr ? externalInputs[i] : nullptr;
    const std::string name =
        (i < static_cast<int>(extNames.size())) ? extNames[static_cast<size_t>(i)] : ("ext_" + std::to_string(i));
    const bool isWeight = hasExplicitPublicInputs
                              ? (publicInputSet.count(i) == 0)
                              : !((i < static_cast<int>(extIsVar.size())) && extIsVar[static_cast<size_t>(i)]);
    const DataType dt = arr != nullptr ? arr->dataType() : DataType::FLOAT32;
    const uint64_t byteLen =
        arr != nullptr ? static_cast<uint64_t>(arr->lengthOf()) * DataTypeUtils::sizeOf(dt) : 0u;

    if (isWeight) {
      extSlices[static_cast<size_t>(i)] = allocWeightSlice(byteLen, name, dt, arr);
    } else {
      WebBufferDesc buf;
      buf.id = static_cast<uint32_t>(webPlan.buffers.size());
      buf.kind = WebBufferKind::EXTERNAL_INPUT;
      buf.dtype = toWebDType(dt);
      buf.colorId = kSdwpNoColor;
      buf.byteSize = alignUp(std::max<uint64_t>(byteLen, 4u), 4u);
      buf.name = name;
      if (arr != nullptr) {
        for (int d = 0; d < arr->rankOf(); ++d) buf.shape.push_back(arr->sizeAt(d));
      }
      extSlices[static_cast<size_t>(i)] = BufferSlice{buf.id, 0, buf.byteSize};
      webPlan.buffers.push_back(std::move(buf));
    }
  }

  // 2. Register output slots (requested outputs -> ExternalOutput; intermediates -> colored IntermediateArena).
  std::unordered_map<int, std::string> requestedOutputNameBySlot;
  if (reqOutIndices != nullptr) {
    for (int ri = 0; ri < def->numRequestedOutputs(); ++ri) {
      if (static_cast<size_t>(ri) < options.requestedOutputNames.size() &&
          !options.requestedOutputNames[static_cast<size_t>(ri)].empty()) {
        requestedOutputNameBySlot.emplace(reqOutIndices[ri],
                                          options.requestedOutputNames[static_cast<size_t>(ri)]);
      }
    }
  }
  const DspBufferColorMap& colorMap = plan->bufferColorMap();
  for (int s = 0; s < totalOutputSlots; ++s) {
    NDArray* arr = outputSlots != nullptr ? outputSlots[s] : nullptr;
    const DataType dt = arr != nullptr ? arr->dataType() : DataType::FLOAT32;
    const uint64_t byteLen =
        arr != nullptr ? static_cast<uint64_t>(arr->lengthOf()) * DataTypeUtils::sizeOf(dt) : 0u;
    const bool isRequested = requestedOutputs.count(s) > 0;
    const int color = (!isRequested && colorMap.numColors() > 0) ? colorMap.colorOf(s) : -1;

    WebBufferDesc buf;
    buf.id = static_cast<uint32_t>(webPlan.buffers.size());
    buf.kind = isRequested ? WebBufferKind::EXTERNAL_OUTPUT : WebBufferKind::INTERMEDIATE_ARENA;
    buf.dtype = toWebDType(dt);
    buf.colorId = color >= 0 ? static_cast<uint32_t>(color) : kSdwpNoColor;
    buf.byteSize = alignUp(std::max<uint64_t>(byteLen, 4u), 4u);
    if (isRequested) {
      auto nameIt = requestedOutputNameBySlot.find(s);
      buf.name = (nameIt != requestedOutputNameBySlot.end()) ? nameIt->second : ("output_" + std::to_string(s));
    } else {
      buf.name = "slot_" + std::to_string(s);
    }
    if (arr != nullptr) {
      for (int d = 0; d < arr->rankOf(); ++d) buf.shape.push_back(arr->sizeAt(d));
    }
    slotSlices[static_cast<size_t>(s)] = BufferSlice{buf.id, 0, buf.byteSize};
    webPlan.buffers.push_back(std::move(buf));
  }

  // Shader deduplication cache: FNV-1a(SPIR-V bytecode) -> shaderId
  std::unordered_map<uint64_t, uint32_t> shaderHashToId;
  const std::filesystem::path outRoot(options.outputDirectory);
  const uint32_t scratchColorBase = static_cast<uint32_t>(std::max(colorMap.numColors(), 0)) + 100000u;

  auto emitCarrierDispatch = [&](const std::string& carrier,
                                 const std::vector<BufferSlice>& stageSlices,
                                 int64_t gridX,
                                 const std::string& label,
                                 std::string& errOut) -> bool {
    if (carrier.empty()) {
      errOut = "exportWebPlan: failed to serialize carrier MLIR for " + label;
      return false;
    }
    WebGpuSpirvModule lowered = webGpuLowerMlirToSpirv(carrier, options.caps);
    if (lowered.empty() || lowered.pipelineFailed) {
      errOut = "exportWebPlan: WebGPU lowering failed for " + label + " at " + lowered.failedPass + ": " +
               lowered.failureReason;
      return false;
    }

    const uint64_t hash = fnv1a64(lowered.bytecode.data(), lowered.bytecode.size() * sizeof(uint32_t));
    uint32_t shaderId = 0;
    auto existing = shaderHashToId.find(hash);
    if (existing != shaderHashToId.end()) {
      shaderId = existing->second;
    } else {
      shaderId = static_cast<uint32_t>(webPlan.shaders.size());
      const std::string relPath = "artifacts/webgpu/k_" + hex64(hash) + ".spv";
      const std::filesystem::path absPath = outRoot / relPath;
      std::string writeErr;
      if (!writeBinaryFile(absPath, lowered.bytecode.data(),
                           lowered.bytecode.size() * sizeof(uint32_t), writeErr)) {
        errOut = writeErr;
        return false;
      }
      result.shaderPaths.push_back(absPath.string());

      WebShaderDesc sd;
      sd.id = shaderId;
      sd.format = WebShaderFormat::SPIRV;
      sd.workgroupSize[0] = lowered.workgroupSize[0];
      sd.workgroupSize[1] = lowered.workgroupSize[1];
      sd.workgroupSize[2] = lowered.workgroupSize[2];
      sd.entryPoint = lowered.entryPoint.empty() ? "main" : lowered.entryPoint;
      sd.artifactPath = relPath;
      for (const WebGpuShaderBinding& sb : lowered.bindings) {
        sd.bindings.push_back(WebShaderBindingDesc{sb.binding, toPlanBindingKind(sb.kind)});
      }
      webPlan.shaders.push_back(std::move(sd));
      shaderHashToId.emplace(hash, shaderId);
    }

    std::vector<WebDispatchBinding> dispatchBindings;
    dispatchBindings.reserve(lowered.bindings.size());
    for (const WebGpuShaderBinding& sb : lowered.bindings) {
      if (sb.binding >= stageSlices.size()) {
        errOut = "exportWebPlan: shader binding " + std::to_string(sb.binding) +
                 " out of range (" + std::to_string(stageSlices.size()) + ") for " + label;
        return false;
      }
      const BufferSlice& sl = stageSlices[sb.binding];
      dispatchBindings.push_back(WebDispatchBinding{sb.binding, sl.bufferId, sl.offset, sl.size});
    }

    WebStepDesc step;
    step.kind = WebStepKind::GPU_DISPATCH;
    step.shaderId = shaderId;
    step.workgroups[0] = static_cast<uint32_t>(std::max<int64_t>(gridX, 1));
    step.workgroups[1] = 1;
    step.workgroups[2] = 1;
    step.bindings = std::move(dispatchBindings);
    step.shapeTableBinding = kSdwpNoBinding;
    webPlan.steps.push_back(std::move(step));
    return true;
  };

  auto resolveSourceSlice = [&](int srcIdx, BufferSlice& outSlice, std::string& errOut) -> bool {
    if (srcIdx < 0) {
      const int extIdx = -(srcIdx + 1);
      if (extIdx < 0 || extIdx >= numExternalInputs) {
        errOut = "exportWebPlan: invalid external input index " + std::to_string(extIdx);
        return false;
      }
      outSlice = extSlices[static_cast<size_t>(extIdx)];
      return true;
    }
    if (srcIdx >= totalOutputSlots) {
      errOut = "exportWebPlan: invalid slot input index " + std::to_string(srcIdx);
      return false;
    }
    outSlice = slotSlices[static_cast<size_t>(srcIdx)];
    return true;
  };

  // 2b. Plan fused Vulkan/KernelSpec ranges (mirroring VulkanGraphBackend::recordSegment)
  //     within WebGPU's per-stage storage-buffer binding budget.
  std::vector<LaneDispatchRun> fusedRuns;
  if (numSlots >= 2) {
    GraphBackendRequest rangeReq;
    std::vector<const LongType*> extShapeInfos(static_cast<size_t>(std::max(0, numExternalInputs)), nullptr);
    std::vector<LongType> extOffsets(static_cast<size_t>(std::max(0, numExternalInputs)), 0);
    for (int i = 0; i < numExternalInputs; ++i) {
      if (externalInputs != nullptr && externalInputs[i] != nullptr) {
        extShapeInfos[static_cast<size_t>(i)] = externalInputs[i]->shapeInfo();
        extOffsets[static_cast<size_t>(i)] = externalInputs[i]->offset();
      }
    }
    rangeReq.externalInputShapeInfos = extShapeInfos.empty() ? nullptr : extShapeInfos.data();
    rangeReq.numExternalInputShapeInfos = numExternalInputs;
    rangeReq.externalInputOffsets = extOffsets.empty() ? nullptr : extOffsets.data();
    rangeReq.liveOutputSlots = outputSlots;
    rangeReq.numLiveOutputSlots = totalOutputSlots;
    rangeReq.totalSlots = numSlots;
    rangeReq.requestedOutputSlotIndices = reqOutIndices;
    rangeReq.numRequestedOutputs = def->numRequestedOutputs();

    const uint32_t maxStorageBindings = std::max<uint32_t>(options.caps.maxStorageBuffersPerShaderStage, 8u);
    auto rangeCheck = [&](const LaneSegmentAdmission& candidate,
                          const kernelspec::DispatchRangePlan& rangePlan) -> std::string {
      for (const kernelspec::RowDispatch& member : candidate.members) {
        if (kernelspec::runtimeStateMemberNeedsGenerator(member)) {
          return "WebGPU range member reads generator state";
        }
      }
      if (candidate.members.size() >= 2) {
        for (size_t mIdx = 0; mIdx < candidate.members.size(); ++mIdx) {
          const kernelspec::RowDispatch& member = candidate.members[mIdx];
          if (member.kind == kernelspec::RowProgramKind::MATMUL && member.slot.opName == "matmul") {
            const kernelspec::KernelStages mStages = kernelspec::dispatchStages(member, laneTraits);
            VulkanCoalescedMatmulPlan coalescedPlan;
            if (mIdx == 0 &&
                planVulkanCoalescedMatmulRange(candidate.members, rangePlan, mStages, device, coalescedPlan)) {
              continue;
            }
            if (planVulkanCoalescedMatmul(member, mStages, 0, device, coalescedPlan)) {
              return "matmul uses dedicated coalesced shared-memory lowering";
            }
          }
        }
      }
      const std::string hazard = rangeStorageHazard(
          rangePlan, externalInputs, numExternalInputs, outputSlots, totalOutputSlots,
          StorageOriginOf([](DataBuffer* buffer, StorageOrigin& origin) {
            if (buffer == nullptr) return false;
            origin.space = buffer;
            origin.base = 0;
            return true;
          }),
          &candidate.members);
      if (!hazard.empty()) return "WebGPU range storage hazard: " + hazard;

      const kernelspec::KernelStages stages =
          kernelspec::dispatchRangeStages(candidate.members, rangePlan, laneTraits);
      if (!stages.ok()) return stages.rejection;

      VulkanDirectGgmlQmatmulPlan ggmlPlan;
      const bool collapsedGgml =
          !candidate.members.empty() && rangePlan.producer == 0 &&
          candidate.members[0].kind == kernelspec::RowProgramKind::ROW_GRAPH &&
          candidate.members[0].slot.opName == "ggml_qmatmul" &&
          planVulkanDirectGgmlQmatmulCollapsed(candidate.members[0], stages, device, /*isRangeProducer=*/true,
                                               ggmlPlan);
      const bool fusedGgml =
          collapsedGgml && canFuseVulkanDirectGgmlRangeEpilogue(candidate.members, rangePlan, stages, ggmlPlan);

      size_t widestScratch = 0;
      if (collapsedGgml) {
        widestScratch = fusedGgml ? 0u : 1u;
      } else {
        for (const kernelspec::KernelStage& st : stages.stages) {
          widestScratch = std::max(widestScratch, st.scratch.size());
        }
      }
      // Every range input + output + stage scratch + trailing offset table.
      const size_t bindings =
          rangePlan.kernel.inputs.size() + rangePlan.kernel.outputs.size() + widestScratch + 1u;
      if (bindings > maxStorageBindings) {
        return "WebGPU range requires " + std::to_string(bindings) + " storage buffers (limit " +
               std::to_string(maxStorageBindings) + ")";
      }
      return "";
    };
    fusedRuns = laneDispatchRuns(kernelspec::kEngineVulkan, device, rangeReq,
                                 const_cast<NativeSlot*>(slots), 0, numSlots - 1, totalOutputSlots, rangeCheck);
  }

  std::vector<uint8_t> slotInFusedRun(static_cast<size_t>(std::max(0, numSlots)), 0u);
  std::unordered_map<int, size_t> fusedRunAtStart;
  for (size_t ri = 0; ri < fusedRuns.size(); ++ri) {
    const LaneDispatchRun& run = fusedRuns[ri];
    if (!run.fused()) continue;
    fusedRunAtStart.emplace(run.first, ri);
    for (int s = run.first; s <= run.last && s < numSlots; ++s) {
      slotInFusedRun[static_cast<size_t>(s)] = 1u;
    }
  }

  // 2c. Detect single-consumer `cast(HALF -> FLOAT32) -> matmul(FLOAT32, FLOAT32 -> FLOAT32)` pairs
  //     among standalone slots so mixed-dtype `VulkanCoalescedMatmulToSpirv` reads the packed HALF
  //     weights directly (zero intermediate F32 materialization, zero bespoke WGSL).
  std::vector<int> outputSlotConsumerCount(static_cast<size_t>(std::max(0, totalOutputSlots)), 0);
  std::vector<int> outputSlotProducerOp(static_cast<size_t>(std::max(0, totalOutputSlots)), -1);
  for (int s = 0; s < numSlots; ++s) {
    const NativeSlot& sl = slots[s];
    for (int i = 0; i < sl.wiring.numInputs; ++i) {
      const int src = sl.wiring.inputSourceIndices[i];
      if (src >= 0 && src < totalOutputSlots) {
        outputSlotConsumerCount[static_cast<size_t>(src)]++;
      }
    }
    for (int o = 0; o < sl.wiring.numOutputs; ++o) {
      const int dst = sl.wiring.outputSlotIndices[o];
      if (dst >= 0 && dst < totalOutputSlots) {
        outputSlotProducerOp[static_cast<size_t>(dst)] = s;
      }
    }
  }

  std::unordered_set<int> elidedCastSlots;
  std::unordered_map<int, BufferSlice> fusedMatmulHalfWeightSlice;
  for (int mSlot = 0; mSlot < numSlots; ++mSlot) {
    if (slotInFusedRun[static_cast<size_t>(mSlot)]) continue;
    const NativeSlot& m = slots[mSlot];
    if ((m.ident.opName != "matmul" && m.ident.opName != "xw_plus_b") || m.wiring.numInputs < 2) continue;
    const int rhsSrc = m.wiring.inputSourceIndices[1];
    if (rhsSrc < 0 || rhsSrc >= totalOutputSlots) continue;
    if (requestedOutputs.count(rhsSrc) > 0 || outputSlotConsumerCount[static_cast<size_t>(rhsSrc)] != 1) continue;
    const int cSlot = outputSlotProducerOp[static_cast<size_t>(rhsSrc)];
    if (cSlot < 0 || cSlot >= numSlots || slotInFusedRun[static_cast<size_t>(cSlot)]) continue;
    const NativeSlot& c = slots[cSlot];
    if (c.ident.opName != "cast" || c.wiring.numInputs != 1 || c.wiring.numOutputs != 1) continue;
    const int castInSrc = c.wiring.inputSourceIndices[0];
    NDArray* castInArr = (castInSrc < 0)
                             ? (externalInputs != nullptr ? externalInputs[-(castInSrc + 1)] : nullptr)
                             : (outputSlots != nullptr ? outputSlots[castInSrc] : nullptr);
    NDArray* castOutArr = outputSlots != nullptr ? outputSlots[rhsSrc] : nullptr;
    if (castInArr == nullptr || castOutArr == nullptr) continue;
    if (castInArr->dataType() != DataType::HALF || castOutArr->dataType() != DataType::FLOAT32) continue;
    if (castInArr->rankOf() != castOutArr->rankOf() || castInArr->ordering() != castOutArr->ordering()) continue;
    bool sameShapeAndStrides = true;
    for (int d = 0; d < castInArr->rankOf(); ++d) {
      if (castInArr->sizeAt(d) != castOutArr->sizeAt(d) || castInArr->strideAt(d) != castOutArr->strideAt(d)) {
        sameShapeAndStrides = false;
        break;
      }
    }
    if (!sameShapeAndStrides) continue;

    // Verify KernelSpec + VulkanCoalescedMatmul accept the mixed-dtype (left=F32, right=HALF) matmul.
    kernelspec::SlotDescriptor testDesc = kernelspec::describeSlot(
        device, slots, mSlot, numSlots, outputSlots, totalOutputSlots, externalInputs, numExternalInputs);
    if (testDesc.inputs.size() < 2) continue;
    testDesc.inputs[1].type = DataType::HALF;
    const kernelspec::SlotDescriptor testCarried = vulkanCarrierDescriptor(testDesc);
    const kernelspec::RowDispatch testDispatch = kernelspec::dispatchSlot(testCarried);
    if (!testDispatch.hasProgram()) continue;
    const kernelspec::KernelStages testStages = kernelspec::dispatchStages(testDispatch, laneTraits);
    VulkanCoalescedMatmulPlan testCoal;
    if (!testStages.ok() || !planVulkanCoalescedMatmul(testDispatch, testStages, 0, device, testCoal)) continue;

    BufferSlice halfSlice;
    std::string sliceErr;
    if (!resolveSourceSlice(castInSrc, halfSlice, sliceErr)) continue;
    elidedCastSlots.insert(cSlot);
    fusedMatmulHalfWeightSlice.emplace(mSlot, halfSlice);
    // Shrink the now-unreferenced F32 cast output buffer so no dead VRAM is allocated.
    const uint32_t deadBufId = slotSlices[static_cast<size_t>(rhsSrc)].bufferId;
    if (deadBufId < webPlan.buffers.size() && webPlan.buffers[deadBufId].kind == WebBufferKind::INTERMEDIATE_ARENA) {
      webPlan.buffers[deadBufId].byteSize = 4u;
      webPlan.buffers[deadBufId].colorId = kSdwpNoColor;
    }
  }

  // 3. Lower every fused range and standalone slot into WebGPU dispatches / copies.
  for (int slotIdx = 0; slotIdx < numSlots;) {
    auto runIt = fusedRunAtStart.find(slotIdx);
    if (runIt != fusedRunAtStart.end()) {
      const LaneDispatchRun& run = fusedRuns[runIt->second];
      const LaneSegmentAdmission& admission = run.admission;
      const std::vector<kernelspec::RowDispatch>& members = admission.members;
      const kernelspec::DispatchRangePlan rangePlan = kernelspec::planDispatchRange(members, admission.published);
      if (!rangePlan.ok()) {
        return fail("exportWebPlan: fused range [" + std::to_string(run.first) + "," +
                    std::to_string(run.last) + "] plan failed: " + rangePlan.rejection);
      }
      const kernelspec::KernelStages stages = kernelspec::dispatchRangeStages(members, rangePlan, laneTraits);
      if (!stages.ok()) {
        return fail("exportWebPlan: fused range [" + std::to_string(run.first) + "," +
                    std::to_string(run.last) + "] stage planning failed: " + stages.rejection);
      }

      std::vector<std::string> rangeBaseArgTypes;
      std::vector<BufferSlice> rangeBaseArgSlices;
      std::string typeFailure;
      size_t runtimeArgIdx = 0;

      for (const kernelspec::SlotOperand& input : rangePlan.kernel.inputs) {
        if (input.role == kernelspec::OperandRole::RUNTIME_STATE) {
          if (runtimeArgIdx >= rangePlan.kernel.runtimeStateSources.size()) {
            return fail("exportWebPlan: range runtime-state source out of range");
          }
          const kernelspec::DispatchKernel::RuntimeStateSource& src =
              rangePlan.kernel.runtimeStateSources[runtimeArgIdx++];
          std::vector<uint8_t> rsBytes;
          std::string rsName;
          if (src.rangeShapeTable()) {
            std::vector<std::vector<LongType>> memberIArgs(members.size());
            for (size_t m = 0; m < members.size(); ++m) {
              memberIArgs[m] = slots[run.first + static_cast<int>(m)].args.runtimeIArgs();
            }
            rsBytes = kernelspec::rangeShapeTableBytes(members, rangePlan.kernel, memberIArgs);
            rsName = "rshape_r" + std::to_string(run.first) + "_" + std::to_string(run.last);
          } else {
            if (src.member < 0 || static_cast<size_t>(src.member) >= members.size() || src.state < 0 ||
                static_cast<size_t>(src.state) >= members[static_cast<size_t>(src.member)].runtimeState.size()) {
              return fail("exportWebPlan: invalid range runtime-state member/state index");
            }
            const NativeSlot& mSlot = slots[run.first + src.member];
            rsBytes = kernelspec::runtimeStateBytes(
                members[static_cast<size_t>(src.member)], static_cast<size_t>(src.state), nullptr,
                mSlot.args.runtimeIArgs(), mSlot.args.runtimeTArgs());
            rsName = "rstate_r" + std::to_string(run.first) + "_m" + std::to_string(src.member) + "_" +
                     std::to_string(src.state);
          }
          if (rsBytes.empty()) {
            return fail("exportWebPlan: range [" + std::to_string(run.first) + "," +
                        std::to_string(run.last) + "] produced empty runtime-state bytes");
          }
          const int64_t elems = std::max<int64_t>(input.elements(), 1);
          if (!appendMemrefType(rangeBaseArgTypes, input.type, elems, typeFailure)) return fail(typeFailure);
          rangeBaseArgSlices.push_back(allocInlineConstSlice(rsBytes, rsName, input.type));
          continue;
        }
        if (input.role == kernelspec::OperandRole::STATUS_RECORD) {
          if (!appendMemrefType(rangeBaseArgTypes, DataType::INT32,
                                static_cast<int64_t>(KERNEL_STATUS_WORDS), typeFailure)) {
            return fail(typeFailure);
          }
          rangeBaseArgSlices.push_back(getStatusRecordSlice());
          continue;
        }
        BufferSlice sl;
        if (!resolveSourceSlice(static_cast<int>(input.id), sl, typeFailure)) return fail(typeFailure);
        const int64_t elems = std::max<int64_t>(
            static_cast<int64_t>(sl.size / std::max<size_t>(DataTypeUtils::sizeOf(input.type), 1u)), 1);
        if (!appendMemrefType(rangeBaseArgTypes, input.type, elems, typeFailure)) return fail(typeFailure);
        rangeBaseArgSlices.push_back(sl);
      }

      for (const kernelspec::SlotOperand& output : rangePlan.kernel.outputs) {
        BufferSlice sl;
        if (!resolveSourceSlice(static_cast<int>(output.id), sl, typeFailure)) return fail(typeFailure);
        const int64_t elems = std::max<int64_t>(
            static_cast<int64_t>(sl.size / std::max<size_t>(DataTypeUtils::sizeOf(output.type), 1u)), 1);
        if (!appendMemrefType(rangeBaseArgTypes, output.type, elems, typeFailure)) return fail(typeFailure);
        rangeBaseArgSlices.push_back(sl);
      }

      const size_t numRangeBase = rangeBaseArgSlices.size();
      const BufferSlice rangeOffsetSlice = getZeroOffsetTableSlice(numRangeBase);

      VulkanDirectGgmlQmatmulPlan ggmlRangePlan;
      const bool collapsedGgmlRange =
          !members.empty() && rangePlan.producer == 0 &&
          members[0].kind == kernelspec::RowProgramKind::ROW_GRAPH &&
          members[0].slot.opName == "ggml_qmatmul" &&
          planVulkanDirectGgmlQmatmulCollapsed(members[0], stages, device, /*isRangeProducer=*/true, ggmlRangePlan);
      const bool fusedGgmlRange =
          collapsedGgmlRange && canFuseVulkanDirectGgmlRangeEpilogue(members, rangePlan, stages, ggmlRangePlan);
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

      std::vector<BufferSlice> rangeScratchSlices(stages.scratch.size());
      for (size_t sc = 0; sc < stages.scratch.size(); ++sc) {
        if (!scratchNeeded[sc]) continue;
        const kernelspec::KernelScratch& scratch = stages.scratch[sc];
        const uint64_t bytes = alignUp(
            static_cast<uint64_t>(std::max<int64_t>(scratch.elements, 1)) * DataTypeUtils::sizeOf(scratch.type),
            4u);
        WebBufferDesc buf;
        buf.id = static_cast<uint32_t>(webPlan.buffers.size());
        buf.kind = WebBufferKind::INTERMEDIATE_ARENA;
        buf.dtype = toWebDType(scratch.type);
        buf.colorId = scratchColorBase + static_cast<uint32_t>(sc);
        buf.byteSize = bytes;
        buf.name = "scratch_r" + std::to_string(run.first) + "_" + std::to_string(sc);
        rangeScratchSlices[sc] = BufferSlice{buf.id, 0, bytes};
        webPlan.buffers.push_back(std::move(buf));
      }

      std::vector<kernelspec::SlotDescriptor> carriedMembers;
      std::vector<LongType> carriedOutputs;
      vulkanCarrierRange(members, admission.published, carriedMembers, carriedOutputs);

      std::vector<size_t> launchOrder;
      const std::string orderErr = kernelspec::stageLaunchOrder(stages, launchOrder);
      if (!orderErr.empty()) {
        return fail("exportWebPlan: range [" + std::to_string(run.first) + "," +
                    std::to_string(run.last) + "] stage launch order failed: " + orderErr);
      }
      if (collapsedGgmlRange) {
        const size_t epilogueStage = stages.stages.size() - 1;
        launchOrder = fusedGgmlRange
                          ? std::vector<size_t>{ggmlRangePlan.matmulStageIdx}
                          : std::vector<size_t>{ggmlRangePlan.matmulStageIdx, epilogueStage};
      }

      for (size_t stageIdx : launchOrder) {
        const std::string rangeLabel =
            "range [" + std::to_string(run.first) + "," + std::to_string(run.last) + "] stage " +
            std::to_string(stageIdx);
        if (collapsedGgmlRange && stageIdx == ggmlRangePlan.matmulStageIdx) {
          std::vector<std::string> types = rangeBaseArgTypes;
          std::vector<BufferSlice> slices = rangeBaseArgSlices;
          if (ggmlRangePlan.quantType == 8 && (ggmlRangePlan.k % 4) == 0 && !rangePlan.inputs.empty() &&
              rangePlan.inputs[0].size() >= 2) {
            const int aArgIdx = rangePlan.inputs[0][0].argument;
            const int wArgIdx = rangePlan.inputs[0][1].argument;
            auto isExclusiveToMember0 = [&](int argIdx) -> bool {
              if (argIdx < 0 || static_cast<size_t>(argIdx) >= types.size()) return false;
              for (size_t m = 1; m < rangePlan.inputs.size(); ++m) {
                for (const auto& binding : rangePlan.inputs[m]) {
                  if (binding.argument == argIdx) return false;
                }
              }
              return true;
            };
            if (aArgIdx != wArgIdx && isExclusiveToMember0(wArgIdx)) {
              const BufferSlice& wSl = slices[static_cast<size_t>(wArgIdx)];
              if (wSl.size >= 4 && (wSl.size % 4) == 0 && (wSl.offset % 4) == 0) {
                types[static_cast<size_t>(wArgIdx)] = std::to_string(wSl.size / 4u) + "xi32";
                if (isExclusiveToMember0(aArgIdx) && members[0].slot.inputs[0].type == DataType::FLOAT32) {
                  const BufferSlice& aSl = slices[static_cast<size_t>(aArgIdx)];
                  if (aSl.size >= 16 && (aSl.size % 16) == 0 && (aSl.offset % 16) == 0) {
                    types[static_cast<size_t>(aArgIdx)] = std::to_string(aSl.size / 16u) + "xvector<4xf32>";
                  }
                }
              }
            }
          }
          if (!fusedGgmlRange) {
            const int outBuf = ggmlRangePlan.rangeOutScratchOrd;
            if (outBuf < 0 || static_cast<size_t>(outBuf) >= stages.scratch.size()) {
              return fail("exportWebPlan: invalid collapsed ggml range scratch index");
            }
            const auto& sc = stages.scratch[static_cast<size_t>(outBuf)];
            if (!appendMemrefType(types, sc.type, sc.elements, typeFailure)) return fail(typeFailure);
            slices.push_back(rangeScratchSlices[static_cast<size_t>(outBuf)]);
          }
          if (!appendMemrefType(types, DataType::INT64, static_cast<int64_t>(std::max<size_t>(numRangeBase, 1u)),
                                typeFailure)) {
            return fail(typeFailure);
          }
          slices.push_back(rangeOffsetSlice);
          const size_t stageCode =
              fusedGgmlRange ? kVulkanGgmlQmatmulFusedRangeStageCode : kVulkanGgmlQmatmulCollapsedStageCode;
          const std::string carrier =
              vulkanRowDispatchRangeCarrier(types, carriedMembers, carriedOutputs, stageCode);
          if (!emitCarrierDispatch(carrier, slices, ggmlRangePlan.gridX, rangeLabel, typeFailure)) {
            return fail(typeFailure);
          }
          continue;
        }

        const kernelspec::KernelStage& stage = stages.stages[stageIdx];
        if (stage.rows == 0) continue;
        std::vector<std::string> argumentTypes = rangeBaseArgTypes;
        std::vector<BufferSlice> stageSlices = rangeBaseArgSlices;
        for (int scratchIdx : stage.scratch) {
          if (scratchIdx < 0 || static_cast<size_t>(scratchIdx) >= stages.scratch.size()) {
            return fail("exportWebPlan: invalid range scratch index");
          }
          const auto& sc = stages.scratch[static_cast<size_t>(scratchIdx)];
          if (!appendMemrefType(argumentTypes, sc.type, sc.elements, typeFailure)) return fail(typeFailure);
          stageSlices.push_back(rangeScratchSlices[static_cast<size_t>(scratchIdx)]);
        }
        if (!appendMemrefType(argumentTypes, DataType::INT64,
                              static_cast<int64_t>(std::max<size_t>(numRangeBase, 1u)), typeFailure)) {
          return fail(typeFailure);
        }
        stageSlices.push_back(rangeOffsetSlice);

        const std::string carrier =
            vulkanRowDispatchRangeCarrier(argumentTypes, carriedMembers, carriedOutputs, stageIdx);
        VulkanRowSchedule sched =
            vulkanStageSchedule(stage.rows, stage.lanes, device, !stage.rowExtents.empty());
        int64_t dispatchGridX = sched.gridX;
        if (stageIdx == 0 && members.size() == 2 && members[0].kind == kernelspec::RowProgramKind::MATMUL &&
            (members[0].slot.opName == "matmul" || members[0].slot.opName == "xw_plus_b")) {
          const kernelspec::KernelStages mStages = kernelspec::dispatchStages(members[0], laneTraits);
          VulkanCoalescedMatmulPlan coalescedPlan;
          int64_t tiledGridX = 0;
          int64_t tiledBlockSize = 0;
          if (members[0].slot.opName == "matmul" &&
              planVulkanCoalescedMatmulRange(members, rangePlan, mStages, device, coalescedPlan)) {
            dispatchGridX = coalescedPlan.gridX;
          } else if (planVulkanTiledGemmRange(members, rangePlan, mStages, device, tiledGridX, tiledBlockSize)) {
            dispatchGridX = tiledGridX;
          }
        } else if (stageIdx == 0 && members.size() >= 2 && members.size() <= 4 &&
                   members[0].kind == kernelspec::RowProgramKind::REDUCE) {
          const kernelspec::KernelStages rStages = kernelspec::dispatchStages(members[0], laneTraits);
          int64_t reduceGridX = 0;
          int64_t reduceBlockSize = 0;
          if (planVulkanDynamicReduceRange(members, rangePlan, rStages, device, reduceGridX, reduceBlockSize)) {
            dispatchGridX = reduceGridX;
          }
        } else if (stageIdx == 0 && rangePlan.producer < 0) {
          int64_t mapGridX = 0;
          int64_t mapBlockSize = 0;
          if (planVulkanDynamicPureMapRange(members, rangePlan, stages, device, mapGridX, mapBlockSize)) {
            dispatchGridX = mapGridX;
          }
        }
        if (!emitCarrierDispatch(carrier, stageSlices, dispatchGridX, rangeLabel, typeFailure)) {
          return fail(typeFailure);
        }
      }

      slotIdx = run.last + 1;
      continue;
    }

    if (elidedCastSlots.count(slotIdx) > 0) {
      ++slotIdx;
      continue;
    }

    const NativeSlot& slot = slots[slotIdx];
    kernelspec::SlotDescriptor described = kernelspec::describeSlot(
        device, slots, slotIdx, numSlots, outputSlots, totalOutputSlots, externalInputs, numExternalInputs);

    // Resolve input and output buffer slices for this slot.
    std::vector<BufferSlice> inSlices;
    inSlices.reserve(static_cast<size_t>(std::max(0, slot.wiring.numInputs)));
    std::string resolveErr;
    for (int i = 0; i < slot.wiring.numInputs; ++i) {
      BufferSlice sl;
      if (!resolveSourceSlice(slot.wiring.inputSourceIndices[i], sl, resolveErr)) {
        return fail(resolveErr + " at slot " + std::to_string(slotIdx));
      }
      inSlices.push_back(sl);
    }

    auto halfWIt = fusedMatmulHalfWeightSlice.find(slotIdx);
    if (halfWIt != fusedMatmulHalfWeightSlice.end() && inSlices.size() >= 2 && described.inputs.size() >= 2) {
      inSlices[1] = halfWIt->second;
      described.inputs[1].type = DataType::HALF;
    }

    const kernelspec::RowDispatch describedDispatch = kernelspec::dispatchSlot(described);
    const kernelspec::SlotDescriptor carried = vulkanCarrierDescriptor(described);
    const kernelspec::RowDispatch dispatch = kernelspec::dispatchSlot(carried);

    std::vector<BufferSlice> outSlices;
    outSlices.reserve(static_cast<size_t>(std::max(0, slot.wiring.numOutputs)));
    for (int o = 0; o < slot.wiring.numOutputs; ++o) {
      const int dstSlot = slot.wiring.outputSlotIndices[o];
      if (dstSlot < 0 || dstSlot >= totalOutputSlots) {
        return fail("exportWebPlan: invalid output slot index at slot " + std::to_string(slotIdx));
      }
      outSlices.push_back(slotSlices[static_cast<size_t>(dstSlot)]);
    }

    // Pure raw-byte copy (bitcast / linear_copy) -> WebStepKind::COPY_BUFFER
    if (dispatch.kind == kernelspec::RowProgramKind::LAYOUT &&
        dispatch.layout.storageAction == kernelspec::LayoutStorageAction::BUFFER_BYTES) {
      if (!dispatch.hasProgram()) {
        return fail("exportWebPlan: slot " + std::to_string(slotIdx) + " (" + slot.ident.opName +
                    ") declined: " + dispatch.nativeReason);
      }
      if (!dispatch.layout.bufferCopy.noOp && dispatch.layout.bufferCopy.bytes > 0) {
        WebStepDesc step;
        step.kind = WebStepKind::COPY_BUFFER;
        step.srcBufferId = inSlices[0].bufferId;
        step.srcOffset = inSlices[0].offset;
        step.dstBufferId = outSlices[0].bufferId;
        step.dstOffset = outSlices[0].offset;
        step.copyByteLength = static_cast<uint64_t>(dispatch.layout.bufferCopy.bytes);
        webPlan.steps.push_back(std::move(step));
      }
      ++slotIdx;
      continue;
    }

    if (!dispatch.hasProgram()) {
      return fail("exportWebPlan: slot " + std::to_string(slotIdx) + " (" + slot.ident.opName +
                  ") has no KernelSpec program: " + dispatch.nativeReason);
    }

    // Zero-copy view alias when input and output already share the same storage buffer.
    if (dispatch.layout.viewResult && slot.wiring.numInputs > 0 && slot.wiring.numOutputs == 1) {
      const int srcIdx = slot.wiring.inputSourceIndices[0];
      const int dstSlot = slot.wiring.outputSlotIndices[0];
      NDArray* inArr = (srcIdx < 0) ? (externalInputs != nullptr ? externalInputs[-(srcIdx + 1)] : nullptr)
                                    : (outputSlots != nullptr ? outputSlots[srcIdx] : nullptr);
      NDArray* outArr = outputSlots != nullptr ? outputSlots[dstSlot] : nullptr;
      if (inArr != nullptr && outArr != nullptr && inArr->dataBuffer() == outArr->dataBuffer() &&
          inArr->offset() == outArr->offset() && inSlices[0].size == outSlices[0].size) {
        WebStepDesc step;
        step.kind = WebStepKind::COPY_BUFFER;
        step.srcBufferId = inSlices[0].bufferId;
        step.srcOffset = inSlices[0].offset;
        step.dstBufferId = outSlices[0].bufferId;
        step.dstOffset = outSlices[0].offset;
        step.copyByteLength = inSlices[0].size;
        webPlan.steps.push_back(std::move(step));
        ++slotIdx;
        continue;
      }
    }

    const kernelspec::KernelStages stages = kernelspec::dispatchStages(dispatch, laneTraits);
    if (!stages.ok()) {
      return fail("exportWebPlan: slot " + std::to_string(slotIdx) + " (" + slot.ident.opName +
                  ") stage planning failed: " + stages.rejection);
    }
    const kernelspec::DispatchKernel kernel = kernelspec::dispatchKernelOf(dispatch);

    VulkanDirectGgmlQmatmulPlan ggmlCollapsedPlan;
    const bool collapsedGgmlQmatmul =
        dispatch.kind == kernelspec::RowProgramKind::ROW_GRAPH &&
        dispatch.slot.opName == "ggml_qmatmul" &&
        planVulkanDirectGgmlQmatmulCollapsed(dispatch, stages, device, /*isRangeProducer=*/false,
                                             ggmlCollapsedPlan);

    // Allocate reusable colored stage scratch buffers only when needed (collapsed direct-dequant
    // ggml_qmatmul needs zero intermediate scratch buffers).
    std::vector<BufferSlice> scratchSlices;
    if (!collapsedGgmlQmatmul) {
      scratchSlices.reserve(stages.scratch.size());
      for (size_t sc = 0; sc < stages.scratch.size(); ++sc) {
        const kernelspec::KernelScratch& scratch = stages.scratch[sc];
        const uint64_t bytes = alignUp(
            static_cast<uint64_t>(std::max<int64_t>(scratch.elements, 1)) * DataTypeUtils::sizeOf(scratch.type),
            4u);
        WebBufferDesc buf;
        buf.id = static_cast<uint32_t>(webPlan.buffers.size());
        buf.kind = WebBufferKind::INTERMEDIATE_ARENA;
        buf.dtype = toWebDType(scratch.type);
        buf.colorId = scratchColorBase + static_cast<uint32_t>(sc);
        buf.byteSize = bytes;
        buf.name = "scratch_s" + std::to_string(slotIdx) + "_" + std::to_string(sc);
        scratchSlices.push_back(BufferSlice{buf.id, 0, bytes});
        webPlan.buffers.push_back(std::move(buf));
      }
    }

    // Build shared per-slot base arguments in VulkanOpLowerings ABI order:
    //   [tensor inputs] [runtimeState] [optional statusRecord] [tensor outputs]
    std::vector<std::string> baseArgTypes;
    std::vector<BufferSlice> baseArgSlices;
    std::string typeFailure;

    // 3a. Tensor inputs
    for (size_t i = 0; i < inSlices.size(); ++i) {
      const DataType dt = kernel.inputs[i].type;
      const int64_t elems = std::max<int64_t>(
          static_cast<int64_t>(inSlices[i].size / std::max<size_t>(DataTypeUtils::sizeOf(dt), 1u)), 1);
      if (!appendMemrefType(baseArgTypes, dt, elems, typeFailure)) return fail(typeFailure);
      baseArgSlices.push_back(inSlices[i]);
    }

    // 3b. Runtime-state operands (SHAPE_TABLE, scalars, etc.) packed via kernelspec::runtimeStateBytes
    for (size_t rs = 0; rs < dispatch.runtimeState.size(); ++rs) {
      const kernelspec::SlotOperand& stateOp = dispatch.runtimeState[rs];
      int64_t elems = 1;
      for (LongType ext : stateOp.shape) elems *= std::max<int64_t>(ext, 1);
      if (!appendMemrefType(baseArgTypes, stateOp.type, elems, typeFailure)) return fail(typeFailure);
      std::vector<uint8_t> rsBytes =
          kernelspec::runtimeStateBytes(describedDispatch, rs, nullptr, described.iArgs, described.tArgs);
      if (rsBytes.empty()) {
        return fail("exportWebPlan: slot " + std::to_string(slotIdx) + " (" + slot.ident.opName +
                    ") produced empty runtimeState bytes for operand " + std::to_string(rs));
      }
      BufferSlice rsSlice = allocInlineConstSlice(
          rsBytes, "rstate_s" + std::to_string(slotIdx) + "_" + std::to_string(rs), stateOp.type);
      baseArgSlices.push_back(rsSlice);
    }

    // 3c. Optional kernel status record (DispatchKernel::statusRecordInput)
    if (kernel.statusRecordInput >= 0) {
      if (!appendMemrefType(baseArgTypes, DataType::INT32,
                            static_cast<int64_t>(KERNEL_STATUS_WORDS), typeFailure)) {
        return fail(typeFailure);
      }
      baseArgSlices.push_back(getStatusRecordSlice());
    }

    // 3d. Tensor outputs
    for (size_t o = 0; o < outSlices.size(); ++o) {
      const DataType dt = kernel.outputs[o].type;
      const int64_t elems = std::max<int64_t>(
          static_cast<int64_t>(outSlices[o].size / std::max<size_t>(DataTypeUtils::sizeOf(dt), 1u)), 1);
      if (!appendMemrefType(baseArgTypes, dt, elems, typeFailure)) return fail(typeFailure);
      baseArgSlices.push_back(outSlices[o]);
    }

    const size_t numBaseArgs = baseArgSlices.size();
    const BufferSlice offsetTableSlice = getZeroOffsetTableSlice(numBaseArgs);
    const std::string slotLabel = "slot " + std::to_string(slotIdx) + " (" + slot.ident.opName + ")";

    // Fast path: collapsed single-dispatch direct-dequant ggml_qmatmul (Q4_0/Q8_0/Q4_K/Q5_K/Q6_K).
    if (collapsedGgmlQmatmul) {
      std::vector<std::string> ggmlTypes = baseArgTypes;
      std::vector<BufferSlice> ggmlSlices = baseArgSlices;
      if (ggmlCollapsedPlan.quantType == 8 && (ggmlCollapsedPlan.k % 4) == 0 &&
          ggmlSlices.size() >= 2 && ggmlSlices[1].size >= 4 && (ggmlSlices[1].size % 4) == 0 &&
          (ggmlSlices[1].offset % 4) == 0) {
        ggmlTypes[1] = std::to_string(ggmlSlices[1].size / 4u) + "xi32";
        if (dispatch.slot.inputs[0].type == DataType::FLOAT32 &&
            ggmlSlices[0].size >= 16 && (ggmlSlices[0].size % 16) == 0 && (ggmlSlices[0].offset % 16) == 0) {
          ggmlTypes[0] = std::to_string(ggmlSlices[0].size / 16u) + "xvector<4xf32>";
        }
      }
      if (!appendMemrefType(ggmlTypes, DataType::INT64, static_cast<int64_t>(std::max<size_t>(numBaseArgs, 1u)),
                            typeFailure)) {
        return fail(typeFailure);
      }
      ggmlSlices.push_back(offsetTableSlice);
      const std::string carrier =
          vulkanRowDispatchCarrier(ggmlTypes, carried, kVulkanGgmlQmatmulCollapsedStageCode);
      if (!emitCarrierDispatch(carrier, ggmlSlices, ggmlCollapsedPlan.gridX, slotLabel + " direct_ggml",
                               typeFailure)) {
        return fail(typeFailure);
      }
      ++slotIdx;
      continue;
    }

    // Lower and record each stage in launch order (collapsing causal_conv1d when eligible).
    std::vector<size_t> launchOrder;
    VulkanCausalConv1dPlan causalConvPlan;
    const bool fusedCausalConv = planVulkanCausalConv1d(dispatch, stages, device, causalConvPlan);
    if (fusedCausalConv) {
      launchOrder = {0};
    } else {
      const std::string orderErr = kernelspec::stageLaunchOrder(stages, launchOrder);
      if (!orderErr.empty()) {
        return fail("exportWebPlan: " + slotLabel + " stage launch order failed: " + orderErr);
      }
    }

    for (size_t stageIdx : launchOrder) {
      const kernelspec::KernelStage& stage = stages.stages[stageIdx];
      if (!fusedCausalConv && stage.rows == 0) continue;

      std::vector<std::string> argumentTypes = baseArgTypes;
      std::vector<BufferSlice> stageSlices = baseArgSlices;

      // 3e. Stage scratch
      if (!fusedCausalConv) {
        for (int scratchIdx : stage.scratch) {
          if (scratchIdx < 0 || static_cast<size_t>(scratchIdx) >= stages.scratch.size()) {
            return fail("exportWebPlan: invalid scratch index");
          }
          const auto& sc = stages.scratch[static_cast<size_t>(scratchIdx)];
          if (!appendMemrefType(argumentTypes, sc.type, sc.elements, typeFailure)) return fail(typeFailure);
          stageSlices.push_back(scratchSlices[static_cast<size_t>(scratchIdx)]);
        }
      }

      // 3f. Trailing operand element-offset table (ALWAYS last, matching VulkanSegmentRecorder ABI)
      if (!appendMemrefType(argumentTypes, DataType::INT64, static_cast<int64_t>(std::max<size_t>(numBaseArgs, 1u)),
                            typeFailure)) {
        return fail(typeFailure);
      }
      stageSlices.push_back(offsetTableSlice);

      const std::string carrier = vulkanRowDispatchCarrier(argumentTypes, carried, stageIdx);

      VulkanRowSchedule sched =
          vulkanStageSchedule(stage.rows, stage.lanes, device, !stage.rowExtents.empty());
      VulkanCoalescedMatmulPlan coalescedPlan;
      VulkanGatedDeltaRulePlan gdrPlan;
      VulkanFusedRopePlan ropePlan;
      int64_t specializedGridX = 0;
      int64_t specializedBlockSize = 0;
      if (fusedCausalConv) {
        sched.gridX = causalConvPlan.gridX;
        sched.blockSize = causalConvPlan.blockSize;
      } else if (planVulkanCoalescedMatmul(dispatch, stages, stageIdx, device, coalescedPlan)) {
        sched.gridX = coalescedPlan.gridX;
        sched.blockSize = coalescedPlan.blockSize;
      } else if (planVulkanTiledGemm(describedDispatch, stages, stageIdx, device,
                                     specializedGridX, specializedBlockSize)) {
        sched.gridX = specializedGridX;
        sched.blockSize = specializedBlockSize;
      } else if (planVulkanGatedDeltaRule(dispatch, stages, stageIdx, device, gdrPlan)) {
        sched.gridX = gdrPlan.gridX;
        sched.blockSize = gdrPlan.blockSize;
      } else if (planVulkanFusedRope(dispatch, stages, stageIdx, device, ropePlan)) {
        sched.gridX = ropePlan.gridX;
        sched.blockSize = ropePlan.blockSize;
      } else if (planVulkanDynamicConvGrid(describedDispatch, stages, stageIdx, device,
                                           specializedGridX, specializedBlockSize)) {
        sched.gridX = specializedGridX;
        sched.blockSize = specializedBlockSize;
      } else if (planVulkanDynamicReduce(describedDispatch, stages, stageIdx, device,
                                         specializedGridX, specializedBlockSize)) {
        sched.gridX = specializedGridX;
        sched.blockSize = specializedBlockSize;
      } else if (planVulkanStaticRmsNorm(dispatch, stages, stageIdx, device,
                                         specializedGridX, specializedBlockSize)) {
        sched.gridX = specializedGridX;
        sched.blockSize = specializedBlockSize;
      } else if (planVulkanDynamicNorm(describedDispatch, stages, stageIdx, device,
                                       specializedGridX, specializedBlockSize)) {
        sched.gridX = specializedGridX;
        sched.blockSize = specializedBlockSize;
      } else if (planVulkanDynamicPureMap(describedDispatch, stages, stageIdx, device,
                                          specializedGridX, specializedBlockSize)) {
        sched.gridX = specializedGridX;
        sched.blockSize = specializedBlockSize;
      }

      if (!emitCarrierDispatch(carrier, stageSlices, sched.gridX, slotLabel, typeFailure)) {
        return fail(typeFailure);
      }
    }
    ++slotIdx;
  }

  // Elide redundant byte-identical WRITE_UNIFORM steps (TVM PR #20429) when no intervening
  // COPY_BUFFER or writable GPU_DISPATCH modified the target uniform buffer.
  {
    std::unordered_map<uint64_t, std::vector<uint8_t>> lastUniformByBufOff;
    auto invalidateBuffer = [&](uint32_t bufId) {
      for (auto it = lastUniformByBufOff.begin(); it != lastUniformByBufOff.end();) {
        if (static_cast<uint32_t>(it->first >> 32) == bufId) {
          it = lastUniformByBufOff.erase(it);
        } else {
          ++it;
        }
      }
    };
    std::vector<WebStepDesc> optimizedSteps;
    optimizedSteps.reserve(webPlan.steps.size());
    for (WebStepDesc& st : webPlan.steps) {
      if (st.kind == WebStepKind::WRITE_UNIFORM) {
        const uint64_t key = (static_cast<uint64_t>(st.dstBufferId) << 32) |
                             static_cast<uint64_t>(st.dstOffset & 0xFFFFFFFFull);
        auto it = lastUniformByBufOff.find(key);
        if (it != lastUniformByBufOff.end() && it->second == st.uniformBytes) {
          continue;
        }
        lastUniformByBufOff[key] = st.uniformBytes;
      } else if (st.kind == WebStepKind::COPY_BUFFER) {
        invalidateBuffer(st.dstBufferId);
      } else if (st.kind == WebStepKind::GPU_DISPATCH) {
        if (st.shaderId < webPlan.shaders.size()) {
          const WebShaderDesc& sh = webPlan.shaders[st.shaderId];
          for (const WebDispatchBinding& db : st.bindings) {
            bool isWritable = true;
            for (const WebShaderBindingDesc& sb : sh.bindings) {
              if (sb.binding == db.binding) {
                isWritable = (sb.kind == WebShaderBindingKind::STORAGE_READ_WRITE);
                break;
              }
            }
            if (isWritable) invalidateBuffer(db.bufferId);
          }
        }
      } else if (st.kind == WebStepKind::WASM_KERNEL) {
        for (uint32_t bufId : st.wasmArgBuffers) invalidateBuffer(bufId);
      }
      optimizedSteps.push_back(std::move(st));
    }
    webPlan.steps = std::move(optimizedSteps);
  }

  const std::vector<uint8_t> planBytes = serializeWebPlan(webPlan);
  const std::filesystem::path planPath = outRoot / "plan.bin";
  std::string writeErr;
  if (!writeBinaryFile(planPath, planBytes.data(), planBytes.size(), writeErr)) {
    return fail(writeErr);
  }

  result.ok = true;
  result.planPath = planPath.string();
  result.numBuffers = webPlan.buffers.size();
  result.numWeights = webPlan.weights.size();
  result.numShaders = webPlan.shaders.size();
  result.numSteps = webPlan.steps.size();
  return result;
}

}  // namespace graph
}  // namespace sd

#else  // !(HAVE_VULKAN && HAVE_MLIR)

namespace sd {
namespace graph {

WebPlanExportResult exportWebPlan(const NativeDynamicShapePlan*, NDArray**, int, NDArray**, int,
                                  const WebPlanExportOptions&) {
  WebPlanExportResult result;
  result.ok = false;
  result.errorMessage = "exportWebPlan requires a build with HAVE_VULKAN and HAVE_MLIR";
  return result;
}

}  // namespace graph
}  // namespace sd

#endif
