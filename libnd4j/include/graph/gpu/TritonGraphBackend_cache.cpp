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

#if HAVE_TRITON

#include <graph/gpu/TritonGraphBackend.h>
#include <graph/gpu/TritonGraphBackend_internal.h>
#include <graph/gpu/TritonTargetDispatch.h>
#include <graph/gpu/TritonTargetTraits.h>
#include <graph/DspDiagnostics.h>
#include <graph/KernelArtifactLayouts.h>
#include <graph/KernelArtifactStore.h>
#include <graph/dispatch/ArtifactCacheWitness.h>
#include <triton_lowering_abi.h>
#include <system/Environment.h>
#include <helpers/logger.h>

#include <cstring>
#include <iomanip>
#include <sstream>
#include <string>
#include <utility>

namespace sd::graph {

using namespace triton_internal;

// The Triton tier of the shared kernel artifact store (ADR-0191): ttir_<key>.ptx + .meta, written and read by
// KernelArtifactStore, which also applies the gates every engine shares (cacheAbi, loweringAbi). The key is this
// engine's identity of a compiled module, below. TRITON_DISK_CACHE_ABI (<graph/TritonDiskCacheLayout.h>, with its
// history) and the lowering ABI (generated <triton_lowering_abi.h>, the "triton" row of
// cmake/LoweringAbiConsumers.cmake, a content hash of everything that maps TTIR text to the stored binary) are both
// mixed into the key. Nothing in it is machine-local, so a rebuild with an unchanged lowering keeps every kernel and a
// kernel compiled on one host is served on any host built from the same lowering. nativeBuildInfoHash in .meta is
// provenance only.

std::string TritonGraphBackend::computeDiskCacheHash(const std::string& ttirText,
                                                     int numWarps, int numStages, int deviceOrdinal) const {
  auto& env = sd::Environment::getInstance();
  uint64_t hash = FNV1A64_OFFSET_BASIS;
  mixFNV1a(hash, TRITON_DISK_CACHE_ABI, std::strlen(TRITON_DISK_CACHE_ABI));
  mixFNV1a(hash, LIBND4J_TRITON_LOWERING_ABI, std::strlen(LIBND4J_TRITON_LOWERING_ABI));
  // NOTE: startSlot/endSlot and segmentShapeKey are intentionally EXCLUDED from
  // the disk cache hash.  Slot numbers are plan-lifetime-specific; the same
  // kernel ops get different slot assignments when a plan is destroyed and
  // recreated (e.g. between pages in a VLM pipeline).  segmentShapeKey is
  // derived from the shapes of slots in the current plan and also changes
  // between plan lifetimes even when the kernel is identical.  Including either
  // caused 100% disk cache misses across plan lifetimes, forcing full
  // recompilation of every kernel on every page.
  //
  // The ttirText (which contains the kernel name derived from op names, all
  // tensor shapes, and the full MLIR IR) plus compile params and target arch
  // already uniquely identify the compiled binary.  Two kernels with different
  // shapes produce different TTIR text, so shapes are implicitly captured.
  mixFNV1a(hash, &numWarps, sizeof(numWarps));
  mixFNV1a(hash, &numStages, sizeof(numStages));
  int numCTAs = std::max(1, env.tritonNumCTAs());
  int maxNreg = std::max(0, env.tritonMaxNreg());
  // The contraction compile() actually applies (the lane's registered FMA
  // policy gating the env toggle), not the toggle alone: a binary compiled
  // with fused kernel arithmetic must never be served to a SEPARATE lane.
  int fpFusion = TritonTargetDispatch::contractsKernelFloatArithmetic() ? 1 : 0;
  int disableLineInfo = env.tritonDisableLineInfo() ? 1 : 0;
  mixFNV1a(hash, &numCTAs, sizeof(numCTAs));
  mixFNV1a(hash, &maxNreg, sizeof(maxNreg));
  mixFNV1a(hash, &fpFusion, sizeof(fpFusion));
  mixFNV1a(hash, &disableLineInfo, sizeof(disableLineInfo));
  mixFNV1a(hash, ttirText.data(), ttirText.size());

  std::string arch = TritonTargetTraits::currentArch();
  const std::string archOverride = env.tritonOverrideArch();
  if (!archOverride.empty()) {
    arch = archOverride;
  }
  if (!arch.empty()) {
    mixFNV1a(hash, arch.data(), arch.size());
  }
  // What else of the device the lowering reads: on Intel the measured facts, which change the SPIR-V for one TTIR.
  const std::string deviceKey = TritonTargetTraits::loweringDeviceKey(deviceOrdinal);
  if (!deviceKey.empty()) {
    mixFNV1a(hash, deviceKey.data(), deviceKey.size());
  }

  std::ostringstream oss;
  oss << std::hex << std::setw(16) << std::setfill('0') << hash;
  return oss.str();
}

namespace {

// A loaded entry's payload and launch record as the binary a compile would have produced. False, with why in
// `rejection`, when the entry belongs to another kernel or cannot be launched correctly.
//
// The payload is the binary byte for byte: PTX text, an AMD HSACO or Intel SPIR-V. The last two are binary formats
// whose final byte may be 0 (SPIR-V's closing OpFunctionEnd word ends in one), so the length is the recorded
// binaryBytes, never inferred from a terminator, and a payload of any other length is a torn or truncated entry. An
// entry without that length, or without the subgroup width it was lowered for (threadsPerWarp, which sizes the
// launch's work-group), is recompiled rather than guessed at.
bool binaryFromEntry(std::string payload, const KernelArtifactFields& fields, const std::string& kernelName,
                     int defaultNumWarps, TritonCompiledBinary& binary, std::string& rejection) {
  if (payload.empty()) {
    rejection = "the entry's payload is empty";
    return false;
  }

  int numWarps = defaultNumWarps;
  int sharedMemBytes = 0;
  int globalScratchBytes = 0;
  int globalScratchAlignment = 128;
  const auto field = [&fields](const char* name) -> const std::string* {
    const auto found = fields.find(name);
    return found == fields.end() ? nullptr : &found->second;
  };
  const std::string* bytesField = field("binaryBytes");
  int recordedBytes = -1;
  if (bytesField == nullptr || !parseIntValue(*bytesField, recordedBytes) || recordedBytes < 0 ||
      static_cast<size_t>(recordedBytes) != payload.size()) {
    rejection = "the entry holds " + std::to_string(payload.size()) + " bytes against a recorded binaryBytes of " +
                (bytesField != nullptr ? *bytesField : std::string("(none)"));
    return false;
  }
  const std::string* widthField = field("threadsPerWarp");
  int threadsPerWarp = 0;
  if (widthField == nullptr || !parseIntValue(*widthField, threadsPerWarp) || threadsPerWarp <= 0) {
    rejection = "the entry records no subgroup width (threadsPerWarp)";
    return false;
  }
  if (const std::string* value = field("numWarps")) parseIntValue(*value, numWarps);
  const std::string* sharedMem = field("sharedMemBytes");
  if (sharedMem != nullptr) parseIntValue(*sharedMem, sharedMemBytes);
  if (const std::string* value = field("globalScratchBytes")) parseIntValue(*value, globalScratchBytes);
  if (const std::string* value = field("globalScratchAlignment")) parseIntValue(*value, globalScratchAlignment);
  const std::string* entryKernel = field("kernelName");

  if (!kernelName.empty() && entryKernel != nullptr && !entryKernel->empty() && *entryKernel != kernelName) {
    rejection = "the entry is kernel '" + *entryKernel + "', expected '" + kernelName + "'";
    return false;
  }
  // An entry without a sharedMemBytes record cannot be launched when its PTX declares extern shared memory: the
  // launch would pass sharedMem=0 and corrupt memory. sharedMemBytes=0 itself is valid for element-wise kernels that
  // declare extern .shared (the Triton convention) without using it.
  if (sharedMem == nullptr && ptxUsesExternSharedMemory(payload)) {
    rejection = "the entry declares extern shared memory and records no sharedMemBytes";
    return false;
  }

  // One terminator past the payload: PTX goes to the driver as NUL-terminated text; size excludes it.
  binary.data = new char[payload.size() + 1];
  std::memcpy(binary.data, payload.data(), payload.size());
  static_cast<char*>(binary.data)[payload.size()] = '\0';
  binary.size = payload.size();
  binary.target = TritonTargetTraits::currentTarget();
  binary.targetArch = TritonTargetTraits::currentArch();
  const std::string archOverride = sd::Environment::getInstance().tritonOverrideArch();
  if (!archOverride.empty()) {
    binary.targetArch = archOverride;
  }
  binary.numWarps = numWarps;
  binary.sharedMemBytes = sharedMemBytes;
  binary.globalScratchBytes = globalScratchBytes;
  binary.globalScratchAlignment = globalScratchAlignment;
  binary.threadsPerWarp = threadsPerWarp;
  return true;
}

// One disk-tier lookup of the content-addressed Triton store (`source`: the disk cache, the override directory or a
// bundle), witnessed once (ArtifactCacheWitness.h): served from the entry `found`, or a MISS -- with the reason the
// store gave (`storeReason`) or the reason binaryFromEntry refused the entry it found.
bool servedFromEntry(bool found, std::string payload, const KernelArtifactFields& fields, const std::string& cacheHash,
                     const std::string& kernelName, int defaultNumWarps, const char* source,
                     TritonCompiledBinary& binary, const std::string& storeReason = std::string()) {
  std::string rejection;
  const bool served =
      found && binaryFromEntry(std::move(payload), fields, kernelName, defaultNumWarps, binary, rejection);
  if (kernelspec::artifactCacheWitnessEnabled()) {
    const std::string why = found ? rejection : storeReason;
    const std::string reason = why.empty() ? std::string() : std::string(source) + ": " + why;
    kernelspec::witnessContentAddressedLookup(kernelspec::kEngineTriton, served, kernelspec::ArtifactCacheTier::DISK,
                                              cacheHash, reason.empty() ? nullptr : reason.c_str());
  }
  return served;
}

// The .meta fields of one entry: what binaryFromEntry reads back, plus diagnostic launch/binding metadata. One
// list for the disk cache and for bundle export, so a bundle entry is exactly what the disk cache would hold.
KernelArtifactFieldList entryFields(const TritonIRModule& irModule, const TritonCompiledBinary& binary) {
  KernelArtifactFieldList fields;
  fields.emplace_back("targetArch", binary.targetArch);
  fields.emplace_back("numWarps", std::to_string(binary.numWarps));
  fields.emplace_back("sharedMemBytes", std::to_string(binary.sharedMemBytes));
  fields.emplace_back("globalScratchBytes", std::to_string(binary.globalScratchBytes));
  fields.emplace_back("globalScratchAlignment", std::to_string(binary.globalScratchAlignment));
  fields.emplace_back("threadsPerWarp", std::to_string(binary.threadsPerWarp));
  fields.emplace_back("binaryBytes", std::to_string(binary.size));
  fields.emplace_back("kernelName", irModule.kernelName);
  fields.emplace_back("gridX", std::to_string(irModule.gridX));
  fields.emplace_back("gridY", std::to_string(irModule.gridY));
  fields.emplace_back("gridZ", std::to_string(irModule.gridZ));
  fields.emplace_back("blockX", std::to_string(irModule.blockX));
  fields.emplace_back("blockY", std::to_string(irModule.blockY));
  fields.emplace_back("blockZ", std::to_string(irModule.blockZ));
  fields.emplace_back("useIndirectArgs", irModule.useIndirectArgs ? "1" : "0");
  // Diagnostic binding metadata only: cache loads rebuild the argument table
  // from the current IR module, never from plan-local indices stored on disk.
  // Version 3 distinguishes tensors, runtime state, segment-owned scratch and
  // the kernel status record; tensor slotIndex is already the flat output slot
  // (no outputIndex exists).
  fields.emplace_back("argSlotMappingVersion", "3");
  std::ostringstream mapping;
  for (size_t i = 0; i < irModule.args.size(); i++) {
    if (i > 0) mapping << ";";
    const auto& arg = irModule.args[i];
    mapping << static_cast<int>(arg.kind) << "," << arg.slotIndex << "," << (arg.isOutput ? 1 : 0) << ","
            << static_cast<int>(arg.dtype) << "," << arg.randomSlotIndex << "," << arg.scratchIndex;
  }
  fields.emplace_back("argSlotMapping", mapping.str());
  return fields;
}

}  // namespace

bool TritonGraphBackend::loadBinaryFromDiskCache(const std::string& cacheHash, const std::string& kernelName,
                                                 int defaultNumWarps, TritonCompiledBinary& binary) const {
  if (!sd::Environment::getInstance().tritonCacheEnabled()) return false;
  if (cacheHash.empty()) return false;
  std::string ptxText;
  KernelArtifactFields fields;
  const bool found = KernelArtifactStore::load(tritonKernelArtifactLayout(), cacheHash, ptxText, fields);
  return servedFromEntry(found, std::move(ptxText), fields, cacheHash, kernelName, defaultNumWarps, "disk cache",
                         binary);
}

bool TritonGraphBackend::loadOverrideBinary(const std::string& cacheHash, const std::string& kernelName,
                                            int defaultNumWarps, TritonCompiledBinary& binary) const {
  if (cacheHash.empty()) return false;
  const auto& env = sd::Environment::getInstance();
  const std::string overrideDir =
      configuredOrDefaultTritonDir(env.tritonOverrideDir(), env.homeDirectory(), "triton_override");
  std::string ptxText;
  KernelArtifactFields fields;
  const bool found = KernelArtifactStore::loadFromDirectory(tritonKernelArtifactLayout(), overrideDir, cacheHash,
                                                            KernelArtifactGate::HAND_PLACED, ptxText, fields);
  return servedFromEntry(found, std::move(ptxText), fields, cacheHash, kernelName, defaultNumWarps, "override", binary);
}

void TritonGraphBackend::writeBinaryToDiskCache(const std::string& cacheHash, const TritonIRModule& irModule,
                                                const TritonCompiledBinary& binary) const {
  if (!sd::Environment::getInstance().tritonCacheEnabled()) return;
  if (cacheHash.empty() || binary.data == nullptr || binary.size == 0) return;

  if (KernelArtifactStore::store(tritonKernelArtifactLayout(), cacheHash, binary.data, binary.size,
                                 entryFields(irModule, binary))) {
    DSP_DIAG(JIT, "TritonGraphBackend: disk cache STORED %s for kernel '%s' (%zu bytes)", cacheHash.c_str(),
             irModule.kernelName.c_str(), binary.size);
  }
}

bool TritonGraphBackend::loadBinaryFromBundle(const std::string& bundleDir, const std::string& cacheHash,
                                              const std::string& kernelName, int defaultNumWarps,
                                              TritonCompiledBinary& binary) const {
  // An explicit policy directory: served whether or not the disk cache tier is enabled.
  if (bundleDir.empty() || cacheHash.empty()) return false;
  std::string payload;
  KernelArtifactFields fields;
  std::string reason;
  const bool found = KernelArtifactStore::loadFromDirectory(tritonKernelArtifactLayout(), bundleDir, cacheHash,
                                                            KernelArtifactGate::CACHED, payload, fields, &reason);
  return servedFromEntry(found, std::move(payload), fields, cacheHash, kernelName, defaultNumWarps, "bundle", binary,
                         reason.empty() ? std::string() : reason + " in " + bundleDir);
}

bool TritonGraphBackend::exportBinaryToDirectory(const std::string& outputDir, const std::string& cacheHash,
                                                 const TritonIRModule& irModule,
                                                 const TritonCompiledBinary& binary) const {
  if (outputDir.empty() || cacheHash.empty() || binary.data == nullptr || binary.size == 0) return false;
  const KernelArtifactLayout& layout = tritonKernelArtifactLayout();
  if (!KernelArtifactStore::storeToDirectory(layout, outputDir, cacheHash, binary.data, binary.size,
                                             entryFields(irModule, binary), layout.loweringAbi)) {
    return false;
  }
  DSP_DIAG(JIT, "TritonGraphBackend: bundle EXPORTED %s for kernel '%s' to %s (%zu bytes)", cacheHash.c_str(),
           irModule.kernelName.c_str(), outputDir.c_str(), binary.size);
  return true;
}

}  // namespace sd::graph

#endif // HAVE_TRITON
