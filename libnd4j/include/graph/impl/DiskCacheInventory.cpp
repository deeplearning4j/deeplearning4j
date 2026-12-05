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

#include <graph/DiskCacheInventory.h>

#include <config.h>
#include <graph/DspDiagnostics.h>
#include <graph/KernelArtifactLayouts.h>
#include <graph/KernelArtifactStore.h>
#include <graph/ReplayCacheManager.h>
#include <graph/TritonDiskCacheLayout.h>
#include <system/Environment.h>

#if defined(SD_VULKAN) && defined(HAVE_VULKAN) && HAVE_VULKAN
#include <graph/vulkan/VulkanDeviceManager.h>
#include <graph/vulkan/VulkanPipelineCache.h>
#include <graph/vulkan/VulkanSpirvDiskCache.h>
#define SD_DISK_CACHE_INVENTORY_VULKAN 1
#endif

// The Level Zero chip's SPIR-V tier (ADR-0191 phase 2): LevelZeroSpirvDiskCache.cpp is compiled only into that chip.
#if defined(SD_LEVEL_ZERO) && defined(HAVE_LEVELZERO) && HAVE_LEVELZERO
#include <graph/levelzero/LevelZeroSpirvDiskCache.h>
#define SD_DISK_CACHE_INVENTORY_LEVELZERO 1
#endif

#include <algorithm>
#include <chrono>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <map>
#include <set>
#include <sstream>
#include <system_error>
#include <unordered_map>
#include <utility>

namespace sd {
namespace graph {

namespace {

namespace fs = std::filesystem;

// A temp file younger than this may still belong to a live writer's atomic
// write (tmp + rename); only older ones are leftovers of a killed writer.
constexpr auto kTempFileGrace = std::chrono::hours(1);

constexpr const char* kStaleTemp = "temp";
constexpr const char* kStaleDiagnostic = "diagnostic";

struct DirFile {
  std::string name;
  std::string path;
  int64_t bytes = 0;
  fs::file_time_type mtime;
};

// Regular files directly in `dir` (no recursion, never follows into subdirs).
std::vector<DirFile> listFiles(const std::string& dir) {
  std::vector<DirFile> files;
  if (dir.empty()) return files;
  std::error_code ec;
  if (!fs::is_directory(dir, ec)) return files;
  fs::directory_iterator it(dir, ec);
  const fs::directory_iterator end;
  for (; !ec && it != end; it.increment(ec)) {
    std::error_code fileEc;
    if (!it->is_regular_file(fileEc) || fileEc) continue;
    DirFile file;
    file.name = it->path().filename().string();
    file.path = it->path().string();
    const auto size = it->file_size(fileEc);
    file.bytes = fileEc ? 0 : static_cast<int64_t>(size);
    file.mtime = it->last_write_time(fileEc);
    files.push_back(std::move(file));
  }
  return files;
}

bool isHex(const std::string& text, size_t from, size_t count) {
  if (text.size() < from + count) return false;
  for (size_t i = from; i < from + count; ++i) {
    const char c = text[i];
    if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'))) return false;
  }
  return true;
}

bool startsWith(const std::string& text, const char* prefix) {
  const size_t n = std::strlen(prefix);
  return text.size() >= n && text.compare(0, n, prefix) == 0;
}

bool endsWith(const std::string& text, const char* suffix) {
  const size_t n = std::strlen(suffix);
  return text.size() >= n && text.compare(text.size() - n, n, suffix) == 0;
}

// "<final name>.tmp.<pid>.<tid>" written by every atomic writer of these caches.
bool isTempName(const std::string& name) { return name.find(".tmp.") != std::string::npos; }

bool isOldTemp(const DirFile& file) {
  const auto now = fs::file_time_type::clock::now();
  return now - file.mtime > kTempFileGrace;
}

// ── Triton ───────────────────────────────────────────────────────────────────

std::string normalizedDir(std::string dir) {
  while (dir.size() > 1 && (dir.back() == '/' || dir.back() == '\\')) dir.pop_back();
  return dir;
}

// The store's own tier: the layout carries the directories, ABIs and op-name field the Triton backend writes.
DiskCacheTier collectTritonKernelTier() { return KernelArtifactStore::collectTier(tritonKernelArtifactLayout()); }

// Diagnostic names the Triton backend writes into its dump dir.
bool isTritonDiagnosticName(const std::string& name) {
  if (startsWith(name, "ttir_")) return false;  // kernel cache entries, even when the dirs coincide
  return startsWith(name, "triton_") || startsWith(name, "tritoncpu_") || endsWith(name, ".dot");
}

DiskCacheTier collectTritonDiagnosticsTier() {
  DiskCacheTier tier;
  tier.name = "triton_diagnostics";
  // Where diagnostics go now, plus the pre-2026-11-22 shared root they used to land in.
  for (const std::string& candidate :
       {normalizedDir(tritonDiagnosticDir()), normalizedDir(tritonLegacyRootDir())}) {
    if (candidate.empty() ||
        std::find(tier.directories.begin(), tier.directories.end(), candidate) != tier.directories.end()) {
      continue;
    }
    tier.directories.push_back(candidate);
  }
  for (const std::string& dumpDir : tier.directories) {
    for (const DirFile& file : listFiles(dumpDir)) {
      if (!isTritonDiagnosticName(file.name)) continue;
      DiskCacheEntry e;
      e.key = file.name;
      e.bytes = file.bytes;
      e.staleReason = kStaleDiagnostic;
      e.files.push_back(file.path);
      tier.entries.push_back(std::move(e));
    }
  }
  return tier;
}

// ── CUDA JIT compilers (NVRTC, PTX libm) ─────────────────────────────────────

// The store's own tiers, one per JIT engine. No compiler version is passed, so no entry is judged lowering-abi
// stale: an entry of another NVRTC version is never looked up, but it is not this runtime's to call dead either.
void collectJitArtifactTiers(std::vector<DiskCacheTier>& tiers) {
  for (const std::string& engine : jitArtifactEngines()) {
    tiers.push_back(KernelArtifactStore::collectTier(jitArtifactLayout(engine, std::string())));
  }
}

// ── DSP replay artifacts ─────────────────────────────────────────────────────

// The v1 JIT entry (ADR-0175 before ADR-0191 phase 2): <device>/artifacts/<jit engine>/<sha256>.jitc. Nothing reads
// it any more.
bool isRetiredJitEntry(const fs::path& path) {
  if (path.extension() != ".jitc" || !path.has_parent_path()) return false;
  const std::string engine = path.parent_path().filename().string();
  const auto& engines = jitArtifactEngines();
  return std::find(engines.begin(), engines.end(), engine) != engines.end() &&
         path.parent_path().parent_path().filename().string() == "artifacts";
}

DiskCacheTier collectReplayTier() {
  DiskCacheTier tier;
  tier.name = "dsp_replay";
  const std::string root = normalizedDir(ReplayCacheManager::getInstance().getCacheDir());
  if (root.empty()) return tier;
  tier.directories.push_back(root);
  std::error_code ec;
  if (!fs::is_directory(root, ec)) return tier;
  // <root>/jit belongs to the JIT tiers (collectJitArtifactTiers) and <root>/openvino to the OpenVINO model tier
  // (collectOpenVinoModelTier); both report and purge their directories entry by entry.
  const fs::path jitRoot = fs::path(root) / "jit";
  const fs::path openVinoRoot = fs::path(root) / kOpenVinoModelCacheSubdir;
  fs::recursive_directory_iterator it(root, fs::directory_options::skip_permission_denied, ec);
  const fs::recursive_directory_iterator end;
  for (; !ec && it != end; it.increment(ec)) {
    std::error_code fileEc;
    if (it->is_directory(fileEc) && !fileEc && it.depth() == 0 &&
        (it->path() == jitRoot || it->path() == openVinoRoot)) {
      it.disable_recursion_pending();
      continue;
    }
    if (it->is_symlink(fileEc) || !it->is_regular_file(fileEc) || fileEc) continue;
    DiskCacheEntry e;
    e.key = fs::relative(it->path(), root, fileEc).string();
    if (fileEc) e.key = it->path().filename().string();
    const auto size = it->file_size(fileEc);
    e.bytes = fileEc ? 0 : static_cast<int64_t>(size);
    e.files.push_back(it->path().string());
    if (isRetiredJitEntry(it->path())) e.staleReason = "retired-jit-format";
    tier.entries.push_back(std::move(e));
  }
  return tier;
}

// ── OpenVINO ─────────────────────────────────────────────────────────────────

// The store's own tier. No compiler identity is passed, so no entry is judged lowering-abi stale: an entry of
// another OpenVINO build is never imported, but it is not this runtime's to call dead either.
DiskCacheTier collectOpenVinoModelTier() { return KernelArtifactStore::collectTier(openVinoModelArtifactLayout("")); }

// OpenVINO's private cache_dir the backend used before its compiled models moved to the store:
// <home>/.nd4j/openvino_cache/<compiler patch id>/. Nothing reads it any more; every file is stale.
DiskCacheTier collectOpenVinoRetiredCacheTier() {
  DiskCacheTier tier;
  tier.name = "openvino_retired_cache";
  const std::string home = sd::Environment::getInstance().homeDirectory();
  if (home.empty()) return tier;
  const std::string root = normalizedDir(home + "/.nd4j/openvino_cache");
  tier.directories.push_back(root);
  std::error_code ec;
  if (!fs::is_directory(root, ec)) return tier;
  fs::recursive_directory_iterator it(root, fs::directory_options::skip_permission_denied, ec);
  const fs::recursive_directory_iterator end;
  for (; !ec && it != end; it.increment(ec)) {
    std::error_code fileEc;
    if (it->is_symlink(fileEc) || !it->is_regular_file(fileEc) || fileEc) continue;
    DiskCacheEntry e;
    e.key = fs::relative(it->path(), root, fileEc).string();
    if (fileEc) e.key = it->path().filename().string();
    const auto size = it->file_size(fileEc);
    e.bytes = fileEc ? 0 : static_cast<int64_t>(size);
    e.files.push_back(it->path().string());
    e.staleReason = "retired-openvino-cache-dir";
    tier.entries.push_back(std::move(e));
  }
  return tier;
}

// ── Vulkan ───────────────────────────────────────────────────────────────────

#if defined(SD_DISK_CACHE_INVENTORY_VULKAN)

// The store's own tier, like Triton's: entry keys are the bare hex key the pipeline-binary tier pairs on.
DiskCacheTier collectVulkanSpirvTier() { return KernelArtifactStore::collectTier(VulkanSpirvDiskCache::layout()); }

DiskCacheTier collectVulkanPipelineBinaryTier(const DiskCacheTier& spirv) {
  DiskCacheTier tier;
  tier.name = "vulkan_pipeline_binary";
  const std::string dir = normalizedDir(VulkanSpirvDiskCache::pipelineBinaryDir());
  tier.directories.push_back(dir);

  // Device tags of every physical device this runtime can open. Without an
  // initialized device manager no tag is known, so no binary is judged by it.
  std::set<std::string> liveTags;
  auto& devices = VulkanDeviceManager::getInstance();
  const bool tagsKnown = devices.isInitialized();
  if (tagsKnown) {
    for (int d = 0; d < devices.deviceCount(); ++d) {
      VkPhysicalDevice physical = devices.getPhysicalDevice(d);
      if (physical != VK_NULL_HANDLE) liveTags.insert(VulkanPipelineCache::deviceTagOf(physical));
    }
  }
  std::unordered_map<std::string, std::string> spirvStale;
  for (const DiskCacheEntry& e : spirv.entries) spirvStale[e.key] = e.staleReason;

  for (const DirFile& file : listFiles(dir)) {
    DiskCacheEntry e;
    e.key = file.name;
    e.bytes = file.bytes;
    e.files.push_back(file.path);
    if (isTempName(file.name)) {
      if (!isOldTemp(file)) continue;
      e.staleReason = kStaleTemp;
    } else if (startsWith(file.name, "vkpc_") && endsWith(file.name, ".bin")) {
      // The retired monolithic per-device blob (before per-entry binaries).
      e.staleReason = "legacy-monolithic-blob";
    } else if (startsWith(file.name, "base.") && file.name.size() == 5 + 16 + 9 && isHex(file.name, 5, 16) &&
               endsWith(file.name, ".vkpcbase")) {
      // Per-device shared dictionary base for SDVKPC02 delta pipeline binaries.
      const std::string tag = file.name.substr(5, 16);
      e.key = "base." + tag;
      e.opName = "device-base";
      if (tagsKnown && liveTags.count(tag) == 0) {
        e.staleReason = "foreign-device-or-driver";
      }
    } else if (isHex(file.name, 0, 16) && file.name.size() == 16 + 1 + 16 + 5 && file.name[16] == '.' &&
               isHex(file.name, 17, 16) && endsWith(file.name, ".vkpc")) {
      e.key = file.name.substr(0, 16);
      const std::string tag = file.name.substr(17, 16);
      e.opName = VulkanSpirvDiskCache::pipelineBinaryOpName(file.path);
      auto paired = spirvStale.find(e.key);
      if (e.opName.empty()) {
        e.staleReason = "malformed";
      } else if (tagsKnown && liveTags.count(tag) == 0) {
        e.staleReason = "foreign-device-or-driver";
      } else if (paired != spirvStale.end() && !paired->second.empty()) {
        e.staleReason = "spirv-" + paired->second;
      }
    } else {
      continue;  // not a file this tier writes
    }
    tier.entries.push_back(std::move(e));
  }
  return tier;
}

DiskCacheTier collectVulkanFailedModulesTier() {
  DiskCacheTier tier;
  tier.name = "vulkan_failed_modules";
  const std::string dir =
      normalizedDir(VulkanSpirvDiskCache::configuredOrDefaultDir(std::string(), "failed_modules"));
  tier.directories.push_back(dir);
  for (const DirFile& file : listFiles(dir)) {
    DiskCacheEntry e;
    e.key = file.name;
    e.bytes = file.bytes;
    e.staleReason = kStaleDiagnostic;
    e.files.push_back(file.path);
    tier.entries.push_back(std::move(e));
  }
  return tier;
}

#endif  // SD_DISK_CACHE_INVENTORY_VULKAN

bool selected(const DiskCacheEntry& e, const std::string& scope, const std::string& opName) {
  if (scope == "all") return true;
  if (scope == "stale") return !e.staleReason.empty();
  return e.opName == opName;  // scope "op"
}

}  // namespace

std::vector<DiskCacheTier> collectNativeDiskCacheTiers() {
  std::vector<DiskCacheTier> tiers;
#if defined(SD_DISK_CACHE_INVENTORY_VULKAN)
  tiers.push_back(collectVulkanSpirvTier());
  tiers.push_back(collectVulkanPipelineBinaryTier(tiers.back()));
  tiers.push_back(collectVulkanFailedModulesTier());
#endif
#if defined(SD_DISK_CACHE_INVENTORY_LEVELZERO)
  tiers.push_back(KernelArtifactStore::collectTier(LevelZeroSpirvDiskCache::layout()));
#endif
  tiers.push_back(collectTritonKernelTier());
  tiers.push_back(collectTritonDiagnosticsTier());
  collectJitArtifactTiers(tiers);
  tiers.push_back(collectOpenVinoModelTier());
  tiers.push_back(collectOpenVinoRetiredCacheTier());
  tiers.push_back(collectReplayTier());
  return tiers;
}

std::string formatNativeDiskCacheReport(int topOps) {
  std::ostringstream out;
  for (const DiskCacheTier& tier : collectNativeDiskCacheTiers()) {
    int64_t bytes = 0;
    int64_t staleBytes = 0;
    int64_t staleEntries = 0;
    std::map<std::string, std::pair<int64_t, int64_t>> staleByReason;  // reason -> (entries, bytes)
    struct OpTotals {
      int64_t entries = 0;
      int64_t bytes = 0;
      int64_t staleBytes = 0;
    };
    std::map<std::string, OpTotals> byOp;
    for (const DiskCacheEntry& e : tier.entries) {
      bytes += e.bytes;
      OpTotals& op = byOp[e.opName.empty() ? std::string("<none>") : e.opName];
      op.entries += 1;
      op.bytes += e.bytes;
      if (!e.staleReason.empty()) {
        staleBytes += e.bytes;
        staleEntries += 1;
        op.staleBytes += e.bytes;
        auto& reason = staleByReason[e.staleReason];
        reason.first += 1;
        reason.second += e.bytes;
      }
    }
    std::string dirs;
    for (size_t i = 0; i < tier.directories.size(); ++i) {
      if (i > 0) dirs += ";";
      dirs += tier.directories[i];
    }
    out << "DISK_CACHE_TIER\ttier=" << tier.name << "\tentries=" << tier.entries.size() << "\tbytes=" << bytes
        << "\tstaleEntries=" << staleEntries << "\tstaleBytes=" << staleBytes << "\tdirs=" << dirs << "\n";
    DSP_DIAG(BACKEND, "DiskCacheInventory: tier %s: %zu entries, %lld bytes (%lld stale entries, %lld stale bytes) in %s",
             tier.name.c_str(), tier.entries.size(), static_cast<long long>(bytes),
             static_cast<long long>(staleEntries), static_cast<long long>(staleBytes), dirs.c_str());
    for (const auto& reason : staleByReason) {
      out << "DISK_CACHE_STALE\ttier=" << tier.name << "\treason=" << reason.first
          << "\tentries=" << reason.second.first << "\tbytes=" << reason.second.second << "\n";
    }
    std::vector<std::pair<std::string, OpTotals>> ops(byOp.begin(), byOp.end());
    std::sort(ops.begin(), ops.end(),
              [](const auto& a, const auto& b) { return a.second.bytes > b.second.bytes; });
    const size_t shown = topOps < 0 ? ops.size() : std::min(ops.size(), static_cast<size_t>(topOps));
    for (size_t i = 0; i < shown; ++i) {
      out << "DISK_CACHE_OP\ttier=" << tier.name << "\top=" << ops[i].first
          << "\tentries=" << ops[i].second.entries << "\tbytes=" << ops[i].second.bytes
          << "\tstaleBytes=" << ops[i].second.staleBytes << "\n";
    }
  }
  return out.str();
}

int64_t purgeNativeDiskCache(const std::string& tier, const std::string& scope, const std::string& opName) {
  if (scope != "all" && scope != "stale" && scope != "op") return -1;
  if (scope == "op" && opName.empty()) return -1;
  const std::vector<DiskCacheTier> tiers = collectNativeDiskCacheTiers();
  bool known = tier == "all";
  for (const DiskCacheTier& t : tiers) known = known || t.name == tier;
  if (!known) return -1;

  int64_t removed = 0;
  int64_t removedEntries = 0;
  for (const DiskCacheTier& t : tiers) {
    if (tier != "all" && t.name != tier) continue;
    for (const DiskCacheEntry& e : t.entries) {
      if (!selected(e, scope, opName)) continue;
      bool any = false;
      for (const std::string& path : e.files) {
        std::error_code ec;
        const auto size = fs::file_size(path, ec);
        const int64_t bytes = ec ? 0 : static_cast<int64_t>(size);
        if (fs::remove(path, ec) && !ec) {
          removed += bytes;
          any = true;
        }
      }
      if (any) removedEntries += 1;
    }
  }
  DSP_DIAG(BACKEND, "DiskCacheInventory: purged tier=%s scope=%s op=%s: %lld entries, %lld bytes", tier.c_str(),
           scope.c_str(), opName.c_str(), static_cast<long long>(removedEntries), static_cast<long long>(removed));
  return removed;
}

}  // namespace graph
}  // namespace sd
