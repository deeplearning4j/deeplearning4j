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

#include <graph/KernelArtifactStore.h>

#include <build_stamp.h>
#include <graph/DspDiagnostics.h>
#include <graph/DspHashUtils.h>
#include <system/Environment.h>

#include <algorithm>
#include <array>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <map>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iterator>
#include <mutex>
#include <sstream>
#include <system_error>
#include <thread>
#include <unordered_map>

#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#include <process.h>
#define SD_ARTIFACT_STORE_PID _getpid()
#else
#include <dirent.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#define SD_ARTIFACT_STORE_PID getpid()
#endif

namespace sd {
namespace graph {

namespace {

namespace fs = std::filesystem;

// A temp file younger than this may still belong to a live writer's atomic write; only older ones are leftovers of
// a killed writer.
constexpr auto kTempFileGrace = std::chrono::hours(1);
// Every engine key is at least a 64-bit hash rendered as 16 lowercase hex digits.
constexpr size_t kMinKeyChars = 16;
// The .meta field every store records: the FNV-1a64 of the payload bytes, checked on every load that finds it, so a
// payload torn by a crash or paired with another writer's .meta is a miss, never a served artifact.
constexpr const char* kPayloadDigestField = "payloadFnv64";

std::string payloadDigest(const void* data, size_t bytes) {
  uint64_t hash = dsp::fnv1a64(data, bytes);
  static constexpr char kHex[] = "0123456789abcdef";
  char buf[16];
  for (int i = 15; i >= 0; --i) {
    buf[i] = kHex[hash & 0xFu];
    hash >>= 4;
  }
  return std::string(buf, 16);
}

// Flush a finished file's data to stable storage before it is renamed into place: without it a crash after the
// rename can leave a zero-length or partial payload under the final name. False when the sync itself failed.
bool syncFile(const std::string& path) {
#ifdef _WIN32
  const int fd = _open(path.c_str(), _O_RDWR | _O_BINARY);
  if (fd < 0) return false;
  const bool synced = _commit(fd) == 0;
  _close(fd);
  return synced;
#else
  const int fd = ::open(path.c_str(), O_RDONLY);
  if (fd < 0) return false;
  const bool synced = ::fsync(fd) == 0;
  ::close(fd);
  return synced;
#endif
}

// Make a rename in `dir` durable. Best effort: a failure costs durability across a power loss, never correctness
// (the digest check rejects anything torn).
void syncDirectory(const std::string& dir) {
#ifndef _WIN32
  const int fd = ::open(dir.empty() ? "." : dir.c_str(), O_RDONLY);
  if (fd < 0) return;
  ::fsync(fd);
  ::close(fd);
#else
  (void)dir;
#endif
}

bool isLowerHex(char c) { return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'); }

bool isTempName(const std::string& name) { return name.find(".tmp.") != std::string::npos; }

bool isTempNameStr(const char* name) { return name != nullptr && std::strstr(name, ".tmp.") != nullptr; }

bool keySpanOfName(const KernelArtifactLayout& layout, const char* name, size_t& outBegin, size_t& outLen) {
  if (name == nullptr) return false;
  const size_t prefixLen = layout.filePrefix.size();
  if (prefixLen > 0 && std::strncmp(name, layout.filePrefix.data(), prefixLen) != 0) return false;
  size_t end = prefixLen;
  while (name[end] != '\0' && isLowerHex(name[end])) ++end;
  if (end - prefixLen < kMinKeyChars || name[end] != '.') return false;
  outBegin = prefixLen;
  outLen = end - prefixLen;
  return true;
}

// The key of a file this layout writes (<prefix><hex key>.<rest>), or "" for any other file.
std::string keyOfFile(const KernelArtifactLayout& layout, const std::string& name) {
  size_t begin = 0;
  size_t len = 0;
  if (!keySpanOfName(layout, name.c_str(), begin, len)) return "";
  return name.substr(begin, len);
}

struct DirFile {
  std::string name;
  std::string path;
  int64_t bytes = 0;
  fs::file_time_type mtime;
};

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

std::string normalizedDir(std::string dir) {
  while (dir.size() > 1 && (dir.back() == '/' || dir.back() == '\\')) dir.pop_back();
  return dir;
}

int64_t removeFile(const std::string& path) {
  std::error_code ec;
  const auto size = fs::file_size(path, ec);
  const int64_t bytes = ec ? 0 : static_cast<int64_t>(size);
  return fs::remove(path, ec) && !ec ? bytes : 0;
}

// The store manages only a layout's own cache directory: an override, export or bundle directory is never
// recency-stamped or trimmed.
bool isCacheDirectory(const KernelArtifactLayout& layout, const std::string& dir) {
  if (layout.cacheDir.empty() || dir.empty()) return false;
  if (dir == layout.cacheDir) return true;
  return normalizedDir(dir) == normalizedDir(layout.cacheDir);
}

// Keep one tier's cache directory within `budget` bytes: remove whole entries, least recently used first (an entry's
// newest file time, set by its store and refreshed by every cache-directory hit), until the tier fits. The entry just
// stored is never removed, even when it alone exceeds the budget. Temp files are a live writer's or the inventory
// purge's business and are left alone. Safe against concurrent trims and readers: a file already removed by another
// process is skipped, and a reader that loses an entry mid-load sees an ordinary miss. Returns the bytes the tier's
// entries hold afterwards, and the number of files listed through `listedFiles`.
int64_t trimDirectoryToBudget(const KernelArtifactLayout& layout, const std::string& dir, const std::string& keepKey,
                              int64_t budget, size_t& listedFiles) {
  listedFiles = 0;
  if (budget <= 0 || dir.empty()) return 0;
#ifndef _WIN32
  // Fast POSIX path: single fstatat(dirfd) per regular cache file and zero heap/map allocations
  // when total <= budget (avoids ~1s first-store stall on 100k+ file cache tiers).
  DIR* dp = ::opendir(dir.c_str());
  if (dp == nullptr) return 0;
  const int dfd = ::dirfd(dp);
  int64_t total = 0;
  while (struct dirent* ent = ::readdir(dp)) {
    const char* name = ent->d_name;
    if (name[0] == '.' && (name[1] == '\0' || (name[1] == '.' && name[2] == '\0'))) continue;
#ifdef DT_REG
    if (ent->d_type != DT_REG && ent->d_type != DT_UNKNOWN) continue;
    const bool knownReg = (ent->d_type == DT_REG);
#else
    const bool knownReg = false;
#endif
    size_t kBegin = 0;
    size_t kLen = 0;
    const bool trackEntry = !isTempNameStr(name) && keySpanOfName(layout, name, kBegin, kLen);
    if (knownReg) {
      ++listedFiles;
      if (!trackEntry) continue;
    }
    struct stat st {};
    if (::fstatat(dfd, name, &st, AT_SYMLINK_NOFOLLOW) != 0) continue;
    if (!knownReg) {
      if (!S_ISREG(st.st_mode)) continue;
      ++listedFiles;
      if (!trackEntry) continue;
    }
    total += static_cast<int64_t>(st.st_size);
  }
  if (total <= budget) {
    ::closedir(dp);
    return total;
  }

  struct PosixEntry {
    int64_t bytes = 0;
    int64_t lastUseNs = 0;
    std::vector<std::string> names;
  };
  std::unordered_map<std::string, PosixEntry> entries;
  total = 0;
  ::rewinddir(dp);
  while (struct dirent* ent = ::readdir(dp)) {
    const char* name = ent->d_name;
    if (name[0] == '.' && (name[1] == '\0' || (name[1] == '.' && name[2] == '\0'))) continue;
#ifdef DT_REG
    if (ent->d_type != DT_REG && ent->d_type != DT_UNKNOWN) continue;
#endif
    size_t kBegin = 0;
    size_t kLen = 0;
    if (isTempNameStr(name) || !keySpanOfName(layout, name, kBegin, kLen)) continue;
    struct stat st {};
    if (::fstatat(dfd, name, &st, AT_SYMLINK_NOFOLLOW) != 0 || !S_ISREG(st.st_mode)) continue;
#if defined(__APPLE__)
    const int64_t mtimeNs = static_cast<int64_t>(st.st_mtimespec.tv_sec) * 1000000000LL +
                            static_cast<int64_t>(st.st_mtimespec.tv_nsec);
#else
    const int64_t mtimeNs = static_cast<int64_t>(st.st_mtim.tv_sec) * 1000000000LL +
                            static_cast<int64_t>(st.st_mtim.tv_nsec);
#endif
    const int64_t sz = static_cast<int64_t>(st.st_size);
    std::string key(name + kBegin, kLen);
    PosixEntry& e = entries[std::move(key)];
    if (e.names.empty() || mtimeNs > e.lastUseNs) e.lastUseNs = mtimeNs;
    e.bytes += sz;
    e.names.emplace_back(name);
    total += sz;
  }
  if (total <= budget) {
    ::closedir(dp);
    return total;
  }
  const int64_t headroom = std::min<int64_t>(budget / 8, 256LL * 1024 * 1024);
  const int64_t target = std::max<int64_t>(0, budget - headroom);
  std::vector<std::pair<int64_t, std::string>> byAge;
  byAge.reserve(entries.size());
  for (const auto& entry : entries)
    if (entry.first != keepKey) byAge.emplace_back(entry.second.lastUseNs, entry.first);
  std::sort(byAge.begin(), byAge.end());
  const int64_t before = total;
  int64_t removedEntries = 0;
  for (const auto& aged : byAge) {
    if (total <= target) break;
    const PosixEntry& e = entries[aged.second];
    for (const std::string& fname : e.names) ::unlinkat(dfd, fname.c_str(), 0);
    total -= e.bytes;
    ++removedEntries;
  }
  ::closedir(dp);
  DSP_DIAG(JIT, "KernelArtifactStore: %s cache %s held %lld bytes over its %lld-byte budget; removed %lld least "
           "recently used entries, %lld bytes remain",
           layout.tier.c_str(), dir.c_str(), static_cast<long long>(before), static_cast<long long>(budget),
           static_cast<long long>(removedEntries), static_cast<long long>(total));
  return total;
#else
  struct Entry {
    int64_t bytes = 0;
    fs::file_time_type lastUse{};
    std::vector<std::string> files;
  };
  std::unordered_map<std::string, Entry> entries;
  int64_t total = 0;
  const std::vector<DirFile> files = listFiles(dir);
  listedFiles = files.size();
  for (const DirFile& file : files) {
    if (isTempName(file.name)) continue;
    const std::string key = keyOfFile(layout, file.name);
    if (key.empty()) continue;
    Entry& e = entries[key];
    if (e.files.empty() || file.mtime > e.lastUse) e.lastUse = file.mtime;
    e.bytes += file.bytes;
    e.files.push_back(file.path);
    total += file.bytes;
  }
  if (total <= budget) return total;
  // Trim with headroom below `budget` so a full cache does not re-list the entire directory on every single
  // subsequent store. Cap headroom at 1/8 of budget (and 256 MiB) so small test budgets keep newer entries.
  const int64_t headroom = std::min<int64_t>(budget / 8, 256LL * 1024 * 1024);
  const int64_t target = std::max<int64_t>(0, budget - headroom);
  std::vector<std::pair<fs::file_time_type, std::string>> byAge;
  byAge.reserve(entries.size());
  for (const auto& entry : entries)
    if (entry.first != keepKey) byAge.emplace_back(entry.second.lastUse, entry.first);
  std::sort(byAge.begin(), byAge.end());
  const int64_t before = total;
  int64_t removedEntries = 0;
  for (const auto& aged : byAge) {
    if (total <= target) break;
    const Entry& e = entries[aged.second];
    for (const std::string& path : e.files) removeFile(path);
    total -= e.bytes;
    ++removedEntries;
  }
  DSP_DIAG(JIT, "KernelArtifactStore: %s cache %s held %lld bytes over its %lld-byte budget; removed %lld least "
           "recently used entries, %lld bytes remain",
           layout.tier.c_str(), dir.c_str(), static_cast<long long>(before), static_cast<long long>(budget),
           static_cast<long long>(removedEntries), static_cast<long long>(total));
  return total;
#endif
}

// The bytes one cache directory holds, as this process last listed them plus what it stored since. A store adds its
// own size change in O(1), so storing costs nothing in the directory's size. The directory is listed (and trimmed)
// only when the figure cannot be trusted or may be over budget:
//   - this process has not listed it yet (its first store there);
//   - the budget changed since the last listing;
//   - the figure exceeds the budget (the trim this process's own stores make necessary, exactly as before);
//   - this process stored a sixteenth of the budget since the last listing, so entries OTHER processes add are
//     counted at least that often.
// Under-counting is bounded by that slack. Over-counting (another process trimmed, an entry was evicted) only brings
// the next listing forward. Before, every store listed and stat'ed the whole directory: O(N) per store, O(N^2) for a
// cold run over a large tier (43k files in the Vulkan SPIR-V tier).
struct DirectoryTally {
  int64_t bytes = 0;
  int64_t storedSinceListing = 0;
  int64_t budgetAtListing = -1;
};

std::mutex& directoryTallyMutex() {
  static std::mutex mutex;
  return mutex;
}

// Never destroyed: a store on another thread may run during static destruction.
std::unordered_map<std::string, DirectoryTally>& directoryTallies() {
  static auto* tallies = new std::unordered_map<std::string, DirectoryTally>();
  return *tallies;
}

// The bytes a file holds now, 0 when it does not exist.
int64_t existingBytes(const std::string& path) {
  std::error_code ec;
  const auto size = fs::file_size(path, ec);
  return ec ? 0 : static_cast<int64_t>(size);
}

// After a store into a layout's cache directory: count the store's size change and keep the tier within `budget`.
void keepCacheDirectoryWithinBudget(const KernelArtifactLayout& layout, const std::string& dir, const std::string& keepKey,
                                    int64_t sizeChange, int64_t storedBytes, int64_t budget) {
  if (budget <= 0) return;  // unbounded: nothing to keep, nothing listed
  const char* reason = nullptr;
  {
    std::lock_guard<std::mutex> lock(directoryTallyMutex());
    DirectoryTally& tally = directoryTallies()[dir];
    if (tally.budgetAtListing < 0) {
      reason = "first store";
    } else if (tally.budgetAtListing != budget) {
      reason = "budget changed";
    } else {
      tally.bytes += sizeChange;
      tally.storedSinceListing += storedBytes;
      if (tally.bytes > budget)
        reason = "over budget";
      else if (tally.storedSinceListing >= std::max<int64_t>(budget / 16, 1))
        reason = "recount";
    }
  }
  if (reason == nullptr) return;
  const auto start = std::chrono::steady_clock::now();
  size_t listedFiles = 0;
  const int64_t held = trimDirectoryToBudget(layout, dir, keepKey, budget, listedFiles);
  const auto micros =
      std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - start).count();
  {
    std::lock_guard<std::mutex> lock(directoryTallyMutex());
    DirectoryTally& tally = directoryTallies()[dir];
    tally.bytes = held;
    tally.storedSinceListing = 0;
    tally.budgetAtListing = budget;
  }
  DSP_DIAG(JIT, "KernelArtifactStore: %s cache %s listed (%s): %zu files, %lld bytes held of %lld, %lld us",
           layout.tier.c_str(), dir.c_str(), reason, listedFiles, static_cast<long long>(held),
           static_cast<long long>(budget), static_cast<long long>(micros));
}

std::string nativeBuildInfoHash() {
  std::ostringstream oss;
  oss << std::hex << std::setw(16) << std::setfill('0')
      << dsp::fnv1a64(LIBND4J_BUILD_STAMP, std::strlen(LIBND4J_BUILD_STAMP));
  return oss.str();
}

// Groups one directory's files into entries, first seen first.
void collectDirectory(const KernelArtifactLayout& layout, const std::string& dir, bool inactive,
                      std::vector<DiskCacheEntry>& entries) {
  std::unordered_map<std::string, size_t> index;
  std::vector<DiskCacheEntry> found;
  auto entryFor = [&](const std::string& key) -> DiskCacheEntry& {
    auto it = index.find(key);
    if (it != index.end()) return found[it->second];
    index.emplace(key, found.size());
    found.emplace_back();
    found.back().key = key;
    return found.back();
  };
  const auto now = fs::file_time_type::clock::now();
  for (const DirFile& file : listFiles(dir)) {
    const std::string key = keyOfFile(layout, file.name);
    if (key.empty()) continue;
    if (isTempName(file.name)) {
      if (now - file.mtime <= kTempFileGrace) continue;
      DiskCacheEntry& e = entryFor(file.name);
      e.bytes += file.bytes;
      e.files.push_back(file.path);
      e.staleReason = "temp";
      continue;
    }
    DiskCacheEntry& e = entryFor(key);
    e.bytes += file.bytes;
    e.files.push_back(file.path);
  }
  for (DiskCacheEntry& e : found) {
    if (e.staleReason.empty()) {
      const std::string metaPath = KernelArtifactStore::basePath(layout, dir, e.key) + ".meta";
      std::error_code ec;
      if (!fs::exists(metaPath, ec)) {
        e.staleReason = "no-meta";
      } else {
        const KernelArtifactFields fields = KernelArtifactStore::readFields(metaPath);
        const auto op = fields.find(layout.opNameField);
        if (op != fields.end()) e.opName = op->second;
        e.staleReason = KernelArtifactStore::staleReason(layout, fields);
        if (e.staleReason.empty() && inactive) e.staleReason = "inactive-dir";
      }
    }
    entries.push_back(std::move(e));
  }
}

}  // namespace

bool KernelArtifactStore::ensureDir(const std::string& dir) {
  if (dir.empty()) return false;
  std::error_code ec;
  if (fs::is_directory(dir, ec)) return true;
  fs::create_directories(dir, ec);
  if (ec && !fs::is_directory(dir)) {
    DSP_DIAG(JIT, "KernelArtifactStore: cannot create directory %s (%s)", dir.c_str(), ec.message().c_str());
    return false;
  }
  if (!fs::is_directory(dir, ec)) {
    DSP_DIAG(JIT, "KernelArtifactStore: cache path exists but is not a directory: %s", dir.c_str());
    return false;
  }
  return true;
}

namespace {

bool atomicWriteImpl(const std::string& finalPath, const void* data, size_t bytes, bool durableSync) {
  const std::string tmpPath = finalPath + ".tmp." + std::to_string(static_cast<long long>(SD_ARTIFACT_STORE_PID)) +
                              "." + std::to_string(std::hash<std::thread::id>()(std::this_thread::get_id()));
  {
    std::ofstream out(tmpPath, std::ios::binary | std::ios::trunc);
    if (!out.good()) {
      DSP_DIAG(JIT, "KernelArtifactStore: failed to open temp file %s", tmpPath.c_str());
      return false;
    }
    out.write(static_cast<const char*>(data), static_cast<std::streamsize>(bytes));
    out.flush();
    if (!out.good()) {
      DSP_DIAG(JIT, "KernelArtifactStore: failed to write temp file %s", tmpPath.c_str());
      out.close();
      std::remove(tmpPath.c_str());
      return false;
    }
  }
  if (durableSync && !syncFile(tmpPath)) {
    DSP_DIAG(JIT, "KernelArtifactStore: failed to sync temp file %s (errno=%d)", tmpPath.c_str(), errno);
    std::remove(tmpPath.c_str());
    return false;
  }
  if (std::rename(tmpPath.c_str(), finalPath.c_str()) != 0) {
    DSP_DIAG(JIT, "KernelArtifactStore: failed to finalize %s (errno=%d)", finalPath.c_str(), errno);
    std::remove(tmpPath.c_str());
    return false;
  }
  if (durableSync) syncDirectory(fs::path(finalPath).parent_path().string());
  return true;
}

}  // namespace

// Cache writes rely on POSIX atomic rename for reader isolation and per-entry magic/digest validation on read
// (power-loss torn entries are rejected and regenerated), so skipping per-file/per-dir fsync avoids 100ms+ journal
// flush stalls per compiled kernel on large cache directories. Exported bundles use durableSync=true directly.
bool KernelArtifactStore::atomicWrite(const std::string& finalPath, const void* data, size_t bytes) {
  return atomicWriteImpl(finalPath, data, bytes, /*durableSync=*/false);
}

void KernelArtifactStore::touchCacheEntry(const KernelArtifactLayout& layout, const std::string& dir,
                                          const std::string& path) {
  if (!isCacheDirectory(layout, dir) || path.empty()) return;
#ifndef _WIN32
  (void)::utimensat(AT_FDCWD, path.c_str(), nullptr, 0);
#else
  std::error_code touchEc;
  fs::last_write_time(path, fs::file_time_type::clock::now(), touchEc);
#endif
}

bool KernelArtifactStore::writeCachePayloadAndTrim(const KernelArtifactLayout& layout, const std::string& dir,
                                                   const std::string& key, const std::string& finalPath,
                                                   const void* data, size_t bytes) {
  if (dir.empty() || key.empty() || finalPath.empty() || data == nullptr || bytes == 0) return false;
  if (!ensureDir(dir)) return false;
  const bool cacheDirectory = isCacheDirectory(layout, dir);
  const int64_t replacedBytes = cacheDirectory ? existingBytes(finalPath) : 0;
  if (!atomicWrite(finalPath, data, bytes)) return false;
  if (cacheDirectory) {
    const int64_t storedBytes = static_cast<int64_t>(bytes);
    keepCacheDirectoryWithinBudget(layout, normalizedDir(dir), key, storedBytes - replacedBytes, storedBytes,
                                   static_cast<int64_t>(sd::Environment::getInstance().dspKernelArtifactCacheMaxBytes()));
  }
  return true;
}

std::string KernelArtifactStore::basePath(const KernelArtifactLayout& layout, const std::string& dir,
                                          const std::string& key) {
  return normalizedDir(dir) + "/" + layout.filePrefix + key;
}

#ifndef _WIN32
namespace {
bool readFieldsIfExistsPosix(const std::string& metaPath, KernelArtifactFields& fields) {
  fields.clear();
  const int fd = ::open(metaPath.c_str(), O_RDONLY);
  if (fd < 0) return false;
  char stackBuf[4096];
  std::string heapBuf;
  const char* data = stackBuf;
  size_t len = 0;
  struct stat st {};
  if (::fstat(fd, &st) == 0 && S_ISREG(st.st_mode) && st.st_size > 0) {
    const size_t expected = static_cast<size_t>(st.st_size);
    if (expected <= sizeof(stackBuf)) {
      while (len < expected) {
        const ssize_t n = ::read(fd, stackBuf + len, expected - len);
        if (n < 0) {
          if (errno == EINTR) continue;
          ::close(fd);
          return true;
        }
        if (n == 0) break;
        len += static_cast<size_t>(n);
      }
    } else {
      heapBuf.resize(expected);
      while (len < expected) {
        const ssize_t n = ::read(fd, &heapBuf[len], expected - len);
        if (n < 0) {
          if (errno == EINTR) continue;
          ::close(fd);
          return true;
        }
        if (n == 0) break;
        len += static_cast<size_t>(n);
      }
      heapBuf.resize(len);
    }
  } else {
    for (;;) {
      if (heapBuf.empty()) {
        const ssize_t n = ::read(fd, stackBuf + len, sizeof(stackBuf) - len);
        if (n < 0) {
          if (errno == EINTR) continue;
          ::close(fd);
          return true;
        }
        if (n == 0) break;
        len += static_cast<size_t>(n);
        if (len == sizeof(stackBuf)) {
          heapBuf.assign(stackBuf, len);
        }
      } else {
        const size_t cur = heapBuf.size();
        heapBuf.resize(cur + 4096);
        const ssize_t n = ::read(fd, &heapBuf[cur], 4096);
        if (n < 0) {
          if (errno == EINTR) {
            heapBuf.resize(cur);
            continue;
          }
          ::close(fd);
          return true;
        }
        heapBuf.resize(cur + static_cast<size_t>(n));
        if (n == 0) break;
      }
    }
  }
  ::close(fd);
  if (!heapBuf.empty()) {
    data = heapBuf.data();
    len = heapBuf.size();
  }
  const char* p = data;
  const char* const end = data + len;
  while (p < end) {
    const char* nl = static_cast<const char*>(std::memchr(p, '\n', static_cast<size_t>(end - p)));
    const char* lineEnd = (nl != nullptr) ? nl : end;
    const char* eq = static_cast<const char*>(std::memchr(p, '=', static_cast<size_t>(lineEnd - p)));
    if (eq != nullptr) {
      fields.emplace(std::string(p, static_cast<size_t>(eq - p)),
                     std::string(eq + 1, static_cast<size_t>(lineEnd - (eq + 1))));
    }
    p = (nl != nullptr) ? (nl + 1) : end;
  }
  return true;
}
}  // namespace
#endif

KernelArtifactFields KernelArtifactStore::readFields(const std::string& metaPath) {
  KernelArtifactFields fields;
#ifndef _WIN32
  (void)readFieldsIfExistsPosix(metaPath, fields);
  return fields;
#else
  std::ifstream in(metaPath);
  std::string line;
  while (std::getline(in, line)) {
    const size_t eq = line.find('=');
    if (eq == std::string::npos) continue;
    fields[line.substr(0, eq)] = line.substr(eq + 1);
  }
  return fields;
#endif
}

std::string KernelArtifactStore::staleReason(const KernelArtifactLayout& layout, const KernelArtifactFields& fields) {
  const auto abi = fields.find("cacheAbi");
  if (abi == fields.end() || abi->second != layout.cacheAbi) return "cache-abi";
  if (!layout.loweringAbi.empty()) {
    const auto lowering = fields.find("loweringAbi");
    if (lowering == fields.end() || lowering->second != layout.loweringAbi) return "lowering-abi";
  }
  if (layout.oracleStaleReason != nullptr) return layout.oracleStaleReason(fields);
  return "";
}

bool KernelArtifactStore::loadFromDirectory(const KernelArtifactLayout& layout, const std::string& dir,
                                            const std::string& key, KernelArtifactGate gate, std::string& payload,
                                            KernelArtifactFields& fields, std::string* reason) {
  payload.clear();
  fields.clear();
  auto miss = [&](const char* why) {
    if (reason != nullptr) *reason = why;
    payload.clear();
    fields.clear();
    return false;
  };
  if (dir.empty() || key.empty()) return miss("absent");
  const std::string base = basePath(layout, dir, key);
  const std::string payloadPath = base + layout.payloadExtension;
  size_t payloadSize = 0;
#ifdef _WIN32
  {
    std::error_code szEc;
    if (!fs::is_regular_file(payloadPath, szEc) || szEc) return miss("absent");
    const auto sz = fs::file_size(payloadPath, szEc);
    if (szEc || sz == 0) return miss("empty");
    payloadSize = static_cast<size_t>(sz);
  }
#else
  struct ScopedFd {
    int fd = -1;
    ~ScopedFd() {
      if (fd >= 0) ::close(fd);
    }
  };
  ScopedFd payloadFd;
  {
    payloadFd.fd = ::open(payloadPath.c_str(), O_RDONLY);
    if (payloadFd.fd < 0) return miss("absent");
    struct stat st {};
    if (::fstat(payloadFd.fd, &st) != 0 || !S_ISREG(st.st_mode)) return miss("absent");
    if (st.st_size <= 0) return miss("empty");
    payloadSize = static_cast<size_t>(st.st_size);
  }
#endif

  const std::string metaPath = base + ".meta";
#ifndef _WIN32
  const bool hasMeta = readFieldsIfExistsPosix(metaPath, fields);
  if (gate == KernelArtifactGate::CACHED) {
    if (!hasMeta) return miss("no-meta");
    const std::string stale = staleReason(layout, fields);
    if (!stale.empty()) {
      DSP_DIAG(JIT, "KernelArtifactStore: %s entry %s in %s is %s stale (entry cacheAbi '%s' loweringAbi '%s')",
               layout.tier.c_str(), key.c_str(), dir.c_str(), stale.c_str(),
               fields.count("cacheAbi") ? fields["cacheAbi"].c_str() : "<missing>",
               fields.count("loweringAbi") ? fields["loweringAbi"].c_str() : "<missing>");
      if (reason != nullptr) *reason = stale;
      payload.clear();
      fields.clear();
      return false;
    }
  }
#else
  std::error_code ec;
  const bool hasMeta = fs::exists(metaPath, ec);
  if (gate == KernelArtifactGate::CACHED) {
    if (!hasMeta) return miss("no-meta");
    fields = readFields(metaPath);
    const std::string stale = staleReason(layout, fields);
    if (!stale.empty()) {
      DSP_DIAG(JIT, "KernelArtifactStore: %s entry %s in %s is %s stale (entry cacheAbi '%s' loweringAbi '%s')",
               layout.tier.c_str(), key.c_str(), dir.c_str(), stale.c_str(),
               fields.count("cacheAbi") ? fields["cacheAbi"].c_str() : "<missing>",
               fields.count("loweringAbi") ? fields["loweringAbi"].c_str() : "<missing>");
      if (reason != nullptr) *reason = stale;
      payload.clear();
      fields.clear();
      return false;
    }
  } else if (hasMeta) {
    fields = readFields(metaPath);
  }
#endif

  // Read the payload only after metadata/ABI gates pass, using a single exact-sized bulk read
  // from the already-opened descriptor (avoids a duplicate stat+open path walk and EOF probe).
#ifndef _WIN32
  payload.resize(payloadSize);
  size_t totalGot = 0;
  while (totalGot < payloadSize) {
    const ssize_t n = ::read(payloadFd.fd, &payload[totalGot], payloadSize - totalGot);
    if (n < 0) {
      if (errno == EINTR) continue;
      return miss("absent");
    }
    if (n == 0) break;
    totalGot += static_cast<size_t>(n);
  }
  if (totalGot == 0) {
    return miss("empty");
  }
  if (totalGot < payloadSize) {
    payload.resize(totalGot);
  }
  ::close(payloadFd.fd);
  payloadFd.fd = -1;
#else
  std::ifstream in(payloadPath, std::ios::binary);
  if (!in.good()) return miss("absent");
  payload.resize(payloadSize);
  in.read(&payload[0], static_cast<std::streamsize>(payloadSize));
  const std::streamsize got = in.gcount();
  if (got <= 0) return miss("empty");
  if (static_cast<size_t>(got) < payloadSize) {
    payload.resize(static_cast<size_t>(got));
  } else if (in.peek() != std::char_traits<char>::eof()) {
    payload.append(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
  }
#endif
  // Entries written before the digest existed carry no field and are served on the ABI gates alone.
  const auto digest = fields.find(kPayloadDigestField);
  if (digest != fields.end() && digest->second != payloadDigest(payload.data(), payload.size())) {
    DSP_DIAG(JIT, "KernelArtifactStore: %s entry %s in %s fails its payload digest (%zu bytes); not served",
             layout.tier.c_str(), key.c_str(), dir.c_str(), payload.size());
    return miss("payload-digest");
  }
  // A served cache-directory entry is recently used: the size budget's trim removes least recently used first.
  touchCacheEntry(layout, dir, hasMeta ? metaPath : base + layout.payloadExtension);
  if (reason != nullptr) reason->clear();
  return true;
}

bool KernelArtifactStore::load(const KernelArtifactLayout& layout, const std::string& key, std::string& payload,
                               KernelArtifactFields& fields, bool* fromOverride) {
  if (fromOverride != nullptr) *fromOverride = false;
  if (!layout.overrideDir.empty() &&
      loadFromDirectory(layout, layout.overrideDir, key, KernelArtifactGate::CACHED, payload, fields)) {
    if (fromOverride != nullptr) *fromOverride = true;
    return true;
  }
  return loadFromDirectory(layout, layout.cacheDir, key, KernelArtifactGate::CACHED, payload, fields);
}

bool KernelArtifactStore::storeToDirectory(const KernelArtifactLayout& layout, const std::string& dir,
                                           const std::string& key, const void* payload, size_t bytes,
                                           const KernelArtifactFieldList& engineFields,
                                           const std::string& loweringAbi) {
  if (loweringAbi.empty()) {
    DSP_DIAG(JIT, "KernelArtifactStore: %s store of %s refused (no lowering ABI)", layout.tier.c_str(), key.c_str());
    return false;
  }
  if (dir.empty() || key.empty() || payload == nullptr || bytes == 0) return false;
  if (!ensureDir(dir)) return false;
  const std::string base = basePath(layout, dir, key);
  const bool cacheDirectory = isCacheDirectory(layout, dir);
  // The bytes this store replaces, so the cache directory's running tally moves by the store's net size change.
  const int64_t replacedBytes =
      cacheDirectory ? existingBytes(base + layout.payloadExtension) + existingBytes(base + ".meta") : 0;
  if (!atomicWrite(base + layout.payloadExtension, payload, bytes)) return false;

  std::ostringstream meta;
  meta << "cacheAbi=" << layout.cacheAbi << "\n";
  meta << "loweringAbi=" << loweringAbi << "\n";
  meta << "loweringToolchain=" << layout.loweringToolchain << "\n";
  meta << "nativeBuildInfoHash=" << nativeBuildInfoHash() << "\n";
  meta << kPayloadDigestField << "=" << payloadDigest(payload, bytes) << "\n";
  for (const auto& field : engineFields) meta << field.first << "=" << field.second << "\n";
  const std::string text = meta.str();
  // A payload without .meta is ignored on read, so a failed .meta leaves nothing servable behind.
  if (!atomicWrite(base + ".meta", text.data(), text.size())) return false;
  if (cacheDirectory) {
    const int64_t storedBytes = static_cast<int64_t>(bytes + text.size());
    keepCacheDirectoryWithinBudget(layout, normalizedDir(dir), key, storedBytes - replacedBytes, storedBytes,
                                   static_cast<int64_t>(sd::Environment::getInstance().dspKernelArtifactCacheMaxBytes()));
  }
  return true;
}

bool KernelArtifactStore::store(const KernelArtifactLayout& layout, const std::string& key, const void* payload,
                                size_t bytes, const KernelArtifactFieldList& engineFields) {
  return storeToDirectory(layout, layout.cacheDir, key, payload, bytes, engineFields, layout.loweringAbi);
}

int64_t KernelArtifactStore::evict(const KernelArtifactLayout& layout, const std::string& key) {
  if (key.empty()) return 0;
  int64_t removed = 0;
  int64_t files = 0;
  for (const DirFile& file : listFiles(normalizedDir(layout.cacheDir))) {
    if (keyOfFile(layout, file.name) != key) continue;
    const int64_t bytes = removeFile(file.path);
    removed += bytes;
    ++files;
  }
  DSP_DIAG(JIT, "KernelArtifactStore: evicted %s entry %s (%lld files, %lld bytes)", layout.tier.c_str(), key.c_str(),
           static_cast<long long>(files), static_cast<long long>(removed));
  return removed;
}

int64_t KernelArtifactStore::evictOp(const KernelArtifactLayout& layout, const std::string& opName) {
  if (opName.empty()) return 0;
  std::vector<DiskCacheEntry> entries;
  collectDirectory(layout, normalizedDir(layout.cacheDir), /*inactive=*/false, entries);
  int64_t removed = 0;
  for (const DiskCacheEntry& e : entries) {
    if (e.opName != opName) continue;
    for (const std::string& path : e.files) removed += removeFile(path);
  }
  DSP_DIAG(JIT, "KernelArtifactStore: evicted %s entries of op '%s' (%lld bytes)", layout.tier.c_str(),
           opName.c_str(), static_cast<long long>(removed));
  return removed;
}

DiskCacheTier KernelArtifactStore::collectTier(const KernelArtifactLayout& layout) {
  DiskCacheTier tier;
  tier.name = layout.tier;
  const std::string active = normalizedDir(layout.cacheDir);
  tier.directories.push_back(active);
  for (const std::string& dir : layout.inactiveDirs) {
    const std::string normalized = normalizedDir(dir);
    if (std::find(tier.directories.begin(), tier.directories.end(), normalized) == tier.directories.end())
      tier.directories.push_back(normalized);
  }
  for (size_t i = 0; i < tier.directories.size(); ++i)
    collectDirectory(layout, tier.directories[i], /*inactive=*/i != 0, tier.entries);
  return tier;
}

namespace {

// ─── Bundles: one STORED-only zip (no compression, no ZIP64) ─────────────────────────────────────────────────────

constexpr uint32_t kZipLocalHeaderSig = 0x04034b50;
constexpr uint32_t kZipCentralDirSig = 0x02014b50;
constexpr uint32_t kZipEndOfCentralDirSig = 0x06054b50;
constexpr uint64_t kZipMaxOffset = 0xFFFFFFFFull;
constexpr size_t kZipMaxFiles = 0xFFFF;
constexpr const char* kBundleManifest = "manifest.json";
constexpr const char* kBundleEntryDir = "kernels/";
// 1: the Triton-only bundle (targetArch of the exporting host, NVIDIA hardcoded). 2: any tier, per-entry device.
constexpr int kBundleFormatVersion = 2;

struct BundleFile {
  std::string name;
  std::string data;
};

void putU16(std::string& out, uint16_t v) {
  out.push_back(static_cast<char>(v & 0xFF));
  out.push_back(static_cast<char>((v >> 8) & 0xFF));
}

void putU32(std::string& out, uint32_t v) {
  for (int shift = 0; shift < 32; shift += 8) out.push_back(static_cast<char>((v >> shift) & 0xFF));
}

uint16_t getU16(const unsigned char* p) { return static_cast<uint16_t>(p[0] | (p[1] << 8)); }

uint32_t getU32(const unsigned char* p) {
  return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) | (static_cast<uint32_t>(p[2]) << 16) |
         (static_cast<uint32_t>(p[3]) << 24);
}

uint32_t crc32Of(const std::string& data) {
  static const std::array<uint32_t, 256> table = [] {
    std::array<uint32_t, 256> t{};
    for (uint32_t i = 0; i < 256; ++i) {
      uint32_t c = i;
      for (int j = 0; j < 8; ++j) c = (c & 1) ? (0xEDB88320u ^ (c >> 1)) : (c >> 1);
      t[i] = c;
    }
    return t;
  }();
  uint32_t crc = 0xFFFFFFFFu;
  for (unsigned char byte : data) crc = table[(crc ^ byte) & 0xFF] ^ (crc >> 8);
  return crc ^ 0xFFFFFFFFu;
}

// The archive bytes of `files`, or false when they exceed what a ZIP without ZIP64 records (65535 files, 32-bit
// sizes and offsets): writing them anyway wraps the counts and offsets into a corrupt archive.
bool zipStored(const std::vector<BundleFile>& files, std::string& archive) {
  archive.clear();
  if (files.size() > kZipMaxFiles) return false;
  const std::time_t now = std::time(nullptr);
  std::tm tm = {};
#ifdef _WIN32
  gmtime_s(&tm, &now);
#else
  gmtime_r(&now, &tm);
#endif
  const uint16_t dosTime = static_cast<uint16_t>((tm.tm_hour << 11) | (tm.tm_min << 5) | (tm.tm_sec / 2));
  const uint16_t dosDate = static_cast<uint16_t>(((tm.tm_year - 80) << 9) | ((tm.tm_mon + 1) << 5) | tm.tm_mday);
  std::vector<uint32_t> crcs;
  std::vector<uint32_t> offsets;
  for (const BundleFile& file : files) {
    if (file.name.size() > 0xFFFF || file.data.size() > kZipMaxOffset || archive.size() > kZipMaxOffset) return false;
    offsets.push_back(static_cast<uint32_t>(archive.size()));
    crcs.push_back(crc32Of(file.data));
    putU32(archive, kZipLocalHeaderSig);
    putU16(archive, 20);  // version needed to extract
    putU16(archive, 0);   // flags
    putU16(archive, 0);   // STORED
    putU16(archive, dosTime);
    putU16(archive, dosDate);
    putU32(archive, crcs.back());
    putU32(archive, static_cast<uint32_t>(file.data.size()));
    putU32(archive, static_cast<uint32_t>(file.data.size()));
    putU16(archive, static_cast<uint16_t>(file.name.size()));
    putU16(archive, 0);  // extra field length
    archive += file.name;
    archive += file.data;
  }
  const uint64_t centralStart = archive.size();
  if (centralStart > kZipMaxOffset) return false;
  for (size_t i = 0; i < files.size(); ++i) {
    putU32(archive, kZipCentralDirSig);
    putU16(archive, 20);  // version made by
    putU16(archive, 20);  // version needed to extract
    putU16(archive, 0);   // flags
    putU16(archive, 0);   // STORED
    putU16(archive, dosTime);
    putU16(archive, dosDate);
    putU32(archive, crcs[i]);
    putU32(archive, static_cast<uint32_t>(files[i].data.size()));
    putU32(archive, static_cast<uint32_t>(files[i].data.size()));
    putU16(archive, static_cast<uint16_t>(files[i].name.size()));
    putU16(archive, 0);  // extra field length
    putU16(archive, 0);  // comment length
    putU16(archive, 0);  // disk number start
    putU16(archive, 0);  // internal attributes
    putU32(archive, 0);  // external attributes
    putU32(archive, offsets[i]);
    archive += files[i].name;
  }
  if (archive.size() > kZipMaxOffset) return false;
  const uint64_t centralSize = archive.size() - centralStart;
  putU32(archive, kZipEndOfCentralDirSig);
  putU16(archive, 0);  // disk number
  putU16(archive, 0);  // disk with the central directory
  putU16(archive, static_cast<uint16_t>(files.size()));
  putU16(archive, static_cast<uint16_t>(files.size()));
  putU32(archive, static_cast<uint32_t>(centralSize));
  putU32(archive, static_cast<uint32_t>(centralStart));
  putU16(archive, 0);  // comment length
  return true;
}

// Every STORED file of the archive whose central and local records lie inside it and whose CRC matches. False when
// the archive or its central directory is unreadable. A file failing its own checks is skipped whole, never half read.
bool unzipStored(const std::string& path, std::vector<BundleFile>& files) {
  std::ifstream in(path, std::ios::binary);
  if (!in.good()) {
    DSP_DIAG(JIT, "KernelArtifactStore: cannot open bundle %s", path.c_str());
    return false;
  }
  const std::string bytes((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
  const size_t size = bytes.size();
  if (size < 22) {
    DSP_DIAG(JIT, "KernelArtifactStore: bundle %s is too small to be a zip (%zu bytes)", path.c_str(), size);
    return false;
  }
  const auto* data = reinterpret_cast<const unsigned char*>(bytes.data());
  // The end record sits in the last 22 bytes plus at most a 65535-byte comment.
  size_t eocd = std::string::npos;
  const size_t scanStop = size > 65557 ? size - 65557 : 0;
  for (size_t pos = size - 22 + 1; pos-- > scanStop;) {
    if (getU32(data + pos) == kZipEndOfCentralDirSig) {
      eocd = pos;
      break;
    }
  }
  if (eocd == std::string::npos) {
    DSP_DIAG(JIT, "KernelArtifactStore: bundle %s has no zip end record", path.c_str());
    return false;
  }
  const uint16_t count = getU16(data + eocd + 10);
  size_t cd = getU32(data + eocd + 16);
  for (uint16_t i = 0; i < count; ++i) {
    if (cd + 46 > size || getU32(data + cd) != kZipCentralDirSig) {
      DSP_DIAG(JIT, "KernelArtifactStore: bundle %s has a corrupt central directory at record %u", path.c_str(),
               static_cast<unsigned>(i));
      return false;
    }
    const uint16_t method = getU16(data + cd + 10);
    const uint32_t crc = getU32(data + cd + 16);
    const uint32_t compressed = getU32(data + cd + 20);
    const uint32_t length = getU32(data + cd + 24);
    const uint16_t nameLength = getU16(data + cd + 28);
    const size_t next = cd + 46 + nameLength + getU16(data + cd + 30) + getU16(data + cd + 32);
    const size_t local = getU32(data + cd + 42);
    if (next > size) {
      DSP_DIAG(JIT, "KernelArtifactStore: bundle %s central record %u runs past the archive", path.c_str(),
               static_cast<unsigned>(i));
      return false;
    }
    std::string name(bytes, cd + 46, nameLength);
    cd = next;
    if (method != 0 || compressed != length) {
      DSP_DIAG(JIT, "KernelArtifactStore: bundle %s file '%s' is not STORED; skipped", path.c_str(), name.c_str());
      continue;
    }
    if (local + 30 > size || getU32(data + local) != kZipLocalHeaderSig) {
      DSP_DIAG(JIT, "KernelArtifactStore: bundle %s file '%s' has no local header; skipped", path.c_str(),
               name.c_str());
      continue;
    }
    const size_t begin = local + 30 + getU16(data + local + 26) + getU16(data + local + 28);
    if (begin > size || length > size - begin) {
      DSP_DIAG(JIT, "KernelArtifactStore: bundle %s file '%s' runs past the archive; skipped", path.c_str(),
               name.c_str());
      continue;
    }
    BundleFile file;
    file.name = std::move(name);
    file.data.assign(bytes, begin, length);
    if (crc32Of(file.data) != crc) {
      DSP_DIAG(JIT, "KernelArtifactStore: bundle %s file '%s' fails its CRC; skipped", path.c_str(),
               file.name.c_str());
      continue;
    }
    files.push_back(std::move(file));
  }
  return true;
}

KernelArtifactFields fieldsOfText(const std::string& text) {
  KernelArtifactFields fields;
  std::istringstream in(text);
  std::string line;
  while (std::getline(in, line)) {
    const size_t eq = line.find('=');
    if (eq == std::string::npos) continue;
    fields[line.substr(0, eq)] = line.substr(eq + 1);
  }
  return fields;
}

std::string jsonEscaped(const std::string& text) {
  std::string out;
  for (const char c : text) {
    if (c == '"' || c == '\\') {
      out.push_back('\\');
      out.push_back(c);
    } else if (static_cast<unsigned char>(c) < 0x20) {
      char escaped[8];
      std::snprintf(escaped, sizeof(escaped), "\\u%04x", static_cast<unsigned>(static_cast<unsigned char>(c)));
      out += escaped;
    } else {
      out.push_back(c);
    }
  }
  return out;
}

// The string value of a top-level manifest key (the manifest writes them before "entries"), or "".
std::string manifestString(const std::string& manifest, const char* key) {
  const std::string needle = std::string("\"") + key + "\"";
  const size_t at = manifest.find(needle);
  if (at == std::string::npos) return "";
  const size_t colon = manifest.find(':', at + needle.size());
  const size_t open = colon == std::string::npos ? std::string::npos : manifest.find('"', colon + 1);
  const size_t close = open == std::string::npos ? std::string::npos : manifest.find('"', open + 1);
  return close == std::string::npos ? "" : manifest.substr(open + 1, close - open - 1);
}

std::string utcNow() {
  const std::time_t now = std::time(nullptr);
  std::tm tm = {};
#ifdef _WIN32
  gmtime_s(&tm, &now);
#else
  gmtime_r(&now, &tm);
#endif
  char text[32];
  std::strftime(text, sizeof(text), "%Y-%m-%dT%H:%M:%SZ", &tm);
  return text;
}

}  // namespace

int KernelArtifactStore::exportBundle(const KernelArtifactLayout& layout, const std::string& archField,
                                      const std::string& outputPath) {
  if (outputPath.empty() || layout.cacheDir.empty()) return -1;
  const std::string dir = normalizedDir(layout.cacheDir);
  std::vector<DiskCacheEntry> entries;
  collectDirectory(layout, dir, /*inactive=*/false, entries);

  std::vector<BundleFile> files(1);  // [0] is the manifest, filled last
  std::ostringstream listing;
  int64_t totalBytes = 0;
  int exported = 0;
  int skipped = 0;
  for (const DiskCacheEntry& e : entries) {
    // A stale entry is served neither by this runtime nor by any runtime sharing its ABIs; a temp file is a writer's.
    if (!e.staleReason.empty()) {
      ++skipped;
      continue;
    }
    std::vector<BundleFile> entryFiles;
    std::string metaText;
    bool readable = true;
    const std::string metaName = layout.filePrefix + e.key + ".meta";
    for (const std::string& path : e.files) {
      std::ifstream in(path, std::ios::binary);
      if (!in.good()) {
        readable = false;
        break;
      }
      BundleFile file;
      const std::string name = fs::path(path).filename().string();
      file.name = kBundleEntryDir + name;
      file.data.assign(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
      if (name == metaName) metaText = file.data;
      entryFiles.push_back(std::move(file));
    }
    // An entry evicted or trimmed while it was read, or whose .meta went with it, is left out whole.
    if (!readable || metaText.empty()) {
      ++skipped;
      continue;
    }
    const KernelArtifactFields fields = fieldsOfText(metaText);
    std::string arch;
    if (!archField.empty()) {
      const auto found = fields.find(archField);
      if (found != fields.end()) arch = found->second;
    }
    int64_t entryBytes = 0;
    for (BundleFile& file : entryFiles) {
      entryBytes += static_cast<int64_t>(file.data.size());
      files.push_back(std::move(file));
    }
    listing << (exported == 0 ? "" : ",\n") << "    {\"key\": \"" << e.key << "\", \"opName\": \""
            << jsonEscaped(e.opName) << "\", \"arch\": \"" << jsonEscaped(arch) << "\", \"bytes\": " << entryBytes
            << "}";
    totalBytes += entryBytes;
    ++exported;
  }
  if (exported == 0) {
    DSP_DIAG(JIT, "KernelArtifactStore: %s bundle export found no live entries in %s (%d skipped)",
             layout.tier.c_str(), dir.c_str(), skipped);
    return -1;
  }

  std::ostringstream manifest;
  manifest << "{\n";
  manifest << "  \"formatVersion\": " << kBundleFormatVersion << ",\n";
  manifest << "  \"createdAt\": \"" << utcNow() << "\",\n";
  manifest << "  \"tier\": \"" << jsonEscaped(layout.tier) << "\",\n";
  manifest << "  \"cacheAbi\": \"" << jsonEscaped(layout.cacheAbi) << "\",\n";
  manifest << "  \"loweringAbi\": \"" << jsonEscaped(layout.loweringAbi) << "\",\n";
  manifest << "  \"archField\": \"" << jsonEscaped(archField) << "\",\n";
  manifest << "  \"numEntries\": " << exported << ",\n";
  manifest << "  \"totalBytes\": " << totalBytes << ",\n";
  manifest << "  \"entries\": [\n" << listing.str() << "\n  ]\n";
  manifest << "}\n";
  files[0].name = kBundleManifest;
  files[0].data = manifest.str();

  std::string archive;
  if (!zipStored(files, archive)) {
    DSP_DIAG(JIT, "KernelArtifactStore: %s bundle of %d entries (%zu files, %lld bytes) exceeds a zip without "
             "ZIP64; not written",
             layout.tier.c_str(), exported, files.size(), static_cast<long long>(totalBytes));
    return -1;
  }
  if (!atomicWriteImpl(outputPath, archive.data(), archive.size(), /*durableSync=*/true)) return -1;
  DSP_DIAG(JIT, "KernelArtifactStore: exported %d %s entries (%lld bytes, %d skipped) to %s", exported,
           layout.tier.c_str(), static_cast<long long>(totalBytes), skipped, outputPath.c_str());
  return exported;
}

int KernelArtifactStore::importBundle(const KernelArtifactLayout& layout, const std::string& archField,
                                      const std::string& hostArch, const std::string& bundlePath,
                                      const std::string& targetDir, bool validateArch) {
  if (bundlePath.empty() || targetDir.empty()) return -1;
  std::vector<BundleFile> files;
  if (!unzipStored(bundlePath, files)) return -1;

  const size_t entryDirLength = std::strlen(kBundleEntryDir);
  const BundleFile* manifest = nullptr;
  std::map<std::string, std::vector<const BundleFile*>> byKey;
  for (const BundleFile& file : files) {
    if (file.name == kBundleManifest) {
      manifest = &file;
      continue;
    }
    if (file.name.compare(0, entryDirLength, kBundleEntryDir) != 0) continue;
    const std::string name = file.name.substr(entryDirLength);
    // Only <prefix><hex key>.<rest> without a separator: a bundle can never name a path outside targetDir.
    const std::string key = keyOfFile(layout, name);
    if (key.empty() || isTempName(name) || name.find('/') != std::string::npos ||
        name.find('\\') != std::string::npos) {
      continue;
    }
    byKey[key].push_back(&file);
  }
  if (manifest == nullptr) {
    DSP_DIAG(JIT, "KernelArtifactStore: bundle %s has no %s", bundlePath.c_str(), kBundleManifest);
    return -1;
  }
  // Format 1 (Triton only) names no tier; its entries are still judged one by one below.
  const std::string bundleTier = manifestString(manifest->data, "tier");
  if (!bundleTier.empty() && bundleTier != layout.tier) {
    DSP_DIAG(JIT, "KernelArtifactStore: bundle %s holds tier '%s', not '%s'", bundlePath.c_str(), bundleTier.c_str(),
             layout.tier.c_str());
    return -1;
  }
  if (!ensureDir(targetDir)) return -1;

  int published = 0;
  int deviceGated = 0;
  int otherDevice = 0;
  for (const auto& keyed : byKey) {
    const std::string& key = keyed.first;
    const std::string metaName = std::string(kBundleEntryDir) + layout.filePrefix + key + ".meta";
    const BundleFile* meta = nullptr;
    for (const BundleFile* file : keyed.second)
      if (file->name == metaName) meta = file;
    if (meta == nullptr) {
      DSP_DIAG(JIT, "KernelArtifactStore: bundle %s entry %s has no .meta; skipped", bundlePath.c_str(), key.c_str());
      continue;
    }
    const KernelArtifactFields fields = fieldsOfText(meta->data);
    const std::string stale = staleReason(layout, fields);
    if (!stale.empty()) {
      DSP_DIAG(JIT, "KernelArtifactStore: bundle %s entry %s is %s stale for this runtime; skipped",
               bundlePath.c_str(), key.c_str(), stale.c_str());
      continue;
    }
    if (validateArch && !archField.empty()) {
      ++deviceGated;
      const auto arch = fields.find(archField);
      if (arch == fields.end() || arch->second != hostArch) {
        ++otherDevice;
        DSP_DIAG(JIT, "KernelArtifactStore: bundle %s entry %s is for %s '%s', this runtime keys '%s'; skipped",
                 bundlePath.c_str(), key.c_str(), archField.c_str(),
                 arch == fields.end() ? "<missing>" : arch->second.c_str(), hostArch.c_str());
        continue;
      }
    }
    bool written = true;
    for (const BundleFile* file : keyed.second) {
      if (file == meta) continue;
      written = written && atomicWrite(targetDir + "/" + file->name.substr(entryDirLength), file->data.data(),
                                       file->data.size());
    }
    // The .meta last: until it lands a CACHED read sees no entry, and a hand-placed read finds no launch record
    // (binaryBytes, threadsPerWarp) and recompiles.
    written = written && atomicWrite(targetDir + "/" + meta->name.substr(entryDirLength), meta->data.data(),
                                     meta->data.size());
    if (written) ++published;
  }
  DSP_DIAG(JIT, "KernelArtifactStore: published %d of %zu %s bundle entries from %s into %s (%d for another device)",
           published, byKey.size(), layout.tier.c_str(), bundlePath.c_str(), targetDir.c_str(), otherDevice);
  if (published == 0 && deviceGated > 0 && otherDevice == deviceGated) return -2;
  return published;
}

std::string KernelArtifactStore::inspectBundle(const std::string& bundlePath) {
  if (bundlePath.empty()) return "{\"error\": \"null bundle path\"}";
  std::vector<BundleFile> files;
  if (!unzipStored(bundlePath, files)) return "{\"error\": \"cannot read bundle\"}";
  for (const BundleFile& file : files)
    if (file.name == kBundleManifest) return file.data;
  return "{\"error\": \"no manifest.json in bundle\"}";
}

}  // namespace graph
}  // namespace sd
