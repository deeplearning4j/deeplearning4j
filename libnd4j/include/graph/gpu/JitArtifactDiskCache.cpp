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

#include <graph/gpu/JitArtifactDiskCache.h>

#include <graph/DspDiagnostics.h>
#include <graph/dispatch/ArtifactCacheWitness.h>
#include <graph/KernelArtifactLayouts.h>
#include <graph/KernelArtifactStore.h>
#include <helpers/ContentDigest.h>

#include <cstdint>
#include <fstream>
#include <iterator>

namespace sd {
namespace graph {

namespace {

constexpr char kMagic[8] = {'N', 'D', '4', 'J', 'J', 'I', 'T', '\1'};
// The identity serialization's own format word. It is part of every identity, so it stays fixed while the entry
// format (the layout's cacheAbi) moves: the same request keeps the same key.
constexpr const char* kIdentityFormat = "nd4j-jit-artifact-cache-v1";
// The .meta field recording the payload's SHA-256 hex, verified on every load.
constexpr const char* kArtifactDigestField = "artifactSha256";
// The sidecar holding the identity serialization, compared byte for byte on every load.
constexpr const char* kIdentitySuffix = ".src";

void appendField(std::string& out, const void* data, size_t bytes) {
  const uint64_t length = static_cast<uint64_t>(bytes);
  out.append(reinterpret_cast<const char*>(&length), sizeof(length));
  out.append(static_cast<const char*>(data), bytes);
}

void appendField(std::string& out, const std::string& value) { appendField(out, value.data(), value.size()); }

// Every identity field of the request, length-prefixed, in a fixed order: the SHA-256 of this text is the entry's
// key, and the entry's .src holds exactly this text, so a load can compare it byte for byte.
std::string identityPrefix(const JitArtifactRequest& request) {
  std::string out(kMagic, sizeof(kMagic));
  appendField(out, std::string(kIdentityFormat));
  appendField(out, request.engine);
  appendField(out, request.compilerVersion);
  appendField(out, request.targetArch);
  const uint64_t optionCount = static_cast<uint64_t>(request.options.size());
  out.append(reinterpret_cast<const char*>(&optionCount), sizeof(optionCount));
  for (const std::string& option : request.options) appendField(out, option);
  appendField(out, *request.source);
  return out;
}

std::string readWholeFile(const std::string& path, bool& present) {
  std::ifstream in(path, std::ios::binary);
  present = in.good();
  if (!present) return std::string();
  return std::string((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
}

}  // namespace

std::string JitArtifactDiskCache::identity(const JitArtifactRequest& request) {
  const std::string prefix = identityPrefix(request);
  return sha256Hex(prefix.data(), prefix.size());
}

bool JitArtifactDiskCache::load(const JitArtifactRequest& request, std::vector<char>& artifact) {
  artifact.clear();
  if (request.source == nullptr) return false;
  const KernelArtifactLayout layout = jitArtifactLayout(request.engine, request.compilerVersion);
  if (layout.cacheDir.empty()) {
    DSP_DIAG(JIT, "JIT_ARTIFACT_CACHE disabled engine=%s arch=%s (no DSP persistent cache directory or unknown engine)",
             request.engine.c_str(), request.targetArch.c_str());
    return false;
  }
  const std::string prefix = identityPrefix(request);
  const std::string key = sha256Hex(prefix.data(), prefix.size());
  std::string payload;
  KernelArtifactFields fields;
  std::string reason;
  if (!KernelArtifactStore::loadFromDirectory(layout, layout.cacheDir, key, KernelArtifactGate::CACHED, payload, fields,
                                              &reason)) {
    // ADR-0194 phase-4 witness (ArtifactCacheWitness.h): the store is content-addressed -- the key is the digest of
    // the request's engine, compiler, target, options and source -- so it is the lookup's identity and artifact.
    sd::kernelspec::witnessContentAddressedLookup(request.engine.c_str(), false, sd::kernelspec::ArtifactCacheTier::DISK,
                                                  key, reason == "absent" ? nullptr : reason.c_str());
    return false;
  }
  // A different request behind a colliding key, or a foreign or truncated sidecar, is never served.
  bool identityPresent = false;
  const std::string recorded =
      readWholeFile(KernelArtifactStore::basePath(layout, layout.cacheDir, key) + kIdentitySuffix, identityPresent);
  if (!identityPresent || recorded != prefix) {
    sd::kernelspec::witnessContentAddressedLookup(request.engine.c_str(), false, sd::kernelspec::ArtifactCacheTier::DISK,
                                                  key, "identity_mismatch");
    return false;
  }
  // A truncated or bit-flipped artifact is never handed to the driver.
  const auto digest = fields.find(kArtifactDigestField);
  if (digest == fields.end() || digest->second != sha256Hex(payload.data(), payload.size())) {
    sd::kernelspec::witnessContentAddressedLookup(request.engine.c_str(), false, sd::kernelspec::ArtifactCacheTier::DISK,
                                                  key, "artifact_digest");
    return false;
  }
  artifact.assign(payload.begin(), payload.end());
  sd::kernelspec::witnessContentAddressedLookup(request.engine.c_str(), true, sd::kernelspec::ArtifactCacheTier::DISK,
                                                key);
  return true;
}

void JitArtifactDiskCache::store(const JitArtifactRequest& request, const std::vector<char>& artifact) {
  if (request.source == nullptr || artifact.empty()) return;
  const KernelArtifactLayout layout = jitArtifactLayout(request.engine, request.compilerVersion);
  if (layout.cacheDir.empty()) return;
  const std::string prefix = identityPrefix(request);
  const std::string key = sha256Hex(prefix.data(), prefix.size());
  // The sidecar goes first: once the store publishes the .meta, every file a load reads is in place.
  const bool stored =
      KernelArtifactStore::ensureDir(layout.cacheDir) &&
      KernelArtifactStore::atomicWrite(KernelArtifactStore::basePath(layout, layout.cacheDir, key) + kIdentitySuffix,
                                       prefix.data(), prefix.size()) &&
      KernelArtifactStore::store(layout, key, artifact.data(), artifact.size(),
                                 {{"engine", request.engine},
                                  {"compilerVersion", request.compilerVersion},
                                  {"targetArch", request.targetArch},
                                  {kArtifactDigestField, sha256Hex(artifact.data(), artifact.size())}});
  if (!stored) {
    DSP_DIAG(JIT, "JIT_ARTIFACT_CACHE store_failed engine=%s identity=%s dir=%s", request.engine.c_str(), key.c_str(),
             layout.cacheDir.c_str());
    return;
  }
  DSP_DIAG(JIT, "JIT_ARTIFACT_CACHE store engine=%s arch=%s identity=%s artifactBytes=%zu", request.engine.c_str(),
           request.targetArch.c_str(), key.c_str(), artifact.size());
}

void JitArtifactDiskCache::evict(const JitArtifactRequest& request) {
  if (request.source == nullptr) return;
  const KernelArtifactLayout layout = jitArtifactLayout(request.engine, request.compilerVersion);
  if (layout.cacheDir.empty()) return;
  const std::string prefix = identityPrefix(request);
  const std::string key = sha256Hex(prefix.data(), prefix.size());
  const int64_t removed = KernelArtifactStore::evict(layout, key);
  DSP_DIAG(JIT, "JIT_ARTIFACT_CACHE evict engine=%s arch=%s identity=%s bytes=%lld", request.engine.c_str(),
           request.targetArch.c_str(), key.c_str(), static_cast<long long>(removed));
}

}  // namespace graph
}  // namespace sd
