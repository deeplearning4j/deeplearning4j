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

/**
 * Triton kernel cache bundle export/import: the Triton tier of KernelArtifactStore's bundle (ADR-0191).
 *
 * Export writes every live entry of the Triton cache directory. Import publishes into the override directory
 * (triton_override/): it is read before the cache and never trimmed by the cache budget, so imported kernels persist
 * and the user's cache directory stays the runtime's own.
 *
 * computeDiskCacheHash mixes the target architecture into the key, so an entry is only ever looked up on the
 * architecture it records as targetArch, and a validated import publishes only those. Before 2026-11-25 import
 * accepted any older sm_XX of the same major ("PTX forward compatibility") although the key never matched them, and it
 * refused every AMD and Intel architecture.
 */

#include <config.h>

#if HAVE_TRITON

#include <graph/DspDiagnostics.h>
#include <graph/KernelArtifactLayouts.h>
#include <graph/KernelArtifactStore.h>
#include <graph/TritonDiskCacheLayout.h>
#include <graph/gpu/TritonTargetDispatch.h>
#include <graph/gpu/TritonTargetTraits.h>
#include <system/Environment.h>

#include <string>

namespace sd::graph {

namespace {

// The .meta field TritonGraphBackend::writeBinaryToDiskCache records the target architecture in.
constexpr const char* kTritonArchField = "targetArch";

// The architecture this runtime keys kernels on, resolved as computeDiskCacheHash resolves it.
std::string tritonHostArch() {
  const std::string archOverride = sd::Environment::getInstance().tritonOverrideArch();
  return archOverride.empty() ? TritonTargetTraits::currentArch() : archOverride;
}

}  // namespace

int exportTritonCacheBundleImpl(const char* outputPath) {
  if (outputPath == nullptr || outputPath[0] == '\0') {
    DSP_DIAG(JIT, "TritonCacheBundle: export failed — null output path");
    return -1;
  }
  return KernelArtifactStore::exportBundle(tritonKernelArtifactLayout(), kTritonArchField, outputPath);
}

int importTritonCacheBundleImpl(const char* bundlePath, bool validateArch) {
  if (bundlePath == nullptr || bundlePath[0] == '\0') {
    DSP_DIAG(JIT, "TritonCacheBundle: import failed — null bundle path");
    return -1;
  }
  auto& env = sd::Environment::getInstance();
  const std::string overrideDir =
      configuredOrDefaultTritonDir(env.tritonOverrideDir(), env.homeDirectory(), "triton_override");
  const int imported = KernelArtifactStore::importBundle(tritonKernelArtifactLayout(), kTritonArchField,
                                                         tritonHostArch(), bundlePath, overrideDir, validateArch);
  // The override directory is read only with the kernel override on.
  if (imported > 0) env.setTritonKernelOverride(true);
  return imported;
}

const char* inspectTritonCacheBundleImpl(const char* bundlePath) {
  static thread_local std::string result;
  result = KernelArtifactStore::inspectBundle(bundlePath == nullptr ? std::string() : std::string(bundlePath));
  return result.c_str();
}

}  // namespace sd::graph

#endif  // HAVE_TRITON
