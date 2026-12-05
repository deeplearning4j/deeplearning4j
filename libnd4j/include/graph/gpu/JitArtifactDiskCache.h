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

#ifndef LIBND4J_GRAPH_GPU_JIT_ARTIFACT_DISK_CACHE_H
#define LIBND4J_GRAPH_GPU_JIT_ARTIFACT_DISK_CACHE_H

#include <system/common.h>

#include <string>
#include <vector>

namespace sd {
namespace graph {

/**
 * ADR-0175 / ADR-0191 phase 2: the CUDA JIT compilers' (NVRTC segments and
 * PtxLibmModule's NVRTC libm wrappers) persistent artifact tier, an engine of
 * the shared KernelArtifactStore. Its layout is jitArtifactLayout
 * (KernelArtifactLayouts.h); this class supplies only the engine's identity
 * and its own load checks.
 *
 * The identity is the SHA-256 of a length-prefixed serialization of the
 * request: the engine, the compiler version, the target architecture, every
 * compile option in order and the complete generated source. An entry is
 * jit_<identity>.<payload> + .meta + .src, where .src holds that
 * serialization. A load serves the artifact only when the store's gates pass
 * (cache ABI, and the compiler version as lowering ABI), the .src equals the
 * request's serialization byte for byte (a hit is the artifact of an
 * identical compile, never a hash match) and the payload's SHA-256 equals the
 * .meta's artifactSha256 (a truncated or bit-flipped artifact is rejected and
 * recompiled rather than handed to the driver).
 *
 * The tier follows the DSP persistent-cache root and enable switch (ADR-0093);
 * when that cache is disabled, load() misses and store() writes nothing.
 * Every hit, miss, store and rejected entry is a DSP_DIAG JIT event.
 */
struct JitArtifactRequest {
  std::string engine;           // backend namespace, a jitArtifactEngines() row, e.g. "nvrtc"
  std::string compilerVersion;  // e.g. "nvrtc-12.9"
  std::string targetArch;       // e.g. "sm_89"
  std::vector<std::string> options;
  const std::string* source = nullptr;
};

class SD_LIB_HIDDEN JitArtifactDiskCache {
 public:
  /** The 64-hex SHA-256 entry identity of `request`. */
  static std::string identity(const JitArtifactRequest& request);

  /** True with `artifact` filled when an entry for exactly `request` exists. */
  static bool load(const JitArtifactRequest& request, std::vector<char>& artifact);

  /** Publishes `artifact` as the entry for `request`. IO failure is reported, never thrown. */
  static void store(const JitArtifactRequest& request, const std::vector<char>& artifact);

  /**
   * Removes the entry for `request`: a loaded artifact the driver rejected is never served again (the caller
   * recompiles and stores a fresh one).
   */
  static void evict(const JitArtifactRequest& request);
};

}  // namespace graph
}  // namespace sd

#endif  // LIBND4J_GRAPH_GPU_JIT_ARTIFACT_DISK_CACHE_H
