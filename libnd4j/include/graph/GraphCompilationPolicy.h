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

// The backend-neutral artifact policy, in its own header so a plain value that
// admission reads (kernelspec::SlotDescriptor) can carry it without pulling in
// GraphBackend.h.

#ifndef LIBND4J_GRAPH_COMPILATION_POLICY_H
#define LIBND4J_GRAPH_COMPILATION_POLICY_H

#include <string>

namespace sd {
namespace graph {

/**
 * Backend-neutral artifact policy shared by graph compilers and recorders.
 *
 * This value is passed explicitly through lowering. It must not be recovered
 * from thread-local or platform-global state because the same DSP lifecycle is
 * used by desktop, mobile, compiler, and command-buffer backends. Admission
 * receives it on the slot descriptor (kernelspec::SlotDescriptor::compilation,
 * filled from the plan's request by describeLaneSlot), so an emission probe
 * that compiles follows the same policy as the build it predicts.
 */
struct GraphCompilationPolicy {
  bool runtimeCompilationAllowed = true;
  std::string runtimeArtifactDirectory;
  // Explicit offline-generation destination, NEVER inferred from a runtime
  // bundle path: published provider artifacts must remain immutable even when
  // a desktop runtime allows JIT. Empty for every ordinary plan/session.
  std::string artifactOutputDirectory{};

  bool requiresPrecompiledArtifact() const {
    return !runtimeCompilationAllowed;
  }

  // The standalone policy: compile on demand, no bundle, no export.
  bool isDefault() const {
    return runtimeCompilationAllowed && runtimeArtifactDirectory.empty() && artifactOutputDirectory.empty();
  }

  /**
   * Policy of an op invoked outside any plan/session (direct exec, NDArray and
   * helper entry points): kernels lower on demand, no bundle is consulted and
   * nothing is exported. Plans, decode sessions and bundle generation must
   * pass their own policy instead.
   */
  static GraphCompilationPolicy standaloneEagerOp() { return {true, {}, {}}; }
};

}  // namespace graph
}  // namespace sd

#endif  // LIBND4J_GRAPH_COMPILATION_POLICY_H
