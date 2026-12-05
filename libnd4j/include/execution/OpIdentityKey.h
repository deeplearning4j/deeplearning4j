/* ******************************************************************************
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

#ifndef SD_EXECUTION_OP_IDENTITY_KEY_H
#define SD_EXECUTION_OP_IDENTITY_KEY_H

// Deliberately NOT graph/kernelspec/KernelLaneCoverage.h: that header pulls in
// graph/NativeDynamicShapePlan.h (the whole DSP plan machinery) and is unsafe
// to include from the eager dispatch path (helpers/impl/KernelSelectionEnvironment.cpp,
// a translation unit every op execution touches). This leaf header reproduces
// only the two one-line string-format rules KernelLaneCoverage.cpp's
// nativeCoverageDeclarableKey()/nativeCoverageLegacyKey() already define (ADR-0167
// "Per-op routing policy" needs the identical format at the eager and DSP-graph-lane
// call sites, neither of which may include the kernelspec census header). Those two
// functions delegate to the ones below so the format can never drift between the
// census and ADR-0167's RoutingPolicy registry.
//
// Also carries the small DataType -> short coverage-dtype-token mapping
// (kernelDTypeBitNames()'s vocabulary, e.g. "F32") and a coarse per-artifact
// device-profile name, for the same reason: RoutingPolicy's three call sites
// (eager helper dispatch, DSP segment/graph-lane dispatch, and CoreConfig
// validation) must agree on one token spelling without any of them including
// graph/kernelspec headers.

#include <array/DataType.h>

#include <string>

namespace sd {
namespace execution {

// "declarable/<primaryOpName>" -- matches
// sd::kernelspec::nativeCoverageDeclarableKey() exactly (KernelLaneCoverage.cpp
// delegates to this function).
inline std::string declarableIdentityKey(const std::string& primaryOpName) {
  return "declarable/" + primaryOpName;
}

// "legacy/<family>/<opNumber>" -- matches sd::kernelspec::nativeCoverageLegacyKey()
// exactly (KernelLaneCoverage.cpp delegates to this function).
inline std::string legacyIdentityKey(const std::string& family, int opNumber) {
  return "legacy/" + family + "/" + std::to_string(opNumber);
}

// The one placeholder for "no concrete per-element dtype" -- matches
// sd::kernelspec::kNoCoverageDtypeToken (KernelLaneCoverage.cpp) exactly.
inline const char* noDtypeToken() { return "NONE"; }

// Short coverage-dtype token for `dtype` (kernelDTypeBitNames()'s own
// vocabulary, e.g. "F32"), or noDtypeToken() for a dtype that vocabulary does
// not name. A RoutingPolicy rule's dtype clause is written in this
// vocabulary, so every level resolves its own runtime DataType through this
// one function before doing a policy lookup.
inline std::string dtypeToken(DataType dtype) {
  switch (dtype) {
    case FLOAT32: return "F32";
    case HALF: return "F16";
    case BFLOAT16: return "BF16";
    case DOUBLE: return "F64";
    case INT32: return "I32";
    case INT64: return "I64";
    case INT8: return "I8";
    case BOOL: return "BOOL";
    case INT16: return "I16";
    case UINT8: return "U8";
    case UINT16: return "U16";
    case UINT32: return "U32";
    case UINT64: return "U64";
    default: return noDtypeToken();
  }
}

// Coarse per-artifact device-profile name for RoutingPolicy's `@device` match
// clause: "cpu", "cuda", or "vulkan" depending on how this translation unit
// was compiled. Deliberately per-ARTIFACT, not per-physical-device (matching
// how Level 1's helper-engine order and Level 2's DSP backend priority are
// already per-artifact concepts, not per-GPU-device ones) -- a finer per-
// device profile is a separate, unimplemented axis; see ADR-0167 open items.
inline const char* currentArtifactDeviceProfileName() {
#if defined(SD_CUDA)
  return "cuda";
#elif defined(SD_VULKAN)
  return "vulkan";
#else
  return "cpu";
#endif
}

}  // namespace execution
}  // namespace sd

#endif  // SD_EXECUTION_OP_IDENTITY_KEY_H
