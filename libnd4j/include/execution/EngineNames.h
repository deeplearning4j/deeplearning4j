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

#ifndef SD_EXECUTION_ENGINE_NAMES_H
#define SD_EXECUTION_ENGINE_NAMES_H

// Deliberately NOT included from execution/Engine.h itself: Engine.h is a
// near-zero-dependency leaf header pulled in by hundreds of translation
// units, and every one of them would need to recompile if this file's
// string-table content lived there instead. This header is only included by
// the handful of call sites that actually need name<->Engine parsing
// (CoreConfig.cpp's helper-engine property validation, and
// KernelSelectionEnvironment.cpp's SD_KERNEL_FORCE_ENGINE/SD_KERNEL_DISABLE_ENGINES
// parsing, which now delegates here instead of keeping its own copy of the
// same table).
#include <execution/Engine.h>

#include <algorithm>
#include <cctype>
#include <string>

namespace samediff {

/**
 * Case-insensitive engine name lookup for user-facing configuration (system
 * properties, env vars). Accepts both the canonical samediff::Engine
 * identifiers (cpu, cuda, tpu, zluda_amd, zluda_intel, metal, vulkan,
 * opencl, vlm, mps, accelerate, onednn, arm, mlir, any) and aliases that
 * name a vendor delegation backend rather than the Engine tag the backend
 * happens to share (cudnn/cusolver -> ENGINE_CUDA; miopen -> ENGINE_ZLUDA_AMD;
 * mkldnn/mkl -> ENGINE_ONEDNN; armcompute/acl -> ENGINE_ARM), since those are
 * the names a user actually knows. Returns false, leaving outEngine
 * unchanged, when `name` matches none of the above; callers decide whether
 * that is an error. Never throws.
 */
inline bool tryParseEngineName(const std::string& name, Engine& outEngine) {
  std::string lower = name;
  std::transform(lower.begin(), lower.end(), lower.begin(),
                 [](unsigned char c) { return static_cast<char>(std::tolower(c)); });

  if (lower == "cpu") { outEngine = ENGINE_CPU; return true; }
  if (lower == "cuda") { outEngine = ENGINE_CUDA; return true; }
  if (lower == "tpu" || lower == "pjrt") { outEngine = ENGINE_TPU; return true; }
  if (lower == "zluda_amd" || lower == "zluda-amd") { outEngine = ENGINE_ZLUDA_AMD; return true; }
  if (lower == "zluda_intel" || lower == "zluda-intel") { outEngine = ENGINE_ZLUDA_INTEL; return true; }
  if (lower == "metal") { outEngine = ENGINE_METAL; return true; }
  if (lower == "vulkan") { outEngine = ENGINE_VULKAN; return true; }
  if (lower == "opencl") { outEngine = ENGINE_OPENCL; return true; }
  if (lower == "vlm") { outEngine = ENGINE_VLM; return true; }
  if (lower == "mps") { outEngine = ENGINE_MPS; return true; }
  if (lower == "accelerate") { outEngine = ENGINE_ACCELERATE; return true; }
  if (lower == "onednn" || lower == "mkldnn" || lower == "mkl") { outEngine = ENGINE_ONEDNN; return true; }
  if (lower == "arm" || lower == "armcompute" || lower == "acl") { outEngine = ENGINE_ARM; return true; }
  if (lower == "mlir") { outEngine = ENGINE_MLIR; return true; }
  if (lower == "any") { outEngine = ENGINE_ANY; return true; }
  // Vendor-library aliases: these name a DerivedDelegationHelper backend
  // (registerDelegationBackendProvider), which carries the samediff::Engine
  // tag listed, not a distinct Engine value of its own. Disabling "cudnn" and
  // disabling "cusolver" are therefore indistinguishable at this granularity
  // on a CUDA artifact -- both share ENGINE_CUDA, and so does nothing else
  // registered as a PlatformHelper on a CUDA artifact (native CUDA execution
  // itself is never a PlatformHelper, so it is never affected by disabling
  // this engine). See ADR-0163.
  if (lower == "cudnn") { outEngine = ENGINE_CUDA; return true; }
  if (lower == "cusolver") { outEngine = ENGINE_CUDA; return true; }
  if (lower == "miopen") { outEngine = ENGINE_ZLUDA_AMD; return true; }
  return false;
}

}  // namespace samediff

#endif  // SD_EXECUTION_ENGINE_NAMES_H
