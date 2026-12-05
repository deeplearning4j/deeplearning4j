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

#include <graph/gpu/TritonTargetTraits.h>

#if !defined(SD_CUDA) && !defined(SD_LEVEL_ZERO)
// The CPU artifact's Triton arch is the host CPU name; it keys the disk cache
// and ArtifactIdentity, so there is no placeholder value: a Triton CPU build
// without LLVM's host-detection header is a configuration error.
#include "llvm/ADT/StringRef.h"
#ifdef SD_MLIR_HAS_HOST_TARGETPARSER
#include "llvm/TargetParser/Host.h"
#elif defined(SD_MLIR_HAS_HOST_SUPPORT)
#include "llvm/Support/Host.h"
#else
#error "Triton CPU requires LLVM host detection (SD_MLIR_HAS_HOST_TARGETPARSER or SD_MLIR_HAS_HOST_SUPPORT from FindMLIR.cmake)"
#endif
#endif  // !SD_CUDA && !SD_LEVEL_ZERO

namespace sd {
namespace graph {

TritonGpuTarget TritonTargetTraits::currentTarget() {
#if defined(SD_CUDA) || defined(SD_LEVEL_ZERO)
  // Unchanged behavior: the real GPU driver probe, still only linkable from
  // the CUDA/AMD/Intel artifact that compiles TritonTargetDispatch.cpp.
  return TritonTargetDispatch::detectTarget();
#else
  // The CPU artifact never compiles TritonTargetDispatch.cpp (its
  // detectTarget()/compile()/loadModule()/launchKernel() are GPU-ISA/driver
  // methods with no CPU meaning -- see MainBuildFlow.cmake's
  // collect_all_sources). There is nothing to probe: this binary's only
  // Triton target is the host CPU.
  return TritonGpuTarget::CPU;
#endif
}

std::string TritonTargetTraits::currentArch() {
#if defined(SD_CUDA) || defined(SD_LEVEL_ZERO)
  // Unchanged behavior: the real GPU driver probe, still only linkable from
  // the CUDA/AMD/Intel artifact that compiles TritonTargetDispatch.cpp.
  return TritonTargetDispatch::getTargetArch();
#else
  // The CPU artifact never compiles TritonTargetDispatch.cpp. The host CPU
  // name LLVM's own getHostCPUName() reports is the same authority
  // JITTargetMachineBuilder::detectHost()->getCPU() (and therefore
  // HostCpuDeviceProfile.cpp's detectHostCpuFacts(), and the Triton CPU
  // target's own JIT compile through MLIREngine's createStrictFusionEngine)
  // already resolves to -- one call, not a second independent probe.
  return llvm::sys::getHostCPUName().str();
#endif
}

std::string TritonTargetTraits::loweringDeviceKey(int deviceOrdinal) {
#if defined(SD_CUDA) || defined(SD_LEVEL_ZERO)
  if (TritonTargetDispatch::detectTarget() != TritonGpuTarget::INTEL) return "";
  TritonIntelDeviceFacts facts;
  const std::string unmeasured = TritonTargetDispatch::intelDeviceFacts(deviceOrdinal, &facts);
  // An unmeasured device compiles nothing (TritonTargetDispatch::compile fails first), so its key only has to differ
  // from every measured one.
  return unmeasured.empty() ? "intel:" + facts.cacheKey() : "intel:unmeasured";
#else
  (void)deviceOrdinal;
  return "";
#endif
}

const char* TritonTargetTraits::externMathPrefix(TritonGpuTarget target) {
  switch (target) {
    case TritonGpuTarget::NVIDIA:
      return "__nv_";
    default:
      // CPU: bare libm name, resolved through MlirParallelRuntime's host
      // symbol table (see this method's header doc). AMD/INTEL: no link
      // step exists yet either; callers must gate on availability first.
      return "";
  }
}

bool TritonTargetTraits::needsGridBarrier(TritonGpuTarget target) {
  return target != TritonGpuTarget::CPU;
}

}  // namespace graph
}  // namespace sd

#endif  // HAVE_TRITON
