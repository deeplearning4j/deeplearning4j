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

// The Triton TTIR -> target binary lowering (TTIR -> TTGIR -> LLVM dialect -> LLVM IR -> PTX/AMDGCN/SPIR-V) as its
// own translation unit, TritonLowering.cpp (ADR-0191). It is the root of the "triton" lowering ABI
// (cmake/TritonLoweringSources.cmake): everything the kernel disk cache key does not hash and that can still change a
// binary is in its include closure, and nothing else is. It reads no runtime configuration and talks to no driver:
// TritonTargetDispatch::compile resolves the device target and the configuration into TritonLoweringOptions and calls
// tritonLowerToBinary, so editing the configuration, the DSP or the module-loading code never moves the ABI.

#ifndef LIBND4J_TRITON_LOWERING_H
#define LIBND4J_TRITON_LOWERING_H

#include <config.h>

#include <graph/gpu/TritonTargetDispatch.h>

#if HAVE_TRITON

#include <string>

namespace sd {
namespace graph {

// Everything the lowering reads besides the module. The fields marked "keyed" decide the emitted binary for a given
// TTIR text, so TritonGraphBackend::computeDiskCacheHash mixes the same values; the others only steer diagnostics or
// locate an input whose content the toolchain identity of the lowering ABI pins.
struct TritonLoweringOptions {
  // The device target (TritonTargetDispatch::detectTarget). UNKNOWN fails the lowering.
  TritonGpuTarget target = TritonGpuTarget::UNKNOWN;
  // Keyed: the current device's architecture (TritonTargetDispatch::getTargetArch), unless archOverride is set.
  std::string deviceArch;
  // The first detected device's architecture: the NVIDIA compute capability falls back to it when deviceArch carries
  // no digits.
  std::string detectedArch;
  // Keyed: Environment::tritonOverrideArch(), "" when unset.
  std::string archOverride;
  // Keyed: the launch geometry the kernel is compiled for.
  int numWarps = 4;
  int numStages = 3;
  // Keyed: Environment::tritonNumCTAs() and tritonMaxNreg(); clamped to >= 1 and >= 0 by the lowering.
  int numCTAs = 1;
  int maxNreg = 0;
  // Keyed: TritonTargetDispatch::contractsKernelFloatArithmetic(), whether float arithmetic may contract into FMAs.
  bool contractFloatArithmetic = false;
  // Keyed (TritonTargetTraits::loweringDeviceKey): the Intel device's measured facts
  // (TritonTargetDispatch::intelDeviceFacts), the fork's annotate_module options and validate_options limits. Read
  // for TritonGpuTarget::INTEL only, where unmeasured facts fail the lowering.
  TritonIntelDeviceFacts intelFacts;
  // Diagnostics: Environment::tritonVerbose().
  bool verbose = false;
  // Diagnostics: Environment::tritonDumpDir(), where the optimized TTGIR is kept; "" keeps nothing.
  std::string dumpDir;
  // Diagnostics: tritonDiagnosticDir() (graph/TritonDiskCacheLayout.h), where failure dumps go.
  std::string diagnosticDir;
  // Environment::cudaToolkitPath(), searched first for libdevice.10.bc.
  std::string cudaToolkitPath;
  // The runtime's sticky device-error reset (dspClearLastCudaError, graph/DspDeviceDispatch.h), run where a phase
  // fails (assertion recovery, a failed pass pipeline, a missing backend lowering, verification, LLVM IR
  // translation) so later runtime calls do not report a stale error. The lowering calls no device API itself; the
  // caller owns this hygiene and lends it here, which keeps the runtime out of the lowering's include closure.
  // nullptr resets nothing.
  int (*clearStickyDeviceError)() = nullptr;
};

// Lower a Triton MLIR module (opaque mlir::ModuleOp*) to a target binary; {nullptr, 0} on failure, with the cause in
// the DSP_DIAG COMPILE/JIT channel.
SD_LIB_HIDDEN TritonCompiledBinary tritonLowerToBinary(void* mlirModule, const TritonLoweringOptions& options);

// An AMD gcnArchName without its feature suffixes ("gfx90a:xnack-" -> "gfx90a").
SD_LIB_HIDDEN std::string tritonCanonicalAmdArch(const std::string& arch);

// `dir` created on demand, with a trailing separator ("" stays ""): the one place a Triton failure dump directory is
// materialized, so a missing directory cannot silently drop a dump.
SD_LIB_HIDDEN std::string tritonEnsureDiagnosticDir(const std::string& dir);

}  // namespace graph
}  // namespace sd

#endif  // HAVE_TRITON
#endif  // LIBND4J_TRITON_LOWERING_H
