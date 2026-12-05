/* ******************************************************************************
 *
 * This program and the accompanying materials are made available under the
 * terms of the Apache License, Version 2.0 which is available at
 * https://www.apache.org/licenses/LICENSE-2.0.
 *
 * See the NOTICE file distributed with this work for additional
 * information regarding copyright ownership.
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
 * WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
 * License for the specific language governing permissions and limitations
 * under the License.
 *
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/

//
// TritonCpuTarget: the CPU analog of TritonTargetDispatch's GPU ISA pipeline.
//
// The shared KernelSpec Triton emitter (TritonKernelExprLane.cpp /
// TritonIRBuilder_internal.h) builds one TTIR module per kernel/stage,
// identically for every TritonGpuTarget (NVIDIA/AMD/INTEL/CPU -- see
// TritonTargetDispatch.h and TritonTargetTraits.h). On GPU targets, that
// module is handed to TritonTargetDispatch::compile(), which drives
// TTIR -> TTGIR -> NVVM/AMDGPU/SPIRV -> ISA and loads it through a device
// driver (cuModuleLoadDataEx / hipModuleLoadData / zeModuleCreate).
//
// On CPU, there is no device driver: the "load" step is a JIT. This class
// drives the pinned triton-cpu pass pipeline (TTIR -> TTCIR -> TTTCIR ->
// LLIR, extracted from the TRITON_CPU_COMMIT pin's own
// third_party/cpu/backend/compiler.py -- see TritonCpuTarget.cpp's file
// comment for the exact pass list and provenance) and then JITs the
// resulting `llvm`-dialect module through the already-exported
// sd::mlir_runtime::createStrictFusionEngine, exactly as MLIREngine's own
// CPU/ARM pipeline does for non-Triton kernels.
//
// This file is target-neutral C++ (no CUDA/HIP/Level-Zero driver calls), so
// MainBuildFlow.cmake keeps it in non-CUDA builds whenever HAVE_TRITON_CPU
// is ON (see its "CPU-eligible Triton sources" allowlist).

#ifndef LIBND4J_GRAPH_GPU_TRITONCPUTARGET_H
#define LIBND4J_GRAPH_GPU_TRITONCPUTARGET_H

#include <config.h>

#if HAVE_TRITON && HAVE_TRITON_CPU

#include <cstdint>
#include <memory>
#include <string>

namespace mlir {
class ModuleOp;
class ExecutionEngine;
}  // namespace mlir

namespace sd {
namespace graph {

// A JIT-compiled Triton-CPU kernel, directly callable with the ABI
// triton-cpu's own createFuncOpToLLVMPass/createGetProgramIdOpToLLVMPass
// pair produce (extracted from the pinned commit's
// third_party/cpu/backend/driver.py -- see TritonCpuTarget.cpp):
//
//   void kernel(void* argumentTable, int64_t elementCount,
//               uint32_t pidX, uint32_t pidY, uint32_t pidZ,
//               uint32_t gridX, uint32_t gridY, uint32_t gridZ);
//
// `argumentTable` is the same packed i64-pointer-table this project's
// shared Triton emitter already produces for the GPU targets
// (TritonExprLane::argumentTable, bound from tt.func's first argument --
// see TritonKernelExprLane.cpp's beginKernel()). `elementCount` is the
// emitter's second tt.func argument; the emitted kernel body never reads it
// (row counts are baked in as IR constants per-stage), so callers may pass
// 0. The six trailing uint32_t words are triton-cpu's own program-id/grid
// convention, read back inside the kernel by its lowering of
// tt.get_program_id.
class TritonCpuKernel {
 public:
  using FnPtr = void (*)(void* argumentTable, int64_t elementCount, uint32_t pidX, uint32_t pidY,
                         uint32_t pidZ, uint32_t gridX, uint32_t gridY, uint32_t gridZ);

  TritonCpuKernel() = default;
  TritonCpuKernel(std::shared_ptr<void> owner, FnPtr fn)
      : owner_(std::move(owner)), fn_(fn) {}

  bool isValid() const { return fn_ != nullptr; }
  FnPtr function() const { return fn_; }

 private:
  // Keeps the JIT'd code (ExecutionEngine or Orc LLJIT loaded from JitArtifactDiskCache)
  // alive for as long as any TritonCpuKernel referencing it exists.
  std::shared_ptr<void> owner_;
  FnPtr fn_ = nullptr;
};

class TritonCpuTarget {
 public:
  // Compiles one TTIR module (one Triton kernel/stage, built by the shared
  // emitter exactly as for GPU targets) down through triton-cpu's pinned
  // pass pipeline and JITs it. `entryPoint` is the kernel's public symbol
  // name (TritonExprLane::kernelName). `module` is consumed: ownership of
  // the underlying MLIRContext/module stays with the caller (TritonIRBuilder
  // keeps the context alive for the compile call's duration; the returned
  // TritonCpuKernel does not reference the TTIR module after this returns,
  // only the JIT'd machine code).
  //
  // Returns an invalid kernel (isValid() == false) on any pass-pipeline or
  // JIT failure -- admission == build: a kernel that fails to compile here
  // must be declined by the caller's admission check, never silently
  // skipped or routed to a fallback.
  static TritonCpuKernel compile(mlir::ModuleOp module, const std::string& entryPoint);

  // True once this process has successfully run the triton-cpu dialect
  // registration + pass-pipeline self-check at least once. Cheap repeat
  // calls after the first just return the cached result. Used by
  // TritonCpuGraphBackend to gate CPU device-profile registration on an
  // actually-working pipeline, never on HAVE_TRITON_CPU alone.
  static bool isReady();

  // The host-CPU feature decisions compile() bakes into every kernel, made
  // exactly as the pinned compiler.py make_tttcir makes them from
  // llvm.get_cpu_tripple()/get_cpu_features() (llvm::sys::getProcessTriple /
  // getHostCPUFeatures): dot -> FMA lowering only with avx512f; bf16 promote
  // only on x86_64 without avx512bf16. bf16 conversions are never
  // compiler.py's truncating decomposition: the shared bf16 software lowering
  // (mlir/passes/BFloat16Storage.h) expands them on every host.
  struct PipelineFeatures {
    std::string arch;
    bool convertDotToFma = false;
    bool promoteBf16ToFp32 = false;
    // Every bit above, one string: part of the Triton CPU device profile's
    // identity, so an artifact compiled under one feature set is never
    // reused for another host.
    std::string identity;
  };
  static const PipelineFeatures& pipelineFeatures();
};

}  // namespace graph
}  // namespace sd

#endif  // HAVE_TRITON && HAVE_TRITON_CPU
#endif  // LIBND4J_GRAPH_GPU_TRITONCPUTARGET_H
