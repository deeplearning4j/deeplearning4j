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

#ifndef LIBND4J_GRAPH_MLIRCONTEXTSETUP_H
#define LIBND4J_GRAPH_MLIRCONTEXTSETUP_H

// The ONE MLIR context/registry setup every libnd4j MLIRContext is created
// over: Triton GPU and CPU (TritonIRBuilder::createMlirContext, the
// TritonCpuTarget readiness probe), CPU-MLIR (MLIREngine and the
// CpuKernelExprLane probe context), and Vulkan (the VulkanOpLowerings and
// VulkanPipelineCache contexts and the Vulkan probe context). The
// KernelLaneCoverage probe sweep reaches MLIR only through those lane probe
// contexts.
//
// Why it exists: upstream MLIR dialects only PROMISE several interfaces; the
// implementations live in separate libraries and must be attached to the
// context's DialectRegistry. Querying a promised-but-unregistered interface is
// a fatal LLVM error that aborts the process ("checking for an interface ...
// that was promised by dialect '<d>' but never implemented"). The inliner is
// the sharpest case: mlir::createInlinerPass() builds a
// DialectInterfaceCollection<DialectInlinerInterface> over EVERY dialect
// loaded in the context, and a PassManager loads every pass's dependent
// dialects before its first pass runs. The Triton-CPU pipeline
// (TritonCpuTarget::compile) runs its inliner first and its *-to-LLVM
// conversions later in ONE PassManager, so the llvm dialect was already loaded
// when the inliner queried it. Every CPU JVM that asked isTritonAvailable()
// aborted inside TritonCpuGraphBackend's self-check this way. The GPU Triton
// path had papered over the same promise with a phase-4-only registration in
// TritonTargetDispatch.cpp.
//
// The registrations below cover every promise the dialects these contexts
// load make for:
//   - DialectInlinerInterface: llvm (LLVM::registerInlinerInterface) and func
//     (func::registerInlinerExtension). arith/math/scf/cf/vector/memref/
//     tensor/ub/index/gpu implement it in their own dialect libraries.
//   - ConvertToLLVMPatternInterface: arith, cf, func, index, math, memref, ub,
//     vector, gpu, nvvm.
//   - The bufferization family: BufferizableOpInterface,
//     AllocationOpInterface, SubsetOpInterface/SubsetInsertionOpInterface and
//     ValueBoundsOpInterface for arith/cf/func/linalg/memref/scf/tensor/
//     vector/affine. These were previously registered by MLIREngine alone.
// A context created through newSharedMlirContext() can therefore load any of
// those dialects and run any upstream pass over them. A backend-specific
// external model (Triton-CPU's ScalarizeInterface models, CPU-MLIR's AMX
// conversion interface) is appended by its own owner on top of this set.
//
// Every non-MinGW consumer links the managed package's monolithic libMLIR
// shared library, which exports every function called here. The static MinGW
// Vulkan package (FindMLIR.cmake: SD_MLIR_STATIC_SPIRV_GRAPH) embeds only the
// MLIR-to-SPIR-V component graph, which loads no llvm dialect, runs no
// inliner and no bufferization. There the shared set is empty, so that link
// graph is not widened with libraries it never uses.
//
// Header-only: every translation unit that includes this already compiles
// against MLIR, so no separate source needs build admission in every MLIR
// configuration. The body is identical in every TU of one binary, because
// SD_MLIR_STATIC_SPIRV_GRAPH is a per-build definition.

#include <mlir/IR/DialectRegistry.h>
#include <mlir/IR/MLIRContext.h>

#if !defined(SD_MLIR_STATIC_SPIRV_GRAPH)
#include <mlir/Conversion/ArithToLLVM/ArithToLLVM.h>
#include <mlir/Conversion/ControlFlowToLLVM/ControlFlowToLLVM.h>
#include <mlir/Conversion/FuncToLLVM/ConvertFuncToLLVM.h>
#include <mlir/Conversion/GPUCommon/GPUToLLVM.h>
#include <mlir/Conversion/IndexToLLVM/IndexToLLVM.h>
#include <mlir/Conversion/MathToLLVM/MathToLLVM.h>
#include <mlir/Conversion/MemRefToLLVM/MemRefToLLVM.h>
#include <mlir/Conversion/NVVMToLLVM/NVVMToLLVM.h>
#include <mlir/Conversion/UBToLLVM/UBToLLVM.h>
#include <mlir/Conversion/VectorToLLVM/ConvertVectorToLLVM.h>
#include <mlir/Dialect/Affine/IR/ValueBoundsOpInterfaceImpl.h>
#include <mlir/Dialect/Arith/IR/ValueBoundsOpInterfaceImpl.h>
#include <mlir/Dialect/Arith/Transforms/BufferizableOpInterfaceImpl.h>
#include <mlir/Dialect/Bufferization/Transforms/FuncBufferizableOpInterfaceImpl.h>
#include <mlir/Dialect/ControlFlow/Transforms/BufferizableOpInterfaceImpl.h>
#include <mlir/Dialect/Func/Extensions/InlinerExtension.h>
#include <mlir/Dialect/LLVMIR/Transforms/InlinerInterfaceImpl.h>
#include <mlir/Dialect/Linalg/IR/ValueBoundsOpInterfaceImpl.h>
#include <mlir/Dialect/Linalg/Transforms/BufferizableOpInterfaceImpl.h>
#include <mlir/Dialect/Linalg/Transforms/SubsetInsertionOpInterfaceImpl.h>
#include <mlir/Dialect/MemRef/IR/ValueBoundsOpInterfaceImpl.h>
#include <mlir/Dialect/MemRef/Transforms/AllocationOpInterfaceImpl.h>
#include <mlir/Dialect/SCF/IR/ValueBoundsOpInterfaceImpl.h>
#include <mlir/Dialect/SCF/Transforms/BufferizableOpInterfaceImpl.h>
#include <mlir/Dialect/Tensor/IR/ValueBoundsOpInterfaceImpl.h>
#include <mlir/Dialect/Tensor/Transforms/BufferizableOpInterfaceImpl.h>
#include <mlir/Dialect/Tensor/Transforms/SubsetInsertionOpInterfaceImpl.h>
#include <mlir/Dialect/Vector/IR/ValueBoundsOpInterfaceImpl.h>
#include <mlir/Dialect/Vector/Transforms/BufferizableOpInterfaceImpl.h>
#include <mlir/Dialect/Vector/Transforms/SubsetOpInterfaceImpl.h>
#endif

namespace sd {
namespace graph {

// Adds every shared dialect extension to `registry`. Dialects themselves are
// NOT inserted: each context loads exactly the dialects its own pipeline uses.
// A registered extension applies when (and if) its dialect is loaded.
inline void registerSharedMlirExtensions(mlir::DialectRegistry& registry) {
#if !defined(SD_MLIR_STATIC_SPIRV_GRAPH)
  // DialectInlinerInterface.
  mlir::LLVM::registerInlinerInterface(registry);
  mlir::func::registerInlinerExtension(registry);

  // ConvertToLLVMPatternInterface.
  mlir::arith::registerConvertArithToLLVMInterface(registry);
  mlir::cf::registerConvertControlFlowToLLVMInterface(registry);
  mlir::registerConvertFuncToLLVMInterface(registry);
  mlir::index::registerConvertIndexToLLVMInterface(registry);
  mlir::registerConvertMathToLLVMInterface(registry);
  mlir::registerConvertMemRefToLLVMInterface(registry);
  mlir::ub::registerConvertUBToLLVMInterface(registry);
  mlir::vector::registerConvertVectorToLLVMInterface(registry);
  mlir::gpu::registerConvertGpuToLLVMInterface(registry);
  mlir::registerConvertNVVMToLLVMInterface(registry);

  // BufferizableOpInterface (one-shot bufferization).
  mlir::arith::registerBufferizableOpInterfaceExternalModels(registry);
  mlir::bufferization::func_ext::registerBufferizableOpInterfaceExternalModels(registry);
  mlir::cf::registerBufferizableOpInterfaceExternalModels(registry);
  mlir::linalg::registerBufferizableOpInterfaceExternalModels(registry);
  mlir::scf::registerBufferizableOpInterfaceExternalModels(registry);
  mlir::tensor::registerBufferizableOpInterfaceExternalModels(registry);
  mlir::vector::registerBufferizableOpInterfaceExternalModels(registry);

  // AllocationOpInterface (buffers materialized by bufferization).
  mlir::memref::registerAllocationOpInterfaceExternalModels(registry);

  // SubsetOpInterface / SubsetInsertionOpInterface (one-shot analysis of
  // insert/extract slices).
  mlir::linalg::registerSubsetOpInterfaceExternalModels(registry);
  mlir::tensor::registerSubsetOpInterfaceExternalModels(registry);
  mlir::vector::registerSubsetOpInterfaceExternalModels(registry);

  // ValueBoundsOpInterface (bufferization/canonicalization bound queries).
  mlir::affine::registerValueBoundsOpInterfaceExternalModels(registry);
  mlir::arith::registerValueBoundsOpInterfaceExternalModels(registry);
  mlir::linalg::registerValueBoundsOpInterfaceExternalModels(registry);
  mlir::memref::registerValueBoundsOpInterfaceExternalModels(registry);
  mlir::scf::registerValueBoundsOpInterfaceExternalModels(registry);
  mlir::tensor::registerValueBoundsOpInterfaceExternalModels(registry);
  mlir::vector::registerValueBoundsOpInterfaceExternalModels(registry);
#else
  (void)registry;
#endif
}

// Attaches the shared extensions to an existing context (one created by a
// caller outside libnd4j's own constructors, e.g. a pass's own getContext()).
// Contexts libnd4j creates are created over the registry instead (below).
inline void attachSharedMlirExtensions(mlir::MLIRContext& context) {
  mlir::DialectRegistry registry;
  registerSharedMlirExtensions(registry);
  context.appendDialectRegistry(registry);
}

// A new context over the shared registry. Threading::DISABLED is the libnd4j
// default: every context is driven by one compile worker at a time, and
// per-context MLIR thread pools race on MLIR's lazily populated op hook tables
// (TritonIRBuilder::createMlirContext's own comment has the crash signature).
inline mlir::MLIRContext* newSharedMlirContext(
    mlir::MLIRContext::Threading threading = mlir::MLIRContext::Threading::DISABLED) {
  mlir::DialectRegistry registry;
  registerSharedMlirExtensions(registry);
  return new mlir::MLIRContext(registry, threading);
}

}  // namespace graph
}  // namespace sd

#endif  // LIBND4J_GRAPH_MLIRCONTEXTSETUP_H
