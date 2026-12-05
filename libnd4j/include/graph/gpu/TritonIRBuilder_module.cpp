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

//
// TritonIRBuilder -- the MLIR context every Triton kernel module is built in.
// The modules themselves are opened, filled and closed by the Triton lane's
// section-5 interface (TritonKernelExprLane.cpp: beginKernel / bindSlot /
// loadTensor / storeTensor / endKernel), driven by the central dispatcher
// (kernelspec/RowDispatch.h). Nothing here knows an op, a category or a
// program.
//

#include <config.h>

#if HAVE_TRITON

#include <graph/gpu/TritonIRBuilder.h>
#include <graph/MlirContextSetup.h>

#include <mutex>

#include <mlir/IR/MLIRContext.h>
#include <triton/Dialect/Triton/IR/Dialect.h>
#include <mlir/Dialect/Arith/IR/Arith.h>
#include <mlir/Dialect/ControlFlow/IR/ControlFlow.h>
#include <mlir/Dialect/GPU/IR/GPUDialect.h>
#include <mlir/Dialect/Math/IR/Math.h>
#include <mlir/Dialect/SCF/IR/SCF.h>
#include <mlir/Dialect/UB/IR/UBOps.h>

namespace sd {
namespace graph {

// MLIR's global DialectRegistry is NOT thread-safe for concurrent context
// creation + loadDialect calls from parallel compilation workers. Serialize
// all MLIRContext creation behind a single mutex.
static std::mutex& getMlirContextMutex() {
  static std::mutex mtx;
  return mtx;
}

mlir::MLIRContext* TritonIRBuilder::createMlirContext() {
  std::lock_guard<std::mutex> lock(getMlirContextMutex());
  // Threading::DISABLED is required here. Many kernels are compiled in
  // parallel, each in its own MLIRContext. With the default
  // Threading::ENABLED every context spawns its own thread pool and those
  // pools share MLIR's lazily populated op-verifier hook tables; concurrent
  // population across contexts races and can leave a context's hook table
  // half-initialised ("'tt.func' op symbol's parent must have the
  // SymbolTable trait"). The parallelism needed is at the kernel level (the
  // compile worker pool), not inside MLIR.
  // The context carries the ONE shared libnd4j dialect-extension registry
  // (graph/MlirContextSetup.h), so every interface a later pipeline phase
  // queries (the llvm inliner interface, the *-to-LLVM conversion interfaces)
  // is implemented before its dialect loads.
  auto* ctx = newSharedMlirContext(mlir::MLIRContext::Threading::DISABLED);
  // TritonDialect's dependent dialects (arith, math, scf, cf, ub), loaded
  // explicitly so the context is complete before mlir::verify() runs, and
  // the gpu dialect for the row-scope gpu.barrier a leader region publishes
  // its stores with (the same op Triton's own tl.debug_barrier emits).
  ctx->loadDialect<mlir::triton::TritonDialect>();
  ctx->loadDialect<mlir::arith::ArithDialect>();
  ctx->loadDialect<mlir::cf::ControlFlowDialect>();
  ctx->loadDialect<mlir::gpu::GPUDialect>();
  ctx->loadDialect<mlir::math::MathDialect>();
  ctx->loadDialect<mlir::scf::SCFDialect>();
  ctx->loadDialect<mlir::ub::UBDialect>();
  return ctx;
}

}  // namespace graph
}  // namespace sd

#endif  // HAVE_TRITON
