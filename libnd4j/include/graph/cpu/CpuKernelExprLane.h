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

#ifndef LIBND4J_CPU_KERNEL_EXPR_LANE_H
#define LIBND4J_CPU_KERNEL_EXPR_LANE_H

#include <config.h>
#include <graph/cpu/CpuKernelExprMetadata.h>

#if HAVE_MLIR

#include <system/common.h>
#include <mlir/IR/Builders.h>
#include <mlir/IR/BuiltinOps.h>

#include <unordered_map>
#include <vector>

namespace sd {
namespace graph {

// The compiler consumer of CpuKernelExprMetadata.h's primitive declaration.
// CpuIRBuilder reaches the section-5 lane only through this emission entry.

// Where emitCpuDispatchRange emits: `builder` positioned inside fused_kernel's
// entry block, that block, the module, and the raw base pointer
// (cpuMlirRawBasePointer) of every fused_kernel buffer argument, keyed by the
// SlotOperand::id / ArgMapping::sourceIndex it binds. `parallelRuntimeAvailable`:
// sd_mlir_parallel_for resolves in the module's consumer.
struct CpuDispatchEmission {
  mlir::OpBuilder* builder = nullptr;
  mlir::LocationAttr loc;
  mlir::ModuleOp module;
  mlir::Block* entry = nullptr;
  std::unordered_map<LongType, mlir::Value> arguments;
  bool parallelRuntimeAvailable = false;
  // ADR-0144/G1: a data-dependent-extent (compaction) dispatch's KernelStages
  // scratch, as host-owned fused_kernel memref argument base pointers
  // (CpuIRBuilder::buildModule), in KernelStages::scratch index order. Empty
  // for every other segment, which keeps CpuExprLane::beginKernel's existing
  // memref.alloc-inside-the-function path for its own scratch.
  std::vector<mlir::Value> hostScratchPointers;
};

// Emits the admitted range into `emission`'s fused_kernel
// (kernelspec::emitDispatchRange over the lane's tables), then frees the
// scratch its stages allocated. An unadmitted range THROWs.
void emitCpuDispatchRange(const CpuDispatchEmission& emission, const std::vector<kernelspec::RowDispatch>& members,
                          const std::vector<LongType>& segmentOutputs);

// The compiler tables' own admission of the range (a builder-less CpuExprLane
// over cpuKernelLane()), checked against `metadataVerdict`, the answer of the
// compiler-free metadata tables production admission reads
// (admitCpuDispatchRange). Empty when both admit or both decline; otherwise
// the drift, naming both answers. dispatchCpuSegment fails closed on it, so
// every CPU-MLIR analysis in a compiler build checks the two table sets agree.
std::string cpuCompilerAdmissionDrift(const std::vector<kernelspec::RowDispatch>& members,
                                      const std::vector<LongType>& segmentOutputs,
                                      const std::string& metadataVerdict);

}  // namespace graph
}  // namespace sd

#endif  // HAVE_MLIR
#endif  // LIBND4J_CPU_KERNEL_EXPR_LANE_H
