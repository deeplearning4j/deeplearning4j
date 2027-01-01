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

#ifndef LIBND4J_CPU_IR_BUILDER_H
#define LIBND4J_CPU_IR_BUILDER_H

#include <config.h>

#if HAVE_MLIR

#include <array/NDArray.h>
#include <graph/GraphBackend.h>
#include <graph/GraphBackendCommon.h>
#include <graph/NativeDynamicShapePlan.h>
#include <graph/SegmentAnalysisTypes.h>
#include <graph/kernelspec/DeviceProfile.h>
#include <graph/kernelspec/RowDispatch.h>
#include <mlir/runtime/MLIREngine.h>
#include <system/common.h>

#include <cstdint>
#include <functional>
#include <string>
#include <unordered_set>
#include <vector>

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/OwningOpRef.h"

namespace sd {
namespace graph {

// ── fused_kernel buffer elements ─────────────────────────────────────────
//
// The element width in bits a fused_kernel memref argument holds `dtype` in
// (its own native storage layout); 0 when no CPU-MLIR buffer binds the dtype.
// BOOL is one byte (i8, 0/1): the lane widens / narrows i8 <-> i1 itself.
unsigned cpuFusedKernelElementBits(DataType dtype);

// The MLIR element type of that buffer: f16 / bf16 / f32 / f64, or the
// signless integer of cpuFusedKernelElementBits; null when none binds it.
mlir::Type cpuFusedKernelElementType(mlir::MLIRContext* context, DataType dtype);

// ── Parallel runtime dispatch (sd_mlir_parallel_for) ────────────────────
//
// Outlining primitives shared by the lane's kernel rows and its chunked
// passes (CpuKernelExprLane.cpp). An outlined function cannot close over its
// caller's SSA values, so every buffer it touches crosses as a raw base
// pointer packed into an on-stack table (the runtime's opaque `ctx`).
mlir::ModuleOp cpuEnclosingModule(mlir::OpBuilder& builder);
std::string cpuUniqueCpuMlirBodyName(mlir::ModuleOp module, const char* prefix);
mlir::func::FuncOp declareCpuMlirRuntimeFn(mlir::OpBuilder& builder, mlir::ModuleOp module, mlir::Location loc,
                                           const char* name, mlir::FunctionType type);
mlir::Value cpuMlirRawBasePointer(mlir::OpBuilder& builder, mlir::Location loc, mlir::Value memref);
mlir::Value cpuMlirRawBasePointer(mlir::OpBuilder& builder, mlir::Location loc, mlir::Value memref,
                                  unsigned ptrBitWidth);
mlir::Value cpuMlirPackPointerTable(mlir::OpBuilder& builder, mlir::Location loc,
                                    const std::vector<mlir::Value>& rawPointers);
mlir::Value cpuMlirPackPointerTable(mlir::OpBuilder& builder, mlir::Location loc,
                                    const std::vector<mlir::Value>& rawPointers, unsigned ptrBitWidth);
mlir::Value cpuMlirUnpackPointerTable(mlir::OpBuilder& builder, mlir::Location loc, mlir::Value ctxI64, int argIdx);
mlir::Value cpuMlirUnpackPointerTable(mlir::OpBuilder& builder, mlir::Location loc, mlir::Value ctxInt, int argIdx,
                                      unsigned ptrBitWidth);
mlir::Value cpuMlirRawLoad(mlir::OpBuilder& builder, mlir::Location loc, mlir::Value basePtr, mlir::Value indexValue,
                           mlir::Type elementType);
mlir::Value cpuMlirRawLoad(mlir::OpBuilder& builder, mlir::Location loc, mlir::Value basePtr, mlir::Value indexValue,
                           mlir::Type elementType, unsigned ptrBitWidth);
void cpuMlirRawStore(mlir::OpBuilder& builder, mlir::Location loc, mlir::Value basePtr, mlir::Value indexValue,
                     mlir::Value value, mlir::Type elementType);
void cpuMlirRawStore(mlir::OpBuilder& builder, mlir::Location loc, mlir::Value basePtr, mlir::Value indexValue,
                     mlir::Value value, mlir::Type elementType, unsigned ptrBitWidth);

// An open `[start, stop)` loop (beginCpuMlirParallelFor). Inside it the
// builder emits one iteration: `inductionVar` is the iteration index,
// `threadId` the worker's id, `pointers[i]` the counterpart of the caller's
// rawPointers[i] valid inside the loop.
struct CpuMlirParallelFor {
  bool outlined = false;
  mlir::Operation* loop = nullptr;
  mlir::Value inductionVar;
  mlir::Value threadId;
  std::vector<mlir::Value> pointers;
  // The outlined form only: where the runtime call goes, and its operands.
  mlir::OpBuilder::InsertPoint callSite;
  std::string bodyName;
  mlir::Value context;
  mlir::Value start;
  mlir::Value stop;
  int64_t numThreads = 0;
};

// Opens the loop and leaves the builder inside its body. With
// `parallelRuntimeAvailable` the body is outlined into a private
// `func.func @name(threadId, from, to, ctx : i64)` that
// endCpuMlirParallelFor dispatches across samediff::Threads through
// sd_mlir_parallel_for (`numThreads` 0: the Environment default; a positive
// value bakes in a resolved count); without it (a consumer that cannot
// resolve the runtime symbol, e.g. the Hexagon AOT lane) it is a plain inline
// `scf.for` and `pointers` are `rawPointers` themselves.
CpuMlirParallelFor beginCpuMlirParallelFor(mlir::OpBuilder& builder, mlir::ModuleOp module, mlir::Location loc,
                                           const std::string& name, const std::vector<mlir::Value>& rawPointers,
                                           mlir::Value startIdx, mlir::Value stopIdx, int64_t numThreads,
                                           bool parallelRuntimeAvailable);

// Closes the loop beginCpuMlirParallelFor opened, emits the runtime call for
// an outlined body, and leaves the builder right after the loop.
void endCpuMlirParallelFor(mlir::OpBuilder& builder, mlir::Location loc, const CpuMlirParallelFor& region);

// begin, `emitBody(builder, loc, inductionVar, threadId, pointers)`, end.
void emitCpuMlirParallelFor(
    mlir::OpBuilder& builder, mlir::ModuleOp module, mlir::Location loc, const std::string& name,
    const std::vector<mlir::Value>& rawPointers, mlir::Value startIdx, mlir::Value stopIdx, int64_t numThreads,
    bool parallelRuntimeAvailable,
    const std::function<void(mlir::OpBuilder&, mlir::Location, mlir::Value, mlir::Value,
                             const std::vector<mlir::Value>&)>& emitBody);

/**
 * The CPU-MLIR module builder: the fused_kernel ABI (FusedKernelAbi /
 * buildArgMappings) around the central dispatcher's emission
 * (kernelspec/RowDispatch.h) on the CPU-MLIR lane tables
 * (CpuKernelExprLane.h). It decides no program: admission is
 * kernelLaneSlotRejection / kernelLaneSegmentRejection, emission
 * emitDispatchRange.
 */
// Retained production dispatch shared by emission, live argument binding and
// typed artifact evidence. Runtime entries retain their central content index.
struct CpuSegmentDispatch {
  // A runtime operand's ABI slot: the range member and operand it carries
  // (DispatchKernel::runtimeStateSources) and the kernel operand id the
  // emitted kernel reads it by (range-wide, planDispatchRange).
  // `type` is the kernel operand's (the memref buildModule declares). A range's
  // one SHAPE_TABLE (ADR-0194 R1, rangeShapeTable) names no member: its bytes
  // are rangeShapeTableBytes over every member and `rangeKernel`.
  struct RuntimeOperand {
    size_t member = 0, state = 0;
    LongType id = 0;
    DataType type = DataType::UNKNOWN;
    bool rangeShapeTable = false;
  };
  std::string rejection;
  int startSlot = 0, endSlot = -1;
  std::vector<kernelspec::RowDispatch> members;
  std::vector<LongType> segmentOutputs;
  std::vector<ArgMapping> mappings;
  std::vector<RuntimeOperand> runtimeOperands;
  // The range kernel (planDispatchRange), held when a runtime operand is its
  // SHAPE_TABLE: rangeShapeTableBytes reads its operands, layout and member
  // argument spans.
  kernelspec::DispatchKernel rangeKernel;
};

class CpuIRBuilder {
 public:
  CpuIRBuilder() = default;
  ~CpuIRBuilder() = default;

  static CpuSegmentDispatch prepareSegment(
      const kernelspec::DeviceProfile& device, NativeSlot* slots, int startSlot, int endSlot,
      int totalSlots, NDArray** externalInputs, int numExternalInputs, NDArray** outputSlots,
      int totalOutputSlots, const int* requestedOutputSlotIndices = nullptr,
      int numRequestedOutputs = 0);

  mlir::OwningOpRef<mlir::ModuleOp> buildModule(
      mlir::MLIRContext* context, const CpuSegmentDispatch& segment, NDArray** externalInputs,
      int numExternalInputs, NDArray** outputSlots, int totalOutputSlots,
      bool parallelRuntimeAvailable, std::string& failure);

  // The host CPU this lane compiles for: engine kEngineCpuMlir, ordinal 0,
  // the host's architecture, CPU name and vector ISA (AVX2 / AVX-512 / NEON /
  // SVE) in deviceId, and native FP16 / BF16 arithmetic from the host
  // features. MlirCpuGraphBackend registers it once at init.
  static const kernelspec::DeviceProfile& hostDeviceProfile();

  // The central per-slot admission on the CPU-MLIR lane for `device`.
  static bool isMlirMappable(const kernelspec::DeviceProfile& device, const GraphBackendRequest& request,
                             NativeSlot* slots, int slotIndex);
  // Why isMlirMappable declines the slot; empty when it maps.
  static std::string mlirMappingRejection(const kernelspec::DeviceProfile& device,
                                          const GraphBackendRequest& request, NativeSlot* slots, int slotIndex);
  // The central range admission ([start, end] inclusive, as one kernel).
  static std::string segmentRejection(const kernelspec::DeviceProfile& device, const GraphBackendRequest& request,
                                      NativeSlot* slots, int startSlot, int endSlot, int totalSlots);

  // NDArray-to-MLIR cast composition shared by the NARROW statement.
  static mlir::Value castStorage(mlir::OpBuilder& builder, mlir::Location loc, mlir::Value value,
                                 DataType sourceType, DataType destType, mlir::MLIRContext* context);

  /**
   * Admission over the live arrays of [startSlot, endSlot]: every slot's
   * central dispatch (dispatchSlot on `device`), the range plan, every kernel
   * argument bound to a fused_kernel buffer, and the lane's
   * admitDispatchRange. canCompile / failureReason / the argument counts are
   * set. `device` is the registered profile of the device the plan placed the
   * range on (GraphBackend::slotDeviceProfile); there is no device-less form.
   */
  static SegmentAnalysis analyzeSegment(const kernelspec::DeviceProfile& device, NativeSlot* slots, int startSlot,
                                        int endSlot, int totalSlots, NDArray** externalInputs,
                                        int numExternalInputs, NDArray** outputSlots, int totalOutputSlots,
                                        const int* requestedOutputSlotIndices = nullptr, int numRequestedOutputs = 0);

  /**
   * The `fused_kernel(memref<?xT>..., index n_elements)` module for the
   * admitted range: one memref per buildArgMappings entry, in its order, and
   * the dispatcher's kernels emitted through the lane. Null with `failure`
   * set when the admission re-check (on the same `device` analyzeSegment
   * admitted against) declines.
   */
  mlir::OwningOpRef<mlir::ModuleOp> buildModule(mlir::MLIRContext* context, const kernelspec::DeviceProfile& device,
                                                NativeSlot* slots, int startSlot, int endSlot, int totalSlots,
                                                NDArray** externalInputs, int numExternalInputs,
                                                NDArray** outputSlots, int totalOutputSlots,
                                                bool parallelRuntimeAvailable, std::string& failure,
                                                const int* requestedOutputSlotIndices = nullptr,
                                                int numRequestedOutputs = 0);

  // Consumer-visible/terminal outputs for legacy callbacks. analyzeSegment
  // and buildModule use cpuKernelExternallyVisibleOutputs with the explicit
  // requested IDs, so the module and its argument mappings share one boundary.
  static std::unordered_set<int> computeExternallyVisibleOutputs(NativeSlot* slots, int startSlot, int endSlot,
                                                                 int totalSlots, NDArray** externalInputs,
                                                                 int numExternalInputs, NDArray** outputSlots,
                                                                 int totalOutputSlots);
};

}  // namespace graph
}  // namespace sd

#endif  // HAVE_MLIR

#endif  // LIBND4J_CPU_IR_BUILDER_H
