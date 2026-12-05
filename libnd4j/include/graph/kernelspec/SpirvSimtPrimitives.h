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

#ifndef LIBND4J_KERNELSPEC_SPIRVSIMTPRIMITIVES_H
#define LIBND4J_KERNELSPEC_SPIRVSIMTPRIMITIVES_H

// The GPU/Arith/MemRef/SCF-dialect MLIR emission primitives common to every
// backend that lowers a KernelSpec stage through MLIR's GPU dialect on its
// way to SPIR-V -- Vulkan (Shader flavor) today, Level Zero (Kernel flavor)
// once its lane lands. Nothing here calls a Vulkan or Level Zero API: every
// member is a plain mlir::OpBuilder/arith/memref/gpu/scf construction, driven
// only by kernelspec::StageSchedule and the Reg/Idx concept
// kernelspec::SimtTokens.h documents as backend-neutral ("Vulkan compute
// shaders today; CUDA/PTX's block+shared-memory model is the same shape, so
// nvrtc-ptx-lane reuses this header instead of re-deriving the same
// reduction-tree race analysis" -- SimtTokens.h's own doc comment). This file
// is the GPU-workgroup-launch-level analog of that statement: Vulkan's
// VulkanSimtLane and a future Level Zero lane both derive from
// SpirvSimtPrimitives instead of each re-emitting the identical
// gpu.launch/memref.alloc/scf.if bodies.
//
// Moved verbatim out of VulkanOpLowerings.cpp's former VulkanSimtPrimitives
// (ADR-0141/0154 lane-sharing cleanup); see that file's VulkanSimtLane for
// the one Vulkan-specific thing layered on top (kernel-table dispatch) and
// RowKernelContext's own doc comment below for the launch geometry.
//
// Include only from translation units already compiled against MLIR
// (HAVE_MLIR), same contract as KernelExprMlirEmitter.h.

#include <graph/kernelspec/KernelExprMlirEmitter.h>
#include <graph/kernelspec/KernelLaneTables.h>
#include <graph/kernelspec/SimtTokens.h>
#include <graph/kernelspec/StageSchedule.h>

#include <mlir/Dialect/Arith/IR/Arith.h>
#include <mlir/Dialect/GPU/IR/GPUDialect.h>
#include <mlir/Dialect/MemRef/IR/MemRef.h>
#include <mlir/Dialect/SCF/IR/SCF.h>
#include <mlir/IR/Block.h>
#include <mlir/IR/Builders.h>
#include <mlir/IR/BuiltinAttributes.h>
#include <mlir/IR/BuiltinTypes.h>
#include <mlir/IR/Location.h>
#include <mlir/IR/Value.h>
#include <mlir/IR/ValueRange.h>

#include <llvm/Support/Casting.h>

#include <algorithm>
#include <functional>
#include <tuple>
#include <utility>
#include <vector>

namespace sd {
namespace kernelspec {

inline mlir::Value spirvIdxConst(mlir::OpBuilder& b, mlir::Location l, int64_t v) {
  return b.create<mlir::arith::ConstantIndexOp>(l, v);
}

/// The single GPU-dialect entry-point launch every stage kernel opens: the
/// SPIR-V-bound counterpart of a CUDA <<<grid, block>>> launch, shared by
/// every flavor the GPU dialect eventually lowers to SPIR-V. Block sizes
/// must be compile-time constants so kernel outlining records
/// gpu.known_block_size -- a SHADER-flavor attach-ABI pass turns that into
/// the SPIR-V LocalSize execution mode; a KERNEL-flavor one leaves the
/// workgroup size unset instead (Level Zero sets it per-launch with
/// zeKernelSetGroupSize). Inside the body, gpu.thread_id is the CUDA
/// threadIdx and gpu.block_id the blockIdx; workgroup memory (CUDA
/// __shared__) is added with spirvAddWorkgroupScratch and synchronized with
/// gpu.barrier (__syncthreads).
inline mlir::gpu::LaunchOp spirvCreateGpuLaunch(mlir::OpBuilder& builder, mlir::Location loc, mlir::Value gridX,
                                                int64_t blockX) {
  mlir::Value one = spirvIdxConst(builder, loc, 1);
  auto launch =
      mlir::gpu::LaunchOp::create(builder, loc, gridX, one, one, spirvIdxConst(builder, loc, blockX), one, one);
  launch.setFunctionAttr(mlir::FlatSymbolRefAttr::get(builder.getContext(), "main"));
  return launch;
}

/// CUDA `__shared__ T scratch[elements]`. Emit inside the launch body: a
/// memref.alloc in the GPU dialect's Workgroup memory space, which the
/// GPUToSPIRV memory-space map turns into a Workgroup-storage-class
/// spirv.GlobalVariable for either flavor (mapMemorySpaceToVulkanStorageClass
/// / mapMemorySpaceToOpenCLStorageClass both read this same numeric space).
/// gpu.launch workgroup attributions are deliberately not used: this MLIR's
/// GPUToSPIRV GPUFuncOp conversion asserts on them.
inline mlir::Value spirvAddWorkgroupScratch(mlir::OpBuilder& builder, mlir::Location loc, mlir::Type elementType,
                                            int64_t elements) {
  // The GPU dialect's Workgroup address space number (gpu::AddressSpace::
  // Workgroup); not a Vulkan- or OpenCL-specific choice -- both backends'
  // memory-space maps read this same numeric convention.
  constexpr int64_t kGpuWorkgroupMemorySpace = 3;
  auto type = mlir::MemRefType::get({elements}, elementType, mlir::MemRefLayoutAttrInterface{},
                                    builder.getI64IntegerAttr(kGpuWorkgroupMemorySpace));
  return builder.create<mlir::memref::AllocOp>(loc, type);
}

/// Per-invocation view of one stage kernel (kernelspec::stageSchedule). A
/// workgroup owns schedule.rowsPerGroup rows; each row is folded by
/// lanesPerRow consecutive invocations (its segment). A positions stage is
/// the lanesPerRow == 1 schedule: every invocation is one position.
struct RowKernelContext {
  StageSchedule schedule;
  mlir::Value threadId;  // gpu.thread_id x
  mlir::Value lane;      // threadId % lanesPerRow
  mlir::Value lanes;     // lanesPerRow as an index constant
  mlir::Value row;       // row owned by this invocation's segment
  mlir::Value rowValid;  // row < rows (rows past the end in the last group)
  mlir::Block* entry = nullptr;  // launch body; workgroup scratch goes here
};

/// CUDA `__shared__ T scratch[blockSize]` for a row kernel, hoisted to the
/// launch entry so a grid-stride loop reuses one allocation.
inline mlir::Value spirvRowScratch(mlir::OpBuilder& builder, mlir::Location loc, const RowKernelContext& ctx,
                                   mlir::Type elementType) {
  mlir::OpBuilder::InsertionGuard guard(builder);
  builder.setInsertionPointToStart(ctx.entry);
  return spirvAddWorkgroupScratch(builder, loc, elementType, ctx.schedule.blockSize);
}

// ─────────────────────────────────────────────────────────────────────────────
//  SpirvSimtPrimitives: kernelspec::SimtTokens.h's Primitives concept
//
//  HALVES (kernelspec::exchangeHalf) reproduces native CUDA's warp/block
//  halving-tree association over a row of a stage schedule's fixed
//  lanesPerRow == blockSize == stage.lanes invocations: every invocation of a
//  row keeps one distinct lane id for the whole fold, which is what
//  exchangeHalf's scratch addressing requires. Reg = Idx = mlir::Value.
//  scratchFor sizes one workgroup buffer of ctx.schedule.blockSize elements
//  per element type and returns it for every later exchange (SimtTokens.h's
//  scratchFor contract); every exchange brackets its use with barriers. A
//  boolean is held as i32: workgroup memory has no boolean storage. Every
//  stream element is read through the loader the dispatcher bound
//  (section 5 (h)), never a second load path.
// ─────────────────────────────────────────────────────────────────────────────

class SpirvSimtPrimitives {
 public:
  using Reg = mlir::Value;
  using Idx = mlir::Value;
  // The dispatcher's loader for one stream: the element at a flat position of
  // the stream's `order` linearization.
  using StreamLoad = std::function<SimtValue<mlir::Value>(mlir::Value, char)>;

  SpirvSimtPrimitives(mlir::OpBuilder& builder, mlir::Location loc) : builder_(&builder), loc_(loc) {}

  Idx laneId() const { return ctx_.lane; }
  // The stage's fixed lanes per row (stage.lanes; 1 for a positions stage):
  // RESHAPE/FILL size the SimtValue's width/phaseWidth/unit from it.
  int64_t orderLanes() const { return ctx_.schedule.lanesPerRow; }
  mlir::OpBuilder& builder() const { return *builder_; }
  mlir::Location loc() const { return loc_; }
  Idx constantIdx(int64_t v) const { return spirvIdxConst(*builder_, loc_, v); }
  Idx addIdx(Idx a, Idx b) const { return builder_->create<mlir::arith::AddIOp>(loc_, a, b); }
  Idx modIdx(Idx a, int64_t m) const { return builder_->create<mlir::arith::RemUIOp>(loc_, a, constantIdx(m)); }
  Idx divIdx(Idx a, int64_t d) const { return builder_->create<mlir::arith::DivUIOp>(loc_, a, constantIdx(d)); }
  // a * m, m a compile-time constant (SimtTokens.h's simtAffineIndex).
  Idx mulIdx(Idx a, int64_t m) const { return builder_->create<mlir::arith::MulIOp>(loc_, a, constantIdx(m)); }
  // BELOW compares signed, as the PTX (setp.lt.s64) and NVRTC (signed index `<`) lanes do: a BELOW point
  // may resolve negative -- a windowed norm fold masks round k with taps - k, which is below zero for every
  // round past taps (lrn's clipped edge windows) -- and that point keeps nothing. An unsigned compare read
  // it as a huge bound and kept the round's clamped tap (the row's last element) in the window sum.
  Reg below(Idx lane, int64_t bound) const {
    return builder_->create<mlir::arith::CmpIOp>(loc_, mlir::arith::CmpIPredicate::slt, lane, constantIdx(bound));
  }
  // a < bound, both runtime (a LOOP-carried BELOW point), signed for the same reason.
  Reg belowDynamic(Idx a, Idx bound) const {
    return builder_->create<mlir::arith::CmpIOp>(loc_, mlir::arith::CmpIPredicate::slt, a, bound);
  }
  // POSITIONS' result and an index register: i64, nd4j's index output type; a
  // row committing to a narrower position width NARROWs it like any value.
  Reg idxToReg(Idx idx) const {
    return builder_->create<mlir::arith::IndexCastOp>(loc_, builder_->getI64Type(), idx);
  }
  // mask ? a : b, one invocation. SELECT's only leaf.
  Reg selectReg(Reg mask, Reg a, Reg b) const { return builder_->create<mlir::arith::SelectOp>(loc_, mask, a, b); }

  void bindStreamLoad(int stream, StreamLoad load) {
    if (stream < 0) {
      const std::string message = "SPIR-V SIMT lane: stream " + std::to_string(stream) + " is negative";
      THROW_EXCEPTION(message.c_str());
    }
    if (static_cast<size_t>(stream) >= streams_.size()) streams_.resize(static_cast<size_t>(stream) + 1);
    streams_[static_cast<size_t>(stream)] = std::move(load);
  }
  // The element of `stream` at the flat `position` of its `order`
  // linearization, in the stream's storage type.
  Reg streamAt(int stream, Idx position, char order) const {
    if (stream < 0 || static_cast<size_t>(stream) >= streams_.size() || !streams_[static_cast<size_t>(stream)]) {
      const std::string message = "SPIR-V SIMT lane: the dispatcher bound no loader for stream " +
                                  std::to_string(stream) + " before the walk read it";
      THROW_EXCEPTION(message.c_str());
      return {};
    }
    return streams_[static_cast<size_t>(stream)](position, order).reg;
  }
  // CHUNK's leaf: the stream's element at `position` along the fold.
  Reg loadChunk(Idx position, int stream = 0) const { return streamAt(stream, position, 'c'); }
  // The slice the lane folds (SimtTokens.h's simtReadChunk): the row.
  Idx sliceIdx() const { return ctx_.row; }
  // READ's storage element of `stream` at the C-order `index` of `space`: the
  // input's position through `scales` (kspecReadPosition), in `order`.
  Reg readAt(int stream, Idx index, const std::vector<LongType>& space, const std::vector<LongType>& scales,
             char order) const {
    return streamAt(stream, kspecReadPosition(*builder_, loc_, index, space, scales), order);
  }
  void barrier() const {
    predicateRegions_.requireRowUniform("SPIR-V SIMT lane", "a workgroup barrier");
    builder_->create<mlir::gpu::BarrierOp>(loc_);
  }
  // Open PER_LANE WHEN regions (KernelTemplates.h's PredicateRegions).
  PredicateRegions& predicateRegions() { return predicateRegions_; }
  const PredicateRegions& predicateRegions() const { return predicateRegions_; }

  mlir::Value scratchFor(int64_t, const Reg& hint) {
    const mlir::Type elementType = hint.getType().isInteger(1) ? mlir::Type(builder_->getI32Type()) : hint.getType();
    for (const auto& held : scratch_)
      if (held.first == elementType) return held.second;
    scratch_.emplace_back(elementType, spirvRowScratch(*builder_, loc_, ctx_, elementType));
    return scratch_.back().second;
  }

  // Max number of same-type operands batched in one shared-memory halving
  // exchange while staying comfortably under the Vulkan 16 KiB minimum
  // maxComputeSharedMemorySize (leaving headroom for scalar scratch and
  // mixed element types).
  int64_t maxScratchBatchSlots(const Reg& hint) const {
    const mlir::Type elementType = hint.getType().isInteger(1) ? mlir::Type(builder_->getI32Type()) : hint.getType();
    int64_t elemBytes = 4;
    if (elementType.isIntOrFloat()) {
      const unsigned bits = elementType.getIntOrFloatBitWidth();
      elemBytes = std::max<int64_t>(1, static_cast<int64_t>((bits + 7) / 8));
    }
    const int64_t rowBytes = std::max<int64_t>(1, ctx_.schedule.blockSize) * elemBytes;
    constexpr int64_t kMaxBatchScratchBytes = 8192;
    return std::max<int64_t>(1, kMaxBatchScratchBytes / rowBytes);
  }

  mlir::Value scratchForBatch(int64_t slots, const Reg& hint) {
    if (slots <= 1) return scratchFor(0, hint);
    const mlir::Type elementType = hint.getType().isInteger(1) ? mlir::Type(builder_->getI32Type()) : hint.getType();
    for (const auto& held : batchScratch_)
      if (std::get<0>(held) == elementType && std::get<1>(held) >= slots) return std::get<2>(held);
    mlir::OpBuilder::InsertionGuard guard(*builder_);
    builder_->setInsertionPointToStart(ctx_.entry);
    mlir::Value buf = spirvAddWorkgroupScratch(*builder_, loc_, elementType, slots * ctx_.schedule.blockSize);
    batchScratch_.emplace_back(elementType, slots, buf);
    return buf;
  }

  // Batched conditional store into contiguous blockSize-wide slices of scratch:
  // one scf.if covers all values in the batch so they share one barrier pair.
  void scratchStoreBatchGuarded(mlir::Value scratch, Idx baseAt, const std::vector<Reg>& values, Reg guard) {
    const mlir::Type held = llvm::cast<mlir::MemRefType>(scratch.getType()).getElementType();
    const int64_t blockStride = ctx_.schedule.blockSize;
    builder_->create<mlir::scf::IfOp>(loc_, guard, [&](mlir::OpBuilder& nested, mlir::Location nestedLoc) {
      for (size_t i = 0; i < values.size(); ++i) {
        mlir::Value v = values[i];
        if (v.getType().isInteger(1) && held != v.getType())
          v = nested.create<mlir::arith::ExtUIOp>(nestedLoc, held, v);
        mlir::Value idx =
            i == 0 ? baseAt
                   : nested.create<mlir::arith::AddIOp>(
                         nestedLoc, baseAt, spirvIdxConst(nested, nestedLoc, static_cast<int64_t>(i) * blockStride));
        nested.create<mlir::memref::StoreOp>(nestedLoc, v, scratch, mlir::ValueRange{idx});
      }
      nested.create<mlir::scf::YieldOp>(nestedLoc);
    });
  }

  // Batched conditional load from contiguous blockSize-wide slices of scratch:
  // one scf.if yields all loaded values when guard holds, or `otherwise` when false.
  std::vector<Reg> scratchLoadBatchSelect(mlir::Value scratch, Idx baseAt, Reg guard,
                                          const std::vector<Reg>& otherwise) {
    const mlir::Type held = llvm::cast<mlir::MemRefType>(scratch.getType()).getElementType();
    const int64_t blockStride = ctx_.schedule.blockSize;
    std::vector<mlir::Type> resultTypes;
    resultTypes.reserve(otherwise.size());
    for (const Reg& v : otherwise) resultTypes.push_back(v.getType());
    auto ifOp = builder_->create<mlir::scf::IfOp>(loc_, mlir::TypeRange(resultTypes), guard,
                                                  /*withElseRegion=*/true);
    {
      mlir::OpBuilder::InsertionGuard insertion(*builder_);
      builder_->setInsertionPointToStart(ifOp.thenBlock());
      std::vector<mlir::Value> loadedVals;
      loadedVals.reserve(otherwise.size());
      for (size_t i = 0; i < otherwise.size(); ++i) {
        mlir::Value idx =
            i == 0 ? baseAt
                   : builder_->create<mlir::arith::AddIOp>(
                         loc_, baseAt, spirvIdxConst(*builder_, loc_, static_cast<int64_t>(i) * blockStride));
        mlir::Value loaded = builder_->create<mlir::memref::LoadOp>(loc_, scratch, mlir::ValueRange{idx});
        if (otherwise[i].getType().isInteger(1) && held != otherwise[i].getType())
          loaded = builder_->create<mlir::arith::CmpIOp>(loc_, mlir::arith::CmpIPredicate::ne, loaded,
                                                         builder_->create<mlir::arith::ConstantIntOp>(loc_, held, 0));
        loadedVals.push_back(loaded);
      }
      builder_->create<mlir::scf::YieldOp>(loc_, loadedVals);
      builder_->setInsertionPointToStart(ifOp.elseBlock());
      builder_->create<mlir::scf::YieldOp>(loc_, otherwise);
    }
    std::vector<Reg> results;
    results.reserve(otherwise.size());
    for (unsigned i = 0; i < static_cast<unsigned>(otherwise.size()); ++i) results.push_back(ifOp.getResult(i));
    return results;
  }

  // Real conditional store: only the taken scf.if branch issues the store
  // (SimtTokens.h's race-safety contract).
  void scratchStoreGuarded(mlir::Value scratch, Idx at, Reg v, Reg guard) {
    const mlir::Type held = llvm::cast<mlir::MemRefType>(scratch.getType()).getElementType();
    if (v.getType().isInteger(1) && held != v.getType()) v = builder_->create<mlir::arith::ExtUIOp>(loc_, held, v);
    builder_->create<mlir::scf::IfOp>(loc_, guard, [&](mlir::OpBuilder& nested, mlir::Location nestedLoc) {
      nested.create<mlir::memref::StoreOp>(nestedLoc, v, scratch, mlir::ValueRange{at});
      nested.create<mlir::scf::YieldOp>(nestedLoc);
    });
  }

  // guard ? load(scratch[at]) : otherwise, as an scf.if expression: the load
  // is issued only in the taken branch, so `at` need not be clamped.
  Reg scratchLoadSelect(mlir::Value scratch, Idx at, Reg guard, Reg otherwise) {
    const mlir::Type held = llvm::cast<mlir::MemRefType>(scratch.getType()).getElementType();
    auto ifOp = builder_->create<mlir::scf::IfOp>(loc_, mlir::TypeRange{otherwise.getType()}, guard,
                                                  /*withElseRegion=*/true);
    {
      mlir::OpBuilder::InsertionGuard insertion(*builder_);
      builder_->setInsertionPointToStart(ifOp.thenBlock());
      mlir::Value loaded = builder_->create<mlir::memref::LoadOp>(loc_, scratch, mlir::ValueRange{at});
      if (otherwise.getType().isInteger(1) && held != otherwise.getType())
        loaded = builder_->create<mlir::arith::CmpIOp>(loc_, mlir::arith::CmpIPredicate::ne, loaded,
                                                       builder_->create<mlir::arith::ConstantIntOp>(loc_, held, 0));
      builder_->create<mlir::scf::YieldOp>(loc_, mlir::ValueRange{loaded});
      builder_->setInsertionPointToStart(ifOp.elseBlock());
      builder_->create<mlir::scf::YieldOp>(loc_, mlir::ValueRange{otherwise});
    }
    return ifOp.getResult(0);
  }

 protected:
  // One kernel's state: dropped by the kernel that opens next.
  void resetKernel() {
    ctx_ = RowKernelContext{};
    scratch_.clear();
    batchScratch_.clear();
    streams_.clear();
    predicateRegions_.reset();
  }

  RowKernelContext ctx_;

 private:
  mlir::OpBuilder* builder_;
  mlir::Location loc_;
  std::vector<std::pair<mlir::Type, mlir::Value>> scratch_;
  std::vector<std::tuple<mlir::Type, int64_t, mlir::Value>> batchScratch_;
  std::vector<StreamLoad> streams_;
  PredicateRegions predicateRegions_;
};

}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_KERNELSPEC_SPIRVSIMTPRIMITIVES_H
