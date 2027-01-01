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

#if HAVE_MLIR

#include <config.h>
#include <array/DataTypeUtils.h>
#include <graph/cpu/CpuIRBuilder.h>
#include <graph/cpu/CpuKernelExprLane.h>
#include <graph/cpu/HostCpuDeviceProfile.h>
#include <graph/DspDiagnostics.h>
#include <graph/FusedKernelAbi.h>
#include <graph/GraphAnalysisUtils.h>
#include <graph/kernelspec/CompactionTemplates.h>
#include <graph/kernelspec/ConversionCompositionsMlir.h>
#include <graph/kernelspec/DeviceProfile.h>
#include <graph/kernelspec/ElementTypeMlir.h>
#include <graph/kernelspec/KernelExprEmitter.h>
#include <graph/kernelspec/KernelExprIeeeMlir.h>
#include <graph/dispatch/LaneSegmentAdmission.h>
#include <graph/kernelspec/MlirNarrowing.h>
#include <graph/kernelspec/RowDispatch.h>
#include <graph/dispatch/RowDispatchSlot.h>
// The lane templates and, through FamilyStageHooks.h, the indexed-write stage hooks.
#include <graph/kernelspec/RowDispatchTemplates.h>
#include <types/saturating_cast.h>

#include "llvm/ExecutionEngine/Orc/JITTargetMachineBuilder.h"
#include "llvm/Support/Error.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/OwningOpRef.h"

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cmath>
#include <functional>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace sd {
namespace graph {

// The MLIR memref element type matching `dtype`'s own native storage layout -- the type every
// func.func @fused_kernel memref argument is declared with (buildModule), so a memref.load/store
// against it reads/writes exactly the bytes DataTypeUtils::sizeOfElement(dtype) says it owns.
// BOOL is one byte (i8, 0/1): memref<?xi1> packs under an implementation-defined layout once
// bufferized/lowered that is not guaranteed to be one byte per element, so BOOL binds as i8 like
// INT8/UINT8, and CpuKernelExprLane widens/narrows i8<->i1 explicitly wherever it needs a genuine
// boolean SSA value (comparisons, logical ops). Signed and unsigned integers of the same width
// share one signless IntegerType here -- sign only matters to specific arith ops (div, compare,
// extension), never to how the element is addressed or stored, mirroring
// CpuKernelExprLane.cpp's mlirIntegerComputeType. A null type means no CPU MLIR lowering binds
// this dtype; the caller fails compilation rather than mistyping the buffer.
// The spelling itself is the central element table's storage spelling (kernelspec/ElementTypeMlir.h,
// ADR-0154); cpuFusedKernelElementBits only decides which dtypes this lane binds.
mlir::Type cpuFusedKernelElementType(mlir::MLIRContext* context, DataType dtype) {
  if (cpuFusedKernelElementBits(dtype) == 0) return {};
  mlir::Builder builder(context);
  return kernelspec::kspecElementType(builder, dtype, /*asStorage=*/true);
}

namespace {

// ── CAST: convert a loaded value from its source dtype to the output's dtype ───────────────────
// CAST used to be a copy-only lowering (admission required the forwarded input and the output to
// already share one dtype); this is the real per-pair conversion, bit-exact against native CPU's
// own cast (DataTypeUtils / the legacy cast op), for every one of the dtypes this lane binds
// (HALF, BFLOAT16, FLOAT32, DOUBLE, BOOL, INT8/16/32/64, UINT8/16/32/64).

// ONE float->integer saturating rule (types/saturating_cast.h), shared by every
// native lane -- CPU, CUDA, Vulkan, and this CPU-MLIR/Hexagon JIT/AOT lane. It replaced three
// per-target helpers that used to live here (x86's sentinel idiom, ARM's fcvtzs/fcvtzu
// saturation, and a castSemanticsTarget-gated dispatcher between them, including an x86 UINT64
// GCC-idiom special case and a narrow-destination path that wrapped INT8/UINT8/INT16/UINT16
// through a 32-bit-saturated intermediate instead of saturating to the narrow type's own range).
// None of that is target-specific anymore: every destination clamps directly against its own
// [lower, upperExclusive) bound (sd::SaturatingIntBounds<IntZ>) and converts straight into its
// own width, so x86, ARM, and the Hexagon-offload parity oracle (aarch64-android, since the DSP
// never runs libnd4j and only executes the AOT payload this module becomes) compile the identical
// IR and agree bit-for-bit. The rule's constants and steps are the central composition
// (kernelspec/ConversionCompositions.h, ADR-0154): NaN -> 0, clamp in the float domain, convert,
// and for a 32/64-bit destination select the exact max(Z) where the value reached 2^k.
mlir::Value cpuCastFloatToInt(mlir::OpBuilder& builder, mlir::Location loc, mlir::Value value, DataType sourceType,
                              DataType destType, mlir::MLIRContext*) {
  if (kernelspec::conversionRuleOf(sourceType, destType) != kernelspec::ConversionRule::SATURATING_FLOAT_TO_INT) {
    const std::string message = "CpuIRBuilder: no float->integer cast reaches " + DataTypeUtils::asString(destType) +
                                " from " + DataTypeUtils::asString(sourceType);
    THROW_EXCEPTION(message.c_str());
    return {};
  }
  kernelspec::MlirConversionLane lane{builder, loc, value.getType()};
  return kernelspec::composeSaturatingFloatToInt(lane, value, sourceType, destType);
}

// {INT8,16,32,64, UINT8,16,32,64} -> FLOAT: the central INTEGER_TO_FLOAT composition
// (kernelspec::composeIntegerToFloat, ADR-0154) over this lane's MlirConversionLane -- direct
// SIToFP/UIToFP (the correctly-rounded hardware conversion, same single rounding native's own
// int->float cast compiles to) for every pair except an integer of 32 or more bits into BFLOAT16,
// which rounds to odd through FLOAT32 first to avoid double-rounding the way a plain int->f32->bf16
// composition would.
mlir::Value cpuCastIntToFloat(mlir::OpBuilder& builder, mlir::Location loc, mlir::Value value, DataType sourceType,
                              DataType destType, mlir::MLIRContext*) {
  kernelspec::MlirConversionLane lane{builder, loc, value.getType()};
  return kernelspec::composeIntegerToFloat(lane, value, sourceType, destType);
}

// FLOAT -> FLOAT: FLOAT_WIDEN is always exact (lane.convert, a plain ExtFOp); every other pair
// (FLOAT_NARROW) goes through the central composition (kernelspec::composeNarrowFloat, ADR-0154),
// which pins every NaN to the bits the device conversions store (a no-op for any destination
// besides HALF/BFLOAT16, so it still matches native's own plain-RNE f64->f32 cast) and, for f64 into
// a type narrower than f32 (HALF/BFLOAT16), rounds to odd through FLOAT32 first for the same
// double-rounding reason as the integer case above. Equal width but different type (HALF <->
// BFLOAT16) has no direct arith op, so it goes through FLOAT32 -- the same storage/compute type
// both occupy natively (CpuKernelExprLane's STORAGE_ROUND convention).
mlir::Value cpuCastFloatToFloat(mlir::OpBuilder& builder, mlir::Location loc, mlir::Value value, DataType sourceType,
                                DataType destType, mlir::MLIRContext*) {
  kernelspec::MlirConversionLane lane{builder, loc, value.getType()};
  // The one central float conversion (composeFloatConversion, ADR-0154): FLOAT_WIDEN pins a HALF
  // NaN to its canonical widening (LLVM's fpext keeps the payload where CUDA and native
  // canonicalize); FLOAT_NARROW rounds once and pins the target's canonical NaN.
  return kernelspec::composeFloatConversion(lane, value, sourceType, destType);
}

// Any conversion into or out of FLOAT8 / FLOAT8_E5M2 (ADR-0154): the value is
// a UINT8 code, never a real MLIR float or plain integer, so none of
// cpuCastFloatToFloat/cpuCastFloatToInt/cpuCastIntToFloat/cpuCastIntToInt
// (which all assume `target`/`value` are IEEE float or plain two's-complement
// integer types) apply. Routes through the central byte-held FP8
// compositions (ConversionCompositions.h's composeToFp8Bits /
// composeFromFp8Bits / composeFp8Truth) over this lane's MlirConversionLane,
// the same arith-dialect lane Triton and Vulkan use for the identical pair.
// A BOOL operand on either side is relabeled UINT8 first (its own 0/1
// storage byte, exactly TritonKernelExprLane.cpp's tokenNarrow FP8 branch):
// composeToFp8Bits/composeFromFp8Bits only accept FP8_NARROW / FLOAT_WIDEN /
// SATURATING_FLOAT_TO_INT (an FP8 source into an integer) pairs, and BOOL<->FP8 is FROM_BOOL/TO_BOOL (conversionRuleOf), not either
// of those -- but a BOOL value is always exactly 0 or 1, which converts
// identically whether read as BOOL or as its own UINT8 byte.
mlir::Value cpuCastFp8(mlir::OpBuilder& builder, mlir::Location loc, mlir::Value value, DataType sourceType,
                       DataType destType, mlir::MLIRContext* context) {
  const bool sourceFp8 = sourceType == DataType::FLOAT8 || sourceType == DataType::FLOAT8_E5M2;
  const bool destFp8 = destType == DataType::FLOAT8 || destType == DataType::FLOAT8_E5M2;
  kernelspec::MlirConversionLane lane{builder, loc, value.getType()};
  if (destType == DataType::BOOL) {
    const mlir::Value truth = kernelspec::composeFp8Truth(lane, value);
    mlir::Type destMlirType = cpuFusedKernelElementType(context, destType);
    return builder.create<mlir::arith::ExtUIOp>(loc, destMlirType, truth);
  }
  DataType effectiveSource = sourceType;
  if (sourceType == DataType::BOOL) effectiveSource = DataType::UINT8;
  if (destFp8) return kernelspec::composeToFp8Bits(lane, value, effectiveSource, destType);
  if (!sourceFp8) {
    const std::string message = std::string("CpuIRBuilder: CAST ") + DataTypeUtils::asString(sourceType) + " -> " +
                                DataTypeUtils::asString(destType) + " reached cpuCastFp8 with no FP8 side";
    THROW_EXCEPTION(message.c_str());
    return {};
  }
  return kernelspec::composeFromFp8Bits(lane, value, sourceType, destType);
}

// {INT,UINT}(any width) -> {INT,UINT}(any width), neither BOOL: same width is a plain
// reinterpretation of identical bits (INT32 and UINT32 share one signless i32 IntegerType here,
// see cpuFusedKernelElementType -- there is nothing to emit); narrowing is a plain TruncIOp
// (modular truncation, the same bits a native narrowing cast keeps regardless of signedness);
// widening sign- or zero-extends by the SOURCE's own signedness (ExtSIOp for a signed source,
// ExtUIOp for an unsigned one), matching native's int widening conversions exactly.
mlir::Value cpuCastIntToInt(mlir::OpBuilder& builder, mlir::Location loc, mlir::Value value, DataType sourceType,
                           DataType destType, mlir::MLIRContext* context) {
  mlir::Type destMlirType = cpuFusedKernelElementType(context, destType);
  // The central composition (KernelExprIeeeMlir.h's composeIntegralCast,
  // ADR-0154), shared with the Triton lane's equivalent int<->int path
  // (TritonIRBuilder_internal.h's castToElemwise) instead of this lane's own
  // copy of the same Trunc/ExtSI/ExtUI decision tree.
  return kernelspec::composeIntegralCast(builder, loc, value, value.getType(), destMlirType,
                                         /*srcIsBool=*/false, /*dstIsBool=*/false, cpuUnsignedCompute(sourceType));
}

// Top-level CAST dispatcher: `value` (already loaded, typed to `sourceType`) converted to
// `destType`, bit-exact against native CPU for every pair. BOOL destination is `x != 0`, NaN
// counts as true (CmpFOp UNE is unordered-or-not-equal, so NaN already compares true without a
// separate isnan check); this has no equivalent in Vulkan's convertScalar (VulkanOpLowerings.cpp),
// which has no explicit BOOL-destination case at all. BOOL source is an unsigned 0/1 i8: widens
// (ExtUIOp) or converts to float (UIToFPOp) like any other unsigned narrow integer.
mlir::Value convertCpuCastValue(mlir::OpBuilder& builder, mlir::Location loc, mlir::Value value, DataType sourceType,
                                DataType destType, mlir::MLIRContext* context) {
  const kernelspec::ConversionRule rule = kernelspec::conversionRuleOf(sourceType, destType);
  if (rule == kernelspec::ConversionRule::IDENTITY) return value;
  if (rule == kernelspec::ConversionRule::UNDEFINED) {
    const std::string message = std::string("CpuIRBuilder: CAST ") + DataTypeUtils::asString(sourceType) + " -> " +
                                DataTypeUtils::asString(destType) + " follows rule " +
                                kernelspec::conversionRuleName(rule) + ", which this lane does not lower";
    THROW_EXCEPTION(message.c_str());
    return {};
  }
  const bool sourceFp8 = sourceType == DataType::FLOAT8 || sourceType == DataType::FLOAT8_E5M2;
  const bool destFp8 = destType == DataType::FLOAT8 || destType == DataType::FLOAT8_E5M2;
  if (sourceFp8 || destFp8) return cpuCastFp8(builder, loc, value, sourceType, destType, context);
  mlir::Type destMlirType = cpuFusedKernelElementType(context, destType);

  if (destType == DataType::BOOL) {
    // Float source keeps its own CmpFOp UNE path (NaN compares true without a
    // separate isnan check, with no equivalent in composeIntegralCast, which
    // only decides the int/bool tree); int source shares that tree's
    // non-bool -> bool arm (`x != 0`) with the Triton lane.
    mlir::Value truth;
    if (cpuFloat(sourceType)) {
      mlir::Value zero = builder.create<mlir::arith::ConstantOp>(loc, builder.getFloatAttr(value.getType(), 0.0));
      truth = builder.create<mlir::arith::CmpFOp>(loc, mlir::arith::CmpFPredicate::UNE, value, zero);
    } else {
      truth = kernelspec::composeIntegralCast(builder, loc, value, value.getType(), builder.getI1Type(),
                                              /*srcIsBool=*/false, /*dstIsBool=*/true, /*sourceUnsigned=*/false);
    }
    return builder.create<mlir::arith::ExtUIOp>(loc, destMlirType, truth);
  }

  if (sourceType == DataType::BOOL) {
    if (cpuFloat(destType)) return builder.create<mlir::arith::UIToFPOp>(loc, destMlirType, value);
    // The central composition's bool -> non-bool arm (zero-extend); shared
    // with the Triton lane's equivalent branch in castToElemwise.
    return kernelspec::composeIntegralCast(builder, loc, value, value.getType(), destMlirType,
                                           /*srcIsBool=*/true, /*dstIsBool=*/false, /*sourceUnsigned=*/true);
  }

  const bool sourceFloat = cpuFloat(sourceType);
  const bool destFloat = cpuFloat(destType);
  if (sourceFloat && destFloat) return cpuCastFloatToFloat(builder, loc, value, sourceType, destType, context);
  if (sourceFloat && !destFloat)
    return cpuCastFloatToInt(builder, loc, value, sourceType, destType, context);
  if (!sourceFloat && destFloat) return cpuCastIntToFloat(builder, loc, value, sourceType, destType, context);
  return cpuCastIntToInt(builder, loc, value, sourceType, destType, context);
}

// The kernel operand the dispatcher wired to plan identity `id` (the ArgMapping's sourceIndex): the
// plan kernel's input or output with that id, or null when the kernel reads or writes no such
// operand. planDispatchRange guarantees one operand per identity (shared inputs and edges must agree
// on layout, liveType included), so the first match is THE operand. A buffer argument is typed by
// this operand, never by the live array: a storage view (SlotOperand::liveType set) reads an
// equal-width float/BOOL array's bytes as its integer `type`.
const kernelspec::SlotOperand* planOperandOf(const kernelspec::DispatchRangePlan& plan, LongType id) {
  if (!plan.ok()) return nullptr;
  for (const kernelspec::SlotOperand& operand : plan.kernel.inputs)
    if (operand.id == id) return &operand;
  for (const kernelspec::SlotOperand& operand : plan.kernel.outputs)
    if (operand.id == id) return &operand;
  return nullptr;
}

}  // namespace

// ── Parallel runtime dispatch ────────────────────────────────────────────────
//
// The CPU-MLIR lane (CpuKernelExprLane.cpp) runs a dispatched kernel's rows,
// and contiguousChunkedPass's whole-array chunks (CpuExprLane::parallelChunks),
// across samediff::Threads through `sd_mlir_parallel_for`
// (graph/cpu/MlirParallelRuntime.h). An outlined MLIR function cannot close
// over its caller's SSA values, so every buffer the outlined body touches is
// passed by raw base pointer: cpuMlirRawBasePointer extracts each memref's base
// address once in the CALLING function, cpuMlirPackPointerTable packs those
// addresses into an on-stack table whose address is the opaque `ctx` every
// worker receives, and cpuMlirUnpackPointerTable is the inverse inside the
// outlined function. cpuMlirRawLoad / cpuMlirRawStore are one GEP plus a load
// or store against such a pointer.

// Walks up from the builder's current insertion point to the enclosing ModuleOp.
mlir::ModuleOp cpuEnclosingModule(mlir::OpBuilder& builder) {
  mlir::Operation* op = builder.getInsertionBlock()->getParentOp();
  while (op != nullptr && !mlir::isa<mlir::ModuleOp>(op)) op = op->getParentOp();
  if (op == nullptr) {
    THROW_EXCEPTION("CpuIRBuilder: no enclosing module for a parallel runtime declaration");
    return {};
  }
  return mlir::cast<mlir::ModuleOp>(op);
}

// Deterministic (call-order-dependent, not process-lifetime-dependent) unique name for an
// outlined parallel-dispatch body: the lane opens one per kernel stage and per chunked pass with
// no shared per-module counter, so uniqueness is probed against the module's own symbol table. Two builds of the identical segment make the identical sequence
// of calls in the identical order, so the names -- and therefore the cached module's text -- stay
// byte-identical run to run, which the shape-keyed plan cache depends on.
std::string cpuUniqueCpuMlirBodyName(mlir::ModuleOp module, const char* prefix) {
  std::string name;
  int n = 0;
  do {
    name = std::string(prefix) + std::to_string(n++);
  } while (module.lookupSymbol(name) != nullptr);
  return name;
}

mlir::func::FuncOp declareCpuMlirRuntimeFn(mlir::OpBuilder& builder, mlir::ModuleOp module, mlir::Location loc,
                                           const char* name, mlir::FunctionType type) {
  if (auto existing = module.lookupSymbol<mlir::func::FuncOp>(name)) return existing;
  mlir::OpBuilder::InsertionGuard guard(builder);
  builder.setInsertionPointToStart(module.getBody());
  auto fn = builder.create<mlir::func::FuncOp>(loc, name, type);
  fn.setPrivate();
  return fn;
}

// Extracts a memref's base address as a raw `!llvm.ptr`, the same value the
// standard memref-to-LLVM lowering computes for a layout-map-free rank-1
// memref (ExtractAlignedPointerAsIndexOp -> index -> iN -> inttoptr).
mlir::Value cpuMlirRawBasePointer(mlir::OpBuilder& builder, mlir::Location loc, mlir::Value memref,
                                  unsigned ptrBitWidth) {
  auto ptrType = mlir::LLVM::LLVMPointerType::get(builder.getContext());
  auto ptrIntType = builder.getIntegerType(ptrBitWidth);
  mlir::Value idx = builder.create<mlir::memref::ExtractAlignedPointerAsIndexOp>(loc, memref);
  mlir::Value asInt = builder.create<mlir::arith::IndexCastOp>(loc, ptrIntType, idx);
  return builder.create<mlir::LLVM::IntToPtrOp>(loc, ptrType, mlir::ValueRange{asInt});
}

mlir::Value cpuMlirRawBasePointer(mlir::OpBuilder& builder, mlir::Location loc, mlir::Value memref) {
  return cpuMlirRawBasePointer(builder, loc, memref, 64u);
}

// Packs `rawPointers` into a freshly alloca'd array of pointer-sized slots
// and returns the array's own address as iN: the opaque `ctx` every worker
// thread's copy of an outlined body receives unmodified.
mlir::Value cpuMlirPackPointerTable(mlir::OpBuilder& builder, mlir::Location loc,
                                    const std::vector<mlir::Value>& rawPointers,
                                    unsigned ptrBitWidth) {
  auto ptrType = mlir::LLVM::LLVMPointerType::get(builder.getContext());
  auto ptrIntType = builder.getIntegerType(ptrBitWidth);
  const unsigned ptrAlign = ptrBitWidth / 8u;
  const int64_t slotCount = static_cast<int64_t>(std::max<size_t>(rawPointers.size(), 1));
  mlir::Value count =
      builder.create<mlir::arith::ConstantOp>(loc, ptrIntType, builder.getIntegerAttr(ptrIntType, slotCount));
  mlir::Value table = builder.create<mlir::LLVM::AllocaOp>(loc, ptrType, ptrType, count, /*alignment=*/ptrAlign);
  for (size_t i = 0; i < rawPointers.size(); i++) {
    mlir::Value index = builder.create<mlir::arith::ConstantOp>(
        loc, ptrIntType, builder.getIntegerAttr(ptrIntType, static_cast<int64_t>(i)));
    mlir::Value slot = builder.create<mlir::LLVM::GEPOp>(loc, ptrType, ptrType, table, mlir::ValueRange{index});
    builder.create<mlir::LLVM::StoreOp>(loc, rawPointers[i], slot);
  }
  return builder.create<mlir::LLVM::PtrToIntOp>(loc, ptrIntType, table);
}

mlir::Value cpuMlirPackPointerTable(mlir::OpBuilder& builder, mlir::Location loc,
                                    const std::vector<mlir::Value>& rawPointers) {
  return cpuMlirPackPointerTable(builder, loc, rawPointers, 64u);
}

// The inverse of cpuMlirPackPointerTable, run inside the outlined function:
// reads back the `argIdx`-th raw pointer packed at the call site.
mlir::Value cpuMlirUnpackPointerTable(mlir::OpBuilder& builder, mlir::Location loc, mlir::Value ctxInt, int argIdx,
                                      unsigned ptrBitWidth) {
  auto ptrType = mlir::LLVM::LLVMPointerType::get(builder.getContext());
  auto ptrIntType = builder.getIntegerType(ptrBitWidth);
  mlir::Value table = builder.create<mlir::LLVM::IntToPtrOp>(loc, ptrType, mlir::ValueRange{ctxInt});
  mlir::Value index = builder.create<mlir::arith::ConstantOp>(
      loc, ptrIntType, builder.getIntegerAttr(ptrIntType, static_cast<int64_t>(argIdx)));
  mlir::Value slot = builder.create<mlir::LLVM::GEPOp>(loc, ptrType, ptrType, table, mlir::ValueRange{index});
  return builder.create<mlir::LLVM::LoadOp>(loc, ptrType, slot);
}

mlir::Value cpuMlirUnpackPointerTable(mlir::OpBuilder& builder, mlir::Location loc, mlir::Value ctxI64, int argIdx) {
  return cpuMlirUnpackPointerTable(builder, loc, ctxI64, argIdx, 64u);
}

// GEP+load of one `elementType`-typed element at `indexValue` (index-typed,
// from emitLogicalOffset) through a raw base pointer (cpuMlirRawBasePointer /
// cpuMlirUnpackPointerTable). LLVM dialect GEP indices are integer-typed, not
// index-typed, so the offset is cast to iN first; GEP's own element-type
// scaling then matches memref.load's per-element (not per-byte) offset.
mlir::Value cpuMlirRawLoad(mlir::OpBuilder& builder, mlir::Location loc, mlir::Value basePtr, mlir::Value indexValue,
                          mlir::Type elementType, unsigned ptrBitWidth) {
  auto ptrType = mlir::LLVM::LLVMPointerType::get(builder.getContext());
  auto ptrIntType = builder.getIntegerType(ptrBitWidth);
  mlir::Value indexInt = builder.create<mlir::arith::IndexCastOp>(loc, ptrIntType, indexValue);
  mlir::Value elemPtr =
      builder.create<mlir::LLVM::GEPOp>(loc, ptrType, elementType, basePtr, mlir::ValueRange{indexInt});
  return builder.create<mlir::LLVM::LoadOp>(loc, elementType, elemPtr);
}

mlir::Value cpuMlirRawLoad(mlir::OpBuilder& builder, mlir::Location loc, mlir::Value basePtr, mlir::Value indexValue,
                           mlir::Type elementType) {
  return cpuMlirRawLoad(builder, loc, basePtr, indexValue, elementType, 64u);
}

void cpuMlirRawStore(mlir::OpBuilder& builder, mlir::Location loc, mlir::Value basePtr, mlir::Value indexValue,
                     mlir::Value value, mlir::Type elementType, unsigned ptrBitWidth) {
  auto ptrType = mlir::LLVM::LLVMPointerType::get(builder.getContext());
  auto ptrIntType = builder.getIntegerType(ptrBitWidth);
  mlir::Value indexInt = builder.create<mlir::arith::IndexCastOp>(loc, ptrIntType, indexValue);
  mlir::Value elemPtr =
      builder.create<mlir::LLVM::GEPOp>(loc, ptrType, elementType, basePtr, mlir::ValueRange{indexInt});
  builder.create<mlir::LLVM::StoreOp>(loc, value, elemPtr);
}

void cpuMlirRawStore(mlir::OpBuilder& builder, mlir::Location loc, mlir::Value basePtr, mlir::Value indexValue,
                     mlir::Value value, mlir::Type elementType) {
  cpuMlirRawStore(builder, loc, basePtr, indexValue, value, elementType, 64u);
}

CpuMlirParallelFor beginCpuMlirParallelFor(mlir::OpBuilder& builder, mlir::ModuleOp module, mlir::Location loc,
                                           const std::string& name, const std::vector<mlir::Value>& rawPointers,
                                           mlir::Value startIdx, mlir::Value stopIdx, int64_t numThreads,
                                           bool parallelRuntimeAvailable) {
  CpuMlirParallelFor region;
  auto i64Type = builder.getI64Type();
  if (!parallelRuntimeAvailable) {
    // A consumer that cannot resolve sd_mlir_parallel_for (the Hexagon AOT lane, whose MLIR
    // bytecode a vendor compiler builds) runs the loop inline: the per-iteration work is
    // identical, only the dispatch differs.
    mlir::Value oneIdx = builder.create<mlir::arith::ConstantIndexOp>(loc, 1);
    region.threadId = builder.create<mlir::arith::ConstantOp>(loc, i64Type, builder.getI64IntegerAttr(0));
    auto sequentialFor = builder.create<mlir::scf::ForOp>(loc, startIdx, stopIdx, oneIdx);
    region.loop = sequentialFor.getOperation();
    region.inductionVar = sequentialFor.getInductionVar();
    region.pointers = rawPointers;
    builder.setInsertionPointToStart(sequentialFor.getBody());
    return region;
  }

  region.outlined = true;
  region.bodyName = name;
  region.numThreads = numThreads;
  region.context = cpuMlirPackPointerTable(builder, loc, rawPointers);
  region.start = builder.create<mlir::arith::IndexCastOp>(loc, i64Type, startIdx);
  region.stop = builder.create<mlir::arith::IndexCastOp>(loc, i64Type, stopIdx);
  region.callSite = builder.saveInsertionPoint();

  builder.setInsertionPointToEnd(module.getBody());
  auto bodyFnType = builder.getFunctionType({i64Type, i64Type, i64Type, i64Type}, {});
  auto bodyFn = builder.create<mlir::func::FuncOp>(loc, name, bodyFnType);
  bodyFn.setPrivate();
  mlir::Block* bodyEntry = bodyFn.addEntryBlock();
  builder.setInsertionPointToStart(bodyEntry);
  region.threadId = bodyEntry->getArgument(0);
  mlir::Value fromArg = bodyEntry->getArgument(1);
  mlir::Value toArg = bodyEntry->getArgument(2);
  mlir::Value ctxArg = bodyEntry->getArgument(3);
  region.pointers.reserve(rawPointers.size());
  for (size_t i = 0; i < rawPointers.size(); i++)
    region.pointers.push_back(cpuMlirUnpackPointerTable(builder, loc, ctxArg, static_cast<int>(i)));
  // The chunk's true global [from, to) slice, never re-based to 0 (MlirParallelRuntime.h).
  mlir::Value fromIdx = builder.create<mlir::arith::IndexCastOp>(loc, builder.getIndexType(), fromArg);
  mlir::Value toIdx = builder.create<mlir::arith::IndexCastOp>(loc, builder.getIndexType(), toArg);
  mlir::Value oneIdx = builder.create<mlir::arith::ConstantIndexOp>(loc, 1);
  auto innerFor = builder.create<mlir::scf::ForOp>(loc, fromIdx, toIdx, oneIdx);
  region.loop = innerFor.getOperation();
  region.inductionVar = innerFor.getInductionVar();
  builder.setInsertionPointToStart(innerFor.getBody());
  return region;
}

void endCpuMlirParallelFor(mlir::OpBuilder& builder, mlir::Location loc, const CpuMlirParallelFor& region) {
  if (region.loop == nullptr) {
    THROW_EXCEPTION("endCpuMlirParallelFor: no open loop");
  }
  builder.setInsertionPointAfter(region.loop);
  if (!region.outlined) return;
  builder.create<mlir::func::ReturnOp>(loc);

  // The runtime call, in the CALLING function, after the pointer table it hands every worker.
  builder.restoreInsertionPoint(region.callSite);
  mlir::ModuleOp module = cpuEnclosingModule(builder);
  auto i64Type = builder.getI64Type();
  auto bodyFnType = builder.getFunctionType({i64Type, i64Type, i64Type, i64Type}, {});
  auto runtimeFnType =
      builder.getFunctionType({bodyFnType, i64Type, i64Type, i64Type, i64Type, i64Type}, {i64Type});
  auto runtimeFn = declareCpuMlirRuntimeFn(builder, module, loc, "sd_mlir_parallel_for", runtimeFnType);
  mlir::Value bodyRef =
      builder.create<mlir::func::ConstantOp>(loc, bodyFnType, mlir::StringRef(region.bodyName));
  mlir::Value incrementI64 = builder.create<mlir::arith::ConstantOp>(loc, i64Type, builder.getI64IntegerAttr(1));
  mlir::Value numThreadsI64 =
      builder.create<mlir::arith::ConstantOp>(loc, i64Type, builder.getI64IntegerAttr(region.numThreads));
  builder.create<mlir::func::CallOp>(
      loc, runtimeFn,
      mlir::ValueRange{bodyRef, region.context, region.start, region.stop, incrementI64, numThreadsI64});
}

void emitCpuMlirParallelFor(
    mlir::OpBuilder& builder, mlir::ModuleOp module, mlir::Location loc, const std::string& name,
    const std::vector<mlir::Value>& rawPointers, mlir::Value startIdx, mlir::Value stopIdx, int64_t numThreads,
    bool parallelRuntimeAvailable,
    const std::function<void(mlir::OpBuilder&, mlir::Location, mlir::Value, mlir::Value,
                             const std::vector<mlir::Value>&)>& emitBody) {
  const CpuMlirParallelFor region = beginCpuMlirParallelFor(builder, module, loc, name, rawPointers, startIdx, stopIdx,
                                                            numThreads, parallelRuntimeAvailable);
  emitBody(builder, loc, region.inductionVar, region.threadId, region.pointers);
  endCpuMlirParallelFor(builder, loc, region);
}

// ADR-0141: thin external entry point to convertCpuCastValue above (anonymous-namespace-local,
// same TU) so the lane's NARROW statement (CpuKernelExprLane.cpp, kexprNarrow) reaches the one
// shared CAST composition for a real<->integer pair instead of a second, separately maintained
// float<->int conversion there.
mlir::Value CpuIRBuilder::castStorage(mlir::OpBuilder& builder, mlir::Location loc, mlir::Value value,
                                       DataType sourceType, DataType destType, mlir::MLIRContext* context) {
  return convertCpuCastValue(builder, loc, value, sourceType, destType, context);
}

// ── The host device ────────────────────────────────────────────────────────
//
// Host arch/cpu/ISA detection and fp16/bf16 classification live in
// graph/cpu/HostCpuDeviceProfile.{h,cpp} (detectHostCpuFacts / applyHostCpuFacts),
// shared with TritonCpuGraphBackend (graph/gpu/TritonCpuGraphBackend.cpp) so
// the two CPU-targeting lanes describe the exact same machine the exact same
// way instead of carrying two independently-drifting copies. Every capability
// fact of the host class (a row is one thread: no cross-lane collective and no
// atomic; CONTRACT is a vector inner-product tile, so no matrix unit) is
// kernelspec::applyHostCpuDeviceFacts', which the canonical host samples apply.

const kernelspec::DeviceProfile& CpuIRBuilder::hostDeviceProfile() {
  static const kernelspec::DeviceProfile profile = [] {
    kernelspec::DeviceProfile host;
    host.engine = kernelspec::kEngineCpuMlir;
    host.ordinal = 0;
    const HostCpuFacts facts = detectHostCpuFacts();
    host.deviceId = "cpu:" + facts.arch + ":" + facts.cpu + ":" + facts.isa;
    host.acceleratorName = "host CPU";
    applyHostCpuFacts(facts, kernelspec::HostCpuLane::CPU_MLIR, host);
    return host;
  }();
  return profile;
}

// ── Admission and the module ───────────────────────────────────────────────

bool CpuIRBuilder::isMlirMappable(const kernelspec::DeviceProfile& device, const GraphBackendRequest& request,
                                  NativeSlot* slots, int slotIndex) {
  const std::string reason = mlirMappingRejection(device, request, slots, slotIndex);
  if (reason.empty()) return true;
  DSP_DIAG(BACKEND, "CpuIRBuilder::isMlirMappable: slot %d declined: %s", slotIndex, reason.c_str());
  return false;
}

std::string CpuIRBuilder::mlirMappingRejection(const kernelspec::DeviceProfile& device,
                                               const GraphBackendRequest& request, NativeSlot* slots,
                                               int slotIndex) {
  return kernelLaneSlotRejection(kernelspec::kEngineCpuMlir, device, request, slots, slotIndex);
}

std::string CpuIRBuilder::segmentRejection(const kernelspec::DeviceProfile& device,
                                           const GraphBackendRequest& request, NativeSlot* slots, int startSlot,
                                           int endSlot, int totalSlots) {
  return kernelLaneSegmentRejection(kernelspec::kEngineCpuMlir, device, request, slots, startSlot, endSlot,
                                    totalSlots);
}

std::unordered_set<int> CpuIRBuilder::computeExternallyVisibleOutputs(NativeSlot* slots, int startSlot, int endSlot,
                                                                      int totalSlots, NDArray** externalInputs,
                                                                      int numExternalInputs, NDArray** outputSlots,
                                                                      int totalOutputSlots) {
  return cpuKernelExternallyVisibleOutputs(slots, startSlot, endSlot, totalSlots, externalInputs, numExternalInputs,
                                           outputSlots, totalOutputSlots);
}

CpuSegmentDispatch CpuIRBuilder::prepareSegment(const kernelspec::DeviceProfile& device, NativeSlot* slots, int startSlot,
                                      int endSlot, int totalSlots, NDArray** externalInputs, int numExternalInputs,
                                      NDArray** outputSlots, int totalOutputSlots,
                                      const int* requestedOutputSlotIndices, int numRequestedOutputs) {
  CpuSegmentDispatch segment;
  segment.startSlot = startSlot;
  segment.endSlot = endSlot;
  if (slots == nullptr || startSlot < 0 || endSlot < startSlot || endSlot >= totalSlots) {
    segment.rejection = "the slot range [" + std::to_string(startSlot) + "-" + std::to_string(endSlot) +
                        "] is empty or outside the plan's " + std::to_string(totalSlots) + " slots";
    return segment;
  }
  for (int i = startSlot; i <= endSlot; ++i)
    segment.members.push_back(kernelspec::dispatchSlot(device, slots, i, totalSlots, outputSlots, totalOutputSlots,
                                                       externalInputs, numExternalInputs));
  const std::unordered_set<int> visible =
      cpuKernelExternallyVisibleOutputs(slots, startSlot, endSlot, totalSlots, externalInputs, numExternalInputs,
                                        outputSlots, totalOutputSlots, requestedOutputSlotIndices, numRequestedOutputs);
  segment.segmentOutputs.assign(visible.begin(), visible.end());
  std::sort(segment.segmentOutputs.begin(), segment.segmentOutputs.end());

  segment.mappings = buildArgMappings(slots, startSlot, endSlot, externalInputs, numExternalInputs, outputSlots,
                                      totalOutputSlots, totalSlots,
                                      [&visible](NativeSlot*, int, int, int, NDArray**, int, NDArray**, int) {
                                        return visible;
                                      });
  if (segment.mappings.empty()) {
    segment.rejection = "the segment has no bound buffer argument";
    return segment;
  }
  // The dispatcher's range plan: its kernel operands type every buffer argument below. A range the
  // planner declines is rejected after the buffer checks, as before; its operands are then unknown.
  const kernelspec::DispatchRangePlan plan = kernelspec::planDispatchRange(segment.members, segment.segmentOutputs);
  std::unordered_set<LongType> bound;
  for (size_t i = 0; i < segment.mappings.size(); ++i) {
    const ArgMapping& mapping = segment.mappings[i];
    NDArray* array =
        resolveFusedKernelArgument(mapping, externalInputs, numExternalInputs, outputSlots, totalOutputSlots);
    if (array == nullptr) {
      segment.rejection = "buffer argument " + std::to_string(i) + " (source " +
                          std::to_string(mapping.sourceIndex) + ") has no bound array";
      return segment;
    }
    // The memref is typed by the kernel operand; a storage view's live array must bind it
    // (operandBindsLive: the operand's type, or its liveType at the same storage width).
    const kernelspec::SlotOperand* operand = planOperandOf(plan, static_cast<LongType>(mapping.sourceIndex));
    if (operand != nullptr && !kernelspec::operandBindsLive(*operand, array->dataType())) {
      segment.rejection = "buffer argument " + std::to_string(i) + " is stored as " +
                          DataTypeUtils::asString(array->dataType()) + ", which the kernel operand (" +
                          DataTypeUtils::asString(operand->type) + ") does not bind";
      return segment;
    }
    const DataType memrefType = operand != nullptr ? operand->type : array->dataType();
    if (cpuFusedKernelElementBits(memrefType) == 0) {
      segment.rejection = "buffer argument " + std::to_string(i) + " has dtype " +
                          DataTypeUtils::asString(memrefType) +
                          ", which no fused_kernel memref element type holds";
      return segment;
    }
    bound.insert(static_cast<LongType>(mapping.sourceIndex));
  }

  // Runtime operands are separate typed input memrefs, in central member/state
  // order. Every consumer binds them: MlirCpuGraphBackend::compileSegment, the
  // eager pre-check analyzeSegment and its buildModule re-check, and
  // HexagonIRBuilder. An artifact loader that cannot stage them must decline
  // the row; it never receives a module with an unbound input.
  // A runtime operand's ABI slot is identified positionally by its (member, state) pair,
  // recorded below in the order buildModule appends the runtime memrefs and
  // MlirCpuGraphBackend::execute stages their bytes. The emitted kernel finds
  // its arguments by id (buildModule's emission.arguments map, read back by
  // CpuExprLane::beginKernel for every kernel.inputs operand), so each runtime
  // operand's id must be distinct from every other argument's.
  // The range plan lists them: every RUNTIME_STATE kernel input, after the
  // tensor inputs, with the (member, state) it carries
  // (DispatchKernel::runtimeStateSources) and a kernel-unique id
  // (describeRuntimeState's reserved range for one dispatch, planDispatchRange's
  // range-wide numbering for several). A draw never shares a range
  // (planDispatchRange). A collision is never resolved last-write-wins: a
  // collision with a buffer argument, or between two runtime operands, is a
  // broken id contract and throws.
  if (plan.ok()) {
    std::unordered_set<LongType> runtimeIds;
    size_t source = 0;
    for (const kernelspec::SlotOperand& operand : plan.kernel.inputs) {
      if (operand.role != kernelspec::OperandRole::RUNTIME_STATE) continue;
      if (source >= plan.kernel.runtimeStateSources.size())
        throw std::logic_error("CPU runtime operand has no central (member, state) source");
      const auto& from = plan.kernel.runtimeStateSources[source++];
      // A range's SHAPE_TABLE names no member (ADR-0194 R1); every other source names one member operand.
      if (!from.rangeShapeTable())
        (void)kernelspec::runtimeStateContent(segment.members.at(static_cast<size_t>(from.member)),
                                              static_cast<size_t>(from.state));
      if (cpuFusedKernelElementBits(operand.type) == 0)
        throw std::logic_error("CPU runtime operand has an invalid storage type");
      if (operand.id == kernelspec::SlotOperand::kUnwiredOperand)
        throw std::logic_error("CPU runtime operand carries no central id (describeRuntimeState)");
      if (!runtimeIds.insert(operand.id).second)
        throw std::logic_error("CPU runtime operands of one kernel share an id");
      if (!bound.insert(operand.id).second)
        throw std::logic_error("CPU runtime operand id collides with a fused_kernel buffer argument");
      CpuSegmentDispatch::RuntimeOperand runtime;
      runtime.rangeShapeTable = from.rangeShapeTable();
      runtime.member = runtime.rangeShapeTable ? 0 : static_cast<size_t>(from.member);
      runtime.state = runtime.rangeShapeTable ? 0 : static_cast<size_t>(from.state);
      runtime.id = operand.id;
      runtime.type = operand.type;
      if (runtime.rangeShapeTable) segment.rangeKernel = plan.kernel;
      segment.runtimeOperands.push_back(runtime);
    }
  }

  // Every operand the dispatcher's kernel reads or writes must be one of those buffers.
  if (!plan.ok()) {
    segment.rejection = plan.rejection;
    return segment;
  }
  auto unbound = [&](const std::vector<kernelspec::SlotOperand>& operands, const char* role) -> std::string {
    for (size_t i = 0; i < operands.size(); ++i) {
      if (bound.count(operands[i].id) != 0) continue;
      return std::string("kernel ") + role + " " + std::to_string(i) +
             (operands[i].role == kernelspec::OperandRole::RUNTIME_STATE ? " (runtime state)" : "") +
             " has operand id " + std::to_string(operands[i].id) + ", which no fused_kernel buffer argument binds";
    }
    return "";
  };
  segment.rejection = unbound(plan.kernel.inputs, "input");
  if (segment.rejection.empty()) segment.rejection = unbound(plan.kernel.outputs, "output");
  if (!segment.rejection.empty()) return segment;
  // The module runs every member's loads and stores as one program over host memrefs. The
  // binding records argument aliasing only as an artifact key (FusedKernelBinding::aliasing):
  // no emission orders its accesses around an overlap, so a stored output sharing storage with
  // another output, or with an argument the program still reads, is refused here, by the
  // central check Triton and Vulkan apply. A resolved view member's store into its own
  // argument input is lane-local (resolvedViewRangeStorageHazard, LaneSegmentAdmission.h): a
  // lone permute or reshape range is the view's own copy (INC-c276a78132c0).
  const std::string hazard = resolvedViewRangeStorageHazard(plan, slots, startSlot, externalInputs,
                                                            numExternalInputs, outputSlots, totalOutputSlots,
                                                            hostStorageOrigin(), &segment.members);
  if (!hazard.empty()) {
    segment.rejection = "CPU-MLIR range storage hazard: " + hazard;
    return segment;
  }

  segment.rejection = admitCpuDispatchRange(segment.members, segment.segmentOutputs);
  // The metadata tables answered; the compiler tables that will emit the range
  // must give the same verdict (both are expansions of CpuKernelExprMetadata.h).
  const std::string drift = cpuCompilerAdmissionDrift(segment.members, segment.segmentOutputs, segment.rejection);
  if (!drift.empty()) THROW_EXCEPTION(drift.c_str());
  return segment;
}

SegmentAnalysis CpuIRBuilder::analyzeSegment(const kernelspec::DeviceProfile& device, NativeSlot* slots,
                                             int startSlot, int endSlot, int totalSlots, NDArray** externalInputs,
                                             int numExternalInputs, NDArray** outputSlots, int totalOutputSlots,
                                             const int* requestedOutputSlotIndices, int numRequestedOutputs) {
  // The same admission MlirCpuGraphBackend::compileSegment applies: its RUNTIME_STATE kernel inputs
  // (a value-only iArg's SCALAR_INTEGRAL, a range's SHAPE_TABLE) are typed runtime memrefs, bound
  // by prepareSegment exactly as there.
  const CpuSegmentDispatch segment = prepareSegment(device, slots, startSlot, endSlot, totalSlots, externalInputs,
                                                        numExternalInputs, outputSlots, totalOutputSlots,
                                                        requestedOutputSlotIndices, numRequestedOutputs);
  SegmentAnalysis analysis;
  analysis.canCompile = segment.rejection.empty();
  analysis.failureReason = segment.rejection;
  analysis.totalInputArgs = 0;
  analysis.totalOutputArgs = 0;
  for (const ArgMapping& mapping : segment.mappings) {
    if (mapping.isOutput)
      ++analysis.totalOutputArgs;
    else
      ++analysis.totalInputArgs;
  }
  analysis.totalArgs = static_cast<int>(segment.mappings.size());
  DSP_DIAG(COMPILE, "CpuIRBuilder::analyzeSegment [%d-%d]: canCompile=%s %s", startSlot, endSlot,
           analysis.canCompile ? "true" : "false", analysis.failureReason.c_str());
  return analysis;
}

mlir::OwningOpRef<mlir::ModuleOp> CpuIRBuilder::buildModule(
    mlir::MLIRContext* context, const kernelspec::DeviceProfile& device, NativeSlot* slots, int startSlot,
    int endSlot, int totalSlots, NDArray** externalInputs, int numExternalInputs, NDArray** outputSlots,
    int totalOutputSlots, bool parallelRuntimeAvailable, std::string& failure,
    const int* requestedOutputSlotIndices, int numRequestedOutputs) {
  failure.clear();
  // analyzeSegment's admission re-check, under the same runtime-state binding.
  const CpuSegmentDispatch segment = prepareSegment(device, slots, startSlot, endSlot, totalSlots, externalInputs,
                                                        numExternalInputs, outputSlots, totalOutputSlots,
                                                        requestedOutputSlotIndices, numRequestedOutputs);
  return buildModule(context, segment, externalInputs, numExternalInputs, outputSlots,
                     totalOutputSlots, parallelRuntimeAvailable, failure);
}

mlir::OwningOpRef<mlir::ModuleOp> CpuIRBuilder::buildModule(
    mlir::MLIRContext* context, const CpuSegmentDispatch& segment, NDArray** externalInputs,
    int numExternalInputs, NDArray** outputSlots, int totalOutputSlots,
    bool parallelRuntimeAvailable, std::string& failure) {
  failure.clear();
  const int startSlot = segment.startSlot, endSlot = segment.endSlot;
  if (!segment.rejection.empty()) {
    DSP_DIAG(COMPILE, "CpuIRBuilder::buildModule: segment [%d-%d] declined: %s", startSlot, endSlot,
             segment.rejection.c_str());
    failure = "admission re-check declined: " + segment.rejection;
    return mlir::OwningOpRef<mlir::ModuleOp>();
  }

  mlir::OpBuilder builder(context);
  const mlir::Location loc = builder.getUnknownLoc();
  mlir::OwningOpRef<mlir::ModuleOp> module(mlir::ModuleOp::create(loc));
  builder.setInsertionPointToEnd(module->getBody());

  // The fused ABI packs ordinary inputs, typed runtime inputs, outputs, then
  // n_elements. Runtime state never masquerades as an ordinary sourceIndex.
  llvm::SmallVector<mlir::Type, 16> argTypes;
  std::vector<LongType> argumentIds;
  auto addArgument = [&](LongType id, DataType type) {
    argumentIds.push_back(id);
    argTypes.push_back(mlir::MemRefType::get({mlir::ShapedType::kDynamic},
                                           cpuFusedKernelElementType(context, type)));
  };
  // Each buffer argument's memref is typed by the kernel operand the dispatcher wired to it, not by
  // the live array: a storage view (SlotOperand::liveType) reads an equal-width float/BOOL array's
  // bytes as its integer `type`, so the module loads and stores raw bits. Equal width keeps the
  // byte size and element count of the live array.
  const kernelspec::DispatchRangePlan plan = kernelspec::planDispatchRange(segment.members, segment.segmentOutputs);
  auto addArrays = [&](bool outputs) {
    for (const auto& mapping : segment.mappings) {
      if (mapping.isOutput != outputs) continue;
      NDArray* array = resolveFusedKernelArgument(mapping, externalInputs, numExternalInputs,
                                                  outputSlots, totalOutputSlots);
      const kernelspec::SlotOperand* operand = planOperandOf(plan, static_cast<LongType>(mapping.sourceIndex));
      addArgument(mapping.sourceIndex, operand != nullptr ? operand->type : array->dataType());
    }
  };
  addArrays(false);
  for (const auto& runtime : segment.runtimeOperands) {
    // The kernel reads it by its kernel operand id (range-wide in a fused range), typed by the kernel operand.
    addArgument(runtime.id, runtime.type);
  }
  addArrays(true);

  // ADR-0144/G1: a data-dependent-extent (compaction: where/where_np's
  // 1-input coordinate form, unique, unique_with_counts, listdiff) dispatch's
  // KernelStages scratch becomes extra host-owned fused_kernel memref
  // arguments here, immediately after the outputs and before n_elements --
  // never allocated with memref.alloc inside the function (CpuExprLane::
  // beginKernel's prior in-function allocation dies with the function and
  // cannot be read back once execute() returns, which is exactly the count a
  // DynamicExtentCountReader must survive the call to read; see
  // MlirCpuGraphBackend::executeSegment's DynamicOutputResizer overload).
  // Gated on the segment's own already-centrally-computed compaction kind,
  // never an op name: every other scratch-using dispatch (scan, loss,
  // attention-bp, separable-convolution, ...) is unaffected and keeps
  // CpuExprLane::beginKernel's existing in-function alloc path. Recomputed
  // here via the identical pure functions (dispatchCompactionProgram,
  // compactionStagesOf) MlirCpuGraphBackend::compileSegment re-derives after
  // this call succeeds to record the same layout in CompiledSegment -- one
  // computation, called from two places, never two independently-maintained
  // copies of the layout itself.
  std::vector<kernelspec::KernelScratch> compactionScratch;
  if (segment.members.size() == 1 &&
      segment.members.front().compaction.kind != kernelspec::KernelSpec::CompactionKind::NONE) {
    const kernelspec::CompactionProgram program = kernelspec::dispatchCompactionProgram(segment.members.front());
    if (!program.supported()) {
      failure = "ADR-0144: CpuIRBuilder::buildModule could not re-derive the admitted compaction program: " +
                program.reason;
      return mlir::OwningOpRef<mlir::ModuleOp>();
    }
    const kernelspec::KernelStages compactionStages = kernelspec::compactionStagesOf(program);
    if (!compactionStages.ok()) {
      failure = "ADR-0144: CpuIRBuilder::buildModule could not re-derive the admitted compaction stages: " +
                compactionStages.rejection;
      return mlir::OwningOpRef<mlir::ModuleOp>();
    }
    compactionScratch = compactionStages.scratch;
  }
  const size_t scratchArgStart = argumentIds.size();
  for (const kernelspec::KernelScratch& scratchBuffer : compactionScratch) {
    const mlir::Type element = cpuFusedKernelElementType(context, scratchBuffer.type);
    if (!element) {
      failure = "ADR-0144: CpuIRBuilder::buildModule: compaction scratch holds " +
                DataTypeUtils::asString(scratchBuffer.type) +
                ", which no fused_kernel memref element type holds";
      return mlir::OwningOpRef<mlir::ModuleOp>();
    }
    argTypes.push_back(mlir::MemRefType::get({mlir::ShapedType::kDynamic}, element));
  }

  argTypes.push_back(builder.getIndexType());
  auto func = builder.create<mlir::func::FuncOp>(loc, "fused_kernel", builder.getFunctionType(argTypes, {}));
  func.setVisibility(mlir::SymbolTable::Visibility::Public);
  mlir::Block* entryBlock = func.addEntryBlock();
  builder.setInsertionPointToEnd(entryBlock);

  CpuDispatchEmission emission;
  emission.builder = &builder;
  emission.loc = loc;
  emission.module = *module;
  emission.entry = entryBlock;
  emission.parallelRuntimeAvailable = parallelRuntimeAvailable;
  // The host-owned scratch arguments just declared above, in the same order
  // CpuExprLane::beginKernel will ask for them (KernelStages::scratch index).
  for (size_t i = 0; i < compactionScratch.size(); ++i) {
    emission.hostScratchPointers.push_back(cpuMlirRawBasePointer(
        builder, loc, entryBlock->getArgument(static_cast<unsigned>(scratchArgStart + i))));
  }
  // One operand id names exactly one fused_kernel argument. A repeated id is a
  // broken binding contract, never last-write-wins: the kernel would silently
  // read one argument's buffer through another's lookup.
  for (size_t i = 0; i < argumentIds.size(); ++i) {
    const bool inserted =
        emission.arguments
            .emplace(argumentIds[i], cpuMlirRawBasePointer(builder, loc, entryBlock->getArgument(static_cast<unsigned>(i))))
            .second;
    if (!inserted) {
      const std::string message = "CpuIRBuilder::buildModule: operand id " + std::to_string(argumentIds[i]) +
                                  " names more than one fused_kernel argument";
      THROW_EXCEPTION(message.c_str());
    }
  }
  emitCpuDispatchRange(emission, segment.members, segment.segmentOutputs);
  builder.create<mlir::func::ReturnOp>(loc);

  DSP_DIAG(COMPILE, "CpuIRBuilder::buildModule: built module for segment [%d-%d] with %d buffer args", startSlot,
           endSlot, static_cast<int>(segment.mappings.size()));
  return module;
}

}  // namespace graph
}  // namespace sd

#endif  // HAVE_MLIR
