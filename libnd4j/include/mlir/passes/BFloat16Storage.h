/* ******************************************************************************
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

// BF16 software lowering shared by every MLIR pipeline that has no native bf16
// arithmetic or storage type: the CPU JIT (MLIREngine) and Vulkan
// (VulkanPipelineCache). Include only inside a HAVE_MLIR block.
//
// BF16 follows the Triton contract: carriers keep the native bf16 element type
// (memref<...xbf16>, llvm.load/store of bfloat), compute is promoted to f32,
// and the result is rounded at the store. Three steps:
//   1. math-extend-to-supported-types and arith-emulate-unsupported-floats
//      rewrite any math/arith op still computing directly in bf16 into f32
//      with extf/truncf at its boundary (each bf16 operation is one f32
//      operation rounded once, as in bfloat16's operators);
//   2. BFloat16StoragePass stores every bf16 value (scalar or vector) as its
//      raw 16-bit pattern: memref element bf16 -> i16 (same shape, layout and
//      memory space, so the 2-byte element stride is unchanged), loads, the
//      pipeline's own bit-moving ops and every structural carrier (scf
//      iter_args/results/yields) move i16 / vector-of-i16, with arith.bitcast
//      at the boundary to the remaining arith ops;
//   3. MLIR's bf16 expansion turns each f32 <-> bf16 extf/truncf into integer
//      shifts with round-to-nearest-even and the 0x7FC0 quiet NaN, matching
//      types/bfloat16.h bit for bit.
//
// Step 2 is what keeps the CPU JIT free of the __truncsfbf2 libcall: a bf16
// VALUE that only moves (a load feeding the bit expansion) is still promoted to
// f32 by an x86 code generator without AVX512-BF16, and the bitcast back to i16
// becomes an f32 -> bf16 rounding through that libcall. With bf16 stored as
// i16 no bfloat value reaches LLVM at all. Vulkan needs the same step because
// SPIR-V has no portable bf16 type (the kernel needs only Int16 +
// StorageBuffer16BitAccess).
//
// F16 (HALF) takes the same three steps on a target with no f16 type or f16
// storage (addHalfSoftwareLowering): a Vulkan device without shaderFloat16 /
// storageBuffer16BitAccess would otherwise convert `memref<?xf16>` to an
// f32-strided array and corrupt it. The storage step is identical; step 3 is the
// central HALF compositions (ConversionCompositions.h) instead of MLIR's bf16
// expansion, so every f16 <-> f32 conversion is native float16's bit for bit
// (round to nearest even, the canonical NaN, subnormals, infinities).
#ifndef LIBND4J_MLIR_PASSES_BFLOAT16STORAGE_H
#define LIBND4J_MLIR_PASSES_BFLOAT16STORAGE_H

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Arith/Transforms/Passes.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#ifdef SD_MLIR_HAS_MATH_DIALECT
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/Math/Transforms/Passes.h"
#endif
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/TypeUtilities.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"

#include <cstdint>
#include <memory>

namespace sd {
namespace mlirpasses {

// A pipeline's own ops that only move bits (Vulkan: gpu.shuffle; CPU:
// llvm.load/llvm.store), in addition to memref load/store, func.return and
// structural scf ops.
using BFloat16BitMover = bool (*)(mlir::Operation*);

// The 16-bit float formats this lowering keeps as raw 16-bit patterns. BF16 has no portable type on any target here.
// F16 has none on a target that lacks the 16-bit float type or its storage (a Vulkan device without shaderFloat16 /
// storageBuffer16BitAccess, TypeLegalization::FP16_WIDEN_NARROW): the pass is the same, and only the f16 <-> f32
// conversions differ -- MLIR's own integer expansion for bf16, the central HALF compositions (ConversionCompositions.h)
// for f16, supplied by the caller as a NarrowFloatExpansion.
enum class NarrowFloat { BF16, F16 };

// Adds the integer expansions of the format's f32 <-> 16-bit conversions to `patterns` (the pass adds the bf16 ones
// itself, MLIR's populateExpandBFloat16Patterns; an f16 pass takes them from its caller, which owns the dependency on the
// central compositions).
using NarrowFloatExpansion = void (*)(mlir::RewritePatternSet&);

inline bool isNarrowFloatElement(mlir::Type type, NarrowFloat kind) {
  return kind == NarrowFloat::BF16 ? llvm::isa<mlir::BFloat16Type>(type) : llvm::isa<mlir::Float16Type>(type);
}

inline const char* narrowFloatName(NarrowFloat kind) { return kind == NarrowFloat::BF16 ? "bf16" : "f16"; }

// A narrow-float VALUE type: a scalar or a vector of it (the Triton CPU
// pipeline's kernels compute on 1-D vectors). A memref of it is storage, not
// a value, and is retyped separately.
inline bool isNarrowFloatValue(mlir::Type type, NarrowFloat kind) {
  if (isNarrowFloatElement(type, kind)) return true;
  auto vector = llvm::dyn_cast<mlir::VectorType>(type);
  return vector && isNarrowFloatElement(vector.getElementType(), kind);
}

inline bool isBFloat16Value(mlir::Type type) { return isNarrowFloatValue(type, NarrowFloat::BF16); }

// The raw 16-bit carrier of a bf16 / f16 value type: i16, or the same-shaped
// vector of i16.
inline mlir::Type bfloat16BitsType(mlir::Type type) {
  mlir::Type i16 = mlir::IntegerType::get(type.getContext(), 16);
  if (auto vector = llvm::dyn_cast<mlir::VectorType>(type)) return vector.clone(i16);
  return i16;
}

inline bool typeCarriesNarrowFloat(mlir::Type type, NarrowFloat kind) {
  if (isNarrowFloatElement(type, kind)) return true;
  if (auto shaped = llvm::dyn_cast<mlir::ShapedType>(type)) {
    return isNarrowFloatElement(shaped.getElementType(), kind);
  }
  if (auto function = llvm::dyn_cast<mlir::FunctionType>(type)) {
    for (mlir::Type input : function.getInputs()) {
      if (typeCarriesNarrowFloat(input, kind)) return true;
    }
    for (mlir::Type result : function.getResults()) {
      if (typeCarriesNarrowFloat(result, kind)) return true;
    }
  }
  return false;
}

inline bool typeCarriesBFloat16(mlir::Type type) { return typeCarriesNarrowFloat(type, NarrowFloat::BF16); }

// The first operation (in walk order) whose operands, results, block
// arguments or function signature carry the narrow float `kind`; nullptr when
// none does.
inline mlir::Operation* firstNarrowFloatOperation(mlir::ModuleOp module, NarrowFloat kind) {
  mlir::Operation* found = nullptr;
  module.walk([&](mlir::Operation* op) -> mlir::WalkResult {
    auto carries = [kind](mlir::TypeRange types) {
      return llvm::any_of(types, [kind](mlir::Type type) { return typeCarriesNarrowFloat(type, kind); });
    };
    bool hit = carries(op->getOperandTypes()) || carries(op->getResultTypes());
    for (mlir::Region& region : op->getRegions()) {
      for (mlir::Block& block : region) {
        hit = hit || carries(block.getArgumentTypes());
      }
    }
    if (auto function = llvm::dyn_cast<mlir::func::FuncOp>(op)) {
      hit = hit || typeCarriesNarrowFloat(function.getFunctionType(), kind);
    }
    if (!hit) return mlir::WalkResult::advance();
    found = op;
    return mlir::WalkResult::interrupt();
  });
  return found;
}

// The first operation that carries bf16 / f16; nullptr when none does.
inline mlir::Operation* firstBFloat16Operation(mlir::ModuleOp module) {
  return firstNarrowFloatOperation(module, NarrowFloat::BF16);
}

inline mlir::Operation* firstFloat16Operation(mlir::ModuleOp module) {
  return firstNarrowFloatOperation(module, NarrowFloat::F16);
}

// Ops that compute on bf16 values and are expanded (extf/truncf/bitcast/
// constant) by the arith bf16 patterns; everything else only moves bits.
inline bool bfloat16ComputeOp(mlir::Operation* op) {
  mlir::Dialect* dialect = op->getDialect();
  if (dialect == nullptr) return false;
  if (llvm::isa<mlir::arith::ArithDialect>(dialect)) return true;
#ifdef SD_MLIR_HAS_MATH_DIALECT
  if (llvm::isa<mlir::math::MathDialect>(dialect)) return true;
#endif
  return false;
}

// arith.select on bf16 / f16 picks one of two bit patterns, so it runs on their i16
// storage exactly. MLIR's truncf expansion itself emits one (the 0x7FC0 quiet
// NaN against the rounded value) after the storage step has run; without this
// pattern that select and its bf16 NaN constant are the bf16 left in the module.
struct NarrowFloatSelectAsBits final : public mlir::OpRewritePattern<mlir::arith::SelectOp> {
  NarrowFloatSelectAsBits(mlir::MLIRContext* context, NarrowFloat kind)
      : mlir::OpRewritePattern<mlir::arith::SelectOp>(context), kind_(kind) {}

  mlir::LogicalResult matchAndRewrite(mlir::arith::SelectOp op, mlir::PatternRewriter& rewriter) const override {
    if (!isNarrowFloatValue(op.getType(), kind_)) return mlir::failure();
    mlir::Type bits = bfloat16BitsType(op.getType());
    mlir::Location loc = op.getLoc();
    mlir::Value trueBits = rewriter.create<mlir::arith::BitcastOp>(loc, bits, op.getTrueValue());
    mlir::Value falseBits = rewriter.create<mlir::arith::BitcastOp>(loc, bits, op.getFalseValue());
    mlir::Value picked = rewriter.create<mlir::arith::SelectOp>(loc, op.getCondition(), trueBits, falseBits);
    rewriter.replaceOpWithNewOp<mlir::arith::BitcastOp>(op, op.getType(), picked);
    return mlir::success();
  }

 private:
  NarrowFloat kind_;
};

// A bf16 value widens to any float but f32 through f32: both steps are exact
// (every bf16 value is an f32 value), and MLIR's bf16 expansion rewrites only
// the f32 <-> bf16 pair, so a direct extf bf16 -> f64 is the bf16 left in the
// module. Measured: Triton CPU's cast BFLOAT16 -> DOUBLE, "arith.bitcast still
// carries bf16 ... used by arith.extf vector<64xbf16> to vector<64xf64>".
// A narrowing has no such split (two roundings); its emitters round once
// through composeNarrowFloat.
struct NarrowFloatWidenThroughF32 final : public mlir::OpRewritePattern<mlir::arith::ExtFOp> {
  NarrowFloatWidenThroughF32(mlir::MLIRContext* context, NarrowFloat kind)
      : mlir::OpRewritePattern<mlir::arith::ExtFOp>(context), kind_(kind) {}

  mlir::LogicalResult matchAndRewrite(mlir::arith::ExtFOp op, mlir::PatternRewriter& rewriter) const override {
    const mlir::Type source = op.getIn().getType();
    if (!isNarrowFloatValue(source, kind_)) return mlir::failure();
    const mlir::Type f32 = mlir::Float32Type::get(op.getContext());
    if (mlir::getElementTypeOrSelf(op.getType()) == f32) return mlir::failure();
    mlir::Type through = f32;
    if (auto vector = llvm::dyn_cast<mlir::VectorType>(source)) through = vector.clone(f32);
    mlir::Value widened = rewriter.create<mlir::arith::ExtFOp>(op.getLoc(), through, op.getIn());
    rewriter.replaceOpWithNewOp<mlir::arith::ExtFOp>(op, op.getType(), widened);
    return mlir::success();
  }

 private:
  NarrowFloat kind_;
};

class BFloat16StoragePass final : public mlir::PassWrapper<BFloat16StoragePass, mlir::OperationPass<mlir::ModuleOp>> {
 public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(BFloat16StoragePass)

  // `kind` is the narrow float the pass legalizes (one pass instance per format; a module carrying both runs two).
  // `expansion` adds an f16 pass's f32 <-> f16 conversion patterns (the bf16 pass uses MLIR's own and needs none).
  BFloat16StoragePass(const char* pipeline, BFloat16BitMover extraBitMover, NarrowFloat kind = NarrowFloat::BF16,
                      NarrowFloatExpansion expansion = nullptr)
      : pipeline_(pipeline), extraBitMover_(extraBitMover), kind_(kind), expansion_(expansion) {}

  void getDependentDialects(mlir::DialectRegistry& registry) const override {
    registry.insert<mlir::arith::ArithDialect>();
  }

  void runOnOperation() override {
    mlir::ModuleOp module = getOperation();
    if (firstNarrowFloatOperation(module, kind_) == nullptr) return;
    if (kind_ == NarrowFloat::F16 && expansion_ == nullptr) {
      module.emitError() << pipeline_ << " f16 storage legalization has no f32 <-> f16 conversion patterns to expand "
                            "with: an f16 pass needs the central HALF compositions from its caller";
      signalPassFailure();
      return;
    }
    const NarrowFloat kind = kind_;
    const char* const name = narrowFloatName(kind);
    mlir::MLIRContext* context = &getContext();
    mlir::Type i16 = mlir::IntegerType::get(context, 16);
    auto isNarrow = [kind](mlir::Type type) { return isNarrowFloatElement(type, kind); };
    auto isNarrowValue = [kind](mlir::Type type) { return isNarrowFloatValue(type, kind); };
    auto storageType = [&](mlir::Type type) -> mlir::Type {
      auto memref = llvm::dyn_cast<mlir::MemRefType>(type);
      if (!memref || !isNarrow(memref.getElementType())) return type;
      return mlir::MemRefType(mlir::MemRefType::Builder(memref).setElementType(i16));
    };
    // Ops allowed to carry a bf16 / f16 scalar as raw bits: memory traffic and
    // structural control flow. A reduction/atomic/collective that would do
    // arithmetic on the reinterpreted i16 is rejected instead of silently
    // computing integer math.
    auto bitMover = [&](mlir::Operation* op) {
      if (llvm::isa<mlir::memref::LoadOp, mlir::memref::StoreOp, mlir::func::ReturnOp>(op)) return true;
      if (extraBitMover_ != nullptr && extraBitMover_(op)) return true;
      mlir::Dialect* dialect = op->getDialect();
      return dialect != nullptr && llvm::isa<mlir::scf::SCFDialect>(dialect);
    };

    bool valid = true;
    llvm::SmallVector<mlir::Value, 64> values;
    module.walk([&](mlir::Operation* op) {
      for (mlir::Region& region : op->getRegions()) {
        for (mlir::Block& block : region) {
          for (mlir::BlockArgument argument : block.getArguments()) values.push_back(argument);
        }
      }
      for (mlir::Value result : op->getResults()) values.push_back(result);

      if (bfloat16ComputeOp(op) || bitMover(op)) return;
      auto carriesValue = [&](mlir::TypeRange types) { return llvm::any_of(types, isNarrowValue); };
      if (carriesValue(op->getOperandTypes()) || carriesValue(op->getResultTypes())) {
        op->emitOpError() << "operates on a " << name << " value that the " << pipeline_
                          << " pipeline stores as raw 16-bit bits; only arith/math compute (promoted to f32), "
                             "load/store and structural control flow may carry "
                          << name;
        valid = false;
      }
    });
    if (!valid) {
      signalPassFailure();
      return;
    }

    // 1. Storage: memref<...xbf16> -> memref<...xi16>; bf16 scalars and
    //    vectors produced by loads, bit-moving ops, block arguments and
    //    structural results become i16 (same shape) with a bitcast back to
    //    bf16 for the arith consumers (the same for f16).
    llvm::SmallVector<mlir::Value, 32> scalars;
    for (mlir::Value value : values) {
      const mlir::Type type = value.getType();
      if (llvm::isa<mlir::MemRefType>(type)) {
        value.setType(storageType(type));
        continue;
      }
      if (!isNarrowValue(type)) continue;
      mlir::Operation* producer = value.getDefiningOp();
      if (producer != nullptr && bfloat16ComputeOp(producer)) continue;
      scalars.push_back(value);
    }
    for (mlir::Value value : scalars) {
      const mlir::Type bf16 = value.getType();
      value.setType(bfloat16BitsType(bf16));
      if (value.use_empty()) continue;
      mlir::OpBuilder builder(context);
      if (auto argument = llvm::dyn_cast<mlir::BlockArgument>(value)) {
        builder.setInsertionPointToStart(argument.getOwner());
      } else {
        builder.setInsertionPointAfter(value.getDefiningOp());
      }
      auto view = builder.create<mlir::arith::BitcastOp>(value.getLoc(), bf16, value);
      value.replaceAllUsesExcept(view.getResult(), view.getOperation());
    }

    // 2. Every bf16 operand of a bit-moving op (store value, scf.yield /
    //    scf.condition / iter_args init, return) now feeds an i16 slot.
    llvm::SmallVector<mlir::OpOperand*, 32> narrowed;
    module.walk([&](mlir::Operation* op) {
      if (bfloat16ComputeOp(op)) return;
      for (mlir::OpOperand& operand : op->getOpOperands()) {
        if (isNarrowValue(operand.get().getType())) narrowed.push_back(&operand);
      }
    });
    for (mlir::OpOperand* operand : narrowed) {
      mlir::Operation* owner = operand->getOwner();
      mlir::OpBuilder builder(owner);
      auto bits = builder.create<mlir::arith::BitcastOp>(owner->getLoc(), bfloat16BitsType(operand->get().getType()),
                                                         operand->get());
      operand->set(bits.getResult());
    }

    // 3. Function signatures follow their (retyped) entry block.
    module.walk([&](mlir::func::FuncOp function) {
      mlir::FunctionType type = function.getFunctionType();
      llvm::SmallVector<mlir::Type, 8> inputs;
      if (function.isExternal()) {
        for (mlir::Type input : type.getInputs())
          inputs.push_back(isNarrowValue(input) ? bfloat16BitsType(input) : storageType(input));
      } else {
        auto arguments = function.getBody().front().getArgumentTypes();
        inputs.assign(arguments.begin(), arguments.end());
      }
      llvm::SmallVector<mlir::Type, 2> results;
      for (mlir::Type result : type.getResults())
        results.push_back(isNarrowValue(result) ? bfloat16BitsType(result) : storageType(result));
      function.setFunctionType(mlir::FunctionType::get(context, inputs, results));
    });

    // 4. f32 <-> bf16 extf/truncf -> integer bit operations (RNE, 0x7FC0
    //    NaN), a bf16 widening past f32 -> its f32 step first, bf16 selects ->
    //    i16 selects; bitcast pairs and bf16 constants fold away. For f16 the
    //    two conversions are the central HALF compositions (`expansion_`), the
    //    rest is the same.
    mlir::RewritePatternSet patterns(context);
    if (kind == NarrowFloat::BF16) {
      mlir::arith::populateExpandBFloat16Patterns(patterns);
    } else {
      expansion_(patterns);
    }
    patterns.add<NarrowFloatWidenThroughF32>(context, kind);
    patterns.add<NarrowFloatSelectAsBits>(context, kind);
    mlir::arith::BitcastOp::getCanonicalizationPatterns(patterns, context);

    // The library default is 10 iterations and an unlimited rewrite count per iteration, so a rewrite that never
    // terminates would spin inside one iteration. A run that terminates applies a few rewrites per operation of the
    // module (the split of a wide bf16 widening through f32, the expansion of each f32 <-> bf16 conversion, then the
    // folds of the bit casts the expansion builds). The budget is a generous multiple of the module's operation
    // count: only a rewrite that does not terminate can exhaust it.
    int64_t operations = 0;
    module.walk([&](mlir::Operation*) { ++operations; });
    mlir::GreedyRewriteConfig config;
    config.setMaxIterations(kGreedyMaxIterations);
    config.setMaxNumRewrites(kGreedyRewritesPerOperation * operations + kGreedyRewriteBudgetSlack);
    if (mlir::failed(mlir::applyPatternsGreedily(module.getOperation(), std::move(patterns), config))) {
      module.emitError() << pipeline_ << " " << name
                         << " storage legalization: the greedy rewrite did not reach a fixed point within "
                         << config.getMaxIterations() << " iterations of at most " << config.getMaxNumRewrites()
                         << " rewrites";
      signalPassFailure();
      return;
    }

    if (mlir::Operation* remaining = firstNarrowFloatOperation(module, kind)) {
      // The op and every user, so the producer that left the narrow float behind is named.
      std::string detail;
      llvm::raw_string_ostream os(detail);
      remaining->print(os);
      for (mlir::Operation* user : remaining->getUsers()) {
        os << "\n  used by: ";
        user->print(os);
      }
      os.flush();
      remaining->emitOpError() << "still carries " << name << " after " << pipeline_ << " " << name
                               << " storage legalization: " << detail;
      signalPassFailure();
    }
  }

 private:
  // Bounds of the greedy rewrite in runOnOperation (mlir::GreedyRewriteConfig): a terminating run needs two
  // iterations (rewrite, then confirm nothing is left), so the iteration limit is a wide margin over it.
  static constexpr int64_t kGreedyMaxIterations = 16;
  static constexpr int64_t kGreedyRewritesPerOperation = 32;
  static constexpr int64_t kGreedyRewriteBudgetSlack = 4096;

  const char* pipeline_;
  BFloat16BitMover extraBitMover_;
  NarrowFloat kind_;
  NarrowFloatExpansion expansion_;
};

// The three steps above. The caller adds them only where its module may carry
// bf16 (the pass itself is a no-op on a module that does not).
inline void addBFloat16SoftwareLowering(mlir::PassManager& pm, const char* pipeline,
                                        BFloat16BitMover extraBitMover) {
#ifdef SD_MLIR_HAS_MATH_DIALECT
  mlir::math::MathExtendToSupportedTypesOptions mathOptions;
  mathOptions.extraTypeStrs.push_back("f16");
  pm.addPass(mlir::math::createMathExtendToSupportedTypes(mathOptions));
#endif
  mlir::arith::ArithEmulateUnsupportedFloatsOptions emulateOptions;
  emulateOptions.sourceTypeStrs.push_back("bf16");
  emulateOptions.targetTypeStr = "f32";
  pm.addPass(mlir::arith::createArithEmulateUnsupportedFloats(emulateOptions));
  pm.addPass(std::make_unique<BFloat16StoragePass>(pipeline, extraBitMover));
}

// The same three steps for f16, on a target that holds no f16 type or f16 storage (TypeLegalization::FP16_WIDEN_NARROW,
// ADR-0184): any f16 math/arith still computing in f16 is promoted to f32 (each HALF operation is one f32 operation rounded
// once, as float16's operators are: binary32 carries 2*11+2 bits, so the double rounding of + - * / sqrt is innocuous),
// every f16 value is stored as its raw 16-bit pattern, and each f32 <-> f16 conversion is `expansion`, the central HALF
// compositions as arith patterns (graph/kernelspec/MlirHalfWiden.h). The caller adds this only where its target lacks
// native f16 storage and the module may carry f16 (the pass is a no-op on a module that does not).
inline void addHalfSoftwareLowering(mlir::PassManager& pm, const char* pipeline, BFloat16BitMover extraBitMover,
                                    NarrowFloatExpansion expansion) {
#ifdef SD_MLIR_HAS_MATH_DIALECT
  mlir::math::MathExtendToSupportedTypesOptions mathOptions;
  mathOptions.extraTypeStrs.push_back("f16");
  pm.addPass(mlir::math::createMathExtendToSupportedTypes(mathOptions));
#endif
  mlir::arith::ArithEmulateUnsupportedFloatsOptions emulateOptions;
  emulateOptions.sourceTypeStrs.push_back("f16");
  emulateOptions.targetTypeStr = "f32";
  pm.addPass(mlir::arith::createArithEmulateUnsupportedFloats(emulateOptions));
  pm.addPass(std::make_unique<BFloat16StoragePass>(pipeline, extraBitMover, NarrowFloat::F16, expansion));
}

}  // namespace mlirpasses
}  // namespace sd

#endif  // LIBND4J_MLIR_PASSES_BFLOAT16STORAGE_H
