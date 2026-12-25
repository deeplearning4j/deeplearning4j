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
#include <system/common.h>

#if defined(HAVE_VULKAN) && HAVE_VULKAN

// The root of the "vulkan" lowering ABI (cmake/VulkanLoweringSources.cmake): it reads only the MLIR text, the
// push-constant size and VulkanDeviceCaps, so it includes no device-context, runtime-configuration or DSP
// header -- each of those would put the runtime's headers in the hashed closure.
#include <graph/vulkan/VulkanSpirvLowering.h>
#include <graph/vulkan/VulkanDeviceCaps.h>
#include <graph/DspDiagnosticsCore.h>
#include <graph/kernelspec/KernelExprEmitter.h>
#include <graph/kernelspec/RuntimeOracles.h>
#include <helpers/logger.h>
#include <iomanip>
#include <sstream>
#include <unordered_map>

#if defined(HAVE_MLIR) && HAVE_MLIR
// ── VulkanOpLowerings patterns (matmul, rms_norm, rope → GPU/SPIR-V) ────────
// Capability macros come from the selected MLIR::SPIRV package target.
#include <graph/vulkan/VulkanOpLowerings.h>
// The range prover the 64-bit divisions read (defined in VulkanSoftFloat64.cpp).
#include <graph/vulkan/VulkanIndexRangeProver.h>
#include <optional>

// ── MLIR public headers ────────────────────────────────────────────────────
// Use only the stable public MLIR API headers — no internal "Detail" headers.
#include <graph/MlirContextSetup.h>
#include <mlir/IR/MLIRContext.h>
#include <mlir/IR/Diagnostics.h>
#include <mlir/IR/BuiltinAttributes.h>
#include <mlir/IR/BuiltinOps.h>
#include <mlir/IR/BuiltinTypes.h>
#include <mlir/IR/Matchers.h>
#include <mlir/IR/OwningOpRef.h>
#include <mlir/IR/SymbolTable.h>
#include <mlir/IR/Verifier.h>
#include <mlir/Parser/Parser.h>
#include <mlir/Pass/PassInstrumentation.h>
#include <mlir/Pass/PassManager.h>
#include <mlir/Transforms/Passes.h>
#include <mlir/Transforms/DialectConversion.h>

// Dialects loaded by the new lowering patterns
#include <mlir/Dialect/Linalg/IR/Linalg.h>
#include <mlir/Dialect/Arith/IR/Arith.h>
#include <mlir/Dialect/MemRef/IR/MemRef.h>
#include <mlir/Dialect/SCF/IR/SCF.h>
#include <mlir/Dialect/Func/IR/FuncOps.h>
#ifdef SD_MLIR_HAS_MATH_DIALECT
#include "mlir/Dialect/Math/IR/Math.h"
#include <mlir/Dialect/Math/Transforms/Passes.h>
#endif
#include <mlir/Dialect/Arith/Transforms/Passes.h>
#include <mlir/Transforms/GreedyPatternRewriteDriver.h>

#ifdef SD_MLIR_HAS_GPU_TO_SPIRV_PASS_HEADER
#include <mlir/Conversion/GPUToSPIRV/GPUToSPIRVPass.h>
#elif defined(SD_MLIR_HAS_GPU_TO_SPIRV_LEGACY_HEADER)
#include <mlir/Conversion/GPUToSPIRV/GPUToSPIRV.h>
#endif
#ifdef SD_MLIR_HAS_MATH_TO_SPIRV_PASS_HEADER
#include <mlir/Conversion/MathToSPIRV/MathToSPIRVPass.h>
#define SD_VULKAN_HAS_MATH_TO_SPIRV 1
#elif defined(SD_MLIR_HAS_MATH_TO_SPIRV_LEGACY_HEADER)
#include <mlir/Conversion/MathToSPIRV/MathToSPIRV.h>
#define SD_VULKAN_HAS_MATH_TO_SPIRV 1
#endif
#include <mlir/Dialect/GPU/IR/GPUDialect.h>
#include <mlir/Dialect/GPU/Transforms/Passes.h>
#include <mlir/Dialect/SPIRV/IR/SPIRVDialect.h>
#include <mlir/Dialect/SPIRV/IR/SPIRVOps.h>
#include <mlir/Dialect/SPIRV/IR/TargetAndABI.h>
#include <mlir/Dialect/SPIRV/Transforms/Passes.h>
#include <mlir/Target/SPIRV/Serialization.h>
#include <graph/kernelspec/IndexWidth.h>
#include <graph/kernelspec/SpirvTargetProfile.h>
#include <graph/kernelspec/SpirvModuleCompiler.h>
#include <graph/kernelspec/SpirvPassPipeline.h>
#include <mlir/Support/LogicalResult.h>
#include <llvm/ADT/SmallVector.h>
#include <llvm/ADT/Twine.h>
#include <llvm/Support/raw_ostream.h>
#include <llvm/Config/llvm-config.h>
#endif  // HAVE_MLIR

#include <algorithm>
#include <cstdarg>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <utility>
#include <vector>

namespace sd {
namespace graph {

// The calling thread's last compile failure (vulkanCompileFailureReason). Recorders and eager callers surface it
// in their own error message; the stderr line stays for interactive diagnosis.
std::string& vulkanCompileFailureReason() {
  thread_local std::string reason;
  return reason;
}

void vulkanRecordCompileFailure(const char* format, ...) {
  char buffer[2048];
  va_list args;
  va_start(args, format);
  std::vsnprintf(buffer, sizeof(buffer), format, args);
  va_end(args);
  vulkanCompileFailureReason() = buffer;
  sd_printf("VulkanPipelineCache: %s\n", buffer);
}

namespace {

#if defined(HAVE_MLIR) && HAVE_MLIR
// The kernelspec index-width rule (kernelspec/IndexWidth.h), read from the
// module this pipeline compiles: every memref's extents and exact strided
// reach from its static offset (stridedLayoutNeeds64BitIndex; the carriers
// are flat whole-allocation memrefs, so a view's runtime offset from the
// offsets table always lands inside that reach), and every index-typed
// literal (indexValueNeeds64Bit: launch domain bounds, row counts, baked
// strides), which a narrow module would otherwise truncate. A memref whose
// extent, stride or offset is not static, or whose layout is not strided,
// cannot be proven narrow and is wide.
bool vulkanModuleNeeds64BitIndex(mlir::ModuleOp module) {
  bool wide = false;
  auto inspect = [&](mlir::Type type) {
    auto memory = mlir::dyn_cast<mlir::MemRefType>(type);
    if (!memory || wide) return;
    llvm::SmallVector<int64_t, 4> strides;
    int64_t offset = 0;
    if (!memory.hasStaticShape() || mlir::failed(memory.getStridesAndOffset(strides, offset)) ||
        mlir::ShapedType::isDynamic(offset)) {
      wide = true;
      return;
    }
    std::vector<LongType> shape;
    std::vector<LongType> elementStrides;
    for (int dimension = 0; dimension < memory.getRank(); ++dimension) {
      if (mlir::ShapedType::isDynamic(strides[dimension])) {
        wide = true;
        return;
      }
      shape.push_back(static_cast<LongType>(memory.getDimSize(dimension)));
      elementStrides.push_back(static_cast<LongType>(strides[dimension]));
    }
    wide = kernelspec::stridedLayoutNeeds64BitIndex(shape, elementStrides, static_cast<LongType>(offset));
  };
  module.walk([&](mlir::Operation* operation) {
    if (wide) return;
    if (auto constant = mlir::dyn_cast<mlir::arith::ConstantOp>(operation)) {
      if (constant.getType().isIndex()) {
        if (auto literal = mlir::dyn_cast<mlir::IntegerAttr>(constant.getValue()))
          wide = kernelspec::indexValueNeeds64Bit(static_cast<LongType>(literal.getInt()));
      }
    }
    for (auto type : operation->getOperandTypes()) inspect(type);
    for (auto type : operation->getResultTypes()) inspect(type);
    for (auto& region : operation->getRegions()) {
      for (auto& block : region) {
        for (auto argument : block.getArguments()) inspect(argument.getType());
      }
    }
  });
  return wide;
}

// 64-bit integer division and remainder, as the Vulkan device instruction set
// gives them. NVIDIA's Vulkan driver (570.144, Ada and Ampere) miscompiles a
// chain of 64-bit OpSDiv/OpUDiv whose quotients and remainders feed further
// 64-bit arithmetic -- the mixed-radix coordinate decode every central address
// graph forms (KernelSpec positions are INT64): remainders by the same divisor
// come out equal (im2col's kh = c = kw). Signedness, OpSRem and runtime
// divisors all reproduce it; the identical SPIR-V is exact on lavapipe, and
// the 32-bit instructions are exact on NVIDIA. Each 64-bit divide or remainder
// keeps its 64-bit semantics and takes the 32-bit instruction whenever both
// operands fit it:
//   fits(a, b) ? extend(op32(trunc a, trunc b)) : op64(a, b)
// fits is, signed, both operands in [INT32_MIN, INT32_MAX] and not
// INT32_MIN / -1 (the one 32-bit overflow); unsigned, both <= UINT32_MAX. The
// select is exact for every operand pair, so no width is narrowed. An `index`
// operation is 64-bit only when the module lowers `index` to i64
// (vulkanModuleNeeds64BitIndex); it is rewritten through i64 then. When the
// range prover holds both operands inside the 32-bit range for every
// invocation (VulkanIndexRangeProver::divisionFits32), the select would
// always take its first arm, so the 32-bit instruction is the whole operation
// and no 64-bit divide is emitted.
class VulkanWideIntegerDivisionPass final
    : public mlir::PassWrapper<VulkanWideIntegerDivisionPass, mlir::OperationPass<mlir::ModuleOp>> {
 public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(VulkanWideIntegerDivisionPass)

  explicit VulkanWideIntegerDivisionPass(bool wideIndex) : wideIndex_(wideIndex) {}

  void runOnOperation() override {
    std::vector<mlir::Operation*> targets;
    getOperation().walk([&](mlir::Operation* op) {
      if (llvm::isa<mlir::arith::DivSIOp, mlir::arith::DivUIOp, mlir::arith::RemSIOp, mlir::arith::RemUIOp>(op) &&
          isWide(op->getResult(0).getType()))
        targets.push_back(op);
    });
    // Decided on the module as it stands, before any division is rewritten: the analysis is of these values, and a
    // rewrite replaces a result with an equal value.
    std::optional<VulkanIndexRangeProver> prover;
    if (!targets.empty()) prover.emplace(getOperation().getOperation());
    std::vector<char> provenNarrow;
    provenNarrow.reserve(targets.size());
    for (mlir::Operation* op : targets) provenNarrow.push_back(prover->divisionFits32(op) ? 1 : 0);
    for (size_t i = 0; i < targets.size(); ++i) expand(targets[i], provenNarrow[i] != 0);
  }

 private:
  bool wideIndex_;

  bool isWide(mlir::Type type) const {
    const mlir::Type element = mlir::getElementTypeOrSelf(type);
    if (element.isIndex()) return wideIndex_;
    auto integer = llvm::dyn_cast<mlir::IntegerType>(element);
    return integer && integer.getWidth() == 64;
  }

  static void expand(mlir::Operation* op, bool provenNarrow) {
    mlir::OpBuilder b(op);
    const mlir::Location loc = op->getLoc();
    const mlir::Type resultType = op->getResult(0).getType();
    const bool index = mlir::getElementTypeOrSelf(resultType).isIndex();
    auto shapedLike = [&](mlir::Type element) -> mlir::Type {
      if (auto shaped = llvm::dyn_cast<mlir::ShapedType>(resultType)) return shaped.clone(element);
      return element;
    };
    const mlir::Type wide = shapedLike(b.getI64Type());
    const mlir::Type narrow = shapedLike(b.getI32Type());
    const mlir::Type truth = shapedLike(b.getI1Type());
    auto constant = [&](mlir::Type type, int64_t value) -> mlir::Value {
      const mlir::IntegerAttr scalar = b.getIntegerAttr(mlir::getElementTypeOrSelf(type), value);
      if (auto shaped = llvm::dyn_cast<mlir::ShapedType>(type))
        return b.create<mlir::arith::ConstantOp>(
            loc, mlir::DenseElementsAttr::get(shaped, llvm::ArrayRef<mlir::Attribute>{scalar}));
      return b.create<mlir::arith::ConstantOp>(loc, scalar);
    };
    auto operand = [&](unsigned i) -> mlir::Value {
      const mlir::Value value = op->getOperand(i);
      return index ? mlir::Value(b.create<mlir::arith::IndexCastOp>(loc, wide, value)) : value;
    };
    const mlir::Value a = operand(0);
    const mlir::Value d = operand(1);
    const bool isSigned = llvm::isa<mlir::arith::DivSIOp, mlir::arith::RemSIOp>(op);
    auto same = [&](mlir::Value x, mlir::Value y) -> mlir::Value {
      if (llvm::isa<mlir::arith::DivSIOp>(op)) return b.create<mlir::arith::DivSIOp>(loc, x, y);
      if (llvm::isa<mlir::arith::DivUIOp>(op)) return b.create<mlir::arith::DivUIOp>(loc, x, y);
      if (llvm::isa<mlir::arith::RemSIOp>(op)) return b.create<mlir::arith::RemSIOp>(loc, x, y);
      return b.create<mlir::arith::RemUIOp>(loc, x, y);
    };

    using P = mlir::arith::CmpIPredicate;
    constexpr int64_t kMin32 = std::numeric_limits<int32_t>::min();
    constexpr int64_t kMax32 = std::numeric_limits<int32_t>::max();
    constexpr int64_t kMaxU32 = std::numeric_limits<uint32_t>::max();
    auto held = [&](mlir::Value v) -> mlir::Value {
      if (!isSigned) return b.create<mlir::arith::CmpIOp>(loc, P::ule, v, constant(wide, kMaxU32));
      return b.create<mlir::arith::AndIOp>(loc, b.create<mlir::arith::CmpIOp>(loc, P::sge, v, constant(wide, kMin32)),
                                           b.create<mlir::arith::CmpIOp>(loc, P::sle, v, constant(wide, kMax32)));
    };
    auto emitSoftwareWideDivRem = [&](mlir::OpBuilder& sb, mlir::Value x, mlir::Value y) -> mlir::Value {
      const mlir::Type i64 = sb.getI64Type();
      auto c64 = [&](int64_t v) -> mlir::Value {
        return sb.create<mlir::arith::ConstantOp>(loc, sb.getIntegerAttr(i64, v));
      };
      const mlir::Value zero = c64(0);
      const mlir::Value one = c64(1);
      const mlir::Value c63 = c64(63);
      mlir::Value ua = x;
      mlir::Value ud = y;
      mlir::Value aNeg;
      mlir::Value dNeg;
      if (isSigned) {
        aNeg = sb.create<mlir::arith::CmpIOp>(loc, P::slt, x, zero);
        dNeg = sb.create<mlir::arith::CmpIOp>(loc, P::slt, y, zero);
        ua = sb.create<mlir::arith::SelectOp>(loc, aNeg, sb.create<mlir::arith::SubIOp>(loc, zero, x), x);
        ud = sb.create<mlir::arith::SelectOp>(loc, dNeg, sb.create<mlir::arith::SubIOp>(loc, zero, y), y);
      }
      const mlir::Value c0Idx = sb.create<mlir::arith::ConstantIndexOp>(loc, 0);
      const mlir::Value c1Idx = sb.create<mlir::arith::ConstantIndexOp>(loc, 1);
      const mlir::Value c64Idx = sb.create<mlir::arith::ConstantIndexOp>(loc, 64);
      auto loop = sb.create<mlir::scf::ForOp>(
          loc, c0Idx, c64Idx, c1Idx, mlir::ValueRange{zero, zero},
          [&](mlir::OpBuilder& lb, mlir::Location lloc, mlir::Value iv, mlir::ValueRange iterArgs) {
            const mlir::Value q = iterArgs[0];
            const mlir::Value r = iterArgs[1];
            const mlir::Value iv64 = lb.create<mlir::arith::IndexCastUIOp>(lloc, i64, iv);
            const mlir::Value shift = lb.create<mlir::arith::SubIOp>(lloc, c63, iv64);
            const mlir::Value shifted = lb.create<mlir::arith::ShRUIOp>(lloc, ua, shift);
            const mlir::Value bit = lb.create<mlir::arith::AndIOp>(lloc, shifted, one);
            const mlir::Value rShifted =
                lb.create<mlir::arith::OrIOp>(lloc, lb.create<mlir::arith::ShLIOp>(lloc, r, one), bit);
            const mlir::Value ge = lb.create<mlir::arith::CmpIOp>(lloc, P::uge, rShifted, ud);
            const mlir::Value rSub = lb.create<mlir::arith::SubIOp>(lloc, rShifted, ud);
            const mlir::Value rNext = lb.create<mlir::arith::SelectOp>(lloc, ge, rSub, rShifted);
            const mlir::Value ge64 = lb.create<mlir::arith::ExtUIOp>(lloc, i64, ge);
            const mlir::Value qNext =
                lb.create<mlir::arith::OrIOp>(lloc, lb.create<mlir::arith::ShLIOp>(lloc, q, one), ge64);
            lb.create<mlir::scf::YieldOp>(lloc, mlir::ValueRange{qNext, rNext});
          });
      const bool isRem = llvm::isa<mlir::arith::RemSIOp, mlir::arith::RemUIOp>(op);
      mlir::Value out = isRem ? loop.getResult(1) : loop.getResult(0);
      if (isSigned) {
        const mlir::Value negOut = isRem ? aNeg : mlir::Value(sb.create<mlir::arith::XOrIOp>(loc, aNeg, dNeg));
        out = sb.create<mlir::arith::SelectOp>(loc, negOut, sb.create<mlir::arith::SubIOp>(loc, zero, out), out);
      }
      const mlir::Value dZero = sb.create<mlir::arith::CmpIOp>(loc, P::eq, ud, zero);
      return sb.create<mlir::arith::SelectOp>(loc, dZero, zero, out);
    };

    mlir::Value result;
    if (provenNarrow) {
      const mlir::Value low = same(b.create<mlir::arith::TruncIOp>(loc, narrow, a),
                                   b.create<mlir::arith::TruncIOp>(loc, narrow, d));
      result = isSigned ? mlir::Value(b.create<mlir::arith::ExtSIOp>(loc, wide, low))
                        : mlir::Value(b.create<mlir::arith::ExtUIOp>(loc, wide, low));
    } else if (!llvm::isa<mlir::ShapedType>(resultType)) {
      mlir::Value fits = b.create<mlir::arith::AndIOp>(loc, held(a), held(d));
      if (isSigned) {
        const mlir::Value overflow =
            b.create<mlir::arith::AndIOp>(loc, b.create<mlir::arith::CmpIOp>(loc, P::eq, a, constant(wide, kMin32)),
                                          b.create<mlir::arith::CmpIOp>(loc, P::eq, d, constant(wide, -1)));
        fits =
            b.create<mlir::arith::AndIOp>(loc, fits, b.create<mlir::arith::XOrIOp>(loc, overflow, constant(truth, 1)));
      }
      // Keep the 64-bit fallback in a separate branch with exact software division (zero 64-bit OpSDiv/OpUDiv
      // instructions in the SPIR-V module): NVIDIA's Vulkan driver miscompiles chained 64-bit OpSDiv/OpUDiv even
      // when their outputs are dead behind a SelectOp.
      auto ifOp = b.create<mlir::scf::IfOp>(loc, mlir::TypeRange{wide}, fits, /*withElseRegion=*/true);
      {
        mlir::OpBuilder::InsertionGuard guard(b);
        b.setInsertionPointToStart(ifOp.thenBlock());
        const mlir::Value low = same(b.create<mlir::arith::TruncIOp>(loc, narrow, a),
                                     b.create<mlir::arith::TruncIOp>(loc, narrow, d));
        const mlir::Value widened = isSigned ? mlir::Value(b.create<mlir::arith::ExtSIOp>(loc, wide, low))
                                             : mlir::Value(b.create<mlir::arith::ExtUIOp>(loc, wide, low));
        b.create<mlir::scf::YieldOp>(loc, widened);
        b.setInsertionPointToStart(ifOp.elseBlock());
        b.create<mlir::scf::YieldOp>(loc, emitSoftwareWideDivRem(b, a, d));
      }
      result = ifOp.getResult(0);
    } else {
      const mlir::Value low = same(b.create<mlir::arith::TruncIOp>(loc, narrow, a),
                                   b.create<mlir::arith::TruncIOp>(loc, narrow, d));
      const mlir::Value widened = isSigned ? mlir::Value(b.create<mlir::arith::ExtSIOp>(loc, wide, low))
                                           : mlir::Value(b.create<mlir::arith::ExtUIOp>(loc, wide, low));
      mlir::Value fits = b.create<mlir::arith::AndIOp>(loc, held(a), held(d));
      if (isSigned) {
        const mlir::Value overflow =
            b.create<mlir::arith::AndIOp>(loc, b.create<mlir::arith::CmpIOp>(loc, P::eq, a, constant(wide, kMin32)),
                                          b.create<mlir::arith::CmpIOp>(loc, P::eq, d, constant(wide, -1)));
        fits =
            b.create<mlir::arith::AndIOp>(loc, fits, b.create<mlir::arith::XOrIOp>(loc, overflow, constant(truth, 1)));
      }
      result = b.create<mlir::arith::SelectOp>(loc, fits, widened, same(a, d));
    }
    if (index) result = b.create<mlir::arith::IndexCastOp>(loc, resultType, result);
    op->getResult(0).replaceAllUsesWith(result);
    op->erase();
  }
};

// ADR-0160 Section 3: the entry-point-ABI attach step moved to the shared,
// flavor-parameterized graph/kernelspec/SpirvPassPipeline.{h,cpp}
// (kernelspec::addSpirvEntryPointAbiPass) so Level Zero's KERNEL-flavor
// producer uses the same compiled SHADER logic for this SHADER branch
// instead of a copy; see vulkanLowerMlirToSpirv's call site below.

// spirv-lower-abi-attrs gives every entry-point argument variable the
// (descriptor_set, binding) of its interface_var_abi, push constants
// included (verified with mlir-opt: `bind(0, N) : !spirv.ptr<..., PushConstant>`).
// Vulkan forbids DescriptorSet/Binding decorations on a PushConstant variable;
// the Block-decorated struct and its member Offset are all it needs. Strip the
// two attributes so the serializer emits a valid push-constant interface.
class VulkanPushConstantInterfacePass final
    : public mlir::PassWrapper<VulkanPushConstantInterfacePass,
                               mlir::OperationPass<mlir::spirv::ModuleOp>> {
 public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(VulkanPushConstantInterfacePass)

  void runOnOperation() override {
    getOperation().walk([](mlir::spirv::GlobalVariableOp global) {
      if (global.storageClass() != mlir::spirv::StorageClass::PushConstant) {
        return;
      }
      global.removeBindingAttr();
      global.removeDescriptorSetAttr();
    });
  }
};

std::unique_ptr<mlir::Pass> createVulkanPushConstantInterfacePass() {
  return std::make_unique<VulkanPushConstantInterfacePass>();
}

// ABI lowering uses the target maximum, while UpdateVCE deduces the actual
// minimum emitted version. Normalize interface operands only after deduction:
// before SPIR-V 1.4 an OpEntryPoint may list Input/Output variables only.
class VulkanFinalInterfacePass final
    : public mlir::PassWrapper<VulkanFinalInterfacePass,
                               mlir::OperationPass<mlir::spirv::ModuleOp>> {
 public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(VulkanFinalInterfacePass)
  void runOnOperation() override {
    auto module = getOperation();
    auto triple = module->getAttrOfType<mlir::spirv::VerCapExtAttr>("vce_triple");
    if (!triple) { signalPassFailure(); return; }
    auto version = triple.getVersion();
    if (module.getAddressingModel() == mlir::spirv::AddressingModel::PhysicalStorageBuffer64 &&
        version < mlir::spirv::Version::V_1_3) {
      const auto target = mlir::spirv::lookupTargetEnvOrDefault(module);
      if (target.getVersion() < mlir::spirv::Version::V_1_3) {
        module.emitError("physical storage buffer addressing requires SPIR-V 1.3 or newer");
        signalPassFailure();
        return;
      }
      llvm::SmallVector<mlir::spirv::Capability, 8> capabilities;
      llvm::SmallVector<mlir::spirv::Extension, 4> extensions;
      for (auto capability : triple.getCapabilities()) capabilities.push_back(capability);
      for (auto extension : triple.getExtensions()) extensions.push_back(extension);
      version = mlir::spirv::Version::V_1_3;
      module->setAttr("vce_triple", mlir::spirv::VerCapExtAttr::get(
          version, capabilities, extensions, module.getContext()));
    }
    if (version >= mlir::spirv::Version::V_1_4) return;
    std::unordered_map<std::string, mlir::spirv::StorageClass> storage;
    module.walk([&](mlir::spirv::GlobalVariableOp global) {
      storage.emplace(global->getAttrOfType<mlir::StringAttr>("sym_name").getValue().str(),
                      global.storageClass());
    });
    mlir::OpBuilder builder(module.getContext());
    module.walk([&](mlir::spirv::EntryPointOp entry) {
      llvm::SmallVector<mlir::Attribute, 8> interfaces;
      if (auto old = entry->getAttrOfType<mlir::ArrayAttr>("interface")) {
        for (auto item : old) {
          auto name = mlir::cast<mlir::FlatSymbolRefAttr>(item).getValue().str();
          auto found = storage.find(name);
          if (found != storage.end() &&
              (found->second == mlir::spirv::StorageClass::Input ||
               found->second == mlir::spirv::StorageClass::Output)) interfaces.push_back(item);
        }
      }
      entry->setAttr("interface", builder.getArrayAttr(interfaces));
    });
  }
};

// The SPIR-V fixed-array type stores its length in an unsigned 32-bit field,
// independent of the index-arithmetic width. Preserve the kernel's static
// stride/offset constants, but expose its global memref arguments as runtime
// arrays before that type conversion can narrow a large storage span.
class VulkanRuntimeStoragePass final
    : public mlir::PassWrapper<VulkanRuntimeStoragePass, mlir::OperationPass<mlir::ModuleOp>> {
 public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(VulkanRuntimeStoragePass)
  void runOnOperation() override {
    auto module = getOperation();
    mlir::OpBuilder builder(module.getContext());
    module.walk([&](mlir::gpu::GPUFuncOp kernel) {
      if (!kernel.isKernel()) return;
      llvm::SmallVector<mlir::Type, 16> arguments(kernel.getFunctionType().getInputs());
      for (unsigned i = 0; i < arguments.size(); ++i) {
        auto memory = mlir::dyn_cast<mlir::MemRefType>(arguments[i]);
        if (!memory || !memory.hasStaticShape() || memory.getRank() == 0) continue;
        llvm::SmallVector<int64_t, 4> strides;
        int64_t offset = 0;
        if (mlir::failed(memory.getStridesAndOffset(strides, offset)) ||
            mlir::ShapedType::isDynamic(offset) ||
            llvm::any_of(strides, [](int64_t stride) { return mlir::ShapedType::isDynamic(stride); })) {
          kernel.emitError("physical runtime buffer needs statically resolved strides and offset");
          signalPassFailure();
          return;
        }
        // All dimensions used by the loop schedule are already static. Fold
        // any residual dim operation before changing the storage type only.
        llvm::SmallVector<mlir::memref::DimOp, 4> dimensions;
        kernel.walk([&](mlir::memref::DimOp dim) {
          if (dim.getSource() == kernel.getArgument(i)) dimensions.push_back(dim);
        });
        for (auto dim : dimensions) {
          auto index = dim.getConstantIndex();
          if (!index || *index < 0 || *index >= memory.getRank()) {
            dim.emitError("physical runtime buffer has an unresolved dimension query");
            signalPassFailure();
            return;
          }
          builder.setInsertionPoint(dim);
          auto extent = builder.create<mlir::arith::ConstantIndexOp>(dim.getLoc(), memory.getDimSize(*index));
          dim.getResult().replaceAllUsesWith(extent.getResult());
          dim.erase();
        }
        llvm::SmallVector<int64_t, 4> shape(memory.getShape());
        shape[0] = mlir::ShapedType::kDynamic;
        arguments[i] = mlir::MemRefType::get(shape, memory.getElementType(),
            mlir::StridedLayoutAttr::get(module.getContext(), offset, strides), memory.getMemorySpace());
        kernel.getArgument(i).setType(arguments[i]);
      }
      kernel.setFunctionType(builder.getFunctionType(arguments, kernel.getFunctionType().getResults()));
      // Keep the host launch signature valid without changing the carrier's
      // static shape metadata, which still defines all address arithmetic.
      module.walk([&](mlir::gpu::LaunchFuncOp launch) {
        auto* target = mlir::SymbolTable::lookupNearestSymbolFrom(launch, launch.getKernel());
        if (target != kernel.getOperation()) return;
        llvm::SmallVector<mlir::Value, 16> operands(launch.getKernelOperands());
        builder.setInsertionPoint(launch);
        for (unsigned i = 0; i < operands.size(); ++i) {
          if (operands[i].getType() != arguments[i])
            operands[i] = builder.create<mlir::memref::CastOp>(launch.getLoc(), arguments[i], operands[i]);
        }
        launch.getKernelOperandsMutable().assign(operands);
      });
    });
  }
};

constexpr llvm::StringLiteral kVulkanAddressBindingsAttr = "nd4j.logical_buffer_bindings";

// Shader arguments remain typed pointers. One small logical StorageBuffer
// carries their physical addresses, so neither a descriptor range nor the
// push-constant size bounds the tensor. Pointer-valued struct members also
// avoid requiring shaderInt64 merely to transport an opaque 64-bit address.
class VulkanPhysicalStorageInterfacePass final
    : public mlir::PassWrapper<VulkanPhysicalStorageInterfacePass,
                               mlir::OperationPass<mlir::spirv::ModuleOp>> {
 public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(VulkanPhysicalStorageInterfacePass)

  void runOnOperation() override {
    auto module = getOperation();
    auto* context = module.getContext();
    llvm::SmallVector<mlir::spirv::GlobalVariableOp, 16> resources;
    module.walk([&](mlir::spirv::GlobalVariableOp global) {
      if (global.storageClass() == mlir::spirv::StorageClass::StorageBuffer)
        resources.push_back(global);
    });
    if (resources.empty()) {
      // A real empty kernel has no addresses to transport. Retain its exact
      // zero-descriptor ABI even when the module requests physical storage.
      module->setAttr(kVulkanAddressBindingsAttr,
                      mlir::DenseI64ArrayAttr::get(context, llvm::ArrayRef<int64_t>{}));
      module->setAttr("addressing_model", mlir::spirv::AddressingModelAttr::get(
          context, mlir::spirv::AddressingModel::PhysicalStorageBuffer64));
      return;
    }
    if (resources.size() > std::numeric_limits<uint32_t>::max() / 8u) {
      module.emitError("invalid physical buffer-address interface size");
      signalPassFailure();
      return;
    }
    auto bindingOf = [](mlir::spirv::GlobalVariableOp global) {
      return global->getAttrOfType<mlir::IntegerAttr>("binding");
    };
    for (auto resource : resources) {
      auto binding = bindingOf(resource);
      auto set = resource->getAttrOfType<mlir::IntegerAttr>("descriptor_set");
      if (!binding || binding.getInt() < 0 || !set || set.getInt() != 0) {
        resource.emitError("physical buffer address requires a set-zero buffer binding");
        signalPassFailure();
        return;
      }
    }
    llvm::sort(resources, [&](auto a, auto b) { return bindingOf(a).getInt() < bindingOf(b).getInt(); });
    llvm::SmallVector<int64_t, 16> logicalBindings;
    llvm::SmallVector<mlir::Type, 16> pointers;
    llvm::SmallVector<uint32_t, 16> offsets;
    std::unordered_map<std::string, unsigned> members;
    for (unsigned i = 0; i < resources.size(); ++i) {
      auto resource = resources[i];
      const auto binding = bindingOf(resource).getInt();
      if (!logicalBindings.empty() && logicalBindings.back() == binding) {
        resource.emitError("duplicate physical buffer binding");
        signalPassFailure();
        return;
      }
      logicalBindings.push_back(binding);
      auto oldPointer = mlir::cast<mlir::spirv::PointerType>(resource.getType());
      pointers.push_back(mlir::spirv::PointerType::get(
          oldPointer.getPointeeType(), mlir::spirv::StorageClass::PhysicalStorageBuffer));
      offsets.push_back(i * 8u);
      members.emplace(resource->getAttrOfType<mlir::StringAttr>("sym_name").getValue().str(), i);
    }
    module->setAttr(kVulkanAddressBindingsAttr,
                    mlir::DenseI64ArrayAttr::get(context, logicalBindings));
    module->setAttr("addressing_model", mlir::spirv::AddressingModelAttr::get(
        context, mlir::spirv::AddressingModel::PhysicalStorageBuffer64));

    auto physicalType = [&](mlir::Type type) -> mlir::Type {
      auto pointer = mlir::dyn_cast<mlir::spirv::PointerType>(type);
      if (pointer && pointer.getStorageClass() == mlir::spirv::StorageClass::StorageBuffer)
        return mlir::spirv::PointerType::get(pointer.getPointeeType(),
                                            mlir::spirv::StorageClass::PhysicalStorageBuffer);
      return type;
    };
    // Propagate the new storage class through AccessChain/Phi/Select and any
    // helper-function pointer arguments, before inserting the logical table.
    module.walk([&](mlir::Operation* operation) {
      for (auto result : operation->getResults()) result.setType(physicalType(result.getType()));
      for (auto& region : operation->getRegions()) {
        for (auto& block : region) {
          for (auto argument : block.getArguments()) argument.setType(physicalType(argument.getType()));
        }
      }
      if (auto function = mlir::dyn_cast<mlir::spirv::FuncOp>(operation)) {
        auto type = function->getAttrOfType<mlir::TypeAttr>("function_type").getValue();
        auto signature = mlir::cast<mlir::FunctionType>(type);
        llvm::SmallVector<mlir::Type, 8> inputs, outputs;
        for (auto input : signature.getInputs()) inputs.push_back(physicalType(input));
        for (unsigned i = 0; i < inputs.size(); ++i) {
          auto pointer = mlir::dyn_cast<mlir::spirv::PointerType>(inputs[i]);
          if (pointer && pointer.getStorageClass() == mlir::spirv::StorageClass::PhysicalStorageBuffer)
            function.setArgAttr(i, "spirv.decoration", mlir::spirv::DecorationAttr::get(
                context, mlir::spirv::Decoration::Aliased));
        }
        for (auto output : signature.getResults()) outputs.push_back(physicalType(output));
        function->setAttr("function_type", mlir::TypeAttr::get(
            mlir::FunctionType::get(context, inputs, outputs)));
      }
    });

    mlir::OpBuilder builder(context);
    builder.setInsertionPointToStart(&module->getRegion(0).front());
    auto tableType = mlir::spirv::StructType::get(pointers, offsets);
    auto tablePointer = mlir::spirv::PointerType::get(tableType, mlir::spirv::StorageClass::StorageBuffer);
    const std::string tableName = "nd4j_buffer_address_table";
    if (mlir::SymbolTable::lookupSymbolIn(module, tableName)) {
      module.emitError("reserved buffer-address table symbol is already present");
      signalPassFailure();
      return;
    }
    auto table = builder.create<mlir::spirv::GlobalVariableOp>(
        module.getLoc(), tablePointer, tableName, 0u, 0u);
    llvm::SmallVector<mlir::spirv::AddressOfOp, 16> uses;
    module.walk([&](mlir::spirv::AddressOfOp address) {
      auto name = address->getAttrOfType<mlir::FlatSymbolRefAttr>("variable");
      if (name && members.count(name.getValue().str())) uses.push_back(address);
    });
    for (auto address : uses) {
      const auto name = address->getAttrOfType<mlir::FlatSymbolRefAttr>("variable").getValue().str();
      const unsigned member = members.at(name);
      builder.setInsertionPoint(address);
      auto root = builder.create<mlir::spirv::AddressOfOp>(address.getLoc(), table);
      auto index = builder.create<mlir::spirv::ConstantOp>(
          address.getLoc(), builder.getI32Type(), builder.getI32IntegerAttr(member));
      auto field = builder.create<mlir::spirv::AccessChainOp>(
          address.getLoc(), root.getResult(), mlir::ValueRange{index.getResult()});
      auto pointer = builder.create<mlir::spirv::LoadOp>(address.getLoc(), field.getResult());
      address.getResult().replaceAllUsesWith(pointer.getResult());
      address.erase();
    }
    module.walk([&](mlir::spirv::EntryPointOp entry) {
      llvm::SmallVector<mlir::Attribute, 16> interfaces;
      if (auto old = entry->getAttrOfType<mlir::ArrayAttr>("interface")) {
        for (auto item : old) {
          auto name = mlir::cast<mlir::FlatSymbolRefAttr>(item);
          if (!members.count(name.getValue().str())) interfaces.push_back(item);
        }
      }
      interfaces.push_back(mlir::FlatSymbolRefAttr::get(context, tableName));
      entry->setAttr("interface", builder.getArrayAttr(interfaces));
    });
    for (auto resource : resources) resource.erase();

    // Physical loads/stores must carry an explicit alignment promise. One byte
    // is valid for every view; retain a stronger existing promise when present.
    auto align = [&](mlir::Operation* operation, llvm::StringRef accessName, llvm::StringRef alignmentName) {
      uint32_t flags = 0;
      if (auto old = operation->getAttrOfType<mlir::spirv::MemoryAccessAttr>(accessName))
        flags = static_cast<uint32_t>(old.getValue());
      flags |= static_cast<uint32_t>(mlir::spirv::MemoryAccess::Aligned);
      operation->setAttr(accessName, mlir::spirv::MemoryAccessAttr::get(
          context, static_cast<mlir::spirv::MemoryAccess>(flags)));
      if (!operation->getAttr(alignmentName)) operation->setAttr(alignmentName, builder.getI32IntegerAttr(1));
    };
    module.walk([&](mlir::Operation* operation) {
      if (llvm::isa<mlir::spirv::LoadOp, mlir::spirv::StoreOp, mlir::spirv::CopyMemoryOp>(operation)) {
        auto pointer = mlir::dyn_cast<mlir::spirv::PointerType>(operation->getOperand(0).getType());
        if (pointer && pointer.getStorageClass() == mlir::spirv::StorageClass::PhysicalStorageBuffer)
          align(operation, "memory_access", "alignment");
        if (llvm::isa<mlir::spirv::CopyMemoryOp>(operation)) {
          auto source = mlir::dyn_cast<mlir::spirv::PointerType>(operation->getOperand(1).getType());
          if (source && source.getStorageClass() == mlir::spirv::StorageClass::PhysicalStorageBuffer)
            align(operation, "source_memory_access", "source_alignment");
        }
      }
    });
  }
};

// Byte size of a push-constant block lowered from one scalar argument: the
// pointee struct's members are scalars at explicit offsets. Returns 0 for any
// other shape (which the attach pass never produces).
uint32_t vulkanPushConstantBlockBytes(mlir::spirv::GlobalVariableOp global) {
  auto pointer = llvm::dyn_cast<mlir::spirv::PointerType>(global.getType());
  auto block = pointer == nullptr
                   ? mlir::spirv::StructType{}
                   : llvm::dyn_cast<mlir::spirv::StructType>(
                         pointer.getPointeeType());
  if (!block || !block.hasOffset()) return 0;
  uint64_t bytes = 0;
  for (uint32_t member = 0; member < block.getNumElements(); ++member) {
    mlir::Type type = block.getElementType(member);
    if (!type.isIntOrFloat()) return 0;
    bytes = std::max<uint64_t>(
        bytes, block.getMemberOffset(member) + type.getIntOrFloatBitWidth() / 8);
  }
  return bytes > std::numeric_limits<uint32_t>::max()
             ? 0u
             : static_cast<uint32_t>(bytes);
}

// ADR-0160 Section 3: the rank-0/all-zero-stride view-offset fix moved to
// the shared graph/kernelspec/SpirvPassPipeline.{h,cpp}
// (kernelspec::createSpirvRankZeroViewOffsetPass) -- it is a flavor-agnostic
// fix for a generic MLIR MemRefType -> SPIR-V conversion defect, not a
// Vulkan-specific one, so Level Zero's KERNEL-flavor producer uses the same
// compiled pass instead of a copy; see vulkanLowerMlirToSpirv's call site
// below for the unchanged insertion point (immediately before
// addGpuOutliningPasses).

// ── BF16 storage legalization ───────────────────────────────────────────────
// BF16 follows the Triton contract: carriers and VulkanOpLowerings keep the
// native bf16 element type (memref<...xbf16>), compute is promoted to f32
// (loadAsAccumulator/convertFloat), and the result is rounded at the store.
// Vulkan has no portable bf16 arithmetic or storage type, and GPUToSPIRV widens
// bf16 scalars to f32, so before outlining the shared bf16 software lowering
// (mlir/passes/BFloat16Storage.h, also run by the CPU JIT) promotes bf16
// compute to f32, stores every bf16 value as its raw 16-bit pattern, and
// expands the roundings into integer bit operations. The resulting kernel
// needs only Int16 + StorageBuffer16BitAccess, which is exactly the gate
// vulkanDeviceProfile's storage list applies to BFLOAT16 (a device without it
// packs the half-words, STORAGE16_PACKED). Besides memory traffic and
// structural control flow, a subgroup shuffle only moves bits.
//
// ── HALF (f16) storage legalization ─────────────────────────────────────────
// HALF has the same contract (f16 carriers, f32 compute, RNE store). Where the
// device's HALF is not native (vulkanNativeHalfStorage: no shaderFloat16, or no
// storageBuffer16BitAccess) every f16 value of the module is held as its raw
// 16-bit code (TypeLegalization::FP16_WIDEN_NARROW, ADR-0184): the same shared
// lowering stores it as i16 and expands every extf / truncf into the central
// integer compositions (kernelspec::populateHalfBitsConversionPatterns,
// ConversionCompositions.h), which are native float16's conversions bit for
// bit, so no f16 value or memref reaches SPIR-V. The bit mover is the same: kernelspec::spirvSubgroupBitMover, the one
// every SPIR-V producer passes (addSpirvLegalizationPasses).

#endif  // HAVE_MLIR

}  // namespace

// ── Private helpers ──────────────────────────────────────────────────────────

#if defined(HAVE_MLIR) && HAVE_MLIR
namespace {

// Limits of every canonicalizer in the Vulkan SPIR-V pipeline. MLIR's greedy driver counts one rewrite per applied
// pattern and enforces the rewrite limit on each drain of its worklist, so a canonicalizer applies at most
// kCanonicalizeMaxIterations * kCanonicalizeMaxRewritesPerIteration patterns before its pass fails. A converging
// module needs rewrites in proportion to its operation count; the per-drain limit is several times the SPIR-V word
// count of the largest kernels in the disk cache, so only a cyclic pattern set reaches it. The iteration limit is
// the stock pass's default of 10 plus headroom for rewrites that cascade across worklist rebuilds.
constexpr int64_t kCanonicalizeMaxIterations = 16;
constexpr int64_t kCanonicalizeMaxRewritesPerIteration = int64_t{1} << 20;

// Longest MLIR diagnostic text carried in a failure reason. The reason is formatted into a fixed buffer
// (recordCompileFailure) and embedded again by acquire, so the failing pass, the module digest and its path come
// first and the diagnostic is cut here.
constexpr size_t kMaxReportedDiagnosticChars = 700;

// What one pass-manager run records about its own failure. The canonicalizers are identical stock passes, so each is
// registered with the pipeline stage it runs at.
struct PipelineTrace {
  std::vector<std::pair<const mlir::Pass*, const char*>> canonicalizers;
  std::string failedPass;  // first pass the pass manager reported as failed, with its stage for a canonicalizer
  bool failedPassIsCanonicalizer = false;
  size_t errorDiagnostics = 0;  // error-severity diagnostics emitted during the run
};

// The pass manager reports a failure for the innermost pass first and then for every adaptor pass enclosing it, and
// serializes the callbacks (PassInstrumentor), so the first report names the pass that failed. A verifier rejection
// of a pass's result is reported against that pass.
class FailedPassRecorder final : public mlir::PassInstrumentation {
 public:
  explicit FailedPassRecorder(PipelineTrace& trace) : trace_(trace) {}

  void runAfterPassFailed(mlir::Pass* pass, mlir::Operation*) override {
    if (!trace_.failedPass.empty()) return;
    llvm::StringRef name = pass->getArgument();
    if (name.empty()) name = pass->getName();
    trace_.failedPass = name.str();
    for (const auto& canonicalizer : trace_.canonicalizers) {
      if (canonicalizer.first != pass) continue;
      trace_.failedPass += std::string(" (stage: ") + canonicalizer.second + ")";
      trace_.failedPassIsCanonicalizer = true;
    }
  }

 private:
  PipelineTrace& trace_;
};

// Adds a canonicalizer that fails the pipeline when its greedy rewrite does not reach a fixed point within the limits
// above. The stock pass reports non-convergence only when its test-convergence option is set (Passes.td), and option
// parsing leaves every other option at the value the config constructor gave it.
bool addBoundedCanonicalizer(mlir::OpPassManager& pm, PipelineTrace& trace, const char* stage) {
  // GreedyRewriteConfig's own defaults differ from the stock pass's options (Passes.td: top-down seeding, Normal
  // region simplification); setting them keeps the rewrite order and the output of the unbounded pass.
  mlir::GreedyRewriteConfig config;
  config.setUseTopDownTraversal(true);
  config.setRegionSimplificationLevel(mlir::GreedySimplifyRegionLevel::Normal);
  config.setMaxIterations(kCanonicalizeMaxIterations);
  config.setMaxNumRewrites(kCanonicalizeMaxRewritesPerIteration);
  std::unique_ptr<mlir::Pass> canonicalizer = mlir::createCanonicalizerPass(config);
  if (mlir::failed(canonicalizer->initializeOptions("test-convergence=true", [&](const llvm::Twine& message) {
        vulkanRecordCompileFailure("canonicalizer (stage: %s): convergence testing could not be enabled: %s", stage,
                             message.str().c_str());
        return mlir::failure();
      })))
    return false;
  trace.canonicalizers.emplace_back(canonicalizer.get(), stage);
  pm.addPass(std::move(canonicalizer));
  return true;
}

// Describes a failed pass pipeline on `result`: the failing pass and the reason. The artifact layer records the
// failure and keeps the failing input module (VulkanPipelineCache::mlirToSpirv): the lowering writes no files.
void describePipelineFailure(const PipelineTrace& trace, const std::string& diagnostics, VulkanSpirvModule& result) {
  const std::string passName = trace.failedPass.empty() ? std::string("<none reported>") : trace.failedPass;

  std::string reason;
  if (trace.failedPassIsCanonicalizer && trace.errorDiagnostics == 0) {
    // A canonicalizer run with test-convergence fails without an error diagnostic only when it did not converge.
    reason = "the greedy rewrite did not reach a fixed point within " + std::to_string(kCanonicalizeMaxIterations) +
             " iterations of at most " + std::to_string(kCanonicalizeMaxRewritesPerIteration) +
             " pattern rewrites per iteration";
  } else if (diagnostics.empty()) {
    reason = "no diagnostic";
  } else if (diagnostics.size() > kMaxReportedDiagnosticChars) {
    reason = diagnostics.substr(0, kMaxReportedDiagnosticChars) + "...";
  } else {
    reason = diagnostics;
  }

  result = VulkanSpirvModule{};
  result.pipelineFailed = true;
  result.failedPass = passName;
  result.failureReason = reason;
}

}  // namespace
#endif  // HAVE_MLIR

VulkanSpirvModule vulkanLowerMlirToSpirv(
    const std::string& mlirModuleStr, uint32_t pushConstantBytes, const VulkanDeviceCaps& caps) {
#if defined(HAVE_MLIR) && HAVE_MLIR
  // The shared compiler owns dialect registration, diagnostics, parsing, and
  // the MLIR context. The Vulkan-specific passes and ABI checks below remain
  // this SHADER producer's contract.
  kernelspec::SpirvModuleCompiler compiler(mlirModuleStr);
  if (!compiler.valid()) {
    sd_printf("VulkanPipelineCache: failed to parse MLIR module:\n%s\n",
              mlirModuleStr.c_str());
    vulkanRecordCompileFailure("MLIR parse failed: %s",
                         compiler.diagnostics().c_str());
    return {};
  }
  mlir::MLIRContext& ctx = compiler.context();
  mlir::OwningOpRef<mlir::ModuleOp>& moduleOp = compiler.module();

  const bool physicalInterface = (*moduleOp)->hasAttr("nd4j.buffer_device_address");
  const bool use64BitIndex = vulkanModuleNeeds64BitIndex(*moduleOp);
  if (use64BitIndex && !caps.int64) {
    vulkanRecordCompileFailure("kernel addressing exceeds 32-bit indices but the logical device has no shaderInt64");
    return {};
  }

  // Describe the exact contract enabled on this logical device. Vulkan 1.0,
  // 1.1, and 1.2 admit SPIR-V 1.0, 1.3, and 1.5 respectively. Optional numeric
  // capabilities are present only when VulkanDeviceContext enabled the matching
  // feature in VkDeviceCreateInfo; the compiler may not assume more than that.
  mlir::spirv::Version targetVersion = mlir::spirv::Version::V_1_0;
  if (caps.apiVersion >= VK_API_VERSION_1_2) {
    targetVersion = mlir::spirv::Version::V_1_5;
  } else if (caps.apiVersion >= VK_API_VERSION_1_1) {
    targetVersion = mlir::spirv::Version::V_1_3;
  }

  // The flavor-independent SPIR-V target-env builder (kernelspec/
  // SpirvTargetProfile.h): Level Zero's Kernel-flavor compile populates the
  // same struct with flavor=KERNEL instead of duplicating this capability/
  // extension logic. Same caps.* inputs, same push order as the pre-refactor
  // inline construction -- this produces a bit-for-bit identical
  // capability/extension list and TargetEnvAttr for Vulkan.
  kernelspec::SpirvTargetProfile spirvProfile;
  spirvProfile.flavor = kernelspec::SpirvFlavor::SHADER;
  spirvProfile.version = targetVersion;
  spirvProfile.fp16 = caps.fp16;
  spirvProfile.fp64 = caps.fp64;
  spirvProfile.int8 = caps.int8;
  spirvProfile.int16 = caps.int16;
  spirvProfile.int64 = caps.int64;
  // StorageBuffer16BitAccess only where a shader can use it (a 16-bit type to load into: shaderInt16 or shaderFloat16);
  // the bare feature bit declares a capability no value can be named for, so the half-words pack into 32-bit words
  // exactly as without the feature. The DeviceProfile's STORAGE16 capability is the same predicate.
  spirvProfile.storage16 = vulkanUsable16BitStorage(caps);
  constexpr uint32_t kShuffleOps = VK_SUBGROUP_FEATURE_BASIC_BIT | VK_SUBGROUP_FEATURE_SHUFFLE_BIT;
  spirvProfile.subgroupShuffle = targetVersion >= mlir::spirv::Version::V_1_3 && caps.subgroupSize > 0 &&
                                 (caps.subgroupSupportedStages & VK_SHADER_STAGE_COMPUTE_BIT) != 0 &&
                                 (caps.subgroupSupportedOperations & kShuffleOps) == kShuffleOps;
  spirvProfile.subgroupSize = caps.subgroupSize;
  spirvProfile.denormPreserveMask = caps.denormPreserveMask;
  spirvProfile.hardwareDenormPreserveMask = caps.hardwareDenormPreserveMask;
  spirvProfile.hardwareDenormPreserveOps = caps.hardwareDenormPreserveOps;
  spirvProfile.signedZeroInfNanPreserveMask = caps.signedZeroInfNanPreserveMask;
  spirvProfile.physicalStorageBufferAddresses = physicalInterface;
  if (!compiler.setTargetProfile(spirvProfile)) {
    vulkanRecordCompileFailure("SPIR-V target profile could not be applied");
    return {};
  }

  // ── Pass pipeline ──────────────────────────────────────────────────────────
  //
  // Stage 1 — nd4j VulkanOpLowerings: the recorder's RowDispatch carrier →
  //   GPU/SCF/Arith through Vulkan's translation tables. Applied as a partial
  //   conversion so every op it does not own is left for Stage 2.
  //
  // Stage 2 — Standard high-level to SPIR-V conversions.
  //   Arith, MemRef, SCF, Func, Math → SPIR-V dialect ops.
  //   GPU dialect → SPIR-V entry-point structure.
  //
  // Stage 3 — SPIR-V cleanup.
  //   LowerABIAttributes + UpdateVCE ensure the SPIR-V module declares the
  //   correct capabilities and extensions for the target Vulkan version.
  //
  // Stage 4 — Final canonicalisation.
  //
  // FindMLIR validates this complete GPU-to-SPIR-V pipeline at configure time;
  // an incomplete package is rejected before any backend source is compiled.

  // The emission-oracle tape of this lowering (ADR-0192 section 4). Bound before the op-lowering pass is created:
  // the pass captures the bound tape and rebinds it on whichever thread the pass manager runs it.
  kernelspec::EmissionOracleTape oracleTape;
  kernelspec::EmissionOracleScope bindOracleTape(&oracleTape);

  PipelineTrace trace;
  mlir::PassManager pm(&ctx);
  // Running MLIR's verifier after every pass in a ~20-pass pipeline costs ~3.4% of total CPU time; verify once
  // after the pipeline finishes unless COMPILE diagnostics are active (where per-pass blame is useful).
  const bool perPassVerify = dspDiagEnabled(DSP_DIAG_COMPILE);
  pm.enableVerifier(perPassVerify);
  pm.addInstrumentation(std::make_unique<FailedPassRecorder>(trace));

  // ── Stage 1: VulkanOpLowerings (our custom patterns) ─────────────────────
  // createVulkanOpLoweringPass() wraps populateVulkanLoweringPatterns() in an
  // OperationPass<ModuleOp> that uses applyPartialConversion.
  // Propagate driver-declared FP32 denorm preservation (already hashed in the
  // SPIR-V disk cache key via caps.denormPreserveMask) so custom Vulkan
  // lowerings skip dead S_126 subnormal guard branches on HW-denorm GPUs
  // (e.g. ARM Mali-G715), avoiding register-file occupancy cliffs.
  if ((spirvProfile.denormPreserveMask & 0x2u) != 0) {
    (*moduleOp)->setAttr("nd4j.vulkan_hw_f32_denorm", mlir::UnitAttr::get(&ctx));
  }
  pm.addPass(sd::graph::createVulkanOpLoweringPass());
  // ── Legalization (ADR-0191 phase 7): the one sequence every SPIR-V producer runs, decided by spirvProfile alone
  // (addSpirvLegalizationPasses, VulkanOpLowerings.h). The profile carries caps.fp16 / fp64 / int64 and the RAW
  // float-controls masks, and fp16 && storage16 is vulkanNativeHalfStorage(caps), so the passes and their order are the
  // ones this pipeline ran inline before:
  //   - SHADER always expands the f64 math GLSL.std.450 / MathToSPIRV have no form for (VulkanF64Math.cpp);
  //   - without shaderFloat64 every f64 value is exact soft binary64 (ADR-0178 Phase 4a), without shaderInt64 every
  //     64-bit integer is its (low, high) 32-bit word pair (ADR-0184, TypeLegalization::INT64_WORD_PAIR);
  //   - Vulkan's own step: every 64-bit integer divide / remainder takes the 32-bit device instruction whenever its
  //     operands fit, before the cleanup folds the guards of constant divisors;
  //   - bf16 software lowering (a module carrying bf16), half software lowering (HALF not native);
  //   - uniform subnormals (ADR-0177 amendment) for the hardware widths whose DenormPreserve bit is clear;
  //   - the FLOAT32 <-> DOUBLE legalization unless f32 subnormals are preserved (bit 0x2: the RTX 4090 sets 0x1 but
  //     clears 0x2, proc-12007), and the HALF <-> FLOAT32 one unless both legs are exact natively (proc-12017).
  // Each cleanup is the bounded canonicalizer (registered with its stage in the trace) and CSE.
  SpirvLegalizationStage legalization;
  legalization.producer = "Vulkan";
  legalization.cleanup = [&trace](mlir::OpPassManager& stagePm, const char* stage) {
    if (!addBoundedCanonicalizer(stagePm, trace, stage)) return false;
    stagePm.addPass(mlir::createCSEPass());
    return true;
  };
  legalization.afterIntegerLegalization = [use64BitIndex](mlir::OpPassManager& stagePm) {
    stagePm.addPass(std::make_unique<VulkanWideIntegerDivisionPass>(use64BitIndex));
  };
  if (!addSpirvLegalizationPasses(pm, *moduleOp, spirvProfile, legalization)) return {};

  // ── Stage 2: outline the GPU kernel and lower it to SPIR-V ───────────────
  // VulkanOpLowerings emits one gpu.launch per carrier stage. The official
  // outlining pass captures its operands in gpu.func. GPUToSPIRV requires an
  // explicit entry-point ABI, then performs the arith/memref/SCF conversions
  // inside that kernel while creating spirv.module. Mapping memory spaces is
  // required for Vulkan storage-buffer descriptor bindings.
  pm.addPass(kernelspec::createSpirvRankZeroViewOffsetPass());
  kernelspec::SpirvModuleCompiler::addGpuOutliningPasses(pm);
  kernelspec::addSpirvEntryPointAbiPass(pm, kernelspec::SpirvFlavor::SHADER);
  if (physicalInterface) pm.addPass(std::make_unique<VulkanRuntimeStoragePass>());
  if (!kernelspec::SpirvModuleCompiler::addGpuToSpirvPasses(
          pm, use64BitIndex, [](const std::string& message) {
            vulkanRecordCompileFailure("64-bit GPU index conversion: %s",
                                 message.c_str());
          }))
    return {};

  // ── Stage 3: SPIR-V cleanup ───────────────────────────────────────────────
  // MLIR 20 removed buildSPIRVModulePassPipeline + PassPipelineOptions.
  // Add its two constituent passes directly:
  //   1. LowerABIAttributes — lowers spirv ABI attributes to spec constants / variables
  //   2. UpdateVCE         — updates spirv module capabilities/extensions for target
  kernelspec::SpirvModuleCompiler::addSpirvLowerAbiPass(pm);
  pm.addNestedPass<mlir::spirv::ModuleOp>(
      createVulkanPushConstantInterfacePass());
  if (physicalInterface) {
    pm.addNestedPass<mlir::spirv::ModuleOp>(
        std::make_unique<VulkanPhysicalStorageInterfacePass>());
  }
  kernelspec::SpirvModuleCompiler::addSpirvUpdateVcePass(pm);
  pm.addNestedPass<mlir::spirv::ModuleOp>(std::make_unique<VulkanFinalInterfacePass>());

  // ── Stage 4: Final canonicalisation ──────────────────────────────────────
  // On the converted spirv.module only. GPUToSPIRV (SHADER flavor) converts a clone of each gpu.module, inserted
  // before the original, and keeps the original arith gpu.module (GPUToSPIRVPass.cpp:94-109). Nothing after this
  // stage reads that copy: the result walk below serializes the spirv.module. A root-anchored canonicalize also
  // re-walked the retained arith copy in its trivially-dead checks (INC-f2a0141a3c8c). Anchoring is the same as for
  // the nested spirv passes above.
  {
    mlir::OpPassManager& spirvModulePm = pm.nest<mlir::spirv::ModuleOp>();
    if (!addBoundedCanonicalizer(spirvModulePm, trace, "Stage 4 final canonicalisation")) return {};
    spirvModulePm.addPass(mlir::createCSEPass());
  }

  // COMPILE diagnostics at FULL level stream the exact module each
  // canonicalize pass receives to stderr as it starts, so a canonicalization
  // that does not converge (its pass then fails the pipeline) leaves the
  // input of that stage in the log; the failure report carries only the
  // module the pipeline started from.
  if (dspDiagEnabled(DSP_DIAG_COMPILE) && dspDiagLevel() == DSP_LEVEL_FULL) {
    pm.enableIRPrinting([](mlir::Pass* pass, mlir::Operation*) { return pass->getArgument() == "canonicalize"; },
                        [](mlir::Pass*, mlir::Operation*) { return false; }, false, false, false, llvm::errs());
  }

  // Counts this run's error diagnostics for the failure report. Returning failure hands every diagnostic on to the
  // compiler's handler, which keeps recording all of them.
  mlir::ScopedDiagnosticHandler errorCounter(&ctx, [&trace](mlir::Diagnostic& diagnostic) {
    if (diagnostic.getSeverity() == mlir::DiagnosticSeverity::Error) ++trace.errorDiagnostics;
    return mlir::failure();
  });

  if (mlir::failed(pm.run(*moduleOp)) || (!perPassVerify && mlir::failed(mlir::verify(*moduleOp)))) {
    VulkanSpirvModule failed;
    describePipelineFailure(trace, compiler.diagnostics(), failed);
    moduleOp->dump();
    return failed;
  }

  // Read the descriptor ABI from the lowered SPIR-V module itself. The same
  // GlobalVariable operations are serialized into the shader, so the Vulkan
  // layout cannot drift from the compiled entry-point interface.
  VulkanSpirvModule result;
  bool foundModule = false;
  bool interfaceValid = true;
  moduleOp->walk([&](mlir::spirv::ModuleOp spvModule) {
    if (foundModule) return;  // Exactly one kernel module is expected.
    foundModule = true;

    // fdlibm's hi/lo reductions and TwoSum residuals require separately
    // rounded operations. arith fastmath=none does NOT prohibit a Vulkan
    // driver from contracting/reassociating the serialized SPIR-V. Use the
    // existing serializer's NoContraction decoration, not another compiler
    // pipeline. On explicit math.fma this decoration preserves ONE rounded
    // fused operation (CUDA's compensated-product contract), not mul+add.
    // Every float arithmetic op carries it, at every width: native is built
    // with -ffp-contract=off and SpirvFlavor's fmaPolicy is SEPARATE, so no
    // implicit contraction is ever part of the contract. Marking only the
    // locations a lowering tagged separately rounded (vulkanSeparatelyRoundedLoc)
    // made a shared composition's rounding depend on its caller: the binary32
    // sin/cos/pow expansions were protected inside a rotation row (every node
    // noContraction) but contractible inside the reference lane's one-node
    // libm leaf row (TransientElementwiseRow), so the same composition
    // returned different bits in the two shaders. The walk is the one every SPIR-V producer runs
    // (kernelspec::decorateSpirvNoContraction, SpirvPassPipeline.h).
    kernelspec::rewriteSpirvLogicalEquality(spvModule);
    kernelspec::decorateSpirvNoContraction(spvModule);

    spvModule.walk([&](mlir::spirv::GlobalVariableOp global) {
      // The push-constant block is part of the pipeline layout's push-constant
      // range, not the descriptor set; it must fit the requested range.
      if (global.storageClass() == mlir::spirv::StorageClass::PushConstant) {
        const uint32_t blockBytes = vulkanPushConstantBlockBytes(global);
        if (blockBytes == 0 || blockBytes > pushConstantBytes) {
          vulkanRecordCompileFailure(
              "kernel push-constant block (%u bytes) does not fit the "
              "pipeline's push-constant range (%u bytes)",
              blockBytes, pushConstantBytes);
          interfaceValid = false;
        }
        return;
      }
      auto bindingAttr = global->getAttrOfType<mlir::IntegerAttr>("binding");
      auto setAttr = global->getAttrOfType<mlir::IntegerAttr>("descriptor_set");
      if (!bindingAttr && !setAttr) return;

      if (!bindingAttr || !setAttr || setAttr.getInt() != 0 ||
          bindingAttr.getInt() < 0 ||
          static_cast<uint64_t>(bindingAttr.getInt()) >
              std::numeric_limits<uint32_t>::max() ||
          global.storageClass() != mlir::spirv::StorageClass::StorageBuffer) {
        interfaceValid = false;
        return;
      }
      result.descriptorBindings.push_back(
          static_cast<uint32_t>(bindingAttr.getInt()));
    });

    std::sort(result.descriptorBindings.begin(), result.descriptorBindings.end());
    // An outlined kernel with no memory operations has a valid empty ABI.
    if (std::adjacent_find(result.descriptorBindings.begin(),
                           result.descriptorBindings.end()) !=
            result.descriptorBindings.end()) {
      interfaceValid = false;
      return;
    }

    if (physicalInterface) {
      auto logical = spvModule->getAttrOfType<mlir::DenseI64ArrayAttr>(kVulkanAddressBindingsAttr);
      if (!logical || (logical.empty() != result.descriptorBindings.empty())) {
        interfaceValid = false;
        return;
      }
      result.descriptorBindings.clear();
      for (auto binding : logical.asArrayRef())
        result.descriptorBindings.push_back(static_cast<uint32_t>(binding));
    }

    // The DenormPreserve / SignedZeroInfNanPreserve execution modes of each float width the shader uses and the
    // device preserves (spirvProfile carries the RAW caps masks), shared with every SPIR-V producer
    // (kernelspec::addSpirvFloatControlsExecutionModes, SpirvPassPipeline.h).
    if (!kernelspec::addSpirvFloatControlsExecutionModes(spvModule, spirvProfile)) {
      interfaceValid = false;
      return;
    }

    if (!compiler.serialize(spvModule, result.bytecode)) {
      vulkanRecordCompileFailure("SPIR-V serialisation failed: %s",
                           compiler.diagnostics().empty() ? "no diagnostic"
                                                          : compiler.diagnostics().c_str());
      interfaceValid = false;
      return;
    }
  });

  if (!foundModule || !interfaceValid || result.empty()) {
    if (vulkanCompileFailureReason().empty()) {
      vulkanRecordCompileFailure(
          "lowered SPIR-V has no valid set-zero storage-buffer interface "
          "(foundModule=%d)",
          foundModule ? 1 : 0);
    }
    return {};
  }

  result.emissionOracles = oracleTape.encode();
  DSP_DIAG(COMPILE, "VulkanPipelineCache: MLIR→SPIR-V OK (%zu words, %zu bindings, %zu oracle answers)",
           result.bytecode.size(), result.descriptorBindings.size(), oracleTape.records().size());
  return result;
#else
  (void)mlirModuleStr;
  (void)pushConstantBytes;
  (void)caps;
  vulkanCompileFailureReason() =
      "runtime MLIR compiler unavailable; a precompiled SPIR-V artifact is "
      "required";
  DSP_DIAG(COMPILE, "VulkanPipelineCache: %s",
           vulkanCompileFailureReason().c_str());
  return {};
#endif
}

}  // namespace graph
}  // namespace sd

#endif  // HAVE_VULKAN
