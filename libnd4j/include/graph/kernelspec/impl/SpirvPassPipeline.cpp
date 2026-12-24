/* ******************************************************************************
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/

#include <config.h>

#if defined(HAVE_MLIR) && HAVE_MLIR

#include <graph/kernelspec/SpirvPassPipeline.h>

#include <mlir/Dialect/Arith/IR/Arith.h>
#include <mlir/Dialect/Func/IR/FuncOps.h>
#include <mlir/Dialect/GPU/IR/GPUDialect.h>
#include <mlir/Dialect/MemRef/IR/MemRef.h>
#include <mlir/Dialect/SPIRV/IR/SPIRVAttributes.h>
#include <mlir/Dialect/SPIRV/IR/SPIRVDialect.h>
#include <mlir/Dialect/SPIRV/IR/SPIRVOps.h>
#include <mlir/Dialect/SPIRV/IR/TargetAndABI.h>
#include <mlir/IR/Block.h>
#include <mlir/IR/Builders.h>
#include <mlir/IR/BuiltinAttributes.h>
#include <mlir/IR/BuiltinOps.h>
#include <mlir/IR/BuiltinTypes.h>
#include <mlir/IR/MLIRContext.h>
#include <mlir/IR/Matchers.h>
#include <mlir/IR/SymbolTable.h>
#include <mlir/IR/Value.h>
#include <mlir/IR/ValueRange.h>
#include <mlir/Pass/Pass.h>

#include <llvm/ADT/ArrayRef.h>
#include <llvm/ADT/STLExtras.h>
#include <llvm/ADT/SmallVector.h>
#include <llvm/ADT/StringRef.h>
#include <llvm/Support/Casting.h>

#include <algorithm>
#include <optional>

namespace sd {
namespace kernelspec {

namespace {

// MLIR's SPIR-V memref conversion drops the layout offset of a rank-0 memref:
// it sizes the storage buffer as one element and always indexes element zero.
// A scalar view into a larger buffer would therefore read and write that
// buffer's first element. The rank-1 conversion does honour the offset, so
// give every offset rank-0 argument a unit dimension before outlining copies
// the signature into the kernel. Argument numbers, and with them the
// descriptor bindings or kernel-argument order, are unchanged.
//
// A ranked argument whose static strides are all zero (a scalar broadcast
// view: fill's value input, a scalar Where operand, a unit-extent view) has
// the same problem in another form: MLIR sizes it as offset + max(extent *
// stride) = offset elements, which is zero bytes at offset 0 ("zero-element
// memrefs are not supported", so 'gpu.func' fails to legalize) and one
// element short otherwise. Every index of such a view addresses element
// `offset`, so it gets the same unit-dimension rewrite when its only users
// are loads and stores.
//
// Moved here verbatim from graph/vulkan/VulkanPipelineCache.cpp's own
// VulkanRankZeroViewOffsetPass (ADR-0160 Section 3): the body below is
// unchanged, only the enclosing namespace and class name are. It has no
// Vulkan API dependency and runs before any flavor-specific pass, so Level
// Zero's KERNEL-flavor producer uses this same compiled pass, not a copy.
class SpirvRankZeroViewOffsetPass final
    : public mlir::PassWrapper<SpirvRankZeroViewOffsetPass,
                               mlir::OperationPass<mlir::ModuleOp>> {
 public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(SpirvRankZeroViewOffsetPass)

  void runOnOperation() override {
    bool valid = true;
    getOperation().walk([&](mlir::func::FuncOp function) {
      if (function.isExternal()) return;
      mlir::Block& entry = function.getBody().front();
      bool changed = false;
      for (mlir::BlockArgument argument : entry.getArguments()) {
        auto type = llvm::dyn_cast<mlir::MemRefType>(argument.getType());
        if (!type) continue;
        if (type.getRank() != 0) {
          // All-zero-stride broadcast view (see the class comment).
          llvm::SmallVector<int64_t, 4> viewStrides;
          int64_t viewOffset = 0;
          if (!type.hasStaticShape() ||
              mlir::failed(type.getStridesAndOffset(viewStrides, viewOffset)) ||
              mlir::ShapedType::isDynamic(viewOffset) ||
              !llvm::all_of(viewStrides,
                            [](int64_t stride) { return stride == 0; })) {
            continue;
          }
          llvm::SmallVector<mlir::Operation*, 4> viewUsers;
          bool onlyAccesses = true;
          for (mlir::OpOperand& use : argument.getUses()) {
            mlir::Operation* user = use.getOwner();
            auto load = llvm::dyn_cast<mlir::memref::LoadOp>(user);
            auto store = llvm::dyn_cast<mlir::memref::StoreOp>(user);
            if ((!load || load.getMemRef() != argument) &&
                (!store || store.getMemRef() != argument)) {
              onlyAccesses = false;
              break;
            }
            viewUsers.push_back(user);
          }
          if (!onlyAccesses) continue;
          for (mlir::Operation* user : viewUsers) {
            mlir::OpBuilder builder(user);
            mlir::Value zero =
                builder.create<mlir::arith::ConstantIndexOp>(user->getLoc(), 0);
            if (auto load = llvm::dyn_cast<mlir::memref::LoadOp>(user)) {
              load.getIndicesMutable().assign(zero);
            } else {
              llvm::cast<mlir::memref::StoreOp>(user).getIndicesMutable().assign(
                  zero);
            }
          }
          argument.setType(mlir::MemRefType::get(
              {1}, type.getElementType(),
              mlir::StridedLayoutAttr::get(type.getContext(), viewOffset, {1}),
              type.getMemorySpace()));
          changed = true;
          continue;
        }
        llvm::SmallVector<int64_t, 1> strides;
        int64_t offset = 0;
        if (mlir::failed(type.getStridesAndOffset(strides, offset)) ||
            mlir::ShapedType::isDynamic(offset)) {
          function.emitOpError()
              << "rank-0 argument " << argument.getArgNumber()
              << " has no static offset for its SPIR-V storage buffer";
          valid = false;
          continue;
        }
        if (offset == 0) continue;

        // Collect first: growing an operand list can move the operand storage,
        // which edits this argument's use list.
        llvm::SmallVector<mlir::Operation*, 4> users;
        for (mlir::OpOperand& use : argument.getUses()) {
          mlir::Operation* user = use.getOwner();
          auto load = llvm::dyn_cast<mlir::memref::LoadOp>(user);
          auto store = llvm::dyn_cast<mlir::memref::StoreOp>(user);
          if ((!load || load.getMemRef() != argument) &&
              (!store || store.getMemRef() != argument)) {
            user->emitOpError()
                << "uses offset rank-0 argument " << argument.getArgNumber()
                << " other than as a load or store address";
            valid = false;
            continue;
          }
          users.push_back(user);
        }
        if (!valid) continue;

        for (mlir::Operation* user : users) {
          mlir::OpBuilder builder(user);
          mlir::Value zero =
              builder.create<mlir::arith::ConstantIndexOp>(user->getLoc(), 0);
          if (auto load = llvm::dyn_cast<mlir::memref::LoadOp>(user)) {
            load.getIndicesMutable().assign(zero);
          } else {
            llvm::cast<mlir::memref::StoreOp>(user).getIndicesMutable().assign(
                zero);
          }
        }
        argument.setType(mlir::MemRefType::get(
            {1}, type.getElementType(),
            mlir::StridedLayoutAttr::get(type.getContext(), offset, {1}),
            type.getMemorySpace()));
        changed = true;
      }
      if (changed) {
        function.setFunctionType(mlir::FunctionType::get(
            function.getContext(), entry.getArgumentTypes(),
            function.getFunctionType().getResults()));
      }
    });
    if (!valid) signalPassFailure();
  }
};

// Unit attribute on a carrier func.func argument that turns it into the
// SHADER kernel's push constant -- SHADER-only (Vulkan's own ABI contract);
// read only by SpirvShaderEntryPointAbiPass below. Moved here unchanged from
// VulkanPipelineCache.cpp's own kVulkanPushConstantArgAttr.
constexpr llvm::StringLiteral kSpirvShaderPushConstantArgAttr = "nd4j.push_constant";

// The SHADER half of addSpirvEntryPointAbiPass: derives a real per-argument
// mlir::spirv::InterfaceVarABIAttr (descriptor set/binding/storage class,
// with one push-constant argument admitted) and a real compile-time
// workgroup size from the outlined gpu.launch_func's captured operands and
// constant block size. Moved here verbatim from
// VulkanPipelineCache.cpp's own VulkanAttachSPIRVEntryPointABIPass
// (ADR-0160 Section 3): the body is unchanged, only the enclosing namespace
// and class name are, so Vulkan's SHADER output is byte-for-byte unchanged by
// this extraction.
class SpirvShaderEntryPointAbiPass final
    : public mlir::PassWrapper<SpirvShaderEntryPointAbiPass,
                               mlir::OperationPass<mlir::ModuleOp>> {
 public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(SpirvShaderEntryPointAbiPass)

  void runOnOperation() override {
    mlir::MLIRContext* context = &getContext();
    mlir::ModuleOp module = getOperation();
    llvm::StringRef entryPointAttrName =
        mlir::spirv::getEntryPointABIAttrName();
    llvm::StringRef interfaceAttrName =
        mlir::spirv::getInterfaceVarABIAttrName();
    bool valid = true;

    // Kernel outlining captures only values used by the kernel, in first-use
    // order. Recover each captured operand's original func.func argument index
    // so the reflected descriptor binding remains a stable index into the
    // runtime signature. Unused function arguments intentionally have no shader
    // binding.
    module.walk([&](mlir::gpu::LaunchFuncOp launch) {
      mlir::Operation* kernelOperation =
          module.lookupSymbol(launch.getKernelAttr());
      auto gpuFunc =
          llvm::dyn_cast_or_null<mlir::gpu::GPUFuncOp>(kernelOperation);
      auto parentFunc = launch->getParentOfType<mlir::func::FuncOp>();
      mlir::OperandRange kernelOperands = launch.getKernelOperands();
      if (!gpuFunc || !parentFunc ||
          !mlir::gpu::GPUDialect::isKernel(gpuFunc) ||
          gpuFunc.getNumArguments() != kernelOperands.size()) {
        launch.emitOpError(
            "cannot derive the SPIR-V descriptor ABI from the outlined kernel");
        valid = false;
        return;
      }
      llvm::SmallVector<unsigned, 8> descriptorBindings;
      descriptorBindings.reserve(kernelOperands.size());
      int pushConstantArguments = 0;
      for (auto item : llvm::enumerate(kernelOperands)) {
        auto functionArgument =
            llvm::dyn_cast<mlir::BlockArgument>(item.value());
        if (!functionArgument ||
            functionArgument.getOwner() != &parentFunc.getBody().front()) {
          launch.emitOpError(
              "outlined SPIR-V kernel operand is not an entry-block function argument");
          valid = false;
          return;
        }

        unsigned binding = functionArgument.getArgNumber();
        if (std::find(descriptorBindings.begin(), descriptorBindings.end(),
                      binding) != descriptorBindings.end()) {
          launch.emitOpError(
              "outlined SPIR-V kernel aliases one function argument twice");
          valid = false;
          return;
        }
        descriptorBindings.push_back(binding);

        std::optional<mlir::spirv::StorageClass> storageClass;
        mlir::Type argumentType = gpuFunc.getArgument(item.index()).getType();
        if (parentFunc.getArgAttr(binding, kSpirvShaderPushConstantArgAttr)) {
          // CUDA by-value kernel argument -> Vulkan push constant. SPIR-V
          // admits one push-constant block per entry point, and MLIR's ABI
          // lowering admits only scalar push-constant arguments.
          if (!argumentType.isInteger(32) && !argumentType.isF32()) {
            launch.emitOpError()
                << "push-constant argument " << binding
                << " must be a 32-bit scalar (i32 or f32), got " << argumentType;
            valid = false;
            return;
          }
          if (++pushConstantArguments > 1) {
            launch.emitOpError(
                "a SHADER kernel admits at most one push-constant argument");
            valid = false;
            return;
          }
          storageClass = mlir::spirv::StorageClass::PushConstant;
        } else if (argumentType.isIntOrIndexOrFloat()) {
          storageClass = mlir::spirv::StorageClass::StorageBuffer;
        }
        gpuFunc.setArgAttr(
            item.index(), interfaceAttrName,
            mlir::spirv::getInterfaceVarABIAttr(
                /*descriptorSet=*/0, binding, storageClass, context));
      }
      // The SPIR-V LocalSize is the launch's constant block size, recorded by
      // kernel outlining as gpu.known_block_size (CUDA blockDim). A launch
      // with dynamic block sizes cannot be expressed as a SHADER workgroup.
      llvm::SmallVector<int32_t, 3> workgroupSize{1, 1, 1};
      if (std::optional<llvm::ArrayRef<int32_t>> known =
              gpuFunc.getKnownBlockSize()) {
        workgroupSize.assign(known->begin(), known->end());
      } else {
        for (mlir::Value blockDim :
             {launch.getBlockSizeX(), launch.getBlockSizeY(),
              launch.getBlockSizeZ()}) {
          if (!mlir::matchPattern(blockDim, mlir::m_One())) {
            launch.emitOpError(
                "SHADER kernel block size must be a compile-time constant");
            valid = false;
            return;
          }
        }
      }
      gpuFunc->setAttr(entryPointAttrName,
                       mlir::spirv::getEntryPointABIAttr(context, workgroupSize));
    });

    module.walk([&](mlir::gpu::GPUFuncOp gpuFunc) {
      if (!mlir::gpu::GPUDialect::isKernel(gpuFunc)) return;
      if (!gpuFunc->getAttr(entryPointAttrName)) {
        gpuFunc.emitOpError("has no launch-derived SPIR-V descriptor ABI");
        valid = false;
        return;
      }
      for (unsigned index = 0; index < gpuFunc.getNumArguments(); ++index) {
        if (!gpuFunc.getArgAttr(index, interfaceAttrName)) {
          gpuFunc.emitOpError()
              << "has no SPIR-V descriptor binding for argument " << index;
          valid = false;
        }
      }
    });

    if (!valid) signalPassFailure();
  }
};

// The KERNEL half of addSpirvEntryPointAbiPass (new this session, ADR-0160
// Section 3): stamps every outlined kernel gpu.func with an EMPTY-workgroup-
// size mlir::spirv::EntryPointABI attribute and nothing else.
// spirvFlavorNeedsInterfaceVarAbi(KERNEL) and
// spirvFlavorWorkgroupSizeIsCompileTimeConstant(KERNEL) (SpirvFlavor.h) are
// both false, so neither a per-argument InterfaceVarABI nor a real
// compile-time workgroup size belongs here for KERNEL -- see this file's
// addSpirvEntryPointAbiPass doc comment for the full reasoning. The empty
// attribute still must be present: GPUToSPIRVPass's GPUFuncOpConversion
// pattern looks it up unconditionally.
class SpirvKernelEntryPointAbiPass final
    : public mlir::PassWrapper<SpirvKernelEntryPointAbiPass,
                               mlir::OperationPass<mlir::ModuleOp>> {
 public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(SpirvKernelEntryPointAbiPass)

  void runOnOperation() override {
    mlir::MLIRContext* context = &getContext();
    llvm::StringRef entryPointAttrName = mlir::spirv::getEntryPointABIAttrName();
    const llvm::SmallVector<int32_t, 3> emptyWorkgroupSize;
    getOperation().walk([&](mlir::gpu::GPUFuncOp gpuFunc) {
      if (!mlir::gpu::GPUDialect::isKernel(gpuFunc)) return;
      gpuFunc->setAttr(entryPointAttrName,
                       mlir::spirv::getEntryPointABIAttr(context, emptyWorkgroupSize));
    });
  }
};

}  // namespace

std::unique_ptr<mlir::Pass> createSpirvRankZeroViewOffsetPass() {
  return std::make_unique<SpirvRankZeroViewOffsetPass>();
}

void addSpirvEntryPointAbiPass(mlir::PassManager& passes, SpirvFlavor flavor) {
  if (flavor == SpirvFlavor::SHADER) {
    passes.addPass(std::make_unique<SpirvShaderEntryPointAbiPass>());
  } else {
    passes.addPass(std::make_unique<SpirvKernelEntryPointAbiPass>());
  }
}

uint8_t spirvHardwareFloatWidths(const SpirvTargetProfile& profile) {
  return static_cast<uint8_t>((profile.fp16 ? 0x1u : 0u) | 0x2u | (profile.fp64 ? 0x4u : 0u));
}

uint8_t spirvEffectiveDenormPreserveMask(const SpirvTargetProfile& profile) {
  return static_cast<uint8_t>(profile.denormPreserveMask | profile.hardwareDenormPreserveMask);
}

uint8_t spirvFlushingFloatWidths(const SpirvTargetProfile& profile) {
  return static_cast<uint8_t>(spirvHardwareFloatWidths(profile) & ~spirvEffectiveDenormPreserveMask(profile));
}

bool spirvNativeHalfStorage(const SpirvTargetProfile& profile) {
  return profile.fp16 && (profile.flavor == SpirvFlavor::KERNEL || profile.storage16);
}

bool spirvHalfConversionNativeExact(const SpirvTargetProfile& profile) {
  if ((profile.signedZeroInfNanPreserveMask & 0x1u) == 0) return false;
  if ((profile.hardwareDenormPreserveOps & kSpirvHwDenormF16F32Conv) != 0) return true;
  const uint8_t denorm = spirvEffectiveDenormPreserveMask(profile);
  return (denorm & 0x3u) == 0x3u;
}

bool spirvSubgroupBitMover(mlir::Operation* op) { return llvm::isa<mlir::gpu::ShuffleOp>(op); }

void decorateSpirvNoContraction(mlir::spirv::ModuleOp module) {
  mlir::MLIRContext* context = module->getContext();
  module.walk([&](mlir::Operation* operation) {
    if (operation->getNumResults() == 1 &&
        llvm::isa<mlir::FloatType>(mlir::getElementTypeOrSelf(operation->getResult(0).getType())) &&
        llvm::isa<mlir::spirv::FAddOp, mlir::spirv::FSubOp, mlir::spirv::FMulOp, mlir::spirv::FDivOp,
                  mlir::spirv::GLFmaOp>(operation)) {
      operation->setAttr("no_contraction", mlir::UnitAttr::get(context));
    }
  });
}

void rewriteSpirvLogicalEquality(mlir::spirv::ModuleOp module) {
  auto isBoolConstant = [](mlir::Value value, bool expected) -> bool {
    auto constant = value.getDefiningOp<mlir::spirv::ConstantOp>();
    if (!constant) return false;
    mlir::Attribute attr = constant.getValue();
    if (auto boolAttr = llvm::dyn_cast<mlir::BoolAttr>(attr)) {
      return boolAttr.getValue() == expected;
    }
    if (auto denseAttr = llvm::dyn_cast<mlir::DenseElementsAttr>(attr)) {
      if (denseAttr.isSplat() && denseAttr.getElementType().isInteger(1)) {
        return denseAttr.getSplatValue<bool>() == expected;
      }
    }
    return false;
  };

  llvm::SmallVector<mlir::Operation*, 16> ops;
  module.walk([&](mlir::Operation* op) {
    if (llvm::isa<mlir::spirv::LogicalNotEqualOp, mlir::spirv::LogicalEqualOp>(op)) {
      ops.push_back(op);
    }
  });

  for (mlir::Operation* op : ops) {
    mlir::OpBuilder builder(op);
    mlir::Location loc = op->getLoc();
    mlir::Value lhs = op->getOperand(0);
    mlir::Value rhs = op->getOperand(1);
    mlir::Type resultType = op->getResult(0).getType();
    mlir::Value replacement;

    if (llvm::isa<mlir::spirv::LogicalNotEqualOp>(op)) {
      if (isBoolConstant(rhs, true)) {
        replacement = builder.create<mlir::spirv::LogicalNotOp>(loc, resultType, lhs);
      } else if (isBoolConstant(lhs, true)) {
        replacement = builder.create<mlir::spirv::LogicalNotOp>(loc, resultType, rhs);
      } else if (isBoolConstant(rhs, false)) {
        replacement = lhs;
      } else if (isBoolConstant(lhs, false)) {
        replacement = rhs;
      } else {
        mlir::Value notLhs = builder.create<mlir::spirv::LogicalNotOp>(loc, resultType, lhs);
        mlir::Value notRhs = builder.create<mlir::spirv::LogicalNotOp>(loc, resultType, rhs);
        mlir::Value lhsOnly = builder.create<mlir::spirv::LogicalAndOp>(loc, resultType, lhs, notRhs);
        mlir::Value rhsOnly = builder.create<mlir::spirv::LogicalAndOp>(loc, resultType, notLhs, rhs);
        replacement = builder.create<mlir::spirv::LogicalOrOp>(loc, resultType, lhsOnly, rhsOnly);
      }
    } else {
      if (isBoolConstant(rhs, false)) {
        replacement = builder.create<mlir::spirv::LogicalNotOp>(loc, resultType, lhs);
      } else if (isBoolConstant(lhs, false)) {
        replacement = builder.create<mlir::spirv::LogicalNotOp>(loc, resultType, rhs);
      } else if (isBoolConstant(rhs, true)) {
        replacement = lhs;
      } else if (isBoolConstant(lhs, true)) {
        replacement = rhs;
      } else {
        mlir::Value notLhs = builder.create<mlir::spirv::LogicalNotOp>(loc, resultType, lhs);
        mlir::Value notRhs = builder.create<mlir::spirv::LogicalNotOp>(loc, resultType, rhs);
        mlir::Value bothTrue = builder.create<mlir::spirv::LogicalAndOp>(loc, resultType, lhs, rhs);
        mlir::Value bothFalse = builder.create<mlir::spirv::LogicalAndOp>(loc, resultType, notLhs, notRhs);
        replacement = builder.create<mlir::spirv::LogicalOrOp>(loc, resultType, bothTrue, bothFalse);
      }
    }

    op->getResult(0).replaceAllUsesWith(replacement);
    op->erase();
  }
}

bool addSpirvFloatControlsExecutionModes(mlir::spirv::ModuleOp module, const SpirvTargetProfile& profile) {
  // Each queried mode for each float width the module actually uses (NoContraction is not one of them).
  uint8_t usedFloatWidths = 0;
  module.walk([&](mlir::Operation* operation) {
    auto inspect = [&](mlir::Type type) {
      if (auto vector = llvm::dyn_cast<mlir::VectorType>(type)) type = vector.getElementType();
      if (auto fp = llvm::dyn_cast<mlir::FloatType>(type)) {
        if (fp.getWidth() == 16) usedFloatWidths |= 1u;
        if (fp.getWidth() == 32) usedFloatWidths |= 2u;
        if (fp.getWidth() == 64) usedFloatWidths |= 4u;
      }
    };
    for (mlir::Type type : operation->getOperandTypes()) inspect(type);
    for (mlir::Type type : operation->getResultTypes()) inspect(type);
  });
  const uint8_t denorm = usedFloatWidths & profile.denormPreserveMask;
  const uint8_t signedZero = usedFloatWidths & profile.signedZeroInfNanPreserveMask;
  if ((denorm | signedZero) == 0) return true;

  mlir::MLIRContext* context = module->getContext();
  auto triple = module->getAttrOfType<mlir::spirv::VerCapExtAttr>("vce_triple");
  if (!triple) return false;
  llvm::SmallVector<mlir::spirv::Capability, 8> capabilities;
  llvm::SmallVector<mlir::spirv::Extension, 4> extensions;
  for (auto capability : triple.getCapabilities()) capabilities.push_back(capability);
  for (auto extension : triple.getExtensions()) extensions.push_back(extension);
  auto capability = [&](mlir::spirv::Capability value) {
    if (std::find(capabilities.begin(), capabilities.end(), value) == capabilities.end()) capabilities.push_back(value);
  };
  if (denorm) capability(mlir::spirv::Capability::DenormPreserve);
  if (signedZero) capability(mlir::spirv::Capability::SignedZeroInfNanPreserve);
  if (triple.getVersion() < mlir::spirv::Version::V_1_4 &&
      std::find(extensions.begin(), extensions.end(), mlir::spirv::Extension::SPV_KHR_float_controls) ==
          extensions.end())
    extensions.push_back(mlir::spirv::Extension::SPV_KHR_float_controls);
  module->setAttr("vce_triple", mlir::spirv::VerCapExtAttr::get(triple.getVersion(), capabilities, extensions, context));

  bool valid = true;
  mlir::OpBuilder modes(context);
  modes.setInsertionPointToEnd(&module->getRegion(0).front());
  module.walk([&](mlir::spirv::EntryPointOp entry) {
    auto fn = entry->getAttrOfType<mlir::FlatSymbolRefAttr>("fn");
    auto function = fn ? module.lookupSymbol<mlir::spirv::FuncOp>(fn.getValue()) : mlir::spirv::FuncOp{};
    if (!function) {
      valid = false;
      return;
    }
    for (int i = 0; i < 3; ++i) {
      const int32_t width = 16 << i;
      if (denorm & (1u << i))
        modes.create<mlir::spirv::ExecutionModeOp>(entry.getLoc(), function, mlir::spirv::ExecutionMode::DenormPreserve,
                                                   llvm::ArrayRef<int32_t>{width});
      if (signedZero & (1u << i))
        modes.create<mlir::spirv::ExecutionModeOp>(entry.getLoc(), function,
                                                   mlir::spirv::ExecutionMode::SignedZeroInfNanPreserve,
                                                   llvm::ArrayRef<int32_t>{width});
    }
  });
  return valid;
}

}  // namespace kernelspec
}  // namespace sd

#endif  // HAVE_MLIR
