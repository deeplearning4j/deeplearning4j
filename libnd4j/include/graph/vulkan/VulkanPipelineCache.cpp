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

#if defined(HAVE_VULKAN) && HAVE_VULKAN

#include <graph/vulkan/VulkanPipelineCache.h>
#include <graph/vulkan/VulkanDeviceContext.h>
#include <graph/vulkan/VulkanSpirvDiskCache.h>
#include <execution/vulkan/VulkanExecutionStream.h>
#include <graph/DspDiagnostics.h>
#include <graph/DspHashUtils.h>
#include <helpers/logger.h>
#include <system/Environment.h>
#include <unordered_map>

#if defined(HAVE_MLIR) && HAVE_MLIR
// ── VulkanOpLowerings patterns (matmul, rms_norm, rope → GPU/SPIR-V) ────────
// Capability macros come from the selected MLIR::SPIRV package target.
#include <graph/vulkan/VulkanOpLowerings.h>

// ── MLIR public headers ────────────────────────────────────────────────────
// Use only the stable public MLIR API headers — no internal "Detail" headers.
#include <mlir/IR/MLIRContext.h>
#include <mlir/IR/Diagnostics.h>
#include <mlir/IR/BuiltinAttributes.h>
#include <mlir/IR/BuiltinOps.h>
#include <mlir/IR/BuiltinTypes.h>
#include <mlir/IR/Matchers.h>
#include <mlir/IR/OwningOpRef.h>
#include <mlir/IR/SymbolTable.h>
#include <mlir/Parser/Parser.h>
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

namespace sd {
namespace graph {

std::mutex VulkanPipelineCache::registryMutex_;
std::unordered_set<VulkanPipelineCache*> VulkanPipelineCache::instances_;
std::atomic<uint64_t> VulkanPipelineCache::totalKernelLaunches_{0};
std::atomic<uint64_t> VulkanPipelineCache::totalCacheHits_{0};
std::atomic<uint64_t> VulkanPipelineCache::totalPipelineCompiles_{0};
std::atomic<uint64_t> VulkanPipelineCache::totalSpirvCompiles_{0};
std::atomic<uint64_t> VulkanPipelineCache::nextPipelineId_{1};

namespace {

thread_local std::string tlsLastCompileFailureReason;

// Record the cause of a pipeline resolution failure for the calling thread so
// recorders and eager callers can surface it in their own error message, and
// keep the existing stderr line for interactive diagnosis.
void recordCompileFailure(const char* format, ...) {
  char buffer[2048];
  va_list args;
  va_start(args, format);
  std::vsnprintf(buffer, sizeof(buffer), format, args);
  va_end(args);
  tlsLastCompileFailureReason = buffer;
  sd_printf("VulkanPipelineCache: %s\n", buffer);
}

#if defined(HAVE_MLIR) && HAVE_MLIR
// Unit attribute on a carrier func.func argument that turns it into the
// kernel's push constant (see the push-constant contract in the header).
constexpr llvm::StringLiteral kVulkanPushConstantArgAttr = "nd4j.push_constant";

// Decide from logical extents AND addressed strides/offsets. A small view can
// still address an element beyond the signed 32-bit index range of its buffer.
// Compare against the threshold before multiplying, so this check cannot overflow.
bool vulkanModuleNeeds64BitIndex(mlir::ModuleOp module) {
  bool wide = false;
  auto inspect = [&](mlir::Type type) {
    auto memory = mlir::dyn_cast<mlir::MemRefType>(type);
    if (!memory || wide) return;
    constexpr uint64_t limit = static_cast<uint64_t>(std::numeric_limits<int32_t>::max());
    uint64_t elements = 1;
    for (int64_t dimension : memory.getShape()) {
      if (mlir::ShapedType::isDynamic(dimension)) continue;
      if (dimension == 0) return;
      const auto extent = static_cast<uint64_t>(dimension);
      if (extent > limit || elements > limit / extent) { wide = true; return; }
      elements *= extent;
    }
    llvm::SmallVector<int64_t, 4> strides;
    int64_t offset = 0;
    if (mlir::failed(memory.getStridesAndOffset(strides, offset))) return;
    auto magnitude = [](int64_t value) -> uint64_t {
      return value < 0 ? uint64_t{0} - static_cast<uint64_t>(value)
                       : static_cast<uint64_t>(value);
    };
    uint64_t reach = mlir::ShapedType::isDynamic(offset) ? 0 : magnitude(offset);
    if (reach > limit) { wide = true; return; }
    for (int dimension = 0; dimension < memory.getRank(); ++dimension) {
      const int64_t extent = memory.getDimSize(dimension);
      if (mlir::ShapedType::isDynamic(extent) || extent <= 1 ||
          mlir::ShapedType::isDynamic(strides[dimension])) continue;
      const uint64_t stride = magnitude(strides[dimension]);
      const uint64_t count = static_cast<uint64_t>(extent - 1);
      if (stride > limit || (stride != 0 && count > (limit - reach) / stride)) {
        wide = true;
        return;
      }
      reach += count * stride;
    }
  };
  module.walk([&](mlir::Operation* operation) {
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

class VulkanAttachSPIRVEntryPointABIPass final
    : public mlir::PassWrapper<VulkanAttachSPIRVEntryPointABIPass,
                               mlir::OperationPass<mlir::ModuleOp>> {
 public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(VulkanAttachSPIRVEntryPointABIPass)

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
            "cannot derive the Vulkan descriptor ABI from the outlined kernel");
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
              "outlined Vulkan kernel operand is not an entry-block function argument");
          valid = false;
          return;
        }

        unsigned binding = functionArgument.getArgNumber();
        if (std::find(descriptorBindings.begin(), descriptorBindings.end(),
                      binding) != descriptorBindings.end()) {
          launch.emitOpError(
              "outlined Vulkan kernel aliases one function argument twice");
          valid = false;
          return;
        }
        descriptorBindings.push_back(binding);

        std::optional<mlir::spirv::StorageClass> storageClass;
        mlir::Type argumentType = gpuFunc.getArgument(item.index()).getType();
        if (parentFunc.getArgAttr(binding, kVulkanPushConstantArgAttr)) {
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
                "a Vulkan kernel admits at most one push-constant argument");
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
      // with dynamic block sizes cannot be expressed as a Vulkan workgroup.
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
                "Vulkan kernel block size must be a compile-time constant");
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
        gpuFunc.emitOpError("has no launch-derived Vulkan descriptor ABI");
        valid = false;
        return;
      }
      for (unsigned index = 0; index < gpuFunc.getNumArguments(); ++index) {
        if (!gpuFunc.getArgAttr(index, interfaceAttrName)) {
          gpuFunc.emitOpError()
              << "has no Vulkan descriptor binding for argument " << index;
          valid = false;
        }
      }
    });

    if (!valid) signalPassFailure();
  }
};

std::unique_ptr<mlir::Pass> createVulkanAttachSPIRVEntryPointABIPass() {
  return std::make_unique<VulkanAttachSPIRVEntryPointABIPass>();
}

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
    if (resources.empty() || resources.size() > std::numeric_limits<uint32_t>::max() / 8u) {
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

// MLIR's SPIR-V memref conversion drops the layout offset of a rank-0 memref:
// it sizes the storage buffer as one element and always indexes element zero.
// A scalar view into a larger buffer would therefore read and write that
// buffer's first element. The rank-1 conversion does honour the offset, so
// give every offset rank-0 argument a unit dimension before outlining copies
// the signature into the kernel. Argument numbers, and with them the
// descriptor bindings, are unchanged.
//
// A ranked argument whose static strides are all zero (a scalar broadcast
// view: fill's value input, a scalar Where operand, a unit-extent view) has
// the same problem in another form: MLIR sizes it as offset + max(extent *
// stride) = offset elements, which is zero bytes at offset 0 ("zero-element
// memrefs are not supported", so 'gpu.func' fails to legalize) and one
// element short otherwise. Every index of such a view addresses element
// `offset`, so it gets the same unit-dimension rewrite when its only users
// are loads and stores.
class VulkanRankZeroViewOffsetPass final
    : public mlir::PassWrapper<VulkanRankZeroViewOffsetPass,
                               mlir::OperationPass<mlir::ModuleOp>> {
 public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(VulkanRankZeroViewOffsetPass)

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
              << " has no static offset for its Vulkan storage buffer";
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

std::unique_ptr<mlir::Pass> createVulkanRankZeroViewOffsetPass() {
  return std::make_unique<VulkanRankZeroViewOffsetPass>();
}

// ── BF16 storage legalization ───────────────────────────────────────────────
// BF16 follows the Triton contract: carriers and VulkanOpLowerings keep the
// native bf16 element type (memref<...xbf16>), compute is promoted to f32
// (loadAsAccumulator/convertFloat), and the result is rounded at the store.
// Vulkan has no portable bf16 arithmetic or storage type, and GPUToSPIRV widens
// bf16 scalars to f32, so before outlining:
//   1. math-extend-to-supported-types and arith-emulate-unsupported-floats
//      rewrite any math/arith op still computing directly in bf16 (ordered
//      compares, selects, transcendental on the payload type) into f32 with
//      extf/truncf at its boundary;
//   2. VulkanBf16StoragePass stores every bf16 value as its raw 16-bit pattern:
//      memref element bf16 -> i16 (same shape, layout and memory space, so the
//      descriptor binding and the 2-byte element stride are unchanged), loads
//      and every structural carrier (scf iter_args/results/yields) move i16,
//      with arith.bitcast at the boundary to the remaining arith ops; then
//      MLIR's bf16 expansion turns each f32 <-> bf16 extf/truncf into integer
//      shifts with round-to-nearest-even and the 0x7FC0 quiet NaN, matching
//      types/bfloat16.h bit for bit.
// The resulting kernel needs only Int16 + StorageBuffer16BitAccess, which is
// exactly the gate VulkanFloatType<bfloat16>::supported applies.
bool vulkanTypeCarriesBf16(mlir::Type type) {
  if (llvm::isa<mlir::BFloat16Type>(type)) return true;
  if (auto shaped = llvm::dyn_cast<mlir::ShapedType>(type)) {
    return llvm::isa<mlir::BFloat16Type>(shaped.getElementType());
  }
  if (auto function = llvm::dyn_cast<mlir::FunctionType>(type)) {
    for (mlir::Type input : function.getInputs()) {
      if (vulkanTypeCarriesBf16(input)) return true;
    }
    for (mlir::Type result : function.getResults()) {
      if (vulkanTypeCarriesBf16(result)) return true;
    }
  }
  return false;
}

// The first operation (in walk order) whose operands, results, block
// arguments or function signature carry bf16; nullptr when none does.
mlir::Operation* vulkanFirstBf16Operation(mlir::ModuleOp module) {
  mlir::Operation* found = nullptr;
  module.walk([&](mlir::Operation* op) -> mlir::WalkResult {
    auto carries = [](mlir::TypeRange types) {
      return llvm::any_of(types, vulkanTypeCarriesBf16);
    };
    bool hit = carries(op->getOperandTypes()) || carries(op->getResultTypes());
    for (mlir::Region& region : op->getRegions()) {
      for (mlir::Block& block : region) {
        hit = hit || carries(block.getArgumentTypes());
      }
    }
    if (auto function = llvm::dyn_cast<mlir::func::FuncOp>(op)) {
      hit = hit || vulkanTypeCarriesBf16(function.getFunctionType());
    }
    if (!hit) return mlir::WalkResult::advance();
    found = op;
    return mlir::WalkResult::interrupt();
  });
  return found;
}

// Ops that compute on bf16 values and are expanded (extf/truncf/bitcast/
// constant) by the arith bf16 patterns; everything else only moves bits.
bool vulkanBf16ComputeOp(mlir::Operation* op) {
  mlir::Dialect* dialect = op->getDialect();
  if (dialect == nullptr) return false;
  if (llvm::isa<mlir::arith::ArithDialect>(dialect)) return true;
#ifdef SD_MLIR_HAS_MATH_DIALECT
  if (llvm::isa<mlir::math::MathDialect>(dialect)) return true;
#endif
  return false;
}

// Ops allowed to carry a bf16 scalar as raw bits: memory traffic and
// structural control flow. A reduction/atomic/collective that would do
// arithmetic on the reinterpreted i16 is rejected instead of silently
// computing integer math.
bool vulkanBf16BitMoverOp(mlir::Operation* op) {
  if (llvm::isa<mlir::memref::LoadOp, mlir::memref::StoreOp,
                mlir::gpu::ShuffleOp, mlir::func::ReturnOp>(op)) {
    return true;
  }
  mlir::Dialect* dialect = op->getDialect();
  return dialect != nullptr && llvm::isa<mlir::scf::SCFDialect>(dialect);
}

class VulkanBf16StoragePass final
    : public mlir::PassWrapper<VulkanBf16StoragePass,
                               mlir::OperationPass<mlir::ModuleOp>> {
 public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(VulkanBf16StoragePass)

  void getDependentDialects(mlir::DialectRegistry& registry) const override {
    registry.insert<mlir::arith::ArithDialect>();
  }

  void runOnOperation() override {
    mlir::ModuleOp module = getOperation();
    if (vulkanFirstBf16Operation(module) == nullptr) return;
    mlir::MLIRContext* context = &getContext();
    mlir::Type i16 = mlir::IntegerType::get(context, 16);
    mlir::Type bf16 = mlir::BFloat16Type::get(context);
    auto isBf16 = [](mlir::Type type) {
      return llvm::isa<mlir::BFloat16Type>(type);
    };
    auto storageType = [&](mlir::Type type) -> mlir::Type {
      auto memref = llvm::dyn_cast<mlir::MemRefType>(type);
      if (!memref || !isBf16(memref.getElementType())) return type;
      return mlir::MemRefType(
          mlir::MemRefType::Builder(memref).setElementType(i16));
    };

    bool valid = true;
    llvm::SmallVector<mlir::Value, 64> values;
    module.walk([&](mlir::Operation* op) {
      for (mlir::Region& region : op->getRegions()) {
        for (mlir::Block& block : region) {
          for (mlir::BlockArgument argument : block.getArguments()) {
            values.push_back(argument);
          }
        }
      }
      for (mlir::Value result : op->getResults()) values.push_back(result);

      if (vulkanBf16ComputeOp(op) || vulkanBf16BitMoverOp(op)) return;
      auto carriesScalar = [&](mlir::TypeRange types) {
        return llvm::any_of(types, isBf16);
      };
      if (carriesScalar(op->getOperandTypes()) ||
          carriesScalar(op->getResultTypes())) {
        op->emitOpError()
            << "operates on a bf16 value that Vulkan stores as raw 16-bit "
               "bits; only arith/math compute (promoted to f32), memref "
               "load/store and structural control flow may carry bf16";
        valid = false;
      }
    });
    if (!valid) {
      signalPassFailure();
      return;
    }

    // 1. Storage: memref<...xbf16> -> memref<...xi16>; bf16 scalars produced
    //    by loads, block arguments and structural results become i16 with a
    //    bitcast back to bf16 for the arith consumers.
    llvm::SmallVector<mlir::Value, 32> scalars;
    for (mlir::Value value : values) {
      const mlir::Type type = value.getType();
      if (llvm::isa<mlir::MemRefType>(type)) {
        value.setType(storageType(type));
        continue;
      }
      if (!isBf16(type)) continue;
      mlir::Operation* producer = value.getDefiningOp();
      if (producer != nullptr && vulkanBf16ComputeOp(producer)) continue;
      scalars.push_back(value);
    }
    for (mlir::Value value : scalars) {
      value.setType(i16);
      if (value.use_empty()) continue;
      mlir::OpBuilder builder(context);
      if (auto argument = llvm::dyn_cast<mlir::BlockArgument>(value)) {
        builder.setInsertionPointToStart(argument.getOwner());
      } else {
        builder.setInsertionPointAfter(value.getDefiningOp());
      }
      auto view =
          builder.create<mlir::arith::BitcastOp>(value.getLoc(), bf16, value);
      value.replaceAllUsesExcept(view.getResult(), view.getOperation());
    }

    // 2. Every bf16 operand of a bit-moving op (store value, scf.yield /
    //    scf.condition / iter_args init, return) now feeds an i16 slot.
    llvm::SmallVector<mlir::OpOperand*, 32> narrowed;
    module.walk([&](mlir::Operation* op) {
      if (vulkanBf16ComputeOp(op)) return;
      for (mlir::OpOperand& operand : op->getOpOperands()) {
        if (isBf16(operand.get().getType())) narrowed.push_back(&operand);
      }
    });
    for (mlir::OpOperand* operand : narrowed) {
      mlir::Operation* owner = operand->getOwner();
      mlir::OpBuilder builder(owner);
      auto bits = builder.create<mlir::arith::BitcastOp>(owner->getLoc(), i16,
                                                         operand->get());
      operand->set(bits.getResult());
    }

    // 3. Function signatures follow their (retyped) entry block.
    module.walk([&](mlir::func::FuncOp function) {
      mlir::FunctionType type = function.getFunctionType();
      llvm::SmallVector<mlir::Type, 8> inputs;
      if (function.isExternal()) {
        for (mlir::Type input : type.getInputs()) {
          inputs.push_back(isBf16(input) ? i16 : storageType(input));
        }
      } else {
        auto arguments = function.getBody().front().getArgumentTypes();
        inputs.assign(arguments.begin(), arguments.end());
      }
      llvm::SmallVector<mlir::Type, 2> results;
      for (mlir::Type result : type.getResults()) {
        results.push_back(isBf16(result) ? i16 : storageType(result));
      }
      function.setFunctionType(
          mlir::FunctionType::get(context, inputs, results));
    });

    // 4. f32 <-> bf16 extf/truncf -> integer bit operations (RNE, 0x7FC0
    //    NaN); bitcast pairs and bf16 constants fold away.
    mlir::RewritePatternSet patterns(context);
    mlir::arith::populateExpandBFloat16Patterns(patterns);
    mlir::arith::BitcastOp::getCanonicalizationPatterns(patterns, context);
    (void)mlir::applyPatternsGreedily(module.getOperation(),
                                      std::move(patterns));

    if (mlir::Operation* remaining = vulkanFirstBf16Operation(module)) {
      remaining->emitOpError()
          << "still carries bf16 after Vulkan bf16 storage legalization";
      signalPassFailure();
    }
  }
};

std::unique_ptr<mlir::Pass> createVulkanBf16StoragePass() {
  return std::make_unique<VulkanBf16StoragePass>();
}

#ifdef SD_MLIR_HAS_MATH_DIALECT
// GLSL.std.450 defines its transcendental instructions (Exp, Log, Tanh, Sin,
// ...) for 16/32-bit floats only, so MathToSPIRV cannot legalize a math op on
// f64 and the whole kernel fails verification. Float64 arithmetic, compares,
// floor and 64-bit integer bit manipulation ARE available on a Float64+Int64
// device, so exp/log/tanh/pow/sin/cos/atan/erf/erfc/cosh are expanded here
// into binary64-accurate sequences before outlining: Cody-Waite range
// reduction + polynomial for exp/log (pow via a double-word log/exp), fdlibm
// kernels for sin/cos/atan/cosh with Cody-Waite + Payne-Hanek argument
// reduction for the trig pair, and fdlibm's s_erf.c rationals for erf/erfc.
// Any other f64 transcendental is reported by name instead of failing later
// inside the SPIR-V verifier.
mlir::Value f64Constant(mlir::OpBuilder& b, mlir::Location loc, double value) {
  return b.create<mlir::arith::ConstantOp>(loc, b.getF64Type(),
                                           b.getF64FloatAttr(value));
}

mlir::Value i64Constant(mlir::OpBuilder& b, mlir::Location loc, int64_t value) {
  return b.create<mlir::arith::ConstantOp>(loc, b.getI64Type(),
                                           b.getI64IntegerAttr(value));
}

// 2^k for an integral i64 k inside the normal binary64 exponent range.
mlir::Value powerOfTwoF64(mlir::OpBuilder& b, mlir::Location loc,
                          mlir::Value k) {
  mlir::Value biased =
      b.create<mlir::arith::AddIOp>(loc, k, i64Constant(b, loc, 1023));
  mlir::Value bits =
      b.create<mlir::arith::ShLIOp>(loc, biased, i64Constant(b, loc, 52));
  return b.create<mlir::arith::BitcastOp>(loc, b.getF64Type(), bits);
}

mlir::Value hornerF64(mlir::OpBuilder& b, mlir::Location loc, mlir::Value x,
                      llvm::ArrayRef<double> highToLow) {
  mlir::Value result = f64Constant(b, loc, highToLow.front());
  for (double coefficient : highToLow.drop_front()) {
    result = b.create<mlir::arith::AddFOp>(
        loc, b.create<mlir::arith::MulFOp>(loc, result, x),
        f64Constant(b, loc, coefficient));
  }
  return result;
}

// fdlibm's split of ln(2): kLn2Hi has trailing zero bits so k * kLn2Hi is
// exact for every |k| < 2^11.
constexpr double kLn2Hi = 6.93147180369123816490e-01;
constexpr double kLn2Lo = 1.90821492927058770002e-10;

// `lo`, when present, is the low word of an unevaluated hi + lo argument
// (x + lo, |lo| <= ulp(x)/2); it is folded into the reduced argument so a
// double-double exponent (pow's y*log|x|) keeps its extra precision.
mlir::Value expandExpF64(mlir::OpBuilder& b, mlir::Location loc,
                         mlir::Value x, mlir::Value lo = {}) {
  constexpr double kOverflow = 709.782712893383973096;    // ln(DBL_MAX)
  constexpr double kUnderflow = -745.133219101941108420;  // ln(denorm_min)
  mlir::Value clamped = b.create<mlir::arith::MinimumFOp>(
      loc,
      b.create<mlir::arith::MaximumFOp>(loc, x,
                                        f64Constant(b, loc, kUnderflow)),
      f64Constant(b, loc, kOverflow));
  // k = round(x / ln2); r = x - k*ln2 with |r| <= ln2/2.
  mlir::Value kFloat = b.create<mlir::math::FloorOp>(
      loc, b.create<mlir::arith::AddFOp>(
               loc,
               b.create<mlir::arith::MulFOp>(
                   loc, clamped,
                   f64Constant(b, loc, 1.44269504088896338700e+00)),
               f64Constant(b, loc, 0.5)));
  mlir::Value r = b.create<mlir::arith::SubFOp>(
      loc,
      b.create<mlir::arith::SubFOp>(
          loc, clamped,
          b.create<mlir::arith::MulFOp>(loc, kFloat,
                                        f64Constant(b, loc, kLn2Hi))),
      b.create<mlir::arith::MulFOp>(loc, kFloat, f64Constant(b, loc, kLn2Lo)));
  if (lo) r = b.create<mlir::arith::AddFOp>(loc, r, lo);
  // Taylor series to r^13/13!: truncation < 1e-17 relative on |r| <= 0.347.
  mlir::Value p = hornerF64(
      b, loc, r,
      {1.0 / 6227020800.0, 1.0 / 479001600.0, 1.0 / 39916800.0,
       1.0 / 3628800.0, 1.0 / 362880.0, 1.0 / 40320.0, 1.0 / 5040.0,
       1.0 / 720.0, 1.0 / 120.0, 1.0 / 24.0, 1.0 / 6.0, 0.5, 1.0, 1.0});
  // k spans [-1075, 1024]; scaling by 2^(k/2) twice keeps both factors normal
  // and lets the final product round gradually into the subnormal range.
  mlir::Value k =
      b.create<mlir::arith::FPToSIOp>(loc, b.getI64Type(), kFloat);
  mlir::Value kHalf =
      b.create<mlir::arith::ShRSIOp>(loc, k, i64Constant(b, loc, 1));
  mlir::Value kRest = b.create<mlir::arith::SubIOp>(loc, k, kHalf);
  mlir::Value scaled = b.create<mlir::arith::MulFOp>(
      loc,
      b.create<mlir::arith::MulFOp>(loc, p, powerOfTwoF64(b, loc, kHalf)),
      powerOfTwoF64(b, loc, kRest));
  // NaN fails both compares and propagates through `scaled`.
  mlir::Value overflow = b.create<mlir::arith::CmpFOp>(
      loc, mlir::arith::CmpFPredicate::OGT, x,
      f64Constant(b, loc, kOverflow));
  mlir::Value underflow = b.create<mlir::arith::CmpFOp>(
      loc, mlir::arith::CmpFPredicate::OLT, x,
      f64Constant(b, loc, kUnderflow));
  mlir::Value result = b.create<mlir::arith::SelectOp>(
      loc, overflow,
      f64Constant(b, loc, std::numeric_limits<double>::infinity()), scaled);
  return b.create<mlir::arith::SelectOp>(loc, underflow,
                                         f64Constant(b, loc, 0.0), result);
}

mlir::Value expandLogF64(mlir::OpBuilder& b, mlir::Location loc,
                         mlir::Value x) {
  mlir::Type i64 = b.getI64Type();
  mlir::Type f64 = b.getF64Type();
  // Normalize subnormals by 2^54 so the exponent field is meaningful.
  mlir::Value subnormal = b.create<mlir::arith::CmpFOp>(
      loc, mlir::arith::CmpFPredicate::OLT, x,
      f64Constant(b, loc, std::numeric_limits<double>::min()));
  mlir::Value normalized = b.create<mlir::arith::SelectOp>(
      loc, subnormal,
      b.create<mlir::arith::MulFOp>(loc, x,
                                    f64Constant(b, loc, 18014398509481984.0)),
      x);
  mlir::Value bits = b.create<mlir::arith::BitcastOp>(loc, i64, normalized);
  mlir::Value exponent = b.create<mlir::arith::SubIOp>(
      loc,
      b.create<mlir::arith::AndIOp>(
          loc,
          b.create<mlir::arith::ShRUIOp>(loc, bits, i64Constant(b, loc, 52)),
          i64Constant(b, loc, 0x7FF)),
      b.create<mlir::arith::SelectOp>(loc, subnormal,
                                      i64Constant(b, loc, 1023 + 54),
                                      i64Constant(b, loc, 1023)));
  // Mantissa m in [1, 2), then folded into [sqrt(2)/2, sqrt(2)].
  mlir::Value mantissa = b.create<mlir::arith::BitcastOp>(
      loc, f64,
      b.create<mlir::arith::OrIOp>(
          loc,
          b.create<mlir::arith::AndIOp>(
              loc, bits, i64Constant(b, loc, 0x000FFFFFFFFFFFFFLL)),
          i64Constant(b, loc, 0x3FF0000000000000LL)));
  mlir::Value fold = b.create<mlir::arith::CmpFOp>(
      loc, mlir::arith::CmpFPredicate::OGT, mantissa,
      f64Constant(b, loc, 1.41421356237309504880));
  mantissa = b.create<mlir::arith::SelectOp>(
      loc, fold,
      b.create<mlir::arith::MulFOp>(loc, mantissa, f64Constant(b, loc, 0.5)),
      mantissa);
  exponent = b.create<mlir::arith::SelectOp>(
      loc, fold,
      b.create<mlir::arith::AddIOp>(loc, exponent, i64Constant(b, loc, 1)),
      exponent);
  // log(m) = 2*atanh(s), s = (m-1)/(m+1), |s| <= 0.1716: the odd series to
  // s^23/23 truncates below 1e-18 relative.
  mlir::Value f =
      b.create<mlir::arith::SubFOp>(loc, mantissa, f64Constant(b, loc, 1.0));
  mlir::Value s = b.create<mlir::arith::DivFOp>(
      loc, f,
      b.create<mlir::arith::AddFOp>(loc, f, f64Constant(b, loc, 2.0)));
  mlir::Value z = b.create<mlir::arith::MulFOp>(loc, s, s);
  mlir::Value series = b.create<mlir::arith::MulFOp>(
      loc, z,
      hornerF64(b, loc, z,
                {1.0 / 23.0, 1.0 / 21.0, 1.0 / 19.0, 1.0 / 17.0, 1.0 / 15.0,
                 1.0 / 13.0, 1.0 / 11.0, 1.0 / 9.0, 1.0 / 7.0, 1.0 / 5.0,
                 1.0 / 3.0}));
  mlir::Value twoS = b.create<mlir::arith::AddFOp>(loc, s, s);
  mlir::Value logMantissa = b.create<mlir::arith::AddFOp>(
      loc, twoS, b.create<mlir::arith::MulFOp>(loc, twoS, series));
  mlir::Value e = b.create<mlir::arith::SIToFPOp>(loc, f64, exponent);
  mlir::Value result = b.create<mlir::arith::AddFOp>(
      loc,
      b.create<mlir::arith::MulFOp>(loc, e, f64Constant(b, loc, kLn2Hi)),
      b.create<mlir::arith::AddFOp>(
          loc, logMantissa,
          b.create<mlir::arith::MulFOp>(loc, e,
                                        f64Constant(b, loc, kLn2Lo))));
  // IEEE special cases: log(+inf) = +inf, log(0) = -inf, log(x<0) = NaN,
  // log(NaN) = NaN.
  const double inf = std::numeric_limits<double>::infinity();
  auto select = [&](mlir::arith::CmpFPredicate predicate, double operand,
                    mlir::Value replacement, mlir::Value otherwise) {
    mlir::Value condition = b.create<mlir::arith::CmpFOp>(
        loc, predicate, x, f64Constant(b, loc, operand));
    return mlir::Value(b.create<mlir::arith::SelectOp>(
        loc, condition, replacement, otherwise));
  };
  result = select(mlir::arith::CmpFPredicate::OEQ, inf,
                  f64Constant(b, loc, inf), result);
  result = select(mlir::arith::CmpFPredicate::OEQ, 0.0,
                  f64Constant(b, loc, -inf), result);
  result = select(mlir::arith::CmpFPredicate::ULT, 0.0,
                  f64Constant(b, loc, std::numeric_limits<double>::quiet_NaN()),
                  result);
  return result;
}

mlir::Value expandTanhF64(mlir::OpBuilder& b, mlir::Location loc,
                          mlir::Value x) {
  // tanh(|x|) = expm1(2|x|) / (expm1(2|x|) + 2), with Kahan's accurate
  // expm1(y) = (u - 1) * y / log(u), u = exp(y) (y itself when u == 1). Past
  // |x| = 22, tanh rounds to exactly 1 in binary64.
  mlir::Value magnitude = b.create<mlir::math::AbsFOp>(loc, x);
  mlir::Value y = b.create<mlir::arith::AddFOp>(loc, magnitude, magnitude);
  mlir::Value u = expandExpF64(b, loc, y);
  mlir::Value uMinusOne =
      b.create<mlir::arith::SubFOp>(loc, u, f64Constant(b, loc, 1.0));
  mlir::Value uIsOne = b.create<mlir::arith::CmpFOp>(
      loc, mlir::arith::CmpFPredicate::OEQ, u, f64Constant(b, loc, 1.0));
  mlir::Value expm1 = b.create<mlir::arith::SelectOp>(
      loc, uIsOne, y,
      b.create<mlir::arith::DivFOp>(
          loc, b.create<mlir::arith::MulFOp>(loc, uMinusOne, y),
          expandLogF64(b, loc, u)));
  mlir::Value positive = b.create<mlir::arith::DivFOp>(
      loc, expm1,
      b.create<mlir::arith::AddFOp>(loc, expm1, f64Constant(b, loc, 2.0)));
  mlir::Value saturated = b.create<mlir::arith::CmpFOp>(
      loc, mlir::arith::CmpFPredicate::OGT, magnitude,
      f64Constant(b, loc, 22.0));
  positive = b.create<mlir::arith::SelectOp>(
      loc, saturated, f64Constant(b, loc, 1.0), positive);
  // Restore the sign from the sign bit so tanh(-0) stays -0.
  mlir::Value negative = b.create<mlir::arith::CmpIOp>(
      loc, mlir::arith::CmpIPredicate::slt,
      b.create<mlir::arith::BitcastOp>(loc, b.getI64Type(), x),
      i64Constant(b, loc, 0));
  return b.create<mlir::arith::SelectOp>(
      loc, negative, b.create<mlir::arith::NegFOp>(loc, positive), positive);
}

// An unevaluated binary64 pair hi + lo, |lo| <= ulp(hi)/2.
struct DoubleWordF64 {
  mlir::Value hi;
  mlir::Value lo;
};

// log(x) for finite x > 0 (subnormals included) as a double word accurate to
// ~2^-100 relative, so pow's y * log(x) keeps binary64 accuracy after exp.
// Same reduction as expandLogF64; the 2*atanh(s) leading term is carried
// exactly (s's division residual recovered with an FMA), the small series
// tail in plain binary64. Zero, inf and NaN inputs are the caller's job.
DoubleWordF64 expandLogDoubleWordF64(mlir::OpBuilder& b, mlir::Location loc,
                                     mlir::Value x) {
  mlir::Type i64 = b.getI64Type();
  mlir::Type f64 = b.getF64Type();
  mlir::Value subnormal = b.create<mlir::arith::CmpFOp>(
      loc, mlir::arith::CmpFPredicate::OLT, x,
      f64Constant(b, loc, std::numeric_limits<double>::min()));
  mlir::Value normalized = b.create<mlir::arith::SelectOp>(
      loc, subnormal,
      b.create<mlir::arith::MulFOp>(loc, x,
                                    f64Constant(b, loc, 18014398509481984.0)),
      x);
  mlir::Value bits = b.create<mlir::arith::BitcastOp>(loc, i64, normalized);
  mlir::Value exponent = b.create<mlir::arith::SubIOp>(
      loc,
      b.create<mlir::arith::AndIOp>(
          loc,
          b.create<mlir::arith::ShRUIOp>(loc, bits, i64Constant(b, loc, 52)),
          i64Constant(b, loc, 0x7FF)),
      b.create<mlir::arith::SelectOp>(loc, subnormal,
                                      i64Constant(b, loc, 1023 + 54),
                                      i64Constant(b, loc, 1023)));
  mlir::Value mantissa = b.create<mlir::arith::BitcastOp>(
      loc, f64,
      b.create<mlir::arith::OrIOp>(
          loc,
          b.create<mlir::arith::AndIOp>(
              loc, bits, i64Constant(b, loc, 0x000FFFFFFFFFFFFFLL)),
          i64Constant(b, loc, 0x3FF0000000000000LL)));
  mlir::Value fold = b.create<mlir::arith::CmpFOp>(
      loc, mlir::arith::CmpFPredicate::OGT, mantissa,
      f64Constant(b, loc, 1.41421356237309504880));
  mantissa = b.create<mlir::arith::SelectOp>(
      loc, fold,
      b.create<mlir::arith::MulFOp>(loc, mantissa, f64Constant(b, loc, 0.5)),
      mantissa);
  exponent = b.create<mlir::arith::SelectOp>(
      loc, fold,
      b.create<mlir::arith::AddIOp>(loc, exponent, i64Constant(b, loc, 1)),
      exponent);
  // f = m - 1 is exact (Sterbenz, m in [0.5, 2]); u = f + 2 with its exact
  // rounding error uLo (Fast2Sum, |f| < 2).
  mlir::Value f =
      b.create<mlir::arith::SubFOp>(loc, mantissa, f64Constant(b, loc, 1.0));
  mlir::Value two = f64Constant(b, loc, 2.0);
  mlir::Value u = b.create<mlir::arith::AddFOp>(loc, f, two);
  mlir::Value uLo = b.create<mlir::arith::AddFOp>(
      loc, b.create<mlir::arith::SubFOp>(loc, two, u), f);
  // s = f / (u + uLo) as s + sLo: the residual f - s*u is exact under FMA.
  mlir::Value s = b.create<mlir::arith::DivFOp>(loc, f, u);
  mlir::Value residual = b.create<mlir::math::FmaOp>(
      loc, b.create<mlir::arith::NegFOp>(loc, s), u, f);
  residual = b.create<mlir::arith::SubFOp>(
      loc, residual, b.create<mlir::arith::MulFOp>(loc, s, uLo));
  mlir::Value sLo = b.create<mlir::arith::DivFOp>(loc, residual, u);
  // log(m) = 2s + 2s*z*P(z), z = s^2 <= 0.0295: the tail is < 1% of 2s, so
  // binary64 evaluation of it costs < 2^-59 relative.
  mlir::Value twoS = b.create<mlir::arith::AddFOp>(loc, s, s);
  mlir::Value z = b.create<mlir::arith::MulFOp>(loc, s, s);
  mlir::Value tail = b.create<mlir::arith::MulFOp>(
      loc, twoS,
      b.create<mlir::arith::MulFOp>(
          loc, z,
          hornerF64(b, loc, z,
                    {1.0 / 25.0, 1.0 / 23.0, 1.0 / 21.0, 1.0 / 19.0,
                     1.0 / 17.0, 1.0 / 15.0, 1.0 / 13.0, 1.0 / 11.0,
                     1.0 / 9.0, 1.0 / 7.0, 1.0 / 5.0, 1.0 / 3.0})));
  mlir::Value mantissaLo = b.create<mlir::arith::AddFOp>(
      loc, b.create<mlir::arith::AddFOp>(loc, sLo, sLo), tail);
  // e*ln2 = eHi + eLo with eHi exact; TwoSum(eHi, 2s) keeps the rounding.
  mlir::Value e = b.create<mlir::arith::SIToFPOp>(loc, f64, exponent);
  mlir::Value eHi =
      b.create<mlir::arith::MulFOp>(loc, e, f64Constant(b, loc, kLn2Hi));
  mlir::Value eLo =
      b.create<mlir::arith::MulFOp>(loc, e, f64Constant(b, loc, kLn2Lo));
  mlir::Value sum = b.create<mlir::arith::AddFOp>(loc, eHi, twoS);
  mlir::Value virtualB = b.create<mlir::arith::SubFOp>(loc, sum, eHi);
  mlir::Value sumError = b.create<mlir::arith::AddFOp>(
      loc,
      b.create<mlir::arith::SubFOp>(
          loc, eHi, b.create<mlir::arith::SubFOp>(loc, sum, virtualB)),
      b.create<mlir::arith::SubFOp>(loc, twoS, virtualB));
  mlir::Value lo = b.create<mlir::arith::AddFOp>(
      loc, sumError,
      b.create<mlir::arith::AddFOp>(loc, mantissaLo, eLo));
  mlir::Value hi = b.create<mlir::arith::AddFOp>(loc, sum, lo);
  lo = b.create<mlir::arith::SubFOp>(
      loc, lo, b.create<mlir::arith::SubFOp>(loc, hi, sum));
  return {hi, lo};
}

// C99/IEEE pow(x, y) in binary64 (the semantics CPU/CUDA p_pow<double> get
// from libm): |x|^y = exp(y * log|x|) evaluated in double-word arithmetic,
// then the Annex F special cases -- pow(x, +-0) = 1 and pow(1, y) = 1 even
// for NaN, NaN otherwise propagates, x < 0 with non-integral y is NaN, an odd
// integral y keeps x's sign (including -0), and the zero/inf/|y| = inf rows.
mlir::Value expandPowF64(mlir::OpBuilder& b, mlir::Location loc, mlir::Value x,
                         mlir::Value y) {
  using Pred = mlir::arith::CmpFPredicate;
  const double inf = std::numeric_limits<double>::infinity();
  const double nan = std::numeric_limits<double>::quiet_NaN();
  auto cmp = [&](Pred predicate, mlir::Value lhs, mlir::Value rhs) {
    return mlir::Value(
        b.create<mlir::arith::CmpFOp>(loc, predicate, lhs, rhs));
  };
  auto select = [&](mlir::Value condition, mlir::Value onTrue,
                    mlir::Value onFalse) {
    return mlir::Value(
        b.create<mlir::arith::SelectOp>(loc, condition, onTrue, onFalse));
  };
  mlir::Value zero = f64Constant(b, loc, 0.0);
  mlir::Value one = f64Constant(b, loc, 1.0);
  mlir::Value infinity = f64Constant(b, loc, inf);

  mlir::Value ax = b.create<mlir::math::AbsFOp>(loc, x);
  DoubleWordF64 logAx = expandLogDoubleWordF64(b, loc, ax);
  // y * (hi + lo) as a double word: the product's rounding error is exact
  // under FMA.
  mlir::Value productHi = b.create<mlir::arith::MulFOp>(loc, y, logAx.hi);
  mlir::Value productLo = b.create<mlir::arith::AddFOp>(
      loc,
      b.create<mlir::math::FmaOp>(
          loc, y, logAx.hi, b.create<mlir::arith::NegFOp>(loc, productHi)),
      b.create<mlir::arith::MulFOp>(loc, y, logAx.lo));
  mlir::Value exponentHi =
      b.create<mlir::arith::AddFOp>(loc, productHi, productLo);
  mlir::Value exponentLo = b.create<mlir::arith::SubFOp>(
      loc, productLo,
      b.create<mlir::arith::SubFOp>(loc, exponentHi, productHi));
  // Past |y*log|x|| = 1024 the result is inf or 0 regardless of the low
  // word; an infinite product would turn the FMA residual into NaN, so the
  // plain product drives exp's overflow/underflow selects there.
  mlir::Value inRange = cmp(Pred::OLT,
                            b.create<mlir::math::AbsFOp>(loc, productHi),
                            f64Constant(b, loc, 1024.0));
  exponentHi = select(inRange, exponentHi, productHi);
  exponentLo = select(inRange, exponentLo, zero);
  mlir::Value magnitude = expandExpF64(b, loc, exponentHi, exponentLo);

  mlir::Value yPositive = cmp(Pred::OGT, y, zero);
  // |x| = 0: +0 for y > 0, +inf for y < 0; |x| = inf: the reverse.
  magnitude = select(cmp(Pred::OEQ, ax, zero),
                     select(yPositive, zero, infinity), magnitude);
  magnitude = select(cmp(Pred::OEQ, ax, infinity),
                     select(yPositive, infinity, zero), magnitude);
  // |y| = inf: 1 at |x| = 1, else +inf/+0 by whether |x| > 1 agrees with
  // y > 0.
  mlir::Value pastOne = select(cmp(Pred::OGT, ax, one),
                               select(yPositive, infinity, zero),
                               select(yPositive, zero, infinity));
  magnitude = select(
      cmp(Pred::OEQ, b.create<mlir::math::AbsFOp>(loc, y), infinity),
      select(cmp(Pred::OEQ, ax, one), one, pastOne), magnitude);

  // Integral / odd-integral y (every |y| >= 2^53, and inf, is even).
  mlir::Value yFloor = b.create<mlir::math::FloorOp>(loc, y);
  mlir::Value yIntegral = cmp(Pred::OEQ, yFloor, y);
  mlir::Value yHalf =
      b.create<mlir::arith::MulFOp>(loc, y, f64Constant(b, loc, 0.5));
  mlir::Value yOdd = b.create<mlir::arith::AndIOp>(
      loc, yIntegral,
      cmp(Pred::ONE, b.create<mlir::math::FloorOp>(loc, yHalf), yHalf));
  mlir::Value xSignBit = b.create<mlir::arith::CmpIOp>(
      loc, mlir::arith::CmpIPredicate::slt,
      b.create<mlir::arith::BitcastOp>(loc, b.getI64Type(), x),
      i64Constant(b, loc, 0));
  mlir::Value result =
      select(b.create<mlir::arith::AndIOp>(loc, xSignBit, yOdd),
             b.create<mlir::arith::NegFOp>(loc, magnitude), magnitude);
  mlir::Value nanValue = f64Constant(b, loc, nan);
  // Negative finite x with a non-integral y (pow(-inf, y) stays +0/+inf).
  result = select(
      b.create<mlir::arith::AndIOp>(
          loc,
          b.create<mlir::arith::AndIOp>(loc, cmp(Pred::OLT, x, zero),
                                        cmp(Pred::ONE, ax, infinity)),
          cmp(Pred::UNE, yFloor, y)),
      nanValue, result);
  result = select(cmp(Pred::UNO, x, y), nanValue, result);
  return select(b.create<mlir::arith::OrIOp>(loc, cmp(Pred::OEQ, x, one),
                                             cmp(Pred::OEQ, y, zero)),
                one, result);
}

// Thin arith/math builder over one insertion point, so the fdlibm-style
// expansions below read like the reference C they were transcribed from.
struct F64Ops {
  mlir::OpBuilder& b;
  mlir::Location loc;
  using FPred = mlir::arith::CmpFPredicate;
  using IPred = mlir::arith::CmpIPredicate;

  mlir::Value c(double value) const { return f64Constant(b, loc, value); }
  mlir::Value ci(int64_t value) const { return i64Constant(b, loc, value); }
  mlir::Value cu(uint64_t value) const {
    return i64Constant(b, loc, static_cast<int64_t>(value));
  }
  mlir::Value add(mlir::Value x, mlir::Value y) const {
    return b.create<mlir::arith::AddFOp>(loc, x, y);
  }
  mlir::Value sub(mlir::Value x, mlir::Value y) const {
    return b.create<mlir::arith::SubFOp>(loc, x, y);
  }
  mlir::Value mul(mlir::Value x, mlir::Value y) const {
    return b.create<mlir::arith::MulFOp>(loc, x, y);
  }
  mlir::Value div(mlir::Value x, mlir::Value y) const {
    return b.create<mlir::arith::DivFOp>(loc, x, y);
  }
  mlir::Value neg(mlir::Value x) const {
    return b.create<mlir::arith::NegFOp>(loc, x);
  }
  mlir::Value fma(mlir::Value x, mlir::Value y, mlir::Value z) const {
    return b.create<mlir::math::FmaOp>(loc, x, y, z);
  }
  mlir::Value abs(mlir::Value x) const {
    return b.create<mlir::math::AbsFOp>(loc, x);
  }
  mlir::Value floor(mlir::Value x) const {
    return b.create<mlir::math::FloorOp>(loc, x);
  }
  mlir::Value cmp(FPred predicate, mlir::Value x, mlir::Value y) const {
    return b.create<mlir::arith::CmpFOp>(loc, predicate, x, y);
  }
  mlir::Value icmp(IPred predicate, mlir::Value x, mlir::Value y) const {
    return b.create<mlir::arith::CmpIOp>(loc, predicate, x, y);
  }
  mlir::Value sel(mlir::Value condition, mlir::Value x, mlir::Value y) const {
    return b.create<mlir::arith::SelectOp>(loc, condition, x, y);
  }
  mlir::Value sel(mlir::Value condition, double x, double y) const {
    return sel(condition, c(x), c(y));
  }
  mlir::Value bits(mlir::Value x) const {
    return b.create<mlir::arith::BitcastOp>(loc, b.getI64Type(), x);
  }
  mlir::Value fromBits(mlir::Value x) const {
    return b.create<mlir::arith::BitcastOp>(loc, b.getF64Type(), x);
  }
  mlir::Value iadd(mlir::Value x, mlir::Value y) const {
    return b.create<mlir::arith::AddIOp>(loc, x, y);
  }
  mlir::Value isub(mlir::Value x, mlir::Value y) const {
    return b.create<mlir::arith::SubIOp>(loc, x, y);
  }
  mlir::Value imul(mlir::Value x, mlir::Value y) const {
    return b.create<mlir::arith::MulIOp>(loc, x, y);
  }
  mlir::Value iand(mlir::Value x, mlir::Value y) const {
    return b.create<mlir::arith::AndIOp>(loc, x, y);
  }
  mlir::Value ior(mlir::Value x, mlir::Value y) const {
    return b.create<mlir::arith::OrIOp>(loc, x, y);
  }
  mlir::Value ixor(mlir::Value x, mlir::Value y) const {
    return b.create<mlir::arith::XOrIOp>(loc, x, y);
  }
  mlir::Value shl(mlir::Value x, mlir::Value y) const {
    return b.create<mlir::arith::ShLIOp>(loc, x, y);
  }
  mlir::Value shru(mlir::Value x, mlir::Value y) const {
    return b.create<mlir::arith::ShRUIOp>(loc, x, y);
  }
  mlir::Value shrs(mlir::Value x, mlir::Value y) const {
    return b.create<mlir::arith::ShRSIOp>(loc, x, y);
  }
  mlir::Value shl(mlir::Value x, int64_t y) const { return shl(x, ci(y)); }
  mlir::Value shru(mlir::Value x, int64_t y) const { return shru(x, ci(y)); }
  // i64 values below 2^53 convert exactly.
  mlir::Value sitofp(mlir::Value x) const {
    return b.create<mlir::arith::SIToFPOp>(loc, b.getF64Type(), x);
  }
  mlir::Value fptosi(mlir::Value x) const {
    return b.create<mlir::arith::FPToSIOp>(loc, b.getI64Type(), x);
  }
  // Sign bit of a binary64 value (true for -0 and negative NaN payloads).
  mlir::Value signBit(mlir::Value x) const {
    return icmp(IPred::slt, bits(x), ci(0));
  }
  mlir::Value horner(mlir::Value x, llvm::ArrayRef<double> highToLow) const {
    return hornerF64(b, loc, x, highToLow);
  }
  // Horner with per-coefficient selection between two equally long
  // coefficient sets, so one polynomial evaluation serves two intervals.
  mlir::Value hornerSelect(mlir::Value x, mlir::Value useFirst,
                           llvm::ArrayRef<double> first,
                           llvm::ArrayRef<double> second) const {
    mlir::Value result = sel(useFirst, first.front(), second.front());
    for (size_t i = 1; i < first.size(); ++i) {
      result = add(mul(result, x), sel(useFirst, first[i], second[i]));
    }
    return result;
  }
};

double f64FromBitsHost(uint64_t bits) {
  double value;
  std::memcpy(&value, &bits, sizeof(value));
  return value;
}

// 2/pi in 24-bit chunks, most significant first (fdlibm's two_over_pi);
// 48 chunks = 1152 bits, enough for every binary64 exponent.
constexpr uint32_t kTwoOverPi24[48] = {
    0xA2F983, 0x6E4E44, 0x1529FC, 0x2757D1, 0xF534DD, 0xC0DB62,
    0x95993C, 0x439041, 0xFE5163, 0xABDEBB, 0xC561B7, 0x246E3A,
    0x424DD2, 0xE00649, 0x2EEA09, 0xD1921C, 0xFE1DEB, 0x1CB129,
    0xA73EE8, 0x8235F5, 0x2EBB44, 0x84E99C, 0x7026B4, 0x5F7E41,
    0x3991D6, 0x398353, 0x39F49C, 0x845F8B, 0xBDF928, 0x3B1FF8,
    0x97FFDE, 0x05980F, 0xEF2F11, 0x8B5A0A, 0x6D1F6D, 0x367ECF,
    0x27CB09, 0xB74F46, 0x3F669E, 0x5FEA2D, 0x7527BA, 0xC7EBE5,
    0xF17B3D, 0x0739F7, 0x8A5292, 0xEA6BFB, 0x5FB11F, 0x8D5D08,
};
constexpr int kTwoOverPiWords = 18;  // 18 * 64 = 1152 bits.

// Fraction bits [64k, 64k + 64) of 2/pi as one word (word 0 is
// 0xA2F9836E4E441529, i.e. 2/pi = sum_k word_k * 2^(-64(k+1))).
uint64_t twoOverPiWord(int k) {
  uint64_t word = 0;
  for (int bit = 0; bit < 64; ++bit) {
    const int position = 64 * k + bit;
    const uint32_t chunk = kTwoOverPi24[position / 24];
    word = (word << 1) | ((chunk >> (23 - position % 24)) & 1u);
  }
  return word;
}

// Full 64x64 -> 128-bit unsigned product from 32-bit halves (plain i64
// multiplies, which every shaderInt64 device executes).
std::pair<mlir::Value, mlir::Value> mulWideU64(const F64Ops& m, mlir::Value x,
                                               mlir::Value y) {
  mlir::Value mask = m.cu(0xFFFFFFFFull);
  mlir::Value x0 = m.iand(x, mask);
  mlir::Value x1 = m.shru(x, 32);
  mlir::Value y0 = m.iand(y, mask);
  mlir::Value y1 = m.shru(y, 32);
  mlir::Value p00 = m.imul(x0, y0);
  mlir::Value p01 = m.imul(x0, y1);
  mlir::Value p10 = m.imul(x1, y0);
  mlir::Value p11 = m.imul(x1, y1);
  mlir::Value middle = m.iadd(m.iadd(m.shru(p00, 32), m.iand(p01, mask)),
                              m.iand(p10, mask));
  mlir::Value lo = m.ior(m.shl(middle, 32), m.iand(p00, mask));
  mlir::Value hi = m.iadd(m.iadd(p11, m.shru(p01, 32)),
                          m.iadd(m.shru(p10, 32), m.shru(middle, 32)));
  return {hi, lo};
}

// x - n*pi/2 for t = |x| as an unevaluated double word (hi, lo) and n mod 4
// (as i64), for the trig expansions. Both reductions are carried out on |x|;
// the caller restores the sign.
struct TrigReduction {
  mlir::Value hi;
  mlir::Value lo;
  mlir::Value quadrant;
};

// Cody-Waite with fdlibm's 33-bit pi/2 splits (n * pio2_k exact for
// n < 2^20) and TwoSum error tracking: ~2^-132 absolute error, enough for
// the closest approach of any |x| < 2^20 * pi/2 to a multiple of pi/2.
TrigReduction reduceMediumTrigF64(const F64Ops& m, mlir::Value t) {
  constexpr double kInvPio2 = 0x1.45f306dc9c883p-1;
  constexpr double kPio2_1 = 0x1.921fb544p0;
  constexpr double kPio2_2 = 0x1.0b4611a6p-34;
  constexpr double kPio2_3 = 0x1.3198a2ep-69;
  constexpr double kPio2_3t = 0x1.b839a252049c1p-104;
  auto twoSum = [&](mlir::Value u, mlir::Value v) {
    mlir::Value s = m.add(u, v);
    mlir::Value bp = m.sub(s, u);
    mlir::Value e = m.add(m.sub(u, m.sub(s, bp)), m.sub(v, bp));
    return std::make_pair(s, e);
  };
  mlir::Value fn = m.floor(m.add(m.mul(t, m.c(kInvPio2)), m.c(0.5)));
  // Exact: fn*pio2_1 has <= 53 bits and lies within a factor 2 of t.
  mlir::Value r = m.sub(t, m.mul(fn, m.c(kPio2_1)));
  auto [a, e1] = twoSum(r, m.neg(m.mul(fn, m.c(kPio2_2))));
  auto [cc, e2] = twoSum(a, m.neg(m.mul(fn, m.c(kPio2_3))));
  mlir::Value tail = m.sub(m.add(e1, e2), m.mul(fn, m.c(kPio2_3t)));
  mlir::Value hi = m.add(cc, tail);
  mlir::Value lo = m.add(m.sub(cc, hi), tail);
  return {hi, lo, m.fptosi(fn)};
}

// Payne-Hanek for t = |x| >= 2^20 * pi/2 (and inf/NaN, whose result the
// caller discards): the exact integer product of the 64-bit significand with
// a four-word window of 2/pi, as CUDA's __internal_trig_reduction_slowpathd.
TrigReduction reduceLargeTrigF64(const F64Ops& m, mlir::Value t) {
  constexpr double kPio2Hi = 0x1.921fb54442d18p0;
  constexpr double kPio2Lo = 0x1.1a62633145c07p-54;
  mlir::Value tBits = m.bits(t);
  // t = M * 2^(e - 62), M the significand with its implicit bit at bit 63
  // and e = biased exponent - 1024 (>= 19 here). Writing e = 64j + s, the
  // product with word k of 2/pi has weight 2^(64(j-k) + s - 126): words
  // k < j-1 only add multiples of 4, words past j+2 are below 2^-127.
  mlir::Value e = m.isub(m.iand(m.shru(tBits, 52), m.ci(0x7FF)), m.ci(1024));
  mlir::Value significand = m.ior(m.shl(tBits, 11), m.cu(1ull << 63));
  mlir::Value j = m.shrs(e, m.ci(6));
  mlir::Value s = m.iand(e, m.ci(63));
  auto word = [&](mlir::Value k) {
    mlir::Value value = m.ci(0);  // Word -1 (2/pi < 1) is zero.
    for (int index = 0; index < kTwoOverPiWords; ++index) {
      value = m.sel(m.icmp(F64Ops::IPred::eq, k, m.ci(index)),
                    m.cu(twoOverPiWord(index)), value);
    }
    return value;
  };
  // 320-bit product, words most significant first: res[0] (weight >= 4) is
  // dropped, res[1..3] carry the quadrant and 128+ fraction bits.
  mlir::Value res[5];
  mlir::Value carry = m.ci(0);
  for (int window = 3; window >= 0; --window) {
    mlir::Value k = m.iadd(j, m.ci(window - 1));
    auto [productHi, productLo] = mulWideU64(m, significand, word(k));
    mlir::Value sum = m.iadd(productLo, carry);
    mlir::Value wrapped = m.icmp(F64Ops::IPred::ult, sum, productLo);
    res[window + 1] = sum;
    carry = m.iadd(productHi, m.sel(wrapped, m.ci(1), m.ci(0)));
  }
  res[0] = carry;
  // Align so bit 63 of `hi` has weight 2^1: shift (res1, res2, res3) left by s.
  mlir::Value sIsZero = m.icmp(F64Ops::IPred::eq, s, m.ci(0));
  mlir::Value back = m.iand(m.isub(m.ci(64), s), m.ci(63));
  mlir::Value hi = m.sel(sIsZero, res[1],
                         m.ior(m.shl(res[1], s), m.shru(res[2], back)));
  mlir::Value lo = m.sel(sIsZero, res[2],
                         m.ior(m.shl(res[2], s), m.shru(res[3], back)));
  mlir::Value quadrant = m.shru(hi, 62);
  mlir::Value fracHi = m.ior(m.shl(hi, 2), m.shru(lo, 62));
  mlir::Value fracLo = m.shl(lo, 2);
  // Round to the nearest quadrant: a fraction >= 1/2 becomes -(1 - fraction).
  mlir::Value roundUp = m.icmp(F64Ops::IPred::slt, fracHi, m.ci(0));
  quadrant = m.iadd(quadrant, m.sel(roundUp, m.ci(1), m.ci(0)));
  mlir::Value negLo = m.isub(m.ci(0), fracLo);
  mlir::Value negHi =
      m.iadd(m.ixor(fracHi, m.ci(-1)),
             m.sel(m.icmp(F64Ops::IPred::eq, fracLo, m.ci(0)), m.ci(1),
                   m.ci(0)));
  fracHi = m.sel(roundUp, negHi, fracHi);
  fracLo = m.sel(roundUp, negLo, fracLo);
  // Normalize the 128-bit fraction (leading one to bit 127).
  mlir::Value hiIsZero = m.icmp(F64Ops::IPred::eq, fracHi, m.ci(0));
  fracHi = m.sel(hiIsZero, fracLo, fracHi);
  fracLo = m.sel(hiIsZero, m.ci(0), fracLo);
  mlir::Value scale = m.sel(hiIsZero, m.ci(64), m.ci(0));
  for (int step : {32, 16, 8, 4, 2, 1}) {
    mlir::Value topClear =
        m.icmp(F64Ops::IPred::eq, m.shru(fracHi, 64 - step), m.ci(0));
    fracHi = m.sel(topClear,
                   m.ior(m.shl(fracHi, step), m.shru(fracLo, 64 - step)),
                   fracHi);
    fracLo = m.sel(topClear, m.shl(fracLo, step), fracLo);
    scale = m.sel(topClear, m.iadd(scale, m.ci(step)), scale);
  }
  // Fraction = fa + fb exactly (two 53-bit slices), then times pi/2 in
  // double-word arithmetic.
  mlir::Value fa = m.mul(
      m.sitofp(m.shru(fracHi, 11)),
      powerOfTwoF64(m.b, m.loc, m.isub(m.ci(-53), scale)));
  mlir::Value fb = m.mul(
      m.sitofp(m.ior(m.shl(m.iand(fracHi, m.ci(0x7FF)), 42),
                     m.shru(fracLo, 22))),
      powerOfTwoF64(m.b, m.loc, m.isub(m.ci(-106), scale)));
  mlir::Value productHi = m.mul(fa, m.c(kPio2Hi));
  mlir::Value productErr = m.fma(fa, m.c(kPio2Hi), m.neg(productHi));
  mlir::Value productLo = m.add(
      productErr, m.add(m.mul(fa, m.c(kPio2Lo)), m.mul(fb, m.c(kPio2Hi))));
  mlir::Value yHi = m.add(productHi, productLo);
  mlir::Value yLo = m.sub(productLo, m.sub(yHi, productHi));
  return {m.sel(roundUp, m.neg(yHi), yHi), m.sel(roundUp, m.neg(yLo), yLo),
          quadrant};
}

// fdlibm __kernel_sin(x, y, iy=1) on |x| <= pi/4.
mlir::Value kernelSinF64(const F64Ops& m, mlir::Value x, mlir::Value y) {
  mlir::Value z = m.mul(x, x);
  mlir::Value v = m.mul(z, x);
  mlir::Value r = m.horner(z, {0x1.5d93a5acfd57cp-33, -0x1.ae5e68a2b9cebp-26,
                               0x1.71de357b1fe7dp-19, -0x1.a01a019c161d5p-13,
                               0x1.111111110f8a6p-7});
  return m.sub(
      x, m.sub(m.sub(m.mul(z, m.sub(m.mul(m.c(0.5), y), m.mul(v, r))), y),
               m.mul(v, m.c(-0x1.5555555555549p-3))));
}

// fdlibm __kernel_cos(x, y) on |x| <= pi/4.
mlir::Value kernelCosF64(const F64Ops& m, mlir::Value x, mlir::Value y) {
  mlir::Value z = m.mul(x, x);
  mlir::Value r = m.mul(
      z, m.horner(z, {-0x1.8fae9be8838d4p-37, 0x1.1ee9ebdb4b1c4p-29,
                      -0x1.27e4f809c52adp-22, 0x1.a01a019cb159p-16,
                      -0x1.6c16c16c15177p-10, 0x1.555555555554cp-5}));
  // qx: 0 below |x| = 0.3, 0.28125 above 0.78125, else x/4 truncated to its
  // high word (fdlibm's exact split of 1 - z/2).
  mlir::Value highWord = m.shru(m.bits(m.abs(x)), 32);
  mlir::Value qx = m.sel(
      m.icmp(F64Ops::IPred::slt, highWord, m.ci(0x3FD33333)), m.c(0.0),
      m.sel(m.icmp(F64Ops::IPred::sgt, highWord, m.ci(0x3FE90000)),
            m.c(0.28125),
            m.fromBits(m.shl(m.isub(highWord, m.ci(0x00200000)), 32))));
  mlir::Value hz = m.sub(m.mul(m.c(0.5), z), qx);
  mlir::Value a = m.sub(m.c(1.0), qx);
  return m.sub(a, m.sub(hz, m.sub(m.mul(z, r), m.mul(x, y))));
}

// sin/cos (fdlibm s_sin.c / s_cos.c) with complete range reduction: the
// Cody-Waite path inline, the Payne-Hanek path for |x| >= 2^20 * pi/2 under
// an scf.if so ordinary arguments never execute it.
mlir::Value expandSinCosF64(mlir::OpBuilder& b, mlir::Location loc,
                            mlir::Value x, bool cosine) {
  F64Ops m{b, loc};
  mlir::Type f64 = b.getF64Type();
  mlir::Type i64 = b.getI64Type();
  mlir::Value t = m.abs(x);
  mlir::Value large = m.icmp(F64Ops::IPred::sge, m.bits(t),
                             m.cu(0x413921FC00000000ull));
  auto reduction = b.create<mlir::scf::IfOp>(
      loc, mlir::TypeRange{f64, f64, i64}, large, /*withElseRegion=*/true);
  {
    mlir::OpBuilder::InsertionGuard guard(b);
    b.setInsertionPointToStart(reduction.thenBlock());
    TrigReduction slow = reduceLargeTrigF64(m, t);
    b.create<mlir::scf::YieldOp>(
        loc, mlir::ValueRange{slow.hi, slow.lo, slow.quadrant});
    b.setInsertionPointToStart(reduction.elseBlock());
    TrigReduction fast = reduceMediumTrigF64(m, t);
    b.create<mlir::scf::YieldOp>(
        loc, mlir::ValueRange{fast.hi, fast.lo, fast.quadrant});
  }
  // Odd symmetry: reduce |x| and negate for x < 0 (sign bit, so -0 -> -0).
  mlir::Value negative = m.signBit(x);
  mlir::Value hi = m.sel(negative, m.neg(reduction.getResult(0)),
                         reduction.getResult(0));
  mlir::Value lo = m.sel(negative, m.neg(reduction.getResult(1)),
                         reduction.getResult(1));
  mlir::Value n = m.sel(negative, m.isub(m.ci(0), reduction.getResult(2)),
                        reduction.getResult(2));
  mlir::Value sinValue = kernelSinF64(m, hi, lo);
  mlir::Value cosValue = kernelCosF64(m, hi, lo);
  mlir::Value quadrant = m.iand(n, m.ci(3));
  auto isQuadrant = [&](int64_t q) {
    return m.icmp(F64Ops::IPred::eq, quadrant, m.ci(q));
  };
  // sin: S, C, -S, -C; cos: C, -S, -C, S for n mod 4 = 0..3.
  mlir::Value result =
      cosine ? m.sel(isQuadrant(0), cosValue,
                     m.sel(isQuadrant(1), m.neg(sinValue),
                           m.sel(isQuadrant(2), m.neg(cosValue), sinValue)))
             : m.sel(isQuadrant(0), sinValue,
                     m.sel(isQuadrant(1), cosValue,
                           m.sel(isQuadrant(2), m.neg(sinValue),
                                 m.neg(cosValue))));
  // sin/cos(+-inf) and NaN are NaN.
  result = m.sel(m.cmp(F64Ops::FPred::UGE, t,
                       m.c(std::numeric_limits<double>::infinity())),
                 m.c(std::numeric_limits<double>::quiet_NaN()), result);
  if (!cosine) {
    // fdlibm's tiny branch is an exact identity. Select ORIGINAL integer
    // bits after all arithmetic/selects so neither -0 nor denormals change.
    auto tiny = m.icmp(F64Ops::IPred::ult,
                      m.iand(m.bits(x), m.cu(0x7fffffffffffffffull)),
                      m.cu(0x3e40000000000000ull));  // |x| < 2^-27
    result = m.fromBits(m.sel(tiny, m.bits(x), m.bits(result)));
  }
  return result;
}

// fdlibm s_atan.c, branch-free: the interval picks the reduced argument's
// numerator/denominator and the atan(c) hi/lo table entry.
mlir::Value expandAtanF64(mlir::OpBuilder& b, mlir::Location loc,
                          mlir::Value x) {
  F64Ops m{b, loc};
  using P = F64Ops::FPred;
  mlir::Value ax = m.abs(x);
  mlir::Value below0 = m.cmp(P::OLT, ax, m.c(0.4375));
  mlir::Value below1 = m.cmp(P::OLT, ax, m.c(0.6875));
  mlir::Value below2 = m.cmp(P::OLT, ax, m.c(1.1875));
  mlir::Value below3 = m.cmp(P::OLT, ax, m.c(2.4375));
  auto pick = [&](mlir::Value none, mlir::Value id0, mlir::Value id1,
                  mlir::Value id2, mlir::Value id3) {
    return m.sel(below0, none,
                 m.sel(below1, id0, m.sel(below2, id1,
                                          m.sel(below3, id2, id3))));
  };
  mlir::Value one = m.c(1.0);
  // id0: (2x-1)/(2+x), id1: (x-1)/(x+1), id2: (x-1.5)/(1+1.5x), id3: -1/x.
  mlir::Value numerator =
      pick(ax, m.sub(m.add(ax, ax), one), m.sub(ax, one),
           m.sub(ax, m.c(1.5)), m.c(-1.0));
  mlir::Value denominator =
      pick(one, m.add(m.c(2.0), ax), m.add(ax, one),
           m.add(one, m.mul(m.c(1.5), ax)), ax);
  mlir::Value xr = m.div(numerator, denominator);
  mlir::Value atanHi =
      pick(m.c(0.0), m.c(0x1.dac670561bb4fp-2), m.c(0x1.921fb54442d18p-1),
           m.c(0x1.f730bd281f69bp-1), m.c(0x1.921fb54442d18p0));
  mlir::Value atanLo =
      pick(m.c(0.0), m.c(0x1.a2b7f222f65e2p-56), m.c(0x1.1a62633145c07p-55),
           m.c(0x1.007887af0cbbdp-56), m.c(0x1.1a62633145c07p-54));
  mlir::Value z = m.mul(xr, xr);
  mlir::Value w = m.mul(z, z);
  mlir::Value s1 = m.mul(
      z, m.horner(w, {0x1.0ad3ae322da11p-6, 0x1.97b4b24760debp-5,
                      0x1.10d66a0d03d51p-4, 0x1.745cdc54c206ep-4,
                      0x1.24924920083ffp-3, 0x1.555555555550dp-2}));
  mlir::Value s2 = m.mul(
      w, m.horner(w, {-0x1.2b4442c6a6c2fp-5, -0x1.dde2d52defd9ap-5,
                      -0x1.3b0f2af749a6dp-4, -0x1.c71c6fe231671p-4,
                      -0x1.999999998ebc4p-3}));
  // atanhi - ((xr*(s1+s2) - atanlo) - xr); with hi = lo = 0 this is
  // fdlibm's xr - xr*(s1+s2).
  mlir::Value magnitude =
      m.sub(atanHi, m.sub(m.sub(m.mul(xr, m.add(s1, s2)), atanLo), xr));
  // |x| < 2^-29: atan(x) rounds to x (keeps subnormals exact).
  magnitude = m.sel(m.cmp(P::OLT, ax, m.c(0x1p-29)), ax, magnitude);
  // NaN: every interval test fails and -1/NaN propagates.
  return m.sel(m.signBit(x), m.neg(magnitude), magnitude);
}

// fdlibm e_cosh.c with a single exp: an even Taylor series below ln2/2,
// (e^x + e^-x)/2 below 22, e^x/2 up to ln(DBL_MAX), (e^(x/2)/2)*e^(x/2)
// beyond (overflowing to +inf past ~710.48).
mlir::Value expandCoshF64(mlir::OpBuilder& b, mlir::Location loc,
                          mlir::Value x) {
  F64Ops m{b, loc};
  using P = F64Ops::FPred;
  constexpr double kMidLimit = 22.0;
  const double kExpLimit = f64FromBitsHost(0x40862E4200000000ull);
  mlir::Value ax = m.abs(x);
  mlir::Value huge = m.cmp(P::UGE, ax, m.c(kExpLimit));
  mlir::Value e = expandExpF64(b, loc, m.sel(huge, m.mul(m.c(0.5), ax), ax));
  mlir::Value halfE = m.mul(m.c(0.5), e);
  mlir::Value result =
      m.sel(m.cmp(P::OLT, ax, m.c(kMidLimit)), m.add(halfE, m.div(m.c(0.5), e)),
            m.sel(huge, m.mul(halfE, e), halfE));
  // 1 + sum z^k/(2k)!, z = x^2 <= 0.1202: truncation after k = 8 < 1e-24.
  mlir::Value z = m.mul(ax, ax);
  mlir::Value series = m.add(
      m.c(1.0),
      m.mul(z, m.horner(z, {1.0 / 20922789888000.0, 1.0 / 87178291200.0,
                            1.0 / 479001600.0, 1.0 / 3628800.0,
                            1.0 / 40320.0, 1.0 / 720.0, 1.0 / 24.0, 0.5})));
  // NaN fails the compare, takes the exp path and propagates.
  return m.sel(m.cmp(P::OLT, ax, m.c(0.34657359027997264)), series, result);
}

// erf / erfc from FreeBSD/fdlibm s_erf.c (musl), all three intervals
// evaluated branch-free and selected: |x| < 0.84375 rational in x^2,
// [0.84375, 1.25) rational in |x|-1 around erf(1), [1.25, 28) erfc via
// exp(-x^2 - 0.5625 + R/S)/|x| with fdlibm's exact z*z split.
mlir::Value expandErfF64(mlir::OpBuilder& b, mlir::Location loc,
                         mlir::Value x, bool complement) {
  F64Ops m{b, loc};
  using P = F64Ops::FPred;
  constexpr double kErx = 8.45062911510467529297e-01;
  constexpr double kEfx8 = 1.02703333676410069053e+00;
  mlir::Value ax = m.abs(x);
  mlir::Value negative = m.signBit(x);
  mlir::Value one = m.c(1.0);

  // |x| < 0.84375: erf = x + x*R(x^2)/S(x^2).
  mlir::Value z = m.mul(x, x);
  mlir::Value r = m.horner(
      z, {-2.37630166566501626084e-05, -5.77027029648944159157e-03,
          -2.84817495755985104766e-02, -3.25042107247001499370e-01,
          1.28379167095512558561e-01});
  mlir::Value s = m.horner(
      z, {-3.96022827877536812320e-06, 1.32494738004321644526e-04,
          5.08130628187576562776e-03, 6.50222499887672944485e-02,
          3.97917223959155352819e-01, 1.0});
  mlir::Value y = m.div(r, s);
  mlir::Value xy = m.mul(x, y);
  mlir::Value nearZero;
  if (complement) {
    // x < 1/4 (including every negative x): 1 - (x + x*y); else the
    // cancellation-free 0.5 - ((x - 0.5) + x*y).
    nearZero = m.sel(
        m.cmp(P::OLT, x, m.c(0.25)), m.sub(one, m.add(x, xy)),
        m.sub(m.c(0.5), m.add(m.sub(x, m.c(0.5)), xy)));
  } else {
    nearZero = m.sel(m.cmp(P::OLT, ax, m.c(0x1p-28)),
                  m.mul(m.c(0.125), m.add(m.mul(m.c(8.0), x),
                                          m.mul(m.c(kEfx8), x))),
                  m.add(x, xy));
  }

  // 0.84375 <= |x| < 1.25: erf(|x|) = erx + P(s)/Q(s), s = |x| - 1.
  mlir::Value sm = m.sub(ax, one);
  mlir::Value pa = m.horner(
      sm, {-2.16637559486879084300e-03, 3.54783043256182359371e-02,
           -1.10894694282396677476e-01, 3.18346619901161753674e-01,
           -3.72207876035701323847e-01, 4.14856118683748331666e-01,
           -2.36211856075265944077e-03});
  mlir::Value qa = m.horner(
      sm, {1.19844998467991074170e-02, 1.36370839120290507362e-02,
           1.26171219808761642112e-01, 7.18286544141962662868e-02,
           5.40397917702171048937e-01, 1.06420880400844228286e-01, 1.0});
  mlir::Value pq = m.div(pa, qa);
  mlir::Value middle;
  if (complement) {
    middle = m.sel(negative, m.add(one, m.add(m.c(kErx), pq)),
                   m.sub(m.c(1.0 - kErx), pq));
  } else {
    mlir::Value erfMiddle = m.add(m.c(kErx), pq);
    middle = m.sel(negative, m.neg(erfMiddle), erfMiddle);
  }

  // 1.25 <= |x| < 28: erfc(|x|) = exp(-z*z - 0.5625) *
  // exp((z - |x|)(z + |x|) + R/S) / |x|, z = |x| with its low word cleared.
  mlir::Value inv = m.div(one, m.mul(ax, ax));
  mlir::Value nearSet =
      m.cmp(P::OLT, ax, m.c(f64FromBitsHost(0x4006DB6D00000000ull)));
  mlir::Value rr = m.hornerSelect(
      inv, nearSet,
      {-9.81432934416914548592e+00, -8.12874355063065934246e+01,
       -1.84605092906711035994e+02, -1.62396669462573470355e+02,
       -6.23753324503260060396e+01, -1.05586262253232909814e+01,
       -6.93858572707181764372e-01, -9.86494403484714822705e-03},
      {0.0, -4.83519191608651397019e+02, -1.02509513161107724954e+03,
       -6.37566443368389627722e+02, -1.60636384855821916062e+02,
       -1.77579549177547519889e+01, -7.99283237680523006574e-01,
       -9.86494292470009928597e-03});
  mlir::Value ss = m.hornerSelect(
      inv, nearSet,
      {-6.04244152148580987438e-02, 6.57024977031928170135e+00,
       1.08635005541779435134e+02, 4.29008140027567833386e+02,
       6.45387271733267880336e+02, 4.34565877475229228821e+02,
       1.37657754143519042600e+02, 1.96512716674392571292e+01, 1.0},
      {0.0, -2.24409524465858183362e+01, 4.74528541206955367215e+02,
       2.55305040643316442583e+03, 3.19985821950859553908e+03,
       1.53672958608443695994e+03, 3.25792512996573918826e+02,
       3.03380607434824582924e+01, 1.0});
  mlir::Value zl = m.fromBits(m.iand(m.bits(ax), m.cu(0xFFFFFFFF00000000ull)));
  mlir::Value tailAbs = m.div(
      m.mul(expandExpF64(b, loc, m.sub(m.neg(m.mul(zl, zl)), m.c(0.5625))),
            expandExpF64(b, loc,
                         m.add(m.mul(m.sub(zl, ax), m.add(zl, ax)),
                               m.div(rr, ss)))),
      ax);
  mlir::Value large;
  if (complement) {
    mlir::Value finite = m.sel(negative, m.sub(m.c(2.0), tailAbs), tailAbs);
    // |x| >= 28 (and +-inf): erfc underflows to 0, or is 2 for x < 0.
    large = m.sel(m.cmp(P::OLT, ax, m.c(28.0)), finite,
                  m.sel(negative, 2.0, 0.0));
  } else {
    mlir::Value magnitude = m.sel(m.cmp(P::OLT, ax, m.c(6.0)),
                                  m.sub(one, tailAbs), one);
    large = m.sel(negative, m.neg(magnitude), magnitude);
  }

  mlir::Value result =
      m.sel(m.cmp(P::OLT, ax, m.c(0.84375)), nearZero,
            m.sel(m.cmp(P::OLT, ax, m.c(1.25)), middle, large));
  // NaN fails every interval test; return it explicitly.
  return m.sel(m.cmp(P::UNO, x, x), x, result);
}

class VulkanF64MathExpansionPass final
    : public mlir::PassWrapper<VulkanF64MathExpansionPass,
                               mlir::OperationPass<mlir::ModuleOp>> {
 public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(VulkanF64MathExpansionPass)

  explicit VulkanF64MathExpansionPass(bool int64) : int64_(int64) {}

  void getDependentDialects(mlir::DialectRegistry& registry) const override {
    // sin/cos put their Payne-Hanek reduction under an scf.if.
    registry.insert<mlir::arith::ArithDialect, mlir::math::MathDialect,
                    mlir::scf::SCFDialect>();
  }

  void runOnOperation() override {
    llvm::SmallVector<mlir::Operation*, 8> expandable;
    bool valid = true;
    getOperation().walk([&](mlir::Operation* op) {
      if (op->getDialect() == nullptr ||
          op->getDialect()->getNamespace() !=
              mlir::math::MathDialect::getDialectNamespace() ||
          op->getNumResults() != 1 || !op->getResult(0).getType().isF64()) {
        return;
      }
      if (llvm::isa<mlir::math::ExpOp, mlir::math::LogOp,
                    mlir::math::TanhOp, mlir::math::PowFOp,
                    mlir::math::SinOp, mlir::math::CosOp,
                    mlir::math::AtanOp, mlir::math::ErfOp,
                    mlir::math::ErfcOp, mlir::math::CoshOp>(op)) {
        if (!int64_) {
          op->emitOpError(
              "on f64 needs shaderInt64 for its binary64 expansion; this "
              "Vulkan device does not enable it");
          valid = false;
          return;
        }
        expandable.push_back(op);
        return;
      }
      // GLSL.std.450 has 64-bit forms only for these rounding/abs/sqrt ops.
      if (!llvm::isa<mlir::math::SqrtOp, mlir::math::RsqrtOp,
                     mlir::math::AbsFOp, mlir::math::FloorOp,
                     mlir::math::CeilOp, mlir::math::RoundOp,
                     mlir::math::RoundEvenOp, mlir::math::TruncOp,
                     mlir::math::FmaOp, mlir::math::CopySignOp>(op)) {
        op->emitOpError(
            "on f64 has no Vulkan lowering: GLSL.std.450 defines it for "
            "16/32-bit floats only and no binary64 expansion exists for it");
        valid = false;
      }
    });
    if (!valid) {
      signalPassFailure();
      return;
    }
    for (mlir::Operation* op : expandable) {
      mlir::OpBuilder builder(op);
      mlir::Location loc = op->getLoc();
      mlir::Value input = op->getOperand(0);
      mlir::Value replacement;
      if (llvm::isa<mlir::math::ExpOp>(op)) {
        replacement = expandExpF64(builder, loc, input);
      } else if (llvm::isa<mlir::math::LogOp>(op)) {
        replacement = expandLogF64(builder, loc, input);
      } else if (llvm::isa<mlir::math::PowFOp>(op)) {
        replacement = expandPowF64(builder, loc, input, op->getOperand(1));
      } else if (llvm::isa<mlir::math::SinOp>(op)) {
        replacement = expandSinCosF64(builder, loc, input, /*cosine=*/false);
      } else if (llvm::isa<mlir::math::CosOp>(op)) {
        replacement = expandSinCosF64(builder, loc, input, /*cosine=*/true);
      } else if (llvm::isa<mlir::math::AtanOp>(op)) {
        replacement = expandAtanF64(builder, loc, input);
      } else if (llvm::isa<mlir::math::ErfOp>(op)) {
        replacement = expandErfF64(builder, loc, input, /*complement=*/false);
      } else if (llvm::isa<mlir::math::ErfcOp>(op)) {
        replacement = expandErfF64(builder, loc, input, /*complement=*/true);
      } else if (llvm::isa<mlir::math::CoshOp>(op)) {
        replacement = expandCoshF64(builder, loc, input);
      } else {
        replacement = expandTanhF64(builder, loc, input);
      }
      op->getResult(0).replaceAllUsesWith(replacement);
      op->erase();
    }
  }

 private:
  bool int64_;
};

std::unique_ptr<mlir::Pass> createVulkanF64MathExpansionPass(bool int64) {
  return std::make_unique<VulkanF64MathExpansionPass>(int64);
}
#endif  // SD_MLIR_HAS_MATH_DIALECT
#endif  // HAVE_MLIR

// Verify the bytecode-side interface even on bundle/disk hits, where MLIR
// reflection is skipped. Metadata cannot turn a physical shader into a direct
// descriptor shader, or silently bind a different set-zero interface.
bool vulkanArtifactInterfaceMatches(const std::vector<uint32_t>& words,
                                    const std::vector<uint32_t>& logicalBindings,
                                    bool physical) {
  if (words.size() < 5 || words[0] != 0x07230203u || logicalBindings.empty()) return false;
  std::unordered_map<uint32_t, uint32_t> binding, descriptorSet;
  bool memoryModelSeen = false;
  bool physicalAddresses = false;
  for (size_t cursor = 5; cursor < words.size();) {
    const uint32_t length = words[cursor] >> 16;
    const uint32_t opcode = words[cursor] & 0xffffu;
    if (length == 0 || length > words.size() - cursor) return false;
    if (opcode == 14u) {  // OpMemoryModel
      if (length != 3 || memoryModelSeen) return false;
      memoryModelSeen = true;
      physicalAddresses = words[cursor + 1] == 5348u;  // PhysicalStorageBuffer64
    } else if (opcode == 71u && length == 4) {  // OpDecorate
      const uint32_t target = words[cursor + 1];
      const uint32_t decoration = words[cursor + 2];
      if (decoration == 33u) {  // Binding
        if (!binding.emplace(target, words[cursor + 3]).second) return false;
      } else if (decoration == 34u) {  // DescriptorSet
        if (!descriptorSet.emplace(target, words[cursor + 3]).second) return false;
      }
    }
    cursor += length;
  }
  if (!memoryModelSeen || physicalAddresses != physical) return false;
  std::vector<uint32_t> actual;
  for (const auto& entry : binding) {
    auto set = descriptorSet.find(entry.first);
    if (set == descriptorSet.end() || set->second != 0) return false;
    actual.push_back(entry.second);
  }
  std::sort(actual.begin(), actual.end());
  const std::vector<uint32_t> expected = physical ? std::vector<uint32_t>{0u} : logicalBindings;
  return actual == expected;
}

std::string pipelineCacheKey(const std::string& opName,
                             const std::string& mlirModuleStr,
                             uint32_t pushConstantBytes) {
  return opName + "|push=" + std::to_string(pushConstantBytes) + "|" +
         mlirModuleStr;
}

// Content identity of the exact SPIR-V words a pipeline was created from.
uint64_t spirvWordsHash(const std::vector<uint32_t>& words) {
  uint64_t hash = dsp::FNV1A64_OFFSET_BASIS;
  if (!words.empty()) {
    dsp::fnv1aMix(hash, words.data(), words.size() * sizeof(uint32_t));
  }
  return hash;
}

}  // namespace

// ── Constructor / Destructor ─────────────────────────────────────────────────

VulkanPipelineCache::VulkanPipelineCache(VkDevice device, VkPhysicalDevice physDevice,
                                         const VulkanDeviceCaps& caps, int deviceId,
                                         VkPipelineCache driverPipelineCache)
    : device_(device),
      physDevice_(physDevice),
      deviceId_(deviceId),
      driverPipelineCache_(driverPipelineCache),
      apiVersion_(caps.apiVersion),
      fp16_(caps.fp16),
      storage16_(caps.storage16),
      fp64_(caps.fp64),
      int64_(caps.int64),
      int8_(caps.int8),
      int16_(caps.int16),
      bufferDeviceAddress_(caps.bufferDeviceAddress) {
  std::lock_guard<std::mutex> guard(registryMutex_);
  instances_.insert(this);
}

VulkanPipelineCache::~VulkanPipelineCache() {
  {
    std::lock_guard<std::mutex> guard(registryMutex_);
    instances_.erase(this);
  }

  // The owning device context proves its device work complete (and has torn
  // down every replay handle, releasing their pins) before destroying the
  // cache, so every resident pipeline — pinned or not — is reclaimable here.
  // Pin sets released later find this cache gone from instances_ and no-op.
  // Deferred pin sets die with the pipelines they refer to.
  {
    std::lock_guard<std::mutex> deferredGuard(deferredMutex_);
    deferredPins_.clear();
    deferredPinSets_.store(0, std::memory_order_release);
  }
  std::lock_guard<std::mutex> guard(mutex_);
  for (auto& entry : pipelines_) {
    destroyCachedPipeline(entry.second);
  }
  pipelines_.clear();
  pipelineCache_.clear();
  lru_.clear();
  evictedPipelines_.clear();
  residentModuleBytes_ = 0;
}

// ── Residency pins ──────────────────────────────────────────────────────────────

VulkanPipelinePins::~VulkanPipelinePins() { releaseAll(); }

VulkanPipelinePins::VulkanPipelinePins(VulkanPipelinePins&& other) noexcept
    : cache_(other.cache_), ids_(std::move(other.ids_)) {
  other.ids_.clear();
}

VulkanPipelinePins& VulkanPipelinePins::operator=(
    VulkanPipelinePins&& other) noexcept {
  if (this != &other) {
    releaseAll();
    cache_ = other.cache_;
    ids_ = std::move(other.ids_);
    other.ids_.clear();
  }
  return *this;
}

void VulkanPipelinePins::releaseAll() {
  VulkanPipelineCache::releasePins(cache_, ids_);
}

void VulkanPipelineCache::releasePins(VulkanPipelineCache* cache,
                                      std::unordered_set<uint64_t>& ids) {
  if (ids.empty()) return;
  {
    // The registry outlives every cache: a cache is unregistered (under this
    // mutex) before its handles are destroyed, so a pin set that outlived its
    // cache — or a recycled address — never reaches a dead object. Ids are
    // process-unique, so a recycled address cannot match a stale id.
    std::lock_guard<std::mutex> registryGuard(registryMutex_);
    if (cache != nullptr && instances_.count(cache) != 0) {
      std::lock_guard<std::mutex> guard(cache->mutex_);
      cache->unpinLocked(ids);
    }
  }
  ids.clear();
}

void VulkanPipelineCache::unpinLocked(const std::unordered_set<uint64_t>& ids) {
  bool becameEvictable = false;
  for (uint64_t id : ids) {
    auto found = pipelines_.find(id);
    if (found == pipelines_.end()) continue;
    CachedPipeline& cp = found->second;
    if (cp.pinCount > 0) --cp.pinCount;
    if (cp.pinCount > 0) continue;
    if (cp.retired) {
      // Retired by clear()/bundle rebuild while a command buffer still held
      // it; that buffer can no longer execute, so reclaim it now.
      destroyResidentLocked(id);
    } else {
      becameEvictable = true;
    }
  }
  if (becameEvictable) enforceBudgetLocked();
}

// ── Stream-ordered (deferred) pin release ──────────────────────────────────────
//
// Lock order: registryMutex_ -> deferredMutex_ (leaf). The stream query below
// runs retirement callbacks under the stream's own lock, and those callbacks
// may destroy replay handles whose pins release registry -> cache, so no
// cache, registry or deferred lock is ever held across it.

bool VulkanPipelineCache::deferredSubmissionRetired(const DeferredPinRelease& entry) {
  if (entry.sequence == 0 || entry.stream == nullptr) return true;
  auto* stream = VulkanExecutionStream::fromOpaque(entry.stream, false);
  // A destroyed stream synchronized (or, on device loss, discarded) every
  // submission it carried before going away; the unique id rejects a new
  // stream that reuses the address.
  if (stream == nullptr || stream->uniqueId() != entry.streamId) return true;
  return stream->isComplete(entry.sequence);
}

void VulkanPipelineCache::deferPinRelease(VulkanPipelinePins& pins, void* stream,
                                          uint64_t streamId, uint64_t sequence) {
  if (pins.ids_.empty()) return;
  DeferredPinRelease entry;
  entry.ids = std::move(pins.ids_);
  pins.ids_.clear();
  entry.stream = stream;
  entry.streamId = streamId;
  entry.sequence = sequence;
  std::lock_guard<std::mutex> registryGuard(registryMutex_);
  VulkanPipelineCache* cache = pins.cache_;
  // A cache already destroyed took its pipelines (and these pins) with it.
  if (cache == nullptr || instances_.count(cache) == 0) return;
  std::lock_guard<std::mutex> deferredGuard(cache->deferredMutex_);
  cache->deferredPins_.push_back(std::move(entry));
  cache->deferredPinSets_.store(cache->deferredPins_.size(), std::memory_order_release);
}

void VulkanPipelineCache::pollDeferredPinReleases() {
  if (deferredPinSets_.load(std::memory_order_acquire) == 0) return;
  std::vector<DeferredPinRelease> batch;
  {
    std::lock_guard<std::mutex> deferredGuard(deferredMutex_);
    batch.swap(deferredPins_);
    deferredPinSets_.store(0, std::memory_order_release);
  }
  std::vector<DeferredPinRelease> pending;
  for (auto& entry : batch) {
    if (deferredSubmissionRetired(entry)) {
      // Unpin; enforceBudgetLocked() then evicts them if over budget.
      releasePins(this, entry.ids);
    } else {
      pending.push_back(std::move(entry));
    }
  }
  if (pending.empty()) return;
  std::lock_guard<std::mutex> deferredGuard(deferredMutex_);
  for (auto& entry : pending) deferredPins_.push_back(std::move(entry));
  deferredPinSets_.store(deferredPins_.size(), std::memory_order_release);
}

void VulkanPipelineCache::pollDeferredPinReleasesForDevice(int deviceId) {
  std::vector<std::pair<VulkanPipelineCache*, DeferredPinRelease>> batch;
  {
    std::lock_guard<std::mutex> registryGuard(registryMutex_);
    for (VulkanPipelineCache* cache : instances_) {
      if (deviceId >= 0 && cache->deviceId_ != deviceId) continue;
      if (cache->deferredPinSets_.load(std::memory_order_acquire) == 0) continue;
      std::lock_guard<std::mutex> deferredGuard(cache->deferredMutex_);
      for (auto& entry : cache->deferredPins_) batch.emplace_back(cache, std::move(entry));
      cache->deferredPins_.clear();
      cache->deferredPinSets_.store(0, std::memory_order_release);
    }
  }
  for (auto& item : batch) {
    if (deferredSubmissionRetired(item.second)) {
      // releasePins() re-checks that the cache is still alive.
      releasePins(item.first, item.second.ids);
      continue;
    }
    std::lock_guard<std::mutex> registryGuard(registryMutex_);
    if (instances_.count(item.first) == 0) continue;
    std::lock_guard<std::mutex> deferredGuard(item.first->deferredMutex_);
    item.first->deferredPins_.push_back(std::move(item.second));
    item.first->deferredPinSets_.store(item.first->deferredPins_.size(),
                                       std::memory_order_release);
  }
}

size_t VulkanPipelineCache::deferredPinReleaseCount() const {
  std::lock_guard<std::mutex> deferredGuard(deferredMutex_);
  return deferredPins_.size();
}

// ── Residency LRU ───────────────────────────────────────────────────────────────

VulkanPipelineCache::CachedPipeline& VulkanPipelineCache::insertLiveLocked(
    const std::string& cacheKey, CachedPipeline cp) {
  cp.id = nextPipelineId_.fetch_add(1, std::memory_order_relaxed);
  cp.cacheKey = cacheKey;
  cp.pinCount = 0;
  cp.retired = false;
  lru_.push_front(cp.id);
  cp.lruPos = lru_.begin();
  residentModuleBytes_ += cp.residentBytes;
  const uint64_t id = cp.id;
  CachedPipeline& slot = pipelines_.emplace(id, std::move(cp)).first->second;
  pipelineCache_[cacheKey] = id;
  return slot;
}

void VulkanPipelineCache::touchLocked(CachedPipeline& cp) {
  if (!cp.retired && cp.lruPos != lru_.begin()) {
    lru_.splice(lru_.begin(), lru_, cp.lruPos);
  }
}

void VulkanPipelineCache::pinAndResolveLocked(CachedPipeline& cp,
                                              VulkanPipelinePins& pins,
                                              VulkanResolvedPipeline& out) {
  if (pins.ids_.insert(cp.id).second) ++cp.pinCount;
  out.pipeline = cp.pipeline;
  out.layout = cp.layout;
  out.descSetLayout = cp.descSetLayout;
  out.descriptorBindings = cp.descriptorBindings;
  out.bufferAddresses = cp.bufferAddresses;
}

void VulkanPipelineCache::retireLocked(uint64_t id) {
  auto found = pipelines_.find(id);
  if (found == pipelines_.end()) return;
  CachedPipeline& cp = found->second;
  if (!cp.retired) {
    auto lookup = pipelineCache_.find(cp.cacheKey);
    if (lookup != pipelineCache_.end() && lookup->second == id) {
      pipelineCache_.erase(lookup);
    }
    lru_.erase(cp.lruPos);
    cp.retired = true;
  }
  if (cp.pinCount == 0) {
    destroyResidentLocked(id);
    return;
  }
  // Pinned: a recorded command buffer may still execute it. The words are
  // only needed for lookups/exports, which a retired entry no longer serves.
  cp.bytecode.clear();
  cp.bytecode.shrink_to_fit();
}

void VulkanPipelineCache::destroyResidentLocked(uint64_t id) {
  auto found = pipelines_.find(id);
  if (found == pipelines_.end()) return;
  destroyCachedPipeline(found->second);
  residentModuleBytes_ -= found->second.residentBytes;
  pipelines_.erase(found);
}

void VulkanPipelineCache::enforceBudgetLocked() {
  auto& knobs = sd::Environment::getInstance().triton();
  const int64_t budget = knobs.moduleResidencyBudgetBytes();
  if (budget <= 0 || residentModuleBytes_ <= budget) return;

  // Least recently used first (lru_ back). Pinned pipelines are referenced by
  // a recorded command buffer that may still execute and are skipped.
  for (auto it = lru_.end(); it != lru_.begin() && residentModuleBytes_ > budget;) {
    --it;
    const uint64_t id = *it;
    auto found = pipelines_.find(id);
    if (found == pipelines_.end()) {
      it = lru_.erase(it);
      continue;
    }
    CachedPipeline& cp = found->second;
    if (cp.pinCount > 0) continue;

    const int64_t bytes = cp.residentBytes;
    DSP_DIAG(MEMORY,
             "VulkanPipelineCache: evicting LRU pipeline id=%llu (%lld bytes) on "
             "device %d (resident=%lld budget=%lld)",
             static_cast<unsigned long long>(id), static_cast<long long>(bytes),
             deviceId_, static_cast<long long>(residentModuleBytes_),
             static_cast<long long>(budget));
    // Keep the exact words so the next acquire rebuilds this pipeline
    // without lowering MLIR or touching disk (the Tier-1/bundle files are
    // never modified by eviction).
    EvictedPipeline evicted;
    evicted.bytecode = std::move(cp.bytecode);
    evicted.descriptorBindings = cp.descriptorBindings;
    evicted.artifactKey = cp.artifactKey;
    evicted.targetCaps = cp.targetCaps;
    evicted.bufferAddresses = cp.bufferAddresses;
    if (!evicted.bytecode.empty()) {
      evictedPipelines_[cp.cacheKey] = std::move(evicted);
    }
    pipelineCache_.erase(cp.cacheKey);
    it = lru_.erase(it);
    destroyResidentLocked(id);
    knobs.recordModuleEviction(bytes);
  }

  if (residentModuleBytes_ > budget) {
    residencyWarn_.checkPinnedOverBudget(
        "VulkanPipelineCache", deviceId_, residentModuleBytes_, budget,
        "Every resident pipeline is pinned by a live recorded replay; raise "
        "the module-residency budget or free compiled DSP plans.");
  }
}

// ── Public API ───────────────────────────────────────────────────────────────

bool VulkanPipelineCache::acquire(
    const std::string& opName, const std::string& mlirModuleStr,
    VkDevice device, const GraphCompilationPolicy& compilationPolicy,
    uint32_t pushConstantBytes, VulkanPipelinePins& pins,
    VulkanResolvedPipeline& out) {
  out = VulkanResolvedPipeline{};
  // Stream-ordered release point (before mutex_: the completion query may
  // run stream callbacks that release pins): pins of handles destroyed with
  // a replay in flight become evictable once that replay retired, so the
  // budget check after this acquire can reclaim them.
  pollDeferredPinReleases();
  // A pin set describes pipelines of one cache. Rebinding releases the old
  // pins first, before mutex_ is taken (release locks registry -> cache).
  if (pins.cache_ != this) {
    pins.releaseAll();
    pins.cache_ = this;
  }
  std::lock_guard<std::mutex> guard(mutex_);
  tlsLastCompileFailureReason.clear();
  const bool physicalInterface = mlirModuleStr.find("nd4j.buffer_device_address") != std::string::npos;
  if (physicalInterface && !bufferDeviceAddress_) {
    recordCompileFailure("buffer-address kernel requested on a logical device without enabled bufferDeviceAddress");
    return false;
  }

  const VulkanSpirvDiskCache::DeviceCapsKey capsKey{
      apiVersion_, fp16_, storage16_, fp64_, int64_, int8_, int16_};
  const bool allowRuntimeCompilation =
      compilationPolicy.runtimeCompilationAllowed;
  const std::string& artifactDirectory =
      compilationPolicy.runtimeArtifactDirectory;
  const std::string& outputDirectory =
      compilationPolicy.artifactOutputDirectory;
  const bool diskCacheActive =
      allowRuntimeCompilation && VulkanSpirvDiskCache::active();

  // The Vulkan pipeline layout is part of pipeline identity. Keep the
  // push-constant interface in the key without special-casing operation names.
  const std::string cacheKey =
      pipelineCacheKey(opName, mlirModuleStr, pushConstantBytes);

  // Offline bundle generation publishes the exact words behind the returned
  // pipeline, whichever source produced it; a failed write fails the lookup.
  // On success the pipeline is pinned and resolved into `out` BEFORE the
  // budget is enforced, so the pipeline being returned can never be its
  // victim; everything else unpinned is fair game, least recently used first.
  auto publish = [&](CachedPipeline& pipeline) -> bool {
    if (!outputDirectory.empty() &&
        !exportPipelineArtifact(outputDirectory, opName, pipeline,
                                mlirModuleStr)) {
      enforceBudgetLocked();
      return false;
    }
    pinAndResolveLocked(pipeline, pins, out);
    enforceBudgetLocked();
    // Shared module-residency warning (same knobs, latch and fire counter as
    // Triton's CUmodule residency). Checked on every resolution, hits
    // included, so a re-armed latch reports modules that are already
    // resident. One atomic load while the threshold is disabled.
    residencyWarn_.check(
        "VulkanPipelineCache", deviceId_, residentModuleBytes_,
        sd::Environment::getInstance().triton().moduleResidencyBudgetBytes(),
        "Lower the module-residency budget to evict unpinned pipelines, or "
        "raise ND4J_TRITON_MODULE_RESIDENCY_WARN_BYTES to silence.");
    return true;
  };

  if (!allowRuntimeCompilation) {
    // A precompiled-only caller must prove a device-compatible bundle artifact
    // exists, and must execute exactly those words, even when another context
    // (JIT or a different bundle) already populated the in-memory cache.
    if (artifactDirectory.empty()) {
      tlsLastCompileFailureReason =
          "precompiled-only MISS for op '" + opName +
          "' (bundle artifact directory is empty)";
      DSP_DIAG(COMPILE, "VulkanPipelineCache: %s",
               tlsLastCompileFailureReason.c_str());
      return false;
    }
    const std::string verifiedKey = artifactDirectory + '\n' + cacheKey;
    auto verified = verifiedBundleArtifacts_.find(verifiedKey);
    if (verified == verifiedBundleArtifacts_.end()) {
      VerifiedBundleArtifact artifact;
      if (!VulkanSpirvDiskCache::loadCompatibleFromDirectory(
              artifactDirectory, mlirModuleStr, pushConstantBytes, capsKey,
              opName, artifact.spirv.bytecode,
              artifact.spirv.descriptorBindings, &artifact.artifactKey,
              &artifact.targetCaps)) {
        tlsLastCompileFailureReason =
            "precompiled-only MISS for op '" + opName + "' exactKey=" +
            VulkanSpirvDiskCache::computeKey(mlirModuleStr, pushConstantBytes,
                                             capsKey) +
            " directory=" + artifactDirectory +
            " (compatible targets also checked)";
        DSP_DIAG(COMPILE, "VulkanPipelineCache: %s",
                 tlsLastCompileFailureReason.c_str());
        return false;
      }
      if (!vulkanArtifactInterfaceMatches(artifact.spirv.bytecode,
                                          artifact.spirv.descriptorBindings,
                                          physicalInterface)) {
        recordCompileFailure(
            "precompiled-only MISS for op '%s': bundle artifact %s in %s "
            "disagrees with the recorded operand addressing/interface ABI",
            opName.c_str(), artifact.artifactKey.c_str(),
            artifactDirectory.c_str());
        return false;
      }
      artifact.spirvHash = spirvWordsHash(artifact.spirv.bytecode);
      verified =
          verifiedBundleArtifacts_.emplace(verifiedKey, std::move(artifact))
              .first;
    }
    const VerifiedBundleArtifact& bundle = verified->second;

    auto it = pipelineCache_.find(cacheKey);
    if (it != pipelineCache_.end()) {
      CachedPipeline& live = pipelines_.at(it->second);
      if (live.spirvHash == bundle.spirvHash &&
          live.bytecode.size() == bundle.spirv.bytecode.size()) {
        totalCacheHits_.fetch_add(1, std::memory_order_relaxed);
        // A resident module reused by content (Environment
        // moduleResidencySharedHitCount, shared with Triton).
        sd::Environment::getInstance().triton().recordModuleSharedHit();
        DSP_DIAG(COMPILE,
                 "VulkanPipelineCache: cache HIT for op '%s' (bundle bytes "
                 "verified)",
                 opName.c_str());
        touchLocked(live);
        return publish(live);
      }
      // Same MLIR identity, different words (JIT output or another bundle):
      // retire the lookup entry — destroyed now if unpinned, else when the
      // last recorded command buffer holding it releases its pin — and
      // rebuild from the verified bundle bytes.
      DSP_DIAG(COMPILE,
               "VulkanPipelineCache: in-memory pipeline for op '%s' was not "
               "built from bundle artifact %s; rebuilding from the bundle",
               opName.c_str(), bundle.artifactKey.c_str());
      retireLocked(it->second);
    }

    // The bundle bytes are authoritative here; an evicted copy of the same
    // words makes this rebuild a reload rather than a fresh build.
    bool reloaded = false;
    auto evicted = evictedPipelines_.find(cacheKey);
    if (evicted != evictedPipelines_.end()) {
      reloaded = spirvWordsHash(evicted->second.bytecode) == bundle.spirvHash;
      evictedPipelines_.erase(evicted);
    }

    totalPipelineCompiles_.fetch_add(1, std::memory_order_relaxed);
    CachedPipeline cp;
    if (!buildCachedPipeline(opName, bundle.spirv, physicalInterface, device,
                             pushConstantBytes, bundle.artifactKey,
                             bundle.targetCaps, cp)) {
      return false;
    }
    // The words came from the on-disk bundle artifact (no lowering): a disk
    // load, unless the evicted tier already held exactly these words.
    if (reloaded) {
      sd::Environment::getInstance().triton().recordModuleReload();
    } else {
      sd::Environment::getInstance().triton().recordModuleDiskLoad();
    }
    CachedPipeline& inserted = insertLiveLocked(cacheKey, std::move(cp));
    DSP_DIAG(COMPILE,
             "VulkanPipelineCache: cached bundle pipeline for op '%s' "
             "(artifact=%s total=%zu reload=%d)",
             opName.c_str(), inserted.artifactKey.c_str(),
             pipelineCache_.size(), reloaded ? 1 : 0);
    return publish(inserted);
  }

  auto it = pipelineCache_.find(cacheKey);
  if (it != pipelineCache_.end()) {
    CachedPipeline& live = pipelines_.at(it->second);
    totalCacheHits_.fetch_add(1, std::memory_order_relaxed);
    sd::Environment::getInstance().triton().recordModuleSharedHit();
    DSP_DIAG(COMPILE, "VulkanPipelineCache: cache HIT for op '%s'",
             opName.c_str());
    touchLocked(live);
    return publish(live);
  }

  DSP_DIAG(COMPILE, "VulkanPipelineCache: cache MISS for op '%s'",
           opName.c_str());
  totalPipelineCompiles_.fetch_add(1, std::memory_order_relaxed);

  // Evicted under the residency budget: rebuild from the exact words this
  // cache already validated and ran — no MLIR lowering, no disk I/O. A
  // reload, not a SPIR-V compile.
  auto evicted = evictedPipelines_.find(cacheKey);
  if (evicted != evictedPipelines_.end()) {
    SpirvModule words;
    words.bytecode = std::move(evicted->second.bytecode);
    words.descriptorBindings = std::move(evicted->second.descriptorBindings);
    const std::string evictedArtifactKey = evicted->second.artifactKey;
    const VulkanSpirvDiskCache::DeviceCapsKey evictedCaps =
        evicted->second.targetCaps;
    evictedPipelines_.erase(evicted);
    CachedPipeline cp;
    if (!buildCachedPipeline(opName, std::move(words), physicalInterface,
                             device, pushConstantBytes, evictedArtifactKey,
                             evictedCaps, cp)) {
      return false;
    }
    sd::Environment::getInstance().triton().recordModuleReload();
    CachedPipeline& inserted = insertLiveLocked(cacheKey, std::move(cp));
    DSP_DIAG(COMPILE,
             "VulkanPipelineCache: rebuilt evicted pipeline for op '%s' from "
             "retained SPIR-V (total=%zu)",
             opName.c_str(), pipelineCache_.size());
    return publish(inserted);
  }

  // Prefer bundle-owned artifacts. Development/JVM callers may then consult the
  // process cache and finally lower MLIR on a miss. The artifact key and target
  // caps follow the words actually used, so an export republishes a compatible
  // (lower-target) bundle artifact under its own target, never the device's.
  SpirvModule spirv;
  std::string artifactKey;
  VulkanSpirvDiskCache::DeviceCapsKey targetCaps = capsKey;
  bool loaded = false;
  if (!artifactDirectory.empty()) {
    loaded = VulkanSpirvDiskCache::loadCompatibleFromDirectory(
        artifactDirectory, mlirModuleStr, pushConstantBytes, capsKey, opName,
        spirv.bytecode, spirv.descriptorBindings, &artifactKey, &targetCaps);
    if (loaded) {
      DSP_DIAG(COMPILE,
               "VulkanPipelineCache: bundle artifact HIT for op '%s'",
               opName.c_str());
    } else {
      targetCaps = capsKey;
    }
  }
  if (!loaded) {
    artifactKey =
        VulkanSpirvDiskCache::computeKey(mlirModuleStr, pushConstantBytes, capsKey);
  }
  if (!loaded && diskCacheActive) {
    loaded = VulkanSpirvDiskCache::load(artifactKey, opName, spirv.bytecode,
                                        spirv.descriptorBindings);
    if (loaded) {
      DSP_DIAG(COMPILE,
               "VulkanPipelineCache: Tier-1 disk HIT for op '%s' — "
               "MLIR pipeline skipped",
               opName.c_str());
    }
  }
  const bool freshlyLowered = !loaded;
  if (freshlyLowered) {
    totalSpirvCompiles_.fetch_add(1, std::memory_order_relaxed);
    spirv = mlirToSpirv(mlirModuleStr, pushConstantBytes);
    if (spirv.empty()) {
      const std::string cause = tlsLastCompileFailureReason;
      recordCompileFailure("mlirToSpirv failed for op '%s': %s", opName.c_str(),
                           cause.empty() ? "no diagnostic" : cause.c_str());
      return false;
    }
  }

  CachedPipeline cp;
  if (!buildCachedPipeline(opName, std::move(spirv), physicalInterface, device,
                           pushConstantBytes, artifactKey, targetCaps, cp)) {
    return false;
  }
  // Environment moduleResidencyCompileCount / moduleResidencyDiskLoadCount
  // (shared with Triton): a module lowered here vs. words read from a bundle
  // artifact or the Tier-1 disk cache. Counted once the pipeline exists.
  if (freshlyLowered) {
    sd::Environment::getInstance().triton().recordModuleCompile();
  } else {
    sd::Environment::getInstance().triton().recordModuleDiskLoad();
  }

  // The process-wide Tier-1 cache only receives words this process lowered.
  if (diskCacheActive && freshlyLowered) {
    VulkanSpirvDiskCache::store(artifactKey, opName, cp.bytecode,
                                cp.descriptorBindings, pushConstantBytes,
                                targetCaps, mlirModuleStr);
  }

  CachedPipeline& inserted = insertLiveLocked(cacheKey, std::move(cp));
  DSP_DIAG(COMPILE,
           "VulkanPipelineCache: cached new pipeline for op '%s' (total=%zu)",
           opName.c_str(), pipelineCache_.size());
  return publish(inserted);
}

bool VulkanPipelineCache::buildCachedPipeline(
    const std::string& opName, SpirvModule spirv, bool physicalInterface,
    VkDevice device, uint32_t pushConstantBytes, const std::string& artifactKey,
    const VulkanSpirvDiskCache::DeviceCapsKey& targetCaps, CachedPipeline& out) {
  if (!vulkanArtifactInterfaceMatches(spirv.bytecode, spirv.descriptorBindings,
                                      physicalInterface)) {
    recordCompileFailure(
        "SPIR-V bytecode addressing/interface for op '%s' (artifact %s) "
        "disagrees with the recorded operand ABI",
        opName.c_str(), artifactKey.c_str());
    return false;
  }

  CachedPipeline cp;
  cp.descriptorBindings = spirv.descriptorBindings;
  cp.pushConstantBytes = pushConstantBytes;
  cp.bufferAddresses = physicalInterface;
  const std::vector<uint32_t> deviceBindings = physicalInterface
      ? std::vector<uint32_t>{0u} : cp.descriptorBindings;
  cp.pipeline = createComputePipeline(
      spirv.bytecode, deviceBindings, device, pushConstantBytes,
      cp.layout, cp.descSetLayout);
  if (cp.pipeline == VK_NULL_HANDLE) {
    const std::string cause = tlsLastCompileFailureReason;
    recordCompileFailure("createComputePipeline failed for op '%s': %s",
                         opName.c_str(),
                         cause.empty() ? "no diagnostic" : cause.c_str());
    return false;
  }
  cp.spirvHash = spirvWordsHash(spirv.bytecode);
  cp.residentBytes =
      static_cast<int64_t>(spirv.bytecode.size() * sizeof(uint32_t));
  cp.bytecode = std::move(spirv.bytecode);
  cp.artifactKey = artifactKey;
  cp.targetCaps = targetCaps;
  // Residency is accounted when the caller inserts it (insertLiveLocked).
  out = std::move(cp);
  return true;
}

bool VulkanPipelineCache::exportPipelineArtifact(
    const std::string& outputDirectory, const std::string& opName,
    const CachedPipeline& pipeline, const std::string& mlirModuleStr) {
  const std::string exportKey = outputDirectory + '\n' + pipeline.artifactKey;
  if (exportedArtifacts_.count(exportKey) != 0) return true;
  if (!VulkanSpirvDiskCache::storeToDirectory(
          outputDirectory, pipeline.artifactKey, opName, pipeline.bytecode,
          pipeline.descriptorBindings, pipeline.pushConstantBytes,
          pipeline.targetCaps, mlirModuleStr)) {
    recordCompileFailure(
        "bundle export failed for op '%s': could not write artifact %s to %s",
        opName.c_str(), pipeline.artifactKey.c_str(), outputDirectory.c_str());
    return false;
  }
  exportedArtifacts_.insert(exportKey);
  DSP_DIAG(COMPILE,
           "VulkanPipelineCache: exported artifact %s for op '%s' to %s",
           pipeline.artifactKey.c_str(), opName.c_str(),
           outputDirectory.c_str());
  return true;
}

void VulkanPipelineCache::clear() {
  std::lock_guard<std::mutex> guard(mutex_);
  // Vulkan command buffers retain raw pipeline/layout handles, and every
  // holder of such a buffer that may still execute holds a pin. Unpinned
  // pipelines are therefore reclaimed now; pinned ones are retired and
  // reclaimed when their last pin is released.
  std::vector<uint64_t> live;
  live.reserve(pipelineCache_.size());
  for (const auto& entry : pipelineCache_) live.push_back(entry.second);
  for (uint64_t id : live) retireLocked(id);
  pipelineCache_.clear();
  lru_.clear();
  // Invalidation means "rebuild from source": evicted words are dropped too.
  evictedPipelines_.clear();
  // Bundle files may have been replaced since they were verified/exported.
  verifiedBundleArtifacts_.clear();
  exportedArtifacts_.clear();
}

size_t VulkanPipelineCache::size() const {
  std::lock_guard<std::mutex> guard(mutex_);
  return pipelineCache_.size();
}

size_t VulkanPipelineCache::pinnedCount() const {
  std::lock_guard<std::mutex> guard(mutex_);
  size_t pinned = 0;
  for (const auto& entry : pipelines_) {
    if (entry.second.pinCount > 0) ++pinned;
  }
  return pinned;
}

int64_t VulkanPipelineCache::residentModuleBytes() const {
  std::lock_guard<std::mutex> guard(mutex_);
  return residentModuleBytes_;
}

int64_t VulkanPipelineCache::residentBytesForDevice(int deviceId) {
  std::lock_guard<std::mutex> registryGuard(registryMutex_);
  int64_t total = 0;
  for (auto* cache : instances_) {
    if (cache == nullptr || cache->deviceId_ != deviceId) continue;
    std::lock_guard<std::mutex> guard(cache->mutex_);
    total += cache->residentModuleBytes_;
  }
  return total;
}

int64_t VulkanPipelineCache::pinnedBytesForDevice(int deviceId) {
  std::lock_guard<std::mutex> registryGuard(registryMutex_);
  int64_t total = 0;
  for (auto* cache : instances_) {
    if (cache == nullptr || cache->deviceId_ != deviceId) continue;
    std::lock_guard<std::mutex> guard(cache->mutex_);
    for (const auto& entry : cache->pipelines_) {
      if (entry.second.pinCount > 0) total += static_cast<int64_t>(entry.second.residentBytes);
    }
  }
  return total;
}

std::string VulkanPipelineCache::residentModuleKeysForDevice(int deviceId) {
  std::vector<std::string> lines;
  {
    std::lock_guard<std::mutex> registryGuard(registryMutex_);
    for (auto* cache : instances_) {
      if (cache == nullptr || cache->deviceId_ != deviceId) continue;
      std::lock_guard<std::mutex> guard(cache->mutex_);
      for (const auto& entry : cache->pipelines_) {
        const CachedPipeline& cp = entry.second;
        char line[96];
        std::snprintf(line, sizeof(line), "%016llx/%u pinned=%d",
                      static_cast<unsigned long long>(cp.spirvHash),
                      static_cast<unsigned>(cp.pushConstantBytes), cp.pinCount > 0 ? 1 : 0);
        lines.emplace_back(line);
      }
    }
  }
  std::sort(lines.begin(), lines.end());
  std::string out;
  for (const auto& line : lines) {
    out += line;
    out += '\n';
  }
  return out;
}

int64_t VulkanPipelineCache::enforceBudgetForDevice(int deviceId) {
  // Stream-ordered pin releases first (outside every cache lock: the
  // completion query may run retirement callbacks), so pipelines whose last
  // recorded submission retired are evictable by the sweep below.
  pollDeferredPinReleasesForDevice(deviceId);
  {
    std::lock_guard<std::mutex> registryGuard(registryMutex_);
    for (auto* cache : instances_) {
      if (cache == nullptr || cache->deviceId_ != deviceId) continue;
      std::lock_guard<std::mutex> guard(cache->mutex_);
      cache->enforceBudgetLocked();
    }
  }
  return residentBytesForDevice(deviceId);
}

std::string VulkanPipelineCache::withBufferAddresses(const std::string& source) {
  if (source.find("nd4j.buffer_device_address") != std::string::npos) return source;
  std::string marked = source;
  const auto plain = marked.find("module {");
  if (plain != std::string::npos) {
    marked.insert(plain + 6, " attributes {nd4j.buffer_device_address}");
    return marked;
  }
  const auto attributes = marked.find("module attributes {");
  if (attributes != std::string::npos) {
    marked.insert(attributes + std::string("module attributes {").size(),
                  "nd4j.buffer_device_address, ");
    return marked;
  }
  return {};
}

uint64_t VulkanPipelineCache::totalKernelLaunches() {
  return totalKernelLaunches_.load(std::memory_order_relaxed);
}

uint64_t VulkanPipelineCache::totalCacheHits() {
  return totalCacheHits_.load(std::memory_order_relaxed);
}

const std::string& VulkanPipelineCache::lastCompileFailureReason() {
  return tlsLastCompileFailureReason;
}

void VulkanPipelineCache::recordKernelLaunches(uint64_t launches) {
  totalKernelLaunches_.fetch_add(launches, std::memory_order_relaxed);
}

void VulkanPipelineCache::resetCounters() {
  totalKernelLaunches_.store(0, std::memory_order_relaxed);
  totalCacheHits_.store(0, std::memory_order_relaxed);
  resetCompileCounters();
}

uint64_t VulkanPipelineCache::totalPipelineCompiles() {
  return totalPipelineCompiles_.load(std::memory_order_relaxed);
}

uint64_t VulkanPipelineCache::totalSpirvCompiles() {
  return totalSpirvCompiles_.load(std::memory_order_relaxed);
}

void VulkanPipelineCache::resetCompileCounters() {
  totalPipelineCompiles_.store(0, std::memory_order_relaxed);
  totalSpirvCompiles_.store(0, std::memory_order_relaxed);
}

void VulkanPipelineCache::invalidateAll() {
  std::lock_guard<std::mutex> registryGuard(registryMutex_);
  for (auto* cache : instances_) {
    if (cache != nullptr) cache->clear();
  }
}

// ── Private helpers ──────────────────────────────────────────────────────────

VulkanPipelineCache::SpirvModule VulkanPipelineCache::mlirToSpirv(
    const std::string& mlirModuleStr, uint32_t pushConstantBytes) {
#if defined(HAVE_MLIR) && HAVE_MLIR
  // Create a fresh MLIR context and load ALL dialects required by the combined
  // lowering pipeline:
  //   • Linalg / Arith / MemRef / SCF / Func — used by VulkanOpLowerings patterns
  //   • GPU / SPIR-V                          — used by the existing GPU→SPIR-V passes
  mlir::MLIRContext ctx;
  ctx.loadDialect<mlir::linalg::LinalgDialect>();
  ctx.loadDialect<mlir::arith::ArithDialect>();
  ctx.loadDialect<mlir::memref::MemRefDialect>();
  ctx.loadDialect<mlir::scf::SCFDialect>();
  ctx.loadDialect<mlir::func::FuncDialect>();
  ctx.loadDialect<mlir::gpu::GPUDialect>();
  ctx.loadDialect<mlir::spirv::SPIRVDialect>();
#ifdef SD_MLIR_HAS_MATH_DIALECT
  ctx.loadDialect<mlir::math::MathDialect>();
#endif

  // Collect every MLIR diagnostic (parse errors, emitOpError from lowerings,
  // legalization failures) so a failed compile reports its exact cause to the
  // caller instead of only to stderr.
  std::string mlirDiagnostics;
  mlir::ScopedDiagnosticHandler diagnosticCollector(
      &ctx, [&mlirDiagnostics](mlir::Diagnostic& diag) {
        llvm::raw_string_ostream os(mlirDiagnostics);
        if (!mlirDiagnostics.empty()) os << "; ";
        os << diag.getLocation() << ": " << diag.str();
        for (const mlir::Diagnostic& note : diag.getNotes()) {
          os << " (note: " << note.str() << ")";
        }
        os.flush();
        return mlir::success();
      });

  // Parse the textual MLIR module.
  mlir::OwningOpRef<mlir::ModuleOp> moduleOp =
      mlir::parseSourceString<mlir::ModuleOp>(mlirModuleStr, &ctx);
  if (!moduleOp) {
    sd_printf("VulkanPipelineCache: failed to parse MLIR module:\n%s\n",
              mlirModuleStr.c_str());
    recordCompileFailure("MLIR parse failed: %s", mlirDiagnostics.c_str());
    return {};
  }

  const bool physicalInterface = (*moduleOp)->hasAttr("nd4j.buffer_device_address");
  const bool use64BitIndex = vulkanModuleNeeds64BitIndex(*moduleOp);
  if (use64BitIndex && !int64_) {
    recordCompileFailure("kernel addressing exceeds 32-bit indices but the logical device has no shaderInt64");
    return {};
  }

  // Describe the exact contract enabled on this logical device. Vulkan 1.0,
  // 1.1, and 1.2 admit SPIR-V 1.0, 1.3, and 1.5 respectively. Optional numeric
  // capabilities are present only when VulkanDeviceContext enabled the matching
  // feature in VkDeviceCreateInfo; the compiler may not assume more than that.
  mlir::spirv::Version targetVersion = mlir::spirv::Version::V_1_0;
  if (apiVersion_ >= VK_API_VERSION_1_2) {
    targetVersion = mlir::spirv::Version::V_1_5;
  } else if (apiVersion_ >= VK_API_VERSION_1_1) {
    targetVersion = mlir::spirv::Version::V_1_3;
  }

  llvm::SmallVector<mlir::spirv::Capability, 6> targetCapabilities{
      mlir::spirv::Capability::Shader};
  llvm::SmallVector<mlir::spirv::Extension, 2> targetExtensions;
  if (physicalInterface) {
    targetCapabilities.push_back(mlir::spirv::Capability::PhysicalStorageBufferAddresses);
    targetExtensions.push_back(mlir::spirv::Extension::SPV_KHR_physical_storage_buffer);
  }

  // StorageBuffer became core in SPIR-V 1.3. The Vulkan 1.0 target needs its
  // KHR extension explicitly in the target environment.
  if (apiVersion_ < VK_API_VERSION_1_1) {
    targetExtensions.push_back(
        mlir::spirv::Extension::SPV_KHR_storage_buffer_storage_class);
  }
  if (fp16_) {
    targetCapabilities.push_back(mlir::spirv::Capability::Float16);
  }
  if (storage16_) {
    targetCapabilities.push_back(
        mlir::spirv::Capability::StorageBuffer16BitAccess);
    if (apiVersion_ < VK_API_VERSION_1_1) {
      targetExtensions.push_back(mlir::spirv::Extension::SPV_KHR_16bit_storage);
    }
  }
  if (fp64_) {
    targetCapabilities.push_back(mlir::spirv::Capability::Float64);
  }
  if (int64_) {
    targetCapabilities.push_back(mlir::spirv::Capability::Int64);
  }
  if (int8_) {
    targetCapabilities.push_back(mlir::spirv::Capability::Int8);
  }
  // Without Int16, SPIR-V conversion widens i16 scalars to i32 while a 16-bit
  // storage buffer keeps i16 elements, so i16 loads and stores fail to legalize.
  if (int16_) {
    targetCapabilities.push_back(mlir::spirv::Capability::Int16);
  }

  auto targetTriple = mlir::spirv::VerCapExtAttr::get(
      targetVersion, targetCapabilities, targetExtensions, &ctx);
  auto targetEnv = mlir::spirv::TargetEnvAttr::get(
      targetTriple, mlir::spirv::getDefaultResourceLimits(&ctx),
      mlir::spirv::ClientAPI::Vulkan);
  (*moduleOp)->setAttr(mlir::spirv::getTargetEnvAttrName(), targetEnv);

  // ── Pass pipeline ──────────────────────────────────────────────────────────
  //
  // Stage 1 — nd4j VulkanOpLowerings (matmul, rms_norm, rope → SCF/Arith).
  //   Applied as a partial conversion so that ops we do NOT own are left
  //   untouched for Stage 2 and later passes.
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

  mlir::PassManager pm(&ctx);

  // ── Stage 1: VulkanOpLowerings (our custom patterns) ─────────────────────
  // createVulkanOpLoweringPass() wraps populateVulkanLoweringPatterns() in an
  // OperationPass<ModuleOp> that uses applyPartialConversion.
  pm.addPass(sd::graph::createVulkanOpLoweringPass());

  // ── Intermediate cleanup after Stage 1 ───────────────────────────────────
  pm.addPass(mlir::createCanonicalizerPass());
  pm.addPass(mlir::createCSEPass());
#ifdef SD_MLIR_HAS_MATH_DIALECT
  // f64 transcendentals (exp/log/tanh/pow/sin/cos/atan/erf/erfc/cosh) have no
  // GLSL.std.450 form; expand them to binary64 sequences before outlining.
  if (fp64_) {
    pm.addPass(createVulkanF64MathExpansionPass(int64_));
  }
#endif
  // BF16 (Triton contract: native bf16 carriers, f32 compute, RNE store):
  // legalize any remaining bf16 compute into f32, then store bf16 as its raw
  // 16-bit pattern (see VulkanBf16StoragePass). Only modules that carry bf16
  // run these passes, so every other kernel's SPIR-V is unchanged.
  if (vulkanFirstBf16Operation(*moduleOp) != nullptr) {
#ifdef SD_MLIR_HAS_MATH_DIALECT
    mlir::math::MathExtendToSupportedTypesOptions mathOptions;
    mathOptions.extraTypeStrs.push_back("f16");
    pm.addPass(mlir::math::createMathExtendToSupportedTypes(mathOptions));
#endif
    mlir::arith::ArithEmulateUnsupportedFloatsOptions emulateOptions;
    emulateOptions.sourceTypeStrs.push_back("bf16");
    emulateOptions.targetTypeStr = "f32";
    pm.addPass(
        mlir::arith::createArithEmulateUnsupportedFloats(emulateOptions));
    pm.addPass(createVulkanBf16StoragePass());
    pm.addPass(mlir::createCanonicalizerPass());
    pm.addPass(mlir::createCSEPass());
  }

  // ── Stage 2: outline the GPU kernel and lower it to SPIR-V ───────────────
  // VulkanOpLowerings emits gpu.launch for recordable operations. The official
  // outlining pass captures its operands in gpu.func. GPUToSPIRV requires an
  // explicit entry-point ABI, then performs the arith/memref/SCF conversions
  // inside that kernel while creating spirv.module. Mapping memory spaces is
  // required for Vulkan storage-buffer descriptor bindings.
  pm.addPass(createVulkanRankZeroViewOffsetPass());
  pm.addPass(mlir::createGpuLaunchSinkIndexComputationsPass());
  pm.addPass(mlir::createGpuKernelOutliningPass());
  pm.addPass(createVulkanAttachSPIRVEntryPointABIPass());
  if (physicalInterface) pm.addPass(std::make_unique<VulkanRuntimeStoragePass>());
#ifdef SD_VULKAN_HAS_MATH_TO_SPIRV
  // GPUToSPIRV does not own Math dialect operations. Run MLIR's standard
  // MathToSPIRV conversion first, matching the shared Vulkan MLIR pipeline.
  pm.addPass(mlir::createConvertMathToSPIRVPass());
#endif
  auto gpuToSpirv = mlir::createConvertGPUToSPIRVPass(/*mapMemorySpace=*/true);
  if (use64BitIndex && mlir::failed(gpuToSpirv->initializeOptions(
          "use-64bit-index=true", [](const llvm::Twine& message) {
            recordCompileFailure("64-bit GPU index conversion: %s", message.str().c_str());
            return mlir::failure();
          }))) return {};
  pm.addPass(std::move(gpuToSpirv));

  // ── Stage 3: SPIR-V cleanup ───────────────────────────────────────────────
  // MLIR 20 removed buildSPIRVModulePassPipeline + PassPipelineOptions.
  // Replace with the two constituent passes it used to call:
  //   1. LowerABIAttributes — lowers spirv ABI attributes to spec constants / variables
  //   2. UpdateVCE         — updates spirv module capabilities/extensions for target
  pm.addNestedPass<mlir::spirv::ModuleOp>(
      mlir::spirv::createSPIRVLowerABIAttributesPass());
  pm.addNestedPass<mlir::spirv::ModuleOp>(
      createVulkanPushConstantInterfacePass());
  if (physicalInterface) {
    pm.addNestedPass<mlir::spirv::ModuleOp>(
        std::make_unique<VulkanPhysicalStorageInterfacePass>());
  }
  pm.addNestedPass<mlir::spirv::ModuleOp>(
      mlir::spirv::createSPIRVUpdateVCEPass());
  pm.addNestedPass<mlir::spirv::ModuleOp>(std::make_unique<VulkanFinalInterfacePass>());

  // ── Stage 4: Final canonicalisation ──────────────────────────────────────
  pm.addPass(mlir::createCanonicalizerPass());
  pm.addPass(mlir::createCSEPass());

  if (mlir::failed(pm.run(*moduleOp))) {
    recordCompileFailure(
        "MLIR pass pipeline failed (stages=VulkanOpLowerings+GPU2SPIRV): %s",
        mlirDiagnostics.empty() ? "no diagnostic" : mlirDiagnostics.c_str());
    moduleOp->dump();
    return {};
  }

  // Read the descriptor ABI from the lowered SPIR-V module itself. The same
  // GlobalVariable operations are serialized into the shader, so the Vulkan
  // layout cannot drift from the compiled entry-point interface.
  SpirvModule result;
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
    spvModule.walk([&](mlir::Operation* operation) {
      if (operation->getNumResults() == 1 &&
          operation->getResult(0).getType().isF64() &&
          llvm::isa<mlir::spirv::FAddOp, mlir::spirv::FSubOp,
                    mlir::spirv::FMulOp, mlir::spirv::FDivOp,
                    mlir::spirv::GLFmaOp>(operation)) {
        operation->setAttr("no_contraction", mlir::UnitAttr::get(&ctx));
      }
    });

    spvModule.walk([&](mlir::spirv::GlobalVariableOp global) {
      // The push-constant block is part of the pipeline layout's push-constant
      // range, not the descriptor set; it must fit the requested range.
      if (global.storageClass() == mlir::spirv::StorageClass::PushConstant) {
        const uint32_t blockBytes = vulkanPushConstantBlockBytes(global);
        if (blockBytes == 0 || blockBytes > pushConstantBytes) {
          recordCompileFailure(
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
    if (result.descriptorBindings.empty() ||
        std::adjacent_find(result.descriptorBindings.begin(),
                           result.descriptorBindings.end()) !=
            result.descriptorBindings.end()) {
      interfaceValid = false;
      return;
    }

    if (physicalInterface) {
      auto logical = spvModule->getAttrOfType<mlir::DenseI64ArrayAttr>(kVulkanAddressBindingsAttr);
      if (!logical || logical.empty()) { interfaceValid = false; return; }
      result.descriptorBindings.clear();
      for (auto binding : logical.asArrayRef())
        result.descriptorBindings.push_back(static_cast<uint32_t>(binding));
    }

    llvm::SmallVector<uint32_t> spirvBinary;
    if (mlir::failed(mlir::spirv::serialize(spvModule, spirvBinary))) {
      recordCompileFailure("SPIR-V serialisation failed: %s",
                           mlirDiagnostics.empty() ? "no diagnostic"
                                                   : mlirDiagnostics.c_str());
      interfaceValid = false;
      return;
    }
    result.bytecode.assign(spirvBinary.begin(), spirvBinary.end());
  });

  if (!foundModule || !interfaceValid || result.empty()) {
    if (tlsLastCompileFailureReason.empty()) {
      recordCompileFailure(
          "lowered SPIR-V has no valid set-zero storage-buffer interface "
          "(foundModule=%d)",
          foundModule ? 1 : 0);
    }
    return {};
  }

  DSP_DIAG(COMPILE, "VulkanPipelineCache: MLIR→SPIR-V OK (%zu words, %zu bindings)",
           result.bytecode.size(), result.descriptorBindings.size());
  return result;
#else
  (void)mlirModuleStr;
  (void)pushConstantBytes;
  tlsLastCompileFailureReason =
      "runtime MLIR compiler unavailable; a precompiled SPIR-V artifact is "
      "required";
  DSP_DIAG(COMPILE, "VulkanPipelineCache: %s",
           tlsLastCompileFailureReason.c_str());
  return {};
#endif
}

VkPipeline VulkanPipelineCache::createComputePipeline(
    const std::vector<uint32_t>& spirvBytecode,
    const std::vector<uint32_t>& descriptorBindings, VkDevice device,
    uint32_t pushConstantBytes, VkPipelineLayout& outLayout,
    VkDescriptorSetLayout& outDescLayout) {
  outLayout = VK_NULL_HANDLE;
  outDescLayout = VK_NULL_HANDLE;

  if (device == VK_NULL_HANDLE || device != device_ ||
      (pushConstantBytes & 3u) != 0u) {
    recordCompileFailure("invalid device or push-constant alignment "
              "(bytes=%u)",
              pushConstantBytes);
    return VK_NULL_HANDLE;
  }

  VkPhysicalDeviceProperties properties{};
  vkGetPhysicalDeviceProperties(physDevice_, &properties);
  if (pushConstantBytes > properties.limits.maxPushConstantsSize) {
    recordCompileFailure("push-constant interface exceeds device "
              "limit (requested=%u limit=%u)",
              pushConstantBytes, properties.limits.maxPushConstantsSize);
    return VK_NULL_HANDLE;
  }
  // Every binding is one compute-stage STORAGE_BUFFER in the single set, so
  // the layout must fit both the per-stage and the per-set storage-buffer
  // limits. Reject a too-wide interface with its cause instead of letting
  // vkCreateDescriptorSetLayout/vkCreatePipelineLayout fail opaquely.
  const uint64_t storageBufferBindings = descriptorBindings.size();
  if (storageBufferBindings >
          properties.limits.maxPerStageDescriptorStorageBuffers ||
      storageBufferBindings > properties.limits.maxDescriptorSetStorageBuffers) {
    recordCompileFailure("storage-buffer interface exceeds device descriptor "
              "limits (bindings=%llu maxPerStage=%u maxPerSet=%u)",
              static_cast<unsigned long long>(storageBufferBindings),
              properties.limits.maxPerStageDescriptorStorageBuffers,
              properties.limits.maxDescriptorSetStorageBuffers);
    return VK_NULL_HANDLE;
  }

  // --- 1. Create VkShaderModule ---
  VkShaderModuleCreateInfo shaderInfo = {};
  shaderInfo.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
  shaderInfo.codeSize = spirvBytecode.size() * sizeof(uint32_t);
  shaderInfo.pCode = spirvBytecode.data();

  VkShaderModule shaderModule = VK_NULL_HANDLE;
  VkResult result = vkCreateShaderModule(device, &shaderInfo, nullptr, &shaderModule);
  if (result != VK_SUCCESS) {
    recordCompileFailure("vkCreateShaderModule failed (result=%d)",
              static_cast<int>(result));
    return VK_NULL_HANDLE;
  }

  // --- 2. Create VkDescriptorSetLayout ---
  // The bindings come from the lowered SPIR-V GlobalVariable interface. This
  // makes the Vulkan layout identical to the shader ABI for every kernel.
  std::vector<VkDescriptorSetLayoutBinding> bindings(descriptorBindings.size());
  for (size_t i = 0; i < descriptorBindings.size(); ++i) {
    bindings[i].binding = descriptorBindings[i];
    bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    bindings[i].descriptorCount = 1;
    bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    bindings[i].pImmutableSamplers = nullptr;
  }

  VkDescriptorSetLayoutCreateInfo descLayoutInfo = {};
  descLayoutInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
  descLayoutInfo.bindingCount = static_cast<uint32_t>(bindings.size());
  descLayoutInfo.pBindings = bindings.data();

  result = vkCreateDescriptorSetLayout(device, &descLayoutInfo, nullptr, &outDescLayout);
  if (result != VK_SUCCESS) {
    recordCompileFailure("vkCreateDescriptorSetLayout failed (result=%d)",
              static_cast<int>(result));
    vkDestroyShaderModule(device, shaderModule, nullptr);
    outDescLayout = VK_NULL_HANDLE;
    return VK_NULL_HANDLE;
  }

  // --- 3. Create VkPipelineLayout ---
  VkPushConstantRange pushConstantRange{};
  pushConstantRange.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
  pushConstantRange.offset = 0;
  pushConstantRange.size = pushConstantBytes;

  VkPipelineLayoutCreateInfo layoutInfo = {};
  layoutInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
  layoutInfo.setLayoutCount = 1;
  layoutInfo.pSetLayouts = &outDescLayout;
  layoutInfo.pushConstantRangeCount = pushConstantBytes == 0 ? 0u : 1u;
  layoutInfo.pPushConstantRanges =
      pushConstantBytes == 0 ? nullptr : &pushConstantRange;

  result = vkCreatePipelineLayout(device, &layoutInfo, nullptr, &outLayout);
  if (result != VK_SUCCESS) {
    recordCompileFailure("vkCreatePipelineLayout failed (result=%d)",
              static_cast<int>(result));
    vkDestroyShaderModule(device, shaderModule, nullptr);
    vkDestroyDescriptorSetLayout(device, outDescLayout, nullptr);
    outDescLayout = VK_NULL_HANDLE;
    outLayout = VK_NULL_HANDLE;
    return VK_NULL_HANDLE;
  }

  // --- 4. Create VkComputePipeline ---
  VkComputePipelineCreateInfo pipelineInfo = {};
  pipelineInfo.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
  pipelineInfo.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
  pipelineInfo.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
  pipelineInfo.stage.module = shaderModule;
  pipelineInfo.stage.pName = "main";
  pipelineInfo.layout = outLayout;
  pipelineInfo.basePipelineHandle = VK_NULL_HANDLE;
  pipelineInfo.basePipelineIndex = -1;

  VkPipeline pipeline = VK_NULL_HANDLE;
  // Tier 2 (ADR 0115): route creation through the device-lifetime
  // VkPipelineCache so the driver reuses compiled shader state and the blob
  // accumulates for disk persistence. VK_NULL_HANDLE when unset/disabled.
  result = vkCreateComputePipelines(device, driverPipelineCache_, 1, &pipelineInfo,
                                    nullptr, &pipeline);

  // --- 5. Always destroy the shader module ---
  // The compiled shader code is baked into the VkPipeline; the VkShaderModule
  // object is no longer needed after pipeline creation.
  vkDestroyShaderModule(device, shaderModule, nullptr);

  if (result != VK_SUCCESS) {
    recordCompileFailure("vkCreateComputePipelines failed (result=%d)",
              static_cast<int>(result));
    vkDestroyPipelineLayout(device, outLayout, nullptr);
    vkDestroyDescriptorSetLayout(device, outDescLayout, nullptr);
    outLayout = VK_NULL_HANDLE;
    outDescLayout = VK_NULL_HANDLE;
    return VK_NULL_HANDLE;
  }

  return pipeline;
}

void VulkanPipelineCache::destroyCachedPipeline(CachedPipeline& cp) {
  if (device_ == VK_NULL_HANDLE) return;

  // Destroy in reverse creation order.
  if (cp.pipeline != VK_NULL_HANDLE) {
    vkDestroyPipeline(device_, cp.pipeline, nullptr);
    cp.pipeline = VK_NULL_HANDLE;
  }
  if (cp.layout != VK_NULL_HANDLE) {
    vkDestroyPipelineLayout(device_, cp.layout, nullptr);
    cp.layout = VK_NULL_HANDLE;
  }
  if (cp.descSetLayout != VK_NULL_HANDLE) {
    vkDestroyDescriptorSetLayout(device_, cp.descSetLayout, nullptr);
    cp.descSetLayout = VK_NULL_HANDLE;
  }
}

}  // namespace graph
}  // namespace sd

#endif  // HAVE_VULKAN
